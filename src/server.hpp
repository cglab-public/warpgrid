#pragma once
#include "elastic_decode.hpp"
#include "http_server_common.hpp"
#include "json_schema_grammar.hpp"
#include "loop_guard.hpp"
#include "pap_ace.hpp"
#include "prefill_scout.hpp"
#include "prefix_cache.hpp"
#include "models/ergo/hicache.hpp"
#include "models/muse_glimmer/config.hpp"
#include "models/muse_glimmer/cpu_topk64.hpp"
#include "sampling.hpp"
#include "speculative_driver.hpp"
#include "ssd_prefix_cache.hpp"
#include "stress_guard.hpp"
#include "vision_preprocess.hpp"
#include <atomic>
#include <charconv>
#include <chrono>
#include <cstdlib>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace ink {

inline constexpr int kMinSharedActivePrefixTokens = 2048;
inline constexpr int64_t kMaxSharedPrefixDeferMs = 30000;

inline bool should_defer_for_active_prefill(
    bool prefix_cache_enabled,
    bool draining,
    bool active_prefill_done,
    bool active_cancelled,
    int lcp,
    int cache_hit,
    int active_pos,
    int64_t elapsed_ms,
    int64_t max_defer_ms = kMaxSharedPrefixDeferMs) {
    if (!prefix_cache_enabled || draining) return false;
    if (active_prefill_done || active_cancelled) return false;
    if (lcp < kMinSharedActivePrefixTokens || lcp <= cache_hit) return false;
    if (active_pos >= lcp) return false;
    if (max_defer_ms > 0 && elapsed_ms >= max_defer_ms) return false;
    return true;
}

template <typename M>
inline bool try_forward_and_sample_tail_compat(M& model, const int32_t* toks, int len, int pos,
                                               float temp, float top_p, int top_k, float min_p,
                                               std::mt19937& rng, int slot, int32_t& out_tok) {
    if constexpr (requires(M& m, const int32_t* t, int l, int p,
                           float te, float tp, int tk, float mp,
                           std::mt19937& g, int s) {
        { m.supports_tail_sampling() } -> std::convertible_to<bool>;
        { m.forward_and_sample(t, l, p, te, tp, tk, mp, g, s) } -> std::convertible_to<int32_t>;
    }) {
        if (model.supports_tail_sampling()) {
            out_tok = model.forward_and_sample(toks, len, pos, temp, top_p, top_k, min_p, rng, slot);
            return true;
        }
    }
    return false;
}

template <typename M>
inline bool try_forward_prefill_sample_solo_compat(
    M& model, const int32_t* toks, int len, int pos,
    float temp, float top_p, int top_k, float min_p,
    std::mt19937& rng, int slot, int32_t& out_tok) {
    if constexpr (requires(M& m, const int32_t* t, int l, int p,
                           float te, float tp, int tk, float mp,
                           std::mt19937& g, int s, int32_t& o) {
        { m.supports_solo_prefill_gpu_sample() } -> std::convertible_to<bool>;
        { m.forward_prefill_sample_solo(t, l, p, te, tp, tk, mp, g, s, o) } -> std::convertible_to<bool>;
    }) {
        if (model.supports_solo_prefill_gpu_sample()) {
            return model.forward_prefill_sample_solo(
                toks, len, pos, temp, top_p, top_k, min_p, rng, slot, out_tok);
        }
    }
    return false;
}

template <typename M>
inline bool batch_prefill_enabled_compat(const M& model) {
    if constexpr (requires(const M& m) {
        { m.batch_prefill_enabled() } -> std::convertible_to<bool>;
        { m.batch_prefill_max_seqs() } -> std::convertible_to<int>;
    }) {
        return model.batch_prefill_enabled();
    }
    return false;
}

template <typename M>
inline bool supports_prefill_cpu_topk64_compat(const M& model) {
    if constexpr (requires(const M& m) {
        { m.supports_prefill_cpu_topk64() } -> std::convertible_to<bool>;
    }) {
        return model.supports_prefill_cpu_topk64();
    }
    return false;
}

inline int parse_prefill_coalesce_us(const char* env_val) {
    if (!env_val || env_val[0] == '\0') return 0;
    const char* p = env_val;
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') ++p;
    if (*p == '\0') return 0;
    char* endp = nullptr;
    const long v = std::strtol(p, &endp, 10);
    if (endp == p) return 0;
    while (*endp == ' ' || *endp == '\t' || *endp == '\r' || *endp == '\n') ++endp;
    if (*endp != '\0' || v <= 0) return 0;
    return (v > 500000L) ? 500000 : static_cast<int>(v);
}

// Controls admission of whole short requests only. Never resize model buffers,
// split a request or hold a lone arrival waiting for a batch.
struct ExactPrefillPolicy {
    int tokens = 0;
    bool yield = false;

    static bool eligible(bool has_images, bool host_logits, bool grammar) {
        return !has_images && !host_logits && !grammar;
    }

    static ExactPrefillPolicy parse(const char* budget, const char* interleave) {
        const bool enabled = interleave && std::strcmp(interleave, "1") == 0;
        if (!budget || !*budget || std::strcmp(budget, "0") == 0) return {0, enabled};
        const char* end = budget + std::strlen(budget);
        int n = 0;
        auto r = std::from_chars(budget, end, n);
        if (r.ec != std::errc{} || r.ptr != end || n < 2) return {};
        return {n, enabled};
    }

    template <typename M>
    static ExactPrefillPolicy load(const M& model) {
        if constexpr (requires { model.batch_prefill_mode == M::MgBatchPrefillMode::Exact; }) {
            if (batch_prefill_enabled_compat(model) &&
                model.batch_prefill_mode == M::MgBatchPrefillMode::Exact) {
                return parse(std::getenv("WARPGRID_MG_PREFILL_GROUP_TOKENS"),
                             std::getenv("WARPGRID_MG_PREFILL_YIELD_DECODE"));
            }
        }
        return {};
    }

    PrefillStop begin_round(int chunk, int limit, bool decoding) const {
        return PrefillStop(chunk, limit, decoding, yield);
    }

    static bool defer_long(const PrefillStop& stop, bool fresh, int done, int max_chunks) {
        return done >= max_chunks || (fresh && !stop.long_first());
    }

    static bool use_batch(int count) { return count >= 2; }

    int cap(int capacity, const PrefillStop& stop) const {
        if (yield && stop.long_first()) return 0;
        return stop.left(tokens ? std::min(tokens, capacity) : capacity);
    }

    bool fits(int cap, int used, int next) const {
        return next > 0 && next <= cap - used;
    }

    static int decode_steps(bool yielded, size_t pending) {
        return (!yielded && pending == 1) ? 4 : 1;
    }

    bool should_yield(int waits, bool ready, bool pending) const {
        return yield && ready && pending && waits < PrefillStop::kMaxWaits;
    }
};

template <typename M>
inline int batch_prefill_max_seqs_compat(const M& model) {
    if constexpr (requires(const M& m) {
        { m.batch_prefill_max_seqs() } -> std::convertible_to<int>;
    }) {
        return model.batch_prefill_max_seqs();
    }
    return 0;
}

template <typename M>
inline void forward_batch_prefill_greedy_compat(
    M& model, const int32_t* toks, const int* offs, const int* lens,
    const int* slots, const int* starts, int K, int T_total, int32_t* out_toks) {
    if constexpr (requires(M& m) {
        m.forward_batch_prefill_greedy(toks, offs, lens, slots, starts, K, T_total, out_toks);
    }) {
        model.forward_batch_prefill_greedy(toks, offs, lens, slots, starts, K, T_total, out_toks);
    }
}

template <typename M>
inline void forward_batch_prefill_logits_compat(
    M& model, const int32_t* toks, const int* offs, const int* lens,
    const int* slots, const int* starts, int K, int T_total, std::vector<float>& logits_flat) {
    if constexpr (requires(M& m) {
        m.forward_batch_prefill_logits(toks, offs, lens, slots, starts, K, T_total, logits_flat);
    }) {
        model.forward_batch_prefill_logits(toks, offs, lens, slots, starts, K, T_total, logits_flat);
    }
}

template <typename M>
inline bool try_forward_batch_prefill_sampled_compat(
    M& model, const int32_t* toks, const int* offs, const int* lens,
    const int* slots, const int* starts, int K, int T_total,
    const float* temps, const float* top_ps, std::mt19937* const* rngs,
    int32_t* out_toks, const int* top_ks, const float* min_ps) {
    if constexpr (requires(M& m) {
        { m.forward_batch_prefill_sampled(
              toks, offs, lens, slots, starts, K, T_total,
              temps, top_ps, rngs, out_toks, top_ks, min_ps) } -> std::convertible_to<bool>;
    }) {
        return model.forward_batch_prefill_sampled(
            toks, offs, lens, slots, starts, K, T_total,
            temps, top_ps, rngs, out_toks, top_ks, min_ps);
    }
    return false;
}

template <typename M, typename ImagesT>
inline void try_prepare_slot_mrope(M& model, int slot_id, const ImagesT& images,
                                   const std::vector<int32_t>& prompt_ids, int32_t image_token_id) {
    if constexpr (requires(M& m, int s, const ImagesT& imgs,
                           const std::vector<int32_t>& pids, int32_t itok) {
        m.prepare_slot_mrope(s, imgs, pids, itok);
    }) {
        model.prepare_slot_mrope(slot_id, images, prompt_ids, image_token_id);
    }
}

/**
 * Decodes and preprocesses the images of a chat request. A model that defines `preprocess_images(req, images)` applies
 * its own rules; the other models use the generic patch grid. Returns false when an image cannot be used.
 */
template <typename M>
inline bool preprocess_request_images(
    const M& model, const json::Value& req, std::vector<PreprocessedImage>& images) {
    if constexpr (requires { { model.preprocess_images(req, images) } -> std::convertible_to<bool>; }) {
        return model.preprocess_images(req, images);
    } else {
        int patch = 20;
        int merge = 2;
        if constexpr (requires { model.vision_patch_size(); }) patch = model.vision_patch_size();
        if constexpr (requires { model.vision_merge_size(); }) merge = model.vision_merge_size();
        bool pixtral = false;
        int longest_edge = 1540;
        if constexpr (requires { model.vision_pixtral_preprocess(); }) pixtral = model.vision_pixtral_preprocess();
        if constexpr (requires { model.vision_longest_edge(); }) longest_edge = model.vision_longest_edge();
        if (pixtral) {
            return extract_and_preprocess_nemochonk_images(req, images, longest_edge, patch, merge);
        }
        return extract_and_preprocess_images(req, images, 576, patch, merge);
    }
}

template <typename ModelT>
class OpenAIServer : public HttpServerBase {
    ModelT& model_;
    Tokenizer& tok_;
    PrefillScout prefill_scout_;
    float default_temp_ = kDefaultTemperature;
    float default_top_p_ = kDefaultTopP;
    int default_top_k_ = kDefaultTopK;
    float default_min_p_ = kDefaultMinP;
    float default_dry_multiplier_ = kDefaultDryMultiplier;
    float default_dry_base_ = kDefaultDryBase;
    int default_dry_allowed_length_ = kDefaultDryAllowedLength;
    int default_dry_penalty_last_n_ = kDefaultDryPenaltyLastN;
    int default_thinking_budget_ = 0;
    int default_reserve_answer_tokens_ = 0;
    PapAceConfig default_pap_ace_cfg_;
    bool verbose_ = false;
    bool gumbo_tree_ = false;
    DeepSeekSsdSlotCache* ssd_slot_cache_ = nullptr;
    bool ssd_profile_dirty_ = false;
    bool loop_stop_ = true;
    LoopAction loop_action_ = LoopAction::Stop;
    bool loop_nudge_ = false;
    int loop_tool_threshold_ = 3;
    bool adaptive_spec_enabled_ = false;
    std::vector<uint8_t> dry_breaker_table_;
    mutable std::once_flag json_vocab_once_;
    JsonSchemaVocabIndex json_vocab_index_;

#ifdef WARPGRID_BENCH_COHORT
    // Diagnostic binary only. Never write prompt text, token IDs or logits.
    static long long cohort_us() {
        return std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
    }
#endif
    struct RequestState : public RequestChannel {
#ifdef WARPGRID_BENCH_COHORT
        int cohort_id = -1;
#endif
        uint64_t req_id = 0;
        std::vector<int32_t> prompt_ids;
        std::vector<int64_t> cache_keys;
        std::vector<PreprocessedImage> images;
        int max_tokens = 512;
        int num_loops = 0;
        float temperature = kDefaultTemperature;
        float top_p = kDefaultTopP;
        int top_k = kDefaultTopK;
        float min_p = kDefaultMinP;
        uint32_t seed = 42;
        std::mt19937 rng{42};
        ThinkingBudgetTracker think_tracker;
        PapAceTracker pap_ace;
        DryRepetitionTracker dry_tracker;
        PenaltyTracker penalty_tracker;
        bool return_logprobs = false;
        int top_logprobs = 0;
        std::deque<TokenLogprobEntry> pending_logprobs;
        bool needs_host_logits() const { return return_logprobs || penalty_tracker.active(); }
        void push_logprob(TokenLogprobEntry&& entry) {
            std::lock_guard<std::mutex> lk(mu);
            pending_logprobs.push_back(std::move(entry));
        }
        std::unique_ptr<JsonSchemaMatcher> grammar;
        bool grammar_active() const { return grammar && grammar->is_active(); }
        bool grammar_constraining() const { return grammar && grammar->is_constraining(); }
        std::chrono::steady_clock::time_point t_start{};
        uint64_t start_unix_ns = 0;

        // Runtime state owned by GPU worker
        int slot_id = -1;
        std::atomic<int> assigned_slot{-1};
        int pos = 0;
        int cached_tokens = 0;
        int32_t hit_snap_id = -1;
        bool in_place_hit = false;
        int shared_checkpoint_pos = 0;
        int system_checkpoint_pos = 0;
        bool shared_defer_started = false;
        std::chrono::steady_clock::time_point shared_defer_since{};
        bool prefill_initialized = false;
        bool prefill_done = false;
        bool can_commit_ds = false;
        int cp_shared = 0;
        int decoder_suffix_origin = 0;
        std::vector<int> cp_positions;
        size_t cp_idx = 0;
        int generated = 0;
        int32_t last_tok = 0;
        bool dspark_ready = false;
        int dyn_k = 5;
        bool chain_draft_valid = false;
        int32_t chain_draft_anchor = 0;
        int32_t chain_draft_pos = -1;
        int chain_draft_k = 0;
        int32_t chain_drafts[kMaxDraftTokens] = {};
        std::atomic<int> spec_steps{0};
        std::atomic<int> spec_drafted{0};
        std::atomic<int> spec_accepted{0};
        std::atomic<bool> used_dflash2{false};
        DFlash2BypassGuard df2_bypass_guard;
        ElasticDecodeController elastic_ctrl;
        SpecCostGovernor spec_governor;
    };

    struct ReapDumpRequest {
        bool reset = false;
        std::mutex mu;
        std::condition_variable cv;
        bool done = false;
        std::string tsv;
        std::string error;
    };

    std::mutex sched_mu_;
    std::condition_variable sched_cv_;
    std::deque<std::shared_ptr<RequestState>> pending_;
    std::deque<std::shared_ptr<ReapDumpRequest>> pending_reap_;
    std::atomic<bool> stop_worker_{false};
    std::atomic<bool> kv_trim_requested_{false};
    std::atomic<bool> mem_evict_requested_{false};
    std::atomic<int> dynamic_prefill_chunk_cap_{0};
    std::atomic<double> last_prefill_tps_{0.0};
    std::atomic<double> last_decode_tps_{0.0};
    StressGuard stress_guard_;
    std::thread worker_;

    void drain_pending_reap_requests(const std::string& reason) {
        std::deque<std::shared_ptr<ReapDumpRequest>> drained;
        {
            std::lock_guard<std::mutex> lk(sched_mu_);
            drained.swap(pending_reap_);
        }
        for (auto& rr : drained) {
            std::lock_guard<std::mutex> rlk(rr->mu);
            rr->error = reason;
            rr->done = true;
            rr->cv.notify_all();
        }
    }

    void worker_loop() {
        std::vector<std::shared_ptr<RequestState>> active;
        std::shared_ptr<RequestState> admitting_req;
        run_worker_with_boundary([&]() {
        int max_slots = model_.max_slots;
        const bool use_inplace_cache = (model_.num_snapshots == 0);
        const bool retain_slot_prefix = [&]() {
            if constexpr (requires { { model_.retain_inplace_prefix() } -> std::convertible_to<bool>; })
                return bool(model_.retain_inplace_prefix());
            return true;
        }();
        int inplace_max_trunc = 0;
        if constexpr (requires(const ModelT& m) { m.inplace_prefix_max_truncate(); }) {
            inplace_max_trunc = model_.inplace_prefix_max_truncate();
        }
        std::vector<bool> slot_used(max_slots, false);
        std::vector<bool> slot_dspark_valid(max_slots, false);
        std::vector<int> slot_dspark_start(max_slots, -1);
        std::vector<int> slot_dspark_written(max_slots, 0);
        std::vector<bool> snap_dspark_valid(std::max(0, model_.num_snapshots), false);
        std::vector<int> snap_dspark_pos(std::max(0, model_.num_snapshots), 0);
        std::vector<std::vector<int32_t>> slot_blocks(max_slots);
        std::vector<std::vector<int64_t>> slot_inplace_toks(max_slots);
        std::vector<int> slot_inplace_hwm(max_slots, 0);
        std::vector<int> slot_inplace_min_swa(max_slots, 0);
        std::vector<bool> slot_inplace_spillable(max_slots, false);
        auto try_supports_slot_state_spill = [&]() -> bool {
            if constexpr (requires(const ModelT& m) { { m.supports_slot_state_spill() } -> std::convertible_to<bool>; }) {
                return model_.supports_slot_state_spill();
            }
            return false;
        };
        auto try_export_slot_state = [&](int sid, int valid_len, std::vector<uint8_t>& out) -> bool {
            if constexpr (requires(ModelT& m, int s, int l, std::vector<uint8_t>& o) { { m.export_slot_state(s, l, o) } -> std::convertible_to<bool>; }) {
                return model_.export_slot_state(sid, valid_len, out);
            }
            return false;
        };
        auto try_import_slot_state = [&](int sid, int valid_len, const std::vector<uint8_t>& in) -> bool {
            if constexpr (requires(ModelT& m, int s, int l, const std::vector<uint8_t>& i) { { m.import_slot_state(s, l, i) } -> std::convertible_to<bool>; }) {
                return model_.import_slot_state(sid, valid_len, in);
            }
            return false;
        };
        static constexpr int kSsdMinSpillTokens = 1024;
        static constexpr int kSsdMinGainTokens = 512;
        const bool ssd_spill_enabled = (use_inplace_cache && ssd_slot_cache_ != nullptr &&
                                        ssd_slot_cache_->enabled() && try_supports_slot_state_spill());
        auto publish_runtime_profile = [&]() {
            RuntimeProfile rp = collect_runtime_profile(model_);
            if (ssd_slot_cache_ != nullptr && ssd_slot_cache_->enabled()) {
                rp.ssd_cache_enabled = true;
                rp.ssd_cache_dirs = ssd_slot_cache_->num_dirs();
                rp.prefix_snapshots = (int)ssd_slot_cache_->entry_count();
            }
            metrics_.set_runtime_profile(rp);
        };
        auto try_spill_inplace_slot = [&](int sid, bool sync = false) {
            if (!ssd_spill_enabled || sid < 0 || sid >= max_slots) return;
            if (!slot_inplace_spillable[sid]) return;
            const auto& toks64 = slot_inplace_toks[sid];
            const int valid_len = (int)toks64.size();
            if (valid_len < kSsdMinSpillTokens) return;
            std::vector<int32_t> toks((size_t)valid_len);
            for (int i = 0; i < valid_len; ++i) {
                if (toks64[(size_t)i] < 0 || toks64[(size_t)i] > std::numeric_limits<int32_t>::max()) return;
                toks[(size_t)i] = (int32_t)toks64[(size_t)i];
            }
            if (ssd_slot_cache_->has_exact_snapshot(toks)) return;
            auto t0 = std::chrono::steady_clock::now();
            std::vector<uint8_t> payload;
            if (!try_export_slot_state(sid, valid_len, payload)) return;
            const double export_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count();
            const double payload_mib = (double)payload.size() / (1024.0 * 1024.0);
            const uint64_t mem_bytes = (uint64_t)toks.size() * sizeof(int32_t) + (uint64_t)payload.size();
            const uint64_t async_cap = ssd_slot_cache_->max_pending_bytes();
            if (sync || (async_cap > 0 && mem_bytes > async_cap)) {
                if (ssd_slot_cache_->save(toks, payload)) {
                    double ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t0).count();
                    fprintf(stderr, "[warpgrid-ssd] spilled slot %d: %d tokens (%.1f MiB) in %.1f ms\n",
                            sid, valid_len, payload_mib, ms);
                    publish_runtime_profile();
                }
                return;
            }
            ssd_slot_cache_->save_async(
                std::move(toks), std::move(payload),
                [this, sid, valid_len, payload_mib, export_ms](bool ok, double io_ms) {
                    if (ok) {
                        fprintf(stderr, "[warpgrid-ssd] spilled slot %d: %d tokens (%.1f MiB) async (export %.1f ms, disk %.1f ms)\n",
                                sid, valid_len, payload_mib, export_ms, io_ms);
                        std::lock_guard<std::mutex> lk(sched_mu_);
                        ssd_profile_dirty_ = true;
                    }
                });
        };
        RadixPrefixCache prefix_cache;
        prefix_cache.init(model_.num_kv_blocks, model_.num_snapshots);
        metrics_.update_kv_usage(prefix_cache.total_blocks() - prefix_cache.free_block_count(),
                                 prefix_cache.total_blocks());
        std::vector<float> logits;
        std::vector<float> verify_logits;

        auto ensure_blocks = [&](int sid, int end_pos) -> bool {
            int needed = (end_pos + kKvBlockSize - 1) / kKvBlockSize;
            if ((int)slot_blocks[sid].size() >= needed) return true;
            auto evict_idle_inplace_slot = [&]() -> bool {
                if (!use_inplace_cache) return false;
                int victim = -1;
                size_t victim_len = std::numeric_limits<size_t>::max();
                for (int s = 0; s < max_slots; ++s) {
                    if (s == sid || slot_used[s] || slot_blocks[s].empty()) continue;
                    if (slot_inplace_toks[s].size() < victim_len) {
                        victim_len = slot_inplace_toks[s].size();
                        victim = s;
                    }
                }
                if (victim < 0) return false;
                try_spill_inplace_slot(victim, false);
                prefix_cache.release_slot_blocks(slot_blocks[victim]);
                slot_inplace_toks[victim].clear();
                slot_inplace_hwm[victim] = 0;
                slot_inplace_min_swa[victim] = 0;
                slot_inplace_spillable[victim] = false;
                slot_dspark_valid[victim] = false;
                slot_dspark_start[victim] = -1;
                slot_dspark_written[victim] = 0;
                return true;
            };
            while ((int)slot_blocks[sid].size() < needed) {
                int32_t blk = prefix_cache.alloc_block();
                while (blk < 0 && evict_idle_inplace_slot()) {
                    blk = prefix_cache.alloc_block();
                }
                if (blk < 0) {
                    metrics_.update_kv_usage(prefix_cache.total_blocks() - prefix_cache.free_block_count(),
                                             prefix_cache.total_blocks());
                    return false;
                }
                slot_blocks[sid].push_back(blk);
            }
            model_.set_slot_block_table(sid, slot_blocks[sid].data(), (int)slot_blocks[sid].size());
            metrics_.update_kv_usage(prefix_cache.total_blocks() - prefix_cache.free_block_count(),
                                     prefix_cache.total_blocks());
            return true;
        };

        auto ensure_elastic_ctrl = [&](const std::shared_ptr<RequestState>& r) {
            if (!r->elastic_ctrl.configured()) {
                r->elastic_ctrl.configure(model_.draft_k, elastic_decode_policy_compat(model_));
                r->dyn_k = r->elastic_ctrl.current_solo_k();
            }
        };

        auto publish_slot = [&](const std::shared_ptr<RequestState>& r, bool spec_active = false) {
            r->assigned_slot.store(r->slot_id, std::memory_order_release);
            SlotTelemetry st;
            st.slot_id = r->slot_id;
            st.req_id = r->req_id;
            st.active = true;
            st.pos = r->pos;
            st.cached_tokens = r->cached_tokens;
            st.generated = r->generated;
            st.dflash2_active = spec_active && r->dspark_ready && !model_.dflash2_dir.empty();
            st.elastic_mode = elastic_decode_mode_name(r->elastic_ctrl.last_mode());
            st.elastic_k = r->elastic_ctrl.last_planned_k();
            st.temperature = r->temperature;
            metrics_.update_slot(st);
            if constexpr (requires { model_.sync_tp_telemetry(); }) {
                model_.sync_tp_telemetry();
            }
            metrics_.update_cold_moe_metrics(collect_cold_moe_metrics(model_));
            if constexpr (requires(CacheStorageMetrics& cs) { model_.fill_cache_storage_metrics(cs); }) {
                CacheStorageMetrics cache_storage;
                model_.fill_cache_storage_metrics(cache_storage);
                if (cache_storage.available) metrics_.update_cache_storage_metrics(cache_storage);
            }
        };

        // Publish a radix checkpoint at block-aligned `p` (KV blocks + boundary
        // snapshot + Tier-3 SSD export when enabled). Used at planned checkpoint
        // positions and, on cancel, as a rescue checkpoint for partial prefills
        // so a client retry resumes from `p` instead of the last planned boundary.
        // Shared with the exact-decoder-suffix planner and the rescue gate so
        // the two can never drift apart.
        auto model_min_suffix_rows = [&]() -> int {
            if constexpr (requires(const ModelT& m) { m.exact_decoder_suffix_min_rows(); }) {
                return model_.exact_decoder_suffix_min_rows();
            }
            return 0;
        };
        auto publish_checkpoint = [&](const std::shared_ptr<RequestState>& r, int p) -> bool {
            if (p <= 0 || (p % kKvBlockSize) != 0 || r->slot_id < 0) return false;
            int32_t sid = prefix_cache.alloc_snapshot();
            int32_t attached_sid = prefix_cache.publish_prefix(r->cache_keys, p / kKvBlockSize,
                                                               slot_blocks[r->slot_id], sid);
            metrics_.update_kv_usage(prefix_cache.total_blocks() - prefix_cache.free_block_count(),
                                     prefix_cache.total_blocks());
            model_.set_slot_block_table(r->slot_id, slot_blocks[r->slot_id].data(),
                                        (int)slot_blocks[r->slot_id].size());
            if (sid >= 0 && attached_sid == sid) {
                model_.save_boundary_snapshot(r->slot_id, sid);
                const auto snap_caps = speculative_capabilities(model_);
                bool df2_ok = snap_caps.snapshots_include_dspark && snap_caps.has_external_dflash2 && r->can_commit_ds &&
                              slot_dspark_valid[r->slot_id] && slot_dspark_written[r->slot_id] == p;
                if constexpr (requires(const ModelT& m) { m.boundary_snapshot_df2_valid(sid); }) {
                    df2_ok = model_.boundary_snapshot_df2_valid(sid);
                }
                if (sid < (int)snap_dspark_valid.size()) {
                    snap_dspark_valid[sid] = df2_ok;
                    snap_dspark_pos[sid] = df2_ok ? p : 0;
                }
            } else if (sid >= 0 && sid < (int)snap_dspark_valid.size()) {
                snap_dspark_valid[sid] = false;
                snap_dspark_pos[sid] = 0;
            }
            if (attached_sid >= 0 && model_.ssd_cache_enabled()) {
                const bool exp_ok = model_.export_prefix_to_ssd(
                    r->slot_id, r->cache_keys, p / kKvBlockSize,
                    slot_blocks[r->slot_id], attached_sid);
                if constexpr (requires(const ModelT& m) { m.ssd_only_snapshots(); }) {
                    if (!exp_ok && model_.ssd_only_snapshots()) {
                        prefix_cache.invalidate_snapshot(attached_sid);
                    }
                }
            }
            return attached_sid >= 0;
        };

        auto run_pap_ace_probe = [&](const std::shared_ptr<RequestState>& r) -> bool {
            if (!r || r->slot_id < 0 || !r->prefill_done || r->grammar_active() || r->check_cancelled()) {
                return false;
            }
            if constexpr (requires { model_.restore_boundary_snapshot_checked(r->slot_id, 0); }) {
                if (r->pos < kKvBlockSize) return false;
            }
            const int room = std::min(r->max_tokens - r->generated - 1, model_.max_seq_len - r->pos - 2);
            if (room <= 0) {
                r->pap_ace.disable();
                return false;
            }
            const int max_steps = std::min(r->pap_ace.cfg.max_probe_tokens, room);
            const int probe_end_pos = r->pos + 1 + max_steps;
            if (!ensure_blocks(r->slot_id, probe_end_pos)) {
                return false;
            }
            int32_t snap_id = prefix_cache.alloc_snapshot();
            if (snap_id < 0) return false;

            model_.save_boundary_snapshot(r->slot_id, snap_id);

            const int32_t orig_last_tok = r->last_tok;
            const int32_t end_tok = r->pap_ace.thinking_end_id;
            const int32_t pair[2] = {orig_last_tok, end_tok};
            std::vector<float> logits;
            model_.forward_logits(pair, 2, r->pos, logits, r->slot_id);

            int probe_pos = r->pos + 2;
            const bool apply_penalties = r->penalty_tracker.active();
            PenaltyTracker probe_pen;
            if (apply_penalties) {
                probe_pen = r->penalty_tracker;
                probe_pen.on_token(end_tok);
            }
            const float eff_softcap = model_.cfg.final_logit_softcapping;
            PapAceProbeResult probe;
            probe.tokens.reserve(static_cast<size_t>(max_steps));
            probe.dists.reserve(static_cast<size_t>(max_steps));
            std::vector<TokenLogprobEntry> probe_logprobs;
            if (r->return_logprobs) probe_logprobs.reserve(static_cast<size_t>(max_steps));

            for (int step = 0; step < max_steps; ++step) {
                if (logits.empty()) break;
                const int vocab_sz = static_cast<int>(logits.size());
                if (eff_softcap > 0.0f) {
                    apply_final_logit_softcap(logits.data(), vocab_sz, eff_softcap);
                }
                if (apply_penalties) {
                    probe_pen.apply_logits(logits.data(), vocab_sz);
                }
                PapAceTokenDist dist = pap_ace_extract_top_k_dist(
                    logits.data(), vocab_sz, r->pap_ace.cfg.top_k_dist);
                if (dist.argmax_id < 0) break;
                const int32_t tok = dist.argmax_id;
                probe.tokens.push_back(tok);
                probe.dists.push_back(dist);
                if (r->return_logprobs) {
                    probe_logprobs.push_back(compute_token_logprob(
                        logits.data(), vocab_sz, tok, r->top_logprobs));
                }
                if (apply_penalties) {
                    probe_pen.on_token(tok);
                }
                if (tok_.is_stop_token(tok)) {
                    probe.hit_stop = true;
                    break;
                }
                if (step + 1 < max_steps) {
                    model_.forward_logits(&tok, 1, probe_pos, logits, r->slot_id);
                    ++probe_pos;
                }
            }

            const bool stop_now = r->pap_ace.evaluate_probe(probe);
            if (verbose_) {
                std::string probe_txt;
                for (int32_t pt : probe.tokens) probe_txt += tok_.decode_token(pt, false);
                if (probe_txt.size() > 160) probe_txt = probe_txt.substr(0, 160) + "...";
                for (char& c : probe_txt) if (c == '\n' || c == '\r') c = ' ';
                fprintf(stderr, "[warpgrid] pap_ace req#%llu probe=%d think=%d len=%zu stop=%d ce=%.4f trig=%d text=\"%s\"\n",
                        static_cast<unsigned long long>(r->req_id), r->pap_ace.probes_run,
                        r->pap_ace.thinking_tokens, probe.tokens.size(), probe.hit_stop ? 1 : 0,
                        r->pap_ace.last_mean_ce, stop_now ? 1 : 0, probe_txt.c_str());
            }
            if (!stop_now) {
                bool restore_ok = true;
                if constexpr (requires { model_.restore_boundary_snapshot_checked(r->slot_id, snap_id); }) {
                    restore_ok = model_.restore_boundary_snapshot_checked(r->slot_id, snap_id);
                } else if constexpr (std::is_same_v<decltype(model_.restore_boundary_snapshot(r->slot_id, snap_id)), bool>) {
                    restore_ok = model_.restore_boundary_snapshot(r->slot_id, snap_id);
                } else {
                    model_.restore_boundary_snapshot(r->slot_id, snap_id);
                }
                prefix_cache.recycle_unused_snapshot(snap_id);
                r->chain_draft_valid = false;
                if (!restore_ok) {
                    r->mark_done("PAP-ACE snapshot rollback failed", 500, "server_error", "internal_error");
                    return true;
                }
                return false;
            }

            prefix_cache.recycle_unused_snapshot(snap_id);
            r->chain_draft_valid = false;
            slot_dspark_valid[r->slot_id] = false;

            if (use_inplace_cache && (r->images.empty() || !r->cache_keys.empty())) {
                const int64_t ltag = (r->num_loops > 0) ? (static_cast<int64_t>(r->num_loops) << 32) : 0;
                slot_inplace_toks[r->slot_id].push_back(static_cast<int64_t>(orig_last_tok) ^ ltag);
                slot_inplace_toks[r->slot_id].push_back(static_cast<int64_t>(end_tok) ^ ltag);
                for (size_t j = 0; j + 1 < probe.tokens.size(); ++j) {
                    slot_inplace_toks[r->slot_id].push_back(static_cast<int64_t>(probe.tokens[j]) ^ ltag);
                }
            }

            r->think_tracker.on_token(end_tok);
            r->pap_ace.on_token(end_tok);
            r->dry_tracker.on_token(end_tok);
            r->penalty_tracker.on_token(end_tok);
            if (r->grammar) r->grammar->on_token(end_tok);
            if (r->return_logprobs) {
                TokenLogprobEntry end_lp{};
                end_lp.token_id = end_tok;
                end_lp.logprob = 0.0f;
                r->push_logprob(std::move(end_lp));
            }
            r->push_token(end_tok);
            r->generated += 1;

            for (size_t j = 0; j < probe.tokens.size(); ++j) {
                const int32_t tok = probe.tokens[j];
                r->think_tracker.on_token(tok);
                r->pap_ace.on_token(tok);
                r->dry_tracker.on_token(tok);
                r->penalty_tracker.on_token(tok);
                if (r->grammar) r->grammar->on_token(tok);
                if (r->return_logprobs && j < probe_logprobs.size()) {
                    r->push_logprob(std::move(probe_logprobs[j]));
                }
                r->push_token(tok);
                r->generated += 1;
            }
            r->last_tok = probe.tokens.back();
            r->pos = probe_pos;
            publish_slot(r, false);
            return tok_.is_stop_token(r->last_tok) || r->generated >= r->max_tokens;
        };

        // Rescue partial prefill progress on cancel: checkpoint the last completed
        // chunk so a retry resumes from here. No-op when nothing new was computed,
        // when `pos` is already a published planned checkpoint, or when a
        // decoder-suffix model has not yet run the decoder window (publishing
        // there would poison the cache with incomplete decoder state).
        auto rescue_prefill_checkpoint = [&](const std::shared_ptr<RequestState>& r) {
            if (model_.num_snapshots <= 0) return;
            const bool already_published =
                r->cp_idx > 0 && r->cp_idx <= r->cp_positions.size() &&
                r->cp_positions[r->cp_idx - 1] == r->pos;
            if (!rescue_checkpoint_allowed(r->pos, r->cached_tokens,
                                           (int)r->prompt_ids.size(),
                                           r->decoder_suffix_origin, model_min_suffix_rows(),
                                           already_published)) return;
            if (!publish_checkpoint(r, r->pos)) return;
            fprintf(stderr, "[warpgrid] info: prefill-cancel rescue checkpoint req#%llu pos=%d cached=%d plen=%zu\n",
                    (unsigned long long)r->req_id, r->pos, r->cached_tokens, r->prompt_ids.size());
        };
        auto release_slot = [&](int sid, bool keep_inplace = true) {
            if (!(use_inplace_cache && retain_slot_prefix && keep_inplace && !slot_inplace_toks[sid].empty())) {
                prefix_cache.release_slot_blocks(slot_blocks[sid]);
                slot_inplace_toks[sid].clear();
                slot_inplace_hwm[sid] = 0;
                slot_inplace_min_swa[sid] = 0;
                slot_inplace_spillable[sid] = false;
                slot_dspark_valid[sid] = false;
                slot_dspark_start[sid] = -1;
                slot_dspark_written[sid] = 0;
            } else {
                slot_inplace_hwm[sid] = std::max(slot_inplace_hwm[sid], (int)slot_inplace_toks[sid].size());
                try_spill_inplace_slot(sid, false);
            }
            slot_used[sid] = false;
            metrics_.clear_slot(sid);
            metrics_.update_cold_moe_metrics(collect_cold_moe_metrics(model_));
            metrics_.update_kv_usage(prefix_cache.total_blocks() - prefix_cache.free_block_count(),
                                     prefix_cache.total_blocks());
        };

        auto finish_active_at = [&](size_t idx,
                                    const std::string& err = "",
                                    int status = 500,
                                    const char* type = "server_error",
                                    const char* code = "internal_error",
                                    bool keep_inplace = true) {
            auto& r = active[idx];
            if (r->hit_snap_id >= 0) {
                prefix_cache.release_snapshot_pin(r->hit_snap_id);
                r->hit_snap_id = -1;
            }
            int sid = r->slot_id;
            r->mark_done(err, status, type, code);
            if (sid >= 0 && sid < max_slots) {
                release_slot(sid, keep_inplace);
            }
            active.erase(active.begin() + (ptrdiff_t)idx);
        };

        auto has_cancelled_active = [&]() -> bool {
            for (const auto& r : active) {
                if (r->check_cancelled()) return true;
            }
            return false;
        };

        auto reclaim_cancelled_active = [&]() {
            for (size_t idx = 0; idx < active.size(); ) {
                auto& r = active[idx];
                if (r->check_cancelled()) {
                    if (!r->prefill_done && r->prefill_initialized) {
                        rescue_prefill_checkpoint(r);
                    }
                    finish_active_at(idx);
                    continue;
                }
                ++idx;
            }
        };

        auto drain_all_requests = [&](const std::string& reason, int status,
                                      const char* type, const char* code) {
            if (admitting_req) {
                auto r = std::move(admitting_req);
                if (r->hit_snap_id >= 0) {
                    prefix_cache.release_snapshot_pin(r->hit_snap_id);
                    r->hit_snap_id = -1;
                }
                int sid = r->slot_id;
                metrics_.on_dequeue();
                r->mark_done(reason, status, type, code);
                if (sid >= 0 && sid < max_slots && slot_used[sid]) {
                    release_slot(sid, false);
                }
            }
            while (!active.empty()) {
                finish_active_at(active.size() - 1, reason, status, type, code, false);
            }
            drain_pending_requests(sched_mu_, pending_, reason, status, type, code);
            drain_pending_reap_requests(reason);
        };

        auto has_active_leader = [&]() -> bool {
            for (const auto& r : active) {
                if (!r->prefill_done && r->shared_checkpoint_pos > 0 && r->pos < r->shared_checkpoint_pos) {
                    return true;
                }
            }
            return false;
        };

#if !defined(WARPGRID_ROCM) && !defined(WARPGRID_METAL)
        {
            const char* skip_wu = std::getenv("WARPGRID_SKIP_WARMUP");
            bool do_warmup = !(skip_wu && skip_wu[0] == '1' && skip_wu[1] == 0);
            if constexpr (requires {
                    model_.forward_and_greedy((const int32_t*)nullptr, 1, 0, 0);
                    model_.commit_dspark_context(1, 0, 0);
                    model_.draft_tokens(0, 0, 1, (int32_t*)nullptr, 0);
                    model_.forward_batch_decode_greedy((const int32_t*)nullptr, (const int32_t*)nullptr,
                                                       (const int32_t*)nullptr, 2, (int32_t*)nullptr);
                    model_.forward_verify_greedy((const int32_t*)nullptr, 2, 1, (int32_t*)nullptr);
                    model_.forward_batch_verify_greedy((const int32_t*)nullptr, (const int32_t*)nullptr,
                                                       (const int32_t*)nullptr, 1, 2, (int32_t*)nullptr);
                    model_.reset_cache(0);
                    model_.supports_dspark_tree();
                    model_.has_dspark_confidence();
                    model_.max_dspark_slots();
                    model_.max_batch_tokens;
                    model_.max_seq_len;
                    model_.draft_k;
                    model_.dflash2_dir;
                }) {
            if (do_warmup && max_slots > 0 && model_.max_seq_len > 1) {
                try {
                    int max_wu_t = std::min({kMaxDraftTokens,
                                             model_.draft_k > 0 ? (model_.draft_k + 1) : 1,
                                             model_.max_batch_tokens, std::max(0, model_.max_seq_len - 1)});
                    int wu_b = std::min({kMaxDraftTokens, model_.draft_k, model_.max_batch_tokens,
                                         std::max(0, model_.max_seq_len - 1)});
                    if (max_wu_t >= 1) {
                        std::vector<int32_t> w_toks((size_t)std::max(kMaxDraftTokens, 32), 1);
                        std::vector<int32_t> w_out((size_t)std::max(kMaxDraftTokens, 32), 0);
                        std::vector<int32_t> w_drafts((size_t)std::max(kMaxDraftTokens, 32), 0);
                        bool wu_blocks_ok = true;
                        for (int ws = 0; ws < max_slots; ++ws) {
                            if (!ensure_blocks(ws, max_wu_t + 2)) { wu_blocks_ok = false; break; }
                        }
                        if (wu_blocks_ok) {
                            auto t_wu0 = std::chrono::steady_clock::now();
                            for (int ws = 0; ws < max_slots; ++ws) {
                                for (int rep = 0; rep < 2; ++rep) {
                                    model_.forward_and_greedy(w_toks.data(), 1, 0, ws);
                                }
                                model_.commit_dspark_context(1, 0, ws);
                            }
                            if (wu_b >= 1) {
                                for (int ws = 0; ws < max_slots; ++ws) {
                                    for (int wb = 1; wb <= wu_b; ++wb) {
                                        for (int rep = 0; rep < 2; ++rep) {
                                            model_.draft_tokens(w_toks[0], 1, wb, w_drafts.data(), ws);
                                        }
                                    }
                                }
                                if constexpr (requires(ModelT& m, const DFlash2SelectParams& sp, int32_t* d,
                                                       DraftTokenDist* q, int s) {
                                        m.draft_mtp_sampled_tokens(0, 0, 1, sp, d, q, s);
                                        m.supports_mtp_sampled_draft();
                                    }) {
                                    if (model_.supports_mtp_sampled_draft()) {
                                        DFlash2SelectParams wsp{};
                                        wsp.inv_temp = 1.0f;
                                        wsp.top_p = 1.0f;
                                        std::vector<int32_t> wsd((size_t)std::max(kMaxDraftTokens, 32), 0);
                                        std::vector<DraftTokenDist> wsq((size_t)std::max(kMaxDraftTokens, 32));
                                        for (int ws = 0; ws < max_slots; ++ws) {
                                            for (int wb = 1; wb <= wu_b; ++wb) {
                                                for (int rep = 0; rep < 2; ++rep) {
                                                    model_.draft_mtp_sampled_tokens(w_toks[0], 1, wb, wsp,
                                                                                    wsd.data(), wsq.data(), ws);
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            std::mt19937 w_rng(112358u);
                            for (int ws = 0; ws < max_slots; ++ws) {
                                for (int wt = 2; wt <= max_wu_t; ++wt) {
                                    for (int rep = 0; rep < 2; ++rep) {
                                        if constexpr (requires {
                                                model_.forward_batch_verify_greedy((const int32_t*)nullptr, (const int32_t*)nullptr,
                                                                                   (const int32_t*)nullptr, 1, 2, (int32_t*)nullptr); }) {
                                            int32_t w_slot = ws;
                                            int32_t w_pos = 1;
                                            model_.forward_batch_verify_greedy(w_toks.data(), &w_slot, &w_pos, 1, wt, w_out.data());
                                        } else {
                                            model_.forward_verify_greedy(w_toks.data(), wt, 1, w_out.data());
                                        }
                                    }
                                    if constexpr (requires(ModelT& m, const int32_t* t, int n, int p, float temp,
                                                           float top_p, std::mt19937& rng, int slot) {
                                            m.forward_verify_sampled(t, n, p, temp, top_p, rng, nullptr, 0,
                                                                     nullptr, 0.0f, nullptr, slot);
                                        }) {
                                        for (int rep = 0; rep < 2; ++rep) {
                                            (void)model_.forward_verify_sampled(
                                                w_toks.data(), wt, 1, 0.0f, 1.0f, w_rng, nullptr, 0,
                                                nullptr, 0.0f, nullptr, ws);
                                        }
                                    }
                                }
                            }
                            int w_batch_cap = std::min({max_slots, model_.max_batch_tokens, 8});
                            for (int wbatch = 2; wbatch <= w_batch_cap; ++wbatch) {
                                std::vector<int32_t> b_toks((size_t)wbatch, 1), b_slots((size_t)wbatch, 0),
                                                           b_pos((size_t)wbatch, 0), b_out((size_t)wbatch, 0);
                                for (int i = 0; i < wbatch; ++i) b_slots[(size_t)i] = i;
                                for (int rep = 0; rep < 2; ++rep) {
                                    model_.forward_batch_decode_greedy(b_toks.data(), b_slots.data(), b_pos.data(), wbatch, b_out.data());
                                }
                            }
                            if constexpr (requires(ModelT& m, const int32_t* t, std::vector<float>& l, int s, int p) {
                                    m.forward_logits(t, 1, p, l, s);
                                }) {
                                for (int ws = 0; ws < max_slots; ++ws) {
                                    std::vector<float> w_logits;
                                    for (int rep = 0; rep < 2; ++rep) {
                                        model_.forward_logits(w_toks.data(), 1, 0, w_logits, ws);
                                    }
                                }
                            }
                            for (int ws = 0; ws < max_slots; ++ws) {
                                model_.reset_cache(ws);
                                release_slot(ws, false);
                            }
                            double wu_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_wu0).count();
                            fprintf(stderr, "[server] warmed up & captured decode/spec CUDA graphs (slots=%d, T=1..%d, draft B=%d, batch B=2..%d) in %.1f ms\n",
                                    max_slots, max_wu_t, wu_b, w_batch_cap, wu_ms);
                        } else {
                            for (int ws = 0; ws < max_slots; ++ws) {
                                if (!slot_blocks[ws].empty()) release_slot(ws, false);
                            }
                        }
                    }
                } catch (const std::exception& e) {
                    fprintf(stderr, "[server] startup warmup skipped: %s\n", e.what());
                    for (int ws = 0; ws < max_slots; ++ws) {
                        try {
                            if (!slot_blocks[ws].empty()) release_slot(ws, false);
                        } catch (...) {}
                    }
                }
            }
            }
        }
#endif

        VcapCostTracker vcap_cost_tracker;
        if (vcap_parse_dense_prior_flag(std::getenv("WARPGRID_MG_VCAP_DENSE_PRIOR"))) {
            vcap_cost_tracker.set_dense_prior(true);
        }
        int long_prompt_waits = 0;
        const auto group_policy = ExactPrefillPolicy::load(model_);
        int group_waits = 0;
        if (group_policy.tokens || group_policy.yield)
            std::fprintf(stderr, "[warpgrid] exact prefill group_tokens=%d yield_decode=%d\n",
                         group_policy.tokens, int(group_policy.yield));
        const int prefill_coalesce_us =
            batch_prefill_enabled_compat(model_)
                ? parse_prefill_coalesce_us(std::getenv("WARPGRID_MG_PREFILL_COALESCE_US"))
                : 0;
        const bool prefill_coalesce_adaptive =
            prefill_coalesce_us > 0 &&
            muse_glimmer_parse_prefill_coalesce_adaptive(std::getenv("WARPGRID_MG_PREFILL_COALESCE_ADAPTIVE"));
        const size_t prefill_coalesce_target = (size_t)std::max(
            1, std::min(max_slots, batch_prefill_max_seqs_compat(model_) > 0
                                       ? batch_prefill_max_seqs_compat(model_)
                                       : max_slots));
        if (prefill_coalesce_us > 0)
            std::fprintf(stderr, "[warpgrid] prefill arrival coalesce_us=%d target=%zu adaptive=%d\n",
                         prefill_coalesce_us, prefill_coalesce_target, prefill_coalesce_adaptive ? 1 : 0);

        while (!stop_worker_) {
            {
                std::deque<std::shared_ptr<ReapDumpRequest>> reap_batch;
                {
                    std::lock_guard<std::mutex> lk(sched_mu_);
                    if (!pending_reap_.empty()) reap_batch.swap(pending_reap_);
                }
                for (auto& rr : reap_batch) {
                    std::string tsv;
                    std::string err;
                    try {
                        if constexpr (requires(ModelT& m, bool rst) { m.dump_reap_profile_tsv(rst); }) {
                            tsv = model_.dump_reap_profile_tsv(rr->reset);
                        } else {
                            err = "reap profiling not supported";
                        }
                    } catch (const std::exception& e) {
                        err = e.what();
                    }
                    std::lock_guard<std::mutex> rlk(rr->mu);
                    rr->tsv = std::move(tsv);
                    rr->error = std::move(err);
                    rr->done = true;
                    rr->cv.notify_all();
                }
            }
            reclaim_cancelled_active();
            const bool evict_triggered = mem_evict_requested_.exchange(false, std::memory_order_acq_rel);
            if (evict_triggered || stress_guard_.mem_throttled()) {
                bool evicted_any = false;
                for (int s = 0; s < max_slots; ++s) {
                    if (slot_used[s]) continue;
                    if (!slot_blocks[s].empty() || (use_inplace_cache && !slot_inplace_toks[s].empty())) {
                        if (use_inplace_cache) try_spill_inplace_slot(s, false);
                        prefix_cache.release_slot_blocks(slot_blocks[s]);
                        if (use_inplace_cache) {
                            slot_inplace_toks[s].clear();
                            slot_inplace_hwm[s] = 0;
                            slot_inplace_min_swa[s] = 0;
                            slot_inplace_spillable[s] = false;
                        }
                        slot_dspark_valid[s] = false;
                        slot_dspark_start[s] = -1;
                        slot_dspark_written[s] = 0;
                        if constexpr (requires(ModelT& m, int slot) { m.clear_slot_block_table(slot); }) {
                            model_.clear_slot_block_table(s);
                        }
                        model_.reset_cache(s);
                        evicted_any = true;
                    }
                }
                if (!use_inplace_cache && active.empty() &&
                    prefix_cache.free_block_count() < prefix_cache.total_blocks()) {
                    for (int s = 0; s < max_slots; ++s) {
                        slot_blocks[s].clear();
                        slot_dspark_valid[s] = false;
                        slot_dspark_start[s] = -1;
                        slot_dspark_written[s] = 0;
                        if constexpr (requires(ModelT& m, int slot) { m.clear_slot_block_table(slot); }) {
                            model_.clear_slot_block_table(s);
                        }
                        model_.reset_cache(s);
                    }
                    if constexpr (requires(ModelT& m) { m.clear_boundary_snapshots(); }) {
                        model_.clear_boundary_snapshots();
                    }
                    prefix_cache.init(model_.num_kv_blocks, model_.num_snapshots);
                    evicted_any = true;
                }
                if (evicted_any) {
                    metrics_.update_kv_usage(prefix_cache.total_blocks() - prefix_cache.free_block_count(),
                                             prefix_cache.total_blocks());
                }
            }
            // 1. Admit pending requests into free slots using cross-slot paged RadixPrefixCache!
            {
                std::unique_lock<std::mutex> lk(sched_mu_);
                if (active.empty() && pending_.empty() && pending_reap_.empty()) {
                    sched_cv_.wait(lk, [&]() {
                        return stop_worker_ || !pending_.empty() || !pending_reap_.empty() ||
                               kv_trim_requested_.load(std::memory_order_acquire) ||
                               mem_evict_requested_.load(std::memory_order_acquire);
                    });
                    if (stop_worker_) break;
                }
                if (active.empty() && kv_trim_requested_.exchange(false, std::memory_order_acq_rel)) {
                    for (int s = 0; s < max_slots; ++s) {
                        slot_used[s] = false;
                        slot_blocks[s].clear();
                        slot_inplace_toks[s].clear();
                        slot_inplace_hwm[s] = 0;
                        slot_inplace_min_swa[s] = 0;
                        slot_inplace_spillable[s] = false;
                        slot_dspark_valid[s] = false;
                        slot_dspark_written[s] = 0;
                        if constexpr (requires(ModelT& m, int slot) { m.clear_slot_block_table(slot); }) {
                            model_.clear_slot_block_table(s);
                        }
                        model_.reset_cache(s);
                    }
                    if constexpr (requires(ModelT& m) { m.clear_boundary_snapshots(); }) {
                        model_.clear_boundary_snapshots();
                    }
                    prefix_cache.init(model_.num_kv_blocks, model_.num_snapshots);
                    metrics_.update_kv_usage(prefix_cache.total_blocks() - prefix_cache.free_block_count(),
                                             prefix_cache.total_blocks());
                }
                if (active.empty() && pending_.empty() && !pending_reap_.empty()) continue;
#ifdef WARPGRID_BENCH_COHORT
                // Bound the wait even if a benchmark client disconnects. The
                // analyzer rejects a partial or misordered cohort.
                if (active.empty() && !pending_.empty() && pending_.front()->cohort_id >= 0) {
                    sched_cv_.wait_for(lk, std::chrono::seconds(10), [&]() {
                        return stop_worker_ || pending_.size() >= 16;
                    });
                    if (stop_worker_) break;
                    for (const auto& queued : pending_)
                        std::fprintf(stderr, "[cohort] Q %lld %d %llu\n", cohort_us(), queued->cohort_id,
                                     static_cast<unsigned long long>(queued->req_id));
                }
#endif
                if (prefill_coalesce_us > 0 && active.empty() && !pending_.empty() &&
                    pending_.size() < prefill_coalesce_target) {
                    const auto now_t0 = std::chrono::steady_clock::now();
                    const auto full_deadline = now_t0 + std::chrono::microseconds(prefill_coalesce_us);
                    const int probe_us =
                        muse_glimmer_prefill_coalesce_probe_us(prefill_coalesce_us, prefill_coalesce_adaptive);
                    auto cur_deadline = (prefill_coalesce_adaptive && pending_.size() == 1)
                                            ? (now_t0 + std::chrono::microseconds(probe_us))
                                            : full_deadline;
                    while (!stop_worker_ && pending_.size() < prefill_coalesce_target) {
                        const size_t seen = pending_.size();
                        if (std::chrono::steady_clock::now() >= cur_deadline) break;
                        sched_cv_.wait_until(lk, cur_deadline, [&]() {
                            return stop_worker_ || pending_.size() != seen;
                        });
                        if (prefill_coalesce_adaptive && pending_.size() >= 2) {
                            cur_deadline = full_deadline;
                        }
                    }
                    if (stop_worker_) break;
                }
                prune_cancelled_pending_locked(pending_);
                if (!pending_.empty() && has_cancelled_active()) {
                    lk.unlock();
                    reclaim_cancelled_active();
                    lk.lock();
                    prune_cancelled_pending_locked(pending_);
                }
                const bool pc_enabled = (model_.num_snapshots > 0 && model_.num_kv_blocks > 0);
                const bool is_draining = draining_.load(std::memory_order_acquire);
                const auto admit_now = std::chrono::steady_clock::now();
                while (!stop_worker_ && !pending_.empty() && (int)active.size() < max_slots && !has_active_leader() &&
                       stress_guard_.allow_slot_admission(active.size())) {
                    int first_free = -1;
                    for (int s = 0; s < max_slots; ++s) {
                        if (!slot_used[s]) { first_free = s; break; }
                    }
                    if (first_free < 0) break;

                    // Pick the pending request with the smallest aging-adjusted remaining uncached prefill
                    // (short/cached prompts stay fast while aging prevents starvation of long prompts).
                    size_t best_idx = 0;
                    int64_t best_score = std::numeric_limits<int64_t>::max();
                    int best_peek_hit = 0;
                    int best_slot = first_free;
                    const auto now_admit = std::chrono::steady_clock::now();
                    for (size_t i = 0; i < pending_.size(); ++i) {
                        const auto& cview = pending_[i]->cache_keys;
                        int hit = 0;
                        int chosen_slot = first_free;
                        if (use_inplace_cache) {
                            int best_s_hit = -1;
                            size_t best_s_len = std::numeric_limits<size_t>::max();
                            for (int s = 0; s < max_slots; ++s) {
                                if (slot_used[s]) continue;
                                int hwm = std::max(slot_inplace_hwm[s], (int)slot_inplace_toks[s].size());
                                int sh = match_inplace_slot_prefix_lcp(slot_inplace_toks[s], cview, inplace_max_trunc);
                                if (inplace_max_trunc > 0 && sh > 0 && sh < hwm - inplace_max_trunc) sh = 0;
                                if (sh > 0 && slot_inplace_min_swa[s] > 0) {
                                    int swa = model_.cfg.sliding_window_size;
                                    int need_earliest = (swa > 0) ? std::max(0, sh - swa) : 0;
                                    if (need_earliest < slot_inplace_min_swa[s]) sh = 0;
                                }
                                size_t slen = slot_inplace_toks[s].size();
                                if (sh > best_s_hit || (sh == best_s_hit && slen < best_s_len)) {
                                    best_s_hit = sh;
                                    best_s_len = slen;
                                    chosen_slot = s;
                                }
                            }
                            hit = std::max(0, best_s_hit);
                            if (ssd_spill_enabled && pending_[i]->images.empty() && pending_[i]->num_loops == 0) {
                                int ssd_h = ssd_slot_cache_->peek_best_match(pending_[i]->prompt_ids, kSsdMinSpillTokens);
                                if (ssd_h > hit) hit = ssd_h;
                            }
                        } else {
                            hit = prefix_cache.peek_prefix_hit(cview);
                            bool deferred = false;
                            const int64_t defer_elapsed_ms = pending_[i]->shared_defer_started
                                ? std::chrono::duration_cast<std::chrono::milliseconds>(
                                      admit_now - pending_[i]->shared_defer_since).count()
                                : 0;
                            for (auto& ar : active) {
                                int lcp = compute_lcp_aligned(cview, ar->cache_keys);
                                if (should_defer_for_active_prefill(
                                        pc_enabled,
                                        is_draining,
                                        ar->prefill_done,
                                        ar->cancelled.load(std::memory_order_relaxed),
                                        lcp,
                                        hit,
                                        ar->pos,
                                        defer_elapsed_ms)) {
                                    if (ar->prefill_initialized) {
                                        if (lcp < (int)ar->prompt_ids.size()) {
                                            auto it = std::lower_bound(
                                                ar->cp_positions.begin() + (ptrdiff_t)ar->cp_idx,
                                                ar->cp_positions.end(), lcp);
                                            if (it == ar->cp_positions.end() || *it != lcp) {
                                                ar->cp_positions.insert(it, lcp);
                                            }
                                        }
                                    } else if (lcp > ar->shared_checkpoint_pos) {
                                        ar->shared_checkpoint_pos = lcp;
                                    }
                                    deferred = true;
                                    break;
                                }
                            }
                            if (deferred) {
                                if (!pending_[i]->shared_defer_started) {
                                    pending_[i]->shared_defer_started = true;
                                    pending_[i]->shared_defer_since = admit_now;
                                }
                                continue;
                            }
                        }
                        int64_t rem = static_cast<int64_t>(pending_[i]->prompt_ids.size()) - hit;
                        double wait_ms = std::chrono::duration<double, std::milli>(now_admit - pending_[i]->t_start).count();
                        int64_t score = aging_adjusted_prefill_score(rem, wait_ms);
                        if (score < best_score) {
                            best_score = score;
                            best_idx = i;
                            best_peek_hit = hit;
                            best_slot = chosen_slot;
                        }
                    }
                    if (best_score == std::numeric_limits<int64_t>::max()) break;

                    auto req = pending_[best_idx];
                    const auto& req_cview = req->cache_keys;
                    int peek_hit = best_peek_hit;
                    int shared_lcp = 0;
                    if (!use_inplace_cache) {
                        for (size_t j = 0; j < pending_.size(); ++j) {
                            if (j == best_idx) continue;
                            const auto& other_cview = pending_[j]->cache_keys;
                            int lcp = compute_lcp_aligned(req_cview, other_cview);
                            if (lcp > peek_hit && lcp > shared_lcp) shared_lcp = lcp;
                        }
                    }

                    admitting_req = req;
                    pending_.erase(pending_.begin() + (ptrdiff_t)best_idx);
                    if (use_inplace_cache) {
                        int hwm = std::max(slot_inplace_hwm[best_slot], (int)slot_inplace_toks[best_slot].size());
                        int inplace_hit = match_inplace_slot_prefix_lcp(slot_inplace_toks[best_slot], req_cview, inplace_max_trunc);
                        if (inplace_max_trunc > 0 && inplace_hit > 0 && inplace_hit < hwm - inplace_max_trunc) inplace_hit = 0;
                        if (inplace_hit > 0 && slot_inplace_min_swa[best_slot] > 0) {
                            int swa = model_.cfg.sliding_window_size;
                            int need_earliest = (swa > 0) ? std::max(0, inplace_hit - swa) : 0;
                            if (need_earliest < slot_inplace_min_swa[best_slot]) inplace_hit = 0;
                        }
                        const int ssd_hit = (ssd_spill_enabled && req->images.empty() && req->num_loops == 0)
                            ? ssd_slot_cache_->peek_best_match(req->prompt_ids, kSsdMinSpillTokens) : 0;
                        bool restored_ssd = false;
                        if (ssd_spill_enabled && req->images.empty() && req->num_loops == 0 &&
                            ssd_hit >= kSsdMinSpillTokens && ssd_hit >= inplace_hit + kSsdMinGainTokens) {
                            int evict_sid = best_slot;
                            size_t evict_len = std::numeric_limits<size_t>::max();
                            for (int s = 0; s < max_slots; ++s) {
                                if (slot_used[s]) continue;
                                if (slot_inplace_toks[s].size() < evict_len) {
                                    evict_len = slot_inplace_toks[s].size();
                                    evict_sid = s;
                                }
                            }
                            lk.unlock();
                            try_spill_inplace_slot(evict_sid, false);
                            auto t_imp0 = std::chrono::steady_clock::now();
                            std::vector<int32_t> snap_toks;
                            std::vector<uint8_t> snap_payload;
                            if (ssd_slot_cache_->load_best_match(req->prompt_ids, snap_toks, snap_payload, kSsdMinSpillTokens) &&
                                !snap_toks.empty() && snap_toks.size() < req->prompt_ids.size() &&
                                try_import_slot_state(evict_sid, (int)snap_toks.size(), snap_payload)) {
                                best_slot = evict_sid;
                                slot_inplace_toks[best_slot].resize(snap_toks.size());
                                for (size_t k = 0; k < snap_toks.size(); ++k) {
                                    slot_inplace_toks[best_slot][k] = static_cast<int64_t>(snap_toks[k]);
                                }
                                slot_inplace_hwm[best_slot] = (int)snap_toks.size();
                                int swa = model_.cfg.sliding_window_size;
                                slot_inplace_min_swa[best_slot] = (swa > 0 && (int)snap_toks.size() > swa)
                                    ? ((int)snap_toks.size() - swa) : 0;
                                slot_inplace_spillable[best_slot] = true;
                                slot_dspark_valid[best_slot] = false;
                                slot_dspark_start[best_slot] = -1;
                                slot_dspark_written[best_slot] = 0;
                                restored_ssd = true;
                                double imp_ms = std::chrono::duration<double, std::milli>(
                                    std::chrono::steady_clock::now() - t_imp0).count();
                                fprintf(stderr, "[warpgrid-ssd] restored slot %d: %zu/%zu tokens (%.1f MiB) in %.1f ms\n",
                                        best_slot, snap_toks.size(), req->prompt_ids.size(),
                                        (double)snap_payload.size() / (1024.0 * 1024.0), imp_ms);
                            }
                            lk.lock();
                        }
                        if (!restored_ssd && ssd_spill_enabled && slot_inplace_spillable[best_slot] &&
                            slot_inplace_toks[best_slot].size() >= (size_t)kSsdMinSpillTokens &&
                            (inplace_hit == 0 || slot_inplace_toks[best_slot].size() > (size_t)inplace_hit + (size_t)kSsdMinGainTokens)) {
                            lk.unlock();
                            try_spill_inplace_slot(best_slot, false);
                            lk.lock();
                        }
                        if (req->cancelled.load(std::memory_order_relaxed)) {
                            admitting_req.reset();
                            metrics_.on_dequeue();
                            req->mark_done();
                            continue;
                        }
                        slot_used[best_slot] = true;
                        req->slot_id = best_slot;
                        req->hit_snap_id = -1;
                        req->shared_checkpoint_pos = 0;
                        if (restored_ssd) {
                            req->cached_tokens = (int)slot_inplace_toks[best_slot].size();
                            req->in_place_hit = false;
                        } else if (inplace_hit > 0) {
                            slot_inplace_hwm[best_slot] = hwm;
                            slot_inplace_toks[best_slot].resize(inplace_hit);
                            slot_inplace_spillable[best_slot] = (req->images.empty() && req->num_loops == 0);
                            req->cached_tokens = inplace_hit;
                            req->in_place_hit = true;
                        } else {
                            prefix_cache.release_slot_blocks(slot_blocks[best_slot]);
                            slot_inplace_toks[best_slot].clear();
                            slot_inplace_hwm[best_slot] = 0;
                            slot_inplace_min_swa[best_slot] = 0;
                            slot_inplace_spillable[best_slot] = (req->images.empty() && req->num_loops == 0);
                            slot_dspark_valid[best_slot] = false;
                            slot_dspark_start[best_slot] = -1;
                            slot_dspark_written[best_slot] = 0;
                            req->cached_tokens = 0;
                            req->in_place_hit = false;
                        }
                        if (ssd_profile_dirty_) {
                            ssd_profile_dirty_ = false;
                            publish_runtime_profile();
                        }
                    } else {
                        PrefixMatch match = prefix_cache.acquire_prefix(req_cview);
                        if (model_.ssd_cache_enabled() &&
                            match.hit_tokens + kKvBlockSize <= (int)req_cview.size()) {
                            lk.unlock();
                            if (match.hit_tokens == 0) {
                                if (model_.import_prefix_from_ssd(req_cview, prefix_cache, match) &&
                                    match.snap_id >= 0 && match.snap_id < (int)snap_dspark_valid.size()) {
                                    snap_dspark_valid[match.snap_id] = false;
                                    snap_dspark_pos[match.snap_id] = 0;
                                }
                            } else {
                                PrefixMatch ssd_match;
                                if (model_.import_prefix_from_ssd(req_cview, prefix_cache, ssd_match) &&
                                    ssd_match.hit_tokens > match.hit_tokens) {
                                    if (match.snap_id >= 0) prefix_cache.release_snapshot_pin(match.snap_id);
                                    prefix_cache.release_slot_blocks(match.phys_blocks);
                                    match = std::move(ssd_match);
                                    if (match.snap_id >= 0 && match.snap_id < (int)snap_dspark_valid.size()) {
                                        snap_dspark_valid[match.snap_id] = false;
                                        snap_dspark_pos[match.snap_id] = 0;
                                    }
                                } else {
                                    if (ssd_match.snap_id >= 0) prefix_cache.release_snapshot_pin(ssd_match.snap_id);
                                    if (!ssd_match.phys_blocks.empty()) prefix_cache.release_slot_blocks(ssd_match.phys_blocks);
                                }
                            }
                            lk.lock();
                        }
                        slot_used[first_free] = true;
                        slot_blocks[first_free] = std::move(match.phys_blocks);
                        req->slot_id = first_free;
                        req->cached_tokens = match.hit_tokens;
                        req->hit_snap_id = match.snap_id;
                        req->in_place_hit = false;
                        if (shared_lcp > req->shared_checkpoint_pos) {
                            req->shared_checkpoint_pos = shared_lcp;
                        }
                    }
                    int admitted_slot = req->slot_id;
                    if (!slot_blocks[admitted_slot].empty()) {
                        model_.set_slot_block_table(admitted_slot, slot_blocks[admitted_slot].data(),
                                                    (int)slot_blocks[admitted_slot].size());
                    }
#ifdef WARPGRID_BENCH_COHORT
                    if (req->cohort_id >= 0)
                        std::fprintf(stderr, "[cohort] A %lld %d %llu %d %zu %d %u\n",
                                     cohort_us(), req->cohort_id, static_cast<unsigned long long>(req->req_id),
                                     admitted_slot, req->prompt_ids.size(), req->cached_tokens, req->seed);
#endif
                    active.push_back(req);
                    admitting_req.reset();
                    metrics_.on_dequeue();
                    publish_slot(req);
                    if (shared_lcp > peek_hit) {
                        // Break so leader prefills & checkpoints shared_lcp before admitting followers
                        break;
                    }
                }
            }

            // 2. Chunked Prefill Interleaving:
            //    - Finish any tiny remaining prefills (<= 1 chunk, e.g. cache hits & short prompts) immediately.
            //    - If any request just finished prefill (generated < 4), go straight to decode so it emits
            //      its first visible SSE token without waiting behind a cold 30K prefill chunk.
            //    - Otherwise run ONE prefill chunk (max_chunk) on ONE prefilling request (leader first),
            //      then interleave batched decode steps for all ready-to-decode slots!
            int chunk = model_.max_batch_tokens;
            const int dyn_cap = dynamic_prefill_chunk_cap_.load(std::memory_order_acquire);
            if (dyn_cap > 0 && dyn_cap < chunk) chunk = dyn_cap;
            chunk = stress_guard_.effective_prefill_chunk(chunk);
            bool defer_heavy_for_ttft = false;
            size_t prefilling_cnt = 0;
            size_t decoding_cnt = 0;
            for (const auto& r : active) {
                if (r->prefill_done) {
                    ++decoding_cnt;
                    if (r->generated < 4) defer_heavy_for_ttft = true;
                } else {
                    ++prefilling_cnt;
                }
            }
            int max_heavy_chunks = max_heavy_prefill_chunks_per_iter(prefilling_cnt, decoding_cnt);
            int heavy_chunks_done = 0;
            int stop_limit = 0;
            if constexpr (requires(const ModelT& m) { m.prefill_tokens_while_decoding(); }) {
                stop_limit = model_.prefill_tokens_while_decoding();
            }
            auto stop = group_policy.begin_round(chunk, stop_limit, decoding_cnt > 0);

            for (size_t idx = 0; idx < active.size(); ) {
                auto& r = active[idx];
                if (r->prefill_done || r->prefill_initialized) { ++idx; continue; }
                if (r->check_cancelled()) {
                    // No rescue here: prefill never started, so r->pos is still 0.
                    finish_active_at(idx);
                    continue;
                }
                int plen = (int)r->prompt_ids.size();
                int clamped_max_tokens = clamp_max_tokens(plen, r->max_tokens, model_.max_seq_len);
                if (clamped_max_tokens <= 0) {
                    finish_active_at(idx, format_context_length_exceeded_message(plen, model_.max_seq_len),
                                     400, "invalid_request_error", "context_length_exceeded", true);
                    continue;
                }
                r->max_tokens = clamped_max_tokens;
                if (!ensure_blocks(r->slot_id, plen)) {
                    finish_active_at(idx, "KV cache block pool exhausted",
                                     503, "server_error", "kv_cache_exhausted", false);
                    continue;
                }
                bool restored_df2 = false;
                if (r->in_place_hit) {
                    r->pos = r->cached_tokens;
                } else if (r->cached_tokens > 0) {
                    int32_t hsid = r->hit_snap_id;
                    bool restore_ok = true;
                    if constexpr (requires { model_.restore_boundary_snapshot_checked(r->slot_id, hsid); }) {
                        restore_ok = model_.restore_boundary_snapshot_checked(r->slot_id, hsid);
                    } else if constexpr (std::is_same_v<decltype(model_.restore_boundary_snapshot(r->slot_id, hsid)), bool>) {
                        restore_ok = model_.restore_boundary_snapshot(r->slot_id, hsid);
                    } else {
                        model_.restore_boundary_snapshot(r->slot_id, hsid);
                    }
                    prefix_cache.release_snapshot_pin(hsid);
                    r->hit_snap_id = -1;
                    if (!restore_ok) {
                        prefix_cache.invalidate_snapshot(hsid);
                        if (hsid >= 0 && hsid < (int)snap_dspark_valid.size()) {
                            snap_dspark_valid[hsid] = false;
                            snap_dspark_pos[hsid] = 0;
                        }
                        prefix_cache.release_slot_blocks(slot_blocks[r->slot_id]);
                        r->cached_tokens = 0;
                        if (!ensure_blocks(r->slot_id, plen)) {
                            finish_active_at(idx, "KV cache block pool exhausted",
                                             503, "server_error", "kv_cache_exhausted", false);
                            continue;
                        }
                        model_.reset_cache(r->slot_id);
                        slot_dspark_valid[r->slot_id] = false;
                        slot_dspark_start[r->slot_id] = -1;
                        slot_dspark_written[r->slot_id] = 0;
                        r->pos = 0;
                    } else {
                        bool is_ngram_spec = false;
                        if constexpr (requires(const ModelT& m) { m.spec_ngram; }) {
                            is_ngram_spec = model_.spec_ngram && model_.dflash2_dir.empty();
                        }
                        const auto restore_spec_caps = speculative_capabilities(model_);
                        restored_df2 = is_ngram_spec
                            ? (r->slot_id < restore_spec_caps.max_dspark_slots && restore_spec_caps.draft_k > 0)
                            : can_resume_dflash2_from_snapshot(
                                  restore_spec_caps.has_external_dflash2,
                                  r->slot_id,
                                  restore_spec_caps.max_dspark_slots,
                                  restore_spec_caps.draft_k,
                                  hsid,
                                  r->cached_tokens,
                                  snap_dspark_valid,
                                  snap_dspark_pos);
                        slot_dspark_valid[r->slot_id] = restored_df2;
                        const int swa_r = restore_spec_caps.dspark_swa_window;
                        slot_dspark_start[r->slot_id] = restored_df2 ? ((swa_r > 0) ? std::max(0, r->cached_tokens - swa_r) : 0) : -1;
                        slot_dspark_written[r->slot_id] = restored_df2 ? r->cached_tokens : 0;
                        r->pos = r->cached_tokens;
                    }
                } else {
                    model_.reset_cache(r->slot_id);
                    r->pos = 0;
                }
                if constexpr (requires(ModelT& m, int s, int k) { m.set_slot_num_loops(s, k); }) {
                    if (r->num_loops > 0) {
                        model_.set_slot_num_loops(r->slot_id, r->num_loops);
                    }
                }
                const auto prefill_spec_caps = speculative_capabilities(model_);
                if constexpr (requires(ModelT& m, int slot, const int32_t* p, int n) { m.spec_seed_history(slot, p, n); }) {
                    if (r->cached_tokens > 0 &&
                        model_.spec_seed_history(r->slot_id, r->prompt_ids.data(), r->cached_tokens)) {
                        restored_df2 = true;
                        slot_dspark_valid[r->slot_id] = true;
                        const int swa_s = prefill_spec_caps.dspark_swa_window;
                        slot_dspark_start[r->slot_id] = (swa_s > 0) ? std::max(0, r->cached_tokens - swa_s) : 0;
                        slot_dspark_written[r->slot_id] = r->cached_tokens;
                    }
                }
                if (!r->images.empty() && has_image_tokens_at_or_after(r->prompt_ids, tok_.image_token_id, r->pos)) {
                    try {
                        model_.prepare_slot_vision(r->slot_id, r->images, r->prompt_ids, tok_.image_token_id);
                    } catch (const std::exception& e) {
                        finish_active_at(idx, e.what(), 400, "invalid_request_error", "vision_error", false);
                        continue;
                    }
                } else {
                    model_.clear_slot_vision(r->slot_id);
                    if (!r->images.empty()) {
                        try_prepare_slot_mrope(model_, r->slot_id, r->images, r->prompt_ids, tok_.image_token_id);
                    }
                }
                r->can_commit_ds = false;
                if (r->slot_id < prefill_spec_caps.max_dspark_slots && prefill_spec_caps.draft_k > 0) {
                    int df2_swa = prefill_spec_caps.dspark_swa_window;
                    int df2_cap = std::max(df2_swa, prefill_spec_caps.dspark_kv_cap);
                    if (r->cached_tokens == 0) {
                        slot_dspark_valid[r->slot_id] = true;
                        slot_dspark_start[r->slot_id] = -1;
                        slot_dspark_written[r->slot_id] = 0;
                        r->can_commit_ds = true;
                    } else if ((r->in_place_hit || restored_df2) && slot_dspark_valid[r->slot_id] &&
                               can_resume_dspark_in_place(slot_dspark_start[r->slot_id], slot_dspark_written[r->slot_id], r->cached_tokens, plen, df2_swa, df2_cap)) {
                        slot_dspark_written[r->slot_id] = r->cached_tokens;
                        r->can_commit_ds = true;
                    } else if (df2_swa > 0 && (plen - r->cached_tokens) >= df2_swa) {
                        slot_dspark_valid[r->slot_id] = false;
                        slot_dspark_start[r->slot_id] = -1;
                        slot_dspark_written[r->slot_id] = r->cached_tokens;
                        r->can_commit_ds = true;
                    }
                }
                bool unhashed_images = !r->images.empty() && r->cache_keys.empty();
                int cache_lim = unhashed_images
                    ? cacheable_text_prefix_len(r->prompt_ids, tok_.image_token_id, true)
                    : plen;
                r->cp_shared = (!use_inplace_cache && r->shared_checkpoint_pos > r->pos &&
                                r->shared_checkpoint_pos <= cache_lim && r->shared_checkpoint_pos < plen)
                    ? r->shared_checkpoint_pos : 0;
                r->cp_positions = !use_inplace_cache
                    ? plan_prefill_checkpoints(plen, cache_lim, r->pos, r->cp_shared, unhashed_images,
                                               model_.num_snapshots, r->system_checkpoint_pos)
                    : std::vector<int>{};
                r->cp_idx = 0;
                r->prefill_initialized = true;
                ++idx;
            }

            const auto is_long_prompt = [&](const auto& r) {
                return !r->prefill_done && static_cast<int>(r->prompt_ids.size()) - r->pos > stop.short_prompt();
            };
            if (stop.long_turn_due(long_prompt_waits)) {
                const bool leader_active = has_active_leader();
                for (const auto& r : active) {
                    const bool can_read = !leader_active || (r->cp_shared > 0 && r->pos < r->cp_shared);
                    if (can_read && is_long_prompt(r) && !r->cancelled.load(std::memory_order_relaxed)) stop.give_long_turn();
                }
            }

            if (model_.supports_ragged_prefill() && !stop.long_first()) {
                while (true) {
                    std::vector<RaggedPrefillCandidate> cands;
                    std::vector<int> cand_lens(active.size(), 0);
                    bool leader_active = has_active_leader();
                    for (size_t idx = 0; idx < active.size(); ++idx) {
                        auto& r = active[idx];
                        if (r->prefill_done || r->cancelled.load(std::memory_order_relaxed) || r->grammar_active() || r->needs_host_logits()) continue;
                        int plen = (int)r->prompt_ids.size();
                        int p = r->pos;
                        int rem = plen - p;
                        bool is_tiny = (rem <= stop.short_prompt());
                        bool is_leader = (r->cp_shared > 0 && p < r->cp_shared);
                        int n = std::min(stop.short_prompt(), rem);
                        int next_cp = (r->cp_idx < r->cp_positions.size()) ? r->cp_positions[r->cp_idx] : 0;
                        if (next_cp > 0 && p < next_cp && p + n > next_cp) {
                            n = next_cp - p;
                        }
                        cand_lens[idx] = n;
                        bool eligible = is_tiny && (!leader_active || is_leader);
                        cands.push_back({idx, n, !r->images.empty(), false, eligible});
                    }
                    auto sel = plan_ragged_prefill_batch(cands, stop.left(stop.short_prompt()), model_.cfg.sliding_window_size, max_slots);
                    if (sel.empty()) break;

                    int B = (int)sel.size();
                    std::vector<int32_t> h_tokens;
                    std::vector<int32_t> h_tok_slots;
                    std::vector<int32_t> h_tok_pos;
                    std::vector<int32_t> h_slots(B);
                    std::vector<int32_t> h_offsets(B + 1, 0);
                    std::vector<int32_t> h_out(B, 0);
                    std::vector<float> b_temps(B), b_top_ps(B), b_min_ps(B);
                    std::vector<int> b_top_ks(B);
                    std::vector<std::mt19937*> b_rngs(B);
                    bool any_stoch = false;
                    for (int b = 0; b < B; ++b) {
                        auto& r = active[sel[b]];
                        int p = r->pos;
                        int n = cand_lens[sel[b]];
                        h_slots[b] = r->slot_id;
                        h_offsets[b] = (int32_t)h_tokens.size();
                        bool is_final_chunk = (p + n == (int)r->prompt_ids.size());
                        b_temps[b] = is_final_chunk ? r->temperature : 0.0f;
                        b_top_ps[b] = r->top_p;
                        b_top_ks[b] = r->top_k;
                        b_min_ps[b] = is_final_chunk ? r->min_p : 0.0f;
                        b_rngs[b] = &r->rng;
                        if (b_temps[b] > 0.0f) any_stoch = true;
                        for (int t = 0; t < n; ++t) {
                            h_tokens.push_back(r->prompt_ids[p + t]);
                            h_tok_slots.push_back(r->slot_id);
                            h_tok_pos.push_back(p + t);
                        }
                    }
                    h_offsets[B] = (int32_t)h_tokens.size();

                    int min_pos = h_tok_pos[0];
                    for (int t = 1; t < h_offsets[B]; ++t) min_pos = std::min(min_pos, h_tok_pos[t]);
                    int common_pages = use_inplace_cache ? 0
                        : compute_common_prefix_pages(slot_blocks, h_slots.data(), B, min_pos, model_.cfg.rel_extent);
                    model_.set_common_prefix_pages(common_pages);

                    model_.forward_ragged_prefill_greedy(
                        h_tokens.data(), h_tok_slots.data(), h_tok_pos.data(),
                        h_slots.data(), h_offsets.data(), B, h_offsets[B], h_out.data(),
                        any_stoch ? b_temps.data() : nullptr,
                        any_stoch ? b_top_ps.data() : nullptr,
                        any_stoch ? b_top_ks.data() : nullptr,
                        any_stoch ? b_rngs.data() : nullptr,
                        any_stoch ? b_min_ps.data() : nullptr);

                    stop.read(h_offsets[B]);
                    std::vector<size_t> finished_indices;
                    for (int b = 0; b < B; ++b) {
                        size_t aidx = sel[b];
                        auto& r = active[aidx];
                        int plen = (int)r->prompt_ids.size();
                        int p = r->pos;
                        int n = cand_lens[aidx];
                        bool last = (p + n == plen);
                        if (use_inplace_cache) {
                            const auto& cvec = r->cache_keys;
                            slot_inplace_toks[r->slot_id].insert(
                                slot_inplace_toks[r->slot_id].end(),
                                cvec.begin() + p,
                                cvec.begin() + p + n);
                        }
                        if (r->can_commit_ds) {
                            const auto batch_pf_caps = speculative_capabilities(model_);
                            int df2_swa = batch_pf_caps.dspark_swa_window;
                            int next_cp_target = (r->cp_idx < r->cp_positions.size() && r->cp_positions[r->cp_idx] > 0)
                                                 ? std::min(plen, r->cp_positions[r->cp_idx]) : plen;
                            const auto cw = plan_dspark_prefill_commit(p, n, next_cp_target, df2_swa);
                            if (cw.should_commit) {
                                commit_dspark_context_compat(model_, cw.commit_count, cw.commit_start_pos, r->slot_id, h_offsets[b] + cw.skip);
                                if (slot_dspark_start[r->slot_id] < 0) slot_dspark_start[r->slot_id] = cw.commit_start_pos;
                                slot_dspark_written[r->slot_id] = p + n;
                                if (!slot_dspark_valid[r->slot_id] && df2_swa > 0 &&
                                    (p + n - slot_dspark_start[r->slot_id]) >= std::min(p + n, df2_swa)) {
                                    slot_dspark_valid[r->slot_id] = true;
                                }
                                r->dspark_ready = slot_dspark_valid[r->slot_id];
                            }
                        }
                        p += n;
                        r->pos = p;
                        publish_slot(r);
                        int next_cp = (r->cp_idx < r->cp_positions.size()) ? r->cp_positions[r->cp_idx] : 0;
                        if (next_cp > 0 && p == next_cp) {
                            r->cp_idx++;
                            publish_checkpoint(r, p);
                        }
                        if (last) {
                            int32_t first_tok = h_out[b];
                            r->prefill_done = true;
                            r->last_tok = first_tok;
                            r->think_tracker.on_token(first_tok);
                            r->pap_ace.on_token(first_tok);
                            r->dry_tracker.on_token(first_tok);
                            r->penalty_tracker.on_token(first_tok);
                            r->generated = 1;
                            r->push_token(first_tok);
                            publish_slot(r);
                            defer_heavy_for_ttft = true;
                            stop.slot_writes();
                            if (tok_.is_stop_token(first_tok) || r->generated >= r->max_tokens) {
                                finished_indices.push_back(aidx);
                            }
                        }
                    }
                    for (auto it = finished_indices.rbegin(); it != finished_indices.rend(); ++it) {
                        auto& r = active[*it];
                        r->mark_done();
                        release_slot(r->slot_id);
                        active.erase(active.begin() + (ptrdiff_t)(*it));
                    }
                }
            }

            const auto unread_short_tokens = [&] {
                int tokens = 0;
                for (const auto& r : active) {
                    const int rest = r->prefill_done ? 0 : static_cast<int>(r->prompt_ids.size()) - r->pos;
                    if (rest <= stop.short_prompt()) tokens += rest;
                }
                return tokens;
            };
            bool yield_to_decode = false;
            if (batch_prefill_enabled_compat(model_) && !has_active_leader()) {
                int mega_chunk_bp = chunk;
                if (!stress_guard_.throttled()) {
                    if constexpr (requires(const ModelT& m) { m.prefill_mega_chunk_size(); }) {
                        mega_chunk_bp = model_.prefill_mega_chunk_size();
                    }
                }
                const int bp_chunk_cap = std::min(mega_chunk_bp, stop.chunk(mega_chunk_bp));
                const int bp_max_seqs = batch_prefill_max_seqs_compat(model_);
                const int min_suffix_rows_bp = model_min_suffix_rows();
                while (bp_max_seqs >= 2 && bp_chunk_cap >= 2) {
                    const int group_cap = group_policy.cap(bp_chunk_cap, stop);
                    if (group_cap < 2) break;
                    struct BpCand {
                        size_t active_idx = 0;
                        int p = 0;
                        int n = 0;
                    };
                    std::vector<BpCand> cands;
                    std::vector<int32_t> bp_tokens;
                    std::vector<int> bp_offsets;
                    std::vector<int> bp_lens;
                    std::vector<int> bp_slots;
                    std::vector<int> bp_starts;
                    int T_total = 0;
                    bool need_logits_any = false;
                    const int unread_short = unread_short_tokens();
                    for (size_t i = 0; i < active.size(); ++i) {
                        if ((int)cands.size() >= bp_max_seqs) break;
                        auto& r = active[i];
                        if (r->prefill_done || r->cancelled.load(std::memory_order_relaxed)) continue;
                        if (r->can_commit_ds || r->slot_id < 0) continue;
                        if (!group_policy.eligible(!r->images.empty(), r->needs_host_logits(), r->grammar_active())) continue;
                        const int plen = (int)r->prompt_ids.size();
                        const int rem = plen - r->pos;
                        if (rem <= 0 || rem > stop.short_prompt() || rem > bp_chunk_cap) continue;
                        if (r->cp_shared > 0 && r->pos < r->cp_shared) continue;
                        if (!stop.allows(rem, unread_short)) continue;
                        const int next_cp = (r->cp_idx < r->cp_positions.size()) ? r->cp_positions[r->cp_idx] : 0;
                        if (next_cp > 0) continue;
                        ExactDecoderSuffixPlan splan = plan_exact_decoder_suffix_chunk(
                            r->pos, bp_chunk_cap, plen, 0, min_suffix_rows_bp,
                            r->decoder_suffix_origin, true, kKvBlockSize);
                        if (splan.encoder_only || r->pos + splan.chunk_len != plen) continue;
                        if constexpr (requires { model_.batch_prefill_slice_supported(splan.chunk_len); }) {
                            if (!model_.batch_prefill_slice_supported(splan.chunk_len)) continue;
                        }
                        if (!group_policy.fits(group_cap, T_total, splan.chunk_len)) {
                            // Keep FIFO among eligible requests on the bounded path.
                            if (group_policy.tokens) break;
                            continue;
                        }
                        cands.push_back({i, r->pos, splan.chunk_len});
                        bp_offsets.push_back(T_total);
                        bp_lens.push_back(splan.chunk_len);
                        bp_slots.push_back(r->slot_id);
                        bp_starts.push_back(r->pos);
                        bp_tokens.insert(bp_tokens.end(),
                                         r->prompt_ids.begin() + r->pos,
                                         r->prompt_ids.begin() + r->pos + splan.chunk_len);
                        T_total += splan.chunk_len;
                        if (r->temperature > 0.0f) need_logits_any = true;
                    }
                    const int K = (int)cands.size();
                    if (!group_policy.use_batch(K)) break;

                    std::vector<int32_t> bp_out(K, 0);
                    if (!need_logits_any) {
                        forward_batch_prefill_greedy_compat(
                            model_, bp_tokens.data(), bp_offsets.data(), bp_lens.data(),
                            bp_slots.data(), bp_starts.data(), K, T_total, bp_out.data());
                    } else {
                        bool can_gpu_sample_prefill =
                            (model_.cfg.final_logit_softcapping == 0.0f);
                        if constexpr (requires { model_.cfg.vocab_size; }) {
                            can_gpu_sample_prefill =
                                can_gpu_sample_prefill &&
                                (model_.cfg.unpadded_vocab_size == model_.cfg.vocab_size);
                        }
                        if (can_gpu_sample_prefill) {
                            for (int ci = 0; ci < K; ++ci) {
                                auto& r = active[cands[ci].active_idx];
                                if (r->grammar_active() || r->needs_host_logits() ||
                                    r->penalty_tracker.active() || r->dry_tracker.is_armed() ||
                                    r->think_tracker.end_message_bias() != 0.0f) {
                                    can_gpu_sample_prefill = false;
                                    break;
                                }
                            }
                        }
                        bool used_gpu_prefill_sample = false;
                        if (can_gpu_sample_prefill) {
                            std::vector<float> bp_temps(K), bp_top_ps(K), bp_min_ps(K);
                            std::vector<int> bp_top_ks(K);
                            std::vector<std::mt19937*> bp_rngs(K);
                            for (int ci = 0; ci < K; ++ci) {
                                auto& r = active[cands[ci].active_idx];
                                bp_temps[ci] = r->temperature;
                                bp_top_ps[ci] = r->top_p;
                                bp_min_ps[ci] = r->min_p;
                                bp_top_ks[ci] = r->top_k;
                                bp_rngs[ci] = &r->rng;
                            }
                            used_gpu_prefill_sample = try_forward_batch_prefill_sampled_compat(
                                model_, bp_tokens.data(), bp_offsets.data(), bp_lens.data(),
                                bp_slots.data(), bp_starts.data(), K, T_total,
                                bp_temps.data(), bp_top_ps.data(), bp_rngs.data(),
                                bp_out.data(), bp_top_ks.data(), bp_min_ps.data());
                        }
                        if (!used_gpu_prefill_sample) {
                            std::vector<float> bp_logits;
                            forward_batch_prefill_logits_compat(
                                model_, bp_tokens.data(), bp_offsets.data(), bp_lens.data(),
                                bp_slots.data(), bp_starts.data(), K, T_total, bp_logits);
                            const int V_stride = (int)(bp_logits.size() / (size_t)K);
                            const int V_sample = std::min(V_stride, model_.cfg.unpadded_vocab_size);
                            for (int ci = 0; ci < K; ++ci) {
                                auto& r = active[cands[ci].active_idx];
                                float* row = bp_logits.data() + (size_t)ci * (size_t)V_stride;
                                if (r->temperature > 0.0f) {
                                    bp_out[ci] = sample_token(
                                        row, V_sample, r->temperature, r->top_p, r->rng,
                                        model_.cfg.final_logit_softcapping, -1, 0.0f, r->top_k, r->min_p);
                                } else {
                                    bp_out[ci] = argmax_token(row, V_sample);
                                }
                            }
                        }
                    }

                    std::vector<size_t> finished_indices;
                    for (int ci = 0; ci < K; ++ci) {
                        auto& r = active[cands[ci].active_idx];
                        const int p = cands[ci].p;
                        const int n = cands[ci].n;
#ifdef WARPGRID_BENCH_COHORT
                        if (r->cohort_id >= 0)
                            std::fprintf(stderr, "[cohort] P %lld %d %d %d %d %d %d\n", cohort_us(),
                                         r->cohort_id, r->slot_id, p, n, K, ci);
#endif
                        const int32_t first_tok = bp_out[ci];
                        if (use_inplace_cache) {
                            const auto& cvec = r->cache_keys;
                            slot_inplace_toks[r->slot_id].insert(
                                slot_inplace_toks[r->slot_id].end(),
                                cvec.begin() + p,
                                cvec.begin() + p + n);
                        }
                        stop.read(n, false);
                        r->pos = p + n;
                        r->prefill_done = true;
                        r->last_tok = first_tok;
                        r->think_tracker.on_token(first_tok);
                        r->pap_ace.on_token(first_tok);
                        r->dry_tracker.on_token(first_tok);
                        r->penalty_tracker.on_token(first_tok);
                        if (r->grammar) r->grammar->on_token(first_tok);
                        r->generated = 1;
                        r->push_token(first_tok);
                        publish_slot(r);
                        defer_heavy_for_ttft = true;
                        stop.slot_writes();
                        if (tok_.is_stop_token(first_tok) || r->generated >= r->max_tokens) {
#ifdef WARPGRID_BENCH_COHORT
                            if (r->cohort_id >= 0)
                                std::fprintf(stderr, "[cohort] F %lld %d 1 %d\n", cohort_us(),
                                             r->cohort_id, int(!tok_.is_stop_token(first_tok)));
#endif
                            finished_indices.push_back(cands[ci].active_idx);
                        }
                    }
                    for (auto it = finished_indices.rbegin(); it != finished_indices.rend(); ++it) {
                        auto& r = active[*it];
                        r->mark_done();
                        release_slot(r->slot_id);
                        active.erase(active.begin() + (ptrdiff_t)(*it));
                    }
                    if (group_policy.yield) {
                        const auto ready = std::count_if(active.begin(), active.end(),
                            [](const auto& r) { return r->prefill_done; });
                        yield_to_decode = group_policy.should_yield(
                            group_waits, ready > 0, size_t(ready) < active.size());
                        if (yield_to_decode) break;
                    }
                }
            }
            // Bound deferral of the ordinary path (including non-batchable requests).
            group_waits = yield_to_decode ? group_waits + 1 : 0;
            for (size_t idx = 0; idx < active.size(); ) {
                auto& r = active[idx];
                if (r->prefill_done) { ++idx; continue; }
                if (r->check_cancelled()) {
                    rescue_prefill_checkpoint(r);
                    finish_active_at(idx);
                    continue;
                }
                if (yield_to_decode) { ++idx; continue; }
                int plen = (int)r->prompt_ids.size();

                int rem = plen - r->pos;
                bool is_tiny = (rem <= stop.short_prompt());
                bool is_leader = (r->cp_shared > 0 && r->pos < r->cp_shared);
                if (!is_tiny) {
                    if (group_policy.defer_long(stop, defer_heavy_for_ttft, heavy_chunks_done, max_heavy_chunks)) { ++idx; continue; }
                    if (has_active_leader() && !is_leader) { ++idx; continue; }
                }
                if (!stop.allows(rem, unread_short_tokens())) { ++idx; continue; }

                int mega_chunk = chunk;
                if (!stress_guard_.throttled()) {
                    if constexpr (requires(const ModelT& m) { m.prefill_mega_chunk_size(); }) {
                        mega_chunk = model_.prefill_mega_chunk_size();
                    }
                }
                const int prefill_chunk = stop.chunk(mega_chunk);
                int p = r->pos;
                int next_cp = (r->cp_idx < r->cp_positions.size()) ? r->cp_positions[r->cp_idx] : 0;
                const int min_suffix_rows = model_min_suffix_rows();
                ExactDecoderSuffixPlan splan = plan_exact_decoder_suffix_chunk(
                    p, prefill_chunk, plen, next_cp, min_suffix_rows,
                    r->decoder_suffix_origin, true, kKvBlockSize);
                int n = splan.chunk_len;
                bool encoder_only = splan.encoder_only;
                bool last = (p + n == plen);
                if constexpr (requires(ModelT& m, int rem) { m.set_prefill_tail_remaining(rem); }) {
                    model_.set_prefill_tail_remaining(plen - (p + n));
                }
                if constexpr (requires(ModelT& m, bool eo, int so) { m.set_prefill_decoder_suffix(eo, so); }) {
                    model_.set_prefill_decoder_suffix(encoder_only, encoder_only ? 0 : splan.suffix_origin);
                }
                if constexpr (requires(ModelT& m, bool pf) { m.set_next_forward_is_prefill(pf); }) {
                    model_.set_next_forward_is_prefill(true);
                }
                int32_t first_tok = 0;
                bool used_tail_sample = false;
                if (last && r->temperature > 0.0f && !r->grammar_constraining() && !r->needs_host_logits()) {
                    used_tail_sample = try_forward_and_sample_tail_compat(
                        model_, r->prompt_ids.data() + p, n, p,
                        r->temperature, r->top_p, r->top_k, r->min_p, r->rng, r->slot_id, first_tok);
                    if (!used_tail_sample &&
                        !r->grammar_active() &&
                        !r->penalty_tracker.active() &&
                        !r->dry_tracker.is_armed() &&
                        r->think_tracker.end_message_bias() == 0.0f &&
                        model_.cfg.final_logit_softcapping == 0.0f) {
                        bool vocab_unpadded = true;
                        if constexpr (requires { model_.cfg.vocab_size; model_.cfg.unpadded_vocab_size; }) {
                            vocab_unpadded = (model_.cfg.unpadded_vocab_size == model_.cfg.vocab_size);
                        }
                        if (vocab_unpadded) {
                            used_tail_sample = try_forward_prefill_sample_solo_compat(
                                model_, r->prompt_ids.data() + p, n, p,
                                r->temperature, r->top_p, r->top_k, r->min_p, r->rng, r->slot_id, first_tok);
                        }
                    }
                }
                if (!used_tail_sample) {
                    if (last && (r->temperature > 0.0f || r->grammar_constraining() || r->needs_host_logits())) {
                        model_.forward_logits(r->prompt_ids.data() + p, n, p, logits, r->slot_id);
                        if (r->grammar_constraining()) {
                            r->grammar->apply_mask(logits.data(), (int)logits.size());
                        }
                        float eff_softcap = model_.cfg.final_logit_softcapping;
                        if (r->penalty_tracker.active()) {
                            if (eff_softcap > 0.0f) {
                                apply_final_logit_softcap(logits.data(), (int)logits.size(), eff_softcap);
                                eff_softcap = 0.0f;
                            }
                            r->penalty_tracker.apply_logits(logits.data(), (int)logits.size());
                        }
                        if (!mg_try_sample_prefill_topk64(
                                logits.data(), (int)logits.size(), r->temperature, r->top_p, eff_softcap,
                                r->top_k, r->min_p, r->grammar_constraining(), r->grammar_active(),
                                r->penalty_tracker.active(), r->return_logprobs,
                                supports_prefill_cpu_topk64_compat(model_), r->rng, first_tok)) {
                            first_tok = sample_token(logits, r->temperature, r->top_p, r->rng,
                                                     eff_softcap, -1, 0.0f, r->top_k, r->min_p);
                        }
                        if (last && r->return_logprobs) {
                            r->push_logprob(
                                compute_token_logprob(logits.data(), (int)logits.size(),
                                                      first_tok, r->top_logprobs,
                                                      eff_softcap));
                        }
                    } else {
                        first_tok = model_.forward_and_greedy(r->prompt_ids.data() + p, n, p, r->slot_id);
                    }
                }
                if (encoder_only) {
                    r->decoder_suffix_origin = splan.suffix_origin;
                    if (use_inplace_cache) {
                        int exact_swa = exact_decoder_suffix_min_valid_swa(
                            splan.suffix_origin, min_suffix_rows, model_.cfg.sliding_window_size);
                        slot_inplace_min_swa[r->slot_id] = std::max(slot_inplace_min_swa[r->slot_id], exact_swa);
                    }
                }
                if (use_inplace_cache) {
                    const auto& cvec = r->cache_keys;
                    slot_inplace_toks[r->slot_id].insert(
                        slot_inplace_toks[r->slot_id].end(),
                        cvec.begin() + p,
                        cvec.begin() + p + n);
                }
                if (r->can_commit_ds && !encoder_only) {
                    const auto pf_caps = speculative_capabilities(model_);
                    int df2_swa = pf_caps.dspark_swa_window;
                    int next_cp_target = (r->cp_idx < r->cp_positions.size() && r->cp_positions[r->cp_idx] > 0)
                                         ? std::min(plen, r->cp_positions[r->cp_idx]) : plen;
                    const auto cw = plan_dspark_prefill_commit(p, n, next_cp_target, df2_swa);
                    if (cw.should_commit) {
                        commit_dspark_context_compat(model_, cw.commit_count, cw.commit_start_pos, r->slot_id, cw.skip);
                        if (slot_dspark_start[r->slot_id] < 0) slot_dspark_start[r->slot_id] = cw.commit_start_pos;
                        slot_dspark_written[r->slot_id] = p + n;
                        if (!slot_dspark_valid[r->slot_id] && df2_swa > 0 &&
                            (p + n - slot_dspark_start[r->slot_id]) >= std::min(p + n, df2_swa)) {
                            slot_dspark_valid[r->slot_id] = true;
                        }
                        r->dspark_ready = slot_dspark_valid[r->slot_id];
                    }
                }
#ifdef WARPGRID_BENCH_COHORT
                if (r->cohort_id >= 0)
                    std::fprintf(stderr, "[cohort] P %lld %d %d %d %d 1 0\n", cohort_us(),
                                 r->cohort_id, r->slot_id, p, n);
#endif
                stop.read(n, !is_tiny);
                p += n;
                r->pos = p;
                publish_slot(r);

                if (next_cp > 0 && p == next_cp) {
                    r->cp_idx++;
                    publish_checkpoint(r, p);
                }
                if (!is_tiny) ++heavy_chunks_done;
                if (!last) {
                    stress_guard_.cooldown_if_thermal(stop_worker_);
                }

                if (last) {
                    r->prefill_done = true;
                    r->last_tok = first_tok;
                    r->think_tracker.on_token(first_tok);
                    r->pap_ace.on_token(first_tok);
                    r->dry_tracker.on_token(first_tok);
                    r->penalty_tracker.on_token(first_tok);
                    if (r->grammar) r->grammar->on_token(first_tok);
                    r->generated = 1;
                    r->push_token(first_tok);
                    publish_slot(r);
                    defer_heavy_for_ttft = true;
                    stop.slot_writes();
                    if (tok_.is_stop_token(first_tok) || r->generated >= r->max_tokens) {
#ifdef WARPGRID_BENCH_COHORT
                        if (r->cohort_id >= 0)
                            std::fprintf(stderr, "[cohort] F %lld %d 1 %d\n", cohort_us(),
                                         r->cohort_id, int(!tok_.is_stop_token(first_tok)));
#endif
                        r->mark_done();
                        release_slot(r->slot_id);
                        active.erase(active.begin() + (ptrdiff_t)idx);
                        continue;
                    }
                } else if (!is_tiny && heavy_chunks_done < max_heavy_chunks && !defer_heavy_for_ttft &&
                           (!has_active_leader() || is_leader)) {
                    continue;
                }
                ++idx;
            }
            long_prompt_waits = stop.waits_after_round(long_prompt_waits, std::any_of(active.begin(), active.end(), is_long_prompt));

            if (active.empty()) continue;

            for (size_t i = active.size(); i > 0; --i) {
                auto& r = active[i - 1];
                if (r->prefill_done && r->pap_ace.should_probe()) {
                    if (run_pap_ace_probe(r)) {
                        r->mark_done();
                        release_slot(r->slot_id);
                        active.erase(active.begin() + static_cast<ptrdiff_t>(i - 1));
                    }
                }
            }
            if (active.empty()) continue;

            // Collect ready-to-decode slots
            std::vector<size_t> dec_indices;
            dec_indices.reserve(active.size());
            for (size_t i = 0; i < active.size(); ++i) {
                if (active[i]->prefill_done) dec_indices.push_back(i);
            }
            bool any_prefilling = (dec_indices.size() < active.size());

            // If more requests arrived and we have free slots (and aren't waiting on a leader),
            // admit them before decoding unless we have new decoders waiting for their first visible token!
            bool has_pending = false;
            {
                std::lock_guard<std::mutex> lk(sched_mu_);
                has_pending = !pending_.empty();
            }
            if (dec_indices.empty()) continue;
            if (has_pending && (int)active.size() < max_slots && !has_active_leader() && !defer_heavy_for_ttft && !stop.limited()) {
                continue;
            }

            // 3. Single active request on slot 0 with DSpark / N-gram enabled -> speculative decode!
            const int gov_k = (adaptive_spec_enabled_ && !active.empty())
                                  ? active[0]->spec_governor.recommend_k(model_.draft_k)
                                  : model_.draft_k;
            bool skip_batched_spec = false;
            constexpr bool kHasSlottedSoloVerify = requires(ModelT& m) {
                m.forward_verify_greedy(static_cast<const int32_t*>(nullptr), 0, 0, static_cast<int32_t*>(nullptr), 0);
            };
            const bool gov_allows_spec = (!adaptive_spec_enabled_ || gov_k > 0);
            if (!any_prefilling && active.size() == 1 && (!has_pending || (int)active.size() >= max_slots) &&
                (active[0]->slot_id == 0 || kHasSlottedSoloVerify) &&
                !active[0]->grammar_constraining() &&
                !active[0]->needs_host_logits() && gov_allows_spec &&
                (model_.dflash2_dir.empty() ||
                 (slot_dspark_valid[active[0]->slot_id] && slot_dspark_written[active[0]->slot_id] == active[0]->pos)) &&
                can_use_speculative_slot(active[0]->dspark_ready, model_.draft_k, active[0]->slot_id,
                                         model_.max_dspark_slots(), false, active[0]->temperature))
            {
                auto& r = active[0];
                if (r->cancelled) {
                    r->mark_done();
                    release_slot(r->slot_id);
                    active.clear();
                    continue;
                }
                bool is_df2 = !model_.dflash2_dir.empty();
                int rem = r->max_tokens - r->generated;
                if (rem <= 0) {
                    r->mark_done();
                    release_slot(r->slot_id);
                    active.clear();
                    continue;
                }
                int ctx_rem = std::max(0, model_.max_seq_len - r->pos - 1);
                ensure_elastic_ctrl(r);
                auto eplan = r->elastic_ctrl.plan_width(
                    1, model_.draft_k, rem, ctx_rem, r->temperature > 0.0f, model_.max_batch_tokens);
                int cur_k = eplan.width;
                if (adaptive_spec_enabled_) cur_k = std::min(cur_k, gov_k);
                if (cur_k == 0) {
                    skip_batched_spec = true;
                }
                if (cur_k >= 1) {
                if constexpr (requires(ModelT& m, DFlash2TreeResult& t, int32_t* argmax, const int32_t* path, std::mt19937& g) {
                    { m.supports_mtp_tree() } -> std::convertible_to<bool>;
                    m.draft_mtp_tree(0, 0, 2, &t, 0, nullptr);
                    m.forward_verify_tree_greedy(t, 0, argmax, 0);
                    m.forward_verify_tree_sampled(t, 0, 1.0f, 1.0f, g, nullptr, 0, 0.0f, nullptr, 0);
                    m.commit_mtp_tree_path(path, 1, 0, 0);
                    m.mtp_tree_size;
                }) {
                if (!is_df2 && model_.supports_mtp_tree() && !r->grammar_active() && r->pos >= 1) {
                    const int tree_cap = std::min(std::clamp(model_.mtp_tree_size, 2, kMaxDf2TreeNodes),
                                                  std::max(0, model_.max_seq_len - r->pos));
                    if (tree_cap >= 2) {
                        if (!ensure_blocks(r->slot_id, r->pos + tree_cap)) {
                            finish_active_at(0, "KV cache block pool exhausted",
                                             503, "server_error", "kv_cache_exhausted", false);
                            continue;
                        }
                        DFlash2SelectParams sel_p{};
                        const DFlash2SelectParams* sel_ptr = nullptr;
                        if (r->temperature > 0.0f) {
                            sel_p.inv_temp = 1.0f / r->temperature;
                            sel_p.top_p = r->top_p;
                            sel_p.top_k = r->top_k;
                            sel_p.min_p = r->min_p;
                            sel_p.softcap = model_.cfg.final_logit_softcapping;
                            sel_p.keyed_seed = (static_cast<uint64_t>(r->rng()) << 32) | static_cast<uint64_t>(r->rng());
                            sel_p.use_gumbo = ink::gumbo_tree_enabled(gumbo_tree_) ? 1 : 0;
                            sel_ptr = &sel_p;
                        }
                        DFlash2TreeResult tree{};
                        const int n_nodes = model_.draft_mtp_tree(r->last_tok, r->pos, tree_cap, &tree, r->slot_id, sel_ptr);
                        if (n_nodes >= 2) {
                            const bool need_logits = (r->temperature > 0.0f) ||
                                                     r->think_tracker.may_trigger_within(n_nodes) ||
                                                     r->dry_tracker.enabled();
                            SpecTreeVerifyResult vr{};
                            if (!need_logits) {
                                int32_t verify_argmax[kMaxDf2TreeNodes] = {};
                                model_.forward_verify_tree_greedy(tree, r->pos, verify_argmax, r->slot_id);
                                vr = speculative_verify_tree_greedy(tree, verify_argmax);
                            } else {
                                vr = model_.forward_verify_tree_sampled(
                                    tree, r->pos, r->temperature, r->top_p, r->rng,
                                    &r->think_tracker, r->top_k, r->min_p, &r->dry_tracker, r->slot_id);
                            }
                            r->spec_steps.fetch_add(1, std::memory_order_relaxed);
                            r->spec_drafted.fetch_add(n_nodes - 1, std::memory_order_relaxed);
                            r->spec_accepted.fetch_add(vr.accepted, std::memory_order_relaxed);

                            const int emitted = std::min(vr.accepted + 1, std::max(1, rem));
                            if (use_inplace_cache && (r->images.empty() || !r->cache_keys.empty())) {
                                slot_inplace_hwm[r->slot_id] = std::max(slot_inplace_hwm[r->slot_id], r->pos + n_nodes);
                                const int64_t ltag = (r->num_loops > 0) ? (static_cast<int64_t>(r->num_loops) << 32) : 0;
                                for (int k = 0; k < emitted; ++k) {
                                    slot_inplace_toks[r->slot_id].push_back(static_cast<int64_t>(tree.token_id[vr.path_nodes[k]]) ^ ltag);
                                }
                            }
                            model_.commit_mtp_tree_path(vr.path_nodes, emitted, r->pos, r->slot_id);
                            slot_dspark_written[r->slot_id] = r->pos + emitted;

                            bool done = false;
                            for (int j = 0; j < vr.accepted && !done && r->generated < r->max_tokens; ++j) {
                                r->think_tracker.on_token(vr.accepted_tokens[j]);
                                r->pap_ace.on_token(vr.accepted_tokens[j]);
                                r->dry_tracker.on_token(vr.accepted_tokens[j]);
                                r->penalty_tracker.on_token(vr.accepted_tokens[j]);
                                if (r->grammar) r->grammar->on_token(vr.accepted_tokens[j]);
                                r->push_token(vr.accepted_tokens[j]);
                                r->generated++;
                                if (tok_.is_stop_token(vr.accepted_tokens[j])) done = true;
                            }
                            if (!done && r->generated < r->max_tokens) {
                                r->last_tok = vr.next_token;
                                r->think_tracker.on_token(r->last_tok);
                                r->pap_ace.on_token(r->last_tok);
                                r->dry_tracker.on_token(r->last_tok);
                                r->penalty_tracker.on_token(r->last_tok);
                                if (r->grammar) r->grammar->on_token(r->last_tok);
                                r->push_token(r->last_tok);
                                r->generated++;
                                if (tok_.is_stop_token(r->last_tok)) done = true;
                            }
                            r->pos += emitted;
                            publish_slot(r, true);
                            if (done || r->generated >= r->max_tokens) {
                                r->mark_done();
                                release_slot(r->slot_id);
                                active.clear();
                            }
                            continue;
                        }
                    }
                }
                }
                static const bool vcap_enabled = !(getenv("WARPGRID_DFLASH2_VCAP") != nullptr && atoi(getenv("WARPGRID_DFLASH2_VCAP")) == 0);
                static const int force_verify_k = (getenv("WARPGRID_BATCH_K") != nullptr) ? atoi(getenv("WARPGRID_BATCH_K")) : 0;
                if constexpr (requires(ModelT& m, DFlash2TreeResult& t, int32_t* argmax, const int32_t* path, std::mt19937& g) {
                    { m.supports_dflash2_tree() } -> std::convertible_to<bool>;
                    m.draft_dflash2_tree(0, 0, 1, 2, &t, 0, nullptr);
                    m.forward_verify_tree_greedy(t, 0, argmax, 0);
                    m.forward_verify_tree_sampled(t, 0, 1.0f, 1.0f, g, nullptr, 0, 0.0f, nullptr, 0);
                    m.commit_dflash2_tree_path(path, 1, 0, 0);
                    m.dflash2_tree_size;
                }) {
                if (is_df2 && model_.supports_dflash2_tree() && !r->grammar_active()) {
                    bool skip_tree_df2 = false;
                    if (vcap_enabled && force_verify_k <= 0) {
                        if (should_probe_vcap_t1(true, true, force_verify_k, r->pos, vcap_cost_tracker)) {
                            vcap_cost_tracker.mark_t1_probed(r->pos);
                            skip_tree_df2 = true;
                        } else if (r->df2_bypass_guard.should_skip_spec()) {
                            r->df2_bypass_guard.on_skipped_step();
                            skip_tree_df2 = true;
                        }
                    }
                    if (skip_tree_df2) {
                        skip_batched_spec = true;
                    } else {
                    const int tree_cap = std::min(std::clamp(model_.dflash2_tree_size, 2, kMaxDf2TreeNodes),
                                                  std::max(0, model_.max_seq_len - r->pos));
                    if (tree_cap >= 2) {
                        if (!ensure_blocks(r->slot_id, r->pos + tree_cap)) {
                            finish_active_at(0, "KV cache block pool exhausted",
                                             503, "server_error", "kv_cache_exhausted", false);
                            continue;
                        }
                        DFlash2SelectParams sel_p{};
                        const DFlash2SelectParams* sel_ptr = nullptr;
                        if (r->temperature > 0.0f) {
                            sel_p.inv_temp = 1.0f / r->temperature;
                            sel_p.top_p = r->top_p;
                            sel_p.top_k = r->top_k;
                            sel_p.min_p = r->min_p;
                            sel_p.softcap = model_.cfg.final_logit_softcapping;
                            std::uniform_real_distribution<float> udist(0.0f, 1.0f);
                            for (int j = 0; j < 16; ++j) sel_p.u[j] = udist(r->rng);
                            sel_p.keyed_seed = (static_cast<uint64_t>(r->rng()) << 32) | static_cast<uint64_t>(r->rng());
                            sel_p.use_gumbo = ink::gumbo_tree_enabled(gumbo_tree_) ? 1 : 0;
                            sel_ptr = &sel_p;
                        }
                        auto t_vcap0 = std::chrono::steady_clock::now();
                        DFlash2TreeResult tree{};
                        const int n_nodes = model_.draft_dflash2_tree(r->last_tok, r->pos, cur_k, tree_cap, &tree, r->slot_id, sel_ptr);
                        if (n_nodes >= 2) {
                            const bool need_logits = (r->temperature > 0.0f) ||
                                                     r->think_tracker.may_trigger_within(n_nodes) ||
                                                     r->dry_tracker.enabled();
                            SpecTreeVerifyResult vr{};
                            if (!need_logits) {
                                int32_t verify_argmax[kMaxDf2TreeNodes] = {};
                                model_.forward_verify_tree_greedy(tree, r->pos, verify_argmax, r->slot_id);
                                vr = speculative_verify_tree_greedy(tree, verify_argmax);
                            } else {
                                vr = model_.forward_verify_tree_sampled(
                                    tree, r->pos, r->temperature, r->top_p, r->rng,
                                    &r->think_tracker, r->top_k, r->min_p, &r->dry_tracker, r->slot_id);
                            }
                            r->spec_steps.fetch_add(1, std::memory_order_relaxed);
                            r->spec_drafted.fetch_add(n_nodes - 1, std::memory_order_relaxed);
                            r->spec_accepted.fetch_add(vr.accepted, std::memory_order_relaxed);
                            r->used_dflash2.store(true, std::memory_order_relaxed);

                            const int emitted = std::min(vr.accepted + 1, std::max(1, rem));
                            if (use_inplace_cache && (r->images.empty() || !r->cache_keys.empty())) {
                                slot_inplace_hwm[r->slot_id] = std::max(slot_inplace_hwm[r->slot_id], r->pos + n_nodes);
                                const int64_t ltag = (r->num_loops > 0) ? (static_cast<int64_t>(r->num_loops) << 32) : 0;
                                for (int k = 0; k < emitted; ++k) {
                                    slot_inplace_toks[r->slot_id].push_back(static_cast<int64_t>(tree.token_id[vr.path_nodes[k]]) ^ ltag);
                                }
                            }
                            model_.commit_dflash2_tree_path(vr.path_nodes, emitted, r->pos, r->slot_id);
                            slot_dspark_written[r->slot_id] = r->pos + emitted;
                            double round_ms = std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - t_vcap0).count();
                            if (round_ms >= 0.5) {
                                vcap_cost_tracker.observe(1, n_nodes, r->pos, round_ms, model_.tp_size);
                                if (vcap_enabled && force_verify_k <= 0 && vcap_cost_tracker.has_entry(1, 1, r->pos)) {
                                    double t1_ms = vcap_cost_tracker.cost_ms(1, 1, r->pos, model_.tp_size);
                                    r->df2_bypass_guard.observe_spec_round(emitted, round_ms, t1_ms);
                                }
                            }
                            if (adaptive_spec_enabled_) {
                                r->spec_governor.observe_spec(emitted, round_ms);
                            }

                            bool done = false;
                            for (int j = 0; j < vr.accepted && !done && r->generated < r->max_tokens; ++j) {
                                r->think_tracker.on_token(vr.accepted_tokens[j]);
                                r->pap_ace.on_token(vr.accepted_tokens[j]);
                                r->dry_tracker.on_token(vr.accepted_tokens[j]);
                                r->penalty_tracker.on_token(vr.accepted_tokens[j]);
                                if (r->grammar) r->grammar->on_token(vr.accepted_tokens[j]);
                                r->push_token(vr.accepted_tokens[j]);
                                r->generated++;
                                if (tok_.is_stop_token(vr.accepted_tokens[j])) done = true;
                            }
                            if (!done && r->generated < r->max_tokens) {
                                r->last_tok = vr.next_token;
                                r->think_tracker.on_token(r->last_tok);
                                r->pap_ace.on_token(r->last_tok);
                                r->dry_tracker.on_token(r->last_tok);
                                r->penalty_tracker.on_token(r->last_tok);
                                if (r->grammar) r->grammar->on_token(r->last_tok);
                                r->push_token(r->last_tok);
                                r->generated++;
                                if (tok_.is_stop_token(r->last_tok)) done = true;
                            }
                            r->pos += emitted;
                            publish_slot(r, true);
                            if (done || r->generated >= r->max_tokens) {
                                r->mark_done();
                                release_slot(r->slot_id);
                                active.clear();
                            }
                            continue;
                        }
                    }
                    }
                }
                }
                if (!skip_batched_spec) {
                int32_t drafts[kMaxDraftTokens], verify_in[kMaxDraftTokens], verify_out[kMaxDraftTokens];
                if (!ensure_blocks(r->slot_id, r->pos + cur_k + 1)) {
                    finish_active_at(0, "KV cache block pool exhausted",
                                     503, "server_error", "kv_cache_exhausted", false);
                    continue;
                }
                bool need_logits_verify = (r->temperature > 0.0f) || r->think_tracker.may_trigger_within(cur_k + 1);
                DraftTokenDist h_q_dists[kMaxDraftTokens] = {};
                std::vector<std::vector<std::pair<double, int32_t>>> q_vec;
                const std::vector<std::vector<std::pair<double, int32_t>>>* q_ptr = nullptr;
                int verify_k = cur_k;
                bool skip_df2_pre_draft = false;
                bool used_edit_copy = false;
                if (is_df2 && vcap_enabled && force_verify_k <= 0) {
                    if (should_probe_vcap_t1(true, true, force_verify_k, r->pos, vcap_cost_tracker)) {
                        vcap_cost_tracker.mark_t1_probed(r->pos);
                        skip_df2_pre_draft = true;
                        verify_k = 0;
                    } else if (r->df2_bypass_guard.should_skip_spec()) {
                        r->df2_bypass_guard.on_skipped_step();
                        skip_df2_pre_draft = true;
                        verify_k = 0;
                    }
                }
                if (!skip_df2_pre_draft && is_df2) {
                    cur_k = apply_pp_spec_gate_compat(model_, r->slot_id, cur_k);
                    verify_k = std::min(verify_k, cur_k);
                    if (cur_k <= 0) {
                        skip_df2_pre_draft = true;
                        verify_k = 0;
                    }
                }
                auto t_vcap0 = std::chrono::steady_clock::now();
                if (skip_df2_pre_draft) {
                } else if (is_df2 && r->temperature > 0.0f) {
                    DFlash2SelectParams sel_p{};
                    sel_p.inv_temp = 1.0f / r->temperature;
                    sel_p.top_p = r->top_p;
                    sel_p.top_k = r->top_k;
                    sel_p.min_p = r->min_p;
                    sel_p.softcap = model_.cfg.final_logit_softcapping;
                    std::uniform_real_distribution<float> udist(0.0f, 1.0f);
                    for (int j = 0; j < cur_k; ++j) sel_p.u[j] = udist(r->rng);
                    model_.draft_tokens(r->last_tok, r->pos, cur_k, drafts, r->slot_id, &sel_p, h_q_dists);
                    double draft_ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t_vcap0).count();
                    if (force_verify_k > 0) {
                        verify_k = std::min(cur_k, force_verify_k);
                    } else if (vcap_enabled && cur_k > 1) {
                        float confs[kMaxDraftTokens];
                        for (int j = 0; j < cur_k; ++j) confs[j] = h_q_dists[j].pre_conf;
                        verify_k = select_vcap_verify_k(1, cur_k, rem, model_.max_batch_tokens, confs, cur_k, r->pos, model_.tp_size, &vcap_cost_tracker, true, draft_ms);
                    }
                    if (verify_k > 0) {
                        q_vec = draft_token_dists_to_vec(h_q_dists, verify_k);
                        q_ptr = &q_vec;
                    }
                } else if (is_df2) {
                    if constexpr (requires(ModelT& m, int32_t* d) {
                        { m.try_draft_edit_copy(0, 0, 1, d, 0) } -> std::convertible_to<int>;
                    }) {
                        int max_copy_k = std::min({
                            15,
                            kMaxDraftTokens - 1,
                            model_.max_batch_tokens - 1,
                            model_.max_seq_len - 1 - r->pos,
                            std::max(0, rem - 1)
                        });
                        if (force_verify_k > 0) {
                            max_copy_k = std::min(max_copy_k, force_verify_k);
                        }
                        if (!r->grammar_active() && max_copy_k > 0) {
                            const int copy_k = model_.try_draft_edit_copy(
                                r->last_tok, r->pos, max_copy_k, drafts, r->slot_id);
                            if (copy_k > 0) {
                                if (copy_k > cur_k && !ensure_blocks(r->slot_id, r->pos + copy_k + 1)) {
                                    finish_active_at(0, "KV cache block pool exhausted",
                                                     503, "server_error", "kv_cache_exhausted", false);
                                    continue;
                                }
                                verify_k = copy_k;
                                used_edit_copy = true;
                                need_logits_verify = need_logits_verify || r->think_tracker.may_trigger_within(verify_k + 1);
                            }
                        }
                    }
                    if (!used_edit_copy) {
                        model_.draft_tokens(r->last_tok, r->pos, cur_k, drafts, r->slot_id, nullptr, h_q_dists);
                        double draft_ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t_vcap0).count();
                        if (force_verify_k > 0) {
                            verify_k = std::min(cur_k, force_verify_k);
                        } else if (vcap_enabled && cur_k > 1) {
                            float confs[kMaxDraftTokens];
                            for (int j = 0; j < cur_k; ++j) confs[j] = h_q_dists[j].pre_conf;
                            verify_k = select_vcap_verify_k(1, cur_k, rem, model_.max_batch_tokens, confs, cur_k, r->pos, model_.tp_size, &vcap_cost_tracker, true, draft_ms);
                        }
                    }
                } else {
                    if (!need_logits_verify && !r->grammar_active() && r->chain_draft_valid &&
                        r->chain_draft_anchor == r->last_tok && r->chain_draft_pos == r->pos &&
                        r->chain_draft_k >= cur_k) {
                        for (int j = 0; j < cur_k; ++j) drafts[j] = r->chain_drafts[j];
                        verify_k = cur_k;
                        r->chain_draft_valid = false;
                    } else {
                        r->chain_draft_valid = false;
                        bool drafted_sampled = false;
                        if constexpr (requires(ModelT& m, const DFlash2SelectParams& sp, int32_t* d, DraftTokenDist* q) {
                            { m.supports_mtp_sampled_draft() } -> std::convertible_to<bool>;
                            m.draft_mtp_sampled_tokens(0, 0, 1, sp, d, q, 0);
                        }) {
                            if (r->temperature > 0.0f && model_.supports_mtp_sampled_draft() && !r->grammar_active()) {
                                DFlash2SelectParams sel_p{};
                                sel_p.inv_temp = 1.0f / r->temperature;
                                sel_p.top_p = r->top_p;
                                sel_p.top_k = r->top_k;
                                sel_p.min_p = r->min_p;
                                sel_p.softcap = model_.cfg.final_logit_softcapping;
                                sel_p.keyed_seed = (static_cast<uint64_t>(r->rng()) << 32) | static_cast<uint64_t>(r->rng());
                                verify_k = model_.draft_mtp_sampled_tokens(r->last_tok, r->pos, cur_k, sel_p, drafts, h_q_dists, r->slot_id);
                                if (verify_k > 0) {
                                    q_vec = draft_token_dists_to_vec(h_q_dists, verify_k);
                                    q_ptr = &q_vec;
                                    drafted_sampled = true;
                                }
                            }
                        }
                        if (!drafted_sampled) {
                            verify_k = try_draft_tokens_compat(model_, r->last_tok, r->pos, cur_k, drafts, r->slot_id);
                        }
                    }
                }
                if (r->grammar_active() && verify_k > 0) {
                    if (drafts_hit_grammar_trigger(r->last_tok, drafts, verify_k, r->grammar->trigger_token_id(), true)) {
                        verify_k = 0;
                    }
                }
                if (verify_k <= 0) {
                    if (is_df2 && !skip_df2_pre_draft && vcap_enabled && force_verify_k <= 0) {
                        r->df2_bypass_guard.observe_bypass();
                    }
                    skip_batched_spec = true;
                } else {
                verify_in[0] = r->last_tok;
                for (int j = 0; j < verify_k; ++j) verify_in[j + 1] = drafts[j];
                if (!need_logits_verify && r->dry_tracker.may_penalize_block(drafts, verify_k)) {
                    need_logits_verify = true;
                }
                int acc = 0;
                int32_t next_tok = 0;
                bool chained = false;
                int chained_next_b = 0;
                int32_t chained_next_drafts[kMaxDraftTokens] = {};
                if (!need_logits_verify) {
                    if (!is_df2 && rem >= verify_k + 1) {
                        int want_next_b = (rem > verify_k + 1 && !r->grammar_active() &&
                                           (r->pos + verify_k + cur_k <= model_.max_seq_len)) ? cur_k : 0;
                        chained = try_forward_verify_commit_draft_compat(
                            model_, verify_in, verify_k + 1, r->pos, want_next_b,
                            verify_out, chained_next_drafts, nullptr, r->slot_id);
                        if (chained) chained_next_b = want_next_b;
                    }
                    if (!chained) {
                        forward_verify_greedy_compat(model_, verify_in, verify_k + 1, r->pos, verify_out, r->slot_id);
                    }
                    const auto acc_out = evaluate_greedy_spec_accept_compat(model_, drafts, verify_out, verify_k, rem);
                    acc = acc_out.accepted;
                    next_tok = acc_out.next_token;
                } else {
                    auto sr = [&]() {
                        if constexpr (requires {
                            model_.forward_verify_sampled(
                                verify_in, verify_k + 1, r->pos, r->temperature, r->top_p, r->rng,
                                &r->think_tracker, r->top_k, q_ptr, r->min_p, &r->dry_tracker, r->slot_id);
                        }) {
                            return model_.forward_verify_sampled(
                                verify_in, verify_k + 1, r->pos, r->temperature, r->top_p, r->rng,
                                &r->think_tracker, r->top_k, q_ptr, r->min_p, &r->dry_tracker, r->slot_id);
                        } else {
                            return model_.forward_verify_sampled(
                                verify_in, verify_k + 1, r->pos, r->temperature, r->top_p, r->rng,
                                &r->think_tracker, r->top_k, q_ptr, r->min_p, &r->dry_tracker);
                        }
                    }();
                    acc = sr.accepted;
                    next_tok = sr.next_token;
                }
                r->spec_steps.fetch_add(1, std::memory_order_relaxed);
                r->spec_drafted.fetch_add(verify_k, std::memory_order_relaxed);
                r->spec_accepted.fetch_add(acc, std::memory_order_relaxed);
                if (is_df2) r->used_dflash2.store(true, std::memory_order_relaxed);
                int emitted = std::min(acc + 1, std::max(1, rem));
                if (verify_k > 0 && !used_edit_copy) {
                    double round_ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t_vcap0).count();
                    r->elastic_ctrl.observe_spec_round(1, verify_k, acc, emitted, round_ms);
                    r->dyn_k = r->elastic_ctrl.current_solo_k();
                }
                if (!chained && emitted < verify_k + 1) {
                    rollback_conv_states_compat(model_, emitted, r->slot_id);
                }
                if (use_inplace_cache && (r->images.empty() || !r->cache_keys.empty())) {
                    slot_inplace_hwm[r->slot_id] = std::max(slot_inplace_hwm[r->slot_id], r->pos + verify_k + 1);
                    const int64_t ltag = (r->num_loops > 0) ? (static_cast<int64_t>(r->num_loops) << 32) : 0;
                    for (int k = 0; k < emitted; ++k) {
                        slot_inplace_toks[r->slot_id].push_back(static_cast<int64_t>(verify_in[k]) ^ ltag);
                    }
                }
                if (!chained) {
                    commit_dspark_context_compat(model_, emitted, r->pos, r->slot_id, 0);
                }
                if (chained && chained_next_b > 0 && emitted == acc + 1) {
                    r->chain_draft_valid = true;
                    r->chain_draft_anchor = next_tok;
                    r->chain_draft_pos = r->pos + emitted;
                    r->chain_draft_k = chained_next_b;
                    for (int j = 0; j < chained_next_b; ++j) r->chain_drafts[j] = chained_next_drafts[j];
                }
                slot_dspark_written[r->slot_id] = r->pos + emitted;
                if (is_df2 && !used_edit_copy) {
                    double round_ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t_vcap0).count();
                    if (round_ms >= 0.5) {
                        vcap_cost_tracker.observe(1, verify_k + 1, r->pos, round_ms, model_.tp_size);
                        if (vcap_enabled && force_verify_k <= 0 && vcap_cost_tracker.has_entry(1, 1, r->pos)) {
                            double t1_ms = vcap_cost_tracker.cost_ms(1, 1, r->pos, model_.tp_size);
                            r->df2_bypass_guard.observe_spec_round(emitted, round_ms, t1_ms);
                        }
                    }
                    if (adaptive_spec_enabled_) {
                        r->spec_governor.observe_spec(emitted, round_ms);
                    }
                }

                bool done = false;
                for (int j = 0; j < acc && !done && r->generated < r->max_tokens; ++j) {
                    r->think_tracker.on_token(drafts[j]);
                    r->pap_ace.on_token(drafts[j]);
                    r->dry_tracker.on_token(drafts[j]);
                    r->penalty_tracker.on_token(drafts[j]);
                    if (r->grammar) r->grammar->on_token(drafts[j]);
                    r->push_token(drafts[j]);
                    r->generated++;
                    if (tok_.is_stop_token(drafts[j])) done = true;
                }
                if (!done && r->generated < r->max_tokens) {
                    r->last_tok = next_tok;
                    r->think_tracker.on_token(r->last_tok);
                    r->pap_ace.on_token(r->last_tok);
                    r->dry_tracker.on_token(r->last_tok);
                    r->penalty_tracker.on_token(r->last_tok);
                    if (r->grammar) r->grammar->on_token(r->last_tok);
                    r->push_token(r->last_tok);
                    r->generated++;
                    if (tok_.is_stop_token(r->last_tok)) done = true;
                }
                r->pos += emitted;
                publish_slot(r, true);
                if (done || r->generated >= r->max_tokens) {
                    r->mark_done();
                    release_slot(r->slot_id);
                    active.clear();
                }
                continue;
                }
                }
                }
            }

            // 3b. Batched DSpark speculative decode for B = 1..2 active sequences on DSpark slots (0..1)!
            if (!skip_batched_spec && can_run_batched_speculative((int)dec_indices.size(), model_.max_dspark_slots(), model_.draft_k)) {
                int B = (int)dec_indices.size();
                if constexpr (requires(ModelT& m, const int32_t* t, const int32_t* s, const int32_t* p, const int32_t* l, int b, int32_t* out, std::vector<float>& logits_out) {
                    { m.supports_heterogeneous_batch_verify() } -> std::convertible_to<bool>;
                    m.forward_batch_verify_ragged_greedy(t, s, p, l, b, out);
                    m.forward_batch_verify_ragged_logits(t, s, p, l, b, logits_out);
                }) {
                if (model_.dflash2_dir.empty() && model_.supports_heterogeneous_batch_verify() && B <= kMaxDFlash2Slots) {
                    for (int k = B - 1; k >= 0; --k) {
                        if (active[dec_indices[k]]->cancelled.load(std::memory_order_relaxed)) {
                            finish_active_at(dec_indices[k]);
                            dec_indices.erase(dec_indices.begin() + k);
                            for (size_t m = (size_t)k; m < dec_indices.size(); ++m) dec_indices[m]--;
                        }
                    }
                    B = (int)dec_indices.size();
                    if (B == 0) continue;
                    std::vector<HeterogeneousVerifySlotRequest> h_reqs((size_t)B);
                    bool any_stochastic = false;
                    bool any_grammar = false;
                    for (int b = 0; b < B; ++b) {
                        auto& r = active[dec_indices[b]];
                        ensure_elastic_ctrl(r);
                        bool gram_block = r->grammar_constraining() ||
                                          (r->grammar_active() && r->last_tok == r->grammar->trigger_token_id()) ||
                                          r->needs_host_logits();
                        h_reqs[(size_t)b].slot_id = r->slot_id;
                        h_reqs[(size_t)b].pos = r->pos;
                        h_reqs[(size_t)b].desired_k = r->elastic_ctrl.current_solo_k();
                        h_reqs[(size_t)b].rem_tokens = std::max(1, r->max_tokens - r->generated);
                        h_reqs[(size_t)b].ctx_rem = std::max(0, model_.max_seq_len - r->pos - 1);
                        h_reqs[(size_t)b].grammar_constraining = gram_block;
                        h_reqs[(size_t)b].mtp_ready = can_use_speculative_slot(
                            r->dspark_ready, model_.draft_k, r->slot_id,
                            model_.max_dspark_slots(), r->cancelled, r->temperature);
                        if (r->grammar_constraining()) any_grammar = true;
                        if (r->temperature > 0.0f || r->think_tracker.may_trigger_within(model_.draft_k + 1) || r->dry_tracker.is_armed() || r->needs_host_logits()) {
                            any_stochastic = true;
                        }
                    }
                    const auto het_caps = speculative_capabilities(model_);
                    int max_k_slot = effective_batch_draft_k_compat(model_, B, het_caps.draft_k, any_stochastic);
                    int max_rows = std::min(kSampledVerifyMaxRows, het_caps.max_packed_verify_tokens);
                    for (int b = 0; b < B; ++b) {
                        auto& r = active[dec_indices[b]];
                        auto ep = r->elastic_ctrl.plan_width(
                            B, max_k_slot, h_reqs[(size_t)b].rem_tokens, h_reqs[(size_t)b].ctx_rem,
                            any_stochastic, max_rows, true);
                        h_reqs[(size_t)b].desired_k = ep.width;
                    }
                    auto plan = build_heterogeneous_packed_plan(h_reqs, max_k_slot, max_rows);
                    if (plan.any_speculating) {
                        bool blocks_ok = true;
                        for (int b = 0; b < B; ++b) {
                            auto& r = active[dec_indices[b]];
                            if (!ensure_blocks(r->slot_id, r->pos + plan.slot_lens[(size_t)b])) {
                                blocks_ok = false;
                                break;
                            }
                        }
                        if (blocks_ok) {
                            int32_t drafts[kMaxDFlash2Slots][kMaxDraftTokens] = {};
                            DraftTokenDist h_batch_q[kMaxDFlash2Slots * kMaxDraftTokens] = {};
                            std::vector<std::vector<std::pair<double, int32_t>>> b_q_vecs[kMaxDFlash2Slots];
                            const std::vector<std::vector<std::pair<double, int32_t>>>* b_q_ptrs[kMaxDFlash2Slots] = {};
                            auto t_het0 = std::chrono::steady_clock::now();
                            bool any_drafted = false;
                            for (int b = 0; b < B; ++b) {
                                int kb = plan.slot_k[(size_t)b];
                                if (kb <= 0) continue;
                                auto& r = active[dec_indices[b]];
                                int got = 0;
                                bool drafted_sampled = false;
                                if constexpr (requires(ModelT& m, const DFlash2SelectParams& sp, int32_t* d, DraftTokenDist* q) {
                                    { m.supports_mtp_sampled_draft() } -> std::convertible_to<bool>;
                                    m.draft_mtp_sampled_tokens(0, 0, 1, sp, d, q, 0);
                                }) {
                                    if (r->temperature > 0.0f && model_.supports_mtp_sampled_draft() && !r->grammar_active()) {
                                        DFlash2SelectParams sel_p{};
                                        sel_p.inv_temp = 1.0f / r->temperature;
                                        sel_p.top_p = r->top_p;
                                        sel_p.top_k = r->top_k;
                                        sel_p.min_p = r->min_p;
                                        sel_p.softcap = model_.cfg.final_logit_softcapping;
                                        sel_p.keyed_seed = (static_cast<uint64_t>(r->rng()) << 32) | static_cast<uint64_t>(r->rng());
                                        got = model_.draft_mtp_sampled_tokens(
                                            r->last_tok, r->pos, kb, sel_p, drafts[b],
                                            h_batch_q + (size_t)b * kMaxDraftTokens, r->slot_id);
                                        if (got > 0) {
                                            b_q_vecs[b] = draft_token_dists_to_vec(h_batch_q + (size_t)b * kMaxDraftTokens, got);
                                            b_q_ptrs[b] = &b_q_vecs[b];
                                            drafted_sampled = true;
                                        }
                                    }
                                }
                                if (!drafted_sampled) {
                                    got = try_draft_tokens_compat(model_, r->last_tok, r->pos, kb, drafts[b], r->slot_id);
                                }
                                if (got < 0) got = 0;
                                if (got > kb) got = kb;
                                if (r->grammar_active() && got > 0) {
                                    if (drafts_hit_grammar_trigger(r->last_tok, drafts[b], got, r->grammar->trigger_token_id(), false)) {
                                        got = 0;
                                    }
                                }
                                plan.slot_k[(size_t)b] = got;
                                plan.slot_lens[(size_t)b] = got + 1;
                                if (got > 0) any_drafted = true;
                            }
                            if (any_drafted) {
                                int total_rows = 0;
                                int32_t verify_in[kSampledVerifyMaxRows] = {};
                                int32_t verify_out[kSampledVerifyMaxRows] = {};
                                int32_t h_slots[kMaxDFlash2Slots] = {};
                                int32_t h_pos[kMaxDFlash2Slots] = {};
                                for (int b = 0; b < B; ++b) {
                                    auto& r = active[dec_indices[b]];
                                    plan.slot_offsets[(size_t)b] = total_rows;
                                    h_slots[b] = r->slot_id;
                                    h_pos[b] = r->pos;
                                    verify_in[total_rows] = r->last_tok;
                                    for (int j = 0; j < plan.slot_k[(size_t)b]; ++j) {
                                        verify_in[total_rows + j + 1] = drafts[b][j];
                                    }
                                    if (!any_stochastic && plan.slot_k[(size_t)b] > 0 &&
                                        r->dry_tracker.may_penalize_block(drafts[b], plan.slot_k[(size_t)b])) {
                                        any_stochastic = true;
                                    }
                                    total_rows += plan.slot_lens[(size_t)b];
                                }
                                int min_pos = h_pos[0];
                                for (int b = 1; b < B; ++b) min_pos = std::min(min_pos, h_pos[b]);
                                int common_pages = use_inplace_cache ? 0
                                    : compute_common_prefix_pages(slot_blocks, h_slots, B, min_pos, model_.cfg.rel_extent);
                                model_.set_common_prefix_pages(common_pages);
                                const bool use_logits_path = any_stochastic || any_grammar;
                                if (!use_logits_path) {
                                    model_.forward_batch_verify_ragged_greedy(
                                        verify_in, h_slots, h_pos, plan.slot_lens.data(), B, verify_out);
                                } else {
                                    model_.forward_batch_verify_ragged_logits(
                                        verify_in, h_slots, h_pos, plan.slot_lens.data(), B, verify_logits);
                                }
                                const size_t V = (size_t)model_.cfg.unpadded_vocab_size;
                                double round_ms = std::chrono::duration<double, std::milli>(
                                    std::chrono::steady_clock::now() - t_het0).count();
                                int32_t c_counts[kMaxDFlash2Slots], c_starts[kMaxDFlash2Slots], c_slots[kMaxDFlash2Slots], c_aux_offs[kMaxDFlash2Slots];
                                int32_t rb_lens[kMaxDFlash2Slots], rb_slots[kMaxDFlash2Slots];
                                int c_n = 0;
                                int rb_n = 0;
                                std::vector<std::pair<int32_t, float>> dry_pens;
                                for (int b = B - 1; b >= 0; --b) {
                                    auto& r = active[dec_indices[b]];
                                    const int kb = plan.slot_k[(size_t)b];
                                    const int Lb = plan.slot_lens[(size_t)b];
                                    const int off = plan.slot_offsets[(size_t)b];
                                    int rem_b = r->max_tokens - r->generated;
                                    int acc = 0;
                                    int32_t next_tok = 0;
                                    int emitted = 1;
                                    if (!use_logits_path) {
                                        const auto outcome = evaluate_greedy_spec_accept(drafts[b], verify_out + off, kb, rem_b);
                                        acc = outcome.accepted;
                                        next_tok = outcome.next_token;
                                        emitted = outcome.emitted;
                                    } else if (kb == 0) {
                                        float* row_logits = verify_logits.data() + (size_t)off * V;
                                        if (r->grammar_constraining()) {
                                            r->grammar->apply_mask(row_logits, model_.cfg.unpadded_vocab_size);
                                        }
                                        float tb = r->think_tracker.end_message_bias();
                                        int32_t btok = (tb > 0.0f) ? r->think_tracker.end_message_id : -1;
                                        const std::vector<std::pair<int32_t, float>>* dp = nullptr;
                                        if (r->dry_tracker.is_armed()) {
                                            r->dry_tracker.compute_penalties(nullptr, 0, dry_pens);
                                            if (!dry_pens.empty()) dp = &dry_pens;
                                        }
                                        float eff_softcap = model_.cfg.final_logit_softcapping;
                                        if (r->penalty_tracker.active()) {
                                            if (eff_softcap > 0.0f) {
                                                apply_final_logit_softcap(row_logits, model_.cfg.unpadded_vocab_size, eff_softcap);
                                                eff_softcap = 0.0f;
                                            }
                                            r->penalty_tracker.apply_logits(row_logits, model_.cfg.unpadded_vocab_size);
                                        }
                                        next_tok = sample_token(
                                            row_logits, model_.cfg.unpadded_vocab_size,
                                            r->temperature, r->top_p, r->rng,
                                            eff_softcap,
                                            btok, tb, r->top_k, r->min_p, dp);
                                        if (r->return_logprobs) {
                                            r->push_logprob(
                                                compute_token_logprob(row_logits, model_.cfg.unpadded_vocab_size,
                                                                      next_tok, r->top_logprobs,
                                                                      eff_softcap));
                                        }
                                    } else {
                                        float* row_logits = verify_logits.data() + (size_t)off * V;
                                        auto sr = speculative_verify_sequence(
                                            row_logits, kb, model_.cfg.unpadded_vocab_size, drafts[b],
                                            r->temperature, r->top_p, r->rng,
                                            model_.cfg.final_logit_softcapping,
                                            b_q_ptrs[b], &r->think_tracker, r->top_k, r->min_p, &r->dry_tracker);
                                        const auto outcome = evaluate_sampled_spec_accept(sr, kb, rem_b);
                                        acc = outcome.accepted;
                                        next_tok = outcome.next_token;
                                        emitted = outcome.emitted;
                                    }
                                    if (kb > 0) {
                                        r->spec_steps.fetch_add(1, std::memory_order_relaxed);
                                        r->spec_drafted.fetch_add(kb, std::memory_order_relaxed);
                                        r->spec_accepted.fetch_add(acc, std::memory_order_relaxed);
                                        r->elastic_ctrl.observe_spec_round(B, kb, acc, emitted, round_ms);
                                        r->dyn_k = r->elastic_ctrl.current_solo_k();
                                    } else {
                                        r->elastic_ctrl.observe_plain_step(B, round_ms);
                                        r->dyn_k = r->elastic_ctrl.current_solo_k();
                                    }
                                    if (emitted < Lb) {
                                        rb_lens[rb_n] = emitted;
                                        rb_slots[rb_n] = r->slot_id;
                                        ++rb_n;
                                    }
                                    if (use_inplace_cache && (r->images.empty() || !r->cache_keys.empty())) {
                                        slot_inplace_hwm[r->slot_id] = std::max(slot_inplace_hwm[r->slot_id], r->pos + Lb);
                                        const int64_t ltag = (r->num_loops > 0) ? (static_cast<int64_t>(r->num_loops) << 32) : 0;
                                        for (int k = 0; k < emitted; ++k) {
                                            slot_inplace_toks[r->slot_id].push_back(static_cast<int64_t>(verify_in[off + k]) ^ ltag);
                                        }
                                    }
                                    c_counts[c_n] = emitted;
                                    c_starts[c_n] = r->pos;
                                    c_slots[c_n] = r->slot_id;
                                    c_aux_offs[c_n] = off;
                                    ++c_n;
                                    slot_dspark_written[r->slot_id] = r->pos + emitted;
                                    bool done = false;
                                    for (int j = 0; j < acc && !done && r->generated < r->max_tokens; ++j) {
                                        r->think_tracker.on_token(drafts[b][j]);
                                        r->pap_ace.on_token(drafts[b][j]);
                                        r->dry_tracker.on_token(drafts[b][j]);
                                        r->penalty_tracker.on_token(drafts[b][j]);
                                        if (r->grammar) r->grammar->on_token(drafts[b][j]);
                                        r->push_token(drafts[b][j]);
                                        r->generated++;
                                        if (tok_.is_stop_token(drafts[b][j])) done = true;
                                    }
                                    if (!done && r->generated < r->max_tokens) {
                                        r->last_tok = next_tok;
                                        r->think_tracker.on_token(r->last_tok);
                                        r->pap_ace.on_token(r->last_tok);
                                        r->dry_tracker.on_token(r->last_tok);
                                        r->penalty_tracker.on_token(r->last_tok);
                                        if (r->grammar) r->grammar->on_token(r->last_tok);
                                        r->push_token(r->last_tok);
                                        r->generated++;
                                        if (tok_.is_stop_token(r->last_tok)) done = true;
                                    }
                                    r->pos += emitted;
                                    publish_slot(r, kb > 0);
                                    if (done || r->generated >= r->max_tokens || r->cancelled.load(std::memory_order_relaxed)) {
                                        r->mark_done();
                                        release_slot(r->slot_id);
                                        active.erase(active.begin() + (ptrdiff_t)dec_indices[b]);
                                    }
                                }
                                if (rb_n > 0) {
                                    model_.rollback_conv_states_batch(rb_lens, rb_slots, rb_n);
                                }
                                if (c_n > 0) {
                                    model_.commit_dspark_context_batch(c_counts, c_starts, c_slots, c_aux_offs, c_n);
                                }
                                continue;
                            }
                        }
                    }
                    skip_batched_spec = true;
                }
                }
                if (!skip_batched_spec) {
                const auto batch_caps = speculative_capabilities(model_);
                BatchSpecSlotInput slot_inputs[kMaxDFlash2Slots];
                const int plan_b = std::min(B, kMaxDFlash2Slots);
                for (int b = 0; b < plan_b; ++b) {
                    auto& r = active[dec_indices[b]];
                    ensure_elastic_ctrl(r);
                    auto& si = slot_inputs[b];
                    si.slot_id = r->slot_id;
                    si.pos = r->pos;
                    si.max_tokens = r->max_tokens;
                    si.generated = r->generated;
                    si.max_seq_len = model_.max_seq_len;
                    si.temperature = r->temperature;
                    si.dspark_ready = r->dspark_ready;
                    si.cancelled = r->cancelled.load(std::memory_order_relaxed);
                    si.grammar_constraining = r->grammar_constraining() || r->needs_host_logits();
                    si.dspark_slot_valid = slot_dspark_valid[r->slot_id];
                    si.dspark_slot_written = slot_dspark_written[r->slot_id];
                    si.think_may_trigger = r->think_tracker.may_trigger_within(batch_caps.draft_k + 1);
                    si.elastic_ctrl = &r->elastic_ctrl;
                }
                const auto bplan = (B <= kMaxDFlash2Slots)
                    ? plan_batch_spec_step(model_, batch_caps, slot_inputs, B, kMaxDFlash2Slots, kSampledVerifyMaxRows)
                    : BatchSpecStepPlan{};
                bool any_stochastic = bplan.any_stochastic;
                int eff_rem = bplan.eff_rem;
                int batch_k = bplan.batch_k;
                if (bplan.eligible) {
                    int L = batch_k + 1;
                    int32_t drafts[kMaxDFlash2Slots][kMaxDraftTokens];
                    int32_t verify_in[kSampledVerifyMaxRows], verify_out[kSampledVerifyMaxRows];
                    int32_t h_slots[kMaxDFlash2Slots], h_pos[kMaxDFlash2Slots];
                    bool blocks_ok = true;
                    for (int b = 0; b < B; ++b) {
                        if (!ensure_blocks(active[dec_indices[b]]->slot_id, active[dec_indices[b]]->pos + L)) { blocks_ok = false; break; }
                    }
                    if (blocks_ok) {
                    bool is_df2 = !model_.dflash2_dir.empty();
                    int32_t h_anchors[kMaxDFlash2Slots];
                    DFlash2SelectParams h_sel_params[kMaxDFlash2Slots];
                    DraftTokenDist h_batch_q[kMaxDFlash2Slots * kMaxDraftTokens];
                    int32_t flat_drafts[kMaxDFlash2Slots * kMaxDraftTokens];
                    float confs[kMaxDFlash2Slots * kMaxDraftTokens];
                    std::vector<std::vector<std::pair<double, int32_t>>> b_q_vecs[kMaxDFlash2Slots];
                    const std::vector<std::vector<std::pair<double, int32_t>>>* b_q_ptrs[kMaxDFlash2Slots] = {};
                    int max_seq_pos = 0;
                    for (int b = 0; b < B; ++b) {
                        auto& r = active[dec_indices[b]];
                        h_slots[b] = r->slot_id;
                        h_pos[b] = r->pos;
                        if (r->pos > max_seq_pos) max_seq_pos = r->pos;
                        h_anchors[b] = r->last_tok;
                        h_sel_params[b] = {};
                        h_sel_params[b].softcap = model_.cfg.final_logit_softcapping;
                        if (is_df2 && r->temperature > 0.0f) {
                            h_sel_params[b].inv_temp = 1.0f / r->temperature;
                            h_sel_params[b].top_p = r->top_p;
                            h_sel_params[b].top_k = r->top_k;
                            h_sel_params[b].min_p = r->min_p;
                            std::uniform_real_distribution<float> udist(0.0f, 1.0f);
                            for (int j = 0; j < batch_k; ++j) h_sel_params[b].u[j] = udist(r->rng);
                        } else {
                            h_sel_params[b].inv_temp = 0.0f;
                            h_sel_params[b].top_p = 1.0f;
                            h_sel_params[b].top_k = 0;
                        }
                    }
                    static const bool vcap_enabled = !(getenv("WARPGRID_DFLASH2_VCAP") != nullptr && atoi(getenv("WARPGRID_DFLASH2_VCAP")) == 0);
                    static const int force_verify_k = (getenv("WARPGRID_BATCH_K") != nullptr) ? atoi(getenv("WARPGRID_BATCH_K")) : 0;
                    int draft_k_batch = is_df2 ? std::min(model_.draft_k, std::max(batch_k, 1)) : batch_k;
                    auto t_vcap_batch0 = std::chrono::steady_clock::now();
                    if (is_df2 && B > 1) {
                        int gated_k = 0;
                        for (int b = 0; b < B; ++b) {
                            gated_k = std::max(gated_k, apply_pp_spec_gate_compat(model_, h_slots[b], draft_k_batch));
                        }
                        if (gated_k <= 0) {
                            batch_k = 0;
                            L = 1;
                            for (int b = 0; b < B; ++b) {
                                verify_in[b] = h_anchors[b];
                            }
                        } else {
                        draft_k_batch = gated_k;
                        batch_k = std::min(batch_k, gated_k);
                        model_.draft_tokens_batch(
                            h_anchors, h_pos, h_slots, B, draft_k_batch,
                            flat_drafts, any_stochastic ? h_sel_params : nullptr,
                            h_batch_q);
                        if (force_verify_k > 0) {
                            batch_k = std::min(batch_k, force_verify_k);
                        } else if (vcap_enabled && draft_k_batch > 1 && should_use_batch_vcap(is_df2, B, any_stochastic)) {
                            for (int b = 0; b < B; ++b) {
                                for (int j = 0; j < draft_k_batch; ++j) {
                                    confs[(size_t)b * draft_k_batch + j] = h_batch_q[(size_t)b * draft_k_batch + j].pre_conf;
                                }
                            }
                            int vk = select_vcap_verify_k(B, batch_k, eff_rem, model_.max_batch_tokens, confs, draft_k_batch, max_seq_pos, model_.tp_size, &vcap_cost_tracker);
                            batch_k = select_adaptive_batch_verify_k(is_df2, B, vk);
                        } else {
                            batch_k = select_adaptive_batch_verify_k(is_df2, B, batch_k);
                        }
                        L = batch_k + 1;
                        for (int b = 0; b < B; ++b) {
                            verify_in[b * L + 0] = h_anchors[b];
                            for (int j = 0; j < batch_k; ++j) {
                                drafts[b][j] = flat_drafts[(size_t)b * draft_k_batch + j];
                                verify_in[b * L + j + 1] = drafts[b][j];
                            }
                            if (active[dec_indices[b]]->temperature > 0.0f) {
                                b_q_vecs[b] = draft_token_dists_to_vec(h_batch_q + (size_t)b * draft_k_batch, batch_k);
                                b_q_ptrs[b] = &b_q_vecs[b];
                            }
                        }
                        }
                    } else {
                        bool skip_b1_pre_draft = false;
                        if (is_df2 && B == 1 && vcap_enabled && force_verify_k <= 0) {
                            auto& r0 = active[dec_indices[0]];
                            if (should_probe_vcap_t1(true, true, force_verify_k, r0->pos, vcap_cost_tracker)) {
                                vcap_cost_tracker.mark_t1_probed(r0->pos);
                                skip_b1_pre_draft = true;
                                batch_k = 0;
                            } else if (r0->df2_bypass_guard.should_skip_spec()) {
                                r0->df2_bypass_guard.on_skipped_step();
                                skip_b1_pre_draft = true;
                                batch_k = 0;
                            }
                        }
                        if (!skip_b1_pre_draft && is_df2) {
                            int gated_k = 0;
                            for (int b = 0; b < B; ++b) {
                                gated_k = std::max(gated_k, apply_pp_spec_gate_compat(model_, active[dec_indices[b]]->slot_id, draft_k_batch));
                            }
                            draft_k_batch = gated_k;
                            batch_k = std::min(batch_k, gated_k);
                            if (draft_k_batch <= 0) {
                                skip_b1_pre_draft = true;
                                batch_k = 0;
                            }
                        }
                        if (!skip_b1_pre_draft) {
                        int max_non_df2_k = 0;
                        const bool drafted_together = !is_df2 && try_draft_tokens_batch_compat(
                            model_, h_anchors, h_pos, h_slots, B, draft_k_batch, flat_drafts);
                        for (int b = 0; b < B; ++b) {
                            auto& r = active[dec_indices[b]];
                            if (is_df2 && r->temperature > 0.0f) {
                                model_.draft_tokens(r->last_tok, r->pos, draft_k_batch, drafts[b], r->slot_id,
                                                    &h_sel_params[b], h_batch_q + (size_t)b * draft_k_batch);
                            } else if (is_df2) {
                                model_.draft_tokens(r->last_tok, r->pos, draft_k_batch, drafts[b], r->slot_id,
                                                    nullptr, h_batch_q + (size_t)b * draft_k_batch);
                            } else if (drafted_together) {
                                std::copy_n(flat_drafts + (size_t)b * draft_k_batch, draft_k_batch, drafts[b]);
                                max_non_df2_k = draft_k_batch;
                            } else {
                                int got = try_draft_tokens_compat(model_, r->last_tok, r->pos, draft_k_batch, drafts[b], r->slot_id);
                                if (got < 0) got = 0;
                                if (got > draft_k_batch) got = draft_k_batch;
                                for (int j = got; j < draft_k_batch; ++j) drafts[b][j] = r->last_tok;
                                if (got > max_non_df2_k) max_non_df2_k = got;
                            }
                        }
                        double b_draft_ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t_vcap_batch0).count();
                        if (!is_df2) {
                            batch_k = std::min(batch_k, max_non_df2_k);
                            L = batch_k + 1;
                        }
                        if (is_df2) {
                            if (force_verify_k > 0) {
                                batch_k = std::min(draft_k_batch, force_verify_k);
                            } else if (vcap_enabled && draft_k_batch > 1) {
                                for (int b = 0; b < B; ++b) {
                                    for (int j = 0; j < draft_k_batch; ++j) {
                                        confs[(size_t)b * draft_k_batch + j] = h_batch_q[(size_t)b * draft_k_batch + j].pre_conf;
                                    }
                                }
                                batch_k = select_vcap_verify_k(B, draft_k_batch, eff_rem, model_.max_batch_tokens, confs, draft_k_batch, max_seq_pos, model_.tp_size, &vcap_cost_tracker, B == 1, b_draft_ms);
                                if (B == 1 && batch_k <= 0) {
                                    active[dec_indices[0]]->df2_bypass_guard.observe_bypass();
                                }
                            }
                            L = batch_k + 1;
                        }
                        if (batch_k > 0) {
                            for (int b = 0; b < B; ++b) {
                                auto& r = active[dec_indices[b]];
                                verify_in[b * L + 0] = r->last_tok;
                                for (int j = 0; j < batch_k; ++j) verify_in[b * L + j + 1] = drafts[b][j];
                                if (is_df2 && r->temperature > 0.0f) {
                                    b_q_vecs[b] = draft_token_dists_to_vec(h_batch_q + (size_t)b * draft_k_batch, batch_k);
                                    b_q_ptrs[b] = &b_q_vecs[b];
                                }
                            }
                        }
                        }
                    }
                    if (batch_k > 0) {
                        for (int b = 0; b < B && batch_k > 0; ++b) {
                            auto& rb = active[dec_indices[b]];
                            if (rb->grammar_active() &&
                                drafts_hit_grammar_trigger(rb->last_tok, drafts[b], batch_k, rb->grammar->trigger_token_id(), true)) {
                                batch_k = 0;
                                break;
                            }
                        }
                    }
                    if (batch_k > 0) {
                    SpecVerifyResult batch_sr[kMaxDFlash2Slots];
                    if (!any_stochastic) {
                        for (int b = 0; b < B; ++b) {
                            if (active[dec_indices[b]]->dry_tracker.may_penalize_block(drafts[b], batch_k)) {
                                any_stochastic = true;
                                break;
                            }
                        }
                    }
                    int min_pos = h_pos[0];
                    for (int b = 1; b < B; ++b) min_pos = std::min(min_pos, h_pos[b]);
                    int common_pages = use_inplace_cache
                        ? compute_common_inplace_prefix_pages(slot_inplace_toks, h_slots, B, min_pos, model_.cfg.rel_extent)
                        : compute_common_prefix_pages(slot_blocks, h_slots, B, min_pos, model_.cfg.rel_extent);
                    model_.set_common_prefix_pages(common_pages);
                    if (!any_stochastic) {
                        model_.forward_batch_verify_greedy(verify_in, h_slots, h_pos, B, L, verify_out);
                    } else {
                        float b_temps[kMaxDFlash2Slots], b_top_ps[kMaxDFlash2Slots], b_min_ps[kMaxDFlash2Slots];
                        int b_top_ks[kMaxDFlash2Slots];
                        std::mt19937* b_rngs[kMaxDFlash2Slots];
                        const ThinkingBudgetTracker* b_thinks[kMaxDFlash2Slots];
                        const DryRepetitionTracker* b_drys[kMaxDFlash2Slots];
                        for (int b = 0; b < B; ++b) {
                            auto& rb = active[dec_indices[b]];
                            b_temps[b] = rb->temperature;
                            b_top_ps[b] = rb->top_p;
                            b_min_ps[b] = rb->min_p;
                            b_top_ks[b] = rb->top_k;
                            b_rngs[b] = &rb->rng;
                            b_thinks[b] = &rb->think_tracker;
                            b_drys[b] = &rb->dry_tracker;
                        }
                        model_.forward_batch_verify_sampled(
                            verify_in, h_slots, h_pos, B, L,
                            b_temps, b_top_ps, b_rngs, b_thinks, batch_sr,
                            b_top_ks, is_df2 ? b_q_ptrs : nullptr, b_min_ps, b_drys);
                    }

                    int32_t c_counts[kMaxDFlash2Slots], c_starts[kMaxDFlash2Slots], c_slots[kMaxDFlash2Slots], c_aux_offs[kMaxDFlash2Slots];
                    int32_t rb_lens[kMaxDFlash2Slots], rb_slots[kMaxDFlash2Slots];
                    int c_n = 0;
                    int rb_n = 0;
                    double batch_round_ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t_vcap_batch0).count();
                    std::shared_ptr<RequestState> b0_req = (B == 1) ? active[dec_indices[0]] : nullptr;
                    int b0_emitted = 0;
                    for (int b = B - 1; b >= 0; --b) {
                        auto& r = active[dec_indices[b]];
                        int rem_b = r->max_tokens - r->generated;
                        const auto outcome = !any_stochastic
                            ? evaluate_greedy_spec_accept(drafts[b], verify_out + b * L, batch_k, rem_b)
                            : evaluate_sampled_spec_accept(batch_sr[b], batch_k, rem_b);
                        int acc = outcome.accepted;
                        int32_t next_tok = outcome.next_token;
                        int emitted = outcome.emitted;
                        if (b == 0) b0_emitted = emitted;
                        r->spec_steps.fetch_add(1, std::memory_order_relaxed);
                        r->spec_drafted.fetch_add(batch_k, std::memory_order_relaxed);
                        r->spec_accepted.fetch_add(acc, std::memory_order_relaxed);
                        r->elastic_ctrl.observe_spec_round(B, batch_k, acc, emitted, batch_round_ms);
                        r->dyn_k = r->elastic_ctrl.current_solo_k();
                        if (adaptive_spec_enabled_) {
                            r->spec_governor.observe_spec(emitted, batch_round_ms);
                        }
                        if (!model_.dflash2_dir.empty()) r->used_dflash2.store(true, std::memory_order_relaxed);
                        if (emitted < L) {
                            rb_lens[rb_n] = emitted;
                            rb_slots[rb_n] = r->slot_id;
                            ++rb_n;
                        }
                        if (use_inplace_cache && (r->images.empty() || !r->cache_keys.empty())) {
                            slot_inplace_hwm[r->slot_id] = std::max(slot_inplace_hwm[r->slot_id], r->pos + L);
                            const int64_t ltag = (r->num_loops > 0) ? (static_cast<int64_t>(r->num_loops) << 32) : 0;
                            for (int k = 0; k < emitted; ++k) {
                                slot_inplace_toks[r->slot_id].push_back(static_cast<int64_t>(verify_in[b * L + k]) ^ ltag);
                            }
                        }
                        c_counts[c_n] = emitted;
                        c_starts[c_n] = r->pos;
                        c_slots[c_n] = r->slot_id;
                        c_aux_offs[c_n] = b * L;
                        ++c_n;
                        slot_dspark_written[r->slot_id] = r->pos + emitted;
                        bool done = false;
                        for (int j = 0; j < acc && !done && r->generated < r->max_tokens; ++j) {
                            r->think_tracker.on_token(drafts[b][j]);
                            r->pap_ace.on_token(drafts[b][j]);
                            r->dry_tracker.on_token(drafts[b][j]);
                            r->penalty_tracker.on_token(drafts[b][j]);
                            if (r->grammar) r->grammar->on_token(drafts[b][j]);
                            r->push_token(drafts[b][j]);
                            r->generated++;
                            if (tok_.is_stop_token(drafts[b][j])) done = true;
                        }
                        if (!done && r->generated < r->max_tokens) {
                            r->last_tok = next_tok;
                            r->think_tracker.on_token(r->last_tok);
                            r->pap_ace.on_token(r->last_tok);
                            r->dry_tracker.on_token(r->last_tok);
                            r->penalty_tracker.on_token(r->last_tok);
                            if (r->grammar) r->grammar->on_token(r->last_tok);
                            r->push_token(r->last_tok);
                            r->generated++;
                            if (tok_.is_stop_token(r->last_tok)) done = true;
                        }
                        r->pos += emitted;
                        publish_slot(r, true);
                        if (done || r->generated >= r->max_tokens) {
                            r->mark_done();
                            release_slot(r->slot_id);
                            active.erase(active.begin() + (ptrdiff_t)dec_indices[b]);
                        }
                    }
                    if (rb_n > 0) {
                        model_.rollback_conv_states_batch(rb_lens, rb_slots, rb_n);
                    }
                    if (c_n > 0) {
                        model_.commit_dspark_context_batch(c_counts, c_starts, c_slots, c_aux_offs, c_n);
                    }
                    if (is_df2) {
                        double round_ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t_vcap_batch0).count();
                        if (round_ms >= 0.5) {
                            vcap_cost_tracker.observe(B, L, max_seq_pos, round_ms, model_.tp_size);
                            if (B == 1 && b0_req && vcap_enabled && force_verify_k <= 0 &&
                                vcap_cost_tracker.has_entry(1, 1, max_seq_pos)) {
                                double t1_ms = vcap_cost_tracker.cost_ms(1, 1, max_seq_pos, model_.tp_size);
                                b0_req->df2_bypass_guard.observe_spec_round(b0_emitted, round_ms, t1_ms);
                            }
                        }
                    }
                    continue;
                    } // if (batch_k > 0)
                    }
                }
                }
            }

            // 4. Parallel continuous-batching decode step across ALL ready-to-decode sequences!
            // When prefilling slots are interleaved, run up to 4 decode steps per chunk so newly
            // finished cache-hit requests emit their first visible token immediately and stream smoothly.
            const int decode_burst = group_policy.decode_steps(yield_to_decode, active.size() - dec_indices.size());
            for (int step = 0; step < decode_burst; ++step) {
                std::vector<size_t> batch_idx;
                batch_idx.reserve(active.size());
                for (size_t i = 0; i < active.size(); ++i) {
                    if (active[i]->prefill_done) batch_idx.push_back(i);
                }
                for (int k = (int)batch_idx.size() - 1; k >= 0; --k) {
                    auto& r = active[batch_idx[k]];
                    if (r->check_cancelled()) {
                        finish_active_at(batch_idx[k]);
                        batch_idx.erase(batch_idx.begin() + k);
                        for (size_t m = (size_t)k; m < batch_idx.size(); ++m) batch_idx[m]--;
                        continue;
                    }
                    if (!ensure_blocks(r->slot_id, r->pos + 1)) {
                        finish_active_at(batch_idx[k], "KV cache block pool exhausted",
                                         503, "server_error", "kv_cache_exhausted", false);
                        batch_idx.erase(batch_idx.begin() + k);
                        for (size_t m = (size_t)k; m < batch_idx.size(); ++m) batch_idx[m]--;
                    }
                }
                if (batch_idx.empty()) break;
                int B = (int)batch_idx.size();
                std::vector<int32_t> h_toks(B), h_slots(B), h_pos(B), h_out(B);
                std::vector<uint8_t> keep_ds(B, 0);
                bool any_stochastic = false;
                bool any_grammar = false;
                bool any_host_logits = false;
                const bool has_mtp_tap_ring = supports_mtp_tap_ring_compat(model_);
                for (int b = 0; b < B; ++b) {
                    auto& r = active[batch_idx[b]];
                    keep_ds[b] = (!r->grammar_constraining() && r->dspark_ready && r->slot_id < model_.max_dspark_slots() && model_.draft_k > 0 &&
                                  B <= model_.max_batch_tokens &&
                                  slot_dspark_valid[r->slot_id] && slot_dspark_written[r->slot_id] == r->pos) ? 1 : 0;
                    if (!keep_ds[b] && !has_mtp_tap_ring) {
                        r->dspark_ready = false;
                        slot_dspark_valid[r->slot_id] = false;
                        slot_dspark_start[r->slot_id] = -1;
                    }
                    if (r->grammar_constraining()) any_grammar = true;
                    if (r->needs_host_logits()) any_host_logits = true;
                    if (r->temperature > 0.0f || r->think_tracker.end_message_bias() > 0.0f || r->dry_tracker.is_armed() || r->needs_host_logits()) any_stochastic = true;
                    h_toks[b] = r->last_tok;
                    h_slots[b] = r->slot_id;
                    h_pos[b] = r->pos;
                }
                int min_pos = h_pos[0];
                for (int b = 1; b < B; ++b) min_pos = std::min(min_pos, h_pos[b]);
                int common_pages = use_inplace_cache
                    ? compute_common_inplace_prefix_pages(slot_inplace_toks, h_slots.data(), B, min_pos, model_.cfg.rel_extent)
                    : compute_common_prefix_pages(slot_blocks, h_slots.data(), B, min_pos, model_.cfg.rel_extent);
                model_.set_common_prefix_pages(common_pages);
                auto run_logits_decode = [&]() {
                    model_.forward_batch_decode_logits(h_toks.data(), h_slots.data(), h_pos.data(), B, verify_logits);
                    const size_t V = (size_t)model_.cfg.unpadded_vocab_size;
                    std::vector<std::pair<int32_t, float>> dry_pens;
                    for (int b = 0; b < B; ++b) {
                        auto& r = active[batch_idx[b]];
                        float* row_logits = verify_logits.data() + (size_t)b * V;
                        if (r->grammar_constraining()) {
                            r->grammar->apply_mask(row_logits, model_.cfg.unpadded_vocab_size);
                        }
                        float tb = r->think_tracker.end_message_bias();
                        int32_t btok = (tb > 0.0f) ? r->think_tracker.end_message_id : -1;
                        const std::vector<std::pair<int32_t, float>>* dp = nullptr;
                        if (r->dry_tracker.is_armed()) {
                            r->dry_tracker.compute_penalties(nullptr, 0, dry_pens);
                            if (!dry_pens.empty()) dp = &dry_pens;
                        }
                        float eff_softcap = model_.cfg.final_logit_softcapping;
                        if (r->penalty_tracker.active()) {
                            if (eff_softcap > 0.0f) {
                                apply_final_logit_softcap(row_logits, model_.cfg.unpadded_vocab_size, eff_softcap);
                                eff_softcap = 0.0f;
                            }
                            r->penalty_tracker.apply_logits(row_logits, model_.cfg.unpadded_vocab_size);
                        }
                        h_out[b] = sample_token(row_logits,
                                                model_.cfg.unpadded_vocab_size,
                                                r->temperature, r->top_p, r->rng,
                                                eff_softcap,
                                                btok, tb, r->top_k, r->min_p, dp);
                        if (r->return_logprobs) {
                            r->push_logprob(
                                compute_token_logprob(row_logits, model_.cfg.unpadded_vocab_size,
                                                      h_out[b], r->top_logprobs,
                                                      eff_softcap));
                        }
                    }
                };
                auto t_plain0 = std::chrono::steady_clock::now();
                if (!any_stochastic && !any_grammar) {
                    model_.forward_batch_decode_greedy(h_toks.data(), h_slots.data(), h_pos.data(), B, h_out.data());
                } else if constexpr (requires(ModelT& m,
                                              const int32_t* t, const int32_t* s, const int32_t* p, int n,
                                              const float* temps, const float* top_ps, std::mt19937* const* rngs,
                                              const ThinkingBudgetTracker* const* thinks, int32_t* out,
                                              const int* top_ks, const float* min_ps,
                                              const DryRepetitionTracker* const* drys) {
                    m.forward_batch_decode_sampled(t, s, p, n, temps, top_ps, rngs, thinks, out, top_ks, min_ps, drys);
                }) {
                    if (!any_grammar && !any_host_logits) {
                        std::vector<float> b_temps(B), b_top_ps(B), b_min_ps(B);
                        std::vector<int> b_top_ks(B);
                        std::vector<std::mt19937*> b_rngs(B);
                        std::vector<const ThinkingBudgetTracker*> b_thinks(B);
                        std::vector<const DryRepetitionTracker*> b_drys(B);
                        for (int b = 0; b < B; ++b) {
                            auto& r = active[batch_idx[b]];
                            b_temps[b] = r->temperature;
                            b_top_ps[b] = r->top_p;
                            b_min_ps[b] = r->min_p;
                            b_top_ks[b] = r->top_k;
                            b_rngs[b] = &r->rng;
                            b_thinks[b] = (r->think_tracker.end_message_bias() > 0.0f) ? &r->think_tracker : nullptr;
                            b_drys[b] = r->dry_tracker.is_armed() ? &r->dry_tracker : nullptr;
                        }
                        model_.forward_batch_decode_sampled(
                            h_toks.data(), h_slots.data(), h_pos.data(), B,
                            b_temps.data(), b_top_ps.data(), b_rngs.data(), b_thinks.data(),
                            h_out.data(), b_top_ks.data(), b_min_ps.data(), b_drys.data());
                    } else {
                        run_logits_decode();
                    }
                } else {
                    run_logits_decode();
                }
                for (int b = 0; b < B; ++b) {
                    if (keep_ds[b]) {
                        commit_dspark_context_compat(model_, 1, h_pos[b], h_slots[b], b);
                        slot_dspark_written[h_slots[b]] = h_pos[b] + 1;
                    } else if (has_mtp_tap_ring) {
                        slot_dspark_written[h_slots[b]] = h_pos[b] + 1;
                    }
                }
                double plain_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t_plain0).count();
#ifdef WARPGRID_BENCH_COHORT
                if (active[batch_idx[0]]->cohort_id >= 0) {
                    std::string rows;
                    for (int b = 0; b < B; ++b) {
                        rows += " " + std::to_string(active[batch_idx[b]]->cohort_id)
                              + ":" + std::to_string(h_slots[b]) + ":" + std::to_string(h_pos[b]);
                    }
                    std::fprintf(stderr, "[cohort] D %lld %.6f %d%s\n", cohort_us(), plain_ms, B, rows.c_str());
                }
#endif
                if (model_.draft_k > 0) {
                    for (int b = 0; b < B; ++b) {
                        auto& r = active[batch_idx[b]];
                        ensure_elastic_ctrl(r);
                        r->elastic_ctrl.observe_plain_step(B, plain_ms);
                        r->dyn_k = r->elastic_ctrl.current_solo_k();
                    }
                }
                if (B == 1 && !model_.dflash2_dir.empty()) {
                    if (plain_ms >= 0.5) {
                        vcap_cost_tracker.observe(1, 1, h_pos[0], plain_ms, model_.tp_size);
                    }
                }

                if (adaptive_spec_enabled_ && B >= 1) {
                    double step_ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t_plain0).count();
                    for (int b = 0; b < B; ++b) {
                        active[batch_idx[b]]->spec_governor.observe_baseline(step_ms);
                    }
                }

                for (int b = B - 1; b >= 0; --b) {
                    size_t ai = batch_idx[b];
                    auto& r = active[ai];
                    if (use_inplace_cache && (r->images.empty() || !r->cache_keys.empty())) {
                        const int64_t ltag = (r->num_loops > 0) ? (static_cast<int64_t>(r->num_loops) << 32) : 0;
                        slot_inplace_toks[r->slot_id].push_back(static_cast<int64_t>(h_toks[b]) ^ ltag);
                    }
                    if (r->check_cancelled()) {
                        r->mark_done();
                        release_slot(r->slot_id);
                        active.erase(active.begin() + (ptrdiff_t)ai);
                        continue;
                    }
                    r->last_tok = h_out[b];
                    r->think_tracker.on_token(r->last_tok);
                    r->pap_ace.on_token(r->last_tok);
                    r->dry_tracker.on_token(r->last_tok);
                    r->penalty_tracker.on_token(r->last_tok);
                    if (r->grammar) r->grammar->on_token(r->last_tok);
                    r->pos += 1;
                    r->generated += 1;
                    r->push_token(r->last_tok);
                    publish_slot(r, false);
                    if (tok_.is_stop_token(r->last_tok) || r->generated >= r->max_tokens) {
#ifdef WARPGRID_BENCH_COHORT
                        if (r->cohort_id >= 0)
                            std::fprintf(stderr, "[cohort] F %lld %d %d %d\n", cohort_us(),
                                         r->cohort_id, r->generated, int(!tok_.is_stop_token(r->last_tok)));
#endif
                        r->mark_done();
                        release_slot(r->slot_id);
                        active.erase(active.begin() + (ptrdiff_t)ai);
                    }
                }
            }
        }
        if (stop_worker_) {
            drain_all_requests("server shutting down", 503, "server_error", "service_unavailable");
        }
        }, [&](const std::string& reason) {
            if constexpr (requires(ModelT& m) { m.abort_tp(); }) {
                model_.abort_tp();
            }
            if (admitting_req) {
                auto r = std::move(admitting_req);
                metrics_.on_dequeue();
                r->mark_done(reason, 503, "server_error", "worker_unhealthy");
            }
            while (!active.empty()) {
                auto r = std::move(active.back());
                active.pop_back();
                if (r) {
                    if (r->slot_id >= 0) metrics_.clear_slot(r->slot_id);
                    r->mark_done(reason, 503, "server_error", "worker_unhealthy");
                }
            }
            drain_pending_requests(sched_mu_, pending_, reason, 503, "server_error", "worker_unhealthy");
            drain_pending_reap_requests(reason);
        });
    }

    void handle_reap_profile(socket_t fd, bool reset, const std::string& cors) override {
        bool supported = false;
        if constexpr (requires { model_.supports_reap_profile(); }) {
            supported = model_.supports_reap_profile();
        }
        if (!supported) {
            send_json(fd, 404, "{\"error\":\"reap profiling not enabled\"}", cors);
            return;
        }
        if (!is_healthy() || stop_worker_.load(std::memory_order_acquire)) {
            send_json(fd, 503,
                      format_openai_error_json(unhealthy_reason(), "server_error", "worker_unhealthy"),
                      cors);
            return;
        }
        auto rr = std::make_shared<ReapDumpRequest>();
        rr->reset = reset;
        {
            std::lock_guard<std::mutex> lk(sched_mu_);
            if (stop_worker_.load(std::memory_order_acquire)) {
                send_json(fd, 503,
                          format_openai_error_json("server shutting down", "server_error", "service_unavailable"),
                          cors);
                return;
            }
            if (!is_healthy()) {
                send_json(fd, 503,
                          format_openai_error_json(unhealthy_reason(), "server_error", "worker_unhealthy"),
                          cors);
                return;
            }
            pending_reap_.push_back(rr);
        }
        sched_cv_.notify_one();
        {
            std::unique_lock<std::mutex> rlk(rr->mu);
            rr->cv.wait(rlk, [&]() { return rr->done; });
        }
        if (!rr->error.empty()) {
            send_json(fd, 500, std::string("{\"error\":") + json::escape_str(rr->error) + "}", cors);
            return;
        }
        send_text(fd, 200, "text/tab-separated-values; charset=utf-8", rr->tsv, cors);
    }

    enum class ParseMode { None, Header, Thinking, Content, ToolJson };

    bool encode_chat_tokens_for_request(const json::Value& chat_req,
                                        std::vector<int32_t>& out_tokens,
                                        std::string& out_err) {
        std::vector<PreprocessedImage> images;
        if (!preprocess_request_images(model_, chat_req, images)) {
            out_err = "invalid or unsupported image_url (base64 data:image/... URLs only)";
            return false;
        }
        if (!images.empty() && !model_.has_vision()) {
            out_err = "loaded model checkpoint has no vision encoder";
            return false;
        }
        std::vector<int> img_counts;
        img_counts.reserve(images.size());
        for (const auto& img : images) img_counts.push_back(img.num_tokens());
        std::vector<std::pair<int,int>> img_grids;
        img_grids.reserve(images.size());
        for (const auto& img : images) img_grids.push_back({img.grid_h, img.grid_w});
        const std::vector<int>* counts = img_counts.empty() ? nullptr : &img_counts;
        const std::vector<std::pair<int,int>>* grids = img_grids.empty() ? nullptr : &img_grids;
        const int req_max_tokens = resolve_requested_max_tokens(chat_req, model_.max_seq_len);
        const int reserve_ans = parse_reserve_answer_tokens(chat_req, default_reserve_answer_tokens_);
        if (tok_.chat_template == Tokenizer::ChatTemplate::Hy4Flash &&
            Tokenizer::hy4_flash_skips_short_thinking(chat_req, req_max_tokens, reserve_ans)) {
            json::Value direct_req = chat_req;
            direct_req.obj["reasoning_effort"] = json::parse("\"no_think\"");
            out_tokens = tok_.encode_chat(direct_req, counts, grids);
        } else {
            out_tokens = tok_.encode_chat(chat_req, counts, grids);
        }
        return true;
    }

    void handle_tokenize(socket_t fd, const json::Value& req, const std::string& cors) override {
        handle_tokenize_with_tokenizer(
            fd, tok_, model_.max_seq_len, req, cors,
            [this](const json::Value& chat_req, std::vector<int32_t>& out_tokens, std::string& out_err) -> bool {
                return encode_chat_tokens_for_request(chat_req, out_tokens, out_err);
            });
    }

    void handle_anthropic_count_tokens(socket_t fd, const json::Value& req, const std::string& cors) override {
        handle_anthropic_count_tokens_with_tokenizer(
            fd, req, cors,
            [this](const json::Value& chat_req, std::vector<int32_t>& out_tokens, std::string& out_err) -> bool {
                return encode_chat_tokens_for_request(chat_req, out_tokens, out_err);
            });
    }

    void handle_anthropic_messages(socket_t fd, const json::Value& req, const std::string& cors) override {
        json::Value openai_req;
        std::string err;
        if (!translate_anthropic_messages_request(req, openai_req, err, true)) {
            metrics_.on_request_error();
            send_json(fd, 400, format_anthropic_error_json("invalid_request_error", err), cors);
            return;
        }
        handle_chat_impl(fd, openai_req, ChatApiFormat::Anthropic);
    }

    void handle_chat(socket_t fd, const json::Value& req) override {
        handle_chat_impl(fd, req, ChatApiFormat::OpenAI);
    }

    void handle_chat_impl(socket_t fd, const json::Value& req, ChatApiFormat api_fmt) {
        const bool is_anthropic = (api_fmt == ChatApiFormat::Anthropic);
        auto send_api_error = [&](int status, const std::string& message,
                                  const std::string& type, const std::string& code,
                                  const std::string& param = "",
                                  const std::string& extra_hdr = "") {
            metrics_.on_request_error();
            if (is_anthropic) {
                send_json(fd, status,
                          format_anthropic_error_json(anthropic_error_type_for_status(status), message),
                          extra_hdr);
            } else {
                send_json(fd, status, format_openai_error_json(message, type, code, param), extra_hdr);
            }
        };
        bool stream = req.contains("stream") && req["stream"].as_bool(false);
        bool include_usage_chunk = false;
        std::string so_err;
        if (!is_anthropic && !parse_stream_include_usage(req, include_usage_chunk, so_err)) {
            send_api_error(400, so_err, "invalid_request_error", "invalid_request", "stream_options");
            return;
        }
        std::string req_err, req_param;
        if (!validate_chat_request_params(req, req_err, req_param)) {
            send_api_error(400, req_err, "invalid_request_error", "invalid_request", req_param);
            return;
        }
        const bool tc_req_ok = (tok_.chat_format == ChatFormat::DeepSeek)
            ? chat_format_spec(ChatFormat::DeepSeek).supports_tool_choice_required
            : chat_template_spec(tok_.chat_template).supports_tool_choice_required;
        const bool tc_named_ok = (tok_.chat_format == ChatFormat::DeepSeek)
            ? chat_format_spec(ChatFormat::DeepSeek).supports_named_tool_choice
            : chat_template_spec(tok_.chat_template).supports_named_tool_choice;
        if (!validate_tool_choice_request(req, tc_req_ok, tc_named_ok, req_err, req_param)) {
            send_api_error(400, req_err, "invalid_request_error", "invalid_request", req_param);
            return;
        }
        int default_loops = 0;
        int max_loops = 0;
        if constexpr (requires(const ModelT& m) { m.default_num_loops(); m.max_num_loops(); }) {
            default_loops = model_.default_num_loops();
            max_loops = model_.max_num_loops();
        }
        int requested_loops = 0;
        if (!parse_requested_num_loops(req, default_loops, max_loops,
                                       requested_loops, req_err, req_param)) {
            send_api_error(400, req_err, "invalid_request_error", "invalid_request", req_param);
            return;
        }
        std::vector<std::string> stop_seqs;
        std::string stop_err;
        if (!parse_stop_sequences(req, stop_seqs, stop_err, is_anthropic ? 64 : kMaxStopSequences)) {
            send_api_error(400, stop_err, "invalid_request_error", "invalid_request", is_anthropic ? "stop_sequences" : "stop");
            return;
        }
        ResponseFormatConfig rf_cfg;
        std::string rf_err;
        if (!parse_response_format(req, rf_cfg, rf_err)) {
            send_api_error(400, rf_err, "invalid_request_error", "invalid_request", "response_format");
            return;
        }
        auto st = std::make_shared<RequestState>();
        st->client_fd.store(fd, std::memory_order_relaxed);
        struct ClientFdGuard {
            std::shared_ptr<RequestState> req;
            ~ClientFdGuard() {
                if (req) req->client_fd.store(kInvalidSocket, std::memory_order_relaxed);
            }
        } client_fd_guard{st};
        st->max_tokens = resolve_requested_max_tokens(req, model_.max_seq_len);
        st->num_loops = requested_loops;
        auto sp = parse_sampling_params(
            req, default_temp_, default_top_p_, default_thinking_budget_, default_top_k_,
            default_min_p_, default_dry_multiplier_, default_dry_base_,
            default_dry_allowed_length_, default_dry_penalty_last_n_);
        st->temperature = sp.temperature;
        st->top_p = sp.top_p;
        st->top_k = sp.top_k;
        st->min_p = sp.min_p;
        st->seed = sp.seed;
        st->rng.seed(st->seed);
        st->think_tracker.budget = sp.thinking_budget;
        st->dry_tracker.multiplier = sp.dry_multiplier;
        st->dry_tracker.base = sp.dry_base;
        st->dry_tracker.allowed_length = sp.dry_allowed_length;
        st->dry_tracker.penalty_last_n = sp.dry_penalty_last_n;
        if (!dry_breaker_table_.empty()) {
            st->dry_tracker.breakers = dry_breaker_table_.data();
            st->dry_tracker.breaker_size = dry_breaker_table_.size();
        }
        st->penalty_tracker.frequency_penalty = sp.frequency_penalty;
        st->penalty_tracker.presence_penalty = sp.presence_penalty;
        st->penalty_tracker.repetition_penalty = sp.repetition_penalty;
        st->penalty_tracker.logit_bias = sp.logit_bias;
        st->return_logprobs = sp.return_logprobs;
        st->top_logprobs = sp.top_logprobs;
        st->t_start = std::chrono::steady_clock::now();
        st->start_unix_ns = now_unix_ns();

        if (!preprocess_request_images(model_, req, st->images)) {
            send_api_error(400, "invalid or unsupported image_url (base64 data:image/... URLs only)",
                           "invalid_request_error", "invalid_image", "messages");
            return;
        }
        if (!st->images.empty() && !model_.has_vision()) {
            send_api_error(400, "loaded model checkpoint has no vision encoder",
                           "invalid_request_error", "vision_not_supported", "messages");
            return;
        }
        std::vector<int> img_counts;
        img_counts.reserve(st->images.size());
        for (const auto& img : st->images) img_counts.push_back(img.num_tokens());
        std::vector<std::pair<int,int>> img_grids;
        img_grids.reserve(st->images.size());
        for (const auto& img : st->images) img_grids.push_back({img.grid_h, img.grid_w});
        const std::vector<std::pair<int,int>>* grids = img_grids.empty() ? nullptr : &img_grids;
        const int reserve_ans = parse_reserve_answer_tokens(req, default_reserve_answer_tokens_);
        const std::vector<int>* counts = img_counts.empty() ? nullptr : &img_counts;
        if (tok_.chat_template == Tokenizer::ChatTemplate::Hy4Flash &&
            Tokenizer::hy4_flash_skips_short_thinking(req, st->max_tokens, reserve_ans)) {
            json::Value direct_req = req;
            direct_req.obj["reasoning_effort"] = json::parse("\"no_think\"");
            st->prompt_ids = tok_.encode_chat(direct_req, counts, grids);
        } else {
            st->prompt_ids = tok_.encode_chat(req, counts, grids);
        }
        st->think_tracker.configure(
            tok_.thinking_id, tok_.thinking_end_id, tok_.end_message_id,
            tok_.prompt_opens_thinking(st->prompt_ids));
        st->pap_ace.configure(
            parse_pap_ace_config(req, default_pap_ace_cfg_),
            tok_.thinking_id, tok_.thinking_end_id,
            tok_.prompt_opens_thinking(st->prompt_ids));
        if (tok_.chat_template == Tokenizer::ChatTemplate::MuseGlimmer) {
            st->think_tracker.configure_muse(
                tok_.muse_start_id, tok_.muse_message_id, tok_.muse_eom_id,
                [this](int32_t id) { return tok_.decode_token(id, false); },
                tok_.prompt_opens_muse_content(st->prompt_ids));
        }
        if (rf_cfg.type != ResponseFormatType::Text) {
            const ToolGrammarMode tg_mode = resolve_tool_grammar_mode(req);
            if (tg_mode != ToolGrammarMode::SkipJsonForToolCall) {
                std::call_once(json_vocab_once_, [&]() { json_vocab_index_.build(tok_); });
                std::string g_err;
                st->grammar = build_request_grammar_matcher(
                    rf_cfg, &json_vocab_index_, tok_, st->prompt_ids, g_err,
                    tg_mode == ToolGrammarMode::JsonOrToolCall);
                if (!st->grammar) {
                    send_api_error(400, g_err, "invalid_request_error", "invalid_request", "response_format");
                    return;
                }
            }
        }
        if (prefill_scout_.enabled() && st->images.empty()) {
            auto scout_res = prefill_scout_.prune(st->prompt_ids);
            if (scout_res.applied) {
                st->prompt_ids = std::move(scout_res.pruned_tokens);
            }
        }
        if (!st->images.empty()) {
            int expected_img_toks = 0;
            for (int c : img_counts) expected_img_toks += c;
            int actual_img_toks = 0;
            for (int32_t id : st->prompt_ids) {
                if (id == tok_.image_token_id) actual_img_toks++;
            }
            if (actual_img_toks != expected_img_toks) {
                send_api_error(400, "image placeholder token count mismatch",
                               "invalid_request_error", "invalid_image", "messages");
                return;
            }
            std::vector<uint64_t> img_hashes;
            img_hashes.reserve(st->images.size());
            for (const auto& img : st->images) img_hashes.push_back(img.content_hash);
            st->cache_keys = build_multimodal_cache_keys(st->prompt_ids, tok_.image_token_id, img_counts, img_hashes);
        } else {
            st->cache_keys.reserve(st->prompt_ids.size());
            const int64_t loop_tag = (st->num_loops > 0) ? (static_cast<int64_t>(st->num_loops) << 32) : 0;
            for (int32_t t : st->prompt_ids) st->cache_keys.push_back(static_cast<int64_t>(t) ^ loop_tag);
        }
        int prompt_len = (int)st->prompt_ids.size();
        // Identify system + tool-schema boundary so concurrent agents sharing the same system
        // prompt + tools hit RadixPrefixCache on Turn 1 even when their user/task suffixes diverge.
        // Inkling emits a separate tool_declare message before leading system/developer messages.
        int leading_sys_msgs = 1;
        if (tok_.chat_template == Tokenizer::ChatTemplate::Inkling) {
            int cnt = 0;
            const auto tc_dir = Tokenizer::parse_tool_choice_directive(req);
            if (!tc_dir.is_none && req.contains("tools") && req["tools"].is_array() && !req["tools"].arr.empty()) {
                ++cnt;
                if ((tc_dir.has_tools && tc_dir.is_required) || tc_dir.forced_matched) {
                    ++cnt;
                }
            }
            if (req.contains("messages") && req["messages"].is_array()) {
                for (const auto& m : req["messages"].arr) {
                    if (!m.is_object() || !m.contains("role") || !m["role"].is_string()) break;
                    const std::string& role = m["role"].str;
                    if (role == "system" || role == "developer") ++cnt;
                    else break;
                }
            }
            if (cnt > 0) leading_sys_msgs = cnt;
        } else if (tok_.chat_template == Tokenizer::ChatTemplate::Ergo) {
            leading_sys_msgs = ergo_leading_system_message_count(req);
        }
        st->system_checkpoint_pos = find_system_boundary_checkpoint(
            st->prompt_ids, tok_.end_message_id, leading_sys_msgs);
        // Identify message-turn boundary (end of system/history before the final user message)
        // so single-snapshot low-mem mode and persistent SSD prefix cache share long documents across queries!
        if (st->shared_checkpoint_pos == 0) {
            st->shared_checkpoint_pos = find_turn_boundary_checkpoint(st->prompt_ids, tok_.end_message_id);
        }

        int clamped_max_tokens = clamp_max_tokens(prompt_len, st->max_tokens, model_.max_seq_len);
        if (clamped_max_tokens <= 0) {
            metrics_.on_request_error();
            fprintf(stderr, "[warpgrid] req_error 400 prompt=%d exceeds max_seq_len=%d\n",
                    prompt_len, model_.max_seq_len);
            if (is_anthropic) {
                send_json(fd, 400,
                          format_anthropic_error_json(
                              "invalid_request_error",
                              format_context_length_exceeded_message(prompt_len, model_.max_seq_len)));
            } else {
                send_json(fd, 400, format_context_length_exceeded_error_json(prompt_len, model_.max_seq_len));
            }
            return;
        }
        st->req_id = next_req_id_.fetch_add(1, std::memory_order_relaxed);
        st->max_tokens = clamped_max_tokens;
        st->think_tracker.set_budget(sp.thinking_budget, clamped_max_tokens, reserve_ans);

        bool loop_nudge_applied = false;
        SessionLoopResult session_loop_res;
        if (loop_stop_ && req.contains("messages") && req["messages"].is_array()) {
            session_loop_res = SessionLoopAnalyzer::analyze(req["messages"], loop_tool_threshold_);
            if (session_loop_res.triggered) {
                const char* act_str = loop_action_name(loop_action_);
                fprintf(stderr, "[warpgrid] warn: session_loop req#%llu prompt=%d tier=%s repeats=%d action=%s detail=\"%s\"\n",
                        (unsigned long long)st->req_id, prompt_len, session_loop_res.tier.c_str(),
                        session_loop_res.repeats, act_str, session_loop_res.detail.c_str());
                std::string extra_hdr = "X-WarpGrid-Loop-Detected: "
                    + SessionLoopAnalyzer::format_header_value(session_loop_res.tier, session_loop_res.repeats, act_str)
                    + "\r\n";
                if (loop_action_ == LoopAction::ContextError) {
                    metrics_.on_request_error();
                    if (is_anthropic) {
                        send_json(fd, 400,
                                  format_anthropic_error_json("invalid_request_error",
                                                              "Repetition loop detected (" + session_loop_res.detail + ")"),
                                  extra_hdr);
                    } else {
                        send_json(fd, 400,
                                  SessionLoopAnalyzer::format_context_error_json(
                                      session_loop_res.tier, session_loop_res.repeats, session_loop_res.detail),
                                  extra_hdr);
                    }
                    return;
                }
                std::string notice = (loop_action_ == LoopAction::CompactHint)
                    ? ("[warpgrid] Loop detected (" + session_loop_res.detail + "). Compacting context or changing approach is recommended.")
                    : ("[warpgrid] Stopped repetition loop (" + session_loop_res.detail + ").");
                json::Value loop_meta = SessionLoopAnalyzer::make_loop_json(
                    session_loop_res.tier, session_loop_res.repeats, act_str, session_loop_res.detail);
                if (is_anthropic) {
                    const std::string loop_msg_id =
                        "msg_" + std::to_string(st->start_unix_ns / 1000000ULL) + "_" + std::to_string(st->req_id);
                    if (stream) {
                        if (!send_sse_headers(fd, extra_hdr)) return;
                        AnthropicSseEmitter loop_sse(
                            [fd](const std::string& frame) { return HttpServerBase::send_all(fd, frame); },
                            loop_msg_id, served_name_, prompt_len, []() { return 0; });
                        if (loop_sse.push_text(notice)) {
                            loop_sse.finish("end_turn", nullptr, 0);
                        }
                    } else {
                        json::Value resp = build_anthropic_message_response(
                            loop_msg_id, served_name_, notice, "", {}, "end_turn", nullptr, prompt_len, 0, 0);
                        send_json(fd, 200, json::dump(resp), extra_hdr);
                    }
                    return;
                }
                if (stream) {
                    if (!send_sse_headers(fd, extra_hdr)) return;
                    std::string c1 = "{\"id\":\"chatcmpl-warpgrid\",\"object\":\"chat.completion.chunk\",\"model\":"
                        + json::escape_str(served_name_) + ",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":"
                        + json::escape_str(notice) + "},\"finish_reason\":null}]}";
                    send_all(fd, "data: " + c1 + "\n\n");
                    send_sse_done(fd, served_name_, "stop", prompt_len, 0, 0,
                                  ",\"warpgrid_loop\":" + json::dump(loop_meta), include_usage_chunk);
                } else {
                    json::Value resp = build_chat_completion_response(
                        served_name_, notice, "", {}, "stop", prompt_len, 0, 0);
                    resp["warpgrid_loop"] = std::move(loop_meta);
                    send_json(fd, 200, json::dump(resp), extra_hdr);
                }
                return;
            }
            if (session_loop_res.warn && loop_nudge_) {
                st->temperature = std::max(st->temperature, 1.0f);
                st->top_p = 1.0f;
                st->min_p = 0.0f;
                loop_nudge_applied = true;
                fprintf(stderr, "[warpgrid] info: loop_nudge req#%llu tier=%s repeats=%d -> temp=%.2f top_p=1.00 min_p=0.00\n",
                        (unsigned long long)st->req_id, session_loop_res.tier.c_str(),
                        session_loop_res.repeats, st->temperature);
            }
        }

        if (verbose_) {
            fprintf(stderr, "[warpgrid-v] req#%llu start prompt=%d max_tokens=%d temp=%.2f top_p=%.2f stream=%d\n",
                    (unsigned long long)st->req_id, prompt_len, st->max_tokens, st->temperature, st->top_p, (int)stream);
        }

        if (stream) {
            std::string extra_hdr;
            if (loop_nudge_applied) {
                extra_hdr = "X-WarpGrid-Loop-Detected: "
                    + SessionLoopAnalyzer::format_header_value(session_loop_res.tier, session_loop_res.repeats, "nudge")
                    + "\r\n";
            }
            if (!send_sse_headers(fd, extra_hdr)) return;
        }

#ifdef WARPGRID_BENCH_COHORT
        if (req.contains("wg_bench_id") && req["wg_bench_id"].is_number()) {
            const auto id = req["wg_bench_id"].as_i64(-1);
            if (id >= 0 && id < 16 && req["wg_bench_id"].num == id) st->cohort_id = static_cast<int>(id);
        }
#endif
        if (!enqueue_request_or_reject(sched_mu_, sched_cv_, pending_, stop_worker_, fd, stream, st, api_fmt)) {
            return;
        }

        const bool muse_prefilled_content = tok_.prompt_opens_muse_content(st->prompt_ids);
        ParseMode mode = muse_prefilled_content ? ParseMode::Content : ParseMode::None;
        bool gemma4_channel_hdr = false;
        std::string gemma4_hdr_buf;
        bool muse_in_header = (tok_.chat_template == Tokenizer::ChatTemplate::MuseGlimmer) && !muse_prefilled_content;
        std::string muse_hdr_buf;
        bool muse_in_atem = false;
        std::string muse_atem_buf;
        std::string full_reasoning, full_content, tool_buf, recent_tail;
        std::string pending_reasoning_utf8, pending_content_utf8;
        std::vector<json::Value> tool_calls;
        int completion_tokens = 0;
        std::string finish_reason = "length";
        const json::Value* req_tools = (req.contains("tools") && req["tools"].is_array()) ? &req["tools"] : nullptr;
        const bool text_tool_tags = (req_tools != nullptr && !req_tools->arr.empty() && tok_.invoke_tool_id < 0);
        std::string text_tool_open_buf;
        std::string text_tool_close_buf;
        bool text_tool_saw_non_ws = false;
        bool text_tool_is_json = false;
        bool text_tool_in_str = false;
        bool text_tool_escaped = false;
        bool muse_atem_bare_invoke = false;
        static constexpr std::string_view kOpenToolTag = "<tool_call>";
        static constexpr std::string_view kCloseToolTag = "</tool_call>";
        static constexpr std::string_view kOpenFenceTag = "```tool_call";
        static constexpr std::string_view kCloseFenceTag = "```";
        std::string_view active_close_tag = kCloseToolTag;
        auto reset_text_tool_scan = [&]() {
            text_tool_close_buf.clear();
            text_tool_saw_non_ws = false;
            text_tool_is_json = false;
            text_tool_in_str = false;
            text_tool_escaped = false;
        };

        auto parse_mode_name = [](ParseMode m) -> const char* {
            switch (m) {
                case ParseMode::Header: return "header";
                case ParseMode::Thinking: return "thinking";
                case ParseMode::Content: return "content";
                case ParseMode::ToolJson: return "tool_json";
                default: return "none";
            }
        };
        auto publish_stream_state = [&]() {
            int sid = st->assigned_slot.load(std::memory_order_acquire);
            if (sid >= 0) {
                metrics_.update_slot_stream(sid, st->req_id, parse_mode_name(mode), tool_buf.size(), recent_tail);
            }
        };
        auto set_mode = [&](ParseMode next_mode) {
            if (mode == next_mode) return;
            ParseMode prev = mode;
            mode = next_mode;
            if (verbose_) {
                int sid = st->assigned_slot.load(std::memory_order_acquire);
                fprintf(stderr, "[warpgrid-v] req#%llu slot=%d gen=%d mode=%s->%s tool_buf=%zuB\n",
                        (unsigned long long)st->req_id, sid, completion_tokens,
                        parse_mode_name(prev), parse_mode_name(mode), tool_buf.size());
            }
            publish_stream_state();
        };

        const int ka_ms = keepalive_interval_ms_.load(std::memory_order_relaxed);
        const std::string ant_msg_id =
            "msg_" + std::to_string(st->start_unix_ns / 1000000ULL) + "_" + std::to_string(st->req_id);
        std::unique_ptr<AnthropicSseEmitter> ant_sse;
        if (is_anthropic && stream) {
            ant_sse = std::make_unique<AnthropicSseEmitter>(
                [fd](const std::string& frame) { return HttpServerBase::send_all(fd, frame); },
                ant_msg_id,
                served_name_,
                prompt_len,
                [st]() { return st->cached_tokens; });
        }
        SseDeltaEmitter sse{fd, served_name_, stream, ka_ms, ant_sse.get()};
        StopSequenceMatcher stop_matcher(std::move(stop_seqs));
        bool stop_triggered = false;
        struct PendingContentLogprob {
            size_t start_off = 0;
            size_t end_off = 0;
            TokenLogprobEntry entry;
        };
        std::vector<PendingContentLogprob> raw_content_logprobs;
        size_t raw_content_bytes = 0;
        size_t content_fed_bytes = 0;
        size_t stop_accepted_bytes = 0;
        size_t streamed_lp_cursor = 0;

        auto record_content_logprob = [&](const std::string& piece, bool has_lp, TokenLogprobEntry& lp) {
            if (piece.empty()) return;
            if (has_lp && !stop_triggered) {
                const size_t s_off = raw_content_bytes;
                raw_content_bytes += piece.size();
                raw_content_logprobs.push_back(PendingContentLogprob{s_off, raw_content_bytes, std::move(lp)});
            } else {
                raw_content_bytes += piece.size();
            }
        };

        auto discard_unemitted_logprobs = [&]() {
            while (!raw_content_logprobs.empty() && raw_content_logprobs.back().end_off > content_fed_bytes) {
                raw_content_logprobs.pop_back();
            }
            if (streamed_lp_cursor > raw_content_logprobs.size()) {
                streamed_lp_cursor = raw_content_logprobs.size();
            }
            raw_content_bytes = content_fed_bytes;
        };

        auto collect_stream_logprobs = [&](bool& has_lp, json::Value& lp_json) {
            has_lp = false;
            if (!stream || !st->return_logprobs || is_anthropic) return;
            std::vector<TokenLogprobEntry> batch;
            while (streamed_lp_cursor < raw_content_logprobs.size()) {
                const auto& item = raw_content_logprobs[streamed_lp_cursor];
                const bool is_empty_tok = (item.start_off == item.end_off);
                if (item.end_off <= stop_accepted_bytes && (!is_empty_tok || item.start_off < stop_accepted_bytes)) {
                    batch.push_back(item.entry);
                    ++streamed_lp_cursor;
                } else {
                    break;
                }
            }
            if (!batch.empty()) {
                lp_json = build_openai_logprobs_json(batch, [&](int32_t id) { return tok_.decode_token(id); });
                has_lp = true;
            }
        };

        auto push_content_utf8 = [&](const std::string& chunk) -> bool {
            if (chunk.empty()) return true;
            pending_content_utf8 += chunk;
            std::string ready = extract_complete_utf8_prefix(pending_content_utf8);
            if (ready.empty()) return true;
            full_content += ready;
            bool has_lp = false;
            json::Value lp_json;
            collect_stream_logprobs(has_lp, lp_json);
            return sse.send_delta("content", ready, has_lp ? &lp_json : nullptr);
        };

        auto flush_content_utf8 = [&]() -> bool {
            if (pending_content_utf8.empty()) return true;
            full_content += HttpServerBase::sanitize_utf8_for_json(pending_content_utf8);
            bool has_lp = false;
            json::Value lp_json;
            collect_stream_logprobs(has_lp, lp_json);
            bool ok = sse.send_delta("content", pending_content_utf8, has_lp ? &lp_json : nullptr);
            pending_content_utf8.clear();
            return ok;
        };

        auto flush_pending_utf8 = [&]() -> bool {
            bool ok = true;
            if (!text_tool_close_buf.empty()) {
                tool_buf += text_tool_close_buf;
                text_tool_close_buf.clear();
            }
            if (!text_tool_open_buf.empty()) {
                if (mode == ParseMode::ToolJson) {
                    tool_buf += text_tool_open_buf;
                    text_tool_open_buf.clear();
                } else {
                    content_fed_bytes += text_tool_open_buf.size();
                    if (raw_content_bytes < content_fed_bytes) raw_content_bytes = content_fed_bytes;
                    auto sr = stop_matcher.push(text_tool_open_buf);
                    text_tool_open_buf.clear();
                    if (!sr.emit.empty()) {
                        stop_accepted_bytes += sr.emit.size();
                        ok = push_content_utf8(sr.emit) && ok;
                    }
                    if (sr.matched) stop_triggered = true;
                }
            }
            if (!pending_reasoning_utf8.empty()) {
                ok = sse.flush_utf8("reasoning", pending_reasoning_utf8, full_reasoning) && ok;
            }
            if (!stop_triggered && stop_matcher.active()) {
                std::string tail = stop_matcher.flush();
                if (!tail.empty()) {
                    stop_accepted_bytes += tail.size();
                    ok = push_content_utf8(tail) && ok;
                }
            }
            if (!pending_content_utf8.empty()) {
                ok = flush_content_utf8() && ok;
            }
            return ok;
        };

        auto emit_content_piece = [&](const std::string& text) -> bool {
            if (text.empty()) return true;
            content_fed_bytes += text.size();
            if (raw_content_bytes < content_fed_bytes) raw_content_bytes = content_fed_bytes;
            auto sr = stop_matcher.push(text);
            bool ok = true;
            if (!sr.emit.empty()) {
                stop_accepted_bytes += sr.emit.size();
                ok = push_content_utf8(sr.emit);
            }
            if (sr.matched) {
                stop_triggered = true;
                if (ok) {
                    ok = flush_content_utf8();
                }
                finish_reason = "stop";
            }
            return ok;
        };

        const bool tool_choice_none = req["tool_choice"].as_str() == "none";
        const bool allow_parallel_tool_calls =
            !(req.contains("parallel_tool_calls") && req["parallel_tool_calls"].is_bool() &&
              !req["parallel_tool_calls"].as_bool(true));
        bool dropped_tool_call = false;
        auto finish_tool_buf = [&]() {
            if (tool_buf.empty()) return;
            if (tool_choice_none) {
                fprintf(stderr, "[warpgrid] warn: dropped a tool_call because tool_choice is none (%zu bytes)\n", tool_buf.size());
                tool_buf.clear();
                dropped_tool_call = true;
                return;
            }
            if (!allow_parallel_tool_calls && !tool_calls.empty()) {
                tool_buf.clear();
                dropped_tool_call = true;
                return;
            }
            try {
                size_t first_nw = tool_buf.find_first_not_of(" \t\r\n");
                if (first_nw != std::string::npos && tool_buf[first_nw] == '<' &&
                    tool_buf.find("<atem:invoke", first_nw) != std::string::npos) {
                    auto calls = Tokenizer::parse_atem_tool_calls(tool_buf, req_tools);
                    if (calls.empty()) throw std::runtime_error("invalid atem tool_call payload");
                    for (auto& c : calls) {
                        if (!allow_parallel_tool_calls && !tool_calls.empty()) break;
                        json::Value tc;
                        tc["id"] = json::Value{json::Value::String, false, 0,
                            "call_" + std::to_string(st->start_unix_ns / 1000000ULL) + "_" +
                            std::to_string(st->req_id) + "_" + std::to_string(tool_calls.size())};
                        tc["type"] = json::Value{json::Value::String, false, 0, "function"};
                        tc["function"]["name"] = json::Value{json::Value::String, false, 0, c.first};
                        tc["function"]["arguments"] = json::Value{json::Value::String, false, 0, c.second};
                        sse.send_tool_call(tc, tool_calls.size());
                        tool_calls.push_back(std::move(tc));
                    }
                    tool_buf.clear();
                    return;
                }
                std::string fname, fargs;
                if (!tok_.parse_tool_call(tool_buf, fname, fargs, req_tools)) {
                    throw std::runtime_error("invalid tool_call payload");
                }
                json::Value tc;
                tc["id"] = json::Value{json::Value::String, false, 0,
                    "call_" + std::to_string(st->start_unix_ns / 1000000ULL) + "_" +
                    std::to_string(st->req_id) + "_" + std::to_string(tool_calls.size())};
                tc["type"] = json::Value{json::Value::String, false, 0, "function"};
                tc["function"]["name"] = json::Value{json::Value::String, false, 0, fname};
                tc["function"]["arguments"] = json::Value{json::Value::String, false, 0, fargs};
                sse.send_tool_call(tc, tool_calls.size());
                tool_calls.push_back(std::move(tc));
            } catch (...) {
                fprintf(stderr, "[warpgrid] warn: dropped unparseable tool_call (%zu bytes)\n", tool_buf.size());
            }
            tool_buf.clear();
        };

        auto flush_muse_atem = [&]() -> bool {
            bool ok = true;
            if (!muse_atem_buf.empty()) {
                std::string rem = std::move(muse_atem_buf);
                muse_atem_buf.clear();
                ok = emit_content_piece(rem);
            }
            if (muse_in_atem) {
                muse_in_atem = false;
                muse_atem_bare_invoke = false;
                finish_tool_buf();
            }
            return ok;
        };

        auto feed_text_tool_tags = [&](const std::string& piece, bool& client_ok) {
            text_tool_open_buf += piece;
            while (!text_tool_open_buf.empty() && !stop_triggered && client_ok) {
                if (mode == ParseMode::ToolJson) {
                    bool closed = false;
                    for (size_t i = 0; i < text_tool_open_buf.size(); ++i) {
                        const char c = text_tool_open_buf[i];
                        if (!text_tool_saw_non_ws && c != ' ' && c != '\t' && c != '\r' && c != '\n') {
                            text_tool_saw_non_ws = true;
                            text_tool_is_json = (c == '{' || c == '[');
                        }
                        if (text_tool_is_json && text_tool_in_str) {
                            tool_buf.push_back(c);
                            if (text_tool_escaped) {
                                text_tool_escaped = false;
                            } else if (c == '\\') {
                                text_tool_escaped = true;
                            } else if (c == '"') {
                                text_tool_in_str = false;
                            }
                            continue;
                        }
                        if (text_tool_is_json && c == '"') {
                            if (!text_tool_close_buf.empty()) {
                                tool_buf += text_tool_close_buf;
                                text_tool_close_buf.clear();
                            }
                            tool_buf.push_back(c);
                            text_tool_in_str = true;
                            text_tool_escaped = false;
                            continue;
                        }
                        text_tool_close_buf.push_back(c);
                        if (text_tool_close_buf == active_close_tag) {
                            text_tool_close_buf.clear();
                            text_tool_open_buf.erase(0, i + 1);
                            finish_tool_buf();
                            reset_text_tool_scan();
                            set_mode(ParseMode::Content);
                            closed = true;
                            break;
                        }
                        size_t keep = 0;
                        const size_t max_k = std::min(text_tool_close_buf.size(), active_close_tag.size() - 1);
                        for (size_t k = max_k; k > 0; --k) {
                            if (text_tool_close_buf.compare(text_tool_close_buf.size() - k, k,
                                                            active_close_tag.data(), k) == 0) {
                                keep = k;
                                break;
                            }
                        }
                        if (text_tool_close_buf.size() > keep) {
                            const size_t flush_n = text_tool_close_buf.size() - keep;
                            tool_buf.append(text_tool_close_buf, 0, flush_n);
                            text_tool_close_buf.erase(0, flush_n);
                        }
                    }
                    if (closed) continue;
                    text_tool_open_buf.clear();
                    break;
                }
                const size_t xml_pos = text_tool_open_buf.find(kOpenToolTag);
                const size_t fence_pos = text_tool_open_buf.find(kOpenFenceTag);
                size_t open_pos = std::string::npos;
                size_t open_len = 0;
                std::string_view close_tag = kCloseToolTag;
                if (xml_pos != std::string::npos && (fence_pos == std::string::npos || xml_pos <= fence_pos)) {
                    open_pos = xml_pos; open_len = kOpenToolTag.size(); close_tag = kCloseToolTag;
                } else if (fence_pos != std::string::npos) {
                    open_pos = fence_pos; open_len = kOpenFenceTag.size(); close_tag = kCloseFenceTag;
                }
                if (open_pos != std::string::npos) {
                    if (open_pos > 0) {
                        client_ok = emit_content_piece(text_tool_open_buf.substr(0, open_pos));
                    }
                    text_tool_open_buf.erase(0, open_pos + open_len);
                    discard_unemitted_logprobs();
                    if (stop_triggered || !client_ok) break;
                    tool_buf.clear();
                    reset_text_tool_scan();
                    active_close_tag = close_tag;
                    set_mode(ParseMode::ToolJson);
                    continue;
                }
                size_t hold = 0;
                for (std::string_view tag : {kOpenToolTag, kOpenFenceTag}) {
                    const size_t max_hold = std::min(text_tool_open_buf.size(), tag.size() - 1);
                    for (size_t k = max_hold; k > hold; --k) {
                        if (text_tool_open_buf.compare(text_tool_open_buf.size() - k, k,
                                                       tag.data(), k) == 0) {
                            hold = k;
                            break;
                        }
                    }
                }
                if (text_tool_open_buf.size() > hold) {
                    size_t emit_n = text_tool_open_buf.size() - hold;
                    client_ok = emit_content_piece(text_tool_open_buf.substr(0, emit_n));
                    text_tool_open_buf.erase(0, emit_n);
                }
                break;
            }
        };

        auto maybe_keepalive = [&]() -> bool {
            return sse.maybe_keepalive();
        };

        bool client_ok = true;
        bool loop_stopped = false;
        LoopDetection intra_loop_det;
        ChannelRepetitionLoopDetector loop_detector;
        double ttft_ms = 0.0;
        bool got_first = false;
        const int poll_ms = (ka_ms > 0) ? std::min(ka_ms, kClientDisconnectPollMs) : kClientDisconnectPollMs;
        while (client_ok) {
            int32_t tid = -1;
            TokenLogprobEntry tok_lp;
            bool has_tok_lp = false;
            bool woke = false;
            {
                std::unique_lock<std::mutex> lk(st->mu);
                woke = st->cv.wait_for(lk, std::chrono::milliseconds(poll_ms),
                                       [&]() { return !st->tokens.empty() || st->finished; });
                if (woke) {
                    if (st->tokens.empty()) break;
                    tid = st->tokens.front();
                    st->tokens.pop_front();
                    if (st->return_logprobs && !st->pending_logprobs.empty()) {
                        tok_lp = std::move(st->pending_logprobs.front());
                        st->pending_logprobs.pop_front();
                        has_tok_lp = true;
                    }
                }
            }
            if (!woke) {
                if (is_socket_write_broken(fd)) {
                    client_ok = false;
                } else {
                    client_ok = maybe_keepalive();
                }
                continue;
            }
            if (!stream && is_socket_write_broken(fd)) {
                client_ok = false;
                break;
            }
            if (!got_first) {
                got_first = true;
                ttft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - st->t_start).count();
            }
            ++completion_tokens;
            if (tok_.is_stop_token(tid)) {
                client_ok = flush_muse_atem() && client_ok;
                client_ok = flush_pending_utf8() && client_ok;
                finish_tool_buf();
                finish_reason = tool_calls.empty() ? "stop" : "tool_calls";
                break;
            }
            if (tok_.chat_template == Tokenizer::ChatTemplate::MuseGlimmer) {
                if ((tok_.muse_start_id >= 0 && tid == tok_.muse_start_id) ||
                    (tok_.muse_eom_id >= 0 && tid == tok_.muse_eom_id)) {
                    client_ok = flush_muse_atem() && client_ok;
                    client_ok = flush_pending_utf8() && client_ok;
                    if (mode == ParseMode::ToolJson) finish_tool_buf();
                    muse_in_header = true;
                    muse_hdr_buf.clear();
                    continue;
                }
                if (tok_.muse_message_id >= 0 && tid == tok_.muse_message_id) {
                    client_ok = flush_muse_atem() && client_ok;
                    client_ok = flush_pending_utf8() && client_ok;
                    if (mode == ParseMode::ToolJson) finish_tool_buf();
                    std::string recip;
                    size_t tp = muse_hdr_buf.find("to=");
                    if (tp != std::string::npos) {
                        tp += 3;
                        size_t te = muse_hdr_buf.find_first_of(" \t\r\n", tp);
                        recip = (te == std::string::npos) ? muse_hdr_buf.substr(tp) : muse_hdr_buf.substr(tp, te - tp);
                    }
                    if (recip == "self") {
                        set_mode(ParseMode::Thinking);
                    } else if (recip.empty() || recip == "user" || recip == "commentary") {
                        set_mode(ParseMode::Content);
                    } else {
                        tool_buf.clear();
                        set_mode(ParseMode::ToolJson);
                    }
                    muse_in_header = false;
                    muse_hdr_buf.clear();
                    continue;
                }
                if (muse_in_header) {
                    muse_hdr_buf += tok_.decode_token(tid, false);
                    continue;
                }
            }
            if (tok_.uses_think_tags()) {
                if (completion_tokens == 1 && tok_.prompt_opens_thinking(st->prompt_ids)) {
                    set_mode(ParseMode::Thinking);
                }
                if (tid == tok_.thinking_id && tok_.thinking_id >= 0) {
                    client_ok = flush_pending_utf8();
                    gemma4_channel_hdr = (tok_.chat_template == Tokenizer::ChatTemplate::Gemma4);
                    gemma4_hdr_buf.clear();
                    set_mode(ParseMode::Thinking);
                    continue;
                } else if (tid == tok_.thinking_end_id && tok_.thinking_end_id >= 0) {
                    client_ok = flush_pending_utf8();
                    gemma4_channel_hdr = false;
                    gemma4_hdr_buf.clear();
                    set_mode(ParseMode::Content);
                    continue;
                } else if (mode != ParseMode::Thinking &&
                           ((tok_.tool_calls_start_id >= 0 && tid == tok_.tool_calls_start_id) ||
                            (tok_.tool_calls_end_id >= 0 && tid == tok_.tool_calls_end_id))) {
                    client_ok = flush_pending_utf8();
                    if (mode == ParseMode::ToolJson && !tool_buf.empty()) {
                        finish_tool_buf();
                    }
                    set_mode(ParseMode::Content);
                    continue;
                } else if (mode != ParseMode::Thinking && tid == tok_.invoke_tool_id && tok_.invoke_tool_id >= 0) {
                    client_ok = flush_pending_utf8();
                    if (tok_.chat_template == Tokenizer::ChatTemplate::Mistral5 &&
                        mode == ParseMode::ToolJson && !tool_buf.empty()) {
                        finish_tool_buf();
                    }
                    bool had_buf = !tool_buf.empty();
                    tool_buf.clear();
                    set_mode(ParseMode::ToolJson);
                    if (had_buf) publish_stream_state();
                    continue;
                } else if (mode == ParseMode::ToolJson && tid == tok_.tool_call_end_id && tok_.tool_call_end_id >= 0) {
                    client_ok = flush_pending_utf8();
                    finish_tool_buf();
                    set_mode(ParseMode::Content);
                    continue;
                } else if (tok_.chat_template == Tokenizer::ChatTemplate::Gemma4 &&
                           mode != ParseMode::Thinking && (!tool_calls.empty() || dropped_tool_call) &&
                           tok_.tool_response_id >= 0 && tid == tok_.tool_response_id) {
                    client_ok = flush_pending_utf8();
                    finish_tool_buf();
                    finish_reason = tool_calls.empty() ? "stop" : "tool_calls";
                    st->cancelled.store(true, std::memory_order_relaxed);
                    break;
                }
            }
            if (tok_.message_model_id >= 0 && tid == tok_.message_model_id) {
                client_ok = flush_pending_utf8();
                finish_tool_buf();
                set_mode(ParseMode::Header);
            } else if (tok_.thinking_id >= 0 && tid == tok_.thinking_id) {
                client_ok = flush_pending_utf8();
                set_mode(ParseMode::Thinking);
            } else if (tok_.content_text_id >= 0 && tid == tok_.content_text_id) {
                client_ok = flush_pending_utf8();
                set_mode(ParseMode::Content);
            } else if (tok_.invoke_tool_id >= 0 && tid == tok_.invoke_tool_id) {
                client_ok = flush_pending_utf8();
                bool had_buf = !tool_buf.empty();
                tool_buf.clear();
                set_mode(ParseMode::ToolJson);
                if (had_buf) publish_stream_state();
            } else if (tok_.end_message_id >= 0 && tid == tok_.end_message_id) {
                client_ok = flush_pending_utf8();
                if (mode == ParseMode::ToolJson) finish_tool_buf();
                set_mode(ParseMode::None);
            } else {
                std::string piece = tok_.decode_token(tid, true);
                std::string tail_piece = piece.empty() ? tok_.decode_token(tid, false) : piece;
                if (!tail_piece.empty()) {
                    recent_tail += tail_piece;
                    if (recent_tail.size() > 512) {
                        size_t cut = recent_tail.size() - 256;
                        while (cut < recent_tail.size() && (static_cast<unsigned char>(recent_tail[cut]) & 0xC0) == 0x80) {
                            ++cut;
                        }
                        recent_tail.erase(0, cut);
                    }
                }
                if (mode == ParseMode::Thinking) {
                    if (gemma4_channel_hdr) {
                        gemma4_hdr_buf += piece;
                        size_t nl = gemma4_hdr_buf.find('\n');
                        if (nl != std::string::npos) {
                            gemma4_channel_hdr = false;
                            std::string rest = gemma4_hdr_buf.substr(nl + 1);
                            gemma4_hdr_buf.clear();
                            if (!rest.empty()) {
                                client_ok = sse.push_utf8("reasoning", pending_reasoning_utf8, rest, full_reasoning);
                            }
                        } else if (gemma4_hdr_buf.size() >= 16) {
                            gemma4_channel_hdr = false;
                            std::string flush_s = std::move(gemma4_hdr_buf);
                            gemma4_hdr_buf.clear();
                            client_ok = sse.push_utf8("reasoning", pending_reasoning_utf8, flush_s, full_reasoning);
                        }
                    } else {
                        client_ok = sse.push_utf8("reasoning", pending_reasoning_utf8, piece, full_reasoning);
                    }
                } else if (mode == ParseMode::Content || mode == ParseMode::None) {
                    if (tok_.chat_template == Tokenizer::ChatTemplate::MuseGlimmer) {
                        static constexpr std::string_view kAtemOpen = "<atem:function_calls>";
                        static constexpr std::string_view kAtemClose = "</atem:function_calls>";
                        static constexpr std::string_view kAtemInvokeOpen = "<atem:invoke";
                        static constexpr std::string_view kAtemInvokeClose = "</atem:invoke>";
                        static constexpr std::string_view kAtemDamaged1 = "<atem:function_calls";
                        static constexpr std::string_view kAtemDamaged2 = "<atem:function_call>";
                        if (muse_in_atem) {
                            tool_buf += piece;
                        } else {
                            record_content_logprob(piece, has_tok_lp, tok_lp);
                            muse_atem_buf += piece;
                        }
                        while (true) {
                            if (!muse_in_atem) {
                                const size_t op_fc = muse_atem_buf.find(kAtemOpen);
                                const size_t op_inv = muse_atem_buf.find(kAtemInvokeOpen);
                                if (op_fc != std::string::npos && (op_inv == std::string::npos || op_fc <= op_inv)) {
                                    if (op_fc > 0) {
                                        client_ok = emit_content_piece(muse_atem_buf.substr(0, op_fc));
                                        if (stop_triggered || !client_ok) break;
                                    }
                                    tool_buf = muse_atem_buf.substr(op_fc);
                                    muse_atem_buf.clear();
                                    discard_unemitted_logprobs();
                                    muse_in_atem = true;
                                    muse_atem_bare_invoke = false;
                                } else if (op_inv != std::string::npos) {
                                    size_t emit_end = op_inv;
                                    bool had_damaged_open = false;
                                    if (op_inv > 0) {
                                        size_t prev_end = muse_atem_buf.find_last_not_of(" \t\r\n", op_inv - 1);
                                        if (prev_end != std::string::npos) {
                                            const size_t prefix_len = prev_end + 1;
                                            for (std::string_view dmg : {kAtemDamaged1, kAtemDamaged2}) {
                                                if (prefix_len >= dmg.size() &&
                                                    muse_atem_buf.compare(prefix_len - dmg.size(), dmg.size(), dmg.data(), dmg.size()) == 0) {
                                                    emit_end = prefix_len - dmg.size();
                                                    had_damaged_open = true;
                                                    break;
                                                }
                                            }
                                        }
                                    }
                                    if (emit_end > 0) {
                                        client_ok = emit_content_piece(muse_atem_buf.substr(0, emit_end));
                                        if (stop_triggered || !client_ok) break;
                                    }
                                    tool_buf = muse_atem_buf.substr(op_inv);
                                    muse_atem_buf.clear();
                                    discard_unemitted_logprobs();
                                    muse_in_atem = true;
                                    muse_atem_bare_invoke = !had_damaged_open;
                                } else {
                                    size_t hold = 0;
                                    size_t inv_prefix_hold = 0;
                                    for (std::string_view tag : {kAtemOpen, kAtemInvokeOpen, kAtemDamaged2}) {
                                        const size_t max_k = std::min(muse_atem_buf.size(), tag.size() - 1);
                                        for (size_t k = max_k; k > 0; --k) {
                                            if (muse_atem_buf.compare(muse_atem_buf.size() - k, k, tag.data(), k) == 0) {
                                                if (k > hold) hold = k;
                                                if (tag == kAtemInvokeOpen && k > inv_prefix_hold) inv_prefix_hold = k;
                                                break;
                                            }
                                        }
                                    }
                                    const size_t before_inv_len = muse_atem_buf.size() - inv_prefix_hold;
                                    if (before_inv_len > 0) {
                                        size_t last_nw = muse_atem_buf.find_last_not_of(" \t\r\n", before_inv_len - 1);
                                        if (last_nw != std::string::npos) {
                                            const size_t prefix_len = last_nw + 1;
                                            for (std::string_view dmg : {kAtemDamaged1, kAtemDamaged2}) {
                                                if (prefix_len >= dmg.size() &&
                                                    muse_atem_buf.compare(prefix_len - dmg.size(), dmg.size(), dmg.data(), dmg.size()) == 0) {
                                                    hold = std::max(hold, muse_atem_buf.size() - (prefix_len - dmg.size()));
                                                }
                                            }
                                        }
                                    }
                                    if (muse_atem_buf.size() > hold) {
                                        size_t emit_n = muse_atem_buf.size() - hold;
                                        client_ok = emit_content_piece(muse_atem_buf.substr(0, emit_n));
                                        muse_atem_buf.erase(0, emit_n);
                                    }
                                    break;
                                }
                            }
                            if (muse_in_atem) {
                                size_t close_end = std::string::npos;
                                if (muse_atem_bare_invoke) {
                                    size_t gt = tool_buf.find('>');
                                    if (gt != std::string::npos && gt > 0 && tool_buf[gt - 1] == '/') {
                                        close_end = gt + 1;
                                    } else {
                                        size_t cp = tool_buf.find(kAtemInvokeClose);
                                        if (cp != std::string::npos) close_end = cp + kAtemInvokeClose.size();
                                    }
                                } else {
                                    size_t cp = tool_buf.find(kAtemClose);
                                    if (cp != std::string::npos) close_end = cp + kAtemClose.size();
                                }
                                if (close_end != std::string::npos) {
                                    std::string after = tool_buf.substr(close_end);
                                    tool_buf.erase(close_end);
                                    finish_tool_buf();
                                    muse_in_atem = false;
                                    muse_atem_bare_invoke = false;
                                    if (!after.empty()) {
                                        muse_atem_buf += after;
                                        continue;
                                    }
                                }
                                break;
                            }
                        }
                        if (stop_triggered) break;
                    } else if (text_tool_tags) {
                        record_content_logprob(piece, has_tok_lp, tok_lp);
                        feed_text_tool_tags(piece, client_ok);
                        if (stop_triggered) break;
                    } else {
                        record_content_logprob(piece, has_tok_lp, tok_lp);
                        client_ok = emit_content_piece(piece);
                        if (stop_triggered) break;
                    }
                } else if (mode == ParseMode::ToolJson) {
                    if (text_tool_tags) {
                        feed_text_tool_tags(piece, client_ok);
                        if (stop_triggered) break;
                    } else {
                        tool_buf += (tok_.chat_template == Tokenizer::ChatTemplate::Gemma4 ||
                                     tok_.chat_template == Tokenizer::ChatTemplate::Mistral5 ||
                                     tok_.chat_template == Tokenizer::ChatTemplate::Hy4Flash)
                                        ? tok_.decode_token(tid, false)
                                        : piece;
                    }
                }
                if (completion_tokens == 1 || (completion_tokens & 15) == 0) {
                    publish_stream_state();
                }
                if (verbose_ && (completion_tokens & 255) == 0) {
                    int sid = st->assigned_slot.load(std::memory_order_acquire);
                    fprintf(stderr, "[warpgrid-v] req#%llu slot=%d gen=%d mode=%s tool_buf=%zuB tail=\"%s\"\n",
                            (unsigned long long)st->req_id, sid, completion_tokens,
                            parse_mode_name(mode), tool_buf.size(),
                            format_log_snippet(recent_tail, 160).c_str());
                }
            }
            if (loop_stop_) {
                LoopDetection ld = loop_detector.push(tid, mode == ParseMode::Thinking);
                if (ld.triggered) {
                    int sid = st->assigned_slot.load(std::memory_order_acquire);
                    fprintf(stderr, "[warpgrid] warn: loop_stop req#%llu slot=%d gen=%d mode=%s kind=%s period=%d repeats=%d tail=\"%s\"\n",
                            (unsigned long long)st->req_id, sid, completion_tokens,
                            parse_mode_name(mode), ld.ngram ? "ngram" : "periodic", ld.period, ld.repeats,
                            format_log_snippet(recent_tail, 160).c_str());
                    intra_loop_det = ld;
                    loop_stopped = true;
                    break;
                }
            }
            if (client_ok) {
                client_ok = maybe_keepalive();
            }
        }
        RequestErrorInfo worker_err = st->read_error();
        auto record_telemetry = [&](bool cancelled, const std::string& fin_reason) {
            RequestTelemetryInput tin;
            tin.req_id = st->req_id;
            tin.slot_id = st->slot_id;
            tin.prompt_tokens = prompt_len;
            tin.cached_tokens = st->cached_tokens;
            tin.completion_tokens = completion_tokens;
            tin.ttft_ms = ttft_ms;
            tin.temperature = st->temperature;
            tin.t_start = st->t_start;
            tin.start_unix_ns = st->start_unix_ns;
            tin.spec_steps = st->spec_steps.load(std::memory_order_relaxed);
            tin.spec_drafted = st->spec_drafted.load(std::memory_order_relaxed);
            tin.spec_accepted = st->spec_accepted.load(std::memory_order_relaxed);
            tin.used_dflash2 = st->used_dflash2.load(std::memory_order_relaxed);
            tin.cancelled = cancelled;
            tin.finish_reason = fin_reason;
            tin.error = worker_err.message;
            record_request_telemetry(tin);
            const double total_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - st->t_start).count();
            const int uncached_prompt = std::max(0, tin.prompt_tokens - tin.cached_tokens);
            if (uncached_prompt > 0 && ttft_ms > 1e-6) {
                last_prefill_tps_.store((double)uncached_prompt * 1000.0 / ttft_ms, std::memory_order_release);
            }
            const double decode_ms = std::max(0.0, total_ms - ttft_ms);
            const int decode_steps = std::max(0, completion_tokens - 1);
            if (decode_steps > 0 && decode_ms > 1e-6) {
                last_decode_tps_.store((double)decode_steps * 1000.0 / decode_ms, std::memory_order_release);
            }
        };

        if (!client_ok || st->client_disconnected.load(std::memory_order_relaxed)) {
            st->cancelled.store(true, std::memory_order_relaxed);
            sched_cv_.notify_one();
            st->wait_until_finished(stop_worker_);
            record_telemetry(true, "cancelled");
            return;
        }
        if (!worker_err.message.empty()) {
            record_telemetry(false, "error");
            send_client_error(fd, stream, worker_err, api_fmt);
            return;
        }
        if (loop_stopped) {
            st->cancelled.store(true, std::memory_order_relaxed);
            sched_cv_.notify_one();
            {
                std::unique_lock<std::mutex> lk(st->mu);
                st->cv.wait(lk, [&]() { return st->finished || stop_worker_.load(std::memory_order_relaxed); });
            }
            flush_muse_atem();
            flush_pending_utf8();
            tool_buf.clear();
            if (full_content.empty() && tool_calls.empty()) {
                const std::string note = "[warpgrid] stopped a repetition loop; please retry with a simpler step.";
                full_content = note;
                sse.send_delta("content", note);
            }
            finish_reason = "stop";
        } else if (stop_triggered) {
            st->cancelled.store(true, std::memory_order_relaxed);
            sched_cv_.notify_one();
            {
                std::unique_lock<std::mutex> lk(st->mu);
                st->cv.wait(lk, [&]() { return st->finished || stop_worker_.load(std::memory_order_relaxed); });
            }
            finish_reason = "stop";
        } else {
            flush_muse_atem();
            flush_pending_utf8();
            finish_tool_buf();
            if (finish_reason == "length" && !tool_calls.empty()) {
                // Keep "length" if truncated by max_tokens, otherwise finish_reason was already set.
            }
        }
        record_telemetry(false, loop_stopped ? "loop_stop" : finish_reason);

        bool has_loop_meta = loop_stopped || loop_nudge_applied;
        json::Value loop_meta;
        std::string loop_hdr;
        if (loop_stopped) {
            std::string tier = intra_loop_det.ngram ? "intra_gen_ngram" : "intra_gen";
            std::string det = (intra_loop_det.ngram ? "16-tok ngram x" : "period=" + std::to_string(intra_loop_det.period) + " x")
                + std::to_string(intra_loop_det.repeats);
            if (!stream && loop_action_ == LoopAction::ContextError) {
                metrics_.on_request_error();
                std::string err_hdr = "X-WarpGrid-Loop-Detected: "
                    + SessionLoopAnalyzer::format_header_value(tier, intra_loop_det.repeats, "context-error") + "\r\n";
                if (is_anthropic) {
                    send_json(fd, 400,
                              format_anthropic_error_json("invalid_request_error", "Repetition loop detected (" + det + ")"),
                              err_hdr);
                } else {
                    send_json(fd, 400, SessionLoopAnalyzer::format_context_error_json(tier, intra_loop_det.repeats, det), err_hdr);
                }
                return;
            }
            // Streaming responses already committed HTTP 200 headers; report the action actually performed.
            std::string act = (stream && loop_action_ == LoopAction::ContextError)
                ? "stop"
                : std::string(loop_action_name(loop_action_));
            loop_meta = SessionLoopAnalyzer::make_loop_json(tier, intra_loop_det.repeats, act, det);
            loop_hdr = "X-WarpGrid-Loop-Detected: "
                + SessionLoopAnalyzer::format_header_value(tier, intra_loop_det.repeats, act) + "\r\n";
        } else if (loop_nudge_applied) {
            loop_meta = SessionLoopAnalyzer::make_loop_json(
                session_loop_res.tier, session_loop_res.repeats, "nudge", session_loop_res.detail);
            loop_hdr = "X-WarpGrid-Loop-Detected: "
                + SessionLoopAnalyzer::format_header_value(session_loop_res.tier, session_loop_res.repeats, "nudge") + "\r\n";
        }

        const bool truncated_in_reasoning =
            (!loop_stopped && finish_reason == "length" && full_content.empty() &&
             tool_calls.empty() && !full_reasoning.empty());
        json::Value trunc_warn;
        if (truncated_in_reasoning) {
            fprintf(stderr,
                    "[warpgrid] warn: truncated_in_reasoning req#%llu prompt=%d completion=%d max_seq_len=%d "
                    "(content empty; raise --max-seq-len or set --reserve-answer-tokens)\n",
                    (unsigned long long)st->req_id, prompt_len, completion_tokens, model_.max_seq_len);
            trunc_warn["code"] = json::Value{json::Value::String, false, 0, "truncated_in_reasoning"};
            trunc_warn["prompt_tokens"] = json::Value{json::Value::Number, false, (double)prompt_len};
            trunc_warn["completion_tokens"] = json::Value{json::Value::Number, false, (double)completion_tokens};
            trunc_warn["max_seq_len"] = json::Value{json::Value::Number, false, (double)model_.max_seq_len};
            trunc_warn["message"] = json::Value{
                json::Value::String, false, 0,
                "Token/context limit reached during reasoning before final content was emitted; "
                "increase --max-seq-len or set --reserve-answer-tokens."};
            loop_hdr += "X-WarpGrid-Truncated-In-Reasoning: true\r\n";
        }
        if (st->pap_ace.probes_run > 0) {
            loop_hdr += "X-WarpGrid-PapAce: " + st->pap_ace.format_header_value() + "\r\n";
        }

        if (is_anthropic) {
            const std::string ant_stop_reason =
                map_openai_finish_to_anthropic_stop_reason(finish_reason, stop_triggered);
            const std::string* stop_seq_ptr =
                (stop_triggered && !stop_matcher.matched_stop().empty())
                    ? &stop_matcher.matched_stop()
                    : nullptr;
            if (stream) {
                ant_sse->finish(ant_stop_reason, stop_seq_ptr, completion_tokens);
            } else {
                json::Value resp = build_anthropic_message_response(
                    ant_msg_id, served_name_, full_content, full_reasoning, tool_calls,
                    ant_stop_reason, stop_seq_ptr, prompt_len, completion_tokens, st->cached_tokens);
                send_json(fd, 200, json::dump(resp), loop_hdr);
            }
            return;
        }

        if (stream) {
            std::string extra_fields;
            if (has_loop_meta) extra_fields += ",\"warpgrid_loop\":" + json::dump(loop_meta);
            if (truncated_in_reasoning) extra_fields += ",\"warpgrid_warning\":" + json::dump(trunc_warn);
            send_sse_done(fd, served_name_, finish_reason, prompt_len, completion_tokens, st->cached_tokens,
                          extra_fields, include_usage_chunk);
        } else {
            json::Value resp = build_chat_completion_response(
                served_name_, full_content, full_reasoning, std::move(tool_calls),
                finish_reason, prompt_len, completion_tokens, st->cached_tokens);
            if (st->return_logprobs && !raw_content_logprobs.empty() &&
                resp.contains("choices") && resp["choices"].is_array() && !resp["choices"].arr.empty()) {
                std::vector<TokenLogprobEntry> filtered_logprobs;
                filtered_logprobs.reserve(raw_content_logprobs.size());
                for (const auto& item : raw_content_logprobs) {
                    const bool is_empty_tok = (item.start_off == item.end_off);
                    if (!stop_triggered || (item.end_off <= stop_accepted_bytes && (!is_empty_tok || item.start_off < stop_accepted_bytes))) {
                        filtered_logprobs.push_back(item.entry);
                    }
                }
                if (!filtered_logprobs.empty()) {
                    resp["choices"].arr[0]["logprobs"] = build_openai_logprobs_json(
                        filtered_logprobs, [&](int32_t id) { return tok_.decode_token(id); });
                }
            }
            if (has_loop_meta) {
                resp["warpgrid_loop"] = std::move(loop_meta);
            }
            if (truncated_in_reasoning) {
                resp["warpgrid_warning"] = std::move(trunc_warn);
            }
            send_json(fd, 200, json::dump(resp), loop_hdr);
        }
    }

    void handle_completion(socket_t fd, const json::Value& req) override {
        if (!req.is_object() || !req.contains("prompt") || !req["prompt"].is_string()) {
            metrics_.on_request_error();
            send_json(fd, 400, format_openai_error_json("'prompt' must be a string", "invalid_request_error", "prompt"));
            return;
        }
        std::vector<std::string> stop_seqs;
        std::string stop_err;
        if (!parse_stop_sequences(req, stop_seqs, stop_err)) {
            metrics_.on_request_error();
            send_json(fd, 400, format_openai_error_json(stop_err, "invalid_request_error", "stop"));
            return;
        }
        bool stream = req.contains("stream") && req["stream"].as_bool(false);
        std::string req_err, req_param;
        int default_loops = 0;
        int max_loops = 0;
        if constexpr (requires(const ModelT& m) { m.default_num_loops(); m.max_num_loops(); }) {
            default_loops = model_.default_num_loops();
            max_loops = model_.max_num_loops();
        }
        int requested_loops = 0;
        if (!parse_requested_num_loops(req, default_loops, max_loops,
                                       requested_loops, req_err, req_param)) {
            metrics_.on_request_error();
            send_json(fd, 400, std::string("{\"error\":{\"message\":") + json::escape_str(req_err) +
                               ",\"type\":\"invalid_request_error\",\"param\":" + json::escape_str(req_param) + "}}");
            return;
        }
        auto st = std::make_shared<RequestState>();
        st->client_fd.store(fd, std::memory_order_relaxed);
        struct ClientFdGuard {
            std::shared_ptr<RequestState> req;
            ~ClientFdGuard() {
                if (req) req->client_fd.store(kInvalidSocket, std::memory_order_relaxed);
            }
        } client_fd_guard{st};
        st->max_tokens = resolve_requested_max_tokens(req, model_.max_seq_len);
        st->num_loops = requested_loops;
        auto sp = parse_sampling_params(
            req, default_temp_, default_top_p_, default_thinking_budget_, default_top_k_,
            default_min_p_, default_dry_multiplier_, default_dry_base_,
            default_dry_allowed_length_, default_dry_penalty_last_n_);
        st->temperature = sp.temperature;
        st->top_p = sp.top_p;
        st->top_k = sp.top_k;
        st->min_p = sp.min_p;
        st->seed = sp.seed;
        st->rng.seed(st->seed);
        st->dry_tracker.multiplier = sp.dry_multiplier;
        st->dry_tracker.base = sp.dry_base;
        st->dry_tracker.allowed_length = sp.dry_allowed_length;
        st->dry_tracker.penalty_last_n = sp.dry_penalty_last_n;
        if (!dry_breaker_table_.empty()) {
            st->dry_tracker.breakers = dry_breaker_table_.data();
            st->dry_tracker.breaker_size = dry_breaker_table_.size();
        }
        st->t_start = std::chrono::steady_clock::now();
        st->start_unix_ns = now_unix_ns();
        st->prompt_ids = tok_.encode(req["prompt"].as_str(), true);
        if (st->prompt_ids.empty()) st->prompt_ids.push_back(std::max(0, tok_.bos_id));
        const int64_t loop_tag = (st->num_loops > 0) ? (static_cast<int64_t>(st->num_loops) << 32) : 0;
        st->cache_keys.reserve(st->prompt_ids.size());
        for (int32_t t : st->prompt_ids) st->cache_keys.push_back(static_cast<int64_t>(t) ^ loop_tag);
        int prompt_len = static_cast<int>(st->prompt_ids.size());
        int clamped = clamp_max_tokens(prompt_len, st->max_tokens, model_.max_seq_len);
        if (clamped <= 0) {
            metrics_.on_request_error();
            send_json(fd, 400, format_context_length_exceeded_error_json(prompt_len, model_.max_seq_len));
            return;
        }
        st->req_id = next_req_id_.fetch_add(1, std::memory_order_relaxed);
        st->max_tokens = clamped;
        if (stream && !send_sse_headers(fd)) return;
        if (!enqueue_request_or_reject(sched_mu_, sched_cv_, pending_, stop_worker_, fd, stream, st)) return;

        std::string full_text;
        std::string pending_utf8;
        int completion_tokens = 0;
        double ttft_ms = 0.0;
        bool got_first_tok = false;
        std::string finish_reason = "length";
        bool client_ok = true;
        bool stop_triggered = false;
        StopSequenceMatcher stop_matcher(std::move(stop_seqs));
        const int ka_ms = keepalive_interval_ms_.load(std::memory_order_relaxed);
        auto last_write = std::chrono::steady_clock::now();

        auto send_text_chunk = [&](const std::string& text) -> bool {
            if (!stream || text.empty()) return true;
            last_write = std::chrono::steady_clock::now();
            std::string chunk = "data: {\"id\":\"cmpl-warpgrid\",\"object\":\"text_completion\",\"model\":" +
                                json::escape_str(served_name_) + ",\"choices\":[{\"index\":0,\"text\":" +
                                json::escape_str(sanitize_utf8_for_json(text)) + ",\"finish_reason\":null}]}\n\n";
            return send_all(fd, chunk);
        };
        auto push_utf8_text = [&](const std::string& piece) -> bool {
            if (piece.empty()) return true;
            pending_utf8 += piece;
            std::string ready = extract_complete_utf8_prefix(pending_utf8);
            if (ready.empty()) return true;
            full_text += ready;
            return send_text_chunk(ready);
        };
        auto flush_utf8_text = [&]() -> bool {
            if (pending_utf8.empty()) return true;
            full_text += pending_utf8;
            bool ok = send_text_chunk(pending_utf8);
            pending_utf8.clear();
            return ok;
        };

        const int cmpl_poll_ms = (ka_ms > 0) ? std::min(ka_ms, kClientDisconnectPollMs) : kClientDisconnectPollMs;
        while (client_ok && !stop_triggered) {
            std::deque<int32_t> batch;
            bool is_done = false;
            {
                std::unique_lock<std::mutex> lk(st->mu);
                st->cv.wait_for(lk, std::chrono::milliseconds(cmpl_poll_ms), [&]() {
                    return !st->tokens.empty() || st->finished;
                });
                batch.swap(st->tokens);
                is_done = st->finished;
            }
            if (batch.empty() && !is_done && is_socket_write_broken(fd)) {
                client_ok = false;
                break;
            }
            for (int32_t tid : batch) {
                if (!stream && is_socket_write_broken(fd)) {
                    client_ok = false;
                    break;
                }
                if (!got_first_tok) {
                    got_first_tok = true;
                    ttft_ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - st->t_start).count();
                }
                if (tok_.is_stop_token(tid)) {
                    finish_reason = "stop";
                    break;
                }
                ++completion_tokens;
                std::string piece = tok_.decode_token(tid, false);
                auto sr = stop_matcher.push(piece);
                if (!sr.emit.empty()) {
                    if (!push_utf8_text(sr.emit)) {
                        client_ok = false;
                        break;
                    }
                }
                if (sr.matched) {
                    stop_triggered = true;
                    finish_reason = "stop";
                    if (!flush_utf8_text()) client_ok = false;
                    break;
                }
            }
            if (is_done) break;
            if (client_ok && stream && ka_ms > 0) {
                auto now = std::chrono::steady_clock::now();
                if (std::chrono::duration_cast<std::chrono::milliseconds>(now - last_write).count() >= ka_ms) {
                    if (is_socket_write_broken(fd) || !send_all(fd, kSseKeepaliveFrame)) {
                        client_ok = false;
                    } else {
                        last_write = now;
                    }
                }
            }
        }

        RequestErrorInfo worker_err = st->read_error();
        auto record_telemetry = [&](bool cancelled, const std::string& fin_reason) {
            RequestTelemetryInput tin;
            tin.req_id = st->req_id;
            tin.slot_id = st->slot_id;
            tin.prompt_tokens = prompt_len;
            tin.cached_tokens = st->cached_tokens;
            tin.completion_tokens = completion_tokens;
            tin.ttft_ms = ttft_ms;
            tin.temperature = st->temperature;
            tin.t_start = st->t_start;
            tin.start_unix_ns = st->start_unix_ns;
            tin.spec_steps = st->spec_steps.load(std::memory_order_relaxed);
            tin.spec_drafted = st->spec_drafted.load(std::memory_order_relaxed);
            tin.spec_accepted = st->spec_accepted.load(std::memory_order_relaxed);
            tin.used_dflash2 = st->used_dflash2.load(std::memory_order_relaxed);
            tin.cancelled = cancelled;
            tin.finish_reason = fin_reason;
            tin.error = worker_err.message;
            record_request_telemetry(tin);
            const double total_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - st->t_start).count();
            const int uncached_prompt = std::max(0, tin.prompt_tokens - tin.cached_tokens);
            if (uncached_prompt > 0 && ttft_ms > 1e-6) {
                last_prefill_tps_.store(static_cast<double>(uncached_prompt) * 1000.0 / ttft_ms, std::memory_order_release);
            }
            const double decode_ms = std::max(0.0, total_ms - ttft_ms);
            const int decode_steps = std::max(0, completion_tokens - 1);
            if (decode_steps > 0 && decode_ms > 1e-6) {
                last_decode_tps_.store(static_cast<double>(decode_steps) * 1000.0 / decode_ms, std::memory_order_release);
            }
        };

        if (!client_ok || st->client_disconnected.load(std::memory_order_relaxed)) {
            st->cancelled.store(true, std::memory_order_relaxed);
            sched_cv_.notify_one();
            st->wait_until_finished(stop_worker_);
            record_telemetry(true, "cancelled");
            return;
        }
        if (!worker_err.message.empty()) {
            record_telemetry(false, "error");
            send_client_error(fd, stream, worker_err);
            return;
        }
        if (stop_triggered) {
            st->cancelled.store(true, std::memory_order_relaxed);
            sched_cv_.notify_one();
            st->wait_until_finished(stop_worker_);
        } else {
            if (stop_matcher.active()) {
                std::string tail = stop_matcher.flush();
                if (!tail.empty() && !push_utf8_text(tail)) {
                    record_telemetry(true, "cancelled");
                    return;
                }
            }
            if (!flush_utf8_text()) {
                record_telemetry(true, "cancelled");
                return;
            }
        }
        record_telemetry(false, finish_reason);
        if (stream) {
            std::string tail = "data: {\"id\":\"cmpl-warpgrid\",\"object\":\"text_completion\",\"model\":" +
                               json::escape_str(served_name_) + ",\"choices\":[{\"index\":0,\"text\":\"\",\"finish_reason\":" +
                               json::escape_str(finish_reason) + "}]}\n\ndata: [DONE]\n\n";
            send_all(fd, tail);
        } else {
            std::string out = "{\"id\":\"cmpl-warpgrid\",\"object\":\"text_completion\",\"model\":" +
                              json::escape_str(served_name_) + ",\"choices\":[{\"index\":0,\"text\":" +
                              json::escape_str(sanitize_utf8_for_json(full_text)) + ",\"finish_reason\":" +
                              json::escape_str(finish_reason) + "}],\"usage\":{\"prompt_tokens\":" +
                              std::to_string(prompt_len) + ",\"completion_tokens\":" +
                              std::to_string(completion_tokens) + ",\"total_tokens\":" +
                              std::to_string(prompt_len + completion_tokens) + "}}";
            send_json(fd, 200, out);
        }
    }

    void on_before_start() override {
        metrics_.set_vision_enabled(model_.has_vision());
        RuntimeProfile rp = collect_runtime_profile(model_);
        if (ssd_slot_cache_ != nullptr && ssd_slot_cache_->enabled()) {
            rp.ssd_cache_enabled = true;
            rp.ssd_cache_dirs = ssd_slot_cache_->num_dirs();
            rp.prefix_snapshots = (int)ssd_slot_cache_->entry_count();
        }
        metrics_.set_runtime_profile(rp);
        if constexpr (requires { model_.sync_tp_telemetry(true); }) {
            model_.sync_tp_telemetry(true);
        }
        metrics_.update_cold_moe_metrics(collect_cold_moe_metrics(model_));
        if constexpr (requires(CacheStorageMetrics& cs) { model_.fill_cache_storage_metrics(cs); }) {
            CacheStorageMetrics cache_storage;
            model_.fill_cache_storage_metrics(cache_storage);
            if (cache_storage.available) metrics_.update_cache_storage_metrics(cache_storage);
        }
        stress_guard_.start();
        worker_ = std::thread(&OpenAIServer::worker_loop, this);
    }

    void on_request_stop() override {
        {
            std::lock_guard<std::mutex> lk(sched_mu_);
            stop_worker_.store(true, std::memory_order_release);
        }
        sched_cv_.notify_all();
    }

    void on_after_stop() override {
        stress_guard_.stop();
        if (worker_.joinable()) worker_.join();
        if (ssd_slot_cache_ != nullptr) ssd_slot_cache_->flush();
    }

    void log_listening() const override {
        fprintf(stderr, "[warpgrid] Listening on %s:%d (version: %s, model: %s, max_slots=%d, continuous batching ON, auth=%s, dashboard=%s, default_temp=%.2f, default_top_p=%.2f, default_top_k=%d, default_min_p=%.2f, dry=%.2f/%.2f/%d/%d, verbose=%s, loop_stop=%s(%s,nudge=%s,thresh=%d), thinking_budget=%d, reserve_answer=%d)\n",
                bind_host_.c_str(), port_, warpgrid_version(), served_name_.c_str(), model_.max_slots, api_key_.empty() ? "OFF" : "ON",
                dashboard_enabled_ ? "ON (/dashboard)" : "OFF",
                default_temp_, default_top_p_, default_top_k_, default_min_p_,
                default_dry_multiplier_, default_dry_base_, default_dry_allowed_length_, default_dry_penalty_last_n_,
                verbose_ ? "ON" : "OFF", loop_stop_ ? "ON" : "OFF",
                loop_action_name(loop_action_), loop_nudge_ ? "ON" : "OFF", loop_tool_threshold_,
                default_thinking_budget_, default_reserve_answer_tokens_);
    }

public:
    void set_gumbo_tree(bool v) { gumbo_tree_ = v; }
    void set_ssd_slot_cache(DeepSeekSsdSlotCache* cache) { ssd_slot_cache_ = cache; }
    OpenAIServer(ModelT& m, Tokenizer& t, std::string name, int port,
                 std::string otlp_endpoint = "", std::string api_key = "",
                 float default_temp = kDefaultTemperature, float default_top_p = kDefaultTopP,
                 bool verbose = false, bool loop_stop = true, int default_thinking_budget = 0,
                 float default_min_p = kDefaultMinP,
                 float default_dry_multiplier = kDefaultDryMultiplier,
                 float default_dry_base = kDefaultDryBase,
                 int default_dry_allowed_length = kDefaultDryAllowedLength,
                 int default_dry_penalty_last_n = kDefaultDryPenaltyLastN,
                 bool dashboard_enabled = false,
                 std::string dashboard_cors_origin = "",
                 LoopAction loop_action = LoopAction::Stop,
                 bool loop_nudge = false,
                 int loop_tool_threshold = 3,
                 int default_top_k = kDefaultTopK,
                 int default_reserve_answer_tokens = 0)
        : HttpServerBase(
              std::move(name), port, std::move(otlp_endpoint), std::move(api_key),
              dashboard_enabled, std::move(dashboard_cors_origin),
              [&]() -> std::string {
                  if constexpr (requires(const ModelT& x) { x.backend_name(); }) {
                      return m.backend_name();
                  } else {
#ifdef WARPGRID_METAL
                      return "metal";
#elif defined(WARPGRID_ROCM)
                      return "rocm";
#elif defined(WARPGRID_NO_CUDA)
                      return "cpu";
#else
                      return "cuda";
#endif
                  }
              }(),
              m.max_slots, m.max_seq_len, !m.dflash2_dir.empty()),
          model_(m),
          tok_(t),
          default_temp_(default_temp),
          default_top_p_(default_top_p),
          default_top_k_(std::max(0, default_top_k)),
          default_min_p_(clamp_finite_float(default_min_p, 0.0f, 1.0f, kDefaultMinP)),
          default_dry_multiplier_(clamp_finite_float(default_dry_multiplier, 0.0f, 100.0f, kDefaultDryMultiplier)),
          default_dry_base_(clamp_finite_float(default_dry_base, 1.0f, 10.0f, kDefaultDryBase)),
          default_dry_allowed_length_(std::min(64, std::max(1, default_dry_allowed_length))),
          default_dry_penalty_last_n_(std::min(8192, std::max(0, default_dry_penalty_last_n))),
          default_thinking_budget_(std::max(0, default_thinking_budget)),
          default_reserve_answer_tokens_(std::max(0, default_reserve_answer_tokens)),
          verbose_(verbose),
          loop_stop_(loop_stop),
          loop_action_(loop_action),
          loop_nudge_(loop_nudge),
          loop_tool_threshold_(std::max(2, loop_tool_threshold)),
          adaptive_spec_enabled_(std::getenv("WARPGRID_ADAPTIVE_SPEC") != nullptr &&
                                 std::atoi(std::getenv("WARPGRID_ADAPTIVE_SPEC")) != 0),
          dry_breaker_table_(t.build_dry_breaker_table()) {}

    ~OpenAIServer() override {
        stress_guard_.stop();
        shutdown_worker_and_clients(stop_worker_, sched_cv_, worker_);
        if (ssd_slot_cache_ != nullptr) ssd_slot_cache_->flush();
    }

    void set_stress_guard(const StressGuardConfig& cfg) {
        stress_guard_.configure(cfg);
        stress_guard_.set_mem_pressure_callback([this]() {
            {
                std::lock_guard<std::mutex> lk(sched_mu_);
                mem_evict_requested_.store(true, std::memory_order_release);
            }
            sched_cv_.notify_all();
        });
        metrics_.set_stress_guard_sampler([this](StressGuardSnapshot& out) {
            out = stress_guard_.snapshot();
            return true;
        });
    }

    void set_prefill_scout(const PrefillScoutConfig& cfg) {
        prefill_scout_.configure(cfg);
    }

    void set_pap_ace(const PapAceConfig& cfg) {
        default_pap_ace_cfg_ = clamp_pap_ace_config(cfg);
    }

    void request_kv_trim() {
        {
            std::lock_guard<std::mutex> lk(sched_mu_);
            kv_trim_requested_.store(true, std::memory_order_release);
        }
        sched_cv_.notify_all();
    }

    void set_dynamic_prefill_chunk_cap(int cap) {
        dynamic_prefill_chunk_cap_.store(std::max(0, cap), std::memory_order_release);
    }

    double last_prefill_tps() const {
        return last_prefill_tps_.load(std::memory_order_acquire);
    }

    double last_decode_tps() const {
        return last_decode_tps_.load(std::memory_order_acquire);
    }

    void set_adaptive_spec(bool enabled) {
        adaptive_spec_enabled_ = enabled;
    }

    std::string health_extra_json() const override {
        return adaptive_spec_enabled_ ? ",\"adaptive_spec\":true" : "";
    }
};

} // namespace ink
