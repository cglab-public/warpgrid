#pragma once
#include "auth.hpp"
#include "dashboard_control.hpp"
#include "dashboard_html.hpp"
#include "json.hpp"
#include "loop_guard.hpp"
#include "prefill_scout.hpp"
#include "prefix_cache.hpp"
#include "sampling.hpp"
#include "telemetry.hpp"
#include "tokenizer.hpp"
#include "vision_preprocess.hpp"
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
#if !defined(_WIN32)
#include <fcntl.h>
#include <poll.h>
#define WG_SHUT_RDWR SHUT_RDWR
#define wg_close_socket ::close
#else
#define WG_SHUT_RDWR SD_BOTH
#define wg_close_socket ::closesocket
#endif
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>

#if defined(__has_include)
#if __has_include("version_stamp.hpp")
#include "version_stamp.hpp"
#endif
#endif

namespace ink {

inline const char* warpgrid_version() {
#ifdef WARPGRID_VERSION
    return WARPGRID_VERSION;
#else
    return "dev";
#endif
}

inline std::string format_health_json() {
    return std::string("{\"status\":\"ok\",\"version\":") + json::escape_str(warpgrid_version()) + "}";
}

template <typename> struct member_fn_owner;
template <typename C, typename R, typename... A>
struct member_fn_owner<R (C::*)(A...)> { using type = C; };

template <typename M>
inline int try_draft_tokens_compat(M& model, int32_t anchor, int pos, int k, int32_t* out_drafts, int slot_id) {
    if constexpr (requires { model.try_draft_tokens(anchor, pos, k, out_drafts, slot_id); }) {
        // If a subclass (e.g. a test double inheriting GenericTransformerModel) shadows draft_tokens()
        // without shadowing try_draft_tokens(), respect its draft_tokens() override.
        if constexpr (requires { &M::draft_tokens; &M::try_draft_tokens; }) {
            if constexpr (std::is_same_v<typename member_fn_owner<decltype(&M::draft_tokens)>::type,
                                         typename member_fn_owner<decltype(&M::try_draft_tokens)>::type>) {
                return model.try_draft_tokens(anchor, pos, k, out_drafts, slot_id);
            } else {
                model.draft_tokens(anchor, pos, k, out_drafts, slot_id);
                return k;
            }
        } else {
            return model.try_draft_tokens(anchor, pos, k, out_drafts, slot_id);
        }
    } else {
        model.draft_tokens(anchor, pos, k, out_drafts, slot_id);
        return k;
    }
}

template <typename ModelT>
class OpenAIServer {
    ModelT& model_;
    Tokenizer& tok_;
    PrefillScout prefill_scout_;
    std::string served_name_;
    int port_;
    std::string api_key_;
    float default_temp_ = kDefaultTemperature;
    float default_top_p_ = kDefaultTopP;
    int default_top_k_ = kDefaultTopK;
    float default_min_p_ = kDefaultMinP;
    float default_dry_multiplier_ = kDefaultDryMultiplier;
    float default_dry_base_ = kDefaultDryBase;
    int default_dry_allowed_length_ = kDefaultDryAllowedLength;
    int default_dry_penalty_last_n_ = kDefaultDryPenaltyLastN;
    int default_thinking_budget_ = 0;
    bool verbose_ = false;
    bool loop_stop_ = true;
    LoopAction loop_action_ = LoopAction::Stop;
    bool loop_nudge_ = false;
    int loop_tool_threshold_ = 3;
    bool dashboard_enabled_ = false;
    std::string dashboard_cors_origin_;
    std::string models_dir_;
    std::string current_model_path_;
    std::string exe_path_;
    HardwareAutoConfig current_cfg_;
    ControlLaunchPreserveOpts preserve_opts_;
    HardwareSnapshot cached_hardware_;
    std::atomic<bool> stop_server_{false};
    std::atomic<int> server_fd_{-1};
    int wake_pipe_[2] = {-1, -1};
    std::atomic<int> active_clients_{0};
    struct ClientThreadSlot {
        std::thread th;
        std::shared_ptr<std::atomic<bool>> done;
    };
    std::mutex client_threads_mu_;
    std::vector<ClientThreadSlot> client_threads_;
    std::vector<int> active_client_fds_;
    std::mutex stop_mu_;
    std::mutex cleanup_mu_;
    std::condition_variable run_done_cv_;
    bool run_active_ = false;
    std::thread::id run_thread_id_{};
    std::mutex relaunch_mu_;
    std::atomic<bool> relaunch_pending_{false};
    std::function<void(const std::vector<std::string>&)> on_relaunch_request_;
    std::vector<uint8_t> dry_breaker_table_;
    std::atomic<uint64_t> next_req_id_{1};
    ServerMetrics metrics_;
    OtlpExporter otlp_;

    struct RequestState {
        uint64_t req_id = 0;
        std::vector<int32_t> prompt_ids;
        std::vector<int64_t> cache_keys;
        std::vector<PreprocessedImage> images;
        int max_tokens = 512;
        float temperature = kDefaultTemperature;
        float top_p = kDefaultTopP;
        int top_k = kDefaultTopK;
        float min_p = kDefaultMinP;
        uint32_t seed = 42;
        std::mt19937 rng{42};
        ThinkingBudgetTracker think_tracker;
        DryRepetitionTracker dry_tracker;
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
        bool prefill_initialized = false;
        bool prefill_done = false;
        bool can_commit_ds = false;
        int cp_shared = 0;
        std::vector<int> cp_positions;
        size_t cp_idx = 0;
        int generated = 0;
        int32_t last_tok = 0;
        bool dspark_ready = false;
        int dyn_k = 5;
        std::atomic<int> spec_steps{0};
        std::atomic<int> spec_drafted{0};
        std::atomic<int> spec_accepted{0};
        std::atomic<bool> used_dflash2{false};

        // Output token stream consumed by HTTP thread
        std::mutex mu;
        std::condition_variable cv;
        std::deque<int32_t> tokens;
        bool finished = false;
        std::atomic<bool> cancelled{false};
        std::string error;

        void push_token(int32_t tid) {
            std::lock_guard<std::mutex> lk(mu);
            tokens.push_back(tid);
            cv.notify_one();
        }
        void mark_done(const std::string& err = "") {
            std::lock_guard<std::mutex> lk(mu);
            if (!err.empty()) error = err;
            finished = true;
            cv.notify_one();
        }
    };

    std::mutex sched_mu_;
    std::condition_variable sched_cv_;
    std::deque<std::shared_ptr<RequestState>> pending_;
    std::atomic<bool> stop_worker_{false};
    std::thread worker_;

    static bool send_all(int fd, const std::string& data) {
        size_t sent = 0;
        while (sent < data.size()) {
#ifdef MSG_NOSIGNAL
            int flags = MSG_NOSIGNAL;
#else
            int flags = 0;
#endif
            ssize_t n = ::send(fd, data.data() + sent, data.size() - sent, flags);
            if (n <= 0) return false;
            sent += (size_t)n;
        }
        return true;
    }

    static const char* http_status_text(int status) {
        switch (status) {
            case 200: return "OK";
            case 202: return "Accepted";
            case 204: return "No Content";
            case 400: return "Bad Request";
            case 401: return "Unauthorized";
            case 403: return "Forbidden";
            case 404: return "Not Found";
            case 409: return "Conflict";
            case 415: return "Unsupported Media Type";
            case 501: return "Not Implemented";
            default:  return "Error";
        }
    }

    static void send_text(int fd, int status, const char* content_type, const std::string& body,
                          const std::string& extra_headers = "") {
        std::string hdr = "HTTP/1.1 " + std::to_string(status) + " " + http_status_text(status) +
                          "\r\nContent-Type: " + content_type + "\r\nContent-Length: " +
                          std::to_string(body.size()) + "\r\n" + extra_headers +
                          "Connection: close\r\n\r\n";
        send_all(fd, hdr + body);
    }

    static void send_json(int fd, int status, const std::string& body, const std::string& extra_headers = "") {
        send_text(fd, status, "application/json", body, extra_headers);
    }

    std::string dashboard_cors_headers(std::string_view path = "") const {
        if (!dashboard_enabled_ || dashboard_cors_origin_.empty()) return "";
        if (dashboard_cors_origin_.find_first_of("\r\n") != std::string::npos) return "";
        // Never allow wildcard "*" CORS on mutating control endpoints.
        if (path == "/api/control/launch" && dashboard_cors_origin_ == "*") return "";
        std::string methods = (path == "/api/control/launch") ? "GET, POST, OPTIONS" : "GET, OPTIONS";
        return "Access-Control-Allow-Origin: " + dashboard_cors_origin_ + "\r\n"
               "Vary: Origin\r\n"
               "Access-Control-Allow-Headers: Authorization, Content-Type, X-WarpGrid-Control\r\n"
               "Access-Control-Allow-Methods: " + methods + "\r\n";
    }

    static void send_unauthorized(int fd, const std::string& extra_headers = "") {
        send_text(fd, 401, "application/json",
                  "{\"error\":{\"message\":\"Unauthorized: invalid or missing API key\","
                  "\"type\":\"authentication_error\",\"code\":\"invalid_api_key\"}}",
                  "WWW-Authenticate: Bearer\r\n" + extra_headers);
    }

    void worker_loop() {
        int max_slots = model_.max_slots;
        const bool use_inplace_cache = (model_.num_snapshots == 0 && max_slots == 1);
        std::vector<bool> slot_used(max_slots, false);
        std::vector<bool> slot_dspark_valid(max_slots, false);
        std::vector<int> slot_dspark_written(max_slots, 0);
        std::vector<bool> snap_dspark_valid(std::max(0, model_.num_snapshots), false);
        std::vector<int> snap_dspark_pos(std::max(0, model_.num_snapshots), 0);
        std::vector<std::vector<int32_t>> slot_blocks(max_slots);
        std::vector<std::vector<int64_t>> slot_inplace_toks(max_slots);
        RadixPrefixCache prefix_cache;
        prefix_cache.init(model_.num_kv_blocks, model_.num_snapshots);
        metrics_.update_kv_usage(prefix_cache.total_blocks() - prefix_cache.free_block_count(),
                                 prefix_cache.total_blocks());
        std::vector<std::shared_ptr<RequestState>> active;
        std::vector<float> logits;
        std::vector<float> verify_logits;

        auto ensure_blocks = [&](int sid, int end_pos) -> bool {
            int needed = (end_pos + kKvBlockSize - 1) / kKvBlockSize;
            if ((int)slot_blocks[sid].size() >= needed) return true;
            while ((int)slot_blocks[sid].size() < needed) {
                int32_t blk = prefix_cache.alloc_block();
                if (blk < 0) return false;
                slot_blocks[sid].push_back(blk);
            }
            model_.set_slot_block_table(sid, slot_blocks[sid].data(), (int)slot_blocks[sid].size());
            metrics_.update_kv_usage(prefix_cache.total_blocks() - prefix_cache.free_block_count(),
                                     prefix_cache.total_blocks());
            return true;
        };

        auto publish_slot = [&](const std::shared_ptr<RequestState>& r) {
            r->assigned_slot.store(r->slot_id, std::memory_order_release);
            SlotTelemetry st;
            st.slot_id = r->slot_id;
            st.req_id = r->req_id;
            st.active = true;
            st.pos = r->pos;
            st.cached_tokens = r->cached_tokens;
            st.generated = r->generated;
            st.dflash2_active = r->dspark_ready && !model_.dflash2_dir.empty();
            st.temperature = r->temperature;
            metrics_.update_slot(st);
        };
        auto release_slot = [&](int sid, bool keep_inplace = true) {
            if (!(use_inplace_cache && keep_inplace && !slot_inplace_toks[sid].empty())) {
                prefix_cache.release_slot_blocks(slot_blocks[sid]);
                slot_inplace_toks[sid].clear();
                slot_dspark_valid[sid] = false;
                slot_dspark_written[sid] = 0;
            }
            slot_used[sid] = false;
            metrics_.clear_slot(sid);
            metrics_.update_kv_usage(prefix_cache.total_blocks() - prefix_cache.free_block_count(),
                                     prefix_cache.total_blocks());
        };

        auto has_active_leader = [&]() -> bool {
            for (const auto& r : active) {
                if (!r->prefill_done && r->shared_checkpoint_pos > 0 && r->pos < r->shared_checkpoint_pos) {
                    return true;
                }
            }
            return false;
        };

        while (!stop_worker_) {
            // 1. Admit pending requests into free slots using cross-slot paged RadixPrefixCache!
            {
                std::unique_lock<std::mutex> lk(sched_mu_);
                if (active.empty() && pending_.empty()) {
                    sched_cv_.wait(lk, [&]() { return stop_worker_ || !pending_.empty(); });
                    if (stop_worker_) break;
                }
                for (auto it = pending_.begin(); it != pending_.end(); ) {
                    if ((*it)->cancelled.load(std::memory_order_relaxed)) {
                        (*it)->mark_done();
                        metrics_.on_dequeue();
                        it = pending_.erase(it);
                    } else {
                        ++it;
                    }
                }
                while (!pending_.empty() && (int)active.size() < max_slots && !has_active_leader()) {
                    int first_free = -1;
                    for (int s = 0; s < max_slots; ++s) {
                        if (!slot_used[s]) { first_free = s; break; }
                    }
                    if (first_free < 0) break;

                    // Pick the pending request with the smallest remaining uncached prefill
                    // (so cache-hit requests aren't head-of-line blocked behind cold 30K prefills!).
                    size_t best_idx = 0;
                    int best_rem = std::numeric_limits<int>::max();
                    int best_peek_hit = 0;
                    for (size_t i = 0; i < pending_.size(); ++i) {
                        const auto& cview = pending_[i]->cache_keys;
                        int hit = use_inplace_cache
                            ? match_inplace_slot_prefix(slot_inplace_toks[first_free], cview)
                            : prefix_cache.peek_prefix_hit(cview);
                        int rem = (int)pending_[i]->prompt_ids.size() - hit;
                        if (rem < best_rem) {
                            best_rem = rem;
                            best_idx = i;
                            best_peek_hit = hit;
                        }
                    }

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

                    pending_.erase(pending_.begin() + (ptrdiff_t)best_idx);
                    if (use_inplace_cache) {
                        int inplace_hit = match_inplace_slot_prefix(slot_inplace_toks[first_free], req_cview);
                        slot_used[first_free] = true;
                        req->slot_id = first_free;
                        req->hit_snap_id = -1;
                        req->shared_checkpoint_pos = 0;
                        if (inplace_hit > 0) {
                            req->cached_tokens = inplace_hit;
                            req->in_place_hit = true;
                        } else {
                            prefix_cache.release_slot_blocks(slot_blocks[first_free]);
                            slot_inplace_toks[first_free].clear();
                            slot_dspark_valid[first_free] = false;
                            slot_dspark_written[first_free] = 0;
                            req->cached_tokens = 0;
                            req->in_place_hit = false;
                        }
                    } else {
                        PrefixMatch match = prefix_cache.acquire_prefix(req_cview);
                        if (match.hit_tokens == 0 && model_.ssd_cache_enabled()) {
                            if (model_.import_prefix_from_ssd(req_cview, prefix_cache, match) &&
                                match.snap_id >= 0 && match.snap_id < (int)snap_dspark_valid.size()) {
                                snap_dspark_valid[match.snap_id] = false;
                                snap_dspark_pos[match.snap_id] = 0;
                            }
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
                    if (!slot_blocks[first_free].empty()) {
                        model_.set_slot_block_table(first_free, slot_blocks[first_free].data(),
                                                    (int)slot_blocks[first_free].size());
                    }
                    active.push_back(req);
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

            for (size_t idx = 0; idx < active.size(); ) {
                auto& r = active[idx];
                if (r->prefill_done || r->prefill_initialized) { ++idx; continue; }
                if (r->cancelled.load(std::memory_order_relaxed)) {
                    if (r->hit_snap_id >= 0) {
                        prefix_cache.release_snapshot_pin(r->hit_snap_id);
                        r->hit_snap_id = -1;
                    }
                    r->mark_done();
                    release_slot(r->slot_id);
                    active.erase(active.begin() + (ptrdiff_t)idx);
                    continue;
                }
                int plen = (int)r->prompt_ids.size();
                int clamped_max_tokens = clamp_max_tokens(plen, r->max_tokens, model_.max_seq_len);
                if (clamped_max_tokens <= 0) {
                    if (r->hit_snap_id >= 0) {
                        prefix_cache.release_snapshot_pin(r->hit_snap_id);
                        r->hit_snap_id = -1;
                    }
                    r->mark_done(format_context_length_exceeded_message(plen, model_.max_seq_len));
                    release_slot(r->slot_id);
                    active.erase(active.begin() + (ptrdiff_t)idx);
                    continue;
                }
                r->max_tokens = clamped_max_tokens;
                if (!ensure_blocks(r->slot_id, plen)) {
                    if (r->hit_snap_id >= 0) {
                        prefix_cache.release_snapshot_pin(r->hit_snap_id);
                        r->hit_snap_id = -1;
                    }
                    r->mark_done("KV cache block pool exhausted");
                    release_slot(r->slot_id, false);
                    active.erase(active.begin() + (ptrdiff_t)idx);
                    continue;
                }
                bool restored_df2 = false;
                if (r->in_place_hit) {
                    r->pos = r->cached_tokens;
                } else if (r->cached_tokens > 0) {
                    int32_t hsid = r->hit_snap_id;
                    model_.restore_boundary_snapshot(r->slot_id, hsid);
                    restored_df2 = can_resume_dflash2_from_snapshot(
                        !model_.dflash2_dir.empty(),
                        r->slot_id,
                        model_.max_dspark_slots(),
                        model_.draft_k,
                        hsid,
                        r->cached_tokens,
                        snap_dspark_valid,
                        snap_dspark_pos);
                    prefix_cache.release_snapshot_pin(hsid);
                    r->hit_snap_id = -1;
                    slot_dspark_valid[r->slot_id] = restored_df2;
                    slot_dspark_written[r->slot_id] = restored_df2 ? r->cached_tokens : 0;
                    r->pos = r->cached_tokens;
                } else {
                    model_.reset_cache(r->slot_id);
                    r->pos = 0;
                }
                if (!r->images.empty() && has_image_tokens_at_or_after(r->prompt_ids, tok_.image_token_id, r->pos)) {
                    try {
                        model_.prepare_slot_vision(r->slot_id, r->images, r->prompt_ids, tok_.image_token_id);
                    } catch (const std::exception& e) {
                        r->mark_done(e.what());
                        release_slot(r->slot_id, false);
                        active.erase(active.begin() + (ptrdiff_t)idx);
                        continue;
                    }
                } else {
                    model_.clear_slot_vision(r->slot_id);
                }
                r->can_commit_ds = false;
                if (r->slot_id < model_.max_dspark_slots() && model_.draft_k > 0) {
                    if (r->cached_tokens == 0) {
                        slot_dspark_valid[r->slot_id] = true;
                        slot_dspark_written[r->slot_id] = 0;
                        r->can_commit_ds = true;
                    } else if ((r->in_place_hit || restored_df2) && slot_dspark_valid[r->slot_id] &&
                               slot_dspark_written[r->slot_id] == r->cached_tokens) {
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
                    ? plan_prefill_checkpoints(plen, cache_lim, r->pos, r->cp_shared, unhashed_images, model_.num_snapshots)
                    : std::vector<int>{};
                r->cp_idx = 0;
                r->prefill_initialized = true;
                ++idx;
            }

            if (model_.supports_ragged_prefill()) {
                while (true) {
                    std::vector<RaggedPrefillCandidate> cands;
                    std::vector<int> cand_lens(active.size(), 0);
                    bool leader_active = has_active_leader();
                    for (size_t idx = 0; idx < active.size(); ++idx) {
                        auto& r = active[idx];
                        if (r->prefill_done || r->cancelled.load(std::memory_order_relaxed)) continue;
                        int plen = (int)r->prompt_ids.size();
                        int p = r->pos;
                        int rem = plen - p;
                        bool is_tiny = (rem <= chunk);
                        bool is_leader = (r->cp_shared > 0 && p < r->cp_shared);
                        int n = std::min(chunk, rem);
                        int next_cp = (r->cp_idx < r->cp_positions.size()) ? r->cp_positions[r->cp_idx] : 0;
                        if (next_cp > 0 && p < next_cp && p + n > next_cp) {
                            n = next_cp - p;
                        }
                        cand_lens[idx] = n;
                        bool eligible = is_tiny && (!leader_active || is_leader);
                        cands.push_back({idx, n, !r->images.empty(), false, eligible});
                    }
                    auto sel = plan_ragged_prefill_batch(cands, chunk, model_.cfg.sliding_window_size, max_slots);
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

                    std::vector<size_t> finished_indices;
                    for (int b = 0; b < B; ++b) {
                        size_t aidx = sel[b];
                        auto& r = active[aidx];
                        int plen = (int)r->prompt_ids.size();
                        int p = r->pos;
                        int n = cand_lens[aidx];
                        bool last = (p + n == plen);
                        if (use_inplace_cache) {
                            slot_inplace_toks[r->slot_id].insert(
                                slot_inplace_toks[r->slot_id].end(),
                                r->prompt_ids.begin() + p,
                                r->prompt_ids.begin() + p + n);
                        }
                        if (r->can_commit_ds) {
                            // Pure sliding-window drafters (DFlash2) only attend to the last df2_swa
                            // tokens; skip earlier rows unless needed for an upcoming prefix checkpoint.
                            int df2_swa = model_.dspark_swa_window();
                            int next_cp_target = (r->cp_idx < r->cp_positions.size() && r->cp_positions[r->cp_idx] > 0)
                                                 ? std::min(plen, r->cp_positions[r->cp_idx]) : plen;
                            int tail_start = (df2_swa > 0) ? std::max(0, next_cp_target - df2_swa) : 0;
                            if (p + n > tail_start) {
                                int skip = std::max(0, tail_start - p);
                                model_.commit_dspark_context(n - skip, p + skip, r->slot_id, h_offsets[b] + skip);
                                slot_dspark_written[r->slot_id] = p + n;
                                r->dspark_ready = true;
                            }
                        }
                        p += n;
                        r->pos = p;
                        publish_slot(r);
                        int next_cp = (r->cp_idx < r->cp_positions.size()) ? r->cp_positions[r->cp_idx] : 0;
                        if (next_cp > 0 && p == next_cp) {
                            r->cp_idx++;
                            int32_t sid = prefix_cache.alloc_snapshot();
                            if (sid >= 0) {
                                model_.save_boundary_snapshot(r->slot_id, sid);
                                bool df2_ok = !model_.dflash2_dir.empty() && r->can_commit_ds &&
                                              slot_dspark_valid[r->slot_id] && slot_dspark_written[r->slot_id] == p;
                                if (sid < (int)snap_dspark_valid.size()) {
                                    snap_dspark_valid[sid] = df2_ok;
                                    snap_dspark_pos[sid] = df2_ok ? p : 0;
                                }
                            }
                            int32_t attached_sid = prefix_cache.publish_prefix(r->cache_keys, p / kKvBlockSize,
                                                                               slot_blocks[r->slot_id], sid);
                            metrics_.update_kv_usage(prefix_cache.total_blocks() - prefix_cache.free_block_count(),
                                                     prefix_cache.total_blocks());
                            if (attached_sid >= 0 && model_.ssd_cache_enabled()) {
                                model_.export_prefix_to_ssd(r->slot_id, r->cache_keys, p / kKvBlockSize,
                                                            slot_blocks[r->slot_id], attached_sid);
                            }
                            if (sid >= 0 && attached_sid != sid && sid < (int)snap_dspark_valid.size()) {
                                snap_dspark_valid[sid] = false;
                                snap_dspark_pos[sid] = 0;
                            }
                            model_.set_slot_block_table(r->slot_id, slot_blocks[r->slot_id].data(),
                                                        (int)slot_blocks[r->slot_id].size());
                        }
                        if (last) {
                            int32_t first_tok = h_out[b];
                            r->prefill_done = true;
                            r->last_tok = first_tok;
                            r->think_tracker.on_token(first_tok);
                            r->dry_tracker.on_token(first_tok);
                            r->generated = 1;
                            r->push_token(first_tok);
                            publish_slot(r);
                            defer_heavy_for_ttft = true;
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

            for (size_t idx = 0; idx < active.size(); ) {
                auto& r = active[idx];
                if (r->prefill_done) { ++idx; continue; }
                if (r->cancelled.load(std::memory_order_relaxed)) {
                    if (r->hit_snap_id >= 0) {
                        prefix_cache.release_snapshot_pin(r->hit_snap_id);
                        r->hit_snap_id = -1;
                    }
                    r->mark_done();
                    release_slot(r->slot_id);
                    active.erase(active.begin() + (ptrdiff_t)idx);
                    continue;
                }
                int plen = (int)r->prompt_ids.size();

                int rem = plen - r->pos;
                bool is_tiny = (rem <= chunk);
                bool is_leader = (r->cp_shared > 0 && r->pos < r->cp_shared);
                if (!is_tiny) {
                    if (heavy_chunks_done >= max_heavy_chunks || defer_heavy_for_ttft) { ++idx; continue; }
                    if (has_active_leader() && !is_leader) { ++idx; continue; }
                }

                int prefill_chunk = chunk;
                if constexpr (requires(const ModelT& m) { m.prefill_mega_chunk_size(); }) {
                    prefill_chunk = std::max(chunk, model_.prefill_mega_chunk_size());
                }
                int p = r->pos;
                int n = std::min(prefill_chunk, plen - p);
                int next_cp = (r->cp_idx < r->cp_positions.size()) ? r->cp_positions[r->cp_idx] : 0;
                if (next_cp > 0 && p < next_cp && p + n > next_cp) {
                    n = next_cp - p;
                }
                bool last = (p + n == plen);
                if constexpr (requires(ModelT& m, int rem) { m.set_prefill_tail_remaining(rem); }) {
                    model_.set_prefill_tail_remaining(plen - (p + n));
                }
                int32_t first_tok = 0;
                if (last && r->temperature > 0.0f) {
                    model_.forward_logits(r->prompt_ids.data() + p, n, p, logits, r->slot_id);
                    first_tok = sample_token(logits, r->temperature, r->top_p, r->rng,
                                             0.0f, -1, 0.0f, r->top_k, r->min_p);
                } else {
                    first_tok = model_.forward_and_greedy(r->prompt_ids.data() + p, n, p, r->slot_id);
                }
                if (use_inplace_cache) {
                    const auto& cvec = r->cache_keys;
                    slot_inplace_toks[r->slot_id].insert(
                        slot_inplace_toks[r->slot_id].end(),
                        cvec.begin() + p,
                        cvec.begin() + p + n);
                }
                if (r->can_commit_ds) {
                    // Pure sliding-window drafters (DFlash2) only attend to the last df2_swa
                    // tokens; skip earlier rows unless needed for an upcoming prefix checkpoint.
                    int df2_swa = model_.dspark_swa_window();
                    int next_cp_target = (r->cp_idx < r->cp_positions.size() && r->cp_positions[r->cp_idx] > 0)
                                         ? std::min(plen, r->cp_positions[r->cp_idx]) : plen;
                    int tail_start = (df2_swa > 0) ? std::max(0, next_cp_target - df2_swa) : 0;
                    if (p + n > tail_start) {
                        int skip = std::max(0, tail_start - p);
                        model_.commit_dspark_context(n - skip, p + skip, r->slot_id, skip);
                        slot_dspark_written[r->slot_id] = p + n;
                        r->dspark_ready = true;
                    }
                }
                p += n;
                r->pos = p;
                publish_slot(r);

                if (next_cp > 0 && p == next_cp) {
                    r->cp_idx++;
                    int32_t sid = prefix_cache.alloc_snapshot();
                    if (sid >= 0) {
                        model_.save_boundary_snapshot(r->slot_id, sid);
                        bool df2_ok = !model_.dflash2_dir.empty() && r->can_commit_ds &&
                                      slot_dspark_valid[r->slot_id] && slot_dspark_written[r->slot_id] == p;
                        if (sid < (int)snap_dspark_valid.size()) {
                            snap_dspark_valid[sid] = df2_ok;
                            snap_dspark_pos[sid] = df2_ok ? p : 0;
                        }
                    }
                    int32_t attached_sid = prefix_cache.publish_prefix(r->cache_keys, p / kKvBlockSize,
                                                                       slot_blocks[r->slot_id], sid);
                    metrics_.update_kv_usage(prefix_cache.total_blocks() - prefix_cache.free_block_count(),
                                             prefix_cache.total_blocks());
                    if (attached_sid >= 0 && model_.ssd_cache_enabled()) {
                        model_.export_prefix_to_ssd(r->slot_id, r->cache_keys, p / kKvBlockSize,
                                                    slot_blocks[r->slot_id], attached_sid);
                    }
                    if (sid >= 0 && attached_sid != sid && sid < (int)snap_dspark_valid.size()) {
                        snap_dspark_valid[sid] = false;
                        snap_dspark_pos[sid] = 0;
                    }
                    model_.set_slot_block_table(r->slot_id, slot_blocks[r->slot_id].data(),
                                                (int)slot_blocks[r->slot_id].size());
                }
                if (!is_tiny) ++heavy_chunks_done;

                if (last) {
                    r->prefill_done = true;
                    r->last_tok = first_tok;
                    r->think_tracker.on_token(first_tok);
                    r->dry_tracker.on_token(first_tok);
                    r->generated = 1;
                    r->push_token(first_tok);
                    publish_slot(r);
                    defer_heavy_for_ttft = true;
                    if (tok_.is_stop_token(first_tok) || r->generated >= r->max_tokens) {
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
            if (has_pending && (int)active.size() < max_slots && !has_active_leader() && !defer_heavy_for_ttft) {
                continue;
            }

            // 3. Single active request on slot 0 with DSpark enabled -> speculative decode!
            if (!any_prefilling && active.size() == 1 && !has_pending && active[0]->slot_id == 0 &&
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
                int cur_k = is_df2 ? std::min(model_.draft_k, ctx_rem)
                                   : std::min(std::min(r->dyn_k, model_.draft_k), std::min(rem, ctx_rem));
                if (cur_k >= 1) {
                int32_t drafts[8], verify_in[8], verify_out[8];
                if (!ensure_blocks(r->slot_id, r->pos + cur_k + 1)) {
                    r->mark_done("KV cache block pool exhausted");
                    release_slot(r->slot_id, false);
                    active.clear();
                    continue;
                }
                bool need_logits_verify = (r->temperature > 0.0f) || r->think_tracker.may_trigger_within(cur_k + 1);
                DraftTokenDist h_q_dists[8] = {};
                std::vector<std::vector<std::pair<double, int32_t>>> q_vec;
                const std::vector<std::vector<std::pair<double, int32_t>>>* q_ptr = nullptr;
#ifdef WARPGRID_METAL
                static const bool vcap_enabled = false;
#else
                static const bool vcap_enabled = !(getenv("WARPGRID_DFLASH2_VCAP") != nullptr && atoi(getenv("WARPGRID_DFLASH2_VCAP")) == 0);
#endif
                static const int force_verify_k = (getenv("WARPGRID_BATCH_K") != nullptr) ? atoi(getenv("WARPGRID_BATCH_K")) : 0;
                int verify_k = cur_k;
                if (is_df2 && r->temperature > 0.0f) {
                    DFlash2SelectParams sel_p{};
                    sel_p.inv_temp = 1.0f / r->temperature;
                    sel_p.top_p = r->top_p;
                    sel_p.top_k = r->top_k;
                    sel_p.softcap = model_.cfg.final_logit_softcapping;
                    std::uniform_real_distribution<float> udist(0.0f, 1.0f);
                    for (int j = 0; j < cur_k; ++j) sel_p.u[j] = udist(r->rng);
                    model_.draft_tokens(r->last_tok, r->pos, cur_k, drafts, 0, &sel_p, h_q_dists);
                    if (force_verify_k > 0) {
                        verify_k = std::min(cur_k, force_verify_k);
                    } else if (vcap_enabled && cur_k > 1) {
                        float confs[8];
                        for (int j = 0; j < cur_k; ++j) confs[j] = h_q_dists[j].pre_conf;
                        verify_k = select_vcap_verify_k(1, cur_k, rem, model_.max_batch_tokens, confs, cur_k, r->pos, model_.tp_size);
                    }
                    q_vec = draft_token_dists_to_vec(h_q_dists, verify_k);
                    q_ptr = &q_vec;
                } else if (is_df2) {
                    model_.draft_tokens(r->last_tok, r->pos, cur_k, drafts, 0, nullptr, h_q_dists);
                    if (force_verify_k > 0) {
                        verify_k = std::min(cur_k, force_verify_k);
                    } else if (vcap_enabled && cur_k > 1) {
                        float confs[8];
                        for (int j = 0; j < cur_k; ++j) confs[j] = h_q_dists[j].pre_conf;
                        verify_k = select_vcap_verify_k(1, cur_k, rem, model_.max_batch_tokens, confs, cur_k, r->pos, model_.tp_size);
                    }
                } else {
                    verify_k = try_draft_tokens_compat(model_, r->last_tok, r->pos, cur_k, drafts, 0);
                }
                verify_in[0] = r->last_tok;
                for (int j = 0; j < verify_k; ++j) verify_in[j + 1] = drafts[j];
                if (!need_logits_verify && r->dry_tracker.may_penalize_block(drafts, verify_k)) {
                    need_logits_verify = true;
                }
                int acc = 0;
                int32_t next_tok = 0;
                if (!need_logits_verify) {
                    model_.forward_verify_greedy(verify_in, verify_k + 1, r->pos, verify_out);
                    for (int j = 0; j < verify_k; ++j) {
                        if (verify_out[j] == drafts[j]) ++acc;
                        else break;
                    }
                    next_tok = verify_out[acc];
                } else {
                    auto sr = model_.forward_verify_sampled(
                        verify_in, verify_k + 1, r->pos, r->temperature, r->top_p, r->rng,
                        &r->think_tracker, r->top_k, q_ptr, r->min_p, &r->dry_tracker);
                    acc = sr.accepted;
                    next_tok = sr.next_token;
                }
                r->spec_steps.fetch_add(1, std::memory_order_relaxed);
                r->spec_drafted.fetch_add(verify_k, std::memory_order_relaxed);
                r->spec_accepted.fetch_add(acc, std::memory_order_relaxed);
                if (is_df2) r->used_dflash2.store(true, std::memory_order_relaxed);
                if (!is_df2 && verify_k > 0) {
                    if (acc == verify_k && r->dyn_k < model_.draft_k) r->dyn_k++;
                    else if (acc <= verify_k - 2 && r->dyn_k > 3) r->dyn_k--;
                }
                int emitted = std::min(acc + 1, std::max(1, rem));
                if (emitted < verify_k + 1) model_.rollback_conv_states(emitted);
                if (use_inplace_cache && (r->images.empty() || !r->cache_keys.empty())) {
                    slot_inplace_toks[r->slot_id].insert(
                        slot_inplace_toks[r->slot_id].end(),
                        verify_in,
                        verify_in + emitted);
                }
                model_.commit_dspark_context(emitted, r->pos);
                slot_dspark_written[r->slot_id] = r->pos + emitted;

                bool done = false;
                for (int j = 0; j < acc && !done && r->generated < r->max_tokens; ++j) {
                    r->think_tracker.on_token(drafts[j]);
                    r->dry_tracker.on_token(drafts[j]);
                    r->push_token(drafts[j]);
                    r->generated++;
                    if (tok_.is_stop_token(drafts[j])) done = true;
                }
                if (!done && r->generated < r->max_tokens) {
                    r->last_tok = next_tok;
                    r->think_tracker.on_token(r->last_tok);
                    r->dry_tracker.on_token(r->last_tok);
                    r->push_token(r->last_tok);
                    r->generated++;
                    if (tok_.is_stop_token(r->last_tok)) done = true;
                }
                r->pos += emitted;
                publish_slot(r);
                if (done || r->generated >= r->max_tokens) {
                    r->mark_done();
                    release_slot(r->slot_id);
                    active.clear();
                }
                continue;
                }
            }

            // 3b. Batched DSpark speculative decode for B = 1..2 active sequences on DSpark slots (0..1)!
            if (can_run_batched_speculative((int)dec_indices.size(), model_.max_dspark_slots(), model_.draft_k)) {
                int B = (int)dec_indices.size();
                bool all_ds = true;
                bool any_stochastic = false;
                int min_rem = 1000000;
                int min_ctx_rem = 1000000;
                for (int b = 0; b < B; ++b) {
                    auto& r = active[dec_indices[b]];
                    if (!can_use_speculative_slot(r->dspark_ready, model_.draft_k, r->slot_id,
                                                  model_.max_dspark_slots(), r->cancelled, r->temperature)) {
                        all_ds = false;
                        break;
                    }
                    if (r->temperature > 0.0f || r->think_tracker.may_trigger_within(model_.draft_k + 1)) any_stochastic = true;
                    min_rem = std::min(min_rem, r->max_tokens - r->generated);
                    min_ctx_rem = std::min(min_ctx_rem, std::max(0, model_.max_seq_len - r->pos - 1));
                }
                int eff_rem = std::min((B > 1 && min_rem >= 1) ? model_.draft_k : min_rem, min_ctx_rem);
                int batch_k = select_batch_verify_k(!model_.dflash2_dir.empty(), B, model_.draft_k, eff_rem, model_.max_batch_tokens);
                if constexpr (requires(const ModelT& m) { m.effective_batch_draft_k(B, batch_k, any_stochastic); }) {
                    batch_k = model_.effective_batch_draft_k(B, batch_k, any_stochastic);
                } else if constexpr (requires(const ModelT& m) { m.effective_batch_draft_k(B, batch_k); }) {
                    batch_k = model_.effective_batch_draft_k(B, batch_k);
                }
                if (all_ds && batch_k >= 1 && B <= kMaxDFlash2Slots && B * (batch_k + 1) <= kSampledVerifyMaxRows) {
                    int L = batch_k + 1;
                    int32_t drafts[kMaxDFlash2Slots][8];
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
                    DraftTokenDist h_batch_q[kMaxDFlash2Slots * 8];
                    int32_t flat_drafts[kMaxDFlash2Slots * 8];
                    float confs[kMaxDFlash2Slots * 8];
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
                            std::uniform_real_distribution<float> udist(0.0f, 1.0f);
                            for (int j = 0; j < batch_k; ++j) h_sel_params[b].u[j] = udist(r->rng);
                        } else {
                            h_sel_params[b].inv_temp = 0.0f;
                            h_sel_params[b].top_p = 1.0f;
                            h_sel_params[b].top_k = 0;
                        }
                    }
#ifdef WARPGRID_METAL
                    static const bool vcap_enabled = false;
#else
                    static const bool vcap_enabled = !(getenv("WARPGRID_DFLASH2_VCAP") != nullptr && atoi(getenv("WARPGRID_DFLASH2_VCAP")) == 0);
#endif
                    static const int force_verify_k = (getenv("WARPGRID_BATCH_K") != nullptr) ? atoi(getenv("WARPGRID_BATCH_K")) : 0;
                    int draft_k_batch = is_df2 ? std::min(model_.draft_k, std::max(batch_k, 1)) : batch_k;
                    if (is_df2 && B > 1) {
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
                            int vk = select_vcap_verify_k(B, batch_k, eff_rem, model_.max_batch_tokens, confs, draft_k_batch, max_seq_pos, model_.tp_size);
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
                    } else {
                        int max_non_df2_k = 0;
                        for (int b = 0; b < B; ++b) {
                            auto& r = active[dec_indices[b]];
                            if (is_df2 && r->temperature > 0.0f) {
                                model_.draft_tokens(r->last_tok, r->pos, draft_k_batch, drafts[b], r->slot_id,
                                                    &h_sel_params[b], h_batch_q + (size_t)b * draft_k_batch);
                            } else if (is_df2) {
                                model_.draft_tokens(r->last_tok, r->pos, draft_k_batch, drafts[b], r->slot_id,
                                                    nullptr, h_batch_q + (size_t)b * draft_k_batch);
                            } else {
                                int got = try_draft_tokens_compat(model_, r->last_tok, r->pos, draft_k_batch, drafts[b], r->slot_id);
                                if (got < 0) got = 0;
                                if (got > draft_k_batch) got = draft_k_batch;
                                for (int j = got; j < draft_k_batch; ++j) drafts[b][j] = r->last_tok;
                                if (got > max_non_df2_k) max_non_df2_k = got;
                            }
                        }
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
                                batch_k = select_vcap_verify_k(B, draft_k_batch, eff_rem, model_.max_batch_tokens, confs, draft_k_batch, max_seq_pos);
                            }
                            L = batch_k + 1;
                        }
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
                    int common_pages = use_inplace_cache ? 0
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
                    for (int b = B - 1; b >= 0; --b) {
                        auto& r = active[dec_indices[b]];
                        int acc = 0;
                        int32_t next_tok = 0;
                        if (!any_stochastic) {
                            for (int j = 0; j < batch_k; ++j) {
                                if (verify_out[b * L + j] == drafts[b][j]) ++acc;
                                else break;
                            }
                            next_tok = verify_out[b * L + acc];
                        } else {
                            acc = batch_sr[b].accepted;
                            next_tok = batch_sr[b].next_token;
                        }
                        int rem_b = r->max_tokens - r->generated;
                        int emitted = std::min(acc + 1, std::max(1, rem_b));
                        r->spec_steps.fetch_add(1, std::memory_order_relaxed);
                        r->spec_drafted.fetch_add(batch_k, std::memory_order_relaxed);
                        r->spec_accepted.fetch_add(acc, std::memory_order_relaxed);
                        if (!model_.dflash2_dir.empty()) r->used_dflash2.store(true, std::memory_order_relaxed);
                        if (emitted < L) {
                            rb_lens[rb_n] = emitted;
                            rb_slots[rb_n] = r->slot_id;
                            ++rb_n;
                        }
                        if (use_inplace_cache && (r->images.empty() || !r->cache_keys.empty())) {
                            slot_inplace_toks[r->slot_id].insert(
                                slot_inplace_toks[r->slot_id].end(),
                                verify_in + b * L,
                                verify_in + b * L + emitted);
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
                            r->dry_tracker.on_token(drafts[b][j]);
                            r->push_token(drafts[b][j]);
                            r->generated++;
                            if (tok_.is_stop_token(drafts[b][j])) done = true;
                        }
                        if (!done && r->generated < r->max_tokens) {
                            r->last_tok = next_tok;
                            r->think_tracker.on_token(r->last_tok);
                            r->dry_tracker.on_token(r->last_tok);
                            r->push_token(r->last_tok);
                            r->generated++;
                            if (tok_.is_stop_token(r->last_tok)) done = true;
                        }
                        r->pos += emitted;
                        publish_slot(r);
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
                    continue;
                    }
                }
            }

            // 4. Parallel continuous-batching decode step across ALL ready-to-decode sequences!
            // When prefilling slots are interleaved, run up to 4 decode steps per chunk so newly
            // finished cache-hit requests emit their first visible token immediately and stream smoothly.
            int decode_burst = (any_prefilling && (active.size() - dec_indices.size()) <= 1) ? 4 : 1;
            for (int step = 0; step < decode_burst; ++step) {
                std::vector<size_t> batch_idx;
                batch_idx.reserve(active.size());
                for (size_t i = 0; i < active.size(); ++i) {
                    if (active[i]->prefill_done) batch_idx.push_back(i);
                }
                for (int k = (int)batch_idx.size() - 1; k >= 0; --k) {
                    auto& r = active[batch_idx[k]];
                    if (!ensure_blocks(r->slot_id, r->pos + 1)) {
                        r->mark_done("KV cache block pool exhausted");
                        release_slot(r->slot_id, false);
                        active.erase(active.begin() + (ptrdiff_t)batch_idx[k]);
                        batch_idx.erase(batch_idx.begin() + k);
                        for (size_t m = (size_t)k; m < batch_idx.size(); ++m) batch_idx[m]--;
                    }
                }
                if (batch_idx.empty()) break;
                int B = (int)batch_idx.size();
                std::vector<int32_t> h_toks(B), h_slots(B), h_pos(B), h_out(B);
                std::vector<uint8_t> keep_ds(B, 0);
                bool any_stochastic = false;
                for (int b = 0; b < B; ++b) {
                    auto& r = active[batch_idx[b]];
                    keep_ds[b] = (r->dspark_ready && r->slot_id < model_.max_dspark_slots() && model_.draft_k > 0 &&
                                  B <= model_.max_batch_tokens &&
                                  slot_dspark_valid[r->slot_id] && slot_dspark_written[r->slot_id] == r->pos) ? 1 : 0;
                    if (!keep_ds[b]) {
                        r->dspark_ready = false;
                        slot_dspark_valid[r->slot_id] = false;
                    }
                    if (r->temperature > 0.0f || r->think_tracker.end_message_bias() > 0.0f || r->dry_tracker.is_armed()) any_stochastic = true;
                    h_toks[b] = r->last_tok;
                    h_slots[b] = r->slot_id;
                    h_pos[b] = r->pos;
                }
                int min_pos = h_pos[0];
                for (int b = 1; b < B; ++b) min_pos = std::min(min_pos, h_pos[b]);
                int common_pages = use_inplace_cache ? 0
                    : compute_common_prefix_pages(slot_blocks, h_slots.data(), B, min_pos, model_.cfg.rel_extent);
                model_.set_common_prefix_pages(common_pages);
                if (!any_stochastic) {
                    model_.forward_batch_decode_greedy(h_toks.data(), h_slots.data(), h_pos.data(), B, h_out.data());
                } else if constexpr (requires(ModelT& m,
                                              const int32_t* t, const int32_t* s, const int32_t* p, int n,
                                              const float* temps, const float* top_ps, std::mt19937* const* rngs,
                                              const ThinkingBudgetTracker* const* thinks, int32_t* out,
                                              const int* top_ks, const float* min_ps,
                                              const DryRepetitionTracker* const* drys) {
                    m.forward_batch_decode_sampled(t, s, p, n, temps, top_ps, rngs, thinks, out, top_ks, min_ps, drys);
                }) {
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
                    model_.forward_batch_decode_logits(h_toks.data(), h_slots.data(), h_pos.data(), B, verify_logits);
                    const size_t V = (size_t)model_.cfg.unpadded_vocab_size;
                    std::vector<std::pair<int32_t, float>> dry_pens;
                    for (int b = 0; b < B; ++b) {
                        auto& r = active[batch_idx[b]];
                        float tb = r->think_tracker.end_message_bias();
                        int32_t btok = (tb > 0.0f) ? r->think_tracker.end_message_id : -1;
                        const std::vector<std::pair<int32_t, float>>* dp = nullptr;
                        if (r->dry_tracker.is_armed()) {
                            r->dry_tracker.compute_penalties(nullptr, 0, dry_pens);
                            if (!dry_pens.empty()) dp = &dry_pens;
                        }
                        h_out[b] = sample_token(verify_logits.data() + (size_t)b * V,
                                                model_.cfg.unpadded_vocab_size,
                                                r->temperature, r->top_p, r->rng,
                                                model_.cfg.final_logit_softcapping,
                                                btok, tb, r->top_k, r->min_p, dp);
                    }
                }
                for (int b = 0; b < B; ++b) {
                    if (keep_ds[b]) {
                        model_.commit_dspark_context(1, h_pos[b], h_slots[b], b);
                        slot_dspark_written[h_slots[b]] = h_pos[b] + 1;
                    }
                }

                for (int b = B - 1; b >= 0; --b) {
                    size_t ai = batch_idx[b];
                    auto& r = active[ai];
                    if (use_inplace_cache && (r->images.empty() || !r->cache_keys.empty())) {
                        slot_inplace_toks[r->slot_id].push_back(h_toks[b]);
                    }
                    if (r->cancelled) {
                        r->mark_done();
                        release_slot(r->slot_id);
                        active.erase(active.begin() + (ptrdiff_t)ai);
                        continue;
                    }
                    r->last_tok = h_out[b];
                    r->think_tracker.on_token(r->last_tok);
                    r->dry_tracker.on_token(r->last_tok);
                    r->pos += 1;
                    r->generated += 1;
                    r->push_token(r->last_tok);
                    publish_slot(r);
                    if (tok_.is_stop_token(r->last_tok) || r->generated >= r->max_tokens) {
                        r->mark_done();
                        release_slot(r->slot_id);
                        active.erase(active.begin() + (ptrdiff_t)ai);
                    }
                }
            }
        }
        // Wake any remaining waiting HTTP client threads immediately on shutdown.
        for (auto& r : active) {
            r->mark_done("server shutting down");
        }
        active.clear();
        {
            std::lock_guard<std::mutex> lk(sched_mu_);
            while (!pending_.empty()) {
                pending_.front()->mark_done("server shutting down");
                pending_.pop_front();
            }
        }
    }

    enum class ParseMode { None, Header, Thinking, Content, ToolJson };

    void handle_chat(int fd, const json::Value& req) {
        bool stream = req.contains("stream") && req["stream"].as_bool(false);
        auto st = std::make_shared<RequestState>();
        st->max_tokens = req.contains("max_tokens") ? req["max_tokens"].as_int(512)
                       : (req.contains("max_completion_tokens") ? req["max_completion_tokens"].as_int(512) : 512);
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
        st->t_start = std::chrono::steady_clock::now();
        st->start_unix_ns = now_unix_ns();

        if (!extract_and_preprocess_images(req, st->images)) {
            metrics_.on_request_error();
            send_json(fd, 400, "{\"error\":\"invalid or unsupported image_url (base64 data:image/... URLs only)\"}");
            return;
        }
        if (!st->images.empty() && !model_.has_vision()) {
            metrics_.on_request_error();
            send_json(fd, 400, "{\"error\":\"loaded model checkpoint has no vision encoder\"}");
            return;
        }
        std::vector<int> img_counts;
        img_counts.reserve(st->images.size());
        for (const auto& img : st->images) img_counts.push_back(img.num_tokens());
        st->prompt_ids = tok_.encode_chat(req, img_counts.empty() ? nullptr : &img_counts);
        st->think_tracker.configure(
            tok_.thinking_id, tok_.thinking_end_id, tok_.end_message_id,
            tok_.prompt_opens_thinking(st->prompt_ids));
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
                metrics_.on_request_error();
                send_json(fd, 400, "{\"error\":\"image placeholder token count mismatch\"}");
                return;
            }
            std::vector<uint64_t> img_hashes;
            img_hashes.reserve(st->images.size());
            for (const auto& img : st->images) img_hashes.push_back(img.content_hash);
            st->cache_keys = build_multimodal_cache_keys(st->prompt_ids, tok_.image_token_id, img_counts, img_hashes);
        } else {
            st->cache_keys.reserve(st->prompt_ids.size());
            for (int32_t t : st->prompt_ids) st->cache_keys.push_back(static_cast<int64_t>(t));
        }
        int prompt_len = (int)st->prompt_ids.size();
        // Identify message-turn boundary (end of system/history before the final user message)
        // so single-snapshot low-mem mode and persistent SSD prefix cache share long documents across queries!
        if (st->shared_checkpoint_pos == 0 && prompt_len > 4 * kKvBlockSize) {
            int seen_end = 0;
            for (int idx = prompt_len - 1; idx >= 0; --idx) {
                if (st->prompt_ids[idx] == tok_.end_message_id) {
                    ++seen_end;
                    if (seen_end == 2) {
                        int aligned = ((idx + 1) / kKvBlockSize) * kKvBlockSize;
                        if (aligned >= 4 * kKvBlockSize && aligned < prompt_len) {
                            st->shared_checkpoint_pos = aligned;
                        }
                        break;
                    }
                }
            }
        }

        int clamped_max_tokens = clamp_max_tokens(prompt_len, st->max_tokens, model_.max_seq_len);
        if (clamped_max_tokens <= 0) {
            metrics_.on_request_error();
            fprintf(stderr, "[warpgrid] req_error 400 prompt=%d exceeds max_seq_len=%d\n",
                    prompt_len, model_.max_seq_len);
            send_json(fd, 400, format_context_length_exceeded_error_json(prompt_len, model_.max_seq_len));
            return;
        }
        st->req_id = next_req_id_.fetch_add(1, std::memory_order_relaxed);
        st->max_tokens = clamped_max_tokens;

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
                    send_json(fd, 400,
                              SessionLoopAnalyzer::format_context_error_json(
                                  session_loop_res.tier, session_loop_res.repeats, session_loop_res.detail),
                              extra_hdr);
                    return;
                }
                std::string notice = (loop_action_ == LoopAction::CompactHint)
                    ? ("[warpgrid] Loop detected (" + session_loop_res.detail + "). Compacting context or changing approach is recommended.")
                    : ("[warpgrid] Stopped repetition loop (" + session_loop_res.detail + ").");
                json::Value loop_meta = SessionLoopAnalyzer::make_loop_json(
                    session_loop_res.tier, session_loop_res.repeats, act_str, session_loop_res.detail);
                if (stream) {
                    std::string hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                                      "Cache-Control: no-cache\r\nConnection: close\r\n" + extra_hdr + "\r\n";
                    if (!send_all(fd, hdr)) return;
                    std::string c1 = "{\"id\":\"chatcmpl-warpgrid\",\"object\":\"chat.completion.chunk\",\"model\":"
                        + json::escape_str(served_name_) + ",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":"
                        + json::escape_str(notice) + "},\"finish_reason\":null}]}";
                    send_all(fd, "data: " + c1 + "\n\n");
                    std::string c2 = "{\"id\":\"chatcmpl-warpgrid\",\"object\":\"chat.completion.chunk\",\"model\":"
                        + json::escape_str(served_name_) + ",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}],"
                        + "\"usage\":{\"prompt_tokens\":" + std::to_string(prompt_len)
                        + ",\"completion_tokens\":0,\"total_tokens\":" + std::to_string(prompt_len)
                        + ",\"prompt_tokens_details\":{\"cached_tokens\":0}},\"warpgrid_loop\":" + json::dump(loop_meta) + "}";
                    send_all(fd, "data: " + c2 + "\n\ndata: [DONE]\n\n");
                } else {
                    json::Value msg;
                    msg["role"] = json::Value{json::Value::String, false, 0, "assistant"};
                    msg["content"] = json::Value{json::Value::String, false, 0, notice};
                    json::Value choice;
                    choice["index"] = json::Value{json::Value::Number, false, 0};
                    choice["message"] = std::move(msg);
                    choice["finish_reason"] = json::Value{json::Value::String, false, 0, "stop"};
                    json::Value resp;
                    resp["id"] = json::Value{json::Value::String, false, 0, "chatcmpl-warpgrid"};
                    resp["object"] = json::Value{json::Value::String, false, 0, "chat.completion"};
                    resp["model"] = json::Value{json::Value::String, false, 0, served_name_};
                    resp["choices"].type = json::Value::Array;
                    resp["choices"].arr.push_back(std::move(choice));
                    resp["usage"]["prompt_tokens"] = json::Value{json::Value::Number, false, (double)prompt_len};
                    resp["usage"]["completion_tokens"] = json::Value{json::Value::Number, false, 0.0};
                    resp["usage"]["total_tokens"] = json::Value{json::Value::Number, false, (double)prompt_len};
                    resp["usage"]["prompt_tokens_details"]["cached_tokens"] = json::Value{json::Value::Number, false, 0.0};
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
            std::string hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                              "Cache-Control: no-cache\r\nConnection: close\r\n" + extra_hdr + "\r\n";
            if (!send_all(fd, hdr)) return;
        }

        metrics_.on_enqueue();
        {
            std::lock_guard<std::mutex> lk(sched_mu_);
            pending_.push_back(st);
        }
        sched_cv_.notify_one();

        ParseMode mode = ParseMode::None;
        std::string full_reasoning, full_content, tool_buf, recent_tail;
        std::string pending_reasoning_utf8, pending_content_utf8;
        std::vector<json::Value> tool_calls;
        int completion_tokens = 0;
        std::string finish_reason = "length";
        const json::Value* req_tools = (req.contains("tools") && req["tools"].is_array()) ? &req["tools"] : nullptr;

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

        auto last_write = std::chrono::steady_clock::now();

        auto emit_sse_delta = [&](const std::string& field, const std::string& text) -> bool {
            if (!stream || text.empty()) return true;
            std::string chunk_json = "{\"id\":\"chatcmpl-warpgrid\",\"object\":\"chat.completion.chunk\",\"model\":"
                + json::escape_str(served_name_) + ",\"choices\":[{\"index\":0,\"delta\":{"
                + json::escape_str(field) + ":" + json::escape_str(text) + "},\"finish_reason\":null}]}";
            last_write = std::chrono::steady_clock::now();
            return send_all(fd, "data: " + chunk_json + "\n\n");
        };

        auto flush_pending_utf8 = [&]() -> bool {
            bool ok = true;
            if (!pending_reasoning_utf8.empty()) {
                full_reasoning += pending_reasoning_utf8;
                ok = emit_sse_delta("reasoning", pending_reasoning_utf8) && ok;
                pending_reasoning_utf8.clear();
            }
            if (!pending_content_utf8.empty()) {
                full_content += pending_content_utf8;
                ok = emit_sse_delta("content", pending_content_utf8) && ok;
                pending_content_utf8.clear();
            }
            return ok;
        };

        auto finish_tool_buf = [&]() {
            if (tool_buf.empty()) return;
            try {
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
                if (stream) {
                    json::Value delta_tc = tc;
                    delta_tc["index"] = json::Value{json::Value::Number, false, (double)tool_calls.size()};
                    std::string chunk_json = "{\"id\":\"chatcmpl-warpgrid\",\"object\":\"chat.completion.chunk\",\"model\":"
                        + json::escape_str(served_name_) + ",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":["
                        + json::dump(delta_tc) + "]},\"finish_reason\":null}]}";
                    last_write = std::chrono::steady_clock::now();
                    send_all(fd, "data: " + chunk_json + "\n\n");
                }
                tool_calls.push_back(std::move(tc));
            } catch (...) {
                fprintf(stderr, "[warpgrid] warn: dropped unparseable tool_call (%zu bytes)\n", tool_buf.size());
            }
            tool_buf.clear();
        };

        auto maybe_keepalive = [&]() -> bool {
            auto now = std::chrono::steady_clock::now();
            auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(now - last_write).count();
            if (elapsed_ms < kSseKeepaliveIntervalMs) return true;
            if (is_socket_write_broken(fd)) return false;
            last_write = now;
            if (stream && !send_all(fd, kSseKeepaliveFrame)) return false;
            return true;
        };

        bool client_ok = true;
        bool loop_stopped = false;
        LoopDetection intra_loop_det;
        RepetitionLoopDetector loop_detector;
        double ttft_ms = 0.0;
        bool got_first = false;
        while (client_ok) {
            int32_t tid = -1;
            bool woke = false;
            {
                std::unique_lock<std::mutex> lk(st->mu);
                woke = st->cv.wait_for(lk, std::chrono::milliseconds(kSseKeepaliveIntervalMs),
                                       [&]() { return !st->tokens.empty() || st->finished; });
                if (woke) {
                    if (st->tokens.empty()) break;
                    tid = st->tokens.front();
                    st->tokens.pop_front();
                }
            }
            if (!woke) {
                client_ok = maybe_keepalive();
                continue;
            }
            if (!got_first) {
                got_first = true;
                ttft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - st->t_start).count();
            }
            ++completion_tokens;
            if (tok_.is_stop_token(tid)) {
                client_ok = flush_pending_utf8();
                finish_tool_buf();
                finish_reason = tool_calls.empty() ? "stop" : "tool_calls";
                break;
            }
            if (tok_.uses_think_tags()) {
                if (completion_tokens == 1 && tok_.prompt_opens_thinking(st->prompt_ids)) {
                    set_mode(ParseMode::Thinking);
                }
                if (tid == tok_.thinking_id && tok_.thinking_id >= 0) {
                    client_ok = flush_pending_utf8();
                    set_mode(ParseMode::Thinking);
                    continue;
                } else if (tid == tok_.thinking_end_id && tok_.thinking_end_id >= 0) {
                    client_ok = flush_pending_utf8();
                    set_mode(ParseMode::Content);
                    continue;
                } else if (mode != ParseMode::Thinking && tid == tok_.invoke_tool_id && tok_.invoke_tool_id >= 0) {
                    client_ok = flush_pending_utf8();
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
                        recent_tail = trim_utf8_tail(recent_tail, 256);
                    }
                }
                if (mode == ParseMode::Thinking) {
                    pending_reasoning_utf8 += piece;
                    std::string ready = extract_complete_utf8_prefix(pending_reasoning_utf8);
                    if (!ready.empty()) {
                        full_reasoning += ready;
                        client_ok = emit_sse_delta("reasoning", ready);
                    }
                } else if (mode == ParseMode::Content || mode == ParseMode::None) {
                    pending_content_utf8 += piece;
                    std::string ready = extract_complete_utf8_prefix(pending_content_utf8);
                    if (!ready.empty()) {
                        full_content += ready;
                        client_ok = emit_sse_delta("content", ready);
                    }
                } else if (mode == ParseMode::ToolJson) {
                    tool_buf += piece;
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
                LoopDetection ld = loop_detector.push(tid);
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
        auto record_telemetry = [&](bool cancelled, const std::string& fin_reason) {
            double total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - st->t_start).count();
            double gen_ms = std::max(0.0, total_ms - ttft_ms);
            double gen_tps = (completion_tokens > 1 && gen_ms > 0.0)
                ? ((completion_tokens - 1) * 1000.0 / gen_ms)
                : (total_ms > 0.0 ? (completion_tokens * 1000.0 / total_ms) : 0.0);
            int s_steps = st->spec_steps.load(std::memory_order_relaxed);
            int s_drafted = st->spec_drafted.load(std::memory_order_relaxed);
            int s_accepted = st->spec_accepted.load(std::memory_order_relaxed);
            bool used_df2 = st->used_dflash2.load(std::memory_order_relaxed);
            double mean_a = s_steps > 0 ? (double)(s_accepted + s_steps) / (double)s_steps : 0.0;

            RequestSpan sp;
            sp.req_id = st->req_id;
            sp.request_id = "req-" + std::to_string(st->req_id);
            sp.model = served_name_;
            sp.slot_id = st->slot_id;
            sp.prompt_tokens = prompt_len;
            sp.cached_tokens = st->cached_tokens;
            sp.completion_tokens = completion_tokens;
            sp.ttft_ms = ttft_ms;
            sp.total_ms = total_ms;
            sp.gen_tok_per_sec = gen_tps;
            sp.spec_mean_a = mean_a;
            sp.dflash2_active = used_df2;
            sp.finish_reason = cancelled ? "cancelled" : fin_reason;
            sp.cancelled = cancelled;
            sp.error = st->error;
            sp.start_unix_ns = st->start_unix_ns;
            sp.end_unix_ns = now_unix_ns();

            metrics_.on_request_complete(sp, s_steps, s_drafted, s_accepted);
            otlp_.emit(sp);
            const char* spec_lbl = s_steps > 0 ? (used_df2 ? "df2" : "dspark") : "off";
            fprintf(stderr, "[warpgrid] req slot=%d prompt=%d cached=%d gen=%d ttft=%.1fms tps=%.2f spec=%s(mean_a=%.2f) temp=%.2f finish=%s\n",
                    st->slot_id, prompt_len, st->cached_tokens, completion_tokens, ttft_ms, gen_tps,
                    spec_lbl, mean_a, st->temperature, sp.finish_reason.c_str());
        };

        if (!client_ok) {
            st->cancelled.store(true, std::memory_order_relaxed);
            sched_cv_.notify_one();
            {
                std::unique_lock<std::mutex> lk(st->mu);
                st->cv.wait(lk, [&]() { return st->finished || stop_worker_.load(std::memory_order_relaxed); });
            }
            record_telemetry(true, "cancelled");
            return;
        }
        if (loop_stopped) {
            st->cancelled.store(true, std::memory_order_relaxed);
            sched_cv_.notify_one();
            {
                std::unique_lock<std::mutex> lk(st->mu);
                st->cv.wait(lk, [&]() { return st->finished || stop_worker_.load(std::memory_order_relaxed); });
            }
            tool_buf.clear();
            if (full_content.empty() && tool_calls.empty()) {
                const std::string note = "[warpgrid] stopped a repetition loop; please retry with a simpler step.";
                full_content = note;
                emit_sse_delta("content", note);
            }
            finish_reason = "stop";
        } else {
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
                send_json(fd, 400, SessionLoopAnalyzer::format_context_error_json(tier, intra_loop_det.repeats, det), err_hdr);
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

        if (stream) {
            std::string end_chunk = "{\"id\":\"chatcmpl-warpgrid\",\"object\":\"chat.completion.chunk\",\"model\":"
                + json::escape_str(served_name_) + ",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":"
                + json::escape_str(finish_reason) + "}],\"usage\":{\"prompt_tokens\":"
                + std::to_string(prompt_len) + ",\"completion_tokens\":" + std::to_string(completion_tokens)
                + ",\"total_tokens\":" + std::to_string(prompt_len + completion_tokens)
                + ",\"prompt_tokens_details\":{\"cached_tokens\":" + std::to_string(st->cached_tokens) + "}}"
                + (has_loop_meta ? (",\"warpgrid_loop\":" + json::dump(loop_meta)) : "") + "}";
            send_all(fd, "data: " + end_chunk + "\n\ndata: [DONE]\n\n");
        } else {
            json::Value msg;
            msg["role"] = json::Value{json::Value::String, false, 0, "assistant"};
            msg["content"] = json::Value{json::Value::String, false, 0, full_content};
            if (!full_reasoning.empty()) {
                msg["reasoning"] = json::Value{json::Value::String, false, 0, full_reasoning};
                msg["reasoning_content"] = json::Value{json::Value::String, false, 0, full_reasoning};
            }
            if (!tool_calls.empty()) {
                msg["tool_calls"].type = json::Value::Array;
                msg["tool_calls"].arr = std::move(tool_calls);
            }
            json::Value choice;
            choice["index"] = json::Value{json::Value::Number, false, 0};
            choice["message"] = std::move(msg);
            choice["finish_reason"] = json::Value{json::Value::String, false, 0, finish_reason};

            json::Value resp;
            resp["id"] = json::Value{json::Value::String, false, 0, "chatcmpl-warpgrid"};
            resp["object"] = json::Value{json::Value::String, false, 0, "chat.completion"};
            resp["model"] = json::Value{json::Value::String, false, 0, served_name_};
            resp["choices"].type = json::Value::Array;
            resp["choices"].arr.push_back(std::move(choice));
            resp["usage"]["prompt_tokens"] = json::Value{json::Value::Number, false, (double)prompt_len};
            resp["usage"]["completion_tokens"] = json::Value{json::Value::Number, false, (double)completion_tokens};
            resp["usage"]["total_tokens"] = json::Value{json::Value::Number, false, (double)(prompt_len + completion_tokens)};
            resp["usage"]["prompt_tokens_details"]["cached_tokens"] = json::Value{json::Value::Number, false, (double)st->cached_tokens};
            if (has_loop_meta) {
                resp["warpgrid_loop"] = std::move(loop_meta);
            }
            send_json(fd, 200, json::dump(resp), loop_hdr);
        }
    }

    static std::string get_http_header_value(std::string_view hdrs, std::string_view name) {
        size_t pos = 0;
        while (pos < hdrs.size()) {
            size_t eol = hdrs.find("\r\n", pos);
            if (eol == std::string_view::npos) eol = hdrs.size();
            std::string_view line = hdrs.substr(pos, eol - pos);
            size_t colon = line.find(':');
            if (colon != std::string_view::npos && colon > 0) {
                std::string_view hname = line.substr(0, colon);
                if (hname.size() == name.size()) {
                    bool match = true;
                    for (size_t i = 0; i < hname.size(); ++i) {
                        if (std::tolower((unsigned char)hname[i]) != std::tolower((unsigned char)name[i])) {
                            match = false;
                            break;
                        }
                    }
                    if (match) {
                        std::string_view val = line.substr(colon + 1);
                        while (!val.empty() && (val.front() == ' ' || val.front() == '\t')) val.remove_prefix(1);
                        while (!val.empty() && (val.back() == ' ' || val.back() == '\t')) val.remove_suffix(1);
                        return std::string(val);
                    }
                }
            }
            pos = eol + 2;
        }
        return "";
    }

    static bool has_http_header(std::string_view hdrs, std::string_view name) {
        return !get_http_header_value(hdrs, name).empty();
    }

    // Strict validation for dashboard control plane endpoints (read and mutating):
    // - When api_key_ is empty: enforces direct loopback peer, rejects proxy forwarding headers,
    //   validates loopback Host header (blocks DNS rebinding), and strictly parses Origin.
    // - When api_key_ is configured: Bearer auth has already passed; allows configured
    //   --dashboard-cors-origin (never wildcard "*" on mutating endpoints), loopback Origin,
    //   or authenticated same-origin requests matching the request Host header.
    bool validate_control_origin_and_host(int fd, std::string_view hdrs, bool is_mutating, std::string& err_out) const {
        std::string host_hdr = get_http_header_value(hdrs, "Host");
        std::string origin = get_http_header_value(hdrs, "Origin");

        if (api_key_.empty()) {
            if (!is_loopback_connection(fd) ||
                has_http_header(hdrs, "X-Forwarded-For") ||
                has_http_header(hdrs, "Forwarded")) {
                err_out = "Control plane requires direct loopback without proxy forwarding when --api-key is not configured";
                return false;
            }
            if (!is_loopback_host_header(host_hdr)) {
                err_out = "Control plane requires a loopback Host header (localhost, 127.0.0.1, or [::1]) when --api-key is not configured";
                return false;
            }
        }

        if (!origin.empty()) {
            std::string scheme, orig_host;
            int orig_port = 0;
            if (!parse_origin_strict(origin, scheme, orig_host, orig_port)) {
                err_out = "Malformed Origin header rejected";
                return false;
            }
            bool origin_ok = false;
            if (!dashboard_cors_origin_.empty()) {
                if (dashboard_cors_origin_ == "*") {
                    // Wildcard "*" is never allowed on mutating control endpoints or unauthenticated control plane.
                    if (!is_mutating && !api_key_.empty()) origin_ok = true;
                } else if (origin == dashboard_cors_origin_) {
                    origin_ok = true;
                }
            }
            if (!origin_ok && is_loopback_host(orig_host)) {
                origin_ok = true;
            }
            if (!origin_ok && !api_key_.empty() && origin_matches_host_header(origin, host_hdr)) {
                origin_ok = true;
            }
            if (!origin_ok) {
                err_out = "Cross-origin control plane request rejected";
                return false;
            }
        }
        return true;
    }

    void reap_finished_clients_locked() {
        auto it = client_threads_.begin();
        while (it != client_threads_.end()) {
            if (it->done && it->done->load(std::memory_order_acquire)) {
                if (it->th.joinable()) it->th.join();
                it = client_threads_.erase(it);
            } else {
                ++it;
            }
        }
    }

    void register_client_fd(int fd) {
        std::lock_guard<std::mutex> lk(client_threads_mu_);
        active_client_fds_.push_back(fd);
    }

    void unregister_client_fd(int fd) {
        std::lock_guard<std::mutex> lk(client_threads_mu_);
        active_client_fds_.erase(
            std::remove(active_client_fds_.begin(), active_client_fds_.end(), fd),
            active_client_fds_.end());
    }

    void handle_client(int fd, std::shared_ptr<std::atomic<bool>> done_flag) {
        // fd is pre-registered in active_client_fds_ under client_threads_mu_ before
        // this thread is spawned so cleanup_runtime_threads() can never miss it.
        active_clients_.fetch_add(1, std::memory_order_relaxed);
        bool fd_closed = false;
        auto close_client_fd = [&]() {
            if (!fd_closed) {
                fd_closed = true;
                unregister_client_fd(fd);
                wg_close_socket(fd);
            }
        };
        struct ClientGuard {
            std::atomic<int>& count;
            std::shared_ptr<std::atomic<bool>>& done;
            std::function<void()> cleanup_fd;
            ~ClientGuard() {
                cleanup_fd();
                count.fetch_sub(1, std::memory_order_release);
                if (done) done->store(true, std::memory_order_release);
            }
        };
        ClientGuard guard{active_clients_, done_flag, close_client_fd};
        std::string buf;
        char tmp[4096];
        size_t header_end = std::string::npos;
        size_t content_len = 0;
        std::string method, path;

        while (true) {
            ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
            if (n <= 0) break;
            buf.append(tmp, (size_t)n);
            if (header_end == std::string::npos) {
                header_end = buf.find("\r\n\r\n");
                if (header_end != std::string::npos) {
                    std::string_view hdrs(buf.data(), header_end);
                    std::string_view req_line = hdrs.substr(0, hdrs.find("\r\n"));
                    bool valid_req_line = parse_request_line(req_line, method, path);
                    if (!api_key_.empty()) {
                        bool is_pub = valid_req_line &&
                            (is_public_endpoint(method, path) ||
                             is_dashboard_public_path(method, path, dashboard_enabled_));
                        if (!is_pub && !is_request_authorized(hdrs, api_key_)) {
                            send_unauthorized(fd, dashboard_cors_headers(path));
                            close_client_fd();
                            return;
                        }
                    }
                    content_len = parse_content_length(hdrs);
                }
            }
            if (header_end != std::string::npos && buf.size() >= header_end + 4 + content_len) break;
        }
        if (header_end == std::string::npos) { close_client_fd(); return; }

        std::string_view hdrs(buf.data(), header_end);
        std::string body = buf.substr(header_end + 4, content_len);

        const std::string cors = dashboard_cors_headers(path);
        if (dashboard_enabled_ && !dashboard_cors_origin_.empty() && method == "OPTIONS" &&
            (path == "/status" || path == "/metrics" || path == "/health" || path == "/v1/models" ||
             path == "/api/models/local" || path == "/api/config" || path == "/api/control/launch")) {
            if (path == "/api/control/launch" && dashboard_cors_origin_ == "*") {
                send_json(fd, 403, "{\"error\":\"Wildcard CORS origin '*' is not allowed on /api/control/launch\"}");
            } else {
                send_text(fd, 204, "text/plain", "", cors);
            }
        } else if (dashboard_enabled_ && method == "GET" && (path == "/dashboard" || path == "/")) {
            send_text(fd, 200, "text/html; charset=utf-8", kDashboardHtml);
        } else if (dashboard_enabled_ && method == "GET" && path == "/api/models/local") {
            std::string sec_err;
            if (!validate_control_origin_and_host(fd, hdrs, false, sec_err)) {
                send_json(fd, 403, "{\"error\":" + json::escape_str(sec_err) + "}", cors);
                close_client_fd();
                return;
            }
            auto scanned = scan_local_models(models_dir_, current_model_path_);
            send_json(fd, 200, local_models_to_json(models_dir_, scanned), cors);
        } else if (dashboard_enabled_ && method == "GET" && path == "/api/config") {
            std::string sec_err;
            if (!validate_control_origin_and_host(fd, hdrs, false, sec_err)) {
                send_json(fd, 403, "{\"error\":" + json::escape_str(sec_err) + "}", cors);
                close_client_fd();
                return;
            }
            HardwareSnapshot hw = cached_hardware_;
            uint64_t model_size = compute_model_size_bytes(current_model_path_);
            std::string fam_guess = "GGUF";
            std::error_code ec;
            if (!current_model_path_.empty()) {
                if (std::filesystem::is_regular_file(current_model_path_, ec) && !ec) {
                    fam_guess = guess_model_family(current_model_path_, "gguf");
                } else if (std::filesystem::is_directory(current_model_path_, ec) && !ec) {
                    fam_guess = guess_model_family(current_model_path_, "safetensors");
                }
            }
            HardwareAutoConfig rec = compute_recommended_config(hw, model_size, fam_guess);
            send_json(fd, 200, control_config_to_json(current_cfg_.mode, current_model_path_, hw, rec, current_cfg_), cors);
        } else if (dashboard_enabled_ && method == "POST" && path == "/api/control/launch") {
            // (a) Content-Type must start with application/json
            std::string ct = get_http_header_value(hdrs, "Content-Type");
            std::string ct_lower = ct;
            for (char& c : ct_lower) c = (char)std::tolower((unsigned char)c);
            if (ct_lower.rfind("application/json", 0) != 0) {
                send_json(fd, 415, "{\"error\":\"Unsupported Media Type: Content-Type must start with application/json\"}", cors);
                close_client_fd();
                return;
            }

            // (b) Custom non-safelisted header X-WarpGrid-Control: 1 required
            std::string ctrl_hdr = get_http_header_value(hdrs, "X-WarpGrid-Control");
            if (ctrl_hdr != "1") {
                send_json(fd, 403, "{\"error\":\"Missing or invalid X-WarpGrid-Control header\"}", cors);
                close_client_fd();
                return;
            }

            // (c) Strict Origin + Host + loopback/auth validation
            std::string sec_err;
            if (!validate_control_origin_and_host(fd, hdrs, true, sec_err)) {
                send_json(fd, 403, "{\"error\":" + json::escape_str(sec_err) + "}", cors);
                close_client_fd();
                return;
            }

            // (d) Relaunch handler wired check
            if (!on_relaunch_request_) {
                send_json(fd, 501, "{\"error\":\"Control plane relaunch not implemented on this backend\"}", cors);
                close_client_fd();
                return;
            }

            // (e) Relaunch concurrency / duplicate check
            bool expected_relaunch = false;
            if (!relaunch_pending_.compare_exchange_strong(expected_relaunch, true)) {
                send_json(fd, 409, "{\"error\":\"A relaunch request is already in progress\"}", cors);
                close_client_fd();
                return;
            }

            std::string req_model_path;
            HardwareAutoConfig req_cfg;
            std::string parse_err;
            if (!parse_launch_request_json(body, req_model_path, req_cfg, parse_err)) {
                relaunch_pending_.store(false);
                send_json(fd, 400, "{\"error\":" + json::escape_str(parse_err) + "}", cors);
                close_client_fd();
                return;
            }

            // (f) ssd_cache_dir restriction: split comma-separated list and validate every entry individually
            if (!req_cfg.ssd_cache_dir.empty()) {
                std::filesystem::path safe_ssd_root = std::filesystem::path(models_dir_) / ".warpgrid-ssd-cache";
                std::string validated_ssd;
                std::string ssd_err;
                if (!validate_ssd_cache_spec_allowlist(
                        req_cfg.ssd_cache_dir, current_cfg_.ssd_cache_dir, safe_ssd_root, validated_ssd, ssd_err)) {
                    relaunch_pending_.store(false);
                    send_json(fd, 403, "{\"error\":" + json::escape_str(ssd_err) + "}", cors);
                    close_client_fd();
                    return;
                }
                req_cfg.ssd_cache_dir = std::move(validated_ssd);
            }

            auto scanned = scan_local_models(models_dir_, current_model_path_);
            std::error_code ec;
            auto canon_req = std::filesystem::weakly_canonical(req_model_path, ec);
            if (ec || canon_req.empty()) {
                relaunch_pending_.store(false);
                send_json(fd, 400, "{\"error\":\"invalid model_path\"}", cors);
                close_client_fd();
                return;
            }
            const LocalModelEntry* found = nullptr;
            for (const auto& m : scanned) {
                std::error_code ec_m;
                auto canon_m = std::filesystem::weakly_canonical(m.path, ec_m);
                if (!ec_m && canon_m == canon_req) {
                    found = &m;
                    break;
                }
            }
            if (!found) {
                relaunch_pending_.store(false);
                send_json(fd, 403, "{\"error\":\"model_path not allowed: must be in scanned models_dir allowlist\"}", cors);
                close_client_fd();
                return;
            }

            HardwareAutoConfig launch_cfg;
            if (req_cfg.mode == "expert") {
                launch_cfg = req_cfg;
            } else {
                launch_cfg = compute_recommended_config(cached_hardware_, found->size_bytes, found->family_guess);
                if (req_cfg.max_seq_len > 0) {
                    launch_cfg.max_seq_len = req_cfg.max_seq_len;
                }
                if (req_cfg.kv_type_explicit && !req_cfg.kv_type.empty()) {
                    launch_cfg.kv_type = req_cfg.kv_type;
                }
            }
#if !defined(WARPGRID_VULKAN)
            if (launch_cfg.use_vulkan || !launch_cfg.vulkan_devices.empty() || !launch_cfg.vulkan_device.empty()) {
                relaunch_pending_.store(false);
                send_json(fd, 400, "{\"error\":\"Vulkan backend is not compiled into this binary\"}", cors);
                close_client_fd();
                return;
            }
#endif
            std::vector<std::string> launch_argv = build_launch_argv(
                exe_path_, canon_req.string(), launch_cfg, port_, dashboard_enabled_, models_dir_, "", preserve_opts_);

            std::string resp = "{\"status\":\"switching\",\"mode\":" + json::escape_str(launch_cfg.mode) +
                               ",\"model\":" + json::escape_str(canon_req.string()) + ",\"argv\":[";
            for (size_t i = 0; i < launch_argv.size(); ++i) {
                if (i > 0) resp += ",";
                resp += json::escape_str(launch_argv[i]);
            }
            resp += "]}";
            send_json(fd, 202, resp, cors);
            // Flush & close client socket BEFORE triggering relaunch shutdown so the 202 response
            // is fully delivered and no detached thread or UAF is needed.
            close_client_fd();

            if (on_relaunch_request_) {
                fprintf(stderr, "[warpgrid-ctrl] Relaunch requested via dashboard: model=%s mode=%s\n",
                        canon_req.string().c_str(), launch_cfg.mode.c_str());
                on_relaunch_request_(launch_argv);
            }
            return;
        } else if (method == "GET" && path == "/health") {
            send_json(fd, 200, format_health_json(), cors);
        } else if (method == "GET" && path == "/status") {
            send_json(fd, 200, metrics_.format_status_json(), cors);
        } else if (method == "GET" && path == "/metrics") {
            send_text(fd, 200, "text/plain; version=0.0.4; charset=utf-8", metrics_.format_prometheus(), cors);
        } else if (method == "GET" && path == "/v1/models") {
            send_json(fd, 200, "{\"object\":\"list\",\"data\":[{\"id\":" + json::escape_str(served_name_) + ",\"object\":\"model\"}]}", cors);
        } else if (method == "POST" && path == "/v1/chat/completions") {
            try {
                auto req = json::parse(body);
                handle_chat(fd, req);
            } catch (const std::exception& e) {
                metrics_.on_request_error();
                fprintf(stderr, "[warpgrid] req_error 400 %s\n", e.what());
                send_json(fd, 400, std::string("{\"error\":") + json::escape_str(e.what()) + "}");
            }
        } else {
            send_json(fd, 404, "{\"error\":\"not found\"}");
        }
        close_client_fd();
    }

public:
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
                 int default_top_k = kDefaultTopK)
        : model_(m),
          tok_(t),
          served_name_(std::move(name)),
          port_(port),
          api_key_(std::move(api_key)),
          default_temp_(default_temp),
          default_top_p_(default_top_p),
          default_top_k_(std::max(0, default_top_k)),
          default_min_p_(clamp_finite_float(default_min_p, 0.0f, 1.0f, kDefaultMinP)),
          default_dry_multiplier_(clamp_finite_float(default_dry_multiplier, 0.0f, 100.0f, kDefaultDryMultiplier)),
          default_dry_base_(clamp_finite_float(default_dry_base, 1.0f, 10.0f, kDefaultDryBase)),
          default_dry_allowed_length_(std::min(64, std::max(1, default_dry_allowed_length))),
          default_dry_penalty_last_n_(std::min(8192, std::max(0, default_dry_penalty_last_n))),
          default_thinking_budget_(std::max(0, default_thinking_budget)),
          verbose_(verbose),
          loop_stop_(loop_stop),
          loop_action_(loop_action),
          loop_nudge_(loop_nudge),
          loop_tool_threshold_(std::max(2, loop_tool_threshold)),
          dashboard_enabled_(dashboard_enabled),
          dashboard_cors_origin_(std::move(dashboard_cors_origin)),
          dry_breaker_table_(t.build_dry_breaker_table()),
          metrics_(served_name_,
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
                   m.max_slots, m.max_seq_len, !m.dflash2_dir.empty(),
                   parse_http_url(otlp_endpoint).valid, warpgrid_version()),
          otlp_(otlp_endpoint) {}

    ~OpenAIServer() {
        stop();
#if !defined(_WIN32)
        if (wake_pipe_[0] >= 0) { ::close(wake_pipe_[0]); wake_pipe_[0] = -1; }
        if (wake_pipe_[1] >= 0) { ::close(wake_pipe_[1]); wake_pipe_[1] = -1; }
#endif
    }

    void set_control_plane(std::string models_dir, std::string current_model_path, std::string exe_path,
                           const HardwareAutoConfig& cur_cfg,
                           const ControlLaunchPreserveOpts& preserve_opts = {}) {
        models_dir_ = std::move(models_dir);
        current_model_path_ = std::move(current_model_path);
        exe_path_ = std::move(exe_path);
        current_cfg_ = cur_cfg;
        preserve_opts_ = preserve_opts;
    }

    void set_on_relaunch_request(std::function<void(const std::vector<std::string>&)> cb) {
        on_relaunch_request_ = std::move(cb);
    }

    void reset_relaunch_pending() {
        relaunch_pending_.store(false, std::memory_order_relaxed);
    }

    // Non-blocking shutdown signal safe to call from inside a client handler callback
    // (no detached thread, no wait on client threads).
    void request_stop() {
        stop_server_.store(true, std::memory_order_release);
#if !defined(_WIN32)
        if (wake_pipe_[1] >= 0) {
            char b = 1;
            ssize_t wr = ::write(wake_pipe_[1], &b, 1);
            (void)wr;
        }
#endif
    }

    void cleanup_runtime_threads() {
        std::lock_guard<std::mutex> cleanup_lk(cleanup_mu_);
        int sfd = server_fd_.exchange(-1);
        if (sfd >= 0) {
            ::shutdown(sfd, WG_SHUT_RDWR);
            wg_close_socket(sfd);
        }
        // Hold sched_mu_ while setting stop_worker_ to prevent lost wakeup on sched_cv_.
        {
            std::lock_guard<std::mutex> lk(sched_mu_);
            stop_worker_.store(true, std::memory_order_release);
        }
        sched_cv_.notify_all();
        if (worker_.joinable() && worker_.get_id() != std::this_thread::get_id()) {
            worker_.join();
        }
        // Unblock any client threads waiting in recv()/send() and join all client threads
        // before returning so no client thread can outlive OpenAIServer.
        std::vector<ClientThreadSlot> to_join;
        {
            std::lock_guard<std::mutex> lk(client_threads_mu_);
            for (int cfd : active_client_fds_) {
                ::shutdown(cfd, WG_SHUT_RDWR);
            }
            to_join.swap(client_threads_);
        }
        const auto self_id = std::this_thread::get_id();
        for (auto& slot : to_join) {
            if (slot.th.joinable()) {
                if (slot.th.get_id() != self_id) {
                    slot.th.join();
                } else {
                    slot.th.detach();
                }
            }
        }
    }

    void stop() {
        request_stop();
        // If run() is active on another thread, wait for its RunExitGuard to finish
        // closing sockets and joining worker_ + all client_threads_ (avoids concurrent join).
        {
            std::unique_lock<std::mutex> lk(stop_mu_);
            if (run_active_ && run_thread_id_ != std::this_thread::get_id()) {
                run_done_cv_.wait(lk, [this]() { return !run_active_; });
                return;
            }
        }
        cleanup_runtime_threads();
    }

    void set_prefill_scout(const PrefillScoutConfig& cfg) {
        prefill_scout_.configure(cfg);
    }

    void run() {
        {
            std::lock_guard<std::mutex> lk(stop_mu_);
            run_active_ = true;
            run_thread_id_ = std::this_thread::get_id();
        }
        struct RunExitGuard {
            OpenAIServer* self;
            ~RunExitGuard() {
                self->cleanup_runtime_threads();
                {
                    std::lock_guard<std::mutex> lk(self->stop_mu_);
                    self->run_active_ = false;
                }
                self->run_done_cv_.notify_all();
            }
        } run_guard{this};

        std::signal(SIGPIPE, SIG_IGN);
        metrics_.set_runtime_profile(collect_runtime_profile(model_)); // once, before serving
        cached_hardware_ = probe_hardware_snapshot();
        worker_ = std::thread(&OpenAIServer::worker_loop, this);
        int sfd = ::socket(AF_INET, SOCK_STREAM, 0);
        int opt = 1;
        ::setsockopt(sfd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
#if defined(FD_CLOEXEC)
        fcntl(sfd, F_SETFD, FD_CLOEXEC);
#endif
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_addr.s_addr = INADDR_ANY;
        addr.sin_port = htons((uint16_t)port_);
        if (::bind(sfd, (sockaddr*)&addr, sizeof(addr)) < 0) {
            throw std::runtime_error("bind failed on port " + std::to_string(port_));
        }
        ::listen(sfd, 128);
        fprintf(stderr, "[warpgrid] Listening on 0.0.0.0:%d (version: %s, model: %s, max_slots=%d, continuous batching ON, auth=%s, dashboard=%s, default_temp=%.2f, default_top_p=%.2f, default_top_k=%d, default_min_p=%.2f, dry=%.2f/%.2f/%d/%d, verbose=%s, loop_stop=%s(%s,nudge=%s,thresh=%d), thinking_budget=%d)\n",
                port_, warpgrid_version(), served_name_.c_str(), model_.max_slots, api_key_.empty() ? "OFF" : "ON",
                dashboard_enabled_ ? "ON (/dashboard)" : "OFF",
                default_temp_, default_top_p_, default_top_k_, default_min_p_,
                default_dry_multiplier_, default_dry_base_, default_dry_allowed_length_, default_dry_penalty_last_n_,
                verbose_ ? "ON" : "OFF", loop_stop_ ? "ON" : "OFF",
                loop_action_name(loop_action_), loop_nudge_ ? "ON" : "OFF", loop_tool_threshold_,
                default_thinking_budget_);
        fflush(stderr);
        server_fd_.store(sfd, std::memory_order_relaxed);

#if !defined(_WIN32)
        if (::pipe(wake_pipe_) == 0) {
#if defined(FD_CLOEXEC)
            fcntl(wake_pipe_[0], F_SETFD, FD_CLOEXEC);
            fcntl(wake_pipe_[1], F_SETFD, FD_CLOEXEC);
#endif
            int fl0 = fcntl(wake_pipe_[0], F_GETFL, 0);
            fcntl(wake_pipe_[0], F_SETFL, fl0 | O_NONBLOCK);
            int fl1 = fcntl(wake_pipe_[1], F_GETFL, 0);
            fcntl(wake_pipe_[1], F_SETFL, fl1 | O_NONBLOCK);
        }
        pollfd pfd[2];
        pfd[0].fd = sfd;
        pfd[0].events = POLLIN;
        pfd[1].fd = wake_pipe_[0];
        pfd[1].events = POLLIN;
        while (!stop_server_.load(std::memory_order_relaxed)) {
            int pr = ::poll(pfd, (wake_pipe_[0] >= 0 ? 2 : 1), 500);
            if (pr < 0) {
                if (errno == EINTR) continue;
                break;
            }
            if (stop_server_.load(std::memory_order_relaxed)) break;
            if (wake_pipe_[0] >= 0 && (pfd[1].revents & POLLIN)) break;
            if (!(pfd[0].revents & POLLIN)) continue;

            int cfd = ::accept(sfd, nullptr, nullptr);
            if (cfd < 0) continue;
#if defined(FD_CLOEXEC)
            fcntl(cfd, F_SETFD, FD_CLOEXEC);
#endif
#ifdef SO_NOSIGPIPE
            int nosig = 1;
            ::setsockopt(cfd, SOL_SOCKET, SO_NOSIGPIPE, &nosig, sizeof(nosig));
#endif
            auto done_flag = std::make_shared<std::atomic<bool>>(false);
            {
                std::lock_guard<std::mutex> lk(client_threads_mu_);
                reap_finished_clients_locked();
                active_client_fds_.push_back(cfd);
                try {
                    client_threads_.push_back(ClientThreadSlot{
                        std::thread(&OpenAIServer::handle_client, this, cfd, done_flag),
                        done_flag
                    });
                } catch (...) {
                    active_client_fds_.pop_back();
                    wg_close_socket(cfd);
                    continue;
                }
            }
        }
#else
        {
            // Keep listening socket non-blocking on Win32 so accept() can never block
            // indefinitely after select() if a client aborts before accept() or during stop().
            u_long nb = 1;
            ioctlsocket((SOCKET)sfd, FIONBIO, &nb);
        }
        while (!stop_server_.load(std::memory_order_relaxed)) {
            fd_set rfds;
            FD_ZERO(&rfds);
            FD_SET((SOCKET)sfd, &rfds);
            timeval tv{0, 50000};
            int sel = ::select(0, &rfds, nullptr, nullptr, &tv);
            if (sel <= 0) continue;
            if (stop_server_.load(std::memory_order_relaxed)) break;
            int cfd = (int)::accept((SOCKET)sfd, nullptr, nullptr);
            if (cfd < 0) continue;
            {
                // Accepted sockets inherit FIONBIO on Winsock; restore blocking mode for client I/O.
                u_long blocking = 0;
                ioctlsocket((SOCKET)cfd, FIONBIO, &blocking);
            }
            auto done_flag = std::make_shared<std::atomic<bool>>(false);
            {
                std::lock_guard<std::mutex> lk(client_threads_mu_);
                reap_finished_clients_locked();
                active_client_fds_.push_back(cfd);
                try {
                    client_threads_.push_back(ClientThreadSlot{
                        std::thread(&OpenAIServer::handle_client, this, cfd, done_flag),
                        done_flag
                    });
                } catch (...) {
                    active_client_fds_.pop_back();
                    wg_close_socket(cfd);
                    continue;
                }
            }
        }
#endif
        // RunExitGuard closes listening socket and joins worker + all client threads before run() returns.
    }
};

} // namespace ink
