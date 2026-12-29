#pragma once
#include "elastic_decode.hpp"
#include "model_backend.hpp"
#include "models/inkling/config.hpp"
#include "prefix_cache.hpp"
#include "runtime_profile.hpp"
#include "hicache_policy.hpp"
#include "safetensors.hpp"
#include "sampling.hpp"
#include "ssd_prefix_cache.hpp"
#include "vision_preprocess.hpp"
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace ink {

struct ColdMoeMetrics;

class Inkling2Model : public ModelBackend {
public:
    struct Impl;

    InklingConfig cfg;
    SafetensorsFile st;

    int tp_size = 1;
    int tp_rank = 0;
    std::string tp_master;
    bool head_nvfp4 = false;
    bool draft_nvfp4 = false;
    bool dense_nvfp4 = false;
    bool moe_nvfp4 = false;
    bool local_kv_fp8 = false;
    bool kv_int4 = false;
    bool kv_int2 = false;
    bool low_mem = false;
    bool spec_ngram = false;
    bool disable_vision = false;
    bool hybrid_moe = false;
    bool no_hybrid_moe = false;
    bool max_slots_explicit = false;
    bool max_chunk_explicit = false;
    double vram_budget_gb = 0.0;
    double hicache_ram_gb = -1.0;
    std::string ssd_cache_dir;
    double ssd_cache_gb = 8.0;
    SsdPrefixCacheStore ssd_cache;
    double kv_budget_gb = 0.0;
    int prefill_topk = 0;
    int prefill_exact_tail = 64;
    int prefill_tail_remaining = 0;

    void set_prefill_tail_remaining(int rem) { prefill_tail_remaining = rem > 0 ? rem : 0; }
    bool next_forward_is_prefill = false;
    void set_next_forward_is_prefill(bool pf) { next_forward_is_prefill = pf; }

    Inkling2Model();
    ~Inkling2Model() override;
    Inkling2Model(const Inkling2Model&) = delete;
    Inkling2Model& operator=(const Inkling2Model&) = delete;

    std::string arch_name() const override { return "inkling2"; }
    void load(const std::string& model_dir, int max_seq = 32768, int max_chunk = 512, int n_slots = 8) override;
    void reset_cache(int slot_id = 0) override;
    void save_prefill_snapshot(int slot_id) override;
    void restore_prefill_snapshot(int slot_id) override;
    void save_boundary_snapshot(int slot_id, int snap_id) override;
    void restore_boundary_snapshot(int slot_id, int snap_id) override;
    void set_slot_block_table(int slot_id, const int32_t* blocks, int num_blocks) override;

    int32_t forward_and_greedy(const int32_t* h_tokens, int T, int start_pos, int slot_id = 0) override;

    void forward_batch_decode_greedy(
        const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
        int B, int32_t* h_out_tokens) override;

    void forward_batch_decode_logits(
        const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
        int B, std::vector<float>& h_logits);

    bool supports_ragged_prefill() const { return false; }
    void set_common_prefix_pages(int) {}
    bool ssd_cache_enabled() const { return ssd_cache.enabled(); }
    void fill_cold_moe_metrics(ColdMoeMetrics& cm) const override;
    uint64_t compute_model_fingerprint(const std::string& model_dir) const;
    bool export_prefix_to_ssd(int slot_id, const std::vector<int64_t>& tokens,
                              int num_blocks, const std::vector<int32_t>& phys_blocks, int snap_id);
    bool import_prefix_from_ssd(const std::vector<int64_t>& prompt_tokens,
                                RadixPrefixCache& pcache, PrefixMatch& out_match);

    void forward_ragged_prefill_greedy(
        const int32_t* h_tokens, const int32_t* h_tok_slots, const int32_t* h_tok_pos,
        const int32_t* h_slots, const int32_t* h_offsets,
        int B, int total_T, int32_t* h_out_tokens,
        const float* = nullptr, const float* = nullptr,
        const int* = nullptr, std::mt19937* const* = nullptr,
        const float* = nullptr);

    using ModelBackend::forward_batch_verify_sampled;
    using ModelBackend::draft_tokens;
    using ModelBackend::draft_tokens_batch;

    void forward_verify_greedy(const int32_t* h_tokens, int T, int start_pos, int32_t* h_out_tokens) override;

    void forward_verify_logits(const int32_t* h_tokens, int T, int start_pos, std::vector<float>& h_logits);

    SpecVerifyResult forward_verify_sampled(
        const int32_t* h_tokens, int T, int start_pos,
        float temp, float top_p, std::mt19937& rng,
        const std::vector<std::vector<std::pair<double, int32_t>>>* draft_dists = nullptr,
        int slot_id = 0, int top_k = 0) override {
        (void)slot_id;
        return forward_verify_sampled(
            h_tokens, T, start_pos, temp, top_p, rng,
            static_cast<const ThinkingBudgetTracker*>(nullptr),
            top_k, draft_dists, 0.0f, nullptr);
    }

    SpecVerifyResult forward_verify_sampled(
        const int32_t* h_tokens, int T, int start_pos,
        float temp, float top_p, std::mt19937& rng,
        const ThinkingBudgetTracker* think_tracker,
        int top_k = 0,
        const std::vector<std::vector<std::pair<double, int32_t>>>* draft_dists = nullptr,
        float min_p = 0.0f,
        const DryRepetitionTracker* dry_tracker = nullptr);

    void forward_batch_verify_greedy(
        const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
        int B, int L, int32_t* h_out_tokens) override;

    void forward_batch_verify_logits(
        const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
        int B, int L, std::vector<float>& h_logits);

    void forward_batch_verify_sampled(
        const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
        int B, int L,
        const float* temps, const float* top_ps,
        std::mt19937* const* rngs,
        const ThinkingBudgetTracker* const* think_trackers,
        SpecVerifyResult* h_out_results,
        const int* top_ks = nullptr,
        const std::vector<std::vector<std::pair<double, int32_t>>>* const* draft_dists = nullptr,
        const float* min_ps = nullptr,
        const DryRepetitionTracker* const* dry_trackers = nullptr);

    void rollback_conv_states(int accepted_len, int slot_id = 0) override;
    void rollback_conv_states_batch(const int32_t* h_accepted_lens, const int32_t* h_slot_ids, int B) {
        for (int b = 0; b < B; ++b) rollback_conv_states(h_accepted_lens[b], h_slot_ids[b]);
    }

    int dspark_swa_window() const { return !dflash2_dir.empty() ? 2048 : 0; }
    void commit_dspark_context(int count, int start_pos, int slot_id = 0, int aux_tok_offset = 0) override;
    void commit_dspark_context_batch(const int32_t* counts, const int32_t* start_pos,
                                     const int32_t* slot_ids, const int32_t* aux_tok_offsets, int B) override {
        for (int b = 0; b < B; ++b) commit_dspark_context(counts[b], start_pos[b], slot_ids[b], aux_tok_offsets[b]);
    }

    int max_dspark_slots() const override;
    bool spec_seed_history(int slot_id, const int32_t* tokens, int n);
    int try_draft_tokens(int32_t anchor_tok, int anchor_pos, int num_draft, int32_t* h_out_drafts, int slot_id = 0);
    ElasticDecodePolicy elastic_decode_policy() const {
        return elastic_policy_for(ElasticModelFamily::Inkling2Mini, !dflash2_dir.empty());
    }
    int effective_batch_draft_k(int batch_size, int requested_k, bool any_stochastic = false) const {
        if (max_dspark_slots() <= 0 || draft_k <= 0) return 0;
        return elastic_batch_draft_k(
            elastic_decode_policy(), batch_size, requested_k, any_stochastic, max_batch_tokens);
    }

    void draft_tokens(int32_t anchor_tok, int anchor_pos, int num_draft, int32_t* h_out_drafts, int slot_id = 0) override {
        draft_tokens(anchor_tok, anchor_pos, num_draft, h_out_drafts, slot_id, nullptr, nullptr);
    }
    void draft_tokens(int32_t anchor_tok, int anchor_pos, int num_draft, int32_t* h_out_drafts, int slot_id,
                      const DFlash2SelectParams* sel_params, DraftTokenDist* h_out_q = nullptr);

    void draft_tokens_batch(
        const int32_t* h_anchor_toks, const int32_t* h_anchor_pos,
        const int32_t* h_slot_ids, int B, int num_draft,
        int32_t* h_out_drafts) override {
        draft_tokens_batch(h_anchor_toks, h_anchor_pos, h_slot_ids, B, num_draft, h_out_drafts, nullptr, nullptr);
    }
    void draft_tokens_batch(
        const int32_t* h_anchor_toks, const int32_t* h_anchor_pos,
        const int32_t* h_slot_ids, int B, int num_draft,
        int32_t* h_out_drafts,
        const DFlash2SelectParams* h_sel_params,
        DraftTokenDist* h_out_q = nullptr);

    void forward_logits(const int32_t* h_tokens, int T, int start_pos, std::vector<float>& h_logits, int slot_id = 0) override;

    void reset_profile() override;
    void print_profile() const override;
    void enable_imatrix_capture(bool enable) override;
    void save_imatrix(const std::string& path) const override;
    void run_tp_worker_loop() {}
    void shutdown_tp_workers() {}
    bool has_vision() const override;
    void fill_runtime_profile(RuntimeProfile& p) const;
    void prepare_slot_vision(int slot_id, const std::vector<PreprocessedImage>& images,
                             const std::vector<int32_t>& prompt_ids, int32_t image_token_id) override;
    void clear_slot_vision(int slot_id) override;

private:
    std::unique_ptr<Impl> impl_;
};

}
