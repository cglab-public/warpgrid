#pragma once
#include "elastic_decode.hpp"
#include "model_backend.hpp"
#include "models/dory2/config.hpp"
#include "runtime_profile.hpp"
#include <cstdint>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace ink {

class Dory2Model : public ModelBackend {
public:
    Dory2Config cfg;
    int tp_size = 1;
    int tp_rank = 0;
    int max_chunk = 512;
    int default_loops_override = 0;
    int kv_mode_override = -1;
    bool kv_fp8 = false;
    bool self_spec = false;
    double model_load_s = 0.0;

    Dory2Model();
    ~Dory2Model() override;

    std::string arch_name() const override { return "dory2"; }
    int default_num_loops() const override { return default_loops_override > 0 ? default_loops_override : cfg.n_recurrent_loops; }
    int max_num_loops() const override { return cfg.n_recurrent_loops; }
    void set_slot_num_loops(int slot_id, int num_loops) override;

    void load(const std::string& model_path, int max_seq = 262144, int max_chunk = 512, int n_slots = 4) override;
    void fill_runtime_profile(RuntimeProfile& p) const;
    void reset_cache(int slot_id = 0) override;
    void set_slot_block_table(int slot_id, const int32_t* blocks, int num_blocks) override;
    void save_boundary_snapshot(int slot_id, int snap_id) override;
    void restore_boundary_snapshot(int slot_id, int snap_id) override;
    void rollback_conv_states(int accepted_len, int slot_id = 0) override;
    int max_dspark_slots() const override { return (self_spec && draft_k > 0) ? max_slots : 0; }
    bool spec_seed_history(int, const int32_t*, int) { return self_spec && draft_k > 0; }
    int try_draft_tokens(int32_t anchor_tok, int anchor_pos, int num_draft, int32_t* h_out_drafts,
                         int slot_id = 0, const void* = nullptr, void* = nullptr) {
        return draft_tokens_adaptive(anchor_tok, anchor_pos, num_draft, h_out_drafts, slot_id);
    }
    void draft_tokens(int32_t anchor_tok, int anchor_pos, int num_draft, int32_t* h_out_drafts, int slot_id = 0) override {
        (void)draft_tokens_adaptive(anchor_tok, anchor_pos, num_draft, h_out_drafts, slot_id);
    }
    void draft_tokens(int32_t anchor_tok, int anchor_pos, int num_draft, int32_t* h_out_drafts, int slot_id, const void*, void*) {
        (void)draft_tokens_adaptive(anchor_tok, anchor_pos, num_draft, h_out_drafts, slot_id);
    }
    int draft_tokens_adaptive(int32_t anchor_tok, int anchor_pos, int max_draft, int32_t* h_out_drafts, int slot_id = 0) override;
    void forward_verify_greedy(const int32_t* h_tokens, int T, int start_pos, int32_t* h_out_tokens) override {
        forward_verify_greedy(h_tokens, T, start_pos, h_out_tokens, 0);
    }
    void forward_verify_greedy(const int32_t* h_tokens, int T, int start_pos, int32_t* h_out_tokens, int slot_id);
    using ModelBackend::forward_verify_sampled;
    SpecVerifyResult forward_verify_sampled(
        const int32_t* h_tokens, int T, int start_pos,
        float temperature, float top_p, std::mt19937& rng,
        const ThinkingBudgetTracker* think_tracker = nullptr, int top_k = 0,
        const std::vector<std::vector<std::pair<double, int32_t>>>* draft_q = nullptr,
        float min_p = 0.0f, const DryRepetitionTracker* dry_tracker = nullptr,
        int slot_id = 0);

    int32_t forward_and_greedy(const int32_t* h_tokens, int T, int start_pos, int slot_id = 0) override;
    void forward_logits(const int32_t* h_tokens, int T, int start_pos, std::vector<float>& h_logits, int slot_id = 0) override;
    void forward_batch_decode_greedy(
        const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
        int B, int32_t* h_out_tokens) override;
    void forward_batch_decode_logits(
        const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
        int B, std::vector<float>& h_logits_flat);
    void forward_batch_decode_sampled(
        const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions, int B,
        const float* temps, const float* top_ps, std::mt19937* const* rngs,
        const ThinkingBudgetTracker* const* think_trackers, int32_t* h_out_tokens,
        const int* top_ks = nullptr, const float* min_ps = nullptr,
        const DryRepetitionTracker* const* dry_trackers = nullptr);

    bool supports_ragged_prefill() const { return false; }
    bool ssd_cache_enabled() const { return false; }
    bool ssd_only_snapshots() const { return false; }
    bool snapshots_include_dspark() const { return false; }
    int inplace_prefix_max_truncate() const { return 0; }
    int dspark_swa_window() const { return 0; }
    int dspark_kv_capacity() const { return 0; }
    int prefill_mega_chunk_size() const { return max_chunk; }
    int effective_batch_draft_k(int, int, bool = false) const { return 0; }
    ElasticDecodePolicy elastic_decode_policy() const {
        return elastic_policy_for(ElasticModelFamily::NemoChonk, false, false);
    }
    void set_common_prefix_pages(int) {}
    void set_next_forward_is_prefill(bool) {}
    void set_prefill_tail_remaining(int) {}
    template <typename... Args> bool export_prefix_to_ssd(Args&&...) { return false; }
    template <typename... Args> bool import_prefix_from_ssd(Args&&...) { return false; }
    template <typename... Args> void forward_ragged_prefill_greedy(Args&&...) {}
    template <typename... Args> void rollback_conv_states_batch(Args&&...) {}
    using ModelBackend::draft_tokens_batch;
    using ModelBackend::forward_batch_decode_sampled;
    using ModelBackend::forward_batch_verify_sampled;
    template <typename... Args> void draft_tokens_batch(Args&&...) {}
    template <typename... Args> void forward_batch_verify_sampled(Args&&...) {}

    struct Impl;
    std::unique_ptr<Impl> impl;
};

}
