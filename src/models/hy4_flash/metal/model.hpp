#pragma once
#include "elastic_decode.hpp"
#include "model_backend.hpp"
#include "models/hy4_flash/batch_plan.hpp"
#include "models/hy4_flash/config.hpp"
#include "models/hy4_flash/dfly_config.hpp"
#include "models/hy4_flash/metal/load_checks.hpp"
#include "runtime_profile.hpp"
#include <algorithm>
#include <cstdint>
#include <functional>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace ink {

/** Sampling parameters of one slot in a packed speculative verify. */
struct Hy4FlashRowSampler {
    float temperature = 0.0f;
    float top_p = 1.0f;
    int top_k = 0;
    float min_p = 0.0f;
    std::mt19937* rng = nullptr;
    const std::vector<std::vector<std::pair<double, int32_t>>>* q_dists = nullptr;
    const ThinkingBudgetTracker* think_tracker = nullptr;
    const DryRepetitionTracker* dry_tracker = nullptr;
};

/**
 * Metal 4.0 single-device engine for HYV4FlashForConditionalGeneration in FITQ 2.0, with DFly2.1 drafting and vision.
 * The Engram tables stay in the memory-mapped checkpoint and are read by the CPU; all other weights are GPU resident.
 */
class Hy4FlashModel : public ModelBackend {
public:
    Hy4FlashConfig cfg;
    Hy4FlashDFlyConfig dfly_cfg;
    int tp_size = 1;
    int tp_rank = 0;
    std::string tp_master;
    int max_chunk = 1024;
    bool kv_fp8 = true;
    std::string ssd_cache_dir;
    double ssd_cache_gb = 8.0;
    std::string model_dir_;

    Hy4FlashModel();
    ~Hy4FlashModel() override;

    std::string arch_name() const override { return "hy_v4_flash"; }
    void load(const std::string& model_path, int max_seq = 32768, int max_chunk_in = 1024, int n_slots = 1) override;
    void reset_cache(int slot_id = 0) override;
    void run_tp_worker_loop() {}
    void shutdown_tp_workers() {}
    void abort_tp() {}

    /** Returns true when DFly2.1 speculative drafting is enabled and loaded. */
    bool dfly_active() const noexcept;
    int max_dspark_slots() const override { return dfly_active() ? max_slots : 0; }

    bool has_vision() const override;
    int vision_patch_size() const noexcept { return 16; }
    int vision_merge_size() const noexcept { return 2; }
    /** Decodes and preprocesses the images of a chat request. Returns false when one cannot be used. */
    bool preprocess_images(const json::Value& request, std::vector<PreprocessedImage>& images) const;
    void prepare_slot_vision(int slot_id, const std::vector<PreprocessedImage>& images,
                             const std::vector<int32_t>& prompt_ids, int32_t image_token_id) override;
    void prepare_slot_mrope(int slot_id, const std::vector<PreprocessedImage>& images,
                            const std::vector<int32_t>& prompt_ids, int32_t image_token_id);
    void clear_slot_vision(int slot_id) override;
    /** Runs the vision tower on one image and returns its `[tokens, hidden]` embeddings as BF16 bits. */
    std::vector<uint16_t> encode_image(const PreprocessedImage& image);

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

    bool ssd_cache_enabled() const noexcept { return !ssd_cache_dir.empty(); }
    bool supports_slot_state_spill() const override;
    uint64_t slot_state_fingerprint() const override;
    bool export_slot_state(int slot_id, int valid_len, std::vector<uint8_t>& out) override;
    bool import_slot_state(int slot_id, int valid_len, const std::vector<uint8_t>& in) override;
    void fill_runtime_profile(RuntimeProfile& p) const;
    bool ssd_only_snapshots() const noexcept { return false; }
    bool snapshots_include_dspark() const noexcept { return false; }
    bool supports_ragged_prefill() const noexcept { return false; }
    int inplace_prefix_max_truncate() const noexcept {
        return cfg.inplace_max_truncate_for(max_seq_len, max_chunk);
    }
    int dspark_swa_window() const noexcept { return 0; }
    int dspark_kv_capacity() const noexcept { return 0; }
    int prefill_mega_chunk_size() const noexcept { return max_chunk; }
    /** Returns the most prompt tokens the server reads between two decode steps while another slot writes. */
    int prefill_tokens_while_decoding() const noexcept { return std::min(max_chunk, 1024); }
    void set_common_prefix_pages(int) {}
    void set_next_forward_is_prefill(bool) {}
    void set_prefill_tail_remaining(int) {}
    bool spec_seed_history(int, const int32_t*, int) { return false; }
    void spec_seed_history(int, const std::vector<int32_t>&) {}
    int effective_batch_draft_k(int B, int k, bool = false) const noexcept {
        return dfly_active() ? hy4_metal::batch_draft_k(B, std::min(k, draft_k)) : 0;
    }
    bool drafts_all_slots_together() const noexcept { return dfly_active(); }
    ElasticDecodePolicy elastic_decode_policy() const {
        ElasticDecodePolicy p = elastic_policy_for(ElasticModelFamily::DeepSeekV41, false, false);
        p.max_solo_k = std::max(p.max_solo_k, draft_k);
        p.initial_solo_k = std::max(1, draft_k);
        p.max_batch_k_c2 = std::max(p.max_batch_k_c2, draft_k);
        p.max_batch_k_c4 = std::max(p.max_batch_k_c4, draft_k);
        p.allow_pause_to_zero = false;
        return p;
    }
    template <typename... Args> bool export_prefix_to_ssd(Args&&...) { return false; }
    template <typename... Args> bool import_prefix_from_ssd(Args&&...) { return false; }
    template <typename... Args> void forward_ragged_prefill_greedy(Args&&...) {}
    template <typename... Args> void rollback_conv_states_batch(Args&&...) {}
    using ModelBackend::draft_tokens;
    using ModelBackend::draft_tokens_batch;
    using ModelBackend::forward_batch_decode_sampled;
    using ModelBackend::forward_batch_verify_sampled;
    using ModelBackend::forward_verify_greedy;
    using ModelBackend::forward_verify_sampled;
    void draft_tokens(
        int32_t anchor_tok, int anchor_pos, int k, int32_t* h_out_drafts, int slot_id = 0) override;
    void draft_tokens(
        int32_t anchor_tok, int anchor_pos, int k, int32_t* h_out_drafts, int slot_id,
        const DFlash2SelectParams* sel_params, DraftTokenDist* h_out_q);
    void draft_tokens_batch(
        const int32_t* h_anchors, const int32_t* h_positions, const int32_t* h_slots,
        int B, int k, int32_t* h_out_drafts,
        const DFlash2SelectParams* sel_params = nullptr,
        DraftTokenDist* h_out_q = nullptr);
    void forward_verify_greedy(
        const int32_t* h_tokens, int T, int start_pos, int32_t* h_out_tokens) override;
    void forward_verify_greedy(
        const int32_t* h_tokens, int T, int start_pos, int32_t* h_out_tokens, int slot_id);
    void rollback_kv_cache(int committed_seq_len, int accepted_idx, int slot_id = 0);
    SpecVerifyResult forward_verify_sampled(
        const int32_t* h_tokens, int T, int start_pos, float temperature, float top_p,
        std::mt19937& rng, const ThinkingBudgetTracker* think_tracker,
        int top_k = 0, const std::vector<std::vector<std::pair<double, int32_t>>>* q_dists = nullptr,
        float min_p = 0.0f, const DryRepetitionTracker* dry_tracker = nullptr, int slot_id = 0);
    void forward_batch_verify_greedy(
        const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
        int B, int L, int32_t* h_out_tokens) override;
    void forward_batch_verify_ragged_greedy(
        const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
        const int32_t* h_lens, int B, int32_t* h_out_tokens) override;
    void forward_batch_verify_sampled(
        const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
        int B, int L,
        const float* temps, const float* top_ps, std::mt19937* const* rngs,
        const ThinkingBudgetTracker* const* think_trackers, SpecVerifyResult* h_out_results,
        const int* top_ks = nullptr,
        const std::vector<std::vector<std::pair<double, int32_t>>>* const* q_dists = nullptr,
        const float* min_ps = nullptr,
        const DryRepetitionTracker* const* dry_trackers = nullptr);

    /** Receives the BF16 hyper-connection streams `[rows, hc, hidden]` after each decoder layer of every pass. */
    using LayerSink = std::function<void(int layer, int rows, const uint16_t* streams)>;
    void set_layer_sink(LayerSink sink);
    /** Returns the `[rows, experts per token]` expert ids that the last MoE layer to run chose. Valid inside a layer sink. */
    std::vector<int32_t> routed_experts(int rows) const;

    void reset_profile() override;
    void print_profile() const override;

private:
    struct Impl;
    std::unique_ptr<Impl> impl;

    template <typename F>
    void for_each_row_group(
        const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
        const int32_t* h_lens, int B, F&& f);
    void check_batch_args(
        const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
        const int32_t* h_lens, int B) const;
    void prefill(const int32_t* h_tokens, int T, int start_pos, int slot_id);
};

}
