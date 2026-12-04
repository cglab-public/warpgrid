#pragma once
#include "../qwen4_config.hpp"
#include "../prefix_cache.hpp"
#include "../safetensors.hpp"
#include "../sampling.hpp"
#include <cstdint>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace ink {

class Qwen4Model {
public:
    struct Impl;

    Qwen4Config cfg;
    SafetensorsFile st;

    int max_slots = 4;
    int max_seq_len = 32768;
    int max_batch_tokens = 512;
    int num_kv_blocks = 0;
    int num_snapshots = 0;
    int draft_k = 0;
    int tp_size = 1;
    int tp_rank = 0;
    std::string tp_master = "127.0.0.1:29500";
    std::string dflash2_dir;
    bool use_cuda_graph = false;
    bool profile_stages = false;
    bool fast_fp8 = false;
    bool batch_spec_enabled = false;
    bool low_mem = false;
    bool hybrid_moe = false;
    bool no_hybrid_moe = false;
    double vram_budget_gb = 0.0;

    struct DFlash2Stub {
        bool loaded = false;
    } df2;

    Qwen4Model();
    ~Qwen4Model();
    Qwen4Model(const Qwen4Model&) = delete;
    Qwen4Model& operator=(const Qwen4Model&) = delete;

    void load(const std::string& model_dir, int max_seq = 32768, int max_chunk = 512, int n_slots = 4);
    void reset_cache(int slot_id = 0);
    void reset_slot(int slot_id = 0) { reset_cache(slot_id); }

    int32_t forward_and_greedy(const int32_t* h_tokens, int T, int start_pos, int slot_id = 0);
    void forward_logits(const int32_t* h_tokens, int T, int start_pos, std::vector<float>& h_logits, int slot_id = 0);

    void forward_batch_decode_greedy(const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
                                     int B, int32_t* h_out_tokens);
    void forward_batch_decode_logits(const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
                                     int B, std::vector<float>& h_logits_flat);

    void forward_batch_greedy(const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
                              int B, int32_t* h_out_tokens) {
        forward_batch_decode_greedy(h_tokens, h_slots, h_positions, B, h_out_tokens);
    }
    void forward_batch_logits(const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
                              int B, std::vector<float>& h_logits_flat) {
        forward_batch_decode_logits(h_tokens, h_slots, h_positions, B, h_logits_flat);
    }

    bool has_vision() const { return false; }
    bool ssd_cache_enabled() const { return false; }
    bool supports_ragged_prefill() const { return false; }
    int  max_dspark_slots() const { return 0; }
    bool nvme_ple_enabled() const;
    bool cold_moe_enabled() const;
    int  cold_moe_pool_slots() const;

    template <typename... Args> void clear_slot_vision(Args&&...) {}
    template <typename... Args> void prepare_slot_vision(Args&&...) {}
    void set_slot_block_table(int, const int32_t*, int) {}
    void set_common_prefix_pages(int) {}
    void save_boundary_snapshot(int, int) {}
    void restore_boundary_snapshot(int, int) {}
    template <typename... Args> bool export_prefix_to_ssd(Args&&...) { return false; }
    template <typename... Args> bool import_prefix_from_ssd(Args&&...) { return false; }
    template <typename... Args> void commit_dspark_context(Args&&...) {}
    template <typename... Args> void commit_dspark_context_batch(Args&&...) {}
    template <typename... Args> void draft_tokens(Args&&...) {}
    template <typename... Args> void draft_tokens_batch(Args&&...) {}
    template <typename... Args> void forward_verify_greedy(Args&&...) {}
    template <typename... Args> void forward_batch_verify_greedy(Args&&...) {}
    SpecVerifyResult forward_verify_sampled(
        const int32_t*, int, int, float, float, std::mt19937&,
        const ThinkingBudgetTracker* = nullptr, int = 0,
        const std::vector<std::vector<std::pair<double, int32_t>>>* = nullptr,
        float = 0.0f, const DryRepetitionTracker* = nullptr, int = 0) {
        return {};
    }
    void forward_batch_verify_sampled(
        const int32_t*, const int32_t*, const int32_t*, int, int,
        const float*, const float*, std::mt19937* const*,
        const ThinkingBudgetTracker* const*, SpecVerifyResult*,
        const int* = nullptr,
        const std::vector<std::vector<std::pair<double, int32_t>>>* const* = nullptr,
        const float* = nullptr,
        const DryRepetitionTracker* const* = nullptr) {}
    template <typename... Args> void rollback_conv_states(Args&&...) {}
    template <typename... Args> void rollback_conv_states_batch(Args&&...) {}
    template <typename... Args> void forward_ragged_prefill_greedy(Args&&...) {}

    void reset_profile();
    void print_profile();
    void run_tp_worker_loop() {}
    void shutdown_tp_workers() {}

private:
    std::unique_ptr<Impl> impl_;
};

} // namespace ink
