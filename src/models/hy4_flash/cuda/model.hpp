#pragma once
#include "cuda/kernels_fitq.cuh"
#include "ds_tp_comm.hpp"
#include "elastic_decode.hpp"
#include "fitq2_format.hpp"
#include "fitq2_loader.hpp"
#include "model_backend.hpp"
#include "models/hy4_flash/batch_plan.hpp"
#include "models/hy4_flash/config.hpp"
#include "models/hy4_flash/cuda/device_arena.hpp"
#include "models/hy4_flash/cuda/fitq2_banks.hpp"
#include "models/hy4_flash/cuda/limits.hpp"
#include "models/hy4_flash/cuda/shared_attention.hpp"
#include "models/hy4_flash/dfly_config.hpp"
#include "models/hy4_flash/dfly_reference.hpp"
#include "models/hy4_flash/reference.hpp"
#include "models/hy4_flash/vision.hpp"
#include "runtime_profile.hpp"
#include "safetensors.hpp"
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <memory>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

namespace ink {

namespace hy4_cuda {
struct VisionTower;
}

/** Encoded images kept for later requests that send the same image again. */
inline constexpr size_t kHy4CachedImages = 16u;

/** Largest number of `(row, expert)` pairs the MoE dedup tables hold. */
inline constexpr int kHy4MoeDedupPairs = 256;

/** Unified linear weight supporting BF16, compressed-tensors FP8_B128, and FITQ 2.0. */
struct Hy4FlashLinearWeight {
    __nv_bfloat16* bf16 = nullptr;

    uint8_t* fp8_w = nullptr;
    __nv_bfloat16* fp8_scale = nullptr;
    int fp8_block_r = 128;
    int fp8_block_c = 128;

    uint32_t* fitq2_streams = nullptr;
    uint8_t* fitq2_u8 = nullptr;
    uint16_t* fitq2_srow = nullptr;
    uint32_t* fitq2_in_signs = nullptr;
    uint32_t* fitq2_out_signs = nullptr;
    uint32_t fitq2_code_idx = 0u;
    uint32_t fitq2_rot_in = 1u;
    uint32_t fitq2_rot_out = 1u;
    float fitq2_unit = 0.0f;
    float fitq2_centre = 0.0f;

    int rows = 0;
    int cols = 0;

    bool is_valid() const noexcept {
        return bf16 != nullptr || is_fp8_b128() || is_fitq2_packed() || is_fitq2_plain8();
    }
    bool is_fp8_b128() const noexcept { return fp8_w != nullptr && fp8_scale != nullptr; }
    bool is_fitq2_packed() const noexcept { return fitq2_streams != nullptr && fitq2_srow != nullptr; }
    bool is_fitq2_plain8() const noexcept { return fitq2_u8 != nullptr && fitq2_srow != nullptr; }
};

/** iHC (`hc=4`) pre/post gating weights for one decoder sub-block. */
struct Hy4FlashHCWeights {
    float* hc_fn = nullptr;
    float* hc_scale = nullptr;
    float* hc_base = nullptr;
};

/** Engram multi-head hash-table and projection weights for one Engram layer. */
struct Hy4FlashEngramLayerWeights {
    bool present = false;
    int layer_id_one_based = 0;
    int head_start = 0;
    int head_end = 0;
    int64_t vocab_start = 0;
    int64_t vocab_end = 0;
    int local_heads = 0;
    int head_dim = 96;
    bool fp8_table = false;
    bool host_mapped = false;

    void* table_ptr = nullptr;
    void* table_dev_ptr = nullptr;
    __nv_bfloat16* table_scale_dev = nullptr;
    void* table_scale_host = nullptr;
    const uint8_t* int4_rows = nullptr;
    const uint16_t* int4_scales = nullptr;

    __nv_bfloat16* lookup_norm_w = nullptr;
    __nv_bfloat16* proj_w = nullptr;
    __nv_bfloat16* proj_b = nullptr;
    __nv_bfloat16* key_norm_w = nullptr;
    __nv_bfloat16* query_norm_w = nullptr;
    __nv_bfloat16* unified_pre_gamma = nullptr;
    __nv_bfloat16* hc_scales = nullptr;

    std::vector<int64_t> primes;
    std::vector<int64_t> offsets;
    std::vector<int64_t> multipliers;
};

/** Weights for one physical routed expert when stored in BF16 or FITQ 2.0. */
struct Hy4FlashExpertWeights {
    Hy4FlashLinearWeight gate_proj;
    Hy4FlashLinearWeight up_proj;
    Hy4FlashLinearWeight down_proj;
};

/** Weights for one Hy4.1-flash decoder layer. */
struct Hy4FlashLayerWeights {
    bool is_swa = false;
    bool is_dense = false;
    int num_heads = 32;
    int local_heads = 32;
    int head_start = 0;

    Hy4FlashHCWeights hc_attn;
    Hy4FlashHCWeights hc_mlp;
    Hy4FlashEngramLayerWeights engram;

    __nv_bfloat16* input_layernorm = nullptr;
    __nv_bfloat16* post_attention_layernorm = nullptr;

    Hy4FlashLinearWeight q_a_proj;
    __nv_bfloat16* q_a_layernorm = nullptr;
    Hy4FlashLinearWeight q_b_proj;
    Hy4FlashLinearWeight kv_a_proj_with_mqa;
    __nv_bfloat16* kv_a_layernorm = nullptr;
    __nv_bfloat16* kv_b_proj = nullptr;
    Hy4FlashLinearWeight linear_gate;
    Hy4FlashLinearWeight o_proj;
    __nv_bfloat16* post_proj_norm = nullptr;
    float* learnable_sink = nullptr;

    Hy4FlashLinearWeight idx_q_proj;
    Hy4FlashLinearWeight idx_head_w_proj;
    Hy4FlashLinearWeight idx_token_k_proj;
    __nv_bfloat16* idx_token_k_norm = nullptr;
    float* idx_kv_proj = nullptr;
    float* idx_kg_proj = nullptr;
    float* idx_ape = nullptr;
    float* idx_key_norm = nullptr;

    Hy4FlashLinearWeight dense_gate_proj;
    Hy4FlashLinearWeight dense_up_proj;
    Hy4FlashLinearWeight dense_down_proj;
    __nv_bfloat16* post_fc2_norm = nullptr;

    __nv_bfloat16* moe_gate_w = nullptr;
    float* moe_e_score_bias = nullptr;
    Hy4FlashLinearWeight routed_down_proj;
    Hy4FlashLinearWeight routed_up_proj;
    Hy4FlashLinearWeight shared_gate_proj;
    Hy4FlashLinearWeight shared_up_proj;
    Hy4FlashLinearWeight shared_down_proj;
    __nv_bfloat16* combine_output_norm = nullptr;

    bool has_packed_ct_int4_experts = false;
    uint32_t* ct_gate_up_packed = nullptr;
    __nv_bfloat16* ct_gate_up_scale = nullptr;
    uint32_t* ct_down_packed = nullptr;
    __nv_bfloat16* ct_down_scale = nullptr;
    hy4_cuda::Fitq2MoeBanks fitq2_moe;

    std::vector<Hy4FlashExpertWeights> local_experts;
};

/** Compressed-tensors symmetric INT4 group-128 linear weight for DFly2.1 logit correction. */
struct Hy4FlashCtInt4Linear {
    uint32_t* packed = nullptr;
    __nv_bfloat16* scale = nullptr;
    int rows = 0;
    int cols = 0;
    int group_size = 128;

    bool is_valid() const noexcept { return packed != nullptr && scale != nullptr && rows > 0 && cols > 0; }
};

/** Weights for one DFly2.1 speculative draft decoder layer. */
struct Hy4FlashDFlyLayerWeights {
    int num_heads = 32;
    int local_heads = 32;
    int head_start = 0;
    int target_kv_layer = 25;
    int target_index_layer = 25;

    __nv_bfloat16* input_layernorm = nullptr;
    __nv_bfloat16* post_attention_layernorm = nullptr;

    Hy4FlashLinearWeight q_a_proj;
    __nv_bfloat16* q_a_layernorm = nullptr;
    Hy4FlashLinearWeight q_b_proj;
    Hy4FlashLinearWeight kv_a_proj_with_mqa;
    __nv_bfloat16* kv_a_layernorm = nullptr;
    __nv_bfloat16* kv_b_proj = nullptr;
    Hy4FlashLinearWeight linear_gate;
    Hy4FlashLinearWeight o_proj;
    __nv_bfloat16* post_proj_norm = nullptr;
    float* learnable_sink = nullptr;

    Hy4FlashLinearWeight mlp_gate_proj;
    Hy4FlashLinearWeight mlp_up_proj;
    Hy4FlashLinearWeight mlp_down_proj;
};

/** Built-in 5-layer DFly2.1 speculative drafter weights and runtime scratch buffers. */
struct Hy4FlashDFlyState {
    bool loaded = false;
    Hy4FlashDFlyConfig cfg;
    int max_q = 8;
    int max_verify_l = 8;
    int max_reuse_k = 2064;

    std::vector<Hy4FlashDFlyLayerWeights> layers;
    __nv_bfloat16* final_norm = nullptr;
    Hy4FlashLinearWeight lm_head;

    __nv_bfloat16* mtp_enorm = nullptr;
    __nv_bfloat16* mtp_hnorm = nullptr;
    Hy4FlashLinearWeight mtp_eh_proj;
    __nv_bfloat16* mtp_gate = nullptr;
    __nv_bfloat16* mtp_gate1 = nullptr;
    __nv_bfloat16* mtp_gate2 = nullptr;

    __nv_bfloat16* lc_hidden_norm = nullptr;
    __nv_bfloat16* lc_embed_norm = nullptr;
    float* lc_slot_scale = nullptr;
    Hy4FlashCtInt4Linear lc_gate_proj;
    Hy4FlashCtInt4Linear lc_up_proj;
    Hy4FlashCtInt4Linear lc_down_proj;
    Hy4FlashCtInt4Linear lc_out_proj;
    Hy4FlashLinearWeight lc_gate_bf16;
    Hy4FlashLinearWeight lc_up_bf16;
    Hy4FlashLinearWeight lc_down_bf16;
    Hy4FlashLinearWeight lc_out_bf16;

    __nv_bfloat16* conf_proj_w = nullptr;
    float* conf_proj_b = nullptr;

    int32_t* d_query_tokens = nullptr;
    __nv_bfloat16* d_h = nullptr;
    __nv_bfloat16* d_norm = nullptr;
    __nv_bfloat16* d_comb = nullptr;
    __nv_bfloat16* d_fused = nullptr;
    __nv_bfloat16* d_kv_block = nullptr;
    int32_t* d_reuse_indices = nullptr;
    __nv_bfloat16* d_lc_act = nullptr;
    __nv_bfloat16* d_lc_low = nullptr;
    __nv_bfloat16* d_lc_gate_h = nullptr;
    __nv_bfloat16* d_lc_up_h = nullptr;
    __nv_bfloat16** d_last_hidden_by_slot = nullptr;
    float* d_logits_local = nullptr;
    float* d_conf_prob = nullptr;

    /** Returns true when the logit correction uses BF16 weights instead of INT4. */
    bool lc_is_bf16() const noexcept { return lc_gate_bf16.bf16 != nullptr; }

    /** Returns true when the logit-correction weights are loaded in either format. */
    bool lc_loaded() const noexcept { return lc_is_bf16() || lc_gate_proj.is_valid(); }
};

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

/** Device embeddings `[tokens, hidden]` of one encoded image. */
struct Hy4FlashImageRows {
    uint64_t hash = 0u;
    int tokens = 0;
    __nv_bfloat16* rows = nullptr;

    Hy4FlashImageRows() = default;
    Hy4FlashImageRows(const Hy4FlashImageRows&) = delete;
    Hy4FlashImageRows& operator=(const Hy4FlashImageRows&) = delete;
    ~Hy4FlashImageRows();
};

/**
 * Per-sequence KV, IndexPool, token history, and image state for one slot. `rope_thw` holds the time, height and width
 * positions of a prompt with images; every other token uses its index plus `rope_delta` on all three axes.
 */
struct Hy4FlashSlotState {
    std::vector<__nv_bfloat16*> kv_cache;
    std::vector<uint8_t*> kv_cache_fp8;
    std::vector<float*> kv_scale;
    std::vector<__nv_bfloat16*> idx_token_k_cache;
    std::vector<__nv_bfloat16*> idx_pool_k_cache;
    std::vector<int32_t> token_history;
    __nv_bfloat16* last_target_hidden = nullptr;
    std::vector<int32_t*> dfly_target_topk;
    std::vector<int32_t*> dfly_verify_topk_scratch;
    std::vector<int> dfly_target_topk_len;
    std::vector<int32_t> rope_thw;
    int rope_delta = 0;
    std::vector<hy4_vision::ImageSpan> image_spans;
    std::vector<std::shared_ptr<Hy4FlashImageRows>> images;
    int seq_len = 0;
};

/**
 * CUDA sm_121a TP=1/TP=2 inference engine for HYV4FlashForConditionalGeneration (Hy4.1-flash).
 * Supports compressed-tensors INT4/FP8_B128, FITQ 2.0, and BF16 checkpoints.
 */
class Hy4FlashModel : public ModelBackend {
public:
    Hy4FlashConfig cfg;
    std::string model_dir;
    std::string quant_format = "bf16";

    int tp_rank = 0;
    int tp_size = 1;
    std::string tp_master;
    int e_start = 0;
    int e_count = 512;
    int vocab_start_loc = 0;
    int vocab_count_loc = 120832;
    int max_chunk = 512;
    bool kv_fp8 = true;
    std::string ssd_cache_dir;
    double ssd_cache_gb = 8.0;
    std::vector<int> layer_kv_cap;
    int idx_token_k_cap = 0;

    DsTpNcclComm tp_comm;
    cudaStream_t stream = nullptr;
    cublasHandle_t cublas = nullptr;
    std::vector<void*> gpu_allocs;
    std::vector<void*> host_pinned_allocs;

    __nv_bfloat16* embed_w = nullptr;
    float* hc_head_fn = nullptr;
    float* hc_head_scale = nullptr;
    float* hc_head_base = nullptr;
    __nv_bfloat16* final_norm_w = nullptr;
    Hy4FlashLinearWeight lm_head_w;

    std::vector<int32_t> engram_token_map;
    int32_t engram_pad_mapped = 0;
    bool engram_enabled = false;

    std::vector<Hy4FlashLayerWeights> layers;
    std::vector<Hy4FlashSlotState> slots;

    int32_t* d_tokens = nullptr;
    int32_t* d_pos = nullptr;
    int32_t* d_engram_hashes = nullptr;
    int32_t* d_engram_hashes_all = nullptr;
    int32_t* h_pinned_tok_pos = nullptr;
    int32_t* h_pinned_eg_hashes = nullptr;
    float* h_pinned_argmax_val = nullptr;
    int32_t* h_pinned_argmax_idx = nullptr;
    uint32_t* h_pinned_rdma_abort = nullptr;
    std::vector<int32_t> h_eg_win_scratch;
    std::vector<int32_t> h_chunk_tokens;
    std::vector<int32_t> h_chunk_eg_hashes;
    std::vector<int32_t> h_chunk_rope;
    std::vector<int32_t> h_chunk_group_rope;
    std::vector<int32_t> h_chunk_image_rows;
    std::vector<cudaGraphExec_t> decode_graphs;
    std::vector<bool> decode_graph_warmed;
    std::vector<cudaGraphExec_t> row_graphs;
    std::vector<bool> row_graph_warmed;
    std::vector<cudaGraphExec_t> draft_graphs;
    std::vector<bool> draft_graph_warmed;
    int32_t* d_row_pos = nullptr;
    int32_t* d_row_slot = nullptr;
    __nv_bfloat16** d_kv_by_slot = nullptr;
    uint8_t** d_kv_fp8_by_slot = nullptr;
    float** d_kv_scale_by_slot = nullptr;
    __nv_bfloat16** d_idx_token_k_by_slot = nullptr;
    __nv_bfloat16** d_idx_pool_k_by_slot = nullptr;
    hy4_cuda::SharedAttentionBuffers shared_buffers;
    uint32_t* d_shared_marks = nullptr;
    int32_t* d_shared_before = nullptr;
    int32_t* d_shared_list = nullptr;
    int32_t* d_shared_count = nullptr;
    uint32_t* d_shared_mask = nullptr;
    std::vector<int32_t> h_shared_count;
    float* d_row_logits_local = nullptr;
    float* d_row_logits_all = nullptr;
    float* d_row_max_vals = nullptr;
    int32_t* d_row_argmax = nullptr;
    int32_t* h_pinned_rows = nullptr;
    float* h_pinned_row_vals = nullptr;
    int32_t* h_pinned_row_idxs = nullptr;
    std::vector<float> h_row_logits;
    __nv_bfloat16* d_hc_res = nullptr;
    float* d_hc_post = nullptr;
    int32_t* d_moe_uniq_n = nullptr;
    int32_t* d_moe_uniq_e = nullptr;
    int32_t* d_moe_uniq_cnt = nullptr;
    int32_t* d_moe_uniq_tk = nullptr;
    float* d_ihc_partial = nullptr;
    __nv_bfloat16* d_h = nullptr;
    __nv_bfloat16* d_norm = nullptr;
    __nv_bfloat16* d_engram_x = nullptr;
    __nv_bfloat16* d_engram_proj = nullptr;

    __nv_bfloat16* d_q_a = nullptr;
    __nv_bfloat16* d_q_a_norm = nullptr;
    __nv_bfloat16* d_q_b = nullptr;
    __nv_bfloat16* d_kv_a = nullptr;
    __nv_bfloat16* d_q_mla = nullptr;
    __nv_bfloat16* d_attn_lat = nullptr;
    __nv_bfloat16* d_attn_v = nullptr;
    __nv_bfloat16* d_attn_gate = nullptr;
    __nv_bfloat16* d_attn_out = nullptr;

    __nv_bfloat16* d_idx_q = nullptr;
    __nv_bfloat16* d_idx_k = nullptr;
    __nv_bfloat16* d_idx_w = nullptr;
    float* d_idx_scores = nullptr;
    int32_t* d_idx_topk = nullptr;

    __nv_bfloat16* d_mlp_gate = nullptr;
    __nv_bfloat16* d_mlp_up = nullptr;
    __nv_bfloat16* d_mlp_act = nullptr;
    __nv_bfloat16* d_mlp_out = nullptr;
    float* d_router_logits = nullptr;
    int32_t* d_moe_ids = nullptr;
    float* d_moe_wts = nullptr;
    __nv_bfloat16* d_lat_in = nullptr;
    long long* d_lat_accum = nullptr;
    __nv_bfloat16* d_lat_out = nullptr;
    __nv_bfloat16* d_exp_gate_up = nullptr;
    __nv_bfloat16* d_exp_act = nullptr;
    __nv_bfloat16* d_exp_out = nullptr;
    __nv_bfloat16* d_shared_out = nullptr;
    __nv_bfloat16* d_fp8_deq = nullptr;
    size_t fp8_deq_elems = 0;
    int32_t* d_moe_perm_tok = nullptr;
    float* d_moe_perm_wt = nullptr;
    __nv_bfloat16* d_moe_x_grouped = nullptr;
    __nv_bfloat16* d_moe_gu_scratch = nullptr;
    __nv_bfloat16* d_moe_act_scratch = nullptr;
    __nv_bfloat16* d_moe_y_grouped = nullptr;

    float* d_logits_local = nullptr;
    float* d_logits = nullptr;
    int32_t* d_argmax = nullptr;

    float* d_fitq_x_rot = nullptr;
    float* d_fitq_y_tilde = nullptr;
    __nv_bfloat16* d_tp_buf = nullptr;
    size_t tp_buf_elems = 0;

    bool is_fitq2_model = false;
    hy4_cuda::Fitq2MoeScratch fitq2_moe_scratch;
    Hy4FlashDFlyState dfly;

    hy4_vision::VisionConfig vision_cfg;
    bool vision_enabled = false;
    bool load_started = false;
    std::shared_ptr<hy4_cuda::VisionTower> vision_tower;
    std::vector<std::shared_ptr<Hy4FlashImageRows>> image_cache;
    std::vector<int32_t> engram_skip_ids;
    int32_t* d_rope_thw = nullptr;
    int32_t* d_group_rope_thw = nullptr;
    int32_t* h_pinned_rope = nullptr;
    int32_t* d_image_rows = nullptr;

    /** Returns true when decoder layer `l` stores its MLA KV cache in per-token-scaled FP8 E4M3. */
    bool layer_uses_fp8_kv(int l) const noexcept { return kv_fp8 && !cfg.is_swa_layer(l); }

    /** Returns true when DFly2.1 speculative drafting is enabled and loaded. */
    bool dfly_active() const noexcept { return draft_k > 0 && dfly.loaded; }
    int max_dspark_slots() const override { return dfly_active() ? max_slots : 0; }

    Hy4FlashModel() = default;
    ~Hy4FlashModel() override;

    std::string arch_name() const override { return "hy_v4_flash"; }
    void load(const std::string& model_path, int max_seq = 32768, int max_chunk_in = 512, int n_slots = 1) override;
    void reset_cache(int slot_id = 0) override;
    void run_tp_worker_loop();
    void shutdown_tp_workers();
    void abort_tp() { if (tp_size > 1) tp_comm.abort(); }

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

    bool ssd_only_snapshots() const noexcept { return false; }
    bool snapshots_include_dspark() const noexcept { return false; }
    bool supports_ragged_prefill() const noexcept { return false; }
    int inplace_prefix_max_truncate() const noexcept {
        return cfg.inplace_max_truncate_for(max_seq_len, max_chunk);
    }
    int dspark_swa_window() const noexcept { return 0; }
    int dspark_kv_capacity() const noexcept { return 0; }
    int prefill_mega_chunk_size() const noexcept { return max_chunk; }

    /** Returns how many prompt tokens the server may read between two decode steps, or 0 for no limit of its own. */
    int prefill_tokens_while_decoding() const noexcept { return is_fitq2_model ? hy4_cuda::kPrefillTokensWhileDecoding : 0; }

    bool has_vision() const override { return vision_tower != nullptr; }
    int vision_patch_size() const noexcept { return vision_cfg.patch; }
    int vision_merge_size() const noexcept { return vision_cfg.merge; }

    /**
     * Decodes and preprocesses the images of a chat request with the rules of the model's own processor. A request
     * without images is valid on every checkpoint; the caller refuses `images` when `has_vision()` is false.
     */
    bool preprocess_images(const json::Value& req, std::vector<PreprocessedImage>& images) const;
    void prepare_slot_vision(
        int slot_id, const std::vector<PreprocessedImage>& images, const std::vector<int32_t>& prompt_ids,
        int32_t image_token_id) override;
    void prepare_slot_mrope(
        int slot_id, const std::vector<PreprocessedImage>& images, const std::vector<int32_t>& prompt_ids,
        int32_t image_token_id);
    void clear_slot_vision(int slot_id) override;
    void set_common_prefix_pages(int) {}
    void set_next_forward_is_prefill(bool) {}
    void set_prefill_tail_remaining(int) {}
    bool spec_seed_history(int, const int32_t*, int) { return false; }
    void spec_seed_history(int, const std::vector<int32_t>&) {}
    int effective_batch_draft_k(int B, int k, bool = false) const noexcept {
        if (!dfly_active()) return 0;
        const int width = std::min(k, draft_k);
        return is_fitq2_model ? hy4_cuda::fitq2_draft_k(B, width) : hy4_flash_batch::packed_draft_k(B, width);
    }
    bool drafts_all_slots_together() const noexcept { return dfly_active(); }
    ElasticDecodePolicy elastic_decode_policy() const {
        if (is_fitq2_model && dfly_active()) {
            ElasticDecodePolicy p = elastic_policy_for(ElasticModelFamily::DeepSeekV41, false, false);
            p.max_solo_k = std::max(p.max_solo_k, draft_k);
            p.initial_solo_k = std::max(1, draft_k);
            p.max_batch_k_c2 = std::max(p.max_batch_k_c2, draft_k);
            p.max_batch_k_c4 = std::max(p.max_batch_k_c4, draft_k);
            p.allow_pause_to_zero = false;
            return p;
        }
        return elastic_policy_for(ElasticModelFamily::GenericGguf, false, false);
    }
    bool ssd_cache_enabled() const noexcept { return !ssd_cache_dir.empty(); }
    bool supports_slot_state_spill() const override;
    uint64_t slot_state_fingerprint() const override;
    bool export_slot_state(int slot_id, int valid_len, std::vector<uint8_t>& out) override;
    bool import_slot_state(int slot_id, int valid_len, const std::vector<uint8_t>& in) override;
    void fill_runtime_profile(RuntimeProfile& p) const;
    template <typename... Args> bool export_prefix_to_ssd(Args&&...) { return false; }
    template <typename... Args> bool import_prefix_from_ssd(Args&&...) { return false; }
    template <typename... Args> void forward_ragged_prefill_greedy(Args&&...) {}
    template <typename... Args> void rollback_conv_states_batch(Args&&...) {}
    using ModelBackend::draft_tokens;
    using ModelBackend::draft_tokens_batch;
    using ModelBackend::forward_batch_decode_sampled;
    using ModelBackend::forward_verify_greedy;
    using ModelBackend::forward_verify_sampled;
    using ModelBackend::forward_batch_verify_sampled;
    void draft_tokens(
        int32_t anchor_tok, int anchor_pos, int k, int32_t* h_out_drafts, int slot_id = 0) override;
    void draft_tokens(
        int32_t anchor_tok, int anchor_pos, int k, int32_t* h_out_drafts, int slot_id,
        const DFlash2SelectParams* sel_params, DraftTokenDist* h_out_q);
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
        int B, int L, int32_t* h_out_tokens);
    void forward_batch_verify_ragged_greedy(
        const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
        const int32_t* h_lens, int B, int32_t* h_out_tokens);
    void forward_batch_verify_sampled(
        const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
        int B, int L,
        const float* temps, const float* top_ps, std::mt19937* const* rngs,
        const ThinkingBudgetTracker* const* think_trackers, SpecVerifyResult* h_out_results,
        const int* top_ks = nullptr,
        const std::vector<std::vector<std::pair<double, int32_t>>>* const* q_dists = nullptr,
        const float* min_ps = nullptr,
        const DryRepetitionTracker* const* dry_trackers = nullptr);
    void draft_tokens_batch(
        const int32_t* h_anchors, const int32_t* h_positions, const int32_t* h_slots,
        int B, int k, int32_t* h_out_drafts,
        const DFlash2SelectParams* sel_params = nullptr,
        DraftTokenDist* h_out_q = nullptr);

private:
    const fitq2::Fitq2ModelArchive* fitq2_archive = nullptr;
    std::unordered_map<std::string, uint32_t*> fitq2_sign_tables;
    hy4_cuda::DeviceArena weight_arena;

    void* gpu_alloc(size_t bytes);
    void* host_pinned_alloc(size_t bytes, void** out_dev_ptr);
    void allocate_runtime_buffers();
    void allocate_fitq2_buffers();
    void load_weights(const std::string& model_path);

    Hy4FlashLinearWeight upload_linear(
        const SafetensorsFile& st,
        const std::string& base_name,
        int total_rows,
        int total_cols,
        int row_start,
        int local_rows,
        int col_start,
        int local_cols);
    __nv_bfloat16* upload_bf16(
        const SafetensorsFile& st,
        const std::string& name,
        int row_start = 0,
        int row_count = -1,
        int row_cols = 0);
    float* upload_f32(
        const SafetensorsFile& st,
        const std::string& name,
        int row_start = 0,
        int row_count = -1);
    Hy4FlashLinearWeight upload_fitq2_linear(const std::string& name, int rows, int cols);
    void load_engram_layer(const SafetensorsFile& st, int layer_idx, int engram_idx);
    void load_engram_int4_table(const SafetensorsFile& st, int layer_idx);
    Hy4FlashCtInt4Linear upload_ct_int4_linear(
        const SafetensorsFile& st,
        const std::string& base_name,
        int total_rows,
        int total_cols,
        int row_start,
        int local_rows,
        int col_start,
        int local_cols,
        int group_size);
    /** Loads the checkpoint into this empty model. `load` calls it and frees everything when it throws. */
    void load_checkpoint(const std::string& model_path, int max_seq, int max_chunk_in, int n_slots);
    /** Frees every device and pinned allocation, graph and handle of the model. */
    void release() noexcept;
    /** Throws when the weights and buffers still to be allocated do not fit in the free memory. */
    size_t check_fitq2_memory(bool runtime_allocated) const;
    /** Throws when the shard data of an exact tensor differs in dtype or size from the manifest. */
    void check_fitq2_payloads(const SafetensorsFile& st) const;
    void load_vision_config(const std::string& model_path);
    void load_vision();
    std::shared_ptr<Hy4FlashImageRows> encode_image(const PreprocessedImage& image);
    void write_rope_position(int slot_id, int pos, int32_t* thw) const;
    void upload_rope_rows(const int32_t* row_slots, const int32_t* row_positions, int n);
    void upload_rope_chunk(int slot_id, int start_pos, int T);
    bool chunk_has_image(int slot_id, int start_pos, int T) const;
    void splice_images(int slot_id, int start_pos, int T);
    void skip_engram_rows(const int32_t* tokens, int n, int32_t* hashes) const;
    void allocate_dfly_buffers();
    void load_dfly_weights(const std::string& model_path);

    void linear_proj(int T, const __nv_bfloat16* x, const Hy4FlashLinearWeight& W, __nv_bfloat16* y);
    void linear_bf16_to_f32(int T, const __nv_bfloat16* x, const __nv_bfloat16* W, float* y, int N, int K);
    void allreduce_bf16(__nv_bfloat16* dev_buf, size_t count);
    void check_rdma_ok() const;
    void lm_head_proj(int T, const __nv_bfloat16* x, float* y_local);
    void linear_f32_rows(int T, const __nv_bfloat16* x, const Hy4FlashLinearWeight& W, float* y_local);
    void launch_fp8_swiglu_batch(
        int T, const __nv_bfloat16* x, const Hy4FlashLinearWeight& gate, const Hy4FlashLinearWeight& up, __nv_bfloat16* out);
    template <bool OutF32>
    void launch_bf16_batch(int T, const __nv_bfloat16* x, const __nv_bfloat16* w, void* y, int N, int K);
    void run_forward_chunk(
        const int32_t* h_tokens, int T, int start_pos, int slot_id,
        bool need_full_logits, const int32_t* d_pos_ptr = nullptr,
        const hy4_flash_batch::RowPlan* plan = nullptr);
    void prefill_attention(int layer, int T, int start_pos, int slot_id, const int32_t* topk, int sparse_k);
    void attention_per_token(
        int layer, int T, int slot_id, const __nv_bfloat16* q, __nv_bfloat16* out, const int32_t* d_pos, const int32_t* d_row_slots,
        int start_pos, const int32_t* topk, int sparse_k);
    void run_forward_decode_m1(int32_t tok, int start_pos, int slot_id, bool need_full_logits);
    void execute_reset_cache_local(int slot_id);
    int32_t execute_forward_greedy_local(const int32_t* h_tokens, int T, int start_pos, int slot_id);
    void execute_forward_logits_local(const int32_t* h_tokens, int T, int start_pos, std::vector<float>* h_logits, int slot_id);
    void execute_draft_batch_local(
        const int32_t* h_anchors, const int32_t* h_positions, const int32_t* h_slots,
        int B, int k, int32_t* h_out_drafts, DraftTokenDist* h_out_q);
    void draft_group(
        const std::vector<int>& group, const int32_t* h_anchors, const int32_t* h_positions, const int32_t* h_slots,
        int k, int k_eff, int32_t* h_out_drafts, DraftTokenDist* h_out_q);
    void execute_rollback_local(int committed_seq_len, int accepted_idx, int slot_id, int row_base);

    hy4_flash_batch::EngramHashSpec engram_hash_spec(const Hy4FlashEngramLayerWeights& eg) const;
    void upload_engram_rows(const hy4_flash_batch::RowPlan& plan);
    void capture_dfly_topk(
        int layer, int T, int slot_id, int end_pos, const int32_t* sparse_ptr, int sparse_k,
        const hy4_flash_batch::RowPlan* plan);
    void run_forward_rows(const hy4_flash_batch::RowPlan& plan);
    std::vector<int32_t> reduce_row_argmax(
        const float* d_vals, const int32_t* d_idxs, int n, bool share_with_workers);
    void gather_row_logits(int n, float* h_out);
    void commit_rows(const hy4_flash_batch::RowPlan& plan, const int32_t* accepted);
    template <typename F>
    void for_each_row_group(
        const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
        const int32_t* h_lens, int B, F&& f);
    void check_batch_args(
        const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
        const int32_t* h_lens, int B) const;
    void bcast_rows_cmd(
        DsTpStepCmd cmd, const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
        const int32_t* h_lens, int B);
    void execute_batch_decode_greedy_local(
        const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions, int B, int32_t* h_out_tokens);
    void execute_batch_decode_logits_local(
        const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions, int B, float* h_logits);
    void execute_batch_verify_greedy_local(
        const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
        const int32_t* h_lens, int B, int32_t* h_out_tokens);
    void execute_batch_verify_sampled_local(
        const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
        const int32_t* h_lens, int B, const Hy4FlashRowSampler* samplers, SpecVerifyResult* h_out_results);
    void bcast_tp_cmd(const DsTpStepCmd& cmd, const int32_t* tokens = nullptr, int n_toks = 0);
};

}
