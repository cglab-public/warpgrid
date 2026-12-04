#pragma once
#include "qwen4_config.hpp"
#include "qwen4_kernels.cuh"
#include "safetensors.hpp"
#include "sampling.hpp"
#include "vision_preprocess.hpp"
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <string>
#include <vector>

namespace ink {

struct Qwen4HCWeights {
    __nv_bfloat16* hc_norm = nullptr;               // [hc_count * D]
    __nv_bfloat16* input_mix_weight_down = nullptr; // [hc_lowrank, hc_count * D]
    __nv_bfloat16* input_mix_weight_up = nullptr;   // [hc_count * D, hc_lowrank]
    __nv_bfloat16* block_inject_weight = nullptr;   // [hc_count, hc_count * D] (null for final mixer)
};

struct Qwen4PLEWeights {
    bool present = false;
    int ple_index = 0;
    __nv_bfloat16* conv1d_w = nullptr;   // [8192, 4]
    __nv_bfloat16* key_proj = nullptr;   // [8192, 2048]
    __nv_bfloat16* value_proj = nullptr; // [2048, 2048]
    __nv_bfloat16* norm_conv = nullptr;  // [8192]
    __nv_bfloat16* norm_key = nullptr;   // [8192]
    __nv_bfloat16* norm_query = nullptr; // [8192]

    int64_t* d_layer_multipliers = nullptr; // [3]
    int64_t* d_head_vocab_sizes = nullptr;  // [16]
    int64_t* d_head_offsets = nullptr;      // [16]
    uint8_t** d_shard_ptrs = nullptr;       // [split_ngram_parts]
    std::vector<uint8_t*> h_shard_ptrs;
    int64_t rows_per_shard = 1250028;
    float ngram_weight_scale = 1.0f;
};

struct Qwen4LayerWeights {
    bool is_linear = true;
    int linear_idx = -1; // 0..29
    int full_idx = -1;   // 0..9

    Qwen4HCWeights attn_hc;
    Qwen4HCWeights mlp_hc;
    Qwen4PLEWeights ple;

    // Linear attention (Gated DeltaNet)
    __nv_bfloat16* lin_A_log = nullptr;      // [32]
    __nv_bfloat16* lin_dt_bias = nullptr;    // [32]
    __nv_bfloat16* lin_conv1d_w = nullptr;   // [8192, 4]
    __nv_bfloat16* lin_in_proj_qkv = nullptr;// [8192, 2048]
    __nv_bfloat16* lin_in_proj_z = nullptr;  // [4096, 2048]
    __nv_bfloat16* lin_in_proj_a = nullptr;  // [32, 2048]
    __nv_bfloat16* lin_in_proj_b = nullptr;  // [32, 2048]
    __nv_bfloat16* lin_norm_w = nullptr;     // [128]
    __nv_bfloat16* lin_out_proj = nullptr;   // [2048, 4096]

    // Full attention + QSA indexer
    __nv_bfloat16* attn_q_proj = nullptr;    // [8192, 2048]
    __nv_bfloat16* attn_k_proj = nullptr;    // [512, 2048]
    __nv_bfloat16* attn_v_proj = nullptr;    // [512, 2048]
    __nv_bfloat16* attn_o_proj = nullptr;    // [2048, 4096]
    __nv_bfloat16* attn_q_norm = nullptr;    // [256]
    __nv_bfloat16* attn_k_norm = nullptr;    // [256]
    __nv_bfloat16* idx_qk_proj = nullptr;    // [640, 2048]
    __nv_bfloat16* idx_q_norm = nullptr;     // [128]
    __nv_bfloat16* idx_k_norm = nullptr;     // [128]

    // MoE router + shared expert
    __nv_bfloat16* moe_gate = nullptr;        // [256, 2048]
    __nv_bfloat16* shared_gate_proj = nullptr;// [512, 2048]
    __nv_bfloat16* shared_up_proj = nullptr;  // [512, 2048]
    __nv_bfloat16* shared_down_proj = nullptr;// [2048, 512]
    __nv_bfloat16* shared_expert_gate = nullptr;// [1, 2048]

    // MoE NVFP4 routed experts (packed [E, ...])
    uint8_t* w_gate = nullptr;    // [256, 512, 1024]
    uint8_t* w_gate_sc = nullptr; // [256, 512, 128]
    float*   w_gate_gs = nullptr; // [256]
    uint8_t* w_up = nullptr;      // [256, 512, 1024]
    uint8_t* w_up_sc = nullptr;   // [256, 512, 128]
    float*   w_up_gs = nullptr;   // [256]
    uint8_t* w_down = nullptr;    // [256, 2048, 256]
    uint8_t* w_down_sc = nullptr; // [256, 2048, 32]
    float*   w_down_gs = nullptr; // [256]
};

struct Qwen4SlotState {
    // 30 linear layers
    std::vector<__nv_bfloat16*> lin_conv_state; // [3, 8192]
    std::vector<float*> lin_ssm_state;          // [32, 128, 128]

    // 10 full layers
    std::vector<__nv_bfloat16*> k_cache;        // [max_seq_len, 2, 256]
    std::vector<__nv_bfloat16*> v_cache;        // [max_seq_len, 2, 256]
    std::vector<__nv_bfloat16*> idx_k_tail;     // [4, 128]
    std::vector<__nv_bfloat16*> idx_comp_k;     // [max_seq_len / 4 + 1, 128]

    // PLE state (for layer 1)
    int64_t* ple_tok_hist = nullptr;            // [2]
    __nv_bfloat16* ple_conv_state = nullptr;    // [9, 8192]
};

class Qwen4Model {
public:
    Qwen4Config cfg;
    SafetensorsFile st;
    cublasHandle_t cublas = nullptr;
    cudaStream_t stream = nullptr;

    // Public knobs matching OpenAIServer / main.cpp expectations
    int max_slots = 4;
    int max_seq_len = 32768;
    int max_batch_tokens = 512;
    int num_kv_blocks = 0; // 0 disables paged prefix cache until wired
    int num_snapshots = 0;
    int draft_k = 0;
    int tp_size = 1;
    std::string dflash2_dir;
    bool use_cuda_graph = true;
    bool profile_stages = false;
    bool fast_fp8 = false;

    // Weights
    __nv_bfloat16* embed_w = nullptr;   // [vocab, D]
    __nv_bfloat16* lm_head_w = nullptr; // [vocab, D]
    Qwen4HCWeights final_hc;
    std::vector<Qwen4LayerWeights> layers;

    // Per-slot state
    std::vector<Qwen4SlotState> slots;

    // Scratch buffers (sized for max_batch_tokens)
    int32_t* d_tokens = nullptr;
    int32_t* d_argmax = nullptr;
    __nv_bfloat16* d_embed = nullptr;      // [max_T, D]
    __nv_bfloat16* d_hyper = nullptr;      // [max_T, 4*D]
    __nv_bfloat16* d_hyper_norm = nullptr; // [max_T, 4*D]
    __nv_bfloat16* d_hc_down = nullptr;    // [max_T, 256]
    __nv_bfloat16* d_hc_up = nullptr;      // [max_T, 4*D]
    __nv_bfloat16* d_hc_inj = nullptr;     // [max_T, 4]
    __nv_bfloat16* d_mixed = nullptr;      // [max_T, D]
    __nv_bfloat16* d_sub_out = nullptr;    // [max_T, D]

    // PLE scratch
    __nv_bfloat16* d_ple_emb = nullptr;    // [max_T, 2048]
    __nv_bfloat16* d_ple_key = nullptr;    // [max_T, 8192]
    __nv_bfloat16* d_ple_val = nullptr;    // [max_T, 2048]
    __nv_bfloat16* d_ple_qnorm = nullptr;  // [max_T, 8192]
    __nv_bfloat16* d_ple_gv = nullptr;     // [max_T, 8192]
    __nv_bfloat16* d_ple_gv_norm = nullptr;// [max_T, 8192]

    // Linear attn scratch
    __nv_bfloat16* d_lin_qkv = nullptr;      // [max_T, 8192]
    __nv_bfloat16* d_lin_qkv_conv = nullptr; // [max_T, 8192]
    __nv_bfloat16* d_lin_z = nullptr;        // [max_T, 4096]
    __nv_bfloat16* d_lin_a = nullptr;        // [max_T, 32]
    __nv_bfloat16* d_lin_b = nullptr;        // [max_T, 32]
    __nv_bfloat16* d_lin_out = nullptr;      // [max_T, 4096]

    // Full attn + QSA scratch
    __nv_bfloat16* d_attn_qproj = nullptr; // [max_T, 8192]
    __nv_bfloat16* d_attn_q = nullptr;     // [max_T, 4096]
    __nv_bfloat16* d_attn_gate = nullptr;  // [max_T, 4096]
    __nv_bfloat16* d_attn_k = nullptr;     // [max_T, 512]
    __nv_bfloat16* d_attn_v = nullptr;     // [max_T, 512]
    __nv_bfloat16* d_attn_out = nullptr;   // [max_T, 4096]
    __nv_bfloat16* d_idx_qk = nullptr;     // [max_T, 640]
    __nv_bfloat16* d_idx_q = nullptr;      // [max_T, 512]
    float*         d_qsa_scores = nullptr; // [max_T, max_groups]
    int32_t*       d_qsa_sel = nullptr;    // [max_T, group_budget]

    // MoE scratch
    __nv_bfloat16* d_router_logits = nullptr; // [max_T, 256]
    int32_t*       d_topk_ids = nullptr;      // [max_T, 8]
    float*         d_topk_weights = nullptr;  // [max_T, 8]
    __nv_bfloat16* d_moe_act = nullptr;       // [max_T * 8, 512]
    __nv_bfloat16* d_shared_gate = nullptr;   // [max_T, 512]
    __nv_bfloat16* d_shared_up = nullptr;     // [max_T, 512]
    __nv_bfloat16* d_shared_out = nullptr;    // [max_T, D]
    __nv_bfloat16* d_shared_glogit = nullptr; // [max_T, 1]

    // LM head logits [vocab_size]
    __nv_bfloat16* d_logits = nullptr;

    // Owned GPU allocations freed in destructor
    std::vector<void*> owned_allocs;

    ~Qwen4Model();

    void load(const std::string& model_dir, int max_seq = 32768, int max_chunk = 512, int n_slots = 4);
    void reset_cache(int slot_id = 0);

    int32_t forward_and_greedy(const int32_t* h_tokens, int T, int start_pos, int slot_id = 0);
    void forward_logits(const int32_t* h_tokens, int T, int start_pos, std::vector<float>& h_logits, int slot_id = 0);

    // Continuous-batching & OpenAIServer compatibility methods
    void forward_batch_decode_greedy(const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
                                     int B, int32_t* h_out_tokens);
    void forward_batch_decode_logits(const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
                                     int B, std::vector<float>& h_logits_flat);

    // Optional features (variadic stubs until wired in hill-climbing)
    bool has_vision() const { return false; }
    bool ssd_cache_enabled() const { return false; }
    bool supports_ragged_prefill() const { return false; }
    int  max_dspark_slots() const { return 0; }
    template <typename... Args> void clear_slot_vision(Args&&...) {}
    template <typename... Args> void prepare_slot_vision(Args&&...) {}
    template <typename... Args> void set_slot_block_table(Args&&...) {}
    void set_common_prefix_pages(int) {}
    template <typename... Args> void save_boundary_snapshot(Args&&...) {}
    template <typename... Args> void restore_boundary_snapshot(Args&&...) {}
    template <typename... Args> bool export_prefix_to_ssd(Args&&...) { return false; }
    template <typename... Args> bool import_prefix_from_ssd(Args&&...) { return false; }
    template <typename... Args> void commit_dspark_context(Args&&...) {}
    template <typename... Args> void commit_dspark_context_batch(Args&&...) {}
    template <typename... Args> void draft_tokens(Args&&...) {}
    template <typename... Args> void draft_tokens_batch(Args&&...) {}
    template <typename... Args> void forward_verify_greedy(Args&&...) {}
    template <typename... Args> void forward_batch_verify_greedy(Args&&...) {}
    template <typename... Args> SpecVerifyResult forward_verify_sampled(Args&&...) { return {}; }
    template <typename... Args> void forward_batch_verify_sampled(Args&&...) {}
    template <typename... Args> void rollback_conv_states(Args&&...) {}
    template <typename... Args> void rollback_conv_states_batch(Args&&...) {}
    template <typename... Args> void forward_ragged_prefill_greedy(Args&&...) {}
    void reset_profile() {}
    void print_profile() {}
    void shutdown_tp_workers() {}

private:
    void* gpu_alloc(size_t bytes);
    void gemm_bf16(int M, int N, int K, const __nv_bfloat16* A, const __nv_bfloat16* B, __nv_bfloat16* C);
    void forward_hidden(const int32_t* h_tokens, int T, int start_pos, int slot_id);
};

} // namespace ink
