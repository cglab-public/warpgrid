#pragma once
#include "ds_tp_comm.hpp"
#include "models/muse_glimmer/cuda/prefill_pack.hpp"
#include "elastic_decode.hpp"
#include "gqa_kv_quant.hpp"
#include "cuda/gqa_kv_quant.cuh"
#include "model_backend.hpp"
#include "models/muse_glimmer/config.hpp"
#include "models/muse_glimmer/cpu_topk64.hpp"
#include "models/muse_glimmer/kvqsa.hpp"
#include "models/muse_glimmer/sampled_dispatch_policy.hpp"
#include "models/muse_glimmer/vision.hpp"
#include "models/muse_glimmer/cuda/dflash2.hpp"
#include "models/muse_glimmer/cuda/kernels.cuh"
#include "ngram_drafter.hpp"
#include "pp_comm.hpp"
#include "pp_wan_scheduler.hpp"
#include "prefix_cache.hpp"
#include "runtime_profile.hpp"
#include "safetensors.hpp"
#include "sampling.hpp"
#include "speculative_driver.hpp"
#include <cublas_v2.h>
#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <memory>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

namespace ink {

struct MuseGlimmerNvfp4Weight {
    uint8_t* fp4 = nullptr;
    uint8_t* sc = nullptr;
    uint8_t* sc_swiz = nullptr;
    int N = 0;
    int N_pad = 0;
    int K = 0;
    float global_scale = 1.0f;
    float input_scale = 0.0f;
    __nv_bfloat16* resident = nullptr;  // unscaled, owned by the model unless resident_borrowed
    bool resident_borrowed = false;
    bool nvfp4_borrowed = false;        // when true, fp4/sc/sc_swiz alias an owning fused buffer
};

struct MuseGlimmerLayerWeightsCuda {
    bool is_sliding = true;
    float rope_theta = 500000.0f;
    int kv_cap = 2048;

    __nv_bfloat16* input_layernorm = nullptr;
    __nv_bfloat16* post_attention_layernorm = nullptr;
    __nv_bfloat16* pre_feedforward_layernorm = nullptr;
    __nv_bfloat16* post_feedforward_layernorm = nullptr;

    MuseGlimmerNvfp4Weight q_proj;
    MuseGlimmerNvfp4Weight k_proj;
    MuseGlimmerNvfp4Weight v_proj;
    MuseGlimmerNvfp4Weight gate_proj;
    MuseGlimmerNvfp4Weight qkvg_proj;   // owning fused [Nq+Nk+Nv+Ng, D] NVFP4 weight when fused_qkvg is enabled
    MuseGlimmerNvfp4Weight o_proj;
    __nv_bfloat16* qkvg_resident = nullptr;  // contiguous [Nq+Nk+Nv+Ng, D] unscaled BF16 for nvfp4_ffn

    MuseGlimmerNvfp4Weight mlp_gate_proj;
    MuseGlimmerNvfp4Weight mlp_up_proj;
    MuseGlimmerNvfp4Weight mlp_gate_up_proj; // owning fused [2*I, D] NVFP4 weight when fused_gate_up is enabled
    MuseGlimmerNvfp4Weight mlp_down_proj;

    bool has_kvqsa = false;
    bool has_bsa = false;
    __nv_bfloat16* kvqsa_q_proj = nullptr;
    __nv_bfloat16* kvqsa_k_proj = nullptr;
    __nv_bfloat16* kvqsa_q_norm = nullptr;
    __nv_bfloat16* kvqsa_k_norm = nullptr;
};

struct MuseGlimmerSlotCacheCuda {
    std::vector<__nv_bfloat16*> k_caches;
    std::vector<__nv_bfloat16*> v_caches;
    std::vector<uint8_t*> k_i2_caches;
    std::vector<uint8_t*> v_i2_caches;
    std::vector<__half*> k_sc_caches;
    std::vector<__half*> v_sc_caches;
    std::vector<__half*> mu_k_caches;
    std::vector<GqaFp8KvSlot> fp8_slots;
    std::vector<GqaSealKvSlot> sealkv_slots;
    std::vector<__nv_bfloat16*> kvqsa_k_tails;
    std::vector<__nv_bfloat16*> kvqsa_blk_caches;
    std::vector<__nv_bfloat16*> kvqsa_tail_snaps;
    std::vector<__nv_bfloat16*> bsa_blk_k;
};

struct MuseGlimmerVisionLinearCuda {
    enum class Kind { None, Bf16, MxFp8, NvFp4 };
    Kind kind = Kind::None;
    int N = 0;
    int K = 0;
    __nv_bfloat16* bf16 = nullptr;
    uint8_t* fp8 = nullptr;
    uint8_t* sc_u8 = nullptr;
    MuseGlimmerNvfp4Weight nvfp4;
};

struct MuseGlimmerVisionLayerCuda {
    __nv_bfloat16* norm1_w = nullptr;
    __nv_bfloat16* norm1_b = nullptr;
    __nv_bfloat16* norm2_w = nullptr;
    __nv_bfloat16* norm2_b = nullptr;
    MuseGlimmerVisionLinearCuda q_proj;
    MuseGlimmerVisionLinearCuda k_proj;
    MuseGlimmerVisionLinearCuda v_proj;
    MuseGlimmerVisionLinearCuda o_proj;
    __nv_bfloat16* q_bias = nullptr;
    __nv_bfloat16* k_bias = nullptr;
    __nv_bfloat16* v_bias = nullptr;
    __nv_bfloat16* o_bias = nullptr;
    MuseGlimmerVisionLinearCuda fc1;
    MuseGlimmerVisionLinearCuda fc2;
    __nv_bfloat16* fc1_bias = nullptr;
    __nv_bfloat16* fc2_bias = nullptr;
};

struct MuseGlimmerVisionSlotCuda {
    std::vector<muse_glimmer_vision::ImageSpan> spans;
    __nv_bfloat16* embeds = nullptr;
};

struct MuseGlimmerVisionCacheEntryCuda {
    uint64_t hash = 0;
    int tokens = 0;
    __nv_bfloat16* embeds = nullptr;
};

struct MuseGlimmerVisionStateCuda {
    bool loaded = false;
    muse_glimmer_vision::VisionConfig cfg;
    __nv_bfloat16* patch_w = nullptr;
    __nv_bfloat16* pos_emb = nullptr;
    __nv_bfloat16* ln_pre_w = nullptr;
    __nv_bfloat16* ln_pre_b = nullptr;
    __nv_bfloat16* ln_post_w = nullptr;
    __nv_bfloat16* ln_post_b = nullptr;
    std::vector<MuseGlimmerVisionLayerCuda> layers;
    MuseGlimmerVisionLinearCuda adapter_fc1;
    MuseGlimmerVisionLinearCuda adapter_fc2;
    MuseGlimmerVisionLinearCuda proj;
    __nv_bfloat16* d_w_deq = nullptr;
    std::vector<MuseGlimmerVisionSlotCuda> slots;
    std::vector<MuseGlimmerVisionCacheEntryCuda> cache;
};

class MuseGlimmerModel : public ModelBackend {
public:
    MuseGlimmerConfig cfg;
    SafetensorsFile st;
    cudaStream_t stream = nullptr;
    cublasHandle_t cublas = nullptr;
    cublasLtHandle_t cublas_lt = nullptr;
    cublasLtMatmulDesc_t fp4_lt_desc = nullptr;
    struct Fp4LtPlan {
        cublasLtMatrixLayout_t layoutA = nullptr;
        cublasLtMatrixLayout_t layoutB = nullptr;
        cublasLtMatrixLayout_t layoutD = nullptr;
        cublasLtMatmulAlgo_t algo{};
        bool autotuned = false;
    };
    std::unordered_map<uint64_t, Fp4LtPlan> fp4_lt_plans;
    void* d_lt_workspace = nullptr;
    static constexpr size_t kLtWorkspaceBytes = 32ull * 1024ull * 1024ull;
    static constexpr size_t kLtAutotuneWorkspaceBytes = 64ull * 1024ull * 1024ull;
    size_t lt_workspace_bytes_ = kLtWorkspaceBytes;
    uint8_t* d_act_fp4 = nullptr;
    uint8_t* d_act_sc_swiz = nullptr;
    bool has_blackwell_tc = false;
    bool has_sm120_tc = false;
    bool use_nvfp4_tc_prefill = false;
    bool use_nvfp4_tc_attn = false;
    int decode_lt_min_b = 8;
    bool decode_lt_down = true;
    bool decode_lt_o = true;
    bool decode_lt_gateup = true;
    int decode_lt_qkvg_min_b = 16;
    using MgBatchPrefillMode = ink::MgBatchPrefillMode;
    MgBatchPrefillMode batch_prefill_mode = MgBatchPrefillMode::Off;
    bool use_batch_prefill = false;
    bool cold_slots = false;
    bool retain_inplace_prefix() const { return !cold_slots; }
    uint64_t nvfp4_prefill_layers = 0;
    bool pack_bf16_prefill = false;
    uint64_t packed_prefill_projections = 0;
    uint64_t batch_prefill_calls = 0;
    uint64_t batch_prefill_seqs = 0;
    uint64_t batch_prefill_tokens = 0;
    int decode_lt_lm_head_min_b = 4;
    bool radix_sampler = false;
    bool radix_splitv = false;
    bool use_prefill_ragged = false;
    bool sampler_stats = false;
    uint64_t sampled_rows = 0;
    uint64_t radix_rows = 0;
    uint64_t host_fallback_rows = 0;
    bool kv_int2 = false;
    GqaKvDtype kv_dtype = GqaKvDtype::BF16;
    int common_prefix_pages = 0;
    bool use_cascade_prefix = true;
    int coal256_pipe_mode = 0;
    bool use_coal256_v2 = false;
    bool use_coal256_v3 = false;
    bool use_gate_up_sk2 = false;
    int ffn_w4a4_tc_mode = 0;
    bool use_ffn_w4a4_tc = false;
    int w4a4_act_scale_mode = 2;
    int w4a4_input_scale_count_ = 0;
    int batch_decode_fast_mode = 0;
    int batch_attn_fast_mode = 0;
    int verify_fast_epilogue_mode = 0;
    bool use_vcap_dense_prior = false;
    int verify_splitk_tc_splits = 0;
    bool use_verify_argmax_par = false;
    bool use_df2_fast_commit = false;
    int verify_argmax_max_rows = 0;
    MuseGlimmerT1ExactConfig t1_exact{};
    bool prefill_cpu_topk64_ = false;
    int prefill_fast_mode = 0;
    MuseGlimmerLongPrefillOpts long_prefill_opts_{};
    const uint8_t* last_b_scale_ptr_ = nullptr;
    int sm_count_ = 188;

    int inplace_max_trunc_ = 0;
    int tp_size = 1;
    int tp_rank = 0;
    std::string tp_master;
    DsTpNcclComm tp_comm;
    bool tp_workers_shutdown_ = false;
    int rdma_big_buf_ = 0;
    bool tp_failed_over_ = false;
    int tp_q_heads_ = 0;
    int tp_q_head_start_ = 0;
    int tp_kv_heads_ = 0;
    int tp_kv_head_start_ = 0;
    int tp_inter_local_ = 0;
    int tp_inter_start_ = 0;
    bool spec_ngram = false;
    bool spec_pend = false;
    float spec_pend_margin = 1.0f;
    PendVerifyScalar* d_pend_scalars = nullptr;
    PendVerifyScalar* h_pend_scalars_pinned = nullptr;
    int last_pend_scalars_len = 0;
    bool pend_verify_enabled() const { return spec_pend; }
    PendVerifyConfig pend_verify_config() const {
        PendVerifyConfig c{};
        c.enabled = spec_pend;
        c.max_mismatch_margin = spec_pend_margin;
        return c;
    }
    const PendVerifyScalar* last_pend_verify_scalars(int* out_len = nullptr) const {
        if (out_len) *out_len = last_pend_scalars_len;
        return (spec_pend && last_pend_scalars_len > 0) ? h_pend_scalars_pinned : nullptr;
    }
    bool disable_vision = false;
    std::string ssd_cache_dir;
    double ssd_cache_gb = 8.0;
    std::string model_dir_;
    KvqsaConfig kvqsa_cfg;
    BlockSparseConfig block_sparse_cfg;
    bool kvqsa_loaded_ = false;
    bool bsa_loaded_ = false;
    int kvqsa_max_blocks_ = 0;
    int bsa_max_blocks_ = 0;
    std::vector<bool> kvqsa_snap_valid_;
    __nv_bfloat16* d_kvqsa_q = nullptr;
    __nv_bfloat16* d_kvqsa_k = nullptr;
    float* d_kvqsa_scores = nullptr;
    int32_t* d_kvqsa_sel = nullptr;
    float* d_bsa_scores = nullptr;
    int32_t* d_bsa_sel = nullptr;
    PpConfig pp_cfg;
    PpWanSchedulerConfig pp_wan_cfg;
    PpWanTelemetry pp_wan_telemetry;
    PpSpecBatchAdaptiveGate pp_spec_gate;
    std::unique_ptr<PpComm> pp_comm;
    int pp_layer_start = 0;
    int pp_layer_end = -1;
    uint64_t pp_req_seq = 0;
    std::vector<std::vector<int32_t>> pp_slot_history;
    std::vector<bool> pp_slot_needs_replay;
    std::vector<uint16_t> pp_act_buf;

    MuseGlimmerNvfp4Weight embed_tokens;
    MuseGlimmerNvfp4Weight lm_head;
    __nv_bfloat16* final_norm = nullptr;
    std::vector<MuseGlimmerLayerWeightsCuda> layers;
    std::vector<MuseGlimmerSlotCacheCuda> slots;
    MuseGlimmerVisionStateCuda vis;

    int32_t* d_tokens = nullptr;
    int32_t* d_pos = nullptr;
    int32_t* d_real_T = nullptr;
    int32_t* d_out_ids = nullptr;
    __nv_bfloat16* d_hidden = nullptr;
    __nv_bfloat16* d_norm = nullptr;
    __nv_bfloat16* d_q = nullptr;
    __nv_bfloat16* d_k = nullptr;
    __nv_bfloat16* d_v = nullptr;
    __nv_bfloat16* d_gate = nullptr;
    __nv_bfloat16* d_attn_out = nullptr;
    __nv_bfloat16* d_sub_out = nullptr;
    __nv_bfloat16* d_mlp_gate_up = nullptr; // contiguous [2 * max_T * I] backing d_mlp_gate and d_mlp_up
    __nv_bfloat16* d_mlp_gate = nullptr;
    __nv_bfloat16* d_mlp_up = nullptr;
    __nv_bfloat16* d_mlp_act = nullptr;
    __nv_bfloat16* d_dequant_scratch = nullptr;
    __nv_bfloat16* d_lm_head_bf16 = nullptr;
    int lm_head_bf16_max_m_ = 0;
    float* d_logits_f32 = nullptr;
    float* h_logits_pinned_ = nullptr;
    float* d_t1_argmax_v = nullptr;
    int32_t* d_t1_argmax_i = nullptr;
    float* d_verify_argmax_v = nullptr;
    int32_t* d_verify_argmax_i = nullptr;
    float* d_lm_argmax_part_v = nullptr;
    int32_t* d_lm_argmax_part_i = nullptr;
    float* d_rope_inv_freq = nullptr;
    float rope_inv_freq_theta_ = 0.0f;
    float* d_tc_splitk_scratch = nullptr;
    size_t tc_splitk_scratch_floats_ = 0;
    float* d_gate_up_splitk = nullptr;
    size_t gate_up_splitk_floats_ = 0;
    __half* d_a_half_scaled = nullptr;
    __half* d_mlp_half_scaled = nullptr;
    uint8_t* d_ffn_x_fp4 = nullptr;
    uint8_t* d_ffn_x_sc = nullptr;
    uint8_t* d_ffn_act_fp4 = nullptr;
    uint8_t* d_ffn_act_sc = nullptr;
    float* d_w4a4_row_inv_alpha_a = nullptr;
    float* d_w4a4_row_inv_alpha_b = nullptr;
    MuseGlimmerCudaAttnSplitkScratch attn_splitk{};
    GqaKvAttnScratch gqa_attn_scratch{};
    GqaFp8KvSlot* d_slot_fp8_slots = nullptr;
    GqaFp8KvSlot* d_batch_fp8_slots = nullptr;
    GqaSealKvSlot* d_slot_sealkv_slots = nullptr;
    GqaSealKvSlot* d_batch_sealkv_slots = nullptr;
    SampledRowSummary* d_sampled_summaries = nullptr;
    SampledCand* d_sampled_cands = nullptr;
    SampledRowSummary* h_sampled_sums_pin = nullptr;
    SampledCand* h_sampled_cands_pin = nullptr;
    SparseDryEntry* d_sampled_dry_entries = nullptr;
    int32_t* d_sampled_dry_offsets = nullptr;

    int32_t* d_batch_positions = nullptr;
    int32_t* d_batch_slots = nullptr;
    int32_t* d_common_prefix_len = nullptr;
    int32_t* h_common_prefix_len_pinned = nullptr;
    __nv_bfloat16** d_slot_k_ptrs = nullptr;
    __nv_bfloat16** d_slot_v_ptrs = nullptr;
    __nv_bfloat16** d_batch_k_ptrs = nullptr;
    __nv_bfloat16** d_batch_v_ptrs = nullptr;
    uint8_t** d_slot_k_i2_ptrs = nullptr;
    uint8_t** d_slot_v_i2_ptrs = nullptr;
    __half** d_slot_k_sc_ptrs = nullptr;
    __half** d_slot_v_sc_ptrs = nullptr;
    __half** d_slot_mu_k_ptrs = nullptr;
    uint8_t** d_batch_k_i2_ptrs = nullptr;
    uint8_t** d_batch_v_i2_ptrs = nullptr;
    __half** d_batch_k_sc_ptrs = nullptr;
    __half** d_batch_v_sc_ptrs = nullptr;
    __half** d_batch_mu_k_ptrs = nullptr;
    std::vector<__nv_bfloat16*> h_batch_k_ptrs;
    std::vector<__nv_bfloat16*> h_batch_v_ptrs;

    MgSampleRowParams* d_sample_params = nullptr;
    MgSampleSplitvScratch sample_splitv_scratch_{};
    int32_t* d_pf_tok_off = nullptr;
    int32_t* d_pf_lens = nullptr;
    int32_t* d_pf_start_pos = nullptr;
    int2* d_pf_tile_meta = nullptr;
    int pf_tile_meta_cap_ = 0;
    int32_t* h_pf_meta_pinned = nullptr;
    int2* h_pf_tile_meta_pinned = nullptr;
    int32_t* d_dry_toks = nullptr;
    float* d_dry_vals = nullptr;
    size_t dry_buf_cap_ = 0;

    int32_t* h_tokens_pinned = nullptr;
    int32_t* h_prefill_tokens_pinned_ = nullptr;
    int32_t* h_prefill_meta_pinned_ = nullptr;
    int32_t* h_slots_pinned = nullptr;
    int32_t* h_positions_pinned = nullptr;
    int32_t* h_out_ids_pinned = nullptr;
    int32_t* h_verify_out_pinned = nullptr;
    MgSampleRowParams* h_sample_params_pinned = nullptr;
    int32_t* h_dry_toks_pinned = nullptr;
    float* h_dry_vals_pinned = nullptr;

    std::vector<cudaGraphExec_t> decode_graphs;
    std::vector<cudaGraphExec_t> batch_decode_graphs;
    std::vector<cudaGraphExec_t> batch_decode_logits_graphs;
    std::vector<cudaGraphExec_t> batch_decode_cascade_graphs;
    std::vector<cudaGraphExec_t> batch_decode_cascade_logits_graphs;
    std::vector<std::array<cudaGraphExec_t, 17>> verify_greedy_graphs;
    std::vector<std::array<cudaGraphExec_t, 17>> verify_logits_graphs;
    std::vector<std::array<cudaGraphExec_t, 3>> prefill_graphs;
    std::vector<std::array<bool, 3>> prefill_graph_failed_;
    std::vector<std::vector<int32_t>> slot_ngram_hist;
    std::vector<NgramGateState> slot_ngram_gate;
    std::vector<size_t> slot_ngram_pre_verify_len;
    MuseGlimmerDFlash2 df2;
    __nv_bfloat16* d_aux_taps = nullptr;
    int aux_stride = 0;
    __nv_bfloat16* d_pp_taps = nullptr;
    size_t d_pp_taps_bytes = 0;
    std::vector<uint16_t> df2_tap_layers_0based;
    std::vector<int> df2_precommitted_len;

    struct StageProfile {
        double embed_ms = 0.0;
        double norm_ms = 0.0;
        double qkvg_ms = 0.0;
        double attn_ms = 0.0;
        double oproj_ms = 0.0;
        double mlp_gu_ms = 0.0;
        double mlp_dn_ms = 0.0;
        double lm_head_ms = 0.0;
        int steps = 0;
    } prof;

    std::string gpu_name_;
    double vram_total_mib_ = 0.0;
    double model_load_s_ = 0.0;
    float logit_softcap_ = 20.0f;
    size_t kv_bytes_total_ = 0;
    size_t resident_budget_bytes = 0;
    size_t weight_bytes_total_ = 0;
    bool unified_memory_ = false;
    std::vector<void*> owned_allocs;
    std::vector<void*> owned_pinned_allocs;

    MuseGlimmerModel() {
        max_slots = 4;
        max_batch_tokens = 1024;
    }
    ~MuseGlimmerModel() override;

    std::string arch_name() const override { return "muse_glimmer"; }
    void load(const std::string& model_dir, int max_seq = 32768, int max_chunk = 1024, int n_slots = 4) override;
    void reset_cache(int slot_id = 0) override;
    int prefill_mega_chunk_size() const { return max_batch_tokens; }
    int inplace_prefix_max_truncate() const { return kvqsa_cfg.enabled() ? 0 : inplace_max_trunc_; }
    size_t kv_bytes_allocated() const { return kv_bytes_total_; }
    void fill_runtime_profile(RuntimeProfile& p) const;

    int32_t forward_and_greedy(const int32_t* h_tokens, int T, int start_pos, int slot_id = 0) override;
    void forward_logits(const int32_t* h_tokens, int T, int start_pos, std::vector<float>& h_logits, int slot_id = 0) override;
    bool batch_prefill_enabled() const {
        return use_batch_prefill && tp_size == 1 && !pp_cfg.enabled() && max_slots >= 2 && !df2.loaded &&
               decode_lt_lm_head_min_b != 1 && mg_prefill_cache_supported(kv_int2, kvqsa_loaded_ || bsa_loaded_);
    }
    bool batch_prefill_slice_supported(int rows) const {
        return mg_prefill_slice_supported_mode(rows, batch_prefill_mode);
    }
    int batch_prefill_max_seqs() const {
        return std::min(max_slots, max_batch_rows_);
    }
    bool batch_prefill_sampled_enabled() const {
        return batch_prefill_enabled() && radix_sampler &&
               d_sample_params != nullptr && h_sample_params_pinned != nullptr &&
               h_out_ids_pinned != nullptr;
    }
    void forward_batch_prefill_gpu(
        const int32_t* h_tokens, const int* h_offsets, const int* h_lens,
        const int* h_slots, const int* h_start_pos, int K, int T_total);
    void linear_proj_batch_reuse_dequant(
        const int* h_offsets, const int* h_lens, int K,
        const __nv_bfloat16* A, const MuseGlimmerNvfp4Weight& W, __nv_bfloat16* C,
        bool allow_nvfp4_ge256);
    void linear_proj_packed_bf16(
        int M, const __nv_bfloat16* A, const MuseGlimmerNvfp4Weight& W, __nv_bfloat16* C);
    void forward_batch_prefill_greedy(
        const int32_t* h_tokens, const int* h_offsets, const int* h_lens,
        const int* h_slots, const int* h_start_pos, int K, int T_total, int32_t* h_out_tokens);
    void forward_batch_prefill_logits(
        const int32_t* h_tokens, const int* h_offsets, const int* h_lens,
        const int* h_slots, const int* h_start_pos, int K, int T_total, std::vector<float>& h_logits_flat);
    bool forward_batch_prefill_sampled(
        const int32_t* h_tokens, const int* h_offsets, const int* h_lens,
        const int* h_slots, const int* h_start_pos, int K, int T_total,
        const float* temps, const float* top_ps, std::mt19937* const* rngs,
        int32_t* h_out_tokens,
        const int* top_ks = nullptr, const float* min_ps = nullptr);
    bool supports_tail_sampling() const override {
        return pp_cfg.enabled() && pp_cfg.role == PpRole::Head && pp_comm && !pp_comm->is_failed_over();
    }
    bool supports_solo_prefill_gpu_sample() const {
        return muse_glimmer_solo_prefill_gpu_sample_eligible(
            long_prefill_opts_.prefill_gpu_sample,
            tp_size, pp_cfg.enabled(), max_slots,
            cfg.vocab_size, cfg.unpadded_vocab_size, cfg.final_logit_softcapping,
            d_sample_params != nullptr && h_sample_params_pinned != nullptr &&
                d_out_ids != nullptr && h_out_ids_pinned != nullptr && d_logits_f32 != nullptr);
    }
    bool forward_prefill_sample_solo(
        const int32_t* h_tokens, int T, int start_pos,
        float temp, float top_p, int top_k, float min_p,
        std::mt19937& rng, int slot_id, int32_t& out_tok);
    bool supports_prefill_cpu_topk64() const {
        return mg_prefill_cpu_topk64_allowed(
            max_slots, tp_size, pp_cfg.enabled(),
            cfg.vocab_size, cfg.unpadded_vocab_size, prefill_cpu_topk64_);
    }
    int32_t forward_and_sample(
        const int32_t* h_tokens, int T, int start_pos,
        float temp, float top_p, int top_k, float min_p,
        std::mt19937& rng, int slot_id = 0) override;
    int32_t forward_and_sample_with_params(
        const int32_t* h_tokens, int T, int start_pos,
        const PpSamplingParams& sp, int slot_id = 0);

    using ModelBackend::forward_batch_decode_sampled;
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

    bool has_vision() const override { return vis.loaded; }
    bool preprocess_images(const json::Value& req, std::vector<PreprocessedImage>& images) const;
    void prepare_slot_vision(int slot_id, const std::vector<PreprocessedImage>& images,
                             const std::vector<int32_t>& prompt_ids, int32_t image_token_id) override;
    void clear_slot_vision(int slot_id) override;
    int vision_patch_size() const { return vis.loaded ? vis.cfg.patch_size : 14; }
    int vision_merge_size() const { return vis.loaded ? vis.cfg.merge_size : 2; }
    bool ssd_cache_enabled() const { return !ssd_cache_dir.empty(); }
    bool supports_slot_state_spill() const override;
    uint64_t slot_state_fingerprint() const override;
    bool export_slot_state(int slot_id, int valid_len, std::vector<uint8_t>& out) override;
    bool import_slot_state(int slot_id, int valid_len, const std::vector<uint8_t>& in) override;
    bool supports_ragged_prefill() const { return false; }
    int max_dspark_slots() const override { return (df2.loaded || (spec_ngram && draft_k > 0)) ? max_slots : 0; }
    int dspark_swa_window() const { return df2.loaded ? df2.window_size : 0; }
    int dspark_kv_cap() const { return df2.loaded ? df2.kv_cap : 0; }
    ElasticDecodePolicy elastic_decode_policy() const {
        auto pol = elastic_policy_for(ElasticModelFamily::MuseGlimmer, df2.loaded, spec_ngram);
        if (df2.loaded && df2.block_size > 1) {
            pol.max_solo_k = std::min(pol.max_solo_k, df2.block_size - 1);
        }
        return pol;
    }
    int effective_batch_draft_k(int batch_size, int requested_k, bool any_stochastic = false) const {
        return mg_cuda_effective_batch_draft_k(
            df2.loaded, spec_ngram, elastic_decode_policy(),
            batch_size, requested_k, any_stochastic, max_batch_tokens);
    }
    void set_slot_block_table(int, const int32_t*, int) override {}
    void set_common_prefix_pages(int pages) { common_prefix_pages = (use_cascade_prefix && pages >= 8) ? pages : 0; }
    void save_boundary_snapshot(int, int) override {}
    void restore_boundary_snapshot(int, int) override {}
    bool export_prefix_to_ssd(int, const std::vector<int64_t>&, int, const std::vector<int32_t>&, int) { return false; }
    bool import_prefix_from_ssd(const std::vector<int64_t>&, RadixPrefixCache&, PrefixMatch&) { return false; }
    void commit_dspark_context(int accepted_len, int start_pos, int slot_id = 0, int aux_tok_offset = 0) override;
    void commit_dspark_context_batch(const int32_t* counts, const int32_t* start_pos,
                                     const int32_t* slot_ids, const int32_t* aux_tok_offsets, int B) override {
        if (!counts || !start_pos || !slot_ids) return;
        for (int b = 0; b < B; ++b) {
            if (counts[b] > 0) {
                commit_dspark_context(counts[b], start_pos[b], slot_ids[b],
                                      aux_tok_offsets ? aux_tok_offsets[b] : 0);
            }
        }
    }
    bool spec_seed_history(int slot_id, const int32_t* toks, int n, bool reset = false);
    int effective_pp_spec_draft_k(int slot_id, int requested_k) {
        if (pp_cfg.enabled() && pp_cfg.role == PpRole::Head && tp_size == 1 &&
            pp_comm && !pp_comm->is_failed_over() && pp_wan_cfg.effective_spec_batch(true, true)) {
            return pp_spec_gate.effective_draft_k(slot_id, requested_k);
        }
        return requested_k;
    }
    int try_draft_tokens(int32_t anchor_tok, int anchor_pos, int num_draft, int32_t* h_out_drafts, int slot_id = 0);
    using ModelBackend::draft_tokens;
    using ModelBackend::draft_tokens_batch;
    using ModelBackend::forward_verify_greedy;
    using ModelBackend::forward_batch_verify_sampled;
    void draft_tokens(int32_t anchor_tok, int anchor_pos, int num_draft, int32_t* h_out_drafts, int slot_id = 0) override {
        draft_tokens(anchor_tok, anchor_pos, num_draft, h_out_drafts, slot_id, nullptr, nullptr);
    }
    void draft_tokens(int32_t anchor_tok, int anchor_pos, int num_draft, int32_t* h_out_drafts, int slot_id,
                      const DFlash2SelectParams* sel_params, DraftTokenDist* h_out_q = nullptr) {
        if (df2.loaded) {
            (void)df2.draft_tokens(anchor_tok, anchor_pos, num_draft, h_out_drafts, slot_id, sel_params, h_out_q);
        } else {
            (void)try_draft_tokens(anchor_tok, anchor_pos, num_draft, h_out_drafts, slot_id);
        }
    }
    void draft_tokens_batch(const int32_t* h_anchors, const int32_t* h_pos, const int32_t* h_slots,
                            int B_seq, int num_draft, int32_t* h_out_drafts) override {
        draft_tokens_batch(h_anchors, h_pos, h_slots, B_seq, num_draft, h_out_drafts, nullptr, nullptr);
    }
    void draft_tokens_batch(const int32_t* h_anchors, const int32_t* h_pos, const int32_t* h_slots,
                            int B_seq, int num_draft, int32_t* h_out_drafts,
                            const DFlash2SelectParams* h_sel_params,
                            DraftTokenDist* h_out_q = nullptr) {
        for (int b = 0; b < B_seq; ++b) {
            draft_tokens(h_anchors[b], h_pos[b], num_draft,
                         h_out_drafts + (size_t)b * (size_t)num_draft, h_slots[b],
                         h_sel_params ? &h_sel_params[b] : nullptr,
                         h_out_q ? (h_out_q + (size_t)b * (size_t)num_draft) : nullptr);
        }
    }
    void forward_verify_greedy(const int32_t* h_tokens, int L, int start_pos, int32_t* h_out_tokens) override {
        forward_verify_greedy(h_tokens, L, start_pos, h_out_tokens, 0, 0);
    }
    void forward_verify_greedy(const int32_t* h_tokens, int L, int start_pos, int32_t* h_out_tokens, int slot_id, int aux_tok_offset = 0);
    void forward_batch_verify_greedy(const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
                                     int B, int L, int32_t* h_out_tokens) override;
    SpecVerifyResult forward_verify_sampled(
        const int32_t* h_tokens, int L, int start_pos,
        float temp, float top_p, std::mt19937& rng,
        const std::vector<std::vector<std::pair<double, int32_t>>>* draft_dists = nullptr,
        int slot_id = 0, int top_k = 0) override {
        return forward_verify_sampled(
            h_tokens, L, start_pos, temp, top_p, rng,
            static_cast<const ThinkingBudgetTracker*>(nullptr),
            top_k, draft_dists, 0.0f, nullptr, slot_id, 0);
    }
    SpecVerifyResult forward_verify_sampled(
        const int32_t* h_tokens, int L, int start_pos,
        float temp, float top_p, std::mt19937& rng,
        const ThinkingBudgetTracker* think_tracker,
        int top_k = 0,
        const std::vector<std::vector<std::pair<double, int32_t>>>* draft_dists = nullptr,
        float min_p = 0.0f,
        const DryRepetitionTracker* dry_tracker = nullptr,
        int slot_id = 0,
        int aux_tok_offset = 0);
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
        for (int b = 0; b < B; ++b) {
            rollback_conv_states(h_accepted_lens[b], h_slot_ids[b]);
        }
    }
    template <typename... Args> void forward_ragged_prefill_greedy(Args&&...) {}
    void reset_profile() override;
    void print_profile() const override;
    void print_loop_stats() const {}
    void run_tp_worker_loop();
    void shutdown_tp_workers();
    void run_pp_worker_loop();

private:
    enum class MgTpOp : int32_t {
        Shutdown = 0,
        ResetCache = 1,
        ForwardGreedy = 2,
        ForwardLogits = 3,
        ForwardBatchDecodeGreedy = 4,
        ForwardBatchDecodeLogits = 5,
        PpForwardAct = 6,
        PpForwardBatchAct = 7,
        ForwardSampled = 8,
        ForwardBatchDecodeSampled = 9,
        PpRebalance = 10,
        ForwardVerifyGreedy = 11,
        ForwardBatchVerifyGreedy = 12,
        ForwardVerifySampled = 13,
        ForwardBatchVerifySampled = 14,
        RollbackConv = 15,
        SetSlotVision = 16,
        ClearSlotVision = 17,
        ForwardBatchDecodeLogitsGpuOnly = 18,
    };
    static_assert(static_cast<int32_t>(MgTpOp::RollbackConv) != static_cast<int32_t>(MgTpOp::SetSlotVision),
                  "MgTpOp values must be unique");
    static_assert(static_cast<int32_t>(MgTpOp::SetSlotVision) != static_cast<int32_t>(MgTpOp::ClearSlotVision),
                  "MgTpOp values must be unique");
    static_assert(static_cast<int32_t>(MgTpOp::ClearSlotVision) != static_cast<int32_t>(MgTpOp::ForwardBatchDecodeLogitsGpuOnly),
                  "MgTpOp values must be unique");
    struct MgTpCmd {
        MgTpOp op = MgTpOp::Shutdown;
        int32_t T = 0;
        int32_t start_pos = 0;
        int32_t slot_id = 0;
        uint32_t flags = 0;
    };
    void check_rdma_ok() const;
    void allreduce_sub_out_bf16(__nv_bfloat16* buf, size_t elems);
    void forward_verify_greedy_impl(
        const int32_t* h_tokens, int L, int start_pos, int32_t* h_out_tokens, int slot_id, int aux_tok_offset);
    void forward_verify_logits_gpu_only(
        const int32_t* h_tokens, int L, int start_pos, int slot_id, int aux_tok_offset);
    void clear_slot_vision_local(int slot_id);
    void set_slot_vision_local(
        int slot_id,
        const std::vector<muse_glimmer_vision::ImageSpan>& spans,
        const uint16_t* h_embeds,
        size_t total_rows);
    void* gpu_alloc(size_t bytes);
    MuseGlimmerVisionLinearCuda load_vision_linear_cuda(const std::string& prefix, int N, int K);
    void load_vision_cuda(const std::string& model_dir);
    void free_vision_runtime_cuda();
    void run_vision_linear_cuda(int M, const __nv_bfloat16* A, const MuseGlimmerVisionLinearCuda& W, __nv_bfloat16* C);
    __nv_bfloat16* encode_image_cuda(const PreprocessedImage& img);
    bool slot_vision_overlaps_cuda(int slot_id, int start_pos, int T) const;
    void splice_vision_rows_cuda(int slot_id, int start_pos, int T, int D);
    void gpu_free(void* ptr);
    void release_nvfp4_weight(MuseGlimmerNvfp4Weight& w);
    void* host_pinned_alloc(size_t bytes);
    void host_pinned_free(void* ptr);
    __nv_bfloat16* load_bf16_tensor(const std::string& name);
    MuseGlimmerNvfp4Weight load_nvfp4_tensor(const std::string& prefix, int N, int K, bool need_swiz = false, bool pad_n_128 = false);
    MuseGlimmerNvfp4Weight load_nvfp4_tensor_sharded(
        const std::string& prefix, int full_N, int full_K,
        int row_start, int local_N, int col_start, int local_K, bool need_swiz = false, bool pad_n_128 = false);
    void load_nvfp4_qkvg_fused_sharded(
        const std::string& lp, int full_Qdim, int full_KVdim, int D,
        int q_row_start, int Qdim, int kv_row_start, int KVdim,
        MuseGlimmerLayerWeightsCuda& lw);
    void load_nvfp4_gate_up_fused_sharded(
        const std::string& lp, int full_I, int D, int inter_row_start, int I,
        MuseGlimmerLayerWeightsCuda& lw);
    void reset_cache_local(int slot_id);
    int32_t forward_and_greedy_impl(const int32_t* h_tokens, int T, int start_pos, int slot_id);
    int32_t forward_and_sample_impl(const int32_t* h_tokens, int T, int start_pos, const PpSamplingParams& sp, int slot_id);
    void forward_logits_impl(const int32_t* h_tokens, int T, int start_pos, std::vector<float>& h_logits, int slot_id);
    void forward_batch_decode_greedy_impl(
        const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
        int B, int32_t* h_out_tokens);
    void forward_batch_decode_tail_sampled_impl(
        const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
        int B, const PpSamplingParams* sp, int32_t* h_out_tokens);
    void forward_batch_decode_logits_impl(
        const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
        int B, std::vector<float>& h_logits_flat);
    const Fp4LtPlan& ensure_fp4_lt_plan(
        int M_pad, int N, int K, const uint8_t* a_scale_ptr, const uint8_t* b_scale_ptr = nullptr,
        const void* a_ptr_opt = nullptr, const void* b_ptr_opt = nullptr, void* d_ptr_opt = nullptr);
    void prewarm_decode_lt_plans(int B);
    void prewarm_prefill_lt_plans(int T_bucket);
    void prewarm_verify_lm_head_lt_plan(int L);
    bool try_launch_short_prefill_graph(const int32_t* h_tokens, int T, int start_pos, int slot_id);
    void launch_t1_argmax_f32();
    void launch_verify_argmax_f32(int rows);
    void linear_proj(int M, const __nv_bfloat16* A, const MuseGlimmerNvfp4Weight& W, __nv_bfloat16* C,
                     const __half* pre_scaled_x = nullptr, bool force_coal256_v2 = false, int max_split_k = 4,
                     bool force_coal256_v3 = false, int* out_unreduced_sk = nullptr);
    void linear_proj_nvfp4_lt(int M, const __nv_bfloat16* A, const MuseGlimmerNvfp4Weight& W, __nv_bfloat16* C,
                              bool reuse_quant_x = false, const int32_t* d_real_M = nullptr,
                              const uint8_t* b_fp4_override = nullptr, const uint8_t* b_sc_swiz_override = nullptr);
    void ensure_pp_taps_buffer(size_t need_bytes);
    void scatter_remote_taps(const PpTapBundle& remote, int row_offset = 0);
    void collect_local_pp_taps(const std::vector<uint16_t>& local_taps, int num_rows, PpTapBundle& out);
    void forward_tokens_gpu(int T, int start_pos, int slot_id, bool graph_t1, bool all_logits = false,
                            int layer_begin = 0, int layer_end = -1, bool run_embed = true, bool run_lm_head = true,
                            int aux_tok_offset = 0, const std::vector<uint16_t>* pp_tap_layers = nullptr,
                            bool fused_greedy_argmax = false,
                            const int32_t* d_real_T = nullptr, const int32_t* d_pos_override = nullptr);
    void pp_local_failover_replay(const int32_t* h_tokens, int T, int start_pos, int slot_id, bool all_logits,
                                  bool force_full_replay = false);
    void forward_batch_decode_kernels_gpu(int B, int layer_begin = 0, int layer_end = -1,
                                          bool run_embed = true, bool run_lm_head = true,
                                          int aux_tok_offset = 0, const std::vector<uint16_t>* pp_tap_layers = nullptr,
                                          bool allow_lt = true, bool use_cascade = false,
                                          bool fused_greedy_argmax = false);
    void forward_batch_decode_gpu(const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
                                  int B, bool do_argmax,
                                  int layer_begin = 0, int layer_end = -1,
                                  bool run_embed = true, bool run_lm_head = true,
                                  bool record_ngram = true, int aux_tok_offset = 0,
                                  const std::vector<uint16_t>* pp_tap_layers = nullptr,
                                  bool allow_lt = true);
    std::string lm_prefix_;
    int sliding_kv_cap_ = 2048;
    int max_batch_rows_ = 16;
    uint64_t pp_bytes_per_layer_ = 1ull;

    bool load_pp_layer_range(int ls, int le, bool need_tail_head, uint64_t& out_used, uint64_t& out_total);
    void reset_cache_kv_only(int slot_id);
    void pp_record_slot_tokens(int slot_id, int start_pos, const int32_t* toks, int n);
    void pp_rollback_slot_state(int slot_id, int new_pos);
    void record_ngram_tokens(int slot_id, int start_pos, const int32_t* toks, int n);
    void pp_apply_rebalanced_range(int new_ls, int new_le, bool promoted_to_tail);
    void pp_enter_local_fallback_after_replay_failure(int active_slot_id);
    void pp_replay_slot_if_needed(int slot_id, int target_pos);
    int32_t pp_replay_slot_pipeline_greedy(int slot_id);
    void pp_replay_slot_pipeline_logits(int slot_id, std::vector<float>& h_logits);
    int32_t pp_replay_slot_pipeline_sampled(int slot_id, const PpSamplingParams& sp);
    void destroy_graphs();
};

}
