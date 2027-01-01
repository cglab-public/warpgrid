#pragma once
#include "ds_tp_comm.hpp"
#include "edit_copy_drafter.hpp"
#include "elastic_decode.hpp"
#include "gqa_kv_quant.hpp"
#include "rocm/gqa_kv_quant.hpp"
#include "model_backend.hpp"
#include "models/inkling/rocm/kernels.hpp"
#include "models/muse_glimmer/config.hpp"
#include "models/muse_glimmer/cpu_topk64.hpp"
#include "models/muse_glimmer/kvqsa.hpp"
#include "models/muse_glimmer/vision.hpp"
#include "models/muse_glimmer/rocm/dflash2.hpp"
#include "models/muse_glimmer/rocm/kernels.hpp"
#include "models/qwen4/rocm/kernels.hpp"
#include "ngram_drafter.hpp"
#include "pp_comm.hpp"
#include "pp_wan_scheduler.hpp"
#include "prefix_cache.hpp"
#include "runtime_profile.hpp"
#include "safetensors.hpp"
#include "sampling.hpp"
#include "speculative_driver.hpp"
#include <array>
#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#include <cstdint>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace ink {

struct MuseGlimmerNvfp4Weight {
    uint8_t* fp4 = nullptr;
    uint8_t* sc = nullptr;
    int N = 0;
    int K = 0;
    float global_scale = 1.0f;
    bool borrowed = false;
};

struct MuseGlimmerLayerWeightsRocm {
    bool is_sliding = true;
    float rope_theta = 500000.0f;
    int kv_cap = 2048;

    __hip_bfloat16* input_layernorm = nullptr;
    __hip_bfloat16* post_attention_layernorm = nullptr;
    __hip_bfloat16* pre_feedforward_layernorm = nullptr;
    __hip_bfloat16* post_feedforward_layernorm = nullptr;

    MuseGlimmerNvfp4Weight q_proj;
    MuseGlimmerNvfp4Weight k_proj;
    MuseGlimmerNvfp4Weight v_proj;
    MuseGlimmerNvfp4Weight gate_proj;
    MuseGlimmerNvfp4Weight qkvg_proj;
    MuseGlimmerNvfp4Weight o_proj;

    MuseGlimmerNvfp4Weight mlp_gate_proj;
    MuseGlimmerNvfp4Weight mlp_up_proj;
    MuseGlimmerNvfp4Weight mlp_gate_up_proj;
    MuseGlimmerNvfp4Weight mlp_down_proj;

    bool has_kvqsa = false;
    bool has_bsa = false;
    __hip_bfloat16* kvqsa_q_proj = nullptr;
    __hip_bfloat16* kvqsa_k_proj = nullptr;
    __hip_bfloat16* kvqsa_q_norm = nullptr;
    __hip_bfloat16* kvqsa_k_norm = nullptr;
};

struct MuseGlimmerSlotCacheRocm {
    std::vector<__hip_bfloat16*> k_caches;
    std::vector<__hip_bfloat16*> v_caches;
    std::vector<uint8_t*> k_caches_i2;
    std::vector<uint8_t*> v_caches_i2;
    std::vector<uint16_t*> k_scales_i2;
    std::vector<uint16_t*> v_scales_i2;
    std::vector<uint16_t*> mu_k_i2;
    std::vector<GqaFp8KvSlotRocm> fp8_slots;
    std::vector<GqaSealKvSlotRocm> sealkv_slots;
    std::vector<__hip_bfloat16*> kvqsa_k_tails;
    std::vector<__hip_bfloat16*> kvqsa_blk_caches;
    std::vector<__hip_bfloat16*> kvqsa_tail_snaps;
    std::vector<__hip_bfloat16*> bsa_blk_k;
};

struct MuseGlimmerVisionLinearRocm {
    enum class Kind { None, Bf16, MxFp8, NvFp4 };
    Kind kind = Kind::None;
    int N = 0;
    int K = 0;
    __hip_bfloat16* bf16 = nullptr;
    uint8_t* fp8 = nullptr;
    uint8_t* sc_u8 = nullptr;
    MuseGlimmerNvfp4Weight nvfp4;
};

struct MuseGlimmerVisionLayerRocm {
    __hip_bfloat16* norm1_w = nullptr;
    __hip_bfloat16* norm1_b = nullptr;
    __hip_bfloat16* norm2_w = nullptr;
    __hip_bfloat16* norm2_b = nullptr;
    MuseGlimmerVisionLinearRocm q_proj;
    MuseGlimmerVisionLinearRocm k_proj;
    MuseGlimmerVisionLinearRocm v_proj;
    MuseGlimmerVisionLinearRocm o_proj;
    __hip_bfloat16* q_bias = nullptr;
    __hip_bfloat16* k_bias = nullptr;
    __hip_bfloat16* v_bias = nullptr;
    __hip_bfloat16* o_bias = nullptr;
    MuseGlimmerVisionLinearRocm fc1;
    MuseGlimmerVisionLinearRocm fc2;
    __hip_bfloat16* fc1_bias = nullptr;
    __hip_bfloat16* fc2_bias = nullptr;
};

struct MuseGlimmerVisionSlotRocm {
    std::vector<muse_glimmer_vision::ImageSpan> spans;
    __hip_bfloat16* embeds = nullptr;
};

struct MuseGlimmerVisionCacheEntryRocm {
    uint64_t hash = 0;
    int tokens = 0;
    __hip_bfloat16* embeds = nullptr;
};

struct MuseGlimmerVisionStateRocm {
    bool loaded = false;
    muse_glimmer_vision::VisionConfig cfg;
    __hip_bfloat16* patch_w = nullptr;
    __hip_bfloat16* pos_emb = nullptr;
    __hip_bfloat16* ln_pre_w = nullptr;
    __hip_bfloat16* ln_pre_b = nullptr;
    __hip_bfloat16* ln_post_w = nullptr;
    __hip_bfloat16* ln_post_b = nullptr;
    std::vector<MuseGlimmerVisionLayerRocm> layers;
    MuseGlimmerVisionLinearRocm adapter_fc1;
    MuseGlimmerVisionLinearRocm adapter_fc2;
    MuseGlimmerVisionLinearRocm proj;
    __hip_bfloat16* d_w_deq = nullptr;
    std::vector<MuseGlimmerVisionSlotRocm> slots;
    std::vector<MuseGlimmerVisionCacheEntryRocm> cache;
};

class MuseGlimmerModel : public ModelBackend {
public:
    MuseGlimmerConfig cfg;
    SafetensorsFile st;
    hipStream_t stream = nullptr;
    hipblasHandle_t hipblas = nullptr;

    int inplace_max_trunc_ = 0;
    int tp_size = 1;
    int tp_rank = 0;
    std::string tp_master;
    DsTpNcclComm tp_comm;
    bool tp_workers_shutdown_ = false;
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
    std::array<PendVerifyScalar, kPendMaxVerifyPositions> h_pend_scalars_{};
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
        return (spec_pend && last_pend_scalars_len > 0) ? h_pend_scalars_.data() : nullptr;
    }
    bool disable_vision = false;
    bool kv_int2 = false;
    GqaKvDtype kv_dtype = GqaKvDtype::BF16;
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
    __hip_bfloat16* d_kvqsa_q = nullptr;
    __hip_bfloat16* d_kvqsa_k = nullptr;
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
    MuseGlimmerDFlash2Rocm df2;
    __hip_bfloat16* d_aux_taps = nullptr;
    int aux_taps_stride = 0;
    __hip_bfloat16* d_pp_taps = nullptr;
    size_t d_pp_taps_bytes = 0;
    std::vector<uint16_t> df2_tap_layers_0based;
    std::vector<int> df2_precommitted_len;

    MuseGlimmerNvfp4Weight embed_tokens;
    MuseGlimmerNvfp4Weight lm_head;
    __hip_bfloat16* final_norm = nullptr;
    std::vector<MuseGlimmerLayerWeightsRocm> layers;
    std::vector<MuseGlimmerSlotCacheRocm> slots;
    MuseGlimmerVisionStateRocm vis;

    int32_t* d_tokens = nullptr;
    int32_t* d_pos = nullptr;
    int32_t* d_out_ids = nullptr;
    __hip_bfloat16* d_hidden = nullptr;
    __hip_bfloat16* d_norm = nullptr;
    __hip_bfloat16* d_q = nullptr;
    __hip_bfloat16* d_k = nullptr;
    __hip_bfloat16* d_v = nullptr;
    __hip_bfloat16* d_gate = nullptr;
    __hip_bfloat16* d_attn_out = nullptr;
    __hip_bfloat16* d_sub_out = nullptr;
    __hip_bfloat16* d_mlp_gate_up = nullptr;
    __hip_bfloat16* d_mlp_gate = nullptr;
    __hip_bfloat16* d_mlp_up = nullptr;
    __hip_bfloat16* d_mlp_act = nullptr;
    __hip_bfloat16* d_dequant_scratch = nullptr;
    float* d_splitk_scratch = nullptr;
    size_t splitk_scratch_floats = 0;
    MuseGlimmerAttnSplitkScratch attn_splitk{};
    GqaKvAttnScratchRocm gqa_attn_scratch{};
    GqaFp8KvSlotRocm* d_batch_fp8_slots = nullptr;
    GqaSealKvSlotRocm* d_batch_sealkv_slots = nullptr;
    std::vector<GqaFp8KvSlotRocm> h_batch_fp8_slots;
    std::vector<GqaSealKvSlotRocm> h_batch_sealkv_slots;
    float* d_logits_f32 = nullptr;
    SampledRowSummary* d_sampled_summaries = nullptr;
    SampledCand* d_sampled_cands = nullptr;
    SampledRowSummary* h_sampled_sums_pin = nullptr;
    SampledCand* h_sampled_cands_pin = nullptr;
    SparseDryEntry* d_dry_entries = nullptr;
    int32_t* d_dry_offsets = nullptr;

    int32_t* d_batch_positions = nullptr;
    __hip_bfloat16** d_batch_k_ptrs = nullptr;
    __hip_bfloat16** d_batch_v_ptrs = nullptr;
    std::vector<__hip_bfloat16*> h_batch_k_ptrs;
    std::vector<__hip_bfloat16*> h_batch_v_ptrs;
    uint16_t** d_batch_pf_mu_ptrs = nullptr;
    uint8_t** d_batch_pf_k_ptrs = nullptr;
    uint8_t** d_batch_pf_v_ptrs = nullptr;
    uint16_t** d_batch_pf_ksc_ptrs = nullptr;
    uint16_t** d_batch_pf_vsc_ptrs = nullptr;
    std::vector<uint16_t*> h_batch_pf_mu_ptrs;
    std::vector<uint8_t*> h_batch_pf_k_ptrs;
    std::vector<uint8_t*> h_batch_pf_v_ptrs;
    std::vector<uint16_t*> h_batch_pf_ksc_ptrs;
    std::vector<uint16_t*> h_batch_pf_vsc_ptrs;

    bool use_hip_graph = true;
    std::vector<hipGraphExec_t> decode_graphs;
    std::vector<std::array<hipGraphExec_t, 17>> verify_graphs;
    std::vector<std::array<hipGraphExec_t, 17>> verify_logits_graphs;
    std::vector<hipGraphExec_t> batch_decode_graphs;
    std::vector<hipGraphExec_t> batch_cascade_graphs;
    std::vector<int> batch_cascade_prefix_lens;
    std::vector<std::vector<int32_t>> slot_tok_history;
    std::vector<bool> slot_tok_history_valid;
    std::vector<bool> slot_has_cached_vision;
    std::vector<std::vector<int32_t>> slot_ngram_hist;
    std::vector<NgramGateState> slot_ngram_gate;
    std::vector<size_t> slot_ngram_pre_verify_len;
    std::vector<EditCopyDrafter> slot_edit_copy;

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
    size_t weight_bytes_total_ = 0;
    bool unified_memory_ = false;
    int cu_count_ = 40;
    MuseGlimmerRocmPrefillOpts rocm_prefill_opts_;
    bool prefill_cpu_topk64_ = false;
    std::vector<void*> owned_allocs;

    MuseGlimmerModel() {
        max_slots = 4;
        max_batch_tokens = 512;
    }
    ~MuseGlimmerModel() override;

    std::string arch_name() const override { return "muse_glimmer"; }
    void load(const std::string& model_dir, int max_seq = 32768, int max_chunk = 512, int n_slots = 4) override;
    void reset_cache(int slot_id = 0) override;
    int prefill_mega_chunk_size() const { return max_batch_tokens; }
    int inplace_prefix_max_truncate() const { return kvqsa_cfg.enabled() ? 0 : inplace_max_trunc_; }
    size_t kv_bytes_allocated() const { return kv_bytes_total_; }
    void fill_runtime_profile(RuntimeProfile& p) const;

    int32_t forward_and_greedy(const int32_t* h_tokens, int T, int start_pos, int slot_id = 0) override;
    void forward_logits(const int32_t* h_tokens, int T, int start_pos, std::vector<float>& h_logits, int slot_id = 0) override;
    bool supports_tail_sampling() const override {
        return pp_cfg.enabled() && pp_cfg.role == PpRole::Head && pp_comm && !pp_comm->is_failed_over();
    }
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
    int max_dspark_slots() const override {
        if (df2.loaded) return df2.max_slots;
        return (spec_ngram && draft_k > 0) ? max_slots : 0;
    }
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
        if ((!df2.loaded && !spec_ngram) || batch_size != 1) return 0;
        return elastic_batch_draft_k(
            elastic_decode_policy(), batch_size, requested_k, any_stochastic, max_batch_tokens);
    }
    void set_slot_block_table(int, const int32_t*, int) override {}
    void set_common_prefix_pages(int) {}
    void save_boundary_snapshot(int, int) override {}
    void restore_boundary_snapshot(int, int) override {}
    bool export_prefix_to_ssd(int, const std::vector<int64_t>&, int, const std::vector<int32_t>&, int) { return false; }
    bool import_prefix_from_ssd(const std::vector<int64_t>&, RadixPrefixCache&, PrefixMatch&) { return false; }
    void commit_dspark_context(int accepted_len, int start_pos, int slot_id = 0, int aux_tok_offset = 0) override;
    void commit_dspark_context_batch(const int32_t* counts, const int32_t* start_pos,
                                     const int32_t* slot_ids, const int32_t* aux_tok_offsets, int B) override {
        if ((!df2.loaded && slot_edit_copy.empty()) || B <= 0) return;
        for (int b = 0; b < B; ++b) {
            commit_dspark_context(counts[b], start_pos[b], slot_ids[b],
                                  aux_tok_offsets ? aux_tok_offsets[b] : 0);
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
    int try_draft_edit_copy(int32_t anchor_tok, int anchor_pos, int max_k, int32_t* h_out_drafts, int slot_id = 0);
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
            return;
        }
        (void)try_draft_tokens(anchor_tok, anchor_pos, num_draft, h_out_drafts, slot_id);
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
        RollbackConv = 11,
    };
    struct MgTpCmd {
        MgTpOp op = MgTpOp::Shutdown;
        int32_t T = 0;
        int32_t start_pos = 0;
        int32_t slot_id = 0;
        uint32_t flags = 0;
    };
    void* gpu_alloc(size_t bytes);
    MuseGlimmerVisionLinearRocm load_vision_linear_rocm(const std::string& prefix, int N, int K);
    void load_vision_rocm(const std::string& model_dir);
    void free_vision_runtime_rocm();
    void run_vision_linear_rocm(int M, const __hip_bfloat16* A, const MuseGlimmerVisionLinearRocm& W, __hip_bfloat16* C);
    __hip_bfloat16* encode_image_rocm(const PreprocessedImage& img);
    bool slot_vision_overlaps_rocm(int slot_id, int start_pos, int T) const;
    void splice_vision_rows_rocm(int slot_id, int start_pos, int T, int D);
    void gpu_free(void* ptr);
    void release_nvfp4_weight(MuseGlimmerNvfp4Weight& w);
    __hip_bfloat16* load_bf16_tensor(const std::string& name);
    MuseGlimmerNvfp4Weight load_nvfp4_tensor(const std::string& prefix, int N, int K);
    MuseGlimmerNvfp4Weight load_nvfp4_tensor_sharded(
        const std::string& prefix, int full_N, int full_K,
        int row_start, int local_N, int col_start, int local_K);
    void load_nvfp4_qkvg_fused_sharded(
        const std::string& layer_prefix, int full_Qdim, int full_KVdim, int D,
        int q_row_start, int Qdim, int kv_row_start, int KVdim,
        MuseGlimmerLayerWeightsRocm& lw);
    void load_nvfp4_gate_up_fused_sharded(
        const std::string& layer_prefix, int full_I, int D,
        int inter_start, int I,
        MuseGlimmerLayerWeightsRocm& lw);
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
    void linear_proj(int M, const __hip_bfloat16* A, const MuseGlimmerNvfp4Weight& W, __hip_bfloat16* C);
    void ensure_pp_taps_buffer(size_t need_bytes);
    void scatter_remote_taps(const PpTapBundle& remote, int row_offset = 0);
    void collect_local_pp_taps(const std::vector<uint16_t>& local_taps, int num_rows, PpTapBundle& out);
    void forward_tokens_gpu(int T, int start_pos, int slot_id, bool graph_t1, bool all_logits = false,
                            int layer_begin = 0, int layer_end = -1, bool run_embed = true, bool run_lm_head = true,
                            int aux_tok_offset = 0, const std::vector<uint16_t>* pp_tap_layers = nullptr);
    void pp_local_failover_replay(const int32_t* h_tokens, int T, int start_pos, int slot_id, bool all_logits,
                                  bool force_full_replay = false);
    void forward_batch_decode_kernels_gpu(int B, int layer_begin = 0, int layer_end = -1,
                                          bool run_embed = true, bool run_lm_head = true,
                                          int aux_tok_offset = 0, const std::vector<uint16_t>* pp_tap_layers = nullptr,
                                          int common_prefix_len = 0);
    void forward_batch_decode_gpu(const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
                                  int B, bool do_argmax,
                                  int layer_begin = 0, int layer_end = -1,
                                  bool run_embed = true, bool run_lm_head = true,
                                  bool record_ngram = true, int aux_tok_offset = 0,
                                  const std::vector<uint16_t>* pp_tap_layers = nullptr);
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
