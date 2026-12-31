#pragma once
#include "elastic_decode.hpp"
#include "fitq2_loader.hpp"
#include "model_backend.hpp"
#include "models/hy4_flash/batch_plan.hpp"
#include "models/hy4_flash/config.hpp"
#include "models/hy4_flash/dfly_config.hpp"
#include "models/hy4_flash/fitq2_layout.hpp"
#include "models/hy4_flash/rocm/kernels.hpp"
#include "models/hy4_flash/vision.hpp"
#include "models/qwen4/fitq_weights.hpp"
#include "runtime_profile.hpp"
#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <tuple>
#include <vector>

namespace ink {

/** Throws with the HIP error text when a call fails. */
inline void hy4_hip_check(hipError_t err, const char* what) {
    if (err != hipSuccess) throw std::runtime_error(std::string("Hy4Flash HIP error in ") + what + ": " + hipGetErrorString(err));
}

/** Largest number of packed decode or verify rows, and of rows whose draft context is kept after a forward pass. */
inline constexpr int kHy4RocmPackedRows = 32;

/** FP32 score elements shared by attention and IndexPool selection. */
inline constexpr size_t kHy4RocmScoreFloats = size_t{64} << 20;

/** Input-major FITQ 2.0 matrix `[rows, cols]` with an input rotation and no output rotation. */
struct Hy4RocmLinear {
    const uint32_t* streams = nullptr;
    const uint16_t* srow = nullptr;
    const uint32_t* signs = nullptr;
    uint32_t code_id = 0u;
    uint32_t rot_in = 1u;
    float unit = 0.0f;
    float centre = 0.0f;
    int rows = 0;
    int cols = 0;
};

/** iHC gating weights of one decoder sub-block. */
struct Hy4RocmHcWeights {
    float* fn = nullptr;
    float* scale = nullptr;
    float* base = nullptr;
};

/** MLA weights of one decoder or draft layer. `kv_b` is the unrotated BF16 matrix `[heads * (qk_nope + v), kv_rank]`. */
struct Hy4RocmAttention {
    int heads = 32;
    __hip_bfloat16* input_norm = nullptr;
    __hip_bfloat16* post_norm = nullptr;
    Hy4RocmLinear q_a;
    __hip_bfloat16* q_a_norm = nullptr;
    Hy4RocmLinear q_b;
    Hy4RocmLinear kv_a;
    __hip_bfloat16* kv_a_norm = nullptr;
    __hip_bfloat16* kv_b = nullptr;
    Hy4RocmLinear gate;
    Hy4RocmLinear o_proj;
    __hip_bfloat16* post_proj_norm = nullptr;
    float* sink = nullptr;
};

/** SwiGLU feed-forward weights. */
struct Hy4RocmMlp {
    Hy4RocmLinear gate;
    Hy4RocmLinear up;
    Hy4RocmLinear down;
};

/** IndexPool weights of one full-attention layer. */
struct Hy4RocmIndexer {
    __hip_bfloat16* query = nullptr;
    __hip_bfloat16* head_weight = nullptr;
    __hip_bfloat16* token_key = nullptr;
    __hip_bfloat16* token_key_norm = nullptr;
    float* key_value = nullptr;
    float* key_gate = nullptr;
    float* ape = nullptr;
    float* key_norm = nullptr;
};

/** Routed experts, router and latent projections of one MoE layer. */
struct Hy4RocmMoe {
    __hip_bfloat16* router = nullptr;
    float* router_bias = nullptr;
    Hy4RocmLinear latent_down;
    Hy4RocmLinear latent_up;
    Qwen4FitqExpertDesc* descs = nullptr;
    uint32_t* gu_streams = nullptr;
    uint16_t* gu_srow = nullptr;
    uint32_t* gu_signs = nullptr;
    uint32_t* dn_streams = nullptr;
    uint16_t* dn_srow = nullptr;
    uint32_t* dn_signs = nullptr;
    uint32_t gu_rot_in = 1u;
    uint32_t dn_rot_in = 1u;
};

/** Hash table, projections and hash parameters of one Engram layer. `proj` stacks the per-stream keys, then the value. */
struct Hy4RocmEngram {
    bool present = false;
    int64_t rows = 0;
    uint8_t* table = nullptr;
    uint16_t* table_scale = nullptr;
    __hip_bfloat16* head_norms = nullptr;
    __hip_bfloat16* proj = nullptr;
    __hip_bfloat16* proj_bias = nullptr;
    __hip_bfloat16* key_norm = nullptr;
    __hip_bfloat16* query_norm = nullptr;
    __hip_bfloat16* pre_gamma = nullptr;
    __hip_bfloat16* hc_scales = nullptr;
    std::vector<int64_t> primes;
    std::vector<int64_t> offsets;
    std::vector<int64_t> multipliers;
};

/** Weights of one decoder layer. */
struct Hy4RocmLayer {
    bool swa = false;
    bool dense = false;
    Hy4RocmHcWeights hc_attn;
    Hy4RocmHcWeights hc_mlp;
    Hy4RocmEngram engram;
    Hy4RocmAttention attn;
    Hy4RocmIndexer indexer;
    Hy4RocmMlp mlp;
    __hip_bfloat16* mlp_norm = nullptr;
    Hy4RocmMoe moe;
};

/** DFly2.1 weights. The draft shares the target's embedding and output head. */
struct Hy4RocmDfly {
    bool loaded = false;
    Hy4FlashDFlyConfig cfg;
    std::vector<Hy4RocmAttention> attn;
    std::vector<Hy4RocmMlp> mlp;
    __hip_bfloat16* final_norm = nullptr;
    __hip_bfloat16* enorm = nullptr;
    __hip_bfloat16* hnorm = nullptr;
    __hip_bfloat16* eh_proj = nullptr;
    __hip_bfloat16* gate = nullptr;
    __hip_bfloat16* gate1 = nullptr;
    __hip_bfloat16* gate2 = nullptr;
    __hip_bfloat16* lc_hidden_norm = nullptr;
    __hip_bfloat16* lc_embed_norm = nullptr;
    __hip_bfloat16* lc_gate = nullptr;
    __hip_bfloat16* lc_up = nullptr;
    __hip_bfloat16* lc_down = nullptr;
    __hip_bfloat16* lc_out = nullptr;
    std::vector<float> lc_slot_scale;
    __hip_bfloat16* conf_w = nullptr;
    float* conf_b = nullptr;
};

/** Vision tower and projector weights. */
struct Hy4RocmVision {
    bool loaded = false;
    hy4_vision::VisionConfig cfg;
    std::vector<hy4_rocm::Hy4VitBlock> blocks;
    __hip_bfloat16* patch_w = nullptr;
    __hip_bfloat16* patch_b = nullptr;
    __hip_bfloat16* position = nullptr;
    __hip_bfloat16* merger_norm = nullptr;
    __hip_bfloat16* proj0_w = nullptr;
    __hip_bfloat16* proj0_b = nullptr;
    __hip_bfloat16* proj2_w = nullptr;
    __hip_bfloat16* proj2_b = nullptr;
    __hip_bfloat16* newline = nullptr;
};

/** Encoded image rows `[tokens, hidden]` in GTT. */
struct Hy4RocmImage {
    uint64_t hash = 0u;
    int tokens = 0;
    __hip_bfloat16* rows = nullptr;
    Hy4RocmImage() = default;
    Hy4RocmImage(const Hy4RocmImage&) = delete;
    Hy4RocmImage& operator=(const Hy4RocmImage&) = delete;
    ~Hy4RocmImage();
};

/** Token history, rotary positions, images and draft context of one slot. */
struct Hy4RocmSlot {
    std::vector<int32_t> tokens;
    std::vector<int32_t> thw;
    int rope_delta = 0;
    std::vector<hy4_vision::ImageSpan> spans;
    std::vector<std::shared_ptr<Hy4RocmImage>> images;
    __hip_bfloat16* target_hidden = nullptr;
    std::vector<int32_t*> target_topk;
    int target_topk_len = 0;
};

/** Sampling parameters of one slot in a packed speculative verify. */
struct Hy4RocmRowSampler {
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
 * Single-device ROCm engine for FITQ 2.0 Hy4.1-flash checkpoints with DFly2.1 drafting and vision. Weights and KV live
 * in VRAM; scratch, encoded images and any Engram table that does not fit in VRAM live in GTT.
 */
class Hy4FlashModel : public ModelBackend {
public:
    Hy4FlashConfig cfg;
    Hy4RocmDfly dfly;
    Hy4RocmVision vision;
    int tp_rank = 0;
    int tp_size = 1;
    std::string tp_master;
    int max_chunk = 1024;
    bool kv_fp8 = true;
    std::string ssd_cache_dir;
    double ssd_cache_gb = 8.0;
    std::string model_dir_;

    Hy4FlashModel() = default;
    ~Hy4FlashModel() override;
    Hy4FlashModel(const Hy4FlashModel&) = delete;
    Hy4FlashModel& operator=(const Hy4FlashModel&) = delete;

    std::string arch_name() const override { return "hy_v4_flash"; }
    void load(const std::string& model_path, int max_seq = 262144, int max_chunk_in = 1024, int n_slots = 1) override;
    void reset_cache(int slot_id = 0) override;

    /** Returns true when DFly2.1 drafting is enabled and loaded. */
    bool dfly_active() const noexcept { return draft_k > 0 && dfly.loaded; }
    int max_dspark_slots() const override { return dfly_active() ? max_slots : 0; }

    bool has_vision() const override { return vision.loaded; }
    int vision_patch_size() const noexcept { return vision.cfg.patch; }
    int vision_merge_size() const noexcept { return vision.cfg.merge; }

    /** Decodes and preprocesses the images of a chat request with the model's own processor rules. */
    bool preprocess_images(const json::Value& req, std::vector<PreprocessedImage>& images) const;
    void prepare_slot_vision(
        int slot_id, const std::vector<PreprocessedImage>& images, const std::vector<int32_t>& prompt_ids,
        int32_t image_token_id) override;
    void prepare_slot_mrope(
        int slot_id, const std::vector<PreprocessedImage>& images, const std::vector<int32_t>& prompt_ids,
        int32_t image_token_id);
    void clear_slot_vision(int slot_id) override;
    /** Runs the vision tower, or returns the cached rows of an image with the same content hash. */
    std::shared_ptr<Hy4RocmImage> encode_image(const PreprocessedImage& image);

    int32_t forward_and_greedy(const int32_t* h_tokens, int T, int start_pos, int slot_id = 0) override;
    void forward_logits(
        const int32_t* h_tokens, int T, int start_pos, std::vector<float>& h_logits, int slot_id = 0) override;
    void forward_batch_decode_greedy(
        const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions, int B, int32_t* h_out_tokens) override;
    void forward_batch_decode_logits(
        const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions, int B, std::vector<float>& h_logits_flat);
    void forward_batch_decode_sampled(
        const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions, int B, const float* temps,
        const float* top_ps, std::mt19937* const* rngs, const ThinkingBudgetTracker* const* think_trackers,
        int32_t* h_out_tokens, const int* top_ks = nullptr, const float* min_ps = nullptr,
        const DryRepetitionTracker* const* dry_trackers = nullptr);

    using ModelBackend::draft_tokens;
    using ModelBackend::draft_tokens_batch;
    using ModelBackend::forward_batch_decode_sampled;
    using ModelBackend::forward_batch_verify_sampled;
    using ModelBackend::forward_verify_greedy;
    using ModelBackend::forward_verify_sampled;
    void draft_tokens(int32_t anchor_tok, int anchor_pos, int k, int32_t* h_out_drafts, int slot_id = 0) override;
    void draft_tokens(
        int32_t anchor_tok, int anchor_pos, int k, int32_t* h_out_drafts, int slot_id, const DFlash2SelectParams* sel_params,
        DraftTokenDist* h_out_q);
    void draft_tokens_batch(
        const int32_t* h_anchors, const int32_t* h_positions, const int32_t* h_slots, int B, int k, int32_t* h_out_drafts,
        const DFlash2SelectParams* sel_params = nullptr, DraftTokenDist* h_out_q = nullptr);
    void forward_verify_greedy(const int32_t* h_tokens, int T, int start_pos, int32_t* h_out_tokens) override;
    void forward_verify_greedy(const int32_t* h_tokens, int T, int start_pos, int32_t* h_out_tokens, int slot_id);
    SpecVerifyResult forward_verify_sampled(
        const int32_t* h_tokens, int T, int start_pos, float temperature, float top_p, std::mt19937& rng,
        const ThinkingBudgetTracker* think_tracker, int top_k = 0,
        const std::vector<std::vector<std::pair<double, int32_t>>>* q_dists = nullptr, float min_p = 0.0f,
        const DryRepetitionTracker* dry_tracker = nullptr, int slot_id = 0);
    void forward_batch_verify_greedy(
        const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions, int B, int L,
        int32_t* h_out_tokens) override;
    void forward_batch_verify_ragged_greedy(
        const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions, const int32_t* h_lens, int B,
        int32_t* h_out_tokens) override;
    void forward_batch_verify_sampled(
        const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions, int B, int L, const float* temps,
        const float* top_ps, std::mt19937* const* rngs, const ThinkingBudgetTracker* const* think_trackers,
        SpecVerifyResult* h_out_results, const int* top_ks = nullptr,
        const std::vector<std::vector<std::pair<double, int32_t>>>* const* q_dists = nullptr, const float* min_ps = nullptr,
        const DryRepetitionTracker* const* dry_trackers = nullptr);

    int effective_batch_draft_k(int B, int k, bool = false) const noexcept {
        if (!dfly_active() || B <= 0 || k <= 0) return 0;
        return std::max(0, std::min({k, draft_k, kHy4RocmPackedRows / B - 1}));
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
    /** Most prompt tokens that the server reads between two decode steps while a slot writes; reading them takes less than 3 s. */
    int prefill_tokens_while_decoding() const noexcept { return std::min(max_chunk, 1024); }
    void set_common_prefix_pages(int) {}
    void set_next_forward_is_prefill(bool) {}
    void set_prefill_tail_remaining(int) {}
    bool spec_seed_history(int, const int32_t*, int) { return false; }
    void spec_seed_history(int, const std::vector<int32_t>&) {}
    template <typename... Args> bool export_prefix_to_ssd(Args&&...) { return false; }
    template <typename... Args> bool import_prefix_from_ssd(Args&&...) { return false; }
    template <typename... Args> void forward_ragged_prefill_greedy(Args&&...) {}
    template <typename... Args> void rollback_conv_states_batch(Args&&...) {}
    void run_tp_worker_loop() {}
    void shutdown_tp_workers() {}

    /**
     * Clears the stage times. `profile_stages` or `WARPGRID_HY4_PROFILE=1` turns the profile on, which then waits after every
     * stage. Times that are still there at the end are printed by the destructor.
     */
    void reset_profile() override;
    void print_profile() const override;

private:
    using Bf16 = __hip_bfloat16;
    struct Bump;

    hipStream_t stream_ = nullptr;
    hipStream_t aux_stream_ = nullptr;
    hipEvent_t fork_ev_ = nullptr;
    hipEvent_t join_ev_ = nullptr;
    bool capturing_graph_ = false;
    std::vector<void*> vram_allocs_;
    std::vector<void*> gtt_allocs_;
    size_t vram_bytes_ = 0u;
    size_t gtt_bytes_ = 0u;
    char* small_block_ = nullptr;
    size_t small_left_ = 0u;
    std::map<std::string, uint32_t*> signs_;

    Bf16* embed_ = nullptr;
    Hy4RocmHcWeights hc_head_;
    Bf16* final_norm_ = nullptr;
    Hy4RocmLinear lm_head_;
    std::vector<Hy4RocmLayer> layers_;
    std::vector<int32_t> engram_map_;
    int32_t engram_pad_mapped_ = 0;
    std::vector<int32_t> hash_scratch_;

    std::vector<Hy4RocmSlot> slots_;
    std::vector<std::shared_ptr<Hy4RocmImage>> image_cache_;
    std::vector<hy4_rocm::Hy4KvView*> kv_views_;
    std::vector<hy4_rocm::Hy4IndexView*> index_views_;
    std::vector<std::vector<hy4_rocm::Hy4KvView>> host_kv_views_;
    std::vector<std::vector<hy4_rocm::Hy4IndexView>> host_index_views_;

    struct Io {
        int32_t* tokens = nullptr;
        int32_t* pos = nullptr;
        int32_t* slot = nullptr;
        int32_t* thw = nullptr;
        int32_t* group_thw = nullptr;
        int32_t* iota = nullptr;
        int32_t* zeros = nullptr;
        uint8_t* skip = nullptr;
        int32_t* hashes = nullptr;
        int32_t* argmax = nullptr;
        int32_t* order = nullptr;
        float* conf = nullptr;
        float* logits = nullptr;
    } io_;

    struct Scratch {
        Bf16* hc_res = nullptr;
        uint32_t ld_res = 0;
        float* hc_post = nullptr;
        Bf16* h = nullptr;
        Bf16* norm = nullptr;
        float* rot_h = nullptr;
        float* rot = nullptr;
        Bf16* q_a = nullptr;
        Bf16* q_b = nullptr;
        Bf16* kv_a = nullptr;
        Bf16* q_mla = nullptr;
        Bf16* attn_lat = nullptr;
        Bf16* attn_v = nullptr;
        Bf16* attn_gate = nullptr;
        Bf16* sub_out = nullptr;
        Bf16* idx_q = nullptr;
        Bf16* idx_w = nullptr;
        Bf16* idx_k = nullptr;
        int32_t* topk = nullptr;
        float* scores = nullptr;
        void* run_keys = nullptr;
        size_t run_keys_bytes = 0u;
        Bf16* mlp_gate = nullptr;
        Bf16* mlp_up = nullptr;
        Bf16* mlp_act = nullptr;
        Bf16* shared_out = nullptr;
        float* router = nullptr;
        int32_t* moe_ids = nullptr;
        float* moe_weights = nullptr;
        Bf16* latent = nullptr;
        __hip_bfloat16* expert_act = nullptr;
        float* act_rot = nullptr;
        __hip_bfloat16* expert_out = nullptr;
        Bf16* engram_x = nullptr;
        Bf16* engram_proj = nullptr;
        int32_t* captured_topk = nullptr;
        Bf16* draft_kv = nullptr;
        hy4_rocm::Hy4KvView* draft_view = nullptr;
        int32_t* reuse = nullptr;
        Bf16* combined = nullptr;
        Bf16* fused = nullptr;
        Bf16* target = nullptr;
        Bf16* prev_embed = nullptr;
        Bf16* lc_act = nullptr;
        Bf16* lc_low = nullptr;
        float* draft_logits = nullptr;
    } s_;
    struct VitScratch {
        float* patches = nullptr;
        float* positions = nullptr;
        float* x = nullptr;
        float* work = nullptr;
    } vit_;
    int vit_tile_rows_ = 256;
    char* scratch_base_ = nullptr;
    size_t scratch_bytes_ = 0u;
    bool scratch_in_vram_ = false;
    const uint32_t* rotated_signs_ = nullptr;

    struct Stage {
        double ms = 0.0;
        int count = 0;
    };
    std::map<std::string, Stage> stages_;
    struct DraftGraphKey {
        int G = 0;
        int k_eff = 0;
        int key_bucket = 0;
        uint64_t reuse_mask = 0ull;
        bool confidence = false;
        std::array<int32_t, 4> slots = {-1, -1, -1, -1};
        bool operator<(const DraftGraphKey& o) const noexcept {
            return std::tie(G, k_eff, key_bucket, reuse_mask, confidence, slots) <
                   std::tie(o.G, o.k_eff, o.key_bucket, o.reuse_mask, o.confidence, o.slots);
        }
    };
    std::map<uint64_t, hipGraphExec_t> forward_graphs_;
    std::map<DraftGraphKey, hipGraphExec_t> draft_graphs_;
    const void* moe_group_counts_ptr_ = nullptr;
    bool use_hip_graph_ = true;
    long profiled_rows_ = 0;
    int run_slot_ = -1;
    int run_pos_ = 0;
    double stage_mark_ = 0.0;

    void destroy_graphs();

    void* vram_alloc(size_t bytes);
    void* gtt_alloc(size_t bytes);
    void* table_alloc(size_t bytes);
    void sync();
    void mark(const char* stage);
    hy4_rocm::Hy4StageHook stage_hook();

    void plan_runtime(const fitq2::Fitq2Manifest& manifest);
    void allocate_runtime();
    void layout_text(Bump& io, Bump& scratch);
    void layout_vision(Bump& scratch);
    template <typename T> T* upload(const T* data, size_t count);
    Bf16* load_bf16(const fitq2::Fitq2ModelArchive& ar, const std::string& name);
    Bf16* load_bf16_stack(const fitq2::Fitq2ModelArchive& ar, const std::vector<std::string>& names);
    float* load_f32(const fitq2::Fitq2ModelArchive& ar, const std::string& name);
    uint32_t* load_signs(const fitq2::Fitq2ModelArchive& ar, const std::string& name);
    Hy4RocmLinear load_linear(const fitq2::Fitq2ModelArchive& ar, const std::string& name);
    Bf16* load_unrotated(const fitq2::Fitq2ModelArchive& ar, const std::string& name);
    Hy4RocmAttention load_attention(const fitq2::Fitq2ModelArchive& ar, const std::string& prefix, int heads);
    Hy4RocmMlp load_mlp(const fitq2::Fitq2ModelArchive& ar, const std::string& prefix);
    void load_layer(const fitq2::Fitq2ModelArchive& ar, int layer);
    void load_engram_table(const fitq2::Fitq2ModelArchive& ar, int layer);
    void load_dfly(const fitq2::Fitq2ModelArchive& ar);
    void load_vision(const fitq2::Fitq2ModelArchive& ar);

    bool fp8_layer(int layer) const noexcept { return kv_fp8 && !cfg.is_swa_layer(layer); }
    hy4_rocm::Hy4MlaDims mla_dims(int heads, float theta) const;
    void linear(const Hy4RocmLinear& w, const Bf16* x, int T, Bf16* y_bf16, float* y_f32 = nullptr, uint32_t ldx = 0u, uint32_t ldy = 0u);
    void linear_norm(const Hy4RocmLinear& w, int T, Bf16* y, uint32_t ldy = 0u);
    void write_rope(int slot_id, int pos, int32_t* thw) const;
    void write_rows(const hy4_flash_batch::RowPlan& plan);
    void embed_rows(const hy4_flash_batch::RowPlan& plan);
    void forward_rows(const hy4_flash_batch::RowPlan& plan, int first_logit_row);
    void engram_block(const Hy4RocmEngram& eg, int ordinal, int T);
    void attention_block(int layer, hy4_rocm::Hy4Rows rows, int max_end);
    const int32_t* index_block(int layer, hy4_rocm::Hy4Rows rows, int max_end);
    void mlp_block(const Hy4RocmMlp& mlp, int T, Bf16* out, bool add_to_out = false);
    void moe_block(const Hy4RocmMoe& moe, const Hy4RocmMlp& shared, int T);
    void commit_row(int slot_id, int committed_len, int row, int n_rows);
    hy4_flash_batch::RowPlan prefill(const int32_t* h_tokens, int T, int start_pos, int slot_id);
    void check_slot(int slot_id) const;
    template <typename F>
    void for_each_group(
        const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions, const int32_t* h_lens, int B, F&& f);

    void draft_group(
        const std::vector<int>& group, const int32_t* h_anchors, const int32_t* h_positions, const int32_t* h_slots, int k,
        int k_eff, int32_t* h_out_drafts, DraftTokenDist* h_out_q);
    void draft_attention(
        int layer, const std::vector<int>& group, const int32_t* h_positions, const int32_t* h_slots, int Q,
        hy4_rocm::Hy4Rows rows, hy4_rocm::Hy4Rows block_rows);
};

/** Hands out aligned sub-buffers of one allocation. With a null base it only counts bytes. */
struct Hy4FlashModel::Bump {
    char* base = nullptr;
    size_t used = 0u;

    template <typename T>
    T* take(size_t count) {
        const size_t at = used;
        used = (used + count * sizeof(T) + 255u) & ~size_t{255};
        return base != nullptr ? reinterpret_cast<T*>(base + at) : nullptr;
    }
};

}
