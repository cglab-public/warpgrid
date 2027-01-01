#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dispatch/dispatch.h>
#include "dflash2/config.hpp"
#include "models/muse_glimmer/metal/model.hpp"
#include "models/muse_glimmer/metal/slot_state_blit.hpp"
#include "models/muse_glimmer/slot_state_format.hpp"
#include "models/muse_glimmer/vision.hpp"
#include "hicache_policy.hpp"
#include "pinforge_kv.hpp"
#ifdef WARPGRID_METAL_PRECOMPILED
#include "metal/kernels_metallib_embed.hpp"
#else
#include "metal/kernels_source_embed.hpp"
#endif
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace ink {

namespace {

inline float mg_bf16_bits_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

struct GemvParams { uint32_t M; uint32_t N; uint32_t K; uint32_t out_fp32; };
struct Q4ElemParams { uint32_t n; };
struct Q4Df2ConcatParams { uint32_t T; uint32_t D; uint32_t stack_stride; uint32_t n_taps; };
struct Q4Df2RingKvParams { uint32_t T; uint32_t start_pos; uint32_t cap; uint32_t kv_dim; };
struct Df2RmsParams { uint32_t T; uint32_t D; float eps; };
struct Df2QkRopeParams { uint32_t start_pos; uint32_t T; uint32_t n_heads; uint32_t head_dim; float rope_theta; float eps; };
struct Df2ConvParams { uint32_t T; uint32_t D; uint32_t group_size; uint32_t half_idx; };
struct Df2DraftAttnParams {
    uint32_t anchor_pos; uint32_t B; uint32_t cap; uint32_t is_local;
    uint32_t window_size; uint32_t n_heads; uint32_t n_kv_heads; uint32_t head_dim;
};
struct Df2TopKSplitParams { uint32_t M; uint32_t V; uint32_t num_splits; };

struct MgVisPosParams { uint32_t N; uint32_t D; };
struct MgVisLnParams { uint32_t N; uint32_t D; float eps; };
struct MgVisBiasActParams { uint32_t N; uint32_t D; uint32_t has_bias; uint32_t apply_gelu; uint32_t has_residual; };
struct MgVisRopeParams { uint32_t N; uint32_t H; uint32_t HD; };
struct MgVisAttnParams { uint32_t N; uint32_t H; uint32_t HD; uint32_t num_segs; float scale; };
struct MgVisShuffleParams { uint32_t M; uint32_t D; uint32_t f2; };
struct MgVisSpliceParams { uint32_t dst_row; uint32_t src_row; uint32_t count; uint32_t D; };

struct MgEmbedParams {
    uint32_t T;
    uint32_t D;
    uint32_t vocab_size;
    float gscale;
    float eps;
};

struct MgRmsNormParams {
    uint32_t rows;
    uint32_t D;
    float eps;
    uint32_t centered;
    uint32_t has_weight;
};

struct MgPostNormResParams {
    uint32_t rows;
    uint32_t D;
    float post_eps;
    float next_eps;
    uint32_t next_centered;
};

struct MgNvfp4GemvParams {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    float gscale;
};

struct MgNvfp4QkvgParams {
    uint32_t M;
    uint32_t K;
    uint32_t Nq;
    uint32_t Nk;
    uint32_t Nv;
    uint32_t Ng;
    float gsq;
    float gsk;
    float gsv;
    float gsg;
};

struct MgNvfp4GateUpParams {
    uint32_t M;
    uint32_t inter;
    uint32_t K;
    float gsg;
    float gsu;
};

struct MgSwigluParams {
    uint32_t n;
};

struct MgQkRopeParams {
    uint32_t T;
    uint32_t start_pos;
    uint32_t Hq;
    uint32_t Hkv;
    uint32_t HD;
    uint32_t kv_cap;
    uint32_t slot_id;
    uint64_t slot_stride;
    float rope_theta;
    float eps;
    float qk_scale;
};

struct MgAttnParams {
    uint32_t T;
    uint32_t start_pos;
    uint32_t Hq;
    uint32_t Hkv;
    uint32_t HD;
    uint32_t kv_cap;
    uint32_t sliding_window;
    uint32_t slot_id;
    uint64_t slot_stride;
};

struct MgAttnSplitKParams {
    uint32_t T;
    uint32_t start_pos;
    uint32_t Hq;
    uint32_t Hkv;
    uint32_t HD;
    uint32_t kv_cap;
    uint32_t sliding_window;
    uint32_t slot_id;
    uint64_t slot_stride;
    uint32_t num_splits;
};

struct MgPinForgeEncodeParams {
    uint32_t T;
    uint32_t start_pos;
    uint32_t Hq;
    uint32_t Hkv;
    uint32_t HD;
    uint32_t kv_cap;
    uint32_t slot_id;
    uint64_t slot_tok_stride;
    float eps;
    float qk_scale;
};

struct MgPinForgeAttnParams {
    uint32_t T;
    uint32_t start_pos;
    uint32_t Hq;
    uint32_t Hkv;
    uint32_t HD;
    uint32_t kv_cap;
    uint32_t slot_id;
    uint64_t slot_tok_stride;
    uint32_t num_splits;
};

struct MgKvqsaNormParams {
    uint32_t T;
    uint32_t idx_heads;
    uint32_t idx_dim;
    float eps;
};

struct MgKvqsaCompressParams {
    uint32_t T;
    uint32_t start_pos;
    uint32_t idx_dim;
    uint32_t compress_ratio;
    uint32_t slot_id;
    uint32_t max_blocks;
    float eps;
    uint32_t save_snaps;
};

struct MgKvqsaScoreParams {
    uint32_t T;
    uint32_t start_pos;
    uint32_t max_pin0;
    uint32_t idx_heads;
    uint32_t idx_dim;
    uint32_t compress_ratio;
    uint32_t n_pin;
    uint32_t slot_id;
    uint32_t max_blocks;
};

struct MgKvqsaTopkParams {
    uint32_t T;
    uint32_t start_pos;
    uint32_t max_pin0;
    uint32_t compress_ratio;
    uint32_t n_sel;
    uint32_t n_pin;
};

struct MgBsaSummaryParams {
    uint32_t b_begin;
    uint32_t b_end;
    uint32_t Hkv;
    uint32_t HD;
    uint32_t block_size;
    uint32_t slot_id;
    uint64_t slot_stride;
    uint32_t max_blocks;
};

struct MgBsaScoreParams {
    uint32_t T;
    uint32_t start_pos;
    uint32_t max_pin0;
    uint32_t Hq;
    uint32_t Hkv;
    uint32_t HD;
    uint32_t block_size;
    uint32_t sink_blocks;
    uint32_t local_blocks;
    uint32_t slot_id;
    uint32_t max_blocks;
};

struct MgBsaTopkParams {
    uint32_t T;
    uint32_t start_pos;
    uint32_t max_pin0;
    uint32_t block_size;
    uint32_t sink_blocks;
    uint32_t top_k_blocks;
    uint32_t local_blocks;
};

struct MgAttnSparseSplitKParams {
    uint32_t T;
    uint32_t start_pos;
    uint32_t Hq;
    uint32_t Hkv;
    uint32_t HD;
    uint32_t kv_cap;
    uint32_t slot_id;
    uint64_t slot_stride;
    uint32_t num_splits;
    uint32_t compress_ratio;
    uint32_t n_sel;
    uint32_t n_pin;
};

struct MgLmHeadParams {
    uint32_t M;
    uint32_t V;
    uint32_t K;
    float gscale;
    float out_mult;
    float softcap;
};

struct MgArgmaxParams {
    uint32_t B;
    uint32_t V;
};

struct MetalNvfp4Weight {
    id<MTLBuffer> fp4 = nil;
    id<MTLBuffer> sc = nil;
    uint32_t N = 0;
    uint32_t K = 0;
    float gscale = 1.0f;
};

struct MetalVisionLinear {
    enum class Kind { None, Bf16, MxFp8, NvFp4 };
    Kind kind = Kind::None;
    uint32_t N = 0;
    uint32_t K = 0;
    id<MTLBuffer> bf16 = nil;
    id<MTLBuffer> fp8 = nil;
    id<MTLBuffer> sc_u8 = nil;
    MetalNvfp4Weight nvfp4;
};

struct MetalVisionLayer {
    id<MTLBuffer> norm1_w = nil;
    id<MTLBuffer> norm1_b = nil;
    id<MTLBuffer> norm2_w = nil;
    id<MTLBuffer> norm2_b = nil;
    MetalVisionLinear q_proj;
    MetalVisionLinear k_proj;
    MetalVisionLinear v_proj;
    MetalVisionLinear o_proj;
    id<MTLBuffer> q_bias = nil;
    id<MTLBuffer> k_bias = nil;
    id<MTLBuffer> v_bias = nil;
    id<MTLBuffer> o_bias = nil;
    MetalVisionLinear fc1;
    MetalVisionLinear fc2;
    id<MTLBuffer> fc1_bias = nil;
    id<MTLBuffer> fc2_bias = nil;
};

struct MetalVisionSlot {
    std::vector<muse_glimmer_vision::ImageSpan> spans;
    id<MTLBuffer> embeds = nil;
};

struct MetalVisionCacheEntry {
    uint64_t hash = 0;
    int tokens = 0;
    id<MTLBuffer> embeds = nil;
};

struct MetalLayerWeights {
    bool is_sliding = true;
    float rope_theta = 500000.0f;
    uint32_t kv_cap = 2048;
    uint64_t slot_stride = 0;

    id<MTLBuffer> input_layernorm = nil;
    id<MTLBuffer> post_attention_layernorm = nil;
    id<MTLBuffer> pre_feedforward_layernorm = nil;
    id<MTLBuffer> post_feedforward_layernorm = nil;

    MetalNvfp4Weight q_proj;
    MetalNvfp4Weight k_proj;
    MetalNvfp4Weight v_proj;
    MetalNvfp4Weight gate_proj;
    MetalNvfp4Weight o_proj;

    MetalNvfp4Weight mlp_gate_proj;
    MetalNvfp4Weight mlp_up_proj;
    MetalNvfp4Weight mlp_down_proj;

    id<MTLBuffer> k_cache = nil;
    id<MTLBuffer> v_cache = nil;

    bool uses_pinforge = false;
    uint64_t pf_slot_tok_stride = 0;
    id<MTLBuffer> k_cache_i2 = nil;
    id<MTLBuffer> v_cache_i2 = nil;
    id<MTLBuffer> k_scale_i2 = nil;
    id<MTLBuffer> v_scale_i2 = nil;
    id<MTLBuffer> mu_k = nil;

    GqaKvDtype gqa_kv_dtype = GqaKvDtype::BF16;
    uint64_t gqa_slot_tok_stride = 0;
    uint64_t gqa_slot_sb_stride = 0;
    id<MTLBuffer> k_cache_fp8 = nil;
    id<MTLBuffer> v_cache_fp8 = nil;
    id<MTLBuffer> k_scale_fp8 = nil;
    id<MTLBuffer> v_scale_fp8 = nil;
    id<MTLBuffer> k_cache_i4 = nil;
    id<MTLBuffer> v_cache_i4 = nil;
    id<MTLBuffer> k_scale_i4 = nil;
    id<MTLBuffer> v_scale_i4 = nil;
    id<MTLBuffer> k_mu_i4 = nil;
    id<MTLBuffer> v_mu_i4 = nil;
    id<MTLBuffer> k_mu_scale_i4 = nil;
    id<MTLBuffer> v_mu_scale_i4 = nil;

    bool has_kvqsa = false;
    bool has_bsa = false;
    id<MTLBuffer> kvqsa_q_proj = nil;
    id<MTLBuffer> kvqsa_k_proj = nil;
    id<MTLBuffer> kvqsa_q_norm = nil;
    id<MTLBuffer> kvqsa_k_norm = nil;
    id<MTLBuffer> kvqsa_k_tail = nil;
    id<MTLBuffer> kvqsa_blk_cache = nil;
    id<MTLBuffer> kvqsa_tail_snaps = nil;
    id<MTLBuffer> bsa_blk_k = nil;
};

struct MetalDf2Layer {
    id<MTLBuffer> input_ln = nil;
    id<MTLBuffer> post_ln = nil;
    id<MTLBuffer> q_norm = nil;
    id<MTLBuffer> k_norm = nil;
    id<MTLBuffer> attn_conv_base = nil;
    id<MTLBuffer> attn_conv_proj = nil;
    id<MTLBuffer> mlp_conv_base = nil;
    id<MTLBuffer> mlp_conv_proj = nil;
    MetalNvfp4Weight q_proj;
    MetalNvfp4Weight k_proj;
    MetalNvfp4Weight v_proj;
    MetalNvfp4Weight o_proj;
    MetalNvfp4Weight gate_proj;
    MetalNvfp4Weight up_proj;
    MetalNvfp4Weight down_proj;
};

}

struct MuseGlimmerModel::Impl {
    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> lib = nil;

    id<MTLComputePipelineState> p_embed = nil;
    id<MTLComputePipelineState> p_rms = nil;
    id<MTLComputePipelineState> p_post_res = nil;
    id<MTLComputePipelineState> p_post_pre = nil;
    id<MTLComputePipelineState> p_gemv1 = nil;
    id<MTLComputePipelineState> p_gemvm[9] = {};
    id<MTLComputePipelineState> p_qkvg1 = nil;
    id<MTLComputePipelineState> p_qkvgm[9] = {};
    id<MTLComputePipelineState> p_gu1 = nil;
    id<MTLComputePipelineState> p_gum[9] = {};
    id<MTLComputePipelineState> p_dequant_bf16 = nil;
    id<MTLComputePipelineState> p_bf16_gemm128 = nil;
    id<MTLComputePipelineState> p_gemm = nil;
    id<MTLComputePipelineState> p_gemm16 = nil;
    id<MTLComputePipelineState> p_gemm16_splitk = nil;
    id<MTLComputePipelineState> p_splitk4_reduce = nil;
    id<MTLComputePipelineState> p_qkvg16 = nil;
    id<MTLComputePipelineState> p_gate_up16 = nil;
    id<MTLComputePipelineState> p_gemm32 = nil;
    id<MTLComputePipelineState> p_copy_bf16 = nil;
    id<MTLComputePipelineState> p_swiglu = nil;
    id<MTLComputePipelineState> p_qk = nil;
    id<MTLComputePipelineState> p_qk_b = nil;
    id<MTLComputePipelineState> p_attn_d = nil;
    id<MTLComputePipelineState> p_attn_d_sk = nil;
    id<MTLComputePipelineState> p_attn_d_sk_red = nil;
    id<MTLComputePipelineState> p_attn_gqa_d[5] = {};
    id<MTLComputePipelineState> p_attn_gqa_b[5] = {};
    id<MTLComputePipelineState> p_attn_b = nil;
    id<MTLComputePipelineState> p_attn_p = nil;
    id<MTLComputePipelineState> p_kvqsa_q_norm = nil;
    id<MTLComputePipelineState> p_kvqsa_k_compress = nil;
    id<MTLComputePipelineState> p_kvqsa_score = nil;
    id<MTLComputePipelineState> p_kvqsa_topk = nil;
    id<MTLComputePipelineState> p_bsa_k_summary = nil;
    id<MTLComputePipelineState> p_bsa_score = nil;
    id<MTLComputePipelineState> p_bsa_topk = nil;
    id<MTLComputePipelineState> p_attn_sparse_sk = nil;
    id<MTLComputePipelineState> p_lm1 = nil;
    id<MTLComputePipelineState> p_lmm[9] = {};
    id<MTLComputePipelineState> p_lm_mpp16 = nil;
    id<MTLComputePipelineState> p_lm_mpp32 = nil;
    id<MTLComputePipelineState> p_argmax = nil;

    bool kv_int2 = false;
    id<MTLComputePipelineState> p_pf_mu = nil;
    id<MTLComputePipelineState> p_pf_enc = nil;
    id<MTLComputePipelineState> p_pf_enc_b = nil;
    id<MTLComputePipelineState> p_pf_sk = nil;
    id<MTLComputePipelineState> p_pf_sk_red = nil;
    id<MTLComputePipelineState> p_pf_bsk = nil;
    id<MTLComputePipelineState> p_pf_bsk_red = nil;
    id<MTLBuffer> d_pf_q_bias = nil;
    id<MTLBuffer> d_pf_part_ml = nil;
    id<MTLBuffer> d_pf_part_o = nil;
    size_t d_pf_q_bias_cap = 0;
    size_t d_pf_part_ml_cap = 0;
    size_t d_pf_part_o_cap = 0;

    GqaKvDtype kv_dtype = GqaKvDtype::BF16;
    id<MTLComputePipelineState> p_qk_norm_inplace = nil;
    id<MTLComputePipelineState> p_gqa_fp8_w = nil;
    id<MTLComputePipelineState> p_gqa_fp8_wb = nil;
    id<MTLComputePipelineState> p_gqa_fp8_sk = nil;
    id<MTLComputePipelineState> p_gqa_fp8_gqa4_sk = nil;
    id<MTLComputePipelineState> p_gqa_fp8_red = nil;
    id<MTLComputePipelineState> p_gqa_fp8_bsk = nil;
    id<MTLComputePipelineState> p_gqa_fp8_bred = nil;
    id<MTLComputePipelineState> p_gqa_skv_seal = nil;
    id<MTLComputePipelineState> p_gqa_skv_wt = nil;
    id<MTLComputePipelineState> p_gqa_skv_wb = nil;
    id<MTLComputePipelineState> p_gqa_skv_sk = nil;
    id<MTLComputePipelineState> p_gqa_skv_gqa4_sk = nil;
    id<MTLComputePipelineState> p_gqa_skv_red = nil;
    id<MTLComputePipelineState> p_gqa_skv_bsk = nil;
    id<MTLComputePipelineState> p_gqa_skv_bred = nil;
    id<MTLBuffer> d_gqa_part_m = nil;
    id<MTLBuffer> d_gqa_part_l = nil;
    id<MTLBuffer> d_gqa_part_o = nil;
    size_t d_gqa_part_ml_cap = 0;
    size_t d_gqa_part_o_cap = 0;

    id<MTLComputePipelineState> p_bf16_gemv = nil;
    id<MTLComputePipelineState> p_bf16_gemm32 = nil;
    id<MTLComputePipelineState> p_bf16_add_inplace = nil;
    id<MTLComputePipelineState> p_df2_concat_taps = nil;
    id<MTLComputePipelineState> p_df2_store_ring_kv = nil;
    id<MTLComputePipelineState> p_df2_rmsnorm = nil;
    id<MTLComputePipelineState> p_df2_add_rmsnorm = nil;
    id<MTLComputePipelineState> p_df2_qk_rope = nil;
    id<MTLComputePipelineState> p_df2_conv = nil;
    id<MTLComputePipelineState> p_df2_attn = nil;
    id<MTLComputePipelineState> p_df2_topk16_split = nil;
    id<MTLComputePipelineState> p_df2_topk16_merge = nil;

    id<MTLComputePipelineState> p_vis_pos = nil;
    id<MTLComputePipelineState> p_vis_ln = nil;
    id<MTLComputePipelineState> p_vis_gather = nil;
    id<MTLComputePipelineState> p_vis_mxfp8 = nil;
    id<MTLComputePipelineState> p_vis_bias_gelu = nil;
    id<MTLComputePipelineState> p_vis_rope = nil;
    id<MTLComputePipelineState> p_vis_attn = nil;
    id<MTLComputePipelineState> p_vis_shuffle = nil;
    id<MTLComputePipelineState> p_vis_splice = nil;

    bool vis_loaded = false;
    muse_glimmer_vision::VisionConfig vis_cfg;
    id<MTLBuffer> vis_patch_w = nil;
    id<MTLBuffer> vis_pos_emb = nil;
    id<MTLBuffer> vis_ln_pre_w = nil;
    id<MTLBuffer> vis_ln_pre_b = nil;
    id<MTLBuffer> vis_ln_post_w = nil;
    id<MTLBuffer> vis_ln_post_b = nil;
    std::vector<MetalVisionLayer> vis_layers;
    MetalVisionLinear vis_adapter_fc1;
    MetalVisionLinear vis_adapter_fc2;
    MetalVisionLinear vis_proj;
    std::vector<MetalVisionSlot> vis_slots;
    std::vector<MetalVisionCacheEntry> vis_cache;

    MetalNvfp4Weight embed_tokens;
    MetalNvfp4Weight lm_head;
    id<MTLBuffer> final_norm = nil;
    std::vector<MetalLayerWeights> layers;

    id<MTLBuffer> d_tokens = nil;
    id<MTLBuffer> d_out_ids = nil;
    id<MTLBuffer> d_w_deq = nil;
    size_t d_w_deq_cap = 0;
    id<MTLBuffer> d_splitk_buf = nil;
    size_t d_splitk_cap = 0;
    id<MTLBuffer> d_slots = nil;
    id<MTLBuffer> d_positions = nil;
    id<MTLBuffer> d_hidden = nil;
    id<MTLBuffer> d_norm = nil;
    id<MTLBuffer> d_q = nil;
    id<MTLBuffer> d_k = nil;
    id<MTLBuffer> d_v = nil;
    id<MTLBuffer> d_gate = nil;
    id<MTLBuffer> d_attn_out = nil;
    id<MTLBuffer> d_attn_sk_m = nil;
    id<MTLBuffer> d_attn_sk_l = nil;
    id<MTLBuffer> d_attn_sk_o = nil;
    uint32_t attn_sk_max_rows = 16u;
    static constexpr uint32_t kAttnMaxSplits = (uint32_t)kMgAttnMaxSplits;
    id<MTLBuffer> d_sub_out = nil;
    id<MTLBuffer> d_mlp_gate = nil;
    id<MTLBuffer> d_mlp_up = nil;
    id<MTLBuffer> d_mlp_act = nil;
    id<MTLBuffer> d_logits_f32 = nil;

    std::vector<std::vector<int32_t>> slot_ngram_hist;
    std::vector<NgramGateState> slot_ngram_gate;
    std::vector<size_t> slot_ngram_pre_verify_len;

    bool df2_loaded = false;
    int df2_num_layers = 5;
    int df2_hidden = 6656;
    int df2_heads = 32;
    int df2_kv_heads = 8;
    int df2_head_dim = 128;
    int df2_inter = 19968;
    int df2_block = 16;
    int df2_window = 2048;
    int df2_kv_cap = 2048;
    int df2_group_size = 16;
    int df2_sel_rank = 256;
    int32_t df2_mask_id = 201818;
    float df2_rope_theta = 500000.0f;
    float df2_eps = 1e-5f;
    int df2_aux_stride = 0;
    std::vector<int> df2_target_layer_ids = {1, 13, 25, 37, 49};
    std::vector<int> df2_precommitted_len;
    std::vector<float> df2_sel_pv;

    MetalNvfp4Weight df2_fc;
    id<MTLBuffer> df2_hidden_norm = nil;
    id<MTLBuffer> df2_final_norm = nil;
    id<MTLBuffer> df2_sel_hproj = nil;
    id<MTLBuffer> df2_sel_pred_cb = nil;
    id<MTLBuffer> df2_sel_succ_cb = nil;
    std::vector<MetalDf2Layer> df2_layers;
    std::vector<id<MTLBuffer>> df2_k_cache;
    std::vector<id<MTLBuffer>> df2_v_cache;
    id<MTLBuffer> b_aux_taps = nil;
    id<MTLBuffer> b_pp_taps = nil;
    size_t b_pp_taps_bytes = 0;
    std::vector<uint16_t> df2_tap_layers_0based;
    id<MTLBuffer> df2_ctx_cat = nil;
    id<MTLBuffer> df2_ctx_fc = nil;
    id<MTLBuffer> df2_ctx_norm = nil;
    id<MTLBuffer> df2_ctx_k = nil;
    id<MTLBuffer> df2_ctx_v = nil;
    id<MTLBuffer> df2_tok_ids = nil;
    id<MTLBuffer> df2_res = nil;
    id<MTLBuffer> df2_x = nil;
    id<MTLBuffer> df2_xc = nil;
    id<MTLBuffer> df2_dyn = nil;
    id<MTLBuffer> df2_q = nil;
    id<MTLBuffer> df2_k = nil;
    id<MTLBuffer> df2_v = nil;
    id<MTLBuffer> df2_attn_out = nil;
    id<MTLBuffer> df2_proj_out = nil;
    id<MTLBuffer> df2_mlp_g = nil;
    id<MTLBuffer> df2_mlp_u = nil;
    id<MTLBuffer> df2_logits_f32 = nil;
    id<MTLBuffer> df2_h_sel = nil;
    id<MTLBuffer> df2_part_v = nil;
    id<MTLBuffer> df2_part_i = nil;
    id<MTLBuffer> df2_top_v = nil;
    id<MTLBuffer> df2_top_i = nil;

    static constexpr uint32_t kKvqsaMaxSparseT = 16u;
    bool kvqsa_loaded = false;
    bool bsa_loaded = false;
    KvqsaConfig kvqsa_cfg_active;
    BlockSparseConfig bsa_cfg_active;
    uint32_t kvqsa_max_blocks = 0;
    uint32_t bsa_max_blocks = 0;
    std::vector<bool> kvqsa_snap_valid;
    id<MTLBuffer> d_kvqsa_q = nil;
    id<MTLBuffer> d_kvqsa_k = nil;
    id<MTLBuffer> d_kvqsa_scores = nil;
    id<MTLBuffer> d_kvqsa_sel = nil;
    id<MTLBuffer> d_bsa_scores = nil;
    id<MTLBuffer> d_bsa_sel = nil;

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

    std::string gpu_name;
    double vram_total_mib = 0.0;
    double model_load_s = 0.0;
    float logit_softcap = 20.0f;
    size_t kv_bytes_total = 0;
    size_t weight_bytes_total = 0;

    id<MTLComputePipelineState> make_pso(const char* name) {
        id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
        if (!fn) throw std::runtime_error(std::string("Missing Metal kernel: ") + name);
        NSError* err = nil;
        id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) {
            throw std::runtime_error(std::string("Metal PSO failed for ") + name + ": " +
                                     (err ? err.localizedDescription.UTF8String : "unknown"));
        }
        return pso;
    }

    id<MTLComputePipelineState> make_pso_optional(const char* name) {
        id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
        if (!fn) return nil;
        NSError* err = nil;
        return [dev newComputePipelineStateWithFunction:fn error:&err];
    }

    id<MTLComputePipelineState> make_pso_u32(const char* name, uint32_t c0, NSUInteger index = 1) {
        MTLFunctionConstantValues* cv = [[MTLFunctionConstantValues alloc] init];
        [cv setConstantValue:&c0 type:MTLDataTypeUInt atIndex:index];
        NSError* err = nil;
        id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]
                                       constantValues:cv
                                                error:&err];
        if (!fn) throw std::runtime_error(std::string("Missing Metal kernel: ") + name);
        id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) {
            throw std::runtime_error(std::string("Metal PSO failed for ") + name + ": " +
                                     (err ? err.localizedDescription.UTF8String : "unknown"));
        }
        return pso;
    }

    id<MTLBuffer> alloc_shared(size_t bytes) {
        id<MTLBuffer> b = [dev newBufferWithLength:std::max<size_t>(16, bytes)
                                           options:MTLResourceStorageModeShared];
        if (!b) throw std::runtime_error("Metal shared buffer allocation failed (" + std::to_string(bytes) + " B)");
        return b;
    }

    id<MTLBuffer> alloc_private(size_t bytes) {
        id<MTLBuffer> b = [dev newBufferWithLength:std::max<size_t>(16, bytes)
                                           options:MTLResourceStorageModePrivate];
        if (!b) throw std::runtime_error("Metal private buffer allocation failed (" + std::to_string(bytes) + " B)");
        return b;
    }

    id<MTLBuffer> load_bf16(SafetensorsFile& st, const std::string& name) {
        const auto& info = st.info(name);
        if (info.dtype != "BF16") {
            throw std::runtime_error("Expected BF16 tensor for " + name + ", got " + info.dtype);
        }
        id<MTLBuffer> buf = alloc_shared(info.nbytes);
        st.read_into(name, buf.contents, info.nbytes);
        weight_bytes_total += info.nbytes;
        return buf;
    }

    MetalNvfp4Weight load_nvfp4(SafetensorsFile& st, const std::string& prefix, uint32_t N, uint32_t K) {
        const std::string w_name = prefix + ".weight";
        const std::string sc_name = prefix + ".weight_scale";
        const std::string gs_name = prefix + ".weight_scale_2";
        if (!st.has(w_name) || !st.has(sc_name) || !st.has(gs_name)) {
            throw std::runtime_error("Missing NVFP4 tensor components for " + prefix);
        }
        const auto& wi = st.info(w_name);
        const auto& sci = st.info(sc_name);
        const auto& gsi = st.info(gs_name);
        if (wi.dtype != "U8") {
            throw std::runtime_error("Expected U8 NVFP4 weight for " + w_name + ", got " + wi.dtype);
        }
        MetalNvfp4Weight w;
        w.N = N;
        w.K = K;
        w.fp4 = alloc_shared(wi.nbytes);
        st.read_into(w_name, w.fp4.contents, wi.nbytes);
        w.sc = alloc_shared(sci.nbytes);
        st.read_into(sc_name, w.sc.contents, sci.nbytes);

        if (gsi.dtype == "F32") {
            st.read_into(gs_name, &w.gscale, sizeof(float));
        } else if (gsi.dtype == "BF16") {
            uint16_t u16 = 0;
            st.read_into(gs_name, &u16, sizeof(uint16_t));
            uint32_t bits = (uint32_t)u16 << 16;
            std::memcpy(&w.gscale, &bits, sizeof(float));
        } else {
            throw std::runtime_error("Unsupported weight_scale_2 dtype " + gsi.dtype + " for " + gs_name);
        }
        weight_bytes_total += wi.nbytes + sci.nbytes;
        return w;
    }

    MetalVisionLinear load_vision_linear(SafetensorsFile& st, const std::string& prefix, uint32_t N, uint32_t K) {
        MetalVisionLinear out;
        out.N = N;
        out.K = K;
        const std::string w_name = prefix + ".weight";
        const auto& wi = st.info(w_name);
        if (wi.dtype == "BF16") {
            out.kind = MetalVisionLinear::Kind::Bf16;
            out.bf16 = load_bf16(st, w_name);
        } else if (wi.dtype == "F8_E4M3" && st.has(prefix + ".weight_scale_inv")) {
            out.kind = MetalVisionLinear::Kind::MxFp8;
            out.fp8 = alloc_shared(wi.nbytes);
            st.read_into(w_name, out.fp8.contents, wi.nbytes);
            const auto& sci = st.info(prefix + ".weight_scale_inv");
            out.sc_u8 = alloc_shared(sci.nbytes);
            st.read_into(prefix + ".weight_scale_inv", out.sc_u8.contents, sci.nbytes);
            weight_bytes_total += wi.nbytes + sci.nbytes;
        } else if (wi.dtype == "U8" && st.has(prefix + ".weight_scale")) {
            out.kind = MetalVisionLinear::Kind::NvFp4;
            out.nvfp4 = load_nvfp4(st, prefix, N, K);
        } else {
            throw std::runtime_error("Unsupported MuseGlimmer vision linear dtype " + wi.dtype + " for " + w_name);
        }
        return out;
    }

    void encode_vision_linear(id<MTLComputeCommandEncoder> enc, uint32_t M,
                              id<MTLBuffer> A, const MetalVisionLinear& W, id<MTLBuffer> C) {
        if (W.kind == MetalVisionLinear::Kind::Bf16) {
            MgNvfp4GemvParams gp{M, W.N, W.K, 1.0f};
            [enc setComputePipelineState:p_bf16_gemm128];
            [enc setBuffer:A offset:0 atIndex:0];
            [enc setBuffer:W.bf16 offset:0 atIndex:1];
            [enc setBuffer:C offset:0 atIndex:2];
            [enc setBytes:&gp length:sizeof(gp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((W.N + 63u) / 64u, (M + 127u) / 128u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (W.kind == MetalVisionLinear::Kind::MxFp8) {
            MgNvfp4GemvParams gp{M, W.N, W.K, 1.0f};
            [enc setComputePipelineState:p_vis_mxfp8];
            [enc setBuffer:A offset:0 atIndex:0];
            [enc setBuffer:W.fp8 offset:0 atIndex:1];
            [enc setBuffer:W.sc_u8 offset:0 atIndex:2];
            [enc setBuffer:C offset:0 atIndex:3];
            [enc setBytes:&gp length:sizeof(gp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((W.N + 63u) / 64u, (M + 127u) / 128u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (W.kind == MetalVisionLinear::Kind::NvFp4) {
            encode_linear(enc, M, A, W.nvfp4, C);
        }
    }

    void encode_splice_vision(id<MTLComputeCommandEncoder> enc, uint32_t slot_id,
                              uint32_t start_pos, uint32_t T, uint32_t D) {
        if (!vis_loaded || slot_id >= vis_slots.size()) return;
        const auto& sv = vis_slots[slot_id];
        if (sv.embeds == nil || sv.spans.empty()) return;
        const int seg_start = static_cast<int>(start_pos);
        const int seg_end = seg_start + static_cast<int>(T);
        for (const auto& sp : sv.spans) {
            const int ov0 = std::max(seg_start, sp.token_start);
            const int ov1 = std::min(seg_end, sp.token_start + sp.tokens);
            if (ov0 >= ov1) continue;
            MgVisSpliceParams p{
                static_cast<uint32_t>(ov0 - seg_start),
                static_cast<uint32_t>(sp.first_row + (ov0 - sp.token_start)),
                static_cast<uint32_t>(ov1 - ov0),
                D
            };
            [enc setComputePipelineState:p_vis_splice];
            [enc setBuffer:d_hidden offset:0 atIndex:0];
            [enc setBuffer:sv.embeds offset:0 atIndex:1];
            [enc setBytes:&p length:sizeof(p) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((D + 255u) / 256u, p.count, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    }

    id<MTLBuffer> encode_image_gpu(const PreprocessedImage& img) {
        if (img.content_hash != 0u) {
            for (const auto& ce : vis_cache) {
                if (ce.hash == img.content_hash && ce.tokens == img.num_tokens() && ce.embeds != nil) {
                    return ce.embeds;
                }
            }
        }
        const uint32_t H_grid = static_cast<uint32_t>(img.vit_grid_h);
        const uint32_t W_grid = static_cast<uint32_t>(img.vit_grid_w);
        const uint32_t N = H_grid * W_grid;
        const uint32_t D = static_cast<uint32_t>(vis_cfg.hidden_size);
        const uint32_t I = static_cast<uint32_t>(vis_cfg.intermediate_size);
        const uint32_t H = static_cast<uint32_t>(vis_cfg.num_attention_heads);
        const uint32_t HD = static_cast<uint32_t>(vis_cfg.head_dim());
        const uint32_t Pdim = static_cast<uint32_t>(vis_cfg.patch_dim());
        const uint32_t f2 = static_cast<uint32_t>(vis_cfg.merge_size * vis_cfg.merge_size);
        const uint32_t M = N / f2;
        const uint32_t MD = D * f2;
        const uint32_t AD = static_cast<uint32_t>(vis_cfg.projector_hidden_size);
        const uint32_t TD = static_cast<uint32_t>(vis_cfg.text_hidden_size);

        id<MTLBuffer> b_patches = alloc_shared(static_cast<size_t>(N) * static_cast<size_t>(Pdim) * 2u);
        uint16_t* dst_p = static_cast<uint16_t*>(b_patches.contents);
        for (size_t i = 0; i < img.patches_f32.size(); ++i) {
            uint32_t bits = 0u;
            std::memcpy(&bits, &img.patches_f32[i], 4);
            dst_p[i] = static_cast<uint16_t>((bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16);
        }

        const auto interp = muse_glimmer_vision::build_pos_interp(img.vit_grid_h, img.vit_grid_w, vis_cfg.pos_emb_height);
        const auto win = muse_glimmer_vision::build_window_index(img.vit_grid_h, img.vit_grid_w, vis_cfg.window_patches());
        const auto rope = muse_glimmer_vision::build_rope_cos_sin(img.vit_grid_h, img.vit_grid_w, win.window_index, static_cast<int>(HD), vis_cfg.rope_theta);
        const auto shuf = muse_glimmer_vision::build_pixel_shuffle_index(img.vit_grid_h, img.vit_grid_w, vis_cfg.merge_size);
        const std::vector<int32_t> cu_full = {0, static_cast<int32_t>(N)};

        auto upload_vec = [&](const void* data, size_t bytes) -> id<MTLBuffer> {
            id<MTLBuffer> b = alloc_shared(bytes);
            std::memcpy(b.contents, data, bytes);
            return b;
        };
        id<MTLBuffer> b_iidx = upload_vec(interp.indices.data(), interp.indices.size() * sizeof(int32_t));
        id<MTLBuffer> b_iwt = upload_vec(interp.weights.data(), interp.weights.size() * sizeof(float));
        id<MTLBuffer> b_widx = upload_vec(win.window_index.data(), win.window_index.size() * sizeof(int32_t));
        id<MTLBuffer> b_ridx = upload_vec(win.reverse_index.data(), win.reverse_index.size() * sizeof(int32_t));
        id<MTLBuffer> b_cu_win = upload_vec(win.cu_window_seqlens.data(), win.cu_window_seqlens.size() * sizeof(int32_t));
        id<MTLBuffer> b_cu_full = upload_vec(cu_full.data(), cu_full.size() * sizeof(int32_t));
        id<MTLBuffer> b_cos = upload_vec(rope.cos_half.data(), rope.cos_half.size() * sizeof(float));
        id<MTLBuffer> b_sin = upload_vec(rope.sin_half.data(), rope.sin_half.size() * sizeof(float));
        id<MTLBuffer> b_shuf_idx = upload_vec(shuf.data(), shuf.size() * sizeof(int32_t));

        id<MTLBuffer> b_cur = alloc_private(static_cast<size_t>(N) * static_cast<size_t>(D) * 2u);
        id<MTLBuffer> b_norm = alloc_private(static_cast<size_t>(N) * static_cast<size_t>(D) * 2u);
        id<MTLBuffer> b_sub = alloc_private(static_cast<size_t>(N) * static_cast<size_t>(D) * 2u);
        id<MTLBuffer> b_q = alloc_private(static_cast<size_t>(N) * static_cast<size_t>(D) * 2u);
        id<MTLBuffer> b_k = alloc_private(static_cast<size_t>(N) * static_cast<size_t>(D) * 2u);
        id<MTLBuffer> b_v = alloc_private(static_cast<size_t>(N) * static_cast<size_t>(D) * 2u);
        id<MTLBuffer> b_ao = alloc_private(static_cast<size_t>(N) * static_cast<size_t>(D) * 2u);
        id<MTLBuffer> b_mid = alloc_private(static_cast<size_t>(N) * static_cast<size_t>(I) * 2u);
        id<MTLBuffer> b_shuf = alloc_private(static_cast<size_t>(M) * static_cast<size_t>(MD) * 2u);
        id<MTLBuffer> b_a1 = alloc_private(static_cast<size_t>(M) * static_cast<size_t>(AD) * 2u);
        id<MTLBuffer> b_a2 = alloc_private(static_cast<size_t>(M) * static_cast<size_t>(AD) * 2u);
        id<MTLBuffer> b_proj_raw = alloc_private(static_cast<size_t>(M) * static_cast<size_t>(TD) * 2u);
        id<MTLBuffer> b_final = alloc_shared(static_cast<size_t>(M) * static_cast<size_t>(TD) * 2u);

        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        MgNvfp4GemvParams pp{N, D, Pdim, 1.0f};
        [enc setComputePipelineState:p_bf16_gemm128];
        [enc setBuffer:b_patches offset:0 atIndex:0];
        [enc setBuffer:vis_patch_w offset:0 atIndex:1];
        [enc setBuffer:b_cur offset:0 atIndex:2];
        [enc setBytes:&pp length:sizeof(pp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((D + 63u) / 64u, (N + 127u) / 128u, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        MgVisPosParams posp{N, D};
        [enc setComputePipelineState:p_vis_pos];
        [enc setBuffer:b_cur offset:0 atIndex:0];
        [enc setBuffer:vis_pos_emb offset:0 atIndex:1];
        [enc setBuffer:b_iidx offset:0 atIndex:2];
        [enc setBuffer:b_iwt offset:0 atIndex:3];
        [enc setBytes:&posp length:sizeof(posp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((D + 255u) / 256u, N, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        MgVisLnParams lnp{N, D, vis_cfg.layer_norm_eps};
        [enc setComputePipelineState:p_vis_ln];
        [enc setBuffer:b_cur offset:0 atIndex:0];
        [enc setBuffer:vis_ln_pre_w offset:0 atIndex:1];
        [enc setBuffer:vis_ln_pre_b offset:0 atIndex:2];
        [enc setBuffer:b_norm offset:0 atIndex:3];
        [enc setBytes:&lnp length:sizeof(lnp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:p_vis_gather];
        [enc setBuffer:b_norm offset:0 atIndex:0];
        [enc setBuffer:b_widx offset:0 atIndex:1];
        [enc setBuffer:b_cur offset:0 atIndex:2];
        [enc setBytes:&posp length:sizeof(posp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((D + 255u) / 256u, N, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        const uint32_t half_d = HD >> 1u;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(HD));
        const uint32_t n_win_segs = static_cast<uint32_t>(win.cu_window_seqlens.size() - 1u);

        for (int l = 0; l < vis_cfg.num_hidden_layers; ++l) {
            const auto& lw = vis_layers[(size_t)l];
            [enc setComputePipelineState:p_vis_ln];
            [enc setBuffer:b_cur offset:0 atIndex:0];
            [enc setBuffer:lw.norm1_w offset:0 atIndex:1];
            [enc setBuffer:lw.norm1_b offset:0 atIndex:2];
            [enc setBuffer:b_norm offset:0 atIndex:3];
            [enc setBytes:&lnp length:sizeof(lnp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            encode_vision_linear(enc, N, b_norm, lw.q_proj, b_q);
            encode_vision_linear(enc, N, b_norm, lw.k_proj, b_k);
            encode_vision_linear(enc, N, b_norm, lw.v_proj, b_v);

            MgVisRopeParams rp{N, H, HD};
            [enc setComputePipelineState:p_vis_rope];
            [enc setBuffer:b_q offset:0 atIndex:0];
            [enc setBuffer:b_k offset:0 atIndex:1];
            [enc setBuffer:b_v offset:0 atIndex:2];
            [enc setBuffer:lw.q_bias offset:0 atIndex:3];
            [enc setBuffer:lw.k_bias offset:0 atIndex:4];
            [enc setBuffer:lw.v_bias offset:0 atIndex:5];
            [enc setBuffer:b_cos offset:0 atIndex:6];
            [enc setBuffer:b_sin offset:0 atIndex:7];
            [enc setBytes:&rp length:sizeof(rp) atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(1, H, N) threadsPerThreadgroup:MTLSizeMake(half_d, 1, 1)];

            const bool full = vis_cfg.is_full(l);
            MgVisAttnParams ap{N, H, HD, full ? 1u : n_win_segs, attn_scale};
            [enc setComputePipelineState:p_vis_attn];
            [enc setBuffer:b_q offset:0 atIndex:0];
            [enc setBuffer:b_k offset:0 atIndex:1];
            [enc setBuffer:b_v offset:0 atIndex:2];
            [enc setBuffer:(full ? b_cu_full : b_cu_win) offset:0 atIndex:3];
            [enc setBuffer:b_ao offset:0 atIndex:4];
            [enc setBytes:&ap length:sizeof(ap) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(H, N, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            encode_vision_linear(enc, N, b_ao, lw.o_proj, b_sub);

            MgVisBiasActParams o_res{N, D, 1u, 0u, 1u};
            [enc setComputePipelineState:p_vis_bias_gelu];
            [enc setBuffer:b_sub offset:0 atIndex:0];
            [enc setBuffer:lw.o_bias offset:0 atIndex:1];
            [enc setBuffer:b_cur offset:0 atIndex:2];
            [enc setBytes:&o_res length:sizeof(o_res) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((D + 255u) / 256u, N, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            std::swap(b_cur, b_sub);

            [enc setComputePipelineState:p_vis_ln];
            [enc setBuffer:b_cur offset:0 atIndex:0];
            [enc setBuffer:lw.norm2_w offset:0 atIndex:1];
            [enc setBuffer:lw.norm2_b offset:0 atIndex:2];
            [enc setBuffer:b_norm offset:0 atIndex:3];
            [enc setBytes:&lnp length:sizeof(lnp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            encode_vision_linear(enc, N, b_norm, lw.fc1, b_mid);

            MgVisBiasActParams fc1_act{N, I, 1u, 1u, 0u};
            [enc setComputePipelineState:p_vis_bias_gelu];
            [enc setBuffer:b_mid offset:0 atIndex:0];
            [enc setBuffer:lw.fc1_bias offset:0 atIndex:1];
            [enc setBuffer:b_mid offset:0 atIndex:2];
            [enc setBytes:&fc1_act length:sizeof(fc1_act) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((I + 255u) / 256u, N, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            encode_vision_linear(enc, N, b_mid, lw.fc2, b_sub);

            MgVisBiasActParams fc2_res{N, D, 1u, 0u, 1u};
            [enc setComputePipelineState:p_vis_bias_gelu];
            [enc setBuffer:b_sub offset:0 atIndex:0];
            [enc setBuffer:lw.fc2_bias offset:0 atIndex:1];
            [enc setBuffer:b_cur offset:0 atIndex:2];
            [enc setBytes:&fc2_res length:sizeof(fc2_res) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((D + 255u) / 256u, N, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            std::swap(b_cur, b_sub);
        }

        [enc setComputePipelineState:p_vis_gather];
        [enc setBuffer:b_cur offset:0 atIndex:0];
        [enc setBuffer:b_ridx offset:0 atIndex:1];
        [enc setBuffer:b_norm offset:0 atIndex:2];
        [enc setBytes:&posp length:sizeof(posp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((D + 255u) / 256u, N, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:p_vis_ln];
        [enc setBuffer:b_norm offset:0 atIndex:0];
        [enc setBuffer:vis_ln_post_w offset:0 atIndex:1];
        [enc setBuffer:vis_ln_post_b offset:0 atIndex:2];
        [enc setBuffer:b_cur offset:0 atIndex:3];
        [enc setBytes:&lnp length:sizeof(lnp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        MgVisShuffleParams sp{M, D, f2};
        [enc setComputePipelineState:p_vis_shuffle];
        [enc setBuffer:b_cur offset:0 atIndex:0];
        [enc setBuffer:b_shuf_idx offset:0 atIndex:1];
        [enc setBuffer:b_shuf offset:0 atIndex:2];
        [enc setBytes:&sp length:sizeof(sp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1, (D + 63u) / 64u, M)
            threadsPerThreadgroup:MTLSizeMake(f2, 64, 1)];

        encode_vision_linear(enc, M, b_shuf, vis_adapter_fc1, b_a1);
        MgVisBiasActParams a_gelu{M, AD, 0u, 1u, 0u};
        [enc setComputePipelineState:p_vis_bias_gelu];
        [enc setBuffer:b_a1 offset:0 atIndex:0];
        [enc setBuffer:b_a1 offset:0 atIndex:1];
        [enc setBuffer:b_a1 offset:0 atIndex:2];
        [enc setBytes:&a_gelu length:sizeof(a_gelu) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((AD + 255u) / 256u, M, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        encode_vision_linear(enc, M, b_a1, vis_adapter_fc2, b_a2);
        [enc setComputePipelineState:p_vis_bias_gelu];
        [enc setBuffer:b_a2 offset:0 atIndex:0];
        [enc setBuffer:b_a2 offset:0 atIndex:1];
        [enc setBuffer:b_a2 offset:0 atIndex:2];
        [enc setBytes:&a_gelu length:sizeof(a_gelu) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((AD + 255u) / 256u, M, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        encode_vision_linear(enc, M, b_a2, vis_proj, b_proj_raw);

        MgRmsNormParams pnorm{M, TD, vis_cfg.text_rms_norm_eps, 0u, 0u};
        [enc setComputePipelineState:p_rms];
        [enc setBuffer:b_proj_raw offset:0 atIndex:0];
        [enc setBuffer:b_proj_raw offset:0 atIndex:1];
        [enc setBuffer:b_final offset:0 atIndex:2];
        [enc setBytes:&pnorm length:sizeof(pnorm) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            throw std::runtime_error("MuseGlimmer Metal vision encode failed");
        }
        if (img.content_hash != 0u) {
            if (vis_cache.size() >= 4u) vis_cache.erase(vis_cache.begin());
            vis_cache.push_back({img.content_hash, img.num_tokens(), b_final});
        }
        return b_final;
    }

    void encode_linear(id<MTLComputeCommandEncoder> enc, uint32_t M,
                       id<MTLBuffer> A, const MetalNvfp4Weight& W, id<MTLBuffer> C) {
        MgNvfp4GemvParams gp{M, W.N, W.K, W.gscale};
        if (M == 1u) {
            [enc setComputePipelineState:p_gemv1];
            [enc setBuffer:A offset:0 atIndex:0];
            [enc setBuffer:W.fp4 offset:0 atIndex:1];
            [enc setBuffer:W.sc offset:0 atIndex:2];
            [enc setBuffer:C offset:0 atIndex:3];
            [enc setBytes:&gp length:sizeof(gp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((W.N + 7u) / 8u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (M <= 3u || (M == 4u && p_gemm16 == nil)) {
            [enc setComputePipelineState:p_gemvm[M]];
            [enc setBuffer:A offset:0 atIndex:0];
            [enc setBuffer:W.fp4 offset:0 atIndex:1];
            [enc setBuffer:W.sc offset:0 atIndex:2];
            [enc setBuffer:C offset:0 atIndex:3];
            [enc setBytes:&gp length:sizeof(gp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((W.N + 15u) / 16u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (M <= 32u && p_gemm16 != nil) {
            if (W.K >= 16384u && W.N <= 8192u && p_gemm16_splitk != nil && p_splitk4_reduce != nil) {
                const size_t need = 4u * (size_t)M * (size_t)W.N * sizeof(float);
                if (need > d_splitk_cap) {
                    d_splitk_buf = alloc_private(need);
                    d_splitk_cap = need;
                }
                [enc setComputePipelineState:p_gemm16_splitk];
                [enc setBuffer:A offset:0 atIndex:0];
                [enc setBuffer:W.fp4 offset:0 atIndex:1];
                [enc setBuffer:W.sc offset:0 atIndex:2];
                [enc setBuffer:d_splitk_buf offset:0 atIndex:3];
                [enc setBytes:&gp length:sizeof(gp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((W.N + 31u) / 32u, (M + 15u) / 16u, 4u)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                MgSwigluParams rp{M * W.N};
                uint32_t n4 = (M * W.N + 3u) / 4u;
                [enc setComputePipelineState:p_splitk4_reduce];
                [enc setBuffer:d_splitk_buf offset:0 atIndex:0];
                [enc setBuffer:C offset:0 atIndex:1];
                [enc setBytes:&rp length:sizeof(rp) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake((n4 + 255u) / 256u, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                [enc setComputePipelineState:p_gemm16];
                [enc setBuffer:A offset:0 atIndex:0];
                [enc setBuffer:W.fp4 offset:0 atIndex:1];
                [enc setBuffer:W.sc offset:0 atIndex:2];
                [enc setBuffer:C offset:0 atIndex:3];
                [enc setBytes:&gp length:sizeof(gp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((W.N + 31u) / 32u, (M + 15u) / 16u, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
        } else if (M < 96u) {
            [enc setComputePipelineState:p_gemm32];
            [enc setBuffer:A offset:0 atIndex:0];
            [enc setBuffer:W.fp4 offset:0 atIndex:1];
            [enc setBuffer:W.sc offset:0 atIndex:2];
            [enc setBuffer:C offset:0 atIndex:3];
            [enc setBytes:&gp length:sizeof(gp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((W.N + 63u) / 64u, (M + 31u) / 32u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (M >= 256u && p_dequant_bf16 != nil && p_bf16_gemm128 != nil) {
            const size_t need = (size_t)W.N * (size_t)W.K * 2u;
            if (need > d_w_deq_cap) {
                d_w_deq = alloc_private(need);
                d_w_deq_cap = need;
            }
            const uint32_t nblks = W.N * (W.K >> 4u);
            [enc setComputePipelineState:p_dequant_bf16];
            [enc setBuffer:W.fp4 offset:0 atIndex:0];
            [enc setBuffer:W.sc offset:0 atIndex:1];
            [enc setBuffer:d_w_deq offset:0 atIndex:2];
            [enc setBytes:&gp length:sizeof(gp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((nblks + 255u) / 256u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:p_bf16_gemm128];
            [enc setBuffer:A offset:0 atIndex:0];
            [enc setBuffer:d_w_deq offset:0 atIndex:1];
            [enc setBuffer:C offset:0 atIndex:2];
            [enc setBytes:&gp length:sizeof(gp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((W.N + 63u) / 64u, (M + 127u) / 128u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            [enc setComputePipelineState:p_gemm];
            [enc setBuffer:A offset:0 atIndex:0];
            [enc setBuffer:W.fp4 offset:0 atIndex:1];
            [enc setBuffer:W.sc offset:0 atIndex:2];
            [enc setBuffer:C offset:0 atIndex:3];
            [enc setBytes:&gp length:sizeof(gp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((W.N + 63u) / 64u, (M + 127u) / 128u, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    }

    void encode_qkvg_buf(id<MTLComputeCommandEncoder> enc, uint32_t M,
                         id<MTLBuffer> x_buf,
                         const MetalNvfp4Weight& wq, id<MTLBuffer> yq,
                         const MetalNvfp4Weight& wk, id<MTLBuffer> yk,
                         const MetalNvfp4Weight& wv, id<MTLBuffer> yv,
                         const MetalNvfp4Weight* wg, id<MTLBuffer> yg) {
        const uint32_t D = wq.K;
        const uint32_t Nq = wq.N;
        const uint32_t Nk = wk.N;
        const uint32_t Nv = wv.N;
        const uint32_t Ng = wg ? wg->N : 0u;
        const uint32_t total_N = Nq + Nk + Nv + Ng;
        id<MTLBuffer> g_fp4 = wg ? wg->fp4 : wq.fp4;
        id<MTLBuffer> g_sc = wg ? wg->sc : wq.sc;
        id<MTLBuffer> g_y = wg ? yg : yq;
        const float gsg = wg ? wg->gscale : 1.0f;
        if (M <= 3u || (M == 4u && p_qkvg16 == nil)) {
            MgNvfp4QkvgParams qp{
                M, D, Nq, Nk, Nv, Ng,
                wq.gscale, wk.gscale, wv.gscale, gsg
            };
            [enc setComputePipelineState:(M == 1u ? p_qkvg1 : p_qkvgm[M])];
            [enc setBuffer:x_buf offset:0 atIndex:0];
            [enc setBuffer:wq.fp4 offset:0 atIndex:1];
            [enc setBuffer:wq.sc offset:0 atIndex:2];
            [enc setBuffer:yq offset:0 atIndex:3];
            [enc setBuffer:wk.fp4 offset:0 atIndex:4];
            [enc setBuffer:wk.sc offset:0 atIndex:5];
            [enc setBuffer:yk offset:0 atIndex:6];
            [enc setBuffer:wv.fp4 offset:0 atIndex:7];
            [enc setBuffer:wv.sc offset:0 atIndex:8];
            [enc setBuffer:yv offset:0 atIndex:9];
            [enc setBuffer:g_fp4 offset:0 atIndex:10];
            [enc setBuffer:g_sc offset:0 atIndex:11];
            [enc setBuffer:g_y offset:0 atIndex:12];
            [enc setBytes:&qp length:sizeof(qp) atIndex:13];
            uint32_t tg_x = (M == 1u) ? ((total_N + 7u) / 8u) : ((total_N + 15u) / 16u);
            [enc dispatchThreadgroups:MTLSizeMake(tg_x, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (M <= 32u && p_qkvg16 != nil) {
            MgNvfp4QkvgParams qp{
                M, D, Nq, Nk, Nv, Ng,
                wq.gscale, wk.gscale, wv.gscale, gsg
            };
            [enc setComputePipelineState:p_qkvg16];
            [enc setBuffer:x_buf offset:0 atIndex:0];
            [enc setBuffer:wq.fp4 offset:0 atIndex:1];
            [enc setBuffer:wq.sc offset:0 atIndex:2];
            [enc setBuffer:wk.fp4 offset:0 atIndex:3];
            [enc setBuffer:wk.sc offset:0 atIndex:4];
            [enc setBuffer:wv.fp4 offset:0 atIndex:5];
            [enc setBuffer:wv.sc offset:0 atIndex:6];
            [enc setBuffer:g_fp4 offset:0 atIndex:7];
            [enc setBuffer:g_sc offset:0 atIndex:8];
            [enc setBuffer:yq offset:0 atIndex:9];
            [enc setBuffer:yk offset:0 atIndex:10];
            [enc setBuffer:yv offset:0 atIndex:11];
            [enc setBuffer:g_y offset:0 atIndex:12];
            [enc setBytes:&qp length:sizeof(qp) atIndex:13];
            [enc dispatchThreadgroups:MTLSizeMake((total_N + 31u) / 32u, (M + 15u) / 16u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            encode_linear(enc, M, x_buf, wq, yq);
            encode_linear(enc, M, x_buf, wk, yk);
            encode_linear(enc, M, x_buf, wv, yv);
            if (wg) encode_linear(enc, M, x_buf, *wg, yg);
        }
    }

    void encode_qkvg(id<MTLComputeCommandEncoder> enc, uint32_t M,
                     const MetalLayerWeights& lw, uint32_t, uint32_t, uint32_t) {
        encode_qkvg_buf(enc, M, d_norm, lw.q_proj, d_q, lw.k_proj, d_k,
                        lw.v_proj, d_v, &lw.gate_proj, d_gate);
    }

    void encode_gate_up_buf(id<MTLComputeCommandEncoder> enc, uint32_t M,
                            id<MTLBuffer> x_buf,
                            const MetalNvfp4Weight& wg, const MetalNvfp4Weight& wu,
                            id<MTLBuffer> out_buf, id<MTLBuffer> tmp_g, id<MTLBuffer> tmp_u) {
        const uint32_t I = wg.N;
        const uint32_t D = wg.K;
        if (M <= 3u || (M == 4u && p_gate_up16 == nil)) {
            MgNvfp4GateUpParams gup{M, I, D, wg.gscale, wu.gscale};
            [enc setComputePipelineState:(M == 1u ? p_gu1 : p_gum[M])];
            [enc setBuffer:x_buf offset:0 atIndex:0];
            [enc setBuffer:wg.fp4 offset:0 atIndex:1];
            [enc setBuffer:wg.sc offset:0 atIndex:2];
            [enc setBuffer:wu.fp4 offset:0 atIndex:3];
            [enc setBuffer:wu.sc offset:0 atIndex:4];
            [enc setBuffer:out_buf offset:0 atIndex:5];
            [enc setBytes:&gup length:sizeof(gup) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((I + 7u) / 8u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (M <= 32u && p_gate_up16 != nil) {
            MgNvfp4GateUpParams gup{M, I, D, wg.gscale, wu.gscale};
            [enc setComputePipelineState:p_gate_up16];
            [enc setBuffer:x_buf offset:0 atIndex:0];
            [enc setBuffer:wg.fp4 offset:0 atIndex:1];
            [enc setBuffer:wg.sc offset:0 atIndex:2];
            [enc setBuffer:wu.fp4 offset:0 atIndex:3];
            [enc setBuffer:wu.sc offset:0 atIndex:4];
            [enc setBuffer:out_buf offset:0 atIndex:5];
            [enc setBytes:&gup length:sizeof(gup) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((I + 31u) / 32u, (M + 15u) / 16u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            encode_linear(enc, M, x_buf, wg, tmp_g);
            encode_linear(enc, M, x_buf, wu, tmp_u);
            MgSwigluParams sp{M * I};
            [enc setComputePipelineState:p_swiglu];
            [enc setBuffer:tmp_g offset:0 atIndex:0];
            [enc setBuffer:tmp_u offset:0 atIndex:1];
            [enc setBuffer:out_buf offset:0 atIndex:2];
            [enc setBytes:&sp length:sizeof(sp) atIndex:3];
            uint32_t n4 = (M * I + 3u) / 4u;
            [enc dispatchThreadgroups:MTLSizeMake((n4 + 255u) / 256u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    }

    void encode_gate_up(id<MTLComputeCommandEncoder> enc, uint32_t M,
                        const MetalLayerWeights& lw, uint32_t, uint32_t) {
        encode_gate_up_buf(enc, M, d_norm, lw.mlp_gate_proj, lw.mlp_up_proj,
                           d_mlp_act, d_mlp_gate, d_mlp_up);
    }

    void encode_bf16_linear(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> X,
                            id<MTLBuffer> W, id<MTLBuffer> Y, uint32_t M, uint32_t N, uint32_t K) {
        GemvParams gp{M, N, K, 0u};
        if (M >= 2u && p_bf16_gemm32 != nil) {
            [enc setComputePipelineState:p_bf16_gemm32];
            [enc setBuffer:X offset:0 atIndex:0];
            [enc setBuffer:W offset:0 atIndex:1];
            [enc setBuffer:Y offset:0 atIndex:2];
            [enc setBytes:&gp length:sizeof(gp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, (M + 31u) / 32u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            [enc setComputePipelineState:p_bf16_gemv];
            [enc setBuffer:X offset:0 atIndex:0];
            [enc setBuffer:W offset:0 atIndex:1];
            [enc setBuffer:Y offset:0 atIndex:2];
            [enc setBuffer:Y offset:0 atIndex:3];
            [enc setBytes:&gp length:sizeof(gp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((N + 3u) / 4u, M, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    }

    void encode_lm_head_buf(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x_buf, id<MTLBuffer> logits_buf,
                            uint32_t n_logits, const MuseGlimmerConfig& cfg,
                            float out_mult_override = -1.0f, float softcap_override = -1.0f) {
        const uint32_t V = (uint32_t)cfg.vocab_size;
        const uint32_t D = (uint32_t)cfg.hidden_size;
        const float om = (out_mult_override >= 0.0f) ? out_mult_override : cfg.output_multiplier;
        const float sc = (softcap_override >= 0.0f) ? softcap_override : logit_softcap;
        if (n_logits >= 4u && n_logits <= 16u && p_lm_mpp16 != nil) {
            MgLmHeadParams lp{n_logits, V, D, lm_head.gscale, om, sc};
            [enc setComputePipelineState:p_lm_mpp16];
            [enc setBuffer:x_buf offset:0 atIndex:0];
            [enc setBuffer:lm_head.fp4 offset:0 atIndex:1];
            [enc setBuffer:lm_head.sc offset:0 atIndex:2];
            [enc setBuffer:logits_buf offset:0 atIndex:3];
            [enc setBytes:&lp length:sizeof(lp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((V + 31u) / 32u, (n_logits + 15u) / 16u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return;
        }
        if (n_logits >= 5u) {
            MgLmHeadParams lp{n_logits, V, D, lm_head.gscale, om, sc};
            [enc setComputePipelineState:p_lm_mpp32];
            [enc setBuffer:x_buf offset:0 atIndex:0];
            [enc setBuffer:lm_head.fp4 offset:0 atIndex:1];
            [enc setBuffer:lm_head.sc offset:0 atIndex:2];
            [enc setBuffer:logits_buf offset:0 atIndex:3];
            [enc setBytes:&lp length:sizeof(lp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((V + 63u) / 64u, (n_logits + 31u) / 32u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return;
        }
        MgLmHeadParams lp{n_logits, V, D, lm_head.gscale, om, sc};
        [enc setComputePipelineState:(n_logits == 1u ? p_lm1 : p_lmm[n_logits])];
        [enc setBuffer:x_buf offset:0 atIndex:0];
        [enc setBuffer:lm_head.fp4 offset:0 atIndex:1];
        [enc setBuffer:lm_head.sc offset:0 atIndex:2];
        [enc setBuffer:logits_buf offset:0 atIndex:3];
        [enc setBytes:&lp length:sizeof(lp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((V + 15u) / 16u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    void encode_lm_head(id<MTLComputeCommandEncoder> enc, uint32_t n_logits,
                        const MuseGlimmerConfig& cfg) {
        encode_lm_head_buf(enc, d_norm, d_logits_f32, n_logits, cfg);
    }

    void encode_argmax(id<MTLComputeCommandEncoder> enc, uint32_t B, uint32_t V) {
        MgArgmaxParams ap{B, V};
        [enc setComputePipelineState:p_argmax];
        [enc setBuffer:d_logits_f32 offset:0 atIndex:0];
        [enc setBuffer:d_out_ids offset:0 atIndex:1];
        [enc setBytes:&ap length:sizeof(ap) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void ensure_pf_scratch(uint32_t rows, uint32_t Hq, uint32_t n_splits) {
        const size_t qb_bytes = (size_t)rows * (size_t)Hq * sizeof(float);
        if (qb_bytes > d_pf_q_bias_cap) {
            d_pf_q_bias = alloc_private(qb_bytes);
            d_pf_q_bias_cap = qb_bytes;
        }
        const size_t ml_bytes = (size_t)rows * (size_t)Hq * (size_t)n_splits * 2u * sizeof(float);
        if (ml_bytes > d_pf_part_ml_cap) {
            d_pf_part_ml = alloc_private(ml_bytes);
            d_pf_part_ml_cap = ml_bytes;
        }
        const size_t o_bytes = (size_t)rows * (size_t)Hq * (size_t)n_splits * 128u * sizeof(float);
        if (o_bytes > d_pf_part_o_cap) {
            d_pf_part_o = alloc_private(o_bytes);
            d_pf_part_o_cap = o_bytes;
        }
    }

    void ensure_gqa_scratch(uint32_t rows, uint32_t Hq, uint32_t HD, uint32_t n_splits) {
        const size_t ml_bytes = (size_t)rows * (size_t)Hq * (size_t)n_splits * sizeof(float);
        const size_t o_bytes = ml_bytes * (size_t)HD;
        if (ml_bytes > d_gqa_part_ml_cap || d_gqa_part_m == nil || d_gqa_part_l == nil) {
            d_gqa_part_m = alloc_private(ml_bytes);
            d_gqa_part_l = alloc_private(ml_bytes);
            d_gqa_part_ml_cap = ml_bytes;
        }
        if (o_bytes > d_gqa_part_o_cap || d_gqa_part_o == nil) {
            d_gqa_part_o = alloc_private(o_bytes);
            d_gqa_part_o_cap = o_bytes;
        }
    }

    void encode_gqa_quant_single_slot(
        id<MTLComputeCommandEncoder> enc, const MuseGlimmerConfig& cfg,
        const MetalLayerWeights& lw, uint32_t T, uint32_t start_pos,
        uint32_t slot_id, uint32_t Hq, uint32_t Hkv, uint32_t HD) {
        const uint32_t k_len = start_pos + T;
        const uint32_t n_splits = (T >= 16u)
            ? 1u
            : std::min<uint32_t>(kAttnMaxSplits, std::max<uint32_t>(1u, (k_len + 511u) / 512u));
        ensure_gqa_scratch(T, Hq, HD, n_splits);

        MgQkRopeParams qkp{
            T, start_pos, Hq, Hkv, HD, lw.kv_cap, slot_id, lw.slot_stride,
            0.0f, cfg.rms_norm_eps, cfg.qk_scale_factor
        };
        [enc setComputePipelineState:p_qk_norm_inplace];
        [enc setBuffer:d_q offset:0 atIndex:0];
        [enc setBuffer:d_k offset:0 atIndex:1];
        [enc setBytes:&qkp length:sizeof(qkp) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(Hq + Hkv, T, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        if (lw.gqa_kv_dtype == GqaKvDtype::FP8) {
            GqaKvWriteParams wp{T, start_pos, Hkv, HD, lw.kv_cap, slot_id, lw.gqa_slot_tok_stride, 0u};
            [enc setComputePipelineState:p_gqa_fp8_w];
            [enc setBuffer:d_k offset:0 atIndex:0];
            [enc setBuffer:d_v offset:0 atIndex:1];
            [enc setBuffer:lw.k_cache_fp8 offset:0 atIndex:2];
            [enc setBuffer:lw.v_cache_fp8 offset:0 atIndex:3];
            [enc setBuffer:lw.k_scale_fp8 offset:0 atIndex:4];
            [enc setBuffer:lw.v_scale_fp8 offset:0 atIndex:5];
            [enc setBytes:&wp length:sizeof(wp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(Hkv, T, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            GqaKvAttnParams ap{T, start_pos, Hq, Hkv, HD, lw.kv_cap, slot_id, lw.gqa_slot_tok_stride, n_splits, 1u, 0u};
            const bool use_gqa4 = (HD == 128u && Hkv > 0u && (Hq % Hkv) == 0u && ((Hq / Hkv) % 4u) == 0u && p_gqa_fp8_gqa4_sk != nil);
            [enc setComputePipelineState:use_gqa4 ? p_gqa_fp8_gqa4_sk : p_gqa_fp8_sk];
            [enc setBuffer:d_q offset:0 atIndex:0];
            [enc setBuffer:lw.k_cache_fp8 offset:0 atIndex:1];
            [enc setBuffer:lw.v_cache_fp8 offset:0 atIndex:2];
            [enc setBuffer:lw.k_scale_fp8 offset:0 atIndex:3];
            [enc setBuffer:lw.v_scale_fp8 offset:0 atIndex:4];
            [enc setBuffer:d_gqa_part_m offset:0 atIndex:5];
            [enc setBuffer:d_gqa_part_l offset:0 atIndex:6];
            [enc setBuffer:d_gqa_part_o offset:0 atIndex:7];
            [enc setBytes:&ap length:sizeof(ap) atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(use_gqa4 ? ((Hq + 3u) / 4u) : Hq, T, n_splits)
                threadsPerThreadgroup:MTLSizeMake(use_gqa4 ? 128 : 32, 1, 1)];

            [enc setComputePipelineState:p_gqa_fp8_red];
            [enc setBuffer:d_gate offset:0 atIndex:0];
            [enc setBuffer:d_gqa_part_m offset:0 atIndex:1];
            [enc setBuffer:d_gqa_part_l offset:0 atIndex:2];
            [enc setBuffer:d_gqa_part_o offset:0 atIndex:3];
            [enc setBuffer:d_attn_out offset:0 atIndex:4];
            [enc setBytes:&ap length:sizeof(ap) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(Hq, T, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        } else {
            const uint32_t first_sb_pos = (start_pos + 15u) & ~15u;
            const uint32_t end_pos = start_pos + T;
            const uint32_t sealed_sbs = (end_pos > first_sb_pos) ? ((end_pos - first_sb_pos) >> 4) : 0u;
            const uint32_t lead_T = (sealed_sbs > 0u) ? (first_sb_pos - start_pos) : T;
            const uint32_t tail_start = (sealed_sbs > 0u) ? (first_sb_pos + sealed_sbs * 16u) : end_pos;
            const uint32_t tail_T = end_pos - tail_start;
            const size_t row_bytes = (size_t)Hkv * (size_t)HD * 2u;

            if (lead_T > 0u) {
                GqaKvWriteParams wp{lead_T, start_pos, Hkv, HD, lw.kv_cap, slot_id, lw.gqa_slot_tok_stride, lw.gqa_slot_sb_stride};
                [enc setComputePipelineState:p_gqa_skv_wt];
                [enc setBuffer:d_k offset:0 atIndex:0];
                [enc setBuffer:d_v offset:0 atIndex:1];
                [enc setBuffer:lw.k_cache_i4 offset:0 atIndex:2];
                [enc setBuffer:lw.v_cache_i4 offset:0 atIndex:3];
                [enc setBuffer:lw.k_scale_i4 offset:0 atIndex:4];
                [enc setBuffer:lw.v_scale_i4 offset:0 atIndex:5];
                [enc setBuffer:lw.k_mu_i4 offset:0 atIndex:6];
                [enc setBuffer:lw.v_mu_i4 offset:0 atIndex:7];
                [enc setBuffer:lw.k_mu_scale_i4 offset:0 atIndex:8];
                [enc setBuffer:lw.v_mu_scale_i4 offset:0 atIndex:9];
                [enc setBytes:&wp length:sizeof(wp) atIndex:10];
                [enc dispatchThreadgroups:MTLSizeMake(Hkv, lead_T, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }
            if (sealed_sbs > 0u) {
                const size_t sb_off = (size_t)lead_T * row_bytes;
                GqaKvWriteParams wp{sealed_sbs, first_sb_pos, Hkv, HD, lw.kv_cap, slot_id, lw.gqa_slot_tok_stride, lw.gqa_slot_sb_stride};
                [enc setComputePipelineState:p_gqa_skv_seal];
                [enc setBuffer:d_k offset:sb_off atIndex:0];
                [enc setBuffer:d_v offset:sb_off atIndex:1];
                [enc setBuffer:lw.k_cache_i4 offset:0 atIndex:2];
                [enc setBuffer:lw.v_cache_i4 offset:0 atIndex:3];
                [enc setBuffer:lw.k_scale_i4 offset:0 atIndex:4];
                [enc setBuffer:lw.v_scale_i4 offset:0 atIndex:5];
                [enc setBuffer:lw.k_mu_i4 offset:0 atIndex:6];
                [enc setBuffer:lw.v_mu_i4 offset:0 atIndex:7];
                [enc setBuffer:lw.k_mu_scale_i4 offset:0 atIndex:8];
                [enc setBuffer:lw.v_mu_scale_i4 offset:0 atIndex:9];
                [enc setBytes:&wp length:sizeof(wp) atIndex:10];
                [enc dispatchThreadgroups:MTLSizeMake(Hkv, sealed_sbs, 1) threadsPerThreadgroup:MTLSizeMake(HD, 1, 1)];
            }
            if (tail_T > 0u) {
                const size_t tail_off = (size_t)(tail_start - start_pos) * row_bytes;
                GqaKvWriteParams wp{tail_T, tail_start, Hkv, HD, lw.kv_cap, slot_id, lw.gqa_slot_tok_stride, lw.gqa_slot_sb_stride};
                [enc setComputePipelineState:p_gqa_skv_wt];
                [enc setBuffer:d_k offset:tail_off atIndex:0];
                [enc setBuffer:d_v offset:tail_off atIndex:1];
                [enc setBuffer:lw.k_cache_i4 offset:0 atIndex:2];
                [enc setBuffer:lw.v_cache_i4 offset:0 atIndex:3];
                [enc setBuffer:lw.k_scale_i4 offset:0 atIndex:4];
                [enc setBuffer:lw.v_scale_i4 offset:0 atIndex:5];
                [enc setBuffer:lw.k_mu_i4 offset:0 atIndex:6];
                [enc setBuffer:lw.v_mu_i4 offset:0 atIndex:7];
                [enc setBuffer:lw.k_mu_scale_i4 offset:0 atIndex:8];
                [enc setBuffer:lw.v_mu_scale_i4 offset:0 atIndex:9];
                [enc setBytes:&wp length:sizeof(wp) atIndex:10];
                [enc dispatchThreadgroups:MTLSizeMake(Hkv, tail_T, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }

            GqaKvAttnParams ap{T, start_pos, Hq, Hkv, HD, lw.kv_cap, slot_id, lw.gqa_slot_tok_stride, n_splits, 1u, lw.gqa_slot_sb_stride};
            const bool use_gqa4 = (HD == 128u && Hkv > 0u && (Hq % Hkv) == 0u && ((Hq / Hkv) % 4u) == 0u && p_gqa_skv_gqa4_sk != nil);
            [enc setComputePipelineState:use_gqa4 ? p_gqa_skv_gqa4_sk : p_gqa_skv_sk];
            [enc setBuffer:d_q offset:0 atIndex:0];
            [enc setBuffer:lw.k_cache_i4 offset:0 atIndex:1];
            [enc setBuffer:lw.v_cache_i4 offset:0 atIndex:2];
            [enc setBuffer:lw.k_scale_i4 offset:0 atIndex:3];
            [enc setBuffer:lw.v_scale_i4 offset:0 atIndex:4];
            [enc setBuffer:lw.k_mu_i4 offset:0 atIndex:5];
            [enc setBuffer:lw.v_mu_i4 offset:0 atIndex:6];
            [enc setBuffer:lw.k_mu_scale_i4 offset:0 atIndex:7];
            [enc setBuffer:lw.v_mu_scale_i4 offset:0 atIndex:8];
            [enc setBuffer:d_gqa_part_m offset:0 atIndex:9];
            [enc setBuffer:d_gqa_part_l offset:0 atIndex:10];
            [enc setBuffer:d_gqa_part_o offset:0 atIndex:11];
            [enc setBytes:&ap length:sizeof(ap) atIndex:12];
            [enc dispatchThreadgroups:MTLSizeMake(use_gqa4 ? ((Hq + 3u) / 4u) : Hq, T, n_splits)
                threadsPerThreadgroup:MTLSizeMake(use_gqa4 ? 128 : 32, 1, 1)];

            [enc setComputePipelineState:p_gqa_skv_red];
            [enc setBuffer:d_gate offset:0 atIndex:0];
            [enc setBuffer:d_gqa_part_m offset:0 atIndex:1];
            [enc setBuffer:d_gqa_part_l offset:0 atIndex:2];
            [enc setBuffer:d_gqa_part_o offset:0 atIndex:3];
            [enc setBuffer:d_attn_out offset:0 atIndex:4];
            [enc setBytes:&ap length:sizeof(ap) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(Hq, T, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }
    }

    void encode_gqa_quant_batch_decode(
        id<MTLComputeCommandEncoder> enc, const MuseGlimmerConfig& cfg,
        const MetalLayerWeights& lw, uint32_t B, uint32_t max_pos_hint,
        uint32_t Hq, uint32_t Hkv, uint32_t HD) {
        const uint32_t k_len = max_pos_hint + 1u;
        const uint32_t n_splits = std::min<uint32_t>(
            kAttnMaxSplits, std::max<uint32_t>(1u, (k_len + 511u) / 512u));
        ensure_gqa_scratch(B, Hq, HD, n_splits);

        MgQkRopeParams qkp{
            B, 0u, Hq, Hkv, HD, lw.kv_cap, 0u, lw.slot_stride,
            0.0f, cfg.rms_norm_eps, cfg.qk_scale_factor
        };
        [enc setComputePipelineState:p_qk_norm_inplace];
        [enc setBuffer:d_q offset:0 atIndex:0];
        [enc setBuffer:d_k offset:0 atIndex:1];
        [enc setBytes:&qkp length:sizeof(qkp) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(Hq + Hkv, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        if (lw.gqa_kv_dtype == GqaKvDtype::FP8) {
            GqaKvWriteParams wp{B, 0u, Hkv, HD, lw.kv_cap, 0u, lw.gqa_slot_tok_stride, 0u};
            [enc setComputePipelineState:p_gqa_fp8_wb];
            [enc setBuffer:d_k offset:0 atIndex:0];
            [enc setBuffer:d_v offset:0 atIndex:1];
            [enc setBuffer:lw.k_cache_fp8 offset:0 atIndex:2];
            [enc setBuffer:lw.v_cache_fp8 offset:0 atIndex:3];
            [enc setBuffer:lw.k_scale_fp8 offset:0 atIndex:4];
            [enc setBuffer:lw.v_scale_fp8 offset:0 atIndex:5];
            [enc setBuffer:d_slots offset:0 atIndex:6];
            [enc setBuffer:d_positions offset:0 atIndex:7];
            [enc setBytes:&wp length:sizeof(wp) atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(Hkv, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            GqaKvAttnParams ap{B, 0u, Hq, Hkv, HD, lw.kv_cap, 0u, lw.gqa_slot_tok_stride, n_splits, 1u, 0u};
            [enc setComputePipelineState:p_gqa_fp8_bsk];
            [enc setBuffer:d_q offset:0 atIndex:0];
            [enc setBuffer:lw.k_cache_fp8 offset:0 atIndex:1];
            [enc setBuffer:lw.v_cache_fp8 offset:0 atIndex:2];
            [enc setBuffer:lw.k_scale_fp8 offset:0 atIndex:3];
            [enc setBuffer:lw.v_scale_fp8 offset:0 atIndex:4];
            [enc setBuffer:d_gqa_part_m offset:0 atIndex:5];
            [enc setBuffer:d_gqa_part_l offset:0 atIndex:6];
            [enc setBuffer:d_gqa_part_o offset:0 atIndex:7];
            [enc setBuffer:d_slots offset:0 atIndex:8];
            [enc setBuffer:d_positions offset:0 atIndex:9];
            [enc setBytes:&ap length:sizeof(ap) atIndex:10];
            [enc dispatchThreadgroups:MTLSizeMake(Hq, B, n_splits) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            [enc setComputePipelineState:p_gqa_fp8_bred];
            [enc setBuffer:d_gate offset:0 atIndex:0];
            [enc setBuffer:d_gqa_part_m offset:0 atIndex:1];
            [enc setBuffer:d_gqa_part_l offset:0 atIndex:2];
            [enc setBuffer:d_gqa_part_o offset:0 atIndex:3];
            [enc setBuffer:d_attn_out offset:0 atIndex:4];
            [enc setBytes:&ap length:sizeof(ap) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(Hq, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        } else {
            GqaKvWriteParams wp{B, 0u, Hkv, HD, lw.kv_cap, 0u, lw.gqa_slot_tok_stride, lw.gqa_slot_sb_stride};
            [enc setComputePipelineState:p_gqa_skv_wb];
            [enc setBuffer:d_k offset:0 atIndex:0];
            [enc setBuffer:d_v offset:0 atIndex:1];
            [enc setBuffer:lw.k_cache_i4 offset:0 atIndex:2];
            [enc setBuffer:lw.v_cache_i4 offset:0 atIndex:3];
            [enc setBuffer:lw.k_scale_i4 offset:0 atIndex:4];
            [enc setBuffer:lw.v_scale_i4 offset:0 atIndex:5];
            [enc setBuffer:lw.k_mu_i4 offset:0 atIndex:6];
            [enc setBuffer:lw.v_mu_i4 offset:0 atIndex:7];
            [enc setBuffer:lw.k_mu_scale_i4 offset:0 atIndex:8];
            [enc setBuffer:lw.v_mu_scale_i4 offset:0 atIndex:9];
            [enc setBuffer:d_slots offset:0 atIndex:10];
            [enc setBuffer:d_positions offset:0 atIndex:11];
            [enc setBytes:&wp length:sizeof(wp) atIndex:12];
            [enc dispatchThreadgroups:MTLSizeMake(Hkv, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            GqaKvAttnParams ap{B, 0u, Hq, Hkv, HD, lw.kv_cap, 0u, lw.gqa_slot_tok_stride, n_splits, 1u, lw.gqa_slot_sb_stride};
            [enc setComputePipelineState:p_gqa_skv_bsk];
            [enc setBuffer:d_q offset:0 atIndex:0];
            [enc setBuffer:lw.k_cache_i4 offset:0 atIndex:1];
            [enc setBuffer:lw.v_cache_i4 offset:0 atIndex:2];
            [enc setBuffer:lw.k_scale_i4 offset:0 atIndex:3];
            [enc setBuffer:lw.v_scale_i4 offset:0 atIndex:4];
            [enc setBuffer:lw.k_mu_i4 offset:0 atIndex:5];
            [enc setBuffer:lw.v_mu_i4 offset:0 atIndex:6];
            [enc setBuffer:lw.k_mu_scale_i4 offset:0 atIndex:7];
            [enc setBuffer:lw.v_mu_scale_i4 offset:0 atIndex:8];
            [enc setBuffer:d_gqa_part_m offset:0 atIndex:9];
            [enc setBuffer:d_gqa_part_l offset:0 atIndex:10];
            [enc setBuffer:d_gqa_part_o offset:0 atIndex:11];
            [enc setBuffer:d_slots offset:0 atIndex:12];
            [enc setBuffer:d_positions offset:0 atIndex:13];
            [enc setBytes:&ap length:sizeof(ap) atIndex:14];
            [enc dispatchThreadgroups:MTLSizeMake(Hq, B, n_splits) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            [enc setComputePipelineState:p_gqa_skv_bred];
            [enc setBuffer:d_gate offset:0 atIndex:0];
            [enc setBuffer:d_gqa_part_m offset:0 atIndex:1];
            [enc setBuffer:d_gqa_part_l offset:0 atIndex:2];
            [enc setBuffer:d_gqa_part_o offset:0 atIndex:3];
            [enc setBuffer:d_attn_out offset:0 atIndex:4];
            [enc setBytes:&ap length:sizeof(ap) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(Hq, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }
    }

    void encode_pinforge_single_slot(
        id<MTLComputeCommandEncoder> enc, const MuseGlimmerConfig& cfg,
        const MetalLayerWeights& lw, uint32_t T, uint32_t start_pos,
        uint32_t slot_id, uint32_t Hq, uint32_t Hkv, uint32_t HD) {
        const uint32_t max_pos = start_pos + T - 1u;
        const uint32_t k_len = max_pos + 1u;
        const uint32_t n_splits = (T >= 16u)
            ? 1u
            : std::min<uint32_t>(kAttnMaxSplits, std::max<uint32_t>(1u, (k_len + 1023u) / 1024u));
        ensure_pf_scratch(T, Hq, n_splits);

        MgPinForgeEncodeParams ep{
            T, start_pos, Hq, Hkv, HD, lw.kv_cap, slot_id, lw.pf_slot_tok_stride,
            cfg.rms_norm_eps, cfg.qk_scale_factor
        };
        if (start_pos == 0u) {
            [enc setComputePipelineState:p_pf_mu];
            [enc setBuffer:d_k offset:0 atIndex:0];
            [enc setBuffer:lw.mu_k offset:0 atIndex:1];
            [enc setBytes:&ep length:sizeof(ep) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(Hkv, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }
        [enc setComputePipelineState:p_pf_enc];
        [enc setBuffer:d_q offset:0 atIndex:0];
        [enc setBuffer:d_k offset:0 atIndex:1];
        [enc setBuffer:d_v offset:0 atIndex:2];
        [enc setBuffer:lw.mu_k offset:0 atIndex:3];
        [enc setBuffer:lw.k_cache_i2 offset:0 atIndex:4];
        [enc setBuffer:lw.v_cache_i2 offset:0 atIndex:5];
        [enc setBuffer:lw.k_scale_i2 offset:0 atIndex:6];
        [enc setBuffer:lw.v_scale_i2 offset:0 atIndex:7];
        [enc setBuffer:d_pf_q_bias offset:0 atIndex:8];
        [enc setBytes:&ep length:sizeof(ep) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(Hq + Hkv, T, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        MgPinForgeAttnParams ap{
            T, start_pos, Hq, Hkv, HD, lw.kv_cap, slot_id, lw.pf_slot_tok_stride, n_splits
        };
        [enc setComputePipelineState:p_pf_sk];
        [enc setBuffer:d_q offset:0 atIndex:0];
        [enc setBuffer:d_pf_q_bias offset:0 atIndex:1];
        [enc setBuffer:lw.k_cache_i2 offset:0 atIndex:2];
        [enc setBuffer:lw.v_cache_i2 offset:0 atIndex:3];
        [enc setBuffer:lw.k_scale_i2 offset:0 atIndex:4];
        [enc setBuffer:lw.v_scale_i2 offset:0 atIndex:5];
        [enc setBuffer:d_pf_part_ml offset:0 atIndex:6];
        [enc setBuffer:d_pf_part_o offset:0 atIndex:7];
        [enc setBytes:&ap length:sizeof(ap) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake((Hq + 3u) / 4u, T, n_splits)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:p_pf_sk_red];
        [enc setBuffer:d_gate offset:0 atIndex:0];
        [enc setBuffer:d_pf_part_ml offset:0 atIndex:1];
        [enc setBuffer:d_pf_part_o offset:0 atIndex:2];
        [enc setBuffer:d_attn_out offset:0 atIndex:3];
        [enc setBytes:&ap length:sizeof(ap) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(Hq, T, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }

    void encode_pinforge_batch_decode(
        id<MTLComputeCommandEncoder> enc, const MuseGlimmerConfig& cfg,
        const MetalLayerWeights& lw, uint32_t B, uint32_t max_pos_hint,
        uint32_t Hq, uint32_t Hkv, uint32_t HD) {
        const uint32_t k_len = max_pos_hint + 1u;
        const uint32_t n_splits = std::min<uint32_t>(
            kAttnMaxSplits, std::max<uint32_t>(1u, (k_len + 1023u) / 1024u));
        ensure_pf_scratch(B, Hq, n_splits);

        MgPinForgeEncodeParams ep{
            B, 0u, Hq, Hkv, HD, lw.kv_cap, 0u, lw.pf_slot_tok_stride,
            cfg.rms_norm_eps, cfg.qk_scale_factor
        };
        [enc setComputePipelineState:p_pf_enc_b];
        [enc setBuffer:d_q offset:0 atIndex:0];
        [enc setBuffer:d_k offset:0 atIndex:1];
        [enc setBuffer:d_v offset:0 atIndex:2];
        [enc setBuffer:lw.mu_k offset:0 atIndex:3];
        [enc setBuffer:lw.k_cache_i2 offset:0 atIndex:4];
        [enc setBuffer:lw.v_cache_i2 offset:0 atIndex:5];
        [enc setBuffer:lw.k_scale_i2 offset:0 atIndex:6];
        [enc setBuffer:lw.v_scale_i2 offset:0 atIndex:7];
        [enc setBuffer:d_pf_q_bias offset:0 atIndex:8];
        [enc setBuffer:d_slots offset:0 atIndex:9];
        [enc setBuffer:d_positions offset:0 atIndex:10];
        [enc setBytes:&ep length:sizeof(ep) atIndex:11];
        [enc dispatchThreadgroups:MTLSizeMake(Hq + Hkv, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        MgPinForgeAttnParams ap{
            B, 0u, Hq, Hkv, HD, lw.kv_cap, 0u, lw.pf_slot_tok_stride, n_splits
        };
        [enc setComputePipelineState:p_pf_bsk];
        [enc setBuffer:d_q offset:0 atIndex:0];
        [enc setBuffer:d_pf_q_bias offset:0 atIndex:1];
        [enc setBuffer:lw.k_cache_i2 offset:0 atIndex:2];
        [enc setBuffer:lw.v_cache_i2 offset:0 atIndex:3];
        [enc setBuffer:lw.k_scale_i2 offset:0 atIndex:4];
        [enc setBuffer:lw.v_scale_i2 offset:0 atIndex:5];
        [enc setBuffer:d_pf_part_ml offset:0 atIndex:6];
        [enc setBuffer:d_pf_part_o offset:0 atIndex:7];
        [enc setBuffer:d_slots offset:0 atIndex:8];
        [enc setBuffer:d_positions offset:0 atIndex:9];
        [enc setBytes:&ap length:sizeof(ap) atIndex:10];
        [enc dispatchThreadgroups:MTLSizeMake((Hq + 3u) / 4u, B, n_splits)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:p_pf_bsk_red];
        [enc setBuffer:d_gate offset:0 atIndex:0];
        [enc setBuffer:d_pf_part_ml offset:0 atIndex:1];
        [enc setBuffer:d_pf_part_o offset:0 atIndex:2];
        [enc setBuffer:d_attn_out offset:0 atIndex:3];
        [enc setBytes:&ap length:sizeof(ap) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(Hq, B, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }

    void encode_single_slot_attn(id<MTLComputeCommandEncoder> enc, const MuseGlimmerConfig& cfg,
                                 const MetalLayerWeights& lw, uint32_t T, uint32_t start_pos,
                                 uint32_t slot_id, uint32_t Hq, uint32_t Hkv, uint32_t HD) {
        const uint32_t sw = lw.is_sliding ? (uint32_t)cfg.sliding_window : 0u;
        MgAttnParams attnp{T, start_pos, Hq, Hkv, HD, lw.kv_cap, sw, slot_id, lw.slot_stride};
        if (T >= 16u && HD == 128u) {
            [enc setComputePipelineState:p_attn_p];
            [enc setBuffer:d_q offset:0 atIndex:0];
            [enc setBuffer:d_gate offset:0 atIndex:1];
            [enc setBuffer:lw.k_cache offset:0 atIndex:2];
            [enc setBuffer:lw.v_cache offset:0 atIndex:3];
            [enc setBuffer:d_attn_out offset:0 atIndex:4];
            [enc setBytes:&attnp length:sizeof(attnp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(Hq, (T + 31u) / 32u, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            return;
        }
        const uint32_t max_pos = start_pos + T - 1u;
        if (muse_glimmer_use_gqa_splitk_attn((int)T, (int)Hq, (int)Hkv, (int)HD) &&
            T <= attn_sk_max_rows && p_attn_d_sk_red != nil) {
            const uint32_t hpw = (Hq / Hkv) / 4u;
            if (hpw <= 4u && p_attn_gqa_d[hpw] != nil) {
                const uint32_t n_splits = (uint32_t)muse_glimmer_gqa_splitk_num_splits(
                    (int)T, (int)Hkv, (int)max_pos, (int)sw, false, true, (int)kAttnMaxSplits);
                MgAttnSplitKParams skp{T, start_pos, Hq, Hkv, HD, lw.kv_cap, sw, slot_id, lw.slot_stride, n_splits};
                [enc setComputePipelineState:p_attn_gqa_d[hpw]];
                [enc setBuffer:d_q offset:0 atIndex:0];
                [enc setBuffer:d_gate offset:0 atIndex:1];
                [enc setBuffer:lw.k_cache offset:0 atIndex:2];
                [enc setBuffer:lw.v_cache offset:0 atIndex:3];
                [enc setBuffer:d_attn_out offset:0 atIndex:4];
                [enc setBuffer:d_attn_sk_m offset:0 atIndex:5];
                [enc setBuffer:d_attn_sk_l offset:0 atIndex:6];
                [enc setBuffer:d_attn_sk_o offset:0 atIndex:7];
                [enc setBytes:&skp length:sizeof(skp) atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(Hkv, n_splits, T)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                if (n_splits > 1u) {
                    [enc setComputePipelineState:p_attn_d_sk_red];
                    [enc setBuffer:d_gate offset:0 atIndex:0];
                    [enc setBuffer:d_attn_sk_m offset:0 atIndex:1];
                    [enc setBuffer:d_attn_sk_l offset:0 atIndex:2];
                    [enc setBuffer:d_attn_sk_o offset:0 atIndex:3];
                    [enc setBuffer:d_attn_out offset:0 atIndex:4];
                    [enc setBytes:&skp length:sizeof(skp) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(Hq, T, 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                }
                return;
            }
        }
        const uint32_t eff_k_len = (sw > 0u) ? std::min<uint32_t>(max_pos + 1u, sw) : (max_pos + 1u);
        if (eff_k_len >= 1024u && HD == 128u && p_attn_d_sk != nil && p_attn_d_sk_red != nil) {
            uint32_t n_splits = std::min<uint32_t>(kAttnMaxSplits, std::max<uint32_t>(2u, (eff_k_len + 511u) / 512u));
            MgAttnSplitKParams skp{T, start_pos, Hq, Hkv, HD, lw.kv_cap, sw, slot_id, lw.slot_stride, n_splits};
            [enc setComputePipelineState:p_attn_d_sk];
            [enc setBuffer:d_q offset:0 atIndex:0];
            [enc setBuffer:lw.k_cache offset:0 atIndex:1];
            [enc setBuffer:lw.v_cache offset:0 atIndex:2];
            [enc setBuffer:d_attn_sk_m offset:0 atIndex:3];
            [enc setBuffer:d_attn_sk_l offset:0 atIndex:4];
            [enc setBuffer:d_attn_sk_o offset:0 atIndex:5];
            [enc setBytes:&skp length:sizeof(skp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(Hq, T, n_splits)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:p_attn_d_sk_red];
            [enc setBuffer:d_gate offset:0 atIndex:0];
            [enc setBuffer:d_attn_sk_m offset:0 atIndex:1];
            [enc setBuffer:d_attn_sk_l offset:0 atIndex:2];
            [enc setBuffer:d_attn_sk_o offset:0 atIndex:3];
            [enc setBuffer:d_attn_out offset:0 atIndex:4];
            [enc setBytes:&skp length:sizeof(skp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(Hq, T, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            return;
        }
        [enc setComputePipelineState:p_attn_d];
        [enc setBuffer:d_q offset:0 atIndex:0];
        [enc setBuffer:d_gate offset:0 atIndex:1];
        [enc setBuffer:lw.k_cache offset:0 atIndex:2];
        [enc setBuffer:lw.v_cache offset:0 atIndex:3];
        [enc setBuffer:d_attn_out offset:0 atIndex:4];
        [enc setBytes:&attnp length:sizeof(attnp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(Hq, T, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    void encode_single_slot_kvqsa_and_attn(
        id<MTLComputeCommandEncoder> enc, const MuseGlimmerConfig& cfg,
        const MetalLayerWeights& lw, uint32_t T, uint32_t start_pos,
        uint32_t slot_id, uint32_t Hq, uint32_t Hkv, uint32_t HD, bool save_snaps) {
        if (bsa_loaded && lw.has_bsa) {
            const uint32_t bs = (uint32_t)bsa_cfg_active.effective_block_size();
            int b0 = 0, b1 = 0;
            bsa_cfg_active.completed_block_range((int)start_pos, (int)T, b0, b1);
            const uint32_t ub0 = (uint32_t)b0;
            const uint32_t ub1 = std::min<uint32_t>((uint32_t)b1, bsa_max_blocks);
            if (ub0 < ub1) {
                MgBsaSummaryParams sump{ub0, ub1, Hkv, HD, bs, slot_id, lw.slot_stride, bsa_max_blocks};
                [enc setComputePipelineState:p_bsa_k_summary];
                [enc setBuffer:lw.k_cache offset:0 atIndex:0];
                [enc setBuffer:lw.bsa_blk_k offset:0 atIndex:1];
                [enc setBytes:&sump length:sizeof(sump) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(ub1 - ub0, Hkv, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            const bool use_sparse =
                (T <= kKvqsaMaxSparseT) &&
                (HD == 128u) &&
                bsa_cfg_active.should_use_sparse((int)start_pos);
            if (!use_sparse) {
                encode_single_slot_attn(enc, cfg, lw, T, start_pos, slot_id, Hq, Hkv, HD);
                return;
            }
            const uint32_t n_sink = (uint32_t)bsa_cfg_active.effective_sink_blocks();
            const uint32_t n_topk = (uint32_t)bsa_cfg_active.effective_top_k_blocks();
            const uint32_t n_sel = n_sink + n_topk;
            const uint32_t n_loc = (uint32_t)bsa_cfg_active.effective_local_blocks();
            const uint32_t max_pos = start_pos + T - 1u;
            const uint32_t max_pin0 = (uint32_t)bsa_cfg_active.pin0_for_pos((int)max_pos);

            MgBsaScoreParams scp{
                T, start_pos, max_pin0, Hq, Hkv, HD, bs, n_sink, n_loc, slot_id, bsa_max_blocks
            };
            [enc setComputePipelineState:p_bsa_score];
            [enc setBuffer:d_q offset:0 atIndex:0];
            [enc setBuffer:lw.bsa_blk_k offset:0 atIndex:1];
            [enc setBuffer:d_bsa_scores offset:0 atIndex:2];
            [enc setBytes:&scp length:sizeof(scp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((max_pin0 + 127u) / 128u, T, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            MgBsaTopkParams tkp{T, start_pos, max_pin0, bs, n_sink, n_topk, n_loc};
            [enc setComputePipelineState:p_bsa_topk];
            [enc setBuffer:d_bsa_scores offset:0 atIndex:0];
            [enc setBuffer:d_bsa_sel offset:0 atIndex:1];
            [enc setBytes:&tkp length:sizeof(tkp) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            const uint32_t total_blocks = n_sel + n_loc + 1u;
            const uint32_t n_splits = std::min<uint32_t>(
                kAttnMaxSplits,
                std::max<uint32_t>(2u, std::min<uint32_t>(total_blocks, (total_blocks * bs + 255u) / 256u)));
            MgAttnSparseSplitKParams ssp{
                T, start_pos, Hq, Hkv, HD, lw.kv_cap, slot_id, lw.slot_stride,
                n_splits, bs, n_sel, n_loc
            };
            [enc setComputePipelineState:p_attn_sparse_sk];
            [enc setBuffer:d_q offset:0 atIndex:0];
            [enc setBuffer:lw.k_cache offset:0 atIndex:1];
            [enc setBuffer:lw.v_cache offset:0 atIndex:2];
            [enc setBuffer:d_bsa_sel offset:0 atIndex:3];
            [enc setBuffer:d_attn_sk_m offset:0 atIndex:4];
            [enc setBuffer:d_attn_sk_l offset:0 atIndex:5];
            [enc setBuffer:d_attn_sk_o offset:0 atIndex:6];
            [enc setBytes:&ssp length:sizeof(ssp) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(Hq, T, n_splits)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            MgAttnSplitKParams redp{T, start_pos, Hq, Hkv, HD, lw.kv_cap, 0u, slot_id, lw.slot_stride, n_splits};
            [enc setComputePipelineState:p_attn_d_sk_red];
            [enc setBuffer:d_gate offset:0 atIndex:0];
            [enc setBuffer:d_attn_sk_m offset:0 atIndex:1];
            [enc setBuffer:d_attn_sk_l offset:0 atIndex:2];
            [enc setBuffer:d_attn_sk_o offset:0 atIndex:3];
            [enc setBuffer:d_attn_out offset:0 atIndex:4];
            [enc setBytes:&redp length:sizeof(redp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(Hq, T, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            return;
        }
        if (!kvqsa_loaded || !lw.has_kvqsa) {
            encode_single_slot_attn(enc, cfg, lw, T, start_pos, slot_id, Hq, Hkv, HD);
            return;
        }
        const uint32_t D = (uint32_t)cfg.hidden_size;
        const uint32_t idx_heads = (uint32_t)kvqsa_cfg_active.idx_heads;
        const uint32_t idx_dim = (uint32_t)kvqsa_cfg_active.idx_dim;
        const uint32_t r = (uint32_t)kvqsa_cfg_active.effective_ratio();

        encode_bf16_linear(enc, d_norm, lw.kvqsa_k_proj, d_kvqsa_k, T, idx_dim, D);
        const size_t snap_slot_off =
            (size_t)slot_id * (size_t)kKvqsaMaxSparseT * (size_t)r * (size_t)idx_dim * 2u;
        const bool capture_snaps = (save_snaps && T <= kKvqsaMaxSparseT);
        if (slot_id < (uint32_t)kvqsa_snap_valid.size()) {
            kvqsa_snap_valid[slot_id] = capture_snaps;
        }
        MgKvqsaCompressParams cp{
            T, start_pos, idx_dim, r, slot_id, kvqsa_max_blocks, cfg.rms_norm_eps,
            capture_snaps ? 1u : 0u
        };
        [enc setComputePipelineState:p_kvqsa_k_compress];
        [enc setBuffer:d_kvqsa_k offset:0 atIndex:0];
        [enc setBuffer:lw.kvqsa_k_norm offset:0 atIndex:1];
        [enc setBuffer:lw.kvqsa_k_tail offset:0 atIndex:2];
        [enc setBuffer:lw.kvqsa_blk_cache offset:0 atIndex:3];
        [enc setBuffer:lw.kvqsa_tail_snaps offset:snap_slot_off atIndex:4];
        [enc setBytes:&cp length:sizeof(cp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(idx_dim, 1, 1)];

        const bool use_sparse =
            (T <= kKvqsaMaxSparseT) &&
            (HD == 128u) &&
            kvqsa_cfg_active.should_use_sparse((int)start_pos);
        if (!use_sparse) {
            encode_single_slot_attn(enc, cfg, lw, T, start_pos, slot_id, Hq, Hkv, HD);
            return;
        }

        const uint32_t n_sel = (uint32_t)kvqsa_cfg_active.n_sel_blocks();
        const uint32_t n_pin = (uint32_t)kvqsa_cfg_active.n_pin_blocks();
        const uint32_t max_pos = start_pos + T - 1u;
        const uint32_t max_pin0 = (uint32_t)kvqsa_cfg_active.pin0_for_pos((int)max_pos);

        encode_bf16_linear(enc, d_norm, lw.kvqsa_q_proj, d_kvqsa_q, T, idx_heads * idx_dim, D);
        MgKvqsaNormParams np{T, idx_heads, idx_dim, cfg.rms_norm_eps};
        [enc setComputePipelineState:p_kvqsa_q_norm];
        [enc setBuffer:d_kvqsa_q offset:0 atIndex:0];
        [enc setBuffer:lw.kvqsa_q_norm offset:0 atIndex:1];
        [enc setBytes:&np length:sizeof(np) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(T, idx_heads, 1)
            threadsPerThreadgroup:MTLSizeMake(idx_dim, 1, 1)];

        MgKvqsaScoreParams sp{T, start_pos, max_pin0, idx_heads, idx_dim, r, n_pin, slot_id, kvqsa_max_blocks};
        [enc setComputePipelineState:p_kvqsa_score];
        [enc setBuffer:d_kvqsa_q offset:0 atIndex:0];
        [enc setBuffer:lw.kvqsa_blk_cache offset:0 atIndex:1];
        [enc setBuffer:d_kvqsa_scores offset:0 atIndex:2];
        [enc setBytes:&sp length:sizeof(sp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((max_pin0 + 127u) / 128u, T, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        MgKvqsaTopkParams tp{T, start_pos, max_pin0, r, n_sel, n_pin};
        [enc setComputePipelineState:p_kvqsa_topk];
        [enc setBuffer:d_kvqsa_scores offset:0 atIndex:0];
        [enc setBuffer:d_kvqsa_sel offset:0 atIndex:1];
        [enc setBytes:&tp length:sizeof(tp) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        const uint32_t total_blocks = n_sel + n_pin + 1u;
        const uint32_t n_splits = std::min<uint32_t>(kAttnMaxSplits, std::max<uint32_t>(2u, (total_blocks + 127u) / 128u));
        MgAttnSparseSplitKParams ssp{
            T, start_pos, Hq, Hkv, HD, lw.kv_cap, slot_id, lw.slot_stride,
            n_splits, r, n_sel, n_pin
        };
        [enc setComputePipelineState:p_attn_sparse_sk];
        [enc setBuffer:d_q offset:0 atIndex:0];
        [enc setBuffer:lw.k_cache offset:0 atIndex:1];
        [enc setBuffer:lw.v_cache offset:0 atIndex:2];
        [enc setBuffer:d_kvqsa_sel offset:0 atIndex:3];
        [enc setBuffer:d_attn_sk_m offset:0 atIndex:4];
        [enc setBuffer:d_attn_sk_l offset:0 atIndex:5];
        [enc setBuffer:d_attn_sk_o offset:0 atIndex:6];
        [enc setBytes:&ssp length:sizeof(ssp) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(Hq, T, n_splits)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        MgAttnSplitKParams redp{T, start_pos, Hq, Hkv, HD, lw.kv_cap, 0u, slot_id, lw.slot_stride, n_splits};
        [enc setComputePipelineState:p_attn_d_sk_red];
        [enc setBuffer:d_gate offset:0 atIndex:0];
        [enc setBuffer:d_attn_sk_m offset:0 atIndex:1];
        [enc setBuffer:d_attn_sk_l offset:0 atIndex:2];
        [enc setBuffer:d_attn_sk_o offset:0 atIndex:3];
        [enc setBuffer:d_attn_out offset:0 atIndex:4];
        [enc setBytes:&redp length:sizeof(redp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(Hq, T, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }

    void ensure_pp_taps_buffer(size_t need_bytes) {
        if (need_bytes == 0u || (b_pp_taps != nil && b_pp_taps_bytes >= need_bytes)) return;
        b_pp_taps = alloc_shared(need_bytes);
        b_pp_taps_bytes = need_bytes;
    }

    void scatter_remote_taps(const PpTapBundle& remote, uint32_t row_offset, uint32_t D) {
        if (!df2_loaded || b_aux_taps == nil || remote.empty() || remote.hidden_dim != D) return;
        if ((int)row_offset + (int)remote.num_rows > df2_aux_stride) return;
        auto* dst_base = reinterpret_cast<uint16_t*>(b_aux_taps.contents);
        const size_t rows_elems = (size_t)remote.num_rows * (size_t)D;
        for (size_t ri = 0; ri < remote.layer_ids.size(); ++ri) {
            const uint16_t lid = remote.layer_ids[ri];
            for (size_t ti = 0; ti < df2_target_layer_ids.size(); ++ti) {
                if (df2_target_layer_ids[ti] - 1 == (int)lid) {
                    uint16_t* dst = dst_base + (ti * (size_t)df2_aux_stride + (size_t)row_offset) * (size_t)D;
                    const uint16_t* src = remote.data.data() + ri * rows_elems;
                    std::memcpy(dst, src, rows_elems * sizeof(uint16_t));
                }
            }
        }
    }

    void collect_local_pp_taps(const std::vector<uint16_t>& local_taps, uint32_t num_rows, uint32_t D, PpTapBundle& out) {
        out.clear();
        if (local_taps.empty() || b_pp_taps == nil || num_rows == 0u || D == 0u) return;
        const auto* src_base = reinterpret_cast<const uint16_t*>(b_pp_taps.contents);
        const size_t rows_elems = (size_t)num_rows * (size_t)D;
        for (size_t i = 0; i < local_taps.size(); ++i) {
            out.append_layer(local_taps[i], num_rows, D, false, src_base + i * rows_elems);
        }
    }

    void run_forward_single_slot(const MuseGlimmerConfig& cfg, uint32_t T, uint32_t start_pos,
                                 uint32_t slot_id, bool all_logits, bool do_argmax, bool do_prof,
                                 uint32_t aux_row_offset = 0u,
                                 int layer_begin = 0, int layer_end = -1,
                                 bool run_embed = true, bool run_lm_head = true,
                                 const std::vector<uint16_t>* pp_tap_layers = nullptr) {
        const int eff_end = (layer_end < 0) ? (cfg.num_hidden_layers - 1) : layer_end;
        const uint32_t D = (uint32_t)cfg.hidden_size;
        const uint32_t I = (uint32_t)cfg.intermediate_size;
        const uint32_t Hq = (uint32_t)cfg.num_attention_heads;
        const uint32_t Hkv = (uint32_t)cfg.num_key_value_heads;
        const uint32_t HD = (uint32_t)cfg.head_dim;
        const uint32_t Qdim = Hq * HD;
        const uint32_t KVdim = Hkv * HD;
        const uint32_t V = (uint32_t)cfg.vocab_size;

        if (!do_prof) {
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

                if (run_embed) {
                    MgEmbedParams ep{T, D, V, embed_tokens.gscale, cfg.rms_norm_eps};
                    [enc setComputePipelineState:p_embed];
                    [enc setBuffer:d_tokens offset:0 atIndex:0];
                    [enc setBuffer:embed_tokens.fp4 offset:0 atIndex:1];
                    [enc setBuffer:embed_tokens.sc offset:0 atIndex:2];
                    [enc setBuffer:d_hidden offset:0 atIndex:3];
                    [enc setBytes:&ep length:sizeof(ep) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    encode_splice_vision(enc, slot_id, start_pos, T, D);
                }

                MgRmsNormParams rp0{T, D, cfg.rms_norm_eps, 1u, 1u};
                [enc setComputePipelineState:p_rms];
                [enc setBuffer:d_hidden offset:0 atIndex:0];
                [enc setBuffer:layers[(size_t)layer_begin].input_layernorm offset:0 atIndex:1];
                [enc setBuffer:d_norm offset:0 atIndex:2];
                [enc setBytes:&rp0 length:sizeof(rp0) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                for (int l = layer_begin; l <= eff_end; ++l) {
                    const auto& lw = layers[(size_t)l];
                    encode_qkvg(enc, T, lw, Qdim, KVdim, D);

                    if (lw.uses_pinforge) {
                        encode_pinforge_single_slot(enc, cfg, lw, T, start_pos, slot_id, Hq, Hkv, HD);
                    } else if (lw.gqa_kv_dtype != GqaKvDtype::BF16) {
                        encode_gqa_quant_single_slot(enc, cfg, lw, T, start_pos, slot_id, Hq, Hkv, HD);
                    } else {
                        MgQkRopeParams qkp{
                            T, start_pos, Hq, Hkv, HD, lw.kv_cap, slot_id, lw.slot_stride,
                            lw.rope_theta, cfg.rms_norm_eps, cfg.qk_scale_factor
                        };
                        [enc setComputePipelineState:p_qk];
                        [enc setBuffer:d_q offset:0 atIndex:0];
                        [enc setBuffer:d_k offset:0 atIndex:1];
                        [enc setBuffer:d_v offset:0 atIndex:2];
                        [enc setBuffer:lw.k_cache offset:0 atIndex:3];
                        [enc setBuffer:lw.v_cache offset:0 atIndex:4];
                        [enc setBytes:&qkp length:sizeof(qkp) atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake(Hq + Hkv, T, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                        encode_single_slot_kvqsa_and_attn(
                            enc, cfg, lw, T, start_pos, slot_id, Hq, Hkv, HD, T > 1u && T <= kKvqsaMaxSparseT);
                    }

                    encode_linear(enc, T, d_attn_out, lw.o_proj, d_sub_out);

                    MgPostNormResParams pnp1{T, D, cfg.post_norm_eps, cfg.rms_norm_eps, 1u};
                    [enc setComputePipelineState:p_post_pre];
                    [enc setBuffer:d_sub_out offset:0 atIndex:0];
                    [enc setBuffer:lw.post_attention_layernorm offset:0 atIndex:1];
                    [enc setBuffer:d_hidden offset:0 atIndex:2];
                    [enc setBuffer:lw.pre_feedforward_layernorm offset:0 atIndex:3];
                    [enc setBuffer:d_norm offset:0 atIndex:4];
                    [enc setBytes:&pnp1 length:sizeof(pnp1) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];

                    encode_gate_up(enc, T, lw, I, D);
                    encode_linear(enc, T, d_mlp_act, lw.mlp_down_proj, d_sub_out);

                    if (l < eff_end) {
                        MgPostNormResParams pnp2{T, D, cfg.post_norm_eps, cfg.rms_norm_eps, 1u};
                        [enc setComputePipelineState:p_post_pre];
                        [enc setBuffer:d_sub_out offset:0 atIndex:0];
                        [enc setBuffer:lw.post_feedforward_layernorm offset:0 atIndex:1];
                        [enc setBuffer:d_hidden offset:0 atIndex:2];
                        [enc setBuffer:layers[(size_t)(l + 1)].input_layernorm offset:0 atIndex:3];
                        [enc setBuffer:d_norm offset:0 atIndex:4];
                        [enc setBytes:&pnp2 length:sizeof(pnp2) atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
                    } else if (!run_lm_head) {
                        MgPostNormResParams pnp2{T, D, cfg.post_norm_eps, cfg.rms_norm_eps, 0u};
                        [enc setComputePipelineState:p_post_res];
                        [enc setBuffer:d_sub_out offset:0 atIndex:0];
                        [enc setBuffer:lw.post_feedforward_layernorm offset:0 atIndex:1];
                        [enc setBuffer:d_hidden offset:0 atIndex:2];
                        [enc setBytes:&pnp2 length:sizeof(pnp2) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    } else if (all_logits) {
                        MgPostNormResParams pnp2{T, D, cfg.post_norm_eps, cfg.rms_norm_eps, 0u};
                        [enc setComputePipelineState:p_post_pre];
                        [enc setBuffer:d_sub_out offset:0 atIndex:0];
                        [enc setBuffer:lw.post_feedforward_layernorm offset:0 atIndex:1];
                        [enc setBuffer:d_hidden offset:0 atIndex:2];
                        [enc setBuffer:final_norm offset:0 atIndex:3];
                        [enc setBuffer:d_norm offset:0 atIndex:4];
                        [enc setBytes:&pnp2 length:sizeof(pnp2) atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
                    } else {
                        MgPostNormResParams pnp2{T, D, cfg.post_norm_eps, cfg.rms_norm_eps, 0u};
                        [enc setComputePipelineState:p_post_res];
                        [enc setBuffer:d_sub_out offset:0 atIndex:0];
                        [enc setBuffer:lw.post_feedforward_layernorm offset:0 atIndex:1];
                        [enc setBuffer:d_hidden offset:0 atIndex:2];
                        [enc setBytes:&pnp2 length:sizeof(pnp2) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                        MgRmsNormParams rpf{1u, D, cfg.rms_norm_eps, 0u, 1u};
                        [enc setComputePipelineState:p_rms];
                        [enc setBuffer:d_hidden offset:(size_t)(T - 1u) * (size_t)D * 2u atIndex:0];
                        [enc setBuffer:final_norm offset:0 atIndex:1];
                        [enc setBuffer:d_norm offset:0 atIndex:2];
                        [enc setBytes:&rpf length:sizeof(rpf) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }

                    if (df2_loaded && b_aux_taps != nil) {
                        for (size_t ti = 0; ti < df2_target_layer_ids.size(); ++ti) {
                            if (df2_target_layer_ids[ti] - 1 == l) {
                                MgSwigluParams cp{T * D};
                                uint32_t n4 = (T * D + 3u) / 4u;
                                size_t tap_off = (ti * (size_t)df2_aux_stride + (size_t)aux_row_offset) * (size_t)D * 2u;
                                [enc setComputePipelineState:p_copy_bf16];
                                [enc setBuffer:d_hidden offset:0 atIndex:0];
                                [enc setBuffer:b_aux_taps offset:tap_off atIndex:1];
                                [enc setBytes:&cp length:sizeof(cp) atIndex:2];
                                [enc dispatchThreadgroups:MTLSizeMake((n4 + 255u) / 256u, 1, 1)
                                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                            }
                        }
                    }
                    if (pp_tap_layers != nullptr && !pp_tap_layers->empty() && b_pp_taps != nil) {
                        for (size_t ti = 0; ti < pp_tap_layers->size(); ++ti) {
                            if ((int)(*pp_tap_layers)[ti] == l) {
                                MgSwigluParams cp{T * D};
                                uint32_t n4 = (T * D + 3u) / 4u;
                                size_t tap_off = ti * (size_t)T * (size_t)D * 2u;
                                [enc setComputePipelineState:p_copy_bf16];
                                [enc setBuffer:d_hidden offset:0 atIndex:0];
                                [enc setBuffer:b_pp_taps offset:tap_off atIndex:1];
                                [enc setBytes:&cp length:sizeof(cp) atIndex:2];
                                [enc dispatchThreadgroups:MTLSizeMake((n4 + 255u) / 256u, 1, 1)
                                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                            }
                        }
                    }
                }

                if (run_lm_head) {
                    const uint32_t n_logits = all_logits ? T : 1u;
                    encode_lm_head(enc, n_logits, cfg);
                    if (do_argmax) {
                        encode_argmax(enc, n_logits, V);
                    }
                }

                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted) {
                    throw std::runtime_error(std::string("Metal command buffer failed: ") +
                                             (cb.error ? cb.error.localizedDescription.UTF8String : "unknown"));
                }
            }
            return;
        }

        auto run_timed = [&](double& acc, auto&& fn) {
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                fn(enc);
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if (cb.GPUEndTime > cb.GPUStartTime) {
                    acc += (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
                }
            }
        };

        run_timed(prof.embed_ms, [&](id<MTLComputeCommandEncoder> enc) {
            MgEmbedParams ep{T, D, V, embed_tokens.gscale, cfg.rms_norm_eps};
            [enc setComputePipelineState:p_embed];
            [enc setBuffer:d_tokens offset:0 atIndex:0];
            [enc setBuffer:embed_tokens.fp4 offset:0 atIndex:1];
            [enc setBuffer:embed_tokens.sc offset:0 atIndex:2];
            [enc setBuffer:d_hidden offset:0 atIndex:3];
            [enc setBytes:&ep length:sizeof(ep) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            encode_splice_vision(enc, slot_id, start_pos, T, D);
        });
        run_timed(prof.norm_ms, [&](id<MTLComputeCommandEncoder> enc) {
            MgRmsNormParams rp0{T, D, cfg.rms_norm_eps, 1u, 1u};
            [enc setComputePipelineState:p_rms];
            [enc setBuffer:d_hidden offset:0 atIndex:0];
            [enc setBuffer:layers[0].input_layernorm offset:0 atIndex:1];
            [enc setBuffer:d_norm offset:0 atIndex:2];
            [enc setBytes:&rp0 length:sizeof(rp0) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        });

        for (int l = 0; l < cfg.num_hidden_layers; ++l) {
            const auto& lw = layers[(size_t)l];
            run_timed(prof.qkvg_ms, [&](id<MTLComputeCommandEncoder> enc) {
                encode_qkvg(enc, T, lw, Qdim, KVdim, D);
            });
            run_timed(prof.attn_ms, [&](id<MTLComputeCommandEncoder> enc) {
                if (lw.uses_pinforge) {
                    encode_pinforge_single_slot(enc, cfg, lw, T, start_pos, slot_id, Hq, Hkv, HD);
                } else if (lw.gqa_kv_dtype != GqaKvDtype::BF16) {
                    encode_gqa_quant_single_slot(enc, cfg, lw, T, start_pos, slot_id, Hq, Hkv, HD);
                } else {
                    MgQkRopeParams qkp{
                        T, start_pos, Hq, Hkv, HD, lw.kv_cap, slot_id, lw.slot_stride,
                        lw.rope_theta, cfg.rms_norm_eps, cfg.qk_scale_factor
                    };
                    [enc setComputePipelineState:p_qk];
                    [enc setBuffer:d_q offset:0 atIndex:0];
                    [enc setBuffer:d_k offset:0 atIndex:1];
                    [enc setBuffer:d_v offset:0 atIndex:2];
                    [enc setBuffer:lw.k_cache offset:0 atIndex:3];
                    [enc setBuffer:lw.v_cache offset:0 atIndex:4];
                    [enc setBytes:&qkp length:sizeof(qkp) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(Hq + Hkv, T, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                    encode_single_slot_kvqsa_and_attn(
                        enc, cfg, lw, T, start_pos, slot_id, Hq, Hkv, HD, T > 1u && T <= kKvqsaMaxSparseT);
                }
            });
            run_timed(prof.oproj_ms, [&](id<MTLComputeCommandEncoder> enc) {
                encode_linear(enc, T, d_attn_out, lw.o_proj, d_sub_out);
            });
            run_timed(prof.norm_ms, [&](id<MTLComputeCommandEncoder> enc) {
                MgPostNormResParams pnp1{T, D, cfg.post_norm_eps, cfg.rms_norm_eps, 1u};
                [enc setComputePipelineState:p_post_pre];
                [enc setBuffer:d_sub_out offset:0 atIndex:0];
                [enc setBuffer:lw.post_attention_layernorm offset:0 atIndex:1];
                [enc setBuffer:d_hidden offset:0 atIndex:2];
                [enc setBuffer:lw.pre_feedforward_layernorm offset:0 atIndex:3];
                [enc setBuffer:d_norm offset:0 atIndex:4];
                [enc setBytes:&pnp1 length:sizeof(pnp1) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
            });
            run_timed(prof.mlp_gu_ms, [&](id<MTLComputeCommandEncoder> enc) {
                encode_gate_up(enc, T, lw, I, D);
            });
            run_timed(prof.mlp_dn_ms, [&](id<MTLComputeCommandEncoder> enc) {
                encode_linear(enc, T, d_mlp_act, lw.mlp_down_proj, d_sub_out);
            });
            run_timed(prof.norm_ms, [&](id<MTLComputeCommandEncoder> enc) {
                if (l + 1 < cfg.num_hidden_layers) {
                    MgPostNormResParams pnp2{T, D, cfg.post_norm_eps, cfg.rms_norm_eps, 1u};
                    [enc setComputePipelineState:p_post_pre];
                    [enc setBuffer:d_sub_out offset:0 atIndex:0];
                    [enc setBuffer:lw.post_feedforward_layernorm offset:0 atIndex:1];
                    [enc setBuffer:d_hidden offset:0 atIndex:2];
                    [enc setBuffer:layers[(size_t)(l + 1)].input_layernorm offset:0 atIndex:3];
                    [enc setBuffer:d_norm offset:0 atIndex:4];
                    [enc setBytes:&pnp2 length:sizeof(pnp2) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
                } else if (all_logits) {
                    MgPostNormResParams pnp2{T, D, cfg.post_norm_eps, cfg.rms_norm_eps, 0u};
                    [enc setComputePipelineState:p_post_pre];
                    [enc setBuffer:d_sub_out offset:0 atIndex:0];
                    [enc setBuffer:lw.post_feedforward_layernorm offset:0 atIndex:1];
                    [enc setBuffer:d_hidden offset:0 atIndex:2];
                    [enc setBuffer:final_norm offset:0 atIndex:3];
                    [enc setBuffer:d_norm offset:0 atIndex:4];
                    [enc setBytes:&pnp2 length:sizeof(pnp2) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
                } else {
                    MgPostNormResParams pnp2{T, D, cfg.post_norm_eps, cfg.rms_norm_eps, 0u};
                    [enc setComputePipelineState:p_post_res];
                    [enc setBuffer:d_sub_out offset:0 atIndex:0];
                    [enc setBuffer:lw.post_feedforward_layernorm offset:0 atIndex:1];
                    [enc setBuffer:d_hidden offset:0 atIndex:2];
                    [enc setBytes:&pnp2 length:sizeof(pnp2) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    MgRmsNormParams rpf{1u, D, cfg.rms_norm_eps, 0u, 1u};
                    [enc setComputePipelineState:p_rms];
                    [enc setBuffer:d_hidden offset:(size_t)(T - 1u) * (size_t)D * 2u atIndex:0];
                    [enc setBuffer:final_norm offset:0 atIndex:1];
                    [enc setBuffer:d_norm offset:0 atIndex:2];
                    [enc setBytes:&rpf length:sizeof(rpf) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                if (df2_loaded && b_aux_taps != nil) {
                    for (size_t ti = 0; ti < df2_target_layer_ids.size(); ++ti) {
                        if (df2_target_layer_ids[ti] - 1 == l) {
                            MgSwigluParams cp{T * D};
                            uint32_t n4 = (T * D + 3u) / 4u;
                            size_t tap_off = (ti * (size_t)df2_aux_stride + (size_t)aux_row_offset) * (size_t)D * 2u;
                            [enc setComputePipelineState:p_copy_bf16];
                            [enc setBuffer:d_hidden offset:0 atIndex:0];
                            [enc setBuffer:b_aux_taps offset:tap_off atIndex:1];
                            [enc setBytes:&cp length:sizeof(cp) atIndex:2];
                            [enc dispatchThreadgroups:MTLSizeMake((n4 + 255u) / 256u, 1, 1)
                                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        }
                    }
                }
            });
        }

        const uint32_t n_logits = all_logits ? T : 1u;
        run_timed(prof.lm_head_ms, [&](id<MTLComputeCommandEncoder> enc) {
            encode_lm_head(enc, n_logits, cfg);
            if (do_argmax) encode_argmax(enc, n_logits, V);
        });
        ++prof.steps;
    }

    void run_forward_batch_decode(const MuseGlimmerConfig& cfg, uint32_t B, bool do_argmax,
                                  int layer_begin = 0, int layer_end = -1,
                                  bool run_embed = true, bool run_lm_head = true,
                                  uint32_t aux_row_offset = 0u,
                                  const std::vector<uint16_t>* pp_tap_layers = nullptr,
                                  bool do_prof = false) {
        const uint32_t D = (uint32_t)cfg.hidden_size;
        const uint32_t I = (uint32_t)cfg.intermediate_size;
        const uint32_t Hq = (uint32_t)cfg.num_attention_heads;
        const uint32_t Hkv = (uint32_t)cfg.num_key_value_heads;
        const uint32_t HD = (uint32_t)cfg.head_dim;
        const uint32_t Qdim = Hq * HD;
        const uint32_t KVdim = Hkv * HD;
        const uint32_t V = (uint32_t)cfg.vocab_size;
        const int eff_begin = std::max(0, layer_begin);
        const int eff_end = (layer_end < 0) ? (cfg.num_hidden_layers - 1)
                                            : std::min(layer_end, cfg.num_hidden_layers - 1);

        uint32_t max_pos_hint = 0u;
        if ((kv_int2 || kv_dtype != GqaKvDtype::BF16) && d_positions != nil) {
            const auto* pos_ptr = static_cast<const int32_t*>(d_positions.contents);
            for (uint32_t b = 0u; b < B; ++b) {
                if (pos_ptr[b] > 0 && (uint32_t)pos_ptr[b] > max_pos_hint) {
                    max_pos_hint = (uint32_t)pos_ptr[b];
                }
            }
        }

        if (do_prof) {
            auto run_timed = [&](double& acc, auto&& fn) {
                @autoreleasepool {
                    id<MTLCommandBuffer> cb = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    fn(enc);
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    if (cb.GPUEndTime > cb.GPUStartTime) {
                        acc += (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
                    }
                }
            };
            if (run_embed) {
                run_timed(prof.embed_ms, [&](id<MTLComputeCommandEncoder> enc) {
                    MgEmbedParams ep{B, D, V, embed_tokens.gscale, cfg.rms_norm_eps};
                    [enc setComputePipelineState:p_embed];
                    [enc setBuffer:d_tokens offset:0 atIndex:0];
                    [enc setBuffer:embed_tokens.fp4 offset:0 atIndex:1];
                    [enc setBuffer:embed_tokens.sc offset:0 atIndex:2];
                    [enc setBuffer:d_hidden offset:0 atIndex:3];
                    [enc setBytes:&ep length:sizeof(ep) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                });
            }
            if (eff_begin <= eff_end) {
                run_timed(prof.norm_ms, [&](id<MTLComputeCommandEncoder> enc) {
                    MgRmsNormParams rp0{B, D, cfg.rms_norm_eps, 1u, 1u};
                    [enc setComputePipelineState:p_rms];
                    [enc setBuffer:d_hidden offset:0 atIndex:0];
                    [enc setBuffer:layers[(size_t)eff_begin].input_layernorm offset:0 atIndex:1];
                    [enc setBuffer:d_norm offset:0 atIndex:2];
                    [enc setBytes:&rp0 length:sizeof(rp0) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                });
            }
            for (int l = eff_begin; l <= eff_end; ++l) {
                const auto& lw = layers[(size_t)l];
                run_timed(prof.qkvg_ms, [&](id<MTLComputeCommandEncoder> enc) {
                    encode_qkvg(enc, B, lw, Qdim, KVdim, D);
                });
                run_timed(prof.attn_ms, [&](id<MTLComputeCommandEncoder> enc) {
                    if (lw.uses_pinforge) {
                        encode_pinforge_batch_decode(enc, cfg, lw, B, max_pos_hint, Hq, Hkv, HD);
                    } else if (lw.gqa_kv_dtype != GqaKvDtype::BF16) {
                        encode_gqa_quant_batch_decode(enc, cfg, lw, B, max_pos_hint, Hq, Hkv, HD);
                    } else {
                        MgQkRopeParams qkp{
                            B, 0u, Hq, Hkv, HD, lw.kv_cap, 0u, lw.slot_stride,
                            lw.rope_theta, cfg.rms_norm_eps, cfg.qk_scale_factor
                        };
                        [enc setComputePipelineState:p_qk_b];
                        [enc setBuffer:d_q offset:0 atIndex:0];
                        [enc setBuffer:d_k offset:0 atIndex:1];
                        [enc setBuffer:d_v offset:0 atIndex:2];
                        [enc setBuffer:lw.k_cache offset:0 atIndex:3];
                        [enc setBuffer:lw.v_cache offset:0 atIndex:4];
                        [enc setBuffer:d_slots offset:0 atIndex:5];
                        [enc setBuffer:d_positions offset:0 atIndex:6];
                        [enc setBytes:&qkp length:sizeof(qkp) atIndex:7];
                        [enc dispatchThreadgroups:MTLSizeMake(Hq + Hkv, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                        MgAttnParams attnp{
                            B, 0u, Hq, Hkv, HD, lw.kv_cap,
                            lw.is_sliding ? (uint32_t)cfg.sliding_window : 0u,
                            0u, lw.slot_stride
                        };
                        [enc setComputePipelineState:p_attn_b];
                        [enc setBuffer:d_q offset:0 atIndex:0];
                        [enc setBuffer:d_gate offset:0 atIndex:1];
                        [enc setBuffer:lw.k_cache offset:0 atIndex:2];
                        [enc setBuffer:lw.v_cache offset:0 atIndex:3];
                        [enc setBuffer:d_attn_out offset:0 atIndex:4];
                        [enc setBuffer:d_slots offset:0 atIndex:5];
                        [enc setBuffer:d_positions offset:0 atIndex:6];
                        [enc setBytes:&attnp length:sizeof(attnp) atIndex:7];
                        [enc dispatchThreadgroups:MTLSizeMake(Hq, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                });
                run_timed(prof.oproj_ms, [&](id<MTLComputeCommandEncoder> enc) {
                    encode_linear(enc, B, d_attn_out, lw.o_proj, d_sub_out);
                });
                run_timed(prof.norm_ms, [&](id<MTLComputeCommandEncoder> enc) {
                    MgPostNormResParams pnp1{B, D, cfg.post_norm_eps, cfg.rms_norm_eps, 1u};
                    [enc setComputePipelineState:p_post_pre];
                    [enc setBuffer:d_sub_out offset:0 atIndex:0];
                    [enc setBuffer:lw.post_attention_layernorm offset:0 atIndex:1];
                    [enc setBuffer:d_hidden offset:0 atIndex:2];
                    [enc setBuffer:lw.pre_feedforward_layernorm offset:0 atIndex:3];
                    [enc setBuffer:d_norm offset:0 atIndex:4];
                    [enc setBytes:&pnp1 length:sizeof(pnp1) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
                });
                run_timed(prof.mlp_gu_ms, [&](id<MTLComputeCommandEncoder> enc) {
                    encode_gate_up(enc, B, lw, I, D);
                });
                run_timed(prof.mlp_dn_ms, [&](id<MTLComputeCommandEncoder> enc) {
                    encode_linear(enc, B, d_mlp_act, lw.mlp_down_proj, d_sub_out);
                });
                run_timed(prof.norm_ms, [&](id<MTLComputeCommandEncoder> enc) {
                    if (l < eff_end) {
                        MgPostNormResParams pnp2{B, D, cfg.post_norm_eps, cfg.rms_norm_eps, 1u};
                        [enc setComputePipelineState:p_post_pre];
                        [enc setBuffer:d_sub_out offset:0 atIndex:0];
                        [enc setBuffer:lw.post_feedforward_layernorm offset:0 atIndex:1];
                        [enc setBuffer:d_hidden offset:0 atIndex:2];
                        [enc setBuffer:layers[(size_t)(l + 1)].input_layernorm offset:0 atIndex:3];
                        [enc setBuffer:d_norm offset:0 atIndex:4];
                        [enc setBytes:&pnp2 length:sizeof(pnp2) atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
                    } else if (run_lm_head) {
                        MgPostNormResParams pnp2{B, D, cfg.post_norm_eps, cfg.rms_norm_eps, 0u};
                        [enc setComputePipelineState:p_post_pre];
                        [enc setBuffer:d_sub_out offset:0 atIndex:0];
                        [enc setBuffer:lw.post_feedforward_layernorm offset:0 atIndex:1];
                        [enc setBuffer:d_hidden offset:0 atIndex:2];
                        [enc setBuffer:final_norm offset:0 atIndex:3];
                        [enc setBuffer:d_norm offset:0 atIndex:4];
                        [enc setBytes:&pnp2 length:sizeof(pnp2) atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
                    }
                    if (df2_loaded && b_aux_taps != nil) {
                        for (size_t ti = 0; ti < df2_target_layer_ids.size(); ++ti) {
                            if (df2_target_layer_ids[ti] - 1 == l) {
                                MgSwigluParams cp{B * D};
                                uint32_t n4 = (B * D + 3u) / 4u;
                                size_t tap_off = (ti * (size_t)df2_aux_stride + (size_t)aux_row_offset) * (size_t)D * 2u;
                                [enc setComputePipelineState:p_copy_bf16];
                                [enc setBuffer:d_hidden offset:0 atIndex:0];
                                [enc setBuffer:b_aux_taps offset:tap_off atIndex:1];
                                [enc setBytes:&cp length:sizeof(cp) atIndex:2];
                                [enc dispatchThreadgroups:MTLSizeMake((n4 + 255u) / 256u, 1, 1)
                                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                            }
                        }
                    }
                });
            }
            if (run_lm_head) {
                run_timed(prof.lm_head_ms, [&](id<MTLComputeCommandEncoder> enc) {
                    encode_lm_head(enc, B, cfg);
                    if (do_argmax) encode_argmax(enc, B, V);
                });
            }
            ++prof.steps;
            return;
        }

        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            if (run_embed) {
                MgEmbedParams ep{B, D, V, embed_tokens.gscale, cfg.rms_norm_eps};
                [enc setComputePipelineState:p_embed];
                [enc setBuffer:d_tokens offset:0 atIndex:0];
                [enc setBuffer:embed_tokens.fp4 offset:0 atIndex:1];
                [enc setBuffer:embed_tokens.sc offset:0 atIndex:2];
                [enc setBuffer:d_hidden offset:0 atIndex:3];
                [enc setBytes:&ep length:sizeof(ep) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            if (eff_begin <= eff_end) {
                MgRmsNormParams rp0{B, D, cfg.rms_norm_eps, 1u, 1u};
                [enc setComputePipelineState:p_rms];
                [enc setBuffer:d_hidden offset:0 atIndex:0];
                [enc setBuffer:layers[(size_t)eff_begin].input_layernorm offset:0 atIndex:1];
                [enc setBuffer:d_norm offset:0 atIndex:2];
                [enc setBytes:&rp0 length:sizeof(rp0) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            for (int l = eff_begin; l <= eff_end; ++l) {
                const auto& lw = layers[(size_t)l];
                encode_qkvg(enc, B, lw, Qdim, KVdim, D);

                if (lw.uses_pinforge) {
                    encode_pinforge_batch_decode(enc, cfg, lw, B, max_pos_hint, Hq, Hkv, HD);
                } else if (lw.gqa_kv_dtype != GqaKvDtype::BF16) {
                    encode_gqa_quant_batch_decode(enc, cfg, lw, B, max_pos_hint, Hq, Hkv, HD);
                } else {
                    MgQkRopeParams qkp{
                        B, 0u, Hq, Hkv, HD, lw.kv_cap, 0u, lw.slot_stride,
                        lw.rope_theta, cfg.rms_norm_eps, cfg.qk_scale_factor
                    };
                    [enc setComputePipelineState:p_qk_b];
                    [enc setBuffer:d_q offset:0 atIndex:0];
                    [enc setBuffer:d_k offset:0 atIndex:1];
                    [enc setBuffer:d_v offset:0 atIndex:2];
                    [enc setBuffer:lw.k_cache offset:0 atIndex:3];
                    [enc setBuffer:lw.v_cache offset:0 atIndex:4];
                    [enc setBuffer:d_slots offset:0 atIndex:5];
                    [enc setBuffer:d_positions offset:0 atIndex:6];
                    [enc setBytes:&qkp length:sizeof(qkp) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(Hq + Hkv, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                    const uint32_t sw = lw.is_sliding ? (uint32_t)cfg.sliding_window : 0u;
                    bool used_gqa_batch = false;
                    if (muse_glimmer_use_gqa_splitk_attn((int)B, (int)Hq, (int)Hkv, (int)HD) &&
                        B <= attn_sk_max_rows && p_attn_d_sk_red != nil) {
                        const uint32_t hpw = (Hq / Hkv) / 4u;
                        if (hpw <= 4u && p_attn_gqa_b[hpw] != nil) {
                            const uint32_t n_splits = (uint32_t)muse_glimmer_gqa_splitk_num_splits(
                                (int)B, (int)Hkv, 0, (int)sw, true, true, (int)kAttnMaxSplits);
                            MgAttnSplitKParams skp{B, 0u, Hq, Hkv, HD, lw.kv_cap, sw, 0u, lw.slot_stride, n_splits};
                            [enc setComputePipelineState:p_attn_gqa_b[hpw]];
                            [enc setBuffer:d_q offset:0 atIndex:0];
                            [enc setBuffer:d_gate offset:0 atIndex:1];
                            [enc setBuffer:lw.k_cache offset:0 atIndex:2];
                            [enc setBuffer:lw.v_cache offset:0 atIndex:3];
                            [enc setBuffer:d_attn_out offset:0 atIndex:4];
                            [enc setBuffer:d_attn_sk_m offset:0 atIndex:5];
                            [enc setBuffer:d_attn_sk_l offset:0 atIndex:6];
                            [enc setBuffer:d_attn_sk_o offset:0 atIndex:7];
                            [enc setBuffer:d_slots offset:0 atIndex:8];
                            [enc setBuffer:d_positions offset:0 atIndex:9];
                            [enc setBytes:&skp length:sizeof(skp) atIndex:10];
                            [enc dispatchThreadgroups:MTLSizeMake(Hkv, n_splits, B)
                                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            if (n_splits > 1u) {
                                [enc setComputePipelineState:p_attn_d_sk_red];
                                [enc setBuffer:d_gate offset:0 atIndex:0];
                                [enc setBuffer:d_attn_sk_m offset:0 atIndex:1];
                                [enc setBuffer:d_attn_sk_l offset:0 atIndex:2];
                                [enc setBuffer:d_attn_sk_o offset:0 atIndex:3];
                                [enc setBuffer:d_attn_out offset:0 atIndex:4];
                                [enc setBytes:&skp length:sizeof(skp) atIndex:5];
                                [enc dispatchThreadgroups:MTLSizeMake(Hq, B, 1)
                                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                            }
                            used_gqa_batch = true;
                        }
                    }
                    if (!used_gqa_batch) {
                        MgAttnParams attnp{
                            B, 0u, Hq, Hkv, HD, lw.kv_cap, sw, 0u, lw.slot_stride
                        };
                        [enc setComputePipelineState:p_attn_b];
                        [enc setBuffer:d_q offset:0 atIndex:0];
                        [enc setBuffer:d_gate offset:0 atIndex:1];
                        [enc setBuffer:lw.k_cache offset:0 atIndex:2];
                        [enc setBuffer:lw.v_cache offset:0 atIndex:3];
                        [enc setBuffer:d_attn_out offset:0 atIndex:4];
                        [enc setBuffer:d_slots offset:0 atIndex:5];
                        [enc setBuffer:d_positions offset:0 atIndex:6];
                        [enc setBytes:&attnp length:sizeof(attnp) atIndex:7];
                        [enc dispatchThreadgroups:MTLSizeMake(Hq, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                }

                encode_linear(enc, B, d_attn_out, lw.o_proj, d_sub_out);

                MgPostNormResParams pnp1{B, D, cfg.post_norm_eps, cfg.rms_norm_eps, 1u};
                [enc setComputePipelineState:p_post_pre];
                [enc setBuffer:d_sub_out offset:0 atIndex:0];
                [enc setBuffer:lw.post_attention_layernorm offset:0 atIndex:1];
                [enc setBuffer:d_hidden offset:0 atIndex:2];
                [enc setBuffer:lw.pre_feedforward_layernorm offset:0 atIndex:3];
                [enc setBuffer:d_norm offset:0 atIndex:4];
                [enc setBytes:&pnp1 length:sizeof(pnp1) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];

                encode_gate_up(enc, B, lw, I, D);
                encode_linear(enc, B, d_mlp_act, lw.mlp_down_proj, d_sub_out);

                if (l < eff_end) {
                    MgPostNormResParams pnp2{B, D, cfg.post_norm_eps, cfg.rms_norm_eps, 1u};
                    [enc setComputePipelineState:p_post_pre];
                    [enc setBuffer:d_sub_out offset:0 atIndex:0];
                    [enc setBuffer:lw.post_feedforward_layernorm offset:0 atIndex:1];
                    [enc setBuffer:d_hidden offset:0 atIndex:2];
                    [enc setBuffer:layers[(size_t)(l + 1)].input_layernorm offset:0 atIndex:3];
                    [enc setBuffer:d_norm offset:0 atIndex:4];
                    [enc setBytes:&pnp2 length:sizeof(pnp2) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
                } else if (!run_lm_head) {
                    MgPostNormResParams pnp2{B, D, cfg.post_norm_eps, cfg.rms_norm_eps, 0u};
                    [enc setComputePipelineState:p_post_res];
                    [enc setBuffer:d_sub_out offset:0 atIndex:0];
                    [enc setBuffer:lw.post_feedforward_layernorm offset:0 atIndex:1];
                    [enc setBuffer:d_hidden offset:0 atIndex:2];
                    [enc setBytes:&pnp2 length:sizeof(pnp2) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else {
                    MgPostNormResParams pnp2{B, D, cfg.post_norm_eps, cfg.rms_norm_eps, 0u};
                    [enc setComputePipelineState:p_post_pre];
                    [enc setBuffer:d_sub_out offset:0 atIndex:0];
                    [enc setBuffer:lw.post_feedforward_layernorm offset:0 atIndex:1];
                    [enc setBuffer:d_hidden offset:0 atIndex:2];
                    [enc setBuffer:final_norm offset:0 atIndex:3];
                    [enc setBuffer:d_norm offset:0 atIndex:4];
                    [enc setBytes:&pnp2 length:sizeof(pnp2) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
                }

                if (df2_loaded && b_aux_taps != nil) {
                    for (size_t ti = 0; ti < df2_target_layer_ids.size(); ++ti) {
                        if (df2_target_layer_ids[ti] - 1 == l) {
                            MgSwigluParams cp{B * D};
                            uint32_t n4 = (B * D + 3u) / 4u;
                            size_t tap_off = (ti * (size_t)df2_aux_stride + (size_t)aux_row_offset) * (size_t)D * 2u;
                            [enc setComputePipelineState:p_copy_bf16];
                            [enc setBuffer:d_hidden offset:0 atIndex:0];
                            [enc setBuffer:b_aux_taps offset:tap_off atIndex:1];
                            [enc setBytes:&cp length:sizeof(cp) atIndex:2];
                            [enc dispatchThreadgroups:MTLSizeMake((n4 + 255u) / 256u, 1, 1)
                                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        }
                    }
                }
                if (pp_tap_layers != nullptr && !pp_tap_layers->empty() && b_pp_taps != nil) {
                    for (size_t ti = 0; ti < pp_tap_layers->size(); ++ti) {
                        if ((int)(*pp_tap_layers)[ti] == l) {
                            MgSwigluParams cp{B * D};
                            uint32_t n4 = (B * D + 3u) / 4u;
                            size_t tap_off = ti * (size_t)B * (size_t)D * 2u;
                            [enc setComputePipelineState:p_copy_bf16];
                            [enc setBuffer:d_hidden offset:0 atIndex:0];
                            [enc setBuffer:b_pp_taps offset:tap_off atIndex:1];
                            [enc setBytes:&cp length:sizeof(cp) atIndex:2];
                            [enc dispatchThreadgroups:MTLSizeMake((n4 + 255u) / 256u, 1, 1)
                                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        }
                    }
                }
            }

            if (run_lm_head) {
                encode_lm_head(enc, B, cfg);
                if (do_argmax) encode_argmax(enc, B, V);
            }

            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                throw std::runtime_error(std::string("Metal batch decode failed: ") +
                                         (cb.error ? cb.error.localizedDescription.UTF8String : "unknown"));
            }
        }
    }
};

MuseGlimmerModel::MuseGlimmerModel() : impl_(std::make_unique<Impl>()) {
    max_slots = 4;
    max_batch_tokens = 512;
}
MuseGlimmerModel::~MuseGlimmerModel() = default;

void MuseGlimmerModel::load(const std::string& model_dir, int max_seq, int max_chunk, int n_slots) {
    auto t0 = std::chrono::steady_clock::now();
    model_dir_ = model_dir;
    cfg = MuseGlimmerConfig::load(model_dir + "/config.json");
    impl_->logit_softcap = cfg.final_logit_softcapping;
    cfg.final_logit_softcapping = 0.0f;
    max_seq_len = std::min(max_seq, cfg.max_position_embeddings);
    max_batch_tokens = std::max(1, max_chunk);
    max_slots = std::max(1, n_slots);
    num_snapshots = 0;
    num_kv_blocks = std::max(1, ((max_seq_len + kKvBlockSize - 1) / kKvBlockSize) * max_slots);

    impl_->dev = MTLCreateSystemDefaultDevice();
    if (!impl_->dev) throw std::runtime_error("No Metal device available");
    impl_->queue = [impl_->dev newCommandQueue];
    impl_->gpu_name = impl_->dev.name.UTF8String;
    impl_->vram_total_mib = (double)[impl_->dev recommendedMaxWorkingSetSize] / (1024.0 * 1024.0);

    NSError* err = nil;
#ifdef WARPGRID_METAL_PRECOMPILED
    dispatch_data_t data = ink::metal::create_metallib_dispatch_data(
        kMetalLibZlibBytes, kMetalLibZlibLen, kMetalLibRawLen);
    impl_->lib = [impl_->dev newLibraryWithData:data error:&err];
#else
    MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
    opts.languageVersion = MTLLanguageVersion3_1;
    NSString* src = [[NSString alloc] initWithBytes:kMetalSourceBytes
                                             length:kMetalSourceLen
                                           encoding:NSUTF8StringEncoding];
    impl_->lib = [impl_->dev newLibraryWithSource:src options:opts error:&err];
#endif
    if (!impl_->lib) {
        throw std::runtime_error(std::string("Metal library load failed: ") +
                                 (err ? err.localizedDescription.UTF8String : "unknown"));
    }

    impl_->p_embed = impl_->make_pso("mg_embed_norm_nvfp4");
    impl_->p_rms = impl_->make_pso("mg_rmsnorm");
    impl_->p_post_res = impl_->make_pso("mg_centered_rmsnorm_residual_add");
    impl_->p_post_pre = impl_->make_pso("mg_post_norm_res_pre_norm");
    impl_->p_gemv1 = impl_->make_pso("mg_nvfp4_gemv_t1");
    impl_->p_qkvg1 = impl_->make_pso("mg_nvfp4_gemv_qkvg_t1");
    impl_->p_gu1 = impl_->make_pso("mg_nvfp4_gate_up_swiglu_t1_2r");
    impl_->p_lm1 = impl_->make_pso("mg_nvfp4_lm_head_softcap_t1");
    for (uint32_t m = 2u; m <= 4u; ++m) {
        impl_->p_gemvm[m] = impl_->make_pso_u32("mg_nvfp4_gemv_m4_h4", m);
        impl_->p_qkvgm[m] = impl_->make_pso_u32("mg_nvfp4_gemv_qkvg_m4_h4", m);
        impl_->p_gum[m] = impl_->make_pso_u32("mg_nvfp4_gate_up_swiglu_m4_h4", m);
        impl_->p_lmm[m] = impl_->make_pso_u32("mg_nvfp4_lm_head_m4_h4", m);
    }
    for (uint32_t m = 5u; m <= 8u; ++m) {
        impl_->p_gemvm[m] = impl_->make_pso_u32("mg_nvfp4_gemv_multi_m", m);
        impl_->p_qkvgm[m] = impl_->make_pso_u32("mg_nvfp4_gemv_qkvg_multi_m", m);
        impl_->p_gum[m] = impl_->make_pso_u32("mg_nvfp4_gate_up_swiglu_multi_m", m);
        impl_->p_lmm[m] = impl_->make_pso_u32("mg_nvfp4_lm_head_softcap_multi_m", m);
    }
    impl_->p_dequant_bf16 = impl_->make_pso_optional("mg_dequant_nvfp4_bf16");
    impl_->p_bf16_gemm128 = impl_->make_pso_optional("mg_bf16_gemm_mpp128x64");
    impl_->p_gemm = impl_->make_pso("mg_nvfp4_gemm_mpp");
    impl_->p_gemm16 = impl_->make_pso_optional("mg_nvfp4_gemm_mpp16");
    impl_->p_gemm16_splitk = impl_->make_pso_optional("mg_nvfp4_gemm_mpp16_splitk");
    impl_->p_splitk4_reduce = impl_->make_pso_optional("mg_splitk4_reduce_bf16");
    impl_->p_qkvg16 = impl_->make_pso_optional("mg_nvfp4_qkvg_mpp16");
    impl_->p_gate_up16 = impl_->make_pso_optional("mg_nvfp4_gate_up_swiglu_mpp16");
    impl_->p_gemm32 = impl_->make_pso("mg_nvfp4_gemm_mpp32");
    impl_->p_copy_bf16 = impl_->make_pso("mg_copy_bf16");
    impl_->p_swiglu = impl_->make_pso("mg_swiglu");
    impl_->p_qk = impl_->make_pso("mg_qk_norm_rope_kv_write");
    impl_->p_qk_b = impl_->make_pso("mg_qk_norm_rope_kv_write_batch");
    impl_->p_attn_d = impl_->make_pso("mg_attn_gated_decode");
    impl_->p_attn_d_sk = impl_->make_pso("mg_attn_gated_decode_splitk");
    impl_->p_attn_d_sk_red = impl_->make_pso("mg_attn_gated_splitk_reduce");
    for (uint32_t hpw : {1u, 2u, 4u}) {
        impl_->p_attn_gqa_d[hpw] = impl_->make_pso_u32("mg_attn_gated_gqa_splitk_decode", hpw, 2);
        impl_->p_attn_gqa_b[hpw] = impl_->make_pso_u32("mg_attn_gated_gqa_splitk_batch", hpw, 2);
    }
    impl_->p_attn_b = impl_->make_pso("mg_attn_gated_batch");
    impl_->p_attn_p = impl_->make_pso("mg_attn_gated_prefill");
    impl_->p_kvqsa_q_norm = impl_->make_pso_optional("mg_kvqsa_q_norm");
    impl_->p_kvqsa_k_compress = impl_->make_pso_optional("mg_kvqsa_k_compress");
    impl_->p_kvqsa_score = impl_->make_pso_optional("mg_kvqsa_score_blocks");
    impl_->p_kvqsa_topk = impl_->make_pso_optional("mg_kvqsa_topk_blocks");
    impl_->p_bsa_k_summary = impl_->make_pso_optional("mg_bsa_update_k_summary");
    impl_->p_bsa_score = impl_->make_pso_optional("mg_bsa_score_blocks");
    impl_->p_bsa_topk = impl_->make_pso_optional("mg_bsa_topk_blocks");
    impl_->p_attn_sparse_sk = impl_->make_pso_optional("mg_attn_gated_sparse_decode_splitk");
    impl_->p_lm_mpp16 = impl_->make_pso_optional("mg_nvfp4_lm_head_mpp16");
    impl_->p_lm_mpp32 = impl_->make_pso("mg_nvfp4_lm_head_mpp32");
    impl_->p_argmax = impl_->make_pso("mg_argmax_f32");
    if (kv_int2 && cfg.head_dim != 128) {
        fprintf(stderr, "[warpgrid] Note: --kv-int2 requires head_dim=128 (got %d); using BF16 KV\n", cfg.head_dim);
        kv_int2 = false;
    }
    if (kv_int2 && (cfg.num_key_value_heads <= 0 ||
                    (cfg.num_attention_heads % cfg.num_key_value_heads) != 0 ||
                    ((cfg.num_attention_heads / cfg.num_key_value_heads) % 4) != 0)) {
        fprintf(stderr, "[warpgrid] Note: --kv-int2 requires GQA ratio divisible by 4; using BF16 KV\n");
        kv_int2 = false;
    }
    if (kvqsa_cfg.enabled() && block_sparse_cfg.enabled) {
        fprintf(stderr, "[warpgrid] Note: --kvqsa-dir takes precedence over --block-sparse; disabling --block-sparse\n");
        block_sparse_cfg.enabled = false;
    }
    if (kv_int2 && (kvqsa_cfg.enabled() || block_sparse_cfg.enabled)) {
        fprintf(stderr, "[warpgrid] Note: --kv-int2 cannot be combined with sparse attention; using BF16 KV\n");
        kv_int2 = false;
    }
    if (kv_dtype != GqaKvDtype::BF16 && (kvqsa_cfg.enabled() || block_sparse_cfg.enabled)) {
        fprintf(stderr, "[warpgrid] Note: --kv-dtype %s cannot be combined with sparse attention; using BF16 KV\n",
                gqa_kv_dtype_name(kv_dtype));
        kv_dtype = GqaKvDtype::BF16;
    }
    if (kv_dtype != GqaKvDtype::BF16 && !gqa_kv_layer_eligible(kv_dtype, false, cfg.head_dim)) {
        fprintf(stderr, "[warpgrid] Note: --kv-dtype %s unsupported for head_dim=%d; using BF16 KV\n",
                gqa_kv_dtype_name(kv_dtype), cfg.head_dim);
        kv_dtype = GqaKvDtype::BF16;
    }
    impl_->kv_dtype = kv_dtype;
    if (impl_->kv_dtype != GqaKvDtype::BF16) {
        impl_->p_qk_norm_inplace = impl_->make_pso("mg_qk_norm_inplace");
        if (impl_->kv_dtype == GqaKvDtype::FP8) {
            impl_->p_gqa_fp8_w = impl_->make_pso("gqa_kv_fp8_write");
            impl_->p_gqa_fp8_wb = impl_->make_pso("gqa_kv_fp8_write_batch");
            impl_->p_gqa_fp8_sk = impl_->make_pso("gqa_attn_fp8_splitk");
            impl_->p_gqa_fp8_gqa4_sk = impl_->make_pso_optional("gqa_attn_fp8_gqa4_splitk");
            impl_->p_gqa_fp8_red = impl_->make_pso("gqa_attn_fp8_splitk_reduce");
            impl_->p_gqa_fp8_bsk = impl_->make_pso("gqa_attn_fp8_batch_splitk");
            impl_->p_gqa_fp8_bred = impl_->make_pso("gqa_attn_fp8_batch_splitk_reduce");
        } else {
            impl_->p_gqa_skv_seal = impl_->make_pso("gqa_kv_sealkv_seal16");
            impl_->p_gqa_skv_wt = impl_->make_pso("gqa_kv_sealkv_write_tok");
            impl_->p_gqa_skv_wb = impl_->make_pso("gqa_kv_sealkv_write_batch");
            impl_->p_gqa_skv_sk = impl_->make_pso("gqa_attn_sealkv_splitk");
            impl_->p_gqa_skv_gqa4_sk = impl_->make_pso_optional("gqa_attn_sealkv_gqa4_splitk");
            impl_->p_gqa_skv_red = impl_->make_pso("gqa_attn_sealkv_splitk_reduce");
            impl_->p_gqa_skv_bsk = impl_->make_pso("gqa_attn_sealkv_batch_splitk");
            impl_->p_gqa_skv_bred = impl_->make_pso("gqa_attn_sealkv_batch_splitk_reduce");
        }
    }
    impl_->kv_int2 = kv_int2;
    if (impl_->kv_int2) {
        impl_->p_pf_mu = impl_->make_pso("mg_pinforge_compute_mu_k");
        impl_->p_pf_enc = impl_->make_pso("mg_pinforge_qk_norm_encode_kv");
        impl_->p_pf_enc_b = impl_->make_pso("mg_pinforge_qk_norm_encode_kv_batch");
        impl_->p_pf_sk = impl_->make_pso("mg_pinforge_attn_gated_splitk");
        impl_->p_pf_sk_red = impl_->make_pso("mg_pinforge_attn_gated_splitk_reduce");
        impl_->p_pf_bsk = impl_->make_pso("mg_pinforge_attn_gated_batch_splitk");
        impl_->p_pf_bsk_red = impl_->make_pso("mg_pinforge_attn_gated_batch_splitk_reduce");
    }
    impl_->p_vis_pos = impl_->make_pso_optional("mg_vis_add_pos_interp_bf16");
    impl_->p_vis_ln = impl_->make_pso_optional("mg_vis_layernorm_bf16");
    impl_->p_vis_gather = impl_->make_pso_optional("mg_vis_gather_rows_bf16");
    impl_->p_vis_mxfp8 = impl_->make_pso_optional("mg_mxfp8_gemm_mpp");
    impl_->p_vis_bias_gelu = impl_->make_pso_optional("mg_vis_bias_gelu_bf16");
    impl_->p_vis_rope = impl_->make_pso_optional("mg_vis_rope_qkv_bf16");
    impl_->p_vis_attn = impl_->make_pso_optional("mg_vis_attn_varlen_bf16");
    impl_->p_vis_shuffle = impl_->make_pso_optional("mg_vis_pixel_shuffle_bf16");
    impl_->p_vis_splice = impl_->make_pso_optional("mg_vis_splice_image_rows_bf16");

    st.open(model_dir);
    const std::string lm_prefix = st.has("model.language_model.embed_tokens.weight")
                                      ? "model.language_model"
                                      : "model";

    const uint32_t D = (uint32_t)cfg.hidden_size;
    const uint32_t I = (uint32_t)cfg.intermediate_size;
    const uint32_t Qdim = (uint32_t)(cfg.num_attention_heads * cfg.head_dim);
    const uint32_t KVdim = (uint32_t)(cfg.num_key_value_heads * cfg.head_dim);

    if (tp_size > 1) {
        throw std::runtime_error("--tp-size > 1 is not supported on Metal");
    }
    pp_layer_start = 0;
    pp_layer_end = cfg.num_hidden_layers - 1;
    lm_prefix_ = lm_prefix;
    sliding_kv_cap_ = cfg.sliding_kv_cap_for(max_seq_len, max_batch_tokens);
    const int sliding_kv_cap = sliding_kv_cap_;
    inplace_max_trunc_ = cfg.inplace_max_truncate_for(max_seq_len, max_batch_tokens);
    {
        const uint64_t w_elems = 3ull * (uint64_t)Qdim * (uint64_t)D +
                                 2ull * (uint64_t)KVdim * (uint64_t)D +
                                 3ull * (uint64_t)I * (uint64_t)D;
        const uint64_t w_bytes = (w_elems * 9ull) / 16ull;
        uint64_t total_kv_est = 0ull;
        for (int l = 0; l < cfg.num_hidden_layers; ++l) {
            if (cfg.is_sliding(l)) {
                total_kv_est += 4ull * (uint64_t)max_slots * (uint64_t)sliding_kv_cap * (uint64_t)KVdim;
            } else if (impl_->kv_int2 && cfg.is_nope(l) && cfg.head_dim == 128) {
                total_kv_est += (uint64_t)max_slots * (uint64_t)max_seq_len *
                                (uint64_t)cfg.num_key_value_heads * (uint64_t)kPinForgeBytesPerTokHeadKv;
            } else if (impl_->kv_dtype != GqaKvDtype::BF16 && cfg.is_nope(l) &&
                       gqa_kv_layer_eligible(impl_->kv_dtype, false, cfg.head_dim)) {
                total_kv_est += (uint64_t)max_slots *
                                (uint64_t)gqa_kv_bytes_per_slot(impl_->kv_dtype, max_seq_len, cfg.num_key_value_heads, cfg.head_dim);
            } else {
                total_kv_est += 4ull * (uint64_t)max_slots * (uint64_t)max_seq_len * (uint64_t)KVdim;
            }
        }
        const uint64_t kv_per_layer = total_kv_est / (uint64_t)std::max(1, cfg.num_hidden_layers);
        pp_bytes_per_layer_ = std::max<uint64_t>(1ull, w_bytes + kv_per_layer);
    }

    auto load_weights_for_range = [&](int ls, int le, uint64_t& mem_used, uint64_t& mem_total) -> bool {
        return load_pp_layer_range(ls, le, pp_cfg.role == PpRole::Tail, mem_used, mem_total);
    };

    max_batch_rows_ = pp_cfg.enabled()
        ? std::min(kPpMaxBatchSize, std::max(max_slots * 16, 64))
        : std::max(max_slots, 16);

    if (pp_cfg.enabled()) {
        if (pp_cfg.role != PpRole::Head) {
            dflash2_dir.clear();
            if (spec_ngram || draft_k > 0) {
                spec_ngram = false;
                draft_k = 0;
            }
        } else if (!dflash2_dir.empty() && !pp_wan_cfg.spec_batch_explicit) {
            pp_wan_cfg.spec_batch_enabled = true;
        }
        if (!pp_cfg.auto_layers) {
            if (pp_cfg.layer_start < 0 || pp_cfg.layer_end < pp_cfg.layer_start || pp_cfg.layer_end >= cfg.num_hidden_layers) {
                throw std::runtime_error("Invalid --pp-layers range for MuseGlimmer");
            }
            if (pp_cfg.role == PpRole::Head && pp_cfg.layer_start != 0) {
                throw std::runtime_error("PP head stage must start at layer 0");
            }
            if (pp_cfg.role == PpRole::Tail && pp_cfg.layer_end != cfg.num_hidden_layers - 1) {
                throw std::runtime_error("PP tail stage must end at last layer");
            }
        }
        const uint64_t tot_mem = (uint64_t)[impl_->dev recommendedMaxWorkingSetSize];
        const uint64_t cur_alloc = (uint64_t)[impl_->dev currentAllocatedSize];
        const uint64_t raw_free = (tot_mem > cur_alloc) ? (tot_mem - cur_alloc) : tot_mem;
        const size_t est_max_L = (size_t)max_batch_rows_;
        const size_t est_max_T = (size_t)std::max(max_batch_tokens, max_batch_rows_);
        const bool est_load_all = (pp_cfg.role == PpRole::Head && pp_cfg.local_fallback);
        const uint64_t embed_b = (pp_cfg.role == PpRole::Head)
            ? (((uint64_t)cfg.vocab_size * (uint64_t)D * 9ull) / 16ull) : 0ull;
        const uint64_t lm_b = (pp_cfg.role == PpRole::Tail || pp_cfg.role == PpRole::Worker || est_load_all ||
                               (pp_cfg.role == PpRole::Head && !dflash2_dir.empty()))
            ? ((((uint64_t)cfg.vocab_size * (uint64_t)D * 9ull) / 16ull) + (uint64_t)D * 2ull) : 0ull;
        const uint64_t act_b = (uint64_t)est_max_T *
            (uint64_t)(3u * D + 3u * Qdim + 2u * KVdim + 3u * I) * 2ull;
        const uint64_t log_b = (uint64_t)est_max_L * (uint64_t)cfg.vocab_size * sizeof(float);
        const uint64_t df2_b = (pp_cfg.role == PpRole::Head && !dflash2_dir.empty())
            ? ((5ull * (3ull * (uint64_t)Qdim * (uint64_t)D + 2ull * (uint64_t)KVdim * (uint64_t)D +
                        3ull * (uint64_t)I * (uint64_t)D) * 9ull) / 16ull +
               (5ull * (uint64_t)D * (uint64_t)D * 9ull) / 16ull +
               5ull * (uint64_t)max_slots * 2048ull * (uint64_t)KVdim * 4ull +
               5ull * (uint64_t)est_max_T * (uint64_t)D * 2ull)
            : 0ull;
        const uint64_t fixed_reserve = embed_b + lm_b + act_b + log_b + df2_b;
        pp_cfg.total_mem_bytes = tot_mem;
        pp_cfg.free_mem_bytes = (raw_free > fixed_reserve) ? (raw_free - fixed_reserve) : 0ull;
        pp_cfg.tp_size = 1u;
        pp_comm = std::make_unique<PpComm>(pp_cfg);
        PpHandshakeInfo hs{};
        hs.stage_rank = (pp_cfg.role == PpRole::Head) ? 0u : ((pp_cfg.role == PpRole::Worker) ? 1u : 2u);
        hs.world_size = (pp_cfg.role == PpRole::Worker) ? 3u : 2u;
        hs.model_digest_u64 = compute_pp_model_digest(
            "muse_glimmer", cfg.vocab_size, cfg.hidden_size, cfg.intermediate_size,
            cfg.num_hidden_layers, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim);
        hs.hidden_dim = (uint32_t)cfg.hidden_size;
        hs.num_streams = 1u;
        hs.layer_start = pp_cfg.auto_layers ? 0 : pp_cfg.layer_start;
        hs.layer_end = pp_cfg.auto_layers ? -1 : pp_cfg.layer_end;
        hs.num_hidden_layers = cfg.num_hidden_layers;
        hs.vocab_size = (uint32_t)cfg.vocab_size;
        hs.free_mem_bytes = pp_cfg.free_mem_bytes;
        hs.bw_gbps = pp_cfg.bw_gbps;
        hs.flags = pp_encode_handshake_flags(PpBackendId::Metal, pp_cfg.auto_layers, 1u, tot_mem);
        if (pp_cfg.role == PpRole::Head) {
            pp_comm->connect_downstream(hs);
        } else if (pp_cfg.role == PpRole::Worker) {
            (void)pp_comm->bind_listener();
            pp_comm->connect_downstream(hs);
            pp_comm->accept_upstream(hs);
        } else if (pp_cfg.role == PpRole::Tail) {
            (void)pp_comm->bind_listener();
            pp_comm->accept_upstream(hs);
        }
        if (pp_comm->has_standby_stage()) {
            const uint64_t bytes_per_layer = pp_bytes_per_layer_;
            PpAssignLayersHeader assigned{};
            bool ok = false;
            if (pp_cfg.role == PpRole::Head) {
                ok = pp_comm->negotiate_auto_layer_assignment(bytes_per_layer, assigned, load_weights_for_range);
            } else {
                ok = pp_comm->wait_and_apply_layer_assignment(assigned, load_weights_for_range);
            }
            if (!ok) {
                throw std::runtime_error("PP auto layer assignment failed");
            }
            pp_cfg.layer_start = assigned.layer_start;
            pp_cfg.layer_end = assigned.layer_end;
        } else {
            uint64_t mu = 0, mt = 0;
            if (!load_weights_for_range(pp_cfg.layer_start, pp_cfg.layer_end, mu, mt)) {
                throw std::runtime_error("Invalid --pp-layers range for MuseGlimmer");
            }
            if (mt > 0u) pp_comm->set_local_gpu_mem(mu, mt);
            if (!pp_comm->sync_ready_barrier()) {
                throw std::runtime_error("PP post-load readiness barrier failed");
            }
        }
        pp_slot_history.assign((size_t)max_slots, {});
        pp_slot_needs_replay.assign((size_t)max_slots, false);
    } else {
        uint64_t mu = 0, mt = 0;
        (void)load_weights_for_range(0, cfg.num_hidden_layers - 1, mu, mt);
    }

    const size_t max_T = (size_t)std::max(max_batch_tokens, max_batch_rows_);
    const size_t max_L = (size_t)max_batch_rows_;
    impl_->d_tokens = impl_->alloc_shared(max_T * sizeof(int32_t));
    impl_->d_out_ids = impl_->alloc_shared(max_L * sizeof(int32_t));
    impl_->d_slots = impl_->alloc_shared(max_L * sizeof(int32_t));
    impl_->d_positions = impl_->alloc_shared(max_L * sizeof(int32_t));

    impl_->d_hidden = pp_cfg.enabled()
                          ? impl_->alloc_shared(max_T * (size_t)D * 2u)
                          : impl_->alloc_private(max_T * (size_t)D * 2u);
    impl_->d_norm = impl_->alloc_private(max_T * (size_t)D * 2u);
    impl_->d_q = impl_->alloc_private(max_T * (size_t)Qdim * 2u);
    impl_->d_k = impl_->alloc_private(max_T * (size_t)KVdim * 2u);
    impl_->d_v = impl_->alloc_private(max_T * (size_t)KVdim * 2u);
    impl_->d_gate = impl_->alloc_private(max_T * (size_t)Qdim * 2u);
    impl_->d_attn_out = impl_->alloc_private(max_T * (size_t)Qdim * 2u);
    impl_->attn_sk_max_rows = (uint32_t)std::max<int>(kMgAttnSplitkMaxT, max_batch_rows_);
    const size_t sk_slots = (size_t)impl_->attn_sk_max_rows * (size_t)cfg.num_attention_heads * (size_t)Impl::kAttnMaxSplits;
    impl_->d_attn_sk_m = impl_->alloc_private(sk_slots * sizeof(float));
    impl_->d_attn_sk_l = impl_->alloc_private(sk_slots * sizeof(float));
    impl_->d_attn_sk_o = impl_->alloc_private(sk_slots * (size_t)cfg.head_dim * sizeof(float));
    impl_->d_sub_out = impl_->alloc_private(max_T * (size_t)D * 2u);
    impl_->d_mlp_gate = impl_->alloc_private(max_T * (size_t)I * 2u);
    impl_->d_mlp_up = impl_->alloc_private(max_T * (size_t)I * 2u);
    impl_->d_mlp_act = impl_->alloc_private(max_T * (size_t)I * 2u);
    impl_->d_logits_f32 = impl_->alloc_shared(max_L * (size_t)cfg.vocab_size * sizeof(float));

    impl_->slot_ngram_hist.assign((size_t)max_slots, {});
    impl_->slot_ngram_gate.assign((size_t)max_slots, {});
    impl_->slot_ngram_pre_verify_len.assign((size_t)max_slots, 0);
    impl_->df2_precommitted_len.assign((size_t)max_slots, 0);

    if (kvqsa_cfg.enabled()) {
        if (impl_->p_bf16_gemv == nil) impl_->p_bf16_gemv = impl_->make_pso("bf16_gemv_kernel");
        if (impl_->p_bf16_gemm32 == nil) impl_->p_bf16_gemm32 = impl_->make_pso("bf16_gemm_tiled32x64_kernel");
        if (impl_->p_kvqsa_q_norm == nil || impl_->p_kvqsa_k_compress == nil ||
            impl_->p_kvqsa_score == nil || impl_->p_kvqsa_topk == nil ||
            impl_->p_attn_sparse_sk == nil) {
            throw std::runtime_error("Missing KVQSA Metal compute pipelines");
        }
        auto qsa_layers = load_kvqsa_weights(kvqsa_cfg.dir, cfg, kvqsa_cfg);
        const uint32_t r = (uint32_t)kvqsa_cfg.effective_ratio();
        const uint32_t max_blocks = ((uint32_t)max_seq_len + r - 1u) / r;
        const uint32_t idx_heads = (uint32_t)kvqsa_cfg.idx_heads;
        const uint32_t idx_dim = (uint32_t)kvqsa_cfg.idx_dim;
        impl_->kvqsa_cfg_active = kvqsa_cfg;
        impl_->kvqsa_max_blocks = max_blocks;
        impl_->kvqsa_snap_valid.assign((size_t)max_slots, false);
        impl_->d_kvqsa_q = impl_->alloc_private((size_t)Impl::kKvqsaMaxSparseT * (size_t)(idx_heads * idx_dim) * 2u);
        impl_->d_kvqsa_k = impl_->alloc_private(max_T * (size_t)idx_dim * 2u);
        impl_->d_kvqsa_scores = impl_->alloc_private((size_t)Impl::kKvqsaMaxSparseT * (size_t)max_blocks * sizeof(float));
        impl_->d_kvqsa_sel = impl_->alloc_private((size_t)Impl::kKvqsaMaxSparseT * (size_t)kvqsa_cfg.n_sel_blocks() * sizeof(int32_t));
        for (const auto& qlw : qsa_layers) {
            auto& lw = impl_->layers[(size_t)qlw.layer_idx];
            if (lw.input_layernorm == nil) continue;
            lw.kvqsa_q_proj = impl_->alloc_shared(qlw.q_proj_bf16.size() * 2u);
            std::memcpy(lw.kvqsa_q_proj.contents, qlw.q_proj_bf16.data(), qlw.q_proj_bf16.size() * 2u);
            lw.kvqsa_k_proj = impl_->alloc_shared(qlw.k_proj_bf16.size() * 2u);
            std::memcpy(lw.kvqsa_k_proj.contents, qlw.k_proj_bf16.data(), qlw.k_proj_bf16.size() * 2u);
            lw.kvqsa_q_norm = impl_->alloc_shared(qlw.q_norm_bf16.size() * 2u);
            std::memcpy(lw.kvqsa_q_norm.contents, qlw.q_norm_bf16.data(), qlw.q_norm_bf16.size() * 2u);
            lw.kvqsa_k_norm = impl_->alloc_shared(qlw.k_norm_bf16.size() * 2u);
            std::memcpy(lw.kvqsa_k_norm.contents, qlw.k_norm_bf16.data(), qlw.k_norm_bf16.size() * 2u);
            const size_t tail_bytes = (size_t)max_slots * (size_t)r * (size_t)idx_dim * 2u;
            const size_t blk_bytes = (size_t)max_slots * (size_t)max_blocks * (size_t)idx_dim * 2u;
            const size_t snap_bytes = (size_t)max_slots * (size_t)Impl::kKvqsaMaxSparseT * (size_t)r * (size_t)idx_dim * 2u;
            lw.kvqsa_k_tail = impl_->alloc_private(tail_bytes);
            lw.kvqsa_blk_cache = impl_->alloc_private(blk_bytes);
            lw.kvqsa_tail_snaps = impl_->alloc_private(snap_bytes);
            lw.has_kvqsa = true;
            impl_->weight_bytes_total += (qlw.q_proj_bf16.size() + qlw.k_proj_bf16.size() +
                                          qlw.q_norm_bf16.size() + qlw.k_norm_bf16.size()) * 2u;
            impl_->kv_bytes_total += tail_bytes + blk_bytes;
        }
        impl_->kvqsa_loaded = true;
        fprintf(stderr, "[MuseGlimmer-Metal] KVQSA enabled: %zu global NoPE layers, top_k=%d, pin_recent=%d, r=%u\n",
                qsa_layers.size(), kvqsa_cfg.top_k, kvqsa_cfg.pin_recent, r);
    } else if (block_sparse_cfg.enabled) {
        if (impl_->p_bsa_k_summary == nil || impl_->p_bsa_score == nil ||
            impl_->p_bsa_topk == nil || impl_->p_attn_sparse_sk == nil) {
            throw std::runtime_error("Missing block-sparse attention Metal compute pipelines");
        }
        const uint32_t bs = (uint32_t)block_sparse_cfg.effective_block_size();
        const uint32_t max_blocks = ((uint32_t)max_seq_len + bs - 1u) / bs;
        impl_->bsa_cfg_active = block_sparse_cfg;
        impl_->bsa_max_blocks = max_blocks;
        impl_->d_bsa_scores = impl_->alloc_private((size_t)Impl::kKvqsaMaxSparseT * (size_t)max_blocks * sizeof(float));
        impl_->d_bsa_sel = impl_->alloc_private((size_t)Impl::kKvqsaMaxSparseT * (size_t)block_sparse_cfg.n_sel_blocks() * sizeof(int32_t));
        size_t n_bsa_layers = 0;
        const size_t blk_bytes = (size_t)max_slots * (size_t)max_blocks * (size_t)cfg.num_key_value_heads * (size_t)cfg.head_dim * 2u;
        for (int l = 0; l < cfg.num_hidden_layers; ++l) {
            if (cfg.is_sliding(l) || !cfg.is_nope(l)) continue;
            auto& lw = impl_->layers[(size_t)l];
            if (lw.input_layernorm == nil) continue;
            lw.bsa_blk_k = impl_->alloc_private(blk_bytes);
            lw.has_bsa = true;
            impl_->kv_bytes_total += blk_bytes;
            ++n_bsa_layers;
        }
        impl_->bsa_loaded = (n_bsa_layers > 0);
        fprintf(stderr, "[MuseGlimmer-Metal] Training-free block-sparse attention enabled: %zu global NoPE layers, block_size=%u, topk=%d, sink=%d, local=%d\n",
                n_bsa_layers, bs, block_sparse_cfg.effective_top_k_blocks(),
                block_sparse_cfg.effective_sink_blocks(), block_sparse_cfg.effective_local_blocks());
    }

    if (!dflash2_dir.empty()) {
        std::ifstream cf(dflash2_dir + "/config.json");
        if (!cf) throw std::runtime_error("Cannot open DFlash2 config.json: " + dflash2_dir + "/config.json");
        std::stringstream ss;
        ss << cf.rdbuf();
        auto jc = json::parse(ss.str());
        impl_->df2_num_layers = jc["num_hidden_layers"].as_int(5);
        impl_->df2_hidden = jc["hidden_size"].as_int(cfg.hidden_size);
        impl_->df2_heads = jc["num_attention_heads"].as_int(32);
        impl_->df2_kv_heads = jc["num_key_value_heads"].as_int(8);
        impl_->df2_head_dim = jc["head_dim"].as_int(128);
        impl_->df2_inter = jc["intermediate_size"].as_int(cfg.intermediate_size);
        impl_->df2_eps = (float)jc["rms_norm_eps"].as_double(1e-5);
        impl_->df2_window = jc["sliding_window"].as_int(2048);
        impl_->df2_kv_cap = MuseGlimmerConfig::dflash2_kv_cap_for(impl_->df2_window);
        if (jc.contains("rope_parameters") && jc["rope_parameters"].is_object()) {
            impl_->df2_rope_theta = (float)jc["rope_parameters"]["rope_theta"].as_double(500000.0);
        } else if (jc.contains("rope_theta")) {
            impl_->df2_rope_theta = (float)jc["rope_theta"].as_double(500000.0);
        }
        if (jc.contains("dflash_config") && jc["dflash_config"].is_object()) {
            const auto& dc = jc["dflash_config"];
            impl_->df2_block = dc["block_size"].as_int(16);
            impl_->df2_mask_id = dc["mask_token_id"].as_int(201818);
            impl_->df2_group_size = dc["conv_group_size"].as_int(16);
            impl_->df2_sel_rank = dc["selector_rank"].as_int(256);
            if (dc.contains("target_layer_ids") && dc["target_layer_ids"].is_array()) {
                impl_->df2_target_layer_ids.clear();
                for (const auto& x : dc["target_layer_ids"].arr) {
                    impl_->df2_target_layer_ids.push_back((int)x.as_int());
                }
            }
        }

        impl_->p_bf16_gemv = impl_->make_pso("bf16_gemv_kernel");
        impl_->p_bf16_gemm32 = impl_->make_pso("bf16_gemm_tiled32x64_kernel");
        impl_->p_bf16_add_inplace = impl_->make_pso("qwen4_bf16_add_inplace_kernel");
        impl_->p_df2_concat_taps = impl_->make_pso("qwen4_df2_concat_taps_kernel");
        impl_->p_df2_store_ring_kv = impl_->make_pso("qwen4_df2_store_ring_kv_kernel");
        impl_->p_df2_rmsnorm = impl_->make_pso("rmsnorm_kernel");
        impl_->p_df2_add_rmsnorm = impl_->make_pso("mg_df2_add_rmsnorm");
        impl_->p_df2_qk_rope = impl_->make_pso("qk_norm_rope_kernel");
        impl_->p_df2_conv = impl_->make_pso("dflash2_grouped_dyn_conv_kernel");
        impl_->p_df2_attn = impl_->make_pso("dflash2_block_attn_kernel");
        impl_->p_df2_topk16_split = impl_->make_pso("dflash2_topk16_split_kernel");
        impl_->p_df2_topk16_merge = impl_->make_pso("dflash2_topk16_merge_kernel");

        SafetensorsFile df2_st;
        df2_st.open(dflash2_dir);
        const uint32_t dD = (uint32_t)impl_->df2_hidden;
        const uint32_t dI = (uint32_t)impl_->df2_inter;
        const uint32_t dQ = (uint32_t)(impl_->df2_heads * impl_->df2_head_dim);
        const uint32_t dKV = (uint32_t)(impl_->df2_kv_heads * impl_->df2_head_dim);
        const uint32_t n_taps = (uint32_t)impl_->df2_target_layer_ids.size();

        impl_->df2_fc = impl_->load_nvfp4(df2_st, "fc", dD, n_taps * dD);
        impl_->df2_hidden_norm = impl_->load_bf16(df2_st, "hidden_norm.weight");
        impl_->df2_final_norm = impl_->load_bf16(df2_st, "norm.weight");
        impl_->df2_sel_hproj = impl_->load_bf16(df2_st, "candidate_selector.hidden_projection.weight");
        impl_->df2_sel_pred_cb = impl_->load_bf16(df2_st, "candidate_selector.predecessor_codebook");
        impl_->df2_sel_succ_cb = impl_->load_bf16(df2_st, "candidate_selector.successor_codebook");

        impl_->df2_layers.resize((size_t)impl_->df2_num_layers);
        impl_->df2_k_cache.resize((size_t)impl_->df2_num_layers);
        impl_->df2_v_cache.resize((size_t)impl_->df2_num_layers);
        for (int l = 0; l < impl_->df2_num_layers; ++l) {
            auto& dl = impl_->df2_layers[(size_t)l];
            const std::string lp = "layers." + std::to_string(l);
            dl.input_ln = impl_->load_bf16(df2_st, lp + ".input_layernorm.weight");
            dl.post_ln = impl_->load_bf16(df2_st, lp + ".post_attention_layernorm.weight");
            dl.q_norm = impl_->load_bf16(df2_st, lp + ".self_attn.q_norm.weight");
            dl.k_norm = impl_->load_bf16(df2_st, lp + ".self_attn.k_norm.weight");
            dl.attn_conv_base = impl_->load_bf16(df2_st, lp + ".attention_conv.base_kernel");
            dl.attn_conv_proj = impl_->load_bf16(df2_st, lp + ".attention_conv.kernel_projection.weight");
            dl.mlp_conv_base = impl_->load_bf16(df2_st, lp + ".mlp_conv.base_kernel");
            dl.mlp_conv_proj = impl_->load_bf16(df2_st, lp + ".mlp_conv.kernel_projection.weight");
            dl.q_proj = impl_->load_nvfp4(df2_st, lp + ".self_attn.q_proj", dQ, dD);
            dl.k_proj = impl_->load_nvfp4(df2_st, lp + ".self_attn.k_proj", dKV, dD);
            dl.v_proj = impl_->load_nvfp4(df2_st, lp + ".self_attn.v_proj", dKV, dD);
            dl.o_proj = impl_->load_nvfp4(df2_st, lp + ".self_attn.o_proj", dD, dQ);
            dl.gate_proj = impl_->load_nvfp4(df2_st, lp + ".mlp.gate_proj", dI, dD);
            dl.up_proj = impl_->load_nvfp4(df2_st, lp + ".mlp.up_proj", dI, dD);
            dl.down_proj = impl_->load_nvfp4(df2_st, lp + ".mlp.down_proj", dD, dI);

            const size_t dkv_bytes = (size_t)max_slots * (size_t)impl_->df2_kv_cap * (size_t)dKV * 2u;
            impl_->df2_k_cache[(size_t)l] = impl_->alloc_private(dkv_bytes);
            impl_->df2_v_cache[(size_t)l] = impl_->alloc_private(dkv_bytes);
            impl_->kv_bytes_total += dkv_bytes * 2u;
        }

        const size_t aux_T = std::max(max_T, (size_t)max_slots * (size_t)std::max(impl_->df2_block, 16));
        impl_->df2_aux_stride = (int)aux_T;
        impl_->b_aux_taps = pp_cfg.enabled()
            ? impl_->alloc_shared((size_t)n_taps * aux_T * (size_t)dD * 2u)
            : impl_->alloc_private((size_t)n_taps * aux_T * (size_t)dD * 2u);
        impl_->df2_tap_layers_0based.clear();
        for (int lid_1b : impl_->df2_target_layer_ids) {
            if (lid_1b > 0) impl_->df2_tap_layers_0based.push_back(static_cast<uint16_t>(lid_1b - 1));
        }
        impl_->df2_ctx_cat = impl_->alloc_private(max_T * (size_t)n_taps * (size_t)dD * 2u);
        impl_->df2_ctx_fc = impl_->alloc_private(max_T * (size_t)dD * 2u);
        impl_->df2_ctx_norm = impl_->alloc_private(max_T * (size_t)dD * 2u);
        impl_->df2_ctx_k = impl_->alloc_private(max_T * (size_t)dKV * 2u);
        impl_->df2_ctx_v = impl_->alloc_private(max_T * (size_t)dKV * 2u);

        const size_t max_B = (size_t)std::max(impl_->df2_block, 16);
        const uint32_t dyn_dim = 4u * (dD / (uint32_t)impl_->df2_group_size);
        impl_->df2_tok_ids = impl_->alloc_shared(max_B * sizeof(int32_t));
        impl_->df2_res = impl_->alloc_private(max_B * (size_t)dD * 2u);
        impl_->df2_x = impl_->alloc_private(max_B * (size_t)dD * 2u);
        impl_->df2_xc = impl_->alloc_private(max_B * (size_t)dD * 2u);
        impl_->df2_dyn = impl_->alloc_private(max_B * (size_t)dyn_dim * 2u);
        impl_->df2_q = impl_->alloc_private(max_B * (size_t)dQ * 2u);
        impl_->df2_k = impl_->alloc_private(max_B * (size_t)dKV * 2u);
        impl_->df2_v = impl_->alloc_private(max_B * (size_t)dKV * 2u);
        impl_->df2_attn_out = impl_->alloc_private(max_B * (size_t)dQ * 2u);
        impl_->df2_proj_out = impl_->alloc_private(max_B * (size_t)dD * 2u);
        impl_->df2_mlp_g = impl_->alloc_private(max_B * (size_t)dI * 2u);
        impl_->df2_mlp_u = impl_->alloc_private(max_B * (size_t)dI * 2u);
        impl_->df2_logits_f32 = impl_->alloc_private(max_B * (size_t)cfg.vocab_size * sizeof(float));
        impl_->df2_h_sel = impl_->alloc_shared(max_B * (size_t)impl_->df2_sel_rank * 2u);
        impl_->df2_part_v = impl_->alloc_private(max_B * 32u * 16u * sizeof(float));
        impl_->df2_part_i = impl_->alloc_private(max_B * 32u * 16u * sizeof(int32_t));
        impl_->df2_top_v = impl_->alloc_shared(max_B * 16u * sizeof(float));
        impl_->df2_top_i = impl_->alloc_shared(max_B * 16u * sizeof(int32_t));

        impl_->df2_loaded = true;
        df2.loaded = true;
        df2.block_size = impl_->df2_block;
        df2.window = impl_->df2_window;
        df2.kv_cap = impl_->df2_kv_cap;
        if (draft_k <= 0) draft_k = std::max(1, impl_->df2_block - 1);
        fprintf(stderr,
                "[warpgrid] MuseGlimmer DFlash2 loaded: %d layers, block=%d, mask=%d, taps=%u, window=%d, draft_k=%d\n",
                impl_->df2_num_layers, impl_->df2_block, impl_->df2_mask_id, n_taps, impl_->df2_window, draft_k);
    }

    const bool load_vision = !disable_vision &&
                             (!pp_cfg.enabled() || pp_cfg.role == PpRole::Head) &&
                             st.has("model.vision_tower.patch_embedder.patch_embedding.weight") &&
                             impl_->p_vis_pos != nil && impl_->p_vis_ln != nil && impl_->p_vis_gather != nil &&
                             impl_->p_vis_mxfp8 != nil && impl_->p_vis_bias_gelu != nil && impl_->p_vis_rope != nil &&
                             impl_->p_vis_attn != nil && impl_->p_vis_shuffle != nil && impl_->p_vis_splice != nil &&
                             impl_->p_bf16_gemm128 != nil;
    if (load_vision) {
        impl_->vis_cfg = muse_glimmer_vision::load_config(model_dir);
        const uint32_t vD = static_cast<uint32_t>(impl_->vis_cfg.hidden_size);
        const uint32_t vI = static_cast<uint32_t>(impl_->vis_cfg.intermediate_size);
        const uint32_t vMD = static_cast<uint32_t>(impl_->vis_cfg.out_hidden_size);
        const uint32_t vAD = static_cast<uint32_t>(impl_->vis_cfg.projector_hidden_size);
        const uint32_t vTD = static_cast<uint32_t>(impl_->vis_cfg.text_hidden_size);

        impl_->vis_patch_w = impl_->load_bf16(st, "model.vision_tower.patch_embedder.patch_embedding.weight");
        impl_->vis_pos_emb = impl_->load_bf16(st, "model.vision_tower.patch_embedder.position_embedding_table.weight");
        impl_->vis_ln_pre_w = impl_->load_bf16(st, "model.vision_tower.ln_pre.weight");
        impl_->vis_ln_pre_b = impl_->load_bf16(st, "model.vision_tower.ln_pre.bias");
        impl_->vis_ln_post_w = impl_->load_bf16(st, "model.vision_tower.ln_post.weight");
        impl_->vis_ln_post_b = impl_->load_bf16(st, "model.vision_tower.ln_post.bias");

        impl_->vis_layers.resize(static_cast<size_t>(impl_->vis_cfg.num_hidden_layers));
        for (int l = 0; l < impl_->vis_cfg.num_hidden_layers; ++l) {
            auto& vl = impl_->vis_layers[static_cast<size_t>(l)];
            const std::string lp = "model.vision_tower.layers." + std::to_string(l);
            vl.norm1_w = impl_->load_bf16(st, lp + ".norm1.weight");
            vl.norm1_b = impl_->load_bf16(st, lp + ".norm1.bias");
            vl.norm2_w = impl_->load_bf16(st, lp + ".norm2.weight");
            vl.norm2_b = impl_->load_bf16(st, lp + ".norm2.bias");
            vl.q_proj = impl_->load_vision_linear(st, lp + ".attn.q_proj", vD, vD);
            vl.k_proj = impl_->load_vision_linear(st, lp + ".attn.k_proj", vD, vD);
            vl.v_proj = impl_->load_vision_linear(st, lp + ".attn.v_proj", vD, vD);
            vl.o_proj = impl_->load_vision_linear(st, lp + ".attn.proj", vD, vD);
            vl.q_bias = impl_->load_bf16(st, lp + ".attn.q_proj.bias");
            vl.k_bias = impl_->load_bf16(st, lp + ".attn.k_proj.bias");
            vl.v_bias = impl_->load_bf16(st, lp + ".attn.v_proj.bias");
            vl.o_bias = impl_->load_bf16(st, lp + ".attn.proj.bias");
            vl.fc1 = impl_->load_vision_linear(st, lp + ".mlp.fc1", vI, vD);
            vl.fc2 = impl_->load_vision_linear(st, lp + ".mlp.fc2", vD, vI);
            vl.fc1_bias = impl_->load_bf16(st, lp + ".mlp.fc1.bias");
            vl.fc2_bias = impl_->load_bf16(st, lp + ".mlp.fc2.bias");
        }
        impl_->vis_adapter_fc1 = impl_->load_vision_linear(st, "model.vision_adapter.fc1", vAD, vMD);
        impl_->vis_adapter_fc2 = impl_->load_vision_linear(st, "model.vision_adapter.fc2", vAD, vAD);
        impl_->vis_proj = impl_->load_vision_linear(st, "model.vision_projection", vTD, vAD);
        impl_->vis_slots.resize(static_cast<size_t>(max_slots));
        impl_->vis_loaded = true;
    }

    impl_->model_load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    fprintf(stderr,
            "[warpgrid] MuseGlimmer Metal 4.0 loaded on %s: %d layers (%d sliding/%d full), D=%u, I=%u, "
            "vision=%s, weights=%.2f GiB, KV=%.2f GiB [%s] (%d slots, max_seq=%d), load=%.2fs\n",
            impl_->gpu_name.c_str(), cfg.num_hidden_layers, cfg.num_sliding_layers(), cfg.num_full_layers(),
            D, I, impl_->vis_loaded ? "on" : "off", (double)impl_->weight_bytes_total / (1024.0 * 1024.0 * 1024.0),
            (double)impl_->kv_bytes_total / (1024.0 * 1024.0 * 1024.0),
            impl_->kv_int2 ? "PinForge-INT2" : gqa_kv_dtype_label(impl_->kv_dtype),
            max_slots, max_seq_len, impl_->model_load_s);
}

bool MuseGlimmerModel::has_vision() const {
    return impl_ && impl_->vis_loaded;
}

int MuseGlimmerModel::vision_patch_size() const {
    return (impl_ && impl_->vis_loaded) ? impl_->vis_cfg.patch_size : 14;
}

int MuseGlimmerModel::vision_merge_size() const {
    return (impl_ && impl_->vis_loaded) ? impl_->vis_cfg.merge_size : 2;
}

bool MuseGlimmerModel::preprocess_images(const json::Value& req, std::vector<PreprocessedImage>& images) const {
    const muse_glimmer_vision::VisionConfig default_cfg;
    const auto& vc = (impl_ && impl_->vis_loaded) ? impl_->vis_cfg : default_cfg;
    return muse_glimmer_vision::preprocess_request(req, vc, images);
}

void MuseGlimmerModel::prepare_slot_vision(
    int slot_id, const std::vector<PreprocessedImage>& images,
    const std::vector<int32_t>& prompt_ids, int32_t image_token_id) {
    if (!impl_ || !impl_->vis_loaded) {
        throw std::runtime_error("prepare_slot_vision: vision encoder not loaded");
    }
    if (slot_id < 0 || slot_id >= max_slots) {
        throw std::runtime_error("prepare_slot_vision: invalid slot_id");
    }
    if (images.empty()) {
        clear_slot_vision(slot_id);
        return;
    }
    @autoreleasepool {
        auto& sv = impl_->vis_slots[static_cast<size_t>(slot_id)];
        sv.spans = muse_glimmer_vision::find_spans(prompt_ids, images, image_token_id);
        size_t total_rows = 0;
        for (const auto& sp : sv.spans) total_rows += static_cast<size_t>(sp.tokens);
        const size_t row_bytes = static_cast<size_t>(cfg.hidden_size) * sizeof(uint16_t);
        id<MTLBuffer> all = impl_->alloc_shared(total_rows * row_bytes);
        for (const auto& sp : sv.spans) {
            id<MTLBuffer> one = impl_->encode_image_gpu(images[static_cast<size_t>(sp.image)]);
            std::memcpy(static_cast<uint8_t*>(all.contents) + static_cast<size_t>(sp.first_row) * row_bytes,
                        one.contents, static_cast<size_t>(sp.tokens) * row_bytes);
        }
        sv.embeds = all;
    }
}

void MuseGlimmerModel::clear_slot_vision(int slot_id) {
    if (!impl_ || slot_id < 0 || slot_id >= static_cast<int>(impl_->vis_slots.size())) return;
    auto& sv = impl_->vis_slots[static_cast<size_t>(slot_id)];
    sv.spans.clear();
    sv.embeds = nil;
}

size_t MuseGlimmerModel::kv_bytes_allocated() const {
    return impl_->kv_bytes_total;
}

void MuseGlimmerModel::fill_runtime_profile(RuntimeProfile& p) const {
    if (impl_->kv_int2) {
        p.kv_format = "PinForge-INT2";
        p.kv_compression_ratio = 512.0 / 68.0;
        p.kv_bytes_per_token = (double)cfg.num_full_layers() * (double)cfg.num_key_value_heads * (double)kPinForgeBytesPerTokHeadKv;
    } else if (impl_->kv_dtype != GqaKvDtype::BF16) {
        p.kv_format = gqa_kv_dtype_label(impl_->kv_dtype);
        p.kv_compression_ratio = gqa_kv_compression_ratio(impl_->kv_dtype, cfg.head_dim);
        p.kv_bytes_per_token = (double)cfg.num_full_layers() * (double)cfg.num_key_value_heads *
                               ((double)cfg.head_dim * 4.0 / p.kv_compression_ratio);
    } else {
        p.kv_format = impl_->kvqsa_loaded ? "BF16+KVQSA" : (impl_->bsa_loaded ? "BF16+BSA" : "BF16");
        p.kv_compression_ratio = 1.0;
        p.kv_bytes_per_token = (double)cfg.num_full_layers() * (double)cfg.num_key_value_heads *
                               ((double)cfg.head_dim * 2.0 * 2.0);
    }
    p.kv_total_mib = (double)impl_->kv_bytes_total / (1024.0 * 1024.0);
    p.weight_format = "NVFP4";
    p.model_load_s = impl_->model_load_s;
    p.gpu_name = impl_->gpu_name;
    p.vram_total_mib = impl_->vram_total_mib;
    p.unified_memory = true;
    p.prefix_snapshots = num_snapshots;
    p.ssd_cache_enabled = ssd_cache_enabled();
}

bool MuseGlimmerModel::supports_slot_state_spill() const {
    return tp_size == 1 && !pp_cfg.enabled() && impl_ && !impl_->layers.empty() && impl_->kv_dtype == GqaKvDtype::BF16;
}

uint64_t MuseGlimmerModel::slot_state_fingerprint() const {
    Sha256Hasher sha;
    const char* tag = "muse_glimmer_metal_slot_v1";
    sha.update(tag, std::strlen(tag));
    if (!model_dir_.empty()) hicache_hash_checkpoint_files(sha, model_dir_);
    if (impl_ && impl_->kvqsa_loaded && !impl_->kvqsa_cfg_active.dir.empty()) {
        hicache_hash_checkpoint_files(sha, impl_->kvqsa_cfg_active.dir);
    }
    const uint64_t meta[] = {
        (uint64_t)cfg.vocab_size,
        (uint64_t)cfg.hidden_size,
        (uint64_t)cfg.num_hidden_layers,
        (uint64_t)cfg.num_attention_heads,
        (uint64_t)cfg.num_key_value_heads,
        (uint64_t)cfg.head_dim,
        (uint64_t)cfg.sliding_window,
        (uint64_t)(impl_ && impl_->kv_int2 ? 1u : 0u),
        (uint64_t)(impl_ && impl_->kvqsa_loaded ? 1u : 0u),
        (uint64_t)(impl_ ? impl_->kvqsa_cfg_active.effective_ratio() : 0),
        (uint64_t)(impl_ ? impl_->kvqsa_cfg_active.idx_dim : 0),
        (uint64_t)(impl_ ? impl_->kvqsa_cfg_active.idx_heads : 0),
        (uint64_t)(impl_ ? impl_->kvqsa_cfg_active.top_k : 0),
        (uint64_t)(impl_ ? impl_->kvqsa_cfg_active.pin_recent : 0),
    };
    sha.update(meta, sizeof(meta));
    if (impl_ && impl_->bsa_loaded) {
        const char* bsa_tag = "bsa_v1";
        sha.update(bsa_tag, std::strlen(bsa_tag));
        const uint64_t bsa_meta[] = {
            (uint64_t)impl_->bsa_cfg_active.effective_block_size(),
            (uint64_t)impl_->bsa_cfg_active.effective_top_k_blocks(),
            (uint64_t)impl_->bsa_cfg_active.effective_sink_blocks(),
            (uint64_t)impl_->bsa_cfg_active.effective_local_blocks(),
        };
        sha.update(bsa_meta, sizeof(bsa_meta));
    }
    return sha.finalize_u64();
}

namespace {

template <typename ImplT>
void mg_build_slot_state_metal_views(const MuseGlimmerConfig& cfg,
                                     const ImplT& impl,
                                     int max_seq_len,
                                     int slot_id,
                                     MuseGlimmerSlotStateLayout& lay,
                                     std::vector<MuseGlimmerSlotLayerMetalView>& views) {
    lay = MuseGlimmerSlotStateLayout{};
    lay.num_layers = (int)impl.layers.size();
    lay.kv_heads = cfg.num_key_value_heads;
    lay.head_dim = cfg.head_dim;
    lay.sliding_window = cfg.sliding_window;
    lay.max_seq_len = max_seq_len;
    lay.kv_int2 = impl.kv_int2;
    lay.kvqsa_enabled = impl.kvqsa_loaded;
    lay.kvqsa_ratio = impl.kvqsa_cfg_active.effective_ratio();
    lay.kvqsa_idx_dim = impl.kvqsa_cfg_active.idx_dim;
    lay.kvqsa_max_blocks = impl.kvqsa_max_blocks;
    lay.layer_is_sliding.resize((size_t)lay.num_layers);
    lay.layer_kv_cap.resize((size_t)lay.num_layers);
    lay.layer_has_kvqsa.resize((size_t)lay.num_layers);
    lay.layer_uses_pinforge.resize((size_t)lay.num_layers);

    views.assign((size_t)lay.num_layers, MuseGlimmerSlotLayerMetalView{});
    for (int l = 0; l < lay.num_layers; ++l) {
        const auto& lw = impl.layers[(size_t)l];
        lay.layer_is_sliding[(size_t)l] = lw.is_sliding;
        lay.layer_kv_cap[(size_t)l] = (int)lw.kv_cap;
        lay.layer_has_kvqsa[(size_t)l] = lw.has_kvqsa;
        lay.layer_uses_pinforge[(size_t)l] = lw.uses_pinforge;
        auto& v = views[(size_t)l];
        if (lw.uses_pinforge) {
            const size_t pbytes = (size_t)lw.pf_slot_tok_stride * (size_t)kPinForgePackedBytesPerTokHead;
            const size_t sbytes = (size_t)lw.pf_slot_tok_stride * (size_t)kPinForgeScaleBytesPerTokHead;
            const size_t mbytes = (size_t)cfg.num_key_value_heads * (size_t)cfg.head_dim * sizeof(uint16_t);
            v.k_i2 = lw.k_cache_i2;
            v.v_i2 = lw.v_cache_i2;
            v.i2_slot_offset = (size_t)slot_id * pbytes;
            v.k_sc = lw.k_scale_i2;
            v.v_sc = lw.v_scale_i2;
            v.sc_slot_offset = (size_t)slot_id * sbytes;
            v.mu_k = lw.mu_k;
            v.mu_slot_offset = (size_t)slot_id * mbytes;
        } else {
            const size_t slot_bytes = (size_t)lw.slot_stride * 2u;
            v.k_bf16 = lw.k_cache;
            v.v_bf16 = lw.v_cache;
            v.kv_slot_offset = (size_t)slot_id * slot_bytes;
            if (impl.kvqsa_loaded && lw.has_kvqsa) {
                const size_t tb = (size_t)lay.kvqsa_ratio * (size_t)lay.kvqsa_idx_dim * 2u;
                const size_t bb = (size_t)lay.kvqsa_max_blocks * (size_t)lay.kvqsa_idx_dim * 2u;
                v.kvqsa_k_tail = lw.kvqsa_k_tail;
                v.kvqsa_tail_offset = (size_t)slot_id * tb;
                v.kvqsa_blk_cache = lw.kvqsa_blk_cache;
                v.kvqsa_blk_offset = (size_t)slot_id * bb;
            }
        }
    }
}

}

bool MuseGlimmerModel::export_slot_state(int slot_id, int valid_len, std::vector<uint8_t>& out) {
    if (!supports_slot_state_spill() || slot_id < 0 || slot_id >= max_slots ||
        valid_len <= 0 || valid_len > max_seq_len) {
        return false;
    }
    MuseGlimmerSlotStateLayout lay{};
    std::vector<MuseGlimmerSlotLayerMetalView> views;
    mg_build_slot_state_metal_views(cfg, *impl_, max_seq_len, slot_id, lay, views);
    return mg_export_slot_state_metal(impl_->dev, impl_->queue, lay, views, valid_len, out);
}

bool MuseGlimmerModel::import_slot_state(int slot_id, int valid_len, const std::vector<uint8_t>& in) {
    if (!supports_slot_state_spill() || slot_id < 0 || slot_id >= max_slots ||
        valid_len <= 0 || valid_len > max_seq_len) {
        return false;
    }
    MuseGlimmerSlotStateLayout lay{};
    std::vector<MuseGlimmerSlotLayerMetalView> views;
    mg_build_slot_state_metal_views(cfg, *impl_, max_seq_len, slot_id, lay, views);
    if (!mg_import_slot_state_metal(impl_->dev, impl_->queue, lay, views, valid_len, in)) return false;
    if (impl_->bsa_loaded && valid_len > 0) {
        const uint32_t bs = (uint32_t)impl_->bsa_cfg_active.effective_block_size();
        const uint32_t n_blks = std::min<uint32_t>(impl_->bsa_max_blocks, (uint32_t)valid_len / bs);
        if (n_blks > 0u) {
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                for (const auto& lw : impl_->layers) {
                    if (!lw.has_bsa || lw.k_cache == nil || lw.bsa_blk_k == nil) continue;
                    MgBsaSummaryParams sump{
                        0u, n_blks, (uint32_t)cfg.num_key_value_heads, (uint32_t)cfg.head_dim,
                        bs, (uint32_t)slot_id, lw.slot_stride, impl_->bsa_max_blocks
                    };
                    [enc setComputePipelineState:impl_->p_bsa_k_summary];
                    [enc setBuffer:lw.k_cache offset:0 atIndex:0];
                    [enc setBuffer:lw.bsa_blk_k offset:0 atIndex:1];
                    [enc setBytes:&sump length:sizeof(sump) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(n_blks, (uint32_t)cfg.num_key_value_heads, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
            }
        }
    }
    clear_slot_vision(slot_id);
    if (slot_id < (int)impl_->slot_ngram_hist.size()) impl_->slot_ngram_hist[(size_t)slot_id].clear();
    if (slot_id < (int)impl_->slot_ngram_gate.size()) impl_->slot_ngram_gate[(size_t)slot_id] = NgramGateState{};
    if (slot_id < (int)impl_->df2_precommitted_len.size()) impl_->df2_precommitted_len[(size_t)slot_id] = 0;
    if (slot_id < (int)impl_->kvqsa_snap_valid.size()) impl_->kvqsa_snap_valid[(size_t)slot_id] = false;
    return true;
}

void MuseGlimmerModel::reset_cache(int slot_id) {
    if (slot_id < 0 || slot_id >= max_slots) return;
    clear_slot_vision(slot_id);
    impl_->slot_ngram_hist[(size_t)slot_id].clear();
    impl_->slot_ngram_gate[(size_t)slot_id] = NgramGateState{};
    impl_->df2_precommitted_len[(size_t)slot_id] = 0;
    if (slot_id < (int)pp_slot_history.size()) pp_slot_history[(size_t)slot_id].clear();
    if (slot_id < (int)pp_slot_needs_replay.size()) pp_slot_needs_replay[(size_t)slot_id] = false;
    pp_spec_gate.reset_slot(slot_id);
    if (slot_id < (int)impl_->kvqsa_snap_valid.size()) impl_->kvqsa_snap_valid[(size_t)slot_id] = false;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        for (const auto& lw : impl_->layers) {
            if (lw.uses_pinforge) {
                if (lw.k_cache_i2 == nil) continue;
                const size_t pbytes = (size_t)lw.pf_slot_tok_stride * (size_t)kPinForgePackedBytesPerTokHead;
                const size_t sbytes = (size_t)lw.pf_slot_tok_stride * (size_t)kPinForgeScaleBytesPerTokHead;
                const size_t mbytes = (size_t)cfg.num_key_value_heads * (size_t)cfg.head_dim * sizeof(uint16_t);
                [bl fillBuffer:lw.k_cache_i2 range:NSMakeRange((size_t)slot_id * pbytes, pbytes) value:0];
                [bl fillBuffer:lw.v_cache_i2 range:NSMakeRange((size_t)slot_id * pbytes, pbytes) value:0];
                [bl fillBuffer:lw.k_scale_i2 range:NSMakeRange((size_t)slot_id * sbytes, sbytes) value:0];
                [bl fillBuffer:lw.v_scale_i2 range:NSMakeRange((size_t)slot_id * sbytes, sbytes) value:0];
                [bl fillBuffer:lw.mu_k range:NSMakeRange((size_t)slot_id * mbytes, mbytes) value:0];
                continue;
            }
            if (lw.gqa_kv_dtype == GqaKvDtype::FP8) {
                if (lw.k_cache_fp8 == nil) continue;
                const size_t dbytes = (size_t)lw.gqa_slot_tok_stride * (size_t)cfg.head_dim;
                const size_t sbytes = (size_t)lw.gqa_slot_tok_stride * sizeof(float);
                [bl fillBuffer:lw.k_cache_fp8 range:NSMakeRange((size_t)slot_id * dbytes, dbytes) value:0];
                [bl fillBuffer:lw.v_cache_fp8 range:NSMakeRange((size_t)slot_id * dbytes, dbytes) value:0];
                [bl fillBuffer:lw.k_scale_fp8 range:NSMakeRange((size_t)slot_id * sbytes, sbytes) value:0];
                [bl fillBuffer:lw.v_scale_fp8 range:NSMakeRange((size_t)slot_id * sbytes, sbytes) value:0];
                continue;
            }
            if (lw.gqa_kv_dtype == GqaKvDtype::INT4_BMS) {
                if (lw.k_cache_i4 == nil) continue;
                const size_t half_hd = (size_t)(cfg.head_dim / 2);
                const size_t rbytes = (size_t)lw.gqa_slot_tok_stride * half_hd;
                const size_t rsbytes = (size_t)lw.gqa_slot_tok_stride * sizeof(uint16_t);
                const size_t mbytes = (size_t)lw.gqa_slot_sb_stride * half_hd;
                const size_t msbytes = (size_t)lw.gqa_slot_sb_stride * sizeof(uint16_t);
                [bl fillBuffer:lw.k_cache_i4 range:NSMakeRange((size_t)slot_id * rbytes, rbytes) value:0x88];
                [bl fillBuffer:lw.v_cache_i4 range:NSMakeRange((size_t)slot_id * rbytes, rbytes) value:0x88];
                [bl fillBuffer:lw.k_scale_i4 range:NSMakeRange((size_t)slot_id * rsbytes, rsbytes) value:0];
                [bl fillBuffer:lw.v_scale_i4 range:NSMakeRange((size_t)slot_id * rsbytes, rsbytes) value:0];
                [bl fillBuffer:lw.k_mu_i4 range:NSMakeRange((size_t)slot_id * mbytes, mbytes) value:0x88];
                [bl fillBuffer:lw.v_mu_i4 range:NSMakeRange((size_t)slot_id * mbytes, mbytes) value:0x88];
                [bl fillBuffer:lw.k_mu_scale_i4 range:NSMakeRange((size_t)slot_id * msbytes, msbytes) value:0];
                [bl fillBuffer:lw.v_mu_scale_i4 range:NSMakeRange((size_t)slot_id * msbytes, msbytes) value:0];
                continue;
            }
            if (lw.k_cache == nil || lw.v_cache == nil) continue;
            const size_t slot_bytes = (size_t)lw.slot_stride * 2u;
            const size_t off = (size_t)slot_id * slot_bytes;
            [bl fillBuffer:lw.k_cache range:NSMakeRange(off, slot_bytes) value:0];
            [bl fillBuffer:lw.v_cache range:NSMakeRange(off, slot_bytes) value:0];
            if (lw.has_kvqsa) {
                const size_t r = (size_t)impl_->kvqsa_cfg_active.effective_ratio();
                const size_t idx_dim = (size_t)impl_->kvqsa_cfg_active.idx_dim;
                const size_t tb = r * idx_dim * 2u;
                const size_t bb = (size_t)impl_->kvqsa_max_blocks * idx_dim * 2u;
                [bl fillBuffer:lw.kvqsa_k_tail range:NSMakeRange((size_t)slot_id * tb, tb) value:0];
                [bl fillBuffer:lw.kvqsa_blk_cache range:NSMakeRange((size_t)slot_id * bb, bb) value:0];
            }
            if (lw.has_bsa && lw.bsa_blk_k != nil) {
                const size_t bb = (size_t)impl_->bsa_max_blocks * (size_t)cfg.num_key_value_heads * (size_t)cfg.head_dim * 2u;
                [bl fillBuffer:lw.bsa_blk_k range:NSMakeRange((size_t)slot_id * bb, bb) value:0];
            }
        }
        if (impl_->df2_loaded) {
            const size_t dkv_bytes = (size_t)impl_->df2_kv_cap * (size_t)(impl_->df2_kv_heads * impl_->df2_head_dim) * 2u;
            const size_t doff = (size_t)slot_id * dkv_bytes;
            for (int l = 0; l < impl_->df2_num_layers; ++l) {
                [bl fillBuffer:impl_->df2_k_cache[(size_t)l] range:NSMakeRange(doff, dkv_bytes) value:0];
                [bl fillBuffer:impl_->df2_v_cache[(size_t)l] range:NSMakeRange(doff, dkv_bytes) value:0];
            }
        }
        [bl endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
    if (pp_comm && pp_cfg.role == PpRole::Head && !pp_comm->is_failed_over()) {
        if (!pp_comm->send_reset_slot(slot_id, ++pp_req_seq) && pp_cfg.local_fallback) {
            pp_comm->mark_failed_over();
            for (int s = 0; s < (int)pp_slot_history.size(); ++s) {
                if (s != slot_id && !pp_slot_history[(size_t)s].empty()) pp_slot_needs_replay[(size_t)s] = true;
            }
        }
    }
}

bool MuseGlimmerModel::load_pp_layer_range(
    int ls, int le, bool need_tail_head, uint64_t& mem_used, uint64_t& mem_total) {
    pp_layer_start = ls;
    pp_layer_end = le;
    if (pp_layer_start < 0 || pp_layer_end < pp_layer_start || pp_layer_end >= cfg.num_hidden_layers) {
        return false;
    }
    if (pp_cfg.enabled()) {
        if (pp_cfg.role == PpRole::Head && pp_layer_start != 0) return false;
        if (pp_cfg.role == PpRole::Tail && pp_layer_end != cfg.num_hidden_layers - 1) return false;
    }
    const uint32_t D = (uint32_t)cfg.hidden_size;
    const uint32_t I = (uint32_t)cfg.intermediate_size;
    const uint32_t Qdim = (uint32_t)(cfg.num_attention_heads * cfg.head_dim);
    const uint32_t KVdim = (uint32_t)(cfg.num_key_value_heads * cfg.head_dim);

    const bool load_all_local = (pp_cfg.enabled() && pp_cfg.role == PpRole::Head && pp_cfg.local_fallback);
    const bool need_embed = (!pp_cfg.enabled()) || (pp_cfg.role == PpRole::Head);
    const bool need_lm_head = (!pp_cfg.enabled()) || (pp_cfg.role == PpRole::Tail) || load_all_local || need_tail_head ||
                              (pp_cfg.role == PpRole::Head && !dflash2_dir.empty());
    const int load_start = (!pp_cfg.enabled() || load_all_local) ? 0 : pp_layer_start;
    const int load_end = (!pp_cfg.enabled() || load_all_local) ? (cfg.num_hidden_layers - 1) : pp_layer_end;

    if (need_embed && impl_->embed_tokens.fp4 == nil) {
        impl_->embed_tokens = impl_->load_nvfp4(st, lm_prefix_ + ".embed_tokens", (uint32_t)cfg.vocab_size, D);
    }
    if (need_lm_head && impl_->lm_head.fp4 == nil) {
        impl_->lm_head = impl_->load_nvfp4(st, "lm_head", (uint32_t)cfg.vocab_size, D);
        impl_->final_norm = impl_->load_bf16(st, lm_prefix_ + ".norm.weight");
    }

    if ((int)impl_->layers.size() < cfg.num_hidden_layers) {
        impl_->layers.resize((size_t)cfg.num_hidden_layers);
    }
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        if (l >= load_start && l <= load_end) continue;
        auto& lw = impl_->layers[(size_t)l];
        if (lw.uses_pinforge && lw.k_cache_i2 != nil) {
            const size_t total_tok_heads = (size_t)max_slots * (size_t)lw.pf_slot_tok_stride;
            const size_t pf_bytes = total_tok_heads * (size_t)kPinForgeBytesPerTokHeadKv +
                                    (size_t)max_slots * (size_t)cfg.num_key_value_heads *
                                    (size_t)cfg.head_dim * sizeof(uint16_t);
            if (impl_->kv_bytes_total >= pf_bytes) {
                impl_->kv_bytes_total -= pf_bytes;
            } else {
                impl_->kv_bytes_total = 0;
            }
            lw.uses_pinforge = false;
            lw.pf_slot_tok_stride = 0;
            lw.k_cache_i2 = nil;
            lw.v_cache_i2 = nil;
            lw.k_scale_i2 = nil;
            lw.v_scale_i2 = nil;
            lw.mu_k = nil;
        }
        if (lw.gqa_kv_dtype != GqaKvDtype::BF16 && (lw.k_cache_fp8 != nil || lw.k_cache_i4 != nil)) {
            const size_t qbytes = (size_t)max_slots *
                gqa_kv_bytes_per_slot(lw.gqa_kv_dtype, (int)lw.kv_cap, cfg.num_key_value_heads, cfg.head_dim);
            if (impl_->kv_bytes_total >= qbytes) impl_->kv_bytes_total -= qbytes;
            else impl_->kv_bytes_total = 0;
            lw.gqa_kv_dtype = GqaKvDtype::BF16;
            lw.gqa_slot_tok_stride = 0;
            lw.gqa_slot_sb_stride = 0;
            lw.k_cache_fp8 = nil; lw.v_cache_fp8 = nil; lw.k_scale_fp8 = nil; lw.v_scale_fp8 = nil;
            lw.k_cache_i4 = nil; lw.v_cache_i4 = nil; lw.k_scale_i4 = nil; lw.v_scale_i4 = nil;
            lw.k_mu_i4 = nil; lw.v_mu_i4 = nil; lw.k_mu_scale_i4 = nil; lw.v_mu_scale_i4 = nil;
        }
        if (lw.k_cache != nil || lw.v_cache != nil) {
            const size_t kv_bytes = (size_t)max_slots * (size_t)lw.slot_stride * 2u;
            if (impl_->kv_bytes_total >= kv_bytes * 2u) {
                impl_->kv_bytes_total -= kv_bytes * 2u;
            } else {
                impl_->kv_bytes_total = 0;
            }
            lw.k_cache = nil;
            lw.v_cache = nil;
        }
        lw.input_layernorm = nil;
        lw.post_attention_layernorm = nil;
        lw.pre_feedforward_layernorm = nil;
        lw.post_feedforward_layernorm = nil;
        lw.q_proj = {};
        lw.k_proj = {};
        lw.v_proj = {};
        lw.gate_proj = {};
        lw.o_proj = {};
        lw.mlp_gate_proj = {};
        lw.mlp_up_proj = {};
        lw.mlp_down_proj = {};
    }
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        auto& lw = impl_->layers[(size_t)l];
        lw.is_sliding = cfg.is_sliding(l);
        lw.rope_theta = cfg.rope_theta_for_layer(l);
        lw.kv_cap = lw.is_sliding ? (uint32_t)sliding_kv_cap_ : (uint32_t)max_seq_len;
        lw.slot_stride = (uint64_t)lw.kv_cap * (uint64_t)KVdim;
        if (l < load_start || l > load_end) continue;
        if (lw.input_layernorm != nil) continue;

        const std::string lp = lm_prefix_ + ".layers." + std::to_string(l);
        lw.input_layernorm = impl_->load_bf16(st, lp + ".input_layernorm.weight");
        lw.post_attention_layernorm = impl_->load_bf16(st, lp + ".post_attention_layernorm.weight");
        lw.pre_feedforward_layernorm = impl_->load_bf16(st, lp + ".pre_feedforward_layernorm.weight");
        lw.post_feedforward_layernorm = impl_->load_bf16(st, lp + ".post_feedforward_layernorm.weight");

        lw.q_proj = impl_->load_nvfp4(st, lp + ".self_attn.q_proj", Qdim, D);
        lw.k_proj = impl_->load_nvfp4(st, lp + ".self_attn.k_proj", KVdim, D);
        lw.v_proj = impl_->load_nvfp4(st, lp + ".self_attn.v_proj", KVdim, D);
        lw.gate_proj = impl_->load_nvfp4(st, lp + ".self_attn.gate_proj", Qdim, D);
        lw.o_proj = impl_->load_nvfp4(st, lp + ".self_attn.o_proj", D, Qdim);

        lw.mlp_gate_proj = impl_->load_nvfp4(st, lp + ".mlp.gate_proj", I, D);
        lw.mlp_up_proj = impl_->load_nvfp4(st, lp + ".mlp.up_proj", I, D);
        lw.mlp_down_proj = impl_->load_nvfp4(st, lp + ".mlp.down_proj", D, I);

        if (impl_->kv_int2 && !lw.is_sliding && cfg.is_nope(l) && cfg.head_dim == 128) {
            lw.uses_pinforge = true;
            lw.pf_slot_tok_stride = (uint64_t)lw.kv_cap * (uint64_t)cfg.num_key_value_heads;
            const size_t total_tok_heads = (size_t)max_slots * (size_t)lw.pf_slot_tok_stride;
            const size_t packed_bytes = total_tok_heads * (size_t)kPinForgePackedBytesPerTokHead;
            const size_t scale_bytes = total_tok_heads * (size_t)kPinForgeScaleBytesPerTokHead;
            const size_t mu_bytes = (size_t)max_slots * (size_t)cfg.num_key_value_heads * (size_t)cfg.head_dim * sizeof(uint16_t);
            lw.k_cache_i2 = impl_->alloc_private(packed_bytes);
            lw.v_cache_i2 = impl_->alloc_private(packed_bytes);
            lw.k_scale_i2 = impl_->alloc_private(scale_bytes);
            lw.v_scale_i2 = impl_->alloc_private(scale_bytes);
            lw.mu_k = impl_->alloc_private(mu_bytes);
            impl_->kv_bytes_total += 2u * packed_bytes + 2u * scale_bytes + mu_bytes;
        } else if (impl_->kv_dtype != GqaKvDtype::BF16 && !lw.is_sliding && cfg.is_nope(l) &&
                   gqa_kv_layer_eligible(impl_->kv_dtype, lw.is_sliding, cfg.head_dim)) {
            lw.gqa_kv_dtype = impl_->kv_dtype;
            lw.gqa_slot_tok_stride = (uint64_t)lw.kv_cap * (uint64_t)cfg.num_key_value_heads;
            const size_t total_tok_heads = (size_t)max_slots * (size_t)lw.gqa_slot_tok_stride;
            if (lw.gqa_kv_dtype == GqaKvDtype::FP8) {
                const size_t dbytes = total_tok_heads * (size_t)cfg.head_dim;
                const size_t sbytes = total_tok_heads * sizeof(float);
                lw.k_cache_fp8 = impl_->alloc_private(dbytes);
                lw.v_cache_fp8 = impl_->alloc_private(dbytes);
                lw.k_scale_fp8 = impl_->alloc_private(sbytes);
                lw.v_scale_fp8 = impl_->alloc_private(sbytes);
                impl_->kv_bytes_total += 2u * dbytes + 2u * sbytes;
            } else {
                const size_t num_sb = gqa_kv_subblocks((int)lw.kv_cap);
                lw.gqa_slot_sb_stride = (uint64_t)num_sb * (uint64_t)cfg.num_key_value_heads;
                const size_t total_sb_heads = (size_t)max_slots * (size_t)lw.gqa_slot_sb_stride;
                const size_t half_hd = (size_t)(cfg.head_dim / 2);
                const size_t rbytes = total_tok_heads * half_hd;
                const size_t rsbytes = total_tok_heads * sizeof(uint16_t);
                const size_t mbytes = total_sb_heads * half_hd;
                const size_t msbytes = total_sb_heads * sizeof(uint16_t);
                lw.k_cache_i4 = impl_->alloc_private(rbytes);
                lw.v_cache_i4 = impl_->alloc_private(rbytes);
                lw.k_scale_i4 = impl_->alloc_private(rsbytes);
                lw.v_scale_i4 = impl_->alloc_private(rsbytes);
                lw.k_mu_i4 = impl_->alloc_private(mbytes);
                lw.v_mu_i4 = impl_->alloc_private(mbytes);
                lw.k_mu_scale_i4 = impl_->alloc_private(msbytes);
                lw.v_mu_scale_i4 = impl_->alloc_private(msbytes);
                impl_->kv_bytes_total += 2u * (rbytes + rsbytes + mbytes + msbytes);
            }
        } else {
            const size_t kv_bytes = (size_t)max_slots * (size_t)lw.slot_stride * 2u;
            lw.k_cache = impl_->alloc_private(kv_bytes);
            lw.v_cache = impl_->alloc_private(kv_bytes);
            impl_->kv_bytes_total += kv_bytes * 2u;
        }
    }
    mem_used = (uint64_t)[impl_->dev currentAllocatedSize];
    mem_total = (uint64_t)[impl_->dev recommendedMaxWorkingSetSize];
    return true;
}

void MuseGlimmerModel::reset_cache_kv_only(int slot_id) {
    if (slot_id < 0 || slot_id >= max_slots) return;
    if (slot_id < (int)impl_->kvqsa_snap_valid.size()) impl_->kvqsa_snap_valid[(size_t)slot_id] = false;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        for (const auto& lw : impl_->layers) {
            if (lw.uses_pinforge) {
                if (lw.k_cache_i2 == nil) continue;
                const size_t pbytes = (size_t)lw.pf_slot_tok_stride * (size_t)kPinForgePackedBytesPerTokHead;
                const size_t sbytes = (size_t)lw.pf_slot_tok_stride * (size_t)kPinForgeScaleBytesPerTokHead;
                const size_t mbytes = (size_t)cfg.num_key_value_heads * (size_t)cfg.head_dim * sizeof(uint16_t);
                [bl fillBuffer:lw.k_cache_i2 range:NSMakeRange((size_t)slot_id * pbytes, pbytes) value:0];
                [bl fillBuffer:lw.v_cache_i2 range:NSMakeRange((size_t)slot_id * pbytes, pbytes) value:0];
                [bl fillBuffer:lw.k_scale_i2 range:NSMakeRange((size_t)slot_id * sbytes, sbytes) value:0];
                [bl fillBuffer:lw.v_scale_i2 range:NSMakeRange((size_t)slot_id * sbytes, sbytes) value:0];
                [bl fillBuffer:lw.mu_k range:NSMakeRange((size_t)slot_id * mbytes, mbytes) value:0];
                continue;
            }
            if (lw.gqa_kv_dtype == GqaKvDtype::FP8) {
                if (lw.k_cache_fp8 == nil) continue;
                const size_t dbytes = (size_t)lw.gqa_slot_tok_stride * (size_t)cfg.head_dim;
                const size_t sbytes = (size_t)lw.gqa_slot_tok_stride * sizeof(float);
                [bl fillBuffer:lw.k_cache_fp8 range:NSMakeRange((size_t)slot_id * dbytes, dbytes) value:0];
                [bl fillBuffer:lw.v_cache_fp8 range:NSMakeRange((size_t)slot_id * dbytes, dbytes) value:0];
                [bl fillBuffer:lw.k_scale_fp8 range:NSMakeRange((size_t)slot_id * sbytes, sbytes) value:0];
                [bl fillBuffer:lw.v_scale_fp8 range:NSMakeRange((size_t)slot_id * sbytes, sbytes) value:0];
                continue;
            }
            if (lw.gqa_kv_dtype == GqaKvDtype::INT4_BMS) {
                if (lw.k_cache_i4 == nil) continue;
                const size_t half_hd = (size_t)(cfg.head_dim / 2);
                const size_t rbytes = (size_t)lw.gqa_slot_tok_stride * half_hd;
                const size_t rsbytes = (size_t)lw.gqa_slot_tok_stride * sizeof(uint16_t);
                const size_t mbytes = (size_t)lw.gqa_slot_sb_stride * half_hd;
                const size_t msbytes = (size_t)lw.gqa_slot_sb_stride * sizeof(uint16_t);
                [bl fillBuffer:lw.k_cache_i4 range:NSMakeRange((size_t)slot_id * rbytes, rbytes) value:0x88];
                [bl fillBuffer:lw.v_cache_i4 range:NSMakeRange((size_t)slot_id * rbytes, rbytes) value:0x88];
                [bl fillBuffer:lw.k_scale_i4 range:NSMakeRange((size_t)slot_id * rsbytes, rsbytes) value:0];
                [bl fillBuffer:lw.v_scale_i4 range:NSMakeRange((size_t)slot_id * rsbytes, rsbytes) value:0];
                [bl fillBuffer:lw.k_mu_i4 range:NSMakeRange((size_t)slot_id * mbytes, mbytes) value:0x88];
                [bl fillBuffer:lw.v_mu_i4 range:NSMakeRange((size_t)slot_id * mbytes, mbytes) value:0x88];
                [bl fillBuffer:lw.k_mu_scale_i4 range:NSMakeRange((size_t)slot_id * msbytes, msbytes) value:0];
                [bl fillBuffer:lw.v_mu_scale_i4 range:NSMakeRange((size_t)slot_id * msbytes, msbytes) value:0];
                continue;
            }
            if (lw.k_cache == nil || lw.v_cache == nil) continue;
            const size_t slot_bytes = (size_t)lw.slot_stride * 2u;
            const size_t off = (size_t)slot_id * slot_bytes;
            [bl fillBuffer:lw.k_cache range:NSMakeRange(off, slot_bytes) value:0];
            [bl fillBuffer:lw.v_cache range:NSMakeRange(off, slot_bytes) value:0];
            if (lw.has_kvqsa) {
                const size_t r = (size_t)impl_->kvqsa_cfg_active.effective_ratio();
                const size_t idx_dim = (size_t)impl_->kvqsa_cfg_active.idx_dim;
                const size_t tb = r * idx_dim * 2u;
                const size_t bb = (size_t)impl_->kvqsa_max_blocks * idx_dim * 2u;
                [bl fillBuffer:lw.kvqsa_k_tail range:NSMakeRange((size_t)slot_id * tb, tb) value:0];
                [bl fillBuffer:lw.kvqsa_blk_cache range:NSMakeRange((size_t)slot_id * bb, bb) value:0];
            }
            if (lw.has_bsa && lw.bsa_blk_k != nil) {
                const size_t bb = (size_t)impl_->bsa_max_blocks * (size_t)cfg.num_key_value_heads * (size_t)cfg.head_dim * 2u;
                [bl fillBuffer:lw.bsa_blk_k range:NSMakeRange((size_t)slot_id * bb, bb) value:0];
            }
        }
        if (impl_->df2_loaded) {
            const size_t dkv_bytes = (size_t)impl_->df2_kv_cap * (size_t)(impl_->df2_kv_heads * impl_->df2_head_dim) * 2u;
            const size_t doff = (size_t)slot_id * dkv_bytes;
            for (int l = 0; l < impl_->df2_num_layers; ++l) {
                [bl fillBuffer:impl_->df2_k_cache[(size_t)l] range:NSMakeRange(doff, dkv_bytes) value:0];
                [bl fillBuffer:impl_->df2_v_cache[(size_t)l] range:NSMakeRange(doff, dkv_bytes) value:0];
            }
        }
        [bl endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
}

void MuseGlimmerModel::pp_record_slot_tokens(int slot_id, int start_pos, const int32_t* toks, int n) {
    if (!toks || n <= 0 || slot_id < 0 || slot_id >= (int)pp_slot_history.size()) return;
    const bool track = pp_cfg.local_fallback || (pp_comm && pp_comm->max_world_size() > 2u);
    if (!track) return;
    auto& hist = pp_slot_history[(size_t)slot_id];
    if (start_pos == 0) hist.clear();
    if ((int)hist.size() > start_pos) hist.resize((size_t)start_pos);
    const int avail = std::max(0, max_seq_len - (int)hist.size());
    const int take = std::min(n, avail);
    if (take > 0) hist.insert(hist.end(), toks, toks + take);
}

void MuseGlimmerModel::pp_rollback_slot_state(int slot_id, int new_pos) {
    if (slot_id < 0 || slot_id >= max_slots) return;
    if (new_pos < 0) new_pos = 0;
    if (slot_id < (int)pp_slot_history.size() && (int)pp_slot_history[(size_t)slot_id].size() > new_pos) {
        pp_slot_history[(size_t)slot_id].resize((size_t)new_pos);
    }
}

void MuseGlimmerModel::record_ngram_tokens(int slot_id, int start_pos, const int32_t* toks, int n) {
    if (!spec_ngram || !toks || n <= 0 || slot_id < 0 || slot_id >= max_slots) return;
    if (start_pos == 0) {
        impl_->slot_ngram_hist[(size_t)slot_id].clear();
        impl_->slot_ngram_gate[(size_t)slot_id] = NgramGateState{};
    }
    auto& hist = impl_->slot_ngram_hist[(size_t)slot_id];
    hist.insert(hist.end(), toks, toks + n);
}

bool MuseGlimmerModel::try_pp_rebalance_on_head(uint32_t dead_stage_rank, bool truncate_beyond_dead) {
    if (!pp_comm || pp_cfg.role != PpRole::Head) return false;
    int new_ls = 0, new_le = -1;
    if (!pp_comm->rebalance_surviving_stages(
            cfg.num_hidden_layers, pp_bytes_per_layer_, (int)dead_stage_rank,
            new_ls, new_le, truncate_beyond_dead)) {
        return false;
    }
    pp_cfg.layer_start = new_ls;
    pp_cfg.layer_end = new_le;
    uint64_t mu = 0, mt = 0;
    if (!load_pp_layer_range(new_ls, new_le, pp_comm->is_failed_over(), mu, mt)) {
        return false;
    }
    if (mt > 0u) pp_comm->set_local_gpu_mem(mu, mt);
    for (int s = 0; s < max_slots; ++s) {
        reset_cache_kv_only(s);
        if (s < (int)pp_slot_history.size() && !pp_slot_history[(size_t)s].empty()) {
            pp_slot_needs_replay[(size_t)s] = true;
        }
    }
    fprintf(stderr, "[warpgrid-pp] MuseGlimmer Metal head rebalanced to layers %d-%d after stage %u failure\n",
            pp_layer_start, pp_layer_end, dead_stage_rank);
    return true;
}

bool MuseGlimmerModel::pp_fallback_head_after_replay_failure(int active_slot_id) {
    int new_ls = 0, new_le = cfg.num_hidden_layers - 1;
    if (!pp_comm || !pp_comm->try_local_fallback_after_replay_failure(cfg.num_hidden_layers, new_ls, new_le)) {
        return false;
    }
    pp_layer_start = new_ls;
    pp_layer_end = new_le;
    pp_cfg.layer_start = new_ls;
    pp_cfg.layer_end = new_le;
    for (int s = 0; s < (int)pp_slot_history.size(); ++s) {
        if (s != active_slot_id && !pp_slot_history[(size_t)s].empty()) {
            pp_slot_needs_replay[(size_t)s] = true;
        }
    }
    fprintf(stderr, "[warpgrid-pp] downstream peer failed during post-rebalance replay; switching head to local fallback\n");
    return true;
}

void MuseGlimmerModel::pp_replay_slot_if_needed(int slot_id, int target_pos) {
    if (!pp_comm || pp_cfg.role != PpRole::Head) return;
    if (slot_id < 0 || slot_id >= (int)pp_slot_needs_replay.size() || !pp_slot_needs_replay[(size_t)slot_id]) return;
    pp_slot_needs_replay[(size_t)slot_id] = false;
    if (target_pos <= 0 || pp_slot_history[(size_t)slot_id].empty()) return;
    std::vector<int32_t> saved = pp_slot_history[(size_t)slot_id];
    if ((int)saved.size() > target_pos) saved.resize((size_t)target_pos);
    auto replay_local_kv = [&]() {
        reset_cache_kv_only(slot_id);
        int lpos = 0;
        while (lpos < (int)saved.size()) {
            const int ln = std::min(max_batch_tokens, (int)saved.size() - lpos);
            std::memcpy(impl_->d_tokens.contents, saved.data() + lpos, (size_t)ln * sizeof(int32_t));
            impl_->run_forward_single_slot(cfg, (uint32_t)ln, (uint32_t)lpos, (uint32_t)slot_id,
                                           false, false, false);
            lpos += ln;
        }
    };
    if (pp_comm->is_failed_over()) {
        replay_local_kv();
        return;
    }
    reset_cache_kv_only(slot_id);
    (void)pp_comm->send_reset_slot(slot_id, ++pp_req_seq);
    int rpos = 0;
    while (rpos < (int)saved.size()) {
        const int rn = std::min(max_batch_tokens, (int)saved.size() - rpos);
        std::memcpy(impl_->d_tokens.contents, saved.data() + rpos, (size_t)rn * sizeof(int32_t));
        impl_->run_forward_single_slot(cfg, (uint32_t)rn, (uint32_t)rpos, (uint32_t)slot_id,
                                       false, false, false, 0u, pp_layer_start, pp_layer_end, true, false);
        const auto* act_ptr = reinterpret_cast<const uint16_t*>(impl_->d_hidden.contents);
        PpTokenReturnMsg tr{};
        if (!pp_comm->send_activations(++pp_req_seq, slot_id, rpos, rn, 0u, act_ptr) ||
            !pp_comm->recv_token_return(tr)) {
            if (pp_fallback_head_after_replay_failure(slot_id)) {
                replay_local_kv();
                return;
            }
            throw std::runtime_error("PP slot KV replay failed after rebalance");
        }
        rpos += rn;
    }
}

int32_t MuseGlimmerModel::pp_replay_slot_pipeline_greedy(int slot_id) {
    if (slot_id < 0 || slot_id >= (int)pp_slot_history.size()) return 0;
    pp_slot_needs_replay[(size_t)slot_id] = false;
    const auto& saved = pp_slot_history[(size_t)slot_id];
    auto replay_local_greedy = [&]() -> int32_t {
        reset_cache_kv_only(slot_id);
        int lpos = 0;
        while (lpos < (int)saved.size()) {
            const int ln = std::min(max_batch_tokens, (int)saved.size() - lpos);
            const bool llast = (lpos + ln >= (int)saved.size());
            std::memcpy(impl_->d_tokens.contents, saved.data() + lpos, (size_t)ln * sizeof(int32_t));
            impl_->run_forward_single_slot(cfg, (uint32_t)ln, (uint32_t)lpos, (uint32_t)slot_id,
                                           false, llast, false);
            lpos += ln;
        }
        return saved.empty() ? 0 : reinterpret_cast<const int32_t*>(impl_->d_out_ids.contents)[0];
    };
    if (!pp_comm || pp_comm->is_failed_over()) {
        return replay_local_greedy();
    }
    reset_cache_kv_only(slot_id);
    (void)pp_comm->send_reset_slot(slot_id, ++pp_req_seq);
    int rpos = 0;
    int32_t tok = 0;
    while (rpos < (int)saved.size()) {
        const int rn = std::min(max_batch_tokens, (int)saved.size() - rpos);
        std::memcpy(impl_->d_tokens.contents, saved.data() + rpos, (size_t)rn * sizeof(int32_t));
        impl_->run_forward_single_slot(cfg, (uint32_t)rn, (uint32_t)rpos, (uint32_t)slot_id,
                                       false, false, false, 0u, pp_layer_start, pp_layer_end, true, false);
        const auto* act_ptr = reinterpret_cast<const uint16_t*>(impl_->d_hidden.contents);
        PpTokenReturnMsg tr{};
        if (!pp_comm->send_activations(++pp_req_seq, slot_id, rpos, rn, 0u, act_ptr) ||
            !pp_comm->recv_token_return(tr)) {
            if (pp_fallback_head_after_replay_failure(slot_id)) {
                return replay_local_greedy();
            }
            throw std::runtime_error("PP slot greedy replay failed after rebalance");
        }
        tok = tr.token_id;
        rpos += rn;
    }
    return tok;
}

void MuseGlimmerModel::pp_replay_slot_pipeline_logits(int slot_id, std::vector<float>& h_logits) {
    if (slot_id < 0 || slot_id >= (int)pp_slot_history.size()) return;
    pp_slot_needs_replay[(size_t)slot_id] = false;
    const auto& saved = pp_slot_history[(size_t)slot_id];
    auto replay_local_logits = [&]() {
        reset_cache_kv_only(slot_id);
        int lpos = 0;
        while (lpos < (int)saved.size()) {
            const int ln = std::min(max_batch_tokens, (int)saved.size() - lpos);
            std::memcpy(impl_->d_tokens.contents, saved.data() + lpos, (size_t)ln * sizeof(int32_t));
            impl_->run_forward_single_slot(cfg, (uint32_t)ln, (uint32_t)lpos, (uint32_t)slot_id,
                                           false, false, false);
            lpos += ln;
        }
        h_logits.resize((size_t)cfg.vocab_size);
        std::memcpy(h_logits.data(), impl_->d_logits_f32.contents, (size_t)cfg.vocab_size * sizeof(float));
    };
    if (!pp_comm || pp_comm->is_failed_over()) {
        replay_local_logits();
        return;
    }
    reset_cache_kv_only(slot_id);
    (void)pp_comm->send_reset_slot(slot_id, ++pp_req_seq);
    int rpos = 0;
    while (rpos < (int)saved.size()) {
        const int rn = std::min(max_batch_tokens, (int)saved.size() - rpos);
        const bool is_last = (rpos + rn >= (int)saved.size());
        std::memcpy(impl_->d_tokens.contents, saved.data() + rpos, (size_t)rn * sizeof(int32_t));
        impl_->run_forward_single_slot(cfg, (uint32_t)rn, (uint32_t)rpos, (uint32_t)slot_id,
                                       false, false, false, 0u, pp_layer_start, pp_layer_end, true, false);
        const auto* act_ptr = reinterpret_cast<const uint16_t*>(impl_->d_hidden.contents);
        const uint32_t flags = is_last ? kPpActFlagWantLogits : 0u;
        bool ok = pp_comm->send_activations(++pp_req_seq, slot_id, rpos, rn, flags, act_ptr);
        if (ok) {
            if (is_last) {
                PpLogitsReturnHeader lh{};
                ok = pp_comm->recv_logits_return(lh, h_logits);
            } else {
                PpTokenReturnMsg tr{};
                ok = pp_comm->recv_token_return(tr);
            }
        }
        if (!ok) {
            if (pp_fallback_head_after_replay_failure(slot_id)) {
                replay_local_logits();
                return;
            }
            throw std::runtime_error("PP slot logits replay failed after rebalance");
        }
        rpos += rn;
    }
}

int32_t MuseGlimmerModel::pp_replay_slot_pipeline_sampled(int slot_id, const PpSamplingParams& sp) {
    if (slot_id < 0 || slot_id >= (int)pp_slot_history.size()) return 0;
    pp_slot_needs_replay[(size_t)slot_id] = false;
    const auto& saved = pp_slot_history[(size_t)slot_id];
    auto replay_local_sampled = [&]() -> int32_t {
        reset_cache_kv_only(slot_id);
        int lpos = 0;
        while (lpos < (int)saved.size()) {
            const int ln = std::min(max_batch_tokens, (int)saved.size() - lpos);
            std::memcpy(impl_->d_tokens.contents, saved.data() + lpos, (size_t)ln * sizeof(int32_t));
            impl_->run_forward_single_slot(cfg, (uint32_t)ln, (uint32_t)lpos, (uint32_t)slot_id,
                                           false, false, false);
            lpos += ln;
        }
        if (saved.empty()) return 0;
        const auto* lp = reinterpret_cast<const float*>(impl_->d_logits_f32.contents);
        return pp_sample_token(lp, cfg.vocab_size, sp, cfg.final_logit_softcapping);
    };
    if (!pp_comm || pp_comm->is_failed_over()) {
        return replay_local_sampled();
    }
    reset_cache_kv_only(slot_id);
    (void)pp_comm->send_reset_slot(slot_id, ++pp_req_seq);
    int rpos = 0;
    int32_t tok = 0;
    while (rpos < (int)saved.size()) {
        const int rn = std::min(max_batch_tokens, (int)saved.size() - rpos);
        const bool is_last = (rpos + rn >= (int)saved.size());
        std::memcpy(impl_->d_tokens.contents, saved.data() + rpos, (size_t)rn * sizeof(int32_t));
        impl_->run_forward_single_slot(cfg, (uint32_t)rn, (uint32_t)rpos, (uint32_t)slot_id,
                                       false, false, false, 0u, pp_layer_start, pp_layer_end, true, false);
        const auto* act_ptr = reinterpret_cast<const uint16_t*>(impl_->d_hidden.contents);
        const uint32_t flags = is_last ? kPpActFlagTailSample : 0u;
        PpTokenReturnMsg tr{};
        if (!pp_comm->send_activations(++pp_req_seq, slot_id, rpos, rn, flags, act_ptr, is_last ? &sp : nullptr) ||
            !pp_comm->recv_token_return(tr)) {
            if (pp_fallback_head_after_replay_failure(slot_id)) {
                return replay_local_sampled();
            }
            throw std::runtime_error("PP slot sampled replay failed after rebalance");
        }
        tok = tr.token_id;
        rpos += rn;
    }
    return tok;
}

int32_t MuseGlimmerModel::forward_and_greedy(const int32_t* h_tokens, int T, int start_pos, int slot_id) {
    if (T <= 0) return 0;
    record_ngram_tokens(slot_id, start_pos, h_tokens, T);
    pp_replay_slot_if_needed(slot_id, start_pos);
    if (pp_comm && pp_cfg.role == PpRole::Head && !pp_comm->is_failed_over()) {
        if (impl_->df2_loaded && slot_id >= 0 && slot_id < max_slots) {
            impl_->df2_precommitted_len[(size_t)slot_id] = 0;
        }
        const std::vector<uint16_t>* tap_req = impl_->df2_loaded ? &impl_->df2_tap_layers_0based : nullptr;
        int pos = start_pos;
        int offset = 0;
        int32_t tok = 0;
        while (offset < T) {
            const int n = std::min(max_batch_tokens, T - offset);
            const bool is_last = (offset + n >= T);
            pp_record_slot_tokens(slot_id, pos, h_tokens + offset, n);
            std::memcpy(impl_->d_tokens.contents, h_tokens + offset, (size_t)n * sizeof(int32_t));
            impl_->run_forward_single_slot(cfg, (uint32_t)n, (uint32_t)pos, (uint32_t)slot_id,
                                           false, false, false, 0u, pp_layer_start, pp_layer_end, true, false);
            const auto* act_ptr = reinterpret_cast<const uint16_t*>(impl_->d_hidden.contents);
            PpTokenReturnMsg tr{};
            PpTapBundle remote_taps{};
            if (!pp_comm->send_activations(++pp_req_seq, slot_id, pos, n, 0u, act_ptr, nullptr, tap_req) ||
                !pp_comm->recv_token_return(tr, nullptr, tap_req ? &remote_taps : nullptr)) {
                PpDownstreamFailedHeader df{};
                const bool got_df = pp_comm->wait_for_downstream_failed(df);
                const uint32_t dead_rank = got_df ? df.failed_stage_rank : 1u;
                const bool truncate_beyond = got_df && (df.surviving_stages <= df.failed_stage_rank);
                if (try_pp_rebalance_on_head(dead_rank, truncate_beyond)) {
                    if (!pp_comm->is_failed_over()) {
                        tok = pp_replay_slot_pipeline_greedy(slot_id);
                        pos += n;
                        offset += n;
                        if (pp_comm->is_failed_over()) {
                            while (offset < T) {
                                const int rn = std::min(max_batch_tokens, T - offset);
                                const bool rlast = (offset + rn >= T);
                                std::memcpy(impl_->d_tokens.contents, h_tokens + offset, (size_t)rn * sizeof(int32_t));
                                impl_->run_forward_single_slot(cfg, (uint32_t)rn, (uint32_t)pos, (uint32_t)slot_id,
                                                               false, rlast, false);
                                pos += rn;
                                offset += rn;
                                if (rlast) {
                                    tok = reinterpret_cast<const int32_t*>(impl_->d_out_ids.contents)[0];
                                }
                            }
                            return tok;
                        }
                        continue;
                    }
                    pp_slot_needs_replay[(size_t)slot_id] = false;
                    const auto& saved = pp_slot_history[(size_t)slot_id];
                    int rpos = 0;
                    while (rpos < (int)saved.size()) {
                        const int rn = std::min(max_batch_tokens, (int)saved.size() - rpos);
                        const bool rlast = (rpos + rn >= (int)saved.size()) && (offset + n >= T);
                        std::memcpy(impl_->d_tokens.contents, saved.data() + rpos, (size_t)rn * sizeof(int32_t));
                        impl_->run_forward_single_slot(cfg, (uint32_t)rn, (uint32_t)rpos, (uint32_t)slot_id,
                                                       false, rlast, false);
                        rpos += rn;
                    }
                    pos += n;
                    offset += n;
                    while (offset < T) {
                        const int rn = std::min(max_batch_tokens, T - offset);
                        const bool rlast = (offset + rn >= T);
                        std::memcpy(impl_->d_tokens.contents, h_tokens + offset, (size_t)rn * sizeof(int32_t));
                        impl_->run_forward_single_slot(cfg, (uint32_t)rn, (uint32_t)pos, (uint32_t)slot_id,
                                                       false, rlast, false);
                        pos += rn;
                        offset += rn;
                    }
                    return reinterpret_cast<const int32_t*>(impl_->d_out_ids.contents)[0];
                }
                if (pp_cfg.local_fallback) {
                    fprintf(stderr, "[warpgrid-pp] downstream peer failed; switching head to local fallback\n");
                    pp_comm->mark_failed_over();
                    for (int s = 0; s < (int)pp_slot_history.size(); ++s) {
                        if (s != slot_id && !pp_slot_history[(size_t)s].empty()) pp_slot_needs_replay[(size_t)s] = true;
                    }
                    if (pos == 0 && pp_layer_end + 1 < cfg.num_hidden_layers) {
                        const bool is_last = (offset + n >= T);
                        impl_->run_forward_single_slot(cfg, (uint32_t)n, 0u, (uint32_t)slot_id,
                                                       false, is_last, false, 0u,
                                                       pp_layer_end + 1, cfg.num_hidden_layers - 1, false, true);
                        pos += n;
                        offset += n;
                    } else {
                        std::vector<int32_t> saved = pp_slot_history[(size_t)slot_id];
                        reset_cache(slot_id);
                        int rpos = 0;
                        while (rpos < (int)saved.size()) {
                            const int rn = std::min(max_batch_tokens, (int)saved.size() - rpos);
                            const bool rlast = (rpos + rn >= (int)saved.size()) && (offset + n >= T);
                            std::memcpy(impl_->d_tokens.contents, saved.data() + rpos, (size_t)rn * sizeof(int32_t));
                            impl_->run_forward_single_slot(cfg, (uint32_t)rn, (uint32_t)rpos, (uint32_t)slot_id,
                                                           false, rlast, false);
                            rpos += rn;
                        }
                        pos += n;
                        offset += n;
                    }
                    while (offset < T) {
                        const int rn = std::min(max_batch_tokens, T - offset);
                        const bool rlast = (offset + rn >= T);
                        std::memcpy(impl_->d_tokens.contents, h_tokens + offset, (size_t)rn * sizeof(int32_t));
                        impl_->run_forward_single_slot(cfg, (uint32_t)rn, (uint32_t)pos, (uint32_t)slot_id,
                                                       false, rlast, false);
                        pos += rn;
                        offset += rn;
                    }
                    return reinterpret_cast<const int32_t*>(impl_->d_out_ids.contents)[0];
                }
                throw std::runtime_error("PP downstream activation handoff failed");
            }
            if (tap_req) {
                impl_->scatter_remote_taps(remote_taps, 0u, (uint32_t)cfg.hidden_size);
                if (!is_last && slot_id >= 0 && slot_id < max_slots) {
                    commit_dspark_context(n, pos, slot_id, 0);
                    impl_->df2_precommitted_len[(size_t)slot_id] += n;
                }
            }
            tok = tr.token_id;
            pos += n;
            offset += n;
        }
        return tok;
    }
    if (impl_->df2_loaded && slot_id >= 0 && slot_id < max_slots) {
        impl_->df2_precommitted_len[(size_t)slot_id] = 0;
    }
    int pos = start_pos;
    int offset = 0;
    while (offset < T) {
        const int n = std::min(max_batch_tokens, T - offset);
        const bool is_last = (offset + n >= T);
        std::memcpy(impl_->d_tokens.contents, h_tokens + offset, (size_t)n * sizeof(int32_t));
        impl_->run_forward_single_slot(cfg, (uint32_t)n, (uint32_t)pos, (uint32_t)slot_id,
                                       false, is_last, profile_stages);
        if (impl_->df2_loaded && !is_last && slot_id >= 0 && slot_id < max_slots) {
            commit_dspark_context(n, pos, slot_id, 0);
            impl_->df2_precommitted_len[(size_t)slot_id] += n;
        }
        pos += n;
        offset += n;
    }
    return reinterpret_cast<const int32_t*>(impl_->d_out_ids.contents)[0];
}

void MuseGlimmerModel::forward_logits(
    const int32_t* h_tokens, int T, int start_pos, std::vector<float>& h_logits, int slot_id) {
    if (T <= 0) return;
    record_ngram_tokens(slot_id, start_pos, h_tokens, T);
    pp_replay_slot_if_needed(slot_id, start_pos);
    if (pp_comm && pp_cfg.role == PpRole::Head && !pp_comm->is_failed_over()) {
        if (impl_->df2_loaded && slot_id >= 0 && slot_id < max_slots) {
            impl_->df2_precommitted_len[(size_t)slot_id] = 0;
        }
        const std::vector<uint16_t>* tap_req = impl_->df2_loaded ? &impl_->df2_tap_layers_0based : nullptr;
        int pos = start_pos;
        int offset = 0;
        while (offset < T) {
            const int n = std::min(max_batch_tokens, T - offset);
            const bool is_last = (offset + n >= T);
            pp_record_slot_tokens(slot_id, pos, h_tokens + offset, n);
            std::memcpy(impl_->d_tokens.contents, h_tokens + offset, (size_t)n * sizeof(int32_t));
            impl_->run_forward_single_slot(cfg, (uint32_t)n, (uint32_t)pos, (uint32_t)slot_id,
                                           false, false, false, 0u, pp_layer_start, pp_layer_end, true, false);
            const auto* act_ptr = reinterpret_cast<const uint16_t*>(impl_->d_hidden.contents);
            const uint32_t flags = is_last ? kPpActFlagWantLogits : 0u;
            PpTapBundle remote_taps{};
            bool ok = pp_comm->send_activations(++pp_req_seq, slot_id, pos, n, flags, act_ptr, nullptr, tap_req);
            if (ok) {
                if (is_last) {
                    PpLogitsReturnHeader lh{};
                    ok = pp_comm->recv_logits_return(lh, h_logits, tap_req ? &remote_taps : nullptr);
                } else {
                    PpTokenReturnMsg tr{};
                    ok = pp_comm->recv_token_return(tr, nullptr, tap_req ? &remote_taps : nullptr);
                }
            }
            if (!ok) {
                PpDownstreamFailedHeader df{};
                const bool got_df = pp_comm->wait_for_downstream_failed(df);
                const uint32_t dead_rank = got_df ? df.failed_stage_rank : 1u;
                const bool truncate_beyond = got_df && (df.surviving_stages <= df.failed_stage_rank);
                if (try_pp_rebalance_on_head(dead_rank, truncate_beyond)) {
                    if (!pp_comm->is_failed_over()) {
                        if (is_last) {
                            pp_replay_slot_pipeline_logits(slot_id, h_logits);
                            return;
                        }
                        (void)pp_replay_slot_pipeline_greedy(slot_id);
                        pos += n;
                        offset += n;
                        if (pp_comm->is_failed_over()) {
                            while (offset < T) {
                                const int rn = std::min(max_batch_tokens, T - offset);
                                std::memcpy(impl_->d_tokens.contents, h_tokens + offset, (size_t)rn * sizeof(int32_t));
                                impl_->run_forward_single_slot(cfg, (uint32_t)rn, (uint32_t)pos, (uint32_t)slot_id,
                                                               false, false, false);
                                pos += rn;
                                offset += rn;
                            }
                            h_logits.resize((size_t)cfg.vocab_size);
                            std::memcpy(h_logits.data(), impl_->d_logits_f32.contents, (size_t)cfg.vocab_size * sizeof(float));
                            return;
                        }
                        continue;
                    }
                    pp_slot_needs_replay[(size_t)slot_id] = false;
                    const auto& saved = pp_slot_history[(size_t)slot_id];
                    int rpos = 0;
                    while (rpos < (int)saved.size()) {
                        const int rn = std::min(max_batch_tokens, (int)saved.size() - rpos);
                        std::memcpy(impl_->d_tokens.contents, saved.data() + rpos, (size_t)rn * sizeof(int32_t));
                        impl_->run_forward_single_slot(cfg, (uint32_t)rn, (uint32_t)rpos, (uint32_t)slot_id,
                                                       false, false, false);
                        rpos += rn;
                    }
                    pos += n;
                    offset += n;
                    while (offset < T) {
                        const int rn = std::min(max_batch_tokens, T - offset);
                        std::memcpy(impl_->d_tokens.contents, h_tokens + offset, (size_t)rn * sizeof(int32_t));
                        impl_->run_forward_single_slot(cfg, (uint32_t)rn, (uint32_t)pos, (uint32_t)slot_id,
                                                       false, false, false);
                        pos += rn;
                        offset += rn;
                    }
                    h_logits.resize((size_t)cfg.vocab_size);
                    std::memcpy(h_logits.data(), impl_->d_logits_f32.contents, (size_t)cfg.vocab_size * sizeof(float));
                    return;
                }
                if (pp_cfg.local_fallback) {
                    fprintf(stderr, "[warpgrid-pp] downstream peer failed; switching head to local fallback\n");
                    pp_comm->mark_failed_over();
                    for (int s = 0; s < (int)pp_slot_history.size(); ++s) {
                        if (s != slot_id && !pp_slot_history[(size_t)s].empty()) pp_slot_needs_replay[(size_t)s] = true;
                    }
                    if (pos == 0 && pp_layer_end + 1 < cfg.num_hidden_layers) {
                        impl_->run_forward_single_slot(cfg, (uint32_t)n, 0u, (uint32_t)slot_id,
                                                       false, false, false, 0u,
                                                       pp_layer_end + 1, cfg.num_hidden_layers - 1, false, true);
                        pos += n;
                        offset += n;
                    } else {
                        std::vector<int32_t> saved = pp_slot_history[(size_t)slot_id];
                        reset_cache(slot_id);
                        int rpos = 0;
                        while (rpos < (int)saved.size()) {
                            const int rn = std::min(max_batch_tokens, (int)saved.size() - rpos);
                            std::memcpy(impl_->d_tokens.contents, saved.data() + rpos, (size_t)rn * sizeof(int32_t));
                            impl_->run_forward_single_slot(cfg, (uint32_t)rn, (uint32_t)rpos, (uint32_t)slot_id,
                                                           false, false, false);
                            rpos += rn;
                        }
                        pos += n;
                        offset += n;
                    }
                    while (offset < T) {
                        const int rn = std::min(max_batch_tokens, T - offset);
                        std::memcpy(impl_->d_tokens.contents, h_tokens + offset, (size_t)rn * sizeof(int32_t));
                        impl_->run_forward_single_slot(cfg, (uint32_t)rn, (uint32_t)pos, (uint32_t)slot_id,
                                                       false, false, false);
                        pos += rn;
                        offset += rn;
                    }
                    h_logits.resize((size_t)cfg.vocab_size);
                    std::memcpy(h_logits.data(), impl_->d_logits_f32.contents, (size_t)cfg.vocab_size * sizeof(float));
                    return;
                }
                throw std::runtime_error("PP downstream logits handoff failed");
            }
            if (tap_req) {
                impl_->scatter_remote_taps(remote_taps, 0u, (uint32_t)cfg.hidden_size);
                if (!is_last && slot_id >= 0 && slot_id < max_slots) {
                    commit_dspark_context(n, pos, slot_id, 0);
                    impl_->df2_precommitted_len[(size_t)slot_id] += n;
                }
            }
            pos += n;
            offset += n;
        }
        return;
    }
    if (impl_->df2_loaded && slot_id >= 0 && slot_id < max_slots) {
        impl_->df2_precommitted_len[(size_t)slot_id] = 0;
    }
    int pos = start_pos;
    int offset = 0;
    while (offset < T) {
        const int n = std::min(max_batch_tokens, T - offset);
        const bool is_last = (offset + n >= T);
        std::memcpy(impl_->d_tokens.contents, h_tokens + offset, (size_t)n * sizeof(int32_t));
        impl_->run_forward_single_slot(cfg, (uint32_t)n, (uint32_t)pos, (uint32_t)slot_id,
                                       false, false, profile_stages);
        if (impl_->df2_loaded && !is_last && slot_id >= 0 && slot_id < max_slots) {
            commit_dspark_context(n, pos, slot_id, 0);
            impl_->df2_precommitted_len[(size_t)slot_id] += n;
        }
        pos += n;
        offset += n;
    }
    h_logits.resize((size_t)cfg.vocab_size);
    std::memcpy(h_logits.data(), impl_->d_logits_f32.contents, (size_t)cfg.vocab_size * sizeof(float));
}

int32_t MuseGlimmerModel::forward_and_sample(
    const int32_t* h_tokens, int T, int start_pos,
    float temp, float top_p, int top_k, float min_p,
    std::mt19937& rng, int slot_id) {
    PpSamplingParams sp{};
    sp.temp = temp;
    sp.top_p = top_p;
    sp.min_p = min_p;
    sp.top_k = top_k;
    sp.seed = draw_pp_step_seed(rng);
    return forward_and_sample_with_params(h_tokens, T, start_pos, sp, slot_id);
}

int32_t MuseGlimmerModel::forward_and_sample_with_params(
    const int32_t* h_tokens, int T, int start_pos,
    const PpSamplingParams& sp, int slot_id) {
    if (T <= 0) return 0;
    pp_replay_slot_if_needed(slot_id, start_pos);
    if (pp_comm && pp_cfg.role == PpRole::Head && !pp_comm->is_failed_over()) {
        record_ngram_tokens(slot_id, start_pos, h_tokens, T);
        if (impl_->df2_loaded && slot_id >= 0 && slot_id < max_slots) {
            impl_->df2_precommitted_len[(size_t)slot_id] = 0;
        }
        const std::vector<uint16_t>* tap_req = impl_->df2_loaded ? &impl_->df2_tap_layers_0based : nullptr;
        int pos = start_pos;
        int offset = 0;
        int32_t tok = 0;
        while (offset < T) {
            const int n = std::min(max_batch_tokens, T - offset);
            const bool is_last = (offset + n >= T);
            pp_record_slot_tokens(slot_id, pos, h_tokens + offset, n);
            std::memcpy(impl_->d_tokens.contents, h_tokens + offset, (size_t)n * sizeof(int32_t));
            impl_->run_forward_single_slot(cfg, (uint32_t)n, (uint32_t)pos, (uint32_t)slot_id,
                                           false, false, false, 0u, pp_layer_start, pp_layer_end, true, false);
            const auto* act_ptr = reinterpret_cast<const uint16_t*>(impl_->d_hidden.contents);
            const uint32_t flags = is_last ? kPpActFlagTailSample : 0u;
            PpTokenReturnMsg tr{};
            PpTapBundle remote_taps{};
            bool ok = pp_comm->send_activations(++pp_req_seq, slot_id, pos, n, flags, act_ptr, is_last ? &sp : nullptr, tap_req) &&
                      pp_comm->recv_token_return(tr, nullptr, tap_req ? &remote_taps : nullptr);
            if (!ok) {
                PpDownstreamFailedHeader df{};
                const bool got_df = pp_comm->wait_for_downstream_failed(df);
                const uint32_t dead_rank = got_df ? df.failed_stage_rank : 1u;
                const bool truncate_beyond = got_df && (df.surviving_stages <= df.failed_stage_rank);
                if (try_pp_rebalance_on_head(dead_rank, truncate_beyond)) {
                    if (!pp_comm->is_failed_over()) {
                        if (is_last) {
                            return pp_replay_slot_pipeline_sampled(slot_id, sp);
                        }
                        (void)pp_replay_slot_pipeline_greedy(slot_id);
                        pos += n;
                        offset += n;
                        if (pp_comm->is_failed_over()) {
                            while (offset < T) {
                                const int rn = std::min(max_batch_tokens, T - offset);
                                std::memcpy(impl_->d_tokens.contents, h_tokens + offset, (size_t)rn * sizeof(int32_t));
                                impl_->run_forward_single_slot(cfg, (uint32_t)rn, (uint32_t)pos, (uint32_t)slot_id,
                                                               false, false, false);
                                pos += rn;
                                offset += rn;
                            }
                            const auto* lp = reinterpret_cast<const float*>(impl_->d_logits_f32.contents);
                            return pp_sample_token(lp, cfg.vocab_size, sp, cfg.final_logit_softcapping);
                        }
                        continue;
                    }
                    pp_slot_needs_replay[(size_t)slot_id] = false;
                    const auto& saved = pp_slot_history[(size_t)slot_id];
                    int rpos = 0;
                    while (rpos < (int)saved.size()) {
                        const int rn = std::min(max_batch_tokens, (int)saved.size() - rpos);
                        std::memcpy(impl_->d_tokens.contents, saved.data() + rpos, (size_t)rn * sizeof(int32_t));
                        impl_->run_forward_single_slot(cfg, (uint32_t)rn, (uint32_t)rpos, (uint32_t)slot_id,
                                                       false, false, false);
                        rpos += rn;
                    }
                    pos += n;
                    offset += n;
                    while (offset < T) {
                        const int rn = std::min(max_batch_tokens, T - offset);
                        std::memcpy(impl_->d_tokens.contents, h_tokens + offset, (size_t)rn * sizeof(int32_t));
                        impl_->run_forward_single_slot(cfg, (uint32_t)rn, (uint32_t)pos, (uint32_t)slot_id,
                                                       false, false, false);
                        pos += rn;
                        offset += rn;
                    }
                    const auto* lp = reinterpret_cast<const float*>(impl_->d_logits_f32.contents);
                    return pp_sample_token(lp, cfg.vocab_size, sp, cfg.final_logit_softcapping);
                }
                if (pp_cfg.local_fallback) {
                    fprintf(stderr, "[warpgrid-pp] downstream peer failed; switching head to local fallback\n");
                    pp_comm->mark_failed_over();
                    for (int s = 0; s < (int)pp_slot_history.size(); ++s) {
                        if (s != slot_id && !pp_slot_history[(size_t)s].empty()) pp_slot_needs_replay[(size_t)s] = true;
                    }
                    if (pos == 0 && pp_layer_end + 1 < cfg.num_hidden_layers) {
                        impl_->run_forward_single_slot(cfg, (uint32_t)n, 0u, (uint32_t)slot_id,
                                                       false, false, false, 0u,
                                                       pp_layer_end + 1, cfg.num_hidden_layers - 1, false, true);
                        pos += n;
                        offset += n;
                    } else {
                        std::vector<int32_t> saved = pp_slot_history[(size_t)slot_id];
                        reset_cache(slot_id);
                        int rpos = 0;
                        while (rpos < (int)saved.size()) {
                            const int rn = std::min(max_batch_tokens, (int)saved.size() - rpos);
                            std::memcpy(impl_->d_tokens.contents, saved.data() + rpos, (size_t)rn * sizeof(int32_t));
                            impl_->run_forward_single_slot(cfg, (uint32_t)rn, (uint32_t)rpos, (uint32_t)slot_id,
                                                           false, false, false);
                            rpos += rn;
                        }
                        pos += n;
                        offset += n;
                    }
                    while (offset < T) {
                        const int rn = std::min(max_batch_tokens, T - offset);
                        std::memcpy(impl_->d_tokens.contents, h_tokens + offset, (size_t)rn * sizeof(int32_t));
                        impl_->run_forward_single_slot(cfg, (uint32_t)rn, (uint32_t)pos, (uint32_t)slot_id,
                                                       false, false, false);
                        pos += rn;
                        offset += rn;
                    }
                    const auto* lp = reinterpret_cast<const float*>(impl_->d_logits_f32.contents);
                    return pp_sample_token(lp, cfg.vocab_size, sp, cfg.final_logit_softcapping);
                }
                throw std::runtime_error("PP downstream tail-sample handoff failed");
            }
            if (tap_req) {
                impl_->scatter_remote_taps(remote_taps, 0u, (uint32_t)cfg.hidden_size);
                if (!is_last && slot_id >= 0 && slot_id < max_slots) {
                    commit_dspark_context(n, pos, slot_id, 0);
                    impl_->df2_precommitted_len[(size_t)slot_id] += n;
                }
            }
            tok = tr.token_id;
            pos += n;
            offset += n;
        }
        return tok;
    }
    std::vector<float> logits;
    forward_logits(h_tokens, T, start_pos, logits, slot_id);
    return pp_sample_token(logits.data(), cfg.vocab_size, sp, cfg.final_logit_softcapping);
}

void MuseGlimmerModel::forward_batch_decode_greedy(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
    int B, int32_t* h_out_tokens) {
    if (B <= 0) return;
    if (B == 1 || impl_->kvqsa_loaded || impl_->bsa_loaded) {
        for (int b = 0; b < B; ++b) {
            h_out_tokens[b] = forward_and_greedy(&h_tokens[b], 1, h_positions[b], h_slots[b]);
        }
        return;
    }
    if (pp_comm && pp_cfg.role == PpRole::Head) {
        const bool was_failed_over = pp_comm->is_failed_over();
        for (int b = 0; b < B; ++b) {
            pp_replay_slot_if_needed(h_slots[b], h_positions[b]);
        }
        if (!was_failed_over && pp_comm->is_failed_over()) {
            for (int b = 0; b < B; ++b) {
                pp_replay_slot_if_needed(h_slots[b], h_positions[b]);
            }
        }
    }
    if (pp_comm && pp_cfg.role == PpRole::Head && !pp_comm->is_failed_over()) {
        if (B > max_slots || B > kPpMaxBatchSize) {
            for (int b = 0; b < B; ++b) {
                h_out_tokens[b] = forward_and_greedy(h_tokens + b, 1, h_positions[b], h_slots[b]);
            }
            return;
        }
        for (int b = 0; b < B; ++b) {
            record_ngram_tokens(h_slots[b], h_positions[b], h_tokens + b, 1);
            pp_record_slot_tokens(h_slots[b], h_positions[b], h_tokens + b, 1);
        }
        const std::vector<uint16_t>* tap_req = impl_->df2_loaded ? &impl_->df2_tap_layers_0based : nullptr;
        const int req_mb = pp_wan_cfg.effective_microbatches(B, true, pp_comm->is_failed_over());
        const auto mb_plan = plan_pp_microbatches(B, req_mb, true);
        bool ok = false;
        if (mb_plan.num_microbatches == 2) {
            std::vector<uint16_t> mb_act[2];
            uint64_t mb_seq[2] = {0, 0};
            ok = execute_pp_microbatch_pipeline(
                mb_plan,
                [&](int mb_idx, const PpMicrobatchSlice& sl) -> bool {
                    std::memcpy(impl_->d_tokens.contents, h_tokens + sl.offset, (size_t)sl.count * sizeof(int32_t));
                    std::memcpy(impl_->d_slots.contents, h_slots + sl.offset, (size_t)sl.count * sizeof(int32_t));
                    std::memcpy(impl_->d_positions.contents, h_positions + sl.offset, (size_t)sl.count * sizeof(int32_t));
                    impl_->run_forward_batch_decode(cfg, (uint32_t)sl.count, false, pp_layer_start, pp_layer_end, true, false, (uint32_t)sl.offset);
                    const size_t elems = (size_t)sl.count * (size_t)cfg.hidden_size;
                    mb_act[mb_idx].resize(elems);
                    std::memcpy(mb_act[mb_idx].data(), impl_->d_hidden.contents, elems * sizeof(uint16_t));
                    return true;
                },
                [&](int mb_idx, const PpMicrobatchSlice& sl) -> bool {
                    mb_seq[mb_idx] = ++pp_req_seq;
                    return pp_comm->send_batch_activations(
                        mb_seq[mb_idx], sl.count, h_slots + sl.offset, h_positions + sl.offset,
                        0u, mb_act[mb_idx].data(), nullptr, tap_req);
                },
                [&](int mb_idx, const PpMicrobatchSlice& sl) -> bool {
                    PpBatchTokenReturnHeader th{};
                    std::vector<int32_t> toks;
                    PpTapBundle remote_taps{};
                    if (!pp_comm->recv_batch_token_return(th, toks, tap_req ? &remote_taps : nullptr) ||
                        th.req_seq != mb_seq[mb_idx] || th.batch_size != sl.count ||
                        (int)toks.size() != sl.count) {
                        return false;
                    }
                    if (tap_req) impl_->scatter_remote_taps(remote_taps, (uint32_t)sl.offset, (uint32_t)cfg.hidden_size);
                    std::memcpy(h_out_tokens + sl.offset, toks.data(), (size_t)sl.count * sizeof(int32_t));
                    return true;
                },
                &pp_wan_telemetry);
            if (ok) return;
        } else {
            std::memcpy(impl_->d_tokens.contents, h_tokens, (size_t)B * sizeof(int32_t));
            std::memcpy(impl_->d_slots.contents, h_slots, (size_t)B * sizeof(int32_t));
            std::memcpy(impl_->d_positions.contents, h_positions, (size_t)B * sizeof(int32_t));
            impl_->run_forward_batch_decode(cfg, (uint32_t)B, false, pp_layer_start, pp_layer_end, true, false);
            const auto* act_ptr = reinterpret_cast<const uint16_t*>(impl_->d_hidden.contents);
            PpBatchTokenReturnHeader th{};
            std::vector<int32_t> toks;
            PpTapBundle remote_taps{};
            ok = pp_comm->send_batch_activations(++pp_req_seq, B, h_slots, h_positions, 0u, act_ptr, nullptr, tap_req) &&
                 pp_comm->recv_batch_token_return(th, toks, tap_req ? &remote_taps : nullptr) &&
                 th.batch_size == B && (int)toks.size() == B;
            if (ok) {
                if (tap_req) impl_->scatter_remote_taps(remote_taps, 0u, (uint32_t)cfg.hidden_size);
                std::memcpy(h_out_tokens, toks.data(), (size_t)B * sizeof(int32_t));
                return;
            }
        }
        PpDownstreamFailedHeader df{};
        const bool got_df = pp_comm->wait_for_downstream_failed(df);
        const uint32_t dead_rank = got_df ? df.failed_stage_rank : 1u;
        const bool truncate_beyond = got_df && (df.surviving_stages <= df.failed_stage_rank);
        if (try_pp_rebalance_on_head(dead_rank, truncate_beyond)) {
            if (!pp_comm->is_failed_over()) {
                for (int b = 0; b < B; ++b) {
                    h_out_tokens[b] = pp_replay_slot_pipeline_greedy(h_slots[b]);
                }
                return;
            }
            for (int b = 0; b < B; ++b) {
                const int sid = h_slots[b];
                pp_slot_needs_replay[(size_t)sid] = false;
                const auto& saved = pp_slot_history[(size_t)sid];
                int rpos = 0;
                while (rpos < (int)saved.size()) {
                    const int rn = std::min(max_batch_tokens, (int)saved.size() - rpos);
                    const bool rlast = (rpos + rn >= (int)saved.size());
                    std::memcpy(impl_->d_tokens.contents, saved.data() + rpos, (size_t)rn * sizeof(int32_t));
                    impl_->run_forward_single_slot(cfg, (uint32_t)rn, (uint32_t)rpos, (uint32_t)sid,
                                                   false, rlast, false);
                    rpos += rn;
                }
                h_out_tokens[b] = reinterpret_cast<const int32_t*>(impl_->d_out_ids.contents)[0];
            }
            return;
        }
        if (pp_cfg.local_fallback) {
            fprintf(stderr, "[warpgrid-pp] downstream peer failed during batched decode; switching head to local fallback\n");
            pp_comm->mark_failed_over();
            std::vector<bool> in_batch(pp_slot_history.size(), false);
            bool all_pos_zero = (mb_plan.num_microbatches == 1) && (pp_layer_end + 1 < cfg.num_hidden_layers);
            for (int b = 0; b < B; ++b) {
                if (h_slots[b] >= 0 && h_slots[b] < (int)in_batch.size()) in_batch[(size_t)h_slots[b]] = true;
                if (h_positions[b] != 0) all_pos_zero = false;
            }
            for (int s = 0; s < (int)pp_slot_history.size(); ++s) {
                pp_slot_needs_replay[(size_t)s] = (!in_batch[(size_t)s] && !pp_slot_history[(size_t)s].empty());
            }
            if (all_pos_zero) {
                impl_->run_forward_batch_decode(cfg, (uint32_t)B, true,
                                                pp_layer_end + 1, cfg.num_hidden_layers - 1, false, true);
                std::memcpy(h_out_tokens, impl_->d_out_ids.contents, (size_t)B * sizeof(int32_t));
                return;
            }
            for (int b = 0; b < B; ++b) {
                const int sid = h_slots[b];
                std::vector<int32_t> saved = pp_slot_history[(size_t)sid];
                reset_cache(sid);
                int rpos = 0;
                while (rpos < (int)saved.size()) {
                    const int rn = std::min(max_batch_tokens, (int)saved.size() - rpos);
                    const bool rlast = (rpos + rn >= (int)saved.size());
                    std::memcpy(impl_->d_tokens.contents, saved.data() + rpos, (size_t)rn * sizeof(int32_t));
                    impl_->run_forward_single_slot(cfg, (uint32_t)rn, (uint32_t)rpos, (uint32_t)sid,
                                                   false, rlast, false);
                    rpos += rn;
                }
                h_out_tokens[b] = reinterpret_cast<const int32_t*>(impl_->d_out_ids.contents)[0];
            }
            return;
        }
        throw std::runtime_error("PP downstream batched activation handoff failed");
    }
    if (spec_ngram) {
        for (int b = 0; b < B; ++b) {
            int sid = h_slots[b];
            if (sid >= 0 && sid < max_slots) {
                if (h_positions[b] == 0) {
                    impl_->slot_ngram_hist[(size_t)sid].clear();
                    impl_->slot_ngram_gate[(size_t)sid] = NgramGateState{};
                }
                impl_->slot_ngram_hist[(size_t)sid].push_back(h_tokens[b]);
            }
        }
    }
    std::memcpy(impl_->d_tokens.contents, h_tokens, (size_t)B * sizeof(int32_t));
    std::memcpy(impl_->d_slots.contents, h_slots, (size_t)B * sizeof(int32_t));
    std::memcpy(impl_->d_positions.contents, h_positions, (size_t)B * sizeof(int32_t));
    impl_->run_forward_batch_decode(cfg, (uint32_t)B, true, 0, -1, true, true, 0u, nullptr, profile_stages);
    std::memcpy(h_out_tokens, impl_->d_out_ids.contents, (size_t)B * sizeof(int32_t));
}

void MuseGlimmerModel::forward_batch_decode_logits(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
    int B, std::vector<float>& h_logits_flat) {
    if (B <= 0) return;
    if (B == 1) {
        forward_logits(h_tokens, 1, h_positions[0], h_logits_flat, h_slots[0]);
        return;
    }
    if (impl_->kvqsa_loaded || impl_->bsa_loaded) {
        const size_t V = (size_t)cfg.vocab_size;
        h_logits_flat.resize((size_t)B * V);
        std::vector<float> single_logits;
        for (int b = 0; b < B; ++b) {
            forward_logits(&h_tokens[b], 1, h_positions[b], single_logits, h_slots[b]);
            std::memcpy(h_logits_flat.data() + (size_t)b * V, single_logits.data(), V * sizeof(float));
        }
        return;
    }
    if (pp_comm && pp_cfg.role == PpRole::Head) {
        const bool was_failed_over = pp_comm->is_failed_over();
        for (int b = 0; b < B; ++b) {
            pp_replay_slot_if_needed(h_slots[b], h_positions[b]);
        }
        if (!was_failed_over && pp_comm->is_failed_over()) {
            for (int b = 0; b < B; ++b) {
                pp_replay_slot_if_needed(h_slots[b], h_positions[b]);
            }
        }
    }
    if (pp_comm && pp_cfg.role == PpRole::Head && !pp_comm->is_failed_over()) {
        if (B > max_slots || B > kPpMaxBatchSize) {
            h_logits_flat.resize((size_t)B * (size_t)cfg.vocab_size);
            std::vector<float> row;
            for (int b = 0; b < B; ++b) {
                forward_logits(h_tokens + b, 1, h_positions[b], row, h_slots[b]);
                std::memcpy(h_logits_flat.data() + (size_t)b * (size_t)cfg.vocab_size,
                            row.data(), (size_t)cfg.vocab_size * sizeof(float));
            }
            return;
        }
        for (int b = 0; b < B; ++b) {
            record_ngram_tokens(h_slots[b], h_positions[b], h_tokens + b, 1);
            pp_record_slot_tokens(h_slots[b], h_positions[b], h_tokens + b, 1);
        }
        const std::vector<uint16_t>* tap_req = impl_->df2_loaded ? &impl_->df2_tap_layers_0based : nullptr;
        const int req_mb = pp_wan_cfg.effective_microbatches(B, true, pp_comm->is_failed_over());
        const auto mb_plan = plan_pp_microbatches(B, req_mb, true);
        bool ok = false;
        if (mb_plan.num_microbatches == 2) {
            h_logits_flat.resize((size_t)B * (size_t)cfg.vocab_size);
            std::vector<uint16_t> mb_act[2];
            uint64_t mb_seq[2] = {0, 0};
            ok = execute_pp_microbatch_pipeline(
                mb_plan,
                [&](int mb_idx, const PpMicrobatchSlice& sl) -> bool {
                    std::memcpy(impl_->d_tokens.contents, h_tokens + sl.offset, (size_t)sl.count * sizeof(int32_t));
                    std::memcpy(impl_->d_slots.contents, h_slots + sl.offset, (size_t)sl.count * sizeof(int32_t));
                    std::memcpy(impl_->d_positions.contents, h_positions + sl.offset, (size_t)sl.count * sizeof(int32_t));
                    impl_->run_forward_batch_decode(cfg, (uint32_t)sl.count, false, pp_layer_start, pp_layer_end, true, false, (uint32_t)sl.offset);
                    const size_t elems = (size_t)sl.count * (size_t)cfg.hidden_size;
                    mb_act[mb_idx].resize(elems);
                    std::memcpy(mb_act[mb_idx].data(), impl_->d_hidden.contents, elems * sizeof(uint16_t));
                    return true;
                },
                [&](int mb_idx, const PpMicrobatchSlice& sl) -> bool {
                    mb_seq[mb_idx] = ++pp_req_seq;
                    return pp_comm->send_batch_activations(
                        mb_seq[mb_idx], sl.count, h_slots + sl.offset, h_positions + sl.offset,
                        kPpActFlagWantLogits, mb_act[mb_idx].data(), nullptr, tap_req);
                },
                [&](int mb_idx, const PpMicrobatchSlice& sl) -> bool {
                    PpBatchLogitsReturnHeader lh{};
                    std::vector<float> slice_logits;
                    PpTapBundle remote_taps{};
                    if (!pp_comm->recv_batch_logits_return(lh, slice_logits, tap_req ? &remote_taps : nullptr) ||
                        lh.req_seq != mb_seq[mb_idx] || lh.batch_size != sl.count ||
                        lh.vocab_size != (uint32_t)cfg.vocab_size ||
                        slice_logits.size() != (size_t)sl.count * (size_t)cfg.vocab_size) {
                        return false;
                    }
                    if (tap_req) impl_->scatter_remote_taps(remote_taps, (uint32_t)sl.offset, (uint32_t)cfg.hidden_size);
                    std::memcpy(h_logits_flat.data() + (size_t)sl.offset * (size_t)cfg.vocab_size,
                                slice_logits.data(), slice_logits.size() * sizeof(float));
                    return true;
                },
                &pp_wan_telemetry);
            if (ok) return;
        } else {
            std::memcpy(impl_->d_tokens.contents, h_tokens, (size_t)B * sizeof(int32_t));
            std::memcpy(impl_->d_slots.contents, h_slots, (size_t)B * sizeof(int32_t));
            std::memcpy(impl_->d_positions.contents, h_positions, (size_t)B * sizeof(int32_t));
            impl_->run_forward_batch_decode(cfg, (uint32_t)B, false, pp_layer_start, pp_layer_end, true, false);
            const auto* act_ptr = reinterpret_cast<const uint16_t*>(impl_->d_hidden.contents);
            PpBatchLogitsReturnHeader lh{};
            PpTapBundle remote_taps{};
            ok = pp_comm->send_batch_activations(++pp_req_seq, B, h_slots, h_positions, kPpActFlagWantLogits, act_ptr, nullptr, tap_req) &&
                 pp_comm->recv_batch_logits_return(lh, h_logits_flat, tap_req ? &remote_taps : nullptr) &&
                 lh.batch_size == B && lh.vocab_size == (uint32_t)cfg.vocab_size &&
                 h_logits_flat.size() == (size_t)B * (size_t)cfg.vocab_size;
            if (ok) {
                if (tap_req) impl_->scatter_remote_taps(remote_taps, 0u, (uint32_t)cfg.hidden_size);
                return;
            }
        }
        PpDownstreamFailedHeader df{};
        const bool got_df = pp_comm->wait_for_downstream_failed(df);
        const uint32_t dead_rank = got_df ? df.failed_stage_rank : 1u;
        const bool truncate_beyond = got_df && (df.surviving_stages <= df.failed_stage_rank);
        if (try_pp_rebalance_on_head(dead_rank, truncate_beyond)) {
            h_logits_flat.resize((size_t)B * (size_t)cfg.vocab_size);
            if (!pp_comm->is_failed_over()) {
                std::vector<float> row;
                for (int b = 0; b < B; ++b) {
                    pp_replay_slot_pipeline_logits(h_slots[b], row);
                    std::memcpy(h_logits_flat.data() + (size_t)b * (size_t)cfg.vocab_size,
                                row.data(), (size_t)cfg.vocab_size * sizeof(float));
                }
                return;
            }
            for (int b = 0; b < B; ++b) {
                const int sid = h_slots[b];
                pp_slot_needs_replay[(size_t)sid] = false;
                const auto& saved = pp_slot_history[(size_t)sid];
                int rpos = 0;
                while (rpos < (int)saved.size()) {
                    const int rn = std::min(max_batch_tokens, (int)saved.size() - rpos);
                    std::memcpy(impl_->d_tokens.contents, saved.data() + rpos, (size_t)rn * sizeof(int32_t));
                    impl_->run_forward_single_slot(cfg, (uint32_t)rn, (uint32_t)rpos, (uint32_t)sid, false, false, false);
                    rpos += rn;
                }
                std::memcpy(h_logits_flat.data() + (size_t)b * (size_t)cfg.vocab_size,
                            impl_->d_logits_f32.contents, (size_t)cfg.vocab_size * sizeof(float));
            }
            return;
        }
        if (pp_cfg.local_fallback) {
            fprintf(stderr, "[warpgrid-pp] downstream peer failed during batched decode; switching head to local fallback\n");
            pp_comm->mark_failed_over();
            std::vector<bool> in_batch(pp_slot_history.size(), false);
            bool all_pos_zero = (mb_plan.num_microbatches == 1) && (pp_layer_end + 1 < cfg.num_hidden_layers);
            for (int b = 0; b < B; ++b) {
                if (h_slots[b] >= 0 && h_slots[b] < (int)in_batch.size()) in_batch[(size_t)h_slots[b]] = true;
                if (h_positions[b] != 0) all_pos_zero = false;
            }
            for (int s = 0; s < (int)pp_slot_history.size(); ++s) {
                pp_slot_needs_replay[(size_t)s] = (!in_batch[(size_t)s] && !pp_slot_history[(size_t)s].empty());
            }
            h_logits_flat.resize((size_t)B * (size_t)cfg.vocab_size);
            if (all_pos_zero) {
                impl_->run_forward_batch_decode(cfg, (uint32_t)B, false,
                                                pp_layer_end + 1, cfg.num_hidden_layers - 1, false, true);
                std::memcpy(h_logits_flat.data(), impl_->d_logits_f32.contents, h_logits_flat.size() * sizeof(float));
                return;
            }
            for (int b = 0; b < B; ++b) {
                const int sid = h_slots[b];
                std::vector<int32_t> saved = pp_slot_history[(size_t)sid];
                reset_cache(sid);
                int rpos = 0;
                while (rpos < (int)saved.size()) {
                    const int rn = std::min(max_batch_tokens, (int)saved.size() - rpos);
                    std::memcpy(impl_->d_tokens.contents, saved.data() + rpos, (size_t)rn * sizeof(int32_t));
                    impl_->run_forward_single_slot(cfg, (uint32_t)rn, (uint32_t)rpos, (uint32_t)sid, false, false, false);
                    rpos += rn;
                }
                std::memcpy(h_logits_flat.data() + (size_t)b * (size_t)cfg.vocab_size,
                            impl_->d_logits_f32.contents, (size_t)cfg.vocab_size * sizeof(float));
            }
            return;
        }
        throw std::runtime_error("PP downstream batched logits handoff failed");
    }
    if (spec_ngram) {
        for (int b = 0; b < B; ++b) {
            int sid = h_slots[b];
            if (sid >= 0 && sid < max_slots) {
                if (h_positions[b] == 0) {
                    impl_->slot_ngram_hist[(size_t)sid].clear();
                    impl_->slot_ngram_gate[(size_t)sid] = NgramGateState{};
                }
                impl_->slot_ngram_hist[(size_t)sid].push_back(h_tokens[b]);
            }
        }
    }
    std::memcpy(impl_->d_tokens.contents, h_tokens, (size_t)B * sizeof(int32_t));
    std::memcpy(impl_->d_slots.contents, h_slots, (size_t)B * sizeof(int32_t));
    std::memcpy(impl_->d_positions.contents, h_positions, (size_t)B * sizeof(int32_t));
    impl_->run_forward_batch_decode(cfg, (uint32_t)B, false, 0, -1, true, true, 0u, nullptr, profile_stages);
    h_logits_flat.resize((size_t)B * (size_t)cfg.vocab_size);
    std::memcpy(h_logits_flat.data(), impl_->d_logits_f32.contents, h_logits_flat.size() * sizeof(float));
}

void MuseGlimmerModel::forward_batch_decode_sampled(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions, int B,
    const float* temps, const float* top_ps, std::mt19937* const* rngs,
    const ThinkingBudgetTracker* const* think_trackers, int32_t* h_out_tokens,
    const int* top_ks, const float* min_ps,
    const DryRepetitionTracker* const* dry_trackers) {
    if (B <= 0) return;
    if (!impl_->kvqsa_loaded && !impl_->bsa_loaded && pp_comm && pp_cfg.role == PpRole::Head && !pp_comm->is_failed_over()) {
        bool can_tail_sample = true;
        for (int b = 0; b < B; ++b) {
            if (think_trackers && think_trackers[b] && think_trackers[b]->end_message_bias() > 0.0f) {
                can_tail_sample = false;
                break;
            }
            if (dry_trackers && dry_trackers[b] && dry_trackers[b]->is_armed()) {
                can_tail_sample = false;
                break;
            }
        }
        if (can_tail_sample) {
            std::vector<PpSamplingParams> sp((size_t)B);
            for (int b = 0; b < B; ++b) {
                sp[(size_t)b].temp = temps ? temps[b] : 0.0f;
                sp[(size_t)b].top_p = top_ps ? top_ps[b] : 1.0f;
                sp[(size_t)b].min_p = min_ps ? min_ps[b] : 0.0f;
                sp[(size_t)b].top_k = top_ks ? top_ks[b] : 0;
                sp[(size_t)b].seed = (rngs && rngs[b]) ? draw_pp_step_seed(*rngs[b]) : 0ull;
            }
            if (B == 1 || B > max_slots || B > kPpMaxBatchSize) {
                for (int b = 0; b < B; ++b) {
                    h_out_tokens[b] = forward_and_sample_with_params(
                        h_tokens + b, 1, h_positions[b], sp[(size_t)b], h_slots[b]);
                }
                return;
            }
            for (int b = 0; b < B; ++b) {
                pp_replay_slot_if_needed(h_slots[b], h_positions[b]);
            }
            if (pp_comm->is_failed_over()) {
                for (int b = 0; b < B; ++b) {
                    pp_replay_slot_if_needed(h_slots[b], h_positions[b]);
                }
            }
            if (!pp_comm->is_failed_over()) {
                for (int b = 0; b < B; ++b) {
                    record_ngram_tokens(h_slots[b], h_positions[b], h_tokens + b, 1);
                    pp_record_slot_tokens(h_slots[b], h_positions[b], h_tokens + b, 1);
                }
                const std::vector<uint16_t>* tap_req = impl_->df2_loaded ? &impl_->df2_tap_layers_0based : nullptr;
                const int req_mb = pp_wan_cfg.effective_microbatches(B, true, pp_comm->is_failed_over());
                const auto mb_plan = plan_pp_microbatches(B, req_mb, true);
                bool ok = false;
                if (mb_plan.num_microbatches == 2) {
                    std::vector<uint16_t> mb_act[2];
                    uint64_t mb_seq[2] = {0, 0};
                    ok = execute_pp_microbatch_pipeline(
                        mb_plan,
                        [&](int mb_idx, const PpMicrobatchSlice& sl) -> bool {
                            std::memcpy(impl_->d_tokens.contents, h_tokens + sl.offset, (size_t)sl.count * sizeof(int32_t));
                            std::memcpy(impl_->d_slots.contents, h_slots + sl.offset, (size_t)sl.count * sizeof(int32_t));
                            std::memcpy(impl_->d_positions.contents, h_positions + sl.offset, (size_t)sl.count * sizeof(int32_t));
                            impl_->run_forward_batch_decode(cfg, (uint32_t)sl.count, false, pp_layer_start, pp_layer_end, true, false, (uint32_t)sl.offset);
                            const size_t elems = (size_t)sl.count * (size_t)cfg.hidden_size;
                            mb_act[mb_idx].resize(elems);
                            std::memcpy(mb_act[mb_idx].data(), impl_->d_hidden.contents, elems * sizeof(uint16_t));
                            return true;
                        },
                        [&](int mb_idx, const PpMicrobatchSlice& sl) -> bool {
                            mb_seq[mb_idx] = ++pp_req_seq;
                            return pp_comm->send_batch_activations(
                                mb_seq[mb_idx], sl.count, h_slots + sl.offset, h_positions + sl.offset,
                                kPpActFlagTailSample, mb_act[mb_idx].data(), sp.data() + sl.offset, tap_req);
                        },
                        [&](int mb_idx, const PpMicrobatchSlice& sl) -> bool {
                            PpBatchTokenReturnHeader th{};
                            std::vector<int32_t> toks;
                            PpTapBundle remote_taps{};
                            if (!pp_comm->recv_batch_token_return(th, toks, tap_req ? &remote_taps : nullptr) ||
                                th.req_seq != mb_seq[mb_idx] || th.batch_size != sl.count ||
                                (int)toks.size() != sl.count) {
                                return false;
                            }
                            if (tap_req) impl_->scatter_remote_taps(remote_taps, (uint32_t)sl.offset, (uint32_t)cfg.hidden_size);
                            std::memcpy(h_out_tokens + sl.offset, toks.data(), (size_t)sl.count * sizeof(int32_t));
                            return true;
                        },
                        &pp_wan_telemetry);
                    if (ok) return;
                } else {
                    std::memcpy(impl_->d_tokens.contents, h_tokens, (size_t)B * sizeof(int32_t));
                    std::memcpy(impl_->d_slots.contents, h_slots, (size_t)B * sizeof(int32_t));
                    std::memcpy(impl_->d_positions.contents, h_positions, (size_t)B * sizeof(int32_t));
                    impl_->run_forward_batch_decode(cfg, (uint32_t)B, false, pp_layer_start, pp_layer_end, true, false);
                    const auto* act_ptr = reinterpret_cast<const uint16_t*>(impl_->d_hidden.contents);
                    PpBatchTokenReturnHeader th{};
                    std::vector<int32_t> toks;
                    PpTapBundle remote_taps{};
                    ok = pp_comm->send_batch_activations(
                             ++pp_req_seq, B, h_slots, h_positions, kPpActFlagTailSample, act_ptr, sp.data(), tap_req) &&
                         pp_comm->recv_batch_token_return(th, toks, tap_req ? &remote_taps : nullptr) &&
                         th.batch_size == B && (int)toks.size() == B;
                    if (ok) {
                        if (tap_req) impl_->scatter_remote_taps(remote_taps, 0u, (uint32_t)cfg.hidden_size);
                        std::memcpy(h_out_tokens, toks.data(), (size_t)B * sizeof(int32_t));
                        return;
                    }
                }
                PpDownstreamFailedHeader df{};
                const bool got_df = pp_comm->wait_for_downstream_failed(df);
                const uint32_t dead_rank = got_df ? df.failed_stage_rank : 1u;
                const bool truncate_beyond = got_df && (df.surviving_stages <= df.failed_stage_rank);
                if (try_pp_rebalance_on_head(dead_rank, truncate_beyond)) {
                    if (!pp_comm->is_failed_over()) {
                        for (int b = 0; b < B; ++b) {
                            h_out_tokens[b] = pp_replay_slot_pipeline_sampled(h_slots[b], sp[(size_t)b]);
                        }
                        return;
                    }
                    for (int b = 0; b < B; ++b) {
                        const int sid = h_slots[b];
                        pp_slot_needs_replay[(size_t)sid] = false;
                        const auto& saved = pp_slot_history[(size_t)sid];
                        int rpos = 0;
                        while (rpos < (int)saved.size()) {
                            const int rn = std::min(max_batch_tokens, (int)saved.size() - rpos);
                            std::memcpy(impl_->d_tokens.contents, saved.data() + rpos, (size_t)rn * sizeof(int32_t));
                            impl_->run_forward_single_slot(cfg, (uint32_t)rn, (uint32_t)rpos, (uint32_t)sid, false, false, false);
                            rpos += rn;
                        }
                        const auto* lp = reinterpret_cast<const float*>(impl_->d_logits_f32.contents);
                        h_out_tokens[b] = pp_sample_token(lp, cfg.vocab_size, sp[(size_t)b], cfg.final_logit_softcapping);
                    }
                    return;
                }
                if (pp_cfg.local_fallback) {
                    fprintf(stderr, "[warpgrid-pp] downstream peer failed during batched decode; switching head to local fallback\n");
                    pp_comm->mark_failed_over();
                    std::vector<bool> in_batch(pp_slot_history.size(), false);
                    bool all_pos_zero = (mb_plan.num_microbatches == 1) && (pp_layer_end + 1 < cfg.num_hidden_layers);
                    for (int b = 0; b < B; ++b) {
                        if (h_slots[b] >= 0 && h_slots[b] < (int)in_batch.size()) in_batch[(size_t)h_slots[b]] = true;
                        if (h_positions[b] != 0) all_pos_zero = false;
                    }
                    for (int s = 0; s < (int)pp_slot_history.size(); ++s) {
                        pp_slot_needs_replay[(size_t)s] = (!in_batch[(size_t)s] && !pp_slot_history[(size_t)s].empty());
                    }
                    if (all_pos_zero) {
                        impl_->run_forward_batch_decode(cfg, (uint32_t)B, false,
                                                        pp_layer_end + 1, cfg.num_hidden_layers - 1, false, true);
                        const auto* lp = reinterpret_cast<const float*>(impl_->d_logits_f32.contents);
                        for (int b = 0; b < B; ++b) {
                            h_out_tokens[b] = pp_sample_token(
                                lp + (size_t)b * (size_t)cfg.vocab_size, cfg.vocab_size, sp[(size_t)b], cfg.final_logit_softcapping);
                        }
                        return;
                    }
                    for (int b = 0; b < B; ++b) {
                        const int sid = h_slots[b];
                        std::vector<int32_t> saved = pp_slot_history[(size_t)sid];
                        reset_cache(sid);
                        int rpos = 0;
                        while (rpos < (int)saved.size()) {
                            const int rn = std::min(max_batch_tokens, (int)saved.size() - rpos);
                            std::memcpy(impl_->d_tokens.contents, saved.data() + rpos, (size_t)rn * sizeof(int32_t));
                            impl_->run_forward_single_slot(cfg, (uint32_t)rn, (uint32_t)rpos, (uint32_t)sid, false, false, false);
                            rpos += rn;
                        }
                        const auto* lp = reinterpret_cast<const float*>(impl_->d_logits_f32.contents);
                        h_out_tokens[b] = pp_sample_token(lp, cfg.vocab_size, sp[(size_t)b], cfg.final_logit_softcapping);
                    }
                    return;
                }
                throw std::runtime_error("PP downstream batched tail-sample handoff failed");
            }
        }
    }
    std::vector<float> logits_flat;
    forward_batch_decode_logits(h_tokens, h_slots, h_positions, B, logits_flat);
    std::vector<std::pair<int32_t, float>> dry_pens;
    for (int b = 0; b < B; ++b) {
        const float* row = logits_flat.data() + (size_t)b * (size_t)cfg.vocab_size;
        float tb = 0.0f;
        int32_t btok = -1;
        if (think_trackers && think_trackers[b]) {
            tb = think_trackers[b]->end_message_bias();
            if (tb > 0.0f) btok = think_trackers[b]->end_message_id;
        }
        const std::vector<std::pair<int32_t, float>>* dp = nullptr;
        if (dry_trackers && dry_trackers[b] && dry_trackers[b]->is_armed()) {
            dry_trackers[b]->compute_penalties(nullptr, 0, dry_pens);
            if (!dry_pens.empty()) dp = &dry_pens;
        }
        h_out_tokens[b] = sample_token(
            row, cfg.vocab_size, temps[b], top_ps[b], *rngs[b],
            0.0f, btok, tb, top_ks ? top_ks[b] : 0, min_ps ? min_ps[b] : 0.0f, dp);
    }
}

void MuseGlimmerModel::commit_dspark_context(int count, int start_pos, int slot_id, int aux_tok_offset) {
    if (!impl_->df2_loaded || !impl_->b_aux_taps || count <= 0) return;
    if (slot_id < 0 || slot_id >= max_slots) return;
    int& pre = impl_->df2_precommitted_len[(size_t)slot_id];
    if (pre > 0 && aux_tok_offset == 0 && count > pre) {
        start_pos += pre;
        count -= pre;
        pre = 0;
    }
    if (aux_tok_offset < 0 || aux_tok_offset >= impl_->df2_aux_stride) return;
    count = std::min(count, impl_->df2_aux_stride - aux_tok_offset);
    if (count > impl_->df2_kv_cap) {
        int skip = count - impl_->df2_kv_cap;
        aux_tok_offset += skip;
        start_pos += skip;
        count = impl_->df2_kv_cap;
    }
    if (count <= 0) return;
    @autoreleasepool {
        const uint32_t T = (uint32_t)count;
        const uint32_t D = (uint32_t)impl_->df2_hidden;
        const uint32_t n_taps = (uint32_t)impl_->df2_target_layer_ids.size();
        const uint32_t kv_dim = (uint32_t)(impl_->df2_kv_heads * impl_->df2_head_dim);
        const uint32_t stack_stride = (uint32_t)(impl_->df2_aux_stride * (int)D);
        const size_t aux_byte_off = (size_t)aux_tok_offset * (size_t)D * 2u;
        const size_t slot_kv_off = (size_t)slot_id * (size_t)impl_->df2_kv_cap * (size_t)kv_dim * 2u;

        id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        Q4Df2ConcatParams cp{T, D, stack_stride, n_taps};
        [enc setComputePipelineState:impl_->p_df2_concat_taps];
        [enc setBuffer:impl_->b_aux_taps offset:aux_byte_off atIndex:0];
        [enc setBuffer:impl_->df2_ctx_cat offset:0 atIndex:1];
        [enc setBytes:&cp length:sizeof(cp) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(n_taps * D, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        impl_->encode_linear(enc, T, impl_->df2_ctx_cat, impl_->df2_fc, impl_->df2_ctx_fc);

        Df2RmsParams rp{T, D, impl_->df2_eps};
        [enc setComputePipelineState:impl_->p_df2_rmsnorm];
        [enc setBuffer:impl_->df2_ctx_fc offset:0 atIndex:0];
        [enc setBuffer:impl_->df2_hidden_norm offset:0 atIndex:1];
        [enc setBuffer:impl_->df2_ctx_norm offset:0 atIndex:2];
        [enc setBytes:&rp length:sizeof(rp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        for (int l = 0; l < impl_->df2_num_layers; ++l) {
            const auto& dlw = impl_->df2_layers[(size_t)l];
            impl_->encode_linear(enc, T, impl_->df2_ctx_norm, dlw.k_proj, impl_->df2_ctx_k);
            impl_->encode_linear(enc, T, impl_->df2_ctx_norm, dlw.v_proj, impl_->df2_ctx_v);

            Df2QkRopeParams qrp{(uint32_t)start_pos, T, (uint32_t)impl_->df2_kv_heads,
                                (uint32_t)impl_->df2_head_dim, impl_->df2_rope_theta, impl_->df2_eps};
            [enc setComputePipelineState:impl_->p_df2_qk_rope];
            [enc setBuffer:impl_->df2_ctx_k offset:0 atIndex:0];
            [enc setBuffer:dlw.k_norm offset:0 atIndex:1];
            [enc setBytes:&qrp length:sizeof(qrp) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((uint32_t)impl_->df2_kv_heads, T, 1)
                threadsPerThreadgroup:MTLSizeMake((uint32_t)(impl_->df2_head_dim / 2), 1, 1)];

            Q4Df2RingKvParams rkp{T, (uint32_t)start_pos, (uint32_t)impl_->df2_kv_cap, kv_dim};
            uint32_t n_kv = T * kv_dim;
            [enc setComputePipelineState:impl_->p_df2_store_ring_kv];
            [enc setBuffer:impl_->df2_ctx_k offset:0 atIndex:0];
            [enc setBuffer:impl_->df2_ctx_v offset:0 atIndex:1];
            [enc setBuffer:impl_->df2_k_cache[(size_t)l] offset:slot_kv_off atIndex:2];
            [enc setBuffer:impl_->df2_v_cache[(size_t)l] offset:slot_kv_off atIndex:3];
            [enc setBytes:&rkp length:sizeof(rkp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((n_kv + 255u) / 256u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
}

void MuseGlimmerModel::commit_dspark_context_batch(
    const int32_t* counts, const int32_t* start_pos,
    const int32_t* slot_ids, const int32_t* aux_tok_offsets, int B) {
    for (int b = 0; b < B; ++b) {
        commit_dspark_context(counts[b], start_pos[b], slot_ids[b], aux_tok_offsets ? aux_tok_offsets[b] : 0);
    }
}

bool MuseGlimmerModel::spec_seed_history(int slot_id, const int32_t* toks, int n, bool reset) {
    if (slot_id < 0 || slot_id >= max_slots) return false;
    auto& h = impl_->slot_ngram_hist[(size_t)slot_id];
    if (reset) {
        h.clear();
        impl_->slot_ngram_gate[(size_t)slot_id] = NgramGateState{};
    }
    if (toks && n > 0) {
        h.insert(h.end(), toks, toks + n);
    }
    return !impl_->df2_loaded && spec_ngram && draft_k > 0;
}

int MuseGlimmerModel::try_draft_tokens(
    int32_t anchor_tok, int anchor_pos, int num_draft, int32_t* h_out_drafts, int slot_id) {
    if (pp_comm && pp_cfg.role == PpRole::Head && !pp_comm->is_failed_over() &&
        pp_wan_cfg.effective_spec_batch(true, true)) {
        num_draft = pp_spec_gate.effective_draft_k(slot_id, num_draft);
        if (num_draft <= 0) return 0;
    }
    if (impl_->df2_loaded) {
        if (!h_out_drafts || num_draft <= 0 || slot_id < 0 || slot_id >= max_slots) return 0;
        const int nd = std::min(num_draft, std::max(1, impl_->df2_block - 1));
        draft_tokens(anchor_tok, anchor_pos, nd, h_out_drafts, slot_id);
        return nd;
    }
    (void)anchor_pos;
    if (!spec_ngram || !h_out_drafts || num_draft <= 0 || slot_id < 0 || slot_id >= max_slots) return 0;
    const int capped = std::min(num_draft, 7);
    auto& ng = impl_->slot_ngram_gate[(size_t)slot_id];
    const int budget = std::min(ngram_gate_budget(ng, anchor_tok, capped, -1, -1), 7);
    if (budget <= 0) return 0;
    const auto& hist = impl_->slot_ngram_hist[(size_t)slot_id];
    const int avail = ngram_lookup(hist, anchor_tok, budget, capped, h_out_drafts);
    ng.last_drafted = avail;
    return avail;
}

void MuseGlimmerModel::draft_tokens(
    int32_t anchor_tok, int anchor_pos, int num_draft, int32_t* h_out_drafts, int slot_id,
    const DFlash2SelectParams* sel_params, DraftTokenDist* h_out_q) {
    if (!impl_->df2_loaded) {
        (void)try_draft_tokens(anchor_tok, anchor_pos, num_draft, h_out_drafts, slot_id);
        return;
    }
    if (!h_out_drafts || num_draft <= 0 || slot_id < 0 || slot_id >= max_slots) return;
    @autoreleasepool {
        const uint32_t B = (uint32_t)std::min(num_draft + 1, impl_->df2_block);
        const int nd = (int)B - 1;
        const uint32_t D = (uint32_t)impl_->df2_hidden;
        const uint32_t kv_dim = (uint32_t)(impl_->df2_kv_heads * impl_->df2_head_dim);
        const uint32_t dyn_dim = 4u * (D / (uint32_t)impl_->df2_group_size);
        const size_t slot_kv_off = (size_t)slot_id * (size_t)impl_->df2_kv_cap * (size_t)kv_dim * 2u;

        int32_t* tids = reinterpret_cast<int32_t*>(impl_->df2_tok_ids.contents);
        tids[0] = anchor_tok;
        for (uint32_t i = 1u; i < B; ++i) tids[i] = impl_->df2_mask_id;

        id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        MgEmbedParams ep{B, D, (uint32_t)cfg.vocab_size, impl_->embed_tokens.gscale, -1.0f};
        [enc setComputePipelineState:impl_->p_embed];
        [enc setBuffer:impl_->df2_tok_ids offset:0 atIndex:0];
        [enc setBuffer:impl_->embed_tokens.fp4 offset:0 atIndex:1];
        [enc setBuffer:impl_->embed_tokens.sc offset:0 atIndex:2];
        [enc setBuffer:impl_->df2_res offset:0 atIndex:3];
        [enc setBytes:&ep length:sizeof(ep) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        Df2RmsParams erp{B, D, impl_->df2_eps};
        for (int i = 0; i < impl_->df2_num_layers; ++i) {
            const auto& dlw = impl_->df2_layers[(size_t)i];

            [enc setComputePipelineState:impl_->p_df2_rmsnorm];
            [enc setBuffer:impl_->df2_res offset:0 atIndex:0];
            [enc setBuffer:dlw.input_ln offset:0 atIndex:1];
            [enc setBuffer:impl_->df2_x offset:0 atIndex:2];
            [enc setBytes:&erp length:sizeof(erp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            impl_->encode_bf16_linear(enc, impl_->df2_x, dlw.attn_conv_proj, impl_->df2_dyn, B, dyn_dim, D);
            Df2ConvParams cv0{B, D, (uint32_t)impl_->df2_group_size, 0u};
            [enc setComputePipelineState:impl_->p_df2_conv];
            [enc setBuffer:impl_->df2_x offset:0 atIndex:0];
            [enc setBuffer:dlw.attn_conv_base offset:0 atIndex:1];
            [enc setBuffer:impl_->df2_dyn offset:0 atIndex:2];
            [enc setBuffer:impl_->df2_xc offset:0 atIndex:3];
            [enc setBytes:&cv0 length:sizeof(cv0) atIndex:4];
            [enc dispatchThreads:MTLSizeMake(D, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            impl_->encode_qkvg_buf(enc, B, impl_->df2_xc,
                                   dlw.q_proj, impl_->df2_q,
                                   dlw.k_proj, impl_->df2_k,
                                   dlw.v_proj, impl_->df2_v,
                                   nullptr, nil);

            Df2QkRopeParams qrp_q{(uint32_t)anchor_pos, B, (uint32_t)impl_->df2_heads,
                                  (uint32_t)impl_->df2_head_dim, impl_->df2_rope_theta, impl_->df2_eps};
            [enc setComputePipelineState:impl_->p_df2_qk_rope];
            [enc setBuffer:impl_->df2_q offset:0 atIndex:0];
            [enc setBuffer:dlw.q_norm offset:0 atIndex:1];
            [enc setBytes:&qrp_q length:sizeof(qrp_q) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((uint32_t)impl_->df2_heads, B, 1)
                threadsPerThreadgroup:MTLSizeMake((uint32_t)(impl_->df2_head_dim / 2), 1, 1)];

            Df2QkRopeParams qrp_k{(uint32_t)anchor_pos, B, (uint32_t)impl_->df2_kv_heads,
                                  (uint32_t)impl_->df2_head_dim, impl_->df2_rope_theta, impl_->df2_eps};
            [enc setComputePipelineState:impl_->p_df2_qk_rope];
            [enc setBuffer:impl_->df2_k offset:0 atIndex:0];
            [enc setBuffer:dlw.k_norm offset:0 atIndex:1];
            [enc setBytes:&qrp_k length:sizeof(qrp_k) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((uint32_t)impl_->df2_kv_heads, B, 1)
                threadsPerThreadgroup:MTLSizeMake((uint32_t)(impl_->df2_head_dim / 2), 1, 1)];

            Df2DraftAttnParams dap{(uint32_t)anchor_pos, B, (uint32_t)impl_->df2_kv_cap, 1u,
                                   (uint32_t)impl_->df2_window, (uint32_t)impl_->df2_heads,
                                   (uint32_t)impl_->df2_kv_heads, (uint32_t)impl_->df2_head_dim};
            [enc setComputePipelineState:impl_->p_df2_attn];
            [enc setBuffer:impl_->df2_q offset:0 atIndex:0];
            [enc setBuffer:impl_->df2_k offset:0 atIndex:1];
            [enc setBuffer:impl_->df2_v offset:0 atIndex:2];
            [enc setBuffer:impl_->df2_k_cache[(size_t)i] offset:slot_kv_off atIndex:3];
            [enc setBuffer:impl_->df2_v_cache[(size_t)i] offset:slot_kv_off atIndex:4];
            [enc setBuffer:impl_->df2_attn_out offset:0 atIndex:5];
            [enc setBytes:&dap length:sizeof(dap) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((uint32_t)impl_->df2_heads, B, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            impl_->encode_linear(enc, B, impl_->df2_attn_out, dlw.o_proj, impl_->df2_proj_out);

            Df2ConvParams cv1{B, D, (uint32_t)impl_->df2_group_size, 1u};
            [enc setComputePipelineState:impl_->p_df2_conv];
            [enc setBuffer:impl_->df2_proj_out offset:0 atIndex:0];
            [enc setBuffer:dlw.attn_conv_base offset:(size_t)2u * (size_t)D * 2u atIndex:1];
            [enc setBuffer:impl_->df2_dyn offset:0 atIndex:2];
            [enc setBuffer:impl_->df2_xc offset:0 atIndex:3];
            [enc setBytes:&cv1 length:sizeof(cv1) atIndex:4];
            [enc dispatchThreads:MTLSizeMake(D, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:impl_->p_df2_add_rmsnorm];
            [enc setBuffer:impl_->df2_xc offset:0 atIndex:0];
            [enc setBuffer:impl_->df2_res offset:0 atIndex:1];
            [enc setBuffer:dlw.post_ln offset:0 atIndex:2];
            [enc setBuffer:impl_->df2_x offset:0 atIndex:3];
            [enc setBytes:&erp length:sizeof(erp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            impl_->encode_bf16_linear(enc, impl_->df2_x, dlw.mlp_conv_proj, impl_->df2_dyn, B, dyn_dim, D);
            [enc setComputePipelineState:impl_->p_df2_conv];
            [enc setBuffer:impl_->df2_x offset:0 atIndex:0];
            [enc setBuffer:dlw.mlp_conv_base offset:0 atIndex:1];
            [enc setBuffer:impl_->df2_dyn offset:0 atIndex:2];
            [enc setBuffer:impl_->df2_xc offset:0 atIndex:3];
            [enc setBytes:&cv0 length:sizeof(cv0) atIndex:4];
            [enc dispatchThreads:MTLSizeMake(D, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            impl_->encode_gate_up_buf(enc, B, impl_->df2_xc,
                                      dlw.gate_proj, dlw.up_proj,
                                      impl_->df2_mlp_g, impl_->df2_mlp_g, impl_->df2_mlp_u);
            impl_->encode_linear(enc, B, impl_->df2_mlp_g, dlw.down_proj, impl_->df2_proj_out);

            [enc setComputePipelineState:impl_->p_df2_conv];
            [enc setBuffer:impl_->df2_proj_out offset:0 atIndex:0];
            [enc setBuffer:dlw.mlp_conv_base offset:(size_t)2u * (size_t)D * 2u atIndex:1];
            [enc setBuffer:impl_->df2_dyn offset:0 atIndex:2];
            [enc setBuffer:impl_->df2_xc offset:0 atIndex:3];
            [enc setBytes:&cv1 length:sizeof(cv1) atIndex:4];
            [enc dispatchThreads:MTLSizeMake(D, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            Q4ElemParams ap{B * D};
            [enc setComputePipelineState:impl_->p_bf16_add_inplace];
            [enc setBuffer:impl_->df2_res offset:0 atIndex:0];
            [enc setBuffer:impl_->df2_xc offset:0 atIndex:1];
            [enc setBytes:&ap length:sizeof(ap) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((B * D + 255u) / 256u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        Df2RmsParams nrp{(uint32_t)nd, D, impl_->df2_eps};
        [enc setComputePipelineState:impl_->p_df2_rmsnorm];
        [enc setBuffer:impl_->df2_res offset:(size_t)D * 2u atIndex:0];
        [enc setBuffer:impl_->df2_final_norm offset:0 atIndex:1];
        [enc setBuffer:impl_->df2_x offset:0 atIndex:2];
        [enc setBytes:&nrp length:sizeof(nrp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((uint32_t)nd, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        impl_->encode_lm_head_buf(enc, impl_->df2_x, impl_->df2_logits_f32, (uint32_t)nd, cfg, 1.0f, 0.0f);
        impl_->encode_bf16_linear(enc, impl_->df2_x, impl_->df2_sel_hproj, impl_->df2_h_sel,
                                  (uint32_t)nd, (uint32_t)impl_->df2_sel_rank, D);

        Df2TopKSplitParams tksp{(uint32_t)nd, (uint32_t)cfg.vocab_size, 32u};
        [enc setComputePipelineState:impl_->p_df2_topk16_split];
        [enc setBuffer:impl_->df2_logits_f32 offset:0 atIndex:0];
        [enc setBuffer:impl_->df2_part_v offset:0 atIndex:1];
        [enc setBuffer:impl_->df2_part_i offset:0 atIndex:2];
        [enc setBytes:&tksp length:sizeof(tksp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(32u, (uint32_t)nd, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:impl_->p_df2_topk16_merge];
        [enc setBuffer:impl_->df2_part_v offset:0 atIndex:0];
        [enc setBuffer:impl_->df2_part_i offset:0 atIndex:1];
        [enc setBuffer:impl_->df2_top_v offset:0 atIndex:2];
        [enc setBuffer:impl_->df2_top_i offset:0 atIndex:3];
        [enc setBytes:&tksp length:sizeof(tksp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((uint32_t)nd, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        const float* top_v = reinterpret_cast<const float*>(impl_->df2_top_v.contents);
        const int32_t* top_i = reinterpret_cast<const int32_t*>(impl_->df2_top_i.contents);
        const uint16_t* h_sel = reinterpret_cast<const uint16_t*>(impl_->df2_h_sel.contents);
        const uint16_t* pred_cb = reinterpret_cast<const uint16_t*>(impl_->df2_sel_pred_cb.contents);
        const uint16_t* succ_cb = reinterpret_cast<const uint16_t*>(impl_->df2_sel_succ_cb.contents);

        (void)sel_params;
        dflash2_select_path_host(
            anchor_tok, top_v, top_i, h_sel, pred_cb, succ_cb,
            nd, impl_->df2_sel_rank, 16, h_out_drafts, h_out_q, &impl_->df2_sel_pv);
    }
}

void MuseGlimmerModel::draft_tokens_batch(
    const int32_t* h_anchors, const int32_t* h_pos, const int32_t* h_slots,
    int B_seq, int num_draft, int32_t* h_out_drafts,
    const DFlash2SelectParams* h_sel_params, DraftTokenDist* h_out_q) {
    for (int b = 0; b < B_seq; ++b) {
        draft_tokens(h_anchors[b], h_pos[b], num_draft,
                     h_out_drafts + (size_t)b * (size_t)num_draft, h_slots[b],
                     h_sel_params ? &h_sel_params[b] : nullptr,
                     h_out_q ? (h_out_q + (size_t)b * (size_t)num_draft) : nullptr);
    }
}

void MuseGlimmerModel::forward_verify_greedy(
    const int32_t* h_tokens, int L, int start_pos, int32_t* h_out_tokens, int slot_id) {
    if (L <= 0 || !h_tokens || !h_out_tokens) return;
    if (spec_ngram && slot_id >= 0 && slot_id < max_slots) {
        impl_->slot_ngram_pre_verify_len[(size_t)slot_id] = impl_->slot_ngram_hist[(size_t)slot_id].size();
        auto& h = impl_->slot_ngram_hist[(size_t)slot_id];
        h.insert(h.end(), h_tokens, h_tokens + L);
    }
    if (pp_comm && pp_cfg.role == PpRole::Head) {
        pp_replay_slot_if_needed(slot_id, start_pos);
    }
    if (pp_comm && pp_cfg.role == PpRole::Head && !pp_comm->is_failed_over()) {
        const int draft_k_in = L - 1;
        const bool use_spec_batch =
            pp_wan_cfg.effective_spec_batch(true, true) && L <= max_batch_rows_ && L <= kPpMaxBatchSize;
        if (!use_spec_batch) {
            const size_t saved_ng = (spec_ngram && slot_id >= 0 && slot_id < max_slots)
                ? impl_->slot_ngram_hist[(size_t)slot_id].size() : 0u;
            const size_t n_taps = impl_->df2_loaded ? impl_->df2_target_layer_ids.size() : 0u;
            const size_t D = (size_t)cfg.hidden_size;
            std::vector<uint16_t> seq_taps(n_taps * (size_t)L * D);
            for (int t = 0; t < L; ++t) {
                h_out_tokens[t] = forward_and_greedy(h_tokens + t, 1, start_pos + t, slot_id);
                if (n_taps > 0u && impl_->b_aux_taps != nil) {
                    const auto* src_base = reinterpret_cast<const uint16_t*>(impl_->b_aux_taps.contents);
                    for (size_t ti = 0; ti < n_taps; ++ti) {
                        std::memcpy(seq_taps.data() + (ti * (size_t)L + (size_t)t) * D,
                                    src_base + ti * (size_t)impl_->df2_aux_stride * D,
                                    D * sizeof(uint16_t));
                    }
                }
            }
            if (n_taps > 0u && impl_->b_aux_taps != nil) {
                auto* dst_base = reinterpret_cast<uint16_t*>(impl_->b_aux_taps.contents);
                for (size_t ti = 0; ti < n_taps; ++ti) {
                    std::memcpy(dst_base + ti * (size_t)impl_->df2_aux_stride * D,
                                seq_taps.data() + ti * (size_t)L * D,
                                (size_t)L * D * sizeof(uint16_t));
                }
            }
            if (spec_ngram && slot_id >= 0 && slot_id < max_slots &&
                impl_->slot_ngram_hist[(size_t)slot_id].size() > saved_ng) {
                impl_->slot_ngram_hist[(size_t)slot_id].resize(saved_ng);
            }
            const auto outcome = verify_pp_spec_greedy(start_pos, h_tokens + 1, draft_k_in, h_out_tokens);
            if (outcome.needs_rollback) {
                pp_rollback_slot_state(slot_id, outcome.rollback_pos);
                (void)pp_comm->send_rollback_slot(slot_id, outcome.rollback_pos, ++pp_req_seq);
            }
            return;
        }
        const std::vector<uint16_t>* tap_req = impl_->df2_loaded ? &impl_->df2_tap_layers_0based : nullptr;
        const auto pack = pack_pp_spec_batch(slot_id, start_pos, h_tokens[0], h_tokens + 1, draft_k_in);
        pp_record_slot_tokens(slot_id, start_pos, pack.tokens.data(), L);
        std::memcpy(impl_->d_tokens.contents, pack.tokens.data(), (size_t)L * sizeof(int32_t));
        impl_->run_forward_single_slot(cfg, (uint32_t)L, (uint32_t)start_pos, (uint32_t)slot_id,
                                       false, false, false, 0u, pp_layer_start, pp_layer_end, true, false);
        const auto* act_ptr = reinterpret_cast<const uint16_t*>(impl_->d_hidden.contents);
        PpBatchTokenReturnHeader th{};
        std::vector<int32_t> toks;
        PpTapBundle remote_taps{};
        const uint64_t seq = ++pp_req_seq;
        const bool ok =
            pp_comm->send_batch_activations(seq, L, pack.slot_ids.data(), pack.positions.data(), 0u, act_ptr, nullptr, tap_req) &&
            pp_comm->recv_batch_token_return(th, toks, tap_req ? &remote_taps : nullptr) &&
            th.req_seq == seq && th.batch_size == L && (int)toks.size() == L;
        if (ok) {
            if (tap_req) impl_->scatter_remote_taps(remote_taps, 0u, (uint32_t)cfg.hidden_size);
            std::memcpy(h_out_tokens, toks.data(), (size_t)L * sizeof(int32_t));
            const auto outcome = verify_pp_spec_greedy(start_pos, h_tokens + 1, draft_k_in, h_out_tokens);
            pp_wan_telemetry.record_spec_round(draft_k_in, outcome.accepted, outcome.needs_rollback);
            pp_spec_gate.record_round(slot_id, draft_k_in, outcome.accepted);
            if (outcome.needs_rollback) {
                pp_rollback_slot_state(slot_id, outcome.rollback_pos);
                (void)pp_comm->send_rollback_slot(slot_id, outcome.rollback_pos, ++pp_req_seq);
            }
            return;
        }
        PpDownstreamFailedHeader df{};
        const bool got_df = pp_comm->wait_for_downstream_failed(df);
        const uint32_t dead_rank = got_df ? df.failed_stage_rank : 1u;
        const bool truncate_beyond = got_df && (df.surviving_stages <= df.failed_stage_rank);
        if (try_pp_rebalance_on_head(dead_rank, truncate_beyond)) {
            pp_rollback_slot_state(slot_id, start_pos);
            if (!pp_comm->is_failed_over()) {
                pp_replay_slot_if_needed(slot_id, start_pos);
                const size_t saved_ng = (spec_ngram && slot_id >= 0 && slot_id < max_slots)
                    ? impl_->slot_ngram_hist[(size_t)slot_id].size() : 0u;
                for (int t = 0; t < L; ++t) {
                    h_out_tokens[t] = forward_and_greedy(h_tokens + t, 1, start_pos + t, slot_id);
                }
                if (spec_ngram && slot_id >= 0 && slot_id < max_slots &&
                    impl_->slot_ngram_hist[(size_t)slot_id].size() > saved_ng) {
                    impl_->slot_ngram_hist[(size_t)slot_id].resize(saved_ng);
                }
                const auto outcome = verify_pp_spec_greedy(start_pos, h_tokens + 1, draft_k_in, h_out_tokens);
                if (outcome.needs_rollback) {
                    pp_rollback_slot_state(slot_id, outcome.rollback_pos);
                    (void)pp_comm->send_rollback_slot(slot_id, outcome.rollback_pos, ++pp_req_seq);
                }
                return;
            }
            pp_replay_slot_if_needed(slot_id, start_pos);
        } else if (pp_cfg.local_fallback) {
            pp_comm->mark_failed_over();
            for (int s = 0; s < (int)pp_slot_history.size(); ++s) {
                if (s != slot_id && !pp_slot_history[(size_t)s].empty()) pp_slot_needs_replay[(size_t)s] = true;
            }
            pp_rollback_slot_state(slot_id, start_pos);
            pp_slot_needs_replay[(size_t)slot_id] = (start_pos > 0);
            pp_replay_slot_if_needed(slot_id, start_pos);
        } else {
            throw std::runtime_error("PP downstream speculative greedy verify handoff failed");
        }
    }
    std::memcpy(impl_->d_tokens.contents, h_tokens, (size_t)L * sizeof(int32_t));
    impl_->run_forward_single_slot(cfg, (uint32_t)L, (uint32_t)start_pos, (uint32_t)slot_id,
                                   true, true, profile_stages);
    std::memcpy(h_out_tokens, impl_->d_out_ids.contents, (size_t)L * sizeof(int32_t));
    if (spec_pend && L <= kPendMaxVerifyPositions && impl_->d_logits_f32 != nil) {
        extract_pend_verify_scalars_f32(
            reinterpret_cast<const float*>(impl_->d_logits_f32.contents),
            h_tokens, L, cfg.vocab_size, h_pend_scalars_.data());
        last_pend_scalars_len = L;
    } else {
        last_pend_scalars_len = 0;
    }
}

void MuseGlimmerModel::forward_batch_verify_greedy(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
    int B, int L, int32_t* h_out_tokens) {
    if (B <= 0 || L <= 0 || !h_tokens || !h_out_tokens) return;
    if (impl_->kvqsa_loaded || impl_->bsa_loaded) {
        for (int b = 0; b < B; ++b) {
            forward_verify_greedy(
                h_tokens + (size_t)b * (size_t)L, L, h_positions[b],
                h_out_tokens + (size_t)b * (size_t)L, h_slots[b]);
        }
        return;
    }
    const int total = B * L;
    if (pp_comm && pp_cfg.role == PpRole::Head) {
        const bool was_failed_over = pp_comm->is_failed_over();
        for (int b = 0; b < B; ++b) {
            pp_replay_slot_if_needed(h_slots[b], h_positions[b]);
        }
        if (!was_failed_over && pp_comm->is_failed_over()) {
            for (int b = 0; b < B; ++b) {
                pp_replay_slot_if_needed(h_slots[b], h_positions[b]);
            }
        }
    }
    if (pp_comm && pp_cfg.role == PpRole::Head && !pp_comm->is_failed_over()) {
        const bool use_spec_batch =
            pp_wan_cfg.effective_spec_batch(true, true) && total <= max_batch_rows_ && total <= kPpMaxBatchSize;
        if (!use_spec_batch) {
            for (int b = 0; b < B; ++b) {
                forward_verify_greedy(h_tokens + (size_t)b * (size_t)L, L, h_positions[b],
                                      h_out_tokens + (size_t)b * (size_t)L, h_slots[b]);
            }
            return;
        }
        const auto pack = pack_pp_spec_multi_slot_batch(h_tokens, h_slots, h_positions, B, L);
        for (int b = 0; b < B; ++b) {
            const int sid = h_slots[b];
            const int32_t* seq_toks = h_tokens + (size_t)b * (size_t)L;
            if (spec_ngram && sid >= 0 && sid < max_slots) {
                impl_->slot_ngram_pre_verify_len[(size_t)sid] = impl_->slot_ngram_hist[(size_t)sid].size();
                auto& h = impl_->slot_ngram_hist[(size_t)sid];
                h.insert(h.end(), seq_toks, seq_toks + L);
            }
            pp_record_slot_tokens(sid, h_positions[b], seq_toks, L);
        }
        const std::vector<uint16_t>* tap_req = impl_->df2_loaded ? &impl_->df2_tap_layers_0based : nullptr;
        std::memcpy(impl_->d_tokens.contents, pack.tokens.data(), (size_t)total * sizeof(int32_t));
        std::memcpy(impl_->d_slots.contents, pack.slot_ids.data(), (size_t)total * sizeof(int32_t));
        std::memcpy(impl_->d_positions.contents, pack.positions.data(), (size_t)total * sizeof(int32_t));
        impl_->run_forward_batch_decode(cfg, (uint32_t)total, false, pp_layer_start, pp_layer_end, true, false);
        const auto* act_ptr = reinterpret_cast<const uint16_t*>(impl_->d_hidden.contents);
        PpBatchTokenReturnHeader th{};
        std::vector<int32_t> toks;
        PpTapBundle remote_taps{};
        const uint64_t seq = ++pp_req_seq;
        const bool ok =
            pp_comm->send_batch_activations(seq, total, pack.slot_ids.data(), pack.positions.data(), 0u, act_ptr, nullptr, tap_req) &&
            pp_comm->recv_batch_token_return(th, toks, tap_req ? &remote_taps : nullptr) &&
            th.req_seq == seq && th.batch_size == total && (int)toks.size() == total;
        if (ok) {
            if (tap_req) impl_->scatter_remote_taps(remote_taps, 0u, (uint32_t)cfg.hidden_size);
            std::memcpy(h_out_tokens, toks.data(), (size_t)total * sizeof(int32_t));
            for (int b = 0; b < B; ++b) {
                const auto outcome = verify_pp_spec_greedy(
                    h_positions[b], h_tokens + (size_t)b * (size_t)L + 1, L - 1,
                    h_out_tokens + (size_t)b * (size_t)L);
                pp_wan_telemetry.record_spec_round(L - 1, outcome.accepted, outcome.needs_rollback);
                pp_spec_gate.record_round(h_slots[b], L - 1, outcome.accepted);
                if (outcome.needs_rollback) {
                    pp_rollback_slot_state(h_slots[b], outcome.rollback_pos);
                    (void)pp_comm->send_rollback_slot(h_slots[b], outcome.rollback_pos, ++pp_req_seq);
                }
            }
            return;
        }
        PpDownstreamFailedHeader df{};
        const bool got_df = pp_comm->wait_for_downstream_failed(df);
        const uint32_t dead_rank = got_df ? df.failed_stage_rank : 1u;
        const bool truncate_beyond = got_df && (df.surviving_stages <= df.failed_stage_rank);
        if (try_pp_rebalance_on_head(dead_rank, truncate_beyond)) {
            for (int b = 0; b < B; ++b) {
                pp_rollback_slot_state(h_slots[b], h_positions[b]);
                if (spec_ngram && h_slots[b] >= 0 && h_slots[b] < max_slots) {
                    impl_->slot_ngram_hist[(size_t)h_slots[b]].resize(impl_->slot_ngram_pre_verify_len[(size_t)h_slots[b]]);
                }
            }
            for (int b = 0; b < B; ++b) {
                forward_verify_greedy(h_tokens + (size_t)b * (size_t)L, L, h_positions[b],
                                      h_out_tokens + (size_t)b * (size_t)L, h_slots[b]);
            }
            return;
        }
        if (pp_cfg.local_fallback) {
            pp_comm->mark_failed_over();
            for (int s = 0; s < (int)pp_slot_history.size(); ++s) {
                if (!pp_slot_history[(size_t)s].empty()) pp_slot_needs_replay[(size_t)s] = true;
            }
            for (int b = 0; b < B; ++b) {
                pp_rollback_slot_state(h_slots[b], h_positions[b]);
                if (spec_ngram && h_slots[b] >= 0 && h_slots[b] < max_slots) {
                    impl_->slot_ngram_hist[(size_t)h_slots[b]].resize(impl_->slot_ngram_pre_verify_len[(size_t)h_slots[b]]);
                }
                pp_replay_slot_if_needed(h_slots[b], h_positions[b]);
            }
        } else {
            throw std::runtime_error("PP downstream batched speculative greedy verify handoff failed");
        }
    }
    if (B > 1 && total <= max_batch_rows_) {
        std::vector<int32_t> pack_slots((size_t)total);
        std::vector<int32_t> pack_pos((size_t)total);
        for (int b = 0; b < B; ++b) {
            const int sid = h_slots[b];
            const int32_t* seq_toks = h_tokens + (size_t)b * (size_t)L;
            if (spec_ngram && sid >= 0 && sid < max_slots) {
                impl_->slot_ngram_pre_verify_len[(size_t)sid] = impl_->slot_ngram_hist[(size_t)sid].size();
                auto& h = impl_->slot_ngram_hist[(size_t)sid];
                h.insert(h.end(), seq_toks, seq_toks + L);
            }
            for (int j = 0; j < L; ++j) {
                pack_slots[(size_t)(b * L + j)] = sid;
                pack_pos[(size_t)(b * L + j)] = h_positions[b] + j;
            }
        }
        std::memcpy(impl_->d_tokens.contents, h_tokens, (size_t)total * sizeof(int32_t));
        std::memcpy(impl_->d_slots.contents, pack_slots.data(), (size_t)total * sizeof(int32_t));
        std::memcpy(impl_->d_positions.contents, pack_pos.data(), (size_t)total * sizeof(int32_t));
        impl_->run_forward_batch_decode(cfg, (uint32_t)total, true, 0, -1, true, true, 0u, nullptr, profile_stages);
        std::memcpy(h_out_tokens, impl_->d_out_ids.contents, (size_t)total * sizeof(int32_t));
        return;
    }
    for (int b = 0; b < B; ++b) {
        const int sid = h_slots[b];
        const int32_t* seq_toks = h_tokens + (size_t)b * (size_t)L;
        if (spec_ngram && sid >= 0 && sid < max_slots) {
            impl_->slot_ngram_pre_verify_len[(size_t)sid] = impl_->slot_ngram_hist[(size_t)sid].size();
            auto& h = impl_->slot_ngram_hist[(size_t)sid];
            h.insert(h.end(), seq_toks, seq_toks + L);
        }
        std::memcpy(impl_->d_tokens.contents, seq_toks, (size_t)L * sizeof(int32_t));
        impl_->run_forward_single_slot(cfg, (uint32_t)L, (uint32_t)h_positions[b], (uint32_t)sid,
                                       true, true, profile_stages, (uint32_t)(b * L));
        std::memcpy(h_out_tokens + (size_t)b * (size_t)L, impl_->d_out_ids.contents, (size_t)L * sizeof(int32_t));
    }
}

void MuseGlimmerModel::rollback_conv_states(int accepted_len, int slot_id) {
    if (slot_id < 0 || slot_id >= max_slots) return;
    const bool snap_ok =
        impl_->kvqsa_loaded &&
        slot_id < (int)impl_->kvqsa_snap_valid.size() &&
        impl_->kvqsa_snap_valid[(size_t)slot_id];
    if (slot_id < (int)impl_->kvqsa_snap_valid.size()) {
        impl_->kvqsa_snap_valid[(size_t)slot_id] = false;
    }
    if (snap_ok && accepted_len > 0 && accepted_len <= (int)Impl::kKvqsaMaxSparseT) {
        const size_t r = (size_t)impl_->kvqsa_cfg_active.effective_ratio();
        const size_t idx_dim = (size_t)impl_->kvqsa_cfg_active.idx_dim;
        const size_t tb = r * idx_dim * 2u;
        const size_t dst_off = (size_t)slot_id * tb;
        const size_t src_off =
            ((size_t)slot_id * (size_t)Impl::kKvqsaMaxSparseT + (size_t)(accepted_len - 1)) * tb;
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
            id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
            for (const auto& lw : impl_->layers) {
                if (!lw.has_kvqsa || lw.kvqsa_tail_snaps == nil || lw.kvqsa_k_tail == nil) continue;
                [bl copyFromBuffer:lw.kvqsa_tail_snaps
                      sourceOffset:src_off
                          toBuffer:lw.kvqsa_k_tail
                 destinationOffset:dst_off
                              size:tb];
            }
            [bl endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }
    }
    if (!spec_ngram) return;
    const int committed = std::max(0, accepted_len);
    const size_t keep = impl_->slot_ngram_pre_verify_len[(size_t)slot_id] + (size_t)committed;
    auto& h = impl_->slot_ngram_hist[(size_t)slot_id];
    if (h.size() > keep) h.resize(keep);
    auto& ng = impl_->slot_ngram_gate[(size_t)slot_id];
    if (ng.last_drafted > 0) ngram_gate_record_commit(ng, committed);
}

SpecVerifyResult MuseGlimmerModel::forward_verify_sampled(
    const int32_t* h_tokens, int L, int start_pos,
    float temp, float top_p, std::mt19937& rng,
    const ThinkingBudgetTracker* think_tracker,
    int top_k,
    const std::vector<std::vector<std::pair<double, int32_t>>>* draft_dists,
    float min_p,
    const DryRepetitionTracker* dry_tracker,
    int slot_id) {
    SpecVerifyResult res{};
    if (L <= 0 || !h_tokens) return res;
    if (spec_ngram && slot_id >= 0 && slot_id < max_slots) {
        impl_->slot_ngram_pre_verify_len[(size_t)slot_id] = impl_->slot_ngram_hist[(size_t)slot_id].size();
        auto& h = impl_->slot_ngram_hist[(size_t)slot_id];
        h.insert(h.end(), h_tokens, h_tokens + L);
    }
    if (pp_comm && pp_cfg.role == PpRole::Head) {
        pp_replay_slot_if_needed(slot_id, start_pos);
    }
    if (pp_comm && pp_cfg.role == PpRole::Head && !pp_comm->is_failed_over()) {
        const int draft_k_in = L - 1;
        const bool use_spec_batch =
            pp_wan_cfg.effective_spec_batch(true, true) && L <= max_batch_rows_ && L <= kPpMaxBatchSize;
        std::vector<float> pp_logits;
        bool ok = false;
        const std::vector<uint16_t>* tap_req = impl_->df2_loaded ? &impl_->df2_tap_layers_0based : nullptr;
        if (use_spec_batch) {
            const auto pack = pack_pp_spec_batch(slot_id, start_pos, h_tokens[0], h_tokens + 1, draft_k_in);
            pp_record_slot_tokens(slot_id, start_pos, pack.tokens.data(), L);
            std::memcpy(impl_->d_tokens.contents, pack.tokens.data(), (size_t)L * sizeof(int32_t));
            impl_->run_forward_single_slot(cfg, (uint32_t)L, (uint32_t)start_pos, (uint32_t)slot_id,
                                           false, false, false, 0u, pp_layer_start, pp_layer_end, true, false);
            const auto* act_ptr = reinterpret_cast<const uint16_t*>(impl_->d_hidden.contents);
            PpBatchLogitsReturnHeader lh{};
            PpTapBundle remote_taps{};
            const uint64_t seq = ++pp_req_seq;
            ok = pp_comm->send_batch_activations(
                     seq, L, pack.slot_ids.data(), pack.positions.data(), kPpActFlagWantLogits, act_ptr, nullptr, tap_req) &&
                 pp_comm->recv_batch_logits_return(lh, pp_logits, tap_req ? &remote_taps : nullptr) &&
                 lh.req_seq == seq && lh.batch_size == L && lh.vocab_size == (uint32_t)cfg.vocab_size &&
                 pp_logits.size() == (size_t)L * (size_t)cfg.vocab_size;
            if (ok && tap_req) {
                impl_->scatter_remote_taps(remote_taps, 0u, (uint32_t)cfg.hidden_size);
            }
        } else {
            const size_t saved_ng = (spec_ngram && slot_id >= 0 && slot_id < max_slots)
                ? impl_->slot_ngram_hist[(size_t)slot_id].size() : 0u;
            const size_t n_taps = impl_->df2_loaded ? impl_->df2_target_layer_ids.size() : 0u;
            const size_t D = (size_t)cfg.hidden_size;
            std::vector<uint16_t> seq_taps(n_taps * (size_t)L * D);
            pp_logits.resize((size_t)L * (size_t)cfg.vocab_size);
            std::vector<float> row;
            for (int t = 0; t < L; ++t) {
                forward_logits(h_tokens + t, 1, start_pos + t, row, slot_id);
                std::memcpy(pp_logits.data() + (size_t)t * (size_t)cfg.vocab_size,
                            row.data(), (size_t)cfg.vocab_size * sizeof(float));
                if (n_taps > 0u && impl_->b_aux_taps != nil) {
                    const auto* src_base = reinterpret_cast<const uint16_t*>(impl_->b_aux_taps.contents);
                    for (size_t ti = 0; ti < n_taps; ++ti) {
                        std::memcpy(seq_taps.data() + (ti * (size_t)L + (size_t)t) * D,
                                    src_base + ti * (size_t)impl_->df2_aux_stride * D,
                                    D * sizeof(uint16_t));
                    }
                }
            }
            if (n_taps > 0u && impl_->b_aux_taps != nil) {
                auto* dst_base = reinterpret_cast<uint16_t*>(impl_->b_aux_taps.contents);
                for (size_t ti = 0; ti < n_taps; ++ti) {
                    std::memcpy(dst_base + ti * (size_t)impl_->df2_aux_stride * D,
                                seq_taps.data() + ti * (size_t)L * D,
                                (size_t)L * D * sizeof(uint16_t));
                }
            }
            if (spec_ngram && slot_id >= 0 && slot_id < max_slots &&
                impl_->slot_ngram_hist[(size_t)slot_id].size() > saved_ng) {
                impl_->slot_ngram_hist[(size_t)slot_id].resize(saved_ng);
            }
            ok = true;
        }
        if (ok) {
            const auto outcome = verify_pp_spec_sampled(
                start_pos, h_tokens + 1, draft_k_in, pp_logits.data(), cfg.vocab_size,
                temp, top_p, rng, 0.0f, draft_dists, think_tracker, top_k, min_p, dry_tracker);
            if (use_spec_batch) {
                pp_wan_telemetry.record_spec_round(draft_k_in, outcome.accepted, outcome.needs_rollback);
                pp_spec_gate.record_round(slot_id, draft_k_in, outcome.accepted);
            }
            if (outcome.needs_rollback) {
                pp_rollback_slot_state(slot_id, outcome.rollback_pos);
                (void)pp_comm->send_rollback_slot(slot_id, outcome.rollback_pos, ++pp_req_seq);
            }
            res.accepted = outcome.accepted;
            res.next_token = outcome.next_token;
            return res;
        }
        PpDownstreamFailedHeader df{};
        const bool got_df = pp_comm->wait_for_downstream_failed(df);
        const uint32_t dead_rank = got_df ? df.failed_stage_rank : 1u;
        const bool truncate_beyond = got_df && (df.surviving_stages <= df.failed_stage_rank);
        if (try_pp_rebalance_on_head(dead_rank, truncate_beyond)) {
            pp_rollback_slot_state(slot_id, start_pos);
            if (!pp_comm->is_failed_over()) {
                pp_replay_slot_if_needed(slot_id, start_pos);
                const size_t saved_ng = (spec_ngram && slot_id >= 0 && slot_id < max_slots)
                    ? impl_->slot_ngram_hist[(size_t)slot_id].size() : 0u;
                pp_logits.resize((size_t)L * (size_t)cfg.vocab_size);
                std::vector<float> row;
                for (int t = 0; t < L; ++t) {
                    forward_logits(h_tokens + t, 1, start_pos + t, row, slot_id);
                    std::memcpy(pp_logits.data() + (size_t)t * (size_t)cfg.vocab_size,
                                row.data(), (size_t)cfg.vocab_size * sizeof(float));
                }
                if (spec_ngram && slot_id >= 0 && slot_id < max_slots &&
                    impl_->slot_ngram_hist[(size_t)slot_id].size() > saved_ng) {
                    impl_->slot_ngram_hist[(size_t)slot_id].resize(saved_ng);
                }
                const auto outcome = verify_pp_spec_sampled(
                    start_pos, h_tokens + 1, draft_k_in, pp_logits.data(), cfg.vocab_size,
                    temp, top_p, rng, 0.0f, draft_dists, think_tracker, top_k, min_p, dry_tracker);
                if (outcome.needs_rollback) {
                    pp_rollback_slot_state(slot_id, outcome.rollback_pos);
                    (void)pp_comm->send_rollback_slot(slot_id, outcome.rollback_pos, ++pp_req_seq);
                }
                res.accepted = outcome.accepted;
                res.next_token = outcome.next_token;
                return res;
            }
            pp_replay_slot_if_needed(slot_id, start_pos);
        } else if (pp_cfg.local_fallback) {
            pp_comm->mark_failed_over();
            for (int s = 0; s < (int)pp_slot_history.size(); ++s) {
                if (s != slot_id && !pp_slot_history[(size_t)s].empty()) pp_slot_needs_replay[(size_t)s] = true;
            }
            pp_rollback_slot_state(slot_id, start_pos);
            pp_slot_needs_replay[(size_t)slot_id] = (start_pos > 0);
            pp_replay_slot_if_needed(slot_id, start_pos);
        } else {
            throw std::runtime_error("PP downstream speculative sampled verify handoff failed");
        }
    }
    (void)draft_dists;
    std::memcpy(impl_->d_tokens.contents, h_tokens, (size_t)L * sizeof(int32_t));
    impl_->run_forward_single_slot(cfg, (uint32_t)L, (uint32_t)start_pos, (uint32_t)slot_id,
                                   true, false, profile_stages);
    const float* logits_ptr = reinterpret_cast<const float*>(impl_->d_logits_f32.contents);

    ThinkingBudgetTracker local_think = think_tracker ? *think_tracker : ThinkingBudgetTracker{};
    const bool use_think_bias = (local_think.budget > 0 && local_think.end_message_id >= 0);
    const bool use_dry = (dry_tracker && dry_tracker->enabled());
    std::vector<std::pair<int32_t, float>> dry_pens;

    auto sample_row = [&](int row_idx) -> int32_t {
        const float* row = logits_ptr + (size_t)row_idx * (size_t)cfg.vocab_size;
        const float tb = use_think_bias ? local_think.end_message_bias() : 0.0f;
        const int32_t btok = (tb > 0.0f) ? local_think.end_message_id : -1;
        const std::vector<std::pair<int32_t, float>>* dp = nullptr;
        if (use_dry) {
            dry_tracker->compute_penalties(h_tokens + 1, row_idx, dry_pens);
            if (!dry_pens.empty()) dp = &dry_pens;
        }
        return sample_token(row, cfg.vocab_size, temp, top_p, rng, 0.0f, btok, tb, top_k, min_p, dp);
    };

    int accepted = 0;
    for (int i = 0; i < L - 1; ++i) {
        const int32_t sampled = sample_row(i);
        if (sampled == h_tokens[i + 1]) {
            ++accepted;
            if (use_think_bias) local_think.on_token(h_tokens[i + 1]);
        } else {
            res.accepted = accepted;
            res.next_token = sampled;
            return res;
        }
    }
    res.accepted = L - 1;
    res.next_token = sample_row(L - 1);
    return res;
}

void MuseGlimmerModel::forward_batch_verify_sampled(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
    int B, int L,
    const float* temps, const float* top_ps,
    std::mt19937* const* rngs,
    const ThinkingBudgetTracker* const* think_trackers,
    SpecVerifyResult* h_out_results,
    const int* top_ks,
    const std::vector<std::vector<std::pair<double, int32_t>>>* const* draft_dists,
    const float* min_ps,
    const DryRepetitionTracker* const* dry_trackers) {
    if (B <= 0 || L <= 0 || !h_tokens || !h_out_results) return;
    if (impl_->kvqsa_loaded || impl_->bsa_loaded) {
        for (int b = 0; b < B; ++b) {
            h_out_results[b] = forward_verify_sampled(
                h_tokens + (size_t)b * (size_t)L, L, h_positions[b],
                temps[b], top_ps[b], *rngs[b],
                think_trackers ? think_trackers[b] : nullptr,
                top_ks ? top_ks[b] : 0,
                draft_dists ? draft_dists[b] : nullptr,
                min_ps ? min_ps[b] : 0.0f,
                dry_trackers ? dry_trackers[b] : nullptr,
                h_slots[b]);
        }
        return;
    }
    const int total = B * L;
    if (pp_comm && pp_cfg.role == PpRole::Head) {
        const bool was_failed_over = pp_comm->is_failed_over();
        for (int b = 0; b < B; ++b) {
            pp_replay_slot_if_needed(h_slots[b], h_positions[b]);
        }
        if (!was_failed_over && pp_comm->is_failed_over()) {
            for (int b = 0; b < B; ++b) {
                pp_replay_slot_if_needed(h_slots[b], h_positions[b]);
            }
        }
    }
    if (pp_comm && pp_cfg.role == PpRole::Head && !pp_comm->is_failed_over()) {
        const bool use_spec_batch =
            pp_wan_cfg.effective_spec_batch(true, true) && total <= max_batch_rows_ && total <= kPpMaxBatchSize;
        if (!use_spec_batch) {
            for (int b = 0; b < B; ++b) {
                h_out_results[b] = forward_verify_sampled(
                    h_tokens + (size_t)b * (size_t)L, L, h_positions[b],
                    temps[b], top_ps[b], *rngs[b],
                    think_trackers ? think_trackers[b] : nullptr,
                    top_ks ? top_ks[b] : 0,
                    draft_dists ? draft_dists[b] : nullptr,
                    min_ps ? min_ps[b] : 0.0f,
                    dry_trackers ? dry_trackers[b] : nullptr,
                    h_slots[b]);
            }
            return;
        }
        const auto pack = pack_pp_spec_multi_slot_batch(h_tokens, h_slots, h_positions, B, L);
        for (int b = 0; b < B; ++b) {
            const int sid = h_slots[b];
            const int32_t* seq_toks = h_tokens + (size_t)b * (size_t)L;
            if (spec_ngram && sid >= 0 && sid < max_slots) {
                impl_->slot_ngram_pre_verify_len[(size_t)sid] = impl_->slot_ngram_hist[(size_t)sid].size();
                auto& h = impl_->slot_ngram_hist[(size_t)sid];
                h.insert(h.end(), seq_toks, seq_toks + L);
            }
            pp_record_slot_tokens(sid, h_positions[b], seq_toks, L);
        }
        const std::vector<uint16_t>* tap_req = impl_->df2_loaded ? &impl_->df2_tap_layers_0based : nullptr;
        std::memcpy(impl_->d_tokens.contents, pack.tokens.data(), (size_t)total * sizeof(int32_t));
        std::memcpy(impl_->d_slots.contents, pack.slot_ids.data(), (size_t)total * sizeof(int32_t));
        std::memcpy(impl_->d_positions.contents, pack.positions.data(), (size_t)total * sizeof(int32_t));
        impl_->run_forward_batch_decode(cfg, (uint32_t)total, false, pp_layer_start, pp_layer_end, true, false);
        const auto* act_ptr = reinterpret_cast<const uint16_t*>(impl_->d_hidden.contents);
        PpBatchLogitsReturnHeader lh{};
        std::vector<float> pp_logits;
        PpTapBundle remote_taps{};
        const uint64_t seq = ++pp_req_seq;
        const bool ok =
            pp_comm->send_batch_activations(
                seq, total, pack.slot_ids.data(), pack.positions.data(), kPpActFlagWantLogits, act_ptr, nullptr, tap_req) &&
            pp_comm->recv_batch_logits_return(lh, pp_logits, tap_req ? &remote_taps : nullptr) &&
            lh.req_seq == seq && lh.batch_size == total && lh.vocab_size == (uint32_t)cfg.vocab_size &&
            pp_logits.size() == (size_t)total * (size_t)cfg.vocab_size;
        if (ok) {
            if (tap_req) impl_->scatter_remote_taps(remote_taps, 0u, (uint32_t)cfg.hidden_size);
            for (int b = 0; b < B; ++b) {
                const float* slot_logits = pp_logits.data() + (size_t)b * (size_t)L * (size_t)cfg.vocab_size;
                const auto outcome = verify_pp_spec_sampled(
                    h_positions[b], h_tokens + (size_t)b * (size_t)L + 1, L - 1,
                    slot_logits, cfg.vocab_size,
                    temps[b], top_ps[b], *rngs[b], 0.0f,
                    draft_dists ? draft_dists[b] : nullptr,
                    think_trackers ? think_trackers[b] : nullptr,
                    top_ks ? top_ks[b] : 0,
                    min_ps ? min_ps[b] : 0.0f,
                    dry_trackers ? dry_trackers[b] : nullptr);
                pp_wan_telemetry.record_spec_round(L - 1, outcome.accepted, outcome.needs_rollback);
                pp_spec_gate.record_round(h_slots[b], L - 1, outcome.accepted);
                if (outcome.needs_rollback) {
                    pp_rollback_slot_state(h_slots[b], outcome.rollback_pos);
                    (void)pp_comm->send_rollback_slot(h_slots[b], outcome.rollback_pos, ++pp_req_seq);
                }
                h_out_results[b].accepted = outcome.accepted;
                h_out_results[b].next_token = outcome.next_token;
            }
            return;
        }
        PpDownstreamFailedHeader df{};
        const bool got_df = pp_comm->wait_for_downstream_failed(df);
        const uint32_t dead_rank = got_df ? df.failed_stage_rank : 1u;
        const bool truncate_beyond = got_df && (df.surviving_stages <= df.failed_stage_rank);
        if (try_pp_rebalance_on_head(dead_rank, truncate_beyond)) {
            for (int b = 0; b < B; ++b) {
                pp_rollback_slot_state(h_slots[b], h_positions[b]);
                if (spec_ngram && h_slots[b] >= 0 && h_slots[b] < max_slots) {
                    impl_->slot_ngram_hist[(size_t)h_slots[b]].resize(impl_->slot_ngram_pre_verify_len[(size_t)h_slots[b]]);
                }
            }
            for (int b = 0; b < B; ++b) {
                h_out_results[b] = forward_verify_sampled(
                    h_tokens + (size_t)b * (size_t)L, L, h_positions[b],
                    temps[b], top_ps[b], *rngs[b],
                    think_trackers ? think_trackers[b] : nullptr,
                    top_ks ? top_ks[b] : 0,
                    draft_dists ? draft_dists[b] : nullptr,
                    min_ps ? min_ps[b] : 0.0f,
                    dry_trackers ? dry_trackers[b] : nullptr,
                    h_slots[b]);
            }
            return;
        }
        if (pp_cfg.local_fallback) {
            pp_comm->mark_failed_over();
            for (int s = 0; s < (int)pp_slot_history.size(); ++s) {
                if (!pp_slot_history[(size_t)s].empty()) pp_slot_needs_replay[(size_t)s] = true;
            }
            for (int b = 0; b < B; ++b) {
                pp_rollback_slot_state(h_slots[b], h_positions[b]);
                if (spec_ngram && h_slots[b] >= 0 && h_slots[b] < max_slots) {
                    impl_->slot_ngram_hist[(size_t)h_slots[b]].resize(impl_->slot_ngram_pre_verify_len[(size_t)h_slots[b]]);
                }
                pp_replay_slot_if_needed(h_slots[b], h_positions[b]);
            }
        } else {
            throw std::runtime_error("PP downstream batched speculative sampled verify handoff failed");
        }
    }
    (void)draft_dists;
    const bool packed_verify = (B > 1 && total <= max_batch_rows_);
    if (packed_verify) {
        std::vector<int32_t> pack_slots((size_t)total);
        std::vector<int32_t> pack_pos((size_t)total);
        for (int b = 0; b < B; ++b) {
            const int sid = h_slots[b];
            const int32_t* seq_toks = h_tokens + (size_t)b * (size_t)L;
            if (spec_ngram && sid >= 0 && sid < max_slots) {
                impl_->slot_ngram_pre_verify_len[(size_t)sid] = impl_->slot_ngram_hist[(size_t)sid].size();
                auto& h = impl_->slot_ngram_hist[(size_t)sid];
                h.insert(h.end(), seq_toks, seq_toks + L);
            }
            for (int j = 0; j < L; ++j) {
                pack_slots[(size_t)(b * L + j)] = sid;
                pack_pos[(size_t)(b * L + j)] = h_positions[b] + j;
            }
        }
        std::memcpy(impl_->d_tokens.contents, h_tokens, (size_t)total * sizeof(int32_t));
        std::memcpy(impl_->d_slots.contents, pack_slots.data(), (size_t)total * sizeof(int32_t));
        std::memcpy(impl_->d_positions.contents, pack_pos.data(), (size_t)total * sizeof(int32_t));
        impl_->run_forward_batch_decode(cfg, (uint32_t)total, false, 0, -1, true, true, 0u, nullptr, profile_stages);
    }
    for (int b = 0; b < B; ++b) {
        const int sid = h_slots[b];
        const int32_t* seq_toks = h_tokens + (size_t)b * (size_t)L;
        SpecVerifyResult res{};
        const float* logits_ptr = nullptr;
        if (packed_verify) {
            logits_ptr = reinterpret_cast<const float*>(impl_->d_logits_f32.contents) +
                         (size_t)(b * L) * (size_t)cfg.vocab_size;
        } else {
            if (spec_ngram && sid >= 0 && sid < max_slots) {
                impl_->slot_ngram_pre_verify_len[(size_t)sid] = impl_->slot_ngram_hist[(size_t)sid].size();
                auto& h = impl_->slot_ngram_hist[(size_t)sid];
                h.insert(h.end(), seq_toks, seq_toks + L);
            }
            std::memcpy(impl_->d_tokens.contents, seq_toks, (size_t)L * sizeof(int32_t));
            impl_->run_forward_single_slot(cfg, (uint32_t)L, (uint32_t)h_positions[b], (uint32_t)sid,
                                           true, false, profile_stages, (uint32_t)(b * L));
            logits_ptr = reinterpret_cast<const float*>(impl_->d_logits_f32.contents);
        }
        ThinkingBudgetTracker local_think = (think_trackers && think_trackers[b]) ? *think_trackers[b] : ThinkingBudgetTracker{};
        const bool use_think_bias = (local_think.budget > 0 && local_think.end_message_id >= 0);
        const DryRepetitionTracker* dry_t = dry_trackers ? dry_trackers[b] : nullptr;
        const bool use_dry = (dry_t && dry_t->enabled());
        std::vector<std::pair<int32_t, float>> dry_pens;
        const int tk = top_ks ? top_ks[b] : 0;
        const float mp = min_ps ? min_ps[b] : 0.0f;
        auto sample_row = [&](int row_idx) -> int32_t {
            const float* row = logits_ptr + (size_t)row_idx * (size_t)cfg.vocab_size;
            const float tb = use_think_bias ? local_think.end_message_bias() : 0.0f;
            const int32_t btok = (tb > 0.0f) ? local_think.end_message_id : -1;
            const std::vector<std::pair<int32_t, float>>* dp = nullptr;
            if (use_dry) {
                dry_t->compute_penalties(seq_toks + 1, row_idx, dry_pens);
                if (!dry_pens.empty()) dp = &dry_pens;
            }
            return sample_token(row, cfg.vocab_size, temps[b], top_ps[b], *rngs[b], 0.0f, btok, tb, tk, mp, dp);
        };
        int accepted = 0;
        bool mismatched = false;
        for (int i = 0; i < L - 1; ++i) {
            const int32_t sampled = sample_row(i);
            if (sampled == seq_toks[i + 1]) {
                ++accepted;
                if (use_think_bias) local_think.on_token(seq_toks[i + 1]);
            } else {
                res.accepted = accepted;
                res.next_token = sampled;
                mismatched = true;
                break;
            }
        }
        if (!mismatched) {
            res.accepted = L - 1;
            res.next_token = sample_row(L - 1);
        }
        h_out_results[b] = res;
    }
}

void MuseGlimmerModel::run_pp_worker_loop() {
    if (!pp_comm || (pp_cfg.role != PpRole::Worker && pp_cfg.role != PpRole::Tail)) return;
    fprintf(stderr, "[warpgrid-pp] MuseGlimmer Metal %s ready on layers %d-%d\n",
            pp_role_name(pp_cfg.role), pp_layer_start, pp_layer_end);
    auto reconnect_upstream = [&]() -> bool {
        fprintf(stderr, "[warpgrid-pp] upstream connection lost on %s; waiting for bypassed upstream reconnection...\n",
                pp_role_name(pp_cfg.role));
        if (!pp_comm->accept_upstream_reconnection()) return false;
        fprintf(stderr, "[warpgrid-pp] accepted bypassed upstream reconnection on %s\n",
                pp_role_name(pp_cfg.role));
        return true;
    };
    auto handle_downstream_failure = [&](uint64_t failed_req_seq) -> bool {
        PpDownstreamFailedHeader df{};
        if (pp_comm->consume_downstream_failed(df)) {
            return pp_comm->send_downstream_failed(df.req_seq, df.failed_stage_rank, df.surviving_stages);
        }
        const uint32_t dead_rank = pp_comm->downstream_stage_rank();
        if (pp_comm->bypass_direct_downstream_on_failure()) {
            const uint32_t surviving = pp_comm->local_info().stage_rank + pp_comm->active_stage_count();
            return pp_comm->send_downstream_failed(failed_req_seq, dead_rank, surviving);
        }
        return pp_comm->send_downstream_failed(failed_req_seq, dead_rank, dead_rank);
    };
    for (;;) {
        PpMsgType mt{};
        PpActivationHeader ah{};
        std::vector<uint16_t> act;
        PpResetSlotMsg rst{};
        PpRollbackSlotMsg rb{};
        PpHeartbeatMsg hb{};
        PpBatchActivationMsg batch{};
        PpSamplingParams sp{};
        std::vector<PpAssignLayersHeader> assign_chain;
        std::vector<uint16_t> rx_taps;
        if (!pp_comm->recv_next_upstream_message(mt, &ah, &act, &rst, &rb, &hb, &batch, -1, &sp, &assign_chain, &rx_taps)) {
            if (!reconnect_upstream()) break;
            continue;
        }
        if (mt == PpMsgType::PP_MSG_SHUTDOWN) {
            if (pp_cfg.role == PpRole::Worker) (void)pp_comm->send_shutdown();
            break;
        }
        if (mt == PpMsgType::PP_MSG_ASSIGN_LAYERS) {
            PpAssignLayersHeader assigned{};
            const bool ok = pp_comm->apply_rebalance_assignment(
                assign_chain, assigned,
                [&](int ls, int le, bool promoted_to_tail, uint64_t& mu, uint64_t& mt_bytes) -> bool {
                    if (promoted_to_tail) pp_cfg.role = PpRole::Tail;
                    pp_cfg.layer_start = ls;
                    pp_cfg.layer_end = le;
                    if (!load_pp_layer_range(ls, le, pp_cfg.role == PpRole::Tail, mu, mt_bytes)) {
                        return false;
                    }
                    for (int s = 0; s < max_slots; ++s) {
                        reset_cache_kv_only(s);
                    }
                    return true;
                });
            if (!ok) break;
            fprintf(stderr, "[warpgrid-pp] MuseGlimmer Metal rebalanced to %s on layers %d-%d\n",
                    pp_role_name(pp_cfg.role), pp_layer_start, pp_layer_end);
            continue;
        }
        if (mt == PpMsgType::PP_MSG_HEARTBEAT) {
            (void)pp_comm->send_heartbeat_ack(hb.seq);
            continue;
        }
        if (mt == PpMsgType::PP_MSG_RESET_SLOT) {
            reset_cache(rst.slot_id);
            if (pp_cfg.role == PpRole::Worker) (void)pp_comm->send_reset_slot(rst.slot_id, rst.req_seq);
            continue;
        }
        if (mt == PpMsgType::PP_MSG_ROLLBACK_SLOT) {
            if (pp_cfg.role == PpRole::Worker) {
                (void)pp_comm->send_rollback_slot(rb.slot_id, rb.new_pos, rb.req_seq);
            }
            continue;
        }
        if (mt == PpMsgType::PP_MSG_ACTIVATIONS) {
            const bool is_tail = (pp_cfg.role == PpRole::Tail);
            const bool want_logits = (ah.flags & kPpActFlagWantLogits) != 0u;
            const bool tail_sample = (ah.flags & kPpActFlagTailSample) != 0u;
            const bool all_logits = (ah.flags & kPpActFlagAllLogits) != 0u;
            const int max_L = max_batch_rows_;
            const int max_T_cap = std::max(max_batch_tokens, max_L);
            if (ah.T <= 0 || ah.T > max_T_cap || ah.num_streams != 1u ||
                ah.hidden_dim != (uint32_t)cfg.hidden_size ||
                ah.slot_id < 0 || ah.slot_id >= max_slots ||
                ah.pos < 0 || ah.pos + ah.T > max_seq_len ||
                (is_tail && all_logits && ah.T > max_L) ||
                act.size() != (size_t)ah.T * (size_t)cfg.hidden_size) {
                fprintf(stderr, "[warpgrid-pp] invalid activation shape/slot (T=%d pos=%d slot=%d)\n",
                        ah.T, ah.pos, ah.slot_id);
                break;
            }
            std::vector<uint16_t> local_taps;
            for (uint16_t lid : rx_taps) {
                if ((int)lid >= pp_layer_start && (int)lid <= pp_layer_end) {
                    local_taps.push_back(lid);
                }
            }
            if (!local_taps.empty()) {
                impl_->ensure_pp_taps_buffer(local_taps.size() * (size_t)ah.T * (size_t)cfg.hidden_size * 2u);
            }
            std::memcpy(impl_->d_hidden.contents, act.data(), act.size() * sizeof(uint16_t));
            impl_->run_forward_single_slot(cfg, (uint32_t)ah.T, (uint32_t)ah.pos, (uint32_t)ah.slot_id,
                                           all_logits, is_tail && !want_logits && !tail_sample, false, 0u,
                                           pp_layer_start, pp_layer_end, false, is_tail,
                                           local_taps.empty() ? nullptr : &local_taps);
            PpTapBundle local_bundle{};
            if (!local_taps.empty()) {
                impl_->collect_local_pp_taps(local_taps, (uint32_t)ah.T, (uint32_t)cfg.hidden_size, local_bundle);
            }
            if (is_tail) {
                const int n_rows = all_logits ? ah.T : 1;
                const PpTapBundle* tap_out = local_bundle.empty() ? nullptr : &local_bundle;
                bool sent_ok = false;
                if (want_logits) {
                    const auto* lp = reinterpret_cast<const float*>(impl_->d_logits_f32.contents);
                    sent_ok = pp_comm->send_logits_return(ah.req_seq, ah.slot_id, n_rows, (uint32_t)cfg.vocab_size, lp, tap_out);
                } else if (tail_sample) {
                    const auto* lp = reinterpret_cast<const float*>(impl_->d_logits_f32.contents);
                    const int32_t tok = pp_sample_token(lp, cfg.vocab_size, sp, cfg.final_logit_softcapping);
                    sent_ok = pp_comm->send_token_return(ah.req_seq, ah.slot_id, tok, ah.T, nullptr, 1, tap_out);
                } else {
                    const auto* tp = reinterpret_cast<const int32_t*>(impl_->d_out_ids.contents);
                    sent_ok = pp_comm->send_token_return(ah.req_seq, ah.slot_id, tp[0], ah.T,
                                                         n_rows > 1 ? tp : nullptr, n_rows, tap_out);
                }
                if (!sent_ok) {
                    if (!reconnect_upstream()) break;
                    continue;
                }
            } else {
                const auto* out_ptr = reinterpret_cast<const uint16_t*>(impl_->d_hidden.contents);
                if (!pp_comm->send_activations(ah.req_seq, ah.slot_id, ah.pos, ah.T, ah.flags, out_ptr,
                                               tail_sample ? &sp : nullptr,
                                               rx_taps.empty() ? nullptr : &rx_taps)) {
                    if (!handle_downstream_failure(ah.req_seq) && !reconnect_upstream()) break;
                    continue;
                }
                PpTapBundle merged_taps{};
                if (want_logits) {
                    PpLogitsReturnHeader lh{};
                    std::vector<float> h_logits;
                    if (!pp_comm->recv_logits_return(lh, h_logits, &merged_taps)) {
                        if (!handle_downstream_failure(ah.req_seq) && !reconnect_upstream()) break;
                        continue;
                    }
                    merged_taps.append_bundle(local_bundle);
                    if (!pp_comm->send_logits_return(lh.req_seq, lh.slot_id, lh.num_rows, lh.vocab_size, h_logits.data(),
                                                     merged_taps.empty() ? nullptr : &merged_taps)) {
                        if (!reconnect_upstream()) break;
                        continue;
                    }
                } else {
                    PpTokenReturnMsg tr{};
                    std::vector<int32_t> extra;
                    if (!pp_comm->recv_token_return(tr, &extra, &merged_taps)) {
                        if (!handle_downstream_failure(ah.req_seq) && !reconnect_upstream()) break;
                        continue;
                    }
                    merged_taps.append_bundle(local_bundle);
                    if (!pp_comm->send_token_return(tr.req_seq, tr.slot_id, tr.token_id, tr.accepted_len,
                                                    extra.empty() ? nullptr : extra.data(), tr.num_tokens,
                                                    merged_taps.empty() ? nullptr : &merged_taps)) {
                        if (!reconnect_upstream()) break;
                        continue;
                    }
                }
            }
        } else if (mt == PpMsgType::PP_MSG_BATCH_ACTIVATIONS) {
            const bool is_tail = (pp_cfg.role == PpRole::Tail);
            const bool want_logits = (batch.hdr.flags & kPpActFlagWantLogits) != 0u;
            const bool tail_sample = (batch.hdr.flags & kPpActFlagTailSample) != 0u;
            const int B = batch.hdr.batch_size;
            bool valid = (B >= 1 && B <= max_batch_rows_ && B <= kPpMaxBatchSize &&
                          batch.hdr.num_streams == 1u &&
                          batch.hdr.hidden_dim == (uint32_t)cfg.hidden_size &&
                          (int)batch.slot_ids.size() == B &&
                          (int)batch.positions.size() == B &&
                          (!tail_sample || (int)batch.sample_params.size() == B) &&
                          batch.data.size() == (size_t)B * (size_t)cfg.hidden_size);
            if (valid) {
                for (int b = 0; b < B; ++b) {
                    if (batch.slot_ids[(size_t)b] < 0 || batch.slot_ids[(size_t)b] >= max_slots ||
                        batch.positions[(size_t)b] < 0 || batch.positions[(size_t)b] >= max_seq_len) {
                        valid = false;
                        break;
                    }
                }
            }
            if (!valid) {
                fprintf(stderr, "[warpgrid-pp] invalid batch activation shape/slot (B=%d)\n", B);
                break;
            }
            std::vector<uint16_t> local_taps;
            for (uint16_t lid : batch.tap_layer_ids) {
                if ((int)lid >= pp_layer_start && (int)lid <= pp_layer_end) {
                    local_taps.push_back(lid);
                }
            }
            if (!local_taps.empty()) {
                impl_->ensure_pp_taps_buffer(local_taps.size() * (size_t)B * (size_t)cfg.hidden_size * 2u);
            }
            std::memcpy(impl_->d_hidden.contents, batch.data.data(), batch.data.size() * sizeof(uint16_t));
            std::memcpy(impl_->d_slots.contents, batch.slot_ids.data(), (size_t)B * sizeof(int32_t));
            std::memcpy(impl_->d_positions.contents, batch.positions.data(), (size_t)B * sizeof(int32_t));
            impl_->run_forward_batch_decode(cfg, (uint32_t)B, is_tail && !want_logits && !tail_sample,
                                            pp_layer_start, pp_layer_end, false, is_tail, 0u,
                                            local_taps.empty() ? nullptr : &local_taps);
            PpTapBundle local_bundle{};
            if (!local_taps.empty()) {
                impl_->collect_local_pp_taps(local_taps, (uint32_t)B, (uint32_t)cfg.hidden_size, local_bundle);
            }
            if (is_tail) {
                const PpTapBundle* tap_out = local_bundle.empty() ? nullptr : &local_bundle;
                bool sent_ok = false;
                if (want_logits) {
                    const auto* lp = reinterpret_cast<const float*>(impl_->d_logits_f32.contents);
                    sent_ok = pp_comm->send_batch_logits_return(batch.hdr.req_seq, B, (uint32_t)cfg.vocab_size, lp, tap_out);
                } else if (tail_sample) {
                    const auto* lp = reinterpret_cast<const float*>(impl_->d_logits_f32.contents);
                    std::vector<int32_t> toks((size_t)B);
                    for (int b = 0; b < B; ++b) {
                        toks[(size_t)b] = pp_sample_token(
                            lp + (size_t)b * (size_t)cfg.vocab_size, cfg.vocab_size,
                            batch.sample_params[(size_t)b], cfg.final_logit_softcapping);
                    }
                    sent_ok = pp_comm->send_batch_token_return(batch.hdr.req_seq, B, toks.data(), tap_out);
                } else {
                    const auto* tp = reinterpret_cast<const int32_t*>(impl_->d_out_ids.contents);
                    sent_ok = pp_comm->send_batch_token_return(batch.hdr.req_seq, B, tp, tap_out);
                }
                if (!sent_ok) {
                    if (!reconnect_upstream()) break;
                    continue;
                }
            } else {
                const auto* out_ptr = reinterpret_cast<const uint16_t*>(impl_->d_hidden.contents);
                if (!pp_comm->send_batch_activations(batch.hdr.req_seq, B, batch.slot_ids.data(),
                                                     batch.positions.data(), batch.hdr.flags, out_ptr,
                                                     tail_sample ? batch.sample_params.data() : nullptr,
                                                     batch.tap_layer_ids.empty() ? nullptr : &batch.tap_layer_ids)) {
                    if (!handle_downstream_failure(batch.hdr.req_seq) && !reconnect_upstream()) break;
                    continue;
                }
                PpTapBundle merged_taps{};
                if (want_logits) {
                    PpBatchLogitsReturnHeader lh{};
                    std::vector<float> h_logits;
                    if (!pp_comm->recv_batch_logits_return(lh, h_logits, &merged_taps)) {
                        if (!handle_downstream_failure(batch.hdr.req_seq) && !reconnect_upstream()) break;
                        continue;
                    }
                    merged_taps.append_bundle(local_bundle);
                    if (!pp_comm->send_batch_logits_return(lh.req_seq, lh.batch_size, lh.vocab_size, h_logits.data(),
                                                           merged_taps.empty() ? nullptr : &merged_taps)) {
                        if (!reconnect_upstream()) break;
                        continue;
                    }
                } else {
                    PpBatchTokenReturnHeader th{};
                    std::vector<int32_t> toks;
                    if (!pp_comm->recv_batch_token_return(th, toks, &merged_taps)) {
                        if (!handle_downstream_failure(batch.hdr.req_seq) && !reconnect_upstream()) break;
                        continue;
                    }
                    merged_taps.append_bundle(local_bundle);
                    if (!pp_comm->send_batch_token_return(th.req_seq, th.batch_size, toks.data(),
                                                          merged_taps.empty() ? nullptr : &merged_taps)) {
                        if (!reconnect_upstream()) break;
                        continue;
                    }
                }
            }
        }
    }
}

void MuseGlimmerModel::reset_profile() {
    impl_->prof = Impl::StageProfile{};
}

void MuseGlimmerModel::print_profile() const {
    const auto& prof = impl_->prof;
    if (prof.steps <= 0) return;
    const double n = (double)prof.steps;
    const double tot = prof.embed_ms + prof.norm_ms + prof.qkvg_ms + prof.attn_ms +
                       prof.oproj_ms + prof.mlp_gu_ms + prof.mlp_dn_ms + prof.lm_head_ms;
    printf("[profile] MuseGlimmer Metal 4.0 (%d steps, avg %.2f ms/step):\n"
           "  embed=%.2f ms (%.1f%%)  norm=%.2f ms (%.1f%%)  qkvg=%.2f ms (%.1f%%)  attn=%.2f ms (%.1f%%)\n"
           "  oproj=%.2f ms (%.1f%%)  mlp_gu=%.2f ms (%.1f%%)  mlp_dn=%.2f ms (%.1f%%)  lm_head=%.2f ms (%.1f%%)\n",
           prof.steps, tot / n,
           prof.embed_ms / n, 100.0 * prof.embed_ms / std::max(tot, 1e-9),
           prof.norm_ms / n, 100.0 * prof.norm_ms / std::max(tot, 1e-9),
           prof.qkvg_ms / n, 100.0 * prof.qkvg_ms / std::max(tot, 1e-9),
           prof.attn_ms / n, 100.0 * prof.attn_ms / std::max(tot, 1e-9),
           prof.oproj_ms / n, 100.0 * prof.oproj_ms / std::max(tot, 1e-9),
           prof.mlp_gu_ms / n, 100.0 * prof.mlp_gu_ms / std::max(tot, 1e-9),
           prof.mlp_dn_ms / n, 100.0 * prof.mlp_dn_ms / std::max(tot, 1e-9),
           prof.lm_head_ms / n, 100.0 * prof.lm_head_ms / std::max(tot, 1e-9));
}

void MuseGlimmerModel::draft_tokens(int32_t anchor_tok, int anchor_pos, int num_draft, int32_t* h_out_drafts, int slot_id) {
    draft_tokens(anchor_tok, anchor_pos, num_draft, h_out_drafts, slot_id, nullptr, nullptr);
}

void MuseGlimmerModel::draft_tokens_batch(
    const int32_t* h_anchors, const int32_t* h_pos, const int32_t* h_slots,
    int B_seq, int num_draft, int32_t* h_out_drafts) {
    draft_tokens_batch(h_anchors, h_pos, h_slots, B_seq, num_draft, h_out_drafts, nullptr, nullptr);
}

void MuseGlimmerModel::forward_verify_greedy(const int32_t* h_tokens, int L, int start_pos, int32_t* h_out_tokens) {
    forward_verify_greedy(h_tokens, L, start_pos, h_out_tokens, 0);
}

SpecVerifyResult MuseGlimmerModel::forward_verify_sampled(
    const int32_t* h_tokens, int L, int start_pos,
    float temp, float top_p, std::mt19937& rng,
    const std::vector<std::vector<std::pair<double, int32_t>>>* draft_dists,
    int slot_id, int top_k) {
    return forward_verify_sampled(
        h_tokens, L, start_pos, temp, top_p, rng,
        static_cast<const ThinkingBudgetTracker*>(nullptr),
        top_k, draft_dists, 0.0f, nullptr, slot_id);
}

}
