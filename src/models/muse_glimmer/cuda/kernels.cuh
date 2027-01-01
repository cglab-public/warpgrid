#pragma once
#include "cuda/gqa_kv_quant.cuh"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace ink {

void launch_mg_embed_norm_nvfp4(
    const int32_t* d_tokens,
    const uint8_t* w_fp4,
    const uint8_t* w_sc,
    float global_scale,
    __nv_bfloat16* out,
    int T,
    int D,
    int vocab_size,
    float eps,
    cudaStream_t stream,
    const int32_t* d_real_T = nullptr);

void launch_mg_rmsnorm(
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    __nv_bfloat16* out,
    int rows,
    int D,
    float eps,
    bool centered,
    cudaStream_t stream,
    __half* out_half_scaled = nullptr,
    uint8_t* out_fp4 = nullptr,
    uint8_t* out_sc_swiz = nullptr,
    int M_pad = 0,
    int M_s_pad = 0,
    const int32_t* d_real_rows = nullptr,
    bool swiz_fast = false);

void launch_mg_centered_rmsnorm_residual_add(
    const __nv_bfloat16* sub_out,
    const __nv_bfloat16* w,
    __nv_bfloat16* residual,
    int rows,
    int D,
    float eps,
    cudaStream_t stream);

void launch_mg_post_norm_res_pre_norm(
    const __nv_bfloat16* sub_out,
    const __nv_bfloat16* post_w,
    __nv_bfloat16* residual,
    const __nv_bfloat16* next_w,
    __nv_bfloat16* next_norm_out,
    int rows,
    int D,
    float post_eps,
    float next_eps,
    bool next_centered,
    cudaStream_t stream,
    __nv_bfloat16* aux_tap_out = nullptr,
    __half* next_norm_half_scaled = nullptr,
    bool fast_reg_cache = false,
    uint8_t* next_norm_fp4 = nullptr,
    uint8_t* next_norm_sc_swiz = nullptr,
    int M_pad = 0,
    int M_s_pad = 0,
    const int32_t* d_real_rows = nullptr,
    bool last_row_only = false,
    bool swiz_fast = false,
    uint8_t* next_norm_row_fp4 = nullptr,
    uint8_t* next_norm_row_sc = nullptr,
    float fp4_act_pre_scale = 1.0f,
    float* next_norm_inv_alpha = nullptr);

void launch_mg_post_norm_res_pre_norm_splitk(
    const float* splitk_buf,
    int split_k,
    float out_scale,
    const __nv_bfloat16* post_w,
    __nv_bfloat16* residual,
    const __nv_bfloat16* next_w,
    __nv_bfloat16* next_norm_out,
    int rows,
    int D,
    float post_eps,
    float next_eps,
    bool next_centered,
    cudaStream_t stream,
    __nv_bfloat16* aux_tap_out = nullptr,
    __half* next_norm_half_scaled = nullptr,
    uint8_t* next_norm_fp4 = nullptr,
    uint8_t* next_norm_sc = nullptr,
    float fp4_act_pre_scale = 1.0f,
    const float* sk_row_scale = nullptr,
    float* next_norm_inv_alpha = nullptr);

void launch_mg_init_v3_carveout();

void launch_mg_bf16_to_scaled_half(
    const __nv_bfloat16* src_bf16,
    __half* dst_half,
    int M,
    int K,
    cudaStream_t stream);

void launch_mg_nvfp4_gemv(
    const __nv_bfloat16* x,
    const uint8_t* w_fp4,
    const uint8_t* w_sc,
    float global_scale,
    __nv_bfloat16* y,
    int M,
    int N,
    int K,
    cudaStream_t stream,
    int t1_gemv_fast = 0,
    int sm_count = 188);

void launch_mg_nvfp4_gemv_qkvg(
    const __nv_bfloat16* x,
    const uint8_t* wq_fp4, const uint8_t* wq_sc, float gsq, int Nq, __nv_bfloat16* yq,
    const uint8_t* wk_fp4, const uint8_t* wk_sc, float gsk, int Nk, __nv_bfloat16* yk,
    const uint8_t* wv_fp4, const uint8_t* wv_sc, float gsv, int Nv, __nv_bfloat16* yv,
    const uint8_t* wg_fp4, const uint8_t* wg_sc, float gsg, int Ng, __nv_bfloat16* yg,
    int M,
    int K,
    cudaStream_t stream,
    int pipe_mode = 0,
    int t1_gemv_fast = 0,
    int sm_count = 188,
    float* splitk_buf = nullptr,
    size_t splitk_buf_floats = 0,
    const __half* x_half_scaled = nullptr,
    bool coal256_v2 = false,
    bool coal256_v3 = false);

void launch_mg_nvfp4_gate_up_swiglu(
    const __nv_bfloat16* x,
    const uint8_t* wg_fp4, const uint8_t* wg_sc, float gsg,
    const uint8_t* wu_fp4, const uint8_t* wu_sc, float gsu,
    __nv_bfloat16* out,
    int M,
    int inter,
    int K,
    cudaStream_t stream,
    int pipe_mode = 0,
    int t1_gemv_fast = 0,
    int sm_count = 188,
    const __half* x_half_scaled = nullptr,
    __half* out_half_scaled = nullptr,
    bool coal256_v2 = false,
    float* gate_up_splitk_buf = nullptr,
    size_t gate_up_splitk_floats = 0,
    bool coal256_v3 = false);

void launch_mg_nvfp4_gate_up_swiglu_quant_nvfp4_swiz(
    const __half* x_half_scaled,
    const uint8_t* wg_fp4, const uint8_t* wg_sc, float gsg,
    const uint8_t* wu_fp4, const uint8_t* wu_sc, float gsu,
    float* gate_up_splitk_buf,
    size_t gate_up_splitk_floats,
    uint8_t* out_fp4,
    uint8_t* out_sc_swiz,
    int M,
    int M_pad,
    int M_s_pad,
    int inter,
    int K,
    cudaStream_t stream);

void launch_mg_quant_bf16_to_nvfp4_rowwise(
    const __nv_bfloat16* x,
    uint8_t* out_fp4,
    uint8_t* out_sc,
    int M,
    int K,
    cudaStream_t stream,
    float act_pre_scale = 1.0f,
    float* out_row_inv_alpha = nullptr);

void launch_mg_nvfp4_gate_up_swiglu_w4a4_tc(
    const __nv_bfloat16* x_bf16,
    uint8_t* x_fp4_scratch,
    uint8_t* x_sc_scratch,
    const uint8_t* wg_fp4, const uint8_t* wg_sc, float gsg,
    const uint8_t* wu_fp4, const uint8_t* wu_sc, float gsu,
    uint8_t* act_fp4_out,
    uint8_t* act_sc_out,
    __nv_bfloat16* act_bf16_out,
    int M,
    int inter,
    int K,
    cudaStream_t stream,
    float* gate_up_splitk_buf = nullptr,
    size_t gate_up_splitk_floats = 0,
    float x_act_pre_scale = 1.0f,
    float out_act_pre_scale = 1.0f,
    float* x_row_scale = nullptr);

void launch_mg_nvfp4_w4a4_tc_gemm(
    const uint8_t* x_fp4,
    const uint8_t* x_sc,
    const uint8_t* w_fp4,
    const uint8_t* w_sc,
    float global_scale,
    __nv_bfloat16* y_bf16,
    float* splitk_buf,
    size_t splitk_buf_floats,
    int M,
    int N,
    int K,
    cudaStream_t stream,
    int* unreduced_sk_out = nullptr,
    const float* row_scale = nullptr);

void launch_mg_nvfp4_qkvg_w4a4_tc(
    const uint8_t* x_fp4,
    const uint8_t* x_sc,
    const uint8_t* wq_fp4, const uint8_t* wq_sc, float gsq, int Qdim, __nv_bfloat16* q_out,
    const uint8_t* wk_fp4, const uint8_t* wk_sc, float gsk, int KVdim, __nv_bfloat16* k_out,
    const uint8_t* wv_fp4, const uint8_t* wv_sc, float gsv, int Vdim, __nv_bfloat16* v_out,
    const uint8_t* wg_fp4, const uint8_t* wg_sc, float gsg, int Gdim, __nv_bfloat16* g_out,
    float* splitk_buf,
    size_t splitk_buf_floats,
    int M,
    int K,
    cudaStream_t stream,
    const float* row_scale = nullptr);

void launch_mg_nvfp4_lm_head_softcap_w4a4_tc(
    const uint8_t* x_fp4,
    const uint8_t* x_sc,
    const uint8_t* w_fp4,
    const uint8_t* w_sc,
    float global_scale,
    float output_multiplier,
    float softcap,
    float* logits_out,
    int M,
    int V,
    int K,
    cudaStream_t stream,
    const float* row_scale = nullptr);

void launch_mg_swiglu(
    const __nv_bfloat16* gate,
    const __nv_bfloat16* up,
    __nv_bfloat16* out,
    int n,
    cudaStream_t stream);

void launch_mg_qk_norm_rope_kv_write(
    __nv_bfloat16* q,
    const __nv_bfloat16* k_in,
    const __nv_bfloat16* v_in,
    __nv_bfloat16* k_cache,
    __nv_bfloat16* v_cache,
    const int32_t* d_start_pos,
    int start_pos_fallback,
    int T,
    int Hq,
    int Hkv,
    int HD,
    int kv_cap,
    float rope_theta,
    float eps,
    float qk_scale_factor,
    cudaStream_t stream,
    const float* d_inv_freq = nullptr,
    bool fast_1warp = false,
    const int32_t* d_real_T = nullptr);

void launch_mg_qk_norm_rope_kv_write_batch(
    __nv_bfloat16* q,
    const __nv_bfloat16* k_in,
    const __nv_bfloat16* v_in,
    __nv_bfloat16* const* d_k_caches,
    __nv_bfloat16* const* d_v_caches,
    const int32_t* d_positions,
    int B,
    int Hq,
    int Hkv,
    int HD,
    int kv_cap,
    float rope_theta,
    float eps,
    float qk_scale_factor,
    cudaStream_t stream,
    const float* d_inv_freq = nullptr);

struct MuseGlimmerCudaAttnSplitkScratch {
    float* m = nullptr;
    float* l = nullptr;
    float* o = nullptr;
    int max_rows = 0;
    int max_Hq = 0;
    int max_splits = 0;
};

void launch_mg_attn_gated(
    const __nv_bfloat16* q,
    const __nv_bfloat16* gate,
    const __nv_bfloat16* k_cache,
    const __nv_bfloat16* v_cache,
    __nv_bfloat16* out,
    const int32_t* d_start_pos,
    int start_pos_fallback,
    int T,
    int Hq,
    int Hkv,
    int HD,
    int kv_cap,
    int sliding_window,
    cudaStream_t stream,
    const MuseGlimmerCudaAttnSplitkScratch* splitk = nullptr,
    int t1_attn_fast = 0,
    bool prefill_fast = false,
    const int32_t* d_real_T = nullptr,
    uint8_t* out_fp4 = nullptr,
    uint8_t* out_sc_swiz = nullptr,
    int M_pad = 0,
    int M_s_pad = 0,
    int fa2_v2_mode = 0,
    int gate_row_stride = 0,
    float gate_scale = 1.0f,
    int q_row_stride = 0);

void launch_mg_attn_gated_verify_splitk_tc(
    const __nv_bfloat16* q,
    const __nv_bfloat16* gate,
    const __nv_bfloat16* k_cache,
    const __nv_bfloat16* v_cache,
    __nv_bfloat16* out,
    const MuseGlimmerCudaAttnSplitkScratch* splitk,
    const int32_t* d_start_pos,
    int start_pos_fallback,
    int T,
    int Hq,
    int Hkv,
    int HD,
    int kv_cap,
    int sliding_window,
    int num_splits,
    cudaStream_t stream,
    bool pipe_kv = false,
    __half* out_half_scaled = nullptr);

void launch_mg_df2_block_attn_splitk_tc(
    const __nv_bfloat16* q_blk,
    const __nv_bfloat16* k_blk,
    const __nv_bfloat16* v_blk,
    const __nv_bfloat16* k_cache,
    const __nv_bfloat16* v_cache,
    float* d_part_o,
    float* d_part_ml,
    __nv_bfloat16* out,
    const int32_t* d_anchor_pos,
    int blk,
    int cap,
    int window_size,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    cudaStream_t stream);

void launch_mg_attn_gated_batch(
    const __nv_bfloat16* q,
    const __nv_bfloat16* gate,
    __nv_bfloat16* const* d_k_caches,
    __nv_bfloat16* const* d_v_caches,
    __nv_bfloat16* out,
    const int32_t* d_positions,
    int B,
    int Hq,
    int Hkv,
    int HD,
    int kv_cap,
    int sliding_window,
    cudaStream_t stream,
    const MuseGlimmerCudaAttnSplitkScratch* splitk = nullptr,
    int batch_attn_fast = 0,
    int sm_count = 188,
    __half* out_half_scaled = nullptr,
    uint8_t* out_fp4 = nullptr,
    uint8_t* out_sc = nullptr,
    bool* wrote_fp4_out = nullptr,
    float fp4_act_pre_scale = 1.0f);

void launch_mg_nvfp4_lm_head_softcap(
    const __nv_bfloat16* x,
    const uint8_t* w_fp4,
    const uint8_t* w_sc,
    float global_scale,
    float output_multiplier,
    float softcap,
    float* logits_out,
    int M,
    int V,
    int K,
    cudaStream_t stream,
    int pipe_mode = 0,
    int t1_gemv_fast = 0,
    int sm_count = 188,
    const __half* x_half_scaled = nullptr,
    bool coal256_v2 = false,
    bool coal256_v3 = false);

void launch_mg_nvfp4_lm_head_argmax(
    const __nv_bfloat16* x_bf16,
    const __half* x_half_scaled,
    const uint8_t* w_fp4,
    const uint8_t* w_sc,
    float* d_part_v,
    int32_t* d_part_i,
    int32_t* d_out_ids,
    int M,
    int V,
    int K,
    cudaStream_t stream,
    bool coal256_v3 = false);

void launch_mg_dequant_nvfp4_to_bf16(
    const uint8_t* w_fp4,
    const uint8_t* w_sc,
    float global_scale,
    __nv_bfloat16* dst_bf16,
    int N,
    int K,
    cudaStream_t stream);

void launch_mg_nvfp4_bf16_tc_gemm(
    const __nv_bfloat16* x,
    const uint8_t* w_fp4,
    const uint8_t* w_sc,
    float global_scale,
    __nv_bfloat16* y,
    int M,
    int N,
    int K,
    cudaStream_t stream,
    float* splitk_buf = nullptr,
    int pipe_mode = 0,
    size_t splitk_buf_floats = 0,
    const __half* x_half_scaled = nullptr,
    bool coal256_v2 = false,
    int max_split_k = 4,
    bool coal256_v3 = false,
    int* out_unreduced_sk = nullptr);

struct PendVerifyScalar;

void launch_mg_argmax_f32(
    const float* logits,
    int B,
    int V,
    int32_t* d_out_ids,
    cudaStream_t stream);

void launch_mg_pend_verify_scalars_f32(
    const float* logits,
    const int32_t* d_tokens,
    int B,
    int V,
    int32_t* d_out_ids,
    PendVerifyScalar* d_out_scalars,
    cudaStream_t stream);

void launch_mg_argmax_f32_t1_par(
    const float* logits,
    int V,
    float* d_part_v,
    int32_t* d_part_i,
    int32_t* d_out_ids,
    cudaStream_t stream);

void launch_mg_argmax_f32_batch_par(
    const float* logits,
    int B,
    int V,
    float* d_part_v,
    int32_t* d_part_i,
    int32_t* d_out_ids,
    cudaStream_t stream);

void launch_mg_topk16_splitv_f32(
    const float* logits,
    float* top_vals,
    int32_t* top_ids,
    const int32_t* draft_to_target,
    float* d_part_v,
    int32_t* d_part_i,
    int M,
    int V,
    cudaStream_t stream,
    int ld_v = 0);

struct MgSampleRowParams {
    float temp;
    float top_p;
    float min_p;
    int32_t top_k;
    int32_t bias_tok;
    float bias_val;
    double uniform_u;
    int32_t dry_offset;
    int32_t dry_count;
};

struct MgSampleSplitvMeta {
    float max_v;
    int32_t max_i;
    float max_excl_v;
    int32_t count;
    int32_t nonfinite;
    int32_t overflow;
};

struct MgSampleSplitvScratch {
    static constexpr int kSplits = 12;
    static constexpr int kPerSplitK = 65;
    float* cand_v = nullptr;            // [max_B * kSplits * kPerSplitK]
    int32_t* cand_i = nullptr;          // [max_B * kSplits * kPerSplitK]
    MgSampleSplitvMeta* meta = nullptr; // [max_B * kSplits]
    int max_B = 0;
};

void launch_mg_sample_f32_batch(
    const float* logits,
    int B,
    int V,
    const MgSampleRowParams* d_params,
    const int32_t* d_dry_toks,
    const float* d_dry_vals,
    int32_t* d_out_ids,
    cudaStream_t stream,
    bool radix = false,
    const MgSampleSplitvScratch* splitv = nullptr);

void launch_mg_gather_kv_ptrs(
    const int32_t* d_batch_slots,
    __nv_bfloat16* const* d_slot_k_ptrs,
    __nv_bfloat16* const* d_slot_v_ptrs,
    __nv_bfloat16** d_batch_k_ptrs,
    __nv_bfloat16** d_batch_v_ptrs,
    int B,
    int layer_begin,
    int layer_end,
    int num_layers,
    cudaStream_t stream);

void launch_mg_swizzle_nvfp4_scales(
    const uint8_t* src,
    uint8_t* dst,
    int N,
    int K_s,
    cudaStream_t stream);

void launch_mg_quant_bf16_to_nvfp4_swiz(
    const __nv_bfloat16* x,
    uint8_t* out_fp4,
    uint8_t* out_sc_swiz,
    int M,
    int M_pad,
    int M_s_pad,
    int K,
    cudaStream_t stream,
    const int32_t* d_real_M = nullptr,
    bool swiz_fast = false);

void launch_mg_swiglu_quant_nvfp4_swiz(
    const __nv_bfloat16* gate,
    const __nv_bfloat16* up,
    uint8_t* out_fp4,
    uint8_t* out_sc_swiz,
    int M,
    int M_pad,
    int M_s_pad,
    int I,
    cudaStream_t stream,
    const int32_t* d_real_M = nullptr,
    bool swiz_fast = false,
    int row_stride = 0,
    float scale_gate = 1.0f,
    float scale_up = 1.0f);

void launch_mg_swiglu_quant_nvfp4_swiz_slice(
    const __nv_bfloat16* gate_slice,
    const __nv_bfloat16* up_slice,
    uint8_t* out_fp4,
    uint8_t* out_sc_swiz,
    int M,
    int M_pad,
    int M_s_pad,
    int I_slice,
    int I_total,
    int col_offset,
    cudaStream_t stream,
    const int32_t* d_real_M = nullptr);

void launch_mg_qk_norm_rope_kv_write_qkvg(
    const __nv_bfloat16* qkvg_in,
    float scale_q,
    float scale_k,
    float scale_v,
    float scale_g,
    __nv_bfloat16* q_out,
    __nv_bfloat16* gate_out,
    __nv_bfloat16* k_cache,
    __nv_bfloat16* v_cache,
    const int32_t* d_start_pos,
    int start_pos_fallback,
    int T,
    int Hq,
    int Hkv,
    int HD,
    int kv_cap,
    float rope_theta,
    float eps,
    float qk_scale_factor,
    cudaStream_t stream,
    const float* d_inv_freq = nullptr,
    const int32_t* d_real_T = nullptr,
    int q_out_row_stride = 0);

void launch_mg_rdma_pack_bf16_signal(
    const __nv_bfloat16* src,
    uint16_t* send_arena,
    uint32_t elems,
    uint32_t slot_elems,
    uint32_t slot_mask,
    uint32_t* d_seq_counter,
    uint32_t* ctrl_elems,
    uint32_t* ctrl_doorbell,
    cudaStream_t stream);

void launch_mg_rdma_wait_add_bf16(
    const uint16_t* send_arena,
    const uint16_t* recv_arena,
    __nv_bfloat16* dst,
    uint32_t elems,
    uint32_t slot_elems,
    uint32_t slot_mask,
    const uint32_t* d_seq_counter,
    const uint32_t* ctrl_done,
    uint32_t* ctrl_abort,
    cudaStream_t stream);

void launch_mg_kvqsa_q_norm(
    __nv_bfloat16* q_idx,
    const __nv_bfloat16* q_norm_w,
    int T,
    int idx_heads,
    int idx_dim,
    float eps,
    cudaStream_t stream);

void launch_mg_kvqsa_k_compress(
    const __nv_bfloat16* k_raw,
    const __nv_bfloat16* k_norm_w,
    __nv_bfloat16* k_tail,
    __nv_bfloat16* blk_cache,
    __nv_bfloat16* tail_snaps,
    int T,
    int start_pos,
    int idx_dim,
    int compress_ratio,
    int max_blocks,
    float eps,
    bool save_snaps,
    cudaStream_t stream);

void launch_mg_kvqsa_score_blocks(
    const __nv_bfloat16* q_idx,
    const __nv_bfloat16* blk_cache,
    float* scores,
    int T,
    int start_pos,
    int max_pin0,
    int idx_heads,
    int idx_dim,
    int compress_ratio,
    int n_pin,
    cudaStream_t stream);

void launch_mg_kvqsa_topk_blocks(
    const float* scores,
    int32_t* selected_blocks,
    int T,
    int start_pos,
    int max_pin0,
    int compress_ratio,
    int n_sel,
    int n_pin,
    cudaStream_t stream);

void launch_mg_bsa_update_k_summary(
    const __nv_bfloat16* k_cache,
    __nv_bfloat16* blk_k_summary,
    int b_begin,
    int b_end,
    int Hkv,
    int HD,
    int block_size,
    int max_blocks,
    cudaStream_t stream);

void launch_mg_bsa_score_blocks(
    const __nv_bfloat16* q,
    const __nv_bfloat16* blk_k_summary,
    float* scores,
    int T,
    int start_pos,
    int max_pin0,
    int Hq,
    int Hkv,
    int HD,
    int block_size,
    int sink_blocks,
    int local_blocks,
    cudaStream_t stream);

void launch_mg_bsa_topk_blocks(
    const float* scores,
    int32_t* selected_blocks,
    int T,
    int start_pos,
    int max_pin0,
    int block_size,
    int sink_blocks,
    int top_k_blocks,
    int local_blocks,
    cudaStream_t stream);

void launch_mg_attn_gated_sparse(
    const __nv_bfloat16* q,
    const __nv_bfloat16* gate,
    const __nv_bfloat16* k_cache,
    const __nv_bfloat16* v_cache,
    const int32_t* sel_blocks,
    __nv_bfloat16* out,
    int T,
    int start_pos,
    int Hq,
    int Hkv,
    int HD,
    int compress_ratio,
    int n_sel,
    int n_pin,
    cudaStream_t stream);

void launch_mg_bf16_logits_to_f32_softcap(
    const __nv_bfloat16* logits_bf16,
    float* logits_f32,
    int M,
    int V,
    int N_pad,
    float output_multiplier,
    float softcap,
    cudaStream_t stream);

void launch_mg_attn_gated_cascade_batch(
    const __nv_bfloat16* q,
    const __nv_bfloat16* gate,
    __nv_bfloat16* const* d_k_caches,
    __nv_bfloat16* const* d_v_caches,
    __nv_bfloat16* out,
    const int32_t* d_positions,
    const int32_t* d_common_prefix_len,
    int B,
    int Hq,
    int Hkv,
    int HD,
    int kv_cap,
    int prefix_splits,
    cudaStream_t stream,
    const MuseGlimmerCudaAttnSplitkScratch* splitk,
    __half* out_half_scaled = nullptr);

void launch_mg_gather_pinforge_ptrs(
    const int32_t* d_batch_slots,
    uint8_t* const* d_slot_k_i2_ptrs,
    uint8_t* const* d_slot_v_i2_ptrs,
    __half* const* d_slot_k_sc_ptrs,
    __half* const* d_slot_v_sc_ptrs,
    __half* const* d_slot_mu_k_ptrs,
    uint8_t** d_batch_k_i2_ptrs,
    uint8_t** d_batch_v_i2_ptrs,
    __half** d_batch_k_sc_ptrs,
    __half** d_batch_v_sc_ptrs,
    __half** d_batch_mu_k_ptrs,
    int B,
    int layer_begin,
    int layer_end,
    int num_layers,
    cudaStream_t stream);

void launch_mg_pinforge_qk_norm_encode_kv(
    __nv_bfloat16* q,
    const __nv_bfloat16* k_in,
    const __nv_bfloat16* v_in,
    uint8_t* k_i2,
    uint8_t* v_i2,
    __half* k_sc,
    __half* v_sc,
    __half* mu_k,
    const int32_t* d_start_pos,
    int start_pos_fallback,
    int T,
    int Hq,
    int Hkv,
    int HD,
    int kv_cap,
    float eps,
    float qk_scale_factor,
    cudaStream_t stream);

void launch_mg_pinforge_qk_norm_encode_kv_batch(
    __nv_bfloat16* q,
    const __nv_bfloat16* k_in,
    const __nv_bfloat16* v_in,
    uint8_t* const* d_k_i2,
    uint8_t* const* d_v_i2,
    __half* const* d_k_sc,
    __half* const* d_v_sc,
    __half* const* d_mu_k,
    const int32_t* d_positions,
    int B,
    int Hq,
    int Hkv,
    int HD,
    int kv_cap,
    float eps,
    float qk_scale_factor,
    cudaStream_t stream);

void launch_mg_pinforge_attn_gated(
    const __nv_bfloat16* q,
    const __nv_bfloat16* gate,
    const uint8_t* k_i2,
    const uint8_t* v_i2,
    const __half* k_sc,
    const __half* v_sc,
    const __half* mu_k,
    __nv_bfloat16* out,
    const int32_t* d_start_pos,
    int start_pos_fallback,
    int T,
    int Hq,
    int Hkv,
    int HD,
    int kv_cap,
    cudaStream_t stream,
    const MuseGlimmerCudaAttnSplitkScratch* splitk = nullptr);

void launch_mg_pinforge_attn_gated_batch(
    const __nv_bfloat16* q,
    const __nv_bfloat16* gate,
    uint8_t* const* d_k_i2,
    uint8_t* const* d_v_i2,
    __half* const* d_k_sc,
    __half* const* d_v_sc,
    __half* const* d_mu_k,
    __nv_bfloat16* out,
    const int32_t* d_positions,
    const int32_t* d_common_prefix_len,
    int B,
    int Hq,
    int Hkv,
    int HD,
    int kv_cap,
    int prefix_splits,
    cudaStream_t stream,
    const MuseGlimmerCudaAttnSplitkScratch* splitk);

void launch_mg_qk_norm_rope_kv_write_ragged(
    __nv_bfloat16* q,
    const __nv_bfloat16* k_in,
    const __nv_bfloat16* v_in,
    __nv_bfloat16* const* d_k_caches,
    __nv_bfloat16* const* d_v_caches,
    const int32_t* d_tok_off,
    const int32_t* d_lens,
    const int32_t* d_start_pos,
    int K_reqs,
    int T_total,
    int Hq,
    int Hkv,
    int HD,
    int kv_cap,
    float rope_theta,
    float eps,
    float qk_scale_factor,
    cudaStream_t stream,
    const float* d_inv_freq = nullptr);

void launch_mg_attn_gated_prefill_tc_ragged(
    const __nv_bfloat16* q,
    const __nv_bfloat16* gate,
    __nv_bfloat16* const* d_k_caches,
    __nv_bfloat16* const* d_v_caches,
    __nv_bfloat16* out,
    const int32_t* d_tok_off,
    const int32_t* d_lens,
    const int32_t* d_start_pos,
    const int2* d_tile_meta,
    int total_q_tiles,
    int Hq,
    int Hkv,
    int kv_cap,
    int sliding_window,
    cudaStream_t stream);

void launch_mg_split_qkvg_scale_bf16(
    const __nv_bfloat16* qkvg_in,
    __nv_bfloat16* yq, float scale_q, int Nq,
    __nv_bfloat16* yk, float scale_k, int Nk,
    __nv_bfloat16* yv, float scale_v, int Nv,
    __nv_bfloat16* yg, float scale_g, int Ng,
    int T,
    cudaStream_t stream);

void launch_mg_qk_norm_inplace(
    __nv_bfloat16* q,
    __nv_bfloat16* k,
    int rows,
    int Hq,
    int Hkv,
    int HD,
    float eps,
    float qk_scale,
    cudaStream_t stream);

void launch_mg_gather_gqa_fp8_slots(
    const int32_t* d_slots,
    const GqaFp8KvSlot* d_slot_table,
    GqaFp8KvSlot* d_batch_table,
    int B,
    int layer_begin,
    int layer_end,
    int num_layers,
    cudaStream_t stream);

void launch_mg_gather_gqa_sealkv_slots(
    const int32_t* d_slots,
    const GqaSealKvSlot* d_slot_table,
    GqaSealKvSlot* d_batch_table,
    int B,
    int layer_begin,
    int layer_end,
    int num_layers,
    cudaStream_t stream);

}
