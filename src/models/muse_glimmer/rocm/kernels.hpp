#pragma once
#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>
#include <cstdint>

namespace ink {

void launch_mg_embed_norm_nvfp4(
    const int32_t* d_tokens,
    const uint8_t* w_fp4,
    const uint8_t* w_sc,
    float global_scale,
    __hip_bfloat16* out,
    int T,
    int D,
    int vocab_size,
    float eps,
    hipStream_t stream);

void launch_mg_rmsnorm(
    const __hip_bfloat16* x,
    const __hip_bfloat16* w,
    __hip_bfloat16* out,
    int rows,
    int D,
    float eps,
    bool centered,
    hipStream_t stream);

void launch_mg_centered_rmsnorm_residual_add(
    const __hip_bfloat16* sub_out,
    const __hip_bfloat16* w,
    __hip_bfloat16* residual,
    int rows,
    int D,
    float eps,
    hipStream_t stream);

void launch_mg_post_norm_res_pre_norm(
    const __hip_bfloat16* sub_out,
    const __hip_bfloat16* post_w,
    __hip_bfloat16* residual,
    const __hip_bfloat16* next_w,
    __hip_bfloat16* next_norm_out,
    int rows,
    int D,
    float post_eps,
    float next_eps,
    bool next_centered,
    hipStream_t stream);

void launch_mg_nvfp4_gemv(
    const __hip_bfloat16* x,
    const uint8_t* w_fp4,
    const uint8_t* w_sc,
    float global_scale,
    __hip_bfloat16* y,
    int M,
    int N,
    int K,
    hipStream_t stream,
    float* splitk_scratch = nullptr,
    size_t splitk_scratch_floats = 0);

void launch_mg_nvfp4_gemv_qkvg(
    const __hip_bfloat16* x,
    const uint8_t* wq_fp4, const uint8_t* wq_sc, float gsq, int Nq, __hip_bfloat16* yq,
    const uint8_t* wk_fp4, const uint8_t* wk_sc, float gsk, int Nk, __hip_bfloat16* yk,
    const uint8_t* wv_fp4, const uint8_t* wv_sc, float gsv, int Nv, __hip_bfloat16* yv,
    const uint8_t* wg_fp4, const uint8_t* wg_sc, float gsg, int Ng, __hip_bfloat16* yg,
    int M,
    int K,
    hipStream_t stream,
    float* splitk_scratch = nullptr,
    size_t splitk_scratch_floats = 0);

void launch_mg_nvfp4_gate_up_swiglu(
    const __hip_bfloat16* x,
    const uint8_t* wg_fp4, const uint8_t* wg_sc, float gsg,
    const uint8_t* wu_fp4, const uint8_t* wu_sc, float gsu,
    __hip_bfloat16* out,
    int M,
    int inter,
    int K,
    hipStream_t stream,
    float* splitk_scratch = nullptr,
    size_t splitk_scratch_floats = 0);

void launch_mg_swiglu(
    const __hip_bfloat16* gate,
    const __hip_bfloat16* up,
    __hip_bfloat16* out,
    int n,
    hipStream_t stream);

void launch_mg_swiglu_interleaved(
    const __hip_bfloat16* gate_up,
    __hip_bfloat16* out,
    int T,
    int inter,
    hipStream_t stream);

void launch_mg_qk_norm_rope_kv_write(
    __hip_bfloat16* q,
    const __hip_bfloat16* k_in,
    const __hip_bfloat16* v_in,
    __hip_bfloat16* k_cache,
    __hip_bfloat16* v_cache,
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
    hipStream_t stream);

void launch_mg_qk_norm_rope_kv_write_qkvg(
    __hip_bfloat16* qkvg,
    __hip_bfloat16* k_cache,
    __hip_bfloat16* v_cache,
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
    hipStream_t stream);

void launch_mg_qk_norm_rope_kv_write_kv_fused(
    const __hip_bfloat16* kv,
    __hip_bfloat16* k_cache,
    __hip_bfloat16* v_cache,
    const int32_t* d_start_pos,
    int start_pos_fallback,
    int T,
    int Hkv,
    int HD,
    int kv_cap,
    float rope_theta,
    float eps,
    hipStream_t stream);

void launch_mg_qk_norm_rope_kv_write_batch(
    __hip_bfloat16* q,
    const __hip_bfloat16* k_in,
    const __hip_bfloat16* v_in,
    __hip_bfloat16* const* d_k_caches,
    __hip_bfloat16* const* d_v_caches,
    const int32_t* d_positions,
    int B,
    int Hq,
    int Hkv,
    int HD,
    int kv_cap,
    float rope_theta,
    float eps,
    float qk_scale_factor,
    hipStream_t stream);

struct MuseGlimmerAttnSplitkScratch {
    float* m = nullptr;
    float* l = nullptr;
    float* o = nullptr;
    int max_T = 0;
    int max_Hq = 0;
    int max_splits = 0;
};

void launch_mg_attn_gated(
    const __hip_bfloat16* q,
    const __hip_bfloat16* gate,
    const __hip_bfloat16* k_cache,
    const __hip_bfloat16* v_cache,
    __hip_bfloat16* out,
    const int32_t* d_start_pos,
    int start_pos_fallback,
    int T,
    int Hq,
    int Hkv,
    int HD,
    int kv_cap,
    int sliding_window,
    hipStream_t stream,
    const MuseGlimmerAttnSplitkScratch* splitk = nullptr,
    int q_stride = 0,
    int gate_stride = 0,
    bool use_t1_high_splitk = true);

void launch_mg_attn_gated_batch(
    const __hip_bfloat16* q,
    const __hip_bfloat16* gate,
    __hip_bfloat16* const* d_k_caches,
    __hip_bfloat16* const* d_v_caches,
    __hip_bfloat16* out,
    const int32_t* d_positions,
    int B,
    int Hq,
    int Hkv,
    int HD,
    int kv_cap,
    int sliding_window,
    hipStream_t stream,
    const MuseGlimmerAttnSplitkScratch* splitk = nullptr,
    int common_prefix_len = 0);

void launch_mg_pinforge_compute_mu_k(
    const __hip_bfloat16* k_in,
    uint16_t* mu_k_f16,
    int T,
    int Hkv,
    int HD,
    float eps,
    hipStream_t stream);

void launch_mg_pinforge_refresh_k_from_bf16(
    const __hip_bfloat16* k_bf16_normed,
    uint16_t* mu_k_f16,
    uint8_t* k_cache_i2,
    uint16_t* k_scale_i2,
    int prefix_len,
    int Hkv,
    int HD,
    int kv_cap,
    hipStream_t stream);

void launch_mg_qk_norm_pinforge_kv_write(
    __hip_bfloat16* q,
    const __hip_bfloat16* k_in,
    const __hip_bfloat16* v_in,
    const uint16_t* mu_k_f16,
    uint8_t* k_cache_i2,
    uint8_t* v_cache_i2,
    uint16_t* k_scale_i2,
    uint16_t* v_scale_i2,
    const int32_t* d_start_pos,
    int start_pos_fallback,
    int T,
    int Hq,
    int Hkv,
    int HD,
    int kv_cap,
    float eps,
    float qk_scale_factor,
    hipStream_t stream);

void launch_mg_qk_norm_pinforge_kv_write_batch(
    __hip_bfloat16* q,
    const __hip_bfloat16* k_in,
    const __hip_bfloat16* v_in,
    uint16_t* const* d_mu_k_ptrs,
    uint8_t* const* d_k_i2_ptrs,
    uint8_t* const* d_v_i2_ptrs,
    uint16_t* const* d_k_sc_ptrs,
    uint16_t* const* d_v_sc_ptrs,
    const int32_t* d_positions,
    int B,
    int Hq,
    int Hkv,
    int HD,
    int kv_cap,
    float eps,
    float qk_scale_factor,
    hipStream_t stream);

void launch_mg_pinforge_attn_gated(
    const __hip_bfloat16* q,
    const __hip_bfloat16* gate,
    const uint16_t* mu_k_f16,
    const uint8_t* k_cache_i2,
    const uint8_t* v_cache_i2,
    const uint16_t* k_scale_i2,
    const uint16_t* v_scale_i2,
    __hip_bfloat16* out,
    const int32_t* d_start_pos,
    int start_pos_fallback,
    int T,
    int Hq,
    int Hkv,
    int HD,
    int kv_cap,
    hipStream_t stream,
    const MuseGlimmerAttnSplitkScratch* splitk = nullptr);

void launch_mg_pinforge_attn_gated_batch(
    const __hip_bfloat16* q,
    const __hip_bfloat16* gate,
    uint16_t* const* d_mu_k_ptrs,
    uint8_t* const* d_k_i2_ptrs,
    uint8_t* const* d_v_i2_ptrs,
    uint16_t* const* d_k_sc_ptrs,
    uint16_t* const* d_v_sc_ptrs,
    __hip_bfloat16* out,
    const int32_t* d_positions,
    int B,
    int Hq,
    int Hkv,
    int HD,
    int kv_cap,
    hipStream_t stream,
    const MuseGlimmerAttnSplitkScratch* splitk = nullptr);

void launch_mg_nvfp4_lm_head_softcap(
    const __hip_bfloat16* x,
    const uint8_t* w_fp4,
    const uint8_t* w_sc,
    float global_scale,
    float output_multiplier,
    float softcap,
    float* logits_out,
    int M,
    int V,
    int K,
    hipStream_t stream);

void launch_mg_dequant_nvfp4_to_bf16(
    const uint8_t* w_fp4,
    const uint8_t* w_sc,
    float global_scale,
    __hip_bfloat16* dst_bf16,
    int N,
    int K,
    hipStream_t stream);

void launch_mg_dequant_nvfp4_qkvg_to_bf16(
    const uint8_t* w_fp4,
    const uint8_t* w_sc,
    int Nq, float gsq,
    int Nk, float gsk,
    int Nv, float gsv,
    int Ng, float gsg,
    __hip_bfloat16* dst_bf16,
    int K,
    hipStream_t stream);

void launch_mg_dequant_nvfp4_pair_to_bf16(
    const uint8_t* w_fp4,
    const uint8_t* w_sc,
    int Na, float gsa,
    int Nb, float gsb,
    __hip_bfloat16* dst_bf16,
    int K,
    hipStream_t stream);

void launch_mg_argmax_f32(
    const float* logits,
    int B,
    int V,
    int32_t* d_out_ids,
    hipStream_t stream);

void launch_mg_add_inplace(
    __hip_bfloat16* dst,
    const __hip_bfloat16* src,
    int n,
    hipStream_t stream);

void launch_mg_kvqsa_q_norm(
    __hip_bfloat16* q_idx,
    const __hip_bfloat16* q_norm_w,
    int T,
    int idx_heads,
    int idx_dim,
    float eps,
    hipStream_t stream);

void launch_mg_kvqsa_k_compress(
    const __hip_bfloat16* k_raw,
    const __hip_bfloat16* k_norm_w,
    __hip_bfloat16* k_tail,
    __hip_bfloat16* blk_cache,
    __hip_bfloat16* tail_snaps,
    int T,
    int start_pos,
    int idx_dim,
    int compress_ratio,
    int max_blocks,
    float eps,
    bool save_snaps,
    hipStream_t stream);

void launch_mg_kvqsa_score_blocks(
    const __hip_bfloat16* q_idx,
    const __hip_bfloat16* blk_cache,
    float* scores,
    int T,
    int start_pos,
    int max_pin0,
    int idx_heads,
    int idx_dim,
    int compress_ratio,
    int n_pin,
    hipStream_t stream);

void launch_mg_kvqsa_topk_blocks(
    const float* scores,
    int32_t* selected_blocks,
    int T,
    int start_pos,
    int max_pin0,
    int compress_ratio,
    int n_sel,
    int n_pin,
    hipStream_t stream);

void launch_mg_bsa_update_k_summary(
    const __hip_bfloat16* k_cache,
    __hip_bfloat16* blk_k_summary,
    int b_begin,
    int b_end,
    int Hkv,
    int HD,
    int block_size,
    int max_blocks,
    hipStream_t stream);

void launch_mg_bsa_score_blocks(
    const __hip_bfloat16* q,
    const __hip_bfloat16* blk_k_summary,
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
    hipStream_t stream);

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
    hipStream_t stream);

void launch_mg_attn_gated_sparse(
    const __hip_bfloat16* q,
    const __hip_bfloat16* gate,
    const __hip_bfloat16* k_cache,
    const __hip_bfloat16* v_cache,
    const int32_t* sel_blocks,
    __hip_bfloat16* out,
    int T,
    int start_pos,
    int Hq,
    int Hkv,
    int HD,
    int compress_ratio,
    int n_sel,
    int n_pin,
    hipStream_t stream,
    const MuseGlimmerAttnSplitkScratch* splitk = nullptr);

void launch_mg_qk_norm_inplace(
    __hip_bfloat16* q,
    __hip_bfloat16* k,
    int rows,
    int Hq,
    int Hkv,
    int HD,
    float eps,
    float qk_scale,
    hipStream_t stream);

}
