#pragma once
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
    cudaStream_t stream);

void launch_mg_rmsnorm(
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    __nv_bfloat16* out,
    int rows,
    int D,
    float eps,
    bool centered,
    cudaStream_t stream);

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
    cudaStream_t stream);

void launch_mg_nvfp4_gemv_qkvg(
    const __nv_bfloat16* x,
    const uint8_t* wq_fp4, const uint8_t* wq_sc, float gsq, int Nq, __nv_bfloat16* yq,
    const uint8_t* wk_fp4, const uint8_t* wk_sc, float gsk, int Nk, __nv_bfloat16* yk,
    const uint8_t* wv_fp4, const uint8_t* wv_sc, float gsv, int Nv, __nv_bfloat16* yv,
    const uint8_t* wg_fp4, const uint8_t* wg_sc, float gsg, int Ng, __nv_bfloat16* yg,
    int M,
    int K,
    cudaStream_t stream);

void launch_mg_nvfp4_gate_up_swiglu(
    const __nv_bfloat16* x,
    const uint8_t* wg_fp4, const uint8_t* wg_sc, float gsg,
    const uint8_t* wu_fp4, const uint8_t* wu_sc, float gsu,
    __nv_bfloat16* out,
    int M,
    int inter,
    int K,
    cudaStream_t stream);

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
    cudaStream_t stream);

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
    cudaStream_t stream);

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
    const MuseGlimmerCudaAttnSplitkScratch* splitk = nullptr);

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
    const MuseGlimmerCudaAttnSplitkScratch* splitk = nullptr);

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
    cudaStream_t stream);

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
    float* splitk_buf = nullptr);

void launch_mg_argmax_f32(
    const float* logits,
    int B,
    int V,
    int32_t* d_out_ids,
    cudaStream_t stream);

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

void launch_mg_sample_f32_batch(
    const float* logits,
    int B,
    int V,
    const MgSampleRowParams* d_params,
    const int32_t* d_dry_toks,
    const float* d_dry_vals,
    int32_t* d_out_ids,
    cudaStream_t stream);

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
    cudaStream_t stream);

void launch_mg_swiglu_quant_nvfp4_swiz(
    const __nv_bfloat16* gate,
    const __nv_bfloat16* up,
    uint8_t* out_fp4,
    uint8_t* out_sc_swiz,
    int M,
    int M_pad,
    int M_s_pad,
    int I,
    cudaStream_t stream);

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
    const MuseGlimmerCudaAttnSplitkScratch* splitk);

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

}
