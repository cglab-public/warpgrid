#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace ink::dory2_cuda {

void embed_rows(const int32_t* ids, const __nv_bfloat16* table, __nv_bfloat16* out, int T, int D, cudaStream_t s);
void copy2_bf16(const __nv_bfloat16* src, __nv_bfloat16* dst0, __nv_bfloat16* dst1, int T, int D, cudaStream_t s);
void add_copy_bf16(const __nv_bfloat16* a, const __nv_bfloat16* b, __nv_bfloat16* dst0, __nv_bfloat16* dst1, int T, int D, cudaStream_t s);
void argmax_f32(const float* logits, int32_t* out_ids, int T, int V, cudaStream_t s);

void dequant_mxfp8_to_bf16(const uint8_t* w_fp8, const uint8_t* w_sc, __nv_bfloat16* out, int N, int K, cudaStream_t s);
void dequant_nvfp4_to_bf16(const uint8_t* w_pk, const uint8_t* w_sc, float scale2, __nv_bfloat16* out, int N, int K, cudaStream_t s);
void swizzle_block_scales(const uint8_t* src, uint8_t* dst, int N, int K_s, cudaStream_t s);
void quant_bf16_to_nvfp4_swiz(const __nv_bfloat16* x, uint8_t* out_fp4, uint8_t* out_sc_swiz,
                              int M, int M_pad, int M_s_pad, int K, cudaStream_t s);
void quant_bf16_to_mxfp8_swiz(const __nv_bfloat16* x, uint8_t* out_fp8, uint8_t* out_sc_swiz,
                              int M, int M_pad, int M_s_pad, int K, cudaStream_t s);
void linear_epilogue_bf16(const __nv_bfloat16* src, const __nv_bfloat16* bias, const __nv_bfloat16* gate,
                          __nv_bfloat16* y_bf, float* y_f32, int T, int N, int out_stride, int out_col_off,
                          bool apply_relu2, bool out_fp32, bool add_residual, cudaStream_t s);

void bf16_linear(const __nv_bfloat16* x, const __nv_bfloat16* w, const __nv_bfloat16* bias, const __nv_bfloat16* gate,
                 __nv_bfloat16* y_bf, float* y_f32, int T, int N, int K,
                 int out_stride, int out_col_off, bool apply_relu2, bool out_fp32, bool add_residual, cudaStream_t s);
void mxfp8_linear(const __nv_bfloat16* x, const uint8_t* w_fp8, const uint8_t* w_sc, const __nv_bfloat16* bias, const __nv_bfloat16* gate,
                  __nv_bfloat16* y_bf, float* y_f32, int T, int N, int K,
                  int out_stride, int out_col_off, bool apply_relu2, bool out_fp32, bool add_residual, cudaStream_t s);
void nvfp4_linear(const __nv_bfloat16* x, const uint8_t* w_pk, const uint8_t* w_sc, float scale2, const __nv_bfloat16* bias, const __nv_bfloat16* gate,
                  __nv_bfloat16* y_bf, float* y_f32, int T, int N, int K,
                  int out_stride, int out_col_off, bool apply_relu2, bool out_fp32, bool add_residual, cudaStream_t s);

void rmsnorm_bf16(const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* out, int T, int D, float eps, cudaStream_t s);
void rmsnorm_film_bf16(const __nv_bfloat16* x, const __nv_bfloat16* w, const __nv_bfloat16* scale,
                       const __nv_bfloat16* shift, __nv_bfloat16* out, int T, int D, float eps, cudaStream_t s);
void seam_entry_bf16(const __nv_bfloat16* loop_input, const __nv_bfloat16* input_h, const __nv_bfloat16* entry_norm_w,
                     const __nv_bfloat16* entry_scale, const __nv_bfloat16* entry_shift, const __nv_bfloat16* input_mix,
                     __nv_bfloat16* out, int T, int D, float eps, cudaStream_t s);
void state_update_exit_bf16(__nv_bfloat16* state, const __nv_bfloat16* cur, const __nv_bfloat16* proj_logits,
                            const float* alpha, const __nv_bfloat16* exit_gate, int T, int D, cudaStream_t s);
void add_bf16(const __nv_bfloat16* a, const __nv_bfloat16* b, __nv_bfloat16* out, int T, int D, cudaStream_t s);

void gdp_conv1d_silu(const __nv_bfloat16* x_in, const __nv_bfloat16* w_conv, __nv_bfloat16* conv_state,
                     __nv_bfloat16* x_out, __nv_bfloat16* conv_ckpt, int T, int C, int K, cudaStream_t s);
struct GdpWyScratch {
    __nv_bfloat16* u_buf = nullptr;
    __nv_bfloat16* w_buf = nullptr;
    __nv_bfloat16* s_hist = nullptr;
    __nv_bfloat16* k_norm = nullptr;
    float* g_buf = nullptr;
    int max_chunks = 0;
};

void gdp_recurrence(const __nv_bfloat16* conv_out, const __nv_bfloat16* b_in, const __nv_bfloat16* a_in,
                    const float* A_log, const float* dt_bias, float* ssm_state, __nv_bfloat16* out, float* ssm_ckpt,
                    int T, int M, int H, int HV, int K, int V, cudaStream_t s,
                    const GdpWyScratch* wy = nullptr);
void gdp_gated_group_rmsnorm(const __nv_bfloat16* x, const __nv_bfloat16* z, const __nv_bfloat16* w,
                             __nv_bfloat16* out, int T, int D, int group_size, float eps, cudaStream_t s);

void kv_cache_write(const __nv_bfloat16* k_in, const __nv_bfloat16* v_in,
                    __nv_bfloat16* k_cache, __nv_bfloat16* v_cache,
                    const int32_t* block_table, const int32_t* d_pos,
                    int T, int n_kv_heads, int head_dim, int start_pos, cudaStream_t s);
void kv_cache_write_fp8(const __nv_bfloat16* k_in, const __nv_bfloat16* v_in,
                        uint8_t* k_cache, uint8_t* v_cache, float* k_scale, float* v_scale,
                        const int32_t* block_table, const int32_t* d_pos,
                        int T, int n_kv_heads, int head_dim, int start_pos, cudaStream_t s);
void gqa_attn(const __nv_bfloat16* q_in, const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache,
              __nv_bfloat16* out, const int32_t* block_table, const int32_t* d_pos,
              float* split_o, float* split_ml, int max_splits,
              int T, int n_q_heads, int n_kv_heads, int head_dim,
              int start_pos, float scale, cudaStream_t s);
void gqa_attn_fp8(const __nv_bfloat16* q_in, const uint8_t* k_cache, const uint8_t* v_cache,
                  const float* k_scale, const float* v_scale,
                  __nv_bfloat16* out, const int32_t* block_table, const int32_t* d_pos,
                  float* split_o, float* split_ml, int max_splits,
                  int T, int n_q_heads, int n_kv_heads, int head_dim,
                  int start_pos, float scale, cudaStream_t s);

}
