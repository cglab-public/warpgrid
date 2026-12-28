#pragma once
#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>
#include <cstdint>

namespace ink::dory2_rocm {

void embed_rows(const int32_t* ids, const hip_bfloat16* table, hip_bfloat16* out, int T, int D, hipStream_t s);
void argmax_f32(const float* logits, int32_t* out_id, int V, hipStream_t s);

void bf16_linear(const hip_bfloat16* x, const hip_bfloat16* w, const hip_bfloat16* bias,
                 hip_bfloat16* y_bf, float* y_f32, int T, int N, int K,
                 bool apply_relu2, bool out_fp32, hipStream_t s);
void mxfp8_linear(const hip_bfloat16* x, const uint8_t* w_fp8, const uint8_t* w_sc, const hip_bfloat16* bias,
                  hip_bfloat16* y_bf, float* y_f32, int T, int N, int K,
                  bool apply_relu2, bool out_fp32, hipStream_t s);
void nvfp4_linear(const hip_bfloat16* x, const uint8_t* w_pk, const uint8_t* w_sc, float scale2, const hip_bfloat16* bias,
                  hip_bfloat16* y_bf, float* y_f32, int T, int N, int K,
                  bool apply_relu2, bool out_fp32, hipStream_t s);

void rmsnorm_bf16(const hip_bfloat16* x, const hip_bfloat16* w, hip_bfloat16* out, int T, int D, float eps, hipStream_t s);
void rmsnorm_film_bf16(const hip_bfloat16* x, const hip_bfloat16* w, const hip_bfloat16* scale,
                       const hip_bfloat16* shift, hip_bfloat16* out, int T, int D, float eps, hipStream_t s);
void seam_entry_bf16(const hip_bfloat16* loop_input, const hip_bfloat16* input_h, const hip_bfloat16* entry_norm_w,
                     const hip_bfloat16* entry_scale, const hip_bfloat16* entry_shift, const hip_bfloat16* input_mix,
                     hip_bfloat16* out, int T, int D, float eps, hipStream_t s);
void state_update_exit_bf16(hip_bfloat16* state, const hip_bfloat16* cur, const hip_bfloat16* proj_logits,
                            const float* alpha, const hip_bfloat16* exit_gate, int T, int D, hipStream_t s);
void mul_vec_bf16(hip_bfloat16* x, const hip_bfloat16* v, int T, int D, hipStream_t s);
void gated_residual_add_bf16(hip_bfloat16* residual, const hip_bfloat16* branch, const hip_bfloat16* gate, int T, int D, hipStream_t s);
void add_bf16(const hip_bfloat16* a, const hip_bfloat16* b, hip_bfloat16* out, int T, int D, hipStream_t s);
void concat_vkq_bf16(const hip_bfloat16* v_in, const hip_bfloat16* k_in, const hip_bfloat16* q_in,
                     hip_bfloat16* out, int T, int v_dim, int k_dim, int q_dim, hipStream_t s);

void gdp_conv1d_silu(const hip_bfloat16* x_in, const hip_bfloat16* w_conv, hip_bfloat16* conv_state,
                     hip_bfloat16* x_out, int T, int C, int K, hipStream_t s);
void gdp_recurrence(const hip_bfloat16* conv_out, const hip_bfloat16* b_in, const hip_bfloat16* a_in,
                    const float* A_log, const float* dt_bias, float* ssm_state, hip_bfloat16* out,
                    int T, int M, int H, int HV, int K, int V, hipStream_t s);
void gdp_gated_group_rmsnorm(const hip_bfloat16* x, const hip_bfloat16* z, const hip_bfloat16* w,
                             hip_bfloat16* out, int T, int D, int group_size, float eps, hipStream_t s);

void kv_cache_write(const hip_bfloat16* k_in, const hip_bfloat16* v_in,
                    hip_bfloat16* k_cache, hip_bfloat16* v_cache,
                    int T, int n_kv_heads, int head_dim, int start_pos, hipStream_t s);
void gqa_attn(const hip_bfloat16* q_in, const hip_bfloat16* k_cache, const hip_bfloat16* v_cache,
              hip_bfloat16* out, int T, int n_q_heads, int n_kv_heads, int head_dim,
              int start_pos, float scale, hipStream_t s);

}
