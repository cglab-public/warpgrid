#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace wg3d::cuda {

// ---- Weight dequantization & dtype conversion (L2-hot scratch) ----
void launch_dequant_q4_0_to_bf16(const uint8_t* src_q4, __nv_bfloat16* dst_bf16,
                                 size_t numel, cudaStream_t stream);
void launch_dequant_q4_0_to_f32(const uint8_t* src_q4, float* dst_f32,
                                size_t numel, cudaStream_t stream);
void launch_dequant_q4_0_to_fp8(const uint8_t* src_q4, uint8_t* dst_fp8,
                                size_t numel, float inv_scale, cudaStream_t stream);
void launch_dequant_q8_0_to_bf16(const uint8_t* src_q8, __nv_bfloat16* dst_bf16,
                                 size_t numel, cudaStream_t stream);
void launch_dequant_q8_0_to_f32(const uint8_t* src_q8, float* dst_f32,
                                size_t numel, cudaStream_t stream);
void launch_dequant_q8_0_to_fp8(const uint8_t* src_q8, uint8_t* dst_fp8,
                                size_t numel, float inv_scale, cudaStream_t stream);

// Dynamic per-tensor BF16 -> FP8 E4M3 quantization (writes d_amax_and_scale[1] = amax/448).
void launch_quant_bf16_to_fp8_dynamic(const __nv_bfloat16* src_bf16, uint8_t* dst_fp8,
                                      size_t numel, float* d_amax_and_scale,
                                      cudaStream_t stream);

void launch_f16_to_bf16(const uint16_t* src_f16, __nv_bfloat16* dst_bf16,
                        size_t numel, cudaStream_t stream);
void launch_f16_to_f32(const uint16_t* src_f16, float* dst_f32,
                       size_t numel, cudaStream_t stream);
void launch_bf16_to_f32(const __nv_bfloat16* src_bf16, float* dst_f32,
                        size_t numel, cudaStream_t stream);
void launch_f32_to_bf16(const float* src_f32, __nv_bfloat16* dst_bf16,
                        size_t numel, cudaStream_t stream);

// ---- Small control-path ops (timestep / modulation) ----
void launch_silu_f32(float* x, int N, cudaStream_t stream);
void launch_vec_add_f32(const float* a, const float* b, float* out, int N, cudaStream_t stream);
void launch_add_bias_f32(float* x, const float* bias, int L, int D, cudaStream_t stream);

// ---- Fused DiT normalization & AdaLN-Zero ----
// Computes LayerNorm(h, eps) with optional affine (w,b) and/or AdaLN *(1+scale)+shift.
// Writes BF16 directly for Tensor Core GEMM.
void launch_layernorm_modulate_bf16(const float* h,
                                    const float* norm_w, const float* norm_b,
                                    const float* scale, const float* shift,
                                    __nv_bfloat16* out_bf16,
                                    int L, int D, float eps, cudaStream_t stream);

void launch_layernorm_f32(const float* h,
                          const float* norm_w, const float* norm_b,
                          const float* scale, const float* shift,
                          float* out_f32,
                          int L, int D, float eps, cudaStream_t stream);

// ---- Fused Attention Prep: Bias + Split + MultiHead RMSNorm + 3D RoPE ----
// qkv_bf16: [L, 3 * nh * hd] (hd == 128). Writes head-major Q, K, V: [nh, L, 128].
void launch_qkv_bias_rmsnorm_rope3d_bf16(const __nv_bfloat16* qkv_bf16,
                                         const float* bias_qkv,
                                         const float* q_gamma, const float* k_gamma,
                                         const float* rope_cos, const float* rope_sin,
                                         __nv_bfloat16* q_out, __nv_bfloat16* k_out, __nv_bfloat16* v_out,
                                         int L, int nh, float rms_eps, cudaStream_t stream);

// Cross-attention Q prep: q_in [L, nh*128] -> q_out [nh, L, 128] (BF16 or F32)
void launch_q_bias_rmsnorm_bf16(const __nv_bfloat16* q_in, const float* bias_q,
                                const float* q_gamma, __nv_bfloat16* q_out,
                                int L, int nh, float rms_eps, cudaStream_t stream);
void launch_q_bias_rmsnorm_f32(const __nv_bfloat16* q_in, const float* bias_q,
                               const float* q_gamma, float* q_out,
                               int L, int nh, float rms_eps, cudaStream_t stream);

// Cross-attention KV prep: kv_in [Lc, 2*nh*128] -> k_out, v_out [nh, Lc, 128] (BF16 or F32)
void launch_kv_bias_rmsnorm_bf16(const __nv_bfloat16* kv_in, const float* bias_kv,
                                 const float* k_gamma,
                                 __nv_bfloat16* k_out, __nv_bfloat16* v_out,
                                 int Lc, int nh, float rms_eps, cudaStream_t stream);
void launch_kv_bias_rmsnorm_f32(const __nv_bfloat16* kv_in, const float* bias_kv,
                                const float* k_gamma,
                                float* k_out, float* v_out,
                                int Lc, int nh, float rms_eps, cudaStream_t stream);

// ---- Attention Kernels (head_dim == 128, bidirectional, zero padding mask) ----
// Native sm_89 WMMA BF16 FlashAttention-2 with FP32 online softmax & FP32 V accumulation.
// Q: [nh, Lq, 128], K/V: [nh, Lk, 128] -> out_bf16: [Lq, nh * 128] (token-major).
void launch_fa2_bidir_bf16(const __nv_bfloat16* Q, const __nv_bfloat16* K, const __nv_bfloat16* V,
                           __nv_bfloat16* out_bf16,
                           int Lq, int Lk, int nh, cudaStream_t stream);

// Exact FP32 SDPA for short Lk (< 64, e.g. Pixal3D Lk=5 global tokens) and verification.
// Q: [nh, Lq, 128], K/V: [nh, Lk, 128] -> out_bf16: [Lq, nh * 128] (or out_f32 if non-null).
void launch_sdpa_exact_f32(const float* Q, const float* K, const float* V,
                           __nv_bfloat16* out_bf16, float* out_f32,
                           int Lq, int Lk, int nh, cudaStream_t stream);

// ---- Fused MLP Activation & Residual Updates ----
// out[t, d] = bf16(gelu_tanh(in[t, d] + bias[d]))
void launch_bias_gelu_tanh_bf16(const __nv_bfloat16* in_bf16, const float* bias,
                                __nv_bfloat16* out_bf16,
                                int L, int D, cudaStream_t stream);

// h[t, d] += (sub[t, d] + bias[d]) * gate[d]  (if gate == nullptr, ungated += sub + bias)
void launch_gated_residual_add_bf16(float* h_f32, const __nv_bfloat16* sub_bf16,
                                    const float* bias, const float* gate,
                                    int L, int D, cudaStream_t stream);

void launch_residual_add_f32(float* h_f32, const float* sub_f32,
                             const float* bias,
                             int L, int D, cudaStream_t stream);

}  // namespace wg3d::cuda
