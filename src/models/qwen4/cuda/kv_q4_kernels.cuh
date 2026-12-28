#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace ink {

// SPEC-24B: Dynamic Asymmetric 4-Bit KV Cache (Q4_1_G32) Kernels for Qwen4 CUDA
// Storage layout (reuses the FP8 KV buffers; only the sizes differ):
//   k_cache_q4 / v_cache_q4 : uint8_t [max_seq_len, Hkv, head_dim / 2]
//       2 nibbles per byte: low nibble = dim 2*i, high nibble = dim 2*i+1 (unsigned 0..15)
//   k_scale    / v_scale    : __half2 [max_seq_len, Hkv, head_dim / 32]  (passed as float*, 4 B each)
//       each __half2 = {scale, min} for one group of 32 consecutive dims
// Dynamic quantization rule (per token, per KV head, per 32-dim group):
//   mn = min(group), mx = max(group)
//   sc = fmaxf((mx - mn) / 15, 1e-12f)  (stored as FP16; FP16 underflow -> q = 0, dequant = mn)
//   q  = clamp(rint((x - mn) / sc), 0, 15)
//   x' = q * sc + mn
// Requirements: head_dim % 32 == 0 and head_dim <= 256 (Qwen4: head_dim = 256).

// Bytes / scale entries per (token, kv head) for a given head_dim.
inline constexpr int qwen4_kv_q4_bytes_per_head(int head_dim) { return head_dim / 2; }
inline constexpr int qwen4_kv_q4_groups_per_head(int head_dim) { return head_dim / 32; }
inline constexpr bool qwen4_kv_q4_supported(int head_dim) {
    return head_dim > 0 && (head_dim % 32) == 0 && head_dim <= 256;
}

// Prefill & eager decode: Q/gate split + (1+w) Q/K RMSNorm + partial RoPE + Q4 K/V cache write
void launch_qwen4_attn_qk_prep_and_cache_q4(
    const __nv_bfloat16* q_proj_out, const __nv_bfloat16* k_in, const __nv_bfloat16* v_in,
    const __nv_bfloat16* q_norm_w, const __nv_bfloat16* k_norm_w,
    __nv_bfloat16* q_out, __nv_bfloat16* gate_out,
    uint8_t* k_cache_q4, uint8_t* v_cache_q4,
    float* k_scale, float* v_scale,
    int T, int start_pos, int Hq, int Hkv, int head_dim, int rotary_dim,
    float rope_theta, float eps, cudaStream_t stream);

// CUDA-Graph-safe T=1 decode: Q/K prep + partial RoPE + Q4 K/V cache write reading *d_pos
void launch_qwen4_attn_qk_prep_decode_q4_dpos(
    const __nv_bfloat16* q_proj_out, const __nv_bfloat16* k_in, const __nv_bfloat16* v_in,
    const __nv_bfloat16* q_norm_w, const __nv_bfloat16* k_norm_w,
    __nv_bfloat16* q_out, __nv_bfloat16* gate_out,
    uint8_t* k_cache_q4, uint8_t* v_cache_q4,
    float* k_scale, float* v_scale,
    const int32_t* d_pos, int Hq, int Hkv, int head_dim, int rotary_dim,
    float rope_theta, float eps, cudaStream_t stream);

// CUDA-Graph-safe T>=1 verify: Q/K prep + partial RoPE + Q4 K/V cache write reading *d_pos
void launch_qwen4_attn_qk_prep_q4_dpos(
    const __nv_bfloat16* q_proj_out, const __nv_bfloat16* k_in, const __nv_bfloat16* v_in,
    const __nv_bfloat16* q_norm_w, const __nv_bfloat16* k_norm_w,
    __nv_bfloat16* q_out, __nv_bfloat16* gate_out,
    uint8_t* k_cache_q4, uint8_t* v_cache_q4,
    float* k_scale, float* v_scale,
    int T, const int32_t* d_pos, int Hq, int Hkv, int head_dim, int rotary_dim,
    float rope_theta, float eps, cudaStream_t stream);

// Batched multi-slot decode/verify: Q/K prep + partial RoPE + Q4 K/V cache write
void launch_qwen4_attn_qk_prep_batch_q4(
    const __nv_bfloat16* q_proj_out, const __nv_bfloat16* k_in, const __nv_bfloat16* v_in,
    const __nv_bfloat16* q_norm_w, const __nv_bfloat16* k_norm_w,
    __nv_bfloat16* q_out, __nv_bfloat16* gate_out,
    uint8_t* const* d_k_caches_q4, uint8_t* const* d_v_caches_q4,
    float* const* d_k_scales, float* const* d_v_scales,
    int B, int L, const int32_t* d_positions,
    int Hq, int Hkv, int head_dim, int rotary_dim, float rope_theta, float eps,
    cudaStream_t stream);

// Prefill & eager decode: dense causal attention (<= budget) or QSA top-k sparse attention (> budget)
void launch_qwen4_sparse_attn_q4(
    const __nv_bfloat16* q, const __nv_bfloat16* gate,
    const uint8_t* k_cache_q4, const uint8_t* v_cache_q4,
    const float* k_scale, const float* v_scale,
    const __nv_bfloat16* idx_q, const __nv_bfloat16* comp_k_cache,
    float* d_group_scores, int32_t* d_selected_groups,
    __nv_bfloat16* out,
    int T, int start_pos, int Hq, int Hkv, int head_dim,
    int idx_heads, int idx_dim, int compress_ratio, int budget,
    cudaStream_t stream);

// CUDA-Graph-safe T>=1 dense-or-sparse QSA attention reading *d_pos (Split-K GQA-8 + fallback)
void launch_qwen4_sparse_attn_q4_dpos(
    const __nv_bfloat16* q, const __nv_bfloat16* gate,
    const uint8_t* k_cache_q4, const uint8_t* v_cache_q4,
    const float* k_scale, const float* v_scale,
    const __nv_bfloat16* idx_q, const __nv_bfloat16* comp_k_cache,
    float* d_group_scores, int32_t* d_selected_groups,
    float* d_part_o, float* d_part_ml,
    __nv_bfloat16* out,
    int T, const int32_t* d_pos, int max_groups_stride, int Hq, int Hkv, int head_dim,
    int idx_heads, int idx_dim, int compress_ratio, int budget,
    cudaStream_t stream);

// CUDA-Graph-safe T=1 dense decode attention reading *d_pos
void launch_qwen4_dense_attn_decode_q4_dpos(
    const __nv_bfloat16* q, const __nv_bfloat16* gate,
    const uint8_t* k_cache_q4, const uint8_t* v_cache_q4,
    const float* k_scale, const float* v_scale,
    __nv_bfloat16* out, const int32_t* d_pos, int Hq, int Hkv, int head_dim,
    cudaStream_t stream);

// CUDA-Graph-safe T>=1 dense decode/verify attention reading *d_pos
void launch_qwen4_dense_attn_q4_dpos(
    const __nv_bfloat16* q, const __nv_bfloat16* gate,
    const uint8_t* k_cache_q4, const uint8_t* v_cache_q4,
    const float* k_scale, const float* v_scale,
    __nv_bfloat16* out, int T, const int32_t* d_pos, int Hq, int Hkv, int head_dim,
    cudaStream_t stream);

// Batched multi-slot dense attention (Split-K GQA-8 + Split-K + fallback)
void launch_qwen4_dense_attn_batch_q4(
    const __nv_bfloat16* q, const __nv_bfloat16* gate,
    uint8_t* const* d_k_caches_q4, uint8_t* const* d_v_caches_q4,
    float* const* d_k_scales, float* const* d_v_scales,
    float* d_part_o, float* d_part_ml,
    __nv_bfloat16* out, int B, int L, const int32_t* d_positions,
    int Hq, int Hkv, int head_dim, cudaStream_t stream);

// Batched multi-slot dense-or-sparse QSA attention (Split-K GQA-8 + fallback)
void launch_qwen4_sparse_attn_batch_q4(
    const __nv_bfloat16* q, const __nv_bfloat16* gate,
    uint8_t* const* d_k_caches_q4, uint8_t* const* d_v_caches_q4,
    float* const* d_k_scales, float* const* d_v_scales,
    const __nv_bfloat16* idx_q, __nv_bfloat16* const* d_comp_ks,
    float* d_group_scores, int32_t* d_selected_groups,
    float* d_part_o, float* d_part_ml,
    __nv_bfloat16* out,
    int B, int L, const int32_t* d_positions, int max_groups_stride,
    int Hq, int Hkv, int head_dim,
    int idx_heads, int idx_dim, int compress_ratio, int budget,
    cudaStream_t stream);

} // namespace ink
