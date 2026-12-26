#pragma once
#include "cuda/quant_skeleton.cuh"
#include "models/hy4_flash/cuda/kernels.cuh"
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cstdint>

namespace ink {
namespace hy4_cuda {

/** Block-wide FP32 sum reduction broadcast to all threads in the block. */
__device__ __forceinline__ float hy4_dfly_block_reduce_sum(float v) {
    __shared__ float s_sum[32];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    for (int mask = 16; mask > 0; mask >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, mask);
    }
    if (lane == 0) s_sum[warp] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        const int nwarps = (blockDim.x + 31) >> 5;
        for (int w = 0; w < nwarps; ++w) tot += s_sum[w];
        s_sum[0] = tot;
    }
    __syncthreads();
    const float total = s_sum[0];
    __syncthreads();
    return total;
}

/** Embeds `Q` DFly2.1 query tokens `[bonus, mask, ...]` into `out[Q, H]`. */
__global__ void hy4_dfly_embed_query_kernel(
    const int32_t* __restrict__ tokens,
    const __nv_bfloat16* __restrict__ embed_w,
    __nv_bfloat16* __restrict__ out,
    int Q,
    int H,
    int vocab_size) {
    const int q = blockIdx.y;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= Q || d >= H) return;
    int32_t tok = tokens[q];
    if (tok < 0 || tok >= vocab_size) tok = 0;
    out[static_cast<size_t>(q) * H + d] = embed_w[static_cast<size_t>(tok) * H + d];
}

/** RMSNorms `anchor_embed` with `enorm_w` and `target_hidden` with `hnorm_w` into `combined[2*H]`. */
__global__ void hy4_dfly_mtp_fusion_prep_kernel(
    const __nv_bfloat16* __restrict__ anchor_embed,
    const __nv_bfloat16* __restrict__ target_hidden,
    const __nv_bfloat16* __restrict__ enorm_w,
    const __nv_bfloat16* __restrict__ hnorm_w,
    __nv_bfloat16* __restrict__ combined,
    int H,
    float eps) {
    const int side = blockIdx.x;
    const __nv_bfloat16* src = (side == 0) ? anchor_embed : target_hidden;
    const __nv_bfloat16* w = (side == 0) ? enorm_w : hnorm_w;
    __nv_bfloat16* dst = combined + static_cast<size_t>(side) * H;

    float ss = 0.0f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        const float v = __bfloat162float(src[i]);
        ss += v * v;
    }
    const float inv = rsqrtf(hy4_dfly_block_reduce_sum(ss) / static_cast<float>(H) + eps);
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        const float v = __bfloat162float(src[i]) * inv * __bfloat162float(w[i]);
        dst[i] = __float2bfloat16(v);
    }
}

/** Applies gated MTP fusion residual to slot 0 (and slots 1..2 in `fuse012` mode). */
__global__ void hy4_dfly_mtp_fusion_add_kernel(
    __nv_bfloat16* __restrict__ blocks,
    const __nv_bfloat16* __restrict__ fused,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ gate1,
    const __nv_bfloat16* __restrict__ gate2,
    int Q,
    int H,
    bool fuse012) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= H) return;
    const float f = __bfloat162float(fused[d]);
    blocks[d] = __float2bfloat16(__bfloat162float(blocks[d]) + __bfloat162float(gate[d]) * f);
    if (fuse012 && gate1 != nullptr && Q > 1) {
        blocks[H + d] = __float2bfloat16(__bfloat162float(blocks[H + d]) + __bfloat162float(gate1[d]) * f);
    }
    if (fuse012 && gate2 != nullptr && Q > 2) {
        blocks[2 * H + d] = __float2bfloat16(__bfloat162float(blocks[2 * H + d]) + __bfloat162float(gate2[d]) * f);
    }
}

/** Builds per-query-slot sparse attention indices reusing target top-k history plus causal draft block. */
__global__ void hy4_dfly_build_reuse_indices_kernel(
    const int32_t* __restrict__ target_topk,
    int32_t* __restrict__ out_indices,
    int target_topk_len,
    int local_window,
    int Q,
    int anchor_pos) {
    const int q = blockIdx.y;
    const int out_w = target_topk_len + local_window + Q;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= Q || col >= out_w) return;

    const int window_start = anchor_pos - local_window;
    int32_t val = -1;
    if (col < target_topk_len) {
        const int32_t h = (target_topk != nullptr) ? target_topk[col] : -1;
        val = (h >= 0 && h < window_start) ? h : -1;
    } else if (col < target_topk_len + local_window) {
        const int pos = window_start + (col - target_topk_len);
        val = (pos >= 0) ? pos : -1;
    } else {
        const int bcol = col - target_topk_len - local_window;
        val = (bcol <= q) ? (anchor_pos + bcol) : -1;
    }
    out_indices[static_cast<size_t>(q) * out_w + col] = val;
}

/** RMSNorms `c_kv[512]` and applies RoPE at `anchor_pos + t`, writing into local `draft_kv_block[t]`. */
__global__ void hy4_dfly_prep_kv_rope_local_kernel(
    const __nv_bfloat16* __restrict__ kv_a,
    const __nv_bfloat16* __restrict__ kv_norm_w,
    __nv_bfloat16* __restrict__ draft_kv_block,
    int Q,
    int anchor_pos,
    const int32_t* __restrict__ d_pos_ptr,
    int kv_rank,
    int rope_dim,
    float rope_theta,
    float eps,
    bool rope_interleaved,
    Hy4RopeRows rope = {}) {
    const int t = blockIdx.x;
    if (t >= Q) return;
    const int ap = (d_pos_ptr != nullptr) ? d_pos_ptr[0] : anchor_pos;
    const int pos_i = ap + t;
    const int kv_stride = kv_rank + rope_dim;
    const __nv_bfloat16* src = kv_a + static_cast<size_t>(t) * kv_stride;
    __nv_bfloat16* dst = draft_kv_block + static_cast<size_t>(t) * kv_stride;

    float sq = 0.0f;
    for (int d = threadIdx.x; d < kv_rank; d += blockDim.x) {
        const float v = __bfloat162float(src[d]);
        sq += v * v;
    }
    const float inv = rsqrtf(hy4_dfly_block_reduce_sum(sq) / static_cast<float>(kv_rank) + eps);
    for (int d = threadIdx.x; d < kv_rank; d += blockDim.x) {
        dst[d] = __float2bfloat16(__bfloat162float(src[d]) * inv * __bfloat162float(kv_norm_w[d]));
    }
    const int half_r = rope_dim / 2;
    const float pos = static_cast<float>(pos_i);
    for (int i = threadIdx.x; i < half_r; i += blockDim.x) {
        const float freq = powf(rope_theta, -static_cast<float>(2 * i) / static_cast<float>(rope_dim));
        const float ang = rope.pos(t, i, pos) * freq;
        const float c = cosf(ang);
        const float s = sinf(ang);
        const int i0 = rope_interleaved ? (2 * i) : i;
        const int i1 = rope_interleaved ? (2 * i + 1) : (half_r + i);
        const float x0 = __bfloat162float(src[kv_rank + i0]);
        const float x1 = __bfloat162float(src[kv_rank + i1]);
        dst[kv_rank + i0] = __float2bfloat16(x0 * c - x1 * s);
        dst[kv_rank + i1] = __float2bfloat16(x1 * c + x0 * s);
    }
}

/** Online-softmax MLA attention for DFly2.1 reusing target KV cache (`< anchor_pos`) and local draft KV (`>= anchor_pos`). */
__global__ void hy4_dfly_mla_attn_reuse_kernel(
    const __nv_bfloat16* __restrict__ q_mla,
    const __nv_bfloat16* __restrict__ target_kv_cache,
    const __nv_bfloat16* __restrict__ draft_kv_block,
    const float* __restrict__ learnable_sink,
    const int32_t* __restrict__ reuse_indices,
    __nv_bfloat16* __restrict__ attn_lat,
    int Q,
    int local_heads,
    int anchor_pos,
    const int32_t* __restrict__ d_pos_ptr,
    int target_kv_cap,
    int kv_rank,
    int rope_dim,
    int reuse_k,
    float softmax_scale) {
    const int q_idx = blockIdx.y;
    const int h = blockIdx.x;
    if (q_idx >= Q || h >= local_heads) return;
    const int kv_stride = kv_rank + rope_dim;
    const int ap = (d_pos_ptr != nullptr) ? d_pos_ptr[0] : anchor_pos;
    const int cur_pos = ap + q_idx;
    const __nv_bfloat16* q = q_mla + (static_cast<size_t>(q_idx) * local_heads + h) * kv_stride;
    __nv_bfloat16* out = attn_lat + (static_cast<size_t>(q_idx) * local_heads + h) * kv_rank;

    const bool use_sparse = (reuse_indices != nullptr && reuse_k > 0);
    const int n_iter = use_sparse ? reuse_k : (cur_pos + 1);

    float m = (learnable_sink != nullptr) ? learnable_sink[h] : -CUDART_INF_F;
    float l = (learnable_sink != nullptr) ? 1.0f : 0.0f;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    const int d0 = threadIdx.x;
    const int d1 = threadIdx.x + 256;

    __shared__ float s_dot[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;

    for (int idx = 0; idx < n_iter; ++idx) {
        const int j = use_sparse ? reuse_indices[static_cast<size_t>(q_idx) * reuse_k + idx] : idx;
        if (j < 0 || j > cur_pos) continue;
        const __nv_bfloat16* kv = (j < ap)
                                      ? (target_kv_cache + static_cast<size_t>(hy4_ring_slot(j, target_kv_cap)) * kv_stride)
                                      : (draft_kv_block + static_cast<size_t>(j - ap) * kv_stride);
        float partial = 0.0f;
        for (int d = threadIdx.x; d < kv_stride; d += blockDim.x) {
            partial += __bfloat162float(q[d]) * __bfloat162float(kv[d]);
        }
        for (int mask = 16; mask > 0; mask >>= 1) partial += __shfl_xor_sync(0xFFFFFFFFu, partial, mask);
        if (lane == 0) s_dot[warp] = partial;
        __syncthreads();
        if (threadIdx.x == 0) {
            float tot = 0.0f;
            for (int w = 0; w < 8; ++w) tot += s_dot[w];
            s_dot[0] = tot * softmax_scale;
        }
        __syncthreads();
        const float score = s_dot[0];
        const float m_new = fmaxf(m, score);
        const float scale_old = expf(m - m_new);
        const float w_new = expf(score - m_new);
        l = l * scale_old + w_new;
        acc0 = acc0 * scale_old + w_new * __bfloat162float(kv[d0]);
        if (d1 < kv_rank) acc1 = acc1 * scale_old + w_new * __bfloat162float(kv[d1]);
        m = m_new;
        __syncthreads();
    }
    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    out[d0] = __float2bfloat16(acc0 * inv_l);
    if (d1 < kv_rank) out[d1] = __float2bfloat16(acc1 * inv_l);
}

/** Multi-token (`2 <= kQ <= 8`) KV-sharing DFly2.1 MLA attention kernel (reuses target KV once across all `kQ` slots). */
template <int kQ>
__global__ void hy4_dfly_mla_attn_reuse_batch_kernel(
    const __nv_bfloat16* __restrict__ q_mla,
    const __nv_bfloat16* __restrict__ target_kv_cache,
    const __nv_bfloat16* __restrict__ draft_kv_block,
    const float* __restrict__ learnable_sink,
    __nv_bfloat16* __restrict__ attn_lat,
    int local_heads,
    int anchor_pos,
    const int32_t* __restrict__ d_pos_ptr,
    int target_kv_cap,
    int kv_rank,
    int rope_dim,
    float softmax_scale) {
    const int h = blockIdx.x;
    if (h >= local_heads) return;
    const int kv_stride = kv_rank + rope_dim;
    const int ap = (d_pos_ptr != nullptr) ? d_pos_ptr[0] : anchor_pos;
    const int max_pos = ap + kQ - 1;

    extern __shared__ __nv_bfloat16 s_q_all[];
    for (int q = 0; q < kQ; ++q) {
        const __nv_bfloat16* qq = q_mla + (static_cast<size_t>(q) * local_heads + h) * kv_stride;
        __nv_bfloat16* dst = s_q_all + static_cast<size_t>(q) * kv_stride;
        for (int i = threadIdx.x; i < kv_stride; i += blockDim.x) dst[i] = qq[i];
    }
    __syncthreads();

    float m[kQ];
    float l[kQ];
    float acc0[kQ];
    float acc1[kQ];
    const float init_m = (learnable_sink != nullptr) ? learnable_sink[h] : -CUDART_INF_F;
    const float init_l = (learnable_sink != nullptr) ? 1.0f : 0.0f;
    #pragma unroll
    for (int q = 0; q < kQ; ++q) {
        m[q] = init_m;
        l[q] = init_l;
        acc0[q] = 0.0f;
        acc1[q] = 0.0f;
    }

    const int d0 = threadIdx.x;
    const int d1 = threadIdx.x + 256;
    const int d2 = threadIdx.x + 512;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    __shared__ float s_dot[8][kQ];

    for (int j = 0; j <= max_pos; ++j) {
        const __nv_bfloat16* kv = (j < ap)
                                      ? (target_kv_cache + static_cast<size_t>(hy4_ring_slot(j, target_kv_cap)) * kv_stride)
                                      : (draft_kv_block + static_cast<size_t>(j - ap) * kv_stride);
        const float kv0 = __bfloat162float(kv[d0]);
        const float kv1 = (d1 < kv_stride) ? __bfloat162float(kv[d1]) : 0.0f;
        const float kv2 = (d2 < kv_stride) ? __bfloat162float(kv[d2]) : 0.0f;

        #pragma unroll
        for (int q = 0; q < kQ; ++q) {
            const __nv_bfloat16* qq = s_q_all + static_cast<size_t>(q) * kv_stride;
            float partial = __bfloat162float(qq[d0]) * kv0;
            if (d1 < kv_stride) partial = fmaf(__bfloat162float(qq[d1]), kv1, partial);
            if (d2 < kv_stride) partial = fmaf(__bfloat162float(qq[d2]), kv2, partial);
            #pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) partial += __shfl_xor_sync(0xFFFFFFFFu, partial, mask);
            if (lane == 0) s_dot[warp][q] = partial;
        }
        __syncthreads();
        if (threadIdx.x < kQ) {
            const int q = threadIdx.x;
            float tot = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) tot += s_dot[w][q];
            s_dot[0][q] = tot * softmax_scale;
        }
        __syncthreads();
        #pragma unroll
        for (int q = 0; q < kQ; ++q) {
            if (j <= ap + q) {
                const float score = s_dot[0][q];
                const float m_new = fmaxf(m[q], score);
                const float scale_old = expf(m[q] - m_new);
                const float w_new = expf(score - m_new);
                l[q] = l[q] * scale_old + w_new;
                acc0[q] = fmaf(acc0[q], scale_old, w_new * kv0);
                if (d1 < kv_rank) acc1[q] = fmaf(acc1[q], scale_old, w_new * kv1);
                m[q] = m_new;
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int q = 0; q < kQ; ++q) {
        const float inv_l = (l[q] > 0.0f) ? (1.0f / l[q]) : 0.0f;
        __nv_bfloat16* out = attn_lat + (static_cast<size_t>(q) * local_heads + h) * kv_rank;
        out[d0] = __float2bfloat16(acc0[q] * inv_l);
        if (d1 < kv_rank) out[d1] = __float2bfloat16(acc1[q] * inv_l);
    }
}

/** Online-softmax MLA attention for DFly2.1 reusing split-scaled FP8 target KV (`< anchor_pos`) and BF16 draft KV. */
__global__ void hy4_dfly_mla_attn_reuse_fp8_kernel(
    const __nv_bfloat16* __restrict__ q_mla,
    const uint8_t* __restrict__ target_kv_fp8,
    const float* __restrict__ target_kv_scale,
    const __nv_bfloat16* __restrict__ draft_kv_block,
    const float* __restrict__ learnable_sink,
    const int32_t* __restrict__ reuse_indices,
    __nv_bfloat16* __restrict__ attn_lat,
    int Q,
    int local_heads,
    int anchor_pos,
    const int32_t* __restrict__ d_pos_ptr,
    int target_kv_cap,
    int kv_rank,
    int rope_dim,
    int reuse_k,
    float softmax_scale) {
    const int q_idx = blockIdx.y;
    const int h = blockIdx.x;
    if (q_idx >= Q || h >= local_heads) return;
    const int kv_stride = kv_rank + rope_dim;
    const int ap = (d_pos_ptr != nullptr) ? d_pos_ptr[0] : anchor_pos;
    const int cur_pos = ap + q_idx;
    const __nv_bfloat16* q = q_mla + (static_cast<size_t>(q_idx) * local_heads + h) * kv_stride;
    __nv_bfloat16* out = attn_lat + (static_cast<size_t>(q_idx) * local_heads + h) * kv_rank;

    const bool use_sparse = (reuse_indices != nullptr && reuse_k > 0);
    const int n_iter = use_sparse ? reuse_k : (cur_pos + 1);

    float m = (learnable_sink != nullptr) ? learnable_sink[h] : -CUDART_INF_F;
    float l = (learnable_sink != nullptr) ? 1.0f : 0.0f;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    const int d0 = threadIdx.x;
    const int d1 = threadIdx.x + 256;

    __shared__ float s_dot[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;

    for (int idx = 0; idx < n_iter; ++idx) {
        const int j = use_sparse ? reuse_indices[static_cast<size_t>(q_idx) * reuse_k + idx] : idx;
        if (j < 0 || j > cur_pos) continue;
        float partial = 0.0f;
        float v0 = 0.0f;
        float v1 = 0.0f;
        if (j < ap) {
            const int phys = hy4_ring_slot(j, target_kv_cap);
            const uint8_t* kv = target_kv_fp8 + static_cast<size_t>(phys) * kv_stride;
            const float sc_c = target_kv_scale[static_cast<size_t>(phys) * 2u];
            const float sc_pe = target_kv_scale[static_cast<size_t>(phys) * 2u + 1u];
            for (int d = threadIdx.x; d < kv_stride; d += blockDim.x) {
                const float sc = (d < kv_rank) ? sc_c : sc_pe;
                partial += __bfloat162float(q[d]) * (hy4_fp8_e4m3_to_f32(kv[d]) * sc);
            }
            v0 = hy4_fp8_e4m3_to_f32(kv[d0]) * sc_c;
            if (d1 < kv_rank) v1 = hy4_fp8_e4m3_to_f32(kv[d1]) * sc_c;
        } else {
            const __nv_bfloat16* kv = draft_kv_block + static_cast<size_t>(j - ap) * kv_stride;
            for (int d = threadIdx.x; d < kv_stride; d += blockDim.x) {
                partial += __bfloat162float(q[d]) * __bfloat162float(kv[d]);
            }
            v0 = __bfloat162float(kv[d0]);
            if (d1 < kv_rank) v1 = __bfloat162float(kv[d1]);
        }
        for (int mask = 16; mask > 0; mask >>= 1) partial += __shfl_xor_sync(0xFFFFFFFFu, partial, mask);
        if (lane == 0) s_dot[warp] = partial;
        __syncthreads();
        if (threadIdx.x == 0) {
            float tot = 0.0f;
            for (int w = 0; w < 8; ++w) tot += s_dot[w];
            s_dot[0] = tot * softmax_scale;
        }
        __syncthreads();
        const float score = s_dot[0];
        const float m_new = fmaxf(m, score);
        const float scale_old = expf(m - m_new);
        const float w_new = expf(score - m_new);
        l = l * scale_old + w_new;
        acc0 = acc0 * scale_old + w_new * v0;
        if (d1 < kv_rank) acc1 = acc1 * scale_old + w_new * v1;
        m = m_new;
        __syncthreads();
    }
    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    out[d0] = __float2bfloat16(acc0 * inv_l);
    if (d1 < kv_rank) out[d1] = __float2bfloat16(acc1 * inv_l);
}

/** Multi-token (`2 <= kQ <= 8`) KV-sharing DFly2.1 MLA attention reading split-scaled FP8 target KV (`< anchor_pos`). */
template <int kQ>
__global__ void hy4_dfly_mla_attn_reuse_batch_fp8_kernel(
    const __nv_bfloat16* __restrict__ q_mla,
    const uint8_t* __restrict__ target_kv_fp8,
    const float* __restrict__ target_kv_scale,
    const __nv_bfloat16* __restrict__ draft_kv_block,
    const float* __restrict__ learnable_sink,
    __nv_bfloat16* __restrict__ attn_lat,
    int local_heads,
    int anchor_pos,
    const int32_t* __restrict__ d_pos_ptr,
    int target_kv_cap,
    int kv_rank,
    int rope_dim,
    float softmax_scale) {
    const int h = blockIdx.x;
    if (h >= local_heads) return;
    const int kv_stride = kv_rank + rope_dim;
    const int ap = (d_pos_ptr != nullptr) ? d_pos_ptr[0] : anchor_pos;
    const int max_pos = ap + kQ - 1;

    extern __shared__ __nv_bfloat16 s_q_all[];
    for (int q = 0; q < kQ; ++q) {
        const __nv_bfloat16* qq = q_mla + (static_cast<size_t>(q) * local_heads + h) * kv_stride;
        __nv_bfloat16* dst = s_q_all + static_cast<size_t>(q) * kv_stride;
        for (int i = threadIdx.x; i < kv_stride; i += blockDim.x) dst[i] = qq[i];
    }
    __syncthreads();

    float m[kQ];
    float l[kQ];
    float acc0[kQ];
    float acc1[kQ];
    const float init_m = (learnable_sink != nullptr) ? learnable_sink[h] : -CUDART_INF_F;
    const float init_l = (learnable_sink != nullptr) ? 1.0f : 0.0f;
    #pragma unroll
    for (int q = 0; q < kQ; ++q) {
        m[q] = init_m;
        l[q] = init_l;
        acc0[q] = 0.0f;
        acc1[q] = 0.0f;
    }

    const int d0 = threadIdx.x;
    const int d1 = threadIdx.x + 256;
    const int d2 = threadIdx.x + 512;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    __shared__ float s_dot[8][kQ];

    for (int j = 0; j <= max_pos; ++j) {
        float kv0 = 0.0f;
        float kv1 = 0.0f;
        float kv2 = 0.0f;
        if (j < ap) {
            const int phys = hy4_ring_slot(j, target_kv_cap);
            const uint8_t* kv = target_kv_fp8 + static_cast<size_t>(phys) * kv_stride;
            const float sc_c = target_kv_scale[static_cast<size_t>(phys) * 2u];
            const float sc_pe = target_kv_scale[static_cast<size_t>(phys) * 2u + 1u];
            kv0 = hy4_fp8_e4m3_to_f32(kv[d0]) * ((d0 < kv_rank) ? sc_c : sc_pe);
            if (d1 < kv_stride) kv1 = hy4_fp8_e4m3_to_f32(kv[d1]) * ((d1 < kv_rank) ? sc_c : sc_pe);
            if (d2 < kv_stride) kv2 = hy4_fp8_e4m3_to_f32(kv[d2]) * ((d2 < kv_rank) ? sc_c : sc_pe);
        } else {
            const __nv_bfloat16* kv = draft_kv_block + static_cast<size_t>(j - ap) * kv_stride;
            kv0 = __bfloat162float(kv[d0]);
            if (d1 < kv_stride) kv1 = __bfloat162float(kv[d1]);
            if (d2 < kv_stride) kv2 = __bfloat162float(kv[d2]);
        }

        #pragma unroll
        for (int q = 0; q < kQ; ++q) {
            const __nv_bfloat16* qq = s_q_all + static_cast<size_t>(q) * kv_stride;
            float partial = __bfloat162float(qq[d0]) * kv0;
            if (d1 < kv_stride) partial = fmaf(__bfloat162float(qq[d1]), kv1, partial);
            if (d2 < kv_stride) partial = fmaf(__bfloat162float(qq[d2]), kv2, partial);
            #pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) partial += __shfl_xor_sync(0xFFFFFFFFu, partial, mask);
            if (lane == 0) s_dot[warp][q] = partial;
        }
        __syncthreads();
        if (threadIdx.x < kQ) {
            const int q = threadIdx.x;
            float tot = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) tot += s_dot[w][q];
            s_dot[0][q] = tot * softmax_scale;
        }
        __syncthreads();
        #pragma unroll
        for (int q = 0; q < kQ; ++q) {
            if (j <= ap + q) {
                const float score = s_dot[0][q];
                const float m_new = fmaxf(m[q], score);
                const float scale_old = expf(m[q] - m_new);
                const float w_new = expf(score - m_new);
                l[q] = l[q] * scale_old + w_new;
                acc0[q] = fmaf(acc0[q], scale_old, w_new * kv0);
                if (d1 < kv_rank) acc1[q] = fmaf(acc1[q], scale_old, w_new * kv1);
                m[q] = m_new;
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int q = 0; q < kQ; ++q) {
        const float inv_l = (l[q] > 0.0f) ? (1.0f / l[q]) : 0.0f;
        __nv_bfloat16* out = attn_lat + (static_cast<size_t>(q) * local_heads + h) * kv_rank;
        out[d0] = __float2bfloat16(acc0[q] * inv_l);
        if (d1 < kv_rank) out[d1] = __float2bfloat16(acc1[q] * inv_l);
    }
}

/** Weight-sharing 128-bit FP8 E4M3FN `128x128` linear over `1 <= kT <= 16` rows writing FP32 logits `[kT, N]`. */
template <int kT>
__global__ void hy4_dfly_fp8_b128_linear_f32_batch_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_fp8,
    const __nv_bfloat16* __restrict__ w_scale,
    float* __restrict__ y,
    int N,
    int K,
    int block_r,
    int block_c) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * (blockDim.x >> 5) + warp;
    if (row >= N) return;

    const uint8_t* wr = w_fp8 + static_cast<size_t>(row) * K;
    const int sc_cols = (K + block_c - 1) / block_c;
    const int sr_idx = (block_r == 128) ? (row >> 7) : (row / block_r);
    const __nv_bfloat16* sr = w_scale + static_cast<size_t>(sr_idx) * sc_cols;
    const bool bc128 = (block_c == 128);

    float acc[kT];
    #pragma unroll
    for (int t = 0; t < kT; ++t) acc[t] = 0.0f;

    for (int c = lane * 16; c < K; c += 512) {
        const float sc = __bfloat162float(sr[bc128 ? (c >> 7) : (c / block_c)]);
        const uint4 w16 = *reinterpret_cast<const uint4*>(wr + c);
        const uint32_t words[4] = {w16.x, w16.y, w16.z, w16.w};
        float2 wf[8];
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t w4 = words[g];
            wf[g * 2] = __half22float2(__nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(w4 & 0xFFFFu), __NV_E4M3));
            wf[g * 2 + 1] = __half22float2(__nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(w4 >> 16), __NV_E4M3));
        }
        #pragma unroll
        for (int t = 0; t < kT; ++t) {
            const __nv_bfloat16* xt = x + static_cast<size_t>(t) * K + c;
            const float4 xa = *reinterpret_cast<const float4*>(xt);
            const float4 xb = *reinterpret_cast<const float4*>(xt + 8);
            const __nv_bfloat162* xpa = reinterpret_cast<const __nv_bfloat162*>(&xa);
            const __nv_bfloat162* xpb = reinterpret_cast<const __nv_bfloat162*>(&xb);
            float sub = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 xv = __bfloat1622float2(xpa[i]);
                sub = fmaf(wf[i].x, xv.x, fmaf(wf[i].y, xv.y, sub));
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 xv = __bfloat1622float2(xpb[i]);
                sub = fmaf(wf[4 + i].x, xv.x, fmaf(wf[4 + i].y, xv.y, sub));
            }
            acc[t] = fmaf(sub, sc, acc[t]);
        }
    }
    #pragma unroll
    for (int t = 0; t < kT; ++t) {
        for (int mask = 16; mask > 0; mask >>= 1) acc[t] += __shfl_xor_sync(0xFFFFFFFFu, acc[t], mask);
        if (lane == 0) y[static_cast<size_t>(t) * N + row] = acc[t];
    }
}

/** Prepares `combined[2*H] = concat(rmsnorm(slot_hidden), rmsnorm(embed[prev_tok]))` for logit correction. */
__global__ void hy4_dfly_lc_prep_kernel(
    const __nv_bfloat16* __restrict__ slot_hidden,
    const __nv_bfloat16* __restrict__ embed_w,
    int32_t prev_tok,
    const int32_t* __restrict__ prev_tok_ptr,
    int vocab_size,
    const __nv_bfloat16* __restrict__ hidden_norm_w,
    const __nv_bfloat16* __restrict__ embed_norm_w,
    __nv_bfloat16* __restrict__ combined,
    int H,
    float eps) {
    const int side = blockIdx.x;
    if (prev_tok_ptr != nullptr) prev_tok = prev_tok_ptr[0];
    if (prev_tok < 0 || prev_tok >= vocab_size) prev_tok = 0;
    const __nv_bfloat16* src = (side == 0) ? slot_hidden : (embed_w + static_cast<size_t>(prev_tok) * H);
    const __nv_bfloat16* w = (side == 0) ? hidden_norm_w : embed_norm_w;
    __nv_bfloat16* dst = combined + static_cast<size_t>(side) * H;

    float ss = 0.0f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        const float v = __bfloat162float(src[i]);
        ss += v * v;
    }
    const float inv = rsqrtf(hy4_dfly_block_reduce_sum(ss) / static_cast<float>(H) + eps);
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        dst[i] = __float2bfloat16(__bfloat162float(src[i]) * inv * __bfloat162float(w[i]));
    }
}

/** Fused INT4 group-128 `gate_proj` + `up_proj` + SwiGLU for DFly2.1 logit correction. */
__global__ void hy4_dfly_lc_gate_up_swiglu_int4_kernel(
    const __nv_bfloat16* __restrict__ combined,
    const uint32_t* __restrict__ gate_packed,
    const __nv_bfloat16* __restrict__ gate_scale,
    const uint32_t* __restrict__ up_packed,
    const __nv_bfloat16* __restrict__ up_scale,
    __nv_bfloat16* __restrict__ act_out,
    int rows,
    int cols,
    int group_size) {
    extern __shared__ __nv_bfloat16 s_x[];
    for (int i = threadIdx.x; i < cols; i += blockDim.x) s_x[i] = combined[i];
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * (blockDim.x >> 5) + warp;
    if (r >= rows) return;

    const int k_words = cols >> 3;
    const int k_groups = cols / group_size;
    float g = 0.0f;
    float u = 0.0f;
    ink::cuda_quant::CtInt4Group128Decoder::dot_gate_up_row_warp_bf16(
        gate_packed + static_cast<size_t>(r) * k_words,
        up_packed + static_cast<size_t>(r) * k_words,
        gate_scale + static_cast<size_t>(r) * k_groups,
        up_scale + static_cast<size_t>(r) * k_groups,
        s_x, k_words, group_size, lane, g, u);
    if (lane == 0) {
        const float silu_g = g / (1.0f + expf(-g));
        act_out[r] = __float2bfloat16(silu_g * u);
    }
}

/** INT4 group-128 `down_proj` for DFly2.1 logit correction (`[rank, inter_loc]`). */
__global__ void hy4_dfly_lc_down_int4_kernel(
    const __nv_bfloat16* __restrict__ act,
    const uint32_t* __restrict__ down_packed,
    const __nv_bfloat16* __restrict__ down_scale,
    __nv_bfloat16* __restrict__ low_out,
    int rows,
    int cols,
    int group_size) {
    extern __shared__ __nv_bfloat16 s_x[];
    for (int i = threadIdx.x; i < cols; i += blockDim.x) s_x[i] = act[i];
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * (blockDim.x >> 5) + warp;
    if (r >= rows) return;

    const int k_words = cols >> 3;
    const int k_groups = cols / group_size;
    const float acc = ink::cuda_quant::CtInt4Group128Decoder::dot_row_warp_bf16(
        down_packed + static_cast<size_t>(r) * k_words,
        down_scale + static_cast<size_t>(r) * k_groups,
        s_x, k_words, group_size, lane);
    if (lane == 0) low_out[r] = __float2bfloat16(acc);
}

/** Multiplies `low[rank]` in-place by scalar `slot_scale[step]`. */
__global__ void hy4_dfly_scale_bf16_kernel(
    __nv_bfloat16* __restrict__ low,
    const float* __restrict__ slot_scale,
    int step,
    int rank) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rank) return;
    low[i] = __float2bfloat16(__bfloat162float(low[i]) * slot_scale[step]);
}

/** INT4 group-128 `out_proj` (`[vocab_loc, rank]`) added directly into FP32 `logits[vocab_loc]`. */
__global__ void hy4_dfly_lc_out_add_int4_kernel(
    const __nv_bfloat16* __restrict__ low,
    const uint32_t* __restrict__ out_packed,
    const __nv_bfloat16* __restrict__ out_scale,
    float* __restrict__ logits,
    int vocab_loc,
    int rank,
    int group_size) {
    extern __shared__ __nv_bfloat16 s_x[];
    for (int i = threadIdx.x; i < rank; i += blockDim.x) s_x[i] = low[i];
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int v = blockIdx.x * (blockDim.x >> 5) + warp;
    if (v >= vocab_loc) return;

    const int k_words = rank >> 3;
    const int k_groups = rank / group_size;
    const float delta = ink::cuda_quant::CtInt4Group128Decoder::dot_row_warp_bf16(
        out_packed + static_cast<size_t>(v) * k_words,
        out_scale + static_cast<size_t>(v) * k_groups,
        s_x, k_words, group_size, lane);
    if (lane == 0) logits[v] += delta;
}

/** Computes `sigmoid(dot(proj_w, concat(slot_hidden, lc_low?)) + proj_bias)` for one draft slot. */
__global__ void hy4_dfly_confidence_head_kernel(
    const __nv_bfloat16* __restrict__ slot_hidden,
    const __nv_bfloat16* __restrict__ lc_low,
    const __nv_bfloat16* __restrict__ proj_w,
    const float* __restrict__ proj_bias,
    float* __restrict__ out_prob,
    int H,
    int rank,
    bool with_lc) {
    float acc = 0.0f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        acc += __bfloat162float(slot_hidden[i]) * __bfloat162float(proj_w[i]);
    }
    if (with_lc && lc_low != nullptr) {
        for (int i = threadIdx.x; i < rank; i += blockDim.x) {
            acc += __bfloat162float(lc_low[i]) * __bfloat162float(proj_w[H + i]);
        }
    }
    const float tot = hy4_dfly_block_reduce_sum(acc);
    if (threadIdx.x == 0) {
        const float b = (proj_bias != nullptr) ? proj_bias[0] : 0.0f;
        out_prob[0] = 1.0f / (1.0f + expf(-(tot + b)));
    }
}

/** RMSNorms `anchor_embed[g]` and `last_target_hidden[slot(g)]` for `G` slots into `combined[G, 2*H]`. */
__global__ void hy4_dfly_mtp_fusion_prep_batch_kernel(
    const __nv_bfloat16* __restrict__ blocks,
    __nv_bfloat16* const* __restrict__ last_hidden_by_slot,
    const int32_t* __restrict__ row_slots,
    const __nv_bfloat16* __restrict__ enorm_w,
    const __nv_bfloat16* __restrict__ hnorm_w,
    __nv_bfloat16* __restrict__ combined,
    int Q,
    int H,
    float eps) {
    const int side = blockIdx.x;
    const int g = blockIdx.y;
    const int slot = row_slots[g * Q];
    const __nv_bfloat16* src = (side == 0) ? (blocks + static_cast<size_t>(g) * Q * H) : last_hidden_by_slot[slot];
    const __nv_bfloat16* w = (side == 0) ? enorm_w : hnorm_w;
    __nv_bfloat16* dst = combined + (static_cast<size_t>(g) * 2u + side) * H;

    float ss = 0.0f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        const float v = __bfloat162float(src[i]);
        ss += v * v;
    }
    const float inv = rsqrtf(hy4_dfly_block_reduce_sum(ss) / static_cast<float>(H) + eps);
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        const float v = __bfloat162float(src[i]) * inv * __bfloat162float(w[i]);
        dst[i] = __float2bfloat16(v);
    }
}

/** Applies gated MTP fusion residual across `G` slots in one launch. */
__global__ void hy4_dfly_mtp_fusion_add_batch_kernel(
    __nv_bfloat16* __restrict__ blocks,
    const __nv_bfloat16* __restrict__ fused,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ gate1,
    const __nv_bfloat16* __restrict__ gate2,
    int Q,
    int H,
    bool fuse012) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int g = blockIdx.y;
    if (d >= H) return;
    __nv_bfloat16* dst = blocks + static_cast<size_t>(g) * Q * H;
    const float f = __bfloat162float(fused[static_cast<size_t>(g) * H + d]);
    dst[d] = __float2bfloat16(__bfloat162float(dst[d]) + __bfloat162float(gate[d]) * f);
    if (fuse012 && gate1 != nullptr && Q > 1) {
        dst[H + d] = __float2bfloat16(__bfloat162float(dst[H + d]) + __bfloat162float(gate1[d]) * f);
    }
    if (fuse012 && gate2 != nullptr && Q > 2) {
        dst[2 * H + d] = __float2bfloat16(__bfloat162float(dst[2 * H + d]) + __bfloat162float(gate2[d]) * f);
    }
}

/** RMSNorms `c_kv[512]` and applies RoPE for `G` slots x `Q` rows into `draft_kv_block[G * Q, kv_stride]`. */
__global__ void hy4_dfly_prep_kv_rope_local_batch_kernel(
    const __nv_bfloat16* __restrict__ kv_a,
    const __nv_bfloat16* __restrict__ kv_norm_w,
    __nv_bfloat16* __restrict__ draft_kv_block,
    const int32_t* __restrict__ d_row_pos,
    int Q,
    int kv_rank,
    int rope_dim,
    float rope_theta,
    float eps,
    bool rope_interleaved,
    Hy4RopeRows rope = {}) {
    const int t = blockIdx.x;
    const int g = blockIdx.y;
    if (t >= Q) return;
    const size_t row = static_cast<size_t>(g) * Q + t;
    const int pos_i = d_row_pos[row];
    const int kv_stride = kv_rank + rope_dim;
    const __nv_bfloat16* src = kv_a + row * kv_stride;
    __nv_bfloat16* dst = draft_kv_block + row * kv_stride;

    float sq = 0.0f;
    for (int d = threadIdx.x; d < kv_rank; d += blockDim.x) {
        const float v = __bfloat162float(src[d]);
        sq += v * v;
    }
    const float inv = rsqrtf(hy4_dfly_block_reduce_sum(sq) / static_cast<float>(kv_rank) + eps);
    for (int d = threadIdx.x; d < kv_rank; d += blockDim.x) {
        dst[d] = __float2bfloat16(__bfloat162float(src[d]) * inv * __bfloat162float(kv_norm_w[d]));
    }
    const int half_r = rope_dim / 2;
    const float pos = static_cast<float>(pos_i);
    for (int i = threadIdx.x; i < half_r; i += blockDim.x) {
        const float freq = powf(rope_theta, -static_cast<float>(2 * i) / static_cast<float>(rope_dim));
        const float ang = rope.pos(static_cast<int>(row), i, pos) * freq;
        const float c = cosf(ang);
        const float s = sinf(ang);
        const int i0 = rope_interleaved ? (2 * i) : i;
        const int i1 = rope_interleaved ? (2 * i + 1) : (half_r + i);
        const float x0 = __bfloat162float(src[kv_rank + i0]);
        const float x1 = __bfloat162float(src[kv_rank + i1]);
        dst[kv_rank + i0] = __float2bfloat16(x0 * c - x1 * s);
        dst[kv_rank + i1] = __float2bfloat16(x1 * c + x0 * s);
    }
}

/** Multi-slot, multi-token (`2 <= kQ <= 8`) KV-sharing DFly2.1 MLA attention over BF16 target KV via slot table. */
template <int kQ>
__global__ void hy4_dfly_mla_attn_reuse_batch_slots_kernel(
    const __nv_bfloat16* __restrict__ q_mla,
    __nv_bfloat16* const* __restrict__ target_kv_by_slot,
    const __nv_bfloat16* __restrict__ draft_kv_block,
    const float* __restrict__ learnable_sink,
    __nv_bfloat16* __restrict__ attn_lat,
    const int32_t* __restrict__ d_row_pos,
    const int32_t* __restrict__ d_row_slot,
    int local_heads,
    int target_kv_cap,
    int kv_rank,
    int rope_dim,
    float softmax_scale) {
    const int h = blockIdx.x;
    const int g = blockIdx.y;
    if (h >= local_heads) return;
    const size_t row0 = static_cast<size_t>(g) * kQ;
    const int ap = d_row_pos[row0];
    const int slot = d_row_slot[row0];
    const __nv_bfloat16* target_kv_cache = target_kv_by_slot[slot];
    const int kv_stride = kv_rank + rope_dim;
    const __nv_bfloat16* q_base = q_mla + row0 * local_heads * kv_stride;
    const __nv_bfloat16* dk_base = draft_kv_block + row0 * kv_stride;
    __nv_bfloat16* out_base = attn_lat + row0 * local_heads * kv_rank;
    const int max_pos = ap + kQ - 1;

    extern __shared__ __nv_bfloat16 s_q_all[];
    for (int q = 0; q < kQ; ++q) {
        const __nv_bfloat16* qq = q_base + (static_cast<size_t>(q) * local_heads + h) * kv_stride;
        __nv_bfloat16* dst = s_q_all + static_cast<size_t>(q) * kv_stride;
        for (int i = threadIdx.x; i < kv_stride; i += blockDim.x) dst[i] = qq[i];
    }
    __syncthreads();

    float m[kQ], l[kQ], acc0[kQ], acc1[kQ];
    const float init_m = (learnable_sink != nullptr) ? learnable_sink[h] : -CUDART_INF_F;
    const float init_l = (learnable_sink != nullptr) ? 1.0f : 0.0f;
    #pragma unroll
    for (int q = 0; q < kQ; ++q) {
        m[q] = init_m;
        l[q] = init_l;
        acc0[q] = 0.0f;
        acc1[q] = 0.0f;
    }

    const int d0 = threadIdx.x;
    const int d1 = threadIdx.x + 256;
    const int d2 = threadIdx.x + 512;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    __shared__ float s_dot[8][kQ];

    for (int j = 0; j <= max_pos; ++j) {
        const __nv_bfloat16* kv = (j < ap)
            ? (target_kv_cache + static_cast<size_t>(hy4_ring_slot(j, target_kv_cap)) * kv_stride)
            : (dk_base + static_cast<size_t>(j - ap) * kv_stride);
        const float kv0 = __bfloat162float(kv[d0]);
        const float kv1 = (d1 < kv_stride) ? __bfloat162float(kv[d1]) : 0.0f;
        const float kv2 = (d2 < kv_stride) ? __bfloat162float(kv[d2]) : 0.0f;
        #pragma unroll
        for (int q = 0; q < kQ; ++q) {
            const __nv_bfloat16* qq = s_q_all + static_cast<size_t>(q) * kv_stride;
            float partial = __bfloat162float(qq[d0]) * kv0;
            if (d1 < kv_stride) partial = fmaf(__bfloat162float(qq[d1]), kv1, partial);
            if (d2 < kv_stride) partial = fmaf(__bfloat162float(qq[d2]), kv2, partial);
            #pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) partial += __shfl_xor_sync(0xFFFFFFFFu, partial, mask);
            if (lane == 0) s_dot[warp][q] = partial;
        }
        __syncthreads();
        if (threadIdx.x < kQ) {
            const int q = threadIdx.x;
            float tot = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) tot += s_dot[w][q];
            s_dot[0][q] = tot * softmax_scale;
        }
        __syncthreads();
        #pragma unroll
        for (int q = 0; q < kQ; ++q) {
            if (j <= ap + q) {
                const float score = s_dot[0][q];
                const float m_new = fmaxf(m[q], score);
                const float scale_old = expf(m[q] - m_new);
                const float w_new = expf(score - m_new);
                l[q] = l[q] * scale_old + w_new;
                acc0[q] = fmaf(acc0[q], scale_old, w_new * kv0);
                if (d1 < kv_rank) acc1[q] = fmaf(acc1[q], scale_old, w_new * kv1);
                m[q] = m_new;
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int q = 0; q < kQ; ++q) {
        const float inv_l = (l[q] > 0.0f) ? (1.0f / l[q]) : 0.0f;
        __nv_bfloat16* out = out_base + (static_cast<size_t>(q) * local_heads + h) * kv_rank;
        out[d0] = __float2bfloat16(acc0[q] * inv_l);
        if (d1 < kv_rank) out[d1] = __float2bfloat16(acc1[q] * inv_l);
    }
}

/** Multi-slot, multi-token (`2 <= kQ <= 8`) KV-sharing DFly2.1 MLA attention over split-scaled FP8 target KV via slot table. */
template <int kQ>
__global__ void hy4_dfly_mla_attn_reuse_batch_fp8_slots_kernel(
    const __nv_bfloat16* __restrict__ q_mla,
    uint8_t* const* __restrict__ target_kv_fp8_by_slot,
    float* const* __restrict__ target_kv_scale_by_slot,
    const __nv_bfloat16* __restrict__ draft_kv_block,
    const float* __restrict__ learnable_sink,
    __nv_bfloat16* __restrict__ attn_lat,
    const int32_t* __restrict__ d_row_pos,
    const int32_t* __restrict__ d_row_slot,
    int local_heads,
    int target_kv_cap,
    int kv_rank,
    int rope_dim,
    float softmax_scale) {
    const int h = blockIdx.x;
    const int g = blockIdx.y;
    if (h >= local_heads) return;
    const size_t row0 = static_cast<size_t>(g) * kQ;
    const int ap = d_row_pos[row0];
    const int slot = d_row_slot[row0];
    const uint8_t* target_kv_fp8 = target_kv_fp8_by_slot[slot];
    const float* target_kv_scale = target_kv_scale_by_slot[slot];
    const int kv_stride = kv_rank + rope_dim;
    const __nv_bfloat16* q_base = q_mla + row0 * local_heads * kv_stride;
    const __nv_bfloat16* dk_base = draft_kv_block + row0 * kv_stride;
    __nv_bfloat16* out_base = attn_lat + row0 * local_heads * kv_rank;
    const int max_pos = ap + kQ - 1;

    extern __shared__ __nv_bfloat16 s_q_all[];
    for (int q = 0; q < kQ; ++q) {
        const __nv_bfloat16* qq = q_base + (static_cast<size_t>(q) * local_heads + h) * kv_stride;
        __nv_bfloat16* dst = s_q_all + static_cast<size_t>(q) * kv_stride;
        for (int i = threadIdx.x; i < kv_stride; i += blockDim.x) dst[i] = qq[i];
    }
    __syncthreads();

    float m[kQ], l[kQ], acc0[kQ], acc1[kQ];
    const float init_m = (learnable_sink != nullptr) ? learnable_sink[h] : -CUDART_INF_F;
    const float init_l = (learnable_sink != nullptr) ? 1.0f : 0.0f;
    #pragma unroll
    for (int q = 0; q < kQ; ++q) {
        m[q] = init_m;
        l[q] = init_l;
        acc0[q] = 0.0f;
        acc1[q] = 0.0f;
    }

    const int d0 = threadIdx.x;
    const int d1 = threadIdx.x + 256;
    const int d2 = threadIdx.x + 512;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    __shared__ float s_dot[8][kQ];

    for (int j = 0; j <= max_pos; ++j) {
        float kv0 = 0.0f;
        float kv1 = 0.0f;
        float kv2 = 0.0f;
        if (j < ap) {
            const int phys = hy4_ring_slot(j, target_kv_cap);
            const uint8_t* kv = target_kv_fp8 + static_cast<size_t>(phys) * kv_stride;
            const float sc_c = target_kv_scale[static_cast<size_t>(phys) * 2u];
            const float sc_pe = target_kv_scale[static_cast<size_t>(phys) * 2u + 1u];
            kv0 = hy4_fp8_e4m3_to_f32(kv[d0]) * ((d0 < kv_rank) ? sc_c : sc_pe);
            if (d1 < kv_stride) kv1 = hy4_fp8_e4m3_to_f32(kv[d1]) * ((d1 < kv_rank) ? sc_c : sc_pe);
            if (d2 < kv_stride) kv2 = hy4_fp8_e4m3_to_f32(kv[d2]) * ((d2 < kv_rank) ? sc_c : sc_pe);
        } else {
            const __nv_bfloat16* kv = dk_base + static_cast<size_t>(j - ap) * kv_stride;
            kv0 = __bfloat162float(kv[d0]);
            if (d1 < kv_stride) kv1 = __bfloat162float(kv[d1]);
            if (d2 < kv_stride) kv2 = __bfloat162float(kv[d2]);
        }
        #pragma unroll
        for (int q = 0; q < kQ; ++q) {
            const __nv_bfloat16* qq = s_q_all + static_cast<size_t>(q) * kv_stride;
            float partial = __bfloat162float(qq[d0]) * kv0;
            if (d1 < kv_stride) partial = fmaf(__bfloat162float(qq[d1]), kv1, partial);
            if (d2 < kv_stride) partial = fmaf(__bfloat162float(qq[d2]), kv2, partial);
            #pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) partial += __shfl_xor_sync(0xFFFFFFFFu, partial, mask);
            if (lane == 0) s_dot[warp][q] = partial;
        }
        __syncthreads();
        if (threadIdx.x < kQ) {
            const int q = threadIdx.x;
            float tot = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) tot += s_dot[w][q];
            s_dot[0][q] = tot * softmax_scale;
        }
        __syncthreads();
        #pragma unroll
        for (int q = 0; q < kQ; ++q) {
            if (j <= ap + q) {
                const float score = s_dot[0][q];
                const float m_new = fmaxf(m[q], score);
                const float scale_old = expf(m[q] - m_new);
                const float w_new = expf(score - m_new);
                l[q] = l[q] * scale_old + w_new;
                acc0[q] = fmaf(acc0[q], scale_old, w_new * kv0);
                if (d1 < kv_rank) acc1[q] = fmaf(acc1[q], scale_old, w_new * kv1);
                m[q] = m_new;
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int q = 0; q < kQ; ++q) {
        const float inv_l = (l[q] > 0.0f) ? (1.0f / l[q]) : 0.0f;
        __nv_bfloat16* out = out_base + (static_cast<size_t>(q) * local_heads + h) * kv_rank;
        out[d0] = __float2bfloat16(acc0[q] * inv_l);
        if (d1 < kv_rank) out[d1] = __float2bfloat16(acc1[q] * inv_l);
    }
}

/** Gathers `[G, Q, H]` into step-major `[k_eff, G, H]` starting at `slot_off`. */
__global__ void hy4_dfly_gather_step_hidden_kernel(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    int G,
    int Q,
    int k_eff,
    int slot_off,
    int H) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int idx = blockIdx.y;
    if (d >= H || idx >= k_eff * G) return;
    const int step = idx / G;
    const int g = idx % G;
    dst[static_cast<size_t>(idx) * H + d] = src[(static_cast<size_t>(g) * Q + slot_off + step) * H + d];
}

/** Gathers and RMSNorms `embed_w[prev_tok[g]]` for `G` slots into `normed_e[G, H]`. */
__global__ void hy4_dfly_lc_embed_norm_batch_kernel(
    const int32_t* __restrict__ prev_toks,
    int tok_stride,
    const __nv_bfloat16* __restrict__ embed_w,
    int vocab_size,
    const __nv_bfloat16* __restrict__ embed_norm_w,
    __nv_bfloat16* __restrict__ normed_e,
    int H,
    float eps) {
    const int g = blockIdx.x;
    int32_t tok = prev_toks[static_cast<size_t>(g) * tok_stride];
    if (tok < 0 || tok >= vocab_size) tok = 0;
    const __nv_bfloat16* src = embed_w + static_cast<size_t>(tok) * H;
    __nv_bfloat16* dst = normed_e + static_cast<size_t>(g) * H;

    float ss = 0.0f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        const float v = __bfloat162float(src[i]);
        ss += v * v;
    }
    const float inv = rsqrtf(hy4_dfly_block_reduce_sum(ss) / static_cast<float>(H) + eps);
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        dst[i] = __float2bfloat16(__bfloat162float(src[i]) * inv * __bfloat162float(embed_norm_w[i]));
    }
}

/** Computes `sigmoid(dot(proj_w, concat(slot_hidden, lc_low?)) + proj_bias)` across `G` draft slots. */
__global__ void hy4_dfly_confidence_head_batch_kernel(
    const __nv_bfloat16* __restrict__ slot_hidden,
    const __nv_bfloat16* __restrict__ lc_low,
    const __nv_bfloat16* __restrict__ proj_w,
    const float* __restrict__ proj_bias,
    float* __restrict__ out_prob,
    int H,
    int rank,
    bool with_lc) {
    const int g = blockIdx.x;
    const __nv_bfloat16* sh = slot_hidden + static_cast<size_t>(g) * H;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        acc += __bfloat162float(sh[i]) * __bfloat162float(proj_w[i]);
    }
    if (with_lc && lc_low != nullptr) {
        const __nv_bfloat16* ll = lc_low + static_cast<size_t>(g) * rank;
        for (int i = threadIdx.x; i < rank; i += blockDim.x) {
            acc += __bfloat162float(ll[i]) * __bfloat162float(proj_w[H + i]);
        }
    }
    const float tot = hy4_dfly_block_reduce_sum(acc);
    if (threadIdx.x == 0) {
        const float b = (proj_bias != nullptr) ? proj_bias[0] : 0.0f;
        out_prob[g] = 1.0f / (1.0f + expf(-(tot + b)));
    }
}

/** Computes per-row `(max_val, global_idx)` argmax over `L` rows of `[L, vocab_loc]`. */
__global__ void hy4_dfly_argmax_batch_f32_kernel(
    const float* __restrict__ logits,
    float* __restrict__ out_vals,
    int32_t* __restrict__ out_idxs,
    int L,
    int vocab_loc,
    int vocab_start) {
    const int row = blockIdx.x;
    if (row >= L) return;
    const float* lr = logits + static_cast<size_t>(row) * vocab_loc;
    float best_v = -CUDART_INF_F;
    int32_t best_i = vocab_start;
    for (int i = threadIdx.x; i < vocab_loc; i += blockDim.x) {
        const float v = lr[i];
        if (v > best_v || (v == best_v && (vocab_start + i) < best_i)) {
            best_v = v;
            best_i = vocab_start + i;
        }
    }
    __shared__ float s_v[8];
    __shared__ int32_t s_i[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    for (int mask = 16; mask > 0; mask >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, mask);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, mask);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane == 0) {
        s_v[warp] = best_v;
        s_i[warp] = best_i;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float fv = -CUDART_INF_F;
        int32_t fi = vocab_start;
        for (int w = 0; w < 8; ++w) {
            if (s_v[w] > fv || (s_v[w] == fv && s_i[w] < fi)) {
                fv = s_v[w];
                fi = s_i[w];
            }
        }
        out_vals[row] = fv;
        out_idxs[row] = fi;
    }
}

}
}
