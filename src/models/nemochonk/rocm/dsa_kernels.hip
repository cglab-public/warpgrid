#include "models/nemochonk/rocm/dsa_kernels.hpp"
#include "models/nemochonk/rocm/kernels.hpp"
#include "rocm/kernel_primitives.hiph"
#include <cmath>
#include <cstdlib>
#include <cstring>

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
    defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || \
    defined(__gfx1152__) || defined(__gfx1153__) || defined(__gfx11_generic__)
#define DSA_IS_GFX11_RDNA3 1
#else
#define DSA_IS_GFX11_RDNA3 0
#endif

namespace ink {

namespace {

using dsa_f32x8_t = float __attribute__((ext_vector_type(8)));
using dsa_s16x16_t = short __attribute__((ext_vector_type(16)));

__device__ __forceinline__ float dsa_wave32_sum(float v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

__device__ __forceinline__ float dsa_wave32_max(float v) {
    float o;
    o = __shfl_xor(v, 16, 32); if (o > v) v = o;
    o = __shfl_xor(v, 8, 32); if (o > v) v = o;
    o = __shfl_xor(v, 4, 32); if (o > v) v = o;
    o = __shfl_xor(v, 2, 32); if (o > v) v = o;
    o = __shfl_xor(v, 1, 32); if (o > v) v = o;
    return v;
}

__device__ __forceinline__ float dsa_wave_sum(float v) {
    return wg_wave_reduce_sum_xor(v);
}

__device__ __forceinline__ float dsa_wave_max(float v) {
    for (int offset = warpSize >> 1; offset > 0; offset >>= 1) {
        float o = __shfl_xor(v, offset);
        if (o > v) v = o;
    }
    return v;
}

__device__ __forceinline__ float dsa_block_sum(float v, float* smem) {
    return wg_block_reduce_sum_xor(v, smem);
}

__device__ __forceinline__ float dsa_ue8m0_scale(float amax, float amax_floor) {
    float a = amax > amax_floor ? amax : amax_floor;
    float s = a / 448.0f;
    uint32_t u = (__float_as_uint(s) + 0x007FFFFFu) & 0x7F800000u;
    return __uint_as_float(u);
}

__device__ __forceinline__ uint8_t dsa_f32_to_fp8_e4m3(float v) {
    float c = fminf(fmaxf(v, -448.0f), 448.0f);
    uint32_t bits = __float_as_uint(c);
    uint8_t sign = (uint8_t)((bits >> 24) & 0x80u);
    uint32_t abs_bits = bits & 0x7FFFFFFFu;
    if (abs_bits == 0u) return sign;
    int exp = (int)((abs_bits >> 23) & 0xFFu) - 127;
    uint32_t mant = abs_bits & 0x7FFFFFu;
    int e_fp8 = exp + 7;
    if (e_fp8 <= 0) {
        int shift = 1 - e_fp8;
        if (shift > 4) return sign;
        uint32_t full = 0x800000u | mant;
        uint32_t shifted = full >> (shift + 20);
        uint32_t rem_mask = (1u << (shift + 20)) - 1u;
        uint32_t rem = full & rem_mask;
        uint32_t half = 1u << (shift + 19);
        if (rem > half || (rem == half && (shifted & 1u))) ++shifted;
        if (shifted >= 8u) return (uint8_t)(sign | 0x08u);
        return (uint8_t)(sign | (shifted & 7u));
    }
    uint32_t m3 = mant >> 20;
    uint32_t rem = mant & 0xFFFFFu;
    if (rem > 0x80000u || (rem == 0x80000u && (m3 & 1u))) {
        ++m3;
        if (m3 == 8u) {
            m3 = 0u;
            ++e_fp8;
        }
    }
    if (e_fp8 > 15 || (e_fp8 == 15 && m3 >= 7u)) {
        return (uint8_t)(sign | 0x7Eu);
    }
    return (uint8_t)(sign | ((uint32_t)e_fp8 << 3) | (m3 & 7u));
}

__device__ __forceinline__ float dsa_fp8_e4m3_to_f32(uint8_t b) {
    return wg_fp8_e4m3_to_f32(b);
}

__global__ void nemochonk_layernorm_bf16_kernel(
    const __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ w,
    const __hip_bfloat16* __restrict__ b,
    __hip_bfloat16* __restrict__ y,
    int dim,
    float eps) {
    __shared__ float smem[32];
    int t = blockIdx.x;
    const __hip_bfloat16* src = x + (int64_t)t * dim;
    __hip_bfloat16* dst = y + (int64_t)t * dim;

    float sum = 0.0f;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        sum += __bfloat162float(src[d]);
    }
    float mean = dsa_block_sum(sum, smem) / (float)dim;

    float var_sum = 0.0f;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        float diff = __bfloat162float(src[d]) - mean;
        var_sum += diff * diff;
    }
    float inv_std = rsqrtf(dsa_block_sum(var_sum, smem) / (float)dim + eps);

    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        float norm = (__bfloat162float(src[d]) - mean) * inv_std;
        float val = norm * __bfloat162float(w[d]) + __bfloat162float(b[d]);
        dst[d] = __float2bfloat16(val);
    }
}

__global__ void nemochonk_indexer_q_quant_scale_kernel(
    const __hip_bfloat16* __restrict__ q,
    const __hip_bfloat16* __restrict__ weights,
    uint8_t* __restrict__ q_fp8,
    float* __restrict__ w_scaled,
    int n_heads,
    int head_dim,
    float weights_scale,
    float amax_floor) {
    int t = blockIdx.x;
    int h = blockIdx.y;
    int lane = threadIdx.x;
    if (lane >= 32) return;

    const __hip_bfloat16* q_row = q + ((int64_t)t * n_heads + h) * head_dim;
    uint8_t* out_row = q_fp8 + ((int64_t)t * n_heads + h) * head_dim;

    float vals[4];
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int c = lane + i * 32;
        float v = (c < head_dim) ? __bfloat162float(q_row[c]) : 0.0f;
        vals[i] = v;
        float av = fabsf(v);
        if (av > amax) amax = av;
    }
    amax = dsa_wave32_max(amax);
    float q_scale = dsa_ue8m0_scale(amax, amax_floor);
    float inv_scale = (q_scale == 0.0f) ? 0.0f : (1.0f / q_scale);

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int c = lane + i * 32;
        if (c < head_dim) {
            out_row[c] = dsa_f32_to_fp8_e4m3(vals[i] * inv_scale);
        }
    }
    if (lane == 0) {
        float w = __bfloat162float(weights[(int64_t)t * n_heads + h]);
        w_scaled[(int64_t)t * n_heads + h] = w * q_scale * weights_scale;
    }
}

__global__ void nemochonk_indexer_k_norm_cache_write_kernel(
    const __hip_bfloat16* __restrict__ k,
    const __hip_bfloat16* __restrict__ k_norm_w,
    const __hip_bfloat16* __restrict__ k_norm_b,
    uint8_t* __restrict__ k_cache,
    int start_pos,
    const int32_t* __restrict__ d_pos,
    int head_dim,
    float eps,
    float amax_floor,
    uint8_t* const* __restrict__ k_cache_ptrs,
    const int32_t* __restrict__ d_slots) {
    int t = blockIdx.x;
    int lane = threadIdx.x;
    if (lane >= 32) return;
    int pos = d_slots ? d_pos[t] : ((d_pos ? d_pos[0] : start_pos) + t);
    uint8_t* base_cache = d_slots ? k_cache_ptrs[d_slots[t]] : k_cache;

    const __hip_bfloat16* src = k + (int64_t)t * head_dim;
    float vals[4];
    float sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int c = lane + i * 32;
        float v = (c < head_dim) ? __bfloat162float(src[c]) : 0.0f;
        vals[i] = v;
        sum += v;
    }
    float mean = dsa_wave32_sum(sum) / (float)head_dim;

    float var_sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float diff = vals[i] - mean;
        vals[i] = diff;
        var_sum += diff * diff;
    }
    float inv_std = rsqrtf(dsa_wave32_sum(var_sum) / (float)head_dim + eps);

    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int c = lane + i * 32;
        if (c < head_dim) {
            float v = vals[i] * inv_std * __bfloat162float(k_norm_w[c]) + __bfloat162float(k_norm_b[c]);
            vals[i] = v;
            float av = fabsf(v);
            if (av > amax) amax = av;
        }
    }
    amax = dsa_wave32_max(amax);
    float k_scale = dsa_ue8m0_scale(amax, amax_floor);
    float inv_scale = (k_scale == 0.0f) ? 0.0f : (1.0f / k_scale);

    uint8_t* dst = base_cache + (int64_t)pos * kNemoChonkIndexerRowBytes;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int c = lane + i * 32;
        if (c < head_dim) {
            dst[c] = dsa_f32_to_fp8_e4m3(vals[i] * inv_scale);
        }
    }
    if (lane == 0) {
        *reinterpret_cast<float*>(dst + head_dim) = k_scale;
    }
}

__device__ __forceinline__ uint32_t dsa_f32_to_ordered_u32(float v) {
    uint32_t u = __float_as_uint(v);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

template <int kHeads, int kQ>
__global__ void nemochonk_indexer_score_grouped_prefix_kernel(
    const uint8_t* __restrict__ q_fp8,
    const float* __restrict__ w_scaled,
    const uint8_t* __restrict__ k_cache,
    float* __restrict__ score_scratch,
    int t_offset,
    int start_pos,
    const int32_t* __restrict__ d_pos,
    int topk,
    int max_seq_len,
    uint8_t* const* __restrict__ k_cache_ptrs,
    const int32_t* __restrict__ d_slots,
    int shared_prefix_len) {
    const int t_base = t_offset + blockIdx.y * kQ;
    const int base_pos = d_pos ? d_pos[0] : start_pos;
    int scan_len[kQ];
    bool active[kQ];
    bool any_active = false;
    #pragma unroll
    for (int qi = 0; qi < kQ; ++qi) {
        int t = t_base + qi;
        int pos = d_slots ? d_pos[t] : (base_pos + t);
        scan_len[qi] = pos + 1;
        active[qi] = (scan_len[qi] > topk);
        if (active[qi]) any_active = true;
    }
    if (!any_active) return;

    __shared__ float s_lut[256];
    __shared__ float s_q[kQ][kHeads][128];
    __shared__ float s_w[kQ][kHeads];

    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        s_lut[i] = dsa_fp8_e4m3_to_f32((uint8_t)i);
    }
    __syncthreads();

    const int q_elems = kQ * kHeads * 128;
    const uint8_t* q_base = q_fp8 + (int64_t)t_base * kHeads * 128;
    for (int idx = threadIdx.x; idx < q_elems; idx += blockDim.x) {
        int qi = idx / (kHeads * 128);
        int rem = idx - qi * (kHeads * 128);
        s_q[qi][rem >> 7][rem & 127] = s_lut[q_base[idx]];
    }
    if (threadIdx.x < kQ * kHeads) {
        int qi = threadIdx.x / kHeads;
        int h = threadIdx.x - qi * kHeads;
        s_w[qi][h] = w_scaled[(int64_t)(t_base + qi) * kHeads + h];
    }
    __syncthreads();

    const uint8_t* base_cache = d_slots ? k_cache_ptrs[d_slots[t_base]] : k_cache;
    const int j_start = blockIdx.x * blockDim.x + threadIdx.x;
    const int j_stride = gridDim.x * blockDim.x;

    for (int j = j_start; j < shared_prefix_len; j += j_stride) {
        const uint8_t* k_row = base_cache + (int64_t)j * kNemoChonkIndexerRowBytes;
        const float s_k = *reinterpret_cast<const float*>(k_row + 128);
        const uint32_t* k32 = reinterpret_cast<const uint32_t*>(k_row);

        float acc[kQ][kHeads];
        #pragma unroll
        for (int qi = 0; qi < kQ; ++qi) {
            #pragma unroll
            for (int h = 0; h < kHeads; ++h) {
                acc[qi][h] = 0.0f;
            }
        }
        #pragma unroll 4
        for (int g = 0; g < 32; ++g) {
            uint32_t kv = k32[g];
            int c0 = g * 4;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float kf = s_lut[(kv >> (i * 8)) & 0xFFu];
                int c = c0 + i;
                #pragma unroll
                for (int qi = 0; qi < kQ; ++qi) {
                    #pragma unroll
                    for (int h = 0; h < kHeads; ++h) {
                        acc[qi][h] = fmaf(s_q[qi][h][c], kf, acc[qi][h]);
                    }
                }
            }
        }

        #pragma unroll
        for (int qi = 0; qi < kQ; ++qi) {
            if (active[qi] && j < scan_len[qi]) {
                float total = 0.0f;
                #pragma unroll
                for (int h = 0; h < kHeads; ++h) {
                    float v = acc[qi][h] * s_k;
                    if (v > 0.0f) total = fmaf(s_w[qi][h], v, total);
                }
                score_scratch[(int64_t)(t_base + qi) * max_seq_len + j] = total;
            }
        }
    }
}

__global__ void nemochonk_indexer_score_kernel(
    const uint8_t* __restrict__ q_fp8,
    const float* __restrict__ w_scaled,
    const uint8_t* __restrict__ k_cache,
    float* __restrict__ score_scratch,
    int start_pos,
    const int32_t* __restrict__ d_pos,
    int n_heads,
    int head_dim,
    int topk,
    int max_seq_len,
    uint8_t* const* __restrict__ k_cache_ptrs,
    const int32_t* __restrict__ d_slots,
    const uint32_t* __restrict__ d_tree_ancestor_mask,
    int j_begin) {
    int t = blockIdx.y;
    int base_pos = d_pos ? d_pos[0] : start_pos;
    int pos = d_slots ? d_pos[t] : (base_pos + t);
    int scan_len = pos + 1;
    uint32_t amask = 0u;
    int vis_len = scan_len;
    if (d_tree_ancestor_mask) {
        amask = d_tree_ancestor_mask[t];
        vis_len = base_pos + __popc(amask);
    }
    if (vis_len <= topk) return;

    int j_start = j_begin + blockIdx.x * blockDim.x + threadIdx.x;
    int j_stride = gridDim.x * blockDim.x;
    const uint8_t* base_cache = d_slots ? k_cache_ptrs[d_slots[t]] : k_cache;

    if (head_dim == 128 && (n_heads == 4 || n_heads == 8)) {
        __shared__ float s_lut[256];
        __shared__ float s_q[8][128];
        __shared__ float s_w[8];
        for (int i = threadIdx.x; i < 256; i += blockDim.x) {
            s_lut[i] = dsa_fp8_e4m3_to_f32((uint8_t)i);
        }
        __syncthreads();
        const uint8_t* q_base = q_fp8 + (int64_t)t * n_heads * 128;
        const int q_elems = n_heads * 128;
        for (int idx = threadIdx.x; idx < q_elems; idx += blockDim.x) {
            s_q[idx >> 7][idx & 127] = s_lut[q_base[idx]];
        }
        if (threadIdx.x < n_heads) {
            s_w[threadIdx.x] = w_scaled[(int64_t)t * n_heads + threadIdx.x];
        }
        __syncthreads();

        if (n_heads == 4) {
            const float w0 = s_w[0], w1 = s_w[1], w2 = s_w[2], w3 = s_w[3];
            for (int j = j_start; j < scan_len; j += j_stride) {
                if (d_tree_ancestor_mask && j >= base_pos && (((amask >> (j - base_pos)) & 1u) == 0u)) {
                    score_scratch[(int64_t)t * max_seq_len + j] = -1e30f;
                    continue;
                }
                const uint8_t* k_row = base_cache + (int64_t)j * kNemoChonkIndexerRowBytes;
                float s_k = *reinterpret_cast<const float*>(k_row + 128);
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                const uint32_t* k32 = reinterpret_cast<const uint32_t*>(k_row);
                #pragma unroll
                for (int g = 0; g < 32; ++g) {
                    uint32_t kv = k32[g];
                    int c0 = g * 4;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        float kf = s_lut[(kv >> (i * 8)) & 0xFFu];
                        int c = c0 + i;
                        d0 = fmaf(s_q[0][c], kf, d0);
                        d1 = fmaf(s_q[1][c], kf, d1);
                        d2 = fmaf(s_q[2][c], kf, d2);
                        d3 = fmaf(s_q[3][c], kf, d3);
                    }
                }
                float total = 0.0f;
                float v0 = d0 * s_k; if (v0 > 0.0f) total = fmaf(w0, v0, total);
                float v1 = d1 * s_k; if (v1 > 0.0f) total = fmaf(w1, v1, total);
                float v2 = d2 * s_k; if (v2 > 0.0f) total = fmaf(w2, v2, total);
                float v3 = d3 * s_k; if (v3 > 0.0f) total = fmaf(w3, v3, total);
                score_scratch[(int64_t)t * max_seq_len + j] = total;
            }
            return;
        }

        const float w0 = s_w[0], w1 = s_w[1], w2 = s_w[2], w3 = s_w[3];
        const float w4 = s_w[4], w5 = s_w[5], w6 = s_w[6], w7 = s_w[7];
        for (int j = j_start; j < scan_len; j += j_stride) {
            if (d_tree_ancestor_mask && j >= base_pos && (((amask >> (j - base_pos)) & 1u) == 0u)) {
                score_scratch[(int64_t)t * max_seq_len + j] = -1e30f;
                continue;
            }
            const uint8_t* k_row = base_cache + (int64_t)j * kNemoChonkIndexerRowBytes;
            float s_k = *reinterpret_cast<const float*>(k_row + 128);
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            float d4 = 0.0f, d5 = 0.0f, d6 = 0.0f, d7 = 0.0f;
            const uint32_t* k32 = reinterpret_cast<const uint32_t*>(k_row);
            #pragma unroll
            for (int g = 0; g < 32; ++g) {
                uint32_t kv = k32[g];
                int c0 = g * 4;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float kf = s_lut[(kv >> (i * 8)) & 0xFFu];
                    int c = c0 + i;
                    d0 = fmaf(s_q[0][c], kf, d0);
                    d1 = fmaf(s_q[1][c], kf, d1);
                    d2 = fmaf(s_q[2][c], kf, d2);
                    d3 = fmaf(s_q[3][c], kf, d3);
                    d4 = fmaf(s_q[4][c], kf, d4);
                    d5 = fmaf(s_q[5][c], kf, d5);
                    d6 = fmaf(s_q[6][c], kf, d6);
                    d7 = fmaf(s_q[7][c], kf, d7);
                }
            }
            float total = 0.0f;
            float v0 = d0 * s_k; if (v0 > 0.0f) total = fmaf(w0, v0, total);
            float v1 = d1 * s_k; if (v1 > 0.0f) total = fmaf(w1, v1, total);
            float v2 = d2 * s_k; if (v2 > 0.0f) total = fmaf(w2, v2, total);
            float v3 = d3 * s_k; if (v3 > 0.0f) total = fmaf(w3, v3, total);
            float v4 = d4 * s_k; if (v4 > 0.0f) total = fmaf(w4, v4, total);
            float v5 = d5 * s_k; if (v5 > 0.0f) total = fmaf(w5, v5, total);
            float v6 = d6 * s_k; if (v6 > 0.0f) total = fmaf(w6, v6, total);
            float v7 = d7 * s_k; if (v7 > 0.0f) total = fmaf(w7, v7, total);
            score_scratch[(int64_t)t * max_seq_len + j] = total;
        }
        return;
    }

    for (int j = j_start; j < scan_len; j += j_stride) {
        if (d_tree_ancestor_mask && j >= base_pos && (((amask >> (j - base_pos)) & 1u) == 0u)) {
            score_scratch[(int64_t)t * max_seq_len + j] = -1e30f;
            continue;
        }
        const uint8_t* k_row = base_cache + (int64_t)j * kNemoChonkIndexerRowBytes;
        float s_k = *reinterpret_cast<const float*>(k_row + head_dim);
        float total = 0.0f;

        for (int h = 0; h < n_heads; ++h) {
            const uint8_t* q_row = q_fp8 + ((int64_t)t * n_heads + h) * head_dim;
            float dot = 0.0f;
            for (int c = 0; c < head_dim; ++c) {
                dot = fmaf(dsa_fp8_e4m3_to_f32(q_row[c]), dsa_fp8_e4m3_to_f32(k_row[c]), dot);
            }
            float val = dot * s_k;
            if (val > 0.0f) {
                total = fmaf(w_scaled[(int64_t)t * n_heads + h], val, total);
            }
        }
        score_scratch[(int64_t)t * max_seq_len + j] = total;
    }
}

__global__ void nemochonk_indexer_select_topk_kernel(
    const float* __restrict__ score_scratch,
    int32_t* __restrict__ topk_indices,
    int start_pos,
    const int32_t* __restrict__ d_pos,
    int topk,
    int max_seq_len,
    const int32_t* __restrict__ d_slots,
    const uint32_t* __restrict__ d_tree_ancestor_mask) {
    int t = blockIdx.x;
    int base_pos = d_pos ? d_pos[0] : start_pos;
    int pos = d_slots ? d_pos[t] : (base_pos + t);
    int scan_len = pos + 1;
    int32_t* out = topk_indices + (int64_t)t * topk;

    uint32_t amask = 0u;
    int vis_len = scan_len;
    if (d_tree_ancestor_mask) {
        amask = d_tree_ancestor_mask[t];
        vis_len = base_pos + __popc(amask);
    }

    if (vis_len <= topk) {
        if (d_tree_ancestor_mask) {
            __shared__ int32_t s_anc[32];
            __shared__ int s_anc_cnt;
            if (threadIdx.x == 0) {
                int cnt = 0;
                for (int s = 0; s <= t && cnt < 32; ++s) {
                    if ((amask >> s) & 1u) {
                        s_anc[cnt++] = base_pos + s;
                    }
                }
                s_anc_cnt = cnt;
            }
            __syncthreads();
            int total_vis = base_pos + s_anc_cnt;
            for (int i = threadIdx.x; i < topk; i += blockDim.x) {
                if (i < base_pos) out[i] = i;
                else if (i < total_vis) out[i] = s_anc[i - base_pos];
                else out[i] = -1;
            }
            return;
        }
        for (int i = threadIdx.x; i < topk; i += blockDim.x) {
            out[i] = (i < scan_len) ? i : -1;
        }
        return;
    }

    auto is_vis = [&](int j) -> bool {
        if (!d_tree_ancestor_mask || j < base_pos) return true;
        return ((amask >> (j - base_pos)) & 1u) != 0u;
    };

    const float* scores = score_scratch + (int64_t)t * max_seq_len;
    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_prefix;
    __shared__ int s_rem;
    __shared__ int s_write_idx;

    for (int b = threadIdx.x; b < 2048; b += blockDim.x) s_hist[b] = 0u;
    __syncthreads();
    for (int j = threadIdx.x; j < scan_len; j += blockDim.x) {
        if (!is_vis(j)) continue;
        uint32_t ord = dsa_f32_to_ordered_u32(scores[j]);
        atomicAdd(&s_hist[ord >> 21], 1u);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int acc = 0;
        uint32_t chosen = 0u;
        for (int b = 2047; b >= 0; --b) {
            int c = (int)s_hist[b];
            if (acc + c >= topk) {
                chosen = (uint32_t)b;
                break;
            }
            acc += c;
        }
        s_prefix = chosen << 21;
        s_rem = topk - acc;
    }
    __syncthreads();

    uint32_t prefix0 = s_prefix;
    int rem0 = s_rem;
    for (int b = threadIdx.x; b < 2048; b += blockDim.x) s_hist[b] = 0u;
    __syncthreads();
    for (int j = threadIdx.x; j < scan_len; j += blockDim.x) {
        if (!is_vis(j)) continue;
        uint32_t ord = dsa_f32_to_ordered_u32(scores[j]);
        if ((ord & 0xFFE00000u) == prefix0) {
            atomicAdd(&s_hist[(ord >> 10) & 0x7FFu], 1u);
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int acc = 0;
        uint32_t chosen = 0u;
        for (int b = 2047; b >= 0; --b) {
            int c = (int)s_hist[b];
            if (acc + c >= rem0) {
                chosen = (uint32_t)b;
                break;
            }
            acc += c;
        }
        s_prefix = prefix0 | (chosen << 10);
        s_rem = rem0 - acc;
    }
    __syncthreads();

    uint32_t prefix1 = s_prefix;
    int rem1 = s_rem;
    for (int b = threadIdx.x; b < 1024; b += blockDim.x) s_hist[b] = 0u;
    __syncthreads();
    for (int j = threadIdx.x; j < scan_len; j += blockDim.x) {
        if (!is_vis(j)) continue;
        uint32_t ord = dsa_f32_to_ordered_u32(scores[j]);
        if ((ord & 0xFFFFFC00u) == prefix1) {
            atomicAdd(&s_hist[ord & 0x3FFu], 1u);
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int acc = 0;
        uint32_t chosen = 0u;
        for (int b = 1023; b >= 0; --b) {
            int c = (int)s_hist[b];
            if (acc + c >= rem1) {
                chosen = (uint32_t)b;
                break;
            }
            acc += c;
        }
        s_prefix = prefix1 | chosen;
        s_write_idx = 0;
    }
    __syncthreads();

    uint32_t k_ord = s_prefix;
    for (int j = threadIdx.x; j < scan_len; j += blockDim.x) {
        if (!is_vis(j)) continue;
        if (dsa_f32_to_ordered_u32(scores[j]) > k_ord) {
            int slot = atomicAdd(&s_write_idx, 1);
            if (slot < topk) out[slot] = j;
        }
    }
    __syncthreads();

    bool need_tie = (s_write_idx < topk);
    __syncthreads();
    if (need_tie) {
        for (int j = threadIdx.x; j < scan_len; j += blockDim.x) {
            if (!is_vis(j)) continue;
            if (dsa_f32_to_ordered_u32(scores[j]) == k_ord) {
                int slot = atomicAdd(&s_write_idx, 1);
                if (slot < topk) out[slot] = j;
            }
        }
    }
}

__global__ void nemochonk_kv_fp8_cache_write_kernel(
    const __hip_bfloat16* __restrict__ k,
    const __hip_bfloat16* __restrict__ v,
    uint8_t* __restrict__ kv_cache,
    int start_pos,
    const int32_t* __restrict__ d_pos,
    int head_dim,
    float amax_floor,
    uint8_t* const* __restrict__ kv_cache_ptrs,
    const int32_t* __restrict__ d_slots) {
    int t = blockIdx.x;
    int lane = threadIdx.x;
    if (lane >= 32) return;
    int pos = d_slots ? d_pos[t] : ((d_pos ? d_pos[0] : start_pos) + t);
    uint8_t* base_cache = d_slots ? kv_cache_ptrs[d_slots[t]] : kv_cache;

    uint8_t* row = base_cache + (int64_t)pos * kNemoChonkKvRowBytes;
    float* scales = reinterpret_cast<float*>(row + 2 * head_dim);
    constexpr int kGroup = 128;

    for (int part = 0; part < 2; ++part) {
        const __hip_bfloat16* src = (part == 0) ? (k + (int64_t)t * head_dim) : (v + (int64_t)t * head_dim);
        for (int g = 0; g < head_dim / kGroup; ++g) {
            float vals[4];
            float amax = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int c = g * kGroup + lane + i * 32;
                float x = __bfloat162float(src[c]);
                vals[i] = x;
                float ax = fabsf(x);
                if (ax > amax) amax = ax;
            }
            amax = dsa_wave32_max(amax);
            float sc = dsa_ue8m0_scale(amax, amax_floor);
            float inv_sc = (sc == 0.0f) ? 0.0f : (1.0f / sc);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int c = g * kGroup + lane + i * 32;
                row[part * head_dim + c] = dsa_f32_to_fp8_e4m3(vals[i] * inv_sc);
            }
            if (lane == 0) {
                scales[part * (head_dim / kGroup) + g] = sc;
            }
        }
    }
}

__global__ void nemochonk_sparse_mqa_attn_kernel(
    const __hip_bfloat16* __restrict__ q,
    const uint8_t* __restrict__ kv_cache,
    const int32_t* __restrict__ topk_indices,
    __hip_bfloat16* __restrict__ out,
    int n_heads,
    int head_dim,
    int topk,
    float scale,
    uint8_t* const* __restrict__ kv_cache_ptrs,
    const int32_t* __restrict__ d_slots) {
    int h = blockIdx.x;
    int t = blockIdx.y;
    int lane = threadIdx.x;
    if (lane >= 32) return;

    const uint8_t* base_cache = d_slots ? kv_cache_ptrs[d_slots[t]] : kv_cache;
    const __hip_bfloat16* q_row = q + ((int64_t)t * n_heads + h) * head_dim;
    const int32_t* idx_row = topk_indices + (int64_t)t * topk;

    float q_reg[8];
    float acc[8];
    const uint4* q4 = reinterpret_cast<const uint4*>(q_row);
    {
        uint4 qv0 = q4[lane];
        const uint32_t* q2 = reinterpret_cast<const uint32_t*>(&qv0);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            q_reg[j * 2 + 0] = __uint_as_float((q2[j] & 0xFFFFu) << 16);
            q_reg[j * 2 + 1] = __uint_as_float(q2[j] & 0xFFFF0000u);
            acc[j * 2 + 0] = 0.0f;
            acc[j * 2 + 1] = 0.0f;
        }
    }

    float m_i = -1e30f;
    float l_i = 0.0f;

    int c_base = lane * 8;
    for (int step = 0; step < topk; ++step) {
        int32_t j = idx_row[step];
        if (j < 0) break;
        const uint8_t* row = base_cache + (int64_t)j * kNemoChonkKvRowBytes;
        const float* scales = reinterpret_cast<const float*>(row + 2 * head_dim);
        float sk = (c_base < 128) ? scales[0] : scales[1];
        float sv = (c_base < 128) ? scales[2] : scales[3];

        uint2 kv = *reinterpret_cast<const uint2*>(row + c_base);
        const uint8_t* kb = reinterpret_cast<const uint8_t*>(&kv);
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            dot = fmaf(q_reg[i], dsa_fp8_e4m3_to_f32(kb[i]), dot);
        }
        float qk = dsa_wave32_sum(dot * sk) * scale;

        float m_new = fmaxf(m_i, qk);
        float alpha = expf(m_i - m_new);
        float p = expf(qk - m_new);
        l_i = l_i * alpha + p;
        m_i = m_new;

        float p_sv = p * sv;
        uint2 vv = *reinterpret_cast<const uint2*>(row + 256 + c_base);
        const uint8_t* vb = reinterpret_cast<const uint8_t*>(&vv);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[i] = fmaf(p_sv, dsa_fp8_e4m3_to_f32(vb[i]), acc[i] * alpha);
        }
    }

    float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    __hip_bfloat16* dst = out + ((int64_t)t * n_heads + h) * head_dim;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        dst[c_base + i] = __float2bfloat16(acc[i] * inv_l);
    }
}

__global__ void nemochonk_sparse_mqa_attn_prefill_8h_kernel(
    const __hip_bfloat16* __restrict__ q,
    const uint8_t* __restrict__ kv_cache,
    const int32_t* __restrict__ topk_indices,
    __hip_bfloat16* __restrict__ out,
    int n_heads,
    int topk,
    float scale,
    uint8_t* const* __restrict__ kv_cache_ptrs,
    const int32_t* __restrict__ d_slots) {
    constexpr int kTileK = 16;
    constexpr int kRowU4 = kNemoChonkKvRowBytes / 16;
    __shared__ alignas(16) uint8_t s_kv[kTileK][kNemoChonkKvRowBytes];
    __shared__ int32_t s_idx[kTileK];

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int h = blockIdx.x * 8 + warp;
    int t = blockIdx.y;

    const uint8_t* base_cache = d_slots ? kv_cache_ptrs[d_slots[t]] : kv_cache;
    const __hip_bfloat16* q_row = q + ((int64_t)t * n_heads + h) * 256;
    const int32_t* idx_row = topk_indices + (int64_t)t * topk;

    float q_reg[8];
    float acc[8];
    {
        uint2 ql0 = *reinterpret_cast<const uint2*>(q_row + lane * 4);
        uint2 qh0 = *reinterpret_cast<const uint2*>(q_row + 128 + lane * 4);
        q_reg[0] = __uint_as_float((ql0.x & 0xFFFFu) << 16);
        q_reg[1] = __uint_as_float(ql0.x & 0xFFFF0000u);
        q_reg[2] = __uint_as_float((ql0.y & 0xFFFFu) << 16);
        q_reg[3] = __uint_as_float(ql0.y & 0xFFFF0000u);
        q_reg[4] = __uint_as_float((qh0.x & 0xFFFFu) << 16);
        q_reg[5] = __uint_as_float(qh0.x & 0xFFFF0000u);
        q_reg[6] = __uint_as_float((qh0.y & 0xFFFFu) << 16);
        q_reg[7] = __uint_as_float(qh0.y & 0xFFFF0000u);
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] = 0.0f;
    }

    float m_i = -1e30f;
    float l_i = 0.0f;

    for (int base = 0; base < topk; base += kTileK) {
        int tile_n = topk - base;
        if (tile_n > kTileK) tile_n = kTileK;

        if (tid < kTileK) {
            s_idx[tid] = (tid < tile_n) ? idx_row[base + tid] : -1;
        }
        __syncthreads();

        int valid_n = 0;
        while (valid_n < tile_n && s_idx[valid_n] >= 0) ++valid_n;
        if (valid_n == 0) break;

        int total_u4 = valid_n * kRowU4;
        for (int i = tid; i < total_u4; i += 256) {
            int s = i / kRowU4;
            int u = i - s * kRowU4;
            const uint4* src = reinterpret_cast<const uint4*>(base_cache + (int64_t)s_idx[s] * kNemoChonkKvRowBytes);
            reinterpret_cast<uint4*>(s_kv[s])[u] = src[u];
        }
        __syncthreads();

        for (int s = 0; s < valid_n; ++s) {
            const uint8_t* row = s_kv[s];
            const float* scales = reinterpret_cast<const float*>(row + 512);
            float sk0 = scales[0];
            float sk1 = scales[1];
            float sv0 = scales[2];
            float sv1 = scales[3];

            uint32_t k0_pack = *reinterpret_cast<const uint32_t*>(row + lane * 4);
            uint32_t k1_pack = *reinterpret_cast<const uint32_t*>(row + 128 + lane * 4);
            float dot0 = q_reg[0] * dsa_fp8_e4m3_to_f32((uint8_t)(k0_pack & 0xFFu))
                       + q_reg[1] * dsa_fp8_e4m3_to_f32((uint8_t)((k0_pack >> 8) & 0xFFu))
                       + q_reg[2] * dsa_fp8_e4m3_to_f32((uint8_t)((k0_pack >> 16) & 0xFFu))
                       + q_reg[3] * dsa_fp8_e4m3_to_f32((uint8_t)((k0_pack >> 24) & 0xFFu));
            float dot1 = q_reg[4] * dsa_fp8_e4m3_to_f32((uint8_t)(k1_pack & 0xFFu))
                       + q_reg[5] * dsa_fp8_e4m3_to_f32((uint8_t)((k1_pack >> 8) & 0xFFu))
                       + q_reg[6] * dsa_fp8_e4m3_to_f32((uint8_t)((k1_pack >> 16) & 0xFFu))
                       + q_reg[7] * dsa_fp8_e4m3_to_f32((uint8_t)((k1_pack >> 24) & 0xFFu));
            float qk = (dsa_wave32_sum(dot0) * sk0 + dsa_wave32_sum(dot1) * sk1) * scale;

            float m_new = fmaxf(m_i, qk);
            float alpha = expf(m_i - m_new);
            float p = expf(qk - m_new);
            l_i = l_i * alpha + p;
            m_i = m_new;

            float p_sv0 = p * sv0;
            float p_sv1 = p * sv1;
            uint32_t v0_pack = *reinterpret_cast<const uint32_t*>(row + 256 + lane * 4);
            uint32_t v1_pack = *reinterpret_cast<const uint32_t*>(row + 384 + lane * 4);
            acc[0] = fmaf(p_sv0, dsa_fp8_e4m3_to_f32((uint8_t)(v0_pack & 0xFFu)), acc[0] * alpha);
            acc[1] = fmaf(p_sv0, dsa_fp8_e4m3_to_f32((uint8_t)((v0_pack >> 8) & 0xFFu)), acc[1] * alpha);
            acc[2] = fmaf(p_sv0, dsa_fp8_e4m3_to_f32((uint8_t)((v0_pack >> 16) & 0xFFu)), acc[2] * alpha);
            acc[3] = fmaf(p_sv0, dsa_fp8_e4m3_to_f32((uint8_t)((v0_pack >> 24) & 0xFFu)), acc[3] * alpha);
            acc[4] = fmaf(p_sv1, dsa_fp8_e4m3_to_f32((uint8_t)(v1_pack & 0xFFu)), acc[4] * alpha);
            acc[5] = fmaf(p_sv1, dsa_fp8_e4m3_to_f32((uint8_t)((v1_pack >> 8) & 0xFFu)), acc[5] * alpha);
            acc[6] = fmaf(p_sv1, dsa_fp8_e4m3_to_f32((uint8_t)((v1_pack >> 16) & 0xFFu)), acc[6] * alpha);
            acc[7] = fmaf(p_sv1, dsa_fp8_e4m3_to_f32((uint8_t)((v1_pack >> 24) & 0xFFu)), acc[7] * alpha);
        }
        __syncthreads();
        if (valid_n < tile_n) break;
    }

    float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    __hip_bfloat16* dst = out + ((int64_t)t * n_heads + h) * 256;
    dst[lane * 4 + 0] = __float2bfloat16(acc[0] * inv_l);
    dst[lane * 4 + 1] = __float2bfloat16(acc[1] * inv_l);
    dst[lane * 4 + 2] = __float2bfloat16(acc[2] * inv_l);
    dst[lane * 4 + 3] = __float2bfloat16(acc[3] * inv_l);
    dst[128 + lane * 4 + 0] = __float2bfloat16(acc[4] * inv_l);
    dst[128 + lane * 4 + 1] = __float2bfloat16(acc[5] * inv_l);
    dst[128 + lane * 4 + 2] = __float2bfloat16(acc[6] * inv_l);
    dst[128 + lane * 4 + 3] = __float2bfloat16(acc[7] * inv_l);
}

__global__ void nemochonk_sparse_mqa_attn_8h_splitk_kernel(
    const __hip_bfloat16* __restrict__ q,
    const uint8_t* __restrict__ kv_cache,
    const int32_t* __restrict__ topk_indices,
    float* __restrict__ part_out,
    float* __restrict__ part_ml,
    int n_heads,
    int topk,
    int n_splits,
    float scale,
    uint8_t* const* __restrict__ kv_cache_ptrs,
    const int32_t* __restrict__ d_slots) {
    constexpr int kTileK = 16;
    constexpr int kRowU4 = kNemoChonkKvRowBytes / 16;
    __shared__ alignas(16) uint8_t s_kv[kTileK][kNemoChonkKvRowBytes];
    __shared__ int32_t s_idx[kTileK];

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int h = blockIdx.x * 8 + warp;
    int t = blockIdx.y;
    int sp = blockIdx.z;

    int chunk = (topk + n_splits - 1) / n_splits;
    int k_start = sp * chunk;
    int k_end = k_start + chunk;
    if (k_end > topk) k_end = topk;

    const uint8_t* base_cache = d_slots ? kv_cache_ptrs[d_slots[t]] : kv_cache;
    const __hip_bfloat16* q_row = q + ((int64_t)t * n_heads + h) * 256;
    const int32_t* idx_row = topk_indices + (int64_t)t * topk;

    float q_reg[8];
    float acc[8];
    {
        uint2 ql0 = *reinterpret_cast<const uint2*>(q_row + lane * 4);
        uint2 qh0 = *reinterpret_cast<const uint2*>(q_row + 128 + lane * 4);
        q_reg[0] = __uint_as_float((ql0.x & 0xFFFFu) << 16);
        q_reg[1] = __uint_as_float(ql0.x & 0xFFFF0000u);
        q_reg[2] = __uint_as_float((ql0.y & 0xFFFFu) << 16);
        q_reg[3] = __uint_as_float(ql0.y & 0xFFFF0000u);
        q_reg[4] = __uint_as_float((qh0.x & 0xFFFFu) << 16);
        q_reg[5] = __uint_as_float(qh0.x & 0xFFFF0000u);
        q_reg[6] = __uint_as_float((qh0.y & 0xFFFFu) << 16);
        q_reg[7] = __uint_as_float(qh0.y & 0xFFFF0000u);
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] = 0.0f;
    }

    float m_i = -1e30f;
    float l_i = 0.0f;

    for (int base = k_start; base < k_end; base += kTileK) {
        int tile_n = k_end - base;
        if (tile_n > kTileK) tile_n = kTileK;

        if (tid < kTileK) {
            s_idx[tid] = (tid < tile_n) ? idx_row[base + tid] : -1;
        }
        __syncthreads();

        int valid_n = 0;
        while (valid_n < tile_n && s_idx[valid_n] >= 0) ++valid_n;
        if (valid_n == 0) break;

        int total_u4 = valid_n * kRowU4;
        for (int i = tid; i < total_u4; i += 256) {
            int s = i / kRowU4;
            int u = i - s * kRowU4;
            const uint4* src = reinterpret_cast<const uint4*>(base_cache + (int64_t)s_idx[s] * kNemoChonkKvRowBytes);
            reinterpret_cast<uint4*>(s_kv[s])[u] = src[u];
        }
        __syncthreads();

        for (int s = 0; s < valid_n; ++s) {
            const uint8_t* row = s_kv[s];
            const float* scales = reinterpret_cast<const float*>(row + 512);
            float sk0 = scales[0];
            float sk1 = scales[1];
            float sv0 = scales[2];
            float sv1 = scales[3];

            uint32_t k0_pack = *reinterpret_cast<const uint32_t*>(row + lane * 4);
            uint32_t k1_pack = *reinterpret_cast<const uint32_t*>(row + 128 + lane * 4);
            float dot0 = q_reg[0] * dsa_fp8_e4m3_to_f32((uint8_t)(k0_pack & 0xFFu))
                       + q_reg[1] * dsa_fp8_e4m3_to_f32((uint8_t)((k0_pack >> 8) & 0xFFu))
                       + q_reg[2] * dsa_fp8_e4m3_to_f32((uint8_t)((k0_pack >> 16) & 0xFFu))
                       + q_reg[3] * dsa_fp8_e4m3_to_f32((uint8_t)((k0_pack >> 24) & 0xFFu));
            float dot1 = q_reg[4] * dsa_fp8_e4m3_to_f32((uint8_t)(k1_pack & 0xFFu))
                       + q_reg[5] * dsa_fp8_e4m3_to_f32((uint8_t)((k1_pack >> 8) & 0xFFu))
                       + q_reg[6] * dsa_fp8_e4m3_to_f32((uint8_t)((k1_pack >> 16) & 0xFFu))
                       + q_reg[7] * dsa_fp8_e4m3_to_f32((uint8_t)((k1_pack >> 24) & 0xFFu));
            float qk = (dsa_wave32_sum(dot0) * sk0 + dsa_wave32_sum(dot1) * sk1) * scale;

            float m_new = fmaxf(m_i, qk);
            float alpha = expf(m_i - m_new);
            float p = expf(qk - m_new);
            l_i = l_i * alpha + p;
            m_i = m_new;

            float p_sv0 = p * sv0;
            float p_sv1 = p * sv1;
            uint32_t v0_pack = *reinterpret_cast<const uint32_t*>(row + 256 + lane * 4);
            uint32_t v1_pack = *reinterpret_cast<const uint32_t*>(row + 384 + lane * 4);
            acc[0] = fmaf(p_sv0, dsa_fp8_e4m3_to_f32((uint8_t)(v0_pack & 0xFFu)), acc[0] * alpha);
            acc[1] = fmaf(p_sv0, dsa_fp8_e4m3_to_f32((uint8_t)((v0_pack >> 8) & 0xFFu)), acc[1] * alpha);
            acc[2] = fmaf(p_sv0, dsa_fp8_e4m3_to_f32((uint8_t)((v0_pack >> 16) & 0xFFu)), acc[2] * alpha);
            acc[3] = fmaf(p_sv0, dsa_fp8_e4m3_to_f32((uint8_t)((v0_pack >> 24) & 0xFFu)), acc[3] * alpha);
            acc[4] = fmaf(p_sv1, dsa_fp8_e4m3_to_f32((uint8_t)(v1_pack & 0xFFu)), acc[4] * alpha);
            acc[5] = fmaf(p_sv1, dsa_fp8_e4m3_to_f32((uint8_t)((v1_pack >> 8) & 0xFFu)), acc[5] * alpha);
            acc[6] = fmaf(p_sv1, dsa_fp8_e4m3_to_f32((uint8_t)((v1_pack >> 16) & 0xFFu)), acc[6] * alpha);
            acc[7] = fmaf(p_sv1, dsa_fp8_e4m3_to_f32((uint8_t)((v1_pack >> 24) & 0xFFu)), acc[7] * alpha);
        }
        __syncthreads();
        if (valid_n < tile_n) break;
    }

    int64_t slot_idx = ((int64_t)t * n_heads + h) * n_splits + sp;
    float* p_dst = part_out + slot_idx * 256;
    p_dst[lane * 4 + 0] = acc[0];
    p_dst[lane * 4 + 1] = acc[1];
    p_dst[lane * 4 + 2] = acc[2];
    p_dst[lane * 4 + 3] = acc[3];
    p_dst[128 + lane * 4 + 0] = acc[4];
    p_dst[128 + lane * 4 + 1] = acc[5];
    p_dst[128 + lane * 4 + 2] = acc[6];
    p_dst[128 + lane * 4 + 3] = acc[7];
    if (lane == 0) {
        part_ml[slot_idx * 2 + 0] = m_i;
        part_ml[slot_idx * 2 + 1] = l_i;
    }
}

__global__ void nemochonk_sparse_mqa_attn_splitk_reduce_kernel(
    const float* __restrict__ part_out,
    const float* __restrict__ part_ml,
    __hip_bfloat16* __restrict__ out,
    int n_heads,
    int n_splits) {
    int h = blockIdx.x;
    int t = blockIdx.y;
    int lane = threadIdx.x;
    if (lane >= 32) return;

    int64_t base_slot = ((int64_t)t * n_heads + h) * n_splits;
    float m_max = -1e30f;
    for (int sp = 0; sp < n_splits; ++sp) {
        float l_sp = part_ml[(base_slot + sp) * 2 + 1];
        if (l_sp > 0.0f) {
            float m_sp = part_ml[(base_slot + sp) * 2 + 0];
            if (m_sp > m_max) m_max = m_sp;
        }
    }

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float l_tot = 0.0f;
    for (int sp = 0; sp < n_splits; ++sp) {
        float l_sp = part_ml[(base_slot + sp) * 2 + 1];
        if (l_sp <= 0.0f) continue;
        float m_sp = part_ml[(base_slot + sp) * 2 + 0];
        float w = expf(m_sp - m_max);
        l_tot += l_sp * w;
        const float* p_src = part_out + (base_slot + sp) * 256;
        acc[0] = fmaf(p_src[lane * 4 + 0], w, acc[0]);
        acc[1] = fmaf(p_src[lane * 4 + 1], w, acc[1]);
        acc[2] = fmaf(p_src[lane * 4 + 2], w, acc[2]);
        acc[3] = fmaf(p_src[lane * 4 + 3], w, acc[3]);
        acc[4] = fmaf(p_src[128 + lane * 4 + 0], w, acc[4]);
        acc[5] = fmaf(p_src[128 + lane * 4 + 1], w, acc[5]);
        acc[6] = fmaf(p_src[128 + lane * 4 + 2], w, acc[6]);
        acc[7] = fmaf(p_src[128 + lane * 4 + 3], w, acc[7]);
    }

    float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    __hip_bfloat16* dst = out + ((int64_t)t * n_heads + h) * 256;
    dst[lane * 4 + 0] = __float2bfloat16(acc[0] * inv_l);
    dst[lane * 4 + 1] = __float2bfloat16(acc[1] * inv_l);
    dst[lane * 4 + 2] = __float2bfloat16(acc[2] * inv_l);
    dst[lane * 4 + 3] = __float2bfloat16(acc[3] * inv_l);
    dst[128 + lane * 4 + 0] = __float2bfloat16(acc[4] * inv_l);
    dst[128 + lane * 4 + 1] = __float2bfloat16(acc[5] * inv_l);
    dst[128 + lane * 4 + 2] = __float2bfloat16(acc[6] * inv_l);
    dst[128 + lane * 4 + 3] = __float2bfloat16(acc[7] * inv_l);
}

__global__ void nemochonk_sparse_mqa_attn_prefill_wmma_gfx11_kernel(
    const __hip_bfloat16* __restrict__ q,
    const uint8_t* __restrict__ kv_cache,
    const int32_t* __restrict__ topk_indices,
    __hip_bfloat16* __restrict__ out,
    int n_heads,
    int topk,
    float scale,
    uint8_t* const* __restrict__ kv_cache_ptrs,
    const int32_t* __restrict__ d_slots) {
#if DSA_IS_GFX11_RDNA3
    constexpr int kTileK = 16;
    constexpr int kRowU4 = kNemoChonkKvRowBytes / 16;
    __shared__ float s_lut[256];
    __shared__ __align__(32) short s_q[16][264];
    __shared__ alignas(16) uint8_t s_kv[kTileK][kNemoChonkKvRowBytes];
    __shared__ int32_t s_idx[kTileK];
    __shared__ float s_partial[8][16][16];
    __shared__ __align__(32) short s_p[16][24];
    __shared__ float s_m[16];
    __shared__ float s_l[16];
    __shared__ float s_alpha[16];

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int ml = lane & 15;
    const int half = lane >> 4;
    const int h_base = blockIdx.x * 16;
    const int t = blockIdx.y;

    s_lut[tid] = dsa_fp8_e4m3_to_f32((uint8_t)tid);
    if (tid < 16) {
        s_m[tid] = -1e30f;
        s_l[tid] = 0.0f;
        s_alpha[tid] = 0.0f;
    }

    const uint8_t* base_cache = d_slots ? kv_cache_ptrs[d_slots[t]] : kv_cache;
    const int32_t* idx_row = topk_indices + (int64_t)t * topk;

    {
        const int r = tid >> 5;
        const int c = tid & 31;
        const __hip_bfloat16* q0 = q + ((int64_t)t * n_heads + h_base + r) * 256 + c * 8;
        const __hip_bfloat16* q1 = q + ((int64_t)t * n_heads + h_base + r + 8) * 256 + c * 8;
        *reinterpret_cast<uint4*>(&s_q[r][c * 8]) = *reinterpret_cast<const uint4*>(q0);
        *reinterpret_cast<uint4*>(&s_q[r + 8][c * 8]) = *reinterpret_cast<const uint4*>(q1);
    }
    __syncthreads();

    dsa_f32x8_t acc_o0 = {0, 0, 0, 0, 0, 0, 0, 0};
    dsa_f32x8_t acc_o1 = {0, 0, 0, 0, 0, 0, 0, 0};
    const int k_scale_idx = (wave >= 4) ? 1 : 0;
    const int v_scale_idx = (wave >= 4) ? 3 : 2;

    for (int base = 0; base < topk; base += kTileK) {
        int tile_n = topk - base;
        if (tile_n > kTileK) tile_n = kTileK;

        if (tid < kTileK) {
            s_idx[tid] = (tid < tile_n) ? idx_row[base + tid] : -1;
        }
        __syncthreads();

        int valid_n = 0;
        while (valid_n < tile_n && s_idx[valid_n] >= 0) ++valid_n;
        if (valid_n == 0) break;

        const int total_u4 = valid_n * kRowU4;
        for (int i = tid; i < total_u4; i += 256) {
            const int s = i / kRowU4;
            const int u = i - s * kRowU4;
            const uint4* src = reinterpret_cast<const uint4*>(base_cache + (int64_t)s_idx[s] * kNemoChonkKvRowBytes);
            reinterpret_cast<uint4*>(s_kv[s])[u] = src[u];
        }
        __syncthreads();

        dsa_f32x8_t s_acc = {0, 0, 0, 0, 0, 0, 0, 0};
        const bool s_ok = (ml < valid_n);
        const float sk = s_ok ? reinterpret_cast<const float*>(s_kv[ml] + 512)[k_scale_idx] : 0.0f;
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int kk = wave * 32 + p * 16;
            dsa_s16x16_t bk;
            uint32_t* b2 = reinterpret_cast<uint32_t*>(&bk);
            if (s_ok) {
                const uint4 pk = *reinterpret_cast<const uint4*>(s_kv[ml] + kk);
                const uint8_t* pb = reinterpret_cast<const uint8_t*>(&pk);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const uint32_t u0 = __float_as_uint(s_lut[pb[2 * j]] * sk);
                    const uint32_t u1 = __float_as_uint(s_lut[pb[2 * j + 1]] * sk);
                    const uint32_t r0 = (u0 + 0x7FFFu + ((u0 >> 16) & 1u)) >> 16;
                    const uint32_t r1 = (u1 + 0x7FFFu + ((u1 >> 16) & 1u)) & 0xFFFF0000u;
                    b2[j] = (r0 & 0xFFFFu) | r1;
                }
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) b2[j] = 0u;
            }
            const dsa_s16x16_t aq = *reinterpret_cast<const dsa_s16x16_t*>(&s_q[ml][kk]);
            s_acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(aq, bk, s_acc);
        }
        {
            const float* sp = reinterpret_cast<const float*>(&s_acc);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                s_partial[wave][2 * j + half][ml] = sp[j];
            }
        }
        __syncthreads();

        if (tid < 16) {
            const int h = tid;
            float qk[16];
            float m_new = s_m[h];
            #pragma unroll
            for (int s = 0; s < 16; ++s) {
                if (s < valid_n) {
                    float sum = s_partial[0][h][s] + s_partial[1][h][s] + s_partial[2][h][s] + s_partial[3][h][s]
                              + s_partial[4][h][s] + s_partial[5][h][s] + s_partial[6][h][s] + s_partial[7][h][s];
                    float v = sum * scale;
                    qk[s] = v;
                    if (v > m_new) m_new = v;
                } else {
                    qk[s] = -1e30f;
                }
            }
            const float old_l = s_l[h];
            const float alpha = (old_l > 0.0f) ? expf(s_m[h] - m_new) : 0.0f;
            float l_new = old_l * alpha;
            #pragma unroll
            for (int s = 0; s < 16; ++s) {
                float pv = (s < valid_n) ? expf(qk[s] - m_new) : 0.0f;
                l_new += pv;
                const uint32_t u = __float_as_uint(pv);
                s_p[h][s] = (short)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
            }
            s_m[h] = m_new;
            s_l[h] = l_new;
            s_alpha[h] = alpha;
        }
        __syncthreads();

        {
            float* o0 = reinterpret_cast<float*>(&acc_o0);
            float* o1 = reinterpret_cast<float*>(&acc_o1);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float al = s_alpha[2 * j + half];
                o0[j] *= al;
                o1[j] *= al;
            }
        }
        const dsa_s16x16_t ap = *reinterpret_cast<const dsa_s16x16_t*>(&s_p[ml][0]);
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int d_col = wave * 32 + p * 16 + ml;
            dsa_s16x16_t bv;
            uint32_t* b2 = reinterpret_cast<uint32_t*>(&bv);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int s0 = 2 * j;
                const int s1 = 2 * j + 1;
                float v0 = 0.0f;
                float v1 = 0.0f;
                if (s0 < valid_n) {
                    const float sv0 = reinterpret_cast<const float*>(s_kv[s0] + 512)[v_scale_idx];
                    v0 = s_lut[s_kv[s0][256 + d_col]] * sv0;
                }
                if (s1 < valid_n) {
                    const float sv1 = reinterpret_cast<const float*>(s_kv[s1] + 512)[v_scale_idx];
                    v1 = s_lut[s_kv[s1][256 + d_col]] * sv1;
                }
                const uint32_t u0 = __float_as_uint(v0);
                const uint32_t u1 = __float_as_uint(v1);
                const uint32_t r0 = (u0 + 0x7FFFu + ((u0 >> 16) & 1u)) >> 16;
                const uint32_t r1 = (u1 + 0x7FFFu + ((u1 >> 16) & 1u)) & 0xFFFF0000u;
                b2[j] = (r0 & 0xFFFFu) | r1;
            }
            if (p == 0) {
                acc_o0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(ap, bv, acc_o0);
            } else {
                acc_o1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(ap, bv, acc_o1);
            }
        }
        __syncthreads();
    }

    {
        const float* o0 = reinterpret_cast<const float*>(&acc_o0);
        const float* o1 = reinterpret_cast<const float*>(&acc_o1);
        const int d0 = wave * 32 + ml;
        const int d1 = wave * 32 + 16 + ml;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int h = 2 * j + half;
            const float inv_l = (s_l[h] > 0.0f) ? (1.0f / s_l[h]) : 0.0f;
            const int64_t row_off = ((int64_t)t * n_heads + h_base + h) * 256;
            out[row_off + d0] = __float2bfloat16(o0[j] * inv_l);
            out[row_off + d1] = __float2bfloat16(o1[j] * inv_l);
        }
    }
#else
    (void)q; (void)kv_cache; (void)topk_indices; (void)out;
    (void)n_heads; (void)topk; (void)scale; (void)kv_cache_ptrs; (void)d_slots;
#endif
}

__global__ __launch_bounds__(256) void nemochonk_causal_mqa_attn_prefill_q4_wmma_gfx11_kernel(
    const __hip_bfloat16* __restrict__ q,
    const uint8_t* __restrict__ kv_cache,
    __hip_bfloat16* __restrict__ out,
    int T,
    int n_heads,
    int start_pos,
    float scale) {
#if DSA_IS_GFX11_RDNA3
    constexpr int kTileK = 16;
    constexpr int kQBlk = 4;
    constexpr int kRowU4 = kNemoChonkKvRowBytes / 16;
    __shared__ float s_lut[256];
    __shared__ alignas(16) uint8_t s_kv[kTileK][kNemoChonkKvRowBytes];
    __shared__ float s_partial[8][kQBlk][16][16];
    __shared__ __align__(32) short s_p[kQBlk][16][24];
    __shared__ float s_m[kQBlk][16];
    __shared__ float s_l[kQBlk][16];
    __shared__ float s_alpha[kQBlk][16];

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int ml = lane & 15;
    const int half = lane >> 4;
    const int h_base = blockIdx.x * 16;
    const int t_base = blockIdx.y * kQBlk;
    const int q_cnt = (t_base + kQBlk <= T) ? kQBlk : (T - t_base);
    if (q_cnt <= 0) return;

    s_lut[tid] = dsa_fp8_e4m3_to_f32((uint8_t)tid);
    if (tid < kQBlk * 16) {
        const int qi = tid >> 4;
        const int hi = tid & 15;
        s_m[qi][hi] = -1e30f;
        s_l[qi][hi] = 0.0f;
        s_alpha[qi][hi] = 0.0f;
    }
    __syncthreads();

    dsa_f32x8_t acc_o0[kQBlk];
    dsa_f32x8_t acc_o1[kQBlk];
    #pragma unroll
    for (int qi = 0; qi < kQBlk; ++qi) {
        acc_o0[qi] = {0, 0, 0, 0, 0, 0, 0, 0};
        acc_o1[qi] = {0, 0, 0, 0, 0, 0, 0, 0};
    }
    const int k_scale_idx = (wave >= 4) ? 1 : 0;
    const int v_scale_idx = (wave >= 4) ? 3 : 2;
    const int max_kv_len = start_pos + t_base + q_cnt;

    for (int base = 0; base < max_kv_len; base += kTileK) {
        int valid_n = max_kv_len - base;
        if (valid_n > kTileK) valid_n = kTileK;

        const int total_u4 = valid_n * kRowU4;
        for (int i = tid; i < total_u4; i += 256) {
            const int s = i / kRowU4;
            const int u = i - s * kRowU4;
            const uint4* src = reinterpret_cast<const uint4*>(kv_cache + (int64_t)(base + s) * kNemoChonkKvRowBytes);
            reinterpret_cast<uint4*>(s_kv[s])[u] = src[u];
        }
        __syncthreads();

        dsa_f32x8_t s_acc[kQBlk];
        #pragma unroll
        for (int qi = 0; qi < kQBlk; ++qi) s_acc[qi] = {0, 0, 0, 0, 0, 0, 0, 0};

        const bool s_ok = (ml < valid_n);
        const float sk = s_ok ? reinterpret_cast<const float*>(s_kv[ml] + 512)[k_scale_idx] : 0.0f;
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int kk = wave * 32 + p * 16;
            dsa_s16x16_t bk;
            uint32_t* b2 = reinterpret_cast<uint32_t*>(&bk);
            if (s_ok) {
                const uint4 pk = *reinterpret_cast<const uint4*>(s_kv[ml] + kk);
                const uint8_t* pb = reinterpret_cast<const uint8_t*>(&pk);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const uint32_t u0 = __float_as_uint(s_lut[pb[2 * j]] * sk);
                    const uint32_t u1 = __float_as_uint(s_lut[pb[2 * j + 1]] * sk);
                    const uint32_t r0 = (u0 + 0x7FFFu + ((u0 >> 16) & 1u)) >> 16;
                    const uint32_t r1 = (u1 + 0x7FFFu + ((u1 >> 16) & 1u)) & 0xFFFF0000u;
                    b2[j] = (r0 & 0xFFFFu) | r1;
                }
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) b2[j] = 0u;
            }
            #pragma unroll
            for (int qi = 0; qi < kQBlk; ++qi) {
                if (qi < q_cnt) {
                    const __hip_bfloat16* q_ptr = q + ((int64_t)(t_base + qi) * n_heads + h_base + ml) * 256 + kk;
                    const dsa_s16x16_t aq = *reinterpret_cast<const dsa_s16x16_t*>(q_ptr);
                    s_acc[qi] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(aq, bk, s_acc[qi]);
                }
            }
        }
        #pragma unroll
        for (int qi = 0; qi < kQBlk; ++qi) {
            if (qi < q_cnt) {
                const float* sp = reinterpret_cast<const float*>(&s_acc[qi]);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    s_partial[wave][qi][2 * j + half][ml] = sp[j];
                }
            }
        }
        __syncthreads();

        if (tid < kQBlk * 16) {
            const int qi = tid >> 4;
            const int h = tid & 15;
            if (qi < q_cnt) {
                const int q_pos = start_pos + t_base + qi;
                float qk[16];
                float m_new = s_m[qi][h];
                #pragma unroll
                for (int s = 0; s < 16; ++s) {
                    if (s < valid_n && (base + s) <= q_pos) {
                        float sum = s_partial[0][qi][h][s] + s_partial[1][qi][h][s] + s_partial[2][qi][h][s] + s_partial[3][qi][h][s]
                                  + s_partial[4][qi][h][s] + s_partial[5][qi][h][s] + s_partial[6][qi][h][s] + s_partial[7][qi][h][s];
                        float v = sum * scale;
                        qk[s] = v;
                        if (v > m_new) m_new = v;
                    } else {
                        qk[s] = -1e30f;
                    }
                }
                const float old_l = s_l[qi][h];
                const float alpha = (old_l > 0.0f) ? expf(s_m[qi][h] - m_new) : 0.0f;
                float l_new = old_l * alpha;
                #pragma unroll
                for (int s = 0; s < 16; ++s) {
                    float pv = (s < valid_n && (base + s) <= q_pos) ? expf(qk[s] - m_new) : 0.0f;
                    l_new += pv;
                    const uint32_t u = __float_as_uint(pv);
                    s_p[qi][h][s] = (short)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
                }
                s_m[qi][h] = m_new;
                s_l[qi][h] = l_new;
                s_alpha[qi][h] = alpha;
            }
        }
        __syncthreads();

        #pragma unroll
        for (int qi = 0; qi < kQBlk; ++qi) {
            if (qi < q_cnt) {
                float* o0 = reinterpret_cast<float*>(&acc_o0[qi]);
                float* o1 = reinterpret_cast<float*>(&acc_o1[qi]);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float al = s_alpha[qi][2 * j + half];
                    o0[j] *= al;
                    o1[j] *= al;
                }
            }
        }
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int d_col = wave * 32 + p * 16 + ml;
            dsa_s16x16_t bv;
            uint32_t* b2 = reinterpret_cast<uint32_t*>(&bv);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int s0 = 2 * j;
                const int s1 = 2 * j + 1;
                float v0 = 0.0f;
                float v1 = 0.0f;
                if (s0 < valid_n) {
                    const float sv0 = reinterpret_cast<const float*>(s_kv[s0] + 512)[v_scale_idx];
                    v0 = s_lut[s_kv[s0][256 + d_col]] * sv0;
                }
                if (s1 < valid_n) {
                    const float sv1 = reinterpret_cast<const float*>(s_kv[s1] + 512)[v_scale_idx];
                    v1 = s_lut[s_kv[s1][256 + d_col]] * sv1;
                }
                const uint32_t u0 = __float_as_uint(v0);
                const uint32_t u1 = __float_as_uint(v1);
                const uint32_t r0 = (u0 + 0x7FFFu + ((u0 >> 16) & 1u)) >> 16;
                const uint32_t r1 = (u1 + 0x7FFFu + ((u1 >> 16) & 1u)) & 0xFFFF0000u;
                b2[j] = (r0 & 0xFFFFu) | r1;
            }
            #pragma unroll
            for (int qi = 0; qi < kQBlk; ++qi) {
                if (qi < q_cnt) {
                    const dsa_s16x16_t ap = *reinterpret_cast<const dsa_s16x16_t*>(&s_p[qi][ml][0]);
                    if (p == 0) {
                        acc_o0[qi] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(ap, bv, acc_o0[qi]);
                    } else {
                        acc_o1[qi] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(ap, bv, acc_o1[qi]);
                    }
                }
            }
        }
        __syncthreads();
    }

    const int d0 = wave * 32 + ml;
    const int d1 = wave * 32 + 16 + ml;
    #pragma unroll
    for (int qi = 0; qi < kQBlk; ++qi) {
        if (qi < q_cnt) {
            const float* o0 = reinterpret_cast<const float*>(&acc_o0[qi]);
            const float* o1 = reinterpret_cast<const float*>(&acc_o1[qi]);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int h = 2 * j + half;
                const float inv_l = (s_l[qi][h] > 0.0f) ? (1.0f / s_l[qi][h]) : 0.0f;
                const int64_t row_off = ((int64_t)(t_base + qi) * n_heads + h_base + h) * 256;
                out[row_off + d0] = __float2bfloat16(o0[j] * inv_l);
                out[row_off + d1] = __float2bfloat16(o1[j] * inv_l);
            }
        }
    }
#else
    (void)q; (void)kv_cache; (void)out; (void)T; (void)n_heads; (void)start_pos; (void)scale;
#endif
}

}

void launch_nemochonk_layernorm_bf16(
    const __hip_bfloat16* x,
    const __hip_bfloat16* w,
    const __hip_bfloat16* b,
    __hip_bfloat16* y,
    int T,
    int dim,
    float eps,
    hipStream_t stream) {
    nemochonk_layernorm_bf16_kernel<<<T, 256, 0, stream>>>(x, w, b, y, dim, eps);
}

void launch_nemochonk_indexer_q_quant_scale(
    const __hip_bfloat16* q,
    const __hip_bfloat16* weights,
    uint8_t* q_fp8,
    float* w_scaled,
    int T,
    int n_heads,
    int head_dim,
    float weights_scale,
    float amax_floor,
    hipStream_t stream) {
    dim3 grid(T, n_heads);
    nemochonk_indexer_q_quant_scale_kernel<<<grid, 32, 0, stream>>>(
        q, weights, q_fp8, w_scaled, n_heads, head_dim, weights_scale, amax_floor);
}

void launch_nemochonk_indexer_k_norm_cache_write(
    const __hip_bfloat16* k,
    const __hip_bfloat16* k_norm_w,
    const __hip_bfloat16* k_norm_b,
    uint8_t* k_cache,
    int T,
    int start_pos,
    const int32_t* d_pos,
    int head_dim,
    float eps,
    float amax_floor,
    hipStream_t stream,
    uint8_t* const* k_cache_ptrs,
    const int32_t* d_slots) {
    nemochonk_indexer_k_norm_cache_write_kernel<<<T, 32, 0, stream>>>(
        k, k_norm_w, k_norm_b, k_cache, start_pos, d_pos, head_dim, eps, amax_floor, k_cache_ptrs, d_slots);
}

void launch_nemochonk_indexer_score_topk(
    const uint8_t* q_fp8,
    const float* w_scaled,
    const uint8_t* k_cache,
    float* score_scratch,
    int32_t* topk_indices,
    int T,
    int start_pos,
    const int32_t* d_pos,
    int n_heads,
    int head_dim,
    int topk,
    int max_seq_len,
    hipStream_t stream,
    uint8_t* const* k_cache_ptrs,
    const int32_t* d_slots,
    const uint32_t* d_tree_ancestor_mask,
    int shared_prefix_len) {
    int max_pos = (d_pos || d_slots) ? max_seq_len : (start_pos + T);
    int prefix_use = 0;
    if (T >= 2 && shared_prefix_len > 0 && head_dim == 128 && (n_heads == 4 || n_heads == 8) && d_tree_ancestor_mask == nullptr) {
        prefix_use = (shared_prefix_len < max_pos) ? shared_prefix_len : max_pos;
    }
    if (max_pos > topk) {
        if (prefix_use > 0) {
            int p_blocks = (prefix_use + 63) / 64;
            if (p_blocks > 512) p_blocks = 512;
            const int max_q = (n_heads == 4) ? 4 : 2;
            const int full = T / max_q;
            const int rem = T - full * max_q;
            auto launch_grp = [&](int t_off, int n_groups, int q_per_cta) {
                dim3 p_grid(p_blocks, n_groups);
                if (n_heads == 4) {
                    if (q_per_cta == 4) {
                        nemochonk_indexer_score_grouped_prefix_kernel<4, 4><<<p_grid, 64, 0, stream>>>(
                            q_fp8, w_scaled, k_cache, score_scratch, t_off, start_pos, d_pos, topk, max_seq_len,
                            k_cache_ptrs, d_slots, prefix_use);
                    } else if (q_per_cta == 3) {
                        nemochonk_indexer_score_grouped_prefix_kernel<4, 3><<<p_grid, 64, 0, stream>>>(
                            q_fp8, w_scaled, k_cache, score_scratch, t_off, start_pos, d_pos, topk, max_seq_len,
                            k_cache_ptrs, d_slots, prefix_use);
                    } else if (q_per_cta == 2) {
                        nemochonk_indexer_score_grouped_prefix_kernel<4, 2><<<p_grid, 64, 0, stream>>>(
                            q_fp8, w_scaled, k_cache, score_scratch, t_off, start_pos, d_pos, topk, max_seq_len,
                            k_cache_ptrs, d_slots, prefix_use);
                    } else {
                        nemochonk_indexer_score_grouped_prefix_kernel<4, 1><<<p_grid, 64, 0, stream>>>(
                            q_fp8, w_scaled, k_cache, score_scratch, t_off, start_pos, d_pos, topk, max_seq_len,
                            k_cache_ptrs, d_slots, prefix_use);
                    }
                } else {
                    if (q_per_cta == 2) {
                        nemochonk_indexer_score_grouped_prefix_kernel<8, 2><<<p_grid, 64, 0, stream>>>(
                            q_fp8, w_scaled, k_cache, score_scratch, t_off, start_pos, d_pos, topk, max_seq_len,
                            k_cache_ptrs, d_slots, prefix_use);
                    } else {
                        nemochonk_indexer_score_grouped_prefix_kernel<8, 1><<<p_grid, 64, 0, stream>>>(
                            q_fp8, w_scaled, k_cache, score_scratch, t_off, start_pos, d_pos, topk, max_seq_len,
                            k_cache_ptrs, d_slots, prefix_use);
                    }
                }
            };
            if (full > 0) launch_grp(0, full, max_q);
            if (rem > 0) launch_grp(full * max_q, 1, rem);
        }
        int tail_len = max_pos - prefix_use;
        if (tail_len > 0) {
            int score_blocks = (tail_len + 127) / 128;
            if (score_blocks > 256) score_blocks = 256;
            dim3 score_grid(score_blocks, T);
            nemochonk_indexer_score_kernel<<<score_grid, 128, 0, stream>>>(
                q_fp8, w_scaled, k_cache, score_scratch, start_pos, d_pos, n_heads, head_dim, topk, max_seq_len,
                k_cache_ptrs, d_slots, d_tree_ancestor_mask, prefix_use);
        }
    }
    nemochonk_indexer_select_topk_kernel<<<T, 256, 0, stream>>>(
        score_scratch, topk_indices, start_pos, d_pos, topk, max_seq_len, d_slots, d_tree_ancestor_mask);
}

void launch_nemochonk_kv_fp8_cache_write(
    const __hip_bfloat16* k,
    const __hip_bfloat16* v,
    uint8_t* kv_cache,
    int T,
    int start_pos,
    const int32_t* d_pos,
    int head_dim,
    float amax_floor,
    hipStream_t stream,
    uint8_t* const* kv_cache_ptrs,
    const int32_t* d_slots) {
    nemochonk_kv_fp8_cache_write_kernel<<<T, 32, 0, stream>>>(
        k, v, kv_cache, start_pos, d_pos, head_dim, amax_floor, kv_cache_ptrs, d_slots);
}

void launch_nemochonk_sparse_mqa_attn(
    const __hip_bfloat16* q,
    const uint8_t* kv_cache,
    const int32_t* topk_indices,
    __hip_bfloat16* out,
    int T,
    int n_heads,
    int head_dim,
    int topk,
    float scale,
    hipStream_t stream,
    uint8_t* const* kv_cache_ptrs,
    const int32_t* d_slots,
    float* d_splitk_out,
    float* d_splitk_ml,
    int max_splitk_t,
    int n_splits,
    int causal_start_pos) {
    if (head_dim == 256 && (n_heads & 7) == 0) {
        int splits = n_splits;
        if (splits <= 0) {
            static const int env_splits = []() {
                if (const char* ev = std::getenv("WARPGRID_ROCM_DSA_SPLITK"); ev) {
                    int v = std::atoi(ev);
                    if (v >= 1 && v <= 16) return v;
                }
                return 16;
            }();
            splits = env_splits;
        }
        if (splits > 16) splits = 16;
        if (splits > 1 && T < 8 && T <= max_splitk_t && topk >= 256 && d_splitk_out && d_splitk_ml) {
            dim3 grid(n_heads >> 3, T, splits);
            nemochonk_sparse_mqa_attn_8h_splitk_kernel<<<grid, 256, 0, stream>>>(
                q, kv_cache, topk_indices, d_splitk_out, d_splitk_ml,
                n_heads, topk, splits, scale, kv_cache_ptrs, d_slots);
            dim3 red_grid(n_heads, T);
            nemochonk_sparse_mqa_attn_splitk_reduce_kernel<<<red_grid, 32, 0, stream>>>(
                d_splitk_out, d_splitk_ml, out, n_heads, splits);
            return;
        }
        if (nemochonk_rocm_is_gfx11_wmma() && T >= 16 && (n_heads & 15) == 0) {
            if (causal_start_pos >= 0 && causal_start_pos + T <= topk && d_slots == nullptr && kv_cache_ptrs == nullptr) {
                dim3 grid(n_heads >> 4, (T + 3) >> 2);
                nemochonk_causal_mqa_attn_prefill_q4_wmma_gfx11_kernel<<<grid, 256, 0, stream>>>(
                    q, kv_cache, out, T, n_heads, causal_start_pos, scale);
                return;
            }
            dim3 grid(n_heads >> 4, T);
            nemochonk_sparse_mqa_attn_prefill_wmma_gfx11_kernel<<<grid, 256, 0, stream>>>(
                q, kv_cache, topk_indices, out, n_heads, topk, scale, kv_cache_ptrs, d_slots);
            return;
        }
        dim3 grid(n_heads >> 3, T);
        nemochonk_sparse_mqa_attn_prefill_8h_kernel<<<grid, 256, 0, stream>>>(
            q, kv_cache, topk_indices, out, n_heads, topk, scale, kv_cache_ptrs, d_slots);
        return;
    }
    dim3 grid(n_heads, T);
    nemochonk_sparse_mqa_attn_kernel<<<grid, 32, 0, stream>>>(
        q, kv_cache, topk_indices, out, n_heads, head_dim, topk, scale, kv_cache_ptrs, d_slots);
}

}
