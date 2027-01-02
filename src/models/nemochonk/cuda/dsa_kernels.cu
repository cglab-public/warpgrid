#include "models/nemochonk/cuda/dsa_kernels.cuh"
#include "cuda/kernel_primitives.cuh"
#include "wavefit_splitk.hpp"
#include <cuda_fp8.h>
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace ink {

namespace {

inline void nc_check_block_table_args(const int32_t* block_tables, int num_kv_blocks) {
    if (block_tables && num_kv_blocks <= 0) {
        throw std::runtime_error("nemochonk DSA: block table requires num_kv_blocks > 0");
    }
}

__device__ __forceinline__ float dsa_warp_sum(float v) {
    return wg_warp_reduce_sum_xor(v);
}

__device__ __forceinline__ float dsa_warp_max(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        float o = __shfl_xor_sync(0xFFFFFFFFu, v, offset);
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
    __nv_fp8_e4m3 q(c);
    return q.__x;
}

__device__ __forceinline__ float dsa_fp8_e4m3_to_f32(uint8_t b) {
    __nv_fp8_e4m3 q;
    q.__x = b;
    return (float)q;
}

// Paged KV helpers: a block table maps logical 64-token blocks to pool blocks. With no
// block table the cache is a contiguous per-slot buffer indexed directly by position.
__device__ __forceinline__ const int32_t* nc_block_table_for(
    const int32_t* block_tables, int block_table_stride,
    const int32_t* d_slots, int t) {
    if (!block_tables) return nullptr;
    if (d_slots) return block_tables + (int64_t)d_slots[t] * (int64_t)block_table_stride;
    return block_tables;
}

__device__ __forceinline__ uint8_t* nc_cache_row(
    uint8_t* base, const int32_t* block_table, int pos, int row_bytes,
    int block_table_stride, int num_kv_blocks) {
    if (pos < 0) return nullptr;
    if (!block_table) return base + (int64_t)pos * row_bytes;
    if ((pos >> 6) >= block_table_stride) return nullptr;
    const int32_t phys = block_table[pos >> 6];
    if (phys < 0 || phys >= num_kv_blocks) return nullptr;
    return base + ((int64_t)phys * kNemoChonkKvBlockSize + (pos & 63)) * row_bytes;
}

__device__ __forceinline__ const uint8_t* nc_cache_row(
    const uint8_t* base, const int32_t* block_table, int pos, int row_bytes,
    int block_table_stride, int num_kv_blocks) {
    if (pos < 0) return nullptr;
    if (!block_table) return base + (int64_t)pos * row_bytes;
    if ((pos >> 6) >= block_table_stride) return nullptr;
    const int32_t phys = block_table[pos >> 6];
    if (phys < 0 || phys >= num_kv_blocks) return nullptr;
    return base + ((int64_t)phys * kNemoChonkKvBlockSize + (pos & 63)) * row_bytes;
}

// Non-fatal validity probe for a paged KV position: a bad block-table entry must never
// trap inside a captured graph replay.
__device__ __forceinline__ bool nc_pos_valid(
    const int32_t* block_table, int pos, int block_table_stride, int num_kv_blocks) {
    if (pos < 0) return false;
    if (!block_table) return true;
    if ((pos >> 6) >= block_table_stride) return false;
    const int32_t phys = block_table[pos >> 6];
    return phys >= 0 && phys < num_kv_blocks;
}

__global__ void nemochonk_layernorm_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ b,
    __nv_bfloat16* __restrict__ y,
    int dim,
    float eps) {
    __shared__ float smem[32];
    int t = blockIdx.x;
    const __nv_bfloat16* src = x + (int64_t)t * dim;
    __nv_bfloat16* dst = y + (int64_t)t * dim;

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
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ weights,
    uint8_t* __restrict__ q_fp8,
    float* __restrict__ w_scaled,
    int n_heads,
    int head_dim,
    float weights_scale,
    float amax_floor) {
    int t = blockIdx.x;
    int h = blockIdx.y;
    int lane = threadIdx.x;

    const __nv_bfloat16* q_row = q + ((int64_t)t * n_heads + h) * head_dim;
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
    amax = dsa_warp_max(amax);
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
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ k_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_b,
    uint8_t* __restrict__ k_cache,
    int start_pos,
    const int32_t* __restrict__ d_pos,
    int head_dim,
    float eps,
    float amax_floor,
    uint8_t* const* __restrict__ k_cache_ptrs,
    const int32_t* __restrict__ d_slots,
    const int32_t* __restrict__ block_tables,
    int block_table_stride,
    int num_kv_blocks) {
    int t = blockIdx.x;
    int lane = threadIdx.x;
    if (d_slots && d_slots[t] < 0) return;
    int pos = (d_slots && d_pos) ? d_pos[t] : ((d_pos ? d_pos[0] : start_pos) + t);
    const int32_t* bt = nc_block_table_for(block_tables, block_table_stride, d_slots, t);
    uint8_t* base_cache = (block_tables || !d_slots) ? k_cache : k_cache_ptrs[d_slots[t]];

    const __nv_bfloat16* src = k + (int64_t)t * head_dim;
    float vals[4];
    float sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int c = lane + i * 32;
        float v = (c < head_dim) ? __bfloat162float(src[c]) : 0.0f;
        vals[i] = v;
        sum += v;
    }
    float mean = dsa_warp_sum(sum) / (float)head_dim;

    float var_sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float diff = vals[i] - mean;
        vals[i] = diff;
        var_sum += diff * diff;
    }
    float inv_std = rsqrtf(dsa_warp_sum(var_sum) / (float)head_dim + eps);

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
    amax = dsa_warp_max(amax);
    float k_scale = dsa_ue8m0_scale(amax, amax_floor);
    float inv_scale = (k_scale == 0.0f) ? 0.0f : (1.0f / k_scale);

    uint8_t* dst = nc_cache_row(base_cache, bt, pos, kNemoChonkIndexerRowBytes, block_table_stride, num_kv_blocks);
    if (!dst) return;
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

__global__ void nemochonk_indexer_score_warp_kernel(
    const uint8_t* __restrict__ q_fp8,
    const float* __restrict__ w_scaled,
    const uint8_t* __restrict__ k_cache,
    float* __restrict__ score_scratch,
    int start_pos,
    const int32_t* __restrict__ d_pos,
    int n_heads,
    int topk,
    int max_seq_len,
    uint8_t* const* __restrict__ k_cache_ptrs,
    const int32_t* __restrict__ d_slots,
    const uint32_t* __restrict__ d_tree_ancestor_mask,
    const int32_t* __restrict__ block_tables,
    int block_table_stride,
    int num_kv_blocks) {
    int t = blockIdx.y;
    if (d_slots && d_slots[t] < 0) return;
    int base_pos = d_pos ? d_pos[0] : start_pos;
    int pos = (d_slots && d_pos) ? d_pos[t] : (base_pos + t);
    int scan_len = pos + 1;
    uint32_t amask = 0u;
    int vis_len = scan_len;
    if (d_tree_ancestor_mask) {
        amask = d_tree_ancestor_mask[t];
        vis_len = base_pos + __popc(amask);
    }
    if (vis_len <= topk) return;

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    __shared__ float s_q[16][128];
    __shared__ float s_w[16];

    const uint8_t* q_base = q_fp8 + (int64_t)t * n_heads * 128;
    const float* w_base = w_scaled + (int64_t)t * n_heads;
    int total_q = n_heads * 128;
    for (int idx = threadIdx.x; idx < total_q; idx += blockDim.x) {
        int h = idx >> 7;
        int c = idx & 127;
        s_q[h][c] = dsa_fp8_e4m3_to_f32(q_base[idx]);
    }
    if (threadIdx.x < n_heads) {
        s_w[threadIdx.x] = w_base[threadIdx.x];
    }
    __syncthreads();

    const int32_t* bt = nc_block_table_for(block_tables, block_table_stride, d_slots, t);
    const uint8_t* base_cache = (block_tables || !d_slots) ? k_cache : k_cache_ptrs[d_slots[t]];
    for (int blk = blockIdx.x; blk * 32 < scan_len; blk += gridDim.x) {
    int j_base = blk * 32 + warp;
    for (int step = 0; step < 8; ++step) {
        int j = j_base + step * 4;
        if (j >= scan_len) break;
        if (d_tree_ancestor_mask && j >= base_pos && (((amask >> (j - base_pos)) & 1u) == 0u)) {
            if (lane == 0) score_scratch[(int64_t)t * max_seq_len + j] = -1e30f;
            continue;
        }

        const uint8_t* k_row = nc_cache_row(base_cache, bt, j, kNemoChonkIndexerRowBytes, block_table_stride, num_kv_blocks);
        if (!k_row) {
            if (lane == 0) score_scratch[(int64_t)t * max_seq_len + j] = -1e30f;
            continue;
        }
        uint32_t k_pack = *reinterpret_cast<const uint32_t*>(k_row + lane * 4);
        float k0 = dsa_fp8_e4m3_to_f32((uint8_t)(k_pack & 0xFFu));
        float k1 = dsa_fp8_e4m3_to_f32((uint8_t)((k_pack >> 8) & 0xFFu));
        float k2 = dsa_fp8_e4m3_to_f32((uint8_t)((k_pack >> 16) & 0xFFu));
        float k3 = dsa_fp8_e4m3_to_f32((uint8_t)((k_pack >> 24) & 0xFFu));
        float s_k = *reinterpret_cast<const float*>(k_row + 128);

        float total = 0.0f;
        for (int h = 0; h < n_heads; ++h) {
            const float* qh = s_q[h] + lane * 4;
            float dot = fmaf(qh[0], k0, fmaf(qh[1], k1, fmaf(qh[2], k2, qh[3] * k3)));
            float val = dsa_warp_sum(dot) * s_k;
            if (val > 0.0f) {
                total = fmaf(s_w[h], val, total);
            }
        }
        if (lane == 0) {
            score_scratch[(int64_t)t * max_seq_len + j] = total;
        }
    }
    }
}

template <int kMaxHeads>
__global__ void nemochonk_indexer_score_grouped_warp_kernel(
    const uint8_t* __restrict__ q_fp8,
    const float* __restrict__ w_scaled,
    const uint8_t* __restrict__ k_cache,
    float* __restrict__ score_scratch,
    int Tt,
    int start_pos,
    const int32_t* __restrict__ d_pos,
    int n_heads,
    int topk,
    int max_seq_len,
    const int32_t* __restrict__ d_slots,
    const int32_t* __restrict__ block_tables,
    int block_table_stride,
    int num_kv_blocks,
    int common_prefix_pages) {
    constexpr int kGroupRows = 4;
    const int group_t0 = blockIdx.y * kGroupRows;
    const int g_cnt = (Tt - group_t0 < kGroupRows) ? (Tt - group_t0) : kGroupRows;
    if (g_cnt <= 0) return;

    __shared__ float s_q[kGroupRows][kMaxHeads][128];
    __shared__ float s_w[kGroupRows][kMaxHeads];
    __shared__ int s_scan_len[kGroupRows];
    __shared__ int s_active[kGroupRows];
    __shared__ int s_max_scan_len;
    __shared__ int s_any_active;

    if (threadIdx.x == 0) {
        int base_pos = d_pos ? d_pos[0] : start_pos;
        int max_sl = 0;
        int any_act = 0;
        for (int g = 0; g < g_cnt; ++g) {
            int t = group_t0 + g;
            if (d_slots && d_slots[t] < 0) {
                s_active[g] = 0;
                s_scan_len[g] = 0;
                continue;
            }
            int pos = (d_slots && d_pos) ? d_pos[t] : (base_pos + t);
            int sl = pos + 1;
            int act = (sl > topk) ? 1 : 0;
            s_active[g] = act;
            s_scan_len[g] = sl;
            if (act) {
                any_act = 1;
                if (sl > max_sl) max_sl = sl;
            }
        }
        s_max_scan_len = max_sl;
        s_any_active = any_act;
    }
    __syncthreads();

    if (!s_any_active) return;

    const int total_q = n_heads * 128;
    for (int g = 0; g < g_cnt; ++g) {
        if (!s_active[g]) continue;
        int t = group_t0 + g;
        const uint8_t* q_base = q_fp8 + (int64_t)t * n_heads * 128;
        const float* w_base = w_scaled + (int64_t)t * n_heads;
        for (int idx = threadIdx.x; idx < total_q; idx += blockDim.x) {
            int h = idx >> 7;
            int c = idx & 127;
            s_q[g][h][c] = dsa_fp8_e4m3_to_f32(q_base[idx]);
        }
        if (threadIdx.x < n_heads) {
            s_w[g][threadIdx.x] = w_base[threadIdx.x];
        }
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int max_sl = s_max_scan_len;

    const int32_t* bts[kGroupRows];
    #pragma unroll
    for (int g = 0; g < kGroupRows; ++g) {
        bts[g] = (g < g_cnt && s_active[g])
            ? nc_block_table_for(block_tables, block_table_stride, d_slots, group_t0 + g)
            : nullptr;
    }

    for (int blk = blockIdx.x; blk * 16 < max_sl; blk += gridDim.x) {
        const int page = blk >> 2;
        int32_t shared_phys = -1;
        if (page < common_prefix_pages && page < block_table_stride) {
            bool all_same = true;
            for (int g = 0; g < g_cnt; ++g) {
                if (!s_active[g]) continue;
                int32_t p = bts[g] ? bts[g][page] : -1;
                if (p < 0 || p >= num_kv_blocks) {
                    all_same = false;
                    break;
                }
                if (shared_phys < 0) {
                    shared_phys = p;
                } else if (p != shared_phys) {
                    all_same = false;
                    break;
                }
            }
            if (!all_same) shared_phys = -1;
        }

        const int j_base = blk * 16 + warp;
        if (shared_phys >= 0) {
            const uint8_t* page_base = k_cache + (int64_t)shared_phys * kNemoChonkKvBlockSize * kNemoChonkIndexerRowBytes;
            #pragma unroll
            for (int step = 0; step < 4; ++step) {
                const int j = j_base + step * 4;
                if (j >= max_sl) break;
                const uint8_t* k_row = page_base + (int64_t)(j & 63) * kNemoChonkIndexerRowBytes;
                uint32_t k_pack = *reinterpret_cast<const uint32_t*>(k_row + lane * 4);
                float k0 = dsa_fp8_e4m3_to_f32((uint8_t)(k_pack & 0xFFu));
                float k1 = dsa_fp8_e4m3_to_f32((uint8_t)((k_pack >> 8) & 0xFFu));
                float k2 = dsa_fp8_e4m3_to_f32((uint8_t)((k_pack >> 16) & 0xFFu));
                float k3 = dsa_fp8_e4m3_to_f32((uint8_t)((k_pack >> 24) & 0xFFu));
                float s_k = *reinterpret_cast<const float*>(k_row + 128);

                #pragma unroll
                for (int g = 0; g < kGroupRows; ++g) {
                    if (g >= g_cnt || !s_active[g] || j >= s_scan_len[g]) continue;
                    float total = 0.0f;
                    for (int h = 0; h < n_heads; ++h) {
                        const float* qh = s_q[g][h] + lane * 4;
                        float dot = fmaf(qh[0], k0, fmaf(qh[1], k1, fmaf(qh[2], k2, qh[3] * k3)));
                        float val = dsa_warp_sum(dot) * s_k;
                        if (val > 0.0f) {
                            total = fmaf(s_w[g][h], val, total);
                        }
                    }
                    if (lane == 0) {
                        score_scratch[(int64_t)(group_t0 + g) * max_seq_len + j] = total;
                    }
                }
            }
        } else {
            for (int g = 0; g < g_cnt; ++g) {
                if (!s_active[g]) continue;
                const int sl = s_scan_len[g];
                const int32_t* bt = bts[g];
                #pragma unroll
                for (int step = 0; step < 4; ++step) {
                    const int j = j_base + step * 4;
                    if (j >= sl) break;
                    const uint8_t* k_row = nc_cache_row(k_cache, bt, j, kNemoChonkIndexerRowBytes, block_table_stride, num_kv_blocks);
                    if (!k_row) {
                        if (lane == 0) score_scratch[(int64_t)(group_t0 + g) * max_seq_len + j] = -1e30f;
                        continue;
                    }
                    uint32_t k_pack = *reinterpret_cast<const uint32_t*>(k_row + lane * 4);
                    float k0 = dsa_fp8_e4m3_to_f32((uint8_t)(k_pack & 0xFFu));
                    float k1 = dsa_fp8_e4m3_to_f32((uint8_t)((k_pack >> 8) & 0xFFu));
                    float k2 = dsa_fp8_e4m3_to_f32((uint8_t)((k_pack >> 16) & 0xFFu));
                    float k3 = dsa_fp8_e4m3_to_f32((uint8_t)((k_pack >> 24) & 0xFFu));
                    float s_k = *reinterpret_cast<const float*>(k_row + 128);

                    float total = 0.0f;
                    for (int h = 0; h < n_heads; ++h) {
                        const float* qh = s_q[g][h] + lane * 4;
                        float dot = fmaf(qh[0], k0, fmaf(qh[1], k1, fmaf(qh[2], k2, qh[3] * k3)));
                        float val = dsa_warp_sum(dot) * s_k;
                        if (val > 0.0f) {
                            total = fmaf(s_w[g][h], val, total);
                        }
                    }
                    if (lane == 0) {
                        score_scratch[(int64_t)(group_t0 + g) * max_seq_len + j] = total;
                    }
                }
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
    const int32_t* __restrict__ block_tables,
    int block_table_stride,
    int num_kv_blocks) {
    int t = blockIdx.y;
    if (d_slots && d_slots[t] < 0) return;
    int base_pos = d_pos ? d_pos[0] : start_pos;
    int pos = (d_slots && d_pos) ? d_pos[t] : (base_pos + t);
    int scan_len = pos + 1;
    uint32_t amask = 0u;
    int vis_len = scan_len;
    if (d_tree_ancestor_mask) {
        amask = d_tree_ancestor_mask[t];
        vis_len = base_pos + __popc(amask);
    }
    if (vis_len <= topk) return;

    const int32_t* bt = nc_block_table_for(block_tables, block_table_stride, d_slots, t);
    const uint8_t* base_cache = (block_tables || !d_slots) ? k_cache : k_cache_ptrs[d_slots[t]];
    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < scan_len; j += gridDim.x * blockDim.x) {
    if (d_tree_ancestor_mask && j >= base_pos && (((amask >> (j - base_pos)) & 1u) == 0u)) {
        score_scratch[(int64_t)t * max_seq_len + j] = -1e30f;
        continue;
    }

    const uint8_t* k_row = nc_cache_row(base_cache, bt, j, kNemoChonkIndexerRowBytes, block_table_stride, num_kv_blocks);
    if (!k_row) {
        score_scratch[(int64_t)t * max_seq_len + j] = -1e30f;
        continue;
    }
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
    int pos = (d_slots && d_pos) ? d_pos[t] : (base_pos + t);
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
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    uint8_t* __restrict__ kv_cache,
    int start_pos,
    const int32_t* __restrict__ d_pos,
    int head_dim,
    float amax_floor,
    uint8_t* const* __restrict__ kv_cache_ptrs,
    const int32_t* __restrict__ d_slots,
    const int32_t* __restrict__ block_tables,
    int block_table_stride,
    int num_kv_blocks) {
    int t = blockIdx.x;
    int lane = threadIdx.x;
    if (d_slots && d_slots[t] < 0) return;
    int pos = (d_slots && d_pos) ? d_pos[t] : ((d_pos ? d_pos[0] : start_pos) + t);
    const int32_t* bt = nc_block_table_for(block_tables, block_table_stride, d_slots, t);
    uint8_t* base_cache = (block_tables || !d_slots) ? kv_cache : kv_cache_ptrs[d_slots[t]];

    uint8_t* row = nc_cache_row(base_cache, bt, pos, kNemoChonkKvRowBytes, block_table_stride, num_kv_blocks);
    if (!row) return;
    float* scales = reinterpret_cast<float*>(row + 2 * head_dim);
    constexpr int kGroup = 128;

    for (int part = 0; part < 2; ++part) {
        const __nv_bfloat16* src = (part == 0) ? (k + (int64_t)t * head_dim) : (v + (int64_t)t * head_dim);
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
            amax = dsa_warp_max(amax);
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
    const __nv_bfloat16* __restrict__ q,
    const uint8_t* __restrict__ kv_cache,
    const int32_t* __restrict__ topk_indices,
    __nv_bfloat16* __restrict__ out,
    int n_heads,
    int head_dim,
    int topk,
    float scale,
    uint8_t* const* __restrict__ kv_cache_ptrs,
    const int32_t* __restrict__ d_slots,
    const int32_t* __restrict__ block_tables,
    int block_table_stride,
    int num_kv_blocks) {
    int h = blockIdx.x;
    int t = blockIdx.y;
    int lane = threadIdx.x;
    if (d_slots && d_slots[t] < 0) return;

    const int32_t* bt = nc_block_table_for(block_tables, block_table_stride, d_slots, t);
    const uint8_t* base_cache = (block_tables || !d_slots) ? kv_cache : kv_cache_ptrs[d_slots[t]];
    const __nv_bfloat16* q_row = q + ((int64_t)t * n_heads + h) * head_dim;
    const int32_t* idx_row = topk_indices + (int64_t)t * topk;

    float q_reg[8];
    float acc[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int c = lane + i * 32;
        q_reg[i] = __bfloat162float(q_row[c]);
        acc[i] = 0.0f;
    }

    float m_i = -1e30f;
    float l_i = 0.0f;

    for (int step = 0; step < topk; ++step) {
        int32_t j = idx_row[step];
        if (j < 0) break;
        const uint8_t* row = nc_cache_row(base_cache, bt, j, kNemoChonkKvRowBytes, block_table_stride, num_kv_blocks);
        if (!row) continue;
        const float* scales = reinterpret_cast<const float*>(row + 2 * head_dim);
        float sk0 = scales[0];
        float sk1 = scales[1];
        float sv0 = scales[2];
        float sv1 = scales[3];

        float dot0 = 0.0f;
        float dot1 = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int c = lane + i * 32;
            dot0 = fmaf(q_reg[i], dsa_fp8_e4m3_to_f32(row[c]), dot0);
            dot1 = fmaf(q_reg[i + 4], dsa_fp8_e4m3_to_f32(row[128 + c]), dot1);
        }
        float qk = (dsa_warp_sum(dot0) * sk0 + dsa_warp_sum(dot1) * sk1) * scale;

        float m_new = fmaxf(m_i, qk);
        float alpha = expf(m_i - m_new);
        float p = expf(qk - m_new);
        l_i = l_i * alpha + p;
        m_i = m_new;

        float p_sv0 = p * sv0;
        float p_sv1 = p * sv1;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int c = lane + i * 32;
            acc[i] = acc[i] * alpha + p_sv0 * dsa_fp8_e4m3_to_f32(row[256 + c]);
            acc[i + 4] = acc[i + 4] * alpha + p_sv1 * dsa_fp8_e4m3_to_f32(row[384 + c]);
        }
    }

    float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    __nv_bfloat16* dst = out + ((int64_t)t * n_heads + h) * head_dim;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int c = lane + i * 32;
        dst[c] = __float2bfloat16(acc[i] * inv_l);
    }
}

__global__ void nemochonk_sparse_mqa_attn_prefill_8h_kernel(
    const __nv_bfloat16* __restrict__ q,
    const uint8_t* __restrict__ kv_cache,
    const int32_t* __restrict__ topk_indices,
    __nv_bfloat16* __restrict__ out,
    int n_heads,
    int topk,
    float scale,
    uint8_t* const* __restrict__ kv_cache_ptrs,
    const int32_t* __restrict__ d_slots,
    const int32_t* __restrict__ block_tables,
    int block_table_stride,
    int num_kv_blocks) {
    constexpr int kTileK = 16;
    constexpr int kRowU4 = kNemoChonkKvRowBytes / 16;
    __shared__ alignas(16) uint8_t s_kv[kTileK][kNemoChonkKvRowBytes];
    __shared__ int32_t s_idx[kTileK];

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int h = blockIdx.x * 8 + warp;
    int t = blockIdx.y;
    if (d_slots && d_slots[t] < 0) return;

    const int32_t* bt = nc_block_table_for(block_tables, block_table_stride, d_slots, t);
    const uint8_t* base_cache = (block_tables || !d_slots) ? kv_cache : kv_cache_ptrs[d_slots[t]];
    const __nv_bfloat16* q_row = q + ((int64_t)t * n_heads + h) * 256;
    const int32_t* idx_row = topk_indices + (int64_t)t * topk;

    float q_reg[8];
    float acc[8];
    {
        const __nv_bfloat162* q2_lo = reinterpret_cast<const __nv_bfloat162*>(q_row + lane * 4);
        const __nv_bfloat162* q2_hi = reinterpret_cast<const __nv_bfloat162*>(q_row + 128 + lane * 4);
        float2 a0 = __bfloat1622float2(q2_lo[0]);
        float2 a1 = __bfloat1622float2(q2_lo[1]);
        float2 b0 = __bfloat1622float2(q2_hi[0]);
        float2 b1 = __bfloat1622float2(q2_hi[1]);
        q_reg[0] = a0.x;
        q_reg[1] = a0.y;
        q_reg[2] = a1.x;
        q_reg[3] = a1.y;
        q_reg[4] = b0.x;
        q_reg[5] = b0.y;
        q_reg[6] = b1.x;
        q_reg[7] = b1.y;
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] = 0.0f;
    }

    float m_i = -1e30f;
    float l_i = 0.0f;

    for (int base = 0; base < topk; base += kTileK) {
        int tile_n = topk - base;
        if (tile_n > kTileK) tile_n = kTileK;

        if (tid < kTileK) {
            int idx = (tid < tile_n) ? idx_row[base + tid] : -1;
            if (idx >= 0 && !nc_pos_valid(bt, idx, block_table_stride, num_kv_blocks)) idx = -1;
            s_idx[tid] = idx;
        }
        __syncthreads();

        int valid_n = 0;
        while (valid_n < tile_n && s_idx[valid_n] >= 0) ++valid_n;
        if (valid_n == 0) break;

        int total_u4 = valid_n * kRowU4;
        for (int i = tid; i < total_u4; i += 256) {
            int s = i / kRowU4;
            int u = i - s * kRowU4;
            const uint8_t* src_row = nc_cache_row(base_cache, bt, s_idx[s], kNemoChonkKvRowBytes, block_table_stride, num_kv_blocks);
            reinterpret_cast<uint4*>(s_kv[s])[u] = src_row ? reinterpret_cast<const uint4*>(src_row)[u] : make_uint4(0u, 0u, 0u, 0u);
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
            float qk = (dsa_warp_sum(dot0) * sk0 + dsa_warp_sum(dot1) * sk1) * scale;

            float m_new = fmaxf(m_i, qk);
            float alpha = expf(m_i - m_new);
            float p = expf(qk - m_new);
            l_i = l_i * alpha + p;
            m_i = m_new;

            float p_sv0 = p * sv0;
            float p_sv1 = p * sv1;
            uint32_t v0_pack = *reinterpret_cast<const uint32_t*>(row + 256 + lane * 4);
            uint32_t v1_pack = *reinterpret_cast<const uint32_t*>(row + 384 + lane * 4);
            acc[0] = acc[0] * alpha + p_sv0 * dsa_fp8_e4m3_to_f32((uint8_t)(v0_pack & 0xFFu));
            acc[1] = acc[1] * alpha + p_sv0 * dsa_fp8_e4m3_to_f32((uint8_t)((v0_pack >> 8) & 0xFFu));
            acc[2] = acc[2] * alpha + p_sv0 * dsa_fp8_e4m3_to_f32((uint8_t)((v0_pack >> 16) & 0xFFu));
            acc[3] = acc[3] * alpha + p_sv0 * dsa_fp8_e4m3_to_f32((uint8_t)((v0_pack >> 24) & 0xFFu));
            acc[4] = acc[4] * alpha + p_sv1 * dsa_fp8_e4m3_to_f32((uint8_t)(v1_pack & 0xFFu));
            acc[5] = acc[5] * alpha + p_sv1 * dsa_fp8_e4m3_to_f32((uint8_t)((v1_pack >> 8) & 0xFFu));
            acc[6] = acc[6] * alpha + p_sv1 * dsa_fp8_e4m3_to_f32((uint8_t)((v1_pack >> 16) & 0xFFu));
            acc[7] = acc[7] * alpha + p_sv1 * dsa_fp8_e4m3_to_f32((uint8_t)((v1_pack >> 24) & 0xFFu));
        }
        __syncthreads();
        if (valid_n < tile_n) break;
    }

    float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    __nv_bfloat16* dst = out + ((int64_t)t * n_heads + h) * 256;
    __nv_bfloat162* dst2_lo = reinterpret_cast<__nv_bfloat162*>(dst + lane * 4);
    __nv_bfloat162* dst2_hi = reinterpret_cast<__nv_bfloat162*>(dst + 128 + lane * 4);
    dst2_lo[0] = __floats2bfloat162_rn(acc[0] * inv_l, acc[1] * inv_l);
    dst2_lo[1] = __floats2bfloat162_rn(acc[2] * inv_l, acc[3] * inv_l);
    dst2_hi[0] = __floats2bfloat162_rn(acc[4] * inv_l, acc[5] * inv_l);
    dst2_hi[1] = __floats2bfloat162_rn(acc[6] * inv_l, acc[7] * inv_l);
}

__global__ void nemochonk_wavefit_plan_kernel(
    const int32_t* __restrict__ d_positions,
    const int32_t* __restrict__ d_slots,
    int T,
    int topk,
    int sm_count,
    int cta_heads,
    int max_splits,
    int wave_fill_budget,
    WaveFitPlan* __restrict__ d_plan) {
    __shared__ int32_t sm_kv_lens[kWaveFitMaxBatch];
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    const int clamped_t = (T > kWaveFitMaxBatch) ? kWaveFitMaxBatch : T;
    for (int b = 0; b < clamped_t; ++b) {
        if (d_slots && d_slots[b] < 0) {
            sm_kv_lens[b] = 0;
        } else {
            sm_kv_lens[b] = wavefit_effective_kv_len(d_positions[b], topk);
        }
    }
    WaveFitConfig cfg{};
    cfg.sm_count = sm_count;
    cfg.n_heads = cta_heads;
    cfg.batch_size = clamped_t;
    cfg.max_splits = max_splits;
    cfg.wave_fill_budget = wave_fill_budget;
    wavefit_plan_splits(cfg, sm_kv_lens, *d_plan);
}

__global__ void nemochonk_sparse_mqa_attn_8h_splitk_kernel(
    const __nv_bfloat16* __restrict__ q,
    const uint8_t* __restrict__ kv_cache,
    const int32_t* __restrict__ topk_indices,
    float* __restrict__ part_out,
    float* __restrict__ part_ml,
    int n_heads,
    int topk,
    int n_splits,
    float scale,
    uint8_t* const* __restrict__ kv_cache_ptrs,
    const int32_t* __restrict__ d_slots,
    const int32_t* __restrict__ block_tables,
    int block_table_stride,
    int num_kv_blocks,
    const WaveFitPlan* __restrict__ d_plan = nullptr) {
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
    int k_start = 0;
    int k_end = 0;
    int64_t slot_idx = 0;
    if (d_plan != nullptr) {
        sp = blockIdx.y;
        if (sp >= d_plan->total_splits) return;
        t = d_plan->split_seq[sp];
        k_start = d_plan->split_k_start[sp];
        k_end = d_plan->split_k_end[sp];
        if (k_end > topk) k_end = topk;
        slot_idx = (int64_t)sp * n_heads + h;
    } else {
        int chunk = (topk + n_splits - 1) / n_splits;
        k_start = sp * chunk;
        k_end = k_start + chunk;
        if (k_end > topk) k_end = topk;
        slot_idx = ((int64_t)t * n_heads + h) * n_splits + sp;
    }
    if ((d_slots && d_slots[t] < 0) || k_start >= k_end) {
        if (lane == 0) {
            part_ml[slot_idx * 2 + 0] = -1e30f;
            part_ml[slot_idx * 2 + 1] = 0.0f;
        }
        return;
    }

    const int32_t* bt = nc_block_table_for(block_tables, block_table_stride, d_slots, t);
    const uint8_t* base_cache = (block_tables || !d_slots) ? kv_cache : kv_cache_ptrs[d_slots[t]];
    const __nv_bfloat16* q_row = q + ((int64_t)t * n_heads + h) * 256;
    const int32_t* idx_row = topk_indices + (int64_t)t * topk;

    float q_reg[8];
    float acc[8];
    {
        const __nv_bfloat162* q2_lo = reinterpret_cast<const __nv_bfloat162*>(q_row + lane * 4);
        const __nv_bfloat162* q2_hi = reinterpret_cast<const __nv_bfloat162*>(q_row + 128 + lane * 4);
        float2 a0 = __bfloat1622float2(q2_lo[0]);
        float2 a1 = __bfloat1622float2(q2_lo[1]);
        float2 b0 = __bfloat1622float2(q2_hi[0]);
        float2 b1 = __bfloat1622float2(q2_hi[1]);
        q_reg[0] = a0.x;
        q_reg[1] = a0.y;
        q_reg[2] = a1.x;
        q_reg[3] = a1.y;
        q_reg[4] = b0.x;
        q_reg[5] = b0.y;
        q_reg[6] = b1.x;
        q_reg[7] = b1.y;
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] = 0.0f;
    }

    float m_i = -1e30f;
    float l_i = 0.0f;

    for (int base = k_start; base < k_end; base += kTileK) {
        int tile_n = k_end - base;
        if (tile_n > kTileK) tile_n = kTileK;

        if (tid < kTileK) {
            int idx = (tid < tile_n) ? idx_row[base + tid] : -1;
            if (idx >= 0 && !nc_pos_valid(bt, idx, block_table_stride, num_kv_blocks)) idx = -1;
            s_idx[tid] = idx;
        }
        __syncthreads();

        int valid_n = 0;
        while (valid_n < tile_n && s_idx[valid_n] >= 0) ++valid_n;
        if (valid_n == 0) break;

        int total_u4 = valid_n * kRowU4;
        for (int i = tid; i < total_u4; i += 256) {
            int s = i / kRowU4;
            int u = i - s * kRowU4;
            const uint8_t* src_row = nc_cache_row(base_cache, bt, s_idx[s], kNemoChonkKvRowBytes, block_table_stride, num_kv_blocks);
            reinterpret_cast<uint4*>(s_kv[s])[u] = src_row ? reinterpret_cast<const uint4*>(src_row)[u] : make_uint4(0u, 0u, 0u, 0u);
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
            float qk = (dsa_warp_sum(dot0) * sk0 + dsa_warp_sum(dot1) * sk1) * scale;

            float m_new = fmaxf(m_i, qk);
            float alpha = expf(m_i - m_new);
            float p = expf(qk - m_new);
            l_i = l_i * alpha + p;
            m_i = m_new;

            float p_sv0 = p * sv0;
            float p_sv1 = p * sv1;
            uint32_t v0_pack = *reinterpret_cast<const uint32_t*>(row + 256 + lane * 4);
            uint32_t v1_pack = *reinterpret_cast<const uint32_t*>(row + 384 + lane * 4);
            acc[0] = acc[0] * alpha + p_sv0 * dsa_fp8_e4m3_to_f32((uint8_t)(v0_pack & 0xFFu));
            acc[1] = acc[1] * alpha + p_sv0 * dsa_fp8_e4m3_to_f32((uint8_t)((v0_pack >> 8) & 0xFFu));
            acc[2] = acc[2] * alpha + p_sv0 * dsa_fp8_e4m3_to_f32((uint8_t)((v0_pack >> 16) & 0xFFu));
            acc[3] = acc[3] * alpha + p_sv0 * dsa_fp8_e4m3_to_f32((uint8_t)((v0_pack >> 24) & 0xFFu));
            acc[4] = acc[4] * alpha + p_sv1 * dsa_fp8_e4m3_to_f32((uint8_t)(v1_pack & 0xFFu));
            acc[5] = acc[5] * alpha + p_sv1 * dsa_fp8_e4m3_to_f32((uint8_t)((v1_pack >> 8) & 0xFFu));
            acc[6] = acc[6] * alpha + p_sv1 * dsa_fp8_e4m3_to_f32((uint8_t)((v1_pack >> 16) & 0xFFu));
            acc[7] = acc[7] * alpha + p_sv1 * dsa_fp8_e4m3_to_f32((uint8_t)((v1_pack >> 24) & 0xFFu));
        }
        __syncthreads();
        if (valid_n < tile_n) break;
    }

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
    __nv_bfloat16* __restrict__ out,
    int n_heads,
    int n_splits,
    const WaveFitPlan* __restrict__ d_plan = nullptr) {
    int h = blockIdx.x;
    int t = blockIdx.y;
    int lane = threadIdx.x;

    float m_max = -1e30f;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float l_tot = 0.0f;
    if (d_plan != nullptr) {
        int off = d_plan->seq_split_offset[t];
        int cnt = d_plan->seq_split_count[t];
        for (int s = 0; s < cnt; ++s) {
            int64_t idx = (int64_t)(off + s) * n_heads + h;
            float l_sp = part_ml[idx * 2 + 1];
            if (l_sp > 0.0f) {
                float m_sp = part_ml[idx * 2 + 0];
                if (m_sp > m_max) m_max = m_sp;
            }
        }
        for (int s = 0; s < cnt; ++s) {
            int64_t idx = (int64_t)(off + s) * n_heads + h;
            float l_sp = part_ml[idx * 2 + 1];
            if (l_sp <= 0.0f) continue;
            float m_sp = part_ml[idx * 2 + 0];
            float w = expf(m_sp - m_max);
            l_tot += l_sp * w;
            const float* p_src = part_out + idx * 256;
            acc[0] = fmaf(p_src[lane * 4 + 0], w, acc[0]);
            acc[1] = fmaf(p_src[lane * 4 + 1], w, acc[1]);
            acc[2] = fmaf(p_src[lane * 4 + 2], w, acc[2]);
            acc[3] = fmaf(p_src[lane * 4 + 3], w, acc[3]);
            acc[4] = fmaf(p_src[128 + lane * 4 + 0], w, acc[4]);
            acc[5] = fmaf(p_src[128 + lane * 4 + 1], w, acc[5]);
            acc[6] = fmaf(p_src[128 + lane * 4 + 2], w, acc[6]);
            acc[7] = fmaf(p_src[128 + lane * 4 + 3], w, acc[7]);
        }
    } else {
        int64_t base_slot = ((int64_t)t * n_heads + h) * n_splits;
        for (int sp = 0; sp < n_splits; ++sp) {
            float l_sp = part_ml[(base_slot + sp) * 2 + 1];
            if (l_sp > 0.0f) {
                float m_sp = part_ml[(base_slot + sp) * 2 + 0];
                if (m_sp > m_max) m_max = m_sp;
            }
        }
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
    }

    float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    __nv_bfloat16* dst = out + ((int64_t)t * n_heads + h) * 256;
    __nv_bfloat162* dst2_lo = reinterpret_cast<__nv_bfloat162*>(dst + lane * 4);
    __nv_bfloat162* dst2_hi = reinterpret_cast<__nv_bfloat162*>(dst + 128 + lane * 4);
    dst2_lo[0] = __floats2bfloat162_rn(acc[0] * inv_l, acc[1] * inv_l);
    dst2_lo[1] = __floats2bfloat162_rn(acc[2] * inv_l, acc[3] * inv_l);
    dst2_hi[0] = __floats2bfloat162_rn(acc[4] * inv_l, acc[5] * inv_l);
    dst2_hi[1] = __floats2bfloat162_rn(acc[6] * inv_l, acc[7] * inv_l);
}

__global__ void nemochonk_causal_softmax_f32_to_bf16_kernel(
    const float* __restrict__ scores,
    __nv_bfloat16* __restrict__ probs,
    int T,
    int n_heads,
    float scale) {
    int row_idx = blockIdx.x;
    int t = row_idx / n_heads;
    int valid = t + 1;
    const float* s_row = scores + (int64_t)row_idx * T;
    __nv_bfloat16* p_row = probs + (int64_t)row_idx * T;

    __shared__ float smem[8];
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;

    float local_m = -1e30f;
    for (int j = tid; j < valid; j += blockDim.x) {
        float v = s_row[j] * scale;
        if (v > local_m) local_m = v;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_m = fmaxf(local_m, __shfl_xor_sync(0xffffffffu, local_m, off));
    }
    if (lane == 0) smem[warp] = local_m;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? smem[lane] : -1e30f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
        }
        if (lane == 0) smem[0] = v;
    }
    __syncthreads();
    float m_max = smem[0];
    __syncthreads();

    float local_l = 0.0f;
    for (int j = tid; j < valid; j += blockDim.x) {
        local_l += expf(s_row[j] * scale - m_max);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_l += __shfl_xor_sync(0xffffffffu, local_l, off);
    }
    if (lane == 0) smem[warp] = local_l;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? smem[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            v += __shfl_xor_sync(0xffffffffu, v, off);
        }
        if (lane == 0) smem[0] = v;
    }
    __syncthreads();
    float inv_l = (smem[0] > 0.0f) ? (1.0f / smem[0]) : 0.0f;

    __nv_bfloat16 zero_bf16 = __float2bfloat16(0.0f);
    for (int j = tid; j < T; j += blockDim.x) {
        if (j < valid) {
            p_row[j] = __float2bfloat16(expf(s_row[j] * scale - m_max) * inv_l);
        } else {
            p_row[j] = zero_bf16;
        }
    }
}

} // namespace

void launch_nemochonk_layernorm_bf16(
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    const __nv_bfloat16* b,
    __nv_bfloat16* y,
    int T,
    int dim,
    float eps,
    cudaStream_t stream) {
    nemochonk_layernorm_bf16_kernel<<<T, 256, 0, stream>>>(x, w, b, y, dim, eps);
}

void launch_nemochonk_indexer_q_quant_scale(
    const __nv_bfloat16* q,
    const __nv_bfloat16* weights,
    uint8_t* q_fp8,
    float* w_scaled,
    int T,
    int n_heads,
    int head_dim,
    float weights_scale,
    float amax_floor,
    cudaStream_t stream) {
    dim3 grid(T, n_heads);
    nemochonk_indexer_q_quant_scale_kernel<<<grid, 32, 0, stream>>>(
        q, weights, q_fp8, w_scaled, n_heads, head_dim, weights_scale, amax_floor);
}

void launch_nemochonk_indexer_k_norm_cache_write(
    const __nv_bfloat16* k,
    const __nv_bfloat16* k_norm_w,
    const __nv_bfloat16* k_norm_b,
    uint8_t* k_cache,
    int T,
    int start_pos,
    const int32_t* d_pos,
    int head_dim,
    float eps,
    float amax_floor,
    cudaStream_t stream,
    uint8_t* const* k_cache_ptrs,
    const int32_t* d_slots,
    const int32_t* block_tables,
    int block_table_stride,
    int num_kv_blocks) {
    nc_check_block_table_args(block_tables, num_kv_blocks);
    nemochonk_indexer_k_norm_cache_write_kernel<<<T, 32, 0, stream>>>(
        k, k_norm_w, k_norm_b, k_cache, start_pos, d_pos, head_dim, eps, amax_floor, k_cache_ptrs, d_slots,
        block_tables, block_table_stride, num_kv_blocks);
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
    int score_rows,
    cudaStream_t stream,
    uint8_t* const* k_cache_ptrs,
    const int32_t* d_slots,
    const uint32_t* d_tree_ancestor_mask,
    const int32_t* block_tables,
    int block_table_stride,
    int num_kv_blocks,
    int common_prefix_pages) {
    nc_check_block_table_args(block_tables, num_kv_blocks);
    // d_pos is per-row only when d_slots is also per-row (batched decode/packed verify);
    // otherwise it is a single broadcast position (verify/tree) and cannot be tiled.
    if (d_pos && !d_slots && score_rows > 0 && T > score_rows) {
        throw std::runtime_error("nemochonk DSA: broadcast-position calls need score_rows >= T");
    }
    const int rows = (score_rows > 0 && (!d_pos || d_slots)) ? score_rows : T;
    const int kMaxIndexerScoreBlocks = 1024;
    for (int t0 = 0; t0 < T; t0 += rows) {
        const int Tt = (T - t0 < rows) ? (T - t0) : rows;
        const uint8_t* q_t = q_fp8 + (size_t)t0 * (size_t)n_heads * (size_t)head_dim;
        const float* w_t = w_scaled + (size_t)t0 * (size_t)n_heads;
        int32_t* topk_t = topk_indices + (size_t)t0 * (size_t)topk;
        const int32_t* pos_t = d_pos ? (d_pos + t0) : nullptr;
        const int32_t* slots_t = d_slots ? (d_slots + t0) : nullptr;
        const uint32_t* mask_t = d_tree_ancestor_mask ? (d_tree_ancestor_mask + t0) : nullptr;
        const int start_t = d_pos ? start_pos : (start_pos + t0);
        int max_pos = (pos_t || slots_t) ? max_seq_len : (start_t + Tt);
        if (max_pos > topk) {
            if (head_dim == 128 && n_heads > 0 && n_heads <= 16) {
                int gx = (max_pos + 31) / 32;
                if (gx > kMaxIndexerScoreBlocks) gx = kMaxIndexerScoreBlocks;
                if (Tt >= 2 && block_tables != nullptr && common_prefix_pages >= 8 && mask_t == nullptr) {
                    int gx_grp = (max_pos + 15) / 16;
                    if (gx_grp > kMaxIndexerScoreBlocks) gx_grp = kMaxIndexerScoreBlocks;
                    dim3 score_grid(gx_grp, (Tt + 3) / 4);
                    if (n_heads <= 4) {
                        nemochonk_indexer_score_grouped_warp_kernel<4><<<score_grid, 128, 0, stream>>>(
                            q_t, w_t, k_cache, score_scratch, Tt, start_t, pos_t, n_heads, topk, max_seq_len,
                            slots_t, block_tables, block_table_stride, num_kv_blocks, common_prefix_pages);
                    } else {
                        nemochonk_indexer_score_grouped_warp_kernel<16><<<score_grid, 128, 0, stream>>>(
                            q_t, w_t, k_cache, score_scratch, Tt, start_t, pos_t, n_heads, topk, max_seq_len,
                            slots_t, block_tables, block_table_stride, num_kv_blocks, common_prefix_pages);
                    }
                } else {
                    dim3 score_grid(gx, Tt);
                    nemochonk_indexer_score_warp_kernel<<<score_grid, 128, 0, stream>>>(
                        q_t, w_t, k_cache, score_scratch, start_t, pos_t, n_heads, topk, max_seq_len,
                        k_cache_ptrs, slots_t, mask_t, block_tables, block_table_stride, num_kv_blocks);
                }
            } else {
                int gx = (max_pos + 127) / 128;
                if (gx > kMaxIndexerScoreBlocks) gx = kMaxIndexerScoreBlocks;
                dim3 score_grid(gx, Tt);
                nemochonk_indexer_score_kernel<<<score_grid, 128, 0, stream>>>(
                    q_t, w_t, k_cache, score_scratch, start_t, pos_t, n_heads, head_dim, topk, max_seq_len,
                    k_cache_ptrs, slots_t, mask_t, block_tables, block_table_stride, num_kv_blocks);
            }
        }
        nemochonk_indexer_select_topk_kernel<<<Tt, 256, 0, stream>>>(
            score_scratch, topk_t, start_t, pos_t, topk, max_seq_len, slots_t, mask_t);
    }
}

void launch_nemochonk_kv_fp8_cache_write(
    const __nv_bfloat16* k,
    const __nv_bfloat16* v,
    uint8_t* kv_cache,
    int T,
    int start_pos,
    const int32_t* d_pos,
    int head_dim,
    float amax_floor,
    cudaStream_t stream,
    uint8_t* const* kv_cache_ptrs,
    const int32_t* d_slots,
    const int32_t* block_tables,
    int block_table_stride,
    int num_kv_blocks) {
    nc_check_block_table_args(block_tables, num_kv_blocks);
    nemochonk_kv_fp8_cache_write_kernel<<<T, 32, 0, stream>>>(
        k, v, kv_cache, start_pos, d_pos, head_dim, amax_floor, kv_cache_ptrs, d_slots,
        block_tables, block_table_stride, num_kv_blocks);
}

void launch_nemochonk_sparse_mqa_attn(
    const __nv_bfloat16* q,
    const uint8_t* kv_cache,
    const int32_t* topk_indices,
    __nv_bfloat16* out,
    int T,
    int n_heads,
    int head_dim,
    int topk,
    float scale,
    cudaStream_t stream,
    uint8_t* const* kv_cache_ptrs,
    const int32_t* d_slots,
    float* d_splitk_out,
    float* d_splitk_ml,
    int max_splitk_t,
    const int32_t* block_tables,
    int block_table_stride,
    int num_kv_blocks,
    const int32_t* d_positions) {
    nc_check_block_table_args(block_tables, num_kv_blocks);
    if (head_dim == 256 && (n_heads & 7) == 0) {
        if (T >= 2 && T <= kWaveFitMaxBatch && d_positions != nullptr && topk >= 256 &&
            d_splitk_out && d_splitk_ml && max_splitk_t > 0) {
            constexpr int kSplits = 8;
            const size_t total_slots = (size_t)max_splitk_t * (size_t)kSplits;
            const size_t plan_slots = wavefit_plan_o_slots(n_heads, 256);
            if (plan_slots > 0 && total_slots > plan_slots + (size_t)T) {
                int dev = 0;
                cudaGetDevice(&dev);
                int sm_count = 48;
                if (cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || sm_count <= 0) {
                    sm_count = 48;
                }
                const int usable_slots = (int)std::min<size_t>(total_slots - plan_slots, (size_t)kWaveFitMaxTotalSplits);
                const int cta_heads = n_heads >> 3;
                const int wave_fill_budget = 4;
                const int grid_splits = wavefit_split_budget(sm_count, cta_heads, T, usable_slots, wave_fill_budget);
                if (grid_splits > T) {
                    WaveFitPlan* d_plan = reinterpret_cast<WaveFitPlan*>(d_splitk_out);
                    float* partial_out = d_splitk_out + plan_slots * (size_t)n_heads * 256u;
                    nemochonk_wavefit_plan_kernel<<<1, 1, 0, stream>>>(
                        d_positions, d_slots, T, topk, sm_count, cta_heads, usable_slots, wave_fill_budget, d_plan);
                    dim3 grid(cta_heads, grid_splits, 1);
                    nemochonk_sparse_mqa_attn_8h_splitk_kernel<<<grid, 256, 0, stream>>>(
                        q, kv_cache, topk_indices, partial_out, d_splitk_ml,
                        n_heads, topk, grid_splits, scale, kv_cache_ptrs, d_slots,
                        block_tables, block_table_stride, num_kv_blocks, d_plan);
                    dim3 red_grid(n_heads, T);
                    nemochonk_sparse_mqa_attn_splitk_reduce_kernel<<<red_grid, 32, 0, stream>>>(
                        partial_out, d_splitk_ml, out, n_heads, grid_splits, d_plan);
                    return;
                }
            }
        }
        if (T < 8 && T <= max_splitk_t && topk >= 256 && d_splitk_out && d_splitk_ml) {
            constexpr int kSplits = 8;
            dim3 grid(n_heads >> 3, T, kSplits);
            nemochonk_sparse_mqa_attn_8h_splitk_kernel<<<grid, 256, 0, stream>>>(
                q, kv_cache, topk_indices, d_splitk_out, d_splitk_ml,
                n_heads, topk, kSplits, scale, kv_cache_ptrs, d_slots,
                block_tables, block_table_stride, num_kv_blocks, nullptr);
            dim3 red_grid(n_heads, T);
            nemochonk_sparse_mqa_attn_splitk_reduce_kernel<<<red_grid, 32, 0, stream>>>(
                d_splitk_out, d_splitk_ml, out, n_heads, kSplits, nullptr);
            return;
        }
        dim3 grid(n_heads >> 3, T);
        nemochonk_sparse_mqa_attn_prefill_8h_kernel<<<grid, 256, 0, stream>>>(
            q, kv_cache, topk_indices, out, n_heads, topk, scale, kv_cache_ptrs, d_slots,
            block_tables, block_table_stride, num_kv_blocks);
        return;
    }
    dim3 grid(n_heads, T);
    nemochonk_sparse_mqa_attn_kernel<<<grid, 32, 0, stream>>>(
        q, kv_cache, topk_indices, out, n_heads, head_dim, topk, scale, kv_cache_ptrs, d_slots,
        block_tables, block_table_stride, num_kv_blocks);
}

void launch_nemochonk_causal_softmax_f32_to_bf16(
    const float* scores,
    __nv_bfloat16* probs,
    int T,
    int n_heads,
    float scale,
    cudaStream_t stream) {
    nemochonk_causal_softmax_f32_to_bf16_kernel<<<T * n_heads, 256, 0, stream>>>(
        scores, probs, T, n_heads, scale);
}

} // namespace ink
