#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace ink {
namespace cuda_ds_vision {

__global__ void ds_vision_add_bias_kernel(
    float* __restrict__ x,
    const float* __restrict__ bias,
    int M, int N)
{
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)M * N;
    if (idx >= total || !bias) return;
    int n = (int)(idx % N);
    x[idx] += bias[n];
}

__global__ void ds_vision_add_bias_residual_kernel(
    float* __restrict__ hidden,
    const float* __restrict__ proj,
    const float* __restrict__ bias,
    int M, int D)
{
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)M * D;
    if (idx >= total) return;
    int d = (int)(idx % D);
    float b = bias ? bias[d] : 0.0f;
    hidden[idx] += proj[idx] + b;
}

__global__ void ds_vision_rmsnorm_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out,
    int M, int D, float eps)
{
    int row = blockIdx.x;
    if (row >= M) return;
    const float* xr = x + (int64_t)row * D;
    float* yr = out + (int64_t)row * D;

    float sum_sq = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = xr[d];
        sum_sq += v * v;
    }
    __shared__ float sm[32];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum_sq += __shfl_down_sync(0xffffffff, sum_sq, off);
    }
    if (lane == 0) sm[wid] = sum_sq;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < (blockDim.x >> 5)) ? sm[lane] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_down_sync(0xffffffff, v, off);
        }
        if (lane == 0) sm[0] = rsqrtf(v / (float)D + eps);
    }
    __syncthreads();
    float inv = sm[0];
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        yr[d] = xr[d] * inv * w[d];
    }
}

__global__ void ds_vision_split_qkv_add_bias_kernel(
    const float* __restrict__ qkv,
    const float* __restrict__ bias,
    float* __restrict__ Q,
    float* __restrict__ K,
    float* __restrict__ V,
    int S, int D)
{
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)S * D;
    if (idx >= total) return;
    int s = (int)(idx / D);
    int d = (int)(idx - (int64_t)s * D);
    const float* src = qkv + (int64_t)s * (3 * D);
    float bq = bias ? bias[d] : 0.0f;
    float bk = bias ? bias[D + d] : 0.0f;
    float bv = bias ? bias[2 * D + d] : 0.0f;
    Q[idx] = src[d] + bq;
    K[idx] = src[D + d] + bk;
    V[idx] = src[2 * D + d] + bv;
}

__global__ void ds_vision_2d_rope_kernel(
    float* __restrict__ Q,
    float* __restrict__ K,
    int n_vit_h, int n_vit_w,
    int n_heads, int head_dim, float rope_theta)
{
    int s = blockIdx.y;
    int h = blockIdx.x;
    int i = threadIdx.x;
    int half = head_dim >> 1;
    int S = n_vit_h * n_vit_w;
    if (s >= S || h >= n_heads || i >= half) return;

    int py = s / n_vit_w;
    int px = s - py * n_vit_w;
    int quarter = half >> 1;
    bool is_w = (i >= quarter);
    int f_idx = is_w ? (i - quarter) : i;
    float pos = is_w ? (float)px : (float)py;
    float inv_freq = exp2f(-log2f(rope_theta) * (float)(2 * f_idx) / (float)half);
    float ang = pos * inv_freq;
    float sin_v, cos_v;
    sincosf(ang, &sin_v, &cos_v);

    int D = n_heads * head_dim;
    int64_t base = (int64_t)s * D + h * head_dim;
    float q1 = Q[base + i];
    float q2 = Q[base + i + half];
    Q[base + i] = q1 * cos_v - q2 * sin_v;
    Q[base + i + half] = q2 * cos_v + q1 * sin_v;

    float k1 = K[base + i];
    float k2 = K[base + i + half];
    K[base + i] = k1 * cos_v - k2 * sin_v;
    K[base + i + half] = k2 * cos_v + k1 * sin_v;
}

__global__ void ds_vision_bidir_attn_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ out,
    int S, int n_heads, int head_dim)
{
    int h = blockIdx.x;
    int qi = blockIdx.y;
    int d = threadIdx.x;
    if (h >= n_heads || qi >= S || d >= head_dim) return;

    int D = n_heads * head_dim;
    float qv = Q[(int64_t)qi * D + h * head_dim + d];
    float scale = rsqrtf((float)head_dim);
    float m_val = -1e30f;
    float l_val = 0.0f;
    float acc = 0.0f;

    __shared__ float sm_w[8];
    int lane = d & 31;
    int wid = d >> 5;
    int n_warps = (head_dim + 31) >> 5;

    for (int ki = 0; ki < S; ++ki) {
        float kv = K[(int64_t)ki * D + h * head_dim + d];
        float prod = qv * kv;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            prod += __shfl_xor_sync(0xffffffff, prod, off);
        }
        if (lane == 0) sm_w[wid] = prod;
        __syncthreads();
        float dot = 0.0f;
        for (int w = 0; w < n_warps; ++w) dot += sm_w[w];
        dot *= scale;
        float m_new = fmaxf(m_val, dot);
        float alpha = expf(m_val - m_new);
        float p = expf(dot - m_new);
        float vv = V[(int64_t)ki * D + h * head_dim + d];
        acc = acc * alpha + p * vv;
        l_val = l_val * alpha + p;
        m_val = m_new;
        __syncthreads();
    }
    out[(int64_t)qi * D + h * head_dim + d] = acc / l_val;
}

__global__ void ds_vision_bidir_attn_tiled_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ out,
    int S, int n_heads, int head_dim)
{
    constexpr int kQueryTile = 64;
    constexpr int kKeyTile = 64;
    constexpr int kHeadDim = 64;
    constexpr int kQueriesPerWarp = 8;
    if (head_dim != kHeadDim) return;

    const int h = blockIdx.x;
    if (h >= n_heads) return;
    const int lane = (int)(threadIdx.x & 31u);
    const int warp = (int)(threadIdx.x >> 5);
    const bool active_warp = warp < (kQueryTile / kQueriesPerWarp);

    const int D = n_heads * head_dim;
    const int q_base = (int)blockIdx.y * kQueryTile + warp * kQueriesPerWarp;
    const int h_off = h * kHeadDim;

    __shared__ float sK[kKeyTile * kHeadDim];
    __shared__ float sV[kKeyTile * kHeadDim];

    float q0[kQueriesPerWarp], q1[kQueriesPerWarp];
    float acc0[kQueriesPerWarp], acc1[kQueriesPerWarp];
    float m[kQueriesPerWarp], l[kQueriesPerWarp];
    #pragma unroll
    for (int r = 0; r < kQueriesPerWarp; ++r) {
        const int qi = q_base + r;
        q0[r] = 0.0f;
        q1[r] = 0.0f;
        if (active_warp && qi < S) {
            const float* qp = Q + (int64_t)qi * D + h_off;
            q0[r] = qp[lane];
            q1[r] = qp[lane + 32];
        }
        acc0[r] = 0.0f;
        acc1[r] = 0.0f;
        m[r] = -1e30f;
        l[r] = 0.0f;
    }

    const float scale = rsqrtf((float)kHeadDim);
    for (int kt = 0; kt < S; kt += kKeyTile) {
        int rows = S - kt;
        if (rows > kKeyTile) rows = kKeyTile;
        constexpr int kVecsPerRow = kHeadDim / 4;
        const int tile_vecs = rows * kVecsPerRow;
        for (int idx = (int)threadIdx.x; idx < tile_vecs; idx += (int)blockDim.x) {
            const int r = idx / kVecsPerRow;
            const int d = (idx % kVecsPerRow) * 4;
            const int64_t src = (int64_t)(kt + r) * D + h_off + d;
            const float4 kv = *reinterpret_cast<const float4*>(K + src);
            const float4 vv = *reinterpret_cast<const float4*>(V + src);
            const int dst = r * kHeadDim + d;
            sK[dst] = kv.x;
            sK[dst + 1] = kv.y;
            sK[dst + 2] = kv.z;
            sK[dst + 3] = kv.w;
            sV[dst] = vv.x;
            sV[dst + 1] = vv.y;
            sV[dst + 2] = vv.z;
            sV[dst + 3] = vv.w;
        }
        __syncthreads();

        for (int j = 0; j < rows; ++j) {
            const int jk = j * kHeadDim;
            const float k0 = sK[jk + lane];
            const float k1 = sK[jk + lane + 32];
            const float v0 = sV[jk + lane];
            const float v1 = sV[jk + lane + 32];
            #pragma unroll
            for (int r = 0; r < kQueriesPerWarp; ++r) {
                if (!active_warp || q_base + r >= S) continue;
                float dot = q0[r] * k0 + q1[r] * k1;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    dot += __shfl_xor_sync(0xffffffffu, dot, off);
                }
                dot *= scale;
                const float m_new = fmaxf(m[r], dot);
                const float alpha = __expf(m[r] - m_new);
                const float p = __expf(dot - m_new);
                acc0[r] = acc0[r] * alpha + p * v0;
                acc1[r] = acc1[r] * alpha + p * v1;
                l[r] = l[r] * alpha + p;
                m[r] = m_new;
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < kQueriesPerWarp; ++r) {
        const int qi = q_base + r;
        if (active_warp && qi < S) {
            const float inv = 1.0f / l[r];
            float* op = out + (int64_t)qi * D + h_off;
            op[lane] = acc0[r] * inv;
            op[lane + 32] = acc1[r] * inv;
        }
    }
}

__device__ __forceinline__ uint16_t ds_vis_f32_to_bf16_bits(float v) {
    __nv_bfloat16 b = __float2bfloat16(v);
    return *reinterpret_cast<const uint16_t*>(&b);
}

__device__ __forceinline__ uint32_t ds_vis_pack_bf16x2(uint16_t lo, uint16_t hi) {
    return (uint32_t)lo | ((uint32_t)hi << 16);
}

__device__ __forceinline__ void ds_vis_mma_m16n8k16_bf16(
    float* d, const uint32_t* a, uint32_t b0, uint32_t b1)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void)d; (void)a; (void)b0; (void)b1;
#endif
}

__global__ __launch_bounds__(128, 4) void ds_vision_bidir_attn_mma_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ out,
    int S, int n_heads, int head_dim)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int kQueryTile = 64;
    constexpr int kKeyTile = 64;
    constexpr int kHeadDim = 64;
    constexpr int kPadStride = 72;
    if (head_dim != kHeadDim) return;

    const int h = (int)blockIdx.x;
    if (h >= n_heads) return;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int t4 = lane & 3;

    const int D = n_heads * kHeadDim;
    const int h_off = h * kHeadDim;
    const int q_base = (int)blockIdx.y * kQueryTile + warp * 16;
    const int row_lo = q_base + gid;
    const int row_hi = q_base + gid + 8;

    const float scale = rsqrtf((float)kHeadDim);
    uint32_t q_frag[4][4];
    #pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
        const int k0 = kb * 16 + t4 * 2;
        const int k1 = k0 + 8;
        if (row_lo < S) {
            const float* qp = Q + (int64_t)row_lo * D + h_off;
            q_frag[kb][0] = ds_vis_pack_bf16x2(ds_vis_f32_to_bf16_bits(qp[k0] * scale),
                                               ds_vis_f32_to_bf16_bits(qp[k0 + 1] * scale));
            q_frag[kb][2] = ds_vis_pack_bf16x2(ds_vis_f32_to_bf16_bits(qp[k1] * scale),
                                               ds_vis_f32_to_bf16_bits(qp[k1 + 1] * scale));
        } else {
            q_frag[kb][0] = 0u;
            q_frag[kb][2] = 0u;
        }
        if (row_hi < S) {
            const float* qp = Q + (int64_t)row_hi * D + h_off;
            q_frag[kb][1] = ds_vis_pack_bf16x2(ds_vis_f32_to_bf16_bits(qp[k0] * scale),
                                               ds_vis_f32_to_bf16_bits(qp[k0 + 1] * scale));
            q_frag[kb][3] = ds_vis_pack_bf16x2(ds_vis_f32_to_bf16_bits(qp[k1] * scale),
                                               ds_vis_f32_to_bf16_bits(qp[k1 + 1] * scale));
        } else {
            q_frag[kb][1] = 0u;
            q_frag[kb][3] = 0u;
        }
    }

    __shared__ uint16_t sK[kKeyTile * kPadStride];
    __shared__ uint16_t sVt[kHeadDim * kPadStride];

    float o_acc[8][4];
    #pragma unroll
    for (int db = 0; db < 8; ++db) {
        o_acc[db][0] = 0.0f;
        o_acc[db][1] = 0.0f;
        o_acc[db][2] = 0.0f;
        o_acc[db][3] = 0.0f;
    }
    float m_lo = -1e30f;
    float m_hi = -1e30f;
    float l_lo = 0.0f;
    float l_hi = 0.0f;

    for (int kt = 0; kt < S; kt += kKeyTile) {
        int rows = S - kt;
        if (rows > kKeyTile) rows = kKeyTile;

        #pragma unroll
        for (int idx = tid; idx < 1024; idx += 128) {
            const int r = idx >> 4;
            const int d = (idx & 15) << 2;
            uint16_t* kdst = sK + r * kPadStride + d;
            if (r < rows) {
                const int64_t src = (int64_t)(kt + r) * D + h_off + d;
                const float4 kv = *reinterpret_cast<const float4*>(K + src);
                const float4 vv = *reinterpret_cast<const float4*>(V + src);
                kdst[0] = ds_vis_f32_to_bf16_bits(kv.x);
                kdst[1] = ds_vis_f32_to_bf16_bits(kv.y);
                kdst[2] = ds_vis_f32_to_bf16_bits(kv.z);
                kdst[3] = ds_vis_f32_to_bf16_bits(kv.w);
                sVt[(d + 0) * kPadStride + r] = ds_vis_f32_to_bf16_bits(vv.x);
                sVt[(d + 1) * kPadStride + r] = ds_vis_f32_to_bf16_bits(vv.y);
                sVt[(d + 2) * kPadStride + r] = ds_vis_f32_to_bf16_bits(vv.z);
                sVt[(d + 3) * kPadStride + r] = ds_vis_f32_to_bf16_bits(vv.w);
            } else {
                kdst[0] = 0u;
                kdst[1] = 0u;
                kdst[2] = 0u;
                kdst[3] = 0u;
                sVt[(d + 0) * kPadStride + r] = 0u;
                sVt[(d + 1) * kPadStride + r] = 0u;
                sVt[(d + 2) * kPadStride + r] = 0u;
                sVt[(d + 3) * kPadStride + r] = 0u;
            }
        }
        __syncthreads();

        float s_acc[8][4];
        #pragma unroll
        for (int nb = 0; nb < 8; ++nb) {
            s_acc[nb][0] = 0.0f;
            s_acc[nb][1] = 0.0f;
            s_acc[nb][2] = 0.0f;
            s_acc[nb][3] = 0.0f;
            const uint16_t* krow = sK + (nb * 8 + gid) * kPadStride;
            #pragma unroll
            for (int kb = 0; kb < 4; ++kb) {
                const int k0 = kb * 16 + t4 * 2;
                const uint32_t b0 = ds_vis_pack_bf16x2(krow[k0], krow[k0 + 1]);
                const uint32_t b1 = ds_vis_pack_bf16x2(krow[k0 + 8], krow[k0 + 9]);
                ds_vis_mma_m16n8k16_bf16(s_acc[nb], q_frag[kb], b0, b1);
            }
            if (rows < kKeyTile) {
                const int c0 = nb * 8 + t4 * 2;
                const int c1 = c0 + 1;
                if (c0 >= rows) {
                    s_acc[nb][0] = -1e30f;
                    s_acc[nb][2] = -1e30f;
                }
                if (c1 >= rows) {
                    s_acc[nb][1] = -1e30f;
                    s_acc[nb][3] = -1e30f;
                }
            }
        }

        float tile_max_lo = -1e30f;
        float tile_max_hi = -1e30f;
        #pragma unroll
        for (int nb = 0; nb < 8; ++nb) {
            tile_max_lo = fmaxf(tile_max_lo, fmaxf(s_acc[nb][0], s_acc[nb][1]));
            tile_max_hi = fmaxf(tile_max_hi, fmaxf(s_acc[nb][2], s_acc[nb][3]));
        }
        tile_max_lo = fmaxf(tile_max_lo, __shfl_xor_sync(0xffffffffu, tile_max_lo, 1));
        tile_max_lo = fmaxf(tile_max_lo, __shfl_xor_sync(0xffffffffu, tile_max_lo, 2));
        tile_max_hi = fmaxf(tile_max_hi, __shfl_xor_sync(0xffffffffu, tile_max_hi, 1));
        tile_max_hi = fmaxf(tile_max_hi, __shfl_xor_sync(0xffffffffu, tile_max_hi, 2));

        const float m_new_lo = fmaxf(m_lo, tile_max_lo);
        const float m_new_hi = fmaxf(m_hi, tile_max_hi);
        const float alpha_lo = __expf(m_lo - m_new_lo);
        const float alpha_hi = __expf(m_hi - m_new_hi);

        #pragma unroll
        for (int db = 0; db < 8; ++db) {
            o_acc[db][0] *= alpha_lo;
            o_acc[db][1] *= alpha_lo;
            o_acc[db][2] *= alpha_hi;
            o_acc[db][3] *= alpha_hi;
        }
        l_lo *= alpha_lo;
        l_hi *= alpha_hi;

        float p_sum_lo = 0.0f;
        float p_sum_hi = 0.0f;
        uint32_t p_frag[4][4];
        #pragma unroll
        for (int nb = 0; nb < 8; ++nb) {
            const int c0 = nb * 8 + t4 * 2;
            const int c1 = c0 + 1;
            const float p0 = (c0 < rows) ? __expf(s_acc[nb][0] - m_new_lo) : 0.0f;
            const float p1 = (c1 < rows) ? __expf(s_acc[nb][1] - m_new_lo) : 0.0f;
            const float p2 = (c0 < rows) ? __expf(s_acc[nb][2] - m_new_hi) : 0.0f;
            const float p3 = (c1 < rows) ? __expf(s_acc[nb][3] - m_new_hi) : 0.0f;
            p_sum_lo += p0 + p1;
            p_sum_hi += p2 + p3;
            const int ks = nb >> 1;
            if ((nb & 1) == 0) {
                p_frag[ks][0] = ds_vis_pack_bf16x2(ds_vis_f32_to_bf16_bits(p0), ds_vis_f32_to_bf16_bits(p1));
                p_frag[ks][1] = ds_vis_pack_bf16x2(ds_vis_f32_to_bf16_bits(p2), ds_vis_f32_to_bf16_bits(p3));
            } else {
                p_frag[ks][2] = ds_vis_pack_bf16x2(ds_vis_f32_to_bf16_bits(p0), ds_vis_f32_to_bf16_bits(p1));
                p_frag[ks][3] = ds_vis_pack_bf16x2(ds_vis_f32_to_bf16_bits(p2), ds_vis_f32_to_bf16_bits(p3));
            }
        }
        p_sum_lo += __shfl_xor_sync(0xffffffffu, p_sum_lo, 1);
        p_sum_lo += __shfl_xor_sync(0xffffffffu, p_sum_lo, 2);
        p_sum_hi += __shfl_xor_sync(0xffffffffu, p_sum_hi, 1);
        p_sum_hi += __shfl_xor_sync(0xffffffffu, p_sum_hi, 2);
        l_lo += p_sum_lo;
        l_hi += p_sum_hi;
        m_lo = m_new_lo;
        m_hi = m_new_hi;

        #pragma unroll
        for (int db = 0; db < 8; ++db) {
            const uint16_t* vrow = sVt + (db * 8 + gid) * kPadStride;
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int k0 = ks * 16 + t4 * 2;
                const uint32_t b0 = ds_vis_pack_bf16x2(vrow[k0], vrow[k0 + 1]);
                const uint32_t b1 = ds_vis_pack_bf16x2(vrow[k0 + 8], vrow[k0 + 9]);
                ds_vis_mma_m16n8k16_bf16(o_acc[db], p_frag[ks], b0, b1);
            }
        }
        __syncthreads();
    }

    const float inv_lo = 1.0f / l_lo;
    const float inv_hi = 1.0f / l_hi;
    #pragma unroll
    for (int db = 0; db < 8; ++db) {
        const int d0 = db * 8 + t4 * 2;
        if (row_lo < S) {
            float* op = out + (int64_t)row_lo * D + h_off;
            op[d0] = o_acc[db][0] * inv_lo;
            op[d0 + 1] = o_acc[db][1] * inv_lo;
        }
        if (row_hi < S) {
            float* op = out + (int64_t)row_hi * D + h_off;
            op[d0] = o_acc[db][2] * inv_hi;
            op[d0 + 1] = o_acc[db][3] * inv_hi;
        }
    }
#else
    (void)Q; (void)K; (void)V; (void)out; (void)S; (void)n_heads; (void)head_dim;
#endif
}

inline void launch_ds_vision_bidir_attn(
    const float* Q,
    const float* K,
    const float* V,
    float* out,
    int S, int n_heads, int head_dim,
    cudaStream_t stream)
{
    if (S <= 0 || n_heads <= 0 || head_dim <= 0) return;
    if (head_dim == 64) {
        int dev = 0;
        int cc_major = 0;
        if (cudaGetDevice(&dev) == cudaSuccess) {
            cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, dev);
        }
        const int q_tiles = (S + 63) / 64;
        if (cc_major >= 8) {
            ds_vision_bidir_attn_mma_kernel<<<dim3(n_heads, q_tiles), 128, 0, stream>>>(
                Q, K, V, out, S, n_heads, head_dim);
        } else {
            ds_vision_bidir_attn_tiled_kernel<<<dim3(n_heads, q_tiles), 256, 0, stream>>>(
                Q, K, V, out, S, n_heads, head_dim);
        }
    } else {
        ds_vision_bidir_attn_kernel<<<dim3(n_heads, S), head_dim, 0, stream>>>(
            Q, K, V, out, S, n_heads, head_dim);
    }
}

__global__ void ds_vision_swiglu_kernel(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    int64_t total)
{
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    float g = gate[idx];
    float silu_g = g / (1.0f + expf(-g));
    out[idx] = silu_g * up[idx];
}

__global__ void ds_vision_fused_swiglu_kernel(
    const float* __restrict__ w1_out,
    float* __restrict__ out,
    int M, int inter)
{
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)M * inter;
    if (idx >= total) return;
    int m = (int)(idx / inter);
    int d = (int)(idx - (int64_t)m * inter);
    const float* row = w1_out + (int64_t)m * (2 * inter);
    float g = row[d];
    float u = row[inter + d];
    out[idx] = (g / (1.0f + expf(-g))) * u;
}

__global__ void ds_vision_aligner_unfold_kernel(
    const float* __restrict__ x,
    float* __restrict__ out,
    int n_vit_h, int n_vit_w,
    int n_llm_h, int n_llm_w,
    int r, int D)
{
    int mt = blockIdx.x;
    int total_m = n_llm_h * n_llm_w;
    if (mt >= total_m) return;
    int mh = mt / n_llm_w;
    int mw = mt - mh * n_llm_w;
    int rr = r * r;
    int out_dim = D * rr;
    float* dst = out + (int64_t)mt * out_dim;

    for (int idx = threadIdx.x; idx < out_dim; idx += blockDim.x) {
        int c = idx / rr;
        int sub = idx - c * rr;
        int dy = sub / r;
        int dx = sub - dy * r;
        int vy = mh * r + dy;
        int vx = mw * r + dx;
        float v = 0.0f;
        if (vy < n_vit_h && vx < n_vit_w) {
            v = x[(int64_t)(vy * n_vit_w + vx) * D + c];
        }
        dst[idx] = v;
    }
}

__global__ void ds_vision_bias_gelu_kernel(
    float* __restrict__ x,
    const float* __restrict__ bias,
    int M, int N)
{
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)M * N;
    if (idx >= total) return;
    int n = (int)(idx % N);
    float v = x[idx] + (bias ? bias[n] : 0.0f);
    x[idx] = 0.5f * v * (1.0f + erff(v * 0.7071067811865475244f));
}

__global__ void ds_vision_assemble_span_bf16_kernel(
    const float* __restrict__ aligner_out,
    const float* __restrict__ img_start,
    const float* __restrict__ img_newline,
    const float* __restrict__ img_end,
    uint16_t* __restrict__ out_bf16,
    int n_llm_h, int n_llm_w, int text_D)
{
    int row = blockIdx.x;
    int total_rows = n_llm_h * (n_llm_w + 1) + 2;
    if (row >= total_rows) return;

    const float* src = nullptr;
    if (row == 0) {
        src = img_start;
    } else if (row == total_rows - 1) {
        src = img_end;
    } else {
        int inner = row - 1;
        int r_idx = inner / (n_llm_w + 1);
        int c_idx = inner - r_idx * (n_llm_w + 1);
        if (c_idx == n_llm_w) {
            src = img_newline;
        } else {
            src = aligner_out + (int64_t)(r_idx * n_llm_w + c_idx) * text_D;
        }
    }

    uint16_t* dst = out_bf16 + (int64_t)row * text_D;
    for (int d = threadIdx.x; d < text_D; d += blockDim.x) {
        __nv_bfloat16 bf = __float2bfloat16(src[d]);
        dst[d] = *reinterpret_cast<const uint16_t*>(&bf);
    }
}

__global__ void ds_vision_scatter_bf16_to_f32_kernel(
    float* __restrict__ b_hidden,
    const uint16_t* __restrict__ slot_embeds_bf16,
    const int32_t* __restrict__ slot_positions,
    int n_img_toks, int start_pos, int T, int text_D)
{
    int k = blockIdx.x;
    if (k >= n_img_toks) return;
    int pos = slot_positions[k];
    if (pos < start_pos || pos >= start_pos + T) return;
    int t = pos - start_pos;
    const uint16_t* src = slot_embeds_bf16 + (int64_t)k * text_D;
    float* dst = b_hidden + (int64_t)t * text_D;
    for (int d = threadIdx.x; d < text_D; d += blockDim.x) {
        __nv_bfloat16 bf = *reinterpret_cast<const __nv_bfloat16*>(&src[d]);
        dst[d] = __bfloat162float(bf);
    }
}

}
}
