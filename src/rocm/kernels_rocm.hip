#include "kernels_rocm.hpp"
#include <cmath>
#include <cstdio>

namespace ink {

__constant__ float kE2M1Lut[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
   -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

__constant__ float kE4M3Lut[256] = {
    0.0f, 0.001953125f, 0.00390625f, 0.005859375f, 0.0078125f, 0.009765625f, 0.01171875f, 0.013671875f,
    0.015625f, 0.017578125f, 0.01953125f, 0.021484375f, 0.0234375f, 0.025390625f, 0.02734375f, 0.029296875f,
    0.03125f, 0.03515625f, 0.0390625f, 0.04296875f, 0.046875f, 0.05078125f, 0.0546875f, 0.05859375f,
    0.0625f, 0.0703125f, 0.078125f, 0.0859375f, 0.09375f, 0.1015625f, 0.109375f, 0.1171875f,
    0.125f, 0.140625f, 0.15625f, 0.171875f, 0.1875f, 0.203125f, 0.21875f, 0.234375f,
    0.25f, 0.28125f, 0.3125f, 0.34375f, 0.375f, 0.40625f, 0.4375f, 0.46875f,
    0.5f, 0.5625f, 0.625f, 0.6875f, 0.75f, 0.8125f, 0.875f, 0.9375f,
    1.0f, 1.125f, 1.25f, 1.375f, 1.5f, 1.625f, 1.75f, 1.875f,
    2.0f, 2.25f, 2.5f, 2.75f, 3.0f, 3.25f, 3.5f, 3.75f,
    4.0f, 4.5f, 5.0f, 5.5f, 6.0f, 6.5f, 7.0f, 7.5f,
    8.0f, 9.0f, 10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f,
    16.0f, 18.0f, 20.0f, 22.0f, 24.0f, 26.0f, 28.0f, 30.0f,
    32.0f, 36.0f, 40.0f, 44.0f, 48.0f, 52.0f, 56.0f, 60.0f,
    64.0f, 72.0f, 80.0f, 88.0f, 96.0f, 104.0f, 112.0f, 120.0f,
    128.0f, 144.0f, 160.0f, 176.0f, 192.0f, 208.0f, 224.0f, 240.0f,
    256.0f, 288.0f, 320.0f, 352.0f, 384.0f, 416.0f, 448.0f, 0.0f,
    -0.0f, -0.001953125f, -0.00390625f, -0.005859375f, -0.0078125f, -0.009765625f, -0.01171875f, -0.013671875f,
    -0.015625f, -0.017578125f, -0.01953125f, -0.021484375f, -0.0234375f, -0.025390625f, -0.02734375f, -0.029296875f,
    -0.03125f, -0.03515625f, -0.0390625f, -0.04296875f, -0.046875f, -0.05078125f, -0.0546875f, -0.05859375f,
    -0.0625f, -0.0703125f, -0.078125f, -0.0859375f, -0.09375f, -0.1015625f, -0.109375f, -0.1171875f,
    -0.125f, -0.140625f, -0.15625f, -0.171875f, -0.1875f, -0.203125f, -0.21875f, -0.234375f,
    -0.25f, -0.28125f, -0.3125f, -0.34375f, -0.375f, -0.40625f, -0.4375f, -0.46875f,
    -0.5f, -0.5625f, -0.625f, -0.6875f, -0.75f, -0.8125f, -0.875f, -0.9375f,
    -1.0f, -1.125f, -1.25f, -1.375f, -1.5f, -1.625f, -1.75f, -1.875f,
    -2.0f, -2.25f, -2.5f, -2.75f, -3.0f, -3.25f, -3.5f, -3.75f,
    -4.0f, -4.5f, -5.0f, -5.5f, -6.0f, -6.5f, -7.0f, -7.5f,
    -8.0f, -9.0f, -10.0f, -11.0f, -12.0f, -13.0f, -14.0f, -15.0f,
    -16.0f, -18.0f, -20.0f, -22.0f, -24.0f, -26.0f, -28.0f, -30.0f,
    -32.0f, -36.0f, -40.0f, -44.0f, -48.0f, -52.0f, -56.0f, -60.0f,
    -64.0f, -72.0f, -80.0f, -88.0f, -96.0f, -104.0f, -112.0f, -120.0f,
    -128.0f, -144.0f, -160.0f, -176.0f, -192.0f, -208.0f, -224.0f, -240.0f,
    -256.0f, -288.0f, -320.0f, -352.0f, -384.0f, -416.0f, -448.0f, 0.0f
};

__device__ __forceinline__ float warp_reduce_sum(float v) {
    for (int offset = warpSize >> 1; offset > 0; offset >>= 1) {
        v += __shfl_down(v, offset);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    for (int offset = warpSize >> 1; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_down(v, offset));
    }
    return v;
}

__device__ __forceinline__ float block_reduce_sum(float v) {
    __shared__ float smem[64];
    int lane = threadIdx.x & (warpSize - 1);
    int wid = threadIdx.x / warpSize;
    int nwarps = (blockDim.x + warpSize - 1) / warpSize;
    v = warp_reduce_sum(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    float out = 0.0f;
    if (wid == 0) {
        out = (lane < nwarps) ? smem[lane] : 0.0f;
        out = warp_reduce_sum(out);
        if (lane == 0) smem[0] = out;
    }
    __syncthreads();
    float res = smem[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ float block_reduce_max(float v) {
    __shared__ float smem[64];
    int lane = threadIdx.x & (warpSize - 1);
    int wid = threadIdx.x / warpSize;
    int nwarps = (blockDim.x + warpSize - 1) / warpSize;
    v = warp_reduce_max(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    float out = -3.402823466e38f;
    if (wid == 0) {
        out = (lane < nwarps) ? smem[lane] : -3.402823466e38f;
        out = warp_reduce_max(out);
        if (lane == 0) smem[0] = out;
    }
    __syncthreads();
    float res = smem[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ float2 e2m1x2_to_f32x2(uint32_t byte_val) {
    return make_float2(kE2M1Lut[byte_val & 0xF], kE2M1Lut[(byte_val >> 4) & 0xF]);
}

__device__ __forceinline__ float e4m3_to_f32(uint8_t b) {
    return kE4M3Lut[b];
}

__device__ __forceinline__ uint8_t f32_to_e4m3(float x) {
    uint32_t bits = __float_as_uint(x);
    uint8_t sign = (uint8_t)((bits >> 24) & 0x80u);
    float ax = fabsf(x);
    if (ax >= 448.0f) return (uint8_t)(sign | 0x7Eu);
    if (ax < 0.0009765625f) return sign;
    if (ax < 0.015625f) {
        int m = (int)lrintf(ax * 512.0f);
        if (m < 0) m = 0;
        if (m > 8) m = 8;
        return (uint8_t)(sign | (uint8_t)m);
    }
    uint32_t ab = bits & 0x7FFFFFFFu;
    int exp = (int)((ab >> 23) & 0xFFu) - 127 + 7;
    uint32_t frac = ab & 0x7FFFFFu;
    uint32_t round_bit = 1u << 19;
    uint32_t sticky = frac & ((1u << 19) - 1u);
    uint32_t mant = frac >> 20;
    if ((frac & round_bit) && (sticky || (mant & 1u))) {
        ++mant;
        if (mant == 8u) {
            mant = 0u;
            ++exp;
        }
    }
    if (exp >= 15 && mant >= 7u) return (uint8_t)(sign | 0x7Eu);
    if (exp <= 0) return sign;
    return (uint8_t)(sign | ((uint8_t)exp << 3) | (uint8_t)mant);
}

__device__ __forceinline__ float ue8m0_to_f32(uint8_t e) {
    if (e == 0) return 5.877471754111438e-39f;
    if (e == 255) return NAN;
    uint32_t bits = uint32_t(e) << 23;
    return __uint_as_float(bits);
}

__device__ __forceinline__ int64_t paged_kv_pos(const int32_t* __restrict__ block_table, int pos) {
    return block_table ? ((int64_t)block_table[pos >> 6] * 64 + (pos & 63)) : (int64_t)pos;
}

__global__ void embed_norm_kernel(
    const int32_t* __restrict__ token_ids,
    const __hip_bfloat16* __restrict__ embed_w,
    const __hip_bfloat16* __restrict__ norm_w,
    __hip_bfloat16* __restrict__ out,
    int T, int D, float eps)
{
    int t = blockIdx.x;
    if (t >= T) return;
    int32_t tok = token_ids[t];
    const __hip_bfloat16* src = embed_w + (int64_t)tok * D;
    __hip_bfloat16* dst = out + (int64_t)t * D;
    float ss = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = __bfloat162float(src[d]);
        ss = fmaf(v, v, ss);
    }
    ss = block_reduce_sum(ss);
    float rstd = rsqrtf(ss / (float)D + eps);
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = __bfloat162float(src[d]) * rstd * __bfloat162float(norm_w[d]);
        dst[d] = __float2bfloat16(v);
    }
}

void launch_embed_norm(
    const int32_t* token_ids, const __hip_bfloat16* embed_w,
    const __hip_bfloat16* norm_w, __hip_bfloat16* out,
    int T, int D, float eps, hipStream_t stream)
{
    hipLaunchKernelGGL(embed_norm_kernel, dim3(T), dim3(256), 0, stream,
                       token_ids, embed_w, norm_w, out, T, D, eps);
}

__global__ void rmsnorm_kernel(
    const __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ w,
    __hip_bfloat16* __restrict__ out,
    int T, int D, float eps)
{
    int t = blockIdx.x;
    if (t >= T) return;
    const __hip_bfloat16* src = x + (int64_t)t * D;
    __hip_bfloat16* dst = out + (int64_t)t * D;
    float ss = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = __bfloat162float(src[d]);
        ss = fmaf(v, v, ss);
    }
    ss = block_reduce_sum(ss);
    float rstd = rsqrtf(ss / (float)D + eps);
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = __bfloat162float(src[d]) * rstd * __bfloat162float(w[d]);
        dst[d] = __float2bfloat16(v);
    }
}

void launch_rmsnorm(
    const __hip_bfloat16* x, const __hip_bfloat16* w, __hip_bfloat16* out,
    int T, int D, float eps, hipStream_t stream)
{
    hipLaunchKernelGGL(rmsnorm_kernel, dim3(T), dim3(256), 0, stream, x, w, out, T, D, eps);
}

__global__ void add_bf16_kernel(
    const __hip_bfloat16* __restrict__ a,
    const __hip_bfloat16* __restrict__ b,
    __hip_bfloat16* __restrict__ out,
    int N)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        out[i] = __float2bfloat16(__bfloat162float(a[i]) + __bfloat162float(b[i]));
    }
}

void launch_add_bf16(
    const __hip_bfloat16* a, const __hip_bfloat16* b, __hip_bfloat16* out,
    int N, hipStream_t stream)
{
    hipLaunchKernelGGL(add_bf16_kernel, dim3((N + 255) / 256), dim3(256), 0, stream, a, b, out, N);
}

__global__ void split_qrgs_kernel(
    const __hip_bfloat16* __restrict__ qrgs,
    __hip_bfloat16* __restrict__ Q,
    __hip_bfloat16* __restrict__ R,
    __hip_bfloat16* __restrict__ gate,
    __hip_bfloat16* __restrict__ sinks,
    int T, int q_dim, int r_dim, int n_heads, int row_stride)
{
    int total = 2 * q_dim + r_dim + n_heads;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (t >= T || col >= total) return;
    __hip_bfloat16 v = qrgs[(int64_t)t * row_stride + col];
    if (col < q_dim) {
        Q[(int64_t)t * q_dim + col] = v;
    } else if (col < q_dim + r_dim) {
        R[(int64_t)t * r_dim + (col - q_dim)] = v;
    } else if (col < 2 * q_dim + r_dim) {
        gate[(int64_t)t * q_dim + (col - q_dim - r_dim)] = v;
    } else {
        sinks[(int64_t)t * n_heads + (col - 2 * q_dim - r_dim)] = v;
    }
}

void launch_split_qrgs(
    const __hip_bfloat16* qrgs,
    __hip_bfloat16* Q, __hip_bfloat16* R, __hip_bfloat16* gate, __hip_bfloat16* sinks,
    int T, int q_dim, int r_dim, int n_heads, hipStream_t stream, int row_stride)
{
    int total = 2 * q_dim + r_dim + n_heads;
    int stride = (row_stride > 0) ? row_stride : total;
    hipLaunchKernelGGL(split_qrgs_kernel, dim3((total + 255) / 256, T), dim3(256), 0, stream,
                       qrgs, Q, R, gate, sinks, T, q_dim, r_dim, n_heads, stride);
}

__global__ void split_kv_kernel(
    const __hip_bfloat16* __restrict__ kv,
    __hip_bfloat16* __restrict__ K,
    __hip_bfloat16* __restrict__ V,
    int T, int kv_dim)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (t >= T || col >= 2 * kv_dim) return;
    __hip_bfloat16 v = kv[(int64_t)t * (2 * kv_dim) + col];
    if (col < kv_dim) K[(int64_t)t * kv_dim + col] = v;
    else V[(int64_t)t * kv_dim + (col - kv_dim)] = v;
}

void launch_split_kv(
    const __hip_bfloat16* kv, __hip_bfloat16* K, __hip_bfloat16* V,
    int T, int kv_dim, hipStream_t stream)
{
    hipLaunchKernelGGL(split_kv_kernel, dim3((2 * kv_dim + 255) / 256, T), dim3(256), 0, stream,
                       kv, K, V, T, kv_dim);
}

__global__ void attn_res_kernel(
    const __hip_bfloat16* __restrict__ stack,
    int num_stack,
    int stack_stride,
    const __hip_bfloat16* __restrict__ last,
    const __hip_bfloat16* __restrict__ addend,
    const float* __restrict__ queries,
    const __hip_bfloat16* __restrict__ norm_w,
    __hip_bfloat16* __restrict__ out_bf16,
    float* __restrict__ out_fp32,
    int T, int D, float eps)
{
    int q_idx = blockIdx.x;
    int t = blockIdx.y;
    if (t >= T) return;

    const float* q_ptr = queries + (int64_t)q_idx * D;
    int64_t row_off = (int64_t)t * D;
    int N = num_stack + 1;

    __shared__ float s_logits[16];
    __shared__ float s_weights[16];

    for (int n = 0; n < N; ++n) {
        const __hip_bfloat16* src = (n < num_stack)
            ? (stack + (int64_t)n * stack_stride + row_off)
            : (last + row_off);
        const __hip_bfloat16* add = (n == num_stack && addend) ? (addend + row_off) : nullptr;
        float sum_sq = 0.0f;
        float dot = 0.0f;
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            float v = __bfloat162float(src[d]);
            if (add) v += __bfloat162float(add[d]);
            sum_sq = fmaf(v, v, sum_sq);
            dot = fmaf(q_ptr[d], v, dot);
        }
        sum_sq = block_reduce_sum(sum_sq);
        dot = block_reduce_sum(dot);
        if (threadIdx.x == 0) {
            float rstd = rsqrtf(sum_sq / (float)D + 1e-6f);
            s_logits[n] = dot * rstd;
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        float max_l = s_logits[0];
        for (int n = 1; n < N; ++n) max_l = fmaxf(max_l, s_logits[n]);
        float sum_e = 0.0f;
        for (int n = 0; n < N; ++n) {
            float e = expf(s_logits[n] - max_l);
            s_weights[n] = e;
            sum_e += e;
        }
        float inv_sum = 1.0f / sum_e;
        for (int n = 0; n < N; ++n) s_weights[n] *= inv_sum;
    }
    __syncthreads();

    if (norm_w && out_bf16) {
        float out_ss = 0.0f;
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            float acc = 0.0f;
            for (int n = 0; n < N; ++n) {
                const __hip_bfloat16* src = (n < num_stack)
                    ? (stack + (int64_t)n * stack_stride + row_off)
                    : (last + row_off);
                float v = __bfloat162float(src[d]);
                if (n == num_stack && addend) v += __bfloat162float(addend[row_off + d]);
                acc = fmaf(s_weights[n], v, acc);
            }
            out_ss = fmaf(acc, acc, out_ss);
        }
        out_ss = block_reduce_sum(out_ss);
        float rstd = rsqrtf(out_ss / (float)D + eps);
        const __hip_bfloat16* nw = norm_w + (int64_t)q_idx * D;
        __hip_bfloat16* dst = out_bf16 + ((int64_t)q_idx * T + t) * D;
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            float acc = 0.0f;
            for (int n = 0; n < N; ++n) {
                const __hip_bfloat16* src = (n < num_stack)
                    ? (stack + (int64_t)n * stack_stride + row_off)
                    : (last + row_off);
                float v = __bfloat162float(src[d]);
                if (n == num_stack && addend) v += __bfloat162float(addend[row_off + d]);
                acc = fmaf(s_weights[n], v, acc);
            }
            dst[d] = __float2bfloat16(acc * rstd * __bfloat162float(nw[d]));
        }
    } else if (out_fp32) {
        float* dst = out_fp32 + ((int64_t)q_idx * T + t) * D;
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            float acc = 0.0f;
            for (int n = 0; n < N; ++n) {
                const __hip_bfloat16* src = (n < num_stack)
                    ? (stack + (int64_t)n * stack_stride + row_off)
                    : (last + row_off);
                float v = __bfloat162float(src[d]);
                if (n == num_stack && addend) v += __bfloat162float(addend[row_off + d]);
                acc = fmaf(s_weights[n], v, acc);
            }
            dst[d] = acc;
        }
    } else if (out_bf16) {
        __hip_bfloat16* dst = out_bf16 + ((int64_t)q_idx * T + t) * D;
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            float acc = 0.0f;
            for (int n = 0; n < N; ++n) {
                const __hip_bfloat16* src = (n < num_stack)
                    ? (stack + (int64_t)n * stack_stride + row_off)
                    : (last + row_off);
                float v = __bfloat162float(src[d]);
                if (n == num_stack && addend) v += __bfloat162float(addend[row_off + d]);
                acc = fmaf(s_weights[n], v, acc);
            }
            dst[d] = __float2bfloat16(acc);
        }
    }
}

void launch_attn_res(
    const __hip_bfloat16* stack, int num_stack, int stack_stride,
    const __hip_bfloat16* last, const __hip_bfloat16* addend,
    const float* queries, int num_q, const __hip_bfloat16* norm_w,
    __hip_bfloat16* out_bf16, float* out_fp32,
    int T, int D, float eps, hipStream_t stream)
{
    hipLaunchKernelGGL(attn_res_kernel, dim3(num_q, T), dim3(256), 0, stream,
                       stack, num_stack, stack_stride, last, addend,
                       queries, norm_w, out_bf16, out_fp32, T, D, eps);
}

__global__ void pair_rms_norm_kernel(
    const float* __restrict__ dest,
    const float* __restrict__ message,
    __hip_bfloat16* __restrict__ pair_out,
    int T, int D, float eps)
{
    int t = blockIdx.x;
    if (t >= T) return;
    const float* dp = dest + (int64_t)t * D;
    const float* mp = message + (int64_t)t * D;
    __hip_bfloat16* op = pair_out + (int64_t)t * (2 * D);

    float d_ss = 0.0f, m_ss = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float dv = dp[d];
        float mv = mp[d];
        d_ss = fmaf(dv, dv, d_ss);
        m_ss = fmaf(mv, mv, m_ss);
    }
    d_ss = block_reduce_sum(d_ss);
    m_ss = block_reduce_sum(m_ss);
    float d_rstd = rsqrtf(d_ss / (float)D + eps);
    float m_rstd = rsqrtf(m_ss / (float)D + eps);
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        op[d] = __float2bfloat16(dp[d] * d_rstd);
        op[D + d] = __float2bfloat16(mp[d] * m_rstd);
    }
}

void launch_pair_rms_norm(
    const float* dest, const float* message, __hip_bfloat16* pair_out,
    int T, int D, float eps, hipStream_t stream)
{
    hipLaunchKernelGGL(pair_rms_norm_kernel, dim3(T), dim3(256), 0, stream,
                       dest, message, pair_out, T, D, eps);
}

__global__ void fused_ctrl_blend_rmsnorm_kernel(
    const __hip_bfloat16* __restrict__ ctrl_h,
    const __hip_bfloat16* __restrict__ gain_w,
    const __hip_bfloat16* __restrict__ forget_w,
    const float* __restrict__ dest,
    const float* __restrict__ message,
    const __hip_bfloat16* __restrict__ norm_w,
    __hip_bfloat16* __restrict__ out,
    float* __restrict__ tmp_fp32,
    int T, int D, int rank, float eps)
{
    int t = blockIdx.x;
    if (t >= T) return;
    __shared__ float s_h[128];
    const __hip_bfloat16* hp = ctrl_h + (int64_t)t * rank;
    for (int r = threadIdx.x; r < rank; r += blockDim.x) {
        s_h[r] = __bfloat162float(hp[r]);
    }
    __syncthreads();

    const float* dp = dest + (int64_t)t * D;
    const float* mp = message + (int64_t)t * D;
    float* tp = tmp_fp32 + (int64_t)t * D;
    float ss = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        const __hip_bfloat16* gw = gain_w + (int64_t)d * rank;
        const __hip_bfloat16* fw = forget_w + (int64_t)d * rank;
        float g = 0.0f, f = 0.0f;
        for (int r = 0; r < rank; ++r) {
            float hr = s_h[r];
            g = fmaf(hr, __bfloat162float(gw[r]), g);
            f = fmaf(hr, __bfloat162float(fw[r]), f);
        }
        float b = (1.0f - tanhf(f)) * dp[d] + tanhf(g) * mp[d];
        tp[d] = b;
        ss = fmaf(b, b, ss);
    }
    ss = block_reduce_sum(ss);
    float rstd = rsqrtf(ss / (float)D + eps);
    __hip_bfloat16* op = out + (int64_t)t * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        op[d] = __float2bfloat16(tp[d] * rstd * __bfloat162float(norm_w[d]));
    }
}

void launch_fused_ctrl_blend_rmsnorm(
    const __hip_bfloat16* ctrl_h, const __hip_bfloat16* gain_w, const __hip_bfloat16* forget_w,
    const float* dest, const float* message, const __hip_bfloat16* norm_w,
    __hip_bfloat16* out, int T, int D, int rank, float eps, hipStream_t stream, float* tmp_fp32)
{
    hipLaunchKernelGGL(fused_ctrl_blend_rmsnorm_kernel, dim3(T), dim3(256), 0, stream,
                       ctrl_h, gain_w, forget_w, dest, message, norm_w, out, tmp_fp32, T, D, rank, eps);
}

__global__ void sconv_static_kernel(
    const __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ weight,
    __hip_bfloat16* __restrict__ state,
    __hip_bfloat16* __restrict__ out,
    __hip_bfloat16* __restrict__ snap,
    const __hip_bfloat16* __restrict__ add_a,
    const __hip_bfloat16* __restrict__ add_b,
    int T, int C)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float w0 = __bfloat162float(weight[c * 4 + 0]);
    float w1 = __bfloat162float(weight[c * 4 + 1]);
    float w2 = __bfloat162float(weight[c * 4 + 2]);
    float w3 = __bfloat162float(weight[c * 4 + 3]);
    const float inv_sqrt5 = 0.44721359549995793f;

    float s0 = __bfloat162float(state[0 * C + c]);
    float s1 = __bfloat162float(state[1 * C + c]);
    float s2 = __bfloat162float(state[2 * C + c]);

    for (int t = 0; t < T; ++t) {
        int64_t idx = (int64_t)t * C + c;
        float xt = __bfloat162float(x[idx]);
        float y = (w0 * s0 + w1 * s1 + w2 * s2 + w3 * xt + xt) * inv_sqrt5;
        __hip_bfloat16 out_v = __float2bfloat16(y);
        if (add_a) {
            float acc = __bfloat162float(add_a[idx]);
            if (add_b) acc = __bfloat162float(__float2bfloat16(acc + __bfloat162float(add_b[idx])));
            out_v = __float2bfloat16(acc + __bfloat162float(out_v));
        }
        out[idx] = out_v;
        s0 = s1;
        s1 = s2;
        s2 = xt;
        if (snap) {
            __hip_bfloat16* sp = snap + (int64_t)t * 3 * C;
            sp[0 * C + c] = __float2bfloat16(s0);
            sp[1 * C + c] = __float2bfloat16(s1);
            sp[2 * C + c] = __float2bfloat16(s2);
        }
    }
    state[0 * C + c] = __float2bfloat16(s0);
    state[1 * C + c] = __float2bfloat16(s1);
    state[2 * C + c] = __float2bfloat16(s2);
}

__global__ void sconv_static_prefill_kernel(
    const __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ weight,
    const __hip_bfloat16* __restrict__ state,
    __hip_bfloat16* __restrict__ out,
    const __hip_bfloat16* __restrict__ add_a,
    const __hip_bfloat16* __restrict__ add_b,
    int T, int C)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y * blockDim.y + threadIdx.y;
    if (c >= C || t >= T) return;
    float w0 = __bfloat162float(weight[c * 4 + 0]);
    float w1 = __bfloat162float(weight[c * 4 + 1]);
    float w2 = __bfloat162float(weight[c * 4 + 2]);
    float w3 = __bfloat162float(weight[c * 4 + 3]);
    int64_t idx = (int64_t)t * C + c;
    float xt = __bfloat162float(x[idx]);
    float x1 = (t >= 1) ? __bfloat162float(x[idx - C]) : __bfloat162float(state[2 * C + c]);
    float x2 = (t >= 2) ? __bfloat162float(x[idx - 2 * C]) : __bfloat162float(state[(t + 1) * C + c]);
    float x3 = (t >= 3) ? __bfloat162float(x[idx - 3 * C]) : __bfloat162float(state[t * C + c]);
    const float inv_sqrt5 = 0.44721359549995793f;
    float val = (w0 * x3 + w1 * x2 + w2 * x1 + w3 * xt + xt) * inv_sqrt5;
    if (add_a) {
        val = __bfloat162float(__float2bfloat16(val));
        float a = __bfloat162float(add_a[idx]);
        if (add_b) {
            float ab = __bfloat162float(__float2bfloat16(a + __bfloat162float(add_b[idx])));
            val = ab + val;
        } else {
            val = a + val;
        }
    }
    out[idx] = __float2bfloat16(val);
}

__global__ void sconv_update_state_kernel(
    const __hip_bfloat16* __restrict__ x,
    __hip_bfloat16* __restrict__ state,
    int T, int C)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    __hip_bfloat16 s0 = state[0 * C + c];
    __hip_bfloat16 s1 = state[1 * C + c];
    __hip_bfloat16 s2 = state[2 * C + c];
    if (T >= 3) {
        s0 = x[(int64_t)(T - 3) * C + c];
        s1 = x[(int64_t)(T - 2) * C + c];
        s2 = x[(int64_t)(T - 1) * C + c];
    } else if (T == 2) {
        s0 = s2;
        s1 = x[0 * C + c];
        s2 = x[1 * C + c];
    } else if (T == 1) {
        s0 = s1;
        s1 = s2;
        s2 = x[0 * C + c];
    }
    state[0 * C + c] = s0;
    state[1 * C + c] = s1;
    state[2 * C + c] = s2;
}

void launch_sconv_static(
    const __hip_bfloat16* x, const __hip_bfloat16* weight, __hip_bfloat16* state,
    __hip_bfloat16* out, int T, int C, hipStream_t stream,
    __hip_bfloat16* snap, const __hip_bfloat16* add_a, const __hip_bfloat16* add_b)
{
    if (T >= 16 && !snap) {
        hipLaunchKernelGGL(sconv_static_prefill_kernel, dim3((C + 31) / 32, (T + 7) / 8), dim3(32, 8), 0, stream,
                           x, weight, state, out, add_a, add_b, T, C);
        hipLaunchKernelGGL(sconv_update_state_kernel, dim3((C + 255) / 256), dim3(256), 0, stream,
                           x, state, T, C);
        return;
    }
    hipLaunchKernelGGL(sconv_static_kernel, dim3((C + 255) / 256), dim3(256), 0, stream,
                       x, weight, state, out, snap, add_a, add_b, T, C);
}

void launch_sconv_static_kv(
    const __hip_bfloat16* xk, const __hip_bfloat16* wk, __hip_bfloat16* sk, __hip_bfloat16* ok,
    const __hip_bfloat16* xv, const __hip_bfloat16* wv, __hip_bfloat16* sv, __hip_bfloat16* ov,
    int T, int C, hipStream_t stream, __hip_bfloat16* snap_k, __hip_bfloat16* snap_v)
{
    launch_sconv_static(xk, wk, sk, ok, T, C, stream, snap_k);
    launch_sconv_static(xv, wv, sv, ov, T, C, stream, snap_v);
}

__global__ void sconv_dynamic_kernel(
    const __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ static_w,
    const __hip_bfloat16* __restrict__ dyn_w,
    __hip_bfloat16* __restrict__ state,
    __hip_bfloat16* __restrict__ out,
    __hip_bfloat16* __restrict__ snap,
    int T, int num_kv_heads, int head_dim)
{
    int C = num_kv_heads * head_dim;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    int h = c / head_dim;

    float sw0 = __bfloat162float(static_w[0 * C + c]);
    float sw1 = __bfloat162float(static_w[1 * C + c]);
    float sw2 = __bfloat162float(static_w[2 * C + c]);
    float sw3 = __bfloat162float(static_w[3 * C + c]);
    const float inv_3 = 1.0f / 3.0f;

    float s0 = __bfloat162float(state[0 * C + c]);
    float s1 = __bfloat162float(state[1 * C + c]);
    float s2 = __bfloat162float(state[2 * C + c]);

    int dyn_stride = num_kv_heads * 4;
    for (int t = 0; t < T; ++t) {
        float xt = __bfloat162float(x[(int64_t)t * C + c]);
        const __hip_bfloat16* dw = dyn_w + (int64_t)t * dyn_stride + h * 4;
        float tap0 = sw0 + __bfloat162float(dw[0]);
        float tap1 = sw1 + __bfloat162float(dw[1]);
        float tap2 = sw2 + __bfloat162float(dw[2]);
        float tap3 = sw3 + __bfloat162float(dw[3]);
        float y = (tap0 * xt + tap1 * s2 + tap2 * s1 + tap3 * s0 + xt) * inv_3;
        out[(int64_t)t * C + c] = __float2bfloat16(y);
        s0 = s1;
        s1 = s2;
        s2 = xt;
        if (snap) {
            __hip_bfloat16* sp = snap + (int64_t)t * 3 * C;
            sp[0 * C + c] = __float2bfloat16(s0);
            sp[1 * C + c] = __float2bfloat16(s1);
            sp[2 * C + c] = __float2bfloat16(s2);
        }
    }
    state[0 * C + c] = __float2bfloat16(s0);
    state[1 * C + c] = __float2bfloat16(s1);
    state[2 * C + c] = __float2bfloat16(s2);
}

__global__ void sconv_dynamic_prefill_kernel(
    const __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ static_w,
    const __hip_bfloat16* __restrict__ dyn_w,
    const __hip_bfloat16* __restrict__ state,
    __hip_bfloat16* __restrict__ out,
    int T, int num_kv_heads, int head_dim)
{
    int C = num_kv_heads * head_dim;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y * blockDim.y + threadIdx.y;
    if (c >= C || t >= T) return;
    int h = c / head_dim;
    float sw0 = __bfloat162float(static_w[0 * C + c]);
    float sw1 = __bfloat162float(static_w[1 * C + c]);
    float sw2 = __bfloat162float(static_w[2 * C + c]);
    float sw3 = __bfloat162float(static_w[3 * C + c]);
    const __hip_bfloat16* dw = dyn_w + (int64_t)t * (num_kv_heads * 4) + h * 4;
    float tap0 = sw0 + __bfloat162float(dw[0]);
    float tap1 = sw1 + __bfloat162float(dw[1]);
    float tap2 = sw2 + __bfloat162float(dw[2]);
    float tap3 = sw3 + __bfloat162float(dw[3]);
    float xt = __bfloat162float(x[(int64_t)t * C + c]);
    float x1 = (t >= 1) ? __bfloat162float(x[(int64_t)(t - 1) * C + c]) : __bfloat162float(state[2 * C + c]);
    float x2 = (t >= 2) ? __bfloat162float(x[(int64_t)(t - 2) * C + c]) : __bfloat162float(state[(t + 1) * C + c]);
    float x3 = (t >= 3) ? __bfloat162float(x[(int64_t)(t - 3) * C + c]) : __bfloat162float(state[t * C + c]);
    const float inv_3 = 1.0f / 3.0f;
    out[(int64_t)t * C + c] = __float2bfloat16((tap0 * xt + tap1 * x1 + tap2 * x2 + tap3 * x3 + xt) * inv_3);
}

void launch_sconv_dynamic(
    const __hip_bfloat16* x, const __hip_bfloat16* static_w, const __hip_bfloat16* dyn_w,
    __hip_bfloat16* state, __hip_bfloat16* out,
    int T, int num_kv_heads, int head_dim, hipStream_t stream, __hip_bfloat16* snap)
{
    int C = num_kv_heads * head_dim;
    if (T >= 16 && !snap) {
        hipLaunchKernelGGL(sconv_dynamic_prefill_kernel, dim3((C + 31) / 32, (T + 7) / 8), dim3(32, 8), 0, stream,
                           x, static_w, dyn_w, state, out, T, num_kv_heads, head_dim);
        hipLaunchKernelGGL(sconv_update_state_kernel, dim3((C + 255) / 256), dim3(256), 0, stream,
                           x, state, T, C);
        return;
    }
    hipLaunchKernelGGL(sconv_dynamic_kernel, dim3((C + 255) / 256), dim3(256), 0, stream,
                       x, static_w, dyn_w, state, out, snap, T, num_kv_heads, head_dim);
}

__global__ void sconv_static_batch_verify_kernel(
    const __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ weight,
    __hip_bfloat16* __restrict__ state_pool,
    __hip_bfloat16* __restrict__ snap_pool,
    const int32_t* __restrict__ d_slot_ids,
    __hip_bfloat16* __restrict__ out,
    int B, int L, int C)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (b >= B || c >= C) return;
    int slot = d_slot_ids[b];
    __hip_bfloat16* state = state_pool + (int64_t)slot * 3 * C;
    __hip_bfloat16* snap = snap_pool ? (snap_pool + (int64_t)slot * 8 * 3 * C) : nullptr;
    float w0 = __bfloat162float(weight[c * 4 + 0]);
    float w1 = __bfloat162float(weight[c * 4 + 1]);
    float w2 = __bfloat162float(weight[c * 4 + 2]);
    float w3 = __bfloat162float(weight[c * 4 + 3]);
    const float inv_sqrt5 = 0.44721359549995793f;
    float s0 = __bfloat162float(state[0 * C + c]);
    float s1 = __bfloat162float(state[1 * C + c]);
    float s2 = __bfloat162float(state[2 * C + c]);
    for (int l = 0; l < L; ++l) {
        int64_t idx = (int64_t)(b * L + l) * C + c;
        float xt = __bfloat162float(x[idx]);
        out[idx] = __float2bfloat16((w0 * s0 + w1 * s1 + w2 * s2 + w3 * xt + xt) * inv_sqrt5);
        s0 = s1;
        s1 = s2;
        s2 = xt;
        if (snap) {
            __hip_bfloat16* sp = snap + (int64_t)l * 3 * C;
            sp[0 * C + c] = __float2bfloat16(s0);
            sp[1 * C + c] = __float2bfloat16(s1);
            sp[2 * C + c] = __float2bfloat16(s2);
        }
    }
    state[0 * C + c] = __float2bfloat16(s0);
    state[1 * C + c] = __float2bfloat16(s1);
    state[2 * C + c] = __float2bfloat16(s2);
}

void launch_sconv_static_batched(
    const __hip_bfloat16* x, const __hip_bfloat16* weight, __hip_bfloat16* state_pool,
    const int32_t* d_slot_ids, __hip_bfloat16* out, int B, int C, hipStream_t stream)
{
    hipLaunchKernelGGL(sconv_static_batch_verify_kernel, dim3((C + 255) / 256, B), dim3(256), 0, stream,
                       x, weight, state_pool, nullptr, d_slot_ids, out, B, 1, C);
}

void launch_sconv_static_batch_verify(
    const __hip_bfloat16* x, const __hip_bfloat16* weight, __hip_bfloat16* state_pool,
    __hip_bfloat16* snap_pool, const int32_t* d_slot_ids, __hip_bfloat16* out,
    int B, int L, int C, hipStream_t stream)
{
    hipLaunchKernelGGL(sconv_static_batch_verify_kernel, dim3((C + 255) / 256, B), dim3(256), 0, stream,
                       x, weight, state_pool, snap_pool, d_slot_ids, out, B, L, C);
}

__global__ void sconv_dynamic_batch_verify_kernel(
    const __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ static_w,
    const __hip_bfloat16* __restrict__ dyn_w,
    __hip_bfloat16* __restrict__ state_pool,
    __hip_bfloat16* __restrict__ snap_pool,
    const int32_t* __restrict__ d_slot_ids,
    __hip_bfloat16* __restrict__ out,
    int B, int L, int num_kv_heads, int head_dim)
{
    int C = num_kv_heads * head_dim;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (b >= B || c >= C) return;
    int h = c / head_dim;
    int slot = d_slot_ids[b];
    __hip_bfloat16* state = state_pool + (int64_t)slot * 3 * C;
    __hip_bfloat16* snap = snap_pool ? (snap_pool + (int64_t)slot * 8 * 3 * C) : nullptr;
    float sw0 = __bfloat162float(static_w[0 * C + c]);
    float sw1 = __bfloat162float(static_w[1 * C + c]);
    float sw2 = __bfloat162float(static_w[2 * C + c]);
    float sw3 = __bfloat162float(static_w[3 * C + c]);
    const float inv_3 = 1.0f / 3.0f;
    float s0 = __bfloat162float(state[0 * C + c]);
    float s1 = __bfloat162float(state[1 * C + c]);
    float s2 = __bfloat162float(state[2 * C + c]);
    int dyn_stride = num_kv_heads * 4;
    for (int l = 0; l < L; ++l) {
        int row = b * L + l;
        float xt = __bfloat162float(x[(int64_t)row * C + c]);
        const __hip_bfloat16* dw = dyn_w + (int64_t)row * dyn_stride + h * 4;
        float tap0 = sw0 + __bfloat162float(dw[0]);
        float tap1 = sw1 + __bfloat162float(dw[1]);
        float tap2 = sw2 + __bfloat162float(dw[2]);
        float tap3 = sw3 + __bfloat162float(dw[3]);
        out[(int64_t)row * C + c] = __float2bfloat16((tap0 * xt + tap1 * s2 + tap2 * s1 + tap3 * s0 + xt) * inv_3);
        s0 = s1;
        s1 = s2;
        s2 = xt;
        if (snap) {
            __hip_bfloat16* sp = snap + (int64_t)l * 3 * C;
            sp[0 * C + c] = __float2bfloat16(s0);
            sp[1 * C + c] = __float2bfloat16(s1);
            sp[2 * C + c] = __float2bfloat16(s2);
        }
    }
    state[0 * C + c] = __float2bfloat16(s0);
    state[1 * C + c] = __float2bfloat16(s1);
    state[2 * C + c] = __float2bfloat16(s2);
}

void launch_sconv_dynamic_batched(
    const __hip_bfloat16* x, const __hip_bfloat16* static_w, const __hip_bfloat16* dyn_w,
    __hip_bfloat16* state_pool, const int32_t* d_slot_ids, __hip_bfloat16* out,
    int B, int num_kv_heads, int head_dim, hipStream_t stream)
{
    int C = num_kv_heads * head_dim;
    hipLaunchKernelGGL(sconv_dynamic_batch_verify_kernel, dim3((C + 255) / 256, B), dim3(256), 0, stream,
                       x, static_w, dyn_w, state_pool, nullptr, d_slot_ids, out, B, 1, num_kv_heads, head_dim);
}

void launch_sconv_dynamic_batch_verify(
    const __hip_bfloat16* x, const __hip_bfloat16* static_w, const __hip_bfloat16* dyn_w,
    __hip_bfloat16* state_pool, __hip_bfloat16* snap_pool, const int32_t* d_slot_ids,
    __hip_bfloat16* out, int B, int L, int num_kv_heads, int head_dim, hipStream_t stream)
{
    int C = num_kv_heads * head_dim;
    hipLaunchKernelGGL(sconv_dynamic_batch_verify_kernel, dim3((C + 255) / 256, B), dim3(256), 0, stream,
                       x, static_w, dyn_w, state_pool, snap_pool, d_slot_ids, out, B, L, num_kv_heads, head_dim);
}

__global__ void attn_prep_q_r_kernel(
    __hip_bfloat16* __restrict__ Q,
    __hip_bfloat16* __restrict__ R,
    const __hip_bfloat16* __restrict__ q_scale,
    const __hip_bfloat16* __restrict__ r_scale,
    int start_pos, const int32_t* __restrict__ d_pos, int T, bool is_local,
    int n_heads, int head_dim, int d_rel,
    float qk_clip, float rel_clip, float log_n_floor, float log_alpha)
{
    int h = blockIdx.x;
    int t = blockIdx.y;
    if (h >= n_heads || t >= T) return;

    int pos = (d_pos ? *d_pos : start_pos) + t;
    float tau = 1.0f;
    if (!is_local) {
        float ratio = fmaxf(1.0f, (float)(pos + 1) / log_n_floor);
        tau = 1.0f + log_alpha * logf(ratio);
    }

    __hip_bfloat16* q_ptr = Q + ((int64_t)t * n_heads + h) * head_dim;
    const __hip_bfloat16* qs_ptr = q_scale + (int64_t)h * head_dim;
    float sum_sq = 0.0f;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float v = __bfloat162float(q_ptr[d]) * __bfloat162float(qs_ptr[d]);
        sum_sq = fmaf(v, v, sum_sq);
    }
    sum_sq = block_reduce_sum(sum_sq);
    float scale = fminf(1.0f, qk_clip / (sqrtf(sum_sq) + 1e-6f)) * tau;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float v = __bfloat162float(q_ptr[d]) * __bfloat162float(qs_ptr[d]);
        q_ptr[d] = __float2bfloat16(v * scale);
    }

    __hip_bfloat16* r_ptr = R + ((int64_t)t * n_heads + h) * d_rel;
    const __hip_bfloat16* rs_ptr = r_scale + (int64_t)h * d_rel;
    float r_sq = 0.0f;
    for (int d = threadIdx.x; d < d_rel; d += blockDim.x) {
        float v = __bfloat162float(r_ptr[d]) * __bfloat162float(rs_ptr[d]);
        r_sq = fmaf(v, v, r_sq);
    }
    r_sq = block_reduce_sum(r_sq);
    float r_sc = fminf(1.0f, rel_clip / (sqrtf(r_sq) + 1e-6f)) * tau;
    for (int d = threadIdx.x; d < d_rel; d += blockDim.x) {
        float v = __bfloat162float(r_ptr[d]) * __bfloat162float(rs_ptr[d]);
        r_ptr[d] = __float2bfloat16(v * r_sc);
    }
}

__global__ void attn_prep_kv_kernel(
    const __hip_bfloat16* __restrict__ K_in,
    const __hip_bfloat16* __restrict__ V_in,
    __hip_bfloat16* __restrict__ k_cache,
    __hip_bfloat16* __restrict__ v_cache,
    uint8_t* __restrict__ k_cache_fp8,
    uint8_t* __restrict__ v_cache_fp8,
    float* __restrict__ k_scale_fp8,
    float* __restrict__ v_scale_fp8,
    int start_pos, const int32_t* __restrict__ d_pos, int T, int cache_cap, bool is_local,
    int n_kv_heads, int head_dim, float qk_clip, float eps,
    const int32_t* __restrict__ block_table)
{
    int h = blockIdx.x;
    int t = blockIdx.y;
    if (h >= n_kv_heads || t >= T) return;

    int pos = (d_pos ? *d_pos : start_pos) + t;
    int64_t slot = is_local ? (int64_t)(pos % cache_cap) : paged_kv_pos(block_table, pos);

    const __hip_bfloat16* kin = K_in + ((int64_t)t * n_kv_heads + h) * head_dim;
    const __hip_bfloat16* vin = V_in + ((int64_t)t * n_kv_heads + h) * head_dim;

    float k_sq = 0.0f, v_sq = 0.0f;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float kv = __bfloat162float(kin[d]);
        float vv = __bfloat162float(vin[d]);
        k_sq = fmaf(kv, kv, k_sq);
        v_sq = fmaf(vv, vv, v_sq);
    }
    k_sq = block_reduce_sum(k_sq);
    v_sq = block_reduce_sum(v_sq);
    float k_sc = fminf(1.0f, qk_clip / (sqrtf(k_sq) + 1e-6f));
    float v_rstd = rsqrtf(v_sq / (float)head_dim + eps);

    if (k_cache_fp8) {
        float km = 0.0f, vm = 0.0f;
        for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
            km = fmaxf(km, fabsf(__bfloat162float(kin[d]) * k_sc));
            vm = fmaxf(vm, fabsf(__bfloat162float(vin[d]) * v_rstd));
        }
        float k_amax = block_reduce_max(km);
        float v_amax = block_reduce_max(vm);
        float ks = (k_amax > 0.0f) ? (k_amax / 448.0f) : 1.0f;
        float vs = (v_amax > 0.0f) ? (v_amax / 448.0f) : 1.0f;
        float inv_ks = 1.0f / ks, inv_vs = 1.0f / vs;
        int64_t sc_idx = slot * n_kv_heads + h;
        if (threadIdx.x == 0) {
            k_scale_fp8[sc_idx] = ks;
            v_scale_fp8[sc_idx] = vs;
        }
        uint8_t* kdst = k_cache_fp8 + sc_idx * head_dim;
        uint8_t* vdst = v_cache_fp8 + sc_idx * head_dim;
        for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
            kdst[d] = f32_to_e4m3(__bfloat162float(kin[d]) * k_sc * inv_ks);
            vdst[d] = f32_to_e4m3(__bfloat162float(vin[d]) * v_rstd * inv_vs);
        }
    } else {
        __hip_bfloat16* kdst = k_cache + (slot * n_kv_heads + h) * head_dim;
        __hip_bfloat16* vdst = v_cache + (slot * n_kv_heads + h) * head_dim;
        for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
            kdst[d] = __float2bfloat16(__bfloat162float(kin[d]) * k_sc);
            vdst[d] = __float2bfloat16(__bfloat162float(vin[d]) * v_rstd);
        }
    }
}

void launch_attn_prep(
    __hip_bfloat16* Q, const __hip_bfloat16* K_in, const __hip_bfloat16* V_in, __hip_bfloat16* R,
    const __hip_bfloat16* q_scale, const __hip_bfloat16* r_scale,
    __hip_bfloat16* k_cache, __hip_bfloat16* v_cache,
    int start_pos, const int32_t* d_pos, int T, int cache_cap, bool is_local,
    int n_heads, int n_kv_heads, int head_dim, int d_rel,
    float qk_clip, float rel_clip, float log_n_floor, float log_alpha, float eps,
    hipStream_t stream,
    uint8_t* k_cache_fp8, uint8_t* v_cache_fp8,
    float* k_scale_fp8, float* v_scale_fp8, const int32_t* block_table)
{
    hipLaunchKernelGGL(attn_prep_q_r_kernel, dim3(n_heads, T), dim3(128), 0, stream,
                       Q, R, q_scale, r_scale, start_pos, d_pos, T, is_local,
                       n_heads, head_dim, d_rel, qk_clip, rel_clip, log_n_floor, log_alpha);
    hipLaunchKernelGGL(attn_prep_kv_kernel, dim3(n_kv_heads, T), dim3(128), 0, stream,
                       K_in, V_in, k_cache, v_cache, k_cache_fp8, v_cache_fp8, k_scale_fp8, v_scale_fp8,
                       start_pos, d_pos, T, cache_cap, is_local, n_kv_heads, head_dim, qk_clip, eps, block_table);
}

__global__ void attn_prep_q_r_batched_kernel(
    __hip_bfloat16* __restrict__ Q,
    __hip_bfloat16* __restrict__ R,
    const __hip_bfloat16* __restrict__ q_scale,
    const __hip_bfloat16* __restrict__ r_scale,
    const int32_t* __restrict__ d_positions,
    int B, int L, bool is_local,
    int n_heads, int head_dim, int d_rel,
    float qk_clip, float rel_clip, float log_n_floor, float log_alpha)
{
    int h = blockIdx.x;
    int row = blockIdx.y;
    if (h >= n_heads || row >= B * L) return;
    int b = row / L;
    int l = row - b * L;
    int pos = d_positions[b] + l;
    float tau = 1.0f;
    if (!is_local) {
        float ratio = fmaxf(1.0f, (float)(pos + 1) / log_n_floor);
        tau = 1.0f + log_alpha * logf(ratio);
    }

    __hip_bfloat16* q_ptr = Q + ((int64_t)row * n_heads + h) * head_dim;
    const __hip_bfloat16* qs_ptr = q_scale + (int64_t)h * head_dim;
    float sum_sq = 0.0f;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float v = __bfloat162float(q_ptr[d]) * __bfloat162float(qs_ptr[d]);
        sum_sq = fmaf(v, v, sum_sq);
    }
    sum_sq = block_reduce_sum(sum_sq);
    float scale = fminf(1.0f, qk_clip / (sqrtf(sum_sq) + 1e-6f)) * tau;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float v = __bfloat162float(q_ptr[d]) * __bfloat162float(qs_ptr[d]);
        q_ptr[d] = __float2bfloat16(v * scale);
    }

    __hip_bfloat16* r_ptr = R + ((int64_t)row * n_heads + h) * d_rel;
    const __hip_bfloat16* rs_ptr = r_scale + (int64_t)h * d_rel;
    float r_sq = 0.0f;
    for (int d = threadIdx.x; d < d_rel; d += blockDim.x) {
        float v = __bfloat162float(r_ptr[d]) * __bfloat162float(rs_ptr[d]);
        r_sq = fmaf(v, v, r_sq);
    }
    r_sq = block_reduce_sum(r_sq);
    float r_sc = fminf(1.0f, rel_clip / (sqrtf(r_sq) + 1e-6f)) * tau;
    for (int d = threadIdx.x; d < d_rel; d += blockDim.x) {
        float v = __bfloat162float(r_ptr[d]) * __bfloat162float(rs_ptr[d]);
        r_ptr[d] = __float2bfloat16(v * r_sc);
    }
}

__global__ void attn_prep_kv_batched_kernel(
    const __hip_bfloat16* __restrict__ K_in,
    const __hip_bfloat16* __restrict__ V_in,
    __hip_bfloat16* __restrict__ k_cache_pool,
    __hip_bfloat16* __restrict__ v_cache_pool,
    uint8_t* __restrict__ k_cache_fp8_pool,
    uint8_t* __restrict__ v_cache_fp8_pool,
    float* __restrict__ k_scale_fp8_pool,
    float* __restrict__ v_scale_fp8_pool,
    const int32_t* __restrict__ d_slot_ids,
    const int32_t* __restrict__ d_positions,
    int B, int L, int cache_cap, bool is_local,
    int n_kv_heads, int head_dim, float qk_clip, float eps,
    const int32_t* __restrict__ block_tables, int max_blocks_per_seq)
{
    int h = blockIdx.x;
    int row = blockIdx.y;
    if (h >= n_kv_heads || row >= B * L) return;
    int b = row / L;
    int l = row - b * L;
    int slot_id = d_slot_ids[b];
    int pos = d_positions[b] + l;

    int64_t kv_pos;
    if (is_local) {
        kv_pos = (int64_t)slot_id * cache_cap + (pos % cache_cap);
    } else {
        const int32_t* bt = block_tables ? (block_tables + (int64_t)slot_id * max_blocks_per_seq) : nullptr;
        kv_pos = bt ? paged_kv_pos(bt, pos) : ((int64_t)slot_id * cache_cap + pos);
    }

    const __hip_bfloat16* kin = K_in + ((int64_t)row * n_kv_heads + h) * head_dim;
    const __hip_bfloat16* vin = V_in + ((int64_t)row * n_kv_heads + h) * head_dim;

    float k_sq = 0.0f, v_sq = 0.0f;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float kv = __bfloat162float(kin[d]);
        float vv = __bfloat162float(vin[d]);
        k_sq = fmaf(kv, kv, k_sq);
        v_sq = fmaf(vv, vv, v_sq);
    }
    k_sq = block_reduce_sum(k_sq);
    v_sq = block_reduce_sum(v_sq);
    float k_sc = fminf(1.0f, qk_clip / (sqrtf(k_sq) + 1e-6f));
    float v_rstd = rsqrtf(v_sq / (float)head_dim + eps);

    if (k_cache_fp8_pool) {
        float km = 0.0f, vm = 0.0f;
        for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
            km = fmaxf(km, fabsf(__bfloat162float(kin[d]) * k_sc));
            vm = fmaxf(vm, fabsf(__bfloat162float(vin[d]) * v_rstd));
        }
        float k_amax = block_reduce_max(km);
        float v_amax = block_reduce_max(vm);
        float ks = (k_amax > 0.0f) ? (k_amax / 448.0f) : 1.0f;
        float vs = (v_amax > 0.0f) ? (v_amax / 448.0f) : 1.0f;
        float inv_ks = 1.0f / ks, inv_vs = 1.0f / vs;
        int64_t sc_idx = kv_pos * n_kv_heads + h;
        if (threadIdx.x == 0) {
            k_scale_fp8_pool[sc_idx] = ks;
            v_scale_fp8_pool[sc_idx] = vs;
        }
        uint8_t* kdst = k_cache_fp8_pool + sc_idx * head_dim;
        uint8_t* vdst = v_cache_fp8_pool + sc_idx * head_dim;
        for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
            kdst[d] = f32_to_e4m3(__bfloat162float(kin[d]) * k_sc * inv_ks);
            vdst[d] = f32_to_e4m3(__bfloat162float(vin[d]) * v_rstd * inv_vs);
        }
    } else {
        __hip_bfloat16* kdst = k_cache_pool + (kv_pos * n_kv_heads + h) * head_dim;
        __hip_bfloat16* vdst = v_cache_pool + (kv_pos * n_kv_heads + h) * head_dim;
        for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
            kdst[d] = __float2bfloat16(__bfloat162float(kin[d]) * k_sc);
            vdst[d] = __float2bfloat16(__bfloat162float(vin[d]) * v_rstd);
        }
    }
}

void launch_attn_prep_batched(
    __hip_bfloat16* Q, const __hip_bfloat16* K_in, const __hip_bfloat16* V_in, __hip_bfloat16* R,
    const __hip_bfloat16* q_scale, const __hip_bfloat16* r_scale,
    __hip_bfloat16* k_cache_pool, __hip_bfloat16* v_cache_pool,
    const int32_t* d_slot_ids, const int32_t* d_positions,
    int B, int L, int cache_cap, bool is_local,
    int n_heads, int n_kv_heads, int head_dim, int d_rel,
    float qk_clip, float rel_clip, float log_n_floor, float log_alpha, float eps,
    hipStream_t stream,
    uint8_t* k_cache_fp8_pool, uint8_t* v_cache_fp8_pool,
    float* k_scale_fp8_pool, float* v_scale_fp8_pool,
    const int32_t* block_tables, int max_blocks_per_seq)
{
    hipLaunchKernelGGL(attn_prep_q_r_batched_kernel, dim3(n_heads, B * L), dim3(128), 0, stream,
                       Q, R, q_scale, r_scale, d_positions, B, L, is_local,
                       n_heads, head_dim, d_rel, qk_clip, rel_clip, log_n_floor, log_alpha);
    hipLaunchKernelGGL(attn_prep_kv_batched_kernel, dim3(n_kv_heads, B * L), dim3(128), 0, stream,
                       K_in, V_in, k_cache_pool, v_cache_pool,
                       k_cache_fp8_pool, v_cache_fp8_pool, k_scale_fp8_pool, v_scale_fp8_pool,
                       d_slot_ids, d_positions, B, L, cache_cap, is_local,
                       n_kv_heads, head_dim, qk_clip, eps, block_tables, max_blocks_per_seq);
}

__global__ void attention_general_kernel(
    const __hip_bfloat16* __restrict__ Q,
    const __hip_bfloat16* __restrict__ k_cache,
    const __hip_bfloat16* __restrict__ v_cache,
    const uint8_t* __restrict__ k_cache_fp8,
    const uint8_t* __restrict__ v_cache_fp8,
    const float* __restrict__ k_scale_fp8,
    const float* __restrict__ v_scale_fp8,
    const __hip_bfloat16* __restrict__ rel_logits,
    const __hip_bfloat16* __restrict__ gate,
    const __hip_bfloat16* __restrict__ sinks,
    __hip_bfloat16* __restrict__ out,
    int start_pos, const int32_t* __restrict__ d_pos, int T, int cache_cap, bool is_local, int window_size,
    int n_heads, int n_kv_heads, int head_dim, int rel_extent,
    const int32_t* __restrict__ block_table)
{
    int h = blockIdx.x;
    int t = blockIdx.y;
    if (h >= n_heads || t >= T) return;

    int q_pos = (d_pos ? *d_pos : start_pos) + t;
    int k_start = is_local ? max(0, q_pos - window_size + 1) : 0;
    int k_end = q_pos + 1;
    int kv_h = h / (n_heads / n_kv_heads);

    const __hip_bfloat16* q_ptr = Q + ((int64_t)t * n_heads + h) * head_dim;
    const __hip_bfloat16* r_ptr = rel_logits + ((int64_t)t * n_heads + h) * rel_extent;
    const float inv_sqrt_d = rsqrtf((float)head_dim);

    int d = threadIdx.x;
    float qv = (d < head_dim) ? __bfloat162float(q_ptr[d]) : 0.0f;
    float m_val = __bfloat162float(sinks[(int64_t)t * n_heads + h]);
    float l_val = 1.0f;
    float acc = 0.0f;

    int kv_stride = n_kv_heads * head_dim;
    for (int kp = k_start; kp < k_end; ++kp) {
        int64_t slot = is_local ? (int64_t)(kp % cache_cap) : paged_kv_pos(block_table, kp);
        float kv_val = 0.0f;
        float vv_val = 0.0f;
        if (k_cache_fp8) {
            int64_t sc_idx = slot * n_kv_heads + kv_h;
            float ks = k_scale_fp8[sc_idx];
            float vs = v_scale_fp8[sc_idx];
            if (d < head_dim) {
                kv_val = e4m3_to_f32(k_cache_fp8[sc_idx * head_dim + d]) * ks;
                vv_val = e4m3_to_f32(v_cache_fp8[sc_idx * head_dim + d]) * vs;
            }
        } else {
            const __hip_bfloat16* k_ptr = k_cache + slot * kv_stride + kv_h * head_dim;
            const __hip_bfloat16* v_ptr = v_cache + slot * kv_stride + kv_h * head_dim;
            if (d < head_dim) {
                kv_val = __bfloat162float(k_ptr[d]);
                vv_val = __bfloat162float(v_ptr[d]);
            }
        }
        float dot = block_reduce_sum(qv * kv_val) * inv_sqrt_d;
        int dist = q_pos - kp;
        if (dist >= 0 && dist < rel_extent) {
            dot += __bfloat162float(r_ptr[dist]);
        }
        float m_new = fmaxf(m_val, dot);
        float alpha = expf(m_val - m_new);
        float p = expf(dot - m_new);
        l_val = l_val * alpha + p;
        acc = acc * alpha + p * vv_val;
        m_val = m_new;
    }

    if (d < head_dim) {
        const __hip_bfloat16* g_ptr = gate + ((int64_t)t * n_heads + h) * head_dim;
        __hip_bfloat16* o_ptr = out + ((int64_t)t * n_heads + h) * head_dim;
        float gv = __bfloat162float(g_ptr[d]);
        float sig = 1.0f / (1.0f + expf(-gv));
        o_ptr[d] = __float2bfloat16((acc / l_val) * sig);
    }
}

void launch_attention(
    const __hip_bfloat16* Q,
    const __hip_bfloat16* k_cache, const __hip_bfloat16* v_cache,
    const __hip_bfloat16* rel_logits, const __hip_bfloat16* gate, const __hip_bfloat16* sinks,
    __hip_bfloat16* out, float*,
    int start_pos, const int32_t* d_pos, int T, int cache_cap, bool is_local, int window_size,
    int n_heads, int n_kv_heads, int head_dim, int rel_extent, hipStream_t stream,
    const uint8_t* k_cache_fp8, const uint8_t* v_cache_fp8,
    const float* k_scale_fp8, const float* v_scale_fp8, const int32_t* block_table)
{
    hipLaunchKernelGGL(attention_general_kernel, dim3(n_heads, T), dim3(head_dim), 0, stream,
                       Q, k_cache, v_cache, k_cache_fp8, v_cache_fp8, k_scale_fp8, v_scale_fp8,
                       rel_logits, gate, sinks, out, start_pos, d_pos, T, cache_cap, is_local,
                       window_size, n_heads, n_kv_heads, head_dim, rel_extent, block_table);
}

__global__ void attention_batched_kernel(
    const __hip_bfloat16* __restrict__ Q,
    const __hip_bfloat16* __restrict__ k_cache_pool,
    const __hip_bfloat16* __restrict__ v_cache_pool,
    const uint8_t* __restrict__ k_cache_fp8_pool,
    const uint8_t* __restrict__ v_cache_fp8_pool,
    const float* __restrict__ k_scale_fp8_pool,
    const float* __restrict__ v_scale_fp8_pool,
    const __hip_bfloat16* __restrict__ rel_logits,
    const __hip_bfloat16* __restrict__ gate,
    const __hip_bfloat16* __restrict__ sinks,
    __hip_bfloat16* __restrict__ out,
    const int32_t* __restrict__ d_slot_ids,
    const int32_t* __restrict__ d_positions,
    int B, int L, int cache_cap, bool is_local, int window_size,
    int n_heads, int n_kv_heads, int head_dim, int rel_extent,
    const int32_t* __restrict__ block_tables, int max_blocks_per_seq)
{
    int h = blockIdx.x;
    int row = blockIdx.y;
    if (h >= n_heads || row >= B * L) return;
    int b = row / L;
    int l = row - b * L;
    int slot_id = d_slot_ids[b];
    int q_pos = d_positions[b] + l;
    int k_start = is_local ? max(0, q_pos - window_size + 1) : 0;
    int k_end = q_pos + 1;
    int kv_h = h / (n_heads / n_kv_heads);

    const __hip_bfloat16* q_ptr = Q + ((int64_t)row * n_heads + h) * head_dim;
    const __hip_bfloat16* r_ptr = rel_logits + ((int64_t)row * n_heads + h) * rel_extent;
    const int32_t* bt = (!is_local && block_tables) ? (block_tables + (int64_t)slot_id * max_blocks_per_seq) : nullptr;
    const float inv_sqrt_d = rsqrtf((float)head_dim);

    int d = threadIdx.x;
    float qv = (d < head_dim) ? __bfloat162float(q_ptr[d]) : 0.0f;
    float m_val = __bfloat162float(sinks[(int64_t)row * n_heads + h]);
    float l_val = 1.0f;
    float acc = 0.0f;

    int kv_stride = n_kv_heads * head_dim;
    for (int kp = k_start; kp < k_end; ++kp) {
        int64_t kv_pos = is_local
            ? ((int64_t)slot_id * cache_cap + (kp % cache_cap))
            : (bt ? paged_kv_pos(bt, kp) : ((int64_t)slot_id * cache_cap + kp));
        float kv_val = 0.0f;
        float vv_val = 0.0f;
        if (k_cache_fp8_pool) {
            int64_t sc_idx = kv_pos * n_kv_heads + kv_h;
            float ks = k_scale_fp8_pool[sc_idx];
            float vs = v_scale_fp8_pool[sc_idx];
            if (d < head_dim) {
                kv_val = e4m3_to_f32(k_cache_fp8_pool[sc_idx * head_dim + d]) * ks;
                vv_val = e4m3_to_f32(v_cache_fp8_pool[sc_idx * head_dim + d]) * vs;
            }
        } else {
            const __hip_bfloat16* k_ptr = k_cache_pool + kv_pos * kv_stride + kv_h * head_dim;
            const __hip_bfloat16* v_ptr = v_cache_pool + kv_pos * kv_stride + kv_h * head_dim;
            if (d < head_dim) {
                kv_val = __bfloat162float(k_ptr[d]);
                vv_val = __bfloat162float(v_ptr[d]);
            }
        }
        float dot = block_reduce_sum(qv * kv_val) * inv_sqrt_d;
        int dist = q_pos - kp;
        if (dist >= 0 && dist < rel_extent) {
            dot += __bfloat162float(r_ptr[dist]);
        }
        float m_new = fmaxf(m_val, dot);
        float alpha = expf(m_val - m_new);
        float p = expf(dot - m_new);
        l_val = l_val * alpha + p;
        acc = acc * alpha + p * vv_val;
        m_val = m_new;
    }

    if (d < head_dim) {
        const __hip_bfloat16* g_ptr = gate + ((int64_t)row * n_heads + h) * head_dim;
        __hip_bfloat16* o_ptr = out + ((int64_t)row * n_heads + h) * head_dim;
        float gv = __bfloat162float(g_ptr[d]);
        float sig = 1.0f / (1.0f + expf(-gv));
        o_ptr[d] = __float2bfloat16((acc / l_val) * sig);
    }
}

void launch_attention_batched(
    const __hip_bfloat16* Q,
    const __hip_bfloat16* k_cache_pool, const __hip_bfloat16* v_cache_pool,
    const __hip_bfloat16* rel_logits, const __hip_bfloat16* gate, const __hip_bfloat16* sinks,
    __hip_bfloat16* out, const int32_t* d_slot_ids, const int32_t* d_positions,
    int B, int L, int cache_cap, bool is_local, int window_size,
    int n_heads, int n_kv_heads, int head_dim, int rel_extent, hipStream_t stream,
    const uint8_t* k_cache_fp8_pool, const uint8_t* v_cache_fp8_pool,
    const float* k_scale_fp8_pool, const float* v_scale_fp8_pool,
    const int32_t* block_tables, int max_blocks_per_seq)
{
    hipLaunchKernelGGL(attention_batched_kernel, dim3(n_heads, B * L), dim3(head_dim), 0, stream,
                       Q, k_cache_pool, v_cache_pool, k_cache_fp8_pool, v_cache_fp8_pool,
                       k_scale_fp8_pool, v_scale_fp8_pool, rel_logits, gate, sinks, out,
                       d_slot_ids, d_positions, B, L, cache_cap, is_local, window_size,
                       n_heads, n_kv_heads, head_dim, rel_extent, block_tables, max_blocks_per_seq);
}

__global__ void moe_router_logits_kernel(
    const __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ weight,
    float* __restrict__ logits,
    int T, int D, int E)
{
    int e = blockIdx.x;
    int t = blockIdx.y;
    if (e >= E || t >= T) return;
    const __hip_bfloat16* xp = x + (int64_t)t * D;
    const __hip_bfloat16* wp = weight + (int64_t)e * D;
    float acc = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        acc = fmaf(__bfloat162float(xp[d]), __bfloat162float(wp[d]), acc);
    }
    acc = block_reduce_sum(acc);
    if (threadIdx.x == 0) {
        logits[(int64_t)t * E + e] = acc;
    }
}

__global__ void moe_router_topk_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    int T, int E, int K, float route_scale)
{
    int t = blockIdx.x;
    if (t >= T || threadIdx.x != 0) return;
    const float* lp = logits + (int64_t)t * E;
    float scores[256];
    float probs[256];
    for (int e = 0; e < E; ++e) {
        float p = 1.0f / (1.0f + expf(-lp[e]));
        probs[e] = p;
        scores[e] = p + bias[e];
    }
    int32_t chosen[16];
    float w[16];
    float sum_w = 0.0f;
    for (int k = 0; k < K; ++k) {
        int best_e = 0;
        float best_s = -1e30f;
        for (int e = 0; e < E; ++e) {
            if (scores[e] > best_s) {
                best_s = scores[e];
                best_e = e;
            }
        }
        chosen[k] = best_e;
        w[k] = probs[best_e];
        sum_w += w[k];
        scores[best_e] = -1e30f;
    }
    float inv_sum = route_scale / fmaxf(sum_w, 1e-20f);
    for (int k = 0; k < K; ++k) {
        topk_ids[(int64_t)t * K + k] = chosen[k];
        topk_weights[(int64_t)t * K + k] = w[k] * inv_sum;
    }
}

void launch_moe_router(
    const __hip_bfloat16* x, const __hip_bfloat16* weight, const float* bias,
    float* logits_scratch, int32_t* topk_ids, float* topk_weights,
    int T, int D, int E, int K, float route_scale, hipStream_t stream)
{
    hipLaunchKernelGGL(moe_router_logits_kernel, dim3(E, T), dim3(256), 0, stream, x, weight, logits_scratch, T, D, E);
    hipLaunchKernelGGL(moe_router_topk_kernel, dim3(T), dim3(1), 0, stream,
                       logits_scratch, bias, topk_ids, topk_weights, T, E, K, route_scale);
}

__global__ void moe_nvfp4_w13_kernel(
    const __hip_bfloat16* __restrict__ x,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    const uint8_t* __restrict__ w13_u8,
    const uint8_t* __restrict__ w13_scale,
    const float* __restrict__ w13_amax,
    const float* __restrict__ w13_denom,
    float* __restrict__ act_out,
    int T, int D, int inter, int K, float gate_cap, float up_cap)
{
    int tk = blockIdx.y;
    int t = tk / K;
    int expert = topk_ids[tk];
    float gamma = topk_weights[tk];

    int j = blockIdx.x;
    if (j >= inter) return;

    float gscale = w13_amax[expert] / w13_denom[0];
    int row_g = 2 * j;
    int row_u = 2 * j + 1;
    int64_t half_D = D >> 1;
    int64_t scale_D = D >> 4;

    const uint8_t* wg = w13_u8 + ((int64_t)expert * (2 * inter) + row_g) * half_D;
    const uint8_t* wu = w13_u8 + ((int64_t)expert * (2 * inter) + row_u) * half_D;
    const uint8_t* sg = w13_scale + ((int64_t)expert * (2 * inter) + row_g) * scale_D;
    const uint8_t* su = w13_scale + ((int64_t)expert * (2 * inter) + row_u) * scale_D;
    const __hip_bfloat16* xr = x + (int64_t)t * D;

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (int blk = threadIdx.x; blk < scale_D; blk += blockDim.x) {
        float bsg = e4m3_to_f32(sg[blk]);
        float bsu = e4m3_to_f32(su[blk]);
        float lg = 0.0f, lu = 0.0f;
        const uint8_t* wgb = wg + blk * 8;
        const uint8_t* wub = wu + blk * 8;
        const __hip_bfloat16* xb = xr + blk * 16;
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            float x0 = __bfloat162float(xb[b * 2]);
            float x1 = __bfloat162float(xb[b * 2 + 1]);
            float2 gf = e2m1x2_to_f32x2(wgb[b]);
            float2 uf = e2m1x2_to_f32x2(wub[b]);
            lg = fmaf(gf.x, x0, fmaf(gf.y, x1, lg));
            lu = fmaf(uf.x, x0, fmaf(uf.y, x1, lu));
        }
        acc_g = fmaf(lg, bsg, acc_g);
        acc_u = fmaf(lu, bsu, acc_u);
    }
    acc_g = block_reduce_sum(acc_g) * gscale;
    acc_u = block_reduce_sum(acc_u) * gscale;

    if (threadIdx.x == 0) {
        float sig = 1.0f / (1.0f + expf(-acc_g));
        float g_cap = tanhf(acc_g / gate_cap) * gate_cap;
        float u_cap = tanhf(acc_u / up_cap) * up_cap;
        float y = (g_cap * sig * u_cap) * gamma;
        act_out[(int64_t)tk * inter + j] = __bfloat162float(__float2bfloat16(y));
    }
}

__global__ void moe_nvfp4_w2_kernel(
    const float* __restrict__ act_in,
    const int32_t* __restrict__ topk_ids,
    const uint8_t* __restrict__ w2_u8,
    const uint8_t* __restrict__ w2_scale,
    const float* __restrict__ w2_amax,
    const float* __restrict__ w2_denom,
    __hip_bfloat16* __restrict__ out,
    int T, int D, int inter, int K)
{
    int d = blockIdx.x;
    int t = blockIdx.y;
    if (d >= D || t >= T) return;

    float inv_denom = 1.0f / w2_denom[0];
    int64_t half_I = inter >> 1;
    int64_t scale_I = inter >> 4;

    float total = 0.0f;
    for (int k = 0; k < K; ++k) {
        int tk = t * K + k;
        int expert = topk_ids[tk];
        float gscale = w2_amax[expert] * inv_denom;
        const uint8_t* w2r = w2_u8 + ((int64_t)expert * D + d) * half_I;
        const uint8_t* s2r = w2_scale + ((int64_t)expert * D + d) * scale_I;
        const float* ar = act_in + (int64_t)tk * inter;

        float acc = 0.0f;
        for (int blk = threadIdx.x; blk < scale_I; blk += blockDim.x) {
            float bs = e4m3_to_f32(s2r[blk]);
            const uint8_t* wb = w2r + blk * 8;
            const float* ab = ar + blk * 16;
            float loc = 0.0f;
            #pragma unroll
            for (int b = 0; b < 8; ++b) {
                float2 wf = e2m1x2_to_f32x2(wb[b]);
                loc = fmaf(wf.x, ab[b * 2], fmaf(wf.y, ab[b * 2 + 1], loc));
            }
            acc = fmaf(loc, bs, acc);
        }
        acc = block_reduce_sum(acc) * gscale;
        if (threadIdx.x == 0) total += acc;
    }
    if (threadIdx.x == 0) {
        out[(int64_t)t * D + d] = __float2bfloat16(total);
    }
}

void launch_moe_nvfp4(
    const __hip_bfloat16* x, const int32_t* topk_ids, const float* topk_weights,
    const uint8_t* w13_u8, const uint8_t* w13_scale_e4m3, const float* w13_amax, const float* w13_denom,
    const uint8_t* w2_u8, const uint8_t* w2_scale_e4m3, const float* w2_amax, const float* w2_denom,
    float* act_scratch, __hip_bfloat16* out,
    int T, int D, int inter, int K, float gate_cap, float up_cap, hipStream_t stream)
{
    hipLaunchKernelGGL(moe_nvfp4_w13_kernel, dim3(inter, T * K), dim3(64), 0, stream,
                       x, topk_ids, topk_weights, w13_u8, w13_scale_e4m3, w13_amax, w13_denom,
                       act_scratch, T, D, inter, K, gate_cap, up_cap);
    hipLaunchKernelGGL(moe_nvfp4_w2_kernel, dim3(D, T), dim3(64), 0, stream,
                       act_scratch, topk_ids, w2_u8, w2_scale_e4m3, w2_amax, w2_denom,
                       out, T, D, inter, K);
}

__global__ void moe_mxfp8_w13_kernel(
    const __hip_bfloat16* __restrict__ x,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    const uint8_t* __restrict__ w13_e4m3,
    const uint8_t* __restrict__ w13_scale_ue8m0,
    float* __restrict__ act_out,
    int T, int D, int inter, int K, float gate_cap, float up_cap)
{
    int tk = blockIdx.y;
    int t = tk / K;
    int expert = topk_ids[tk];
    float gamma = topk_weights[tk];
    int j = blockIdx.x;
    if (j >= inter) return;

    int row_g = 2 * j;
    int row_u = 2 * j + 1;
    int64_t scale_D = D >> 5;
    const uint8_t* wg = w13_e4m3 + ((int64_t)expert * (2 * inter) + row_g) * D;
    const uint8_t* wu = w13_e4m3 + ((int64_t)expert * (2 * inter) + row_u) * D;
    const uint8_t* sg = w13_scale_ue8m0 + ((int64_t)expert * (2 * inter) + row_g) * scale_D;
    const uint8_t* su = w13_scale_ue8m0 + ((int64_t)expert * (2 * inter) + row_u) * scale_D;
    const __hip_bfloat16* xr = x + (int64_t)t * D;

    float acc_g = 0.0f, acc_u = 0.0f;
    for (int blk = threadIdx.x; blk < scale_D; blk += blockDim.x) {
        float bsg = ue8m0_to_f32(sg[blk]);
        float bsu = ue8m0_to_f32(su[blk]);
        float lg = 0.0f, lu = 0.0f;
        const uint8_t* wgb = wg + blk * 32;
        const uint8_t* wub = wu + blk * 32;
        const __hip_bfloat16* xb = xr + blk * 32;
        for (int i = 0; i < 32; ++i) {
            float xv = __bfloat162float(xb[i]);
            lg = fmaf(e4m3_to_f32(wgb[i]), xv, lg);
            lu = fmaf(e4m3_to_f32(wub[i]), xv, lu);
        }
        acc_g = fmaf(lg, bsg, acc_g);
        acc_u = fmaf(lu, bsu, acc_u);
    }
    acc_g = block_reduce_sum(acc_g);
    acc_u = block_reduce_sum(acc_u);
    if (threadIdx.x == 0) {
        float sig = 1.0f / (1.0f + expf(-acc_g));
        float g_cap = tanhf(acc_g / gate_cap) * gate_cap;
        float u_cap = tanhf(acc_u / up_cap) * up_cap;
        float y = (g_cap * sig * u_cap) * gamma;
        act_out[(int64_t)tk * inter + j] = __bfloat162float(__float2bfloat16(y));
    }
}

__global__ void moe_mxfp8_w2_kernel(
    const float* __restrict__ act_in,
    const int32_t* __restrict__ topk_ids,
    const uint8_t* __restrict__ w2_e4m3,
    const uint8_t* __restrict__ w2_scale_ue8m0,
    __hip_bfloat16* __restrict__ out,
    int T, int D, int inter, int K)
{
    int d = blockIdx.x;
    int t = blockIdx.y;
    if (d >= D || t >= T) return;

    int64_t scale_I = inter >> 5;
    float total = 0.0f;
    for (int k = 0; k < K; ++k) {
        int tk = t * K + k;
        int expert = topk_ids[tk];
        const uint8_t* w2r = w2_e4m3 + ((int64_t)expert * D + d) * inter;
        const uint8_t* s2r = w2_scale_ue8m0 + ((int64_t)expert * D + d) * scale_I;
        const float* ar = act_in + (int64_t)tk * inter;
        float acc = 0.0f;
        for (int blk = threadIdx.x; blk < scale_I; blk += blockDim.x) {
            float bs = ue8m0_to_f32(s2r[blk]);
            const uint8_t* wb = w2r + blk * 32;
            const float* ab = ar + blk * 32;
            float loc = 0.0f;
            for (int i = 0; i < 32; ++i) {
                loc = fmaf(e4m3_to_f32(wb[i]), ab[i], loc);
            }
            acc = fmaf(loc, bs, acc);
        }
        acc = block_reduce_sum(acc);
        if (threadIdx.x == 0) total += acc;
    }
    if (threadIdx.x == 0) {
        out[(int64_t)t * D + d] = __float2bfloat16(total);
    }
}

void launch_moe_mxfp8(
    const __hip_bfloat16* x, const int32_t* topk_ids, const float* topk_weights,
    const uint8_t* w13_e4m3, const uint8_t* w13_scale_ue8m0,
    const uint8_t* w2_e4m3, const uint8_t* w2_scale_ue8m0,
    float* act_scratch, __hip_bfloat16* out,
    int T, int D, int inter, int K, float gate_cap, float up_cap, hipStream_t stream)
{
    hipLaunchKernelGGL(moe_mxfp8_w13_kernel, dim3(inter, T * K), dim3(64), 0, stream,
                       x, topk_ids, topk_weights, w13_e4m3, w13_scale_ue8m0,
                       act_scratch, T, D, inter, K, gate_cap, up_cap);
    hipLaunchKernelGGL(moe_mxfp8_w2_kernel, dim3(D, T), dim3(64), 0, stream,
                       act_scratch, topk_ids, w2_e4m3, w2_scale_ue8m0, out, T, D, inter, K);
}

__global__ void dequant_nvfp4_matrix_kernel(
    const uint8_t* __restrict__ w_u8,
    const uint8_t* __restrict__ scale_e4m3,
    const float* __restrict__ amax_ptr,
    const float* __restrict__ denom_ptr,
    int expert, __hip_bfloat16* __restrict__ out_bf16, int N, int K)
{
    int64_t half_K = K >> 1;
    int64_t scale_K = K >> 4;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total_pairs = (int64_t)N * half_K;
    if (idx >= total_pairs) return;
    int row = (int)(idx / half_K);
    int col_pair = (int)(idx - (int64_t)row * half_K);
    int blk = col_pair >> 3;
    float gscale = amax_ptr[expert] / denom_ptr[0];
    uint8_t byte_v = w_u8[((int64_t)expert * N + row) * half_K + col_pair];
    float bs = e4m3_to_f32(scale_e4m3[((int64_t)expert * N + row) * scale_K + blk]) * gscale;
    float2 f2 = e2m1x2_to_f32x2(byte_v);
    out_bf16[(int64_t)row * K + col_pair * 2] = __float2bfloat16(f2.x * bs);
    out_bf16[(int64_t)row * K + col_pair * 2 + 1] = __float2bfloat16(f2.y * bs);
}

void launch_dequant_nvfp4_matrix(
    const uint8_t* w_u8, const uint8_t* scale_e4m3,
    const float* amax_ptr, const float* denom_ptr, int expert,
    __hip_bfloat16* out_bf16, int N, int K, hipStream_t stream)
{
    int64_t total_pairs = (int64_t)N * (K >> 1);
    hipLaunchKernelGGL(dequant_nvfp4_matrix_kernel, dim3((unsigned)((total_pairs + 255) / 256)), dim3(256), 0, stream,
                       w_u8, scale_e4m3, amax_ptr, denom_ptr, expert, out_bf16, N, K);
}

__global__ void dequant_mxfp8_matrix_kernel(
    const uint8_t* __restrict__ w_e4m3,
    const uint8_t* __restrict__ scale_ue8m0,
    int expert, __hip_bfloat16* __restrict__ out_bf16, int N, int K)
{
    int64_t scale_K = K >> 5;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)N * K;
    if (idx >= total) return;
    int row = (int)(idx / K);
    int col = (int)(idx - (int64_t)row * K);
    int blk = col >> 5;
    float bs = ue8m0_to_f32(scale_ue8m0[((int64_t)expert * N + row) * scale_K + blk]);
    float v = e4m3_to_f32(w_e4m3[((int64_t)expert * N + row) * K + col]);
    out_bf16[idx] = __float2bfloat16(v * bs);
}

void launch_dequant_mxfp8_matrix(
    const uint8_t* w_e4m3, const uint8_t* scale_ue8m0, int expert,
    __hip_bfloat16* out_bf16, int N, int K, hipStream_t stream)
{
    int64_t total = (int64_t)N * K;
    hipLaunchKernelGGL(dequant_mxfp8_matrix_kernel, dim3((unsigned)((total + 255) / 256)), dim3(256), 0, stream,
                       w_e4m3, scale_ue8m0, expert, out_bf16, N, K);
}

__global__ void gather_bf16_kernel(
    const __hip_bfloat16* __restrict__ src, const int32_t* __restrict__ idx,
    __hip_bfloat16* __restrict__ dst, int M, int D)
{
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    int m = blockIdx.y;
    if (m >= M || d >= D) return;
    dst[(int64_t)m * D + d] = src[(int64_t)idx[m] * D + d];
}

void launch_gather_bf16(
    const __hip_bfloat16* src, const int32_t* idx, __hip_bfloat16* dst,
    int M, int D, hipStream_t stream)
{
    hipLaunchKernelGGL(gather_bf16_kernel, dim3((D + 255) / 256, M), dim3(256), 0, stream, src, idx, dst, M, D);
}

__global__ void swiglu_softcap_bf16_kernel(
    const __hip_bfloat16* __restrict__ gate_up, const float* __restrict__ gammas,
    __hip_bfloat16* __restrict__ act_out, int M, int inter, float gate_cap, float up_cap)
{
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int m = blockIdx.y;
    if (m >= M || j >= inter) return;
    float g = __bfloat162float(gate_up[(int64_t)m * (2 * inter) + 2 * j]);
    float u = __bfloat162float(gate_up[(int64_t)m * (2 * inter) + 2 * j + 1]);
    float sig = 1.0f / (1.0f + expf(-g));
    float gc = tanhf(g / gate_cap) * gate_cap;
    float uc = tanhf(u / up_cap) * up_cap;
    act_out[(int64_t)m * inter + j] = __float2bfloat16((gc * sig * uc) * gammas[m]);
}

void launch_swiglu_softcap_bf16(
    const __hip_bfloat16* gate_up, const float* gammas, __hip_bfloat16* act_out,
    int M, int inter, float gate_cap, float up_cap, hipStream_t stream)
{
    hipLaunchKernelGGL(swiglu_softcap_bf16_kernel, dim3((inter + 255) / 256, M), dim3(256), 0, stream,
                       gate_up, gammas, act_out, M, inter, gate_cap, up_cap);
}

__global__ void scatter_add_bf16_to_fp32_kernel(
    const __hip_bfloat16* __restrict__ src, const int32_t* __restrict__ idx,
    float* __restrict__ dst_fp32, int M, int D)
{
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    int m = blockIdx.y;
    if (m >= M || d >= D) return;
    atomicAdd(dst_fp32 + (int64_t)idx[m] * D + d, __bfloat162float(src[(int64_t)m * D + d]));
}

void launch_scatter_add_bf16_to_fp32(
    const __hip_bfloat16* src, const int32_t* idx, float* dst_fp32,
    int M, int D, hipStream_t stream)
{
    hipLaunchKernelGGL(scatter_add_bf16_to_fp32_kernel, dim3((D + 255) / 256, M), dim3(256), 0, stream,
                       src, idx, dst_fp32, M, D);
}

__global__ void fp32_to_bf16_kernel(const float* __restrict__ src, __hip_bfloat16* __restrict__ dst, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) dst[i] = __float2bfloat16(src[i]);
}

void launch_fp32_to_bf16(const float* src, __hip_bfloat16* dst, int N, hipStream_t stream) {
    hipLaunchKernelGGL(fp32_to_bf16_kernel, dim3((N + 255) / 256), dim3(256), 0, stream, src, dst, N);
}

__global__ void softcap_inplace_kernel(float* __restrict__ logits, int total, float softcap) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) {
        logits[i] = tanhf(logits[i] / softcap) * softcap;
    }
}

void launch_softcap_inplace(float* logits, int M, int vocab_size, float softcap, hipStream_t stream) {
    if (softcap <= 0.0f) return;
    int total = M * vocab_size;
    hipLaunchKernelGGL(softcap_inplace_kernel, dim3((total + 255) / 256), dim3(256), 0, stream, logits, total, softcap);
}

__global__ void batched_argmax_kernel(
    const float* __restrict__ logits, int32_t* __restrict__ out_tokens, int M, int vocab_size)
{
    int m = blockIdx.x;
    if (m >= M) return;
    const float* row = logits + (int64_t)m * vocab_size;
    __shared__ float s_val[256];
    __shared__ int32_t s_idx[256];

    float best_v = -3.402823466e38f;
    int32_t best_i = 0;
    for (int i = threadIdx.x; i < vocab_size; i += blockDim.x) {
        float v = row[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    s_val[threadIdx.x] = best_v;
    s_idx[threadIdx.x] = best_i;
    __syncthreads();

    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            float ov = s_val[threadIdx.x + stride];
            int32_t oi = s_idx[threadIdx.x + stride];
            if (ov > s_val[threadIdx.x] || (ov == s_val[threadIdx.x] && oi < s_idx[threadIdx.x])) {
                s_val[threadIdx.x] = ov;
                s_idx[threadIdx.x] = oi;
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) out_tokens[m] = s_idx[0];
}

void launch_softcap_argmax(float* logits, int32_t* out_token, int vocab_size, float softcap, hipStream_t stream) {
    if (softcap > 0.0f) launch_softcap_inplace(logits, 1, vocab_size, softcap, stream);
    hipLaunchKernelGGL(batched_argmax_kernel, dim3(1), dim3(256), 0, stream, logits, out_token, 1, vocab_size);
}

void launch_batched_argmax(const float* logits, int32_t* out_tokens, int M, int vocab_size, hipStream_t stream) {
    hipLaunchKernelGGL(batched_argmax_kernel, dim3(M), dim3(256), 0, stream, logits, out_tokens, M, vocab_size);
}

__device__ __forceinline__ float lookup_dry_penalty(
    int32_t global_tok,
    const SparseDryEntry* __restrict__ entries,
    int32_t begin, int32_t end)
{
    int32_t lo = begin, hi = end;
    while (lo < hi) {
        int32_t mid = lo + ((hi - lo) >> 1);
        int32_t t = entries[mid].token_id;
        if (t == global_tok) return entries[mid].penalty;
        if (t < global_tok) lo = mid + 1;
        else hi = mid;
    }
    return 0.0f;
}

__global__ void sampled_verify_extract_kernel(
    const float* __restrict__ logits,
    SampledRowSummary* __restrict__ out_summaries,
    SampledCand* __restrict__ out_cands,
    int M, int row_base, int vocab_local, int vocab_offset, int vocab_full,
    float softcap, SampledVerifyExtractArgs args,
    const SparseDryEntry* __restrict__ dry_entries,
    const int32_t* __restrict__ dry_offsets)
{
    int m = blockIdx.x;
    if (m >= M) return;
    int r = row_base + m;
    const float* row = logits + (int64_t)m * vocab_local;

    float inv_temp = args.inv_temps[r];
    float top_p = args.top_ps[r];
    int32_t bias_tok = args.bias_toks[r];
    float bias_val = args.bias_vals[r];
    int32_t d_beg = (dry_entries && dry_offsets) ? dry_offsets[r] : 0;
    int32_t d_end = (dry_entries && dry_offsets) ? dry_offsets[r + 1] : 0;
    bool has_dry = (d_end > d_beg);

    auto eval_logit = [&](int local_i) -> float {
        int32_t gtok = vocab_offset + local_i;
        float v = row[local_i];
        if (softcap > 0.0f) v = tanhf(v / softcap) * softcap;
        if (has_dry) v -= lookup_dry_penalty(gtok, dry_entries, d_beg, d_end);
        if (gtok == bias_tok) v += bias_val;
        return v;
    };

    __shared__ float s_val[256];
    __shared__ int32_t s_idx[256];

    float best_v = -3.402823466e38f;
    int32_t best_i = vocab_offset;
    for (int i = threadIdx.x; i < vocab_local; i += blockDim.x) {
        float v = eval_logit(i);
        if (v > best_v || (v == best_v && (vocab_offset + i) < best_i)) {
            best_v = v;
            best_i = vocab_offset + i;
        }
    }
    s_val[threadIdx.x] = best_v;
    s_idx[threadIdx.x] = best_i;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            float ov = s_val[threadIdx.x + stride];
            int32_t oi = s_idx[threadIdx.x + stride];
            if (ov > s_val[threadIdx.x] || (ov == s_val[threadIdx.x] && oi < s_idx[threadIdx.x])) {
                s_val[threadIdx.x] = ov;
                s_idx[threadIdx.x] = oi;
            }
        }
        __syncthreads();
    }
    float max_l = s_val[0];
    int32_t argmax_tok = s_idx[0];

    float sum_exp = 0.0f;
    if (inv_temp > 0.0f) {
        for (int i = threadIdx.x; i < vocab_local; i += blockDim.x) {
            float v = eval_logit(i);
            sum_exp += expf((v - max_l) * inv_temp);
        }
        sum_exp = block_reduce_sum(sum_exp);
    } else {
        sum_exp = 1.0f;
    }

    SampledCand* row_cands = out_cands + (int64_t)m * kSampledVerifyMaxCand;
    __shared__ int32_t s_count;
    if (threadIdx.x == 0) {
        s_count = 0;
    }
    __syncthreads();

    float thresh = (inv_temp > 0.0f && top_p < 1.0f) ? (1e-5f * sum_exp) : 0.0f;
    if (inv_temp <= 0.0f) {
        if (threadIdx.x == 0) {
            row_cands[0].weight = 1.0f;
            row_cands[0].id = argmax_tok;
            out_summaries[m].local_max = max_l;
            out_summaries[m].local_sum = 1.0f;
            out_summaries[m].u_bound = 0.0f;
            out_summaries[m].count = 1;
        }
        return;
    }

    for (int i = threadIdx.x; i < vocab_local; i += blockDim.x) {
        float w = expf((eval_logit(i) - max_l) * inv_temp);
        if (w >= thresh) {
            int pos = atomicAdd(&s_count, 1);
            if (pos < kSampledVerifyMaxCand) {
                row_cands[pos].weight = w;
                row_cands[pos].id = vocab_offset + i;
            }
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        int cnt = s_count;
        int capped = (cnt <= kSampledVerifyMaxCand) ? cnt : kSampledVerifyMaxCand;
        for (int i = 1; i < capped; ++i) {
            SampledCand key = row_cands[i];
            int j = i - 1;
            while (j >= 0 && (row_cands[j].weight < key.weight || (row_cands[j].weight == key.weight && row_cands[j].id > key.id))) {
                row_cands[j + 1] = row_cands[j];
                --j;
            }
            row_cands[j + 1] = key;
        }
        out_summaries[m].local_max = max_l;
        out_summaries[m].local_sum = sum_exp;
        out_summaries[m].u_bound = thresh;
        out_summaries[m].count = cnt;
    }
}

void launch_sampled_verify_extract(
    const float* logits, SampledRowSummary* out_summaries, SampledCand* out_cands,
    int M, int row_base, int vocab_local, int vocab_offset, int vocab_full,
    float softcap, SampledVerifyExtractArgs args, hipStream_t stream,
    const SparseDryEntry* dry_entries, const int32_t* dry_offsets)
{
    hipLaunchKernelGGL(sampled_verify_extract_kernel, dim3(M), dim3(256), 0, stream,
                       logits, out_summaries, out_cands, M, row_base,
                       vocab_local, vocab_offset, vocab_full, softcap, args,
                       dry_entries, dry_offsets);
}

__global__ void gpu_block_verify_kernel(
    const SampledRowSummary* __restrict__ summaries,
    const SampledCand* __restrict__ cands,
    const DraftTokenDist* __restrict__ draft_dists,
    const int32_t* __restrict__ verify_tokens,
    SpecVerifyResult* __restrict__ out_results,
    int B, int L, GpuBlockVerifyParams params)
{
    int b = blockIdx.x;
    if (b >= B || threadIdx.x != 0) return;
    out_results[b].accepted = -1;
}

void launch_gpu_block_verify(
    const SampledRowSummary* summaries, const SampledCand* cands,
    const DraftTokenDist* draft_dists, const int32_t* verify_tokens,
    SpecVerifyResult* out_results, int B, int L, GpuBlockVerifyParams params, hipStream_t stream)
{
    hipLaunchKernelGGL(gpu_block_verify_kernel, dim3(B), dim3(1), 0, stream,
                       summaries, cands, draft_dists, verify_tokens, out_results, B, L, params);
}

__global__ void dflash2_concat_taps_kernel(
    const __hip_bfloat16* __restrict__ aux_states, int aux_stride,
    __hip_bfloat16* __restrict__ out, int T, int D)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (t >= T || col >= 4 * D) return;
    int tap = col / D;
    int d = col - tap * D;
    out[(int64_t)t * 4 * D + col] = aux_states[(int64_t)tap * aux_stride + (int64_t)t * D + d];
}

void launch_dflash2_concat_taps(
    const __hip_bfloat16* aux_states, int aux_stride, __hip_bfloat16* out,
    int T, int D, hipStream_t stream)
{
    hipLaunchKernelGGL(dflash2_concat_taps_kernel, dim3((4 * D + 255) / 256, T), dim3(256), 0, stream,
                       aux_states, aux_stride, out, T, D);
}

__global__ void dflash2_grouped_dyn_conv_kernel(
    const __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ base_k,
    const __hip_bfloat16* __restrict__ dyn_k,
    __hip_bfloat16* __restrict__ out,
    int T, int D, int group_size, int half_idx)
{
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (t >= T || d >= D) return;
    int nG = D / group_size;
    int g = d / group_size;
    int64_t d_base = (int64_t)t * 4 * nG + (int64_t)half_idx * 2 * nG + g;
    float w0 = __bfloat162float(base_k[d]) + __bfloat162float(dyn_k[d_base]);
    float w1 = __bfloat162float(base_k[D + d]) + __bfloat162float(dyn_k[d_base + nG]);
    float x0 = __bfloat162float(x[(int64_t)t * D + d]);
    float x1 = (t > 0) ? __bfloat162float(x[(int64_t)(t - 1) * D + d]) : 0.0f;
    out[(int64_t)t * D + d] = __float2bfloat16(fmaf(w0, x0, w1 * x1));
}

void launch_dflash2_grouped_dyn_conv(
    const __hip_bfloat16* x, const __hip_bfloat16* base_k, const __hip_bfloat16* dyn_k,
    __hip_bfloat16* out, int T, int D, int group_size, int half_idx, hipStream_t stream)
{
    hipLaunchKernelGGL(dflash2_grouped_dyn_conv_kernel, dim3((D + 255) / 256, T), dim3(256), 0, stream,
                       x, base_k, dyn_k, out, T, D, group_size, half_idx);
}

__global__ void dflash2_qk_norm_rope_kernel(
    __hip_bfloat16* __restrict__ X,
    const __hip_bfloat16* __restrict__ norm_w,
    int start_pos, int T, int n_heads, int head_dim, float rope_theta, float eps)
{
    int h = blockIdx.x;
    int t = blockIdx.y;
    if (h >= n_heads || t >= T) return;
    int half = head_dim >> 1;
    __hip_bfloat16* p = X + ((int64_t)t * n_heads + h) * head_dim;

    float ss = 0.0f;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float v = __bfloat162float(p[d]);
        ss = fmaf(v, v, ss);
    }
    ss = block_reduce_sum(ss);
    float rstd = rsqrtf(ss / (float)head_dim + eps);

    int pos = start_pos + t;
    for (int i = threadIdx.x; i < half; i += blockDim.x) {
        float x0 = __bfloat162float(p[i]) * rstd * __bfloat162float(norm_w[i]);
        float x1 = __bfloat162float(p[i + half]) * rstd * __bfloat162float(norm_w[i + half]);
        float inv_freq = powf(rope_theta, -(2.0f * (float)i) / (float)head_dim);
        float ang = (float)pos * inv_freq;
        float c = cosf(ang);
        float s = sinf(ang);
        p[i] = __float2bfloat16(x0 * c - x1 * s);
        p[i + half] = __float2bfloat16(x0 * s + x1 * c);
    }
}

void launch_dflash2_qk_norm_rope(
    __hip_bfloat16* Q, __hip_bfloat16* K,
    const __hip_bfloat16* q_norm, const __hip_bfloat16* k_norm,
    int start_pos, int T, int n_heads, int n_kv_heads, int head_dim,
    float rope_theta, float eps, hipStream_t stream)
{
    if (Q && q_norm) {
        hipLaunchKernelGGL(dflash2_qk_norm_rope_kernel, dim3(n_heads, T), dim3(128), 0, stream,
                           Q, q_norm, start_pos, T, n_heads, head_dim, rope_theta, eps);
    }
    if (K && k_norm) {
        hipLaunchKernelGGL(dflash2_qk_norm_rope_kernel, dim3(n_kv_heads, T), dim3(128), 0, stream,
                           K, k_norm, start_pos, T, n_kv_heads, head_dim, rope_theta, eps);
    }
}

__global__ void dflash2_write_ctx_kv_kernel(
    const __hip_bfloat16* __restrict__ K,
    const __hip_bfloat16* __restrict__ V,
    __hip_bfloat16* __restrict__ k_cache,
    __hip_bfloat16* __restrict__ v_cache,
    int start_pos, int T, int cap, int kv_dim)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (t >= T || c >= kv_dim) return;
    int slot = (start_pos + t) % cap;
    k_cache[(int64_t)slot * kv_dim + c] = K[(int64_t)t * kv_dim + c];
    v_cache[(int64_t)slot * kv_dim + c] = V[(int64_t)t * kv_dim + c];
}

void launch_dflash2_write_ctx_kv(
    const __hip_bfloat16* K, const __hip_bfloat16* V,
    __hip_bfloat16* k_cache, __hip_bfloat16* v_cache,
    int start_pos, int T, int cap, int n_kv_heads, int head_dim, hipStream_t stream)
{
    int kv_dim = n_kv_heads * head_dim;
    hipLaunchKernelGGL(dflash2_write_ctx_kv_kernel, dim3((kv_dim + 255) / 256, T), dim3(256), 0, stream,
                       K, V, k_cache, v_cache, start_pos, T, cap, kv_dim);
}

__global__ void dflash2_block_attn_kernel(
    const __hip_bfloat16* __restrict__ q_blk,
    const __hip_bfloat16* __restrict__ k_blk,
    const __hip_bfloat16* __restrict__ v_blk,
    const __hip_bfloat16* __restrict__ k_cache,
    const __hip_bfloat16* __restrict__ v_cache,
    __hip_bfloat16* __restrict__ out,
    int anchor_pos, int blk, int cap, int window_size,
    int n_heads, int n_kv_heads, int head_dim)
{
    int h = blockIdx.x;
    int t = blockIdx.y;
    if (h >= n_heads || t >= blk) return;
    int kv_h = h / (n_heads / n_kv_heads);
    int q_pos = anchor_pos + t;
    int c_start = (q_pos + 1 > window_size) ? (q_pos + 1 - window_size) : 0;
    int c_end = anchor_pos;
    const float inv_sqrt_d = rsqrtf((float)head_dim);
    int d = threadIdx.x;

    const __hip_bfloat16* q_ptr = q_blk + ((int64_t)t * n_heads + h) * head_dim;
    float qv = (d < head_dim) ? __bfloat162float(q_ptr[d]) : 0.0f;
    float m_val = -3.402823466e38f;
    float l_val = 0.0f;
    float acc = 0.0f;

    int kv_stride = n_kv_heads * head_dim;
    for (int kp = c_start; kp < c_end; ++kp) {
        int slot = kp % cap;
        const __hip_bfloat16* kp_ptr = k_cache + (int64_t)slot * kv_stride + kv_h * head_dim;
        const __hip_bfloat16* vp_ptr = v_cache + (int64_t)slot * kv_stride + kv_h * head_dim;
        float kv = (d < head_dim) ? __bfloat162float(kp_ptr[d]) : 0.0f;
        float vv = (d < head_dim) ? __bfloat162float(vp_ptr[d]) : 0.0f;
        float dot = block_reduce_sum(qv * kv) * inv_sqrt_d;
        float mn = fmaxf(m_val, dot);
        float alpha = expf(m_val - mn);
        float p = expf(dot - mn);
        l_val = l_val * alpha + p;
        acc = acc * alpha + p * vv;
        m_val = mn;
    }

    for (int j = 0; j < blk; ++j) {
        const __hip_bfloat16* kp_ptr = k_blk + ((int64_t)j * n_kv_heads + kv_h) * head_dim;
        const __hip_bfloat16* vp_ptr = v_blk + ((int64_t)j * n_kv_heads + kv_h) * head_dim;
        float kv = (d < head_dim) ? __bfloat162float(kp_ptr[d]) : 0.0f;
        float vv = (d < head_dim) ? __bfloat162float(vp_ptr[d]) : 0.0f;
        float dot = block_reduce_sum(qv * kv) * inv_sqrt_d;
        float mn = fmaxf(m_val, dot);
        float alpha = expf(m_val - mn);
        float p = expf(dot - mn);
        l_val = l_val * alpha + p;
        acc = acc * alpha + p * vv;
        m_val = mn;
    }

    if (d < head_dim) {
        out[((int64_t)t * n_heads + h) * head_dim + d] = __float2bfloat16(acc / fmaxf(l_val, 1e-20f));
    }
}

void launch_dflash2_block_attn(
    const __hip_bfloat16* q_blk, const __hip_bfloat16* k_blk, const __hip_bfloat16* v_blk,
    const __hip_bfloat16* k_cache, const __hip_bfloat16* v_cache, __hip_bfloat16* out,
    int anchor_pos, int blk, int cap, int window_size,
    int n_heads, int n_kv_heads, int head_dim, hipStream_t stream)
{
    hipLaunchKernelGGL(dflash2_block_attn_kernel, dim3(n_heads, blk), dim3(head_dim), 0, stream,
                       q_blk, k_blk, v_blk, k_cache, v_cache, out,
                       anchor_pos, blk, cap, window_size, n_heads, n_kv_heads, head_dim);
}

__global__ void dflash2_silu_mul_kernel(
    const __hip_bfloat16* __restrict__ g,
    const __hip_bfloat16* __restrict__ u,
    __hip_bfloat16* __restrict__ out, int N)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        float gv = __bfloat162float(g[i]);
        float uv = __bfloat162float(u[i]);
        out[i] = __float2bfloat16((gv / (1.0f + expf(-gv))) * uv);
    }
}

void launch_dflash2_silu_mul(
    const __hip_bfloat16* g, const __hip_bfloat16* u, __hip_bfloat16* out, int N, hipStream_t stream)
{
    hipLaunchKernelGGL(dflash2_silu_mul_kernel, dim3((N + 255) / 256), dim3(256), 0, stream, g, u, out, N);
}

__global__ void dflash2_topk16_kernel(
    const float* __restrict__ logits,
    float* __restrict__ top_vals,
    int32_t* __restrict__ top_ids,
    const int32_t* __restrict__ draft_to_target,
    int M, int V)
{
    int m = blockIdx.x;
    if (m >= M) return;
    const float* row = logits + (int64_t)m * V;
    __shared__ float s_val[256];
    __shared__ int32_t s_idx[256];
    __shared__ int32_t s_picked[16];

    if (threadIdx.x < 16) s_picked[threadIdx.x] = -1;
    __syncthreads();

    for (int k = 0; k < 16; ++k) {
        float best_v = -3.402823466e38f;
        int32_t best_i = 0;
        for (int i = threadIdx.x; i < V; i += blockDim.x) {
            bool skip = false;
            for (int p = 0; p < k; ++p) {
                if (s_picked[p] == i) { skip = true; break; }
            }
            if (skip) continue;
            float v = row[i];
            if (v > best_v) {
                best_v = v;
                best_i = i;
            }
        }
        s_val[threadIdx.x] = best_v;
        s_idx[threadIdx.x] = best_i;
        __syncthreads();
        for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
            if (threadIdx.x < stride) {
                float ov = s_val[threadIdx.x + stride];
                int32_t oi = s_idx[threadIdx.x + stride];
                if (ov > s_val[threadIdx.x] || (ov == s_val[threadIdx.x] && oi < s_idx[threadIdx.x])) {
                    s_val[threadIdx.x] = ov;
                    s_idx[threadIdx.x] = oi;
                }
            }
            __syncthreads();
        }
        if (threadIdx.x == 0) {
            int32_t local_i = s_idx[0];
            s_picked[k] = local_i;
            top_vals[m * 16 + k] = s_val[0];
            top_ids[m * 16 + k] = draft_to_target ? draft_to_target[local_i] : local_i;
        }
        __syncthreads();
    }
}

void launch_dflash2_topk16(
    const float* logits, float* top_vals, int32_t* top_ids,
    const int32_t* draft_to_target, int M, int V, hipStream_t stream)
{
    hipLaunchKernelGGL(dflash2_topk16_kernel, dim3(M), dim3(256), 0, stream,
                       logits, top_vals, top_ids, draft_to_target, M, V);
}

__global__ void dflash2_select_path_kernel(
    const int32_t* __restrict__ d_anchor_tok,
    const float* __restrict__ top_vals,
    const int32_t* __restrict__ top_ids,
    const __hip_bfloat16* __restrict__ h_sel,
    const __hip_bfloat16* __restrict__ pred_cb,
    const __hip_bfloat16* __restrict__ succ_cb,
    int32_t* __restrict__ out_tok,
    int nd, int rank,
    const DFlash2SelectParams* __restrict__ sel_params,
    DraftTokenDist* __restrict__ out_q)
{
    if (threadIdx.x != 0) return;
    int32_t pred = *d_anchor_tok;
    float inv_temp = sel_params ? sel_params->inv_temp : 0.0f;
    float top_p = sel_params ? sel_params->top_p : 1.0f;
    int top_k = sel_params ? sel_params->top_k : 0;
    float softcap = (sel_params && sel_params->softcap > 0.0f) ? sel_params->softcap : 30.0f;

    for (int pos = 0; pos < nd; ++pos) {
        const __hip_bfloat16* hp = h_sel + (int64_t)pos * rank;
        const __hip_bfloat16* pp = pred_cb + (int64_t)pred * rank;
        float vals[16];
        float base_vals[16];
        int32_t ids[16];
        float max_s = -3.402823466e38f;
        float max_base = -3.402823466e38f;
        for (int k = 0; k < 16; ++k) {
            int32_t cid = top_ids[pos * 16 + k];
            ids[k] = cid;
            const __hip_bfloat16* sp = succ_cb + (int64_t)cid * rank;
            float dot = 0.0f;
            for (int r = 0; r < rank; ++r) {
                dot = fmaf(__bfloat162float(hp[r]) * __bfloat162float(pp[r]), __bfloat162float(sp[r]), dot);
            }
            float base_l = top_vals[pos * 16 + k];
            float base_sc = tanhf(base_l / softcap) * softcap;
            base_vals[k] = base_sc;
            if (base_sc > max_base) max_base = base_sc;
            float s = tanhf((base_l + dot) / softcap) * softcap;
            vals[k] = s;
            if (s > max_s) max_s = s;
        }

        float eff_inv_t = (inv_temp > 0.0f) ? inv_temp : 1.0f;
        float pre_sum = 0.0f;
        for (int k = 0; k < 16; ++k) pre_sum += expf((base_vals[k] - max_base) * eff_inv_t);
        float pre_conf = 1.0f / fmaxf(pre_sum, 1e-20f);

        for (int i = 1; i < 16; ++i) {
            float kv = vals[i];
            int32_t ki = ids[i];
            int j = i - 1;
            while (j >= 0 && (vals[j] < kv || (vals[j] == kv && ids[j] > ki))) {
                vals[j + 1] = vals[j];
                ids[j + 1] = ids[j];
                --j;
            }
            vals[j + 1] = kv;
            ids[j + 1] = ki;
        }

        int32_t chosen = ids[0];
        if (inv_temp > 0.0f) {
            int keep = (top_k > 0 && top_k < 16) ? top_k : 16;
            float sum_w = 0.0f;
            for (int k = 0; k < keep; ++k) {
                vals[k] = expf((vals[k] - max_s) * inv_temp);
                sum_w += vals[k];
            }
            if (top_p > 0.0f && top_p < 1.0f && sum_w > 0.0f) {
                float cum = 0.0f;
                int cut = keep;
                for (int k = 0; k < keep; ++k) {
                    cum += vals[k] / sum_w;
                    if (cum >= top_p) { cut = k + 1; break; }
                }
                keep = cut;
                sum_w = 0.0f;
                for (int k = 0; k < keep; ++k) sum_w += vals[k];
            }
            float inv_sum = (sum_w > 0.0f) ? (1.0f / sum_w) : 1.0f;
            float u = sel_params ? sel_params->u[pos] : 0.0f;
            float acc = 0.0f;
            bool picked = false;
            chosen = ids[keep - 1];
            for (int k = 0; k < keep; ++k) {
                float p = vals[k] * inv_sum;
                if (out_q) {
                    out_q[pos].probs[k] = p;
                    out_q[pos].ids[k] = ids[k];
                }
                acc += p;
                if (!picked && u < acc) {
                    chosen = ids[k];
                    picked = true;
                }
            }
            if (out_q) {
                out_q[pos].count = keep;
                out_q[pos].pre_conf = pre_conf;
            }
        } else if (out_q) {
            out_q[pos].count = 1;
            out_q[pos].ids[0] = chosen;
            out_q[pos].probs[0] = 1.0f;
            out_q[pos].pre_conf = pre_conf;
        }
        out_tok[pos] = chosen;
        pred = chosen;
    }
}

void launch_dflash2_select_path(
    const int32_t* d_anchor_tok, const float* top_vals, const int32_t* top_ids,
    const __hip_bfloat16* h_sel, const __hip_bfloat16* pred_cb, const __hip_bfloat16* succ_cb,
    int32_t* out_tok, int nd, int rank, hipStream_t stream,
    const DFlash2SelectParams* sel_params, DraftTokenDist* out_q)
{
    hipLaunchKernelGGL(dflash2_select_path_kernel, dim3(1), dim3(1), 0, stream,
                       d_anchor_tok, top_vals, top_ids, h_sel, pred_cb, succ_cb,
                       out_tok, nd, rank, sel_params, out_q);
}

__global__ void vision_layernorm_kernel(
    const __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ w,
    const __hip_bfloat16* __restrict__ b,
    __hip_bfloat16* __restrict__ out,
    int S, int D, float eps)
{
    int s = blockIdx.x;
    if (s >= S) return;
    const __hip_bfloat16* xp = x + (int64_t)s * D;
    __hip_bfloat16* op = out + (int64_t)s * D;
    float sum = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) sum += __bfloat162float(xp[d]);
    float mean = block_reduce_sum(sum) / (float)D;
    float var = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float diff = __bfloat162float(xp[d]) - mean;
        var = fmaf(diff, diff, var);
    }
    float rstd = rsqrtf(block_reduce_sum(var) / (float)D + eps);
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = (__bfloat162float(xp[d]) - mean) * rstd * __bfloat162float(w[d]) + __bfloat162float(b[d]);
        op[d] = __float2bfloat16(v);
    }
}

void launch_vision_layernorm(
    const __hip_bfloat16* x, const __hip_bfloat16* w, const __hip_bfloat16* b,
    __hip_bfloat16* out, int S, int D, float eps, hipStream_t stream)
{
    hipLaunchKernelGGL(vision_layernorm_kernel, dim3(S), dim3(256), 0, stream, x, w, b, out, S, D, eps);
}

__global__ void vision_bidir_attn_kernel(
    const __hip_bfloat16* __restrict__ Q,
    const __hip_bfloat16* __restrict__ K,
    const __hip_bfloat16* __restrict__ V,
    __hip_bfloat16* __restrict__ out,
    int S, int n_heads, int head_dim)
{
    int h = blockIdx.x;
    int t = blockIdx.y;
    if (h >= n_heads || t >= S) return;
    int d = threadIdx.x;
    const float inv_sd = rsqrtf((float)head_dim);
    float qv = (d < head_dim) ? __bfloat162float(Q[((int64_t)t * n_heads + h) * head_dim + d]) : 0.0f;
    float m_val = -3.402823466e38f;
    float l_val = 0.0f;
    float acc = 0.0f;
    for (int s = 0; s < S; ++s) {
        float kv = (d < head_dim) ? __bfloat162float(K[((int64_t)s * n_heads + h) * head_dim + d]) : 0.0f;
        float vv = (d < head_dim) ? __bfloat162float(V[((int64_t)s * n_heads + h) * head_dim + d]) : 0.0f;
        float dot = block_reduce_sum(qv * kv) * inv_sd;
        float mn = fmaxf(m_val, dot);
        float alpha = expf(m_val - mn);
        float p = expf(dot - mn);
        l_val = l_val * alpha + p;
        acc = acc * alpha + p * vv;
        m_val = mn;
    }
    if (d < head_dim) {
        out[((int64_t)t * n_heads + h) * head_dim + d] = __float2bfloat16(acc / fmaxf(l_val, 1e-20f));
    }
}

void launch_vision_bidir_attn(
    const __hip_bfloat16* Q, const __hip_bfloat16* K, const __hip_bfloat16* V,
    __hip_bfloat16* out, int S, int n_heads, int head_dim, hipStream_t stream)
{
    hipLaunchKernelGGL(vision_bidir_attn_kernel, dim3(n_heads, S), dim3(head_dim), 0, stream,
                       Q, K, V, out, S, n_heads, head_dim);
}

__global__ void vision_spatial_merge_kernel(
    const __hip_bfloat16* __restrict__ hidden,
    __hip_bfloat16* __restrict__ merged,
    int gh, int gw, int D)
{
    int mh = gh / 2;
    int mw = gw / 2;
    int idx = blockIdx.x;
    if (idx >= mh * mw) return;
    int r = idx / mw;
    int c = idx % mw;
    __hip_bfloat16* dst = merged + (int64_t)idx * (4 * D);
    for (int dy = 0; dy < 2; ++dy) {
        for (int dx = 0; dx < 2; ++dx) {
            int p_idx = (r * 2 + dy) * gw + (c * 2 + dx) + 1;
            const __hip_bfloat16* src = hidden + (int64_t)p_idx * D;
            __hip_bfloat16* out_chunk = dst + (int64_t)(dy * 2 + dx) * D;
            for (int d = threadIdx.x; d < D; d += blockDim.x) {
                out_chunk[d] = src[d];
            }
        }
    }
}

void launch_vision_spatial_merge(
    const __hip_bfloat16* hidden, __hip_bfloat16* merged,
    int gh, int gw, int D, hipStream_t stream)
{
    hipLaunchKernelGGL(vision_spatial_merge_kernel, dim3((gh / 2) * (gw / 2)), dim3(256), 0, stream,
                       hidden, merged, gh, gw, D);
}

__global__ void vision_scatter_embeds_kernel(
    __hip_bfloat16* __restrict__ stack,
    const __hip_bfloat16* __restrict__ img_embeds,
    const int32_t* __restrict__ img_positions,
    int n_img_toks, int start_pos, int T, int D)
{
    int i = blockIdx.y;
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_img_toks || d >= D) return;
    int pos = img_positions[i];
    if (pos >= start_pos && pos < start_pos + T) {
        stack[(int64_t)(pos - start_pos) * D + d] = img_embeds[(int64_t)i * D + d];
    }
}

void launch_vision_scatter_embeds(
    __hip_bfloat16* stack, const __hip_bfloat16* img_embeds,
    const int32_t* img_positions, int n_img_toks,
    int start_pos, int T, int D, hipStream_t stream)
{
    if (n_img_toks <= 0) return;
    hipLaunchKernelGGL(vision_scatter_embeds_kernel, dim3((D + 255) / 256, n_img_toks), dim3(256), 0, stream,
                       stack, img_embeds, img_positions, n_img_toks, start_pos, T, D);
}

}
