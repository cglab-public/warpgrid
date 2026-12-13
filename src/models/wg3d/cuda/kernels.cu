#include "kernels.cuh"
#include <cuda_fp8.h>
#include <cfloat>
#include <cmath>
#include <mma.h>

namespace wg3d::cuda {

namespace {

__device__ __forceinline__ float warp_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float load_f16_le(const uint8_t* p) {
    uint16_t bits = (uint16_t)p[0] | ((uint16_t)p[1] << 8);
    __half h = *reinterpret_cast<const __half*>(&bits);
    return __half2float(h);
}

// 16 threads per Q4_0 block (32 weights): coalesced 16-byte nibble reads + coalesced BF16/F32 stores.
template <typename OutT>
__global__ void k_dequant_q4_0(const uint8_t* __restrict__ src, OutT* __restrict__ dst, size_t nblocks) {
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t blk_idx = tid >> 4;
    int j = (int)(tid & 15u);
    if (blk_idx >= nblocks) return;

    const uint8_t* blk = src + blk_idx * 18u;
    float d = load_f16_le(blk);
    uint8_t q = blk[2 + j];
    float v0 = (float)((int)(q & 0x0Fu) - 8) * d;
    float v1 = (float)((int)(q >> 4) - 8) * d;

    OutT* out = dst + blk_idx * 32u;
    if constexpr (sizeof(OutT) == 2) {
        out[j] = __float2bfloat16(v0);
        out[j + 16] = __float2bfloat16(v1);
    } else {
        out[j] = v0;
        out[j + 16] = v1;
    }
}

template <typename OutT>
__global__ void k_dequant_q8_0(const uint8_t* __restrict__ src, OutT* __restrict__ dst, size_t nblocks) {
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t blk_idx = tid >> 5;
    int j = (int)(tid & 31u);
    if (blk_idx >= nblocks) return;

    const uint8_t* blk = src + blk_idx * 34u;
    float d = load_f16_le(blk);
    int8_t q = reinterpret_cast<const int8_t*>(blk + 2)[j];
    float v = (float)q * d;

    OutT* out = dst + blk_idx * 32u;
    if constexpr (sizeof(OutT) == 2) {
        out[j] = __float2bfloat16(v);
    } else {
        out[j] = v;
    }
}

__device__ __forceinline__ uint8_t f32_to_fp8_e4m3(float v) {
    return static_cast<uint8_t>(__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3));
}

__global__ void k_dequant_q4_0_fp8(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst,
                                   size_t nblocks, float inv_scale) {
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t blk_idx = tid >> 4;
    int j = (int)(tid & 15u);
    if (blk_idx >= nblocks) return;

    const uint8_t* blk = src + blk_idx * 18u;
    float d = load_f16_le(blk) * inv_scale;
    uint8_t q = blk[2 + j];
    uint8_t* out = dst + blk_idx * 32u;
    out[j]      = f32_to_fp8_e4m3((float)((int)(q & 0x0Fu) - 8) * d);
    out[j + 16] = f32_to_fp8_e4m3((float)((int)(q >> 4) - 8) * d);
}

__global__ void k_dequant_q8_0_fp8(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst,
                                   size_t nblocks, float inv_scale) {
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t blk_idx = tid >> 5;
    int j = (int)(tid & 31u);
    if (blk_idx >= nblocks) return;

    const uint8_t* blk = src + blk_idx * 34u;
    float d = load_f16_le(blk) * inv_scale;
    int8_t q = reinterpret_cast<const int8_t*>(blk + 2)[j];
    dst[blk_idx * 32u + j] = f32_to_fp8_e4m3((float)q * d);
}

__global__ void k_amax_bf16(const __nv_bfloat16* __restrict__ src, size_t n, float* __restrict__ d_amax) {
    float local_max = 0.0f;
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    // Vectorized 8-BF16 (128-bit) reads when aligned
    size_t n8 = n >> 3;
    const uint4* src4 = reinterpret_cast<const uint4*>(src);
    for (size_t i = tid; i < n8; i += stride) {
        uint4 v = src4[i];
        const __nv_bfloat16* bp = reinterpret_cast<const __nv_bfloat16*>(&v);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            local_max = fmaxf(local_max, fabsf(__bfloat162float(bp[k])));
        }
    }
    if (tid == 0) {
        for (size_t i = n8 << 3; i < n; ++i) {
            local_max = fmaxf(local_max, fabsf(__bfloat162float(src[i])));
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFu, local_max, off));
    }
    __shared__ float s_max[8];
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    if (lane == 0) s_max[wid] = local_max;
    __syncthreads();
    if (threadIdx.x == 0) {
        float bmax = 0.0f;
        for (int w = 0; w < (blockDim.x >> 5); ++w) bmax = fmaxf(bmax, s_max[w]);
        // Non-negative finite floats compare monotonically as uint32/int32
        atomicMax(reinterpret_cast<int*>(d_amax), __float_as_int(bmax));
    }
}

__global__ void k_quant_bf16_to_fp8(const __nv_bfloat16* __restrict__ src, uint8_t* __restrict__ dst,
                                    size_t n, float* __restrict__ d_amax_and_scale) {
    float amax = d_amax_and_scale[0];
    float scale = fmaxf(amax * (1.0f / 448.0f), 1e-12f);
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        d_amax_and_scale[1] = scale;
    }
    float inv_scale = 1.0f / scale;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t n4 = n >> 2;
    if (idx < n4) {
        uint2 v = reinterpret_cast<const uint2*>(src)[idx];
        const __nv_bfloat16* bp = reinterpret_cast<const __nv_bfloat16*>(&v);
        uint32_t out4 =
            ((uint32_t)f32_to_fp8_e4m3(__bfloat162float(bp[0]) * inv_scale)) |
            ((uint32_t)f32_to_fp8_e4m3(__bfloat162float(bp[1]) * inv_scale) << 8) |
            ((uint32_t)f32_to_fp8_e4m3(__bfloat162float(bp[2]) * inv_scale) << 16) |
            ((uint32_t)f32_to_fp8_e4m3(__bfloat162float(bp[3]) * inv_scale) << 24);
        reinterpret_cast<uint32_t*>(dst)[idx] = out4;
    }
    if (idx == 0) {
        for (size_t i = n4 << 2; i < n; ++i) {
            dst[i] = f32_to_fp8_e4m3(__bfloat162float(src[i]) * inv_scale);
        }
    }
}

__global__ void k_f16_to_bf16(const uint16_t* __restrict__ src, __nv_bfloat16* __restrict__ dst, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        __half h = *reinterpret_cast<const __half*>(src + i);
        dst[i] = __float2bfloat16(__half2float(h));
    }
}

__global__ void k_f16_to_f32(const uint16_t* __restrict__ src, float* __restrict__ dst, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        __half h = *reinterpret_cast<const __half*>(src + i);
        dst[i] = __half2float(h);
    }
}

__global__ void k_bf16_to_f32(const __nv_bfloat16* __restrict__ src, float* __restrict__ dst, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __bfloat162float(src[i]);
}

__global__ void k_f32_to_bf16(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2bfloat16(src[i]);
}

__global__ void k_silu_f32(float* __restrict__ x, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        float v = x[i];
        x[i] = v / (1.0f + expf(-v));
    }
}

__global__ void k_vec_add_f32(const float* __restrict__ a, const float* __restrict__ b,
                              float* __restrict__ out, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) out[i] = a[i] + b[i];
}

__global__ void k_add_bias_f32(float* __restrict__ x, const float* __restrict__ bias, int L, int D) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)L * (size_t)D;
    if (idx < tot) {
        x[idx] += bias[idx % (size_t)D];
    }
}

// 1 CTA (256 threads) per token row: FP32 LayerNorm + optional affine + optional AdaLN modulation.
template <typename OutT>
__global__ void k_layernorm_modulate(const float* __restrict__ h,
                                     const float* __restrict__ norm_w,
                                     const float* __restrict__ norm_b,
                                     const float* __restrict__ scale,
                                     const float* __restrict__ shift,
                                     OutT* __restrict__ out,
                                     int L, int D, float eps) {
    int tok = blockIdx.x;
    if (tok >= L) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    const float* row = h + (size_t)tok * (size_t)D;

    float sum = 0.0f;
    for (int d = tid; d < D; d += blockDim.x) {
        sum += row[d];
    }
    sum = warp_sum(sum);
    __shared__ float s_buf[8];
    if (lane == 0) s_buf[wid] = sum;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += s_buf[w];
        s_buf[0] = tot / (float)D;
    }
    __syncthreads();
    float mean = s_buf[0];

    float var_sum = 0.0f;
    for (int d = tid; d < D; d += blockDim.x) {
        float diff = row[d] - mean;
        var_sum = fmaf(diff, diff, var_sum);
    }
    var_sum = warp_sum(var_sum);
    if (lane == 0) s_buf[wid] = var_sum;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += s_buf[w];
        s_buf[0] = rsqrtf(tot / (float)D + eps);
    }
    __syncthreads();
    float inv_std = s_buf[0];

    OutT* out_row = out + (size_t)tok * (size_t)D;
    for (int d = tid; d < D; d += blockDim.x) {
        float v = (row[d] - mean) * inv_std;
        if (norm_w) v *= norm_w[d];
        if (norm_b) v += norm_b[d];
        if (scale) v = fmaf(v, scale[d], v);  // v * (1 + scale)
        if (shift) v += shift[d];
        if constexpr (sizeof(OutT) == 2) {
            out_row[d] = __float2bfloat16(v);
        } else {
            out_row[d] = v;
        }
    }
}

// Fused QKV bias + split + MultiHeadRMSNorm(1e-12) + interleaved 3D RoPE -> head-major [nh, L, 128].
// Grid: (L, nh), Block: 32 threads (1 warp per (token, head)).
// Lane l handles pairs p0 = l (dims 2l, 2l+1) and p1 = l+32 (dims 2l+64, 2l+65).
__global__ void k_qkv_bias_rmsnorm_rope3d_bf16(const __nv_bfloat16* __restrict__ qkv,
                                               const float* __restrict__ bias_qkv,
                                               const float* __restrict__ q_gamma,
                                               const float* __restrict__ k_gamma,
                                               const float* __restrict__ rope_cos,
                                               const float* __restrict__ rope_sin,
                                               __nv_bfloat16* __restrict__ q_out,
                                               __nv_bfloat16* __restrict__ k_out,
                                               __nv_bfloat16* __restrict__ v_out,
                                               int L, int nh, float rms_eps) {
    int tok = blockIdx.x;
    int h = blockIdx.y;
    int lane = threadIdx.x;  // 0..31
    if (tok >= L || h >= nh) return;

    const int D = nh * 128;
    const __nv_bfloat16* tok_ptr = qkv + (size_t)tok * (size_t)(3 * D);
    const int p0 = lane;
    const int p1 = lane + 32;
    const int d0 = 2 * p0;
    const int d1 = 2 * p1;
    const int h_off = h * 128;

    // Q
    float q0e = __bfloat162float(tok_ptr[h_off + d0])     + (bias_qkv ? bias_qkv[h_off + d0]     : 0.0f);
    float q0o = __bfloat162float(tok_ptr[h_off + d0 + 1]) + (bias_qkv ? bias_qkv[h_off + d0 + 1] : 0.0f);
    float q1e = __bfloat162float(tok_ptr[h_off + d1])     + (bias_qkv ? bias_qkv[h_off + d1]     : 0.0f);
    float q1o = __bfloat162float(tok_ptr[h_off + d1 + 1]) + (bias_qkv ? bias_qkv[h_off + d1 + 1] : 0.0f);

    float q_ss = warp_sum(q0e * q0e + q0o * q0o + q1e * q1e + q1o * q1o);
    float q_inv = rsqrtf(q_ss * (1.0f / 128.0f) + rms_eps);
    const float* qg = q_gamma + h_off;
    q0e *= q_inv * qg[d0];
    q0o *= q_inv * qg[d0 + 1];
    q1e *= q_inv * qg[d1];
    q1o *= q_inv * qg[d1 + 1];

    // K
    const int k_base = D + h_off;
    float k0e = __bfloat162float(tok_ptr[k_base + d0])     + (bias_qkv ? bias_qkv[k_base + d0]     : 0.0f);
    float k0o = __bfloat162float(tok_ptr[k_base + d0 + 1]) + (bias_qkv ? bias_qkv[k_base + d0 + 1] : 0.0f);
    float k1e = __bfloat162float(tok_ptr[k_base + d1])     + (bias_qkv ? bias_qkv[k_base + d1]     : 0.0f);
    float k1o = __bfloat162float(tok_ptr[k_base + d1 + 1]) + (bias_qkv ? bias_qkv[k_base + d1 + 1] : 0.0f);

    float k_ss = warp_sum(k0e * k0e + k0o * k0o + k1e * k1e + k1o * k1o);
    float k_inv = rsqrtf(k_ss * (1.0f / 128.0f) + rms_eps);
    const float* kg = k_gamma + h_off;
    k0e *= k_inv * kg[d0];
    k0o *= k_inv * kg[d0 + 1];
    k1e *= k_inv * kg[d1];
    k1o *= k_inv * kg[d1 + 1];

    // 3D RoPE interleaved pair rotation
    const float c0 = rope_cos[(size_t)tok * 64u + p0];
    const float s0 = rope_sin[(size_t)tok * 64u + p0];
    const float c1 = rope_cos[(size_t)tok * 64u + p1];
    const float s1 = rope_sin[(size_t)tok * 64u + p1];

    float rq0e = q0e * c0 - q0o * s0;
    float rq0o = q0o * c0 + q0e * s0;
    float rq1e = q1e * c1 - q1o * s1;
    float rq1o = q1o * c1 + q1e * s1;

    float rk0e = k0e * c0 - k0o * s0;
    float rk0o = k0o * c0 + k0e * s0;
    float rk1e = k1e * c1 - k1o * s1;
    float rk1o = k1o * c1 + k1e * s1;

    // V (bias only)
    const int v_base = 2 * D + h_off;
    float v0e = __bfloat162float(tok_ptr[v_base + d0])     + (bias_qkv ? bias_qkv[v_base + d0]     : 0.0f);
    float v0o = __bfloat162float(tok_ptr[v_base + d0 + 1]) + (bias_qkv ? bias_qkv[v_base + d0 + 1] : 0.0f);
    float v1e = __bfloat162float(tok_ptr[v_base + d1])     + (bias_qkv ? bias_qkv[v_base + d1]     : 0.0f);
    float v1o = __bfloat162float(tok_ptr[v_base + d1 + 1]) + (bias_qkv ? bias_qkv[v_base + d1 + 1] : 0.0f);

    const size_t dst_base = ((size_t)h * (size_t)L + (size_t)tok) * 128u;
    q_out[dst_base + d0]     = __float2bfloat16(rq0e);
    q_out[dst_base + d0 + 1] = __float2bfloat16(rq0o);
    q_out[dst_base + d1]     = __float2bfloat16(rq1e);
    q_out[dst_base + d1 + 1] = __float2bfloat16(rq1o);

    k_out[dst_base + d0]     = __float2bfloat16(rk0e);
    k_out[dst_base + d0 + 1] = __float2bfloat16(rk0o);
    k_out[dst_base + d1]     = __float2bfloat16(rk1e);
    k_out[dst_base + d1 + 1] = __float2bfloat16(rk1o);

    v_out[dst_base + d0]     = __float2bfloat16(v0e);
    v_out[dst_base + d0 + 1] = __float2bfloat16(v0o);
    v_out[dst_base + d1]     = __float2bfloat16(v1e);
    v_out[dst_base + d1 + 1] = __float2bfloat16(v1o);
}

template <typename OutT>
__global__ void k_q_bias_rmsnorm(const __nv_bfloat16* __restrict__ q_in,
                                 const float* __restrict__ bias_q,
                                 const float* __restrict__ q_gamma,
                                 OutT* __restrict__ q_out,
                                 int L, int nh, float rms_eps) {
    int tok = blockIdx.x;
    int h = blockIdx.y;
    int lane = threadIdx.x;
    if (tok >= L || h >= nh) return;

    const int D = nh * 128;
    const int h_off = h * 128;
    const __nv_bfloat16* row = q_in + (size_t)tok * (size_t)D + h_off;
    const float* b = bias_q ? (bias_q + h_off) : nullptr;
    const float* g = q_gamma + h_off;

    float v[4];
    float ss = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int d = lane + k * 32;
        v[k] = __bfloat162float(row[d]) + (b ? b[d] : 0.0f);
        ss = fmaf(v[k], v[k], ss);
    }
    float inv = rsqrtf(warp_sum(ss) * (1.0f / 128.0f) + rms_eps);
    OutT* dst = q_out + ((size_t)h * (size_t)L + (size_t)tok) * 128u;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int d = lane + k * 32;
        float val = v[k] * inv * g[d];
        if constexpr (sizeof(OutT) == 2) dst[d] = __float2bfloat16(val);
        else dst[d] = val;
    }
}

template <typename OutT>
__global__ void k_kv_bias_rmsnorm(const __nv_bfloat16* __restrict__ kv_in,
                                  const float* __restrict__ bias_kv,
                                  const float* __restrict__ k_gamma,
                                  OutT* __restrict__ k_out,
                                  OutT* __restrict__ v_out,
                                  int Lc, int nh, float rms_eps) {
    int tok = blockIdx.x;
    int h = blockIdx.y;
    int lane = threadIdx.x;
    if (tok >= Lc || h >= nh) return;

    const int D = nh * 128;
    const int h_off = h * 128;
    const __nv_bfloat16* row = kv_in + (size_t)tok * (size_t)(2 * D);
    const float* kg = k_gamma + h_off;

    float kv[4];
    float ss = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int d = lane + i * 32;
        kv[i] = __bfloat162float(row[h_off + d]) + (bias_kv ? bias_kv[h_off + d] : 0.0f);
        ss = fmaf(kv[i], kv[i], ss);
    }
    float inv = rsqrtf(warp_sum(ss) * (1.0f / 128.0f) + rms_eps);
    const size_t dst_base = ((size_t)h * (size_t)Lc + (size_t)tok) * 128u;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int d = lane + i * 32;
        float kval = kv[i] * inv * kg[d];
        float vval = __bfloat162float(row[D + h_off + d]) + (bias_kv ? bias_kv[D + h_off + d] : 0.0f);
        if constexpr (sizeof(OutT) == 2) {
            k_out[dst_base + d] = __float2bfloat16(kval);
            v_out[dst_base + d] = __float2bfloat16(vval);
        } else {
            k_out[dst_base + d] = kval;
            v_out[dst_base + d] = vval;
        }
    }
}

__device__ __forceinline__ uint32_t pack_bf16_pair(float a, float b) {
    uint16_t ha = __bfloat16_as_ushort(__float2bfloat16(a));
    uint16_t hb = __bfloat16_as_ushort(__float2bfloat16(b));
    return (uint32_t)ha | ((uint32_t)hb << 16);
}

__device__ __forceinline__ void mma_m16n8k16_bf16_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}

__device__ __forceinline__ void ldmatrix_x4_b16(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr) {
#if __CUDA_ARCH__ >= 800
    asm volatile(
        "ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr));
#endif
}

__device__ __forceinline__ void ldmatrix_x4_trans_b16(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr) {
#if __CUDA_ARCH__ >= 800
    asm volatile(
        "ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr));
#endif
}

// Native sm_89 Register-Resident mma.sync.aligned.m16n8k16 + ldmatrix.x4(.trans)
// Bidirectional FlashAttention-2 (D=128).
// Br = 64 (4 warps x 16 query rows), Bc = 32, 128 threads, 17.4 KB static smem (s_K + s_V).
// Only 2 __syncthreads() per 32-key tile; ldmatrix eliminates all scalar LDS.U16 packing.
// Zero padding mask, exact k < Lk bounds check, FP32 softmax & FP32 V accumulation.
// Q: [nh, Lq, 128], K/V: [nh, Lk, 128] -> out_bf16: [Lq, nh * 128] (token-major).
__global__ void __launch_bounds__(128, 2)
k_fa2_bidir_bf16(const __nv_bfloat16* __restrict__ Q,
                 const __nv_bfloat16* __restrict__ K,
                 const __nv_bfloat16* __restrict__ V,
                 __nv_bfloat16* __restrict__ out_bf16,
                 int Lq, int Lk, int nh) {
    constexpr int kSmemStride = 136;  // +8 padding (272 bytes, 16B aligned for ldmatrix)
    __shared__ __nv_bfloat16 s_K[32 * kSmemStride];  // 8,704 bytes
    __shared__ __nv_bfloat16 s_V[32 * kSmemStride];  // 8,704 bytes

    const int qb = blockIdx.x * 64;
    const int h = blockIdx.y;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;  // 0..7
    const int t = lane & 3;   // 0..3
    const int ld_sub = lane >> 3;  // 0..3 for ldmatrix.x4
    const int ld_row = lane & 7;   // 0..7 for ldmatrix.x4
    if (qb >= Lq || h >= nh) return;

    const float scale_log2 = 0.12751742856178962f;  // (1 / sqrt(128)) * log2(e)
    const __nv_bfloat16* Qh = Q + (size_t)h * (size_t)Lq * 128u;
    const __nv_bfloat16* Kh = K + (size_t)h * (size_t)Lk * 128u;
    const __nv_bfloat16* Vh = V + (size_t)h * (size_t)Lk * 128u;

    const int qr0 = qb + wid * 16 + g;
    const int qr1 = qr0 + 8;

    // Load warp's [16, 128] Q tile directly into registers (32 uint32/lane)
    uint32_t q_reg[8][4];
    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        int d0 = ks * 16 + 2 * t;
        if (qr0 < Lq) {
            q_reg[ks][0] = *reinterpret_cast<const uint32_t*>(Qh + (size_t)qr0 * 128u + d0);
            q_reg[ks][2] = *reinterpret_cast<const uint32_t*>(Qh + (size_t)qr0 * 128u + d0 + 8);
        } else {
            q_reg[ks][0] = 0u;
            q_reg[ks][2] = 0u;
        }
        if (qr1 < Lq) {
            q_reg[ks][1] = *reinterpret_cast<const uint32_t*>(Qh + (size_t)qr1 * 128u + d0);
            q_reg[ks][3] = *reinterpret_cast<const uint32_t*>(Qh + (size_t)qr1 * 128u + d0 + 8);
        } else {
            q_reg[ks][1] = 0u;
            q_reg[ks][3] = 0u;
        }
    }

    // Register-resident FP32 output accumulators: 16 m16n8 tiles covering D = 128
    float o[16][4];
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        o[j][0] = 0.0f; o[j][1] = 0.0f; o[j][2] = 0.0f; o[j][3] = 0.0f;
    }
    float m0 = -FLT_MAX, m1 = -FLT_MAX;
    float l0 = 0.0f, l1 = 0.0f;

    const uint32_t sK_base = static_cast<uint32_t>(__cvta_generic_to_shared(s_K));
    const uint32_t sV_base = static_cast<uint32_t>(__cvta_generic_to_shared(s_V));
    const int k_ld_row_off = ((ld_sub >> 1) << 3) + ld_row;
    const int k_ld_col_off = (ld_sub & 1) << 3;
    const int v_ld_row_off = ((ld_sub & 1) << 3) + ld_row;
    const int v_ld_col_off = (ld_sub >> 1) << 3;

    for (int kv0 = 0; kv0 < Lk; kv0 += 32) {
        const int kv_valid = min(32, Lk - kv0);

        // 1. Load K and V tiles [32, 128] together (only 1 sync before compute!)
        #pragma unroll
        for (int idx = tid; idx < 32 * 16; idx += 128) {
            int r = idx >> 4;
            int c8 = idx & 15;
            uint4* dstK = reinterpret_cast<uint4*>(s_K + r * kSmemStride + c8 * 8);
            uint4* dstV = reinterpret_cast<uint4*>(s_V + r * kSmemStride + c8 * 8);
            if (r < kv_valid) {
                *dstK = *reinterpret_cast<const uint4*>(Kh + (size_t)(kv0 + r) * 128u + c8 * 8);
                *dstV = *reinterpret_cast<const uint4*>(Vh + (size_t)(kv0 + r) * 128u + c8 * 8);
            } else {
                *dstK = make_uint4(0, 0, 0, 0);
                *dstV = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        // 2. QK^T via ldmatrix.x4: [16, 128] @ [128, 32] -> 4 tiles of m16n8 in registers
        float s[4][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            s[nt][0] = 0.0f; s[nt][1] = 0.0f; s[nt][2] = 0.0f; s[nt][3] = 0.0f;
        }
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            int d0 = ks * 16;
            uint32_t kb0, kb1, kb2, kb3;
            uint32_t addr0 = sK_base + (uint32_t)((k_ld_row_off * kSmemStride + d0 + k_ld_col_off) * 2);
            ldmatrix_x4_b16(kb0, kb1, kb2, kb3, addr0);
            mma_m16n8k16_bf16_f32(s[0][0], s[0][1], s[0][2], s[0][3],
                                  q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3], kb0, kb1);
            mma_m16n8k16_bf16_f32(s[1][0], s[1][1], s[1][2], s[1][3],
                                  q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3], kb2, kb3);

            uint32_t addr1 = sK_base + (uint32_t)(((16 + k_ld_row_off) * kSmemStride + d0 + k_ld_col_off) * 2);
            ldmatrix_x4_b16(kb0, kb1, kb2, kb3, addr1);
            mma_m16n8k16_bf16_f32(s[2][0], s[2][1], s[2][2], s[2][3],
                                  q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3], kb0, kb1);
            mma_m16n8k16_bf16_f32(s[3][0], s[3][1], s[3][2], s[3][3],
                                  q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3], kb2, kb3);
        }

        // 3. Register-only online softmax (100% parallel across all 4 warps, 0 smem, fast exp2f)
        float m0_loc = -FLT_MAX;
        float m1_loc = -FLT_MAX;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            int c0 = kv0 + nt * 8 + 2 * t;
            int c1 = c0 + 1;
            s[nt][0] = (c0 < Lk) ? (s[nt][0] * scale_log2) : -FLT_MAX;
            s[nt][1] = (c1 < Lk) ? (s[nt][1] * scale_log2) : -FLT_MAX;
            s[nt][2] = (c0 < Lk) ? (s[nt][2] * scale_log2) : -FLT_MAX;
            s[nt][3] = (c1 < Lk) ? (s[nt][3] * scale_log2) : -FLT_MAX;
            m0_loc = fmaxf(m0_loc, fmaxf(s[nt][0], s[nt][1]));
            m1_loc = fmaxf(m1_loc, fmaxf(s[nt][2], s[nt][3]));
        }
        m0_loc = fmaxf(m0_loc, __shfl_xor_sync(0xFFFFFFFFu, m0_loc, 1));
        m0_loc = fmaxf(m0_loc, __shfl_xor_sync(0xFFFFFFFFu, m0_loc, 2));
        m1_loc = fmaxf(m1_loc, __shfl_xor_sync(0xFFFFFFFFu, m1_loc, 1));
        m1_loc = fmaxf(m1_loc, __shfl_xor_sync(0xFFFFFFFFu, m1_loc, 2));

        float m0_new = fmaxf(m0, m0_loc);
        float m1_new = fmaxf(m1, m1_loc);
        float alpha0 = (m0 > -1e30f) ? exp2f(m0 - m0_new) : 0.0f;
        float alpha1 = (m1 > -1e30f) ? exp2f(m1 - m1_new) : 0.0f;

        float l0_loc = 0.0f, l1_loc = 0.0f;
        uint32_t pa[2][4];  // pa[0]: k=0..15, pa[1]: k=16..31
        #pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            int nt0 = kh * 2;
            int nt1 = kh * 2 + 1;
            int c00 = kv0 + nt0 * 8 + 2 * t;
            int c01 = c00 + 1;
            int c10 = kv0 + nt1 * 8 + 2 * t;
            int c11 = c10 + 1;

            float p00 = (c00 < Lk) ? exp2f(s[nt0][0] - m0_new) : 0.0f;
            float p01 = (c01 < Lk) ? exp2f(s[nt0][1] - m0_new) : 0.0f;
            float p02 = (c00 < Lk) ? exp2f(s[nt0][2] - m1_new) : 0.0f;
            float p03 = (c01 < Lk) ? exp2f(s[nt0][3] - m1_new) : 0.0f;

            float p10 = (c10 < Lk) ? exp2f(s[nt1][0] - m0_new) : 0.0f;
            float p11 = (c11 < Lk) ? exp2f(s[nt1][1] - m0_new) : 0.0f;
            float p12 = (c10 < Lk) ? exp2f(s[nt1][2] - m1_new) : 0.0f;
            float p13 = (c11 < Lk) ? exp2f(s[nt1][3] - m1_new) : 0.0f;

            l0_loc += (p00 + p01) + (p10 + p11);
            l1_loc += (p02 + p03) + (p12 + p13);

            pa[kh][0] = pack_bf16_pair(p00, p01);
            pa[kh][1] = pack_bf16_pair(p02, p03);
            pa[kh][2] = pack_bf16_pair(p10, p11);
            pa[kh][3] = pack_bf16_pair(p12, p13);
        }
        l0_loc += __shfl_xor_sync(0xFFFFFFFFu, l0_loc, 1);
        l0_loc += __shfl_xor_sync(0xFFFFFFFFu, l0_loc, 2);
        l1_loc += __shfl_xor_sync(0xFFFFFFFFu, l1_loc, 1);
        l1_loc += __shfl_xor_sync(0xFFFFFFFFu, l1_loc, 2);

        l0 = l0 * alpha0 + l0_loc;
        l1 = l1 * alpha1 + l1_loc;
        m0 = m0_new;
        m1 = m1_new;

        // Rescale O in registers (zero smem!)
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            o[j][0] *= alpha0;
            o[j][1] *= alpha0;
            o[j][2] *= alpha1;
            o[j][3] *= alpha1;
        }

        // 4. PV via ldmatrix.x4.trans: [16, 32] @ [32, 128] -> accumulate into register o[16][4]
        #pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            int vr = kh * 16 + v_ld_row_off;
            #pragma unroll
            for (int j2 = 0; j2 < 8; ++j2) {
                int j = j2 * 2;
                int dc = j * 8;
                uint32_t vb0, vb1, vb2, vb3;
                uint32_t vaddr = sV_base + (uint32_t)((vr * kSmemStride + dc + v_ld_col_off) * 2);
                ldmatrix_x4_trans_b16(vb0, vb1, vb2, vb3, vaddr);
                mma_m16n8k16_bf16_f32(o[j][0], o[j][1], o[j][2], o[j][3],
                                      pa[kh][0], pa[kh][1], pa[kh][2], pa[kh][3], vb0, vb1);
                mma_m16n8k16_bf16_f32(o[j + 1][0], o[j + 1][1], o[j + 1][2], o[j + 1][3],
                                      pa[kh][0], pa[kh][1], pa[kh][2], pa[kh][3], vb2, vb3);
            }
        }
        __syncthreads();
    }

    // Epilogue: normalize and write directly to token-major out_bf16 [Lq, nh * 128]
    const int D = nh * 128;
    const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    if (qr0 < Lq) {
        __nv_bfloat16* dst0 = out_bf16 + (size_t)qr0 * (size_t)D + (size_t)h * 128u;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            *reinterpret_cast<uint32_t*>(dst0 + j * 8 + 2 * t) =
                pack_bf16_pair(o[j][0] * inv_l0, o[j][1] * inv_l0);
        }
    }
    if (qr1 < Lq) {
        __nv_bfloat16* dst1 = out_bf16 + (size_t)qr1 * (size_t)D + (size_t)h * 128u;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            *reinterpret_cast<uint32_t*>(dst1 + j * 8 + 2 * t) =
                pack_bf16_pair(o[j][2] * inv_l1, o[j][3] * inv_l1);
        }
    }
}

// Exact FP32 SDPA for short Lk (e.g. Pixal3D Lk=5 global tokens, or any Lk <= 256).
// Grid: (Lq, nh), Block: 32 threads (1 warp per (q_row, head)).
__global__ void k_sdpa_exact_f32(const float* __restrict__ Q,
                                 const float* __restrict__ K,
                                 const float* __restrict__ V,
                                 __nv_bfloat16* __restrict__ out_bf16,
                                 float* __restrict__ out_f32,
                                 int Lq, int Lk, int nh) {
    int q = blockIdx.x;
    int h = blockIdx.y;
    int lane = threadIdx.x;
    if (q >= Lq || h >= nh) return;

    const float scale = 0.08838834764831844f;
    const float* qr = Q + ((size_t)h * (size_t)Lq + (size_t)q) * 128u;
    const float* Kh = K + (size_t)h * (size_t)Lk * 128u;
    const float* Vh = V + (size_t)h * (size_t)Lk * 128u;

    float qv[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) qv[i] = qr[lane + i * 32];

    // Online exact softmax + V accumulation in registers (works for any Lk!)
    float m_run = -FLT_MAX;
    float l_run = 0.0f;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int k = 0; k < Lk; ++k) {
        const float* kr = Kh + (size_t)k * 128u;
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) dot = fmaf(qv[i], kr[lane + i * 32], dot);
        float score = warp_sum(dot) * scale;

        float m_new = fmaxf(m_run, score);
        float alpha = (m_run > -1e30f) ? expf(m_run - m_new) : 0.0f;
        float p = expf(score - m_new);
        l_run = l_run * alpha + p;
        m_run = m_new;

        const float* vr = Vh + (size_t)k * 128u;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            acc[i] = fmaf(p, vr[lane + i * 32], acc[i] * alpha);
        }
    }

    float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
    const size_t o_base = (size_t)q * (size_t)(nh * 128) + (size_t)h * 128u;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int d = lane + i * 32;
        float v = acc[i] * inv_l;
        if (out_bf16) out_bf16[o_base + d] = __float2bfloat16(v);
        if (out_f32) out_f32[o_base + d] = v;
    }
}

__global__ void k_bias_gelu_tanh_bf16(const __nv_bfloat16* __restrict__ in,
                                      const float* __restrict__ bias,
                                      __nv_bfloat16* __restrict__ out,
                                      int L, int D) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)L * (size_t)D;
    if (idx >= tot) return;
    int col = (int)(idx % (size_t)D);
    float x = __bfloat162float(in[idx]) + (bias ? bias[col] : 0.0f);
    // Exact PyTorch GELU(approximate='tanh'): 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    float inner = kSqrt2OverPi * fmaf(0.044715f * x * x, x, x);
    float y = 0.5f * x * (1.0f + tanhf(inner));
    out[idx] = __float2bfloat16(y);
}

__global__ void k_gated_residual_add_bf16(float* __restrict__ h,
                                          const __nv_bfloat16* __restrict__ sub,
                                          const float* __restrict__ bias,
                                          const float* __restrict__ gate,
                                          int L, int D) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)L * (size_t)D;
    if (idx >= tot) return;
    int col = (int)(idx % (size_t)D);
    float v = __bfloat162float(sub[idx]) + (bias ? bias[col] : 0.0f);
    if (gate) v *= gate[col];
    h[idx] += v;
}

__global__ void k_residual_add_f32(float* __restrict__ h,
                                   const float* __restrict__ sub,
                                   const float* __restrict__ bias,
                                   int L, int D) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)L * (size_t)D;
    if (idx >= tot) return;
    int col = (int)(idx % (size_t)D);
    h[idx] += sub[idx] + (bias ? bias[col] : 0.0f);
}

}  // namespace

void launch_dequant_q4_0_to_bf16(const uint8_t* src_q4, __nv_bfloat16* dst_bf16,
                                 size_t numel, cudaStream_t stream) {
    size_t nblocks = numel / 32u;
    size_t nthreads = nblocks * 16u;
    int grid = (int)((nthreads + 255u) / 256u);
    k_dequant_q4_0<__nv_bfloat16><<<grid, 256, 0, stream>>>(src_q4, dst_bf16, nblocks);
}

void launch_dequant_q4_0_to_f32(const uint8_t* src_q4, float* dst_f32,
                                size_t numel, cudaStream_t stream) {
    size_t nblocks = numel / 32u;
    size_t nthreads = nblocks * 16u;
    int grid = (int)((nthreads + 255u) / 256u);
    k_dequant_q4_0<float><<<grid, 256, 0, stream>>>(src_q4, dst_f32, nblocks);
}

void launch_dequant_q4_0_to_fp8(const uint8_t* src_q4, uint8_t* dst_fp8,
                                size_t numel, float inv_scale, cudaStream_t stream) {
    size_t nblocks = numel / 32u;
    size_t nthreads = nblocks * 16u;
    int grid = (int)((nthreads + 255u) / 256u);
    k_dequant_q4_0_fp8<<<grid, 256, 0, stream>>>(src_q4, dst_fp8, nblocks, inv_scale);
}

void launch_dequant_q8_0_to_bf16(const uint8_t* src_q8, __nv_bfloat16* dst_bf16,
                                 size_t numel, cudaStream_t stream) {
    size_t nblocks = numel / 32u;
    size_t nthreads = nblocks * 32u;
    int grid = (int)((nthreads + 255u) / 256u);
    k_dequant_q8_0<__nv_bfloat16><<<grid, 256, 0, stream>>>(src_q8, dst_bf16, nblocks);
}

void launch_dequant_q8_0_to_f32(const uint8_t* src_q8, float* dst_f32,
                                size_t numel, cudaStream_t stream) {
    size_t nblocks = numel / 32u;
    size_t nthreads = nblocks * 32u;
    int grid = (int)((nthreads + 255u) / 256u);
    k_dequant_q8_0<float><<<grid, 256, 0, stream>>>(src_q8, dst_f32, nblocks);
}

void launch_dequant_q8_0_to_fp8(const uint8_t* src_q8, uint8_t* dst_fp8,
                                size_t numel, float inv_scale, cudaStream_t stream) {
    size_t nblocks = numel / 32u;
    size_t nthreads = nblocks * 32u;
    int grid = (int)((nthreads + 255u) / 256u);
    k_dequant_q8_0_fp8<<<grid, 256, 0, stream>>>(src_q8, dst_fp8, nblocks, inv_scale);
}

void launch_quant_bf16_to_fp8_dynamic(const __nv_bfloat16* src_bf16, uint8_t* dst_fp8,
                                      size_t numel, float* d_amax_and_scale,
                                      cudaStream_t stream) {
    cudaMemsetAsync(d_amax_and_scale, 0, sizeof(float), stream);
    size_t n8 = (numel + 7u) / 8u;
    int grid_a = (int)std::min<size_t>((n8 + 255u) / 256u, 512u);
    if (grid_a < 1) grid_a = 1;
    k_amax_bf16<<<grid_a, 256, 0, stream>>>(src_bf16, numel, d_amax_and_scale);
    size_t n4 = (numel + 3u) / 4u;
    int grid_q = (int)((n4 + 255u) / 256u);
    if (grid_q < 1) grid_q = 1;
    k_quant_bf16_to_fp8<<<grid_q, 256, 0, stream>>>(src_bf16, dst_fp8, numel, d_amax_and_scale);
}

void launch_f16_to_bf16(const uint16_t* src_f16, __nv_bfloat16* dst_bf16,
                        size_t numel, cudaStream_t stream) {
    int grid = (int)((numel + 255u) / 256u);
    k_f16_to_bf16<<<grid, 256, 0, stream>>>(src_f16, dst_bf16, numel);
}

void launch_f16_to_f32(const uint16_t* src_f16, float* dst_f32,
                       size_t numel, cudaStream_t stream) {
    int grid = (int)((numel + 255u) / 256u);
    k_f16_to_f32<<<grid, 256, 0, stream>>>(src_f16, dst_f32, numel);
}

void launch_bf16_to_f32(const __nv_bfloat16* src_bf16, float* dst_f32,
                        size_t numel, cudaStream_t stream) {
    int grid = (int)((numel + 255u) / 256u);
    k_bf16_to_f32<<<grid, 256, 0, stream>>>(src_bf16, dst_f32, numel);
}

void launch_f32_to_bf16(const float* src_f32, __nv_bfloat16* dst_bf16,
                        size_t numel, cudaStream_t stream) {
    int grid = (int)((numel + 255u) / 256u);
    k_f32_to_bf16<<<grid, 256, 0, stream>>>(src_f32, dst_bf16, numel);
}

void launch_silu_f32(float* x, int N, cudaStream_t stream) {
    int grid = (N + 255) / 256;
    k_silu_f32<<<grid, 256, 0, stream>>>(x, N);
}

void launch_vec_add_f32(const float* a, const float* b, float* out, int N, cudaStream_t stream) {
    int grid = (N + 255) / 256;
    k_vec_add_f32<<<grid, 256, 0, stream>>>(a, b, out, N);
}

void launch_add_bias_f32(float* x, const float* bias, int L, int D, cudaStream_t stream) {
    size_t tot = (size_t)L * (size_t)D;
    int grid = (int)((tot + 255u) / 256u);
    k_add_bias_f32<<<grid, 256, 0, stream>>>(x, bias, L, D);
}

void launch_layernorm_modulate_bf16(const float* h,
                                    const float* norm_w, const float* norm_b,
                                    const float* scale, const float* shift,
                                    __nv_bfloat16* out_bf16,
                                    int L, int D, float eps, cudaStream_t stream) {
    k_layernorm_modulate<__nv_bfloat16><<<L, 256, 0, stream>>>(
        h, norm_w, norm_b, scale, shift, out_bf16, L, D, eps);
}

void launch_layernorm_f32(const float* h,
                          const float* norm_w, const float* norm_b,
                          const float* scale, const float* shift,
                          float* out_f32,
                          int L, int D, float eps, cudaStream_t stream) {
    k_layernorm_modulate<float><<<L, 256, 0, stream>>>(
        h, norm_w, norm_b, scale, shift, out_f32, L, D, eps);
}

void launch_qkv_bias_rmsnorm_rope3d_bf16(const __nv_bfloat16* qkv_bf16,
                                         const float* bias_qkv,
                                         const float* q_gamma, const float* k_gamma,
                                         const float* rope_cos, const float* rope_sin,
                                         __nv_bfloat16* q_out, __nv_bfloat16* k_out, __nv_bfloat16* v_out,
                                         int L, int nh, float rms_eps, cudaStream_t stream) {
    dim3 grid(L, nh);
    k_qkv_bias_rmsnorm_rope3d_bf16<<<grid, 32, 0, stream>>>(
        qkv_bf16, bias_qkv, q_gamma, k_gamma, rope_cos, rope_sin,
        q_out, k_out, v_out, L, nh, rms_eps);
}

void launch_q_bias_rmsnorm_bf16(const __nv_bfloat16* q_in, const float* bias_q,
                                const float* q_gamma, __nv_bfloat16* q_out,
                                int L, int nh, float rms_eps, cudaStream_t stream) {
    dim3 grid(L, nh);
    k_q_bias_rmsnorm<__nv_bfloat16><<<grid, 32, 0, stream>>>(q_in, bias_q, q_gamma, q_out, L, nh, rms_eps);
}

void launch_q_bias_rmsnorm_f32(const __nv_bfloat16* q_in, const float* bias_q,
                               const float* q_gamma, float* q_out,
                               int L, int nh, float rms_eps, cudaStream_t stream) {
    dim3 grid(L, nh);
    k_q_bias_rmsnorm<float><<<grid, 32, 0, stream>>>(q_in, bias_q, q_gamma, q_out, L, nh, rms_eps);
}

void launch_kv_bias_rmsnorm_bf16(const __nv_bfloat16* kv_in, const float* bias_kv,
                                 const float* k_gamma,
                                 __nv_bfloat16* k_out, __nv_bfloat16* v_out,
                                 int Lc, int nh, float rms_eps, cudaStream_t stream) {
    dim3 grid(Lc, nh);
    k_kv_bias_rmsnorm<__nv_bfloat16><<<grid, 32, 0, stream>>>(
        kv_in, bias_kv, k_gamma, k_out, v_out, Lc, nh, rms_eps);
}

void launch_kv_bias_rmsnorm_f32(const __nv_bfloat16* kv_in, const float* bias_kv,
                                const float* k_gamma,
                                float* k_out, float* v_out,
                                int Lc, int nh, float rms_eps, cudaStream_t stream) {
    dim3 grid(Lc, nh);
    k_kv_bias_rmsnorm<float><<<grid, 32, 0, stream>>>(
        kv_in, bias_kv, k_gamma, k_out, v_out, Lc, nh, rms_eps);
}

void launch_fa2_bidir_bf16(const __nv_bfloat16* Q, const __nv_bfloat16* K, const __nv_bfloat16* V,
                           __nv_bfloat16* out_bf16,
                           int Lq, int Lk, int nh, cudaStream_t stream) {
    dim3 grid((Lq + 63) / 64, nh);
    k_fa2_bidir_bf16<<<grid, 128, 0, stream>>>(Q, K, V, out_bf16, Lq, Lk, nh);
}

void launch_sdpa_exact_f32(const float* Q, const float* K, const float* V,
                           __nv_bfloat16* out_bf16, float* out_f32,
                           int Lq, int Lk, int nh, cudaStream_t stream) {
    dim3 grid(Lq, nh);
    k_sdpa_exact_f32<<<grid, 32, 0, stream>>>(Q, K, V, out_bf16, out_f32, Lq, Lk, nh);
}

void launch_bias_gelu_tanh_bf16(const __nv_bfloat16* in_bf16, const float* bias,
                                __nv_bfloat16* out_bf16,
                                int L, int D, cudaStream_t stream) {
    size_t tot = (size_t)L * (size_t)D;
    int grid = (int)((tot + 255u) / 256u);
    k_bias_gelu_tanh_bf16<<<grid, 256, 0, stream>>>(in_bf16, bias, out_bf16, L, D);
}

void launch_gated_residual_add_bf16(float* h_f32, const __nv_bfloat16* sub_bf16,
                                    const float* bias, const float* gate,
                                    int L, int D, cudaStream_t stream) {
    size_t tot = (size_t)L * (size_t)D;
    int grid = (int)((tot + 255u) / 256u);
    k_gated_residual_add_bf16<<<grid, 256, 0, stream>>>(h_f32, sub_bf16, bias, gate, L, D);
}

void launch_residual_add_f32(float* h_f32, const float* sub_f32,
                             const float* bias,
                             int L, int D, cudaStream_t stream) {
    size_t tot = (size_t)L * (size_t)D;
    int grid = (int)((tot + 255u) / 256u);
    k_residual_add_f32<<<grid, 256, 0, stream>>>(h_f32, sub_f32, bias, L, D);
}

}  // namespace wg3d::cuda
