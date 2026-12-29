#include "models/muse_glimmer/cuda/kernels.cuh"
#include "models/muse_glimmer/config.hpp"
#include "cuda/kernel_primitives.cuh"
#include "pinforge_kv.hpp"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cfloat>
#include <climits>
#include <cmath>
#include <cstdint>
#include <type_traits>

namespace ink {

namespace {

__device__ __forceinline__ float mg_bf2f(__nv_bfloat16 v) {
    return __bfloat162float(v);
}

__device__ __forceinline__ __nv_bfloat16 mg_f2bf(float v) {
    return __float2bfloat16(v);
}

__device__ __forceinline__ float2 mg_bf16x2_u32_to_f32x2(uint32_t pair) {
    const uint32_t lo = (pair & 0xFFFFu) << 16;
    const uint32_t hi = pair & 0xFFFF0000u;
    return make_float2(__uint_as_float(lo), __uint_as_float(hi));
}

__device__ __forceinline__ uint32_t mg_pack_bf16x2(float a, float b) {
    const __nv_bfloat162 p = __floats2bfloat162_rn(a, b);
    uint32_t u;
    __builtin_memcpy(&u, &p, 4);
    return u;
}

__device__ __forceinline__ uint4 mg_nt_load_u4(const uint8_t* ptr) {
    return __ldcs(reinterpret_cast<const uint4*>(ptr));
}

__device__ __forceinline__ uint2 mg_nt_load_u2(const uint8_t* ptr) {
    return __ldcs(reinterpret_cast<const uint2*>(ptr));
}

__device__ __forceinline__ uint16_t mg_nt_load_u16(const uint8_t* ptr) {
    return __ldcs(reinterpret_cast<const uint16_t*>(ptr));
}

__device__ __forceinline__ uint8_t mg_nt_load_u8(const uint8_t* ptr) {
    return __ldcs(ptr);
}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 1000
__device__ __forceinline__ float mg_e2m1(uint32_t nib) {
    static constexpr float kLut[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return kLut[nib & 0xFu];
}
#endif

__device__ __forceinline__ __half2 mg_e2m1x2_to_h2(uint32_t byte_val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    const __half2_raw hr = __nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)byte_val, __NV_E2M1);
    return *reinterpret_cast<const __half2*>(&hr);
#else
    return __floats2half2_rn(mg_e2m1(byte_val & 0xFu), mg_e2m1((byte_val >> 4) & 0xFu));
#endif
}

__device__ __forceinline__ float2 mg_e2m1x2_to_f32x2(uint32_t byte_val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    return __half22float2(mg_e2m1x2_to_h2(byte_val));
#else
    return make_float2(mg_e2m1(byte_val & 0xFu), mg_e2m1((byte_val >> 4) & 0xFu));
#endif
}

__device__ __forceinline__ float mg_e4m3(uint8_t code) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    const __half_raw hr = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)code, __NV_E4M3);
    return __half2float(*reinterpret_cast<const __half*>(&hr));
#else
    const uint32_t mag = code & 0x7Fu;
    if (mag == 0x7Fu) return 0.0f;
    const uint32_t sign = (uint32_t)(code & 0x80u) << 24;
    if (mag < 8u) {
        const float v = (float)mag * 0x1p-9f;
        return (code & 0x80u) ? -v : v;
    }
    const uint32_t bits = sign | ((mag << 20) + (120u << 23));
    return __uint_as_float(bits);
#endif
}

__device__ __forceinline__ float2 mg_e4m3x2_to_f32x2(uint16_t s2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    const __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)s2, __NV_E4M3);
    return __half22float2(*reinterpret_cast<const __half2*>(&hr));
#else
    return make_float2(mg_e4m3((uint8_t)(s2 & 0xFFu)), mg_e4m3((uint8_t)(s2 >> 8)));
#endif
}

__device__ __forceinline__ __half2 mg_e4m3_to_h2(uint8_t code) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    const __half_raw hr = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)code, __NV_E4M3);
    return __half2half2(*reinterpret_cast<const __half*>(&hr));
#else
    return __float2half2_rn(mg_e4m3(code));
#endif
}

__device__ __forceinline__ __half2 mg_bf16x2_u32_to_h2(uint32_t pair, float scale) {
    const float2 f = mg_bf16x2_u32_to_f32x2(pair);
    return __floats2half2_rn(f.x * scale, f.y * scale);
}

__device__ __forceinline__ float mg_dot16_nvfp4_h2(
    uint32_t w0, uint32_t w1, float sc, const __half2* hx) {
    __half2 a0 = __hmul2(mg_e2m1x2_to_h2(w0 & 0xFFu), hx[0]);
    __half2 a1 = __hmul2(mg_e2m1x2_to_h2((w0 >> 8) & 0xFFu), hx[1]);
    a0 = __hfma2(mg_e2m1x2_to_h2((w0 >> 16) & 0xFFu), hx[2], a0);
    a1 = __hfma2(mg_e2m1x2_to_h2((w0 >> 24) & 0xFFu), hx[3], a1);
    a0 = __hfma2(mg_e2m1x2_to_h2(w1 & 0xFFu), hx[4], a0);
    a1 = __hfma2(mg_e2m1x2_to_h2((w1 >> 8) & 0xFFu), hx[5], a1);
    a0 = __hfma2(mg_e2m1x2_to_h2((w1 >> 16) & 0xFFu), hx[6], a0);
    a1 = __hfma2(mg_e2m1x2_to_h2((w1 >> 24) & 0xFFu), hx[7], a1);
    const float2 s0 = __half22float2(a0);
    const float2 s1 = __half22float2(a1);
    return ((s0.x + s0.y) + (s1.x + s1.y)) * sc;
}

__device__ __forceinline__ float mg_warp_sum(float v) {
    return wg_warp_reduce_sum_xor(v);
}

__device__ __forceinline__ float mg_block_sum(float v, float* smem) {
    return wg_block_reduce_sum_xor(v, smem);
}

__device__ __forceinline__ void mg_unpack16_e2m1_scaled(
    uint32_t w0, uint32_t w1, float sc, float* out) {
    const float2 p0 = mg_e2m1x2_to_f32x2(w0 & 0xFFu);
    const float2 p1 = mg_e2m1x2_to_f32x2((w0 >> 8) & 0xFFu);
    const float2 p2 = mg_e2m1x2_to_f32x2((w0 >> 16) & 0xFFu);
    const float2 p3 = mg_e2m1x2_to_f32x2((w0 >> 24) & 0xFFu);
    const float2 p4 = mg_e2m1x2_to_f32x2(w1 & 0xFFu);
    const float2 p5 = mg_e2m1x2_to_f32x2((w1 >> 8) & 0xFFu);
    const float2 p6 = mg_e2m1x2_to_f32x2((w1 >> 16) & 0xFFu);
    const float2 p7 = mg_e2m1x2_to_f32x2((w1 >> 24) & 0xFFu);
    out[0] = p0.x * sc; out[1] = p0.y * sc;
    out[2] = p1.x * sc; out[3] = p1.y * sc;
    out[4] = p2.x * sc; out[5] = p2.y * sc;
    out[6] = p3.x * sc; out[7] = p3.y * sc;
    out[8] = p4.x * sc; out[9] = p4.y * sc;
    out[10] = p5.x * sc; out[11] = p5.y * sc;
    out[12] = p6.x * sc; out[13] = p6.y * sc;
    out[14] = p7.x * sc; out[15] = p7.y * sc;
}

__device__ __forceinline__ void mg_unpack16_e2m1_bf16x2(uint32_t w0, uint32_t w1, __nv_bfloat162* wb) {
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const float2 f0 = mg_e2m1x2_to_f32x2((w0 >> (p * 8)) & 0xFFu);
        wb[p] = __floats2bfloat162_rn(f0.x, f0.y);
        const float2 f1 = mg_e2m1x2_to_f32x2((w1 >> (p * 8)) & 0xFFu);
        wb[4 + p] = __floats2bfloat162_rn(f1.x, f1.y);
    }
}

__device__ __forceinline__ float mg_dot16_bf16x2(uint4 xv0, uint4 xv1, const __nv_bfloat162* wb, float sc) {
    const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
    const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
    __nv_bfloat162 s0 = __hmul2(wb[0], p0[0]);
    __nv_bfloat162 s1 = __hmul2(wb[1], p0[1]);
    s0 = __hfma2(wb[2], p0[2], s0);
    s1 = __hfma2(wb[3], p0[3], s1);
    s0 = __hfma2(wb[4], p1[0], s0);
    s1 = __hfma2(wb[5], p1[1], s1);
    s0 = __hfma2(wb[6], p1[2], s0);
    s1 = __hfma2(wb[7], p1[3], s1);
    const float2 f0 = __bfloat1622float2(__hadd2(s0, s1));
    return (f0.x + f0.y) * sc;
}

__global__ void mg_embed_norm_nvfp4_kernel(
    const int32_t* __restrict__ d_tokens,
    const uint8_t* __restrict__ w_fp4,
    const uint8_t* __restrict__ w_sc,
    float global_scale,
    __nv_bfloat16* __restrict__ out,
    int T,
    int D,
    int vocab_size,
    float eps) {
    const int t = blockIdx.x;
    if (t >= T) return;
    int32_t tok = d_tokens[t];
    if (tok < 0 || tok >= vocab_size) tok = 0;

    const uint8_t* row_fp4 = w_fp4 + (size_t)tok * (size_t)(D >> 1);
    const uint8_t* row_sc = w_sc + (size_t)tok * (size_t)(D >> 4);
    __nv_bfloat16* out_row = out + (size_t)t * (size_t)D;

    const int n_blks = D >> 4;
    float ss = 0.0f;
    for (int b = threadIdx.x; b < n_blks; b += blockDim.x) {
        const float sc = mg_e4m3(row_sc[b]) * global_scale;
        const uint2 w8 = *reinterpret_cast<const uint2*>(row_fp4 + (size_t)b * 8u);
        float vals[16];
        mg_unpack16_e2m1_scaled(w8.x, w8.y, sc, vals);
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            ss += vals[i] * vals[i];
            out_row[b * 16 + i] = mg_f2bf(vals[i]);
        }
    }
    if (eps < 0.0f) return;

    __shared__ float smem[32];
    const float total_ss = mg_block_sum(ss, smem);
    const float inv_rms = rsqrtf(total_ss / (float)D + eps);
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        out_row[i] = mg_f2bf(mg_bf2f(out_row[i]) * inv_rms);
    }
}

__global__ void mg_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int rows,
    int D,
    float eps,
    bool centered) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const __nv_bfloat16* xr = x + (size_t)r * (size_t)D;
    __nv_bfloat16* orow = out + (size_t)r * (size_t)D;
    const int n_u4 = D >> 3;
    const uint4* xu4 = reinterpret_cast<const uint4*>(xr);
    uint4* ou4 = reinterpret_cast<uint4*>(orow);

    float ss = 0.0f;
    for (int i = threadIdx.x; i < n_u4; i += blockDim.x) {
        const uint4 xv = xu4[i];
        const float2 f0 = mg_bf16x2_u32_to_f32x2(xv.x);
        const float2 f1 = mg_bf16x2_u32_to_f32x2(xv.y);
        const float2 f2 = mg_bf16x2_u32_to_f32x2(xv.z);
        const float2 f3 = mg_bf16x2_u32_to_f32x2(xv.w);
        ss = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, fmaf(f1.x, f1.x, fmaf(f1.y, f1.y, ss))));
        ss = fmaf(f2.x, f2.x, fmaf(f2.y, f2.y, fmaf(f3.x, f3.x, fmaf(f3.y, f3.y, ss))));
    }
    __shared__ float smem[32];
    const float total_ss = mg_block_sum(ss, smem);
    const float inv_rms = rsqrtf(total_ss / (float)D + eps);

    if (w) {
        const uint4* wu4 = reinterpret_cast<const uint4*>(w);
        const float bias = centered ? 1.0f : 0.0f;
        for (int i = threadIdx.x; i < n_u4; i += blockDim.x) {
            const uint4 xv = xu4[i];
            const uint4 wv = wu4[i];
            const float2 x0 = mg_bf16x2_u32_to_f32x2(xv.x), w0 = mg_bf16x2_u32_to_f32x2(wv.x);
            const float2 x1 = mg_bf16x2_u32_to_f32x2(xv.y), w1 = mg_bf16x2_u32_to_f32x2(wv.y);
            const float2 x2 = mg_bf16x2_u32_to_f32x2(xv.z), w2 = mg_bf16x2_u32_to_f32x2(wv.z);
            const float2 x3 = mg_bf16x2_u32_to_f32x2(xv.w), w3 = mg_bf16x2_u32_to_f32x2(wv.w);
            uint4 ov;
            ov.x = mg_pack_bf16x2(x0.x * inv_rms * (bias + w0.x), x0.y * inv_rms * (bias + w0.y));
            ov.y = mg_pack_bf16x2(x1.x * inv_rms * (bias + w1.x), x1.y * inv_rms * (bias + w1.y));
            ov.z = mg_pack_bf16x2(x2.x * inv_rms * (bias + w2.x), x2.y * inv_rms * (bias + w2.y));
            ov.w = mg_pack_bf16x2(x3.x * inv_rms * (bias + w3.x), x3.y * inv_rms * (bias + w3.y));
            ou4[i] = ov;
        }
    } else {
        for (int i = threadIdx.x; i < n_u4; i += blockDim.x) {
            const uint4 xv = xu4[i];
            const float2 x0 = mg_bf16x2_u32_to_f32x2(xv.x);
            const float2 x1 = mg_bf16x2_u32_to_f32x2(xv.y);
            const float2 x2 = mg_bf16x2_u32_to_f32x2(xv.z);
            const float2 x3 = mg_bf16x2_u32_to_f32x2(xv.w);
            uint4 ov;
            ov.x = mg_pack_bf16x2(x0.x * inv_rms, x0.y * inv_rms);
            ov.y = mg_pack_bf16x2(x1.x * inv_rms, x1.y * inv_rms);
            ov.z = mg_pack_bf16x2(x2.x * inv_rms, x2.y * inv_rms);
            ov.w = mg_pack_bf16x2(x3.x * inv_rms, x3.y * inv_rms);
            ou4[i] = ov;
        }
    }
}

__global__ void mg_centered_rmsnorm_residual_add_kernel(
    const __nv_bfloat16* __restrict__ sub_out,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ residual,
    int rows,
    int D,
    float eps) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int n_u4 = D >> 3;
    const uint4* su4 = reinterpret_cast<const uint4*>(sub_out + (size_t)r * (size_t)D);
    const uint4* wu4 = reinterpret_cast<const uint4*>(w);
    uint4* ru4 = reinterpret_cast<uint4*>(residual + (size_t)r * (size_t)D);

    float ss = 0.0f;
    for (int i = threadIdx.x; i < n_u4; i += blockDim.x) {
        const uint4 sv = su4[i];
        const float2 f0 = mg_bf16x2_u32_to_f32x2(sv.x);
        const float2 f1 = mg_bf16x2_u32_to_f32x2(sv.y);
        const float2 f2 = mg_bf16x2_u32_to_f32x2(sv.z);
        const float2 f3 = mg_bf16x2_u32_to_f32x2(sv.w);
        ss = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, fmaf(f1.x, f1.x, fmaf(f1.y, f1.y, ss))));
        ss = fmaf(f2.x, f2.x, fmaf(f2.y, f2.y, fmaf(f3.x, f3.x, fmaf(f3.y, f3.y, ss))));
    }
    __shared__ float smem[32];
    const float total_ss = mg_block_sum(ss, smem);
    const float inv_rms = rsqrtf(total_ss / (float)D + eps);

    for (int i = threadIdx.x; i < n_u4; i += blockDim.x) {
        const uint4 sv = su4[i], wv = wu4[i], rv = ru4[i];
        const float2 s0 = mg_bf16x2_u32_to_f32x2(sv.x), w0 = mg_bf16x2_u32_to_f32x2(wv.x), r0 = mg_bf16x2_u32_to_f32x2(rv.x);
        const float2 s1 = mg_bf16x2_u32_to_f32x2(sv.y), w1 = mg_bf16x2_u32_to_f32x2(wv.y), r1 = mg_bf16x2_u32_to_f32x2(rv.y);
        const float2 s2 = mg_bf16x2_u32_to_f32x2(sv.z), w2 = mg_bf16x2_u32_to_f32x2(wv.z), r2 = mg_bf16x2_u32_to_f32x2(rv.z);
        const float2 s3 = mg_bf16x2_u32_to_f32x2(sv.w), w3 = mg_bf16x2_u32_to_f32x2(wv.w), r3 = mg_bf16x2_u32_to_f32x2(rv.w);
        uint4 ov;
        ov.x = mg_pack_bf16x2(r0.x + s0.x * inv_rms * (1.0f + w0.x), r0.y + s0.y * inv_rms * (1.0f + w0.y));
        ov.y = mg_pack_bf16x2(r1.x + s1.x * inv_rms * (1.0f + w1.x), r1.y + s1.y * inv_rms * (1.0f + w1.y));
        ov.z = mg_pack_bf16x2(r2.x + s2.x * inv_rms * (1.0f + w2.x), r2.y + s2.y * inv_rms * (1.0f + w2.y));
        ov.w = mg_pack_bf16x2(r3.x + s3.x * inv_rms * (1.0f + w3.x), r3.y + s3.y * inv_rms * (1.0f + w3.y));
        ru4[i] = ov;
    }
}

__global__ void mg_post_norm_res_pre_norm_kernel(
    const __nv_bfloat16* __restrict__ sub_out,
    const __nv_bfloat16* __restrict__ post_w,
    __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ next_w,
    __nv_bfloat16* __restrict__ next_norm_out,
    int rows,
    int D,
    float post_eps,
    float next_eps,
    bool next_centered) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int n_u4 = D >> 3;
    const uint4* su4 = reinterpret_cast<const uint4*>(sub_out + (size_t)r * (size_t)D);
    const uint4* pwu4 = reinterpret_cast<const uint4*>(post_w);
    uint4* ru4 = reinterpret_cast<uint4*>(residual + (size_t)r * (size_t)D);
    const uint4* nwu4 = reinterpret_cast<const uint4*>(next_w);
    uint4* nu4 = reinterpret_cast<uint4*>(next_norm_out + (size_t)r * (size_t)D);

    float ss1 = 0.0f;
    for (int i = threadIdx.x; i < n_u4; i += blockDim.x) {
        const uint4 sv = su4[i];
        const float2 f0 = mg_bf16x2_u32_to_f32x2(sv.x);
        const float2 f1 = mg_bf16x2_u32_to_f32x2(sv.y);
        const float2 f2 = mg_bf16x2_u32_to_f32x2(sv.z);
        const float2 f3 = mg_bf16x2_u32_to_f32x2(sv.w);
        ss1 = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, fmaf(f1.x, f1.x, fmaf(f1.y, f1.y, ss1))));
        ss1 = fmaf(f2.x, f2.x, fmaf(f2.y, f2.y, fmaf(f3.x, f3.x, fmaf(f3.y, f3.y, ss1))));
    }
    __shared__ float smem[32];
    const float total_ss1 = mg_block_sum(ss1, smem);
    const float inv_rms1 = rsqrtf(total_ss1 / (float)D + post_eps);

    float ss2 = 0.0f;
    for (int i = threadIdx.x; i < n_u4; i += blockDim.x) {
        const uint4 sv = su4[i], pwv = pwu4[i], rv = ru4[i];
        const float2 s0 = mg_bf16x2_u32_to_f32x2(sv.x), w0 = mg_bf16x2_u32_to_f32x2(pwv.x), r0 = mg_bf16x2_u32_to_f32x2(rv.x);
        const float2 s1 = mg_bf16x2_u32_to_f32x2(sv.y), w1 = mg_bf16x2_u32_to_f32x2(pwv.y), r1 = mg_bf16x2_u32_to_f32x2(rv.y);
        const float2 s2 = mg_bf16x2_u32_to_f32x2(sv.z), w2 = mg_bf16x2_u32_to_f32x2(pwv.z), r2 = mg_bf16x2_u32_to_f32x2(rv.z);
        const float2 s3 = mg_bf16x2_u32_to_f32x2(sv.w), w3 = mg_bf16x2_u32_to_f32x2(pwv.w), r3 = mg_bf16x2_u32_to_f32x2(rv.w);
        uint4 uv;
        uv.x = mg_pack_bf16x2(r0.x + s0.x * inv_rms1 * (1.0f + w0.x), r0.y + s0.y * inv_rms1 * (1.0f + w0.y));
        uv.y = mg_pack_bf16x2(r1.x + s1.x * inv_rms1 * (1.0f + w1.x), r1.y + s1.y * inv_rms1 * (1.0f + w1.y));
        uv.z = mg_pack_bf16x2(r2.x + s2.x * inv_rms1 * (1.0f + w2.x), r2.y + s2.y * inv_rms1 * (1.0f + w2.y));
        uv.w = mg_pack_bf16x2(r3.x + s3.x * inv_rms1 * (1.0f + w3.x), r3.y + s3.y * inv_rms1 * (1.0f + w3.y));
        ru4[i] = uv;
        const float2 u0 = mg_bf16x2_u32_to_f32x2(uv.x);
        const float2 u1 = mg_bf16x2_u32_to_f32x2(uv.y);
        const float2 u2 = mg_bf16x2_u32_to_f32x2(uv.z);
        const float2 u3 = mg_bf16x2_u32_to_f32x2(uv.w);
        ss2 = fmaf(u0.x, u0.x, fmaf(u0.y, u0.y, fmaf(u1.x, u1.x, fmaf(u1.y, u1.y, ss2))));
        ss2 = fmaf(u2.x, u2.x, fmaf(u2.y, u2.y, fmaf(u3.x, u3.x, fmaf(u3.y, u3.y, ss2))));
    }
    const float total_ss2 = mg_block_sum(ss2, smem);
    const float inv_rms2 = rsqrtf(total_ss2 / (float)D + next_eps);
    const float bias = next_centered ? 1.0f : 0.0f;

    for (int i = threadIdx.x; i < n_u4; i += blockDim.x) {
        const uint4 rv = ru4[i], wv = nwu4[i];
        const float2 x0 = mg_bf16x2_u32_to_f32x2(rv.x), w0 = mg_bf16x2_u32_to_f32x2(wv.x);
        const float2 x1 = mg_bf16x2_u32_to_f32x2(rv.y), w1 = mg_bf16x2_u32_to_f32x2(wv.y);
        const float2 x2 = mg_bf16x2_u32_to_f32x2(rv.z), w2 = mg_bf16x2_u32_to_f32x2(wv.z);
        const float2 x3 = mg_bf16x2_u32_to_f32x2(rv.w), w3 = mg_bf16x2_u32_to_f32x2(wv.w);
        uint4 ov;
        ov.x = mg_pack_bf16x2(x0.x * inv_rms2 * (bias + w0.x), x0.y * inv_rms2 * (bias + w0.y));
        ov.y = mg_pack_bf16x2(x1.x * inv_rms2 * (bias + w1.x), x1.y * inv_rms2 * (bias + w1.y));
        ov.z = mg_pack_bf16x2(x2.x * inv_rms2 * (bias + w2.x), x2.y * inv_rms2 * (bias + w2.y));
        ov.w = mg_pack_bf16x2(x3.x * inv_rms2 * (bias + w3.x), x3.y * inv_rms2 * (bias + w3.y));
        nu4[i] = ov;
    }
}

__global__ void mg_nvfp4_gemv_t1_smem_nr4_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_fp4,
    const uint8_t* __restrict__ w_sc,
    float global_scale,
    __nv_bfloat16* __restrict__ y,
    int N,
    int K) {
    extern __shared__ __half2 sh_x[];
    constexpr float kXScale = 0.0625f;
    constexpr float kInvXScale = 16.0f;
    const int n_u4 = K >> 3;
    const uint4* xu4 = reinterpret_cast<const uint4*>(x);
    for (int i = threadIdx.x; i < n_u4; i += blockDim.x) {
        const uint4 xv = __ldg(xu4 + i);
        sh_x[i * 4 + 0] = mg_bf16x2_u32_to_h2(xv.x, kXScale);
        sh_x[i * 4 + 1] = mg_bf16x2_u32_to_h2(xv.y, kXScale);
        sh_x[i * 4 + 2] = mg_bf16x2_u32_to_h2(xv.z, kXScale);
        sh_x[i * 4 + 3] = mg_bf16x2_u32_to_h2(xv.w, kXScale);
    }
    __syncthreads();

    const int warps_per_block = blockDim.x >> 5;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * warps_per_block + wid) * 4;
    if (row0 >= N) return;

    const int n_blks = K >> 4;
    const int n_pairs = K >> 5;
    const size_t fp4_stride = (size_t)(K >> 1);
    const uint8_t* wr[4];
    const uint8_t* sr[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int rr = (row0 + r < N) ? (row0 + r) : (N - 1);
        wr[r] = w_fp4 + (size_t)rr * fp4_stride;
        sr[r] = w_sc + (size_t)rr * (size_t)n_blks;
    }

    float sums[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int p = lane; p < n_pairs; p += 32) {
        const __half2* hx0 = sh_x + (size_t)p * 16u;
        const __half2* hx1 = hx0 + 8;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const uint4 wv = mg_nt_load_u4(wr[r] + (size_t)p * 16u);
            const float2 sc2 = mg_e4m3x2_to_f32x2(mg_nt_load_u16(sr[r] + (size_t)p * 2u));
            sums[r] += mg_dot16_nvfp4_h2(wv.x, wv.y, sc2.x, hx0);
            sums[r] += mg_dot16_nvfp4_h2(wv.z, wv.w, sc2.y, hx1);
        }
    }

    const float out_scale = global_scale * kInvXScale;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const float s = mg_warp_sum(sums[r]);
        if (lane == 0 && row0 + r < N) {
            y[row0 + r] = mg_f2bf(s * out_scale);
        }
    }
}

__global__ void mg_nvfp4_gemv_t1_nr2_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_fp4,
    const uint8_t* __restrict__ w_sc,
    float global_scale,
    __nv_bfloat16* __restrict__ y,
    int N,
    int K) {
    const int warps_per_block = blockDim.x >> 5;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * warps_per_block + wid) * 2;
    const int row1 = row0 + 1;
    if (row0 >= N) return;
    const bool has1 = (row1 < N);

    const int n_blks = K >> 4;
    const int n_pairs = K >> 5;
    const uint8_t* wr0 = w_fp4 + (size_t)row0 * (size_t)(K >> 1);
    const uint8_t* sr0 = w_sc + (size_t)row0 * (size_t)n_blks;
    const uint8_t* wr1 = has1 ? (w_fp4 + (size_t)row1 * (size_t)(K >> 1)) : nullptr;
    const uint8_t* sr1 = has1 ? (w_sc + (size_t)row1 * (size_t)n_blks) : nullptr;
    const uint4* xu4 = reinterpret_cast<const uint4*>(x);

    constexpr float kXScale = 0.0625f;
    constexpr float kInvXScale = 16.0f;
    float sum0 = 0.0f;
    float sum1 = 0.0f;
    for (int p = lane; p < n_pairs; p += 32) {
        const uint4 xv0 = __ldg(xu4 + p * 4);
        const uint4 xv1 = __ldg(xu4 + p * 4 + 1);
        const uint4 xv2 = __ldg(xu4 + p * 4 + 2);
        const uint4 xv3 = __ldg(xu4 + p * 4 + 3);
        __half2 hx[16];
        hx[0] = mg_bf16x2_u32_to_h2(xv0.x, kXScale); hx[1] = mg_bf16x2_u32_to_h2(xv0.y, kXScale);
        hx[2] = mg_bf16x2_u32_to_h2(xv0.z, kXScale); hx[3] = mg_bf16x2_u32_to_h2(xv0.w, kXScale);
        hx[4] = mg_bf16x2_u32_to_h2(xv1.x, kXScale); hx[5] = mg_bf16x2_u32_to_h2(xv1.y, kXScale);
        hx[6] = mg_bf16x2_u32_to_h2(xv1.z, kXScale); hx[7] = mg_bf16x2_u32_to_h2(xv1.w, kXScale);
        hx[8] = mg_bf16x2_u32_to_h2(xv2.x, kXScale); hx[9] = mg_bf16x2_u32_to_h2(xv2.y, kXScale);
        hx[10] = mg_bf16x2_u32_to_h2(xv2.z, kXScale); hx[11] = mg_bf16x2_u32_to_h2(xv2.w, kXScale);
        hx[12] = mg_bf16x2_u32_to_h2(xv3.x, kXScale); hx[13] = mg_bf16x2_u32_to_h2(xv3.y, kXScale);
        hx[14] = mg_bf16x2_u32_to_h2(xv3.z, kXScale); hx[15] = mg_bf16x2_u32_to_h2(xv3.w, kXScale);
        const uint4 w0 = mg_nt_load_u4(wr0 + (size_t)p * 16u);
        const float2 sc0 = mg_e4m3x2_to_f32x2(mg_nt_load_u16(sr0 + (size_t)p * 2u));
        sum0 += mg_dot16_nvfp4_h2(w0.x, w0.y, sc0.x, hx);
        sum0 += mg_dot16_nvfp4_h2(w0.z, w0.w, sc0.y, hx + 8);
        if (has1) {
            const uint4 w1 = mg_nt_load_u4(wr1 + (size_t)p * 16u);
            const float2 sc1 = mg_e4m3x2_to_f32x2(mg_nt_load_u16(sr1 + (size_t)p * 2u));
            sum1 += mg_dot16_nvfp4_h2(w1.x, w1.y, sc1.x, hx);
            sum1 += mg_dot16_nvfp4_h2(w1.z, w1.w, sc1.y, hx + 8);
        }
    }
    if ((n_blks & 1) && lane == 0) {
        const int b = n_blks - 1;
        const uint4 xv0 = __ldg(xu4 + b * 2);
        const uint4 xv1 = __ldg(xu4 + b * 2 + 1);
        __half2 hx[8];
        hx[0] = mg_bf16x2_u32_to_h2(xv0.x, kXScale); hx[1] = mg_bf16x2_u32_to_h2(xv0.y, kXScale);
        hx[2] = mg_bf16x2_u32_to_h2(xv0.z, kXScale); hx[3] = mg_bf16x2_u32_to_h2(xv0.w, kXScale);
        hx[4] = mg_bf16x2_u32_to_h2(xv1.x, kXScale); hx[5] = mg_bf16x2_u32_to_h2(xv1.y, kXScale);
        hx[6] = mg_bf16x2_u32_to_h2(xv1.z, kXScale); hx[7] = mg_bf16x2_u32_to_h2(xv1.w, kXScale);
        const uint2 w0 = mg_nt_load_u2(wr0 + (size_t)b * 8u);
        sum0 += mg_dot16_nvfp4_h2(w0.x, w0.y, mg_e4m3(mg_nt_load_u8(sr0 + b)), hx);
        if (has1) {
            const uint2 w1 = mg_nt_load_u2(wr1 + (size_t)b * 8u);
            sum1 += mg_dot16_nvfp4_h2(w1.x, w1.y, mg_e4m3(mg_nt_load_u8(sr1 + b)), hx);
        }
    }

    const float out_scale = global_scale * kInvXScale;
    sum0 = mg_warp_sum(sum0);
    if (lane == 0) y[row0] = mg_f2bf(sum0 * out_scale);
    if (has1) {
        sum1 = mg_warp_sum(sum1);
        if (lane == 0) y[row1] = mg_f2bf(sum1 * out_scale);
    }
}

template <int BM>
__global__ void mg_nvfp4_gemv_multi_m_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_fp4,
    const uint8_t* __restrict__ w_sc,
    float global_scale,
    __nv_bfloat16* __restrict__ y,
    int M_actual,
    int N,
    int K) {
    const int warps_per_block = blockDim.x >> 5;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * warps_per_block + wid;
    if (row >= N) return;

    const int n_blks = K >> 4;
    const uint8_t* wr = w_fp4 + (size_t)row * (size_t)(K >> 1);
    const uint8_t* sr = w_sc + (size_t)row * (size_t)n_blks;

    float sums[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) sums[m] = 0.0f;

    const int n_pairs = K >> 5;
    for (int p = lane; p < n_pairs; p += 32) {
        const uint4 w16 = mg_nt_load_u4(wr + (size_t)p * 16u);
        const uint16_t sp = mg_nt_load_u16(sr + (size_t)p * 2u);
        const float sc0 = mg_e4m3((uint8_t)(sp & 0xFFu));
        const float sc1 = mg_e4m3((uint8_t)(sp >> 8));
        __nv_bfloat162 wb[8];
        mg_unpack16_e2m1_bf16x2(w16.x, w16.y, wb);
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < M_actual) {
                const __nv_bfloat16* xm = x + (size_t)m * (size_t)K + (size_t)p * 32u;
                sums[m] += mg_dot16_bf16x2(__ldg(reinterpret_cast<const uint4*>(xm)),
                                           __ldg(reinterpret_cast<const uint4*>(xm + 8)), wb, sc0);
            }
        }
        mg_unpack16_e2m1_bf16x2(w16.z, w16.w, wb);
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < M_actual) {
                const __nv_bfloat16* xm = x + (size_t)m * (size_t)K + (size_t)p * 32u + 16u;
                sums[m] += mg_dot16_bf16x2(__ldg(reinterpret_cast<const uint4*>(xm)),
                                           __ldg(reinterpret_cast<const uint4*>(xm + 8)), wb, sc1);
            }
        }
    }
    if ((n_blks & 1) && lane == 0) {
        const int b = n_blks - 1;
        const uint2 w8 = mg_nt_load_u2(wr + (size_t)b * 8u);
        const float sc = mg_e4m3(mg_nt_load_u8(sr + b));
        __nv_bfloat162 wb[8];
        mg_unpack16_e2m1_bf16x2(w8.x, w8.y, wb);
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < M_actual) {
                const __nv_bfloat16* xm = x + (size_t)m * (size_t)K + (size_t)b * 16u;
                sums[m] += mg_dot16_bf16x2(__ldg(reinterpret_cast<const uint4*>(xm)),
                                           __ldg(reinterpret_cast<const uint4*>(xm + 8)), wb, sc);
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        if (m < M_actual) {
            const float s = mg_warp_sum(sums[m]);
            if (lane == 0) {
                y[(size_t)m * (size_t)N + (size_t)row] = mg_f2bf(s * global_scale);
            }
        }
    }
}

__global__ void mg_nvfp4_gemv_qkvg_t1_nr2_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ wq_fp4, const uint8_t* __restrict__ wq_sc, float gsq, int Nq, __nv_bfloat16* __restrict__ yq,
    const uint8_t* __restrict__ wk_fp4, const uint8_t* __restrict__ wk_sc, float gsk, int Nk, __nv_bfloat16* __restrict__ yk,
    const uint8_t* __restrict__ wv_fp4, const uint8_t* __restrict__ wv_sc, float gsv, int Nv, __nv_bfloat16* __restrict__ yv,
    const uint8_t* __restrict__ wg_fp4, const uint8_t* __restrict__ wg_sc, float gsg, int Ng, __nv_bfloat16* __restrict__ yg,
    int K) {
    extern __shared__ __half2 sh_x[];
    constexpr float kXScale = 0.0625f;
    constexpr float kInvXScale = 16.0f;
    const int n_u4 = K >> 3;
    const uint4* xu4 = reinterpret_cast<const uint4*>(x);
    for (int i = threadIdx.x; i < n_u4; i += blockDim.x) {
        const uint4 xv = __ldg(xu4 + i);
        sh_x[i * 4 + 0] = mg_bf16x2_u32_to_h2(xv.x, kXScale);
        sh_x[i * 4 + 1] = mg_bf16x2_u32_to_h2(xv.y, kXScale);
        sh_x[i * 4 + 2] = mg_bf16x2_u32_to_h2(xv.z, kXScale);
        sh_x[i * 4 + 3] = mg_bf16x2_u32_to_h2(xv.w, kXScale);
    }
    __syncthreads();

    const int warps_per_block = blockDim.x >> 5;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int total_N = Nq + Nk + Nv + Ng;
    const int g0 = (blockIdx.x * warps_per_block + wid) * 4;
    if (g0 >= total_N) return;

    const int n_blks = K >> 4;
    const int n_pairs = K >> 5;
    auto resolve = [&](int g_row, const uint8_t*& wr, const uint8_t*& sr, float& gs, __nv_bfloat16*& y_out) {
        if (g_row >= total_N) g_row = total_N - 1;
        int l_row;
        const uint8_t* wf;
        const uint8_t* ws;
        if (g_row < Nq) {
            wf = wq_fp4; ws = wq_sc; gs = gsq; y_out = yq + g_row; l_row = g_row;
        } else if (g_row < Nq + Nk) {
            l_row = g_row - Nq;
            wf = wk_fp4; ws = wk_sc; gs = gsk; y_out = yk + l_row;
        } else if (g_row < Nq + Nk + Nv) {
            l_row = g_row - Nq - Nk;
            wf = wv_fp4; ws = wv_sc; gs = gsv; y_out = yv + l_row;
        } else {
            l_row = g_row - Nq - Nk - Nv;
            wf = wg_fp4; ws = wg_sc; gs = gsg; y_out = yg + l_row;
        }
        wr = wf + (size_t)l_row * (size_t)(K >> 1);
        sr = ws + (size_t)l_row * (size_t)n_blks;
    };

    const uint8_t* wr[4];
    const uint8_t* sr[4];
    float gs[4];
    __nv_bfloat16* y_out[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        resolve(g0 + r, wr[r], sr[r], gs[r], y_out[r]);
    }

    float sums[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int p = lane; p < n_pairs; p += 32) {
        const __half2* hx0 = sh_x + (size_t)p * 16u;
        const __half2* hx1 = hx0 + 8;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const uint4 wv = mg_nt_load_u4(wr[r] + (size_t)p * 16u);
            const float2 sc2 = mg_e4m3x2_to_f32x2(mg_nt_load_u16(sr[r] + (size_t)p * 2u));
            sums[r] += mg_dot16_nvfp4_h2(wv.x, wv.y, sc2.x, hx0);
            sums[r] += mg_dot16_nvfp4_h2(wv.z, wv.w, sc2.y, hx1);
        }
    }

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const float s = mg_warp_sum(sums[r]);
        if (lane == 0 && g0 + r < total_N) {
            *y_out[r] = mg_f2bf(s * gs[r] * kInvXScale);
        }
    }
}

template <int BM>
__global__ void mg_nvfp4_gemv_qkvg_multi_m_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ wq_fp4, const uint8_t* __restrict__ wq_sc, float gsq, int Nq, __nv_bfloat16* __restrict__ yq,
    const uint8_t* __restrict__ wk_fp4, const uint8_t* __restrict__ wk_sc, float gsk, int Nk, __nv_bfloat16* __restrict__ yk,
    const uint8_t* __restrict__ wv_fp4, const uint8_t* __restrict__ wv_sc, float gsv, int Nv, __nv_bfloat16* __restrict__ yv,
    const uint8_t* __restrict__ wg_fp4, const uint8_t* __restrict__ wg_sc, float gsg, int Ng, __nv_bfloat16* __restrict__ yg,
    int M_actual,
    int K) {
    const int warps_per_block = blockDim.x >> 5;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g_row = blockIdx.x * warps_per_block + wid;
    const int total_N = Nq + Nk + Nv + Ng;
    if (g_row >= total_N) return;

    const uint8_t* w_fp4;
    const uint8_t* w_sc;
    float gs;
    __nv_bfloat16* y_dst;
    int l_row;
    int l_N;
    if (g_row < Nq) {
        w_fp4 = wq_fp4; w_sc = wq_sc; gs = gsq; y_dst = yq; l_row = g_row; l_N = Nq;
    } else if (g_row < Nq + Nk) {
        w_fp4 = wk_fp4; w_sc = wk_sc; gs = gsk; y_dst = yk; l_row = g_row - Nq; l_N = Nk;
    } else if (g_row < Nq + Nk + Nv) {
        w_fp4 = wv_fp4; w_sc = wv_sc; gs = gsv; y_dst = yv; l_row = g_row - Nq - Nk; l_N = Nv;
    } else {
        w_fp4 = wg_fp4; w_sc = wg_sc; gs = gsg; y_dst = yg; l_row = g_row - Nq - Nk - Nv; l_N = Ng;
    }

    const int n_blks = K >> 4;
    const uint8_t* wr = w_fp4 + (size_t)l_row * (size_t)(K >> 1);
    const uint8_t* sr = w_sc + (size_t)l_row * (size_t)n_blks;

    float sums[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) sums[m] = 0.0f;

    const int n_pairs = K >> 5;
    for (int p = lane; p < n_pairs; p += 32) {
        const uint4 w16 = mg_nt_load_u4(wr + (size_t)p * 16u);
        const uint16_t sp = mg_nt_load_u16(sr + (size_t)p * 2u);
        const float sc0 = mg_e4m3((uint8_t)(sp & 0xFFu));
        const float sc1 = mg_e4m3((uint8_t)(sp >> 8));
        __nv_bfloat162 wb[8];
        mg_unpack16_e2m1_bf16x2(w16.x, w16.y, wb);
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < M_actual) {
                const __nv_bfloat16* xm = x + (size_t)m * (size_t)K + (size_t)p * 32u;
                sums[m] += mg_dot16_bf16x2(__ldg(reinterpret_cast<const uint4*>(xm)),
                                           __ldg(reinterpret_cast<const uint4*>(xm + 8)), wb, sc0);
            }
        }
        mg_unpack16_e2m1_bf16x2(w16.z, w16.w, wb);
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < M_actual) {
                const __nv_bfloat16* xm = x + (size_t)m * (size_t)K + (size_t)p * 32u + 16u;
                sums[m] += mg_dot16_bf16x2(__ldg(reinterpret_cast<const uint4*>(xm)),
                                           __ldg(reinterpret_cast<const uint4*>(xm + 8)), wb, sc1);
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        if (m < M_actual) {
            const float s = mg_warp_sum(sums[m]);
            if (lane == 0) {
                y_dst[(size_t)m * (size_t)l_N + (size_t)l_row] = mg_f2bf(s * gs);
            }
        }
    }
}

__global__ void mg_nvfp4_gate_up_swiglu_t1_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ wg_fp4, const uint8_t* __restrict__ wg_sc, float gsg,
    const uint8_t* __restrict__ wu_fp4, const uint8_t* __restrict__ wu_sc, float gsu,
    __nv_bfloat16* __restrict__ out,
    int inter,
    int K) {
    extern __shared__ __half2 sh_x[];
    constexpr float kXScale = 0.0625f;
    constexpr float kInvXScale = 16.0f;
    const int n_u4 = K >> 3;
    const uint4* xu4 = reinterpret_cast<const uint4*>(x);
    for (int i = threadIdx.x; i < n_u4; i += blockDim.x) {
        const uint4 xv = __ldg(xu4 + i);
        sh_x[i * 4 + 0] = mg_bf16x2_u32_to_h2(xv.x, kXScale);
        sh_x[i * 4 + 1] = mg_bf16x2_u32_to_h2(xv.y, kXScale);
        sh_x[i * 4 + 2] = mg_bf16x2_u32_to_h2(xv.z, kXScale);
        sh_x[i * 4 + 3] = mg_bf16x2_u32_to_h2(xv.w, kXScale);
    }
    __syncthreads();

    const int warps_per_block = blockDim.x >> 5;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * warps_per_block + wid) * 2;
    if (row0 >= inter) return;
    const int row1 = (row0 + 1 < inter) ? (row0 + 1) : (inter - 1);

    const int n_blks = K >> 4;
    const int n_pairs = K >> 5;
    const size_t fp4_stride = (size_t)(K >> 1);
    const uint8_t* wgr0 = wg_fp4 + (size_t)row0 * fp4_stride;
    const uint8_t* sgr0 = wg_sc + (size_t)row0 * (size_t)n_blks;
    const uint8_t* wur0 = wu_fp4 + (size_t)row0 * fp4_stride;
    const uint8_t* sur0 = wu_sc + (size_t)row0 * (size_t)n_blks;
    const uint8_t* wgr1 = wg_fp4 + (size_t)row1 * fp4_stride;
    const uint8_t* sgr1 = wg_sc + (size_t)row1 * (size_t)n_blks;
    const uint8_t* wur1 = wu_fp4 + (size_t)row1 * fp4_stride;
    const uint8_t* sur1 = wu_sc + (size_t)row1 * (size_t)n_blks;

    float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
    for (int p = lane; p < n_pairs; p += 32) {
        const __half2* hx0 = sh_x + (size_t)p * 16u;
        const __half2* hx1 = hx0 + 8;

        const uint4 wg0 = mg_nt_load_u4(wgr0 + (size_t)p * 16u);
        const float2 sg0 = mg_e4m3x2_to_f32x2(mg_nt_load_u16(sgr0 + (size_t)p * 2u));
        g0 += mg_dot16_nvfp4_h2(wg0.x, wg0.y, sg0.x, hx0);
        g0 += mg_dot16_nvfp4_h2(wg0.z, wg0.w, sg0.y, hx1);

        const uint4 wu0 = mg_nt_load_u4(wur0 + (size_t)p * 16u);
        const float2 su0 = mg_e4m3x2_to_f32x2(mg_nt_load_u16(sur0 + (size_t)p * 2u));
        u0 += mg_dot16_nvfp4_h2(wu0.x, wu0.y, su0.x, hx0);
        u0 += mg_dot16_nvfp4_h2(wu0.z, wu0.w, su0.y, hx1);

        const uint4 wg1 = mg_nt_load_u4(wgr1 + (size_t)p * 16u);
        const float2 sg1 = mg_e4m3x2_to_f32x2(mg_nt_load_u16(sgr1 + (size_t)p * 2u));
        g1 += mg_dot16_nvfp4_h2(wg1.x, wg1.y, sg1.x, hx0);
        g1 += mg_dot16_nvfp4_h2(wg1.z, wg1.w, sg1.y, hx1);

        const uint4 wu1 = mg_nt_load_u4(wur1 + (size_t)p * 16u);
        const float2 su1 = mg_e4m3x2_to_f32x2(mg_nt_load_u16(sur1 + (size_t)p * 2u));
        u1 += mg_dot16_nvfp4_h2(wu1.x, wu1.y, su1.x, hx0);
        u1 += mg_dot16_nvfp4_h2(wu1.z, wu1.w, su1.y, hx1);
    }

    const float gsg_s = gsg * kInvXScale;
    const float gsu_s = gsu * kInvXScale;
    g0 = mg_warp_sum(g0) * gsg_s;
    u0 = mg_warp_sum(u0) * gsu_s;
    if (lane == 0) {
        out[row0] = mg_f2bf((g0 / (1.0f + expf(-g0))) * u0);
    }
    g1 = mg_warp_sum(g1) * gsg_s;
    u1 = mg_warp_sum(u1) * gsu_s;
    if (lane == 0 && row0 + 1 < inter) {
        out[row0 + 1] = mg_f2bf((g1 / (1.0f + expf(-g1))) * u1);
    }
}

template <int BM>
__global__ void mg_nvfp4_gate_up_swiglu_multi_m_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ wg_fp4, const uint8_t* __restrict__ wg_sc, float gsg,
    const uint8_t* __restrict__ wu_fp4, const uint8_t* __restrict__ wu_sc, float gsu,
    __nv_bfloat16* __restrict__ out,
    int M_actual,
    int inter,
    int K) {
    const int warps_per_block = blockDim.x >> 5;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * warps_per_block + wid;
    if (row >= inter) return;

    const int n_blks = K >> 4;
    const uint8_t* wgr = wg_fp4 + (size_t)row * (size_t)(K >> 1);
    const uint8_t* sgr = wg_sc + (size_t)row * (size_t)n_blks;
    const uint8_t* wur = wu_fp4 + (size_t)row * (size_t)(K >> 1);
    const uint8_t* sur = wu_sc + (size_t)row * (size_t)n_blks;

    float g_sums[BM];
    float u_sums[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        g_sums[m] = 0.0f;
        u_sums[m] = 0.0f;
    }

    const int n_pairs = K >> 5;
    for (int p = lane; p < n_pairs; p += 32) {
        const uint4 wg16 = mg_nt_load_u4(wgr + (size_t)p * 16u);
        const uint16_t sgp = mg_nt_load_u16(sgr + (size_t)p * 2u);
        const uint4 wu16 = mg_nt_load_u4(wur + (size_t)p * 16u);
        const uint16_t sup = mg_nt_load_u16(sur + (size_t)p * 2u);
        __nv_bfloat162 wb[8];
        const float sg0 = mg_e4m3((uint8_t)(sgp & 0xFFu));
        mg_unpack16_e2m1_bf16x2(wg16.x, wg16.y, wb);
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < M_actual) {
                const __nv_bfloat16* xm = x + (size_t)m * (size_t)K + (size_t)p * 32u;
                g_sums[m] += mg_dot16_bf16x2(__ldg(reinterpret_cast<const uint4*>(xm)),
                                             __ldg(reinterpret_cast<const uint4*>(xm + 8)), wb, sg0);
            }
        }
        const float sg1 = mg_e4m3((uint8_t)(sgp >> 8));
        mg_unpack16_e2m1_bf16x2(wg16.z, wg16.w, wb);
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < M_actual) {
                const __nv_bfloat16* xm = x + (size_t)m * (size_t)K + (size_t)p * 32u + 16u;
                g_sums[m] += mg_dot16_bf16x2(__ldg(reinterpret_cast<const uint4*>(xm)),
                                             __ldg(reinterpret_cast<const uint4*>(xm + 8)), wb, sg1);
            }
        }
        const float su0 = mg_e4m3((uint8_t)(sup & 0xFFu));
        mg_unpack16_e2m1_bf16x2(wu16.x, wu16.y, wb);
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < M_actual) {
                const __nv_bfloat16* xm = x + (size_t)m * (size_t)K + (size_t)p * 32u;
                u_sums[m] += mg_dot16_bf16x2(__ldg(reinterpret_cast<const uint4*>(xm)),
                                             __ldg(reinterpret_cast<const uint4*>(xm + 8)), wb, su0);
            }
        }
        const float su1 = mg_e4m3((uint8_t)(sup >> 8));
        mg_unpack16_e2m1_bf16x2(wu16.z, wu16.w, wb);
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < M_actual) {
                const __nv_bfloat16* xm = x + (size_t)m * (size_t)K + (size_t)p * 32u + 16u;
                u_sums[m] += mg_dot16_bf16x2(__ldg(reinterpret_cast<const uint4*>(xm)),
                                             __ldg(reinterpret_cast<const uint4*>(xm + 8)), wb, su1);
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        if (m < M_actual) {
            const float g = mg_warp_sum(g_sums[m]) * gsg;
            const float u = mg_warp_sum(u_sums[m]) * gsu;
            if (lane == 0) {
                out[(size_t)m * (size_t)inter + (size_t)row] = mg_f2bf((g / (1.0f + expf(-g))) * u);
            }
        }
    }
}

__global__ void mg_swiglu_kernel(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    __nv_bfloat16* __restrict__ out,
    int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g = mg_bf2f(gate[i]);
    const float u = mg_bf2f(up[i]);
    out[i] = mg_f2bf((g / (1.0f + expf(-g))) * u);
}

__device__ __forceinline__ void mg_head_qk_norm_rope(
    float* vals,
    int HD,
    int pos,
    float rope_theta,
    float eps,
    float scale_factor,
    int tid,
    int bdim) {
    float ss = 0.0f;
    for (int d = tid; d < HD; d += bdim) {
        ss += vals[d] * vals[d];
    }
    __shared__ float smem[32];
    const float total_ss = mg_block_sum(ss, smem);
    const float inv_rms = rsqrtf(total_ss / (float)HD + eps) * scale_factor;
    for (int d = tid; d < HD; d += bdim) {
        vals[d] *= inv_rms;
    }
    __syncthreads();

    if (rope_theta > 0.0f) {
        const int half = HD >> 1;
        for (int d = tid; d < half; d += bdim) {
            const float freq = (float)pos / powf(rope_theta, (float)(2 * d) / (float)HD);
            float s, c;
            sincosf(freq, &s, &c);
            const float v0 = vals[d];
            const float v1 = vals[d + half];
            vals[d] = v0 * c - v1 * s;
            vals[d + half] = v1 * c + v0 * s;
        }
        __syncthreads();
    }
}

__global__ void mg_qk_norm_rope_kv_write_kernel(
    __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ d_start_pos,
    int start_pos_fallback,
    int T,
    int Hq,
    int Hkv,
    int HD,
    int kv_cap,
    float rope_theta,
    float eps,
    float qk_scale_factor) {
    const int t = blockIdx.y;
    const int h = blockIdx.x;
    if (t >= T) return;
    const int start_pos = d_start_pos ? *d_start_pos : start_pos_fallback;
    const int pos = start_pos + t;

    extern __shared__ float sh_vals[];
    if (h < Hq) {
        __nv_bfloat16* qr = q + ((size_t)t * (size_t)Hq + (size_t)h) * (size_t)HD;
        for (int d = threadIdx.x; d < HD; d += blockDim.x) sh_vals[d] = mg_bf2f(qr[d]);
        __syncthreads();
        mg_head_qk_norm_rope(sh_vals, HD, pos, rope_theta, eps, qk_scale_factor, threadIdx.x, blockDim.x);
        for (int d = threadIdx.x; d < HD; d += blockDim.x) qr[d] = mg_f2bf(sh_vals[d]);
    } else if (h < Hq + Hkv) {
        const int kh = h - Hq;
        const int slot_pos = pos % kv_cap;
        const __nv_bfloat16* kr = k_in + ((size_t)t * (size_t)Hkv + (size_t)kh) * (size_t)HD;
        const __nv_bfloat16* vr = v_in + ((size_t)t * (size_t)Hkv + (size_t)kh) * (size_t)HD;
        __nv_bfloat16* kc = k_cache + ((size_t)slot_pos * (size_t)Hkv + (size_t)kh) * (size_t)HD;
        __nv_bfloat16* vc = v_cache + ((size_t)slot_pos * (size_t)Hkv + (size_t)kh) * (size_t)HD;
        for (int d = threadIdx.x; d < HD; d += blockDim.x) {
            sh_vals[d] = mg_bf2f(kr[d]);
            vc[d] = vr[d];
        }
        __syncthreads();
        mg_head_qk_norm_rope(sh_vals, HD, pos, rope_theta, eps, 1.0f, threadIdx.x, blockDim.x);
        for (int d = threadIdx.x; d < HD; d += blockDim.x) kc[d] = mg_f2bf(sh_vals[d]);
    }
}

__global__ void mg_qk_norm_rope_kv_write_batch_kernel(
    __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    __nv_bfloat16* const* __restrict__ d_k_caches,
    __nv_bfloat16* const* __restrict__ d_v_caches,
    const int32_t* __restrict__ d_positions,
    int B,
    int Hq,
    int Hkv,
    int HD,
    int kv_cap,
    float rope_theta,
    float eps,
    float qk_scale_factor) {
    const int b = blockIdx.y;
    const int h = blockIdx.x;
    if (b >= B) return;
    const int pos = d_positions[b];

    extern __shared__ float sh_vals[];
    if (h < Hq) {
        __nv_bfloat16* qr = q + ((size_t)b * (size_t)Hq + (size_t)h) * (size_t)HD;
        for (int d = threadIdx.x; d < HD; d += blockDim.x) sh_vals[d] = mg_bf2f(qr[d]);
        __syncthreads();
        mg_head_qk_norm_rope(sh_vals, HD, pos, rope_theta, eps, qk_scale_factor, threadIdx.x, blockDim.x);
        for (int d = threadIdx.x; d < HD; d += blockDim.x) qr[d] = mg_f2bf(sh_vals[d]);
    } else if (h < Hq + Hkv) {
        const int kh = h - Hq;
        const int slot_pos = pos % kv_cap;
        const __nv_bfloat16* kr = k_in + ((size_t)b * (size_t)Hkv + (size_t)kh) * (size_t)HD;
        const __nv_bfloat16* vr = v_in + ((size_t)b * (size_t)Hkv + (size_t)kh) * (size_t)HD;
        __nv_bfloat16* kc = d_k_caches[b] + ((size_t)slot_pos * (size_t)Hkv + (size_t)kh) * (size_t)HD;
        __nv_bfloat16* vc = d_v_caches[b] + ((size_t)slot_pos * (size_t)Hkv + (size_t)kh) * (size_t)HD;
        for (int d = threadIdx.x; d < HD; d += blockDim.x) {
            sh_vals[d] = mg_bf2f(kr[d]);
            vc[d] = vr[d];
        }
        __syncthreads();
        mg_head_qk_norm_rope(sh_vals, HD, pos, rope_theta, eps, 1.0f, threadIdx.x, blockDim.x);
        for (int d = threadIdx.x; d < HD; d += blockDim.x) kc[d] = mg_f2bf(sh_vals[d]);
    }
}

__device__ __forceinline__ void mg_attn_head_impl(
    const __nv_bfloat16* q_head,
    const __nv_bfloat16* gate_head,
    const __nv_bfloat16* k_cache,
    const __nv_bfloat16* v_cache,
    __nv_bfloat16* out_head,
    int pos,
    int kv_head,
    int Hkv,
    int HD,
    int kv_cap,
    int sliding_window) {
    const int k_start = (sliding_window > 0 && pos >= sliding_window) ? (pos - sliding_window + 1) : 0;
    const int k_end = pos + 1;
    const float scale = rsqrtf((float)HD);

    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int nwarps = blockDim.x >> 5;

    extern __shared__ float smem[];
    float* sh_q = smem;
    float* sh_m = sh_q + HD;
    float* sh_l = sh_m + nwarps;
    float* sh_o = sh_l + nwarps;

    if (HD == 128) {
        const uint2 qv = reinterpret_cast<const uint2*>(q_head)[lane];
        const float2 qf0 = mg_bf16x2_u32_to_f32x2(qv.x);
        const float2 qf1 = mg_bf16x2_u32_to_f32x2(qv.y);
        float m_w = -FLT_MAX;
        float l_w = 0.0f;
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        for (int k = k_start + wid; k < k_end; k += nwarps) {
            const int slot_k = k % kv_cap;
            const size_t base = ((size_t)slot_k * (size_t)Hkv + (size_t)kv_head) * 128u;
            const uint2 kv = reinterpret_cast<const uint2*>(k_cache + base)[lane];
            const float2 kf0 = mg_bf16x2_u32_to_f32x2(kv.x);
            const float2 kf1 = mg_bf16x2_u32_to_f32x2(kv.y);
            float dot = fmaf(qf0.x, kf0.x, fmaf(qf0.y, kf0.y, fmaf(qf1.x, kf1.x, qf1.y * kf1.y)));
            dot = mg_warp_sum(dot) * scale;
            const float m_new = fmaxf(m_w, dot);
            const float alpha = expf(m_w - m_new);
            const float p = expf(dot - m_new);
            l_w = l_w * alpha + p;
            const uint2 vv = reinterpret_cast<const uint2*>(v_cache + base)[lane];
            const float2 vf0 = mg_bf16x2_u32_to_f32x2(vv.x);
            const float2 vf1 = mg_bf16x2_u32_to_f32x2(vv.y);
            o0 = fmaf(p, vf0.x, o0 * alpha);
            o1 = fmaf(p, vf0.y, o1 * alpha);
            o2 = fmaf(p, vf1.x, o2 * alpha);
            o3 = fmaf(p, vf1.y, o3 * alpha);
            m_w = m_new;
        }
        if (lane == 0) {
            sh_m[wid] = m_w;
            sh_l[wid] = l_w;
        }
        sh_o[wid * 128 + lane * 4 + 0] = o0;
        sh_o[wid * 128 + lane * 4 + 1] = o1;
        sh_o[wid * 128 + lane * 4 + 2] = o2;
        sh_o[wid * 128 + lane * 4 + 3] = o3;
        __syncthreads();
        for (int d = threadIdx.x; d < 128; d += blockDim.x) {
            float m_all = -FLT_MAX;
            for (int w = 0; w < nwarps; ++w) m_all = fmaxf(m_all, sh_m[w]);
            float l_all = 0.0f;
            float o_all = 0.0f;
            for (int w = 0; w < nwarps; ++w) {
                if (sh_l[w] > 0.0f) {
                    const float fac = expf(sh_m[w] - m_all);
                    l_all += sh_l[w] * fac;
                    o_all += sh_o[w * 128 + d] * fac;
                }
            }
            const float val = (l_all > 0.0f) ? (o_all / l_all) : 0.0f;
            const float g = mg_bf2f(gate_head[d]);
            const float sig = 1.0f / (1.0f + expf(-g));
            out_head[d] = mg_f2bf(val * sig);
        }
        return;
    }

    for (int d = threadIdx.x; d < HD; d += blockDim.x) {
        sh_q[d] = mg_bf2f(q_head[d]);
    }
    __syncthreads();

    float m_w = -FLT_MAX;
    float l_w = 0.0f;
    float o_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int elems_per_lane = (HD + 31) >> 5;

    for (int k = k_start + wid; k < k_end; k += nwarps) {
        const int slot_k = k % kv_cap;
        const __nv_bfloat16* kc = k_cache + ((size_t)slot_k * (size_t)Hkv + (size_t)kv_head) * (size_t)HD;
        const __nv_bfloat16* vc = v_cache + ((size_t)slot_k * (size_t)Hkv + (size_t)kv_head) * (size_t)HD;
        float dot = 0.0f;
        for (int e = 0; e < elems_per_lane; ++e) {
            const int d = lane + e * 32;
            if (d < HD) dot = fmaf(sh_q[d], mg_bf2f(kc[d]), dot);
        }
        dot = mg_warp_sum(dot) * scale;
        const float m_new = fmaxf(m_w, dot);
        const float alpha = expf(m_w - m_new);
        const float p = expf(dot - m_new);
        l_w = l_w * alpha + p;
        for (int e = 0; e < elems_per_lane; ++e) {
            const int d = lane + e * 32;
            if (d < HD) o_reg[e] = fmaf(p, mg_bf2f(vc[d]), o_reg[e] * alpha);
        }
        m_w = m_new;
    }

    if (lane == 0) {
        sh_m[wid] = m_w;
        sh_l[wid] = l_w;
    }
    for (int e = 0; e < elems_per_lane; ++e) {
        const int d = lane + e * 32;
        if (d < HD) sh_o[wid * HD + d] = o_reg[e];
    }
    __syncthreads();

    for (int d = threadIdx.x; d < HD; d += blockDim.x) {
        float m_all = -FLT_MAX;
        for (int w = 0; w < nwarps; ++w) m_all = fmaxf(m_all, sh_m[w]);
        float l_all = 0.0f;
        float o_all = 0.0f;
        for (int w = 0; w < nwarps; ++w) {
            if (sh_l[w] > 0.0f) {
                const float fac = expf(sh_m[w] - m_all);
                l_all += sh_l[w] * fac;
                o_all += sh_o[w * HD + d] * fac;
            }
        }
        const float val = (l_all > 0.0f) ? (o_all / l_all) : 0.0f;
        const float g = mg_bf2f(gate_head[d]);
        const float sig = 1.0f / (1.0f + expf(-g));
        out_head[d] = mg_f2bf(val * sig);
    }
}

__global__ void mg_attn_gated_prefill_tiled_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    __nv_bfloat16* __restrict__ out,
    const int32_t* __restrict__ d_start_pos,
    int start_pos_fallback,
    int T,
    int Hq,
    int Hkv,
    int kv_cap,
    int sliding_window) {
    const int start_pos = d_start_pos ? *d_start_pos : start_pos_fallback;
    constexpr int HD = 128;
    constexpr int BK = 16;
    const int nwarps = blockDim.x >> 5;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int h = blockIdx.x;
    const int q_base = blockIdx.y * nwarps;
    const int t = q_base + wid;
    const int kv_head = h / (Hq / Hkv);
    const float scale = rsqrtf((float)HD);

    __shared__ __nv_bfloat16 sh_k[BK][HD];
    __shared__ __nv_bfloat16 sh_v[BK][HD];

    const int pos = start_pos + t;
    const int max_pos = start_pos + ((q_base + nwarps - 1 < T) ? (q_base + nwarps - 1) : (T - 1));
    const int min_pos = start_pos + q_base;
    const int k_begin = (sliding_window > 0 && min_pos >= sliding_window) ? (min_pos - sliding_window + 1) : 0;
    const int k_limit = max_pos + 1;
    const int my_k_start = (sliding_window > 0 && pos >= sliding_window) ? (pos - sliding_window + 1) : 0;

    float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float o_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int d_base = lane * 4;
    if (t < T) {
        const __nv_bfloat16* qr = q + ((size_t)t * (size_t)Hq + (size_t)h) * (size_t)HD;
        const uint2 qv = *reinterpret_cast<const uint2*>(qr + d_base);
        const float2 qf0 = mg_bf16x2_u32_to_f32x2(qv.x);
        const float2 qf1 = mg_bf16x2_u32_to_f32x2(qv.y);
        q_reg[0] = qf0.x; q_reg[1] = qf0.y;
        q_reg[2] = qf1.x; q_reg[3] = qf1.y;
    }

    float m_w = -FLT_MAX;
    float l_w = 0.0f;

    for (int kb = k_begin; kb < k_limit; kb += BK) {
        const int tile_len = (kb + BK <= k_limit) ? BK : (k_limit - kb);
        for (int idx = threadIdx.x; idx < tile_len * (HD / 8); idx += blockDim.x) {
            const int tk = idx / (HD / 8);
            const int vec = idx % (HD / 8);
            const int slot_k = (kb + tk) % kv_cap;
            const size_t base = ((size_t)slot_k * (size_t)Hkv + (size_t)kv_head) * (size_t)HD + (size_t)vec * 8u;
            *reinterpret_cast<uint4*>(&sh_k[tk][vec * 8]) = *reinterpret_cast<const uint4*>(k_cache + base);
            *reinterpret_cast<uint4*>(&sh_v[tk][vec * 8]) = *reinterpret_cast<const uint4*>(v_cache + base);
        }
        __syncthreads();

        if (t < T && kb <= pos) {
            const int tk_end = (kb + tile_len - 1 <= pos) ? tile_len : (pos - kb + 1);
            const int tk_start = (kb < my_k_start) ? (my_k_start - kb) : 0;
            for (int tk = tk_start; tk < tk_end; ++tk) {
                const uint2 kv = *reinterpret_cast<const uint2*>(&sh_k[tk][d_base]);
                const float2 kf0 = mg_bf16x2_u32_to_f32x2(kv.x);
                const float2 kf1 = mg_bf16x2_u32_to_f32x2(kv.y);
                float dot = fmaf(q_reg[0], kf0.x, fmaf(q_reg[1], kf0.y, fmaf(q_reg[2], kf1.x, q_reg[3] * kf1.y)));
                dot = mg_warp_sum(dot) * scale;
                const float m_new = fmaxf(m_w, dot);
                const float alpha = expf(m_w - m_new);
                const float p = expf(dot - m_new);
                l_w = l_w * alpha + p;
                const uint2 vv = *reinterpret_cast<const uint2*>(&sh_v[tk][d_base]);
                const float2 vf0 = mg_bf16x2_u32_to_f32x2(vv.x);
                const float2 vf1 = mg_bf16x2_u32_to_f32x2(vv.y);
                o_reg[0] = fmaf(p, vf0.x, o_reg[0] * alpha);
                o_reg[1] = fmaf(p, vf0.y, o_reg[1] * alpha);
                o_reg[2] = fmaf(p, vf1.x, o_reg[2] * alpha);
                o_reg[3] = fmaf(p, vf1.y, o_reg[3] * alpha);
                m_w = m_new;
            }
        }
        __syncthreads();
    }

    if (t < T) {
        const size_t q_off = ((size_t)t * (size_t)Hq + (size_t)h) * (size_t)HD;
        const __nv_bfloat16* gr = gate + q_off;
        __nv_bfloat16* orow = out + q_off;
        const float inv_l = (l_w > 0.0f) ? (1.0f / l_w) : 0.0f;
        const uint2 gv = *reinterpret_cast<const uint2*>(gr + d_base);
        const float2 gf0 = mg_bf16x2_u32_to_f32x2(gv.x);
        const float2 gf1 = mg_bf16x2_u32_to_f32x2(gv.y);
        const float s0 = 1.0f / (1.0f + expf(-gf0.x));
        const float s1 = 1.0f / (1.0f + expf(-gf0.y));
        const float s2 = 1.0f / (1.0f + expf(-gf1.x));
        const float s3 = 1.0f / (1.0f + expf(-gf1.y));
        uint2 ov;
        ov.x = mg_pack_bf16x2((o_reg[0] * inv_l) * s0, (o_reg[1] * inv_l) * s1);
        ov.y = mg_pack_bf16x2((o_reg[2] * inv_l) * s2, (o_reg[3] * inv_l) * s3);
        *reinterpret_cast<uint2*>(orow + d_base) = ov;
    }
}

__global__ void mg_attn_gated_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    __nv_bfloat16* __restrict__ out,
    const int32_t* __restrict__ d_start_pos,
    int start_pos_fallback,
    int T,
    int Hq,
    int Hkv,
    int HD,
    int kv_cap,
    int sliding_window) {
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    if (h >= Hq || t >= T) return;
    const int start_pos = d_start_pos ? *d_start_pos : start_pos_fallback;
    const int pos = start_pos + t;
    const int kv_head = h / (Hq / Hkv);
    const size_t q_off = ((size_t)t * (size_t)Hq + (size_t)h) * (size_t)HD;
    mg_attn_head_impl(
        q + q_off, gate + q_off, k_cache, v_cache, out + q_off,
        pos, kv_head, Hkv, HD, kv_cap, sliding_window);
}

__global__ void mg_attn_gated_batch_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16* const* __restrict__ d_k_caches,
    __nv_bfloat16* const* __restrict__ d_v_caches,
    __nv_bfloat16* __restrict__ out,
    const int32_t* __restrict__ d_positions,
    int B,
    int Hq,
    int Hkv,
    int HD,
    int kv_cap,
    int sliding_window) {
    const int h = blockIdx.x;
    const int b = blockIdx.y;
    if (h >= Hq || b >= B) return;
    const int pos = d_positions[b];
    const int kv_head = h / (Hq / Hkv);
    const size_t q_off = ((size_t)b * (size_t)Hq + (size_t)h) * (size_t)HD;
    mg_attn_head_impl(
        q + q_off, gate + q_off, d_k_caches[b], d_v_caches[b], out + q_off,
        pos, kv_head, Hkv, HD, kv_cap, sliding_window);
}

template <int HPW, bool IS_BATCH>
__global__ void mg_attn_gated_gqa_splitk_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    __nv_bfloat16* const* __restrict__ d_k_caches,
    __nv_bfloat16* const* __restrict__ d_v_caches,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    float* __restrict__ partial_o,
    const int32_t* __restrict__ d_positions,
    int start_pos_fallback,
    int rows,
    int Hq,
    int Hkv,
    int kv_cap,
    int sliding_window,
    int num_splits) {
    constexpr int HD = 128;
    constexpr int BK = 16;
    constexpr int NWARPS = 4;
    const int kv_head = blockIdx.x;
    const int split_id = blockIdx.y;
    const int b = blockIdx.z;
    if (kv_head >= Hkv || split_id >= num_splits || b >= rows) return;

    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int d_base = lane * 4;
    const int h_base = kv_head * (NWARPS * HPW) + wid * HPW;

    const int pos = IS_BATCH ? d_positions[b] : (d_positions ? *d_positions : start_pos_fallback);
    const __nv_bfloat16* kc = IS_BATCH ? d_k_caches[b] : k_cache;
    const __nv_bfloat16* vc = IS_BATCH ? d_v_caches[b] : v_cache;

    const int k_all_start = (sliding_window > 0 && pos >= sliding_window) ? (pos - sliding_window + 1) : 0;
    const int k_all_end = (pos >= 0) ? (pos + 1) : 0;
    const int total_k = (k_all_end > k_all_start) ? (k_all_end - k_all_start) : 0;
    const int raw_chunk = (total_k + num_splits - 1) / num_splits;
    const int aligned_chunk = (raw_chunk + BK - 1) & ~(BK - 1);
    const int chunk = (aligned_chunk > 0) ? aligned_chunk : BK;
    const int k_begin = k_all_start + split_id * chunk;
    const int k_end = (k_begin + chunk < k_all_end) ? (k_begin + chunk) : k_all_end;

    if (k_begin >= k_end) {
        if (num_splits > 1) {
            if (lane == 0) {
                #pragma unroll
                for (int hi = 0; hi < HPW; ++hi) {
                    const int h = h_base + hi;
                    const size_t ml_idx = ((size_t)b * (size_t)Hq + (size_t)h) * (size_t)num_splits + (size_t)split_id;
                    partial_m[ml_idx] = -FLT_MAX;
                    partial_l[ml_idx] = 0.0f;
                }
            }
        } else {
            const uint2 z = make_uint2(0u, 0u);
            #pragma unroll
            for (int hi = 0; hi < HPW; ++hi) {
                const int h = h_base + hi;
                const size_t q_off = ((size_t)b * (size_t)Hq + (size_t)h) * (size_t)HD + (size_t)d_base;
                *reinterpret_cast<uint2*>(out + q_off) = z;
            }
        }
        return;
    }

    const float scale = rsqrtf((float)HD);
    float q_reg[HPW][4];
    float o_reg[HPW][4];
    float m_w[HPW];
    float l_w[HPW];
    #pragma unroll
    for (int hi = 0; hi < HPW; ++hi) {
        const int h = h_base + hi;
        const size_t q_off = ((size_t)b * (size_t)Hq + (size_t)h) * (size_t)HD + (size_t)d_base;
        const uint2 qv = *reinterpret_cast<const uint2*>(q + q_off);
        const float2 qf0 = mg_bf16x2_u32_to_f32x2(qv.x);
        const float2 qf1 = mg_bf16x2_u32_to_f32x2(qv.y);
        q_reg[hi][0] = qf0.x; q_reg[hi][1] = qf0.y;
        q_reg[hi][2] = qf1.x; q_reg[hi][3] = qf1.y;
        o_reg[hi][0] = 0.0f; o_reg[hi][1] = 0.0f;
        o_reg[hi][2] = 0.0f; o_reg[hi][3] = 0.0f;
        m_w[hi] = -FLT_MAX;
        l_w[hi] = 0.0f;
    }

    __shared__ __align__(16) __nv_bfloat16 sh_k[BK][HD];
    __shared__ __align__(16) __nv_bfloat16 sh_v[BK][HD];

    for (int kb = k_begin; kb < k_end; kb += BK) {
        const int tile_len = (kb + BK <= k_end) ? BK : (k_end - kb);
        for (int idx = threadIdx.x; idx < tile_len * (HD / 8); idx += NWARPS * 32) {
            const int tk = idx >> 4;
            const int c8 = (idx & 15) << 3;
            const int slot_k = (kb + tk) % kv_cap;
            const size_t base = ((size_t)slot_k * (size_t)Hkv + (size_t)kv_head) * (size_t)HD + (size_t)c8;
            *reinterpret_cast<uint4*>(&sh_k[tk][c8]) = *reinterpret_cast<const uint4*>(kc + base);
            *reinterpret_cast<uint4*>(&sh_v[tk][c8]) = *reinterpret_cast<const uint4*>(vc + base);
        }
        __syncthreads();

        for (int tk = 0; tk < tile_len; ++tk) {
            const uint2 kv = *reinterpret_cast<const uint2*>(&sh_k[tk][d_base]);
            const float2 kf0 = mg_bf16x2_u32_to_f32x2(kv.x);
            const float2 kf1 = mg_bf16x2_u32_to_f32x2(kv.y);
            const uint2 vv = *reinterpret_cast<const uint2*>(&sh_v[tk][d_base]);
            const float2 vf0 = mg_bf16x2_u32_to_f32x2(vv.x);
            const float2 vf1 = mg_bf16x2_u32_to_f32x2(vv.y);

            #pragma unroll
            for (int hi = 0; hi < HPW; ++hi) {
                float dot = fmaf(q_reg[hi][0], kf0.x,
                            fmaf(q_reg[hi][1], kf0.y,
                            fmaf(q_reg[hi][2], kf1.x, q_reg[hi][3] * kf1.y)));
                dot = mg_warp_sum(dot) * scale;
                const float m_new = fmaxf(m_w[hi], dot);
                const float alpha = (l_w[hi] > 0.0f) ? expf(m_w[hi] - m_new) : 0.0f;
                const float p = expf(dot - m_new);
                l_w[hi] = l_w[hi] * alpha + p;
                o_reg[hi][0] = fmaf(p, vf0.x, o_reg[hi][0] * alpha);
                o_reg[hi][1] = fmaf(p, vf0.y, o_reg[hi][1] * alpha);
                o_reg[hi][2] = fmaf(p, vf1.x, o_reg[hi][2] * alpha);
                o_reg[hi][3] = fmaf(p, vf1.y, o_reg[hi][3] * alpha);
                m_w[hi] = m_new;
            }
        }
        __syncthreads();
    }

    if (num_splits == 1) {
        #pragma unroll
        for (int hi = 0; hi < HPW; ++hi) {
            const int h = h_base + hi;
            const size_t q_off = ((size_t)b * (size_t)Hq + (size_t)h) * (size_t)HD + (size_t)d_base;
            const float inv_l = (l_w[hi] > 0.0f) ? (1.0f / l_w[hi]) : 0.0f;
            const uint2 gv = *reinterpret_cast<const uint2*>(gate + q_off);
            const float2 gf0 = mg_bf16x2_u32_to_f32x2(gv.x);
            const float2 gf1 = mg_bf16x2_u32_to_f32x2(gv.y);
            const float s0 = 1.0f / (1.0f + expf(-gf0.x));
            const float s1 = 1.0f / (1.0f + expf(-gf0.y));
            const float s2 = 1.0f / (1.0f + expf(-gf1.x));
            const float s3 = 1.0f / (1.0f + expf(-gf1.y));
            uint2 ov;
            ov.x = mg_pack_bf16x2((o_reg[hi][0] * inv_l) * s0, (o_reg[hi][1] * inv_l) * s1);
            ov.y = mg_pack_bf16x2((o_reg[hi][2] * inv_l) * s2, (o_reg[hi][3] * inv_l) * s3);
            *reinterpret_cast<uint2*>(out + q_off) = ov;
        }
    } else {
        #pragma unroll
        for (int hi = 0; hi < HPW; ++hi) {
            const int h = h_base + hi;
            const size_t ml_idx = ((size_t)b * (size_t)Hq + (size_t)h) * (size_t)num_splits + (size_t)split_id;
            float4 ov = make_float4(o_reg[hi][0], o_reg[hi][1], o_reg[hi][2], o_reg[hi][3]);
            *reinterpret_cast<float4*>(partial_o + ml_idx * (size_t)HD + (size_t)d_base) = ov;
            if (lane == 0) {
                partial_m[ml_idx] = m_w[hi];
                partial_l[ml_idx] = l_w[hi];
            }
        }
    }
}

__global__ void mg_attn_gated_splitk_merge_kernel(
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    const float* __restrict__ partial_o,
    const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16* __restrict__ out,
    int rows,
    int Hq,
    int num_splits) {
    constexpr int HD = 128;
    const int h = blockIdx.x;
    const int b = blockIdx.y;
    const int d = threadIdx.x;
    if (h >= Hq || b >= rows || d >= HD) return;

    const size_t base = ((size_t)b * (size_t)Hq + (size_t)h) * (size_t)num_splits;
    float m_all = -FLT_MAX;
    for (int s = 0; s < num_splits; ++s) {
        if (partial_l[base + (size_t)s] > 0.0f) {
            m_all = fmaxf(m_all, partial_m[base + (size_t)s]);
        }
    }
    float l_all = 0.0f;
    float o_all = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        const float ls = partial_l[base + (size_t)s];
        if (ls > 0.0f) {
            const float fac = expf(partial_m[base + (size_t)s] - m_all);
            l_all += ls * fac;
            o_all += partial_o[(base + (size_t)s) * (size_t)HD + (size_t)d] * fac;
        }
    }
    const float val = (l_all > 0.0f) ? (o_all / l_all) : 0.0f;
    const size_t q_off = ((size_t)b * (size_t)Hq + (size_t)h) * (size_t)HD + (size_t)d;
    const float g = mg_bf2f(gate[q_off]);
    const float sig = 1.0f / (1.0f + expf(-g));
    out[q_off] = mg_f2bf(val * sig);
}

__global__ void mg_nvfp4_lm_head_softcap_t1_nr2_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_fp4,
    const uint8_t* __restrict__ w_sc,
    float global_scale,
    float output_multiplier,
    float softcap,
    float* __restrict__ logits_out,
    int V,
    int K) {
    extern __shared__ __half2 sh_x[];
    constexpr float kXScale = 0.0625f;
    constexpr float kInvXScale = 16.0f;
    const int n_u4 = K >> 3;
    const uint4* xu4 = reinterpret_cast<const uint4*>(x);
    for (int i = threadIdx.x; i < n_u4; i += blockDim.x) {
        const uint4 xv = __ldg(xu4 + i);
        sh_x[i * 4 + 0] = mg_bf16x2_u32_to_h2(xv.x, kXScale);
        sh_x[i * 4 + 1] = mg_bf16x2_u32_to_h2(xv.y, kXScale);
        sh_x[i * 4 + 2] = mg_bf16x2_u32_to_h2(xv.z, kXScale);
        sh_x[i * 4 + 3] = mg_bf16x2_u32_to_h2(xv.w, kXScale);
    }
    __syncthreads();

    const int warps_per_block = blockDim.x >> 5;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * warps_per_block + wid) * 4;
    if (row0 >= V) return;

    const int n_blks = K >> 4;
    const int n_pairs = K >> 5;
    const size_t fp4_stride = (size_t)(K >> 1);
    const uint8_t* wr[4];
    const uint8_t* sr[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int rr = (row0 + r < V) ? (row0 + r) : (V - 1);
        wr[r] = w_fp4 + (size_t)rr * fp4_stride;
        sr[r] = w_sc + (size_t)rr * (size_t)n_blks;
    }

    float sums[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int p = lane; p < n_pairs; p += 32) {
        const __half2* hx0 = sh_x + (size_t)p * 16u;
        const __half2* hx1 = hx0 + 8;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const uint4 wv = mg_nt_load_u4(wr[r] + (size_t)p * 16u);
            const float2 sc2 = mg_e4m3x2_to_f32x2(mg_nt_load_u16(sr[r] + (size_t)p * 2u));
            sums[r] += mg_dot16_nvfp4_h2(wv.x, wv.y, sc2.x, hx0);
            sums[r] += mg_dot16_nvfp4_h2(wv.z, wv.w, sc2.y, hx1);
        }
    }

    const float out_scale = global_scale * kInvXScale;
    auto finish = [&](float s) -> float {
        float val = s * out_scale;
        if (softcap > 0.0f) {
            val = softcap * tanhf(val * (output_multiplier / softcap));
        } else if (output_multiplier != 1.0f) {
            val *= output_multiplier;
        }
        return val;
    };

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const float s = mg_warp_sum(sums[r]);
        if (lane == 0 && row0 + r < V) {
            logits_out[row0 + r] = finish(s);
        }
    }
}

template <int BM>
__global__ void mg_nvfp4_lm_head_softcap_multi_m_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_fp4,
    const uint8_t* __restrict__ w_sc,
    float global_scale,
    float output_multiplier,
    float softcap,
    float* __restrict__ logits_out,
    int M_actual,
    int V,
    int K) {
    const int warps_per_block = blockDim.x >> 5;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * warps_per_block + wid;
    if (row >= V) return;

    const int n_blks = K >> 4;
    const uint8_t* wr = w_fp4 + (size_t)row * (size_t)(K >> 1);
    const uint8_t* sr = w_sc + (size_t)row * (size_t)n_blks;

    float sums[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) sums[m] = 0.0f;

    const int n_pairs = K >> 5;
    for (int p = lane; p < n_pairs; p += 32) {
        const uint4 w16 = mg_nt_load_u4(wr + (size_t)p * 16u);
        const uint16_t sp = mg_nt_load_u16(sr + (size_t)p * 2u);
        const float sc0 = mg_e4m3((uint8_t)(sp & 0xFFu));
        const float sc1 = mg_e4m3((uint8_t)(sp >> 8));
        __nv_bfloat162 wb[8];
        mg_unpack16_e2m1_bf16x2(w16.x, w16.y, wb);
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < M_actual) {
                const __nv_bfloat16* xm = x + (size_t)m * (size_t)K + (size_t)p * 32u;
                sums[m] += mg_dot16_bf16x2(__ldg(reinterpret_cast<const uint4*>(xm)),
                                           __ldg(reinterpret_cast<const uint4*>(xm + 8)), wb, sc0);
            }
        }
        mg_unpack16_e2m1_bf16x2(w16.z, w16.w, wb);
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < M_actual) {
                const __nv_bfloat16* xm = x + (size_t)m * (size_t)K + (size_t)p * 32u + 16u;
                sums[m] += mg_dot16_bf16x2(__ldg(reinterpret_cast<const uint4*>(xm)),
                                           __ldg(reinterpret_cast<const uint4*>(xm + 8)), wb, sc1);
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        if (m < M_actual) {
            float val = mg_warp_sum(sums[m]) * global_scale;
            if (lane == 0) {
                if (softcap > 0.0f) {
                    val = softcap * tanhf(val * (output_multiplier / softcap));
                } else if (output_multiplier != 1.0f) {
                    val *= output_multiplier;
                }
                logits_out[(size_t)m * (size_t)V + (size_t)row] = val;
            }
        }
    }
}

__device__ __forceinline__ void mg_mma_m16n8k16_bf16(
    float* d, const uint32_t* a, const uint32_t* b, const float* c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
#else
    (void)d; (void)a; (void)b; (void)c;
#endif
}

__device__ __forceinline__ void mg_mma_m16n8k16_f16(
    float* d, const uint32_t* a, const uint32_t* b, const float* c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
#else
    (void)d; (void)a; (void)b; (void)c;
#endif
}

template <int BM, int BN_WARPS, int N_TILES>
__global__ void mg_nvfp4_bf16_tc_gemm_kernel(
    const __nv_bfloat16* __restrict__ A,
    const uint8_t* __restrict__ w_fp4,
    const uint8_t* __restrict__ w_sc,
    float global_scale,
    __nv_bfloat16* __restrict__ C,
    int M,
    int N,
    int K) {
    constexpr int BK = 128;
    constexpr int BN = BN_WARPS * N_TILES * 8;
    constexpr float kXScale = 0.0625f;
    constexpr float kInvXScale = 16.0f;
    __shared__ __align__(16) __half sh_A[BM][BK];

    const int m0 = blockIdx.y * BM;
    const int n0 = blockIdx.x * BN;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int wy = wid / BN_WARPS;
    const int wx = wid % BN_WARPS;
    const int group = lane >> 2;
    const int tid_g = lane & 3;
    const int quad_base = group << 2;

    float acc[N_TILES][4];
    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    const int n_blks = K >> 4;
    const int row_fp4_stride = K >> 1;
    const int n_base_local = wx * (N_TILES * 8);
    const int my_m0 = wy * 16 + group;
    const int my_m1 = my_m0 + 8;

    for (int k0 = 0; k0 < K; k0 += BK) {
        const int total_a_u4 = (BM * BK) >> 3;
        for (int idx = threadIdx.x; idx < total_a_u4; idx += blockDim.x) {
            const int r = idx >> 4;
            const int c8 = (idx & 15) << 3;
            const int gm = m0 + r;
            __half2* dst = reinterpret_cast<__half2*>(&sh_A[r][c8]);
            if (gm < M && k0 + c8 < K) {
                const uint4 v = *reinterpret_cast<const uint4*>(A + (size_t)gm * (size_t)K + (size_t)(k0 + c8));
                dst[0] = mg_bf16x2_u32_to_h2(v.x, kXScale);
                dst[1] = mg_bf16x2_u32_to_h2(v.y, kXScale);
                dst[2] = mg_bf16x2_u32_to_h2(v.z, kXScale);
                dst[3] = mg_bf16x2_u32_to_h2(v.w, kXScale);
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        const int blk0 = k0 >> 4;
        const int k_fp4 = k0 >> 1;

        uint4 wq[N_TILES];
        uint2 sq[N_TILES];
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            const int gn = n0 + n_base_local + nt * 8 + group;
            if (gn < N) {
                wq[nt] = mg_nt_load_u4(w_fp4 + (size_t)gn * (size_t)row_fp4_stride + (size_t)(k_fp4 + tid_g * 16));
                sq[nt] = mg_nt_load_u2(w_sc + (size_t)gn * (size_t)n_blks + (size_t)blk0);
            } else {
                wq[nt] = make_uint4(0u, 0u, 0u, 0u);
                sq[nt] = make_uint2(0u, 0u);
            }
        }

        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int ko = ks * 16;
            uint32_t a[4];
            a[0] = *reinterpret_cast<const uint32_t*>(&sh_A[my_m0][ko + tid_g * 2]);
            a[1] = *reinterpret_cast<const uint32_t*>(&sh_A[my_m1][ko + tid_g * 2]);
            a[2] = *reinterpret_cast<const uint32_t*>(&sh_A[my_m0][ko + tid_g * 2 + 8]);
            a[3] = *reinterpret_cast<const uint32_t*>(&sh_A[my_m1][ko + tid_g * 2 + 8]);

            const int src_lane = quad_base | (ks >> 1);
            const int shift = tid_g * 8;
            const int sc_shift = (ks & 3) * 8;

            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                const uint32_t w_lo = __shfl_sync(0xFFFFFFFFu, (ks & 1) ? wq[nt].z : wq[nt].x, src_lane);
                const uint32_t w_hi = __shfl_sync(0xFFFFFFFFu, (ks & 1) ? wq[nt].w : wq[nt].y, src_lane);
                const uint8_t sc_u8 = (uint8_t)(((ks < 4) ? sq[nt].x : sq[nt].y) >> sc_shift);
                const __half2 sc2 = mg_e4m3_to_h2(sc_u8);
                const __half2 h0 = __hmul2(mg_e2m1x2_to_h2((w_lo >> shift) & 0xFFu), sc2);
                const __half2 h1 = __hmul2(mg_e2m1x2_to_h2((w_hi >> shift) & 0xFFu), sc2);
                uint32_t b[2];
                __builtin_memcpy(&b[0], &h0, 4);
                __builtin_memcpy(&b[1], &h1, 4);
                mg_mma_m16n8k16_f16(acc[nt], a, b, acc[nt]);
            }
        }
        __syncthreads();
    }

    const float out_scale = global_scale * kInvXScale;
    const int gm0 = m0 + wy * 16 + group;
    const int gm1 = gm0 + 8;
    const int n_base = n0 + n_base_local;
    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        const int gn0 = n_base + nt * 8 + tid_g * 2;
        if (gm0 < M && gn0 + 1 < N) {
            *reinterpret_cast<uint32_t*>(C + (size_t)gm0 * (size_t)N + (size_t)gn0) =
                mg_pack_bf16x2(acc[nt][0] * out_scale, acc[nt][1] * out_scale);
        } else if (gm0 < M && gn0 < N) {
            C[(size_t)gm0 * (size_t)N + (size_t)gn0] = mg_f2bf(acc[nt][0] * out_scale);
        }
        if (gm1 < M && gn0 + 1 < N) {
            *reinterpret_cast<uint32_t*>(C + (size_t)gm1 * (size_t)N + (size_t)gn0) =
                mg_pack_bf16x2(acc[nt][2] * out_scale, acc[nt][3] * out_scale);
        } else if (gm1 < M && gn0 < N) {
            C[(size_t)gm1 * (size_t)N + (size_t)gn0] = mg_f2bf(acc[nt][2] * out_scale);
        }
    }
}

__global__ void mg_nvfp4_qkvg_tc_gemm_kernel(
    const __nv_bfloat16* __restrict__ A,
    const uint8_t* __restrict__ wq_fp4, const uint8_t* __restrict__ wq_sc, float gsq, int Nq, __nv_bfloat16* __restrict__ yq,
    const uint8_t* __restrict__ wk_fp4, const uint8_t* __restrict__ wk_sc, float gsk, int Nk, __nv_bfloat16* __restrict__ yk,
    const uint8_t* __restrict__ wv_fp4, const uint8_t* __restrict__ wv_sc, float gsv, int Nv, __nv_bfloat16* __restrict__ yv,
    const uint8_t* __restrict__ wg_fp4, const uint8_t* __restrict__ wg_sc, float gsg, int Ng, __nv_bfloat16* __restrict__ yg,
    int bq, int bk, int bv,
    int M,
    int K) {
    constexpr int BM = 16;
    constexpr int BK = 128;
    constexpr int BN_WARPS = 4;
    constexpr int BN = BN_WARPS * 8;
    constexpr float kXScale = 0.0625f;
    constexpr float kInvXScale = 16.0f;

    const uint8_t* w_fp4;
    const uint8_t* w_sc;
    __nv_bfloat16* C;
    float global_scale;
    int N;
    int n0;
    const int bx = blockIdx.x;
    if (bx < bq) {
        w_fp4 = wq_fp4; w_sc = wq_sc; global_scale = gsq; N = Nq; C = yq; n0 = bx * BN;
    } else if (bx < bq + bk) {
        w_fp4 = wk_fp4; w_sc = wk_sc; global_scale = gsk; N = Nk; C = yk; n0 = (bx - bq) * BN;
    } else if (bx < bq + bk + bv) {
        w_fp4 = wv_fp4; w_sc = wv_sc; global_scale = gsv; N = Nv; C = yv; n0 = (bx - bq - bk) * BN;
    } else {
        w_fp4 = wg_fp4; w_sc = wg_sc; global_scale = gsg; N = Ng; C = yg; n0 = (bx - bq - bk - bv) * BN;
    }

    __shared__ __align__(16) __half sh_A[BM][BK];

    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int group = lane >> 2;
    const int tid_g = lane & 3;
    const int quad_base = group << 2;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    const int n_blks = K >> 4;
    const int row_fp4_stride = K >> 1;
    const int gn = n0 + wid * 8 + group;
    const bool valid_n = (gn < N);
    const uint8_t* w_row = valid_n ? (w_fp4 + (size_t)gn * (size_t)row_fp4_stride) : nullptr;
    const uint8_t* s_row = valid_n ? (w_sc + (size_t)gn * (size_t)n_blks) : nullptr;

    for (int k0 = 0; k0 < K; k0 += BK) {
        const int total_a_u4 = (BM * BK) >> 3;
        for (int idx = threadIdx.x; idx < total_a_u4; idx += blockDim.x) {
            const int r = idx >> 4;
            const int c8 = (idx & 15) << 3;
            __half2* dst = reinterpret_cast<__half2*>(&sh_A[r][c8]);
            if (r < M && k0 + c8 < K) {
                const uint4 v = *reinterpret_cast<const uint4*>(A + (size_t)r * (size_t)K + (size_t)(k0 + c8));
                dst[0] = mg_bf16x2_u32_to_h2(v.x, kXScale);
                dst[1] = mg_bf16x2_u32_to_h2(v.y, kXScale);
                dst[2] = mg_bf16x2_u32_to_h2(v.z, kXScale);
                dst[3] = mg_bf16x2_u32_to_h2(v.w, kXScale);
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        const uint4 wq = valid_n ? mg_nt_load_u4(w_row + (size_t)((k0 >> 1) + tid_g * 16)) : make_uint4(0u, 0u, 0u, 0u);
        const uint2 sq = valid_n ? mg_nt_load_u2(s_row + (size_t)(k0 >> 4)) : make_uint2(0u, 0u);
        const int shift = tid_g * 8;

        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int ko = ks * 16;
            uint32_t a[4];
            a[0] = *reinterpret_cast<const uint32_t*>(&sh_A[group][ko + tid_g * 2]);
            a[1] = *reinterpret_cast<const uint32_t*>(&sh_A[group + 8][ko + tid_g * 2]);
            a[2] = *reinterpret_cast<const uint32_t*>(&sh_A[group][ko + tid_g * 2 + 8]);
            a[3] = *reinterpret_cast<const uint32_t*>(&sh_A[group + 8][ko + tid_g * 2 + 8]);

            const int src_lane = quad_base | (ks >> 1);
            const uint32_t w_lo = __shfl_sync(0xFFFFFFFFu, (ks & 1) ? wq.z : wq.x, src_lane);
            const uint32_t w_hi = __shfl_sync(0xFFFFFFFFu, (ks & 1) ? wq.w : wq.y, src_lane);
            const uint8_t sc_u8 = (uint8_t)(((ks < 4) ? sq.x : sq.y) >> ((ks & 3) * 8));
            const __half2 sc2 = mg_e4m3_to_h2(sc_u8);
            const __half2 h0 = __hmul2(mg_e2m1x2_to_h2((w_lo >> shift) & 0xFFu), sc2);
            const __half2 h1 = __hmul2(mg_e2m1x2_to_h2((w_hi >> shift) & 0xFFu), sc2);
            uint32_t b[2];
            __builtin_memcpy(&b[0], &h0, 4);
            __builtin_memcpy(&b[1], &h1, 4);
            mg_mma_m16n8k16_f16(acc, a, b, acc);
        }
        __syncthreads();
    }

    const float out_scale = global_scale * kInvXScale;
    const int gm0 = group;
    const int gm1 = group + 8;
    const int gn0 = n0 + wid * 8 + tid_g * 2;
    if (gm0 < M && gn0 + 1 < N) {
        *reinterpret_cast<uint32_t*>(C + (size_t)gm0 * (size_t)N + (size_t)gn0) =
            mg_pack_bf16x2(acc[0] * out_scale, acc[1] * out_scale);
    } else if (gm0 < M && gn0 < N) {
        C[(size_t)gm0 * (size_t)N + (size_t)gn0] = mg_f2bf(acc[0] * out_scale);
    }
    if (gm1 < M && gn0 + 1 < N) {
        *reinterpret_cast<uint32_t*>(C + (size_t)gm1 * (size_t)N + (size_t)gn0) =
            mg_pack_bf16x2(acc[2] * out_scale, acc[3] * out_scale);
    } else if (gm1 < M && gn0 < N) {
        C[(size_t)gm1 * (size_t)N + (size_t)gn0] = mg_f2bf(acc[2] * out_scale);
    }
}

__global__ void mg_nvfp4_gate_up_swiglu_tc_kernel(
    const __nv_bfloat16* __restrict__ A,
    const uint8_t* __restrict__ wg_fp4, const uint8_t* __restrict__ wg_sc, float gsg,
    const uint8_t* __restrict__ wu_fp4, const uint8_t* __restrict__ wu_sc, float gsu,
    __nv_bfloat16* __restrict__ out,
    int M,
    int inter,
    int K) {
    constexpr int BM = 16;
    constexpr int BK = 128;
    constexpr int BN_WARPS = 4;
    constexpr int BN = BN_WARPS * 8;
    constexpr float kXScale = 0.0625f;
    constexpr float kInvXScale = 16.0f;

    __shared__ __align__(16) __half sh_A[BM][BK];

    const int n0 = blockIdx.x * BN;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int group = lane >> 2;
    const int tid_g = lane & 3;
    const int quad_base = group << 2;

    float acc_g[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc_u[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    const int n_blks = K >> 4;
    const int row_fp4_stride = K >> 1;
    const int gn = n0 + wid * 8 + group;
    const bool valid_n = (gn < inter);
    const uint8_t* wgr = valid_n ? (wg_fp4 + (size_t)gn * (size_t)row_fp4_stride) : nullptr;
    const uint8_t* sgr = valid_n ? (wg_sc + (size_t)gn * (size_t)n_blks) : nullptr;
    const uint8_t* wur = valid_n ? (wu_fp4 + (size_t)gn * (size_t)row_fp4_stride) : nullptr;
    const uint8_t* sur = valid_n ? (wu_sc + (size_t)gn * (size_t)n_blks) : nullptr;

    for (int k0 = 0; k0 < K; k0 += BK) {
        const int total_a_u4 = (BM * BK) >> 3;
        for (int idx = threadIdx.x; idx < total_a_u4; idx += blockDim.x) {
            const int r = idx >> 4;
            const int c8 = (idx & 15) << 3;
            __half2* dst = reinterpret_cast<__half2*>(&sh_A[r][c8]);
            if (r < M && k0 + c8 < K) {
                const uint4 v = *reinterpret_cast<const uint4*>(A + (size_t)r * (size_t)K + (size_t)(k0 + c8));
                dst[0] = mg_bf16x2_u32_to_h2(v.x, kXScale);
                dst[1] = mg_bf16x2_u32_to_h2(v.y, kXScale);
                dst[2] = mg_bf16x2_u32_to_h2(v.z, kXScale);
                dst[3] = mg_bf16x2_u32_to_h2(v.w, kXScale);
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        const size_t woff = (size_t)((k0 >> 1) + tid_g * 16);
        const size_t soff = (size_t)(k0 >> 4);
        const uint4 wqg = valid_n ? mg_nt_load_u4(wgr + woff) : make_uint4(0u, 0u, 0u, 0u);
        const uint2 sqg = valid_n ? mg_nt_load_u2(sgr + soff) : make_uint2(0u, 0u);
        const uint4 wqu = valid_n ? mg_nt_load_u4(wur + woff) : make_uint4(0u, 0u, 0u, 0u);
        const uint2 squ = valid_n ? mg_nt_load_u2(sur + soff) : make_uint2(0u, 0u);
        const int shift = tid_g * 8;

        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int ko = ks * 16;
            uint32_t a[4];
            a[0] = *reinterpret_cast<const uint32_t*>(&sh_A[group][ko + tid_g * 2]);
            a[1] = *reinterpret_cast<const uint32_t*>(&sh_A[group + 8][ko + tid_g * 2]);
            a[2] = *reinterpret_cast<const uint32_t*>(&sh_A[group][ko + tid_g * 2 + 8]);
            a[3] = *reinterpret_cast<const uint32_t*>(&sh_A[group + 8][ko + tid_g * 2 + 8]);

            const int src_lane = quad_base | (ks >> 1);
            const int sc_shift = (ks & 3) * 8;

            const uint32_t wg_lo = __shfl_sync(0xFFFFFFFFu, (ks & 1) ? wqg.z : wqg.x, src_lane);
            const uint32_t wg_hi = __shfl_sync(0xFFFFFFFFu, (ks & 1) ? wqg.w : wqg.y, src_lane);
            const __half2 sg2 = mg_e4m3_to_h2((uint8_t)(((ks < 4) ? sqg.x : sqg.y) >> sc_shift));
            const __half2 hg0 = __hmul2(mg_e2m1x2_to_h2((wg_lo >> shift) & 0xFFu), sg2);
            const __half2 hg1 = __hmul2(mg_e2m1x2_to_h2((wg_hi >> shift) & 0xFFu), sg2);
            uint32_t bg[2];
            __builtin_memcpy(&bg[0], &hg0, 4);
            __builtin_memcpy(&bg[1], &hg1, 4);
            mg_mma_m16n8k16_f16(acc_g, a, bg, acc_g);

            const uint32_t wu_lo = __shfl_sync(0xFFFFFFFFu, (ks & 1) ? wqu.z : wqu.x, src_lane);
            const uint32_t wu_hi = __shfl_sync(0xFFFFFFFFu, (ks & 1) ? wqu.w : wqu.y, src_lane);
            const __half2 su2 = mg_e4m3_to_h2((uint8_t)(((ks < 4) ? squ.x : squ.y) >> sc_shift));
            const __half2 hu0 = __hmul2(mg_e2m1x2_to_h2((wu_lo >> shift) & 0xFFu), su2);
            const __half2 hu1 = __hmul2(mg_e2m1x2_to_h2((wu_hi >> shift) & 0xFFu), su2);
            uint32_t bu[2];
            __builtin_memcpy(&bu[0], &hu0, 4);
            __builtin_memcpy(&bu[1], &hu1, 4);
            mg_mma_m16n8k16_f16(acc_u, a, bu, acc_u);
        }
        __syncthreads();
    }

    const float gsg_s = gsg * kInvXScale;
    const float gsu_s = gsu * kInvXScale;
    auto swiglu_f = [&](float g_raw, float u_raw) -> float {
        const float g = g_raw * gsg_s;
        return (g / (1.0f + expf(-g))) * (u_raw * gsu_s);
    };

    const int gm0 = group;
    const int gm1 = group + 8;
    const int gn0 = n0 + wid * 8 + tid_g * 2;
    if (gm0 < M && gn0 + 1 < inter) {
        *reinterpret_cast<uint32_t*>(out + (size_t)gm0 * (size_t)inter + (size_t)gn0) =
            mg_pack_bf16x2(swiglu_f(acc_g[0], acc_u[0]), swiglu_f(acc_g[1], acc_u[1]));
    } else if (gm0 < M && gn0 < inter) {
        out[(size_t)gm0 * (size_t)inter + (size_t)gn0] = mg_f2bf(swiglu_f(acc_g[0], acc_u[0]));
    }
    if (gm1 < M && gn0 + 1 < inter) {
        *reinterpret_cast<uint32_t*>(out + (size_t)gm1 * (size_t)inter + (size_t)gn0) =
            mg_pack_bf16x2(swiglu_f(acc_g[2], acc_u[2]), swiglu_f(acc_g[3], acc_u[3]));
    } else if (gm1 < M && gn0 < inter) {
        out[(size_t)gm1 * (size_t)inter + (size_t)gn0] = mg_f2bf(swiglu_f(acc_g[2], acc_u[2]));
    }
}

__global__ void mg_nvfp4_lm_head_softcap_tc_kernel(
    const __nv_bfloat16* __restrict__ A,
    const uint8_t* __restrict__ w_fp4,
    const uint8_t* __restrict__ w_sc,
    float global_scale,
    float output_multiplier,
    float softcap,
    float* __restrict__ logits_out,
    int M,
    int V,
    int K) {
    constexpr int BM = 16;
    constexpr int BK = 128;
    constexpr int BN_WARPS = 4;
    constexpr int BN = BN_WARPS * 8;
    constexpr float kXScale = 0.0625f;
    constexpr float kInvXScale = 16.0f;

    __shared__ __align__(16) __half sh_A[BM][BK];

    const int m0 = blockIdx.y * BM;
    const int n0 = blockIdx.x * BN;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int group = lane >> 2;
    const int tid_g = lane & 3;
    const int quad_base = group << 2;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    const int n_blks = K >> 4;
    const int row_fp4_stride = K >> 1;
    const int gn = n0 + wid * 8 + group;
    const bool valid_n = (gn < V);
    const uint8_t* w_row = valid_n ? (w_fp4 + (size_t)gn * (size_t)row_fp4_stride) : nullptr;
    const uint8_t* s_row = valid_n ? (w_sc + (size_t)gn * (size_t)n_blks) : nullptr;

    for (int k0 = 0; k0 < K; k0 += BK) {
        const int total_a_u4 = (BM * BK) >> 3;
        for (int idx = threadIdx.x; idx < total_a_u4; idx += blockDim.x) {
            const int r = idx >> 4;
            const int c8 = (idx & 15) << 3;
            __half2* dst = reinterpret_cast<__half2*>(&sh_A[r][c8]);
            const int gm = m0 + r;
            if (gm < M && k0 + c8 < K) {
                const uint4 v = *reinterpret_cast<const uint4*>(A + (size_t)gm * (size_t)K + (size_t)(k0 + c8));
                dst[0] = mg_bf16x2_u32_to_h2(v.x, kXScale);
                dst[1] = mg_bf16x2_u32_to_h2(v.y, kXScale);
                dst[2] = mg_bf16x2_u32_to_h2(v.z, kXScale);
                dst[3] = mg_bf16x2_u32_to_h2(v.w, kXScale);
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        const uint4 wq = valid_n ? mg_nt_load_u4(w_row + (size_t)((k0 >> 1) + tid_g * 16)) : make_uint4(0u, 0u, 0u, 0u);
        const uint2 sq = valid_n ? mg_nt_load_u2(s_row + (size_t)(k0 >> 4)) : make_uint2(0u, 0u);
        const int shift = tid_g * 8;

        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int ko = ks * 16;
            uint32_t a[4];
            a[0] = *reinterpret_cast<const uint32_t*>(&sh_A[group][ko + tid_g * 2]);
            a[1] = *reinterpret_cast<const uint32_t*>(&sh_A[group + 8][ko + tid_g * 2]);
            a[2] = *reinterpret_cast<const uint32_t*>(&sh_A[group][ko + tid_g * 2 + 8]);
            a[3] = *reinterpret_cast<const uint32_t*>(&sh_A[group + 8][ko + tid_g * 2 + 8]);

            const int src_lane = quad_base | (ks >> 1);
            const uint32_t w_lo = __shfl_sync(0xFFFFFFFFu, (ks & 1) ? wq.z : wq.x, src_lane);
            const uint32_t w_hi = __shfl_sync(0xFFFFFFFFu, (ks & 1) ? wq.w : wq.y, src_lane);
            const uint8_t sc_u8 = (uint8_t)(((ks < 4) ? sq.x : sq.y) >> ((ks & 3) * 8));
            const __half2 sc2 = mg_e4m3_to_h2(sc_u8);
            const __half2 h0 = __hmul2(mg_e2m1x2_to_h2((w_lo >> shift) & 0xFFu), sc2);
            const __half2 h1 = __hmul2(mg_e2m1x2_to_h2((w_hi >> shift) & 0xFFu), sc2);
            uint32_t b[2];
            __builtin_memcpy(&b[0], &h0, 4);
            __builtin_memcpy(&b[1], &h1, 4);
            mg_mma_m16n8k16_f16(acc, a, b, acc);
        }
        __syncthreads();
    }

    const float out_scale = global_scale * kInvXScale;
    auto finish = [&](float s) -> float {
        float val = s * out_scale;
        if (softcap > 0.0f) {
            val = softcap * tanhf(val * (output_multiplier / softcap));
        } else if (output_multiplier != 1.0f) {
            val *= output_multiplier;
        }
        return val;
    };

    const int gm0 = m0 + group;
    const int gm1 = m0 + group + 8;
    const int gn0 = n0 + wid * 8 + tid_g * 2;
    if (gm0 < M) {
        if (gn0 < V) logits_out[(size_t)gm0 * (size_t)V + (size_t)gn0] = finish(acc[0]);
        if (gn0 + 1 < V) logits_out[(size_t)gm0 * (size_t)V + (size_t)(gn0 + 1)] = finish(acc[1]);
    }
    if (gm1 < M) {
        if (gn0 < V) logits_out[(size_t)gm1 * (size_t)V + (size_t)gn0] = finish(acc[2]);
        if (gn0 + 1 < V) logits_out[(size_t)gm1 * (size_t)V + (size_t)(gn0 + 1)] = finish(acc[3]);
    }
}

template <int BN_WARPS, int SPLIT_K>
__global__ void mg_nvfp4_bf16_tc_gemm_coal256_kernel(
    const __nv_bfloat16* __restrict__ A,
    const uint8_t* __restrict__ w_fp4,
    const uint8_t* __restrict__ w_sc,
    float global_scale,
    __nv_bfloat16* __restrict__ C,
    float* __restrict__ C_part,
    int M,
    int N,
    int K) {
    constexpr int BM = 16;
    constexpr int BK = 256;
    constexpr int BN = BN_WARPS * 8;
    constexpr float kXScale = 0.0625f;
    constexpr float kInvXScale = 16.0f;
    __shared__ __align__(16) __half sh_A[BM][BK + 8];
    __shared__ __align__(16) uint4 sh_W[BN_WARPS][8][8];
    __shared__ __align__(16) uint4 sh_S[BN_WARPS][8];

    const int n0 = blockIdx.x * BN;
    const int sk = blockIdx.y;
    const int total_tiles = K / BK;
    const int tiles_per_sk = (total_tiles + SPLIT_K - 1) / SPLIT_K;
    const int k_start = sk * tiles_per_sk * BK;
    const int k_end = min(K, (sk + 1) * tiles_per_sk * BK);
    if (k_start >= k_end) return;

    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int group = lane >> 2;
    const int tid_g = lane & 3;
    const int quad_base = group << 2;
    const int ld_r = lane >> 3;
    const int ld_c = lane & 7;
    const int shift = tid_g * 8;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int n_blks = K >> 4;
    const int row_fp4_stride = K >> 1;
    const int total_a_u4 = (BM * BK) >> 3;

    for (int k0 = k_start; k0 < k_end; k0 += BK) {
        for (int idx = threadIdx.x; idx < total_a_u4; idx += blockDim.x) {
            const int r = idx >> 5;
            const int c8 = (idx & 31) << 3;
            __half2* dst = reinterpret_cast<__half2*>(&sh_A[r][c8]);
            if (r < M && k0 + c8 < K) {
                const uint4 v = *reinterpret_cast<const uint4*>(A + (size_t)r * (size_t)K + (size_t)(k0 + c8));
                dst[0] = mg_bf16x2_u32_to_h2(v.x, kXScale);
                dst[1] = mg_bf16x2_u32_to_h2(v.y, kXScale);
                dst[2] = mg_bf16x2_u32_to_h2(v.z, kXScale);
                dst[3] = mg_bf16x2_u32_to_h2(v.w, kXScale);
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int rr = p * 4 + ld_r;
            const int gn = n0 + wid * 8 + rr;
            sh_W[wid][rr][ld_c] = (gn < N)
                ? mg_nt_load_u4(w_fp4 + (size_t)gn * (size_t)row_fp4_stride + (size_t)(k0 >> 1) + (size_t)ld_c * 16u)
                : make_uint4(0u, 0u, 0u, 0u);
        }
        if (lane < 8) {
            const int gn = n0 + wid * 8 + lane;
            sh_S[wid][lane] = (gn < N)
                ? __ldg(reinterpret_cast<const uint4*>(w_sc + (size_t)gn * (size_t)n_blks + (size_t)(k0 >> 4)))
                : make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        const uint4 wq0 = sh_W[wid][group][tid_g];
        const uint4 wq1 = sh_W[wid][group][tid_g + 4];
        const uint4 sq = sh_S[wid][group];
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const uint4 wq = (half == 0) ? wq0 : wq1;
            const uint32_t s_lo = (half == 0) ? sq.x : sq.z;
            const uint32_t s_hi = (half == 0) ? sq.y : sq.w;
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const int ko = half * 128 + ks * 16;
                uint32_t a[4];
                a[0] = *reinterpret_cast<const uint32_t*>(&sh_A[group][ko + tid_g * 2]);
                a[1] = *reinterpret_cast<const uint32_t*>(&sh_A[group + 8][ko + tid_g * 2]);
                a[2] = *reinterpret_cast<const uint32_t*>(&sh_A[group][ko + tid_g * 2 + 8]);
                a[3] = *reinterpret_cast<const uint32_t*>(&sh_A[group + 8][ko + tid_g * 2 + 8]);
                const int src_lane = quad_base | (ks >> 1);
                const uint32_t w_lo = __shfl_sync(0xFFFFFFFFu, (ks & 1) ? wq.z : wq.x, src_lane);
                const uint32_t w_hi = __shfl_sync(0xFFFFFFFFu, (ks & 1) ? wq.w : wq.y, src_lane);
                const uint8_t sc_u8 = (uint8_t)(((ks < 4) ? s_lo : s_hi) >> ((ks & 3) * 8));
                const __half2 sc2 = mg_e4m3_to_h2(sc_u8);
                const __half2 h0 = __hmul2(mg_e2m1x2_to_h2((w_lo >> shift) & 0xFFu), sc2);
                const __half2 h1 = __hmul2(mg_e2m1x2_to_h2((w_hi >> shift) & 0xFFu), sc2);
                uint32_t b[2];
                __builtin_memcpy(&b[0], &h0, 4);
                __builtin_memcpy(&b[1], &h1, 4);
                mg_mma_m16n8k16_f16(acc, a, b, acc);
            }
        }
        __syncthreads();
    }

    const int gn0 = n0 + wid * 8 + tid_g * 2;
    if constexpr (SPLIT_K == 1) {
        const float out_scale = global_scale * kInvXScale;
        if (group < M && gn0 + 1 < N) {
            *reinterpret_cast<uint32_t*>(C + (size_t)group * (size_t)N + (size_t)gn0) =
                mg_pack_bf16x2(acc[0] * out_scale, acc[1] * out_scale);
        } else if (group < M && gn0 < N) {
            C[(size_t)group * (size_t)N + (size_t)gn0] = mg_f2bf(acc[0] * out_scale);
        }
        if (group + 8 < M && gn0 + 1 < N) {
            *reinterpret_cast<uint32_t*>(C + (size_t)(group + 8) * (size_t)N + (size_t)gn0) =
                mg_pack_bf16x2(acc[2] * out_scale, acc[3] * out_scale);
        } else if (group + 8 < M && gn0 < N) {
            C[(size_t)(group + 8) * (size_t)N + (size_t)gn0] = mg_f2bf(acc[2] * out_scale);
        }
    } else {
        float* out_sk = C_part + (size_t)sk * (size_t)M * (size_t)N;
        if (group < M) {
            if (gn0 < N) out_sk[(size_t)group * (size_t)N + (size_t)gn0] = acc[0];
            if (gn0 + 1 < N) out_sk[(size_t)group * (size_t)N + (size_t)(gn0 + 1)] = acc[1];
        }
        if (group + 8 < M) {
            if (gn0 < N) out_sk[(size_t)(group + 8) * (size_t)N + (size_t)gn0] = acc[2];
            if (gn0 + 1 < N) out_sk[(size_t)(group + 8) * (size_t)N + (size_t)(gn0 + 1)] = acc[3];
        }
    }
}

template <int SPLIT_K>
__global__ void mg_nvfp4_tc_splitk_reduce_kernel(
    const float* __restrict__ C_part,
    __nv_bfloat16* __restrict__ C,
    float out_scale,
    int MN) {
    const int i = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
    if (i >= MN) return;
    float s0 = 0.0f;
    float s1 = 0.0f;
    #pragma unroll
    for (int k = 0; k < SPLIT_K; ++k) {
        s0 += C_part[(size_t)k * (size_t)MN + (size_t)i];
        if (i + 1 < MN) s1 += C_part[(size_t)k * (size_t)MN + (size_t)(i + 1)];
    }
    if (i + 1 < MN) {
        *reinterpret_cast<uint32_t*>(C + (size_t)i) = mg_pack_bf16x2(s0 * out_scale, s1 * out_scale);
    } else {
        C[(size_t)i] = mg_f2bf(s0 * out_scale);
    }
}

template <int BN_WARPS>
__global__ void mg_nvfp4_qkvg_tc_coal256_kernel(
    const __nv_bfloat16* __restrict__ A,
    const uint8_t* __restrict__ wq_fp4, const uint8_t* __restrict__ wq_sc, float gsq, int Nq, __nv_bfloat16* __restrict__ yq,
    const uint8_t* __restrict__ wk_fp4, const uint8_t* __restrict__ wk_sc, float gsk, int Nk, __nv_bfloat16* __restrict__ yk,
    const uint8_t* __restrict__ wv_fp4, const uint8_t* __restrict__ wv_sc, float gsv, int Nv, __nv_bfloat16* __restrict__ yv,
    const uint8_t* __restrict__ wg_fp4, const uint8_t* __restrict__ wg_sc, float gsg, int Ng, __nv_bfloat16* __restrict__ yg,
    int bq, int bk, int bv,
    int M,
    int K) {
    constexpr int BM = 16;
    constexpr int BK = 256;
    constexpr int BN = BN_WARPS * 8;
    constexpr float kXScale = 0.0625f;
    constexpr float kInvXScale = 16.0f;

    const uint8_t* w_fp4;
    const uint8_t* w_sc;
    __nv_bfloat16* C;
    float global_scale;
    int N;
    int n0;
    const int bx = blockIdx.x;
    if (bx < bq) {
        w_fp4 = wq_fp4; w_sc = wq_sc; global_scale = gsq; N = Nq; C = yq; n0 = bx * BN;
    } else if (bx < bq + bk) {
        w_fp4 = wk_fp4; w_sc = wk_sc; global_scale = gsk; N = Nk; C = yk; n0 = (bx - bq) * BN;
    } else if (bx < bq + bk + bv) {
        w_fp4 = wv_fp4; w_sc = wv_sc; global_scale = gsv; N = Nv; C = yv; n0 = (bx - bq - bk) * BN;
    } else {
        w_fp4 = wg_fp4; w_sc = wg_sc; global_scale = gsg; N = Ng; C = yg; n0 = (bx - bq - bk - bv) * BN;
    }

    __shared__ __align__(16) __half sh_A[BM][BK + 8];
    __shared__ __align__(16) uint4 sh_W[BN_WARPS][8][8];
    __shared__ __align__(16) uint4 sh_S[BN_WARPS][8];

    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int group = lane >> 2;
    const int tid_g = lane & 3;
    const int quad_base = group << 2;
    const int ld_r = lane >> 3;
    const int ld_c = lane & 7;
    const int shift = tid_g * 8;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int n_blks = K >> 4;
    const int row_fp4_stride = K >> 1;
    const int total_a_u4 = (BM * BK) >> 3;

    for (int k0 = 0; k0 < K; k0 += BK) {
        for (int idx = threadIdx.x; idx < total_a_u4; idx += blockDim.x) {
            const int r = idx >> 5;
            const int c8 = (idx & 31) << 3;
            __half2* dst = reinterpret_cast<__half2*>(&sh_A[r][c8]);
            if (r < M && k0 + c8 < K) {
                const uint4 v = *reinterpret_cast<const uint4*>(A + (size_t)r * (size_t)K + (size_t)(k0 + c8));
                dst[0] = mg_bf16x2_u32_to_h2(v.x, kXScale);
                dst[1] = mg_bf16x2_u32_to_h2(v.y, kXScale);
                dst[2] = mg_bf16x2_u32_to_h2(v.z, kXScale);
                dst[3] = mg_bf16x2_u32_to_h2(v.w, kXScale);
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int rr = p * 4 + ld_r;
            const int gn = n0 + wid * 8 + rr;
            sh_W[wid][rr][ld_c] = (gn < N)
                ? mg_nt_load_u4(w_fp4 + (size_t)gn * (size_t)row_fp4_stride + (size_t)(k0 >> 1) + (size_t)ld_c * 16u)
                : make_uint4(0u, 0u, 0u, 0u);
        }
        if (lane < 8) {
            const int gn = n0 + wid * 8 + lane;
            sh_S[wid][lane] = (gn < N)
                ? __ldg(reinterpret_cast<const uint4*>(w_sc + (size_t)gn * (size_t)n_blks + (size_t)(k0 >> 4)))
                : make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        const uint4 wq0 = sh_W[wid][group][tid_g];
        const uint4 wq1 = sh_W[wid][group][tid_g + 4];
        const uint4 sq = sh_S[wid][group];
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const uint4 wq = (half == 0) ? wq0 : wq1;
            const uint32_t s_lo = (half == 0) ? sq.x : sq.z;
            const uint32_t s_hi = (half == 0) ? sq.y : sq.w;
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const int ko = half * 128 + ks * 16;
                uint32_t a[4];
                a[0] = *reinterpret_cast<const uint32_t*>(&sh_A[group][ko + tid_g * 2]);
                a[1] = *reinterpret_cast<const uint32_t*>(&sh_A[group + 8][ko + tid_g * 2]);
                a[2] = *reinterpret_cast<const uint32_t*>(&sh_A[group][ko + tid_g * 2 + 8]);
                a[3] = *reinterpret_cast<const uint32_t*>(&sh_A[group + 8][ko + tid_g * 2 + 8]);
                const int src_lane = quad_base | (ks >> 1);
                const uint32_t w_lo = __shfl_sync(0xFFFFFFFFu, (ks & 1) ? wq.z : wq.x, src_lane);
                const uint32_t w_hi = __shfl_sync(0xFFFFFFFFu, (ks & 1) ? wq.w : wq.y, src_lane);
                const uint8_t sc_u8 = (uint8_t)(((ks < 4) ? s_lo : s_hi) >> ((ks & 3) * 8));
                const __half2 sc2 = mg_e4m3_to_h2(sc_u8);
                const __half2 h0 = __hmul2(mg_e2m1x2_to_h2((w_lo >> shift) & 0xFFu), sc2);
                const __half2 h1 = __hmul2(mg_e2m1x2_to_h2((w_hi >> shift) & 0xFFu), sc2);
                uint32_t b[2];
                __builtin_memcpy(&b[0], &h0, 4);
                __builtin_memcpy(&b[1], &h1, 4);
                mg_mma_m16n8k16_f16(acc, a, b, acc);
            }
        }
        __syncthreads();
    }

    const float out_scale = global_scale * kInvXScale;
    const int gn0 = n0 + wid * 8 + tid_g * 2;
    if (group < M && gn0 + 1 < N) {
        *reinterpret_cast<uint32_t*>(C + (size_t)group * (size_t)N + (size_t)gn0) =
            mg_pack_bf16x2(acc[0] * out_scale, acc[1] * out_scale);
    } else if (group < M && gn0 < N) {
        C[(size_t)group * (size_t)N + (size_t)gn0] = mg_f2bf(acc[0] * out_scale);
    }
    if (group + 8 < M && gn0 + 1 < N) {
        *reinterpret_cast<uint32_t*>(C + (size_t)(group + 8) * (size_t)N + (size_t)gn0) =
            mg_pack_bf16x2(acc[2] * out_scale, acc[3] * out_scale);
    } else if (group + 8 < M && gn0 < N) {
        C[(size_t)(group + 8) * (size_t)N + (size_t)gn0] = mg_f2bf(acc[2] * out_scale);
    }
}

template <int BN_WARPS>
__global__ void mg_nvfp4_gate_up_swiglu_tc_coal256_kernel(
    const __nv_bfloat16* __restrict__ A,
    const uint8_t* __restrict__ wg_fp4, const uint8_t* __restrict__ wg_sc, float gsg,
    const uint8_t* __restrict__ wu_fp4, const uint8_t* __restrict__ wu_sc, float gsu,
    __nv_bfloat16* __restrict__ out,
    int M,
    int inter,
    int K) {
    constexpr int BM = 16;
    constexpr int BK = 256;
    constexpr int BN = BN_WARPS * 8;
    constexpr float kXScale = 0.0625f;
    constexpr float kInvXScale = 16.0f;

    __shared__ __align__(16) __half sh_A[BM][BK + 8];
    __shared__ __align__(16) uint4 sh_Wg[BN_WARPS][8][8];
    __shared__ __align__(16) uint4 sh_Wu[BN_WARPS][8][8];
    __shared__ __align__(16) uint4 sh_Sg[BN_WARPS][8];
    __shared__ __align__(16) uint4 sh_Su[BN_WARPS][8];

    const int n0 = blockIdx.x * BN;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int group = lane >> 2;
    const int tid_g = lane & 3;
    const int quad_base = group << 2;
    const int ld_r = lane >> 3;
    const int ld_c = lane & 7;
    const int shift = tid_g * 8;

    float acc_g[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc_u[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int n_blks = K >> 4;
    const int row_fp4_stride = K >> 1;
    const int total_a_u4 = (BM * BK) >> 3;

    for (int k0 = 0; k0 < K; k0 += BK) {
        for (int idx = threadIdx.x; idx < total_a_u4; idx += blockDim.x) {
            const int r = idx >> 5;
            const int c8 = (idx & 31) << 3;
            __half2* dst = reinterpret_cast<__half2*>(&sh_A[r][c8]);
            if (r < M && k0 + c8 < K) {
                const uint4 v = *reinterpret_cast<const uint4*>(A + (size_t)r * (size_t)K + (size_t)(k0 + c8));
                dst[0] = mg_bf16x2_u32_to_h2(v.x, kXScale);
                dst[1] = mg_bf16x2_u32_to_h2(v.y, kXScale);
                dst[2] = mg_bf16x2_u32_to_h2(v.z, kXScale);
                dst[3] = mg_bf16x2_u32_to_h2(v.w, kXScale);
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int rr = p * 4 + ld_r;
            const int gn = n0 + wid * 8 + rr;
            const size_t woff = (size_t)gn * (size_t)row_fp4_stride + (size_t)(k0 >> 1) + (size_t)ld_c * 16u;
            sh_Wg[wid][rr][ld_c] = (gn < inter) ? mg_nt_load_u4(wg_fp4 + woff) : make_uint4(0u, 0u, 0u, 0u);
            sh_Wu[wid][rr][ld_c] = (gn < inter) ? mg_nt_load_u4(wu_fp4 + woff) : make_uint4(0u, 0u, 0u, 0u);
        }
        if (lane < 8) {
            const int gn = n0 + wid * 8 + lane;
            const size_t soff = (size_t)gn * (size_t)n_blks + (size_t)(k0 >> 4);
            sh_Sg[wid][lane] = (gn < inter) ? __ldg(reinterpret_cast<const uint4*>(wg_sc + soff)) : make_uint4(0u, 0u, 0u, 0u);
            sh_Su[wid][lane] = (gn < inter) ? __ldg(reinterpret_cast<const uint4*>(wu_sc + soff)) : make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        const uint4 wqg0 = sh_Wg[wid][group][tid_g];
        const uint4 wqg1 = sh_Wg[wid][group][tid_g + 4];
        const uint4 wqu0 = sh_Wu[wid][group][tid_g];
        const uint4 wqu1 = sh_Wu[wid][group][tid_g + 4];
        const uint4 sqg = sh_Sg[wid][group];
        const uint4 squ = sh_Su[wid][group];
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const uint4 wqg = (half == 0) ? wqg0 : wqg1;
            const uint4 wqu = (half == 0) ? wqu0 : wqu1;
            const uint32_t sg_lo = (half == 0) ? sqg.x : sqg.z;
            const uint32_t sg_hi = (half == 0) ? sqg.y : sqg.w;
            const uint32_t su_lo = (half == 0) ? squ.x : squ.z;
            const uint32_t su_hi = (half == 0) ? squ.y : squ.w;
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const int ko = half * 128 + ks * 16;
                uint32_t a[4];
                a[0] = *reinterpret_cast<const uint32_t*>(&sh_A[group][ko + tid_g * 2]);
                a[1] = *reinterpret_cast<const uint32_t*>(&sh_A[group + 8][ko + tid_g * 2]);
                a[2] = *reinterpret_cast<const uint32_t*>(&sh_A[group][ko + tid_g * 2 + 8]);
                a[3] = *reinterpret_cast<const uint32_t*>(&sh_A[group + 8][ko + tid_g * 2 + 8]);
                const int src_lane = quad_base | (ks >> 1);
                const int sc_shift = (ks & 3) * 8;

                const uint32_t wg_lo = __shfl_sync(0xFFFFFFFFu, (ks & 1) ? wqg.z : wqg.x, src_lane);
                const uint32_t wg_hi = __shfl_sync(0xFFFFFFFFu, (ks & 1) ? wqg.w : wqg.y, src_lane);
                const __half2 sg2 = mg_e4m3_to_h2((uint8_t)(((ks < 4) ? sg_lo : sg_hi) >> sc_shift));
                const __half2 hg0 = __hmul2(mg_e2m1x2_to_h2((wg_lo >> shift) & 0xFFu), sg2);
                const __half2 hg1 = __hmul2(mg_e2m1x2_to_h2((wg_hi >> shift) & 0xFFu), sg2);
                uint32_t bg[2];
                __builtin_memcpy(&bg[0], &hg0, 4);
                __builtin_memcpy(&bg[1], &hg1, 4);
                mg_mma_m16n8k16_f16(acc_g, a, bg, acc_g);

                const uint32_t wu_lo = __shfl_sync(0xFFFFFFFFu, (ks & 1) ? wqu.z : wqu.x, src_lane);
                const uint32_t wu_hi = __shfl_sync(0xFFFFFFFFu, (ks & 1) ? wqu.w : wqu.y, src_lane);
                const __half2 su2 = mg_e4m3_to_h2((uint8_t)(((ks < 4) ? su_lo : su_hi) >> sc_shift));
                const __half2 hu0 = __hmul2(mg_e2m1x2_to_h2((wu_lo >> shift) & 0xFFu), su2);
                const __half2 hu1 = __hmul2(mg_e2m1x2_to_h2((wu_hi >> shift) & 0xFFu), su2);
                uint32_t bu[2];
                __builtin_memcpy(&bu[0], &hu0, 4);
                __builtin_memcpy(&bu[1], &hu1, 4);
                mg_mma_m16n8k16_f16(acc_u, a, bu, acc_u);
            }
        }
        __syncthreads();
    }

    const float gsg_s = gsg * kInvXScale;
    const float gsu_s = gsu * kInvXScale;
    auto swiglu_f = [&](float g_raw, float u_raw) -> float {
        const float g = g_raw * gsg_s;
        return (g / (1.0f + expf(-g))) * (u_raw * gsu_s);
    };

    const int gn0 = n0 + wid * 8 + tid_g * 2;
    if (group < M && gn0 + 1 < inter) {
        *reinterpret_cast<uint32_t*>(out + (size_t)group * (size_t)inter + (size_t)gn0) =
            mg_pack_bf16x2(swiglu_f(acc_g[0], acc_u[0]), swiglu_f(acc_g[1], acc_u[1]));
    } else if (group < M && gn0 < inter) {
        out[(size_t)group * (size_t)inter + (size_t)gn0] = mg_f2bf(swiglu_f(acc_g[0], acc_u[0]));
    }
    if (group + 8 < M && gn0 + 1 < inter) {
        *reinterpret_cast<uint32_t*>(out + (size_t)(group + 8) * (size_t)inter + (size_t)gn0) =
            mg_pack_bf16x2(swiglu_f(acc_g[2], acc_u[2]), swiglu_f(acc_g[3], acc_u[3]));
    } else if (group + 8 < M && gn0 < inter) {
        out[(size_t)(group + 8) * (size_t)inter + (size_t)gn0] = mg_f2bf(swiglu_f(acc_g[2], acc_u[2]));
    }
}

template <int BN_WARPS>
__global__ void mg_nvfp4_lm_head_softcap_tc_coal256_kernel(
    const __nv_bfloat16* __restrict__ A,
    const uint8_t* __restrict__ w_fp4,
    const uint8_t* __restrict__ w_sc,
    float global_scale,
    float output_multiplier,
    float softcap,
    float* __restrict__ logits_out,
    int M,
    int V,
    int K) {
    constexpr int BM = 16;
    constexpr int BK = 256;
    constexpr int BN = BN_WARPS * 8;
    constexpr float kXScale = 0.0625f;
    constexpr float kInvXScale = 16.0f;

    __shared__ __align__(16) __half sh_A[BM][BK + 8];
    __shared__ __align__(16) uint4 sh_W[BN_WARPS][8][8];
    __shared__ __align__(16) uint4 sh_S[BN_WARPS][8];

    const int m0 = blockIdx.y * BM;
    const int n0 = blockIdx.x * BN;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int group = lane >> 2;
    const int tid_g = lane & 3;
    const int quad_base = group << 2;
    const int ld_r = lane >> 3;
    const int ld_c = lane & 7;
    const int shift = tid_g * 8;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int n_blks = K >> 4;
    const int row_fp4_stride = K >> 1;
    const int total_a_u4 = (BM * BK) >> 3;

    for (int k0 = 0; k0 < K; k0 += BK) {
        for (int idx = threadIdx.x; idx < total_a_u4; idx += blockDim.x) {
            const int r = idx >> 5;
            const int c8 = (idx & 31) << 3;
            __half2* dst = reinterpret_cast<__half2*>(&sh_A[r][c8]);
            const int gm = m0 + r;
            if (gm < M && k0 + c8 < K) {
                const uint4 v = *reinterpret_cast<const uint4*>(A + (size_t)gm * (size_t)K + (size_t)(k0 + c8));
                dst[0] = mg_bf16x2_u32_to_h2(v.x, kXScale);
                dst[1] = mg_bf16x2_u32_to_h2(v.y, kXScale);
                dst[2] = mg_bf16x2_u32_to_h2(v.z, kXScale);
                dst[3] = mg_bf16x2_u32_to_h2(v.w, kXScale);
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int rr = p * 4 + ld_r;
            const int gn = n0 + wid * 8 + rr;
            sh_W[wid][rr][ld_c] = (gn < V)
                ? mg_nt_load_u4(w_fp4 + (size_t)gn * (size_t)row_fp4_stride + (size_t)(k0 >> 1) + (size_t)ld_c * 16u)
                : make_uint4(0u, 0u, 0u, 0u);
        }
        if (lane < 8) {
            const int gn = n0 + wid * 8 + lane;
            sh_S[wid][lane] = (gn < V)
                ? __ldg(reinterpret_cast<const uint4*>(w_sc + (size_t)gn * (size_t)n_blks + (size_t)(k0 >> 4)))
                : make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        const uint4 wq0 = sh_W[wid][group][tid_g];
        const uint4 wq1 = sh_W[wid][group][tid_g + 4];
        const uint4 sq = sh_S[wid][group];
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const uint4 wq = (half == 0) ? wq0 : wq1;
            const uint32_t s_lo = (half == 0) ? sq.x : sq.z;
            const uint32_t s_hi = (half == 0) ? sq.y : sq.w;
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const int ko = half * 128 + ks * 16;
                uint32_t a[4];
                a[0] = *reinterpret_cast<const uint32_t*>(&sh_A[group][ko + tid_g * 2]);
                a[1] = *reinterpret_cast<const uint32_t*>(&sh_A[group + 8][ko + tid_g * 2]);
                a[2] = *reinterpret_cast<const uint32_t*>(&sh_A[group][ko + tid_g * 2 + 8]);
                a[3] = *reinterpret_cast<const uint32_t*>(&sh_A[group + 8][ko + tid_g * 2 + 8]);
                const int src_lane = quad_base | (ks >> 1);
                const uint32_t w_lo = __shfl_sync(0xFFFFFFFFu, (ks & 1) ? wq.z : wq.x, src_lane);
                const uint32_t w_hi = __shfl_sync(0xFFFFFFFFu, (ks & 1) ? wq.w : wq.y, src_lane);
                const uint8_t sc_u8 = (uint8_t)(((ks < 4) ? s_lo : s_hi) >> ((ks & 3) * 8));
                const __half2 sc2 = mg_e4m3_to_h2(sc_u8);
                const __half2 h0 = __hmul2(mg_e2m1x2_to_h2((w_lo >> shift) & 0xFFu), sc2);
                const __half2 h1 = __hmul2(mg_e2m1x2_to_h2((w_hi >> shift) & 0xFFu), sc2);
                uint32_t b[2];
                __builtin_memcpy(&b[0], &h0, 4);
                __builtin_memcpy(&b[1], &h1, 4);
                mg_mma_m16n8k16_f16(acc, a, b, acc);
            }
        }
        __syncthreads();
    }

    const float out_scale = global_scale * kInvXScale;
    auto finish = [&](float s) -> float {
        float val = s * out_scale;
        if (softcap > 0.0f) {
            val = softcap * tanhf(val * (output_multiplier / softcap));
        } else if (output_multiplier != 1.0f) {
            val *= output_multiplier;
        }
        return val;
    };

    const int gm0 = m0 + group;
    const int gm1 = m0 + group + 8;
    const int gn0 = n0 + wid * 8 + tid_g * 2;
    if (gm0 < M) {
        if (gn0 < V) logits_out[(size_t)gm0 * (size_t)V + (size_t)gn0] = finish(acc[0]);
        if (gn0 + 1 < V) logits_out[(size_t)gm0 * (size_t)V + (size_t)(gn0 + 1)] = finish(acc[1]);
    }
    if (gm1 < M) {
        if (gn0 < V) logits_out[(size_t)gm1 * (size_t)V + (size_t)gn0] = finish(acc[2]);
        if (gn0 + 1 < V) logits_out[(size_t)gm1 * (size_t)V + (size_t)(gn0 + 1)] = finish(acc[3]);
    }
}

__global__ void mg_dequant_nvfp4_to_bf16_kernel(
    const uint8_t* __restrict__ w_fp4,
    const uint8_t* __restrict__ w_sc,
    float global_scale,
    __nv_bfloat16* __restrict__ dst_bf16,
    int64_t total_pairs) {
    const int64_t p = (int64_t)blockIdx.x * (int64_t)blockDim.x + (int64_t)threadIdx.x;
    if (p >= total_pairs) return;
    const uint4 w16 = mg_nt_load_u4(w_fp4 + (size_t)p * 16u);
    const uint16_t sp = mg_nt_load_u16(w_sc + (size_t)p * 2u);
    float v0[16], v1[16];
    mg_unpack16_e2m1_scaled(w16.x, w16.y, mg_e4m3((uint8_t)(sp & 0xFFu)) * global_scale, v0);
    mg_unpack16_e2m1_scaled(w16.z, w16.w, mg_e4m3((uint8_t)(sp >> 8)) * global_scale, v1);

    uint4* out_u4 = reinterpret_cast<uint4*>(dst_bf16 + (size_t)p * 32u);
    out_u4[0] = make_uint4(mg_pack_bf16x2(v0[0], v0[1]), mg_pack_bf16x2(v0[2], v0[3]),
                           mg_pack_bf16x2(v0[4], v0[5]), mg_pack_bf16x2(v0[6], v0[7]));
    out_u4[1] = make_uint4(mg_pack_bf16x2(v0[8], v0[9]), mg_pack_bf16x2(v0[10], v0[11]),
                           mg_pack_bf16x2(v0[12], v0[13]), mg_pack_bf16x2(v0[14], v0[15]));
    out_u4[2] = make_uint4(mg_pack_bf16x2(v1[0], v1[1]), mg_pack_bf16x2(v1[2], v1[3]),
                           mg_pack_bf16x2(v1[4], v1[5]), mg_pack_bf16x2(v1[6], v1[7]));
    out_u4[3] = make_uint4(mg_pack_bf16x2(v1[8], v1[9]), mg_pack_bf16x2(v1[10], v1[11]),
                           mg_pack_bf16x2(v1[12], v1[13]), mg_pack_bf16x2(v1[14], v1[15]));
}

__global__ void mg_argmax_f32_kernel(
    const float* __restrict__ logits,
    int B,
    int V,
    int32_t* __restrict__ d_out_ids) {
    const int b = blockIdx.x;
    if (b >= B) return;
    const float* row = logits + (size_t)b * (size_t)V;
    float best_v = -FLT_MAX;
    int32_t best_i = 0;
    for (int i = threadIdx.x; i < V; i += blockDim.x) {
        const float v = row[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    __shared__ float sm_v[256];
    __shared__ int32_t sm_i[256];
    sm_v[threadIdx.x] = best_v;
    sm_i[threadIdx.x] = best_i;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            if (sm_v[threadIdx.x + s] > sm_v[threadIdx.x] ||
                (sm_v[threadIdx.x + s] == sm_v[threadIdx.x] && sm_i[threadIdx.x + s] < sm_i[threadIdx.x])) {
                sm_v[threadIdx.x] = sm_v[threadIdx.x + s];
                sm_i[threadIdx.x] = sm_i[threadIdx.x + s];
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) d_out_ids[b] = sm_i[0];
}

__global__ void mg_gather_kv_ptrs_kernel(
    const int32_t* __restrict__ d_batch_slots,
    __nv_bfloat16* const* __restrict__ d_slot_k_ptrs,
    __nv_bfloat16* const* __restrict__ d_slot_v_ptrs,
    __nv_bfloat16** __restrict__ d_batch_k_ptrs,
    __nv_bfloat16** __restrict__ d_batch_v_ptrs,
    int B,
    int layer_begin,
    int layer_end,
    int num_layers) {
    const int n_layers = layer_end - layer_begin + 1;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_layers * B) return;
    const int l = layer_begin + (idx / B);
    const int b = idx % B;
    const int sid = d_batch_slots[b];
    const size_t src = (size_t)sid * (size_t)num_layers + (size_t)l;
    const size_t dst = (size_t)l * (size_t)B + (size_t)b;
    d_batch_k_ptrs[dst] = d_slot_k_ptrs[src];
    d_batch_v_ptrs[dst] = d_slot_v_ptrs[src];
}

__device__ __forceinline__ float mg_sample_adj_logit(
    const float* __restrict__ row,
    int i,
    const MgSampleRowParams& p,
    const int32_t* __restrict__ dry_toks,
    const float* __restrict__ dry_vals) {
    float v = row[i];
    if (p.bias_tok >= 0 && i == p.bias_tok && p.bias_val != 0.0f) {
        v += p.bias_val;
    }
    if (p.dry_count > 0) {
        const int end = p.dry_offset + p.dry_count;
        for (int j = p.dry_offset; j < end; ++j) {
            if (dry_toks[j] == i) {
                v -= dry_vals[j];
                break;
            }
        }
    }
    return v;
}

__global__ void mg_sample_f32_batch_kernel(
    const float* __restrict__ logits,
    int B,
    int V,
    const MgSampleRowParams* __restrict__ d_params,
    const int32_t* __restrict__ d_dry_toks,
    const float* __restrict__ d_dry_vals,
    int32_t* __restrict__ d_out_ids) {
    constexpr int kBlock = 256;
    constexpr int kMaxCand = 1024;
    const int b = blockIdx.x;
    if (b >= B) return;
    const int tid = threadIdx.x;
    const MgSampleRowParams p = d_params[b];
    const float* row = logits + (size_t)b * (size_t)V;

    __shared__ float sm_v[kBlock];
    __shared__ int32_t sm_i[kBlock];
    __shared__ double sm_d[kBlock];
    __shared__ double sm_cand_w[kMaxCand];
    __shared__ int32_t sm_cand_id[kMaxCand];
    __shared__ int32_t sm_count;
    __shared__ int32_t sm_picked;

    // Pass 1: exact max logit & argmax with lowest-index tie break.
    float best_v = -FLT_MAX;
    int32_t best_i = 0;
    for (int i = tid; i < V; i += kBlock) {
        const float v = mg_sample_adj_logit(row, i, p, d_dry_toks, d_dry_vals);
        if (v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
        }
    }
    sm_v[tid] = best_v;
    sm_i[tid] = best_i;
    __syncthreads();
    for (int s = kBlock >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            const float ov = sm_v[tid + s];
            const int32_t oi = sm_i[tid + s];
            if (ov > sm_v[tid] || (ov == sm_v[tid] && oi < sm_i[tid])) {
                sm_v[tid] = ov;
                sm_i[tid] = oi;
            }
        }
        __syncthreads();
    }
    const float max_l = sm_v[0];
    const int32_t argmax_i = sm_i[0];
    if (p.temp <= 0.0f) {
        if (tid == 0) d_out_ids[b] = argmax_i;
        return;
    }

    const double inv_t = (double)(1.0f / p.temp);
    const double clamped_min_p = (p.min_p > 0.0f) ? fmin(1.0, (double)p.min_p) : 0.0;
    const bool no_sort_path = (p.top_k <= 0 && p.top_p >= 1.0f);

    if (no_sort_path) {
        // Fast exact path: no sorting required (temp > 0, top_k == 0, top_p >= 1.0, optional min_p).
        // Because max_w = exp(0) == 1.0, min_p threshold is exact: w >= clamped_min_p.
        double local_sum = 0.0;
        for (int i = tid; i < V; i += kBlock) {
            const float v = mg_sample_adj_logit(row, i, p, d_dry_toks, d_dry_vals);
            const double w = exp((double)(v - max_l) * inv_t);
            if (w >= clamped_min_p) local_sum += w;
        }
        sm_d[tid] = local_sum;
        __syncthreads();
        for (int s = kBlock >> 1; s > 0; s >>= 1) {
            if (tid < s) sm_d[tid] += sm_d[tid + s];
            __syncthreads();
        }
        const double total_sum = sm_d[0];
        if (total_sum <= 0.0) {
            if (tid == 0) d_out_ids[b] = argmax_i;
            return;
        }
        const double target = p.uniform_u * total_sum;
        if (tid == 0) sm_picked = -1;
        __syncthreads();
        double prefix_base = 0.0;
        for (int base = 0; base < V; base += kBlock) {
            const int i = base + tid;
            double w = 0.0;
            if (i < V) {
                const float v = mg_sample_adj_logit(row, i, p, d_dry_toks, d_dry_vals);
                const double cand = exp((double)(v - max_l) * inv_t);
                if (cand >= clamped_min_p) w = cand;
            }
            sm_d[tid] = w;
            __syncthreads();
            if (tid == 0) {
                double run = prefix_base;
                for (int k = 0; k < kBlock && (base + k) < V; ++k) {
                    const double wk = sm_d[k];
                    if (wk > 0.0) {
                        run += wk;
                        if (target < run) {
                            sm_picked = base + k;
                            break;
                        }
                    }
                }
                sm_d[0] = run;
            }
            __syncthreads();
            if (sm_picked >= 0) {
                if (tid == 0) d_out_ids[b] = sm_picked;
                return;
            }
            prefix_base = sm_d[0];
        }
        if (tid == 0) d_out_ids[b] = argmax_i;
        return;
    }

    // Exact top_k / min_p / top_p path using shared-memory candidate buffer (up to kMaxCand = 1024).
    // Any ultra-flat row exceeding kMaxCand returns -1 so the host runs exact CPU fallback for ONLY that row.
    const double collect_thresh = (p.min_p > 0.0f) ? clamped_min_p : 1e-4;
    if (tid == 0) sm_count = 0;
    __syncthreads();

    double local_sum = 0.0;
    for (int i = tid; i < V; i += kBlock) {
        const float v = mg_sample_adj_logit(row, i, p, d_dry_toks, d_dry_vals);
        const double w = exp((double)(v - max_l) * inv_t);
        if (p.top_k > 0 || w >= clamped_min_p) {
            local_sum += w;
        }
        if (w >= collect_thresh) {
            const int pos = atomicAdd(&sm_count, 1);
            if (pos < kMaxCand) {
                sm_cand_w[pos] = w;
                sm_cand_id[pos] = i;
            }
        }
    }
    sm_d[tid] = local_sum;
    __syncthreads();
    for (int s = kBlock >> 1; s > 0; s >>= 1) {
        if (tid < s) sm_d[tid] += sm_d[tid + s];
        __syncthreads();
    }
    const double total_sum = sm_d[0];
    const int n_cand = sm_count;
    if (n_cand == 0 || total_sum <= 0.0) {
        if (tid == 0) d_out_ids[b] = argmax_i;
        return;
    }
    // When min_p > 0, collect_thresh == clamped_min_p == min_p * max_w (since max_w == 1.0),
    // so every token that can survive top_k + min_p has already been collected even if n_cand < top_k.
    // Without nucleus sorting the CPU may retain token-ID order. The min-p
    // prefilter can change whether partial_sort ran, so defer ambiguous rows.
    const bool preserve_cpu_order = p.top_p >= 1.0f && (p.top_k <= 0 || n_cand <= p.top_k);
    if (preserve_cpu_order || n_cand > kMaxCand || (p.top_k > 0 && p.min_p <= 0.0f && n_cand < p.top_k && n_cand < V)) {
        if (tid == 0) d_out_ids[b] = -1;
        return;
    }

    // Pad to next power of 2 <= kMaxCand and run parallel bitonic sort descending by (w, -id).
    int n_pow2 = 1;
    while (n_pow2 < n_cand) n_pow2 <<= 1;
    for (int i = n_cand + tid; i < n_pow2; i += kBlock) {
        sm_cand_w[i] = -1.0f;
        sm_cand_id[i] = INT_MAX;
    }
    __syncthreads();

    for (int k = 2; k <= n_pow2; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = tid; i < n_pow2; i += kBlock) {
                const int ixj = i ^ j;
                if (ixj > i) {
                    const bool desc = ((i & k) == 0);
                    const double wi = sm_cand_w[i];
                    const double wj = sm_cand_w[ixj];
                    const int32_t idi = sm_cand_id[i];
                    const int32_t idj = sm_cand_id[ixj];
                    const bool i_before_j = (wi > wj) || (wi == wj && idi < idj);
                    const bool swap = desc ? (!i_before_j) : i_before_j;
                    if (swap) {
                        sm_cand_w[i] = wj;
                        sm_cand_id[i] = idj;
                        sm_cand_w[ixj] = wi;
                        sm_cand_id[ixj] = idi;
                    }
                }
            }
            __syncthreads();
        }
    }

    if (tid == 0) {
        int n = n_cand;
        if (p.top_k > 0 && p.top_k < n) n = p.top_k;
        if (p.min_p > 0.0f && n > 1) {
            const double thresh = clamped_min_p * (double)sm_cand_w[0];
            int keep = 1;
            while (keep < n && (double)sm_cand_w[keep] >= thresh) ++keep;
            n = keep;
        }
        double kept_sum = 0.0;
        for (int i = 0; i < n; ++i) kept_sum += (double)sm_cand_w[i];
        if (kept_sum <= 0.0) {
            d_out_ids[b] = argmax_i;
            return;
        }
        if (p.top_p < 1.0f) {
            const double denom = (p.top_k > 0 || p.min_p > 0.0f) ? kept_sum : total_sum;
            if (p.top_k <= 0 && p.min_p <= 0.0f && kept_sum < (double)p.top_p * denom) {
                // Nucleus extends beyond collect_thresh: exact host fallback for this row.
                d_out_ids[b] = -1;
                return;
            }
            int cut = 1;
            if (p.top_p > 0.0f) {
                double cum = 0.0;
                cut = n;
                for (int i = 0; i < n; ++i) {
                    cum += (double)sm_cand_w[i] / denom;
                    if (cum >= (double)p.top_p) {
                        cut = i + 1;
                        break;
                    }
                }
            }
            n = cut;
            kept_sum = 0.0;
            for (int i = 0; i < n; ++i) kept_sum += (double)sm_cand_w[i];
        }
        const double target = p.uniform_u * kept_sum;
        double acc = 0.0;
        int32_t out_tok = sm_cand_id[n - 1];
        for (int i = 0; i < n; ++i) {
            acc += (double)sm_cand_w[i];
            if (target < acc) {
                out_tok = sm_cand_id[i];
                break;
            }
        }
        d_out_ids[b] = out_tok;
    }
}

}

void launch_mg_embed_norm_nvfp4(
    const int32_t* d_tokens,
    const uint8_t* w_fp4,
    const uint8_t* w_sc,
    float global_scale,
    __nv_bfloat16* out,
    int T,
    int D,
    int vocab_size,
    float eps,
    cudaStream_t stream) {
    if (T <= 0 || D <= 0) return;
    mg_embed_norm_nvfp4_kernel<<<dim3(T), dim3(256), 0, stream>>>(
        d_tokens, w_fp4, w_sc, global_scale, out, T, D, vocab_size, eps);
}

void launch_mg_rmsnorm(
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    __nv_bfloat16* out,
    int rows,
    int D,
    float eps,
    bool centered,
    cudaStream_t stream) {
    if (rows <= 0 || D <= 0) return;
    mg_rmsnorm_kernel<<<dim3(rows), dim3(256), 0, stream>>>(
        x, w, out, rows, D, eps, centered);
}

void launch_mg_centered_rmsnorm_residual_add(
    const __nv_bfloat16* sub_out,
    const __nv_bfloat16* w,
    __nv_bfloat16* residual,
    int rows,
    int D,
    float eps,
    cudaStream_t stream) {
    if (rows <= 0 || D <= 0) return;
    mg_centered_rmsnorm_residual_add_kernel<<<dim3(rows), dim3(256), 0, stream>>>(
        sub_out, w, residual, rows, D, eps);
}

void launch_mg_post_norm_res_pre_norm(
    const __nv_bfloat16* sub_out,
    const __nv_bfloat16* post_w,
    __nv_bfloat16* residual,
    const __nv_bfloat16* next_w,
    __nv_bfloat16* next_norm_out,
    int rows,
    int D,
    float post_eps,
    float next_eps,
    bool next_centered,
    cudaStream_t stream) {
    if (rows <= 0 || D <= 0) return;
    mg_post_norm_res_pre_norm_kernel<<<dim3(rows), dim3(256), 0, stream>>>(
        sub_out, post_w, residual, next_w, next_norm_out, rows, D, post_eps, next_eps, next_centered);
}

void launch_mg_nvfp4_gemv(
    const __nv_bfloat16* x,
    const uint8_t* w_fp4,
    const uint8_t* w_sc,
    float global_scale,
    __nv_bfloat16* y,
    int M,
    int N,
    int K,
    cudaStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    if (M == 1) {
        if (K <= 20480 && (K & 31) == 0) {
            const int warps_per_block = 8;
            const int threads = warps_per_block * 32;
            const int rows_per_block = warps_per_block * 4;
            dim3 grid((N + rows_per_block - 1) / rows_per_block);
            const size_t shmem = (size_t)K * sizeof(__half);
            mg_nvfp4_gemv_t1_smem_nr4_kernel<<<grid, dim3(threads), shmem, stream>>>(
                x, w_fp4, w_sc, global_scale, y, N, K);
            return;
        }
        const int warps_per_block = 4;
        const int threads = warps_per_block * 32;
        const int rows_per_block = warps_per_block * 2;
        dim3 grid((N + rows_per_block - 1) / rows_per_block);
        mg_nvfp4_gemv_t1_nr2_kernel<<<grid, dim3(threads), 0, stream>>>(
            x, w_fp4, w_sc, global_scale, y, N, K);
        return;
    }
    if (M <= 16 && (K & 127) == 0) {
        launch_mg_nvfp4_bf16_tc_gemm(x, w_fp4, w_sc, global_scale, y, M, N, K, stream);
        return;
    }
    const int warps_per_block = 4;
    const int threads = warps_per_block * 32;
    dim3 grid((N + warps_per_block - 1) / warps_per_block);
    if (M <= 2) {
        mg_nvfp4_gemv_multi_m_kernel<2><<<grid, dim3(threads), 0, stream>>>(x, w_fp4, w_sc, global_scale, y, M, N, K);
    } else if (M <= 4) {
        mg_nvfp4_gemv_multi_m_kernel<4><<<grid, dim3(threads), 0, stream>>>(x, w_fp4, w_sc, global_scale, y, M, N, K);
    } else if (M <= 8) {
        mg_nvfp4_gemv_multi_m_kernel<8><<<grid, dim3(threads), 0, stream>>>(x, w_fp4, w_sc, global_scale, y, M, N, K);
    } else if (M <= 16) {
        mg_nvfp4_gemv_multi_m_kernel<16><<<grid, dim3(threads), 0, stream>>>(x, w_fp4, w_sc, global_scale, y, M, N, K);
    } else {
        for (int m = 0; m < M; m += 16) {
            const int cur = (m + 16 <= M) ? 16 : (M - m);
            launch_mg_nvfp4_gemv(x + (size_t)m * (size_t)K, w_fp4, w_sc, global_scale,
                                 y + (size_t)m * (size_t)N, cur, N, K, stream);
        }
    }
}

void launch_mg_nvfp4_gemv_qkvg(
    const __nv_bfloat16* x,
    const uint8_t* wq_fp4, const uint8_t* wq_sc, float gsq, int Nq, __nv_bfloat16* yq,
    const uint8_t* wk_fp4, const uint8_t* wk_sc, float gsk, int Nk, __nv_bfloat16* yk,
    const uint8_t* wv_fp4, const uint8_t* wv_sc, float gsv, int Nv, __nv_bfloat16* yv,
    const uint8_t* wg_fp4, const uint8_t* wg_sc, float gsg, int Ng, __nv_bfloat16* yg,
    int M,
    int K,
    cudaStream_t stream) {
    const int total_N = Nq + Nk + Nv + Ng;
    if (M <= 0 || total_N <= 0 || K <= 0) return;
    if (M == 1 && K <= 20480 && (K & 31) == 0) {
        const int warps_per_block = 8;
        const int threads = warps_per_block * 32;
        const int rows_per_block = warps_per_block * 4;
        dim3 grid((total_N + rows_per_block - 1) / rows_per_block);
        const size_t shmem = (size_t)K * sizeof(__half);
        mg_nvfp4_gemv_qkvg_t1_nr2_kernel<<<grid, dim3(threads), shmem, stream>>>(
            x, wq_fp4, wq_sc, gsq, Nq, yq,
            wk_fp4, wk_sc, gsk, Nk, yk,
            wv_fp4, wv_sc, gsv, Nv, yv,
            wg_fp4, wg_sc, gsg, Ng, yg, K);
        return;
    }
    if (M >= 2 && M <= 16 && (K & 255) == 0) {
        constexpr int BN_WARPS = 6;
        constexpr int BN = BN_WARPS * 8;
        const int bq = (Nq + BN - 1) / BN;
        const int bk = (Nk + BN - 1) / BN;
        const int bv = (Nv + BN - 1) / BN;
        const int bg = (Ng + BN - 1) / BN;
        dim3 grid(bq + bk + bv + bg);
        mg_nvfp4_qkvg_tc_coal256_kernel<BN_WARPS><<<grid, dim3(BN_WARPS * 32), 0, stream>>>(
            x, wq_fp4, wq_sc, gsq, Nq, yq,
            wk_fp4, wk_sc, gsk, Nk, yk,
            wv_fp4, wv_sc, gsv, Nv, yv,
            wg_fp4, wg_sc, gsg, Ng, yg,
            bq, bk, bv, M, K);
        return;
    }
    if (M >= 2 && M <= 16 && (K & 127) == 0) {
        constexpr int BN = 32;
        const int bq = (Nq + BN - 1) / BN;
        const int bk = (Nk + BN - 1) / BN;
        const int bv = (Nv + BN - 1) / BN;
        const int bg = (Ng + BN - 1) / BN;
        dim3 grid(bq + bk + bv + bg);
        mg_nvfp4_qkvg_tc_gemm_kernel<<<grid, dim3(128), 0, stream>>>(
            x, wq_fp4, wq_sc, gsq, Nq, yq,
            wk_fp4, wk_sc, gsk, Nk, yk,
            wv_fp4, wv_sc, gsv, Nv, yv,
            wg_fp4, wg_sc, gsg, Ng, yg,
            bq, bk, bv, M, K);
        return;
    }
    const int warps_per_block = 4;
    const int threads = warps_per_block * 32;
    dim3 grid((total_N + warps_per_block - 1) / warps_per_block);
    auto run_multi = [&](auto tag) {
        constexpr int BM = decltype(tag)::value;
        mg_nvfp4_gemv_qkvg_multi_m_kernel<BM><<<grid, dim3(threads), 0, stream>>>(
            x, wq_fp4, wq_sc, gsq, Nq, yq,
            wk_fp4, wk_sc, gsk, Nk, yk,
            wv_fp4, wv_sc, gsv, Nv, yv,
            wg_fp4, wg_sc, gsg, Ng, yg, M, K);
    };
    if (M <= 2) {
        run_multi(std::integral_constant<int, 2>{});
    } else if (M <= 4) {
        run_multi(std::integral_constant<int, 4>{});
    } else if (M <= 8) {
        run_multi(std::integral_constant<int, 8>{});
    } else if (M <= 16) {
        run_multi(std::integral_constant<int, 16>{});
    } else {
        for (int m = 0; m < M; m += 16) {
            const int cur = (m + 16 <= M) ? 16 : (M - m);
            launch_mg_nvfp4_gemv_qkvg(
                x + (size_t)m * (size_t)K,
                wq_fp4, wq_sc, gsq, Nq, yq + (size_t)m * (size_t)Nq,
                wk_fp4, wk_sc, gsk, Nk, yk + (size_t)m * (size_t)Nk,
                wv_fp4, wv_sc, gsv, Nv, yv + (size_t)m * (size_t)Nv,
                wg_fp4, wg_sc, gsg, Ng, yg + (size_t)m * (size_t)Ng,
                cur, K, stream);
        }
    }
}

void launch_mg_nvfp4_gate_up_swiglu(
    const __nv_bfloat16* x,
    const uint8_t* wg_fp4, const uint8_t* wg_sc, float gsg,
    const uint8_t* wu_fp4, const uint8_t* wu_sc, float gsu,
    __nv_bfloat16* out,
    int M,
    int inter,
    int K,
    cudaStream_t stream) {
    if (M <= 0 || inter <= 0 || K <= 0) return;
    if (M == 1 && K <= 20480 && (K & 31) == 0) {
        const int warps_per_block = 8;
        const int threads = warps_per_block * 32;
        const int rows_per_block = warps_per_block * 2;
        dim3 grid((inter + rows_per_block - 1) / rows_per_block);
        const size_t shmem = (size_t)K * sizeof(__half);
        mg_nvfp4_gate_up_swiglu_t1_kernel<<<grid, dim3(threads), shmem, stream>>>(
            x, wg_fp4, wg_sc, gsg, wu_fp4, wu_sc, gsu, out, inter, K);
        return;
    }
    if (M >= 2 && M <= 16 && (K & 255) == 0) {
        constexpr int BN_WARPS = 4;
        constexpr int BN = BN_WARPS * 8;
        dim3 grid((inter + BN - 1) / BN);
        mg_nvfp4_gate_up_swiglu_tc_coal256_kernel<BN_WARPS><<<grid, dim3(BN_WARPS * 32), 0, stream>>>(
            x, wg_fp4, wg_sc, gsg, wu_fp4, wu_sc, gsu, out, M, inter, K);
        return;
    }
    if (M >= 2 && M <= 16 && (K & 127) == 0) {
        constexpr int BN = 32;
        dim3 grid((inter + BN - 1) / BN);
        mg_nvfp4_gate_up_swiglu_tc_kernel<<<grid, dim3(128), 0, stream>>>(
            x, wg_fp4, wg_sc, gsg, wu_fp4, wu_sc, gsu, out, M, inter, K);
        return;
    }
    const int warps_per_block = 4;
    const int threads = warps_per_block * 32;
    dim3 grid((inter + warps_per_block - 1) / warps_per_block);
    if (M <= 2) {
        mg_nvfp4_gate_up_swiglu_multi_m_kernel<2><<<grid, dim3(threads), 0, stream>>>(x, wg_fp4, wg_sc, gsg, wu_fp4, wu_sc, gsu, out, M, inter, K);
    } else if (M <= 4) {
        mg_nvfp4_gate_up_swiglu_multi_m_kernel<4><<<grid, dim3(threads), 0, stream>>>(x, wg_fp4, wg_sc, gsg, wu_fp4, wu_sc, gsu, out, M, inter, K);
    } else if (M <= 8) {
        mg_nvfp4_gate_up_swiglu_multi_m_kernel<8><<<grid, dim3(threads), 0, stream>>>(x, wg_fp4, wg_sc, gsg, wu_fp4, wu_sc, gsu, out, M, inter, K);
    } else if (M <= 16) {
        mg_nvfp4_gate_up_swiglu_multi_m_kernel<16><<<grid, dim3(threads), 0, stream>>>(x, wg_fp4, wg_sc, gsg, wu_fp4, wu_sc, gsu, out, M, inter, K);
    } else {
        for (int m = 0; m < M; m += 16) {
            const int cur = (m + 16 <= M) ? 16 : (M - m);
            launch_mg_nvfp4_gate_up_swiglu(
                x + (size_t)m * (size_t)K, wg_fp4, wg_sc, gsg, wu_fp4, wu_sc, gsu,
                out + (size_t)m * (size_t)inter, cur, inter, K, stream);
        }
    }
}

void launch_mg_swiglu(
    const __nv_bfloat16* gate,
    const __nv_bfloat16* up,
    __nv_bfloat16* out,
    int n,
    cudaStream_t stream) {
    if (n <= 0) return;
    mg_swiglu_kernel<<<dim3((n + 255) / 256), dim3(256), 0, stream>>>(
        gate, up, out, n);
}

void launch_mg_qk_norm_rope_kv_write(
    __nv_bfloat16* q,
    const __nv_bfloat16* k_in,
    const __nv_bfloat16* v_in,
    __nv_bfloat16* k_cache,
    __nv_bfloat16* v_cache,
    const int32_t* d_start_pos,
    int start_pos_fallback,
    int T,
    int Hq,
    int Hkv,
    int HD,
    int kv_cap,
    float rope_theta,
    float eps,
    float qk_scale_factor,
    cudaStream_t stream) {
    if (T <= 0) return;
    dim3 grid(Hq + Hkv, T);
    const size_t shmem = (size_t)HD * sizeof(float);
    mg_qk_norm_rope_kv_write_kernel<<<grid, dim3(128), shmem, stream>>>(
        q, k_in, v_in, k_cache, v_cache, d_start_pos, start_pos_fallback,
        T, Hq, Hkv, HD, kv_cap, rope_theta, eps, qk_scale_factor);
}

void launch_mg_qk_norm_rope_kv_write_batch(
    __nv_bfloat16* q,
    const __nv_bfloat16* k_in,
    const __nv_bfloat16* v_in,
    __nv_bfloat16* const* d_k_caches,
    __nv_bfloat16* const* d_v_caches,
    const int32_t* d_positions,
    int B,
    int Hq,
    int Hkv,
    int HD,
    int kv_cap,
    float rope_theta,
    float eps,
    float qk_scale_factor,
    cudaStream_t stream) {
    if (B <= 0) return;
    dim3 grid(Hq + Hkv, B);
    const size_t shmem = (size_t)HD * sizeof(float);
    mg_qk_norm_rope_kv_write_batch_kernel<<<grid, dim3(128), shmem, stream>>>(
        q, k_in, v_in, d_k_caches, d_v_caches, d_positions,
        B, Hq, Hkv, HD, kv_cap, rope_theta, eps, qk_scale_factor);
}

__global__ void mg_attn_gated_prefill_tc_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    __nv_bfloat16* __restrict__ out,
    int start_pos,
    int T,
    int Hq,
    int Hkv,
    int kv_cap,
    int sliding_window) {
    constexpr int HD = 128;
    constexpr int BQ = 64;
    constexpr int BK = 16;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int group = lane >> 2;
    const int tid_g = lane & 3;
    const int h = blockIdx.x;
    const int q_base = blockIdx.y * BQ;
    const int kv_head = h / (Hq / Hkv);
    const float scale = rsqrtf((float)HD);

    __shared__ __align__(16) __nv_bfloat16 sh_q[BQ][HD];
    __shared__ __align__(16) __nv_bfloat16 sh_k[BK][HD];
    __shared__ __align__(16) __nv_bfloat16 sh_v[BK][HD];

    for (int idx = threadIdx.x; idx < BQ * (HD / 8); idx += blockDim.x) {
        const int r = idx >> 4;
        const int c8 = (idx & 15) << 3;
        const int qt = q_base + r;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (qt < T) {
            v = *reinterpret_cast<const uint4*>(
                q + ((size_t)qt * (size_t)Hq + (size_t)h) * (size_t)HD + (size_t)c8);
        }
        *reinterpret_cast<uint4*>(&sh_q[r][c8]) = v;
    }

    const int max_t = (q_base + BQ - 1 < T) ? (q_base + BQ - 1) : (T - 1);
    const int min_pos = start_pos + q_base;
    const int max_pos = start_pos + max_t;
    const int k_begin = (sliding_window > 0 && min_pos >= sliding_window) ? (min_pos - sliding_window + 1) : 0;
    const int k_limit = max_pos + 1;

    const int qt0 = q_base + wid * 16 + group;
    const int qt1 = qt0 + 8;
    const int pos0 = start_pos + qt0;
    const int pos1 = start_pos + qt1;
    const int ks0 = (sliding_window > 0 && pos0 >= sliding_window) ? (pos0 - sliding_window + 1) : 0;
    const int ks1 = (sliding_window > 0 && pos1 >= sliding_window) ? (pos1 - sliding_window + 1) : 0;

    float m0 = -FLT_MAX, m1 = -FLT_MAX;
    float l0 = 0.0f, l1 = 0.0f;
    float o_acc[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o_acc[dt][0] = 0.0f; o_acc[dt][1] = 0.0f; o_acc[dt][2] = 0.0f; o_acc[dt][3] = 0.0f;
    }

    for (int kb = k_begin; kb < k_limit; kb += BK) {
        const int tile_len = (kb + BK <= k_limit) ? BK : (k_limit - kb);
        for (int idx = threadIdx.x; idx < BK * (HD / 8); idx += blockDim.x) {
            const int tk = idx >> 4;
            const int c8 = (idx & 15) << 3;
            uint4 kv = make_uint4(0u, 0u, 0u, 0u);
            uint4 vv = make_uint4(0u, 0u, 0u, 0u);
            if (tk < tile_len) {
                const int slot_k = (kb + tk) % kv_cap;
                const size_t base = ((size_t)slot_k * (size_t)Hkv + (size_t)kv_head) * (size_t)HD + (size_t)c8;
                kv = *reinterpret_cast<const uint4*>(k_cache + base);
                vv = *reinterpret_cast<const uint4*>(v_cache + base);
            }
            *reinterpret_cast<uint4*>(&sh_k[tk][c8]) = kv;
            *reinterpret_cast<uint4*>(&sh_v[tk][c8]) = vv;
        }
        __syncthreads();

        if (q_base + wid * 16 < T && kb <= start_pos + ((q_base + wid * 16 + 15 < T) ? (q_base + wid * 16 + 15) : (T - 1))) {
            float s0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float s1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            const int rq0 = wid * 16 + group;
            const int rq1 = rq0 + 8;

            #pragma unroll
            for (int d0 = 0; d0 < HD; d0 += 16) {
                uint32_t a[4];
                a[0] = *reinterpret_cast<const uint32_t*>(&sh_q[rq0][d0 + tid_g * 2]);
                a[1] = *reinterpret_cast<const uint32_t*>(&sh_q[rq1][d0 + tid_g * 2]);
                a[2] = *reinterpret_cast<const uint32_t*>(&sh_q[rq0][d0 + tid_g * 2 + 8]);
                a[3] = *reinterpret_cast<const uint32_t*>(&sh_q[rq1][d0 + tid_g * 2 + 8]);

                uint32_t bk0[2], bk1[2];
                bk0[0] = *reinterpret_cast<const uint32_t*>(&sh_k[group][d0 + tid_g * 2]);
                bk0[1] = *reinterpret_cast<const uint32_t*>(&sh_k[group][d0 + tid_g * 2 + 8]);
                bk1[0] = *reinterpret_cast<const uint32_t*>(&sh_k[group + 8][d0 + tid_g * 2]);
                bk1[1] = *reinterpret_cast<const uint32_t*>(&sh_k[group + 8][d0 + tid_g * 2 + 8]);

                mg_mma_m16n8k16_bf16(s0, a, bk0, s0);
                mg_mma_m16n8k16_bf16(s1, a, bk1, s1);
            }

            const int k_col0 = kb + tid_g * 2;
            const int k_col1 = k_col0 + 1;
            const int k_col2 = k_col0 + 8;
            const int k_col3 = k_col0 + 9;

            s0[0] = (qt0 < T && k_col0 < kb + tile_len && k_col0 <= pos0 && k_col0 >= ks0) ? (s0[0] * scale) : -FLT_MAX;
            s0[1] = (qt0 < T && k_col1 < kb + tile_len && k_col1 <= pos0 && k_col1 >= ks0) ? (s0[1] * scale) : -FLT_MAX;
            s1[0] = (qt0 < T && k_col2 < kb + tile_len && k_col2 <= pos0 && k_col2 >= ks0) ? (s1[0] * scale) : -FLT_MAX;
            s1[1] = (qt0 < T && k_col3 < kb + tile_len && k_col3 <= pos0 && k_col3 >= ks0) ? (s1[1] * scale) : -FLT_MAX;

            s0[2] = (qt1 < T && k_col0 < kb + tile_len && k_col0 <= pos1 && k_col0 >= ks1) ? (s0[2] * scale) : -FLT_MAX;
            s0[3] = (qt1 < T && k_col1 < kb + tile_len && k_col1 <= pos1 && k_col1 >= ks1) ? (s0[3] * scale) : -FLT_MAX;
            s1[2] = (qt1 < T && k_col2 < kb + tile_len && k_col2 <= pos1 && k_col2 >= ks1) ? (s1[2] * scale) : -FLT_MAX;
            s1[3] = (qt1 < T && k_col3 < kb + tile_len && k_col3 <= pos1 && k_col3 >= ks1) ? (s1[3] * scale) : -FLT_MAX;

            float rm0 = fmaxf(fmaxf(s0[0], s0[1]), fmaxf(s1[0], s1[1]));
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 1));
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 2));

            float rm1 = fmaxf(fmaxf(s0[2], s0[3]), fmaxf(s1[2], s1[3]));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 1));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 2));

            const float m0_new = fmaxf(m0, rm0);
            const float m1_new = fmaxf(m1, rm1);
            const float alpha0 = (m0_new > -1e30f && m0 > -1e30f) ? expf(m0 - m0_new) : 0.0f;
            const float alpha1 = (m1_new > -1e30f && m1 > -1e30f) ? expf(m1 - m1_new) : 0.0f;

            const float p00 = (s0[0] > -1e30f) ? expf(s0[0] - m0_new) : 0.0f;
            const float p01 = (s0[1] > -1e30f) ? expf(s0[1] - m0_new) : 0.0f;
            const float p02 = (s1[0] > -1e30f) ? expf(s1[0] - m0_new) : 0.0f;
            const float p03 = (s1[1] > -1e30f) ? expf(s1[1] - m0_new) : 0.0f;

            const float p10 = (s0[2] > -1e30f) ? expf(s0[2] - m1_new) : 0.0f;
            const float p11 = (s0[3] > -1e30f) ? expf(s0[3] - m1_new) : 0.0f;
            const float p12 = (s1[2] > -1e30f) ? expf(s1[2] - m1_new) : 0.0f;
            const float p13 = (s1[3] > -1e30f) ? expf(s1[3] - m1_new) : 0.0f;

            float ps0 = p00 + p01 + p02 + p03;
            ps0 += __shfl_xor_sync(0xFFFFFFFFu, ps0, 1);
            ps0 += __shfl_xor_sync(0xFFFFFFFFu, ps0, 2);

            float ps1 = p10 + p11 + p12 + p13;
            ps1 += __shfl_xor_sync(0xFFFFFFFFu, ps1, 1);
            ps1 += __shfl_xor_sync(0xFFFFFFFFu, ps1, 2);

            l0 = l0 * alpha0 + ps0;
            l1 = l1 * alpha1 + ps1;
            m0 = m0_new;
            m1 = m1_new;

            uint32_t pa[4];
            pa[0] = mg_pack_bf16x2(p00, p01);
            pa[1] = mg_pack_bf16x2(p10, p11);
            pa[2] = mg_pack_bf16x2(p02, p03);
            pa[3] = mg_pack_bf16x2(p12, p13);

            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                o_acc[dt][0] *= alpha0;
                o_acc[dt][1] *= alpha0;
                o_acc[dt][2] *= alpha1;
                o_acc[dt][3] *= alpha1;
                const int d = dt * 8 + group;
                uint16_t v0, v1, v2, v3;
                __builtin_memcpy(&v0, &sh_v[tid_g * 2][d], 2);
                __builtin_memcpy(&v1, &sh_v[tid_g * 2 + 1][d], 2);
                __builtin_memcpy(&v2, &sh_v[tid_g * 2 + 8][d], 2);
                __builtin_memcpy(&v3, &sh_v[tid_g * 2 + 9][d], 2);
                uint32_t vb[2];
                vb[0] = (uint32_t)v0 | ((uint32_t)v1 << 16);
                vb[1] = (uint32_t)v2 | ((uint32_t)v3 << 16);
                mg_mma_m16n8k16_bf16(o_acc[dt], pa, vb, o_acc[dt]);
            }
        }
        __syncthreads();
    }

    const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    const size_t off0 = ((size_t)qt0 * (size_t)Hq + (size_t)h) * (size_t)HD;
    const size_t off1 = ((size_t)qt1 * (size_t)Hq + (size_t)h) * (size_t)HD;

    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        const int d0 = dt * 8 + tid_g * 2;
        if (qt0 < T) {
            const uint32_t gv = *reinterpret_cast<const uint32_t*>(gate + off0 + d0);
            const float2 gf = mg_bf16x2_u32_to_f32x2(gv);
            const float sig0 = 1.0f / (1.0f + expf(-gf.x));
            const float sig1 = 1.0f / (1.0f + expf(-gf.y));
            *reinterpret_cast<uint32_t*>(out + off0 + d0) =
                mg_pack_bf16x2((o_acc[dt][0] * inv_l0) * sig0, (o_acc[dt][1] * inv_l0) * sig1);
        }
        if (qt1 < T) {
            const uint32_t gv = *reinterpret_cast<const uint32_t*>(gate + off1 + d0);
            const float2 gf = mg_bf16x2_u32_to_f32x2(gv);
            const float sig0 = 1.0f / (1.0f + expf(-gf.x));
            const float sig1 = 1.0f / (1.0f + expf(-gf.y));
            *reinterpret_cast<uint32_t*>(out + off1 + d0) =
                mg_pack_bf16x2((o_acc[dt][2] * inv_l1) * sig0, (o_acc[dt][3] * inv_l1) * sig1);
        }
    }
}

template <int NW>
__global__ void mg_attn_gated_verify_tc_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    __nv_bfloat16* __restrict__ out,
    const int32_t* __restrict__ d_start_pos,
    int start_pos_fallback,
    int T,
    int Hq,
    int Hkv,
    int kv_cap,
    int sliding_window) {
    constexpr int HD = 128;
    constexpr int BK = 16;

    const int h = blockIdx.x;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int group = lane >> 2;
    const int tid_g = lane & 3;
    const int kv_head = h / (Hq / Hkv);
    const int start_pos = d_start_pos ? *d_start_pos : start_pos_fallback;
    const float scale = rsqrtf((float)HD);

    __shared__ __align__(16) __nv_bfloat16 sh_q[16][HD + 8];
    __shared__ float sm_m[NW][16];
    __shared__ float sm_l[NW][16];
    __shared__ union {
        struct {
            __nv_bfloat16 k[NW][BK][HD];
            __nv_bfloat16 v[NW][BK][HD];
        } kv;
        float o[NW][16][HD];
    } sm;

    for (int idx = threadIdx.x; idx < 16 * (HD / 8); idx += blockDim.x) {
        const int r = idx >> 4;
        const int c8 = (idx & 15) << 3;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (r < T) {
            v = *reinterpret_cast<const uint4*>(
                q + ((size_t)r * (size_t)Hq + (size_t)h) * (size_t)HD + (size_t)c8);
        }
        *reinterpret_cast<uint4*>(&sh_q[r][c8]) = v;
    }
    __syncthreads();

    const int min_pos = start_pos;
    const int max_pos = start_pos + T - 1;
    const int k_begin = (sliding_window > 0 && min_pos >= sliding_window) ? (min_pos - sliding_window + 1) : 0;
    const int k_limit = max_pos + 1;

    const int qt0 = group;
    const int qt1 = group + 8;
    const int pos0 = start_pos + qt0;
    const int pos1 = start_pos + qt1;
    const int ks0 = (sliding_window > 0 && pos0 >= sliding_window) ? (pos0 - sliding_window + 1) : 0;
    const int ks1 = (sliding_window > 0 && pos1 >= sliding_window) ? (pos1 - sliding_window + 1) : 0;

    float m0 = -FLT_MAX, m1 = -FLT_MAX;
    float l0 = 0.0f, l1 = 0.0f;
    float o_acc[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o_acc[dt][0] = 0.0f; o_acc[dt][1] = 0.0f; o_acc[dt][2] = 0.0f; o_acc[dt][3] = 0.0f;
    }

    for (int kb = k_begin + wid * BK; kb < k_limit; kb += NW * BK) {
        const int tile_len = (kb + BK <= k_limit) ? BK : (k_limit - kb);
        for (int idx = lane; idx < BK * (HD / 8); idx += 32) {
            const int tk = idx >> 4;
            const int c8 = (idx & 15) << 3;
            uint4 kv = make_uint4(0u, 0u, 0u, 0u);
            uint4 vv = make_uint4(0u, 0u, 0u, 0u);
            if (tk < tile_len) {
                const int slot_k = (kb + tk) % kv_cap;
                const size_t base = ((size_t)slot_k * (size_t)Hkv + (size_t)kv_head) * (size_t)HD + (size_t)c8;
                kv = *reinterpret_cast<const uint4*>(k_cache + base);
                vv = *reinterpret_cast<const uint4*>(v_cache + base);
            }
            *reinterpret_cast<uint4*>(&sm.kv.k[wid][tk][c8]) = kv;
            *reinterpret_cast<uint4*>(&sm.kv.v[wid][tk][c8]) = vv;
        }
        __syncwarp();

        float s0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float s1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int d0 = 0; d0 < HD; d0 += 16) {
            uint32_t a[4];
            a[0] = *reinterpret_cast<const uint32_t*>(&sh_q[qt0][d0 + tid_g * 2]);
            a[1] = *reinterpret_cast<const uint32_t*>(&sh_q[qt1][d0 + tid_g * 2]);
            a[2] = *reinterpret_cast<const uint32_t*>(&sh_q[qt0][d0 + tid_g * 2 + 8]);
            a[3] = *reinterpret_cast<const uint32_t*>(&sh_q[qt1][d0 + tid_g * 2 + 8]);
            uint32_t bk0[2], bk1[2];
            bk0[0] = *reinterpret_cast<const uint32_t*>(&sm.kv.k[wid][group][d0 + tid_g * 2]);
            bk0[1] = *reinterpret_cast<const uint32_t*>(&sm.kv.k[wid][group][d0 + tid_g * 2 + 8]);
            bk1[0] = *reinterpret_cast<const uint32_t*>(&sm.kv.k[wid][group + 8][d0 + tid_g * 2]);
            bk1[1] = *reinterpret_cast<const uint32_t*>(&sm.kv.k[wid][group + 8][d0 + tid_g * 2 + 8]);
            mg_mma_m16n8k16_bf16(s0, a, bk0, s0);
            mg_mma_m16n8k16_bf16(s1, a, bk1, s1);
        }

        const int kc0 = kb + tid_g * 2;
        const int kc1 = kc0 + 1;
        const int kc2 = kc0 + 8;
        const int kc3 = kc0 + 9;
        s0[0] = (qt0 < T && kc0 < kb + tile_len && kc0 <= pos0 && kc0 >= ks0) ? (s0[0] * scale) : -FLT_MAX;
        s0[1] = (qt0 < T && kc1 < kb + tile_len && kc1 <= pos0 && kc1 >= ks0) ? (s0[1] * scale) : -FLT_MAX;
        s1[0] = (qt0 < T && kc2 < kb + tile_len && kc2 <= pos0 && kc2 >= ks0) ? (s1[0] * scale) : -FLT_MAX;
        s1[1] = (qt0 < T && kc3 < kb + tile_len && kc3 <= pos0 && kc3 >= ks0) ? (s1[1] * scale) : -FLT_MAX;
        s0[2] = (qt1 < T && kc0 < kb + tile_len && kc0 <= pos1 && kc0 >= ks1) ? (s0[2] * scale) : -FLT_MAX;
        s0[3] = (qt1 < T && kc1 < kb + tile_len && kc1 <= pos1 && kc1 >= ks1) ? (s0[3] * scale) : -FLT_MAX;
        s1[2] = (qt1 < T && kc2 < kb + tile_len && kc2 <= pos1 && kc2 >= ks1) ? (s1[2] * scale) : -FLT_MAX;
        s1[3] = (qt1 < T && kc3 < kb + tile_len && kc3 <= pos1 && kc3 >= ks1) ? (s1[3] * scale) : -FLT_MAX;

        float rm0 = fmaxf(fmaxf(s0[0], s0[1]), fmaxf(s1[0], s1[1]));
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 1));
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 2));
        float rm1 = fmaxf(fmaxf(s0[2], s0[3]), fmaxf(s1[2], s1[3]));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 1));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 2));

        const float m0_new = fmaxf(m0, rm0);
        const float m1_new = fmaxf(m1, rm1);
        const float alpha0 = (m0_new > -1e30f && m0 > -1e30f) ? expf(m0 - m0_new) : 0.0f;
        const float alpha1 = (m1_new > -1e30f && m1 > -1e30f) ? expf(m1 - m1_new) : 0.0f;

        const float p00 = (s0[0] > -1e30f) ? expf(s0[0] - m0_new) : 0.0f;
        const float p01 = (s0[1] > -1e30f) ? expf(s0[1] - m0_new) : 0.0f;
        const float p02 = (s1[0] > -1e30f) ? expf(s1[0] - m0_new) : 0.0f;
        const float p03 = (s1[1] > -1e30f) ? expf(s1[1] - m0_new) : 0.0f;
        const float p10 = (s0[2] > -1e30f) ? expf(s0[2] - m1_new) : 0.0f;
        const float p11 = (s0[3] > -1e30f) ? expf(s0[3] - m1_new) : 0.0f;
        const float p12 = (s1[2] > -1e30f) ? expf(s1[2] - m1_new) : 0.0f;
        const float p13 = (s1[3] > -1e30f) ? expf(s1[3] - m1_new) : 0.0f;

        float ps0 = p00 + p01 + p02 + p03;
        ps0 += __shfl_xor_sync(0xFFFFFFFFu, ps0, 1);
        ps0 += __shfl_xor_sync(0xFFFFFFFFu, ps0, 2);
        float ps1 = p10 + p11 + p12 + p13;
        ps1 += __shfl_xor_sync(0xFFFFFFFFu, ps1, 1);
        ps1 += __shfl_xor_sync(0xFFFFFFFFu, ps1, 2);
        l0 = l0 * alpha0 + ps0;
        l1 = l1 * alpha1 + ps1;
        m0 = m0_new;
        m1 = m1_new;

        uint32_t pa[4];
        pa[0] = mg_pack_bf16x2(p00, p01);
        pa[1] = mg_pack_bf16x2(p10, p11);
        pa[2] = mg_pack_bf16x2(p02, p03);
        pa[3] = mg_pack_bf16x2(p12, p13);
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            o_acc[dt][0] *= alpha0;
            o_acc[dt][1] *= alpha0;
            o_acc[dt][2] *= alpha1;
            o_acc[dt][3] *= alpha1;
            const int d = dt * 8 + group;
            uint16_t v0, v1, v2, v3;
            __builtin_memcpy(&v0, &sm.kv.v[wid][tid_g * 2][d], 2);
            __builtin_memcpy(&v1, &sm.kv.v[wid][tid_g * 2 + 1][d], 2);
            __builtin_memcpy(&v2, &sm.kv.v[wid][tid_g * 2 + 8][d], 2);
            __builtin_memcpy(&v3, &sm.kv.v[wid][tid_g * 2 + 9][d], 2);
            uint32_t vb[2];
            vb[0] = (uint32_t)v0 | ((uint32_t)v1 << 16);
            vb[1] = (uint32_t)v2 | ((uint32_t)v3 << 16);
            mg_mma_m16n8k16_bf16(o_acc[dt], pa, vb, o_acc[dt]);
        }
        __syncwarp();
    }
    __syncthreads();

    if (tid_g == 0) {
        sm_m[wid][qt0] = m0; sm_l[wid][qt0] = l0;
        sm_m[wid][qt1] = m1; sm_l[wid][qt1] = l1;
    }
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        const int d0 = dt * 8 + tid_g * 2;
        sm.o[wid][qt0][d0] = o_acc[dt][0];
        sm.o[wid][qt0][d0 + 1] = o_acc[dt][1];
        sm.o[wid][qt1][d0] = o_acc[dt][2];
        sm.o[wid][qt1][d0 + 1] = o_acc[dt][3];
    }
    __syncthreads();

    for (int idx = threadIdx.x; idx < T * (HD / 2); idx += blockDim.x) {
        const int qt = idx >> 6;
        const int d0 = (idx & 63) << 1;
        float gm = -FLT_MAX;
        #pragma unroll
        for (int w = 0; w < NW; ++w) gm = fmaxf(gm, sm_m[w][qt]);
        float gl = 0.0f, go0 = 0.0f, go1 = 0.0f;
        #pragma unroll
        for (int w = 0; w < NW; ++w) {
            if (sm_m[w][qt] > -1e30f) {
                const float sc = expf(sm_m[w][qt] - gm);
                gl += sm_l[w][qt] * sc;
                go0 += sm.o[w][qt][d0] * sc;
                go1 += sm.o[w][qt][d0 + 1] * sc;
            }
        }
        const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        const size_t off = ((size_t)qt * (size_t)Hq + (size_t)h) * (size_t)HD + (size_t)d0;
        const uint32_t gv = *reinterpret_cast<const uint32_t*>(gate + off);
        const float2 gf = mg_bf16x2_u32_to_f32x2(gv);
        const float sig0 = 1.0f / (1.0f + expf(-gf.x));
        const float sig1 = 1.0f / (1.0f + expf(-gf.y));
        *reinterpret_cast<uint32_t*>(out + off) =
            mg_pack_bf16x2((go0 * inv_l) * sig0, (go1 * inv_l) * sig1);
    }
}

void launch_mg_attn_gated(
    const __nv_bfloat16* q,
    const __nv_bfloat16* gate,
    const __nv_bfloat16* k_cache,
    const __nv_bfloat16* v_cache,
    __nv_bfloat16* out,
    const int32_t* d_start_pos,
    int start_pos_fallback,
    int T,
    int Hq,
    int Hkv,
    int HD,
    int kv_cap,
    int sliding_window,
    cudaStream_t stream,
    const MuseGlimmerCudaAttnSplitkScratch* splitk) {
    if (T <= 0) return;
    if (T >= 32 && HD == 128 && d_start_pos == nullptr) {
        dim3 grid(Hq, (T + 63) / 64);
        mg_attn_gated_prefill_tc_kernel<<<grid, dim3(128), 0, stream>>>(
            q, gate, k_cache, v_cache, out, start_pos_fallback, T, Hq, Hkv, kv_cap, sliding_window);
        return;
    }
    if (T > 16 && HD == 128) {
        const int nwarps = 8;
        dim3 grid(Hq, (T + nwarps - 1) / nwarps);
        mg_attn_gated_prefill_tiled_kernel<<<grid, dim3(nwarps * 32), 0, stream>>>(
            q, gate, k_cache, v_cache, out, d_start_pos, start_pos_fallback, T, Hq, Hkv, kv_cap, sliding_window);
        return;
    }
    if (T >= 2 && T <= 16 && HD == 128) {
        mg_attn_gated_verify_tc_kernel<4><<<dim3(Hq), dim3(128), 0, stream>>>(
            q, gate, k_cache, v_cache, out, d_start_pos, start_pos_fallback,
            T, Hq, Hkv, kv_cap, sliding_window);
        return;
    }
    const bool has_scratch = (splitk != nullptr && splitk->m != nullptr && splitk->l != nullptr && splitk->o != nullptr &&
                              splitk->max_rows >= 1 && splitk->max_Hq >= Hq && splitk->max_splits >= 1);
    if (T == 1 && has_scratch && muse_glimmer_use_gqa_splitk_attn(1, Hq, Hkv, HD)) {
        const int num_splits = muse_glimmer_gqa_splitk_num_splits(
            1, Hkv, start_pos_fallback, sliding_window, d_start_pos != nullptr, true, splitk->max_splits);
        const int g = Hq / Hkv;
        dim3 grid(Hkv, num_splits, 1);
        auto launch_gqa = [&](auto hpw_tag) {
            constexpr int HPW = decltype(hpw_tag)::value;
            mg_attn_gated_gqa_splitk_kernel<HPW, false><<<grid, dim3(128), 0, stream>>>(
                q, gate, k_cache, v_cache, nullptr, nullptr, out,
                splitk->m, splitk->l, splitk->o,
                d_start_pos, start_pos_fallback, 1, Hq, Hkv, kv_cap, sliding_window, num_splits);
        };
        if (g == 16) {
            launch_gqa(std::integral_constant<int, 4>{});
        } else if (g == 8) {
            launch_gqa(std::integral_constant<int, 2>{});
        } else {
            launch_gqa(std::integral_constant<int, 1>{});
        }
        if (num_splits > 1) {
            mg_attn_gated_splitk_merge_kernel<<<dim3(Hq, 1), dim3(128), 0, stream>>>(
                splitk->m, splitk->l, splitk->o, gate, out, 1, Hq, num_splits);
        }
        return;
    }
    const int nwarps = 8;
    const size_t shmem = ((size_t)HD + (size_t)nwarps * 2u + (size_t)nwarps * (size_t)HD) * sizeof(float);
    dim3 grid(Hq, T);
    mg_attn_gated_kernel<<<grid, dim3(nwarps * 32), shmem, stream>>>(
        q, gate, k_cache, v_cache, out, d_start_pos, start_pos_fallback,
        T, Hq, Hkv, HD, kv_cap, sliding_window);
}

void launch_mg_attn_gated_batch(
    const __nv_bfloat16* q,
    const __nv_bfloat16* gate,
    __nv_bfloat16* const* d_k_caches,
    __nv_bfloat16* const* d_v_caches,
    __nv_bfloat16* out,
    const int32_t* d_positions,
    int B,
    int Hq,
    int Hkv,
    int HD,
    int kv_cap,
    int sliding_window,
    cudaStream_t stream,
    const MuseGlimmerCudaAttnSplitkScratch* splitk) {
    if (B <= 0) return;
    const bool has_scratch = (splitk != nullptr && splitk->m != nullptr && splitk->l != nullptr && splitk->o != nullptr &&
                              splitk->max_rows >= B && splitk->max_Hq >= Hq && splitk->max_splits >= 1);
    if (has_scratch && muse_glimmer_use_gqa_splitk_attn(B, Hq, Hkv, HD)) {
        const int num_splits = muse_glimmer_gqa_splitk_num_splits(
            B, Hkv, 0, sliding_window, true, true, splitk->max_splits);
        const int g = Hq / Hkv;
        dim3 grid(Hkv, num_splits, B);
        auto launch_gqa = [&](auto hpw_tag) {
            constexpr int HPW = decltype(hpw_tag)::value;
            mg_attn_gated_gqa_splitk_kernel<HPW, true><<<grid, dim3(128), 0, stream>>>(
                q, gate, nullptr, nullptr, d_k_caches, d_v_caches, out,
                splitk->m, splitk->l, splitk->o,
                d_positions, 0, B, Hq, Hkv, kv_cap, sliding_window, num_splits);
        };
        if (g == 16) {
            launch_gqa(std::integral_constant<int, 4>{});
        } else if (g == 8) {
            launch_gqa(std::integral_constant<int, 2>{});
        } else {
            launch_gqa(std::integral_constant<int, 1>{});
        }
        if (num_splits > 1) {
            mg_attn_gated_splitk_merge_kernel<<<dim3(Hq, B), dim3(128), 0, stream>>>(
                splitk->m, splitk->l, splitk->o, gate, out, B, Hq, num_splits);
        }
        return;
    }
    const int nwarps = 4;
    const size_t shmem = ((size_t)HD + (size_t)nwarps * 2u + (size_t)nwarps * (size_t)HD) * sizeof(float);
    dim3 grid(Hq, B);
    mg_attn_gated_batch_kernel<<<grid, dim3(nwarps * 32), shmem, stream>>>(
        q, gate, d_k_caches, d_v_caches, out, d_positions,
        B, Hq, Hkv, HD, kv_cap, sliding_window);
}

void launch_mg_nvfp4_lm_head_softcap(
    const __nv_bfloat16* x,
    const uint8_t* w_fp4,
    const uint8_t* w_sc,
    float global_scale,
    float output_multiplier,
    float softcap,
    float* logits_out,
    int M,
    int V,
    int K,
    cudaStream_t stream) {
    if (M <= 0 || V <= 0 || K <= 0) return;
    if (M == 1 && K <= 20480 && (K & 31) == 0) {
        const int warps_per_block = 8;
        const int threads = warps_per_block * 32;
        const int rows_per_block = warps_per_block * 4;
        dim3 grid((V + rows_per_block - 1) / rows_per_block);
        const size_t shmem = (size_t)K * sizeof(__half);
        mg_nvfp4_lm_head_softcap_t1_nr2_kernel<<<grid, dim3(threads), shmem, stream>>>(
            x, w_fp4, w_sc, global_scale, output_multiplier, softcap, logits_out, V, K);
        return;
    }
    if (M >= 2 && (K & 255) == 0) {
        constexpr int BM = 16;
        constexpr int BN_WARPS = 6;
        constexpr int BN = BN_WARPS * 8;
        dim3 grid((V + BN - 1) / BN, (M + BM - 1) / BM);
        mg_nvfp4_lm_head_softcap_tc_coal256_kernel<BN_WARPS><<<grid, dim3(BN_WARPS * 32), 0, stream>>>(
            x, w_fp4, w_sc, global_scale, output_multiplier, softcap, logits_out, M, V, K);
        return;
    }
    if (M >= 2 && (K & 127) == 0) {
        constexpr int BM = 16;
        constexpr int BN = 32;
        dim3 grid((V + BN - 1) / BN, (M + BM - 1) / BM);
        mg_nvfp4_lm_head_softcap_tc_kernel<<<grid, dim3(128), 0, stream>>>(
            x, w_fp4, w_sc, global_scale, output_multiplier, softcap, logits_out, M, V, K);
        return;
    }
    const int warps_per_block = 4;
    const int threads = warps_per_block * 32;
    dim3 grid((V + warps_per_block - 1) / warps_per_block);
    if (M <= 2) {
        mg_nvfp4_lm_head_softcap_multi_m_kernel<2><<<grid, dim3(threads), 0, stream>>>(x, w_fp4, w_sc, global_scale, output_multiplier, softcap, logits_out, M, V, K);
    } else if (M <= 4) {
        mg_nvfp4_lm_head_softcap_multi_m_kernel<4><<<grid, dim3(threads), 0, stream>>>(x, w_fp4, w_sc, global_scale, output_multiplier, softcap, logits_out, M, V, K);
    } else if (M <= 8) {
        mg_nvfp4_lm_head_softcap_multi_m_kernel<8><<<grid, dim3(threads), 0, stream>>>(x, w_fp4, w_sc, global_scale, output_multiplier, softcap, logits_out, M, V, K);
    } else {
        for (int m = 0; m < M; m += 8) {
            const int cur = (m + 8 <= M) ? 8 : (M - m);
            launch_mg_nvfp4_lm_head_softcap(
                x + (size_t)m * (size_t)K, w_fp4, w_sc, global_scale, output_multiplier, softcap,
                logits_out + (size_t)m * (size_t)V, cur, V, K, stream);
        }
    }
}

void launch_mg_dequant_nvfp4_to_bf16(
    const uint8_t* w_fp4,
    const uint8_t* w_sc,
    float global_scale,
    __nv_bfloat16* dst_bf16,
    int N,
    int K,
    cudaStream_t stream) {
    if (N <= 0 || K <= 0) return;
    const int64_t total_pairs = (int64_t)N * (int64_t)(K >> 5);
    if (total_pairs <= 0) return;
    const int threads = 256;
    const int blocks = (int)((total_pairs + threads - 1) / threads);
    mg_dequant_nvfp4_to_bf16_kernel<<<dim3(blocks), dim3(threads), 0, stream>>>(
        w_fp4, w_sc, global_scale, dst_bf16, total_pairs);
}

void launch_mg_nvfp4_bf16_tc_gemm(
    const __nv_bfloat16* x,
    const uint8_t* w_fp4,
    const uint8_t* w_sc,
    float global_scale,
    __nv_bfloat16* y,
    int M,
    int N,
    int K,
    cudaStream_t stream,
    float* splitk_buf) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    if ((K & 127) != 0) {
        launch_mg_nvfp4_gemv(x, w_fp4, w_sc, global_scale, y, M, N, K, stream);
        return;
    }
    if (M <= 16) {
        if ((K & 255) == 0) {
            constexpr int BN_WARPS = 6;
            constexpr int BN = BN_WARPS * 8;
            if (splitk_buf && N <= 8192 && K >= 4096) {
                constexpr int SK = 2;
                dim3 grid((N + BN - 1) / BN, SK);
                mg_nvfp4_bf16_tc_gemm_coal256_kernel<BN_WARPS, SK><<<grid, dim3(BN_WARPS * 32), 0, stream>>>(
                    x, w_fp4, w_sc, global_scale, y, splitk_buf, M, N, K);
                const int mn = M * N;
                const int pairs = (mn + 1) >> 1;
                mg_nvfp4_tc_splitk_reduce_kernel<SK><<<(pairs + 255) / 256, 256, 0, stream>>>(
                    splitk_buf, y, global_scale * 16.0f, mn);
                return;
            }
            dim3 grid((N + BN - 1) / BN, 1);
            mg_nvfp4_bf16_tc_gemm_coal256_kernel<BN_WARPS, 1><<<grid, dim3(BN_WARPS * 32), 0, stream>>>(
                x, w_fp4, w_sc, global_scale, y, nullptr, M, N, K);
            return;
        }
        constexpr int BM = 16;
        constexpr int BN_WARPS = 4;
        constexpr int N_TILES = 1;
        constexpr int BN = BN_WARPS * N_TILES * 8;
        dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
        mg_nvfp4_bf16_tc_gemm_kernel<BM, BN_WARPS, N_TILES><<<grid, dim3(BN_WARPS * 32), 0, stream>>>(
            x, w_fp4, w_sc, global_scale, y, M, N, K);
    } else {
        constexpr int BM = 64;
        constexpr int BN_WARPS = 2;
        constexpr int N_TILES = 4;
        constexpr int BN = BN_WARPS * N_TILES * 8;
        dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
        mg_nvfp4_bf16_tc_gemm_kernel<BM, BN_WARPS, N_TILES><<<grid, dim3((BM / 16) * BN_WARPS * 32), 0, stream>>>(
            x, w_fp4, w_sc, global_scale, y, M, N, K);
    }
}

void launch_mg_argmax_f32(
    const float* logits,
    int B,
    int V,
    int32_t* d_out_ids,
    cudaStream_t stream) {
    if (B <= 0 || V <= 0) return;
    mg_argmax_f32_kernel<<<dim3(B), dim3(256), 0, stream>>>(
        logits, B, V, d_out_ids);
}

void launch_mg_sample_f32_batch(
    const float* logits,
    int B,
    int V,
    const MgSampleRowParams* d_params,
    const int32_t* d_dry_toks,
    const float* d_dry_vals,
    int32_t* d_out_ids,
    cudaStream_t stream) {
    if (B <= 0 || V <= 0) return;
    mg_sample_f32_batch_kernel<<<dim3(B), dim3(256), 0, stream>>>(
        logits, B, V, d_params, d_dry_toks, d_dry_vals, d_out_ids);
}

void launch_mg_gather_kv_ptrs(
    const int32_t* d_batch_slots,
    __nv_bfloat16* const* d_slot_k_ptrs,
    __nv_bfloat16* const* d_slot_v_ptrs,
    __nv_bfloat16** d_batch_k_ptrs,
    __nv_bfloat16** d_batch_v_ptrs,
    int B,
    int layer_begin,
    int layer_end,
    int num_layers,
    cudaStream_t stream) {
    const int n_layers = layer_end - layer_begin + 1;
    const int total = n_layers * B;
    if (total <= 0) return;
    const int threads = 256;
    const int blocks = (total + threads - 1) / threads;
    mg_gather_kv_ptrs_kernel<<<dim3(blocks), dim3(threads), 0, stream>>>(
        d_batch_slots, d_slot_k_ptrs, d_slot_v_ptrs, d_batch_k_ptrs, d_batch_v_ptrs,
        B, layer_begin, layer_end, num_layers);
}

namespace {

__device__ __forceinline__ size_t mg_nvfp4_swizzle_idx(int row, int col, int K_s_pad) {
    const int tm = row >> 7;
    const int tk = col >> 2;
    const int m_in = row & 127;
    const int k_in = col & 3;
    return ((size_t)tm * (size_t)(K_s_pad >> 2) + (size_t)tk) * 512u
         + (size_t)(m_in & 31) * 16u + (size_t)(m_in >> 5) * 4u + (size_t)k_in;
}

__global__ void mg_swizzle_nvfp4_scales_kernel(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    int N,
    int K_s) {
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = (int64_t)N * (int64_t)K_s;
    if (idx >= total) return;
    const int row = (int)(idx / K_s);
    const int col = (int)(idx % K_s);
    dst[mg_nvfp4_swizzle_idx(row, col, K_s)] = src[idx];
}

__global__ void mg_quant_bf16_to_nvfp4_swiz_kernel(
    const __nv_bfloat16* __restrict__ x,
    uint8_t* __restrict__ out_fp4,
    uint8_t* __restrict__ out_sc_swiz,
    int M,
    int M_pad,
    int M_s_pad,
    int K) {
    const int K_s = K >> 4;
    const int m = blockIdx.y;
    const int blk = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M_s_pad || blk >= K_s) return;

    if (m >= M) {
        if (m < M_pad) {
            uint8_t* dst_u8 = out_fp4 + (size_t)m * (size_t)(K >> 1) + (size_t)blk * 8u;
            *reinterpret_cast<uint2*>(dst_u8) = make_uint2(0u, 0u);
        }
        out_sc_swiz[mg_nvfp4_swizzle_idx(m, blk, K_s)] = 0u;
        return;
    }

    const uint4* row4 = reinterpret_cast<const uint4*>(x + (size_t)m * (size_t)K + (size_t)blk * 16u);
    const uint4 r0 = row4[0];
    const uint4 r1 = row4[1];
    const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
    const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&r1);
    float vals[16];
    float bmax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f0 = __bfloat1622float2(p0[i]);
        const float2 f1 = __bfloat1622float2(p1[i]);
        vals[2 * i + 0] = f0.x;
        vals[2 * i + 1] = f0.y;
        vals[8 + 2 * i + 0] = f1.x;
        vals[8 + 2 * i + 1] = f1.y;
        bmax = fmaxf(bmax, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
    }
    uint8_t s_u8 = 0u;
    float inv_s = 0.0f;
    if (bmax > 0.0f) {
        const float sc = fminf(448.0f, bmax * (1.0f / 6.0f));
        s_u8 = (uint8_t)__nv_cvt_float_to_fp8(sc, __NV_SATFINITE, __NV_E4M3);
        if (s_u8 == 0u && bmax > 1e-6f) s_u8 = 1u;
        const float s_real = mg_e4m3(s_u8);
        if (s_real > 0.0f) inv_s = 1.0f / s_real;
    }
    out_sc_swiz[mg_nvfp4_swizzle_idx(m, blk, K_s)] = s_u8;
    uint32_t w0 = 0u, w1 = 0u;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const uint32_t b0 = (uint8_t)__nv_cvt_float2_to_fp4x2(
            make_float2(vals[2 * p] * inv_s, vals[2 * p + 1] * inv_s), __NV_E2M1, cudaRoundNearest);
        const uint32_t b1 = (uint8_t)__nv_cvt_float2_to_fp4x2(
            make_float2(vals[8 + 2 * p] * inv_s, vals[8 + 2 * p + 1] * inv_s), __NV_E2M1, cudaRoundNearest);
        w0 |= (b0 << (p * 8));
        w1 |= (b1 << (p * 8));
    }
    uint8_t* dst_u8 = out_fp4 + (size_t)m * (size_t)(K >> 1) + (size_t)blk * 8u;
    *reinterpret_cast<uint2*>(dst_u8) = make_uint2(w0, w1);
}

__global__ void mg_swiglu_quant_nvfp4_swiz_kernel(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    uint8_t* __restrict__ out_fp4,
    uint8_t* __restrict__ out_sc_swiz,
    int M,
    int M_pad,
    int M_s_pad,
    int I) {
    const int K_s = I >> 4;
    const int m = blockIdx.y;
    const int blk = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M_s_pad || blk >= K_s) return;

    if (m >= M) {
        if (m < M_pad) {
            uint8_t* dst_u8 = out_fp4 + (size_t)m * (size_t)(I >> 1) + (size_t)blk * 8u;
            *reinterpret_cast<uint2*>(dst_u8) = make_uint2(0u, 0u);
        }
        out_sc_swiz[mg_nvfp4_swizzle_idx(m, blk, K_s)] = 0u;
        return;
    }

    const size_t off = (size_t)m * (size_t)I + (size_t)blk * 16u;
    const uint4* g4 = reinterpret_cast<const uint4*>(gate + off);
    const uint4* u4 = reinterpret_cast<const uint4*>(up + off);
    const uint4 gr0 = g4[0], gr1 = g4[1];
    const uint4 ur0 = u4[0], ur1 = u4[1];
    const __nv_bfloat162* gp0 = reinterpret_cast<const __nv_bfloat162*>(&gr0);
    const __nv_bfloat162* gp1 = reinterpret_cast<const __nv_bfloat162*>(&gr1);
    const __nv_bfloat162* up0 = reinterpret_cast<const __nv_bfloat162*>(&ur0);
    const __nv_bfloat162* up1 = reinterpret_cast<const __nv_bfloat162*>(&ur1);
    float vals[16];
    float bmax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 gf0 = __bfloat1622float2(gp0[i]);
        const float2 uf0 = __bfloat1622float2(up0[i]);
        const float2 gf1 = __bfloat1622float2(gp1[i]);
        const float2 uf1 = __bfloat1622float2(up1[i]);
        const float y0 = (gf0.x / (1.0f + __expf(-gf0.x))) * uf0.x;
        const float y1 = (gf0.y / (1.0f + __expf(-gf0.y))) * uf0.y;
        const float y2 = (gf1.x / (1.0f + __expf(-gf1.x))) * uf1.x;
        const float y3 = (gf1.y / (1.0f + __expf(-gf1.y))) * uf1.y;
        vals[2 * i + 0] = y0;
        vals[2 * i + 1] = y1;
        vals[8 + 2 * i + 0] = y2;
        vals[8 + 2 * i + 1] = y3;
        bmax = fmaxf(bmax, fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3))));
    }
    uint8_t s_u8 = 0u;
    float inv_s = 0.0f;
    if (bmax > 0.0f) {
        const float sc = fminf(448.0f, bmax * (1.0f / 6.0f));
        s_u8 = (uint8_t)__nv_cvt_float_to_fp8(sc, __NV_SATFINITE, __NV_E4M3);
        if (s_u8 == 0u && bmax > 1e-6f) s_u8 = 1u;
        const float s_real = mg_e4m3(s_u8);
        if (s_real > 0.0f) inv_s = 1.0f / s_real;
    }
    out_sc_swiz[mg_nvfp4_swizzle_idx(m, blk, K_s)] = s_u8;
    uint32_t w0 = 0u, w1 = 0u;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const uint32_t b0 = (uint8_t)__nv_cvt_float2_to_fp4x2(
            make_float2(vals[2 * p] * inv_s, vals[2 * p + 1] * inv_s), __NV_E2M1, cudaRoundNearest);
        const uint32_t b1 = (uint8_t)__nv_cvt_float2_to_fp4x2(
            make_float2(vals[8 + 2 * p] * inv_s, vals[8 + 2 * p + 1] * inv_s), __NV_E2M1, cudaRoundNearest);
        w0 |= (b0 << (p * 8));
        w1 |= (b1 << (p * 8));
    }
    uint8_t* dst_u8 = out_fp4 + (size_t)m * (size_t)(I >> 1) + (size_t)blk * 8u;
    *reinterpret_cast<uint2*>(dst_u8) = make_uint2(w0, w1);
}

}

void launch_mg_swizzle_nvfp4_scales(
    const uint8_t* src,
    uint8_t* dst,
    int N,
    int K_s,
    cudaStream_t stream) {
    if (N <= 0 || K_s <= 0) return;
    const int64_t total = (int64_t)N * (int64_t)K_s;
    mg_swizzle_nvfp4_scales_kernel<<<dim3((unsigned)((total + 255) / 256)), 256, 0, stream>>>(src, dst, N, K_s);
}

void launch_mg_quant_bf16_to_nvfp4_swiz(
    const __nv_bfloat16* x,
    uint8_t* out_fp4,
    uint8_t* out_sc_swiz,
    int M,
    int M_pad,
    int M_s_pad,
    int K,
    cudaStream_t stream) {
    if (M <= 0 || K <= 0) return;
    const int K_s = K >> 4;
    mg_quant_bf16_to_nvfp4_swiz_kernel<<<dim3((unsigned)((K_s + 127) / 128), (unsigned)M_s_pad), 128, 0, stream>>>(
        x, out_fp4, out_sc_swiz, M, M_pad, M_s_pad, K);
}

void launch_mg_swiglu_quant_nvfp4_swiz(
    const __nv_bfloat16* gate,
    const __nv_bfloat16* up,
    uint8_t* out_fp4,
    uint8_t* out_sc_swiz,
    int M,
    int M_pad,
    int M_s_pad,
    int I,
    cudaStream_t stream) {
    if (M <= 0 || I <= 0) return;
    const int K_s = I >> 4;
    mg_swiglu_quant_nvfp4_swiz_kernel<<<dim3((unsigned)((K_s + 127) / 128), (unsigned)M_s_pad), 128, 0, stream>>>(
        gate, up, out_fp4, out_sc_swiz, M, M_pad, M_s_pad, I);
}

namespace {

__device__ __forceinline__ void mg_st_release_sys_u32(uint32_t* ptr, uint32_t val) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(ptr), "r"(val) : "memory");
}

__device__ __forceinline__ uint32_t mg_ld_acquire_sys_u32(const uint32_t* ptr) {
    uint32_t val;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(val) : "l"(ptr) : "memory");
    return val;
}

__device__ __forceinline__ uint64_t mg_rdma_globaltimer_ns() {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

static constexpr uint64_t kMgRdmaSpinTimeoutNs = 30ULL * 1000000000ULL;

__device__ __forceinline__ uint32_t mg_rdma_wait_seq_or_abort(
    const uint32_t* ctrl_done,
    uint32_t cur_seq,
    const uint32_t* ctrl_abort) {
    const uint64_t t0 = mg_rdma_globaltimer_ns();
    uint32_t iter = 0u;
    while (static_cast<int32_t>(mg_ld_acquire_sys_u32(ctrl_done) - cur_seq) < 0) {
        if ((++iter & 63u) == 0u) {
            if (mg_ld_acquire_sys_u32(ctrl_abort) != 0u) return 1u;
            if ((mg_rdma_globaltimer_ns() - t0) > kMgRdmaSpinTimeoutNs) return 1u;
        }
#if __CUDA_ARCH__ >= 700
        __nanosleep(64);
#endif
    }
    return 0u;
}

__device__ __forceinline__ uint16_t mg_bf16_add_bits(uint16_t a_bits, uint16_t b_bits) {
    const float a = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&a_bits));
    const float b = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&b_bits));
    const __nv_bfloat16 sum = __float2bfloat16_rn(a + b);
    return *reinterpret_cast<const uint16_t*>(&sum);
}

__global__ void mg_rdma_pack_bf16_signal_kernel(
    const uint16_t* __restrict__ src,
    uint16_t* __restrict__ send_arena,
    uint32_t elems,
    uint32_t slot_elems,
    uint32_t slot_mask,
    uint32_t* __restrict__ d_seq_counter,
    uint32_t* __restrict__ ctrl_elems,
    uint32_t* __restrict__ ctrl_doorbell) {
    const uint32_t next_seq = *d_seq_counter + 1u;
    const uint32_t slot = next_seq & slot_mask;
    uint16_t* dst = send_arena + static_cast<size_t>(slot) * slot_elems;
    const uint32_t tid = threadIdx.x;
    const uint32_t gid = blockIdx.x * blockDim.x + tid;
    const uint32_t stride = gridDim.x * blockDim.x;
    const uint32_t n4 = elems >> 2;
    const uint2* s2 = reinterpret_cast<const uint2*>(src);
    uint2* d2 = reinterpret_cast<uint2*>(dst);
    for (uint32_t i = gid; i < n4; i += stride) {
        d2[i] = s2[i];
    }
    for (uint32_t i = (n4 << 2) + gid; i < elems; i += stride) {
        dst[i] = src[i];
    }
    __syncthreads();
    if (tid == 0u) {
        __threadfence_system();
        if (gridDim.x == 1u || (atomicAdd(d_seq_counter + 1u, 1u) + 1u) == gridDim.x) {
            if (gridDim.x > 1u) d_seq_counter[1] = 0u;
            *d_seq_counter = next_seq;
            *ctrl_elems = elems;
            __threadfence_system();
            mg_st_release_sys_u32(ctrl_doorbell, next_seq);
        }
    }
}

__global__ void mg_rdma_pack_bf16_multi_kernel(
    const uint16_t* __restrict__ src,
    uint16_t* __restrict__ send_arena,
    uint32_t elems,
    uint32_t slot_elems,
    uint32_t slot_mask,
    const uint32_t* __restrict__ d_seq_counter) {
    const uint32_t next_seq = *d_seq_counter + 1u;
    const uint32_t slot = next_seq & slot_mask;
    uint16_t* dst = send_arena + static_cast<size_t>(slot) * slot_elems;
    const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    const uint32_t n4 = elems >> 2;
    const uint2* s2 = reinterpret_cast<const uint2*>(src);
    uint2* d2 = reinterpret_cast<uint2*>(dst);
    for (uint32_t i = gid; i < n4; i += stride) {
        d2[i] = s2[i];
    }
    for (uint32_t i = (n4 << 2) + gid; i < elems; i += stride) {
        dst[i] = src[i];
    }
}

__global__ void mg_rdma_doorbell_signal_kernel(
    uint32_t elems,
    uint32_t* __restrict__ d_seq_counter,
    uint32_t* __restrict__ ctrl_elems,
    uint32_t* __restrict__ ctrl_doorbell) {
    if (threadIdx.x == 0u) {
        const uint32_t next_seq = *d_seq_counter + 1u;
        *d_seq_counter = next_seq;
        *ctrl_elems = elems;
        __threadfence_system();
        mg_st_release_sys_u32(ctrl_doorbell, next_seq);
    }
}

__global__ void mg_rdma_wait_only_kernel(
    const uint32_t* __restrict__ d_seq_counter,
    const uint32_t* __restrict__ ctrl_done,
    uint32_t* __restrict__ ctrl_abort) {
    if (threadIdx.x == 0u) {
        const uint32_t cur_seq = *d_seq_counter;
        if (mg_rdma_wait_seq_or_abort(ctrl_done, cur_seq, ctrl_abort) != 0u) {
            mg_st_release_sys_u32(ctrl_abort, 1u);
        }
    }
}

__global__ void mg_rdma_add_bf16_multi_kernel(
    const uint16_t* __restrict__ send_arena,
    const uint16_t* __restrict__ recv_arena,
    uint16_t* __restrict__ dst,
    uint32_t elems,
    uint32_t slot_elems,
    uint32_t slot_mask,
    const uint32_t* __restrict__ d_seq_counter,
    const uint32_t* __restrict__ ctrl_abort) {
    if (mg_ld_acquire_sys_u32(ctrl_abort) != 0u) return;
    const uint32_t cur_seq = *d_seq_counter;
    const uint32_t slot = cur_seq & slot_mask;
    const uint16_t* local_bf16 = send_arena + static_cast<size_t>(slot) * slot_elems;
    const uint16_t* peer_bf16 = recv_arena + static_cast<size_t>(slot) * slot_elems;
    const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    const uint32_t n4 = elems >> 2;
    const uint2* a2 = reinterpret_cast<const uint2*>(local_bf16);
    const uint2* b2 = reinterpret_cast<const uint2*>(peer_bf16);
    uint2* d2 = reinterpret_cast<uint2*>(dst);
    for (uint32_t i = gid; i < n4; i += stride) {
        const uint2 av = a2[i];
        uint2 bv;
        asm volatile("ld.global.cv.v2.u32 {%0, %1}, [%2];" : "=r"(bv.x), "=r"(bv.y) : "l"(b2 + i));
        uint2 r;
        const uint16_t r0 = mg_bf16_add_bits(static_cast<uint16_t>(av.x & 0xFFFFu), static_cast<uint16_t>(bv.x & 0xFFFFu));
        const uint16_t r1 = mg_bf16_add_bits(static_cast<uint16_t>(av.x >> 16), static_cast<uint16_t>(bv.x >> 16));
        const uint16_t r2 = mg_bf16_add_bits(static_cast<uint16_t>(av.y & 0xFFFFu), static_cast<uint16_t>(bv.y & 0xFFFFu));
        const uint16_t r3 = mg_bf16_add_bits(static_cast<uint16_t>(av.y >> 16), static_cast<uint16_t>(bv.y >> 16));
        r.x = static_cast<uint32_t>(r0) | (static_cast<uint32_t>(r1) << 16);
        r.y = static_cast<uint32_t>(r2) | (static_cast<uint32_t>(r3) << 16);
        d2[i] = r;
    }
    for (uint32_t i = (n4 << 2) + gid; i < elems; i += stride) {
        uint16_t pv;
        asm volatile("ld.global.cv.u16 %0, [%1];" : "=h"(pv) : "l"(peer_bf16 + i));
        dst[i] = mg_bf16_add_bits(local_bf16[i], pv);
    }
}

__global__ void mg_rdma_wait_add_bf16_kernel(
    const uint16_t* __restrict__ send_arena,
    const uint16_t* __restrict__ recv_arena,
    uint16_t* __restrict__ dst,
    uint32_t elems,
    uint32_t slot_elems,
    uint32_t slot_mask,
    const uint32_t* __restrict__ d_seq_counter,
    const uint32_t* __restrict__ ctrl_done,
    uint32_t* __restrict__ ctrl_abort) {
    const uint32_t cur_seq = *d_seq_counter;
    const uint32_t tid = threadIdx.x;
    __shared__ uint32_t s_aborted;
    if (tid == 0u) {
        s_aborted = mg_rdma_wait_seq_or_abort(ctrl_done, cur_seq, ctrl_abort);
        if (s_aborted != 0u) {
            mg_st_release_sys_u32(ctrl_abort, 1u);
        }
    }
    __syncthreads();
    if (s_aborted != 0u) return;
    const uint32_t slot = cur_seq & slot_mask;
    const uint16_t* local_bf16 = send_arena + static_cast<size_t>(slot) * slot_elems;
    const uint16_t* peer_bf16 = recv_arena + static_cast<size_t>(slot) * slot_elems;
    const uint32_t n4 = elems >> 2;
    const uint2* a2 = reinterpret_cast<const uint2*>(local_bf16);
    const uint2* b2 = reinterpret_cast<const uint2*>(peer_bf16);
    uint2* d2 = reinterpret_cast<uint2*>(dst);
    for (uint32_t i = tid; i < n4; i += blockDim.x) {
        const uint2 av = a2[i];
        uint2 bv;
        asm volatile("ld.global.cv.v2.u32 {%0, %1}, [%2];" : "=r"(bv.x), "=r"(bv.y) : "l"(b2 + i));
        uint2 r;
        const uint16_t r0 = mg_bf16_add_bits(static_cast<uint16_t>(av.x & 0xFFFFu), static_cast<uint16_t>(bv.x & 0xFFFFu));
        const uint16_t r1 = mg_bf16_add_bits(static_cast<uint16_t>(av.x >> 16), static_cast<uint16_t>(bv.x >> 16));
        const uint16_t r2 = mg_bf16_add_bits(static_cast<uint16_t>(av.y & 0xFFFFu), static_cast<uint16_t>(bv.y & 0xFFFFu));
        const uint16_t r3 = mg_bf16_add_bits(static_cast<uint16_t>(av.y >> 16), static_cast<uint16_t>(bv.y >> 16));
        r.x = static_cast<uint32_t>(r0) | (static_cast<uint32_t>(r1) << 16);
        r.y = static_cast<uint32_t>(r2) | (static_cast<uint32_t>(r3) << 16);
        d2[i] = r;
    }
    for (uint32_t i = (n4 << 2) + tid; i < elems; i += blockDim.x) {
        uint16_t pv;
        asm volatile("ld.global.cv.u16 %0, [%1];" : "=h"(pv) : "l"(peer_bf16 + i));
        dst[i] = mg_bf16_add_bits(local_bf16[i], pv);
    }
}

}

void launch_mg_rdma_pack_bf16_signal(
    const __nv_bfloat16* src,
    uint16_t* send_arena,
    uint32_t elems,
    uint32_t slot_elems,
    uint32_t slot_mask,
    uint32_t* d_seq_counter,
    uint32_t* ctrl_elems,
    uint32_t* ctrl_doorbell,
    cudaStream_t stream) {
    if (elems == 0u) return;
    const uint16_t* src_u16 = reinterpret_cast<const uint16_t*>(src);
    if (elems >= 65536u) {
        const uint32_t n4 = (elems + 3u) >> 2;
        uint32_t blocks = (n4 + 255u) / 256u;
        if (blocks > 32u) blocks = 32u;
        if (blocks < 1u) blocks = 1u;
        mg_rdma_pack_bf16_multi_kernel<<<blocks, 256, 0, stream>>>(
            src_u16, send_arena, elems, slot_elems, slot_mask, d_seq_counter);
        mg_rdma_doorbell_signal_kernel<<<1, 32, 0, stream>>>(
            elems, d_seq_counter, ctrl_elems, ctrl_doorbell);
        return;
    }
    const uint32_t n4 = elems >> 2;
    const uint32_t pblk = std::min<uint32_t>(16u, std::max<uint32_t>(1u, (n4 + 255u) / 256u));
    mg_rdma_pack_bf16_signal_kernel<<<pblk, 256, 0, stream>>>(
        src_u16, send_arena, elems, slot_elems, slot_mask, d_seq_counter, ctrl_elems, ctrl_doorbell);
}

void launch_mg_rdma_wait_add_bf16(
    const uint16_t* send_arena,
    const uint16_t* recv_arena,
    __nv_bfloat16* dst,
    uint32_t elems,
    uint32_t slot_elems,
    uint32_t slot_mask,
    const uint32_t* d_seq_counter,
    const uint32_t* ctrl_done,
    uint32_t* ctrl_abort,
    cudaStream_t stream) {
    if (elems == 0u) return;
    uint16_t* dst_u16 = reinterpret_cast<uint16_t*>(dst);
    if (elems >= 65536u) {
        mg_rdma_wait_only_kernel<<<1, 32, 0, stream>>>(d_seq_counter, ctrl_done, ctrl_abort);
        const uint32_t n4 = (elems + 3u) >> 2;
        uint32_t blocks = (n4 + 255u) / 256u;
        if (blocks > 32u) blocks = 32u;
        if (blocks < 1u) blocks = 1u;
        mg_rdma_add_bf16_multi_kernel<<<blocks, 256, 0, stream>>>(
            send_arena, recv_arena, dst_u16, elems, slot_elems, slot_mask, d_seq_counter, ctrl_abort);
        return;
    }
    mg_rdma_wait_add_bf16_kernel<<<1, 256, 0, stream>>>(
        send_arena, recv_arena, dst_u16, elems, slot_elems, slot_mask, d_seq_counter, ctrl_done, ctrl_abort);
}

__global__ void mg_kvqsa_q_norm_kernel(
    __nv_bfloat16* __restrict__ q_idx,
    const __nv_bfloat16* __restrict__ q_norm_w,
    int T,
    int idx_heads,
    int idx_dim,
    float eps) {
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    const int d = threadIdx.x;
    if (t >= T || h >= idx_heads || d >= idx_dim) return;
    const size_t base = (static_cast<size_t>(t) * static_cast<size_t>(idx_heads) + static_cast<size_t>(h)) *
                        static_cast<size_t>(idx_dim);
    const float v = __bfloat162float(q_idx[base + d]);
    float ss = v * v;
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
    __shared__ float sh[4];
    if ((d & 31) == 0) sh[d >> 5] = ss;
    __syncthreads();
    const float total = sh[0] + sh[1] + sh[2] + sh[3];
    const float inv = rsqrtf(total / static_cast<float>(idx_dim) + eps);
    q_idx[base + d] = __float2bfloat16(v * inv * __bfloat162float(q_norm_w[d]));
}

__global__ void mg_kvqsa_k_compress_kernel(
    const __nv_bfloat16* __restrict__ k_raw,
    const __nv_bfloat16* __restrict__ k_norm_w,
    __nv_bfloat16* __restrict__ k_tail,
    __nv_bfloat16* __restrict__ blk_cache,
    __nv_bfloat16* __restrict__ tail_snaps,
    int T,
    int start_pos,
    int idx_dim,
    int compress_ratio,
    int max_blocks,
    float eps,
    int save_snaps) {
    const int d = threadIdx.x;
    if (d >= idx_dim) return;
    __shared__ float sh[4];
    for (int t = 0; t < T; ++t) {
        const int pos = start_pos + t;
        const int r_slot = pos % compress_ratio;
        k_tail[static_cast<size_t>(r_slot) * static_cast<size_t>(idx_dim) + d] =
            k_raw[static_cast<size_t>(t) * static_cast<size_t>(idx_dim) + d];
        __syncthreads();
        if (save_snaps != 0 && tail_snaps != nullptr && t < 16) {
            const size_t snap_base = static_cast<size_t>(t) * static_cast<size_t>(compress_ratio) *
                                     static_cast<size_t>(idx_dim);
            for (int r = 0; r < compress_ratio; ++r) {
                tail_snaps[snap_base + static_cast<size_t>(r) * static_cast<size_t>(idx_dim) + d] =
                    k_tail[static_cast<size_t>(r) * static_cast<size_t>(idx_dim) + d];
            }
        }
        if (r_slot == compress_ratio - 1) {
            float sum = 0.0f;
            for (int r = 0; r < compress_ratio; ++r) {
                sum += __bfloat162float(k_tail[static_cast<size_t>(r) * static_cast<size_t>(idx_dim) + d]);
            }
            const float mean_v = sum / static_cast<float>(compress_ratio);
            float ss = mean_v * mean_v;
            for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
            if ((d & 31) == 0) sh[d >> 5] = ss;
            __syncthreads();
            const float total = sh[0] + sh[1] + sh[2] + sh[3];
            const float inv = rsqrtf(total / static_cast<float>(idx_dim) + eps);
            const int blk = pos / compress_ratio;
            if (blk < max_blocks) {
                blk_cache[static_cast<size_t>(blk) * static_cast<size_t>(idx_dim) + d] =
                    __float2bfloat16(mean_v * inv * __bfloat162float(k_norm_w[d]));
            }
            __syncthreads();
        }
    }
}

__global__ void mg_kvqsa_score_blocks_kernel(
    const __nv_bfloat16* __restrict__ q_idx,
    const __nv_bfloat16* __restrict__ blk_cache,
    float* __restrict__ scores,
    int T,
    int start_pos,
    int max_pin0,
    int idx_heads,
    int idx_dim,
    int compress_ratio,
    int n_pin) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (t >= T || b >= max_pin0) return;
    const int pos = start_pos + t;
    const int own = pos / compress_ratio;
    const int pin0 = (own > n_pin) ? (own - n_pin) : 0;
    if (b >= pin0) {
        scores[static_cast<size_t>(t) * static_cast<size_t>(max_pin0) + b] = -FLT_MAX;
        return;
    }
    const __nv_bfloat16* bk = blk_cache + static_cast<size_t>(b) * static_cast<size_t>(idx_dim);
    float total = 0.0f;
    for (int h = 0; h < idx_heads; ++h) {
        const __nv_bfloat16* qh = q_idx + (static_cast<size_t>(t) * static_cast<size_t>(idx_heads) + h) *
                                  static_cast<size_t>(idx_dim);
        float dot = 0.0f;
        for (int d = 0; d < idx_dim; ++d) {
            dot += __bfloat162float(qh[d]) * __bfloat162float(bk[d]);
        }
        if (dot > 0.0f) total += dot;
    }
    scores[static_cast<size_t>(t) * static_cast<size_t>(max_pin0) + b] = total;
}

__global__ void mg_kvqsa_topk_blocks_kernel(
    const float* __restrict__ scores,
    int32_t* __restrict__ selected_blocks,
    int T,
    int start_pos,
    int max_pin0,
    int compress_ratio,
    int n_sel,
    int n_pin) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    if (t >= T) return;
    const int pos = start_pos + t;
    const int own = pos / compress_ratio;
    const int pin0 = (own > n_pin) ? (own - n_pin) : 0;
    int32_t* out = selected_blocks + static_cast<size_t>(t) * static_cast<size_t>(n_sel);

    if (pin0 <= n_sel) {
        for (int i = tid; i < n_sel; i += blockDim.x) {
            out[i] = (i < pin0) ? i : -1;
        }
        return;
    }

    const float* row = scores + static_cast<size_t>(t) * static_cast<size_t>(max_pin0);
    __shared__ float s_val[256];
    __shared__ int s_cnt[256];

    float lmin = FLT_MAX;
    float lmax = -FLT_MAX;
    for (int b = tid; b < pin0; b += blockDim.x) {
        const float v = row[b];
        if (v < lmin) lmin = v;
        if (v > lmax) lmax = v;
    }
    s_val[tid] = lmin;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s && s_val[tid + s] < s_val[tid]) s_val[tid] = s_val[tid + s];
        __syncthreads();
    }
    float lo = s_val[0];
    __syncthreads();
    s_val[tid] = lmax;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s && s_val[tid + s] > s_val[tid]) s_val[tid] = s_val[tid + s];
        __syncthreads();
    }
    float hi = s_val[0];
    __syncthreads();

    for (int it = 0; it < 24; ++it) {
        const float mid = 0.5f * (lo + hi);
        int c = 0;
        for (int b = tid; b < pin0; b += blockDim.x) {
            if (row[b] >= mid) ++c;
        }
        s_cnt[tid] = c;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s) s_cnt[tid] += s_cnt[tid + s];
            __syncthreads();
        }
        if (s_cnt[0] >= n_sel) lo = mid;
        else hi = mid;
        __syncthreads();
    }
    const float thresh = lo;

    __shared__ int s_wp;
    if (tid == 0) s_wp = 0;
    __syncthreads();
    for (int b = tid; b < pin0; b += blockDim.x) {
        if (row[b] > thresh) {
            const int wp = atomicAdd(&s_wp, 1);
            if (wp < n_sel) out[wp] = b;
        }
    }
    __syncthreads();
    if (s_wp < n_sel) {
        for (int b = tid; b < pin0; b += blockDim.x) {
            if (row[b] == thresh) {
                const int wp = atomicAdd(&s_wp, 1);
                if (wp < n_sel) out[wp] = b;
            }
        }
    }
    __syncthreads();
    if (s_wp < n_sel) {
        for (int b = tid; b < pin0; b += blockDim.x) {
            if (row[b] < thresh) {
                const int wp = atomicAdd(&s_wp, 1);
                if (wp < n_sel) out[wp] = b;
            }
        }
    }
}

__global__ void mg_attn_gated_sparse_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ sel_blocks,
    __nv_bfloat16* __restrict__ out,
    int T,
    int start_pos,
    int Hq,
    int Hkv,
    int HD,
    int compress_ratio,
    int n_sel,
    int n_pin) {
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    if (h >= Hq || t >= T) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = blockDim.x >> 5;

    const int pos = start_pos + t;
    const int own = pos / compress_ratio;
    const int pin0 = (own > n_pin) ? (own - n_pin) : 0;
    const int eff_sel = (pin0 < n_sel) ? pin0 : n_sel;
    const int eff_pin = own - pin0;
    const int total_blocks = eff_sel + eff_pin + 1;

    const int kv_head = h / (Hq / Hkv);
    const size_t q_off = (static_cast<size_t>(t) * static_cast<size_t>(Hq) + h) * static_cast<size_t>(HD);
    const int32_t* row_sel = sel_blocks + static_cast<size_t>(t) * static_cast<size_t>(n_sel);

    const float scale = rsqrtf(static_cast<float>(HD));
    float q_reg[4];
    for (int i = 0; i < 4; ++i) {
        q_reg[i] = __bfloat162float(q[q_off + lane * 4 + i]) * scale;
    }

    float m_w = -FLT_MAX;
    float l_w = 0.0f;
    float o_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int bi = warp; bi < total_blocks; bi += n_warps) {
        int32_t blk_i = own;
        if (bi < eff_sel) blk_i = row_sel[bi];
        else if (bi < eff_sel + eff_pin) blk_i = pin0 + (bi - eff_sel);
        if (blk_i < 0) continue;
        const int tok0 = blk_i * compress_ratio;
        const int tok_end = ((pos + 1) < (tok0 + compress_ratio)) ? (pos + 1) : (tok0 + compress_ratio);
        for (int k = tok0; k < tok_end; ++k) {
            const size_t off = (static_cast<size_t>(k) * static_cast<size_t>(Hkv) + kv_head) *
                               static_cast<size_t>(HD);
            float dot = 0.0f;
            for (int i = 0; i < 4; ++i) {
                dot += q_reg[i] * __bfloat162float(k_cache[off + lane * 4 + i]);
            }
            for (int s = 16; s > 0; s >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, s);
            const float m_new = fmaxf(m_w, dot);
            const float alpha = (m_w > -1e30f) ? expf(m_w - m_new) : 0.0f;
            const float pv = expf(dot - m_new);
            l_w = l_w * alpha + pv;
            for (int i = 0; i < 4; ++i) {
                o_reg[i] = o_reg[i] * alpha + pv * __bfloat162float(v_cache[off + lane * 4 + i]);
            }
            m_w = m_new;
        }
    }

    __shared__ float sh_m[4];
    __shared__ float sh_l[4];
    __shared__ float sh_o[4 * 128];
    if (lane == 0) {
        sh_m[warp] = m_w;
        sh_l[warp] = l_w;
    }
    for (int i = 0; i < 4; ++i) {
        sh_o[warp * 128 + lane * 4 + i] = o_reg[i];
    }
    __syncthreads();

    if (warp == 0) {
        float m_all = -FLT_MAX;
        for (int w = 0; w < n_warps; ++w) m_all = fmaxf(m_all, sh_m[w]);
        float l_all = 0.0f;
        float o_all[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int w = 0; w < n_warps; ++w) {
            if (sh_l[w] > 0.0f) {
                const float fac = expf(sh_m[w] - m_all);
                l_all += sh_l[w] * fac;
                for (int i = 0; i < 4; ++i) {
                    o_all[i] += fac * sh_o[w * 128 + lane * 4 + i];
                }
            }
        }
        const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
        for (int i = 0; i < 4; ++i) {
            const float gv = __bfloat162float(gate[q_off + lane * 4 + i]);
            const float sig = 1.0f / (1.0f + expf(-gv));
            out[q_off + lane * 4 + i] = __float2bfloat16((o_all[i] * inv_l) * sig);
        }
    }
}

void launch_mg_kvqsa_q_norm(
    __nv_bfloat16* q_idx,
    const __nv_bfloat16* q_norm_w,
    int T,
    int idx_heads,
    int idx_dim,
    float eps,
    cudaStream_t stream) {
    if (T <= 0 || idx_heads <= 0 || idx_dim <= 0) return;
    mg_kvqsa_q_norm_kernel<<<dim3(T, idx_heads), dim3(idx_dim), 0, stream>>>(
        q_idx, q_norm_w, T, idx_heads, idx_dim, eps);
}

void launch_mg_kvqsa_k_compress(
    const __nv_bfloat16* k_raw,
    const __nv_bfloat16* k_norm_w,
    __nv_bfloat16* k_tail,
    __nv_bfloat16* blk_cache,
    __nv_bfloat16* tail_snaps,
    int T,
    int start_pos,
    int idx_dim,
    int compress_ratio,
    int max_blocks,
    float eps,
    bool save_snaps,
    cudaStream_t stream) {
    if (T <= 0 || idx_dim <= 0 || compress_ratio <= 0) return;
    mg_kvqsa_k_compress_kernel<<<dim3(1), dim3(idx_dim), 0, stream>>>(
        k_raw, k_norm_w, k_tail, blk_cache, tail_snaps,
        T, start_pos, idx_dim, compress_ratio, max_blocks, eps, save_snaps ? 1 : 0);
}

void launch_mg_kvqsa_score_blocks(
    const __nv_bfloat16* q_idx,
    const __nv_bfloat16* blk_cache,
    float* scores,
    int T,
    int start_pos,
    int max_pin0,
    int idx_heads,
    int idx_dim,
    int compress_ratio,
    int n_pin,
    cudaStream_t stream) {
    if (T <= 0 || max_pin0 <= 0) return;
    mg_kvqsa_score_blocks_kernel<<<dim3((max_pin0 + 127) / 128, T), dim3(128), 0, stream>>>(
        q_idx, blk_cache, scores, T, start_pos, max_pin0, idx_heads, idx_dim, compress_ratio, n_pin);
}

void launch_mg_kvqsa_topk_blocks(
    const float* scores,
    int32_t* selected_blocks,
    int T,
    int start_pos,
    int max_pin0,
    int compress_ratio,
    int n_sel,
    int n_pin,
    cudaStream_t stream) {
    if (T <= 0 || n_sel <= 0) return;
    mg_kvqsa_topk_blocks_kernel<<<dim3(T), dim3(256), 0, stream>>>(
        scores, selected_blocks, T, start_pos, max_pin0, compress_ratio, n_sel, n_pin);
}

void launch_mg_attn_gated_sparse(
    const __nv_bfloat16* q,
    const __nv_bfloat16* gate,
    const __nv_bfloat16* k_cache,
    const __nv_bfloat16* v_cache,
    const int32_t* sel_blocks,
    __nv_bfloat16* out,
    int T,
    int start_pos,
    int Hq,
    int Hkv,
    int HD,
    int compress_ratio,
    int n_sel,
    int n_pin,
    cudaStream_t stream) {
    if (T <= 0 || Hq <= 0 || HD != 128) return;
    mg_attn_gated_sparse_kernel<<<dim3(Hq, T), dim3(128), 0, stream>>>(
        q, gate, k_cache, v_cache, sel_blocks, out,
        T, start_pos, Hq, Hkv, HD, compress_ratio, n_sel, n_pin);
}

namespace {

__global__ void mg_bf16_logits_to_f32_softcap_kernel(
    const __nv_bfloat16* __restrict__ logits_bf16,
    float* __restrict__ logits_f32,
    int M,
    int V,
    int N_pad,
    float output_multiplier,
    float softcap) {
    const int m = blockIdx.y;
    const int v2 = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
    if (m >= M || v2 >= V) return;
    const size_t src_off = (size_t)m * (size_t)N_pad + (size_t)v2;
    const size_t dst_off = (size_t)m * (size_t)V + (size_t)v2;
    if ((V & 1) == 0 && (N_pad & 1) == 0 && v2 + 1 < V) {
        const uint32_t pair = *reinterpret_cast<const uint32_t*>(logits_bf16 + src_off);
        float2 vals = mg_bf16x2_u32_to_f32x2(pair);
        if (softcap > 0.0f) {
            const float scale = output_multiplier / softcap;
            vals.x = softcap * tanhf(vals.x * scale);
            vals.y = softcap * tanhf(vals.y * scale);
        } else if (output_multiplier != 1.0f) {
            vals.x *= output_multiplier;
            vals.y *= output_multiplier;
        }
        *reinterpret_cast<float2*>(logits_f32 + dst_off) = vals;
    } else {
        for (int k = 0; k < 2 && v2 + k < V; ++k) {
            float val = mg_bf2f(logits_bf16[src_off + (size_t)k]);
            if (softcap > 0.0f) {
                val = softcap * tanhf(val * (output_multiplier / softcap));
            } else if (output_multiplier != 1.0f) {
                val *= output_multiplier;
            }
            logits_f32[dst_off + (size_t)k] = val;
        }
    }
}

template <int G>
__global__ void mg_attn_gated_cascade_prefix_kernel(
    const __nv_bfloat16* __restrict__ q,
    __nv_bfloat16* const* __restrict__ d_k_caches,
    __nv_bfloat16* const* __restrict__ d_v_caches,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    float* __restrict__ partial_o,
    const int32_t* __restrict__ d_common_prefix_len,
    int B,
    int Hq,
    int Hkv,
    int kv_cap,
    int prefix_splits,
    int total_splits) {
    constexpr int HD = 128;
    constexpr int BK = 16;
    constexpr int B_TILE = 4;
    const int kv_head = blockIdx.x;
    const int split_id = blockIdx.y;
    const int b0 = blockIdx.z * B_TILE;
    if (kv_head >= Hkv || split_id >= prefix_splits || b0 >= B) return;

    const int b_cnt = (b0 + B_TILE <= B) ? B_TILE : (B - b0);
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int d_base = lane * 4;
    const int h = kv_head * G + wid;

    const int prefix_len = *d_common_prefix_len;
    const int raw_chunk = (prefix_len + prefix_splits - 1) / prefix_splits;
    const int aligned_chunk = (raw_chunk + BK - 1) & ~(BK - 1);
    const int chunk = (aligned_chunk > 0) ? aligned_chunk : BK;
    const int k_begin = split_id * chunk;
    const int k_end = (k_begin + chunk < prefix_len) ? (k_begin + chunk) : prefix_len;

    if (k_begin >= k_end) {
        if (lane == 0) {
            for (int bi = 0; bi < b_cnt; ++bi) {
                const size_t ml_idx = ((size_t)(b0 + bi) * (size_t)Hq + (size_t)h) * (size_t)total_splits + (size_t)split_id;
                partial_m[ml_idx] = -FLT_MAX;
                partial_l[ml_idx] = 0.0f;
            }
        }
        return;
    }

    const float scale = rsqrtf((float)HD);
    float q_reg[B_TILE][4];
    float o_reg[B_TILE][4];
    float m_w[B_TILE];
    float l_w[B_TILE];
    #pragma unroll
    for (int bi = 0; bi < B_TILE; ++bi) {
        if (bi < b_cnt) {
            const size_t q_off = ((size_t)(b0 + bi) * (size_t)Hq + (size_t)h) * (size_t)HD + (size_t)d_base;
            const uint2 qv = *reinterpret_cast<const uint2*>(q + q_off);
            const float2 qf0 = mg_bf16x2_u32_to_f32x2(qv.x);
            const float2 qf1 = mg_bf16x2_u32_to_f32x2(qv.y);
            q_reg[bi][0] = qf0.x; q_reg[bi][1] = qf0.y;
            q_reg[bi][2] = qf1.x; q_reg[bi][3] = qf1.y;
        } else {
            q_reg[bi][0] = 0.0f; q_reg[bi][1] = 0.0f;
            q_reg[bi][2] = 0.0f; q_reg[bi][3] = 0.0f;
        }
        o_reg[bi][0] = 0.0f; o_reg[bi][1] = 0.0f;
        o_reg[bi][2] = 0.0f; o_reg[bi][3] = 0.0f;
        m_w[bi] = -FLT_MAX;
        l_w[bi] = 0.0f;
    }

    const __nv_bfloat16* kc = d_k_caches[0];
    const __nv_bfloat16* vc = d_v_caches[0];
    __shared__ __align__(16) __nv_bfloat16 sh_k[BK][HD];
    __shared__ __align__(16) __nv_bfloat16 sh_v[BK][HD];

    for (int kb = k_begin; kb < k_end; kb += BK) {
        const int tile_len = (kb + BK <= k_end) ? BK : (k_end - kb);
        for (int idx = threadIdx.x; idx < tile_len * (HD / 8); idx += G * 32) {
            const int tk = idx >> 4;
            const int c8 = (idx & 15) << 3;
            const int slot_k = (kb + tk) % kv_cap;
            const size_t base = ((size_t)slot_k * (size_t)Hkv + (size_t)kv_head) * (size_t)HD + (size_t)c8;
            *reinterpret_cast<uint4*>(&sh_k[tk][c8]) = *reinterpret_cast<const uint4*>(kc + base);
            *reinterpret_cast<uint4*>(&sh_v[tk][c8]) = *reinterpret_cast<const uint4*>(vc + base);
        }
        __syncthreads();

        for (int tk = 0; tk < tile_len; ++tk) {
            const uint2 kv = *reinterpret_cast<const uint2*>(&sh_k[tk][d_base]);
            const float2 kf0 = mg_bf16x2_u32_to_f32x2(kv.x);
            const float2 kf1 = mg_bf16x2_u32_to_f32x2(kv.y);
            const uint2 vv = *reinterpret_cast<const uint2*>(&sh_v[tk][d_base]);
            const float2 vf0 = mg_bf16x2_u32_to_f32x2(vv.x);
            const float2 vf1 = mg_bf16x2_u32_to_f32x2(vv.y);

            #pragma unroll
            for (int bi = 0; bi < B_TILE; ++bi) {
                float dot = fmaf(q_reg[bi][0], kf0.x,
                            fmaf(q_reg[bi][1], kf0.y,
                            fmaf(q_reg[bi][2], kf1.x, q_reg[bi][3] * kf1.y)));
                dot = mg_warp_sum(dot) * scale;
                const float m_new = fmaxf(m_w[bi], dot);
                const float alpha = (l_w[bi] > 0.0f) ? expf(m_w[bi] - m_new) : 0.0f;
                const float p = expf(dot - m_new);
                l_w[bi] = l_w[bi] * alpha + p;
                o_reg[bi][0] = fmaf(p, vf0.x, o_reg[bi][0] * alpha);
                o_reg[bi][1] = fmaf(p, vf0.y, o_reg[bi][1] * alpha);
                o_reg[bi][2] = fmaf(p, vf1.x, o_reg[bi][2] * alpha);
                o_reg[bi][3] = fmaf(p, vf1.y, o_reg[bi][3] * alpha);
                m_w[bi] = m_new;
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int bi = 0; bi < B_TILE; ++bi) {
        if (bi < b_cnt) {
            const size_t ml_idx = ((size_t)(b0 + bi) * (size_t)Hq + (size_t)h) * (size_t)total_splits + (size_t)split_id;
            float4 ov = make_float4(o_reg[bi][0], o_reg[bi][1], o_reg[bi][2], o_reg[bi][3]);
            *reinterpret_cast<float4*>(partial_o + ml_idx * (size_t)HD + (size_t)d_base) = ov;
            if (lane == 0) {
                partial_m[ml_idx] = m_w[bi];
                partial_l[ml_idx] = l_w[bi];
            }
        }
    }
}

template <int HPW>
__global__ void mg_attn_gated_cascade_suffix_kernel(
    const __nv_bfloat16* __restrict__ q,
    __nv_bfloat16* const* __restrict__ d_k_caches,
    __nv_bfloat16* const* __restrict__ d_v_caches,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    float* __restrict__ partial_o,
    const int32_t* __restrict__ d_positions,
    const int32_t* __restrict__ d_common_prefix_len,
    int B,
    int Hq,
    int Hkv,
    int kv_cap,
    int suffix_split_id,
    int total_splits) {
    constexpr int HD = 128;
    constexpr int BK = 16;
    constexpr int NWARPS = 4;
    const int kv_head = blockIdx.x;
    const int b = blockIdx.y;
    if (kv_head >= Hkv || b >= B) return;

    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int d_base = lane * 4;
    const int h_base = kv_head * (NWARPS * HPW) + wid * HPW;

    const int pos = d_positions[b];
    int k_begin = *d_common_prefix_len;
    if (k_begin < 0) k_begin = 0;
    const int k_end = (pos >= 0) ? (pos + 1) : 0;

    if (k_begin >= k_end) {
        if (lane == 0) {
            #pragma unroll
            for (int hi = 0; hi < HPW; ++hi) {
                const int h = h_base + hi;
                const size_t ml_idx = ((size_t)b * (size_t)Hq + (size_t)h) * (size_t)total_splits + (size_t)suffix_split_id;
                partial_m[ml_idx] = -FLT_MAX;
                partial_l[ml_idx] = 0.0f;
            }
        }
        return;
    }

    const float scale = rsqrtf((float)HD);
    float q_reg[HPW][4];
    float o_reg[HPW][4];
    float m_w[HPW];
    float l_w[HPW];
    #pragma unroll
    for (int hi = 0; hi < HPW; ++hi) {
        const int h = h_base + hi;
        const size_t q_off = ((size_t)b * (size_t)Hq + (size_t)h) * (size_t)HD + (size_t)d_base;
        const uint2 qv = *reinterpret_cast<const uint2*>(q + q_off);
        const float2 qf0 = mg_bf16x2_u32_to_f32x2(qv.x);
        const float2 qf1 = mg_bf16x2_u32_to_f32x2(qv.y);
        q_reg[hi][0] = qf0.x; q_reg[hi][1] = qf0.y;
        q_reg[hi][2] = qf1.x; q_reg[hi][3] = qf1.y;
        o_reg[hi][0] = 0.0f; o_reg[hi][1] = 0.0f;
        o_reg[hi][2] = 0.0f; o_reg[hi][3] = 0.0f;
        m_w[hi] = -FLT_MAX;
        l_w[hi] = 0.0f;
    }

    const __nv_bfloat16* kc = d_k_caches[b];
    const __nv_bfloat16* vc = d_v_caches[b];
    __shared__ __align__(16) __nv_bfloat16 sh_k[BK][HD];
    __shared__ __align__(16) __nv_bfloat16 sh_v[BK][HD];

    for (int kb = k_begin; kb < k_end; kb += BK) {
        const int tile_len = (kb + BK <= k_end) ? BK : (k_end - kb);
        for (int idx = threadIdx.x; idx < tile_len * (HD / 8); idx += NWARPS * 32) {
            const int tk = idx >> 4;
            const int c8 = (idx & 15) << 3;
            const int slot_k = (kb + tk) % kv_cap;
            const size_t base = ((size_t)slot_k * (size_t)Hkv + (size_t)kv_head) * (size_t)HD + (size_t)c8;
            *reinterpret_cast<uint4*>(&sh_k[tk][c8]) = *reinterpret_cast<const uint4*>(kc + base);
            *reinterpret_cast<uint4*>(&sh_v[tk][c8]) = *reinterpret_cast<const uint4*>(vc + base);
        }
        __syncthreads();

        for (int tk = 0; tk < tile_len; ++tk) {
            const uint2 kv = *reinterpret_cast<const uint2*>(&sh_k[tk][d_base]);
            const float2 kf0 = mg_bf16x2_u32_to_f32x2(kv.x);
            const float2 kf1 = mg_bf16x2_u32_to_f32x2(kv.y);
            const uint2 vv = *reinterpret_cast<const uint2*>(&sh_v[tk][d_base]);
            const float2 vf0 = mg_bf16x2_u32_to_f32x2(vv.x);
            const float2 vf1 = mg_bf16x2_u32_to_f32x2(vv.y);

            #pragma unroll
            for (int hi = 0; hi < HPW; ++hi) {
                float dot = fmaf(q_reg[hi][0], kf0.x,
                            fmaf(q_reg[hi][1], kf0.y,
                            fmaf(q_reg[hi][2], kf1.x, q_reg[hi][3] * kf1.y)));
                dot = mg_warp_sum(dot) * scale;
                const float m_new = fmaxf(m_w[hi], dot);
                const float alpha = (l_w[hi] > 0.0f) ? expf(m_w[hi] - m_new) : 0.0f;
                const float p = expf(dot - m_new);
                l_w[hi] = l_w[hi] * alpha + p;
                o_reg[hi][0] = fmaf(p, vf0.x, o_reg[hi][0] * alpha);
                o_reg[hi][1] = fmaf(p, vf0.y, o_reg[hi][1] * alpha);
                o_reg[hi][2] = fmaf(p, vf1.x, o_reg[hi][2] * alpha);
                o_reg[hi][3] = fmaf(p, vf1.y, o_reg[hi][3] * alpha);
                m_w[hi] = m_new;
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int hi = 0; hi < HPW; ++hi) {
        const int h = h_base + hi;
        const size_t ml_idx = ((size_t)b * (size_t)Hq + (size_t)h) * (size_t)total_splits + (size_t)suffix_split_id;
        float4 ov = make_float4(o_reg[hi][0], o_reg[hi][1], o_reg[hi][2], o_reg[hi][3]);
        *reinterpret_cast<float4*>(partial_o + ml_idx * (size_t)HD + (size_t)d_base) = ov;
        if (lane == 0) {
            partial_m[ml_idx] = m_w[hi];
            partial_l[ml_idx] = l_w[hi];
        }
    }
}

__device__ __forceinline__ float mg_pf_sign(uint32_t d, uint32_t round) {
    uint32_t h = (d + round * 131u) * 0x9E3779B1u;
    h ^= h >> 15;
    h *= 0x85EBCA6Bu;
    h ^= h >> 13;
    return (h & 1u) ? 1.0f : -1.0f;
}

__device__ __forceinline__ void mg_pf_fwht128_warp(float v[4], int lane) {
    const float a0 = v[0] + v[1];
    const float a1 = v[0] - v[1];
    const float a2 = v[2] + v[3];
    const float a3 = v[2] - v[3];
    v[0] = a0 + a2;
    v[1] = a1 + a3;
    v[2] = a0 - a2;
    v[3] = a1 - a3;
    #pragma unroll
    for (int s = 0; s < 5; ++s) {
        const int mask = 1 << s;
        const float o0 = __shfl_xor_sync(0xffffffffu, v[0], mask);
        const float o1 = __shfl_xor_sync(0xffffffffu, v[1], mask);
        const float o2 = __shfl_xor_sync(0xffffffffu, v[2], mask);
        const float o3 = __shfl_xor_sync(0xffffffffu, v[3], mask);
        if ((lane & mask) == 0) {
            v[0] += o0; v[1] += o1; v[2] += o2; v[3] += o3;
        } else {
            v[0] = o0 - v[0]; v[1] = o1 - v[1]; v[2] = o2 - v[2]; v[3] = o3 - v[3];
        }
    }
    v[0] *= kPinForgeInvSqrt128;
    v[1] *= kPinForgeInvSqrt128;
    v[2] *= kPinForgeInvSqrt128;
    v[3] *= kPinForgeInvSqrt128;
}

__device__ __forceinline__ void mg_pf_rotate128_warp(float v[4], int lane) {
    const uint32_t base = static_cast<uint32_t>(lane) * 4u;
    #pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) v[j] *= mg_pf_sign(base + j, 0u);
    mg_pf_fwht128_warp(v, lane);
    #pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) v[j] *= mg_pf_sign(base + j, 1u);
    mg_pf_fwht128_warp(v, lane);
}

__device__ __forceinline__ void mg_pf_unrotate128_warp(float v[4], int lane) {
    const uint32_t base = static_cast<uint32_t>(lane) * 4u;
    mg_pf_fwht128_warp(v, lane);
    #pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) v[j] *= mg_pf_sign(base + j, 1u);
    mg_pf_fwht128_warp(v, lane);
    #pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) v[j] *= mg_pf_sign(base + j, 0u);
}

__device__ __forceinline__ uint8_t mg_pf_quantize4_warp(const float y[4], float inv_sigma, float& out_scale) {
    uint32_t b1 = 0u;
    uint32_t b2 = 0u;
    float num = 0.0f;
    float den = 0.0f;
    #pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        const float vn = y[j] * inv_sigma;
        const uint32_t idx = (vn >= 0.0f) ? ((vn >= kPinForgeLm2Thresholds[2]) ? 3u : 2u)
                                          : ((vn >= kPinForgeLm2Thresholds[0]) ? 1u : 0u);
        if (idx >= 2u) b1 |= (1u << j);
        if ((idx & 1u) != 0u) b2 |= (1u << j);
        const float c = ((idx >= 2u) ? kPinForgeAlpha1 : -kPinForgeAlpha1) +
                        (((idx & 1u) != 0u) ? kPinForgeAlpha2 : -kPinForgeAlpha2);
        num = fmaf(y[j], c, num);
        den = fmaf(c, c, den);
    }
    const float total_num = mg_warp_sum(num);
    const float total_den = mg_warp_sum(den);
    out_scale = (total_den > 1e-12f) ? (total_num / total_den) : 0.0f;
    return static_cast<uint8_t>(b1 | (b2 << 4));
}

__device__ __forceinline__ void mg_pf_decode4_nolu(uint8_t pk, float out[4]) {
    out[0] = ((pk & 1u) ? kPinForgeAlpha1 : -kPinForgeAlpha1) + ((pk & 16u) ? kPinForgeAlpha2 : -kPinForgeAlpha2);
    out[1] = ((pk & 2u) ? kPinForgeAlpha1 : -kPinForgeAlpha1) + ((pk & 32u) ? kPinForgeAlpha2 : -kPinForgeAlpha2);
    out[2] = ((pk & 4u) ? kPinForgeAlpha1 : -kPinForgeAlpha1) + ((pk & 64u) ? kPinForgeAlpha2 : -kPinForgeAlpha2);
    out[3] = ((pk & 8u) ? kPinForgeAlpha1 : -kPinForgeAlpha1) + ((pk & 128u) ? kPinForgeAlpha2 : -kPinForgeAlpha2);
}

__global__ void mg_gather_pinforge_ptrs_kernel(
    const int32_t* __restrict__ d_batch_slots,
    uint8_t* const* __restrict__ d_slot_k_i2,
    uint8_t* const* __restrict__ d_slot_v_i2,
    __half* const* __restrict__ d_slot_k_sc,
    __half* const* __restrict__ d_slot_v_sc,
    __half* const* __restrict__ d_slot_mu_k,
    uint8_t** __restrict__ d_batch_k_i2,
    uint8_t** __restrict__ d_batch_v_i2,
    __half** __restrict__ d_batch_k_sc,
    __half** __restrict__ d_batch_v_sc,
    __half** __restrict__ d_batch_mu_k,
    int B,
    int layer_begin,
    int layer_end,
    int num_layers) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int n_layers = layer_end - layer_begin + 1;
    if (idx >= n_layers * B) return;
    const int l = layer_begin + (idx / B);
    const int b = idx % B;
    const int sid = d_batch_slots[b];
    const size_t src = (size_t)sid * (size_t)num_layers + (size_t)l;
    const size_t dst = (size_t)l * (size_t)B + (size_t)b;
    d_batch_k_i2[dst] = d_slot_k_i2[src];
    d_batch_v_i2[dst] = d_slot_v_i2[src];
    d_batch_k_sc[dst] = d_slot_k_sc[src];
    d_batch_v_sc[dst] = d_slot_v_sc[src];
    d_batch_mu_k[dst] = d_slot_mu_k[src];
}

__global__ void mg_pinforge_compute_mu_k_kernel(
    const __nv_bfloat16* __restrict__ k_in,
    __half* __restrict__ mu_k_out,
    int T,
    int Hkv,
    float eps) {
    constexpr int HD = 128;
    const int h = blockIdx.x;
    const int lane = threadIdx.x & 31;
    if (h >= Hkv || T <= 0) return;

    float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int d_base = lane * 4;
    for (int t = 0; t < T; ++t) {
        const size_t off = ((size_t)t * (size_t)Hkv + (size_t)h) * (size_t)HD + (size_t)d_base;
        const uint2 kv = *reinterpret_cast<const uint2*>(k_in + off);
        const float2 kf0 = mg_bf16x2_u32_to_f32x2(kv.x);
        const float2 kf1 = mg_bf16x2_u32_to_f32x2(kv.y);
        float k_ss = kf0.x * kf0.x + kf0.y * kf0.y + kf1.x * kf1.x + kf1.y * kf1.y;
        k_ss = mg_warp_sum(k_ss);
        const float inv_rms = rsqrtf(k_ss * (1.0f / 128.0f) + eps);
        sum[0] += kf0.x * inv_rms;
        sum[1] += kf0.y * inv_rms;
        sum[2] += kf1.x * inv_rms;
        sum[3] += kf1.y * inv_rms;
    }
    const float inv_t = 1.0f / (float)T;
    __half* dst = mu_k_out + (size_t)h * (size_t)HD + (size_t)d_base;
    dst[0] = __float2half(sum[0] * inv_t);
    dst[1] = __float2half(sum[1] * inv_t);
    dst[2] = __float2half(sum[2] * inv_t);
    dst[3] = __float2half(sum[3] * inv_t);
}

template <bool IS_BATCH>
__global__ void mg_pinforge_qk_norm_encode_kv_kernel(
    __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    uint8_t* __restrict__ k_i2,
    uint8_t* __restrict__ v_i2,
    __half* __restrict__ k_sc,
    __half* __restrict__ v_sc,
    const __half* __restrict__ mu_k,
    uint8_t* const* __restrict__ d_k_i2,
    uint8_t* const* __restrict__ d_v_i2,
    __half* const* __restrict__ d_k_sc,
    __half* const* __restrict__ d_v_sc,
    __half* const* __restrict__ d_mu_k,
    const int32_t* __restrict__ d_positions,
    int start_pos_fallback,
    int rows,
    int Hq,
    int Hkv,
    int kv_cap,
    float eps,
    float qk_scale_factor) {
    constexpr int HD = 128;
    const int head_idx = blockIdx.x;
    const int r = blockIdx.y;
    const int lane = threadIdx.x & 31;
    if (r >= rows || head_idx >= Hq + Hkv) return;

    const int d_base = lane * 4;
    if (head_idx < Hq) {
        const size_t q_off = ((size_t)r * (size_t)Hq + (size_t)head_idx) * (size_t)HD + (size_t)d_base;
        const uint2 qv = *reinterpret_cast<const uint2*>(q + q_off);
        const float2 qf0 = mg_bf16x2_u32_to_f32x2(qv.x);
        const float2 qf1 = mg_bf16x2_u32_to_f32x2(qv.y);
        float q_ss = qf0.x * qf0.x + qf0.y * qf0.y + qf1.x * qf1.x + qf1.y * qf1.y;
        q_ss = mg_warp_sum(q_ss);
        const float sc = rsqrtf(q_ss * (1.0f / 128.0f) + eps) * qk_scale_factor;
        uint2 ov;
        ov.x = mg_pack_bf16x2(qf0.x * sc, qf0.y * sc);
        ov.y = mg_pack_bf16x2(qf1.x * sc, qf1.y * sc);
        *reinterpret_cast<uint2*>(q + q_off) = ov;
        return;
    }

    const int h = head_idx - Hq;
    const int pos = IS_BATCH ? d_positions[r] : ((d_positions ? *d_positions : start_pos_fallback) + r);
    const int slot_pos = pos % kv_cap;
    const size_t in_off = ((size_t)r * (size_t)Hkv + (size_t)h) * (size_t)HD + (size_t)d_base;
    const uint2 kv_u = *reinterpret_cast<const uint2*>(k_in + in_off);
    const float2 kf0 = mg_bf16x2_u32_to_f32x2(kv_u.x);
    const float2 kf1 = mg_bf16x2_u32_to_f32x2(kv_u.y);
    float k_ss = kf0.x * kf0.x + kf0.y * kf0.y + kf1.x * kf1.x + kf1.y * kf1.y;
    k_ss = mg_warp_sum(k_ss);
    const float k_inv_rms = rsqrtf(k_ss * (1.0f / 128.0f) + eps);

    const __half* mu_ptr = (IS_BATCH ? d_mu_k[r] : mu_k) + (size_t)h * (size_t)HD + (size_t)d_base;
    float kv[4];
    kv[0] = kf0.x * k_inv_rms - __half2float(mu_ptr[0]);
    kv[1] = kf0.y * k_inv_rms - __half2float(mu_ptr[1]);
    kv[2] = kf1.x * k_inv_rms - __half2float(mu_ptr[2]);
    kv[3] = kf1.y * k_inv_rms - __half2float(mu_ptr[3]);

    const uint2 vv_u = *reinterpret_cast<const uint2*>(v_in + in_off);
    const float2 vf0 = mg_bf16x2_u32_to_f32x2(vv_u.x);
    const float2 vf1 = mg_bf16x2_u32_to_f32x2(vv_u.y);
    float vv[4] = {vf0.x, vf0.y, vf1.x, vf1.y};

    mg_pf_rotate128_warp(kv, lane);
    mg_pf_rotate128_warp(vv, lane);

    const float k_en = mg_warp_sum(kv[0] * kv[0] + kv[1] * kv[1] + kv[2] * kv[2] + kv[3] * kv[3]);
    const float v_en = mg_warp_sum(vv[0] * vv[0] + vv[1] * vv[1] + vv[2] * vv[2] + vv[3] * vv[3]);
    const float k_inv_sig = rsqrtf(k_en * (1.0f / 128.0f) + 1e-12f);
    const float v_inv_sig = rsqrtf(v_en * (1.0f / 128.0f) + 1e-12f);

    float ks = 0.0f;
    float vs = 0.0f;
    const uint8_t k_pk = mg_pf_quantize4_warp(kv, k_inv_sig, ks);
    const uint8_t v_pk = mg_pf_quantize4_warp(vv, v_inv_sig, vs);

    uint8_t* ki2 = IS_BATCH ? d_k_i2[r] : k_i2;
    uint8_t* vi2 = IS_BATCH ? d_v_i2[r] : v_i2;
    __half* ksc = IS_BATCH ? d_k_sc[r] : k_sc;
    __half* vsc = IS_BATCH ? d_v_sc[r] : v_sc;

    const size_t tok_idx = (size_t)slot_pos * (size_t)Hkv + (size_t)h;
    ki2[tok_idx * 32u + (size_t)lane] = k_pk;
    vi2[tok_idx * 32u + (size_t)lane] = v_pk;
    if (lane == 0) {
        ksc[tok_idx] = __float2half(ks);
        vsc[tok_idx] = __float2half(vs);
    }
}

template <int HPW, bool IS_BATCH>
__global__ void mg_pinforge_attn_gated_gqa_splitk_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ gate,
    const uint8_t* __restrict__ k_i2,
    const uint8_t* __restrict__ v_i2,
    const __half* __restrict__ k_sc,
    const __half* __restrict__ v_sc,
    uint8_t* const* __restrict__ d_k_i2,
    uint8_t* const* __restrict__ d_v_i2,
    __half* const* __restrict__ d_k_sc,
    __half* const* __restrict__ d_v_sc,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    float* __restrict__ partial_o,
    const int32_t* __restrict__ d_positions,
    int start_pos_fallback,
    int rows,
    int Hq,
    int Hkv,
    int kv_cap,
    int num_splits) {
    constexpr int HD = 128;
    constexpr int BK = 16;
    constexpr int NWARPS = 4;
    const int kv_head = blockIdx.x;
    const int split_id = blockIdx.y;
    const int b = blockIdx.z;
    if (kv_head >= Hkv || split_id >= num_splits || b >= rows) return;

    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int d_base = lane * 4;
    const int h_base = kv_head * (NWARPS * HPW) + wid * HPW;

    const int pos = IS_BATCH ? d_positions[b] : ((d_positions ? *d_positions : start_pos_fallback) + b);
    const uint8_t* ki2 = IS_BATCH ? d_k_i2[b] : k_i2;
    const uint8_t* vi2 = IS_BATCH ? d_v_i2[b] : v_i2;
    const __half* ksc = IS_BATCH ? d_k_sc[b] : k_sc;
    const __half* vsc = IS_BATCH ? d_v_sc[b] : v_sc;

    const int k_all_end = (pos >= 0) ? (pos + 1) : 0;
    const int raw_chunk = (k_all_end + num_splits - 1) / num_splits;
    const int aligned_chunk = (raw_chunk + BK - 1) & ~(BK - 1);
    const int chunk = (aligned_chunk > 0) ? aligned_chunk : BK;
    const int k_begin = split_id * chunk;
    const int k_end = (k_begin + chunk < k_all_end) ? (k_begin + chunk) : k_all_end;

    if (k_begin >= k_end) {
        if (num_splits > 1) {
            if (lane == 0) {
                #pragma unroll
                for (int hi = 0; hi < HPW; ++hi) {
                    const int h = h_base + hi;
                    const size_t ml_idx = ((size_t)b * (size_t)Hq + (size_t)h) * (size_t)num_splits + (size_t)split_id;
                    partial_m[ml_idx] = -FLT_MAX;
                    partial_l[ml_idx] = 0.0f;
                }
            }
        } else {
            const uint2 z = make_uint2(0u, 0u);
            #pragma unroll
            for (int hi = 0; hi < HPW; ++hi) {
                const int h = h_base + hi;
                const size_t q_off = ((size_t)b * (size_t)Hq + (size_t)h) * (size_t)HD + (size_t)d_base;
                *reinterpret_cast<uint2*>(out + q_off) = z;
            }
        }
        return;
    }

    const float scale = rsqrtf((float)HD);
    float q_reg[HPW][4];
    float o_reg[HPW][4];
    float m_w[HPW];
    float l_w[HPW];
    #pragma unroll
    for (int hi = 0; hi < HPW; ++hi) {
        const int h = h_base + hi;
        const size_t q_off = ((size_t)b * (size_t)Hq + (size_t)h) * (size_t)HD + (size_t)d_base;
        const uint2 qv = *reinterpret_cast<const uint2*>(q + q_off);
        const float2 qf0 = mg_bf16x2_u32_to_f32x2(qv.x);
        const float2 qf1 = mg_bf16x2_u32_to_f32x2(qv.y);
        q_reg[hi][0] = qf0.x; q_reg[hi][1] = qf0.y;
        q_reg[hi][2] = qf1.x; q_reg[hi][3] = qf1.y;
        mg_pf_rotate128_warp(q_reg[hi], lane);
        o_reg[hi][0] = 0.0f; o_reg[hi][1] = 0.0f;
        o_reg[hi][2] = 0.0f; o_reg[hi][3] = 0.0f;
        m_w[hi] = -FLT_MAX;
        l_w[hi] = 0.0f;
    }

    __shared__ __align__(16) uint8_t sh_ki2[BK][32];
    __shared__ __align__(16) uint8_t sh_vi2[BK][32];
    __shared__ float sh_ksc[BK];
    __shared__ float sh_vsc[BK];

    for (int kb = k_begin; kb < k_end; kb += BK) {
        const int tile_len = (kb + BK <= k_end) ? BK : (k_end - kb);
        for (int idx = threadIdx.x; idx < tile_len * 2; idx += NWARPS * 32) {
            const int tk = idx >> 1;
            const int half_off = (idx & 1) << 4;
            const int slot_k = (kb + tk) % kv_cap;
            const size_t tok_idx = (size_t)slot_k * (size_t)Hkv + (size_t)kv_head;
            *reinterpret_cast<uint4*>(&sh_ki2[tk][half_off]) =
                *reinterpret_cast<const uint4*>(ki2 + tok_idx * 32u + (size_t)half_off);
            *reinterpret_cast<uint4*>(&sh_vi2[tk][half_off]) =
                *reinterpret_cast<const uint4*>(vi2 + tok_idx * 32u + (size_t)half_off);
            if (half_off == 0) {
                sh_ksc[tk] = __half2float(ksc[tok_idx]);
                sh_vsc[tk] = __half2float(vsc[tok_idx]);
            }
        }
        __syncthreads();

        for (int tk = 0; tk < tile_len; ++tk) {
            float kv[4];
            float vv[4];
            mg_pf_decode4_nolu(sh_ki2[tk][lane], kv);
            mg_pf_decode4_nolu(sh_vi2[tk][lane], vv);
            const float ks = sh_ksc[tk] * scale;
            const float vs = sh_vsc[tk];
            vv[0] *= vs; vv[1] *= vs; vv[2] *= vs; vv[3] *= vs;

            #pragma unroll
            for (int hi = 0; hi < HPW; ++hi) {
                float dot = fmaf(q_reg[hi][0], kv[0],
                            fmaf(q_reg[hi][1], kv[1],
                            fmaf(q_reg[hi][2], kv[2], q_reg[hi][3] * kv[3])));
                dot = mg_warp_sum(dot) * ks;
                const float m_new = fmaxf(m_w[hi], dot);
                const float alpha = (l_w[hi] > 0.0f) ? expf(m_w[hi] - m_new) : 0.0f;
                const float p = expf(dot - m_new);
                l_w[hi] = l_w[hi] * alpha + p;
                o_reg[hi][0] = fmaf(p, vv[0], o_reg[hi][0] * alpha);
                o_reg[hi][1] = fmaf(p, vv[1], o_reg[hi][1] * alpha);
                o_reg[hi][2] = fmaf(p, vv[2], o_reg[hi][2] * alpha);
                o_reg[hi][3] = fmaf(p, vv[3], o_reg[hi][3] * alpha);
                m_w[hi] = m_new;
            }
        }
        __syncthreads();
    }

    if (num_splits == 1) {
        #pragma unroll
        for (int hi = 0; hi < HPW; ++hi) {
            const int h = h_base + hi;
            const float inv_l = (l_w[hi] > 0.0f) ? (1.0f / l_w[hi]) : 0.0f;
            o_reg[hi][0] *= inv_l; o_reg[hi][1] *= inv_l;
            o_reg[hi][2] *= inv_l; o_reg[hi][3] *= inv_l;
            mg_pf_unrotate128_warp(o_reg[hi], lane);
            const size_t q_off = ((size_t)b * (size_t)Hq + (size_t)h) * (size_t)HD + (size_t)d_base;
            const uint2 gv = *reinterpret_cast<const uint2*>(gate + q_off);
            const float2 gf0 = mg_bf16x2_u32_to_f32x2(gv.x);
            const float2 gf1 = mg_bf16x2_u32_to_f32x2(gv.y);
            const float s0 = 1.0f / (1.0f + expf(-gf0.x));
            const float s1 = 1.0f / (1.0f + expf(-gf0.y));
            const float s2 = 1.0f / (1.0f + expf(-gf1.x));
            const float s3 = 1.0f / (1.0f + expf(-gf1.y));
            uint2 ov;
            ov.x = mg_pack_bf16x2(o_reg[hi][0] * s0, o_reg[hi][1] * s1);
            ov.y = mg_pack_bf16x2(o_reg[hi][2] * s2, o_reg[hi][3] * s3);
            *reinterpret_cast<uint2*>(out + q_off) = ov;
        }
    } else {
        #pragma unroll
        for (int hi = 0; hi < HPW; ++hi) {
            const int h = h_base + hi;
            const size_t ml_idx = ((size_t)b * (size_t)Hq + (size_t)h) * (size_t)num_splits + (size_t)split_id;
            float4 ov = make_float4(o_reg[hi][0], o_reg[hi][1], o_reg[hi][2], o_reg[hi][3]);
            *reinterpret_cast<float4*>(partial_o + ml_idx * (size_t)HD + (size_t)d_base) = ov;
            if (lane == 0) {
                partial_m[ml_idx] = m_w[hi];
                partial_l[ml_idx] = l_w[hi];
            }
        }
    }
}

template <int G>
__global__ void mg_pinforge_attn_gated_cascade_prefix_kernel(
    const __nv_bfloat16* __restrict__ q,
    uint8_t* const* __restrict__ d_k_i2,
    uint8_t* const* __restrict__ d_v_i2,
    __half* const* __restrict__ d_k_sc,
    __half* const* __restrict__ d_v_sc,
    __half* const* __restrict__ d_mu_k,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    float* __restrict__ partial_o,
    const int32_t* __restrict__ d_common_prefix_len,
    int B,
    int Hq,
    int Hkv,
    int kv_cap,
    int prefix_splits,
    int total_splits) {
    constexpr int HD = 128;
    constexpr int BK = 16;
    constexpr int B_TILE = 4;
    const int kv_head = blockIdx.x;
    const int split_id = blockIdx.y;
    const int b0 = blockIdx.z * B_TILE;
    if (kv_head >= Hkv || split_id >= prefix_splits || b0 >= B) return;

    const int b_cnt = (b0 + B_TILE <= B) ? B_TILE : (B - b0);
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int d_base = lane * 4;
    const int h = kv_head * G + wid;

    const int prefix_len = *d_common_prefix_len;
    const int raw_chunk = (prefix_len + prefix_splits - 1) / prefix_splits;
    const int aligned_chunk = (raw_chunk + BK - 1) & ~(BK - 1);
    const int chunk = (aligned_chunk > 0) ? aligned_chunk : BK;
    const int k_begin = split_id * chunk;
    const int k_end = (k_begin + chunk < prefix_len) ? (k_begin + chunk) : prefix_len;

    if (k_begin >= k_end) {
        if (lane == 0) {
            for (int bi = 0; bi < b_cnt; ++bi) {
                const size_t ml_idx = ((size_t)(b0 + bi) * (size_t)Hq + (size_t)h) * (size_t)total_splits + (size_t)split_id;
                partial_m[ml_idx] = -FLT_MAX;
                partial_l[ml_idx] = 0.0f;
            }
        }
        return;
    }

    const float scale = rsqrtf((float)HD);
    const __half* mu0_ptr = d_mu_k[0] + (size_t)kv_head * (size_t)HD + (size_t)d_base;
    const float mu0[4] = {
        __half2float(mu0_ptr[0]), __half2float(mu0_ptr[1]),
        __half2float(mu0_ptr[2]), __half2float(mu0_ptr[3])
    };
    float q_reg[B_TILE][4];
    float q_mu_bias[B_TILE];
    float o_reg[B_TILE][4];
    float m_w[B_TILE];
    float l_w[B_TILE];
    #pragma unroll
    for (int bi = 0; bi < B_TILE; ++bi) {
        if (bi < b_cnt) {
            const size_t q_off = ((size_t)(b0 + bi) * (size_t)Hq + (size_t)h) * (size_t)HD + (size_t)d_base;
            const uint2 qv = *reinterpret_cast<const uint2*>(q + q_off);
            const float2 qf0 = mg_bf16x2_u32_to_f32x2(qv.x);
            const float2 qf1 = mg_bf16x2_u32_to_f32x2(qv.y);
            q_reg[bi][0] = qf0.x; q_reg[bi][1] = qf0.y;
            q_reg[bi][2] = qf1.x; q_reg[bi][3] = qf1.y;
            q_mu_bias[bi] = mg_warp_sum(
                fmaf(q_reg[bi][0], mu0[0],
                fmaf(q_reg[bi][1], mu0[1],
                fmaf(q_reg[bi][2], mu0[2], q_reg[bi][3] * mu0[3])))) * scale;
            mg_pf_rotate128_warp(q_reg[bi], lane);
        } else {
            q_reg[bi][0] = 0.0f; q_reg[bi][1] = 0.0f;
            q_reg[bi][2] = 0.0f; q_reg[bi][3] = 0.0f;
            q_mu_bias[bi] = 0.0f;
        }
        o_reg[bi][0] = 0.0f; o_reg[bi][1] = 0.0f;
        o_reg[bi][2] = 0.0f; o_reg[bi][3] = 0.0f;
        m_w[bi] = -FLT_MAX;
        l_w[bi] = 0.0f;
    }

    const uint8_t* ki2 = d_k_i2[0];
    const uint8_t* vi2 = d_v_i2[0];
    const __half* ksc = d_k_sc[0];
    const __half* vsc = d_v_sc[0];
    __shared__ __align__(16) uint8_t sh_ki2[BK][32];
    __shared__ __align__(16) uint8_t sh_vi2[BK][32];
    __shared__ float sh_ksc[BK];
    __shared__ float sh_vsc[BK];

    for (int kb = k_begin; kb < k_end; kb += BK) {
        const int tile_len = (kb + BK <= k_end) ? BK : (k_end - kb);
        for (int idx = threadIdx.x; idx < tile_len * 2; idx += G * 32) {
            const int tk = idx >> 1;
            const int half_off = (idx & 1) << 4;
            const int slot_k = (kb + tk) % kv_cap;
            const size_t tok_idx = (size_t)slot_k * (size_t)Hkv + (size_t)kv_head;
            *reinterpret_cast<uint4*>(&sh_ki2[tk][half_off]) =
                *reinterpret_cast<const uint4*>(ki2 + tok_idx * 32u + (size_t)half_off);
            *reinterpret_cast<uint4*>(&sh_vi2[tk][half_off]) =
                *reinterpret_cast<const uint4*>(vi2 + tok_idx * 32u + (size_t)half_off);
            if (half_off == 0) {
                sh_ksc[tk] = __half2float(ksc[tok_idx]);
                sh_vsc[tk] = __half2float(vsc[tok_idx]);
            }
        }
        __syncthreads();

        for (int tk = 0; tk < tile_len; ++tk) {
            float kv[4];
            float vv[4];
            mg_pf_decode4_nolu(sh_ki2[tk][lane], kv);
            mg_pf_decode4_nolu(sh_vi2[tk][lane], vv);
            const float ks = sh_ksc[tk] * scale;
            const float vs = sh_vsc[tk];
            vv[0] *= vs; vv[1] *= vs; vv[2] *= vs; vv[3] *= vs;

            #pragma unroll
            for (int bi = 0; bi < B_TILE; ++bi) {
                float dot = fmaf(q_reg[bi][0], kv[0],
                            fmaf(q_reg[bi][1], kv[1],
                            fmaf(q_reg[bi][2], kv[2], q_reg[bi][3] * kv[3])));
                dot = mg_warp_sum(dot) * ks + q_mu_bias[bi];
                const float m_new = fmaxf(m_w[bi], dot);
                const float alpha = (l_w[bi] > 0.0f) ? expf(m_w[bi] - m_new) : 0.0f;
                const float p = expf(dot - m_new);
                l_w[bi] = l_w[bi] * alpha + p;
                o_reg[bi][0] = fmaf(p, vv[0], o_reg[bi][0] * alpha);
                o_reg[bi][1] = fmaf(p, vv[1], o_reg[bi][1] * alpha);
                o_reg[bi][2] = fmaf(p, vv[2], o_reg[bi][2] * alpha);
                o_reg[bi][3] = fmaf(p, vv[3], o_reg[bi][3] * alpha);
                m_w[bi] = m_new;
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int bi = 0; bi < B_TILE; ++bi) {
        if (bi < b_cnt) {
            const size_t ml_idx = ((size_t)(b0 + bi) * (size_t)Hq + (size_t)h) * (size_t)total_splits + (size_t)split_id;
            float4 ov = make_float4(o_reg[bi][0], o_reg[bi][1], o_reg[bi][2], o_reg[bi][3]);
            *reinterpret_cast<float4*>(partial_o + ml_idx * (size_t)HD + (size_t)d_base) = ov;
            if (lane == 0) {
                partial_m[ml_idx] = m_w[bi];
                partial_l[ml_idx] = l_w[bi];
            }
        }
    }
}

template <int HPW>
__global__ void mg_pinforge_attn_gated_cascade_suffix_kernel(
    const __nv_bfloat16* __restrict__ q,
    uint8_t* const* __restrict__ d_k_i2,
    uint8_t* const* __restrict__ d_v_i2,
    __half* const* __restrict__ d_k_sc,
    __half* const* __restrict__ d_v_sc,
    __half* const* __restrict__ d_mu_k,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    float* __restrict__ partial_o,
    const int32_t* __restrict__ d_positions,
    const int32_t* __restrict__ d_common_prefix_len,
    int B,
    int Hq,
    int Hkv,
    int kv_cap,
    int suffix_split_id,
    int total_splits) {
    constexpr int HD = 128;
    constexpr int BK = 16;
    constexpr int NWARPS = 4;
    const int kv_head = blockIdx.x;
    const int b = blockIdx.y;
    if (kv_head >= Hkv || b >= B) return;

    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int d_base = lane * 4;
    const int h_base = kv_head * (NWARPS * HPW) + wid * HPW;

    const int pos = d_positions[b];
    int k_begin = *d_common_prefix_len;
    if (k_begin < 0) k_begin = 0;
    const int k_end = (pos >= 0) ? (pos + 1) : 0;

    if (k_begin >= k_end) {
        if (lane == 0) {
            #pragma unroll
            for (int hi = 0; hi < HPW; ++hi) {
                const int h = h_base + hi;
                const size_t ml_idx = ((size_t)b * (size_t)Hq + (size_t)h) * (size_t)total_splits + (size_t)suffix_split_id;
                partial_m[ml_idx] = -FLT_MAX;
                partial_l[ml_idx] = 0.0f;
            }
        }
        return;
    }

    const float scale = rsqrtf((float)HD);
    const __half* mub_ptr = d_mu_k[b] + (size_t)kv_head * (size_t)HD + (size_t)d_base;
    const float mub[4] = {
        __half2float(mub_ptr[0]), __half2float(mub_ptr[1]),
        __half2float(mub_ptr[2]), __half2float(mub_ptr[3])
    };
    float q_reg[HPW][4];
    float q_mu_bias[HPW];
    float o_reg[HPW][4];
    float m_w[HPW];
    float l_w[HPW];
    #pragma unroll
    for (int hi = 0; hi < HPW; ++hi) {
        const int h = h_base + hi;
        const size_t q_off = ((size_t)b * (size_t)Hq + (size_t)h) * (size_t)HD + (size_t)d_base;
        const uint2 qv = *reinterpret_cast<const uint2*>(q + q_off);
        const float2 qf0 = mg_bf16x2_u32_to_f32x2(qv.x);
        const float2 qf1 = mg_bf16x2_u32_to_f32x2(qv.y);
        q_reg[hi][0] = qf0.x; q_reg[hi][1] = qf0.y;
        q_reg[hi][2] = qf1.x; q_reg[hi][3] = qf1.y;
        q_mu_bias[hi] = mg_warp_sum(
            fmaf(q_reg[hi][0], mub[0],
            fmaf(q_reg[hi][1], mub[1],
            fmaf(q_reg[hi][2], mub[2], q_reg[hi][3] * mub[3])))) * scale;
        mg_pf_rotate128_warp(q_reg[hi], lane);
        o_reg[hi][0] = 0.0f; o_reg[hi][1] = 0.0f;
        o_reg[hi][2] = 0.0f; o_reg[hi][3] = 0.0f;
        m_w[hi] = -FLT_MAX;
        l_w[hi] = 0.0f;
    }

    const uint8_t* ki2 = d_k_i2[b];
    const uint8_t* vi2 = d_v_i2[b];
    const __half* ksc = d_k_sc[b];
    const __half* vsc = d_v_sc[b];
    __shared__ __align__(16) uint8_t sh_ki2[BK][32];
    __shared__ __align__(16) uint8_t sh_vi2[BK][32];
    __shared__ float sh_ksc[BK];
    __shared__ float sh_vsc[BK];

    for (int kb = k_begin; kb < k_end; kb += BK) {
        const int tile_len = (kb + BK <= k_end) ? BK : (k_end - kb);
        for (int idx = threadIdx.x; idx < tile_len * 2; idx += NWARPS * 32) {
            const int tk = idx >> 1;
            const int half_off = (idx & 1) << 4;
            const int slot_k = (kb + tk) % kv_cap;
            const size_t tok_idx = (size_t)slot_k * (size_t)Hkv + (size_t)kv_head;
            *reinterpret_cast<uint4*>(&sh_ki2[tk][half_off]) =
                *reinterpret_cast<const uint4*>(ki2 + tok_idx * 32u + (size_t)half_off);
            *reinterpret_cast<uint4*>(&sh_vi2[tk][half_off]) =
                *reinterpret_cast<const uint4*>(vi2 + tok_idx * 32u + (size_t)half_off);
            if (half_off == 0) {
                sh_ksc[tk] = __half2float(ksc[tok_idx]);
                sh_vsc[tk] = __half2float(vsc[tok_idx]);
            }
        }
        __syncthreads();

        for (int tk = 0; tk < tile_len; ++tk) {
            float kv[4];
            float vv[4];
            mg_pf_decode4_nolu(sh_ki2[tk][lane], kv);
            mg_pf_decode4_nolu(sh_vi2[tk][lane], vv);
            const float ks = sh_ksc[tk] * scale;
            const float vs = sh_vsc[tk];
            vv[0] *= vs; vv[1] *= vs; vv[2] *= vs; vv[3] *= vs;

            #pragma unroll
            for (int hi = 0; hi < HPW; ++hi) {
                float dot = fmaf(q_reg[hi][0], kv[0],
                            fmaf(q_reg[hi][1], kv[1],
                            fmaf(q_reg[hi][2], kv[2], q_reg[hi][3] * kv[3])));
                dot = mg_warp_sum(dot) * ks + q_mu_bias[hi];
                const float m_new = fmaxf(m_w[hi], dot);
                const float alpha = (l_w[hi] > 0.0f) ? expf(m_w[hi] - m_new) : 0.0f;
                const float p = expf(dot - m_new);
                l_w[hi] = l_w[hi] * alpha + p;
                o_reg[hi][0] = fmaf(p, vv[0], o_reg[hi][0] * alpha);
                o_reg[hi][1] = fmaf(p, vv[1], o_reg[hi][1] * alpha);
                o_reg[hi][2] = fmaf(p, vv[2], o_reg[hi][2] * alpha);
                o_reg[hi][3] = fmaf(p, vv[3], o_reg[hi][3] * alpha);
                m_w[hi] = m_new;
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int hi = 0; hi < HPW; ++hi) {
        const int h = h_base + hi;
        const size_t ml_idx = ((size_t)b * (size_t)Hq + (size_t)h) * (size_t)total_splits + (size_t)suffix_split_id;
        float4 ov = make_float4(o_reg[hi][0], o_reg[hi][1], o_reg[hi][2], o_reg[hi][3]);
        *reinterpret_cast<float4*>(partial_o + ml_idx * (size_t)HD + (size_t)d_base) = ov;
        if (lane == 0) {
            partial_m[ml_idx] = m_w[hi];
            partial_l[ml_idx] = l_w[hi];
        }
    }
}

__global__ void mg_pinforge_attn_gated_splitk_merge_kernel(
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    const float* __restrict__ partial_o,
    const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16* __restrict__ out,
    int rows,
    int Hq,
    int num_splits) {
    constexpr int HD = 128;
    const int h = blockIdx.x;
    const int b = blockIdx.y;
    const int lane = threadIdx.x & 31;
    if (h >= Hq || b >= rows) return;

    const int d_base = lane * 4;
    const size_t base = ((size_t)b * (size_t)Hq + (size_t)h) * (size_t)num_splits;
    float m_all = -FLT_MAX;
    for (int s = 0; s < num_splits; ++s) {
        if (partial_l[base + (size_t)s] > 0.0f) {
            m_all = fmaxf(m_all, partial_m[base + (size_t)s]);
        }
    }
    float l_all = 0.0f;
    float o_rot[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int s = 0; s < num_splits; ++s) {
        const float ls = partial_l[base + (size_t)s];
        if (ls > 0.0f) {
            const float fac = expf(partial_m[base + (size_t)s] - m_all);
            l_all += ls * fac;
            const float4 po = *reinterpret_cast<const float4*>(
                partial_o + (base + (size_t)s) * (size_t)HD + (size_t)d_base);
            o_rot[0] += po.x * fac;
            o_rot[1] += po.y * fac;
            o_rot[2] += po.z * fac;
            o_rot[3] += po.w * fac;
        }
    }
    const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
    o_rot[0] *= inv_l; o_rot[1] *= inv_l; o_rot[2] *= inv_l; o_rot[3] *= inv_l;
    mg_pf_unrotate128_warp(o_rot, lane);

    const size_t q_off = ((size_t)b * (size_t)Hq + (size_t)h) * (size_t)HD + (size_t)d_base;
    const uint2 gv = *reinterpret_cast<const uint2*>(gate + q_off);
    const float2 gf0 = mg_bf16x2_u32_to_f32x2(gv.x);
    const float2 gf1 = mg_bf16x2_u32_to_f32x2(gv.y);
    const float s0 = 1.0f / (1.0f + expf(-gf0.x));
    const float s1 = 1.0f / (1.0f + expf(-gf0.y));
    const float s2 = 1.0f / (1.0f + expf(-gf1.x));
    const float s3 = 1.0f / (1.0f + expf(-gf1.y));
    uint2 ov;
    ov.x = mg_pack_bf16x2(o_rot[0] * s0, o_rot[1] * s1);
    ov.y = mg_pack_bf16x2(o_rot[2] * s2, o_rot[3] * s3);
    *reinterpret_cast<uint2*>(out + q_off) = ov;
}

}

void launch_mg_bf16_logits_to_f32_softcap(
    const __nv_bfloat16* logits_bf16,
    float* logits_f32,
    int M,
    int V,
    int N_pad,
    float output_multiplier,
    float softcap,
    cudaStream_t stream) {
    if (M <= 0 || V <= 0 || N_pad < V) return;
    const int threads = 256;
    const int pairs = (V + 1) / 2;
    dim3 grid((pairs + threads - 1) / threads, M);
    mg_bf16_logits_to_f32_softcap_kernel<<<grid, dim3(threads), 0, stream>>>(
        logits_bf16, logits_f32, M, V, N_pad, output_multiplier, softcap);
}

void launch_mg_attn_gated_cascade_batch(
    const __nv_bfloat16* q,
    const __nv_bfloat16* gate,
    __nv_bfloat16* const* d_k_caches,
    __nv_bfloat16* const* d_v_caches,
    __nv_bfloat16* out,
    const int32_t* d_positions,
    const int32_t* d_common_prefix_len,
    int B,
    int Hq,
    int Hkv,
    int HD,
    int kv_cap,
    int prefix_splits,
    cudaStream_t stream,
    const MuseGlimmerCudaAttnSplitkScratch* splitk) {
    if (B <= 0) return;
    const int total_splits = prefix_splits + 1;
    const bool has_scratch = (splitk != nullptr && splitk->m != nullptr && splitk->l != nullptr && splitk->o != nullptr &&
                              splitk->max_rows >= B && splitk->max_Hq >= Hq && splitk->max_splits >= total_splits);
    if (!has_scratch || prefix_splits <= 0 || !d_common_prefix_len || !muse_glimmer_use_gqa_splitk_attn(B, Hq, Hkv, HD)) {
        launch_mg_attn_gated_batch(
            q, gate, d_k_caches, d_v_caches, out, d_positions, B, Hq, Hkv, HD, kv_cap, 0, stream, splitk);
        return;
    }
    const int g = Hq / Hkv;
    const int b_tiles = (B + 3) / 4;
    dim3 pgrid(Hkv, prefix_splits, b_tiles);
    dim3 sgrid(Hkv, B);
    if (g == 16) {
        mg_attn_gated_cascade_prefix_kernel<16><<<pgrid, dim3(16 * 32), 0, stream>>>(
            q, d_k_caches, d_v_caches, splitk->m, splitk->l, splitk->o,
            d_common_prefix_len, B, Hq, Hkv, kv_cap, prefix_splits, total_splits);
        mg_attn_gated_cascade_suffix_kernel<4><<<sgrid, dim3(128), 0, stream>>>(
            q, d_k_caches, d_v_caches, splitk->m, splitk->l, splitk->o,
            d_positions, d_common_prefix_len, B, Hq, Hkv, kv_cap, prefix_splits, total_splits);
    } else if (g == 8) {
        mg_attn_gated_cascade_prefix_kernel<8><<<pgrid, dim3(8 * 32), 0, stream>>>(
            q, d_k_caches, d_v_caches, splitk->m, splitk->l, splitk->o,
            d_common_prefix_len, B, Hq, Hkv, kv_cap, prefix_splits, total_splits);
        mg_attn_gated_cascade_suffix_kernel<2><<<sgrid, dim3(128), 0, stream>>>(
            q, d_k_caches, d_v_caches, splitk->m, splitk->l, splitk->o,
            d_positions, d_common_prefix_len, B, Hq, Hkv, kv_cap, prefix_splits, total_splits);
    } else {
        mg_attn_gated_cascade_prefix_kernel<4><<<pgrid, dim3(4 * 32), 0, stream>>>(
            q, d_k_caches, d_v_caches, splitk->m, splitk->l, splitk->o,
            d_common_prefix_len, B, Hq, Hkv, kv_cap, prefix_splits, total_splits);
        mg_attn_gated_cascade_suffix_kernel<1><<<sgrid, dim3(128), 0, stream>>>(
            q, d_k_caches, d_v_caches, splitk->m, splitk->l, splitk->o,
            d_positions, d_common_prefix_len, B, Hq, Hkv, kv_cap, prefix_splits, total_splits);
    }
    mg_attn_gated_splitk_merge_kernel<<<dim3(Hq, B), dim3(128), 0, stream>>>(
        splitk->m, splitk->l, splitk->o, gate, out, B, Hq, total_splits);
}

void launch_mg_gather_pinforge_ptrs(
    const int32_t* d_batch_slots,
    uint8_t* const* d_slot_k_i2_ptrs,
    uint8_t* const* d_slot_v_i2_ptrs,
    __half* const* d_slot_k_sc_ptrs,
    __half* const* d_slot_v_sc_ptrs,
    __half* const* d_slot_mu_k_ptrs,
    uint8_t** d_batch_k_i2_ptrs,
    uint8_t** d_batch_v_i2_ptrs,
    __half** d_batch_k_sc_ptrs,
    __half** d_batch_v_sc_ptrs,
    __half** d_batch_mu_k_ptrs,
    int B,
    int layer_begin,
    int layer_end,
    int num_layers,
    cudaStream_t stream) {
    if (B <= 0 || layer_begin > layer_end) return;
    const int total = (layer_end - layer_begin + 1) * B;
    const int threads = 128;
    const int blocks = (total + threads - 1) / threads;
    mg_gather_pinforge_ptrs_kernel<<<blocks, threads, 0, stream>>>(
        d_batch_slots,
        d_slot_k_i2_ptrs, d_slot_v_i2_ptrs, d_slot_k_sc_ptrs, d_slot_v_sc_ptrs, d_slot_mu_k_ptrs,
        d_batch_k_i2_ptrs, d_batch_v_i2_ptrs, d_batch_k_sc_ptrs, d_batch_v_sc_ptrs, d_batch_mu_k_ptrs,
        B, layer_begin, layer_end, num_layers);
}

void launch_mg_pinforge_qk_norm_encode_kv(
    __nv_bfloat16* q,
    const __nv_bfloat16* k_in,
    const __nv_bfloat16* v_in,
    uint8_t* k_i2,
    uint8_t* v_i2,
    __half* k_sc,
    __half* v_sc,
    __half* mu_k,
    const int32_t* d_start_pos,
    int start_pos_fallback,
    int T,
    int Hq,
    int Hkv,
    int HD,
    int kv_cap,
    float eps,
    float qk_scale_factor,
    cudaStream_t stream) {
    if (T <= 0 || HD != 128) return;
    if (!d_start_pos && start_pos_fallback == 0) {
        mg_pinforge_compute_mu_k_kernel<<<dim3(Hkv), dim3(32), 0, stream>>>(
            k_in, mu_k, T, Hkv, eps);
    }
    dim3 grid(Hq + Hkv, T);
    mg_pinforge_qk_norm_encode_kv_kernel<false><<<grid, dim3(32), 0, stream>>>(
        q, k_in, v_in, k_i2, v_i2, k_sc, v_sc, mu_k,
        nullptr, nullptr, nullptr, nullptr, nullptr,
        d_start_pos, start_pos_fallback, T, Hq, Hkv, kv_cap, eps, qk_scale_factor);
}

void launch_mg_pinforge_qk_norm_encode_kv_batch(
    __nv_bfloat16* q,
    const __nv_bfloat16* k_in,
    const __nv_bfloat16* v_in,
    uint8_t* const* d_k_i2,
    uint8_t* const* d_v_i2,
    __half* const* d_k_sc,
    __half* const* d_v_sc,
    __half* const* d_mu_k,
    const int32_t* d_positions,
    int B,
    int Hq,
    int Hkv,
    int HD,
    int kv_cap,
    float eps,
    float qk_scale_factor,
    cudaStream_t stream) {
    if (B <= 0 || HD != 128) return;
    dim3 grid(Hq + Hkv, B);
    mg_pinforge_qk_norm_encode_kv_kernel<true><<<grid, dim3(32), 0, stream>>>(
        q, k_in, v_in, nullptr, nullptr, nullptr, nullptr, nullptr,
        d_k_i2, d_v_i2, d_k_sc, d_v_sc, d_mu_k,
        d_positions, 0, B, Hq, Hkv, kv_cap, eps, qk_scale_factor);
}

void launch_mg_pinforge_attn_gated(
    const __nv_bfloat16* q,
    const __nv_bfloat16* gate,
    const uint8_t* k_i2,
    const uint8_t* v_i2,
    const __half* k_sc,
    const __half* v_sc,
    const __half*,
    __nv_bfloat16* out,
    const int32_t* d_start_pos,
    int start_pos_fallback,
    int T,
    int Hq,
    int Hkv,
    int HD,
    int kv_cap,
    cudaStream_t stream,
    const MuseGlimmerCudaAttnSplitkScratch* splitk) {
    if (T <= 0 || HD != 128 || !muse_glimmer_use_gqa_splitk_attn(T, Hq, Hkv, HD)) return;
    const bool has_scratch = (splitk != nullptr && splitk->m != nullptr && splitk->l != nullptr && splitk->o != nullptr &&
                              splitk->max_rows >= T && splitk->max_Hq >= Hq && splitk->max_splits >= 1);
    const int num_splits = (has_scratch && T <= kMgAttnSplitkMaxT)
        ? muse_glimmer_gqa_splitk_num_splits(T, Hkv, start_pos_fallback + T - 1, 0, d_start_pos != nullptr, true, splitk->max_splits)
        : 1;
    const int g = Hq / Hkv;
    dim3 grid(Hkv, num_splits, T);
    auto launch_gqa = [&](auto hpw_tag) {
        constexpr int HPW = decltype(hpw_tag)::value;
        mg_pinforge_attn_gated_gqa_splitk_kernel<HPW, false><<<grid, dim3(128), 0, stream>>>(
            q, gate, k_i2, v_i2, k_sc, v_sc, nullptr, nullptr, nullptr, nullptr, out,
            has_scratch ? splitk->m : nullptr,
            has_scratch ? splitk->l : nullptr,
            has_scratch ? splitk->o : nullptr,
            d_start_pos, start_pos_fallback, T, Hq, Hkv, kv_cap, num_splits);
    };
    if (g == 16) launch_gqa(std::integral_constant<int, 4>{});
    else if (g == 8) launch_gqa(std::integral_constant<int, 2>{});
    else launch_gqa(std::integral_constant<int, 1>{});

    if (num_splits > 1) {
        mg_pinforge_attn_gated_splitk_merge_kernel<<<dim3(Hq, T), dim3(32), 0, stream>>>(
            splitk->m, splitk->l, splitk->o, gate, out, T, Hq, num_splits);
    }
}

void launch_mg_pinforge_attn_gated_batch(
    const __nv_bfloat16* q,
    const __nv_bfloat16* gate,
    uint8_t* const* d_k_i2,
    uint8_t* const* d_v_i2,
    __half* const* d_k_sc,
    __half* const* d_v_sc,
    __half* const* d_mu_k,
    __nv_bfloat16* out,
    const int32_t* d_positions,
    const int32_t* d_common_prefix_len,
    int B,
    int Hq,
    int Hkv,
    int HD,
    int kv_cap,
    int prefix_splits,
    cudaStream_t stream,
    const MuseGlimmerCudaAttnSplitkScratch* splitk) {
    if (B <= 0 || HD != 128 || !muse_glimmer_use_gqa_splitk_attn(B, Hq, Hkv, HD)) return;
    const int g = Hq / Hkv;
    const int total_cascade_splits = prefix_splits + 1;
    const bool use_cascade = (d_common_prefix_len != nullptr && d_mu_k != nullptr && prefix_splits > 0 && B >= 2 &&
                              splitk != nullptr && splitk->m != nullptr && splitk->l != nullptr && splitk->o != nullptr &&
                              splitk->max_rows >= B && splitk->max_Hq >= Hq && splitk->max_splits >= total_cascade_splits);
    if (use_cascade) {
        const int b_tiles = (B + 3) / 4;
        dim3 pgrid(Hkv, prefix_splits, b_tiles);
        dim3 sgrid(Hkv, B);
        if (g == 16) {
            mg_pinforge_attn_gated_cascade_prefix_kernel<16><<<pgrid, dim3(16 * 32), 0, stream>>>(
                q, d_k_i2, d_v_i2, d_k_sc, d_v_sc, d_mu_k, splitk->m, splitk->l, splitk->o,
                d_common_prefix_len, B, Hq, Hkv, kv_cap, prefix_splits, total_cascade_splits);
            mg_pinforge_attn_gated_cascade_suffix_kernel<4><<<sgrid, dim3(128), 0, stream>>>(
                q, d_k_i2, d_v_i2, d_k_sc, d_v_sc, d_mu_k, splitk->m, splitk->l, splitk->o,
                d_positions, d_common_prefix_len, B, Hq, Hkv, kv_cap, prefix_splits, total_cascade_splits);
        } else if (g == 8) {
            mg_pinforge_attn_gated_cascade_prefix_kernel<8><<<pgrid, dim3(8 * 32), 0, stream>>>(
                q, d_k_i2, d_v_i2, d_k_sc, d_v_sc, d_mu_k, splitk->m, splitk->l, splitk->o,
                d_common_prefix_len, B, Hq, Hkv, kv_cap, prefix_splits, total_cascade_splits);
            mg_pinforge_attn_gated_cascade_suffix_kernel<2><<<sgrid, dim3(128), 0, stream>>>(
                q, d_k_i2, d_v_i2, d_k_sc, d_v_sc, d_mu_k, splitk->m, splitk->l, splitk->o,
                d_positions, d_common_prefix_len, B, Hq, Hkv, kv_cap, prefix_splits, total_cascade_splits);
        } else {
            mg_pinforge_attn_gated_cascade_prefix_kernel<4><<<pgrid, dim3(4 * 32), 0, stream>>>(
                q, d_k_i2, d_v_i2, d_k_sc, d_v_sc, d_mu_k, splitk->m, splitk->l, splitk->o,
                d_common_prefix_len, B, Hq, Hkv, kv_cap, prefix_splits, total_cascade_splits);
            mg_pinforge_attn_gated_cascade_suffix_kernel<1><<<sgrid, dim3(128), 0, stream>>>(
                q, d_k_i2, d_v_i2, d_k_sc, d_v_sc, d_mu_k, splitk->m, splitk->l, splitk->o,
                d_positions, d_common_prefix_len, B, Hq, Hkv, kv_cap, prefix_splits, total_cascade_splits);
        }
        mg_pinforge_attn_gated_splitk_merge_kernel<<<dim3(Hq, B), dim3(32), 0, stream>>>(
            splitk->m, splitk->l, splitk->o, gate, out, B, Hq, total_cascade_splits);
        return;
    }

    const bool has_scratch = (splitk != nullptr && splitk->m != nullptr && splitk->l != nullptr && splitk->o != nullptr &&
                              splitk->max_rows >= B && splitk->max_Hq >= Hq && splitk->max_splits >= 1);
    const int num_splits = has_scratch
        ? muse_glimmer_gqa_splitk_num_splits(B, Hkv, 0, 0, true, true, splitk->max_splits)
        : 1;
    dim3 grid(Hkv, num_splits, B);
    auto launch_gqa = [&](auto hpw_tag) {
        constexpr int HPW = decltype(hpw_tag)::value;
        mg_pinforge_attn_gated_gqa_splitk_kernel<HPW, true><<<grid, dim3(128), 0, stream>>>(
            q, gate, nullptr, nullptr, nullptr, nullptr, d_k_i2, d_v_i2, d_k_sc, d_v_sc, out,
            has_scratch ? splitk->m : nullptr,
            has_scratch ? splitk->l : nullptr,
            has_scratch ? splitk->o : nullptr,
            d_positions, 0, B, Hq, Hkv, kv_cap, num_splits);
    };
    if (g == 16) launch_gqa(std::integral_constant<int, 4>{});
    else if (g == 8) launch_gqa(std::integral_constant<int, 2>{});
    else launch_gqa(std::integral_constant<int, 1>{});

    if (num_splits > 1) {
        mg_pinforge_attn_gated_splitk_merge_kernel<<<dim3(Hq, B), dim3(32), 0, stream>>>(
            splitk->m, splitk->l, splitk->o, gate, out, B, Hq, num_splits);
    }
}

}
