#include "models/muse_glimmer/rocm/kernels.hpp"
#include "rocm/kernel_primitives.hiph"
#include "models/muse_glimmer/config.hpp"
#include "wavefit_splitk.hpp"
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace ink {

namespace {

using mg_f32x2_t = float __attribute__((ext_vector_type(2)));
using mg_u32x4_t = uint32_t __attribute__((ext_vector_type(4)));
using mg_u32x2_t = uint32_t __attribute__((ext_vector_type(2)));
#if defined(__gfx950__)
using mg_bf16x2_gfx950_t = __bf16 __attribute__((ext_vector_type(2)));
using mg_bf16x8_gfx950_t = __bf16 __attribute__((ext_vector_type(8)));
using mg_s16x2_gfx950_t = short __attribute__((ext_vector_type(2)));
using mg_s16x8_gfx950_t = short __attribute__((ext_vector_type(8)));

__device__ __forceinline__ uint32_t mg_e4m3_mask_nan_u8(uint32_t b) {
    return ((b & 0x7Fu) == 0x7Fu) ? 0u : b;
}

__device__ __forceinline__ float mg_e4m3_gfx950(uint8_t sb) {
    return __builtin_amdgcn_cvt_pk_f32_fp8(mg_e4m3_mask_nan_u8((uint32_t)sb), 0)[0];
}

__device__ __forceinline__ mg_f32x2_t mg_e4m3x2_gfx950(uint16_t sp) {
    const uint32_t lo = mg_e4m3_mask_nan_u8((uint32_t)(sp & 0xFFu));
    const uint32_t hi = mg_e4m3_mask_nan_u8((uint32_t)(sp >> 8));
    return __builtin_amdgcn_cvt_pk_f32_fp8(lo | (hi << 8), 0);
}

__device__ __forceinline__ float mg_dot16_e2m1_fdot2_gfx950(
    uint4 xv0, uint4 xv1, uint32_t w0, uint32_t w1) {
    float acc = 0.0f;
    auto d2 = [&]<int SEL>(uint32_t xpair, uint32_t w) {
        const mg_bf16x2_gfx950_t wv = __builtin_amdgcn_cvt_scalef32_pk_bf16_fp4(w, 1.0f, SEL);
        acc = __builtin_amdgcn_fdot2_f32_bf16(
            __builtin_bit_cast(mg_s16x2_gfx950_t, wv),
            __builtin_bit_cast(mg_s16x2_gfx950_t, xpair),
            acc, false);
    };
    d2.template operator()<0>(xv0.x, w0);
    d2.template operator()<1>(xv0.y, w0);
    d2.template operator()<2>(xv0.z, w0);
    d2.template operator()<3>(xv0.w, w0);
    d2.template operator()<0>(xv1.x, w1);
    d2.template operator()<1>(xv1.y, w1);
    d2.template operator()<2>(xv1.z, w1);
    d2.template operator()<3>(xv1.w, w1);
    return acc;
}

__device__ __forceinline__ mg_s16x8_gfx950_t mg_unpack8_e2m1_bf16x8_gfx950(uint32_t w32, float sc) {
    const mg_f32x2_t f0 = __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w32, 1.0f, 0) * sc;
    const mg_f32x2_t f1 = __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w32, 1.0f, 1) * sc;
    const mg_f32x2_t f2 = __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w32, 1.0f, 2) * sc;
    const mg_f32x2_t f3 = __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w32, 1.0f, 3) * sc;
    const mg_bf16x8_gfx950_t wb = {
        static_cast<__bf16>(f0[0]), static_cast<__bf16>(f0[1]),
        static_cast<__bf16>(f1[0]), static_cast<__bf16>(f1[1]),
        static_cast<__bf16>(f2[0]), static_cast<__bf16>(f2[1]),
        static_cast<__bf16>(f3[0]), static_cast<__bf16>(f3[1])
    };
    return __builtin_bit_cast(mg_s16x8_gfx950_t, wb);
}
#endif

__device__ __forceinline__ float mg_bf2f(__hip_bfloat16 v) {
    return __bfloat162float(v);
}

__device__ __forceinline__ __hip_bfloat16 mg_f2bf(float v) {
    return __float2bfloat16(v);
}

__device__ __forceinline__ float2 mg_bf16x2_u32_to_f32x2(uint32_t pair) {
    return wg_bf16x2_u32_to_f32x2(pair);
}

__device__ __forceinline__ uint32_t mg_f32x2_to_bf16x2_u32(float a, float b) {
    uint32_t ua = __float_as_uint(a);
    uint32_t ub = __float_as_uint(b);
    ua += 0x7FFFu + ((ua >> 16) & 1u);
    ub += 0x7FFFu + ((ub >> 16) & 1u);
    return (ua >> 16) | (ub & 0xFFFF0000u);
}

__device__ __forceinline__ mg_u32x4_t mg_nt_load_u4(const uint8_t* ptr) {
    return __builtin_nontemporal_load(reinterpret_cast<const mg_u32x4_t*>(ptr));
}

__device__ __forceinline__ uint2 mg_nt_load_u2(const uint8_t* ptr) {
    const mg_u32x2_t v = __builtin_nontemporal_load(reinterpret_cast<const mg_u32x2_t*>(ptr));
    return make_uint2(v[0], v[1]);
}

__device__ __forceinline__ uint16_t mg_nt_load_u16(const uint8_t* ptr) {
    return __builtin_nontemporal_load(reinterpret_cast<const uint16_t*>(ptr));
}

__device__ __forceinline__ uint8_t mg_nt_load_u8(const uint8_t* ptr) {
    return __builtin_nontemporal_load(ptr);
}

__device__ __forceinline__ float mg_e2m1(uint32_t nib) {
    static constexpr float kLut[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return kLut[nib & 0xFu];
}

__device__ __forceinline__ float mg_e4m3(uint8_t code) {
    const uint32_t mag = static_cast<uint32_t>(code & 0x7Fu);
    const uint32_t sign = static_cast<uint32_t>(code & 0x80u) << 24;
    const uint32_t sub = __float_as_uint(static_cast<float>(mag) * 0x1p-9f);
    const uint32_t norm = (mag << 20) + (120u << 23);
    const uint32_t bits = (mag == 0x7Fu) ? 0u : (sign | ((mag < 8u) ? sub : norm));
    return __uint_as_float(bits);
}

__device__ __forceinline__ float mg_warp_sum(float v) {
    return wg_wave_reduce_sum_xor(v);
}

__device__ __forceinline__ float mg_block_sum(float v, float* smem) {
    return wg_block_reduce_sum_xor(v, smem);
}

__device__ __forceinline__ void mg_unpack16_e2m1_scaled(
    uint32_t w0, uint32_t w1, float sc, float* out) {
#if defined(__gfx950__)
    mg_f32x2_t p0 = __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w0, 1.0f, 0) * sc;
    mg_f32x2_t p1 = __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w0, 1.0f, 1) * sc;
    mg_f32x2_t p2 = __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w0, 1.0f, 2) * sc;
    mg_f32x2_t p3 = __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w0, 1.0f, 3) * sc;
    mg_f32x2_t p4 = __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w1, 1.0f, 0) * sc;
    mg_f32x2_t p5 = __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w1, 1.0f, 1) * sc;
    mg_f32x2_t p6 = __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w1, 1.0f, 2) * sc;
    mg_f32x2_t p7 = __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w1, 1.0f, 3) * sc;
    out[0] = p0[0]; out[1] = p0[1]; out[2] = p1[0]; out[3] = p1[1];
    out[4] = p2[0]; out[5] = p2[1]; out[6] = p3[0]; out[7] = p3[1];
    out[8] = p4[0]; out[9] = p4[1]; out[10] = p5[0]; out[11] = p5[1];
    out[12] = p6[0]; out[13] = p6[1]; out[14] = p7[0]; out[15] = p7[1];
#elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
      defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || \
      defined(__gfx1152__) || defined(__gfx1153__) || defined(__gfx11_generic__) || \
      defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12_generic__) || \
      defined(__gfx942__) || defined(__gfx940__) || defined(__gfx941__) || defined(__gfx90a__)
    constexpr uint32_t lo0 = 0xC0800000u;
    constexpr uint32_t lo1 = 0xC0804000u;
    constexpr uint32_t hi0 = 0x3F3F3F00u;
    constexpr uint32_t hi1 = 0x40404040u;
    auto unpack8 = [&](uint32_t w, float* dst) {
        const uint32_t even = w & 0x07070707u;
        const uint32_t odd = (w >> 4) & 0x07070707u;
        const uint32_t le = __builtin_amdgcn_perm(lo1, lo0, even);
        const uint32_t lo = __builtin_amdgcn_perm(lo1, lo0, odd);
        const uint32_t he = __builtin_amdgcn_perm(hi1, hi0, even) ^ ((w << 4) & 0x80808080u);
        const uint32_t ho = __builtin_amdgcn_perm(hi1, hi0, odd) ^ (w & 0x80808080u);
        const float2 fe01 = mg_bf16x2_u32_to_f32x2(__builtin_amdgcn_perm(he, le, 0x05010400u));
        const float2 fo01 = mg_bf16x2_u32_to_f32x2(__builtin_amdgcn_perm(ho, lo, 0x05010400u));
        const float2 fe23 = mg_bf16x2_u32_to_f32x2(__builtin_amdgcn_perm(he, le, 0x07030602u));
        const float2 fo23 = mg_bf16x2_u32_to_f32x2(__builtin_amdgcn_perm(ho, lo, 0x07030602u));
        dst[0] = fe01.x * sc; dst[1] = fo01.x * sc;
        dst[2] = fe01.y * sc; dst[3] = fo01.y * sc;
        dst[4] = fe23.x * sc; dst[5] = fo23.x * sc;
        dst[6] = fe23.y * sc; dst[7] = fo23.y * sc;
    };
    unpack8(w0, out);
    unpack8(w1, out + 8);
#else
    uint32_t w = w0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        out[2 * i] = mg_e2m1(w & 0xFu) * sc;
        out[2 * i + 1] = mg_e2m1((w >> 4) & 0xFu) * sc;
        w >>= 8;
    }
    w = w1;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        out[8 + 2 * i] = mg_e2m1(w & 0xFu) * sc;
        out[8 + 2 * i + 1] = mg_e2m1((w >> 4) & 0xFu) * sc;
        w >>= 8;
    }
#endif
}

__device__ __forceinline__ float mg_dot16_e2m1_vec(
    uint4 xv0, uint4 xv1, uint32_t w0, uint32_t w1, float sc) {
#if defined(__gfx950__)
    auto to_v2 = [](uint32_t p) -> mg_f32x2_t {
        float2 f = mg_bf16x2_u32_to_f32x2(p);
        return mg_f32x2_t{f.x, f.y};
    };
    mg_f32x2_t acc = {0.0f, 0.0f};
    acc += to_v2(xv0.x) * __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w0, 1.0f, 0);
    acc += to_v2(xv0.y) * __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w0, 1.0f, 1);
    acc += to_v2(xv0.z) * __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w0, 1.0f, 2);
    acc += to_v2(xv0.w) * __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w0, 1.0f, 3);
    acc += to_v2(xv1.x) * __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w1, 1.0f, 0);
    acc += to_v2(xv1.y) * __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w1, 1.0f, 1);
    acc += to_v2(xv1.z) * __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w1, 1.0f, 2);
    acc += to_v2(xv1.w) * __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w1, 1.0f, 3);
    return (acc[0] + acc[1]) * sc;
#elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
      defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || \
      defined(__gfx1152__) || defined(__gfx1153__) || defined(__gfx11_generic__) || \
      defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12_generic__) || \
      defined(__gfx942__) || defined(__gfx940__) || defined(__gfx941__) || defined(__gfx90a__)
    constexpr uint32_t lo0 = 0xC0800000u;
    constexpr uint32_t lo1 = 0xC0804000u;
    constexpr uint32_t hi0 = 0x3F3F3F00u;
    constexpr uint32_t hi1 = 0x40404040u;
    auto dot8 = [&](uint32_t w, uint4 xv, float& a0, float& a1) {
        const uint32_t even = w & 0x07070707u;
        const uint32_t odd = (w >> 4) & 0x07070707u;
        const uint32_t le = __builtin_amdgcn_perm(lo1, lo0, even);
        const uint32_t lo = __builtin_amdgcn_perm(lo1, lo0, odd);
        const uint32_t he = __builtin_amdgcn_perm(hi1, hi0, even) ^ ((w << 4) & 0x80808080u);
        const uint32_t ho = __builtin_amdgcn_perm(hi1, hi0, odd) ^ (w & 0x80808080u);
        const float2 fe01 = mg_bf16x2_u32_to_f32x2(__builtin_amdgcn_perm(he, le, 0x05010400u));
        const float2 fo01 = mg_bf16x2_u32_to_f32x2(__builtin_amdgcn_perm(ho, lo, 0x05010400u));
        const float2 fe23 = mg_bf16x2_u32_to_f32x2(__builtin_amdgcn_perm(he, le, 0x07030602u));
        const float2 fo23 = mg_bf16x2_u32_to_f32x2(__builtin_amdgcn_perm(ho, lo, 0x07030602u));
        const float2 fx0 = mg_bf16x2_u32_to_f32x2(xv.x);
        const float2 fx1 = mg_bf16x2_u32_to_f32x2(xv.y);
        const float2 fx2 = mg_bf16x2_u32_to_f32x2(xv.z);
        const float2 fx3 = mg_bf16x2_u32_to_f32x2(xv.w);
        a0 = fmaf(fx0.x, fe01.x, a0);
        a1 = fmaf(fx0.y, fo01.x, a1);
        a0 = fmaf(fx1.x, fe01.y, a0);
        a1 = fmaf(fx1.y, fo01.y, a1);
        a0 = fmaf(fx2.x, fe23.x, a0);
        a1 = fmaf(fx2.y, fo23.x, a1);
        a0 = fmaf(fx3.x, fe23.y, a0);
        a1 = fmaf(fx3.y, fo23.y, a1);
    };
    float a0 = 0.0f, a1 = 0.0f;
    dot8(w0, xv0, a0, a1);
    dot8(w1, xv1, a0, a1);
    return (a0 + a1) * sc;
#else
    float wvals[16];
    mg_unpack16_e2m1_scaled(w0, w1, sc, wvals);
    const float2 fx0 = mg_bf16x2_u32_to_f32x2(xv0.x);
    const float2 fx1 = mg_bf16x2_u32_to_f32x2(xv0.y);
    const float2 fx2 = mg_bf16x2_u32_to_f32x2(xv0.z);
    const float2 fx3 = mg_bf16x2_u32_to_f32x2(xv0.w);
    const float2 fx4 = mg_bf16x2_u32_to_f32x2(xv1.x);
    const float2 fx5 = mg_bf16x2_u32_to_f32x2(xv1.y);
    const float2 fx6 = mg_bf16x2_u32_to_f32x2(xv1.z);
    const float2 fx7 = mg_bf16x2_u32_to_f32x2(xv1.w);
    return fx0.x * wvals[0] + fx0.y * wvals[1] + fx1.x * wvals[2] + fx1.y * wvals[3] +
           fx2.x * wvals[4] + fx2.y * wvals[5] + fx3.x * wvals[6] + fx3.y * wvals[7] +
           fx4.x * wvals[8] + fx4.y * wvals[9] + fx5.x * wvals[10] + fx5.y * wvals[11] +
           fx6.x * wvals[12] + fx6.y * wvals[13] + fx7.x * wvals[14] + fx7.y * wvals[15];
#endif
}

__device__ __forceinline__ float mg_dot16_f32_bf16(uint4 xv0, uint4 xv1, const float* wvals) {
    const float2 fx0 = mg_bf16x2_u32_to_f32x2(xv0.x);
    const float2 fx1 = mg_bf16x2_u32_to_f32x2(xv0.y);
    const float2 fx2 = mg_bf16x2_u32_to_f32x2(xv0.z);
    const float2 fx3 = mg_bf16x2_u32_to_f32x2(xv0.w);
    const float2 fx4 = mg_bf16x2_u32_to_f32x2(xv1.x);
    const float2 fx5 = mg_bf16x2_u32_to_f32x2(xv1.y);
    const float2 fx6 = mg_bf16x2_u32_to_f32x2(xv1.z);
    const float2 fx7 = mg_bf16x2_u32_to_f32x2(xv1.w);
    float a0 = fmaf(fx0.x, wvals[0], fmaf(fx1.x, wvals[2], fmaf(fx2.x, wvals[4], fx3.x * wvals[6])));
    float a1 = fmaf(fx0.y, wvals[1], fmaf(fx1.y, wvals[3], fmaf(fx2.y, wvals[5], fx3.y * wvals[7])));
    a0 = fmaf(fx4.x, wvals[8], fmaf(fx5.x, wvals[10], fmaf(fx6.x, wvals[12], fmaf(fx7.x, wvals[14], a0))));
    a1 = fmaf(fx4.y, wvals[9], fmaf(fx5.y, wvals[11], fmaf(fx6.y, wvals[13], fmaf(fx7.y, wvals[15], a1))));
    return a0 + a1;
}

__global__ void mg_embed_norm_nvfp4_kernel(
    const int32_t* __restrict__ d_tokens,
    const uint8_t* __restrict__ w_fp4,
    const uint8_t* __restrict__ w_sc,
    float global_scale,
    __hip_bfloat16* __restrict__ out,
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
    __hip_bfloat16* out_row = out + (size_t)t * (size_t)D;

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
    const __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ w,
    __hip_bfloat16* __restrict__ out,
    int rows,
    int D,
    float eps,
    bool centered) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const __hip_bfloat16* xr = x + (size_t)r * (size_t)D;
    __hip_bfloat16* orow = out + (size_t)r * (size_t)D;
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

    auto pack2 = [](float a, float b) -> uint32_t {
        const __hip_bfloat16 ba = mg_f2bf(a);
        const __hip_bfloat16 bb = mg_f2bf(b);
        uint16_t ua, ub;
        __builtin_memcpy(&ua, &ba, 2);
        __builtin_memcpy(&ub, &bb, 2);
        return (uint32_t)ua | ((uint32_t)ub << 16);
    };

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
            ov.x = pack2(x0.x * inv_rms * (bias + w0.x), x0.y * inv_rms * (bias + w0.y));
            ov.y = pack2(x1.x * inv_rms * (bias + w1.x), x1.y * inv_rms * (bias + w1.y));
            ov.z = pack2(x2.x * inv_rms * (bias + w2.x), x2.y * inv_rms * (bias + w2.y));
            ov.w = pack2(x3.x * inv_rms * (bias + w3.x), x3.y * inv_rms * (bias + w3.y));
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
            ov.x = pack2(x0.x * inv_rms, x0.y * inv_rms);
            ov.y = pack2(x1.x * inv_rms, x1.y * inv_rms);
            ov.z = pack2(x2.x * inv_rms, x2.y * inv_rms);
            ov.w = pack2(x3.x * inv_rms, x3.y * inv_rms);
            ou4[i] = ov;
        }
    }
}

__global__ void mg_centered_rmsnorm_residual_add_kernel(
    const __hip_bfloat16* __restrict__ sub_out,
    const __hip_bfloat16* __restrict__ w,
    __hip_bfloat16* __restrict__ residual,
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

    auto pack2 = [](float a, float b) -> uint32_t {
        const __hip_bfloat16 ba = mg_f2bf(a);
        const __hip_bfloat16 bb = mg_f2bf(b);
        uint16_t ua, ub;
        __builtin_memcpy(&ua, &ba, 2);
        __builtin_memcpy(&ub, &bb, 2);
        return (uint32_t)ua | ((uint32_t)ub << 16);
    };

    for (int i = threadIdx.x; i < n_u4; i += blockDim.x) {
        const uint4 sv = su4[i], wv = wu4[i], rv = ru4[i];
        const float2 s0 = mg_bf16x2_u32_to_f32x2(sv.x), w0 = mg_bf16x2_u32_to_f32x2(wv.x), r0 = mg_bf16x2_u32_to_f32x2(rv.x);
        const float2 s1 = mg_bf16x2_u32_to_f32x2(sv.y), w1 = mg_bf16x2_u32_to_f32x2(wv.y), r1 = mg_bf16x2_u32_to_f32x2(rv.y);
        const float2 s2 = mg_bf16x2_u32_to_f32x2(sv.z), w2 = mg_bf16x2_u32_to_f32x2(wv.z), r2 = mg_bf16x2_u32_to_f32x2(rv.z);
        const float2 s3 = mg_bf16x2_u32_to_f32x2(sv.w), w3 = mg_bf16x2_u32_to_f32x2(wv.w), r3 = mg_bf16x2_u32_to_f32x2(rv.w);
        uint4 ov;
        ov.x = pack2(r0.x + s0.x * inv_rms * (1.0f + w0.x), r0.y + s0.y * inv_rms * (1.0f + w0.y));
        ov.y = pack2(r1.x + s1.x * inv_rms * (1.0f + w1.x), r1.y + s1.y * inv_rms * (1.0f + w1.y));
        ov.z = pack2(r2.x + s2.x * inv_rms * (1.0f + w2.x), r2.y + s2.y * inv_rms * (1.0f + w2.y));
        ov.w = pack2(r3.x + s3.x * inv_rms * (1.0f + w3.x), r3.y + s3.y * inv_rms * (1.0f + w3.y));
        ru4[i] = ov;
    }
}

__global__ void mg_post_norm_res_pre_norm_kernel(
    const __hip_bfloat16* __restrict__ sub_out,
    const __hip_bfloat16* __restrict__ post_w,
    __hip_bfloat16* __restrict__ residual,
    const __hip_bfloat16* __restrict__ next_w,
    __hip_bfloat16* __restrict__ next_norm_out,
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
    const uint4* nwu4 = reinterpret_cast<const uint4*>(next_w);
    uint4* ru4 = reinterpret_cast<uint4*>(residual + (size_t)r * (size_t)D);
    uint4* nu4 = reinterpret_cast<uint4*>(next_norm_out + (size_t)r * (size_t)D);

    auto pack2 = [](float a, float b) -> uint32_t {
        const __hip_bfloat16 ba = mg_f2bf(a);
        const __hip_bfloat16 bb = mg_f2bf(b);
        uint16_t ua, ub;
        __builtin_memcpy(&ua, &ba, 2);
        __builtin_memcpy(&ub, &bb, 2);
        return (uint32_t)ua | ((uint32_t)ub << 16);
    };

    __shared__ float smem[32];
    if (blockDim.x == 256 && n_u4 <= 1024) {
        uint4 sv_reg[4];
        float ss1 = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int i = threadIdx.x + k * 256;
            if (i < n_u4) {
                const uint4 sv = su4[i];
                sv_reg[k] = sv;
                const float2 f0 = mg_bf16x2_u32_to_f32x2(sv.x);
                const float2 f1 = mg_bf16x2_u32_to_f32x2(sv.y);
                const float2 f2 = mg_bf16x2_u32_to_f32x2(sv.z);
                const float2 f3 = mg_bf16x2_u32_to_f32x2(sv.w);
                ss1 = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, fmaf(f1.x, f1.x, fmaf(f1.y, f1.y, ss1))));
                ss1 = fmaf(f2.x, f2.x, fmaf(f2.y, f2.y, fmaf(f3.x, f3.x, fmaf(f3.y, f3.y, ss1))));
            }
        }
        const float total_ss1 = mg_block_sum(ss1, smem);
        const float inv_rms1 = rsqrtf(total_ss1 / (float)D + post_eps);

        uint4 uv_reg[4];
        float ss2 = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int i = threadIdx.x + k * 256;
            if (i < n_u4) {
                const uint4 sv = sv_reg[k], pwv = pwu4[i], rv = ru4[i];
                const float2 s0 = mg_bf16x2_u32_to_f32x2(sv.x), w0 = mg_bf16x2_u32_to_f32x2(pwv.x), r0 = mg_bf16x2_u32_to_f32x2(rv.x);
                const float2 s1 = mg_bf16x2_u32_to_f32x2(sv.y), w1 = mg_bf16x2_u32_to_f32x2(pwv.y), r1 = mg_bf16x2_u32_to_f32x2(rv.y);
                const float2 s2 = mg_bf16x2_u32_to_f32x2(sv.z), w2 = mg_bf16x2_u32_to_f32x2(pwv.z), r2 = mg_bf16x2_u32_to_f32x2(rv.z);
                const float2 s3 = mg_bf16x2_u32_to_f32x2(sv.w), w3 = mg_bf16x2_u32_to_f32x2(pwv.w), r3 = mg_bf16x2_u32_to_f32x2(rv.w);
                uint4 uv;
                uv.x = pack2(r0.x + s0.x * inv_rms1 * (1.0f + w0.x), r0.y + s0.y * inv_rms1 * (1.0f + w0.y));
                uv.y = pack2(r1.x + s1.x * inv_rms1 * (1.0f + w1.x), r1.y + s1.y * inv_rms1 * (1.0f + w1.y));
                uv.z = pack2(r2.x + s2.x * inv_rms1 * (1.0f + w2.x), r2.y + s2.y * inv_rms1 * (1.0f + w2.y));
                uv.w = pack2(r3.x + s3.x * inv_rms1 * (1.0f + w3.x), r3.y + s3.y * inv_rms1 * (1.0f + w3.y));
                ru4[i] = uv;
                uv_reg[k] = uv;
                const float2 u0 = mg_bf16x2_u32_to_f32x2(uv.x);
                const float2 u1 = mg_bf16x2_u32_to_f32x2(uv.y);
                const float2 u2 = mg_bf16x2_u32_to_f32x2(uv.z);
                const float2 u3 = mg_bf16x2_u32_to_f32x2(uv.w);
                ss2 = fmaf(u0.x, u0.x, fmaf(u0.y, u0.y, fmaf(u1.x, u1.x, fmaf(u1.y, u1.y, ss2))));
                ss2 = fmaf(u2.x, u2.x, fmaf(u2.y, u2.y, fmaf(u3.x, u3.x, fmaf(u3.y, u3.y, ss2))));
            }
        }
        const float total_ss2 = mg_block_sum(ss2, smem);
        const float inv_rms2 = rsqrtf(total_ss2 / (float)D + next_eps);
        const float bias = next_centered ? 1.0f : 0.0f;

        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int i = threadIdx.x + k * 256;
            if (i < n_u4) {
                const uint4 rv = uv_reg[k], wv = nwu4[i];
                const float2 x0 = mg_bf16x2_u32_to_f32x2(rv.x), w0 = mg_bf16x2_u32_to_f32x2(wv.x);
                const float2 x1 = mg_bf16x2_u32_to_f32x2(rv.y), w1 = mg_bf16x2_u32_to_f32x2(wv.y);
                const float2 x2 = mg_bf16x2_u32_to_f32x2(rv.z), w2 = mg_bf16x2_u32_to_f32x2(wv.z);
                const float2 x3 = mg_bf16x2_u32_to_f32x2(rv.w), w3 = mg_bf16x2_u32_to_f32x2(wv.w);
                uint4 ov;
                ov.x = pack2(x0.x * inv_rms2 * (bias + w0.x), x0.y * inv_rms2 * (bias + w0.y));
                ov.y = pack2(x1.x * inv_rms2 * (bias + w1.x), x1.y * inv_rms2 * (bias + w1.y));
                ov.z = pack2(x2.x * inv_rms2 * (bias + w2.x), x2.y * inv_rms2 * (bias + w2.y));
                ov.w = pack2(x3.x * inv_rms2 * (bias + w3.x), x3.y * inv_rms2 * (bias + w3.y));
                nu4[i] = ov;
            }
        }
        return;
    }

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
        uv.x = pack2(r0.x + s0.x * inv_rms1 * (1.0f + w0.x), r0.y + s0.y * inv_rms1 * (1.0f + w0.y));
        uv.y = pack2(r1.x + s1.x * inv_rms1 * (1.0f + w1.x), r1.y + s1.y * inv_rms1 * (1.0f + w1.y));
        uv.z = pack2(r2.x + s2.x * inv_rms1 * (1.0f + w2.x), r2.y + s2.y * inv_rms1 * (1.0f + w2.y));
        uv.w = pack2(r3.x + s3.x * inv_rms1 * (1.0f + w3.x), r3.y + s3.y * inv_rms1 * (1.0f + w3.y));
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
        ov.x = pack2(x0.x * inv_rms2 * (bias + w0.x), x0.y * inv_rms2 * (bias + w0.y));
        ov.y = pack2(x1.x * inv_rms2 * (bias + w1.x), x1.y * inv_rms2 * (bias + w1.y));
        ov.z = pack2(x2.x * inv_rms2 * (bias + w2.x), x2.y * inv_rms2 * (bias + w2.y));
        ov.w = pack2(x3.x * inv_rms2 * (bias + w3.x), x3.y * inv_rms2 * (bias + w3.y));
        nu4[i] = ov;
    }
}

__device__ __forceinline__ mg_u32x4_t mg_w_load_u4(const uint8_t* ptr) {
#if defined(__gfx950__) || defined(__gfx942__) || defined(__gfx940__) || \
    defined(__gfx941__) || defined(__gfx90a__)
    return *reinterpret_cast<const mg_u32x4_t*>(ptr);
#else
    return mg_nt_load_u4(ptr);
#endif
}

__device__ __forceinline__ uint16_t mg_w_load_u16(const uint8_t* ptr) {
#if defined(__gfx950__) || defined(__gfx942__) || defined(__gfx940__) || \
    defined(__gfx941__) || defined(__gfx90a__)
    return *reinterpret_cast<const uint16_t*>(ptr);
#else
    return mg_nt_load_u16(ptr);
#endif
}

__device__ __forceinline__ mg_f32x2_t mg_bf16x2_u32_to_v2(uint32_t u) {
    return mg_f32x2_t{__uint_as_float((u & 0xFFFFu) << 16), __uint_as_float(u & 0xFFFF0000u)};
}

__device__ __forceinline__ float mg_dot16_e2m1_pk(
    const mg_f32x2_t fx[8], uint32_t w0, uint32_t w1, float sc) {
#if defined(__gfx950__)
    mg_f32x2_t acc = {0.0f, 0.0f};
    acc += fx[0] * __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w0, 1.0f, 0);
    acc += fx[1] * __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w0, 1.0f, 1);
    acc += fx[2] * __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w0, 1.0f, 2);
    acc += fx[3] * __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w0, 1.0f, 3);
    acc += fx[4] * __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w1, 1.0f, 0);
    acc += fx[5] * __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w1, 1.0f, 1);
    acc += fx[6] * __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w1, 1.0f, 2);
    acc += fx[7] * __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w1, 1.0f, 3);
    return (acc[0] + acc[1]) * sc;
#elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
      defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || \
      defined(__gfx1152__) || defined(__gfx1153__) || defined(__gfx11_generic__) || \
      defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12_generic__) || \
      defined(__gfx942__) || defined(__gfx940__) || defined(__gfx941__) || defined(__gfx90a__)
    constexpr uint32_t lo0 = 0xC0800000u;
    constexpr uint32_t lo1 = 0xC0804000u;
    constexpr uint32_t hi0 = 0x3F3F3F00u;
    constexpr uint32_t hi1 = 0x40404040u;
    auto dot8 = [&](uint32_t w, int base, mg_f32x2_t& acc) {
        const uint32_t even = w & 0x07070707u;
        const uint32_t odd = (w >> 4) & 0x07070707u;
        const uint32_t le = __builtin_amdgcn_perm(lo1, lo0, even);
        const uint32_t lo = __builtin_amdgcn_perm(lo1, lo0, odd);
        const uint32_t he = __builtin_amdgcn_perm(hi1, hi0, even) ^ ((w << 4) & 0x80808080u);
        const uint32_t ho = __builtin_amdgcn_perm(hi1, hi0, odd) ^ (w & 0x80808080u);
        const mg_f32x2_t fe01 = mg_bf16x2_u32_to_v2(__builtin_amdgcn_perm(he, le, 0x05010400u));
        const mg_f32x2_t fo01 = mg_bf16x2_u32_to_v2(__builtin_amdgcn_perm(ho, lo, 0x05010400u));
        const mg_f32x2_t fe23 = mg_bf16x2_u32_to_v2(__builtin_amdgcn_perm(he, le, 0x07030602u));
        const mg_f32x2_t fo23 = mg_bf16x2_u32_to_v2(__builtin_amdgcn_perm(ho, lo, 0x07030602u));
        acc += fx[base + 0] * mg_f32x2_t{fe01[0], fo01[0]};
        acc += fx[base + 1] * mg_f32x2_t{fe01[1], fo01[1]};
        acc += fx[base + 2] * mg_f32x2_t{fe23[0], fo23[0]};
        acc += fx[base + 3] * mg_f32x2_t{fe23[1], fo23[1]};
    };
    mg_f32x2_t acc = {0.0f, 0.0f};
    dot8(w0, 0, acc);
    dot8(w1, 4, acc);
    return (acc[0] + acc[1]) * sc;
#else
    float wvals[16];
    mg_unpack16_e2m1_scaled(w0, w1, sc, wvals);
    float s = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        s = fmaf(fx[i][0], wvals[2 * i], fmaf(fx[i][1], wvals[2 * i + 1], s));
    }
    return s;
#endif
}

#if !defined(__gfx950__)
static constexpr int kMgTileK = 6656;
#endif

__global__ void mg_nvfp4_gemv_t1_splitk_kernel(
    const __hip_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_fp4,
    const uint8_t* __restrict__ w_sc,
    float* __restrict__ partial,
    int N,
    int K) {
#if defined(__gfx950__)
    const int warps_per_block = blockDim.x / warpSize;
    const int wid = threadIdx.x / warpSize;
    const int lane = threadIdx.x & (warpSize - 1);
    const int row0 = (blockIdx.x * warps_per_block + wid) * 2;
    const int row1 = row0 + 1;
    const int split_id = blockIdx.y;
    const int num_splits = gridDim.y;

    const int n_blks_total = K >> 4;
    const int total_pairs = K >> 5;
    const int pairs_per_split = (total_pairs + num_splits - 1) / num_splits;
    const int p_begin = split_id * pairs_per_split;
    const int p_end = (p_begin + pairs_per_split < total_pairs) ? (p_begin + pairs_per_split) : total_pairs;

    const size_t w_stride = (size_t)(K >> 1);
    const size_t sc_stride = (size_t)n_blks_total;
    const uint8_t* wr0 = (row0 < N) ? (w_fp4 + (size_t)row0 * w_stride) : nullptr;
    const uint8_t* sr0 = (row0 < N) ? (w_sc + (size_t)row0 * sc_stride) : nullptr;
    const uint8_t* wr1 = (row1 < N) ? (w_fp4 + (size_t)row1 * w_stride) : nullptr;
    const uint8_t* sr1 = (row1 < N) ? (w_sc + (size_t)row1 * sc_stride) : nullptr;
    const uint4* x_u4 = reinterpret_cast<const uint4*>(x);

    float sum0 = 0.0f;
    float sum1 = 0.0f;
    if (wr0 && wr1) {
        for (int p = p_begin + lane; p < p_end; p += 64) {
            const uint4 xv0 = x_u4[p * 4];
            const uint4 xv1 = x_u4[p * 4 + 1];
            const uint4 xv2 = x_u4[p * 4 + 2];
            const uint4 xv3 = x_u4[p * 4 + 3];
            const mg_u32x4_t w0 = mg_nt_load_u4(wr0 + (size_t)p * 16u);
            const uint16_t s0p = mg_nt_load_u16(sr0 + (size_t)p * 2u);
            const mg_u32x4_t w1 = mg_nt_load_u4(wr1 + (size_t)p * 16u);
            const uint16_t s1p = mg_nt_load_u16(sr1 + (size_t)p * 2u);
            const mg_f32x2_t sc0 = mg_e4m3x2_gfx950(s0p);
            const mg_f32x2_t sc1 = mg_e4m3x2_gfx950(s1p);
            sum0 = fmaf(mg_dot16_e2m1_fdot2_gfx950(xv0, xv1, w0[0], w0[1]), sc0[0],
                   fmaf(mg_dot16_e2m1_fdot2_gfx950(xv2, xv3, w0[2], w0[3]), sc0[1], sum0));
            sum1 = fmaf(mg_dot16_e2m1_fdot2_gfx950(xv0, xv1, w1[0], w1[1]), sc1[0],
                   fmaf(mg_dot16_e2m1_fdot2_gfx950(xv2, xv3, w1[2], w1[3]), sc1[1], sum1));
        }
    } else if (wr0) {
        for (int p = p_begin + lane; p < p_end; p += 64) {
            const uint4 xv0 = x_u4[p * 4];
            const uint4 xv1 = x_u4[p * 4 + 1];
            const uint4 xv2 = x_u4[p * 4 + 2];
            const uint4 xv3 = x_u4[p * 4 + 3];
            const mg_u32x4_t w0 = mg_nt_load_u4(wr0 + (size_t)p * 16u);
            const uint16_t s0p = mg_nt_load_u16(sr0 + (size_t)p * 2u);
            const mg_f32x2_t sc0 = mg_e4m3x2_gfx950(s0p);
            sum0 = fmaf(mg_dot16_e2m1_fdot2_gfx950(xv0, xv1, w0[0], w0[1]), sc0[0],
                   fmaf(mg_dot16_e2m1_fdot2_gfx950(xv2, xv3, w0[2], w0[3]), sc0[1], sum0));
        }
    }
    if (wr0) {
        sum0 = mg_warp_sum(sum0);
        if (lane == 0) partial[(size_t)split_id * (size_t)N + (size_t)row0] = sum0;
    }
    if (wr1) {
        sum1 = mg_warp_sum(sum1);
        if (lane == 0) partial[(size_t)split_id * (size_t)N + (size_t)row1] = sum1;
    }
#elif defined(__gfx942__)
    const int warps_per_block = blockDim.x / warpSize;
    const int wid = threadIdx.x / warpSize;
    const int lane = threadIdx.x & (warpSize - 1);
    const int row0 = blockIdx.x * warps_per_block + wid;
    if (row0 >= N) return;
    const int split_id = blockIdx.y;
    const int num_splits = gridDim.y;
    const int n_blks_total = K >> 4;
    const int total_pairs = K >> 5;
    const int pairs_per_split = (total_pairs + num_splits - 1) / num_splits;
    const int p_begin = split_id * pairs_per_split;
    const int p_end = (p_begin + pairs_per_split < total_pairs) ? (p_begin + pairs_per_split) : total_pairs;
    const uint8_t* wr0 = w_fp4 + (size_t)row0 * (size_t)(K >> 1);
    const uint8_t* sr0 = w_sc + (size_t)row0 * (size_t)n_blks_total;
    const uint4* x_u4 = reinterpret_cast<const uint4*>(x);
    float sum0 = 0.0f;
    for (int p = p_begin + lane; p < p_end; p += 64) {
        const uint4 xv0 = x_u4[p * 4];
        const uint4 xv1 = x_u4[p * 4 + 1];
        const uint4 xv2 = x_u4[p * 4 + 2];
        const uint4 xv3 = x_u4[p * 4 + 3];
        const mg_u32x4_t w0 = mg_w_load_u4(wr0 + (size_t)p * 16u);
        const uint16_t s0p = mg_w_load_u16(sr0 + (size_t)p * 2u);
        sum0 += mg_dot16_e2m1_vec(xv0, xv1, w0[0], w0[1], mg_e4m3((uint8_t)(s0p & 0xFFu)));
        sum0 += mg_dot16_e2m1_vec(xv2, xv3, w0[2], w0[3], mg_e4m3((uint8_t)(s0p >> 8)));
    }
    sum0 = mg_warp_sum(sum0);
    if (lane == 0) partial[(size_t)split_id * (size_t)N + (size_t)row0] = sum0;
#else
    __shared__ uint4 sh_x[kMgTileK / 8];
    const int warps_per_block = blockDim.x / warpSize;
    const int wid = threadIdx.x / warpSize;
    const int lane = threadIdx.x & (warpSize - 1);
    const int row0 = (blockIdx.x * warps_per_block + wid) * 2;
    const int row1 = row0 + 1;
    const int split_id = blockIdx.y;
    const int num_splits = gridDim.y;

    const int n_blks_total = K >> 4;
    const int total_pairs = K >> 5;
    const int pairs_per_split = (total_pairs + num_splits - 1) / num_splits;
    const int p_begin = split_id * pairs_per_split;
    const int p_end = (p_begin + pairs_per_split < total_pairs) ? (p_begin + pairs_per_split) : total_pairs;

    const size_t w_stride = (size_t)(K >> 1);
    const size_t sc_stride = (size_t)n_blks_total;
    const uint8_t* wr0 = (row0 < N) ? (w_fp4 + (size_t)row0 * w_stride) : nullptr;
    const uint8_t* sr0 = (row0 < N) ? (w_sc + (size_t)row0 * sc_stride) : nullptr;
    const uint8_t* wr1 = (row1 < N) ? (w_fp4 + (size_t)row1 * w_stride) : nullptr;
    const uint8_t* sr1 = (row1 < N) ? (w_sc + (size_t)row1 * sc_stride) : nullptr;

    float sum0 = 0.0f;
    float sum1 = 0.0f;
    constexpr int kTilePairs = kMgTileK >> 5;

    for (int p0 = p_begin; p0 < p_end; p0 += kTilePairs) {
        const int tile_pairs = (p0 + kTilePairs <= p_end) ? kTilePairs : (p_end - p0);
        const int n_u4 = tile_pairs << 2;
        const uint4* x_u4 = reinterpret_cast<const uint4*>(x + ((size_t)p0 << 5));
        for (int i = threadIdx.x; i < n_u4; i += blockDim.x) {
            sh_x[i] = x_u4[i];
        }
        __syncthreads();

        if (wr0 && wr1) {
            for (int tp = lane; tp < tile_pairs; tp += warpSize) {
                const int p = p0 + tp;
                const uint4 xv0 = sh_x[tp * 4];
                const uint4 xv1 = sh_x[tp * 4 + 1];
                const uint4 xv2 = sh_x[tp * 4 + 2];
                const uint4 xv3 = sh_x[tp * 4 + 3];
                const mg_f32x2_t fx0[8] = {
                    mg_bf16x2_u32_to_v2(xv0.x), mg_bf16x2_u32_to_v2(xv0.y),
                    mg_bf16x2_u32_to_v2(xv0.z), mg_bf16x2_u32_to_v2(xv0.w),
                    mg_bf16x2_u32_to_v2(xv1.x), mg_bf16x2_u32_to_v2(xv1.y),
                    mg_bf16x2_u32_to_v2(xv1.z), mg_bf16x2_u32_to_v2(xv1.w)
                };
                const mg_f32x2_t fx1[8] = {
                    mg_bf16x2_u32_to_v2(xv2.x), mg_bf16x2_u32_to_v2(xv2.y),
                    mg_bf16x2_u32_to_v2(xv2.z), mg_bf16x2_u32_to_v2(xv2.w),
                    mg_bf16x2_u32_to_v2(xv3.x), mg_bf16x2_u32_to_v2(xv3.y),
                    mg_bf16x2_u32_to_v2(xv3.z), mg_bf16x2_u32_to_v2(xv3.w)
                };
                const mg_u32x4_t w0 = mg_w_load_u4(wr0 + (size_t)p * 16u);
                const uint16_t s0p = mg_w_load_u16(sr0 + (size_t)p * 2u);
                const mg_u32x4_t w1 = mg_w_load_u4(wr1 + (size_t)p * 16u);
                const uint16_t s1p = mg_w_load_u16(sr1 + (size_t)p * 2u);
                sum0 += mg_dot16_e2m1_pk(fx0, w0[0], w0[1], mg_e4m3((uint8_t)(s0p & 0xFFu)));
                sum0 += mg_dot16_e2m1_pk(fx1, w0[2], w0[3], mg_e4m3((uint8_t)(s0p >> 8)));
                sum1 += mg_dot16_e2m1_pk(fx0, w1[0], w1[1], mg_e4m3((uint8_t)(s1p & 0xFFu)));
                sum1 += mg_dot16_e2m1_pk(fx1, w1[2], w1[3], mg_e4m3((uint8_t)(s1p >> 8)));
            }
        } else if (wr0) {
            for (int tp = lane; tp < tile_pairs; tp += warpSize) {
                const int p = p0 + tp;
                const uint4 xv0 = sh_x[tp * 4];
                const uint4 xv1 = sh_x[tp * 4 + 1];
                const uint4 xv2 = sh_x[tp * 4 + 2];
                const uint4 xv3 = sh_x[tp * 4 + 3];
                const mg_u32x4_t w0 = mg_w_load_u4(wr0 + (size_t)p * 16u);
                const uint16_t s0p = mg_w_load_u16(sr0 + (size_t)p * 2u);
                sum0 += mg_dot16_e2m1_vec(xv0, xv1, w0[0], w0[1], mg_e4m3((uint8_t)(s0p & 0xFFu)));
                sum0 += mg_dot16_e2m1_vec(xv2, xv3, w0[2], w0[3], mg_e4m3((uint8_t)(s0p >> 8)));
            }
        }
        if (p0 + kTilePairs < p_end) __syncthreads();
    }

    if (wr0) {
        sum0 = mg_warp_sum(sum0);
        if (lane == 0) partial[(size_t)split_id * (size_t)N + (size_t)row0] = sum0;
    }
    if (wr1) {
        sum1 = mg_warp_sum(sum1);
        if (lane == 0) partial[(size_t)split_id * (size_t)N + (size_t)row1] = sum1;
    }
#endif
}

__global__ void mg_splitk_reduce_bf16_kernel(
    const float* __restrict__ partial,
    float global_scale,
    __hip_bfloat16* __restrict__ y,
    int N,
    int num_splits) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N) return;
    float acc = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        acc += partial[(size_t)s * (size_t)N + (size_t)row];
    }
    y[row] = mg_f2bf(acc * global_scale);
}

__global__ void mg_nvfp4_gemv_t1_nr2_kernel(
    const __hip_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_fp4,
    const uint8_t* __restrict__ w_sc,
    float global_scale,
    __hip_bfloat16* __restrict__ y,
    int N,
    int K) {
#if defined(__gfx950__)
    const int warps_per_block = blockDim.x / warpSize;
    const int wid = threadIdx.x / warpSize;
    const int lane = threadIdx.x & (warpSize - 1);
    const int row0 = (blockIdx.x * warps_per_block + wid) * 2;
    const int row1 = row0 + 1;

    const int n_blks_total = K >> 4;
    const int total_pairs = K >> 5;
    const size_t w_stride = (size_t)(K >> 1);
    const size_t sc_stride = (size_t)n_blks_total;
    const uint8_t* wr0 = (row0 < N) ? (w_fp4 + (size_t)row0 * w_stride) : nullptr;
    const uint8_t* sr0 = (row0 < N) ? (w_sc + (size_t)row0 * sc_stride) : nullptr;
    const uint8_t* wr1 = (row1 < N) ? (w_fp4 + (size_t)row1 * w_stride) : nullptr;
    const uint8_t* sr1 = (row1 < N) ? (w_sc + (size_t)row1 * sc_stride) : nullptr;
    const uint4* x_u4 = reinterpret_cast<const uint4*>(x);

    float sum0 = 0.0f;
    float sum1 = 0.0f;
    if (wr0 && wr1) {
        for (int p = lane; p < total_pairs; p += 64) {
            const uint4 xv0 = x_u4[p * 4];
            const uint4 xv1 = x_u4[p * 4 + 1];
            const uint4 xv2 = x_u4[p * 4 + 2];
            const uint4 xv3 = x_u4[p * 4 + 3];
            const mg_u32x4_t w0 = mg_nt_load_u4(wr0 + (size_t)p * 16u);
            const uint16_t s0p = mg_nt_load_u16(sr0 + (size_t)p * 2u);
            const mg_u32x4_t w1 = mg_nt_load_u4(wr1 + (size_t)p * 16u);
            const uint16_t s1p = mg_nt_load_u16(sr1 + (size_t)p * 2u);
            const mg_f32x2_t sc0 = mg_e4m3x2_gfx950(s0p);
            const mg_f32x2_t sc1 = mg_e4m3x2_gfx950(s1p);
            sum0 = fmaf(mg_dot16_e2m1_fdot2_gfx950(xv0, xv1, w0[0], w0[1]), sc0[0],
                   fmaf(mg_dot16_e2m1_fdot2_gfx950(xv2, xv3, w0[2], w0[3]), sc0[1], sum0));
            sum1 = fmaf(mg_dot16_e2m1_fdot2_gfx950(xv0, xv1, w1[0], w1[1]), sc1[0],
                   fmaf(mg_dot16_e2m1_fdot2_gfx950(xv2, xv3, w1[2], w1[3]), sc1[1], sum1));
        }
    } else if (wr0) {
        for (int p = lane; p < total_pairs; p += 64) {
            const uint4 xv0 = x_u4[p * 4];
            const uint4 xv1 = x_u4[p * 4 + 1];
            const uint4 xv2 = x_u4[p * 4 + 2];
            const uint4 xv3 = x_u4[p * 4 + 3];
            const mg_u32x4_t w0 = mg_nt_load_u4(wr0 + (size_t)p * 16u);
            const uint16_t s0p = mg_nt_load_u16(sr0 + (size_t)p * 2u);
            const mg_f32x2_t sc0 = mg_e4m3x2_gfx950(s0p);
            sum0 = fmaf(mg_dot16_e2m1_fdot2_gfx950(xv0, xv1, w0[0], w0[1]), sc0[0],
                   fmaf(mg_dot16_e2m1_fdot2_gfx950(xv2, xv3, w0[2], w0[3]), sc0[1], sum0));
        }
    }
    if (wr0) {
        sum0 = mg_warp_sum(sum0);
        if (lane == 0) y[row0] = mg_f2bf(sum0 * global_scale);
    }
    if (wr1) {
        sum1 = mg_warp_sum(sum1);
        if (lane == 0) y[row1] = mg_f2bf(sum1 * global_scale);
    }
#elif defined(__gfx942__)
    const int warps_per_block = blockDim.x / warpSize;
    const int wid = threadIdx.x / warpSize;
    const int lane = threadIdx.x & (warpSize - 1);
    const int row0 = blockIdx.x * warps_per_block + wid;
    if (row0 >= N) return;
    const int n_blks_total = K >> 4;
    const int total_pairs = K >> 5;
    const uint8_t* wr0 = w_fp4 + (size_t)row0 * (size_t)(K >> 1);
    const uint8_t* sr0 = w_sc + (size_t)row0 * (size_t)n_blks_total;
    const uint4* x_u4 = reinterpret_cast<const uint4*>(x);
    float sum0 = 0.0f;
    for (int p = lane; p < total_pairs; p += 64) {
        const uint4 xv0 = x_u4[p * 4];
        const uint4 xv1 = x_u4[p * 4 + 1];
        const uint4 xv2 = x_u4[p * 4 + 2];
        const uint4 xv3 = x_u4[p * 4 + 3];
        const mg_u32x4_t w0 = mg_w_load_u4(wr0 + (size_t)p * 16u);
        const uint16_t s0p = mg_w_load_u16(sr0 + (size_t)p * 2u);
        sum0 += mg_dot16_e2m1_vec(xv0, xv1, w0[0], w0[1], mg_e4m3((uint8_t)(s0p & 0xFFu)));
        sum0 += mg_dot16_e2m1_vec(xv2, xv3, w0[2], w0[3], mg_e4m3((uint8_t)(s0p >> 8)));
    }
    sum0 = mg_warp_sum(sum0);
    if (lane == 0) y[row0] = mg_f2bf(sum0 * global_scale);
#else
    __shared__ uint4 sh_x[kMgTileK / 8];
    const int warps_per_block = blockDim.x / warpSize;
    const int wid = threadIdx.x / warpSize;
    const int lane = threadIdx.x & (warpSize - 1);
    const int row0 = (blockIdx.x * warps_per_block + wid) * 2;
    const int row1 = row0 + 1;

    const int n_blks_total = K >> 4;
    const size_t w_stride = (size_t)(K >> 1);
    const size_t sc_stride = (size_t)n_blks_total;
    const uint8_t* wr0 = (row0 < N) ? (w_fp4 + (size_t)row0 * w_stride) : nullptr;
    const uint8_t* sr0 = (row0 < N) ? (w_sc + (size_t)row0 * sc_stride) : nullptr;
    const uint8_t* wr1 = (row1 < N) ? (w_fp4 + (size_t)row1 * w_stride) : nullptr;
    const uint8_t* sr1 = (row1 < N) ? (w_sc + (size_t)row1 * sc_stride) : nullptr;

    float sum0 = 0.0f;
    float sum1 = 0.0f;

    for (int k0 = 0; k0 < K; k0 += kMgTileK) {
        const int tile_k = (k0 + kMgTileK <= K) ? kMgTileK : (K - k0);
        const int n_u4 = tile_k >> 3;
        const uint4* x_u4 = reinterpret_cast<const uint4*>(x + k0);
        for (int i = threadIdx.x; i < n_u4; i += blockDim.x) {
            sh_x[i] = x_u4[i];
        }
        __syncthreads();

        const int tile_pairs = tile_k >> 5;
        const int p_base = k0 >> 5;
        if (wr0 && wr1) {
            for (int tp = lane; tp < tile_pairs; tp += warpSize) {
                const int p = p_base + tp;
                const uint4 xv0 = sh_x[tp * 4];
                const uint4 xv1 = sh_x[tp * 4 + 1];
                const uint4 xv2 = sh_x[tp * 4 + 2];
                const uint4 xv3 = sh_x[tp * 4 + 3];
                const mg_f32x2_t fx0[8] = {
                    mg_bf16x2_u32_to_v2(xv0.x), mg_bf16x2_u32_to_v2(xv0.y),
                    mg_bf16x2_u32_to_v2(xv0.z), mg_bf16x2_u32_to_v2(xv0.w),
                    mg_bf16x2_u32_to_v2(xv1.x), mg_bf16x2_u32_to_v2(xv1.y),
                    mg_bf16x2_u32_to_v2(xv1.z), mg_bf16x2_u32_to_v2(xv1.w)
                };
                const mg_f32x2_t fx1[8] = {
                    mg_bf16x2_u32_to_v2(xv2.x), mg_bf16x2_u32_to_v2(xv2.y),
                    mg_bf16x2_u32_to_v2(xv2.z), mg_bf16x2_u32_to_v2(xv2.w),
                    mg_bf16x2_u32_to_v2(xv3.x), mg_bf16x2_u32_to_v2(xv3.y),
                    mg_bf16x2_u32_to_v2(xv3.z), mg_bf16x2_u32_to_v2(xv3.w)
                };
                const mg_u32x4_t w0 = mg_w_load_u4(wr0 + (size_t)p * 16u);
                const uint16_t s0p = mg_w_load_u16(sr0 + (size_t)p * 2u);
                const mg_u32x4_t w1 = mg_w_load_u4(wr1 + (size_t)p * 16u);
                const uint16_t s1p = mg_w_load_u16(sr1 + (size_t)p * 2u);
                sum0 += mg_dot16_e2m1_pk(fx0, w0[0], w0[1], mg_e4m3((uint8_t)(s0p & 0xFFu)));
                sum0 += mg_dot16_e2m1_pk(fx1, w0[2], w0[3], mg_e4m3((uint8_t)(s0p >> 8)));
                sum1 += mg_dot16_e2m1_pk(fx0, w1[0], w1[1], mg_e4m3((uint8_t)(s1p & 0xFFu)));
                sum1 += mg_dot16_e2m1_pk(fx1, w1[2], w1[3], mg_e4m3((uint8_t)(s1p >> 8)));
            }
        } else if (wr0) {
            for (int tp = lane; tp < tile_pairs; tp += warpSize) {
                const int p = p_base + tp;
                const uint4 xv0 = sh_x[tp * 4];
                const uint4 xv1 = sh_x[tp * 4 + 1];
                const uint4 xv2 = sh_x[tp * 4 + 2];
                const uint4 xv3 = sh_x[tp * 4 + 3];
                const mg_u32x4_t w0 = mg_w_load_u4(wr0 + (size_t)p * 16u);
                const uint16_t s0p = mg_w_load_u16(sr0 + (size_t)p * 2u);
                sum0 += mg_dot16_e2m1_vec(xv0, xv1, w0[0], w0[1], mg_e4m3((uint8_t)(s0p & 0xFFu)));
                sum0 += mg_dot16_e2m1_vec(xv2, xv3, w0[2], w0[3], mg_e4m3((uint8_t)(s0p >> 8)));
            }
        }
        if (k0 + kMgTileK < K) __syncthreads();
    }

    if (wr0) {
        sum0 = mg_warp_sum(sum0);
        if (lane == 0) y[row0] = mg_f2bf(sum0 * global_scale);
    }
    if (wr1) {
        sum1 = mg_warp_sum(sum1);
        if (lane == 0) y[row1] = mg_f2bf(sum1 * global_scale);
    }
#endif
}

template <int BM>
__global__ void mg_nvfp4_gemv_multi_m_kernel(
    const __hip_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_fp4,
    const uint8_t* __restrict__ w_sc,
    float global_scale,
    __hip_bfloat16* __restrict__ y,
    int N,
    int K) {
    const int warps_per_block = blockDim.x / warpSize;
    const int wid = threadIdx.x / warpSize;
    const int lane = threadIdx.x & (warpSize - 1);
    const int row = blockIdx.x * warps_per_block + wid;
    if (row >= N) return;

    const int n_blks = K >> 4;
    const uint8_t* wr = w_fp4 + (size_t)row * (size_t)(K >> 1);
    const uint8_t* sr = w_sc + (size_t)row * (size_t)n_blks;

    float sums[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) sums[m] = 0.0f;

    const int n_pairs = K >> 5;
    for (int p = lane; p < n_pairs; p += warpSize) {
        const mg_u32x4_t w16 = mg_nt_load_u4(wr + (size_t)p * 16u);
        const uint16_t sp = mg_nt_load_u16(sr + (size_t)p * 2u);
        float wv[16];
        mg_unpack16_e2m1_scaled(w16[0], w16[1], mg_e4m3((uint8_t)(sp & 0xFFu)), wv);
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            const __hip_bfloat16* xm = x + (size_t)m * (size_t)K + (size_t)p * 32u;
            sums[m] += mg_dot16_f32_bf16(*reinterpret_cast<const uint4*>(xm),
                                         *reinterpret_cast<const uint4*>(xm + 8), wv);
        }
        mg_unpack16_e2m1_scaled(w16[2], w16[3], mg_e4m3((uint8_t)(sp >> 8)), wv);
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            const __hip_bfloat16* xm = x + (size_t)m * (size_t)K + (size_t)p * 32u + 16u;
            sums[m] += mg_dot16_f32_bf16(*reinterpret_cast<const uint4*>(xm),
                                         *reinterpret_cast<const uint4*>(xm + 8), wv);
        }
    }

    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        sums[m] = mg_warp_sum(sums[m]);
        if (lane == 0) {
            y[(size_t)m * (size_t)N + (size_t)row] = mg_f2bf(sums[m] * global_scale);
        }
    }
}

template <int MAX_M>
__global__ void mg_nvfp4_gemv_multi_m_rt_kernel(
    const __hip_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_fp4,
    const uint8_t* __restrict__ w_sc,
    float global_scale,
    __hip_bfloat16* __restrict__ y,
    int M,
    int N,
    int K) {
    const int warps_per_block = blockDim.x / warpSize;
    const int wid = threadIdx.x / warpSize;
    const int lane = threadIdx.x & (warpSize - 1);
    const int row = blockIdx.x * warps_per_block + wid;
    if (row >= N) return;

    const int n_blks = K >> 4;
    const uint8_t* wr = w_fp4 + (size_t)row * (size_t)(K >> 1);
    const uint8_t* sr = w_sc + (size_t)row * (size_t)n_blks;

    float sums[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) sums[m] = 0.0f;

    const int n_pairs = K >> 5;
    for (int p = lane; p < n_pairs; p += warpSize) {
        const mg_u32x4_t w16 = mg_nt_load_u4(wr + (size_t)p * 16u);
        const uint16_t sp = mg_nt_load_u16(sr + (size_t)p * 2u);
        float wv[16];
        mg_unpack16_e2m1_scaled(w16[0], w16[1], mg_e4m3((uint8_t)(sp & 0xFFu)), wv);
        for (int m = 0; m < M; ++m) {
            const __hip_bfloat16* xm = x + (size_t)m * (size_t)K + (size_t)p * 32u;
            sums[m] += mg_dot16_f32_bf16(*reinterpret_cast<const uint4*>(xm),
                                         *reinterpret_cast<const uint4*>(xm + 8), wv);
        }
        mg_unpack16_e2m1_scaled(w16[2], w16[3], mg_e4m3((uint8_t)(sp >> 8)), wv);
        for (int m = 0; m < M; ++m) {
            const __hip_bfloat16* xm = x + (size_t)m * (size_t)K + (size_t)p * 32u + 16u;
            sums[m] += mg_dot16_f32_bf16(*reinterpret_cast<const uint4*>(xm),
                                         *reinterpret_cast<const uint4*>(xm + 8), wv);
        }
    }

    for (int m = 0; m < M; ++m) {
        sums[m] = mg_warp_sum(sums[m]);
        if (lane == 0) {
            y[(size_t)m * (size_t)N + (size_t)row] = mg_f2bf(sums[m] * global_scale);
        }
    }
}

__global__ void mg_nvfp4_gemv_qkvg_t1_nr2_kernel(
    const __hip_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ wq_fp4, const uint8_t* __restrict__ wq_sc, float gsq, int Nq, __hip_bfloat16* __restrict__ yq,
    const uint8_t* __restrict__ wk_fp4, const uint8_t* __restrict__ wk_sc, float gsk, int Nk, __hip_bfloat16* __restrict__ yk,
    const uint8_t* __restrict__ wv_fp4, const uint8_t* __restrict__ wv_sc, float gsv, int Nv, __hip_bfloat16* __restrict__ yv,
    const uint8_t* __restrict__ wg_fp4, const uint8_t* __restrict__ wg_sc, float gsg, int Ng, __hip_bfloat16* __restrict__ yg,
    int K) {
#if defined(__gfx950__)
    const int warps_per_block = blockDim.x / warpSize;
    const int wid = threadIdx.x / warpSize;
    const int lane = threadIdx.x & (warpSize - 1);
    const int g_row0 = (blockIdx.x * warps_per_block + wid) * 2;
    const int g_row1 = g_row0 + 1;
    const int total_N = Nq + Nk + Nv + Ng;

    auto resolve = [&](int gr, const uint8_t*& wf, const uint8_t*& ws, float& gs, __hip_bfloat16*& yd, int& lr) {
        if (gr >= total_N) {
            wf = nullptr; ws = nullptr; gs = 0.0f; yd = nullptr; lr = 0;
            return;
        }
        if (gr < Nq) {
            wf = wq_fp4; ws = wq_sc; gs = gsq; yd = yq; lr = gr;
        } else if (gr < Nq + Nk) {
            wf = wk_fp4; ws = wk_sc; gs = gsk; yd = yk; lr = gr - Nq;
        } else if (gr < Nq + Nk + Nv) {
            wf = wv_fp4; ws = wv_sc; gs = gsv; yd = yv; lr = gr - Nq - Nk;
        } else {
            wf = wg_fp4; ws = wg_sc; gs = gsg; yd = yg; lr = gr - Nq - Nk - Nv;
        }
    };

    const uint8_t *wf0, *ws0, *wf1, *ws1;
    float gs0, gs1;
    __hip_bfloat16 *yd0, *yd1;
    int lr0, lr1;
    resolve(g_row0, wf0, ws0, gs0, yd0, lr0);
    resolve(g_row1, wf1, ws1, gs1, yd1, lr1);

    const int n_blks_total = K >> 4;
    const int total_pairs = K >> 5;
    const uint8_t* wr0 = wf0 ? (wf0 + (size_t)lr0 * (size_t)(K >> 1)) : nullptr;
    const uint8_t* sr0 = ws0 ? (ws0 + (size_t)lr0 * (size_t)n_blks_total) : nullptr;
    const uint8_t* wr1 = wf1 ? (wf1 + (size_t)lr1 * (size_t)(K >> 1)) : nullptr;
    const uint8_t* sr1 = ws1 ? (ws1 + (size_t)lr1 * (size_t)n_blks_total) : nullptr;
    const uint4* x_u4 = reinterpret_cast<const uint4*>(x);

    float sum0 = 0.0f;
    float sum1 = 0.0f;
    if (wr0 && wr1) {
        for (int p = lane; p < total_pairs; p += 64) {
            const uint4 xv0 = x_u4[p * 4];
            const uint4 xv1 = x_u4[p * 4 + 1];
            const uint4 xv2 = x_u4[p * 4 + 2];
            const uint4 xv3 = x_u4[p * 4 + 3];
            const mg_u32x4_t w0 = mg_nt_load_u4(wr0 + (size_t)p * 16u);
            const uint16_t s0p = mg_nt_load_u16(sr0 + (size_t)p * 2u);
            const mg_u32x4_t w1 = mg_nt_load_u4(wr1 + (size_t)p * 16u);
            const uint16_t s1p = mg_nt_load_u16(sr1 + (size_t)p * 2u);
            const mg_f32x2_t sc0 = mg_e4m3x2_gfx950(s0p);
            const mg_f32x2_t sc1 = mg_e4m3x2_gfx950(s1p);
            sum0 = fmaf(mg_dot16_e2m1_fdot2_gfx950(xv0, xv1, w0[0], w0[1]), sc0[0],
                   fmaf(mg_dot16_e2m1_fdot2_gfx950(xv2, xv3, w0[2], w0[3]), sc0[1], sum0));
            sum1 = fmaf(mg_dot16_e2m1_fdot2_gfx950(xv0, xv1, w1[0], w1[1]), sc1[0],
                   fmaf(mg_dot16_e2m1_fdot2_gfx950(xv2, xv3, w1[2], w1[3]), sc1[1], sum1));
        }
    } else if (wr0) {
        for (int p = lane; p < total_pairs; p += 64) {
            const uint4 xv0 = x_u4[p * 4];
            const uint4 xv1 = x_u4[p * 4 + 1];
            const uint4 xv2 = x_u4[p * 4 + 2];
            const uint4 xv3 = x_u4[p * 4 + 3];
            const mg_u32x4_t w0 = mg_nt_load_u4(wr0 + (size_t)p * 16u);
            const uint16_t s0p = mg_nt_load_u16(sr0 + (size_t)p * 2u);
            const mg_f32x2_t sc0 = mg_e4m3x2_gfx950(s0p);
            sum0 = fmaf(mg_dot16_e2m1_fdot2_gfx950(xv0, xv1, w0[0], w0[1]), sc0[0],
                   fmaf(mg_dot16_e2m1_fdot2_gfx950(xv2, xv3, w0[2], w0[3]), sc0[1], sum0));
        }
    }
    if (wr0) {
        sum0 = mg_warp_sum(sum0);
        if (lane == 0) yd0[lr0] = mg_f2bf(sum0 * gs0);
    }
    if (wr1) {
        sum1 = mg_warp_sum(sum1);
        if (lane == 0) yd1[lr1] = mg_f2bf(sum1 * gs1);
    }
#elif defined(__gfx942__)
    const int warps_per_block = blockDim.x / warpSize;
    const int wid = threadIdx.x / warpSize;
    const int lane = threadIdx.x & (warpSize - 1);
    const int g_row0 = blockIdx.x * warps_per_block + wid;
    const int total_N = Nq + Nk + Nv + Ng;
    if (g_row0 >= total_N) return;
    const uint8_t* wf0 = nullptr;
    const uint8_t* ws0 = nullptr;
    float gs0 = 0.0f;
    __hip_bfloat16* yd0 = nullptr;
    int lr0 = 0;
    if (g_row0 < Nq) {
        wf0 = wq_fp4; ws0 = wq_sc; gs0 = gsq; yd0 = yq; lr0 = g_row0;
    } else if (g_row0 < Nq + Nk) {
        wf0 = wk_fp4; ws0 = wk_sc; gs0 = gsk; yd0 = yk; lr0 = g_row0 - Nq;
    } else if (g_row0 < Nq + Nk + Nv) {
        wf0 = wv_fp4; ws0 = wv_sc; gs0 = gsv; yd0 = yv; lr0 = g_row0 - Nq - Nk;
    } else {
        wf0 = wg_fp4; ws0 = wg_sc; gs0 = gsg; yd0 = yg; lr0 = g_row0 - Nq - Nk - Nv;
    }
    const int n_blks_total = K >> 4;
    const int total_pairs = K >> 5;
    const uint8_t* wr0 = wf0 + (size_t)lr0 * (size_t)(K >> 1);
    const uint8_t* sr0 = ws0 + (size_t)lr0 * (size_t)n_blks_total;
    const uint4* x_u4 = reinterpret_cast<const uint4*>(x);
    float sum0 = 0.0f;
    for (int p = lane; p < total_pairs; p += 64) {
        const uint4 xv0 = x_u4[p * 4];
        const uint4 xv1 = x_u4[p * 4 + 1];
        const uint4 xv2 = x_u4[p * 4 + 2];
        const uint4 xv3 = x_u4[p * 4 + 3];
        const mg_u32x4_t w0 = mg_w_load_u4(wr0 + (size_t)p * 16u);
        const uint16_t s0p = mg_w_load_u16(sr0 + (size_t)p * 2u);
        sum0 += mg_dot16_e2m1_vec(xv0, xv1, w0[0], w0[1], mg_e4m3((uint8_t)(s0p & 0xFFu)));
        sum0 += mg_dot16_e2m1_vec(xv2, xv3, w0[2], w0[3], mg_e4m3((uint8_t)(s0p >> 8)));
    }
    sum0 = mg_warp_sum(sum0);
    if (lane == 0) yd0[lr0] = mg_f2bf(sum0 * gs0);
#else
    __shared__ uint4 sh_x[kMgTileK / 8];
    const int warps_per_block = blockDim.x / warpSize;
    const int wid = threadIdx.x / warpSize;
    const int lane = threadIdx.x & (warpSize - 1);
    const int g_row0 = (blockIdx.x * warps_per_block + wid) * 2;
    const int g_row1 = g_row0 + 1;
    const int total_N = Nq + Nk + Nv + Ng;

    auto resolve = [&](int gr, const uint8_t*& wf, const uint8_t*& ws, float& gs, __hip_bfloat16*& yd, int& lr) {
        if (gr >= total_N) {
            wf = nullptr; ws = nullptr; gs = 0.0f; yd = nullptr; lr = 0;
            return;
        }
        if (gr < Nq) {
            wf = wq_fp4; ws = wq_sc; gs = gsq; yd = yq; lr = gr;
        } else if (gr < Nq + Nk) {
            wf = wk_fp4; ws = wk_sc; gs = gsk; yd = yk; lr = gr - Nq;
        } else if (gr < Nq + Nk + Nv) {
            wf = wv_fp4; ws = wv_sc; gs = gsv; yd = yv; lr = gr - Nq - Nk;
        } else {
            wf = wg_fp4; ws = wg_sc; gs = gsg; yd = yg; lr = gr - Nq - Nk - Nv;
        }
    };

    const uint8_t *wf0, *ws0, *wf1, *ws1;
    float gs0, gs1;
    __hip_bfloat16 *yd0, *yd1;
    int lr0, lr1;
    resolve(g_row0, wf0, ws0, gs0, yd0, lr0);
    resolve(g_row1, wf1, ws1, gs1, yd1, lr1);

    const int n_blks_total = K >> 4;
    const uint8_t* wr0 = wf0 ? (wf0 + (size_t)lr0 * (size_t)(K >> 1)) : nullptr;
    const uint8_t* sr0 = ws0 ? (ws0 + (size_t)lr0 * (size_t)n_blks_total) : nullptr;
    const uint8_t* wr1 = wf1 ? (wf1 + (size_t)lr1 * (size_t)(K >> 1)) : nullptr;
    const uint8_t* sr1 = ws1 ? (ws1 + (size_t)lr1 * (size_t)n_blks_total) : nullptr;

    float sum0 = 0.0f;
    float sum1 = 0.0f;

    for (int k0 = 0; k0 < K; k0 += kMgTileK) {
        const int tile_k = (k0 + kMgTileK <= K) ? kMgTileK : (K - k0);
        const int n_u4 = tile_k >> 3;
        const uint4* x_u4 = reinterpret_cast<const uint4*>(x + k0);
        for (int i = threadIdx.x; i < n_u4; i += blockDim.x) {
            sh_x[i] = x_u4[i];
        }
        __syncthreads();

        const int tile_pairs = tile_k >> 5;
        const int p_base = k0 >> 5;
        if (wr0 && wr1) {
            for (int tp = lane; tp < tile_pairs; tp += warpSize) {
                const int p = p_base + tp;
                const uint4 xv0 = sh_x[tp * 4];
                const uint4 xv1 = sh_x[tp * 4 + 1];
                const uint4 xv2 = sh_x[tp * 4 + 2];
                const uint4 xv3 = sh_x[tp * 4 + 3];
                const mg_f32x2_t fx0[8] = {
                    mg_bf16x2_u32_to_v2(xv0.x), mg_bf16x2_u32_to_v2(xv0.y),
                    mg_bf16x2_u32_to_v2(xv0.z), mg_bf16x2_u32_to_v2(xv0.w),
                    mg_bf16x2_u32_to_v2(xv1.x), mg_bf16x2_u32_to_v2(xv1.y),
                    mg_bf16x2_u32_to_v2(xv1.z), mg_bf16x2_u32_to_v2(xv1.w)
                };
                const mg_f32x2_t fx1[8] = {
                    mg_bf16x2_u32_to_v2(xv2.x), mg_bf16x2_u32_to_v2(xv2.y),
                    mg_bf16x2_u32_to_v2(xv2.z), mg_bf16x2_u32_to_v2(xv2.w),
                    mg_bf16x2_u32_to_v2(xv3.x), mg_bf16x2_u32_to_v2(xv3.y),
                    mg_bf16x2_u32_to_v2(xv3.z), mg_bf16x2_u32_to_v2(xv3.w)
                };
                const mg_u32x4_t w0 = mg_w_load_u4(wr0 + (size_t)p * 16u);
                const uint16_t s0p = mg_w_load_u16(sr0 + (size_t)p * 2u);
                const mg_u32x4_t w1 = mg_w_load_u4(wr1 + (size_t)p * 16u);
                const uint16_t s1p = mg_w_load_u16(sr1 + (size_t)p * 2u);
                sum0 += mg_dot16_e2m1_pk(fx0, w0[0], w0[1], mg_e4m3((uint8_t)(s0p & 0xFFu)));
                sum0 += mg_dot16_e2m1_pk(fx1, w0[2], w0[3], mg_e4m3((uint8_t)(s0p >> 8)));
                sum1 += mg_dot16_e2m1_pk(fx0, w1[0], w1[1], mg_e4m3((uint8_t)(s1p & 0xFFu)));
                sum1 += mg_dot16_e2m1_pk(fx1, w1[2], w1[3], mg_e4m3((uint8_t)(s1p >> 8)));
            }
        } else if (wr0) {
            for (int tp = lane; tp < tile_pairs; tp += warpSize) {
                const int p = p_base + tp;
                const uint4 xv0 = sh_x[tp * 4];
                const uint4 xv1 = sh_x[tp * 4 + 1];
                const uint4 xv2 = sh_x[tp * 4 + 2];
                const uint4 xv3 = sh_x[tp * 4 + 3];
                const mg_u32x4_t w0 = mg_w_load_u4(wr0 + (size_t)p * 16u);
                const uint16_t s0p = mg_w_load_u16(sr0 + (size_t)p * 2u);
                sum0 += mg_dot16_e2m1_vec(xv0, xv1, w0[0], w0[1], mg_e4m3((uint8_t)(s0p & 0xFFu)));
                sum0 += mg_dot16_e2m1_vec(xv2, xv3, w0[2], w0[3], mg_e4m3((uint8_t)(s0p >> 8)));
            }
        }
        if (k0 + kMgTileK < K) __syncthreads();
    }

    if (wr0) {
        sum0 = mg_warp_sum(sum0);
        if (lane == 0) yd0[lr0] = mg_f2bf(sum0 * gs0);
    }
    if (wr1) {
        sum1 = mg_warp_sum(sum1);
        if (lane == 0) yd1[lr1] = mg_f2bf(sum1 * gs1);
    }
#endif
}

template <int BM>
__global__ void mg_nvfp4_gemv_qkvg_multi_m_kernel(
    const __hip_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ wq_fp4, const uint8_t* __restrict__ wq_sc, float gsq, int Nq, __hip_bfloat16* __restrict__ yq,
    const uint8_t* __restrict__ wk_fp4, const uint8_t* __restrict__ wk_sc, float gsk, int Nk, __hip_bfloat16* __restrict__ yk,
    const uint8_t* __restrict__ wv_fp4, const uint8_t* __restrict__ wv_sc, float gsv, int Nv, __hip_bfloat16* __restrict__ yv,
    const uint8_t* __restrict__ wg_fp4, const uint8_t* __restrict__ wg_sc, float gsg, int Ng, __hip_bfloat16* __restrict__ yg,
    int K) {
    const int warps_per_block = blockDim.x / warpSize;
    const int wid = threadIdx.x / warpSize;
    const int lane = threadIdx.x & (warpSize - 1);
    const int g_row = blockIdx.x * warps_per_block + wid;
    const int total_N = Nq + Nk + Nv + Ng;
    if (g_row >= total_N) return;

    const uint8_t* w_fp4;
    const uint8_t* w_sc;
    float gs;
    __hip_bfloat16* y_dst;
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
    for (int p = lane; p < n_pairs; p += warpSize) {
        const mg_u32x4_t w16 = mg_nt_load_u4(wr + (size_t)p * 16u);
        const uint16_t sp = mg_nt_load_u16(sr + (size_t)p * 2u);
        float wv[16];
        mg_unpack16_e2m1_scaled(w16[0], w16[1], mg_e4m3((uint8_t)(sp & 0xFFu)), wv);
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            const __hip_bfloat16* xm = x + (size_t)m * (size_t)K + (size_t)p * 32u;
            sums[m] += mg_dot16_f32_bf16(*reinterpret_cast<const uint4*>(xm),
                                         *reinterpret_cast<const uint4*>(xm + 8), wv);
        }
        mg_unpack16_e2m1_scaled(w16[2], w16[3], mg_e4m3((uint8_t)(sp >> 8)), wv);
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            const __hip_bfloat16* xm = x + (size_t)m * (size_t)K + (size_t)p * 32u + 16u;
            sums[m] += mg_dot16_f32_bf16(*reinterpret_cast<const uint4*>(xm),
                                         *reinterpret_cast<const uint4*>(xm + 8), wv);
        }
    }

    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        sums[m] = mg_warp_sum(sums[m]);
        if (lane == 0) {
            y_dst[(size_t)m * (size_t)l_N + (size_t)l_row] = mg_f2bf(sums[m] * gs);
        }
    }
}

template <int MAX_M>
__global__ void mg_nvfp4_gemv_qkvg_multi_m_rt_kernel(
    const __hip_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ wq_fp4, const uint8_t* __restrict__ wq_sc, float gsq, int Nq, __hip_bfloat16* __restrict__ yq,
    const uint8_t* __restrict__ wk_fp4, const uint8_t* __restrict__ wk_sc, float gsk, int Nk, __hip_bfloat16* __restrict__ yk,
    const uint8_t* __restrict__ wv_fp4, const uint8_t* __restrict__ wv_sc, float gsv, int Nv, __hip_bfloat16* __restrict__ yv,
    const uint8_t* __restrict__ wg_fp4, const uint8_t* __restrict__ wg_sc, float gsg, int Ng, __hip_bfloat16* __restrict__ yg,
    int M,
    int K) {
    const int warps_per_block = blockDim.x / warpSize;
    const int wid = threadIdx.x / warpSize;
    const int lane = threadIdx.x & (warpSize - 1);
    const int g_row = blockIdx.x * warps_per_block + wid;
    const int total_N = Nq + Nk + Nv + Ng;
    if (g_row >= total_N) return;

    const uint8_t* w_fp4;
    const uint8_t* w_sc;
    float gs;
    __hip_bfloat16* y_dst;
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

    float sums[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) sums[m] = 0.0f;

    const int n_pairs = K >> 5;
    for (int p = lane; p < n_pairs; p += warpSize) {
        const mg_u32x4_t w16 = mg_nt_load_u4(wr + (size_t)p * 16u);
        const uint16_t sp = mg_nt_load_u16(sr + (size_t)p * 2u);
        float wv[16];
        mg_unpack16_e2m1_scaled(w16[0], w16[1], mg_e4m3((uint8_t)(sp & 0xFFu)), wv);
        for (int m = 0; m < M; ++m) {
            const __hip_bfloat16* xm = x + (size_t)m * (size_t)K + (size_t)p * 32u;
            sums[m] += mg_dot16_f32_bf16(*reinterpret_cast<const uint4*>(xm),
                                         *reinterpret_cast<const uint4*>(xm + 8), wv);
        }
        mg_unpack16_e2m1_scaled(w16[2], w16[3], mg_e4m3((uint8_t)(sp >> 8)), wv);
        for (int m = 0; m < M; ++m) {
            const __hip_bfloat16* xm = x + (size_t)m * (size_t)K + (size_t)p * 32u + 16u;
            sums[m] += mg_dot16_f32_bf16(*reinterpret_cast<const uint4*>(xm),
                                         *reinterpret_cast<const uint4*>(xm + 8), wv);
        }
    }

    for (int m = 0; m < M; ++m) {
        sums[m] = mg_warp_sum(sums[m]);
        if (lane == 0) {
            y_dst[(size_t)m * (size_t)l_N + (size_t)l_row] = mg_f2bf(sums[m] * gs);
        }
    }
}

__global__ void mg_nvfp4_gate_up_swiglu_t1_lds_kernel(
    const __hip_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ wg_fp4, const uint8_t* __restrict__ wg_sc, float gsg,
    const uint8_t* __restrict__ wu_fp4, const uint8_t* __restrict__ wu_sc, float gsu,
    __hip_bfloat16* __restrict__ out,
    int inter,
    int K) {
#if defined(__gfx950__)
    const int warps_per_block = blockDim.x / warpSize;
    const int wid = threadIdx.x / warpSize;
    const int lane = threadIdx.x & (warpSize - 1);
    const int row0 = blockIdx.x * warps_per_block + wid;
    if (row0 >= inter) return;

    const int n_blks_total = K >> 4;
    const int total_pairs = K >> 5;
    const size_t w_stride = (size_t)(K >> 1);
    const size_t sc_stride = (size_t)n_blks_total;
    const uint8_t* wgr0 = wg_fp4 + (size_t)row0 * w_stride;
    const uint8_t* sgr0 = wg_sc + (size_t)row0 * sc_stride;
    const uint8_t* wur0 = wu_fp4 + (size_t)row0 * w_stride;
    const uint8_t* sur0 = wu_sc + (size_t)row0 * sc_stride;
    const uint4* x_u4 = reinterpret_cast<const uint4*>(x);

    float g_sum0 = 0.0f;
    float u_sum0 = 0.0f;
    for (int p = lane; p < total_pairs; p += 64) {
        const uint4 xv0 = x_u4[p * 4];
        const uint4 xv1 = x_u4[p * 4 + 1];
        const uint4 xv2 = x_u4[p * 4 + 2];
        const uint4 xv3 = x_u4[p * 4 + 3];
        const mg_u32x4_t wg0 = mg_nt_load_u4(wgr0 + (size_t)p * 16u);
        const uint16_t sg0 = mg_nt_load_u16(sgr0 + (size_t)p * 2u);
        const mg_u32x4_t wu0 = mg_nt_load_u4(wur0 + (size_t)p * 16u);
        const uint16_t su0 = mg_nt_load_u16(sur0 + (size_t)p * 2u);
        const mg_f32x2_t scg0 = mg_e4m3x2_gfx950(sg0);
        const mg_f32x2_t scu0 = mg_e4m3x2_gfx950(su0);
        g_sum0 = fmaf(mg_dot16_e2m1_fdot2_gfx950(xv0, xv1, wg0[0], wg0[1]), scg0[0],
                 fmaf(mg_dot16_e2m1_fdot2_gfx950(xv2, xv3, wg0[2], wg0[3]), scg0[1], g_sum0));
        u_sum0 = fmaf(mg_dot16_e2m1_fdot2_gfx950(xv0, xv1, wu0[0], wu0[1]), scu0[0],
                 fmaf(mg_dot16_e2m1_fdot2_gfx950(xv2, xv3, wu0[2], wu0[3]), scu0[1], u_sum0));
    }
    g_sum0 = mg_warp_sum(g_sum0) * gsg;
    u_sum0 = mg_warp_sum(u_sum0) * gsu;
    if (lane == 0) {
        out[row0] = mg_f2bf((g_sum0 / (1.0f + expf(-g_sum0))) * u_sum0);
    }
#elif defined(__gfx942__)
    const int warps_per_block = blockDim.x / warpSize;
    const int wid = threadIdx.x / warpSize;
    const int lane = threadIdx.x & (warpSize - 1);
    const int row0 = blockIdx.x * warps_per_block + wid;
    if (row0 >= inter) return;
    const int n_blks_total = K >> 4;
    const int total_pairs = K >> 5;
    const size_t w_stride = (size_t)(K >> 1);
    const size_t sc_stride = (size_t)n_blks_total;
    const uint8_t* wgr0 = wg_fp4 + (size_t)row0 * w_stride;
    const uint8_t* sgr0 = wg_sc + (size_t)row0 * sc_stride;
    const uint8_t* wur0 = wu_fp4 + (size_t)row0 * w_stride;
    const uint8_t* sur0 = wu_sc + (size_t)row0 * sc_stride;
    const uint4* x_u4 = reinterpret_cast<const uint4*>(x);
    float g_sum0 = 0.0f;
    float u_sum0 = 0.0f;
    for (int p = lane; p < total_pairs; p += 64) {
        const uint4 xv0 = x_u4[p * 4];
        const uint4 xv1 = x_u4[p * 4 + 1];
        const uint4 xv2 = x_u4[p * 4 + 2];
        const uint4 xv3 = x_u4[p * 4 + 3];
        const mg_u32x4_t wg0 = mg_w_load_u4(wgr0 + (size_t)p * 16u);
        const uint16_t sg0 = mg_w_load_u16(sgr0 + (size_t)p * 2u);
        const mg_u32x4_t wu0 = mg_w_load_u4(wur0 + (size_t)p * 16u);
        const uint16_t su0 = mg_w_load_u16(sur0 + (size_t)p * 2u);
        g_sum0 += mg_dot16_e2m1_vec(xv0, xv1, wg0[0], wg0[1], mg_e4m3((uint8_t)(sg0 & 0xFFu)));
        g_sum0 += mg_dot16_e2m1_vec(xv2, xv3, wg0[2], wg0[3], mg_e4m3((uint8_t)(sg0 >> 8)));
        u_sum0 += mg_dot16_e2m1_vec(xv0, xv1, wu0[0], wu0[1], mg_e4m3((uint8_t)(su0 & 0xFFu)));
        u_sum0 += mg_dot16_e2m1_vec(xv2, xv3, wu0[2], wu0[3], mg_e4m3((uint8_t)(su0 >> 8)));
    }
    g_sum0 = mg_warp_sum(g_sum0) * gsg;
    u_sum0 = mg_warp_sum(u_sum0) * gsu;
    if (lane == 0) {
        out[row0] = mg_f2bf((g_sum0 / (1.0f + expf(-g_sum0))) * u_sum0);
    }
#else
    __shared__ uint4 sh_x[kMgTileK / 8];
    const int warps_per_block = blockDim.x / warpSize;
    const int wid = threadIdx.x / warpSize;
    const int lane = threadIdx.x & (warpSize - 1);
    const int row0 = (blockIdx.x * warps_per_block + wid) * 2;
    const int row1 = row0 + 1;

    const int n_blks_total = K >> 4;
    const size_t w_stride = (size_t)(K >> 1);
    const size_t sc_stride = (size_t)n_blks_total;
    const uint8_t* wgr0 = (row0 < inter) ? (wg_fp4 + (size_t)row0 * w_stride) : nullptr;
    const uint8_t* sgr0 = (row0 < inter) ? (wg_sc + (size_t)row0 * sc_stride) : nullptr;
    const uint8_t* wur0 = (row0 < inter) ? (wu_fp4 + (size_t)row0 * w_stride) : nullptr;
    const uint8_t* sur0 = (row0 < inter) ? (wu_sc + (size_t)row0 * sc_stride) : nullptr;
    const uint8_t* wgr1 = (row1 < inter) ? (wg_fp4 + (size_t)row1 * w_stride) : nullptr;
    const uint8_t* sgr1 = (row1 < inter) ? (wg_sc + (size_t)row1 * sc_stride) : nullptr;
    const uint8_t* wur1 = (row1 < inter) ? (wu_fp4 + (size_t)row1 * w_stride) : nullptr;
    const uint8_t* sur1 = (row1 < inter) ? (wu_sc + (size_t)row1 * sc_stride) : nullptr;

    float g_sum0 = 0.0f, u_sum0 = 0.0f;
    float g_sum1 = 0.0f, u_sum1 = 0.0f;

    for (int k0 = 0; k0 < K; k0 += kMgTileK) {
        const int tile_k = (k0 + kMgTileK <= K) ? kMgTileK : (K - k0);
        const int n_u4 = tile_k >> 3;
        const uint4* x_u4 = reinterpret_cast<const uint4*>(x + k0);
        for (int i = threadIdx.x; i < n_u4; i += blockDim.x) {
            sh_x[i] = x_u4[i];
        }
        __syncthreads();

        const int tile_pairs = tile_k >> 5;
        const int p_base = k0 >> 5;
        if (wgr0 && wgr1) {
            for (int tp = lane; tp < tile_pairs; tp += warpSize) {
                const int p = p_base + tp;
                const uint4 xv0 = sh_x[tp * 4];
                const uint4 xv1 = sh_x[tp * 4 + 1];
                const uint4 xv2 = sh_x[tp * 4 + 2];
                const uint4 xv3 = sh_x[tp * 4 + 3];
                const mg_f32x2_t fx0[8] = {
                    mg_bf16x2_u32_to_v2(xv0.x), mg_bf16x2_u32_to_v2(xv0.y),
                    mg_bf16x2_u32_to_v2(xv0.z), mg_bf16x2_u32_to_v2(xv0.w),
                    mg_bf16x2_u32_to_v2(xv1.x), mg_bf16x2_u32_to_v2(xv1.y),
                    mg_bf16x2_u32_to_v2(xv1.z), mg_bf16x2_u32_to_v2(xv1.w)
                };
                const mg_f32x2_t fx1[8] = {
                    mg_bf16x2_u32_to_v2(xv2.x), mg_bf16x2_u32_to_v2(xv2.y),
                    mg_bf16x2_u32_to_v2(xv2.z), mg_bf16x2_u32_to_v2(xv2.w),
                    mg_bf16x2_u32_to_v2(xv3.x), mg_bf16x2_u32_to_v2(xv3.y),
                    mg_bf16x2_u32_to_v2(xv3.z), mg_bf16x2_u32_to_v2(xv3.w)
                };
                const mg_u32x4_t wg0 = mg_w_load_u4(wgr0 + (size_t)p * 16u);
                const uint16_t sg0 = mg_w_load_u16(sgr0 + (size_t)p * 2u);
                const mg_u32x4_t wu0 = mg_w_load_u4(wur0 + (size_t)p * 16u);
                const uint16_t su0 = mg_w_load_u16(sur0 + (size_t)p * 2u);
                g_sum0 += mg_dot16_e2m1_pk(fx0, wg0[0], wg0[1], mg_e4m3((uint8_t)(sg0 & 0xFFu)));
                g_sum0 += mg_dot16_e2m1_pk(fx1, wg0[2], wg0[3], mg_e4m3((uint8_t)(sg0 >> 8)));
                u_sum0 += mg_dot16_e2m1_pk(fx0, wu0[0], wu0[1], mg_e4m3((uint8_t)(su0 & 0xFFu)));
                u_sum0 += mg_dot16_e2m1_pk(fx1, wu0[2], wu0[3], mg_e4m3((uint8_t)(su0 >> 8)));
                const mg_u32x4_t wg1 = mg_w_load_u4(wgr1 + (size_t)p * 16u);
                const uint16_t sg1 = mg_w_load_u16(sgr1 + (size_t)p * 2u);
                const mg_u32x4_t wu1 = mg_w_load_u4(wur1 + (size_t)p * 16u);
                const uint16_t su1 = mg_w_load_u16(sur1 + (size_t)p * 2u);
                g_sum1 += mg_dot16_e2m1_pk(fx0, wg1[0], wg1[1], mg_e4m3((uint8_t)(sg1 & 0xFFu)));
                g_sum1 += mg_dot16_e2m1_pk(fx1, wg1[2], wg1[3], mg_e4m3((uint8_t)(sg1 >> 8)));
                u_sum1 += mg_dot16_e2m1_pk(fx0, wu1[0], wu1[1], mg_e4m3((uint8_t)(su1 & 0xFFu)));
                u_sum1 += mg_dot16_e2m1_pk(fx1, wu1[2], wu1[3], mg_e4m3((uint8_t)(su1 >> 8)));
            }
        } else if (wgr0) {
            for (int tp = lane; tp < tile_pairs; tp += warpSize) {
                const int p = p_base + tp;
                const uint4 xv0 = sh_x[tp * 4];
                const uint4 xv1 = sh_x[tp * 4 + 1];
                const uint4 xv2 = sh_x[tp * 4 + 2];
                const uint4 xv3 = sh_x[tp * 4 + 3];
                const mg_f32x2_t fx0[8] = {
                    mg_bf16x2_u32_to_v2(xv0.x), mg_bf16x2_u32_to_v2(xv0.y),
                    mg_bf16x2_u32_to_v2(xv0.z), mg_bf16x2_u32_to_v2(xv0.w),
                    mg_bf16x2_u32_to_v2(xv1.x), mg_bf16x2_u32_to_v2(xv1.y),
                    mg_bf16x2_u32_to_v2(xv1.z), mg_bf16x2_u32_to_v2(xv1.w)
                };
                const mg_f32x2_t fx1[8] = {
                    mg_bf16x2_u32_to_v2(xv2.x), mg_bf16x2_u32_to_v2(xv2.y),
                    mg_bf16x2_u32_to_v2(xv2.z), mg_bf16x2_u32_to_v2(xv2.w),
                    mg_bf16x2_u32_to_v2(xv3.x), mg_bf16x2_u32_to_v2(xv3.y),
                    mg_bf16x2_u32_to_v2(xv3.z), mg_bf16x2_u32_to_v2(xv3.w)
                };
                const mg_u32x4_t wg0 = mg_w_load_u4(wgr0 + (size_t)p * 16u);
                const uint16_t sg0 = mg_w_load_u16(sgr0 + (size_t)p * 2u);
                const mg_u32x4_t wu0 = mg_w_load_u4(wur0 + (size_t)p * 16u);
                const uint16_t su0 = mg_w_load_u16(sur0 + (size_t)p * 2u);
                g_sum0 += mg_dot16_e2m1_pk(fx0, wg0[0], wg0[1], mg_e4m3((uint8_t)(sg0 & 0xFFu)));
                g_sum0 += mg_dot16_e2m1_pk(fx1, wg0[2], wg0[3], mg_e4m3((uint8_t)(sg0 >> 8)));
                u_sum0 += mg_dot16_e2m1_pk(fx0, wu0[0], wu0[1], mg_e4m3((uint8_t)(su0 & 0xFFu)));
                u_sum0 += mg_dot16_e2m1_pk(fx1, wu0[2], wu0[3], mg_e4m3((uint8_t)(su0 >> 8)));
            }
        }
        if (k0 + kMgTileK < K) __syncthreads();
    }

    if (wgr0) {
        g_sum0 = mg_warp_sum(g_sum0) * gsg;
        u_sum0 = mg_warp_sum(u_sum0) * gsu;
        if (lane == 0) {
            out[row0] = mg_f2bf((g_sum0 / (1.0f + expf(-g_sum0))) * u_sum0);
        }
    }
    if (wgr1) {
        g_sum1 = mg_warp_sum(g_sum1) * gsg;
        u_sum1 = mg_warp_sum(u_sum1) * gsu;
        if (lane == 0) {
            out[row1] = mg_f2bf((g_sum1 / (1.0f + expf(-g_sum1))) * u_sum1);
        }
    }
#endif
}

template <int BM>
__global__ void mg_nvfp4_gate_up_swiglu_multi_m_kernel(
    const __hip_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ wg_fp4, const uint8_t* __restrict__ wg_sc, float gsg,
    const uint8_t* __restrict__ wu_fp4, const uint8_t* __restrict__ wu_sc, float gsu,
    __hip_bfloat16* __restrict__ out,
    int inter,
    int K) {
    const int warps_per_block = blockDim.x / warpSize;
    const int wid = threadIdx.x / warpSize;
    const int lane = threadIdx.x & (warpSize - 1);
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
    for (int p = lane; p < n_pairs; p += warpSize) {
        const mg_u32x4_t wg16 = mg_nt_load_u4(wgr + (size_t)p * 16u);
        const uint16_t sgp = mg_nt_load_u16(sgr + (size_t)p * 2u);
        const mg_u32x4_t wu16 = mg_nt_load_u4(wur + (size_t)p * 16u);
        const uint16_t sup = mg_nt_load_u16(sur + (size_t)p * 2u);
        float wv[16];
        mg_unpack16_e2m1_scaled(wg16[0], wg16[1], mg_e4m3((uint8_t)(sgp & 0xFFu)), wv);
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            const __hip_bfloat16* xm = x + (size_t)m * (size_t)K + (size_t)p * 32u;
            g_sums[m] += mg_dot16_f32_bf16(*reinterpret_cast<const uint4*>(xm),
                                           *reinterpret_cast<const uint4*>(xm + 8), wv);
        }
        mg_unpack16_e2m1_scaled(wg16[2], wg16[3], mg_e4m3((uint8_t)(sgp >> 8)), wv);
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            const __hip_bfloat16* xm = x + (size_t)m * (size_t)K + (size_t)p * 32u + 16u;
            g_sums[m] += mg_dot16_f32_bf16(*reinterpret_cast<const uint4*>(xm),
                                           *reinterpret_cast<const uint4*>(xm + 8), wv);
        }
        mg_unpack16_e2m1_scaled(wu16[0], wu16[1], mg_e4m3((uint8_t)(sup & 0xFFu)), wv);
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            const __hip_bfloat16* xm = x + (size_t)m * (size_t)K + (size_t)p * 32u;
            u_sums[m] += mg_dot16_f32_bf16(*reinterpret_cast<const uint4*>(xm),
                                           *reinterpret_cast<const uint4*>(xm + 8), wv);
        }
        mg_unpack16_e2m1_scaled(wu16[2], wu16[3], mg_e4m3((uint8_t)(sup >> 8)), wv);
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            const __hip_bfloat16* xm = x + (size_t)m * (size_t)K + (size_t)p * 32u + 16u;
            u_sums[m] += mg_dot16_f32_bf16(*reinterpret_cast<const uint4*>(xm),
                                           *reinterpret_cast<const uint4*>(xm + 8), wv);
        }
    }

    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        const float g = mg_warp_sum(g_sums[m]) * gsg;
        const float u = mg_warp_sum(u_sums[m]) * gsu;
        if (lane == 0) {
            out[(size_t)m * (size_t)inter + (size_t)row] = mg_f2bf((g / (1.0f + expf(-g))) * u);
        }
    }
}

template <int MAX_M>
__global__ void mg_nvfp4_gate_up_swiglu_multi_m_rt_kernel(
    const __hip_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ wg_fp4, const uint8_t* __restrict__ wg_sc, float gsg,
    const uint8_t* __restrict__ wu_fp4, const uint8_t* __restrict__ wu_sc, float gsu,
    __hip_bfloat16* __restrict__ out,
    int M,
    int inter,
    int K) {
    const int warps_per_block = blockDim.x / warpSize;
    const int wid = threadIdx.x / warpSize;
    const int lane = threadIdx.x & (warpSize - 1);
    const int row = blockIdx.x * warps_per_block + wid;
    if (row >= inter) return;

    const int n_blks = K >> 4;
    const uint8_t* wgr = wg_fp4 + (size_t)row * (size_t)(K >> 1);
    const uint8_t* sgr = wg_sc + (size_t)row * (size_t)n_blks;
    const uint8_t* wur = wu_fp4 + (size_t)row * (size_t)(K >> 1);
    const uint8_t* sur = wu_sc + (size_t)row * (size_t)n_blks;

    float g_sums[MAX_M];
    float u_sums[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        g_sums[m] = 0.0f;
        u_sums[m] = 0.0f;
    }

    const int n_pairs = K >> 5;
    for (int p = lane; p < n_pairs; p += warpSize) {
        const mg_u32x4_t wg16 = mg_nt_load_u4(wgr + (size_t)p * 16u);
        const uint16_t sgp = mg_nt_load_u16(sgr + (size_t)p * 2u);
        const mg_u32x4_t wu16 = mg_nt_load_u4(wur + (size_t)p * 16u);
        const uint16_t sup = mg_nt_load_u16(sur + (size_t)p * 2u);
        float wv[16];
        mg_unpack16_e2m1_scaled(wg16[0], wg16[1], mg_e4m3((uint8_t)(sgp & 0xFFu)), wv);
        for (int m = 0; m < M; ++m) {
            const __hip_bfloat16* xm = x + (size_t)m * (size_t)K + (size_t)p * 32u;
            g_sums[m] += mg_dot16_f32_bf16(*reinterpret_cast<const uint4*>(xm),
                                           *reinterpret_cast<const uint4*>(xm + 8), wv);
        }
        mg_unpack16_e2m1_scaled(wg16[2], wg16[3], mg_e4m3((uint8_t)(sgp >> 8)), wv);
        for (int m = 0; m < M; ++m) {
            const __hip_bfloat16* xm = x + (size_t)m * (size_t)K + (size_t)p * 32u + 16u;
            g_sums[m] += mg_dot16_f32_bf16(*reinterpret_cast<const uint4*>(xm),
                                           *reinterpret_cast<const uint4*>(xm + 8), wv);
        }
        mg_unpack16_e2m1_scaled(wu16[0], wu16[1], mg_e4m3((uint8_t)(sup & 0xFFu)), wv);
        for (int m = 0; m < M; ++m) {
            const __hip_bfloat16* xm = x + (size_t)m * (size_t)K + (size_t)p * 32u;
            u_sums[m] += mg_dot16_f32_bf16(*reinterpret_cast<const uint4*>(xm),
                                           *reinterpret_cast<const uint4*>(xm + 8), wv);
        }
        mg_unpack16_e2m1_scaled(wu16[2], wu16[3], mg_e4m3((uint8_t)(sup >> 8)), wv);
        for (int m = 0; m < M; ++m) {
            const __hip_bfloat16* xm = x + (size_t)m * (size_t)K + (size_t)p * 32u + 16u;
            u_sums[m] += mg_dot16_f32_bf16(*reinterpret_cast<const uint4*>(xm),
                                           *reinterpret_cast<const uint4*>(xm + 8), wv);
        }
    }

    for (int m = 0; m < M; ++m) {
        const float g = mg_warp_sum(g_sums[m]) * gsg;
        const float u = mg_warp_sum(u_sums[m]) * gsu;
        if (lane == 0) {
            out[(size_t)m * (size_t)inter + (size_t)row] = mg_f2bf((g / (1.0f + expf(-g))) * u);
        }
    }
}

__global__ void mg_swiglu_kernel(
    const __hip_bfloat16* __restrict__ gate,
    const __hip_bfloat16* __restrict__ up,
    __hip_bfloat16* __restrict__ out,
    int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g = mg_bf2f(gate[i]);
    const float u = mg_bf2f(up[i]);
    out[i] = mg_f2bf((g / (1.0f + expf(-g))) * u);
}

__global__ void mg_swiglu_vec8_kernel(
    const __hip_bfloat16* __restrict__ gate,
    const __hip_bfloat16* __restrict__ up,
    __hip_bfloat16* __restrict__ out,
    int n8) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n8) return;
    const uint4 gv = reinterpret_cast<const uint4*>(gate)[idx];
    const uint4 uv = reinterpret_cast<const uint4*>(up)[idx];
    auto silu_mul2 = [](uint32_t g2, uint32_t u2) -> uint32_t {
        const float2 gf = mg_bf16x2_u32_to_f32x2(g2);
        const float2 uf = mg_bf16x2_u32_to_f32x2(u2);
        const float r0 = (gf.x / (1.0f + expf(-gf.x))) * uf.x;
        const float r1 = (gf.y / (1.0f + expf(-gf.y))) * uf.y;
        return mg_f32x2_to_bf16x2_u32(r0, r1);
    };
    reinterpret_cast<uint4*>(out)[idx] = make_uint4(
        silu_mul2(gv.x, uv.x),
        silu_mul2(gv.y, uv.y),
        silu_mul2(gv.z, uv.z),
        silu_mul2(gv.w, uv.w));
}

__global__ void mg_swiglu_interleaved_kernel(
    const __hip_bfloat16* __restrict__ gate_up,
    __hip_bfloat16* __restrict__ out,
    int T,
    int inter) {
    const int64_t idx = (int64_t)blockIdx.x * (int64_t)blockDim.x + (int64_t)threadIdx.x;
    const int64_t total = (int64_t)T * (int64_t)inter;
    if (idx >= total) return;
    const int64_t t = idx / (int64_t)inter;
    const int64_t i = idx - t * (int64_t)inter;
    const size_t row_base = (size_t)t * (size_t)(2 * inter);
    const float g = mg_bf2f(gate_up[row_base + (size_t)i]);
    const float u = mg_bf2f(gate_up[row_base + (size_t)inter + (size_t)i]);
    out[idx] = mg_f2bf((g / (1.0f + expf(-g))) * u);
}

__global__ void mg_swiglu_interleaved_vec8_kernel(
    const __hip_bfloat16* __restrict__ gate_up,
    __hip_bfloat16* __restrict__ out,
    int T,
    int inter8) {
    const int64_t idx = (int64_t)blockIdx.x * (int64_t)blockDim.x + (int64_t)threadIdx.x;
    const int64_t total = (int64_t)T * (int64_t)inter8;
    if (idx >= total) return;
    const int64_t t = idx / (int64_t)inter8;
    const int64_t i8 = idx - t * (int64_t)inter8;
    const uint4* gu4 = reinterpret_cast<const uint4*>(gate_up);
    const size_t row_base = (size_t)t * (size_t)(2 * inter8);
    const uint4 gv = gu4[row_base + (size_t)i8];
    const uint4 uv = gu4[row_base + (size_t)inter8 + (size_t)i8];
    auto silu_mul2 = [](uint32_t g2, uint32_t u2) -> uint32_t {
        const float2 gf = mg_bf16x2_u32_to_f32x2(g2);
        const float2 uf = mg_bf16x2_u32_to_f32x2(u2);
        const float r0 = (gf.x / (1.0f + expf(-gf.x))) * uf.x;
        const float r1 = (gf.y / (1.0f + expf(-gf.y))) * uf.y;
        return mg_f32x2_to_bf16x2_u32(r0, r1);
    };
    reinterpret_cast<uint4*>(out)[idx] = make_uint4(
        silu_mul2(gv.x, uv.x),
        silu_mul2(gv.y, uv.y),
        silu_mul2(gv.z, uv.z),
        silu_mul2(gv.w, uv.w));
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
    __hip_bfloat16* __restrict__ q,
    const __hip_bfloat16* __restrict__ k_in,
    const __hip_bfloat16* __restrict__ v_in,
    __hip_bfloat16* __restrict__ k_cache,
    __hip_bfloat16* __restrict__ v_cache,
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
        __hip_bfloat16* qr = q + ((size_t)t * (size_t)Hq + (size_t)h) * (size_t)HD;
        for (int d = threadIdx.x; d < HD; d += blockDim.x) sh_vals[d] = mg_bf2f(qr[d]);
        __syncthreads();
        mg_head_qk_norm_rope(sh_vals, HD, pos, rope_theta, eps, qk_scale_factor, threadIdx.x, blockDim.x);
        for (int d = threadIdx.x; d < HD; d += blockDim.x) qr[d] = mg_f2bf(sh_vals[d]);
    } else if (h < Hq + Hkv) {
        const int kh = h - Hq;
        const int slot_pos = pos % kv_cap;
        const __hip_bfloat16* kr = k_in + ((size_t)t * (size_t)Hkv + (size_t)kh) * (size_t)HD;
        const __hip_bfloat16* vr = v_in + ((size_t)t * (size_t)Hkv + (size_t)kh) * (size_t)HD;
        __hip_bfloat16* kc = k_cache + ((size_t)slot_pos * (size_t)Hkv + (size_t)kh) * (size_t)HD;
        __hip_bfloat16* vc = v_cache + ((size_t)slot_pos * (size_t)Hkv + (size_t)kh) * (size_t)HD;
        for (int d = threadIdx.x; d < HD; d += blockDim.x) {
            sh_vals[d] = mg_bf2f(kr[d]);
            vc[d] = vr[d];
        }
        __syncthreads();
        mg_head_qk_norm_rope(sh_vals, HD, pos, rope_theta, eps, 1.0f, threadIdx.x, blockDim.x);
        for (int d = threadIdx.x; d < HD; d += blockDim.x) kc[d] = mg_f2bf(sh_vals[d]);
    }
}

__global__ void mg_qk_norm_rope_kv_write_qkvg_kernel(
    __hip_bfloat16* __restrict__ qkvg,
    __hip_bfloat16* __restrict__ k_cache,
    __hip_bfloat16* __restrict__ v_cache,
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
    const int Qdim = Hq * HD;
    const int KVdim = Hkv * HD;
    const size_t row_stride = (size_t)(2 * Qdim + 2 * KVdim);
    __hip_bfloat16* row = qkvg + (size_t)t * row_stride;

    extern __shared__ float sh_vals[];
    if (h < Hq) {
        __hip_bfloat16* qr = row + (size_t)h * (size_t)HD;
        for (int d = threadIdx.x; d < HD; d += blockDim.x) sh_vals[d] = mg_bf2f(qr[d]);
        __syncthreads();
        mg_head_qk_norm_rope(sh_vals, HD, pos, rope_theta, eps, qk_scale_factor, threadIdx.x, blockDim.x);
        for (int d = threadIdx.x; d < HD; d += blockDim.x) qr[d] = mg_f2bf(sh_vals[d]);
    } else if (h < Hq + Hkv) {
        const int kh = h - Hq;
        const int slot_pos = pos % kv_cap;
        const __hip_bfloat16* kr = row + (size_t)Qdim + (size_t)kh * (size_t)HD;
        const __hip_bfloat16* vr = row + (size_t)(Qdim + KVdim) + (size_t)kh * (size_t)HD;
        __hip_bfloat16* kc = k_cache + ((size_t)slot_pos * (size_t)Hkv + (size_t)kh) * (size_t)HD;
        __hip_bfloat16* vc = v_cache + ((size_t)slot_pos * (size_t)Hkv + (size_t)kh) * (size_t)HD;
        for (int d = threadIdx.x; d < HD; d += blockDim.x) {
            sh_vals[d] = mg_bf2f(kr[d]);
            vc[d] = vr[d];
        }
        __syncthreads();
        mg_head_qk_norm_rope(sh_vals, HD, pos, rope_theta, eps, 1.0f, threadIdx.x, blockDim.x);
        for (int d = threadIdx.x; d < HD; d += blockDim.x) kc[d] = mg_f2bf(sh_vals[d]);
    }
}

__global__ void mg_qk_norm_rope_kv_write_kv_fused_kernel(
    const __hip_bfloat16* __restrict__ kv,
    __hip_bfloat16* __restrict__ k_cache,
    __hip_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ d_start_pos,
    int start_pos_fallback,
    int T,
    int Hkv,
    int HD,
    int kv_cap,
    float rope_theta,
    float eps) {
    const int t = blockIdx.y;
    const int kh = blockIdx.x;
    if (t >= T || kh >= Hkv) return;
    const int start_pos = d_start_pos ? *d_start_pos : start_pos_fallback;
    const int pos = start_pos + t;
    const int slot_pos = pos % kv_cap;
    const int KVdim = Hkv * HD;
    const __hip_bfloat16* row = kv + (size_t)t * (size_t)(2 * KVdim);
    const __hip_bfloat16* kr = row + (size_t)kh * (size_t)HD;
    const __hip_bfloat16* vr = row + (size_t)KVdim + (size_t)kh * (size_t)HD;
    __hip_bfloat16* kc = k_cache + ((size_t)slot_pos * (size_t)Hkv + (size_t)kh) * (size_t)HD;
    __hip_bfloat16* vc = v_cache + ((size_t)slot_pos * (size_t)Hkv + (size_t)kh) * (size_t)HD;

    extern __shared__ float sh_vals[];
    for (int d = threadIdx.x; d < HD; d += blockDim.x) {
        sh_vals[d] = mg_bf2f(kr[d]);
        vc[d] = vr[d];
    }
    __syncthreads();
    mg_head_qk_norm_rope(sh_vals, HD, pos, rope_theta, eps, 1.0f, threadIdx.x, blockDim.x);
    for (int d = threadIdx.x; d < HD; d += blockDim.x) kc[d] = mg_f2bf(sh_vals[d]);
}

__global__ void mg_qk_norm_rope_kv_write_batch_kernel(
    __hip_bfloat16* __restrict__ q,
    const __hip_bfloat16* __restrict__ k_in,
    const __hip_bfloat16* __restrict__ v_in,
    __hip_bfloat16* const* __restrict__ d_k_caches,
    __hip_bfloat16* const* __restrict__ d_v_caches,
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
        __hip_bfloat16* qr = q + ((size_t)b * (size_t)Hq + (size_t)h) * (size_t)HD;
        for (int d = threadIdx.x; d < HD; d += blockDim.x) sh_vals[d] = mg_bf2f(qr[d]);
        __syncthreads();
        mg_head_qk_norm_rope(sh_vals, HD, pos, rope_theta, eps, qk_scale_factor, threadIdx.x, blockDim.x);
        for (int d = threadIdx.x; d < HD; d += blockDim.x) qr[d] = mg_f2bf(sh_vals[d]);
    } else if (h < Hq + Hkv) {
        const int kh = h - Hq;
        const int slot_pos = pos % kv_cap;
        const __hip_bfloat16* kr = k_in + ((size_t)b * (size_t)Hkv + (size_t)kh) * (size_t)HD;
        const __hip_bfloat16* vr = v_in + ((size_t)b * (size_t)Hkv + (size_t)kh) * (size_t)HD;
        __hip_bfloat16* kc = d_k_caches[b] + ((size_t)slot_pos * (size_t)Hkv + (size_t)kh) * (size_t)HD;
        __hip_bfloat16* vc = d_v_caches[b] + ((size_t)slot_pos * (size_t)Hkv + (size_t)kh) * (size_t)HD;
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
    const __hip_bfloat16* q_head,
    const __hip_bfloat16* gate_head,
    const __hip_bfloat16* k_cache,
    const __hip_bfloat16* v_cache,
    __hip_bfloat16* out_head,
    int pos,
    int kv_head,
    int Hkv,
    int HD,
    int kv_cap,
    int sliding_window) {
    const int k_start = (sliding_window > 0 && pos >= sliding_window) ? (pos - sliding_window + 1) : 0;
    const int k_end = pos + 1;
    const float scale = rsqrtf((float)HD);

    const int lane = threadIdx.x & (warpSize - 1);
    const int wid = threadIdx.x / warpSize;
    const int nwarps = blockDim.x / warpSize;

    extern __shared__ float smem[];
    float* sh_q = smem;
    float* sh_m = sh_q + HD;
    float* sh_l = sh_m + nwarps;
    float* sh_o = sh_l + nwarps;

    for (int d = threadIdx.x; d < HD; d += blockDim.x) {
        sh_q[d] = mg_bf2f(q_head[d]);
    }
    __syncthreads();

    float m_w = -FLT_MAX;
    float l_w = 0.0f;
    float o_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int elems_per_lane = (HD + warpSize - 1) / warpSize;

    for (int k = k_start + wid; k < k_end; k += nwarps) {
        const int slot_k = k % kv_cap;
        const __hip_bfloat16* kc = k_cache + ((size_t)slot_k * (size_t)Hkv + (size_t)kv_head) * (size_t)HD;
        const __hip_bfloat16* vc = v_cache + ((size_t)slot_k * (size_t)Hkv + (size_t)kv_head) * (size_t)HD;
        float dot = 0.0f;
        for (int e = 0; e < elems_per_lane; ++e) {
            const int d = lane + e * warpSize;
            if (d < HD) dot += sh_q[d] * mg_bf2f(kc[d]);
        }
        dot = mg_warp_sum(dot) * scale;
        const float m_new = fmaxf(m_w, dot);
        const float alpha = expf(m_w - m_new);
        const float p = expf(dot - m_new);
        l_w = l_w * alpha + p;
        for (int e = 0; e < elems_per_lane; ++e) {
            const int d = lane + e * warpSize;
            if (d < HD) o_reg[e] = o_reg[e] * alpha + p * mg_bf2f(vc[d]);
        }
        m_w = m_new;
    }

    if (lane == 0) {
        sh_m[wid] = m_w;
        sh_l[wid] = l_w;
    }
    for (int e = 0; e < elems_per_lane; ++e) {
        const int d = lane + e * warpSize;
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

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
    defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || \
    defined(__gfx1152__) || defined(__gfx1153__) || defined(__gfx11_generic__)
#define MG_IS_GFX11_RDNA3 1
#else
#define MG_IS_GFX11_RDNA3 0
#endif

#if defined(__gfx950__) || defined(__gfx942__) || defined(__gfx940__) || \
    defined(__gfx941__) || defined(__gfx90a__)
#define MG_IS_CDNA_MFMA 1
#else
#define MG_IS_CDNA_MFMA 0
#endif

using mg_s16x16_t = short __attribute__((ext_vector_type(16)));
using mg_f32x8_t = float __attribute__((ext_vector_type(8)));
using mg_bf16x4_t = short __attribute__((ext_vector_type(4)));
using mg_f32x4_t = float __attribute__((ext_vector_type(4)));

__device__ __forceinline__ short mg_f32_to_bf16_bits(float f) {
    uint32_t u = __float_as_uint(f);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (short)(u >> 16);
}

#if MG_IS_GFX11_RDNA3
__device__ __forceinline__ mg_s16x16_t mg_unpack16_e2m1_eo_bf16(uint32_t w0, uint32_t w1) {
    constexpr uint32_t lo0 = 0xC0800000u;
    constexpr uint32_t lo1 = 0xC0804000u;
    constexpr uint32_t hi0 = 0x3F3F3F00u;
    constexpr uint32_t hi1 = 0x40404040u;
    uint32_t out[8];
    auto u8 = [&](uint32_t w, uint32_t* dst) {
        const uint32_t even = w & 0x07070707u;
        const uint32_t odd = (w >> 4) & 0x07070707u;
        const uint32_t le = __builtin_amdgcn_perm(lo1, lo0, even);
        const uint32_t lo = __builtin_amdgcn_perm(lo1, lo0, odd);
        const uint32_t he = __builtin_amdgcn_perm(hi1, hi0, even) ^ ((w << 4) & 0x80808080u);
        const uint32_t ho = __builtin_amdgcn_perm(hi1, hi0, odd) ^ (w & 0x80808080u);
        dst[0] = __builtin_amdgcn_perm(he, le, 0x05010400u);
        dst[1] = __builtin_amdgcn_perm(ho, lo, 0x05010400u);
        dst[2] = __builtin_amdgcn_perm(he, le, 0x07030602u);
        dst[3] = __builtin_amdgcn_perm(ho, lo, 0x07030602u);
    };
    u8(w0, out);
    u8(w1, out + 4);
    return *reinterpret_cast<const mg_s16x16_t*>(out);
}

__device__ __forceinline__ void mg_wmma_stage_x_eo_256(
    const __hip_bfloat16* __restrict__ x,
    short sh_x[16][264],
    int M,
    int K,
    int k0,
    int tile_k,
    int tid) {
    const int tile_vec8 = tile_k >> 3;
    for (int idx = tid; idx < 16 * 32; idx += 128) {
        const int m = idx >> 5;
        const int v = idx & 31;
        uint4 val = make_uint4(0u, 0u, 0u, 0u);
        if (m < M && v < tile_vec8) {
            const uint4 raw = *reinterpret_cast<const uint4*>(
                x + (size_t)m * (size_t)K + (size_t)k0 + (size_t)v * 8u);
            val.x = __builtin_amdgcn_perm(raw.y, raw.x, 0x05040100u);
            val.y = __builtin_amdgcn_perm(raw.y, raw.x, 0x07060302u);
            val.z = __builtin_amdgcn_perm(raw.w, raw.z, 0x05040100u);
            val.w = __builtin_amdgcn_perm(raw.w, raw.z, 0x07060302u);
        }
        *reinterpret_cast<uint4*>(&sh_x[m][v * 8]) = val;
    }
}

__device__ __forceinline__ void mg_wmma_stage_w_256(
    const uint8_t* __restrict__ w_fp4,
    const uint8_t* __restrict__ w_sc,
    uint4 sh_w[16][9],
    uint8_t sh_s[16][20],
    int wave_n_base,
    int N,
    size_t w_stride,
    size_t s_stride,
    int p_base,
    int b_base,
    int tile_k,
    int tile_pairs,
    int lane) {
    if (lane < 16) {
        const int g_row = wave_n_base + lane;
        if (g_row < N && tile_k == 256 && (s_stride & 15u) == 0u) {
            *reinterpret_cast<uint4*>(&sh_s[lane][0]) =
                *reinterpret_cast<const uint4*>(w_sc + (size_t)g_row * s_stride + (size_t)b_base);
        } else if (g_row < N) {
            const int tile_blks = tile_k >> 4;
            for (int b = 0; b < tile_blks; ++b) {
                sh_s[lane][b] = w_sc[(size_t)g_row * s_stride + (size_t)(b_base + b)];
            }
            for (int b = tile_blks; b < 16; ++b) sh_s[lane][b] = 0u;
        } else {
            *reinterpret_cast<uint4*>(&sh_s[lane][0]) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    #pragma unroll
    for (int idx = lane; idx < 16 * 8; idx += 32) {
        const int r = idx >> 3;
        const int tp = idx & 7;
        const int g_row = wave_n_base + r;
        if (g_row < N && tp < tile_pairs) {
            const mg_u32x4_t v = mg_nt_load_u4(
                w_fp4 + (size_t)g_row * w_stride + (size_t)(p_base + tp) * 16u);
            sh_w[r][tp] = make_uint4(v[0], v[1], v[2], v[3]);
        } else {
            sh_w[r][tp] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

__device__ __forceinline__ void mg_wmma_accum_tile_256(
    const short sh_x[16][264],
    const uint4 sh_w[16][9],
    const uint8_t sh_s[16][20],
    int tile_pairs,
    int ml,
    mg_f32x8_t& acc0,
    mg_f32x8_t& acc1) {
    const mg_f32x8_t zero = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int tp = 0; tp < tile_pairs; ++tp) {
        const mg_s16x16_t a0 = *reinterpret_cast<const mg_s16x16_t*>(&sh_x[ml][tp * 32]);
        const mg_s16x16_t a1 = *reinterpret_cast<const mg_s16x16_t*>(&sh_x[ml][tp * 32 + 16]);
        const uint4 w16 = sh_w[ml][tp];
        const float sc0 = mg_e4m3(sh_s[ml][tp * 2]);
        const float sc1 = mg_e4m3(sh_s[ml][tp * 2 + 1]);
        const mg_s16x16_t b0 = mg_unpack16_e2m1_eo_bf16(w16.x, w16.y);
        const mg_s16x16_t b1 = mg_unpack16_e2m1_eo_bf16(w16.z, w16.w);
        const mg_f32x8_t t0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a0, b0, zero);
        const mg_f32x8_t t1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a1, b1, zero);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            acc0[j] = fmaf(t0[j], sc0, acc0[j]);
            acc1[j] = fmaf(t1[j], sc1, acc1[j]);
        }
    }
}
#endif

__global__ void mg_nvfp4_gemm_wmma_gfx11_kernel(
    const __hip_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_fp4,
    const uint8_t* __restrict__ w_sc,
    float global_scale,
    __hip_bfloat16* __restrict__ y,
    int M,
    int N,
    int K) {
#if MG_IS_GFX11_RDNA3
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int ml = lane & 15;
    const int half = lane >> 4;
    const int wave_n_base = (blockIdx.x * 4 + wid) * 16;

    __shared__ __align__(32) short sh_x[16][264];
    __shared__ __align__(32) uint4 sh_w[4][16][9];
    __shared__ __align__(32) uint8_t sh_s[4][16][20];

    const size_t w_stride = (size_t)(K >> 1);
    const size_t s_stride = (size_t)(K >> 4);
    mg_f32x8_t acc0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    mg_f32x8_t acc1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    const int n_tiles = (K + 255) >> 8;
    const int k_rot = (n_tiles > 1) ? ((int)blockIdx.x % n_tiles) : 0;
    for (int st = 0; st < n_tiles; ++st) {
        int ti = st + k_rot;
        if (ti >= n_tiles) ti -= n_tiles;
        const int k0 = ti << 8;
        const int tile_k = (k0 + 256 <= K) ? 256 : (K - k0);
        const int tile_pairs = tile_k >> 5;
        mg_wmma_stage_x_eo_256(x, sh_x, M, K, k0, tile_k, tid);
        mg_wmma_stage_w_256(w_fp4, w_sc, sh_w[wid], sh_s[wid], wave_n_base, N,
                            w_stride, s_stride, k0 >> 5, k0 >> 4, tile_k, tile_pairs, lane);
        __syncthreads();
        mg_wmma_accum_tile_256(sh_x, sh_w[wid], sh_s[wid], tile_pairs, ml, acc0, acc1);
        if (st + 1 < n_tiles) __syncthreads();
    }

    const int row = wave_n_base + ml;
    if (row < N) {
        const mg_f32x8_t sum = acc0 + acc1;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int m = 2 * j + half;
            if (m < M) {
                y[(size_t)m * (size_t)N + (size_t)row] = mg_f2bf(sum[j] * global_scale);
            }
        }
    }
#else
    (void)x; (void)w_fp4; (void)w_sc; (void)global_scale; (void)y; (void)M; (void)N; (void)K;
#endif
}

__global__ void mg_nvfp4_gemm_wmma_splitk_gfx11_kernel(
    const __hip_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_fp4,
    const uint8_t* __restrict__ w_sc,
    float* __restrict__ partial,
    int M,
    int N,
    int K,
    int sk) {
#if MG_IS_GFX11_RDNA3
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int ml = lane & 15;
    const int half = lane >> 4;
    const int wave_n_base = (blockIdx.x * 4 + wid) * 16;
    const int split_id = blockIdx.y;

    const int tiles_total = K >> 8;
    const int tiles_per_split = (tiles_total + sk - 1) / sk;
    const int t_begin = split_id * tiles_per_split;
    const int t_end = (t_begin + tiles_per_split < tiles_total) ? (t_begin + tiles_per_split) : tiles_total;
    const int k_begin = t_begin << 8;
    const int k_end = (split_id + 1 == sk) ? K : (t_end << 8);

    __shared__ __align__(32) short sh_x[16][264];
    __shared__ __align__(32) uint4 sh_w[4][16][9];
    __shared__ __align__(32) uint8_t sh_s[4][16][20];

    const size_t w_stride = (size_t)(K >> 1);
    const size_t s_stride = (size_t)(K >> 4);
    mg_f32x8_t acc0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    mg_f32x8_t acc1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    const int n_tiles_s = (k_end - k_begin + 255) >> 8;
    const int k_rot_s = (n_tiles_s > 1) ? ((int)blockIdx.x % n_tiles_s) : 0;
    for (int st = 0; st < n_tiles_s; ++st) {
        int ti = st + k_rot_s;
        if (ti >= n_tiles_s) ti -= n_tiles_s;
        const int k0 = k_begin + (ti << 8);
        const int tile_k = (k0 + 256 <= k_end) ? 256 : (k_end - k0);
        const int tile_pairs = tile_k >> 5;
        mg_wmma_stage_x_eo_256(x, sh_x, M, K, k0, tile_k, tid);
        mg_wmma_stage_w_256(w_fp4, w_sc, sh_w[wid], sh_s[wid], wave_n_base, N,
                            w_stride, s_stride, k0 >> 5, k0 >> 4, tile_k, tile_pairs, lane);
        __syncthreads();
        mg_wmma_accum_tile_256(sh_x, sh_w[wid], sh_s[wid], tile_pairs, ml, acc0, acc1);
        if (st + 1 < n_tiles_s) __syncthreads();
    }

    const int row = wave_n_base + ml;
    if (row < N) {
        const mg_f32x8_t sum = acc0 + acc1;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int m = 2 * j + half;
            if (m < M) {
                partial[((size_t)split_id * (size_t)M + (size_t)m) * (size_t)N + (size_t)row] = sum[j];
            }
        }
    }
#else
    (void)x; (void)w_fp4; (void)w_sc; (void)partial; (void)M; (void)N; (void)K; (void)sk;
#endif
}

__global__ void mg_wmma_splitk_reduce_bf16_kernel(
    const float* __restrict__ partial,
    float global_scale,
    __hip_bfloat16* __restrict__ y,
    int M,
    int N,
    int sk) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = M * N;
    if (idx >= total) return;
    float sum = 0.0f;
    for (int s = 0; s < sk; ++s) {
        sum += partial[(size_t)s * (size_t)total + (size_t)idx];
    }
    y[idx] = mg_f2bf(sum * global_scale);
}

__global__ void mg_nvfp4_qkvg_wmma_gfx11_kernel(
    const __hip_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ wq_fp4, const uint8_t* __restrict__ wq_sc, float gsq, int Nq, __hip_bfloat16* __restrict__ yq,
    const uint8_t* __restrict__ wk_fp4, const uint8_t* __restrict__ wk_sc, float gsk, int Nk, __hip_bfloat16* __restrict__ yk,
    const uint8_t* __restrict__ wv_fp4, const uint8_t* __restrict__ wv_sc, float gsv, int Nv, __hip_bfloat16* __restrict__ yv,
    const uint8_t* __restrict__ wg_fp4, const uint8_t* __restrict__ wg_sc, float gsg, int Ng, __hip_bfloat16* __restrict__ yg,
    int M,
    int K) {
#if MG_IS_GFX11_RDNA3
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int ml = lane & 15;
    const int half = lane >> 4;
    const int wave_n_base = (blockIdx.x * 4 + wid) * 16;
    const int total_N = Nq + Nk + Nv + Ng;

    auto resolve = [&](int gr, const uint8_t*& wf, const uint8_t*& ws, float& gs, __hip_bfloat16*& yd, int& lr, int& ln) {
        if (gr >= total_N) {
            wf = nullptr; ws = nullptr; gs = 0.0f; yd = nullptr; lr = 0; ln = 0;
            return;
        }
        if (gr < Nq) {
            wf = wq_fp4; ws = wq_sc; gs = gsq; yd = yq; lr = gr; ln = Nq;
        } else if (gr < Nq + Nk) {
            wf = wk_fp4; ws = wk_sc; gs = gsk; yd = yk; lr = gr - Nq; ln = Nk;
        } else if (gr < Nq + Nk + Nv) {
            wf = wv_fp4; ws = wv_sc; gs = gsv; yd = yv; lr = gr - Nq - Nk; ln = Nv;
        } else {
            wf = wg_fp4; ws = wg_sc; gs = gsg; yd = yg; lr = gr - Nq - Nk - Nv; ln = Ng;
        }
    };

    __shared__ __align__(32) short sh_x[16][264];
    __shared__ __align__(32) uint4 sh_w[4][16][9];
    __shared__ __align__(32) uint8_t sh_s[4][16][20];

    const size_t w_stride = (size_t)(K >> 1);
    const size_t s_stride = (size_t)(K >> 4);
    mg_f32x8_t acc0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    mg_f32x8_t acc1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    const int n_tiles = (K + 255) >> 8;
    const int k_rot = (n_tiles > 1) ? ((int)blockIdx.x % n_tiles) : 0;
    const bool wave_aligned = ((Nq & 15) == 0 && (Nk & 15) == 0 && (Nv & 15) == 0 && (Ng & 15) == 0);
    const uint8_t *w_fp4_u = nullptr, *w_sc_u = nullptr;
    float gs_u = 0.0f;
    __hip_bfloat16* yd_u = nullptr;
    int lr_u = 0, ln_u = 0;
    if (wave_aligned) {
        resolve(wave_n_base, w_fp4_u, w_sc_u, gs_u, yd_u, lr_u, ln_u);
    }
    for (int st = 0; st < n_tiles; ++st) {
        int ti = st + k_rot;
        if (ti >= n_tiles) ti -= n_tiles;
        const int k0 = ti << 8;
        const int tile_k = (k0 + 256 <= K) ? 256 : (K - k0);
        const int tile_pairs = tile_k >> 5;
        const int p_base = k0 >> 5;
        const int b_base = k0 >> 4;
        mg_wmma_stage_x_eo_256(x, sh_x, M, K, k0, tile_k, tid);

        if (wave_aligned) {
            if (w_fp4_u) {
                mg_wmma_stage_w_256(w_fp4_u, w_sc_u, sh_w[wid], sh_s[wid], lr_u, ln_u,
                                    w_stride, s_stride, p_base, b_base, tile_k, tile_pairs, lane);
            } else {
                if (lane < 16) *reinterpret_cast<uint4*>(&sh_s[wid][lane][0]) = make_uint4(0u, 0u, 0u, 0u);
                #pragma unroll
                for (int idx = lane; idx < 16 * 8; idx += 32) {
                    sh_w[wid][idx >> 3][idx & 7] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        } else {
            if (lane < 16) {
                const uint8_t *wf, *ws;
                float gs;
                __hip_bfloat16* yd;
                int lr, ln;
                resolve(wave_n_base + lane, wf, ws, gs, yd, lr, ln);
                if (ws && tile_k == 256 && (s_stride & 15u) == 0u) {
                    *reinterpret_cast<uint4*>(&sh_s[wid][lane][0]) =
                        *reinterpret_cast<const uint4*>(ws + (size_t)lr * s_stride + (size_t)b_base);
                } else if (ws) {
                    const int tile_blks = tile_k >> 4;
                    for (int b = 0; b < tile_blks; ++b) {
                        sh_s[wid][lane][b] = ws[(size_t)lr * s_stride + (size_t)(b_base + b)];
                    }
                    for (int b = tile_blks; b < 16; ++b) sh_s[wid][lane][b] = 0u;
                } else {
                    *reinterpret_cast<uint4*>(&sh_s[wid][lane][0]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            #pragma unroll
            for (int idx = lane; idx < 16 * 8; idx += 32) {
                const int r = idx >> 3;
                const int tp = idx & 7;
                const uint8_t *wf, *ws;
                float gs;
                __hip_bfloat16* yd;
                int lr, ln;
                resolve(wave_n_base + r, wf, ws, gs, yd, lr, ln);
                if (wf && tp < tile_pairs) {
                    const mg_u32x4_t v = mg_nt_load_u4(
                        wf + (size_t)lr * w_stride + (size_t)(p_base + tp) * 16u);
                    sh_w[wid][r][tp] = make_uint4(v[0], v[1], v[2], v[3]);
                } else {
                    sh_w[wid][r][tp] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }

        __syncthreads();
        mg_wmma_accum_tile_256(sh_x, sh_w[wid], sh_s[wid], tile_pairs, ml, acc0, acc1);
        if (st + 1 < n_tiles) __syncthreads();
    }

    const uint8_t *wf, *ws;
    float gs;
    __hip_bfloat16* yd;
    int lr, ln;
    resolve(wave_n_base + ml, wf, ws, gs, yd, lr, ln);
    if (yd) {
        const mg_f32x8_t sum = acc0 + acc1;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int m = 2 * j + half;
            if (m < M) {
                yd[(size_t)m * (size_t)ln + (size_t)lr] = mg_f2bf(sum[j] * gs);
            }
        }
    }
#else
    (void)x; (void)wq_fp4; (void)wq_sc; (void)gsq; (void)Nq; (void)yq;
    (void)wk_fp4; (void)wk_sc; (void)gsk; (void)Nk; (void)yk;
    (void)wv_fp4; (void)wv_sc; (void)gsv; (void)Nv; (void)yv;
    (void)wg_fp4; (void)wg_sc; (void)gsg; (void)Ng; (void)yg;
    (void)M; (void)K;
#endif
}

__global__ void mg_nvfp4_gate_up_swiglu_wmma_gfx11_kernel(
    const __hip_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ wg_fp4, const uint8_t* __restrict__ wg_sc, float gsg,
    const uint8_t* __restrict__ wu_fp4, const uint8_t* __restrict__ wu_sc, float gsu,
    __hip_bfloat16* __restrict__ out,
    int M,
    int inter,
    int K) {
#if MG_IS_GFX11_RDNA3
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int ml = lane & 15;
    const int half = lane >> 4;
    const int wave_n_base = (blockIdx.x * 4 + wid) * 16;

    __shared__ __align__(32) short sh_x[16][264];
    __shared__ __align__(32) uint4 sh_w[4][16][9];
    __shared__ __align__(32) uint8_t sh_s[4][16][20];

    const size_t w_stride = (size_t)(K >> 1);
    const size_t s_stride = (size_t)(K >> 4);
    mg_f32x8_t g_acc0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    mg_f32x8_t g_acc1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    mg_f32x8_t u_acc0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    mg_f32x8_t u_acc1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    const int n_tiles = (K + 255) >> 8;
    const int k_rot = (n_tiles > 1) ? ((int)blockIdx.x % n_tiles) : 0;
    for (int st = 0; st < n_tiles; ++st) {
        int ti = st + k_rot;
        if (ti >= n_tiles) ti -= n_tiles;
        const int k0 = ti << 8;
        const int tile_k = (k0 + 256 <= K) ? 256 : (K - k0);
        const int tile_pairs = tile_k >> 5;
        mg_wmma_stage_x_eo_256(x, sh_x, M, K, k0, tile_k, tid);
        mg_wmma_stage_w_256(wg_fp4, wg_sc, sh_w[wid], sh_s[wid], wave_n_base, inter,
                            w_stride, s_stride, k0 >> 5, k0 >> 4, tile_k, tile_pairs, lane);
        __syncthreads();
        mg_wmma_accum_tile_256(sh_x, sh_w[wid], sh_s[wid], tile_pairs, ml, g_acc0, g_acc1);
        __syncthreads();
        mg_wmma_stage_w_256(wu_fp4, wu_sc, sh_w[wid], sh_s[wid], wave_n_base, inter,
                            w_stride, s_stride, k0 >> 5, k0 >> 4, tile_k, tile_pairs, lane);
        __syncthreads();
        mg_wmma_accum_tile_256(sh_x, sh_w[wid], sh_s[wid], tile_pairs, ml, u_acc0, u_acc1);
        if (st + 1 < n_tiles) __syncthreads();
    }

    const int row = wave_n_base + ml;
    if (row < inter) {
        const mg_f32x8_t g_sum = g_acc0 + g_acc1;
        const mg_f32x8_t u_sum = u_acc0 + u_acc1;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int m = 2 * j + half;
            if (m < M) {
                const float g = g_sum[j] * gsg;
                const float u = u_sum[j] * gsu;
                out[(size_t)m * (size_t)inter + (size_t)row] = mg_f2bf((g / (1.0f + expf(-g))) * u);
            }
        }
    }
#else
    (void)x; (void)wg_fp4; (void)wg_sc; (void)gsg;
    (void)wu_fp4; (void)wu_sc; (void)gsu; (void)out;
    (void)M; (void)inter; (void)K;
#endif
}

__global__ void mg_nvfp4_lm_head_softcap_wmma_gfx11_kernel(
    const __hip_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_fp4,
    const uint8_t* __restrict__ w_sc,
    float global_scale,
    float output_multiplier,
    float softcap,
    float* __restrict__ logits_out,
    int M,
    int V,
    int K) {
#if MG_IS_GFX11_RDNA3
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int ml = lane & 15;
    const int half = lane >> 4;
    const int wave_n_base = (blockIdx.x * 4 + wid) * 16;

    __shared__ __align__(32) short sh_x[16][264];
    __shared__ __align__(32) uint4 sh_w[4][16][9];
    __shared__ __align__(32) uint8_t sh_s[4][16][20];

    const size_t w_stride = (size_t)(K >> 1);
    const size_t s_stride = (size_t)(K >> 4);
    mg_f32x8_t acc0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    mg_f32x8_t acc1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (int k0 = 0; k0 < K; k0 += 256) {
        const int tile_k = (k0 + 256 <= K) ? 256 : (K - k0);
        const int tile_pairs = tile_k >> 5;
        mg_wmma_stage_x_eo_256(x, sh_x, M, K, k0, tile_k, tid);
        mg_wmma_stage_w_256(w_fp4, w_sc, sh_w[wid], sh_s[wid], wave_n_base, V,
                            w_stride, s_stride, k0 >> 5, k0 >> 4, tile_k, tile_pairs, lane);
        __syncthreads();
        mg_wmma_accum_tile_256(sh_x, sh_w[wid], sh_s[wid], tile_pairs, ml, acc0, acc1);
        if (k0 + 256 < K) __syncthreads();
    }

    const int row = wave_n_base + ml;
    if (row < V) {
        const mg_f32x8_t sum = acc0 + acc1;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int m = 2 * j + half;
            if (m < M) {
                float val = sum[j] * global_scale;
                if (softcap > 0.0f) {
                    val = softcap * tanhf(val * (output_multiplier / softcap));
                } else if (output_multiplier != 1.0f) {
                    val *= output_multiplier;
                }
                logits_out[(size_t)m * (size_t)V + (size_t)row] = val;
            }
        }
    }
#else
    (void)x; (void)w_fp4; (void)w_sc; (void)global_scale;
    (void)output_multiplier; (void)softcap; (void)logits_out;
    (void)M; (void)V; (void)K;
#endif
}

#if MG_IS_GFX11_RDNA3
__device__ __forceinline__ float mg_valu_max16_gfx11(float v) {
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0xB1, 0xF, 0xF, true)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x4E, 0xF, 0xF, true)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_permlane16(__float_as_int(v), __float_as_int(v), 0x32107654u, 0xBA98FEDCu, false, false)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_permlane16(__float_as_int(v), __float_as_int(v), 0xFEDCBA98u, 0x76543210u, false, false)));
    return v;
}

__device__ __forceinline__ float mg_valu_sum16_gfx11(float v) {
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0xB1, 0xF, 0xF, true));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x4E, 0xF, 0xF, true));
    v += __int_as_float(__builtin_amdgcn_permlane16(__float_as_int(v), __float_as_int(v), 0x32107654u, 0xBA98FEDCu, false, false));
    v += __int_as_float(__builtin_amdgcn_permlane16(__float_as_int(v), __float_as_int(v), 0xFEDCBA98u, 0x76543210u, false, false));
    return v;
}
#endif

__global__ void mg_attn_gated_prefill_wmma_gfx11_kernel(
    const __hip_bfloat16* __restrict__ q,
    const __hip_bfloat16* __restrict__ gate,
    const __hip_bfloat16* __restrict__ k_cache,
    const __hip_bfloat16* __restrict__ v_cache,
    __hip_bfloat16* __restrict__ out,
    int start_pos,
    int T,
    int Hq,
    int Hkv,
    int kv_cap,
    int sliding_window,
    int q_stride,
    int gate_stride) {
#if MG_IS_GFX11_RDNA3
    constexpr int HD = 128;
    constexpr int BK = 16;
    constexpr int NW = 8;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int ml = lane & 15;
    const int half = lane >> 4;
    const int h = blockIdx.x;
    const int q_block_base = blockIdx.y * (NW * 16);
    const int q_tile = q_block_base + wid * 16;
    const int kv_head = h / (Hq / Hkv);
    const float scale_log2 = rsqrtf((float)HD) * 1.4426950408889634f;
    const size_t eff_q_stride = (q_stride > 0) ? (size_t)q_stride : ((size_t)Hq * (size_t)HD);
    const size_t eff_gate_stride = (gate_stride > 0) ? (size_t)gate_stride : ((size_t)Hq * (size_t)HD);

    __shared__ __align__(32) short sh_k[BK][HD + 8];
    __shared__ __align__(32) short sh_v[BK][HD + 8];
    __shared__ __align__(32) short sh_p[NW][16][24];

    mg_s16x16_t q_frag[8];
    const int q_row_idx = q_tile + ml;
    if (q_row_idx < T) {
        const short* qr = reinterpret_cast<const short*>(
            q + (size_t)q_row_idx * eff_q_stride + (size_t)h * (size_t)HD);
        #pragma unroll
        for (int dc = 0; dc < 8; ++dc) {
            const uint4 v0 = *reinterpret_cast<const uint4*>(qr + dc * 16);
            const uint4 v1 = *reinterpret_cast<const uint4*>(qr + dc * 16 + 8);
            const short* s0 = reinterpret_cast<const short*>(&v0);
            const short* s1 = reinterpret_cast<const short*>(&v1);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                q_frag[dc][i] = s0[i];
                q_frag[dc][i + 8] = s1[i];
            }
        }
    } else {
        #pragma unroll
        for (int dc = 0; dc < 8; ++dc) {
            #pragma unroll
            for (int i = 0; i < 16; ++i) q_frag[dc][i] = 0;
        }
    }

    float m_row[8];
    float l_row[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        m_row[j] = -FLT_MAX;
        l_row[j] = 0.0f;
    }

    mg_f32x8_t o_acc[8];
    #pragma unroll
    for (int dc = 0; dc < 8; ++dc) {
        o_acc[dc] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }

    const int blk_min_pos = start_pos + q_block_base;
    const int blk_max_t = (q_block_base + NW * 16 - 1 < T) ? (q_block_base + NW * 16 - 1) : (T - 1);
    const int blk_max_pos = start_pos + blk_max_t;
    const int k_begin = (sliding_window > 0 && blk_min_pos >= sliding_window) ? (blk_min_pos - sliding_window + 1) : 0;
    const int k_limit = blk_max_pos + 1;

    const int wave_max_t = (q_tile + 15 < T) ? (q_tile + 15) : (T - 1);
    const int wave_max_pos = start_pos + wave_max_t;
    const int wave_min_pos = start_pos + q_tile;
    const int wave_k_min = (sliding_window > 0 && wave_min_pos >= sliding_window) ? (wave_min_pos - sliding_window + 1) : 0;
    const int wave_k_min_max = (sliding_window > 0 && wave_max_pos >= sliding_window) ? (wave_max_pos - sliding_window + 1) : 0;
    const bool wave_full_q = (q_tile + 15 < T);

    const int tk_ld = tid >> 4;
    const int vec_ld = tid & 15;

    for (int kb = k_begin; kb < k_limit; kb += BK) {
        const int tile_len = (kb + BK <= k_limit) ? BK : (k_limit - kb);
        if (tk_ld < tile_len) {
            const int slot_k = (kb + tk_ld) % kv_cap;
            const size_t base = ((size_t)slot_k * (size_t)Hkv + (size_t)kv_head) * (size_t)HD + (size_t)vec_ld * 8u;
            *reinterpret_cast<uint4*>(&sh_k[tk_ld][vec_ld * 8]) = *reinterpret_cast<const uint4*>(k_cache + base);
            *reinterpret_cast<uint4*>(&sh_v[tk_ld][vec_ld * 8]) = *reinterpret_cast<const uint4*>(v_cache + base);
        } else {
            const uint4 z = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sh_k[tk_ld][vec_ld * 8]) = z;
            *reinterpret_cast<uint4*>(&sh_v[tk_ld][vec_ld * 8]) = z;
        }
        __syncthreads();

        if (q_tile < T && kb <= wave_max_pos && kb + tile_len > wave_k_min) {
            mg_f32x8_t s_acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int dc = 0; dc < 8; ++dc) {
                const mg_s16x16_t k_frag = *reinterpret_cast<const mg_s16x16_t*>(&sh_k[ml][dc * 16]);
                s_acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(q_frag[dc], k_frag, s_acc);
            }

            if (wave_full_q && (kb + BK - 1 <= wave_min_pos) && (kb >= wave_k_min_max)) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int r = 2 * j + half;
                    const float sv = s_acc[j] * scale_log2;
                    const float tmax = mg_valu_max16_gfx11(sv);
                    if (tmax > m_row[j]) {
                        const float alpha = (m_row[j] > -1e30f) ? exp2f(m_row[j] - tmax) : 0.0f;
                        l_row[j] *= alpha;
                        m_row[j] = tmax;
                        #pragma unroll
                        for (int dc = 0; dc < 8; ++dc) {
                            o_acc[dc][j] *= alpha;
                        }
                    }
                    const float pv = exp2f(sv - m_row[j]);
                    l_row[j] += mg_valu_sum16_gfx11(pv);
                    sh_p[wid][r][ml] = mg_f32_to_bf16_bits(pv);
                }
            } else {
                const int k_pos = kb + ml;
                const bool k_in_tile = (ml < tile_len);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int r = 2 * j + half;
                    const int q_t = q_tile + r;
                    const int q_pos = start_pos + q_t;
                    const int r_k_min = (sliding_window > 0 && q_pos >= sliding_window) ? (q_pos - sliding_window + 1) : 0;
                    const bool valid = (q_t < T) && k_in_tile && (k_pos <= q_pos) && (k_pos >= r_k_min);
                    const float sv = valid ? (s_acc[j] * scale_log2) : -FLT_MAX;
                    const float tmax = mg_valu_max16_gfx11(sv);
                    if (tmax > -1e30f) {
                        if (tmax > m_row[j]) {
                            const float alpha = (m_row[j] > -1e30f) ? exp2f(m_row[j] - tmax) : 0.0f;
                            l_row[j] *= alpha;
                            m_row[j] = tmax;
                            #pragma unroll
                            for (int dc = 0; dc < 8; ++dc) {
                                o_acc[dc][j] *= alpha;
                            }
                        }
                        const float pv = valid ? exp2f(sv - m_row[j]) : 0.0f;
                        l_row[j] += mg_valu_sum16_gfx11(pv);
                        sh_p[wid][r][ml] = mg_f32_to_bf16_bits(pv);
                    } else {
                        sh_p[wid][r][ml] = 0;
                    }
                }
            }
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

            const mg_s16x16_t p_frag = *reinterpret_cast<const mg_s16x16_t*>(&sh_p[wid][ml][0]);
            #pragma unroll
            for (int dc = 0; dc < 8; ++dc) {
                mg_s16x16_t v_frag;
                const int d_col = dc * 16 + ml;
                #pragma unroll
                for (int k = 0; k < 16; ++k) {
                    v_frag[k] = sh_v[k][d_col];
                }
                o_acc[dc] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(p_frag, v_frag, o_acc[dc]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int r = 2 * j + half;
        const int q_t = q_tile + r;
        if (q_t < T) {
            const float inv_l = (l_row[j] > 0.0f) ? (1.0f / l_row[j]) : 0.0f;
            const size_t out_off = ((size_t)q_t * (size_t)Hq + (size_t)h) * (size_t)HD;
            const __hip_bfloat16* gr = gate + (size_t)q_t * eff_gate_stride + (size_t)h * (size_t)HD;
            __hip_bfloat16* orow = out + out_off;
            #pragma unroll
            for (int dc = 0; dc < 8; ++dc) {
                const int d = dc * 16 + ml;
                const float g = mg_bf2f(gr[d]);
                const float sig = 1.0f / (1.0f + expf(-g));
                orow[d] = mg_f2bf((o_acc[dc][j] * inv_l) * sig);
            }
        }
    }
#else
    (void)q; (void)gate; (void)k_cache; (void)v_cache; (void)out;
    (void)start_pos; (void)T; (void)Hq; (void)Hkv; (void)kv_cap; (void)sliding_window;
    (void)q_stride; (void)gate_stride;
#endif
}

__global__ void mg_attn_gated_prefill_mfma_cdna_kernel(
    const __hip_bfloat16* __restrict__ q,
    const __hip_bfloat16* __restrict__ gate,
    const __hip_bfloat16* __restrict__ k_cache,
    const __hip_bfloat16* __restrict__ v_cache,
    __hip_bfloat16* __restrict__ out,
    int start_pos,
    int T,
    int Hq,
    int Hkv,
    int kv_cap,
    int sliding_window,
    int q_stride,
    int gate_stride) {
#if defined(__gfx950__)
    constexpr int HD = 128;
    const int h = blockIdx.x;
    const int t_block = blockIdx.y * 64;
    if (h >= Hq || t_block >= T) return;

    const int wid = threadIdx.x >> 6;
    const int lane = threadIdx.x & 63;
    const int q_local = lane & 15;
    const int k_grp = lane >> 4;
    const int t_q = t_block + wid * 16 + q_local;
    const bool q_valid = (t_q < T);

    const int kv_head = h / (Hq / Hkv);
    const int q_pos = start_pos + t_q;
    const int k_start = (sliding_window > 0 && q_pos >= sliding_window) ? (q_pos - sliding_window + 1) : 0;
    constexpr float kLog2E = 1.4426950408889634f;
    const float scale_log2 = rsqrtf((float)HD) * kLog2E;
    const size_t eff_q_stride = (q_stride > 0) ? (size_t)q_stride : ((size_t)Hq * (size_t)HD);
    const size_t eff_gate_stride = (gate_stride > 0) ? (size_t)gate_stride : ((size_t)Hq * (size_t)HD);

    mg_s16x8_gfx950_t q_reg[4];
    if (q_valid) {
        const uint4* q_ptr8 = reinterpret_cast<const uint4*>(
            q + (size_t)t_q * eff_q_stride + (size_t)h * (size_t)HD);
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            const uint4 qv = q_ptr8[kt * 4 + k_grp];
            q_reg[kt] = __builtin_bit_cast(mg_s16x8_gfx950_t, qv);
        }
    } else {
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) q_reg[kt] = {0, 0, 0, 0, 0, 0, 0, 0};
    }

    float m_val = -FLT_MAX;
    float l_val = 0.0f;
    mg_f32x4_t o_acc[8];
    #pragma unroll
    for (int dt = 0; dt < 8; ++dt) o_acc[dt] = {0.0f, 0.0f, 0.0f, 0.0f};

    const int t_last = (t_block + 63 < T) ? (t_block + 63) : (T - 1);
    const int k_min = (sliding_window > 0 && start_pos + t_block >= sliding_window)
                          ? (start_pos + t_block - sliding_window + 1)
                          : 0;
    const int k_max = start_pos + t_last + 1;

    alignas(16) __shared__ short s_K[32][136];
    alignas(16) __shared__ short s_VT[128][40];

    const int wave_t0 = t_block + wid * 16;
    const int wave_max_t = (wave_t0 + 15 < T) ? (wave_t0 + 15) : (T - 1);
    const int wave_max_pos = start_pos + wave_max_t;
    const int wave_k_min = (sliding_window > 0 && start_pos + wave_t0 >= sliding_window)
                               ? (start_pos + wave_t0 - sliding_window + 1)
                               : 0;

    for (int kp0 = k_min; kp0 < k_max; kp0 += 32) {
        const int tile_len = (kp0 + 32 <= k_max) ? 32 : (k_max - kp0);
        for (int idx = threadIdx.x; idx < tile_len * 16; idx += 256) {
            const int j = idx >> 4;
            const int l = idx & 15;
            const int slot_k = (kp0 + j) % kv_cap;
            const size_t base = ((size_t)slot_k * (size_t)Hkv + (size_t)kv_head) * (size_t)HD + (size_t)l * 8u;
            *reinterpret_cast<uint4*>(&s_K[j][l * 8]) = *reinterpret_cast<const uint4*>(k_cache + base);
            const uint4 vv = *reinterpret_cast<const uint4*>(v_cache + base);
            const short* vs = reinterpret_cast<const short*>(&vv);
            const int d0 = l * 8;
            #pragma unroll
            for (int u = 0; u < 8; ++u) s_VT[d0 + u][j] = vs[u];
        }
        if (tile_len < 32) {
            for (int idx = threadIdx.x; idx < (32 - tile_len) * 16; idx += 256) {
                const int j = tile_len + (idx >> 4);
                const int d0 = (idx & 15) * 8;
                #pragma unroll
                for (int u = 0; u < 8; ++u) s_VT[d0 + u][j] = 0;
            }
        }
        __syncthreads();

        if (wave_t0 < T && kp0 <= wave_max_pos && kp0 + tile_len > wave_k_min) {
            mg_f32x4_t s_acc0 = {0.0f, 0.0f, 0.0f, 0.0f};
            mg_f32x4_t s_acc1 = {0.0f, 0.0f, 0.0f, 0.0f};
            const bool k0_valid = (q_local < tile_len);
            const bool k1_valid = (16 + q_local < tile_len);
            #pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                mg_s16x8_gfx950_t k0_reg = {0, 0, 0, 0, 0, 0, 0, 0};
                mg_s16x8_gfx950_t k1_reg = {0, 0, 0, 0, 0, 0, 0, 0};
                const int d0 = kt * 32 + k_grp * 8;
                if (k0_valid) {
                    const uint4 kv = *reinterpret_cast<const uint4*>(&s_K[q_local][d0]);
                    k0_reg = __builtin_bit_cast(mg_s16x8_gfx950_t, kv);
                }
                if (k1_valid) {
                    const uint4 kv = *reinterpret_cast<const uint4*>(&s_K[16 + q_local][d0]);
                    k1_reg = __builtin_bit_cast(mg_s16x8_gfx950_t, kv);
                }
                s_acc0 = __builtin_amdgcn_mfma_f32_16x16x32_bf16(k0_reg, q_reg[kt], s_acc0, 0, 0, 0);
                s_acc1 = __builtin_amdgcn_mfma_f32_16x16x32_bf16(k1_reg, q_reg[kt], s_acc1, 0, 0, 0);
            }

            float loc_max = -FLT_MAX;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int j0 = k_grp * 4 + i;
                const int kp_0 = kp0 + j0;
                if (q_valid && j0 < tile_len && kp_0 >= k_start && kp_0 <= q_pos) {
                    const float sc = s_acc0[i] * scale_log2;
                    s_acc0[i] = sc;
                    loc_max = fmaxf(loc_max, sc);
                } else {
                    s_acc0[i] = -FLT_MAX;
                }
                const int j1 = 16 + j0;
                const int kp_1 = kp0 + j1;
                if (q_valid && j1 < tile_len && kp_1 >= k_start && kp_1 <= q_pos) {
                    const float sc = s_acc1[i] * scale_log2;
                    s_acc1[i] = sc;
                    loc_max = fmaxf(loc_max, sc);
                } else {
                    s_acc1[i] = -FLT_MAX;
                }
            }
            loc_max = fmaxf(loc_max, __shfl_xor(loc_max, 16));
            loc_max = fmaxf(loc_max, __shfl_xor(loc_max, 32));

            const bool has_valid = (loc_max > -1e30f);
            const float m_new = has_valid ? fmaxf(m_val, loc_max) : m_val;
            const float alpha = (has_valid && l_val > 0.0f) ? exp2f(m_val - m_new) : 1.0f;
            l_val *= alpha;
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                o_acc[dt][0] *= alpha;
                o_acc[dt][1] *= alpha;
                o_acc[dt][2] *= alpha;
                o_acc[dt][3] *= alpha;
            }

            float loc_sum = 0.0f;
            mg_bf16x8_gfx950_t p_bf;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float p0 = (has_valid && s_acc0[i] > -1e30f) ? exp2f(s_acc0[i] - m_new) : 0.0f;
                const float p1 = (has_valid && s_acc1[i] > -1e30f) ? exp2f(s_acc1[i] - m_new) : 0.0f;
                loc_sum += p0 + p1;
                p_bf[i] = static_cast<__bf16>(p0);
                p_bf[4 + i] = static_cast<__bf16>(p1);
            }
            loc_sum += __shfl_xor(loc_sum, 16);
            loc_sum += __shfl_xor(loc_sum, 32);
            l_val += loc_sum;
            m_val = m_new;

            const mg_s16x8_gfx950_t p_reg = __builtin_bit_cast(mg_s16x8_gfx950_t, p_bf);
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                const int d_col = dt * 16 + q_local;
                const uint2 v0 = *reinterpret_cast<const uint2*>(&s_VT[d_col][k_grp * 4]);
                const uint2 v1 = *reinterpret_cast<const uint2*>(&s_VT[d_col][16 + k_grp * 4]);
                const uint4 vv = make_uint4(v0.x, v0.y, v1.x, v1.y);
                const mg_s16x8_gfx950_t v_reg = __builtin_bit_cast(mg_s16x8_gfx950_t, vv);
                o_acc[dt] = __builtin_amdgcn_mfma_f32_16x16x32_bf16(v_reg, p_reg, o_acc[dt], 0, 0, 0);
            }
        }
        __syncthreads();
    }

    if (q_valid) {
        const __hip_bfloat16* g_ptr = gate + (size_t)t_q * eff_gate_stride + (size_t)h * (size_t)HD;
        __hip_bfloat16* o_ptr = out + ((size_t)t_q * (size_t)Hq + (size_t)h) * (size_t)HD;
        const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            const int d0 = dt * 16 + k_grp * 4;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float gv = mg_bf2f(g_ptr[d0 + i]);
                const float sig = 1.0f / (1.0f + expf(-gv));
                o_ptr[d0 + i] = mg_f2bf((o_acc[dt][i] * inv_l) * sig);
            }
        }
    }
#elif MG_IS_CDNA_MFMA
    constexpr int HD = 128;
    const int h = blockIdx.x;
    const int t_block = blockIdx.y * 64;
    if (h >= Hq || t_block >= T) return;

    const int wid = threadIdx.x >> 6;
    const int lane = threadIdx.x & 63;
    const int q_local = lane & 15;
    const int k_grp = lane >> 4;
    const int t_q = t_block + wid * 16 + q_local;
    const bool q_valid = (t_q < T);

    const int kv_head = h / (Hq / Hkv);
    const int q_pos = start_pos + t_q;
    const int k_start = (sliding_window > 0 && q_pos >= sliding_window) ? (q_pos - sliding_window + 1) : 0;
    const float scale = rsqrtf((float)HD);
    const size_t eff_q_stride = (q_stride > 0) ? (size_t)q_stride : ((size_t)Hq * (size_t)HD);
    const size_t eff_gate_stride = (gate_stride > 0) ? (size_t)gate_stride : ((size_t)Hq * (size_t)HD);

    mg_bf16x4_t q_lo[4];
    mg_bf16x4_t q_hi[4];
    if (q_valid) {
        const uint2* q_ptr4 = reinterpret_cast<const uint2*>(
            q + (size_t)t_q * eff_q_stride + (size_t)h * (size_t)HD);
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            const uint2 qlo = q_ptr4[kt * 8 + k_grp];
            const uint2 qhi = q_ptr4[kt * 8 + 4 + k_grp];
            q_lo[kt] = *reinterpret_cast<const mg_bf16x4_t*>(&qlo);
            q_hi[kt] = *reinterpret_cast<const mg_bf16x4_t*>(&qhi);
        }
    } else {
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            q_lo[kt] = {0, 0, 0, 0};
            q_hi[kt] = {0, 0, 0, 0};
        }
    }

    float m_val = -FLT_MAX;
    float l_val = 0.0f;
    mg_f32x4_t o_acc[8];
    #pragma unroll
    for (int dt = 0; dt < 8; ++dt) o_acc[dt] = {0.0f, 0.0f, 0.0f, 0.0f};

    const int t_last = (t_block + 63 < T) ? (t_block + 63) : (T - 1);
    const int k_min = (sliding_window > 0 && start_pos + t_block >= sliding_window)
                          ? (start_pos + t_block - sliding_window + 1)
                          : 0;
    const int k_max = start_pos + t_last + 1;

    alignas(16) __shared__ short s_K[32][136];
    alignas(16) __shared__ short s_VT[128][40];

    const int wave_t0 = t_block + wid * 16;
    const int wave_max_t = (wave_t0 + 15 < T) ? (wave_t0 + 15) : (T - 1);
    const int wave_max_pos = start_pos + wave_max_t;
    const int wave_k_min = (sliding_window > 0 && start_pos + wave_t0 >= sliding_window)
                               ? (start_pos + wave_t0 - sliding_window + 1)
                               : 0;

    for (int kp0 = k_min; kp0 < k_max; kp0 += 32) {
        const int tile_len = (kp0 + 32 <= k_max) ? 32 : (k_max - kp0);
        for (int idx = threadIdx.x; idx < tile_len * 16; idx += 256) {
            const int j = idx >> 4;
            const int l = idx & 15;
            const int slot_k = (kp0 + j) % kv_cap;
            const size_t base = ((size_t)slot_k * (size_t)Hkv + (size_t)kv_head) * (size_t)HD + (size_t)l * 8u;
            *reinterpret_cast<uint4*>(&s_K[j][l * 8]) = *reinterpret_cast<const uint4*>(k_cache + base);
            const uint4 vv = *reinterpret_cast<const uint4*>(v_cache + base);
            const short* vs = reinterpret_cast<const short*>(&vv);
            const int d0 = l * 8;
            #pragma unroll
            for (int u = 0; u < 8; ++u) s_VT[d0 + u][j] = vs[u];
        }
        if (tile_len < 32) {
            for (int idx = threadIdx.x; idx < (32 - tile_len) * 16; idx += 256) {
                const int j = tile_len + (idx >> 4);
                const int d0 = (idx & 15) * 8;
                #pragma unroll
                for (int u = 0; u < 8; ++u) s_VT[d0 + u][j] = 0;
            }
        }
        __syncthreads();

        if (wave_t0 < T && kp0 <= wave_max_pos && kp0 + tile_len > wave_k_min) {
            for (int sub = 0; sub < tile_len; sub += 16) {
                const int sub_len = (sub + 16 <= tile_len) ? 16 : (tile_len - sub);
                const int kp_sub = kp0 + sub;
                if (wave_max_pos < kp_sub) break;
                if (kp_sub + sub_len <= wave_k_min) continue;

                mg_f32x4_t s_acc = {0.0f, 0.0f, 0.0f, 0.0f};
                const int k_row = sub + q_local;
                const bool k_row_valid = (q_local < sub_len);
                #pragma unroll
                for (int kt = 0; kt < 4; ++kt) {
                    mg_bf16x4_t k_lo = {0, 0, 0, 0};
                    mg_bf16x4_t k_hi = {0, 0, 0, 0};
                    if (k_row_valid) {
                        const int d0 = kt * 32 + k_grp * 4;
                        k_lo[0] = s_K[k_row][d0 + 0];
                        k_lo[1] = s_K[k_row][d0 + 1];
                        k_lo[2] = s_K[k_row][d0 + 2];
                        k_lo[3] = s_K[k_row][d0 + 3];
                        k_hi[0] = s_K[k_row][d0 + 16];
                        k_hi[1] = s_K[k_row][d0 + 17];
                        k_hi[2] = s_K[k_row][d0 + 18];
                        k_hi[3] = s_K[k_row][d0 + 19];
                    }
                    s_acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(k_lo, q_lo[kt], s_acc, 0, 0, 0);
                    s_acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(k_hi, q_hi[kt], s_acc, 0, 0, 0);
                }

                float loc_max = -FLT_MAX;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int j_local = k_grp * 4 + i;
                    const int kp = kp_sub + j_local;
                    if (q_valid && j_local < sub_len && kp >= k_start && kp <= q_pos) {
                        const float sc = s_acc[i] * scale;
                        s_acc[i] = sc;
                        loc_max = fmaxf(loc_max, sc);
                    } else {
                        s_acc[i] = -FLT_MAX;
                    }
                }
                loc_max = fmaxf(loc_max, __shfl_xor(loc_max, 16));
                loc_max = fmaxf(loc_max, __shfl_xor(loc_max, 32));

                const bool has_valid = (loc_max > -1e30f);
                const float m_new = has_valid ? fmaxf(m_val, loc_max) : m_val;
                const float alpha = (has_valid && l_val > 0.0f) ? expf(m_val - m_new) : 1.0f;
                l_val *= alpha;
                #pragma unroll
                for (int dt = 0; dt < 8; ++dt) {
                    o_acc[dt][0] *= alpha;
                    o_acc[dt][1] *= alpha;
                    o_acc[dt][2] *= alpha;
                    o_acc[dt][3] *= alpha;
                }

                float loc_sum = 0.0f;
                mg_bf16x4_t p_reg;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float p = (has_valid && s_acc[i] > -1e30f) ? expf(s_acc[i] - m_new) : 0.0f;
                    loc_sum += p;
                    p_reg[i] = mg_f32_to_bf16_bits(p);
                }
                loc_sum += __shfl_xor(loc_sum, 16);
                loc_sum += __shfl_xor(loc_sum, 32);
                l_val += loc_sum;
                m_val = m_new;

                #pragma unroll
                for (int dt = 0; dt < 8; ++dt) {
                    const int d_col = dt * 16 + q_local;
                    mg_bf16x4_t v_reg;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const int j_local = k_grp * 4 + i;
                        v_reg[i] = (j_local < sub_len) ? s_VT[d_col][sub + j_local] : (short)0;
                    }
                    o_acc[dt] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(v_reg, p_reg, o_acc[dt], 0, 0, 0);
                }
            }
        }
        __syncthreads();
    }

    if (q_valid) {
        const __hip_bfloat16* g_ptr = gate + (size_t)t_q * eff_gate_stride + (size_t)h * (size_t)HD;
        __hip_bfloat16* o_ptr = out + ((size_t)t_q * (size_t)Hq + (size_t)h) * (size_t)HD;
        const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            const int d0 = dt * 16 + k_grp * 4;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float gv = mg_bf2f(g_ptr[d0 + i]);
                const float sig = 1.0f / (1.0f + expf(-gv));
                o_ptr[d0 + i] = mg_f2bf((o_acc[dt][i] * inv_l) * sig);
            }
        }
    }
#else
    (void)q; (void)gate; (void)k_cache; (void)v_cache; (void)out;
    (void)start_pos; (void)T; (void)Hq; (void)Hkv; (void)kv_cap; (void)sliding_window;
    (void)q_stride; (void)gate_stride;
#endif
}

__global__ void mg_wavefit_plan_batch_rocm_kernel(
    const int32_t* __restrict__ d_positions,
    int B,
    int sliding_window,
    int cu_count,
    int cta_heads,
    int max_splits,
    int wave_fill_budget,
    WaveFitPlan* __restrict__ d_plan) {
    __shared__ int32_t sm_kv_lens[kWaveFitMaxBatch];
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    const int clamped_b = (B > kWaveFitMaxBatch) ? kWaveFitMaxBatch : B;
    for (int b = 0; b < clamped_b; ++b) {
        sm_kv_lens[b] = wavefit_effective_kv_len(d_positions[b], sliding_window);
    }
    WaveFitConfig cfg{};
    cfg.sm_count = cu_count;
    cfg.n_heads = cta_heads;
    cfg.batch_size = clamped_b;
    cfg.max_splits = max_splits;
    cfg.wave_fill_budget = wave_fill_budget;
    wavefit_plan_splits(cfg, sm_kv_lens, *d_plan);
}

template <bool IS_BATCH>
__global__ void mg_attn_gated_gqa_mfma_splitk_cdna_kernel(
    const __hip_bfloat16* __restrict__ q,
    const __hip_bfloat16* __restrict__ gate,
    const __hip_bfloat16* __restrict__ k_cache,
    const __hip_bfloat16* __restrict__ v_cache,
    __hip_bfloat16* const* __restrict__ d_k_caches,
    __hip_bfloat16* const* __restrict__ d_v_caches,
    __hip_bfloat16* __restrict__ out,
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
    int num_splits,
    const WaveFitPlan* __restrict__ d_plan = nullptr) {
#if MG_IS_CDNA_MFMA
    constexpr int HD = 128;
    const int kv_head = blockIdx.x;
    const int split_id = blockIdx.y;
    int b = blockIdx.z;
    if (d_plan != nullptr) {
        if (kv_head >= Hkv || split_id >= d_plan->total_splits) return;
        b = d_plan->split_seq[split_id];
        if (b < 0 || b >= rows) return;
    } else {
        if (kv_head >= Hkv || split_id >= num_splits || b >= rows) return;
    }

    const int lane = threadIdx.x;
    const int q_local = lane & 15;
    const int k_grp = lane >> 4;
    const int h = kv_head * 16 + q_local;

    const int pos = IS_BATCH ? d_positions[b] : ((d_positions ? *d_positions : start_pos_fallback) + b);
    const __hip_bfloat16* kc = IS_BATCH ? d_k_caches[b] : k_cache;
    const __hip_bfloat16* vc = IS_BATCH ? d_v_caches[b] : v_cache;

    const int k_all_start = (sliding_window > 0 && pos >= sliding_window) ? (pos - sliding_window + 1) : 0;
    const int k_all_end = (pos >= 0) ? (pos + 1) : 0;
    const int total_k = (k_all_end > k_all_start) ? (k_all_end - k_all_start) : 0;
    int k_begin = 0;
    int k_end = 0;
    if (d_plan != nullptr) {
        k_begin = k_all_start + d_plan->split_k_start[split_id];
        k_end = k_all_start + d_plan->split_k_end[split_id];
        if (k_end > k_all_end) k_end = k_all_end;
    } else {
        const int raw_chunk = (total_k + num_splits - 1) / num_splits;
        const int aligned_chunk = (raw_chunk + 15) & ~15;
        const int chunk = (aligned_chunk > 0) ? aligned_chunk : 16;
        k_begin = k_all_start + split_id * chunk;
        k_end = (k_begin + chunk < k_all_end) ? (k_begin + chunk) : k_all_end;
    }

    const bool write_partial = (d_plan != nullptr) || (num_splits > 1);
    if (k_begin >= k_end) {
        if (write_partial) {
            if (k_grp == 0) {
                const size_t ml_idx = (d_plan != nullptr)
                                          ? ((size_t)split_id * (size_t)Hq + (size_t)h)
                                          : (((size_t)b * (size_t)Hq + (size_t)h) * (size_t)num_splits + (size_t)split_id);
                partial_m[ml_idx] = -FLT_MAX;
                partial_l[ml_idx] = 0.0f;
            }
        } else {
            __hip_bfloat16* o_ptr = out + ((size_t)b * (size_t)Hq + (size_t)h) * (size_t)HD;
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                const int d0 = dt * 16 + k_grp * 4;
                *reinterpret_cast<uint2*>(o_ptr + d0) = make_uint2(0u, 0u);
            }
        }
        return;
    }

    const float scale = rsqrtf((float)HD);
    mg_bf16x4_t q_lo[4];
    mg_bf16x4_t q_hi[4];
    {
        const uint2* q_ptr4 = reinterpret_cast<const uint2*>(
            q + ((size_t)b * (size_t)Hq + (size_t)h) * (size_t)HD);
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            const uint2 qlo = q_ptr4[kt * 8 + k_grp];
            const uint2 qhi = q_ptr4[kt * 8 + 4 + k_grp];
            q_lo[kt] = *reinterpret_cast<const mg_bf16x4_t*>(&qlo);
            q_hi[kt] = *reinterpret_cast<const mg_bf16x4_t*>(&qhi);
        }
    }

    float m_val = -FLT_MAX;
    float l_val = 0.0f;
    mg_f32x4_t o_acc[8];
    #pragma unroll
    for (int dt = 0; dt < 8; ++dt) o_acc[dt] = {0.0f, 0.0f, 0.0f, 0.0f};

    alignas(16) __shared__ short s_K[16][136];
    alignas(16) __shared__ short s_VT[128][24];

    for (int kb = k_begin; kb < k_end; kb += 16) {
        const int tile_len = (kb + 16 <= k_end) ? 16 : (k_end - kb);
        for (int idx = lane; idx < tile_len * 16; idx += 64) {
            const int j = idx >> 4;
            const int l = idx & 15;
            const int slot_k = (kb + j) % kv_cap;
            const size_t base = ((size_t)slot_k * (size_t)Hkv + (size_t)kv_head) * (size_t)HD + (size_t)l * 8u;
            *reinterpret_cast<uint4*>(&s_K[j][l * 8]) = *reinterpret_cast<const uint4*>(kc + base);
            const uint4 vv = *reinterpret_cast<const uint4*>(vc + base);
            const short* vs = reinterpret_cast<const short*>(&vv);
            const int d0 = l * 8;
            #pragma unroll
            for (int u = 0; u < 8; ++u) s_VT[d0 + u][j] = vs[u];
        }
        __syncthreads();

        mg_f32x4_t s_acc = {0.0f, 0.0f, 0.0f, 0.0f};
        const bool k_row_valid = (q_local < tile_len);
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            mg_bf16x4_t k_lo = {0, 0, 0, 0};
            mg_bf16x4_t k_hi = {0, 0, 0, 0};
            if (k_row_valid) {
                const int d0 = kt * 32 + k_grp * 4;
                k_lo[0] = s_K[q_local][d0 + 0];
                k_lo[1] = s_K[q_local][d0 + 1];
                k_lo[2] = s_K[q_local][d0 + 2];
                k_lo[3] = s_K[q_local][d0 + 3];
                k_hi[0] = s_K[q_local][d0 + 16];
                k_hi[1] = s_K[q_local][d0 + 17];
                k_hi[2] = s_K[q_local][d0 + 18];
                k_hi[3] = s_K[q_local][d0 + 19];
            }
            s_acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(k_lo, q_lo[kt], s_acc, 0, 0, 0);
            s_acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(k_hi, q_hi[kt], s_acc, 0, 0, 0);
        }

        float loc_max = -FLT_MAX;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int j_local = k_grp * 4 + i;
            if (j_local < tile_len) {
                const float sc = s_acc[i] * scale;
                s_acc[i] = sc;
                loc_max = fmaxf(loc_max, sc);
            } else {
                s_acc[i] = -FLT_MAX;
            }
        }
        loc_max = fmaxf(loc_max, __shfl_xor(loc_max, 16));
        loc_max = fmaxf(loc_max, __shfl_xor(loc_max, 32));

        const float m_new = fmaxf(m_val, loc_max);
        const float alpha = (l_val > 0.0f) ? expf(m_val - m_new) : 0.0f;
        l_val *= alpha;
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            o_acc[dt][0] *= alpha;
            o_acc[dt][1] *= alpha;
            o_acc[dt][2] *= alpha;
            o_acc[dt][3] *= alpha;
        }

        float loc_sum = 0.0f;
        mg_bf16x4_t p_reg;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float p = (s_acc[i] > -1e30f) ? expf(s_acc[i] - m_new) : 0.0f;
            loc_sum += p;
            p_reg[i] = mg_f32_to_bf16_bits(p);
        }
        loc_sum += __shfl_xor(loc_sum, 16);
        loc_sum += __shfl_xor(loc_sum, 32);
        l_val += loc_sum;
        m_val = m_new;

        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            const int d_col = dt * 16 + q_local;
            mg_bf16x4_t v_reg;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int j_local = k_grp * 4 + i;
                v_reg[i] = (j_local < tile_len) ? s_VT[d_col][j_local] : (short)0;
            }
            o_acc[dt] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(v_reg, p_reg, o_acc[dt], 0, 0, 0);
        }
        __syncthreads();
    }

    if (!write_partial) {
        const __hip_bfloat16* g_ptr = gate + ((size_t)b * (size_t)Hq + (size_t)h) * (size_t)HD;
        __hip_bfloat16* o_ptr = out + ((size_t)b * (size_t)Hq + (size_t)h) * (size_t)HD;
        const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            const int d0 = dt * 16 + k_grp * 4;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float gv = mg_bf2f(g_ptr[d0 + i]);
                const float sig = 1.0f / (1.0f + expf(-gv));
                o_ptr[d0 + i] = mg_f2bf((o_acc[dt][i] * inv_l) * sig);
            }
        }
    } else {
        const size_t ml_idx = (d_plan != nullptr)
                                  ? ((size_t)split_id * (size_t)Hq + (size_t)h)
                                  : (((size_t)b * (size_t)Hq + (size_t)h) * (size_t)num_splits + (size_t)split_id);
        float* dst_o = partial_o + ml_idx * (size_t)HD;
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            const int d0 = dt * 16 + k_grp * 4;
            dst_o[d0 + 0] = o_acc[dt][0];
            dst_o[d0 + 1] = o_acc[dt][1];
            dst_o[d0 + 2] = o_acc[dt][2];
            dst_o[d0 + 3] = o_acc[dt][3];
        }
        if (k_grp == 0) {
            partial_m[ml_idx] = m_val;
            partial_l[ml_idx] = l_val;
        }
    }
#else
    (void)q; (void)gate; (void)k_cache; (void)v_cache; (void)d_k_caches; (void)d_v_caches;
    (void)out; (void)partial_m; (void)partial_l; (void)partial_o;
    (void)d_positions; (void)start_pos_fallback; (void)rows; (void)Hq; (void)Hkv;
    (void)kv_cap; (void)sliding_window; (void)num_splits; (void)d_plan;
#endif
}

#if MG_IS_CDNA_MFMA
__device__ __forceinline__ mg_bf16x4_t mg_unpack4_e2m1_scaled_bf16(uint16_t w16, float sc) {
#if defined(__gfx950__)
    const uint32_t u = (uint32_t)w16;
    const mg_f32x2_t p0 = __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(u, 1.0f, 0) * sc;
    const mg_f32x2_t p1 = __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(u, 1.0f, 1) * sc;
    mg_bf16x4_t r;
    r[0] = mg_f32_to_bf16_bits(p0[0]);
    r[1] = mg_f32_to_bf16_bits(p0[1]);
    r[2] = mg_f32_to_bf16_bits(p1[0]);
    r[3] = mg_f32_to_bf16_bits(p1[1]);
    return r;
#else
    constexpr uint32_t lo0 = 0xC0800000u;
    constexpr uint32_t lo1 = 0xC0804000u;
    constexpr uint32_t hi0 = 0x3F3F3F00u;
    constexpr uint32_t hi1 = 0x40404040u;
    const uint32_t u = (uint32_t)w16;
    const uint32_t even = u & 0x0707u;
    const uint32_t odd = (u >> 4) & 0x0707u;
    const uint32_t le = __builtin_amdgcn_perm(lo1, lo0, even);
    const uint32_t lo = __builtin_amdgcn_perm(lo1, lo0, odd);
    const uint32_t he = __builtin_amdgcn_perm(hi1, hi0, even) ^ ((u << 4) & 0x8080u);
    const uint32_t ho = __builtin_amdgcn_perm(hi1, hi0, odd) ^ (u & 0x8080u);
    const float2 fe = mg_bf16x2_u32_to_f32x2(__builtin_amdgcn_perm(he, le, 0x05010400u));
    const float2 fo = mg_bf16x2_u32_to_f32x2(__builtin_amdgcn_perm(ho, lo, 0x05010400u));
    mg_bf16x4_t r;
    r[0] = mg_f32_to_bf16_bits(fe.x * sc);
    r[1] = mg_f32_to_bf16_bits(fo.x * sc);
    r[2] = mg_f32_to_bf16_bits(fe.y * sc);
    r[3] = mg_f32_to_bf16_bits(fo.y * sc);
    return r;
#endif
}
#endif

__global__ void mg_nvfp4_gemm_mfma_cdna_kernel(
    const __hip_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_fp4,
    const uint8_t* __restrict__ w_sc,
    float global_scale,
    __hip_bfloat16* __restrict__ y,
    int M,
    int N,
    int K) {
#if MG_IS_CDNA_MFMA
    const int tid = threadIdx.x;
    const int wid = tid >> 6;
    const int lane = tid & 63;
    const int n_local = lane & 15;
    const int k_grp = lane >> 4;
    const int blk_n = blockIdx.x * 64;
    const int n_tile = blk_n + wid * 16;

    alignas(16) __shared__ short sh_x[16][136];
    alignas(16) __shared__ uint8_t sh_w[64][64];
    alignas(16) __shared__ uint8_t sh_sc[64][8];

    if (M < 16) {
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
        for (int i = tid; i < (16 - M) * 16; i += 256) {
            const int m = M + (i >> 4);
            const int v = i & 15;
            *reinterpret_cast<uint4*>(&sh_x[m][v * 8]) = z;
        }
    }

    mg_f32x4_t acc = {0.0f, 0.0f, 0.0f, 0.0f};
    const int row_in_blk = wid * 16 + n_local;
    const bool row_valid = (n_tile + n_local < N);
    const size_t w_stride = (size_t)(K >> 1);
    const size_t sc_stride = (size_t)(K >> 4);
    const int wr_idx = tid >> 2;
    const int wv_idx = tid & 3;
    const int g_row_w = blk_n + wr_idx;
    const int g_row_s = blk_n + tid;

    for (int k0 = 0; k0 < K; k0 += 128) {
        const int tile_k = (k0 + 128 <= K) ? 128 : (K - k0);
        const int n_u4_x = tile_k >> 3;
        for (int i = tid; i < M * n_u4_x; i += 256) {
            const int m = i / n_u4_x;
            const int v = i - m * n_u4_x;
            *reinterpret_cast<uint4*>(&sh_x[m][v * 8]) =
                *reinterpret_cast<const uint4*>(x + (size_t)m * (size_t)K + (size_t)k0 + (size_t)v * 8u);
        }
        const int n_u4_w = tile_k >> 5;
        if (wv_idx < n_u4_w && g_row_w < N) {
            *reinterpret_cast<mg_u32x4_t*>(&sh_w[wr_idx][wv_idx * 16]) =
                mg_w_load_u4(w_fp4 + (size_t)g_row_w * w_stride + (size_t)(k0 >> 1) + (size_t)wv_idx * 16u);
        }
        if (tid < 64 && g_row_s < N) {
            const uint8_t* sp = w_sc + (size_t)g_row_s * sc_stride + (size_t)(k0 >> 4);
            const int n_u16_s = tile_k >> 5;
            for (int si = 0; si < n_u16_s; ++si) {
                *reinterpret_cast<uint16_t*>(&sh_sc[tid][si * 2]) = mg_w_load_u16(sp + si * 2);
            }
        }
        __syncthreads();

        if (tile_k == 128) {
            #pragma unroll
            for (int kb = 0; kb < 8; ++kb) {
                mg_bf16x4_t w_reg = {0, 0, 0, 0};
                if (row_valid) {
                    const uint16_t w16 = *reinterpret_cast<const uint16_t*>(&sh_w[row_in_blk][kb * 8 + k_grp * 2]);
                    w_reg = mg_unpack4_e2m1_scaled_bf16(w16, mg_e4m3(sh_sc[row_in_blk][kb]));
                }
                const uint2 xv = *reinterpret_cast<const uint2*>(&sh_x[n_local][kb * 16 + k_grp * 4]);
                const mg_bf16x4_t x_reg = *reinterpret_cast<const mg_bf16x4_t*>(&xv);
                acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(w_reg, x_reg, acc, 0, 0, 0);
            }
        } else {
            const int tile_blks = tile_k >> 4;
            for (int kb = 0; kb < tile_blks; ++kb) {
                mg_bf16x4_t w_reg = {0, 0, 0, 0};
                if (row_valid) {
                    const uint16_t w16 = *reinterpret_cast<const uint16_t*>(&sh_w[row_in_blk][kb * 8 + k_grp * 2]);
                    w_reg = mg_unpack4_e2m1_scaled_bf16(w16, mg_e4m3(sh_sc[row_in_blk][kb]));
                }
                const uint2 xv = *reinterpret_cast<const uint2*>(&sh_x[n_local][kb * 16 + k_grp * 4]);
                const mg_bf16x4_t x_reg = *reinterpret_cast<const mg_bf16x4_t*>(&xv);
                acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(w_reg, x_reg, acc, 0, 0, 0);
            }
        }
        __syncthreads();
    }

    if (n_local < M) {
        const int n0 = n_tile + k_grp * 4;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (n0 + i < N) {
                y[(size_t)n_local * (size_t)N + (size_t)(n0 + i)] = mg_f2bf(acc[i] * global_scale);
            }
        }
    }
#else
    (void)x; (void)w_fp4; (void)w_sc; (void)global_scale; (void)y; (void)M; (void)N; (void)K;
#endif
}

__global__ void mg_nvfp4_gemm_mfma_splitk_cdna_kernel(
    const __hip_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_fp4,
    const uint8_t* __restrict__ w_sc,
    float* __restrict__ partial,
    int M,
    int N,
    int K,
    int num_splits) {
#if MG_IS_CDNA_MFMA
    const int tid = threadIdx.x;
    const int wid = tid >> 6;
    const int lane = tid & 63;
    const int n_local = lane & 15;
    const int k_grp = lane >> 4;
    const int blk_n = blockIdx.x * 64;
    const int n_tile = blk_n + wid * 16;
    const int split_id = blockIdx.y;

    const int total_pairs = K >> 5;
    const int pairs_per_split = (total_pairs + num_splits - 1) / num_splits;
    const int p_begin = split_id * pairs_per_split;
    const int p_end = (p_begin + pairs_per_split < total_pairs) ? (p_begin + pairs_per_split) : total_pairs;
    const int k_begin = p_begin << 5;
    const int k_end = p_end << 5;

    alignas(16) __shared__ short sh_x[16][136];
    alignas(16) __shared__ uint8_t sh_w[64][64];
    alignas(16) __shared__ uint8_t sh_sc[64][8];

    if (M < 16) {
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
        for (int i = tid; i < (16 - M) * 16; i += 256) {
            const int m = M + (i >> 4);
            const int v = i & 15;
            *reinterpret_cast<uint4*>(&sh_x[m][v * 8]) = z;
        }
    }

    mg_f32x4_t acc = {0.0f, 0.0f, 0.0f, 0.0f};
    const int row_in_blk = wid * 16 + n_local;
    const bool row_valid = (n_tile + n_local < N);
    const size_t w_stride = (size_t)(K >> 1);
    const size_t sc_stride = (size_t)(K >> 4);
    const int wr_idx = tid >> 2;
    const int wv_idx = tid & 3;
    const int g_row_w = blk_n + wr_idx;
    const int g_row_s = blk_n + tid;

    for (int k0 = k_begin; k0 < k_end; k0 += 128) {
        const int tile_k = (k0 + 128 <= k_end) ? 128 : (k_end - k0);
        const int n_u4_x = tile_k >> 3;
        for (int i = tid; i < M * n_u4_x; i += 256) {
            const int m = i / n_u4_x;
            const int v = i - m * n_u4_x;
            *reinterpret_cast<uint4*>(&sh_x[m][v * 8]) =
                *reinterpret_cast<const uint4*>(x + (size_t)m * (size_t)K + (size_t)k0 + (size_t)v * 8u);
        }
        const int n_u4_w = tile_k >> 5;
        if (wv_idx < n_u4_w && g_row_w < N) {
            *reinterpret_cast<mg_u32x4_t*>(&sh_w[wr_idx][wv_idx * 16]) =
                mg_w_load_u4(w_fp4 + (size_t)g_row_w * w_stride + (size_t)(k0 >> 1) + (size_t)wv_idx * 16u);
        }
        if (tid < 64 && g_row_s < N) {
            const uint8_t* sp = w_sc + (size_t)g_row_s * sc_stride + (size_t)(k0 >> 4);
            const int n_u16_s = tile_k >> 5;
            for (int si = 0; si < n_u16_s; ++si) {
                *reinterpret_cast<uint16_t*>(&sh_sc[tid][si * 2]) = mg_w_load_u16(sp + si * 2);
            }
        }
        __syncthreads();

        if (tile_k == 128) {
            #pragma unroll
            for (int kb = 0; kb < 8; ++kb) {
                mg_bf16x4_t w_reg = {0, 0, 0, 0};
                if (row_valid) {
                    const uint16_t w16 = *reinterpret_cast<const uint16_t*>(&sh_w[row_in_blk][kb * 8 + k_grp * 2]);
                    w_reg = mg_unpack4_e2m1_scaled_bf16(w16, mg_e4m3(sh_sc[row_in_blk][kb]));
                }
                const uint2 xv = *reinterpret_cast<const uint2*>(&sh_x[n_local][kb * 16 + k_grp * 4]);
                const mg_bf16x4_t x_reg = *reinterpret_cast<const mg_bf16x4_t*>(&xv);
                acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(w_reg, x_reg, acc, 0, 0, 0);
            }
        } else {
            const int tile_blks = tile_k >> 4;
            for (int kb = 0; kb < tile_blks; ++kb) {
                mg_bf16x4_t w_reg = {0, 0, 0, 0};
                if (row_valid) {
                    const uint16_t w16 = *reinterpret_cast<const uint16_t*>(&sh_w[row_in_blk][kb * 8 + k_grp * 2]);
                    w_reg = mg_unpack4_e2m1_scaled_bf16(w16, mg_e4m3(sh_sc[row_in_blk][kb]));
                }
                const uint2 xv = *reinterpret_cast<const uint2*>(&sh_x[n_local][kb * 16 + k_grp * 4]);
                const mg_bf16x4_t x_reg = *reinterpret_cast<const mg_bf16x4_t*>(&xv);
                acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(w_reg, x_reg, acc, 0, 0, 0);
            }
        }
        __syncthreads();
    }

    if (n_local < M) {
        const int n0 = n_tile + k_grp * 4;
        const size_t base = ((size_t)split_id * (size_t)M + (size_t)n_local) * (size_t)N;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (n0 + i < N) {
                partial[base + (size_t)(n0 + i)] = acc[i];
            }
        }
    }
#else
    (void)x; (void)w_fp4; (void)w_sc; (void)partial; (void)M; (void)N; (void)K; (void)num_splits;
#endif
}

template <bool IS_SPLITK>
__global__ void mg_nvfp4_qkvg_mfma_cdna_impl_kernel(
    const __hip_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ wq_fp4, const uint8_t* __restrict__ wq_sc, float gsq, int Nq, __hip_bfloat16* __restrict__ yq,
    const uint8_t* __restrict__ wk_fp4, const uint8_t* __restrict__ wk_sc, float gsk, int Nk, __hip_bfloat16* __restrict__ yk,
    const uint8_t* __restrict__ wv_fp4, const uint8_t* __restrict__ wv_sc, float gsv, int Nv, __hip_bfloat16* __restrict__ yv,
    const uint8_t* __restrict__ wg_fp4, const uint8_t* __restrict__ wg_sc, float gsg, int Ng, __hip_bfloat16* __restrict__ yg,
    float* __restrict__ partial,
    int M,
    int K,
    int num_splits) {
#if MG_IS_CDNA_MFMA
    const int tid = threadIdx.x;
    const int wid = tid >> 6;
    const int lane = tid & 63;
    const int n_local = lane & 15;
    const int k_grp = lane >> 4;
    const int blk_n = blockIdx.x * 64;
    const int n_tile = blk_n + wid * 16;
    const int total_N = Nq + Nk + Nv + Ng;
    const int split_id = IS_SPLITK ? (int)blockIdx.y : 0;

    int k_begin = 0;
    int k_end = K;
    if constexpr (IS_SPLITK) {
        const int total_pairs = K >> 5;
        const int pairs_per_split = (total_pairs + num_splits - 1) / num_splits;
        const int p_begin = split_id * pairs_per_split;
        const int p_end = (p_begin + pairs_per_split < total_pairs) ? (p_begin + pairs_per_split) : total_pairs;
        k_begin = p_begin << 5;
        k_end = p_end << 5;
    }

    auto resolve = [&](int gr, const uint8_t*& wf, const uint8_t*& ws, float& gs, __hip_bfloat16*& yd, int& lr, int& lN) {
        if (gr >= total_N) {
            wf = nullptr; ws = nullptr; gs = 0.0f; yd = nullptr; lr = 0; lN = 0;
            return;
        }
        if (gr < Nq) {
            wf = wq_fp4; ws = wq_sc; gs = gsq; yd = yq; lr = gr; lN = Nq;
        } else if (gr < Nq + Nk) {
            wf = wk_fp4; ws = wk_sc; gs = gsk; yd = yk; lr = gr - Nq; lN = Nk;
        } else if (gr < Nq + Nk + Nv) {
            wf = wv_fp4; ws = wv_sc; gs = gsv; yd = yv; lr = gr - Nq - Nk; lN = Nv;
        } else {
            wf = wg_fp4; ws = wg_sc; gs = gsg; yd = yg; lr = gr - Nq - Nk - Nv; lN = Ng;
        }
    };

    alignas(16) __shared__ short sh_x[16][136];
    alignas(16) __shared__ uint8_t sh_w[64][64];
    alignas(16) __shared__ uint8_t sh_sc[64][8];

    if (M < 16) {
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
        for (int i = tid; i < (16 - M) * 16; i += 256) {
            const int m = M + (i >> 4);
            const int v = i & 15;
            *reinterpret_cast<uint4*>(&sh_x[m][v * 8]) = z;
        }
    }

    const size_t w_stride = (size_t)(K >> 1);
    const size_t sc_stride = (size_t)(K >> 4);
    const int wr_idx = tid >> 2;
    const int wv_idx = tid & 3;
    const uint8_t *wf_w = nullptr, *ws_tmp = nullptr;
    float gs_tmp = 0.0f;
    __hip_bfloat16* yd_tmp = nullptr;
    int lr_w = 0, lN_tmp = 0;
    resolve(blk_n + wr_idx, wf_w, ws_tmp, gs_tmp, yd_tmp, lr_w, lN_tmp);
    const uint8_t* wr_ptr = wf_w ? (wf_w + (size_t)lr_w * w_stride) : nullptr;

    const uint8_t* sr_ptr = nullptr;
    if (tid < 64) {
        const uint8_t *wf_s = nullptr, *ws_s = nullptr;
        int lr_s = 0;
        resolve(blk_n + tid, wf_s, ws_s, gs_tmp, yd_tmp, lr_s, lN_tmp);
        sr_ptr = ws_s ? (ws_s + (size_t)lr_s * sc_stride) : nullptr;
    }

    mg_f32x4_t acc = {0.0f, 0.0f, 0.0f, 0.0f};
    const int row_in_blk = wid * 16 + n_local;
    const bool row_valid = (n_tile + n_local < total_N);

    for (int k0 = k_begin; k0 < k_end; k0 += 128) {
        const int tile_k = (k0 + 128 <= k_end) ? 128 : (k_end - k0);
        const int n_u4_x = tile_k >> 3;
        for (int i = tid; i < M * n_u4_x; i += 256) {
            const int m = i / n_u4_x;
            const int v = i - m * n_u4_x;
            *reinterpret_cast<uint4*>(&sh_x[m][v * 8]) =
                *reinterpret_cast<const uint4*>(x + (size_t)m * (size_t)K + (size_t)k0 + (size_t)v * 8u);
        }
        const int n_u4_w = tile_k >> 5;
        if (wv_idx < n_u4_w && wr_ptr) {
            *reinterpret_cast<mg_u32x4_t*>(&sh_w[wr_idx][wv_idx * 16]) =
                mg_w_load_u4(wr_ptr + (size_t)(k0 >> 1) + (size_t)wv_idx * 16u);
        }
        if (tid < 64 && sr_ptr) {
            const uint8_t* sp = sr_ptr + (size_t)(k0 >> 4);
            const int n_u16_s = tile_k >> 5;
            for (int si = 0; si < n_u16_s; ++si) {
                *reinterpret_cast<uint16_t*>(&sh_sc[tid][si * 2]) = mg_w_load_u16(sp + si * 2);
            }
        }
        __syncthreads();

        if (tile_k == 128) {
            #pragma unroll
            for (int kb = 0; kb < 8; ++kb) {
                mg_bf16x4_t w_reg = {0, 0, 0, 0};
                if (row_valid) {
                    const uint16_t w16 = *reinterpret_cast<const uint16_t*>(&sh_w[row_in_blk][kb * 8 + k_grp * 2]);
                    w_reg = mg_unpack4_e2m1_scaled_bf16(w16, mg_e4m3(sh_sc[row_in_blk][kb]));
                }
                const uint2 xv = *reinterpret_cast<const uint2*>(&sh_x[n_local][kb * 16 + k_grp * 4]);
                const mg_bf16x4_t x_reg = *reinterpret_cast<const mg_bf16x4_t*>(&xv);
                acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(w_reg, x_reg, acc, 0, 0, 0);
            }
        } else {
            const int tile_blks = tile_k >> 4;
            for (int kb = 0; kb < tile_blks; ++kb) {
                mg_bf16x4_t w_reg = {0, 0, 0, 0};
                if (row_valid) {
                    const uint16_t w16 = *reinterpret_cast<const uint16_t*>(&sh_w[row_in_blk][kb * 8 + k_grp * 2]);
                    w_reg = mg_unpack4_e2m1_scaled_bf16(w16, mg_e4m3(sh_sc[row_in_blk][kb]));
                }
                const uint2 xv = *reinterpret_cast<const uint2*>(&sh_x[n_local][kb * 16 + k_grp * 4]);
                const mg_bf16x4_t x_reg = *reinterpret_cast<const mg_bf16x4_t*>(&xv);
                acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(w_reg, x_reg, acc, 0, 0, 0);
            }
        }
        __syncthreads();
    }

    if (n_local < M) {
        const int n0 = n_tile + k_grp * 4;
        if constexpr (IS_SPLITK) {
            const size_t base = ((size_t)split_id * (size_t)M + (size_t)n_local) * (size_t)total_N;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (n0 + i < total_N) {
                    partial[base + (size_t)(n0 + i)] = acc[i];
                }
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint8_t *wf, *ws;
                float gs;
                __hip_bfloat16* yd;
                int lr, lN;
                resolve(n0 + i, wf, ws, gs, yd, lr, lN);
                if (yd) {
                    yd[(size_t)n_local * (size_t)lN + (size_t)lr] = mg_f2bf(acc[i] * gs);
                }
            }
        }
    }
#else
    (void)x; (void)wq_fp4; (void)wq_sc; (void)gsq; (void)Nq; (void)yq;
    (void)wk_fp4; (void)wk_sc; (void)gsk; (void)Nk; (void)yk;
    (void)wv_fp4; (void)wv_sc; (void)gsv; (void)Nv; (void)yv;
    (void)wg_fp4; (void)wg_sc; (void)gsg; (void)Ng; (void)yg;
    (void)partial; (void)M; (void)K; (void)num_splits;
#endif
}

__global__ void mg_mfma_splitk_reduce_qkvg_bf16_kernel(
    const float* __restrict__ partial,
    float gsq, int Nq, __hip_bfloat16* __restrict__ yq,
    float gsk, int Nk, __hip_bfloat16* __restrict__ yk,
    float gsv, int Nv, __hip_bfloat16* __restrict__ yv,
    float gsg, int Ng, __hip_bfloat16* __restrict__ yg,
    int M,
    int num_splits) {
    const int total_N = Nq + Nk + Nv + Ng;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = M * total_N;
    if (idx >= total) return;
    const int m = idx / total_N;
    const int gr = idx - m * total_N;
    float acc = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        acc += partial[(size_t)s * (size_t)total + (size_t)idx];
    }
    if (gr < Nq) {
        if (yq) yq[(size_t)m * (size_t)Nq + (size_t)gr] = mg_f2bf(acc * gsq);
    } else if (gr < Nq + Nk) {
        if (yk) yk[(size_t)m * (size_t)Nk + (size_t)(gr - Nq)] = mg_f2bf(acc * gsk);
    } else if (gr < Nq + Nk + Nv) {
        if (yv) yv[(size_t)m * (size_t)Nv + (size_t)(gr - Nq - Nk)] = mg_f2bf(acc * gsv);
    } else {
        if (yg) yg[(size_t)m * (size_t)Ng + (size_t)(gr - Nq - Nk - Nv)] = mg_f2bf(acc * gsg);
    }
}

template <bool IS_SPLITK>
__global__ void mg_nvfp4_gate_up_swiglu_mfma_cdna_impl_kernel(
    const __hip_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ wg_fp4, const uint8_t* __restrict__ wg_sc, float gsg,
    const uint8_t* __restrict__ wu_fp4, const uint8_t* __restrict__ wu_sc, float gsu,
    __hip_bfloat16* __restrict__ out,
    float* __restrict__ partial,
    int M,
    int inter,
    int K,
    int num_splits) {
#if MG_IS_CDNA_MFMA
    const int tid = threadIdx.x;
    const int wid = tid >> 6;
    const int lane = tid & 63;
    const int n_local = lane & 15;
    const int k_grp = lane >> 4;
    const int blk_n = blockIdx.x * 64;
    const int n_tile = blk_n + wid * 16;
    const int split_id = IS_SPLITK ? (int)blockIdx.y : 0;

    int k_begin = 0;
    int k_end = K;
    if constexpr (IS_SPLITK) {
        const int total_pairs = K >> 5;
        const int pairs_per_split = (total_pairs + num_splits - 1) / num_splits;
        const int p_begin = split_id * pairs_per_split;
        const int p_end = (p_begin + pairs_per_split < total_pairs) ? (p_begin + pairs_per_split) : total_pairs;
        k_begin = p_begin << 5;
        k_end = p_end << 5;
    }

    alignas(16) __shared__ short sh_x[16][136];
    alignas(16) __shared__ uint8_t sh_wg[64][64];
    alignas(16) __shared__ uint8_t sh_sg[64][8];
    alignas(16) __shared__ uint8_t sh_wu[64][64];
    alignas(16) __shared__ uint8_t sh_su[64][8];

    if (M < 16) {
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
        for (int i = tid; i < (16 - M) * 16; i += 256) {
            const int m = M + (i >> 4);
            const int v = i & 15;
            *reinterpret_cast<uint4*>(&sh_x[m][v * 8]) = z;
        }
    }

    mg_f32x4_t g_acc = {0.0f, 0.0f, 0.0f, 0.0f};
    mg_f32x4_t u_acc = {0.0f, 0.0f, 0.0f, 0.0f};
    const int row_in_blk = wid * 16 + n_local;
    const bool row_valid = (n_tile + n_local < inter);
    const size_t w_stride = (size_t)(K >> 1);
    const size_t sc_stride = (size_t)(K >> 4);
    const int wr_idx = tid >> 2;
    const int wv_idx = tid & 3;
    const int g_row_w = blk_n + wr_idx;
    const int g_row_s = blk_n + tid;

    for (int k0 = k_begin; k0 < k_end; k0 += 128) {
        const int tile_k = (k0 + 128 <= k_end) ? 128 : (k_end - k0);
        const int n_u4_x = tile_k >> 3;
        for (int i = tid; i < M * n_u4_x; i += 256) {
            const int m = i / n_u4_x;
            const int v = i - m * n_u4_x;
            *reinterpret_cast<uint4*>(&sh_x[m][v * 8]) =
                *reinterpret_cast<const uint4*>(x + (size_t)m * (size_t)K + (size_t)k0 + (size_t)v * 8u);
        }
        const int n_u4_w = tile_k >> 5;
        if (wv_idx < n_u4_w && g_row_w < inter) {
            const size_t woff = (size_t)g_row_w * w_stride + (size_t)(k0 >> 1) + (size_t)wv_idx * 16u;
            *reinterpret_cast<mg_u32x4_t*>(&sh_wg[wr_idx][wv_idx * 16]) = mg_w_load_u4(wg_fp4 + woff);
            *reinterpret_cast<mg_u32x4_t*>(&sh_wu[wr_idx][wv_idx * 16]) = mg_w_load_u4(wu_fp4 + woff);
        }
        if (tid < 64 && g_row_s < inter) {
            const size_t soff = (size_t)g_row_s * sc_stride + (size_t)(k0 >> 4);
            const int n_u16_s = tile_k >> 5;
            for (int si = 0; si < n_u16_s; ++si) {
                *reinterpret_cast<uint16_t*>(&sh_sg[tid][si * 2]) = mg_w_load_u16(wg_sc + soff + si * 2);
                *reinterpret_cast<uint16_t*>(&sh_su[tid][si * 2]) = mg_w_load_u16(wu_sc + soff + si * 2);
            }
        }
        __syncthreads();

        if (tile_k == 128) {
            #pragma unroll
            for (int kb = 0; kb < 8; ++kb) {
                mg_bf16x4_t wg_reg = {0, 0, 0, 0};
                mg_bf16x4_t wu_reg = {0, 0, 0, 0};
                if (row_valid) {
                    const uint16_t wg16 = *reinterpret_cast<const uint16_t*>(&sh_wg[row_in_blk][kb * 8 + k_grp * 2]);
                    const uint16_t wu16 = *reinterpret_cast<const uint16_t*>(&sh_wu[row_in_blk][kb * 8 + k_grp * 2]);
                    wg_reg = mg_unpack4_e2m1_scaled_bf16(wg16, mg_e4m3(sh_sg[row_in_blk][kb]));
                    wu_reg = mg_unpack4_e2m1_scaled_bf16(wu16, mg_e4m3(sh_su[row_in_blk][kb]));
                }
                const uint2 xv = *reinterpret_cast<const uint2*>(&sh_x[n_local][kb * 16 + k_grp * 4]);
                const mg_bf16x4_t x_reg = *reinterpret_cast<const mg_bf16x4_t*>(&xv);
                g_acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(wg_reg, x_reg, g_acc, 0, 0, 0);
                u_acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(wu_reg, x_reg, u_acc, 0, 0, 0);
            }
        } else {
            const int tile_blks = tile_k >> 4;
            for (int kb = 0; kb < tile_blks; ++kb) {
                mg_bf16x4_t wg_reg = {0, 0, 0, 0};
                mg_bf16x4_t wu_reg = {0, 0, 0, 0};
                if (row_valid) {
                    const uint16_t wg16 = *reinterpret_cast<const uint16_t*>(&sh_wg[row_in_blk][kb * 8 + k_grp * 2]);
                    const uint16_t wu16 = *reinterpret_cast<const uint16_t*>(&sh_wu[row_in_blk][kb * 8 + k_grp * 2]);
                    wg_reg = mg_unpack4_e2m1_scaled_bf16(wg16, mg_e4m3(sh_sg[row_in_blk][kb]));
                    wu_reg = mg_unpack4_e2m1_scaled_bf16(wu16, mg_e4m3(sh_su[row_in_blk][kb]));
                }
                const uint2 xv = *reinterpret_cast<const uint2*>(&sh_x[n_local][kb * 16 + k_grp * 4]);
                const mg_bf16x4_t x_reg = *reinterpret_cast<const mg_bf16x4_t*>(&xv);
                g_acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(wg_reg, x_reg, g_acc, 0, 0, 0);
                u_acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(wu_reg, x_reg, u_acc, 0, 0, 0);
            }
        }
        __syncthreads();
    }

    if (n_local < M) {
        const int n0 = n_tile + k_grp * 4;
        if constexpr (IS_SPLITK) {
            const size_t total = (size_t)M * (size_t)inter;
            const size_t g_base = ((size_t)split_id * (size_t)M + (size_t)n_local) * (size_t)inter;
            const size_t u_base = (size_t)num_splits * total + g_base;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (n0 + i < inter) {
                    partial[g_base + (size_t)(n0 + i)] = g_acc[i];
                    partial[u_base + (size_t)(n0 + i)] = u_acc[i];
                }
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (n0 + i < inter) {
                    const float gv = g_acc[i] * gsg;
                    const float uv = u_acc[i] * gsu;
                    out[(size_t)n_local * (size_t)inter + (size_t)(n0 + i)] = mg_f2bf((gv / (1.0f + expf(-gv))) * uv);
                }
            }
        }
    }
#else
    (void)x; (void)wg_fp4; (void)wg_sc; (void)gsg;
    (void)wu_fp4; (void)wu_sc; (void)gsu; (void)out;
    (void)partial; (void)M; (void)inter; (void)K; (void)num_splits;
#endif
}

__global__ void mg_mfma_splitk_reduce_swiglu_bf16_kernel(
    const float* __restrict__ partial,
    float gsg,
    float gsu,
    __hip_bfloat16* __restrict__ out,
    int M,
    int inter,
    int num_splits) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = M * inter;
    if (idx >= total) return;
    const size_t u_off = (size_t)num_splits * (size_t)total;
    float g_acc = 0.0f;
    float u_acc = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        const size_t off = (size_t)s * (size_t)total + (size_t)idx;
        g_acc += partial[off];
        u_acc += partial[u_off + off];
    }
    const float gv = g_acc * gsg;
    const float uv = u_acc * gsu;
    out[idx] = mg_f2bf((gv / (1.0f + expf(-gv))) * uv);
}

__device__ __forceinline__ mg_u32x4_t mg_mfma_load_u4(const uint8_t* ptr) {
#if defined(__gfx950__)
    return mg_nt_load_u4(ptr);
#else
    return mg_w_load_u4(ptr);
#endif
}

template <int MTILES, bool IS_SPLITK>
__global__ __launch_bounds__(256)
void mg_nvfp4_gemm_gfx950_mfma32_kernel(
    const __hip_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_fp4,
    const uint8_t* __restrict__ w_sc,
    float global_scale,
    __hip_bfloat16* __restrict__ y,
    float* __restrict__ partial,
    int M,
    int N,
    int K,
    int num_splits) {
#if defined(__gfx950__) || MG_IS_CDNA_MFMA
#if defined(__gfx950__)
    constexpr int KTILE = (MTILES <= 2) ? 256 : 128;
#else
    constexpr int KTILE = 128;
#endif
    constexpr int WBYTES = KTILE >> 1;
    constexpr int NWU4 = KTILE >> 5;
    constexpr int NK32 = KTILE >> 5;
    const int tid = threadIdx.x;
    const int wid = tid >> 6;
    const int lane = tid & 63;
    const int n_local = lane & 15;
    const int k_grp = lane >> 4;
    const int blk_n = blockIdx.x * 64;
    const int n_tile = blk_n + wid * 16;
    const int split_id = IS_SPLITK ? (int)blockIdx.y : 0;

    int k_begin = 0;
    int k_end = K;
    if constexpr (IS_SPLITK) {
        const int total_tiles = (K + KTILE - 1) / KTILE;
        const int tiles_per_split = (total_tiles + num_splits - 1) / num_splits;
        k_begin = split_id * tiles_per_split * KTILE;
        k_end = (k_begin + tiles_per_split * KTILE < K) ? (k_begin + tiles_per_split * KTILE) : K;
    }

    alignas(16) __shared__ uint8_t sh_w[64][WBYTES];
    alignas(16) __shared__ uint8_t sh_sc[64][128];
    alignas(16) __shared__ short sh_x[MTILES * 16][KTILE + 8];

    if (M < MTILES * 16) {
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
        const int n_u4_row = KTILE >> 3;
        for (int i = tid; i < (MTILES * 16 - M) * n_u4_row; i += 256) {
            const int m = M + (i / n_u4_row);
            const int v = i - (m - M) * n_u4_row;
            *reinterpret_cast<uint4*>(&sh_x[m][v * 8]) = z;
        }
    }

    mg_f32x4_t acc[MTILES];
    #pragma unroll
    for (int mt = 0; mt < MTILES; ++mt) acc[mt] = {0.0f, 0.0f, 0.0f, 0.0f};

    const int row_in_blk = wid * 16 + n_local;
    const bool row_valid = (n_tile + n_local < N);
    const size_t w_stride = (size_t)(K >> 1);
    const size_t sc_stride = (size_t)(K >> 4);
    const int r_half = tid >> 3;
    const int v8 = tid & 7;
    const int sw_col_sc = (v8 ^ (r_half & 7)) * 16;

    for (int k_sup = k_begin; k_sup < k_end; k_sup += 2048) {
        const int sup_k = (k_sup + 2048 <= k_end) ? 2048 : (k_end - k_sup);
        const int n_u4_sc = sup_k >> 8;
        if (v8 < n_u4_sc) {
            if (blk_n + r_half < N) {
                *reinterpret_cast<mg_u32x4_t*>(&sh_sc[r_half][sw_col_sc]) =
                    mg_mfma_load_u4(w_sc + (size_t)(blk_n + r_half) * sc_stride + (size_t)(k_sup >> 4) + (size_t)v8 * 16u);
            }
            if (blk_n + r_half + 32 < N) {
                *reinterpret_cast<mg_u32x4_t*>(&sh_sc[r_half + 32][sw_col_sc]) =
                    mg_mfma_load_u4(w_sc + (size_t)(blk_n + r_half + 32) * sc_stride + (size_t)(k_sup >> 4) + (size_t)v8 * 16u);
            }
        }
        const int rem_sc = (sup_k >> 4) - (n_u4_sc << 4);
        if (rem_sc > 0 && tid < 64 && blk_n + tid < N) {
            const uint8_t* sp = w_sc + (size_t)(blk_n + tid) * sc_stride + (size_t)(k_sup >> 4) + (size_t)(n_u4_sc << 4);
            for (int b = 0; b < rem_sc; ++b) {
                const int c = (n_u4_sc << 4) + b;
                sh_sc[tid][((c >> 4) ^ (tid & 7)) * 16 + (c & 15)] = sp[b];
            }
        }

        for (int k_off = 0; k_off < sup_k; k_off += KTILE) {
            const int k0 = k_sup + k_off;
            const int tile_k = (k_off + KTILE <= sup_k) ? KTILE : (sup_k - k_off);
            const int n_u4_x = tile_k >> 3;
            for (int i = tid; i < M * n_u4_x; i += 256) {
                const int m = i / n_u4_x;
                const int v = i - m * n_u4_x;
                *reinterpret_cast<uint4*>(&sh_x[m][v * 8]) =
                    *reinterpret_cast<const uint4*>(x + (size_t)m * (size_t)K + (size_t)k0 + (size_t)v * 8u);
            }
            const int n_u4_w = tile_k >> 5;
            if constexpr (NWU4 == 8) {
                if (v8 < n_u4_w) {
                    if (blk_n + r_half < N) {
                        *reinterpret_cast<mg_u32x4_t*>(&sh_w[r_half][sw_col_sc]) =
                            mg_mfma_load_u4(w_fp4 + (size_t)(blk_n + r_half) * w_stride + (size_t)(k0 >> 1) + (size_t)v8 * 16u);
                    }
                    if (blk_n + r_half + 32 < N) {
                        *reinterpret_cast<mg_u32x4_t*>(&sh_w[r_half + 32][sw_col_sc]) =
                            mg_mfma_load_u4(w_fp4 + (size_t)(blk_n + r_half + 32) * w_stride + (size_t)(k0 >> 1) + (size_t)v8 * 16u);
                    }
                }
            } else {
                const int wr = tid >> 2;
                const int wv = tid & 3;
                if (wv < n_u4_w && blk_n + wr < N) {
                    const int sw = (wv ^ (wr & 3)) * 16;
                    *reinterpret_cast<mg_u32x4_t*>(&sh_w[wr][sw]) =
                        mg_mfma_load_u4(w_fp4 + (size_t)(blk_n + wr) * w_stride + (size_t)(k0 >> 1) + (size_t)wv * 16u);
                }
            }
            __syncthreads();

            const int sc_base = k_off >> 4;
            const int n_k32 = tile_k >> 5;
            #pragma unroll
            for (int ks = 0; ks < NK32; ++ks) {
                if (ks >= n_k32) break;
                const int w_chunk = (NWU4 == 8) ? (ks ^ (row_in_blk & 7)) : (ks ^ (row_in_blk & 3));
#if defined(__gfx950__)
                mg_s16x8_gfx950_t w_reg = {0, 0, 0, 0, 0, 0, 0, 0};
                if (row_valid) {
                    const uint32_t w32 = *reinterpret_cast<const uint32_t*>(&sh_w[row_in_blk][w_chunk * 16 + k_grp * 4]);
                    const int sc_idx = sc_base + ks * 2 + (k_grp >> 1);
                    const uint8_t sb = sh_sc[row_in_blk][((sc_idx >> 4) ^ (row_in_blk & 7)) * 16 + (sc_idx & 15)];
                    const float sc = mg_e4m3_gfx950(sb);
                    w_reg = mg_unpack8_e2m1_bf16x8_gfx950(w32, sc);
                }
                #pragma unroll
                for (int mt = 0; mt < MTILES; ++mt) {
                    const uint4 xv = *reinterpret_cast<const uint4*>(&sh_x[mt * 16 + n_local][ks * 32 + k_grp * 8]);
                    const mg_s16x8_gfx950_t x_reg = __builtin_bit_cast(mg_s16x8_gfx950_t, xv);
                    acc[mt] = __builtin_amdgcn_mfma_f32_16x16x32_bf16(w_reg, x_reg, acc[mt], 0, 0, 0);
                }
#else
                mg_bf16x4_t w_reg0 = {0, 0, 0, 0};
                mg_bf16x4_t w_reg1 = {0, 0, 0, 0};
                if (row_valid) {
                    const int sc_idx0 = sc_base + ks * 2;
                    const int sc_idx1 = sc_idx0 + 1;
                    const uint8_t sb0 = sh_sc[row_in_blk][((sc_idx0 >> 4) ^ (row_in_blk & 7)) * 16 + (sc_idx0 & 15)];
                    const uint8_t sb1 = sh_sc[row_in_blk][((sc_idx1 >> 4) ^ (row_in_blk & 7)) * 16 + (sc_idx1 & 15)];
                    const uint16_t w16_0 = *reinterpret_cast<const uint16_t*>(&sh_w[row_in_blk][w_chunk * 16 + k_grp * 2]);
                    const uint16_t w16_1 = *reinterpret_cast<const uint16_t*>(&sh_w[row_in_blk][w_chunk * 16 + 8 + k_grp * 2]);
                    w_reg0 = mg_unpack4_e2m1_scaled_bf16(w16_0, mg_e4m3(sb0));
                    w_reg1 = mg_unpack4_e2m1_scaled_bf16(w16_1, mg_e4m3(sb1));
                }
                #pragma unroll
                for (int mt = 0; mt < MTILES; ++mt) {
                    const uint2 xv0 = *reinterpret_cast<const uint2*>(&sh_x[mt * 16 + n_local][ks * 32 + k_grp * 4]);
                    const uint2 xv1 = *reinterpret_cast<const uint2*>(&sh_x[mt * 16 + n_local][ks * 32 + 16 + k_grp * 4]);
                    acc[mt] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(w_reg0, *reinterpret_cast<const mg_bf16x4_t*>(&xv0), acc[mt], 0, 0, 0);
                    acc[mt] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(w_reg1, *reinterpret_cast<const mg_bf16x4_t*>(&xv1), acc[mt], 0, 0, 0);
                }
#endif
            }
            __syncthreads();
        }
    }

    const int n0 = n_tile + k_grp * 4;
    #pragma unroll
    for (int mt = 0; mt < MTILES; ++mt) {
        const int m = mt * 16 + n_local;
        if (m < M) {
            if constexpr (IS_SPLITK) {
                const size_t base = ((size_t)split_id * (size_t)M + (size_t)m) * (size_t)N;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if (n0 + i < N) partial[base + (size_t)(n0 + i)] = acc[mt][i];
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if (n0 + i < N) y[(size_t)m * (size_t)N + (size_t)(n0 + i)] = mg_f2bf(acc[mt][i] * global_scale);
                }
            }
        }
    }
#else
    (void)x; (void)w_fp4; (void)w_sc; (void)global_scale; (void)y;
    (void)partial; (void)M; (void)N; (void)K; (void)num_splits;
#endif
}

template <int MTILES, bool IS_SPLITK>
__global__ __launch_bounds__(256)
void mg_nvfp4_qkvg_gfx950_mfma32_kernel(
    const __hip_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ wq_fp4, const uint8_t* __restrict__ wq_sc, float gsq, int Nq, __hip_bfloat16* __restrict__ yq,
    const uint8_t* __restrict__ wk_fp4, const uint8_t* __restrict__ wk_sc, float gsk, int Nk, __hip_bfloat16* __restrict__ yk,
    const uint8_t* __restrict__ wv_fp4, const uint8_t* __restrict__ wv_sc, float gsv, int Nv, __hip_bfloat16* __restrict__ yv,
    const uint8_t* __restrict__ wg_fp4, const uint8_t* __restrict__ wg_sc, float gsg, int Ng, __hip_bfloat16* __restrict__ yg,
    float* __restrict__ partial,
    int M,
    int K,
    int num_splits) {
#if defined(__gfx950__) || MG_IS_CDNA_MFMA
#if defined(__gfx950__)
    constexpr int KTILE = (MTILES <= 2) ? 256 : 128;
#else
    constexpr int KTILE = 128;
#endif
    constexpr int WBYTES = KTILE >> 1;
    constexpr int NWU4 = KTILE >> 5;
    constexpr int NK32 = KTILE >> 5;
    const int tid = threadIdx.x;
    const int wid = tid >> 6;
    const int lane = tid & 63;
    const int n_local = lane & 15;
    const int k_grp = lane >> 4;
    const int blk_n = blockIdx.x * 64;
    const int n_tile = blk_n + wid * 16;
    const int total_N = Nq + Nk + Nv + Ng;
    const int split_id = IS_SPLITK ? (int)blockIdx.y : 0;

    int k_begin = 0;
    int k_end = K;
    if constexpr (IS_SPLITK) {
        const int total_tiles = (K + KTILE - 1) / KTILE;
        const int tiles_per_split = (total_tiles + num_splits - 1) / num_splits;
        k_begin = split_id * tiles_per_split * KTILE;
        k_end = (k_begin + tiles_per_split * KTILE < K) ? (k_begin + tiles_per_split * KTILE) : K;
    }

    auto resolve = [&](int gr, const uint8_t*& wf, const uint8_t*& ws, float& gs, __hip_bfloat16*& yd, int& lr, int& lN) {
        if (gr >= total_N) {
            wf = nullptr; ws = nullptr; gs = 0.0f; yd = nullptr; lr = 0; lN = 0;
            return;
        }
        if (gr < Nq) {
            wf = wq_fp4; ws = wq_sc; gs = gsq; yd = yq; lr = gr; lN = Nq;
        } else if (gr < Nq + Nk) {
            wf = wk_fp4; ws = wk_sc; gs = gsk; yd = yk; lr = gr - Nq; lN = Nk;
        } else if (gr < Nq + Nk + Nv) {
            wf = wv_fp4; ws = wv_sc; gs = gsv; yd = yv; lr = gr - Nq - Nk; lN = Nv;
        } else {
            wf = wg_fp4; ws = wg_sc; gs = gsg; yd = yg; lr = gr - Nq - Nk - Nv; lN = Ng;
        }
    };

    alignas(16) __shared__ uint8_t sh_w[64][WBYTES];
    alignas(16) __shared__ uint8_t sh_sc[64][128];
    alignas(16) __shared__ short sh_x[MTILES * 16][KTILE + 8];

    if (M < MTILES * 16) {
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
        const int n_u4_row = KTILE >> 3;
        for (int i = tid; i < (MTILES * 16 - M) * n_u4_row; i += 256) {
            const int m = M + (i / n_u4_row);
            const int v = i - (m - M) * n_u4_row;
            *reinterpret_cast<uint4*>(&sh_x[m][v * 8]) = z;
        }
    }

    const size_t w_stride = (size_t)(K >> 1);
    const size_t sc_stride = (size_t)(K >> 4);
    const int r_half = tid >> 3;
    const int v8 = tid & 7;
    const int sw_col_sc = (v8 ^ (r_half & 7)) * 16;

    auto row_ptrs = [&](int gr, const uint8_t*& wr, const uint8_t*& sr) {
        const uint8_t *wf, *ws;
        float gs;
        __hip_bfloat16* yd;
        int lr, lN;
        resolve(gr, wf, ws, gs, yd, lr, lN);
        wr = wf ? (wf + (size_t)lr * w_stride) : nullptr;
        sr = ws ? (ws + (size_t)lr * sc_stride) : nullptr;
    };

    const uint8_t *wr_a = nullptr, *sr_a = nullptr, *wr_b = nullptr, *sr_b = nullptr;
    row_ptrs(blk_n + r_half, wr_a, sr_a);
    row_ptrs(blk_n + r_half + 32, wr_b, sr_b);

    const uint8_t *wr_128 = nullptr, *sr_128_unused = nullptr;
    if constexpr (NWU4 != 8) {
        row_ptrs(blk_n + (tid >> 2), wr_128, sr_128_unused);
    }
    const uint8_t *sr_tail = nullptr, *wr_tail_unused = nullptr;
    if (tid < 64) {
        row_ptrs(blk_n + tid, wr_tail_unused, sr_tail);
    }

    mg_f32x4_t acc[MTILES];
    #pragma unroll
    for (int mt = 0; mt < MTILES; ++mt) acc[mt] = {0.0f, 0.0f, 0.0f, 0.0f};

    const int row_in_blk = wid * 16 + n_local;
    const bool row_valid = (n_tile + n_local < total_N);

    for (int k_sup = k_begin; k_sup < k_end; k_sup += 2048) {
        const int sup_k = (k_sup + 2048 <= k_end) ? 2048 : (k_end - k_sup);
        const int n_u4_sc = sup_k >> 8;
        if (v8 < n_u4_sc) {
            if (sr_a) {
                *reinterpret_cast<mg_u32x4_t*>(&sh_sc[r_half][sw_col_sc]) =
                    mg_mfma_load_u4(sr_a + (size_t)(k_sup >> 4) + (size_t)v8 * 16u);
            }
            if (sr_b) {
                *reinterpret_cast<mg_u32x4_t*>(&sh_sc[r_half + 32][sw_col_sc]) =
                    mg_mfma_load_u4(sr_b + (size_t)(k_sup >> 4) + (size_t)v8 * 16u);
            }
        }
        const int rem_sc = (sup_k >> 4) - (n_u4_sc << 4);
        if (rem_sc > 0 && tid < 64 && sr_tail) {
            const uint8_t* sp = sr_tail + (size_t)(k_sup >> 4) + (size_t)(n_u4_sc << 4);
            for (int b = 0; b < rem_sc; ++b) {
                const int c = (n_u4_sc << 4) + b;
                sh_sc[tid][((c >> 4) ^ (tid & 7)) * 16 + (c & 15)] = sp[b];
            }
        }

        for (int k_off = 0; k_off < sup_k; k_off += KTILE) {
            const int k0 = k_sup + k_off;
            const int tile_k = (k_off + KTILE <= sup_k) ? KTILE : (sup_k - k_off);
            const int n_u4_x = tile_k >> 3;
            for (int i = tid; i < M * n_u4_x; i += 256) {
                const int m = i / n_u4_x;
                const int v = i - m * n_u4_x;
                *reinterpret_cast<uint4*>(&sh_x[m][v * 8]) =
                    *reinterpret_cast<const uint4*>(x + (size_t)m * (size_t)K + (size_t)k0 + (size_t)v * 8u);
            }
            const int n_u4_w = tile_k >> 5;
            if constexpr (NWU4 == 8) {
                if (v8 < n_u4_w) {
                    if (wr_a) {
                        *reinterpret_cast<mg_u32x4_t*>(&sh_w[r_half][sw_col_sc]) =
                            mg_mfma_load_u4(wr_a + (size_t)(k0 >> 1) + (size_t)v8 * 16u);
                    }
                    if (wr_b) {
                        *reinterpret_cast<mg_u32x4_t*>(&sh_w[r_half + 32][sw_col_sc]) =
                            mg_mfma_load_u4(wr_b + (size_t)(k0 >> 1) + (size_t)v8 * 16u);
                    }
                }
            } else {
                const int wr = tid >> 2;
                const int wv = tid & 3;
                if (wv < n_u4_w && wr_128) {
                    const int sw = (wv ^ (wr & 3)) * 16;
                    *reinterpret_cast<mg_u32x4_t*>(&sh_w[wr][sw]) =
                        mg_mfma_load_u4(wr_128 + (size_t)(k0 >> 1) + (size_t)wv * 16u);
                }
            }
            __syncthreads();

            const int sc_base = k_off >> 4;
            const int n_k32 = tile_k >> 5;
            #pragma unroll
            for (int ks = 0; ks < NK32; ++ks) {
                if (ks >= n_k32) break;
                const int w_chunk = (NWU4 == 8) ? (ks ^ (row_in_blk & 7)) : (ks ^ (row_in_blk & 3));
#if defined(__gfx950__)
                mg_s16x8_gfx950_t w_reg = {0, 0, 0, 0, 0, 0, 0, 0};
                if (row_valid) {
                    const uint32_t w32 = *reinterpret_cast<const uint32_t*>(&sh_w[row_in_blk][w_chunk * 16 + k_grp * 4]);
                    const int sc_idx = sc_base + ks * 2 + (k_grp >> 1);
                    const uint8_t sb = sh_sc[row_in_blk][((sc_idx >> 4) ^ (row_in_blk & 7)) * 16 + (sc_idx & 15)];
                    const float sc = mg_e4m3_gfx950(sb);
                    w_reg = mg_unpack8_e2m1_bf16x8_gfx950(w32, sc);
                }
                #pragma unroll
                for (int mt = 0; mt < MTILES; ++mt) {
                    const uint4 xv = *reinterpret_cast<const uint4*>(&sh_x[mt * 16 + n_local][ks * 32 + k_grp * 8]);
                    const mg_s16x8_gfx950_t x_reg = __builtin_bit_cast(mg_s16x8_gfx950_t, xv);
                    acc[mt] = __builtin_amdgcn_mfma_f32_16x16x32_bf16(w_reg, x_reg, acc[mt], 0, 0, 0);
                }
#else
                mg_bf16x4_t w_reg0 = {0, 0, 0, 0};
                mg_bf16x4_t w_reg1 = {0, 0, 0, 0};
                if (row_valid) {
                    const int sc_idx0 = sc_base + ks * 2;
                    const int sc_idx1 = sc_idx0 + 1;
                    const uint8_t sb0 = sh_sc[row_in_blk][((sc_idx0 >> 4) ^ (row_in_blk & 7)) * 16 + (sc_idx0 & 15)];
                    const uint8_t sb1 = sh_sc[row_in_blk][((sc_idx1 >> 4) ^ (row_in_blk & 7)) * 16 + (sc_idx1 & 15)];
                    const uint16_t w16_0 = *reinterpret_cast<const uint16_t*>(&sh_w[row_in_blk][w_chunk * 16 + k_grp * 2]);
                    const uint16_t w16_1 = *reinterpret_cast<const uint16_t*>(&sh_w[row_in_blk][w_chunk * 16 + 8 + k_grp * 2]);
                    w_reg0 = mg_unpack4_e2m1_scaled_bf16(w16_0, mg_e4m3(sb0));
                    w_reg1 = mg_unpack4_e2m1_scaled_bf16(w16_1, mg_e4m3(sb1));
                }
                #pragma unroll
                for (int mt = 0; mt < MTILES; ++mt) {
                    const uint2 xv0 = *reinterpret_cast<const uint2*>(&sh_x[mt * 16 + n_local][ks * 32 + k_grp * 4]);
                    const uint2 xv1 = *reinterpret_cast<const uint2*>(&sh_x[mt * 16 + n_local][ks * 32 + 16 + k_grp * 4]);
                    acc[mt] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(w_reg0, *reinterpret_cast<const mg_bf16x4_t*>(&xv0), acc[mt], 0, 0, 0);
                    acc[mt] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(w_reg1, *reinterpret_cast<const mg_bf16x4_t*>(&xv1), acc[mt], 0, 0, 0);
                }
#endif
            }
            __syncthreads();
        }
    }

    const int n0 = n_tile + k_grp * 4;
    #pragma unroll
    for (int mt = 0; mt < MTILES; ++mt) {
        const int m = mt * 16 + n_local;
        if (m < M) {
            if constexpr (IS_SPLITK) {
                const size_t base = ((size_t)split_id * (size_t)M + (size_t)m) * (size_t)total_N;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if (n0 + i < total_N) partial[base + (size_t)(n0 + i)] = acc[mt][i];
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint8_t *wf, *ws;
                    float gs;
                    __hip_bfloat16* yd;
                    int lr, lN;
                    resolve(n0 + i, wf, ws, gs, yd, lr, lN);
                    if (yd) yd[(size_t)m * (size_t)lN + (size_t)lr] = mg_f2bf(acc[mt][i] * gs);
                }
            }
        }
    }
#else
    (void)x; (void)wq_fp4; (void)wq_sc; (void)gsq; (void)Nq; (void)yq;
    (void)wk_fp4; (void)wk_sc; (void)gsk; (void)Nk; (void)yk;
    (void)wv_fp4; (void)wv_sc; (void)gsv; (void)Nv; (void)yv;
    (void)wg_fp4; (void)wg_sc; (void)gsg; (void)Ng; (void)yg;
    (void)partial; (void)M; (void)K; (void)num_splits;
#endif
}

template <int MTILES, bool IS_SPLITK>
__global__ __launch_bounds__(256)
void mg_nvfp4_gate_up_swiglu_gfx950_mfma32_kernel(
    const __hip_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ wg_fp4, const uint8_t* __restrict__ wg_sc, float gsg,
    const uint8_t* __restrict__ wu_fp4, const uint8_t* __restrict__ wu_sc, float gsu,
    __hip_bfloat16* __restrict__ out,
    float* __restrict__ partial,
    int M,
    int inter,
    int K,
    int num_splits) {
#if defined(__gfx950__) || MG_IS_CDNA_MFMA
#if defined(__gfx950__)
    constexpr int KTILE = (MTILES == 1) ? 256 : 128;
    constexpr int KSUP = 1024;
    constexpr int SC_COLS = 64;
    constexpr int SC_MASK = 3;
#else
    constexpr int KTILE = 128;
    constexpr int KSUP = 512;
    constexpr int SC_COLS = 32;
    constexpr int SC_MASK = 1;
#endif
    constexpr int WBYTES = KTILE >> 1;
    constexpr int NWU4 = KTILE >> 5;
    constexpr int NK32 = KTILE >> 5;
    const int tid = threadIdx.x;
    const int wid = tid >> 6;
    const int lane = tid & 63;
    const int n_local = lane & 15;
    const int k_grp = lane >> 4;
    const int blk_n = blockIdx.x * 64;
    const int n_tile = blk_n + wid * 16;
    const int split_id = IS_SPLITK ? (int)blockIdx.y : 0;

    int k_begin = 0;
    int k_end = K;
    if constexpr (IS_SPLITK) {
        const int total_tiles = (K + KTILE - 1) / KTILE;
        const int tiles_per_split = (total_tiles + num_splits - 1) / num_splits;
        k_begin = split_id * tiles_per_split * KTILE;
        k_end = (k_begin + tiles_per_split * KTILE < K) ? (k_begin + tiles_per_split * KTILE) : K;
    }

    alignas(16) __shared__ uint8_t sh_wg[64][WBYTES];
    alignas(16) __shared__ uint8_t sh_wu[64][WBYTES];
    alignas(16) __shared__ uint8_t sh_sg[64][SC_COLS];
    alignas(16) __shared__ uint8_t sh_su[64][SC_COLS];
    alignas(16) __shared__ short sh_x[MTILES * 16][KTILE + 8];

    if (M < MTILES * 16) {
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
        const int n_u4_row = KTILE >> 3;
        for (int i = tid; i < (MTILES * 16 - M) * n_u4_row; i += 256) {
            const int m = M + (i / n_u4_row);
            const int v = i - (m - M) * n_u4_row;
            *reinterpret_cast<uint4*>(&sh_x[m][v * 8]) = z;
        }
    }

    mg_f32x4_t g_acc[MTILES];
    mg_f32x4_t u_acc[MTILES];
    #pragma unroll
    for (int mt = 0; mt < MTILES; ++mt) {
        g_acc[mt] = {0.0f, 0.0f, 0.0f, 0.0f};
        u_acc[mt] = {0.0f, 0.0f, 0.0f, 0.0f};
    }

    const int row_in_blk = wid * 16 + n_local;
    const bool row_valid = (n_tile + n_local < inter);
    const size_t w_stride = (size_t)(K >> 1);
    const size_t sc_stride = (size_t)(K >> 4);
    const int r_half = tid >> 3;
    const int v8 = tid & 7;
    const int sw_col_w8 = (v8 ^ (r_half & 7)) * 16;
    const int wr4 = tid >> 2;
    const int wv4 = tid & 3;
    const int sw_col_4 = (wv4 ^ (wr4 & 3)) * 16;
    const int sw_col_sc = (wv4 ^ (wr4 & SC_MASK)) * 16;

    for (int k_sup = k_begin; k_sup < k_end; k_sup += KSUP) {
        const int sup_k = (k_sup + KSUP <= k_end) ? KSUP : (k_end - k_sup);
        const int n_u4_sc = sup_k >> 8;
        if (wv4 < n_u4_sc && blk_n + wr4 < inter) {
            const size_t soff = (size_t)(blk_n + wr4) * sc_stride + (size_t)(k_sup >> 4) + (size_t)wv4 * 16u;
            *reinterpret_cast<mg_u32x4_t*>(&sh_sg[wr4][sw_col_sc]) = mg_mfma_load_u4(wg_sc + soff);
            *reinterpret_cast<mg_u32x4_t*>(&sh_su[wr4][sw_col_sc]) = mg_mfma_load_u4(wu_sc + soff);
        }
        const int rem_sc = (sup_k >> 4) - (n_u4_sc << 4);
        if (rem_sc > 0 && tid < 64 && blk_n + tid < inter) {
            const size_t soff = (size_t)(blk_n + tid) * sc_stride + (size_t)(k_sup >> 4) + (size_t)(n_u4_sc << 4);
            for (int b = 0; b < rem_sc; ++b) {
                const int c = (n_u4_sc << 4) + b;
                const int pos = ((c >> 4) ^ (tid & SC_MASK)) * 16 + (c & 15);
                sh_sg[tid][pos] = wg_sc[soff + b];
                sh_su[tid][pos] = wu_sc[soff + b];
            }
        }

        for (int k_off = 0; k_off < sup_k; k_off += KTILE) {
            const int k0 = k_sup + k_off;
            const int tile_k = (k_off + KTILE <= sup_k) ? KTILE : (sup_k - k_off);
            const int n_u4_x = tile_k >> 3;
            for (int i = tid; i < M * n_u4_x; i += 256) {
                const int m = i / n_u4_x;
                const int v = i - m * n_u4_x;
                *reinterpret_cast<uint4*>(&sh_x[m][v * 8]) =
                    *reinterpret_cast<const uint4*>(x + (size_t)m * (size_t)K + (size_t)k0 + (size_t)v * 8u);
            }
            const int n_u4_w = tile_k >> 5;
            if constexpr (NWU4 == 8) {
                if (v8 < n_u4_w) {
                    if (blk_n + r_half < inter) {
                        const size_t woff = (size_t)(blk_n + r_half) * w_stride + (size_t)(k0 >> 1) + (size_t)v8 * 16u;
                        *reinterpret_cast<mg_u32x4_t*>(&sh_wg[r_half][sw_col_w8]) = mg_mfma_load_u4(wg_fp4 + woff);
                        *reinterpret_cast<mg_u32x4_t*>(&sh_wu[r_half][sw_col_w8]) = mg_mfma_load_u4(wu_fp4 + woff);
                    }
                    if (blk_n + r_half + 32 < inter) {
                        const size_t woff = (size_t)(blk_n + r_half + 32) * w_stride + (size_t)(k0 >> 1) + (size_t)v8 * 16u;
                        *reinterpret_cast<mg_u32x4_t*>(&sh_wg[r_half + 32][sw_col_w8]) = mg_mfma_load_u4(wg_fp4 + woff);
                        *reinterpret_cast<mg_u32x4_t*>(&sh_wu[r_half + 32][sw_col_w8]) = mg_mfma_load_u4(wu_fp4 + woff);
                    }
                }
            } else {
                if (wv4 < n_u4_w && blk_n + wr4 < inter) {
                    const size_t woff = (size_t)(blk_n + wr4) * w_stride + (size_t)(k0 >> 1) + (size_t)wv4 * 16u;
                    *reinterpret_cast<mg_u32x4_t*>(&sh_wg[wr4][sw_col_4]) = mg_mfma_load_u4(wg_fp4 + woff);
                    *reinterpret_cast<mg_u32x4_t*>(&sh_wu[wr4][sw_col_4]) = mg_mfma_load_u4(wu_fp4 + woff);
                }
            }
            __syncthreads();

            const int sc_base = k_off >> 4;
            const int n_k32 = tile_k >> 5;
            #pragma unroll
            for (int ks = 0; ks < NK32; ++ks) {
                if (ks >= n_k32) break;
                const int w_chunk = (NWU4 == 8) ? (ks ^ (row_in_blk & 7)) : (ks ^ (row_in_blk & 3));
#if defined(__gfx950__)
                mg_s16x8_gfx950_t wg_reg = {0, 0, 0, 0, 0, 0, 0, 0};
                mg_s16x8_gfx950_t wu_reg = {0, 0, 0, 0, 0, 0, 0, 0};
                if (row_valid) {
                    const uint32_t wg32 = *reinterpret_cast<const uint32_t*>(&sh_wg[row_in_blk][w_chunk * 16 + k_grp * 4]);
                    const uint32_t wu32 = *reinterpret_cast<const uint32_t*>(&sh_wu[row_in_blk][w_chunk * 16 + k_grp * 4]);
                    const int sc_idx = sc_base + ks * 2 + (k_grp >> 1);
                    const int sc_pos = ((sc_idx >> 4) ^ (row_in_blk & 3)) * 16 + (sc_idx & 15);
                    const uint16_t sgu = static_cast<uint16_t>((uint32_t)sh_sg[row_in_blk][sc_pos] | ((uint32_t)sh_su[row_in_blk][sc_pos] << 8));
                    const mg_f32x2_t sc2 = mg_e4m3x2_gfx950(sgu);
                    wg_reg = mg_unpack8_e2m1_bf16x8_gfx950(wg32, sc2[0]);
                    wu_reg = mg_unpack8_e2m1_bf16x8_gfx950(wu32, sc2[1]);
                }
                #pragma unroll
                for (int mt = 0; mt < MTILES; ++mt) {
                    const uint4 xv = *reinterpret_cast<const uint4*>(&sh_x[mt * 16 + n_local][ks * 32 + k_grp * 8]);
                    const mg_s16x8_gfx950_t x_reg = __builtin_bit_cast(mg_s16x8_gfx950_t, xv);
                    g_acc[mt] = __builtin_amdgcn_mfma_f32_16x16x32_bf16(wg_reg, x_reg, g_acc[mt], 0, 0, 0);
                    u_acc[mt] = __builtin_amdgcn_mfma_f32_16x16x32_bf16(wu_reg, x_reg, u_acc[mt], 0, 0, 0);
                }
#else
                mg_bf16x4_t wg_reg0 = {0, 0, 0, 0};
                mg_bf16x4_t wu_reg0 = {0, 0, 0, 0};
                mg_bf16x4_t wg_reg1 = {0, 0, 0, 0};
                mg_bf16x4_t wu_reg1 = {0, 0, 0, 0};
                if (row_valid) {
                    const int sc_idx0 = sc_base + ks * 2;
                    const int sc_idx1 = sc_idx0 + 1;
                    const int sc_pos0 = ((sc_idx0 >> 4) ^ (row_in_blk & SC_MASK)) * 16 + (sc_idx0 & 15);
                    const int sc_pos1 = ((sc_idx1 >> 4) ^ (row_in_blk & SC_MASK)) * 16 + (sc_idx1 & 15);
                    const uint16_t wg16_0 = *reinterpret_cast<const uint16_t*>(&sh_wg[row_in_blk][w_chunk * 16 + k_grp * 2]);
                    const uint16_t wu16_0 = *reinterpret_cast<const uint16_t*>(&sh_wu[row_in_blk][w_chunk * 16 + k_grp * 2]);
                    const uint16_t wg16_1 = *reinterpret_cast<const uint16_t*>(&sh_wg[row_in_blk][w_chunk * 16 + 8 + k_grp * 2]);
                    const uint16_t wu16_1 = *reinterpret_cast<const uint16_t*>(&sh_wu[row_in_blk][w_chunk * 16 + 8 + k_grp * 2]);
                    wg_reg0 = mg_unpack4_e2m1_scaled_bf16(wg16_0, mg_e4m3(sh_sg[row_in_blk][sc_pos0]));
                    wu_reg0 = mg_unpack4_e2m1_scaled_bf16(wu16_0, mg_e4m3(sh_su[row_in_blk][sc_pos0]));
                    wg_reg1 = mg_unpack4_e2m1_scaled_bf16(wg16_1, mg_e4m3(sh_sg[row_in_blk][sc_pos1]));
                    wu_reg1 = mg_unpack4_e2m1_scaled_bf16(wu16_1, mg_e4m3(sh_su[row_in_blk][sc_pos1]));
                }
                #pragma unroll
                for (int mt = 0; mt < MTILES; ++mt) {
                    const uint2 xv0 = *reinterpret_cast<const uint2*>(&sh_x[mt * 16 + n_local][ks * 32 + k_grp * 4]);
                    const uint2 xv1 = *reinterpret_cast<const uint2*>(&sh_x[mt * 16 + n_local][ks * 32 + 16 + k_grp * 4]);
                    const mg_bf16x4_t x0 = *reinterpret_cast<const mg_bf16x4_t*>(&xv0);
                    const mg_bf16x4_t x1 = *reinterpret_cast<const mg_bf16x4_t*>(&xv1);
                    g_acc[mt] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(wg_reg0, x0, g_acc[mt], 0, 0, 0);
                    u_acc[mt] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(wu_reg0, x0, u_acc[mt], 0, 0, 0);
                    g_acc[mt] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(wg_reg1, x1, g_acc[mt], 0, 0, 0);
                    u_acc[mt] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(wu_reg1, x1, u_acc[mt], 0, 0, 0);
                }
#endif
            }
            __syncthreads();
        }
    }

    const int n0 = n_tile + k_grp * 4;
    #pragma unroll
    for (int mt = 0; mt < MTILES; ++mt) {
        const int m = mt * 16 + n_local;
        if (m < M) {
            if constexpr (IS_SPLITK) {
                const size_t total = (size_t)M * (size_t)inter;
                const size_t g_base = ((size_t)split_id * (size_t)M + (size_t)m) * (size_t)inter;
                const size_t u_base = (size_t)num_splits * total + g_base;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if (n0 + i < inter) {
                        partial[g_base + (size_t)(n0 + i)] = g_acc[mt][i];
                        partial[u_base + (size_t)(n0 + i)] = u_acc[mt][i];
                    }
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if (n0 + i < inter) {
                        const float gv = g_acc[mt][i] * gsg;
                        const float uv = u_acc[mt][i] * gsu;
                        out[(size_t)m * (size_t)inter + (size_t)(n0 + i)] = mg_f2bf((gv / (1.0f + expf(-gv))) * uv);
                    }
                }
            }
        }
    }
#else
    (void)x; (void)wg_fp4; (void)wg_sc; (void)gsg;
    (void)wu_fp4; (void)wu_sc; (void)gsu; (void)out;
    (void)partial; (void)M; (void)inter; (void)K; (void)num_splits;
#endif
}

template <int MTILES>
__global__ __launch_bounds__(256)
void mg_nvfp4_lm_head_softcap_gfx950_mfma32_kernel(
    const __hip_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_fp4,
    const uint8_t* __restrict__ w_sc,
    float global_scale,
    float output_multiplier,
    float softcap,
    float* __restrict__ logits_out,
    int M,
    int V,
    int K) {
#if defined(__gfx950__) || MG_IS_CDNA_MFMA
#if defined(__gfx950__)
    constexpr int KTILE = (MTILES <= 2) ? 256 : 128;
#else
    constexpr int KTILE = 128;
#endif
    constexpr int WBYTES = KTILE >> 1;
    constexpr int NWU4 = KTILE >> 5;
    constexpr int NK32 = KTILE >> 5;
    const int tid = threadIdx.x;
    const int wid = tid >> 6;
    const int lane = tid & 63;
    const int n_local = lane & 15;
    const int k_grp = lane >> 4;
    const int blk_n = blockIdx.x * 64;
    const int n_tile = blk_n + wid * 16;

    alignas(16) __shared__ uint8_t sh_w[64][WBYTES];
    alignas(16) __shared__ uint8_t sh_sc[64][128];
    alignas(16) __shared__ short sh_x[MTILES * 16][KTILE + 8];

    if (M < MTILES * 16) {
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
        const int n_u4_row = KTILE >> 3;
        for (int i = tid; i < (MTILES * 16 - M) * n_u4_row; i += 256) {
            const int m = M + (i / n_u4_row);
            const int v = i - (m - M) * n_u4_row;
            *reinterpret_cast<uint4*>(&sh_x[m][v * 8]) = z;
        }
    }

    mg_f32x4_t acc[MTILES];
    #pragma unroll
    for (int mt = 0; mt < MTILES; ++mt) acc[mt] = {0.0f, 0.0f, 0.0f, 0.0f};

    const int row_in_blk = wid * 16 + n_local;
    const bool row_valid = (n_tile + n_local < V);
    const size_t w_stride = (size_t)(K >> 1);
    const size_t sc_stride = (size_t)(K >> 4);
    const int r_half = tid >> 3;
    const int v8 = tid & 7;
    const int sw_col_sc = (v8 ^ (r_half & 7)) * 16;

    for (int k_sup = 0; k_sup < K; k_sup += 2048) {
        const int sup_k = (k_sup + 2048 <= K) ? 2048 : (K - k_sup);
        const int n_u4_sc = sup_k >> 8;
        if (v8 < n_u4_sc) {
            if (blk_n + r_half < V) {
                *reinterpret_cast<mg_u32x4_t*>(&sh_sc[r_half][sw_col_sc]) =
                    mg_mfma_load_u4(w_sc + (size_t)(blk_n + r_half) * sc_stride + (size_t)(k_sup >> 4) + (size_t)v8 * 16u);
            }
            if (blk_n + r_half + 32 < V) {
                *reinterpret_cast<mg_u32x4_t*>(&sh_sc[r_half + 32][sw_col_sc]) =
                    mg_mfma_load_u4(w_sc + (size_t)(blk_n + r_half + 32) * sc_stride + (size_t)(k_sup >> 4) + (size_t)v8 * 16u);
            }
        }
        const int rem_sc = (sup_k >> 4) - (n_u4_sc << 4);
        if (rem_sc > 0 && tid < 64 && blk_n + tid < V) {
            const uint8_t* sp = w_sc + (size_t)(blk_n + tid) * sc_stride + (size_t)(k_sup >> 4) + (size_t)(n_u4_sc << 4);
            for (int b = 0; b < rem_sc; ++b) {
                const int c = (n_u4_sc << 4) + b;
                sh_sc[tid][((c >> 4) ^ (tid & 7)) * 16 + (c & 15)] = sp[b];
            }
        }

        for (int k_off = 0; k_off < sup_k; k_off += KTILE) {
            const int k0 = k_sup + k_off;
            const int tile_k = (k_off + KTILE <= sup_k) ? KTILE : (sup_k - k_off);
            const int n_u4_x = tile_k >> 3;
            for (int i = tid; i < M * n_u4_x; i += 256) {
                const int m = i / n_u4_x;
                const int v = i - m * n_u4_x;
                *reinterpret_cast<uint4*>(&sh_x[m][v * 8]) =
                    *reinterpret_cast<const uint4*>(x + (size_t)m * (size_t)K + (size_t)k0 + (size_t)v * 8u);
            }
            const int n_u4_w = tile_k >> 5;
            if constexpr (NWU4 == 8) {
                if (v8 < n_u4_w) {
                    if (blk_n + r_half < V) {
                        *reinterpret_cast<mg_u32x4_t*>(&sh_w[r_half][sw_col_sc]) =
                            mg_mfma_load_u4(w_fp4 + (size_t)(blk_n + r_half) * w_stride + (size_t)(k0 >> 1) + (size_t)v8 * 16u);
                    }
                    if (blk_n + r_half + 32 < V) {
                        *reinterpret_cast<mg_u32x4_t*>(&sh_w[r_half + 32][sw_col_sc]) =
                            mg_mfma_load_u4(w_fp4 + (size_t)(blk_n + r_half + 32) * w_stride + (size_t)(k0 >> 1) + (size_t)v8 * 16u);
                    }
                }
            } else {
                const int wr = tid >> 2;
                const int wv = tid & 3;
                if (wv < n_u4_w && blk_n + wr < V) {
                    const int sw = (wv ^ (wr & 3)) * 16;
                    *reinterpret_cast<mg_u32x4_t*>(&sh_w[wr][sw]) =
                        mg_mfma_load_u4(w_fp4 + (size_t)(blk_n + wr) * w_stride + (size_t)(k0 >> 1) + (size_t)wv * 16u);
                }
            }
            __syncthreads();

            const int sc_base = k_off >> 4;
            const int n_k32 = tile_k >> 5;
            #pragma unroll
            for (int ks = 0; ks < NK32; ++ks) {
                if (ks >= n_k32) break;
                const int w_chunk = (NWU4 == 8) ? (ks ^ (row_in_blk & 7)) : (ks ^ (row_in_blk & 3));
#if defined(__gfx950__)
                mg_s16x8_gfx950_t w_reg = {0, 0, 0, 0, 0, 0, 0, 0};
                if (row_valid) {
                    const uint32_t w32 = *reinterpret_cast<const uint32_t*>(&sh_w[row_in_blk][w_chunk * 16 + k_grp * 4]);
                    const int sc_idx = sc_base + ks * 2 + (k_grp >> 1);
                    const uint8_t sb = sh_sc[row_in_blk][((sc_idx >> 4) ^ (row_in_blk & 7)) * 16 + (sc_idx & 15)];
                    const float sc = mg_e4m3_gfx950(sb);
                    w_reg = mg_unpack8_e2m1_bf16x8_gfx950(w32, sc);
                }
                #pragma unroll
                for (int mt = 0; mt < MTILES; ++mt) {
                    const uint4 xv = *reinterpret_cast<const uint4*>(&sh_x[mt * 16 + n_local][ks * 32 + k_grp * 8]);
                    const mg_s16x8_gfx950_t x_reg = __builtin_bit_cast(mg_s16x8_gfx950_t, xv);
                    acc[mt] = __builtin_amdgcn_mfma_f32_16x16x32_bf16(w_reg, x_reg, acc[mt], 0, 0, 0);
                }
#else
                mg_bf16x4_t w_reg0 = {0, 0, 0, 0};
                mg_bf16x4_t w_reg1 = {0, 0, 0, 0};
                if (row_valid) {
                    const int sc_idx0 = sc_base + ks * 2;
                    const int sc_idx1 = sc_idx0 + 1;
                    const uint8_t sb0 = sh_sc[row_in_blk][((sc_idx0 >> 4) ^ (row_in_blk & 7)) * 16 + (sc_idx0 & 15)];
                    const uint8_t sb1 = sh_sc[row_in_blk][((sc_idx1 >> 4) ^ (row_in_blk & 7)) * 16 + (sc_idx1 & 15)];
                    const uint16_t w16_0 = *reinterpret_cast<const uint16_t*>(&sh_w[row_in_blk][w_chunk * 16 + k_grp * 2]);
                    const uint16_t w16_1 = *reinterpret_cast<const uint16_t*>(&sh_w[row_in_blk][w_chunk * 16 + 8 + k_grp * 2]);
                    w_reg0 = mg_unpack4_e2m1_scaled_bf16(w16_0, mg_e4m3(sb0));
                    w_reg1 = mg_unpack4_e2m1_scaled_bf16(w16_1, mg_e4m3(sb1));
                }
                #pragma unroll
                for (int mt = 0; mt < MTILES; ++mt) {
                    const uint2 xv0 = *reinterpret_cast<const uint2*>(&sh_x[mt * 16 + n_local][ks * 32 + k_grp * 4]);
                    const uint2 xv1 = *reinterpret_cast<const uint2*>(&sh_x[mt * 16 + n_local][ks * 32 + 16 + k_grp * 4]);
                    acc[mt] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(w_reg0, *reinterpret_cast<const mg_bf16x4_t*>(&xv0), acc[mt], 0, 0, 0);
                    acc[mt] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(w_reg1, *reinterpret_cast<const mg_bf16x4_t*>(&xv1), acc[mt], 0, 0, 0);
                }
#endif
            }
            __syncthreads();
        }
    }

    const int n0 = n_tile + k_grp * 4;
    const float eff_scale = global_scale * output_multiplier;
    #pragma unroll
    for (int mt = 0; mt < MTILES; ++mt) {
        const int m = mt * 16 + n_local;
        if (m < M) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (n0 + i < V) {
                    float val = acc[mt][i] * eff_scale;
                    if (softcap > 0.0f) val = softcap * tanhf(val / softcap);
                    logits_out[(size_t)m * (size_t)V + (size_t)(n0 + i)] = val;
                }
            }
        }
    }
#else
    (void)x; (void)w_fp4; (void)w_sc; (void)global_scale; (void)output_multiplier;
    (void)softcap; (void)logits_out; (void)M; (void)V; (void)K;
#endif
}

__global__ void mg_nvfp4_lm_head_softcap_mfma_cdna_kernel(
    const __hip_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_fp4,
    const uint8_t* __restrict__ w_sc,
    float global_scale,
    float output_multiplier,
    float softcap,
    float* __restrict__ logits_out,
    int M,
    int V,
    int K) {
#if MG_IS_CDNA_MFMA
    const int tid = threadIdx.x;
    const int wid = tid >> 6;
    const int lane = tid & 63;
    const int n_local = lane & 15;
    const int k_grp = lane >> 4;
    const int blk_n = blockIdx.x * 64;
    const int n_tile = blk_n + wid * 16;

    alignas(16) __shared__ short sh_x[16][136];
    alignas(16) __shared__ uint8_t sh_w[64][64];
    alignas(16) __shared__ uint8_t sh_sc[64][8];

    if (M < 16) {
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
        for (int i = tid; i < (16 - M) * 16; i += 256) {
            const int m = M + (i >> 4);
            const int v = i & 15;
            *reinterpret_cast<uint4*>(&sh_x[m][v * 8]) = z;
        }
    }

    mg_f32x4_t acc = {0.0f, 0.0f, 0.0f, 0.0f};
    const int row_in_blk = wid * 16 + n_local;
    const bool row_valid = (n_tile + n_local < V);
    const size_t w_stride = (size_t)(K >> 1);
    const size_t sc_stride = (size_t)(K >> 4);
    const int wr_idx = tid >> 2;
    const int wv_idx = tid & 3;
    const int g_row_w = blk_n + wr_idx;
    const int g_row_s = blk_n + tid;

    for (int k0 = 0; k0 < K; k0 += 128) {
        const int tile_k = (k0 + 128 <= K) ? 128 : (K - k0);
        const int n_u4_x = tile_k >> 3;
        for (int i = tid; i < M * n_u4_x; i += 256) {
            const int m = i / n_u4_x;
            const int v = i - m * n_u4_x;
            *reinterpret_cast<uint4*>(&sh_x[m][v * 8]) =
                *reinterpret_cast<const uint4*>(x + (size_t)m * (size_t)K + (size_t)k0 + (size_t)v * 8u);
        }
        const int n_u4_w = tile_k >> 5;
        if (wv_idx < n_u4_w && g_row_w < V) {
            *reinterpret_cast<mg_u32x4_t*>(&sh_w[wr_idx][wv_idx * 16]) =
                mg_w_load_u4(w_fp4 + (size_t)g_row_w * w_stride + (size_t)(k0 >> 1) + (size_t)wv_idx * 16u);
        }
        if (tid < 64 && g_row_s < V) {
            const uint8_t* sp = w_sc + (size_t)g_row_s * sc_stride + (size_t)(k0 >> 4);
            const int n_u16_s = tile_k >> 5;
            for (int si = 0; si < n_u16_s; ++si) {
                *reinterpret_cast<uint16_t*>(&sh_sc[tid][si * 2]) = mg_w_load_u16(sp + si * 2);
            }
        }
        __syncthreads();

        if (tile_k == 128) {
            #pragma unroll
            for (int kb = 0; kb < 8; ++kb) {
                mg_bf16x4_t w_reg = {0, 0, 0, 0};
                if (row_valid) {
                    const uint16_t w16 = *reinterpret_cast<const uint16_t*>(&sh_w[row_in_blk][kb * 8 + k_grp * 2]);
                    w_reg = mg_unpack4_e2m1_scaled_bf16(w16, mg_e4m3(sh_sc[row_in_blk][kb]));
                }
                const uint2 xv = *reinterpret_cast<const uint2*>(&sh_x[n_local][kb * 16 + k_grp * 4]);
                const mg_bf16x4_t x_reg = *reinterpret_cast<const mg_bf16x4_t*>(&xv);
                acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(w_reg, x_reg, acc, 0, 0, 0);
            }
        } else {
            const int tile_blks = tile_k >> 4;
            for (int kb = 0; kb < tile_blks; ++kb) {
                mg_bf16x4_t w_reg = {0, 0, 0, 0};
                if (row_valid) {
                    const uint16_t w16 = *reinterpret_cast<const uint16_t*>(&sh_w[row_in_blk][kb * 8 + k_grp * 2]);
                    w_reg = mg_unpack4_e2m1_scaled_bf16(w16, mg_e4m3(sh_sc[row_in_blk][kb]));
                }
                const uint2 xv = *reinterpret_cast<const uint2*>(&sh_x[n_local][kb * 16 + k_grp * 4]);
                const mg_bf16x4_t x_reg = *reinterpret_cast<const mg_bf16x4_t*>(&xv);
                acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(w_reg, x_reg, acc, 0, 0, 0);
            }
        }
        __syncthreads();
    }

    if (n_local < M) {
        const int n0 = n_tile + k_grp * 4;
        const float eff_scale = global_scale * output_multiplier;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (n0 + i < V) {
                float val = acc[i] * eff_scale;
                if (softcap > 0.0f) {
                    val = softcap * tanhf(val / softcap);
                }
                logits_out[(size_t)n_local * (size_t)V + (size_t)(n0 + i)] = val;
            }
        }
    }
#else
    (void)x; (void)w_fp4; (void)w_sc; (void)global_scale; (void)output_multiplier;
    (void)softcap; (void)logits_out; (void)M; (void)V; (void)K;
#endif
}

__global__ void mg_attn_gated_prefill_tiled_kernel(
    const __hip_bfloat16* __restrict__ q,
    const __hip_bfloat16* __restrict__ gate,
    const __hip_bfloat16* __restrict__ k_cache,
    const __hip_bfloat16* __restrict__ v_cache,
    __hip_bfloat16* __restrict__ out,
    int start_pos,
    int T,
    int Hq,
    int Hkv,
    int kv_cap,
    int sliding_window,
    int q_stride,
    int gate_stride) {
    constexpr int HD = 128;
    constexpr int BK = 16;
    const int nwarps = blockDim.x / warpSize;
    const int wid = threadIdx.x / warpSize;
    const int lane = threadIdx.x & (warpSize - 1);
    const int h = blockIdx.x;
    const int q_base = blockIdx.y * nwarps;
    const int t = q_base + wid;
    const int kv_head = h / (Hq / Hkv);
    const float scale = rsqrtf((float)HD);
    const size_t eff_q_stride = (q_stride > 0) ? (size_t)q_stride : ((size_t)Hq * (size_t)HD);
    const size_t eff_gate_stride = (gate_stride > 0) ? (size_t)gate_stride : ((size_t)Hq * (size_t)HD);

    __shared__ __hip_bfloat16 sh_k[BK][HD];
    __shared__ __hip_bfloat16 sh_v[BK][HD];

    const int pos = start_pos + t;
    const int max_pos = start_pos + ((q_base + nwarps - 1 < T) ? (q_base + nwarps - 1) : (T - 1));
    const int min_pos = start_pos + q_base;
    const int k_begin = (sliding_window > 0 && min_pos >= sliding_window) ? (min_pos - sliding_window + 1) : 0;
    const int k_limit = max_pos + 1;
    const int my_k_start = (sliding_window > 0 && pos >= sliding_window) ? (pos - sliding_window + 1) : 0;

    float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float o_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int elems_per_lane = HD / warpSize;
    const int d_base = lane * elems_per_lane;
    if (t < T) {
        const __hip_bfloat16* qr = q + (size_t)t * eff_q_stride + (size_t)h * (size_t)HD;
        for (int e = 0; e < elems_per_lane; ++e) {
            q_reg[e] = mg_bf2f(qr[d_base + e]);
        }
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
                float dot = 0.0f;
                if (elems_per_lane == 4) {
                    const uint2 kv = *reinterpret_cast<const uint2*>(&sh_k[tk][d_base]);
                    const float2 kf0 = mg_bf16x2_u32_to_f32x2(kv.x);
                    const float2 kf1 = mg_bf16x2_u32_to_f32x2(kv.y);
                    dot = fmaf(q_reg[0], kf0.x, fmaf(q_reg[1], kf0.y, fmaf(q_reg[2], kf1.x, q_reg[3] * kf1.y)));
                } else {
                    for (int e = 0; e < elems_per_lane; ++e) {
                        dot = fmaf(q_reg[e], mg_bf2f(sh_k[tk][d_base + e]), dot);
                    }
                }
                dot = mg_warp_sum(dot) * scale;
                const float m_new = fmaxf(m_w, dot);
                const float alpha = expf(m_w - m_new);
                const float p = expf(dot - m_new);
                l_w = l_w * alpha + p;
                if (elems_per_lane == 4) {
                    const uint2 vv = *reinterpret_cast<const uint2*>(&sh_v[tk][d_base]);
                    const float2 vf0 = mg_bf16x2_u32_to_f32x2(vv.x);
                    const float2 vf1 = mg_bf16x2_u32_to_f32x2(vv.y);
                    o_reg[0] = fmaf(p, vf0.x, o_reg[0] * alpha);
                    o_reg[1] = fmaf(p, vf0.y, o_reg[1] * alpha);
                    o_reg[2] = fmaf(p, vf1.x, o_reg[2] * alpha);
                    o_reg[3] = fmaf(p, vf1.y, o_reg[3] * alpha);
                } else {
                    for (int e = 0; e < elems_per_lane; ++e) {
                        o_reg[e] = fmaf(p, mg_bf2f(sh_v[tk][d_base + e]), o_reg[e] * alpha);
                    }
                }
                m_w = m_new;
            }
        }
        __syncthreads();
    }

    if (t < T) {
        const size_t out_off = ((size_t)t * (size_t)Hq + (size_t)h) * (size_t)HD;
        const __hip_bfloat16* gr = gate + (size_t)t * eff_gate_stride + (size_t)h * (size_t)HD;
        __hip_bfloat16* orow = out + out_off;
        const float inv_l = (l_w > 0.0f) ? (1.0f / l_w) : 0.0f;
        for (int e = 0; e < elems_per_lane; ++e) {
            const int d = d_base + e;
            const float g = mg_bf2f(gr[d]);
            const float sig = 1.0f / (1.0f + expf(-g));
            orow[d] = mg_f2bf((o_reg[e] * inv_l) * sig);
        }
    }
}

__global__ void mg_attn_gated_kernel(
    const __hip_bfloat16* __restrict__ q,
    const __hip_bfloat16* __restrict__ gate,
    const __hip_bfloat16* __restrict__ k_cache,
    const __hip_bfloat16* __restrict__ v_cache,
    __hip_bfloat16* __restrict__ out,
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
    const __hip_bfloat16* __restrict__ q,
    const __hip_bfloat16* __restrict__ gate,
    __hip_bfloat16* const* __restrict__ d_k_caches,
    __hip_bfloat16* const* __restrict__ d_v_caches,
    __hip_bfloat16* __restrict__ out,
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
    const __hip_bfloat16* __restrict__ q,
    const __hip_bfloat16* __restrict__ gate,
    const __hip_bfloat16* __restrict__ k_cache,
    const __hip_bfloat16* __restrict__ v_cache,
    __hip_bfloat16* const* __restrict__ d_k_caches,
    __hip_bfloat16* const* __restrict__ d_v_caches,
    __hip_bfloat16* __restrict__ out,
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
    int num_splits,
    const WaveFitPlan* __restrict__ d_plan = nullptr) {
    constexpr int HD = 128;
    constexpr int BK = 16;
    constexpr int NWARPS = 4;
    const int kv_head = blockIdx.x;
    const int split_id = blockIdx.y;
    int b = blockIdx.z;
    if (d_plan != nullptr) {
        if (kv_head >= Hkv || split_id >= d_plan->total_splits) return;
        b = d_plan->split_seq[split_id];
        if (b < 0 || b >= rows) return;
    } else {
        if (kv_head >= Hkv || split_id >= num_splits || b >= rows) return;
    }

    const int wid = threadIdx.x / warpSize;
    const int lane = threadIdx.x & (warpSize - 1);
    const int elems_per_lane = HD / warpSize;
    const int d_base = lane * elems_per_lane;
    const int h_base = kv_head * (NWARPS * HPW) + wid * HPW;

    const int pos = IS_BATCH ? d_positions[b] : (d_positions ? *d_positions : start_pos_fallback);
    const __hip_bfloat16* kc = IS_BATCH ? d_k_caches[b] : k_cache;
    const __hip_bfloat16* vc = IS_BATCH ? d_v_caches[b] : v_cache;

    const int k_all_start = (sliding_window > 0 && pos >= sliding_window) ? (pos - sliding_window + 1) : 0;
    const int k_all_end = (pos >= 0) ? (pos + 1) : 0;
    const int total_k = (k_all_end > k_all_start) ? (k_all_end - k_all_start) : 0;
    int k_begin = 0;
    int k_end = 0;
    if (d_plan != nullptr) {
        k_begin = k_all_start + d_plan->split_k_start[split_id];
        k_end = k_all_start + d_plan->split_k_end[split_id];
        if (k_end > k_all_end) k_end = k_all_end;
    } else {
        const int raw_chunk = (total_k + num_splits - 1) / num_splits;
        const int aligned_chunk = (raw_chunk + BK - 1) & ~(BK - 1);
        const int chunk = (aligned_chunk > 0) ? aligned_chunk : BK;
        k_begin = k_all_start + split_id * chunk;
        k_end = (k_begin + chunk < k_all_end) ? (k_begin + chunk) : k_all_end;
    }

    const bool write_partial = (d_plan != nullptr) || (num_splits > 1);
    if (k_begin >= k_end) {
        if (write_partial) {
            if (lane == 0) {
                #pragma unroll
                for (int hi = 0; hi < HPW; ++hi) {
                    const int h = h_base + hi;
                    const size_t ml_idx = (d_plan != nullptr)
                                              ? ((size_t)split_id * (size_t)Hq + (size_t)h)
                                              : (((size_t)b * (size_t)Hq + (size_t)h) * (size_t)num_splits + (size_t)split_id);
                    partial_m[ml_idx] = -FLT_MAX;
                    partial_l[ml_idx] = 0.0f;
                }
            }
        } else {
            #pragma unroll
            for (int hi = 0; hi < HPW; ++hi) {
                const int h = h_base + hi;
                const size_t q_off = ((size_t)b * (size_t)Hq + (size_t)h) * (size_t)HD + (size_t)d_base;
                if (elems_per_lane == 4) {
                    *reinterpret_cast<uint2*>(out + q_off) = make_uint2(0u, 0u);
                } else {
                    *reinterpret_cast<uint32_t*>(out + q_off) = 0u;
                }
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
        if (elems_per_lane == 4) {
            const uint2 qv = *reinterpret_cast<const uint2*>(q + q_off);
            const float2 qf0 = mg_bf16x2_u32_to_f32x2(qv.x);
            const float2 qf1 = mg_bf16x2_u32_to_f32x2(qv.y);
            q_reg[hi][0] = qf0.x; q_reg[hi][1] = qf0.y;
            q_reg[hi][2] = qf1.x; q_reg[hi][3] = qf1.y;
        } else {
            const uint32_t qv = *reinterpret_cast<const uint32_t*>(q + q_off);
            const float2 qf0 = mg_bf16x2_u32_to_f32x2(qv);
            q_reg[hi][0] = qf0.x; q_reg[hi][1] = qf0.y;
            q_reg[hi][2] = 0.0f; q_reg[hi][3] = 0.0f;
        }
        o_reg[hi][0] = 0.0f; o_reg[hi][1] = 0.0f;
        o_reg[hi][2] = 0.0f; o_reg[hi][3] = 0.0f;
        m_w[hi] = -FLT_MAX;
        l_w[hi] = 0.0f;
    }

    __shared__ __align__(16) __hip_bfloat16 sh_k[BK][HD];
    __shared__ __align__(16) __hip_bfloat16 sh_v[BK][HD];

    for (int kb = k_begin; kb < k_end; kb += BK) {
        const int tile_len = (kb + BK <= k_end) ? BK : (k_end - kb);
        for (int idx = threadIdx.x; idx < tile_len * (HD / 8); idx += (int)blockDim.x) {
            const int tk = idx >> 4;
            const int c8 = (idx & 15) << 3;
            const int slot_k = (kb + tk) % kv_cap;
            const size_t base = ((size_t)slot_k * (size_t)Hkv + (size_t)kv_head) * (size_t)HD + (size_t)c8;
            *reinterpret_cast<uint4*>(&sh_k[tk][c8]) = *reinterpret_cast<const uint4*>(kc + base);
            *reinterpret_cast<uint4*>(&sh_v[tk][c8]) = *reinterpret_cast<const uint4*>(vc + base);
        }
        __syncthreads();

        for (int tk = 0; tk < tile_len; ++tk) {
            float kv0 = 0.0f, kv1 = 0.0f, kv2 = 0.0f, kv3 = 0.0f;
            float vv0 = 0.0f, vv1 = 0.0f, vv2 = 0.0f, vv3 = 0.0f;
            if (elems_per_lane == 4) {
                const uint2 kv = *reinterpret_cast<const uint2*>(&sh_k[tk][d_base]);
                const float2 kf0 = mg_bf16x2_u32_to_f32x2(kv.x);
                const float2 kf1 = mg_bf16x2_u32_to_f32x2(kv.y);
                kv0 = kf0.x; kv1 = kf0.y; kv2 = kf1.x; kv3 = kf1.y;
                const uint2 vv = *reinterpret_cast<const uint2*>(&sh_v[tk][d_base]);
                const float2 vf0 = mg_bf16x2_u32_to_f32x2(vv.x);
                const float2 vf1 = mg_bf16x2_u32_to_f32x2(vv.y);
                vv0 = vf0.x; vv1 = vf0.y; vv2 = vf1.x; vv3 = vf1.y;
            } else {
                const uint32_t kv = *reinterpret_cast<const uint32_t*>(&sh_k[tk][d_base]);
                const float2 kf0 = mg_bf16x2_u32_to_f32x2(kv);
                kv0 = kf0.x; kv1 = kf0.y;
                const uint32_t vv = *reinterpret_cast<const uint32_t*>(&sh_v[tk][d_base]);
                const float2 vf0 = mg_bf16x2_u32_to_f32x2(vv);
                vv0 = vf0.x; vv1 = vf0.y;
            }

            #pragma unroll
            for (int hi = 0; hi < HPW; ++hi) {
                float dot = fmaf(q_reg[hi][0], kv0, q_reg[hi][1] * kv1);
                if (elems_per_lane == 4) {
                    dot = fmaf(q_reg[hi][2], kv2, fmaf(q_reg[hi][3], kv3, dot));
                }
                dot = mg_warp_sum(dot) * scale;
                const float m_new = fmaxf(m_w[hi], dot);
                const float alpha = (l_w[hi] > 0.0f) ? expf(m_w[hi] - m_new) : 0.0f;
                const float p = expf(dot - m_new);
                l_w[hi] = l_w[hi] * alpha + p;
                o_reg[hi][0] = fmaf(p, vv0, o_reg[hi][0] * alpha);
                o_reg[hi][1] = fmaf(p, vv1, o_reg[hi][1] * alpha);
                if (elems_per_lane == 4) {
                    o_reg[hi][2] = fmaf(p, vv2, o_reg[hi][2] * alpha);
                    o_reg[hi][3] = fmaf(p, vv3, o_reg[hi][3] * alpha);
                }
                m_w[hi] = m_new;
            }
        }
        __syncthreads();
    }

    if (!write_partial) {
        #pragma unroll
        for (int hi = 0; hi < HPW; ++hi) {
            const int h = h_base + hi;
            const size_t q_off = ((size_t)b * (size_t)Hq + (size_t)h) * (size_t)HD + (size_t)d_base;
            const float inv_l = (l_w[hi] > 0.0f) ? (1.0f / l_w[hi]) : 0.0f;
            for (int e = 0; e < elems_per_lane; ++e) {
                const float g = mg_bf2f(gate[q_off + (size_t)e]);
                const float sig = 1.0f / (1.0f + expf(-g));
                out[q_off + (size_t)e] = mg_f2bf((o_reg[hi][e] * inv_l) * sig);
            }
        }
    } else {
        #pragma unroll
        for (int hi = 0; hi < HPW; ++hi) {
            const int h = h_base + hi;
            const size_t ml_idx = (d_plan != nullptr)
                                      ? ((size_t)split_id * (size_t)Hq + (size_t)h)
                                      : (((size_t)b * (size_t)Hq + (size_t)h) * (size_t)num_splits + (size_t)split_id);
            float* dst_o = partial_o + ml_idx * (size_t)HD + (size_t)d_base;
            dst_o[0] = o_reg[hi][0];
            dst_o[1] = o_reg[hi][1];
            if (elems_per_lane == 4) {
                dst_o[2] = o_reg[hi][2];
                dst_o[3] = o_reg[hi][3];
            }
            if (lane == 0) {
                partial_m[ml_idx] = m_w[hi];
                partial_l[ml_idx] = l_w[hi];
            }
        }
    }
}

__global__ void mg_attn_gated_gqa_wmma_splitk_kernel(
    const __hip_bfloat16* __restrict__ q,
    const __hip_bfloat16* __restrict__ gate,
    const __hip_bfloat16* __restrict__ k_cache,
    const __hip_bfloat16* __restrict__ v_cache,
    __hip_bfloat16* __restrict__ out,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    float* __restrict__ partial_o,
    const int32_t* __restrict__ d_start_pos,
    int start_pos_fallback,
    int T,
    int Hq,
    int Hkv,
    int kv_cap,
    int sliding_window,
    int num_splits) {
#if MG_IS_GFX11_RDNA3
    constexpr int HD = 128;
    constexpr int BK = 16;
    constexpr int NW = 4;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int ml = lane & 15;
    const int half = lane >> 4;
    const int kv_head = blockIdx.x;
    const int split_id = blockIdx.y;
    const int t_base = blockIdx.z * NW;
    if (kv_head >= Hkv || split_id >= num_splits || t_base >= T) return;

    const int t = t_base + wid;
    const int t_cnt = (t_base + NW <= T) ? NW : (T - t_base);
    const int start_pos = d_start_pos ? *d_start_pos : start_pos_fallback;
    const int min_pos = start_pos + t_base;
    const int max_pos = start_pos + t_base + t_cnt - 1;
    const int k_all_start = (sliding_window > 0 && min_pos >= sliding_window) ? (min_pos - sliding_window + 1) : 0;
    const int k_all_end = max_pos + 1;
    const int total_k = k_all_end - k_all_start;
    const int raw_chunk = (total_k + num_splits - 1) / num_splits;
    const int chunk = (raw_chunk + 15) & ~15;
    const int k_begin = k_all_start + split_id * chunk;
    const int k_end = (k_begin + chunk < k_all_end) ? (k_begin + chunk) : k_all_end;

    const int h_base = kv_head * 16;
    if (k_begin >= k_end) {
        if (num_splits > 1 && t < T && half == 0) {
            const int h = h_base + ml;
            const size_t ml_idx = ((size_t)t * (size_t)Hq + (size_t)h) * (size_t)num_splits + (size_t)split_id;
            partial_m[ml_idx] = -FLT_MAX;
            partial_l[ml_idx] = 0.0f;
        }
        return;
    }

    const float scale = rsqrtf((float)HD);
    __shared__ __align__(32) short sh_k[BK][HD + 8];
    __shared__ __align__(32) short sh_v[BK][HD + 8];
    __shared__ __align__(32) short sh_p[NW][16][16];

    mg_s16x16_t q_frag[8];
    if (t < T) {
        const int h = h_base + ml;
        const short* qr = reinterpret_cast<const short*>(q + ((size_t)t * (size_t)Hq + (size_t)h) * (size_t)HD);
        #pragma unroll
        for (int dc = 0; dc < 8; ++dc) {
            const uint4 v0 = *reinterpret_cast<const uint4*>(qr + dc * 16);
            const uint4 v1 = *reinterpret_cast<const uint4*>(qr + dc * 16 + 8);
            const short* s0 = reinterpret_cast<const short*>(&v0);
            const short* s1 = reinterpret_cast<const short*>(&v1);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                q_frag[dc][i] = s0[i];
                q_frag[dc][i + 8] = s1[i];
            }
        }
    } else {
        #pragma unroll
        for (int dc = 0; dc < 8; ++dc) {
            #pragma unroll
            for (int i = 0; i < 16; ++i) q_frag[dc][i] = 0;
        }
    }

    float m_row[8];
    float l_row[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        m_row[j] = -FLT_MAX;
        l_row[j] = 0.0f;
    }
    mg_f32x8_t o_acc[8];
    #pragma unroll
    for (int dc = 0; dc < 8; ++dc) {
        o_acc[dc] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }

    const int q_pos = start_pos + t;
    const int r_k_min = (sliding_window > 0 && q_pos >= sliding_window) ? (q_pos - sliding_window + 1) : 0;

    for (int kb = k_begin; kb < k_end; kb += BK) {
        const int tile_len = (kb + BK <= k_end) ? BK : (k_end - kb);
        for (int idx = tid; idx < BK * (HD / 8); idx += NW * 32) {
            const int tk = idx >> 4;
            const int vec = idx & 15;
            if (tk < tile_len) {
                const int slot_k = (kb + tk) % kv_cap;
                const size_t base = ((size_t)slot_k * (size_t)Hkv + (size_t)kv_head) * (size_t)HD + (size_t)vec * 8u;
                *reinterpret_cast<uint4*>(&sh_k[tk][vec * 8]) = *reinterpret_cast<const uint4*>(k_cache + base);
                *reinterpret_cast<uint4*>(&sh_v[tk][vec * 8]) = *reinterpret_cast<const uint4*>(v_cache + base);
            } else {
                const uint4 z = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&sh_k[tk][vec * 8]) = z;
                *reinterpret_cast<uint4*>(&sh_v[tk][vec * 8]) = z;
            }
        }
        __syncthreads();

        if (t < T && kb <= q_pos && kb + tile_len > r_k_min) {
            mg_f32x8_t s_acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int dc = 0; dc < 8; ++dc) {
                const mg_s16x16_t k_frag = *reinterpret_cast<const mg_s16x16_t*>(&sh_k[ml][dc * 16]);
                s_acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(q_frag[dc], k_frag, s_acc);
            }

            const int k_pos = kb + ml;
            const bool valid = (ml < tile_len) && (k_pos <= q_pos) && (k_pos >= r_k_min);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int r = 2 * j + half;
                const float sv = valid ? (s_acc[j] * scale) : -FLT_MAX;
                float tmax = sv;
                tmax = fmaxf(tmax, __shfl_xor(tmax, 1));
                tmax = fmaxf(tmax, __shfl_xor(tmax, 2));
                tmax = fmaxf(tmax, __shfl_xor(tmax, 4));
                tmax = fmaxf(tmax, __shfl_xor(tmax, 8));

                if (tmax > -1e30f) {
                    const float m_new = fmaxf(m_row[j], tmax);
                    const float alpha = (m_row[j] > -1e30f) ? expf(m_row[j] - m_new) : 0.0f;
                    const float pv = valid ? expf(sv - m_new) : 0.0f;
                    float psum = pv;
                    psum += __shfl_xor(psum, 1);
                    psum += __shfl_xor(psum, 2);
                    psum += __shfl_xor(psum, 4);
                    psum += __shfl_xor(psum, 8);
                    l_row[j] = l_row[j] * alpha + psum;
                    m_row[j] = m_new;
                    #pragma unroll
                    for (int dc = 0; dc < 8; ++dc) {
                        o_acc[dc][j] *= alpha;
                    }
                    sh_p[wid][r][ml] = mg_f32_to_bf16_bits(pv);
                } else {
                    sh_p[wid][r][ml] = 0;
                }
            }
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

            const mg_s16x16_t p_frag = *reinterpret_cast<const mg_s16x16_t*>(&sh_p[wid][ml][0]);
            #pragma unroll
            for (int dc = 0; dc < 8; ++dc) {
                mg_s16x16_t v_frag;
                const int d_col = dc * 16 + ml;
                #pragma unroll
                for (int k = 0; k < 16; ++k) {
                    v_frag[k] = sh_v[k][d_col];
                }
                o_acc[dc] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(p_frag, v_frag, o_acc[dc]);
            }
        }
        __syncthreads();
    }

    if (t < T) {
        if (num_splits == 1) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int h = h_base + 2 * j + half;
                const float inv_l = (l_row[j] > 0.0f) ? (1.0f / l_row[j]) : 0.0f;
                const size_t q_off = ((size_t)t * (size_t)Hq + (size_t)h) * (size_t)HD;
                const __hip_bfloat16* gr = gate + q_off;
                __hip_bfloat16* orow = out + q_off;
                #pragma unroll
                for (int dc = 0; dc < 8; ++dc) {
                    const int d = dc * 16 + ml;
                    const float g = mg_bf2f(gr[d]);
                    const float sig = 1.0f / (1.0f + expf(-g));
                    orow[d] = mg_f2bf((o_acc[dc][j] * inv_l) * sig);
                }
            }
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int h = h_base + 2 * j + half;
                const size_t ml_idx = ((size_t)t * (size_t)Hq + (size_t)h) * (size_t)num_splits + (size_t)split_id;
                float* dst_o = partial_o + ml_idx * (size_t)HD;
                #pragma unroll
                for (int dc = 0; dc < 8; ++dc) {
                    dst_o[dc * 16 + ml] = o_acc[dc][j];
                }
                if (ml == 0) {
                    partial_m[ml_idx] = m_row[j];
                    partial_l[ml_idx] = l_row[j];
                }
            }
        }
    }
#else
    (void)q; (void)gate; (void)k_cache; (void)v_cache; (void)out;
    (void)partial_m; (void)partial_l; (void)partial_o;
    (void)d_start_pos; (void)start_pos_fallback; (void)T; (void)Hq; (void)Hkv;
    (void)kv_cap; (void)sliding_window; (void)num_splits;
#endif
}

__global__ void mg_attn_gated_gqa_wmma_splitk_batch_kernel(
    const __hip_bfloat16* __restrict__ q,
    const __hip_bfloat16* __restrict__ gate,
    __hip_bfloat16* const* __restrict__ d_k_caches,
    __hip_bfloat16* const* __restrict__ d_v_caches,
    __hip_bfloat16* __restrict__ out,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    float* __restrict__ partial_o,
    const int32_t* __restrict__ d_positions,
    int B,
    int Hq,
    int Hkv,
    int kv_cap,
    int sliding_window,
    int num_splits,
    int range_start_override,
    int split_id_override,
    int total_splits_override,
    const WaveFitPlan* __restrict__ d_plan = nullptr) {
#if MG_IS_GFX11_RDNA3
    constexpr int HD = 128;
    constexpr int BK = 16;
    const int lane = threadIdx.x;
    const int ml = lane & 15;
    const int half = lane >> 4;
    const int kv_head = blockIdx.x;
    const int split_id = (split_id_override >= 0) ? split_id_override : (int)blockIdx.y;
    const int total_splits = (total_splits_override > 0) ? total_splits_override : num_splits;
    int b = blockIdx.z;
    if (d_plan != nullptr) {
        if (kv_head >= Hkv || split_id >= d_plan->total_splits) return;
        b = d_plan->split_seq[split_id];
        if (b < 0 || b >= B) return;
    } else {
        if (kv_head >= Hkv || split_id >= total_splits || b >= B) return;
    }

    const int pos = d_positions[b];
    const __hip_bfloat16* kc = d_k_caches[b];
    const __hip_bfloat16* vc = d_v_caches[b];

    int k_all_start = (sliding_window > 0 && pos >= sliding_window) ? (pos - sliding_window + 1) : 0;
    if (range_start_override > k_all_start) k_all_start = range_start_override;
    const int k_all_end = (pos >= 0) ? (pos + 1) : 0;
    const int total_k = (k_all_end > k_all_start) ? (k_all_end - k_all_start) : 0;
    int k_begin = k_all_start;
    int k_end = k_all_end;
    if (d_plan != nullptr) {
        k_begin = k_all_start + d_plan->split_k_start[split_id];
        k_end = k_all_start + d_plan->split_k_end[split_id];
        if (k_end > k_all_end) k_end = k_all_end;
    } else if (split_id_override < 0) {
        const int raw_chunk = (total_k + num_splits - 1) / num_splits;
        const int chunk = ((raw_chunk + 15) & ~15) > 0 ? ((raw_chunk + 15) & ~15) : 16;
        k_begin = k_all_start + split_id * chunk;
        k_end = (k_begin + chunk < k_all_end) ? (k_begin + chunk) : k_all_end;
    }

    const int h_base = kv_head * 16;
    const bool write_partial = (d_plan != nullptr) || (total_splits > 1);
    if (k_begin >= k_end) {
        if (write_partial) {
            if (half == 0) {
                const int h = h_base + ml;
                const size_t ml_idx = (d_plan != nullptr)
                                          ? ((size_t)split_id * (size_t)Hq + (size_t)h)
                                          : (((size_t)b * (size_t)Hq + (size_t)h) * (size_t)total_splits + (size_t)split_id);
                partial_m[ml_idx] = -FLT_MAX;
                partial_l[ml_idx] = 0.0f;
            }
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int h = h_base + 2 * j + half;
                __hip_bfloat16* orow = out + ((size_t)b * (size_t)Hq + (size_t)h) * (size_t)HD;
                #pragma unroll
                for (int dc = 0; dc < 8; ++dc) {
                    orow[dc * 16 + ml] = mg_f2bf(0.0f);
                }
            }
        }
        return;
    }

    const float scale = rsqrtf((float)HD);
    __shared__ __align__(32) short sh_k[BK][HD + 8];
    __shared__ __align__(32) short sh_v[BK][HD + 8];
    __shared__ __align__(32) short sh_p[16][16];

    mg_s16x16_t q_frag[8];
    {
        const int h = h_base + ml;
        const short* qr = reinterpret_cast<const short*>(q + ((size_t)b * (size_t)Hq + (size_t)h) * (size_t)HD);
        #pragma unroll
        for (int dc = 0; dc < 8; ++dc) {
            const uint4 v0 = *reinterpret_cast<const uint4*>(qr + dc * 16);
            const uint4 v1 = *reinterpret_cast<const uint4*>(qr + dc * 16 + 8);
            const short* s0 = reinterpret_cast<const short*>(&v0);
            const short* s1 = reinterpret_cast<const short*>(&v1);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                q_frag[dc][i] = s0[i];
                q_frag[dc][i + 8] = s1[i];
            }
        }
    }

    float m_row[8];
    float l_row[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        m_row[j] = -FLT_MAX;
        l_row[j] = 0.0f;
    }
    mg_f32x8_t o_acc[8];
    #pragma unroll
    for (int dc = 0; dc < 8; ++dc) {
        o_acc[dc] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }

    for (int kb = k_begin; kb < k_end; kb += BK) {
        const int tile_len = (kb + BK <= k_end) ? BK : (k_end - kb);
        #pragma unroll
        for (int step = 0; step < 8; ++step) {
            const int idx = step * 32 + lane;
            const int tk = idx >> 4;
            const int vec = idx & 15;
            if (tk < tile_len) {
                const int slot_k = (kb + tk) % kv_cap;
                const size_t base = ((size_t)slot_k * (size_t)Hkv + (size_t)kv_head) * (size_t)HD + (size_t)vec * 8u;
                *reinterpret_cast<uint4*>(&sh_k[tk][vec * 8]) = *reinterpret_cast<const uint4*>(kc + base);
                *reinterpret_cast<uint4*>(&sh_v[tk][vec * 8]) = *reinterpret_cast<const uint4*>(vc + base);
            } else {
                const uint4 z = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&sh_k[tk][vec * 8]) = z;
                *reinterpret_cast<uint4*>(&sh_v[tk][vec * 8]) = z;
            }
        }
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

        mg_f32x8_t s_acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int dc = 0; dc < 8; ++dc) {
            const mg_s16x16_t k_frag = *reinterpret_cast<const mg_s16x16_t*>(&sh_k[ml][dc * 16]);
            s_acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(q_frag[dc], k_frag, s_acc);
        }

        const bool valid = (ml < tile_len);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int r = 2 * j + half;
            const float sv = valid ? (s_acc[j] * scale) : -FLT_MAX;
            float tmax = sv;
            tmax = fmaxf(tmax, __shfl_xor(tmax, 1));
            tmax = fmaxf(tmax, __shfl_xor(tmax, 2));
            tmax = fmaxf(tmax, __shfl_xor(tmax, 4));
            tmax = fmaxf(tmax, __shfl_xor(tmax, 8));

            const float m_new = fmaxf(m_row[j], tmax);
            const float alpha = (m_row[j] > -1e30f) ? expf(m_row[j] - m_new) : 0.0f;
            const float pv = valid ? expf(sv - m_new) : 0.0f;
            float psum = pv;
            psum += __shfl_xor(psum, 1);
            psum += __shfl_xor(psum, 2);
            psum += __shfl_xor(psum, 4);
            psum += __shfl_xor(psum, 8);
            l_row[j] = l_row[j] * alpha + psum;
            m_row[j] = m_new;
            #pragma unroll
            for (int dc = 0; dc < 8; ++dc) {
                o_acc[dc][j] *= alpha;
            }
            sh_p[r][ml] = mg_f32_to_bf16_bits(pv);
        }
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

        const mg_s16x16_t p_frag = *reinterpret_cast<const mg_s16x16_t*>(&sh_p[ml][0]);
        #pragma unroll
        for (int dc = 0; dc < 8; ++dc) {
            mg_s16x16_t v_frag;
            const int d_col = dc * 16 + ml;
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                v_frag[k] = sh_v[k][d_col];
            }
            o_acc[dc] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(p_frag, v_frag, o_acc[dc]);
        }
    }

    if (!write_partial) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int h = h_base + 2 * j + half;
            const float inv_l = (l_row[j] > 0.0f) ? (1.0f / l_row[j]) : 0.0f;
            const size_t q_off = ((size_t)b * (size_t)Hq + (size_t)h) * (size_t)HD;
            const __hip_bfloat16* gr = gate + q_off;
            __hip_bfloat16* orow = out + q_off;
            #pragma unroll
            for (int dc = 0; dc < 8; ++dc) {
                const int d = dc * 16 + ml;
                const float g = mg_bf2f(gr[d]);
                const float sig = 1.0f / (1.0f + expf(-g));
                orow[d] = mg_f2bf((o_acc[dc][j] * inv_l) * sig);
            }
        }
    } else {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int h = h_base + 2 * j + half;
            const size_t ml_idx = (d_plan != nullptr)
                                      ? ((size_t)split_id * (size_t)Hq + (size_t)h)
                                      : (((size_t)b * (size_t)Hq + (size_t)h) * (size_t)total_splits + (size_t)split_id);
            float* dst_o = partial_o + ml_idx * (size_t)HD;
            #pragma unroll
            for (int dc = 0; dc < 8; ++dc) {
                dst_o[dc * 16 + ml] = o_acc[dc][j];
            }
            if (ml == 0) {
                partial_m[ml_idx] = m_row[j];
                partial_l[ml_idx] = l_row[j];
            }
        }
    }
#else
    (void)q; (void)gate; (void)d_k_caches; (void)d_v_caches; (void)out;
    (void)partial_m; (void)partial_l; (void)partial_o; (void)d_positions;
    (void)B; (void)Hq; (void)Hkv; (void)kv_cap; (void)sliding_window;
    (void)num_splits; (void)range_start_override; (void)split_id_override; (void)total_splits_override; (void)d_plan;
#endif
}

__global__ void mg_attn_gated_gqa_wmma_cascade_prefix_kernel(
    const __hip_bfloat16* __restrict__ q,
    __hip_bfloat16* const* __restrict__ d_k_caches,
    __hip_bfloat16* const* __restrict__ d_v_caches,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    float* __restrict__ partial_o,
    int B,
    int Hq,
    int Hkv,
    int kv_cap,
    int common_prefix_len,
    int prefix_splits,
    int total_splits) {
#if MG_IS_GFX11_RDNA3
    constexpr int HD = 128;
    constexpr int BK = 16;
    constexpr int NW = 4;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int ml = lane & 15;
    const int half = lane >> 4;
    const int kv_head = blockIdx.x;
    const int split_id = blockIdx.y;
    const int b_base = blockIdx.z * NW;
    if (kv_head >= Hkv || split_id >= prefix_splits || b_base >= B) return;

    const int b = b_base + wid;
    const __hip_bfloat16* kc = d_k_caches[0];
    const __hip_bfloat16* vc = d_v_caches[0];

    const int raw_chunk = (common_prefix_len + prefix_splits - 1) / prefix_splits;
    const int chunk = ((raw_chunk + 15) & ~15) > 0 ? ((raw_chunk + 15) & ~15) : 16;
    const int k_begin = split_id * chunk;
    const int k_end = (k_begin + chunk < common_prefix_len) ? (k_begin + chunk) : common_prefix_len;

    const int h_base = kv_head * 16;
    if (k_begin >= k_end) {
        if (b < B && half == 0) {
            const int h = h_base + ml;
            const size_t ml_idx = ((size_t)b * (size_t)Hq + (size_t)h) * (size_t)total_splits + (size_t)split_id;
            partial_m[ml_idx] = -FLT_MAX;
            partial_l[ml_idx] = 0.0f;
        }
        return;
    }

    const float scale = rsqrtf((float)HD);
    __shared__ __align__(32) short sh_k[BK][HD + 8];
    __shared__ __align__(32) short sh_v[BK][HD + 8];
    __shared__ __align__(32) short sh_p[NW][16][16];

    mg_s16x16_t q_frag[8];
    if (b < B) {
        const int h = h_base + ml;
        const short* qr = reinterpret_cast<const short*>(q + ((size_t)b * (size_t)Hq + (size_t)h) * (size_t)HD);
        #pragma unroll
        for (int dc = 0; dc < 8; ++dc) {
            const uint4 v0 = *reinterpret_cast<const uint4*>(qr + dc * 16);
            const uint4 v1 = *reinterpret_cast<const uint4*>(qr + dc * 16 + 8);
            const short* s0 = reinterpret_cast<const short*>(&v0);
            const short* s1 = reinterpret_cast<const short*>(&v1);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                q_frag[dc][i] = s0[i];
                q_frag[dc][i + 8] = s1[i];
            }
        }
    } else {
        #pragma unroll
        for (int dc = 0; dc < 8; ++dc) {
            #pragma unroll
            for (int i = 0; i < 16; ++i) q_frag[dc][i] = 0;
        }
    }

    float m_row[8];
    float l_row[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        m_row[j] = -FLT_MAX;
        l_row[j] = 0.0f;
    }
    mg_f32x8_t o_acc[8];
    #pragma unroll
    for (int dc = 0; dc < 8; ++dc) {
        o_acc[dc] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }

    for (int kb = k_begin; kb < k_end; kb += BK) {
        const int tile_len = (kb + BK <= k_end) ? BK : (k_end - kb);
        for (int idx = tid; idx < BK * (HD / 8); idx += NW * 32) {
            const int tk = idx >> 4;
            const int vec = idx & 15;
            if (tk < tile_len) {
                const int slot_k = (kb + tk) % kv_cap;
                const size_t base = ((size_t)slot_k * (size_t)Hkv + (size_t)kv_head) * (size_t)HD + (size_t)vec * 8u;
                *reinterpret_cast<uint4*>(&sh_k[tk][vec * 8]) = *reinterpret_cast<const uint4*>(kc + base);
                *reinterpret_cast<uint4*>(&sh_v[tk][vec * 8]) = *reinterpret_cast<const uint4*>(vc + base);
            } else {
                const uint4 z = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&sh_k[tk][vec * 8]) = z;
                *reinterpret_cast<uint4*>(&sh_v[tk][vec * 8]) = z;
            }
        }
        __syncthreads();

        if (b < B) {
            mg_f32x8_t s_acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int dc = 0; dc < 8; ++dc) {
                const mg_s16x16_t k_frag = *reinterpret_cast<const mg_s16x16_t*>(&sh_k[ml][dc * 16]);
                s_acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(q_frag[dc], k_frag, s_acc);
            }

            const bool valid = (ml < tile_len);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int r = 2 * j + half;
                const float sv = valid ? (s_acc[j] * scale) : -FLT_MAX;
                float tmax = sv;
                tmax = fmaxf(tmax, __shfl_xor(tmax, 1));
                tmax = fmaxf(tmax, __shfl_xor(tmax, 2));
                tmax = fmaxf(tmax, __shfl_xor(tmax, 4));
                tmax = fmaxf(tmax, __shfl_xor(tmax, 8));

                const float m_new = fmaxf(m_row[j], tmax);
                const float alpha = (m_row[j] > -1e30f) ? expf(m_row[j] - m_new) : 0.0f;
                const float pv = valid ? expf(sv - m_new) : 0.0f;
                float psum = pv;
                psum += __shfl_xor(psum, 1);
                psum += __shfl_xor(psum, 2);
                psum += __shfl_xor(psum, 4);
                psum += __shfl_xor(psum, 8);
                l_row[j] = l_row[j] * alpha + psum;
                m_row[j] = m_new;
                #pragma unroll
                for (int dc = 0; dc < 8; ++dc) {
                    o_acc[dc][j] *= alpha;
                }
                sh_p[wid][r][ml] = mg_f32_to_bf16_bits(pv);
            }
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

            const mg_s16x16_t p_frag = *reinterpret_cast<const mg_s16x16_t*>(&sh_p[wid][ml][0]);
            #pragma unroll
            for (int dc = 0; dc < 8; ++dc) {
                mg_s16x16_t v_frag;
                const int d_col = dc * 16 + ml;
                #pragma unroll
                for (int k = 0; k < 16; ++k) {
                    v_frag[k] = sh_v[k][d_col];
                }
                o_acc[dc] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(p_frag, v_frag, o_acc[dc]);
            }
        }
        __syncthreads();
    }

    if (b < B) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int h = h_base + 2 * j + half;
            const size_t ml_idx = ((size_t)b * (size_t)Hq + (size_t)h) * (size_t)total_splits + (size_t)split_id;
            float* dst_o = partial_o + ml_idx * (size_t)HD;
            #pragma unroll
            for (int dc = 0; dc < 8; ++dc) {
                dst_o[dc * 16 + ml] = o_acc[dc][j];
            }
            if (ml == 0) {
                partial_m[ml_idx] = m_row[j];
                partial_l[ml_idx] = l_row[j];
            }
        }
    }
#else
    (void)q; (void)d_k_caches; (void)d_v_caches;
    (void)partial_m; (void)partial_l; (void)partial_o;
    (void)B; (void)Hq; (void)Hkv; (void)kv_cap;
    (void)common_prefix_len; (void)prefix_splits; (void)total_splits;
#endif
}

__device__ __forceinline__ float mg_pf_sign(uint32_t d, uint32_t round) {
    uint32_t h = (d + round * 131u) * 0x9E3779B1u;
    h ^= h >> 15;
    h *= 0x85EBCA6Bu;
    h ^= h >> 13;
    return (h & 1u) ? 1.0f : -1.0f;
}

__device__ __forceinline__ float4 mg_pf_sign4(uint32_t lane, uint32_t round) {
    const uint32_t base = lane * 4u;
    return make_float4(
        mg_pf_sign(base + 0u, round),
        mg_pf_sign(base + 1u, round),
        mg_pf_sign(base + 2u, round),
        mg_pf_sign(base + 3u, round));
}

__device__ __forceinline__ float4 mg_pf_f4_mul(float4 a, float4 b) {
    return make_float4(a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w);
}

__device__ __forceinline__ float4 mg_pf_f4_add(float4 a, float4 b) {
    return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}

__device__ __forceinline__ float4 mg_pf_f4_sub(float4 a, float4 b) {
    return make_float4(a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w);
}

__device__ __forceinline__ float4 mg_pf_f4_scale(float4 a, float s) {
    return make_float4(a.x * s, a.y * s, a.z * s, a.w * s);
}

__device__ __forceinline__ float mg_pf_f4_dot(float4 a, float4 b) {
    return fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, a.w * b.w)));
}

__device__ __forceinline__ float mg_pf_w32_sum(float v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

__device__ __forceinline__ void mg_pf_fwht128_w32(float4& v, int lane) {
    constexpr float kInvSqrt128 = 0.08838834764831845f;
    v = make_float4(v.x + v.y, v.x - v.y, v.z + v.w, v.z - v.w);
    v = make_float4(v.x + v.z, v.y + v.w, v.x - v.z, v.y - v.w);
    #pragma unroll
    for (int s = 0; s < 5; ++s) {
        const int mask = 1 << s;
        float4 o;
        o.x = __shfl_xor(v.x, mask, 32);
        o.y = __shfl_xor(v.y, mask, 32);
        o.z = __shfl_xor(v.z, mask, 32);
        o.w = __shfl_xor(v.w, mask, 32);
        v = ((lane & mask) == 0) ? mg_pf_f4_add(v, o) : mg_pf_f4_sub(o, v);
    }
    v = mg_pf_f4_scale(v, kInvSqrt128);
}

__device__ __forceinline__ void mg_pf_rotate128_w32(float4& v, int lane) {
    v = mg_pf_f4_mul(v, mg_pf_sign4((uint32_t)lane, 0u));
    mg_pf_fwht128_w32(v, lane);
    v = mg_pf_f4_mul(v, mg_pf_sign4((uint32_t)lane, 1u));
    mg_pf_fwht128_w32(v, lane);
}

__device__ __forceinline__ void mg_pf_unrotate128_w32(float4& v, int lane) {
    mg_pf_fwht128_w32(v, lane);
    v = mg_pf_f4_mul(v, mg_pf_sign4((uint32_t)lane, 1u));
    mg_pf_fwht128_w32(v, lane);
    v = mg_pf_f4_mul(v, mg_pf_sign4((uint32_t)lane, 0u));
}

__device__ __forceinline__ uint8_t mg_pf_quantize4_w32(float4 y, float inv_sigma, float& out_scale) {
    constexpr float kA1 = 0.9815988f;
    constexpr float kA2 = 0.5288188f;
    const float vals[4] = {y.x, y.y, y.z, y.w};
    uint32_t b1 = 0u, b2 = 0u;
    float num = 0.0f, den = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float vn = vals[j] * inv_sigma;
        const uint32_t idx = (vn >= 0.0f) ? ((vn >= kA1) ? 3u : 2u) : ((vn >= -kA1) ? 1u : 0u);
        if (idx >= 2u) b1 |= (1u << j);
        if ((idx & 1u) != 0u) b2 |= (1u << j);
        const float c = ((idx >= 2u) ? kA1 : -kA1) + (((idx & 1u) != 0u) ? kA2 : -kA2);
        num = fmaf(vals[j], c, num);
        den = fmaf(c, c, den);
    }
    const float total_num = mg_pf_w32_sum(num);
    const float total_den = mg_pf_w32_sum(den);
    out_scale = (total_den > 1e-12f) ? (total_num / total_den) : 0.0f;
    return static_cast<uint8_t>(b1 | (b2 << 4));
}

__device__ __forceinline__ float4 mg_pf_decode4_nolu(uint8_t pk) {
    constexpr float kA1 = 0.9815988f;
    constexpr float kA2 = 0.5288188f;
    return make_float4(
        ((pk & 1u) ? kA1 : -kA1) + ((pk & 16u) ? kA2 : -kA2),
        ((pk & 2u) ? kA1 : -kA1) + ((pk & 32u) ? kA2 : -kA2),
        ((pk & 4u) ? kA1 : -kA1) + ((pk & 64u) ? kA2 : -kA2),
        ((pk & 8u) ? kA1 : -kA1) + ((pk & 128u) ? kA2 : -kA2));
}

__global__ void mg_pinforge_compute_mu_k_kernel(
    const __hip_bfloat16* __restrict__ k_in,
    uint16_t* __restrict__ mu_k_f16,
    int T,
    int Hkv,
    float eps) {
    const int h = blockIdx.x;
    const int lane = threadIdx.x;
    if (h >= Hkv || T <= 0 || lane >= 32) return;
    float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int t = 0; t < T; ++t) {
        const __hip_bfloat16* kp = k_in + ((size_t)t * (size_t)Hkv + (size_t)h) * 128u + (size_t)lane * 4u;
        float4 kv = make_float4(mg_bf2f(kp[0]), mg_bf2f(kp[1]), mg_bf2f(kp[2]), mg_bf2f(kp[3]));
        const float ss = mg_pf_w32_sum(mg_pf_f4_dot(kv, kv));
        const float inv_rms = rsqrtf(ss * (1.0f / 128.0f) + eps);
        kv = mg_pf_f4_scale(kv, inv_rms);
        sum = mg_pf_f4_add(sum, kv);
    }
    const float inv_t = 1.0f / (float)T;
    sum = mg_pf_f4_scale(sum, inv_t);
    __half* mp = reinterpret_cast<__half*>(mu_k_f16) + (size_t)h * 128u + (size_t)lane * 4u;
    mp[0] = __float2half(sum.x);
    mp[1] = __float2half(sum.y);
    mp[2] = __float2half(sum.z);
    mp[3] = __float2half(sum.w);
}

__global__ void mg_pinforge_compute_mu_k_normed_kernel(
    const __hip_bfloat16* __restrict__ k_bf16_normed,
    uint16_t* __restrict__ mu_k_f16,
    int prefix_len,
    int Hkv) {
    const int h = blockIdx.x;
    const int lane = threadIdx.x;
    if (h >= Hkv || prefix_len <= 0 || lane >= 32) return;
    float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int t = 0; t < prefix_len; ++t) {
        const __hip_bfloat16* kp = k_bf16_normed + ((size_t)t * (size_t)Hkv + (size_t)h) * 128u + (size_t)lane * 4u;
        const float4 kv = make_float4(mg_bf2f(kp[0]), mg_bf2f(kp[1]), mg_bf2f(kp[2]), mg_bf2f(kp[3]));
        sum = mg_pf_f4_add(sum, kv);
    }
    const float inv_t = 1.0f / (float)prefix_len;
    sum = mg_pf_f4_scale(sum, inv_t);
    __half* mp = reinterpret_cast<__half*>(mu_k_f16) + (size_t)h * 128u + (size_t)lane * 4u;
    mp[0] = __float2half(sum.x);
    mp[1] = __float2half(sum.y);
    mp[2] = __float2half(sum.z);
    mp[3] = __float2half(sum.w);
}

__global__ void mg_pinforge_reencode_k_from_bf16_kernel(
    const __hip_bfloat16* __restrict__ k_bf16_normed,
    const uint16_t* __restrict__ mu_k_f16,
    uint8_t* __restrict__ k_cache_i2,
    uint16_t* __restrict__ k_scale_i2,
    int prefix_len,
    int Hkv,
    int kv_cap) {
    const int kvh = blockIdx.x;
    const int pos = blockIdx.y;
    const int lane = threadIdx.x;
    if (kvh >= Hkv || pos >= prefix_len || lane >= 32) return;

    const __hip_bfloat16* kp = k_bf16_normed + ((size_t)pos * (size_t)Hkv + (size_t)kvh) * 128u + (size_t)lane * 4u;
    float4 kv = make_float4(mg_bf2f(kp[0]), mg_bf2f(kp[1]), mg_bf2f(kp[2]), mg_bf2f(kp[3]));
    if (mu_k_f16) {
        const __half* mp = reinterpret_cast<const __half*>(mu_k_f16) + (size_t)kvh * 128u + (size_t)lane * 4u;
        const float4 mu = make_float4(__half2float(mp[0]), __half2float(mp[1]), __half2float(mp[2]), __half2float(mp[3]));
        kv = mg_pf_f4_sub(kv, mu);
    }
    mg_pf_rotate128_w32(kv, lane);
    const float k_inv_sig = rsqrtf(mg_pf_w32_sum(mg_pf_f4_dot(kv, kv)) * (1.0f / 128.0f) + 1e-12f);
    float ks_f = 0.0f;
    const uint8_t k_pk = mg_pf_quantize4_w32(kv, k_inv_sig, ks_f);

    const int slot_pos = pos % kv_cap;
    const size_t tok_idx = (size_t)slot_pos * (size_t)Hkv + (size_t)kvh;
    k_cache_i2[tok_idx * 32u + (size_t)lane] = k_pk;
    if (lane == 0) {
        reinterpret_cast<__half*>(k_scale_i2)[tok_idx] = __float2half(ks_f);
    }
}

template <bool IS_BATCH>
__global__ void mg_qk_norm_pinforge_kv_write_kernel(
    __hip_bfloat16* __restrict__ q,
    const __hip_bfloat16* __restrict__ k_in,
    const __hip_bfloat16* __restrict__ v_in,
    const uint16_t* __restrict__ mu_k_f16,
    uint8_t* __restrict__ k_cache_i2,
    uint8_t* __restrict__ v_cache_i2,
    uint16_t* __restrict__ k_scale_i2,
    uint16_t* __restrict__ v_scale_i2,
    uint16_t* const* __restrict__ d_mu_k_ptrs,
    uint8_t* const* __restrict__ d_k_i2_ptrs,
    uint8_t* const* __restrict__ d_v_i2_ptrs,
    uint16_t* const* __restrict__ d_k_sc_ptrs,
    uint16_t* const* __restrict__ d_v_sc_ptrs,
    const int32_t* __restrict__ d_positions,
    int start_pos_fallback,
    int rows,
    int Hq,
    int Hkv,
    int kv_cap,
    float eps,
    float qk_scale_factor) {
    const int head_idx = blockIdx.x;
    const int r = blockIdx.y;
    const int lane = threadIdx.x;
    if (r >= rows || lane >= 32) return;

    if (head_idx < Hq) {
        if (!q) return;
        __hip_bfloat16* qp = q + ((size_t)r * (size_t)Hq + (size_t)head_idx) * 128u + (size_t)lane * 4u;
        float4 qv = make_float4(mg_bf2f(qp[0]), mg_bf2f(qp[1]), mg_bf2f(qp[2]), mg_bf2f(qp[3]));
        const float ss = mg_pf_w32_sum(mg_pf_f4_dot(qv, qv));
        const float sc = rsqrtf(ss * (1.0f / 128.0f) + eps) * qk_scale_factor;
        qp[0] = mg_f2bf(qv.x * sc);
        qp[1] = mg_f2bf(qv.y * sc);
        qp[2] = mg_f2bf(qv.z * sc);
        qp[3] = mg_f2bf(qv.w * sc);
        return;
    }

    const int kvh = head_idx - Hq;
    if (kvh >= Hkv) return;

    const int pos = IS_BATCH ? d_positions[r] : ((d_positions ? *d_positions : start_pos_fallback) + r);
    const int slot_pos = pos % kv_cap;
    const uint16_t* mu_ptr = IS_BATCH ? d_mu_k_ptrs[r] : mu_k_f16;
    uint8_t* kc_ptr = IS_BATCH ? d_k_i2_ptrs[r] : k_cache_i2;
    uint8_t* vc_ptr = IS_BATCH ? d_v_i2_ptrs[r] : v_cache_i2;
    uint16_t* ks_ptr = IS_BATCH ? d_k_sc_ptrs[r] : k_scale_i2;
    uint16_t* vs_ptr = IS_BATCH ? d_v_sc_ptrs[r] : v_scale_i2;

    const __hip_bfloat16* kp = k_in + ((size_t)r * (size_t)Hkv + (size_t)kvh) * 128u + (size_t)lane * 4u;
    const __hip_bfloat16* vp = v_in + ((size_t)r * (size_t)Hkv + (size_t)kvh) * 128u + (size_t)lane * 4u;
    float4 kv = make_float4(mg_bf2f(kp[0]), mg_bf2f(kp[1]), mg_bf2f(kp[2]), mg_bf2f(kp[3]));
    float4 vv = make_float4(mg_bf2f(vp[0]), mg_bf2f(vp[1]), mg_bf2f(vp[2]), mg_bf2f(vp[3]));

    const float kss = mg_pf_w32_sum(mg_pf_f4_dot(kv, kv));
    kv = mg_pf_f4_scale(kv, rsqrtf(kss * (1.0f / 128.0f) + eps));

    if (mu_ptr) {
        const __half* mp = reinterpret_cast<const __half*>(mu_ptr) + (size_t)kvh * 128u + (size_t)lane * 4u;
        const float4 mu = make_float4(__half2float(mp[0]), __half2float(mp[1]), __half2float(mp[2]), __half2float(mp[3]));
        kv = mg_pf_f4_sub(kv, mu);
    }

    mg_pf_rotate128_w32(kv, lane);
    mg_pf_rotate128_w32(vv, lane);

    const float k_inv_sig = rsqrtf(mg_pf_w32_sum(mg_pf_f4_dot(kv, kv)) * (1.0f / 128.0f) + 1e-12f);
    const float v_inv_sig = rsqrtf(mg_pf_w32_sum(mg_pf_f4_dot(vv, vv)) * (1.0f / 128.0f) + 1e-12f);
    float ks_f = 0.0f, vs_f = 0.0f;
    const uint8_t k_pk = mg_pf_quantize4_w32(kv, k_inv_sig, ks_f);
    const uint8_t v_pk = mg_pf_quantize4_w32(vv, v_inv_sig, vs_f);

    const size_t tok_idx = (size_t)slot_pos * (size_t)Hkv + (size_t)kvh;
    kc_ptr[tok_idx * 32u + (size_t)lane] = k_pk;
    vc_ptr[tok_idx * 32u + (size_t)lane] = v_pk;
    if (lane == 0) {
        reinterpret_cast<__half*>(ks_ptr)[tok_idx] = __float2half(ks_f);
        reinterpret_cast<__half*>(vs_ptr)[tok_idx] = __float2half(vs_f);
    }
}

template <int HPW, bool IS_BATCH>
__global__ void mg_pinforge_attn_nolu_splitk_kernel(
    const __hip_bfloat16* __restrict__ q,
    const __hip_bfloat16* __restrict__ gate,
    const uint16_t* __restrict__ mu_k_f16,
    const uint8_t* __restrict__ k_cache_i2,
    const uint8_t* __restrict__ v_cache_i2,
    const uint16_t* __restrict__ k_scale_i2,
    const uint16_t* __restrict__ v_scale_i2,
    uint16_t* const* __restrict__ d_mu_k_ptrs,
    uint8_t* const* __restrict__ d_k_i2_ptrs,
    uint8_t* const* __restrict__ d_v_i2_ptrs,
    uint16_t* const* __restrict__ d_k_sc_ptrs,
    uint16_t* const* __restrict__ d_v_sc_ptrs,
    __hip_bfloat16* __restrict__ out,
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
    constexpr float kLog2E = 1.4426950408889634f;
    const int kv_head = blockIdx.x;
    const int split_id = blockIdx.y;
    const int r = blockIdx.z;
    if (kv_head >= Hkv || split_id >= num_splits || r >= rows) return;

    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gqa = Hq / Hkv;
    const int h_end = kv_head * gqa + gqa;
    const int h_base = kv_head * gqa + wid * HPW;
    if (h_base >= h_end || h_base >= Hq) return;

    const int pos = IS_BATCH ? d_positions[r] : ((d_positions ? *d_positions : start_pos_fallback) + r);
    const uint16_t* mu_ptr = IS_BATCH ? d_mu_k_ptrs[r] : mu_k_f16;
    const uint8_t* kc = IS_BATCH ? d_k_i2_ptrs[r] : k_cache_i2;
    const uint8_t* vc = IS_BATCH ? d_v_i2_ptrs[r] : v_cache_i2;
    const __half* ks_arr = reinterpret_cast<const __half*>(IS_BATCH ? d_k_sc_ptrs[r] : k_scale_i2);
    const __half* vs_arr = reinterpret_cast<const __half*>(IS_BATCH ? d_v_sc_ptrs[r] : v_scale_i2);

    const int k_all_end = (pos >= 0) ? (pos + 1) : 0;
    const int raw_chunk = (k_all_end + num_splits - 1) / num_splits;
    const int chunk = ((raw_chunk + 15) & ~15) > 0 ? ((raw_chunk + 15) & ~15) : 16;
    const int k_begin = split_id * chunk;
    const int k_end = (k_begin + chunk < k_all_end) ? (k_begin + chunk) : k_all_end;

    if (k_begin >= k_end) {
        if (num_splits > 1) {
            if (lane == 0) {
                #pragma unroll
                for (int hi = 0; hi < HPW; ++hi) {
                    const int h = h_base + hi;
                    if (h >= h_end || h >= Hq) continue;
                    const size_t ml_idx = ((size_t)r * (size_t)Hq + (size_t)h) * (size_t)num_splits + (size_t)split_id;
                    partial_m[ml_idx] = -FLT_MAX;
                    partial_l[ml_idx] = 0.0f;
                }
            }
        } else {
            #pragma unroll
            for (int hi = 0; hi < HPW; ++hi) {
                const int h = h_base + hi;
                if (h >= h_end || h >= Hq) continue;
                __hip_bfloat16* op = out + ((size_t)r * (size_t)Hq + (size_t)h) * 128u + (size_t)lane * 4u;
                op[0] = mg_f2bf(0.0f); op[1] = mg_f2bf(0.0f); op[2] = mg_f2bf(0.0f); op[3] = mg_f2bf(0.0f);
            }
        }
        return;
    }

    float4 mu = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (mu_ptr) {
        const __half* mp = reinterpret_cast<const __half*>(mu_ptr) + (size_t)kv_head * 128u + (size_t)lane * 4u;
        mu = make_float4(__half2float(mp[0]), __half2float(mp[1]), __half2float(mp[2]), __half2float(mp[3]));
    }

    const float qscale = rsqrtf(128.0f) * kLog2E;
    float4 q_rot[HPW];
    float q_bias[HPW];
    float4 acc[HPW];
    float m_w[HPW];
    float l_w[HPW];
    #pragma unroll
    for (int hi = 0; hi < HPW; ++hi) {
        const int h = h_base + hi;
        if (h < h_end && h < Hq) {
            const __hip_bfloat16* qp = q + ((size_t)r * (size_t)Hq + (size_t)h) * 128u + (size_t)lane * 4u;
            float4 qv = make_float4(mg_bf2f(qp[0]), mg_bf2f(qp[1]), mg_bf2f(qp[2]), mg_bf2f(qp[3]));
            q_bias[hi] = mg_pf_w32_sum(mg_pf_f4_dot(qv, mu)) * qscale;
            mg_pf_rotate128_w32(qv, lane);
            q_rot[hi] = mg_pf_f4_scale(qv, qscale);
        } else {
            q_bias[hi] = 0.0f;
            q_rot[hi] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        acc[hi] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        m_w[hi] = -FLT_MAX;
        l_w[hi] = 0.0f;
    }

    int kp = k_begin;
    for (; kp + 3 < k_end; kp += 4) {
        float sc[HPW][4];
        float4 vv[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int slot_k = (kp + j) % kv_cap;
            const size_t tok_idx = (size_t)slot_k * (size_t)Hkv + (size_t)kv_head;
            const uint8_t kb = kc[tok_idx * 32u + (size_t)lane];
            const uint8_t vb = vc[tok_idx * 32u + (size_t)lane];
            const float ks_v = __half2float(ks_arr[tok_idx]);
            const float vs_v = __half2float(vs_arr[tok_idx]);
            const float4 kv = mg_pf_decode4_nolu(kb);
            vv[j] = mg_pf_f4_scale(mg_pf_decode4_nolu(vb), vs_v);
            #pragma unroll
            for (int hi = 0; hi < HPW; ++hi) {
                sc[hi][j] = fmaf(mg_pf_w32_sum(mg_pf_f4_dot(q_rot[hi], kv)), ks_v, q_bias[hi]);
            }
        }
        #pragma unroll
        for (int hi = 0; hi < HPW; ++hi) {
            const float tm = fmaxf(fmaxf(sc[hi][0], sc[hi][1]), fmaxf(sc[hi][2], sc[hi][3]));
            const float m_new = fmaxf(m_w[hi], tm);
            const float alpha = (l_w[hi] > 0.0f) ? exp2f(m_w[hi] - m_new) : 0.0f;
            const float p0 = exp2f(sc[hi][0] - m_new);
            const float p1 = exp2f(sc[hi][1] - m_new);
            const float p2 = exp2f(sc[hi][2] - m_new);
            const float p3 = exp2f(sc[hi][3] - m_new);
            l_w[hi] = fmaf(l_w[hi], alpha, (p0 + p1) + (p2 + p3));
            acc[hi].x = fmaf(acc[hi].x, alpha, fmaf(vv[0].x, p0, fmaf(vv[1].x, p1, fmaf(vv[2].x, p2, vv[3].x * p3))));
            acc[hi].y = fmaf(acc[hi].y, alpha, fmaf(vv[0].y, p0, fmaf(vv[1].y, p1, fmaf(vv[2].y, p2, vv[3].y * p3))));
            acc[hi].z = fmaf(acc[hi].z, alpha, fmaf(vv[0].z, p0, fmaf(vv[1].z, p1, fmaf(vv[2].z, p2, vv[3].z * p3))));
            acc[hi].w = fmaf(acc[hi].w, alpha, fmaf(vv[0].w, p0, fmaf(vv[1].w, p1, fmaf(vv[2].w, p2, vv[3].w * p3))));
            m_w[hi] = m_new;
        }
    }
    for (; kp < k_end; ++kp) {
        const int slot_k = kp % kv_cap;
        const size_t tok_idx = (size_t)slot_k * (size_t)Hkv + (size_t)kv_head;
        const uint8_t kb = kc[tok_idx * 32u + (size_t)lane];
        const uint8_t vb = vc[tok_idx * 32u + (size_t)lane];
        const float ks_v = __half2float(ks_arr[tok_idx]);
        const float vs_v = __half2float(vs_arr[tok_idx]);
        const float4 kv = mg_pf_decode4_nolu(kb);
        const float4 vv = mg_pf_f4_scale(mg_pf_decode4_nolu(vb), vs_v);
        #pragma unroll
        for (int hi = 0; hi < HPW; ++hi) {
            const float s = fmaf(mg_pf_w32_sum(mg_pf_f4_dot(q_rot[hi], kv)), ks_v, q_bias[hi]);
            const float m_new = fmaxf(m_w[hi], s);
            const float alpha = (l_w[hi] > 0.0f) ? exp2f(m_w[hi] - m_new) : 0.0f;
            const float pr = exp2f(s - m_new);
            l_w[hi] = fmaf(l_w[hi], alpha, pr);
            acc[hi].x = fmaf(acc[hi].x, alpha, vv.x * pr);
            acc[hi].y = fmaf(acc[hi].y, alpha, vv.y * pr);
            acc[hi].z = fmaf(acc[hi].z, alpha, vv.z * pr);
            acc[hi].w = fmaf(acc[hi].w, alpha, vv.w * pr);
            m_w[hi] = m_new;
        }
    }

    if (num_splits == 1) {
        #pragma unroll
        for (int hi = 0; hi < HPW; ++hi) {
            const int h = h_base + hi;
            if (h >= h_end || h >= Hq) continue;
            const float inv_l = (l_w[hi] > 0.0f) ? (1.0f / l_w[hi]) : 0.0f;
            float4 v_rot = mg_pf_f4_scale(acc[hi], inv_l);
            mg_pf_unrotate128_w32(v_rot, lane);
            const size_t q_off = ((size_t)r * (size_t)Hq + (size_t)h) * 128u + (size_t)lane * 4u;
            const __hip_bfloat16* gp = gate + q_off;
            __hip_bfloat16* op = out + q_off;
            op[0] = mg_f2bf(v_rot.x / (1.0f + expf(-mg_bf2f(gp[0]))));
            op[1] = mg_f2bf(v_rot.y / (1.0f + expf(-mg_bf2f(gp[1]))));
            op[2] = mg_f2bf(v_rot.z / (1.0f + expf(-mg_bf2f(gp[2]))));
            op[3] = mg_f2bf(v_rot.w / (1.0f + expf(-mg_bf2f(gp[3]))));
        }
    } else {
        #pragma unroll
        for (int hi = 0; hi < HPW; ++hi) {
            const int h = h_base + hi;
            if (h >= h_end || h >= Hq) continue;
            const size_t ml_idx = ((size_t)r * (size_t)Hq + (size_t)h) * (size_t)num_splits + (size_t)split_id;
            float* dst_o = partial_o + ml_idx * 128u + (size_t)lane * 4u;
            dst_o[0] = acc[hi].x;
            dst_o[1] = acc[hi].y;
            dst_o[2] = acc[hi].z;
            dst_o[3] = acc[hi].w;
            if (lane == 0) {
                partial_m[ml_idx] = m_w[hi];
                partial_l[ml_idx] = l_w[hi];
            }
        }
    }
}

__global__ void mg_pinforge_attn_splitk_merge_kernel(
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    const float* __restrict__ partial_o,
    const __hip_bfloat16* __restrict__ gate,
    __hip_bfloat16* __restrict__ out,
    int rows,
    int Hq,
    int num_splits) {
    const int h = blockIdx.x;
    const int r = blockIdx.y;
    const int lane = threadIdx.x;
    if (h >= Hq || r >= rows || lane >= 32) return;

    const size_t base = ((size_t)r * (size_t)Hq + (size_t)h) * (size_t)num_splits;
    float gm = -FLT_MAX;
    for (int s = 0; s < num_splits; ++s) {
        const float ms = partial_m[base + (size_t)s];
        if (ms > gm) gm = ms;
    }
    float gl = 0.0f;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int s = 0; s < num_splits; ++s) {
        const float ls = partial_l[base + (size_t)s];
        if (ls > 0.0f) {
            const float w = exp2f(partial_m[base + (size_t)s] - gm);
            gl += ls * w;
            const float* po = partial_o + (base + (size_t)s) * 128u + (size_t)lane * 4u;
            acc.x = fmaf(po[0], w, acc.x);
            acc.y = fmaf(po[1], w, acc.y);
            acc.z = fmaf(po[2], w, acc.z);
            acc.w = fmaf(po[3], w, acc.w);
        }
    }
    const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
    float4 v_rot = mg_pf_f4_scale(acc, inv_l);
    mg_pf_unrotate128_w32(v_rot, lane);

    const size_t q_off = ((size_t)r * (size_t)Hq + (size_t)h) * 128u + (size_t)lane * 4u;
    const __hip_bfloat16* gp = gate + q_off;
    __hip_bfloat16* op = out + q_off;
    op[0] = mg_f2bf(v_rot.x / (1.0f + expf(-mg_bf2f(gp[0]))));
    op[1] = mg_f2bf(v_rot.y / (1.0f + expf(-mg_bf2f(gp[1]))));
    op[2] = mg_f2bf(v_rot.z / (1.0f + expf(-mg_bf2f(gp[2]))));
    op[3] = mg_f2bf(v_rot.w / (1.0f + expf(-mg_bf2f(gp[3]))));
}

template <bool IS_BATCH, bool SINGLE_SPLIT>
__global__ void mg_pinforge_attn_wmma_splitk_kernel(
    const __hip_bfloat16* __restrict__ q,
    const __hip_bfloat16* __restrict__ gate,
    const uint16_t* __restrict__ mu_k_f16,
    const uint8_t* __restrict__ k_cache_i2,
    const uint8_t* __restrict__ v_cache_i2,
    const uint16_t* __restrict__ k_scale_i2,
    const uint16_t* __restrict__ v_scale_i2,
    uint16_t* const* __restrict__ d_mu_k_ptrs,
    uint8_t* const* __restrict__ d_k_i2_ptrs,
    uint8_t* const* __restrict__ d_v_i2_ptrs,
    uint16_t* const* __restrict__ d_k_sc_ptrs,
    uint16_t* const* __restrict__ d_v_sc_ptrs,
    __hip_bfloat16* __restrict__ out,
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
#if MG_IS_GFX11_RDNA3
    constexpr int HD = 128;
    constexpr int BK = 16;
    constexpr float kLog2E = 1.4426950408889634f;
    const int lane = threadIdx.x;
    const int ml = lane & 15;
    const int half = lane >> 4;
    const int kv_head = blockIdx.x;
    const int split_id = blockIdx.y;
    const int r = blockIdx.z;
    if (kv_head >= Hkv || split_id >= num_splits || r >= rows) return;

    const int pos = IS_BATCH ? d_positions[r] : ((d_positions ? *d_positions : start_pos_fallback) + r);
    const uint16_t* mu_ptr = IS_BATCH ? d_mu_k_ptrs[r] : mu_k_f16;
    const uint8_t* kc = IS_BATCH ? d_k_i2_ptrs[r] : k_cache_i2;
    const uint8_t* vc = IS_BATCH ? d_v_i2_ptrs[r] : v_cache_i2;
    const __half* ks_arr = reinterpret_cast<const __half*>(IS_BATCH ? d_k_sc_ptrs[r] : k_scale_i2);
    const __half* vs_arr = reinterpret_cast<const __half*>(IS_BATCH ? d_v_sc_ptrs[r] : v_scale_i2);

    const int k_all_end = (pos >= 0) ? (pos + 1) : 0;
    const int raw_chunk = (k_all_end + num_splits - 1) / num_splits;
    const int chunk = ((raw_chunk + 15) & ~15) > 0 ? ((raw_chunk + 15) & ~15) : 16;
    const int k_begin = split_id * chunk;
    const int k_end = (k_begin + chunk < k_all_end) ? (k_begin + chunk) : k_all_end;

    const int h_base = kv_head * 16;
    if (k_begin >= k_end) {
        if (num_splits > 1) {
            if (half == 0) {
                const int h = h_base + ml;
                const size_t ml_idx = ((size_t)r * (size_t)Hq + (size_t)h) * (size_t)num_splits + (size_t)split_id;
                partial_m[ml_idx] = -FLT_MAX;
                partial_l[ml_idx] = 0.0f;
            }
        } else {
            #pragma unroll
            for (int hi = 0; hi < 16; ++hi) {
                const int h = h_base + hi;
                __hip_bfloat16* op = out + ((size_t)r * (size_t)Hq + (size_t)h) * 128u + (size_t)lane * 4u;
                op[0] = mg_f2bf(0.0f); op[1] = mg_f2bf(0.0f); op[2] = mg_f2bf(0.0f); op[3] = mg_f2bf(0.0f);
            }
        }
        return;
    }

    __shared__ __align__(32) short sh_k[BK][HD + 8];
    __shared__ __align__(32) short sh_v[BK][HD + 8];
    __shared__ __align__(32) short sh_p[16][16];
    __shared__ float sh_qbias[16];

    float4 mu = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (mu_ptr) {
        const __half* mp = reinterpret_cast<const __half*>(mu_ptr) + (size_t)kv_head * 128u + (size_t)lane * 4u;
        mu = make_float4(__half2float(mp[0]), __half2float(mp[1]), __half2float(mp[2]), __half2float(mp[3]));
    }

    const float scale_log2 = rsqrtf((float)HD) * kLog2E;
    #pragma unroll
    for (int hi = 0; hi < 16; ++hi) {
        const int h = h_base + hi;
        const __hip_bfloat16* qp = q + ((size_t)r * (size_t)Hq + (size_t)h) * 128u + (size_t)lane * 4u;
        float4 qv = make_float4(mg_bf2f(qp[0]), mg_bf2f(qp[1]), mg_bf2f(qp[2]), mg_bf2f(qp[3]));
        const float bias = mg_pf_w32_sum(mg_pf_f4_dot(qv, mu)) * scale_log2;
        if (lane == 0) sh_qbias[hi] = bias;
        mg_pf_rotate128_w32(qv, lane);
        uint32_t* dst = reinterpret_cast<uint32_t*>(&sh_k[hi][lane * 4]);
        dst[0] = mg_f32x2_to_bf16x2_u32(qv.x, qv.y);
        dst[1] = mg_f32x2_to_bf16x2_u32(qv.z, qv.w);
    }
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

    mg_s16x16_t q_frag[8];
    #pragma unroll
    for (int dc = 0; dc < 8; ++dc) {
        q_frag[dc] = *reinterpret_cast<const mg_s16x16_t*>(&sh_k[ml][dc * 16]);
    }
    float qbias_row[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        qbias_row[j] = sh_qbias[2 * j + half];
    }

    float m_row[8];
    float l_row[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        m_row[j] = -FLT_MAX;
        l_row[j] = 0.0f;
    }
    mg_f32x8_t o_acc[8];
    #pragma unroll
    for (int dc = 0; dc < 8; ++dc) {
        o_acc[dc] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }

    for (int kb = k_begin; kb < k_end; kb += BK) {
        const int tile_len = (kb + BK <= k_end) ? BK : (k_end - kb);
        for (int tk = 0; tk < BK; ++tk) {
            uint32_t* dst_k = reinterpret_cast<uint32_t*>(&sh_k[tk][lane * 4]);
            uint32_t* dst_v = reinterpret_cast<uint32_t*>(&sh_v[tk][lane * 4]);
            if (tk < tile_len) {
                const int slot_k = (kb + tk) % kv_cap;
                const size_t tok_idx = (size_t)slot_k * (size_t)Hkv + (size_t)kv_head;
                const uint8_t kbyte = kc[tok_idx * 32u + (size_t)lane];
                const uint8_t vbyte = vc[tok_idx * 32u + (size_t)lane];
                const float ks_v = __half2float(ks_arr[tok_idx]);
                const float vs_v = __half2float(vs_arr[tok_idx]);
                const float4 kv = mg_pf_f4_scale(mg_pf_decode4_nolu(kbyte), ks_v);
                const float4 vv = mg_pf_f4_scale(mg_pf_decode4_nolu(vbyte), vs_v);
                dst_k[0] = mg_f32x2_to_bf16x2_u32(kv.x, kv.y);
                dst_k[1] = mg_f32x2_to_bf16x2_u32(kv.z, kv.w);
                dst_v[0] = mg_f32x2_to_bf16x2_u32(vv.x, vv.y);
                dst_v[1] = mg_f32x2_to_bf16x2_u32(vv.z, vv.w);
            } else {
                dst_k[0] = 0u; dst_k[1] = 0u;
                dst_v[0] = 0u; dst_v[1] = 0u;
            }
        }
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

        mg_f32x8_t s_acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int dc = 0; dc < 8; ++dc) {
            const mg_s16x16_t k_frag = *reinterpret_cast<const mg_s16x16_t*>(&sh_k[ml][dc * 16]);
            s_acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(q_frag[dc], k_frag, s_acc);
        }

        const bool valid = (ml < tile_len);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int row_i = 2 * j + half;
            const float sv = valid ? fmaf(s_acc[j], scale_log2, qbias_row[j]) : -FLT_MAX;
            float tmax = sv;
            tmax = fmaxf(tmax, __shfl_xor(tmax, 1));
            tmax = fmaxf(tmax, __shfl_xor(tmax, 2));
            tmax = fmaxf(tmax, __shfl_xor(tmax, 4));
            tmax = fmaxf(tmax, __shfl_xor(tmax, 8));

            const float m_new = fmaxf(m_row[j], tmax);
            const float alpha = (m_row[j] > -1e30f) ? exp2f(m_row[j] - m_new) : 0.0f;
            const float pv = valid ? exp2f(sv - m_new) : 0.0f;
            float psum = pv;
            psum += __shfl_xor(psum, 1);
            psum += __shfl_xor(psum, 2);
            psum += __shfl_xor(psum, 4);
            psum += __shfl_xor(psum, 8);
            l_row[j] = l_row[j] * alpha + psum;
            m_row[j] = m_new;
            #pragma unroll
            for (int dc = 0; dc < 8; ++dc) {
                o_acc[dc][j] *= alpha;
            }
            sh_p[row_i][ml] = mg_f32_to_bf16_bits(pv);
        }
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

        const mg_s16x16_t p_frag = *reinterpret_cast<const mg_s16x16_t*>(&sh_p[ml][0]);
        #pragma unroll
        for (int dc = 0; dc < 8; ++dc) {
            mg_s16x16_t v_frag;
            const int d_col = dc * 16 + ml;
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                v_frag[k] = sh_v[k][d_col];
            }
            o_acc[dc] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(p_frag, v_frag, o_acc[dc]);
        }
    }

    if constexpr (SINGLE_SPLIT) {
        __shared__ float sh_out[16][HD];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int row_i = 2 * j + half;
            const float inv_l = (l_row[j] > 0.0f) ? (1.0f / l_row[j]) : 0.0f;
            #pragma unroll
            for (int dc = 0; dc < 8; ++dc) {
                sh_out[row_i][dc * 16 + ml] = o_acc[dc][j] * inv_l;
            }
        }
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        #pragma unroll
        for (int hi = 0; hi < 16; ++hi) {
            const int h = h_base + hi;
            float4 v_rot = *reinterpret_cast<const float4*>(&sh_out[hi][lane * 4]);
            mg_pf_unrotate128_w32(v_rot, lane);
            const size_t q_off = ((size_t)r * (size_t)Hq + (size_t)h) * 128u + (size_t)lane * 4u;
            const __hip_bfloat16* gp = gate + q_off;
            __hip_bfloat16* op = out + q_off;
            op[0] = mg_f2bf(v_rot.x / (1.0f + expf(-mg_bf2f(gp[0]))));
            op[1] = mg_f2bf(v_rot.y / (1.0f + expf(-mg_bf2f(gp[1]))));
            op[2] = mg_f2bf(v_rot.z / (1.0f + expf(-mg_bf2f(gp[2]))));
            op[3] = mg_f2bf(v_rot.w / (1.0f + expf(-mg_bf2f(gp[3]))));
        }
    } else {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int h = h_base + 2 * j + half;
            const size_t ml_idx = ((size_t)r * (size_t)Hq + (size_t)h) * (size_t)num_splits + (size_t)split_id;
            float* dst_o = partial_o + ml_idx * (size_t)HD;
            #pragma unroll
            for (int dc = 0; dc < 8; ++dc) {
                dst_o[dc * 16 + ml] = o_acc[dc][j];
            }
            if (ml == 0) {
                partial_m[ml_idx] = m_row[j];
                partial_l[ml_idx] = l_row[j];
            }
        }
    }
#else
    (void)q; (void)gate; (void)mu_k_f16; (void)k_cache_i2; (void)v_cache_i2;
    (void)k_scale_i2; (void)v_scale_i2; (void)d_mu_k_ptrs; (void)d_k_i2_ptrs;
    (void)d_v_i2_ptrs; (void)d_k_sc_ptrs; (void)d_v_sc_ptrs; (void)out;
    (void)partial_m; (void)partial_l; (void)partial_o; (void)d_positions;
    (void)start_pos_fallback; (void)rows; (void)Hq; (void)Hkv; (void)kv_cap; (void)num_splits;
#endif
}

#if MG_IS_CDNA_MFMA
__device__ __forceinline__ uint2 mg_pf_decode4_bf16x4(uint8_t pk) {
    constexpr uint32_t kLoBytes = 0xC1E8E8C1u;
    constexpr uint32_t kHiBytes = 0x3F3EBEBFu;
    const uint32_t b1 = (uint32_t)pk;
    const uint32_t b2 = b1 >> 4;
    const uint32_t i0 = ((b1 & 1u) << 1) | (b2 & 1u);
    const uint32_t i1 = (b1 & 2u) | ((b2 >> 1) & 1u);
    const uint32_t i2 = ((b1 >> 1) & 2u) | ((b2 >> 2) & 1u);
    const uint32_t i3 = ((b1 >> 2) & 2u) | ((b2 >> 3) & 1u);
    const uint32_t s01 = i0 | ((i0 + 4u) << 8) | (i1 << 16) | ((i1 + 4u) << 24);
    const uint32_t s23 = i2 | ((i2 + 4u) << 8) | (i3 << 16) | ((i3 + 4u) << 24);
    return make_uint2(
        __builtin_amdgcn_perm(kHiBytes, kLoBytes, s01),
        __builtin_amdgcn_perm(kHiBytes, kLoBytes, s23));
}
#endif

__global__ void mg_pinforge_attn_prefill_mfma_cdna_kernel(
    const __hip_bfloat16* __restrict__ q,
    const __hip_bfloat16* __restrict__ gate,
    const uint16_t* __restrict__ mu_k_f16,
    const uint8_t* __restrict__ k_cache_i2,
    const uint8_t* __restrict__ v_cache_i2,
    const uint16_t* __restrict__ k_scale_i2,
    const uint16_t* __restrict__ v_scale_i2,
    __hip_bfloat16* __restrict__ out,
    int start_pos,
    int T,
    int Hq,
    int Hkv,
    int kv_cap) {
#if MG_IS_CDNA_MFMA
    constexpr int HD = 128;
    constexpr float kLog2E = 1.4426950408889634f;
    const int h = blockIdx.x;
    const int t_block = blockIdx.y * 64;
    if (h >= Hq || t_block >= T) return;

    const int wid = threadIdx.x >> 6;
    const int lane = threadIdx.x & 63;
    const int sub_w = lane >> 5;
    const int sub_l = lane & 31;
    const int q_local = lane & 15;
    const int k_grp = lane >> 4;
    const int t_q = t_block + wid * 16 + q_local;
    const bool q_valid = (t_q < T);

    const int kv_head = h / (Hq / Hkv);
    const int q_pos = start_pos + t_q;
    const float scale_log2 = rsqrtf((float)HD) * kLog2E;

    alignas(16) __shared__ union {
        struct {
            short s_K[32][136];
            short s_VT[128][40];
        } kv;
        short s_Q[4][16][136];
        float s_out[4][2][128];
    } smem;
    __shared__ float s_qbias[4][16];
    __shared__ float s_ks[32];
    __shared__ float s_vs[32];

    float4 mu = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (mu_k_f16) {
        const __half* mp = reinterpret_cast<const __half*>(mu_k_f16) + (size_t)kv_head * 128u + (size_t)sub_l * 4u;
        mu = make_float4(__half2float(mp[0]), __half2float(mp[1]), __half2float(mp[2]), __half2float(mp[3]));
    }

    for (int ti = sub_w; ti < 16; ti += 2) {
        const int t_cur = t_block + wid * 16 + ti;
        uint32_t* dst = reinterpret_cast<uint32_t*>(&smem.s_Q[wid][ti][sub_l * 4]);
        if (t_cur < T) {
            const __hip_bfloat16* qp = q + ((size_t)t_cur * (size_t)Hq + (size_t)h) * 128u + (size_t)sub_l * 4u;
            float4 qv = make_float4(mg_bf2f(qp[0]), mg_bf2f(qp[1]), mg_bf2f(qp[2]), mg_bf2f(qp[3]));
            const float bias = mg_pf_w32_sum(mg_pf_f4_dot(qv, mu)) * scale_log2;
            if (sub_l == 0) s_qbias[wid][ti] = bias;
            mg_pf_rotate128_w32(qv, sub_l);
            dst[0] = mg_f32x2_to_bf16x2_u32(qv.x, qv.y);
            dst[1] = mg_f32x2_to_bf16x2_u32(qv.z, qv.w);
        } else {
            if (sub_l == 0) s_qbias[wid][ti] = 0.0f;
            dst[0] = 0u;
            dst[1] = 0u;
        }
    }
    __syncthreads();

    const float q_bias_val = s_qbias[wid][q_local];
#if defined(__gfx950__)
    mg_s16x8_gfx950_t q_reg[4];
    #pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
        const uint4 qv = *reinterpret_cast<const uint4*>(&smem.s_Q[wid][q_local][kt * 32 + k_grp * 8]);
        q_reg[kt] = __builtin_bit_cast(mg_s16x8_gfx950_t, qv);
    }
#else
    mg_bf16x4_t q_lo[4];
    mg_bf16x4_t q_hi[4];
    #pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
        const int d0 = kt * 32 + k_grp * 4;
        const uint2 qlo = *reinterpret_cast<const uint2*>(&smem.s_Q[wid][q_local][d0]);
        const uint2 qhi = *reinterpret_cast<const uint2*>(&smem.s_Q[wid][q_local][d0 + 16]);
        q_lo[kt] = *reinterpret_cast<const mg_bf16x4_t*>(&qlo);
        q_hi[kt] = *reinterpret_cast<const mg_bf16x4_t*>(&qhi);
    }
#endif
    __syncthreads();

    float m_val = -FLT_MAX;
    float l_val = 0.0f;
    mg_f32x4_t o_acc[8];
    #pragma unroll
    for (int dt = 0; dt < 8; ++dt) o_acc[dt] = {0.0f, 0.0f, 0.0f, 0.0f};

    const int t_last = (t_block + 63 < T) ? (t_block + 63) : (T - 1);
    const int k_max = start_pos + t_last + 1;
    const int wave_t0 = t_block + wid * 16;
    const int wave_max_t = (wave_t0 + 15 < T) ? (wave_t0 + 15) : (T - 1);
    const int wave_max_pos = start_pos + wave_max_t;

    const __half* ks_arr = reinterpret_cast<const __half*>(k_scale_i2);
    const __half* vs_arr = reinterpret_cast<const __half*>(v_scale_i2);
    const int tj = threadIdx.x >> 3;
    const int tw = threadIdx.x & 7;

    for (int kp0 = 0; kp0 < k_max; kp0 += 32) {
        const int tile_len = (kp0 + 32 <= k_max) ? 32 : (k_max - kp0);
        if (tj < tile_len) {
            const int slot_k = (kp0 + tj) % kv_cap;
            const size_t tok_idx = (size_t)slot_k * (size_t)Hkv + (size_t)kv_head;
            const uint32_t k4b = *reinterpret_cast<const uint32_t*>(k_cache_i2 + tok_idx * 32u + (size_t)tw * 4u);
            const uint32_t v4b = *reinterpret_cast<const uint32_t*>(v_cache_i2 + tok_idx * 32u + (size_t)tw * 4u);
            const int d_base = tw * 16;
            #pragma unroll
            for (int bi = 0; bi < 4; ++bi) {
                const uint8_t kb = static_cast<uint8_t>((k4b >> (bi * 8)) & 0xFFu);
                const uint8_t vb = static_cast<uint8_t>((v4b >> (bi * 8)) & 0xFFu);
                const uint2 kd = mg_pf_decode4_bf16x4(kb);
                const uint2 vd = mg_pf_decode4_bf16x4(vb);
                const int d0 = d_base + bi * 4;
                *reinterpret_cast<uint2*>(&smem.kv.s_K[tj][d0]) = kd;
                const short* vs = reinterpret_cast<const short*>(&vd);
                smem.kv.s_VT[d0 + 0][tj] = vs[0];
                smem.kv.s_VT[d0 + 1][tj] = vs[1];
                smem.kv.s_VT[d0 + 2][tj] = vs[2];
                smem.kv.s_VT[d0 + 3][tj] = vs[3];
            }
            if (tw == 0) {
                s_ks[tj] = __half2float(ks_arr[tok_idx]);
                s_vs[tj] = __half2float(vs_arr[tok_idx]);
            }
        } else {
            const int d_base = tw * 16;
            #pragma unroll
            for (int u = 0; u < 16; ++u) smem.kv.s_VT[d_base + u][tj] = 0;
            if (tw == 0) {
                s_ks[tj] = 0.0f;
                s_vs[tj] = 0.0f;
            }
        }
        __syncthreads();

        if (wave_t0 < T && kp0 <= wave_max_pos) {
#if defined(__gfx950__)
            mg_f32x4_t s_acc0 = {0.0f, 0.0f, 0.0f, 0.0f};
            mg_f32x4_t s_acc1 = {0.0f, 0.0f, 0.0f, 0.0f};
            const bool k0_valid = (q_local < tile_len);
            const bool k1_valid = (16 + q_local < tile_len);
            #pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                mg_s16x8_gfx950_t k0_reg = {0, 0, 0, 0, 0, 0, 0, 0};
                mg_s16x8_gfx950_t k1_reg = {0, 0, 0, 0, 0, 0, 0, 0};
                const int d0 = kt * 32 + k_grp * 8;
                if (k0_valid) {
                    const uint4 kv = *reinterpret_cast<const uint4*>(&smem.kv.s_K[q_local][d0]);
                    k0_reg = __builtin_bit_cast(mg_s16x8_gfx950_t, kv);
                }
                if (k1_valid) {
                    const uint4 kv = *reinterpret_cast<const uint4*>(&smem.kv.s_K[16 + q_local][d0]);
                    k1_reg = __builtin_bit_cast(mg_s16x8_gfx950_t, kv);
                }
                s_acc0 = __builtin_amdgcn_mfma_f32_16x16x32_bf16(k0_reg, q_reg[kt], s_acc0, 0, 0, 0);
                s_acc1 = __builtin_amdgcn_mfma_f32_16x16x32_bf16(k1_reg, q_reg[kt], s_acc1, 0, 0, 0);
            }

            float loc_max = -FLT_MAX;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int j0 = k_grp * 4 + i;
                const int kp_0 = kp0 + j0;
                if (q_valid && j0 < tile_len && kp_0 <= q_pos) {
                    const float sc = fmaf(s_acc0[i], s_ks[j0] * scale_log2, q_bias_val);
                    s_acc0[i] = sc;
                    loc_max = fmaxf(loc_max, sc);
                } else {
                    s_acc0[i] = -FLT_MAX;
                }
                const int j1 = 16 + j0;
                const int kp_1 = kp0 + j1;
                if (q_valid && j1 < tile_len && kp_1 <= q_pos) {
                    const float sc = fmaf(s_acc1[i], s_ks[j1] * scale_log2, q_bias_val);
                    s_acc1[i] = sc;
                    loc_max = fmaxf(loc_max, sc);
                } else {
                    s_acc1[i] = -FLT_MAX;
                }
            }
            loc_max = fmaxf(loc_max, __shfl_xor(loc_max, 16));
            loc_max = fmaxf(loc_max, __shfl_xor(loc_max, 32));

            const bool has_valid = (loc_max > -1e30f);
            const float m_new = has_valid ? fmaxf(m_val, loc_max) : m_val;
            const float alpha = (has_valid && l_val > 0.0f) ? exp2f(m_val - m_new) : 1.0f;
            l_val *= alpha;
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                o_acc[dt][0] *= alpha;
                o_acc[dt][1] *= alpha;
                o_acc[dt][2] *= alpha;
                o_acc[dt][3] *= alpha;
            }

            float loc_sum = 0.0f;
            mg_bf16x8_gfx950_t p_bf;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int j0 = k_grp * 4 + i;
                const int j1 = 16 + j0;
                const float p0 = (has_valid && s_acc0[i] > -1e30f) ? exp2f(s_acc0[i] - m_new) : 0.0f;
                const float p1 = (has_valid && s_acc1[i] > -1e30f) ? exp2f(s_acc1[i] - m_new) : 0.0f;
                loc_sum += p0 + p1;
                p_bf[i] = static_cast<__bf16>(p0 * s_vs[j0]);
                p_bf[4 + i] = static_cast<__bf16>(p1 * s_vs[j1]);
            }
            loc_sum += __shfl_xor(loc_sum, 16);
            loc_sum += __shfl_xor(loc_sum, 32);
            l_val += loc_sum;
            m_val = m_new;

            const mg_s16x8_gfx950_t p_reg = __builtin_bit_cast(mg_s16x8_gfx950_t, p_bf);
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                const int d_col = dt * 16 + q_local;
                const uint2 v0 = *reinterpret_cast<const uint2*>(&smem.kv.s_VT[d_col][k_grp * 4]);
                const uint2 v1 = *reinterpret_cast<const uint2*>(&smem.kv.s_VT[d_col][16 + k_grp * 4]);
                const uint4 vv = make_uint4(v0.x, v0.y, v1.x, v1.y);
                const mg_s16x8_gfx950_t v_reg = __builtin_bit_cast(mg_s16x8_gfx950_t, vv);
                o_acc[dt] = __builtin_amdgcn_mfma_f32_16x16x32_bf16(v_reg, p_reg, o_acc[dt], 0, 0, 0);
            }
#else
            for (int sub = 0; sub < tile_len; sub += 16) {
                const int sub_len = (sub + 16 <= tile_len) ? 16 : (tile_len - sub);
                const int kp_sub = kp0 + sub;
                if (wave_max_pos < kp_sub) break;

                mg_f32x4_t s_acc = {0.0f, 0.0f, 0.0f, 0.0f};
                const int k_row = sub + q_local;
                const bool k_row_valid = (q_local < sub_len);
                #pragma unroll
                for (int kt = 0; kt < 4; ++kt) {
                    mg_bf16x4_t k_lo = {0, 0, 0, 0};
                    mg_bf16x4_t k_hi = {0, 0, 0, 0};
                    if (k_row_valid) {
                        const int d0 = kt * 32 + k_grp * 4;
                        const uint2 klo = *reinterpret_cast<const uint2*>(&smem.kv.s_K[k_row][d0]);
                        const uint2 khi = *reinterpret_cast<const uint2*>(&smem.kv.s_K[k_row][d0 + 16]);
                        k_lo = *reinterpret_cast<const mg_bf16x4_t*>(&klo);
                        k_hi = *reinterpret_cast<const mg_bf16x4_t*>(&khi);
                    }
                    s_acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(k_lo, q_lo[kt], s_acc, 0, 0, 0);
                    s_acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(k_hi, q_hi[kt], s_acc, 0, 0, 0);
                }

                float loc_max = -FLT_MAX;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int j_local = k_grp * 4 + i;
                    const int kp = kp_sub + j_local;
                    if (q_valid && j_local < sub_len && kp <= q_pos) {
                        const float sc = fmaf(s_acc[i], s_ks[sub + j_local] * scale_log2, q_bias_val);
                        s_acc[i] = sc;
                        loc_max = fmaxf(loc_max, sc);
                    } else {
                        s_acc[i] = -FLT_MAX;
                    }
                }
                loc_max = fmaxf(loc_max, __shfl_xor(loc_max, 16));
                loc_max = fmaxf(loc_max, __shfl_xor(loc_max, 32));

                const bool has_valid = (loc_max > -1e30f);
                const float m_new = has_valid ? fmaxf(m_val, loc_max) : m_val;
                const float alpha = (has_valid && l_val > 0.0f) ? exp2f(m_val - m_new) : 1.0f;
                l_val *= alpha;
                #pragma unroll
                for (int dt = 0; dt < 8; ++dt) {
                    o_acc[dt][0] *= alpha;
                    o_acc[dt][1] *= alpha;
                    o_acc[dt][2] *= alpha;
                    o_acc[dt][3] *= alpha;
                }

                float loc_sum = 0.0f;
                mg_bf16x4_t p_reg;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int j_local = k_grp * 4 + i;
                    const float p = (has_valid && s_acc[i] > -1e30f) ? exp2f(s_acc[i] - m_new) : 0.0f;
                    loc_sum += p;
                    p_reg[i] = mg_f32_to_bf16_bits(p * s_vs[sub + j_local]);
                }
                loc_sum += __shfl_xor(loc_sum, 16);
                loc_sum += __shfl_xor(loc_sum, 32);
                l_val += loc_sum;
                m_val = m_new;

                #pragma unroll
                for (int dt = 0; dt < 8; ++dt) {
                    const int d_col = dt * 16 + q_local;
                    mg_bf16x4_t v_reg;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const int j_local = k_grp * 4 + i;
                        v_reg[i] = (j_local < sub_len) ? smem.kv.s_VT[d_col][sub + j_local] : (short)0;
                    }
                    o_acc[dt] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(v_reg, p_reg, o_acc[dt], 0, 0, 0);
                }
            }
#endif
        }
        __syncthreads();
    }

    const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
    for (int base_t = 0; base_t < 16; base_t += 2) {
        if (q_local == base_t || q_local == base_t + 1) {
            const int slot = q_local - base_t;
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                const int d0 = dt * 16 + k_grp * 4;
                smem.s_out[wid][slot][d0 + 0] = o_acc[dt][0] * inv_l;
                smem.s_out[wid][slot][d0 + 1] = o_acc[dt][1] * inv_l;
                smem.s_out[wid][slot][d0 + 2] = o_acc[dt][2] * inv_l;
                smem.s_out[wid][slot][d0 + 3] = o_acc[dt][3] * inv_l;
            }
        }
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        const int t_cur = t_block + wid * 16 + base_t + sub_w;
        if (t_cur < T) {
            float4 v_rot = *reinterpret_cast<const float4*>(&smem.s_out[wid][sub_w][sub_l * 4]);
            mg_pf_unrotate128_w32(v_rot, sub_l);
            const size_t q_off = ((size_t)t_cur * (size_t)Hq + (size_t)h) * 128u + (size_t)sub_l * 4u;
            const __hip_bfloat16* gp = gate + q_off;
            __hip_bfloat16* op = out + q_off;
            op[0] = mg_f2bf(v_rot.x / (1.0f + expf(-mg_bf2f(gp[0]))));
            op[1] = mg_f2bf(v_rot.y / (1.0f + expf(-mg_bf2f(gp[1]))));
            op[2] = mg_f2bf(v_rot.z / (1.0f + expf(-mg_bf2f(gp[2]))));
            op[3] = mg_f2bf(v_rot.w / (1.0f + expf(-mg_bf2f(gp[3]))));
        }
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    }
#else
    (void)q; (void)gate; (void)mu_k_f16; (void)k_cache_i2; (void)v_cache_i2;
    (void)k_scale_i2; (void)v_scale_i2; (void)out;
    (void)start_pos; (void)T; (void)Hq; (void)Hkv; (void)kv_cap;
#endif
}

template <bool IS_BATCH>
__global__ void mg_pinforge_attn_gqa_mfma_splitk_cdna_kernel(
    const __hip_bfloat16* __restrict__ q,
    const __hip_bfloat16* __restrict__ gate,
    const uint16_t* __restrict__ mu_k_f16,
    const uint8_t* __restrict__ k_cache_i2,
    const uint8_t* __restrict__ v_cache_i2,
    const uint16_t* __restrict__ k_scale_i2,
    const uint16_t* __restrict__ v_scale_i2,
    uint16_t* const* __restrict__ d_mu_k_ptrs,
    uint8_t* const* __restrict__ d_k_i2_ptrs,
    uint8_t* const* __restrict__ d_v_i2_ptrs,
    uint16_t* const* __restrict__ d_k_sc_ptrs,
    uint16_t* const* __restrict__ d_v_sc_ptrs,
    __hip_bfloat16* __restrict__ out,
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
#if MG_IS_CDNA_MFMA
    constexpr int HD = 128;
    constexpr float kLog2E = 1.4426950408889634f;
    const int kv_head = blockIdx.x;
    const int split_id = blockIdx.y;
    const int r = blockIdx.z;
    if (kv_head >= Hkv || split_id >= num_splits || r >= rows) return;

    const int lane = threadIdx.x;
    const int sub_w = lane >> 5;
    const int sub_l = lane & 31;
    const int q_local = lane & 15;
    const int k_grp = lane >> 4;
    const int h_base = kv_head * 16;
    const int h = h_base + q_local;

    const int pos = IS_BATCH ? d_positions[r] : ((d_positions ? *d_positions : start_pos_fallback) + r);
    const uint16_t* mu_ptr = IS_BATCH ? d_mu_k_ptrs[r] : mu_k_f16;
    const uint8_t* kc = IS_BATCH ? d_k_i2_ptrs[r] : k_cache_i2;
    const uint8_t* vc = IS_BATCH ? d_v_i2_ptrs[r] : v_cache_i2;
    const __half* ks_arr = reinterpret_cast<const __half*>(IS_BATCH ? d_k_sc_ptrs[r] : k_scale_i2);
    const __half* vs_arr = reinterpret_cast<const __half*>(IS_BATCH ? d_v_sc_ptrs[r] : v_scale_i2);

    const int k_all_end = (pos >= 0) ? (pos + 1) : 0;
#if defined(__gfx950__)
    constexpr int kChunkAlign = 32;
#else
    constexpr int kChunkAlign = 16;
#endif
    const int raw_chunk = (k_all_end + num_splits - 1) / num_splits;
    const int aligned_chunk = (raw_chunk + kChunkAlign - 1) & ~(kChunkAlign - 1);
    const int chunk = (aligned_chunk > 0) ? aligned_chunk : kChunkAlign;
    const int k_begin = split_id * chunk;
    const int k_end = (k_begin + chunk < k_all_end) ? (k_begin + chunk) : k_all_end;

    if (k_begin >= k_end) {
        if (num_splits > 1) {
            if (k_grp == 0) {
                const size_t ml_idx = ((size_t)r * (size_t)Hq + (size_t)h) * (size_t)num_splits + (size_t)split_id;
                partial_m[ml_idx] = -FLT_MAX;
                partial_l[ml_idx] = 0.0f;
            }
        } else {
            __hip_bfloat16* o_ptr = out + ((size_t)r * (size_t)Hq + (size_t)h) * (size_t)HD;
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                const int d0 = dt * 16 + k_grp * 4;
                *reinterpret_cast<uint2*>(o_ptr + d0) = make_uint2(0u, 0u);
            }
        }
        return;
    }

    const float scale_log2 = rsqrtf((float)HD) * kLog2E;

#if defined(__gfx950__)
    alignas(16) __shared__ union {
        struct {
            short s_K[32][136];
            short s_VT[128][40];
        } kv;
        float s_out[16][128];
    } smem;
    __shared__ float s_ks[32];
    __shared__ float s_vs[32];
#else
    alignas(16) __shared__ union {
        struct {
            short s_K[16][136];
            short s_VT[128][24];
        } kv;
        float s_out[16][128];
    } smem;
    __shared__ float s_ks[16];
    __shared__ float s_vs[16];
#endif
    __shared__ float s_qbias[16];

    float4 mu = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (mu_ptr) {
        const __half* mp = reinterpret_cast<const __half*>(mu_ptr) + (size_t)kv_head * 128u + (size_t)sub_l * 4u;
        mu = make_float4(__half2float(mp[0]), __half2float(mp[1]), __half2float(mp[2]), __half2float(mp[3]));
    }

    for (int hi = sub_w; hi < 16; hi += 2) {
        const int cur_h = h_base + hi;
        const __hip_bfloat16* qp = q + ((size_t)r * (size_t)Hq + (size_t)cur_h) * 128u + (size_t)sub_l * 4u;
        float4 qv = make_float4(mg_bf2f(qp[0]), mg_bf2f(qp[1]), mg_bf2f(qp[2]), mg_bf2f(qp[3]));
        const float bias = mg_pf_w32_sum(mg_pf_f4_dot(qv, mu)) * scale_log2;
        if (sub_l == 0) s_qbias[hi] = bias;
        mg_pf_rotate128_w32(qv, sub_l);
        uint32_t* dst = reinterpret_cast<uint32_t*>(&smem.kv.s_K[hi][sub_l * 4]);
        dst[0] = mg_f32x2_to_bf16x2_u32(qv.x, qv.y);
        dst[1] = mg_f32x2_to_bf16x2_u32(qv.z, qv.w);
    }
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

    const float q_bias_val = s_qbias[q_local];
#if defined(__gfx950__)
    mg_s16x8_gfx950_t q_reg[4];
    #pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
        const uint4 qv = *reinterpret_cast<const uint4*>(&smem.kv.s_K[q_local][kt * 32 + k_grp * 8]);
        q_reg[kt] = __builtin_bit_cast(mg_s16x8_gfx950_t, qv);
    }
#else
    mg_bf16x4_t q_lo[4];
    mg_bf16x4_t q_hi[4];
    #pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
        const int d0 = kt * 32 + k_grp * 4;
        const uint2 qlo = *reinterpret_cast<const uint2*>(&smem.kv.s_K[q_local][d0]);
        const uint2 qhi = *reinterpret_cast<const uint2*>(&smem.kv.s_K[q_local][d0 + 16]);
        q_lo[kt] = *reinterpret_cast<const mg_bf16x4_t*>(&qlo);
        q_hi[kt] = *reinterpret_cast<const mg_bf16x4_t*>(&qhi);
    }
#endif
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

    float m_val = -FLT_MAX;
    float l_val = 0.0f;
    mg_f32x4_t o_acc[8];
    #pragma unroll
    for (int dt = 0; dt < 8; ++dt) o_acc[dt] = {0.0f, 0.0f, 0.0f, 0.0f};

#if defined(__gfx950__)
    const int ld_j = lane >> 1;
    const int ld_half = lane & 1;
    for (int kb = k_begin; kb < k_end; kb += 32) {
        const int tile_len = (kb + 32 <= k_end) ? 32 : (k_end - kb);
        if (ld_j < tile_len) {
            const int slot_k = (kb + ld_j) % kv_cap;
            const size_t tok_idx = (size_t)slot_k * (size_t)Hkv + (size_t)kv_head;
            const uint4 k16 = *reinterpret_cast<const uint4*>(kc + tok_idx * 32u + (size_t)ld_half * 16u);
            const uint4 v16 = *reinterpret_cast<const uint4*>(vc + tok_idx * 32u + (size_t)ld_half * 16u);
            const uint32_t kwords[4] = {k16.x, k16.y, k16.z, k16.w};
            const uint32_t vwords[4] = {v16.x, v16.y, v16.z, v16.w};
            #pragma unroll
            for (int wi = 0; wi < 4; ++wi) {
                const uint32_t kw = kwords[wi];
                const uint32_t vw = vwords[wi];
                const int d_w = ld_half * 64 + wi * 16;
                #pragma unroll
                for (int bi = 0; bi < 4; ++bi) {
                    const uint8_t kbyte = static_cast<uint8_t>((kw >> (bi * 8)) & 0xFFu);
                    const uint8_t vbyte = static_cast<uint8_t>((vw >> (bi * 8)) & 0xFFu);
                    const uint2 kd = mg_pf_decode4_bf16x4(kbyte);
                    const uint2 vd = mg_pf_decode4_bf16x4(vbyte);
                    const int d0 = d_w + bi * 4;
                    *reinterpret_cast<uint2*>(&smem.kv.s_K[ld_j][d0]) = kd;
                    const short* vs = reinterpret_cast<const short*>(&vd);
                    smem.kv.s_VT[d0 + 0][ld_j] = vs[0];
                    smem.kv.s_VT[d0 + 1][ld_j] = vs[1];
                    smem.kv.s_VT[d0 + 2][ld_j] = vs[2];
                    smem.kv.s_VT[d0 + 3][ld_j] = vs[3];
                }
            }
            if (ld_half == 0) {
                s_ks[ld_j] = __half2float(ks_arr[tok_idx]);
                s_vs[ld_j] = __half2float(vs_arr[tok_idx]);
            }
        } else {
            const int d_base = ld_half * 64;
            #pragma unroll
            for (int u = 0; u < 64; ++u) smem.kv.s_VT[d_base + u][ld_j] = 0;
            if (ld_half == 0) {
                s_ks[ld_j] = 0.0f;
                s_vs[ld_j] = 0.0f;
            }
        }
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

        mg_f32x4_t s_acc0 = {0.0f, 0.0f, 0.0f, 0.0f};
        mg_f32x4_t s_acc1 = {0.0f, 0.0f, 0.0f, 0.0f};
        const bool k0_valid = (q_local < tile_len);
        const bool k1_valid = (16 + q_local < tile_len);
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            mg_s16x8_gfx950_t k0_reg = {0, 0, 0, 0, 0, 0, 0, 0};
            mg_s16x8_gfx950_t k1_reg = {0, 0, 0, 0, 0, 0, 0, 0};
            const int d0 = kt * 32 + k_grp * 8;
            if (k0_valid) {
                const uint4 kv = *reinterpret_cast<const uint4*>(&smem.kv.s_K[q_local][d0]);
                k0_reg = __builtin_bit_cast(mg_s16x8_gfx950_t, kv);
            }
            if (k1_valid) {
                const uint4 kv = *reinterpret_cast<const uint4*>(&smem.kv.s_K[16 + q_local][d0]);
                k1_reg = __builtin_bit_cast(mg_s16x8_gfx950_t, kv);
            }
            s_acc0 = __builtin_amdgcn_mfma_f32_16x16x32_bf16(k0_reg, q_reg[kt], s_acc0, 0, 0, 0);
            s_acc1 = __builtin_amdgcn_mfma_f32_16x16x32_bf16(k1_reg, q_reg[kt], s_acc1, 0, 0, 0);
        }

        float loc_max = -FLT_MAX;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int j0 = k_grp * 4 + i;
            if (j0 < tile_len) {
                const float sc = fmaf(s_acc0[i], s_ks[j0] * scale_log2, q_bias_val);
                s_acc0[i] = sc;
                loc_max = fmaxf(loc_max, sc);
            } else {
                s_acc0[i] = -FLT_MAX;
            }
            const int j1 = 16 + j0;
            if (j1 < tile_len) {
                const float sc = fmaf(s_acc1[i], s_ks[j1] * scale_log2, q_bias_val);
                s_acc1[i] = sc;
                loc_max = fmaxf(loc_max, sc);
            } else {
                s_acc1[i] = -FLT_MAX;
            }
        }
        loc_max = fmaxf(loc_max, __shfl_xor(loc_max, 16));
        loc_max = fmaxf(loc_max, __shfl_xor(loc_max, 32));

        const float m_new = fmaxf(m_val, loc_max);
        const float alpha = (l_val > 0.0f) ? exp2f(m_val - m_new) : 0.0f;
        l_val *= alpha;
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            o_acc[dt][0] *= alpha;
            o_acc[dt][1] *= alpha;
            o_acc[dt][2] *= alpha;
            o_acc[dt][3] *= alpha;
        }

        float loc_sum = 0.0f;
        mg_bf16x8_gfx950_t p_bf;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int j0 = k_grp * 4 + i;
            const int j1 = 16 + j0;
            const float p0 = (s_acc0[i] > -1e30f) ? exp2f(s_acc0[i] - m_new) : 0.0f;
            const float p1 = (s_acc1[i] > -1e30f) ? exp2f(s_acc1[i] - m_new) : 0.0f;
            loc_sum += p0 + p1;
            p_bf[i] = static_cast<__bf16>(p0 * s_vs[j0]);
            p_bf[4 + i] = static_cast<__bf16>(p1 * s_vs[j1]);
        }
        loc_sum += __shfl_xor(loc_sum, 16);
        loc_sum += __shfl_xor(loc_sum, 32);
        l_val += loc_sum;
        m_val = m_new;

        const mg_s16x8_gfx950_t p_reg = __builtin_bit_cast(mg_s16x8_gfx950_t, p_bf);
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            const int d_col = dt * 16 + q_local;
            const uint2 v0 = *reinterpret_cast<const uint2*>(&smem.kv.s_VT[d_col][k_grp * 4]);
            const uint2 v1 = *reinterpret_cast<const uint2*>(&smem.kv.s_VT[d_col][16 + k_grp * 4]);
            const uint4 vv = make_uint4(v0.x, v0.y, v1.x, v1.y);
            const mg_s16x8_gfx950_t v_reg = __builtin_bit_cast(mg_s16x8_gfx950_t, vv);
            o_acc[dt] = __builtin_amdgcn_mfma_f32_16x16x32_bf16(v_reg, p_reg, o_acc[dt], 0, 0, 0);
        }
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    }
#else
    const int ld_j = lane >> 2;
    const int ld_qtr = lane & 3;
    for (int kb = k_begin; kb < k_end; kb += 16) {
        const int tile_len = (kb + 16 <= k_end) ? 16 : (k_end - kb);
        if (ld_j < tile_len) {
            const int slot_k = (kb + ld_j) % kv_cap;
            const size_t tok_idx = (size_t)slot_k * (size_t)Hkv + (size_t)kv_head;
            const uint2 k8 = *reinterpret_cast<const uint2*>(kc + tok_idx * 32u + (size_t)ld_qtr * 8u);
            const uint2 v8 = *reinterpret_cast<const uint2*>(vc + tok_idx * 32u + (size_t)ld_qtr * 8u);
            const uint32_t kwords[2] = {k8.x, k8.y};
            const uint32_t vwords[2] = {v8.x, v8.y};
            #pragma unroll
            for (int wi = 0; wi < 2; ++wi) {
                const uint32_t kw = kwords[wi];
                const uint32_t vw = vwords[wi];
                const int d_w = ld_qtr * 32 + wi * 16;
                #pragma unroll
                for (int bi = 0; bi < 4; ++bi) {
                    const uint8_t kbyte = static_cast<uint8_t>((kw >> (bi * 8)) & 0xFFu);
                    const uint8_t vbyte = static_cast<uint8_t>((vw >> (bi * 8)) & 0xFFu);
                    const uint2 kd = mg_pf_decode4_bf16x4(kbyte);
                    const uint2 vd = mg_pf_decode4_bf16x4(vbyte);
                    const int d0 = d_w + bi * 4;
                    *reinterpret_cast<uint2*>(&smem.kv.s_K[ld_j][d0]) = kd;
                    const short* vs = reinterpret_cast<const short*>(&vd);
                    smem.kv.s_VT[d0 + 0][ld_j] = vs[0];
                    smem.kv.s_VT[d0 + 1][ld_j] = vs[1];
                    smem.kv.s_VT[d0 + 2][ld_j] = vs[2];
                    smem.kv.s_VT[d0 + 3][ld_j] = vs[3];
                }
            }
            if (ld_qtr == 0) {
                s_ks[ld_j] = __half2float(ks_arr[tok_idx]);
                s_vs[ld_j] = __half2float(vs_arr[tok_idx]);
            }
        } else {
            const int d_base = ld_qtr * 32;
            #pragma unroll
            for (int u = 0; u < 32; ++u) smem.kv.s_VT[d_base + u][ld_j] = 0;
            if (ld_qtr == 0) {
                s_ks[ld_j] = 0.0f;
                s_vs[ld_j] = 0.0f;
            }
        }
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

        mg_f32x4_t s_acc = {0.0f, 0.0f, 0.0f, 0.0f};
        const bool k_row_valid = (q_local < tile_len);
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            mg_bf16x4_t k_lo = {0, 0, 0, 0};
            mg_bf16x4_t k_hi = {0, 0, 0, 0};
            if (k_row_valid) {
                const int d0 = kt * 32 + k_grp * 4;
                const uint2 klo = *reinterpret_cast<const uint2*>(&smem.kv.s_K[q_local][d0]);
                const uint2 khi = *reinterpret_cast<const uint2*>(&smem.kv.s_K[q_local][d0 + 16]);
                k_lo = *reinterpret_cast<const mg_bf16x4_t*>(&klo);
                k_hi = *reinterpret_cast<const mg_bf16x4_t*>(&khi);
            }
            s_acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(k_lo, q_lo[kt], s_acc, 0, 0, 0);
            s_acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(k_hi, q_hi[kt], s_acc, 0, 0, 0);
        }

        float loc_max = -FLT_MAX;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int j_local = k_grp * 4 + i;
            if (j_local < tile_len) {
                const float sc = fmaf(s_acc[i], s_ks[j_local] * scale_log2, q_bias_val);
                s_acc[i] = sc;
                loc_max = fmaxf(loc_max, sc);
            } else {
                s_acc[i] = -FLT_MAX;
            }
        }
        loc_max = fmaxf(loc_max, __shfl_xor(loc_max, 16));
        loc_max = fmaxf(loc_max, __shfl_xor(loc_max, 32));

        const float m_new = fmaxf(m_val, loc_max);
        const float alpha = (l_val > 0.0f) ? exp2f(m_val - m_new) : 0.0f;
        l_val *= alpha;
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            o_acc[dt][0] *= alpha;
            o_acc[dt][1] *= alpha;
            o_acc[dt][2] *= alpha;
            o_acc[dt][3] *= alpha;
        }

        float loc_sum = 0.0f;
        mg_bf16x4_t p_reg;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int j_local = k_grp * 4 + i;
            const float p = (s_acc[i] > -1e30f) ? exp2f(s_acc[i] - m_new) : 0.0f;
            loc_sum += p;
            p_reg[i] = mg_f32_to_bf16_bits(p * s_vs[j_local]);
        }
        loc_sum += __shfl_xor(loc_sum, 16);
        loc_sum += __shfl_xor(loc_sum, 32);
        l_val += loc_sum;
        m_val = m_new;

        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            const int d_col = dt * 16 + q_local;
            mg_bf16x4_t v_reg;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int j_local = k_grp * 4 + i;
                v_reg[i] = (j_local < tile_len) ? smem.kv.s_VT[d_col][j_local] : (short)0;
            }
            o_acc[dt] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(v_reg, p_reg, o_acc[dt], 0, 0, 0);
        }
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    }
#endif

    if (num_splits == 1) {
        const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            const int d0 = dt * 16 + k_grp * 4;
            smem.s_out[q_local][d0 + 0] = o_acc[dt][0] * inv_l;
            smem.s_out[q_local][d0 + 1] = o_acc[dt][1] * inv_l;
            smem.s_out[q_local][d0 + 2] = o_acc[dt][2] * inv_l;
            smem.s_out[q_local][d0 + 3] = o_acc[dt][3] * inv_l;
        }
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        for (int hi = sub_w; hi < 16; hi += 2) {
            const int cur_h = h_base + hi;
            float4 v_rot = *reinterpret_cast<const float4*>(&smem.s_out[hi][sub_l * 4]);
            mg_pf_unrotate128_w32(v_rot, sub_l);
            const size_t q_off = ((size_t)r * (size_t)Hq + (size_t)cur_h) * 128u + (size_t)sub_l * 4u;
            const __hip_bfloat16* gp = gate + q_off;
            __hip_bfloat16* op = out + q_off;
            op[0] = mg_f2bf(v_rot.x / (1.0f + expf(-mg_bf2f(gp[0]))));
            op[1] = mg_f2bf(v_rot.y / (1.0f + expf(-mg_bf2f(gp[1]))));
            op[2] = mg_f2bf(v_rot.z / (1.0f + expf(-mg_bf2f(gp[2]))));
            op[3] = mg_f2bf(v_rot.w / (1.0f + expf(-mg_bf2f(gp[3]))));
        }
    } else {
        const size_t ml_idx = ((size_t)r * (size_t)Hq + (size_t)h) * (size_t)num_splits + (size_t)split_id;
        float* dst_o = partial_o + ml_idx * (size_t)HD;
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            const int d0 = dt * 16 + k_grp * 4;
            dst_o[d0 + 0] = o_acc[dt][0];
            dst_o[d0 + 1] = o_acc[dt][1];
            dst_o[d0 + 2] = o_acc[dt][2];
            dst_o[d0 + 3] = o_acc[dt][3];
        }
        if (k_grp == 0) {
            partial_m[ml_idx] = m_val;
            partial_l[ml_idx] = l_val;
        }
    }
#else
    (void)q; (void)gate; (void)mu_k_f16; (void)k_cache_i2; (void)v_cache_i2;
    (void)k_scale_i2; (void)v_scale_i2; (void)d_mu_k_ptrs; (void)d_k_i2_ptrs;
    (void)d_v_i2_ptrs; (void)d_k_sc_ptrs; (void)d_v_sc_ptrs; (void)out;
    (void)partial_m; (void)partial_l; (void)partial_o; (void)d_positions;
    (void)start_pos_fallback; (void)rows; (void)Hq; (void)Hkv; (void)kv_cap; (void)num_splits;
#endif
}

__global__ void mg_pinforge_attn_splitk_merge_cdna_kernel(
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    const float* __restrict__ partial_o,
    const __hip_bfloat16* __restrict__ gate,
    __hip_bfloat16* __restrict__ out,
    int rows,
    int Hq,
    int num_splits) {
    const int h = blockIdx.x;
    const int r = blockIdx.y;
    const int tid = threadIdx.x;
    if (h >= Hq || r >= rows || tid >= 64) return;

    const int sub_w = tid >> 5;
    const int sub_l = tid & 31;
    const size_t base = ((size_t)r * (size_t)Hq + (size_t)h) * (size_t)num_splits;

    float gm = -FLT_MAX;
    for (int s = 0; s < num_splits; ++s) {
        const float ms = partial_m[base + (size_t)s];
        if (ms > gm) gm = ms;
    }

    float gl = 0.0f;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int s = sub_w; s < num_splits; s += 2) {
        const float ls = partial_l[base + (size_t)s];
        if (ls > 0.0f) {
            const float w = exp2f(partial_m[base + (size_t)s] - gm);
            gl += ls * w;
            const float4 po = *reinterpret_cast<const float4*>(
                partial_o + (base + (size_t)s) * 128u + (size_t)sub_l * 4u);
            acc.x = fmaf(po.x, w, acc.x);
            acc.y = fmaf(po.y, w, acc.y);
            acc.z = fmaf(po.z, w, acc.z);
            acc.w = fmaf(po.w, w, acc.w);
        }
    }

    __shared__ float sh_l;
    __shared__ float4 sh_o[32];
    if (sub_w == 1) {
        sh_o[sub_l] = acc;
        if (sub_l == 0) sh_l = gl;
    }
    __syncthreads();

    if (sub_w == 0) {
        gl += sh_l;
        acc = mg_pf_f4_add(acc, sh_o[sub_l]);
        const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        float4 v_rot = mg_pf_f4_scale(acc, inv_l);
        mg_pf_unrotate128_w32(v_rot, sub_l);

        const size_t q_off = ((size_t)r * (size_t)Hq + (size_t)h) * 128u + (size_t)sub_l * 4u;
        const __hip_bfloat16* gp = gate + q_off;
        __hip_bfloat16* op = out + q_off;
        op[0] = mg_f2bf(v_rot.x / (1.0f + expf(-mg_bf2f(gp[0]))));
        op[1] = mg_f2bf(v_rot.y / (1.0f + expf(-mg_bf2f(gp[1]))));
        op[2] = mg_f2bf(v_rot.z / (1.0f + expf(-mg_bf2f(gp[2]))));
        op[3] = mg_f2bf(v_rot.w / (1.0f + expf(-mg_bf2f(gp[3]))));
    }
}

template <int BT>
__global__ void mg_attn_gated_splitk_part_kernel(
    const __hip_bfloat16* __restrict__ q,
    const __hip_bfloat16* __restrict__ k_cache,
    const __hip_bfloat16* __restrict__ v_cache,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    float* __restrict__ partial_o,
    const int32_t* __restrict__ d_start_pos,
    int start_pos_fallback,
    int T,
    int Hq,
    int Hkv,
    int kv_cap,
    int sliding_window,
    int num_splits) {
    constexpr int HD = 128;
    const int h = blockIdx.x;
    const int split_id = blockIdx.y;
    const int t_base = blockIdx.z * BT;
    if (h >= Hq || split_id >= num_splits || t_base >= T) return;
    const int t_cnt = (t_base + BT <= T) ? BT : (T - t_base);
    const int start_pos = d_start_pos ? *d_start_pos : start_pos_fallback;
    const int min_pos = start_pos + t_base;
    const int max_pos = start_pos + t_base + t_cnt - 1;
    const int k_all_start = (sliding_window > 0 && min_pos >= sliding_window) ? (min_pos - sliding_window + 1) : 0;
    const int k_all_end = max_pos + 1;
    const int total_k = k_all_end - k_all_start;
    const int chunk = (total_k + num_splits - 1) / num_splits;
    const int k_begin = k_all_start + split_id * chunk;
    const int k_end = (k_begin + chunk < k_all_end) ? (k_begin + chunk) : k_all_end;

    if (k_begin >= k_end) {
        if ((int)threadIdx.x < t_cnt) {
            const int t = t_base + (int)threadIdx.x;
            const size_t ml_idx = ((size_t)t * (size_t)Hq + (size_t)h) * (size_t)num_splits + (size_t)split_id;
            partial_m[ml_idx] = -FLT_MAX;
            partial_l[ml_idx] = 0.0f;
        }
        return;
    }

    const int kv_head = h / (Hq / Hkv);
    const float scale = rsqrtf((float)HD);
    const int lane = threadIdx.x & (warpSize - 1);
    const int wid = threadIdx.x / warpSize;
    const int nwarps = blockDim.x / warpSize;
    const int elems_per_lane = HD / warpSize;
    const int d_base = lane * elems_per_lane;

    float q_reg[BT][4];
    float m_w[BT];
    float l_w[BT];
    float o_reg[BT][4];
    #pragma unroll
    for (int bt = 0; bt < BT; ++bt) {
        m_w[bt] = -FLT_MAX;
        l_w[bt] = 0.0f;
        o_reg[bt][0] = 0.0f;
        o_reg[bt][1] = 0.0f;
        o_reg[bt][2] = 0.0f;
        o_reg[bt][3] = 0.0f;
        if (bt < t_cnt) {
            const __hip_bfloat16* qr = q + ((size_t)(t_base + bt) * (size_t)Hq + (size_t)h) * (size_t)HD + d_base;
            if (elems_per_lane == 4) {
                const uint2 qv = *reinterpret_cast<const uint2*>(qr);
                const float2 q0 = mg_bf16x2_u32_to_f32x2(qv.x);
                const float2 q1 = mg_bf16x2_u32_to_f32x2(qv.y);
                q_reg[bt][0] = q0.x; q_reg[bt][1] = q0.y; q_reg[bt][2] = q1.x; q_reg[bt][3] = q1.y;
            } else {
                const uint32_t qv = *reinterpret_cast<const uint32_t*>(qr);
                const float2 q0 = mg_bf16x2_u32_to_f32x2(qv);
                q_reg[bt][0] = q0.x; q_reg[bt][1] = q0.y; q_reg[bt][2] = 0.0f; q_reg[bt][3] = 0.0f;
            }
        } else {
            q_reg[bt][0] = 0.0f; q_reg[bt][1] = 0.0f; q_reg[bt][2] = 0.0f; q_reg[bt][3] = 0.0f;
        }
    }

    for (int k = k_begin + wid; k < k_end; k += nwarps) {
        const int slot_k = k % kv_cap;
        const size_t kv_off = ((size_t)slot_k * (size_t)Hkv + (size_t)kv_head) * (size_t)HD + (size_t)d_base;
        float kv0 = 0.0f, kv1 = 0.0f, kv2 = 0.0f, kv3 = 0.0f;
        float vv0 = 0.0f, vv1 = 0.0f, vv2 = 0.0f, vv3 = 0.0f;
        if (elems_per_lane == 4) {
            const uint2 k2 = *reinterpret_cast<const uint2*>(k_cache + kv_off);
            const uint2 v2 = *reinterpret_cast<const uint2*>(v_cache + kv_off);
            const float2 kf0 = mg_bf16x2_u32_to_f32x2(k2.x);
            const float2 kf1 = mg_bf16x2_u32_to_f32x2(k2.y);
            const float2 vf0 = mg_bf16x2_u32_to_f32x2(v2.x);
            const float2 vf1 = mg_bf16x2_u32_to_f32x2(v2.y);
            kv0 = kf0.x; kv1 = kf0.y; kv2 = kf1.x; kv3 = kf1.y;
            vv0 = vf0.x; vv1 = vf0.y; vv2 = vf1.x; vv3 = vf1.y;
        } else {
            const uint32_t k1 = *reinterpret_cast<const uint32_t*>(k_cache + kv_off);
            const uint32_t v1 = *reinterpret_cast<const uint32_t*>(v_cache + kv_off);
            const float2 kf0 = mg_bf16x2_u32_to_f32x2(k1);
            const float2 vf0 = mg_bf16x2_u32_to_f32x2(v1);
            kv0 = kf0.x; kv1 = kf0.y;
            vv0 = vf0.x; vv1 = vf0.y;
        }

        #pragma unroll
        for (int bt = 0; bt < BT; ++bt) {
            if (bt < t_cnt) {
                const int q_pos = start_pos + t_base + bt;
                const int r_k_min = (sliding_window > 0 && q_pos >= sliding_window) ? (q_pos - sliding_window + 1) : 0;
                if (k <= q_pos && k >= r_k_min) {
                    float dot = fmaf(q_reg[bt][0], kv0, q_reg[bt][1] * kv1);
                    if (elems_per_lane == 4) {
                        dot = fmaf(q_reg[bt][2], kv2, fmaf(q_reg[bt][3], kv3, dot));
                    }
                    dot = mg_warp_sum(dot) * scale;
                    const float m_new = fmaxf(m_w[bt], dot);
                    const float alpha = (l_w[bt] > 0.0f) ? expf(m_w[bt] - m_new) : 0.0f;
                    const float p = expf(dot - m_new);
                    l_w[bt] = l_w[bt] * alpha + p;
                    o_reg[bt][0] = fmaf(p, vv0, o_reg[bt][0] * alpha);
                    o_reg[bt][1] = fmaf(p, vv1, o_reg[bt][1] * alpha);
                    if (elems_per_lane == 4) {
                        o_reg[bt][2] = fmaf(p, vv2, o_reg[bt][2] * alpha);
                        o_reg[bt][3] = fmaf(p, vv3, o_reg[bt][3] * alpha);
                    }
                    m_w[bt] = m_new;
                }
            }
        }
    }

    extern __shared__ float smem[];
    float* sh_m = smem;
    float* sh_l = sh_m + BT * nwarps;
    float* sh_o = sh_l + BT * nwarps;

    #pragma unroll
    for (int bt = 0; bt < BT; ++bt) {
        if (bt < t_cnt) {
            if (lane == 0) {
                sh_m[bt * nwarps + wid] = m_w[bt];
                sh_l[bt * nwarps + wid] = l_w[bt];
            }
            float* dst_o = sh_o + (bt * nwarps + wid) * HD + d_base;
            dst_o[0] = o_reg[bt][0];
            dst_o[1] = o_reg[bt][1];
            if (elems_per_lane == 4) {
                dst_o[2] = o_reg[bt][2];
                dst_o[3] = o_reg[bt][3];
            }
        }
    }
    __syncthreads();

    const int d = threadIdx.x;
    if (d < HD) {
        #pragma unroll
        for (int bt = 0; bt < BT; ++bt) {
            if (bt < t_cnt) {
                float m_all = -FLT_MAX;
                for (int w = 0; w < nwarps; ++w) {
                    if (sh_l[bt * nwarps + w] > 0.0f) {
                        m_all = fmaxf(m_all, sh_m[bt * nwarps + w]);
                    }
                }
                float l_all = 0.0f;
                float o_all = 0.0f;
                for (int w = 0; w < nwarps; ++w) {
                    const float lw = sh_l[bt * nwarps + w];
                    if (lw > 0.0f) {
                        const float fac = expf(sh_m[bt * nwarps + w] - m_all);
                        l_all += lw * fac;
                        o_all += sh_o[(bt * nwarps + w) * HD + d] * fac;
                    }
                }
                const int t = t_base + bt;
                const size_t ml_idx = ((size_t)t * (size_t)Hq + (size_t)h) * (size_t)num_splits + (size_t)split_id;
                partial_o[ml_idx * (size_t)HD + (size_t)d] = o_all;
                if (d == 0) {
                    partial_m[ml_idx] = m_all;
                    partial_l[ml_idx] = l_all;
                }
            }
        }
    }
}

__global__ void mg_attn_gated_splitk_merge_kernel(
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    const float* __restrict__ partial_o,
    const __hip_bfloat16* __restrict__ gate,
    __hip_bfloat16* __restrict__ out,
    int T,
    int Hq,
    int num_splits,
    const WaveFitPlan* __restrict__ d_plan = nullptr) {
    constexpr int HD = 128;
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int d = threadIdx.x;
    if (h >= Hq || t >= T || d >= HD) return;

    float m_all = -FLT_MAX;
    float l_all = 0.0f;
    float o_all = 0.0f;
    if (d_plan != nullptr) {
        const int sp_off = d_plan->seq_split_offset[t];
        const int sp_cnt = d_plan->seq_split_count[t];
        for (int s = 0; s < sp_cnt; ++s) {
            const size_t idx = (size_t)(sp_off + s) * (size_t)Hq + (size_t)h;
            if (partial_l[idx] > 0.0f) {
                m_all = fmaxf(m_all, partial_m[idx]);
            }
        }
        for (int s = 0; s < sp_cnt; ++s) {
            const size_t idx = (size_t)(sp_off + s) * (size_t)Hq + (size_t)h;
            const float ls = partial_l[idx];
            if (ls > 0.0f) {
                const float fac = expf(partial_m[idx] - m_all);
                l_all += ls * fac;
                o_all += partial_o[idx * (size_t)HD + (size_t)d] * fac;
            }
        }
    } else {
        const size_t base = ((size_t)t * (size_t)Hq + (size_t)h) * (size_t)num_splits;
        for (int s = 0; s < num_splits; ++s) {
            if (partial_l[base + (size_t)s] > 0.0f) {
                m_all = fmaxf(m_all, partial_m[base + (size_t)s]);
            }
        }
        for (int s = 0; s < num_splits; ++s) {
            const float ls = partial_l[base + (size_t)s];
            if (ls > 0.0f) {
                const float fac = expf(partial_m[base + (size_t)s] - m_all);
                l_all += ls * fac;
                o_all += partial_o[(base + (size_t)s) * (size_t)HD + (size_t)d] * fac;
            }
        }
    }
    const float val = (l_all > 0.0f) ? (o_all / l_all) : 0.0f;
    const size_t q_off = ((size_t)t * (size_t)Hq + (size_t)h) * (size_t)HD + (size_t)d;
    const float g = mg_bf2f(gate[q_off]);
    const float sig = 1.0f / (1.0f + expf(-g));
    out[q_off] = mg_f2bf(val * sig);
}

__global__ void mg_attn_gated_gqa_wmma_splitk_t1_kernel(
    const __hip_bfloat16* __restrict__ q,
    const __hip_bfloat16* __restrict__ gate,
    const __hip_bfloat16* __restrict__ k_cache,
    const __hip_bfloat16* __restrict__ v_cache,
    __hip_bfloat16* __restrict__ out,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    float* __restrict__ partial_o,
    const int32_t* __restrict__ d_start_pos,
    int start_pos_fallback,
    int Hq,
    int Hkv,
    int kv_cap,
    int sliding_window,
    int num_splits) {
#if MG_IS_GFX11_RDNA3
    constexpr int HD = 128;
    constexpr int BK = 16;
    const int lane = threadIdx.x;
    const int ml = lane & 15;
    const int half = lane >> 4;
    const int kv_head = blockIdx.x;
    const int split_id = blockIdx.y;
    if (kv_head >= Hkv || split_id >= num_splits) return;

    const int pos = d_start_pos ? *d_start_pos : start_pos_fallback;
    const int k_all_start = (sliding_window > 0 && pos >= sliding_window) ? (pos - sliding_window + 1) : 0;
    const int k_all_end = (pos >= 0) ? (pos + 1) : 0;
    const int total_k = (k_all_end > k_all_start) ? (k_all_end - k_all_start) : 0;
    const int raw_chunk = (total_k + num_splits - 1) / num_splits;
    const int chunk = ((raw_chunk + 15) & ~15) > 0 ? ((raw_chunk + 15) & ~15) : 16;
    const int k_begin = k_all_start + split_id * chunk;
    const int k_end = (k_begin + chunk < k_all_end) ? (k_begin + chunk) : k_all_end;

    const int h_base = kv_head * 16;
    if (k_begin >= k_end) {
        if (num_splits > 1) {
            if (half == 0) {
                const int h = h_base + ml;
                const size_t ml_idx = (size_t)h * (size_t)num_splits + (size_t)split_id;
                partial_m[ml_idx] = -FLT_MAX;
                partial_l[ml_idx] = 0.0f;
            }
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int h = h_base + 2 * j + half;
                __hip_bfloat16* orow = out + (size_t)h * (size_t)HD;
                #pragma unroll
                for (int dc = 0; dc < 8; ++dc) {
                    orow[dc * 16 + ml] = mg_f2bf(0.0f);
                }
            }
        }
        return;
    }

    const float scale = rsqrtf((float)HD);
    __shared__ __align__(32) short sh_k[BK][HD + 8];
    __shared__ __align__(32) short sh_v[BK][HD + 8];
    __shared__ __align__(32) short sh_p[16][16];

    mg_s16x16_t q_frag[8];
    {
        const int h = h_base + ml;
        const short* qr = reinterpret_cast<const short*>(q + (size_t)h * (size_t)HD);
        #pragma unroll
        for (int dc = 0; dc < 8; ++dc) {
            const uint4 v0 = *reinterpret_cast<const uint4*>(qr + dc * 16);
            const uint4 v1 = *reinterpret_cast<const uint4*>(qr + dc * 16 + 8);
            const short* s0 = reinterpret_cast<const short*>(&v0);
            const short* s1 = reinterpret_cast<const short*>(&v1);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                q_frag[dc][i] = s0[i];
                q_frag[dc][i + 8] = s1[i];
            }
        }
    }

    float m_row[8];
    float l_row[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        m_row[j] = -FLT_MAX;
        l_row[j] = 0.0f;
    }
    mg_f32x8_t o_acc[8];
    #pragma unroll
    for (int dc = 0; dc < 8; ++dc) {
        o_acc[dc] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }

    for (int kb = k_begin; kb < k_end; kb += BK) {
        const int tile_len = (kb + BK <= k_end) ? BK : (k_end - kb);
        #pragma unroll
        for (int step = 0; step < 8; ++step) {
            const int idx = step * 32 + lane;
            const int tk = idx >> 4;
            const int vec = idx & 15;
            if (tk < tile_len) {
                const int slot_k = (kb + tk) % kv_cap;
                const size_t base = ((size_t)slot_k * (size_t)Hkv + (size_t)kv_head) * (size_t)HD + (size_t)vec * 8u;
                *reinterpret_cast<uint4*>(&sh_k[tk][vec * 8]) = *reinterpret_cast<const uint4*>(k_cache + base);
                *reinterpret_cast<uint4*>(&sh_v[tk][vec * 8]) = *reinterpret_cast<const uint4*>(v_cache + base);
            } else {
                const uint4 z = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&sh_k[tk][vec * 8]) = z;
                *reinterpret_cast<uint4*>(&sh_v[tk][vec * 8]) = z;
            }
        }
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

        mg_f32x8_t s_acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int dc = 0; dc < 8; ++dc) {
            const mg_s16x16_t k_frag = *reinterpret_cast<const mg_s16x16_t*>(&sh_k[ml][dc * 16]);
            s_acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(q_frag[dc], k_frag, s_acc);
        }

        const bool valid = (ml < tile_len);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int r = 2 * j + half;
            const float sv = valid ? (s_acc[j] * scale) : -FLT_MAX;
            float tmax = sv;
            tmax = fmaxf(tmax, __shfl_xor(tmax, 1));
            tmax = fmaxf(tmax, __shfl_xor(tmax, 2));
            tmax = fmaxf(tmax, __shfl_xor(tmax, 4));
            tmax = fmaxf(tmax, __shfl_xor(tmax, 8));

            const float m_new = fmaxf(m_row[j], tmax);
            const float alpha = (m_row[j] > -1e30f) ? expf(m_row[j] - m_new) : 0.0f;
            const float pv = valid ? expf(sv - m_new) : 0.0f;
            float psum = pv;
            psum += __shfl_xor(psum, 1);
            psum += __shfl_xor(psum, 2);
            psum += __shfl_xor(psum, 4);
            psum += __shfl_xor(psum, 8);
            l_row[j] = l_row[j] * alpha + psum;
            m_row[j] = m_new;
            #pragma unroll
            for (int dc = 0; dc < 8; ++dc) {
                o_acc[dc][j] *= alpha;
            }
            sh_p[r][ml] = mg_f32_to_bf16_bits(pv);
        }
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

        const mg_s16x16_t p_frag = *reinterpret_cast<const mg_s16x16_t*>(&sh_p[ml][0]);
        #pragma unroll
        for (int dc = 0; dc < 8; ++dc) {
            mg_s16x16_t v_frag;
            const int d_col = dc * 16 + ml;
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                v_frag[k] = sh_v[k][d_col];
            }
            o_acc[dc] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(p_frag, v_frag, o_acc[dc]);
        }
    }

    if (num_splits == 1) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int h = h_base + 2 * j + half;
            const float inv_l = (l_row[j] > 0.0f) ? (1.0f / l_row[j]) : 0.0f;
            const size_t q_off = (size_t)h * (size_t)HD;
            const __hip_bfloat16* gr = gate + q_off;
            __hip_bfloat16* orow = out + q_off;
            #pragma unroll
            for (int dc = 0; dc < 8; ++dc) {
                const int d = dc * 16 + ml;
                const float g = mg_bf2f(gr[d]);
                const float sig = 1.0f / (1.0f + expf(-g));
                orow[d] = mg_f2bf((o_acc[dc][j] * inv_l) * sig);
            }
        }
    } else {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int h = h_base + 2 * j + half;
            const size_t ml_idx = (size_t)h * (size_t)num_splits + (size_t)split_id;
            float* dst_o = partial_o + ml_idx * (size_t)HD;
            #pragma unroll
            for (int dc = 0; dc < 8; ++dc) {
                dst_o[dc * 16 + ml] = o_acc[dc][j];
            }
            if (ml == 0) {
                partial_m[ml_idx] = m_row[j];
                partial_l[ml_idx] = l_row[j];
            }
        }
    }
#else
    (void)q; (void)gate; (void)k_cache; (void)v_cache; (void)out;
    (void)partial_m; (void)partial_l; (void)partial_o;
    (void)d_start_pos; (void)start_pos_fallback;
    (void)Hq; (void)Hkv; (void)kv_cap; (void)sliding_window; (void)num_splits;
#endif
}

__global__ void mg_attn_gated_splitk_merge_t1_fast_kernel(
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    const float* __restrict__ partial_o,
    const __hip_bfloat16* __restrict__ gate,
    __hip_bfloat16* __restrict__ out,
    int Hq,
    int num_splits) {
    constexpr int HD = 128;
    const int h = blockIdx.x;
    const int d = threadIdx.x;
    if (h >= Hq || d >= HD || num_splits <= 0 || num_splits > kMgAttnRocmMaxSplits) return;

    const size_t base = (size_t)h * (size_t)num_splits;
    __shared__ float sh_m[kMgAttnRocmMaxSplits];
    __shared__ float sh_l[kMgAttnRocmMaxSplits];
    __shared__ float sh_fac[kMgAttnRocmMaxSplits];
    __shared__ float sh_m_all;
    __shared__ float sh_l_all;

    if (d < num_splits) {
        sh_m[d] = partial_m[base + (size_t)d];
        sh_l[d] = partial_l[base + (size_t)d];
    }
    __syncthreads();

    if (d == 0) {
        float m_all = -FLT_MAX;
        for (int s = 0; s < num_splits; ++s) {
            if (sh_l[s] > 0.0f) {
                m_all = fmaxf(m_all, sh_m[s]);
            }
        }
        sh_m_all = m_all;
    }
    __syncthreads();

    if (d < num_splits) {
        sh_fac[d] = (sh_l[d] > 0.0f) ? expf(sh_m[d] - sh_m_all) : 0.0f;
    }
    __syncthreads();

    if (d == 0) {
        float l_all = 0.0f;
        for (int s = 0; s < num_splits; ++s) {
            if (sh_l[s] > 0.0f) {
                l_all += sh_l[s] * sh_fac[s];
            }
        }
        sh_l_all = l_all;
    }
    __syncthreads();

    float o_all = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        if (sh_l[s] > 0.0f) {
            o_all += partial_o[(base + (size_t)s) * (size_t)HD + (size_t)d] * sh_fac[s];
        }
    }
    const float l_all = sh_l_all;
    const float val = (l_all > 0.0f) ? (o_all / l_all) : 0.0f;
    const size_t q_off = (size_t)h * (size_t)HD + (size_t)d;
    const float g = mg_bf2f(gate[q_off]);
    const float sig = 1.0f / (1.0f + expf(-g));
    out[q_off] = mg_f2bf(val * sig);
}

__global__ void mg_nvfp4_lm_head_softcap_t1_nr2_kernel(
    const __hip_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_fp4,
    const uint8_t* __restrict__ w_sc,
    float global_scale,
    float output_multiplier,
    float softcap,
    float* __restrict__ logits_out,
    int V,
    int K) {
#if defined(__gfx950__)
    const int warps_per_block = blockDim.x / warpSize;
    const int wid = threadIdx.x / warpSize;
    const int lane = threadIdx.x & (warpSize - 1);
    const int row0 = (blockIdx.x * warps_per_block + wid) * 2;
    const int row1 = row0 + 1;

    const int n_blks_total = K >> 4;
    const int total_pairs = K >> 5;
    const size_t w_stride = (size_t)(K >> 1);
    const size_t sc_stride = (size_t)n_blks_total;
    const uint8_t* wr0 = (row0 < V) ? (w_fp4 + (size_t)row0 * w_stride) : nullptr;
    const uint8_t* sr0 = (row0 < V) ? (w_sc + (size_t)row0 * sc_stride) : nullptr;
    const uint8_t* wr1 = (row1 < V) ? (w_fp4 + (size_t)row1 * w_stride) : nullptr;
    const uint8_t* sr1 = (row1 < V) ? (w_sc + (size_t)row1 * sc_stride) : nullptr;
    const uint4* x_u4 = reinterpret_cast<const uint4*>(x);

    float sum0 = 0.0f;
    float sum1 = 0.0f;
    if (wr0 && wr1) {
        for (int p = lane; p < total_pairs; p += 64) {
            const uint4 xv0 = x_u4[p * 4];
            const uint4 xv1 = x_u4[p * 4 + 1];
            const uint4 xv2 = x_u4[p * 4 + 2];
            const uint4 xv3 = x_u4[p * 4 + 3];
            const mg_u32x4_t w0 = mg_nt_load_u4(wr0 + (size_t)p * 16u);
            const uint16_t s0p = mg_nt_load_u16(sr0 + (size_t)p * 2u);
            const mg_u32x4_t w1 = mg_nt_load_u4(wr1 + (size_t)p * 16u);
            const uint16_t s1p = mg_nt_load_u16(sr1 + (size_t)p * 2u);
            const mg_f32x2_t sc0 = mg_e4m3x2_gfx950(s0p);
            const mg_f32x2_t sc1 = mg_e4m3x2_gfx950(s1p);
            sum0 = fmaf(mg_dot16_e2m1_fdot2_gfx950(xv0, xv1, w0[0], w0[1]), sc0[0],
                   fmaf(mg_dot16_e2m1_fdot2_gfx950(xv2, xv3, w0[2], w0[3]), sc0[1], sum0));
            sum1 = fmaf(mg_dot16_e2m1_fdot2_gfx950(xv0, xv1, w1[0], w1[1]), sc1[0],
                   fmaf(mg_dot16_e2m1_fdot2_gfx950(xv2, xv3, w1[2], w1[3]), sc1[1], sum1));
        }
    } else if (wr0) {
        for (int p = lane; p < total_pairs; p += 64) {
            const uint4 xv0 = x_u4[p * 4];
            const uint4 xv1 = x_u4[p * 4 + 1];
            const uint4 xv2 = x_u4[p * 4 + 2];
            const uint4 xv3 = x_u4[p * 4 + 3];
            const mg_u32x4_t w0 = mg_nt_load_u4(wr0 + (size_t)p * 16u);
            const uint16_t s0p = mg_nt_load_u16(sr0 + (size_t)p * 2u);
            const mg_f32x2_t sc0 = mg_e4m3x2_gfx950(s0p);
            sum0 = fmaf(mg_dot16_e2m1_fdot2_gfx950(xv0, xv1, w0[0], w0[1]), sc0[0],
                   fmaf(mg_dot16_e2m1_fdot2_gfx950(xv2, xv3, w0[2], w0[3]), sc0[1], sum0));
        }
    }
    auto finish = [&](float s) {
        float val = s * global_scale;
        if (softcap > 0.0f) {
            val = softcap * tanhf(val * (output_multiplier / softcap));
        } else if (output_multiplier != 1.0f) {
            val *= output_multiplier;
        }
        return val;
    };
    if (wr0) {
        sum0 = mg_warp_sum(sum0);
        if (lane == 0) logits_out[row0] = finish(sum0);
    }
    if (wr1) {
        sum1 = mg_warp_sum(sum1);
        if (lane == 0) logits_out[row1] = finish(sum1);
    }
#elif defined(__gfx942__)
    const int warps_per_block = blockDim.x / warpSize;
    const int wid = threadIdx.x / warpSize;
    const int lane = threadIdx.x & (warpSize - 1);
    const int row0 = blockIdx.x * warps_per_block + wid;
    if (row0 >= V) return;
    const int n_blks_total = K >> 4;
    const int total_pairs = K >> 5;
    const uint8_t* wr0 = w_fp4 + (size_t)row0 * (size_t)(K >> 1);
    const uint8_t* sr0 = w_sc + (size_t)row0 * (size_t)n_blks_total;
    const uint4* x_u4 = reinterpret_cast<const uint4*>(x);
    float sum0 = 0.0f;
    for (int p = lane; p < total_pairs; p += 64) {
        const uint4 xv0 = x_u4[p * 4];
        const uint4 xv1 = x_u4[p * 4 + 1];
        const uint4 xv2 = x_u4[p * 4 + 2];
        const uint4 xv3 = x_u4[p * 4 + 3];
        const mg_u32x4_t w0 = mg_w_load_u4(wr0 + (size_t)p * 16u);
        const uint16_t s0p = mg_w_load_u16(sr0 + (size_t)p * 2u);
        sum0 += mg_dot16_e2m1_vec(xv0, xv1, w0[0], w0[1], mg_e4m3((uint8_t)(s0p & 0xFFu)));
        sum0 += mg_dot16_e2m1_vec(xv2, xv3, w0[2], w0[3], mg_e4m3((uint8_t)(s0p >> 8)));
    }
    sum0 = mg_warp_sum(sum0);
    if (lane == 0) {
        float val = sum0 * global_scale;
        if (softcap > 0.0f) {
            val = softcap * tanhf(val * (output_multiplier / softcap));
        } else if (output_multiplier != 1.0f) {
            val *= output_multiplier;
        }
        logits_out[row0] = val;
    }
#else
    __shared__ uint4 sh_x[kMgTileK / 8];
    const int warps_per_block = blockDim.x / warpSize;
    const int wid = threadIdx.x / warpSize;
    const int lane = threadIdx.x & (warpSize - 1);
    const int row0 = (blockIdx.x * warps_per_block + wid) * 2;
    const int row1 = row0 + 1;

    const int n_blks_total = K >> 4;
    const size_t w_stride = (size_t)(K >> 1);
    const size_t sc_stride = (size_t)n_blks_total;
    const uint8_t* wr0 = (row0 < V) ? (w_fp4 + (size_t)row0 * w_stride) : nullptr;
    const uint8_t* sr0 = (row0 < V) ? (w_sc + (size_t)row0 * sc_stride) : nullptr;
    const uint8_t* wr1 = (row1 < V) ? (w_fp4 + (size_t)row1 * w_stride) : nullptr;
    const uint8_t* sr1 = (row1 < V) ? (w_sc + (size_t)row1 * sc_stride) : nullptr;

    float sum0 = 0.0f;
    float sum1 = 0.0f;

    for (int k0 = 0; k0 < K; k0 += kMgTileK) {
        const int tile_k = (k0 + kMgTileK <= K) ? kMgTileK : (K - k0);
        const int n_u4 = tile_k >> 3;
        const uint4* x_u4 = reinterpret_cast<const uint4*>(x + k0);
        for (int i = threadIdx.x; i < n_u4; i += blockDim.x) {
            sh_x[i] = x_u4[i];
        }
        __syncthreads();

        const int tile_pairs = tile_k >> 5;
        const int p_base = k0 >> 5;
        if (wr0 && wr1) {
            for (int tp = lane; tp < tile_pairs; tp += warpSize) {
                const int p = p_base + tp;
                const uint4 xv0 = sh_x[tp * 4];
                const uint4 xv1 = sh_x[tp * 4 + 1];
                const uint4 xv2 = sh_x[tp * 4 + 2];
                const uint4 xv3 = sh_x[tp * 4 + 3];
                const mg_f32x2_t fx0[8] = {
                    mg_bf16x2_u32_to_v2(xv0.x), mg_bf16x2_u32_to_v2(xv0.y),
                    mg_bf16x2_u32_to_v2(xv0.z), mg_bf16x2_u32_to_v2(xv0.w),
                    mg_bf16x2_u32_to_v2(xv1.x), mg_bf16x2_u32_to_v2(xv1.y),
                    mg_bf16x2_u32_to_v2(xv1.z), mg_bf16x2_u32_to_v2(xv1.w)
                };
                const mg_f32x2_t fx1[8] = {
                    mg_bf16x2_u32_to_v2(xv2.x), mg_bf16x2_u32_to_v2(xv2.y),
                    mg_bf16x2_u32_to_v2(xv2.z), mg_bf16x2_u32_to_v2(xv2.w),
                    mg_bf16x2_u32_to_v2(xv3.x), mg_bf16x2_u32_to_v2(xv3.y),
                    mg_bf16x2_u32_to_v2(xv3.z), mg_bf16x2_u32_to_v2(xv3.w)
                };
                const mg_u32x4_t w0 = mg_w_load_u4(wr0 + (size_t)p * 16u);
                const uint16_t s0p = mg_w_load_u16(sr0 + (size_t)p * 2u);
                const mg_u32x4_t w1 = mg_w_load_u4(wr1 + (size_t)p * 16u);
                const uint16_t s1p = mg_w_load_u16(sr1 + (size_t)p * 2u);
                sum0 += mg_dot16_e2m1_pk(fx0, w0[0], w0[1], mg_e4m3((uint8_t)(s0p & 0xFFu)));
                sum0 += mg_dot16_e2m1_pk(fx1, w0[2], w0[3], mg_e4m3((uint8_t)(s0p >> 8)));
                sum1 += mg_dot16_e2m1_pk(fx0, w1[0], w1[1], mg_e4m3((uint8_t)(s1p & 0xFFu)));
                sum1 += mg_dot16_e2m1_pk(fx1, w1[2], w1[3], mg_e4m3((uint8_t)(s1p >> 8)));
            }
        } else if (wr0) {
            for (int tp = lane; tp < tile_pairs; tp += warpSize) {
                const int p = p_base + tp;
                const uint4 xv0 = sh_x[tp * 4];
                const uint4 xv1 = sh_x[tp * 4 + 1];
                const uint4 xv2 = sh_x[tp * 4 + 2];
                const uint4 xv3 = sh_x[tp * 4 + 3];
                const mg_u32x4_t w0 = mg_w_load_u4(wr0 + (size_t)p * 16u);
                const uint16_t s0p = mg_w_load_u16(sr0 + (size_t)p * 2u);
                sum0 += mg_dot16_e2m1_vec(xv0, xv1, w0[0], w0[1], mg_e4m3((uint8_t)(s0p & 0xFFu)));
                sum0 += mg_dot16_e2m1_vec(xv2, xv3, w0[2], w0[3], mg_e4m3((uint8_t)(s0p >> 8)));
            }
        }
        if (k0 + kMgTileK < K) __syncthreads();
    }

    auto finish = [&](float s) {
        float val = s * global_scale;
        if (softcap > 0.0f) {
            val = softcap * tanhf(val * (output_multiplier / softcap));
        } else if (output_multiplier != 1.0f) {
            val *= output_multiplier;
        }
        return val;
    };

    if (wr0) {
        sum0 = mg_warp_sum(sum0);
        if (lane == 0) logits_out[row0] = finish(sum0);
    }
    if (wr1) {
        sum1 = mg_warp_sum(sum1);
        if (lane == 0) logits_out[row1] = finish(sum1);
    }
#endif
}

template <int BM>
__global__ void mg_nvfp4_lm_head_softcap_multi_m_kernel(
    const __hip_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_fp4,
    const uint8_t* __restrict__ w_sc,
    float global_scale,
    float output_multiplier,
    float softcap,
    float* __restrict__ logits_out,
    int V,
    int K) {
    const int warps_per_block = blockDim.x / warpSize;
    const int wid = threadIdx.x / warpSize;
    const int lane = threadIdx.x & (warpSize - 1);
    const int row = blockIdx.x * warps_per_block + wid;
    if (row >= V) return;

    const int n_blks = K >> 4;
    const uint8_t* wr = w_fp4 + (size_t)row * (size_t)(K >> 1);
    const uint8_t* sr = w_sc + (size_t)row * (size_t)n_blks;

    float sums[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) sums[m] = 0.0f;

    const int n_pairs = K >> 5;
    for (int p = lane; p < n_pairs; p += warpSize) {
        const mg_u32x4_t w16 = mg_nt_load_u4(wr + (size_t)p * 16u);
        const uint16_t sp = mg_nt_load_u16(sr + (size_t)p * 2u);
        float wv[16];
        mg_unpack16_e2m1_scaled(w16[0], w16[1], mg_e4m3((uint8_t)(sp & 0xFFu)), wv);
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            const __hip_bfloat16* xm = x + (size_t)m * (size_t)K + (size_t)p * 32u;
            sums[m] += mg_dot16_f32_bf16(*reinterpret_cast<const uint4*>(xm),
                                         *reinterpret_cast<const uint4*>(xm + 8), wv);
        }
        mg_unpack16_e2m1_scaled(w16[2], w16[3], mg_e4m3((uint8_t)(sp >> 8)), wv);
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            const __hip_bfloat16* xm = x + (size_t)m * (size_t)K + (size_t)p * 32u + 16u;
            sums[m] += mg_dot16_f32_bf16(*reinterpret_cast<const uint4*>(xm),
                                         *reinterpret_cast<const uint4*>(xm + 8), wv);
        }
    }

    #pragma unroll
    for (int m = 0; m < BM; ++m) {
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

template <int MAX_M>
__global__ void mg_nvfp4_lm_head_softcap_multi_m_rt_kernel(
    const __hip_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_fp4,
    const uint8_t* __restrict__ w_sc,
    float global_scale,
    float output_multiplier,
    float softcap,
    float* __restrict__ logits_out,
    int M,
    int V,
    int K) {
    const int warps_per_block = blockDim.x / warpSize;
    const int wid = threadIdx.x / warpSize;
    const int lane = threadIdx.x & (warpSize - 1);
    const int row = blockIdx.x * warps_per_block + wid;
    if (row >= V) return;

    const int n_blks = K >> 4;
    const uint8_t* wr = w_fp4 + (size_t)row * (size_t)(K >> 1);
    const uint8_t* sr = w_sc + (size_t)row * (size_t)n_blks;

    float sums[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) sums[m] = 0.0f;

    const int n_pairs = K >> 5;
    for (int p = lane; p < n_pairs; p += warpSize) {
        const mg_u32x4_t w16 = mg_nt_load_u4(wr + (size_t)p * 16u);
        const uint16_t sp = mg_nt_load_u16(sr + (size_t)p * 2u);
        float wv[16];
        mg_unpack16_e2m1_scaled(w16[0], w16[1], mg_e4m3((uint8_t)(sp & 0xFFu)), wv);
        for (int m = 0; m < M; ++m) {
            const __hip_bfloat16* xm = x + (size_t)m * (size_t)K + (size_t)p * 32u;
            sums[m] += mg_dot16_f32_bf16(*reinterpret_cast<const uint4*>(xm),
                                         *reinterpret_cast<const uint4*>(xm + 8), wv);
        }
        mg_unpack16_e2m1_scaled(w16[2], w16[3], mg_e4m3((uint8_t)(sp >> 8)), wv);
        for (int m = 0; m < M; ++m) {
            const __hip_bfloat16* xm = x + (size_t)m * (size_t)K + (size_t)p * 32u + 16u;
            sums[m] += mg_dot16_f32_bf16(*reinterpret_cast<const uint4*>(xm),
                                         *reinterpret_cast<const uint4*>(xm + 8), wv);
        }
    }

    for (int m = 0; m < M; ++m) {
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

__device__ __forceinline__ uint4 mg_unpack8_e2m1_to_bf16_u4(uint32_t u, float s) {
#if defined(__gfx950__)
    const mg_f32x2_t f0 = __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(u, 1.0f, 0) * s;
    const mg_f32x2_t f1 = __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(u, 1.0f, 1) * s;
    const mg_f32x2_t f2 = __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(u, 1.0f, 2) * s;
    const mg_f32x2_t f3 = __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(u, 1.0f, 3) * s;
    const mg_bf16x2_gfx950_t p0 = {static_cast<__bf16>(f0[0]), static_cast<__bf16>(f0[1])};
    const mg_bf16x2_gfx950_t p1 = {static_cast<__bf16>(f1[0]), static_cast<__bf16>(f1[1])};
    const mg_bf16x2_gfx950_t p2 = {static_cast<__bf16>(f2[0]), static_cast<__bf16>(f2[1])};
    const mg_bf16x2_gfx950_t p3 = {static_cast<__bf16>(f3[0]), static_cast<__bf16>(f3[1])};
    return make_uint4(
        __builtin_bit_cast(uint32_t, p0),
        __builtin_bit_cast(uint32_t, p1),
        __builtin_bit_cast(uint32_t, p2),
        __builtin_bit_cast(uint32_t, p3));
#elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
      defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || \
      defined(__gfx1152__) || defined(__gfx1153__) || defined(__gfx11_generic__) || \
      defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12_generic__) || \
      defined(__gfx942__) || defined(__gfx940__) || defined(__gfx941__) || defined(__gfx90a__)
    constexpr uint32_t lo0 = 0xC0800000u;
    constexpr uint32_t lo1 = 0xC0804000u;
    constexpr uint32_t hi0 = 0x3F3F3F00u;
    constexpr uint32_t hi1 = 0x40404040u;
    const uint32_t even = u & 0x07070707u;
    const uint32_t odd = (u >> 4) & 0x07070707u;
    const uint32_t le = __builtin_amdgcn_perm(lo1, lo0, even);
    const uint32_t lo = __builtin_amdgcn_perm(lo1, lo0, odd);
    const uint32_t he = __builtin_amdgcn_perm(hi1, hi0, even) ^ ((u << 4) & 0x80808080u);
    const uint32_t ho = __builtin_amdgcn_perm(hi1, hi0, odd) ^ (u & 0x80808080u);
    const float2 fe01 = mg_bf16x2_u32_to_f32x2(__builtin_amdgcn_perm(he, le, 0x05010400u));
    const float2 fo01 = mg_bf16x2_u32_to_f32x2(__builtin_amdgcn_perm(ho, lo, 0x05010400u));
    const float2 fe23 = mg_bf16x2_u32_to_f32x2(__builtin_amdgcn_perm(he, le, 0x07030602u));
    const float2 fo23 = mg_bf16x2_u32_to_f32x2(__builtin_amdgcn_perm(ho, lo, 0x07030602u));
    return make_uint4(
        mg_f32x2_to_bf16x2_u32(fe01.x * s, fo01.x * s),
        mg_f32x2_to_bf16x2_u32(fe01.y * s, fo01.y * s),
        mg_f32x2_to_bf16x2_u32(fe23.x * s, fo23.x * s),
        mg_f32x2_to_bf16x2_u32(fe23.y * s, fo23.y * s));
#else
    const uint32_t lo = u & 0x0F0F0F0Fu;
    const uint32_t hi = (u >> 4) & 0x0F0F0F0Fu;
    const float e0 = mg_e2m1(lo & 0xFu) * s;
    const float e1 = mg_e2m1(hi & 0xFu) * s;
    const float e2 = mg_e2m1((lo >> 8) & 0xFu) * s;
    const float e3 = mg_e2m1((hi >> 8) & 0xFu) * s;
    const float e4 = mg_e2m1((lo >> 16) & 0xFu) * s;
    const float e5 = mg_e2m1((hi >> 16) & 0xFu) * s;
    const float e6 = mg_e2m1((lo >> 24) & 0xFu) * s;
    const float e7 = mg_e2m1((hi >> 24) & 0xFu) * s;
    return make_uint4(
        mg_f32x2_to_bf16x2_u32(e0, e1),
        mg_f32x2_to_bf16x2_u32(e2, e3),
        mg_f32x2_to_bf16x2_u32(e4, e5),
        mg_f32x2_to_bf16x2_u32(e6, e7));
#endif
}

__global__ void mg_dequant_nvfp4_to_bf16_kernel(
    const uint8_t* __restrict__ w_fp4,
    const uint8_t* __restrict__ w_sc,
    float global_scale,
    __hip_bfloat16* __restrict__ dst_bf16,
    int64_t total_u32) {
#if defined(__gfx950__) || MG_IS_CDNA_MFMA
    const int64_t blk = (int64_t)blockIdx.x * (int64_t)blockDim.x + (int64_t)threadIdx.x;
    const int64_t idx = blk << 1;
    if (idx >= total_u32) return;
    const uint2 u2 = mg_nt_load_u2(w_fp4 + (idx << 2));
    const uint8_t sb = __builtin_nontemporal_load(w_sc + blk);
#if defined(__gfx950__)
    const float s = mg_e4m3_gfx950(sb) * global_scale;
#else
    const float s = mg_e4m3(sb) * global_scale;
#endif
    uint4* dst4 = reinterpret_cast<uint4*>(dst_bf16);
    dst4[idx] = mg_unpack8_e2m1_to_bf16_u4(u2.x, s);
    dst4[idx + 1] = mg_unpack8_e2m1_to_bf16_u4(u2.y, s);
#else
    const int64_t idx = (int64_t)blockIdx.x * (int64_t)blockDim.x + (int64_t)threadIdx.x;
    if (idx >= total_u32) return;
    const uint32_t u = __builtin_nontemporal_load(reinterpret_cast<const uint32_t*>(w_fp4) + idx);
    const uint8_t sb = __builtin_nontemporal_load(w_sc + (idx >> 1));
    const float s = mg_e4m3(sb) * global_scale;
    reinterpret_cast<uint4*>(dst_bf16)[idx] = mg_unpack8_e2m1_to_bf16_u4(u, s);
#endif
}

__global__ void mg_dequant_nvfp4_qkvg_to_bf16_kernel(
    const uint8_t* __restrict__ w_fp4,
    const uint8_t* __restrict__ w_sc,
    int64_t u32_q, float gsq,
    int64_t u32_qk, float gsk,
    int64_t u32_qkv, float gsv,
    float gsg,
    __hip_bfloat16* __restrict__ dst_bf16,
    int64_t total_u32) {
#if defined(__gfx950__) || MG_IS_CDNA_MFMA
    const int64_t blk = (int64_t)blockIdx.x * (int64_t)blockDim.x + (int64_t)threadIdx.x;
    const int64_t idx = blk << 1;
    if (idx >= total_u32) return;
    const float gs = (idx < u32_q) ? gsq : ((idx < u32_qk) ? gsk : ((idx < u32_qkv) ? gsv : gsg));
    const uint2 u2 = mg_nt_load_u2(w_fp4 + (idx << 2));
    const uint8_t sb = __builtin_nontemporal_load(w_sc + blk);
#if defined(__gfx950__)
    const float s = mg_e4m3_gfx950(sb) * gs;
#else
    const float s = mg_e4m3(sb) * gs;
#endif
    uint4* dst4 = reinterpret_cast<uint4*>(dst_bf16);
    dst4[idx] = mg_unpack8_e2m1_to_bf16_u4(u2.x, s);
    dst4[idx + 1] = mg_unpack8_e2m1_to_bf16_u4(u2.y, s);
#else
    const int64_t idx = (int64_t)blockIdx.x * (int64_t)blockDim.x + (int64_t)threadIdx.x;
    if (idx >= total_u32) return;
    const float gs = (idx < u32_q) ? gsq : ((idx < u32_qk) ? gsk : ((idx < u32_qkv) ? gsv : gsg));
    const uint32_t u = __builtin_nontemporal_load(reinterpret_cast<const uint32_t*>(w_fp4) + idx);
    const uint8_t sb = __builtin_nontemporal_load(w_sc + (idx >> 1));
    const float s = mg_e4m3(sb) * gs;
    reinterpret_cast<uint4*>(dst_bf16)[idx] = mg_unpack8_e2m1_to_bf16_u4(u, s);
#endif
}

__global__ void mg_dequant_nvfp4_pair_to_bf16_kernel(
    const uint8_t* __restrict__ w_fp4,
    const uint8_t* __restrict__ w_sc,
    int64_t u32_a, float gsa,
    float gsb,
    __hip_bfloat16* __restrict__ dst_bf16,
    int64_t total_u32) {
#if defined(__gfx950__) || MG_IS_CDNA_MFMA
    const int64_t blk = (int64_t)blockIdx.x * (int64_t)blockDim.x + (int64_t)threadIdx.x;
    const int64_t idx = blk << 1;
    if (idx >= total_u32) return;
    const float gs = (idx < u32_a) ? gsa : gsb;
    const uint2 u2 = mg_nt_load_u2(w_fp4 + (idx << 2));
    const uint8_t sb = __builtin_nontemporal_load(w_sc + blk);
#if defined(__gfx950__)
    const float s = mg_e4m3_gfx950(sb) * gs;
#else
    const float s = mg_e4m3(sb) * gs;
#endif
    uint4* dst4 = reinterpret_cast<uint4*>(dst_bf16);
    dst4[idx] = mg_unpack8_e2m1_to_bf16_u4(u2.x, s);
    dst4[idx + 1] = mg_unpack8_e2m1_to_bf16_u4(u2.y, s);
#else
    const int64_t idx = (int64_t)blockIdx.x * (int64_t)blockDim.x + (int64_t)threadIdx.x;
    if (idx >= total_u32) return;
    const float gs = (idx < u32_a) ? gsa : gsb;
    const uint32_t u = __builtin_nontemporal_load(reinterpret_cast<const uint32_t*>(w_fp4) + idx);
    const uint8_t sb = __builtin_nontemporal_load(w_sc + (idx >> 1));
    const float s = mg_e4m3(sb) * gs;
    reinterpret_cast<uint4*>(dst_bf16)[idx] = mg_unpack8_e2m1_to_bf16_u4(u, s);
#endif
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

__global__ void mg_add_inplace_kernel(
    __hip_bfloat16* __restrict__ dst,
    const __hip_bfloat16* __restrict__ src,
    int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = mg_f2bf(mg_bf2f(dst[i]) + mg_bf2f(src[i]));
    }
}

static bool mg_host_is_gfx11_wmma() {
    static int cached = -1;
    if (cached < 0) {
        int dev = 0;
        (void)hipGetDevice(&dev);
        hipDeviceProp_t prop{};
        (void)hipGetDeviceProperties(&prop, dev);
        cached = (prop.warpSize == 32 && std::strncmp(prop.gcnArchName, "gfx11", 5) == 0) ? 1 : 0;
    }
    return cached != 0;
}

static bool mg_host_is_cdna_mfma() {
    static int cached = -1;
    if (cached < 0) {
        int dev = 0;
        (void)hipGetDevice(&dev);
        hipDeviceProp_t prop{};
        (void)hipGetDeviceProperties(&prop, dev);
        cached = (prop.warpSize == 64 &&
                  (std::strncmp(prop.gcnArchName, "gfx942", 6) == 0 ||
                   std::strncmp(prop.gcnArchName, "gfx950", 6) == 0 ||
                   std::strncmp(prop.gcnArchName, "gfx940", 6) == 0 ||
                   std::strncmp(prop.gcnArchName, "gfx941", 6) == 0 ||
                   std::strncmp(prop.gcnArchName, "gfx90a", 6) == 0)) ? 1 : 0;
    }
    return cached != 0;
}

static bool mg_host_is_gfx950() {
    static int cached = -1;
    if (cached < 0) {
        int dev = 0;
        (void)hipGetDevice(&dev);
        hipDeviceProp_t prop{};
        (void)hipGetDeviceProperties(&prop, dev);
        cached = (prop.warpSize == 64 && std::strncmp(prop.gcnArchName, "gfx950", 6) == 0) ? 1 : 0;
    }
    return cached != 0;
}

static bool mg_host_is_gfx942() {
    static int cached = -1;
    if (cached < 0) {
        int dev = 0;
        (void)hipGetDevice(&dev);
        hipDeviceProp_t prop{};
        (void)hipGetDeviceProperties(&prop, dev);
        cached = (prop.warpSize == 64 && std::strncmp(prop.gcnArchName, "gfx942", 6) == 0) ? 1 : 0;
    }
    return cached != 0;
}

static int mg_device_warp_size() {
    static int ws = 0;
    if (ws == 0) {
        int dev = 0;
        (void)hipGetDevice(&dev);
        hipDeviceProp_t prop{};
        (void)hipGetDeviceProperties(&prop, dev);
        ws = prop.warpSize > 0 ? prop.warpSize : 64;
    }
    return ws;
}

static int mg_device_cu_count() {
    static int cus = 0;
    if (cus == 0) {
        int dev = 0;
        (void)hipGetDevice(&dev);
        hipDeviceProp_t prop{};
        (void)hipGetDeviceProperties(&prop, dev);
        cus = prop.multiProcessorCount > 0 ? prop.multiProcessorCount : 40;
    }
    return cus;
}

}

void launch_mg_embed_norm_nvfp4(
    const int32_t* d_tokens,
    const uint8_t* w_fp4,
    const uint8_t* w_sc,
    float global_scale,
    __hip_bfloat16* out,
    int T,
    int D,
    int vocab_size,
    float eps,
    hipStream_t stream) {
    if (T <= 0 || D <= 0) return;
    hipLaunchKernelGGL(
        mg_embed_norm_nvfp4_kernel, dim3(T), dim3(256), 0, stream,
        d_tokens, w_fp4, w_sc, global_scale, out, T, D, vocab_size, eps);
}

void launch_mg_rmsnorm(
    const __hip_bfloat16* x,
    const __hip_bfloat16* w,
    __hip_bfloat16* out,
    int rows,
    int D,
    float eps,
    bool centered,
    hipStream_t stream) {
    if (rows <= 0 || D <= 0) return;
    hipLaunchKernelGGL(
        mg_rmsnorm_kernel, dim3(rows), dim3(256), 0, stream,
        x, w, out, rows, D, eps, centered);
}

void launch_mg_centered_rmsnorm_residual_add(
    const __hip_bfloat16* sub_out,
    const __hip_bfloat16* w,
    __hip_bfloat16* residual,
    int rows,
    int D,
    float eps,
    hipStream_t stream) {
    if (rows <= 0 || D <= 0) return;
    hipLaunchKernelGGL(
        mg_centered_rmsnorm_residual_add_kernel, dim3(rows), dim3(256), 0, stream,
        sub_out, w, residual, rows, D, eps);
}

void launch_mg_post_norm_res_pre_norm(
    const __hip_bfloat16* sub_out,
    const __hip_bfloat16* post_w,
    __hip_bfloat16* residual,
    const __hip_bfloat16* next_w,
    __hip_bfloat16* next_norm_out,
    int rows,
    int D,
    float post_eps,
    float next_eps,
    bool next_centered,
    hipStream_t stream) {
    if (rows <= 0 || D <= 0) return;
    hipLaunchKernelGGL(
        mg_post_norm_res_pre_norm_kernel, dim3(rows), dim3(256), 0, stream,
        sub_out, post_w, residual, next_w, next_norm_out, rows, D, post_eps, next_eps, next_centered);
}

void launch_mg_nvfp4_gemv(
    const __hip_bfloat16* x,
    const uint8_t* w_fp4,
    const uint8_t* w_sc,
    float global_scale,
    __hip_bfloat16* y,
    int M,
    int N,
    int K,
    hipStream_t stream,
    float* splitk_scratch,
    size_t splitk_scratch_floats) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    const int ws = mg_device_warp_size();
    const int warps_per_block = 4;
    if (M == 1) {
        const int rows_per_block = mg_host_is_gfx942() ? warps_per_block : (warps_per_block * 2);
        const int blocks_n = (N + rows_per_block - 1) / rows_per_block;
        const int sk = muse_glimmer_rocm_choose_split_k(N, K, rows_per_block, mg_device_cu_count());
        if (sk > 1 && splitk_scratch && splitk_scratch_floats >= (size_t)sk * (size_t)N) {
            hipLaunchKernelGGL(
                mg_nvfp4_gemv_t1_splitk_kernel, dim3(blocks_n, sk),
                dim3(warps_per_block * ws), 0, stream,
                x, w_fp4, w_sc, splitk_scratch, N, K);
            hipLaunchKernelGGL(
                mg_splitk_reduce_bf16_kernel, dim3((N + 255) / 256), dim3(256), 0, stream,
                splitk_scratch, global_scale, y, N, sk);
            return;
        }
        hipLaunchKernelGGL(
            mg_nvfp4_gemv_t1_nr2_kernel, dim3(blocks_n),
            dim3(warps_per_block * ws), 0, stream,
            x, w_fp4, w_sc, global_scale, y, N, K);
        return;
    }
    if (muse_glimmer_rocm_use_cdna_mfma_nvfp4(M, N, K, mg_host_is_gfx950() || (mg_host_is_cdna_mfma() && M > 16))) {
        const int sk = muse_glimmer_rocm_cdna_mfma_split_k(M, N, K, mg_device_cu_count());
        const bool use_sk = (sk > 1 && splitk_scratch && splitk_scratch_floats >= (size_t)sk * (size_t)M * (size_t)N);
        auto launch_mfma32 = [&]<int MT>() {
            if (use_sk) {
                hipLaunchKernelGGL(
                    HIP_KERNEL_NAME(mg_nvfp4_gemm_gfx950_mfma32_kernel<MT, true>),
                    dim3((N + 63) / 64, sk), dim3(256), 0, stream,
                    x, w_fp4, w_sc, global_scale, y, splitk_scratch, M, N, K, sk);
                const int total = M * N;
                hipLaunchKernelGGL(
                    mg_wmma_splitk_reduce_bf16_kernel, dim3((total + 255) / 256), dim3(256), 0, stream,
                    splitk_scratch, global_scale, y, M, N, sk);
            } else {
                hipLaunchKernelGGL(
                    HIP_KERNEL_NAME(mg_nvfp4_gemm_gfx950_mfma32_kernel<MT, false>),
                    dim3((N + 63) / 64), dim3(256), 0, stream,
                    x, w_fp4, w_sc, global_scale, y, nullptr, M, N, K, 1);
            }
        };
        if (M <= 16) launch_mfma32.template operator()<1>();
        else if (M <= 32) launch_mfma32.template operator()<2>();
        else launch_mfma32.template operator()<4>();
        return;
    }
    if (muse_glimmer_rocm_use_wmma_nvfp4(M, N, K, mg_host_is_cdna_mfma())) {
        const int sk = muse_glimmer_rocm_wmma_split_k(M, N, K, mg_device_cu_count());
        if (sk > 1 && splitk_scratch && splitk_scratch_floats >= (size_t)sk * (size_t)M * (size_t)N) {
            hipLaunchKernelGGL(
                mg_nvfp4_gemm_mfma_splitk_cdna_kernel, dim3((N + 63) / 64, sk), dim3(256), 0, stream,
                x, w_fp4, w_sc, splitk_scratch, M, N, K, sk);
            const int total = M * N;
            hipLaunchKernelGGL(
                mg_wmma_splitk_reduce_bf16_kernel, dim3((total + 255) / 256), dim3(256), 0, stream,
                splitk_scratch, global_scale, y, M, N, sk);
            return;
        }
        hipLaunchKernelGGL(
            mg_nvfp4_gemm_mfma_cdna_kernel, dim3((N + 63) / 64), dim3(256), 0, stream,
            x, w_fp4, w_sc, global_scale, y, M, N, K);
        return;
    }
    if (muse_glimmer_rocm_use_wmma_nvfp4(M, N, K, mg_host_is_gfx11_wmma())) {
        const int sk = muse_glimmer_rocm_wmma_split_k(M, N, K, mg_device_cu_count());
        if (sk > 1 && splitk_scratch && splitk_scratch_floats >= (size_t)sk * (size_t)M * (size_t)N) {
            hipLaunchKernelGGL(
                mg_nvfp4_gemm_wmma_splitk_gfx11_kernel, dim3((N + 63) / 64, sk), dim3(128), 0, stream,
                x, w_fp4, w_sc, splitk_scratch, M, N, K, sk);
            const int total = M * N;
            hipLaunchKernelGGL(
                mg_wmma_splitk_reduce_bf16_kernel, dim3((total + 255) / 256), dim3(256), 0, stream,
                splitk_scratch, global_scale, y, M, N, sk);
            return;
        }
        hipLaunchKernelGGL(
            mg_nvfp4_gemm_wmma_gfx11_kernel, dim3((N + 63) / 64), dim3(128), 0, stream,
            x, w_fp4, w_sc, global_scale, y, M, N, K);
        return;
    }
    const dim3 grid((N + warps_per_block - 1) / warps_per_block);
    const dim3 block(warps_per_block * ws);
    switch (M) {
        case 2: hipLaunchKernelGGL(HIP_KERNEL_NAME(mg_nvfp4_gemv_multi_m_kernel<2>), grid, block, 0, stream, x, w_fp4, w_sc, global_scale, y, N, K); return;
        case 3: hipLaunchKernelGGL(HIP_KERNEL_NAME(mg_nvfp4_gemv_multi_m_kernel<3>), grid, block, 0, stream, x, w_fp4, w_sc, global_scale, y, N, K); return;
        case 4: hipLaunchKernelGGL(HIP_KERNEL_NAME(mg_nvfp4_gemv_multi_m_kernel<4>), grid, block, 0, stream, x, w_fp4, w_sc, global_scale, y, N, K); return;
        case 5: hipLaunchKernelGGL(HIP_KERNEL_NAME(mg_nvfp4_gemv_multi_m_kernel<5>), grid, block, 0, stream, x, w_fp4, w_sc, global_scale, y, N, K); return;
        case 6: hipLaunchKernelGGL(HIP_KERNEL_NAME(mg_nvfp4_gemv_multi_m_kernel<6>), grid, block, 0, stream, x, w_fp4, w_sc, global_scale, y, N, K); return;
        case 7: hipLaunchKernelGGL(HIP_KERNEL_NAME(mg_nvfp4_gemv_multi_m_kernel<7>), grid, block, 0, stream, x, w_fp4, w_sc, global_scale, y, N, K); return;
        case 8: hipLaunchKernelGGL(HIP_KERNEL_NAME(mg_nvfp4_gemv_multi_m_kernel<8>), grid, block, 0, stream, x, w_fp4, w_sc, global_scale, y, N, K); return;
        default: break;
    }
    if (M <= 16) {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(mg_nvfp4_gemv_multi_m_rt_kernel<16>), grid, block, 0, stream, x, w_fp4, w_sc, global_scale, y, M, N, K);
        return;
    }
    for (int off = 0; off < M; off += 16) {
        const int bm = (off + 16 <= M) ? 16 : (M - off);
        launch_mg_nvfp4_gemv(x + (size_t)off * (size_t)K, w_fp4, w_sc, global_scale,
                             y + (size_t)off * (size_t)N, bm, N, K, stream);
    }
}

void launch_mg_nvfp4_gemv_qkvg(
    const __hip_bfloat16* x,
    const uint8_t* wq_fp4, const uint8_t* wq_sc, float gsq, int Nq, __hip_bfloat16* yq,
    const uint8_t* wk_fp4, const uint8_t* wk_sc, float gsk, int Nk, __hip_bfloat16* yk,
    const uint8_t* wv_fp4, const uint8_t* wv_sc, float gsv, int Nv, __hip_bfloat16* yv,
    const uint8_t* wg_fp4, const uint8_t* wg_sc, float gsg, int Ng, __hip_bfloat16* yg,
    int M,
    int K,
    hipStream_t stream,
    float* splitk_scratch,
    size_t splitk_scratch_floats) {
    const int total_N = Nq + Nk + Nv + Ng;
    if (M <= 0 || total_N <= 0 || K <= 0) return;
    const int ws = mg_device_warp_size();
    const int warps_per_block = 4;
    if (M == 1) {
        const int rows_per_block = mg_host_is_gfx942() ? warps_per_block : (warps_per_block * 2);
        const int blocks_n = (total_N + rows_per_block - 1) / rows_per_block;
        hipLaunchKernelGGL(
            mg_nvfp4_gemv_qkvg_t1_nr2_kernel, dim3(blocks_n),
            dim3(warps_per_block * ws), 0, stream,
            x, wq_fp4, wq_sc, gsq, Nq, yq,
            wk_fp4, wk_sc, gsk, Nk, yk,
            wv_fp4, wv_sc, gsv, Nv, yv,
            wg_fp4, wg_sc, gsg, Ng, yg, K);
        return;
    }
    if (muse_glimmer_rocm_use_cdna_mfma_nvfp4(M, total_N, K, mg_host_is_gfx950() || (mg_host_is_cdna_mfma() && M > 16))) {
        const int sk = muse_glimmer_rocm_cdna_mfma_split_k(M, total_N, K, mg_device_cu_count());
        const bool use_sk = (sk > 1 && splitk_scratch && splitk_scratch_floats >= (size_t)sk * (size_t)M * (size_t)total_N);
        auto launch_qkvg32 = [&]<int MT>() {
            if (use_sk) {
                hipLaunchKernelGGL(
                    HIP_KERNEL_NAME(mg_nvfp4_qkvg_gfx950_mfma32_kernel<MT, true>),
                    dim3((total_N + 63) / 64, sk), dim3(256), 0, stream,
                    x, wq_fp4, wq_sc, gsq, Nq, yq,
                    wk_fp4, wk_sc, gsk, Nk, yk,
                    wv_fp4, wv_sc, gsv, Nv, yv,
                    wg_fp4, wg_sc, gsg, Ng, yg, splitk_scratch, M, K, sk);
                const int total = M * total_N;
                hipLaunchKernelGGL(
                    mg_mfma_splitk_reduce_qkvg_bf16_kernel, dim3((total + 255) / 256), dim3(256), 0, stream,
                    splitk_scratch, gsq, Nq, yq, gsk, Nk, yk, gsv, Nv, yv, gsg, Ng, yg, M, sk);
            } else {
                hipLaunchKernelGGL(
                    HIP_KERNEL_NAME(mg_nvfp4_qkvg_gfx950_mfma32_kernel<MT, false>),
                    dim3((total_N + 63) / 64), dim3(256), 0, stream,
                    x, wq_fp4, wq_sc, gsq, Nq, yq,
                    wk_fp4, wk_sc, gsk, Nk, yk,
                    wv_fp4, wv_sc, gsv, Nv, yv,
                    wg_fp4, wg_sc, gsg, Ng, yg, nullptr, M, K, 1);
            }
        };
        if (M <= 16) launch_qkvg32.template operator()<1>();
        else if (M <= 32) launch_qkvg32.template operator()<2>();
        else launch_qkvg32.template operator()<4>();
        return;
    }
    if (muse_glimmer_rocm_use_wmma_nvfp4(M, total_N, K, mg_host_is_cdna_mfma())) {
        const int sk = muse_glimmer_rocm_wmma_split_k(M, total_N, K, mg_device_cu_count());
        if (sk > 1 && splitk_scratch && splitk_scratch_floats >= (size_t)sk * (size_t)M * (size_t)total_N) {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(mg_nvfp4_qkvg_mfma_cdna_impl_kernel<true>),
                dim3((total_N + 63) / 64, sk), dim3(256), 0, stream,
                x, wq_fp4, wq_sc, gsq, Nq, yq,
                wk_fp4, wk_sc, gsk, Nk, yk,
                wv_fp4, wv_sc, gsv, Nv, yv,
                wg_fp4, wg_sc, gsg, Ng, yg, splitk_scratch, M, K, sk);
            const int total = M * total_N;
            hipLaunchKernelGGL(
                mg_mfma_splitk_reduce_qkvg_bf16_kernel, dim3((total + 255) / 256), dim3(256), 0, stream,
                splitk_scratch, gsq, Nq, yq, gsk, Nk, yk, gsv, Nv, yv, gsg, Ng, yg, M, sk);
            return;
        }
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(mg_nvfp4_qkvg_mfma_cdna_impl_kernel<false>),
            dim3((total_N + 63) / 64), dim3(256), 0, stream,
            x, wq_fp4, wq_sc, gsq, Nq, yq,
            wk_fp4, wk_sc, gsk, Nk, yk,
            wv_fp4, wv_sc, gsv, Nv, yv,
            wg_fp4, wg_sc, gsg, Ng, yg, nullptr, M, K, 1);
        return;
    }
    if (muse_glimmer_rocm_use_wmma_nvfp4(M, total_N, K, mg_host_is_gfx11_wmma())) {
        hipLaunchKernelGGL(
            mg_nvfp4_qkvg_wmma_gfx11_kernel, dim3((total_N + 63) / 64), dim3(128), 0, stream,
            x, wq_fp4, wq_sc, gsq, Nq, yq,
            wk_fp4, wk_sc, gsk, Nk, yk,
            wv_fp4, wv_sc, gsv, Nv, yv,
            wg_fp4, wg_sc, gsg, Ng, yg, M, K);
        return;
    }
    const dim3 grid((total_N + warps_per_block - 1) / warps_per_block);
    const dim3 block(warps_per_block * ws);
    switch (M) {
        case 2: hipLaunchKernelGGL(HIP_KERNEL_NAME(mg_nvfp4_gemv_qkvg_multi_m_kernel<2>), grid, block, 0, stream, x, wq_fp4, wq_sc, gsq, Nq, yq, wk_fp4, wk_sc, gsk, Nk, yk, wv_fp4, wv_sc, gsv, Nv, yv, wg_fp4, wg_sc, gsg, Ng, yg, K); return;
        case 3: hipLaunchKernelGGL(HIP_KERNEL_NAME(mg_nvfp4_gemv_qkvg_multi_m_kernel<3>), grid, block, 0, stream, x, wq_fp4, wq_sc, gsq, Nq, yq, wk_fp4, wk_sc, gsk, Nk, yk, wv_fp4, wv_sc, gsv, Nv, yv, wg_fp4, wg_sc, gsg, Ng, yg, K); return;
        case 4: hipLaunchKernelGGL(HIP_KERNEL_NAME(mg_nvfp4_gemv_qkvg_multi_m_kernel<4>), grid, block, 0, stream, x, wq_fp4, wq_sc, gsq, Nq, yq, wk_fp4, wk_sc, gsk, Nk, yk, wv_fp4, wv_sc, gsv, Nv, yv, wg_fp4, wg_sc, gsg, Ng, yg, K); return;
        case 5: hipLaunchKernelGGL(HIP_KERNEL_NAME(mg_nvfp4_gemv_qkvg_multi_m_kernel<5>), grid, block, 0, stream, x, wq_fp4, wq_sc, gsq, Nq, yq, wk_fp4, wk_sc, gsk, Nk, yk, wv_fp4, wv_sc, gsv, Nv, yv, wg_fp4, wg_sc, gsg, Ng, yg, K); return;
        case 6: hipLaunchKernelGGL(HIP_KERNEL_NAME(mg_nvfp4_gemv_qkvg_multi_m_kernel<6>), grid, block, 0, stream, x, wq_fp4, wq_sc, gsq, Nq, yq, wk_fp4, wk_sc, gsk, Nk, yk, wv_fp4, wv_sc, gsv, Nv, yv, wg_fp4, wg_sc, gsg, Ng, yg, K); return;
        case 7: hipLaunchKernelGGL(HIP_KERNEL_NAME(mg_nvfp4_gemv_qkvg_multi_m_kernel<7>), grid, block, 0, stream, x, wq_fp4, wq_sc, gsq, Nq, yq, wk_fp4, wk_sc, gsk, Nk, yk, wv_fp4, wv_sc, gsv, Nv, yv, wg_fp4, wg_sc, gsg, Ng, yg, K); return;
        case 8: hipLaunchKernelGGL(HIP_KERNEL_NAME(mg_nvfp4_gemv_qkvg_multi_m_kernel<8>), grid, block, 0, stream, x, wq_fp4, wq_sc, gsq, Nq, yq, wk_fp4, wk_sc, gsk, Nk, yk, wv_fp4, wv_sc, gsv, Nv, yv, wg_fp4, wg_sc, gsg, Ng, yg, K); return;
        default: break;
    }
    if (M <= 16) {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(mg_nvfp4_gemv_qkvg_multi_m_rt_kernel<16>), grid, block, 0, stream, x, wq_fp4, wq_sc, gsq, Nq, yq, wk_fp4, wk_sc, gsk, Nk, yk, wv_fp4, wv_sc, gsv, Nv, yv, wg_fp4, wg_sc, gsg, Ng, yg, M, K);
        return;
    }
    for (int off = 0; off < M; off += 16) {
        const int bm = (off + 16 <= M) ? 16 : (M - off);
        launch_mg_nvfp4_gemv_qkvg(
            x + (size_t)off * (size_t)K,
            wq_fp4, wq_sc, gsq, Nq, yq ? (yq + (size_t)off * (size_t)Nq) : nullptr,
            wk_fp4, wk_sc, gsk, Nk, yk ? (yk + (size_t)off * (size_t)Nk) : nullptr,
            wv_fp4, wv_sc, gsv, Nv, yv ? (yv + (size_t)off * (size_t)Nv) : nullptr,
            wg_fp4, wg_sc, gsg, Ng, yg ? (yg + (size_t)off * (size_t)Ng) : nullptr,
            bm, K, stream);
    }
}

void launch_mg_nvfp4_gate_up_swiglu(
    const __hip_bfloat16* x,
    const uint8_t* wg_fp4, const uint8_t* wg_sc, float gsg,
    const uint8_t* wu_fp4, const uint8_t* wu_sc, float gsu,
    __hip_bfloat16* out,
    int M,
    int inter,
    int K,
    hipStream_t stream,
    float* splitk_scratch,
    size_t splitk_scratch_floats) {
    if (M <= 0 || inter <= 0 || K <= 0) return;
    const int ws = mg_device_warp_size();
    const int warps_per_block = 4;
    if (M == 1) {
        const int rows_per_block = (mg_host_is_gfx950() || mg_host_is_gfx942()) ? warps_per_block : (warps_per_block * 2);
        hipLaunchKernelGGL(
            mg_nvfp4_gate_up_swiglu_t1_lds_kernel, dim3((inter + rows_per_block - 1) / rows_per_block),
            dim3(warps_per_block * ws), 0, stream,
            x, wg_fp4, wg_sc, gsg, wu_fp4, wu_sc, gsu, out, inter, K);
        return;
    }
    if (muse_glimmer_rocm_use_cdna_mfma_nvfp4(M, inter, K, mg_host_is_gfx950() || (mg_host_is_cdna_mfma() && M > 16))) {
        const int sk = muse_glimmer_rocm_cdna_mfma_split_k(M, inter, K, mg_device_cu_count());
        const bool use_sk = (sk > 1 && splitk_scratch && splitk_scratch_floats >= (size_t)sk * (size_t)M * (size_t)inter * 2u);
        auto launch_gu32 = [&]<int MT>() {
            if (use_sk) {
                hipLaunchKernelGGL(
                    HIP_KERNEL_NAME(mg_nvfp4_gate_up_swiglu_gfx950_mfma32_kernel<MT, true>),
                    dim3((inter + 63) / 64, sk), dim3(256), 0, stream,
                    x, wg_fp4, wg_sc, gsg, wu_fp4, wu_sc, gsu, out, splitk_scratch, M, inter, K, sk);
                const int total = M * inter;
                hipLaunchKernelGGL(
                    mg_mfma_splitk_reduce_swiglu_bf16_kernel, dim3((total + 255) / 256), dim3(256), 0, stream,
                    splitk_scratch, gsg, gsu, out, M, inter, sk);
            } else {
                hipLaunchKernelGGL(
                    HIP_KERNEL_NAME(mg_nvfp4_gate_up_swiglu_gfx950_mfma32_kernel<MT, false>),
                    dim3((inter + 63) / 64), dim3(256), 0, stream,
                    x, wg_fp4, wg_sc, gsg, wu_fp4, wu_sc, gsu, out, nullptr, M, inter, K, 1);
            }
        };
        if (M <= 16) launch_gu32.template operator()<1>();
        else if (M <= 32) launch_gu32.template operator()<2>();
        else launch_gu32.template operator()<4>();
        return;
    }
    if (muse_glimmer_rocm_use_wmma_nvfp4(M, inter, K, mg_host_is_cdna_mfma())) {
        const int sk = muse_glimmer_rocm_wmma_split_k(M, inter, K, mg_device_cu_count());
        if (sk > 1 && splitk_scratch && splitk_scratch_floats >= (size_t)sk * (size_t)M * (size_t)inter * 2u) {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(mg_nvfp4_gate_up_swiglu_mfma_cdna_impl_kernel<true>),
                dim3((inter + 63) / 64, sk), dim3(256), 0, stream,
                x, wg_fp4, wg_sc, gsg, wu_fp4, wu_sc, gsu, out, splitk_scratch, M, inter, K, sk);
            const int total = M * inter;
            hipLaunchKernelGGL(
                mg_mfma_splitk_reduce_swiglu_bf16_kernel, dim3((total + 255) / 256), dim3(256), 0, stream,
                splitk_scratch, gsg, gsu, out, M, inter, sk);
            return;
        }
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(mg_nvfp4_gate_up_swiglu_mfma_cdna_impl_kernel<false>),
            dim3((inter + 63) / 64), dim3(256), 0, stream,
            x, wg_fp4, wg_sc, gsg, wu_fp4, wu_sc, gsu, out, nullptr, M, inter, K, 1);
        return;
    }
    if (muse_glimmer_rocm_use_wmma_nvfp4(M, inter, K, mg_host_is_gfx11_wmma())) {
        hipLaunchKernelGGL(
            mg_nvfp4_gate_up_swiglu_wmma_gfx11_kernel, dim3((inter + 63) / 64), dim3(128), 0, stream,
            x, wg_fp4, wg_sc, gsg, wu_fp4, wu_sc, gsu, out, M, inter, K);
        return;
    }
    const dim3 grid((inter + warps_per_block - 1) / warps_per_block);
    const dim3 block(warps_per_block * ws);
    switch (M) {
        case 2: hipLaunchKernelGGL(HIP_KERNEL_NAME(mg_nvfp4_gate_up_swiglu_multi_m_kernel<2>), grid, block, 0, stream, x, wg_fp4, wg_sc, gsg, wu_fp4, wu_sc, gsu, out, inter, K); return;
        case 3: hipLaunchKernelGGL(HIP_KERNEL_NAME(mg_nvfp4_gate_up_swiglu_multi_m_kernel<3>), grid, block, 0, stream, x, wg_fp4, wg_sc, gsg, wu_fp4, wu_sc, gsu, out, inter, K); return;
        case 4: hipLaunchKernelGGL(HIP_KERNEL_NAME(mg_nvfp4_gate_up_swiglu_multi_m_kernel<4>), grid, block, 0, stream, x, wg_fp4, wg_sc, gsg, wu_fp4, wu_sc, gsu, out, inter, K); return;
        case 5: hipLaunchKernelGGL(HIP_KERNEL_NAME(mg_nvfp4_gate_up_swiglu_multi_m_kernel<5>), grid, block, 0, stream, x, wg_fp4, wg_sc, gsg, wu_fp4, wu_sc, gsu, out, inter, K); return;
        case 6: hipLaunchKernelGGL(HIP_KERNEL_NAME(mg_nvfp4_gate_up_swiglu_multi_m_kernel<6>), grid, block, 0, stream, x, wg_fp4, wg_sc, gsg, wu_fp4, wu_sc, gsu, out, inter, K); return;
        case 7: hipLaunchKernelGGL(HIP_KERNEL_NAME(mg_nvfp4_gate_up_swiglu_multi_m_kernel<7>), grid, block, 0, stream, x, wg_fp4, wg_sc, gsg, wu_fp4, wu_sc, gsu, out, inter, K); return;
        case 8: hipLaunchKernelGGL(HIP_KERNEL_NAME(mg_nvfp4_gate_up_swiglu_multi_m_kernel<8>), grid, block, 0, stream, x, wg_fp4, wg_sc, gsg, wu_fp4, wu_sc, gsu, out, inter, K); return;
        default: break;
    }
    if (M <= 16) {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(mg_nvfp4_gate_up_swiglu_multi_m_rt_kernel<16>), grid, block, 0, stream, x, wg_fp4, wg_sc, gsg, wu_fp4, wu_sc, gsu, out, M, inter, K);
        return;
    }
    for (int off = 0; off < M; off += 16) {
        const int bm = (off + 16 <= M) ? 16 : (M - off);
        launch_mg_nvfp4_gate_up_swiglu(
            x + (size_t)off * (size_t)K,
            wg_fp4, wg_sc, gsg, wu_fp4, wu_sc, gsu,
            out + (size_t)off * (size_t)inter, bm, inter, K, stream);
    }
}

void launch_mg_swiglu(
    const __hip_bfloat16* gate,
    const __hip_bfloat16* up,
    __hip_bfloat16* out,
    int n,
    hipStream_t stream) {
    if (n <= 0) return;
    if ((n & 7) == 0) {
        const int n8 = n >> 3;
        hipLaunchKernelGGL(
            mg_swiglu_vec8_kernel, dim3((n8 + 255) / 256), dim3(256), 0, stream,
            gate, up, out, n8);
        return;
    }
    hipLaunchKernelGGL(
        mg_swiglu_kernel, dim3((n + 255) / 256), dim3(256), 0, stream,
        gate, up, out, n);
}

void launch_mg_swiglu_interleaved(
    const __hip_bfloat16* gate_up,
    __hip_bfloat16* out,
    int T,
    int inter,
    hipStream_t stream) {
    if (T <= 0 || inter <= 0) return;
    if ((inter & 7) == 0 &&
        (((uintptr_t)gate_up | (uintptr_t)out) & 15u) == 0u) {
        const int inter8 = inter >> 3;
        const int64_t total8 = (int64_t)T * (int64_t)inter8;
        hipLaunchKernelGGL(
            mg_swiglu_interleaved_vec8_kernel, dim3((int)((total8 + 255) / 256)), dim3(256), 0, stream,
            gate_up, out, T, inter8);
        return;
    }
    const int64_t total = (int64_t)T * (int64_t)inter;
    hipLaunchKernelGGL(
        mg_swiglu_interleaved_kernel, dim3((int)((total + 255) / 256)), dim3(256), 0, stream,
        gate_up, out, T, inter);
}

void launch_mg_qk_norm_rope_kv_write(
    __hip_bfloat16* q,
    const __hip_bfloat16* k_in,
    const __hip_bfloat16* v_in,
    __hip_bfloat16* k_cache,
    __hip_bfloat16* v_cache,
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
    hipStream_t stream) {
    if (T <= 0) return;
    dim3 grid(Hq + Hkv, T);
    const int threads = 128;
    const size_t shmem = (size_t)HD * sizeof(float);
    hipLaunchKernelGGL(
        mg_qk_norm_rope_kv_write_kernel, grid, dim3(threads), shmem, stream,
        q, k_in, v_in, k_cache, v_cache, d_start_pos, start_pos_fallback,
        T, Hq, Hkv, HD, kv_cap, rope_theta, eps, qk_scale_factor);
}

void launch_mg_qk_norm_rope_kv_write_qkvg(
    __hip_bfloat16* qkvg,
    __hip_bfloat16* k_cache,
    __hip_bfloat16* v_cache,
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
    hipStream_t stream) {
    if (T <= 0 || Hq + Hkv <= 0) return;
    dim3 grid(Hq + Hkv, T);
    const int threads = 128;
    const size_t shmem = (size_t)HD * sizeof(float);
    hipLaunchKernelGGL(
        mg_qk_norm_rope_kv_write_qkvg_kernel, grid, dim3(threads), shmem, stream,
        qkvg, k_cache, v_cache, d_start_pos, start_pos_fallback,
        T, Hq, Hkv, HD, kv_cap, rope_theta, eps, qk_scale_factor);
}

void launch_mg_qk_norm_rope_kv_write_kv_fused(
    const __hip_bfloat16* kv,
    __hip_bfloat16* k_cache,
    __hip_bfloat16* v_cache,
    const int32_t* d_start_pos,
    int start_pos_fallback,
    int T,
    int Hkv,
    int HD,
    int kv_cap,
    float rope_theta,
    float eps,
    hipStream_t stream) {
    if (T <= 0 || Hkv <= 0) return;
    dim3 grid(Hkv, T);
    const int threads = 128;
    const size_t shmem = (size_t)HD * sizeof(float);
    hipLaunchKernelGGL(
        mg_qk_norm_rope_kv_write_kv_fused_kernel, grid, dim3(threads), shmem, stream,
        kv, k_cache, v_cache, d_start_pos, start_pos_fallback,
        T, Hkv, HD, kv_cap, rope_theta, eps);
}

void launch_mg_qk_norm_rope_kv_write_batch(
    __hip_bfloat16* q,
    const __hip_bfloat16* k_in,
    const __hip_bfloat16* v_in,
    __hip_bfloat16* const* d_k_caches,
    __hip_bfloat16* const* d_v_caches,
    const int32_t* d_positions,
    int B,
    int Hq,
    int Hkv,
    int HD,
    int kv_cap,
    float rope_theta,
    float eps,
    float qk_scale_factor,
    hipStream_t stream) {
    if (B <= 0) return;
    dim3 grid(Hq + Hkv, B);
    const int threads = 128;
    const size_t shmem = (size_t)HD * sizeof(float);
    hipLaunchKernelGGL(
        mg_qk_norm_rope_kv_write_batch_kernel, grid, dim3(threads), shmem, stream,
        q, k_in, v_in, d_k_caches, d_v_caches, d_positions,
        B, Hq, Hkv, HD, kv_cap, rope_theta, eps, qk_scale_factor);
}

void launch_mg_attn_gated(
    const __hip_bfloat16* q,
    const __hip_bfloat16* gate,
    const __hip_bfloat16* k_cache,
    const __hip_bfloat16* v_cache,
    __hip_bfloat16* out,
    const int32_t* d_start_pos,
    int start_pos_fallback,
    int T,
    int Hq,
    int Hkv,
    int HD,
    int kv_cap,
    int sliding_window,
    hipStream_t stream,
    const MuseGlimmerAttnSplitkScratch* splitk,
    int q_stride,
    int gate_stride,
    bool use_t1_high_splitk) {
    if (T <= 0) return;
    const int ws = mg_device_warp_size();
    if (T >= 16 && HD == 128 && !d_start_pos && (!splitk || T > kMgAttnSplitkMaxT)) {
        if (mg_host_is_gfx11_wmma()) {
            dim3 grid(Hq, (T + 127) / 128);
            hipLaunchKernelGGL(
                mg_attn_gated_prefill_wmma_gfx11_kernel, grid, dim3(256), 0, stream,
                q, gate, k_cache, v_cache, out, start_pos_fallback, T, Hq, Hkv, kv_cap, sliding_window,
                q_stride, gate_stride);
            return;
        }
        if (mg_host_is_cdna_mfma()) {
            dim3 grid(Hq, (T + 63) / 64);
            hipLaunchKernelGGL(
                mg_attn_gated_prefill_mfma_cdna_kernel, grid, dim3(256), 0, stream,
                q, gate, k_cache, v_cache, out, start_pos_fallback, T, Hq, Hkv, kv_cap, sliding_window,
                q_stride, gate_stride);
            return;
        }
        const int nwarps = (ws == 32) ? 8 : 4;
        dim3 grid(Hq, (T + nwarps - 1) / nwarps);
        hipLaunchKernelGGL(
            mg_attn_gated_prefill_tiled_kernel, grid, dim3(nwarps * ws), 0, stream,
            q, gate, k_cache, v_cache, out, start_pos_fallback, T, Hq, Hkv, kv_cap, sliding_window,
            q_stride, gate_stride);
        return;
    }
    const bool has_scratch = (splitk != nullptr && splitk->m != nullptr && splitk->l != nullptr && splitk->o != nullptr &&
                              splitk->max_T >= T && splitk->max_Hq >= Hq && splitk->max_splits >= 16);
    if (muse_glimmer_rocm_use_gqa_wmma_attn(T, Hq, Hkv, HD, mg_host_is_cdna_mfma())) {
        int gqa_splits = 1;
        if (has_scratch) {
            if (T == 1) {
                gqa_splits = muse_glimmer_rocm_t1_gqa_attn_num_splits(
                    Hkv, start_pos_fallback, sliding_window, d_start_pos != nullptr, true,
                    splitk->max_splits, mg_device_cu_count());
            } else {
                gqa_splits = muse_glimmer_rocm_gqa_attn_num_splits(
                    T, start_pos_fallback, sliding_window, d_start_pos != nullptr, true,
                    splitk->max_splits);
            }
        }
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(mg_attn_gated_gqa_mfma_splitk_cdna_kernel<false>),
            dim3(Hkv, gqa_splits, T), dim3(64), 0, stream,
            q, gate, k_cache, v_cache, nullptr, nullptr, out,
            has_scratch ? splitk->m : nullptr,
            has_scratch ? splitk->l : nullptr,
            has_scratch ? splitk->o : nullptr,
            d_start_pos, start_pos_fallback, T, Hq, Hkv, kv_cap, sliding_window, gqa_splits);
        if (gqa_splits > 1) {
            if (T == 1 && gqa_splits <= kMgAttnRocmMaxSplits) {
                hipLaunchKernelGGL(
                    mg_attn_gated_splitk_merge_t1_fast_kernel,
                    dim3(Hq, 1), dim3(128), 0, stream,
                    splitk->m, splitk->l, splitk->o, gate, out, Hq, gqa_splits);
            } else {
                hipLaunchKernelGGL(
                    mg_attn_gated_splitk_merge_kernel,
                    dim3(Hq, T), dim3(128), 0, stream,
                    splitk->m, splitk->l, splitk->o, gate, out, T, Hq, gqa_splits);
            }
        }
        return;
    }
    if (muse_glimmer_rocm_use_gqa_wmma_attn(T, Hq, Hkv, HD, mg_host_is_gfx11_wmma())) {
        if (T == 1 && use_t1_high_splitk) {
            const int gqa_splits = muse_glimmer_rocm_t1_gqa_attn_num_splits(
                Hkv, start_pos_fallback, sliding_window, d_start_pos != nullptr, has_scratch,
                has_scratch ? splitk->max_splits : 1, mg_device_cu_count());
            hipLaunchKernelGGL(
                mg_attn_gated_gqa_wmma_splitk_t1_kernel,
                dim3(Hkv, gqa_splits, 1), dim3(32), 0, stream,
                q, gate, k_cache, v_cache, out,
                has_scratch ? splitk->m : nullptr,
                has_scratch ? splitk->l : nullptr,
                has_scratch ? splitk->o : nullptr,
                d_start_pos, start_pos_fallback, Hq, Hkv, kv_cap, sliding_window, gqa_splits);
            if (gqa_splits > 1) {
                hipLaunchKernelGGL(
                    mg_attn_gated_splitk_merge_t1_fast_kernel,
                    dim3(Hq, 1), dim3(128), 0, stream,
                    splitk->m, splitk->l, splitk->o, gate, out, Hq, gqa_splits);
            }
            return;
        }
        const int gqa_splits = muse_glimmer_rocm_gqa_attn_num_splits(
            T, start_pos_fallback, sliding_window, d_start_pos != nullptr, has_scratch,
            has_scratch ? splitk->max_splits : 1);
        hipLaunchKernelGGL(
            mg_attn_gated_gqa_wmma_splitk_kernel,
            dim3(Hkv, gqa_splits, (T + 3) / 4), dim3(128), 0, stream,
            q, gate, k_cache, v_cache, out,
            has_scratch ? splitk->m : nullptr,
            has_scratch ? splitk->l : nullptr,
            has_scratch ? splitk->o : nullptr,
            d_start_pos, start_pos_fallback, T, Hq, Hkv, kv_cap, sliding_window, gqa_splits);
        if (gqa_splits > 1) {
            if (T == 1 && gqa_splits <= kMgAttnRocmMaxSplits) {
                hipLaunchKernelGGL(
                    mg_attn_gated_splitk_merge_t1_fast_kernel,
                    dim3(Hq, 1), dim3(128), 0, stream,
                    splitk->m, splitk->l, splitk->o, gate, out, Hq, gqa_splits);
            } else {
                hipLaunchKernelGGL(
                    mg_attn_gated_splitk_merge_kernel,
                    dim3(Hq, T), dim3(128), 0, stream,
                    splitk->m, splitk->l, splitk->o, gate, out, T, Hq, gqa_splits);
            }
        }
        return;
    }
    if (T == 1 && has_scratch && muse_glimmer_use_gqa_splitk_attn(1, Hq, Hkv, HD)) {
        const int gqa_splits = muse_glimmer_gqa_splitk_num_splits(
            1, Hkv, start_pos_fallback, sliding_window, d_start_pos != nullptr, true, splitk->max_splits);
        const int g = Hq / Hkv;
        const int threads = 4 * ws;
        dim3 grid(Hkv, gqa_splits, 1);
        if (g == 16) {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(mg_attn_gated_gqa_splitk_kernel<4, false>),
                grid, dim3(threads), 0, stream,
                q, gate, k_cache, v_cache, nullptr, nullptr, out,
                splitk->m, splitk->l, splitk->o,
                d_start_pos, start_pos_fallback, 1, Hq, Hkv, kv_cap, sliding_window, gqa_splits);
        } else if (g == 8) {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(mg_attn_gated_gqa_splitk_kernel<2, false>),
                grid, dim3(threads), 0, stream,
                q, gate, k_cache, v_cache, nullptr, nullptr, out,
                splitk->m, splitk->l, splitk->o,
                d_start_pos, start_pos_fallback, 1, Hq, Hkv, kv_cap, sliding_window, gqa_splits);
        } else {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(mg_attn_gated_gqa_splitk_kernel<1, false>),
                grid, dim3(threads), 0, stream,
                q, gate, k_cache, v_cache, nullptr, nullptr, out,
                splitk->m, splitk->l, splitk->o,
                d_start_pos, start_pos_fallback, 1, Hq, Hkv, kv_cap, sliding_window, gqa_splits);
        }
        if (gqa_splits > 1) {
            hipLaunchKernelGGL(
                mg_attn_gated_splitk_merge_kernel,
                dim3(Hq, 1), dim3(128), 0, stream,
                splitk->m, splitk->l, splitk->o, gate, out, 1, Hq, gqa_splits);
        }
        return;
    }
    const int num_splits = (HD == 128)
        ? muse_glimmer_rocm_attn_num_splits(T, start_pos_fallback, sliding_window, d_start_pos != nullptr, has_scratch)
        : 1;
    if (num_splits > 1 && splitk->max_splits >= num_splits) {
        const int nwarps = (ws == 32) ? 4 : 2;
        const int threads = nwarps * ws;
        if (T == 1) {
            const size_t shmem = ((size_t)nwarps * 2u + (size_t)nwarps * 128u) * sizeof(float);
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(mg_attn_gated_splitk_part_kernel<1>),
                dim3(Hq, num_splits, 1), dim3(threads), shmem, stream,
                q, k_cache, v_cache, splitk->m, splitk->l, splitk->o,
                d_start_pos, start_pos_fallback, T, Hq, Hkv, kv_cap, sliding_window, num_splits);
        } else {
            const size_t shmem = (4u * (size_t)nwarps * 2u + 4u * (size_t)nwarps * 128u) * sizeof(float);
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(mg_attn_gated_splitk_part_kernel<4>),
                dim3(Hq, num_splits, (T + 3) / 4), dim3(threads), shmem, stream,
                q, k_cache, v_cache, splitk->m, splitk->l, splitk->o,
                d_start_pos, start_pos_fallback, T, Hq, Hkv, kv_cap, sliding_window, num_splits);
        }
        hipLaunchKernelGGL(
            mg_attn_gated_splitk_merge_kernel,
            dim3(Hq, T), dim3(128), 0, stream,
            splitk->m, splitk->l, splitk->o, gate, out, T, Hq, num_splits);
        return;
    }
    const int nwarps = (ws == 32) ? 4 : 2;
    const int threads = nwarps * ws;
    const size_t shmem = ((size_t)HD + (size_t)nwarps * 2u + (size_t)nwarps * (size_t)HD) * sizeof(float);
    dim3 grid(Hq, T);
    hipLaunchKernelGGL(
        mg_attn_gated_kernel, grid, dim3(threads), shmem, stream,
        q, gate, k_cache, v_cache, out, d_start_pos, start_pos_fallback,
        T, Hq, Hkv, HD, kv_cap, sliding_window);
}

void launch_mg_attn_gated_batch(
    const __hip_bfloat16* q,
    const __hip_bfloat16* gate,
    __hip_bfloat16* const* d_k_caches,
    __hip_bfloat16* const* d_v_caches,
    __hip_bfloat16* out,
    const int32_t* d_positions,
    int B,
    int Hq,
    int Hkv,
    int HD,
    int kv_cap,
    int sliding_window,
    hipStream_t stream,
    const MuseGlimmerAttnSplitkScratch* splitk,
    int common_prefix_len) {
    if (B <= 0) return;
    const int ws = mg_device_warp_size();
    const bool has_scratch = (splitk != nullptr && splitk->m != nullptr && splitk->l != nullptr && splitk->o != nullptr &&
                              splitk->max_T >= B && splitk->max_Hq >= Hq && splitk->max_splits >= 1);
    const bool is_gfx11 = mg_host_is_gfx11_wmma();
    if (has_scratch && splitk->max_splits >= 2 &&
        muse_glimmer_rocm_cascade_prefix_eligible(B, common_prefix_len, sliding_window, Hq, Hkv, HD, is_gfx11)) {
        const int aligned_prefix = common_prefix_len & ~15;
        int prefix_splits = (aligned_prefix >= 8192) ? 16 : ((aligned_prefix >= 2048) ? 8 : 4);
        if (prefix_splits > splitk->max_splits - 1) prefix_splits = splitk->max_splits - 1;
        if (prefix_splits < 1) prefix_splits = 1;
        const int total_splits = prefix_splits + 1;
        hipLaunchKernelGGL(
            mg_attn_gated_gqa_wmma_cascade_prefix_kernel,
            dim3(Hkv, prefix_splits, (B + 3) / 4), dim3(128), 0, stream,
            q, d_k_caches, d_v_caches,
            splitk->m, splitk->l, splitk->o,
            B, Hq, Hkv, kv_cap, aligned_prefix, prefix_splits, total_splits);
        hipLaunchKernelGGL(
            mg_attn_gated_gqa_wmma_splitk_batch_kernel,
            dim3(Hkv, 1, B), dim3(32), 0, stream,
            q, gate, d_k_caches, d_v_caches, out,
            splitk->m, splitk->l, splitk->o,
            d_positions, B, Hq, Hkv, kv_cap, 0, 1, aligned_prefix, prefix_splits, total_splits);
        hipLaunchKernelGGL(
            mg_attn_gated_splitk_merge_kernel,
            dim3(Hq, B), dim3(128), 0, stream,
            splitk->m, splitk->l, splitk->o, gate, out, B, Hq, total_splits);
        return;
    }
    const size_t total_slots = has_scratch ? ((size_t)splitk->max_T * (size_t)splitk->max_splits) : 0u;
    const size_t plan_slots = has_scratch ? wavefit_plan_o_slots(Hq, HD) : 0u;
    const bool can_wavefit = (has_scratch && B >= 2 && B <= kWaveFitMaxBatch &&
                              plan_slots > 0 && total_slots > plan_slots + (size_t)B);
    auto try_wavefit_setup = [&](WaveFitPlan*& d_plan_out, float*& partial_o_out, int& grid_splits_out) -> bool {
        if (!can_wavefit) return false;
        int cu_count = mg_device_cu_count();
        if (cu_count <= 0) cu_count = 40;
        const int usable_slots = (int)std::min<size_t>(total_slots - plan_slots, (size_t)kWaveFitMaxTotalSplits);
        const int wave_fill_budget = (sliding_window > 0) ? 2 : 4;
        const int grid_splits = wavefit_split_budget(cu_count, Hkv, B, usable_slots, wave_fill_budget);
        if (grid_splits <= B) return false;
        d_plan_out = reinterpret_cast<WaveFitPlan*>(splitk->o);
        partial_o_out = splitk->o + plan_slots * (size_t)Hq * (size_t)HD;
        grid_splits_out = grid_splits;
        hipLaunchKernelGGL(
            mg_wavefit_plan_batch_rocm_kernel,
            dim3(1), dim3(1), 0, stream,
            d_positions, B, sliding_window, cu_count, Hkv, usable_slots, wave_fill_budget, d_plan_out);
        return true;
    };
    if (has_scratch && muse_glimmer_rocm_use_gqa_wmma_batch_attn(B, Hq, Hkv, HD, is_gfx11)) {
        WaveFitPlan* d_plan = nullptr;
        float* partial_o = nullptr;
        int grid_splits = 0;
        if (try_wavefit_setup(d_plan, partial_o, grid_splits)) {
            hipLaunchKernelGGL(
                mg_attn_gated_gqa_wmma_splitk_batch_kernel,
                dim3(Hkv, grid_splits, 1), dim3(32), 0, stream,
                q, gate, d_k_caches, d_v_caches, out,
                splitk->m, splitk->l, partial_o,
                d_positions, B, Hq, Hkv, kv_cap, sliding_window, grid_splits, 0, -1, grid_splits, d_plan);
            hipLaunchKernelGGL(
                mg_attn_gated_splitk_merge_kernel,
                dim3(Hq, B), dim3(128), 0, stream,
                splitk->m, splitk->l, partial_o, gate, out, B, Hq, grid_splits, d_plan);
            return;
        }
        int gqa_splits = muse_glimmer_gqa_splitk_num_splits(
            B, Hkv, 0, sliding_window, true, true, splitk->max_splits);
        if (sliding_window > 0) {
            const int target_waves = 160;
            const int base = B * Hkv;
            int s = (target_waves + base - 1) / base;
            if (s > 8) s = 8;
            if (s > splitk->max_splits) s = splitk->max_splits;
            gqa_splits = (s < 1) ? 1 : s;
        }
        hipLaunchKernelGGL(
            mg_attn_gated_gqa_wmma_splitk_batch_kernel,
            dim3(Hkv, gqa_splits, B), dim3(32), 0, stream,
            q, gate, d_k_caches, d_v_caches, out,
            splitk->m, splitk->l, splitk->o,
            d_positions, B, Hq, Hkv, kv_cap, sliding_window, gqa_splits, 0, -1, gqa_splits, nullptr);
        if (gqa_splits > 1) {
            hipLaunchKernelGGL(
                mg_attn_gated_splitk_merge_kernel,
                dim3(Hq, B), dim3(128), 0, stream,
                splitk->m, splitk->l, splitk->o, gate, out, B, Hq, gqa_splits, nullptr);
        }
        return;
    }
    if (has_scratch && muse_glimmer_rocm_use_gqa_cdna_batch_attn(B, Hq, Hkv, HD, mg_host_is_cdna_mfma())) {
        WaveFitPlan* d_plan = nullptr;
        float* partial_o = nullptr;
        int grid_splits = 0;
        if (try_wavefit_setup(d_plan, partial_o, grid_splits)) {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(mg_attn_gated_gqa_mfma_splitk_cdna_kernel<true>),
                dim3(Hkv, grid_splits, 1), dim3(64), 0, stream,
                q, gate, nullptr, nullptr, d_k_caches, d_v_caches, out,
                splitk->m, splitk->l, partial_o,
                d_positions, 0, B, Hq, Hkv, kv_cap, sliding_window, grid_splits, d_plan);
            hipLaunchKernelGGL(
                mg_attn_gated_splitk_merge_kernel,
                dim3(Hq, B), dim3(128), 0, stream,
                splitk->m, splitk->l, partial_o, gate, out, B, Hq, grid_splits, d_plan);
            return;
        }
        const int gqa_splits = muse_glimmer_gqa_splitk_num_splits(
            B, Hkv, 0, sliding_window, true, true, splitk->max_splits, true, mg_device_cu_count());
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(mg_attn_gated_gqa_mfma_splitk_cdna_kernel<true>),
            dim3(Hkv, gqa_splits, B), dim3(64), 0, stream,
            q, gate, nullptr, nullptr, d_k_caches, d_v_caches, out,
            splitk->m, splitk->l, splitk->o,
            d_positions, 0, B, Hq, Hkv, kv_cap, sliding_window, gqa_splits, nullptr);
        if (gqa_splits > 1) {
            hipLaunchKernelGGL(
                mg_attn_gated_splitk_merge_kernel,
                dim3(Hq, B), dim3(128), 0, stream,
                splitk->m, splitk->l, splitk->o, gate, out, B, Hq, gqa_splits, nullptr);
        }
        return;
    }
    if (has_scratch && muse_glimmer_use_gqa_splitk_attn(B, Hq, Hkv, HD)) {
        WaveFitPlan* d_plan = nullptr;
        float* partial_o = nullptr;
        int grid_splits = 0;
        if (try_wavefit_setup(d_plan, partial_o, grid_splits)) {
            const int g = Hq / Hkv;
            const int threads = 4 * ws;
            dim3 grid(Hkv, grid_splits, 1);
            if (g == 16) {
                hipLaunchKernelGGL(
                    HIP_KERNEL_NAME(mg_attn_gated_gqa_splitk_kernel<4, true>),
                    grid, dim3(threads), 0, stream,
                    q, gate, nullptr, nullptr, d_k_caches, d_v_caches, out,
                    splitk->m, splitk->l, partial_o,
                    d_positions, 0, B, Hq, Hkv, kv_cap, sliding_window, grid_splits, d_plan);
            } else if (g == 8) {
                hipLaunchKernelGGL(
                    HIP_KERNEL_NAME(mg_attn_gated_gqa_splitk_kernel<2, true>),
                    grid, dim3(threads), 0, stream,
                    q, gate, nullptr, nullptr, d_k_caches, d_v_caches, out,
                    splitk->m, splitk->l, partial_o,
                    d_positions, 0, B, Hq, Hkv, kv_cap, sliding_window, grid_splits, d_plan);
            } else {
                hipLaunchKernelGGL(
                    HIP_KERNEL_NAME(mg_attn_gated_gqa_splitk_kernel<1, true>),
                    grid, dim3(threads), 0, stream,
                    q, gate, nullptr, nullptr, d_k_caches, d_v_caches, out,
                    splitk->m, splitk->l, partial_o,
                    d_positions, 0, B, Hq, Hkv, kv_cap, sliding_window, grid_splits, d_plan);
            }
            hipLaunchKernelGGL(
                mg_attn_gated_splitk_merge_kernel,
                dim3(Hq, B), dim3(128), 0, stream,
                splitk->m, splitk->l, partial_o, gate, out, B, Hq, grid_splits, d_plan);
            return;
        }
        const int gqa_splits = muse_glimmer_gqa_splitk_num_splits(
            B, Hkv, 0, sliding_window, true, true, splitk->max_splits);
        const int g = Hq / Hkv;
        const int threads = 4 * ws;
        dim3 grid(Hkv, gqa_splits, B);
        if (g == 16) {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(mg_attn_gated_gqa_splitk_kernel<4, true>),
                grid, dim3(threads), 0, stream,
                q, gate, nullptr, nullptr, d_k_caches, d_v_caches, out,
                splitk->m, splitk->l, splitk->o,
                d_positions, 0, B, Hq, Hkv, kv_cap, sliding_window, gqa_splits);
        } else if (g == 8) {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(mg_attn_gated_gqa_splitk_kernel<2, true>),
                grid, dim3(threads), 0, stream,
                q, gate, nullptr, nullptr, d_k_caches, d_v_caches, out,
                splitk->m, splitk->l, splitk->o,
                d_positions, 0, B, Hq, Hkv, kv_cap, sliding_window, gqa_splits);
        } else {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(mg_attn_gated_gqa_splitk_kernel<1, true>),
                grid, dim3(threads), 0, stream,
                q, gate, nullptr, nullptr, d_k_caches, d_v_caches, out,
                splitk->m, splitk->l, splitk->o,
                d_positions, 0, B, Hq, Hkv, kv_cap, sliding_window, gqa_splits);
        }
        if (gqa_splits > 1) {
            hipLaunchKernelGGL(
                mg_attn_gated_splitk_merge_kernel,
                dim3(Hq, B), dim3(128), 0, stream,
                splitk->m, splitk->l, splitk->o, gate, out, B, Hq, gqa_splits);
        }
        return;
    }
    const int nwarps = (ws == 32) ? 4 : 2;
    const int threads = nwarps * ws;
    const size_t shmem = ((size_t)HD + (size_t)nwarps * 2u + (size_t)nwarps * (size_t)HD) * sizeof(float);
    dim3 grid(Hq, B);
    hipLaunchKernelGGL(
        mg_attn_gated_batch_kernel, grid, dim3(threads), shmem, stream,
        q, gate, d_k_caches, d_v_caches, out, d_positions,
        B, Hq, Hkv, HD, kv_cap, sliding_window);
}

void launch_mg_pinforge_compute_mu_k(
    const __hip_bfloat16* k_in,
    uint16_t* mu_k_f16,
    int T,
    int Hkv,
    int HD,
    float eps,
    hipStream_t stream) {
    if (T <= 0 || Hkv <= 0 || HD != 128) return;
    hipLaunchKernelGGL(
        mg_pinforge_compute_mu_k_kernel, dim3(Hkv), dim3(32), 0, stream,
        k_in, mu_k_f16, T, Hkv, eps);
}

void launch_mg_pinforge_refresh_k_from_bf16(
    const __hip_bfloat16* k_bf16_normed,
    uint16_t* mu_k_f16,
    uint8_t* k_cache_i2,
    uint16_t* k_scale_i2,
    int prefix_len,
    int Hkv,
    int HD,
    int kv_cap,
    hipStream_t stream) {
    if (prefix_len <= 0 || Hkv <= 0 || HD != 128 || kv_cap <= 0) return;
    hipLaunchKernelGGL(
        mg_pinforge_compute_mu_k_normed_kernel, dim3(Hkv), dim3(32), 0, stream,
        k_bf16_normed, mu_k_f16, prefix_len, Hkv);
    hipLaunchKernelGGL(
        mg_pinforge_reencode_k_from_bf16_kernel, dim3(Hkv, prefix_len), dim3(32), 0, stream,
        k_bf16_normed, mu_k_f16, k_cache_i2, k_scale_i2, prefix_len, Hkv, kv_cap);
}

void launch_mg_qk_norm_pinforge_kv_write(
    __hip_bfloat16* q,
    const __hip_bfloat16* k_in,
    const __hip_bfloat16* v_in,
    const uint16_t* mu_k_f16,
    uint8_t* k_cache_i2,
    uint8_t* v_cache_i2,
    uint16_t* k_scale_i2,
    uint16_t* v_scale_i2,
    const int32_t* d_start_pos,
    int start_pos_fallback,
    int T,
    int Hq,
    int Hkv,
    int HD,
    int kv_cap,
    float eps,
    float qk_scale_factor,
    hipStream_t stream) {
    if (T <= 0 || HD != 128) return;
    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(mg_qk_norm_pinforge_kv_write_kernel<false>),
        dim3(Hq + Hkv, T), dim3(32), 0, stream,
        q, k_in, v_in, mu_k_f16, k_cache_i2, v_cache_i2, k_scale_i2, v_scale_i2,
        nullptr, nullptr, nullptr, nullptr, nullptr,
        d_start_pos, start_pos_fallback, T, Hq, Hkv, kv_cap, eps, qk_scale_factor);
}

void launch_mg_qk_norm_pinforge_kv_write_batch(
    __hip_bfloat16* q,
    const __hip_bfloat16* k_in,
    const __hip_bfloat16* v_in,
    uint16_t* const* d_mu_k_ptrs,
    uint8_t* const* d_k_i2_ptrs,
    uint8_t* const* d_v_i2_ptrs,
    uint16_t* const* d_k_sc_ptrs,
    uint16_t* const* d_v_sc_ptrs,
    const int32_t* d_positions,
    int B,
    int Hq,
    int Hkv,
    int HD,
    int kv_cap,
    float eps,
    float qk_scale_factor,
    hipStream_t stream) {
    if (B <= 0 || HD != 128) return;
    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(mg_qk_norm_pinforge_kv_write_kernel<true>),
        dim3(Hq + Hkv, B), dim3(32), 0, stream,
        q, k_in, v_in, nullptr, nullptr, nullptr, nullptr, nullptr,
        d_mu_k_ptrs, d_k_i2_ptrs, d_v_i2_ptrs, d_k_sc_ptrs, d_v_sc_ptrs,
        d_positions, 0, B, Hq, Hkv, kv_cap, eps, qk_scale_factor);
}

void launch_mg_pinforge_attn_gated(
    const __hip_bfloat16* q,
    const __hip_bfloat16* gate,
    const uint16_t* mu_k_f16,
    const uint8_t* k_cache_i2,
    const uint8_t* v_cache_i2,
    const uint16_t* k_scale_i2,
    const uint16_t* v_scale_i2,
    __hip_bfloat16* out,
    const int32_t* d_start_pos,
    int start_pos_fallback,
    int T,
    int Hq,
    int Hkv,
    int HD,
    int kv_cap,
    hipStream_t stream,
    const MuseGlimmerAttnSplitkScratch* splitk) {
    if (T <= 0 || HD != 128 || Hkv <= 0 || Hq <= 0 || (Hq % Hkv) != 0) return;
    if (T >= 16 && !d_start_pos && (!splitk || T > kMgAttnSplitkMaxT) && mg_host_is_cdna_mfma()) {
        hipLaunchKernelGGL(
            mg_pinforge_attn_prefill_mfma_cdna_kernel,
            dim3(Hq, (T + 63) / 64), dim3(256), 0, stream,
            q, gate, mu_k_f16, k_cache_i2, v_cache_i2, k_scale_i2, v_scale_i2,
            out, start_pos_fallback, T, Hq, Hkv, kv_cap);
        return;
    }
    const int g = Hq / Hkv;
    const bool has_scratch = (splitk != nullptr && splitk->m != nullptr && splitk->l != nullptr && splitk->o != nullptr &&
                              splitk->max_T >= T && splitk->max_Hq >= Hq && splitk->max_splits >= 1);
    if (g == 16 && mg_host_is_cdna_mfma()) {
        int num_splits = 1;
        if (has_scratch) {
            if (T == 1) {
                num_splits = muse_glimmer_rocm_t1_gqa_attn_num_splits(
                    Hkv, start_pos_fallback, 0, d_start_pos != nullptr, true,
                    splitk->max_splits, mg_device_cu_count());
            } else {
                num_splits = muse_glimmer_rocm_gqa_attn_num_splits(
                    T, start_pos_fallback, 0, d_start_pos != nullptr, true,
                    splitk->max_splits);
            }
        }
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(mg_pinforge_attn_gqa_mfma_splitk_cdna_kernel<false>),
            dim3(Hkv, num_splits, T), dim3(64), 0, stream,
            q, gate, mu_k_f16, k_cache_i2, v_cache_i2, k_scale_i2, v_scale_i2,
            nullptr, nullptr, nullptr, nullptr, nullptr,
            out, has_scratch ? splitk->m : nullptr, has_scratch ? splitk->l : nullptr, has_scratch ? splitk->o : nullptr,
            d_start_pos, start_pos_fallback, T, Hq, Hkv, kv_cap, num_splits);
        if (num_splits > 1) {
            hipLaunchKernelGGL(
                mg_pinforge_attn_splitk_merge_cdna_kernel,
                dim3(Hq, T), dim3(64), 0, stream,
                splitk->m, splitk->l, splitk->o, gate, out, T, Hq, num_splits);
        }
        return;
    }
    const int num_splits = has_scratch
        ? muse_glimmer_gqa_splitk_num_splits(T, Hkv, start_pos_fallback + T - 1, 0, d_start_pos != nullptr, true, splitk->max_splits)
        : 1;
    const dim3 grid(Hkv, num_splits, T);
    if (g == 16 && mg_host_is_gfx11_wmma()) {
        if (num_splits == 1) {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(mg_pinforge_attn_wmma_splitk_kernel<false, true>),
                grid, dim3(32), 0, stream,
                q, gate, mu_k_f16, k_cache_i2, v_cache_i2, k_scale_i2, v_scale_i2,
                nullptr, nullptr, nullptr, nullptr, nullptr,
                out, has_scratch ? splitk->m : nullptr, has_scratch ? splitk->l : nullptr, has_scratch ? splitk->o : nullptr,
                d_start_pos, start_pos_fallback, T, Hq, Hkv, kv_cap, num_splits);
        } else {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(mg_pinforge_attn_wmma_splitk_kernel<false, false>),
                grid, dim3(32), 0, stream,
                q, gate, mu_k_f16, k_cache_i2, v_cache_i2, k_scale_i2, v_scale_i2,
                nullptr, nullptr, nullptr, nullptr, nullptr,
                out, has_scratch ? splitk->m : nullptr, has_scratch ? splitk->l : nullptr, has_scratch ? splitk->o : nullptr,
                d_start_pos, start_pos_fallback, T, Hq, Hkv, kv_cap, num_splits);
        }
    } else if (g == 16) {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(mg_pinforge_attn_nolu_splitk_kernel<4, false>),
            grid, dim3(128), 0, stream,
            q, gate, mu_k_f16, k_cache_i2, v_cache_i2, k_scale_i2, v_scale_i2,
            nullptr, nullptr, nullptr, nullptr, nullptr,
            out, has_scratch ? splitk->m : nullptr, has_scratch ? splitk->l : nullptr, has_scratch ? splitk->o : nullptr,
            d_start_pos, start_pos_fallback, T, Hq, Hkv, kv_cap, num_splits);
    } else if (g == 8) {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(mg_pinforge_attn_nolu_splitk_kernel<2, false>),
            grid, dim3(128), 0, stream,
            q, gate, mu_k_f16, k_cache_i2, v_cache_i2, k_scale_i2, v_scale_i2,
            nullptr, nullptr, nullptr, nullptr, nullptr,
            out, has_scratch ? splitk->m : nullptr, has_scratch ? splitk->l : nullptr, has_scratch ? splitk->o : nullptr,
            d_start_pos, start_pos_fallback, T, Hq, Hkv, kv_cap, num_splits);
    } else {
        const int nwarps = (g < 4) ? g : 4;
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(mg_pinforge_attn_nolu_splitk_kernel<1, false>),
            grid, dim3(nwarps * 32), 0, stream,
            q, gate, mu_k_f16, k_cache_i2, v_cache_i2, k_scale_i2, v_scale_i2,
            nullptr, nullptr, nullptr, nullptr, nullptr,
            out, has_scratch ? splitk->m : nullptr, has_scratch ? splitk->l : nullptr, has_scratch ? splitk->o : nullptr,
            d_start_pos, start_pos_fallback, T, Hq, Hkv, kv_cap, num_splits);
    }
    if (num_splits > 1) {
        hipLaunchKernelGGL(
            mg_pinforge_attn_splitk_merge_kernel,
            dim3(Hq, T), dim3(32), 0, stream,
            splitk->m, splitk->l, splitk->o, gate, out, T, Hq, num_splits);
    }
}

void launch_mg_pinforge_attn_gated_batch(
    const __hip_bfloat16* q,
    const __hip_bfloat16* gate,
    uint16_t* const* d_mu_k_ptrs,
    uint8_t* const* d_k_i2_ptrs,
    uint8_t* const* d_v_i2_ptrs,
    uint16_t* const* d_k_sc_ptrs,
    uint16_t* const* d_v_sc_ptrs,
    __hip_bfloat16* out,
    const int32_t* d_positions,
    int B,
    int Hq,
    int Hkv,
    int HD,
    int kv_cap,
    hipStream_t stream,
    const MuseGlimmerAttnSplitkScratch* splitk) {
    if (B <= 0 || HD != 128 || Hkv <= 0 || Hq <= 0 || (Hq % Hkv) != 0) return;
    const int g = Hq / Hkv;
    const bool has_scratch = (splitk != nullptr && splitk->m != nullptr && splitk->l != nullptr && splitk->o != nullptr &&
                              splitk->max_T >= B && splitk->max_Hq >= Hq && splitk->max_splits >= 1);
    if (g == 16 && mg_host_is_cdna_mfma()) {
        const int num_splits = has_scratch
            ? muse_glimmer_gqa_splitk_num_splits(B, Hkv, 0, 0, true, true, splitk->max_splits, true, mg_device_cu_count())
            : 1;
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(mg_pinforge_attn_gqa_mfma_splitk_cdna_kernel<true>),
            dim3(Hkv, num_splits, B), dim3(64), 0, stream,
            q, gate, nullptr, nullptr, nullptr, nullptr, nullptr,
            d_mu_k_ptrs, d_k_i2_ptrs, d_v_i2_ptrs, d_k_sc_ptrs, d_v_sc_ptrs,
            out, has_scratch ? splitk->m : nullptr, has_scratch ? splitk->l : nullptr, has_scratch ? splitk->o : nullptr,
            d_positions, 0, B, Hq, Hkv, kv_cap, num_splits);
        if (num_splits > 1) {
            hipLaunchKernelGGL(
                mg_pinforge_attn_splitk_merge_cdna_kernel,
                dim3(Hq, B), dim3(64), 0, stream,
                splitk->m, splitk->l, splitk->o, gate, out, B, Hq, num_splits);
        }
        return;
    }
    const int num_splits = has_scratch
        ? muse_glimmer_gqa_splitk_num_splits(B, Hkv, 0, 0, true, true, splitk->max_splits)
        : 1;
    const dim3 grid(Hkv, num_splits, B);
    if (g == 16 && mg_host_is_gfx11_wmma()) {
        if (num_splits == 1) {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(mg_pinforge_attn_wmma_splitk_kernel<true, true>),
                grid, dim3(32), 0, stream,
                q, gate, nullptr, nullptr, nullptr, nullptr, nullptr,
                d_mu_k_ptrs, d_k_i2_ptrs, d_v_i2_ptrs, d_k_sc_ptrs, d_v_sc_ptrs,
                out, has_scratch ? splitk->m : nullptr, has_scratch ? splitk->l : nullptr, has_scratch ? splitk->o : nullptr,
                d_positions, 0, B, Hq, Hkv, kv_cap, num_splits);
        } else {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(mg_pinforge_attn_wmma_splitk_kernel<true, false>),
                grid, dim3(32), 0, stream,
                q, gate, nullptr, nullptr, nullptr, nullptr, nullptr,
                d_mu_k_ptrs, d_k_i2_ptrs, d_v_i2_ptrs, d_k_sc_ptrs, d_v_sc_ptrs,
                out, has_scratch ? splitk->m : nullptr, has_scratch ? splitk->l : nullptr, has_scratch ? splitk->o : nullptr,
                d_positions, 0, B, Hq, Hkv, kv_cap, num_splits);
        }
    } else if (g == 16) {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(mg_pinforge_attn_nolu_splitk_kernel<4, true>),
            grid, dim3(128), 0, stream,
            q, gate, nullptr, nullptr, nullptr, nullptr, nullptr,
            d_mu_k_ptrs, d_k_i2_ptrs, d_v_i2_ptrs, d_k_sc_ptrs, d_v_sc_ptrs,
            out, has_scratch ? splitk->m : nullptr, has_scratch ? splitk->l : nullptr, has_scratch ? splitk->o : nullptr,
            d_positions, 0, B, Hq, Hkv, kv_cap, num_splits);
    } else if (g == 8) {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(mg_pinforge_attn_nolu_splitk_kernel<2, true>),
            grid, dim3(128), 0, stream,
            q, gate, nullptr, nullptr, nullptr, nullptr, nullptr,
            d_mu_k_ptrs, d_k_i2_ptrs, d_v_i2_ptrs, d_k_sc_ptrs, d_v_sc_ptrs,
            out, has_scratch ? splitk->m : nullptr, has_scratch ? splitk->l : nullptr, has_scratch ? splitk->o : nullptr,
            d_positions, 0, B, Hq, Hkv, kv_cap, num_splits);
    } else {
        const int nwarps = (g < 4) ? g : 4;
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(mg_pinforge_attn_nolu_splitk_kernel<1, true>),
            grid, dim3(nwarps * 32), 0, stream,
            q, gate, nullptr, nullptr, nullptr, nullptr, nullptr,
            d_mu_k_ptrs, d_k_i2_ptrs, d_v_i2_ptrs, d_k_sc_ptrs, d_v_sc_ptrs,
            out, has_scratch ? splitk->m : nullptr, has_scratch ? splitk->l : nullptr, has_scratch ? splitk->o : nullptr,
            d_positions, 0, B, Hq, Hkv, kv_cap, num_splits);
    }
    if (num_splits > 1) {
        hipLaunchKernelGGL(
            mg_pinforge_attn_splitk_merge_kernel,
            dim3(Hq, B), dim3(32), 0, stream,
            splitk->m, splitk->l, splitk->o, gate, out, B, Hq, num_splits);
    }
}

void launch_mg_nvfp4_lm_head_softcap(
    const __hip_bfloat16* x,
    const uint8_t* w_fp4,
    const uint8_t* w_sc,
    float global_scale,
    float output_multiplier,
    float softcap,
    float* logits_out,
    int M,
    int V,
    int K,
    hipStream_t stream) {
    if (M <= 0 || V <= 0 || K <= 0) return;
    const int ws = mg_device_warp_size();
    const int warps_per_block = 4;
    if (M == 1) {
        const int rows_per_block = mg_host_is_gfx942() ? warps_per_block : (warps_per_block * 2);
        hipLaunchKernelGGL(
            mg_nvfp4_lm_head_softcap_t1_nr2_kernel, dim3((V + rows_per_block - 1) / rows_per_block),
            dim3(warps_per_block * ws), 0, stream,
            x, w_fp4, w_sc, global_scale, output_multiplier, softcap, logits_out, V, K);
        return;
    }
    if (muse_glimmer_rocm_use_cdna_mfma_nvfp4(M, V, K, mg_host_is_gfx950() || (mg_host_is_cdna_mfma() && M > 16))) {
        if (M <= 16) {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(mg_nvfp4_lm_head_softcap_gfx950_mfma32_kernel<1>),
                dim3((V + 63) / 64), dim3(256), 0, stream,
                x, w_fp4, w_sc, global_scale, output_multiplier, softcap, logits_out, M, V, K);
        } else if (M <= 32) {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(mg_nvfp4_lm_head_softcap_gfx950_mfma32_kernel<2>),
                dim3((V + 63) / 64), dim3(256), 0, stream,
                x, w_fp4, w_sc, global_scale, output_multiplier, softcap, logits_out, M, V, K);
        } else {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(mg_nvfp4_lm_head_softcap_gfx950_mfma32_kernel<4>),
                dim3((V + 63) / 64), dim3(256), 0, stream,
                x, w_fp4, w_sc, global_scale, output_multiplier, softcap, logits_out, M, V, K);
        }
        return;
    }
    if (muse_glimmer_rocm_use_wmma_nvfp4(M, V, K, mg_host_is_cdna_mfma())) {
        hipLaunchKernelGGL(
            mg_nvfp4_lm_head_softcap_mfma_cdna_kernel, dim3((V + 63) / 64), dim3(256), 0, stream,
            x, w_fp4, w_sc, global_scale, output_multiplier, softcap, logits_out, M, V, K);
        return;
    }
    if (muse_glimmer_rocm_use_wmma_nvfp4(M, V, K, mg_host_is_gfx11_wmma())) {
        hipLaunchKernelGGL(
            mg_nvfp4_lm_head_softcap_wmma_gfx11_kernel, dim3((V + 63) / 64), dim3(128), 0, stream,
            x, w_fp4, w_sc, global_scale, output_multiplier, softcap, logits_out, M, V, K);
        return;
    }
    const dim3 grid((V + warps_per_block - 1) / warps_per_block);
    const dim3 block(warps_per_block * ws);
    switch (M) {
        case 2: hipLaunchKernelGGL(HIP_KERNEL_NAME(mg_nvfp4_lm_head_softcap_multi_m_kernel<2>), grid, block, 0, stream, x, w_fp4, w_sc, global_scale, output_multiplier, softcap, logits_out, V, K); return;
        case 3: hipLaunchKernelGGL(HIP_KERNEL_NAME(mg_nvfp4_lm_head_softcap_multi_m_kernel<3>), grid, block, 0, stream, x, w_fp4, w_sc, global_scale, output_multiplier, softcap, logits_out, V, K); return;
        case 4: hipLaunchKernelGGL(HIP_KERNEL_NAME(mg_nvfp4_lm_head_softcap_multi_m_kernel<4>), grid, block, 0, stream, x, w_fp4, w_sc, global_scale, output_multiplier, softcap, logits_out, V, K); return;
        case 5: hipLaunchKernelGGL(HIP_KERNEL_NAME(mg_nvfp4_lm_head_softcap_multi_m_kernel<5>), grid, block, 0, stream, x, w_fp4, w_sc, global_scale, output_multiplier, softcap, logits_out, V, K); return;
        case 6: hipLaunchKernelGGL(HIP_KERNEL_NAME(mg_nvfp4_lm_head_softcap_multi_m_kernel<6>), grid, block, 0, stream, x, w_fp4, w_sc, global_scale, output_multiplier, softcap, logits_out, V, K); return;
        case 7: hipLaunchKernelGGL(HIP_KERNEL_NAME(mg_nvfp4_lm_head_softcap_multi_m_kernel<7>), grid, block, 0, stream, x, w_fp4, w_sc, global_scale, output_multiplier, softcap, logits_out, V, K); return;
        case 8: hipLaunchKernelGGL(HIP_KERNEL_NAME(mg_nvfp4_lm_head_softcap_multi_m_kernel<8>), grid, block, 0, stream, x, w_fp4, w_sc, global_scale, output_multiplier, softcap, logits_out, V, K); return;
        default: break;
    }
    if (M <= 16) {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(mg_nvfp4_lm_head_softcap_multi_m_rt_kernel<16>), grid, block, 0, stream, x, w_fp4, w_sc, global_scale, output_multiplier, softcap, logits_out, M, V, K);
        return;
    }
    for (int off = 0; off < M; off += 16) {
        const int bm = (off + 16 <= M) ? 16 : (M - off);
        launch_mg_nvfp4_lm_head_softcap(
            x + (size_t)off * (size_t)K, w_fp4, w_sc, global_scale, output_multiplier, softcap,
            logits_out + (size_t)off * (size_t)V, bm, V, K, stream);
    }
}

void launch_mg_dequant_nvfp4_to_bf16(
    const uint8_t* w_fp4,
    const uint8_t* w_sc,
    float global_scale,
    __hip_bfloat16* dst_bf16,
    int N,
    int K,
    hipStream_t stream) {
    if (!w_fp4 || !w_sc || !dst_bf16 || N <= 0 || K <= 0 || (K & 31) != 0) return;
    const int64_t total_u32 = (int64_t)N * (int64_t)(K >> 3);
    const int64_t work_items = mg_host_is_cdna_mfma() ? (total_u32 >> 1) : total_u32;
    const int threads = 256;
    const int blocks = (int)((work_items + threads - 1) / threads);
    hipLaunchKernelGGL(
        mg_dequant_nvfp4_to_bf16_kernel, dim3(blocks), dim3(threads), 0, stream,
        w_fp4, w_sc, global_scale, dst_bf16, total_u32);
}

void launch_mg_dequant_nvfp4_qkvg_to_bf16(
    const uint8_t* w_fp4,
    const uint8_t* w_sc,
    int Nq, float gsq,
    int Nk, float gsk,
    int Nv, float gsv,
    int Ng, float gsg,
    __hip_bfloat16* dst_bf16,
    int K,
    hipStream_t stream) {
    const int total_N = Nq + Nk + Nv + Ng;
    if (!w_fp4 || !w_sc || !dst_bf16 || total_N <= 0 || K <= 0 || (K & 31) != 0) return;
    const int64_t row_u32 = (int64_t)(K >> 3);
    const int64_t u32_q = (int64_t)Nq * row_u32;
    const int64_t u32_qk = (int64_t)(Nq + Nk) * row_u32;
    const int64_t u32_qkv = (int64_t)(Nq + Nk + Nv) * row_u32;
    const int64_t total_u32 = (int64_t)total_N * row_u32;
    const int64_t work_items = mg_host_is_cdna_mfma() ? (total_u32 >> 1) : total_u32;
    const int threads = 256;
    const int blocks = (int)((work_items + threads - 1) / threads);
    hipLaunchKernelGGL(
        mg_dequant_nvfp4_qkvg_to_bf16_kernel, dim3(blocks), dim3(threads), 0, stream,
        w_fp4, w_sc, u32_q, gsq, u32_qk, gsk, u32_qkv, gsv, gsg, dst_bf16, total_u32);
}

void launch_mg_dequant_nvfp4_pair_to_bf16(
    const uint8_t* w_fp4,
    const uint8_t* w_sc,
    int Na, float gsa,
    int Nb, float gsb,
    __hip_bfloat16* dst_bf16,
    int K,
    hipStream_t stream) {
    const int total_N = Na + Nb;
    if (!w_fp4 || !w_sc || !dst_bf16 || total_N <= 0 || K <= 0 || (K & 31) != 0) return;
    const int64_t row_u32 = (int64_t)(K >> 3);
    const int64_t u32_a = (int64_t)Na * row_u32;
    const int64_t total_u32 = (int64_t)total_N * row_u32;
    const int64_t work_items = mg_host_is_cdna_mfma() ? (total_u32 >> 1) : total_u32;
    const int threads = 256;
    const int blocks = (int)((work_items + threads - 1) / threads);
    hipLaunchKernelGGL(
        mg_dequant_nvfp4_pair_to_bf16_kernel, dim3(blocks), dim3(threads), 0, stream,
        w_fp4, w_sc, u32_a, gsa, gsb, dst_bf16, total_u32);
}

void launch_mg_argmax_f32(
    const float* logits,
    int B,
    int V,
    int32_t* d_out_ids,
    hipStream_t stream) {
    if (B <= 0 || V <= 0) return;
    hipLaunchKernelGGL(
        mg_argmax_f32_kernel, dim3(B), dim3(256), 0, stream,
        logits, B, V, d_out_ids);
}

void launch_mg_add_inplace(
    __hip_bfloat16* dst,
    const __hip_bfloat16* src,
    int n,
    hipStream_t stream) {
    if (n <= 0) return;
    hipLaunchKernelGGL(
        mg_add_inplace_kernel, dim3((n + 255) / 256), dim3(256), 0, stream,
        dst, src, n);
}

__global__ void mg_kvqsa_q_norm_kernel(
    __hip_bfloat16* __restrict__ q_idx,
    const __hip_bfloat16* __restrict__ q_norm_w,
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
    __shared__ float sh[128];
    sh[d] = v * v;
    __syncthreads();
    for (int s = 64; s > 0; s >>= 1) {
        if (d < s && d + s < idx_dim) sh[d] += sh[d + s];
        __syncthreads();
    }
    const float inv = rsqrtf(sh[0] / static_cast<float>(idx_dim) + eps);
    q_idx[base + d] = __float2bfloat16(v * inv * __bfloat162float(q_norm_w[d]));
}

__global__ void mg_kvqsa_k_compress_kernel(
    const __hip_bfloat16* __restrict__ k_raw,
    const __hip_bfloat16* __restrict__ k_norm_w,
    __hip_bfloat16* __restrict__ k_tail,
    __hip_bfloat16* __restrict__ blk_cache,
    __hip_bfloat16* __restrict__ tail_snaps,
    int T,
    int start_pos,
    int idx_dim,
    int compress_ratio,
    int max_blocks,
    float eps,
    int save_snaps) {
    const int d = threadIdx.x;
    if (d >= idx_dim) return;
    __shared__ float sh[128];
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
            sh[d] = mean_v * mean_v;
            __syncthreads();
            for (int s = 64; s > 0; s >>= 1) {
                if (d < s && d + s < idx_dim) sh[d] += sh[d + s];
                __syncthreads();
            }
            const float inv = rsqrtf(sh[0] / static_cast<float>(idx_dim) + eps);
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
    const __hip_bfloat16* __restrict__ q_idx,
    const __hip_bfloat16* __restrict__ blk_cache,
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
    const __hip_bfloat16* bk = blk_cache + static_cast<size_t>(b) * static_cast<size_t>(idx_dim);
    float total = 0.0f;
    for (int h = 0; h < idx_heads; ++h) {
        const __hip_bfloat16* qh = q_idx + (static_cast<size_t>(t) * static_cast<size_t>(idx_heads) + h) *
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
    const __hip_bfloat16* __restrict__ q,
    const __hip_bfloat16* __restrict__ gate,
    const __hip_bfloat16* __restrict__ k_cache,
    const __hip_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ sel_blocks,
    __hip_bfloat16* __restrict__ out,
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
    const float qv = __bfloat162float(q[q_off + tid]) * scale;
    __shared__ float s_dot[128];

    float m_w = -FLT_MAX;
    float l_w = 0.0f;
    float o_v = 0.0f;

    for (int bi = 0; bi < total_blocks; ++bi) {
        int32_t blk_i = own;
        if (bi < eff_sel) blk_i = row_sel[bi];
        else if (bi < eff_sel + eff_pin) blk_i = pin0 + (bi - eff_sel);
        if (blk_i < 0) continue;
        const int tok0 = blk_i * compress_ratio;
        const int tok_end = ((pos + 1) < (tok0 + compress_ratio)) ? (pos + 1) : (tok0 + compress_ratio);
        for (int k = tok0; k < tok_end; ++k) {
            const size_t off = (static_cast<size_t>(k) * static_cast<size_t>(Hkv) + kv_head) *
                               static_cast<size_t>(HD);
            s_dot[tid] = qv * __bfloat162float(k_cache[off + tid]);
            __syncthreads();
            for (int s = 64; s > 0; s >>= 1) {
                if (tid < s) s_dot[tid] += s_dot[tid + s];
                __syncthreads();
            }
            const float dot = s_dot[0];
            const float m_new = fmaxf(m_w, dot);
            const float alpha = (m_w > -1e30f) ? expf(m_w - m_new) : 0.0f;
            const float pv = expf(dot - m_new);
            l_w = l_w * alpha + pv;
            o_v = o_v * alpha + pv * __bfloat162float(v_cache[off + tid]);
            m_w = m_new;
            __syncthreads();
        }
    }

    const float inv_l = (l_w > 0.0f) ? (1.0f / l_w) : 0.0f;
    const float gv = __bfloat162float(gate[q_off + tid]);
    const float sig = 1.0f / (1.0f + expf(-gv));
    out[q_off + tid] = __float2bfloat16((o_v * inv_l) * sig);
}

void launch_mg_kvqsa_q_norm(
    __hip_bfloat16* q_idx,
    const __hip_bfloat16* q_norm_w,
    int T,
    int idx_heads,
    int idx_dim,
    float eps,
    hipStream_t stream) {
    if (T <= 0 || idx_heads <= 0 || idx_dim <= 0) return;
    hipLaunchKernelGGL(
        mg_kvqsa_q_norm_kernel, dim3(T, idx_heads), dim3(idx_dim), 0, stream,
        q_idx, q_norm_w, T, idx_heads, idx_dim, eps);
}

void launch_mg_kvqsa_k_compress(
    const __hip_bfloat16* k_raw,
    const __hip_bfloat16* k_norm_w,
    __hip_bfloat16* k_tail,
    __hip_bfloat16* blk_cache,
    __hip_bfloat16* tail_snaps,
    int T,
    int start_pos,
    int idx_dim,
    int compress_ratio,
    int max_blocks,
    float eps,
    bool save_snaps,
    hipStream_t stream) {
    if (T <= 0 || idx_dim <= 0 || compress_ratio <= 0) return;
    hipLaunchKernelGGL(
        mg_kvqsa_k_compress_kernel, dim3(1), dim3(idx_dim), 0, stream,
        k_raw, k_norm_w, k_tail, blk_cache, tail_snaps,
        T, start_pos, idx_dim, compress_ratio, max_blocks, eps, save_snaps ? 1 : 0);
}

void launch_mg_kvqsa_score_blocks(
    const __hip_bfloat16* q_idx,
    const __hip_bfloat16* blk_cache,
    float* scores,
    int T,
    int start_pos,
    int max_pin0,
    int idx_heads,
    int idx_dim,
    int compress_ratio,
    int n_pin,
    hipStream_t stream) {
    if (T <= 0 || max_pin0 <= 0) return;
    hipLaunchKernelGGL(
        mg_kvqsa_score_blocks_kernel, dim3((max_pin0 + 127) / 128, T), dim3(128), 0, stream,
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
    hipStream_t stream) {
    if (T <= 0 || n_sel <= 0) return;
    hipLaunchKernelGGL(
        mg_kvqsa_topk_blocks_kernel, dim3(T), dim3(256), 0, stream,
        scores, selected_blocks, T, start_pos, max_pin0, compress_ratio, n_sel, n_pin);
}

__global__ void mg_bsa_update_k_summary_kernel(
    const __hip_bfloat16* __restrict__ k_cache,
    __hip_bfloat16* __restrict__ blk_k_summary,
    int b_begin,
    int b_end,
    int Hkv,
    int HD,
    int block_size,
    int max_blocks) {
    const int b = b_begin + blockIdx.x;
    const int kh = blockIdx.y;
    if (b >= b_end || b >= max_blocks || kh >= Hkv) return;
    const float inv_bs = 1.0f / static_cast<float>(block_size);
    const size_t dst_base = (static_cast<size_t>(b) * static_cast<size_t>(Hkv) + kh) * static_cast<size_t>(HD);
    const int tok0 = b * block_size;
    for (int d = threadIdx.x; d < HD; d += blockDim.x) {
        float sum = 0.0f;
        for (int j = 0; j < block_size; ++j) {
            const size_t off = (static_cast<size_t>(tok0 + j) * static_cast<size_t>(Hkv) + kh) *
                               static_cast<size_t>(HD) + d;
            sum += static_cast<float>(k_cache[off]);
        }
        blk_k_summary[dst_base + d] = __float2bfloat16(sum * inv_bs);
    }
}

__global__ void mg_bsa_score_blocks_kernel(
    const __hip_bfloat16* __restrict__ q,
    const __hip_bfloat16* __restrict__ blk_k_summary,
    float* __restrict__ scores,
    int T,
    int start_pos,
    int max_pin0,
    int Hq,
    int Hkv,
    int HD,
    int block_size,
    int sink_blocks,
    int local_blocks) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (t >= T || b >= max_pin0) return;
    const int pos = start_pos + t;
    const int own = pos / block_size;
    const int pin0 = (own > local_blocks) ? (own - local_blocks) : 0;
    const int eff_sink = (sink_blocks < pin0) ? sink_blocks : pin0;
    if (b < eff_sink || b >= pin0) {
        scores[static_cast<size_t>(t) * static_cast<size_t>(max_pin0) + b] = -FLT_MAX;
        return;
    }
    const int g = (Hkv > 0 && Hq >= Hkv) ? (Hq / Hkv) : 1;
    const float scale = rsqrtf(static_cast<float>(HD));
    float best = -FLT_MAX;
    for (int kh = 0; kh < Hkv; ++kh) {
        const __hip_bfloat16* bk =
            blk_k_summary + (static_cast<size_t>(b) * static_cast<size_t>(Hkv) + kh) * static_cast<size_t>(HD);
        const int h_begin = kh * g;
        const int h_end = ((h_begin + g) < Hq) ? (h_begin + g) : Hq;
        for (int h = h_begin; h < h_end; ++h) {
            const __hip_bfloat16* qh =
                q + (static_cast<size_t>(t) * static_cast<size_t>(Hq) + h) * static_cast<size_t>(HD);
            float dot = 0.0f;
            for (int d = 0; d < HD; ++d) {
                dot += static_cast<float>(qh[d]) * static_cast<float>(bk[d]);
            }
            best = fmaxf(best, dot * scale);
        }
    }
    scores[static_cast<size_t>(t) * static_cast<size_t>(max_pin0) + b] = best;
}

__global__ void mg_bsa_topk_blocks_kernel(
    const float* __restrict__ scores,
    int32_t* __restrict__ selected_blocks,
    int T,
    int start_pos,
    int max_pin0,
    int block_size,
    int sink_blocks,
    int top_k_blocks,
    int local_blocks) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;
    const int tg_size = blockDim.x;
    const int pos = start_pos + t;
    const int own = pos / block_size;
    const int pin0 = (own > local_blocks) ? (own - local_blocks) : 0;
    const int n_sel = sink_blocks + top_k_blocks;
    int32_t* out = selected_blocks + static_cast<size_t>(t) * static_cast<size_t>(n_sel);

    if (pin0 <= n_sel) {
        for (int i = tid; i < n_sel; i += tg_size) {
            out[i] = (i < pin0) ? i : -1;
        }
        return;
    }

    const int eff_sink = (sink_blocks < pin0) ? sink_blocks : pin0;
    for (int i = tid; i < eff_sink; i += tg_size) {
        out[i] = i;
    }
    const int n_topk = n_sel - eff_sink;
    int32_t* out_topk = out + eff_sink;
    const float* row = scores + static_cast<size_t>(t) * static_cast<size_t>(max_pin0);

    __shared__ float s_val[256];
    __shared__ uint32_t s_cnt[256];
    __shared__ uint32_t s_wp;

    float lmin = FLT_MAX;
    float lmax = -FLT_MAX;
    for (int b = eff_sink + tid; b < pin0; b += tg_size) {
        const float v = row[b];
        lmin = fminf(lmin, v);
        lmax = fmaxf(lmax, v);
    }
    s_val[tid] = lmin;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) s_val[tid] = fminf(s_val[tid], s_val[tid + s]);
        __syncthreads();
    }
    float lo = s_val[0];
    __syncthreads();
    s_val[tid] = lmax;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) s_val[tid] = fmaxf(s_val[tid], s_val[tid + s]);
        __syncthreads();
    }
    float hi = s_val[0];
    __syncthreads();

    for (int it = 0; it < 24; ++it) {
        const float mid = 0.5f * (lo + hi);
        uint32_t c = 0;
        for (int b = eff_sink + tid; b < pin0; b += tg_size) {
            if (row[b] >= mid) ++c;
        }
        s_cnt[tid] = c;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s) s_cnt[tid] += s_cnt[tid + s];
            __syncthreads();
        }
        if (static_cast<int>(s_cnt[0]) >= n_topk) lo = mid;
        else hi = mid;
        __syncthreads();
    }
    const float thresh = lo;

    if (tid == 0) s_wp = 0;
    __syncthreads();
    for (int b = eff_sink + tid; b < pin0; b += tg_size) {
        if (row[b] > thresh) {
            const uint32_t wp = atomicAdd(&s_wp, 1u);
            if (static_cast<int>(wp) < n_topk) out_topk[wp] = b;
        }
    }
    __syncthreads();
    if (static_cast<int>(s_wp) < n_topk) {
        for (int b = eff_sink + tid; b < pin0; b += tg_size) {
            if (row[b] == thresh) {
                const uint32_t wp = atomicAdd(&s_wp, 1u);
                if (static_cast<int>(wp) < n_topk) out_topk[wp] = b;
            }
        }
    }
    __syncthreads();
    if (static_cast<int>(s_wp) < n_topk) {
        for (int b = eff_sink + tid; b < pin0; b += tg_size) {
            if (row[b] < thresh) {
                const uint32_t wp = atomicAdd(&s_wp, 1u);
                if (static_cast<int>(wp) < n_topk) out_topk[wp] = b;
            }
        }
    }
}

void launch_mg_bsa_update_k_summary(
    const __hip_bfloat16* k_cache,
    __hip_bfloat16* blk_k_summary,
    int b_begin,
    int b_end,
    int Hkv,
    int HD,
    int block_size,
    int max_blocks,
    hipStream_t stream) {
    const int eff_end = (b_end < max_blocks) ? b_end : max_blocks;
    if (eff_end <= b_begin || Hkv <= 0 || HD <= 0 || block_size <= 0) return;
    hipLaunchKernelGGL(
        mg_bsa_update_k_summary_kernel, dim3(eff_end - b_begin, Hkv), dim3(128), 0, stream,
        k_cache, blk_k_summary, b_begin, eff_end, Hkv, HD, block_size, max_blocks);
}

__global__ void mg_bsa_score_blocks_wmma_gfx11_kernel(
    const __hip_bfloat16* __restrict__ q,
    const __hip_bfloat16* __restrict__ blk_k_summary,
    float* __restrict__ scores,
    int T,
    int start_pos,
    int max_pin0,
    int Hq,
    int Hkv,
    int block_size,
    int sink_blocks,
    int local_blocks) {
#if MG_IS_GFX11_RDNA3
    constexpr int HD = 128;
    const int lane = threadIdx.x;
    const int ml = lane & 15;
    const int half = lane >> 4;
    const int b_base = blockIdx.x * 16;
    const int t = blockIdx.y;
    if (t >= T || b_base >= max_pin0) return;

    const int pos = start_pos + t;
    const int own = pos / block_size;
    const int pin0 = (own > local_blocks) ? (own - local_blocks) : 0;
    const int eff_sink = (sink_blocks < pin0) ? sink_blocks : pin0;
    const int b = b_base + ml;
    const bool valid_b = (b < max_pin0) && (b >= eff_sink) && (b < pin0);
    if (b_base + 15 < eff_sink || b_base >= pin0) {
        if (half == 0 && b < max_pin0) {
            scores[(size_t)t * (size_t)max_pin0 + (size_t)b] = -FLT_MAX;
        }
        return;
    }

    const float scale = rsqrtf((float)HD);
    __shared__ __align__(32) short sh_k[16][HD + 8];
    float best = -FLT_MAX;

    for (int kh = 0; kh < Hkv; ++kh) {
        #pragma unroll
        for (int step = 0; step < 8; ++step) {
            const int idx = step * 32 + lane;
            const int tk = idx >> 4;
            const int vec = idx & 15;
            const int bk_idx = b_base + tk;
            if (bk_idx < max_pin0) {
                const size_t off = ((size_t)bk_idx * (size_t)Hkv + (size_t)kh) * (size_t)HD + (size_t)vec * 8u;
                *reinterpret_cast<uint4*>(&sh_k[tk][vec * 8]) = *reinterpret_cast<const uint4*>(blk_k_summary + off);
            } else {
                *reinterpret_cast<uint4*>(&sh_k[tk][vec * 8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

        const int h = kh * 16 + ml;
        const short* qr = reinterpret_cast<const short*>(q + ((size_t)t * (size_t)Hq + (size_t)h) * (size_t)HD);
        mg_f32x8_t s_acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int dc = 0; dc < 8; ++dc) {
            const uint4 v0 = *reinterpret_cast<const uint4*>(qr + dc * 16);
            const uint4 v1 = *reinterpret_cast<const uint4*>(qr + dc * 16 + 8);
            const short* s0 = reinterpret_cast<const short*>(&v0);
            const short* s1 = reinterpret_cast<const short*>(&v1);
            mg_s16x16_t qf;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                qf[i] = s0[i];
                qf[i + 8] = s1[i];
            }
            const mg_s16x16_t kf = *reinterpret_cast<const mg_s16x16_t*>(&sh_k[ml][dc * 16]);
            s_acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(qf, kf, s_acc);
        }

        float lmax = s_acc[0];
        #pragma unroll
        for (int j = 1; j < 8; ++j) {
            lmax = fmaxf(lmax, s_acc[j]);
        }
        lmax = fmaxf(lmax, __shfl_xor(lmax, 16));
        best = fmaxf(best, lmax * scale);
    }

    if (half == 0 && b < max_pin0) {
        scores[(size_t)t * (size_t)max_pin0 + (size_t)b] = valid_b ? best : -FLT_MAX;
    }
#else
    (void)q; (void)blk_k_summary; (void)scores; (void)T; (void)start_pos; (void)max_pin0;
    (void)Hq; (void)Hkv; (void)block_size; (void)sink_blocks; (void)local_blocks;
#endif
}

__global__ void mg_attn_gated_sparse_gqa_wmma_splitk_kernel(
    const __hip_bfloat16* __restrict__ q,
    const __hip_bfloat16* __restrict__ gate,
    const __hip_bfloat16* __restrict__ k_cache,
    const __hip_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ sel_blocks,
    __hip_bfloat16* __restrict__ out,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    float* __restrict__ partial_o,
    int T,
    int start_pos,
    int Hq,
    int Hkv,
    int compress_ratio,
    int n_sel,
    int n_pin,
    int num_splits) {
#if MG_IS_GFX11_RDNA3
    constexpr int HD = 128;
    constexpr int BK = 16;
    const int lane = threadIdx.x;
    const int ml = lane & 15;
    const int half = lane >> 4;
    const int kv_head = blockIdx.x;
    const int split_id = blockIdx.y;
    const int t = blockIdx.z;
    if (kv_head >= Hkv || split_id >= num_splits || t >= T) return;

    const int pos = start_pos + t;
    const int own = pos / compress_ratio;
    const int pin0 = (own > n_pin) ? (own - n_pin) : 0;
    const int eff_sel = (pin0 < n_sel) ? pin0 : n_sel;
    const int eff_pin = own - pin0;
    const int total_blocks = eff_sel + eff_pin + 1;
    const int blocks_per_split = (total_blocks + num_splits - 1) / num_splits;
    const int b_begin = split_id * blocks_per_split;
    const int b_end = (b_begin + blocks_per_split < total_blocks) ? (b_begin + blocks_per_split) : total_blocks;

    const int h_base = kv_head * 16;
    if (b_begin >= b_end) {
        if (num_splits > 1) {
            if (half == 0) {
                const int h = h_base + ml;
                const size_t ml_idx = ((size_t)t * (size_t)Hq + (size_t)h) * (size_t)num_splits + (size_t)split_id;
                partial_m[ml_idx] = -FLT_MAX;
                partial_l[ml_idx] = 0.0f;
            }
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int h = h_base + 2 * j + half;
                __hip_bfloat16* orow = out + ((size_t)t * (size_t)Hq + (size_t)h) * (size_t)HD;
                #pragma unroll
                for (int dc = 0; dc < 8; ++dc) {
                    orow[dc * 16 + ml] = mg_f2bf(0.0f);
                }
            }
        }
        return;
    }

    const float scale_log2 = rsqrtf((float)HD) * 1.4426950408889634f;
    __shared__ __align__(32) short sh_k[BK][HD + 8];
    __shared__ __align__(32) short sh_v[BK][HD + 8];
    __shared__ __align__(32) short sh_p[16][24];

    mg_s16x16_t q_frag[8];
    {
        const int h = h_base + ml;
        const short* qr = reinterpret_cast<const short*>(q + ((size_t)t * (size_t)Hq + (size_t)h) * (size_t)HD);
        #pragma unroll
        for (int dc = 0; dc < 8; ++dc) {
            const uint4 v0 = *reinterpret_cast<const uint4*>(qr + dc * 16);
            const uint4 v1 = *reinterpret_cast<const uint4*>(qr + dc * 16 + 8);
            const short* s0 = reinterpret_cast<const short*>(&v0);
            const short* s1 = reinterpret_cast<const short*>(&v1);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                q_frag[dc][i] = s0[i];
                q_frag[dc][i + 8] = s1[i];
            }
        }
    }

    float m_row[8];
    float l_row[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        m_row[j] = -FLT_MAX;
        l_row[j] = 0.0f;
    }
    mg_f32x8_t o_acc[8];
    #pragma unroll
    for (int dc = 0; dc < 8; ++dc) {
        o_acc[dc] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }

    const int32_t* row_sel = sel_blocks + (size_t)t * (size_t)n_sel;
    for (int bi = b_begin; bi < b_end; ++bi) {
        int32_t blk_i = own;
        if (bi < eff_sel) blk_i = row_sel[bi];
        else if (bi < eff_sel + eff_pin) blk_i = pin0 + (bi - eff_sel);
        if (blk_i < 0) continue;
        const int tok0 = blk_i * compress_ratio;
        const int tok_end = ((pos + 1) < (tok0 + compress_ratio)) ? (pos + 1) : (tok0 + compress_ratio);
        for (int kb = tok0; kb < tok_end; kb += BK) {
            const int tile_len = (kb + BK <= tok_end) ? BK : (tok_end - kb);
            #pragma unroll
            for (int step = 0; step < 8; ++step) {
                const int idx = step * 32 + lane;
                const int tk = idx >> 4;
                const int vec = idx & 15;
                if (tk < tile_len) {
                    const size_t base = ((size_t)(kb + tk) * (size_t)Hkv + (size_t)kv_head) * (size_t)HD + (size_t)vec * 8u;
                    *reinterpret_cast<uint4*>(&sh_k[tk][vec * 8]) = *reinterpret_cast<const uint4*>(k_cache + base);
                    *reinterpret_cast<uint4*>(&sh_v[tk][vec * 8]) = *reinterpret_cast<const uint4*>(v_cache + base);
                } else {
                    const uint4 z = make_uint4(0u, 0u, 0u, 0u);
                    *reinterpret_cast<uint4*>(&sh_k[tk][vec * 8]) = z;
                    *reinterpret_cast<uint4*>(&sh_v[tk][vec * 8]) = z;
                }
            }
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

            mg_f32x8_t s_acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int dc = 0; dc < 8; ++dc) {
                const mg_s16x16_t k_frag = *reinterpret_cast<const mg_s16x16_t*>(&sh_k[ml][dc * 16]);
                s_acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(q_frag[dc], k_frag, s_acc);
            }

            const bool valid = (ml < tile_len);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int r = 2 * j + half;
                const float sv = valid ? (s_acc[j] * scale_log2) : -FLT_MAX;
                const float tmax = mg_valu_max16_gfx11(sv);
                if (tmax > m_row[j]) {
                    const float alpha = (m_row[j] > -1e30f) ? exp2f(m_row[j] - tmax) : 0.0f;
                    l_row[j] *= alpha;
                    m_row[j] = tmax;
                    #pragma unroll
                    for (int dc = 0; dc < 8; ++dc) {
                        o_acc[dc][j] *= alpha;
                    }
                }
                const float pv = valid ? exp2f(sv - m_row[j]) : 0.0f;
                l_row[j] += mg_valu_sum16_gfx11(pv);
                sh_p[r][ml] = mg_f32_to_bf16_bits(pv);
            }
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

            const mg_s16x16_t p_frag = *reinterpret_cast<const mg_s16x16_t*>(&sh_p[ml][0]);
            #pragma unroll
            for (int dc = 0; dc < 8; ++dc) {
                mg_s16x16_t v_frag;
                const int d_col = dc * 16 + ml;
                #pragma unroll
                for (int k = 0; k < 16; ++k) {
                    v_frag[k] = sh_v[k][d_col];
                }
                o_acc[dc] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(p_frag, v_frag, o_acc[dc]);
            }
        }
    }

    if (num_splits == 1) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int h = h_base + 2 * j + half;
            const float inv_l = (l_row[j] > 0.0f) ? (1.0f / l_row[j]) : 0.0f;
            const size_t q_off = ((size_t)t * (size_t)Hq + (size_t)h) * (size_t)HD;
            const __hip_bfloat16* gr = gate + q_off;
            __hip_bfloat16* orow = out + q_off;
            #pragma unroll
            for (int dc = 0; dc < 8; ++dc) {
                const int d = dc * 16 + ml;
                const float g = mg_bf2f(gr[d]);
                const float sig = 1.0f / (1.0f + expf(-g));
                orow[d] = mg_f2bf((o_acc[dc][j] * inv_l) * sig);
            }
        }
    } else {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int h = h_base + 2 * j + half;
            const size_t ml_idx = ((size_t)t * (size_t)Hq + (size_t)h) * (size_t)num_splits + (size_t)split_id;
            float* dst_o = partial_o + ml_idx * (size_t)HD;
            #pragma unroll
            for (int dc = 0; dc < 8; ++dc) {
                dst_o[dc * 16 + ml] = o_acc[dc][j];
            }
            if (ml == 0) {
                partial_m[ml_idx] = (l_row[j] > 0.0f) ? (m_row[j] * 0.6931471805599453f) : -FLT_MAX;
                partial_l[ml_idx] = l_row[j];
            }
        }
    }
#else
    (void)q; (void)gate; (void)k_cache; (void)v_cache; (void)sel_blocks; (void)out;
    (void)partial_m; (void)partial_l; (void)partial_o;
    (void)T; (void)start_pos; (void)Hq; (void)Hkv;
    (void)compress_ratio; (void)n_sel; (void)n_pin; (void)num_splits;
#endif
}

void launch_mg_bsa_score_blocks(
    const __hip_bfloat16* q,
    const __hip_bfloat16* blk_k_summary,
    float* scores,
    int T,
    int start_pos,
    int max_pin0,
    int Hq,
    int Hkv,
    int HD,
    int block_size,
    int sink_blocks,
    int local_blocks,
    hipStream_t stream) {
    if (T <= 0 || max_pin0 <= 0) return;
    if (mg_host_is_gfx11_wmma() && HD == 128 && Hkv > 0 && Hq > 0 && (Hq % Hkv) == 0 && (Hq / Hkv) == 16) {
        hipLaunchKernelGGL(
            mg_bsa_score_blocks_wmma_gfx11_kernel, dim3((max_pin0 + 15) / 16, T), dim3(32), 0, stream,
            q, blk_k_summary, scores, T, start_pos, max_pin0, Hq, Hkv, block_size, sink_blocks, local_blocks);
        return;
    }
    hipLaunchKernelGGL(
        mg_bsa_score_blocks_kernel, dim3((max_pin0 + 127) / 128, T), dim3(128), 0, stream,
        q, blk_k_summary, scores, T, start_pos, max_pin0, Hq, Hkv, HD, block_size, sink_blocks, local_blocks);
}

void launch_mg_bsa_topk_blocks(
    const float* scores,
    int32_t* selected_blocks,
    int T,
    int start_pos,
    int max_pin0,
    int block_size,
    int sink_blocks,
    int top_k_blocks,
    int local_blocks,
    hipStream_t stream) {
    if (T <= 0 || (sink_blocks + top_k_blocks) <= 0) return;
    hipLaunchKernelGGL(
        mg_bsa_topk_blocks_kernel, dim3(T), dim3(256), 0, stream,
        scores, selected_blocks, T, start_pos, max_pin0, block_size, sink_blocks, top_k_blocks, local_blocks);
}

void launch_mg_attn_gated_sparse(
    const __hip_bfloat16* q,
    const __hip_bfloat16* gate,
    const __hip_bfloat16* k_cache,
    const __hip_bfloat16* v_cache,
    const int32_t* sel_blocks,
    __hip_bfloat16* out,
    int T,
    int start_pos,
    int Hq,
    int Hkv,
    int HD,
    int compress_ratio,
    int n_sel,
    int n_pin,
    hipStream_t stream,
    const MuseGlimmerAttnSplitkScratch* splitk) {
    if (T <= 0 || Hq <= 0 || HD != 128) return;
    if (mg_host_is_gfx11_wmma() && T <= kMgAttnSplitkMaxT && Hkv > 0 && (Hq % Hkv) == 0 && (Hq / Hkv) == 16) {
        const bool has_scratch = (splitk != nullptr && splitk->m != nullptr && splitk->l != nullptr &&
                                  splitk->o != nullptr && splitk->max_T >= T && splitk->max_Hq >= Hq &&
                                  splitk->max_splits >= 2);
        const int max_pos = start_pos + T - 1;
        const int own = max_pos / compress_ratio;
        const int pin0 = (own > n_pin) ? (own - n_pin) : 0;
        const int total_blocks = ((pin0 < n_sel) ? pin0 : n_sel) + (own - pin0) + 1;
        int num_splits = 1;
        if (has_scratch && total_blocks >= 4) {
            const int cap = (splitk->max_splits < kMgAttnRocmMaxSplits) ? splitk->max_splits : kMgAttnRocmMaxSplits;
            if (T == 1) {
                const int target = (total_blocks + 1) / 2;
                num_splits = (target < 32) ? target : 32;
            } else {
                const int target = (total_blocks + 7) / 8;
                num_splits = (target < 8) ? target : 8;
            }
            if (num_splits > cap) num_splits = cap;
            if (num_splits < 1) num_splits = 1;
        }
        hipLaunchKernelGGL(
            mg_attn_gated_sparse_gqa_wmma_splitk_kernel,
            dim3(Hkv, num_splits, T), dim3(32), 0, stream,
            q, gate, k_cache, v_cache, sel_blocks, out,
            has_scratch ? splitk->m : nullptr,
            has_scratch ? splitk->l : nullptr,
            has_scratch ? splitk->o : nullptr,
            T, start_pos, Hq, Hkv, compress_ratio, n_sel, n_pin, num_splits);
        if (num_splits > 1) {
            if (T == 1 && num_splits <= kMgAttnRocmMaxSplits) {
                hipLaunchKernelGGL(
                    mg_attn_gated_splitk_merge_t1_fast_kernel,
                    dim3(Hq, 1), dim3(128), 0, stream,
                    splitk->m, splitk->l, splitk->o, gate, out, Hq, num_splits);
            } else {
                hipLaunchKernelGGL(
                    mg_attn_gated_splitk_merge_kernel,
                    dim3(Hq, T), dim3(128), 0, stream,
                    splitk->m, splitk->l, splitk->o, gate, out, T, Hq, num_splits);
            }
        }
        return;
    }
    hipLaunchKernelGGL(
        mg_attn_gated_sparse_kernel, dim3(Hq, T), dim3(128), 0, stream,
        q, gate, k_cache, v_cache, sel_blocks, out,
        T, start_pos, Hq, Hkv, HD, compress_ratio, n_sel, n_pin);
}

namespace {

__global__ void mg_qk_norm_inplace_rocm_kernel(
    __hip_bfloat16* __restrict__ q,
    __hip_bfloat16* __restrict__ k,
    int rows,
    int Hq,
    int Hkv,
    int HD,
    float eps,
    float qk_scale)
{
    __shared__ float smem[32];
    int h = blockIdx.x;
    int t = blockIdx.y;
    int lane = threadIdx.x;
    if (t >= rows || h >= Hq + Hkv) return;
    __hip_bfloat16* ptr = (h < Hq)
        ? (q + ((int64_t)t * Hq + h) * HD)
        : (k + ((int64_t)t * Hkv + (h - Hq)) * HD);
    float scale = (h < Hq) ? qk_scale : 1.0f;
    int elems = HD >> 5;
    float v[8];
    float ss = 0.0f;
    for (int i = 0; i < elems; ++i) {
        v[i] = __bfloat162float(ptr[lane + (i << 5)]);
        ss += v[i] * v[i];
    }
    smem[lane] = ss;
    __syncthreads();
    for (int s = 16; s > 0; s >>= 1) {
        if (lane < s) smem[lane] += smem[lane + s];
        __syncthreads();
    }
    float inv = rsqrtf(smem[0] / (float)HD + eps) * scale;
    for (int i = 0; i < elems; ++i) {
        ptr[lane + (i << 5)] = __float2bfloat16(v[i] * inv);
    }
}

}

void launch_mg_qk_norm_inplace(
    __hip_bfloat16* q,
    __hip_bfloat16* k,
    int rows,
    int Hq,
    int Hkv,
    int HD,
    float eps,
    float qk_scale,
    hipStream_t stream)
{
    if (rows <= 0 || Hq + Hkv <= 0) return;
    hipLaunchKernelGGL(
        mg_qk_norm_inplace_rocm_kernel, dim3(Hq + Hkv, rows), dim3(32), 0, stream,
        q, k, rows, Hq, Hkv, HD, eps, qk_scale);
}

}
