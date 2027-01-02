#include "models/muse_glimmer/cuda/kernels.cuh"
#include "models/muse_glimmer/config.hpp"
#include "cuda/kernel_primitives.cuh"
#include "pinforge_kv.hpp"
#include "wavefit_splitk.hpp"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <atomic>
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

__device__ __forceinline__ uint4 mg_ldcs_u4(const uint4* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    return __ldcs(ptr);
#else
    return *ptr;
#endif
}

__device__ __forceinline__ void mg_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
#else
    (void)smem_ptr; r0 = r1 = r2 = r3 = 0u;
#endif
}

__device__ __forceinline__ void mg_cp_async_cg_16(void* smem_dst, const void* gmem_src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(addr), "l"(gmem_src) : "memory");
#else
    *reinterpret_cast<uint4*>(smem_dst) = *reinterpret_cast<const uint4*>(gmem_src);
#endif
}

__device__ __forceinline__ void mg_cp_async_ca_8(void* smem_dst, const void* gmem_src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" :: "r"(addr), "l"(gmem_src) : "memory");
#else
    *reinterpret_cast<uint2*>(smem_dst) = *reinterpret_cast<const uint2*>(gmem_src);
#endif
}

__device__ __forceinline__ void mg_cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void mg_cp_async_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}

__device__ __forceinline__ void mg_cp_async_wait_0() {
    mg_cp_async_wait<0>();
}

template <int TID_A, int TID_B>
__device__ __forceinline__ void mg_mma_nvfp4_m16n8k64(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
        "%10, {%11, %12}, %13, {%14, %15};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(sfa), "h"((uint16_t)0), "h"((uint16_t)TID_A),
          "r"(sfb), "h"((uint16_t)0), "h"((uint16_t)TID_B));
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3;
    (void)b0; (void)b1; (void)sfa; (void)sfb;
    __trap();
#endif
}

__device__ __forceinline__ void mg_load_sh_a_m16k16(
    uint32_t (&a)[4], const __half (&sh_A)[16][264], int group, int tid_g, int ko, int ld_a_row, int ld_a_col) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    (void)group;
    (void)tid_g;
    mg_ldmatrix_x4(a[0], a[1], a[2], a[3], &sh_A[ld_a_row][ko + ld_a_col]);
#else
    (void)ld_a_row;
    (void)ld_a_col;
    a[0] = *reinterpret_cast<const uint32_t*>(&sh_A[group][ko + tid_g * 2]);
    a[1] = *reinterpret_cast<const uint32_t*>(&sh_A[group + 8][ko + tid_g * 2]);
    a[2] = *reinterpret_cast<const uint32_t*>(&sh_A[group][ko + tid_g * 2 + 8]);
    a[3] = *reinterpret_cast<const uint32_t*>(&sh_A[group + 8][ko + tid_g * 2 + 8]);
#endif
}

__device__ __forceinline__ void mg_ldmatrix_x2(
    uint32_t& r0, uint32_t& r1, const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1) : "r"(addr));
#else
    (void)smem_ptr; r0 = r1 = 0u;
#endif
}

__device__ __forceinline__ void mg_ldmatrix_x2_trans(
    uint32_t& r0, uint32_t& r1, const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1) : "r"(addr));
#else
    (void)smem_ptr; r0 = r1 = 0u;
#endif
}

__device__ __forceinline__ void mg_ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
#else
    (void)smem_ptr; r0 = r1 = r2 = r3 = 0u;
#endif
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

__device__ __constant__ float k_mg_e4m3_inv_lut[256] = {
    MUSE_GLIMMER_E4M3_INV_LUT_VALUES
};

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

__device__ __forceinline__ void mg_e4m3x2_to_h2_pair(uint16_t s2, __half2& lo_out, __half2& hi_out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    const __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)s2, __NV_E4M3);
    const __half2 pair = *reinterpret_cast<const __half2*>(&hr);
    lo_out = __low2half2(pair);
    hi_out = __high2half2(pair);
#else
    lo_out = mg_e4m3_to_h2((uint8_t)(s2 & 0xFFu));
    hi_out = mg_e4m3_to_h2((uint8_t)(s2 >> 8));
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

__device__ __forceinline__ float mg_block_max(float v, float* smem) {
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    }
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int nwarps = (blockDim.x + 31) >> 5;
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    float m = (threadIdx.x < nwarps) ? smem[threadIdx.x] : 0.0f;
    if (wid == 0) {
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, off));
        }
        if (lane == 0) smem[0] = m;
    }
    __syncthreads();
    const float res = smem[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ float mg_dyn_nvfp4_row_alpha(float row_amax, float& inv_alpha_out) {
    if (row_amax > 1e-12f) {
        const float alpha = fminf(1048576.0f, fmaxf(0.015625f, 2688.0f / row_amax));
        inv_alpha_out = 1.0f / alpha;
        return alpha;
    }
    inv_alpha_out = 0.0f;
    return 1.0f;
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

__device__ __forceinline__ size_t mg_nvfp4_swizzle_idx(int row, int col, int K_s_pad) {
    const int tm = row >> 7;
    const int tk = col >> 2;
    const int m_in = row & 127;
    const int k_in = col & 3;
    return ((size_t)tm * (size_t)(K_s_pad >> 2) + (size_t)tk) * 512u
         + (size_t)(m_in & 31) * 16u + (size_t)(m_in >> 5) * 4u + (size_t)k_in;
}

__device__ __forceinline__ void mg_zero_nvfp4_swiz_row(
    uint8_t* __restrict__ out_fp4,
    uint8_t* __restrict__ out_sc_swiz,
    int r,
    int M_pad,
    int M_s_pad,
    int D) {
    if (r >= M_s_pad) return;
    const int n_u4 = D >> 3;
    const int K_s = D >> 4;
    if (r < M_pad) {
        uint32_t* dst32 = reinterpret_cast<uint32_t*>(out_fp4 + (size_t)r * (size_t)(D >> 1));
        for (int i = threadIdx.x; i < n_u4; i += blockDim.x) {
            dst32[i] = 0u;
        }
    }
    if ((K_s & 3) == 0) {
        const int n_tk = K_s >> 2;
        for (int tk = threadIdx.x; tk < n_tk; tk += blockDim.x) {
            *reinterpret_cast<uint32_t*>(out_sc_swiz + mg_nvfp4_swizzle_idx(r, tk << 2, K_s)) = 0u;
        }
    } else {
        for (int blk = threadIdx.x; blk < K_s; blk += blockDim.x) {
            out_sc_swiz[mg_nvfp4_swizzle_idx(r, blk, K_s)] = 0u;
        }
    }
}

template <bool USE_INV_LUT = false>
__device__ __forceinline__ void mg_inline_quant_nvfp4_swiz_u4(
    uint4 ov,
    bool active,
    int i,
    int r,
    int D,
    uint8_t* __restrict__ out_fp4,
    uint8_t* __restrict__ out_sc_swiz) {
    float2 v0 = make_float2(0.0f, 0.0f);
    float2 v1 = make_float2(0.0f, 0.0f);
    float2 v2 = make_float2(0.0f, 0.0f);
    float2 v3 = make_float2(0.0f, 0.0f);
    float lmax = 0.0f;
    if (active) {
        v0 = mg_bf16x2_u32_to_f32x2(ov.x);
        v1 = mg_bf16x2_u32_to_f32x2(ov.y);
        v2 = mg_bf16x2_u32_to_f32x2(ov.z);
        v3 = mg_bf16x2_u32_to_f32x2(ov.w);
        lmax = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v1.x), fabsf(v1.y)));
        lmax = fmaxf(lmax, fmaxf(fmaxf(fabsf(v2.x), fabsf(v2.y)), fmaxf(fabsf(v3.x), fabsf(v3.y))));
    }
    const float pmax = __shfl_xor_sync(0xFFFFFFFFu, lmax, 1);
    const float bmax = fmaxf(lmax, pmax);
    if (active) {
        uint8_t s_u8 = 0u;
        float inv_s = 0.0f;
        if (bmax > 0.0f) {
            const float sc = fminf(448.0f, bmax * (1.0f / 6.0f));
            s_u8 = (uint8_t)__nv_cvt_float_to_fp8(sc, __NV_SATFINITE, __NV_E4M3);
            if (s_u8 == 0u && bmax > 1e-6f) s_u8 = 1u;
            if constexpr (USE_INV_LUT) {
                inv_s = k_mg_e4m3_inv_lut[s_u8];
            } else {
                const float s_real = mg_e4m3(s_u8);
                if (s_real > 0.0f) inv_s = 1.0f / s_real;
            }
        }
        if ((i & 1) == 0) {
            out_sc_swiz[mg_nvfp4_swizzle_idx(r, i >> 1, D >> 4)] = s_u8;
        }
        uint32_t w = 0u;
        w |= ((uint32_t)(uint8_t)__nv_cvt_float2_to_fp4x2(
            make_float2(v0.x * inv_s, v0.y * inv_s), __NV_E2M1, cudaRoundNearest)) << 0;
        w |= ((uint32_t)(uint8_t)__nv_cvt_float2_to_fp4x2(
            make_float2(v1.x * inv_s, v1.y * inv_s), __NV_E2M1, cudaRoundNearest)) << 8;
        w |= ((uint32_t)(uint8_t)__nv_cvt_float2_to_fp4x2(
            make_float2(v2.x * inv_s, v2.y * inv_s), __NV_E2M1, cudaRoundNearest)) << 16;
        w |= ((uint32_t)(uint8_t)__nv_cvt_float2_to_fp4x2(
            make_float2(v3.x * inv_s, v3.y * inv_s), __NV_E2M1, cudaRoundNearest)) << 24;
        reinterpret_cast<uint32_t*>(out_fp4 + (size_t)r * (size_t)(D >> 1))[i] = w;
    }
}

// L1 fast inline quant: 1 thread = 16 elements = 1 complete NVFP4 block,
// LUT-based reciprocal scale, 64-bit uint2 FP4 store, and 4-byte coalesced uint32_t
// swizzled scale store across every 4 consecutive lanes (ITS-safe unconditional shuffles).
__device__ __forceinline__ void mg_inline_quant_nvfp4_swiz_blk16(
    uint4 ov0,
    uint4 ov1,
    bool active,
    int blk,
    int r,
    int D,
    uint8_t* __restrict__ out_fp4,
    uint8_t* __restrict__ out_sc_swiz) {
    uint8_t s_u8 = 0u;
    if (active) {
        const float2 a0 = mg_bf16x2_u32_to_f32x2(ov0.x);
        const float2 a1 = mg_bf16x2_u32_to_f32x2(ov0.y);
        const float2 a2 = mg_bf16x2_u32_to_f32x2(ov0.z);
        const float2 a3 = mg_bf16x2_u32_to_f32x2(ov0.w);
        const float2 b0 = mg_bf16x2_u32_to_f32x2(ov1.x);
        const float2 b1 = mg_bf16x2_u32_to_f32x2(ov1.y);
        const float2 b2 = mg_bf16x2_u32_to_f32x2(ov1.z);
        const float2 b3 = mg_bf16x2_u32_to_f32x2(ov1.w);
        float bmax = fmaxf(fmaxf(fabsf(a0.x), fabsf(a0.y)), fmaxf(fabsf(a1.x), fabsf(a1.y)));
        bmax = fmaxf(bmax, fmaxf(fmaxf(fabsf(a2.x), fabsf(a2.y)), fmaxf(fabsf(a3.x), fabsf(a3.y))));
        bmax = fmaxf(bmax, fmaxf(fmaxf(fabsf(b0.x), fabsf(b0.y)), fmaxf(fabsf(b1.x), fabsf(b1.y))));
        bmax = fmaxf(bmax, fmaxf(fmaxf(fabsf(b2.x), fabsf(b2.y)), fmaxf(fabsf(b3.x), fabsf(b3.y))));

        float inv_s = 0.0f;
        if (bmax > 0.0f) {
            const float sc = fminf(448.0f, bmax * (1.0f / 6.0f));
            s_u8 = (uint8_t)__nv_cvt_float_to_fp8(sc, __NV_SATFINITE, __NV_E4M3);
            if (s_u8 == 0u && bmax > 1e-6f) s_u8 = 1u;
            inv_s = k_mg_e4m3_inv_lut[s_u8];
        }

        uint32_t w0 = 0u;
        w0 |= ((uint32_t)(uint8_t)__nv_cvt_float2_to_fp4x2(
            make_float2(a0.x * inv_s, a0.y * inv_s), __NV_E2M1, cudaRoundNearest)) << 0;
        w0 |= ((uint32_t)(uint8_t)__nv_cvt_float2_to_fp4x2(
            make_float2(a1.x * inv_s, a1.y * inv_s), __NV_E2M1, cudaRoundNearest)) << 8;
        w0 |= ((uint32_t)(uint8_t)__nv_cvt_float2_to_fp4x2(
            make_float2(a2.x * inv_s, a2.y * inv_s), __NV_E2M1, cudaRoundNearest)) << 16;
        w0 |= ((uint32_t)(uint8_t)__nv_cvt_float2_to_fp4x2(
            make_float2(a3.x * inv_s, a3.y * inv_s), __NV_E2M1, cudaRoundNearest)) << 24;

        uint32_t w1 = 0u;
        w1 |= ((uint32_t)(uint8_t)__nv_cvt_float2_to_fp4x2(
            make_float2(b0.x * inv_s, b0.y * inv_s), __NV_E2M1, cudaRoundNearest)) << 0;
        w1 |= ((uint32_t)(uint8_t)__nv_cvt_float2_to_fp4x2(
            make_float2(b1.x * inv_s, b1.y * inv_s), __NV_E2M1, cudaRoundNearest)) << 8;
        w1 |= ((uint32_t)(uint8_t)__nv_cvt_float2_to_fp4x2(
            make_float2(b2.x * inv_s, b2.y * inv_s), __NV_E2M1, cudaRoundNearest)) << 16;
        w1 |= ((uint32_t)(uint8_t)__nv_cvt_float2_to_fp4x2(
            make_float2(b3.x * inv_s, b3.y * inv_s), __NV_E2M1, cudaRoundNearest)) << 24;

        uint8_t* dst_u8 = out_fp4 + (size_t)r * (size_t)(D >> 1) + (size_t)blk * 8u;
        *reinterpret_cast<uint2*>(dst_u8) = make_uint2(w0, w1);
    }
    const uint32_t s_self = (uint32_t)s_u8;
    const uint32_t s_p1 = __shfl_xor_sync(0xFFFFFFFFu, s_self, 1);
    const uint32_t pair_lo = s_self | (s_p1 << 8);
    const uint32_t pair_hi = __shfl_xor_sync(0xFFFFFFFFu, pair_lo, 2);
    if (active && ((blk & 3) == 0)) {
        const uint32_t packed_sc = pair_lo | (pair_hi << 16);
        *reinterpret_cast<uint32_t*>(out_sc_swiz + mg_nvfp4_swizzle_idx(r, blk, D >> 4)) = packed_sc;
    }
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
    float eps,
    const int32_t* __restrict__ d_real_T) {
    const int real_T = d_real_T ? *d_real_T : T;
    const int t = blockIdx.x;
    if (t >= real_T) return;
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
    bool centered,
    __half* __restrict__ out_half_scaled,
    uint8_t* __restrict__ out_fp4,
    uint8_t* __restrict__ out_sc_swiz,
    int M_pad,
    int M_s_pad,
    const int32_t* __restrict__ d_real_rows) {
    const int real_rows = d_real_rows ? *d_real_rows : rows;
    const int r = blockIdx.x;
    if (r >= real_rows) {
        if (out_fp4 && out_sc_swiz) {
            mg_zero_nvfp4_swiz_row(out_fp4, out_sc_swiz, r, M_pad, M_s_pad, D);
        }
        return;
    }
    const __nv_bfloat16* xr = x + (size_t)r * (size_t)D;
    const int n_u4 = D >> 3;
    const uint4* xu4 = reinterpret_cast<const uint4*>(xr);
    uint4* ou4 = out ? reinterpret_cast<uint4*>(out + (size_t)r * (size_t)D) : nullptr;
    __half2* oh2 = out_half_scaled ? reinterpret_cast<__half2*>(out_half_scaled + (size_t)r * (size_t)D) : nullptr;
    constexpr float kXScale = 0.0625f;

    __shared__ float smem[32];
    if (out_fp4 && out_sc_swiz && ((D & 63) == 0) && n_u4 <= (int)blockDim.x) {
        const int i = threadIdx.x;
        const bool active = (i < n_u4);
        uint4 xv = make_uint4(0u, 0u, 0u, 0u);
        float ss = 0.0f;
        if (active) {
            xv = xu4[i];
            const float2 f0 = mg_bf16x2_u32_to_f32x2(xv.x);
            const float2 f1 = mg_bf16x2_u32_to_f32x2(xv.y);
            const float2 f2 = mg_bf16x2_u32_to_f32x2(xv.z);
            const float2 f3 = mg_bf16x2_u32_to_f32x2(xv.w);
            ss = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, fmaf(f1.x, f1.x, fmaf(f1.y, f1.y, ss))));
            ss = fmaf(f2.x, f2.x, fmaf(f2.y, f2.y, fmaf(f3.x, f3.x, fmaf(f3.y, f3.y, ss))));
        }
        const float total_ss = mg_block_sum(ss, smem);
        const float inv_rms = rsqrtf(total_ss / (float)D + eps);
        uint4 ov = make_uint4(0u, 0u, 0u, 0u);
        if (active) {
            const float2 x0 = mg_bf16x2_u32_to_f32x2(xv.x);
            const float2 x1 = mg_bf16x2_u32_to_f32x2(xv.y);
            const float2 x2 = mg_bf16x2_u32_to_f32x2(xv.z);
            const float2 x3 = mg_bf16x2_u32_to_f32x2(xv.w);
            if (w) {
                const uint4 wv = reinterpret_cast<const uint4*>(w)[i];
                const float bias = centered ? 1.0f : 0.0f;
                const float2 w0 = mg_bf16x2_u32_to_f32x2(wv.x);
                const float2 w1 = mg_bf16x2_u32_to_f32x2(wv.y);
                const float2 w2 = mg_bf16x2_u32_to_f32x2(wv.z);
                const float2 w3 = mg_bf16x2_u32_to_f32x2(wv.w);
                ov.x = mg_pack_bf16x2(x0.x * inv_rms * (bias + w0.x), x0.y * inv_rms * (bias + w0.y));
                ov.y = mg_pack_bf16x2(x1.x * inv_rms * (bias + w1.x), x1.y * inv_rms * (bias + w1.y));
                ov.z = mg_pack_bf16x2(x2.x * inv_rms * (bias + w2.x), x2.y * inv_rms * (bias + w2.y));
                ov.w = mg_pack_bf16x2(x3.x * inv_rms * (bias + w3.x), x3.y * inv_rms * (bias + w3.y));
            } else {
                ov.x = mg_pack_bf16x2(x0.x * inv_rms, x0.y * inv_rms);
                ov.y = mg_pack_bf16x2(x1.x * inv_rms, x1.y * inv_rms);
                ov.z = mg_pack_bf16x2(x2.x * inv_rms, x2.y * inv_rms);
                ov.w = mg_pack_bf16x2(x3.x * inv_rms, x3.y * inv_rms);
            }
            if (ou4) ou4[i] = ov;
            if (oh2) {
                oh2[i * 4 + 0] = mg_bf16x2_u32_to_h2(ov.x, kXScale);
                oh2[i * 4 + 1] = mg_bf16x2_u32_to_h2(ov.y, kXScale);
                oh2[i * 4 + 2] = mg_bf16x2_u32_to_h2(ov.z, kXScale);
                oh2[i * 4 + 3] = mg_bf16x2_u32_to_h2(ov.w, kXScale);
            }
        }
        mg_inline_quant_nvfp4_swiz_u4(ov, active, i, r, D, out_fp4, out_sc_swiz);
        return;
    }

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
            if (ou4) ou4[i] = ov;
            if (oh2) {
                oh2[i * 4 + 0] = mg_bf16x2_u32_to_h2(ov.x, kXScale);
                oh2[i * 4 + 1] = mg_bf16x2_u32_to_h2(ov.y, kXScale);
                oh2[i * 4 + 2] = mg_bf16x2_u32_to_h2(ov.z, kXScale);
                oh2[i * 4 + 3] = mg_bf16x2_u32_to_h2(ov.w, kXScale);
            }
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
            if (ou4) ou4[i] = ov;
            if (oh2) {
                oh2[i * 4 + 0] = mg_bf16x2_u32_to_h2(ov.x, kXScale);
                oh2[i * 4 + 1] = mg_bf16x2_u32_to_h2(ov.y, kXScale);
                oh2[i * 4 + 2] = mg_bf16x2_u32_to_h2(ov.z, kXScale);
                oh2[i * 4 + 3] = mg_bf16x2_u32_to_h2(ov.w, kXScale);
            }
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
    bool next_centered,
    __nv_bfloat16* __restrict__ aux_tap_out,
    __half* __restrict__ next_norm_half_scaled,
    uint8_t* __restrict__ next_norm_fp4,
    uint8_t* __restrict__ next_norm_sc_swiz,
    int M_pad,
    int M_s_pad,
    const int32_t* __restrict__ d_real_rows,
    bool last_row_only,
    uint8_t* __restrict__ next_norm_row_fp4,
    uint8_t* __restrict__ next_norm_row_sc,
    float fp4_act_pre_scale,
    float* __restrict__ next_norm_inv_alpha) {
    const int real_rows = d_real_rows ? *d_real_rows : rows;
    int src_r = 0;
    int dst_r = 0;
    if (last_row_only) {
        if (blockIdx.x != 0 || real_rows <= 0) return;
        src_r = real_rows - 1;
        dst_r = 0;
    } else {
        const int r = blockIdx.x;
        if (r >= real_rows) {
            if (next_norm_fp4 && next_norm_sc_swiz) {
                mg_zero_nvfp4_swiz_row(next_norm_fp4, next_norm_sc_swiz, r, M_pad, M_s_pad, D);
            }
            return;
        }
        src_r = r;
        dst_r = r;
    }
    const int n_u4 = D >> 3;
    const uint4* su4 = reinterpret_cast<const uint4*>(sub_out + (size_t)src_r * (size_t)D);
    const uint4* pwu4 = reinterpret_cast<const uint4*>(post_w);
    uint4* ru4 = reinterpret_cast<uint4*>(residual + (size_t)src_r * (size_t)D);
    const uint4* nwu4 = reinterpret_cast<const uint4*>(next_w);
    uint4* nu4 = next_norm_out ? reinterpret_cast<uint4*>(next_norm_out + (size_t)dst_r * (size_t)D) : nullptr;
    uint4* atu4 = aux_tap_out ? reinterpret_cast<uint4*>(aux_tap_out + (size_t)src_r * (size_t)D) : nullptr;
    __half2* nh2 = next_norm_half_scaled
                       ? reinterpret_cast<__half2*>(next_norm_half_scaled + (size_t)dst_r * (size_t)D)
                       : nullptr;
    constexpr float kXScale = 0.0625f;
    const bool do_fp4 = (next_norm_row_fp4 != nullptr && next_norm_row_sc != nullptr && ((D & 15) == 0));
    const bool do_dyn_fp4 = do_fp4 && (next_norm_inv_alpha != nullptr);
    const float bias = next_centered ? 1.0f : 0.0f;

    __shared__ float smem[32];
    if (!do_fp4 && n_u4 <= (int)blockDim.x) {
        // Fast single-pass register-cached path (e.g. D=6656, bdim=832):
        // sv and uv stay in registers across all 3 passes (ZERO reload of sub_out or residual!).
        const int i = threadIdx.x;
        const bool active = (i < n_u4);
        uint4 sv = make_uint4(0u, 0u, 0u, 0u);
        float ss1 = 0.0f;
        if (active) {
            sv = su4[i];
            const float2 f0 = mg_bf16x2_u32_to_f32x2(sv.x);
            const float2 f1 = mg_bf16x2_u32_to_f32x2(sv.y);
            const float2 f2 = mg_bf16x2_u32_to_f32x2(sv.z);
            const float2 f3 = mg_bf16x2_u32_to_f32x2(sv.w);
            ss1 = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, fmaf(f1.x, f1.x, fmaf(f1.y, f1.y, ss1))));
            ss1 = fmaf(f2.x, f2.x, fmaf(f2.y, f2.y, fmaf(f3.x, f3.x, fmaf(f3.y, f3.y, ss1))));
        }
        const float total_ss1 = mg_block_sum(ss1, smem);
        const float inv_rms1 = rsqrtf(total_ss1 / (float)D + post_eps);

        uint4 uv = make_uint4(0u, 0u, 0u, 0u);
        float ss2 = 0.0f;
        if (active) {
            const uint4 pwv = pwu4[i], rv = ru4[i];
            const float2 s0 = mg_bf16x2_u32_to_f32x2(sv.x), w0 = mg_bf16x2_u32_to_f32x2(pwv.x), r0 = mg_bf16x2_u32_to_f32x2(rv.x);
            const float2 s1 = mg_bf16x2_u32_to_f32x2(sv.y), w1 = mg_bf16x2_u32_to_f32x2(pwv.y), r1 = mg_bf16x2_u32_to_f32x2(rv.y);
            const float2 s2 = mg_bf16x2_u32_to_f32x2(sv.z), w2 = mg_bf16x2_u32_to_f32x2(pwv.z), r2 = mg_bf16x2_u32_to_f32x2(rv.z);
            const float2 s3 = mg_bf16x2_u32_to_f32x2(sv.w), w3 = mg_bf16x2_u32_to_f32x2(pwv.w), r3 = mg_bf16x2_u32_to_f32x2(rv.w);
            uv.x = mg_pack_bf16x2(r0.x + s0.x * inv_rms1 * (1.0f + w0.x), r0.y + s0.y * inv_rms1 * (1.0f + w0.y));
            uv.y = mg_pack_bf16x2(r1.x + s1.x * inv_rms1 * (1.0f + w1.x), r1.y + s1.y * inv_rms1 * (1.0f + w1.y));
            uv.z = mg_pack_bf16x2(r2.x + s2.x * inv_rms1 * (1.0f + w2.x), r2.y + s2.y * inv_rms1 * (1.0f + w2.y));
            uv.w = mg_pack_bf16x2(r3.x + s3.x * inv_rms1 * (1.0f + w3.x), r3.y + s3.y * inv_rms1 * (1.0f + w3.y));
            ru4[i] = uv;
            if (atu4) atu4[i] = uv;
            const float2 u0 = mg_bf16x2_u32_to_f32x2(uv.x);
            const float2 u1 = mg_bf16x2_u32_to_f32x2(uv.y);
            const float2 u2 = mg_bf16x2_u32_to_f32x2(uv.z);
            const float2 u3 = mg_bf16x2_u32_to_f32x2(uv.w);
            ss2 = fmaf(u0.x, u0.x, fmaf(u0.y, u0.y, fmaf(u1.x, u1.x, fmaf(u1.y, u1.y, ss2))));
            ss2 = fmaf(u2.x, u2.x, fmaf(u2.y, u2.y, fmaf(u3.x, u3.x, fmaf(u3.y, u3.y, ss2))));
        }
        const float total_ss2 = mg_block_sum(ss2, smem);
        const float inv_rms2 = rsqrtf(total_ss2 / (float)D + next_eps);

        uint4 ov = make_uint4(0u, 0u, 0u, 0u);
        if (active) {
            const uint4 wv = nwu4[i];
            const float2 x0 = mg_bf16x2_u32_to_f32x2(uv.x), w0 = mg_bf16x2_u32_to_f32x2(wv.x);
            const float2 x1 = mg_bf16x2_u32_to_f32x2(uv.y), w1 = mg_bf16x2_u32_to_f32x2(wv.y);
            const float2 x2 = mg_bf16x2_u32_to_f32x2(uv.z), w2 = mg_bf16x2_u32_to_f32x2(wv.z);
            const float2 x3 = mg_bf16x2_u32_to_f32x2(uv.w), w3 = mg_bf16x2_u32_to_f32x2(wv.w);
            ov.x = mg_pack_bf16x2(x0.x * inv_rms2 * (bias + w0.x), x0.y * inv_rms2 * (bias + w0.y));
            ov.y = mg_pack_bf16x2(x1.x * inv_rms2 * (bias + w1.x), x1.y * inv_rms2 * (bias + w1.y));
            ov.z = mg_pack_bf16x2(x2.x * inv_rms2 * (bias + w2.x), x2.y * inv_rms2 * (bias + w2.y));
            ov.w = mg_pack_bf16x2(x3.x * inv_rms2 * (bias + w3.x), x3.y * inv_rms2 * (bias + w3.y));
            if (nu4) nu4[i] = ov;
            if (nh2) {
                __half2 h[4];
                h[0] = mg_bf16x2_u32_to_h2(ov.x, kXScale);
                h[1] = mg_bf16x2_u32_to_h2(ov.y, kXScale);
                h[2] = mg_bf16x2_u32_to_h2(ov.z, kXScale);
                h[3] = mg_bf16x2_u32_to_h2(ov.w, kXScale);
                uint4 hv;
                __builtin_memcpy(&hv, h, 16);
                reinterpret_cast<uint4*>(nh2)[i] = hv;
            }
        }
        if (next_norm_fp4 && next_norm_sc_swiz && ((D & 63) == 0)) {
            mg_inline_quant_nvfp4_swiz_u4(ov, active, i, dst_r, D, next_norm_fp4, next_norm_sc_swiz);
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
    float max_abs_uw = 0.0f;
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
        if (atu4) atu4[i] = uv;
        const float2 u0 = mg_bf16x2_u32_to_f32x2(uv.x);
        const float2 u1 = mg_bf16x2_u32_to_f32x2(uv.y);
        const float2 u2 = mg_bf16x2_u32_to_f32x2(uv.z);
        const float2 u3 = mg_bf16x2_u32_to_f32x2(uv.w);
        ss2 = fmaf(u0.x, u0.x, fmaf(u0.y, u0.y, fmaf(u1.x, u1.x, fmaf(u1.y, u1.y, ss2))));
        ss2 = fmaf(u2.x, u2.x, fmaf(u2.y, u2.y, fmaf(u3.x, u3.x, fmaf(u3.y, u3.y, ss2))));
        if (do_dyn_fp4) {
            const uint4 nw = nwu4[i];
            const float2 nw0 = mg_bf16x2_u32_to_f32x2(nw.x);
            const float2 nw1 = mg_bf16x2_u32_to_f32x2(nw.y);
            const float2 nw2 = mg_bf16x2_u32_to_f32x2(nw.z);
            const float2 nw3 = mg_bf16x2_u32_to_f32x2(nw.w);
            const float m0 = fmaxf(fmaxf(fabsf(u0.x * (bias + nw0.x)), fabsf(u0.y * (bias + nw0.y))),
                                   fmaxf(fabsf(u1.x * (bias + nw1.x)), fabsf(u1.y * (bias + nw1.y))));
            const float m1 = fmaxf(fmaxf(fabsf(u2.x * (bias + nw2.x)), fabsf(u2.y * (bias + nw2.y))),
                                   fmaxf(fabsf(u3.x * (bias + nw3.x)), fabsf(u3.y * (bias + nw3.y))));
            max_abs_uw = fmaxf(max_abs_uw, fmaxf(m0, m1));
        }
    }
    const float total_ss2 = mg_block_sum(ss2, smem);
    const float inv_rms2 = rsqrtf(total_ss2 / (float)D + next_eps);
    float eff_fp4_pre_scale = fp4_act_pre_scale;
    if (do_dyn_fp4) {
        const float row_amax = mg_block_max(max_abs_uw, smem) * inv_rms2 * 1.004f;
        float inv_a = 1.0f;
        eff_fp4_pre_scale = mg_dyn_nvfp4_row_alpha(row_amax, inv_a);
        if (threadIdx.x == 0) next_norm_inv_alpha[dst_r] = inv_a;
    }

    for (int base = 0; base < n_u4; base += blockDim.x) {
        const int i = base + threadIdx.x;
        const bool active = (i < n_u4);
        uint4 ov = make_uint4(0u, 0u, 0u, 0u);
        if (active) {
            const uint4 rv = ru4[i], wv = nwu4[i];
            const float2 x0 = mg_bf16x2_u32_to_f32x2(rv.x), w0 = mg_bf16x2_u32_to_f32x2(wv.x);
            const float2 x1 = mg_bf16x2_u32_to_f32x2(rv.y), w1 = mg_bf16x2_u32_to_f32x2(wv.y);
            const float2 x2 = mg_bf16x2_u32_to_f32x2(rv.z), w2 = mg_bf16x2_u32_to_f32x2(wv.z);
            const float2 x3 = mg_bf16x2_u32_to_f32x2(rv.w), w3 = mg_bf16x2_u32_to_f32x2(wv.w);
            ov.x = mg_pack_bf16x2(x0.x * inv_rms2 * (bias + w0.x), x0.y * inv_rms2 * (bias + w0.y));
            ov.y = mg_pack_bf16x2(x1.x * inv_rms2 * (bias + w1.x), x1.y * inv_rms2 * (bias + w1.y));
            ov.z = mg_pack_bf16x2(x2.x * inv_rms2 * (bias + w2.x), x2.y * inv_rms2 * (bias + w2.y));
            ov.w = mg_pack_bf16x2(x3.x * inv_rms2 * (bias + w3.x), x3.y * inv_rms2 * (bias + w3.y));
            if (nu4) nu4[i] = ov;
            if (nh2) {
                nh2[i * 4 + 0] = mg_bf16x2_u32_to_h2(ov.x, kXScale);
                nh2[i * 4 + 1] = mg_bf16x2_u32_to_h2(ov.y, kXScale);
                nh2[i * 4 + 2] = mg_bf16x2_u32_to_h2(ov.z, kXScale);
                nh2[i * 4 + 3] = mg_bf16x2_u32_to_h2(ov.w, kXScale);
            }
        }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
        if (do_fp4) {
            const float2 q0 = active ? mg_bf16x2_u32_to_f32x2(ov.x) : make_float2(0.0f, 0.0f);
            const float2 q1 = active ? mg_bf16x2_u32_to_f32x2(ov.y) : make_float2(0.0f, 0.0f);
            const float2 q2 = active ? mg_bf16x2_u32_to_f32x2(ov.z) : make_float2(0.0f, 0.0f);
            const float2 q3 = active ? mg_bf16x2_u32_to_f32x2(ov.w) : make_float2(0.0f, 0.0f);
            float bmax = fmaxf(
                fmaxf(fmaxf(fabsf(q0.x), fabsf(q0.y)), fmaxf(fabsf(q1.x), fabsf(q1.y))),
                fmaxf(fmaxf(fabsf(q2.x), fabsf(q2.y)), fmaxf(fabsf(q3.x), fabsf(q3.y))));
            bmax = fmaxf(bmax, __shfl_xor_sync(0xFFFFFFFFu, bmax, 1));
            uint8_t s_u8 = 0u;
            float inv_s = 0.0f;
            if (bmax > 0.0f) {
                const float sc = fminf(448.0f, bmax * (eff_fp4_pre_scale * (1.0f / 6.0f)));
                s_u8 = (uint8_t)__nv_cvt_float_to_fp8(sc, __NV_SATFINITE, __NV_E4M3);
                if (s_u8 == 0u && bmax * eff_fp4_pre_scale > 1e-6f) s_u8 = 1u;
                const float s_real = mg_e4m3(s_u8);
                if (s_real > 0.0f) inv_s = eff_fp4_pre_scale / s_real;
            }
            const uint32_t w =
                ((uint32_t)(uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(q0.x * inv_s, q0.y * inv_s), __NV_E2M1, cudaRoundNearest)) |
                ((uint32_t)(uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(q1.x * inv_s, q1.y * inv_s), __NV_E2M1, cudaRoundNearest) << 8) |
                ((uint32_t)(uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(q2.x * inv_s, q2.y * inv_s), __NV_E2M1, cudaRoundNearest) << 16) |
                ((uint32_t)(uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(q3.x * inv_s, q3.y * inv_s), __NV_E2M1, cudaRoundNearest) << 24);
            const uint32_t w_hi = __shfl_xor_sync(0xFFFFFFFFu, w, 1);
            if (active && ((i & 1) == 0)) {
                const int blk = i >> 1;
                *reinterpret_cast<uint2*>(next_norm_row_fp4 + (size_t)dst_r * (size_t)(D >> 1) + (size_t)blk * 8u) = make_uint2(w, w_hi);
                next_norm_row_sc[(size_t)dst_r * (size_t)(D >> 4) + (size_t)blk] = s_u8;
            }
        }
#else
        (void)do_fp4;
        (void)eff_fp4_pre_scale;
#endif
    }
}

__device__ __forceinline__ uint4 mg_rmsnorm_apply_u4(
    uint4 xv,
    int u4_idx,
    const __nv_bfloat16* __restrict__ w,
    bool centered,
    float inv_rms,
    uint4* __restrict__ ou4,
    uint4* __restrict__ oh4) {
    constexpr float kXScale = 0.0625f;
    const float2 x0 = mg_bf16x2_u32_to_f32x2(xv.x);
    const float2 x1 = mg_bf16x2_u32_to_f32x2(xv.y);
    const float2 x2 = mg_bf16x2_u32_to_f32x2(xv.z);
    const float2 x3 = mg_bf16x2_u32_to_f32x2(xv.w);
    uint4 ov;
    if (w) {
        const uint4 wv = reinterpret_cast<const uint4*>(w)[u4_idx];
        const float bias = centered ? 1.0f : 0.0f;
        const float2 w0 = mg_bf16x2_u32_to_f32x2(wv.x);
        const float2 w1 = mg_bf16x2_u32_to_f32x2(wv.y);
        const float2 w2 = mg_bf16x2_u32_to_f32x2(wv.z);
        const float2 w3 = mg_bf16x2_u32_to_f32x2(wv.w);
        ov.x = mg_pack_bf16x2(x0.x * inv_rms * (bias + w0.x), x0.y * inv_rms * (bias + w0.y));
        ov.y = mg_pack_bf16x2(x1.x * inv_rms * (bias + w1.x), x1.y * inv_rms * (bias + w1.y));
        ov.z = mg_pack_bf16x2(x2.x * inv_rms * (bias + w2.x), x2.y * inv_rms * (bias + w2.y));
        ov.w = mg_pack_bf16x2(x3.x * inv_rms * (bias + w3.x), x3.y * inv_rms * (bias + w3.y));
    } else {
        ov.x = mg_pack_bf16x2(x0.x * inv_rms, x0.y * inv_rms);
        ov.y = mg_pack_bf16x2(x1.x * inv_rms, x1.y * inv_rms);
        ov.z = mg_pack_bf16x2(x2.x * inv_rms, x2.y * inv_rms);
        ov.w = mg_pack_bf16x2(x3.x * inv_rms, x3.y * inv_rms);
    }
    if (ou4) ou4[u4_idx] = ov;
    if (oh4) {
        __half2 h[4];
        h[0] = mg_bf16x2_u32_to_h2(ov.x, kXScale);
        h[1] = mg_bf16x2_u32_to_h2(ov.y, kXScale);
        h[2] = mg_bf16x2_u32_to_h2(ov.z, kXScale);
        h[3] = mg_bf16x2_u32_to_h2(ov.w, kXScale);
        uint4 hv;
        __builtin_memcpy(&hv, h, 16);
        oh4[u4_idx] = hv;
    }
    return ov;
}

__device__ __forceinline__ uint4 mg_post_norm_res_u4(
    uint4 sv,
    int u4_idx,
    const uint4* __restrict__ pwu4,
    uint4* __restrict__ ru4,
    uint4* __restrict__ atu4,
    float inv_rms1,
    float& ss2) {
    const uint4 pwv = pwu4[u4_idx], rv = ru4[u4_idx];
    const float2 s0 = mg_bf16x2_u32_to_f32x2(sv.x), w0 = mg_bf16x2_u32_to_f32x2(pwv.x), r0 = mg_bf16x2_u32_to_f32x2(rv.x);
    const float2 s1 = mg_bf16x2_u32_to_f32x2(sv.y), w1 = mg_bf16x2_u32_to_f32x2(pwv.y), r1 = mg_bf16x2_u32_to_f32x2(rv.y);
    const float2 s2 = mg_bf16x2_u32_to_f32x2(sv.z), w2 = mg_bf16x2_u32_to_f32x2(pwv.z), r2 = mg_bf16x2_u32_to_f32x2(rv.z);
    const float2 s3 = mg_bf16x2_u32_to_f32x2(sv.w), w3 = mg_bf16x2_u32_to_f32x2(pwv.w), r3 = mg_bf16x2_u32_to_f32x2(rv.w);
    uint4 uv;
    uv.x = mg_pack_bf16x2(r0.x + s0.x * inv_rms1 * (1.0f + w0.x), r0.y + s0.y * inv_rms1 * (1.0f + w0.y));
    uv.y = mg_pack_bf16x2(r1.x + s1.x * inv_rms1 * (1.0f + w1.x), r1.y + s1.y * inv_rms1 * (1.0f + w1.y));
    uv.z = mg_pack_bf16x2(r2.x + s2.x * inv_rms1 * (1.0f + w2.x), r2.y + s2.y * inv_rms1 * (1.0f + w2.y));
    uv.w = mg_pack_bf16x2(r3.x + s3.x * inv_rms1 * (1.0f + w3.x), r3.y + s3.y * inv_rms1 * (1.0f + w3.y));
    ru4[u4_idx] = uv;
    if (atu4) atu4[u4_idx] = uv;
    const float2 u0 = mg_bf16x2_u32_to_f32x2(uv.x);
    const float2 u1 = mg_bf16x2_u32_to_f32x2(uv.y);
    const float2 u2 = mg_bf16x2_u32_to_f32x2(uv.z);
    const float2 u3 = mg_bf16x2_u32_to_f32x2(uv.w);
    ss2 = fmaf(u0.x, u0.x, fmaf(u0.y, u0.y, fmaf(u1.x, u1.x, fmaf(u1.y, u1.y, ss2))));
    ss2 = fmaf(u2.x, u2.x, fmaf(u2.y, u2.y, fmaf(u3.x, u3.x, fmaf(u3.y, u3.y, ss2))));
    return uv;
}

__device__ __forceinline__ uint4 mg_pre_norm_u4(
    uint4 uv,
    int u4_idx,
    const uint4* __restrict__ nwu4,
    float inv_rms2,
    float bias,
    uint4* __restrict__ nu4,
    uint4* __restrict__ nh4) {
    constexpr float kXScale = 0.0625f;
    const uint4 wv = nwu4[u4_idx];
    const float2 x0 = mg_bf16x2_u32_to_f32x2(uv.x), w0 = mg_bf16x2_u32_to_f32x2(wv.x);
    const float2 x1 = mg_bf16x2_u32_to_f32x2(uv.y), w1 = mg_bf16x2_u32_to_f32x2(wv.y);
    const float2 x2 = mg_bf16x2_u32_to_f32x2(uv.z), w2 = mg_bf16x2_u32_to_f32x2(wv.z);
    const float2 x3 = mg_bf16x2_u32_to_f32x2(uv.w), w3 = mg_bf16x2_u32_to_f32x2(wv.w);
    uint4 ov;
    ov.x = mg_pack_bf16x2(x0.x * inv_rms2 * (bias + w0.x), x0.y * inv_rms2 * (bias + w0.y));
    ov.y = mg_pack_bf16x2(x1.x * inv_rms2 * (bias + w1.x), x1.y * inv_rms2 * (bias + w1.y));
    ov.z = mg_pack_bf16x2(x2.x * inv_rms2 * (bias + w2.x), x2.y * inv_rms2 * (bias + w2.y));
    ov.w = mg_pack_bf16x2(x3.x * inv_rms2 * (bias + w3.x), x3.y * inv_rms2 * (bias + w3.y));
    if (nu4) nu4[u4_idx] = ov;
    if (nh4) {
        __half2 h[4];
        h[0] = mg_bf16x2_u32_to_h2(ov.x, kXScale);
        h[1] = mg_bf16x2_u32_to_h2(ov.y, kXScale);
        h[2] = mg_bf16x2_u32_to_h2(ov.z, kXScale);
        h[3] = mg_bf16x2_u32_to_h2(ov.w, kXScale);
        uint4 hv;
        __builtin_memcpy(&hv, h, 16);
        nh4[u4_idx] = hv;
    }
    return ov;
}

// L1 fast norm + inline NVFP4 swiz: 16 cols/thread = 1 NVFP4 block/thread.
// For H=6656, bdim=416 (13 warps) achieves 3 CTAs/SM (39 warps/SM vs 26 warps/SM at bdim=832),
// zero cross-lane shuffle for NVFP4 block max, 64-bit uint2 FP4 store, and LUT reciprocal scales.
__device__ __forceinline__ void mg_rmsnorm_blk16_impl(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int rows,
    int D,
    float eps,
    bool centered,
    __half* __restrict__ out_half_scaled,
    uint8_t* __restrict__ out_fp4,
    uint8_t* __restrict__ out_sc_swiz,
    int M_pad,
    int M_s_pad,
    const int32_t* __restrict__ d_real_rows) {
    const int real_rows = d_real_rows ? *d_real_rows : rows;
    const int r = blockIdx.x;
    if (r >= real_rows) {
        if (out_fp4 && out_sc_swiz) {
            mg_zero_nvfp4_swiz_row(out_fp4, out_sc_swiz, r, M_pad, M_s_pad, D);
        }
        return;
    }
    const int n_blk = D >> 4;
    const int blk = threadIdx.x;
    const bool active = (blk < n_blk);
    const uint4* xu4 = reinterpret_cast<const uint4*>(x + (size_t)r * (size_t)D);
    uint4* ou4 = out ? reinterpret_cast<uint4*>(out + (size_t)r * (size_t)D) : nullptr;
    uint4* oh4 = out_half_scaled
                     ? reinterpret_cast<uint4*>(out_half_scaled + (size_t)r * (size_t)D)
                     : nullptr;

    uint4 xv0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 xv1 = make_uint4(0u, 0u, 0u, 0u);
    float ss = 0.0f;
    if (active) {
        xv0 = xu4[blk * 2 + 0];
        xv1 = xu4[blk * 2 + 1];
        const float2 f0 = mg_bf16x2_u32_to_f32x2(xv0.x);
        const float2 f1 = mg_bf16x2_u32_to_f32x2(xv0.y);
        const float2 f2 = mg_bf16x2_u32_to_f32x2(xv0.z);
        const float2 f3 = mg_bf16x2_u32_to_f32x2(xv0.w);
        ss = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, fmaf(f1.x, f1.x, fmaf(f1.y, f1.y, ss))));
        ss = fmaf(f2.x, f2.x, fmaf(f2.y, f2.y, fmaf(f3.x, f3.x, fmaf(f3.y, f3.y, ss))));
        const float2 g0 = mg_bf16x2_u32_to_f32x2(xv1.x);
        const float2 g1 = mg_bf16x2_u32_to_f32x2(xv1.y);
        const float2 g2 = mg_bf16x2_u32_to_f32x2(xv1.z);
        const float2 g3 = mg_bf16x2_u32_to_f32x2(xv1.w);
        ss = fmaf(g0.x, g0.x, fmaf(g0.y, g0.y, fmaf(g1.x, g1.x, fmaf(g1.y, g1.y, ss))));
        ss = fmaf(g2.x, g2.x, fmaf(g2.y, g2.y, fmaf(g3.x, g3.x, fmaf(g3.y, g3.y, ss))));
    }
    __shared__ float smem[32];
    const float total_ss = mg_block_sum(ss, smem);
    const float inv_rms = rsqrtf(total_ss / (float)D + eps);

    uint4 ov0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 ov1 = make_uint4(0u, 0u, 0u, 0u);
    if (active) {
        ov0 = mg_rmsnorm_apply_u4(xv0, blk * 2 + 0, w, centered, inv_rms, ou4, oh4);
        ov1 = mg_rmsnorm_apply_u4(xv1, blk * 2 + 1, w, centered, inv_rms, ou4, oh4);
    }
    if (out_fp4 && out_sc_swiz) {
        mg_inline_quant_nvfp4_swiz_blk16(ov0, ov1, active, blk, r, D, out_fp4, out_sc_swiz);
    }
}

__global__ void __launch_bounds__(416, 3) mg_rmsnorm_blk16_416_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int rows,
    int D,
    float eps,
    bool centered,
    __half* __restrict__ out_half_scaled,
    uint8_t* __restrict__ out_fp4,
    uint8_t* __restrict__ out_sc_swiz,
    int M_pad,
    int M_s_pad,
    const int32_t* __restrict__ d_real_rows) {
    mg_rmsnorm_blk16_impl(
        x, w, out, rows, D, eps, centered, out_half_scaled,
        out_fp4, out_sc_swiz, M_pad, M_s_pad, d_real_rows);
}

__global__ void mg_rmsnorm_blk16_generic_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int rows,
    int D,
    float eps,
    bool centered,
    __half* __restrict__ out_half_scaled,
    uint8_t* __restrict__ out_fp4,
    uint8_t* __restrict__ out_sc_swiz,
    int M_pad,
    int M_s_pad,
    const int32_t* __restrict__ d_real_rows) {
    mg_rmsnorm_blk16_impl(
        x, w, out, rows, D, eps, centered, out_half_scaled,
        out_fp4, out_sc_swiz, M_pad, M_s_pad, d_real_rows);
}

__device__ __forceinline__ void mg_post_norm_res_pre_norm_blk16_impl(
    const __nv_bfloat16* __restrict__ sub_out,
    const __nv_bfloat16* __restrict__ post_w,
    __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ next_w,
    __nv_bfloat16* __restrict__ next_norm_out,
    int rows,
    int D,
    float post_eps,
    float next_eps,
    bool next_centered,
    __nv_bfloat16* __restrict__ aux_tap_out,
    __half* __restrict__ next_norm_half_scaled,
    uint8_t* __restrict__ next_norm_fp4,
    uint8_t* __restrict__ next_norm_sc_swiz,
    int M_pad,
    int M_s_pad,
    const int32_t* __restrict__ d_real_rows,
    bool last_row_only) {
    const int real_rows = d_real_rows ? *d_real_rows : rows;
    int src_r = 0;
    int dst_r = 0;
    if (last_row_only) {
        if (blockIdx.x != 0 || real_rows <= 0) return;
        src_r = real_rows - 1;
        dst_r = 0;
    } else {
        const int r = blockIdx.x;
        if (r >= real_rows) {
            if (next_norm_fp4 && next_norm_sc_swiz) {
                mg_zero_nvfp4_swiz_row(next_norm_fp4, next_norm_sc_swiz, r, M_pad, M_s_pad, D);
            }
            return;
        }
        src_r = r;
        dst_r = r;
    }

    const int n_blk = D >> 4;
    const int blk = threadIdx.x;
    const bool active = (blk < n_blk);
    const uint4* su4 = reinterpret_cast<const uint4*>(sub_out + (size_t)src_r * (size_t)D);
    const uint4* pwu4 = reinterpret_cast<const uint4*>(post_w);
    uint4* ru4 = reinterpret_cast<uint4*>(residual + (size_t)src_r * (size_t)D);
    const uint4* nwu4 = reinterpret_cast<const uint4*>(next_w);
    uint4* nu4 = next_norm_out ? reinterpret_cast<uint4*>(next_norm_out + (size_t)dst_r * (size_t)D) : nullptr;
    uint4* atu4 = aux_tap_out ? reinterpret_cast<uint4*>(aux_tap_out + (size_t)src_r * (size_t)D) : nullptr;
    uint4* nh4 = next_norm_half_scaled
                     ? reinterpret_cast<uint4*>(next_norm_half_scaled + (size_t)dst_r * (size_t)D)
                     : nullptr;

    uint4 v0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 v1 = make_uint4(0u, 0u, 0u, 0u);
    float ss1 = 0.0f;
    if (active) {
        v0 = mg_ldcs_u4(&su4[blk * 2 + 0]);
        v1 = mg_ldcs_u4(&su4[blk * 2 + 1]);
        const float2 f0 = mg_bf16x2_u32_to_f32x2(v0.x);
        const float2 f1 = mg_bf16x2_u32_to_f32x2(v0.y);
        const float2 f2 = mg_bf16x2_u32_to_f32x2(v0.z);
        const float2 f3 = mg_bf16x2_u32_to_f32x2(v0.w);
        ss1 = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, fmaf(f1.x, f1.x, fmaf(f1.y, f1.y, ss1))));
        ss1 = fmaf(f2.x, f2.x, fmaf(f2.y, f2.y, fmaf(f3.x, f3.x, fmaf(f3.y, f3.y, ss1))));
        const float2 g0 = mg_bf16x2_u32_to_f32x2(v1.x);
        const float2 g1 = mg_bf16x2_u32_to_f32x2(v1.y);
        const float2 g2 = mg_bf16x2_u32_to_f32x2(v1.z);
        const float2 g3 = mg_bf16x2_u32_to_f32x2(v1.w);
        ss1 = fmaf(g0.x, g0.x, fmaf(g0.y, g0.y, fmaf(g1.x, g1.x, fmaf(g1.y, g1.y, ss1))));
        ss1 = fmaf(g2.x, g2.x, fmaf(g2.y, g2.y, fmaf(g3.x, g3.x, fmaf(g3.y, g3.y, ss1))));
    }
    __shared__ float smem[32];
    const float total_ss1 = mg_block_sum(ss1, smem);
    const float inv_rms1 = rsqrtf(total_ss1 / (float)D + post_eps);

    float ss2 = 0.0f;
    if (active) {
        v0 = mg_post_norm_res_u4(v0, blk * 2 + 0, pwu4, ru4, atu4, inv_rms1, ss2);
        v1 = mg_post_norm_res_u4(v1, blk * 2 + 1, pwu4, ru4, atu4, inv_rms1, ss2);
    }
    const float total_ss2 = mg_block_sum(ss2, smem);
    const float inv_rms2 = rsqrtf(total_ss2 / (float)D + next_eps);
    const float bias = next_centered ? 1.0f : 0.0f;

    uint4 ov0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 ov1 = make_uint4(0u, 0u, 0u, 0u);
    if (active) {
        ov0 = mg_pre_norm_u4(v0, blk * 2 + 0, nwu4, inv_rms2, bias, nu4, nh4);
        ov1 = mg_pre_norm_u4(v1, blk * 2 + 1, nwu4, inv_rms2, bias, nu4, nh4);
    }
    if (next_norm_fp4 && next_norm_sc_swiz) {
        mg_inline_quant_nvfp4_swiz_blk16(ov0, ov1, active, blk, dst_r, D, next_norm_fp4, next_norm_sc_swiz);
    }
}

__global__ void __launch_bounds__(416, 3) mg_post_norm_res_pre_norm_blk16_416_kernel(
    const __nv_bfloat16* __restrict__ sub_out,
    const __nv_bfloat16* __restrict__ post_w,
    __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ next_w,
    __nv_bfloat16* __restrict__ next_norm_out,
    int rows,
    int D,
    float post_eps,
    float next_eps,
    bool next_centered,
    __nv_bfloat16* __restrict__ aux_tap_out,
    __half* __restrict__ next_norm_half_scaled,
    uint8_t* __restrict__ next_norm_fp4,
    uint8_t* __restrict__ next_norm_sc_swiz,
    int M_pad,
    int M_s_pad,
    const int32_t* __restrict__ d_real_rows,
    bool last_row_only) {
    mg_post_norm_res_pre_norm_blk16_impl(
        sub_out, post_w, residual, next_w, next_norm_out,
        rows, D, post_eps, next_eps, next_centered,
        aux_tap_out, next_norm_half_scaled,
        next_norm_fp4, next_norm_sc_swiz, M_pad, M_s_pad, d_real_rows, last_row_only);
}

__global__ void mg_post_norm_res_pre_norm_blk16_generic_kernel(
    const __nv_bfloat16* __restrict__ sub_out,
    const __nv_bfloat16* __restrict__ post_w,
    __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ next_w,
    __nv_bfloat16* __restrict__ next_norm_out,
    int rows,
    int D,
    float post_eps,
    float next_eps,
    bool next_centered,
    __nv_bfloat16* __restrict__ aux_tap_out,
    __half* __restrict__ next_norm_half_scaled,
    uint8_t* __restrict__ next_norm_fp4,
    uint8_t* __restrict__ next_norm_sc_swiz,
    int M_pad,
    int M_s_pad,
    const int32_t* __restrict__ d_real_rows,
    bool last_row_only) {
    mg_post_norm_res_pre_norm_blk16_impl(
        sub_out, post_w, residual, next_w, next_norm_out,
        rows, D, post_eps, next_eps, next_centered,
        aux_tap_out, next_norm_half_scaled,
        next_norm_fp4, next_norm_sc_swiz, M_pad, M_s_pad, d_real_rows, last_row_only);
}

// Unified V3: Fused Split-K reduction + register-cached post-norm + residual-add + pre-norm.
// When D/8 <= 1024 (e.g. D=6656 -> bdim=832), each thread caches its sv & uv uint4 in registers
// across Passes 1->2->3 (ZERO reload of sub_out or residual!), writes next_norm_half_scaled with
// a single 16B uint4 store, optionally quantizes directly to NVFP4 (next_norm_fp4/next_norm_sc),
// and skips dead next_norm_out BF16 write when next_norm_out == nullptr.
template <int SPLIT_K>
__global__ void mg_post_norm_res_pre_norm_splitk_kernel(
    const float* __restrict__ splitk_buf,
    float out_scale,
    const __nv_bfloat16* __restrict__ post_w,
    __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ next_w,
    __nv_bfloat16* __restrict__ next_norm_out,
    int rows,
    int D,
    float post_eps,
    float next_eps,
    bool next_centered,
    __nv_bfloat16* __restrict__ aux_tap_out,
    __half* __restrict__ next_norm_half_scaled,
    uint8_t* __restrict__ next_norm_fp4,
    uint8_t* __restrict__ next_norm_sc,
    float fp4_act_pre_scale,
    const float* __restrict__ sk_row_scale,
    float* __restrict__ next_norm_inv_alpha) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int n_u4 = D >> 3;
    const size_t mn = (size_t)rows * (size_t)D;
    const size_t row_off = (size_t)r * (size_t)D;
    const float eff_out_scale = sk_row_scale ? (out_scale * sk_row_scale[r]) : out_scale;
    const uint4* pwu4 = reinterpret_cast<const uint4*>(post_w);
    uint4* ru4 = reinterpret_cast<uint4*>(residual + row_off);
    const uint4* nwu4 = reinterpret_cast<const uint4*>(next_w);
    uint4* nu4 = next_norm_out ? reinterpret_cast<uint4*>(next_norm_out + row_off) : nullptr;
    uint4* atu4 = aux_tap_out ? reinterpret_cast<uint4*>(aux_tap_out + row_off) : nullptr;
    uint4* nhu4 = next_norm_half_scaled
                      ? reinterpret_cast<uint4*>(next_norm_half_scaled + row_off)
                      : nullptr;
    constexpr float kXScale = 0.0625f;
    const bool do_fp4 = (next_norm_fp4 != nullptr && next_norm_sc != nullptr && ((D & 15) == 0));
    const bool do_dyn_fp4 = do_fp4 && (next_norm_inv_alpha != nullptr);

    auto reduce_u4 = [&](int i) -> uint4 {
        const size_t base = row_off + (size_t)i * 8u;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
        #pragma unroll
        for (int s = 0; s < SPLIT_K; ++s) {
            const float* src = splitk_buf + (size_t)s * mn + base;
            const float4 a = *reinterpret_cast<const float4*>(src);
            const float4 b = *reinterpret_cast<const float4*>(src + 4);
            s0 += a.x; s1 += a.y; s2 += a.z; s3 += a.w;
            s4 += b.x; s5 += b.y; s6 += b.z; s7 += b.w;
        }
        uint4 sv;
        sv.x = mg_pack_bf16x2(s0 * eff_out_scale, s1 * eff_out_scale);
        sv.y = mg_pack_bf16x2(s2 * eff_out_scale, s3 * eff_out_scale);
        sv.z = mg_pack_bf16x2(s4 * eff_out_scale, s5 * eff_out_scale);
        sv.w = mg_pack_bf16x2(s6 * eff_out_scale, s7 * eff_out_scale);
        return sv;
    };

    auto store_half_u4 = [&](int i, uint4 ov) {
        if (!nhu4) return;
        __half2 h[4];
        h[0] = mg_bf16x2_u32_to_h2(ov.x, kXScale);
        h[1] = mg_bf16x2_u32_to_h2(ov.y, kXScale);
        h[2] = mg_bf16x2_u32_to_h2(ov.z, kXScale);
        h[3] = mg_bf16x2_u32_to_h2(ov.w, kXScale);
        uint4 hv;
        __builtin_memcpy(&hv, h, 16);
        nhu4[i] = hv;
    };

    __shared__ float smem[32];
    if (n_u4 <= (int)blockDim.x) {
        // Fast single-pass register-cached path (e.g. D=6656, bdim=832):
        // sv and uv stay in registers across all 3 passes!
        const int i = threadIdx.x;
        const bool active = (i < n_u4);
        uint4 sv = make_uint4(0u, 0u, 0u, 0u);
        float ss1 = 0.0f;
        if (active) {
            sv = reduce_u4(i);
            const float2 f0 = mg_bf16x2_u32_to_f32x2(sv.x);
            const float2 f1 = mg_bf16x2_u32_to_f32x2(sv.y);
            const float2 f2 = mg_bf16x2_u32_to_f32x2(sv.z);
            const float2 f3 = mg_bf16x2_u32_to_f32x2(sv.w);
            ss1 = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, fmaf(f1.x, f1.x, fmaf(f1.y, f1.y, ss1))));
            ss1 = fmaf(f2.x, f2.x, fmaf(f2.y, f2.y, fmaf(f3.x, f3.x, fmaf(f3.y, f3.y, ss1))));
        }
        const float total_ss1 = mg_block_sum(ss1, smem);
        const float inv_rms1 = rsqrtf(total_ss1 / (float)D + post_eps);

        uint4 uv = make_uint4(0u, 0u, 0u, 0u);
        float ss2 = 0.0f;
        if (active) {
            const uint4 pwv = pwu4[i], rv = ru4[i];
            const float2 s0 = mg_bf16x2_u32_to_f32x2(sv.x), w0 = mg_bf16x2_u32_to_f32x2(pwv.x), r0 = mg_bf16x2_u32_to_f32x2(rv.x);
            const float2 s1 = mg_bf16x2_u32_to_f32x2(sv.y), w1 = mg_bf16x2_u32_to_f32x2(pwv.y), r1 = mg_bf16x2_u32_to_f32x2(rv.y);
            const float2 s2 = mg_bf16x2_u32_to_f32x2(sv.z), w2 = mg_bf16x2_u32_to_f32x2(pwv.z), r2 = mg_bf16x2_u32_to_f32x2(rv.z);
            const float2 s3 = mg_bf16x2_u32_to_f32x2(sv.w), w3 = mg_bf16x2_u32_to_f32x2(pwv.w), r3 = mg_bf16x2_u32_to_f32x2(rv.w);
            uv.x = mg_pack_bf16x2(r0.x + s0.x * inv_rms1 * (1.0f + w0.x), r0.y + s0.y * inv_rms1 * (1.0f + w0.y));
            uv.y = mg_pack_bf16x2(r1.x + s1.x * inv_rms1 * (1.0f + w1.x), r1.y + s1.y * inv_rms1 * (1.0f + w1.y));
            uv.z = mg_pack_bf16x2(r2.x + s2.x * inv_rms1 * (1.0f + w2.x), r2.y + s2.y * inv_rms1 * (1.0f + w2.y));
            uv.w = mg_pack_bf16x2(r3.x + s3.x * inv_rms1 * (1.0f + w3.x), r3.y + s3.y * inv_rms1 * (1.0f + w3.y));
            ru4[i] = uv;
            if (atu4) atu4[i] = uv;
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

        uint4 ov = make_uint4(0u, 0u, 0u, 0u);
        if (active) {
            const uint4 wv = nwu4[i];
            const float2 x0 = mg_bf16x2_u32_to_f32x2(uv.x), w0 = mg_bf16x2_u32_to_f32x2(wv.x);
            const float2 x1 = mg_bf16x2_u32_to_f32x2(uv.y), w1 = mg_bf16x2_u32_to_f32x2(wv.y);
            const float2 x2 = mg_bf16x2_u32_to_f32x2(uv.z), w2 = mg_bf16x2_u32_to_f32x2(wv.z);
            const float2 x3 = mg_bf16x2_u32_to_f32x2(uv.w), w3 = mg_bf16x2_u32_to_f32x2(wv.w);
            ov.x = mg_pack_bf16x2(x0.x * inv_rms2 * (bias + w0.x), x0.y * inv_rms2 * (bias + w0.y));
            ov.y = mg_pack_bf16x2(x1.x * inv_rms2 * (bias + w1.x), x1.y * inv_rms2 * (bias + w1.y));
            ov.z = mg_pack_bf16x2(x2.x * inv_rms2 * (bias + w2.x), x2.y * inv_rms2 * (bias + w2.y));
            ov.w = mg_pack_bf16x2(x3.x * inv_rms2 * (bias + w3.x), x3.y * inv_rms2 * (bias + w3.y));
            if (nu4) nu4[i] = ov;
            store_half_u4(i, ov);
        }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
        if (do_fp4) {
            const float2 q0 = active ? mg_bf16x2_u32_to_f32x2(ov.x) : make_float2(0.0f, 0.0f);
            const float2 q1 = active ? mg_bf16x2_u32_to_f32x2(ov.y) : make_float2(0.0f, 0.0f);
            const float2 q2 = active ? mg_bf16x2_u32_to_f32x2(ov.z) : make_float2(0.0f, 0.0f);
            const float2 q3 = active ? mg_bf16x2_u32_to_f32x2(ov.w) : make_float2(0.0f, 0.0f);
            float bmax = fmaxf(
                fmaxf(fmaxf(fabsf(q0.x), fabsf(q0.y)), fmaxf(fabsf(q1.x), fabsf(q1.y))),
                fmaxf(fmaxf(fabsf(q2.x), fabsf(q2.y)), fmaxf(fabsf(q3.x), fabsf(q3.y))));
            bmax = fmaxf(bmax, __shfl_xor_sync(0xFFFFFFFFu, bmax, 1));
            float eff_fp4_pre_scale = fp4_act_pre_scale;
            if (do_dyn_fp4) {
                const float row_amax = mg_block_max(bmax, smem);
                float inv_a = 1.0f;
                eff_fp4_pre_scale = mg_dyn_nvfp4_row_alpha(row_amax, inv_a);
                if (threadIdx.x == 0) next_norm_inv_alpha[r] = inv_a;
            }
            uint8_t s_u8 = 0u;
            float inv_s = 0.0f;
            if (bmax > 0.0f) {
                const float sc = fminf(448.0f, bmax * (eff_fp4_pre_scale * (1.0f / 6.0f)));
                s_u8 = (uint8_t)__nv_cvt_float_to_fp8(sc, __NV_SATFINITE, __NV_E4M3);
                if (s_u8 == 0u && bmax * eff_fp4_pre_scale > 1e-6f) s_u8 = 1u;
                const float s_real = mg_e4m3(s_u8);
                if (s_real > 0.0f) inv_s = eff_fp4_pre_scale / s_real;
            }
            const uint32_t w =
                ((uint32_t)(uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(q0.x * inv_s, q0.y * inv_s), __NV_E2M1, cudaRoundNearest)) |
                ((uint32_t)(uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(q1.x * inv_s, q1.y * inv_s), __NV_E2M1, cudaRoundNearest) << 8) |
                ((uint32_t)(uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(q2.x * inv_s, q2.y * inv_s), __NV_E2M1, cudaRoundNearest) << 16) |
                ((uint32_t)(uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(q3.x * inv_s, q3.y * inv_s), __NV_E2M1, cudaRoundNearest) << 24);
            const uint32_t w_hi = __shfl_xor_sync(0xFFFFFFFFu, w, 1);
            if (active && ((i & 1) == 0)) {
                const int blk = i >> 1;
                *reinterpret_cast<uint2*>(next_norm_fp4 + (size_t)r * (size_t)(D >> 1) + (size_t)blk * 8u) = make_uint2(w, w_hi);
                next_norm_sc[(size_t)r * (size_t)(D >> 4) + (size_t)blk] = s_u8;
            }
        }
#else
        (void)do_fp4;
        (void)do_dyn_fp4;
        (void)fp4_act_pre_scale;
#endif
        return;
    }

    // General fallback for D > 8192
    const float bias = next_centered ? 1.0f : 0.0f;
    float ss1 = 0.0f;
    for (int i = threadIdx.x; i < n_u4; i += blockDim.x) {
        const uint4 sv = reduce_u4(i);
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
    float max_abs_uw = 0.0f;
    for (int i = threadIdx.x; i < n_u4; i += blockDim.x) {
        const uint4 sv = reduce_u4(i);
        const uint4 pwv = pwu4[i], rv = ru4[i];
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
        if (atu4) atu4[i] = uv;
        const float2 u0 = mg_bf16x2_u32_to_f32x2(uv.x);
        const float2 u1 = mg_bf16x2_u32_to_f32x2(uv.y);
        const float2 u2 = mg_bf16x2_u32_to_f32x2(uv.z);
        const float2 u3 = mg_bf16x2_u32_to_f32x2(uv.w);
        ss2 = fmaf(u0.x, u0.x, fmaf(u0.y, u0.y, fmaf(u1.x, u1.x, fmaf(u1.y, u1.y, ss2))));
        ss2 = fmaf(u2.x, u2.x, fmaf(u2.y, u2.y, fmaf(u3.x, u3.x, fmaf(u3.y, u3.y, ss2))));
        if (do_dyn_fp4) {
            const uint4 nw = nwu4[i];
            const float2 nw0 = mg_bf16x2_u32_to_f32x2(nw.x);
            const float2 nw1 = mg_bf16x2_u32_to_f32x2(nw.y);
            const float2 nw2 = mg_bf16x2_u32_to_f32x2(nw.z);
            const float2 nw3 = mg_bf16x2_u32_to_f32x2(nw.w);
            const float m0 = fmaxf(fmaxf(fabsf(u0.x * (bias + nw0.x)), fabsf(u0.y * (bias + nw0.y))),
                                   fmaxf(fabsf(u1.x * (bias + nw1.x)), fabsf(u1.y * (bias + nw1.y))));
            const float m1 = fmaxf(fmaxf(fabsf(u2.x * (bias + nw2.x)), fabsf(u2.y * (bias + nw2.y))),
                                   fmaxf(fabsf(u3.x * (bias + nw3.x)), fabsf(u3.y * (bias + nw3.y))));
            max_abs_uw = fmaxf(max_abs_uw, fmaxf(m0, m1));
        }
    }
    const float total_ss2 = mg_block_sum(ss2, smem);
    const float inv_rms2 = rsqrtf(total_ss2 / (float)D + next_eps);
    float eff_fp4_pre_scale = fp4_act_pre_scale;
    if (do_dyn_fp4) {
        const float row_amax = mg_block_max(max_abs_uw, smem) * inv_rms2 * 1.004f;
        float inv_a = 1.0f;
        eff_fp4_pre_scale = mg_dyn_nvfp4_row_alpha(row_amax, inv_a);
        if (threadIdx.x == 0) next_norm_inv_alpha[r] = inv_a;
    }

    for (int base = 0; base < n_u4; base += blockDim.x) {
        const int i = base + threadIdx.x;
        const bool active = (i < n_u4);
        uint4 ov = make_uint4(0u, 0u, 0u, 0u);
        if (active) {
            const uint4 rv = ru4[i], wv = nwu4[i];
            const float2 x0 = mg_bf16x2_u32_to_f32x2(rv.x), w0 = mg_bf16x2_u32_to_f32x2(wv.x);
            const float2 x1 = mg_bf16x2_u32_to_f32x2(rv.y), w1 = mg_bf16x2_u32_to_f32x2(wv.y);
            const float2 x2 = mg_bf16x2_u32_to_f32x2(rv.z), w2 = mg_bf16x2_u32_to_f32x2(wv.z);
            const float2 x3 = mg_bf16x2_u32_to_f32x2(rv.w), w3 = mg_bf16x2_u32_to_f32x2(wv.w);
            ov.x = mg_pack_bf16x2(x0.x * inv_rms2 * (bias + w0.x), x0.y * inv_rms2 * (bias + w0.y));
            ov.y = mg_pack_bf16x2(x1.x * inv_rms2 * (bias + w1.x), x1.y * inv_rms2 * (bias + w1.y));
            ov.z = mg_pack_bf16x2(x2.x * inv_rms2 * (bias + w2.x), x2.y * inv_rms2 * (bias + w2.y));
            ov.w = mg_pack_bf16x2(x3.x * inv_rms2 * (bias + w3.x), x3.y * inv_rms2 * (bias + w3.y));
            if (nu4) nu4[i] = ov;
            store_half_u4(i, ov);
        }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
        if (do_fp4) {
            const float2 q0 = active ? mg_bf16x2_u32_to_f32x2(ov.x) : make_float2(0.0f, 0.0f);
            const float2 q1 = active ? mg_bf16x2_u32_to_f32x2(ov.y) : make_float2(0.0f, 0.0f);
            const float2 q2 = active ? mg_bf16x2_u32_to_f32x2(ov.z) : make_float2(0.0f, 0.0f);
            const float2 q3 = active ? mg_bf16x2_u32_to_f32x2(ov.w) : make_float2(0.0f, 0.0f);
            float bmax = fmaxf(
                fmaxf(fmaxf(fabsf(q0.x), fabsf(q0.y)), fmaxf(fabsf(q1.x), fabsf(q1.y))),
                fmaxf(fmaxf(fabsf(q2.x), fabsf(q2.y)), fmaxf(fabsf(q3.x), fabsf(q3.y))));
            bmax = fmaxf(bmax, __shfl_xor_sync(0xFFFFFFFFu, bmax, 1));
            uint8_t s_u8 = 0u;
            float inv_s = 0.0f;
            if (bmax > 0.0f) {
                const float sc = fminf(448.0f, bmax * (eff_fp4_pre_scale * (1.0f / 6.0f)));
                s_u8 = (uint8_t)__nv_cvt_float_to_fp8(sc, __NV_SATFINITE, __NV_E4M3);
                if (s_u8 == 0u && bmax * eff_fp4_pre_scale > 1e-6f) s_u8 = 1u;
                const float s_real = mg_e4m3(s_u8);
                if (s_real > 0.0f) inv_s = eff_fp4_pre_scale / s_real;
            }
            const uint32_t w =
                ((uint32_t)(uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(q0.x * inv_s, q0.y * inv_s), __NV_E2M1, cudaRoundNearest)) |
                ((uint32_t)(uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(q1.x * inv_s, q1.y * inv_s), __NV_E2M1, cudaRoundNearest) << 8) |
                ((uint32_t)(uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(q2.x * inv_s, q2.y * inv_s), __NV_E2M1, cudaRoundNearest) << 16) |
                ((uint32_t)(uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(q3.x * inv_s, q3.y * inv_s), __NV_E2M1, cudaRoundNearest) << 24);
            const uint32_t w_hi = __shfl_xor_sync(0xFFFFFFFFu, w, 1);
            if (active && ((i & 1) == 0)) {
                const int blk = i >> 1;
                *reinterpret_cast<uint2*>(next_norm_fp4 + (size_t)r * (size_t)(D >> 1) + (size_t)blk * 8u) = make_uint2(w, w_hi);
                next_norm_sc[(size_t)r * (size_t)(D >> 4) + (size_t)blk] = s_u8;
            }
        }
#else
        (void)do_fp4;
        (void)eff_fp4_pre_scale;
#endif
    }
}

__global__ void mg_bf16_to_scaled_half_kernel(
    const __nv_bfloat16* __restrict__ src_bf16,
    __half* __restrict__ dst_half,
    int total_elems) {
    constexpr float kXScale = 0.0625f;
    const int total_u4 = total_elems >> 3;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total_u4) {
        const uint4 v = reinterpret_cast<const uint4*>(src_bf16)[idx];
        __half2* dst = reinterpret_cast<__half2*>(dst_half) + (size_t)idx * 4u;
        dst[0] = mg_bf16x2_u32_to_h2(v.x, kXScale);
        dst[1] = mg_bf16x2_u32_to_h2(v.y, kXScale);
        dst[2] = mg_bf16x2_u32_to_h2(v.z, kXScale);
        dst[3] = mg_bf16x2_u32_to_h2(v.w, kXScale);
    } else if (idx == total_u4) {
        for (int i = total_u4 << 3; i < total_elems; ++i) {
            dst_half[i] = __float2half_rn(mg_bf2f(src_bf16[i]) * kXScale);
        }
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

__global__ void mg_nvfp4_gemv_t1_smem_nr2_kernel(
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
    const int row0 = (blockIdx.x * warps_per_block + wid) * 2;
    if (row0 >= N) return;

    const int n_blks = K >> 4;
    const int n_pairs = K >> 5;
    const size_t fp4_stride = (size_t)(K >> 1);
    const uint8_t* wr[2];
    const uint8_t* sr[2];
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int rr = (row0 + r < N) ? (row0 + r) : (N - 1);
        wr[r] = w_fp4 + (size_t)rr * fp4_stride;
        sr[r] = w_sc + (size_t)rr * (size_t)n_blks;
    }

    float sums[2] = {0.0f, 0.0f};
    for (int p = lane; p < n_pairs; p += 32) {
        const __half2* hx0 = sh_x + (size_t)p * 16u;
        const __half2* hx1 = hx0 + 8;
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const uint4 wv = mg_nt_load_u4(wr[r] + (size_t)p * 16u);
            const float2 sc2 = mg_e4m3x2_to_f32x2(mg_nt_load_u16(sr[r] + (size_t)p * 2u));
            sums[r] += mg_dot16_nvfp4_h2(wv.x, wv.y, sc2.x, hx0);
            sums[r] += mg_dot16_nvfp4_h2(wv.z, wv.w, sc2.y, hx1);
        }
    }

    const float out_scale = global_scale * kInvXScale;
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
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

__global__ void mg_nvfp4_gemv_qkvg_t1_smem_nr2_kernel(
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
    const int g0 = (blockIdx.x * warps_per_block + wid) * 2;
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

    const uint8_t* wr[2];
    const uint8_t* sr[2];
    float gs[2];
    __nv_bfloat16* y_out[2];
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        resolve(g0 + r, wr[r], sr[r], gs[r], y_out[r]);
    }

    float sums[2] = {0.0f, 0.0f};
    for (int p = lane; p < n_pairs; p += 32) {
        const __half2* hx0 = sh_x + (size_t)p * 16u;
        const __half2* hx1 = hx0 + 8;
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const uint4 wv = mg_nt_load_u4(wr[r] + (size_t)p * 16u);
            const float2 sc2 = mg_e4m3x2_to_f32x2(mg_nt_load_u16(sr[r] + (size_t)p * 2u));
            sums[r] += mg_dot16_nvfp4_h2(wv.x, wv.y, sc2.x, hx0);
            sums[r] += mg_dot16_nvfp4_h2(wv.z, wv.w, sc2.y, hx1);
        }
    }

    #pragma unroll
    for (int r = 0; r < 2; ++r) {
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
    int bdim,
    const float* d_inv_freq = nullptr) {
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
            const float freq = d_inv_freq
                                   ? ((float)pos * d_inv_freq[d])
                                   : ((float)pos / powf(rope_theta, (float)(2 * d) / (float)HD));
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
    float qk_scale_factor,
    const float* __restrict__ d_inv_freq) {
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
        mg_head_qk_norm_rope(sh_vals, HD, pos, rope_theta, eps, qk_scale_factor, threadIdx.x, blockDim.x, d_inv_freq);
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
        mg_head_qk_norm_rope(sh_vals, HD, pos, rope_theta, eps, 1.0f, threadIdx.x, blockDim.x, d_inv_freq);
        for (int d = threadIdx.x; d < HD; d += blockDim.x) kc[d] = mg_f2bf(sh_vals[d]);
    }
}

// Fast 1-warp-per-head QK-norm + RoPE + KV write for HD == 128 (4 heads/128-thread CTA).
// Zero SMEM, zero __syncthreads(), 4x fewer CTAs, coalesced 64B loads/stores, in-register RoPE pairing.
__global__ void mg_qk_norm_rope_kv_write_fast_kernel(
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
    int kv_cap,
    float rope_theta,
    float eps,
    float qk_scale_factor,
    const float* __restrict__ d_inv_freq,
    const int32_t* __restrict__ d_real_T) {
    constexpr int HD = 128;
    const int real_T = d_real_T ? *d_real_T : T;
    const int t = blockIdx.y;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int h = blockIdx.x * 4 + wid;
    if (t >= real_T || h >= Hq + Hkv) return;

    const int start_pos = d_start_pos ? *d_start_pos : start_pos_fallback;
    const int pos = start_pos + t;

    const __nv_bfloat16* src = nullptr;
    __nv_bfloat16* dst = nullptr;
    float scale = 1.0f;
    if (h < Hq) {
        __nv_bfloat16* qr = q + ((size_t)t * (size_t)Hq + (size_t)h) * (size_t)HD;
        src = qr;
        dst = qr;
        scale = qk_scale_factor;
    } else {
        const int kh = h - Hq;
        const int slot_pos = pos % kv_cap;
        const __nv_bfloat16* kr = k_in + ((size_t)t * (size_t)Hkv + (size_t)kh) * (size_t)HD;
        const __nv_bfloat16* vr = v_in + ((size_t)t * (size_t)Hkv + (size_t)kh) * (size_t)HD;
        __nv_bfloat16* kc = k_cache + ((size_t)slot_pos * (size_t)Hkv + (size_t)kh) * (size_t)HD;
        __nv_bfloat16* vc = v_cache + ((size_t)slot_pos * (size_t)Hkv + (size_t)kh) * (size_t)HD;
        if (lane < 16) {
            reinterpret_cast<uint4*>(vc)[lane] = reinterpret_cast<const uint4*>(vr)[lane];
        }
        src = kr;
        dst = kc;
        scale = 1.0f;
    }

    float v0 = mg_bf2f(src[lane + 0]);
    float v1 = mg_bf2f(src[lane + 32]);
    float v2 = mg_bf2f(src[lane + 64]);
    float v3 = mg_bf2f(src[lane + 96]);

    float ss = fmaf(v0, v0, fmaf(v1, v1, fmaf(v2, v2, v3 * v3)));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
    }
    const float inv_rms = rsqrtf(ss * (1.0f / 128.0f) + eps) * scale;
    v0 *= inv_rms;
    v1 *= inv_rms;
    v2 *= inv_rms;
    v3 *= inv_rms;

    if (rope_theta > 0.0f) {
        const float f0 = d_inv_freq
                             ? ((float)pos * d_inv_freq[lane])
                             : ((float)pos / powf(rope_theta, (float)(2 * lane) * (1.0f / 128.0f)));
        const float f1 = d_inv_freq
                             ? ((float)pos * d_inv_freq[lane + 32])
                             : ((float)pos / powf(rope_theta, (float)(2 * (lane + 32)) * (1.0f / 128.0f)));
        float s0, c0, s1, c1;
        sincosf(f0, &s0, &c0);
        sincosf(f1, &s1, &c1);
        const float r0 = v0 * c0 - v2 * s0;
        const float r2 = v2 * c0 + v0 * s0;
        const float r1 = v1 * c1 - v3 * s1;
        const float r3 = v3 * c1 + v1 * s1;
        v0 = r0;
        v1 = r1;
        v2 = r2;
        v3 = r3;
    }

    dst[lane + 0] = mg_f2bf(v0);
    dst[lane + 32] = mg_f2bf(v1);
    dst[lane + 64] = mg_f2bf(v2);
    dst[lane + 96] = mg_f2bf(v3);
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
    float qk_scale_factor,
    const float* __restrict__ d_inv_freq) {
    const int b = blockIdx.y;
    const int h = blockIdx.x;
    if (b >= B) return;
    const int pos = d_positions[b];

    extern __shared__ float sh_vals[];
    if (h < Hq) {
        __nv_bfloat16* qr = q + ((size_t)b * (size_t)Hq + (size_t)h) * (size_t)HD;
        for (int d = threadIdx.x; d < HD; d += blockDim.x) sh_vals[d] = mg_bf2f(qr[d]);
        __syncthreads();
        mg_head_qk_norm_rope(sh_vals, HD, pos, rope_theta, eps, qk_scale_factor, threadIdx.x, blockDim.x, d_inv_freq);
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
        mg_head_qk_norm_rope(sh_vals, HD, pos, rope_theta, eps, 1.0f, threadIdx.x, blockDim.x, d_inv_freq);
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

__global__ void mg_wavefit_plan_batch_kernel(
    const int32_t* __restrict__ d_positions,
    int B,
    int sliding_window,
    int sm_count,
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
    cfg.sm_count = sm_count;
    cfg.n_heads = cta_heads;
    cfg.batch_size = clamped_b;
    cfg.max_splits = max_splits;
    cfg.wave_fill_budget = wave_fill_budget;
    wavefit_plan_splits(cfg, sm_kv_lens, *d_plan);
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
    int num_splits,
    __half* __restrict__ out_half_scaled = nullptr,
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
            const uint2 z = make_uint2(0u, 0u);
            #pragma unroll
            for (int hi = 0; hi < HPW; ++hi) {
                const int h = h_base + hi;
                const size_t q_off = ((size_t)b * (size_t)Hq + (size_t)h) * (size_t)HD + (size_t)d_base;
                *reinterpret_cast<uint2*>(out + q_off) = z;
                if (out_half_scaled) {
                    *reinterpret_cast<uint2*>(out_half_scaled + q_off) = z;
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

    if (!write_partial) {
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
            if (out_half_scaled) {
                constexpr float kXScale = 0.0625f;
                __half2* oh2 = reinterpret_cast<__half2*>(out_half_scaled + q_off);
                oh2[0] = mg_bf16x2_u32_to_h2(ov.x, kXScale);
                oh2[1] = mg_bf16x2_u32_to_h2(ov.y, kXScale);
            }
        }
    } else {
        #pragma unroll
        for (int hi = 0; hi < HPW; ++hi) {
            const int h = h_base + hi;
            const size_t ml_idx = (d_plan != nullptr)
                                      ? ((size_t)split_id * (size_t)Hq + (size_t)h)
                                      : (((size_t)b * (size_t)Hq + (size_t)h) * (size_t)num_splits + (size_t)split_id);
            float4 ov = make_float4(o_reg[hi][0], o_reg[hi][1], o_reg[hi][2], o_reg[hi][3]);
            *reinterpret_cast<float4*>(partial_o + ml_idx * (size_t)HD + (size_t)d_base) = ov;
            if (lane == 0) {
                partial_m[ml_idx] = m_w[hi];
                partial_l[ml_idx] = l_w[hi];
            }
        }
    }
}

__global__ void mg_attn_gated_gqa_splitk_t1_q2_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    float* __restrict__ partial_o,
    const int32_t* __restrict__ d_positions,
    int start_pos_fallback,
    int Hq,
    int Hkv,
    int kv_cap,
    int sliding_window,
    int num_splits) {
    constexpr int HD = 128;
    constexpr int BK = 16;
    constexpr int NWARPS = 4;
    constexpr int HPW = 2;
    const int qg_total = blockIdx.x;
    const int split_id = blockIdx.y;
    if (qg_total >= Hkv * 2 || split_id >= num_splits || Hq != Hkv * 16) return;

    const int kv_head = qg_total >> 1;
    const int q_group = qg_total & 1;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int d_base = lane * 4;
    const int h_base = kv_head * 16 + q_group * 8 + wid * HPW;

    const int pos = d_positions ? *d_positions : start_pos_fallback;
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
                    const size_t ml_idx = (size_t)h * (size_t)num_splits + (size_t)split_id;
                    partial_m[ml_idx] = -FLT_MAX;
                    partial_l[ml_idx] = 0.0f;
                }
            }
        } else {
            const uint2 z = make_uint2(0u, 0u);
            #pragma unroll
            for (int hi = 0; hi < HPW; ++hi) {
                const int h = h_base + hi;
                const size_t q_off = (size_t)h * (size_t)HD + (size_t)d_base;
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
        const size_t q_off = (size_t)h * (size_t)HD + (size_t)d_base;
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
            *reinterpret_cast<uint4*>(&sh_k[tk][c8]) = *reinterpret_cast<const uint4*>(k_cache + base);
            *reinterpret_cast<uint4*>(&sh_v[tk][c8]) = *reinterpret_cast<const uint4*>(v_cache + base);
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
            const size_t q_off = (size_t)h * (size_t)HD + (size_t)d_base;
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
            const size_t ml_idx = (size_t)h * (size_t)num_splits + (size_t)split_id;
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
    int num_splits,
    __half* __restrict__ out_half_scaled = nullptr,
    uint8_t* __restrict__ out_fp4 = nullptr,
    uint8_t* __restrict__ out_sc = nullptr,
    float fp4_act_pre_scale = 1.0f,
    const WaveFitPlan* __restrict__ d_plan = nullptr) {
    constexpr int HD = 128;
    const int h = blockIdx.x;
    const int b = blockIdx.y;
    const int d = threadIdx.x;
    if (h >= Hq || b >= rows || d >= HD) return;

    float m_all = -FLT_MAX;
    float l_all = 0.0f;
    float o_all = 0.0f;
    if (d_plan != nullptr) {
        const int sp_off = d_plan->seq_split_offset[b];
        const int sp_cnt = d_plan->seq_split_count[b];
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
        const size_t base = ((size_t)b * (size_t)Hq + (size_t)h) * (size_t)num_splits;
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
    const size_t q_off = ((size_t)b * (size_t)Hq + (size_t)h) * (size_t)HD + (size_t)d;
    const float g = mg_bf2f(gate[q_off]);
    const float sig = 1.0f / (1.0f + expf(-g));
    const __nv_bfloat16 bf = mg_f2bf(val * sig);
    if (out) out[q_off] = bf;
    if (out_half_scaled) {
        constexpr float kXScale = 0.0625f;
        out_half_scaled[q_off] = __float2half_rn(mg_bf2f(bf) * kXScale);
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    if (out_fp4 && out_sc) {
        const float qv = mg_bf2f(bf);
        float bmax = fabsf(qv);
        bmax = fmaxf(bmax, __shfl_xor_sync(0xFFFFFFFFu, bmax, 1));
        bmax = fmaxf(bmax, __shfl_xor_sync(0xFFFFFFFFu, bmax, 2));
        bmax = fmaxf(bmax, __shfl_xor_sync(0xFFFFFFFFu, bmax, 4));
        bmax = fmaxf(bmax, __shfl_xor_sync(0xFFFFFFFFu, bmax, 8));
        uint8_t s_u8 = 0u;
        float inv_s = 0.0f;
        if (bmax > 0.0f) {
            const float sc = fminf(448.0f, bmax * (fp4_act_pre_scale * (1.0f / 6.0f)));
            s_u8 = (uint8_t)__nv_cvt_float_to_fp8(sc, __NV_SATFINITE, __NV_E4M3);
            if (s_u8 == 0u && bmax * fp4_act_pre_scale > 1e-6f) s_u8 = 1u;
            const float s_real = mg_e4m3(s_u8);
            if (s_real > 0.0f) inv_s = fp4_act_pre_scale / s_real;
        }
        const float qv_next = __shfl_xor_sync(0xFFFFFFFFu, qv, 1);
        const uint32_t b8 = (uint8_t)__nv_cvt_float2_to_fp4x2(
            make_float2(qv * inv_s, qv_next * inv_s), __NV_E2M1, cudaRoundNearest);
        const uint32_t b8_x2 = __shfl_xor_sync(0xFFFFFFFFu, b8, 2);
        const uint32_t p16 = b8 | (b8_x2 << 8);
        const uint32_t p16_x4 = __shfl_xor_sync(0xFFFFFFFFu, p16, 4);
        const uint32_t w = p16 | (p16_x4 << 16);
        const uint32_t w1 = __shfl_xor_sync(0xFFFFFFFFu, w, 8);
        if ((d & 15) == 0) {
            const int blk = h * 8 + (d >> 4);
            *reinterpret_cast<uint2*>(out_fp4 + (size_t)b * (size_t)(Hq * 64) + (size_t)blk * 8u) = make_uint2(w, w1);
            out_sc[(size_t)b * (size_t)(Hq * 8) + (size_t)blk] = s_u8;
        }
    }
#else
    (void)out_fp4; (void)out_sc; (void)fp4_act_pre_scale;
#endif
}

static __device__ __forceinline__ void mg_t1_q16_online_softmax_step(
    float q0, float q1, float q2, float q3, float scale,
    uint2 kv, uint2 vv,
    float& m_w, float& l_w,
    float& o0, float& o1, float& o2, float& o3) {
    const float2 kf0 = mg_bf16x2_u32_to_f32x2(kv.x);
    const float2 kf1 = mg_bf16x2_u32_to_f32x2(kv.y);
    const float2 vf0 = mg_bf16x2_u32_to_f32x2(vv.x);
    const float2 vf1 = mg_bf16x2_u32_to_f32x2(vv.y);
    float dot = fmaf(q0, kf0.x, fmaf(q1, kf0.y, fmaf(q2, kf1.x, q3 * kf1.y)));
    dot = mg_warp_sum(dot) * scale;
    if (l_w > 0.0f && dot <= m_w && isfinite(m_w)) {
        const float p = expf(dot - m_w);
        l_w = l_w + p;
        o0 = fmaf(p, vf0.x, o0);
        o1 = fmaf(p, vf0.y, o1);
        o2 = fmaf(p, vf1.x, o2);
        o3 = fmaf(p, vf1.y, o3);
    } else if (l_w > 0.0f && dot > m_w && isfinite(dot)) {
        const float alpha = expf(m_w - dot);
        l_w = l_w * alpha + 1.0f;
        o0 = fmaf(1.0f, vf0.x, __fmul_rn(o0, alpha));
        o1 = fmaf(1.0f, vf0.y, __fmul_rn(o1, alpha));
        o2 = fmaf(1.0f, vf1.x, __fmul_rn(o2, alpha));
        o3 = fmaf(1.0f, vf1.y, __fmul_rn(o3, alpha));
        m_w = dot;
    } else {
        const float m_new = fmaxf(m_w, dot);
        const float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
        const float p = expf(dot - m_new);
        l_w = l_w * alpha + p;
        o0 = fmaf(p, vf0.x, o0 * alpha);
        o1 = fmaf(p, vf0.y, o1 * alpha);
        o2 = fmaf(p, vf1.x, o2 * alpha);
        o3 = fmaf(p, vf1.y, o3 * alpha);
        m_w = m_new;
    }
}

__global__ __launch_bounds__(32, 16) void mg_attn_gated_gqa_splitk_t1_q16_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    float* __restrict__ partial_o,
    const int32_t* __restrict__ d_positions,
    int start_pos_fallback,
    int Hq,
    int Hkv,
    int kv_cap,
    int sliding_window,
    int num_splits) {
    constexpr int HD = 128;
    constexpr int BK = 16;
    const int h = blockIdx.x;
    const int split_id = blockIdx.y;
    if (h >= Hq || split_id >= num_splits || Hkv <= 0 || Hq != Hkv * 16 || kv_cap <= 0) return;

    const int kv_head = h >> 4;
    const int lane = threadIdx.x;
    const int d_base = lane * 4;

    const int pos = d_positions ? *d_positions : start_pos_fallback;
    const int k_all_start = (sliding_window > 0 && pos >= sliding_window) ? (pos - sliding_window + 1) : 0;
    const int k_all_end = (pos >= 0) ? (pos + 1) : 0;
    const int total_k = (k_all_end > k_all_start) ? (k_all_end - k_all_start) : 0;
    const int raw_chunk = (total_k + num_splits - 1) / num_splits;
    const int aligned_chunk = (raw_chunk + BK - 1) & ~(BK - 1);
    const int chunk = (aligned_chunk > 0) ? aligned_chunk : BK;
    const int k_begin = k_all_start + split_id * chunk;
    const int k_end = (k_begin + chunk < k_all_end) ? (k_begin + chunk) : k_all_end;

    const size_t q_off = (size_t)h * (size_t)HD + (size_t)d_base;
    if (k_begin >= k_end) {
        if (num_splits > 1) {
            if (lane == 0) {
                const size_t ml_idx = (size_t)h * (size_t)num_splits + (size_t)split_id;
                partial_m[ml_idx] = -FLT_MAX;
                partial_l[ml_idx] = 0.0f;
            }
        } else {
            *reinterpret_cast<uint2*>(out + q_off) = make_uint2(0u, 0u);
        }
        return;
    }

    const float scale = rsqrtf((float)HD);
    const uint2 qv = __ldg(reinterpret_cast<const uint2*>(q + q_off));
    const float2 qf0 = mg_bf16x2_u32_to_f32x2(qv.x);
    const float2 qf1 = mg_bf16x2_u32_to_f32x2(qv.y);
    const float q0 = qf0.x, q1 = qf0.y, q2 = qf1.x, q3 = qf1.y;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float m_w = -FLT_MAX;
    float l_w = 0.0f;

    const size_t head_d_off = (size_t)kv_head * (size_t)HD + (size_t)d_base;
    const size_t row_stride = (size_t)Hkv * (size_t)HD;
    int slot_k = k_begin % kv_cap;
    int k = k_begin;
    for (; k + 3 < k_end; k += 4) {
        const int s0 = slot_k;
        int s1 = s0 + 1; if (s1 == kv_cap) s1 = 0;
        int s2 = s1 + 1; if (s2 == kv_cap) s2 = 0;
        int s3 = s2 + 1; if (s3 == kv_cap) s3 = 0;
        slot_k = s3 + 1; if (slot_k == kv_cap) slot_k = 0;

        const size_t off0 = (size_t)s0 * row_stride + head_d_off;
        const size_t off1 = (size_t)s1 * row_stride + head_d_off;
        const size_t off2 = (size_t)s2 * row_stride + head_d_off;
        const size_t off3 = (size_t)s3 * row_stride + head_d_off;

        const uint2 kv0 = __ldg(reinterpret_cast<const uint2*>(k_cache + off0));
        const uint2 vv0 = __ldg(reinterpret_cast<const uint2*>(v_cache + off0));
        const uint2 kv1 = __ldg(reinterpret_cast<const uint2*>(k_cache + off1));
        const uint2 vv1 = __ldg(reinterpret_cast<const uint2*>(v_cache + off1));
        const uint2 kv2 = __ldg(reinterpret_cast<const uint2*>(k_cache + off2));
        const uint2 vv2 = __ldg(reinterpret_cast<const uint2*>(v_cache + off2));
        const uint2 kv3 = __ldg(reinterpret_cast<const uint2*>(k_cache + off3));
        const uint2 vv3 = __ldg(reinterpret_cast<const uint2*>(v_cache + off3));

        mg_t1_q16_online_softmax_step(q0, q1, q2, q3, scale, kv0, vv0, m_w, l_w, o0, o1, o2, o3);
        mg_t1_q16_online_softmax_step(q0, q1, q2, q3, scale, kv1, vv1, m_w, l_w, o0, o1, o2, o3);
        mg_t1_q16_online_softmax_step(q0, q1, q2, q3, scale, kv2, vv2, m_w, l_w, o0, o1, o2, o3);
        mg_t1_q16_online_softmax_step(q0, q1, q2, q3, scale, kv3, vv3, m_w, l_w, o0, o1, o2, o3);
    }
    for (; k < k_end; ++k) {
        const size_t off = (size_t)slot_k * row_stride + head_d_off;
        if (++slot_k == kv_cap) slot_k = 0;
        const uint2 kv = __ldg(reinterpret_cast<const uint2*>(k_cache + off));
        const uint2 vv = __ldg(reinterpret_cast<const uint2*>(v_cache + off));
        mg_t1_q16_online_softmax_step(q0, q1, q2, q3, scale, kv, vv, m_w, l_w, o0, o1, o2, o3);
    }

    if (num_splits == 1) {
        const float inv_l = (l_w > 0.0f) ? (1.0f / l_w) : 0.0f;
        const uint2 gv = __ldg(reinterpret_cast<const uint2*>(gate + q_off));
        const float2 gf0 = mg_bf16x2_u32_to_f32x2(gv.x);
        const float2 gf1 = mg_bf16x2_u32_to_f32x2(gv.y);
        const float s0 = 1.0f / (1.0f + expf(-gf0.x));
        const float s1 = 1.0f / (1.0f + expf(-gf0.y));
        const float s2 = 1.0f / (1.0f + expf(-gf1.x));
        const float s3 = 1.0f / (1.0f + expf(-gf1.y));
        uint2 ov;
        ov.x = mg_pack_bf16x2((o0 * inv_l) * s0, (o1 * inv_l) * s1);
        ov.y = mg_pack_bf16x2((o2 * inv_l) * s2, (o3 * inv_l) * s3);
        *reinterpret_cast<uint2*>(out + q_off) = ov;
    } else {
        const size_t ml_idx = (size_t)h * (size_t)num_splits + (size_t)split_id;
        *reinterpret_cast<float4*>(partial_o + ml_idx * (size_t)HD + (size_t)d_base) =
            make_float4(o0, o1, o2, o3);
        if (lane == 0) {
            partial_m[ml_idx] = m_w;
            partial_l[ml_idx] = l_w;
        }
    }
}

__global__ void mg_attn_gated_splitk_merge_t1_fast_kernel(
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    const float* __restrict__ partial_o,
    const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16* __restrict__ out,
    int Hq,
    int num_splits) {
    constexpr int HD = 128;
    const int h = blockIdx.x;
    const int d = threadIdx.x;
    if (h >= Hq || d >= HD || num_splits <= 0 || num_splits > kMgAttnT1FastMaxSplits) return;

    const size_t base = (size_t)h * (size_t)num_splits;
    __shared__ float sh_m[kMgAttnT1FastMaxSplits];
    __shared__ float sh_l[kMgAttnT1FastMaxSplits];
    __shared__ float sh_fac[kMgAttnT1FastMaxSplits];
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
        const bool even_n = ((N & 1) == 0);
        if (group < M) {
            if (gn0 + 1 < N && even_n) {
                *reinterpret_cast<uint32_t*>(C + (size_t)group * (size_t)N + (size_t)gn0) =
                    mg_pack_bf16x2(acc[0] * out_scale, acc[1] * out_scale);
            } else {
                if (gn0 < N) C[(size_t)group * (size_t)N + (size_t)gn0] = mg_f2bf(acc[0] * out_scale);
                if (gn0 + 1 < N) C[(size_t)group * (size_t)N + (size_t)(gn0 + 1)] = mg_f2bf(acc[1] * out_scale);
            }
        }
        if (group + 8 < M) {
            if (gn0 + 1 < N && even_n) {
                *reinterpret_cast<uint32_t*>(C + (size_t)(group + 8) * (size_t)N + (size_t)gn0) =
                    mg_pack_bf16x2(acc[2] * out_scale, acc[3] * out_scale);
            } else {
                if (gn0 < N) C[(size_t)(group + 8) * (size_t)N + (size_t)gn0] = mg_f2bf(acc[2] * out_scale);
                if (gn0 + 1 < N) C[(size_t)(group + 8) * (size_t)N + (size_t)(gn0 + 1)] = mg_f2bf(acc[3] * out_scale);
            }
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
    int MN,
    const float* __restrict__ row_scale = nullptr,
    int N = 0) {
    const int i = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
    if (i >= MN) return;
    float s0 = 0.0f;
    float s1 = 0.0f;
    #pragma unroll
    for (int k = 0; k < SPLIT_K; ++k) {
        s0 += C_part[(size_t)k * (size_t)MN + (size_t)i];
        if (i + 1 < MN) s1 += C_part[(size_t)k * (size_t)MN + (size_t)(i + 1)];
    }
    const float sc0 = (row_scale && N > 0) ? (out_scale * row_scale[i / N]) : out_scale;
    const float sc1 = (row_scale && N > 0 && i + 1 < MN) ? (out_scale * row_scale[(i + 1) / N]) : out_scale;
    if (i + 1 < MN) {
        *reinterpret_cast<uint32_t*>(C + (size_t)i) = mg_pack_bf16x2(s0 * sc0, s1 * sc1);
    } else {
        C[(size_t)i] = mg_f2bf(s0 * sc0);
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

template <int BN_WARPS, int SPLIT_K>
__global__ void mg_nvfp4_bf16_tc_gemm_coal256_pipe_kernel(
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
    __shared__ __align__(16) __half sh_A[2][BM][BK + 8];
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
    const int ld_a_row = ((lane & 8) ? 8 : 0) + (lane & 7);
    const int ld_a_col = (lane & 16) ? 8 : 0;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int n_blks = K >> 4;
    const int row_fp4_stride = K >> 1;
    const int total_a_u4 = (BM * BK) >> 3;
    const int n_steps = (k_end - k_start) / BK;

    auto load_a_tile = [&](int stage, int k0) {
        for (int idx = threadIdx.x; idx < total_a_u4; idx += blockDim.x) {
            const int r = idx >> 5;
            const int c8 = (idx & 31) << 3;
            __half2* dst = reinterpret_cast<__half2*>(&sh_A[stage][r][c8]);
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
    };
    auto issue_ws_tile = [&](int k0, bool init_oob) {
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int rr = p * 4 + ld_r;
            const int gn = n0 + wid * 8 + rr;
            if (gn < N) {
                mg_cp_async_cg_16(
                    &sh_W[wid][rr][ld_c],
                    w_fp4 + (size_t)gn * (size_t)row_fp4_stride + (size_t)(k0 >> 1) + (size_t)ld_c * 16u);
            } else if (init_oob) {
                sh_W[wid][rr][ld_c] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (lane < 8) {
            const int gn = n0 + wid * 8 + lane;
            if (gn < N) {
                mg_cp_async_cg_16(
                    &sh_S[wid][lane],
                    w_sc + (size_t)gn * (size_t)n_blks + (size_t)(k0 >> 4));
            } else if (init_oob) {
                sh_S[wid][lane] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        mg_cp_async_commit();
    };

    issue_ws_tile(k_start, true);
    load_a_tile(0, k_start);
    mg_cp_async_wait_0();
    __syncthreads();

    for (int step = 0; step < n_steps; ++step) {
        const int cur = step & 1;
        const int nxt = cur ^ 1;
        const uint4 wq0 = sh_W[wid][group][tid_g];
        const uint4 wq1 = sh_W[wid][group][tid_g + 4];
        const uint4 sq = sh_S[wid][group];
        const bool has_next = (step + 1 < n_steps);
        if (has_next) {
            __syncwarp();
            issue_ws_tile(k_start + (step + 1) * BK, false);
        }

        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const uint4 wq = (half == 0) ? wq0 : wq1;
            const uint32_t s_lo = (half == 0) ? sq.x : sq.z;
            const uint32_t s_hi = (half == 0) ? sq.y : sq.w;
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const int ko = half * 128 + ks * 16;
                uint32_t a[4];
                mg_load_sh_a_m16k16(a, sh_A[cur], group, tid_g, ko, ld_a_row, ld_a_col);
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

        if (has_next) {
            load_a_tile(nxt, k_start + (step + 1) * BK);
            mg_cp_async_wait_0();
            __syncthreads();
        }
    }

    const int gn0 = n0 + wid * 8 + tid_g * 2;
    if constexpr (SPLIT_K == 1) {
        const float out_scale = global_scale * kInvXScale;
        const bool even_n = ((N & 1) == 0);
        if (group < M) {
            if (gn0 + 1 < N && even_n) {
                *reinterpret_cast<uint32_t*>(C + (size_t)group * (size_t)N + (size_t)gn0) =
                    mg_pack_bf16x2(acc[0] * out_scale, acc[1] * out_scale);
            } else {
                if (gn0 < N) C[(size_t)group * (size_t)N + (size_t)gn0] = mg_f2bf(acc[0] * out_scale);
                if (gn0 + 1 < N) C[(size_t)group * (size_t)N + (size_t)(gn0 + 1)] = mg_f2bf(acc[1] * out_scale);
            }
        }
        if (group + 8 < M) {
            if (gn0 + 1 < N && even_n) {
                *reinterpret_cast<uint32_t*>(C + (size_t)(group + 8) * (size_t)N + (size_t)gn0) =
                    mg_pack_bf16x2(acc[2] * out_scale, acc[3] * out_scale);
            } else {
                if (gn0 < N) C[(size_t)(group + 8) * (size_t)N + (size_t)gn0] = mg_f2bf(acc[2] * out_scale);
                if (gn0 + 1 < N) C[(size_t)(group + 8) * (size_t)N + (size_t)(gn0 + 1)] = mg_f2bf(acc[3] * out_scale);
            }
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

template <int BN_WARPS>
__global__ void mg_nvfp4_qkvg_tc_coal256_pipe_kernel(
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

    __shared__ __align__(16) __half sh_A[2][BM][BK + 8];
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
    const int ld_a_row = ((lane & 8) ? 8 : 0) + (lane & 7);
    const int ld_a_col = (lane & 16) ? 8 : 0;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int n_blks = K >> 4;
    const int row_fp4_stride = K >> 1;
    const int total_a_u4 = (BM * BK) >> 3;
    const int n_steps = K / BK;

    auto load_a_tile = [&](int stage, int k0) {
        for (int idx = threadIdx.x; idx < total_a_u4; idx += blockDim.x) {
            const int r = idx >> 5;
            const int c8 = (idx & 31) << 3;
            __half2* dst = reinterpret_cast<__half2*>(&sh_A[stage][r][c8]);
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
    };
    auto issue_ws_tile = [&](int k0, bool init_oob) {
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int rr = p * 4 + ld_r;
            const int gn = n0 + wid * 8 + rr;
            if (gn < N) {
                mg_cp_async_cg_16(
                    &sh_W[wid][rr][ld_c],
                    w_fp4 + (size_t)gn * (size_t)row_fp4_stride + (size_t)(k0 >> 1) + (size_t)ld_c * 16u);
            } else if (init_oob) {
                sh_W[wid][rr][ld_c] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (lane < 8) {
            const int gn = n0 + wid * 8 + lane;
            if (gn < N) {
                mg_cp_async_cg_16(
                    &sh_S[wid][lane],
                    w_sc + (size_t)gn * (size_t)n_blks + (size_t)(k0 >> 4));
            } else if (init_oob) {
                sh_S[wid][lane] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        mg_cp_async_commit();
    };

    issue_ws_tile(0, true);
    load_a_tile(0, 0);
    mg_cp_async_wait_0();
    __syncthreads();

    for (int step = 0; step < n_steps; ++step) {
        const int cur = step & 1;
        const int nxt = cur ^ 1;
        const uint4 wq0 = sh_W[wid][group][tid_g];
        const uint4 wq1 = sh_W[wid][group][tid_g + 4];
        const uint4 sq = sh_S[wid][group];
        const bool has_next = (step + 1 < n_steps);
        if (has_next) {
            __syncwarp();
            issue_ws_tile((step + 1) * BK, false);
        }

        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const uint4 wq = (half == 0) ? wq0 : wq1;
            const uint32_t s_lo = (half == 0) ? sq.x : sq.z;
            const uint32_t s_hi = (half == 0) ? sq.y : sq.w;
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const int ko = half * 128 + ks * 16;
                uint32_t a[4];
                mg_load_sh_a_m16k16(a, sh_A[cur], group, tid_g, ko, ld_a_row, ld_a_col);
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

        if (has_next) {
            load_a_tile(nxt, (step + 1) * BK);
            mg_cp_async_wait_0();
            __syncthreads();
        }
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
__global__ void mg_nvfp4_gate_up_swiglu_tc_coal256_pipe_kernel(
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

    __shared__ __align__(16) __half sh_A[2][BM][BK + 8];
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
    const int ld_a_row = ((lane & 8) ? 8 : 0) + (lane & 7);
    const int ld_a_col = (lane & 16) ? 8 : 0;

    float acc_g[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc_u[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int n_blks = K >> 4;
    const int row_fp4_stride = K >> 1;
    const int total_a_u4 = (BM * BK) >> 3;
    const int n_steps = K / BK;

    auto load_a_tile = [&](int stage, int k0) {
        for (int idx = threadIdx.x; idx < total_a_u4; idx += blockDim.x) {
            const int r = idx >> 5;
            const int c8 = (idx & 31) << 3;
            __half2* dst = reinterpret_cast<__half2*>(&sh_A[stage][r][c8]);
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
    };
    auto issue_ws_tile = [&](int k0, bool init_oob) {
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int rr = p * 4 + ld_r;
            const int gn = n0 + wid * 8 + rr;
            if (gn < inter) {
                const size_t woff = (size_t)gn * (size_t)row_fp4_stride + (size_t)(k0 >> 1) + (size_t)ld_c * 16u;
                mg_cp_async_cg_16(&sh_Wg[wid][rr][ld_c], wg_fp4 + woff);
                mg_cp_async_cg_16(&sh_Wu[wid][rr][ld_c], wu_fp4 + woff);
            } else if (init_oob) {
                sh_Wg[wid][rr][ld_c] = make_uint4(0u, 0u, 0u, 0u);
                sh_Wu[wid][rr][ld_c] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (lane < 8) {
            const int gn = n0 + wid * 8 + lane;
            if (gn < inter) {
                const size_t soff = (size_t)gn * (size_t)n_blks + (size_t)(k0 >> 4);
                mg_cp_async_cg_16(&sh_Sg[wid][lane], wg_sc + soff);
                mg_cp_async_cg_16(&sh_Su[wid][lane], wu_sc + soff);
            } else if (init_oob) {
                sh_Sg[wid][lane] = make_uint4(0u, 0u, 0u, 0u);
                sh_Su[wid][lane] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        mg_cp_async_commit();
    };

    issue_ws_tile(0, true);
    load_a_tile(0, 0);
    mg_cp_async_wait_0();
    __syncthreads();

    for (int step = 0; step < n_steps; ++step) {
        const int cur = step & 1;
        const int nxt = cur ^ 1;
        const uint4 wqg0 = sh_Wg[wid][group][tid_g];
        const uint4 wqg1 = sh_Wg[wid][group][tid_g + 4];
        const uint4 wqu0 = sh_Wu[wid][group][tid_g];
        const uint4 wqu1 = sh_Wu[wid][group][tid_g + 4];
        const uint4 sqg = sh_Sg[wid][group];
        const uint4 squ = sh_Su[wid][group];
        const bool has_next = (step + 1 < n_steps);
        if (has_next) {
            __syncwarp();
            issue_ws_tile((step + 1) * BK, false);
        }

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
                mg_load_sh_a_m16k16(a, sh_A[cur], group, tid_g, ko, ld_a_row, ld_a_col);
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

        if (has_next) {
            load_a_tile(nxt, (step + 1) * BK);
            mg_cp_async_wait_0();
            __syncthreads();
        }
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
__global__ void mg_nvfp4_lm_head_softcap_tc_coal256_pipe_kernel(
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

    __shared__ __align__(16) __half sh_A[2][BM][BK + 8];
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
    const int ld_a_row = ((lane & 8) ? 8 : 0) + (lane & 7);
    const int ld_a_col = (lane & 16) ? 8 : 0;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int n_blks = K >> 4;
    const int row_fp4_stride = K >> 1;
    const int total_a_u4 = (BM * BK) >> 3;
    const int n_steps = K / BK;

    auto load_a_tile = [&](int stage, int k0) {
        for (int idx = threadIdx.x; idx < total_a_u4; idx += blockDim.x) {
            const int r = idx >> 5;
            const int c8 = (idx & 31) << 3;
            __half2* dst = reinterpret_cast<__half2*>(&sh_A[stage][r][c8]);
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
    };
    auto issue_ws_tile = [&](int k0, bool init_oob) {
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int rr = p * 4 + ld_r;
            const int gn = n0 + wid * 8 + rr;
            if (gn < V) {
                mg_cp_async_cg_16(
                    &sh_W[wid][rr][ld_c],
                    w_fp4 + (size_t)gn * (size_t)row_fp4_stride + (size_t)(k0 >> 1) + (size_t)ld_c * 16u);
            } else if (init_oob) {
                sh_W[wid][rr][ld_c] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (lane < 8) {
            const int gn = n0 + wid * 8 + lane;
            if (gn < V) {
                mg_cp_async_cg_16(
                    &sh_S[wid][lane],
                    w_sc + (size_t)gn * (size_t)n_blks + (size_t)(k0 >> 4));
            } else if (init_oob) {
                sh_S[wid][lane] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        mg_cp_async_commit();
    };

    issue_ws_tile(0, true);
    load_a_tile(0, 0);
    mg_cp_async_wait_0();
    __syncthreads();

    for (int step = 0; step < n_steps; ++step) {
        const int cur = step & 1;
        const int nxt = cur ^ 1;
        const uint4 wq0 = sh_W[wid][group][tid_g];
        const uint4 wq1 = sh_W[wid][group][tid_g + 4];
        const uint4 sq = sh_S[wid][group];
        const bool has_next = (step + 1 < n_steps);
        if (has_next) {
            __syncwarp();
            issue_ws_tile((step + 1) * BK, false);
        }

        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const uint4 wq = (half == 0) ? wq0 : wq1;
            const uint32_t s_lo = (half == 0) ? sq.x : sq.z;
            const uint32_t s_hi = (half == 0) ? sq.y : sq.w;
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const int ko = half * 128 + ks * 16;
                uint32_t a[4];
                mg_load_sh_a_m16k16(a, sh_A[cur], group, tid_g, ko, ld_a_row, ld_a_col);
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

        if (has_next) {
            load_a_tile(nxt, (step + 1) * BK);
            mg_cp_async_wait_0();
            __syncthreads();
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

// ============================================================================
// C1 Wave 3 Lever W3A: COAL256_V2 (100% exact W4A16, padded sh_W[..][8][9],
// pre-scaled half A via overlapped cp.async.cg, wave-matched SK=4/2).
// ============================================================================
template <int BN_WARPS, int SPLIT_K>
__global__ void mg_nvfp4_bf16_tc_gemm_coal256_v2_kernel(
    const __half* __restrict__ A_half,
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
    constexpr float kInvXScale = 16.0f;
    // Static SMEM (BN_WARPS=6): 16,896 + 6,912 + 768 = 24,576 B (24.0 KiB <= 48 KiB)
    __shared__ __align__(16) __half sh_A[2][BM][BK + 8];
    __shared__ __align__(16) uint4 sh_W[BN_WARPS][8][9];
    __shared__ __align__(16) uint4 sh_S[BN_WARPS][8];

    const int n0 = blockIdx.x * BN;
    const int sk = blockIdx.y;
    const int total_tiles = K / BK;
    const int tiles_per_sk = (total_tiles + SPLIT_K - 1) / SPLIT_K;
    const int k_start = sk * tiles_per_sk * BK;
    const int k_end = min(K, (sk + 1) * tiles_per_sk * BK);

    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int group = lane >> 2;
    const int tid_g = lane & 3;
    const int gn0 = n0 + wid * 8 + tid_g * 2;
    if (k_start >= k_end) {
        if constexpr (SPLIT_K > 1) {
            float* out_sk = C_part + (size_t)sk * (size_t)M * (size_t)N;
            if (group < M) {
                if (gn0 < N) out_sk[(size_t)group * (size_t)N + (size_t)gn0] = 0.0f;
                if (gn0 + 1 < N) out_sk[(size_t)group * (size_t)N + (size_t)(gn0 + 1)] = 0.0f;
            }
            if (group + 8 < M) {
                if (gn0 < N) out_sk[(size_t)(group + 8) * (size_t)N + (size_t)gn0] = 0.0f;
                if (gn0 + 1 < N) out_sk[(size_t)(group + 8) * (size_t)N + (size_t)(gn0 + 1)] = 0.0f;
            }
        }
        return;
    }

    const int quad_base = group << 2;
    const int ld_r = lane >> 3;
    const int ld_c = lane & 7;
    const int shift = tid_g * 8;
    const int ld_a_row = ((lane & 8) ? 8 : 0) + (lane & 7);
    const int ld_a_col = (lane & 16) ? 8 : 0;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int n_blks = K >> 4;
    const int row_fp4_stride = K >> 1;
    const int total_a_u4 = (BM * BK) >> 3;
    const int n_steps = (k_end - k_start) / BK;

    auto issue_a_tile = [&](int stage, int k0, bool init_oob) {
        for (int idx = threadIdx.x; idx < total_a_u4; idx += blockDim.x) {
            const int r = idx >> 5;
            const int c8 = (idx & 31) << 3;
            if (r < M) {
                mg_cp_async_cg_16(&sh_A[stage][r][c8], A_half + (size_t)r * (size_t)K + (size_t)(k0 + c8));
            } else if (init_oob) {
                *reinterpret_cast<uint4*>(&sh_A[stage][r][c8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };
    auto issue_ws_tile = [&](int k0, bool init_oob) {
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int rr = p * 4 + ld_r;
            const int gn = n0 + wid * 8 + rr;
            if (gn < N) {
                mg_cp_async_cg_16(
                    &sh_W[wid][rr][ld_c],
                    w_fp4 + (size_t)gn * (size_t)row_fp4_stride + (size_t)(k0 >> 1) + (size_t)ld_c * 16u);
            } else if (init_oob) {
                sh_W[wid][rr][ld_c] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (lane < 8) {
            const int gn = n0 + wid * 8 + lane;
            if (gn < N) {
                mg_cp_async_cg_16(
                    &sh_S[wid][lane],
                    w_sc + (size_t)gn * (size_t)n_blks + (size_t)(k0 >> 4));
            } else if (init_oob) {
                sh_S[wid][lane] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    issue_a_tile(0, k_start, true);
    issue_ws_tile(k_start, true);
    mg_cp_async_commit();
    mg_cp_async_wait_0();
    __syncthreads();

    for (int step = 0; step < n_steps; ++step) {
        const int cur = step & 1;
        const int nxt = cur ^ 1;
        const uint4 wq0 = sh_W[wid][group][tid_g];
        const uint4 wq1 = sh_W[wid][group][tid_g + 4];
        const uint4 sq = sh_S[wid][group];
        const bool has_next = (step + 1 < n_steps);
        if (has_next) {
            __syncwarp();
            issue_a_tile(nxt, k_start + (step + 1) * BK, step == 0);
            issue_ws_tile(k_start + (step + 1) * BK, false);
            mg_cp_async_commit();
        }

        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const uint4 wq = (half == 0) ? wq0 : wq1;
            const uint32_t s_lo = (half == 0) ? sq.x : sq.z;
            const uint32_t s_hi = (half == 0) ? sq.y : sq.w;
            #pragma unroll
            for (int kp = 0; kp < 4; ++kp) {
                const uint32_t sw = (kp < 2) ? s_lo : s_hi;
                const uint16_t s16 = (kp & 1) ? (uint16_t)(sw >> 16) : (uint16_t)(sw & 0xFFFFu);
                __half2 sc_pair[2];
                mg_e4m3x2_to_h2_pair(s16, sc_pair[0], sc_pair[1]);
                const int src_lane = quad_base | kp;
                #pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int ks = (kp << 1) | sub;
                    const int ko = half * 128 + ks * 16;
                    uint32_t a[4];
                    mg_load_sh_a_m16k16(a, sh_A[cur], group, tid_g, ko, ld_a_row, ld_a_col);
                    const uint32_t w_lo = __shfl_sync(0xFFFFFFFFu, sub ? wq.z : wq.x, src_lane);
                    const uint32_t w_hi = __shfl_sync(0xFFFFFFFFu, sub ? wq.w : wq.y, src_lane);
                    const __half2 sc2 = sc_pair[sub];
                    const __half2 h0 = __hmul2(mg_e2m1x2_to_h2((w_lo >> shift) & 0xFFu), sc2);
                    const __half2 h1 = __hmul2(mg_e2m1x2_to_h2((w_hi >> shift) & 0xFFu), sc2);
                    uint32_t b[2];
                    __builtin_memcpy(&b[0], &h0, 4);
                    __builtin_memcpy(&b[1], &h1, 4);
                    mg_mma_m16n8k16_f16(acc, a, b, acc);
                }
            }
        }

        if (has_next) {
            mg_cp_async_wait_0();
            __syncthreads();
        }
    }

    if constexpr (SPLIT_K == 1) {
        const float out_scale = global_scale * kInvXScale;
        const bool even_n = ((N & 1) == 0);
        if (group < M) {
            if (gn0 + 1 < N && even_n) {
                *reinterpret_cast<uint32_t*>(C + (size_t)group * (size_t)N + (size_t)gn0) =
                    mg_pack_bf16x2(acc[0] * out_scale, acc[1] * out_scale);
            } else {
                if (gn0 < N) C[(size_t)group * (size_t)N + (size_t)gn0] = mg_f2bf(acc[0] * out_scale);
                if (gn0 + 1 < N) C[(size_t)group * (size_t)N + (size_t)(gn0 + 1)] = mg_f2bf(acc[1] * out_scale);
            }
        }
        if (group + 8 < M) {
            if (gn0 + 1 < N && even_n) {
                *reinterpret_cast<uint32_t*>(C + (size_t)(group + 8) * (size_t)N + (size_t)gn0) =
                    mg_pack_bf16x2(acc[2] * out_scale, acc[3] * out_scale);
            } else {
                if (gn0 < N) C[(size_t)(group + 8) * (size_t)N + (size_t)gn0] = mg_f2bf(acc[2] * out_scale);
                if (gn0 + 1 < N) C[(size_t)(group + 8) * (size_t)N + (size_t)(gn0 + 1)] = mg_f2bf(acc[3] * out_scale);
            }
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

template <int BN_WARPS, int SPLIT_K>
__global__ void mg_nvfp4_qkvg_tc_coal256_v2_kernel(
    const __half* __restrict__ A_half,
    const uint8_t* __restrict__ wq_fp4, const uint8_t* __restrict__ wq_sc, float gsq, int Nq, __nv_bfloat16* __restrict__ yq,
    const uint8_t* __restrict__ wk_fp4, const uint8_t* __restrict__ wk_sc, float gsk, int Nk, __nv_bfloat16* __restrict__ yk,
    const uint8_t* __restrict__ wv_fp4, const uint8_t* __restrict__ wv_sc, float gsv, int Nv, __nv_bfloat16* __restrict__ yv,
    const uint8_t* __restrict__ wg_fp4, const uint8_t* __restrict__ wg_sc, float gsg, int Ng, __nv_bfloat16* __restrict__ yg,
    float* __restrict__ C_part,
    int bq, int bk, int bv,
    int M,
    int K) {
    constexpr int BM = 16;
    constexpr int BK = 256;
    constexpr int BN = BN_WARPS * 8;
    constexpr float kInvXScale = 16.0f;

    const uint8_t* w_fp4;
    const uint8_t* w_sc;
    __nv_bfloat16* C;
    float* C_part_base = nullptr;
    float global_scale;
    int N;
    int n0;
    const int bx = blockIdx.x;
    const size_t sk_q_elems = (size_t)SPLIT_K * (size_t)M * (size_t)Nq;
    const size_t sk_k_elems = (size_t)SPLIT_K * (size_t)M * (size_t)Nk;
    const size_t sk_v_elems = (size_t)SPLIT_K * (size_t)M * (size_t)Nv;
    if (bx < bq) {
        w_fp4 = wq_fp4; w_sc = wq_sc; global_scale = gsq; N = Nq; C = yq; n0 = bx * BN;
        C_part_base = C_part;
    } else if (bx < bq + bk) {
        w_fp4 = wk_fp4; w_sc = wk_sc; global_scale = gsk; N = Nk; C = yk; n0 = (bx - bq) * BN;
        C_part_base = C_part ? (C_part + sk_q_elems) : nullptr;
    } else if (bx < bq + bk + bv) {
        w_fp4 = wv_fp4; w_sc = wv_sc; global_scale = gsv; N = Nv; C = yv; n0 = (bx - bq - bk) * BN;
        C_part_base = C_part ? (C_part + sk_q_elems + sk_k_elems) : nullptr;
    } else {
        w_fp4 = wg_fp4; w_sc = wg_sc; global_scale = gsg; N = Ng; C = yg; n0 = (bx - bq - bk - bv) * BN;
        C_part_base = C_part ? (C_part + sk_q_elems + sk_k_elems + sk_v_elems) : nullptr;
    }

    const int sk = blockIdx.y;
    const int total_tiles = K / BK;
    const int tiles_per_sk = (total_tiles + SPLIT_K - 1) / SPLIT_K;
    const int k_start = sk * tiles_per_sk * BK;
    const int k_end = min(K, (sk + 1) * tiles_per_sk * BK);

    // Static SMEM (BN_WARPS=6): 16,896 + 6,912 + 768 = 24,576 B (24.0 KiB <= 48 KiB)
    __shared__ __align__(16) __half sh_A[2][BM][BK + 8];
    __shared__ __align__(16) uint4 sh_W[BN_WARPS][8][9];
    __shared__ __align__(16) uint4 sh_S[BN_WARPS][8];

    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int group = lane >> 2;
    const int tid_g = lane & 3;
    const int gn0 = n0 + wid * 8 + tid_g * 2;
    if (k_start >= k_end) {
        if constexpr (SPLIT_K > 1) {
            float* out_sk = C_part_base + (size_t)sk * (size_t)M * (size_t)N;
            if (group < M) {
                if (gn0 < N) out_sk[(size_t)group * (size_t)N + (size_t)gn0] = 0.0f;
                if (gn0 + 1 < N) out_sk[(size_t)group * (size_t)N + (size_t)(gn0 + 1)] = 0.0f;
            }
            if (group + 8 < M) {
                if (gn0 < N) out_sk[(size_t)(group + 8) * (size_t)N + (size_t)gn0] = 0.0f;
                if (gn0 + 1 < N) out_sk[(size_t)(group + 8) * (size_t)N + (size_t)(gn0 + 1)] = 0.0f;
            }
        }
        return;
    }

    const int quad_base = group << 2;
    const int ld_r = lane >> 3;
    const int ld_c = lane & 7;
    const int shift = tid_g * 8;
    const int ld_a_row = ((lane & 8) ? 8 : 0) + (lane & 7);
    const int ld_a_col = (lane & 16) ? 8 : 0;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int n_blks = K >> 4;
    const int row_fp4_stride = K >> 1;
    const int total_a_u4 = (BM * BK) >> 3;
    const int n_steps = (k_end - k_start) / BK;

    auto issue_a_tile = [&](int stage, int k0, bool init_oob) {
        for (int idx = threadIdx.x; idx < total_a_u4; idx += blockDim.x) {
            const int r = idx >> 5;
            const int c8 = (idx & 31) << 3;
            if (r < M) {
                mg_cp_async_cg_16(&sh_A[stage][r][c8], A_half + (size_t)r * (size_t)K + (size_t)(k0 + c8));
            } else if (init_oob) {
                *reinterpret_cast<uint4*>(&sh_A[stage][r][c8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };
    auto issue_ws_tile = [&](int k0, bool init_oob) {
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int rr = p * 4 + ld_r;
            const int gn = n0 + wid * 8 + rr;
            if (gn < N) {
                mg_cp_async_cg_16(
                    &sh_W[wid][rr][ld_c],
                    w_fp4 + (size_t)gn * (size_t)row_fp4_stride + (size_t)(k0 >> 1) + (size_t)ld_c * 16u);
            } else if (init_oob) {
                sh_W[wid][rr][ld_c] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (lane < 8) {
            const int gn = n0 + wid * 8 + lane;
            if (gn < N) {
                mg_cp_async_cg_16(
                    &sh_S[wid][lane],
                    w_sc + (size_t)gn * (size_t)n_blks + (size_t)(k0 >> 4));
            } else if (init_oob) {
                sh_S[wid][lane] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    issue_a_tile(0, k_start, true);
    issue_ws_tile(k_start, true);
    mg_cp_async_commit();
    mg_cp_async_wait_0();
    __syncthreads();

    for (int step = 0; step < n_steps; ++step) {
        const int cur = step & 1;
        const int nxt = cur ^ 1;
        const uint4 wq0 = sh_W[wid][group][tid_g];
        const uint4 wq1 = sh_W[wid][group][tid_g + 4];
        const uint4 sq = sh_S[wid][group];
        const bool has_next = (step + 1 < n_steps);
        if (has_next) {
            __syncwarp();
            issue_a_tile(nxt, k_start + (step + 1) * BK, step == 0);
            issue_ws_tile(k_start + (step + 1) * BK, false);
            mg_cp_async_commit();
        }

        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const uint4 wq = (half == 0) ? wq0 : wq1;
            const uint32_t s_lo = (half == 0) ? sq.x : sq.z;
            const uint32_t s_hi = (half == 0) ? sq.y : sq.w;
            #pragma unroll
            for (int kp = 0; kp < 4; ++kp) {
                const uint32_t sw = (kp < 2) ? s_lo : s_hi;
                const uint16_t s16 = (kp & 1) ? (uint16_t)(sw >> 16) : (uint16_t)(sw & 0xFFFFu);
                __half2 sc_pair[2];
                mg_e4m3x2_to_h2_pair(s16, sc_pair[0], sc_pair[1]);
                const int src_lane = quad_base | kp;
                #pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int ks = (kp << 1) | sub;
                    const int ko = half * 128 + ks * 16;
                    uint32_t a[4];
                    mg_load_sh_a_m16k16(a, sh_A[cur], group, tid_g, ko, ld_a_row, ld_a_col);
                    const uint32_t w_lo = __shfl_sync(0xFFFFFFFFu, sub ? wq.z : wq.x, src_lane);
                    const uint32_t w_hi = __shfl_sync(0xFFFFFFFFu, sub ? wq.w : wq.y, src_lane);
                    const __half2 sc2 = sc_pair[sub];
                    const __half2 h0 = __hmul2(mg_e2m1x2_to_h2((w_lo >> shift) & 0xFFu), sc2);
                    const __half2 h1 = __hmul2(mg_e2m1x2_to_h2((w_hi >> shift) & 0xFFu), sc2);
                    uint32_t b[2];
                    __builtin_memcpy(&b[0], &h0, 4);
                    __builtin_memcpy(&b[1], &h1, 4);
                    mg_mma_m16n8k16_f16(acc, a, b, acc);
                }
            }
        }

        if (has_next) {
            mg_cp_async_wait_0();
            __syncthreads();
        }
    }

    if constexpr (SPLIT_K == 1) {
        const float out_scale = global_scale * kInvXScale;
        const bool even_n = ((N & 1) == 0);
        if (group < M) {
            if (gn0 + 1 < N && even_n) {
                *reinterpret_cast<uint32_t*>(C + (size_t)group * (size_t)N + (size_t)gn0) =
                    mg_pack_bf16x2(acc[0] * out_scale, acc[1] * out_scale);
            } else {
                if (gn0 < N) C[(size_t)group * (size_t)N + (size_t)gn0] = mg_f2bf(acc[0] * out_scale);
                if (gn0 + 1 < N) C[(size_t)group * (size_t)N + (size_t)(gn0 + 1)] = mg_f2bf(acc[1] * out_scale);
            }
        }
        if (group + 8 < M) {
            if (gn0 + 1 < N && even_n) {
                *reinterpret_cast<uint32_t*>(C + (size_t)(group + 8) * (size_t)N + (size_t)gn0) =
                    mg_pack_bf16x2(acc[2] * out_scale, acc[3] * out_scale);
            } else {
                if (gn0 < N) C[(size_t)(group + 8) * (size_t)N + (size_t)gn0] = mg_f2bf(acc[2] * out_scale);
                if (gn0 + 1 < N) C[(size_t)(group + 8) * (size_t)N + (size_t)(gn0 + 1)] = mg_f2bf(acc[3] * out_scale);
            }
        }
    } else {
        float* out_sk = C_part_base + (size_t)sk * (size_t)M * (size_t)N;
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
__global__ void mg_nvfp4_qkvg_splitk_reduce_kernel(
    const float* __restrict__ C_part,
    __nv_bfloat16* __restrict__ yq, float scale_q, int mn_q,
    __nv_bfloat16* __restrict__ yk, float scale_k, int mn_k,
    __nv_bfloat16* __restrict__ yv, float scale_v, int mn_v,
    __nv_bfloat16* __restrict__ yg, float scale_g, int mn_g) {
    const int pq = (mn_q + 1) >> 1;
    const int pk = (mn_k + 1) >> 1;
    const int pv = (mn_v + 1) >> 1;
    const int pg = (mn_g + 1) >> 1;
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= pq + pk + pv + pg) return;

    const float* part_base;
    __nv_bfloat16* dst;
    float out_scale;
    int mn;
    int lp;
    const size_t sk_q = (size_t)SPLIT_K * (size_t)mn_q;
    const size_t sk_k = (size_t)SPLIT_K * (size_t)mn_k;
    const size_t sk_v = (size_t)SPLIT_K * (size_t)mn_v;
    if (p < pq) {
        part_base = C_part;
        dst = yq; out_scale = scale_q; mn = mn_q; lp = p;
    } else if (p < pq + pk) {
        part_base = C_part + sk_q;
        dst = yk; out_scale = scale_k; mn = mn_k; lp = p - pq;
    } else if (p < pq + pk + pv) {
        part_base = C_part + sk_q + sk_k;
        dst = yv; out_scale = scale_v; mn = mn_v; lp = p - pq - pk;
    } else {
        part_base = C_part + sk_q + sk_k + sk_v;
        dst = yg; out_scale = scale_g; mn = mn_g; lp = p - pq - pk - pv;
    }
    const int i = lp * 2;
    float s0 = 0.0f;
    float s1 = 0.0f;
    #pragma unroll
    for (int k = 0; k < SPLIT_K; ++k) {
        s0 += part_base[(size_t)k * (size_t)mn + (size_t)i];
        if (i + 1 < mn) s1 += part_base[(size_t)k * (size_t)mn + (size_t)(i + 1)];
    }
    if (i + 1 < mn) {
        *reinterpret_cast<uint32_t*>(dst + (size_t)i) = mg_pack_bf16x2(s0 * out_scale, s1 * out_scale);
    } else {
        dst[(size_t)i] = mg_f2bf(s0 * out_scale);
    }
}

template <int BN_WARPS, int SPLIT_K = 1>
__global__ void mg_nvfp4_gate_up_swiglu_tc_coal256_v2_kernel(
    const __half* __restrict__ A_half,
    const uint8_t* __restrict__ wg_fp4, const uint8_t* __restrict__ wg_sc, float gsg,
    const uint8_t* __restrict__ wu_fp4, const uint8_t* __restrict__ wu_sc, float gsu,
    __nv_bfloat16* __restrict__ out,
    __half* __restrict__ out_half_scaled,
    float* __restrict__ splitk_buf,
    int M,
    int inter,
    int K) {
    constexpr int BM = 16;
    constexpr int BK = 256;
    constexpr int BN = BN_WARPS * 8;

    // Static SMEM (BN_WARPS=4): 16,896 + 4,608 + 4,608 + 512 + 512 = 27,136 B (26.5 KiB <= 48 KiB)
    __shared__ __align__(16) __half sh_A[2][BM][BK + 8];
    __shared__ __align__(16) uint4 sh_Wg[BN_WARPS][8][9];
    __shared__ __align__(16) uint4 sh_Wu[BN_WARPS][8][9];
    __shared__ __align__(16) uint4 sh_Sg[BN_WARPS][8];
    __shared__ __align__(16) uint4 sh_Su[BN_WARPS][8];

    const int n0 = blockIdx.x * BN;
    const int sk = (SPLIT_K > 1) ? blockIdx.y : 0;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int group = lane >> 2;
    const int tid_g = lane & 3;
    const int quad_base = group << 2;
    const int ld_r = lane >> 3;
    const int ld_c = lane & 7;
    const int shift = tid_g * 8;
    const int ld_a_row = ((lane & 8) ? 8 : 0) + (lane & 7);
    const int ld_a_col = (lane & 16) ? 8 : 0;

    const int total_steps = K / BK;
    const int steps_per_sk = (SPLIT_K > 1) ? ((total_steps + SPLIT_K - 1) / SPLIT_K) : total_steps;
    const int step_start = (SPLIT_K > 1) ? (sk * steps_per_sk) : 0;
    const int step_end = (SPLIT_K > 1) ? min(total_steps, step_start + steps_per_sk) : total_steps;
    const int n_steps = step_end - step_start;

    if constexpr (SPLIT_K > 1) {
        if (n_steps <= 0) {
            const size_t mn = (size_t)M * (size_t)inter;
            float* g_part = splitk_buf + (size_t)(2 * sk + 0) * mn;
            float* u_part = splitk_buf + (size_t)(2 * sk + 1) * mn;
            const int gn0 = n0 + wid * 8 + tid_g * 2;
            const bool aligned_sk = ((inter & 1) == 0) && ((reinterpret_cast<uintptr_t>(splitk_buf) & 7u) == 0u);
            auto zero_pair = [&](int r) {
                if (r >= M) return;
                const size_t base = (size_t)r * (size_t)inter + (size_t)gn0;
                if (gn0 + 1 < inter && aligned_sk) {
                    *reinterpret_cast<float2*>(g_part + base) = make_float2(0.0f, 0.0f);
                    *reinterpret_cast<float2*>(u_part + base) = make_float2(0.0f, 0.0f);
                } else {
                    if (gn0 < inter) { g_part[base] = 0.0f; u_part[base] = 0.0f; }
                    if (gn0 + 1 < inter) { g_part[base + 1] = 0.0f; u_part[base + 1] = 0.0f; }
                }
            };
            zero_pair(group);
            zero_pair(group + 8);
            return;
        }
    }

    float acc_g[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc_u[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int n_blks = K >> 4;
    const int row_fp4_stride = K >> 1;
    const int total_a_u4 = (BM * BK) >> 3;

    auto issue_a_tile = [&](int stage, int k0, bool init_oob) {
        for (int idx = threadIdx.x; idx < total_a_u4; idx += blockDim.x) {
            const int r = idx >> 5;
            const int c8 = (idx & 31) << 3;
            if (r < M) {
                mg_cp_async_cg_16(&sh_A[stage][r][c8], A_half + (size_t)r * (size_t)K + (size_t)(k0 + c8));
            } else if (init_oob) {
                *reinterpret_cast<uint4*>(&sh_A[stage][r][c8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };
    auto issue_ws_tile = [&](int k0, bool init_oob) {
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int rr = p * 4 + ld_r;
            const int gn = n0 + wid * 8 + rr;
            if (gn < inter) {
                const size_t woff = (size_t)gn * (size_t)row_fp4_stride + (size_t)(k0 >> 1) + (size_t)ld_c * 16u;
                mg_cp_async_cg_16(&sh_Wg[wid][rr][ld_c], wg_fp4 + woff);
                mg_cp_async_cg_16(&sh_Wu[wid][rr][ld_c], wu_fp4 + woff);
            } else if (init_oob) {
                sh_Wg[wid][rr][ld_c] = make_uint4(0u, 0u, 0u, 0u);
                sh_Wu[wid][rr][ld_c] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (lane < 8) {
            const int gn = n0 + wid * 8 + lane;
            if (gn < inter) {
                const size_t soff = (size_t)gn * (size_t)n_blks + (size_t)(k0 >> 4);
                mg_cp_async_cg_16(&sh_Sg[wid][lane], wg_sc + soff);
                mg_cp_async_cg_16(&sh_Su[wid][lane], wu_sc + soff);
            } else if (init_oob) {
                sh_Sg[wid][lane] = make_uint4(0u, 0u, 0u, 0u);
                sh_Su[wid][lane] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    issue_a_tile(0, step_start * BK, true);
    issue_ws_tile(step_start * BK, true);
    mg_cp_async_commit();
    mg_cp_async_wait_0();
    __syncthreads();

    for (int step = 0; step < n_steps; ++step) {
        const int cur = step & 1;
        const int nxt = cur ^ 1;
        const uint4 wqg0 = sh_Wg[wid][group][tid_g];
        const uint4 wqg1 = sh_Wg[wid][group][tid_g + 4];
        const uint4 wqu0 = sh_Wu[wid][group][tid_g];
        const uint4 wqu1 = sh_Wu[wid][group][tid_g + 4];
        const uint4 sqg = sh_Sg[wid][group];
        const uint4 squ = sh_Su[wid][group];
        const bool has_next = (step + 1 < n_steps);
        if (has_next) {
            __syncwarp();
            const int next_k0 = (step_start + step + 1) * BK;
            issue_a_tile(nxt, next_k0, step == 0);
            issue_ws_tile(next_k0, false);
            mg_cp_async_commit();
        }

        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const uint4 wqg = (half == 0) ? wqg0 : wqg1;
            const uint4 wqu = (half == 0) ? wqu0 : wqu1;
            const uint32_t sg_lo = (half == 0) ? sqg.x : sqg.z;
            const uint32_t sg_hi = (half == 0) ? sqg.y : sqg.w;
            const uint32_t su_lo = (half == 0) ? squ.x : squ.z;
            const uint32_t su_hi = (half == 0) ? squ.y : squ.w;
            #pragma unroll
            for (int kp = 0; kp < 4; ++kp) {
                const uint32_t sgw = (kp < 2) ? sg_lo : sg_hi;
                const uint32_t suw = (kp < 2) ? su_lo : su_hi;
                const uint16_t sg16 = (kp & 1) ? (uint16_t)(sgw >> 16) : (uint16_t)(sgw & 0xFFFFu);
                const uint16_t su16 = (kp & 1) ? (uint16_t)(suw >> 16) : (uint16_t)(suw & 0xFFFFu);
                __half2 sg_pair[2], su_pair[2];
                mg_e4m3x2_to_h2_pair(sg16, sg_pair[0], sg_pair[1]);
                mg_e4m3x2_to_h2_pair(su16, su_pair[0], su_pair[1]);
                const int src_lane = quad_base | kp;
                #pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int ks = (kp << 1) | sub;
                    const int ko = half * 128 + ks * 16;
                    uint32_t a[4];
                    mg_load_sh_a_m16k16(a, sh_A[cur], group, tid_g, ko, ld_a_row, ld_a_col);

                    const uint32_t wg_lo = __shfl_sync(0xFFFFFFFFu, sub ? wqg.z : wqg.x, src_lane);
                    const uint32_t wg_hi = __shfl_sync(0xFFFFFFFFu, sub ? wqg.w : wqg.y, src_lane);
                    const __half2 sg2 = sg_pair[sub];
                    const __half2 hg0 = __hmul2(mg_e2m1x2_to_h2((wg_lo >> shift) & 0xFFu), sg2);
                    const __half2 hg1 = __hmul2(mg_e2m1x2_to_h2((wg_hi >> shift) & 0xFFu), sg2);
                    uint32_t bg[2];
                    __builtin_memcpy(&bg[0], &hg0, 4);
                    __builtin_memcpy(&bg[1], &hg1, 4);
                    mg_mma_m16n8k16_f16(acc_g, a, bg, acc_g);

                    const uint32_t wu_lo = __shfl_sync(0xFFFFFFFFu, sub ? wqu.z : wqu.x, src_lane);
                    const uint32_t wu_hi = __shfl_sync(0xFFFFFFFFu, sub ? wqu.w : wqu.y, src_lane);
                    const __half2 su2 = su_pair[sub];
                    const __half2 hu0 = __hmul2(mg_e2m1x2_to_h2((wu_lo >> shift) & 0xFFu), su2);
                    const __half2 hu1 = __hmul2(mg_e2m1x2_to_h2((wu_hi >> shift) & 0xFFu), su2);
                    uint32_t bu[2];
                    __builtin_memcpy(&bu[0], &hu0, 4);
                    __builtin_memcpy(&bu[1], &hu1, 4);
                    mg_mma_m16n8k16_f16(acc_u, a, bu, acc_u);
                }
            }
        }

        if (has_next) {
            mg_cp_async_wait_0();
            __syncthreads();
        }
    }

    const int gn0 = n0 + wid * 8 + tid_g * 2;
    const bool even_inter = ((inter & 1) == 0);
    if constexpr (SPLIT_K == 1) {
        constexpr float kXScale = 0.0625f;
        constexpr float kInvXScale = 16.0f;
        const float gsg_s = gsg * kInvXScale;
        const float gsu_s = gsu * kInvXScale;
        auto swiglu_f = [&](float g_raw, float u_raw) -> float {
            const float g = g_raw * gsg_s;
            return (g / (1.0f + expf(-g))) * (u_raw * gsu_s);
        };

        auto store_pair = [&](int r, float g0, float u0, float g1, float u1) {
            if (r >= M) return;
            const size_t base = (size_t)r * (size_t)inter + (size_t)gn0;
            if (gn0 + 1 < inter) {
                const uint32_t packed = mg_pack_bf16x2(swiglu_f(g0, u0), swiglu_f(g1, u1));
                if (even_inter) {
                    *reinterpret_cast<uint32_t*>(out + base) = packed;
                } else {
                    const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&packed);
                    out[base] = p2->x;
                    out[base + 1] = p2->y;
                }
                if (out_half_scaled) {
                    const __half2 h2 = mg_bf16x2_u32_to_h2(packed, kXScale);
                    if (even_inter) {
                        *reinterpret_cast<__half2*>(out_half_scaled + base) = h2;
                    } else {
                        out_half_scaled[base] = __low2half(h2);
                        out_half_scaled[base + 1] = __high2half(h2);
                    }
                }
            } else if (gn0 < inter) {
                const __nv_bfloat16 bv = mg_f2bf(swiglu_f(g0, u0));
                out[base] = bv;
                if (out_half_scaled) {
                    out_half_scaled[base] = __float2half_rn(mg_bf2f(bv) * kXScale);
                }
            }
        };
        store_pair(group, acc_g[0], acc_u[0], acc_g[1], acc_u[1]);
        store_pair(group + 8, acc_g[2], acc_u[2], acc_g[3], acc_u[3]);
    } else {
        const size_t mn = (size_t)M * (size_t)inter;
        float* g_part = splitk_buf + (size_t)(2 * sk + 0) * mn;
        float* u_part = splitk_buf + (size_t)(2 * sk + 1) * mn;
        const bool aligned_sk = even_inter && ((reinterpret_cast<uintptr_t>(splitk_buf) & 7u) == 0u);
        auto store_part_pair = [&](int r, float g0, float u0, float g1, float u1) {
            if (r >= M) return;
            const size_t base = (size_t)r * (size_t)inter + (size_t)gn0;
            if (gn0 + 1 < inter && aligned_sk) {
                *reinterpret_cast<float2*>(g_part + base) = make_float2(g0, g1);
                *reinterpret_cast<float2*>(u_part + base) = make_float2(u0, u1);
            } else {
                if (gn0 < inter) { g_part[base] = g0; u_part[base] = u0; }
                if (gn0 + 1 < inter) { g_part[base + 1] = g1; u_part[base + 1] = u1; }
            }
        };
        store_part_pair(group, acc_g[0], acc_u[0], acc_g[1], acc_u[1]);
        store_part_pair(group + 8, acc_g[2], acc_u[2], acc_g[3], acc_u[3]);
    }
}

template <int SPLIT_K>
__global__ void mg_gate_up_splitk_swiglu_reduce_kernel(
    const float* __restrict__ splitk_buf,
    float gsg_s,
    float gsu_s,
    __nv_bfloat16* __restrict__ out,
    __half* __restrict__ out_half_scaled,
    int mn) {
    constexpr float kXScale = 0.0625f;
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    const int i0 = p * 2;
    if (i0 >= mn) return;
    const size_t mn_sz = (size_t)mn;
    if (i0 + 1 < mn && ((mn & 1) == 0) && ((reinterpret_cast<uintptr_t>(splitk_buf) & 7u) == 0u)) {
        float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
        #pragma unroll
        for (int s = 0; s < SPLIT_K; ++s) {
            const float2 gv = *reinterpret_cast<const float2*>(
                splitk_buf + (size_t)(2 * s + 0) * mn_sz + (size_t)i0);
            const float2 uv = *reinterpret_cast<const float2*>(
                splitk_buf + (size_t)(2 * s + 1) * mn_sz + (size_t)i0);
            g0 += gv.x; g1 += gv.y;
            u0 += uv.x; u1 += uv.y;
        }
        const float gs0 = g0 * gsg_s;
        const float gs1 = g1 * gsg_s;
        const float y0 = (gs0 / (1.0f + expf(-gs0))) * (u0 * gsu_s);
        const float y1 = (gs1 / (1.0f + expf(-gs1))) * (u1 * gsu_s);
        const uint32_t packed = mg_pack_bf16x2(y0, y1);
        if (out) *reinterpret_cast<uint32_t*>(out + i0) = packed;
        if (out_half_scaled) {
            *reinterpret_cast<__half2*>(out_half_scaled + i0) = mg_bf16x2_u32_to_h2(packed, kXScale);
        }
    } else {
        for (int k = 0; k < 2 && (i0 + k) < mn; ++k) {
            const int idx = i0 + k;
            float g = 0.0f, u = 0.0f;
            #pragma unroll
            for (int s = 0; s < SPLIT_K; ++s) {
                g += splitk_buf[(size_t)(2 * s + 0) * mn_sz + (size_t)idx];
                u += splitk_buf[(size_t)(2 * s + 1) * mn_sz + (size_t)idx];
            }
            const float gs = g * gsg_s;
            const float y = (gs / (1.0f + expf(-gs))) * (u * gsu_s);
            const __nv_bfloat16 bv = mg_f2bf(y);
            if (out) out[idx] = bv;
            if (out_half_scaled) {
                out_half_scaled[idx] = __float2half_rn(mg_bf2f(bv) * kXScale);
            }
        }
    }
}

template <int BN_WARPS>
__global__ void mg_nvfp4_lm_head_softcap_tc_coal256_v2_kernel(
    const __half* __restrict__ A_half,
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
    constexpr float kInvXScale = 16.0f;

    // Static SMEM (BN_WARPS=6): 16,896 + 6,912 + 768 = 24,576 B (24.0 KiB <= 48 KiB)
    __shared__ __align__(16) __half sh_A[2][BM][BK + 8];
    __shared__ __align__(16) uint4 sh_W[BN_WARPS][8][9];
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
    const int ld_a_row = ((lane & 8) ? 8 : 0) + (lane & 7);
    const int ld_a_col = (lane & 16) ? 8 : 0;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int n_blks = K >> 4;
    const int row_fp4_stride = K >> 1;
    const int total_a_u4 = (BM * BK) >> 3;
    const int n_steps = K / BK;

    auto issue_a_tile = [&](int stage, int k0, bool init_oob) {
        for (int idx = threadIdx.x; idx < total_a_u4; idx += blockDim.x) {
            const int r = idx >> 5;
            const int c8 = (idx & 31) << 3;
            const int gm = m0 + r;
            if (gm < M) {
                mg_cp_async_cg_16(&sh_A[stage][r][c8], A_half + (size_t)gm * (size_t)K + (size_t)(k0 + c8));
            } else if (init_oob) {
                *reinterpret_cast<uint4*>(&sh_A[stage][r][c8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };
    auto issue_ws_tile = [&](int k0, bool init_oob) {
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int rr = p * 4 + ld_r;
            const int gn = n0 + wid * 8 + rr;
            if (gn < V) {
                mg_cp_async_cg_16(
                    &sh_W[wid][rr][ld_c],
                    w_fp4 + (size_t)gn * (size_t)row_fp4_stride + (size_t)(k0 >> 1) + (size_t)ld_c * 16u);
            } else if (init_oob) {
                sh_W[wid][rr][ld_c] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (lane < 8) {
            const int gn = n0 + wid * 8 + lane;
            if (gn < V) {
                mg_cp_async_cg_16(
                    &sh_S[wid][lane],
                    w_sc + (size_t)gn * (size_t)n_blks + (size_t)(k0 >> 4));
            } else if (init_oob) {
                sh_S[wid][lane] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    issue_a_tile(0, 0, true);
    issue_ws_tile(0, true);
    mg_cp_async_commit();
    mg_cp_async_wait_0();
    __syncthreads();

    for (int step = 0; step < n_steps; ++step) {
        const int cur = step & 1;
        const int nxt = cur ^ 1;
        const uint4 wq0 = sh_W[wid][group][tid_g];
        const uint4 wq1 = sh_W[wid][group][tid_g + 4];
        const uint4 sq = sh_S[wid][group];
        const bool has_next = (step + 1 < n_steps);
        if (has_next) {
            __syncwarp();
            issue_a_tile(nxt, (step + 1) * BK, step == 0);
            issue_ws_tile((step + 1) * BK, false);
            mg_cp_async_commit();
        }

        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const uint4 wq = (half == 0) ? wq0 : wq1;
            const uint32_t s_lo = (half == 0) ? sq.x : sq.z;
            const uint32_t s_hi = (half == 0) ? sq.y : sq.w;
            #pragma unroll
            for (int kp = 0; kp < 4; ++kp) {
                const uint32_t sw = (kp < 2) ? s_lo : s_hi;
                const uint16_t s16 = (kp & 1) ? (uint16_t)(sw >> 16) : (uint16_t)(sw & 0xFFFFu);
                __half2 sc_pair[2];
                mg_e4m3x2_to_h2_pair(s16, sc_pair[0], sc_pair[1]);
                const int src_lane = quad_base | kp;
                #pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int ks = (kp << 1) | sub;
                    const int ko = half * 128 + ks * 16;
                    uint32_t a[4];
                    mg_load_sh_a_m16k16(a, sh_A[cur], group, tid_g, ko, ld_a_row, ld_a_col);
                    const uint32_t w_lo = __shfl_sync(0xFFFFFFFFu, sub ? wq.z : wq.x, src_lane);
                    const uint32_t w_hi = __shfl_sync(0xFFFFFFFFu, sub ? wq.w : wq.y, src_lane);
                    const __half2 sc2 = sc_pair[sub];
                    const __half2 h0 = __hmul2(mg_e2m1x2_to_h2((w_lo >> shift) & 0xFFu), sc2);
                    const __half2 h1 = __hmul2(mg_e2m1x2_to_h2((w_hi >> shift) & 0xFFu), sc2);
                    uint32_t b[2];
                    __builtin_memcpy(&b[0], &h0, 4);
                    __builtin_memcpy(&b[1], &h1, 4);
                    mg_mma_m16n8k16_f16(acc, a, b, acc);
                }
            }
        }

        if (has_next) {
            mg_cp_async_wait_0();
            __syncthreads();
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

    const int gm0 = m0 + group;
    const int gm1 = m0 + group + 8;
    const int gn0 = n0 + wid * 8 + tid_g * 2;
    const bool even_v = ((V & 1) == 0);
    if (gm0 < M) {
        if (gn0 + 1 < V && even_v) {
            *reinterpret_cast<float2*>(logits_out + (size_t)gm0 * (size_t)V + (size_t)gn0) =
                make_float2(finish(acc[0]), finish(acc[1]));
        } else {
            if (gn0 < V) logits_out[(size_t)gm0 * (size_t)V + (size_t)gn0] = finish(acc[0]);
            if (gn0 + 1 < V) logits_out[(size_t)gm0 * (size_t)V + (size_t)(gn0 + 1)] = finish(acc[1]);
        }
    }
    if (gm1 < M) {
        if (gn0 + 1 < V && even_v) {
            *reinterpret_cast<float2*>(logits_out + (size_t)gm1 * (size_t)V + (size_t)gn0) =
                make_float2(finish(acc[2]), finish(acc[3]));
        } else {
            if (gn0 < V) logits_out[(size_t)gm1 * (size_t)V + (size_t)gn0] = finish(acc[2]);
            if (gn0 + 1 < V) logits_out[(size_t)gm1 * (size_t)V + (size_t)(gn0 + 1)] = finish(acc[3]);
        }
    }
}

// ============================================================================
// C1 Wave 3 Lever W3C: Fused Greedy lm_head -> Argmax (exact lower-index tie
// breaking, skips tanhf and 12.93 MB FP32 logit write).
// ============================================================================
template <int BN_WARPS, bool USE_HALF_A>
__global__ void mg_nvfp4_lm_head_argmax_stage1_kernel(
    const __nv_bfloat16* __restrict__ A_bf16,
    const __half* __restrict__ A_half,
    const uint8_t* __restrict__ w_fp4,
    const uint8_t* __restrict__ w_sc,
    float* __restrict__ d_part_v,
    int32_t* __restrict__ d_part_i,
    int M,
    int V,
    int K) {
    constexpr int BM = 16;
    constexpr int BK = 256;
    constexpr int BN = BN_WARPS * 8;
    constexpr float kXScale = 0.0625f;

    // Static SMEM (BN_WARPS=6): 16,896 + 6,912 + 768 + 384 + 384 = 25,344 B (24.75 KiB <= 48 KiB)
    __shared__ __align__(16) __half sh_A[2][BM][BK + 8];
    __shared__ __align__(16) uint4 sh_W[BN_WARPS][8][9];
    __shared__ __align__(16) uint4 sh_S[BN_WARPS][8];
    __shared__ float sm_max_v[BM][BN_WARPS];
    __shared__ int32_t sm_max_i[BM][BN_WARPS];

    const int n0 = blockIdx.x * BN;
    const int num_blocks_v = gridDim.x;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int group = lane >> 2;
    const int tid_g = lane & 3;
    const int quad_base = group << 2;
    const int ld_r = lane >> 3;
    const int ld_c = lane & 7;
    const int shift = tid_g * 8;
    const int ld_a_row = ((lane & 8) ? 8 : 0) + (lane & 7);
    const int ld_a_col = (lane & 16) ? 8 : 0;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int n_blks = K >> 4;
    const int row_fp4_stride = K >> 1;
    const int total_a_u4 = (BM * BK) >> 3;
    const int n_steps = K / BK;

    auto issue_a_tile = [&](int stage, int k0, bool init_oob) {
        if constexpr (USE_HALF_A) {
            for (int idx = threadIdx.x; idx < total_a_u4; idx += blockDim.x) {
                const int r = idx >> 5;
                const int c8 = (idx & 31) << 3;
                if (r < M) {
                    mg_cp_async_cg_16(&sh_A[stage][r][c8], A_half + (size_t)r * (size_t)K + (size_t)(k0 + c8));
                } else if (init_oob) {
                    *reinterpret_cast<uint4*>(&sh_A[stage][r][c8]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        } else {
            for (int idx = threadIdx.x; idx < total_a_u4; idx += blockDim.x) {
                const int r = idx >> 5;
                const int c8 = (idx & 31) << 3;
                __half2* dst = reinterpret_cast<__half2*>(&sh_A[stage][r][c8]);
                if (r < M && k0 + c8 < K) {
                    const uint4 v = *reinterpret_cast<const uint4*>(A_bf16 + (size_t)r * (size_t)K + (size_t)(k0 + c8));
                    dst[0] = mg_bf16x2_u32_to_h2(v.x, kXScale);
                    dst[1] = mg_bf16x2_u32_to_h2(v.y, kXScale);
                    dst[2] = mg_bf16x2_u32_to_h2(v.z, kXScale);
                    dst[3] = mg_bf16x2_u32_to_h2(v.w, kXScale);
                } else if (init_oob) {
                    *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
    };
    auto issue_ws_tile = [&](int k0, bool init_oob) {
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int rr = p * 4 + ld_r;
            const int gn = n0 + wid * 8 + rr;
            if (gn < V) {
                mg_cp_async_cg_16(
                    &sh_W[wid][rr][ld_c],
                    w_fp4 + (size_t)gn * (size_t)row_fp4_stride + (size_t)(k0 >> 1) + (size_t)ld_c * 16u);
            } else if (init_oob) {
                sh_W[wid][rr][ld_c] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (lane < 8) {
            const int gn = n0 + wid * 8 + lane;
            if (gn < V) {
                mg_cp_async_cg_16(
                    &sh_S[wid][lane],
                    w_sc + (size_t)gn * (size_t)n_blks + (size_t)(k0 >> 4));
            } else if (init_oob) {
                sh_S[wid][lane] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    if constexpr (USE_HALF_A) {
        issue_a_tile(0, 0, true);
        issue_ws_tile(0, true);
        mg_cp_async_commit();
        mg_cp_async_wait_0();
        __syncthreads();
    } else {
        issue_ws_tile(0, true);
        mg_cp_async_commit();
        issue_a_tile(0, 0, true);
        mg_cp_async_wait_0();
        __syncthreads();
    }

    for (int step = 0; step < n_steps; ++step) {
        const int cur = step & 1;
        const int nxt = cur ^ 1;
        const uint4 wq0 = sh_W[wid][group][tid_g];
        const uint4 wq1 = sh_W[wid][group][tid_g + 4];
        const uint4 sq = sh_S[wid][group];
        const bool has_next = (step + 1 < n_steps);
        if (has_next) {
            __syncwarp();
            if constexpr (USE_HALF_A) {
                issue_a_tile(nxt, (step + 1) * BK, step == 0);
            }
            issue_ws_tile((step + 1) * BK, false);
            mg_cp_async_commit();
        }

        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const uint4 wq = (half == 0) ? wq0 : wq1;
            const uint32_t s_lo = (half == 0) ? sq.x : sq.z;
            const uint32_t s_hi = (half == 0) ? sq.y : sq.w;
            #pragma unroll
            for (int kp = 0; kp < 4; ++kp) {
                const uint32_t sw = (kp < 2) ? s_lo : s_hi;
                const uint16_t s16 = (kp & 1) ? (uint16_t)(sw >> 16) : (uint16_t)(sw & 0xFFFFu);
                __half2 sc_pair[2];
                mg_e4m3x2_to_h2_pair(s16, sc_pair[0], sc_pair[1]);
                const int src_lane = quad_base | kp;
                #pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int ks = (kp << 1) | sub;
                    const int ko = half * 128 + ks * 16;
                    uint32_t a[4];
                    mg_load_sh_a_m16k16(a, sh_A[cur], group, tid_g, ko, ld_a_row, ld_a_col);
                    const uint32_t w_lo = __shfl_sync(0xFFFFFFFFu, sub ? wq.z : wq.x, src_lane);
                    const uint32_t w_hi = __shfl_sync(0xFFFFFFFFu, sub ? wq.w : wq.y, src_lane);
                    const __half2 sc2 = sc_pair[sub];
                    const __half2 h0 = __hmul2(mg_e2m1x2_to_h2((w_lo >> shift) & 0xFFu), sc2);
                    const __half2 h1 = __hmul2(mg_e2m1x2_to_h2((w_hi >> shift) & 0xFFu), sc2);
                    uint32_t b[2];
                    __builtin_memcpy(&b[0], &h0, 4);
                    __builtin_memcpy(&b[1], &h1, 4);
                    mg_mma_m16n8k16_f16(acc, a, b, acc);
                }
            }
        }

        if (has_next) {
            if constexpr (!USE_HALF_A) {
                issue_a_tile(nxt, (step + 1) * BK, step == 0);
            }
            mg_cp_async_wait_0();
            __syncthreads();
        }
    }

    const int gn0 = n0 + wid * 8 + tid_g * 2;
    auto quad_argmax = [&](float v0, float v1, float& out_v, int32_t& out_i) {
        float bv = -FLT_MAX;
        int32_t bi = V;
        if (gn0 < V) {
            bv = v0;
            bi = gn0;
        }
        if (gn0 + 1 < V && (bi >= V || v1 > bv)) {
            bv = v1;
            bi = gn0 + 1;
        }
        #pragma unroll
        for (int off = 1; off <= 2; off <<= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (oi < V && (bi >= V || ov > bv || (ov == bv && oi < bi))) {
                bv = ov;
                bi = oi;
            }
        }
        out_v = bv;
        out_i = bi;
    };

    float bv0, bv1;
    int32_t bi0, bi1;
    quad_argmax(acc[0], acc[1], bv0, bi0);
    quad_argmax(acc[2], acc[3], bv1, bi1);
    if (tid_g == 0) {
        sm_max_v[group][wid] = bv0;
        sm_max_i[group][wid] = bi0;
        sm_max_v[group + 8][wid] = bv1;
        sm_max_i[group + 8][wid] = bi1;
    }
    __syncthreads();

    if (threadIdx.x < M) {
        const int r = threadIdx.x;
        float bv = -FLT_MAX;
        int32_t bi = V;
        #pragma unroll
        for (int w = 0; w < BN_WARPS; ++w) {
            const float ov = sm_max_v[r][w];
            const int32_t oi = sm_max_i[r][w];
            if (oi < V && (bi >= V || ov > bv || (ov == bv && oi < bi))) {
                bv = ov;
                bi = oi;
            }
        }
        const size_t idx = (size_t)r * (size_t)num_blocks_v + (size_t)blockIdx.x;
        d_part_v[idx] = bv;
        d_part_i[idx] = bi;
    }
}

__global__ void mg_nvfp4_lm_head_argmax_stage2_kernel(
    const float* __restrict__ d_part_v,
    const int32_t* __restrict__ d_part_i,
    int32_t* __restrict__ d_out_ids,
    int M,
    int num_blocks_v,
    int V) {
    const int r = blockIdx.x;
    if (r >= M) return;
    const float* pv = d_part_v + (size_t)r * (size_t)num_blocks_v;
    const int32_t* pi = d_part_i + (size_t)r * (size_t)num_blocks_v;

    float bv = -FLT_MAX;
    int32_t bi = V;
    for (int i = threadIdx.x; i < num_blocks_v; i += blockDim.x) {
        const float ov = pv[i];
        const int32_t oi = pi[i];
        if (oi < V && (bi >= V || ov > bv || (ov == bv && oi < bi))) {
            bv = ov;
            bi = oi;
        }
    }
    __shared__ float sm_v[256];
    __shared__ int32_t sm_i[256];
    sm_v[threadIdx.x] = bv;
    sm_i[threadIdx.x] = bi;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            const float ov = sm_v[threadIdx.x + s];
            const int32_t oi = sm_i[threadIdx.x + s];
            const float cv = sm_v[threadIdx.x];
            const int32_t ci = sm_i[threadIdx.x];
            if (oi < V && (ci >= V || ov > cv || (ov == cv && oi < ci))) {
                sm_v[threadIdx.x] = ov;
                sm_i[threadIdx.x] = oi;
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        d_out_ids[r] = (sm_i[0] < V) ? sm_i[0] : 0;
    }
}

// ============================================================================
// Unified V3: COAL256_V3 (100% Exact W4A16, true 2-stage sh_W[2]+sh_S[2] with
// cp.async.wait_group 1 + XOR-swizzled bank-conflict-free SMEM + N_TILES=2 +
// cudaFuncAttributePreferredSharedMemoryCarveout=100).
// ============================================================================
template <int BN_WARPS, int SPLIT_K>
__global__ void mg_nvfp4_bf16_tc_gemm_coal256_v3_kernel(
    const __half* __restrict__ A_half,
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
    constexpr int BN = BN_WARPS * 16;
    constexpr float kInvXScale = 16.0f;
    // Static SMEM (BN_WARPS=4): 16,896 + 16,384 + 2,048 = 35,328 B (34.5 KiB <= 48 KiB)
    __shared__ __align__(16) __half sh_A[2][BM][BK + 8];
    __shared__ __align__(16) uint4 sh_W[2][BN_WARPS][16][8];
    __shared__ __align__(16) uint4 sh_S[2][BN_WARPS][16];

    const int n0 = blockIdx.x * BN;
    const int sk = blockIdx.y;
    const int total_tiles = K / BK;
    const int tiles_per_sk = (total_tiles + SPLIT_K - 1) / SPLIT_K;
    const int k_start = sk * tiles_per_sk * BK;
    const int k_end = min(K, (sk + 1) * tiles_per_sk * BK);

    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int group = lane >> 2;
    const int tid_g = lane & 3;
    const int gn0 = n0 + wid * 16 + tid_g * 2;
    const int gn1 = gn0 + 8;

    if (k_start >= k_end) {
        if constexpr (SPLIT_K > 1) {
            float* out_sk = C_part + (size_t)sk * (size_t)M * (size_t)N;
            auto zero_row = [&](int r) {
                if (r >= M) return;
                const size_t base = (size_t)r * (size_t)N;
                if (gn0 < N) out_sk[base + (size_t)gn0] = 0.0f;
                if (gn0 + 1 < N) out_sk[base + (size_t)(gn0 + 1)] = 0.0f;
                if (gn1 < N) out_sk[base + (size_t)gn1] = 0.0f;
                if (gn1 + 1 < N) out_sk[base + (size_t)(gn1 + 1)] = 0.0f;
            };
            zero_row(group);
            zero_row(group + 8);
        }
        return;
    }

    const int quad_base = group << 2;
    const int ld_r = lane >> 3;
    const int ld_c = lane & 7;
    const int shift = tid_g * 8;
    const int ld_a_row = ((lane & 8) ? 8 : 0) + (lane & 7);
    const int ld_a_col = (lane & 16) ? 8 : 0;
    const int swiz_bit = (group & 1) << 2;

    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int n_blks = K >> 4;
    const int row_fp4_stride = K >> 1;
    const int total_a_u4 = (BM * BK) >> 3;
    const int n_steps = (k_end - k_start) / BK;

    auto issue_a_tile = [&](int stage, int k0, bool init_oob) {
        for (int idx = threadIdx.x; idx < total_a_u4; idx += blockDim.x) {
            const int r = idx >> 5;
            const int c8 = (idx & 31) << 3;
            if (r < M) {
                mg_cp_async_cg_16(&sh_A[stage][r][c8], A_half + (size_t)r * (size_t)K + (size_t)(k0 + c8));
            } else if (init_oob) {
                *reinterpret_cast<uint4*>(&sh_A[stage][r][c8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };
    auto issue_ws_tile = [&](int stage, int k0, bool init_oob) {
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int rr = p * 4 + ld_r;
            const int gn = n0 + wid * 16 + rr;
            const int sc = ld_c ^ ((rr & 1) << 2);
            if (gn < N) {
                mg_cp_async_cg_16(
                    &sh_W[stage][wid][rr][sc],
                    w_fp4 + (size_t)gn * (size_t)row_fp4_stride + (size_t)(k0 >> 1) + (size_t)ld_c * 16u);
            } else if (init_oob) {
                sh_W[stage][wid][rr][sc] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (lane < 16) {
            const int gn = n0 + wid * 16 + lane;
            if (gn < N) {
                mg_cp_async_cg_16(
                    &sh_S[stage][wid][lane],
                    w_sc + (size_t)gn * (size_t)n_blks + (size_t)(k0 >> 4));
            } else if (init_oob) {
                sh_S[stage][wid][lane] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    issue_a_tile(0, k_start, true);
    issue_ws_tile(0, k_start, true);
    mg_cp_async_commit();
    if (n_steps > 1) {
        issue_a_tile(1, k_start + BK, true);
        issue_ws_tile(1, k_start + BK, true);
        mg_cp_async_commit();
        mg_cp_async_wait<1>();
    } else {
        mg_cp_async_wait_0();
    }
    __syncthreads();

    for (int step = 0; step < n_steps; ++step) {
        const int cur = step & 1;
        const uint4 sq0 = sh_S[cur][wid][group];
        const uint4 sq1 = sh_S[cur][wid][8 + group];

        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int col = (half * 4 + tid_g) ^ swiz_bit;
            const uint4 wq0 = sh_W[cur][wid][group][col];
            const uint4 wq1 = sh_W[cur][wid][8 + group][col];
            const uint32_t s0_lo = (half == 0) ? sq0.x : sq0.z;
            const uint32_t s0_hi = (half == 0) ? sq0.y : sq0.w;
            const uint32_t s1_lo = (half == 0) ? sq1.x : sq1.z;
            const uint32_t s1_hi = (half == 0) ? sq1.y : sq1.w;
            #pragma unroll
            for (int kp = 0; kp < 4; ++kp) {
                const uint32_t sw0 = (kp < 2) ? s0_lo : s0_hi;
                const uint16_t s16_0 = (kp & 1) ? (uint16_t)(sw0 >> 16) : (uint16_t)(sw0 & 0xFFFFu);
                __half2 sc0_pair[2];
                mg_e4m3x2_to_h2_pair(s16_0, sc0_pair[0], sc0_pair[1]);

                const uint32_t sw1 = (kp < 2) ? s1_lo : s1_hi;
                const uint16_t s16_1 = (kp & 1) ? (uint16_t)(sw1 >> 16) : (uint16_t)(sw1 & 0xFFFFu);
                __half2 sc1_pair[2];
                mg_e4m3x2_to_h2_pair(s16_1, sc1_pair[0], sc1_pair[1]);

                const int src_lane = quad_base | kp;
                #pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int ks = (kp << 1) | sub;
                    const int ko = half * 128 + ks * 16;
                    uint32_t a[4];
                    mg_load_sh_a_m16k16(a, sh_A[cur], group, tid_g, ko, ld_a_row, ld_a_col);

                    const uint32_t w0_lo = __shfl_sync(0xFFFFFFFFu, sub ? wq0.z : wq0.x, src_lane);
                    const uint32_t w0_hi = __shfl_sync(0xFFFFFFFFu, sub ? wq0.w : wq0.y, src_lane);
                    const __half2 sc0 = sc0_pair[sub];
                    const __half2 h00 = __hmul2(mg_e2m1x2_to_h2((w0_lo >> shift) & 0xFFu), sc0);
                    const __half2 h01 = __hmul2(mg_e2m1x2_to_h2((w0_hi >> shift) & 0xFFu), sc0);
                    uint32_t b0[2];
                    __builtin_memcpy(&b0[0], &h00, 4);
                    __builtin_memcpy(&b0[1], &h01, 4);
                    mg_mma_m16n8k16_f16(acc0, a, b0, acc0);

                    const uint32_t w1_lo = __shfl_sync(0xFFFFFFFFu, sub ? wq1.z : wq1.x, src_lane);
                    const uint32_t w1_hi = __shfl_sync(0xFFFFFFFFu, sub ? wq1.w : wq1.y, src_lane);
                    const __half2 sc1 = sc1_pair[sub];
                    const __half2 h10 = __hmul2(mg_e2m1x2_to_h2((w1_lo >> shift) & 0xFFu), sc1);
                    const __half2 h11 = __hmul2(mg_e2m1x2_to_h2((w1_hi >> shift) & 0xFFu), sc1);
                    uint32_t b1[2];
                    __builtin_memcpy(&b1[0], &h10, 4);
                    __builtin_memcpy(&b1[1], &h11, 4);
                    mg_mma_m16n8k16_f16(acc1, a, b1, acc1);
                }
            }
        }

        if (step + 2 < n_steps) {
            __syncthreads();
            const int next2_k0 = k_start + (step + 2) * BK;
            issue_a_tile(cur, next2_k0, false);
            issue_ws_tile(cur, next2_k0, false);
            mg_cp_async_commit();
            mg_cp_async_wait<1>();
            __syncthreads();
        } else if (step + 1 < n_steps) {
            mg_cp_async_wait_0();
            __syncthreads();
        }
    }

    if constexpr (SPLIT_K == 1) {
        const float out_scale = global_scale * kInvXScale;
        const bool even_n = ((N & 1) == 0);
        auto store_pair = [&](int r, int gn, float v0, float v1) {
            if (r >= M) return;
            const size_t base = (size_t)r * (size_t)N + (size_t)gn;
            if (gn + 1 < N && even_n) {
                *reinterpret_cast<uint32_t*>(C + base) = mg_pack_bf16x2(v0 * out_scale, v1 * out_scale);
            } else {
                if (gn < N) C[base] = mg_f2bf(v0 * out_scale);
                if (gn + 1 < N) C[base + 1] = mg_f2bf(v1 * out_scale);
            }
        };
        store_pair(group, gn0, acc0[0], acc0[1]);
        store_pair(group + 8, gn0, acc0[2], acc0[3]);
        store_pair(group, gn1, acc1[0], acc1[1]);
        store_pair(group + 8, gn1, acc1[2], acc1[3]);
    } else {
        float* out_sk = C_part + (size_t)sk * (size_t)M * (size_t)N;
        const bool even_n = ((N & 1) == 0);
        auto store_part = [&](int r, int gn, float v0, float v1) {
            if (r >= M) return;
            const size_t base = (size_t)r * (size_t)N + (size_t)gn;
            if (gn + 1 < N && even_n && (((uintptr_t)out_sk & 7u) == 0u)) {
                *reinterpret_cast<float2*>(out_sk + base) = make_float2(v0, v1);
            } else {
                if (gn < N) out_sk[base] = v0;
                if (gn + 1 < N) out_sk[base + 1] = v1;
            }
        };
        store_part(group, gn0, acc0[0], acc0[1]);
        store_part(group + 8, gn0, acc0[2], acc0[3]);
        store_part(group, gn1, acc1[0], acc1[1]);
        store_part(group + 8, gn1, acc1[2], acc1[3]);
    }
}

template <int BN_WARPS, int SPLIT_K>
__global__ void mg_nvfp4_qkvg_tc_coal256_v3_kernel(
    const __half* __restrict__ A_half,
    const uint8_t* __restrict__ wq_fp4, const uint8_t* __restrict__ wq_sc, float gsq, int Nq, __nv_bfloat16* __restrict__ yq,
    const uint8_t* __restrict__ wk_fp4, const uint8_t* __restrict__ wk_sc, float gsk, int Nk, __nv_bfloat16* __restrict__ yk,
    const uint8_t* __restrict__ wv_fp4, const uint8_t* __restrict__ wv_sc, float gsv, int Nv, __nv_bfloat16* __restrict__ yv,
    const uint8_t* __restrict__ wg_fp4, const uint8_t* __restrict__ wg_sc, float gsg, int Ng, __nv_bfloat16* __restrict__ yg,
    float* __restrict__ C_part,
    int bq, int bk, int bv,
    int M,
    int K) {
    constexpr int BM = 16;
    constexpr int BK = 256;
    constexpr int BN = BN_WARPS * 16;
    constexpr float kInvXScale = 16.0f;

    const uint8_t* w_fp4;
    const uint8_t* w_sc;
    __nv_bfloat16* C;
    float* C_part_base = nullptr;
    float global_scale;
    int N;
    int n0;
    const int bx = blockIdx.x;
    const size_t sk_q_elems = (size_t)SPLIT_K * (size_t)M * (size_t)Nq;
    const size_t sk_k_elems = (size_t)SPLIT_K * (size_t)M * (size_t)Nk;
    const size_t sk_v_elems = (size_t)SPLIT_K * (size_t)M * (size_t)Nv;
    if (bx < bq) {
        w_fp4 = wq_fp4; w_sc = wq_sc; global_scale = gsq; N = Nq; C = yq; n0 = bx * BN;
        C_part_base = C_part;
    } else if (bx < bq + bk) {
        w_fp4 = wk_fp4; w_sc = wk_sc; global_scale = gsk; N = Nk; C = yk; n0 = (bx - bq) * BN;
        C_part_base = C_part ? (C_part + sk_q_elems) : nullptr;
    } else if (bx < bq + bk + bv) {
        w_fp4 = wv_fp4; w_sc = wv_sc; global_scale = gsv; N = Nv; C = yv; n0 = (bx - bq - bk) * BN;
        C_part_base = C_part ? (C_part + sk_q_elems + sk_k_elems) : nullptr;
    } else {
        w_fp4 = wg_fp4; w_sc = wg_sc; global_scale = gsg; N = Ng; C = yg; n0 = (bx - bq - bk - bv) * BN;
        C_part_base = C_part ? (C_part + sk_q_elems + sk_k_elems + sk_v_elems) : nullptr;
    }

    const int sk = blockIdx.y;
    const int total_tiles = K / BK;
    const int tiles_per_sk = (total_tiles + SPLIT_K - 1) / SPLIT_K;
    const int k_start = sk * tiles_per_sk * BK;
    const int k_end = min(K, (sk + 1) * tiles_per_sk * BK);

    // Static SMEM (BN_WARPS=4): 16,896 + 16,384 + 2,048 = 35,328 B (34.5 KiB <= 48 KiB)
    __shared__ __align__(16) __half sh_A[2][BM][BK + 8];
    __shared__ __align__(16) uint4 sh_W[2][BN_WARPS][16][8];
    __shared__ __align__(16) uint4 sh_S[2][BN_WARPS][16];

    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int group = lane >> 2;
    const int tid_g = lane & 3;
    const int gn0 = n0 + wid * 16 + tid_g * 2;
    const int gn1 = gn0 + 8;

    if (k_start >= k_end) {
        if constexpr (SPLIT_K > 1) {
            float* out_sk = C_part_base + (size_t)sk * (size_t)M * (size_t)N;
            auto zero_row = [&](int r) {
                if (r >= M) return;
                const size_t base = (size_t)r * (size_t)N;
                if (gn0 < N) out_sk[base + (size_t)gn0] = 0.0f;
                if (gn0 + 1 < N) out_sk[base + (size_t)(gn0 + 1)] = 0.0f;
                if (gn1 < N) out_sk[base + (size_t)gn1] = 0.0f;
                if (gn1 + 1 < N) out_sk[base + (size_t)(gn1 + 1)] = 0.0f;
            };
            zero_row(group);
            zero_row(group + 8);
        }
        return;
    }

    const int quad_base = group << 2;
    const int ld_r = lane >> 3;
    const int ld_c = lane & 7;
    const int shift = tid_g * 8;
    const int ld_a_row = ((lane & 8) ? 8 : 0) + (lane & 7);
    const int ld_a_col = (lane & 16) ? 8 : 0;
    const int swiz_bit = (group & 1) << 2;

    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int n_blks = K >> 4;
    const int row_fp4_stride = K >> 1;
    const int total_a_u4 = (BM * BK) >> 3;
    const int n_steps = (k_end - k_start) / BK;

    auto issue_a_tile = [&](int stage, int k0, bool init_oob) {
        for (int idx = threadIdx.x; idx < total_a_u4; idx += blockDim.x) {
            const int r = idx >> 5;
            const int c8 = (idx & 31) << 3;
            if (r < M) {
                mg_cp_async_cg_16(&sh_A[stage][r][c8], A_half + (size_t)r * (size_t)K + (size_t)(k0 + c8));
            } else if (init_oob) {
                *reinterpret_cast<uint4*>(&sh_A[stage][r][c8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };
    auto issue_ws_tile = [&](int stage, int k0, bool init_oob) {
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int rr = p * 4 + ld_r;
            const int gn = n0 + wid * 16 + rr;
            const int sc = ld_c ^ ((rr & 1) << 2);
            if (gn < N) {
                mg_cp_async_cg_16(
                    &sh_W[stage][wid][rr][sc],
                    w_fp4 + (size_t)gn * (size_t)row_fp4_stride + (size_t)(k0 >> 1) + (size_t)ld_c * 16u);
            } else if (init_oob) {
                sh_W[stage][wid][rr][sc] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (lane < 16) {
            const int gn = n0 + wid * 16 + lane;
            if (gn < N) {
                mg_cp_async_cg_16(
                    &sh_S[stage][wid][lane],
                    w_sc + (size_t)gn * (size_t)n_blks + (size_t)(k0 >> 4));
            } else if (init_oob) {
                sh_S[stage][wid][lane] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    issue_a_tile(0, k_start, true);
    issue_ws_tile(0, k_start, true);
    mg_cp_async_commit();
    if (n_steps > 1) {
        issue_a_tile(1, k_start + BK, true);
        issue_ws_tile(1, k_start + BK, true);
        mg_cp_async_commit();
        mg_cp_async_wait<1>();
    } else {
        mg_cp_async_wait_0();
    }
    __syncthreads();

    for (int step = 0; step < n_steps; ++step) {
        const int cur = step & 1;
        const uint4 sq0 = sh_S[cur][wid][group];
        const uint4 sq1 = sh_S[cur][wid][8 + group];

        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int col = (half * 4 + tid_g) ^ swiz_bit;
            const uint4 wq0 = sh_W[cur][wid][group][col];
            const uint4 wq1 = sh_W[cur][wid][8 + group][col];
            const uint32_t s0_lo = (half == 0) ? sq0.x : sq0.z;
            const uint32_t s0_hi = (half == 0) ? sq0.y : sq0.w;
            const uint32_t s1_lo = (half == 0) ? sq1.x : sq1.z;
            const uint32_t s1_hi = (half == 0) ? sq1.y : sq1.w;
            #pragma unroll
            for (int kp = 0; kp < 4; ++kp) {
                const uint32_t sw0 = (kp < 2) ? s0_lo : s0_hi;
                const uint16_t s16_0 = (kp & 1) ? (uint16_t)(sw0 >> 16) : (uint16_t)(sw0 & 0xFFFFu);
                __half2 sc0_pair[2];
                mg_e4m3x2_to_h2_pair(s16_0, sc0_pair[0], sc0_pair[1]);

                const uint32_t sw1 = (kp < 2) ? s1_lo : s1_hi;
                const uint16_t s16_1 = (kp & 1) ? (uint16_t)(sw1 >> 16) : (uint16_t)(sw1 & 0xFFFFu);
                __half2 sc1_pair[2];
                mg_e4m3x2_to_h2_pair(s16_1, sc1_pair[0], sc1_pair[1]);

                const int src_lane = quad_base | kp;
                #pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int ks = (kp << 1) | sub;
                    const int ko = half * 128 + ks * 16;
                    uint32_t a[4];
                    mg_load_sh_a_m16k16(a, sh_A[cur], group, tid_g, ko, ld_a_row, ld_a_col);

                    const uint32_t w0_lo = __shfl_sync(0xFFFFFFFFu, sub ? wq0.z : wq0.x, src_lane);
                    const uint32_t w0_hi = __shfl_sync(0xFFFFFFFFu, sub ? wq0.w : wq0.y, src_lane);
                    const __half2 sc0 = sc0_pair[sub];
                    const __half2 h00 = __hmul2(mg_e2m1x2_to_h2((w0_lo >> shift) & 0xFFu), sc0);
                    const __half2 h01 = __hmul2(mg_e2m1x2_to_h2((w0_hi >> shift) & 0xFFu), sc0);
                    uint32_t b0[2];
                    __builtin_memcpy(&b0[0], &h00, 4);
                    __builtin_memcpy(&b0[1], &h01, 4);
                    mg_mma_m16n8k16_f16(acc0, a, b0, acc0);

                    const uint32_t w1_lo = __shfl_sync(0xFFFFFFFFu, sub ? wq1.z : wq1.x, src_lane);
                    const uint32_t w1_hi = __shfl_sync(0xFFFFFFFFu, sub ? wq1.w : wq1.y, src_lane);
                    const __half2 sc1 = sc1_pair[sub];
                    const __half2 h10 = __hmul2(mg_e2m1x2_to_h2((w1_lo >> shift) & 0xFFu), sc1);
                    const __half2 h11 = __hmul2(mg_e2m1x2_to_h2((w1_hi >> shift) & 0xFFu), sc1);
                    uint32_t b1[2];
                    __builtin_memcpy(&b1[0], &h10, 4);
                    __builtin_memcpy(&b1[1], &h11, 4);
                    mg_mma_m16n8k16_f16(acc1, a, b1, acc1);
                }
            }
        }

        if (step + 2 < n_steps) {
            __syncthreads();
            const int next2_k0 = k_start + (step + 2) * BK;
            issue_a_tile(cur, next2_k0, false);
            issue_ws_tile(cur, next2_k0, false);
            mg_cp_async_commit();
            mg_cp_async_wait<1>();
            __syncthreads();
        } else if (step + 1 < n_steps) {
            mg_cp_async_wait_0();
            __syncthreads();
        }
    }

    if constexpr (SPLIT_K == 1) {
        const float out_scale = global_scale * kInvXScale;
        const bool even_n = ((N & 1) == 0);
        auto store_pair = [&](int r, int gn, float v0, float v1) {
            if (r >= M) return;
            const size_t base = (size_t)r * (size_t)N + (size_t)gn;
            if (gn + 1 < N && even_n) {
                *reinterpret_cast<uint32_t*>(C + base) = mg_pack_bf16x2(v0 * out_scale, v1 * out_scale);
            } else {
                if (gn < N) C[base] = mg_f2bf(v0 * out_scale);
                if (gn + 1 < N) C[base + 1] = mg_f2bf(v1 * out_scale);
            }
        };
        store_pair(group, gn0, acc0[0], acc0[1]);
        store_pair(group + 8, gn0, acc0[2], acc0[3]);
        store_pair(group, gn1, acc1[0], acc1[1]);
        store_pair(group + 8, gn1, acc1[2], acc1[3]);
    } else {
        float* out_sk = C_part_base + (size_t)sk * (size_t)M * (size_t)N;
        const bool even_n = ((N & 1) == 0);
        auto store_part = [&](int r, int gn, float v0, float v1) {
            if (r >= M) return;
            const size_t base = (size_t)r * (size_t)N + (size_t)gn;
            if (gn + 1 < N && even_n && (((uintptr_t)out_sk & 7u) == 0u)) {
                *reinterpret_cast<float2*>(out_sk + base) = make_float2(v0, v1);
            } else {
                if (gn < N) out_sk[base] = v0;
                if (gn + 1 < N) out_sk[base + 1] = v1;
            }
        };
        store_part(group, gn0, acc0[0], acc0[1]);
        store_part(group + 8, gn0, acc0[2], acc0[3]);
        store_part(group, gn1, acc1[0], acc1[1]);
        store_part(group + 8, gn1, acc1[2], acc1[3]);
    }
}

template <int BN_WARPS, int SPLIT_K = 1>
__global__ void mg_nvfp4_gate_up_swiglu_tc_coal256_v3_kernel(
    const __half* __restrict__ A_half,
    const uint8_t* __restrict__ wg_fp4, const uint8_t* __restrict__ wg_sc, float gsg,
    const uint8_t* __restrict__ wu_fp4, const uint8_t* __restrict__ wu_sc, float gsu,
    __nv_bfloat16* __restrict__ out,
    __half* __restrict__ out_half_scaled,
    float* __restrict__ splitk_buf,
    int M,
    int inter,
    int K) {
    constexpr int BM = 16;
    constexpr int BK = 256;
    constexpr int BN = BN_WARPS * 8;

    // Static SMEM (BN_WARPS=4): 16,896 + 8,192 + 8,192 + 1,024 + 1,024 = 35,328 B (34.5 KiB <= 48 KiB)
    __shared__ __align__(16) __half sh_A[2][BM][BK + 8];
    __shared__ __align__(16) uint4 sh_Wg[2][BN_WARPS][8][8];
    __shared__ __align__(16) uint4 sh_Wu[2][BN_WARPS][8][8];
    __shared__ __align__(16) uint4 sh_Sg[2][BN_WARPS][8];
    __shared__ __align__(16) uint4 sh_Su[2][BN_WARPS][8];

    const int n0 = blockIdx.x * BN;
    const int sk = (SPLIT_K > 1) ? blockIdx.y : 0;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int group = lane >> 2;
    const int tid_g = lane & 3;
    const int quad_base = group << 2;
    const int ld_r = lane >> 3;
    const int ld_c = lane & 7;
    const int shift = tid_g * 8;
    const int ld_a_row = ((lane & 8) ? 8 : 0) + (lane & 7);
    const int ld_a_col = (lane & 16) ? 8 : 0;
    const int swiz_bit = (group & 1) << 2;

    const int total_steps = K / BK;
    const int steps_per_sk = (SPLIT_K > 1) ? ((total_steps + SPLIT_K - 1) / SPLIT_K) : total_steps;
    const int step_start = (SPLIT_K > 1) ? (sk * steps_per_sk) : 0;
    const int step_end = (SPLIT_K > 1) ? min(total_steps, step_start + steps_per_sk) : total_steps;
    const int n_steps = step_end - step_start;

    if constexpr (SPLIT_K > 1) {
        if (n_steps <= 0) {
            const size_t mn = (size_t)M * (size_t)inter;
            float* g_part = splitk_buf + (size_t)(2 * sk + 0) * mn;
            float* u_part = splitk_buf + (size_t)(2 * sk + 1) * mn;
            const int gn0 = n0 + wid * 8 + tid_g * 2;
            const bool aligned_sk = ((inter & 1) == 0) && ((reinterpret_cast<uintptr_t>(splitk_buf) & 7u) == 0u);
            auto zero_pair = [&](int r) {
                if (r >= M) return;
                const size_t base = (size_t)r * (size_t)inter + (size_t)gn0;
                if (gn0 + 1 < inter && aligned_sk) {
                    *reinterpret_cast<float2*>(g_part + base) = make_float2(0.0f, 0.0f);
                    *reinterpret_cast<float2*>(u_part + base) = make_float2(0.0f, 0.0f);
                } else {
                    if (gn0 < inter) { g_part[base] = 0.0f; u_part[base] = 0.0f; }
                    if (gn0 + 1 < inter) { g_part[base + 1] = 0.0f; u_part[base + 1] = 0.0f; }
                }
            };
            zero_pair(group);
            zero_pair(group + 8);
            return;
        }
    }

    float acc_g[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc_u[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int n_blks = K >> 4;
    const int row_fp4_stride = K >> 1;
    const int total_a_u4 = (BM * BK) >> 3;

    auto issue_a_tile = [&](int stage, int k0, bool init_oob) {
        for (int idx = threadIdx.x; idx < total_a_u4; idx += blockDim.x) {
            const int r = idx >> 5;
            const int c8 = (idx & 31) << 3;
            if (r < M) {
                mg_cp_async_cg_16(&sh_A[stage][r][c8], A_half + (size_t)r * (size_t)K + (size_t)(k0 + c8));
            } else if (init_oob) {
                *reinterpret_cast<uint4*>(&sh_A[stage][r][c8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };
    auto issue_ws_tile = [&](int stage, int k0, bool init_oob) {
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int rr = p * 4 + ld_r;
            const int gn = n0 + wid * 8 + rr;
            const int sc = ld_c ^ ((rr & 1) << 2);
            if (gn < inter) {
                const size_t woff = (size_t)gn * (size_t)row_fp4_stride + (size_t)(k0 >> 1) + (size_t)ld_c * 16u;
                mg_cp_async_cg_16(&sh_Wg[stage][wid][rr][sc], wg_fp4 + woff);
                mg_cp_async_cg_16(&sh_Wu[stage][wid][rr][sc], wu_fp4 + woff);
            } else if (init_oob) {
                sh_Wg[stage][wid][rr][sc] = make_uint4(0u, 0u, 0u, 0u);
                sh_Wu[stage][wid][rr][sc] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (lane < 8) {
            const int gn = n0 + wid * 8 + lane;
            if (gn < inter) {
                const size_t soff = (size_t)gn * (size_t)n_blks + (size_t)(k0 >> 4);
                mg_cp_async_cg_16(&sh_Sg[stage][wid][lane], wg_sc + soff);
                mg_cp_async_cg_16(&sh_Su[stage][wid][lane], wu_sc + soff);
            } else if (init_oob) {
                sh_Sg[stage][wid][lane] = make_uint4(0u, 0u, 0u, 0u);
                sh_Su[stage][wid][lane] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    issue_a_tile(0, step_start * BK, true);
    issue_ws_tile(0, step_start * BK, true);
    mg_cp_async_commit();
    if (n_steps > 1) {
        issue_a_tile(1, (step_start + 1) * BK, true);
        issue_ws_tile(1, (step_start + 1) * BK, true);
        mg_cp_async_commit();
        mg_cp_async_wait<1>();
    } else {
        mg_cp_async_wait_0();
    }
    __syncthreads();

    for (int step = 0; step < n_steps; ++step) {
        const int cur = step & 1;
        const uint4 sqg = sh_Sg[cur][wid][group];
        const uint4 squ = sh_Su[cur][wid][group];

        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int col = (half * 4 + tid_g) ^ swiz_bit;
            const uint4 wqg = sh_Wg[cur][wid][group][col];
            const uint4 wqu = sh_Wu[cur][wid][group][col];
            const uint32_t sg_lo = (half == 0) ? sqg.x : sqg.z;
            const uint32_t sg_hi = (half == 0) ? sqg.y : sqg.w;
            const uint32_t su_lo = (half == 0) ? squ.x : squ.z;
            const uint32_t su_hi = (half == 0) ? squ.y : squ.w;
            #pragma unroll
            for (int kp = 0; kp < 4; ++kp) {
                const uint32_t sgw = (kp < 2) ? sg_lo : sg_hi;
                const uint32_t suw = (kp < 2) ? su_lo : su_hi;
                const uint16_t sg16 = (kp & 1) ? (uint16_t)(sgw >> 16) : (uint16_t)(sgw & 0xFFFFu);
                const uint16_t su16 = (kp & 1) ? (uint16_t)(suw >> 16) : (uint16_t)(suw & 0xFFFFu);
                __half2 sg_pair[2], su_pair[2];
                mg_e4m3x2_to_h2_pair(sg16, sg_pair[0], sg_pair[1]);
                mg_e4m3x2_to_h2_pair(su16, su_pair[0], su_pair[1]);
                const int src_lane = quad_base | kp;
                #pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int ks = (kp << 1) | sub;
                    const int ko = half * 128 + ks * 16;
                    uint32_t a[4];
                    mg_load_sh_a_m16k16(a, sh_A[cur], group, tid_g, ko, ld_a_row, ld_a_col);

                    const uint32_t wg_lo = __shfl_sync(0xFFFFFFFFu, sub ? wqg.z : wqg.x, src_lane);
                    const uint32_t wg_hi = __shfl_sync(0xFFFFFFFFu, sub ? wqg.w : wqg.y, src_lane);
                    const __half2 sg2 = sg_pair[sub];
                    const __half2 hg0 = __hmul2(mg_e2m1x2_to_h2((wg_lo >> shift) & 0xFFu), sg2);
                    const __half2 hg1 = __hmul2(mg_e2m1x2_to_h2((wg_hi >> shift) & 0xFFu), sg2);
                    uint32_t bg[2];
                    __builtin_memcpy(&bg[0], &hg0, 4);
                    __builtin_memcpy(&bg[1], &hg1, 4);
                    mg_mma_m16n8k16_f16(acc_g, a, bg, acc_g);

                    const uint32_t wu_lo = __shfl_sync(0xFFFFFFFFu, sub ? wqu.z : wqu.x, src_lane);
                    const uint32_t wu_hi = __shfl_sync(0xFFFFFFFFu, sub ? wqu.w : wqu.y, src_lane);
                    const __half2 su2 = su_pair[sub];
                    const __half2 hu0 = __hmul2(mg_e2m1x2_to_h2((wu_lo >> shift) & 0xFFu), su2);
                    const __half2 hu1 = __hmul2(mg_e2m1x2_to_h2((wu_hi >> shift) & 0xFFu), su2);
                    uint32_t bu[2];
                    __builtin_memcpy(&bu[0], &hu0, 4);
                    __builtin_memcpy(&bu[1], &hu1, 4);
                    mg_mma_m16n8k16_f16(acc_u, a, bu, acc_u);
                }
            }
        }

        if (step + 2 < n_steps) {
            __syncthreads();
            const int next2_k0 = (step_start + step + 2) * BK;
            issue_a_tile(cur, next2_k0, false);
            issue_ws_tile(cur, next2_k0, false);
            mg_cp_async_commit();
            mg_cp_async_wait<1>();
            __syncthreads();
        } else if (step + 1 < n_steps) {
            mg_cp_async_wait_0();
            __syncthreads();
        }
    }

    const int gn0 = n0 + wid * 8 + tid_g * 2;
    const bool even_inter = ((inter & 1) == 0);
    if constexpr (SPLIT_K == 1) {
        constexpr float kXScale = 0.0625f;
        constexpr float kInvXScale = 16.0f;
        const float gsg_s = gsg * kInvXScale;
        const float gsu_s = gsu * kInvXScale;
        auto swiglu_f = [&](float g_raw, float u_raw) -> float {
            const float g = g_raw * gsg_s;
            return (g / (1.0f + expf(-g))) * (u_raw * gsu_s);
        };

        auto store_pair = [&](int r, float g0, float u0, float g1, float u1) {
            if (r >= M) return;
            const size_t base = (size_t)r * (size_t)inter + (size_t)gn0;
            if (gn0 + 1 < inter) {
                const uint32_t packed = mg_pack_bf16x2(swiglu_f(g0, u0), swiglu_f(g1, u1));
                if (out) {
                    if (even_inter) {
                        *reinterpret_cast<uint32_t*>(out + base) = packed;
                    } else {
                        const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&packed);
                        out[base] = p2->x;
                        out[base + 1] = p2->y;
                    }
                }
                if (out_half_scaled) {
                    const __half2 h2 = mg_bf16x2_u32_to_h2(packed, kXScale);
                    if (even_inter) {
                        *reinterpret_cast<__half2*>(out_half_scaled + base) = h2;
                    } else {
                        out_half_scaled[base] = __low2half(h2);
                        out_half_scaled[base + 1] = __high2half(h2);
                    }
                }
            } else if (gn0 < inter) {
                const __nv_bfloat16 bv = mg_f2bf(swiglu_f(g0, u0));
                if (out) out[base] = bv;
                if (out_half_scaled) {
                    out_half_scaled[base] = __float2half_rn(mg_bf2f(bv) * kXScale);
                }
            }
        };
        store_pair(group, acc_g[0], acc_u[0], acc_g[1], acc_u[1]);
        store_pair(group + 8, acc_g[2], acc_u[2], acc_g[3], acc_u[3]);
    } else {
        const size_t mn = (size_t)M * (size_t)inter;
        float* g_part = splitk_buf + (size_t)(2 * sk + 0) * mn;
        float* u_part = splitk_buf + (size_t)(2 * sk + 1) * mn;
        const bool aligned_sk = even_inter && ((reinterpret_cast<uintptr_t>(splitk_buf) & 7u) == 0u);
        auto store_part_pair = [&](int r, float g0, float u0, float g1, float u1) {
            if (r >= M) return;
            const size_t base = (size_t)r * (size_t)inter + (size_t)gn0;
            if (gn0 + 1 < inter && aligned_sk) {
                *reinterpret_cast<float2*>(g_part + base) = make_float2(g0, g1);
                *reinterpret_cast<float2*>(u_part + base) = make_float2(u0, u1);
            } else {
                if (gn0 < inter) { g_part[base] = g0; u_part[base] = u0; }
                if (gn0 + 1 < inter) { g_part[base + 1] = g1; u_part[base + 1] = u1; }
            }
        };
        store_part_pair(group, acc_g[0], acc_u[0], acc_g[1], acc_u[1]);
        store_part_pair(group + 8, acc_g[2], acc_u[2], acc_g[3], acc_u[3]);
    }
}

template <int BN_WARPS>
__global__ void mg_nvfp4_lm_head_softcap_tc_coal256_v3_kernel(
    const __half* __restrict__ A_half,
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
    constexpr int BN = BN_WARPS * 16;
    constexpr float kInvXScale = 16.0f;

    // Static SMEM (BN_WARPS=6): 16,896 + 24,576 + 3,072 = 44,544 B (43.5 KiB <= 48 KiB)
    __shared__ __align__(16) __half sh_A[2][BM][BK + 8];
    __shared__ __align__(16) uint4 sh_W[2][BN_WARPS][16][8];
    __shared__ __align__(16) uint4 sh_S[2][BN_WARPS][16];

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
    const int ld_a_row = ((lane & 8) ? 8 : 0) + (lane & 7);
    const int ld_a_col = (lane & 16) ? 8 : 0;
    const int swiz_bit = (group & 1) << 2;

    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int n_blks = K >> 4;
    const int row_fp4_stride = K >> 1;
    const int total_a_u4 = (BM * BK) >> 3;
    const int n_steps = K / BK;

    auto issue_a_tile = [&](int stage, int k0, bool init_oob) {
        for (int idx = threadIdx.x; idx < total_a_u4; idx += blockDim.x) {
            const int r = idx >> 5;
            const int c8 = (idx & 31) << 3;
            const int gm = m0 + r;
            if (gm < M) {
                mg_cp_async_cg_16(&sh_A[stage][r][c8], A_half + (size_t)gm * (size_t)K + (size_t)(k0 + c8));
            } else if (init_oob) {
                *reinterpret_cast<uint4*>(&sh_A[stage][r][c8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };
    auto issue_ws_tile = [&](int stage, int k0, bool init_oob) {
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int rr = p * 4 + ld_r;
            const int gn = n0 + wid * 16 + rr;
            const int sc = ld_c ^ ((rr & 1) << 2);
            if (gn < V) {
                mg_cp_async_cg_16(
                    &sh_W[stage][wid][rr][sc],
                    w_fp4 + (size_t)gn * (size_t)row_fp4_stride + (size_t)(k0 >> 1) + (size_t)ld_c * 16u);
            } else if (init_oob) {
                sh_W[stage][wid][rr][sc] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (lane < 16) {
            const int gn = n0 + wid * 16 + lane;
            if (gn < V) {
                mg_cp_async_cg_16(
                    &sh_S[stage][wid][lane],
                    w_sc + (size_t)gn * (size_t)n_blks + (size_t)(k0 >> 4));
            } else if (init_oob) {
                sh_S[stage][wid][lane] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    issue_a_tile(0, 0, true);
    issue_ws_tile(0, 0, true);
    mg_cp_async_commit();
    if (n_steps > 1) {
        issue_a_tile(1, BK, true);
        issue_ws_tile(1, BK, true);
        mg_cp_async_commit();
        mg_cp_async_wait<1>();
    } else {
        mg_cp_async_wait_0();
    }
    __syncthreads();

    for (int step = 0; step < n_steps; ++step) {
        const int cur = step & 1;
        const uint4 sq0 = sh_S[cur][wid][group];
        const uint4 sq1 = sh_S[cur][wid][8 + group];

        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int col = (half * 4 + tid_g) ^ swiz_bit;
            const uint4 wq0 = sh_W[cur][wid][group][col];
            const uint4 wq1 = sh_W[cur][wid][8 + group][col];
            const uint32_t s0_lo = (half == 0) ? sq0.x : sq0.z;
            const uint32_t s0_hi = (half == 0) ? sq0.y : sq0.w;
            const uint32_t s1_lo = (half == 0) ? sq1.x : sq1.z;
            const uint32_t s1_hi = (half == 0) ? sq1.y : sq1.w;
            #pragma unroll
            for (int kp = 0; kp < 4; ++kp) {
                const uint32_t sw0 = (kp < 2) ? s0_lo : s0_hi;
                const uint16_t s16_0 = (kp & 1) ? (uint16_t)(sw0 >> 16) : (uint16_t)(sw0 & 0xFFFFu);
                __half2 sc0_pair[2];
                mg_e4m3x2_to_h2_pair(s16_0, sc0_pair[0], sc0_pair[1]);

                const uint32_t sw1 = (kp < 2) ? s1_lo : s1_hi;
                const uint16_t s16_1 = (kp & 1) ? (uint16_t)(sw1 >> 16) : (uint16_t)(sw1 & 0xFFFFu);
                __half2 sc1_pair[2];
                mg_e4m3x2_to_h2_pair(s16_1, sc1_pair[0], sc1_pair[1]);

                const int src_lane = quad_base | kp;
                #pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int ks = (kp << 1) | sub;
                    const int ko = half * 128 + ks * 16;
                    uint32_t a[4];
                    mg_load_sh_a_m16k16(a, sh_A[cur], group, tid_g, ko, ld_a_row, ld_a_col);

                    const uint32_t w0_lo = __shfl_sync(0xFFFFFFFFu, sub ? wq0.z : wq0.x, src_lane);
                    const uint32_t w0_hi = __shfl_sync(0xFFFFFFFFu, sub ? wq0.w : wq0.y, src_lane);
                    const __half2 sc0 = sc0_pair[sub];
                    const __half2 h00 = __hmul2(mg_e2m1x2_to_h2((w0_lo >> shift) & 0xFFu), sc0);
                    const __half2 h01 = __hmul2(mg_e2m1x2_to_h2((w0_hi >> shift) & 0xFFu), sc0);
                    uint32_t b0[2];
                    __builtin_memcpy(&b0[0], &h00, 4);
                    __builtin_memcpy(&b0[1], &h01, 4);
                    mg_mma_m16n8k16_f16(acc0, a, b0, acc0);

                    const uint32_t w1_lo = __shfl_sync(0xFFFFFFFFu, sub ? wq1.z : wq1.x, src_lane);
                    const uint32_t w1_hi = __shfl_sync(0xFFFFFFFFu, sub ? wq1.w : wq1.y, src_lane);
                    const __half2 sc1 = sc1_pair[sub];
                    const __half2 h10 = __hmul2(mg_e2m1x2_to_h2((w1_lo >> shift) & 0xFFu), sc1);
                    const __half2 h11 = __hmul2(mg_e2m1x2_to_h2((w1_hi >> shift) & 0xFFu), sc1);
                    uint32_t b1[2];
                    __builtin_memcpy(&b1[0], &h10, 4);
                    __builtin_memcpy(&b1[1], &h11, 4);
                    mg_mma_m16n8k16_f16(acc1, a, b1, acc1);
                }
            }
        }

        if (step + 2 < n_steps) {
            __syncthreads();
            const int next2_k0 = (step + 2) * BK;
            issue_a_tile(cur, next2_k0, false);
            issue_ws_tile(cur, next2_k0, false);
            mg_cp_async_commit();
            mg_cp_async_wait<1>();
            __syncthreads();
        } else if (step + 1 < n_steps) {
            mg_cp_async_wait_0();
            __syncthreads();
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

    const int gm0 = m0 + group;
    const int gm1 = m0 + group + 8;
    const int gn0 = n0 + wid * 16 + tid_g * 2;
    const int gn1 = gn0 + 8;
    const bool even_v = ((V & 1) == 0);
    const bool aligned_f2 = even_v && (((uintptr_t)logits_out & 7u) == 0u);
    auto store_pair = [&](int gm, int gn, float v0, float v1) {
        if (gm >= M) return;
        const size_t base = (size_t)gm * (size_t)V + (size_t)gn;
        if (gn + 1 < V && aligned_f2) {
            *reinterpret_cast<float2*>(logits_out + base) = make_float2(finish(v0), finish(v1));
        } else {
            if (gn < V) logits_out[base] = finish(v0);
            if (gn + 1 < V) logits_out[base + 1] = finish(v1);
        }
    };
    store_pair(gm0, gn0, acc0[0], acc0[1]);
    store_pair(gm1, gn0, acc0[2], acc0[3]);
    store_pair(gm0, gn1, acc1[0], acc1[1]);
    store_pair(gm1, gn1, acc1[2], acc1[3]);
}

template <int BN_WARPS>
__global__ void mg_nvfp4_lm_head_argmax_stage1_v3_kernel(
    const __half* __restrict__ A_half,
    const uint8_t* __restrict__ w_fp4,
    const uint8_t* __restrict__ w_sc,
    float* __restrict__ d_part_v,
    int32_t* __restrict__ d_part_i,
    int M,
    int V,
    int K) {
    constexpr int BM = 16;
    constexpr int BK = 256;
    constexpr int BN = BN_WARPS * 16;

    // Static SMEM (BN_WARPS=6): 16,896 + 24,576 + 3,072 + 384 + 384 = 45,312 B (44.25 KiB <= 48 KiB)
    __shared__ __align__(16) __half sh_A[2][BM][BK + 8];
    __shared__ __align__(16) uint4 sh_W[2][BN_WARPS][16][8];
    __shared__ __align__(16) uint4 sh_S[2][BN_WARPS][16];
    __shared__ float sm_max_v[BM][BN_WARPS];
    __shared__ int32_t sm_max_i[BM][BN_WARPS];

    const int n0 = blockIdx.x * BN;
    const int num_blocks_v = gridDim.x;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int group = lane >> 2;
    const int tid_g = lane & 3;
    const int quad_base = group << 2;
    const int ld_r = lane >> 3;
    const int ld_c = lane & 7;
    const int shift = tid_g * 8;
    const int ld_a_row = ((lane & 8) ? 8 : 0) + (lane & 7);
    const int ld_a_col = (lane & 16) ? 8 : 0;
    const int swiz_bit = (group & 1) << 2;

    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int n_blks = K >> 4;
    const int row_fp4_stride = K >> 1;
    const int total_a_u4 = (BM * BK) >> 3;
    const int n_steps = K / BK;

    auto issue_a_tile = [&](int stage, int k0, bool init_oob) {
        for (int idx = threadIdx.x; idx < total_a_u4; idx += blockDim.x) {
            const int r = idx >> 5;
            const int c8 = (idx & 31) << 3;
            if (r < M) {
                mg_cp_async_cg_16(&sh_A[stage][r][c8], A_half + (size_t)r * (size_t)K + (size_t)(k0 + c8));
            } else if (init_oob) {
                *reinterpret_cast<uint4*>(&sh_A[stage][r][c8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };
    auto issue_ws_tile = [&](int stage, int k0, bool init_oob) {
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int rr = p * 4 + ld_r;
            const int gn = n0 + wid * 16 + rr;
            const int sc = ld_c ^ ((rr & 1) << 2);
            if (gn < V) {
                mg_cp_async_cg_16(
                    &sh_W[stage][wid][rr][sc],
                    w_fp4 + (size_t)gn * (size_t)row_fp4_stride + (size_t)(k0 >> 1) + (size_t)ld_c * 16u);
            } else if (init_oob) {
                sh_W[stage][wid][rr][sc] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (lane < 16) {
            const int gn = n0 + wid * 16 + lane;
            if (gn < V) {
                mg_cp_async_cg_16(
                    &sh_S[stage][wid][lane],
                    w_sc + (size_t)gn * (size_t)n_blks + (size_t)(k0 >> 4));
            } else if (init_oob) {
                sh_S[stage][wid][lane] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    issue_a_tile(0, 0, true);
    issue_ws_tile(0, 0, true);
    mg_cp_async_commit();
    if (n_steps > 1) {
        issue_a_tile(1, BK, true);
        issue_ws_tile(1, BK, true);
        mg_cp_async_commit();
        mg_cp_async_wait<1>();
    } else {
        mg_cp_async_wait_0();
    }
    __syncthreads();

    for (int step = 0; step < n_steps; ++step) {
        const int cur = step & 1;
        const uint4 sq0 = sh_S[cur][wid][group];
        const uint4 sq1 = sh_S[cur][wid][8 + group];

        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int col = (half * 4 + tid_g) ^ swiz_bit;
            const uint4 wq0 = sh_W[cur][wid][group][col];
            const uint4 wq1 = sh_W[cur][wid][8 + group][col];
            const uint32_t s0_lo = (half == 0) ? sq0.x : sq0.z;
            const uint32_t s0_hi = (half == 0) ? sq0.y : sq0.w;
            const uint32_t s1_lo = (half == 0) ? sq1.x : sq1.z;
            const uint32_t s1_hi = (half == 0) ? sq1.y : sq1.w;
            #pragma unroll
            for (int kp = 0; kp < 4; ++kp) {
                const uint32_t sw0 = (kp < 2) ? s0_lo : s0_hi;
                const uint16_t s16_0 = (kp & 1) ? (uint16_t)(sw0 >> 16) : (uint16_t)(sw0 & 0xFFFFu);
                __half2 sc0_pair[2];
                mg_e4m3x2_to_h2_pair(s16_0, sc0_pair[0], sc0_pair[1]);

                const uint32_t sw1 = (kp < 2) ? s1_lo : s1_hi;
                const uint16_t s16_1 = (kp & 1) ? (uint16_t)(sw1 >> 16) : (uint16_t)(sw1 & 0xFFFFu);
                __half2 sc1_pair[2];
                mg_e4m3x2_to_h2_pair(s16_1, sc1_pair[0], sc1_pair[1]);

                const int src_lane = quad_base | kp;
                #pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int ks = (kp << 1) | sub;
                    const int ko = half * 128 + ks * 16;
                    uint32_t a[4];
                    mg_load_sh_a_m16k16(a, sh_A[cur], group, tid_g, ko, ld_a_row, ld_a_col);

                    const uint32_t w0_lo = __shfl_sync(0xFFFFFFFFu, sub ? wq0.z : wq0.x, src_lane);
                    const uint32_t w0_hi = __shfl_sync(0xFFFFFFFFu, sub ? wq0.w : wq0.y, src_lane);
                    const __half2 sc0 = sc0_pair[sub];
                    const __half2 h00 = __hmul2(mg_e2m1x2_to_h2((w0_lo >> shift) & 0xFFu), sc0);
                    const __half2 h01 = __hmul2(mg_e2m1x2_to_h2((w0_hi >> shift) & 0xFFu), sc0);
                    uint32_t b0[2];
                    __builtin_memcpy(&b0[0], &h00, 4);
                    __builtin_memcpy(&b0[1], &h01, 4);
                    mg_mma_m16n8k16_f16(acc0, a, b0, acc0);

                    const uint32_t w1_lo = __shfl_sync(0xFFFFFFFFu, sub ? wq1.z : wq1.x, src_lane);
                    const uint32_t w1_hi = __shfl_sync(0xFFFFFFFFu, sub ? wq1.w : wq1.y, src_lane);
                    const __half2 sc1 = sc1_pair[sub];
                    const __half2 h10 = __hmul2(mg_e2m1x2_to_h2((w1_lo >> shift) & 0xFFu), sc1);
                    const __half2 h11 = __hmul2(mg_e2m1x2_to_h2((w1_hi >> shift) & 0xFFu), sc1);
                    uint32_t b1[2];
                    __builtin_memcpy(&b1[0], &h10, 4);
                    __builtin_memcpy(&b1[1], &h11, 4);
                    mg_mma_m16n8k16_f16(acc1, a, b1, acc1);
                }
            }
        }

        if (step + 2 < n_steps) {
            __syncthreads();
            const int next2_k0 = (step + 2) * BK;
            issue_a_tile(cur, next2_k0, false);
            issue_ws_tile(cur, next2_k0, false);
            mg_cp_async_commit();
            mg_cp_async_wait<1>();
            __syncthreads();
        } else if (step + 1 < n_steps) {
            mg_cp_async_wait_0();
            __syncthreads();
        }
    }

    const int gn0 = n0 + wid * 16 + tid_g * 2;
    const int gn1 = gn0 + 8;
    auto quad_argmax4 = [&](float v0, float v1, float v2, float v3, float& out_v, int32_t& out_i) {
        float bv = -FLT_MAX;
        int32_t bi = V;
        auto consider = [&](float v, int32_t idx) {
            if (idx < V && (bi >= V || v > bv || (v == bv && idx < bi))) {
                bv = v;
                bi = idx;
            }
        };
        consider(v0, gn0);
        consider(v1, gn0 + 1);
        consider(v2, gn1);
        consider(v3, gn1 + 1);
        #pragma unroll
        for (int off = 1; off <= 2; off <<= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (oi < V && (bi >= V || ov > bv || (ov == bv && oi < bi))) {
                bv = ov;
                bi = oi;
            }
        }
        out_v = bv;
        out_i = bi;
    };

    float bv0, bv1;
    int32_t bi0, bi1;
    quad_argmax4(acc0[0], acc0[1], acc1[0], acc1[1], bv0, bi0);
    quad_argmax4(acc0[2], acc0[3], acc1[2], acc1[3], bv1, bi1);
    if (tid_g == 0) {
        sm_max_v[group][wid] = bv0;
        sm_max_i[group][wid] = bi0;
        sm_max_v[group + 8][wid] = bv1;
        sm_max_i[group + 8][wid] = bi1;
    }
    __syncthreads();

    if (threadIdx.x < M) {
        const int r = threadIdx.x;
        float bv = -FLT_MAX;
        int32_t bi = V;
        #pragma unroll
        for (int w = 0; w < BN_WARPS; ++w) {
            const float ov = sm_max_v[r][w];
            const int32_t oi = sm_max_i[r][w];
            if (oi < V && (bi >= V || ov > bv || (ov == bv && oi < bi))) {
                bv = ov;
                bi = oi;
            }
        }
        const size_t idx = (size_t)r * (size_t)num_blocks_v + (size_t)blockIdx.x;
        d_part_v[idx] = bv;
        d_part_i[idx] = bi;
    }
}

// ============================================================================
// C1 Wave 3 Lever W3B: Blackwell sm_120a Native m16n8k64 Fused W4A4 FFN
// (in-place on row-major W.fp4 & W.sc, ZERO sc_swiz, ZERO extra weight VRAM).
// ============================================================================
__global__ void mg_quant_bf16_to_nvfp4_rowwise_kernel(
    const __nv_bfloat16* __restrict__ x,
    uint8_t* __restrict__ out_fp4,
    uint8_t* __restrict__ out_sc,
    int M,
    int K,
    float act_pre_scale) {
    const int K_s = K >> 4;
    const int m = blockIdx.y;
    const int blk = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M || blk >= K_s) return;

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
        const float sc = fminf(448.0f, bmax * (act_pre_scale * (1.0f / 6.0f)));
        s_u8 = (uint8_t)__nv_cvt_float_to_fp8(sc, __NV_SATFINITE, __NV_E4M3);
        if (s_u8 == 0u && bmax * act_pre_scale > 1e-6f) s_u8 = 1u;
        const float s_real = mg_e4m3(s_u8);
        if (s_real > 0.0f) inv_s = act_pre_scale / s_real;
    }
    out_sc[(size_t)m * (size_t)K_s + (size_t)blk] = s_u8;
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
    *reinterpret_cast<uint2*>(out_fp4 + (size_t)m * (size_t)(K >> 1) + (size_t)blk * 8u) = make_uint2(w0, w1);
}

// Dynamic per-row two-level NVFP4 quantizer (1 CTA per row, 256 threads):
// Computes exact row_amax across all K elements, sets alpha_r = clamp(2688 / row_amax, 2^-6, 2^20)
// so every 16-elem block uses full E4M3 scale range [0..448] with ZERO clipping and ZERO underflow,
// and writes out_row_inv_alpha[m] = 1 / alpha_r for O(1) epilogue unscaling.
// Single-pass register-cached for K <= 4096 (K_s <= 256, e.g. O_proj); two-pass L2-cached for K > 4096.
__global__ void mg_quant_bf16_to_nvfp4_rowwise_dyn_kernel(
    const __nv_bfloat16* __restrict__ x,
    uint8_t* __restrict__ out_fp4,
    uint8_t* __restrict__ out_sc,
    float* __restrict__ out_row_inv_alpha,
    int M,
    int K) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int K_s = K >> 4;
    const __nv_bfloat16* xr = x + (size_t)m * (size_t)K;
    uint8_t* dst_fp4 = out_fp4 + (size_t)m * (size_t)(K >> 1);
    uint8_t* dst_sc = out_sc + (size_t)m * (size_t)K_s;
    __shared__ float smem[32];

    if (K_s <= (int)blockDim.x) {
        const int blk = threadIdx.x;
        const bool active = (blk < K_s);
        float vals[16];
        float bmax = 0.0f;
        if (active) {
            const uint4* row4 = reinterpret_cast<const uint4*>(xr + (size_t)blk * 16u);
            const uint4 r0 = row4[0];
            const uint4 r1 = row4[1];
            const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
            const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&r1);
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
        }
        const float row_amax = mg_block_max(bmax, smem);
        float inv_a = 1.0f;
        const float alpha_r = mg_dyn_nvfp4_row_alpha(row_amax, inv_a);
        if (threadIdx.x == 0) out_row_inv_alpha[m] = inv_a;
        if (!active) return;

        uint8_t s_u8 = 0u;
        float inv_s = 0.0f;
        if (bmax > 0.0f) {
            const float sc = fminf(448.0f, bmax * (alpha_r * (1.0f / 6.0f)));
            s_u8 = (uint8_t)__nv_cvt_float_to_fp8(sc, __NV_SATFINITE, __NV_E4M3);
            if (s_u8 == 0u && bmax * alpha_r > 1e-6f) s_u8 = 1u;
            const float s_real = mg_e4m3(s_u8);
            if (s_real > 0.0f) inv_s = alpha_r / s_real;
        }
        dst_sc[blk] = s_u8;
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
        *reinterpret_cast<uint2*>(dst_fp4 + (size_t)blk * 8u) = make_uint2(w0, w1);
        return;
    }

    float tmax = 0.0f;
    for (int blk = threadIdx.x; blk < K_s; blk += blockDim.x) {
        const uint4* row4 = reinterpret_cast<const uint4*>(xr + (size_t)blk * 16u);
        const uint4 r0 = row4[0];
        const uint4 r1 = row4[1];
        const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
        const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&r1);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f0 = __bfloat1622float2(p0[i]);
            const float2 f1 = __bfloat1622float2(p1[i]);
            tmax = fmaxf(tmax, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
        }
    }
    const float row_amax = mg_block_max(tmax, smem);
    float inv_a = 1.0f;
    const float alpha_r = mg_dyn_nvfp4_row_alpha(row_amax, inv_a);
    if (threadIdx.x == 0) out_row_inv_alpha[m] = inv_a;

    for (int blk = threadIdx.x; blk < K_s; blk += blockDim.x) {
        const uint4* row4 = reinterpret_cast<const uint4*>(xr + (size_t)blk * 16u);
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
            const float sc = fminf(448.0f, bmax * (alpha_r * (1.0f / 6.0f)));
            s_u8 = (uint8_t)__nv_cvt_float_to_fp8(sc, __NV_SATFINITE, __NV_E4M3);
            if (s_u8 == 0u && bmax * alpha_r > 1e-6f) s_u8 = 1u;
            const float s_real = mg_e4m3(s_u8);
            if (s_real > 0.0f) inv_s = alpha_r / s_real;
        }
        dst_sc[blk] = s_u8;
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
        *reinterpret_cast<uint2*>(dst_fp4 + (size_t)blk * 8u) = make_uint2(w0, w1);
    }
}

// 4-warp (128 threads, BN_WARPS=4) fused gate+up+SwiGLU+inline NVFP4 quant kernel on sm_120a.
// All 4 warps share ONE sm_a[2][16][80] + sm_sfa[2][16][2] (4x A reuse, 13.75 KiB SMEM).
// Each warp owns 8 interleaved gate+up pairs (16 weight rows = 2 N-tiles -> 32 inter cols/CTA).
// Supports SPLIT_K=1 (inline SwiGLU + NVFP4 quant reusing sm_b) and SPLIT_K=2 (1,248 CTAs = 94.9% SM fill).
template <int SPLIT_K = 1>
__global__ void __launch_bounds__(128, 4) mg_nvfp4_gate_up_swiglu_w4a4_tc_mw_kernel(
    const uint8_t* __restrict__ x_fp4,
    const uint8_t* __restrict__ x_sc,
    const uint8_t* __restrict__ wg_fp4, const uint8_t* __restrict__ wg_sc, float gsg,
    const uint8_t* __restrict__ wu_fp4, const uint8_t* __restrict__ wu_sc, float gsu,
    uint8_t* __restrict__ act_fp4_out,
    uint8_t* __restrict__ act_sc_out,
    __nv_bfloat16* __restrict__ act_bf16_out,
    float* __restrict__ splitk_buf,
    int M,
    int inter,
    int K,
    float out_act_pre_scale,
    const float* __restrict__ row_scale = nullptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    constexpr int BN_WARPS = 4;
    constexpr int BN_INTER = BN_WARPS * 8; // 32 output channels (64 interleaved gate+up weight rows)
    const int j_base = blockIdx.x * BN_INTER;
    const int sk = (SPLIT_K > 1) ? blockIdx.y : 0;
    if (j_base >= inter) return;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int mat = lane >> 3;
    const int sub_r = lane & 7;

    const int total_k_tiles = K >> 7;
    const int tiles_per_sk = (SPLIT_K > 1) ? ((total_k_tiles + SPLIT_K - 1) / SPLIT_K) : total_k_tiles;
    const int kt_start = (SPLIT_K > 1) ? (sk * tiles_per_sk) : 0;
    const int kt_end = (SPLIT_K > 1) ? min(total_k_tiles, kt_start + tiles_per_sk) : total_k_tiles;

    if constexpr (SPLIT_K > 1) {
        if (kt_start >= kt_end) {
            const size_t mn = (size_t)M * (size_t)inter;
            float* g_part = splitk_buf + (size_t)(2 * sk + 0) * mn;
            float* u_part = splitk_buf + (size_t)(2 * sk + 1) * mn;
            #pragma unroll
            for (int s = 0; s < 2; ++s) {
                const int j = j_base + wid * 8 + s * 4 + t;
                if (j < inter) {
                    if (g < M) {
                        g_part[(size_t)g * (size_t)inter + (size_t)j] = 0.0f;
                        u_part[(size_t)g * (size_t)inter + (size_t)j] = 0.0f;
                    }
                    if (g + 8 < M) {
                        g_part[(size_t)(g + 8) * (size_t)inter + (size_t)j] = 0.0f;
                        u_part[(size_t)(g + 8) * (size_t)inter + (size_t)j] = 0.0f;
                    }
                }
            }
            return;
        }
    }

    // Static SMEM: 2*16*80 (2,560) + max(2*64*80=10,240, 16*36*4=2,304) + 2*16*8 (256) + 2*64*8 (1,024)
    //            = 14,080 B (13.75 KiB <= 48 KiB)
    __shared__ __align__(16) uint8_t sm_a[2][16][80];
    __shared__ __align__(16) union {
        uint8_t b[2][64][80];
        float swiglu[16][36];
    } sm_b_u;
    __shared__ __align__(8) uint32_t sm_sfa[2][16][2];
    __shared__ __align__(8) uint32_t sm_sfb[2][64][2];

    const int K_bytes = K >> 1;
    const int K_s = K >> 4;
    const int b_row_base = wid * 16;

    auto issue_stage = [&](int st, int k_byte, int k_s) {
        if (tid < 64) {
            const int r = tid >> 2;
            const int c4 = tid & 3;
            const int bcol = k_byte + (c4 << 4);
            if (r < M && bcol < K_bytes) {
                mg_cp_async_cg_16(&sm_a[st][r][c4 << 4], x_fp4 + (size_t)r * (size_t)K_bytes + (size_t)bcol);
            } else {
                *reinterpret_cast<uint4*>(&sm_a[st][r][c4 << 4]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        #pragma unroll
        for (int idx = tid; idx < 64 * 4; idx += 128) {
            const int r = idx >> 2;
            const int c4 = idx & 3;
            const int j = j_base + (r >> 1);
            const int bcol = k_byte + (c4 << 4);
            if (j < inter && bcol < K_bytes) {
                const uint8_t* w_src = (r & 1) ? wu_fp4 : wg_fp4;
                mg_cp_async_cg_16(&sm_b_u.b[st][r][c4 << 4], w_src + (size_t)j * (size_t)K_bytes + (size_t)bcol);
            } else {
                *reinterpret_cast<uint4*>(&sm_b_u.b[st][r][c4 << 4]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (tid < 16) {
            if (tid < M) {
                mg_cp_async_ca_8(&sm_sfa[st][tid][0], x_sc + (size_t)tid * (size_t)K_s + (size_t)k_s);
            } else {
                sm_sfa[st][tid][0] = 0u;
                sm_sfa[st][tid][1] = 0u;
            }
        }
        if (tid >= 64) {
            const int sr = tid - 64;
            const int j = j_base + (sr >> 1);
            if (j < inter) {
                const uint8_t* s_src = (sr & 1) ? wu_sc : wg_sc;
                mg_cp_async_ca_8(&sm_sfb[st][sr][0], s_src + (size_t)j * (size_t)K_s + (size_t)k_s);
            } else {
                sm_sfb[st][sr][0] = 0u;
                sm_sfb[st][sr][1] = 0u;
            }
        }
        mg_cp_async_commit();
    };

    float acc[2][4];
    #pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        acc[ni][0] = acc[ni][1] = acc[ni][2] = acc[ni][3] = 0.0f;
    }

    issue_stage(0, kt_start * 64, kt_start * 8);
    for (int kt = kt_start; kt < kt_end; ++kt) {
        const int cur_st = (kt - kt_start) & 1;
        if (kt + 1 < kt_end) {
            issue_stage(cur_st ^ 1, (kt + 1) * 64, (kt + 1) * 8);
            mg_cp_async_wait<1>();
        } else {
            mg_cp_async_wait<0>();
        }
        __syncthreads();

        #pragma unroll
        for (int k_step = 0; k_step < 2; ++k_step) {
            const int byte_off = k_step * 32;
            const uint32_t sfa = sm_sfa[cur_st][(t & 1) * 8 + g][k_step];
            const uint32_t sfb = sm_sfb[cur_st][b_row_base + (t & 1) * 8 + g][k_step];

            uint32_t a0, a1, a2, a3;
            const int ar = ((mat & 1) << 3) + sub_r;
            const int ac = byte_off + ((mat >= 2) ? 16 : 0);
            mg_ldmatrix_x4(a0, a1, a2, a3, &sm_a[cur_st][ar][ac]);

            uint32_t b0_0, b1_0, b0_1, b1_1;
            const int br = b_row_base + (mat >> 1) * 8 + sub_r;
            const int bc = byte_off + ((mat & 1) << 4);
            mg_ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, &sm_b_u.b[cur_st][br][bc]);

            mg_mma_nvfp4_m16n8k64<0, 0>(acc[0][0], acc[0][1], acc[0][2], acc[0][3], a0, a1, a2, a3, b0_0, b1_0, sfa, sfb);
            mg_mma_nvfp4_m16n8k64<0, 1>(acc[1][0], acc[1][1], acc[1][2], acc[1][3], a0, a1, a2, a3, b0_1, b1_1, sfa, sfb);
        }
        if (kt + 1 < kt_end) {
            __syncthreads();
        }
    }

    if constexpr (SPLIT_K == 1) {
        const float rs0 = (row_scale && g < M) ? row_scale[g] : 1.0f;
        const float rs8 = (row_scale && g + 8 < M) ? row_scale[g + 8] : 1.0f;
        const float gsg0 = gsg * rs0;
        const float gsu0 = gsu * rs0;
        const float gsg8 = gsg * rs8;
        const float gsu8 = gsu * rs8;
        float y0[2], y8[2];
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            const float g0 = acc[s][0] * gsg0;
            const float u0 = acc[s][1] * gsu0;
            y0[s] = (g0 / (1.0f + expf(-g0))) * u0;
            const float g8 = acc[s][2] * gsg8;
            const float u8 = acc[s][3] * gsu8;
            y8[s] = (g8 / (1.0f + expf(-g8))) * u8;
        }

        if (act_bf16_out) {
            #pragma unroll
            for (int s = 0; s < 2; ++s) {
                const int j = j_base + wid * 8 + s * 4 + t;
                if (j < inter) {
                    if (g < M) act_bf16_out[(size_t)g * (size_t)inter + (size_t)j] = mg_f2bf(y0[s]);
                    if (g + 8 < M) act_bf16_out[(size_t)(g + 8) * (size_t)inter + (size_t)j] = mg_f2bf(y8[s]);
                }
            }
        }

        if (act_fp4_out && act_sc_out) {
            const int inter_half = inter >> 1;
            const int inter_s = inter >> 4;
            // Ensure all warps have finished reading sm_b_u.b before aliasing sm_b_u.swiglu
            __syncthreads();
            sm_b_u.swiglu[g][wid * 8 + t] = y0[0];
            sm_b_u.swiglu[g][wid * 8 + 4 + t] = y0[1];
            sm_b_u.swiglu[g + 8][wid * 8 + t] = y8[0];
            sm_b_u.swiglu[g + 8][wid * 8 + 4 + t] = y8[1];
            __syncthreads();

            // 128 threads = 32 quads = 16 rows x 2 blocks of 16 channels
            const int quad = tid >> 2;
            const int qlane = tid & 3;
            const int qr = quad >> 1;
            const int qb = quad & 1;
            const int blk_j = (j_base >> 4) + qb;
            const int col0 = qb * 16 + qlane * 4;
            const float v0 = sm_b_u.swiglu[qr][col0 + 0];
            const float v1 = sm_b_u.swiglu[qr][col0 + 1];
            const float v2 = sm_b_u.swiglu[qr][col0 + 2];
            const float v3 = sm_b_u.swiglu[qr][col0 + 3];
            float bmax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
            bmax = fmaxf(bmax, __shfl_xor_sync(0xFFFFFFFFu, bmax, 1));
            bmax = fmaxf(bmax, __shfl_xor_sync(0xFFFFFFFFu, bmax, 2));
            uint8_t s_u8 = 0u;
            float inv_s = 0.0f;
            if (bmax > 0.0f) {
                const float sc = fminf(448.0f, bmax * (out_act_pre_scale * (1.0f / 6.0f)));
                s_u8 = (uint8_t)__nv_cvt_float_to_fp8(sc, __NV_SATFINITE, __NV_E4M3);
                if (s_u8 == 0u && bmax * out_act_pre_scale > 1e-6f) s_u8 = 1u;
                const float s_real = mg_e4m3(s_u8);
                if (s_real > 0.0f) inv_s = out_act_pre_scale / s_real;
            }
            const uint32_t b0 = (uint8_t)__nv_cvt_float2_to_fp4x2(
                make_float2(v0 * inv_s, v1 * inv_s), __NV_E2M1, cudaRoundNearest);
            const uint32_t b1 = (uint8_t)__nv_cvt_float2_to_fp4x2(
                make_float2(v2 * inv_s, v3 * inv_s), __NV_E2M1, cudaRoundNearest);
            const uint32_t pair16 = b0 | (b1 << 8);
            const uint32_t p_xor1 = __shfl_xor_sync(0xFFFFFFFFu, pair16, 1);
            const uint32_t w_half = pair16 | (p_xor1 << 16);
            const uint32_t w1 = __shfl_xor_sync(0xFFFFFFFFu, w_half, 2);
            if (qlane == 0 && qr < M && blk_j < inter_s) {
                // Normal L2-cached stores: act_fp4/act_sc (~176 KB) stay hot in L2 for down_proj!
                *reinterpret_cast<uint2*>(
                    act_fp4_out + (size_t)qr * (size_t)inter_half + (size_t)blk_j * 8u) =
                    make_uint2(w_half, w1);
                act_sc_out[(size_t)qr * (size_t)inter_s + (size_t)blk_j] = s_u8;
            }
        }
    } else {
        const size_t mn = (size_t)M * (size_t)inter;
        float* g_part = splitk_buf + (size_t)(2 * sk + 0) * mn;
        float* u_part = splitk_buf + (size_t)(2 * sk + 1) * mn;
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int j = j_base + wid * 8 + s * 4 + t;
            if (j < inter) {
                if (g < M) {
                    g_part[(size_t)g * (size_t)inter + (size_t)j] = acc[s][0];
                    u_part[(size_t)g * (size_t)inter + (size_t)j] = acc[s][1];
                }
                if (g + 8 < M) {
                    g_part[(size_t)(g + 8) * (size_t)inter + (size_t)j] = acc[s][2];
                    u_part[(size_t)(g + 8) * (size_t)inter + (size_t)j] = acc[s][3];
                }
            }
        }
    }
#else
    (void)x_fp4; (void)x_sc; (void)wg_fp4; (void)wg_sc; (void)gsg;
    (void)wu_fp4; (void)wu_sc; (void)gsu; (void)act_fp4_out; (void)act_sc_out;
    (void)act_bf16_out; (void)splitk_buf; (void)M; (void)inter; (void)K; (void)out_act_pre_scale; (void)row_scale;
#endif
}

template <int SPLIT_K>
__global__ void mg_gate_up_splitk_swiglu_quant_nvfp4_kernel(
    const float* __restrict__ splitk_buf,
    float gsg,
    float gsu,
    uint8_t* __restrict__ act_fp4_out,
    uint8_t* __restrict__ act_sc_out,
    __nv_bfloat16* __restrict__ act_bf16_out,
    int M,
    int inter,
    float out_act_pre_scale,
    const float* __restrict__ row_scale = nullptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    const int inter_s = inter >> 4;
    const int inter_half = inter >> 1;
    const int total_blks = M * inter_s;
    const int quad_global = blockIdx.x * (blockDim.x >> 2) + (threadIdx.x >> 2);
    const int qlane = threadIdx.x & 3;
    const bool active = (quad_global < total_blks);

    int m = 0;
    int blk_j = 0;
    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    if (active) {
        m = quad_global / inter_s;
        blk_j = quad_global - m * inter_s;
        const int col0 = blk_j * 16 + qlane * 4;
        const size_t mn = (size_t)M * (size_t)inter;
        const size_t off = (size_t)m * (size_t)inter + (size_t)col0;
        float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
        float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
        #pragma unroll
        for (int s = 0; s < SPLIT_K; ++s) {
            const float4 gv = *reinterpret_cast<const float4*>(splitk_buf + (size_t)(2 * s + 0) * mn + off);
            const float4 uv = *reinterpret_cast<const float4*>(splitk_buf + (size_t)(2 * s + 1) * mn + off);
            g0 += gv.x; g1 += gv.y; g2 += gv.z; g3 += gv.w;
            u0 += uv.x; u1 += uv.y; u2 += uv.z; u3 += uv.w;
        }
        const float rs = row_scale ? row_scale[m] : 1.0f;
        const float eff_gsg = gsg * rs;
        const float eff_gsu = gsu * rs;
        auto swiglu_f = [&](float g_raw, float u_raw) -> float {
            const float gv = g_raw * eff_gsg;
            return (gv / (1.0f + expf(-gv))) * (u_raw * eff_gsu);
        };
        v0 = swiglu_f(g0, u0);
        v1 = swiglu_f(g1, u1);
        v2 = swiglu_f(g2, u2);
        v3 = swiglu_f(g3, u3);
        if (act_bf16_out) {
            uint2 bv;
            bv.x = mg_pack_bf16x2(v0, v1);
            bv.y = mg_pack_bf16x2(v2, v3);
            *reinterpret_cast<uint2*>(act_bf16_out + off) = bv;
        }
    }

    if (act_fp4_out && act_sc_out) {
        float bmax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        bmax = fmaxf(bmax, __shfl_xor_sync(0xFFFFFFFFu, bmax, 1));
        bmax = fmaxf(bmax, __shfl_xor_sync(0xFFFFFFFFu, bmax, 2));
        uint8_t s_u8 = 0u;
        float inv_s = 0.0f;
        if (bmax > 0.0f) {
            const float sc = fminf(448.0f, bmax * (out_act_pre_scale * (1.0f / 6.0f)));
            s_u8 = (uint8_t)__nv_cvt_float_to_fp8(sc, __NV_SATFINITE, __NV_E4M3);
            if (s_u8 == 0u && bmax * out_act_pre_scale > 1e-6f) s_u8 = 1u;
            const float s_real = mg_e4m3(s_u8);
            if (s_real > 0.0f) inv_s = out_act_pre_scale / s_real;
        }
        const uint32_t b0 = (uint8_t)__nv_cvt_float2_to_fp4x2(
            make_float2(v0 * inv_s, v1 * inv_s), __NV_E2M1, cudaRoundNearest);
        const uint32_t b1 = (uint8_t)__nv_cvt_float2_to_fp4x2(
            make_float2(v2 * inv_s, v3 * inv_s), __NV_E2M1, cudaRoundNearest);
        const uint32_t pair16 = b0 | (b1 << 8);
        const uint32_t p_xor1 = __shfl_xor_sync(0xFFFFFFFFu, pair16, 1);
        const uint32_t w_half = pair16 | (p_xor1 << 16);
        const uint32_t w1 = __shfl_xor_sync(0xFFFFFFFFu, w_half, 2);
        if (active && qlane == 0) {
            *reinterpret_cast<uint2*>(
                act_fp4_out + (size_t)m * (size_t)inter_half + (size_t)blk_j * 8u) =
                make_uint2(w_half, w1);
            act_sc_out[(size_t)m * (size_t)inter_s + (size_t)blk_j] = s_u8;
        }
    }
#else
    (void)splitk_buf; (void)gsg; (void)gsu;
    (void)act_fp4_out; (void)act_sc_out; (void)act_bf16_out; (void)M; (void)inter; (void)out_act_pre_scale; (void)row_scale;
#endif
}

// Multi-warp (BN_WARPS=6, 192 threads, BN=48) Blackwell sm_120a NVFP4xNVFP4 down_proj kernel.
// 6x A reuse, 1 N-tile/warp (~48-56 regs/thread -> 0 spills, 4-6 CTAs/SM), 11.0 KiB SMEM.
// For down_proj N=6656, K=19968, SK=4: ceil(6656/48)*4 = 139*4 = 556 CTAs = 2.96 waves (98.6% SM fill!).
template <int BN_WARPS, int SPLIT_K>
__global__ void __launch_bounds__(BN_WARPS * 32, 4) mg_nvfp4_w4a4_tc_splitk_mw_kernel(
    const uint8_t* __restrict__ X_fp4,
    const uint8_t* __restrict__ X_sc,
    const uint8_t* __restrict__ W_fp4,
    const uint8_t* __restrict__ W_sc,
    float global_scale,
    __nv_bfloat16* __restrict__ C_bf16,
    float* __restrict__ C_part,
    int M,
    int N,
    int K,
    const float* __restrict__ row_scale = nullptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    constexpr int BN = BN_WARPS * 8;
    static_assert(BN_WARPS * 32 >= 64 + BN, "CTA thread count must cover sm_a and sm_sfb loads");
    const int n_base = blockIdx.x * BN;
    const int sk = blockIdx.y;
    if (n_base >= N) return;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int total_k_tiles = K >> 7;
    const int tiles_per_sk = (total_k_tiles + SPLIT_K - 1) / SPLIT_K;
    const int kt_start = sk * tiles_per_sk;
    const int kt_end = min(total_k_tiles, kt_start + tiles_per_sk);
    if (kt_start >= kt_end) {
        if constexpr (SPLIT_K > 1) {
            float* pbase = C_part + (size_t)sk * (size_t)M * (size_t)N;
            const int gc = n_base + wid * 8 + t * 2;
            const bool even_n = ((N & 1) == 0);
            if (g < M) {
                if (gc + 1 < N && even_n) {
                    *reinterpret_cast<float2*>(pbase + (size_t)g * (size_t)N + (size_t)gc) = make_float2(0.0f, 0.0f);
                } else {
                    if (gc < N) pbase[(size_t)g * (size_t)N + (size_t)gc] = 0.0f;
                    if (gc + 1 < N) pbase[(size_t)g * (size_t)N + (size_t)(gc + 1)] = 0.0f;
                }
            }
            if (g + 8 < M) {
                if (gc + 1 < N && even_n) {
                    *reinterpret_cast<float2*>(pbase + (size_t)(g + 8) * (size_t)N + (size_t)gc) = make_float2(0.0f, 0.0f);
                } else {
                    if (gc < N) pbase[(size_t)(g + 8) * (size_t)N + (size_t)gc] = 0.0f;
                    if (gc + 1 < N) pbase[(size_t)(g + 8) * (size_t)N + (size_t)(gc + 1)] = 0.0f;
                }
            }
        }
        return;
    }

    // Static SMEM (BN_WARPS=6, BN=48): 2*16*80 (2,560) + 2*48*80 (7,680) + 2*16*8 (256) + 2*48*8 (768)
    //                                = 11,264 B (11.0 KiB <= 48 KiB)
    __shared__ __align__(16) uint8_t sm_a[2][16][80];
    __shared__ __align__(16) uint8_t sm_b[2][BN][80];
    __shared__ __align__(8) uint32_t sm_sfa[2][16][2];
    __shared__ __align__(8) uint32_t sm_sfb[2][BN][2];

    const int mat = lane >> 3;
    const int sub_r = lane & 7;
    const int K_bytes = K >> 1;
    const int K_s = K >> 4;
    const int b_row_base = wid * 8;

    auto issue_stage = [&](int st, int k_byte, int k_s) {
        if (tid < 64) {
            const int r = tid >> 2;
            const int c4 = tid & 3;
            const int bcol = k_byte + (c4 << 4);
            if (r < M && bcol < K_bytes) {
                mg_cp_async_cg_16(&sm_a[st][r][c4 << 4], X_fp4 + (size_t)r * (size_t)K_bytes + (size_t)bcol);
            } else {
                *reinterpret_cast<uint4*>(&sm_a[st][r][c4 << 4]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        #pragma unroll
        for (int idx = tid; idx < BN * 4; idx += BN_WARPS * 32) {
            const int r = idx >> 2;
            const int c4 = idx & 3;
            const int row = n_base + r;
            const int bcol = k_byte + (c4 << 4);
            if (row < N && bcol < K_bytes) {
                mg_cp_async_cg_16(&sm_b[st][r][c4 << 4], W_fp4 + (size_t)row * (size_t)K_bytes + (size_t)bcol);
            } else {
                *reinterpret_cast<uint4*>(&sm_b[st][r][c4 << 4]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (tid < 16) {
            if (tid < M) {
                mg_cp_async_ca_8(&sm_sfa[st][tid][0], X_sc + (size_t)tid * (size_t)K_s + (size_t)k_s);
            } else {
                sm_sfa[st][tid][0] = 0u;
                sm_sfa[st][tid][1] = 0u;
            }
        }
        if (tid >= 64 && tid < 64 + BN) {
            const int sr = tid - 64;
            const int row = n_base + sr;
            if (row < N) {
                mg_cp_async_ca_8(&sm_sfb[st][sr][0], W_sc + (size_t)row * (size_t)K_s + (size_t)k_s);
            } else {
                sm_sfb[st][sr][0] = 0u;
                sm_sfb[st][sr][1] = 0u;
            }
        }
        mg_cp_async_commit();
    };

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    issue_stage(0, kt_start * 64, kt_start * 8);
    for (int kt = kt_start; kt < kt_end; ++kt) {
        const int cur_st = (kt - kt_start) & 1;
        if (kt + 1 < kt_end) {
            issue_stage(cur_st ^ 1, (kt + 1) * 64, (kt + 1) * 8);
            mg_cp_async_wait<1>();
        } else {
            mg_cp_async_wait<0>();
        }
        __syncthreads();

        #pragma unroll
        for (int k_step = 0; k_step < 2; ++k_step) {
            const int byte_off = k_step * 32;
            const uint32_t sfa = sm_sfa[cur_st][(t & 1) * 8 + g][k_step];
            const uint32_t sfb = sm_sfb[cur_st][b_row_base + g][k_step];

            uint32_t a0, a1, a2, a3;
            const int ar = ((mat & 1) << 3) + sub_r;
            const int ac = byte_off + ((mat >= 2) ? 16 : 0);
            mg_ldmatrix_x4(a0, a1, a2, a3, &sm_a[cur_st][ar][ac]);

            uint32_t b0, b1;
            const int br = b_row_base + sub_r;
            const int bc = byte_off + ((mat & 1) << 4);
            mg_ldmatrix_x2(b0, b1, &sm_b[cur_st][br][bc]);

            mg_mma_nvfp4_m16n8k64<0, 0>(acc[0], acc[1], acc[2], acc[3], a0, a1, a2, a3, b0, b1, sfa, sfb);
        }
        if (kt + 1 < kt_end) {
            __syncthreads();
        }
    }

    const int gc = n_base + wid * 8 + t * 2;
    const bool even_n = ((N & 1) == 0);
    if constexpr (SPLIT_K == 1) {
        if (g < M) {
            const float gs0 = row_scale ? (global_scale * row_scale[g]) : global_scale;
            if (gc + 1 < N && even_n) {
                *reinterpret_cast<uint32_t*>(C_bf16 + (size_t)g * (size_t)N + (size_t)gc) =
                    mg_pack_bf16x2(acc[0] * gs0, acc[1] * gs0);
            } else {
                if (gc < N) C_bf16[(size_t)g * (size_t)N + (size_t)gc] = mg_f2bf(acc[0] * gs0);
                if (gc + 1 < N) C_bf16[(size_t)g * (size_t)N + (size_t)(gc + 1)] = mg_f2bf(acc[1] * gs0);
            }
        }
        if (g + 8 < M) {
            const float gs8 = row_scale ? (global_scale * row_scale[g + 8]) : global_scale;
            if (gc + 1 < N && even_n) {
                *reinterpret_cast<uint32_t*>(C_bf16 + (size_t)(g + 8) * (size_t)N + (size_t)gc) =
                    mg_pack_bf16x2(acc[2] * gs8, acc[3] * gs8);
            } else {
                if (gc < N) C_bf16[(size_t)(g + 8) * (size_t)N + (size_t)gc] = mg_f2bf(acc[2] * gs8);
                if (gc + 1 < N) C_bf16[(size_t)(g + 8) * (size_t)N + (size_t)(gc + 1)] = mg_f2bf(acc[3] * gs8);
            }
        }
    } else {
        float* pbase = C_part + (size_t)sk * (size_t)M * (size_t)N;
        if (g < M) {
            if (gc + 1 < N && even_n) {
                *reinterpret_cast<float2*>(pbase + (size_t)g * (size_t)N + (size_t)gc) = make_float2(acc[0], acc[1]);
            } else {
                if (gc < N) pbase[(size_t)g * (size_t)N + (size_t)gc] = acc[0];
                if (gc + 1 < N) pbase[(size_t)g * (size_t)N + (size_t)(gc + 1)] = acc[1];
            }
        }
        if (g + 8 < M) {
            if (gc + 1 < N && even_n) {
                *reinterpret_cast<float2*>(pbase + (size_t)(g + 8) * (size_t)N + (size_t)gc) = make_float2(acc[2], acc[3]);
            } else {
                if (gc < N) pbase[(size_t)(g + 8) * (size_t)N + (size_t)gc] = acc[2];
                if (gc + 1 < N) pbase[(size_t)(g + 8) * (size_t)N + (size_t)(gc + 1)] = acc[3];
            }
        }
    }
#else
    (void)X_fp4; (void)X_sc; (void)W_fp4; (void)W_sc; (void)global_scale;
    (void)C_bf16; (void)C_part; (void)M; (void)N; (void)K; (void)row_scale;
#endif
}

// Coalesced K_TILE=256 (128 B full cache-line weight loads + 16 B scale loads), BN_INTER=32
// (2 N-tiles/warp, 624 CTAs = 0.83 wave on 188 SMs at 4 CTAs/SM -> 0 tail wave, 2x A reuse,
// bank-conflict-free XOR-swizzled 22.5 KiB SMEM).
template <int SPLIT_K = 1>
__global__ void __launch_bounds__(128, 4) mg_nvfp4_gate_up_swiglu_w4a4_tc_coal256_kernel(
    const uint8_t* __restrict__ x_fp4,
    const uint8_t* __restrict__ x_sc,
    const uint8_t* __restrict__ wg_fp4, const uint8_t* __restrict__ wg_sc, float gsg,
    const uint8_t* __restrict__ wu_fp4, const uint8_t* __restrict__ wu_sc, float gsu,
    uint8_t* __restrict__ act_fp4_out,
    uint8_t* __restrict__ act_sc_out,
    __nv_bfloat16* __restrict__ act_bf16_out,
    float* __restrict__ splitk_buf,
    int M,
    int inter,
    int K,
    float out_act_pre_scale,
    const float* __restrict__ row_scale = nullptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    constexpr int BN_WARPS = 4;
    constexpr int BN_INTER = BN_WARPS * 8; // 32 output channels (64 interleaved gate+up weight rows = 2 NVFP4 quant blocks)
    const int j_base = blockIdx.x * BN_INTER;
    const int sk = (SPLIT_K > 1) ? blockIdx.y : 0;
    if (j_base >= inter) return;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int mat = lane >> 3;
    const int sub_r = lane & 7;

    const int total_k_tiles = K >> 8;
    const int tiles_per_sk = (SPLIT_K > 1) ? ((total_k_tiles + SPLIT_K - 1) / SPLIT_K) : total_k_tiles;
    const int kt_start = (SPLIT_K > 1) ? (sk * tiles_per_sk) : 0;
    const int kt_end = (SPLIT_K > 1) ? min(total_k_tiles, kt_start + tiles_per_sk) : total_k_tiles;

    if constexpr (SPLIT_K > 1) {
        if (kt_start >= kt_end) {
            const size_t mn = (size_t)M * (size_t)inter;
            float* g_part = splitk_buf + (size_t)(2 * sk + 0) * mn;
            float* u_part = splitk_buf + (size_t)(2 * sk + 1) * mn;
            #pragma unroll
            for (int s = 0; s < 2; ++s) {
                const int j = j_base + wid * 8 + s * 4 + t;
                if (j < inter) {
                    if (g < M) {
                        g_part[(size_t)g * (size_t)inter + (size_t)j] = 0.0f;
                        u_part[(size_t)g * (size_t)inter + (size_t)j] = 0.0f;
                    }
                    if (g + 8 < M) {
                        g_part[(size_t)(g + 8) * (size_t)inter + (size_t)j] = 0.0f;
                        u_part[(size_t)(g + 8) * (size_t)inter + (size_t)j] = 0.0f;
                    }
                }
            }
            return;
        }
    }

    // 22.5 KiB total SMEM (4 CTAs/SM = 90 KiB < 99 KiB on sm_120a), bank-conflict-free XOR swizzle on 16B chunks.
    __shared__ __align__(16) uint8_t sm_a[2][16][128];
    __shared__ __align__(16) union {
        uint8_t b[2][64][128];
        float swiglu[16][36];
    } sm_b_u;
    __shared__ __align__(16) uint32_t sm_sfa[2][16][4];
    __shared__ __align__(16) uint32_t sm_sfb[2][64][4];

    const int K_bytes = K >> 1;
    const int K_s = K >> 4;
    const int b_row_base = wid * 16;

    auto issue_stage = [&](int st, int k_byte, int k_s, bool init_oob) {
        {
            const int ar = tid >> 3;
            const int ac = tid & 7;
            const int ac_swiz = ac ^ (ar & 7);
            if (ar < M) {
                mg_cp_async_cg_16(&sm_a[st][ar][ac_swiz << 4], x_fp4 + (size_t)ar * (size_t)K_bytes + (size_t)(k_byte + (ac << 4)));
            } else if (init_oob) {
                *reinterpret_cast<uint4*>(&sm_a[st][ar][ac_swiz << 4]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        #pragma unroll
        for (int idx = tid; idx < 64 * 8; idx += 128) {
            const int r = idx >> 3;
            const int c8 = idx & 7;
            const int c8_swiz = c8 ^ (r & 7);
            const int j = j_base + (r >> 1);
            if (j < inter) {
                const uint8_t* w_src = (r & 1) ? wu_fp4 : wg_fp4;
                mg_cp_async_cg_16(&sm_b_u.b[st][r][c8_swiz << 4], w_src + (size_t)j * (size_t)K_bytes + (size_t)(k_byte + (c8 << 4)));
            } else if (init_oob) {
                *reinterpret_cast<uint4*>(&sm_b_u.b[st][r][c8_swiz << 4]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (tid < 16) {
            if (tid < M) {
                mg_cp_async_cg_16(&sm_sfa[st][tid][0], x_sc + (size_t)tid * (size_t)K_s + (size_t)k_s);
            } else if (init_oob) {
                *reinterpret_cast<uint4*>(&sm_sfa[st][tid][0]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (tid >= 64) {
            const int sr = tid - 64;
            const int j = j_base + (sr >> 1);
            if (j < inter) {
                const uint8_t* s_src = (sr & 1) ? wu_sc : wg_sc;
                mg_cp_async_cg_16(&sm_sfb[st][sr][0], s_src + (size_t)j * (size_t)K_s + (size_t)k_s);
            } else if (init_oob) {
                *reinterpret_cast<uint4*>(&sm_sfb[st][sr][0]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        mg_cp_async_commit();
    };

    float acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

    issue_stage(0, kt_start * 128, kt_start * 16, true);
    for (int kt = kt_start; kt < kt_end; ++kt) {
        const int cur_st = (kt - kt_start) & 1;
        if (kt + 1 < kt_end) {
            issue_stage(cur_st ^ 1, (kt + 1) * 128, (kt + 1) * 16, kt == kt_start);
            mg_cp_async_wait<1>();
        } else {
            mg_cp_async_wait<0>();
        }
        __syncthreads();

        #pragma unroll
        for (int k_step = 0; k_step < 4; ++k_step) {
            const uint32_t sfa = sm_sfa[cur_st][(t & 1) * 8 + g][k_step];
            const uint32_t sfb0 = sm_sfb[cur_st][b_row_base + g][k_step];
            const uint32_t sfb1 = sm_sfb[cur_st][b_row_base + 8 + g][k_step];

            uint32_t a0, a1, a2, a3;
            const int ar = ((mat & 1) << 3) + sub_r;
            const int ac_chunk = (k_step << 1) + ((mat >= 2) ? 1 : 0);
            const int ac_swiz = ac_chunk ^ sub_r;
            mg_ldmatrix_x4(a0, a1, a2, a3, &sm_a[cur_st][ar][ac_swiz << 4]);

            const int bc_chunk = (k_step << 1) + (mat & 1);
            const int bc_swiz = bc_chunk ^ sub_r;

            uint32_t b0, b1;
            mg_ldmatrix_x2(b0, b1, &sm_b_u.b[cur_st][b_row_base + sub_r][bc_swiz << 4]);
            mg_mma_nvfp4_m16n8k64<0, 0>(acc[0][0], acc[0][1], acc[0][2], acc[0][3], a0, a1, a2, a3, b0, b1, sfa, sfb0);

            mg_ldmatrix_x2(b0, b1, &sm_b_u.b[cur_st][b_row_base + 8 + sub_r][bc_swiz << 4]);
            mg_mma_nvfp4_m16n8k64<0, 0>(acc[1][0], acc[1][1], acc[1][2], acc[1][3], a0, a1, a2, a3, b0, b1, sfa, sfb1);
        }
        if (kt + 1 < kt_end) {
            __syncthreads();
        }
    }

    if constexpr (SPLIT_K == 1) {
        const float rs0 = (row_scale && g < M) ? row_scale[g] : 1.0f;
        const float rs8 = (row_scale && g + 8 < M) ? row_scale[g + 8] : 1.0f;
        const float gsg0 = gsg * rs0;
        const float gsu0 = gsu * rs0;
        const float gsg8 = gsg * rs8;
        const float gsu8 = gsu * rs8;
        float y0[2], y8[2];
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            const float g0 = acc[s][0] * gsg0;
            const float u0 = acc[s][1] * gsu0;
            y0[s] = (g0 / (1.0f + expf(-g0))) * u0;
            const float g8 = acc[s][2] * gsg8;
            const float u8 = acc[s][3] * gsu8;
            y8[s] = (g8 / (1.0f + expf(-g8))) * u8;
        }

        if (act_bf16_out) {
            #pragma unroll
            for (int s = 0; s < 2; ++s) {
                const int j = j_base + wid * 8 + s * 4 + t;
                if (j < inter) {
                    if (g < M) act_bf16_out[(size_t)g * (size_t)inter + (size_t)j] = mg_f2bf(y0[s]);
                    if (g + 8 < M) act_bf16_out[(size_t)(g + 8) * (size_t)inter + (size_t)j] = mg_f2bf(y8[s]);
                }
            }
        }

        if (act_fp4_out && act_sc_out) {
            const int inter_half = inter >> 1;
            const int inter_s = inter >> 4;
            __syncthreads();
            #pragma unroll
            for (int s = 0; s < 2; ++s) {
                const int col = wid * 8 + s * 4 + t;
                const int j = j_base + col;
                sm_b_u.swiglu[g][col] = (j < inter) ? y0[s] : 0.0f;
                sm_b_u.swiglu[g + 8][col] = (j < inter) ? y8[s] : 0.0f;
            }
            __syncthreads();

            // 128 threads = 32 quads = 16 rows x 2 blocks of 16 channels
            const int quad = tid >> 2;
            const int qlane = tid & 3;
            const int qr = quad >> 1;
            const int qb = quad & 1;
            const int blk_j = (j_base >> 4) + qb;
            const int col0 = qb * 16 + qlane * 4;
            const float v0 = sm_b_u.swiglu[qr][col0 + 0];
            const float v1 = sm_b_u.swiglu[qr][col0 + 1];
            const float v2 = sm_b_u.swiglu[qr][col0 + 2];
            const float v3 = sm_b_u.swiglu[qr][col0 + 3];
            float bmax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
            bmax = fmaxf(bmax, __shfl_xor_sync(0xFFFFFFFFu, bmax, 1));
            bmax = fmaxf(bmax, __shfl_xor_sync(0xFFFFFFFFu, bmax, 2));
            uint8_t s_u8 = 0u;
            float inv_s = 0.0f;
            if (bmax > 0.0f) {
                const float sc = fminf(448.0f, bmax * (out_act_pre_scale * (1.0f / 6.0f)));
                s_u8 = (uint8_t)__nv_cvt_float_to_fp8(sc, __NV_SATFINITE, __NV_E4M3);
                if (s_u8 == 0u && bmax * out_act_pre_scale > 1e-6f) s_u8 = 1u;
                const float s_real = mg_e4m3(s_u8);
                if (s_real > 0.0f) inv_s = out_act_pre_scale / s_real;
            }
            const uint32_t b0 = (uint8_t)__nv_cvt_float2_to_fp4x2(
                make_float2(v0 * inv_s, v1 * inv_s), __NV_E2M1, cudaRoundNearest);
            const uint32_t b1 = (uint8_t)__nv_cvt_float2_to_fp4x2(
                make_float2(v2 * inv_s, v3 * inv_s), __NV_E2M1, cudaRoundNearest);
            const uint32_t pair16 = b0 | (b1 << 8);
            const uint32_t p_xor1 = __shfl_xor_sync(0xFFFFFFFFu, pair16, 1);
            const uint32_t w_half = pair16 | (p_xor1 << 16);
            const uint32_t w1 = __shfl_xor_sync(0xFFFFFFFFu, w_half, 2);
            if (qlane == 0 && qr < M && blk_j < inter_s) {
                *reinterpret_cast<uint2*>(
                    act_fp4_out + (size_t)qr * (size_t)inter_half + (size_t)blk_j * 8u) =
                    make_uint2(w_half, w1);
                act_sc_out[(size_t)qr * (size_t)inter_s + (size_t)blk_j] = s_u8;
            }
        }
    } else {
        const size_t mn = (size_t)M * (size_t)inter;
        float* g_part = splitk_buf + (size_t)(2 * sk + 0) * mn;
        float* u_part = splitk_buf + (size_t)(2 * sk + 1) * mn;
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int j = j_base + wid * 8 + s * 4 + t;
            if (j < inter) {
                if (g < M) {
                    g_part[(size_t)g * (size_t)inter + (size_t)j] = acc[s][0];
                    u_part[(size_t)g * (size_t)inter + (size_t)j] = acc[s][1];
                }
                if (g + 8 < M) {
                    g_part[(size_t)(g + 8) * (size_t)inter + (size_t)j] = acc[s][2];
                    u_part[(size_t)(g + 8) * (size_t)inter + (size_t)j] = acc[s][3];
                }
            }
        }
    }
#else
    (void)x_fp4; (void)x_sc; (void)wg_fp4; (void)wg_sc; (void)gsg;
    (void)wu_fp4; (void)wu_sc; (void)gsu; (void)act_fp4_out; (void)act_sc_out;
    (void)act_bf16_out; (void)splitk_buf; (void)M; (void)inter; (void)K; (void)out_act_pre_scale; (void)row_scale;
#endif
}

// Coalesced K_TILE=256 (128 B full cache-line weight loads + 16 B scale loads) Blackwell sm_120a
// NVFP4xNVFP4 split-K GEMM (BN_WARPS=6, 192 threads, BN=48, 20.0 KiB SMEM).
// Requires (K & 255) == 0 and M <= 16.
template <int BN_WARPS, int SPLIT_K>
__global__ void __launch_bounds__(BN_WARPS * 32, 4) mg_nvfp4_w4a4_tc_splitk_coal256_kernel(
    const uint8_t* __restrict__ X_fp4,
    const uint8_t* __restrict__ X_sc,
    const uint8_t* __restrict__ W_fp4,
    const uint8_t* __restrict__ W_sc,
    float global_scale,
    __nv_bfloat16* __restrict__ C_bf16,
    float* __restrict__ C_part,
    int M,
    int N,
    int K,
    const float* __restrict__ row_scale = nullptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    constexpr int BN = BN_WARPS * 8;
    static_assert(BN_WARPS * 32 >= 128 + BN, "CTA thread count must cover 128 sm_a and BN sm_sfb loads");
    const int n_base = blockIdx.x * BN;
    const int sk = blockIdx.y;
    if (n_base >= N) return;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int total_k_tiles = K >> 8;
    const int tiles_per_sk = (total_k_tiles + SPLIT_K - 1) / SPLIT_K;
    const int kt_start = sk * tiles_per_sk;
    const int kt_end = min(total_k_tiles, kt_start + tiles_per_sk);
    if (kt_start >= kt_end) {
        if constexpr (SPLIT_K > 1) {
            float* pbase = C_part + (size_t)sk * (size_t)M * (size_t)N;
            const int gc = n_base + wid * 8 + t * 2;
            const bool even_n = ((N & 1) == 0);
            if (g < M) {
                if (gc + 1 < N && even_n) {
                    *reinterpret_cast<float2*>(pbase + (size_t)g * (size_t)N + (size_t)gc) = make_float2(0.0f, 0.0f);
                } else {
                    if (gc < N) pbase[(size_t)g * (size_t)N + (size_t)gc] = 0.0f;
                    if (gc + 1 < N) pbase[(size_t)g * (size_t)N + (size_t)(gc + 1)] = 0.0f;
                }
            }
            if (g + 8 < M) {
                if (gc + 1 < N && even_n) {
                    *reinterpret_cast<float2*>(pbase + (size_t)(g + 8) * (size_t)N + (size_t)gc) = make_float2(0.0f, 0.0f);
                } else {
                    if (gc < N) pbase[(size_t)(g + 8) * (size_t)N + (size_t)gc] = 0.0f;
                    if (gc + 1 < N) pbase[(size_t)(g + 8) * (size_t)N + (size_t)(gc + 1)] = 0.0f;
                }
            }
        }
        return;
    }

    __shared__ __align__(16) uint8_t sm_a[2][16][144];
    __shared__ __align__(16) uint8_t sm_b[2][BN][144];
    __shared__ __align__(16) uint32_t sm_sfa[2][16][4];
    __shared__ __align__(16) uint32_t sm_sfb[2][BN][4];

    const int mat = lane >> 3;
    const int sub_r = lane & 7;
    const int K_bytes = K >> 1;
    const int K_s = K >> 4;
    const int b_row_base = wid * 8;

    auto issue_stage = [&](int st, int k_byte, int k_s, bool init_oob) {
        if (tid < 128) {
            const int ar = tid >> 3;
            const int ac = tid & 7;
            if (ar < M) {
                mg_cp_async_cg_16(&sm_a[st][ar][ac << 4], X_fp4 + (size_t)ar * (size_t)K_bytes + (size_t)(k_byte + (ac << 4)));
            } else if (init_oob) {
                *reinterpret_cast<uint4*>(&sm_a[st][ar][ac << 4]) = make_uint4(0u, 0u, 0u, 0u);
            }
        } else if (tid < 128 + BN) {
            const int sr = tid - 128;
            const int row = n_base + sr;
            if (row < N) {
                mg_cp_async_cg_16(&sm_sfb[st][sr][0], W_sc + (size_t)row * (size_t)K_s + (size_t)k_s);
            } else if (init_oob) {
                *reinterpret_cast<uint4*>(&sm_sfb[st][sr][0]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        #pragma unroll
        for (int idx = tid; idx < BN * 8; idx += BN_WARPS * 32) {
            const int r = idx >> 3;
            const int c8 = idx & 7;
            const int row = n_base + r;
            if (row < N) {
                mg_cp_async_cg_16(&sm_b[st][r][c8 << 4], W_fp4 + (size_t)row * (size_t)K_bytes + (size_t)(k_byte + (c8 << 4)));
            } else if (init_oob) {
                *reinterpret_cast<uint4*>(&sm_b[st][r][c8 << 4]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (tid < 16) {
            if (tid < M) {
                mg_cp_async_cg_16(&sm_sfa[st][tid][0], X_sc + (size_t)tid * (size_t)K_s + (size_t)k_s);
            } else if (init_oob) {
                *reinterpret_cast<uint4*>(&sm_sfa[st][tid][0]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        mg_cp_async_commit();
    };

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    issue_stage(0, kt_start * 128, kt_start * 16, true);
    for (int kt = kt_start; kt < kt_end; ++kt) {
        const int cur_st = (kt - kt_start) & 1;
        if (kt + 1 < kt_end) {
            issue_stage(cur_st ^ 1, (kt + 1) * 128, (kt + 1) * 16, kt == kt_start);
            mg_cp_async_wait<1>();
        } else {
            mg_cp_async_wait<0>();
        }
        __syncthreads();

        #pragma unroll
        for (int k_step = 0; k_step < 4; ++k_step) {
            const int byte_off = k_step * 32;
            const uint32_t sfa = sm_sfa[cur_st][(t & 1) * 8 + g][k_step];
            const uint32_t sfb = sm_sfb[cur_st][b_row_base + g][k_step];

            uint32_t a0, a1, a2, a3;
            const int ar = ((mat & 1) << 3) + sub_r;
            const int ac = byte_off + ((mat >= 2) ? 16 : 0);
            mg_ldmatrix_x4(a0, a1, a2, a3, &sm_a[cur_st][ar][ac]);

            uint32_t b0, b1;
            const int br = b_row_base + sub_r;
            const int bc = byte_off + ((mat & 1) << 4);
            mg_ldmatrix_x2(b0, b1, &sm_b[cur_st][br][bc]);

            mg_mma_nvfp4_m16n8k64<0, 0>(acc[0], acc[1], acc[2], acc[3], a0, a1, a2, a3, b0, b1, sfa, sfb);
        }
        if (kt + 1 < kt_end) {
            __syncthreads();
        }
    }

    const int gc = n_base + wid * 8 + t * 2;
    const bool even_n = ((N & 1) == 0);
    if constexpr (SPLIT_K == 1) {
        if (g < M) {
            const float gs0 = row_scale ? (global_scale * row_scale[g]) : global_scale;
            if (gc + 1 < N && even_n) {
                *reinterpret_cast<uint32_t*>(C_bf16 + (size_t)g * (size_t)N + (size_t)gc) =
                    mg_pack_bf16x2(acc[0] * gs0, acc[1] * gs0);
            } else {
                if (gc < N) C_bf16[(size_t)g * (size_t)N + (size_t)gc] = mg_f2bf(acc[0] * gs0);
                if (gc + 1 < N) C_bf16[(size_t)g * (size_t)N + (size_t)(gc + 1)] = mg_f2bf(acc[1] * gs0);
            }
        }
        if (g + 8 < M) {
            const float gs8 = row_scale ? (global_scale * row_scale[g + 8]) : global_scale;
            if (gc + 1 < N && even_n) {
                *reinterpret_cast<uint32_t*>(C_bf16 + (size_t)(g + 8) * (size_t)N + (size_t)gc) =
                    mg_pack_bf16x2(acc[2] * gs8, acc[3] * gs8);
            } else {
                if (gc < N) C_bf16[(size_t)(g + 8) * (size_t)N + (size_t)gc] = mg_f2bf(acc[2] * gs8);
                if (gc + 1 < N) C_bf16[(size_t)(g + 8) * (size_t)N + (size_t)(gc + 1)] = mg_f2bf(acc[3] * gs8);
            }
        }
    } else {
        float* pbase = C_part + (size_t)sk * (size_t)M * (size_t)N;
        if (g < M) {
            if (gc + 1 < N && even_n) {
                *reinterpret_cast<float2*>(pbase + (size_t)g * (size_t)N + (size_t)gc) = make_float2(acc[0], acc[1]);
            } else {
                if (gc < N) pbase[(size_t)g * (size_t)N + (size_t)gc] = acc[0];
                if (gc + 1 < N) pbase[(size_t)g * (size_t)N + (size_t)(gc + 1)] = acc[1];
            }
        }
        if (g + 8 < M) {
            if (gc + 1 < N && even_n) {
                *reinterpret_cast<float2*>(pbase + (size_t)(g + 8) * (size_t)N + (size_t)gc) = make_float2(acc[2], acc[3]);
            } else {
                if (gc < N) pbase[(size_t)(g + 8) * (size_t)N + (size_t)gc] = acc[2];
                if (gc + 1 < N) pbase[(size_t)(g + 8) * (size_t)N + (size_t)(gc + 1)] = acc[3];
            }
        }
    }
#else
    (void)X_fp4; (void)X_sc; (void)W_fp4; (void)W_sc; (void)global_scale;
    (void)C_bf16; (void)C_part; (void)M; (void)N; (void)K; (void)row_scale;
#endif
}

// Single-launch fused 4-matrix Q+K+V+G NVFP4xNVFP4 COAL256 kernel (BN_WARPS=4, BN=32, 15.0 KiB SMEM).
// Eliminates 7 extra launches/layer and SM underfill on K/V (1024-col) projections.
template <int BN_WARPS = 4>
__global__ void __launch_bounds__(BN_WARPS * 32, 4) mg_nvfp4_qkvg_w4a4_tc_coal256_kernel(
    const uint8_t* __restrict__ X_fp4,
    const uint8_t* __restrict__ X_sc,
    const uint8_t* __restrict__ wq_fp4, const uint8_t* __restrict__ wq_sc, float gsq, int Qdim, __nv_bfloat16* __restrict__ q_out,
    const uint8_t* __restrict__ wk_fp4, const uint8_t* __restrict__ wk_sc, float gsk, int KVdim, __nv_bfloat16* __restrict__ k_out,
    const uint8_t* __restrict__ wv_fp4, const uint8_t* __restrict__ wv_sc, float gsv, int Vdim, __nv_bfloat16* __restrict__ v_out,
    const uint8_t* __restrict__ wg_fp4, const uint8_t* __restrict__ wg_sc, float gsg, int Gdim, __nv_bfloat16* __restrict__ g_out,
    int nQ, int nK, int nV,
    int M, int K,
    const float* __restrict__ row_scale = nullptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    static_assert(BN_WARPS == 4, "mg_nvfp4_qkvg_w4a4_tc_coal256_kernel requires BN_WARPS == 4");
    constexpr int BN = BN_WARPS * 8;
    const int bid = blockIdx.x;
    const uint8_t* W_fp4 = nullptr;
    const uint8_t* W_sc = nullptr;
    __nv_bfloat16* C_bf16 = nullptr;
    float global_scale = 0.0f;
    int N = 0;
    int n_base = 0;
    if (bid < nQ) {
        W_fp4 = wq_fp4; W_sc = wq_sc; global_scale = gsq; C_bf16 = q_out; N = Qdim; n_base = bid * BN;
    } else if (bid < nQ + nK) {
        W_fp4 = wk_fp4; W_sc = wk_sc; global_scale = gsk; C_bf16 = k_out; N = KVdim; n_base = (bid - nQ) * BN;
    } else if (bid < nQ + nK + nV) {
        W_fp4 = wv_fp4; W_sc = wv_sc; global_scale = gsv; C_bf16 = v_out; N = Vdim; n_base = (bid - nQ - nK) * BN;
    } else {
        W_fp4 = wg_fp4; W_sc = wg_sc; global_scale = gsg; C_bf16 = g_out; N = Gdim; n_base = (bid - nQ - nK - nV) * BN;
    }
    if (n_base >= N) return;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int mat = lane >> 3;
    const int sub_r = lane & 7;

    __shared__ __align__(16) uint8_t sm_a[2][16][144];
    __shared__ __align__(16) uint8_t sm_b[2][BN][144];
    __shared__ __align__(16) uint32_t sm_sfa[2][16][4];
    __shared__ __align__(16) uint32_t sm_sfb[2][BN][4];

    const int total_k_tiles = K >> 8;
    const int K_bytes = K >> 1;
    const int K_s = K >> 4;
    const int b_row_base = wid * 8;

    auto issue_stage = [&](int st, int k_byte, int k_s, bool init_oob) {
        {
            const int ar = tid >> 3;
            const int ac = tid & 7;
            if (ar < M) {
                mg_cp_async_cg_16(&sm_a[st][ar][ac << 4], X_fp4 + (size_t)ar * (size_t)K_bytes + (size_t)(k_byte + (ac << 4)));
            } else if (init_oob) {
                *reinterpret_cast<uint4*>(&sm_a[st][ar][ac << 4]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        #pragma unroll
        for (int idx = tid; idx < BN * 8; idx += BN_WARPS * 32) {
            const int r = idx >> 3;
            const int c8 = idx & 7;
            const int row = n_base + r;
            if (row < N) {
                mg_cp_async_cg_16(&sm_b[st][r][c8 << 4], W_fp4 + (size_t)row * (size_t)K_bytes + (size_t)(k_byte + (c8 << 4)));
            } else if (init_oob) {
                *reinterpret_cast<uint4*>(&sm_b[st][r][c8 << 4]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (tid < 16) {
            if (tid < M) {
                mg_cp_async_cg_16(&sm_sfa[st][tid][0], X_sc + (size_t)tid * (size_t)K_s + (size_t)k_s);
            } else if (init_oob) {
                *reinterpret_cast<uint4*>(&sm_sfa[st][tid][0]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (tid >= 64 && tid < 64 + BN) {
            const int sr = tid - 64;
            const int row = n_base + sr;
            if (row < N) {
                mg_cp_async_cg_16(&sm_sfb[st][sr][0], W_sc + (size_t)row * (size_t)K_s + (size_t)k_s);
            } else if (init_oob) {
                *reinterpret_cast<uint4*>(&sm_sfb[st][sr][0]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        mg_cp_async_commit();
    };

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    issue_stage(0, 0, 0, true);
    for (int kt = 0; kt < total_k_tiles; ++kt) {
        const int cur_st = kt & 1;
        if (kt + 1 < total_k_tiles) {
            issue_stage(cur_st ^ 1, (kt + 1) * 128, (kt + 1) * 16, kt == 0);
            mg_cp_async_wait<1>();
        } else {
            mg_cp_async_wait<0>();
        }
        __syncthreads();

        #pragma unroll
        for (int k_step = 0; k_step < 4; ++k_step) {
            const int byte_off = k_step * 32;
            const uint32_t sfa = sm_sfa[cur_st][(t & 1) * 8 + g][k_step];
            const uint32_t sfb = sm_sfb[cur_st][b_row_base + g][k_step];

            uint32_t a0, a1, a2, a3;
            const int ar = ((mat & 1) << 3) + sub_r;
            const int ac = byte_off + ((mat >= 2) ? 16 : 0);
            mg_ldmatrix_x4(a0, a1, a2, a3, &sm_a[cur_st][ar][ac]);

            uint32_t b0, b1;
            const int br = b_row_base + sub_r;
            const int bc = byte_off + ((mat & 1) << 4);
            mg_ldmatrix_x2(b0, b1, &sm_b[cur_st][br][bc]);

            mg_mma_nvfp4_m16n8k64<0, 0>(acc[0], acc[1], acc[2], acc[3], a0, a1, a2, a3, b0, b1, sfa, sfb);
        }
        if (kt + 1 < total_k_tiles) {
            __syncthreads();
        }
    }

    const int gc = n_base + wid * 8 + t * 2;
    const bool even_n = ((N & 1) == 0);
    if (g < M) {
        const float gs0 = row_scale ? (global_scale * row_scale[g]) : global_scale;
        if (gc + 1 < N && even_n) {
            *reinterpret_cast<uint32_t*>(C_bf16 + (size_t)g * (size_t)N + (size_t)gc) =
                mg_pack_bf16x2(acc[0] * gs0, acc[1] * gs0);
        } else {
            if (gc < N) C_bf16[(size_t)g * (size_t)N + (size_t)gc] = mg_f2bf(acc[0] * gs0);
            if (gc + 1 < N) C_bf16[(size_t)g * (size_t)N + (size_t)(gc + 1)] = mg_f2bf(acc[1] * gs0);
        }
    }
    if (g + 8 < M) {
        const float gs8 = row_scale ? (global_scale * row_scale[g + 8]) : global_scale;
        if (gc + 1 < N && even_n) {
            *reinterpret_cast<uint32_t*>(C_bf16 + (size_t)(g + 8) * (size_t)N + (size_t)gc) =
                mg_pack_bf16x2(acc[2] * gs8, acc[3] * gs8);
        } else {
            if (gc < N) C_bf16[(size_t)(g + 8) * (size_t)N + (size_t)gc] = mg_f2bf(acc[2] * gs8);
            if (gc + 1 < N) C_bf16[(size_t)(g + 8) * (size_t)N + (size_t)(gc + 1)] = mg_f2bf(acc[3] * gs8);
        }
    }
#else
    (void)X_fp4; (void)X_sc;
    (void)wq_fp4; (void)wq_sc; (void)gsq; (void)Qdim; (void)q_out;
    (void)wk_fp4; (void)wk_sc; (void)gsk; (void)KVdim; (void)k_out;
    (void)wv_fp4; (void)wv_sc; (void)gsv; (void)Vdim; (void)v_out;
    (void)wg_fp4; (void)wg_sc; (void)gsg; (void)Gdim; (void)g_out;
    (void)nQ; (void)nK; (void)nV; (void)M; (void)K; (void)row_scale;
#endif
}

// Fused lm_head + output_multiplier + softcap NVFP4xNVFP4 COAL256 kernel (BN_WARPS=6, BN=48, 20.0 KiB SMEM).
template <int BN_WARPS = 6>
__global__ void __launch_bounds__(BN_WARPS * 32, 4) mg_nvfp4_lm_head_softcap_w4a4_tc_coal256_kernel(
    const uint8_t* __restrict__ X_fp4,
    const uint8_t* __restrict__ X_sc,
    const uint8_t* __restrict__ W_fp4,
    const uint8_t* __restrict__ W_sc,
    float global_scale,
    float output_multiplier,
    float softcap,
    float* __restrict__ logits_out,
    int M,
    int V,
    int K,
    const float* __restrict__ row_scale = nullptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    constexpr int BN = BN_WARPS * 8;
    static_assert(BN_WARPS * 32 >= 128 + BN, "CTA thread count must cover 128 sm_a and BN sm_sfb loads");
    const int n_base = blockIdx.x * BN;
    if (n_base >= V) return;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int mat = lane >> 3;
    const int sub_r = lane & 7;

    __shared__ __align__(16) uint8_t sm_a[2][16][144];
    __shared__ __align__(16) uint8_t sm_b[2][BN][144];
    __shared__ __align__(16) uint32_t sm_sfa[2][16][4];
    __shared__ __align__(16) uint32_t sm_sfb[2][BN][4];

    const int total_k_tiles = K >> 8;
    const int K_bytes = K >> 1;
    const int K_s = K >> 4;
    const int b_row_base = wid * 8;

    auto issue_stage = [&](int st, int k_byte, int k_s, bool init_oob) {
        if (tid < 128) {
            const int ar = tid >> 3;
            const int ac = tid & 7;
            if (ar < M) {
                mg_cp_async_cg_16(&sm_a[st][ar][ac << 4], X_fp4 + (size_t)ar * (size_t)K_bytes + (size_t)(k_byte + (ac << 4)));
            } else if (init_oob) {
                *reinterpret_cast<uint4*>(&sm_a[st][ar][ac << 4]) = make_uint4(0u, 0u, 0u, 0u);
            }
        } else if (tid < 128 + BN) {
            const int sr = tid - 128;
            const int row = n_base + sr;
            if (row < V) {
                mg_cp_async_cg_16(&sm_sfb[st][sr][0], W_sc + (size_t)row * (size_t)K_s + (size_t)k_s);
            } else if (init_oob) {
                *reinterpret_cast<uint4*>(&sm_sfb[st][sr][0]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        #pragma unroll
        for (int idx = tid; idx < BN * 8; idx += BN_WARPS * 32) {
            const int r = idx >> 3;
            const int c8 = idx & 7;
            const int row = n_base + r;
            if (row < V) {
                mg_cp_async_cg_16(&sm_b[st][r][c8 << 4], W_fp4 + (size_t)row * (size_t)K_bytes + (size_t)(k_byte + (c8 << 4)));
            } else if (init_oob) {
                *reinterpret_cast<uint4*>(&sm_b[st][r][c8 << 4]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (tid < 16) {
            if (tid < M) {
                mg_cp_async_cg_16(&sm_sfa[st][tid][0], X_sc + (size_t)tid * (size_t)K_s + (size_t)k_s);
            } else if (init_oob) {
                *reinterpret_cast<uint4*>(&sm_sfa[st][tid][0]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        mg_cp_async_commit();
    };

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    issue_stage(0, 0, 0, true);
    for (int kt = 0; kt < total_k_tiles; ++kt) {
        const int cur_st = kt & 1;
        if (kt + 1 < total_k_tiles) {
            issue_stage(cur_st ^ 1, (kt + 1) * 128, (kt + 1) * 16, kt == 0);
            mg_cp_async_wait<1>();
        } else {
            mg_cp_async_wait<0>();
        }
        __syncthreads();

        #pragma unroll
        for (int k_step = 0; k_step < 4; ++k_step) {
            const int byte_off = k_step * 32;
            const uint32_t sfa = sm_sfa[cur_st][(t & 1) * 8 + g][k_step];
            const uint32_t sfb = sm_sfb[cur_st][b_row_base + g][k_step];

            uint32_t a0, a1, a2, a3;
            const int ar = ((mat & 1) << 3) + sub_r;
            const int ac = byte_off + ((mat >= 2) ? 16 : 0);
            mg_ldmatrix_x4(a0, a1, a2, a3, &sm_a[cur_st][ar][ac]);

            uint32_t b0, b1;
            const int br = b_row_base + sub_r;
            const int bc = byte_off + ((mat & 1) << 4);
            mg_ldmatrix_x2(b0, b1, &sm_b[cur_st][br][bc]);

            mg_mma_nvfp4_m16n8k64<0, 0>(acc[0], acc[1], acc[2], acc[3], a0, a1, a2, a3, b0, b1, sfa, sfb);
        }
        if (kt + 1 < total_k_tiles) {
            __syncthreads();
        }
    }

    auto finish = [&](float raw, float gs) -> float {
        float val = raw * gs;
        if (softcap > 0.0f) {
            val = softcap * tanhf(val * (output_multiplier / softcap));
        } else if (output_multiplier != 1.0f) {
            val *= output_multiplier;
        }
        return val;
    };

    const int gc = n_base + wid * 8 + t * 2;
    const bool even_v = ((V & 1) == 0);
    if (g < M) {
        const float gs0 = row_scale ? (global_scale * row_scale[g]) : global_scale;
        const float y0 = finish(acc[0], gs0);
        const float y1 = finish(acc[1], gs0);
        if (gc + 1 < V && even_v) {
            *reinterpret_cast<float2*>(logits_out + (size_t)g * (size_t)V + (size_t)gc) = make_float2(y0, y1);
        } else {
            if (gc < V) logits_out[(size_t)g * (size_t)V + (size_t)gc] = y0;
            if (gc + 1 < V) logits_out[(size_t)g * (size_t)V + (size_t)(gc + 1)] = y1;
        }
    }
    if (g + 8 < M) {
        const float gs8 = row_scale ? (global_scale * row_scale[g + 8]) : global_scale;
        const float y2 = finish(acc[2], gs8);
        const float y3 = finish(acc[3], gs8);
        if (gc + 1 < V && even_v) {
            *reinterpret_cast<float2*>(logits_out + (size_t)(g + 8) * (size_t)V + (size_t)gc) = make_float2(y2, y3);
        } else {
            if (gc < V) logits_out[(size_t)(g + 8) * (size_t)V + (size_t)gc] = y2;
            if (gc + 1 < V) logits_out[(size_t)(g + 8) * (size_t)V + (size_t)(gc + 1)] = y3;
        }
    }
#else
    (void)X_fp4; (void)X_sc; (void)W_fp4; (void)W_sc; (void)global_scale;
    (void)output_multiplier; (void)softcap; (void)logits_out; (void)M; (void)V; (void)K; (void)row_scale;
#endif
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

template <int NUM_SPLITS>
__global__ void mg_argmax_f32_t1_stage1_kernel(
    const float* __restrict__ logits,
    int V,
    float* __restrict__ d_part_v,
    int32_t* __restrict__ d_part_i) {
    const int sp = blockIdx.x;
    const int tid = threadIdx.x;
    if (sp >= NUM_SPLITS) return;

    const int chunk = (((V + NUM_SPLITS - 1) / NUM_SPLITS) + 3) & ~3;
    const int v_beg = sp * chunk;
    const int v_end = (v_beg + chunk < V) ? (v_beg + chunk) : V;
    if (v_beg >= V) {
        if (tid == 0) {
            d_part_v[sp] = -FLT_MAX;
            d_part_i[sp] = 0;
        }
        return;
    }

    float bv = -FLT_MAX;
    int32_t bi = 0;
    auto upd = [&](float v, int32_t idx) {
        if (v > bv || (v == bv && idx < bi)) {
            bv = v;
            bi = idx;
        }
    };

    const bool aligned4 = ((reinterpret_cast<uintptr_t>(logits) & 15u) == 0u);
    if (aligned4) {
        const int i_end4 = v_beg + (((v_end - v_beg) >> 2) << 2);
        for (int i = v_beg + tid * 4; i < i_end4; i += 256 * 4) {
            const float4 fv = *reinterpret_cast<const float4*>(logits + i);
            upd(fv.x, i);
            upd(fv.y, i + 1);
            upd(fv.z, i + 2);
            upd(fv.w, i + 3);
        }
        for (int i = i_end4 + tid; i < v_end; i += 256) {
            upd(logits[i], i);
        }
    } else {
        for (int i = v_beg + tid; i < v_end; i += 256) {
            upd(logits[i], i);
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
    __shared__ float sm_v[8];
    __shared__ int32_t sm_i[8];
    const int lane = tid & 31;
    const int wid = tid >> 5;
    if (lane == 0) {
        sm_v[wid] = bv;
        sm_i[wid] = bi;
    }
    __syncthreads();
    if (wid == 0) {
        bv = (lane < 8) ? sm_v[lane] : -FLT_MAX;
        bi = (lane < 8) ? sm_i[lane] : 0;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            d_part_v[sp] = bv;
            d_part_i[sp] = bi;
        }
    }
}

template <int NUM_SPLITS>
__global__ void mg_argmax_f32_t1_stage2_kernel(
    const float* __restrict__ d_part_v,
    const int32_t* __restrict__ d_part_i,
    int32_t* __restrict__ d_out_ids) {
    static_assert(NUM_SPLITS > 0 && (NUM_SPLITS % 32) == 0 && NUM_SPLITS <= 1024,
                  "NUM_SPLITS must be a positive multiple of 32 <= 1024");
    constexpr int NUM_WARPS = NUM_SPLITS / 32;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    float bv = d_part_v[tid];
    int32_t bi = d_part_i[tid];

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
    __shared__ float sm_v[NUM_WARPS];
    __shared__ int32_t sm_i[NUM_WARPS];
    if (lane == 0) {
        sm_v[wid] = bv;
        sm_i[wid] = bi;
    }
    __syncthreads();
    if (wid == 0) {
        bv = (lane < NUM_WARPS) ? sm_v[lane] : -FLT_MAX;
        bi = (lane < NUM_WARPS) ? sm_i[lane] : 0;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            d_out_ids[0] = bi;
        }
    }
}

template <int NUM_SPLITS>
__global__ void mg_argmax_f32_batch_stage1_kernel(
    const float* __restrict__ logits,
    int B,
    int V,
    float* __restrict__ d_part_v,
    int32_t* __restrict__ d_part_i) {
    const int sp = blockIdx.x;
    const int b = blockIdx.y;
    const int tid = threadIdx.x;
    if (b >= B || sp >= NUM_SPLITS) return;

    const int chunk = (((V + NUM_SPLITS - 1) / NUM_SPLITS) + 3) & ~3;
    const int v_beg = sp * chunk;
    const int v_end = (v_beg + chunk < V) ? (v_beg + chunk) : V;
    const size_t out_idx = (size_t)b * (size_t)NUM_SPLITS + (size_t)sp;
    if (v_beg >= V) {
        if (tid == 0) {
            d_part_v[out_idx] = -FLT_MAX;
            d_part_i[out_idx] = INT32_MAX;
        }
        return;
    }

    const float* row = logits + (size_t)b * (size_t)V;
    float bv = -FLT_MAX;
    int32_t bi = INT32_MAX;
    auto upd = [&](float v, int32_t idx) {
        if (v > bv || (v == bv && idx < bi)) {
            bv = v;
            bi = idx;
        }
    };

    const bool aligned4 = ((reinterpret_cast<uintptr_t>(row) & 15u) == 0u) && ((v_beg & 3) == 0);
    if (aligned4) {
        const int i_end4 = v_beg + (((v_end - v_beg) >> 2) << 2);
        for (int i = v_beg + tid * 4; i < i_end4; i += 256 * 4) {
            const float4 fv = *reinterpret_cast<const float4*>(row + i);
            upd(fv.x, i);
            upd(fv.y, i + 1);
            upd(fv.z, i + 2);
            upd(fv.w, i + 3);
        }
        for (int i = i_end4 + tid; i < v_end; i += 256) {
            upd(row[i], i);
        }
    } else {
        for (int i = v_beg + tid; i < v_end; i += 256) {
            upd(row[i], i);
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
    __shared__ float sm_v[8];
    __shared__ int32_t sm_i[8];
    const int lane = tid & 31;
    const int wid = tid >> 5;
    if (lane == 0) {
        sm_v[wid] = bv;
        sm_i[wid] = bi;
    }
    __syncthreads();
    if (wid == 0) {
        bv = (lane < 8) ? sm_v[lane] : -FLT_MAX;
        bi = (lane < 8) ? sm_i[lane] : INT32_MAX;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            d_part_v[out_idx] = bv;
            d_part_i[out_idx] = bi;
        }
    }
}

template <int NUM_SPLITS>
__global__ void mg_argmax_f32_batch_stage2_kernel(
    const float* __restrict__ d_part_v,
    const int32_t* __restrict__ d_part_i,
    int B,
    int V,
    int32_t* __restrict__ d_out_ids) {
    const int b = blockIdx.x;
    const int lane = threadIdx.x;
    if (b >= B) return;
    const size_t base = (size_t)b * (size_t)NUM_SPLITS;
    float bv = (lane < NUM_SPLITS) ? d_part_v[base + (size_t)lane] : -FLT_MAX;
    int32_t bi = (lane < NUM_SPLITS) ? d_part_i[base + (size_t)lane] : INT32_MAX;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
    if (lane == 0) {
        d_out_ids[b] = (bi < V && bi >= 0) ? bi : 0;
    }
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

#include "sample_radix.cuh"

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
    cudaStream_t stream,
    const int32_t* d_real_T) {
    if (T <= 0 || D <= 0) return;
    mg_embed_norm_nvfp4_kernel<<<dim3(T), dim3(256), 0, stream>>>(
        d_tokens, w_fp4, w_sc, global_scale, out, T, D, vocab_size, eps, d_real_T);
}

void launch_mg_rmsnorm(
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    __nv_bfloat16* out,
    int rows,
    int D,
    float eps,
    bool centered,
    cudaStream_t stream,
    __half* out_half_scaled,
    uint8_t* out_fp4,
    uint8_t* out_sc_swiz,
    int M_pad,
    int M_s_pad,
    const int32_t* d_real_rows,
    bool swiz_fast) {
    if (rows <= 0 || D <= 0) return;
    const int n_u4 = D >> 3;
    const bool inline_swiz = (out_fp4 != nullptr && out_sc_swiz != nullptr &&
                              ((D & 63) == 0) && n_u4 > 0 && n_u4 <= 1024);
    const int blk16_bdim = muse_glimmer_prefill_norm_blk16_bdim(swiz_fast, D);
    if (blk16_bdim > 0) {
        const int grid_rows = (inline_swiz && M_s_pad > rows) ? M_s_pad : rows;
        if (blk16_bdim == 416) {
            mg_rmsnorm_blk16_416_kernel<<<dim3(grid_rows), dim3(416), 0, stream>>>(
                x, w, out, rows, D, eps, centered, out_half_scaled,
                inline_swiz ? out_fp4 : nullptr,
                inline_swiz ? out_sc_swiz : nullptr,
                M_pad, M_s_pad, d_real_rows);
        } else {
            mg_rmsnorm_blk16_generic_kernel<<<dim3(grid_rows), dim3(blk16_bdim), 0, stream>>>(
                x, w, out, rows, D, eps, centered, out_half_scaled,
                inline_swiz ? out_fp4 : nullptr,
                inline_swiz ? out_sc_swiz : nullptr,
                M_pad, M_s_pad, d_real_rows);
        }
        return;
    }
    const int bdim = inline_swiz ? ((n_u4 + 31) & ~31) : 256;
    const int grid_rows = (inline_swiz && M_s_pad > rows) ? M_s_pad : rows;
    mg_rmsnorm_kernel<<<dim3(grid_rows), dim3(bdim), 0, stream>>>(
        x, w, out, rows, D, eps, centered, out_half_scaled,
        inline_swiz ? out_fp4 : nullptr,
        inline_swiz ? out_sc_swiz : nullptr,
        M_pad, M_s_pad, d_real_rows);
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
    cudaStream_t stream,
    __nv_bfloat16* aux_tap_out,
    __half* next_norm_half_scaled,
    bool fast_reg_cache,
    uint8_t* next_norm_fp4,
    uint8_t* next_norm_sc_swiz,
    int M_pad,
    int M_s_pad,
    const int32_t* d_real_rows,
    bool last_row_only,
    bool swiz_fast,
    uint8_t* next_norm_row_fp4,
    uint8_t* next_norm_row_sc,
    float fp4_act_pre_scale,
    float* next_norm_inv_alpha) {
    if (rows <= 0 || D <= 0) return;
    const int n_u4 = D >> 3;
    const bool row_fp4 = (!last_row_only && next_norm_row_fp4 != nullptr && next_norm_row_sc != nullptr &&
                          ((D & 15) == 0));
    const bool inline_swiz = (!row_fp4 && !last_row_only && next_norm_fp4 != nullptr && next_norm_sc_swiz != nullptr &&
                              ((D & 63) == 0) && n_u4 > 0 && n_u4 <= 1024);
    const int blk16_bdim = row_fp4 ? 0
                                   : muse_glimmer_prefill_norm_blk16_bdim(swiz_fast && (fast_reg_cache || inline_swiz), D);
    if (blk16_bdim > 0) {
        const int grid_rows = last_row_only ? 1 : ((inline_swiz && M_s_pad > rows) ? M_s_pad : rows);
        if (blk16_bdim == 416) {
            mg_post_norm_res_pre_norm_blk16_416_kernel<<<dim3(grid_rows), dim3(416), 0, stream>>>(
                sub_out, post_w, residual, next_w, next_norm_out, rows, D, post_eps, next_eps, next_centered,
                aux_tap_out, next_norm_half_scaled,
                inline_swiz ? next_norm_fp4 : nullptr,
                inline_swiz ? next_norm_sc_swiz : nullptr,
                M_pad, M_s_pad, d_real_rows, last_row_only);
        } else {
            mg_post_norm_res_pre_norm_blk16_generic_kernel<<<dim3(grid_rows), dim3(blk16_bdim), 0, stream>>>(
                sub_out, post_w, residual, next_w, next_norm_out, rows, D, post_eps, next_eps, next_centered,
                aux_tap_out, next_norm_half_scaled,
                inline_swiz ? next_norm_fp4 : nullptr,
                inline_swiz ? next_norm_sc_swiz : nullptr,
                M_pad, M_s_pad, d_real_rows, last_row_only);
        }
        return;
    }
    const int bdim = (!row_fp4 && (fast_reg_cache || inline_swiz) && ((D & 7) == 0) && n_u4 > 0 && n_u4 <= 1024)
                         ? ((n_u4 + 31) & ~31)
                         : 256;
    const int grid_rows = last_row_only ? 1 : ((inline_swiz && M_s_pad > rows) ? M_s_pad : rows);
    mg_post_norm_res_pre_norm_kernel<<<dim3(grid_rows), dim3(bdim), 0, stream>>>(
        sub_out, post_w, residual, next_w, next_norm_out, rows, D, post_eps, next_eps, next_centered,
        aux_tap_out, next_norm_half_scaled,
        inline_swiz ? next_norm_fp4 : nullptr,
        inline_swiz ? next_norm_sc_swiz : nullptr,
        M_pad, M_s_pad, d_real_rows, last_row_only,
        row_fp4 ? next_norm_row_fp4 : nullptr,
        row_fp4 ? next_norm_row_sc : nullptr,
        fp4_act_pre_scale,
        row_fp4 ? next_norm_inv_alpha : nullptr);
}

void launch_mg_post_norm_res_pre_norm_splitk(
    const float* splitk_buf,
    int split_k,
    float out_scale,
    const __nv_bfloat16* post_w,
    __nv_bfloat16* residual,
    const __nv_bfloat16* next_w,
    __nv_bfloat16* next_norm_out,
    int rows,
    int D,
    float post_eps,
    float next_eps,
    bool next_centered,
    cudaStream_t stream,
    __nv_bfloat16* aux_tap_out,
    __half* next_norm_half_scaled,
    uint8_t* next_norm_fp4,
    uint8_t* next_norm_sc,
    float fp4_act_pre_scale,
    const float* sk_row_scale,
    float* next_norm_inv_alpha) {
    if (rows <= 0 || D <= 0 || !splitk_buf) return;
    const int n_u4 = D >> 3;
    const int bdim = (n_u4 > 0 && n_u4 <= 1024) ? ((n_u4 + 31) & ~31) : 256;
    auto launch_sk = [&](auto sk_tag) {
        constexpr int SK = decltype(sk_tag)::value;
        mg_post_norm_res_pre_norm_splitk_kernel<SK><<<dim3(rows), dim3(bdim), 0, stream>>>(
            splitk_buf, out_scale, post_w, residual, next_w, next_norm_out,
            rows, D, post_eps, next_eps, next_centered, aux_tap_out, next_norm_half_scaled,
            next_norm_fp4, next_norm_sc, fp4_act_pre_scale, sk_row_scale, next_norm_inv_alpha);
    };
    if (split_k == 2) {
        launch_sk(std::integral_constant<int, 2>{});
    } else if (split_k == 3) {
        launch_sk(std::integral_constant<int, 3>{});
    } else if (split_k == 4) {
        launch_sk(std::integral_constant<int, 4>{});
    } else {
        launch_sk(std::integral_constant<int, 1>{});
    }
}

void launch_mg_bf16_to_scaled_half(
    const __nv_bfloat16* src_bf16,
    __half* dst_half,
    int M,
    int K,
    cudaStream_t stream) {
    if (M <= 0 || K <= 0 || !src_bf16 || !dst_half) return;
    const int total_elems = M * K;
    const int total_work = (total_elems + 7) >> 3;
    mg_bf16_to_scaled_half_kernel<<<dim3((total_work + 255) / 256), dim3(256), 0, stream>>>(
        src_bf16, dst_half, total_elems);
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
    cudaStream_t stream,
    int t1_gemv_fast,
    int sm_count) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    if (M == 1) {
        if (K <= 20480 && (K & 31) == 0) {
            if (t1_gemv_fast > 0) {
                const auto plan = muse_glimmer_t1_gemv_plan(MuseGlimmerT1GemvOp::Linear, N, K, sm_count);
                const int threads = plan.warps_per_block * 32;
                const int rows_per_block = plan.warps_per_block * plan.rows_per_warp;
                dim3 grid((N + rows_per_block - 1) / rows_per_block);
                const size_t shmem = (size_t)K * sizeof(__half);
                if (plan.rows_per_warp == 2) {
                    mg_nvfp4_gemv_t1_smem_nr2_kernel<<<grid, dim3(threads), shmem, stream>>>(
                        x, w_fp4, w_sc, global_scale, y, N, K);
                } else {
                    mg_nvfp4_gemv_t1_smem_nr4_kernel<<<grid, dim3(threads), shmem, stream>>>(
                        x, w_fp4, w_sc, global_scale, y, N, K);
                }
                return;
            }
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
    cudaStream_t stream,
    int pipe_mode,
    int t1_gemv_fast,
    int sm_count,
    float* splitk_buf,
    size_t splitk_buf_floats,
    const __half* x_half_scaled,
    bool coal256_v2,
    bool coal256_v3) {
    const int total_N = Nq + Nk + Nv + Ng;
    if (M <= 0 || total_N <= 0 || K <= 0) return;
    if (M == 1 && K <= 20480 && (K & 31) == 0) {
        if (t1_gemv_fast > 0) {
            const auto plan = muse_glimmer_t1_gemv_plan(MuseGlimmerT1GemvOp::Qkvg, total_N, K, sm_count);
            const int threads = plan.warps_per_block * 32;
            const int rows_per_block = plan.warps_per_block * plan.rows_per_warp;
            dim3 grid((total_N + rows_per_block - 1) / rows_per_block);
            const size_t shmem = (size_t)K * sizeof(__half);
            if (plan.rows_per_warp == 2) {
                mg_nvfp4_gemv_qkvg_t1_smem_nr2_kernel<<<grid, dim3(threads), shmem, stream>>>(
                    x, wq_fp4, wq_sc, gsq, Nq, yq,
                    wk_fp4, wk_sc, gsk, Nk, yk,
                    wv_fp4, wv_sc, gsv, Nv, yv,
                    wg_fp4, wg_sc, gsg, Ng, yg, K);
            } else {
                mg_nvfp4_gemv_qkvg_t1_nr2_kernel<<<grid, dim3(threads), shmem, stream>>>(
                    x, wq_fp4, wq_sc, gsq, Nq, yq,
                    wk_fp4, wk_sc, gsk, Nk, yk,
                    wv_fp4, wv_sc, gsv, Nv, yv,
                    wg_fp4, wg_sc, gsg, Ng, yg, K);
            }
            return;
        }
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
        if (coal256_v3 && x_half_scaled != nullptr) {
            launch_mg_init_v3_carveout();
            constexpr int BN_WARPS = 4;
            constexpr int BN = BN_WARPS * 16;
            const int bq = (Nq + BN - 1) / BN;
            const int bk = (Nk + BN - 1) / BN;
            const int bv = (Nv + BN - 1) / BN;
            const int bg = (Ng + BN - 1) / BN;
            const int total_blocks = bq + bk + bv + bg;
            const size_t mn_tot = (size_t)M * (size_t)total_N;
            const bool can_sk2 = (splitk_buf != nullptr && K >= 2048 &&
                                  splitk_buf_floats >= 2u * mn_tot);
            auto launch_v3_sk = [&](auto sk_tag) {
                constexpr int SK = decltype(sk_tag)::value;
                dim3 grid(total_blocks, SK);
                mg_nvfp4_qkvg_tc_coal256_v3_kernel<BN_WARPS, SK><<<grid, dim3(BN_WARPS * 32), 0, stream>>>(
                    x_half_scaled,
                    wq_fp4, wq_sc, gsq, Nq, yq,
                    wk_fp4, wk_sc, gsk, Nk, yk,
                    wv_fp4, wv_sc, gsv, Nv, yv,
                    wg_fp4, wg_sc, gsg, Ng, yg,
                    (SK > 1) ? splitk_buf : nullptr,
                    bq, bk, bv, M, K);
                if constexpr (SK > 1) {
                    const int mn_q = M * Nq, mn_k = M * Nk, mn_v = M * Nv, mn_g = M * Ng;
                    const int total_pairs = ((mn_q + 1) >> 1) + ((mn_k + 1) >> 1) +
                                            ((mn_v + 1) >> 1) + ((mn_g + 1) >> 1);
                    mg_nvfp4_qkvg_splitk_reduce_kernel<SK><<<dim3((total_pairs + 255) / 256), dim3(256), 0, stream>>>(
                        splitk_buf,
                        yq, gsq * 16.0f, mn_q,
                        yk, gsk * 16.0f, mn_k,
                        yv, gsv * 16.0f, mn_v,
                        yg, gsg * 16.0f, mn_g);
                }
            };
            if (can_sk2) {
                launch_v3_sk(std::integral_constant<int, 2>{});
            } else {
                launch_v3_sk(std::integral_constant<int, 1>{});
            }
            return;
        }
        constexpr int BN_WARPS = 6;
        constexpr int BN = BN_WARPS * 8;
        const int bq = (Nq + BN - 1) / BN;
        const int bk = (Nk + BN - 1) / BN;
        const int bv = (Nv + BN - 1) / BN;
        const int bg = (Ng + BN - 1) / BN;
        const int total_blocks = bq + bk + bv + bg;
        if (coal256_v2 && x_half_scaled != nullptr) {
            const size_t mn_tot = (size_t)M * (size_t)total_N;
            const bool can_sk4 = (splitk_buf != nullptr && K >= 2048 && total_blocks <= 64 &&
                                  splitk_buf_floats >= 4u * mn_tot);
            const bool can_sk2 = (!can_sk4 && splitk_buf != nullptr && K >= 2048 &&
                                  splitk_buf_floats >= 2u * mn_tot);
            auto launch_v2_sk = [&](auto sk_tag) {
                constexpr int SK = decltype(sk_tag)::value;
                dim3 grid(total_blocks, SK);
                mg_nvfp4_qkvg_tc_coal256_v2_kernel<BN_WARPS, SK><<<grid, dim3(BN_WARPS * 32), 0, stream>>>(
                    x_half_scaled,
                    wq_fp4, wq_sc, gsq, Nq, yq,
                    wk_fp4, wk_sc, gsk, Nk, yk,
                    wv_fp4, wv_sc, gsv, Nv, yv,
                    wg_fp4, wg_sc, gsg, Ng, yg,
                    (SK > 1) ? splitk_buf : nullptr,
                    bq, bk, bv, M, K);
                if constexpr (SK > 1) {
                    const int mn_q = M * Nq, mn_k = M * Nk, mn_v = M * Nv, mn_g = M * Ng;
                    const int total_pairs = ((mn_q + 1) >> 1) + ((mn_k + 1) >> 1) +
                                            ((mn_v + 1) >> 1) + ((mn_g + 1) >> 1);
                    mg_nvfp4_qkvg_splitk_reduce_kernel<SK><<<dim3((total_pairs + 255) / 256), dim3(256), 0, stream>>>(
                        splitk_buf,
                        yq, gsq * 16.0f, mn_q,
                        yk, gsk * 16.0f, mn_k,
                        yv, gsv * 16.0f, mn_v,
                        yg, gsg * 16.0f, mn_g);
                }
            };
            if (can_sk4) {
                launch_v2_sk(std::integral_constant<int, 4>{});
            } else if (can_sk2) {
                launch_v2_sk(std::integral_constant<int, 2>{});
            } else {
                launch_v2_sk(std::integral_constant<int, 1>{});
            }
            return;
        }
        dim3 grid(total_blocks);
        if (pipe_mode > 0) {
            mg_nvfp4_qkvg_tc_coal256_pipe_kernel<BN_WARPS><<<grid, dim3(BN_WARPS * 32), 0, stream>>>(
                x, wq_fp4, wq_sc, gsq, Nq, yq,
                wk_fp4, wk_sc, gsk, Nk, yk,
                wv_fp4, wv_sc, gsv, Nv, yv,
                wg_fp4, wg_sc, gsg, Ng, yg,
                bq, bk, bv, M, K);
        } else {
            mg_nvfp4_qkvg_tc_coal256_kernel<BN_WARPS><<<grid, dim3(BN_WARPS * 32), 0, stream>>>(
                x, wq_fp4, wq_sc, gsq, Nq, yq,
                wk_fp4, wk_sc, gsk, Nk, yk,
                wv_fp4, wv_sc, gsv, Nv, yv,
                wg_fp4, wg_sc, gsg, Ng, yg,
                bq, bk, bv, M, K);
        }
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
                cur, K, stream, pipe_mode, t1_gemv_fast, sm_count);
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
    cudaStream_t stream,
    int pipe_mode,
    int t1_gemv_fast,
    int sm_count,
    const __half* x_half_scaled,
    __half* out_half_scaled,
    bool coal256_v2,
    float* gate_up_splitk_buf,
    size_t gate_up_splitk_floats,
    bool coal256_v3) {
    if (M <= 0 || inter <= 0 || K <= 0) return;
    if (M == 1 && K <= 20480 && (K & 31) == 0) {
        if (t1_gemv_fast > 0) {
            const auto plan = muse_glimmer_t1_gemv_plan(MuseGlimmerT1GemvOp::GateUpSwiGlu, inter, K, sm_count);
            const int threads = plan.warps_per_block * 32;
            const int rows_per_block = plan.warps_per_block * 2;
            dim3 grid((inter + rows_per_block - 1) / rows_per_block);
            const size_t shmem = (size_t)K * sizeof(__half);
            mg_nvfp4_gate_up_swiglu_t1_kernel<<<grid, dim3(threads), shmem, stream>>>(
                x, wg_fp4, wg_sc, gsg, wu_fp4, wu_sc, gsu, out, inter, K);
            return;
        }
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
        if (coal256_v3 && x_half_scaled != nullptr) {
            launch_mg_init_v3_carveout();
            const size_t need_sk2 = 4u * (size_t)M * (size_t)inter;
            if (gate_up_splitk_buf != nullptr && K >= 512 && gate_up_splitk_floats >= need_sk2) {
                constexpr int SK = 2;
                dim3 grid_sk((inter + BN - 1) / BN, SK);
                mg_nvfp4_gate_up_swiglu_tc_coal256_v3_kernel<BN_WARPS, SK><<<grid_sk, dim3(BN_WARPS * 32), 0, stream>>>(
                    x_half_scaled, wg_fp4, wg_sc, gsg, wu_fp4, wu_sc, gsu,
                    out, out_half_scaled, gate_up_splitk_buf, M, inter, K);
                const int mn = M * inter;
                const int pairs = (mn + 1) >> 1;
                mg_gate_up_splitk_swiglu_reduce_kernel<SK><<<dim3((pairs + 255) / 256), dim3(256), 0, stream>>>(
                    gate_up_splitk_buf, gsg * 16.0f, gsu * 16.0f, out, out_half_scaled, mn);
            } else {
                mg_nvfp4_gate_up_swiglu_tc_coal256_v3_kernel<BN_WARPS, 1><<<grid, dim3(BN_WARPS * 32), 0, stream>>>(
                    x_half_scaled, wg_fp4, wg_sc, gsg, wu_fp4, wu_sc, gsu,
                    out, out_half_scaled, nullptr, M, inter, K);
            }
        } else if (coal256_v2 && x_half_scaled != nullptr) {
            const size_t need_sk2 = 4u * (size_t)M * (size_t)inter;
            if (gate_up_splitk_buf != nullptr && K >= 512 && gate_up_splitk_floats >= need_sk2) {
                constexpr int SK = 2;
                dim3 grid_sk((inter + BN - 1) / BN, SK);
                mg_nvfp4_gate_up_swiglu_tc_coal256_v2_kernel<BN_WARPS, SK><<<grid_sk, dim3(BN_WARPS * 32), 0, stream>>>(
                    x_half_scaled, wg_fp4, wg_sc, gsg, wu_fp4, wu_sc, gsu,
                    out, out_half_scaled, gate_up_splitk_buf, M, inter, K);
                const int mn = M * inter;
                const int pairs = (mn + 1) >> 1;
                mg_gate_up_splitk_swiglu_reduce_kernel<SK><<<dim3((pairs + 255) / 256), dim3(256), 0, stream>>>(
                    gate_up_splitk_buf, gsg * 16.0f, gsu * 16.0f, out, out_half_scaled, mn);
            } else {
                mg_nvfp4_gate_up_swiglu_tc_coal256_v2_kernel<BN_WARPS, 1><<<grid, dim3(BN_WARPS * 32), 0, stream>>>(
                    x_half_scaled, wg_fp4, wg_sc, gsg, wu_fp4, wu_sc, gsu,
                    out, out_half_scaled, nullptr, M, inter, K);
            }
        } else if (pipe_mode > 0) {
            mg_nvfp4_gate_up_swiglu_tc_coal256_pipe_kernel<BN_WARPS><<<grid, dim3(BN_WARPS * 32), 0, stream>>>(
                x, wg_fp4, wg_sc, gsg, wu_fp4, wu_sc, gsu, out, M, inter, K);
        } else {
            mg_nvfp4_gate_up_swiglu_tc_coal256_kernel<BN_WARPS><<<grid, dim3(BN_WARPS * 32), 0, stream>>>(
                x, wg_fp4, wg_sc, gsg, wu_fp4, wu_sc, gsu, out, M, inter, K);
        }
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
                out + (size_t)m * (size_t)inter, cur, inter, K, stream, pipe_mode, t1_gemv_fast, sm_count);
        }
    }
}

void launch_mg_quant_bf16_to_nvfp4_rowwise(
    const __nv_bfloat16* x,
    uint8_t* out_fp4,
    uint8_t* out_sc,
    int M,
    int K,
    cudaStream_t stream,
    float act_pre_scale,
    float* out_row_inv_alpha) {
    if (M <= 0 || K <= 0 || (K & 15) != 0 || !x || !out_fp4 || !out_sc) return;
    if (out_row_inv_alpha != nullptr) {
        mg_quant_bf16_to_nvfp4_rowwise_dyn_kernel<<<dim3(M), dim3(256), 0, stream>>>(
            x, out_fp4, out_sc, out_row_inv_alpha, M, K);
        return;
    }
    const int K_s = K >> 4;
    mg_quant_bf16_to_nvfp4_rowwise_kernel<<<dim3((K_s + 127) / 128, M), dim3(128), 0, stream>>>(
        x, out_fp4, out_sc, M, K, act_pre_scale);
}

void launch_mg_nvfp4_gate_up_swiglu_w4a4_tc(
    const __nv_bfloat16* x_bf16,
    uint8_t* x_fp4_scratch,
    uint8_t* x_sc_scratch,
    const uint8_t* wg_fp4, const uint8_t* wg_sc, float gsg,
    const uint8_t* wu_fp4, const uint8_t* wu_sc, float gsu,
    uint8_t* act_fp4_out,
    uint8_t* act_sc_out,
    __nv_bfloat16* act_bf16_out,
    int M,
    int inter,
    int K,
    cudaStream_t stream,
    float* gate_up_splitk_buf,
    size_t gate_up_splitk_floats,
    float x_act_pre_scale,
    float out_act_pre_scale,
    float* x_row_scale) {
    if (M <= 0 || M > 16 || inter <= 0 || K <= 0 || (K & 127) != 0 || (inter & 15) != 0) return;
    if (x_bf16 != nullptr) {
        launch_mg_quant_bf16_to_nvfp4_rowwise(
            x_bf16, x_fp4_scratch, x_sc_scratch, M, K, stream, x_act_pre_scale, x_row_scale);
    }
    const size_t need_sk2 = 4u * (size_t)M * (size_t)inter;
    const bool use_coal256 = ((K & 255) == 0);
    if (gate_up_splitk_buf != nullptr && K >= (use_coal256 ? 512 : 256) && gate_up_splitk_floats >= need_sk2) {
        constexpr int SK = 2;
        if (use_coal256) {
            dim3 grid((inter + 31) / 32, SK);
            mg_nvfp4_gate_up_swiglu_w4a4_tc_coal256_kernel<SK><<<grid, dim3(128), 0, stream>>>(
                x_fp4_scratch, x_sc_scratch,
                wg_fp4, wg_sc, gsg,
                wu_fp4, wu_sc, gsu,
                act_fp4_out, act_sc_out, act_bf16_out, gate_up_splitk_buf,
                M, inter, K, out_act_pre_scale, x_row_scale);
        } else {
            dim3 grid((inter + 31) / 32, SK);
            mg_nvfp4_gate_up_swiglu_w4a4_tc_mw_kernel<SK><<<grid, dim3(128), 0, stream>>>(
                x_fp4_scratch, x_sc_scratch,
                wg_fp4, wg_sc, gsg,
                wu_fp4, wu_sc, gsu,
                act_fp4_out, act_sc_out, act_bf16_out, gate_up_splitk_buf,
                M, inter, K, out_act_pre_scale, x_row_scale);
        }
        const int total_blks = M * (inter >> 4);
        mg_gate_up_splitk_swiglu_quant_nvfp4_kernel<SK><<<dim3((total_blks + 31) / 32), dim3(128), 0, stream>>>(
            gate_up_splitk_buf, gsg, gsu, act_fp4_out, act_sc_out, act_bf16_out, M, inter, out_act_pre_scale, x_row_scale);
    } else {
        if (use_coal256) {
            dim3 grid((inter + 31) / 32);
            mg_nvfp4_gate_up_swiglu_w4a4_tc_coal256_kernel<1><<<grid, dim3(128), 0, stream>>>(
                x_fp4_scratch, x_sc_scratch,
                wg_fp4, wg_sc, gsg,
                wu_fp4, wu_sc, gsu,
                act_fp4_out, act_sc_out, act_bf16_out, nullptr,
                M, inter, K, out_act_pre_scale, x_row_scale);
        } else {
            dim3 grid((inter + 31) / 32);
            mg_nvfp4_gate_up_swiglu_w4a4_tc_mw_kernel<1><<<grid, dim3(128), 0, stream>>>(
                x_fp4_scratch, x_sc_scratch,
                wg_fp4, wg_sc, gsg,
                wu_fp4, wu_sc, gsu,
                act_fp4_out, act_sc_out, act_bf16_out, nullptr,
                M, inter, K, out_act_pre_scale, x_row_scale);
        }
    }
}

void launch_mg_nvfp4_w4a4_tc_gemm(
    const uint8_t* x_fp4,
    const uint8_t* x_sc,
    const uint8_t* w_fp4,
    const uint8_t* w_sc,
    float global_scale,
    __nv_bfloat16* y_bf16,
    float* splitk_buf,
    size_t splitk_buf_floats,
    int M,
    int N,
    int K,
    cudaStream_t stream,
    int* unreduced_sk_out,
    const float* row_scale) {
    if (unreduced_sk_out) *unreduced_sk_out = 0;
    if (M <= 0 || M > 16 || N <= 0 || K <= 0 || (K & 127) != 0) return;
    constexpr int BN_WARPS = 6;
    constexpr int BN = BN_WARPS * 8; // 48 cols/CTA
    const size_t mn = (size_t)M * (size_t)N;
    const bool use_coal256 = ((K & 255) == 0);
    if (splitk_buf != nullptr && K >= (use_coal256 ? 1024 : 512) && splitk_buf_floats >= 4u * mn) {
        constexpr int SK = 4;
        dim3 grid((N + BN - 1) / BN, SK);
        if (use_coal256) {
            mg_nvfp4_w4a4_tc_splitk_coal256_kernel<BN_WARPS, SK><<<grid, dim3(BN_WARPS * 32), 0, stream>>>(
                x_fp4, x_sc, w_fp4, w_sc, global_scale, y_bf16, splitk_buf, M, N, K, row_scale);
        } else {
            mg_nvfp4_w4a4_tc_splitk_mw_kernel<BN_WARPS, SK><<<grid, dim3(BN_WARPS * 32), 0, stream>>>(
                x_fp4, x_sc, w_fp4, w_sc, global_scale, y_bf16, splitk_buf, M, N, K, row_scale);
        }
        if (unreduced_sk_out != nullptr) {
            *unreduced_sk_out = SK;
        } else {
            const int pairs = (int)((mn + 1u) >> 1);
            mg_nvfp4_tc_splitk_reduce_kernel<SK><<<dim3((pairs + 255) / 256), dim3(256), 0, stream>>>(
                splitk_buf, y_bf16, global_scale, (int)mn, row_scale, N);
        }
    } else {
        dim3 grid((N + BN - 1) / BN, 1);
        if (use_coal256) {
            mg_nvfp4_w4a4_tc_splitk_coal256_kernel<BN_WARPS, 1><<<grid, dim3(BN_WARPS * 32), 0, stream>>>(
                x_fp4, x_sc, w_fp4, w_sc, global_scale, y_bf16, nullptr, M, N, K, row_scale);
        } else {
            mg_nvfp4_w4a4_tc_splitk_mw_kernel<BN_WARPS, 1><<<grid, dim3(BN_WARPS * 32), 0, stream>>>(
                x_fp4, x_sc, w_fp4, w_sc, global_scale, y_bf16, nullptr, M, N, K, row_scale);
        }
    }
}

void launch_mg_nvfp4_qkvg_w4a4_tc(
    const uint8_t* x_fp4,
    const uint8_t* x_sc,
    const uint8_t* wq_fp4, const uint8_t* wq_sc, float gsq, int Qdim, __nv_bfloat16* q_out,
    const uint8_t* wk_fp4, const uint8_t* wk_sc, float gsk, int KVdim, __nv_bfloat16* k_out,
    const uint8_t* wv_fp4, const uint8_t* wv_sc, float gsv, int Vdim, __nv_bfloat16* v_out,
    const uint8_t* wg_fp4, const uint8_t* wg_sc, float gsg, int Gdim, __nv_bfloat16* g_out,
    float* splitk_buf,
    size_t splitk_buf_floats,
    int M,
    int K,
    cudaStream_t stream,
    const float* row_scale) {
    if (M <= 0 || M > 16 || K <= 0 || (K & 127) != 0) return;
    if ((K & 255) == 0) {
        constexpr int BN_WARPS = 4;
        constexpr int BN = BN_WARPS * 8; // 32 cols/CTA
        const int nQ = (Qdim + BN - 1) / BN;
        const int nK = (KVdim + BN - 1) / BN;
        const int nV = (Vdim + BN - 1) / BN;
        const int nG = (Gdim + BN - 1) / BN;
        const int total_ctas = nQ + nK + nV + nG;
        if (total_ctas <= 0) return;
        mg_nvfp4_qkvg_w4a4_tc_coal256_kernel<BN_WARPS><<<dim3(total_ctas), dim3(BN_WARPS * 32), 0, stream>>>(
            x_fp4, x_sc,
            wq_fp4, wq_sc, gsq, Qdim, q_out,
            wk_fp4, wk_sc, gsk, KVdim, k_out,
            wv_fp4, wv_sc, gsv, Vdim, v_out,
            wg_fp4, wg_sc, gsg, Gdim, g_out,
            nQ, nK, nV, M, K, row_scale);
    } else {
        launch_mg_nvfp4_w4a4_tc_gemm(x_fp4, x_sc, wq_fp4, wq_sc, gsq, q_out, splitk_buf, splitk_buf_floats, M, Qdim, K, stream, nullptr, row_scale);
        launch_mg_nvfp4_w4a4_tc_gemm(x_fp4, x_sc, wk_fp4, wk_sc, gsk, k_out, splitk_buf, splitk_buf_floats, M, KVdim, K, stream, nullptr, row_scale);
        launch_mg_nvfp4_w4a4_tc_gemm(x_fp4, x_sc, wv_fp4, wv_sc, gsv, v_out, splitk_buf, splitk_buf_floats, M, Vdim, K, stream, nullptr, row_scale);
        launch_mg_nvfp4_w4a4_tc_gemm(x_fp4, x_sc, wg_fp4, wg_sc, gsg, g_out, splitk_buf, splitk_buf_floats, M, Gdim, K, stream, nullptr, row_scale);
    }
}

void launch_mg_nvfp4_lm_head_softcap_w4a4_tc(
    const uint8_t* x_fp4,
    const uint8_t* x_sc,
    const uint8_t* w_fp4,
    const uint8_t* w_sc,
    float global_scale,
    float output_multiplier,
    float softcap,
    float* logits_out,
    int M,
    int V,
    int K,
    cudaStream_t stream,
    const float* row_scale) {
    if (M <= 0 || M > 16 || V <= 0 || K <= 0 || (K & 255) != 0) return;
    constexpr int BN_WARPS = 6;
    constexpr int BN = BN_WARPS * 8; // 48 cols/CTA
    dim3 grid((V + BN - 1) / BN);
    mg_nvfp4_lm_head_softcap_w4a4_tc_coal256_kernel<BN_WARPS><<<grid, dim3(BN_WARPS * 32), 0, stream>>>(
        x_fp4, x_sc, w_fp4, w_sc, global_scale, output_multiplier, softcap, logits_out, M, V, K, row_scale);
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
    cudaStream_t stream,
    const float* d_inv_freq,
    bool fast_1warp,
    const int32_t* d_real_T) {
    if (T <= 0) return;
    if (fast_1warp && HD == 128) {
        dim3 grid((Hq + Hkv + 3) / 4, T);
        mg_qk_norm_rope_kv_write_fast_kernel<<<grid, dim3(128), 0, stream>>>(
            q, k_in, v_in, k_cache, v_cache, d_start_pos, start_pos_fallback,
            T, Hq, Hkv, kv_cap, rope_theta, eps, qk_scale_factor, d_inv_freq, d_real_T);
        return;
    }
    dim3 grid(Hq + Hkv, T);
    const size_t shmem = (size_t)HD * sizeof(float);
    mg_qk_norm_rope_kv_write_kernel<<<grid, dim3(128), shmem, stream>>>(
        q, k_in, v_in, k_cache, v_cache, d_start_pos, start_pos_fallback,
        T, Hq, Hkv, HD, kv_cap, rope_theta, eps, qk_scale_factor, d_inv_freq);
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
    cudaStream_t stream,
    const float* d_inv_freq) {
    if (B <= 0) return;
    dim3 grid(Hq + Hkv, B);
    const size_t shmem = (size_t)HD * sizeof(float);
    mg_qk_norm_rope_kv_write_batch_kernel<<<grid, dim3(128), shmem, stream>>>(
        q, k_in, v_in, d_k_caches, d_v_caches, d_positions,
        B, Hq, Hkv, HD, kv_cap, rope_theta, eps, qk_scale_factor, d_inv_freq);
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

__device__ __forceinline__ int mg_swiz128_col(int r, int c) {
    return c ^ ((r & 7) << 3);
}

__device__ __forceinline__ float mg_ex2_approx(float x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    float out;
    asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(out) : "f"(x));
    return out;
#else
    return exp2f(x);
#endif
}

// Tail padding zeroing fast-path for fused NVFP4-swizzled attention epilogue (q_base >= real_T).
// Zeros out_fp4 only for qt < M_pad (respecting d_act_fp4 allocation size) and out_sc_swiz for all BQ rows.
template <int BQ>
__device__ __forceinline__ void mg_prefill_attn_zero_tail_nvfp4_swiz(
    uint8_t* __restrict__ out_fp4,
    uint8_t* __restrict__ out_sc_swiz,
    int q_base,
    int h,
    int Hq,
    int M_pad,
    int M_s_pad) {
    static_assert(BQ == 32 || BQ == 64, "BQ must be 32 or 64");
    if (q_base >= M_s_pad) return;
    if (q_base < M_pad) {
        const int n_rows = (q_base + BQ <= M_pad) ? BQ : (M_pad - q_base);
        for (int idx = threadIdx.x; idx < n_rows * 16; idx += blockDim.x) {
            const int r = idx >> 4;
            const int c4 = idx & 15;
            reinterpret_cast<uint32_t*>(
                out_fp4 + (size_t)(q_base + r) * (size_t)(Hq * 64) + (size_t)h * 64u)[c4] = 0u;
        }
    }
    if (threadIdx.x < 64) {
        const int tk_local = threadIdx.x >> 5;
        const int r_sub = threadIdx.x & 31;
        const int tm = q_base >> 7;
        const int tk = h * 2 + tk_local;
        const size_t tile_base =
            ((size_t)tm * (size_t)(Hq * 2) + (size_t)tk) * 512u + (size_t)r_sub * 16u;
        if constexpr (BQ == 64) {
            const int half = (q_base >> 6) & 1;
            *reinterpret_cast<uint2*>(out_sc_swiz + tile_base + (size_t)half * 8u) = make_uint2(0u, 0u);
        } else {
            const int quad = (q_base >> 5) & 3;
            *reinterpret_cast<uint32_t*>(out_sc_swiz + tile_base + (size_t)quad * 4u) = 0u;
        }
    }
}

// L4a shared fused epilogue: attn_out (FP32 accumulators) * sigmoid(G) -> NVFP4 + swizzled UE4M3 scales.
// Reuses dead Q/K/V SMEM buffer: sh_o_f32[BQ][136] + sh_sc[2][BQ][4] (35,328 B for BQ=64, 17,664 B for BQ=32).
// Caller must ensure SMEM is synchronized before calling (all Q/K/V reads finished).
template <int BQ>
__device__ __forceinline__ void mg_prefill_attn_epilogue_fused_nvfp4_swiz(
    uint8_t* smem_raw,
    const float (&o_acc)[16][4],
    float l0,
    float l1,
    const __nv_bfloat16* __restrict__ gate,
    uint8_t* __restrict__ out_fp4,
    uint8_t* __restrict__ out_sc_swiz,
    int q_base,
    int real_T,
    int M_pad,
    int h,
    int Hq,
    int gate_row_stride = 0,
    float gate_scale = 1.0f) {
    static_assert(BQ == 32 || BQ == 64, "BQ must be 32 or 64");
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int group = lane >> 2;
    const int tid_g = lane & 3;

    float (*sh_o_f32)[136] = reinterpret_cast<float (*)[136]>(smem_raw);
    uint8_t (*sh_sc)[BQ][4] =
        reinterpret_cast<uint8_t (*)[BQ][4]>(smem_raw + (size_t)BQ * 136u * sizeof(float));

    // Step 1: Scatter normalized FP32 accumulators into padded SMEM (0 bank conflicts).
    const float inv_l0 = (l0 > 0.0f) ? __frcp_rn(l0) : 0.0f;
    const float inv_l1 = (l1 > 0.0f) ? __frcp_rn(l1) : 0.0f;
    const int r0 = wid * 16 + group;
    const int r1 = r0 + 8;
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        const int d0 = dt * 8 + tid_g * 2;
        *reinterpret_cast<float2*>(&sh_o_f32[r0][d0]) =
            make_float2(o_acc[dt][0] * inv_l0, o_acc[dt][1] * inv_l0);
        *reinterpret_cast<float2*>(&sh_o_f32[r1][d0]) =
            make_float2(o_acc[dt][2] * inv_l1, o_acc[dt][3] * inv_l1);
    }
    __syncthreads();

    // Step 2: Half-warp row loop (16 threads/row, 8 elems/thread).
    // ITS-safe: never continue/break before __shfl_xor_sync(0xFFFFFFFFu, lmax, 1).
    const int hw_id = threadIdx.x >> 4;
    const int lane16 = threadIdx.x & 15;
    const int c8 = lane16 * 8;
    const int n_hw = blockDim.x >> 4;
    const size_t fp4_row_bytes = (size_t)Hq * 64u;
    const size_t fp4_head_off = (size_t)h * 64u;
    const size_t g_stride = (gate_row_stride > 0) ? (size_t)gate_row_stride : ((size_t)Hq * 128u);

    for (int r = hw_id; r < BQ; r += n_hw) {
        const int qt = q_base + r;
        const bool active = (qt < real_T);
        float y[8];
        float lmax = 0.0f;
        if (active) {
            const float4 o0 = *reinterpret_cast<const float4*>(&sh_o_f32[r][c8]);
            const float4 o1 = *reinterpret_cast<const float4*>(&sh_o_f32[r][c8 + 4]);
            const uint4 gv = mg_ldcs_u4(reinterpret_cast<const uint4*>(
                gate + (size_t)qt * g_stride + (size_t)h * 128u + (size_t)c8));
            float2 gf0 = mg_bf16x2_u32_to_f32x2(gv.x);
            float2 gf1 = mg_bf16x2_u32_to_f32x2(gv.y);
            float2 gf2 = mg_bf16x2_u32_to_f32x2(gv.z);
            float2 gf3 = mg_bf16x2_u32_to_f32x2(gv.w);
            if (gate_scale != 1.0f) {
                gf0.x *= gate_scale;
                gf0.y *= gate_scale;
                gf1.x *= gate_scale;
                gf1.y *= gate_scale;
                gf2.x *= gate_scale;
                gf2.y *= gate_scale;
                gf3.x *= gate_scale;
                gf3.y *= gate_scale;
            }
            y[0] = o0.x * __frcp_rn(1.0f + __expf(-gf0.x));
            y[1] = o0.y * __frcp_rn(1.0f + __expf(-gf0.y));
            y[2] = o0.z * __frcp_rn(1.0f + __expf(-gf1.x));
            y[3] = o0.w * __frcp_rn(1.0f + __expf(-gf1.y));
            y[4] = o1.x * __frcp_rn(1.0f + __expf(-gf2.x));
            y[5] = o1.y * __frcp_rn(1.0f + __expf(-gf2.y));
            y[6] = o1.z * __frcp_rn(1.0f + __expf(-gf3.x));
            y[7] = o1.w * __frcp_rn(1.0f + __expf(-gf3.y));
            lmax = fmaxf(
                fmaxf(fmaxf(fabsf(y[0]), fabsf(y[1])), fmaxf(fabsf(y[2]), fabsf(y[3]))),
                fmaxf(fmaxf(fabsf(y[4]), fabsf(y[5])), fmaxf(fabsf(y[6]), fabsf(y[7]))));
        }
        const float bmax = fmaxf(lmax, __shfl_xor_sync(0xFFFFFFFFu, lmax, 1));
        uint8_t s_u8 = 0u;
        uint32_t w = 0u;
        if (active) {
            float inv_s = 0.0f;
            if (bmax > 0.0f) {
                const float sc = fminf(448.0f, bmax * (1.0f / 6.0f));
                s_u8 = (uint8_t)__nv_cvt_float_to_fp8(sc, __NV_SATFINITE, __NV_E4M3);
                if (s_u8 == 0u && bmax > 1e-6f) s_u8 = 1u;
                inv_s = k_mg_e4m3_inv_lut[s_u8];
            }
            const uint32_t b0 = (uint8_t)__nv_cvt_float2_to_fp4x2(
                make_float2(y[0] * inv_s, y[1] * inv_s), __NV_E2M1, cudaRoundNearest);
            const uint32_t b1 = (uint8_t)__nv_cvt_float2_to_fp4x2(
                make_float2(y[2] * inv_s, y[3] * inv_s), __NV_E2M1, cudaRoundNearest);
            const uint32_t b2 = (uint8_t)__nv_cvt_float2_to_fp4x2(
                make_float2(y[4] * inv_s, y[5] * inv_s), __NV_E2M1, cudaRoundNearest);
            const uint32_t b3 = (uint8_t)__nv_cvt_float2_to_fp4x2(
                make_float2(y[6] * inv_s, y[7] * inv_s), __NV_E2M1, cudaRoundNearest);
            w = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        }
        if (qt < M_pad) {
            reinterpret_cast<uint32_t*>(
                out_fp4 + (size_t)qt * fp4_row_bytes + fp4_head_off)[lane16] = w;
        }
        if ((lane16 & 1) == 0) {
            const int bl = lane16 >> 1;
            sh_sc[bl >> 2][r][bl & 3] = active ? s_u8 : 0u;
        }
    }
    __syncthreads();

    // Step 3: Coalesced out_sc_swiz flush (head h owns 2 complete disjoint tk tiles: h*2 + {0, 1}).
    if (threadIdx.x < 64) {
        const int tk_local = threadIdx.x >> 5;
        const int r_sub = threadIdx.x & 31;
        const int tm = q_base >> 7;
        const int tk = h * 2 + tk_local;
        const size_t tile_base =
            ((size_t)tm * (size_t)(Hq * 2) + (size_t)tk) * 512u + (size_t)r_sub * 16u;
        if constexpr (BQ == 64) {
            const uint32_t sc_a = *reinterpret_cast<const uint32_t*>(&sh_sc[tk_local][r_sub][0]);
            const uint32_t sc_b = *reinterpret_cast<const uint32_t*>(&sh_sc[tk_local][r_sub + 32][0]);
            const int half = (q_base >> 6) & 1;
            *reinterpret_cast<uint2*>(out_sc_swiz + tile_base + (size_t)half * 8u) =
                make_uint2(sc_a, sc_b);
        } else {
            const uint32_t sc_a = *reinterpret_cast<const uint32_t*>(&sh_sc[tk_local][r_sub][0]);
            const int quad = (q_base >> 5) & 3;
            *reinterpret_cast<uint32_t*>(out_sc_swiz + tile_base + (size_t)quad * 4u) = sc_a;
        }
    }
}

// Coalesced BF16 gated epilogue via sh_o_f32[BQ][136]: eliminates 16B-strided d_attn_out writes.
template <int BQ>
__device__ __forceinline__ void mg_prefill_attn_epilogue_bf16_coalesced(
    uint8_t* smem_raw,
    const float (&o_acc)[16][4],
    float l0,
    float l1,
    const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16* __restrict__ out,
    int q_base,
    int real_T,
    int h,
    int Hq,
    int gate_row_stride = 0,
    float gate_scale = 1.0f) {
    static_assert(BQ == 32 || BQ == 64, "BQ must be 32 or 64");
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int group = lane >> 2;
    const int tid_g = lane & 3;

    float (*sh_o_f32)[136] = reinterpret_cast<float (*)[136]>(smem_raw);
    const float inv_l0 = (l0 > 0.0f) ? __frcp_rn(l0) : 0.0f;
    const float inv_l1 = (l1 > 0.0f) ? __frcp_rn(l1) : 0.0f;
    const int r0 = wid * 16 + group;
    const int r1 = r0 + 8;
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        const int d0 = dt * 8 + tid_g * 2;
        *reinterpret_cast<float2*>(&sh_o_f32[r0][d0]) =
            make_float2(o_acc[dt][0] * inv_l0, o_acc[dt][1] * inv_l0);
        *reinterpret_cast<float2*>(&sh_o_f32[r1][d0]) =
            make_float2(o_acc[dt][2] * inv_l1, o_acc[dt][3] * inv_l1);
    }
    __syncthreads();

    const int hw_id = threadIdx.x >> 4;
    const int lane16 = threadIdx.x & 15;
    const int c8 = lane16 * 8;
    const int n_hw = blockDim.x >> 4;
    const size_t g_stride = (gate_row_stride > 0) ? (size_t)gate_row_stride : ((size_t)Hq * 128u);
    for (int r = hw_id; r < BQ; r += n_hw) {
        const int qt = q_base + r;
        if (qt >= real_T) continue;
        const float4 o0 = *reinterpret_cast<const float4*>(&sh_o_f32[r][c8]);
        const float4 o1 = *reinterpret_cast<const float4*>(&sh_o_f32[r][c8 + 4]);
        const size_t out_off = ((size_t)qt * (size_t)Hq + (size_t)h) * 128u + (size_t)c8;
        const size_t g_off = (size_t)qt * g_stride + (size_t)h * 128u + (size_t)c8;
        const uint4 gv = *reinterpret_cast<const uint4*>(gate + g_off);
        float2 gf0 = mg_bf16x2_u32_to_f32x2(gv.x);
        float2 gf1 = mg_bf16x2_u32_to_f32x2(gv.y);
        float2 gf2 = mg_bf16x2_u32_to_f32x2(gv.z);
        float2 gf3 = mg_bf16x2_u32_to_f32x2(gv.w);
        if (gate_scale != 1.0f) {
            gf0.x *= gate_scale;
            gf0.y *= gate_scale;
            gf1.x *= gate_scale;
            gf1.y *= gate_scale;
            gf2.x *= gate_scale;
            gf2.y *= gate_scale;
            gf3.x *= gate_scale;
            gf3.y *= gate_scale;
        }
        uint4 ov;
        ov.x = mg_pack_bf16x2(o0.x * __frcp_rn(1.0f + __expf(-gf0.x)),
                              o0.y * __frcp_rn(1.0f + __expf(-gf0.y)));
        ov.y = mg_pack_bf16x2(o0.z * __frcp_rn(1.0f + __expf(-gf1.x)),
                              o0.w * __frcp_rn(1.0f + __expf(-gf1.y)));
        ov.z = mg_pack_bf16x2(o1.x * __frcp_rn(1.0f + __expf(-gf2.x)),
                              o1.y * __frcp_rn(1.0f + __expf(-gf2.y)));
        ov.w = mg_pack_bf16x2(o1.z * __frcp_rn(1.0f + __expf(-gf3.x)),
                              o1.w * __frcp_rn(1.0f + __expf(-gf3.y)));
        *reinterpret_cast<uint4*>(out + out_off) = ov;
    }
}

// Fast solo prefill TC attention: BK=32, padded sh_q/sh_k/sh_v (HD_PAD=136), cp.async.cg.16,
// ldmatrix_x4/x2/x2_trans, conditional rescale, and BQ=32 (for T<=384 -> 192 CTAs on 188 SMs) or BQ=64.
// Optional L4a FUSE_NVFP4_SWIZ fuses attn_out * sigmoid(G) -> NVFP4 + swizzled scales (0 extra VRAM).
template <int BQ, bool FUSE_NVFP4_SWIZ = false>
__global__ void mg_attn_gated_prefill_fast_tc_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    __nv_bfloat16* __restrict__ out,
    const int32_t* __restrict__ d_start_pos,
    int start_pos_fallback,
    const int32_t* __restrict__ d_real_T,
    int T_fallback,
    int Hq,
    int Hkv,
    int kv_cap,
    int sliding_window,
    uint8_t* __restrict__ out_fp4 = nullptr,
    uint8_t* __restrict__ out_sc_swiz = nullptr,
    int M_pad = 0,
    int M_s_pad = 0,
    int gate_row_stride = 0,
    float gate_scale = 1.0f,
    int q_row_stride = 0) {
    static_assert(BQ == 32 || BQ == 64, "BQ must be 32 or 64");
    constexpr int HD = 128;
    constexpr int HD_PAD = 136;
    constexpr int BK = 32;

    const int start_pos = d_start_pos ? *d_start_pos : start_pos_fallback;
    const int T = d_real_T ? *d_real_T : T_fallback;
    const int h = blockIdx.x;
    const int q_base = blockIdx.y * BQ;
    if (h >= Hq) return;
    if (q_base >= T) {
        if constexpr (FUSE_NVFP4_SWIZ) {
            mg_prefill_attn_zero_tail_nvfp4_swiz<BQ>(out_fp4, out_sc_swiz, q_base, h, Hq, M_pad, M_s_pad);
        }
        return;
    }

    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int group = lane >> 2;
    const int tid_g = lane & 3;
    const int kv_head = h / (Hq / Hkv);
    const float scale = rsqrtf((float)HD);

    struct FastTcQkvSmem {
        __nv_bfloat16 q[BQ][HD_PAD];
        __nv_bfloat16 k[BK][HD_PAD];
        __nv_bfloat16 v[BK][HD_PAD];
    };
    struct FastTcPlainSmem {
        FastTcQkvSmem qkv;
    };
    union FastTcFusedSmem {
        FastTcQkvSmem qkv;
        struct {
            float o_f32[BQ][136];
            uint8_t sc[2][BQ][4];
        } epi;
    };
    __shared__ __align__(16) std::conditional_t<FUSE_NVFP4_SWIZ, FastTcFusedSmem, FastTcPlainSmem> smem_u;
    __nv_bfloat16 (&sh_q)[BQ][HD_PAD] = smem_u.qkv.q;
    __nv_bfloat16 (&sh_k)[BK][HD_PAD] = smem_u.qkv.k;
    __nv_bfloat16 (&sh_v)[BK][HD_PAD] = smem_u.qkv.v;

    const size_t q_stride = (q_row_stride > 0) ? (size_t)q_row_stride : ((size_t)Hq * (size_t)HD);
    for (int idx = threadIdx.x; idx < BQ * (HD / 8); idx += blockDim.x) {
        const int r = idx >> 4;
        const int c8 = (idx & 15) << 3;
        const int qt = q_base + r;
        if (qt < T) {
            mg_cp_async_cg_16(
                &sh_q[r][c8],
                q + (size_t)qt * q_stride + (size_t)h * (size_t)HD + (size_t)c8);
        } else {
            *reinterpret_cast<uint4*>(&sh_q[r][c8]) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    mg_cp_async_commit();
    mg_cp_async_wait_0();
    __syncthreads();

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

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int ld_q_row = wid * 16 + (((lane & 8) ? 8 : 0) + (lane & 7));
    const int ld_q_col_off = (lane & 16) ? 8 : 0;
    const int ld_k_row_off = lane & 7;
    const int ld_k_col_off = (lane & 8) ? 8 : 0;
    const int ld_v_row_off = ((lane & 8) ? 8 : 0) + (lane & 7);
#endif

    float m0 = -FLT_MAX, m1 = -FLT_MAX;
    float l0 = 0.0f, l1 = 0.0f;
    float o_acc[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o_acc[dt][0] = 0.0f; o_acc[dt][1] = 0.0f; o_acc[dt][2] = 0.0f; o_acc[dt][3] = 0.0f;
    }

    const int warp_max_t = (q_base + wid * 16 + 15 < T) ? (q_base + wid * 16 + 15) : (T - 1);
    const bool warp_active_q = (q_base + wid * 16 < T);

    for (int kb = k_begin; kb < k_limit; kb += BK) {
        const int tile_len = (kb + BK <= k_limit) ? BK : (k_limit - kb);
        for (int idx = threadIdx.x; idx < BK * (HD / 8); idx += blockDim.x) {
            const int tk = idx >> 4;
            const int c8 = (idx & 15) << 3;
            if (tk < tile_len) {
                const int slot_k = (kb + tk) % kv_cap;
                const size_t base = ((size_t)slot_k * (size_t)Hkv + (size_t)kv_head) * (size_t)HD + (size_t)c8;
                mg_cp_async_cg_16(&sh_k[tk][c8], k_cache + base);
                mg_cp_async_cg_16(&sh_v[tk][c8], v_cache + base);
            } else {
                *reinterpret_cast<uint4*>(&sh_k[tk][c8]) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&sh_v[tk][c8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        mg_cp_async_commit();
        mg_cp_async_wait_0();
        __syncthreads();

        if (warp_active_q && kb <= start_pos + warp_max_t) {
            float s0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float s1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float s2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float s3[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 800
            const int rq0 = wid * 16 + group;
            const int rq1 = rq0 + 8;
#endif

            #pragma unroll
            for (int d0 = 0; d0 < HD; d0 += 16) {
                uint32_t a[4];
                uint32_t bk0[2], bk1[2], bk2[2], bk3[2];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                mg_ldmatrix_x4(a[0], a[1], a[2], a[3], &sh_q[ld_q_row][d0 + ld_q_col_off]);
                mg_ldmatrix_x2(bk0[0], bk0[1], &sh_k[0 + ld_k_row_off][d0 + ld_k_col_off]);
                mg_ldmatrix_x2(bk1[0], bk1[1], &sh_k[8 + ld_k_row_off][d0 + ld_k_col_off]);
                mg_ldmatrix_x2(bk2[0], bk2[1], &sh_k[16 + ld_k_row_off][d0 + ld_k_col_off]);
                mg_ldmatrix_x2(bk3[0], bk3[1], &sh_k[24 + ld_k_row_off][d0 + ld_k_col_off]);
#else
                a[0] = *reinterpret_cast<const uint32_t*>(&sh_q[rq0][d0 + tid_g * 2]);
                a[1] = *reinterpret_cast<const uint32_t*>(&sh_q[rq1][d0 + tid_g * 2]);
                a[2] = *reinterpret_cast<const uint32_t*>(&sh_q[rq0][d0 + tid_g * 2 + 8]);
                a[3] = *reinterpret_cast<const uint32_t*>(&sh_q[rq1][d0 + tid_g * 2 + 8]);
                bk0[0] = *reinterpret_cast<const uint32_t*>(&sh_k[group][d0 + tid_g * 2]);
                bk0[1] = *reinterpret_cast<const uint32_t*>(&sh_k[group][d0 + tid_g * 2 + 8]);
                bk1[0] = *reinterpret_cast<const uint32_t*>(&sh_k[group + 8][d0 + tid_g * 2]);
                bk1[1] = *reinterpret_cast<const uint32_t*>(&sh_k[group + 8][d0 + tid_g * 2 + 8]);
                bk2[0] = *reinterpret_cast<const uint32_t*>(&sh_k[group + 16][d0 + tid_g * 2]);
                bk2[1] = *reinterpret_cast<const uint32_t*>(&sh_k[group + 16][d0 + tid_g * 2 + 8]);
                bk3[0] = *reinterpret_cast<const uint32_t*>(&sh_k[group + 24][d0 + tid_g * 2]);
                bk3[1] = *reinterpret_cast<const uint32_t*>(&sh_k[group + 24][d0 + tid_g * 2 + 8]);
#endif
                mg_mma_m16n8k16_bf16(s0, a, bk0, s0);
                mg_mma_m16n8k16_bf16(s1, a, bk1, s1);
                mg_mma_m16n8k16_bf16(s2, a, bk2, s2);
                mg_mma_m16n8k16_bf16(s3, a, bk3, s3);
            }

            const int k_lim = kb + tile_len;
            const int kc0 = kb + tid_g * 2;
            const int kc1 = kc0 + 1;
            const int kc2 = kc0 + 8;
            const int kc3 = kc0 + 9;
            const int kc4 = kc0 + 16;
            const int kc5 = kc0 + 17;
            const int kc6 = kc0 + 24;
            const int kc7 = kc0 + 25;

            auto mask_s = [&](float v, int qt, int pos, int ks, int kc) -> float {
                return (qt < T && kc < k_lim && kc <= pos && kc >= ks) ? (v * scale) : -FLT_MAX;
            };
            s0[0] = mask_s(s0[0], qt0, pos0, ks0, kc0);
            s0[1] = mask_s(s0[1], qt0, pos0, ks0, kc1);
            s1[0] = mask_s(s1[0], qt0, pos0, ks0, kc2);
            s1[1] = mask_s(s1[1], qt0, pos0, ks0, kc3);
            s2[0] = mask_s(s2[0], qt0, pos0, ks0, kc4);
            s2[1] = mask_s(s2[1], qt0, pos0, ks0, kc5);
            s3[0] = mask_s(s3[0], qt0, pos0, ks0, kc6);
            s3[1] = mask_s(s3[1], qt0, pos0, ks0, kc7);

            s0[2] = mask_s(s0[2], qt1, pos1, ks1, kc0);
            s0[3] = mask_s(s0[3], qt1, pos1, ks1, kc1);
            s1[2] = mask_s(s1[2], qt1, pos1, ks1, kc2);
            s1[3] = mask_s(s1[3], qt1, pos1, ks1, kc3);
            s2[2] = mask_s(s2[2], qt1, pos1, ks1, kc4);
            s2[3] = mask_s(s2[3], qt1, pos1, ks1, kc5);
            s3[2] = mask_s(s3[2], qt1, pos1, ks1, kc6);
            s3[3] = mask_s(s3[3], qt1, pos1, ks1, kc7);

            float rm0 = fmaxf(
                fmaxf(fmaxf(s0[0], s0[1]), fmaxf(s1[0], s1[1])),
                fmaxf(fmaxf(s2[0], s2[1]), fmaxf(s3[0], s3[1])));
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 1));
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 2));

            float rm1 = fmaxf(
                fmaxf(fmaxf(s0[2], s0[3]), fmaxf(s1[2], s1[3])),
                fmaxf(fmaxf(s2[2], s2[3]), fmaxf(s3[2], s3[3])));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 1));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 2));

            const float m0_new = fmaxf(m0, rm0);
            const float m1_new = fmaxf(m1, rm1);
            const bool rescale0 = (m0_new != m0);
            const bool rescale1 = (m1_new != m1);
            const float alpha0 = rescale0 ? ((m0_new > -1e30f && m0 > -1e30f) ? __expf(m0 - m0_new) : 0.0f) : 1.0f;
            const float alpha1 = rescale1 ? ((m1_new > -1e30f && m1 > -1e30f) ? __expf(m1 - m1_new) : 0.0f) : 1.0f;

            const float p00 = (s0[0] > -1e30f) ? __expf(s0[0] - m0_new) : 0.0f;
            const float p01 = (s0[1] > -1e30f) ? __expf(s0[1] - m0_new) : 0.0f;
            const float p02 = (s1[0] > -1e30f) ? __expf(s1[0] - m0_new) : 0.0f;
            const float p03 = (s1[1] > -1e30f) ? __expf(s1[1] - m0_new) : 0.0f;
            const float p04 = (s2[0] > -1e30f) ? __expf(s2[0] - m0_new) : 0.0f;
            const float p05 = (s2[1] > -1e30f) ? __expf(s2[1] - m0_new) : 0.0f;
            const float p06 = (s3[0] > -1e30f) ? __expf(s3[0] - m0_new) : 0.0f;
            const float p07 = (s3[1] > -1e30f) ? __expf(s3[1] - m0_new) : 0.0f;

            const float p10 = (s0[2] > -1e30f) ? __expf(s0[2] - m1_new) : 0.0f;
            const float p11 = (s0[3] > -1e30f) ? __expf(s0[3] - m1_new) : 0.0f;
            const float p12 = (s1[2] > -1e30f) ? __expf(s1[2] - m1_new) : 0.0f;
            const float p13 = (s1[3] > -1e30f) ? __expf(s1[3] - m1_new) : 0.0f;
            const float p14 = (s2[2] > -1e30f) ? __expf(s2[2] - m1_new) : 0.0f;
            const float p15 = (s2[3] > -1e30f) ? __expf(s2[3] - m1_new) : 0.0f;
            const float p16 = (s3[2] > -1e30f) ? __expf(s3[2] - m1_new) : 0.0f;
            const float p17 = (s3[3] > -1e30f) ? __expf(s3[3] - m1_new) : 0.0f;

            float ps0 = (p00 + p01 + p02 + p03) + (p04 + p05 + p06 + p07);
            ps0 += __shfl_xor_sync(0xFFFFFFFFu, ps0, 1);
            ps0 += __shfl_xor_sync(0xFFFFFFFFu, ps0, 2);

            float ps1 = (p10 + p11 + p12 + p13) + (p14 + p15 + p16 + p17);
            ps1 += __shfl_xor_sync(0xFFFFFFFFu, ps1, 1);
            ps1 += __shfl_xor_sync(0xFFFFFFFFu, ps1, 2);

            l0 = l0 * alpha0 + ps0;
            l1 = l1 * alpha1 + ps1;
            m0 = m0_new;
            m1 = m1_new;

            if (rescale0) {
                #pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    o_acc[dt][0] *= alpha0;
                    o_acc[dt][1] *= alpha0;
                }
            }
            if (rescale1) {
                #pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    o_acc[dt][2] *= alpha1;
                    o_acc[dt][3] *= alpha1;
                }
            }

            uint32_t pa0[4], pa1[4];
            pa0[0] = mg_pack_bf16x2(p00, p01);
            pa0[1] = mg_pack_bf16x2(p10, p11);
            pa0[2] = mg_pack_bf16x2(p02, p03);
            pa0[3] = mg_pack_bf16x2(p12, p13);
            pa1[0] = mg_pack_bf16x2(p04, p05);
            pa1[1] = mg_pack_bf16x2(p14, p15);
            pa1[2] = mg_pack_bf16x2(p06, p07);
            pa1[3] = mg_pack_bf16x2(p16, p17);

            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                uint32_t vb0[2], vb1[2];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                mg_ldmatrix_x2_trans(vb0[0], vb0[1], &sh_v[0 + ld_v_row_off][dt * 8]);
                mg_ldmatrix_x2_trans(vb1[0], vb1[1], &sh_v[16 + ld_v_row_off][dt * 8]);
#else
                const int d = dt * 8 + group;
                auto load_v_pair = [&](int row_base, uint32_t (&vb)[2]) {
                    uint16_t v0, v1, v2, v3;
                    __builtin_memcpy(&v0, &sh_v[row_base + tid_g * 2][d], 2);
                    __builtin_memcpy(&v1, &sh_v[row_base + tid_g * 2 + 1][d], 2);
                    __builtin_memcpy(&v2, &sh_v[row_base + tid_g * 2 + 8][d], 2);
                    __builtin_memcpy(&v3, &sh_v[row_base + tid_g * 2 + 9][d], 2);
                    vb[0] = (uint32_t)v0 | ((uint32_t)v1 << 16);
                    vb[1] = (uint32_t)v2 | ((uint32_t)v3 << 16);
                };
                load_v_pair(0, vb0);
                load_v_pair(16, vb1);
#endif
                mg_mma_m16n8k16_bf16(o_acc[dt], pa0, vb0, o_acc[dt]);
                mg_mma_m16n8k16_bf16(o_acc[dt], pa1, vb1, o_acc[dt]);
            }
        }
        __syncthreads();
    }

    if constexpr (FUSE_NVFP4_SWIZ) {
        (void)out;
        __syncthreads();
        mg_prefill_attn_epilogue_fused_nvfp4_swiz<BQ>(
            reinterpret_cast<uint8_t*>(&smem_u),
            o_acc, l0, l1, gate, out_fp4, out_sc_swiz,
            q_base, T, M_pad, h, Hq, gate_row_stride, gate_scale);
    } else {
        (void)out_fp4;
        (void)out_sc_swiz;
        (void)M_pad;
        (void)M_s_pad;
        const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
        const size_t g_stride = (gate_row_stride > 0) ? (size_t)gate_row_stride : ((size_t)Hq * (size_t)HD);
        const size_t off0 = ((size_t)qt0 * (size_t)Hq + (size_t)h) * (size_t)HD;
        const size_t off1 = ((size_t)qt1 * (size_t)Hq + (size_t)h) * (size_t)HD;
        const size_t g_off0 = (size_t)qt0 * g_stride + (size_t)h * (size_t)HD;
        const size_t g_off1 = (size_t)qt1 * g_stride + (size_t)h * (size_t)HD;

        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            const int d0 = dt * 8 + tid_g * 2;
            if (qt0 < T) {
                const uint32_t gv = *reinterpret_cast<const uint32_t*>(gate + g_off0 + d0);
                float2 gf = mg_bf16x2_u32_to_f32x2(gv);
                if (gate_scale != 1.0f) {
                    gf.x *= gate_scale;
                    gf.y *= gate_scale;
                }
                const float sig0 = 1.0f / (1.0f + __expf(-gf.x));
                const float sig1 = 1.0f / (1.0f + __expf(-gf.y));
                *reinterpret_cast<uint32_t*>(out + off0 + d0) =
                    mg_pack_bf16x2((o_acc[dt][0] * inv_l0) * sig0, (o_acc[dt][1] * inv_l0) * sig1);
            }
            if (qt1 < T) {
                const uint32_t gv = *reinterpret_cast<const uint32_t*>(gate + g_off1 + d0);
                float2 gf = mg_bf16x2_u32_to_f32x2(gv);
                if (gate_scale != 1.0f) {
                    gf.x *= gate_scale;
                    gf.y *= gate_scale;
                }
                const float sig0 = 1.0f / (1.0f + __expf(-gf.x));
                const float sig1 = 1.0f / (1.0f + __expf(-gf.y));
                *reinterpret_cast<uint32_t*>(out + off1 + d0) =
                    mg_pack_bf16x2((o_acc[dt][2] * inv_l1) * sig0, (o_acc[dt][3] * inv_l1) * sig1);
            }
        }
    }
}

// L4b: Cooperative 64x128 BF16 KV tile load via cp.async.cg.16 with Swizzle<3,3,3> (0 bank conflicts).
// Fast path when tile_len==64 and kb_slot+64 <= kv_cap executes zero modulo and zero wrap branches.
__device__ __forceinline__ void mg_fa2_v2_load_kv_tile(
    __nv_bfloat16 (*dst_sh)[128],
    const __nv_bfloat16* __restrict__ cache,
    int kv_head,
    int Hkv,
    int kb,
    int kb_slot,
    int k_limit,
    int kv_cap) {
    const int r0 = threadIdx.x >> 4;
    const int c8 = (threadIdx.x & 15) << 3;
    const int tile_len = (kb + 64 <= k_limit) ? 64 : (k_limit - kb);
    if (tile_len == 64 && kb_slot + 64 <= kv_cap) {
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            const int tk = s * 8 + r0;
            const size_t base =
                ((size_t)(kb_slot + tk) * (size_t)Hkv + (size_t)kv_head) * 128u + (size_t)c8;
            mg_cp_async_cg_16(&dst_sh[tk][mg_swiz128_col(tk, c8)], cache + base);
        }
        return;
    }
    int slot = (kv_cap >= 8)
                   ? ((kb_slot + r0 >= kv_cap) ? (kb_slot + r0 - kv_cap) : (kb_slot + r0))
                   : 0;
    #pragma unroll
    for (int s = 0; s < 8; ++s) {
        const int tk = s * 8 + r0;
        if (tk < tile_len) {
            const int sk = (kv_cap >= 8) ? slot : ((kb + tk) % kv_cap);
            const size_t base =
                ((size_t)sk * (size_t)Hkv + (size_t)kv_head) * 128u + (size_t)c8;
            mg_cp_async_cg_16(&dst_sh[tk][mg_swiz128_col(tk, c8)], cache + base);
        } else {
            *reinterpret_cast<uint4*>(&dst_sh[tk][mg_swiz128_col(tk, c8)]) =
                make_uint4(0u, 0u, 0u, 0u);
        }
        slot += 8;
        if (slot >= kv_cap) slot -= kv_cap;
    }
}

// L4b: Single staggered 64-key tile step (K[t] already committed into sh_k_cur).
// Overlaps V[t] cp.async with Q@K^T+softmax and K[t+1] cp.async with P@V.
// MASKED=false compiles Phase 2 with zero mask/window/bounds branches and raw-space max reduction.
template <bool MASKED>
__device__ __forceinline__ void mg_fa2_v2_tile_step(
    const uint32_t (&q_reg)[8][4],
    __nv_bfloat16 (*sh_k_cur)[128],
    __nv_bfloat16 (*sh_k_nxt)[128],
    __nv_bfloat16 (*sh_v)[128],
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    int kv_head,
    int Hkv,
    int kv_cap,
    int kb,
    int kb_slot,
    int next_kb_slot,
    int k_limit,
    bool has_next,
    int qt0,
    int qt1,
    int pos0,
    int pos1,
    int ks0,
    int ks1,
    int real_T,
    int lane,
    int tid_g,
    float scale_log2e,
    float& m0,
    float& m1,
    float& l0,
    float& l1,
    float (&o_acc)[16][4]) {
    // 1. Wait for K[t] in sh_k_cur and ensure prior tile's sh_v reads have completed.
    mg_cp_async_wait_0();
    __syncthreads();

    // 2. Overlap V[t] load into sh_v with Q@K^T + online softmax.
    mg_fa2_v2_load_kv_tile(sh_v, v_cache, kv_head, Hkv, kb, kb_slot, k_limit, kv_cap);
    mg_cp_async_commit();

    // 3. S = Q @ sh_k_cur^T (8 x 8 = 64 m16n8k16 MMAs/warp; 32 ldmatrix.x4 instead of 64 ldmatrix.x2).
    float s[8][4];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        s[k][0] = 0.0f;
        s[k][1] = 0.0f;
        s[k][2] = 0.0f;
        s[k][3] = 0.0f;
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    // ldmatrix.x4 maps:
    //   mat0 (lanes  0.. 7) -> bk0[0]: rows p*16 + 0.. 7, cols d0 + 0
    //   mat1 (lanes  8..15) -> bk0[1]: rows p*16 + 0.. 7, cols d0 + 8
    //   mat2 (lanes 16..23) -> bk1[0]: rows p*16 + 8..15, cols d0 + 0
    //   mat3 (lanes 24..31) -> bk1[1]: rows p*16 + 8..15, cols d0 + 8
    const int ld_k_row_off = ((lane & 16) ? 8 : 0) + (lane & 7);
    const int ld_k_col_off = (lane & 8) ? 8 : 0;
#else
    const int group = lane >> 2;
#endif
    #pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        const int d0 = dt * 16;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            uint32_t bk0[2], bk1[2];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            const int kr = p * 16 + ld_k_row_off;
            mg_ldmatrix_x4(
                bk0[0], bk0[1], bk1[0], bk1[1],
                &sh_k_cur[kr][mg_swiz128_col(kr, d0 + ld_k_col_off)]);
#else
            const int kr0 = (2 * p) * 8 + group;
            const int kr1 = (2 * p + 1) * 8 + group;
            bk0[0] = *reinterpret_cast<const uint32_t*>(&sh_k_cur[kr0][mg_swiz128_col(kr0, d0 + tid_g * 2)]);
            bk0[1] = *reinterpret_cast<const uint32_t*>(&sh_k_cur[kr0][mg_swiz128_col(kr0, d0 + tid_g * 2 + 8)]);
            bk1[0] = *reinterpret_cast<const uint32_t*>(&sh_k_cur[kr1][mg_swiz128_col(kr1, d0 + tid_g * 2)]);
            bk1[1] = *reinterpret_cast<const uint32_t*>(&sh_k_cur[kr1][mg_swiz128_col(kr1, d0 + tid_g * 2 + 8)]);
#endif
            mg_mma_m16n8k16_bf16(s[2 * p + 0], q_reg[dt], bk0, s[2 * p + 0]);
            mg_mma_m16n8k16_bf16(s[2 * p + 1], q_reg[dt], bk1, s[2 * p + 1]);
        }
    }

    // 4. Pre-folded ex2.approx.ftz.f32 online softmax + conditional O-rescale + pack P into BF16 fragments.
    float rm0, rm1;
    if constexpr (MASKED) {
        const bool row0_ok = (qt0 < real_T);
        const bool row1_ok = (qt1 < real_T);
        rm0 = -INFINITY;
        rm1 = -INFINITY;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int kc0 = kb + k * 8 + tid_g * 2;
            const int kc1 = kc0 + 1;
            const bool v00 = row0_ok && (kc0 <= pos0) && (kc0 >= ks0);
            const bool v01 = row0_ok && (kc1 <= pos0) && (kc1 >= ks0);
            const bool v10 = row1_ok && (kc0 <= pos1) && (kc0 >= ks1);
            const bool v11 = row1_ok && (kc1 <= pos1) && (kc1 >= ks1);
            s[k][0] = v00 ? (s[k][0] * scale_log2e) : -INFINITY;
            s[k][1] = v01 ? (s[k][1] * scale_log2e) : -INFINITY;
            s[k][2] = v10 ? (s[k][2] * scale_log2e) : -INFINITY;
            s[k][3] = v11 ? (s[k][3] * scale_log2e) : -INFINITY;
            rm0 = fmaxf(rm0, fmaxf(s[k][0], s[k][1]));
            rm1 = fmaxf(rm1, fmaxf(s[k][2], s[k][3]));
        }
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 1));
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 2));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 1));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 2));
    } else {
        (void)qt0; (void)qt1; (void)pos0; (void)pos1; (void)ks0; (void)ks1; (void)real_T; (void)tid_g;
        float rm0_raw = fmaxf(s[0][0], s[0][1]);
        float rm1_raw = fmaxf(s[0][2], s[0][3]);
        #pragma unroll
        for (int k = 1; k < 8; ++k) {
            rm0_raw = fmaxf(rm0_raw, fmaxf(s[k][0], s[k][1]));
            rm1_raw = fmaxf(rm1_raw, fmaxf(s[k][2], s[k][3]));
        }
        rm0_raw = fmaxf(rm0_raw, __shfl_xor_sync(0xFFFFFFFFu, rm0_raw, 1));
        rm0_raw = fmaxf(rm0_raw, __shfl_xor_sync(0xFFFFFFFFu, rm0_raw, 2));
        rm1_raw = fmaxf(rm1_raw, __shfl_xor_sync(0xFFFFFFFFu, rm1_raw, 1));
        rm1_raw = fmaxf(rm1_raw, __shfl_xor_sync(0xFFFFFFFFu, rm1_raw, 2));
        rm0 = rm0_raw * scale_log2e;
        rm1 = rm1_raw * scale_log2e;
    }

    const float m0_new = fmaxf(m0, rm0);
    const float m1_new = fmaxf(m1, rm1);
    const bool do_rescale0 = (m0_new != m0) && (m0 > -INFINITY);
    const bool do_rescale1 = (m1_new != m1) && (m1 > -INFINITY);
    const float alpha0 = do_rescale0 ? mg_ex2_approx(m0 - m0_new) : 1.0f;
    const float alpha1 = do_rescale1 ? mg_ex2_approx(m1 - m1_new) : 1.0f;
    const float m0_sub = MASKED ? ((m0_new > -INFINITY) ? m0_new : 0.0f) : m0_new;
    const float m1_sub = MASKED ? ((m1_new > -INFINITY) ? m1_new : 0.0f) : m1_new;

    uint32_t pa[4][4];
    float ps0 = 0.0f, ps1 = 0.0f;
    #pragma unroll
    for (int ki = 0; ki < 4; ++ki) {
        const int ka = ki * 2;
        const int kb_i = ka + 1;
        float p00, p01, p02, p03, p10, p11, p12, p13;
        if constexpr (MASKED) {
            p00 = mg_ex2_approx(s[ka][0] - m0_sub);
            p01 = mg_ex2_approx(s[ka][1] - m0_sub);
            p02 = mg_ex2_approx(s[kb_i][0] - m0_sub);
            p03 = mg_ex2_approx(s[kb_i][1] - m0_sub);
            p10 = mg_ex2_approx(s[ka][2] - m1_sub);
            p11 = mg_ex2_approx(s[ka][3] - m1_sub);
            p12 = mg_ex2_approx(s[kb_i][2] - m1_sub);
            p13 = mg_ex2_approx(s[kb_i][3] - m1_sub);
        } else {
            p00 = mg_ex2_approx(fmaf(s[ka][0], scale_log2e, -m0_sub));
            p01 = mg_ex2_approx(fmaf(s[ka][1], scale_log2e, -m0_sub));
            p02 = mg_ex2_approx(fmaf(s[kb_i][0], scale_log2e, -m0_sub));
            p03 = mg_ex2_approx(fmaf(s[kb_i][1], scale_log2e, -m0_sub));
            p10 = mg_ex2_approx(fmaf(s[ka][2], scale_log2e, -m1_sub));
            p11 = mg_ex2_approx(fmaf(s[ka][3], scale_log2e, -m1_sub));
            p12 = mg_ex2_approx(fmaf(s[kb_i][2], scale_log2e, -m1_sub));
            p13 = mg_ex2_approx(fmaf(s[kb_i][3], scale_log2e, -m1_sub));
        }
        ps0 += (p00 + p01) + (p02 + p03);
        ps1 += (p10 + p11) + (p12 + p13);
        pa[ki][0] = mg_pack_bf16x2(p00, p01);
        pa[ki][1] = mg_pack_bf16x2(p10, p11);
        pa[ki][2] = mg_pack_bf16x2(p02, p03);
        pa[ki][3] = mg_pack_bf16x2(p12, p13);
    }
    ps0 += __shfl_xor_sync(0xFFFFFFFFu, ps0, 1);
    ps0 += __shfl_xor_sync(0xFFFFFFFFu, ps0, 2);
    ps1 += __shfl_xor_sync(0xFFFFFFFFu, ps1, 1);
    ps1 += __shfl_xor_sync(0xFFFFFFFFu, ps1, 2);

    l0 = l0 * alpha0 + ps0;
    l1 = l1 * alpha1 + ps1;
    m0 = m0_new;
    m1 = m1_new;

    if (do_rescale0) {
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            o_acc[dt][0] *= alpha0;
            o_acc[dt][1] *= alpha0;
        }
    }
    if (do_rescale1) {
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            o_acc[dt][2] *= alpha1;
            o_acc[dt][3] *= alpha1;
        }
    }

    // 5. Wait for V[t] in sh_v and ensure all warps finished reading sh_k_cur.
    mg_cp_async_wait_0();
    __syncthreads();

    // 6. Overlap K[t+1] load into sh_k_nxt with P@V.
    if (has_next) {
        mg_fa2_v2_load_kv_tile(sh_k_nxt, k_cache, kv_head, Hkv, kb + 64, next_kb_slot, k_limit, kv_cap);
        mg_cp_async_commit();
    }

    // 7. O += P @ sh_v (16 x 4 = 64 m16n8k16 MMAs/warp; 32 ldmatrix.x4.trans instead of 64 ldmatrix.x2.trans).
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    // ldmatrix.x4.trans maps:
    //   mat0 (lanes  0.. 7) -> vb0[0]: rows ki*16 + 0.. 7, cols dp*16 + 0
    //   mat1 (lanes  8..15) -> vb0[1]: rows ki*16 + 8..15, cols dp*16 + 0
    //   mat2 (lanes 16..23) -> vb1[0]: rows ki*16 + 0.. 7, cols dp*16 + 8
    //   mat3 (lanes 24..31) -> vb1[1]: rows ki*16 + 8..15, cols dp*16 + 8
    const int ld_v_row_off = lane & 15;
    const int ld_v_col_off = (lane & 16) ? 8 : 0;
#endif
    #pragma unroll
    for (int ki = 0; ki < 4; ++ki) {
        #pragma unroll
        for (int dp = 0; dp < 8; ++dp) {
            uint32_t vb0[2], vb1[2];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            const int vr = ki * 16 + ld_v_row_off;
            mg_ldmatrix_x4_trans(
                vb0[0], vb0[1], vb1[0], vb1[1],
                &sh_v[vr][mg_swiz128_col(vr, dp * 16 + ld_v_col_off)]);
#else
            const int r_base = ki * 16 + tid_g * 2;
            const int d0 = (2 * dp + 0) * 8 + group;
            const int d1 = (2 * dp + 1) * 8 + group;
            uint16_t u0, u1, u2, u3;
            __builtin_memcpy(&u0, &sh_v[r_base + 0][mg_swiz128_col(r_base + 0, d0)], 2);
            __builtin_memcpy(&u1, &sh_v[r_base + 1][mg_swiz128_col(r_base + 1, d0)], 2);
            __builtin_memcpy(&u2, &sh_v[r_base + 8][mg_swiz128_col(r_base + 8, d0)], 2);
            __builtin_memcpy(&u3, &sh_v[r_base + 9][mg_swiz128_col(r_base + 9, d0)], 2);
            vb0[0] = (uint32_t)u0 | ((uint32_t)u1 << 16);
            vb0[1] = (uint32_t)u2 | ((uint32_t)u3 << 16);
            __builtin_memcpy(&u0, &sh_v[r_base + 0][mg_swiz128_col(r_base + 0, d1)], 2);
            __builtin_memcpy(&u1, &sh_v[r_base + 1][mg_swiz128_col(r_base + 1, d1)], 2);
            __builtin_memcpy(&u2, &sh_v[r_base + 8][mg_swiz128_col(r_base + 8, d1)], 2);
            __builtin_memcpy(&u3, &sh_v[r_base + 9][mg_swiz128_col(r_base + 9, d1)], 2);
            vb1[0] = (uint32_t)u0 | ((uint32_t)u1 << 16);
            vb1[1] = (uint32_t)u2 | ((uint32_t)u3 << 16);
#endif
            mg_mma_m16n8k16_bf16(o_acc[2 * dp + 0], pa[ki], vb0, o_acc[2 * dp + 0]);
            mg_mma_m16n8k16_bf16(o_acc[2 * dp + 1], pa[ki], vb1, o_acc[2 * dp + 1]);
        }
    }
}

// L4b: Staggered BQ=64, BK=64 2-stage cp.async XOR-swizzled FA2 kernel (48 KiB SMEM, 2 CTAs/SM on sm_120a).
// - Reverse q_tile scheduling (longest causal tiles scheduled first across 188 SMs)
// - Q held permanently in registers q_reg[8][4] (32 regs/thread)
// - Pure Swizzle<3,3,3> layout (no +8 padding): sh_k[0] (16 KiB) + sh_k[1] (16 KiB) + sh_v (16 KiB) = 48 KiB
// - Exact 3-phase loop (Phase 2 interior compiles with ZERO mask/window/bounds checks)
// - Coalesced epilogue (fused NVFP4+swizzled scales when FUSE_NVFP4_SWIZ=true, coalesced BF16 when false)
template <bool FUSE_NVFP4_SWIZ>
__global__ __launch_bounds__(128, 2) void mg_attn_gated_prefill_fa2_v2_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    __nv_bfloat16* __restrict__ out,
    const int32_t* __restrict__ d_start_pos,
    int start_pos_fallback,
    const int32_t* __restrict__ d_real_T,
    int T_fallback,
    int Hq,
    int Hkv,
    int kv_cap,
    int sliding_window,
    uint8_t* __restrict__ out_fp4,
    uint8_t* __restrict__ out_sc_swiz,
    int M_pad,
    int M_s_pad,
    int gate_row_stride = 0,
    float gate_scale = 1.0f,
    int q_row_stride = 0) {
    constexpr int BQ = 64;
    constexpr int BK = 64;
    constexpr int HD = 128;
    constexpr size_t kFa2V2SmemBytes = 3u * (size_t)BK * (size_t)HD * sizeof(__nv_bfloat16);
    static_assert(kFa2V2SmemBytes == 49152u, "FA2 v2 SMEM must be 49,152 B");
    static_assert((size_t)BQ * 136u * sizeof(float) + 2u * (size_t)BQ * 4u <= kFa2V2SmemBytes,
                  "FA2 v2 epilogue must fit in SMEM");

    const int start_pos = d_start_pos ? *d_start_pos : start_pos_fallback;
    const int real_T = d_real_T ? *d_real_T : T_fallback;
    const int h = blockIdx.x;
    if (h >= Hq) return;

    const int n_active_q_tiles = (real_T > 0) ? ((real_T + BQ - 1) / BQ) : 0;
    const int q_tile = ((int)blockIdx.y < n_active_q_tiles)
                           ? ((n_active_q_tiles - 1) - (int)blockIdx.y)
                           : (int)blockIdx.y;
    const int q_base = q_tile * BQ;
    if (q_base >= real_T) {
        if constexpr (FUSE_NVFP4_SWIZ) {
            mg_prefill_attn_zero_tail_nvfp4_swiz<BQ>(out_fp4, out_sc_swiz, q_base, h, Hq, M_pad, M_s_pad);
        }
        return;
    }

    extern __shared__ __align__(16) uint8_t smem_raw[];
    __nv_bfloat16 (*sh_k0)[128] = reinterpret_cast<__nv_bfloat16 (*)[128]>(smem_raw + 0u);
    __nv_bfloat16 (*sh_k1)[128] = reinterpret_cast<__nv_bfloat16 (*)[128]>(smem_raw + 16384u);
    __nv_bfloat16 (*sh_v)[128] = reinterpret_cast<__nv_bfloat16 (*)[128]>(smem_raw + 32768u);

    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int group = lane >> 2;
    const int tid_g = lane & 3;
    const int kv_head = h / (Hq / Hkv);
    const float scale_log2e = rsqrtf((float)HD) * 1.4426950408889634f;

    // Prologue: load Q[q_base..q_base+63] into sh_k0 (XOR-swizzled), then permanently into q_reg[8][4].
    {
        const size_t q_stride = (q_row_stride > 0) ? (size_t)q_row_stride : ((size_t)Hq * (size_t)HD);
        const int r0 = threadIdx.x >> 4;
        const int c8 = (threadIdx.x & 15) << 3;
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            const int r = s * 8 + r0;
            const int qt = q_base + r;
            if (qt < real_T) {
                const size_t q_off = (size_t)qt * q_stride + (size_t)h * (size_t)HD + (size_t)c8;
                mg_cp_async_cg_16(&sh_k0[r][mg_swiz128_col(r, c8)], q + q_off);
            } else {
                *reinterpret_cast<uint4*>(&sh_k0[r][mg_swiz128_col(r, c8)]) =
                    make_uint4(0u, 0u, 0u, 0u);
            }
        }
        mg_cp_async_commit();
        mg_cp_async_wait_0();
        __syncthreads();
    }

    uint32_t q_reg[8][4];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int ld_q_row = wid * 16 + (lane & 15);
    const int ld_q_col_off = (lane & 16) ? 8 : 0;
#else
    const int rq0 = wid * 16 + group;
    const int rq1 = rq0 + 8;
#endif
    #pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        const int d0 = dt * 16;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        mg_ldmatrix_x4(
            q_reg[dt][0], q_reg[dt][1], q_reg[dt][2], q_reg[dt][3],
            &sh_k0[ld_q_row][mg_swiz128_col(ld_q_row, d0 + ld_q_col_off)]);
#else
        q_reg[dt][0] = *reinterpret_cast<const uint32_t*>(&sh_k0[rq0][mg_swiz128_col(rq0, d0 + tid_g * 2)]);
        q_reg[dt][1] = *reinterpret_cast<const uint32_t*>(&sh_k0[rq1][mg_swiz128_col(rq1, d0 + tid_g * 2)]);
        q_reg[dt][2] = *reinterpret_cast<const uint32_t*>(&sh_k0[rq0][mg_swiz128_col(rq0, d0 + tid_g * 2 + 8)]);
        q_reg[dt][3] = *reinterpret_cast<const uint32_t*>(&sh_k0[rq1][mg_swiz128_col(rq1, d0 + tid_g * 2 + 8)]);
#endif
    }
    __syncthreads();

    // Compute exact 3-phase bounds (mirrors muse_glimmer_fa2_v2_phase_bounds).
    const int q_end = (q_base + BQ < real_T) ? (q_base + BQ) : real_T;
    const int pos_min = start_pos + q_base;
    const int pos_max = start_pos + q_end - 1;
    const int k_begin = (sliding_window > 0 && pos_min >= sliding_window) ? (pos_min - sliding_window + 1) : 0;
    const int k_limit = pos_max + 1;
    const int n_tiles = (k_limit > k_begin) ? ((k_limit - k_begin + BK - 1) / BK) : 0;
    const int ks_max = (sliding_window > 0 && pos_max >= sliding_window) ? (pos_max - sliding_window + 1) : 0;
    int left_end = (ks_max > k_begin) ? ((ks_max - k_begin + BK - 1) / BK) : 0;
    if (left_end > n_tiles) left_end = n_tiles;
    const int mid_start = left_end;
    int mid_end = (pos_min + 1 > k_begin) ? ((pos_min + 1 - k_begin) / BK) : 0;
    if (mid_end < mid_start) mid_end = mid_start;
    if (mid_end > n_tiles) mid_end = n_tiles;

    const int qt0 = q_base + wid * 16 + group;
    const int qt1 = qt0 + 8;
    const int pos0 = start_pos + qt0;
    const int pos1 = start_pos + qt1;
    const int ks0 = (sliding_window > 0 && pos0 >= sliding_window) ? (pos0 - sliding_window + 1) : 0;
    const int ks1 = (sliding_window > 0 && pos1 >= sliding_window) ? (pos1 - sliding_window + 1) : 0;

    float m0 = -INFINITY, m1 = -INFINITY;
    float l0 = 0.0f, l1 = 0.0f;
    float o_acc[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o_acc[dt][0] = 0.0f;
        o_acc[dt][1] = 0.0f;
        o_acc[dt][2] = 0.0f;
        o_acc[dt][3] = 0.0f;
    }

    if (n_tiles > 0) {
        int kb = k_begin;
        int kb_slot = k_begin % kv_cap;
        mg_fa2_v2_load_kv_tile(sh_k0, k_cache, kv_head, Hkv, kb, kb_slot, k_limit, kv_cap);
        mg_cp_async_commit();

        // Phase 1: [0, left_end) — SWA left boundary (MASKED = true)
        for (int t = 0; t < left_end; ++t) {
            const int next_slot = (kv_cap >= BK)
                                      ? ((kb_slot + BK >= kv_cap) ? (kb_slot + BK - kv_cap) : (kb_slot + BK))
                                      : ((kb + BK) % kv_cap);
            __nv_bfloat16 (*sh_cur)[128] = (t & 1) ? sh_k1 : sh_k0;
            __nv_bfloat16 (*sh_nxt)[128] = (t & 1) ? sh_k0 : sh_k1;
            mg_fa2_v2_tile_step<true>(
                q_reg, sh_cur, sh_nxt, sh_v, k_cache, v_cache, kv_head, Hkv, kv_cap,
                kb, kb_slot, next_slot, k_limit, (t + 1 < n_tiles),
                qt0, qt1, pos0, pos1, ks0, ks1, real_T, lane, tid_g, scale_log2e,
                m0, m1, l0, l1, o_acc);
            kb += BK;
            kb_slot = next_slot;
        }
        // Phase 2: [mid_start, mid_end) — unmasked interior (MASKED = false)
        for (int t = mid_start; t < mid_end; ++t) {
            const int next_slot = (kv_cap >= BK)
                                      ? ((kb_slot + BK >= kv_cap) ? (kb_slot + BK - kv_cap) : (kb_slot + BK))
                                      : ((kb + BK) % kv_cap);
            __nv_bfloat16 (*sh_cur)[128] = (t & 1) ? sh_k1 : sh_k0;
            __nv_bfloat16 (*sh_nxt)[128] = (t & 1) ? sh_k0 : sh_k1;
            mg_fa2_v2_tile_step<false>(
                q_reg, sh_cur, sh_nxt, sh_v, k_cache, v_cache, kv_head, Hkv, kv_cap,
                kb, kb_slot, next_slot, k_limit, (t + 1 < n_tiles),
                qt0, qt1, pos0, pos1, ks0, ks1, real_T, lane, tid_g, scale_log2e,
                m0, m1, l0, l1, o_acc);
            kb += BK;
            kb_slot = next_slot;
        }
        // Phase 3: [mid_end, n_tiles) — causal diagonal + tail (MASKED = true)
        for (int t = mid_end; t < n_tiles; ++t) {
            const int next_slot = (kv_cap >= BK)
                                      ? ((kb_slot + BK >= kv_cap) ? (kb_slot + BK - kv_cap) : (kb_slot + BK))
                                      : ((kb + BK) % kv_cap);
            __nv_bfloat16 (*sh_cur)[128] = (t & 1) ? sh_k1 : sh_k0;
            __nv_bfloat16 (*sh_nxt)[128] = (t & 1) ? sh_k0 : sh_k1;
            mg_fa2_v2_tile_step<true>(
                q_reg, sh_cur, sh_nxt, sh_v, k_cache, v_cache, kv_head, Hkv, kv_cap,
                kb, kb_slot, next_slot, k_limit, (t + 1 < n_tiles),
                qt0, qt1, pos0, pos1, ks0, ks1, real_T, lane, tid_g, scale_log2e,
                m0, m1, l0, l1, o_acc);
            kb += BK;
            kb_slot = next_slot;
        }
    }
    __syncthreads();

    if constexpr (FUSE_NVFP4_SWIZ) {
        (void)out;
        mg_prefill_attn_epilogue_fused_nvfp4_swiz<BQ>(
            smem_raw, o_acc, l0, l1, gate, out_fp4, out_sc_swiz,
            q_base, real_T, M_pad, h, Hq, gate_row_stride, gate_scale);
    } else {
        (void)out_fp4;
        (void)out_sc_swiz;
        (void)M_pad;
        (void)M_s_pad;
        mg_prefill_attn_epilogue_bf16_coalesced<BQ>(
            smem_raw, o_acc, l0, l1, gate, out, q_base, real_T, h, Hq, gate_row_stride, gate_scale);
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

template <int NUM_SPLITS, bool PIPE_KV = false>
__global__ void mg_attn_gated_verify_gqa8_split_tc_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    float* __restrict__ d_split_m,
    float* __restrict__ d_split_l,
    float* __restrict__ d_split_o,
    const int32_t* __restrict__ d_start_pos,
    int start_pos_fallback,
    int T,
    int Hq,
    int Hkv,
    int kv_cap,
    int sliding_window) {
    static_assert(NUM_SPLITS > 0 && (NUM_SPLITS & (NUM_SPLITS - 1)) == 0,
                  "NUM_SPLITS must be a positive power of two");
    constexpr int HD = 128;
    constexpr int HD_PAD = 136; // +8 bf16 (16B aligned) eliminates SMEM bank conflicts
    constexpr int BK = 16;
    constexpr int NW = 8;
    constexpr int K_STAGES = PIPE_KV ? 2 : 1;

    const int kv_head = blockIdx.x;
    const int q_grp = blockIdx.y;
    const int sp = blockIdx.z;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int group = lane >> 2;
    const int tid_g = lane & 3;
    const int G = Hq / Hkv;
    const int h = kv_head * G + q_grp * NW + wid;
    const int start_pos = d_start_pos ? *d_start_pos : start_pos_fallback;
    const float scale = rsqrtf((float)HD);

    // Static SMEM: PIPE_KV=false -> 43,520 B (42.5 KiB); PIPE_KV=true -> 47,872 B (46.75 KiB <= 48 KiB)
    __shared__ __align__(16) __nv_bfloat16 sh_q[NW][16][HD_PAD];
    __shared__ __align__(16) __nv_bfloat16 sh_k[K_STAGES][BK][HD_PAD];
    __shared__ __align__(16) __nv_bfloat16 sh_v[BK][HD_PAD];

    for (int idx = lane; idx < 16 * (HD / 8); idx += 32) {
        const int r = idx >> 4;
        const int c8 = (idx & 15) << 3;
        uint4 qv = make_uint4(0u, 0u, 0u, 0u);
        if (r < T) {
            qv = *reinterpret_cast<const uint4*>(
                q + ((size_t)r * (size_t)Hq + (size_t)h) * (size_t)HD + (size_t)c8);
        }
        *reinterpret_cast<uint4*>(&sh_q[wid][r][c8]) = qv;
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

    const int ld_q_row = ((lane & 8) ? 8 : 0) + (lane & 7);
    const int ld_q_col_off = (lane & 16) ? 8 : 0;
    const int ld_k_row_off = lane & 7;
    const int ld_k_col_off = (lane & 8) ? 8 : 0;
    const int ld_v_row_off = ((lane & 8) ? 8 : 0) + (lane & 7);

    float m0 = -FLT_MAX, m1 = -FLT_MAX;
    float l0 = 0.0f, l1 = 0.0f;
    float o_acc[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o_acc[dt][0] = 0.0f; o_acc[dt][1] = 0.0f; o_acc[dt][2] = 0.0f; o_acc[dt][3] = 0.0f;
    }

    const int load_tk = threadIdx.x >> 4;
    const int load_c8 = (threadIdx.x & 15) << 3;
    auto issue_k_tile = [&](int st, int kb_arg) {
        const int tl = (kb_arg + BK <= k_limit) ? BK : (k_limit - kb_arg);
        if (load_tk < tl) {
            const int slot_k = (kb_arg + load_tk) % kv_cap;
            const size_t base = ((size_t)slot_k * (size_t)Hkv + (size_t)kv_head) * (size_t)HD + (size_t)load_c8;
            mg_cp_async_cg_16(&sh_k[st][load_tk][load_c8], k_cache + base);
        } else {
            *reinterpret_cast<uint4*>(&sh_k[st][load_tk][load_c8]) = make_uint4(0u, 0u, 0u, 0u);
        }
    };
    auto issue_v_tile = [&](int kb_arg) {
        const int tl = (kb_arg + BK <= k_limit) ? BK : (k_limit - kb_arg);
        if (load_tk < tl) {
            const int slot_k = (kb_arg + load_tk) % kv_cap;
            const size_t base = ((size_t)slot_k * (size_t)Hkv + (size_t)kv_head) * (size_t)HD + (size_t)load_c8;
            mg_cp_async_cg_16(&sh_v[load_tk][load_c8], v_cache + base);
        } else {
            *reinterpret_cast<uint4*>(&sh_v[load_tk][load_c8]) = make_uint4(0u, 0u, 0u, 0u);
        }
    };

    const int kb_init = k_begin + sp * BK;
    if constexpr (PIPE_KV) {
        if (kb_init < k_limit) {
            issue_k_tile(0, kb_init);
            mg_cp_async_commit();
            mg_cp_async_wait_0();
            __syncthreads();
        }
    }

    int tile_iter = 0;
    for (int kb = kb_init; kb < k_limit; kb += NUM_SPLITS * BK, ++tile_iter) {
        const int tile_len = (kb + BK <= k_limit) ? BK : (k_limit - kb);
        const int cur_k = PIPE_KV ? (tile_iter & 1) : 0;
        const int nxt_k = PIPE_KV ? (cur_k ^ 1) : 0;
        const int next_kb = kb + NUM_SPLITS * BK;
        const bool has_next = (next_kb < k_limit);
        if constexpr (PIPE_KV) {
            // Overlap V[it] with Q@K^T+softmax, and overlap K[it+1] with Q@K^T+softmax+P@V!
            issue_v_tile(kb);
            mg_cp_async_commit();
            if (has_next) {
                issue_k_tile(nxt_k, next_kb);
                mg_cp_async_commit();
            }
        } else {
            uint4 kv = make_uint4(0u, 0u, 0u, 0u);
            uint4 vv = make_uint4(0u, 0u, 0u, 0u);
            if (load_tk < tile_len) {
                const int slot_k = (kb + load_tk) % kv_cap;
                const size_t base = ((size_t)slot_k * (size_t)Hkv + (size_t)kv_head) * (size_t)HD + (size_t)load_c8;
                kv = *reinterpret_cast<const uint4*>(k_cache + base);
                vv = *reinterpret_cast<const uint4*>(v_cache + base);
            }
            *reinterpret_cast<uint4*>(&sh_k[0][load_tk][load_c8]) = kv;
            *reinterpret_cast<uint4*>(&sh_v[load_tk][load_c8]) = vv;
            __syncthreads();
        }

        float s0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float s1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int d0 = 0; d0 < HD; d0 += 16) {
            uint32_t a[4];
            uint32_t bk0[2], bk1[2];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            mg_ldmatrix_x4(a[0], a[1], a[2], a[3], &sh_q[wid][ld_q_row][d0 + ld_q_col_off]);
            mg_ldmatrix_x2(bk0[0], bk0[1], &sh_k[cur_k][ld_k_row_off][d0 + ld_k_col_off]);
            mg_ldmatrix_x2(bk1[0], bk1[1], &sh_k[cur_k][8 + ld_k_row_off][d0 + ld_k_col_off]);
#else
            a[0] = *reinterpret_cast<const uint32_t*>(&sh_q[wid][qt0][d0 + tid_g * 2]);
            a[1] = *reinterpret_cast<const uint32_t*>(&sh_q[wid][qt1][d0 + tid_g * 2]);
            a[2] = *reinterpret_cast<const uint32_t*>(&sh_q[wid][qt0][d0 + tid_g * 2 + 8]);
            a[3] = *reinterpret_cast<const uint32_t*>(&sh_q[wid][qt1][d0 + tid_g * 2 + 8]);
            bk0[0] = *reinterpret_cast<const uint32_t*>(&sh_k[cur_k][group][d0 + tid_g * 2]);
            bk0[1] = *reinterpret_cast<const uint32_t*>(&sh_k[cur_k][group][d0 + tid_g * 2 + 8]);
            bk1[0] = *reinterpret_cast<const uint32_t*>(&sh_k[cur_k][group + 8][d0 + tid_g * 2]);
            bk1[1] = *reinterpret_cast<const uint32_t*>(&sh_k[cur_k][group + 8][d0 + tid_g * 2 + 8]);
#endif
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
        const bool rescale0 = (m0_new != m0);
        const bool rescale1 = (m1_new != m1);
        const float alpha0 = rescale0 ? ((m0_new > -1e30f && m0 > -1e30f) ? expf(m0 - m0_new) : 0.0f) : 1.0f;
        const float alpha1 = rescale1 ? ((m1_new > -1e30f && m1 > -1e30f) ? expf(m1 - m1_new) : 0.0f) : 1.0f;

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
        if (rescale0) {
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                o_acc[dt][0] *= alpha0;
                o_acc[dt][1] *= alpha0;
            }
        }
        if (rescale1) {
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                o_acc[dt][2] *= alpha1;
                o_acc[dt][3] *= alpha1;
            }
        }
        if constexpr (PIPE_KV) {
            if (has_next) {
                mg_cp_async_wait<1>();
            } else {
                mg_cp_async_wait<0>();
            }
            __syncthreads();
        }
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            uint32_t vb[2];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            mg_ldmatrix_x2_trans(vb[0], vb[1], &sh_v[ld_v_row_off][dt * 8]);
#else
            const int d = dt * 8 + group;
            uint16_t v0, v1, v2, v3;
            __builtin_memcpy(&v0, &sh_v[tid_g * 2][d], 2);
            __builtin_memcpy(&v1, &sh_v[tid_g * 2 + 1][d], 2);
            __builtin_memcpy(&v2, &sh_v[tid_g * 2 + 8][d], 2);
            __builtin_memcpy(&v3, &sh_v[tid_g * 2 + 9][d], 2);
            vb[0] = (uint32_t)v0 | ((uint32_t)v1 << 16);
            vb[1] = (uint32_t)v2 | ((uint32_t)v3 << 16);
#endif
            mg_mma_m16n8k16_bf16(o_acc[dt], pa, vb, o_acc[dt]);
        }
        if constexpr (PIPE_KV) {
            if (has_next) {
                mg_cp_async_wait<0>();
                __syncthreads();
            }
        } else {
            __syncthreads();
        }
    }

    // Reuse dead sh_q[wid] (16*136*2 = 4352 B >= 8*128*4 = 4096 B) to issue
    // coalesced 128-byte float4 stores to d_split_o (bit-exact vs direct float2 stores).
    __syncwarp();
    float* o_sh = reinterpret_cast<float*>(&sh_q[wid][0][0]);
    if (qt0 < T && tid_g == 0) {
        const size_t ml_idx = ((size_t)h * (size_t)T + (size_t)qt0) * (size_t)NUM_SPLITS + (size_t)sp;
        d_split_m[ml_idx] = m0;
        d_split_l[ml_idx] = l0;
    }
    {
        const uint32_t valid0 = __ballot_sync(0xFFFFFFFFu, (tid_g == 0 && qt0 < T && m0 > -1e30f && l0 > 0.0f));
        if (valid0) {
            if (qt0 < T && m0 > -1e30f && l0 > 0.0f) {
                float* row_sh = o_sh + (size_t)group * (size_t)HD;
                #pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    const int d0 = dt * 8 + tid_g * 2;
                    *reinterpret_cast<float2*>(row_sh + d0) = make_float2(o_acc[dt][0], o_acc[dt][1]);
                }
            }
            __syncwarp();
            const int n_lo = (T < 8) ? T : 8;
            for (int r = 0; r < n_lo; ++r) {
                if ((valid0 >> (r * 4)) & 1u) {
                    const size_t ml_idx = ((size_t)h * (size_t)T + (size_t)r) * (size_t)NUM_SPLITS + (size_t)sp;
                    float4* dst4 = reinterpret_cast<float4*>(d_split_o + ml_idx * (size_t)HD);
                    const float4* src4 = reinterpret_cast<const float4*>(o_sh + (size_t)r * (size_t)HD);
                    dst4[lane] = src4[lane];
                }
            }
            __syncwarp();
        }
    }
    if (qt1 < T && tid_g == 0) {
        const size_t ml_idx = ((size_t)h * (size_t)T + (size_t)qt1) * (size_t)NUM_SPLITS + (size_t)sp;
        d_split_m[ml_idx] = m1;
        d_split_l[ml_idx] = l1;
    }
    {
        const uint32_t valid1 = __ballot_sync(0xFFFFFFFFu, (tid_g == 0 && qt1 < T && m1 > -1e30f && l1 > 0.0f));
        if (valid1) {
            if (qt1 < T && m1 > -1e30f && l1 > 0.0f) {
                float* row_sh = o_sh + (size_t)group * (size_t)HD;
                #pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    const int d0 = dt * 8 + tid_g * 2;
                    *reinterpret_cast<float2*>(row_sh + d0) = make_float2(o_acc[dt][2], o_acc[dt][3]);
                }
            }
            __syncwarp();
            const int n_hi = (T > 8) ? (T - 8) : 0;
            for (int r = 0; r < n_hi; ++r) {
                if ((valid1 >> (r * 4)) & 1u) {
                    const size_t ml_idx = ((size_t)h * (size_t)T + (size_t)(r + 8)) * (size_t)NUM_SPLITS + (size_t)sp;
                    float4* dst4 = reinterpret_cast<float4*>(d_split_o + ml_idx * (size_t)HD);
                    const float4* src4 = reinterpret_cast<const float4*>(o_sh + (size_t)r * (size_t)HD);
                    dst4[lane] = src4[lane];
                }
            }
        }
    }
}

template <int NUM_SPLITS>
__global__ void mg_attn_gated_verify_split_reduce_kernel(
    const __nv_bfloat16* __restrict__ gate,
    const float* __restrict__ d_split_m,
    const float* __restrict__ d_split_l,
    const float* __restrict__ d_split_o,
    __nv_bfloat16* __restrict__ out,
    int T,
    int Hq,
    __half* __restrict__ out_half_scaled) {
    constexpr int HD = 128;
    constexpr float kXScale = 0.0625f;
    const int h = blockIdx.x;
    const int qt = blockIdx.y;
    const int d0 = threadIdx.x * 2;
    if (h >= Hq || qt >= T || d0 >= HD) return;

    const size_t ml_base = ((size_t)h * (size_t)T + (size_t)qt) * (size_t)NUM_SPLITS;
    float gm = -FLT_MAX;
    #pragma unroll
    for (int s = 0; s < NUM_SPLITS; ++s) {
        const float ls = d_split_l[ml_base + (size_t)s];
        if (ls > 0.0f) gm = fmaxf(gm, d_split_m[ml_base + (size_t)s]);
    }
    float gl = 0.0f;
    float go0 = 0.0f;
    float go1 = 0.0f;
    #pragma unroll
    for (int s = 0; s < NUM_SPLITS; ++s) {
        const float ms = d_split_m[ml_base + (size_t)s];
        const float ls = d_split_l[ml_base + (size_t)s];
        if (ms > -1e30f && ls > 0.0f) {
            const float sc = expf(ms - gm);
            gl += ls * sc;
            const float2 ov = *reinterpret_cast<const float2*>(
                d_split_o + (ml_base + (size_t)s) * (size_t)HD + (size_t)d0);
            go0 += ov.x * sc;
            go1 += ov.y * sc;
        }
    }
    const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
    const size_t off = ((size_t)qt * (size_t)Hq + (size_t)h) * (size_t)HD + (size_t)d0;
    const uint32_t gv = *reinterpret_cast<const uint32_t*>(gate + off);
    const float2 gf = mg_bf16x2_u32_to_f32x2(gv);
    const float sig0 = 1.0f / (1.0f + expf(-gf.x));
    const float sig1 = 1.0f / (1.0f + expf(-gf.y));
    const uint32_t packed = mg_pack_bf16x2((go0 * inv_l) * sig0, (go1 * inv_l) * sig1);
    *reinterpret_cast<uint32_t*>(out + off) = packed;
    if (out_half_scaled != nullptr) {
        *reinterpret_cast<__half2*>(out_half_scaled + off) = mg_bf16x2_u32_to_h2(packed, kXScale);
    }
}

template <int NUM_SPLITS>
__global__ void mg_df2_block_attn_gqa4_split_tc_kernel(
    const __nv_bfloat16* __restrict__ q_blk,
    const __nv_bfloat16* __restrict__ k_blk,
    const __nv_bfloat16* __restrict__ v_blk,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    float* __restrict__ part_o,
    float* __restrict__ part_ml,
    const int32_t* __restrict__ d_anchor_pos,
    int blk,
    int cap,
    int window_size,
    int n_heads,
    int n_kv_heads) {
    static_assert(NUM_SPLITS > 0 && (NUM_SPLITS & (NUM_SPLITS - 1)) == 0,
                  "NUM_SPLITS must be a positive power of two");
    constexpr int HD = 128;
    constexpr int HD_PAD = 136; // +8 bf16 (16B aligned) eliminates SMEM bank conflicts
    constexpr int BK = 16;
    constexpr int NW = 4;

    const int kv_h = blockIdx.x;
    const int sp = blockIdx.y;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int group = lane >> 2;
    const int tid_g = lane & 3;
    const int h = kv_h * NW + wid;
    const int apos = *d_anchor_pos;
    const float scale = rsqrtf((float)HD);

    __shared__ __align__(16) __nv_bfloat16 sh_q[NW][16][HD_PAD];
    __shared__ __align__(16) __nv_bfloat16 sh_k[BK][HD_PAD];
    __shared__ __align__(16) __nv_bfloat16 sh_v[BK][HD_PAD];

    for (int idx = lane; idx < 16 * (HD / 8); idx += 32) {
        const int r = idx >> 4;
        const int c8 = (idx & 15) << 3;
        uint4 qv = make_uint4(0u, 0u, 0u, 0u);
        if (r < blk) {
            qv = *reinterpret_cast<const uint4*>(
                q_blk + ((size_t)r * (size_t)n_heads + (size_t)h) * (size_t)HD + (size_t)c8);
        }
        *reinterpret_cast<uint4*>(&sh_q[wid][r][c8]) = qv;
    }
    __syncthreads();

    int c_min = (window_size > 0 && apos + 1 > window_size) ? (apos + 1 - window_size) : 0;
    if (apos > cap && apos - cap > c_min) c_min = apos - cap;
    const int c_end = apos;
    const int first_tile = (c_end > c_min) ? (c_min >> 4) : 0;
    const int last_tile = (c_end > c_min) ? ((c_end + BK - 1) >> 4) : 0;
    const int rem_s = first_tile & (NUM_SPLITS - 1);
    const int start_tile = first_tile + ((sp - rem_s + NUM_SPLITS) & (NUM_SPLITS - 1));

    const int qt0 = group;
    const int qt1 = group + 8;
    int cs0 = (window_size > 0 && apos + qt0 + 1 > window_size) ? (apos + qt0 + 1 - window_size) : 0;
    if (apos > cap && apos - cap > cs0) cs0 = apos - cap;
    int cs1 = (window_size > 0 && apos + qt1 + 1 > window_size) ? (apos + qt1 + 1 - window_size) : 0;
    if (apos > cap && apos - cap > cs1) cs1 = apos - cap;

    const int ld_q_row = ((lane & 8) ? 8 : 0) + (lane & 7);
    const int ld_q_col_off = (lane & 16) ? 8 : 0;
    const int ld_k_row_off = lane & 7;
    const int ld_k_col_off = (lane & 8) ? 8 : 0;
    const int ld_v_row_off = ((lane & 8) ? 8 : 0) + (lane & 7);

    float m0 = -FLT_MAX, m1 = -FLT_MAX;
    float l0 = 0.0f, l1 = 0.0f;
    float o_acc[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o_acc[dt][0] = 0.0f; o_acc[dt][1] = 0.0f; o_acc[dt][2] = 0.0f; o_acc[dt][3] = 0.0f;
    }

    auto process_tile = [&](int kb, int tile_len, bool is_inblock) {
        float s0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float s1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int d0 = 0; d0 < HD; d0 += 16) {
            uint32_t a[4];
            uint32_t bk0[2], bk1[2];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            mg_ldmatrix_x4(a[0], a[1], a[2], a[3], &sh_q[wid][ld_q_row][d0 + ld_q_col_off]);
            mg_ldmatrix_x2(bk0[0], bk0[1], &sh_k[ld_k_row_off][d0 + ld_k_col_off]);
            mg_ldmatrix_x2(bk1[0], bk1[1], &sh_k[8 + ld_k_row_off][d0 + ld_k_col_off]);
#else
            a[0] = *reinterpret_cast<const uint32_t*>(&sh_q[wid][qt0][d0 + tid_g * 2]);
            a[1] = *reinterpret_cast<const uint32_t*>(&sh_q[wid][qt1][d0 + tid_g * 2]);
            a[2] = *reinterpret_cast<const uint32_t*>(&sh_q[wid][qt0][d0 + tid_g * 2 + 8]);
            a[3] = *reinterpret_cast<const uint32_t*>(&sh_q[wid][qt1][d0 + tid_g * 2 + 8]);
            bk0[0] = *reinterpret_cast<const uint32_t*>(&sh_k[group][d0 + tid_g * 2]);
            bk0[1] = *reinterpret_cast<const uint32_t*>(&sh_k[group][d0 + tid_g * 2 + 8]);
            bk1[0] = *reinterpret_cast<const uint32_t*>(&sh_k[group + 8][d0 + tid_g * 2]);
            bk1[1] = *reinterpret_cast<const uint32_t*>(&sh_k[group + 8][d0 + tid_g * 2 + 8]);
#endif
            mg_mma_m16n8k16_bf16(s0, a, bk0, s0);
            mg_mma_m16n8k16_bf16(s1, a, bk1, s1);
        }

        const int j0 = tid_g * 2;
        const int j1 = j0 + 1;
        const int j2 = j0 + 8;
        const int j3 = j0 + 9;
        if (is_inblock) {
            s0[0] = (qt0 < blk && j0 < tile_len) ? (s0[0] * scale) : -FLT_MAX;
            s0[1] = (qt0 < blk && j1 < tile_len) ? (s0[1] * scale) : -FLT_MAX;
            s1[0] = (qt0 < blk && j2 < tile_len) ? (s1[0] * scale) : -FLT_MAX;
            s1[1] = (qt0 < blk && j3 < tile_len) ? (s1[1] * scale) : -FLT_MAX;
            s0[2] = (qt1 < blk && j0 < tile_len) ? (s0[2] * scale) : -FLT_MAX;
            s0[3] = (qt1 < blk && j1 < tile_len) ? (s0[3] * scale) : -FLT_MAX;
            s1[2] = (qt1 < blk && j2 < tile_len) ? (s1[2] * scale) : -FLT_MAX;
            s1[3] = (qt1 < blk && j3 < tile_len) ? (s1[3] * scale) : -FLT_MAX;
        } else {
            const int kc0 = kb + j0, kc1 = kb + j1, kc2 = kb + j2, kc3 = kb + j3;
            s0[0] = (qt0 < blk && j0 < tile_len && kc0 >= cs0) ? (s0[0] * scale) : -FLT_MAX;
            s0[1] = (qt0 < blk && j1 < tile_len && kc1 >= cs0) ? (s0[1] * scale) : -FLT_MAX;
            s1[0] = (qt0 < blk && j2 < tile_len && kc2 >= cs0) ? (s1[0] * scale) : -FLT_MAX;
            s1[1] = (qt0 < blk && j3 < tile_len && kc3 >= cs0) ? (s1[1] * scale) : -FLT_MAX;
            s0[2] = (qt1 < blk && j0 < tile_len && kc0 >= cs1) ? (s0[2] * scale) : -FLT_MAX;
            s0[3] = (qt1 < blk && j1 < tile_len && kc1 >= cs1) ? (s0[3] * scale) : -FLT_MAX;
            s1[2] = (qt1 < blk && j2 < tile_len && kc2 >= cs1) ? (s1[2] * scale) : -FLT_MAX;
            s1[3] = (qt1 < blk && j3 < tile_len && kc3 >= cs1) ? (s1[3] * scale) : -FLT_MAX;
        }

        float rm0 = fmaxf(fmaxf(s0[0], s0[1]), fmaxf(s1[0], s1[1]));
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 1));
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 2));
        float rm1 = fmaxf(fmaxf(s0[2], s0[3]), fmaxf(s1[2], s1[3]));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 1));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 2));

        const float m0_new = fmaxf(m0, rm0);
        const float m1_new = fmaxf(m1, rm1);
        const bool rescale0 = (m0_new != m0);
        const bool rescale1 = (m1_new != m1);
        const float alpha0 = rescale0 ? ((m0_new > -1e30f && m0 > -1e30f) ? expf(m0 - m0_new) : 0.0f) : 1.0f;
        const float alpha1 = rescale1 ? ((m1_new > -1e30f && m1 > -1e30f) ? expf(m1 - m1_new) : 0.0f) : 1.0f;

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
        if (rescale0) {
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                o_acc[dt][0] *= alpha0;
                o_acc[dt][1] *= alpha0;
            }
        }
        if (rescale1) {
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                o_acc[dt][2] *= alpha1;
                o_acc[dt][3] *= alpha1;
            }
        }
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            uint32_t vb[2];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            mg_ldmatrix_x2_trans(vb[0], vb[1], &sh_v[ld_v_row_off][dt * 8]);
#else
            const int d = dt * 8 + group;
            uint16_t v0, v1, v2, v3;
            __builtin_memcpy(&v0, &sh_v[tid_g * 2][d], 2);
            __builtin_memcpy(&v1, &sh_v[tid_g * 2 + 1][d], 2);
            __builtin_memcpy(&v2, &sh_v[tid_g * 2 + 8][d], 2);
            __builtin_memcpy(&v3, &sh_v[tid_g * 2 + 9][d], 2);
            vb[0] = (uint32_t)v0 | ((uint32_t)v1 << 16);
            vb[1] = (uint32_t)v2 | ((uint32_t)v3 << 16);
#endif
            mg_mma_m16n8k16_bf16(o_acc[dt], pa, vb, o_acc[dt]);
        }
    };

    for (int gtile = start_tile; gtile < last_tile; gtile += NUM_SPLITS) {
        const int kb = gtile * BK;
        const int tile_len = (kb + BK <= c_end) ? BK : (c_end - kb);
        #pragma unroll
        for (int step = 0; step < 2; ++step) {
            const int idx = threadIdx.x + step * 128;
            const int tk = idx >> 4;
            const int c8 = (idx & 15) << 3;
            uint4 kv = make_uint4(0u, 0u, 0u, 0u);
            uint4 vv = make_uint4(0u, 0u, 0u, 0u);
            if (tk < tile_len && kb + tk >= c_min) {
                const int slot_k = (kb + tk) % cap;
                const size_t base = ((size_t)slot_k * (size_t)n_kv_heads + (size_t)kv_h) * (size_t)HD + (size_t)c8;
                kv = *reinterpret_cast<const uint4*>(k_cache + base);
                vv = *reinterpret_cast<const uint4*>(v_cache + base);
            }
            *reinterpret_cast<uint4*>(&sh_k[tk][c8]) = kv;
            *reinterpret_cast<uint4*>(&sh_v[tk][c8]) = vv;
        }
        __syncthreads();
        process_tile(kb, tile_len, false);
        __syncthreads();
    }

    if (sp == 0) {
        #pragma unroll
        for (int step = 0; step < 2; ++step) {
            const int idx = threadIdx.x + step * 128;
            const int tk = idx >> 4;
            const int c8 = (idx & 15) << 3;
            uint4 kv = make_uint4(0u, 0u, 0u, 0u);
            uint4 vv = make_uint4(0u, 0u, 0u, 0u);
            if (tk < blk) {
                const size_t base = ((size_t)tk * (size_t)n_kv_heads + (size_t)kv_h) * (size_t)HD + (size_t)c8;
                kv = *reinterpret_cast<const uint4*>(k_blk + base);
                vv = *reinterpret_cast<const uint4*>(v_blk + base);
            }
            *reinterpret_cast<uint4*>(&sh_k[tk][c8]) = kv;
            *reinterpret_cast<uint4*>(&sh_v[tk][c8]) = vv;
        }
        __syncthreads();
        process_tile(0, blk, true);
    }

    // Reuse dead sh_q[wid] (16*136*2 = 4352 B >= 8*128*4 = 4096 B) for coalesced float4 stores to part_o.
    __syncwarp();
    float* o_sh = reinterpret_cast<float*>(&sh_q[wid][0][0]);
    if (qt0 < blk && tid_g == 0) {
        const size_t base = ((size_t)sp * (size_t)blk + (size_t)qt0) * (size_t)n_heads + (size_t)h;
        part_ml[base * 2u] = m0;
        part_ml[base * 2u + 1u] = l0;
    }
    {
        const uint32_t valid0 = __ballot_sync(0xFFFFFFFFu, (tid_g == 0 && qt0 < blk && m0 > -1e30f && l0 > 0.0f));
        if (valid0) {
            if (qt0 < blk && m0 > -1e30f && l0 > 0.0f) {
                float* row_sh = o_sh + (size_t)group * (size_t)HD;
                #pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    const int d0 = dt * 8 + tid_g * 2;
                    *reinterpret_cast<float2*>(row_sh + d0) = make_float2(o_acc[dt][0], o_acc[dt][1]);
                }
            }
            __syncwarp();
            const int n_lo = (blk < 8) ? blk : 8;
            for (int r = 0; r < n_lo; ++r) {
                if ((valid0 >> (r * 4)) & 1u) {
                    const size_t base = ((size_t)sp * (size_t)blk + (size_t)r) * (size_t)n_heads + (size_t)h;
                    float4* dst4 = reinterpret_cast<float4*>(part_o + base * (size_t)HD);
                    const float4* src4 = reinterpret_cast<const float4*>(o_sh + (size_t)r * (size_t)HD);
                    dst4[lane] = src4[lane];
                }
            }
            __syncwarp();
        }
    }
    if (qt1 < blk && tid_g == 0) {
        const size_t base = ((size_t)sp * (size_t)blk + (size_t)qt1) * (size_t)n_heads + (size_t)h;
        part_ml[base * 2u] = m1;
        part_ml[base * 2u + 1u] = l1;
    }
    {
        const uint32_t valid1 = __ballot_sync(0xFFFFFFFFu, (tid_g == 0 && qt1 < blk && m1 > -1e30f && l1 > 0.0f));
        if (valid1) {
            if (qt1 < blk && m1 > -1e30f && l1 > 0.0f) {
                float* row_sh = o_sh + (size_t)group * (size_t)HD;
                #pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    const int d0 = dt * 8 + tid_g * 2;
                    *reinterpret_cast<float2*>(row_sh + d0) = make_float2(o_acc[dt][2], o_acc[dt][3]);
                }
            }
            __syncwarp();
            const int n_hi = (blk > 8) ? (blk - 8) : 0;
            for (int r = 0; r < n_hi; ++r) {
                if ((valid1 >> (r * 4)) & 1u) {
                    const size_t base = ((size_t)sp * (size_t)blk + (size_t)(r + 8)) * (size_t)n_heads + (size_t)h;
                    float4* dst4 = reinterpret_cast<float4*>(part_o + base * (size_t)HD);
                    const float4* src4 = reinterpret_cast<const float4*>(o_sh + (size_t)r * (size_t)HD);
                    dst4[lane] = src4[lane];
                }
            }
        }
    }
}

template <int NUM_SPLITS>
__global__ void mg_df2_block_attn_split_reduce_kernel(
    const float* __restrict__ part_o,
    const float* __restrict__ part_ml,
    __nv_bfloat16* __restrict__ out,
    int blk,
    int n_heads) {
    constexpr int HD = 128;
    const int h = blockIdx.x;
    const int qt = blockIdx.y;
    const int d0 = threadIdx.x * 2;
    if (h >= n_heads || qt >= blk || d0 >= HD) return;

    float gm = -FLT_MAX;
    #pragma unroll
    for (int s = 0; s < NUM_SPLITS; ++s) {
        const size_t base = ((size_t)s * (size_t)blk + (size_t)qt) * (size_t)n_heads + (size_t)h;
        if (part_ml[base * 2u + 1u] > 0.0f) gm = fmaxf(gm, part_ml[base * 2u]);
    }
    float gl = 0.0f, go0 = 0.0f, go1 = 0.0f;
    #pragma unroll
    for (int s = 0; s < NUM_SPLITS; ++s) {
        const size_t base = ((size_t)s * (size_t)blk + (size_t)qt) * (size_t)n_heads + (size_t)h;
        const float ms = part_ml[base * 2u];
        const float ls = part_ml[base * 2u + 1u];
        if (ms > -1e30f && ls > 0.0f) {
            const float sc = expf(ms - gm);
            gl += ls * sc;
            const float2 ov = *reinterpret_cast<const float2*>(part_o + base * (size_t)HD + (size_t)d0);
            go0 += ov.x * sc;
            go1 += ov.y * sc;
        }
    }
    const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
    const size_t off = ((size_t)qt * (size_t)n_heads + (size_t)h) * (size_t)HD + (size_t)d0;
    *reinterpret_cast<uint32_t*>(out + off) = mg_pack_bf16x2(go0 * inv_l, go1 * inv_l);
}

template <bool IS_BATCH>
__global__ __launch_bounds__(128, 2) void mg_attn_gated_gqa16_splitk_tc_kernel(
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
    int num_splits,
    __half* __restrict__ out_half_scaled = nullptr,
    const WaveFitPlan* __restrict__ d_plan = nullptr) {
    constexpr int HD = 128;
    constexpr int HD_PAD = 136;
    constexpr int NWARPS = 4;
    constexpr int BK_W = 16;
    constexpr int BK = NWARPS * BK_W;

    int b = blockIdx.x;
    const int kv_head = blockIdx.y;
    const int split_id = blockIdx.z;
    if (d_plan != nullptr) {
        if (kv_head >= Hkv || split_id >= d_plan->total_splits || Hq != Hkv * 16) return;
        b = d_plan->split_seq[split_id];
        if (b < 0 || b >= rows) return;
    } else {
        if (b >= rows || kv_head >= Hkv || split_id >= num_splits || Hq != Hkv * 16) return;
    }

    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int group = lane >> 2;
    const int tid_g = lane & 3;

    const int pos = IS_BATCH ? d_positions[b] : (d_positions ? *d_positions : start_pos_fallback);
    const __nv_bfloat16* kc = IS_BATCH ? d_k_caches[b] : k_cache;
    const __nv_bfloat16* vc = IS_BATCH ? d_v_caches[b] : v_cache;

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
        const int aligned_chunk = (raw_chunk + BK_W - 1) & ~(BK_W - 1);
        const int chunk = (aligned_chunk > 0) ? aligned_chunk : BK_W;
        k_begin = k_all_start + split_id * chunk;
        k_end = (k_begin + chunk < k_all_end) ? (k_begin + chunk) : k_all_end;
    }

    const bool write_partial = (d_plan != nullptr) || (num_splits > 1);
    if (k_begin >= k_end) {
        if (write_partial) {
            const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const int d4 = lane * 4;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int hi = wid * 4 + k;
                const int h = kv_head * 16 + hi;
                const size_t ml_idx = (d_plan != nullptr)
                                          ? ((size_t)split_id * (size_t)Hq + (size_t)h)
                                          : (((size_t)b * (size_t)Hq + (size_t)h) * (size_t)num_splits + (size_t)split_id);
                *reinterpret_cast<float4*>(partial_o + ml_idx * (size_t)HD + (size_t)d4) = z4;
                if (lane == 0) {
                    partial_m[ml_idx] = -FLT_MAX;
                    partial_l[ml_idx] = 0.0f;
                }
            }
        } else {
            const uint2 z2 = make_uint2(0u, 0u);
            const int d4 = lane * 4;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int hi = wid * 4 + k;
                const int h = kv_head * 16 + hi;
                const size_t q_off = ((size_t)b * (size_t)Hq + (size_t)h) * (size_t)HD + (size_t)d4;
                *reinterpret_cast<uint2*>(out + q_off) = z2;
                if (out_half_scaled) {
                    *reinterpret_cast<uint2*>(out_half_scaled + q_off) = z2;
                }
            }
        }
        return;
    }

    // Total static SMEM: 4,352 B + 34,816 B = 39,168 B (38.25 KiB <= 48 KiB) -> 2 CTAs/SM.
    __shared__ __align__(16) uint16_t sh_q[16][HD_PAD];
    union KvOrMerge {
        struct {
            uint16_t k[BK][HD_PAD];
            uint16_t v[BK][HD_PAD];
        } kv;
        struct {
            float o[NWARPS][16][HD];
            float m[NWARPS][16];
            float l[NWARPS][16];
        } merge;
    };
    static_assert(sizeof(sh_q) + sizeof(KvOrMerge) == 39168u,
                  "mg_attn_gated_gqa16_splitk_tc_kernel SMEM must be 39,168 B (38.25 KiB)");
    __shared__ __align__(16) KvOrMerge u;

    // Load all 16 Q-heads for (b, kv_head) ONCE via coalesced 16B cp.async.cg (256 uint4s / 128 threads = 2/thread).
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int idx = threadIdx.x + i * 128;
        const int hi = idx >> 4;
        const int c8 = (idx & 15) << 3;
        const int h = kv_head * 16 + hi;
        const size_t q_off = ((size_t)b * (size_t)Hq + (size_t)h) * (size_t)HD + (size_t)c8;
        mg_cp_async_cg_16(&sh_q[hi][c8], q + q_off);
    }
    mg_cp_async_commit();
    mg_cp_async_wait_0();
    __syncthreads();

    const float scale = rsqrtf((float)HD);
    const int h0 = group;
    const int h1 = group + 8;
    const int kv_base = wid * BK_W;
    const int load_tk0 = threadIdx.x >> 4;       // 0..7
    const int load_c8 = (threadIdx.x & 15) << 3; // 0, 8, ..., 120
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int ld_q_row = ((lane & 8) ? 8 : 0) + (lane & 7);
    const int ld_q_col_off = (lane & 16) ? 8 : 0;
    const int ld_k_row_off = lane & 7;
    const int ld_k_col_off = (lane & 8) ? 8 : 0;
    const int ld_v_row_off = ((lane & 8) ? 8 : 0) + (lane & 7);
#endif

    float m0 = -FLT_MAX, m1 = -FLT_MAX;
    float l0 = 0.0f, l1 = 0.0f;
    float o_acc[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o_acc[dt][0] = 0.0f;
        o_acc[dt][1] = 0.0f;
        o_acc[dt][2] = 0.0f;
        o_acc[dt][3] = 0.0f;
    }

    for (int kb = k_begin; kb < k_end; kb += BK) {
        const int tile_len = (kb + BK <= k_end) ? BK : (k_end - kb);
        const int base_slot = (kv_cap >= 8) ? ((kb + load_tk0) % kv_cap) : 0;

        // Commit group A: cooperative K[0..63] load via cp.async.cg (8 uint4s/thread)
        {
            int slot = base_slot;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int tk = r * 8 + load_tk0;
                if (tk < tile_len) {
                    const int s_k = (kv_cap >= 8) ? slot : ((kb + tk) % kv_cap);
                    const size_t base = ((size_t)s_k * (size_t)Hkv + (size_t)kv_head) * (size_t)HD + (size_t)load_c8;
                    mg_cp_async_cg_16(&u.kv.k[tk][load_c8], kc + base);
                } else {
                    *reinterpret_cast<uint4*>(&u.kv.k[tk][load_c8]) = make_uint4(0u, 0u, 0u, 0u);
                }
                slot += 8;
                if (slot >= kv_cap) slot -= kv_cap;
            }
        }
        mg_cp_async_commit();

        // Commit group B: cooperative V[0..63] load overlapped with Q@K^T + online softmax
        {
            int slot = base_slot;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int tk = r * 8 + load_tk0;
                if (tk < tile_len) {
                    const int s_k = (kv_cap >= 8) ? slot : ((kb + tk) % kv_cap);
                    const size_t base = ((size_t)s_k * (size_t)Hkv + (size_t)kv_head) * (size_t)HD + (size_t)load_c8;
                    mg_cp_async_cg_16(&u.kv.v[tk][load_c8], vc + base);
                } else {
                    *reinterpret_cast<uint4*>(&u.kv.v[tk][load_c8]) = make_uint4(0u, 0u, 0u, 0u);
                }
                slot += 8;
                if (slot >= kv_cap) slot -= kv_cap;
            }
        }
        mg_cp_async_commit();

        // Wait for K group while V stays in flight
        mg_cp_async_wait<1>();
        __syncthreads();

        const int t_base = kb + kv_base;
        const bool warp_active = (t_base < k_end);
        uint32_t pa[4] = {0u, 0u, 0u, 0u};

        if (warp_active) {
            float s0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float s1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int d0 = 0; d0 < HD; d0 += 16) {
                uint32_t a[4];
                uint32_t bk0[2], bk1[2];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                mg_ldmatrix_x4(a[0], a[1], a[2], a[3], &sh_q[ld_q_row][d0 + ld_q_col_off]);
                mg_ldmatrix_x2(bk0[0], bk0[1], &u.kv.k[kv_base + ld_k_row_off][d0 + ld_k_col_off]);
                mg_ldmatrix_x2(bk1[0], bk1[1], &u.kv.k[kv_base + 8 + ld_k_row_off][d0 + ld_k_col_off]);
#else
                a[0] = *reinterpret_cast<const uint32_t*>(&sh_q[h0][d0 + tid_g * 2]);
                a[1] = *reinterpret_cast<const uint32_t*>(&sh_q[h1][d0 + tid_g * 2]);
                a[2] = *reinterpret_cast<const uint32_t*>(&sh_q[h0][d0 + tid_g * 2 + 8]);
                a[3] = *reinterpret_cast<const uint32_t*>(&sh_q[h1][d0 + tid_g * 2 + 8]);
                bk0[0] = *reinterpret_cast<const uint32_t*>(&u.kv.k[kv_base + group][d0 + tid_g * 2]);
                bk0[1] = *reinterpret_cast<const uint32_t*>(&u.kv.k[kv_base + group][d0 + tid_g * 2 + 8]);
                bk1[0] = *reinterpret_cast<const uint32_t*>(&u.kv.k[kv_base + group + 8][d0 + tid_g * 2]);
                bk1[1] = *reinterpret_cast<const uint32_t*>(&u.kv.k[kv_base + group + 8][d0 + tid_g * 2 + 8]);
#endif
                mg_mma_m16n8k16_bf16(s0, a, bk0, s0);
                mg_mma_m16n8k16_bf16(s1, a, bk1, s1);
            }

            const int kc0 = t_base + tid_g * 2;
            const int kc1 = kc0 + 1;
            const int kc2 = kc0 + 8;
            const int kc3 = kc0 + 9;
            const bool v0 = (kc0 < k_end);
            const bool v1 = (kc1 < k_end);
            const bool v2 = (kc2 < k_end);
            const bool v3 = (kc3 < k_end);
            s0[0] = v0 ? (s0[0] * scale) : -FLT_MAX;
            s0[1] = v1 ? (s0[1] * scale) : -FLT_MAX;
            s1[0] = v2 ? (s1[0] * scale) : -FLT_MAX;
            s1[1] = v3 ? (s1[1] * scale) : -FLT_MAX;
            s0[2] = v0 ? (s0[2] * scale) : -FLT_MAX;
            s0[3] = v1 ? (s0[3] * scale) : -FLT_MAX;
            s1[2] = v2 ? (s1[2] * scale) : -FLT_MAX;
            s1[3] = v3 ? (s1[3] * scale) : -FLT_MAX;

            float rm0 = fmaxf(fmaxf(s0[0], s0[1]), fmaxf(s1[0], s1[1]));
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 1));
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 2));
            float rm1 = fmaxf(fmaxf(s0[2], s0[3]), fmaxf(s1[2], s1[3]));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 1));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 2));

            const float m0_new = fmaxf(m0, rm0);
            const float m1_new = fmaxf(m1, rm1);
            const bool rescale0 = (m0_new != m0);
            const bool rescale1 = (m1_new != m1);
            const float alpha0 = rescale0 ? ((l0 > 0.0f) ? expf(m0 - m0_new) : 0.0f) : 1.0f;
            const float alpha1 = rescale1 ? ((l1 > 0.0f) ? expf(m1 - m1_new) : 0.0f) : 1.0f;

            const float p00 = v0 ? expf(s0[0] - m0_new) : 0.0f;
            const float p01 = v1 ? expf(s0[1] - m0_new) : 0.0f;
            const float p02 = v2 ? expf(s1[0] - m0_new) : 0.0f;
            const float p03 = v3 ? expf(s1[1] - m0_new) : 0.0f;
            const float p10 = v0 ? expf(s0[2] - m1_new) : 0.0f;
            const float p11 = v1 ? expf(s0[3] - m1_new) : 0.0f;
            const float p12 = v2 ? expf(s1[2] - m1_new) : 0.0f;
            const float p13 = v3 ? expf(s1[3] - m1_new) : 0.0f;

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

            pa[0] = mg_pack_bf16x2(p00, p01);
            pa[1] = mg_pack_bf16x2(p10, p11);
            pa[2] = mg_pack_bf16x2(p02, p03);
            pa[3] = mg_pack_bf16x2(p12, p13);

            if (rescale0) {
                #pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    o_acc[dt][0] *= alpha0;
                    o_acc[dt][1] *= alpha0;
                }
            }
            if (rescale1) {
                #pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    o_acc[dt][2] *= alpha1;
                    o_acc[dt][3] *= alpha1;
                }
            }
        }

        // Wait for V group
        mg_cp_async_wait_0();
        __syncthreads();

        if (warp_active) {
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                uint32_t vb[2];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                mg_ldmatrix_x2_trans(vb[0], vb[1], &u.kv.v[kv_base + ld_v_row_off][dt * 8]);
#else
                const int d = dt * 8 + group;
                const uint16_t vv0 = u.kv.v[kv_base + tid_g * 2][d];
                const uint16_t vv1 = u.kv.v[kv_base + tid_g * 2 + 1][d];
                const uint16_t vv2 = u.kv.v[kv_base + tid_g * 2 + 8][d];
                const uint16_t vv3 = u.kv.v[kv_base + tid_g * 2 + 9][d];
                vb[0] = (uint32_t)vv0 | ((uint32_t)vv1 << 16);
                vb[1] = (uint32_t)vv2 | ((uint32_t)vv3 << 16);
#endif
                mg_mma_m16n8k16_bf16(o_acc[dt], pa, vb, o_acc[dt]);
            }
        }
        __syncthreads();
    }

    // End-of-split 4-warp merge reusing u.merge inside the same 34,816 B union!
    // Last K-loop iteration already ended with __syncthreads(), so u.kv is dead.
    if (tid_g == 0) {
        u.merge.m[wid][h0] = m0;
        u.merge.l[wid][h0] = l0;
        u.merge.m[wid][h1] = m1;
        u.merge.l[wid][h1] = l1;
    }
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        const int d0 = dt * 8 + tid_g * 2;
        *reinterpret_cast<float2*>(&u.merge.o[wid][h0][d0]) = make_float2(o_acc[dt][0], o_acc[dt][1]);
        *reinterpret_cast<float2*>(&u.merge.o[wid][h1][d0]) = make_float2(o_acc[dt][2], o_acc[dt][3]);
    }
    __syncthreads();

    // All 128 threads cooperatively reduce across w=0..3 for 16 Q-heads x 128 dims (4 float4/thread, 100% coalesced).
    const int d4 = lane * 4;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int hi = wid * 4 + k;
        const int h = kv_head * 16 + hi;
        float gm = -FLT_MAX;
        #pragma unroll
        for (int w = 0; w < NWARPS; ++w) {
            if (u.merge.l[w][hi] > 0.0f) {
                gm = fmaxf(gm, u.merge.m[w][hi]);
            }
        }
        float gl = 0.0f;
        float4 go = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        #pragma unroll
        for (int w = 0; w < NWARPS; ++w) {
            const float lw = u.merge.l[w][hi];
            if (lw > 0.0f) {
                const float sc = expf(u.merge.m[w][hi] - gm);
                gl += lw * sc;
                const float4 ow = *reinterpret_cast<const float4*>(&u.merge.o[w][hi][d4]);
                go.x = fmaf(ow.x, sc, go.x);
                go.y = fmaf(ow.y, sc, go.y);
                go.z = fmaf(ow.z, sc, go.z);
                go.w = fmaf(ow.w, sc, go.w);
            }
        }
        if (write_partial) {
            const size_t ml_idx = (d_plan != nullptr)
                                      ? ((size_t)split_id * (size_t)Hq + (size_t)h)
                                      : (((size_t)b * (size_t)Hq + (size_t)h) * (size_t)num_splits + (size_t)split_id);
            *reinterpret_cast<float4*>(partial_o + ml_idx * (size_t)HD + (size_t)d4) = go;
            if (lane == 0) {
                partial_m[ml_idx] = gm;
                partial_l[ml_idx] = gl;
            }
        } else {
            const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
            const size_t q_off = ((size_t)b * (size_t)Hq + (size_t)h) * (size_t)HD + (size_t)d4;
            const uint2 gv = *reinterpret_cast<const uint2*>(gate + q_off);
            const float2 gf0 = mg_bf16x2_u32_to_f32x2(gv.x);
            const float2 gf1 = mg_bf16x2_u32_to_f32x2(gv.y);
            const float sg0 = 1.0f / (1.0f + expf(-gf0.x));
            const float sg1 = 1.0f / (1.0f + expf(-gf0.y));
            const float sg2 = 1.0f / (1.0f + expf(-gf1.x));
            const float sg3 = 1.0f / (1.0f + expf(-gf1.y));
            uint2 ov;
            ov.x = mg_pack_bf16x2((go.x * inv_l) * sg0, (go.y * inv_l) * sg1);
            ov.y = mg_pack_bf16x2((go.z * inv_l) * sg2, (go.w * inv_l) * sg3);
            *reinterpret_cast<uint2*>(out + q_off) = ov;
            if (out_half_scaled) {
                constexpr float kXScale = 0.0625f;
                __half2* oh2 = reinterpret_cast<__half2*>(out_half_scaled + q_off);
                oh2[0] = mg_bf16x2_u32_to_h2(ov.x, kXScale);
                oh2[1] = mg_bf16x2_u32_to_h2(ov.y, kXScale);
            }
        }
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
    const MuseGlimmerCudaAttnSplitkScratch* splitk,
    int t1_attn_fast,
    bool prefill_fast,
    const int32_t* d_real_T,
    uint8_t* out_fp4,
    uint8_t* out_sc_swiz,
    int M_pad,
    int M_s_pad,
    int fa2_v2_mode,
    int gate_row_stride,
    float gate_scale,
    int q_row_stride) {
    if (T <= 0) return;
    const bool fuse_nvfp4 = (out_fp4 != nullptr && out_sc_swiz != nullptr &&
                             M_pad >= T && M_s_pad >= M_pad && (M_s_pad & 127) == 0 &&
                             ((Hq * HD) & 63) == 0);
    const bool use_strided_gate = (gate_row_stride > 0 && gate_row_stride != Hq * HD) || (gate_scale != 1.0f);
    const bool use_strided_q = (q_row_stride > 0 && q_row_stride != Hq * HD);
    const bool use_fa2_v2 = (fa2_v2_mode > 0 && T > 384);
    const bool use_fast_or_v2 = prefill_fast || fuse_nvfp4 || use_fa2_v2 || use_strided_gate || use_strided_q;
    if (T >= 32 && HD == 128 && (d_start_pos == nullptr || use_fast_or_v2)) {
        if (use_fa2_v2) {
            launch_mg_init_v3_carveout();
            constexpr size_t kFa2V2SmemBytes = 49152u;
            if (fuse_nvfp4) {
                dim3 grid(Hq, M_s_pad / 64);
                mg_attn_gated_prefill_fa2_v2_kernel<true><<<grid, dim3(128), kFa2V2SmemBytes, stream>>>(
                    q, gate, k_cache, v_cache, out, d_start_pos, start_pos_fallback,
                    d_real_T, T, Hq, Hkv, kv_cap, sliding_window,
                    out_fp4, out_sc_swiz, M_pad, M_s_pad, gate_row_stride, gate_scale, q_row_stride);
            } else {
                dim3 grid(Hq, (T + 63) / 64);
                mg_attn_gated_prefill_fa2_v2_kernel<false><<<grid, dim3(128), kFa2V2SmemBytes, stream>>>(
                    q, gate, k_cache, v_cache, out, d_start_pos, start_pos_fallback,
                    d_real_T, T, Hq, Hkv, kv_cap, sliding_window,
                    nullptr, nullptr, 0, 0, gate_row_stride, gate_scale, q_row_stride);
            }
            return;
        }
        if (prefill_fast || fuse_nvfp4 || use_strided_gate || use_strided_q) {
            if (T <= 384) {
                if (fuse_nvfp4) {
                    dim3 grid(Hq, M_s_pad / 32);
                    mg_attn_gated_prefill_fast_tc_kernel<32, true><<<grid, dim3(64), 0, stream>>>(
                        q, gate, k_cache, v_cache, out, d_start_pos, start_pos_fallback,
                        d_real_T, T, Hq, Hkv, kv_cap, sliding_window,
                        out_fp4, out_sc_swiz, M_pad, M_s_pad, gate_row_stride, gate_scale, q_row_stride);
                } else {
                    dim3 grid(Hq, (T + 31) / 32);
                    mg_attn_gated_prefill_fast_tc_kernel<32, false><<<grid, dim3(64), 0, stream>>>(
                        q, gate, k_cache, v_cache, out, d_start_pos, start_pos_fallback,
                        d_real_T, T, Hq, Hkv, kv_cap, sliding_window,
                        nullptr, nullptr, 0, 0, gate_row_stride, gate_scale, q_row_stride);
                }
            } else {
                launch_mg_init_v3_carveout();
                if (fuse_nvfp4) {
                    dim3 grid(Hq, M_s_pad / 64);
                    mg_attn_gated_prefill_fast_tc_kernel<64, true><<<grid, dim3(128), 0, stream>>>(
                        q, gate, k_cache, v_cache, out, d_start_pos, start_pos_fallback,
                        d_real_T, T, Hq, Hkv, kv_cap, sliding_window,
                        out_fp4, out_sc_swiz, M_pad, M_s_pad, gate_row_stride, gate_scale, q_row_stride);
                } else {
                    dim3 grid(Hq, (T + 63) / 64);
                    mg_attn_gated_prefill_fast_tc_kernel<64, false><<<grid, dim3(128), 0, stream>>>(
                        q, gate, k_cache, v_cache, out, d_start_pos, start_pos_fallback,
                        d_real_T, T, Hq, Hkv, kv_cap, sliding_window,
                        nullptr, nullptr, 0, 0, gate_row_stride, gate_scale, q_row_stride);
                }
            }
            return;
        }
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
        if (t1_attn_fast > 0) {
            const int num_splits = muse_glimmer_gqa_splitk_t1_num_splits(
                Hkv, start_pos_fallback, sliding_window, d_start_pos != nullptr, true, splitk->max_splits, t1_attn_fast);
            const bool use_q16 = muse_glimmer_t1_attn_use_q16(1, Hq, Hkv, HD, kv_cap, t1_attn_fast);
            if (use_q16) {
                dim3 grid(Hq, num_splits, 1);
                mg_attn_gated_gqa_splitk_t1_q16_kernel<<<grid, dim3(32), 0, stream>>>(
                    q, gate, k_cache, v_cache, out,
                    splitk->m, splitk->l, splitk->o,
                    d_start_pos, start_pos_fallback, Hq, Hkv, kv_cap, sliding_window, num_splits);
            } else if (muse_glimmer_t1_attn_use_tc(1, Hq, Hkv, HD, kv_cap, t1_attn_fast)) {
                dim3 grid(1, Hkv, num_splits);
                mg_attn_gated_gqa16_splitk_tc_kernel<false><<<grid, dim3(128), 0, stream>>>(
                    q, gate, k_cache, v_cache, nullptr, nullptr, out,
                    splitk->m, splitk->l, splitk->o,
                    d_start_pos, start_pos_fallback, 1, Hq, Hkv, kv_cap, sliding_window, num_splits);
            } else if (muse_glimmer_t1_attn_use_q2(1, Hq, Hkv, HD, t1_attn_fast)) {
                dim3 grid(Hkv * 2, num_splits, 1);
                mg_attn_gated_gqa_splitk_t1_q2_kernel<<<grid, dim3(128), 0, stream>>>(
                    q, gate, k_cache, v_cache, out,
                    splitk->m, splitk->l, splitk->o,
                    d_start_pos, start_pos_fallback, Hq, Hkv, kv_cap, sliding_window, num_splits);
            } else {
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
            }
            if (num_splits > 1) {
                if (use_q16 && num_splits <= kMgAttnT1FastMaxSplits) {
                    mg_attn_gated_splitk_merge_t1_fast_kernel<<<dim3(Hq, 1), dim3(128), 0, stream>>>(
                        splitk->m, splitk->l, splitk->o, gate, out, Hq, num_splits);
                } else {
                    mg_attn_gated_splitk_merge_kernel<<<dim3(Hq, 1), dim3(128), 0, stream>>>(
                        splitk->m, splitk->l, splitk->o, gate, out, 1, Hq, num_splits);
                }
            }
            return;
        }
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

void launch_mg_attn_gated_verify_splitk_tc(
    const __nv_bfloat16* q,
    const __nv_bfloat16* gate,
    const __nv_bfloat16* k_cache,
    const __nv_bfloat16* v_cache,
    __nv_bfloat16* out,
    const MuseGlimmerCudaAttnSplitkScratch* splitk,
    const int32_t* d_start_pos,
    int start_pos_fallback,
    int T,
    int Hq,
    int Hkv,
    int HD,
    int kv_cap,
    int sliding_window,
    int num_splits,
    cudaStream_t stream,
    bool pipe_kv,
    __half* out_half_scaled) {
    const bool ok = splitk != nullptr && splitk->m != nullptr && splitk->l != nullptr && splitk->o != nullptr &&
                    kv_cap > 0 &&
                    muse_glimmer_verify_splitk_tc_eligible(
                        num_splits, T, Hq, Hkv, HD, splitk->max_rows, splitk->max_Hq, splitk->max_splits);
    if (!ok) {
        launch_mg_attn_gated(
            q, gate, k_cache, v_cache, out, d_start_pos, start_pos_fallback,
            T, Hq, Hkv, HD, kv_cap, sliding_window, stream, splitk);
        if (out_half_scaled != nullptr) {
            launch_mg_bf16_to_scaled_half(out, out_half_scaled, T, Hq * HD, stream);
        }
        return;
    }
    const int q_groups = (Hq / Hkv) / 8;
    auto launch_splits = [&](auto splits_tag) {
        constexpr int S = decltype(splits_tag)::value;
        if (pipe_kv) {
            mg_attn_gated_verify_gqa8_split_tc_kernel<S, true><<<dim3(Hkv, q_groups, S), dim3(256), 0, stream>>>(
                q, k_cache, v_cache, splitk->m, splitk->l, splitk->o,
                d_start_pos, start_pos_fallback, T, Hq, Hkv, kv_cap, sliding_window);
        } else {
            mg_attn_gated_verify_gqa8_split_tc_kernel<S, false><<<dim3(Hkv, q_groups, S), dim3(256), 0, stream>>>(
                q, k_cache, v_cache, splitk->m, splitk->l, splitk->o,
                d_start_pos, start_pos_fallback, T, Hq, Hkv, kv_cap, sliding_window);
        }
        mg_attn_gated_verify_split_reduce_kernel<S><<<dim3(Hq, T), dim3(64), 0, stream>>>(
            gate, splitk->m, splitk->l, splitk->o, out, T, Hq, out_half_scaled);
    };
    switch (num_splits) {
        case 4:  launch_splits(std::integral_constant<int, 4>{});  break;
        case 8:  launch_splits(std::integral_constant<int, 8>{});  break;
        case 16: launch_splits(std::integral_constant<int, 16>{}); break;
        case 32: launch_splits(std::integral_constant<int, 32>{}); break;
        default:
            launch_mg_attn_gated(
                q, gate, k_cache, v_cache, out, d_start_pos, start_pos_fallback,
                T, Hq, Hkv, HD, kv_cap, sliding_window, stream, splitk);
            if (out_half_scaled != nullptr) {
                launch_mg_bf16_to_scaled_half(out, out_half_scaled, T, Hq * HD, stream);
            }
            break;
    }
}

void launch_mg_df2_block_attn_splitk_tc(
    const __nv_bfloat16* q_blk,
    const __nv_bfloat16* k_blk,
    const __nv_bfloat16* v_blk,
    const __nv_bfloat16* k_cache,
    const __nv_bfloat16* v_cache,
    float* part_o,
    float* part_ml,
    __nv_bfloat16* out,
    const int32_t* d_anchor_pos,
    int blk,
    int cap,
    int window_size,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    cudaStream_t stream) {
    constexpr int kDf2Splits = 16;
    if (!muse_glimmer_df2_tc_attn_eligible(blk, 16, n_heads, n_kv_heads, head_dim) ||
        !part_o || !part_ml || !d_anchor_pos || cap <= 0) {
        return;
    }
    mg_df2_block_attn_gqa4_split_tc_kernel<kDf2Splits><<<dim3(n_kv_heads, kDf2Splits), dim3(128), 0, stream>>>(
        q_blk, k_blk, v_blk, k_cache, v_cache, part_o, part_ml, d_anchor_pos,
        blk, cap, window_size, n_heads, n_kv_heads);
    mg_df2_block_attn_split_reduce_kernel<kDf2Splits><<<dim3(n_heads, blk), dim3(64), 0, stream>>>(
        part_o, part_ml, out, blk, n_heads);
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
    const MuseGlimmerCudaAttnSplitkScratch* splitk,
    int batch_attn_fast,
    int sm_count,
    __half* out_half_scaled,
    uint8_t* out_fp4,
    uint8_t* out_sc,
    bool* wrote_fp4_out,
    float fp4_act_pre_scale) {
    if (wrote_fp4_out) *wrote_fp4_out = false;
    if (B <= 0) return;
    const bool has_scratch = (splitk != nullptr && splitk->m != nullptr && splitk->l != nullptr && splitk->o != nullptr &&
                              splitk->max_rows >= B && splitk->max_Hq >= Hq && splitk->max_splits >= 1);
    if (has_scratch && muse_glimmer_use_gqa_splitk_attn(B, Hq, Hkv, HD)) {
        const size_t total_slots = (size_t)splitk->max_rows * (size_t)splitk->max_splits;
        const size_t plan_slots = wavefit_plan_o_slots(Hq, HD);
        if (B >= 2 && B <= kWaveFitMaxBatch && plan_slots > 0 && total_slots > plan_slots + (size_t)B) {
            int eff_sm = sm_count;
            if (eff_sm <= 0) {
                int dev = 0;
                cudaGetDevice(&dev);
                if (cudaDeviceGetAttribute(&eff_sm, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || eff_sm <= 0) {
                    eff_sm = 48;
                }
            }
            const int usable_slots = (int)std::min<size_t>(total_slots - plan_slots, (size_t)kWaveFitMaxTotalSplits);
            const int wave_fill_budget = (sliding_window > 0) ? 2 : 4;
            const int grid_splits = wavefit_split_budget(eff_sm, Hkv, B, usable_slots, wave_fill_budget);
            if (grid_splits > B) {
                WaveFitPlan* d_plan = reinterpret_cast<WaveFitPlan*>(splitk->o);
                float* partial_o = splitk->o + plan_slots * (size_t)Hq * (size_t)HD;
                mg_wavefit_plan_batch_kernel<<<1, 1, 0, stream>>>(
                    d_positions, B, sliding_window, eff_sm, Hkv, usable_slots, wave_fill_budget, d_plan);
                if (batch_attn_fast >= 2 && muse_glimmer_gqa16_splitk_tc_eligible(Hq, Hkv, HD, kv_cap)) {
                    dim3 grid(1, Hkv, grid_splits);
                    mg_attn_gated_gqa16_splitk_tc_kernel<true><<<grid, dim3(128), 0, stream>>>(
                        q, gate, nullptr, nullptr, d_k_caches, d_v_caches, out,
                        splitk->m, splitk->l, partial_o,
                        d_positions, 0, B, Hq, Hkv, kv_cap, sliding_window, grid_splits,
                        nullptr, d_plan);
                } else {
                    const int g = Hq / Hkv;
                    dim3 grid(Hkv, grid_splits, 1);
                    auto launch_gqa = [&](auto hpw_tag) {
                        constexpr int HPW = decltype(hpw_tag)::value;
                        mg_attn_gated_gqa_splitk_kernel<HPW, true><<<grid, dim3(128), 0, stream>>>(
                            q, gate, nullptr, nullptr, d_k_caches, d_v_caches, out,
                            splitk->m, splitk->l, partial_o,
                            d_positions, 0, B, Hq, Hkv, kv_cap, sliding_window, grid_splits,
                            nullptr, d_plan);
                    };
                    if (g == 16) {
                        launch_gqa(std::integral_constant<int, 4>{});
                    } else if (g == 8) {
                        launch_gqa(std::integral_constant<int, 2>{});
                    } else {
                        launch_gqa(std::integral_constant<int, 1>{});
                    }
                }
                const bool fuse_merge_fp4 = (out_fp4 != nullptr && out_sc != nullptr && HD == 128);
                mg_attn_gated_splitk_merge_kernel<<<dim3(Hq, B), dim3(128), 0, stream>>>(
                    splitk->m, splitk->l, partial_o, gate,
                    fuse_merge_fp4 ? nullptr : out,
                    B, Hq, grid_splits, out_half_scaled,
                    fuse_merge_fp4 ? out_fp4 : nullptr,
                    fuse_merge_fp4 ? out_sc : nullptr,
                    fp4_act_pre_scale, d_plan);
                if (wrote_fp4_out && fuse_merge_fp4) *wrote_fp4_out = true;
                return;
            }
        }
        const int num_splits = muse_glimmer_gqa_splitk_num_splits(
            B, Hkv, 0, sliding_window, true, true, splitk->max_splits, batch_attn_fast > 0, sm_count);
        if (batch_attn_fast >= 2 && muse_glimmer_gqa16_splitk_tc_eligible(Hq, Hkv, HD, kv_cap)) {
            dim3 grid(B, Hkv, num_splits);
            mg_attn_gated_gqa16_splitk_tc_kernel<true><<<grid, dim3(128), 0, stream>>>(
                q, gate, nullptr, nullptr, d_k_caches, d_v_caches, out,
                splitk->m, splitk->l, splitk->o,
                d_positions, 0, B, Hq, Hkv, kv_cap, sliding_window, num_splits,
                (num_splits == 1) ? out_half_scaled : nullptr);
        } else {
            const int g = Hq / Hkv;
            dim3 grid(Hkv, num_splits, B);
            auto launch_gqa = [&](auto hpw_tag) {
                constexpr int HPW = decltype(hpw_tag)::value;
                mg_attn_gated_gqa_splitk_kernel<HPW, true><<<grid, dim3(128), 0, stream>>>(
                    q, gate, nullptr, nullptr, d_k_caches, d_v_caches, out,
                    splitk->m, splitk->l, splitk->o,
                    d_positions, 0, B, Hq, Hkv, kv_cap, sliding_window, num_splits,
                    (num_splits == 1) ? out_half_scaled : nullptr);
            };
            if (g == 16) {
                launch_gqa(std::integral_constant<int, 4>{});
            } else if (g == 8) {
                launch_gqa(std::integral_constant<int, 2>{});
            } else {
                launch_gqa(std::integral_constant<int, 1>{});
            }
        }
        if (num_splits > 1) {
            const bool fuse_merge_fp4 = (out_fp4 != nullptr && out_sc != nullptr && HD == 128);
            mg_attn_gated_splitk_merge_kernel<<<dim3(Hq, B), dim3(128), 0, stream>>>(
                splitk->m, splitk->l, splitk->o, gate,
                fuse_merge_fp4 ? nullptr : out,
                B, Hq, num_splits, out_half_scaled,
                fuse_merge_fp4 ? out_fp4 : nullptr,
                fuse_merge_fp4 ? out_sc : nullptr,
                fp4_act_pre_scale);
            if (wrote_fp4_out && fuse_merge_fp4) *wrote_fp4_out = true;
        }
        return;
    }
    const int nwarps = 4;
    const size_t shmem = ((size_t)HD + (size_t)nwarps * 2u + (size_t)nwarps * (size_t)HD) * sizeof(float);
    dim3 grid(Hq, B);
    mg_attn_gated_batch_kernel<<<grid, dim3(nwarps * 32), shmem, stream>>>(
        q, gate, d_k_caches, d_v_caches, out, d_positions,
        B, Hq, Hkv, HD, kv_cap, sliding_window);
    if (out_half_scaled) {
        launch_mg_bf16_to_scaled_half(out, out_half_scaled, B, Hq * HD, stream);
    }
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
    cudaStream_t stream,
    int pipe_mode,
    int t1_gemv_fast,
    int sm_count,
    const __half* x_half_scaled,
    bool coal256_v2,
    bool coal256_v3) {
    if (M <= 0 || V <= 0 || K <= 0) return;
    if (M == 1 && K <= 20480 && (K & 31) == 0) {
        if (t1_gemv_fast > 0) {
            const auto plan = muse_glimmer_t1_gemv_plan(MuseGlimmerT1GemvOp::LmHeadSoftcap, V, K, sm_count);
            const int threads = plan.warps_per_block * 32;
            const int rows_per_block = plan.warps_per_block * 4;
            dim3 grid((V + rows_per_block - 1) / rows_per_block);
            const size_t shmem = (size_t)K * sizeof(__half);
            mg_nvfp4_lm_head_softcap_t1_nr2_kernel<<<grid, dim3(threads), shmem, stream>>>(
                x, w_fp4, w_sc, global_scale, output_multiplier, softcap, logits_out, V, K);
            return;
        }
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
        if (coal256_v3 && x_half_scaled != nullptr) {
            launch_mg_init_v3_carveout();
            constexpr int BN_WARPS = 6;
            constexpr int BN = BN_WARPS * 16;
            dim3 grid((V + BN - 1) / BN, (M + BM - 1) / BM);
            mg_nvfp4_lm_head_softcap_tc_coal256_v3_kernel<BN_WARPS><<<grid, dim3(BN_WARPS * 32), 0, stream>>>(
                x_half_scaled, w_fp4, w_sc, global_scale, output_multiplier, softcap, logits_out, M, V, K);
            return;
        }
        constexpr int BN_WARPS = 6;
        constexpr int BN = BN_WARPS * 8;
        dim3 grid((V + BN - 1) / BN, (M + BM - 1) / BM);
        if (coal256_v2 && x_half_scaled != nullptr) {
            mg_nvfp4_lm_head_softcap_tc_coal256_v2_kernel<BN_WARPS><<<grid, dim3(BN_WARPS * 32), 0, stream>>>(
                x_half_scaled, w_fp4, w_sc, global_scale, output_multiplier, softcap, logits_out, M, V, K);
        } else if (pipe_mode > 0) {
            mg_nvfp4_lm_head_softcap_tc_coal256_pipe_kernel<BN_WARPS><<<grid, dim3(BN_WARPS * 32), 0, stream>>>(
                x, w_fp4, w_sc, global_scale, output_multiplier, softcap, logits_out, M, V, K);
        } else {
            mg_nvfp4_lm_head_softcap_tc_coal256_kernel<BN_WARPS><<<grid, dim3(BN_WARPS * 32), 0, stream>>>(
                x, w_fp4, w_sc, global_scale, output_multiplier, softcap, logits_out, M, V, K);
        }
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
                logits_out + (size_t)m * (size_t)V, cur, V, K, stream, pipe_mode, t1_gemv_fast, sm_count);
        }
    }
}

void launch_mg_nvfp4_lm_head_argmax(
    const __nv_bfloat16* x_bf16,
    const __half* x_half_scaled,
    const uint8_t* w_fp4,
    const uint8_t* w_sc,
    float* d_part_v,
    int32_t* d_part_i,
    int32_t* d_out_ids,
    int M,
    int V,
    int K,
    cudaStream_t stream,
    bool coal256_v3) {
    if (M <= 0 || M > 16 || V <= 0 || K <= 0 || (K & 255) != 0 ||
        !d_part_v || !d_part_i || !d_out_ids) {
        return;
    }
    if (coal256_v3 && x_half_scaled != nullptr) {
        launch_mg_init_v3_carveout();
        constexpr int BN_WARPS = 6;
        constexpr int BN = BN_WARPS * 16;
        const int num_blocks_v = (V + BN - 1) / BN;
        mg_nvfp4_lm_head_argmax_stage1_v3_kernel<BN_WARPS><<<dim3(num_blocks_v), dim3(BN_WARPS * 32), 0, stream>>>(
            x_half_scaled, w_fp4, w_sc, d_part_v, d_part_i, M, V, K);
        mg_nvfp4_lm_head_argmax_stage2_kernel<<<dim3(M), dim3(256), 0, stream>>>(
            d_part_v, d_part_i, d_out_ids, M, num_blocks_v, V);
        return;
    }
    constexpr int BN_WARPS = 6;
    constexpr int BN = BN_WARPS * 8;
    const int num_blocks_v = (V + BN - 1) / BN;
    if (x_half_scaled != nullptr) {
        mg_nvfp4_lm_head_argmax_stage1_kernel<BN_WARPS, true><<<dim3(num_blocks_v), dim3(BN_WARPS * 32), 0, stream>>>(
            nullptr, x_half_scaled, w_fp4, w_sc, d_part_v, d_part_i, M, V, K);
    } else {
        mg_nvfp4_lm_head_argmax_stage1_kernel<BN_WARPS, false><<<dim3(num_blocks_v), dim3(BN_WARPS * 32), 0, stream>>>(
            x_bf16, nullptr, w_fp4, w_sc, d_part_v, d_part_i, M, V, K);
    }
    mg_nvfp4_lm_head_argmax_stage2_kernel<<<dim3(M), dim3(256), 0, stream>>>(
        d_part_v, d_part_i, d_out_ids, M, num_blocks_v, V);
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
    float* splitk_buf,
    int pipe_mode,
    size_t splitk_buf_floats,
    const __half* x_half_scaled,
    bool coal256_v2,
    int max_split_k,
    bool coal256_v3,
    int* out_unreduced_sk) {
    if (out_unreduced_sk) *out_unreduced_sk = 0;
    if (M <= 0 || N <= 0 || K <= 0) return;
    if ((K & 127) != 0) {
        launch_mg_nvfp4_gemv(x, w_fp4, w_sc, global_scale, y, M, N, K, stream);
        return;
    }
    if (M <= 16) {
        if ((K & 255) == 0) {
            const size_t mn_sz = (size_t)M * (size_t)N;
            if (coal256_v3 && x_half_scaled != nullptr) {
                launch_mg_init_v3_carveout();
                constexpr int BN_WARPS = 4;
                constexpr int BN = BN_WARPS * 16;
                auto run_v3 = [&](auto sk_tag) {
                    constexpr int SK = decltype(sk_tag)::value;
                    dim3 grid((N + BN - 1) / BN, SK);
                    mg_nvfp4_bf16_tc_gemm_coal256_v3_kernel<BN_WARPS, SK><<<grid, dim3(BN_WARPS * 32), 0, stream>>>(
                        x_half_scaled, w_fp4, w_sc, global_scale, y, (SK > 1) ? splitk_buf : nullptr, M, N, K);
                    if constexpr (SK > 1) {
                        if (out_unreduced_sk != nullptr) {
                            *out_unreduced_sk = SK;
                        } else {
                            const int mn = M * N;
                            const int pairs = (mn + 1) >> 1;
                            mg_nvfp4_tc_splitk_reduce_kernel<SK><<<(pairs + 255) / 256, 256, 0, stream>>>(
                                splitk_buf, y, global_scale * 16.0f, mn);
                        }
                    }
                };
                const bool can_sk4 = (max_split_k >= 4 && splitk_buf != nullptr && K >= 4096 &&
                                      splitk_buf_floats >= 4u * mn_sz);
                const bool can_sk3 = (!can_sk4 && max_split_k >= 3 && splitk_buf != nullptr && K >= 4096 &&
                                      splitk_buf_floats >= 3u * mn_sz);
                const bool can_sk2 = (!can_sk4 && !can_sk3 && max_split_k >= 2 && splitk_buf != nullptr && K >= 4096 &&
                                      ((splitk_buf_floats == 0 && N <= 8192) || splitk_buf_floats >= 2u * mn_sz));
                if (can_sk4) {
                    run_v3(std::integral_constant<int, 4>{});
                } else if (can_sk3) {
                    run_v3(std::integral_constant<int, 3>{});
                } else if (can_sk2) {
                    run_v3(std::integral_constant<int, 2>{});
                } else {
                    run_v3(std::integral_constant<int, 1>{});
                }
                return;
            }
            constexpr int BN_WARPS = 6;
            constexpr int BN = BN_WARPS * 8;
            if (coal256_v2 && x_half_scaled != nullptr) {
                const bool can_sk4 = (max_split_k >= 4 && splitk_buf != nullptr && K >= 4096 &&
                                      splitk_buf_floats >= 4u * mn_sz);
                if (can_sk4) {
                    constexpr int SK = 4;
                    dim3 grid((N + BN - 1) / BN, SK);
                    mg_nvfp4_bf16_tc_gemm_coal256_v2_kernel<BN_WARPS, SK><<<grid, dim3(BN_WARPS * 32), 0, stream>>>(
                        x_half_scaled, w_fp4, w_sc, global_scale, y, splitk_buf, M, N, K);
                    const int mn = M * N;
                    const int pairs = (mn + 1) >> 1;
                    mg_nvfp4_tc_splitk_reduce_kernel<SK><<<(pairs + 255) / 256, 256, 0, stream>>>(
                        splitk_buf, y, global_scale * 16.0f, mn);
                    return;
                }
                const bool can_sk2 = (max_split_k >= 2 && splitk_buf != nullptr && K >= 4096 &&
                                      ((splitk_buf_floats == 0 && N <= 8192) || splitk_buf_floats >= 2u * mn_sz));
                if (can_sk2) {
                    constexpr int SK = 2;
                    dim3 grid((N + BN - 1) / BN, SK);
                    mg_nvfp4_bf16_tc_gemm_coal256_v2_kernel<BN_WARPS, SK><<<grid, dim3(BN_WARPS * 32), 0, stream>>>(
                        x_half_scaled, w_fp4, w_sc, global_scale, y, splitk_buf, M, N, K);
                    const int mn = M * N;
                    const int pairs = (mn + 1) >> 1;
                    mg_nvfp4_tc_splitk_reduce_kernel<SK><<<(pairs + 255) / 256, 256, 0, stream>>>(
                        splitk_buf, y, global_scale * 16.0f, mn);
                    return;
                }
                dim3 grid((N + BN - 1) / BN, 1);
                mg_nvfp4_bf16_tc_gemm_coal256_v2_kernel<BN_WARPS, 1><<<grid, dim3(BN_WARPS * 32), 0, stream>>>(
                    x_half_scaled, w_fp4, w_sc, global_scale, y, nullptr, M, N, K);
                return;
            }
            if (splitk_buf && N <= 8192 && K >= 4096 &&
                (splitk_buf_floats == 0 || splitk_buf_floats >= 2u * mn_sz)) {
                constexpr int SK = 2;
                dim3 grid((N + BN - 1) / BN, SK);
                if (pipe_mode > 0) {
                    mg_nvfp4_bf16_tc_gemm_coal256_pipe_kernel<BN_WARPS, SK><<<grid, dim3(BN_WARPS * 32), 0, stream>>>(
                        x, w_fp4, w_sc, global_scale, y, splitk_buf, M, N, K);
                } else {
                    mg_nvfp4_bf16_tc_gemm_coal256_kernel<BN_WARPS, SK><<<grid, dim3(BN_WARPS * 32), 0, stream>>>(
                        x, w_fp4, w_sc, global_scale, y, splitk_buf, M, N, K);
                }
                const int mn = M * N;
                const int pairs = (mn + 1) >> 1;
                mg_nvfp4_tc_splitk_reduce_kernel<SK><<<(pairs + 255) / 256, 256, 0, stream>>>(
                    splitk_buf, y, global_scale * 16.0f, mn);
                return;
            }
            dim3 grid((N + BN - 1) / BN, 1);
            if (pipe_mode > 0) {
                mg_nvfp4_bf16_tc_gemm_coal256_pipe_kernel<BN_WARPS, 1><<<grid, dim3(BN_WARPS * 32), 0, stream>>>(
                    x, w_fp4, w_sc, global_scale, y, nullptr, M, N, K);
            } else {
                mg_nvfp4_bf16_tc_gemm_coal256_kernel<BN_WARPS, 1><<<grid, dim3(BN_WARPS * 32), 0, stream>>>(
                    x, w_fp4, w_sc, global_scale, y, nullptr, M, N, K);
            }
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

void launch_mg_argmax_f32_t1_par(
    const float* logits,
    int V,
    float* d_part_v,
    int32_t* d_part_i,
    int32_t* d_out_ids,
    cudaStream_t stream) {
    if (V <= 0) return;
    if (!d_part_v || !d_part_i) {
        launch_mg_argmax_f32(logits, 1, V, d_out_ids, stream);
        return;
    }
    mg_argmax_f32_t1_stage1_kernel<kMgT1ArgmaxSplits><<<dim3(kMgT1ArgmaxSplits), dim3(256), 0, stream>>>(
        logits, V, d_part_v, d_part_i);
    mg_argmax_f32_t1_stage2_kernel<kMgT1ArgmaxSplits><<<dim3(1), dim3(kMgT1ArgmaxSplits), 0, stream>>>(
        d_part_v, d_part_i, d_out_ids);
}

void launch_mg_argmax_f32_batch_par(
    const float* logits,
    int B,
    int V,
    float* d_part_v,
    int32_t* d_part_i,
    int32_t* d_out_ids,
    cudaStream_t stream) {
    constexpr int kSplits = 12;
    if (B <= 0 || V <= 0) return;
    if (!d_part_v || !d_part_i || V < 4096) {
        launch_mg_argmax_f32(logits, B, V, d_out_ids, stream);
        return;
    }
    mg_argmax_f32_batch_stage1_kernel<kSplits><<<dim3(kSplits, (unsigned)B), 256, 0, stream>>>(
        logits, B, V, d_part_v, d_part_i);
    mg_argmax_f32_batch_stage2_kernel<kSplits><<<dim3((unsigned)B), 32, 0, stream>>>(
        d_part_v, d_part_i, B, V, d_out_ids);
}

namespace {

template <typename LogitT, int NUM_SPLITS>
__global__ void mg_topk16_splitv_stage1_kernel(
    const LogitT* __restrict__ logits,
    float* __restrict__ d_part_v,
    int32_t* __restrict__ d_part_i,
    int M,
    int V,
    int ld_v) {
    const int sp = blockIdx.x;
    const int m = blockIdx.y;
    const int tid = threadIdx.x;
    if (m >= M || sp >= NUM_SPLITS) return;

    const int chunk = (((V + NUM_SPLITS - 1) / NUM_SPLITS) + 7) & ~7;
    const int v_beg = sp * chunk;
    const int v_end = (v_beg + chunk < V) ? (v_beg + chunk) : V;
    const size_t out_base = ((size_t)m * (size_t)NUM_SPLITS + (size_t)sp) * 16u;
    if (v_beg >= V) {
        if (tid < 16) {
            d_part_v[out_base + (size_t)tid] = -FLT_MAX;
            d_part_i[out_base + (size_t)tid] = INT32_MAX;
        }
        return;
    }

    float tv[16];
    int32_t ti[16];
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        tv[k] = -FLT_MAX;
        ti[k] = INT32_MAX;
    }

    auto insert_cand = [&](float v, int32_t idx) {
        if (v > tv[15] || (v == tv[15] && idx < ti[15])) {
            tv[15] = v;
            ti[15] = idx;
            #pragma unroll
            for (int k = 15; k > 0; --k) {
                if (tv[k] > tv[k - 1] || (tv[k] == tv[k - 1] && ti[k] < ti[k - 1])) {
                    const float sv = tv[k - 1];
                    tv[k - 1] = tv[k];
                    tv[k] = sv;
                    const int32_t si = ti[k - 1];
                    ti[k - 1] = ti[k];
                    ti[k] = si;
                }
            }
        }
    };

    const LogitT* row = logits + (size_t)m * (size_t)ld_v;
    if constexpr (sizeof(LogitT) == 4) {
        const bool aligned4 = ((reinterpret_cast<uintptr_t>(row) & 15u) == 0u) && ((v_beg & 3) == 0);
        if (aligned4) {
            const int i_end4 = v_beg + (((v_end - v_beg) >> 2) << 2);
            for (int i = v_beg + tid * 4; i < i_end4; i += 256 * 4) {
                const float4 fv = *reinterpret_cast<const float4*>(row + i);
                insert_cand(fv.x, i);
                insert_cand(fv.y, i + 1);
                insert_cand(fv.z, i + 2);
                insert_cand(fv.w, i + 3);
            }
            for (int i = i_end4 + tid; i < v_end; i += 256) {
                insert_cand(row[i], i);
            }
        } else {
            for (int i = v_beg + tid; i < v_end; i += 256) {
                insert_cand(row[i], i);
            }
        }
    } else {
        const bool aligned8 = ((reinterpret_cast<uintptr_t>(row) & 15u) == 0u) && ((v_beg & 7) == 0);
        if (aligned8) {
            const int i_end8 = v_beg + (((v_end - v_beg) >> 3) << 3);
            for (int i = v_beg + tid * 8; i < i_end8; i += 256 * 8) {
                const uint4 qv = *reinterpret_cast<const uint4*>(row + i);
                const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&qv);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 f = __bfloat1622float2(p[j]);
                    insert_cand(f.x, i + 2 * j);
                    insert_cand(f.y, i + 2 * j + 1);
                }
            }
            for (int i = i_end8 + tid; i < v_end; i += 256) {
                insert_cand(__bfloat162float(row[i]), i);
            }
        } else {
            for (int i = v_beg + tid; i < v_end; i += 256) {
                insert_cand(__bfloat162float(row[i]), i);
            }
        }
    }

    __shared__ float sm_v[8];
    __shared__ int32_t sm_i[8];
    __shared__ float sm_bv;
    __shared__ int32_t sm_bi;
    const int lane = tid & 31;
    const int wid = tid >> 5;

    for (int k = 0; k < 16; ++k) {
        float bv = tv[0];
        int32_t bi = ti[0];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            sm_v[wid] = bv;
            sm_i[wid] = bi;
        }
        __syncthreads();
        if (wid == 0) {
            bv = (lane < 8) ? sm_v[lane] : -FLT_MAX;
            bi = (lane < 8) ? sm_i[lane] : INT32_MAX;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
                const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            if (lane == 0) {
                sm_bv = bv;
                sm_bi = bi;
            }
        }
        __syncthreads();
        const float win_v = sm_bv;
        const int32_t win_i = sm_bi;
        if (tid == 0) {
            d_part_v[out_base + (size_t)k] = win_v;
            d_part_i[out_base + (size_t)k] = win_i;
        }
        if (ti[0] == win_i) {
            #pragma unroll
            for (int j = 0; j < 15; ++j) {
                tv[j] = tv[j + 1];
                ti[j] = ti[j + 1];
            }
            tv[15] = -FLT_MAX;
            ti[15] = INT32_MAX;
        }
    }
}

template <int NUM_SPLITS>
__global__ void mg_topk16_splitv_stage2_kernel(
    const float* __restrict__ d_part_v,
    const int32_t* __restrict__ d_part_i,
    float* __restrict__ top_vals,
    int32_t* __restrict__ top_ids,
    const int32_t* __restrict__ draft_to_target,
    int M,
    int V) {
    constexpr int kCand = NUM_SPLITS * 16;
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    if (m >= M) return;

    const size_t in_base = (size_t)m * (size_t)kCand;
    float cv = (tid < kCand) ? d_part_v[in_base + (size_t)tid] : -FLT_MAX;
    int32_t ci = (tid < kCand) ? d_part_i[in_base + (size_t)tid] : INT32_MAX;

    __shared__ float sm_v[8];
    __shared__ int32_t sm_i[8];
    __shared__ float sm_bv;
    __shared__ int32_t sm_bi;
    const int lane = tid & 31;
    const int wid = tid >> 5;

    for (int k = 0; k < 16; ++k) {
        float bv = cv;
        int32_t bi = ci;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            sm_v[wid] = bv;
            sm_i[wid] = bi;
        }
        __syncthreads();
        if (wid == 0) {
            bv = (lane < 8) ? sm_v[lane] : -FLT_MAX;
            bi = (lane < 8) ? sm_i[lane] : INT32_MAX;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
                const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            if (lane == 0) {
                sm_bv = bv;
                sm_bi = bi;
            }
        }
        __syncthreads();
        const float win_v = sm_bv;
        const int32_t win_i = sm_bi;
        if (tid == 0) {
            if (win_i < V && win_i >= 0) {
                top_vals[(size_t)m * 16u + (size_t)k] = win_v;
                top_ids[(size_t)m * 16u + (size_t)k] = draft_to_target ? draft_to_target[win_i] : win_i;
            } else {
                top_vals[(size_t)m * 16u + (size_t)k] = -1e30f;
                top_ids[(size_t)m * 16u + (size_t)k] = draft_to_target ? draft_to_target[0] : 0;
            }
        }
        if (ci == win_i) {
            cv = -FLT_MAX;
            ci = INT32_MAX;
        }
    }
}

} // namespace

void launch_mg_topk16_splitv_f32(
    const float* logits,
    float* top_vals,
    int32_t* top_ids,
    const int32_t* draft_to_target,
    float* d_part_v,
    int32_t* d_part_i,
    int M,
    int V,
    cudaStream_t stream,
    int ld_v) {
    constexpr int kSplits = 12;
    const int eff_ld_v = (ld_v > 0) ? ld_v : V;
    if (M <= 0 || V <= 0 || eff_ld_v < V || !d_part_v || !d_part_i) return;
    mg_topk16_splitv_stage1_kernel<float, kSplits><<<dim3(kSplits, (unsigned)M), 256, 0, stream>>>(
        logits, d_part_v, d_part_i, M, V, eff_ld_v);
    mg_topk16_splitv_stage2_kernel<kSplits><<<dim3((unsigned)M), 256, 0, stream>>>(
        d_part_v, d_part_i, top_vals, top_ids, draft_to_target, M, V);
}

void launch_mg_sample_f32_batch(
    const float* logits,
    int B,
    int V,
    const MgSampleRowParams* d_params,
    const int32_t* d_dry_toks,
    const float* d_dry_vals,
    int32_t* d_out_ids,
    cudaStream_t stream,
    bool radix,
    const MgSampleSplitvScratch* splitv) {
    if (B <= 0 || V <= 0) return;
    if (radix) {
        if (splitv != nullptr && splitv->cand_v != nullptr && splitv->cand_i != nullptr &&
            splitv->meta != nullptr && B <= splitv->max_B && V >= 4096) {
            mg_sample_radix_splitv_stage1_kernel<<<dim3(MgSampleSplitvScratch::kSplits, B), dim3(128), 0, stream>>>(
                logits, B, V, d_params, d_dry_toks, d_dry_vals,
                splitv->cand_v, splitv->cand_i, splitv->meta);
            mg_sample_radix_splitv_stage2_kernel<<<dim3(B), dim3(1024), 0, stream>>>(
                logits, B, V, d_params, d_dry_toks, d_dry_vals,
                splitv->cand_v, splitv->cand_i, splitv->meta, d_out_ids);
            return;
        }
        mg_sample_radix_batch_kernel<<<dim3(B), dim3(1024), 0, stream>>>(
            logits, B, V, d_params, d_dry_toks, d_dry_vals, d_out_ids);
        return;
    }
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
    int K,
    const int32_t* __restrict__ d_real_M) {
    const int real_M = d_real_M ? *d_real_M : M;
    const int K_s = K >> 4;
    const int m = blockIdx.y;
    const int blk = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M_s_pad || blk >= K_s) return;

    if (m >= real_M) {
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
    int I,
    const int32_t* __restrict__ d_real_M) {
    const int real_M = d_real_M ? *d_real_M : M;
    const int K_s = I >> 4;
    const int m = blockIdx.y;
    const int blk = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M_s_pad || blk >= K_s) return;

    if (m >= real_M) {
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

template <int SPLIT_K>
__global__ void mg_gate_up_splitk_swiglu_quant_nvfp4_swiz_kernel(
    const float* __restrict__ splitk_buf,
    float gsg_s,
    float gsu_s,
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

    const size_t mn_sz = (size_t)M * (size_t)I;
    const size_t base_off = (size_t)m * (size_t)I + (size_t)blk * 16u;
    float vals[16];
    float bmax = 0.0f;
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        float4 g4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 u4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        #pragma unroll
        for (int s = 0; s < SPLIT_K; ++s) {
            const float4 gv = *reinterpret_cast<const float4*>(
                splitk_buf + (size_t)(2 * s + 0) * mn_sz + base_off + (size_t)(q * 4));
            const float4 uv = *reinterpret_cast<const float4*>(
                splitk_buf + (size_t)(2 * s + 1) * mn_sz + base_off + (size_t)(q * 4));
            g4.x += gv.x; g4.y += gv.y; g4.z += gv.z; g4.w += gv.w;
            u4.x += uv.x; u4.y += uv.y; u4.z += uv.z; u4.w += uv.w;
        }
        const float gs0 = g4.x * gsg_s;
        const float gs1 = g4.y * gsg_s;
        const float gs2 = g4.z * gsg_s;
        const float gs3 = g4.w * gsg_s;
        const float y0 = (gs0 / (1.0f + expf(-gs0))) * (u4.x * gsu_s);
        const float y1 = (gs1 / (1.0f + expf(-gs1))) * (u4.y * gsu_s);
        const float y2 = (gs2 / (1.0f + expf(-gs2))) * (u4.z * gsu_s);
        const float y3 = (gs3 / (1.0f + expf(-gs3))) * (u4.w * gsu_s);
        const float2 f0 = __bfloat1622float2(__floats2bfloat162_rn(y0, y1));
        const float2 f1 = __bfloat1622float2(__floats2bfloat162_rn(y2, y3));
        vals[4 * q + 0] = f0.x;
        vals[4 * q + 1] = f0.y;
        vals[4 * q + 2] = f1.x;
        vals[4 * q + 3] = f1.y;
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
    uint8_t* dst_u8 = out_fp4 + (size_t)m * (size_t)(I >> 1) + (size_t)blk * 8u;
    *reinterpret_cast<uint2*>(dst_u8) = make_uint2(w0, w1);
}

// L1 fast coalesced BF16 -> NVFP4 + swizzled scales (128x4 tile CTA, 0 SMEM, 0 __syncthreads):
// Each 128-thread CTA covers 128 rows x 4 scale blocks (64 BF16 cols) = ONE 512B swizzle tile.
// Adjacent lanes write contiguous uint4 (16B) chunks into out_sc_swiz (1.0x write amp vs 8x!)
// and use k_mg_e4m3_inv_lut[s_u8] (0-ULP bit-exact vs 1.0f / mg_e4m3(s_u8)).
__global__ void mg_quant_bf16_to_nvfp4_swiz_coalesced_kernel(
    const __nv_bfloat16* __restrict__ x,
    uint8_t* __restrict__ out_fp4,
    uint8_t* __restrict__ out_sc_swiz,
    int M,
    int M_pad,
    int M_s_pad,
    int K,
    const int32_t* __restrict__ d_real_M) {
    const int real_M = d_real_M ? *d_real_M : M;
    const int K_s = K >> 4;
    const int tm = blockIdx.y;
    const int tk = blockIdx.x;
    const int r32 = threadIdx.x >> 2;
    const int k_in = threadIdx.x & 3;
    const int lane = threadIdx.x & 31;
    const int col_bf16 = (tk << 6) + (k_in << 4);
    const int col_fp4 = (tk << 5) + (k_in << 3);
    const size_t fp4_row_bytes = (size_t)(K >> 1);

    uint32_t sc_pack[4];
    #pragma unroll
    for (int grp = 0; grp < 4; ++grp) {
        const int row = (tm << 7) + (grp << 5) + r32;
        uint8_t s_u8 = 0u;
        if (row < real_M) {
            const uint4* row4 = reinterpret_cast<const uint4*>(
                x + (size_t)row * (size_t)K + (size_t)col_bf16);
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
            float inv_s = 0.0f;
            if (bmax > 0.0f) {
                const float sc = fminf(448.0f, bmax * (1.0f / 6.0f));
                s_u8 = (uint8_t)__nv_cvt_float_to_fp8(sc, __NV_SATFINITE, __NV_E4M3);
                if (s_u8 == 0u && bmax > 1e-6f) s_u8 = 1u;
                inv_s = k_mg_e4m3_inv_lut[s_u8];
            }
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
            uint8_t* dst_u8 = out_fp4 + (size_t)row * fp4_row_bytes + (size_t)col_fp4;
            *reinterpret_cast<uint2*>(dst_u8) = make_uint2(w0, w1);
        } else if (row < M_pad) {
            uint8_t* dst_u8 = out_fp4 + (size_t)row * fp4_row_bytes + (size_t)col_fp4;
            *reinterpret_cast<uint2*>(dst_u8) = make_uint2(0u, 0u);
        }
        const uint32_t s0 = __shfl_sync(0xFFFFFFFFu, (uint32_t)s_u8, (lane & ~3) | 0);
        const uint32_t s1 = __shfl_sync(0xFFFFFFFFu, (uint32_t)s_u8, (lane & ~3) | 1);
        const uint32_t s2 = __shfl_sync(0xFFFFFFFFu, (uint32_t)s_u8, (lane & ~3) | 2);
        const uint32_t s3 = __shfl_sync(0xFFFFFFFFu, (uint32_t)s_u8, (lane & ~3) | 3);
        sc_pack[grp] = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    }
    if (k_in == 0 && (tm << 7) < M_s_pad) {
        const size_t tile_base = ((size_t)tm * (size_t)(K_s >> 2) + (size_t)tk) * 512u;
        *reinterpret_cast<uint4*>(out_sc_swiz + tile_base + (size_t)r32 * 16u) =
            make_uint4(sc_pack[0], sc_pack[1], sc_pack[2], sc_pack[3]);
    }
}

// L2 coalesced SwiGLU + NVFP4 quant + swizzled scales (supports both full-I and N-sliced writes):
// - 128x4 swizzle tile CTA (0 SMEM, 0 __syncthreads): writes contiguous uint4 (16B) per r32 into
//   out_sc_swiz (1.0x write amplification, eliminating 8x scatter writes!).
// - Replaces IEEE divides with __frcp_rn(1.0f + __expf(-g)) and k_mg_e4m3_inv_lut[s_u8].
// - Reads gate_slice/up_slice with stride I_slice, writes into full out_fp4 (stride I_total/2)
//   at col_offset and full out_sc_swiz (K_s_total = I_total/16) at tk_global = (col_offset>>6) + tk_local.
__global__ void mg_swiglu_quant_nvfp4_swiz_coalesced_kernel(
    const __nv_bfloat16* __restrict__ gate_slice,
    const __nv_bfloat16* __restrict__ up_slice,
    uint8_t* __restrict__ out_fp4,
    uint8_t* __restrict__ out_sc_swiz,
    int M,
    int M_pad,
    int M_s_pad,
    int I_slice,
    int I_total,
    int col_offset,
    const int32_t* __restrict__ d_real_M,
    int row_stride = 0,
    float scale_gate = 1.0f,
    float scale_up = 1.0f) {
    const int real_M = d_real_M ? *d_real_M : M;
    const int eff_row_stride = (row_stride > 0) ? row_stride : I_slice;
    const int K_s_total = I_total >> 4;
    const int tm = blockIdx.y;
    const int tk_local = blockIdx.x;
    const int tk_global = (col_offset >> 6) + tk_local;
    const int r32 = threadIdx.x >> 2;
    const int k_in = threadIdx.x & 3;
    const int lane = threadIdx.x & 31;
    const int col_in_bf16 = (tk_local << 6) + (k_in << 4);
    const int col_out_fp4 = (col_offset >> 1) + (tk_local << 5) + (k_in << 3);
    const size_t fp4_row_bytes = (size_t)(I_total >> 1);

    uint32_t sc_pack[4];
    #pragma unroll
    for (int grp = 0; grp < 4; ++grp) {
        const int row = (tm << 7) + (grp << 5) + r32;
        uint8_t s_u8 = 0u;
        if (row < real_M) {
            const size_t in_off = (size_t)row * (size_t)eff_row_stride + (size_t)col_in_bf16;
            const uint4* g4 = reinterpret_cast<const uint4*>(gate_slice + in_off);
            const uint4* u4 = reinterpret_cast<const uint4*>(up_slice + in_off);
            const uint4 gr0 = mg_ldcs_u4(&g4[0]), gr1 = mg_ldcs_u4(&g4[1]);
            const uint4 ur0 = mg_ldcs_u4(&u4[0]), ur1 = mg_ldcs_u4(&u4[1]);
            const __nv_bfloat162* gp0 = reinterpret_cast<const __nv_bfloat162*>(&gr0);
            const __nv_bfloat162* gp1 = reinterpret_cast<const __nv_bfloat162*>(&gr1);
            const __nv_bfloat162* up0 = reinterpret_cast<const __nv_bfloat162*>(&ur0);
            const __nv_bfloat162* up1 = reinterpret_cast<const __nv_bfloat162*>(&ur1);
            float vals[16];
            float bmax = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 gf0 = __bfloat1622float2(gp0[i]);
                float2 uf0 = __bfloat1622float2(up0[i]);
                float2 gf1 = __bfloat1622float2(gp1[i]);
                float2 uf1 = __bfloat1622float2(up1[i]);
                if (scale_gate != 1.0f) {
                    gf0.x *= scale_gate;
                    gf0.y *= scale_gate;
                    gf1.x *= scale_gate;
                    gf1.y *= scale_gate;
                }
                if (scale_up != 1.0f) {
                    uf0.x *= scale_up;
                    uf0.y *= scale_up;
                    uf1.x *= scale_up;
                    uf1.y *= scale_up;
                }
                const float y0 = (gf0.x * __frcp_rn(1.0f + __expf(-gf0.x))) * uf0.x;
                const float y1 = (gf0.y * __frcp_rn(1.0f + __expf(-gf0.y))) * uf0.y;
                const float y2 = (gf1.x * __frcp_rn(1.0f + __expf(-gf1.x))) * uf1.x;
                const float y3 = (gf1.y * __frcp_rn(1.0f + __expf(-gf1.y))) * uf1.y;
                vals[2 * i + 0] = y0;
                vals[2 * i + 1] = y1;
                vals[8 + 2 * i + 0] = y2;
                vals[8 + 2 * i + 1] = y3;
                bmax = fmaxf(bmax, fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3))));
            }
            float inv_s = 0.0f;
            if (bmax > 0.0f) {
                const float sc = fminf(448.0f, bmax * (1.0f / 6.0f));
                s_u8 = (uint8_t)__nv_cvt_float_to_fp8(sc, __NV_SATFINITE, __NV_E4M3);
                if (s_u8 == 0u && bmax > 1e-6f) s_u8 = 1u;
                inv_s = k_mg_e4m3_inv_lut[s_u8];
            }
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
            uint8_t* dst_u8 = out_fp4 + (size_t)row * fp4_row_bytes + (size_t)col_out_fp4;
            *reinterpret_cast<uint2*>(dst_u8) = make_uint2(w0, w1);
        } else if (row < M_pad) {
            uint8_t* dst_u8 = out_fp4 + (size_t)row * fp4_row_bytes + (size_t)col_out_fp4;
            *reinterpret_cast<uint2*>(dst_u8) = make_uint2(0u, 0u);
        }
        const uint32_t s0 = __shfl_sync(0xFFFFFFFFu, (uint32_t)s_u8, (lane & ~3) | 0);
        const uint32_t s1 = __shfl_sync(0xFFFFFFFFu, (uint32_t)s_u8, (lane & ~3) | 1);
        const uint32_t s2 = __shfl_sync(0xFFFFFFFFu, (uint32_t)s_u8, (lane & ~3) | 2);
        const uint32_t s3 = __shfl_sync(0xFFFFFFFFu, (uint32_t)s_u8, (lane & ~3) | 3);
        sc_pack[grp] = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    }
    if (k_in == 0 && (tm << 7) < M_s_pad) {
        const size_t tile_base = ((size_t)tm * (size_t)(K_s_total >> 2) + (size_t)tk_global) * 512u;
        *reinterpret_cast<uint4*>(out_sc_swiz + tile_base + (size_t)r32 * 16u) =
            make_uint4(sc_pack[0], sc_pack[1], sc_pack[2], sc_pack[3]);
    }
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
    cudaStream_t stream,
    const int32_t* d_real_M,
    bool swiz_fast) {
    if (M <= 0 || K <= 0) return;
    if (swiz_fast && (K & 63) == 0 && (M_s_pad & 127) == 0 && M_s_pad > 0) {
        dim3 grid((unsigned)(K >> 6), (unsigned)(M_s_pad >> 7));
        mg_quant_bf16_to_nvfp4_swiz_coalesced_kernel<<<grid, 128, 0, stream>>>(
            x, out_fp4, out_sc_swiz, M, M_pad, M_s_pad, K, d_real_M);
        return;
    }
    const int K_s = K >> 4;
    mg_quant_bf16_to_nvfp4_swiz_kernel<<<dim3((unsigned)((K_s + 127) / 128), (unsigned)M_s_pad), 128, 0, stream>>>(
        x, out_fp4, out_sc_swiz, M, M_pad, M_s_pad, K, d_real_M);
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
    cudaStream_t stream,
    const int32_t* d_real_M,
    bool swiz_fast,
    int row_stride,
    float scale_gate,
    float scale_up) {
    if (M <= 0 || I <= 0) return;
    const bool need_strided = (row_stride > 0 && row_stride != I) ||
                              (scale_gate != 1.0f) || (scale_up != 1.0f);
    if ((swiz_fast || need_strided) && (I & 63) == 0 && (M_s_pad & 127) == 0 && M_s_pad > 0) {
        dim3 grid((unsigned)(I >> 6), (unsigned)(M_s_pad >> 7));
        mg_swiglu_quant_nvfp4_swiz_coalesced_kernel<<<grid, 128, 0, stream>>>(
            gate, up, out_fp4, out_sc_swiz, M, M_pad, M_s_pad, I, I, 0, d_real_M,
            row_stride, scale_gate, scale_up);
        return;
    }
    const int K_s = I >> 4;
    mg_swiglu_quant_nvfp4_swiz_kernel<<<dim3((unsigned)((K_s + 127) / 128), (unsigned)M_s_pad), 128, 0, stream>>>(
        gate, up, out_fp4, out_sc_swiz, M, M_pad, M_s_pad, I, d_real_M);
}

void launch_mg_swiglu_quant_nvfp4_swiz_slice(
    const __nv_bfloat16* gate_slice,
    const __nv_bfloat16* up_slice,
    uint8_t* out_fp4,
    uint8_t* out_sc_swiz,
    int M,
    int M_pad,
    int M_s_pad,
    int I_slice,
    int I_total,
    int col_offset,
    cudaStream_t stream,
    const int32_t* d_real_M) {
    if (M <= 0 || I_slice <= 0 || I_total <= 0 || col_offset < 0 || col_offset + I_slice > I_total) return;
    if ((I_slice & 63) != 0 || (I_total & 63) != 0 || (col_offset & 63) != 0 ||
        (M_s_pad & 127) != 0 || M_s_pad <= 0) {
        return;
    }
    dim3 grid((unsigned)(I_slice >> 6), (unsigned)(M_s_pad >> 7));
    mg_swiglu_quant_nvfp4_swiz_coalesced_kernel<<<grid, 128, 0, stream>>>(
        gate_slice, up_slice, out_fp4, out_sc_swiz, M, M_pad, M_s_pad,
        I_slice, I_total, col_offset, d_real_M);
}

void launch_mg_nvfp4_gate_up_swiglu_quant_nvfp4_swiz(
    const __half* x_half_scaled,
    const uint8_t* wg_fp4, const uint8_t* wg_sc, float gsg,
    const uint8_t* wu_fp4, const uint8_t* wu_sc, float gsu,
    float* gate_up_splitk_buf,
    size_t gate_up_splitk_floats,
    uint8_t* out_fp4,
    uint8_t* out_sc_swiz,
    int M,
    int M_pad,
    int M_s_pad,
    int inter,
    int K,
    cudaStream_t stream) {
    if (M < 2 || M > 16 || inter <= 0 || (inter & 63) != 0 || K < 512 || (K & 255) != 0 ||
        !x_half_scaled || !gate_up_splitk_buf || !out_fp4 || !out_sc_swiz) {
        return;
    }
    const size_t need_sk2 = 4u * (size_t)M * (size_t)inter;
    if (gate_up_splitk_floats < need_sk2) return;
    constexpr int BN_WARPS = 4;
    constexpr int BN = BN_WARPS * 8;
    constexpr int SK = 2;
    dim3 grid_sk((inter + BN - 1) / BN, SK);
    mg_nvfp4_gate_up_swiglu_tc_coal256_v2_kernel<BN_WARPS, SK><<<grid_sk, dim3(BN_WARPS * 32), 0, stream>>>(
        x_half_scaled, wg_fp4, wg_sc, gsg, wu_fp4, wu_sc, gsu,
        nullptr, nullptr, gate_up_splitk_buf, M, inter, K);
    const int K_s = inter >> 4;
    mg_gate_up_splitk_swiglu_quant_nvfp4_swiz_kernel<SK><<<dim3((unsigned)((K_s + 127) / 128), (unsigned)M_s_pad), 128, 0, stream>>>(
        gate_up_splitk_buf, gsg * 16.0f, gsu * 16.0f, out_fp4, out_sc_swiz, M, M_pad, M_s_pad, inter);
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

__global__ void mg_bsa_update_k_summary_kernel(
    const __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ blk_k_summary,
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
            sum += __bfloat162float(k_cache[off]);
        }
        blk_k_summary[dst_base + d] = __float2bfloat16(sum * inv_bs);
    }
}

__global__ void mg_bsa_score_blocks_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ blk_k_summary,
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
        const __nv_bfloat16* bk =
            blk_k_summary + (static_cast<size_t>(b) * static_cast<size_t>(Hkv) + kh) * static_cast<size_t>(HD);
        const int h_begin = kh * g;
        const int h_end = ((h_begin + g) < Hq) ? (h_begin + g) : Hq;
        for (int h = h_begin; h < h_end; ++h) {
            const __nv_bfloat16* qh =
                q + (static_cast<size_t>(t) * static_cast<size_t>(Hq) + h) * static_cast<size_t>(HD);
            float dot = 0.0f;
            for (int d = 0; d < HD; ++d) {
                dot += __bfloat162float(qh[d]) * __bfloat162float(bk[d]);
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
    const __nv_bfloat16* k_cache,
    __nv_bfloat16* blk_k_summary,
    int b_begin,
    int b_end,
    int Hkv,
    int HD,
    int block_size,
    int max_blocks,
    cudaStream_t stream) {
    const int eff_end = (b_end < max_blocks) ? b_end : max_blocks;
    if (eff_end <= b_begin || Hkv <= 0 || HD <= 0 || block_size <= 0) return;
    mg_bsa_update_k_summary_kernel<<<dim3(eff_end - b_begin, Hkv), dim3(128), 0, stream>>>(
        k_cache, blk_k_summary, b_begin, eff_end, Hkv, HD, block_size, max_blocks);
}

void launch_mg_bsa_score_blocks(
    const __nv_bfloat16* q,
    const __nv_bfloat16* blk_k_summary,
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
    cudaStream_t stream) {
    if (T <= 0 || max_pin0 <= 0) return;
    mg_bsa_score_blocks_kernel<<<dim3((max_pin0 + 127) / 128, T), dim3(128), 0, stream>>>(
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
    cudaStream_t stream) {
    if (T <= 0 || (sink_blocks + top_k_blocks) <= 0) return;
    mg_bsa_topk_blocks_kernel<<<dim3(T), dim3(256), 0, stream>>>(
        scores, selected_blocks, T, start_pos, max_pin0, block_size, sink_blocks, top_k_blocks, local_blocks);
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
    const MuseGlimmerCudaAttnSplitkScratch* splitk,
    __half* out_half_scaled) {
    if (B <= 0) return;
    const int total_splits = prefix_splits + 1;
    const bool has_scratch = (splitk != nullptr && splitk->m != nullptr && splitk->l != nullptr && splitk->o != nullptr &&
                              splitk->max_rows >= B && splitk->max_Hq >= Hq && splitk->max_splits >= total_splits);
    if (!has_scratch || prefix_splits <= 0 || !d_common_prefix_len || !muse_glimmer_use_gqa_splitk_attn(B, Hq, Hkv, HD)) {
        launch_mg_attn_gated_batch(
            q, gate, d_k_caches, d_v_caches, out, d_positions, B, Hq, Hkv, HD, kv_cap, 0, stream, splitk,
            0, 188, out_half_scaled);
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
        splitk->m, splitk->l, splitk->o, gate, out, B, Hq, total_splits, out_half_scaled);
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

namespace {

// ============================================================================
// Unified V3 Pillar 2: Batched Ragged Prefill QK-Norm/RoPE (w/ LUT) +
// Bank-Conflict-Free Ragged Prefill TC Attention (BK=32, +8 padded SMEM,
// cp.async.cg, ldmatrix.x2.trans, __expf()).
// ============================================================================
__global__ void mg_qk_norm_rope_kv_write_ragged_kernel(
    __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    __nv_bfloat16* const* __restrict__ d_k_caches,
    __nv_bfloat16* const* __restrict__ d_v_caches,
    const int32_t* __restrict__ d_tok_off,
    const int32_t* __restrict__ d_lens,
    const int32_t* __restrict__ d_start_pos,
    int K_reqs,
    int T_total,
    int Hq,
    int Hkv,
    int HD,
    int kv_cap,
    float rope_theta,
    float eps,
    float qk_scale_factor,
    const float* __restrict__ d_inv_freq) {
    const int t = blockIdx.y;
    const int h = blockIdx.x;
    if (t >= T_total) return;

    // Binary search over K_reqs (<= 16 -> <= 4 iterations, cached in L1)
    int lo = 0, hi = K_reqs - 1;
    while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if (d_tok_off[mid] <= t) lo = mid;
        else hi = mid - 1;
    }
    const int req_idx = lo;
    const int local_t = t - d_tok_off[req_idx];
    if (local_t < 0 || local_t >= d_lens[req_idx]) return;
    const int pos = d_start_pos[req_idx] + local_t;

    extern __shared__ float sh_vals[];
    if (h < Hq) {
        __nv_bfloat16* qr = q + ((size_t)t * (size_t)Hq + (size_t)h) * (size_t)HD;
        for (int d = threadIdx.x; d < HD; d += blockDim.x) sh_vals[d] = mg_bf2f(qr[d]);
        __syncthreads();
        mg_head_qk_norm_rope(sh_vals, HD, pos, rope_theta, eps, qk_scale_factor, threadIdx.x, blockDim.x, d_inv_freq);
        for (int d = threadIdx.x; d < HD; d += blockDim.x) qr[d] = mg_f2bf(sh_vals[d]);
    } else if (h < Hq + Hkv) {
        const int kh = h - Hq;
        const int slot_pos = pos % kv_cap;
        const __nv_bfloat16* kr = k_in + ((size_t)t * (size_t)Hkv + (size_t)kh) * (size_t)HD;
        const __nv_bfloat16* vr = v_in + ((size_t)t * (size_t)Hkv + (size_t)kh) * (size_t)HD;
        __nv_bfloat16* kc = d_k_caches[req_idx] + ((size_t)slot_pos * (size_t)Hkv + (size_t)kh) * (size_t)HD;
        __nv_bfloat16* vc = d_v_caches[req_idx] + ((size_t)slot_pos * (size_t)Hkv + (size_t)kh) * (size_t)HD;
        for (int d = threadIdx.x; d < HD; d += blockDim.x) {
            sh_vals[d] = mg_bf2f(kr[d]);
            vc[d] = vr[d];
        }
        __syncthreads();
        mg_head_qk_norm_rope(sh_vals, HD, pos, rope_theta, eps, 1.0f, threadIdx.x, blockDim.x, d_inv_freq);
        for (int d = threadIdx.x; d < HD; d += blockDim.x) kc[d] = mg_f2bf(sh_vals[d]);
    }
}


__global__ void mg_attn_gated_prefill_tc_ragged_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16* const* __restrict__ d_k_caches,
    __nv_bfloat16* const* __restrict__ d_v_caches,
    __nv_bfloat16* __restrict__ out,
    const int32_t* __restrict__ d_tok_off,
    const int32_t* __restrict__ d_lens,
    const int32_t* __restrict__ d_start_pos,
    const int2* __restrict__ d_tile_meta,
    int total_q_tiles,
    int Hq,
    int Hkv,
    int kv_cap,
    int sliding_window) {
    constexpr int HD = 128;
    constexpr int HD_PAD = 136;
    constexpr int BQ = 64;
    constexpr int BK = 32;

    const int h = blockIdx.x;
    const int tile_id = blockIdx.y;
    if (h >= Hq || tile_id >= total_q_tiles) return;

    const int2 tm = d_tile_meta[tile_id];
    const int req_idx = tm.x;
    const int q_base = tm.y;
    const int tok_off = d_tok_off[req_idx];
    const int T = d_lens[req_idx];
    const int start_pos = d_start_pos[req_idx];
    const __nv_bfloat16* k_cache = d_k_caches[req_idx];
    const __nv_bfloat16* v_cache = d_v_caches[req_idx];

    const __nv_bfloat16* q_req = q + (size_t)tok_off * (size_t)Hq * (size_t)HD;
    const __nv_bfloat16* gate_req = gate + (size_t)tok_off * (size_t)Hq * (size_t)HD;
    __nv_bfloat16* out_req = out + (size_t)tok_off * (size_t)Hq * (size_t)HD;

    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int group = lane >> 2;
    const int tid_g = lane & 3;
    const int kv_head = h / (Hq / Hkv);
    const float scale = rsqrtf((float)HD);

    // Static SMEM: 64*136*2 + 32*136*2 + 32*136*2 = 34,816 B (34.0 KiB <= 48 KiB)
    __shared__ __align__(16) __nv_bfloat16 sh_q[BQ][HD_PAD];
    __shared__ __align__(16) __nv_bfloat16 sh_k[BK][HD_PAD];
    __shared__ __align__(16) __nv_bfloat16 sh_v[BK][HD_PAD];

    for (int idx = threadIdx.x; idx < BQ * (HD / 8); idx += blockDim.x) {
        const int r = idx >> 4;
        const int c8 = (idx & 15) << 3;
        const int qt = q_base + r;
        if (qt < T) {
            mg_cp_async_cg_16(
                &sh_q[r][c8],
                q_req + ((size_t)qt * (size_t)Hq + (size_t)h) * (size_t)HD + (size_t)c8);
        } else {
            *reinterpret_cast<uint4*>(&sh_q[r][c8]) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    mg_cp_async_commit();
    mg_cp_async_wait_0();
    __syncthreads();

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

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int ld_q_row = wid * 16 + (((lane & 8) ? 8 : 0) + (lane & 7));
    const int ld_q_col_off = (lane & 16) ? 8 : 0;
    const int ld_k_row_off = lane & 7;
    const int ld_k_col_off = (lane & 8) ? 8 : 0;
    const int ld_v_row_off = ((lane & 8) ? 8 : 0) + (lane & 7);
#endif

    float m0 = -FLT_MAX, m1 = -FLT_MAX;
    float l0 = 0.0f, l1 = 0.0f;
    float o_acc[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o_acc[dt][0] = 0.0f; o_acc[dt][1] = 0.0f; o_acc[dt][2] = 0.0f; o_acc[dt][3] = 0.0f;
    }

    const int warp_max_t = (q_base + wid * 16 + 15 < T) ? (q_base + wid * 16 + 15) : (T - 1);
    const bool warp_active_q = (q_base + wid * 16 < T);

    for (int kb = k_begin; kb < k_limit; kb += BK) {
        const int tile_len = (kb + BK <= k_limit) ? BK : (k_limit - kb);
        for (int idx = threadIdx.x; idx < BK * (HD / 8); idx += blockDim.x) {
            const int tk = idx >> 4;
            const int c8 = (idx & 15) << 3;
            if (tk < tile_len) {
                const int slot_k = (kb + tk) % kv_cap;
                const size_t base = ((size_t)slot_k * (size_t)Hkv + (size_t)kv_head) * (size_t)HD + (size_t)c8;
                mg_cp_async_cg_16(&sh_k[tk][c8], k_cache + base);
                mg_cp_async_cg_16(&sh_v[tk][c8], v_cache + base);
            } else {
                *reinterpret_cast<uint4*>(&sh_k[tk][c8]) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&sh_v[tk][c8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        mg_cp_async_commit();
        mg_cp_async_wait_0();
        __syncthreads();

        if (warp_active_q && kb <= start_pos + warp_max_t) {
            float s0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float s1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float s2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float s3[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 800
            const int rq0 = wid * 16 + group;
            const int rq1 = rq0 + 8;
#endif

            #pragma unroll
            for (int d0 = 0; d0 < HD; d0 += 16) {
                uint32_t a[4];
                uint32_t bk0[2], bk1[2], bk2[2], bk3[2];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                mg_ldmatrix_x4(a[0], a[1], a[2], a[3], &sh_q[ld_q_row][d0 + ld_q_col_off]);
                mg_ldmatrix_x2(bk0[0], bk0[1], &sh_k[0 + ld_k_row_off][d0 + ld_k_col_off]);
                mg_ldmatrix_x2(bk1[0], bk1[1], &sh_k[8 + ld_k_row_off][d0 + ld_k_col_off]);
                mg_ldmatrix_x2(bk2[0], bk2[1], &sh_k[16 + ld_k_row_off][d0 + ld_k_col_off]);
                mg_ldmatrix_x2(bk3[0], bk3[1], &sh_k[24 + ld_k_row_off][d0 + ld_k_col_off]);
#else
                a[0] = *reinterpret_cast<const uint32_t*>(&sh_q[rq0][d0 + tid_g * 2]);
                a[1] = *reinterpret_cast<const uint32_t*>(&sh_q[rq1][d0 + tid_g * 2]);
                a[2] = *reinterpret_cast<const uint32_t*>(&sh_q[rq0][d0 + tid_g * 2 + 8]);
                a[3] = *reinterpret_cast<const uint32_t*>(&sh_q[rq1][d0 + tid_g * 2 + 8]);
                bk0[0] = *reinterpret_cast<const uint32_t*>(&sh_k[group][d0 + tid_g * 2]);
                bk0[1] = *reinterpret_cast<const uint32_t*>(&sh_k[group][d0 + tid_g * 2 + 8]);
                bk1[0] = *reinterpret_cast<const uint32_t*>(&sh_k[group + 8][d0 + tid_g * 2]);
                bk1[1] = *reinterpret_cast<const uint32_t*>(&sh_k[group + 8][d0 + tid_g * 2 + 8]);
                bk2[0] = *reinterpret_cast<const uint32_t*>(&sh_k[group + 16][d0 + tid_g * 2]);
                bk2[1] = *reinterpret_cast<const uint32_t*>(&sh_k[group + 16][d0 + tid_g * 2 + 8]);
                bk3[0] = *reinterpret_cast<const uint32_t*>(&sh_k[group + 24][d0 + tid_g * 2]);
                bk3[1] = *reinterpret_cast<const uint32_t*>(&sh_k[group + 24][d0 + tid_g * 2 + 8]);
#endif
                mg_mma_m16n8k16_bf16(s0, a, bk0, s0);
                mg_mma_m16n8k16_bf16(s1, a, bk1, s1);
                mg_mma_m16n8k16_bf16(s2, a, bk2, s2);
                mg_mma_m16n8k16_bf16(s3, a, bk3, s3);
            }

            const int k_lim = kb + tile_len;
            const int kc0 = kb + tid_g * 2;
            const int kc1 = kc0 + 1;
            const int kc2 = kc0 + 8;
            const int kc3 = kc0 + 9;
            const int kc4 = kc0 + 16;
            const int kc5 = kc0 + 17;
            const int kc6 = kc0 + 24;
            const int kc7 = kc0 + 25;

            auto mask_s = [&](float v, int qt, int pos, int ks, int kc) -> float {
                return (qt < T && kc < k_lim && kc <= pos && kc >= ks) ? (v * scale) : -FLT_MAX;
            };
            s0[0] = mask_s(s0[0], qt0, pos0, ks0, kc0);
            s0[1] = mask_s(s0[1], qt0, pos0, ks0, kc1);
            s1[0] = mask_s(s1[0], qt0, pos0, ks0, kc2);
            s1[1] = mask_s(s1[1], qt0, pos0, ks0, kc3);
            s2[0] = mask_s(s2[0], qt0, pos0, ks0, kc4);
            s2[1] = mask_s(s2[1], qt0, pos0, ks0, kc5);
            s3[0] = mask_s(s3[0], qt0, pos0, ks0, kc6);
            s3[1] = mask_s(s3[1], qt0, pos0, ks0, kc7);

            s0[2] = mask_s(s0[2], qt1, pos1, ks1, kc0);
            s0[3] = mask_s(s0[3], qt1, pos1, ks1, kc1);
            s1[2] = mask_s(s1[2], qt1, pos1, ks1, kc2);
            s1[3] = mask_s(s1[3], qt1, pos1, ks1, kc3);
            s2[2] = mask_s(s2[2], qt1, pos1, ks1, kc4);
            s2[3] = mask_s(s2[3], qt1, pos1, ks1, kc5);
            s3[2] = mask_s(s3[2], qt1, pos1, ks1, kc6);
            s3[3] = mask_s(s3[3], qt1, pos1, ks1, kc7);

            float rm0 = fmaxf(
                fmaxf(fmaxf(s0[0], s0[1]), fmaxf(s1[0], s1[1])),
                fmaxf(fmaxf(s2[0], s2[1]), fmaxf(s3[0], s3[1])));
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 1));
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 2));

            float rm1 = fmaxf(
                fmaxf(fmaxf(s0[2], s0[3]), fmaxf(s1[2], s1[3])),
                fmaxf(fmaxf(s2[2], s2[3]), fmaxf(s3[2], s3[3])));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 1));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 2));

            const float m0_new = fmaxf(m0, rm0);
            const float m1_new = fmaxf(m1, rm1);
            const bool rescale0 = (m0_new != m0);
            const bool rescale1 = (m1_new != m1);
            const float alpha0 = rescale0 ? ((m0_new > -1e30f && m0 > -1e30f) ? __expf(m0 - m0_new) : 0.0f) : 1.0f;
            const float alpha1 = rescale1 ? ((m1_new > -1e30f && m1 > -1e30f) ? __expf(m1 - m1_new) : 0.0f) : 1.0f;

            const float p00 = (s0[0] > -1e30f) ? __expf(s0[0] - m0_new) : 0.0f;
            const float p01 = (s0[1] > -1e30f) ? __expf(s0[1] - m0_new) : 0.0f;
            const float p02 = (s1[0] > -1e30f) ? __expf(s1[0] - m0_new) : 0.0f;
            const float p03 = (s1[1] > -1e30f) ? __expf(s1[1] - m0_new) : 0.0f;
            const float p04 = (s2[0] > -1e30f) ? __expf(s2[0] - m0_new) : 0.0f;
            const float p05 = (s2[1] > -1e30f) ? __expf(s2[1] - m0_new) : 0.0f;
            const float p06 = (s3[0] > -1e30f) ? __expf(s3[0] - m0_new) : 0.0f;
            const float p07 = (s3[1] > -1e30f) ? __expf(s3[1] - m0_new) : 0.0f;

            const float p10 = (s0[2] > -1e30f) ? __expf(s0[2] - m1_new) : 0.0f;
            const float p11 = (s0[3] > -1e30f) ? __expf(s0[3] - m1_new) : 0.0f;
            const float p12 = (s1[2] > -1e30f) ? __expf(s1[2] - m1_new) : 0.0f;
            const float p13 = (s1[3] > -1e30f) ? __expf(s1[3] - m1_new) : 0.0f;
            const float p14 = (s2[2] > -1e30f) ? __expf(s2[2] - m1_new) : 0.0f;
            const float p15 = (s2[3] > -1e30f) ? __expf(s2[3] - m1_new) : 0.0f;
            const float p16 = (s3[2] > -1e30f) ? __expf(s3[2] - m1_new) : 0.0f;
            const float p17 = (s3[3] > -1e30f) ? __expf(s3[3] - m1_new) : 0.0f;

            float ps0 = (p00 + p01 + p02 + p03) + (p04 + p05 + p06 + p07);
            ps0 += __shfl_xor_sync(0xFFFFFFFFu, ps0, 1);
            ps0 += __shfl_xor_sync(0xFFFFFFFFu, ps0, 2);

            float ps1 = (p10 + p11 + p12 + p13) + (p14 + p15 + p16 + p17);
            ps1 += __shfl_xor_sync(0xFFFFFFFFu, ps1, 1);
            ps1 += __shfl_xor_sync(0xFFFFFFFFu, ps1, 2);

            l0 = l0 * alpha0 + ps0;
            l1 = l1 * alpha1 + ps1;
            m0 = m0_new;
            m1 = m1_new;

            if (rescale0) {
                #pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    o_acc[dt][0] *= alpha0;
                    o_acc[dt][1] *= alpha0;
                }
            }
            if (rescale1) {
                #pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    o_acc[dt][2] *= alpha1;
                    o_acc[dt][3] *= alpha1;
                }
            }

            uint32_t pa0[4], pa1[4];
            pa0[0] = mg_pack_bf16x2(p00, p01);
            pa0[1] = mg_pack_bf16x2(p10, p11);
            pa0[2] = mg_pack_bf16x2(p02, p03);
            pa0[3] = mg_pack_bf16x2(p12, p13);
            pa1[0] = mg_pack_bf16x2(p04, p05);
            pa1[1] = mg_pack_bf16x2(p14, p15);
            pa1[2] = mg_pack_bf16x2(p06, p07);
            pa1[3] = mg_pack_bf16x2(p16, p17);

            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                uint32_t vb0[2], vb1[2];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                mg_ldmatrix_x2_trans(vb0[0], vb0[1], &sh_v[0 + ld_v_row_off][dt * 8]);
                mg_ldmatrix_x2_trans(vb1[0], vb1[1], &sh_v[16 + ld_v_row_off][dt * 8]);
#else
                const int d = dt * 8 + group;
                auto load_v_pair = [&](int row_base, uint32_t (&vb)[2]) {
                    uint16_t v0, v1, v2, v3;
                    __builtin_memcpy(&v0, &sh_v[row_base + tid_g * 2][d], 2);
                    __builtin_memcpy(&v1, &sh_v[row_base + tid_g * 2 + 1][d], 2);
                    __builtin_memcpy(&v2, &sh_v[row_base + tid_g * 2 + 8][d], 2);
                    __builtin_memcpy(&v3, &sh_v[row_base + tid_g * 2 + 9][d], 2);
                    vb[0] = (uint32_t)v0 | ((uint32_t)v1 << 16);
                    vb[1] = (uint32_t)v2 | ((uint32_t)v3 << 16);
                };
                load_v_pair(0, vb0);
                load_v_pair(16, vb1);
#endif
                mg_mma_m16n8k16_bf16(o_acc[dt], pa0, vb0, o_acc[dt]);
                mg_mma_m16n8k16_bf16(o_acc[dt], pa1, vb1, o_acc[dt]);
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
            const uint32_t gv = *reinterpret_cast<const uint32_t*>(gate_req + off0 + d0);
            const float2 gf = mg_bf16x2_u32_to_f32x2(gv);
            const float sig0 = 1.0f / (1.0f + __expf(-gf.x));
            const float sig1 = 1.0f / (1.0f + __expf(-gf.y));
            *reinterpret_cast<uint32_t*>(out_req + off0 + d0) =
                mg_pack_bf16x2((o_acc[dt][0] * inv_l0) * sig0, (o_acc[dt][1] * inv_l0) * sig1);
        }
        if (qt1 < T) {
            const uint32_t gv = *reinterpret_cast<const uint32_t*>(gate_req + off1 + d0);
            const float2 gf = mg_bf16x2_u32_to_f32x2(gv);
            const float sig0 = 1.0f / (1.0f + __expf(-gf.x));
            const float sig1 = 1.0f / (1.0f + __expf(-gf.y));
            *reinterpret_cast<uint32_t*>(out_req + off1 + d0) =
                mg_pack_bf16x2((o_acc[dt][2] * inv_l1) * sig0, (o_acc[dt][3] * inv_l1) * sig1);
        }
    }
}

// ============================================================================
// Unified V3 Pillar 3: Vectorized Split + Per-Projection Global Scale for
// Fused Resident W_qkvg ([T, Nq+Nk+Nv+Ng] -> yq, yk, yv, yg).
// ============================================================================
__global__ void mg_split_qkvg_scale_bf16_kernel(
    const __nv_bfloat16* __restrict__ qkvg_in,
    __nv_bfloat16* __restrict__ yq, float scale_q, int Nq,
    __nv_bfloat16* __restrict__ yk, float scale_k, int Nk,
    __nv_bfloat16* __restrict__ yv, float scale_v, int Nv,
    __nv_bfloat16* __restrict__ yg, float scale_g, int Ng,
    int T) {
    const int N_tot = Nq + Nk + Nv + Ng;
    const int n_u4 = N_tot >> 3;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total_u4 = T * n_u4;
    if (idx >= total_u4) return;

    const int t = idx / n_u4;
    const int c_u4 = idx - t * n_u4;
    const int col = c_u4 << 3;

    const uint4 v = reinterpret_cast<const uint4*>(qkvg_in + (size_t)t * (size_t)N_tot)[c_u4];
    float sc;
    __nv_bfloat16* dst;
    int dst_col;
    int dst_N;
    if (col < Nq) {
        sc = scale_q; dst = yq; dst_col = col; dst_N = Nq;
    } else if (col < Nq + Nk) {
        sc = scale_k; dst = yk; dst_col = col - Nq; dst_N = Nk;
    } else if (col < Nq + Nk + Nv) {
        sc = scale_v; dst = yv; dst_col = col - (Nq + Nk); dst_N = Nv;
    } else {
        sc = scale_g; dst = yg; dst_col = col - (Nq + Nk + Nv); dst_N = Ng;
    }

    const float2 f0 = mg_bf16x2_u32_to_f32x2(v.x);
    const float2 f1 = mg_bf16x2_u32_to_f32x2(v.y);
    const float2 f2 = mg_bf16x2_u32_to_f32x2(v.z);
    const float2 f3 = mg_bf16x2_u32_to_f32x2(v.w);
    uint4 out_v;
    out_v.x = mg_pack_bf16x2(f0.x * sc, f0.y * sc);
    out_v.y = mg_pack_bf16x2(f1.x * sc, f1.y * sc);
    out_v.z = mg_pack_bf16x2(f2.x * sc, f2.y * sc);
    out_v.w = mg_pack_bf16x2(f3.x * sc, f3.y * sc);
    *reinterpret_cast<uint4*>(dst + (size_t)t * (size_t)dst_N + (size_t)dst_col) = out_v;
}

// Zero-stack-frame high-precision sin/cos for RoPE (avoids libdevice Payne-Hanek
// __nv_trig_reduction_slowpathf 32B stack frame). 3-part Cody-Waite reduction mod 2*pi
// preserves full FP32 precision up to |a| < 205,887 (~200K context), then hardware __sincosf.
__device__ __forceinline__ void mg_rope_sincos_nostack(float a, float& s, float& c) {
    constexpr float kInvTwoPi = 0.15915494309189533577f;
    constexpr float kTwoPiC1  = 6.28125f;                // 0x40c90000 (9 sig bits)
    constexpr float kTwoPiC2  = 1.93500518798828125e-3f; // 0x3afda000 (9 sig bits)
    constexpr float kTwoPiC3  = 3.019916050561733e-7f;   // 0x34a22169 (2*pi - C1 - C2)
    const float k = rintf(a * kInvTwoPi);
    const float r = fmaf(-k, kTwoPiC3, fmaf(-k, kTwoPiC2, fmaf(-k, kTwoPiC1, a)));
    __sincosf(r, &s, &c);
}

// ============================================================================
// L3 / L5 / L6d Fused QKVG Epilogue: unpack + per-projection scale + QK-norm + RoPE + KV write
// Reads contiguous [T, (2*Hq + 2*Hkv)*128] output of fused W_qkvg (or [T, 2*Hkv*128] when Hq==0
// for Layer-51 M=1 fused KV-only!) directly into q_out (contiguous or in-place strided with
// q_out_row_stride = N_qkvg), optional gate_out, k_cache, v_cache.
// 1 warp per head (4 warps/CTA = 128 threads), zero SMEM, zero __syncthreads, 0 B stack frame,
// coalesced 128B/warp uint32_t loads/stores, CUDA Graph safe.
// NOTE: qkvg_in and q_out intentionally omit __restrict__ so in-place q_out == qkvg_in is legal.
// ============================================================================
__global__ void mg_qk_norm_rope_kv_write_qkvg_kernel(
    const __nv_bfloat16* qkvg_in,
    float scale_q,
    float scale_k,
    float scale_v,
    float scale_g,
    __nv_bfloat16* q_out,
    __nv_bfloat16* __restrict__ gate_out,
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ d_start_pos,
    int start_pos_fallback,
    int T,
    int Hq,
    int Hkv,
    int kv_cap,
    float rope_theta,
    float eps,
    float qk_scale_factor,
    const float* __restrict__ d_inv_freq,
    const int32_t* __restrict__ d_real_T,
    int q_out_row_stride) {
    constexpr int HD = 128;
    const int real_T = d_real_T ? *d_real_T : T;
    const int t = blockIdx.y;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int h = blockIdx.x * 4 + wid;
    const int total_h = (gate_out != nullptr) ? (2 * Hq + Hkv) : (Hq + Hkv);
    if (t >= real_T || h >= total_h) return;

    const int Qdim = Hq * HD;
    const int KVdim = Hkv * HD;
    const int N_qkvg = 2 * Qdim + 2 * KVdim;
    const __nv_bfloat16* row = qkvg_in + (size_t)t * (size_t)N_qkvg;

    if (h >= Hq + Hkv) {
        // Gate head: unpack + scale_g -> contiguous gate_out[t, gh, 0..127]
        const int gh = h - (Hq + Hkv);
        const __nv_bfloat16* g_src = row + (size_t)(Qdim + 2 * KVdim + gh * HD);
        __nv_bfloat16* g_dst = gate_out + ((size_t)t * (size_t)Hq + (size_t)gh) * (size_t)HD;
        if (scale_g == 1.0f) {
            if (lane < 16) {
                reinterpret_cast<uint4*>(g_dst)[lane] = reinterpret_cast<const uint4*>(g_src)[lane];
            }
        } else {
            const uint2 gv = reinterpret_cast<const uint2*>(g_src)[lane];
            const float2 f0 = mg_bf16x2_u32_to_f32x2(gv.x);
            const float2 f1 = mg_bf16x2_u32_to_f32x2(gv.y);
            uint2 ov;
            ov.x = mg_pack_bf16x2(f0.x * scale_g, f0.y * scale_g);
            ov.y = mg_pack_bf16x2(f1.x * scale_g, f1.y * scale_g);
            reinterpret_cast<uint2*>(g_dst)[lane] = ov;
        }
        return;
    }

    const int start_pos = d_start_pos ? *d_start_pos : start_pos_fallback;
    const int pos = start_pos + t;

    const __nv_bfloat16* src = nullptr;
    __nv_bfloat16* dst = nullptr;
    float in_scale = 1.0f;
    float out_scale = 1.0f;
    if (h < Hq) {
        const size_t q_stride = (q_out_row_stride > 0) ? (size_t)q_out_row_stride : (size_t)Qdim;
        src = row + (size_t)h * (size_t)HD;
        dst = q_out + (size_t)t * q_stride + (size_t)h * (size_t)HD;
        in_scale = scale_q;
        out_scale = qk_scale_factor;
    } else {
        const int kh = h - Hq;
        const int slot_pos = pos % kv_cap;
        const __nv_bfloat16* v_src = row + (size_t)(Qdim + KVdim + kh * HD);
        __nv_bfloat16* vc = v_cache + ((size_t)slot_pos * (size_t)Hkv + (size_t)kh) * (size_t)HD;
        if (scale_v == 1.0f) {
            if (lane < 16) {
                reinterpret_cast<uint4*>(vc)[lane] = reinterpret_cast<const uint4*>(v_src)[lane];
            }
        } else {
            const uint2 vv = reinterpret_cast<const uint2*>(v_src)[lane];
            const float2 f0 = mg_bf16x2_u32_to_f32x2(vv.x);
            const float2 f1 = mg_bf16x2_u32_to_f32x2(vv.y);
            uint2 ov;
            ov.x = mg_pack_bf16x2(f0.x * scale_v, f0.y * scale_v);
            ov.y = mg_pack_bf16x2(f1.x * scale_v, f1.y * scale_v);
            reinterpret_cast<uint2*>(vc)[lane] = ov;
        }
        src = row + (size_t)(Qdim + kh * HD);
        dst = k_cache + ((size_t)slot_pos * (size_t)Hkv + (size_t)kh) * (size_t)HD;
        in_scale = scale_k;
        out_scale = 1.0f;
    }

    // Coalesced 128B/warp loads: lane owns (2*lane, 2*lane+1) and (64+2*lane, 64+2*lane+1).
    const uint32_t lo_u32 = reinterpret_cast<const uint32_t*>(src)[lane];
    const uint32_t hi_u32 = reinterpret_cast<const uint32_t*>(src)[lane + 32];
    const float2 flo = mg_bf16x2_u32_to_f32x2(lo_u32);
    const float2 fhi = mg_bf16x2_u32_to_f32x2(hi_u32);
    float v0 = flo.x;
    float v1 = flo.y;
    float v2 = fhi.x;
    float v3 = fhi.y;
    if (in_scale != 1.0f) {
        v0 *= in_scale;
        v1 *= in_scale;
        v2 *= in_scale;
        v3 *= in_scale;
    }

    float ss = fmaf(v0, v0, fmaf(v1, v1, fmaf(v2, v2, v3 * v3)));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
    }
    const float inv_rms = rsqrtf(ss * (1.0f / 128.0f) + eps) * out_scale;
    v0 *= inv_rms;
    v1 *= inv_rms;
    v2 *= inv_rms;
    v3 *= inv_rms;

    if (rope_theta > 0.0f) {
        float f0, f1;
        if (d_inv_freq) {
            const float2 inv2 = reinterpret_cast<const float2*>(d_inv_freq)[lane];
            f0 = (float)pos * inv2.x;
            f1 = (float)pos * inv2.y;
        } else {
            const float log2_theta = log2f(rope_theta);
            f0 = (float)pos * exp2f(-((float)(4 * lane) * (1.0f / 128.0f)) * log2_theta);
            f1 = (float)pos * exp2f(-((float)(4 * lane + 2) * (1.0f / 128.0f)) * log2_theta);
        }
        float s0, c0, s1, c1;
        mg_rope_sincos_nostack(f0, s0, c0);
        mg_rope_sincos_nostack(f1, s1, c1);
        const float r0 = fmaf(v0, c0, -v2 * s0);
        const float r2 = fmaf(v2, c0, v0 * s0);
        const float r1 = fmaf(v1, c1, -v3 * s1);
        const float r3 = fmaf(v3, c1, v1 * s1);
        v0 = r0;
        v1 = r1;
        v2 = r2;
        v3 = r3;
    }

    // Coalesced 128B/warp stores (safe in-place when dst == src: each lane writes its own 2 uint32_t).
    reinterpret_cast<uint32_t*>(dst)[lane] = mg_pack_bf16x2(v0, v1);
    reinterpret_cast<uint32_t*>(dst)[lane + 32] = mg_pack_bf16x2(v2, v3);
}

}  // namespace

void launch_mg_init_v3_carveout() {
    static std::atomic<uint64_t> initialized_mask{0};
    int dev = 0;
    const bool got_dev = (cudaGetDevice(&dev) == cudaSuccess) && (dev >= 0) && (dev < 64);
    const uint64_t bit = got_dev ? (uint64_t{1} << dev) : 0u;
    if (got_dev && (initialized_mask.load(std::memory_order_acquire) & bit) != 0u) return;
    auto set_c100 = [](const void* fn) {
        (void)cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    };
    set_c100(reinterpret_cast<const void*>(mg_nvfp4_bf16_tc_gemm_coal256_v3_kernel<4, 1>));
    set_c100(reinterpret_cast<const void*>(mg_nvfp4_bf16_tc_gemm_coal256_v3_kernel<4, 2>));
    set_c100(reinterpret_cast<const void*>(mg_nvfp4_bf16_tc_gemm_coal256_v3_kernel<4, 3>));
    set_c100(reinterpret_cast<const void*>(mg_nvfp4_bf16_tc_gemm_coal256_v3_kernel<4, 4>));
    set_c100(reinterpret_cast<const void*>(mg_nvfp4_qkvg_tc_coal256_v3_kernel<4, 1>));
    set_c100(reinterpret_cast<const void*>(mg_nvfp4_qkvg_tc_coal256_v3_kernel<4, 2>));
    set_c100(reinterpret_cast<const void*>(mg_nvfp4_gate_up_swiglu_tc_coal256_v3_kernel<4, 1>));
    set_c100(reinterpret_cast<const void*>(mg_nvfp4_gate_up_swiglu_tc_coal256_v3_kernel<4, 2>));
    set_c100(reinterpret_cast<const void*>(mg_nvfp4_lm_head_softcap_tc_coal256_v3_kernel<6>));
    set_c100(reinterpret_cast<const void*>(mg_nvfp4_lm_head_argmax_stage1_v3_kernel<6>));
    set_c100(reinterpret_cast<const void*>(mg_attn_gated_prefill_tc_ragged_kernel));
    set_c100(reinterpret_cast<const void*>(mg_attn_gated_prefill_fast_tc_kernel<32, false>));
    set_c100(reinterpret_cast<const void*>(mg_attn_gated_prefill_fast_tc_kernel<32, true>));
    set_c100(reinterpret_cast<const void*>(mg_attn_gated_prefill_fast_tc_kernel<64, false>));
    set_c100(reinterpret_cast<const void*>(mg_attn_gated_prefill_fast_tc_kernel<64, true>));
    auto set_fa2_v2_smem = [](const void* fn) {
        (void)cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, 49152);
        (void)cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    };
    set_fa2_v2_smem(reinterpret_cast<const void*>(mg_attn_gated_prefill_fa2_v2_kernel<false>));
    set_fa2_v2_smem(reinterpret_cast<const void*>(mg_attn_gated_prefill_fa2_v2_kernel<true>));
    if (got_dev) {
        initialized_mask.fetch_or(bit, std::memory_order_release);
    }
}

void launch_mg_qk_norm_rope_kv_write_ragged(
    __nv_bfloat16* q,
    const __nv_bfloat16* k_in,
    const __nv_bfloat16* v_in,
    __nv_bfloat16* const* d_k_caches,
    __nv_bfloat16* const* d_v_caches,
    const int32_t* d_tok_off,
    const int32_t* d_lens,
    const int32_t* d_start_pos,
    int K_reqs,
    int T_total,
    int Hq,
    int Hkv,
    int HD,
    int kv_cap,
    float rope_theta,
    float eps,
    float qk_scale_factor,
    cudaStream_t stream,
    const float* d_inv_freq) {
    if (K_reqs <= 0 || T_total <= 0 || Hq <= 0 || Hkv <= 0 || HD <= 0) return;
    dim3 grid(Hq + Hkv, T_total);
    const size_t shmem = (size_t)HD * sizeof(float);
    mg_qk_norm_rope_kv_write_ragged_kernel<<<grid, dim3(128), shmem, stream>>>(
        q, k_in, v_in, d_k_caches, d_v_caches, d_tok_off, d_lens, d_start_pos,
        K_reqs, T_total, Hq, Hkv, HD, kv_cap, rope_theta, eps, qk_scale_factor, d_inv_freq);
}

void launch_mg_attn_gated_prefill_tc_ragged(
    const __nv_bfloat16* q,
    const __nv_bfloat16* gate,
    __nv_bfloat16* const* d_k_caches,
    __nv_bfloat16* const* d_v_caches,
    __nv_bfloat16* out,
    const int32_t* d_tok_off,
    const int32_t* d_lens,
    const int32_t* d_start_pos,
    const int2* d_tile_meta,
    int total_q_tiles,
    int Hq,
    int Hkv,
    int kv_cap,
    int sliding_window,
    cudaStream_t stream) {
    if (total_q_tiles <= 0 || Hq <= 0 || Hkv <= 0 || kv_cap <= 0) return;
    launch_mg_init_v3_carveout();
    dim3 grid(Hq, total_q_tiles);
    mg_attn_gated_prefill_tc_ragged_kernel<<<grid, dim3(128), 0, stream>>>(
        q, gate, d_k_caches, d_v_caches, out,
        d_tok_off, d_lens, d_start_pos, d_tile_meta,
        total_q_tiles, Hq, Hkv, kv_cap, sliding_window);
}

void launch_mg_split_qkvg_scale_bf16(
    const __nv_bfloat16* qkvg_in,
    __nv_bfloat16* yq, float scale_q, int Nq,
    __nv_bfloat16* yk, float scale_k, int Nk,
    __nv_bfloat16* yv, float scale_v, int Nv,
    __nv_bfloat16* yg, float scale_g, int Ng,
    int T,
    cudaStream_t stream) {
    const int N_tot = Nq + Nk + Nv + Ng;
    if (T <= 0 || N_tot <= 0 || (Nq & 7) != 0 || (Nk & 7) != 0 || (Nv & 7) != 0 || (Ng & 7) != 0) return;
    const int total_u4 = T * (N_tot >> 3);
    const int threads = 256;
    const int blocks = (total_u4 + threads - 1) / threads;
    mg_split_qkvg_scale_bf16_kernel<<<dim3(blocks), dim3(threads), 0, stream>>>(
        qkvg_in, yq, scale_q, Nq, yk, scale_k, Nk, yv, scale_v, Nv, yg, scale_g, Ng, T);
}

void launch_mg_qk_norm_rope_kv_write_qkvg(
    const __nv_bfloat16* qkvg_in,
    float scale_q,
    float scale_k,
    float scale_v,
    float scale_g,
    __nv_bfloat16* q_out,
    __nv_bfloat16* gate_out,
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
    cudaStream_t stream,
    const float* d_inv_freq,
    const int32_t* d_real_T,
    int q_out_row_stride) {
    if (T <= 0 || HD != 128 || (Hq == 0 && Hkv == 0)) return;
    const int total_h = (gate_out != nullptr) ? (2 * Hq + Hkv) : (Hq + Hkv);
    dim3 grid((total_h + 3) / 4, T);
    mg_qk_norm_rope_kv_write_qkvg_kernel<<<grid, dim3(128), 0, stream>>>(
        qkvg_in, scale_q, scale_k, scale_v, scale_g,
        q_out, gate_out, k_cache, v_cache,
        d_start_pos, start_pos_fallback, T, Hq, Hkv, kv_cap,
        rope_theta, eps, qk_scale_factor, d_inv_freq, d_real_T, q_out_row_stride);
}

namespace {

__global__ void mg_qk_norm_inplace_kernel(
    __nv_bfloat16* __restrict__ q,
    __nv_bfloat16* __restrict__ k,
    int rows,
    int Hq,
    int Hkv,
    int HD,
    float eps,
    float qk_scale)
{
    int h = blockIdx.x;
    int t = blockIdx.y;
    int lane = threadIdx.x;
    if (t >= rows || h >= Hq + Hkv) return;
    __nv_bfloat16* ptr = (h < Hq)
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
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
    float inv = rsqrtf(ss / (float)HD + eps) * scale;
    for (int i = 0; i < elems; ++i) {
        ptr[lane + (i << 5)] = __float2bfloat16(v[i] * inv);
    }
}

template <typename SlotT>
__global__ void mg_gather_gqa_slots_kernel(
    const int32_t* __restrict__ d_slots,
    const SlotT* __restrict__ d_slot_table,
    SlotT* __restrict__ d_batch_table,
    int B,
    int layer_begin,
    int layer_end,
    int num_layers)
{
    int l = layer_begin + blockIdx.x;
    int b = threadIdx.x;
    if (l > layer_end || b >= B) return;
    int s = d_slots[b];
    d_batch_table[(size_t)l * (size_t)B + (size_t)b] =
        d_slot_table[(size_t)s * (size_t)num_layers + (size_t)l];
}

}

void launch_mg_qk_norm_inplace(
    __nv_bfloat16* q,
    __nv_bfloat16* k,
    int rows,
    int Hq,
    int Hkv,
    int HD,
    float eps,
    float qk_scale,
    cudaStream_t stream)
{
    if (rows <= 0 || Hq + Hkv <= 0) return;
    mg_qk_norm_inplace_kernel<<<dim3(Hq + Hkv, rows), 32, 0, stream>>>(
        q, k, rows, Hq, Hkv, HD, eps, qk_scale);
}

void launch_mg_gather_gqa_fp8_slots(
    const int32_t* d_slots,
    const GqaFp8KvSlot* d_slot_table,
    GqaFp8KvSlot* d_batch_table,
    int B,
    int layer_begin,
    int layer_end,
    int num_layers,
    cudaStream_t stream)
{
    int n_layers = layer_end - layer_begin + 1;
    if (B <= 0 || n_layers <= 0) return;
    mg_gather_gqa_slots_kernel<GqaFp8KvSlot><<<n_layers, B, 0, stream>>>(
        d_slots, d_slot_table, d_batch_table, B, layer_begin, layer_end, num_layers);
}

void launch_mg_gather_gqa_sealkv_slots(
    const int32_t* d_slots,
    const GqaSealKvSlot* d_slot_table,
    GqaSealKvSlot* d_batch_table,
    int B,
    int layer_begin,
    int layer_end,
    int num_layers,
    cudaStream_t stream)
{
    int n_layers = layer_end - layer_begin + 1;
    if (B <= 0 || n_layers <= 0) return;
    mg_gather_gqa_slots_kernel<GqaSealKvSlot><<<n_layers, B, 0, stream>>>(
        d_slots, d_slot_table, d_batch_table, B, layer_begin, layer_end, num_layers);
}

}
