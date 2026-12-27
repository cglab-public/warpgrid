#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cmath>
#include <cstdint>

static __device__ __forceinline__ float wg_warp_reduce_sum_down(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }
    return v;
}

static __device__ __forceinline__ float wg_warp_reduce_sum_xor(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

static __device__ __forceinline__ float wg_warp_reduce_max_down(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, off));
    }
    return v;
}

static __device__ __forceinline__ float wg_warp_reduce_max_xor(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

static __device__ __forceinline__ float wg_block_reduce_sum_down(float v, float* smem) {
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int nwarps = (blockDim.x + 31) >> 5;
    v = wg_warp_reduce_sum_down(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    float out = (threadIdx.x < nwarps) ? smem[threadIdx.x] : 0.0f;
    if (wid == 0) out = wg_warp_reduce_sum_down(out);
    if (threadIdx.x == 0) smem[0] = out;
    __syncthreads();
    float res = smem[0];
    __syncthreads();
    return res;
}

static __device__ __forceinline__ float wg_block_reduce_sum_xor(float v, float* smem) {
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int nwarps = (blockDim.x + 31) >> 5;
    v = wg_warp_reduce_sum_xor(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    float total = 0.0f;
    if (wid == 0) {
        total = (lane < nwarps) ? smem[lane] : 0.0f;
        total = wg_warp_reduce_sum_xor(total);
        if (lane == 0) smem[0] = total;
    }
    __syncthreads();
    float res = smem[0];
    __syncthreads();
    return res;
}

static __device__ __forceinline__ float wg_block_reduce_max_down(float v, float* smem) {
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int nwarps = (blockDim.x + 31) >> 5;
    v = wg_warp_reduce_max_down(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    float out = (threadIdx.x < nwarps) ? smem[threadIdx.x] : 0.0f;
    if (wid == 0) out = wg_warp_reduce_max_down(out);
    if (threadIdx.x == 0) smem[0] = out;
    __syncthreads();
    float res = smem[0];
    __syncthreads();
    return res;
}

static __device__ __forceinline__ float wg_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static __device__ __forceinline__ float wg_silu(float x) {
    return x / (1.0f + expf(-x));
}

static __device__ __forceinline__ float wg_softplus(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

static __device__ __forceinline__ float wg_fp8_e4m3_to_f32_cvt(uint8_t b) {
    __half_raw h = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(b), __NV_E4M3);
    return __half2float(__half(h));
}

static __device__ __forceinline__ float wg_e2m1_nibble_to_f32(uint32_t n) {
    uint32_t sign = (n & 8u) << 28;
    uint32_t mag3 = n & 7u;
    uint32_t e = mag3 >> 1;
    uint32_t m = mag3 & 1u;
    uint32_t bits = (e == 0u) ? (m ? 0x3F000000u : 0u)
                              : (((e + 126u) << 23) | (m << 22));
    return __uint_as_float(sign | bits);
}

static __device__ __forceinline__ float2 wg_e2m1x2_to_f32x2(uint32_t byte_val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    uint32_t h2;
    asm("{\n\t"
        ".reg .b8 b;\n\t"
        "cvt.u8.u32 b, %1;\n\t"
        "cvt.rn.f16x2.e2m1x2 %0, b;\n\t"
        "}"
        : "=r"(h2) : "r"(byte_val));
    return __half22float2(*reinterpret_cast<const __half2*>(&h2));
#else
    return make_float2(wg_e2m1_nibble_to_f32(byte_val & 0xFu),
                       wg_e2m1_nibble_to_f32((byte_val >> 4) & 0xFu));
#endif
}
