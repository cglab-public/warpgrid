#include "rocm/kernels_exl3.hpp"
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace ink {
namespace rocm_exl3 {

namespace {

static constexpr float kInvSqrt128 = 0.08838834764831845f;

static inline void check_hip(hipError_t e, const char* ctx) {
    if (e != hipSuccess) {
        throw std::runtime_error(std::string("HIP error in ") + ctx + ": " + hipGetErrorString(e));
    }
}

static inline void check_hipblas(hipblasStatus_t s, const char* ctx) {
    if (s != HIPBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string("hipBLAS error in ") + ctx + " code=" + std::to_string((int)s));
    }
}

struct Exl3Scratch {
    hipblasHandle_t blas = nullptr;
    uint16_t* w_f16 = nullptr;
    size_t w_f16_elems = 0;
    float* yh_f32 = nullptr;
    size_t yh_f32_elems = 0;
    uint16_t* xh_f16 = nullptr;
    size_t xh_f16_elems = 0;
    float* moe_tmp = nullptr;
    size_t moe_tmp_elems = 0;

    void ensure_blas() {
        if (!blas) check_hipblas(hipblasCreate(&blas), "exl3_hipblasCreate");
    }

    uint16_t* ensure_w_f16(size_t elems) {
        if (elems > w_f16_elems) {
            if (w_f16) (void)hipFree(w_f16);
            check_hip(hipMalloc(&w_f16, elems * sizeof(uint16_t)), "exl3_w_f16");
            w_f16_elems = elems;
        }
        return w_f16;
    }

    float* ensure_yh_f32(size_t elems) {
        if (elems > yh_f32_elems) {
            if (yh_f32) (void)hipFree(yh_f32);
            check_hip(hipMalloc(&yh_f32, elems * sizeof(float)), "exl3_yh_f32");
            yh_f32_elems = elems;
        }
        return yh_f32;
    }

    uint16_t* ensure_xh_f16(size_t elems) {
        if (elems > xh_f16_elems) {
            if (xh_f16) (void)hipFree(xh_f16);
            check_hip(hipMalloc(&xh_f16, elems * sizeof(uint16_t)), "exl3_xh_f16");
            xh_f16_elems = elems;
        }
        return xh_f16;
    }

    float* ensure_moe_tmp(size_t elems) {
        if (elems > moe_tmp_elems) {
            if (moe_tmp) (void)hipFree(moe_tmp);
            check_hip(hipMalloc(&moe_tmp, elems * sizeof(float)), "exl3_moe_tmp");
            moe_tmp_elems = elems;
        }
        return moe_tmp;
    }

    void release() {
        if (w_f16) { (void)hipFree(w_f16); w_f16 = nullptr; w_f16_elems = 0; }
        if (yh_f32) { (void)hipFree(yh_f32); yh_f32 = nullptr; yh_f32_elems = 0; }
        if (xh_f16) { (void)hipFree(xh_f16); xh_f16 = nullptr; xh_f16_elems = 0; }
        if (moe_tmp) { (void)hipFree(moe_tmp); moe_tmp = nullptr; moe_tmp_elems = 0; }
        if (blas) { (void)hipblasDestroy(blas); blas = nullptr; }
    }
};

static std::mutex g_scratch_mu;
static std::unordered_map<int, Exl3Scratch> g_scratch_by_dev;

static Exl3Scratch& get_scratch() {
    int dev = 0;
    (void)hipGetDevice(&dev);
    std::lock_guard<std::mutex> lk(g_scratch_mu);
    return g_scratch_by_dev[dev];
}

__device__ __forceinline__ void subwarp_fwht128_f4(float& v0, float& v1, float& v2, float& v3, int lane32) {
    float a0 = v0 + v1;
    float a1 = v0 - v1;
    float a2 = v2 + v3;
    float a3 = v2 - v3;
    v0 = a0 + a2;
    v1 = a1 + a3;
    v2 = a0 - a2;
    v3 = a1 - a3;

    #pragma unroll
    for (int s = 1; s < 32; s <<= 1) {
        float p0 = __shfl_xor(v0, s, 32);
        float p1 = __shfl_xor(v1, s, 32);
        float p2 = __shfl_xor(v2, s, 32);
        float p3 = __shfl_xor(v3, s, 32);
        bool neg = (lane32 & s) != 0;
        v0 = neg ? (p0 - v0) : (v0 + p0);
        v1 = neg ? (p1 - v1) : (v1 + p1);
        v2 = neg ? (p2 - v2) : (v2 + p2);
        v3 = neg ? (p3 - v3) : (v3 + p3);
    }
    v0 *= kInvSqrt128;
    v1 *= kInvSqrt128;
    v2 *= kInvSqrt128;
    v3 *= kInvSqrt128;
}

__device__ __forceinline__ __half2 decode_mul1_pair(uint32_t w0, uint32_t w1) {
    uint32_t x0 = w0 * 0x83DCD12Du;
    uint32_t x1 = w1 * 0x83DCD12Du;
    uint32_t sum0 = (x0 & 0xffu) + ((x0 >> 8) & 0xffu) + ((x0 >> 16) & 0xffu) + (x0 >> 24) + 0x6400u;
    uint32_t sum1 = (x1 & 0xffu) + ((x1 >> 8) & 0xffu) + ((x1 >> 16) & 0xffu) + (x1 >> 24) + 0x6400u;
    __half2 k_inv = __half2half2(__ushort_as_half(0x1eee));
    __half2 k_bias = __half2half2(__ushort_as_half(0xc931));
    return __hfma2(__halves2half2(__ushort_as_half((uint16_t)sum0), __ushort_as_half((uint16_t)sum1)), k_inv, k_bias);
}

__device__ __forceinline__ uint32_t fshift64(uint32_t b, uint32_t a, int shift) {
    uint64_t merged = ((uint64_t)a << 32) | (uint64_t)b;
    return (uint32_t)(merged >> shift);
}

template <int BITS_X2>
struct SubwarpTileRegs {
    uint32_t w0;
    uint32_t w1;

    __device__ __forceinline__ void load(const uint32_t* __restrict__ ptr, uint32_t lane32) {
        constexpr int nwords = BITS_X2 * 4;
        if constexpr (nwords <= 32) {
            w0 = (lane32 < (uint32_t)nwords) ? ptr[lane32] : 0u;
            w1 = 0u;
        } else {
            w0 = ptr[lane32];
            w1 = (lane32 + 32u < (uint32_t)nwords) ? ptr[lane32 + 32u] : 0u;
        }
    }

    __device__ __forceinline__ uint32_t get(int idx) const {
        constexpr int nwords = BITS_X2 * 4;
        int m;
        if constexpr ((nwords & (nwords - 1)) == 0) {
            m = idx & (nwords - 1);
        } else {
            m = (idx >= nwords) ? (idx - nwords) : idx;
        }
        if constexpr (nwords <= 32) {
            return __shfl(w0, m, 32);
        } else {
            uint32_t lo = __shfl(w0, m & 31, 32);
            uint32_t hi = __shfl(w1, m & 31, 32);
            return (m < 32) ? lo : hi;
        }
    }
};

template <int BITS_X2>
__device__ __forceinline__ void dq4_mul1_regs(const SubwarpTileRegs<BITS_X2>& tr, int t_offset,
                                              float& d0, float& d1, float& d2, float& d3) {
    constexpr int step_hi = (BITS_X2 + 1) >> 1;
    if constexpr (BITS_X2 <= 8) {
        int b0 = (((t_offset + 257) * BITS_X2) >> 1) - 16;
        int b2 = b0 + BITS_X2 + step_hi + 16;
        int i0 = b0 >> 5;
        int i2 = (b2 - 1) >> 5;
        int s2 = ((i2 + 1) << 5) - b2;
        uint32_t a = tr.get(i0);
        uint32_t b = tr.get(i2);
        uint32_t w3 = fshift64(b, a, s2) & 0xffffu;
        uint32_t w2 = fshift64(b, a, s2 + step_hi) & 0xffffu;
        uint32_t w1 = fshift64(b, a, s2 + BITS_X2) & 0xffffu;
        uint32_t w0 = fshift64(b, a, s2 + BITS_X2 + step_hi) & 0xffffu;
        float2 f01 = __half22float2(decode_mul1_pair(w0, w1));
        float2 f23 = __half22float2(decode_mul1_pair(w2, w3));
        d0 = f01.x; d1 = f01.y; d2 = f23.x; d3 = f23.y;
    } else {
        int b0_a = (((t_offset + 257) * BITS_X2) >> 1) - 16;
        int b2_a = b0_a + step_hi + 16;
        int i0_a = b0_a >> 5;
        int i2_a = (b2_a - 1) >> 5;
        int s2_a = ((i2_a + 1) << 5) - b2_a;
        uint32_t aa = tr.get(i0_a);
        uint32_t ba = tr.get(i2_a);
        uint32_t w1 = fshift64(ba, aa, s2_a) & 0xffffu;
        uint32_t w0 = fshift64(ba, aa, s2_a + step_hi) & 0xffffu;

        int b0_b = (((t_offset + 259) * BITS_X2) >> 1) - 16;
        int b2_b = b0_b + step_hi + 16;
        int i0_b = b0_b >> 5;
        int i2_b = (b2_b - 1) >> 5;
        int s2_b = ((i2_b + 1) << 5) - b2_b;
        uint32_t ab = tr.get(i0_b);
        uint32_t bb = tr.get(i2_b);
        uint32_t w3 = fshift64(bb, ab, s2_b) & 0xffffu;
        uint32_t w2 = fshift64(bb, ab, s2_b + step_hi) & 0xffffu;

        float2 f01 = __half22float2(decode_mul1_pair(w0, w1));
        float2 f23 = __half22float2(decode_mul1_pair(w2, w3));
        d0 = f01.x; d1 = f01.y; d2 = f23.x; d3 = f23.y;
    }
}

template <int BITS_X2>
__device__ __forceinline__ void dq4_mul1_h2(const SubwarpTileRegs<BITS_X2>& tr, int t_offset,
                                            __half2& h01, __half2& h23) {
    constexpr int step_hi = (BITS_X2 + 1) >> 1;
    if constexpr (BITS_X2 <= 8) {
        int b0 = (((t_offset + 257) * BITS_X2) >> 1) - 16;
        int b2 = b0 + BITS_X2 + step_hi + 16;
        int i0 = b0 >> 5;
        int i2 = (b2 - 1) >> 5;
        int s2 = ((i2 + 1) << 5) - b2;
        uint32_t a = tr.get(i0);
        uint32_t b = tr.get(i2);
        uint32_t w3 = fshift64(b, a, s2) & 0xffffu;
        uint32_t w2 = fshift64(b, a, s2 + step_hi) & 0xffffu;
        uint32_t w1 = fshift64(b, a, s2 + BITS_X2) & 0xffffu;
        uint32_t w0 = fshift64(b, a, s2 + BITS_X2 + step_hi) & 0xffffu;
        h01 = decode_mul1_pair(w0, w1);
        h23 = decode_mul1_pair(w2, w3);
    } else {
        int b0_a = (((t_offset + 257) * BITS_X2) >> 1) - 16;
        int b2_a = b0_a + step_hi + 16;
        int i0_a = b0_a >> 5;
        int i2_a = (b2_a - 1) >> 5;
        int s2_a = ((i2_a + 1) << 5) - b2_a;
        uint32_t aa = tr.get(i0_a);
        uint32_t ba = tr.get(i2_a);
        uint32_t w1 = fshift64(ba, aa, s2_a) & 0xffffu;
        uint32_t w0 = fshift64(ba, aa, s2_a + step_hi) & 0xffffu;

        int b0_b = (((t_offset + 259) * BITS_X2) >> 1) - 16;
        int b2_b = b0_b + step_hi + 16;
        int i0_b = b0_b >> 5;
        int i2_b = (b2_b - 1) >> 5;
        int s2_b = ((i2_b + 1) << 5) - b2_b;
        uint32_t ab = tr.get(i0_b);
        uint32_t bb = tr.get(i2_b);
        uint32_t w3 = fshift64(bb, ab, s2_b) & 0xffffu;
        uint32_t w2 = fshift64(bb, ab, s2_b + step_hi) & 0xffffu;

        h01 = decode_mul1_pair(w0, w1);
        h23 = decode_mul1_pair(w2, w3);
    }
}

__device__ __forceinline__ float4 load_h4_as_f4(const uint16_t* __restrict__ p) {
    uint2 raw = *reinterpret_cast<const uint2*>(p);
    float2 lo = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
    float2 hi = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
    return make_float4(lo.x, lo.y, hi.x, hi.y);
}

__device__ __forceinline__ void store_f4_as_h4(uint16_t* __restrict__ p, float v0, float v1, float v2, float v3) {
    __half2 h01 = __floats2half2_rn(v0, v1);
    __half2 h23 = __floats2half2_rn(v2, v3);
    uint2 packed;
    packed.x = *reinterpret_cast<const uint32_t*>(&h01);
    packed.y = *reinterpret_cast<const uint32_t*>(&h23);
    *reinterpret_cast<uint2*>(p) = packed;
}

__device__ __forceinline__ uint16_t f32_to_bf16_rn_bits(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu)) return (uint16_t)((u >> 16) | 0x0040u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

__device__ __forceinline__ uint32_t pack_bf16_2(float a, float b) {
    return (uint32_t)f32_to_bf16_rn_bits(a) | ((uint32_t)f32_to_bf16_rn_bits(b) << 16);
}

__device__ __forceinline__ void store_f4_as_bf16_4(uint16_t* __restrict__ p, float v0, float v1, float v2, float v3) {
    uint2 packed;
    packed.x = pack_bf16_2(v0, v1);
    packed.y = pack_bf16_2(v2, v3);
    *reinterpret_cast<uint2*>(p) = packed;
}

__device__ __forceinline__ float4 load_bf16_4_as_f4(const uint16_t* __restrict__ p) {
    uint2 raw = *reinterpret_cast<const uint2*>(p);
    return make_float4(
        __uint_as_float((raw.x & 0xFFFFu) << 16),
        __uint_as_float(raw.x & 0xFFFF0000u),
        __uint_as_float((raw.y & 0xFFFFu) << 16),
        __uint_as_float(raw.y & 0xFFFF0000u));
}

template <typename Fn>
static inline void dispatch_bits_x2(uint32_t bits_x2, Fn&& fn) {
    switch (bits_x2) {
        case 3u:  fn.template operator()<3>();  break;
        case 4u:  fn.template operator()<4>();  break;
        case 5u:  fn.template operator()<5>();  break;
        case 6u:  fn.template operator()<6>();  break;
        case 7u:  fn.template operator()<7>();  break;
        case 8u:  fn.template operator()<8>();  break;
        case 10u: fn.template operator()<10>(); break;
        case 12u: fn.template operator()<12>(); break;
        case 16u: fn.template operator()<16>(); break;
        default:
            throw std::runtime_error("Unsupported ROCm EXL3 bits_x2=" + std::to_string(bits_x2));
    }
}

__global__ void k_hadamard128_pre_f32(const float* __restrict__ x, const uint16_t* __restrict__ suh,
                                      float* __restrict__ xh, uint32_t M, uint32_t K) {
    uint32_t sw = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t m = blockIdx.x * (blockDim.x >> 5) + sw;
    uint32_t blk = blockIdx.y;
    uint32_t k0 = blk * 128u + lane * 4u;
    if (m >= M || k0 >= K) return;
    float4 xv = *reinterpret_cast<const float4*>(x + (size_t)m * K + k0);
    float4 sv = load_h4_as_f4(suh + k0);
    float v0 = xv.x * sv.x;
    float v1 = xv.y * sv.y;
    float v2 = xv.z * sv.z;
    float v3 = xv.w * sv.w;
    subwarp_fwht128_f4(v0, v1, v2, v3, (int)lane);
    *reinterpret_cast<float4*>(xh + (size_t)m * K + k0) = make_float4(v0, v1, v2, v3);
}

__global__ void k_hadamard128_pre_f16(const float* __restrict__ x, const uint16_t* __restrict__ suh,
                                      uint16_t* __restrict__ xh, uint32_t M, uint32_t K) {
    uint32_t sw = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t m = blockIdx.x * (blockDim.x >> 5) + sw;
    uint32_t blk = blockIdx.y;
    uint32_t k0 = blk * 128u + lane * 4u;
    if (m >= M || k0 >= K) return;
    float4 xv = *reinterpret_cast<const float4*>(x + (size_t)m * K + k0);
    float4 sv = load_h4_as_f4(suh + k0);
    float v0 = xv.x * sv.x;
    float v1 = xv.y * sv.y;
    float v2 = xv.z * sv.z;
    float v3 = xv.w * sv.w;
    subwarp_fwht128_f4(v0, v1, v2, v3, (int)lane);
    store_f4_as_h4(xh + (size_t)m * K + k0, v0, v1, v2, v3);
}

__global__ void k_hadamard128_pre_bf16_to_f16(const uint16_t* __restrict__ x_bf16, const uint16_t* __restrict__ suh,
                                              uint16_t* __restrict__ xh, uint32_t M, uint32_t K) {
    uint32_t sw = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t m = blockIdx.x * (blockDim.x >> 5) + sw;
    uint32_t blk = blockIdx.y;
    uint32_t k0 = blk * 128u + lane * 4u;
    if (m >= M || k0 >= K) return;
    float4 xv = load_bf16_4_as_f4(x_bf16 + (size_t)m * K + k0);
    float4 sv = load_h4_as_f4(suh + k0);
    float v0 = xv.x * sv.x;
    float v1 = xv.y * sv.y;
    float v2 = xv.z * sv.z;
    float v3 = xv.w * sv.w;
    subwarp_fwht128_f4(v0, v1, v2, v3, (int)lane);
    store_f4_as_h4(xh + (size_t)m * K + k0, v0, v1, v2, v3);
}

template <bool DUAL>
__global__ void k_rmsnorm_hadamard128_pre_f16(const float* __restrict__ x,
                                              const float* __restrict__ norm_w,
                                              const uint16_t* __restrict__ suh_a,
                                              const uint16_t* __restrict__ suh_b,
                                              uint16_t* __restrict__ xh_a,
                                              uint16_t* __restrict__ xh_b,
                                              float* __restrict__ out_norm,
                                              uint32_t M, uint32_t K, float eps) {
    uint32_t m = blockIdx.x;
    if (m >= M) return;
    const float* xp = x + (size_t)m * K;
    uint32_t sw = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t n_sw = blockDim.x >> 5;
    uint32_t n_blks = K >> 7;

    float ss = 0.0f;
    for (uint32_t blk = sw; blk < n_blks; blk += n_sw) {
        uint32_t k0 = blk * 128u + lane * 4u;
        float4 xv = *reinterpret_cast<const float4*>(xp + k0);
        ss = fmaf(xv.x, xv.x, ss);
        ss = fmaf(xv.y, xv.y, ss);
        ss = fmaf(xv.z, xv.z, ss);
        ss = fmaf(xv.w, xv.w, ss);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor(ss, off, 32);
    __shared__ float partials[32];
    if (lane == 0u) partials[sw] = ss;
    __syncthreads();
    if (sw == 0u) {
        float v = (lane < n_sw) ? partials[lane] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
        if (lane == 0u) partials[0] = rsqrtf(v / (float)K + eps);
    }
    __syncthreads();
    float inv = partials[0];

    float* yp = out_norm ? (out_norm + (size_t)m * K) : nullptr;
    uint16_t* xha_p = xh_a + (size_t)m * K;
    uint16_t* xhb_p = DUAL ? (xh_b + (size_t)m * K) : nullptr;

    for (uint32_t blk = sw; blk < n_blks; blk += n_sw) {
        uint32_t k0 = blk * 128u + lane * 4u;
        float4 xv = *reinterpret_cast<const float4*>(xp + k0);
        float y0 = xv.x * inv;
        float y1 = xv.y * inv;
        float y2 = xv.z * inv;
        float y3 = xv.w * inv;
        if (norm_w) {
            float4 wv = *reinterpret_cast<const float4*>(norm_w + k0);
            y0 *= wv.x; y1 *= wv.y; y2 *= wv.z; y3 *= wv.w;
        }
        if (yp) *reinterpret_cast<float4*>(yp + k0) = make_float4(y0, y1, y2, y3);

        float4 sa = load_h4_as_f4(suh_a + k0);
        float a0 = y0 * sa.x, a1 = y1 * sa.y, a2 = y2 * sa.z, a3 = y3 * sa.w;
        subwarp_fwht128_f4(a0, a1, a2, a3, (int)lane);
        store_f4_as_h4(xha_p + k0, a0, a1, a2, a3);

        if constexpr (DUAL) {
            float4 sb = load_h4_as_f4(suh_b + k0);
            float b0 = y0 * sb.x, b1 = y1 * sb.y, b2 = y2 * sb.z, b3 = y3 * sb.w;
            subwarp_fwht128_f4(b0, b1, b2, b3, (int)lane);
            store_f4_as_h4(xhb_p + k0, b0, b1, b2, b3);
        }
    }
}

template <int BITS_X2>
__global__ void k_exl3_dequant_f16_nk(const uint32_t* __restrict__ trellis,
                                      uint16_t* __restrict__ out_w,
                                      uint32_t N, uint32_t K, bool n_major) {
    uint32_t sw = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t tiles_n = N >> 4;
    uint32_t tiles_k = K >> 4;
    uint32_t tile_id = blockIdx.x * (blockDim.x >> 5) + sw;
    if (tile_id >= tiles_k * tiles_n) return;

    uint32_t tk = tile_id / tiles_n;
    uint32_t tn = tile_id - tk * tiles_n;
    constexpr size_t tile_words = (size_t)BITS_X2 * 4u;
    size_t tidx = n_major
        ? (((size_t)(tn >> 3) * tiles_k + tk) * 8u + (tn & 7u))
        : ((size_t)tk * tiles_n + tn);

    SubwarpTileRegs<BITS_X2> tr;
    tr.load(trellis + tidx * tile_words, lane);

    __half2 h01, h23, h45, h67;
    dq4_mul1_h2<BITS_X2>(tr, (int)(lane * 8u), h01, h23);
    dq4_mul1_h2<BITS_X2>(tr, (int)(lane * 8u + 4u), h45, h67);

    uint32_t r0 = (lane & 3u) * 2u;
    uint32_t c0 = lane >> 2;
    uint32_t k_base = tk * 16u + r0;
    uint32_t n_base = tn * 16u + c0;

    uint32_t u01 = *reinterpret_cast<const uint32_t*>(&h01);
    uint32_t u23 = *reinterpret_cast<const uint32_t*>(&h23);
    uint32_t u45 = *reinterpret_cast<const uint32_t*>(&h45);
    uint32_t u67 = *reinterpret_cast<const uint32_t*>(&h67);

    *reinterpret_cast<uint32_t*>(out_w + (size_t)n_base * K + k_base) = u01;
    *reinterpret_cast<uint32_t*>(out_w + (size_t)n_base * K + k_base + 8u) = u23;
    *reinterpret_cast<uint32_t*>(out_w + (size_t)(n_base + 8u) * K + k_base) = u45;
    *reinterpret_cast<uint32_t*>(out_w + (size_t)(n_base + 8u) * K + k_base + 8u) = u67;
}

template <int BITS_X2>
__global__ void k_exl3_gemv_from_xh_f16(const uint16_t* __restrict__ xh_f16,
                                        const uint32_t* __restrict__ trellis,
                                        const uint16_t* __restrict__ svh,
                                        float* __restrict__ y,
                                        uint32_t M, uint32_t N, uint32_t K,
                                        bool n_major) {
    uint32_t sw = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t n_blk = blockIdx.x;
    uint32_t m = blockIdx.y;
    if (m >= M) return;

    uint32_t tn_base = n_blk * 8u;
    uint32_t tn = tn_base + sw;
    uint32_t tiles_k = K >> 4;
    uint32_t tiles_n = N >> 4;
    constexpr size_t tile_words = (size_t)BITS_X2 * 4u;

    uint32_t r0 = (lane & 3u) * 2u;
    uint32_t c0 = lane >> 2;
    const uint16_t* xm = xh_f16 + (size_t)m * K;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    if (tn < tiles_n) {
        for (uint32_t tk = 0; tk < tiles_k; ++tk) {
            size_t tidx = n_major
                ? (((size_t)n_blk * tiles_k + tk) * 8u + sw)
                : ((size_t)tk * tiles_n + tn);
            SubwarpTileRegs<BITS_X2> tr;
            tr.load(trellis + tidx * tile_words, lane);

            uint32_t k0 = tk * 16u + r0;
            uint32_t raw_lo = *reinterpret_cast<const uint32_t*>(xm + k0);
            uint32_t raw_hi = *reinterpret_cast<const uint32_t*>(xm + k0 + 8u);
            float2 x01 = __half22float2(*reinterpret_cast<const __half2*>(&raw_lo));
            float2 x23 = __half22float2(*reinterpret_cast<const __half2*>(&raw_hi));

            float d0, d1, d2, d3;
            dq4_mul1_regs<BITS_X2>(tr, (int)(lane * 8u), d0, d1, d2, d3);
            acc0 = fmaf(x01.x, d0, acc0);
            acc0 = fmaf(x01.y, d1, acc0);
            acc0 = fmaf(x23.x, d2, acc0);
            acc0 = fmaf(x23.y, d3, acc0);

            dq4_mul1_regs<BITS_X2>(tr, (int)(lane * 8u + 4u), d0, d1, d2, d3);
            acc1 = fmaf(x01.x, d0, acc1);
            acc1 = fmaf(x01.y, d1, acc1);
            acc1 = fmaf(x23.x, d2, acc1);
            acc1 = fmaf(x23.y, d3, acc1);
        }
    }

    acc0 += __shfl_xor(acc0, 1, 32);
    acc0 += __shfl_xor(acc0, 2, 32);
    acc1 += __shfl_xor(acc1, 1, 32);
    acc1 += __shfl_xor(acc1, 2, 32);

    __shared__ float smem_y[128];
    if ((lane & 3u) == 0u) {
        smem_y[sw * 16u + c0] = acc0;
        smem_y[sw * 16u + c0 + 8u] = acc1;
    }
    __syncthreads();

    if (sw == 0u) {
        uint32_t n0 = n_blk * 128u + lane * 4u;
        if (n0 < N) {
            float v0 = smem_y[lane * 4u + 0u];
            float v1 = smem_y[lane * 4u + 1u];
            float v2 = smem_y[lane * 4u + 2u];
            float v3 = smem_y[lane * 4u + 3u];
            subwarp_fwht128_f4(v0, v1, v2, v3, (int)lane);
            float4 sv = load_h4_as_f4(svh + n0);
            *reinterpret_cast<float4*>(y + (size_t)m * N + n0) =
                make_float4(v0 * sv.x, v1 * sv.y, v2 * sv.z, v3 * sv.w);
        }
    }
}

template <bool TO_BF16, bool BETA_ADD>
__global__ void k_hadamard128_post_svh(const float* __restrict__ yh,
                                       const uint16_t* __restrict__ svh,
                                       void* __restrict__ out_raw,
                                       uint32_t M, uint32_t N) {
    uint32_t sw = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t m = blockIdx.x * (blockDim.x >> 5) + sw;
    uint32_t blk = blockIdx.y;
    uint32_t n0 = blk * 128u + lane * 4u;
    if (m >= M || n0 >= N) return;
    float4 yv = *reinterpret_cast<const float4*>(yh + (size_t)m * N + n0);
    float v0 = yv.x, v1 = yv.y, v2 = yv.z, v3 = yv.w;
    subwarp_fwht128_f4(v0, v1, v2, v3, (int)lane);
    float4 sv = load_h4_as_f4(svh + n0);
    v0 *= sv.x; v1 *= sv.y; v2 *= sv.z; v3 *= sv.w;
    if constexpr (TO_BF16) {
        uint16_t* dst = reinterpret_cast<uint16_t*>(out_raw) + (size_t)m * N + n0;
        if constexpr (BETA_ADD) {
            float4 prev = load_bf16_4_as_f4(dst);
            v0 += prev.x; v1 += prev.y; v2 += prev.z; v3 += prev.w;
        }
        store_f4_as_bf16_4(dst, v0, v1, v2, v3);
    } else {
        float* dst = reinterpret_cast<float*>(out_raw) + (size_t)m * N + n0;
        if constexpr (BETA_ADD) {
            float4 prev = *reinterpret_cast<const float4*>(dst);
            v0 += prev.x; v1 += prev.y; v2 += prev.z; v3 += prev.w;
        }
        *reinterpret_cast<float4*>(dst) = make_float4(v0, v1, v2, v3);
    }
}

__global__ void k_f32_to_bf16(const float* __restrict__ src, uint16_t* __restrict__ dst, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = f32_to_bf16_rn_bits(src[i]);
}

__global__ void k_exl3_swiglu(const float* __restrict__ gate, const float* __restrict__ up,
                              float* __restrict__ out, uint32_t n, float clamp) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = gate[i];
    float u = up[i];
    if (clamp > 0.0f) {
        g = fminf(g, clamp);
        u = fmaxf(fminf(u, clamp), -clamp);
    }
    out[i] = (g / (1.0f + expf(-g))) * u;
}

__global__ void k_moe_gather_pre_f16(const float* __restrict__ x,
                                     const uint16_t* __restrict__ suh,
                                     const int32_t* __restrict__ topk_ids,
                                     uint16_t* __restrict__ xh_f16,
                                     uint32_t T, uint32_t top_k, uint32_t K,
                                     uint32_t e_start, uint32_t e_count,
                                     bool x_per_slot) {
    uint32_t sw = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t slot = blockIdx.x * (blockDim.x >> 5) + sw;
    uint32_t blk = blockIdx.y;
    uint32_t k0 = blk * 128u + lane * 4u;
    if (slot >= T * top_k || k0 >= K) return;
    int32_t e = topk_ids[slot];
    if (e < (int32_t)e_start || e >= (int32_t)(e_start + e_count)) return;
    uint32_t le = (uint32_t)e - e_start;
    uint32_t t = slot / top_k;
    const float* xm = x_per_slot ? (x + (size_t)slot * K + k0) : (x + (size_t)t * K + k0);
    float4 xv = *reinterpret_cast<const float4*>(xm);
    float4 sv = load_h4_as_f4(suh + (size_t)le * K + k0);
    float v0 = xv.x * sv.x, v1 = xv.y * sv.y, v2 = xv.z * sv.z, v3 = xv.w * sv.w;
    subwarp_fwht128_f4(v0, v1, v2, v3, (int)lane);
    store_f4_as_h4(xh_f16 + (size_t)slot * K + k0, v0, v1, v2, v3);
}

template <int BITS_X2>
__global__ void k_exl3_moe_gemv_slot(const uint16_t* __restrict__ xh_f16,
                                     const uint8_t* __restrict__ trellis_base,
                                     uint32_t expert_stride_bytes,
                                     const uint16_t* __restrict__ svh_base,
                                     const int32_t* __restrict__ topk_ids,
                                     float* __restrict__ y_out,
                                     uint32_t slots, uint32_t N, uint32_t K,
                                     uint32_t e_start, uint32_t e_count) {
    uint32_t sw = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t n_blk = blockIdx.x;
    uint32_t slot = blockIdx.y;
    if (slot >= slots) return;
    int32_t e = topk_ids[slot];
    if (e < (int32_t)e_start || e >= (int32_t)(e_start + e_count)) return;
    uint32_t le = (uint32_t)e - e_start;

    const uint32_t* trellis = reinterpret_cast<const uint32_t*>(trellis_base + (size_t)le * expert_stride_bytes);
    const uint16_t* svh = svh_base + (size_t)le * N;
    const uint16_t* xm = xh_f16 + (size_t)slot * K;

    uint32_t tn = n_blk * 8u + sw;
    uint32_t tiles_k = K >> 4;
    uint32_t tiles_n = N >> 4;
    constexpr size_t tile_words = (size_t)BITS_X2 * 4u;
    uint32_t r0 = (lane & 3u) * 2u;
    uint32_t c0 = lane >> 2;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    if (tn < tiles_n) {
        for (uint32_t tk = 0; tk < tiles_k; ++tk) {
            SubwarpTileRegs<BITS_X2> tr;
            tr.load(trellis + ((size_t)tk * tiles_n + tn) * tile_words, lane);
            uint32_t k0 = tk * 16u + r0;
            uint32_t raw_lo = *reinterpret_cast<const uint32_t*>(xm + k0);
            uint32_t raw_hi = *reinterpret_cast<const uint32_t*>(xm + k0 + 8u);
            float2 x01 = __half22float2(*reinterpret_cast<const __half2*>(&raw_lo));
            float2 x23 = __half22float2(*reinterpret_cast<const __half2*>(&raw_hi));
            float d0, d1, d2, d3;
            dq4_mul1_regs<BITS_X2>(tr, (int)(lane * 8u), d0, d1, d2, d3);
            acc0 = fmaf(x01.x, d0, acc0);
            acc0 = fmaf(x01.y, d1, acc0);
            acc0 = fmaf(x23.x, d2, acc0);
            acc0 = fmaf(x23.y, d3, acc0);
            dq4_mul1_regs<BITS_X2>(tr, (int)(lane * 8u + 4u), d0, d1, d2, d3);
            acc1 = fmaf(x01.x, d0, acc1);
            acc1 = fmaf(x01.y, d1, acc1);
            acc1 = fmaf(x23.x, d2, acc1);
            acc1 = fmaf(x23.y, d3, acc1);
        }
    }
    acc0 += __shfl_xor(acc0, 1, 32);
    acc0 += __shfl_xor(acc0, 2, 32);
    acc1 += __shfl_xor(acc1, 1, 32);
    acc1 += __shfl_xor(acc1, 2, 32);

    __shared__ float smem_y[128];
    if ((lane & 3u) == 0u) {
        smem_y[sw * 16u + c0] = acc0;
        smem_y[sw * 16u + c0 + 8u] = acc1;
    }
    __syncthreads();

    if (sw == 0u) {
        uint32_t n0 = n_blk * 128u + lane * 4u;
        if (n0 < N) {
            float v0 = smem_y[lane * 4u + 0u];
            float v1 = smem_y[lane * 4u + 1u];
            float v2 = smem_y[lane * 4u + 2u];
            float v3 = smem_y[lane * 4u + 3u];
            subwarp_fwht128_f4(v0, v1, v2, v3, (int)lane);
            float4 sv = load_h4_as_f4(svh + n0);
            *reinterpret_cast<float4*>(y_out + (size_t)slot * N + n0) =
                make_float4(v0 * sv.x, v1 * sv.y, v2 * sv.z, v3 * sv.w);
        }
    }
}

__global__ void k_moe_weighted_reduce(const float* __restrict__ slot_y,
                                      const int32_t* __restrict__ topk_ids,
                                      const float* __restrict__ topk_w,
                                      float* __restrict__ out_hidden,
                                      uint32_t T, uint32_t top_k, uint32_t N,
                                      uint32_t e_start, uint32_t e_count) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t total = T * N;
    if (idx >= total) return;
    uint32_t t = idx / N;
    uint32_t n = idx - t * N;
    float acc = out_hidden[idx];
    for (uint32_t k = 0; k < top_k; ++k) {
        uint32_t slot = t * top_k + k;
        int32_t e = topk_ids[slot];
        if (e >= (int32_t)e_start && e < (int32_t)(e_start + e_count)) {
            acc = fmaf(topk_w[slot], slot_y[(size_t)slot * N + n], acc);
        }
    }
    out_hidden[idx] = acc;
}

}

void launch_hadamard128_pre(const float* x, const uint16_t* suh_f16, float* xh,
                            uint32_t M, uint32_t K, hipStream_t stream) {
    if (M == 0u || K == 0u) return;
    uint32_t sw = std::min<uint32_t>(8u, M);
    dim3 grid((M + sw - 1u) / sw, K >> 7);
    k_hadamard128_pre_f32<<<grid, sw * 32u, 0, stream>>>(x, suh_f16, xh, M, K);
}

void launch_hadamard128_pre_f16(const float* x, const uint16_t* suh_f16, uint16_t* xh_f16,
                                uint32_t M, uint32_t K, hipStream_t stream) {
    if (M == 0u || K == 0u) return;
    uint32_t sw = std::min<uint32_t>(8u, M);
    dim3 grid((M + sw - 1u) / sw, K >> 7);
    k_hadamard128_pre_f16<<<grid, sw * 32u, 0, stream>>>(x, suh_f16, xh_f16, M, K);
}

void launch_hadamard128_pre_bf16_to_f16(const uint16_t* x_bf16, const uint16_t* suh_f16, uint16_t* xh_f16,
                                        uint32_t M, uint32_t K, hipStream_t stream) {
    if (M == 0u || K == 0u) return;
    uint32_t sw = std::min<uint32_t>(8u, M);
    dim3 grid((M + sw - 1u) / sw, K >> 7);
    k_hadamard128_pre_bf16_to_f16<<<grid, sw * 32u, 0, stream>>>(x_bf16, suh_f16, xh_f16, M, K);
}

void launch_rmsnorm_hadamard128_pre_f16(const float* x, const float* norm_w,
                                        const uint16_t* suh_f16, uint16_t* xh_f16,
                                        float* out_norm,
                                        uint32_t M, uint32_t K, float eps,
                                        hipStream_t stream) {
    if (M == 0u || K == 0u) return;
    uint32_t n_sw = std::min<uint32_t>(8u, std::max<uint32_t>(1u, K >> 7));
    k_rmsnorm_hadamard128_pre_f16<false><<<M, n_sw * 32u, 0, stream>>>(
        x, norm_w, suh_f16, nullptr, xh_f16, nullptr, out_norm, M, K, eps);
}

void launch_rmsnorm_hadamard128_pre_dual_f16(const float* x, const float* norm_w,
                                             const uint16_t* suh_a_f16, const uint16_t* suh_b_f16,
                                             uint16_t* xh_a_f16, uint16_t* xh_b_f16,
                                             float* out_norm,
                                             uint32_t M, uint32_t K, float eps,
                                             hipStream_t stream) {
    if (M == 0u || K == 0u) return;
    uint32_t n_sw = std::min<uint32_t>(8u, std::max<uint32_t>(1u, K >> 7));
    k_rmsnorm_hadamard128_pre_f16<true><<<M, n_sw * 32u, 0, stream>>>(
        x, norm_w, suh_a_f16, suh_b_f16, xh_a_f16, xh_b_f16, out_norm, M, K, eps);
}

void launch_exl3_dequant_f16(const uint8_t* trellis, uint16_t* out_w_nk_f16,
                             uint32_t N, uint32_t K, uint32_t bits_x2,
                             hipStream_t stream, bool n_major) {
    if (N == 0u || K == 0u) return;
    uint32_t n_tiles = (K >> 4) * (N >> 4);
    uint32_t sw = 8u;
    uint32_t blocks = (n_tiles + sw - 1u) / sw;
    const uint32_t* t32 = reinterpret_cast<const uint32_t*>(trellis);
    dispatch_bits_x2(bits_x2, [&]<int BX2>() {
        k_exl3_dequant_f16_nk<BX2><<<blocks, sw * 32u, 0, stream>>>(t32, out_w_nk_f16, N, K, n_major);
    });
}

void launch_exl3_prefill_dense_f16_to_f32(const uint16_t* xh_f16, const uint8_t* trellis,
                                          const uint16_t* svh_f16, float* y,
                                          uint32_t M, uint32_t N, uint32_t K, uint32_t bits_x2,
                                          hipStream_t stream, bool beta_add, bool n_major) {
    if (M == 0u || N == 0u || K == 0u) return;
    auto& sc = get_scratch();
    sc.ensure_blas();
    uint16_t* d_w = sc.ensure_w_f16((size_t)N * K);
    float* d_yh = sc.ensure_yh_f32((size_t)M * N);
    launch_exl3_dequant_f16(trellis, d_w, N, K, bits_x2, stream, n_major);
    check_hipblas(hipblasSetStream(sc.blas, stream), "exl3_setStream");
    float alpha = 1.0f, beta = 0.0f;
    check_hipblas(hipblasGemmEx(
        sc.blas, HIPBLAS_OP_T, HIPBLAS_OP_N,
        (int)N, (int)M, (int)K,
        &alpha,
        d_w, HIP_R_16F, (int)K,
        xh_f16, HIP_R_16F, (int)K,
        &beta,
        d_yh, HIP_R_32F, (int)N,
        HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT), "exl3_prefill_gemm");
    uint32_t sw = std::min<uint32_t>(8u, M);
    dim3 grid((M + sw - 1u) / sw, N >> 7);
    if (beta_add) {
        k_hadamard128_post_svh<false, true><<<grid, sw * 32u, 0, stream>>>(d_yh, svh_f16, y, M, N);
    } else {
        k_hadamard128_post_svh<false, false><<<grid, sw * 32u, 0, stream>>>(d_yh, svh_f16, y, M, N);
    }
}

void launch_exl3_prefill_dense_f16_to_bf16(const uint16_t* xh_f16, const uint8_t* trellis,
                                           const uint16_t* svh_f16, uint16_t* y_bf16,
                                           uint32_t M, uint32_t N, uint32_t K, uint32_t bits_x2,
                                           hipStream_t stream, bool beta_add, bool n_major) {
    if (M == 0u || N == 0u || K == 0u) return;
    auto& sc = get_scratch();
    sc.ensure_blas();
    uint16_t* d_w = sc.ensure_w_f16((size_t)N * K);
    float* d_yh = sc.ensure_yh_f32((size_t)M * N);
    launch_exl3_dequant_f16(trellis, d_w, N, K, bits_x2, stream, n_major);
    check_hipblas(hipblasSetStream(sc.blas, stream), "exl3_setStream_bf16");
    float alpha = 1.0f, beta = 0.0f;
    check_hipblas(hipblasGemmEx(
        sc.blas, HIPBLAS_OP_T, HIPBLAS_OP_N,
        (int)N, (int)M, (int)K,
        &alpha,
        d_w, HIP_R_16F, (int)K,
        xh_f16, HIP_R_16F, (int)K,
        &beta,
        d_yh, HIP_R_32F, (int)N,
        HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT), "exl3_prefill_gemm_bf16");
    uint32_t sw = std::min<uint32_t>(8u, M);
    dim3 grid((M + sw - 1u) / sw, N >> 7);
    if (beta_add) {
        k_hadamard128_post_svh<true, true><<<grid, sw * 32u, 0, stream>>>(d_yh, svh_f16, y_bf16, M, N);
    } else {
        k_hadamard128_post_svh<true, false><<<grid, sw * 32u, 0, stream>>>(d_yh, svh_f16, y_bf16, M, N);
    }
}

void launch_exl3_gemv_from_xh_f16(const uint16_t* xh_f16, const uint8_t* trellis,
                                  const uint16_t* svh_f16, float* y,
                                  uint32_t M, uint32_t N, uint32_t K, uint32_t bits_x2,
                                  hipStream_t stream, bool n_major) {
    if (M == 0u || N == 0u || K == 0u) return;
    if (M >= 16u) {
        launch_exl3_prefill_dense_f16_to_f32(xh_f16, trellis, svh_f16, y, M, N, K, bits_x2, stream, false, n_major);
        return;
    }
    dim3 grid((N + 127u) >> 7, M);
    const uint32_t* t32 = reinterpret_cast<const uint32_t*>(trellis);
    dispatch_bits_x2(bits_x2, [&]<int BX2>() {
        k_exl3_gemv_from_xh_f16<BX2><<<grid, 256u, 0, stream>>>(xh_f16, t32, svh_f16, y, M, N, K, n_major);
    });
}

void launch_exl3_gemv(const float* x, const uint8_t* trellis,
                      const uint16_t* suh_f16, const uint16_t* svh_f16,
                      float* xh_scratch, float* y,
                      uint32_t M, uint32_t N, uint32_t K, uint32_t bits_x2,
                      hipStream_t stream, bool n_major) {
    if (M == 0u || N == 0u || K == 0u) return;
    uint16_t* xh_f16 = xh_scratch ? reinterpret_cast<uint16_t*>(xh_scratch)
                                  : get_scratch().ensure_xh_f16((size_t)M * K);
    launch_hadamard128_pre_f16(x, suh_f16, xh_f16, M, K, stream);
    launch_exl3_gemv_from_xh_f16(xh_f16, trellis, svh_f16, y, M, N, K, bits_x2, stream, n_major);
}

void launch_exl3_gemv_to_bf16(const float* x, const uint8_t* trellis,
                              const uint16_t* suh_f16, const uint16_t* svh_f16,
                              float* xh_scratch, float* y_f32_scratch, uint16_t* y_bf16,
                              uint32_t M, uint32_t N, uint32_t K, uint32_t bits_x2,
                              hipStream_t stream, bool n_major) {
    if (M == 0u || N == 0u || K == 0u) return;
    if (M >= 16u) {
        uint16_t* xh_f16 = xh_scratch ? reinterpret_cast<uint16_t*>(xh_scratch)
                                      : get_scratch().ensure_xh_f16((size_t)M * K);
        launch_hadamard128_pre_f16(x, suh_f16, xh_f16, M, K, stream);
        launch_exl3_prefill_dense_f16_to_bf16(xh_f16, trellis, svh_f16, y_bf16, M, N, K, bits_x2, stream, false, n_major);
        return;
    }
    launch_exl3_gemv(x, trellis, suh_f16, svh_f16, xh_scratch, y_f32_scratch, M, N, K, bits_x2, stream, n_major);
    size_t total = (size_t)M * N;
    k_f32_to_bf16<<<(uint32_t)((total + 255u) / 256u), 256u, 0, stream>>>(y_f32_scratch, y_bf16, total);
}

void launch_exl3_swiglu(const float* gate, const float* up, float* out,
                        uint32_t n, float clamp, hipStream_t stream) {
    if (n == 0u) return;
    k_exl3_swiglu<<<(n + 255u) / 256u, 256u, 0, stream>>>(gate, up, out, n, clamp);
}

void launch_exl3_dense_gate_up_swiglu(const float* x,
                                      const uint8_t* gate_trellis, const uint16_t* gate_suh, const uint16_t* gate_svh, uint32_t gate_bits_x2,
                                      const uint8_t* up_trellis, const uint16_t* up_suh, const uint16_t* up_svh, uint32_t up_bits_x2,
                                      float* xh_scratch, float* gate_tmp, float* up_tmp, float* out_act,
                                      uint32_t M, uint32_t N, uint32_t K, float clamp, hipStream_t stream,
                                      bool n_major) {
    if (M == 0u || N == 0u || K == 0u) return;
    launch_exl3_gemv(x, gate_trellis, gate_suh, gate_svh, xh_scratch, gate_tmp, M, N, K, gate_bits_x2, stream, n_major);
    launch_exl3_gemv(x, up_trellis, up_suh, up_svh, xh_scratch, up_tmp, M, N, K, up_bits_x2, stream, n_major);
    launch_exl3_swiglu(gate_tmp, up_tmp, out_act, M * N, clamp, stream);
}

void launch_exl3_grouped_gemv(const float* x, const uint8_t* trellis,
                              const uint16_t* suh_f16, const uint16_t* svh_f16,
                              float* xh_scratch, float* y,
                              uint32_t M, uint32_t groups, uint32_t N, uint32_t K,
                              uint32_t bits_x2, uint32_t group_stride_bytes,
                              hipStream_t stream) {
    if (M == 0u || groups == 0u || N == 0u || K == 0u) return;
    auto& sc = get_scratch();
    uint16_t* xh_f16 = xh_scratch ? reinterpret_cast<uint16_t*>(xh_scratch)
                                  : sc.ensure_xh_f16((size_t)M * K);
    float* tmp_y = sc.ensure_moe_tmp((size_t)M * N);
    for (uint32_t g = 0; g < groups; ++g) {
        const uint8_t* tg = trellis + (size_t)g * group_stride_bytes;
        const uint16_t* su_g = suh_f16 + (size_t)g * K;
        const uint16_t* sv_g = svh_f16 + (size_t)g * N;
        if (groups == 1u) {
            launch_hadamard128_pre_f16(x, su_g, xh_f16, M, K, stream);
            launch_exl3_gemv_from_xh_f16(xh_f16, tg, sv_g, y, M, N, K, bits_x2, stream, false);
        } else {
            for (uint32_t m = 0; m < M; ++m) {
                launch_hadamard128_pre_f16(x + ((size_t)m * groups + g) * K, su_g, xh_f16 + (size_t)m * K, 1u, K, stream);
            }
            launch_exl3_gemv_from_xh_f16(xh_f16, tg, sv_g, tmp_y, M, N, K, bits_x2, stream, false);
            for (uint32_t m = 0; m < M; ++m) {
                (void)hipMemcpyAsync(y + ((size_t)m * groups + g) * N, tmp_y + (size_t)m * N,
                                     (size_t)N * sizeof(float), hipMemcpyDeviceToDevice, stream);
            }
        }
    }
}

void launch_exl3_moe_gate_up_swiglu(const float* x,
                                    const uint8_t* gate_trellis, const uint16_t* gate_suh, const uint16_t* gate_svh,
                                    uint32_t gate_bits_x2, uint32_t gate_stride_bytes,
                                    const uint8_t* up_trellis, const uint16_t* up_suh, const uint16_t* up_svh,
                                    uint32_t up_bits_x2, uint32_t up_stride_bytes,
                                    const int32_t* topk_ids,
                                    float* xh_scratch, float* out_act,
                                    uint32_t T, uint32_t top_k, uint32_t N, uint32_t K,
                                    uint32_t e_start, uint32_t e_count, float clamp,
                                    hipStream_t stream,
                                    float* gate_tmp, float* up_tmp) {
    uint32_t slots = T * top_k;
    if (slots == 0u || N == 0u || K == 0u || e_count == 0u) return;
    auto& sc = get_scratch();
    uint16_t* xh_f16 = xh_scratch ? reinterpret_cast<uint16_t*>(xh_scratch)
                                  : sc.ensure_xh_f16((size_t)slots * K);
    float* gt = gate_tmp;
    float* ut = up_tmp;
    if (!gt || !ut) {
        float* buf = sc.ensure_moe_tmp(2u * (size_t)slots * N);
        gt = buf;
        ut = buf + (size_t)slots * N;
    }

    uint32_t sw = std::min<uint32_t>(8u, slots);
    dim3 pre_grid((slots + sw - 1u) / sw, K >> 7);
    dim3 gemv_grid((N + 127u) >> 7, slots);

    k_moe_gather_pre_f16<<<pre_grid, sw * 32u, 0, stream>>>(
        x, gate_suh, topk_ids, xh_f16, T, top_k, K, e_start, e_count, false);
    dispatch_bits_x2(gate_bits_x2, [&]<int BX2>() {
        k_exl3_moe_gemv_slot<BX2><<<gemv_grid, 256u, 0, stream>>>(
            xh_f16, gate_trellis, gate_stride_bytes, gate_svh, topk_ids, gt, slots, N, K, e_start, e_count);
    });

    k_moe_gather_pre_f16<<<pre_grid, sw * 32u, 0, stream>>>(
        x, up_suh, topk_ids, xh_f16, T, top_k, K, e_start, e_count, false);
    dispatch_bits_x2(up_bits_x2, [&]<int BX2>() {
        k_exl3_moe_gemv_slot<BX2><<<gemv_grid, 256u, 0, stream>>>(
            xh_f16, up_trellis, up_stride_bytes, up_svh, topk_ids, ut, slots, N, K, e_start, e_count);
    });

    launch_exl3_swiglu(gt, ut, out_act, slots * N, clamp, stream);
}

void launch_exl3_moe_down_accum(const float* act,
                                const uint8_t* down_trellis, const uint16_t* down_suh, const uint16_t* down_svh,
                                uint32_t down_bits_x2, uint32_t down_stride_bytes,
                                const int32_t* topk_ids, const float* topk_w,
                                float* xh_scratch, float* out_hidden,
                                uint32_t T, uint32_t top_k, uint32_t N, uint32_t K,
                                uint32_t e_start, uint32_t e_count,
                                hipStream_t stream) {
    uint32_t slots = T * top_k;
    if (slots == 0u || N == 0u || K == 0u || e_count == 0u) return;
    auto& sc = get_scratch();
    uint16_t* xh_f16 = xh_scratch ? reinterpret_cast<uint16_t*>(xh_scratch)
                                  : sc.ensure_xh_f16((size_t)slots * K);
    float* slot_y = sc.ensure_moe_tmp((size_t)slots * N);

    uint32_t sw = std::min<uint32_t>(8u, slots);
    dim3 pre_grid((slots + sw - 1u) / sw, K >> 7);
    dim3 gemv_grid((N + 127u) >> 7, slots);

    k_moe_gather_pre_f16<<<pre_grid, sw * 32u, 0, stream>>>(
        act, down_suh, topk_ids, xh_f16, T, top_k, K, e_start, e_count, true);
    dispatch_bits_x2(down_bits_x2, [&]<int BX2>() {
        k_exl3_moe_gemv_slot<BX2><<<gemv_grid, 256u, 0, stream>>>(
            xh_f16, down_trellis, down_stride_bytes, down_svh, topk_ids, slot_y, slots, N, K, e_start, e_count);
    });

    uint32_t total = T * N;
    k_moe_weighted_reduce<<<(total + 255u) / 256u, 256u, 0, stream>>>(
        slot_y, topk_ids, topk_w, out_hidden, T, top_k, N, e_start, e_count);
}

void release_exl3_rocm_scratch() {
    std::lock_guard<std::mutex> lk(g_scratch_mu);
    for (auto& kv : g_scratch_by_dev) kv.second.release();
    g_scratch_by_dev.clear();
}

}
}
