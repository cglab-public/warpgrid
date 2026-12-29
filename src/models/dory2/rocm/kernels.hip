#include "models/dory2/rocm/kernels.hpp"
#include <algorithm>
#include <cmath>

namespace ink::dory2_rocm {

namespace {

__device__ __forceinline__ float r_bf16_to_f32(hip_bfloat16 v) {
    return static_cast<float>(v);
}

__device__ __forceinline__ hip_bfloat16 r_f32_to_bf16(float v) {
    return hip_bfloat16(v);
}

__device__ __forceinline__ float2 r_bf16x2_u32_to_f32x2(uint32_t u) {
    return make_float2(__uint_as_float((u & 0xFFFFu) << 16u), __uint_as_float(u & 0xFFFF0000u));
}

__device__ __forceinline__ uint32_t r_pack_bf16x2(float a, float b) {
    hip_bfloat16 ba(a), bb(b);
    return static_cast<uint32_t>(ba.data) | (static_cast<uint32_t>(bb.data) << 16u);
}

__device__ __forceinline__ float r_fp8_e4m3(uint8_t b) {
#if defined(__gfx950__)
    if ((b & 0x7Fu) == 0x7Fu) return 0.0f;
    return __builtin_amdgcn_cvt_f32_fp8(static_cast<uint32_t>(b), 0);
#else
    uint32_t u = static_cast<uint32_t>(b);
    uint32_t ab = u & 0x7Fu;
    uint32_t sign = (u & 0x80u) << 24u;
    if (ab == 0x7Fu) return 0.0f;
    if (ab < 8u) {
        float sub = static_cast<float>(ab) * 0.001953125f;
        return __uint_as_float(__float_as_uint(sub) | sign);
    }
    uint32_t exp = (ab >> 3u) + 120u;
    uint32_t mant = (ab & 7u) << 20u;
    return __uint_as_float(sign | (exp << 23u) | mant);
#endif
}

__device__ __forceinline__ float2 r_fp8x2_e4m3(uint16_t raw2) {
    return make_float2(r_fp8_e4m3(static_cast<uint8_t>(raw2 & 0xFFu)),
                       r_fp8_e4m3(static_cast<uint8_t>(raw2 >> 8u)));
}

__device__ __forceinline__ uint8_t r_f32_to_fp8_e4m3(float v) {
    v = fminf(fmaxf(v, -448.0f), 448.0f);
#if defined(__gfx950__)
    uint32_t pk = __builtin_amdgcn_cvt_pk_fp8_f32(v, v, 0, false);
    return static_cast<uint8_t>(pk & 0xFFu);
#else
    uint32_t bits = __float_as_uint(v);
    uint32_t sign = (bits >> 24u) & 0x80u;
    int exp = static_cast<int>((bits >> 23u) & 0xFFu) - 127 + 7;
    uint32_t mant = bits & 0x7FFFFFu;
    if (exp <= 0) {
        int shift = 1 - exp;
        if (shift > 4) return static_cast<uint8_t>(sign);
        uint32_t m = (0x800000u | mant) >> (20 + shift);
        return static_cast<uint8_t>(sign | (m & 0x7u));
    }
    if (exp > 15) return static_cast<uint8_t>(sign | 0x7Eu);
    uint32_t m = (mant + (1u << 19u)) >> 20u;
    if (m >= 8u) {
        m = 0u;
        exp++;
    }
    if (exp > 15 || (exp == 15 && m >= 7u)) return static_cast<uint8_t>(sign | 0x7Eu);
    return static_cast<uint8_t>(sign | (static_cast<uint32_t>(exp) << 3u) | (m & 0x7u));
#endif
}

using r_f32x2_t = float __attribute__((ext_vector_type(2)));
using r_u32x4_t = uint32_t __attribute__((ext_vector_type(4)));
using r_u32x2_t = uint32_t __attribute__((ext_vector_type(2)));

__device__ __forceinline__ uint4 r_nt_load_u4(const uint4* p) {
    return *p;
}

__device__ __forceinline__ uint2 r_nt_load_u2(const uint2* p) {
    return *p;
}

__device__ __forceinline__ float r_dot8_e2m1_f32(uint32_t w, float2 a0, float2 a1, float2 a2, float2 a3) {
#if defined(__gfx950__)
    r_f32x2_t acc = {0.0f, 0.0f};
    acc += r_f32x2_t{a0.x, a0.y} * __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w, 1.0f, 0);
    acc += r_f32x2_t{a1.x, a1.y} * __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w, 1.0f, 1);
    acc += r_f32x2_t{a2.x, a2.y} * __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w, 1.0f, 2);
    acc += r_f32x2_t{a3.x, a3.y} * __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w, 1.0f, 3);
    return acc[0] + acc[1];
#elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
      defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || \
      defined(__gfx1152__) || defined(__gfx1153__) || defined(__gfx11_generic__) || \
      defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12_generic__)
    constexpr uint32_t lo0 = 0xC0800000u;
    constexpr uint32_t lo1 = 0xC0804000u;
    constexpr uint32_t hi0 = 0x3F3F3F00u;
    constexpr uint32_t hi1 = 0x40404040u;
    const uint32_t even = w & 0x07070707u;
    const uint32_t odd  = (w >> 4u) & 0x07070707u;
    const uint32_t le = __builtin_amdgcn_perm(lo1, lo0, even);
    const uint32_t lo = __builtin_amdgcn_perm(lo1, lo0, odd);
    const uint32_t he = __builtin_amdgcn_perm(hi1, hi0, even) ^ ((w << 4u) & 0x80808080u);
    const uint32_t ho = __builtin_amdgcn_perm(hi1, hi0, odd) ^ (w & 0x80808080u);
    const uint32_t e01 = __builtin_amdgcn_perm(he, le, 0x05010400u);
    const uint32_t e23 = __builtin_amdgcn_perm(he, le, 0x07030602u);
    const uint32_t o01 = __builtin_amdgcn_perm(ho, lo, 0x05010400u);
    const uint32_t o23 = __builtin_amdgcn_perm(ho, lo, 0x07030602u);
    float acc = 0.0f;
    acc = fmaf(a0.x, __uint_as_float((e01 & 0xFFFFu) << 16u), acc);
    acc = fmaf(a0.y, __uint_as_float((o01 & 0xFFFFu) << 16u), acc);
    acc = fmaf(a1.x, __uint_as_float(e01 & 0xFFFF0000u), acc);
    acc = fmaf(a1.y, __uint_as_float(o01 & 0xFFFF0000u), acc);
    acc = fmaf(a2.x, __uint_as_float((e23 & 0xFFFFu) << 16u), acc);
    acc = fmaf(a2.y, __uint_as_float((o23 & 0xFFFFu) << 16u), acc);
    acc = fmaf(a3.x, __uint_as_float(e23 & 0xFFFF0000u), acc);
    acc = fmaf(a3.y, __uint_as_float(o23 & 0xFFFF0000u), acc);
    return acc;
#else
    auto e2m1 = [](uint32_t nib) {
        uint32_t mag2 = (0xC8643210u >> ((nib & 7u) << 2u)) & 0xFu;
        float v = static_cast<float>(mag2) * 0.5f;
        return __uint_as_float(__float_as_uint(v) | ((nib & 8u) << 28u));
    };
    float acc = fmaf(a0.x, e2m1(w), a0.y * e2m1(w >> 4u));
    acc = fmaf(a1.x, e2m1(w >> 8u), fmaf(a1.y, e2m1(w >> 12u), acc));
    acc = fmaf(a2.x, e2m1(w >> 16u), fmaf(a2.y, e2m1(w >> 20u), acc));
    acc = fmaf(a3.x, e2m1(w >> 24u), fmaf(a3.y, e2m1(w >> 28u), acc));
    return acc;
#endif
}

__device__ __forceinline__ void r_unpack8_e2m1_f32(uint32_t w, float* out) {
#if defined(__gfx950__)
    r_f32x2_t p0 = __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w, 1.0f, 0);
    r_f32x2_t p1 = __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w, 1.0f, 1);
    r_f32x2_t p2 = __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w, 1.0f, 2);
    r_f32x2_t p3 = __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w, 1.0f, 3);
    out[0] = p0[0]; out[1] = p0[1];
    out[2] = p1[0]; out[3] = p1[1];
    out[4] = p2[0]; out[5] = p2[1];
    out[6] = p3[0]; out[7] = p3[1];
#elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
      defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || \
      defined(__gfx1152__) || defined(__gfx1153__) || defined(__gfx11_generic__) || \
      defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12_generic__)
    constexpr uint32_t lo0 = 0xC0800000u;
    constexpr uint32_t lo1 = 0xC0804000u;
    constexpr uint32_t hi0 = 0x3F3F3F00u;
    constexpr uint32_t hi1 = 0x40404040u;
    const uint32_t even = w & 0x07070707u;
    const uint32_t odd  = (w >> 4u) & 0x07070707u;
    const uint32_t le = __builtin_amdgcn_perm(lo1, lo0, even);
    const uint32_t lo = __builtin_amdgcn_perm(lo1, lo0, odd);
    const uint32_t he = __builtin_amdgcn_perm(hi1, hi0, even) ^ ((w << 4u) & 0x80808080u);
    const uint32_t ho = __builtin_amdgcn_perm(hi1, hi0, odd) ^ (w & 0x80808080u);
    const uint32_t e01 = __builtin_amdgcn_perm(he, le, 0x05010400u);
    const uint32_t e23 = __builtin_amdgcn_perm(he, le, 0x07030602u);
    const uint32_t o01 = __builtin_amdgcn_perm(ho, lo, 0x05010400u);
    const uint32_t o23 = __builtin_amdgcn_perm(ho, lo, 0x07030602u);
    out[0] = __uint_as_float((e01 & 0xFFFFu) << 16u);
    out[1] = __uint_as_float((o01 & 0xFFFFu) << 16u);
    out[2] = __uint_as_float(e01 & 0xFFFF0000u);
    out[3] = __uint_as_float(o01 & 0xFFFF0000u);
    out[4] = __uint_as_float((e23 & 0xFFFFu) << 16u);
    out[5] = __uint_as_float((o23 & 0xFFFFu) << 16u);
    out[6] = __uint_as_float(e23 & 0xFFFF0000u);
    out[7] = __uint_as_float(o23 & 0xFFFF0000u);
#else
    for (int i = 0; i < 8; ++i) {
        uint32_t nib = (w >> (i * 4)) & 0xFu;
        uint32_t mag2 = (0xC8643210u >> ((nib & 7u) << 2u)) & 0xFu;
        float v = static_cast<float>(mag2) * 0.5f;
        out[i] = __uint_as_float(__float_as_uint(v) | ((nib & 8u) << 28u));
    }
#endif
}

__device__ __forceinline__ float dot16_bf16_fp8_lut(const float* s_lut, uint4 bw,
                                                    float2 a0, float2 a1, float2 a2, float2 a3,
                                                    float2 a4, float2 a5, float2 a6, float2 a7) {
    uint32_t u0 = bw.x, u1 = bw.y, u2 = bw.z, u3 = bw.w;
    float d = fmaf(a0.x, s_lut[u0 & 0xFFu], a0.y * s_lut[(u0 >> 8u) & 0xFFu]);
    d = fmaf(a1.x, s_lut[(u0 >> 16u) & 0xFFu], fmaf(a1.y, s_lut[u0 >> 24u], d));
    d = fmaf(a2.x, s_lut[u1 & 0xFFu], fmaf(a2.y, s_lut[(u1 >> 8u) & 0xFFu], d));
    d = fmaf(a3.x, s_lut[(u1 >> 16u) & 0xFFu], fmaf(a3.y, s_lut[u1 >> 24u], d));
    d = fmaf(a4.x, s_lut[u2 & 0xFFu], fmaf(a4.y, s_lut[(u2 >> 8u) & 0xFFu], d));
    d = fmaf(a5.x, s_lut[(u2 >> 16u) & 0xFFu], fmaf(a5.y, s_lut[u2 >> 24u], d));
    d = fmaf(a6.x, s_lut[u3 & 0xFFu], fmaf(a6.y, s_lut[(u3 >> 8u) & 0xFFu], d));
    d = fmaf(a7.x, s_lut[(u3 >> 16u) & 0xFFu], fmaf(a7.y, s_lut[u3 >> 24u], d));
    return d;
}

__device__ __forceinline__ float r_silu(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float r_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float r_softplus(float x) {
    return (x <= 20.0f) ? log1pf(expf(x)) : x;
}

__device__ __forceinline__ float r_ue8m0(uint8_t e) {
    if (e == 255u) return 0.0f;
    return __uint_as_float(static_cast<uint32_t>(e) << 23u);
}

__device__ __forceinline__ float subwarp32_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down(v, off, 32);
    return __shfl(v, 0, 32);
}

__device__ __forceinline__ float subwarp32_max(float v) {
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor(v, off, 32));
    return v;
}

__device__ __forceinline__ float block_sum(float v, float* smem) {
    int tid = threadIdx.x;
    int lane = tid & (warpSize - 1);
    int wid = tid / warpSize;
    int nwarps = (blockDim.x + warpSize - 1) / warpSize;
    for (int off = warpSize >> 1; off > 0; off >>= 1) v += __shfl_down(v, off);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    if (wid == 0) {
        float tot = (lane < nwarps) ? smem[lane] : 0.0f;
        for (int off = warpSize >> 1; off > 0; off >>= 1) tot += __shfl_down(tot, off);
        if (lane == 0) smem[0] = tot;
    }
    __syncthreads();
    float res = smem[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ void store_linear(
    float acc, int n, int t, int out_stride, int out_col_off,
    const hip_bfloat16* bias, const hip_bfloat16* gate,
    hip_bfloat16* y_bf, float* y_f32, int apply_relu2, int out_fp32, int add_residual) {
    if (bias) acc += r_bf16_to_f32(bias[n]);
    if (apply_relu2) {
        acc = fmaxf(acc, 0.0f);
        acc *= acc;
    }
    if (gate) acc = r_bf16_to_f32(r_f32_to_bf16(acc)) * r_bf16_to_f32(gate[n]);
    int64_t dst = static_cast<int64_t>(t) * out_stride + out_col_off + n;
    if (out_fp32) {
        y_f32[dst] = acc;
    } else if (add_residual) {
        y_bf[dst] = r_f32_to_bf16(r_bf16_to_f32(y_bf[dst]) + acc);
    } else {
        y_bf[dst] = r_f32_to_bf16(acc);
    }
}

__device__ __forceinline__ float dot16_bf16_fp4_vec(
    uint2 bw, float2 a0, float2 a1, float2 a2, float2 a3,
    float2 a4, float2 a5, float2 a6, float2 a7) {
    return r_dot8_e2m1_f32(bw.x, a0, a1, a2, a3) + r_dot8_e2m1_f32(bw.y, a4, a5, a6, a7);
}

__global__ void k_embed_rows(const int32_t* ids, const hip_bfloat16* table, hip_bfloat16* out, int T, int D) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (d >= D || t >= T) return;
    int32_t id = ids[t];
    out[static_cast<int64_t>(t) * D + d] = table[static_cast<int64_t>(id) * D + d];
}

__global__ void k_copy2_bf16(const hip_bfloat16* src, hip_bfloat16* dst0, hip_bfloat16* dst1, int T, int D) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (d >= D || t >= T) return;
    int64_t idx = static_cast<int64_t>(t) * D + d;
    hip_bfloat16 v = src[idx];
    dst0[idx] = v;
    dst1[idx] = v;
}

__global__ void k_add_copy_bf16(const hip_bfloat16* a, const hip_bfloat16* b, hip_bfloat16* dst0, hip_bfloat16* dst1, int T, int D) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (d >= D || t >= T) return;
    int64_t idx = static_cast<int64_t>(t) * D + d;
    hip_bfloat16 v = r_f32_to_bf16(r_bf16_to_f32(a[idx]) + r_bf16_to_f32(b[idx]));
    dst0[idx] = v;
    dst1[idx] = v;
}

__global__ void k_argmax_f32(const float* logits, int32_t* out_ids, int T, int V) {
    __shared__ float sv[32];
    __shared__ int32_t si[32];
    int row = blockIdx.x;
    if (row >= T) return;
    const float* lr = logits + static_cast<int64_t>(row) * V;
    int tid = threadIdx.x;
    float bv = -INFINITY;
    int32_t bi = 0;
    for (int i = tid; i < V; i += blockDim.x) {
        float v = lr[i];
        if (v > bv) {
            bv = v;
            bi = i;
        }
    }
    for (int off = warpSize >> 1; off > 0; off >>= 1) {
        float ov = __shfl_down(bv, off);
        int32_t oi = __shfl_down(bi, off);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
    int wid = tid / warpSize;
    int lane = tid & (warpSize - 1);
    if (lane == 0) {
        sv[wid] = bv;
        si[wid] = bi;
    }
    __syncthreads();
    if (wid == 0) {
        int nw = (blockDim.x + warpSize - 1) / warpSize;
        float v = (lane < nw) ? sv[lane] : -INFINITY;
        int32_t idx = (lane < nw) ? si[lane] : 0;
        for (int off = warpSize >> 1; off > 0; off >>= 1) {
            float ov = __shfl_down(v, off);
            int32_t oi = __shfl_down(idx, off);
            if (ov > v || (ov == v && oi < idx)) {
                v = ov;
                idx = oi;
            }
        }
        if (lane == 0) out_ids[row] = idx;
    }
}

__global__ void k_dequant_mxfp8_to_bf16(const uint8_t* w_fp8, const uint8_t* w_sc, hip_bfloat16* out, int N, int K) {
    __shared__ float s_lut[256];
    s_lut[threadIdx.x] = r_fp8_e4m3(static_cast<uint8_t>(threadIdx.x));
    __syncthreads();
    int64_t vec_idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total_vecs = (static_cast<int64_t>(N) * K) >> 4;
    if (vec_idx >= total_vecs) return;
    int k_vecs = K >> 4;
    int n = static_cast<int>(vec_idx / k_vecs);
    int kv = static_cast<int>(vec_idx - static_cast<int64_t>(n) * k_vecs);
    float sc = r_ue8m0(w_sc[static_cast<int64_t>(n) * (K >> 5) + (kv >> 1)]);
    uint4 bw = r_nt_load_u4(reinterpret_cast<const uint4*>(w_fp8) + vec_idx);
    uint32_t ws[4] = {bw.x, bw.y, bw.z, bw.w};
    uint32_t* dst = reinterpret_cast<uint32_t*>(out) + vec_idx * 8;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t w = ws[i];
        dst[i * 2 + 0] = r_pack_bf16x2(s_lut[w & 0xFFu] * sc, s_lut[(w >> 8u) & 0xFFu] * sc);
        dst[i * 2 + 1] = r_pack_bf16x2(s_lut[(w >> 16u) & 0xFFu] * sc, s_lut[w >> 24u] * sc);
    }
}

__global__ void k_dequant_nvfp4_to_bf16(const uint8_t* w_pk, const uint8_t* w_sc, float scale2, hip_bfloat16* out, int N, int K) {
    __shared__ float s_lut[256];
    s_lut[threadIdx.x] = r_fp8_e4m3(static_cast<uint8_t>(threadIdx.x));
    __syncthreads();
    int64_t blk_idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total_blks = (static_cast<int64_t>(N) * K) >> 4;
    if (blk_idx >= total_blks) return;
    float sc = s_lut[w_sc[blk_idx]] * scale2;
    uint2 bw = r_nt_load_u2(reinterpret_cast<const uint2*>(w_pk) + blk_idx);
    float f[16];
    r_unpack8_e2m1_f32(bw.x, f);
    r_unpack8_e2m1_f32(bw.y, f + 8);
    uint32_t* dst = reinterpret_cast<uint32_t*>(out) + blk_idx * 8;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        dst[i] = r_pack_bf16x2(f[i * 2] * sc, f[i * 2 + 1] * sc);
    }
}

__global__ void k_linear_epilogue_bf16(const hip_bfloat16* src, const hip_bfloat16* bias, const hip_bfloat16* gate,
                                       hip_bfloat16* y_bf, float* y_f32, int T, int N, int out_stride, int out_col_off,
                                       int apply_relu2, int out_fp32, int add_residual) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (n >= N || t >= T) return;
    float acc = r_bf16_to_f32(src[static_cast<int64_t>(t) * N + n]);
    store_linear(acc, n, t, out_stride, out_col_off, bias, gate, y_bf, y_f32, apply_relu2, out_fp32, add_residual);
}

__global__ void k_bf16_linear(const hip_bfloat16* x, const hip_bfloat16* w, const hip_bfloat16* bias, const hip_bfloat16* gate,
                              hip_bfloat16* y_bf, float* y_f32, int T, int N, int K,
                              int out_stride, int out_col_off, int apply_relu2, int out_fp32, int add_residual) {
    int grp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n0 = (blockIdx.x * 4 + grp) * 2;
    int t = blockIdx.y;
    if (n0 >= N || t >= T) return;
    bool ok1 = (n0 + 1) < N;
    const hip_bfloat16* xr = x + static_cast<int64_t>(t) * K;
    const hip_bfloat16* w0 = w + static_cast<int64_t>(n0) * K;
    const hip_bfloat16* w1 = ok1 ? (w0 + K) : w0;
    float acc0 = 0.0f, acc1 = 0.0f;
    int k8 = K >> 3;
    const uint4* x8 = reinterpret_cast<const uint4*>(xr);
    const uint4* w0_8 = reinterpret_cast<const uint4*>(w0);
    const uint4* w1_8 = reinterpret_cast<const uint4*>(w1);
    for (int i = lane; i < k8; i += 32) {
        uint4 xv = x8[i];
        float2 x0 = r_bf16x2_u32_to_f32x2(xv.x);
        float2 x1 = r_bf16x2_u32_to_f32x2(xv.y);
        float2 x2 = r_bf16x2_u32_to_f32x2(xv.z);
        float2 x3 = r_bf16x2_u32_to_f32x2(xv.w);
        uint4 v0 = r_nt_load_u4(w0_8 + i);
        float2 wf0 = r_bf16x2_u32_to_f32x2(v0.x);
        float2 wf1 = r_bf16x2_u32_to_f32x2(v0.y);
        float2 wf2 = r_bf16x2_u32_to_f32x2(v0.z);
        float2 wf3 = r_bf16x2_u32_to_f32x2(v0.w);
        acc0 = fmaf(x0.x, wf0.x, fmaf(x0.y, wf0.y, acc0));
        acc0 = fmaf(x1.x, wf1.x, fmaf(x1.y, wf1.y, acc0));
        acc0 = fmaf(x2.x, wf2.x, fmaf(x2.y, wf2.y, acc0));
        acc0 = fmaf(x3.x, wf3.x, fmaf(x3.y, wf3.y, acc0));
        if (ok1) {
            uint4 v1 = r_nt_load_u4(w1_8 + i);
            float2 pf0 = r_bf16x2_u32_to_f32x2(v1.x);
            float2 pf1 = r_bf16x2_u32_to_f32x2(v1.y);
            float2 pf2 = r_bf16x2_u32_to_f32x2(v1.z);
            float2 pf3 = r_bf16x2_u32_to_f32x2(v1.w);
            acc1 = fmaf(x0.x, pf0.x, fmaf(x0.y, pf0.y, acc1));
            acc1 = fmaf(x1.x, pf1.x, fmaf(x1.y, pf1.y, acc1));
            acc1 = fmaf(x2.x, pf2.x, fmaf(x2.y, pf2.y, acc1));
            acc1 = fmaf(x3.x, pf3.x, fmaf(x3.y, pf3.y, acc1));
        }
    }
    for (int k = (k8 << 3) + lane; k < K; k += 32) {
        float xv = r_bf16_to_f32(xr[k]);
        acc0 = fmaf(xv, r_bf16_to_f32(w0[k]), acc0);
        if (ok1) acc1 = fmaf(xv, r_bf16_to_f32(w1[k]), acc1);
    }
    acc0 = subwarp32_sum(acc0);
    acc1 = subwarp32_sum(acc1);
    if (lane == 0) {
        store_linear(acc0, n0, t, out_stride, out_col_off, bias, gate, y_bf, y_f32, apply_relu2, out_fp32, add_residual);
        if (ok1) store_linear(acc1, n0 + 1, t, out_stride, out_col_off, bias, gate, y_bf, y_f32, apply_relu2, out_fp32, add_residual);
    }
}

__global__ void k_bf16_linear_t4(const hip_bfloat16* x, const hip_bfloat16* w, const hip_bfloat16* bias, const hip_bfloat16* gate,
                                 hip_bfloat16* y_bf, float* y_f32, int T, int N, int K,
                                 int out_stride, int out_col_off, int apply_relu2, int out_fp32, int add_residual) {
    int grp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n = blockIdx.x * 4 + grp;
    int t0 = blockIdx.y * 4;
    if (n >= N || t0 >= T) return;
    bool ok1 = (t0 + 1) < T;
    bool ok2 = (t0 + 2) < T;
    bool ok3 = (t0 + 3) < T;
    const hip_bfloat16* wr = w + static_cast<int64_t>(n) * K;
    const hip_bfloat16* x0 = x + static_cast<int64_t>(t0) * K;
    const hip_bfloat16* x1 = ok1 ? (x0 + K) : x0;
    const hip_bfloat16* x2 = ok2 ? (x0 + 2 * static_cast<int64_t>(K)) : x0;
    const hip_bfloat16* x3 = ok3 ? (x0 + 3 * static_cast<int64_t>(K)) : x0;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    int k8 = K >> 3;
    const uint4* w8 = reinterpret_cast<const uint4*>(wr);
    const uint4* x0_8 = reinterpret_cast<const uint4*>(x0);
    const uint4* x1_8 = reinterpret_cast<const uint4*>(x1);
    const uint4* x2_8 = reinterpret_cast<const uint4*>(x2);
    const uint4* x3_8 = reinterpret_cast<const uint4*>(x3);
    for (int i = lane; i < k8; i += 32) {
        uint4 wv = r_nt_load_u4(w8 + i);
        float2 wf0 = r_bf16x2_u32_to_f32x2(wv.x);
        float2 wf1 = r_bf16x2_u32_to_f32x2(wv.y);
        float2 wf2 = r_bf16x2_u32_to_f32x2(wv.z);
        float2 wf3 = r_bf16x2_u32_to_f32x2(wv.w);
        auto accum = [&](uint4 xv, float acc) {
            float2 xf0 = r_bf16x2_u32_to_f32x2(xv.x);
            acc = fmaf(xf0.x, wf0.x, fmaf(xf0.y, wf0.y, acc));
            float2 xf1 = r_bf16x2_u32_to_f32x2(xv.y);
            acc = fmaf(xf1.x, wf1.x, fmaf(xf1.y, wf1.y, acc));
            float2 xf2 = r_bf16x2_u32_to_f32x2(xv.z);
            acc = fmaf(xf2.x, wf2.x, fmaf(xf2.y, wf2.y, acc));
            float2 xf3 = r_bf16x2_u32_to_f32x2(xv.w);
            acc = fmaf(xf3.x, wf3.x, fmaf(xf3.y, wf3.y, acc));
            return acc;
        };
        acc0 = accum(x0_8[i], acc0);
        if (ok1) acc1 = accum(x1_8[i], acc1);
        if (ok2) acc2 = accum(x2_8[i], acc2);
        if (ok3) acc3 = accum(x3_8[i], acc3);
    }
    for (int k = (k8 << 3) + lane; k < K; k += 32) {
        float wv = r_bf16_to_f32(wr[k]);
        acc0 = fmaf(r_bf16_to_f32(x0[k]), wv, acc0);
        if (ok1) acc1 = fmaf(r_bf16_to_f32(x1[k]), wv, acc1);
        if (ok2) acc2 = fmaf(r_bf16_to_f32(x2[k]), wv, acc2);
        if (ok3) acc3 = fmaf(r_bf16_to_f32(x3[k]), wv, acc3);
    }
    acc0 = subwarp32_sum(acc0);
    acc1 = subwarp32_sum(acc1);
    acc2 = subwarp32_sum(acc2);
    acc3 = subwarp32_sum(acc3);
    if (lane == 0) {
        store_linear(acc0, n, t0, out_stride, out_col_off, bias, gate, y_bf, y_f32, apply_relu2, out_fp32, add_residual);
        if (ok1) store_linear(acc1, n, t0 + 1, out_stride, out_col_off, bias, gate, y_bf, y_f32, apply_relu2, out_fp32, add_residual);
        if (ok2) store_linear(acc2, n, t0 + 2, out_stride, out_col_off, bias, gate, y_bf, y_f32, apply_relu2, out_fp32, add_residual);
        if (ok3) store_linear(acc3, n, t0 + 3, out_stride, out_col_off, bias, gate, y_bf, y_f32, apply_relu2, out_fp32, add_residual);
    }
}

__global__ void k_mxfp8_linear(const hip_bfloat16* x, const uint8_t* w_fp8, const uint8_t* w_sc, const hip_bfloat16* bias, const hip_bfloat16* gate,
                               hip_bfloat16* y_bf, float* y_f32, int T, int N, int K,
                               int out_stride, int out_col_off, int apply_relu2, int out_fp32, int add_residual) {
    __shared__ float s_lut[256];
    for (int i = threadIdx.x; i < 256; i += blockDim.x) s_lut[i] = r_fp8_e4m3(static_cast<uint8_t>(i));
    __syncthreads();
    int grp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n0 = (blockIdx.x * 4 + grp) * 2;
    int t = blockIdx.y;
    if (n0 >= N || t >= T) return;
    bool ok1 = (n0 + 1) < N;
    int n_blocks = K >> 5;
    const uint4* x8 = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(t) * K);
    const uint4* w0 = reinterpret_cast<const uint4*>(w_fp8 + static_cast<int64_t>(n0) * K);
    const uint4* w1 = ok1 ? reinterpret_cast<const uint4*>(w_fp8 + static_cast<int64_t>(n0 + 1) * K) : w0;
    const uint8_t* s0 = w_sc + static_cast<int64_t>(n0) * n_blocks;
    const uint8_t* s1 = ok1 ? (s0 + n_blocks) : s0;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int blk = lane; blk < n_blocks; blk += 32) {
        int xb = blk * 4;
        int wb = blk * 2;
        uint4 xv0 = x8[xb + 0], xv1 = x8[xb + 1];
        float2 a0 = r_bf16x2_u32_to_f32x2(xv0.x), a1 = r_bf16x2_u32_to_f32x2(xv0.y);
        float2 a2 = r_bf16x2_u32_to_f32x2(xv0.z), a3 = r_bf16x2_u32_to_f32x2(xv0.w);
        float2 a4 = r_bf16x2_u32_to_f32x2(xv1.x), a5 = r_bf16x2_u32_to_f32x2(xv1.y);
        float2 a6 = r_bf16x2_u32_to_f32x2(xv1.z), a7 = r_bf16x2_u32_to_f32x2(xv1.w);
        float d0 = dot16_bf16_fp8_lut(s_lut, r_nt_load_u4(w0 + wb), a0, a1, a2, a3, a4, a5, a6, a7);
        float d1 = ok1 ? dot16_bf16_fp8_lut(s_lut, r_nt_load_u4(w1 + wb), a0, a1, a2, a3, a4, a5, a6, a7) : 0.0f;
        uint4 xv2 = x8[xb + 2], xv3 = x8[xb + 3];
        a0 = r_bf16x2_u32_to_f32x2(xv2.x); a1 = r_bf16x2_u32_to_f32x2(xv2.y);
        a2 = r_bf16x2_u32_to_f32x2(xv2.z); a3 = r_bf16x2_u32_to_f32x2(xv2.w);
        a4 = r_bf16x2_u32_to_f32x2(xv3.x); a5 = r_bf16x2_u32_to_f32x2(xv3.y);
        a6 = r_bf16x2_u32_to_f32x2(xv3.z); a7 = r_bf16x2_u32_to_f32x2(xv3.w);
        d0 += dot16_bf16_fp8_lut(s_lut, r_nt_load_u4(w0 + wb + 1), a0, a1, a2, a3, a4, a5, a6, a7);
        if (ok1) d1 += dot16_bf16_fp8_lut(s_lut, r_nt_load_u4(w1 + wb + 1), a0, a1, a2, a3, a4, a5, a6, a7);
        acc0 = fmaf(d0, r_ue8m0(s0[blk]), acc0);
        if (ok1) acc1 = fmaf(d1, r_ue8m0(s1[blk]), acc1);
    }
    acc0 = subwarp32_sum(acc0);
    acc1 = subwarp32_sum(acc1);
    if (lane == 0) {
        store_linear(acc0, n0, t, out_stride, out_col_off, bias, gate, y_bf, y_f32, apply_relu2, out_fp32, add_residual);
        if (ok1) store_linear(acc1, n0 + 1, t, out_stride, out_col_off, bias, gate, y_bf, y_f32, apply_relu2, out_fp32, add_residual);
    }
}

__global__ void k_nvfp4_linear(const hip_bfloat16* x, const uint8_t* w_pk, const uint8_t* w_sc, float scale2,
                               const hip_bfloat16* bias, const hip_bfloat16* gate, hip_bfloat16* y_bf, float* y_f32, int T, int N, int K,
                               int out_stride, int out_col_off, int apply_relu2, int out_fp32, int add_residual) {
    int grp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n0 = (blockIdx.x * 4 + grp) * 2;
    int t = blockIdx.y;
    if (n0 >= N || t >= T) return;
    bool ok1 = (n0 + 1) < N;
    int pk = K >> 1;
    int n_blocks = K >> 4;
    const uint4* x8 = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(t) * K);
    const uint2* w0 = reinterpret_cast<const uint2*>(w_pk + static_cast<int64_t>(n0) * pk);
    const uint2* w1 = ok1 ? reinterpret_cast<const uint2*>(w_pk + static_cast<int64_t>(n0 + 1) * pk) : w0;
    const uint8_t* s0 = w_sc + static_cast<int64_t>(n0) * n_blocks;
    const uint8_t* s1 = ok1 ? (s0 + n_blocks) : s0;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int blk = lane; blk < n_blocks; blk += 32) {
        uint4 xv0 = x8[blk * 2];
        uint4 xv1 = x8[blk * 2 + 1];
        float2 a0 = r_bf16x2_u32_to_f32x2(xv0.x);
        float2 a1 = r_bf16x2_u32_to_f32x2(xv0.y);
        float2 a2 = r_bf16x2_u32_to_f32x2(xv0.z);
        float2 a3 = r_bf16x2_u32_to_f32x2(xv0.w);
        float2 a4 = r_bf16x2_u32_to_f32x2(xv1.x);
        float2 a5 = r_bf16x2_u32_to_f32x2(xv1.y);
        float2 a6 = r_bf16x2_u32_to_f32x2(xv1.z);
        float2 a7 = r_bf16x2_u32_to_f32x2(xv1.w);
        acc0 = fmaf(dot16_bf16_fp4_vec(w0[blk], a0, a1, a2, a3, a4, a5, a6, a7), r_fp8_e4m3(s0[blk]), acc0);
        if (ok1) acc1 = fmaf(dot16_bf16_fp4_vec(w1[blk], a0, a1, a2, a3, a4, a5, a6, a7), r_fp8_e4m3(s1[blk]), acc1);
    }
    acc0 = subwarp32_sum(acc0) * scale2;
    acc1 = subwarp32_sum(acc1) * scale2;
    if (lane == 0) {
        store_linear(acc0, n0, t, out_stride, out_col_off, bias, gate, y_bf, y_f32, apply_relu2, out_fp32, add_residual);
        if (ok1) store_linear(acc1, n0 + 1, t, out_stride, out_col_off, bias, gate, y_bf, y_f32, apply_relu2, out_fp32, add_residual);
    }
}

__global__ void k_nvfp4_linear_rpb128(const hip_bfloat16* x, const uint8_t* w_pk, const uint8_t* w_sc, float scale2,
                                      const hip_bfloat16* bias, const hip_bfloat16* gate, hip_bfloat16* y_bf, float* y_f32, int N, int K,
                                      int out_stride, int out_col_off, int apply_relu2, int out_fp32, int add_residual) {
    __shared__ float sm[4];
    int n = blockIdx.x;
    if (n >= N) return;
    int tid = threadIdx.x;
    int grp = tid >> 5;
    int lane = tid & 31;
    int pk = K >> 1;
    int n_blocks = K >> 4;
    const uint4* x8 = reinterpret_cast<const uint4*>(x);
    const uint2* wr = reinterpret_cast<const uint2*>(w_pk + static_cast<int64_t>(n) * pk);
    const uint8_t* sr = w_sc + static_cast<int64_t>(n) * n_blocks;
    float acc = 0.0f;
    for (int blk = tid; blk < n_blocks; blk += 128) {
        uint4 xv0 = x8[blk * 2];
        uint4 xv1 = x8[blk * 2 + 1];
        float2 a0 = r_bf16x2_u32_to_f32x2(xv0.x);
        float2 a1 = r_bf16x2_u32_to_f32x2(xv0.y);
        float2 a2 = r_bf16x2_u32_to_f32x2(xv0.z);
        float2 a3 = r_bf16x2_u32_to_f32x2(xv0.w);
        float2 a4 = r_bf16x2_u32_to_f32x2(xv1.x);
        float2 a5 = r_bf16x2_u32_to_f32x2(xv1.y);
        float2 a6 = r_bf16x2_u32_to_f32x2(xv1.z);
        float2 a7 = r_bf16x2_u32_to_f32x2(xv1.w);
        acc = fmaf(dot16_bf16_fp4_vec(wr[blk], a0, a1, a2, a3, a4, a5, a6, a7), r_fp8_e4m3(sr[blk]), acc);
    }
    acc = subwarp32_sum(acc);
    if (lane == 0) sm[grp] = acc;
    __syncthreads();
    if (tid == 0) {
        float total = (sm[0] + sm[1] + sm[2] + sm[3]) * scale2;
        store_linear(total, n, 0, out_stride, out_col_off, bias, gate, y_bf, y_f32, apply_relu2, out_fp32, add_residual);
    }
}

__global__ void k_mxfp8_linear_t4(const hip_bfloat16* x, const uint8_t* w_fp8, const uint8_t* w_sc, const hip_bfloat16* bias, const hip_bfloat16* gate,
                                  hip_bfloat16* y_bf, float* y_f32, int T, int N, int K,
                                  int out_stride, int out_col_off, int apply_relu2, int out_fp32, int add_residual) {
    __shared__ float s_lut[256];
    for (int i = threadIdx.x; i < 256; i += blockDim.x) s_lut[i] = r_fp8_e4m3(static_cast<uint8_t>(i));
    __syncthreads();
    int grp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n = blockIdx.x * 4 + grp;
    int t0 = blockIdx.y * 4;
    if (n >= N || t0 >= T) return;
    bool ok1 = (t0 + 1) < T;
    bool ok2 = (t0 + 2) < T;
    bool ok3 = (t0 + 3) < T;
    int n_blocks = K >> 5;
    const uint4* x0 = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(t0) * K);
    const uint4* x1 = ok1 ? reinterpret_cast<const uint4*>(x + static_cast<int64_t>(t0 + 1) * K) : x0;
    const uint4* x2 = ok2 ? reinterpret_cast<const uint4*>(x + static_cast<int64_t>(t0 + 2) * K) : x0;
    const uint4* x3 = ok3 ? reinterpret_cast<const uint4*>(x + static_cast<int64_t>(t0 + 3) * K) : x0;
    const uint4* wr = reinterpret_cast<const uint4*>(w_fp8 + static_cast<int64_t>(n) * K);
    const uint8_t* sr = w_sc + static_cast<int64_t>(n) * n_blocks;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (int blk = lane; blk < n_blocks; blk += 32) {
        float sc = r_ue8m0(sr[blk]);
        int xb = blk * 4;
        int wb = blk * 2;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            uint4 bw = r_nt_load_u4(wr + wb + h);
            uint32_t u0 = bw.x, u1 = bw.y, u2 = bw.z, u3 = bw.w;
            float f0 = s_lut[u0 & 0xFFu], f1 = s_lut[(u0 >> 8u) & 0xFFu];
            float f2 = s_lut[(u0 >> 16u) & 0xFFu], f3 = s_lut[u0 >> 24u];
            float f4 = s_lut[u1 & 0xFFu], f5 = s_lut[(u1 >> 8u) & 0xFFu];
            float f6 = s_lut[(u1 >> 16u) & 0xFFu], f7 = s_lut[u1 >> 24u];
            float f8 = s_lut[u2 & 0xFFu], f9 = s_lut[(u2 >> 8u) & 0xFFu];
            float f10 = s_lut[(u2 >> 16u) & 0xFFu], f11 = s_lut[u2 >> 24u];
            float f12 = s_lut[u3 & 0xFFu], f13 = s_lut[(u3 >> 8u) & 0xFFu];
            float f14 = s_lut[(u3 >> 16u) & 0xFFu], f15 = s_lut[u3 >> 24u];
            auto dot_x = [&](const uint4* xp) {
                uint4 xv0 = xp[xb + h * 2], xv1 = xp[xb + h * 2 + 1];
                float2 a0 = r_bf16x2_u32_to_f32x2(xv0.x), a1 = r_bf16x2_u32_to_f32x2(xv0.y);
                float2 a2 = r_bf16x2_u32_to_f32x2(xv0.z), a3 = r_bf16x2_u32_to_f32x2(xv0.w);
                float2 a4 = r_bf16x2_u32_to_f32x2(xv1.x), a5 = r_bf16x2_u32_to_f32x2(xv1.y);
                float2 a6 = r_bf16x2_u32_to_f32x2(xv1.z), a7 = r_bf16x2_u32_to_f32x2(xv1.w);
                float d = fmaf(a0.x, f0, a0.y * f1);
                d = fmaf(a1.x, f2, fmaf(a1.y, f3, d));
                d = fmaf(a2.x, f4, fmaf(a2.y, f5, d));
                d = fmaf(a3.x, f6, fmaf(a3.y, f7, d));
                d = fmaf(a4.x, f8, fmaf(a4.y, f9, d));
                d = fmaf(a5.x, f10, fmaf(a5.y, f11, d));
                d = fmaf(a6.x, f12, fmaf(a6.y, f13, d));
                d = fmaf(a7.x, f14, fmaf(a7.y, f15, d));
                return d;
            };
            d0 += dot_x(x0);
            if (ok1) d1 += dot_x(x1);
            if (ok2) d2 += dot_x(x2);
            if (ok3) d3 += dot_x(x3);
        }
        acc0 = fmaf(d0, sc, acc0);
        if (ok1) acc1 = fmaf(d1, sc, acc1);
        if (ok2) acc2 = fmaf(d2, sc, acc2);
        if (ok3) acc3 = fmaf(d3, sc, acc3);
    }
    acc0 = subwarp32_sum(acc0);
    acc1 = subwarp32_sum(acc1);
    acc2 = subwarp32_sum(acc2);
    acc3 = subwarp32_sum(acc3);
    if (lane == 0) {
        store_linear(acc0, n, t0, out_stride, out_col_off, bias, gate, y_bf, y_f32, apply_relu2, out_fp32, add_residual);
        if (ok1) store_linear(acc1, n, t0 + 1, out_stride, out_col_off, bias, gate, y_bf, y_f32, apply_relu2, out_fp32, add_residual);
        if (ok2) store_linear(acc2, n, t0 + 2, out_stride, out_col_off, bias, gate, y_bf, y_f32, apply_relu2, out_fp32, add_residual);
        if (ok3) store_linear(acc3, n, t0 + 3, out_stride, out_col_off, bias, gate, y_bf, y_f32, apply_relu2, out_fp32, add_residual);
    }
}

__global__ void k_nvfp4_linear_t4(const hip_bfloat16* x, const uint8_t* w_pk, const uint8_t* w_sc, float scale2,
                                  const hip_bfloat16* bias, const hip_bfloat16* gate, hip_bfloat16* y_bf, float* y_f32, int T, int N, int K,
                                  int out_stride, int out_col_off, int apply_relu2, int out_fp32, int add_residual) {
    int grp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n = blockIdx.x * 4 + grp;
    int t0 = blockIdx.y * 4;
    if (n >= N || t0 >= T) return;
    bool ok1 = (t0 + 1) < T;
    bool ok2 = (t0 + 2) < T;
    bool ok3 = (t0 + 3) < T;
    int pk = K >> 1;
    int n_blocks = K >> 4;
    const uint4* x0 = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(t0) * K);
    const uint4* x1 = ok1 ? reinterpret_cast<const uint4*>(x + static_cast<int64_t>(t0 + 1) * K) : x0;
    const uint4* x2 = ok2 ? reinterpret_cast<const uint4*>(x + static_cast<int64_t>(t0 + 2) * K) : x0;
    const uint4* x3 = ok3 ? reinterpret_cast<const uint4*>(x + static_cast<int64_t>(t0 + 3) * K) : x0;
    const uint2* wr = reinterpret_cast<const uint2*>(w_pk + static_cast<int64_t>(n) * pk);
    const uint8_t* sr = w_sc + static_cast<int64_t>(n) * n_blocks;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (int blk = lane; blk < n_blocks; blk += 32) {
        float sc = r_fp8_e4m3(sr[blk]);
        uint2 bw = wr[blk];
        float f[16];
        r_unpack8_e2m1_f32(bw.x, f);
        r_unpack8_e2m1_f32(bw.y, f + 8);
        auto dot_x = [&](const uint4* xp_row) {
            uint4 xv0 = xp_row[blk * 2], xv1 = xp_row[blk * 2 + 1];
            float2 a0 = r_bf16x2_u32_to_f32x2(xv0.x), a1 = r_bf16x2_u32_to_f32x2(xv0.y);
            float2 a2 = r_bf16x2_u32_to_f32x2(xv0.z), a3 = r_bf16x2_u32_to_f32x2(xv0.w);
            float2 a4 = r_bf16x2_u32_to_f32x2(xv1.x), a5 = r_bf16x2_u32_to_f32x2(xv1.y);
            float2 a6 = r_bf16x2_u32_to_f32x2(xv1.z), a7 = r_bf16x2_u32_to_f32x2(xv1.w);
            float d = fmaf(a0.x, f[0], a0.y * f[1]);
            d = fmaf(a1.x, f[2], fmaf(a1.y, f[3], d));
            d = fmaf(a2.x, f[4], fmaf(a2.y, f[5], d));
            d = fmaf(a3.x, f[6], fmaf(a3.y, f[7], d));
            d = fmaf(a4.x, f[8], fmaf(a4.y, f[9], d));
            d = fmaf(a5.x, f[10], fmaf(a5.y, f[11], d));
            d = fmaf(a6.x, f[12], fmaf(a6.y, f[13], d));
            d = fmaf(a7.x, f[14], fmaf(a7.y, f[15], d));
            return d;
        };
        acc0 = fmaf(dot_x(x0), sc, acc0);
        if (ok1) acc1 = fmaf(dot_x(x1), sc, acc1);
        if (ok2) acc2 = fmaf(dot_x(x2), sc, acc2);
        if (ok3) acc3 = fmaf(dot_x(x3), sc, acc3);
    }
    acc0 = subwarp32_sum(acc0) * scale2;
    acc1 = subwarp32_sum(acc1) * scale2;
    acc2 = subwarp32_sum(acc2) * scale2;
    acc3 = subwarp32_sum(acc3) * scale2;
    if (lane == 0) {
        store_linear(acc0, n, t0, out_stride, out_col_off, bias, gate, y_bf, y_f32, apply_relu2, out_fp32, add_residual);
        if (ok1) store_linear(acc1, n, t0 + 1, out_stride, out_col_off, bias, gate, y_bf, y_f32, apply_relu2, out_fp32, add_residual);
        if (ok2) store_linear(acc2, n, t0 + 2, out_stride, out_col_off, bias, gate, y_bf, y_f32, apply_relu2, out_fp32, add_residual);
        if (ok3) store_linear(acc3, n, t0 + 3, out_stride, out_col_off, bias, gate, y_bf, y_f32, apply_relu2, out_fp32, add_residual);
    }
}

__global__ void k_rmsnorm_bf16(const hip_bfloat16* x, const hip_bfloat16* w, hip_bfloat16* out, int T, int D, float eps) {
    __shared__ float smem[32];
    int t = blockIdx.x;
    if (t >= T) return;
    const hip_bfloat16* xr = x + static_cast<int64_t>(t) * D;
    hip_bfloat16* yr = out + static_cast<int64_t>(t) * D;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float v = r_bf16_to_f32(xr[i]);
        ss = fmaf(v, v, ss);
    }
    float total = block_sum(ss, smem);
    float rstd = rsqrtf(total / static_cast<float>(D) + eps);
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float n0 = r_bf16_to_f32(r_f32_to_bf16(r_bf16_to_f32(xr[i]) * rstd));
        yr[i] = r_f32_to_bf16(n0 * r_bf16_to_f32(w[i]));
    }
}

__global__ void k_rmsnorm_film_bf16(const hip_bfloat16* x, const hip_bfloat16* w, const hip_bfloat16* scale,
                                    const hip_bfloat16* shift, hip_bfloat16* out, int T, int D, float eps) {
    __shared__ float smem[32];
    int t = blockIdx.x;
    if (t >= T) return;
    const hip_bfloat16* xr = x + static_cast<int64_t>(t) * D;
    hip_bfloat16* yr = out + static_cast<int64_t>(t) * D;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float v = r_bf16_to_f32(xr[i]);
        ss = fmaf(v, v, ss);
    }
    float total = block_sum(ss, smem);
    float rstd = rsqrtf(total / static_cast<float>(D) + eps);
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float n0 = r_bf16_to_f32(r_f32_to_bf16(r_bf16_to_f32(xr[i]) * rstd));
        float normed = r_bf16_to_f32(r_f32_to_bf16(n0 * r_bf16_to_f32(w[i])));
        yr[i] = r_f32_to_bf16(fmaf(normed, r_bf16_to_f32(scale[i]), r_bf16_to_f32(shift[i])));
    }
}

__global__ void k_seam_entry_bf16(const hip_bfloat16* loop_input, const hip_bfloat16* input_h, const hip_bfloat16* entry_norm_w,
                                  const hip_bfloat16* entry_scale, const hip_bfloat16* entry_shift, const hip_bfloat16* input_mix,
                                  hip_bfloat16* out, int T, int D, float eps) {
    __shared__ float smem[32];
    int t = blockIdx.x;
    if (t >= T) return;
    const hip_bfloat16* xr = loop_input + static_cast<int64_t>(t) * D;
    const hip_bfloat16* ih = input_h + static_cast<int64_t>(t) * D;
    hip_bfloat16* yr = out + static_cast<int64_t>(t) * D;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float v = r_bf16_to_f32(xr[i]);
        ss = fmaf(v, v, ss);
    }
    float total = block_sum(ss, smem);
    float rstd = rsqrtf(total / static_cast<float>(D) + eps);
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float n0 = r_bf16_to_f32(r_f32_to_bf16(r_bf16_to_f32(xr[i]) * rstd));
        float normed = r_bf16_to_f32(r_f32_to_bf16(n0 * r_bf16_to_f32(entry_norm_w[i])));
        float y = r_bf16_to_f32(r_f32_to_bf16(fmaf(normed, r_bf16_to_f32(entry_scale[i]), r_bf16_to_f32(entry_shift[i]))));
        y = fmaf(r_bf16_to_f32(input_mix[i]), r_bf16_to_f32(ih[i]), y);
        yr[i] = r_f32_to_bf16(y);
    }
}

__global__ void k_state_update_exit_bf16(hip_bfloat16* state, const hip_bfloat16* cur, const hip_bfloat16* proj_logits,
                                         const float* alpha, const hip_bfloat16* exit_gate, int T, int D) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (d >= D || t >= T) return;
    int64_t idx = static_cast<int64_t>(t) * D + d;
    float s = r_bf16_to_f32(state[idx]);
    float c = r_bf16_to_f32(cur[idx]);
    float sig = r_bf16_to_f32(r_f32_to_bf16(r_sigmoid(r_bf16_to_f32(proj_logits[idx]))));
    float alp = r_bf16_to_f32(r_f32_to_bf16(alpha[d]));
    float beta = r_bf16_to_f32(r_f32_to_bf16(sig * alp));
    float ns = r_bf16_to_f32(r_f32_to_bf16(fmaf(beta, r_bf16_to_f32(r_f32_to_bf16(c - s)), s)));
    float out_s = fmaf(r_bf16_to_f32(exit_gate[d]), r_bf16_to_f32(r_f32_to_bf16(ns - s)), s);
    state[idx] = r_f32_to_bf16(out_s);
}

__global__ void k_add_bf16(const hip_bfloat16* a, const hip_bfloat16* b, hip_bfloat16* out, int T, int D) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (d >= D || t >= T) return;
    int64_t idx = static_cast<int64_t>(t) * D + d;
    out[idx] = r_f32_to_bf16(r_bf16_to_f32(a[idx]) + r_bf16_to_f32(b[idx]));
}

__global__ void k_gdp_conv1d_silu(const hip_bfloat16* x_in, const hip_bfloat16* w_conv,
                                  hip_bfloat16* conv_state, hip_bfloat16* x_out, hip_bfloat16* conv_ckpt,
                                  int T, int C, int K) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    int hist = K - 1;
    const hip_bfloat16* wc = w_conv + static_cast<int64_t>(c) * K;
    float w0 = r_bf16_to_f32(wc[0]);
    float w1 = r_bf16_to_f32(wc[1]);
    float w2 = (K > 2) ? r_bf16_to_f32(wc[2]) : 0.0f;
    float w3 = (K > 3) ? r_bf16_to_f32(wc[3]) : 0.0f;
    hip_bfloat16* st = conv_state + static_cast<int64_t>(c) * hist;
    hip_bfloat16 s0 = (hist > 0) ? st[0] : r_f32_to_bf16(0.0f);
    hip_bfloat16 s1 = (hist > 1) ? st[1] : r_f32_to_bf16(0.0f);
    hip_bfloat16 s2 = (hist > 2) ? st[2] : r_f32_to_bf16(0.0f);
    int64_t ckpt_stride = static_cast<int64_t>(C) * hist;
    for (int t = 0; t < T; ++t) {
        hip_bfloat16 xt = x_in[static_cast<int64_t>(t) * C + c];
        float acc;
        if (K == 4) {
            acc = r_bf16_to_f32(s0) * w0 + r_bf16_to_f32(s1) * w1 + r_bf16_to_f32(s2) * w2 + r_bf16_to_f32(xt) * w3;
            s0 = s1; s1 = s2; s2 = xt;
        } else if (K == 3) {
            acc = r_bf16_to_f32(s0) * w0 + r_bf16_to_f32(s1) * w1 + r_bf16_to_f32(xt) * w2;
            s0 = s1; s1 = xt;
        } else {
            acc = r_bf16_to_f32(s0) * w0 + r_bf16_to_f32(xt) * w1;
            s0 = xt;
        }
        x_out[static_cast<int64_t>(t) * C + c] = r_f32_to_bf16(r_silu(acc));
        if (conv_ckpt && t + 1 < T) {
            hip_bfloat16* ck = conv_ckpt + static_cast<int64_t>(t) * ckpt_stride + static_cast<int64_t>(c) * hist;
            if (hist > 0) ck[0] = s0;
            if (hist > 1) ck[1] = s1;
            if (hist > 2) ck[2] = s2;
        }
    }
    if (hist > 0) st[0] = s0;
    if (hist > 1) st[1] = s1;
    if (hist > 2) st[2] = s2;
}

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
    defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || \
    defined(__gfx1152__) || defined(__gfx1153__) || defined(__gfx11_generic__)
#define DORY2_ROCM_GFX11_WMMA 1
#else
#define DORY2_ROCM_GFX11_WMMA 0
#endif

using dory2_bf16x16_t = short __attribute__((ext_vector_type(16)));
using dory2_f32x8_t = float __attribute__((ext_vector_type(8)));

__device__ __forceinline__ dory2_f32x8_t r_mma_16x16x16_bf16_rr(
    const hip_bfloat16* sA, int ldA, const hip_bfloat16* sB, int ldB,
    dory2_f32x8_t acc, int lane) {
    const int ml = lane & 15;
#if DORY2_ROCM_GFX11_WMMA
    dory2_bf16x16_t a_frag, b_frag;
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        a_frag[k] = static_cast<short>(sA[ml * ldA + k].data);
        b_frag[k] = static_cast<short>(sB[ml * ldB + k].data);
    }
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a_frag, b_frag, acc);
#else
    const int half = lane >> 4;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int r = 2 * j + half;
        float sum = acc[j];
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            sum = fmaf(r_bf16_to_f32(sA[r * ldA + k]), r_bf16_to_f32(sB[ml * ldB + k]), sum);
        }
        acc[j] = sum;
    }
    return acc;
#endif
}

__device__ __forceinline__ dory2_f32x8_t r_mma_16x16x16_bf16_rc(
    const hip_bfloat16* sA, int ldA, const hip_bfloat16* sB, int ldB,
    dory2_f32x8_t acc, int lane) {
    const int ml = lane & 15;
#if DORY2_ROCM_GFX11_WMMA
    dory2_bf16x16_t a_frag, b_frag;
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        a_frag[k] = static_cast<short>(sA[ml * ldA + k].data);
        b_frag[k] = static_cast<short>(sB[k * ldB + ml].data);
    }
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a_frag, b_frag, acc);
#else
    const int half = lane >> 4;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int r = 2 * j + half;
        float sum = acc[j];
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            sum = fmaf(r_bf16_to_f32(sA[r * ldA + k]), r_bf16_to_f32(sB[k * ldB + ml]), sum);
        }
        acc[j] = sum;
    }
    return acc;
#endif
}

__device__ __forceinline__ dory2_f32x8_t r_mma_16x16x16_bf16_cc(
    const hip_bfloat16* sA, int ldA, const hip_bfloat16* sB, int ldB,
    dory2_f32x8_t acc, int lane) {
    const int ml = lane & 15;
#if DORY2_ROCM_GFX11_WMMA
    dory2_bf16x16_t a_frag, b_frag;
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        a_frag[k] = static_cast<short>(sA[k * ldA + ml].data);
        b_frag[k] = static_cast<short>(sB[k * ldB + ml].data);
    }
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a_frag, b_frag, acc);
#else
    const int half = lane >> 4;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int r = 2 * j + half;
        float sum = acc[j];
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            sum = fmaf(r_bf16_to_f32(sA[k * ldA + r]), r_bf16_to_f32(sB[k * ldB + ml]), sum);
        }
        acc[j] = sum;
    }
    return acc;
#endif
}

__global__ void k_gdp_conv1d_silu_parallel(const hip_bfloat16* x_in, const hip_bfloat16* w_conv,
                                           const hip_bfloat16* conv_state, hip_bfloat16* x_out,
                                           int T, int C, int K) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    int t0 = blockIdx.y * 16;
    int t1 = min(T, t0 + 16);
    int hist = K - 1;
    const hip_bfloat16* wc = w_conv + static_cast<int64_t>(c) * K;
    float w0 = r_bf16_to_f32(wc[0]);
    float w1 = r_bf16_to_f32(wc[1]);
    float w2 = (K > 2) ? r_bf16_to_f32(wc[2]) : 0.0f;
    float w3 = (K > 3) ? r_bf16_to_f32(wc[3]) : 0.0f;
    const hip_bfloat16* st = conv_state + static_cast<int64_t>(c) * hist;
    auto load_x = [&](int idx) -> float {
        if (idx < 0) {
            int si = idx + hist;
            return (si >= 0 && si < hist) ? r_bf16_to_f32(st[si]) : 0.0f;
        }
        return r_bf16_to_f32(x_in[static_cast<int64_t>(idx) * C + c]);
    };
    float s0 = load_x(t0 - 3);
    float s1 = load_x(t0 - 2);
    float s2 = load_x(t0 - 1);
    for (int t = t0; t < t1; ++t) {
        float xt = r_bf16_to_f32(x_in[static_cast<int64_t>(t) * C + c]);
        float acc;
        if (K == 4) {
            acc = s0 * w0 + s1 * w1 + s2 * w2 + xt * w3;
            s0 = s1; s1 = s2; s2 = xt;
        } else if (K == 3) {
            acc = s1 * w0 + s2 * w1 + xt * w2;
            s1 = s2; s2 = xt;
        } else {
            acc = s2 * w0 + xt * w1;
            s2 = xt;
        }
        x_out[static_cast<int64_t>(t) * C + c] = r_f32_to_bf16(r_silu(acc));
    }
}

__global__ void k_gdp_conv1d_update_state(const hip_bfloat16* x_in, hip_bfloat16* conv_state, int T, int C, int K) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    int hist = K - 1;
    hip_bfloat16* st = conv_state + static_cast<int64_t>(c) * hist;
    for (int i = 0; i < hist; ++i) {
        st[i] = x_in[static_cast<int64_t>(T - hist + i) * C + c];
    }
}

__global__ void k_gdp_wy_prepare(const hip_bfloat16* conv_out, const hip_bfloat16* b_in, const hip_bfloat16* a_in,
                                 const float* A_log, const float* dt_bias,
                                 hip_bfloat16* u_buf, hip_bfloat16* w_buf, hip_bfloat16* k_norm, float* g_buf,
                                 int T, int H, int HV) {
    int c = blockIdx.x;
    int hv = blockIdx.y;
    if (hv >= HV) return;
    int t0 = c * 16;
    int nt = min(16, T - t0);
    int nl = nt * 3;
    int tid = threadIdx.x;
    int sw = tid >> 5;
    int lane = tid & 31;
    int ml = lane & 15;
    int half = lane >> 4;
    int ratio = HV / H;
    int h = hv / ratio;
    int vdim = HV * 32;
    int kdim = H * 64;
    int cdim = 3 * vdim + 4 * kdim;

    __shared__ hip_bfloat16 s_Kbf[48 * 72];
    __shared__ hip_bfloat16 s_Vbf[48 * 40];
    __shared__ hip_bfloat16 s_Abf[48 * 56];
    __shared__ hip_bfloat16 s_Tbf[48 * 56];
    __shared__ hip_bfloat16 s_tmp[32 * 24];
    __shared__ float s_diag[3][16 * 16];
    __shared__ float s_g[16];
    __shared__ float s_b[48];

    float neg_A = -expf(A_log[hv]);
    float dt_b = dt_bias[hv];

    if (tid == 0) {
        float ld = 0.0f;
        for (int tau = 0; tau < 16; ++tau) {
            if (tau < nt) {
                float a_val = r_bf16_to_f32(a_in[static_cast<int64_t>(t0 + tau) * HV + hv]);
                ld += neg_A * r_softplus(a_val + dt_b);
            }
            s_g[tau] = ld;
            g_buf[(static_cast<int64_t>(c) * HV + hv) * 16 + tau] = ld;
        }
    }
    if (tid < 48) {
        if (tid < nl) {
            int tau = tid / 3;
            int s = tid - tau * 3;
            s_b[tid] = r_sigmoid(r_bf16_to_f32(b_in[(static_cast<int64_t>(t0 + tau) * 3 + s) * HV + hv]));
        } else {
            s_b[tid] = 0.0f;
        }
    }
    bool write_k = (hv == h * ratio);
    hip_bfloat16* k_dst = write_k ? (k_norm + (static_cast<int64_t>(c) * H + h) * (48 * 64)) : nullptr;
    for (int p = sw; p < 48; p += 4) {
        int c0 = lane * 2;
        if (p < nl) {
            int tau = p / 3;
            int s = p - tau * 3;
            const hip_bfloat16* row = conv_out + static_cast<int64_t>(t0 + tau) * cdim;
            int64_t koff = static_cast<int64_t>(3) * vdim + static_cast<int64_t>(s) * kdim + h * 64 + c0;
            float k0 = r_bf16_to_f32(row[koff]);
            float k1 = r_bf16_to_f32(row[koff + 1]);
            float kinv = rsqrtf(subwarp32_sum(k0 * k0 + k1 * k1) + 1e-6f);
            uint32_t kb2 = r_pack_bf16x2(k0 * kinv, k1 * kinv);
            *reinterpret_cast<uint32_t*>(s_Kbf + p * 72 + c0) = kb2;
            if (write_k) *reinterpret_cast<uint32_t*>(k_dst + p * 64 + c0) = kb2;
        } else {
            *reinterpret_cast<uint32_t*>(s_Kbf + p * 72 + c0) = 0u;
            if (write_k) *reinterpret_cast<uint32_t*>(k_dst + p * 64 + c0) = 0u;
        }
    }
    __syncthreads();

    for (int i = tid; i < 48 * 16; i += 128) {
        int p = i >> 4;
        int c2 = (i & 15) * 2;
        if (p < nl) {
            int tau = p / 3;
            int s = p - tau * 3;
            const hip_bfloat16* row = conv_out + static_cast<int64_t>(t0 + tau) * cdim;
            float v0 = r_bf16_to_f32(row[static_cast<int64_t>(s) * vdim + hv * 32 + c2]);
            float v1 = r_bf16_to_f32(row[static_cast<int64_t>(s) * vdim + hv * 32 + c2 + 1]);
            float bp = s_b[p];
            *reinterpret_cast<uint32_t*>(s_Vbf + p * 40 + c2) = r_pack_bf16x2(v0 * bp, v1 * bp);
        } else {
            *reinterpret_cast<uint32_t*>(s_Vbf + p * 40 + c2) = 0u;
        }
    }
    for (int i = tid; i < 48 * 28; i += 128) {
        reinterpret_cast<uint32_t*>(s_Tbf)[i] = 0u;
    }

    static constexpr int kTileM[6] = {0, 1, 1, 2, 2, 2};
    static constexpr int kTileN[6] = {0, 0, 1, 0, 1, 2};
    for (int ti = sw; ti < 6; ti += 4) {
        int m0 = kTileM[ti] * 16;
        int n0 = kTileN[ti] * 16;
        dory2_f32x8_t acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int k0 = 0; k0 < 64; k0 += 16) {
            acc = r_mma_16x16x16_bf16_rr(s_Kbf + m0 * 72 + k0, 72, s_Kbf + n0 * 72 + k0, 72, acc, lane);
        }
        int col = n0 + ml;
        float g_c = s_g[col / 3];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int lr = 2 * j + half;
            int r = m0 + lr;
            float val = (r > col && r < nl) ? (acc[j] * s_b[r] * expf(s_g[r / 3] - g_c)) : 0.0f;
            s_Abf[r * 56 + col] = r_f32_to_bf16(val);
            if (kTileM[ti] == kTileN[ti]) {
                s_diag[kTileM[ti]][lr * 16 + ml] = val;
            }
        }
    }
    __syncthreads();

    for (int i = tid; i < 48 * 32; i += 128) {
        int p = i >> 5;
        int c2 = (i & 31) * 2;
        if (p < nl) {
            float sc = s_b[p] * expf(s_g[p / 3]);
            float2 kf = r_bf16x2_u32_to_f32x2(*reinterpret_cast<const uint32_t*>(s_Kbf + p * 72 + c2));
            *reinterpret_cast<uint32_t*>(s_Kbf + p * 72 + c2) = r_pack_bf16x2(kf.x * sc, kf.y * sc);
        }
    }

    if (sw < 3 && lane < 16) {
        int bi = sw;
        int col = lane;
        float tcol[16];
        #pragma unroll
        for (int r = 0; r < 16; ++r) tcol[r] = 0.0f;
        tcol[col] = 1.0f;
        for (int r = col + 1; r < 16; ++r) {
            float sum = 0.0f;
            for (int j = col; j < r; ++j) sum = fmaf(s_diag[bi][r * 16 + j], tcol[j], sum);
            tcol[r] = -sum;
        }
        int base = bi * 16;
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            s_Tbf[(base + r) * 56 + base + col] = r_f32_to_bf16(tcol[r]);
        }
    }
    __syncthreads();

    auto mul_16x16 = [&](const hip_bfloat16* A, int ldA, const hip_bfloat16* B, int ldB,
                         hip_bfloat16* C, int ldC, float sign) {
        dory2_f32x8_t acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        acc = r_mma_16x16x16_bf16_rc(A, ldA, B, ldB, acc, lane);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            C[(2 * j + half) * ldC + ml] = r_f32_to_bf16(acc[j] * sign);
        }
    };

    if (sw == 0) {
        mul_16x16(s_Tbf + 16 * 56 + 16, 56, s_Abf + 16 * 56 + 0, 56, s_tmp + 0 * 24, 24, -1.0f);
    } else if (sw == 1) {
        mul_16x16(s_Tbf + 32 * 56 + 32, 56, s_Abf + 32 * 56 + 16, 56, s_tmp + 16 * 24, 24, -1.0f);
    }
    __syncthreads();

    if (sw == 0) {
        mul_16x16(s_tmp + 0 * 24, 24, s_Tbf + 0 * 56 + 0, 56, s_Tbf + 16 * 56 + 0, 56, 1.0f);
    } else if (sw == 1) {
        mul_16x16(s_tmp + 16 * 24, 24, s_Tbf + 16 * 56 + 16, 56, s_Tbf + 32 * 56 + 16, 56, 1.0f);
    }
    __syncthreads();

    if (sw == 0) {
        dory2_f32x8_t acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        acc = r_mma_16x16x16_bf16_rc(s_Tbf + 32 * 56 + 16, 56, s_Abf + 16 * 56 + 0, 56, acc, lane);
        acc = r_mma_16x16x16_bf16_rc(s_Tbf + 32 * 56 + 32, 56, s_Abf + 32 * 56 + 0, 56, acc, lane);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            s_tmp[(2 * j + half) * 24 + ml] = r_f32_to_bf16(-acc[j]);
        }
    }
    __syncthreads();

    if (sw == 0) {
        mul_16x16(s_tmp, 24, s_Tbf + 0 * 56 + 0, 56, s_Tbf + 32 * 56 + 0, 56, 1.0f);
    }
    __syncthreads();

    int64_t ch_idx = static_cast<int64_t>(c) * HV + hv;
    hip_bfloat16* u_dst = u_buf + ch_idx * (48 * 32);
    hip_bfloat16* w_dst = w_buf + ch_idx * (48 * 64);

    for (int ti = sw; ti < 6; ti += 4) {
        int m0 = (ti >> 1) * 16;
        int n0 = (ti & 1) * 16;
        dory2_f32x8_t acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        int k_end = m0 + 16;
        for (int k0 = 0; k0 < k_end; k0 += 16) {
            acc = r_mma_16x16x16_bf16_rc(s_Tbf + m0 * 56 + k0, 56, s_Vbf + k0 * 40 + n0, 40, acc, lane);
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            u_dst[(m0 + 2 * j + half) * 32 + n0 + ml] = r_f32_to_bf16(acc[j]);
        }
    }

    for (int ti = sw; ti < 12; ti += 4) {
        int m0 = (ti >> 2) * 16;
        int n0 = (ti & 3) * 16;
        dory2_f32x8_t acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        int k_end = m0 + 16;
        for (int k0 = 0; k0 < k_end; k0 += 16) {
            acc = r_mma_16x16x16_bf16_rc(s_Tbf + m0 * 56 + k0, 56, s_Kbf + k0 * 72 + n0, 72, acc, lane);
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            w_dst[(m0 + 2 * j + half) * 64 + n0 + ml] = r_f32_to_bf16(acc[j]);
        }
    }
}

__global__ void k_gdp_wy_scan(hip_bfloat16* u_buf, const hip_bfloat16* w_buf,
                              const hip_bfloat16* k_norm, const float* g_buf,
                              float* ssm_state, hip_bfloat16* s_hist,
                              int T, int H, int HV, int n_chunks) {
    int hv = blockIdx.x;
    if (hv >= HV) return;
    int tid = threadIdx.x;
    int sw = tid >> 5;
    int lane = tid & 31;
    int ml = lane & 15;
    int half = lane >> 4;
    int h = hv / (HV / H);

    __shared__ float s_S[32 * 68];
    __shared__ hip_bfloat16 s_Sbf[32 * 72];
    __shared__ hip_bfloat16 s_Wbf[48 * 72];
    __shared__ hip_bfloat16 s_Kbf[48 * 72];
    __shared__ hip_bfloat16 s_DVbf[48 * 40];
    __shared__ float s_g[16];

    float* S_h = ssm_state + static_cast<int64_t>(hv) * 32 * 64;
    for (int i = tid; i < 32 * 64; i += 128) {
        int r = i >> 6;
        int col = i & 63;
        float v = S_h[i];
        s_S[r * 68 + col] = v;
        s_Sbf[r * 72 + col] = r_f32_to_bf16(v);
    }
    __syncthreads();

    for (int c = 0; c < n_chunks; ++c) {
        int nt = min(16, T - c * 16);
        int nl = nt * 3;
        int64_t ch_idx = static_cast<int64_t>(c) * HV + hv;
        hip_bfloat16* u_cur = u_buf + ch_idx * (48 * 32);
        const hip_bfloat16* w_cur = w_buf + ch_idx * (48 * 64);
        const hip_bfloat16* k_cur = k_norm + (static_cast<int64_t>(c) * H + h) * (48 * 64);
        hip_bfloat16* sh_dst = s_hist + ch_idx * (32 * 64);

        if (tid < 16) s_g[tid] = g_buf[ch_idx * 16 + tid];
        for (int i = tid; i < 32 * 8; i += 128) {
            int r = i >> 3;
            int c8 = (i & 7) * 8;
            *reinterpret_cast<uint4*>(sh_dst + r * 64 + c8) = *reinterpret_cast<const uint4*>(s_Sbf + r * 72 + c8);
        }
        for (int i = tid; i < 48 * 8; i += 128) {
            int r = i >> 3;
            int c8 = (i & 7) * 8;
            *reinterpret_cast<uint4*>(s_Wbf + r * 72 + c8) = *reinterpret_cast<const uint4*>(w_cur + r * 64 + c8);
            *reinterpret_cast<uint4*>(s_Kbf + r * 72 + c8) = *reinterpret_cast<const uint4*>(k_cur + r * 64 + c8);
        }
        __syncthreads();

        float g_last = s_g[nt - 1];
        float d_last = expf(g_last);

        for (int ti = sw; ti < 6; ti += 4) {
            int m0 = (ti >> 1) * 16;
            int n0 = (ti & 1) * 16;
            dory2_f32x8_t acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int k0 = 0; k0 < 64; k0 += 16) {
                acc = r_mma_16x16x16_bf16_rr(s_Wbf + m0 * 72 + k0, 72, s_Sbf + n0 * 72 + k0, 72, acc, lane);
            }
            int col = n0 + ml;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int r = m0 + 2 * j + half;
                float uval = r_bf16_to_f32(u_cur[r * 32 + col]);
                float dv = uval - acc[j];
                u_cur[r * 32 + col] = r_f32_to_bf16(dv);
                float e = (r < nl) ? expf(g_last - s_g[r / 3]) : 0.0f;
                s_DVbf[r * 40 + col] = r_f32_to_bf16(dv * e);
            }
        }
        __syncthreads();

        for (int ti = sw; ti < 8; ti += 4) {
            int m0 = (ti >> 2) * 16;
            int n0 = (ti & 3) * 16;
            int col = n0 + ml;
            dory2_f32x8_t acc;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                acc[j] = s_S[(m0 + 2 * j + half) * 68 + col] * d_last;
            }
            #pragma unroll
            for (int k0 = 0; k0 < 48; k0 += 16) {
                acc = r_mma_16x16x16_bf16_cc(s_DVbf + k0 * 40 + m0, 40, s_Kbf + k0 * 72 + n0, 72, acc, lane);
            }
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int r = m0 + 2 * j + half;
                s_S[r * 68 + col] = acc[j];
                s_Sbf[r * 72 + col] = r_f32_to_bf16(acc[j]);
            }
        }
        __syncthreads();
    }

    for (int i = tid; i < 32 * 64; i += 128) {
        int r = i >> 6;
        int col = i & 63;
        S_h[i] = s_S[r * 68 + col];
    }
}

__global__ void k_gdp_wy_output(const hip_bfloat16* conv_out, const hip_bfloat16* dv_buf,
                                const hip_bfloat16* k_norm, const hip_bfloat16* s_hist,
                                const float* g_buf, hip_bfloat16* out,
                                int T, int H, int HV) {
    int c = blockIdx.x;
    int hv = blockIdx.y;
    if (hv >= HV) return;
    int t0 = c * 16;
    int nt = min(16, T - t0);
    int nl = nt * 3;
    int tid = threadIdx.x;
    int sw = tid >> 5;
    int lane = tid & 31;
    int ml = lane & 15;
    int half = lane >> 4;
    int h = hv / (HV / H);
    int vdim = HV * 32;
    int kdim = H * 64;
    int cdim = 3 * vdim + 4 * kdim;
    int64_t ch_idx = static_cast<int64_t>(c) * HV + hv;

    __shared__ hip_bfloat16 s_Qbf[16 * 72];
    __shared__ hip_bfloat16 s_Kbf[48 * 72];
    __shared__ hip_bfloat16 s_Sbf[32 * 72];
    __shared__ hip_bfloat16 s_DVbf[48 * 40];
    __shared__ hip_bfloat16 s_Mbf[16 * 56];
    __shared__ float s_g[16];

    if (tid < 16) s_g[tid] = g_buf[ch_idx * 16 + tid];
    const hip_bfloat16* k_cur = k_norm + (static_cast<int64_t>(c) * H + h) * (48 * 64);
    const hip_bfloat16* sh_cur = s_hist + ch_idx * (32 * 64);
    const hip_bfloat16* dv_cur = dv_buf + ch_idx * (48 * 32);

    for (int i = tid; i < 48 * 8; i += 128) {
        int r = i >> 3;
        int c8 = (i & 7) * 8;
        *reinterpret_cast<uint4*>(s_Kbf + r * 72 + c8) = *reinterpret_cast<const uint4*>(k_cur + r * 64 + c8);
    }
    for (int i = tid; i < 32 * 8; i += 128) {
        int r = i >> 3;
        int c8 = (i & 7) * 8;
        *reinterpret_cast<uint4*>(s_Sbf + r * 72 + c8) = *reinterpret_cast<const uint4*>(sh_cur + r * 64 + c8);
    }
    for (int i = tid; i < 48 * 4; i += 128) {
        int r = i >> 2;
        int c8 = (i & 3) * 8;
        *reinterpret_cast<uint4*>(s_DVbf + r * 40 + c8) = *reinterpret_cast<const uint4*>(dv_cur + r * 32 + c8);
    }
    for (int tau = sw; tau < 16; tau += 4) {
        int c0 = lane * 2;
        if (tau < nt) {
            const hip_bfloat16* row = conv_out + static_cast<int64_t>(t0 + tau) * cdim;
            int64_t qoff = static_cast<int64_t>(3) * vdim + static_cast<int64_t>(3) * kdim + h * 64 + c0;
            float q0 = r_bf16_to_f32(row[qoff]);
            float q1 = r_bf16_to_f32(row[qoff + 1]);
            float qinv = 0.125f * rsqrtf(subwarp32_sum(q0 * q0 + q1 * q1) + 1e-6f);
            *reinterpret_cast<uint32_t*>(s_Qbf + tau * 72 + c0) = r_pack_bf16x2(q0 * qinv, q1 * qinv);
        } else {
            *reinterpret_cast<uint32_t*>(s_Qbf + tau * 72 + c0) = 0u;
        }
    }
    __syncthreads();

    if (sw < 3) {
        int n0 = sw * 16;
        dory2_f32x8_t acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int k0 = 0; k0 < 64; k0 += 16) {
            acc = r_mma_16x16x16_bf16_rr(s_Qbf + k0, 72, s_Kbf + n0 * 72 + k0, 72, acc, lane);
        }
        int col = n0 + ml;
        float g_c = s_g[col / 3];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int r = 2 * j + half;
            float m = (r < nt && col <= r * 3 + 2 && col < nl) ? (acc[j] * expf(s_g[r] - g_c)) : 0.0f;
            s_Mbf[r * 56 + col] = r_f32_to_bf16(m);
        }
    }
    __syncthreads();

    if (sw < 2) {
        int n0 = sw * 16;
        dory2_f32x8_t acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int k0 = 0; k0 < 64; k0 += 16) {
            acc = r_mma_16x16x16_bf16_rr(s_Qbf + k0, 72, s_Sbf + n0 * 72 + k0, 72, acc, lane);
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            acc[j] *= expf(s_g[2 * j + half]);
        }
        #pragma unroll
        for (int k0 = 0; k0 < 48; k0 += 16) {
            acc = r_mma_16x16x16_bf16_rc(s_Mbf + k0, 56, s_DVbf + k0 * 40 + n0, 40, acc, lane);
        }
        int col = n0 + ml;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int r = 2 * j + half;
            if (r < nt) {
                out[static_cast<int64_t>(t0 + r) * vdim + hv * 32 + col] = r_f32_to_bf16(acc[j]);
            }
        }
    }
}

__global__ void k_gdp_recurrence(const hip_bfloat16* conv_out, const hip_bfloat16* b_in, const hip_bfloat16* a_in,
                                 const float* A_log, const float* dt_bias, float* ssm_state, hip_bfloat16* out,
                                 float* ssm_ckpt, int T, int M, int H, int HV, int K, int V) {
    int hv = blockIdx.x;
    if (hv >= HV) return;
    int tid = threadIdx.x;
    int grp = tid >> 5;
    int lane = tid & 31;
    int n_grp = blockDim.x >> 5;

    int h = hv / (HV / H);
    int vdim = HV * V;
    int kdim = H * K;
    int cdim = M * vdim + (M + 1) * kdim;

    __shared__ float s_q[64];
    __shared__ float s_k[4][64];
    __shared__ float s_v[4][32];
    __shared__ float s_beta[4];
    __shared__ float s_decay;
    __shared__ float s_red[32];

    float* S_h = ssm_state + static_cast<int64_t>(hv) * V * K;
    int64_t ckpt_stride = static_cast<int64_t>(HV) * V * K;
    float2 s_reg[4];
    for (int i = 0; i < 4; ++i) {
        int r = grp + i * n_grp;
        if (r < V && (lane * 2 + 1) < K) {
            s_reg[i] = reinterpret_cast<const float2*>(S_h + static_cast<int64_t>(r) * K)[lane];
        } else {
            s_reg[i] = make_float2(0.0f, 0.0f);
        }
    }

    float neg_A = -expf(A_log[hv]);
    float dt_b = dt_bias[hv];
    float scale = rsqrtf(static_cast<float>(K));
    bool fast_m3_k64 = (K == 64 && V == 32 && M == 3 && n_grp >= 8);

    for (int t = 0; t < T; ++t) {
        const hip_bfloat16* row = conv_out + static_cast<int64_t>(t) * cdim;
        if (fast_m3_k64) {
            int c0 = lane * 2;
            if (grp == 0) {
                int64_t qoff = static_cast<int64_t>(3) * vdim + static_cast<int64_t>(3) * kdim + h * 64 + c0;
                float q0 = r_bf16_to_f32(row[qoff]);
                float q1 = r_bf16_to_f32(row[qoff + 1]);
                float qinv = scale * rsqrtf(subwarp32_sum(q0 * q0 + q1 * q1) + 1e-6f);
                s_q[c0] = q0 * qinv;
                s_q[c0 + 1] = q1 * qinv;
            } else if (grp <= 3) {
                int s = grp - 1;
                int64_t koff = static_cast<int64_t>(3) * vdim + static_cast<int64_t>(s) * kdim + h * 64 + c0;
                float k0 = r_bf16_to_f32(row[koff]);
                float k1 = r_bf16_to_f32(row[koff + 1]);
                float kinv = rsqrtf(subwarp32_sum(k0 * k0 + k1 * k1) + 1e-6f);
                s_k[s][c0] = k0 * kinv;
                s_k[s][c0 + 1] = k1 * kinv;
            } else if (grp <= 6) {
                int s = grp - 4;
                s_v[s][lane] = r_bf16_to_f32(row[static_cast<int64_t>(s) * vdim + hv * 32 + lane]);
            } else if (grp == 7 && lane == 0) {
                float a_val = r_bf16_to_f32(a_in[static_cast<int64_t>(t) * HV + hv]);
                s_decay = expf(neg_A * r_softplus(a_val + dt_b));
                for (int s = 0; s < 3; ++s) {
                    s_beta[s] = r_sigmoid(r_bf16_to_f32(b_in[(static_cast<int64_t>(t) * 3 + s) * HV + hv]));
                }
            }
            __syncthreads();
        } else {
            if (tid == 0) {
                float a_val = r_bf16_to_f32(a_in[static_cast<int64_t>(t) * HV + hv]);
                s_decay = expf(neg_A * r_softplus(a_val + dt_b));
                for (int s = 0; s < M; ++s) {
                    s_beta[s] = r_sigmoid(r_bf16_to_f32(b_in[(static_cast<int64_t>(t) * M + s) * HV + hv]));
                }
            }
            if (tid < K) s_q[tid] = r_bf16_to_f32(row[static_cast<int64_t>(M) * vdim + static_cast<int64_t>(M) * kdim + h * K + tid]);
            __syncthreads();
            float qsq = (tid < K) ? (s_q[tid] * s_q[tid]) : 0.0f;
            float qinv = scale * rsqrtf(block_sum(qsq, s_red) + 1e-6f);
            if (tid < K) s_q[tid] *= qinv;
            for (int s = 0; s < M; ++s) {
                if (tid < K) s_k[s][tid] = r_bf16_to_f32(row[static_cast<int64_t>(M) * vdim + static_cast<int64_t>(s) * kdim + h * K + tid]);
                if (tid < V) s_v[s][tid] = r_bf16_to_f32(row[static_cast<int64_t>(s) * vdim + hv * V + tid]);
                __syncthreads();
                float ksq = (tid < K) ? (s_k[s][tid] * s_k[s][tid]) : 0.0f;
                float kinv = rsqrtf(block_sum(ksq, s_red) + 1e-6f);
                if (tid < K) s_k[s][tid] *= kinv;
            }
            __syncthreads();
        }

        float dm = s_decay;
        for (int i = 0; i < 4; ++i) {
            s_reg[i].x *= dm;
            s_reg[i].y *= dm;
        }
        int c0 = lane * 2;
        for (int s = 0; s < M; ++s) {
            float k0 = s_k[s][c0], k1 = s_k[s][c0 + 1];
            float bs = s_beta[s];
            for (int i = 0; i < 4; ++i) {
                int r = grp + i * n_grp;
                if (r < V) {
                    float pred = subwarp32_sum(s_reg[i].x * k0 + s_reg[i].y * k1);
                    float dv = (s_v[s][r] - pred) * bs;
                    s_reg[i].x = fmaf(dv, k0, s_reg[i].x);
                    s_reg[i].y = fmaf(dv, k1, s_reg[i].y);
                }
            }
        }
        float q0 = s_q[c0], q1 = s_q[c0 + 1];
        for (int i = 0; i < 4; ++i) {
            int r = grp + i * n_grp;
            if (r < V) {
                float acc = subwarp32_sum(s_reg[i].x * q0 + s_reg[i].y * q1);
                if (lane == 0) out[static_cast<int64_t>(t) * vdim + hv * V + r] = r_f32_to_bf16(acc);
            }
        }
        if (ssm_ckpt && t + 1 < T) {
            float* C_h = ssm_ckpt + static_cast<int64_t>(t) * ckpt_stride + static_cast<int64_t>(hv) * V * K;
            for (int i = 0; i < 4; ++i) {
                int r = grp + i * n_grp;
                if (r < V && (lane * 2 + 1) < K) {
                    reinterpret_cast<float2*>(C_h + static_cast<int64_t>(r) * K)[lane] = s_reg[i];
                }
            }
        }
        if (t + 1 < T) __syncthreads();
    }

    for (int i = 0; i < 4; ++i) {
        int r = grp + i * n_grp;
        if (r < V && (lane * 2 + 1) < K) {
            reinterpret_cast<float2*>(S_h + static_cast<int64_t>(r) * K)[lane] = s_reg[i];
        }
    }
}

__global__ void k_gdp_gated_group_rmsnorm(const hip_bfloat16* x, const hip_bfloat16* z, const hip_bfloat16* w,
                                          hip_bfloat16* out, int T, int D, int group_size, float eps) {
    __shared__ float smem[32];
    int g = blockIdx.x;
    int t = blockIdx.y;
    if (g >= D / group_size || t >= T) return;
    int64_t row_base = static_cast<int64_t>(t) * D + g * group_size;
    int w_base = g * group_size;
    int tid = threadIdx.x;
    if (group_size <= static_cast<int>(blockDim.x) * 2) {
        float y0 = 0.0f, y1 = 0.0f, ss = 0.0f;
        if (tid < group_size) {
            y0 = r_bf16_to_f32(x[row_base + tid]) * r_silu(r_bf16_to_f32(z[row_base + tid]));
            ss = fmaf(y0, y0, ss);
        }
        int i1 = tid + static_cast<int>(blockDim.x);
        if (i1 < group_size) {
            y1 = r_bf16_to_f32(x[row_base + i1]) * r_silu(r_bf16_to_f32(z[row_base + i1]));
            ss = fmaf(y1, y1, ss);
        }
        float total = block_sum(ss, smem);
        float rstd = rsqrtf(total / static_cast<float>(group_size) + eps);
        if (tid < group_size) {
            float n0 = r_bf16_to_f32(r_f32_to_bf16(y0 * rstd));
            out[row_base + tid] = r_f32_to_bf16(n0 * r_bf16_to_f32(w[w_base + tid]));
        }
        if (i1 < group_size) {
            float n1 = r_bf16_to_f32(r_f32_to_bf16(y1 * rstd));
            out[row_base + i1] = r_f32_to_bf16(n1 * r_bf16_to_f32(w[w_base + i1]));
        }
        return;
    }
    float ss = 0.0f;
    for (int i = tid; i < group_size; i += blockDim.x) {
        float y = r_bf16_to_f32(x[row_base + i]) * r_silu(r_bf16_to_f32(z[row_base + i]));
        ss = fmaf(y, y, ss);
    }
    float total = block_sum(ss, smem);
    float rstd = rsqrtf(total / static_cast<float>(group_size) + eps);
    for (int i = tid; i < group_size; i += blockDim.x) {
        float y = r_bf16_to_f32(x[row_base + i]) * r_silu(r_bf16_to_f32(z[row_base + i]));
        float n0 = r_bf16_to_f32(r_f32_to_bf16(y * rstd));
        out[row_base + i] = r_f32_to_bf16(n0 * r_bf16_to_f32(w[w_base + i]));
    }
}

__global__ void k_kv_cache_write(const hip_bfloat16* k_in, const hip_bfloat16* v_in,
                                 hip_bfloat16* k_cache, hip_bfloat16* v_cache,
                                 const int32_t* block_table, const int32_t* d_pos,
                                 int T, int kv_dim, int start_pos) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (idx >= kv_dim || t >= T) return;
    int pos = (d_pos ? d_pos[0] : start_pos) + t;
    int phys_pos = (block_table[pos >> 6] << 6) | (pos & 63);
    int64_t dst = static_cast<int64_t>(phys_pos) * kv_dim + idx;
    int64_t src = static_cast<int64_t>(t) * kv_dim + idx;
    k_cache[dst] = k_in[src];
    v_cache[dst] = v_in[src];
}

__global__ void k_kv_cache_write_fp8(const hip_bfloat16* k_in, const hip_bfloat16* v_in,
                                     uint8_t* k_cache, uint8_t* v_cache, float* k_scale, float* v_scale,
                                     const int32_t* block_table, const int32_t* d_pos,
                                     int T, int n_kv_heads, int head_dim, int start_pos) {
    int kv_h = blockIdx.x;
    int t = blockIdx.y;
    int lane = threadIdx.x & 31;
    if (kv_h >= n_kv_heads || t >= T) return;
    int pos = (d_pos ? d_pos[0] : start_pos) + t;
    int phys_pos = (block_table[pos >> 6] << 6) | (pos & 63);
    int64_t src_off = (static_cast<int64_t>(t) * n_kv_heads + kv_h) * head_dim + lane * 4;
    uint2 kv2 = *reinterpret_cast<const uint2*>(k_in + src_off);
    uint2 vv2 = *reinterpret_cast<const uint2*>(v_in + src_off);
    float2 kf0 = r_bf16x2_u32_to_f32x2(kv2.x);
    float2 kf1 = r_bf16x2_u32_to_f32x2(kv2.y);
    float2 vf0 = r_bf16x2_u32_to_f32x2(vv2.x);
    float2 vf1 = r_bf16x2_u32_to_f32x2(vv2.y);
    float km = fmaxf(fmaxf(fabsf(kf0.x), fabsf(kf0.y)), fmaxf(fabsf(kf1.x), fabsf(kf1.y)));
    float vm = fmaxf(fmaxf(fabsf(vf0.x), fabsf(vf0.y)), fmaxf(fabsf(vf1.x), fabsf(vf1.y)));
    float k_amax = subwarp32_max(km);
    float v_amax = subwarp32_max(vm);
    float ks = (k_amax > 0.0f) ? (k_amax / 448.0f) : 1.0f;
    float vs = (v_amax > 0.0f) ? (v_amax / 448.0f) : 1.0f;
    float inv_ks = 1.0f / ks;
    float inv_vs = 1.0f / vs;
    int64_t sc_idx = static_cast<int64_t>(phys_pos) * n_kv_heads + kv_h;
    if (lane == 0) {
        k_scale[sc_idx] = ks;
        v_scale[sc_idx] = vs;
    }
    uint32_t kpack =
        static_cast<uint32_t>(r_f32_to_fp8_e4m3(kf0.x * inv_ks)) |
        (static_cast<uint32_t>(r_f32_to_fp8_e4m3(kf0.y * inv_ks)) << 8u) |
        (static_cast<uint32_t>(r_f32_to_fp8_e4m3(kf1.x * inv_ks)) << 16u) |
        (static_cast<uint32_t>(r_f32_to_fp8_e4m3(kf1.y * inv_ks)) << 24u);
    uint32_t vpack =
        static_cast<uint32_t>(r_f32_to_fp8_e4m3(vf0.x * inv_vs)) |
        (static_cast<uint32_t>(r_f32_to_fp8_e4m3(vf0.y * inv_vs)) << 8u) |
        (static_cast<uint32_t>(r_f32_to_fp8_e4m3(vf1.x * inv_vs)) << 16u) |
        (static_cast<uint32_t>(r_f32_to_fp8_e4m3(vf1.y * inv_vs)) << 24u);
    reinterpret_cast<uint32_t*>(k_cache + sc_idx * head_dim)[lane] = kpack;
    reinterpret_cast<uint32_t*>(v_cache + sc_idx * head_dim)[lane] = vpack;
}

__global__ void k_gqa_attn(const hip_bfloat16* q_in, const hip_bfloat16* k_cache, const hip_bfloat16* v_cache,
                           hip_bfloat16* out, const int32_t* block_table, const int32_t* d_pos,
                           int T, int n_q_heads, int n_kv_heads, int head_dim,
                           int start_pos, float scale) {
    int qh = blockIdx.x;
    int t = blockIdx.y;
    int lane = threadIdx.x & 31;
    if (qh >= n_q_heads || t >= T) return;
    int kv_h = qh / (n_q_heads / n_kv_heads);
    int kv_dim = n_kv_heads * head_dim;
    int q_dim = n_q_heads * head_dim;
    int seq_len = (d_pos ? d_pos[0] : start_pos) + t + 1;

    const hip_bfloat16* qr = q_in + static_cast<int64_t>(t) * q_dim + qh * head_dim;
    float q0 = r_bf16_to_f32(qr[lane * 4 + 0]);
    float q1 = r_bf16_to_f32(qr[lane * 4 + 1]);
    float q2 = r_bf16_to_f32(qr[lane * 4 + 2]);
    float q3 = r_bf16_to_f32(qr[lane * 4 + 3]);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float m_max = -INFINITY;
    float l_sum = 0.0f;

    for (int pos = 0; pos < seq_len; ++pos) {
        int phys_pos = (block_table[pos >> 6] << 6) | (pos & 63);
        int64_t off = static_cast<int64_t>(phys_pos) * kv_dim + kv_h * head_dim + lane * 4;
        float dot = q0 * r_bf16_to_f32(k_cache[off + 0]) + q1 * r_bf16_to_f32(k_cache[off + 1]) +
                    q2 * r_bf16_to_f32(k_cache[off + 2]) + q3 * r_bf16_to_f32(k_cache[off + 3]);
        float score = subwarp32_sum(dot) * scale;
        float m_new = fmaxf(m_max, score);
        float exp_old = (m_max == -INFINITY) ? 0.0f : expf(m_max - m_new);
        float exp_cur = expf(score - m_new);
        l_sum = l_sum * exp_old + exp_cur;
        a0 = a0 * exp_old + r_bf16_to_f32(v_cache[off + 0]) * exp_cur;
        a1 = a1 * exp_old + r_bf16_to_f32(v_cache[off + 1]) * exp_cur;
        a2 = a2 * exp_old + r_bf16_to_f32(v_cache[off + 2]) * exp_cur;
        a3 = a3 * exp_old + r_bf16_to_f32(v_cache[off + 3]) * exp_cur;
        m_max = m_new;
    }
    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    hip_bfloat16* dst = out + static_cast<int64_t>(t) * q_dim + qh * head_dim + lane * 4;
    dst[0] = r_f32_to_bf16(a0 * inv_l);
    dst[1] = r_f32_to_bf16(a1 * inv_l);
    dst[2] = r_f32_to_bf16(a2 * inv_l);
    dst[3] = r_f32_to_bf16(a3 * inv_l);
}

__global__ void k_gqa_attn_fp8(const hip_bfloat16* q_in, const uint8_t* k_cache, const uint8_t* v_cache,
                               const float* k_scale, const float* v_scale,
                               hip_bfloat16* out, const int32_t* block_table, const int32_t* d_pos,
                               int T, int n_q_heads, int n_kv_heads, int head_dim,
                               int start_pos, float scale) {
    int qh = blockIdx.x;
    int t = blockIdx.y;
    int lane = threadIdx.x & 31;
    if (qh >= n_q_heads || t >= T) return;
    int kv_h = qh / (n_q_heads / n_kv_heads);
    int q_dim = n_q_heads * head_dim;
    int seq_len = (d_pos ? d_pos[0] : start_pos) + t + 1;

    const hip_bfloat16* qr = q_in + static_cast<int64_t>(t) * q_dim + qh * head_dim;
    float q0 = r_bf16_to_f32(qr[lane * 4 + 0]);
    float q1 = r_bf16_to_f32(qr[lane * 4 + 1]);
    float q2 = r_bf16_to_f32(qr[lane * 4 + 2]);
    float q3 = r_bf16_to_f32(qr[lane * 4 + 3]);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float m_max = -INFINITY;
    float l_sum = 0.0f;

    for (int pos = 0; pos < seq_len; ++pos) {
        int phys_pos = (block_table[pos >> 6] << 6) | (pos & 63);
        int64_t sc_idx = static_cast<int64_t>(phys_pos) * n_kv_heads + kv_h;
        uint32_t kb = reinterpret_cast<const uint32_t*>(k_cache + sc_idx * head_dim)[lane];
        float2 kf0 = r_fp8x2_e4m3(static_cast<uint16_t>(kb & 0xFFFFu));
        float2 kf1 = r_fp8x2_e4m3(static_cast<uint16_t>(kb >> 16u));
        float dot = q0 * kf0.x + q1 * kf0.y + q2 * kf1.x + q3 * kf1.y;
        float score = subwarp32_sum(dot) * (scale * k_scale[sc_idx]);
        float m_new = fmaxf(m_max, score);
        float exp_old = (m_max == -INFINITY) ? 0.0f : expf(m_max - m_new);
        float exp_cur = expf(score - m_new);
        l_sum = l_sum * exp_old + exp_cur;
        uint32_t vb = reinterpret_cast<const uint32_t*>(v_cache + sc_idx * head_dim)[lane];
        float2 vf0 = r_fp8x2_e4m3(static_cast<uint16_t>(vb & 0xFFFFu));
        float2 vf1 = r_fp8x2_e4m3(static_cast<uint16_t>(vb >> 16u));
        float pvs = exp_cur * v_scale[sc_idx];
        a0 = a0 * exp_old + vf0.x * pvs;
        a1 = a1 * exp_old + vf0.y * pvs;
        a2 = a2 * exp_old + vf1.x * pvs;
        a3 = a3 * exp_old + vf1.y * pvs;
        m_max = m_new;
    }
    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    hip_bfloat16* dst = out + static_cast<int64_t>(t) * q_dim + qh * head_dim + lane * 4;
    dst[0] = r_f32_to_bf16(a0 * inv_l);
    dst[1] = r_f32_to_bf16(a1 * inv_l);
    dst[2] = r_f32_to_bf16(a2 * inv_l);
    dst[3] = r_f32_to_bf16(a3 * inv_l);
}

__global__ void k_gqa_attn_splitk(const hip_bfloat16* q_in, const hip_bfloat16* k_cache, const hip_bfloat16* v_cache,
                                  const int32_t* block_table, const int32_t* d_pos,
                                  float* part_o, float* part_ml,
                                  int T, int n_q_heads, int n_kv_heads, int head_dim,
                                  int start_pos, int n_splits, float scale) {
    int kv_h = blockIdx.x;
    int sp = blockIdx.y;
    if (kv_h >= n_kv_heads || sp >= n_splits) return;
    int gqa_ratio = n_q_heads / n_kv_heads;
    int t_tile = max(1, min(8, 32 / gqa_ratio));
    int t_base = blockIdx.z * t_tile;
    if (t_base >= T) return;
    int nt = min(t_tile, T - t_base);
    int n_grp = gqa_ratio * nt;
    int tid = threadIdx.x;
    int grp = tid >> 5;
    int lane = tid & 31;
    int kv_dim = n_kv_heads * head_dim;
    int q_dim = n_q_heads * head_dim;
    int base_pos = d_pos ? d_pos[0] : start_pos;
    int max_seq_len = base_pos + t_base + nt;
    int chunk = (max_seq_len + n_splits - 1) / n_splits;
    int p0 = sp * chunk;
    int p1 = min(max_seq_len, p0 + chunk);

    int t = 0;
    int qh = 0;
    int my_q_pos = 0;
    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
    if (grp < n_grp) {
        int t_loc = grp / gqa_ratio;
        int g = grp - t_loc * gqa_ratio;
        t = t_base + t_loc;
        qh = kv_h * gqa_ratio + g;
        my_q_pos = base_pos + t;
        if (p0 < p1) {
            const hip_bfloat16* qr = q_in + static_cast<int64_t>(t) * q_dim + qh * head_dim + lane * 4;
            uint2 qv2 = *reinterpret_cast<const uint2*>(qr);
            float2 qf0 = r_bf16x2_u32_to_f32x2(qv2.x);
            float2 qf1 = r_bf16x2_u32_to_f32x2(qv2.y);
            q0 = qf0.x; q1 = qf0.y; q2 = qf1.x; q3 = qf1.y;
        }
    }

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float m_max = -INFINITY;
    float l_sum = 0.0f;

    __shared__ uint2 sK[16 * 32];
    __shared__ uint2 sV[16 * 32];

    for (int kp0 = p0; kp0 < p1; kp0 += 16) {
        int n_kv = min(16, p1 - kp0);
        for (int i = tid; i < n_kv * 32; i += blockDim.x) {
            int r = i >> 5;
            int c = i & 31;
            int kp = kp0 + r;
            int phys = (block_table[kp >> 6] << 6) | (kp & 63);
            int64_t off = static_cast<int64_t>(phys) * kv_dim + kv_h * head_dim + c * 4;
            sK[r * 32 + c] = *reinterpret_cast<const uint2*>(k_cache + off);
            sV[r * 32 + c] = *reinterpret_cast<const uint2*>(v_cache + off);
        }
        __syncthreads();

        if (grp < n_grp && my_q_pos >= kp0) {
            int lim = min(n_kv, my_q_pos - kp0 + 1);
            for (int j = 0; j < lim; ++j) {
                uint2 kv2 = sK[j * 32 + lane];
                float2 kf0 = r_bf16x2_u32_to_f32x2(kv2.x);
                float2 kf1 = r_bf16x2_u32_to_f32x2(kv2.y);
                float dot = q0 * kf0.x + q1 * kf0.y + q2 * kf1.x + q3 * kf1.y;
                float score = subwarp32_sum(dot) * scale;
                float m_new = fmaxf(m_max, score);
                float exp_old = (m_max == -INFINITY) ? 0.0f : expf(m_max - m_new);
                float exp_cur = expf(score - m_new);
                l_sum = l_sum * exp_old + exp_cur;
                uint2 vv2 = sV[j * 32 + lane];
                float2 vf0 = r_bf16x2_u32_to_f32x2(vv2.x);
                float2 vf1 = r_bf16x2_u32_to_f32x2(vv2.y);
                a0 = a0 * exp_old + vf0.x * exp_cur;
                a1 = a1 * exp_old + vf0.y * exp_cur;
                a2 = a2 * exp_old + vf1.x * exp_cur;
                a3 = a3 * exp_old + vf1.y * exp_cur;
                m_max = m_new;
            }
        }
        __syncthreads();
    }

    if (grp < n_grp) {
        int64_t slot_idx = (static_cast<int64_t>(t) * n_q_heads + qh) * n_splits + sp;
        float* dst_o = part_o + slot_idx * head_dim + lane * 4;
        dst_o[0] = a0; dst_o[1] = a1; dst_o[2] = a2; dst_o[3] = a3;
        if (lane == 0) {
            part_ml[slot_idx * 2 + 0] = m_max;
            part_ml[slot_idx * 2 + 1] = l_sum;
        }
    }
}

__global__ void k_gqa_attn_splitk_fp8(const hip_bfloat16* q_in, const uint8_t* k_cache, const uint8_t* v_cache,
                                      const float* k_scale, const float* v_scale,
                                      const int32_t* block_table, const int32_t* d_pos,
                                      float* part_o, float* part_ml,
                                      int T, int n_q_heads, int n_kv_heads, int head_dim,
                                      int start_pos, int n_splits, float scale) {
    __shared__ float s_lut[256];
    for (int i = threadIdx.x; i < 256; i += blockDim.x) s_lut[i] = r_fp8_e4m3(static_cast<uint8_t>(i));
    __syncthreads();
    int kv_h = blockIdx.x;
    int sp = blockIdx.y;
    if (kv_h >= n_kv_heads || sp >= n_splits) return;
    int gqa_ratio = n_q_heads / n_kv_heads;
    int t_tile = max(1, min(8, 32 / gqa_ratio));
    int t_base = blockIdx.z * t_tile;
    if (t_base >= T) return;
    int nt = min(t_tile, T - t_base);
    int n_grp = gqa_ratio * nt;
    int tid = threadIdx.x;
    int grp = tid >> 5;
    int lane = tid & 31;
    int q_dim = n_q_heads * head_dim;
    int base_pos = d_pos ? d_pos[0] : start_pos;
    int max_seq_len = base_pos + t_base + nt;
    int chunk = (max_seq_len + n_splits - 1) / n_splits;
    int p0 = sp * chunk;
    int p1 = min(max_seq_len, p0 + chunk);

    int t = 0;
    int qh = 0;
    int my_q_pos = 0;
    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
    if (grp < n_grp) {
        int t_loc = grp / gqa_ratio;
        int g = grp - t_loc * gqa_ratio;
        t = t_base + t_loc;
        qh = kv_h * gqa_ratio + g;
        my_q_pos = base_pos + t;
        if (p0 < p1) {
            const hip_bfloat16* qr = q_in + static_cast<int64_t>(t) * q_dim + qh * head_dim + lane * 4;
            uint2 qv2 = *reinterpret_cast<const uint2*>(qr);
            float2 qf0 = r_bf16x2_u32_to_f32x2(qv2.x);
            float2 qf1 = r_bf16x2_u32_to_f32x2(qv2.y);
            q0 = qf0.x; q1 = qf0.y; q2 = qf1.x; q3 = qf1.y;
        }
    }

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float m_max = -INFINITY;
    float l_sum = 0.0f;

    __shared__ uint2 sK[16 * 32];
    __shared__ uint2 sV[16 * 32];

    for (int kp0 = p0; kp0 < p1; kp0 += 16) {
        int n_kv = min(16, p1 - kp0);
        for (int i = tid; i < n_kv * 32; i += blockDim.x) {
            int r = i >> 5;
            int c = i & 31;
            int kp = kp0 + r;
            int phys = (block_table[kp >> 6] << 6) | (kp & 63);
            int64_t sc_idx = static_cast<int64_t>(phys) * n_kv_heads + kv_h;
            float ks = __shfl((c == 0) ? k_scale[sc_idx] : 0.0f, 0, 32);
            float vs = __shfl((c == 0) ? v_scale[sc_idx] : 0.0f, 0, 32);
            uint32_t kb = reinterpret_cast<const uint32_t*>(k_cache + sc_idx * head_dim)[c];
            sK[r * 32 + c] = make_uint2(r_pack_bf16x2(s_lut[kb & 0xFFu] * ks, s_lut[(kb >> 8u) & 0xFFu] * ks),
                                        r_pack_bf16x2(s_lut[(kb >> 16u) & 0xFFu] * ks, s_lut[kb >> 24u] * ks));
            uint32_t vb = reinterpret_cast<const uint32_t*>(v_cache + sc_idx * head_dim)[c];
            sV[r * 32 + c] = make_uint2(r_pack_bf16x2(s_lut[vb & 0xFFu] * vs, s_lut[(vb >> 8u) & 0xFFu] * vs),
                                        r_pack_bf16x2(s_lut[(vb >> 16u) & 0xFFu] * vs, s_lut[vb >> 24u] * vs));
        }
        __syncthreads();

        if (grp < n_grp && my_q_pos >= kp0) {
            int lim = min(n_kv, my_q_pos - kp0 + 1);
            for (int j = 0; j < lim; ++j) {
                uint2 kv2 = sK[j * 32 + lane];
                float2 kf0 = r_bf16x2_u32_to_f32x2(kv2.x);
                float2 kf1 = r_bf16x2_u32_to_f32x2(kv2.y);
                float dot = q0 * kf0.x + q1 * kf0.y + q2 * kf1.x + q3 * kf1.y;
                float score = subwarp32_sum(dot) * scale;
                float m_new = fmaxf(m_max, score);
                float exp_old = (m_max == -INFINITY) ? 0.0f : expf(m_max - m_new);
                float exp_cur = expf(score - m_new);
                l_sum = l_sum * exp_old + exp_cur;
                uint2 vv2 = sV[j * 32 + lane];
                float2 vf0 = r_bf16x2_u32_to_f32x2(vv2.x);
                float2 vf1 = r_bf16x2_u32_to_f32x2(vv2.y);
                a0 = a0 * exp_old + vf0.x * exp_cur;
                a1 = a1 * exp_old + vf0.y * exp_cur;
                a2 = a2 * exp_old + vf1.x * exp_cur;
                a3 = a3 * exp_old + vf1.y * exp_cur;
                m_max = m_new;
            }
        }
        __syncthreads();
    }

    if (grp < n_grp) {
        int64_t slot_idx = (static_cast<int64_t>(t) * n_q_heads + qh) * n_splits + sp;
        float* dst_o = part_o + slot_idx * head_dim + lane * 4;
        dst_o[0] = a0; dst_o[1] = a1; dst_o[2] = a2; dst_o[3] = a3;
        if (lane == 0) {
            part_ml[slot_idx * 2 + 0] = m_max;
            part_ml[slot_idx * 2 + 1] = l_sum;
        }
    }
}

__global__ void k_gqa_attn_splitk_reduce(const float* part_o, const float* part_ml,
                                         hip_bfloat16* out, int T, int n_q_heads,
                                         int head_dim, int n_splits) {
    int qh = blockIdx.x;
    int t = blockIdx.y;
    int lane = threadIdx.x & 31;
    if (qh >= n_q_heads || t >= T) return;
    int q_dim = n_q_heads * head_dim;
    int64_t base = (static_cast<int64_t>(t) * n_q_heads + qh) * n_splits;

    float m_tot = -INFINITY;
    for (int s = 0; s < n_splits; ++s) {
        m_tot = fmaxf(m_tot, part_ml[(base + s) * 2 + 0]);
    }
    float l_tot = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int s = 0; s < n_splits; ++s) {
        float ls = part_ml[(base + s) * 2 + 1];
        if (ls <= 0.0f) continue;
        float w = expf(part_ml[(base + s) * 2 + 0] - m_tot);
        l_tot += ls * w;
        const float* src = part_o + (base + s) * head_dim + lane * 4;
        a0 = fmaf(src[0], w, a0);
        a1 = fmaf(src[1], w, a1);
        a2 = fmaf(src[2], w, a2);
        a3 = fmaf(src[3], w, a3);
    }
    float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    hip_bfloat16* dst = out + static_cast<int64_t>(t) * q_dim + qh * head_dim + lane * 4;
    dst[0] = r_f32_to_bf16(a0 * inv_l);
    dst[1] = r_f32_to_bf16(a1 * inv_l);
    dst[2] = r_f32_to_bf16(a2 * inv_l);
    dst[3] = r_f32_to_bf16(a3 * inv_l);
}

__global__ void k_gqa_attn_prefill_tiled(const hip_bfloat16* q_in, const hip_bfloat16* k_cache, const hip_bfloat16* v_cache,
                                         hip_bfloat16* out, const int32_t* block_table,
                                         int T, int n_q_heads, int n_kv_heads, int start_pos, float scale) {
    int qh = blockIdx.x;
    int t_base = blockIdx.y * 8;
    int grp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int tid = threadIdx.x;
    if (qh >= n_q_heads || t_base >= T) return;
    int kv_h = qh / (n_q_heads / n_kv_heads);
    int kv_dim = n_kv_heads * 128;
    int q_dim = n_q_heads * 128;
    int nt = min(8, T - t_base);
    int k_end = start_pos + t_base + nt;

    __shared__ uint2 sK[32 * 32];
    __shared__ uint2 sV[32 * 32];

    int t = t_base + grp;
    bool valid_t = (t < T);
    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
    if (valid_t) {
        const hip_bfloat16* qr = q_in + static_cast<int64_t>(t) * q_dim + qh * 128 + lane * 4;
        uint2 qv2 = *reinterpret_cast<const uint2*>(qr);
        float2 qf0 = r_bf16x2_u32_to_f32x2(qv2.x);
        float2 qf1 = r_bf16x2_u32_to_f32x2(qv2.y);
        q0 = qf0.x * scale; q1 = qf0.y * scale; q2 = qf1.x * scale; q3 = qf1.y * scale;
    }
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float m_max = -INFINITY;
    float l_sum = 0.0f;
    int my_qp = start_pos + t;

    for (int kp0 = 0; kp0 < k_end; kp0 += 32) {
        int n_kv = min(32, k_end - kp0);
        for (int i = tid; i < 32 * 32; i += 256) {
            int r = i >> 5;
            int c = i & 31;
            if (r < n_kv) {
                int kp = kp0 + r;
                int phys = (block_table[kp >> 6] << 6) | (kp & 63);
                int64_t off = static_cast<int64_t>(phys) * kv_dim + kv_h * 128 + c * 4;
                sK[r * 32 + c] = *reinterpret_cast<const uint2*>(k_cache + off);
                sV[r * 32 + c] = *reinterpret_cast<const uint2*>(v_cache + off);
            }
        }
        __syncthreads();

        if (valid_t) {
            int lim = min(n_kv, my_qp - kp0 + 1);
            for (int j = 0; j < lim; ++j) {
                uint2 kv2 = sK[j * 32 + lane];
                float2 kf0 = r_bf16x2_u32_to_f32x2(kv2.x);
                float2 kf1 = r_bf16x2_u32_to_f32x2(kv2.y);
                float dot = q0 * kf0.x + q1 * kf0.y + q2 * kf1.x + q3 * kf1.y;
                float score = subwarp32_sum(dot);
                float m_new = fmaxf(m_max, score);
                float exp_old = (m_max == -INFINITY) ? 0.0f : expf(m_max - m_new);
                float exp_cur = expf(score - m_new);
                l_sum = l_sum * exp_old + exp_cur;
                uint2 vv2 = sV[j * 32 + lane];
                float2 vf0 = r_bf16x2_u32_to_f32x2(vv2.x);
                float2 vf1 = r_bf16x2_u32_to_f32x2(vv2.y);
                a0 = a0 * exp_old + vf0.x * exp_cur;
                a1 = a1 * exp_old + vf0.y * exp_cur;
                a2 = a2 * exp_old + vf1.x * exp_cur;
                a3 = a3 * exp_old + vf1.y * exp_cur;
                m_max = m_new;
            }
        }
        __syncthreads();
    }

    if (valid_t) {
        float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        hip_bfloat16* dst = out + static_cast<int64_t>(t) * q_dim + qh * 128 + lane * 4;
        dst[0] = r_f32_to_bf16(a0 * inv_l);
        dst[1] = r_f32_to_bf16(a1 * inv_l);
        dst[2] = r_f32_to_bf16(a2 * inv_l);
        dst[3] = r_f32_to_bf16(a3 * inv_l);
    }
}

__global__ void k_gqa_attn_prefill_tiled_fp8(const hip_bfloat16* q_in, const uint8_t* k_cache, const uint8_t* v_cache,
                                             const float* k_scale, const float* v_scale,
                                             hip_bfloat16* out, const int32_t* block_table,
                                             int T, int n_q_heads, int n_kv_heads, int start_pos, float scale) {
    __shared__ float s_lut[256];
    s_lut[threadIdx.x] = r_fp8_e4m3(static_cast<uint8_t>(threadIdx.x));
    __syncthreads();
    int qh = blockIdx.x;
    int t_base = blockIdx.y * 8;
    int grp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int tid = threadIdx.x;
    if (qh >= n_q_heads || t_base >= T) return;
    int kv_h = qh / (n_q_heads / n_kv_heads);
    int q_dim = n_q_heads * 128;
    int nt = min(8, T - t_base);
    int k_end = start_pos + t_base + nt;

    __shared__ uint2 sK[32 * 32];
    __shared__ uint2 sV[32 * 32];

    int t = t_base + grp;
    bool valid_t = (t < T);
    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
    if (valid_t) {
        const hip_bfloat16* qr = q_in + static_cast<int64_t>(t) * q_dim + qh * 128 + lane * 4;
        uint2 qv2 = *reinterpret_cast<const uint2*>(qr);
        float2 qf0 = r_bf16x2_u32_to_f32x2(qv2.x);
        float2 qf1 = r_bf16x2_u32_to_f32x2(qv2.y);
        q0 = qf0.x * scale; q1 = qf0.y * scale; q2 = qf1.x * scale; q3 = qf1.y * scale;
    }
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float m_max = -INFINITY;
    float l_sum = 0.0f;
    int my_qp = start_pos + t;

    for (int kp0 = 0; kp0 < k_end; kp0 += 32) {
        int n_kv = min(32, k_end - kp0);
        for (int i = tid; i < 32 * 32; i += 256) {
            int r = i >> 5;
            int c = i & 31;
            if (r < n_kv) {
                int kp = kp0 + r;
                int phys = (block_table[kp >> 6] << 6) | (kp & 63);
                int64_t sc_idx = static_cast<int64_t>(phys) * n_kv_heads + kv_h;
                float ks = __shfl((c == 0) ? k_scale[sc_idx] : 0.0f, 0, 32);
                float vs = __shfl((c == 0) ? v_scale[sc_idx] : 0.0f, 0, 32);
                uint32_t kb = reinterpret_cast<const uint32_t*>(k_cache + sc_idx * 128)[c];
                sK[r * 32 + c] = make_uint2(r_pack_bf16x2(s_lut[kb & 0xFFu] * ks, s_lut[(kb >> 8u) & 0xFFu] * ks),
                                            r_pack_bf16x2(s_lut[(kb >> 16u) & 0xFFu] * ks, s_lut[kb >> 24u] * ks));
                uint32_t vb = reinterpret_cast<const uint32_t*>(v_cache + sc_idx * 128)[c];
                sV[r * 32 + c] = make_uint2(r_pack_bf16x2(s_lut[vb & 0xFFu] * vs, s_lut[(vb >> 8u) & 0xFFu] * vs),
                                            r_pack_bf16x2(s_lut[(vb >> 16u) & 0xFFu] * vs, s_lut[vb >> 24u] * vs));
            }
        }
        __syncthreads();

        if (valid_t) {
            int lim = min(n_kv, my_qp - kp0 + 1);
            for (int j = 0; j < lim; ++j) {
                uint2 kv2 = sK[j * 32 + lane];
                float2 kf0 = r_bf16x2_u32_to_f32x2(kv2.x);
                float2 kf1 = r_bf16x2_u32_to_f32x2(kv2.y);
                float dot = q0 * kf0.x + q1 * kf0.y + q2 * kf1.x + q3 * kf1.y;
                float score = subwarp32_sum(dot);
                float m_new = fmaxf(m_max, score);
                float exp_old = (m_max == -INFINITY) ? 0.0f : expf(m_max - m_new);
                float exp_cur = expf(score - m_new);
                l_sum = l_sum * exp_old + exp_cur;
                uint2 vv2 = sV[j * 32 + lane];
                float2 vf0 = r_bf16x2_u32_to_f32x2(vv2.x);
                float2 vf1 = r_bf16x2_u32_to_f32x2(vv2.y);
                a0 = a0 * exp_old + vf0.x * exp_cur;
                a1 = a1 * exp_old + vf0.y * exp_cur;
                a2 = a2 * exp_old + vf1.x * exp_cur;
                a3 = a3 * exp_old + vf1.y * exp_cur;
                m_max = m_new;
            }
        }
        __syncthreads();
    }

    if (valid_t) {
        float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        hip_bfloat16* dst = out + static_cast<int64_t>(t) * q_dim + qh * 128 + lane * 4;
        dst[0] = r_f32_to_bf16(a0 * inv_l);
        dst[1] = r_f32_to_bf16(a1 * inv_l);
        dst[2] = r_f32_to_bf16(a2 * inv_l);
        dst[3] = r_f32_to_bf16(a3 * inv_l);
    }
}

}

void embed_rows(const int32_t* ids, const hip_bfloat16* table, hip_bfloat16* out, int T, int D, hipStream_t s) {
    hipLaunchKernelGGL(k_embed_rows, dim3((D + 255) / 256, T), dim3(256), 0, s, ids, table, out, T, D);
}

void copy2_bf16(const hip_bfloat16* src, hip_bfloat16* dst0, hip_bfloat16* dst1, int T, int D, hipStream_t s) {
    hipLaunchKernelGGL(k_copy2_bf16, dim3((D + 255) / 256, T), dim3(256), 0, s, src, dst0, dst1, T, D);
}

void add_copy_bf16(const hip_bfloat16* a, const hip_bfloat16* b, hip_bfloat16* dst0, hip_bfloat16* dst1, int T, int D, hipStream_t s) {
    hipLaunchKernelGGL(k_add_copy_bf16, dim3((D + 255) / 256, T), dim3(256), 0, s, a, b, dst0, dst1, T, D);
}

void argmax_f32(const float* logits, int32_t* out_ids, int T, int V, hipStream_t s) {
    hipLaunchKernelGGL(k_argmax_f32, dim3(T), dim3(256), 0, s, logits, out_ids, T, V);
}

void dequant_mxfp8_to_bf16(const uint8_t* w_fp8, const uint8_t* w_sc, hip_bfloat16* out, int N, int K, hipStream_t s) {
    int64_t total_vecs = (static_cast<int64_t>(N) * K) >> 4;
    hipLaunchKernelGGL(k_dequant_mxfp8_to_bf16, dim3(static_cast<int>((total_vecs + 255) / 256)), dim3(256), 0, s, w_fp8, w_sc, out, N, K);
}

void dequant_nvfp4_to_bf16(const uint8_t* w_pk, const uint8_t* w_sc, float scale2, hip_bfloat16* out, int N, int K, hipStream_t s) {
    int64_t total_blks = (static_cast<int64_t>(N) * K) >> 4;
    hipLaunchKernelGGL(k_dequant_nvfp4_to_bf16, dim3(static_cast<int>((total_blks + 255) / 256)), dim3(256), 0, s, w_pk, w_sc, scale2, out, N, K);
}

void linear_epilogue_bf16(const hip_bfloat16* src, const hip_bfloat16* bias, const hip_bfloat16* gate,
                          hip_bfloat16* y_bf, float* y_f32, int T, int N, int out_stride, int out_col_off,
                          bool apply_relu2, bool out_fp32, bool add_residual, hipStream_t s) {
    int st = (out_stride > 0) ? out_stride : N;
    hipLaunchKernelGGL(k_linear_epilogue_bf16, dim3((N + 255) / 256, T), dim3(256), 0, s,
                       src, bias, gate, y_bf, y_f32, T, N, st, out_col_off,
                       apply_relu2 ? 1 : 0, out_fp32 ? 1 : 0, add_residual ? 1 : 0);
}

void bf16_linear(const hip_bfloat16* x, const hip_bfloat16* w, const hip_bfloat16* bias, const hip_bfloat16* gate,
                 hip_bfloat16* y_bf, float* y_f32, int T, int N, int K,
                 int out_stride, int out_col_off, bool apply_relu2, bool out_fp32, bool add_residual, hipStream_t s) {
    int st = (out_stride > 0) ? out_stride : N;
    if (T == 1) {
        hipLaunchKernelGGL(k_bf16_linear, dim3((N + 7) / 8, 1), dim3(128), 0, s,
                           x, w, bias, gate, y_bf, y_f32, T, N, K, st, out_col_off,
                           apply_relu2 ? 1 : 0, out_fp32 ? 1 : 0, add_residual ? 1 : 0);
    } else {
        hipLaunchKernelGGL(k_bf16_linear_t4, dim3((N + 3) / 4, (T + 3) / 4), dim3(128), 0, s,
                           x, w, bias, gate, y_bf, y_f32, T, N, K, st, out_col_off,
                           apply_relu2 ? 1 : 0, out_fp32 ? 1 : 0, add_residual ? 1 : 0);
    }
}

void mxfp8_linear(const hip_bfloat16* x, const uint8_t* w_fp8, const uint8_t* w_sc, const hip_bfloat16* bias, const hip_bfloat16* gate,
                  hip_bfloat16* y_bf, float* y_f32, int T, int N, int K,
                  int out_stride, int out_col_off, bool apply_relu2, bool out_fp32, bool add_residual, hipStream_t s) {
    int st = (out_stride > 0) ? out_stride : N;
    if (T == 1) {
        hipLaunchKernelGGL(k_mxfp8_linear, dim3((N + 7) / 8, 1), dim3(128), 0, s,
                           x, w_fp8, w_sc, bias, gate, y_bf, y_f32, T, N, K, st, out_col_off,
                           apply_relu2 ? 1 : 0, out_fp32 ? 1 : 0, add_residual ? 1 : 0);
    } else {
        hipLaunchKernelGGL(k_mxfp8_linear_t4, dim3((N + 3) / 4, (T + 3) / 4), dim3(128), 0, s,
                           x, w_fp8, w_sc, bias, gate, y_bf, y_f32, T, N, K, st, out_col_off,
                           apply_relu2 ? 1 : 0, out_fp32 ? 1 : 0, add_residual ? 1 : 0);
    }
}

void nvfp4_linear(const hip_bfloat16* x, const uint8_t* w_pk, const uint8_t* w_sc, float scale2, const hip_bfloat16* bias, const hip_bfloat16* gate,
                  hip_bfloat16* y_bf, float* y_f32, int T, int N, int K,
                  int out_stride, int out_col_off, bool apply_relu2, bool out_fp32, bool add_residual, hipStream_t s) {
    int st = (out_stride > 0) ? out_stride : N;
    if (T == 1 && K >= 4096) {
        hipLaunchKernelGGL(k_nvfp4_linear_rpb128, dim3(N), dim3(128), 0, s,
                           x, w_pk, w_sc, scale2, bias, gate, y_bf, y_f32, N, K, st, out_col_off,
                           apply_relu2 ? 1 : 0, out_fp32 ? 1 : 0, add_residual ? 1 : 0);
    } else if (T == 1) {
        hipLaunchKernelGGL(k_nvfp4_linear, dim3((N + 7) / 8, 1), dim3(128), 0, s,
                           x, w_pk, w_sc, scale2, bias, gate, y_bf, y_f32, T, N, K, st, out_col_off,
                           apply_relu2 ? 1 : 0, out_fp32 ? 1 : 0, add_residual ? 1 : 0);
    } else {
        hipLaunchKernelGGL(k_nvfp4_linear_t4, dim3((N + 3) / 4, (T + 3) / 4), dim3(128), 0, s,
                           x, w_pk, w_sc, scale2, bias, gate, y_bf, y_f32, T, N, K, st, out_col_off,
                           apply_relu2 ? 1 : 0, out_fp32 ? 1 : 0, add_residual ? 1 : 0);
    }
}

void rmsnorm_bf16(const hip_bfloat16* x, const hip_bfloat16* w, hip_bfloat16* out, int T, int D, float eps, hipStream_t s) {
    hipLaunchKernelGGL(k_rmsnorm_bf16, dim3(T), dim3(256), 0, s, x, w, out, T, D, eps);
}

void rmsnorm_film_bf16(const hip_bfloat16* x, const hip_bfloat16* w, const hip_bfloat16* scale,
                       const hip_bfloat16* shift, hip_bfloat16* out, int T, int D, float eps, hipStream_t s) {
    hipLaunchKernelGGL(k_rmsnorm_film_bf16, dim3(T), dim3(256), 0, s, x, w, scale, shift, out, T, D, eps);
}

void seam_entry_bf16(const hip_bfloat16* loop_input, const hip_bfloat16* input_h, const hip_bfloat16* entry_norm_w,
                     const hip_bfloat16* entry_scale, const hip_bfloat16* entry_shift, const hip_bfloat16* input_mix,
                     hip_bfloat16* out, int T, int D, float eps, hipStream_t s) {
    hipLaunchKernelGGL(k_seam_entry_bf16, dim3(T), dim3(256), 0, s, loop_input, input_h, entry_norm_w, entry_scale, entry_shift, input_mix, out, T, D, eps);
}

void state_update_exit_bf16(hip_bfloat16* state, const hip_bfloat16* cur, const hip_bfloat16* proj_logits,
                            const float* alpha, const hip_bfloat16* exit_gate, int T, int D, hipStream_t s) {
    hipLaunchKernelGGL(k_state_update_exit_bf16, dim3((D + 255) / 256, T), dim3(256), 0, s, state, cur, proj_logits, alpha, exit_gate, T, D);
}

void add_bf16(const hip_bfloat16* a, const hip_bfloat16* b, hip_bfloat16* out, int T, int D, hipStream_t s) {
    hipLaunchKernelGGL(k_add_bf16, dim3((D + 255) / 256, T), dim3(256), 0, s, a, b, out, T, D);
}

void gdp_conv1d_silu(const hip_bfloat16* x_in, const hip_bfloat16* w_conv, hip_bfloat16* conv_state,
                     hip_bfloat16* x_out, hip_bfloat16* conv_ckpt, int T, int C, int K, hipStream_t s) {
    if (T >= 16 && conv_ckpt == nullptr) {
        hipLaunchKernelGGL(k_gdp_conv1d_silu_parallel, dim3((C + 255) / 256, (T + 15) / 16), dim3(256), 0, s,
                           x_in, w_conv, conv_state, x_out, T, C, K);
        hipLaunchKernelGGL(k_gdp_conv1d_update_state, dim3((C + 255) / 256), dim3(256), 0, s,
                           x_in, conv_state, T, C, K);
    } else {
        hipLaunchKernelGGL(k_gdp_conv1d_silu, dim3((C + 255) / 256), dim3(256), 0, s, x_in, w_conv, conv_state, x_out, conv_ckpt, T, C, K);
    }
}

void gdp_recurrence(const hip_bfloat16* conv_out, const hip_bfloat16* b_in, const hip_bfloat16* a_in,
                    const float* A_log, const float* dt_bias, float* ssm_state, hip_bfloat16* out, float* ssm_ckpt,
                    int T, int M, int H, int HV, int K, int V, hipStream_t s,
                    const GdpWyScratch* wy) {
    int n_chunks = (T + 15) / 16;
    if (T >= 32 && ssm_ckpt == nullptr && M == 3 && K == 64 && V == 32 &&
        wy != nullptr && wy->u_buf != nullptr && n_chunks <= wy->max_chunks) {
        hipLaunchKernelGGL(k_gdp_wy_prepare, dim3(n_chunks, HV), dim3(128), 0, s,
                           conv_out, b_in, a_in, A_log, dt_bias,
                           wy->u_buf, wy->w_buf, wy->k_norm, wy->g_buf, T, H, HV);
        hipLaunchKernelGGL(k_gdp_wy_scan, dim3(HV), dim3(128), 0, s,
                           wy->u_buf, wy->w_buf, wy->k_norm, wy->g_buf,
                           ssm_state, wy->s_hist, T, H, HV, n_chunks);
        hipLaunchKernelGGL(k_gdp_wy_output, dim3(n_chunks, HV), dim3(128), 0, s,
                           conv_out, wy->u_buf, wy->k_norm, wy->s_hist, wy->g_buf, out, T, H, HV);
    } else {
        hipLaunchKernelGGL(k_gdp_recurrence, dim3(HV), dim3(256), 0, s, conv_out, b_in, a_in, A_log, dt_bias, ssm_state, out, ssm_ckpt, T, M, H, HV, K, V);
    }
}

void gdp_gated_group_rmsnorm(const hip_bfloat16* x, const hip_bfloat16* z, const hip_bfloat16* w,
                             hip_bfloat16* out, int T, int D, int group_size, float eps, hipStream_t s) {
    hipLaunchKernelGGL(k_gdp_gated_group_rmsnorm, dim3(D / group_size, T), dim3(256), 0, s, x, z, w, out, T, D, group_size, eps);
}

void kv_cache_write(const hip_bfloat16* k_in, const hip_bfloat16* v_in,
                    hip_bfloat16* k_cache, hip_bfloat16* v_cache,
                    const int32_t* block_table, const int32_t* d_pos,
                    int T, int n_kv_heads, int head_dim, int start_pos, hipStream_t s) {
    int kv_dim = n_kv_heads * head_dim;
    hipLaunchKernelGGL(k_kv_cache_write, dim3((kv_dim + 255) / 256, T), dim3(256), 0, s, k_in, v_in, k_cache, v_cache, block_table, d_pos, T, kv_dim, start_pos);
}

void kv_cache_write_fp8(const hip_bfloat16* k_in, const hip_bfloat16* v_in,
                        uint8_t* k_cache, uint8_t* v_cache, float* k_scale, float* v_scale,
                        const int32_t* block_table, const int32_t* d_pos,
                        int T, int n_kv_heads, int head_dim, int start_pos, hipStream_t s) {
    hipLaunchKernelGGL(k_kv_cache_write_fp8, dim3(n_kv_heads, T), dim3(32), 0, s,
                       k_in, v_in, k_cache, v_cache, k_scale, v_scale, block_table, d_pos, T, n_kv_heads, head_dim, start_pos);
}

void gqa_attn(const hip_bfloat16* q_in, const hip_bfloat16* k_cache, const hip_bfloat16* v_cache,
              hip_bfloat16* out, const int32_t* block_table, const int32_t* d_pos,
              float* split_o, float* split_ml, int max_splits,
              int T, int n_q_heads, int n_kv_heads, int head_dim,
              int start_pos, float scale, hipStream_t s) {
    if (T >= 16 && head_dim == 128 && d_pos == nullptr) {
        hipLaunchKernelGGL(k_gqa_attn_prefill_tiled, dim3(n_q_heads, (T + 7) / 8), dim3(256), 0, s,
                           q_in, k_cache, v_cache, out, block_table, T, n_q_heads, n_kv_heads, start_pos, scale);
    } else if (split_o != nullptr && split_ml != nullptr && head_dim == 128 && T <= 16 &&
               (n_q_heads / n_kv_heads) <= 32 &&
               (d_pos != nullptr || (start_pos + T) >= 256)) {
        int n_splits = (d_pos != nullptr)
            ? std::min(32, max_splits)
            : std::max(2, std::min(max_splits, (start_pos + T + 255) / 256));
        int gqa_ratio = n_q_heads / n_kv_heads;
        int t_tile = std::max(1, std::min(8, 32 / gqa_ratio));
        int t_tiles = (T + t_tile - 1) / t_tile;
        int tg_threads = gqa_ratio * std::min(t_tile, T) * 32;
        hipLaunchKernelGGL(k_gqa_attn_splitk, dim3(n_kv_heads, n_splits, t_tiles), dim3(tg_threads), 0, s,
                           q_in, k_cache, v_cache, block_table, d_pos, split_o, split_ml,
                           T, n_q_heads, n_kv_heads, head_dim, start_pos, n_splits, scale);
        hipLaunchKernelGGL(k_gqa_attn_splitk_reduce, dim3(n_q_heads, T), dim3(32), 0, s,
                           split_o, split_ml, out, T, n_q_heads, head_dim, n_splits);
    } else {
        hipLaunchKernelGGL(k_gqa_attn, dim3(n_q_heads, T), dim3(32), 0, s,
                           q_in, k_cache, v_cache, out, block_table, d_pos, T, n_q_heads, n_kv_heads, head_dim, start_pos, scale);
    }
}

void gqa_attn_fp8(const hip_bfloat16* q_in, const uint8_t* k_cache, const uint8_t* v_cache,
                  const float* k_scale, const float* v_scale,
                  hip_bfloat16* out, const int32_t* block_table, const int32_t* d_pos,
                  float* split_o, float* split_ml, int max_splits,
                  int T, int n_q_heads, int n_kv_heads, int head_dim,
                  int start_pos, float scale, hipStream_t s) {
    if (T >= 16 && head_dim == 128 && d_pos == nullptr) {
        hipLaunchKernelGGL(k_gqa_attn_prefill_tiled_fp8, dim3(n_q_heads, (T + 7) / 8), dim3(256), 0, s,
                           q_in, k_cache, v_cache, k_scale, v_scale, out, block_table, T, n_q_heads, n_kv_heads, start_pos, scale);
    } else if (split_o != nullptr && split_ml != nullptr && head_dim == 128 && T <= 16 &&
               (n_q_heads / n_kv_heads) <= 32 &&
               (d_pos != nullptr || (start_pos + T) >= 256)) {
        int n_splits = (d_pos != nullptr)
            ? std::min(32, max_splits)
            : std::max(2, std::min(max_splits, (start_pos + T + 255) / 256));
        int gqa_ratio = n_q_heads / n_kv_heads;
        int t_tile = std::max(1, std::min(8, 32 / gqa_ratio));
        int t_tiles = (T + t_tile - 1) / t_tile;
        int tg_threads = gqa_ratio * std::min(t_tile, T) * 32;
        hipLaunchKernelGGL(k_gqa_attn_splitk_fp8, dim3(n_kv_heads, n_splits, t_tiles), dim3(tg_threads), 0, s,
                           q_in, k_cache, v_cache, k_scale, v_scale, block_table, d_pos, split_o, split_ml,
                           T, n_q_heads, n_kv_heads, head_dim, start_pos, n_splits, scale);
        hipLaunchKernelGGL(k_gqa_attn_splitk_reduce, dim3(n_q_heads, T), dim3(32), 0, s,
                           split_o, split_ml, out, T, n_q_heads, head_dim, n_splits);
    } else {
        hipLaunchKernelGGL(k_gqa_attn_fp8, dim3(n_q_heads, T), dim3(32), 0, s,
                           q_in, k_cache, v_cache, k_scale, v_scale, out, block_table, d_pos,
                           T, n_q_heads, n_kv_heads, head_dim, start_pos, scale);
    }
}

}
