#include "models/dory2/cuda/kernels.cuh"
#include <cuda_fp8.h>
#include <cmath>

namespace ink::dory2_cuda {

namespace {

__device__ __forceinline__ float d_fp8_e4m3(uint8_t b) {
    if ((b & 0x7Fu) == 0x7Fu) return 0.0f;
    return __half2float(__half(__nv_cvt_fp8_to_halfraw(b, __NV_E4M3)));
}

__device__ __forceinline__ float2 d_fp8x2_e4m3(uint16_t raw2) {
    uint16_t b0 = raw2 & 0xFFu;
    uint16_t b1 = raw2 >> 8u;
    uint16_t clean = ((b0 & 0x7Fu) == 0x7Fu ? 0u : b0) | (((b1 & 0x7Fu) == 0x7Fu ? 0u : b1) << 8u);
    return __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(clean, __NV_E4M3)));
}

__device__ __forceinline__ uint8_t d_f32_to_fp8_e4m3(float v) {
    return static_cast<uint8_t>(__nv_cvt_float_to_fp8(fminf(fmaxf(v, -448.0f), 448.0f), __NV_SATFINITE, __NV_E4M3));
}

__device__ __forceinline__ float warp_max(float v) {
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    return v;
}

__device__ __forceinline__ float d_fp4_e2m1_x2(uint32_t nib) {
    uint32_t mag2 = (0xC8643210u >> ((nib & 7u) << 2u)) & 0xFu;
    float v = static_cast<float>(mag2);
    return __uint_as_float(__float_as_uint(v) | ((nib & 8u) << 28u));
}

__device__ __forceinline__ float d_silu(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float d_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float d_softplus(float x) {
    return (x <= 20.0f) ? log1pf(expf(x)) : x;
}

__device__ __forceinline__ float d_ue8m0(uint8_t e) {
    if (e == 255u) return 0.0f;
    return __uint_as_float(static_cast<uint32_t>(e) << 23u);
}

__device__ __forceinline__ float warp_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    return __shfl_sync(0xFFFFFFFFu, v, 0);
}

__device__ __forceinline__ float block_sum(float v, float* smem) {
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    int n_warps = (blockDim.x + 31) >> 5;
    float tot = (tid < n_warps) ? smem[tid] : 0.0f;
    if (warp == 0) {
        for (int off = 16; off > 0; off >>= 1) tot += __shfl_down_sync(0xFFFFFFFFu, tot, off);
        if (lane == 0) smem[0] = tot;
    }
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ void store_linear(
    float acc, int n, int t, int out_stride, int out_col_off,
    const __nv_bfloat16* bias, const __nv_bfloat16* gate,
    __nv_bfloat16* y_bf, float* y_f32, int apply_relu2, int out_fp32, int add_residual) {
    if (bias) acc += __bfloat162float(bias[n]);
    if (apply_relu2) {
        acc = fmaxf(acc, 0.0f);
        acc *= acc;
    }
    if (gate) acc = __bfloat162float(__float2bfloat16(acc)) * __bfloat162float(gate[n]);
    int64_t dst = static_cast<int64_t>(t) * out_stride + out_col_off + n;
    if (out_fp32) {
        y_f32[dst] = acc;
    } else if (add_residual) {
        y_bf[dst] = __float2bfloat16(__bfloat162float(y_bf[dst]) + acc);
    } else {
        y_bf[dst] = __float2bfloat16(acc);
    }
}

__device__ __forceinline__ float dot8_bf16_fp8_vec(uint2 bw, float2 a0, float2 a1, float2 a2, float2 a3) {
    float2 f0 = d_fp8x2_e4m3(static_cast<uint16_t>(bw.x & 0xFFFFu));
    float2 f1 = d_fp8x2_e4m3(static_cast<uint16_t>(bw.x >> 16u));
    float2 f2 = d_fp8x2_e4m3(static_cast<uint16_t>(bw.y & 0xFFFFu));
    float2 f3 = d_fp8x2_e4m3(static_cast<uint16_t>(bw.y >> 16u));
    float d = fmaf(a0.x, f0.x, a0.y * f0.y);
    d = fmaf(a1.x, f1.x, fmaf(a1.y, f1.y, d));
    d = fmaf(a2.x, f2.x, fmaf(a2.y, f2.y, d));
    d = fmaf(a3.x, f3.x, fmaf(a3.y, f3.y, d));
    return d;
}

__device__ __forceinline__ float dot16_bf16_fp4_x2_vec(
    uint2 bw, float2 a0, float2 a1, float2 a2, float2 a3,
    float2 a4, float2 a5, float2 a6, float2 a7) {
    uint32_t w0 = bw.x, w1 = bw.y;
    float d = fmaf(a0.x, d_fp4_e2m1_x2(w0 & 0xFu), a0.y * d_fp4_e2m1_x2((w0 >> 4u) & 0xFu));
    d = fmaf(a1.x, d_fp4_e2m1_x2((w0 >> 8u) & 0xFu), fmaf(a1.y, d_fp4_e2m1_x2((w0 >> 12u) & 0xFu), d));
    d = fmaf(a2.x, d_fp4_e2m1_x2((w0 >> 16u) & 0xFu), fmaf(a2.y, d_fp4_e2m1_x2((w0 >> 20u) & 0xFu), d));
    d = fmaf(a3.x, d_fp4_e2m1_x2((w0 >> 24u) & 0xFu), fmaf(a3.y, d_fp4_e2m1_x2((w0 >> 28u) & 0xFu), d));
    d = fmaf(a4.x, d_fp4_e2m1_x2(w1 & 0xFu), fmaf(a4.y, d_fp4_e2m1_x2((w1 >> 4u) & 0xFu), d));
    d = fmaf(a5.x, d_fp4_e2m1_x2((w1 >> 8u) & 0xFu), fmaf(a5.y, d_fp4_e2m1_x2((w1 >> 12u) & 0xFu), d));
    d = fmaf(a6.x, d_fp4_e2m1_x2((w1 >> 16u) & 0xFu), fmaf(a6.y, d_fp4_e2m1_x2((w1 >> 20u) & 0xFu), d));
    d = fmaf(a7.x, d_fp4_e2m1_x2((w1 >> 24u) & 0xFu), fmaf(a7.y, d_fp4_e2m1_x2((w1 >> 28u) & 0xFu), d));
    return d;
}

__global__ void k_embed_rows(const int32_t* ids, const __nv_bfloat16* table, __nv_bfloat16* out, int T, int D) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (d >= D || t >= T) return;
    int32_t id = ids[t];
    out[static_cast<int64_t>(t) * D + d] = table[static_cast<int64_t>(id) * D + d];
}

__global__ void k_copy2_bf16(const __nv_bfloat16* src, __nv_bfloat16* dst0, __nv_bfloat16* dst1, int T, int D) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (d >= D || t >= T) return;
    int64_t idx = static_cast<int64_t>(t) * D + d;
    __nv_bfloat16 v = src[idx];
    dst0[idx] = v;
    dst1[idx] = v;
}

__global__ void k_add_copy_bf16(const __nv_bfloat16* a, const __nv_bfloat16* b, __nv_bfloat16* dst0, __nv_bfloat16* dst1, int T, int D) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (d >= D || t >= T) return;
    int64_t idx = static_cast<int64_t>(t) * D + d;
    __nv_bfloat16 v = __float2bfloat16(__bfloat162float(a[idx]) + __bfloat162float(b[idx]));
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
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
        int32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
    int warp = tid >> 5;
    int lane = tid & 31;
    if (lane == 0) {
        sv[warp] = bv;
        si[warp] = bi;
    }
    __syncthreads();
    if (warp == 0) {
        int nw = (blockDim.x + 31) >> 5;
        float v = (lane < nw) ? sv[lane] : -INFINITY;
        int32_t idx = (lane < nw) ? si[lane] : 0;
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, v, off);
            int32_t oi = __shfl_down_sync(0xFFFFFFFFu, idx, off);
            if (ov > v || (ov == v && oi < idx)) {
                v = ov;
                idx = oi;
            }
        }
        if (lane == 0) out_ids[row] = idx;
    }
}

__global__ void k_dequant_mxfp8_to_bf16(const uint8_t* w_fp8, const uint8_t* w_sc, __nv_bfloat16* out, int N, int K) {
    int64_t vec_idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total_vecs = (static_cast<int64_t>(N) * K) >> 4;
    if (vec_idx >= total_vecs) return;
    int k_vecs = K >> 4;
    int n = static_cast<int>(vec_idx / k_vecs);
    int kv = static_cast<int>(vec_idx - static_cast<int64_t>(n) * k_vecs);
    float sc = d_ue8m0(w_sc[static_cast<int64_t>(n) * (K >> 5) + (kv >> 1)]);
    uint4 bw = reinterpret_cast<const uint4*>(w_fp8)[vec_idx];
    uint32_t ws[4] = {bw.x, bw.y, bw.z, bw.w};
    __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(out) + vec_idx * 8;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t w = ws[i];
        float2 f0 = d_fp8x2_e4m3(static_cast<uint16_t>(w & 0xFFFFu));
        float2 f1 = d_fp8x2_e4m3(static_cast<uint16_t>(w >> 16u));
        dst[i * 2 + 0] = __floats2bfloat162_rn(f0.x * sc, f0.y * sc);
        dst[i * 2 + 1] = __floats2bfloat162_rn(f1.x * sc, f1.y * sc);
    }
}

__global__ void k_dequant_nvfp4_to_bf16(const uint8_t* w_pk, const uint8_t* w_sc, float scale2, __nv_bfloat16* out, int N, int K) {
    int64_t blk_idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total_blks = (static_cast<int64_t>(N) * K) >> 4;
    if (blk_idx >= total_blks) return;
    float sc = d_fp8_e4m3(w_sc[blk_idx]) * (scale2 * 0.5f);
    uint2 bw = reinterpret_cast<const uint2*>(w_pk)[blk_idx];
    uint32_t w0 = bw.x, w1 = bw.y;
    __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(out) + blk_idx * 8;
    dst[0] = __floats2bfloat162_rn(d_fp4_e2m1_x2(w0 & 0xFu) * sc, d_fp4_e2m1_x2((w0 >> 4u) & 0xFu) * sc);
    dst[1] = __floats2bfloat162_rn(d_fp4_e2m1_x2((w0 >> 8u) & 0xFu) * sc, d_fp4_e2m1_x2((w0 >> 12u) & 0xFu) * sc);
    dst[2] = __floats2bfloat162_rn(d_fp4_e2m1_x2((w0 >> 16u) & 0xFu) * sc, d_fp4_e2m1_x2((w0 >> 20u) & 0xFu) * sc);
    dst[3] = __floats2bfloat162_rn(d_fp4_e2m1_x2((w0 >> 24u) & 0xFu) * sc, d_fp4_e2m1_x2((w0 >> 28u) & 0xFu) * sc);
    dst[4] = __floats2bfloat162_rn(d_fp4_e2m1_x2(w1 & 0xFu) * sc, d_fp4_e2m1_x2((w1 >> 4u) & 0xFu) * sc);
    dst[5] = __floats2bfloat162_rn(d_fp4_e2m1_x2((w1 >> 8u) & 0xFu) * sc, d_fp4_e2m1_x2((w1 >> 12u) & 0xFu) * sc);
    dst[6] = __floats2bfloat162_rn(d_fp4_e2m1_x2((w1 >> 16u) & 0xFu) * sc, d_fp4_e2m1_x2((w1 >> 20u) & 0xFu) * sc);
    dst[7] = __floats2bfloat162_rn(d_fp4_e2m1_x2((w1 >> 24u) & 0xFu) * sc, d_fp4_e2m1_x2((w1 >> 28u) & 0xFu) * sc);
}

__global__ void k_linear_epilogue_bf16(const __nv_bfloat16* src, const __nv_bfloat16* bias, const __nv_bfloat16* gate,
                                       __nv_bfloat16* y_bf, float* y_f32, int T, int N, int out_stride, int out_col_off,
                                       int apply_relu2, int out_fp32, int add_residual) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (n >= N || t >= T) return;
    float acc = __bfloat162float(src[static_cast<int64_t>(t) * N + n]);
    store_linear(acc, n, t, out_stride, out_col_off, bias, gate, y_bf, y_f32, apply_relu2, out_fp32, add_residual);
}

__global__ void k_bf16_linear(const __nv_bfloat16* x, const __nv_bfloat16* w, const __nv_bfloat16* bias, const __nv_bfloat16* gate,
                              __nv_bfloat16* y_bf, float* y_f32, int T, int N, int K,
                              int out_stride, int out_col_off, int apply_relu2, int out_fp32, int add_residual) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n0 = (blockIdx.x * 4 + warp) * 2;
    int t = blockIdx.y;
    if (n0 >= N || t >= T) return;
    bool ok1 = (n0 + 1) < N;
    const __nv_bfloat16* xr = x + static_cast<int64_t>(t) * K;
    const __nv_bfloat16* w0 = w + static_cast<int64_t>(n0) * K;
    const __nv_bfloat16* w1 = ok1 ? (w0 + K) : w0;
    float acc0 = 0.0f, acc1 = 0.0f;
    int k8 = K >> 3;
    const uint4* x8 = reinterpret_cast<const uint4*>(xr);
    const uint4* w0_8 = reinterpret_cast<const uint4*>(w0);
    const uint4* w1_8 = reinterpret_cast<const uint4*>(w1);
    for (int i = lane; i < k8; i += 32) {
        uint4 xv = x8[i];
        const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
        uint4 v0 = w0_8[i];
        const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 xf = __bfloat1622float2(xp[j]);
            float2 wf = __bfloat1622float2(p0[j]);
            acc0 = fmaf(xf.x, wf.x, fmaf(xf.y, wf.y, acc0));
        }
        if (ok1) {
            uint4 v1 = w1_8[i];
            const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 xf = __bfloat1622float2(xp[j]);
                float2 wf = __bfloat1622float2(p1[j]);
                acc1 = fmaf(xf.x, wf.x, fmaf(xf.y, wf.y, acc1));
            }
        }
    }
    for (int k = (k8 << 3) + lane; k < K; k += 32) {
        float xv = __bfloat162float(xr[k]);
        acc0 = fmaf(xv, __bfloat162float(w0[k]), acc0);
        if (ok1) acc1 = fmaf(xv, __bfloat162float(w1[k]), acc1);
    }
    acc0 = warp_sum(acc0);
    acc1 = warp_sum(acc1);
    if (lane == 0) {
        store_linear(acc0, n0, t, out_stride, out_col_off, bias, gate, y_bf, y_f32, apply_relu2, out_fp32, add_residual);
        if (ok1) store_linear(acc1, n0 + 1, t, out_stride, out_col_off, bias, gate, y_bf, y_f32, apply_relu2, out_fp32, add_residual);
    }
}

__global__ void k_bf16_linear_t4(const __nv_bfloat16* x, const __nv_bfloat16* w, const __nv_bfloat16* bias, const __nv_bfloat16* gate,
                                 __nv_bfloat16* y_bf, float* y_f32, int T, int N, int K,
                                 int out_stride, int out_col_off, int apply_relu2, int out_fp32, int add_residual) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n = blockIdx.x * 4 + warp;
    int t0 = blockIdx.y * 4;
    if (n >= N || t0 >= T) return;
    bool ok1 = (t0 + 1) < T;
    bool ok2 = (t0 + 2) < T;
    bool ok3 = (t0 + 3) < T;
    const __nv_bfloat16* wr = w + static_cast<int64_t>(n) * K;
    const __nv_bfloat16* x0 = x + static_cast<int64_t>(t0) * K;
    const __nv_bfloat16* x1 = ok1 ? (x0 + K) : x0;
    const __nv_bfloat16* x2 = ok2 ? (x0 + 2 * static_cast<int64_t>(K)) : x0;
    const __nv_bfloat16* x3 = ok3 ? (x0 + 3 * static_cast<int64_t>(K)) : x0;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    int k8 = K >> 3;
    const uint4* w8 = reinterpret_cast<const uint4*>(wr);
    const uint4* x0_8 = reinterpret_cast<const uint4*>(x0);
    const uint4* x1_8 = reinterpret_cast<const uint4*>(x1);
    const uint4* x2_8 = reinterpret_cast<const uint4*>(x2);
    const uint4* x3_8 = reinterpret_cast<const uint4*>(x3);
    for (int i = lane; i < k8; i += 32) {
        uint4 wv = w8[i];
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
        float2 wf0 = __bfloat1622float2(wp[0]);
        float2 wf1 = __bfloat1622float2(wp[1]);
        float2 wf2 = __bfloat1622float2(wp[2]);
        float2 wf3 = __bfloat1622float2(wp[3]);
        auto accum = [&](uint4 xv, float acc) {
            const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
            float2 xf0 = __bfloat1622float2(xp[0]);
            acc = fmaf(xf0.x, wf0.x, fmaf(xf0.y, wf0.y, acc));
            float2 xf1 = __bfloat1622float2(xp[1]);
            acc = fmaf(xf1.x, wf1.x, fmaf(xf1.y, wf1.y, acc));
            float2 xf2 = __bfloat1622float2(xp[2]);
            acc = fmaf(xf2.x, wf2.x, fmaf(xf2.y, wf2.y, acc));
            float2 xf3 = __bfloat1622float2(xp[3]);
            acc = fmaf(xf3.x, wf3.x, fmaf(xf3.y, wf3.y, acc));
            return acc;
        };
        acc0 = accum(x0_8[i], acc0);
        if (ok1) acc1 = accum(x1_8[i], acc1);
        if (ok2) acc2 = accum(x2_8[i], acc2);
        if (ok3) acc3 = accum(x3_8[i], acc3);
    }
    for (int k = (k8 << 3) + lane; k < K; k += 32) {
        float wv = __bfloat162float(wr[k]);
        acc0 = fmaf(__bfloat162float(x0[k]), wv, acc0);
        if (ok1) acc1 = fmaf(__bfloat162float(x1[k]), wv, acc1);
        if (ok2) acc2 = fmaf(__bfloat162float(x2[k]), wv, acc2);
        if (ok3) acc3 = fmaf(__bfloat162float(x3[k]), wv, acc3);
    }
    acc0 = warp_sum(acc0);
    acc1 = warp_sum(acc1);
    acc2 = warp_sum(acc2);
    acc3 = warp_sum(acc3);
    if (lane == 0) {
        store_linear(acc0, n, t0, out_stride, out_col_off, bias, gate, y_bf, y_f32, apply_relu2, out_fp32, add_residual);
        if (ok1) store_linear(acc1, n, t0 + 1, out_stride, out_col_off, bias, gate, y_bf, y_f32, apply_relu2, out_fp32, add_residual);
        if (ok2) store_linear(acc2, n, t0 + 2, out_stride, out_col_off, bias, gate, y_bf, y_f32, apply_relu2, out_fp32, add_residual);
        if (ok3) store_linear(acc3, n, t0 + 3, out_stride, out_col_off, bias, gate, y_bf, y_f32, apply_relu2, out_fp32, add_residual);
    }
}

__global__ void k_mxfp8_linear(const __nv_bfloat16* x, const uint8_t* w_fp8, const uint8_t* w_sc, const __nv_bfloat16* bias, const __nv_bfloat16* gate,
                               __nv_bfloat16* y_bf, float* y_f32, int T, int N, int K,
                               int out_stride, int out_col_off, int apply_relu2, int out_fp32, int add_residual) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n0 = (blockIdx.x * 4 + warp) * 2;
    int t = blockIdx.y;
    if (n0 >= N || t >= T) return;
    bool ok1 = (n0 + 1) < N;
    int n_blocks = K >> 5;
    const uint4* x8 = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(t) * K);
    const uint2* w0 = reinterpret_cast<const uint2*>(w_fp8 + static_cast<int64_t>(n0) * K);
    const uint2* w1 = ok1 ? reinterpret_cast<const uint2*>(w_fp8 + static_cast<int64_t>(n0 + 1) * K) : w0;
    const uint8_t* s0 = w_sc + static_cast<int64_t>(n0) * n_blocks;
    const uint8_t* s1 = ok1 ? (s0 + n_blocks) : s0;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int blk = lane; blk < n_blocks; blk += 32) {
        int xb = blk * 4;
        int wb = blk * 4;
        float d0 = 0.0f, d1 = 0.0f;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            uint4 xv = x8[xb + q];
            const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
            float2 a0 = __bfloat1622float2(xp[0]);
            float2 a1 = __bfloat1622float2(xp[1]);
            float2 a2 = __bfloat1622float2(xp[2]);
            float2 a3 = __bfloat1622float2(xp[3]);
            d0 += dot8_bf16_fp8_vec(w0[wb + q], a0, a1, a2, a3);
            if (ok1) d1 += dot8_bf16_fp8_vec(w1[wb + q], a0, a1, a2, a3);
        }
        acc0 = fmaf(d0, d_ue8m0(s0[blk]), acc0);
        if (ok1) acc1 = fmaf(d1, d_ue8m0(s1[blk]), acc1);
    }
    acc0 = warp_sum(acc0);
    acc1 = warp_sum(acc1);
    if (lane == 0) {
        store_linear(acc0, n0, t, out_stride, out_col_off, bias, gate, y_bf, y_f32, apply_relu2, out_fp32, add_residual);
        if (ok1) store_linear(acc1, n0 + 1, t, out_stride, out_col_off, bias, gate, y_bf, y_f32, apply_relu2, out_fp32, add_residual);
    }
}

__global__ void k_nvfp4_linear(const __nv_bfloat16* x, const uint8_t* w_pk, const uint8_t* w_sc, float scale2,
                               const __nv_bfloat16* bias, const __nv_bfloat16* gate, __nv_bfloat16* y_bf, float* y_f32, int T, int N, int K,
                               int out_stride, int out_col_off, int apply_relu2, int out_fp32, int add_residual) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n0 = (blockIdx.x * 4 + warp) * 2;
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
        const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
        const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
        float2 a0 = __bfloat1622float2(p0[0]);
        float2 a1 = __bfloat1622float2(p0[1]);
        float2 a2 = __bfloat1622float2(p0[2]);
        float2 a3 = __bfloat1622float2(p0[3]);
        float2 a4 = __bfloat1622float2(p1[0]);
        float2 a5 = __bfloat1622float2(p1[1]);
        float2 a6 = __bfloat1622float2(p1[2]);
        float2 a7 = __bfloat1622float2(p1[3]);
        acc0 = fmaf(dot16_bf16_fp4_x2_vec(w0[blk], a0, a1, a2, a3, a4, a5, a6, a7), d_fp8_e4m3(s0[blk]), acc0);
        if (ok1) acc1 = fmaf(dot16_bf16_fp4_x2_vec(w1[blk], a0, a1, a2, a3, a4, a5, a6, a7), d_fp8_e4m3(s1[blk]), acc1);
    }
    float hs2 = scale2 * 0.5f;
    acc0 = warp_sum(acc0) * hs2;
    acc1 = warp_sum(acc1) * hs2;
    if (lane == 0) {
        store_linear(acc0, n0, t, out_stride, out_col_off, bias, gate, y_bf, y_f32, apply_relu2, out_fp32, add_residual);
        if (ok1) store_linear(acc1, n0 + 1, t, out_stride, out_col_off, bias, gate, y_bf, y_f32, apply_relu2, out_fp32, add_residual);
    }
}

__global__ void k_mxfp8_linear_t4(const __nv_bfloat16* x, const uint8_t* w_fp8, const uint8_t* w_sc, const __nv_bfloat16* bias, const __nv_bfloat16* gate,
                                  __nv_bfloat16* y_bf, float* y_f32, int T, int N, int K,
                                  int out_stride, int out_col_off, int apply_relu2, int out_fp32, int add_residual) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n = blockIdx.x * 4 + warp;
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
    const uint2* wr = reinterpret_cast<const uint2*>(w_fp8 + static_cast<int64_t>(n) * K);
    const uint8_t* sr = w_sc + static_cast<int64_t>(n) * n_blocks;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (int blk = lane; blk < n_blocks; blk += 32) {
        float sc = d_ue8m0(sr[blk]);
        int xb = blk * 4;
        int wb = blk * 4;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            uint2 bw = wr[wb + q];
            float2 f0 = d_fp8x2_e4m3(static_cast<uint16_t>(bw.x & 0xFFFFu));
            float2 f1 = d_fp8x2_e4m3(static_cast<uint16_t>(bw.x >> 16u));
            float2 f2 = d_fp8x2_e4m3(static_cast<uint16_t>(bw.y & 0xFFFFu));
            float2 f3 = d_fp8x2_e4m3(static_cast<uint16_t>(bw.y >> 16u));
            auto dot_x = [&](uint4 xv) {
                const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
                float2 a0 = __bfloat1622float2(xp[0]), a1 = __bfloat1622float2(xp[1]);
                float2 a2 = __bfloat1622float2(xp[2]), a3 = __bfloat1622float2(xp[3]);
                float d = fmaf(a0.x, f0.x, a0.y * f0.y);
                d = fmaf(a1.x, f1.x, fmaf(a1.y, f1.y, d));
                d = fmaf(a2.x, f2.x, fmaf(a2.y, f2.y, d));
                d = fmaf(a3.x, f3.x, fmaf(a3.y, f3.y, d));
                return d;
            };
            d0 += dot_x(x0[xb + q]);
            if (ok1) d1 += dot_x(x1[xb + q]);
            if (ok2) d2 += dot_x(x2[xb + q]);
            if (ok3) d3 += dot_x(x3[xb + q]);
        }
        acc0 = fmaf(d0, sc, acc0);
        if (ok1) acc1 = fmaf(d1, sc, acc1);
        if (ok2) acc2 = fmaf(d2, sc, acc2);
        if (ok3) acc3 = fmaf(d3, sc, acc3);
    }
    acc0 = warp_sum(acc0);
    acc1 = warp_sum(acc1);
    acc2 = warp_sum(acc2);
    acc3 = warp_sum(acc3);
    if (lane == 0) {
        store_linear(acc0, n, t0, out_stride, out_col_off, bias, gate, y_bf, y_f32, apply_relu2, out_fp32, add_residual);
        if (ok1) store_linear(acc1, n, t0 + 1, out_stride, out_col_off, bias, gate, y_bf, y_f32, apply_relu2, out_fp32, add_residual);
        if (ok2) store_linear(acc2, n, t0 + 2, out_stride, out_col_off, bias, gate, y_bf, y_f32, apply_relu2, out_fp32, add_residual);
        if (ok3) store_linear(acc3, n, t0 + 3, out_stride, out_col_off, bias, gate, y_bf, y_f32, apply_relu2, out_fp32, add_residual);
    }
}

__global__ void k_nvfp4_linear_t4(const __nv_bfloat16* x, const uint8_t* w_pk, const uint8_t* w_sc, float scale2,
                                  const __nv_bfloat16* bias, const __nv_bfloat16* gate, __nv_bfloat16* y_bf, float* y_f32, int T, int N, int K,
                                  int out_stride, int out_col_off, int apply_relu2, int out_fp32, int add_residual) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n = blockIdx.x * 4 + warp;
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
        float sc = d_fp8_e4m3(sr[blk]);
        uint2 bw = wr[blk];
        uint32_t w0 = bw.x, w1 = bw.y;
        float f0 = d_fp4_e2m1_x2(w0 & 0xFu),         f1 = d_fp4_e2m1_x2((w0 >> 4u) & 0xFu);
        float f2 = d_fp4_e2m1_x2((w0 >> 8u) & 0xFu), f3 = d_fp4_e2m1_x2((w0 >> 12u) & 0xFu);
        float f4 = d_fp4_e2m1_x2((w0 >> 16u) & 0xFu),f5 = d_fp4_e2m1_x2((w0 >> 20u) & 0xFu);
        float f6 = d_fp4_e2m1_x2((w0 >> 24u) & 0xFu),f7 = d_fp4_e2m1_x2((w0 >> 28u) & 0xFu);
        float f8 = d_fp4_e2m1_x2(w1 & 0xFu),         f9 = d_fp4_e2m1_x2((w1 >> 4u) & 0xFu);
        float f10 = d_fp4_e2m1_x2((w1 >> 8u) & 0xFu),f11 = d_fp4_e2m1_x2((w1 >> 12u) & 0xFu);
        float f12 = d_fp4_e2m1_x2((w1 >> 16u) & 0xFu),f13 = d_fp4_e2m1_x2((w1 >> 20u) & 0xFu);
        float f14 = d_fp4_e2m1_x2((w1 >> 24u) & 0xFu),f15 = d_fp4_e2m1_x2((w1 >> 28u) & 0xFu);
        auto dot_x = [&](const uint4* xp_row) {
            uint4 xv0 = xp_row[blk * 2], xv1 = xp_row[blk * 2 + 1];
            const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
            const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
            float2 a0 = __bfloat1622float2(p0[0]), a1 = __bfloat1622float2(p0[1]);
            float2 a2 = __bfloat1622float2(p0[2]), a3 = __bfloat1622float2(p0[3]);
            float2 a4 = __bfloat1622float2(p1[0]), a5 = __bfloat1622float2(p1[1]);
            float2 a6 = __bfloat1622float2(p1[2]), a7 = __bfloat1622float2(p1[3]);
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
        acc0 = fmaf(dot_x(x0), sc, acc0);
        if (ok1) acc1 = fmaf(dot_x(x1), sc, acc1);
        if (ok2) acc2 = fmaf(dot_x(x2), sc, acc2);
        if (ok3) acc3 = fmaf(dot_x(x3), sc, acc3);
    }
    float hs2 = scale2 * 0.5f;
    acc0 = warp_sum(acc0) * hs2;
    acc1 = warp_sum(acc1) * hs2;
    acc2 = warp_sum(acc2) * hs2;
    acc3 = warp_sum(acc3) * hs2;
    if (lane == 0) {
        store_linear(acc0, n, t0, out_stride, out_col_off, bias, gate, y_bf, y_f32, apply_relu2, out_fp32, add_residual);
        if (ok1) store_linear(acc1, n, t0 + 1, out_stride, out_col_off, bias, gate, y_bf, y_f32, apply_relu2, out_fp32, add_residual);
        if (ok2) store_linear(acc2, n, t0 + 2, out_stride, out_col_off, bias, gate, y_bf, y_f32, apply_relu2, out_fp32, add_residual);
        if (ok3) store_linear(acc3, n, t0 + 3, out_stride, out_col_off, bias, gate, y_bf, y_f32, apply_relu2, out_fp32, add_residual);
    }
}

__global__ void k_rmsnorm_bf16(const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* out, int T, int D, float eps) {
    __shared__ float smem[32];
    int t = blockIdx.x;
    if (t >= T) return;
    const __nv_bfloat16* xr = x + static_cast<int64_t>(t) * D;
    __nv_bfloat16* yr = out + static_cast<int64_t>(t) * D;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float v = __bfloat162float(xr[i]);
        ss = fmaf(v, v, ss);
    }
    float total = block_sum(ss, smem);
    float rstd = rsqrtf(total / static_cast<float>(D) + eps);
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float n0 = __bfloat162float(__float2bfloat16(__bfloat162float(xr[i]) * rstd));
        yr[i] = __float2bfloat16(n0 * __bfloat162float(w[i]));
    }
}

__global__ void k_rmsnorm_film_bf16(const __nv_bfloat16* x, const __nv_bfloat16* w, const __nv_bfloat16* scale,
                                    const __nv_bfloat16* shift, __nv_bfloat16* out, int T, int D, float eps) {
    __shared__ float smem[32];
    int t = blockIdx.x;
    if (t >= T) return;
    const __nv_bfloat16* xr = x + static_cast<int64_t>(t) * D;
    __nv_bfloat16* yr = out + static_cast<int64_t>(t) * D;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float v = __bfloat162float(xr[i]);
        ss = fmaf(v, v, ss);
    }
    float total = block_sum(ss, smem);
    float rstd = rsqrtf(total / static_cast<float>(D) + eps);
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float n0 = __bfloat162float(__float2bfloat16(__bfloat162float(xr[i]) * rstd));
        float normed = __bfloat162float(__float2bfloat16(n0 * __bfloat162float(w[i])));
        yr[i] = __float2bfloat16(fmaf(normed, __bfloat162float(scale[i]), __bfloat162float(shift[i])));
    }
}

__global__ void k_seam_entry_bf16(const __nv_bfloat16* loop_input, const __nv_bfloat16* input_h, const __nv_bfloat16* entry_norm_w,
                                  const __nv_bfloat16* entry_scale, const __nv_bfloat16* entry_shift, const __nv_bfloat16* input_mix,
                                  __nv_bfloat16* out, int T, int D, float eps) {
    __shared__ float smem[32];
    int t = blockIdx.x;
    if (t >= T) return;
    const __nv_bfloat16* xr = loop_input + static_cast<int64_t>(t) * D;
    const __nv_bfloat16* ih = input_h + static_cast<int64_t>(t) * D;
    __nv_bfloat16* yr = out + static_cast<int64_t>(t) * D;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float v = __bfloat162float(xr[i]);
        ss = fmaf(v, v, ss);
    }
    float total = block_sum(ss, smem);
    float rstd = rsqrtf(total / static_cast<float>(D) + eps);
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float n0 = __bfloat162float(__float2bfloat16(__bfloat162float(xr[i]) * rstd));
        float normed = __bfloat162float(__float2bfloat16(n0 * __bfloat162float(entry_norm_w[i])));
        float y = __bfloat162float(__float2bfloat16(fmaf(normed, __bfloat162float(entry_scale[i]), __bfloat162float(entry_shift[i]))));
        y = fmaf(__bfloat162float(input_mix[i]), __bfloat162float(ih[i]), y);
        yr[i] = __float2bfloat16(y);
    }
}

__global__ void k_state_update_exit_bf16(__nv_bfloat16* state, const __nv_bfloat16* cur, const __nv_bfloat16* proj_logits,
                                         const float* alpha, const __nv_bfloat16* exit_gate, int T, int D) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (d >= D || t >= T) return;
    int64_t idx = static_cast<int64_t>(t) * D + d;
    float s = __bfloat162float(state[idx]);
    float c = __bfloat162float(cur[idx]);
    float sig = __bfloat162float(__float2bfloat16(d_sigmoid(__bfloat162float(proj_logits[idx]))));
    float alp = __bfloat162float(__float2bfloat16(alpha[d]));
    float beta = __bfloat162float(__float2bfloat16(sig * alp));
    float ns = __bfloat162float(__float2bfloat16(fmaf(beta, __bfloat162float(__float2bfloat16(c - s)), s)));
    float out_s = fmaf(__bfloat162float(exit_gate[d]), __bfloat162float(__float2bfloat16(ns - s)), s);
    state[idx] = __float2bfloat16(out_s);
}

__global__ void k_add_bf16(const __nv_bfloat16* a, const __nv_bfloat16* b, __nv_bfloat16* out, int T, int D) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (d >= D || t >= T) return;
    int64_t idx = static_cast<int64_t>(t) * D + d;
    out[idx] = __float2bfloat16(__bfloat162float(a[idx]) + __bfloat162float(b[idx]));
}

__global__ void k_gdp_conv1d_silu(const __nv_bfloat16* x_in, const __nv_bfloat16* w_conv,
                                  __nv_bfloat16* conv_state, __nv_bfloat16* x_out, __nv_bfloat16* conv_ckpt,
                                  int T, int C, int K) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    int hist = K - 1;
    const __nv_bfloat16* wc = w_conv + static_cast<int64_t>(c) * K;
    float w0 = __bfloat162float(wc[0]);
    float w1 = __bfloat162float(wc[1]);
    float w2 = (K > 2) ? __bfloat162float(wc[2]) : 0.0f;
    float w3 = (K > 3) ? __bfloat162float(wc[3]) : 0.0f;
    __nv_bfloat16* st = conv_state + static_cast<int64_t>(c) * hist;
    __nv_bfloat16 s0 = (hist > 0) ? st[0] : __float2bfloat16(0.0f);
    __nv_bfloat16 s1 = (hist > 1) ? st[1] : __float2bfloat16(0.0f);
    __nv_bfloat16 s2 = (hist > 2) ? st[2] : __float2bfloat16(0.0f);
    int64_t ckpt_stride = static_cast<int64_t>(C) * hist;
    for (int t = 0; t < T; ++t) {
        __nv_bfloat16 xt = x_in[static_cast<int64_t>(t) * C + c];
        float acc;
        if (K == 4) {
            acc = __bfloat162float(s0) * w0 + __bfloat162float(s1) * w1 + __bfloat162float(s2) * w2 + __bfloat162float(xt) * w3;
            s0 = s1; s1 = s2; s2 = xt;
        } else if (K == 3) {
            acc = __bfloat162float(s0) * w0 + __bfloat162float(s1) * w1 + __bfloat162float(xt) * w2;
            s0 = s1; s1 = xt;
        } else {
            acc = __bfloat162float(s0) * w0 + __bfloat162float(xt) * w1;
            s0 = xt;
        }
        x_out[static_cast<int64_t>(t) * C + c] = __float2bfloat16(d_silu(acc));
        if (conv_ckpt && t + 1 < T) {
            __nv_bfloat16* ck = conv_ckpt + static_cast<int64_t>(t) * ckpt_stride + static_cast<int64_t>(c) * hist;
            if (hist > 0) ck[0] = s0;
            if (hist > 1) ck[1] = s1;
            if (hist > 2) ck[2] = s2;
        }
    }
    if (hist > 0) st[0] = s0;
    if (hist > 1) st[1] = s1;
    if (hist > 2) st[2] = s2;
}

__global__ void k_gdp_recurrence(const __nv_bfloat16* conv_out, const __nv_bfloat16* b_in, const __nv_bfloat16* a_in,
                                 const float* A_log, const float* dt_bias, float* ssm_state, __nv_bfloat16* out,
                                 float* ssm_ckpt, int T, int M, int H, int HV, int K, int V) {
    int hv = blockIdx.x;
    if (hv >= HV) return;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int n_warps = blockDim.x >> 5;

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
        int r = warp + i * n_warps;
        if (r < V && (lane * 2 + 1) < K) {
            s_reg[i] = reinterpret_cast<const float2*>(S_h + static_cast<int64_t>(r) * K)[lane];
        } else {
            s_reg[i] = make_float2(0.0f, 0.0f);
        }
    }

    float neg_A = -expf(A_log[hv]);
    float dt_b = dt_bias[hv];
    float scale = rsqrtf(static_cast<float>(K));
    bool fast_m3_k64 = (K == 64 && V == 32 && M == 3 && n_warps >= 8);

    for (int t = 0; t < T; ++t) {
        const __nv_bfloat16* row = conv_out + static_cast<int64_t>(t) * cdim;
        if (fast_m3_k64) {
            int c0 = lane * 2;
            if (warp == 0) {
                int64_t qoff = static_cast<int64_t>(3) * vdim + static_cast<int64_t>(3) * kdim + h * 64 + c0;
                float q0 = __bfloat162float(row[qoff]);
                float q1 = __bfloat162float(row[qoff + 1]);
                float qinv = scale * rsqrtf(warp_sum(q0 * q0 + q1 * q1) + 1e-6f);
                s_q[c0] = q0 * qinv;
                s_q[c0 + 1] = q1 * qinv;
            } else if (warp <= 3) {
                int s = warp - 1;
                int64_t koff = static_cast<int64_t>(3) * vdim + static_cast<int64_t>(s) * kdim + h * 64 + c0;
                float k0 = __bfloat162float(row[koff]);
                float k1 = __bfloat162float(row[koff + 1]);
                float kinv = rsqrtf(warp_sum(k0 * k0 + k1 * k1) + 1e-6f);
                s_k[s][c0] = k0 * kinv;
                s_k[s][c0 + 1] = k1 * kinv;
            } else if (warp <= 6) {
                int s = warp - 4;
                s_v[s][lane] = __bfloat162float(row[static_cast<int64_t>(s) * vdim + hv * 32 + lane]);
            } else if (warp == 7 && lane == 0) {
                float a_val = __bfloat162float(a_in[static_cast<int64_t>(t) * HV + hv]);
                s_decay = expf(neg_A * d_softplus(a_val + dt_b));
                for (int s = 0; s < 3; ++s) {
                    s_beta[s] = d_sigmoid(__bfloat162float(b_in[(static_cast<int64_t>(t) * 3 + s) * HV + hv]));
                }
            }
            __syncthreads();
        } else {
            if (tid == 0) {
                float a_val = __bfloat162float(a_in[static_cast<int64_t>(t) * HV + hv]);
                s_decay = expf(neg_A * d_softplus(a_val + dt_b));
                for (int s = 0; s < M; ++s) {
                    s_beta[s] = d_sigmoid(__bfloat162float(b_in[(static_cast<int64_t>(t) * M + s) * HV + hv]));
                }
            }
            if (tid < K) s_q[tid] = __bfloat162float(row[static_cast<int64_t>(M) * vdim + static_cast<int64_t>(M) * kdim + h * K + tid]);
            __syncthreads();
            float qsq = (tid < K) ? (s_q[tid] * s_q[tid]) : 0.0f;
            float qinv = scale * rsqrtf(block_sum(qsq, s_red) + 1e-6f);
            if (tid < K) s_q[tid] *= qinv;
            for (int s = 0; s < M; ++s) {
                if (tid < K) s_k[s][tid] = __bfloat162float(row[static_cast<int64_t>(M) * vdim + static_cast<int64_t>(s) * kdim + h * K + tid]);
                if (tid < V) s_v[s][tid] = __bfloat162float(row[static_cast<int64_t>(s) * vdim + hv * V + tid]);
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
                int r = warp + i * n_warps;
                if (r < V) {
                    float pred = warp_sum(s_reg[i].x * k0 + s_reg[i].y * k1);
                    float dv = (s_v[s][r] - pred) * bs;
                    s_reg[i].x = fmaf(dv, k0, s_reg[i].x);
                    s_reg[i].y = fmaf(dv, k1, s_reg[i].y);
                }
            }
        }
        float q0 = s_q[c0], q1 = s_q[c0 + 1];
        for (int i = 0; i < 4; ++i) {
            int r = warp + i * n_warps;
            if (r < V) {
                float acc = warp_sum(s_reg[i].x * q0 + s_reg[i].y * q1);
                if (lane == 0) out[static_cast<int64_t>(t) * vdim + hv * V + r] = __float2bfloat16(acc);
            }
        }
        if (ssm_ckpt && t + 1 < T) {
            float* C_h = ssm_ckpt + static_cast<int64_t>(t) * ckpt_stride + static_cast<int64_t>(hv) * V * K;
            for (int i = 0; i < 4; ++i) {
                int r = warp + i * n_warps;
                if (r < V && (lane * 2 + 1) < K) {
                    reinterpret_cast<float2*>(C_h + static_cast<int64_t>(r) * K)[lane] = s_reg[i];
                }
            }
        }
        if (t + 1 < T) __syncthreads();
    }

    for (int i = 0; i < 4; ++i) {
        int r = warp + i * n_warps;
        if (r < V && (lane * 2 + 1) < K) {
            reinterpret_cast<float2*>(S_h + static_cast<int64_t>(r) * K)[lane] = s_reg[i];
        }
    }
}

__global__ void k_gdp_gated_group_rmsnorm(const __nv_bfloat16* x, const __nv_bfloat16* z, const __nv_bfloat16* w,
                                          __nv_bfloat16* out, int T, int D, int group_size, float eps) {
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
            y0 = __bfloat162float(x[row_base + tid]) * d_silu(__bfloat162float(z[row_base + tid]));
            ss = fmaf(y0, y0, ss);
        }
        int i1 = tid + static_cast<int>(blockDim.x);
        if (i1 < group_size) {
            y1 = __bfloat162float(x[row_base + i1]) * d_silu(__bfloat162float(z[row_base + i1]));
            ss = fmaf(y1, y1, ss);
        }
        float total = block_sum(ss, smem);
        float rstd = rsqrtf(total / static_cast<float>(group_size) + eps);
        if (tid < group_size) {
            float n0 = __bfloat162float(__float2bfloat16(y0 * rstd));
            out[row_base + tid] = __float2bfloat16(n0 * __bfloat162float(w[w_base + tid]));
        }
        if (i1 < group_size) {
            float n1 = __bfloat162float(__float2bfloat16(y1 * rstd));
            out[row_base + i1] = __float2bfloat16(n1 * __bfloat162float(w[w_base + i1]));
        }
        return;
    }
    float ss = 0.0f;
    for (int i = tid; i < group_size; i += blockDim.x) {
        float y = __bfloat162float(x[row_base + i]) * d_silu(__bfloat162float(z[row_base + i]));
        ss = fmaf(y, y, ss);
    }
    float total = block_sum(ss, smem);
    float rstd = rsqrtf(total / static_cast<float>(group_size) + eps);
    for (int i = tid; i < group_size; i += blockDim.x) {
        float y = __bfloat162float(x[row_base + i]) * d_silu(__bfloat162float(z[row_base + i]));
        float n0 = __bfloat162float(__float2bfloat16(y * rstd));
        out[row_base + i] = __float2bfloat16(n0 * __bfloat162float(w[w_base + i]));
    }
}

__global__ void k_kv_cache_write(const __nv_bfloat16* k_in, const __nv_bfloat16* v_in,
                                 __nv_bfloat16* k_cache, __nv_bfloat16* v_cache,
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

__global__ void k_kv_cache_write_fp8(const __nv_bfloat16* k_in, const __nv_bfloat16* v_in,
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
    const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(&kv2);
    const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(&vv2);
    float2 kf0 = __bfloat1622float2(kp[0]);
    float2 kf1 = __bfloat1622float2(kp[1]);
    float2 vf0 = __bfloat1622float2(vp[0]);
    float2 vf1 = __bfloat1622float2(vp[1]);
    float km = fmaxf(fmaxf(fabsf(kf0.x), fabsf(kf0.y)), fmaxf(fabsf(kf1.x), fabsf(kf1.y)));
    float vm = fmaxf(fmaxf(fabsf(vf0.x), fabsf(vf0.y)), fmaxf(fabsf(vf1.x), fabsf(vf1.y)));
    float k_amax = warp_max(km);
    float v_amax = warp_max(vm);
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
        static_cast<uint32_t>(d_f32_to_fp8_e4m3(kf0.x * inv_ks)) |
        (static_cast<uint32_t>(d_f32_to_fp8_e4m3(kf0.y * inv_ks)) << 8u) |
        (static_cast<uint32_t>(d_f32_to_fp8_e4m3(kf1.x * inv_ks)) << 16u) |
        (static_cast<uint32_t>(d_f32_to_fp8_e4m3(kf1.y * inv_ks)) << 24u);
    uint32_t vpack =
        static_cast<uint32_t>(d_f32_to_fp8_e4m3(vf0.x * inv_vs)) |
        (static_cast<uint32_t>(d_f32_to_fp8_e4m3(vf0.y * inv_vs)) << 8u) |
        (static_cast<uint32_t>(d_f32_to_fp8_e4m3(vf1.x * inv_vs)) << 16u) |
        (static_cast<uint32_t>(d_f32_to_fp8_e4m3(vf1.y * inv_vs)) << 24u);
    reinterpret_cast<uint32_t*>(k_cache + sc_idx * head_dim)[lane] = kpack;
    reinterpret_cast<uint32_t*>(v_cache + sc_idx * head_dim)[lane] = vpack;
}

__global__ void k_gqa_attn(const __nv_bfloat16* q_in, const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache,
                           __nv_bfloat16* out, const int32_t* block_table, const int32_t* d_pos,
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

    const __nv_bfloat16* qr = q_in + static_cast<int64_t>(t) * q_dim + qh * head_dim;
    float q0 = __bfloat162float(qr[lane * 4 + 0]);
    float q1 = __bfloat162float(qr[lane * 4 + 1]);
    float q2 = __bfloat162float(qr[lane * 4 + 2]);
    float q3 = __bfloat162float(qr[lane * 4 + 3]);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float m_max = -INFINITY;
    float l_sum = 0.0f;

    for (int pos = 0; pos < seq_len; ++pos) {
        int phys_pos = (block_table[pos >> 6] << 6) | (pos & 63);
        int64_t off = static_cast<int64_t>(phys_pos) * kv_dim + kv_h * head_dim + lane * 4;
        float dot = q0 * __bfloat162float(k_cache[off + 0]) + q1 * __bfloat162float(k_cache[off + 1]) +
                    q2 * __bfloat162float(k_cache[off + 2]) + q3 * __bfloat162float(k_cache[off + 3]);
        float score = warp_sum(dot) * scale;
        float m_new = fmaxf(m_max, score);
        float exp_old = (m_max == -INFINITY) ? 0.0f : expf(m_max - m_new);
        float exp_cur = expf(score - m_new);
        l_sum = l_sum * exp_old + exp_cur;
        a0 = a0 * exp_old + __bfloat162float(v_cache[off + 0]) * exp_cur;
        a1 = a1 * exp_old + __bfloat162float(v_cache[off + 1]) * exp_cur;
        a2 = a2 * exp_old + __bfloat162float(v_cache[off + 2]) * exp_cur;
        a3 = a3 * exp_old + __bfloat162float(v_cache[off + 3]) * exp_cur;
        m_max = m_new;
    }
    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    __nv_bfloat16* dst = out + static_cast<int64_t>(t) * q_dim + qh * head_dim + lane * 4;
    dst[0] = __float2bfloat16(a0 * inv_l);
    dst[1] = __float2bfloat16(a1 * inv_l);
    dst[2] = __float2bfloat16(a2 * inv_l);
    dst[3] = __float2bfloat16(a3 * inv_l);
}

__global__ void k_gqa_attn_fp8(const __nv_bfloat16* q_in, const uint8_t* k_cache, const uint8_t* v_cache,
                               const float* k_scale, const float* v_scale,
                               __nv_bfloat16* out, const int32_t* block_table, const int32_t* d_pos,
                               int T, int n_q_heads, int n_kv_heads, int head_dim,
                               int start_pos, float scale) {
    int qh = blockIdx.x;
    int t = blockIdx.y;
    int lane = threadIdx.x & 31;
    if (qh >= n_q_heads || t >= T) return;
    int kv_h = qh / (n_q_heads / n_kv_heads);
    int q_dim = n_q_heads * head_dim;
    int seq_len = (d_pos ? d_pos[0] : start_pos) + t + 1;

    const __nv_bfloat16* qr = q_in + static_cast<int64_t>(t) * q_dim + qh * head_dim;
    float q0 = __bfloat162float(qr[lane * 4 + 0]);
    float q1 = __bfloat162float(qr[lane * 4 + 1]);
    float q2 = __bfloat162float(qr[lane * 4 + 2]);
    float q3 = __bfloat162float(qr[lane * 4 + 3]);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float m_max = -INFINITY;
    float l_sum = 0.0f;

    for (int pos = 0; pos < seq_len; ++pos) {
        int phys_pos = (block_table[pos >> 6] << 6) | (pos & 63);
        int64_t sc_idx = static_cast<int64_t>(phys_pos) * n_kv_heads + kv_h;
        uint32_t kb = reinterpret_cast<const uint32_t*>(k_cache + sc_idx * head_dim)[lane];
        float2 kf0 = d_fp8x2_e4m3(static_cast<uint16_t>(kb & 0xFFFFu));
        float2 kf1 = d_fp8x2_e4m3(static_cast<uint16_t>(kb >> 16u));
        float dot = q0 * kf0.x + q1 * kf0.y + q2 * kf1.x + q3 * kf1.y;
        float score = warp_sum(dot) * (scale * k_scale[sc_idx]);
        float m_new = fmaxf(m_max, score);
        float exp_old = (m_max == -INFINITY) ? 0.0f : expf(m_max - m_new);
        float exp_cur = expf(score - m_new);
        l_sum = l_sum * exp_old + exp_cur;
        uint32_t vb = reinterpret_cast<const uint32_t*>(v_cache + sc_idx * head_dim)[lane];
        float2 vf0 = d_fp8x2_e4m3(static_cast<uint16_t>(vb & 0xFFFFu));
        float2 vf1 = d_fp8x2_e4m3(static_cast<uint16_t>(vb >> 16u));
        float pvs = exp_cur * v_scale[sc_idx];
        a0 = a0 * exp_old + vf0.x * pvs;
        a1 = a1 * exp_old + vf0.y * pvs;
        a2 = a2 * exp_old + vf1.x * pvs;
        a3 = a3 * exp_old + vf1.y * pvs;
        m_max = m_new;
    }
    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    __nv_bfloat16* dst = out + static_cast<int64_t>(t) * q_dim + qh * head_dim + lane * 4;
    dst[0] = __float2bfloat16(a0 * inv_l);
    dst[1] = __float2bfloat16(a1 * inv_l);
    dst[2] = __float2bfloat16(a2 * inv_l);
    dst[3] = __float2bfloat16(a3 * inv_l);
}

__global__ void k_gqa_attn_splitk(const __nv_bfloat16* q_in, const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache,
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
    int n_warps = gqa_ratio * nt;
    int tid = threadIdx.x;
    int warp = tid >> 5;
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
    if (warp < n_warps) {
        int t_loc = warp / gqa_ratio;
        int g = warp - t_loc * gqa_ratio;
        t = t_base + t_loc;
        qh = kv_h * gqa_ratio + g;
        my_q_pos = base_pos + t;
        if (p0 < p1) {
            const __nv_bfloat16* qr = q_in + static_cast<int64_t>(t) * q_dim + qh * head_dim + lane * 4;
            uint2 qv2 = *reinterpret_cast<const uint2*>(qr);
            const __nv_bfloat162* qp = reinterpret_cast<const __nv_bfloat162*>(&qv2);
            float2 qf0 = __bfloat1622float2(qp[0]);
            float2 qf1 = __bfloat1622float2(qp[1]);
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

        if (warp < n_warps && my_q_pos >= kp0) {
            int lim = min(n_kv, my_q_pos - kp0 + 1);
            for (int j = 0; j < lim; ++j) {
                uint2 kv2 = sK[j * 32 + lane];
                const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(&kv2);
                float2 kf0 = __bfloat1622float2(kp[0]);
                float2 kf1 = __bfloat1622float2(kp[1]);
                float dot = q0 * kf0.x + q1 * kf0.y + q2 * kf1.x + q3 * kf1.y;
                float score = warp_sum(dot) * scale;
                float m_new = fmaxf(m_max, score);
                float exp_old = (m_max == -INFINITY) ? 0.0f : expf(m_max - m_new);
                float exp_cur = expf(score - m_new);
                l_sum = l_sum * exp_old + exp_cur;
                uint2 vv2 = sV[j * 32 + lane];
                const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(&vv2);
                float2 vf0 = __bfloat1622float2(vp[0]);
                float2 vf1 = __bfloat1622float2(vp[1]);
                a0 = a0 * exp_old + vf0.x * exp_cur;
                a1 = a1 * exp_old + vf0.y * exp_cur;
                a2 = a2 * exp_old + vf1.x * exp_cur;
                a3 = a3 * exp_old + vf1.y * exp_cur;
                m_max = m_new;
            }
        }
        __syncthreads();
    }

    if (warp < n_warps) {
        int64_t slot_idx = (static_cast<int64_t>(t) * n_q_heads + qh) * n_splits + sp;
        float* dst_o = part_o + slot_idx * head_dim + lane * 4;
        dst_o[0] = a0; dst_o[1] = a1; dst_o[2] = a2; dst_o[3] = a3;
        if (lane == 0) {
            part_ml[slot_idx * 2 + 0] = m_max;
            part_ml[slot_idx * 2 + 1] = l_sum;
        }
    }
}

__global__ void k_gqa_attn_splitk_fp8(const __nv_bfloat16* q_in, const uint8_t* k_cache, const uint8_t* v_cache,
                                      const float* k_scale, const float* v_scale,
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
    int n_warps = gqa_ratio * nt;
    int tid = threadIdx.x;
    int warp = tid >> 5;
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
    if (warp < n_warps) {
        int t_loc = warp / gqa_ratio;
        int g = warp - t_loc * gqa_ratio;
        t = t_base + t_loc;
        qh = kv_h * gqa_ratio + g;
        my_q_pos = base_pos + t;
        if (p0 < p1) {
            const __nv_bfloat16* qr = q_in + static_cast<int64_t>(t) * q_dim + qh * head_dim + lane * 4;
            uint2 qv2 = *reinterpret_cast<const uint2*>(qr);
            const __nv_bfloat162* qp = reinterpret_cast<const __nv_bfloat162*>(&qv2);
            float2 qf0 = __bfloat1622float2(qp[0]);
            float2 qf1 = __bfloat1622float2(qp[1]);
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
            float ks = __shfl_sync(0xFFFFFFFFu, (c == 0) ? k_scale[sc_idx] : 0.0f, 0);
            float vs = __shfl_sync(0xFFFFFFFFu, (c == 0) ? v_scale[sc_idx] : 0.0f, 0);
            uint32_t kb = reinterpret_cast<const uint32_t*>(k_cache + sc_idx * head_dim)[c];
            float2 kf0 = d_fp8x2_e4m3(static_cast<uint16_t>(kb & 0xFFFFu));
            float2 kf1 = d_fp8x2_e4m3(static_cast<uint16_t>(kb >> 16u));
            uint2 kv2;
            __nv_bfloat162* kdst = reinterpret_cast<__nv_bfloat162*>(&kv2);
            kdst[0] = __floats2bfloat162_rn(kf0.x * ks, kf0.y * ks);
            kdst[1] = __floats2bfloat162_rn(kf1.x * ks, kf1.y * ks);
            sK[r * 32 + c] = kv2;
            uint32_t vb = reinterpret_cast<const uint32_t*>(v_cache + sc_idx * head_dim)[c];
            float2 vf0 = d_fp8x2_e4m3(static_cast<uint16_t>(vb & 0xFFFFu));
            float2 vf1 = d_fp8x2_e4m3(static_cast<uint16_t>(vb >> 16u));
            uint2 vv2;
            __nv_bfloat162* vdst = reinterpret_cast<__nv_bfloat162*>(&vv2);
            vdst[0] = __floats2bfloat162_rn(vf0.x * vs, vf0.y * vs);
            vdst[1] = __floats2bfloat162_rn(vf1.x * vs, vf1.y * vs);
            sV[r * 32 + c] = vv2;
        }
        __syncthreads();

        if (warp < n_warps && my_q_pos >= kp0) {
            int lim = min(n_kv, my_q_pos - kp0 + 1);
            for (int j = 0; j < lim; ++j) {
                uint2 kv2 = sK[j * 32 + lane];
                const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(&kv2);
                float2 kf0 = __bfloat1622float2(kp[0]);
                float2 kf1 = __bfloat1622float2(kp[1]);
                float dot = q0 * kf0.x + q1 * kf0.y + q2 * kf1.x + q3 * kf1.y;
                float score = warp_sum(dot) * scale;
                float m_new = fmaxf(m_max, score);
                float exp_old = (m_max == -INFINITY) ? 0.0f : expf(m_max - m_new);
                float exp_cur = expf(score - m_new);
                l_sum = l_sum * exp_old + exp_cur;
                uint2 vv2 = sV[j * 32 + lane];
                const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(&vv2);
                float2 vf0 = __bfloat1622float2(vp[0]);
                float2 vf1 = __bfloat1622float2(vp[1]);
                a0 = a0 * exp_old + vf0.x * exp_cur;
                a1 = a1 * exp_old + vf0.y * exp_cur;
                a2 = a2 * exp_old + vf1.x * exp_cur;
                a3 = a3 * exp_old + vf1.y * exp_cur;
                m_max = m_new;
            }
        }
        __syncthreads();
    }

    if (warp < n_warps) {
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
                                         __nv_bfloat16* out, int T, int n_q_heads,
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
    __nv_bfloat16* dst = out + static_cast<int64_t>(t) * q_dim + qh * head_dim + lane * 4;
    dst[0] = __float2bfloat16(a0 * inv_l);
    dst[1] = __float2bfloat16(a1 * inv_l);
    dst[2] = __float2bfloat16(a2 * inv_l);
    dst[3] = __float2bfloat16(a3 * inv_l);
}

__global__ void k_gqa_attn_prefill_tiled(const __nv_bfloat16* q_in, const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache,
                                         __nv_bfloat16* out, const int32_t* block_table,
                                         int T, int n_q_heads, int n_kv_heads, int start_pos, float scale) {
    int qh = blockIdx.x;
    int t_base = blockIdx.y * 8;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int tid = threadIdx.x;
    if (qh >= n_q_heads || t_base >= T) return;
    int kv_h = qh / (n_q_heads / n_kv_heads);
    int kv_dim = n_kv_heads * 128;
    int q_dim = n_q_heads * 128;
    int nt = min(8, T - t_base);
    int k_end = start_pos + t_base + nt;

    __shared__ __nv_bfloat16 sK[32 * 128];
    __shared__ __nv_bfloat16 sV[32 * 128];

    int t = t_base + warp;
    bool valid_t = (t < T);
    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
    if (valid_t) {
        const __nv_bfloat16* qr = q_in + static_cast<int64_t>(t) * q_dim + qh * 128 + lane * 4;
        q0 = __bfloat162float(qr[0]) * scale;
        q1 = __bfloat162float(qr[1]) * scale;
        q2 = __bfloat162float(qr[2]) * scale;
        q3 = __bfloat162float(qr[3]) * scale;
    }
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float m_max = -INFINITY;
    float l_sum = 0.0f;
    int my_qp = start_pos + t;

    for (int kp0 = 0; kp0 < k_end; kp0 += 32) {
        int n_kv = min(32, k_end - kp0);
        for (int i = tid; i < 32 * 32; i += 256) {
            int r = i >> 5;
            int c4 = (i & 31) * 4;
            if (r < n_kv) {
                int kp = kp0 + r;
                int phys = (block_table[kp >> 6] << 6) | (kp & 63);
                int64_t off = static_cast<int64_t>(phys) * kv_dim + kv_h * 128 + c4;
                *reinterpret_cast<uint2*>(sK + r * 128 + c4) = *reinterpret_cast<const uint2*>(k_cache + off);
                *reinterpret_cast<uint2*>(sV + r * 128 + c4) = *reinterpret_cast<const uint2*>(v_cache + off);
            }
        }
        __syncthreads();

        if (valid_t) {
            int lim = min(n_kv, my_qp - kp0 + 1);
            for (int j = 0; j < lim; ++j) {
                const __nv_bfloat16* kr = sK + j * 128 + lane * 4;
                float dot = q0 * __bfloat162float(kr[0]) + q1 * __bfloat162float(kr[1]) +
                            q2 * __bfloat162float(kr[2]) + q3 * __bfloat162float(kr[3]);
                float score = warp_sum(dot);
                float m_new = fmaxf(m_max, score);
                float exp_old = (m_max == -INFINITY) ? 0.0f : expf(m_max - m_new);
                float exp_cur = expf(score - m_new);
                l_sum = l_sum * exp_old + exp_cur;
                const __nv_bfloat16* vr = sV + j * 128 + lane * 4;
                a0 = a0 * exp_old + __bfloat162float(vr[0]) * exp_cur;
                a1 = a1 * exp_old + __bfloat162float(vr[1]) * exp_cur;
                a2 = a2 * exp_old + __bfloat162float(vr[2]) * exp_cur;
                a3 = a3 * exp_old + __bfloat162float(vr[3]) * exp_cur;
                m_max = m_new;
            }
        }
        __syncthreads();
    }

    if (valid_t) {
        float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        __nv_bfloat16* dst = out + static_cast<int64_t>(t) * q_dim + qh * 128 + lane * 4;
        dst[0] = __float2bfloat16(a0 * inv_l);
        dst[1] = __float2bfloat16(a1 * inv_l);
        dst[2] = __float2bfloat16(a2 * inv_l);
        dst[3] = __float2bfloat16(a3 * inv_l);
    }
}

__global__ void k_gqa_attn_prefill_tiled_fp8(const __nv_bfloat16* q_in, const uint8_t* k_cache, const uint8_t* v_cache,
                                             const float* k_scale, const float* v_scale,
                                             __nv_bfloat16* out, const int32_t* block_table,
                                             int T, int n_q_heads, int n_kv_heads, int start_pos, float scale) {
    int qh = blockIdx.x;
    int t_base = blockIdx.y * 8;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int tid = threadIdx.x;
    if (qh >= n_q_heads || t_base >= T) return;
    int kv_h = qh / (n_q_heads / n_kv_heads);
    int q_dim = n_q_heads * 128;
    int nt = min(8, T - t_base);
    int k_end = start_pos + t_base + nt;

    __shared__ __nv_bfloat16 sK[32 * 128];
    __shared__ __nv_bfloat16 sV[32 * 128];

    int t = t_base + warp;
    bool valid_t = (t < T);
    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
    if (valid_t) {
        const __nv_bfloat16* qr = q_in + static_cast<int64_t>(t) * q_dim + qh * 128 + lane * 4;
        q0 = __bfloat162float(qr[0]) * scale;
        q1 = __bfloat162float(qr[1]) * scale;
        q2 = __bfloat162float(qr[2]) * scale;
        q3 = __bfloat162float(qr[3]) * scale;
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
                float ks = k_scale[sc_idx];
                float vs = v_scale[sc_idx];
                uint32_t kb = reinterpret_cast<const uint32_t*>(k_cache + sc_idx * 128)[c];
                float2 kf0 = d_fp8x2_e4m3(static_cast<uint16_t>(kb & 0xFFFFu));
                float2 kf1 = d_fp8x2_e4m3(static_cast<uint16_t>(kb >> 16u));
                sK[r * 128 + c * 4 + 0] = __float2bfloat16(kf0.x * ks);
                sK[r * 128 + c * 4 + 1] = __float2bfloat16(kf0.y * ks);
                sK[r * 128 + c * 4 + 2] = __float2bfloat16(kf1.x * ks);
                sK[r * 128 + c * 4 + 3] = __float2bfloat16(kf1.y * ks);
                uint32_t vb = reinterpret_cast<const uint32_t*>(v_cache + sc_idx * 128)[c];
                float2 vf0 = d_fp8x2_e4m3(static_cast<uint16_t>(vb & 0xFFFFu));
                float2 vf1 = d_fp8x2_e4m3(static_cast<uint16_t>(vb >> 16u));
                sV[r * 128 + c * 4 + 0] = __float2bfloat16(vf0.x * vs);
                sV[r * 128 + c * 4 + 1] = __float2bfloat16(vf0.y * vs);
                sV[r * 128 + c * 4 + 2] = __float2bfloat16(vf1.x * vs);
                sV[r * 128 + c * 4 + 3] = __float2bfloat16(vf1.y * vs);
            }
        }
        __syncthreads();

        if (valid_t) {
            int lim = min(n_kv, my_qp - kp0 + 1);
            for (int j = 0; j < lim; ++j) {
                const __nv_bfloat16* kr = sK + j * 128 + lane * 4;
                float dot = q0 * __bfloat162float(kr[0]) + q1 * __bfloat162float(kr[1]) +
                            q2 * __bfloat162float(kr[2]) + q3 * __bfloat162float(kr[3]);
                float score = warp_sum(dot);
                float m_new = fmaxf(m_max, score);
                float exp_old = (m_max == -INFINITY) ? 0.0f : expf(m_max - m_new);
                float exp_cur = expf(score - m_new);
                l_sum = l_sum * exp_old + exp_cur;
                const __nv_bfloat16* vr = sV + j * 128 + lane * 4;
                a0 = a0 * exp_old + __bfloat162float(vr[0]) * exp_cur;
                a1 = a1 * exp_old + __bfloat162float(vr[1]) * exp_cur;
                a2 = a2 * exp_old + __bfloat162float(vr[2]) * exp_cur;
                a3 = a3 * exp_old + __bfloat162float(vr[3]) * exp_cur;
                m_max = m_new;
            }
        }
        __syncthreads();
    }

    if (valid_t) {
        float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        __nv_bfloat16* dst = out + static_cast<int64_t>(t) * q_dim + qh * 128 + lane * 4;
        dst[0] = __float2bfloat16(a0 * inv_l);
        dst[1] = __float2bfloat16(a1 * inv_l);
        dst[2] = __float2bfloat16(a2 * inv_l);
        dst[3] = __float2bfloat16(a3 * inv_l);
    }
}

}

void embed_rows(const int32_t* ids, const __nv_bfloat16* table, __nv_bfloat16* out, int T, int D, cudaStream_t s) {
    k_embed_rows<<<dim3((D + 255) / 256, T), 256, 0, s>>>(ids, table, out, T, D);
}

void copy2_bf16(const __nv_bfloat16* src, __nv_bfloat16* dst0, __nv_bfloat16* dst1, int T, int D, cudaStream_t s) {
    k_copy2_bf16<<<dim3((D + 255) / 256, T), 256, 0, s>>>(src, dst0, dst1, T, D);
}

void add_copy_bf16(const __nv_bfloat16* a, const __nv_bfloat16* b, __nv_bfloat16* dst0, __nv_bfloat16* dst1, int T, int D, cudaStream_t s) {
    k_add_copy_bf16<<<dim3((D + 255) / 256, T), 256, 0, s>>>(a, b, dst0, dst1, T, D);
}

void argmax_f32(const float* logits, int32_t* out_ids, int T, int V, cudaStream_t s) {
    k_argmax_f32<<<T, 256, 0, s>>>(logits, out_ids, T, V);
}

void dequant_mxfp8_to_bf16(const uint8_t* w_fp8, const uint8_t* w_sc, __nv_bfloat16* out, int N, int K, cudaStream_t s) {
    int64_t total_vecs = (static_cast<int64_t>(N) * K) >> 4;
    k_dequant_mxfp8_to_bf16<<<static_cast<int>((total_vecs + 255) / 256), 256, 0, s>>>(w_fp8, w_sc, out, N, K);
}

void dequant_nvfp4_to_bf16(const uint8_t* w_pk, const uint8_t* w_sc, float scale2, __nv_bfloat16* out, int N, int K, cudaStream_t s) {
    int64_t total_blks = (static_cast<int64_t>(N) * K) >> 4;
    k_dequant_nvfp4_to_bf16<<<static_cast<int>((total_blks + 255) / 256), 256, 0, s>>>(w_pk, w_sc, scale2, out, N, K);
}

void linear_epilogue_bf16(const __nv_bfloat16* src, const __nv_bfloat16* bias, const __nv_bfloat16* gate,
                          __nv_bfloat16* y_bf, float* y_f32, int T, int N, int out_stride, int out_col_off,
                          bool apply_relu2, bool out_fp32, bool add_residual, cudaStream_t s) {
    int st = (out_stride > 0) ? out_stride : N;
    k_linear_epilogue_bf16<<<dim3((N + 255) / 256, T), 256, 0, s>>>(
        src, bias, gate, y_bf, y_f32, T, N, st, out_col_off,
        apply_relu2 ? 1 : 0, out_fp32 ? 1 : 0, add_residual ? 1 : 0);
}

void bf16_linear(const __nv_bfloat16* x, const __nv_bfloat16* w, const __nv_bfloat16* bias, const __nv_bfloat16* gate,
                 __nv_bfloat16* y_bf, float* y_f32, int T, int N, int K,
                 int out_stride, int out_col_off, bool apply_relu2, bool out_fp32, bool add_residual, cudaStream_t s) {
    int st = (out_stride > 0) ? out_stride : N;
    if (T == 1) {
        k_bf16_linear<<<dim3((N + 7) / 8, 1), 128, 0, s>>>(
            x, w, bias, gate, y_bf, y_f32, T, N, K, st, out_col_off,
            apply_relu2 ? 1 : 0, out_fp32 ? 1 : 0, add_residual ? 1 : 0);
    } else {
        k_bf16_linear_t4<<<dim3((N + 3) / 4, (T + 3) / 4), 128, 0, s>>>(
            x, w, bias, gate, y_bf, y_f32, T, N, K, st, out_col_off,
            apply_relu2 ? 1 : 0, out_fp32 ? 1 : 0, add_residual ? 1 : 0);
    }
}

void mxfp8_linear(const __nv_bfloat16* x, const uint8_t* w_fp8, const uint8_t* w_sc, const __nv_bfloat16* bias, const __nv_bfloat16* gate,
                  __nv_bfloat16* y_bf, float* y_f32, int T, int N, int K,
                  int out_stride, int out_col_off, bool apply_relu2, bool out_fp32, bool add_residual, cudaStream_t s) {
    int st = (out_stride > 0) ? out_stride : N;
    if (T == 1) {
        k_mxfp8_linear<<<dim3((N + 7) / 8, 1), 128, 0, s>>>(
            x, w_fp8, w_sc, bias, gate, y_bf, y_f32, T, N, K, st, out_col_off,
            apply_relu2 ? 1 : 0, out_fp32 ? 1 : 0, add_residual ? 1 : 0);
    } else {
        k_mxfp8_linear_t4<<<dim3((N + 3) / 4, (T + 3) / 4), 128, 0, s>>>(
            x, w_fp8, w_sc, bias, gate, y_bf, y_f32, T, N, K, st, out_col_off,
            apply_relu2 ? 1 : 0, out_fp32 ? 1 : 0, add_residual ? 1 : 0);
    }
}

void nvfp4_linear(const __nv_bfloat16* x, const uint8_t* w_pk, const uint8_t* w_sc, float scale2, const __nv_bfloat16* bias, const __nv_bfloat16* gate,
                  __nv_bfloat16* y_bf, float* y_f32, int T, int N, int K,
                  int out_stride, int out_col_off, bool apply_relu2, bool out_fp32, bool add_residual, cudaStream_t s) {
    int st = (out_stride > 0) ? out_stride : N;
    if (T == 1) {
        k_nvfp4_linear<<<dim3((N + 7) / 8, 1), 128, 0, s>>>(
            x, w_pk, w_sc, scale2, bias, gate, y_bf, y_f32, T, N, K, st, out_col_off,
            apply_relu2 ? 1 : 0, out_fp32 ? 1 : 0, add_residual ? 1 : 0);
    } else {
        k_nvfp4_linear_t4<<<dim3((N + 3) / 4, (T + 3) / 4), 128, 0, s>>>(
            x, w_pk, w_sc, scale2, bias, gate, y_bf, y_f32, T, N, K, st, out_col_off,
            apply_relu2 ? 1 : 0, out_fp32 ? 1 : 0, add_residual ? 1 : 0);
    }
}

void rmsnorm_bf16(const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* out, int T, int D, float eps, cudaStream_t s) {
    k_rmsnorm_bf16<<<T, 256, 0, s>>>(x, w, out, T, D, eps);
}

void rmsnorm_film_bf16(const __nv_bfloat16* x, const __nv_bfloat16* w, const __nv_bfloat16* scale,
                       const __nv_bfloat16* shift, __nv_bfloat16* out, int T, int D, float eps, cudaStream_t s) {
    k_rmsnorm_film_bf16<<<T, 256, 0, s>>>(x, w, scale, shift, out, T, D, eps);
}

void seam_entry_bf16(const __nv_bfloat16* loop_input, const __nv_bfloat16* input_h, const __nv_bfloat16* entry_norm_w,
                     const __nv_bfloat16* entry_scale, const __nv_bfloat16* entry_shift, const __nv_bfloat16* input_mix,
                     __nv_bfloat16* out, int T, int D, float eps, cudaStream_t s) {
    k_seam_entry_bf16<<<T, 256, 0, s>>>(loop_input, input_h, entry_norm_w, entry_scale, entry_shift, input_mix, out, T, D, eps);
}

void state_update_exit_bf16(__nv_bfloat16* state, const __nv_bfloat16* cur, const __nv_bfloat16* proj_logits,
                            const float* alpha, const __nv_bfloat16* exit_gate, int T, int D, cudaStream_t s) {
    k_state_update_exit_bf16<<<dim3((D + 255) / 256, T), 256, 0, s>>>(state, cur, proj_logits, alpha, exit_gate, T, D);
}

void add_bf16(const __nv_bfloat16* a, const __nv_bfloat16* b, __nv_bfloat16* out, int T, int D, cudaStream_t s) {
    k_add_bf16<<<dim3((D + 255) / 256, T), 256, 0, s>>>(a, b, out, T, D);
}

void gdp_conv1d_silu(const __nv_bfloat16* x_in, const __nv_bfloat16* w_conv, __nv_bfloat16* conv_state,
                     __nv_bfloat16* x_out, __nv_bfloat16* conv_ckpt, int T, int C, int K, cudaStream_t s) {
    k_gdp_conv1d_silu<<<(C + 255) / 256, 256, 0, s>>>(x_in, w_conv, conv_state, x_out, conv_ckpt, T, C, K);
}

void gdp_recurrence(const __nv_bfloat16* conv_out, const __nv_bfloat16* b_in, const __nv_bfloat16* a_in,
                    const float* A_log, const float* dt_bias, float* ssm_state, __nv_bfloat16* out, float* ssm_ckpt,
                    int T, int M, int H, int HV, int K, int V, cudaStream_t s) {
    k_gdp_recurrence<<<HV, 256, 0, s>>>(conv_out, b_in, a_in, A_log, dt_bias, ssm_state, out, ssm_ckpt, T, M, H, HV, K, V);
}

void gdp_gated_group_rmsnorm(const __nv_bfloat16* x, const __nv_bfloat16* z, const __nv_bfloat16* w,
                             __nv_bfloat16* out, int T, int D, int group_size, float eps, cudaStream_t s) {
    k_gdp_gated_group_rmsnorm<<<dim3(D / group_size, T), 256, 0, s>>>(x, z, w, out, T, D, group_size, eps);
}

void kv_cache_write(const __nv_bfloat16* k_in, const __nv_bfloat16* v_in,
                    __nv_bfloat16* k_cache, __nv_bfloat16* v_cache,
                    const int32_t* block_table, const int32_t* d_pos,
                    int T, int n_kv_heads, int head_dim, int start_pos, cudaStream_t s) {
    int kv_dim = n_kv_heads * head_dim;
    k_kv_cache_write<<<dim3((kv_dim + 255) / 256, T), 256, 0, s>>>(k_in, v_in, k_cache, v_cache, block_table, d_pos, T, kv_dim, start_pos);
}

void kv_cache_write_fp8(const __nv_bfloat16* k_in, const __nv_bfloat16* v_in,
                        uint8_t* k_cache, uint8_t* v_cache, float* k_scale, float* v_scale,
                        const int32_t* block_table, const int32_t* d_pos,
                        int T, int n_kv_heads, int head_dim, int start_pos, cudaStream_t s) {
    k_kv_cache_write_fp8<<<dim3(n_kv_heads, T), 32, 0, s>>>(
        k_in, v_in, k_cache, v_cache, k_scale, v_scale, block_table, d_pos, T, n_kv_heads, head_dim, start_pos);
}

void gqa_attn(const __nv_bfloat16* q_in, const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache,
              __nv_bfloat16* out, const int32_t* block_table, const int32_t* d_pos,
              float* split_o, float* split_ml, int max_splits,
              int T, int n_q_heads, int n_kv_heads, int head_dim,
              int start_pos, float scale, cudaStream_t s) {
    if (T >= 16 && head_dim == 128 && d_pos == nullptr) {
        k_gqa_attn_prefill_tiled<<<dim3(n_q_heads, (T + 7) / 8), 256, 0, s>>>(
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
        k_gqa_attn_splitk<<<dim3(n_kv_heads, n_splits, t_tiles), tg_threads, 0, s>>>(
            q_in, k_cache, v_cache, block_table, d_pos, split_o, split_ml,
            T, n_q_heads, n_kv_heads, head_dim, start_pos, n_splits, scale);
        k_gqa_attn_splitk_reduce<<<dim3(n_q_heads, T), 32, 0, s>>>(
            split_o, split_ml, out, T, n_q_heads, head_dim, n_splits);
    } else {
        k_gqa_attn<<<dim3(n_q_heads, T), 32, 0, s>>>(
            q_in, k_cache, v_cache, out, block_table, d_pos, T, n_q_heads, n_kv_heads, head_dim, start_pos, scale);
    }
}

void gqa_attn_fp8(const __nv_bfloat16* q_in, const uint8_t* k_cache, const uint8_t* v_cache,
                  const float* k_scale, const float* v_scale,
                  __nv_bfloat16* out, const int32_t* block_table, const int32_t* d_pos,
                  float* split_o, float* split_ml, int max_splits,
                  int T, int n_q_heads, int n_kv_heads, int head_dim,
                  int start_pos, float scale, cudaStream_t s) {
    if (T >= 16 && head_dim == 128 && d_pos == nullptr) {
        k_gqa_attn_prefill_tiled_fp8<<<dim3(n_q_heads, (T + 7) / 8), 256, 0, s>>>(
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
        k_gqa_attn_splitk_fp8<<<dim3(n_kv_heads, n_splits, t_tiles), tg_threads, 0, s>>>(
            q_in, k_cache, v_cache, k_scale, v_scale, block_table, d_pos, split_o, split_ml,
            T, n_q_heads, n_kv_heads, head_dim, start_pos, n_splits, scale);
        k_gqa_attn_splitk_reduce<<<dim3(n_q_heads, T), 32, 0, s>>>(
            split_o, split_ml, out, T, n_q_heads, head_dim, n_splits);
    } else {
        k_gqa_attn_fp8<<<dim3(n_q_heads, T), 32, 0, s>>>(
            q_in, k_cache, v_cache, k_scale, v_scale, out, block_table, d_pos,
            T, n_q_heads, n_kv_heads, head_dim, start_pos, scale);
    }
}

}
