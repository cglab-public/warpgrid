#include "models/dory2/cuda/kernels.cuh"
#include <cuda_fp4.h>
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

__device__ __forceinline__ void d_mma_m16n8k16_bf16(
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
    __trap();
#endif
}

__device__ __forceinline__ uint32_t d_pack_bf16x2_f32(float a, float b) {
    __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ uint32_t d_pack_bf16x2_raw(__nv_bfloat16 a, __nv_bfloat16 b) {
    uint16_t lo = *reinterpret_cast<const uint16_t*>(&a);
    uint16_t hi = *reinterpret_cast<const uint16_t*>(&b);
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16u);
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

__device__ __forceinline__ size_t d_scale_swizzle_idx(int row, int col, int K_s) {
    int tm = row >> 7;
    int tk = col >> 2;
    int m_in = row & 127;
    int k_in = col & 3;
    return (static_cast<size_t>(tm) * static_cast<size_t>(K_s >> 2) + static_cast<size_t>(tk)) * 512u
         + static_cast<size_t>(m_in & 31) * 16u + static_cast<size_t>(m_in >> 5) * 4u + static_cast<size_t>(k_in);
}

__device__ __forceinline__ void d_mxfp8_ue8m0_scale(float bmax, uint8_t& s_u8, float& inv_s) {
    if (bmax <= 0.0f) {
        s_u8 = 127u;
        inv_s = 0.0f;
        return;
    }
    float need = fmaxf(bmax * (1.0f / 448.0f), 1.17549435e-38f);
    uint32_t bits = __float_as_uint(need);
    int exp_i = static_cast<int>((bits >> 23u) & 0xFFu) - 127 + ((bits & 0x7FFFFFu) != 0 ? 1 : 0);
    exp_i = max(-126, min(127, exp_i));
    s_u8 = static_cast<uint8_t>(exp_i + 127);
    inv_s = __uint_as_float(static_cast<uint32_t>(127 - exp_i) << 23u);
}

__global__ void k_swizzle_block_scales(const uint8_t* src, uint8_t* dst, int N, int K_s) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = static_cast<int64_t>(N) * K_s;
    if (idx >= total) return;
    int row = static_cast<int>(idx / K_s);
    int col = static_cast<int>(idx - static_cast<int64_t>(row) * K_s);
    dst[d_scale_swizzle_idx(row, col, K_s)] = src[idx];
}

__global__ void k_quant_bf16_to_nvfp4_swiz(const __nv_bfloat16* x, uint8_t* out_fp4, uint8_t* out_sc_swiz,
                                           int M, int M_pad, int M_s_pad, int K) {
    int K_s = K >> 4;
    int m = blockIdx.y;
    int blk = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M_s_pad || blk >= K_s) return;
    if (m >= M) {
        if (m < M_pad) {
            uint8_t* dst_u8 = out_fp4 + static_cast<size_t>(m) * static_cast<size_t>(K >> 1) + static_cast<size_t>(blk) * 8u;
            *reinterpret_cast<uint2*>(dst_u8) = make_uint2(0u, 0u);
        }
        out_sc_swiz[d_scale_swizzle_idx(m, blk, K_s)] = 0u;
        return;
    }
    const uint4* row4 = reinterpret_cast<const uint4*>(x + static_cast<size_t>(m) * K + static_cast<size_t>(blk) * 16u);
    uint4 r0 = row4[0];
    uint4 r1 = row4[1];
    const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
    const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&r1);
    float vals[16];
    float bmax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f0 = __bfloat1622float2(p0[i]);
        float2 f1 = __bfloat1622float2(p1[i]);
        vals[2 * i + 0] = f0.x;
        vals[2 * i + 1] = f0.y;
        vals[8 + 2 * i + 0] = f1.x;
        vals[8 + 2 * i + 1] = f1.y;
        bmax = fmaxf(bmax, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
    }
    uint8_t s_u8 = 0u;
    float inv_s = 0.0f;
    if (bmax > 0.0f) {
        float sc = fminf(448.0f, bmax * (1.0f / 6.0f));
        s_u8 = static_cast<uint8_t>(__nv_cvt_float_to_fp8(sc, __NV_SATFINITE, __NV_E4M3));
        if (s_u8 == 0u && bmax > 1e-6f) s_u8 = 1u;
        float s_real = d_fp8_e4m3(s_u8);
        if (s_real > 0.0f) inv_s = 1.0f / s_real;
    }
    out_sc_swiz[d_scale_swizzle_idx(m, blk, K_s)] = s_u8;
    uint32_t w0 = 0u, w1 = 0u;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        uint32_t b0 = static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(
            make_float2(vals[2 * p] * inv_s, vals[2 * p + 1] * inv_s), __NV_E2M1, cudaRoundNearest));
        uint32_t b1 = static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(
            make_float2(vals[8 + 2 * p] * inv_s, vals[8 + 2 * p + 1] * inv_s), __NV_E2M1, cudaRoundNearest));
        w0 |= (b0 << (p * 8));
        w1 |= (b1 << (p * 8));
    }
    uint8_t* dst_u8 = out_fp4 + static_cast<size_t>(m) * static_cast<size_t>(K >> 1) + static_cast<size_t>(blk) * 8u;
    *reinterpret_cast<uint2*>(dst_u8) = make_uint2(w0, w1);
}

__global__ void k_quant_bf16_to_mxfp8_swiz(const __nv_bfloat16* x, uint8_t* out_fp8, uint8_t* out_sc_swiz,
                                           int M, int M_pad, int M_s_pad, int K) {
    int K_s = K >> 5;
    int m = blockIdx.x;
    int gtid = blockIdx.y * blockDim.x + threadIdx.x;
    int grp = gtid >> 2;
    int sub = gtid & 3;
    if (m >= M_s_pad || grp >= K_s) return;
    if (m >= M) {
        if (m < M_pad) {
            uint8_t* dst_u8 = out_fp8 + static_cast<int64_t>(m) * K + grp * 32;
            reinterpret_cast<uint2*>(dst_u8)[sub] = make_uint2(0u, 0u);
        }
        if (sub == 0) out_sc_swiz[d_scale_swizzle_idx(m, grp, K_s)] = 127u;
        return;
    }
    uint4 xv = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(m) * K + grp * 32)[sub];
    const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
    float2 f0 = __bfloat1622float2(xp[0]);
    float2 f1 = __bfloat1622float2(xp[1]);
    float2 f2 = __bfloat1622float2(xp[2]);
    float2 f3 = __bfloat1622float2(xp[3]);
    float bmax = fmaxf(fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))),
                       fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
    bmax = fmaxf(bmax, __shfl_xor_sync(0xFFFFFFFFu, bmax, 1));
    bmax = fmaxf(bmax, __shfl_xor_sync(0xFFFFFFFFu, bmax, 2));
    uint8_t s_u8 = 127u;
    float inv_s = 0.0f;
    d_mxfp8_ue8m0_scale(bmax, s_u8, inv_s);
    if (sub == 0) out_sc_swiz[d_scale_swizzle_idx(m, grp, K_s)] = s_u8;
    uint32_t w0 = static_cast<uint32_t>(__nv_cvt_float2_to_fp8x2(make_float2(f0.x * inv_s, f0.y * inv_s), __NV_SATFINITE, __NV_E4M3))
                | (static_cast<uint32_t>(__nv_cvt_float2_to_fp8x2(make_float2(f1.x * inv_s, f1.y * inv_s), __NV_SATFINITE, __NV_E4M3)) << 16u);
    uint32_t w1 = static_cast<uint32_t>(__nv_cvt_float2_to_fp8x2(make_float2(f2.x * inv_s, f2.y * inv_s), __NV_SATFINITE, __NV_E4M3))
                | (static_cast<uint32_t>(__nv_cvt_float2_to_fp8x2(make_float2(f3.x * inv_s, f3.y * inv_s), __NV_SATFINITE, __NV_E4M3)) << 16u);
    uint8_t* dst_u8 = out_fp8 + static_cast<int64_t>(m) * K + grp * 32;
    reinterpret_cast<uint2*>(dst_u8)[sub] = make_uint2(w0, w1);
}

__global__ void k_linear_epilogue_bf16_vec8(const __nv_bfloat16* src, const __nv_bfloat16* bias, const __nv_bfloat16* gate,
                                            __nv_bfloat16* y_bf, int T, int N, int out_stride, int out_col_off,
                                            int apply_relu2, int add_residual) {
    int n8 = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    int n = n8 * 8;
    if (n >= N || t >= T) return;
    uint4 sv = *reinterpret_cast<const uint4*>(src + static_cast<int64_t>(t) * N + n);
    uint4 bv = bias ? *reinterpret_cast<const uint4*>(bias + n) : make_uint4(0u, 0u, 0u, 0u);
    uint4 gv = gate ? *reinterpret_cast<const uint4*>(gate + n) : make_uint4(0u, 0u, 0u, 0u);
    int64_t dst_off = static_cast<int64_t>(t) * out_stride + out_col_off + n;
    uint4 rv = add_residual ? *reinterpret_cast<const uint4*>(y_bf + dst_off) : make_uint4(0u, 0u, 0u, 0u);
    const __nv_bfloat162* sp = reinterpret_cast<const __nv_bfloat162*>(&sv);
    const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&bv);
    const __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(&gv);
    const __nv_bfloat162* rp = reinterpret_cast<const __nv_bfloat162*>(&rv);
    uint4 outv;
    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&outv);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 sf = __bfloat1622float2(sp[i]);
        if (bias) {
            float2 bf = __bfloat1622float2(bp[i]);
            sf.x += bf.x;
            sf.y += bf.y;
        }
        if (apply_relu2) {
            sf.x = fmaxf(sf.x, 0.0f); sf.x *= sf.x;
            sf.y = fmaxf(sf.y, 0.0f); sf.y *= sf.y;
        }
        if (gate) {
            float2 gf = __bfloat1622float2(gp[i]);
            sf.x = __bfloat162float(__float2bfloat16(sf.x)) * gf.x;
            sf.y = __bfloat162float(__float2bfloat16(sf.y)) * gf.y;
        }
        if (add_residual) {
            float2 rf = __bfloat1622float2(rp[i]);
            sf.x += rf.x;
            sf.y += rf.y;
        }
        op[i] = __floats2bfloat162_rn(sf.x, sf.y);
    }
    *reinterpret_cast<uint4*>(y_bf + dst_off) = outv;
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

__global__ void k_gdp_conv1d_silu_parallel(const __nv_bfloat16* x_in, const __nv_bfloat16* w_conv,
                                           const __nv_bfloat16* conv_state, __nv_bfloat16* x_out,
                                           int T, int C, int K) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int t0 = blockIdx.y * 16;
    if (c >= C || t0 >= T) return;
    int hist = K - 1;
    const __nv_bfloat16* wc = w_conv + static_cast<int64_t>(c) * K;
    float w0 = __bfloat162float(wc[0]);
    float w1 = __bfloat162float(wc[1]);
    float w2 = (K > 2) ? __bfloat162float(wc[2]) : 0.0f;
    float w3 = (K > 3) ? __bfloat162float(wc[3]) : 0.0f;
    const __nv_bfloat16* st = conv_state + static_cast<int64_t>(c) * hist;
    auto get_x = [&](int idx) -> __nv_bfloat16 {
        if (idx >= 0) return x_in[static_cast<int64_t>(idx) * C + c];
        return st[hist + idx];
    };
    __nv_bfloat16 s0 = (hist > 0) ? get_x(t0 - hist) : __float2bfloat16(0.0f);
    __nv_bfloat16 s1 = (hist > 1) ? get_x(t0 - hist + 1) : __float2bfloat16(0.0f);
    __nv_bfloat16 s2 = (hist > 2) ? get_x(t0 - hist + 2) : __float2bfloat16(0.0f);
    int t_end = min(T, t0 + 16);
    for (int t = t0; t < t_end; ++t) {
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
    }
}

__global__ void k_gdp_conv1d_update_state(const __nv_bfloat16* x_in, __nv_bfloat16* conv_state, int T, int C, int K) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    int hist = K - 1;
    __nv_bfloat16* st = conv_state + static_cast<int64_t>(c) * hist;
    for (int i = 0; i < hist; ++i) {
        st[i] = x_in[static_cast<int64_t>(T - hist + i) * C + c];
    }
}

__global__ void k_gdp_wy_prepare(const __nv_bfloat16* conv_out, const __nv_bfloat16* b_in, const __nv_bfloat16* a_in,
                                 const float* A_log, const float* dt_bias,
                                 __nv_bfloat16* u_buf, __nv_bfloat16* w_buf, __nv_bfloat16* k_norm, float* g_buf,
                                 int T, int H, int HV) {
    int c = blockIdx.x;
    int hv = blockIdx.y;
    if (hv >= HV) return;
    int t0 = c * 16;
    int nt = min(16, T - t0);
    int nl = nt * 3;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t4 = lane & 3;
    int ratio = HV / H;
    int h = hv / ratio;
    int vdim = HV * 32;
    int kdim = H * 64;
    int cdim = 3 * vdim + 4 * kdim;

    __shared__ __nv_bfloat16 s_Kbf[48 * 72];
    __shared__ __nv_bfloat16 s_Vbf[48 * 40];
    __shared__ __nv_bfloat16 s_Abf[48 * 56];
    __shared__ __nv_bfloat16 s_Tbf[48 * 56];
    __shared__ __nv_bfloat16 s_tmp[32 * 24];
    __shared__ float s_diag[3][16 * 16];
    __shared__ float s_g[16];
    __shared__ float s_b[48];

    float neg_A = -expf(A_log[hv]);
    float dt_b = dt_bias[hv];

    if (warp == 0) {
        float ld = 0.0f;
        if (lane < nt) {
            float a_val = __bfloat162float(a_in[static_cast<int64_t>(t0 + lane) * HV + hv]);
            ld = neg_A * d_softplus(a_val + dt_b);
        }
        #pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            float prev = __shfl_up_sync(0xFFFFFFFFu, ld, off);
            if (lane >= off && lane < 16) ld += prev;
        }
        if (lane < 16) {
            s_g[lane] = ld;
            g_buf[(static_cast<int64_t>(c) * HV + hv) * 16 + lane] = ld;
        }
    }
    if (tid < 48) {
        if (tid < nl) {
            int tau = tid / 3;
            int s = tid - tau * 3;
            s_b[tid] = d_sigmoid(__bfloat162float(b_in[(static_cast<int64_t>(t0 + tau) * 3 + s) * HV + hv]));
        } else {
            s_b[tid] = 0.0f;
        }
    }
    bool write_k = (hv == h * ratio);
    __nv_bfloat16* k_dst = write_k ? (k_norm + (static_cast<int64_t>(c) * H + h) * (48 * 64)) : nullptr;
    for (int p = warp; p < 48; p += 4) {
        int c0 = lane * 2;
        if (p < nl) {
            int tau = p / 3;
            int s = p - tau * 3;
            const __nv_bfloat16* row = conv_out + static_cast<int64_t>(t0 + tau) * cdim;
            int64_t koff = static_cast<int64_t>(3) * vdim + static_cast<int64_t>(s) * kdim + h * 64 + c0;
            float k0 = __bfloat162float(row[koff]);
            float k1 = __bfloat162float(row[koff + 1]);
            float kinv = rsqrtf(warp_sum(k0 * k0 + k1 * k1) + 1e-6f);
            __nv_bfloat162 kb2 = __floats2bfloat162_rn(k0 * kinv, k1 * kinv);
            *reinterpret_cast<__nv_bfloat162*>(s_Kbf + p * 72 + c0) = kb2;
            if (write_k) *reinterpret_cast<__nv_bfloat162*>(k_dst + p * 64 + c0) = kb2;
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
            const __nv_bfloat16* row = conv_out + static_cast<int64_t>(t0 + tau) * cdim;
            float2 vf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(row + static_cast<int64_t>(s) * vdim + hv * 32 + c2));
            float bp = s_b[p];
            *reinterpret_cast<__nv_bfloat162*>(s_Vbf + p * 40 + c2) = __floats2bfloat162_rn(vf.x * bp, vf.y * bp);
        } else {
            *reinterpret_cast<uint32_t*>(s_Vbf + p * 40 + c2) = 0u;
        }
    }

    static constexpr int kTileM[12] = {0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2};
    static constexpr int kTileN[12] = {0, 1, 0, 1, 2, 3, 0, 1, 2, 3, 4, 5};
    for (int ti = warp; ti < 12; ti += 4) {
        int m0 = kTileM[ti] * 16;
        int n0 = kTileN[ti] * 8;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int k0 = 0; k0 < 64; k0 += 16) {
            int kc = k0 + t4 * 2;
            uint32_t a[4];
            a[0] = *reinterpret_cast<const uint32_t*>(s_Kbf + (m0 + g) * 72 + kc);
            a[1] = *reinterpret_cast<const uint32_t*>(s_Kbf + (m0 + g + 8) * 72 + kc);
            a[2] = *reinterpret_cast<const uint32_t*>(s_Kbf + (m0 + g) * 72 + kc + 8);
            a[3] = *reinterpret_cast<const uint32_t*>(s_Kbf + (m0 + g + 8) * 72 + kc + 8);
            uint32_t b[2];
            b[0] = *reinterpret_cast<const uint32_t*>(s_Kbf + (n0 + g) * 72 + kc);
            b[1] = *reinterpret_cast<const uint32_t*>(s_Kbf + (n0 + g) * 72 + kc + 8);
            d_mma_m16n8k16_bf16(acc, a, b, acc);
        }
        int r0 = m0 + g;
        int r1 = r0 + 8;
        int c0 = n0 + t4 * 2;
        int c1 = c0 + 1;
        float g_r0 = s_g[r0 / 3];
        float g_r1 = s_g[r1 / 3];
        float g_c0 = s_g[c0 / 3];
        float g_c1 = s_g[c1 / 3];
        float a00 = (r0 > c0 && r0 < nl) ? (acc[0] * s_b[r0] * expf(g_r0 - g_c0)) : 0.0f;
        float a01 = (r0 > c1 && r0 < nl) ? (acc[1] * s_b[r0] * expf(g_r0 - g_c1)) : 0.0f;
        float a10 = (r1 > c0 && r1 < nl) ? (acc[2] * s_b[r1] * expf(g_r1 - g_c0)) : 0.0f;
        float a11 = (r1 > c1 && r1 < nl) ? (acc[3] * s_b[r1] * expf(g_r1 - g_c1)) : 0.0f;
        *reinterpret_cast<__nv_bfloat162*>(s_Abf + r0 * 56 + c0) = __floats2bfloat162_rn(a00, a01);
        *reinterpret_cast<__nv_bfloat162*>(s_Abf + r1 * 56 + c0) = __floats2bfloat162_rn(a10, a11);
        if (kTileM[ti] == (kTileN[ti] >> 1)) {
            int bi = kTileM[ti];
            int lr0 = g;
            int lr1 = g + 8;
            int lc0 = (kTileN[ti] & 1) * 8 + t4 * 2;
            s_diag[bi][lr0 * 16 + lc0] = a00;
            s_diag[bi][lr0 * 16 + lc0 + 1] = a01;
            s_diag[bi][lr1 * 16 + lc0] = a10;
            s_diag[bi][lr1 * 16 + lc0 + 1] = a11;
        }
    }
    for (int i = tid; i < 48 * 28; i += 128) {
        reinterpret_cast<uint32_t*>(s_Tbf)[i] = 0u;
    }
    __syncthreads();

    for (int i = tid; i < 48 * 32; i += 128) {
        int p = i >> 5;
        int c2 = (i & 31) * 2;
        if (p < nl) {
            float sc = s_b[p] * expf(s_g[p / 3]);
            float2 kf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(s_Kbf + p * 72 + c2));
            *reinterpret_cast<__nv_bfloat162*>(s_Kbf + p * 72 + c2) = __floats2bfloat162_rn(kf.x * sc, kf.y * sc);
        }
    }

    if (warp < 3 && lane < 16) {
        int bi = warp;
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
            s_Tbf[(base + r) * 56 + base + col] = __float2bfloat16(tcol[r]);
        }
    }
    __syncthreads();

    auto mul_16x16_neg = [&](const __nv_bfloat16* A, int ldA, const __nv_bfloat16* B, int ldB,
                             __nv_bfloat16* C, int ldC, int ni, float sign) {
        int n0 = ni * 8;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        uint32_t a[4];
        a[0] = *reinterpret_cast<const uint32_t*>(A + g * ldA + t4 * 2);
        a[1] = *reinterpret_cast<const uint32_t*>(A + (g + 8) * ldA + t4 * 2);
        a[2] = *reinterpret_cast<const uint32_t*>(A + g * ldA + 8 + t4 * 2);
        a[3] = *reinterpret_cast<const uint32_t*>(A + (g + 8) * ldA + 8 + t4 * 2);
        uint32_t b[2];
        int bc = n0 + g;
        b[0] = d_pack_bf16x2_raw(B[(t4 * 2) * ldB + bc], B[(t4 * 2 + 1) * ldB + bc]);
        b[1] = d_pack_bf16x2_raw(B[(8 + t4 * 2) * ldB + bc], B[(8 + t4 * 2 + 1) * ldB + bc]);
        d_mma_m16n8k16_bf16(acc, a, b, acc);
        int c0 = n0 + t4 * 2;
        *reinterpret_cast<__nv_bfloat162*>(C + g * ldC + c0) = __floats2bfloat162_rn(acc[0] * sign, acc[1] * sign);
        *reinterpret_cast<__nv_bfloat162*>(C + (g + 8) * ldC + c0) = __floats2bfloat162_rn(acc[2] * sign, acc[3] * sign);
    };

    if (warp < 2) {
        mul_16x16_neg(s_Tbf + 16 * 56 + 16, 56, s_Abf + 16 * 56 + 0, 56, s_tmp + 0 * 24, 24, warp, -1.0f);
    } else {
        mul_16x16_neg(s_Tbf + 32 * 56 + 32, 56, s_Abf + 32 * 56 + 16, 56, s_tmp + 16 * 24, 24, warp - 2, -1.0f);
    }
    __syncthreads();

    if (warp < 2) {
        mul_16x16_neg(s_tmp + 0 * 24, 24, s_Tbf + 0 * 56 + 0, 56, s_Tbf + 16 * 56 + 0, 56, warp, 1.0f);
    } else {
        mul_16x16_neg(s_tmp + 16 * 24, 24, s_Tbf + 16 * 56 + 16, 56, s_Tbf + 32 * 56 + 16, 56, warp - 2, 1.0f);
    }
    __syncthreads();

    if (warp < 2) {
        int n0 = warp * 8;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int k0 = 0; k0 < 32; k0 += 16) {
            const __nv_bfloat16* A = s_Tbf + 32 * 56 + 16 + k0;
            const __nv_bfloat16* B = s_Abf + (16 + k0) * 56 + 0;
            uint32_t a[4];
            a[0] = *reinterpret_cast<const uint32_t*>(A + g * 56 + t4 * 2);
            a[1] = *reinterpret_cast<const uint32_t*>(A + (g + 8) * 56 + t4 * 2);
            a[2] = *reinterpret_cast<const uint32_t*>(A + g * 56 + 8 + t4 * 2);
            a[3] = *reinterpret_cast<const uint32_t*>(A + (g + 8) * 56 + 8 + t4 * 2);
            uint32_t b[2];
            int bc = n0 + g;
            b[0] = d_pack_bf16x2_raw(B[(t4 * 2) * 56 + bc], B[(t4 * 2 + 1) * 56 + bc]);
            b[1] = d_pack_bf16x2_raw(B[(8 + t4 * 2) * 56 + bc], B[(8 + t4 * 2 + 1) * 56 + bc]);
            d_mma_m16n8k16_bf16(acc, a, b, acc);
        }
        int c0 = n0 + t4 * 2;
        *reinterpret_cast<__nv_bfloat162*>(s_tmp + g * 24 + c0) = __floats2bfloat162_rn(-acc[0], -acc[1]);
        *reinterpret_cast<__nv_bfloat162*>(s_tmp + (g + 8) * 24 + c0) = __floats2bfloat162_rn(-acc[2], -acc[3]);
    }
    __syncthreads();

    if (warp < 2) {
        mul_16x16_neg(s_tmp, 24, s_Tbf + 0 * 56 + 0, 56, s_Tbf + 32 * 56 + 0, 56, warp, 1.0f);
    }
    __syncthreads();

    int64_t ch_idx = static_cast<int64_t>(c) * HV + hv;
    __nv_bfloat16* u_dst = u_buf + ch_idx * (48 * 32);
    __nv_bfloat16* w_dst = w_buf + ch_idx * (48 * 64);

    for (int ti = warp; ti < 12; ti += 4) {
        int m0 = (ti >> 2) * 16;
        int n0 = (ti & 3) * 8;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        int k_end = m0 + 16;
        for (int k0 = 0; k0 < k_end; k0 += 16) {
            int kc = k0 + t4 * 2;
            uint32_t a[4];
            a[0] = *reinterpret_cast<const uint32_t*>(s_Tbf + (m0 + g) * 56 + kc);
            a[1] = *reinterpret_cast<const uint32_t*>(s_Tbf + (m0 + g + 8) * 56 + kc);
            a[2] = *reinterpret_cast<const uint32_t*>(s_Tbf + (m0 + g) * 56 + kc + 8);
            a[3] = *reinterpret_cast<const uint32_t*>(s_Tbf + (m0 + g + 8) * 56 + kc + 8);
            uint32_t b[2];
            int vc = n0 + g;
            b[0] = d_pack_bf16x2_raw(s_Vbf[kc * 40 + vc], s_Vbf[(kc + 1) * 40 + vc]);
            b[1] = d_pack_bf16x2_raw(s_Vbf[(kc + 8) * 40 + vc], s_Vbf[(kc + 9) * 40 + vc]);
            d_mma_m16n8k16_bf16(acc, a, b, acc);
        }
        int r0 = m0 + g;
        int r1 = r0 + 8;
        int c0 = n0 + t4 * 2;
        *reinterpret_cast<__nv_bfloat162*>(u_dst + r0 * 32 + c0) = __floats2bfloat162_rn(acc[0], acc[1]);
        *reinterpret_cast<__nv_bfloat162*>(u_dst + r1 * 32 + c0) = __floats2bfloat162_rn(acc[2], acc[3]);
    }

    for (int ti = warp; ti < 24; ti += 4) {
        int m0 = (ti >> 3) * 16;
        int n0 = (ti & 7) * 8;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        int k_end = m0 + 16;
        for (int k0 = 0; k0 < k_end; k0 += 16) {
            int kc = k0 + t4 * 2;
            uint32_t a[4];
            a[0] = *reinterpret_cast<const uint32_t*>(s_Tbf + (m0 + g) * 56 + kc);
            a[1] = *reinterpret_cast<const uint32_t*>(s_Tbf + (m0 + g + 8) * 56 + kc);
            a[2] = *reinterpret_cast<const uint32_t*>(s_Tbf + (m0 + g) * 56 + kc + 8);
            a[3] = *reinterpret_cast<const uint32_t*>(s_Tbf + (m0 + g + 8) * 56 + kc + 8);
            uint32_t b[2];
            int vc = n0 + g;
            b[0] = d_pack_bf16x2_raw(s_Kbf[kc * 72 + vc], s_Kbf[(kc + 1) * 72 + vc]);
            b[1] = d_pack_bf16x2_raw(s_Kbf[(kc + 8) * 72 + vc], s_Kbf[(kc + 9) * 72 + vc]);
            d_mma_m16n8k16_bf16(acc, a, b, acc);
        }
        int r0 = m0 + g;
        int r1 = r0 + 8;
        int c0 = n0 + t4 * 2;
        *reinterpret_cast<__nv_bfloat162*>(w_dst + r0 * 64 + c0) = __floats2bfloat162_rn(acc[0], acc[1]);
        *reinterpret_cast<__nv_bfloat162*>(w_dst + r1 * 64 + c0) = __floats2bfloat162_rn(acc[2], acc[3]);
    }
}

__global__ void k_gdp_wy_scan(__nv_bfloat16* u_buf, const __nv_bfloat16* w_buf,
                              const __nv_bfloat16* k_norm, const float* g_buf,
                              float* ssm_state, __nv_bfloat16* s_hist,
                              int T, int H, int HV, int n_chunks) {
    int hv = blockIdx.x;
    if (hv >= HV) return;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t4 = lane & 3;
    int h = hv / (HV / H);

    __shared__ float s_S[32 * 68];
    __shared__ __nv_bfloat16 s_Sbf[32 * 72];
    __shared__ __nv_bfloat16 s_Wbf[48 * 72];
    __shared__ __nv_bfloat16 s_Kbf[48 * 72];
    __shared__ __nv_bfloat16 s_DVbf[48 * 40];
    __shared__ float s_g[16];

    float* S_h = ssm_state + static_cast<int64_t>(hv) * 32 * 64;
    for (int i = tid; i < 32 * 64; i += 128) {
        int r = i >> 6;
        int col = i & 63;
        float v = S_h[i];
        s_S[r * 68 + col] = v;
        s_Sbf[r * 72 + col] = __float2bfloat16(v);
    }
    __syncthreads();

    for (int c = 0; c < n_chunks; ++c) {
        int nt = min(16, T - c * 16);
        int nl = nt * 3;
        int64_t ch_idx = static_cast<int64_t>(c) * HV + hv;
        __nv_bfloat16* u_cur = u_buf + ch_idx * (48 * 32);
        const __nv_bfloat16* w_cur = w_buf + ch_idx * (48 * 64);
        const __nv_bfloat16* k_cur = k_norm + (static_cast<int64_t>(c) * H + h) * (48 * 64);
        __nv_bfloat16* sh_dst = s_hist + ch_idx * (32 * 64);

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

        for (int ti = warp; ti < 12; ti += 4) {
            int m0 = (ti >> 2) * 16;
            int n0 = (ti & 3) * 8;
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int k0 = 0; k0 < 64; k0 += 16) {
                int kc = k0 + t4 * 2;
                uint32_t a[4];
                a[0] = *reinterpret_cast<const uint32_t*>(s_Wbf + (m0 + g) * 72 + kc);
                a[1] = *reinterpret_cast<const uint32_t*>(s_Wbf + (m0 + g + 8) * 72 + kc);
                a[2] = *reinterpret_cast<const uint32_t*>(s_Wbf + (m0 + g) * 72 + kc + 8);
                a[3] = *reinterpret_cast<const uint32_t*>(s_Wbf + (m0 + g + 8) * 72 + kc + 8);
                uint32_t b[2];
                b[0] = *reinterpret_cast<const uint32_t*>(s_Sbf + (n0 + g) * 72 + kc);
                b[1] = *reinterpret_cast<const uint32_t*>(s_Sbf + (n0 + g) * 72 + kc + 8);
                d_mma_m16n8k16_bf16(acc, a, b, acc);
            }
            int r0 = m0 + g;
            int r1 = r0 + 8;
            int c0 = n0 + t4 * 2;
            float2 u0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(u_cur + r0 * 32 + c0));
            float2 u1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(u_cur + r1 * 32 + c0));
            float dv00 = u0.x - acc[0], dv01 = u0.y - acc[1];
            float dv10 = u1.x - acc[2], dv11 = u1.y - acc[3];
            *reinterpret_cast<__nv_bfloat162*>(u_cur + r0 * 32 + c0) = __floats2bfloat162_rn(dv00, dv01);
            *reinterpret_cast<__nv_bfloat162*>(u_cur + r1 * 32 + c0) = __floats2bfloat162_rn(dv10, dv11);
            float e0 = (r0 < nl) ? expf(g_last - s_g[r0 / 3]) : 0.0f;
            float e1 = (r1 < nl) ? expf(g_last - s_g[r1 / 3]) : 0.0f;
            *reinterpret_cast<__nv_bfloat162*>(s_DVbf + r0 * 40 + c0) = __floats2bfloat162_rn(dv00 * e0, dv01 * e0);
            *reinterpret_cast<__nv_bfloat162*>(s_DVbf + r1 * 40 + c0) = __floats2bfloat162_rn(dv10 * e1, dv11 * e1);
        }
        __syncthreads();

        for (int ti = warp; ti < 16; ti += 4) {
            int m0 = (ti >> 3) * 16;
            int n0 = (ti & 7) * 8;
            int r0 = m0 + g;
            int r1 = r0 + 8;
            int c0 = n0 + t4 * 2;
            float acc[4];
            acc[0] = s_S[r0 * 68 + c0] * d_last;
            acc[1] = s_S[r0 * 68 + c0 + 1] * d_last;
            acc[2] = s_S[r1 * 68 + c0] * d_last;
            acc[3] = s_S[r1 * 68 + c0 + 1] * d_last;
            #pragma unroll
            for (int k0 = 0; k0 < 48; k0 += 16) {
                int kr = k0 + t4 * 2;
                uint32_t a[4];
                a[0] = d_pack_bf16x2_raw(s_DVbf[kr * 40 + r0], s_DVbf[(kr + 1) * 40 + r0]);
                a[1] = d_pack_bf16x2_raw(s_DVbf[kr * 40 + r1], s_DVbf[(kr + 1) * 40 + r1]);
                a[2] = d_pack_bf16x2_raw(s_DVbf[(kr + 8) * 40 + r0], s_DVbf[(kr + 9) * 40 + r0]);
                a[3] = d_pack_bf16x2_raw(s_DVbf[(kr + 8) * 40 + r1], s_DVbf[(kr + 9) * 40 + r1]);
                uint32_t b[2];
                int kc = n0 + g;
                b[0] = d_pack_bf16x2_raw(s_Kbf[kr * 72 + kc], s_Kbf[(kr + 1) * 72 + kc]);
                b[1] = d_pack_bf16x2_raw(s_Kbf[(kr + 8) * 72 + kc], s_Kbf[(kr + 9) * 72 + kc]);
                d_mma_m16n8k16_bf16(acc, a, b, acc);
            }
            s_S[r0 * 68 + c0] = acc[0];
            s_S[r0 * 68 + c0 + 1] = acc[1];
            s_S[r1 * 68 + c0] = acc[2];
            s_S[r1 * 68 + c0 + 1] = acc[3];
            *reinterpret_cast<__nv_bfloat162*>(s_Sbf + r0 * 72 + c0) = __floats2bfloat162_rn(acc[0], acc[1]);
            *reinterpret_cast<__nv_bfloat162*>(s_Sbf + r1 * 72 + c0) = __floats2bfloat162_rn(acc[2], acc[3]);
        }
        __syncthreads();
    }

    for (int i = tid; i < 32 * 64; i += 128) {
        int r = i >> 6;
        int col = i & 63;
        S_h[i] = s_S[r * 68 + col];
    }
}

__global__ void k_gdp_wy_output(const __nv_bfloat16* conv_out, const __nv_bfloat16* dv_buf,
                                const __nv_bfloat16* k_norm, const __nv_bfloat16* s_hist,
                                const float* g_buf, __nv_bfloat16* out,
                                int T, int H, int HV) {
    int c = blockIdx.x;
    int hv = blockIdx.y;
    if (hv >= HV) return;
    int t0 = c * 16;
    int nt = min(16, T - t0);
    int nl = nt * 3;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t4 = lane & 3;
    int h = hv / (HV / H);
    int vdim = HV * 32;
    int kdim = H * 64;
    int cdim = 3 * vdim + 4 * kdim;
    int64_t ch_idx = static_cast<int64_t>(c) * HV + hv;

    __shared__ __nv_bfloat16 s_Qbf[16 * 72];
    __shared__ __nv_bfloat16 s_Kbf[48 * 72];
    __shared__ __nv_bfloat16 s_Sbf[32 * 72];
    __shared__ __nv_bfloat16 s_DVbf[48 * 40];
    __shared__ __nv_bfloat16 s_Mbf[16 * 56];
    __shared__ float s_g[16];

    if (tid < 16) s_g[tid] = g_buf[ch_idx * 16 + tid];
    const __nv_bfloat16* k_cur = k_norm + (static_cast<int64_t>(c) * H + h) * (48 * 64);
    const __nv_bfloat16* sh_cur = s_hist + ch_idx * (32 * 64);
    const __nv_bfloat16* dv_cur = dv_buf + ch_idx * (48 * 32);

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
    for (int tau = warp; tau < 16; tau += 4) {
        int c0 = lane * 2;
        if (tau < nt) {
            const __nv_bfloat16* row = conv_out + static_cast<int64_t>(t0 + tau) * cdim;
            int64_t qoff = static_cast<int64_t>(3) * vdim + static_cast<int64_t>(3) * kdim + h * 64 + c0;
            float q0 = __bfloat162float(row[qoff]);
            float q1 = __bfloat162float(row[qoff + 1]);
            float qinv = 0.125f * rsqrtf(warp_sum(q0 * q0 + q1 * q1) + 1e-6f);
            *reinterpret_cast<__nv_bfloat162*>(s_Qbf + tau * 72 + c0) = __floats2bfloat162_rn(q0 * qinv, q1 * qinv);
        } else {
            *reinterpret_cast<uint32_t*>(s_Qbf + tau * 72 + c0) = 0u;
        }
    }
    __syncthreads();

    for (int ni = warp; ni < 6; ni += 4) {
        int n0 = ni * 8;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int k0 = 0; k0 < 64; k0 += 16) {
            int kc = k0 + t4 * 2;
            uint32_t a[4];
            a[0] = *reinterpret_cast<const uint32_t*>(s_Qbf + g * 72 + kc);
            a[1] = *reinterpret_cast<const uint32_t*>(s_Qbf + (g + 8) * 72 + kc);
            a[2] = *reinterpret_cast<const uint32_t*>(s_Qbf + g * 72 + kc + 8);
            a[3] = *reinterpret_cast<const uint32_t*>(s_Qbf + (g + 8) * 72 + kc + 8);
            uint32_t b[2];
            b[0] = *reinterpret_cast<const uint32_t*>(s_Kbf + (n0 + g) * 72 + kc);
            b[1] = *reinterpret_cast<const uint32_t*>(s_Kbf + (n0 + g) * 72 + kc + 8);
            d_mma_m16n8k16_bf16(acc, a, b, acc);
        }
        int r0 = g;
        int r1 = g + 8;
        int c0 = n0 + t4 * 2;
        int c1 = c0 + 1;
        float g_r0 = s_g[r0];
        float g_r1 = s_g[r1];
        float g_c0 = s_g[c0 / 3];
        float g_c1 = s_g[c1 / 3];
        float m00 = (r0 < nt && c0 <= r0 * 3 + 2 && c0 < nl) ? (acc[0] * expf(g_r0 - g_c0)) : 0.0f;
        float m01 = (r0 < nt && c1 <= r0 * 3 + 2 && c1 < nl) ? (acc[1] * expf(g_r0 - g_c1)) : 0.0f;
        float m10 = (r1 < nt && c0 <= r1 * 3 + 2 && c0 < nl) ? (acc[2] * expf(g_r1 - g_c0)) : 0.0f;
        float m11 = (r1 < nt && c1 <= r1 * 3 + 2 && c1 < nl) ? (acc[3] * expf(g_r1 - g_c1)) : 0.0f;
        *reinterpret_cast<__nv_bfloat162*>(s_Mbf + r0 * 56 + c0) = __floats2bfloat162_rn(m00, m01);
        *reinterpret_cast<__nv_bfloat162*>(s_Mbf + r1 * 56 + c0) = __floats2bfloat162_rn(m10, m11);
    }
    __syncthreads();

    {
        int n0 = warp * 8;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int k0 = 0; k0 < 64; k0 += 16) {
            int kc = k0 + t4 * 2;
            uint32_t a[4];
            a[0] = *reinterpret_cast<const uint32_t*>(s_Qbf + g * 72 + kc);
            a[1] = *reinterpret_cast<const uint32_t*>(s_Qbf + (g + 8) * 72 + kc);
            a[2] = *reinterpret_cast<const uint32_t*>(s_Qbf + g * 72 + kc + 8);
            a[3] = *reinterpret_cast<const uint32_t*>(s_Qbf + (g + 8) * 72 + kc + 8);
            uint32_t b[2];
            b[0] = *reinterpret_cast<const uint32_t*>(s_Sbf + (n0 + g) * 72 + kc);
            b[1] = *reinterpret_cast<const uint32_t*>(s_Sbf + (n0 + g) * 72 + kc + 8);
            d_mma_m16n8k16_bf16(acc, a, b, acc);
        }
        float er0 = expf(s_g[g]);
        float er1 = expf(s_g[g + 8]);
        acc[0] *= er0;
        acc[1] *= er0;
        acc[2] *= er1;
        acc[3] *= er1;
        #pragma unroll
        for (int k0 = 0; k0 < 48; k0 += 16) {
            int kc = k0 + t4 * 2;
            uint32_t a[4];
            a[0] = *reinterpret_cast<const uint32_t*>(s_Mbf + g * 56 + kc);
            a[1] = *reinterpret_cast<const uint32_t*>(s_Mbf + (g + 8) * 56 + kc);
            a[2] = *reinterpret_cast<const uint32_t*>(s_Mbf + g * 56 + kc + 8);
            a[3] = *reinterpret_cast<const uint32_t*>(s_Mbf + (g + 8) * 56 + kc + 8);
            uint32_t b[2];
            int dc = n0 + g;
            b[0] = d_pack_bf16x2_raw(s_DVbf[kc * 40 + dc], s_DVbf[(kc + 1) * 40 + dc]);
            b[1] = d_pack_bf16x2_raw(s_DVbf[(kc + 8) * 40 + dc], s_DVbf[(kc + 9) * 40 + dc]);
            d_mma_m16n8k16_bf16(acc, a, b, acc);
        }
        int c0 = n0 + t4 * 2;
        if (g < nt) {
            __nv_bfloat16* dst0 = out + static_cast<int64_t>(t0 + g) * vdim + hv * 32 + c0;
            *reinterpret_cast<__nv_bfloat162*>(dst0) = __floats2bfloat162_rn(acc[0], acc[1]);
        }
        if (g + 8 < nt) {
            __nv_bfloat16* dst1 = out + static_cast<int64_t>(t0 + g + 8) * vdim + hv * 32 + c0;
            *reinterpret_cast<__nv_bfloat162*>(dst1) = __floats2bfloat162_rn(acc[2], acc[3]);
        }
    }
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
    int t_base = blockIdx.y * 64;
    if (qh >= n_q_heads || t_base >= T) return;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t4 = lane & 3;
    int kv_h = qh / (n_q_heads / n_kv_heads);
    int kv_dim = n_kv_heads * 128;
    int q_dim = n_q_heads * 128;
    int nt = min(64, T - t_base);
    int k_end = start_pos + t_base + nt;

    int t0 = t_base + warp * 16;
    int r0 = t0 + g;
    int r1 = r0 + 8;
    bool v0 = (r0 < T);
    bool v1 = (r1 < T);
    int qp0 = start_pos + r0;
    int qp1 = start_pos + r1;

    uint32_t q_frag[8][4];
    const __nv_bfloat16* qr0 = v0 ? (q_in + static_cast<int64_t>(r0) * q_dim + qh * 128) : nullptr;
    const __nv_bfloat16* qr1 = v1 ? (q_in + static_cast<int64_t>(r1) * q_dim + qh * 128) : nullptr;
    #pragma unroll
    for (int ki = 0; ki < 8; ++ki) {
        int c = ki * 16 + t4 * 2;
        q_frag[ki][0] = v0 ? *reinterpret_cast<const uint32_t*>(qr0 + c) : 0u;
        q_frag[ki][1] = v1 ? *reinterpret_cast<const uint32_t*>(qr1 + c) : 0u;
        q_frag[ki][2] = v0 ? *reinterpret_cast<const uint32_t*>(qr0 + c + 8) : 0u;
        q_frag[ki][3] = v1 ? *reinterpret_cast<const uint32_t*>(qr1 + c + 8) : 0u;
    }

    float o_acc[16][4];
    #pragma unroll
    for (int di = 0; di < 16; ++di) {
        o_acc[di][0] = 0.0f; o_acc[di][1] = 0.0f; o_acc[di][2] = 0.0f; o_acc[di][3] = 0.0f;
    }
    float m0 = -INFINITY, m1 = -INFINITY;
    float l0 = 0.0f, l1 = 0.0f;

    __shared__ __nv_bfloat16 sK[32 * 136];
    __shared__ __nv_bfloat16 sV[32 * 136];

    int warp_max_qp = start_pos + min(t0 + 15, T - 1);

    for (int kp0 = 0; kp0 < k_end; kp0 += 32) {
        int n_kv = min(32, k_end - kp0);
        #pragma unroll
        for (int i = tid; i < 32 * 16; i += 128) {
            int r = i >> 4;
            int c8 = (i & 15) * 8;
            if (r < n_kv) {
                int kp = kp0 + r;
                int phys = (block_table[kp >> 6] << 6) | (kp & 63);
                int64_t off = static_cast<int64_t>(phys) * kv_dim + kv_h * 128 + c8;
                *reinterpret_cast<uint4*>(sK + r * 136 + c8) = *reinterpret_cast<const uint4*>(k_cache + off);
                *reinterpret_cast<uint4*>(sV + r * 136 + c8) = *reinterpret_cast<const uint4*>(v_cache + off);
            } else {
                *reinterpret_cast<uint4*>(sK + r * 136 + c8) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(sV + r * 136 + c8) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        if (t0 < T && warp_max_qp >= kp0) {
            float s_acc[4][4];
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                s_acc[ni][0] = 0.0f; s_acc[ni][1] = 0.0f; s_acc[ni][2] = 0.0f; s_acc[ni][3] = 0.0f;
            }
            #pragma unroll
            for (int ki = 0; ki < 8; ++ki) {
                int kc = ki * 16 + t4 * 2;
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    int kr = ni * 8 + g;
                    uint32_t kb[2];
                    kb[0] = *reinterpret_cast<const uint32_t*>(sK + kr * 136 + kc);
                    kb[1] = *reinterpret_cast<const uint32_t*>(sK + kr * 136 + kc + 8);
                    d_mma_m16n8k16_bf16(s_acc[ni], q_frag[ki], kb, s_acc[ni]);
                }
            }

            float rm0 = -INFINITY, rm1 = -INFINITY;
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int c0 = ni * 8 + t4 * 2;
                int c1 = c0 + 1;
                s_acc[ni][0] = (v0 && c0 < n_kv && kp0 + c0 <= qp0) ? (s_acc[ni][0] * scale) : -INFINITY;
                s_acc[ni][1] = (v0 && c1 < n_kv && kp0 + c1 <= qp0) ? (s_acc[ni][1] * scale) : -INFINITY;
                s_acc[ni][2] = (v1 && c0 < n_kv && kp0 + c0 <= qp1) ? (s_acc[ni][2] * scale) : -INFINITY;
                s_acc[ni][3] = (v1 && c1 < n_kv && kp0 + c1 <= qp1) ? (s_acc[ni][3] * scale) : -INFINITY;
                rm0 = fmaxf(rm0, fmaxf(s_acc[ni][0], s_acc[ni][1]));
                rm1 = fmaxf(rm1, fmaxf(s_acc[ni][2], s_acc[ni][3]));
            }
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 1));
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 2));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 1));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 2));

            float m0_new = fmaxf(m0, rm0);
            float m1_new = fmaxf(m1, rm1);
            float exp_old0 = (m0 == -INFINITY || m0_new == -INFINITY) ? 0.0f : expf(m0 - m0_new);
            float exp_old1 = (m1 == -INFINITY || m1_new == -INFINITY) ? 0.0f : expf(m1 - m1_new);
            #pragma unroll
            for (int di = 0; di < 16; ++di) {
                o_acc[di][0] *= exp_old0;
                o_acc[di][1] *= exp_old0;
                o_acc[di][2] *= exp_old1;
                o_acc[di][3] *= exp_old1;
            }

            float ls0 = 0.0f, ls1 = 0.0f;
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                s_acc[ni][0] = (s_acc[ni][0] == -INFINITY) ? 0.0f : expf(s_acc[ni][0] - m0_new);
                s_acc[ni][1] = (s_acc[ni][1] == -INFINITY) ? 0.0f : expf(s_acc[ni][1] - m0_new);
                s_acc[ni][2] = (s_acc[ni][2] == -INFINITY) ? 0.0f : expf(s_acc[ni][2] - m1_new);
                s_acc[ni][3] = (s_acc[ni][3] == -INFINITY) ? 0.0f : expf(s_acc[ni][3] - m1_new);
                ls0 += s_acc[ni][0] + s_acc[ni][1];
                ls1 += s_acc[ni][2] + s_acc[ni][3];
            }
            ls0 += __shfl_xor_sync(0xFFFFFFFFu, ls0, 1);
            ls0 += __shfl_xor_sync(0xFFFFFFFFu, ls0, 2);
            ls1 += __shfl_xor_sync(0xFFFFFFFFu, ls1, 1);
            ls1 += __shfl_xor_sync(0xFFFFFFFFu, ls1, 2);
            l0 = l0 * exp_old0 + ls0;
            l1 = l1 * exp_old1 + ls1;
            m0 = m0_new;
            m1 = m1_new;

            uint32_t p_frag[2][4];
            p_frag[0][0] = d_pack_bf16x2_f32(s_acc[0][0], s_acc[0][1]);
            p_frag[0][1] = d_pack_bf16x2_f32(s_acc[0][2], s_acc[0][3]);
            p_frag[0][2] = d_pack_bf16x2_f32(s_acc[1][0], s_acc[1][1]);
            p_frag[0][3] = d_pack_bf16x2_f32(s_acc[1][2], s_acc[1][3]);
            p_frag[1][0] = d_pack_bf16x2_f32(s_acc[2][0], s_acc[2][1]);
            p_frag[1][1] = d_pack_bf16x2_f32(s_acc[2][2], s_acc[2][3]);
            p_frag[1][2] = d_pack_bf16x2_f32(s_acc[3][0], s_acc[3][1]);
            p_frag[1][3] = d_pack_bf16x2_f32(s_acc[3][2], s_acc[3][3]);

            #pragma unroll
            for (int di = 0; di < 16; ++di) {
                int dc = di * 8 + g;
                #pragma unroll
                for (int ki = 0; ki < 2; ++ki) {
                    int vr0 = ki * 16 + t4 * 2;
                    uint32_t vb[2];
                    vb[0] = d_pack_bf16x2_raw(sV[vr0 * 136 + dc], sV[(vr0 + 1) * 136 + dc]);
                    vb[1] = d_pack_bf16x2_raw(sV[(vr0 + 8) * 136 + dc], sV[(vr0 + 9) * 136 + dc]);
                    d_mma_m16n8k16_bf16(o_acc[di], p_frag[ki], vb, o_acc[di]);
                }
            }
        }
        __syncthreads();
    }

    float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    if (v0) {
        __nv_bfloat16* dst0 = out + static_cast<int64_t>(r0) * q_dim + qh * 128;
        #pragma unroll
        for (int di = 0; di < 16; ++di) {
            *reinterpret_cast<__nv_bfloat162*>(dst0 + di * 8 + t4 * 2) =
                __floats2bfloat162_rn(o_acc[di][0] * inv_l0, o_acc[di][1] * inv_l0);
        }
    }
    if (v1) {
        __nv_bfloat16* dst1 = out + static_cast<int64_t>(r1) * q_dim + qh * 128;
        #pragma unroll
        for (int di = 0; di < 16; ++di) {
            *reinterpret_cast<__nv_bfloat162*>(dst1 + di * 8 + t4 * 2) =
                __floats2bfloat162_rn(o_acc[di][2] * inv_l1, o_acc[di][3] * inv_l1);
        }
    }
}

__global__ void k_gqa_attn_prefill_tiled_fp8(const __nv_bfloat16* q_in, const uint8_t* k_cache, const uint8_t* v_cache,
                                             const float* k_scale, const float* v_scale,
                                             __nv_bfloat16* out, const int32_t* block_table,
                                             int T, int n_q_heads, int n_kv_heads, int start_pos, float scale) {
    int qh = blockIdx.x;
    int t_base = blockIdx.y * 64;
    if (qh >= n_q_heads || t_base >= T) return;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t4 = lane & 3;
    int kv_h = qh / (n_q_heads / n_kv_heads);
    int q_dim = n_q_heads * 128;
    int nt = min(64, T - t_base);
    int k_end = start_pos + t_base + nt;

    int t0 = t_base + warp * 16;
    int r0 = t0 + g;
    int r1 = r0 + 8;
    bool v0 = (r0 < T);
    bool v1 = (r1 < T);
    int qp0 = start_pos + r0;
    int qp1 = start_pos + r1;

    uint32_t q_frag[8][4];
    const __nv_bfloat16* qr0 = v0 ? (q_in + static_cast<int64_t>(r0) * q_dim + qh * 128) : nullptr;
    const __nv_bfloat16* qr1 = v1 ? (q_in + static_cast<int64_t>(r1) * q_dim + qh * 128) : nullptr;
    #pragma unroll
    for (int ki = 0; ki < 8; ++ki) {
        int c = ki * 16 + t4 * 2;
        q_frag[ki][0] = v0 ? *reinterpret_cast<const uint32_t*>(qr0 + c) : 0u;
        q_frag[ki][1] = v1 ? *reinterpret_cast<const uint32_t*>(qr1 + c) : 0u;
        q_frag[ki][2] = v0 ? *reinterpret_cast<const uint32_t*>(qr0 + c + 8) : 0u;
        q_frag[ki][3] = v1 ? *reinterpret_cast<const uint32_t*>(qr1 + c + 8) : 0u;
    }

    float o_acc[16][4];
    #pragma unroll
    for (int di = 0; di < 16; ++di) {
        o_acc[di][0] = 0.0f; o_acc[di][1] = 0.0f; o_acc[di][2] = 0.0f; o_acc[di][3] = 0.0f;
    }
    float m0 = -INFINITY, m1 = -INFINITY;
    float l0 = 0.0f, l1 = 0.0f;

    __shared__ __nv_bfloat16 sK[32 * 136];
    __shared__ __nv_bfloat16 sV[32 * 136];
    __shared__ float s_ks[32];
    __shared__ float s_vs[32];

    int warp_max_qp = start_pos + min(t0 + 15, T - 1);

    for (int kp0 = 0; kp0 < k_end; kp0 += 32) {
        int n_kv = min(32, k_end - kp0);
        if (tid < 32) {
            if (tid < n_kv) {
                int kp = kp0 + tid;
                int phys = (block_table[kp >> 6] << 6) | (kp & 63);
                int64_t sc_idx = static_cast<int64_t>(phys) * n_kv_heads + kv_h;
                s_ks[tid] = k_scale[sc_idx] * scale;
                s_vs[tid] = v_scale[sc_idx];
            } else {
                s_ks[tid] = 0.0f;
                s_vs[tid] = 0.0f;
            }
        }
        __syncthreads();

        #pragma unroll
        for (int i = tid; i < 32 * 8; i += 128) {
            int r = i >> 3;
            int c16 = (i & 7) * 16;
            if (r < n_kv) {
                int kp = kp0 + r;
                int phys = (block_table[kp >> 6] << 6) | (kp & 63);
                int64_t sc_idx = static_cast<int64_t>(phys) * n_kv_heads + kv_h;
                uint4 raw_k = *reinterpret_cast<const uint4*>(k_cache + sc_idx * 128 + c16);
                uint4 raw_v = *reinterpret_cast<const uint4*>(v_cache + sc_idx * 128 + c16);
                float vs = s_vs[r];
                uint32_t ks4[4] = {raw_k.x, raw_k.y, raw_k.z, raw_k.w};
                uint32_t vs4[4] = {raw_v.x, raw_v.y, raw_v.z, raw_v.w};
                __nv_bfloat162* kdst = reinterpret_cast<__nv_bfloat162*>(sK + r * 136 + c16);
                __nv_bfloat162* vdst = reinterpret_cast<__nv_bfloat162*>(sV + r * 136 + c16);
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    float2 kf0 = d_fp8x2_e4m3(static_cast<uint16_t>(ks4[q] & 0xFFFFu));
                    float2 kf1 = d_fp8x2_e4m3(static_cast<uint16_t>(ks4[q] >> 16u));
                    kdst[q * 2 + 0] = __floats2bfloat162_rn(kf0.x, kf0.y);
                    kdst[q * 2 + 1] = __floats2bfloat162_rn(kf1.x, kf1.y);
                    float2 vf0 = d_fp8x2_e4m3(static_cast<uint16_t>(vs4[q] & 0xFFFFu));
                    float2 vf1 = d_fp8x2_e4m3(static_cast<uint16_t>(vs4[q] >> 16u));
                    vdst[q * 2 + 0] = __floats2bfloat162_rn(vf0.x * vs, vf0.y * vs);
                    vdst[q * 2 + 1] = __floats2bfloat162_rn(vf1.x * vs, vf1.y * vs);
                }
            } else {
                uint4* kdst = reinterpret_cast<uint4*>(sK + r * 136 + c16);
                uint4* vdst = reinterpret_cast<uint4*>(sV + r * 136 + c16);
                kdst[0] = make_uint4(0u, 0u, 0u, 0u);
                kdst[1] = make_uint4(0u, 0u, 0u, 0u);
                vdst[0] = make_uint4(0u, 0u, 0u, 0u);
                vdst[1] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        if (t0 < T && warp_max_qp >= kp0) {
            float s_acc[4][4];
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                s_acc[ni][0] = 0.0f; s_acc[ni][1] = 0.0f; s_acc[ni][2] = 0.0f; s_acc[ni][3] = 0.0f;
            }
            #pragma unroll
            for (int ki = 0; ki < 8; ++ki) {
                int kc = ki * 16 + t4 * 2;
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    int kr = ni * 8 + g;
                    uint32_t kb[2];
                    kb[0] = *reinterpret_cast<const uint32_t*>(sK + kr * 136 + kc);
                    kb[1] = *reinterpret_cast<const uint32_t*>(sK + kr * 136 + kc + 8);
                    d_mma_m16n8k16_bf16(s_acc[ni], q_frag[ki], kb, s_acc[ni]);
                }
            }

            float rm0 = -INFINITY, rm1 = -INFINITY;
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int c0 = ni * 8 + t4 * 2;
                int c1 = c0 + 1;
                float ks0 = s_ks[c0];
                float ks1 = s_ks[c1];
                s_acc[ni][0] = (v0 && c0 < n_kv && kp0 + c0 <= qp0) ? (s_acc[ni][0] * ks0) : -INFINITY;
                s_acc[ni][1] = (v0 && c1 < n_kv && kp0 + c1 <= qp0) ? (s_acc[ni][1] * ks1) : -INFINITY;
                s_acc[ni][2] = (v1 && c0 < n_kv && kp0 + c0 <= qp1) ? (s_acc[ni][2] * ks0) : -INFINITY;
                s_acc[ni][3] = (v1 && c1 < n_kv && kp0 + c1 <= qp1) ? (s_acc[ni][3] * ks1) : -INFINITY;
                rm0 = fmaxf(rm0, fmaxf(s_acc[ni][0], s_acc[ni][1]));
                rm1 = fmaxf(rm1, fmaxf(s_acc[ni][2], s_acc[ni][3]));
            }
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 1));
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 2));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 1));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 2));

            float m0_new = fmaxf(m0, rm0);
            float m1_new = fmaxf(m1, rm1);
            float exp_old0 = (m0 == -INFINITY || m0_new == -INFINITY) ? 0.0f : expf(m0 - m0_new);
            float exp_old1 = (m1 == -INFINITY || m1_new == -INFINITY) ? 0.0f : expf(m1 - m1_new);
            #pragma unroll
            for (int di = 0; di < 16; ++di) {
                o_acc[di][0] *= exp_old0;
                o_acc[di][1] *= exp_old0;
                o_acc[di][2] *= exp_old1;
                o_acc[di][3] *= exp_old1;
            }

            float ls0 = 0.0f, ls1 = 0.0f;
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                s_acc[ni][0] = (s_acc[ni][0] == -INFINITY) ? 0.0f : expf(s_acc[ni][0] - m0_new);
                s_acc[ni][1] = (s_acc[ni][1] == -INFINITY) ? 0.0f : expf(s_acc[ni][1] - m0_new);
                s_acc[ni][2] = (s_acc[ni][2] == -INFINITY) ? 0.0f : expf(s_acc[ni][2] - m1_new);
                s_acc[ni][3] = (s_acc[ni][3] == -INFINITY) ? 0.0f : expf(s_acc[ni][3] - m1_new);
                ls0 += s_acc[ni][0] + s_acc[ni][1];
                ls1 += s_acc[ni][2] + s_acc[ni][3];
            }
            ls0 += __shfl_xor_sync(0xFFFFFFFFu, ls0, 1);
            ls0 += __shfl_xor_sync(0xFFFFFFFFu, ls0, 2);
            ls1 += __shfl_xor_sync(0xFFFFFFFFu, ls1, 1);
            ls1 += __shfl_xor_sync(0xFFFFFFFFu, ls1, 2);
            l0 = l0 * exp_old0 + ls0;
            l1 = l1 * exp_old1 + ls1;
            m0 = m0_new;
            m1 = m1_new;

            uint32_t p_frag[2][4];
            p_frag[0][0] = d_pack_bf16x2_f32(s_acc[0][0], s_acc[0][1]);
            p_frag[0][1] = d_pack_bf16x2_f32(s_acc[0][2], s_acc[0][3]);
            p_frag[0][2] = d_pack_bf16x2_f32(s_acc[1][0], s_acc[1][1]);
            p_frag[0][3] = d_pack_bf16x2_f32(s_acc[1][2], s_acc[1][3]);
            p_frag[1][0] = d_pack_bf16x2_f32(s_acc[2][0], s_acc[2][1]);
            p_frag[1][1] = d_pack_bf16x2_f32(s_acc[2][2], s_acc[2][3]);
            p_frag[1][2] = d_pack_bf16x2_f32(s_acc[3][0], s_acc[3][1]);
            p_frag[1][3] = d_pack_bf16x2_f32(s_acc[3][2], s_acc[3][3]);

            #pragma unroll
            for (int di = 0; di < 16; ++di) {
                int dc = di * 8 + g;
                #pragma unroll
                for (int ki = 0; ki < 2; ++ki) {
                    int vr0 = ki * 16 + t4 * 2;
                    uint32_t vb[2];
                    vb[0] = d_pack_bf16x2_raw(sV[vr0 * 136 + dc], sV[(vr0 + 1) * 136 + dc]);
                    vb[1] = d_pack_bf16x2_raw(sV[(vr0 + 8) * 136 + dc], sV[(vr0 + 9) * 136 + dc]);
                    d_mma_m16n8k16_bf16(o_acc[di], p_frag[ki], vb, o_acc[di]);
                }
            }
        }
        __syncthreads();
    }

    float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    if (v0) {
        __nv_bfloat16* dst0 = out + static_cast<int64_t>(r0) * q_dim + qh * 128;
        #pragma unroll
        for (int di = 0; di < 16; ++di) {
            *reinterpret_cast<__nv_bfloat162*>(dst0 + di * 8 + t4 * 2) =
                __floats2bfloat162_rn(o_acc[di][0] * inv_l0, o_acc[di][1] * inv_l0);
        }
    }
    if (v1) {
        __nv_bfloat16* dst1 = out + static_cast<int64_t>(r1) * q_dim + qh * 128;
        #pragma unroll
        for (int di = 0; di < 16; ++di) {
            *reinterpret_cast<__nv_bfloat162*>(dst1 + di * 8 + t4 * 2) =
                __floats2bfloat162_rn(o_acc[di][2] * inv_l1, o_acc[di][3] * inv_l1);
        }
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

void swizzle_block_scales(const uint8_t* src, uint8_t* dst, int N, int K_s, cudaStream_t s) {
    if (N <= 0 || K_s <= 0) return;
    int64_t total = static_cast<int64_t>(N) * K_s;
    k_swizzle_block_scales<<<static_cast<int>((total + 255) / 256), 256, 0, s>>>(src, dst, N, K_s);
}

void quant_bf16_to_nvfp4_swiz(const __nv_bfloat16* x, uint8_t* out_fp4, uint8_t* out_sc_swiz,
                              int M, int M_pad, int M_s_pad, int K, cudaStream_t s) {
    int K_s = K >> 4;
    k_quant_bf16_to_nvfp4_swiz<<<dim3((K_s + 127) / 128, M_s_pad), 128, 0, s>>>(
        x, out_fp4, out_sc_swiz, M, M_pad, M_s_pad, K);
}

void quant_bf16_to_mxfp8_swiz(const __nv_bfloat16* x, uint8_t* out_fp8, uint8_t* out_sc_swiz,
                              int M, int M_pad, int M_s_pad, int K, cudaStream_t s) {
    int total_threads = (K >> 5) * 4;
    if (total_threads <= 512 && (total_threads & 31) == 0) {
        k_quant_bf16_to_mxfp8_swiz<<<dim3(M_s_pad, 1), total_threads, 0, s>>>(
            x, out_fp8, out_sc_swiz, M, M_pad, M_s_pad, K);
    } else {
        k_quant_bf16_to_mxfp8_swiz<<<dim3(M_s_pad, (total_threads + 255) / 256), 256, 0, s>>>(
            x, out_fp8, out_sc_swiz, M, M_pad, M_s_pad, K);
    }
}

void linear_epilogue_bf16(const __nv_bfloat16* src, const __nv_bfloat16* bias, const __nv_bfloat16* gate,
                          __nv_bfloat16* y_bf, float* y_f32, int T, int N, int out_stride, int out_col_off,
                          bool apply_relu2, bool out_fp32, bool add_residual, cudaStream_t s) {
    int st = (out_stride > 0) ? out_stride : N;
    if (!out_fp32 && (N & 7) == 0 && (st & 7) == 0 && (out_col_off & 7) == 0) {
        int n8 = N >> 3;
        k_linear_epilogue_bf16_vec8<<<dim3((n8 + 255) / 256, T), 256, 0, s>>>(
            src, bias, gate, y_bf, T, N, st, out_col_off,
            apply_relu2 ? 1 : 0, add_residual ? 1 : 0);
        return;
    }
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
    if (T >= 16 && conv_ckpt == nullptr) {
        k_gdp_conv1d_silu_parallel<<<dim3((C + 255) / 256, (T + 15) / 16), 256, 0, s>>>(
            x_in, w_conv, conv_state, x_out, T, C, K);
        k_gdp_conv1d_update_state<<<(C + 255) / 256, 256, 0, s>>>(x_in, conv_state, T, C, K);
    } else {
        k_gdp_conv1d_silu<<<(C + 255) / 256, 256, 0, s>>>(x_in, w_conv, conv_state, x_out, conv_ckpt, T, C, K);
    }
}

void gdp_recurrence(const __nv_bfloat16* conv_out, const __nv_bfloat16* b_in, const __nv_bfloat16* a_in,
                    const float* A_log, const float* dt_bias, float* ssm_state, __nv_bfloat16* out, float* ssm_ckpt,
                    int T, int M, int H, int HV, int K, int V, cudaStream_t s,
                    const GdpWyScratch* wy) {
    int n_chunks = (T + 15) / 16;
    if (T >= 32 && ssm_ckpt == nullptr && M == 3 && K == 64 && V == 32 &&
        wy != nullptr && wy->u_buf != nullptr && n_chunks <= wy->max_chunks) {
        k_gdp_wy_prepare<<<dim3(n_chunks, HV), 128, 0, s>>>(
            conv_out, b_in, a_in, A_log, dt_bias,
            wy->u_buf, wy->w_buf, wy->k_norm, wy->g_buf, T, H, HV);
        k_gdp_wy_scan<<<HV, 128, 0, s>>>(
            wy->u_buf, wy->w_buf, wy->k_norm, wy->g_buf,
            ssm_state, wy->s_hist, T, H, HV, n_chunks);
        k_gdp_wy_output<<<dim3(n_chunks, HV), 128, 0, s>>>(
            conv_out, wy->u_buf, wy->k_norm, wy->s_hist, wy->g_buf, out, T, H, HV);
    } else {
        k_gdp_recurrence<<<HV, 256, 0, s>>>(conv_out, b_in, a_in, A_log, dt_bias, ssm_state, out, ssm_ckpt, T, M, H, HV, K, V);
    }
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
        k_gqa_attn_prefill_tiled<<<dim3(n_q_heads, (T + 63) / 64), 128, 0, s>>>(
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
        k_gqa_attn_prefill_tiled_fp8<<<dim3(n_q_heads, (T + 63) / 64), 128, 0, s>>>(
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
