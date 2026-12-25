#pragma once
#include "cuda/quant_skeleton.cuh"
#include "models/hy4_flash/cuda/limits.hpp"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <math_constants.h>
#include <type_traits>

namespace ink {
namespace hy4_cuda {

/** Largest token-row count accepted by the weight-sharing batch kernels. */
inline constexpr int kHy4MaxShareRows = 16;

/** Calls `f(std::integral_constant<int, T>{})` for a runtime `kT <= T <= kHy4MaxShareRows`. */
template <int kT = 2, typename F>
inline void hy4_dispatch_rows(int T, F&& f) {
    if constexpr (kT <= kHy4MaxShareRows) {
        if (T == kT) f(std::integral_constant<int, kT>{});
        else hy4_dispatch_rows<kT + 1>(T, f);
    }
}

/** Fixed-point (2^-32) latent accumulator cell; integer sums do not depend on the order concurrent warps add in. */
using Hy4LatFixed = long long;

__device__ __forceinline__ void hy4_lat_add(Hy4LatFixed* cell, float v) {
    atomicAdd(
        reinterpret_cast<unsigned long long*>(cell),
        static_cast<unsigned long long>(llrintf(v * 4294967296.0f)));
}

__device__ __forceinline__ float hy4_lat_to_f32(Hy4LatFixed v) {
    return static_cast<float>(v) * (1.0f / 4294967296.0f);
}

/** Maps token row `t` to its absolute position and per-slot cache; rows are one contiguous sequence when `d_row_slot` is null. */
struct Hy4RowMap {
    int start_pos = 0;
    const int32_t* d_pos = nullptr;
    const int32_t* d_row_slot = nullptr;

    __device__ __forceinline__ int pos(int t) const {
        if (d_row_slot != nullptr) return d_pos[t];
        return (d_pos != nullptr ? d_pos[0] : start_pos) + t;
    }
    template <typename P>
    __device__ __forceinline__ P* cache(P* single, P* const* by_slot, int t) const {
        return (d_row_slot != nullptr) ? by_slot[d_row_slot[t]] : single;
    }
};

/**
 * Rotary positions per row, `[T, 3]` in time, height, width order. They are separate from the token index that
 * addresses the KV cache. A null `d_thw` rotates by the token index, which is the text-only path. The interleaved
 * sections give rotary pair `i` the axis `i % 3` while that axis has pairs left, and time otherwise.
 */
struct Hy4RopeRows {
    const int32_t* d_thw = nullptr;
    int height_pairs = 10;
    int width_pairs = 10;

    __device__ __forceinline__ float pos(int t, int pair, float token_pos) const {
        if (d_thw == nullptr) return token_pos;
        const int axis = pair % 3;
        const int pairs = axis == 1 ? height_pairs : width_pairs;
        const int used = (axis != 0 && pair / 3 < pairs) ? axis : 0;
        return static_cast<float>(d_thw[static_cast<size_t>(t) * 3 + used]);
    }
};

/** Embeds token ids from BF16 table `[V, H]` and replicates across `hc` residual streams `[T, hc, H]`. */
__global__ void hy4_embed_ihc_kernel(
    const int32_t* __restrict__ tokens,
    const __nv_bfloat16* __restrict__ embed_w,
    __nv_bfloat16* __restrict__ hc_res,
    int T,
    int hc,
    int H,
    int vocab_size) {
    const int t = blockIdx.y;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T || d >= H) return;
    int tok = tokens[t];
    if (tok < 0 || tok >= vocab_size) tok = 0;
    const __nv_bfloat16 v = embed_w[static_cast<size_t>(tok) * H + d];
    for (int c = 0; c < hc; ++c) {
        hc_res[(static_cast<size_t>(t) * hc + c) * H + d] = v;
    }
}

/** RMSNorm over rows `[T, H]` with BF16 weight `w` and epsilon `eps`. */
__global__ void hy4_rmsnorm_bf16_kernel(
    const __nv_bfloat16* x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* y,
    int T,
    int H,
    float eps) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const __nv_bfloat16* rx = x + static_cast<size_t>(t) * H;
    __nv_bfloat16* ry = y + static_cast<size_t>(t) * H;
    float sum_sq = 0.0f;
    for (int d = threadIdx.x; d < H; d += blockDim.x) {
        const float v = __bfloat162float(rx[d]);
        sum_sq += v * v;
    }
    for (int mask = 16; mask > 0; mask >>= 1) {
        sum_sq += __shfl_xor_sync(0xFFFFFFFFu, sum_sq, mask);
    }
    __shared__ float warp_sums[32];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) warp_sums[warp] = sum_sq;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        const int nwarps = (blockDim.x + 31) >> 5;
        for (int i = 0; i < nwarps; ++i) tot += warp_sums[i];
        warp_sums[0] = rsqrtf(tot / static_cast<float>(H) + eps);
    }
    __syncthreads();
    const float inv = warp_sums[0];
    for (int d = threadIdx.x; d < H; d += blockDim.x) {
        ry[d] = __float2bfloat16(__bfloat162float(rx[d]) * inv * __bfloat162float(w[d]));
    }
}

/** Multi-block 4-warp vectorized `T<=16` iHC pre-reduction accumulating `sq` and `dots[0..7]` into `d_partial`. */
__global__ void hy4_ihc_pre_reduce_t1_kernel(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ hc_fn,
    float* __restrict__ d_partial,
    int hc,
    int H) {
    const int flat = hc * H;
    const int t = blockIdx.y;
    x += static_cast<size_t>(t) * flat;
    d_partial += static_cast<size_t>(t) * gridDim.x * 16u;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int i8 = (blockIdx.x * 32 + lane) * 8;
    float sq = 0.0f;
    float d0 = 0.0f;
    float d1 = 0.0f;
    const int m0 = warp * 2;
    const int m1 = m0 + 1;

    if (i8 < flat) {
        const float4 xv4 = *reinterpret_cast<const float4*>(x + i8);
        const __nv_bfloat162* xp2 = reinterpret_cast<const __nv_bfloat162*>(&xv4);
        float xf[8];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 f2 = __bfloat1622float2(xp2[k]);
            xf[2 * k] = f2.x;
            xf[2 * k + 1] = f2.y;
            if (warp == 0) {
                sq = fmaf(f2.x, f2.x, fmaf(f2.y, f2.y, sq));
            }
        }
        const float* fn0 = hc_fn + static_cast<size_t>(m0) * flat + i8;
        const float4 a0 = *reinterpret_cast<const float4*>(fn0);
        const float4 a1 = *reinterpret_cast<const float4*>(fn0 + 4);
        d0 = fmaf(xf[0], a0.x, fmaf(xf[1], a0.y, fmaf(xf[2], a0.z, xf[3] * a0.w)));
        d0 = fmaf(xf[4], a1.x, fmaf(xf[5], a1.y, fmaf(xf[6], a1.z, fmaf(xf[7], a1.w, d0))));

        const float* fn1 = hc_fn + static_cast<size_t>(m1) * flat + i8;
        const float4 b0 = *reinterpret_cast<const float4*>(fn1);
        const float4 b1 = *reinterpret_cast<const float4*>(fn1 + 4);
        d1 = fmaf(xf[0], b0.x, fmaf(xf[1], b0.y, fmaf(xf[2], b0.z, xf[3] * b0.w)));
        d1 = fmaf(xf[4], b1.x, fmaf(xf[5], b1.y, fmaf(xf[6], b1.z, fmaf(xf[7], b1.w, d1))));
    }
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        if (warp == 0) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, mask);
        d0 += __shfl_xor_sync(0xFFFFFFFFu, d0, mask);
        d1 += __shfl_xor_sync(0xFFFFFFFFu, d1, mask);
    }
    if (lane == 0) {
        float* dst = d_partial + static_cast<size_t>(blockIdx.x) * 16u;
        if (warp == 0) dst[0] = sq;
        dst[1 + m0] = d0;
        dst[1 + m1] = d1;
    }
}

/** Zero-spill register-resident `T<=16` RMSNorm + iHC post residual update (`blockDim = H/8`, 1 `float4` per thread). */
__global__ void hy4_rmsnorm_ihc_post_t1_kernel(
    const __nv_bfloat16* __restrict__ sub_out,
    const __nv_bfloat16* __restrict__ norm_w,
    const float* __restrict__ post,
    __nv_bfloat16* __restrict__ residual,
    int hc,
    int H,
    float eps) {
    const int t = blockIdx.x;
    sub_out += static_cast<size_t>(t) * H;
    post += static_cast<size_t>(t) * hc;
    residual += static_cast<size_t>(t) * hc * H;
    const int d8 = threadIdx.x * 8;
    float s_reg[8];
    float sq = 0.0f;
    if (d8 < H) {
        const float4 v4 = *reinterpret_cast<const float4*>(sub_out + d8);
        const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&v4);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 f2 = __bfloat1622float2(p2[k]);
            s_reg[2 * k] = f2.x;
            s_reg[2 * k + 1] = f2.y;
            sq = fmaf(f2.x, f2.x, fmaf(f2.y, f2.y, sq));
        }
    }
    float inv = 1.0f;
    if (norm_w != nullptr) {
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, mask);
        __shared__ float s_sq[32];
        const int lane = threadIdx.x & 31;
        const int warp = threadIdx.x >> 5;
        if (lane == 0) s_sq[warp] = sq;
        __syncthreads();
        if (threadIdx.x == 0) {
            float tot = 0.0f;
            const int nw = (blockDim.x + 31) >> 5;
            for (int w = 0; w < nw; ++w) tot += s_sq[w];
            s_sq[0] = rsqrtf(tot / static_cast<float>(H) + eps);
        }
        __syncthreads();
        inv = s_sq[0];
    }
    if (d8 >= H) return;
    if (norm_w != nullptr) {
        const float4 nw4 = *reinterpret_cast<const float4*>(norm_w + d8);
        const __nv_bfloat162* np2 = reinterpret_cast<const __nv_bfloat162*>(&nw4);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 nf = __bfloat1622float2(np2[k]);
            s_reg[2 * k] = __bfloat162float(__float2bfloat16(s_reg[2 * k] * inv * nf.x));
            s_reg[2 * k + 1] = __bfloat162float(__float2bfloat16(s_reg[2 * k + 1] * inv * nf.y));
        }
    }
    for (int c = 0; c < hc; ++c) {
        const float pc = post[c];
        __nv_bfloat16* rc = residual + static_cast<size_t>(c) * H + d8;
        const float4 r4 = *reinterpret_cast<const float4*>(rc);
        const __nv_bfloat162* rp2 = reinterpret_cast<const __nv_bfloat162*>(&r4);
        __nv_bfloat162 out2[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 rf = __bfloat1622float2(rp2[k]);
            out2[k] = __floats2bfloat162_rn(fmaf(pc, s_reg[2 * k], rf.x), fmaf(pc, s_reg[2 * k + 1], rf.y));
        }
        *reinterpret_cast<float4*>(rc) = *reinterpret_cast<const float4*>(out2);
    }
}

/** Finalizes lock-free `T<=16` iHC pre-layer across `n_blocks` partials and fuses zero-spill RMSNorm (`blockDim = H/8`). */
__global__ void hy4_ihc_pre_apply_norm_t1_kernel(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ d_partial,
    int n_blocks,
    const float* __restrict__ hc_scale,
    const float* __restrict__ hc_base,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ out_norm,
    float* __restrict__ out_post,
    int hc,
    int H,
    float magnitude,
    float hc_eps,
    float norm_eps) {
    const int flat = hc * H;
    const int t = blockIdx.x;
    x += static_cast<size_t>(t) * flat;
    d_partial += static_cast<size_t>(t) * n_blocks * 16u;
    out_norm += static_cast<size_t>(t) * H;
    out_post += static_cast<size_t>(t) * hc;
    const int mix_dim = 2 * hc;
    __shared__ float s_pre[8];
    __shared__ float s_tot[16];
    if (threadIdx.x <= mix_dim) {
        float tot = 0.0f;
        for (int b = 0; b < n_blocks; ++b) tot += d_partial[static_cast<size_t>(b) * 16u + threadIdx.x];
        s_tot[threadIdx.x] = tot;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        const float inv = rsqrtf(s_tot[0] / static_cast<float>(flat) + norm_eps);
        const float sc_pre = hc_scale[0];
        const float sc_post = hc_scale[1];
        for (int m = 0; m < mix_dim; ++m) {
            const float mv = s_tot[1 + m] * inv;
            if (m < hc) {
                const float lg = mv * sc_pre + hc_base[m];
                s_pre[m] = 1.0f / (1.0f + expf(-lg)) + hc_eps;
            } else {
                const int c = m - hc;
                const float lg = mv * sc_post + hc_base[m];
                out_post[c] = magnitude / (1.0f + expf(-lg)) + hc_eps;
            }
        }
    }
    __syncthreads();

    const int d8 = threadIdx.x * 8;
    float h_reg[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float h_sq = 0.0f;
    if (d8 < H) {
        for (int c = 0; c < hc; ++c) {
            const float w = s_pre[c];
            const float4 xv4 = *reinterpret_cast<const float4*>(x + static_cast<size_t>(c) * H + d8);
            const __nv_bfloat162* xp2 = reinterpret_cast<const __nv_bfloat162*>(&xv4);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 f2 = __bfloat1622float2(xp2[k]);
                h_reg[2 * k] = fmaf(w, f2.x, h_reg[2 * k]);
                h_reg[2 * k + 1] = fmaf(w, f2.y, h_reg[2 * k + 1]);
            }
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) h_sq = fmaf(h_reg[i], h_reg[i], h_sq);
    }
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) h_sq += __shfl_xor_sync(0xFFFFFFFFu, h_sq, mask);
    __shared__ float s_wsq[32];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) s_wsq[warp] = h_sq;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        const int nwarps = (blockDim.x + 31) >> 5;
        for (int w = 0; w < nwarps; ++w) tot += s_wsq[w];
        s_wsq[0] = rsqrtf(tot / static_cast<float>(H) + norm_eps);
    }
    __syncthreads();
    if (d8 >= H) return;
    const float h_inv = s_wsq[0];
    const float4 nw4 = *reinterpret_cast<const float4*>(norm_w + d8);
    const __nv_bfloat162* np2 = reinterpret_cast<const __nv_bfloat162*>(&nw4);
    __nv_bfloat162 out2[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float2 nf = __bfloat1622float2(np2[k]);
        out2[k] = __floats2bfloat162_rn(h_reg[2 * k] * h_inv * nf.x, h_reg[2 * k + 1] * h_inv * nf.y);
    }
    *reinterpret_cast<float4*>(out_norm + d8) = *reinterpret_cast<const float4*>(out2);
}

/** iHC pre-layer reducing `[T, hc, H]` into `[T, H]` and emitting `post[T, hc]`. */
__global__ void hy4_ihc_pre_kernel(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ hc_fn,
    const float* __restrict__ hc_scale,
    const float* __restrict__ hc_base,
    __nv_bfloat16* __restrict__ out_y,
    float* __restrict__ out_post,
    int T,
    int hc,
    int H,
    float magnitude,
    float hc_eps,
    float norm_eps) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int flat = hc * H;
    const __nv_bfloat16* xt = x + static_cast<size_t>(t) * flat;

    float sq = 0.0f;
    float dots[16];
    const int mix_dim = 2 * hc;
    for (int m = 0; m < mix_dim; ++m) dots[m] = 0.0f;

    for (int i = threadIdx.x; i < flat; i += blockDim.x) {
        const float xv = __bfloat162float(xt[i]);
        sq += xv * xv;
        for (int m = 0; m < mix_dim; ++m) {
            dots[m] += xv * hc_fn[static_cast<size_t>(m) * flat + i];
        }
    }
    for (int mask = 16; mask > 0; mask >>= 1) {
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, mask);
        for (int m = 0; m < mix_dim; ++m) {
            dots[m] += __shfl_xor_sync(0xFFFFFFFFu, dots[m], mask);
        }
    }
    __shared__ float s_sq[32];
    __shared__ float s_dots[16][32];
    __shared__ float s_pre[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) {
        s_sq[warp] = sq;
        for (int m = 0; m < mix_dim; ++m) s_dots[m][warp] = dots[m];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        const int nwarps = (blockDim.x + 31) >> 5;
        float tot_sq = 0.0f;
        for (int w = 0; w < nwarps; ++w) tot_sq += s_sq[w];
        const float inv = rsqrtf(tot_sq / static_cast<float>(flat) + norm_eps);
        const float sc_pre = hc_scale[0];
        const float sc_post = hc_scale[1];
        for (int m = 0; m < mix_dim; ++m) {
            float tot_d = 0.0f;
            for (int w = 0; w < nwarps; ++w) tot_d += s_dots[m][w];
            const float mv = tot_d * inv;
            if (m < hc) {
                const float lg = mv * sc_pre + hc_base[m];
                s_pre[m] = 1.0f / (1.0f + expf(-lg)) + hc_eps;
            } else {
                const int c = m - hc;
                const float lg = mv * sc_post + hc_base[m];
                out_post[static_cast<size_t>(t) * hc + c] = magnitude / (1.0f + expf(-lg)) + hc_eps;
            }
        }
    }
    __syncthreads();
    __nv_bfloat16* yt = out_y + static_cast<size_t>(t) * H;
    for (int d = threadIdx.x; d < H; d += blockDim.x) {
        float acc = 0.0f;
        for (int c = 0; c < hc; ++c) {
            acc += s_pre[c] * __bfloat162float(xt[static_cast<size_t>(c) * H + d]);
        }
        yt[d] = __float2bfloat16(acc);
    }
}

/** iHC post-layer updating `residual[t, c, d] += post[t, c] * sub_out[t, d]`. */
__global__ void hy4_ihc_post_kernel(
    const __nv_bfloat16* __restrict__ sub_out,
    const float* __restrict__ post,
    __nv_bfloat16* __restrict__ residual,
    int T,
    int hc,
    int H) {
    const int t = blockIdx.y;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T || d >= H) return;
    const float sv = __bfloat162float(sub_out[static_cast<size_t>(t) * H + d]);
    for (int c = 0; c < hc; ++c) {
        const float p = post[static_cast<size_t>(t) * hc + c];
        const size_t idx = (static_cast<size_t>(t) * hc + c) * H + d;
        residual[idx] = __float2bfloat16(__bfloat162float(residual[idx]) + p * sv);
    }
}

/** iHC head layer merging `[T, hc, H]` into `[T, H]`. */
__global__ void hy4_ihc_head_kernel(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ hc_head_fn,
    const float* __restrict__ hc_head_scale,
    const float* __restrict__ hc_head_base,
    __nv_bfloat16* __restrict__ out_y,
    int T,
    int hc,
    int H,
    float hc_eps,
    float norm_eps) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int flat = hc * H;
    const __nv_bfloat16* xt = x + static_cast<size_t>(t) * flat;
    float sq = 0.0f;
    float dots[8];
    for (int c = 0; c < hc; ++c) dots[c] = 0.0f;
    for (int i = threadIdx.x; i < flat; i += blockDim.x) {
        const float xv = __bfloat162float(xt[i]);
        sq += xv * xv;
        for (int c = 0; c < hc; ++c) {
            dots[c] += xv * hc_head_fn[static_cast<size_t>(c) * flat + i];
        }
    }
    for (int mask = 16; mask > 0; mask >>= 1) {
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, mask);
        for (int c = 0; c < hc; ++c) {
            dots[c] += __shfl_xor_sync(0xFFFFFFFFu, dots[c], mask);
        }
    }
    __shared__ float s_sq[32];
    __shared__ float s_dots[8][32];
    __shared__ float s_pre[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) {
        s_sq[warp] = sq;
        for (int c = 0; c < hc; ++c) s_dots[c][warp] = dots[c];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        const int nwarps = (blockDim.x + 31) >> 5;
        float tot_sq = 0.0f;
        for (int w = 0; w < nwarps; ++w) tot_sq += s_sq[w];
        const float inv = rsqrtf(tot_sq / static_cast<float>(flat) + norm_eps);
        const float sc = hc_head_scale[0];
        for (int c = 0; c < hc; ++c) {
            float tot_d = 0.0f;
            for (int w = 0; w < nwarps; ++w) tot_d += s_dots[c][w];
            const float lg = tot_d * inv * sc + hc_head_base[c];
            s_pre[c] = 1.0f / (1.0f + expf(-lg)) + hc_eps;
        }
    }
    __syncthreads();
    __nv_bfloat16* yt = out_y + static_cast<size_t>(t) * H;
    for (int d = threadIdx.x; d < H; d += blockDim.x) {
        float acc = 0.0f;
        for (int c = 0; c < hc; ++c) {
            acc += s_pre[c] * __bfloat162float(xt[static_cast<size_t>(c) * H + d]);
        }
        yt[d] = __float2bfloat16(acc);
    }
}

/** Looks up Engram embeddings for local heads and applies per-head RMSNorm `[T, local_heads * D]`. */
__global__ void hy4_engram_lookup_norm_kernel(
    const int32_t* __restrict__ hashes,
    const void* __restrict__ table,
    const __nv_bfloat16* __restrict__ table_scale,
    const __nv_bfloat16* __restrict__ head_norms,
    __nv_bfloat16* __restrict__ out_x,
    int T,
    int total_heads,
    int head_start,
    int local_heads,
    int64_t vocab_start,
    int64_t vocab_end,
    int D,
    bool fp8_table,
    float eps) {
    const int t = blockIdx.y;
    const int lh = blockIdx.x;
    if (t >= T || lh >= local_heads) return;
    const int gh = head_start + lh;
    const int32_t bucket = hashes[static_cast<size_t>(t) * total_heads + gh];
    __nv_bfloat16* dst = out_x + (static_cast<size_t>(t) * local_heads + lh) * D;
    if (bucket < 0 || static_cast<int64_t>(bucket) < vocab_start || static_cast<int64_t>(bucket) >= vocab_end) {
        for (int d = threadIdx.x; d < D; d += blockDim.x) dst[d] = __float2bfloat16(0.0f);
        return;
    }
    const int64_t local_row = static_cast<int64_t>(bucket) - vocab_start;
    const __nv_bfloat16* nw = head_norms + static_cast<size_t>(lh) * D;
    float sum_sq = 0.0f;
    float vals[4];
    int n_own = 0;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = 0.0f;
        if (fp8_table) {
            const uint8_t b = static_cast<const uint8_t*>(table)[local_row * D + d];
            const __nv_fp8_e4m3 f8 = *reinterpret_cast<const __nv_fp8_e4m3*>(&b);
            const float sc = table_scale ? __bfloat162float(table_scale[local_row]) : 1.0f;
            v = static_cast<float>(f8) * sc;
        } else {
            v = __bfloat162float(static_cast<const __nv_bfloat16*>(table)[local_row * D + d]);
        }
        if (n_own < 4) vals[n_own++] = v;
        sum_sq += v * v;
    }
    for (int mask = 16; mask > 0; mask >>= 1) {
        sum_sq += __shfl_xor_sync(0xFFFFFFFFu, sum_sq, mask);
    }
    __shared__ float s_sq[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) s_sq[warp] = sum_sq;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        const int nwarps = (blockDim.x + 31) >> 5;
        for (int w = 0; w < nwarps; ++w) tot += s_sq[w];
        s_sq[0] = rsqrtf(tot / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float inv = s_sq[0];
    int idx = 0;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        const float v = (idx < n_own) ? vals[idx++] : 0.0f;
        dst[d] = __float2bfloat16(v * inv * __bfloat162float(nw[d]));
    }
}

/** Returns the Engram gate `sigmoid(sign(s) * sqrt(max(|s|, 1e-6)))`, where `sign(0) = 0` and NaN stays NaN. */
__device__ __forceinline__ float hy4_engram_gate(float s) {
    const float root = sqrtf(fmaxf(fabsf(s), 1e-6f));
    const float signed_root = s > 0.0f ? root : (s < 0.0f ? -root : s);
    return 1.0f / (1.0f + expf(-signed_root));
}

/** Vectorized per-row Engram bias + per-stream query/key RMSNorm gating + `hc_res` add (`blockDim = H/8`, 1 `float4`/thread). */
__global__ void hy4_engram_gate_add_t1_kernel(
    const __nv_bfloat16* __restrict__ proj,
    const __nv_bfloat16* __restrict__ proj_b,
    const __nv_bfloat16* __restrict__ key_norm_w,
    const __nv_bfloat16* __restrict__ query_norm_w,
    const __nv_bfloat16* __restrict__ pre_gamma,
    const __nv_bfloat16* __restrict__ hc_scales,
    __nv_bfloat16* __restrict__ hc_res,
    int hc,
    int H,
    float eps,
    const int32_t* hashes = nullptr,
    int heads = 0) {
    const int t = blockIdx.x;
    if (hashes != nullptr && hashes[static_cast<size_t>(t) * heads] < 0) return;
    proj += static_cast<size_t>(t) * (hc + 1) * H;
    hc_res += static_cast<size_t>(t) * hc * H;
    const int d8 = threadIdx.x * 8;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nw = (blockDim.x + 31) >> 5;
    __shared__ float s_buf[32];
    __shared__ float s_q[32];
    __shared__ float s_k[32];

    const __nv_bfloat16* v_row = proj + static_cast<size_t>(hc) * H;
    const __nv_bfloat16* v_bias = proj_b + static_cast<size_t>(hc) * H;
    float vv[8];
    float v_sq = 0.0f;
    if (d8 < H) {
        const float4 vr4 = *reinterpret_cast<const float4*>(v_row + d8);
        const float4 vb4 = *reinterpret_cast<const float4*>(v_bias + d8);
        const __nv_bfloat162* vrp = reinterpret_cast<const __nv_bfloat162*>(&vr4);
        const __nv_bfloat162* vbp = reinterpret_cast<const __nv_bfloat162*>(&vb4);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 r2 = __bfloat1622float2(vrp[k]);
            const float2 b2 = __bfloat1622float2(vbp[k]);
            vv[2 * k] = r2.x + b2.x;
            vv[2 * k + 1] = r2.y + b2.y;
            v_sq = fmaf(vv[2 * k], vv[2 * k], fmaf(vv[2 * k + 1], vv[2 * k + 1], v_sq));
        }
    }
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) v_sq += __shfl_xor_sync(0xFFFFFFFFu, v_sq, mask);
    if (lane == 0) s_buf[warp] = v_sq;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        for (int w = 0; w < nw; ++w) tot += s_buf[w];
        s_buf[0] = rsqrtf(tot / static_cast<float>(H) + eps);
    }
    __syncthreads();
    const float v_inv = s_buf[0];
    if (d8 < H) {
        const float4 pg4 = *reinterpret_cast<const float4*>(pre_gamma + d8);
        const __nv_bfloat162* pgp = reinterpret_cast<const __nv_bfloat162*>(&pg4);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 g2 = __bfloat1622float2(pgp[k]);
            vv[2 * k] = vv[2 * k] * v_inv * g2.x;
            vv[2 * k + 1] = vv[2 * k + 1] * v_inv * g2.y;
        }
    }

    const float inv_sqrt_h = rsqrtf(static_cast<float>(H));
    for (int c = 0; c < hc; ++c) {
        __nv_bfloat16* rc = hc_res + static_cast<size_t>(c) * H;
        const __nv_bfloat16* kc = proj + static_cast<size_t>(c) * H;
        const __nv_bfloat16* kb = proj_b + static_cast<size_t>(c) * H;
        const __nv_bfloat16* qw = query_norm_w + static_cast<size_t>(c) * H;
        const __nv_bfloat16* kw = key_norm_w + static_cast<size_t>(c) * H;
        float qv[8], kv[8];
        float q_sq = 0.0f, k_sq = 0.0f;
        if (d8 < H) {
            const float4 r4 = *reinterpret_cast<const float4*>(rc + d8);
            const float4 k4 = *reinterpret_cast<const float4*>(kc + d8);
            const float4 b4 = *reinterpret_cast<const float4*>(kb + d8);
            const __nv_bfloat162* rp = reinterpret_cast<const __nv_bfloat162*>(&r4);
            const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(&k4);
            const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&b4);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 rf = __bfloat1622float2(rp[k]);
                const float2 kf = __bfloat1622float2(kp[k]);
                const float2 bf = __bfloat1622float2(bp[k]);
                qv[2 * k] = rf.x; qv[2 * k + 1] = rf.y;
                kv[2 * k] = kf.x + bf.x; kv[2 * k + 1] = kf.y + bf.y;
                q_sq = fmaf(rf.x, rf.x, fmaf(rf.y, rf.y, q_sq));
                k_sq = fmaf(kv[2 * k], kv[2 * k], fmaf(kv[2 * k + 1], kv[2 * k + 1], k_sq));
            }
        }
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            q_sq += __shfl_xor_sync(0xFFFFFFFFu, q_sq, mask);
            k_sq += __shfl_xor_sync(0xFFFFFFFFu, k_sq, mask);
        }
        if (lane == 0) { s_q[warp] = q_sq; s_k[warp] = k_sq; }
        __syncthreads();
        if (threadIdx.x == 0) {
            float tq = 0.0f, tk = 0.0f;
            for (int w = 0; w < nw; ++w) { tq += s_q[w]; tk += s_k[w]; }
            s_q[0] = rsqrtf(tq / static_cast<float>(H) + eps);
            s_k[0] = rsqrtf(tk / static_cast<float>(H) + eps);
        }
        __syncthreads();
        const float q_inv = s_q[0];
        const float k_inv = s_k[0];
        float dot = 0.0f;
        if (d8 < H) {
            const float4 qw4 = *reinterpret_cast<const float4*>(qw + d8);
            const float4 kw4 = *reinterpret_cast<const float4*>(kw + d8);
            const __nv_bfloat162* qwp = reinterpret_cast<const __nv_bfloat162*>(&qw4);
            const __nv_bfloat162* kwp = reinterpret_cast<const __nv_bfloat162*>(&kw4);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 qwf = __bfloat1622float2(qwp[k]);
                const float2 kwf = __bfloat1622float2(kwp[k]);
                dot = fmaf(qv[2 * k] * q_inv * qwf.x, kv[2 * k] * k_inv * kwf.x,
                      fmaf(qv[2 * k + 1] * q_inv * qwf.y, kv[2 * k + 1] * k_inv * kwf.y, dot));
            }
        }
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, mask);
        if (lane == 0) s_buf[warp] = dot;
        __syncthreads();
        if (threadIdx.x == 0) {
            float td = 0.0f;
            for (int w = 0; w < nw; ++w) td += s_buf[w];
            s_buf[0] = hy4_engram_gate(td * inv_sqrt_h);
        }
        __syncthreads();
        if (d8 < H) {
            const float alpha = s_buf[0];
            const float4 sc4 = *reinterpret_cast<const float4*>(hc_scales + static_cast<size_t>(c) * H + d8);
            const __nv_bfloat162* scp = reinterpret_cast<const __nv_bfloat162*>(&sc4);
            __nv_bfloat162 out2[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 sf = __bfloat1622float2(scp[k]);
                out2[k] = __floats2bfloat162_rn(
                    fmaf(alpha + sf.x, vv[2 * k], qv[2 * k]),
                    fmaf(alpha + sf.y, vv[2 * k + 1], qv[2 * k + 1]));
            }
            *reinterpret_cast<float4*>(rc + d8) = *reinterpret_cast<const float4*>(out2);
        }
        __syncthreads();
    }
}

/** Applies Engram bias, per-stream query/key RMSNorm gating, `unified_pre_gamma`, and adds into `hc_res`. */
__global__ void hy4_engram_gate_add_kernel(
    const __nv_bfloat16* __restrict__ proj,
    const __nv_bfloat16* __restrict__ proj_b,
    const __nv_bfloat16* __restrict__ key_norm_w,
    const __nv_bfloat16* __restrict__ query_norm_w,
    const __nv_bfloat16* __restrict__ pre_gamma,
    const __nv_bfloat16* __restrict__ hc_scales,
    __nv_bfloat16* __restrict__ hc_res,
    int T,
    int hc,
    int H,
    float eps,
    const int32_t* hashes = nullptr,
    int heads = 0) {
    const int t = blockIdx.x;
    if (hashes != nullptr && hashes[static_cast<size_t>(t) * heads] < 0) return;
    if (t >= T) return;
    const int n_proj = hc + 1;
    const __nv_bfloat16* pt = proj + static_cast<size_t>(t) * n_proj * H;
    const __nv_bfloat16* v_row = pt + static_cast<size_t>(hc) * H;
    const __nv_bfloat16* v_bias = proj_b + static_cast<size_t>(hc) * H;

    float v_sq = 0.0f;
    for (int d = threadIdx.x; d < H; d += blockDim.x) {
        const float vv = __bfloat162float(v_row[d]) + __bfloat162float(v_bias[d]);
        v_sq += vv * vv;
    }
    for (int mask = 16; mask > 0; mask >>= 1) v_sq += __shfl_xor_sync(0xFFFFFFFFu, v_sq, mask);
    __shared__ float s_buf[32];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) s_buf[warp] = v_sq;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        const int nwarps = (blockDim.x + 31) >> 5;
        for (int w = 0; w < nwarps; ++w) tot += s_buf[w];
        s_buf[0] = rsqrtf(tot / static_cast<float>(H) + eps);
    }
    __syncthreads();
    const float v_inv = s_buf[0];

    const float inv_sqrt_h = rsqrtf(static_cast<float>(H));
    for (int c = 0; c < hc; ++c) {
        __nv_bfloat16* rc = hc_res + (static_cast<size_t>(t) * hc + c) * H;
        const __nv_bfloat16* kc = pt + static_cast<size_t>(c) * H;
        const __nv_bfloat16* kb = proj_b + static_cast<size_t>(c) * H;
        const __nv_bfloat16* qw = query_norm_w + static_cast<size_t>(c) * H;
        const __nv_bfloat16* kw = key_norm_w + static_cast<size_t>(c) * H;

        float q_sq = 0.0f;
        float k_sq = 0.0f;
        for (int d = threadIdx.x; d < H; d += blockDim.x) {
            const float qv = __bfloat162float(rc[d]);
            const float kv = __bfloat162float(kc[d]) + __bfloat162float(kb[d]);
            q_sq += qv * qv;
            k_sq += kv * kv;
        }
        for (int mask = 16; mask > 0; mask >>= 1) {
            q_sq += __shfl_xor_sync(0xFFFFFFFFu, q_sq, mask);
            k_sq += __shfl_xor_sync(0xFFFFFFFFu, k_sq, mask);
        }
        __shared__ float s_q[32];
        __shared__ float s_k[32];
        if (lane == 0) {
            s_q[warp] = q_sq;
            s_k[warp] = k_sq;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            float tq = 0.0f, tk = 0.0f;
            const int nwarps = (blockDim.x + 31) >> 5;
            for (int w = 0; w < nwarps; ++w) {
                tq += s_q[w];
                tk += s_k[w];
            }
            s_q[0] = rsqrtf(tq / static_cast<float>(H) + eps);
            s_k[0] = rsqrtf(tk / static_cast<float>(H) + eps);
        }
        __syncthreads();
        const float q_inv = s_q[0];
        const float k_inv = s_k[0];

        float dot = 0.0f;
        for (int d = threadIdx.x; d < H; d += blockDim.x) {
            const float qn = __bfloat162float(rc[d]) * q_inv * __bfloat162float(qw[d]);
            const float kn = (__bfloat162float(kc[d]) + __bfloat162float(kb[d])) * k_inv * __bfloat162float(kw[d]);
            dot += qn * kn;
        }
        for (int mask = 16; mask > 0; mask >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, mask);
        if (lane == 0) s_buf[warp] = dot;
        __syncthreads();
        if (threadIdx.x == 0) {
            float td = 0.0f;
            const int nwarps = (blockDim.x + 31) >> 5;
            for (int w = 0; w < nwarps; ++w) td += s_buf[w];
            s_buf[0] = hy4_engram_gate(td * inv_sqrt_h);
        }
        __syncthreads();
        const float alpha = s_buf[0];
        const __nv_bfloat16* sc_c = hc_scales + static_cast<size_t>(c) * H;
        for (int d = threadIdx.x; d < H; d += blockDim.x) {
            const float vn = (__bfloat162float(v_row[d]) + __bfloat162float(v_bias[d])) * v_inv * __bfloat162float(pre_gamma[d]);
            const float delta = (alpha + __bfloat162float(sc_c[d])) * vn;
            rc[d] = __float2bfloat16(__bfloat162float(rc[d]) + delta);
        }
        __syncthreads();
    }
}

/** Maps logical position `pos` into physical ring-buffer slot `[0, cap)` when `cap > 0`. */
__device__ __forceinline__ int hy4_ring_slot(int pos, int cap) {
    return (cap > 0) ? (pos % cap) : pos;
}

/** Converts an FP32 value to FP8 E4M3FN byte with finite saturation to `[-448, 448]`. */
__device__ __forceinline__ uint8_t hy4_f32_to_fp8_e4m3(float v) {
    const float clamped = fminf(fmaxf(v, -448.0f), 448.0f);
    return static_cast<uint8_t>(__nv_cvt_float_to_fp8(clamped, __NV_SATFINITE, __NV_E4M3));
}

/** Converts an FP8 E4M3FN byte to FP32. */
__device__ __forceinline__ float hy4_fp8_e4m3_to_f32(uint8_t b) {
    const __nv_fp8_e4m3 f8 = *reinterpret_cast<const __nv_fp8_e4m3*>(&b);
    return static_cast<float>(f8);
}

/** Vectorized 64-bit load of 8 FP8 E4M3FN bytes scaled by `sc` into `out[0..7]`. */
__device__ __forceinline__ void hy4_load_fp8x8_scaled(const uint8_t* ptr, float sc, float out[8]) {
    const uint2 raw = *reinterpret_cast<const uint2*>(ptr);
    const float2 p0 = __half22float2(__nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(raw.x & 0xFFFFu), __NV_E4M3));
    const float2 p1 = __half22float2(__nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(raw.x >> 16), __NV_E4M3));
    const float2 p2 = __half22float2(__nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(raw.y & 0xFFFFu), __NV_E4M3));
    const float2 p3 = __half22float2(__nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(raw.y >> 16), __NV_E4M3));
    out[0] = p0.x * sc; out[1] = p0.y * sc;
    out[2] = p1.x * sc; out[3] = p1.y * sc;
    out[4] = p2.x * sc; out[5] = p2.y * sc;
    out[6] = p3.x * sc; out[7] = p3.y * sc;
}

/** RMSNorms `c_kv[512]` and applies RoPE to `k_pe[64]`, writing `[576]` into `kv_cache[pos % kv_cap]`. */
__global__ void hy4_mla_prep_kv_rope_kernel(
    const __nv_bfloat16* __restrict__ kv_a,
    const __nv_bfloat16* __restrict__ kv_norm_w,
    __nv_bfloat16* kv_cache,
    __nv_bfloat16* const* kv_by_slot,
    int T,
    Hy4RowMap rows,
    int kv_cap,
    int kv_rank,
    int rope_dim,
    float rope_theta,
    float eps,
    bool rope_interleaved,
    Hy4RopeRows rope = {}) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int pos_i = rows.pos(t);
    const int slot_pos = hy4_ring_slot(pos_i, kv_cap);
    const int kv_stride = kv_rank + rope_dim;
    const __nv_bfloat16* src = kv_a + static_cast<size_t>(t) * kv_stride;
    __nv_bfloat16* dst = rows.cache(kv_cache, kv_by_slot, t) + static_cast<size_t>(slot_pos) * kv_stride;

    float sq = 0.0f;
    for (int d = threadIdx.x; d < kv_rank; d += blockDim.x) {
        const float v = __bfloat162float(src[d]);
        sq += v * v;
    }
    for (int mask = 16; mask > 0; mask >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, mask);
    __shared__ float s_sq[32];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) s_sq[warp] = sq;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        const int nwarps = (blockDim.x + 31) >> 5;
        for (int w = 0; w < nwarps; ++w) tot += s_sq[w];
        s_sq[0] = rsqrtf(tot / static_cast<float>(kv_rank) + eps);
    }
    __syncthreads();
    const float inv = s_sq[0];
    for (int d = threadIdx.x; d < kv_rank; d += blockDim.x) {
        dst[d] = __float2bfloat16(__bfloat162float(src[d]) * inv * __bfloat162float(kv_norm_w[d]));
    }
    const int half_r = rope_dim / 2;
    const float pos = static_cast<float>(pos_i);
    for (int i = threadIdx.x; i < half_r; i += blockDim.x) {
        const float freq = powf(rope_theta, -static_cast<float>(2 * i) / static_cast<float>(rope_dim));
        const float ang = rope.pos(t, i, pos) * freq;
        const float c = cosf(ang);
        const float s = sinf(ang);
        const int i0 = rope_interleaved ? (2 * i) : i;
        const int i1 = rope_interleaved ? (2 * i + 1) : (half_r + i);
        const float x0 = __bfloat162float(src[kv_rank + i0]);
        const float x1 = __bfloat162float(src[kv_rank + i1]);
        dst[kv_rank + i0] = __float2bfloat16(x0 * c - x1 * s);
        dst[kv_rank + i1] = __float2bfloat16(x1 * c + x0 * s);
    }
}

/** RMSNorms `c_kv[512]` and applies RoPE to `k_pe[64]`, quantizing with split per-token scales to FP8 E4M3FN. */
__global__ void hy4_mla_prep_kv_rope_fp8_kernel(
    const __nv_bfloat16* __restrict__ kv_a,
    const __nv_bfloat16* __restrict__ kv_norm_w,
    uint8_t* kv_cache_fp8,
    uint8_t* const* kv_fp8_by_slot,
    float* kv_scale,
    float* const* kv_scale_by_slot,
    int T,
    Hy4RowMap rows,
    int kv_cap,
    int kv_rank,
    int rope_dim,
    float rope_theta,
    float eps,
    bool rope_interleaved,
    Hy4RopeRows rope = {}) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int pos_i = rows.pos(t);
    const int slot_pos = hy4_ring_slot(pos_i, kv_cap);
    const int kv_stride = kv_rank + rope_dim;
    const __nv_bfloat16* src = kv_a + static_cast<size_t>(t) * kv_stride;
    uint8_t* dst_fp8 = rows.cache(kv_cache_fp8, kv_fp8_by_slot, t) + static_cast<size_t>(slot_pos) * kv_stride;
    float* dst_sc = rows.cache(kv_scale, kv_scale_by_slot, t) + static_cast<size_t>(slot_pos) * 2u;

    __shared__ float s_vals[640];
    __shared__ float s_red[32];
    __shared__ float s_inv;
    __shared__ float s_inv_c;
    __shared__ float s_inv_pe;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nwarps = (blockDim.x + 31) >> 5;

    float sq = 0.0f;
    for (int d = threadIdx.x; d < kv_rank; d += blockDim.x) {
        const float v = __bfloat162float(src[d]);
        sq += v * v;
    }
    for (int mask = 16; mask > 0; mask >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, mask);
    if (lane == 0) s_red[warp] = sq;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        for (int w = 0; w < nwarps; ++w) tot += s_red[w];
        s_inv = rsqrtf(tot / static_cast<float>(kv_rank) + eps);
    }
    __syncthreads();
    const float inv = s_inv;

    float max_c = 0.0f;
    for (int d = threadIdx.x; d < kv_rank; d += blockDim.x) {
        const float val = __bfloat162float(src[d]) * inv * __bfloat162float(kv_norm_w[d]);
        s_vals[d] = val;
        max_c = fmaxf(max_c, fabsf(val));
    }
    for (int mask = 16; mask > 0; mask >>= 1) max_c = fmaxf(max_c, __shfl_xor_sync(0xFFFFFFFFu, max_c, mask));
    if (lane == 0) s_red[warp] = max_c;
    __syncthreads();
    if (threadIdx.x == 0) {
        float mc = 0.0f;
        for (int w = 0; w < nwarps; ++w) mc = fmaxf(mc, s_red[w]);
        const float sc = (mc > 0.0f) ? (mc / 448.0f) : 0.0f;
        dst_sc[0] = sc;
        s_inv_c = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    }
    __syncthreads();
    const float inv_sc_c = s_inv_c;
    for (int d = threadIdx.x; d < kv_rank; d += blockDim.x) {
        dst_fp8[d] = (inv_sc_c > 0.0f) ? hy4_f32_to_fp8_e4m3(s_vals[d] * inv_sc_c) : 0u;
    }

    const int half_r = rope_dim / 2;
    const float pos = static_cast<float>(pos_i);
    float max_pe = 0.0f;
    for (int i = threadIdx.x; i < half_r; i += blockDim.x) {
        const float freq = powf(rope_theta, -static_cast<float>(2 * i) / static_cast<float>(rope_dim));
        const float ang = rope.pos(t, i, pos) * freq;
        const float c = cosf(ang);
        const float s = sinf(ang);
        const int i0 = rope_interleaved ? (2 * i) : i;
        const int i1 = rope_interleaved ? (2 * i + 1) : (half_r + i);
        const float x0 = __bfloat162float(src[kv_rank + i0]);
        const float x1 = __bfloat162float(src[kv_rank + i1]);
        const float r0 = x0 * c - x1 * s;
        const float r1 = x1 * c + x0 * s;
        s_vals[kv_rank + i0] = r0;
        s_vals[kv_rank + i1] = r1;
        max_pe = fmaxf(max_pe, fmaxf(fabsf(r0), fabsf(r1)));
    }
    for (int mask = 16; mask > 0; mask >>= 1) max_pe = fmaxf(max_pe, __shfl_xor_sync(0xFFFFFFFFu, max_pe, mask));
    if (lane == 0) s_red[warp] = max_pe;
    __syncthreads();
    if (threadIdx.x == 0) {
        float mp = 0.0f;
        for (int w = 0; w < nwarps; ++w) mp = fmaxf(mp, s_red[w]);
        const float sc = (mp > 0.0f) ? (mp / 448.0f) : 0.0f;
        dst_sc[1] = sc;
        s_inv_pe = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    }
    __syncthreads();
    const float inv_sc_pe = s_inv_pe;
    for (int d = threadIdx.x; d < rope_dim; d += blockDim.x) {
        dst_fp8[kv_rank + d] = (inv_sc_pe > 0.0f) ? hy4_f32_to_fp8_e4m3(s_vals[kv_rank + d] * inv_sc_pe) : 0u;
    }
}

/** Applies RoPE to `q_pe[64]` from `q_b` and writes into `q_mla[t, h, kv_rank .. kv_rank+rope_dim)`. */
__global__ void hy4_mla_q_rope_write_kernel(
    const __nv_bfloat16* __restrict__ q_b,
    __nv_bfloat16* __restrict__ q_mla,
    int T,
    int local_heads,
    Hy4RowMap rows,
    int qk_nope,
    int rope_dim,
    int kv_rank,
    float rope_theta,
    bool rope_interleaved,
    Hy4RopeRows rope = {}) {
    const int t = blockIdx.y;
    const int h = blockIdx.x;
    if (t >= T || h >= local_heads) return;
    const int qk_dim = qk_nope + rope_dim;
    const int kv_stride = kv_rank + rope_dim;
    const __nv_bfloat16* src = q_b + (static_cast<size_t>(t) * local_heads + h) * qk_dim + qk_nope;
    __nv_bfloat16* dst = q_mla + (static_cast<size_t>(t) * local_heads + h) * kv_stride + kv_rank;
    const int half_r = rope_dim / 2;
    const float pos = static_cast<float>(rows.pos(t));
    for (int i = threadIdx.x; i < half_r; i += blockDim.x) {
        const float freq = powf(rope_theta, -static_cast<float>(2 * i) / static_cast<float>(rope_dim));
        const float ang = rope.pos(t, i, pos) * freq;
        const float c = cosf(ang);
        const float s = sinf(ang);
        const int i0 = rope_interleaved ? (2 * i) : i;
        const int i1 = rope_interleaved ? (2 * i + 1) : (half_r + i);
        const float x0 = __bfloat162float(src[i0]);
        const float x1 = __bfloat162float(src[i1]);
        dst[i0] = __float2bfloat16(x0 * c - x1 * s);
        dst[i1] = __float2bfloat16(x1 * c + x0 * s);
    }
}

/** Split-K 4-warp vectorized `float4` `W_UK` absorption and `q_pe` RoPE writer (`grid=(2, T, local_heads), block=128`). */
__global__ void hy4_mla_absorb_q_rope_t1_kernel(
    const __nv_bfloat16* __restrict__ q_b,
    const __nv_bfloat16* __restrict__ kv_b,
    __nv_bfloat16* __restrict__ q_mla,
    int local_heads,
    Hy4RowMap rows,
    int qk_nope,
    int rope_dim,
    int v_dim,
    int kv_rank,
    float rope_theta,
    bool rope_interleaved,
    Hy4RopeRows rope = {}) {
    const int tile = blockIdx.x;
    const int t = blockIdx.y;
    const int h = blockIdx.z;
    if (h >= local_heads) return;
    const int qk_dim = qk_nope + rope_dim;
    const int kv_stride = kv_rank + rope_dim;
    const __nv_bfloat16* qn = q_b + (static_cast<size_t>(t) * local_heads + h) * qk_dim;
    __nv_bfloat16* dst = q_mla + (static_cast<size_t>(t) * local_heads + h) * kv_stride;

    __shared__ float s_qn[256];
    for (int d = threadIdx.x; d < qk_nope; d += blockDim.x) {
        s_qn[d] = __bfloat162float(qn[d]);
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r0 = tile * 256 + lane * 8;
    const int d_chunk = (qk_nope + 3) >> 2;
    const int d_start = warp * d_chunk;
    const int d_end = min(qk_nope, d_start + d_chunk);

    const __nv_bfloat16* wuk = kv_b + static_cast<size_t>(h) * (qk_nope + v_dim) * kv_rank + r0;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (r0 < kv_rank) {
        for (int d = d_start; d < d_end; ++d) {
            const float qv = s_qn[d];
            const float4 w4 = *reinterpret_cast<const float4*>(wuk + static_cast<size_t>(d) * kv_rank);
            const __nv_bfloat162* wp2 = reinterpret_cast<const __nv_bfloat162*>(&w4);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 wf = __bfloat1622float2(wp2[k]);
                acc[2 * k] = fmaf(qv, wf.x, acc[2 * k]);
                acc[2 * k + 1] = fmaf(qv, wf.y, acc[2 * k + 1]);
            }
        }
    }
    __shared__ float s_part[4][256];
    #pragma unroll
    for (int i = 0; i < 8; ++i) s_part[warp][lane * 8 + i] = acc[i];
    __syncthreads();

    if (warp == 0 && r0 < kv_rank) {
        __nv_bfloat162 out2[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int o0 = lane * 8 + 2 * k;
            const int o1 = o0 + 1;
            const float v0 = s_part[0][o0] + s_part[1][o0] + s_part[2][o0] + s_part[3][o0];
            const float v1 = s_part[0][o1] + s_part[1][o1] + s_part[2][o1] + s_part[3][o1];
            out2[k] = __floats2bfloat162_rn(v0, v1);
        }
        *reinterpret_cast<float4*>(dst + r0) = *reinterpret_cast<const float4*>(out2);
    }

    const int half_r = rope_dim >> 1;
    if (tile == 0 && warp == 1 && lane < half_r) {
        const int i = lane;
        const float pos = static_cast<float>(rows.pos(t));
        const float freq = powf(rope_theta, -static_cast<float>(2 * i) / static_cast<float>(rope_dim));
        const float ang = rope.pos(t, i, pos) * freq;
        const float c = cosf(ang);
        const float s = sinf(ang);
        const int i0 = rope_interleaved ? (2 * i) : i;
        const int i1 = rope_interleaved ? (2 * i + 1) : (half_r + i);
        const float x0 = __bfloat162float(qn[qk_nope + i0]);
        const float x1 = __bfloat162float(qn[qk_nope + i1]);
        dst[kv_rank + i0] = __float2bfloat16(x0 * c - x1 * s);
        dst[kv_rank + i1] = __float2bfloat16(x1 * c + x0 * s);
    }
}

/** Zero-barrier warp-parallel Flash-Decoding MLA attention for `kv_rank=512, rope_dim=64` (`grid=(local_heads, T)`), one KV cache per row. */
__global__ void hy4_mla_attn_decode_t1_kernel(
    const __nv_bfloat16* __restrict__ q_mla,
    const __nv_bfloat16* kv_cache,
    __nv_bfloat16* const* kv_by_slot,
    const float* __restrict__ learnable_sink,
    const int32_t* sparse_topk,
    __nv_bfloat16* __restrict__ attn_lat,
    int local_heads,
    Hy4RowMap rows,
    int kv_cap,
    int sliding_window,
    int sparse_k,
    float softmax_scale) {
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    if (h >= local_heads) return;
    constexpr int kKvRank = 512;
    constexpr int kRopeDim = 64;
    constexpr int kKvStride = kKvRank + kRopeDim;
    const int cur_pos = rows.pos(t);
    const __nv_bfloat16* q = q_mla + (static_cast<size_t>(t) * local_heads + h) * kKvStride;
    __nv_bfloat16* out = attn_lat + (static_cast<size_t>(t) * local_heads + h) * kKvRank;
    if (rows.d_row_slot != nullptr) kv_cache = kv_by_slot[rows.d_row_slot[t]];
    if (sparse_topk != nullptr) sparse_topk += static_cast<size_t>(t) * sparse_k;

    int j_start = 0;
    int j_count = cur_pos + 1;
    const bool use_sparse = (sparse_topk != nullptr && sparse_k > 0 && cur_pos + 1 > sparse_k);
    if (!use_sparse && sliding_window > 0 && cur_pos + 1 > sliding_window) {
        j_start = cur_pos + 1 - sliding_window;
        j_count = sliding_window;
    }
    const int n_iter = use_sparse ? sparse_k : j_count;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    float q0[8], q1[8], qr[8];
    {
        const float4 v0 = *reinterpret_cast<const float4*>(q + lane * 8);
        const float4 v1 = *reinterpret_cast<const float4*>(q + 256 + lane * 8);
        const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
        const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 f0 = __bfloat1622float2(p0[k]);
            const float2 f1 = __bfloat1622float2(p1[k]);
            q0[2 * k] = f0.x; q0[2 * k + 1] = f0.y;
            q1[2 * k] = f1.x; q1[2 * k + 1] = f1.y;
        }
        if (lane < 8) {
            const float4 vr = *reinterpret_cast<const float4*>(q + kKvRank + lane * 8);
            const __nv_bfloat162* pr = reinterpret_cast<const __nv_bfloat162*>(&vr);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 fr = __bfloat1622float2(pr[k]);
                qr[2 * k] = fr.x; qr[2 * k + 1] = fr.y;
            }
        }
    }

    float m_w = (warp == 0 && learnable_sink != nullptr) ? learnable_sink[h] : -CUDART_INF_F;
    float l_w = (warp == 0 && learnable_sink != nullptr) ? 1.0f : 0.0f;
    float acc0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (int idx = warp; idx < n_iter; idx += 8) {
        const int j = use_sparse ? sparse_topk[idx] : (j_start + idx);
        if (j < 0 || j > cur_pos) continue;
        const int phys_j = hy4_ring_slot(j, kv_cap);
        const __nv_bfloat16* kv = kv_cache + static_cast<size_t>(phys_j) * kKvStride;
        const float4 kv_v0 = *reinterpret_cast<const float4*>(kv + lane * 8);
        const float4 kv_v1 = *reinterpret_cast<const float4*>(kv + 256 + lane * 8);
        const __nv_bfloat162* kp0 = reinterpret_cast<const __nv_bfloat162*>(&kv_v0);
        const __nv_bfloat162* kp1 = reinterpret_cast<const __nv_bfloat162*>(&kv_v1);
        float k0[8], k1[8];
        float dot = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 f0 = __bfloat1622float2(kp0[k]);
            const float2 f1 = __bfloat1622float2(kp1[k]);
            k0[2 * k] = f0.x; k0[2 * k + 1] = f0.y;
            k1[2 * k] = f1.x; k1[2 * k + 1] = f1.y;
            dot = fmaf(q0[2 * k], f0.x, fmaf(q0[2 * k + 1], f0.y, dot));
            dot = fmaf(q1[2 * k], f1.x, fmaf(q1[2 * k + 1], f1.y, dot));
        }
        if (lane < 8) {
            const float4 kv_vr = *reinterpret_cast<const float4*>(kv + kKvRank + lane * 8);
            const __nv_bfloat162* kpr = reinterpret_cast<const __nv_bfloat162*>(&kv_vr);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 fr = __bfloat1622float2(kpr[k]);
                dot = fmaf(qr[2 * k], fr.x, fmaf(qr[2 * k + 1], fr.y, dot));
            }
        }
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, mask);
        const float score = dot * softmax_scale;
        const float m_new = fmaxf(m_w, score);
        const float so = (m_w > -1e30f) ? expf(m_w - m_new) : 0.0f;
        const float wn = expf(score - m_new);
        l_w = l_w * so + wn;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc0[i] = fmaf(acc0[i], so, wn * k0[i]);
            acc1[i] = fmaf(acc1[i], so, wn * k1[i]);
        }
        m_w = m_new;
    }

    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_acc[8][kKvRank];
    if (lane == 0) {
        s_m[warp] = m_w;
        s_l[warp] = l_w;
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        s_acc[warp][lane * 8 + i] = acc0[i];
        s_acc[warp][256 + lane * 8 + i] = acc1[i];
    }
    __syncthreads();

    float m_max = s_m[0];
    #pragma unroll
    for (int w = 1; w < 8; ++w) m_max = fmaxf(m_max, s_m[w]);
    float l_tot = 0.0f;
    float w_sc[8];
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        const float sc = (s_m[w] > -1e30f) ? expf(s_m[w] - m_max) : 0.0f;
        w_sc[w] = sc;
        l_tot += s_l[w] * sc;
    }
    const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    const int d0 = threadIdx.x;
    const int d1 = threadIdx.x + 256;
    float out0 = 0.0f;
    float out1 = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        out0 = fmaf(w_sc[w], s_acc[w][d0], out0);
        out1 = fmaf(w_sc[w], s_acc[w][d1], out1);
    }
    out[d0] = __float2bfloat16(out0 * inv_l);
    out[d1] = __float2bfloat16(out1 * inv_l);
}

/** Zero-barrier warp-parallel Flash-Decoding MLA attention reading split-scaled FP8 E4M3FN KV rows. */
__global__ void hy4_mla_attn_decode_t1_fp8_kernel(
    const __nv_bfloat16* __restrict__ q_mla,
    const uint8_t* kv_cache_fp8,
    uint8_t* const* kv_fp8_by_slot,
    const float* kv_scale,
    float* const* kv_scale_by_slot,
    const float* __restrict__ learnable_sink,
    const int32_t* sparse_topk,
    __nv_bfloat16* __restrict__ attn_lat,
    int local_heads,
    Hy4RowMap rows,
    int kv_cap,
    int sliding_window,
    int sparse_k,
    float softmax_scale) {
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    if (h >= local_heads) return;
    constexpr int kKvRank = 512;
    constexpr int kRopeDim = 64;
    constexpr int kKvStride = kKvRank + kRopeDim;
    const int cur_pos = rows.pos(t);
    const __nv_bfloat16* q = q_mla + (static_cast<size_t>(t) * local_heads + h) * kKvStride;
    __nv_bfloat16* out = attn_lat + (static_cast<size_t>(t) * local_heads + h) * kKvRank;
    if (rows.d_row_slot != nullptr) {
        const int s = rows.d_row_slot[t];
        kv_cache_fp8 = kv_fp8_by_slot[s];
        kv_scale = kv_scale_by_slot[s];
    }
    if (sparse_topk != nullptr) sparse_topk += static_cast<size_t>(t) * sparse_k;

    int j_start = 0;
    int j_count = cur_pos + 1;
    const bool use_sparse = (sparse_topk != nullptr && sparse_k > 0 && cur_pos + 1 > sparse_k);
    if (!use_sparse && sliding_window > 0 && cur_pos + 1 > sliding_window) {
        j_start = cur_pos + 1 - sliding_window;
        j_count = sliding_window;
    }
    const int n_iter = use_sparse ? sparse_k : j_count;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    float q0[8], q1[8], qr[8];
    {
        const float4 v0 = *reinterpret_cast<const float4*>(q + lane * 8);
        const float4 v1 = *reinterpret_cast<const float4*>(q + 256 + lane * 8);
        const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
        const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 f0 = __bfloat1622float2(p0[k]);
            const float2 f1 = __bfloat1622float2(p1[k]);
            q0[2 * k] = f0.x; q0[2 * k + 1] = f0.y;
            q1[2 * k] = f1.x; q1[2 * k + 1] = f1.y;
        }
        if (lane < 8) {
            const float4 vr = *reinterpret_cast<const float4*>(q + kKvRank + lane * 8);
            const __nv_bfloat162* pr = reinterpret_cast<const __nv_bfloat162*>(&vr);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 fr = __bfloat1622float2(pr[k]);
                qr[2 * k] = fr.x; qr[2 * k + 1] = fr.y;
            }
        }
    }

    float m_w = (warp == 0 && learnable_sink != nullptr) ? learnable_sink[h] : -CUDART_INF_F;
    float l_w = (warp == 0 && learnable_sink != nullptr) ? 1.0f : 0.0f;
    float acc0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (int idx = warp; idx < n_iter; idx += 8) {
        const int j = use_sparse ? sparse_topk[idx] : (j_start + idx);
        if (j < 0 || j > cur_pos) continue;
        const int phys_j = hy4_ring_slot(j, kv_cap);
        const uint8_t* kv = kv_cache_fp8 + static_cast<size_t>(phys_j) * kKvStride;
        const float sc_c = kv_scale[static_cast<size_t>(phys_j) * 2u];
        const float sc_pe = kv_scale[static_cast<size_t>(phys_j) * 2u + 1u];
        float k0[8], k1[8];
        hy4_load_fp8x8_scaled(kv + lane * 8, sc_c, k0);
        hy4_load_fp8x8_scaled(kv + 256 + lane * 8, sc_c, k1);
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            dot = fmaf(q0[i], k0[i], fmaf(q1[i], k1[i], dot));
        }
        if (lane < 8) {
            float kr[8];
            hy4_load_fp8x8_scaled(kv + kKvRank + lane * 8, sc_pe, kr);
            #pragma unroll
            for (int i = 0; i < 8; ++i) dot = fmaf(qr[i], kr[i], dot);
        }
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, mask);
        const float score = dot * softmax_scale;
        const float m_new = fmaxf(m_w, score);
        const float so = (m_w > -1e30f) ? expf(m_w - m_new) : 0.0f;
        const float wn = expf(score - m_new);
        l_w = l_w * so + wn;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc0[i] = fmaf(acc0[i], so, wn * k0[i]);
            acc1[i] = fmaf(acc1[i], so, wn * k1[i]);
        }
        m_w = m_new;
    }

    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_acc[8][kKvRank];
    if (lane == 0) {
        s_m[warp] = m_w;
        s_l[warp] = l_w;
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        s_acc[warp][lane * 8 + i] = acc0[i];
        s_acc[warp][256 + lane * 8 + i] = acc1[i];
    }
    __syncthreads();

    float m_max = s_m[0];
    #pragma unroll
    for (int w = 1; w < 8; ++w) m_max = fmaxf(m_max, s_m[w]);
    float l_tot = 0.0f;
    float w_sc[8];
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        const float sc = (s_m[w] > -1e30f) ? expf(s_m[w] - m_max) : 0.0f;
        w_sc[w] = sc;
        l_tot += s_l[w] * sc;
    }
    const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    const int d0 = threadIdx.x;
    const int d1 = threadIdx.x + 256;
    float out0 = 0.0f;
    float out1 = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        out0 = fmaf(w_sc[w], s_acc[w][d0], out0);
        out1 = fmaf(w_sc[w], s_acc[w][d1], out1);
    }
    out[d0] = __float2bfloat16(out0 * inv_l);
    out[d1] = __float2bfloat16(out1 * inv_l);
}

/** Absorbs `W_UK` into `q_nope` with SMEM-cached `q_nope[192]` and coalesced `kv_rank` loads. */
__global__ void hy4_mla_absorb_q_kernel(
    const __nv_bfloat16* __restrict__ q_b,
    const __nv_bfloat16* __restrict__ kv_b,
    __nv_bfloat16* __restrict__ q_mla,
    int T,
    int local_heads,
    int qk_nope,
    int rope_dim,
    int v_dim,
    int kv_rank) {
    const int t = blockIdx.z;
    const int h = blockIdx.y;
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T || h >= local_heads) return;
    const int qk_dim = qk_nope + rope_dim;
    const int kv_stride = kv_rank + rope_dim;
    const __nv_bfloat16* qn = q_b + (static_cast<size_t>(t) * local_heads + h) * qk_dim;
    __shared__ float s_qn[256];
    for (int d = threadIdx.x; d < qk_nope; d += blockDim.x) {
        s_qn[d] = __bfloat162float(qn[d]);
    }
    __syncthreads();
    if (r >= kv_rank) return;
    const __nv_bfloat16* wuk = kv_b + static_cast<size_t>(h) * (qk_nope + v_dim) * kv_rank + r;
    float acc = 0.0f;
    #pragma unroll 4
    for (int d = 0; d < qk_nope; ++d) {
        acc += s_qn[d] * __bfloat162float(wuk[static_cast<size_t>(d) * kv_rank]);
    }
    q_mla[(static_cast<size_t>(t) * local_heads + h) * kv_stride + r] = __float2bfloat16(acc);
}

/** Multi-token (`2 <= kT <= 16`) weight-sharing MLA `W_UK` absorb kernel (100% graph-safe). */
template <int kT>
__global__ void hy4_mla_absorb_q_batch_kernel(
    const __nv_bfloat16* __restrict__ q_b,
    const __nv_bfloat16* __restrict__ kv_b,
    __nv_bfloat16* __restrict__ q_mla,
    int local_heads,
    int qk_nope,
    int rope_dim,
    int v_dim,
    int kv_rank) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    const int h = blockIdx.y;
    if (h >= local_heads) return;
    const int qk_dim = qk_nope + rope_dim;
    const int kv_stride = kv_rank + rope_dim;

    extern __shared__ float s_qn_all[];
    for (int t = 0; t < kT; ++t) {
        const __nv_bfloat16* qn = q_b + (static_cast<size_t>(t) * local_heads + h) * qk_dim;
        float* dst = s_qn_all + static_cast<size_t>(t) * qk_nope;
        for (int i = threadIdx.x; i < qk_nope; i += blockDim.x) {
            dst[i] = __bfloat162float(qn[i]);
        }
    }
    __syncthreads();
    if (r >= kv_rank) return;

    const __nv_bfloat16* wuk = kv_b + static_cast<size_t>(h) * (qk_nope + v_dim) * kv_rank + r;
    float acc[kT];
    #pragma unroll
    for (int t = 0; t < kT; ++t) acc[t] = 0.0f;

    for (int d = 0; d < qk_nope; ++d) {
        const float wv = __bfloat162float(wuk[static_cast<size_t>(d) * kv_rank]);
        #pragma unroll
        for (int t = 0; t < kT; ++t) {
            acc[t] = fmaf(s_qn_all[static_cast<size_t>(t) * qk_nope + d], wv, acc[t]);
        }
    }
    #pragma unroll
    for (int t = 0; t < kT; ++t) {
        q_mla[(static_cast<size_t>(t) * local_heads + h) * kv_stride + r] = __float2bfloat16(acc[t]);
    }
}

/** Online-softmax MLA attention supporting SWA window, sparse IndexPool top-k, and learnable sink. */
__global__ void hy4_mla_attn_kernel(
    const __nv_bfloat16* __restrict__ q_mla,
    const __nv_bfloat16* kv_cache,
    __nv_bfloat16* const* kv_by_slot,
    const float* __restrict__ learnable_sink,
    const int32_t* __restrict__ sparse_topk,
    __nv_bfloat16* __restrict__ attn_lat,
    int T,
    int local_heads,
    Hy4RowMap rows,
    int kv_cap,
    int kv_rank,
    int rope_dim,
    int sliding_window,
    int sparse_k,
    float softmax_scale) {
    const int t = blockIdx.y;
    const int h = blockIdx.x;
    if (t >= T || h >= local_heads) return;
    const int kv_stride = kv_rank + rope_dim;
    const int cur_pos = rows.pos(t);
    if (rows.d_row_slot != nullptr) kv_cache = kv_by_slot[rows.d_row_slot[t]];
    const __nv_bfloat16* q = q_mla + (static_cast<size_t>(t) * local_heads + h) * kv_stride;
    __nv_bfloat16* out = attn_lat + (static_cast<size_t>(t) * local_heads + h) * kv_rank;

    int j_start = 0;
    int j_count = cur_pos + 1;
    const bool use_sparse = (sparse_topk != nullptr && sparse_k > 0 && cur_pos + 1 > sparse_k);
    if (!use_sparse && sliding_window > 0 && cur_pos + 1 > sliding_window) {
        j_start = cur_pos + 1 - sliding_window;
        j_count = sliding_window;
    }
    const int n_iter = use_sparse ? sparse_k : j_count;

    float m = learnable_sink ? learnable_sink[h] : -CUDART_INF_F;
    float l = learnable_sink ? 1.0f : 0.0f;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    const int d0 = threadIdx.x;
    const int d1 = threadIdx.x + 256;

    __shared__ float s_dot[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;

    for (int idx = 0; idx < n_iter; ++idx) {
        const int j = use_sparse ? sparse_topk[static_cast<size_t>(t) * sparse_k + idx] : (j_start + idx);
        if (j < 0 || j > cur_pos) continue;
        const int phys_j = hy4_ring_slot(j, kv_cap);
        const __nv_bfloat16* kv = kv_cache + static_cast<size_t>(phys_j) * kv_stride;
        float partial = 0.0f;
        for (int d = threadIdx.x; d < kv_stride; d += blockDim.x) {
            partial += __bfloat162float(q[d]) * __bfloat162float(kv[d]);
        }
        for (int mask = 16; mask > 0; mask >>= 1) partial += __shfl_xor_sync(0xFFFFFFFFu, partial, mask);
        if (lane == 0) s_dot[warp] = partial;
        __syncthreads();
        if (threadIdx.x == 0) {
            float tot = 0.0f;
            for (int w = 0; w < 8; ++w) tot += s_dot[w];
            s_dot[0] = tot * softmax_scale;
        }
        __syncthreads();
        const float score = s_dot[0];
        const float m_new = fmaxf(m, score);
        const float scale_old = expf(m - m_new);
        const float w_new = expf(score - m_new);
        l = l * scale_old + w_new;
        acc0 = acc0 * scale_old + w_new * __bfloat162float(kv[d0]);
        if (d1 < kv_rank) acc1 = acc1 * scale_old + w_new * __bfloat162float(kv[d1]);
        m = m_new;
        __syncthreads();
    }
    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    out[d0] = __float2bfloat16(acc0 * inv_l);
    if (d1 < kv_rank) out[d1] = __float2bfloat16(acc1 * inv_l);
}

/** Online-softmax MLA attention reading split-scaled FP8 E4M3FN KV rows. */
__global__ void hy4_mla_attn_fp8_kernel(
    const __nv_bfloat16* __restrict__ q_mla,
    const uint8_t* kv_cache_fp8,
    uint8_t* const* kv_fp8_by_slot,
    const float* kv_scale,
    float* const* kv_scale_by_slot,
    const float* __restrict__ learnable_sink,
    const int32_t* __restrict__ sparse_topk,
    __nv_bfloat16* __restrict__ attn_lat,
    int T,
    int local_heads,
    Hy4RowMap rows,
    int kv_cap,
    int kv_rank,
    int rope_dim,
    int sliding_window,
    int sparse_k,
    float softmax_scale) {
    const int t = blockIdx.y;
    const int h = blockIdx.x;
    if (t >= T || h >= local_heads) return;
    const int kv_stride = kv_rank + rope_dim;
    const int cur_pos = rows.pos(t);
    if (rows.d_row_slot != nullptr) {
        const int s = rows.d_row_slot[t];
        kv_cache_fp8 = kv_fp8_by_slot[s];
        kv_scale = kv_scale_by_slot[s];
    }
    const __nv_bfloat16* q = q_mla + (static_cast<size_t>(t) * local_heads + h) * kv_stride;
    __nv_bfloat16* out = attn_lat + (static_cast<size_t>(t) * local_heads + h) * kv_rank;

    int j_start = 0;
    int j_count = cur_pos + 1;
    const bool use_sparse = (sparse_topk != nullptr && sparse_k > 0 && cur_pos + 1 > sparse_k);
    if (!use_sparse && sliding_window > 0 && cur_pos + 1 > sliding_window) {
        j_start = cur_pos + 1 - sliding_window;
        j_count = sliding_window;
    }
    const int n_iter = use_sparse ? sparse_k : j_count;

    float m = learnable_sink ? learnable_sink[h] : -CUDART_INF_F;
    float l = learnable_sink ? 1.0f : 0.0f;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    const int d0 = threadIdx.x;
    const int d1 = threadIdx.x + 256;

    __shared__ float s_dot[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;

    for (int idx = 0; idx < n_iter; ++idx) {
        const int j = use_sparse ? sparse_topk[static_cast<size_t>(t) * sparse_k + idx] : (j_start + idx);
        if (j < 0 || j > cur_pos) continue;
        const int phys_j = hy4_ring_slot(j, kv_cap);
        const uint8_t* kv = kv_cache_fp8 + static_cast<size_t>(phys_j) * kv_stride;
        const float sc_c = kv_scale[static_cast<size_t>(phys_j) * 2u];
        const float sc_pe = kv_scale[static_cast<size_t>(phys_j) * 2u + 1u];
        float partial = 0.0f;
        for (int d = threadIdx.x; d < kv_stride; d += blockDim.x) {
            const float sc = (d < kv_rank) ? sc_c : sc_pe;
            partial += __bfloat162float(q[d]) * (hy4_fp8_e4m3_to_f32(kv[d]) * sc);
        }
        for (int mask = 16; mask > 0; mask >>= 1) partial += __shfl_xor_sync(0xFFFFFFFFu, partial, mask);
        if (lane == 0) s_dot[warp] = partial;
        __syncthreads();
        if (threadIdx.x == 0) {
            float tot = 0.0f;
            for (int w = 0; w < 8; ++w) tot += s_dot[w];
            s_dot[0] = tot * softmax_scale;
        }
        __syncthreads();
        const float score = s_dot[0];
        const float m_new = fmaxf(m, score);
        const float scale_old = expf(m - m_new);
        const float w_new = expf(score - m_new);
        l = l * scale_old + w_new;
        acc0 = acc0 * scale_old + w_new * (hy4_fp8_e4m3_to_f32(kv[d0]) * sc_c);
        if (d1 < kv_rank) acc1 = acc1 * scale_old + w_new * (hy4_fp8_e4m3_to_f32(kv[d1]) * sc_c);
        m = m_new;
        __syncthreads();
    }
    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    out[d0] = __float2bfloat16(acc0 * inv_l);
    if (d1 < kv_rank) out[d1] = __float2bfloat16(acc1 * inv_l);
}

/** Multi-token (`2 <= kT <= 16`) KV-sharing online-softmax MLA attention kernel (100% graph-safe). */
template <int kT>
__global__ void hy4_mla_attn_batch_kernel(
    const __nv_bfloat16* __restrict__ q_mla,
    const __nv_bfloat16* __restrict__ kv_cache,
    const float* __restrict__ learnable_sink,
    __nv_bfloat16* __restrict__ attn_lat,
    int local_heads,
    int start_pos,
    const int32_t* __restrict__ d_pos,
    int kv_cap,
    int kv_rank,
    int rope_dim,
    int sliding_window,
    float softmax_scale) {
    const int h = blockIdx.x;
    if (h >= local_heads) return;
    const int kv_stride = kv_rank + rope_dim;
    const int sp = (d_pos != nullptr) ? d_pos[0] : start_pos;
    const int max_pos = sp + kT - 1;
    int j_start = 0;
    if (sliding_window > 0 && sp + 1 > sliding_window) {
        j_start = sp + 1 - sliding_window;
    }

    extern __shared__ __nv_bfloat16 s_q_all[];
    for (int t = 0; t < kT; ++t) {
        const __nv_bfloat16* qt = q_mla + (static_cast<size_t>(t) * local_heads + h) * kv_stride;
        __nv_bfloat16* dst = s_q_all + static_cast<size_t>(t) * kv_stride;
        for (int i = threadIdx.x; i < kv_stride; i += blockDim.x) dst[i] = qt[i];
    }
    __syncthreads();

    float m[kT];
    float l[kT];
    float acc0[kT];
    float acc1[kT];
    const float init_m = (learnable_sink != nullptr) ? learnable_sink[h] : -CUDART_INF_F;
    const float init_l = (learnable_sink != nullptr) ? 1.0f : 0.0f;
    #pragma unroll
    for (int t = 0; t < kT; ++t) {
        m[t] = init_m;
        l[t] = init_l;
        acc0[t] = 0.0f;
        acc1[t] = 0.0f;
    }

    const int d0 = threadIdx.x;
    const int d1 = threadIdx.x + 256;
    const int d2 = threadIdx.x + 512;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    __shared__ float s_dot[8][kT];

    for (int j = j_start; j <= max_pos; ++j) {
        const int phys_j = hy4_ring_slot(j, kv_cap);
        const __nv_bfloat16* kv = kv_cache + static_cast<size_t>(phys_j) * kv_stride;
        const float kv0 = __bfloat162float(kv[d0]);
        const float kv1 = (d1 < kv_stride) ? __bfloat162float(kv[d1]) : 0.0f;
        const float kv2 = (d2 < kv_stride) ? __bfloat162float(kv[d2]) : 0.0f;

        #pragma unroll
        for (int t = 0; t < kT; ++t) {
            const __nv_bfloat16* qt = s_q_all + static_cast<size_t>(t) * kv_stride;
            float partial = __bfloat162float(qt[d0]) * kv0;
            if (d1 < kv_stride) partial = fmaf(__bfloat162float(qt[d1]), kv1, partial);
            if (d2 < kv_stride) partial = fmaf(__bfloat162float(qt[d2]), kv2, partial);
            #pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) partial += __shfl_xor_sync(0xFFFFFFFFu, partial, mask);
            if (lane == 0) s_dot[warp][t] = partial;
        }
        __syncthreads();
        if (threadIdx.x < kT) {
            const int t = threadIdx.x;
            float tot = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) tot += s_dot[w][t];
            s_dot[0][t] = tot * softmax_scale;
        }
        __syncthreads();
        #pragma unroll
        for (int t = 0; t < kT; ++t) {
            const int cur_pos = sp + t;
            const int t_start = (sliding_window > 0 && cur_pos + 1 > sliding_window) ? (cur_pos + 1 - sliding_window) : 0;
            if (j >= t_start && j <= cur_pos) {
                const float score = s_dot[0][t];
                const float m_new = fmaxf(m[t], score);
                const float scale_old = expf(m[t] - m_new);
                const float w_new = expf(score - m_new);
                l[t] = l[t] * scale_old + w_new;
                acc0[t] = fmaf(acc0[t], scale_old, w_new * kv0);
                if (d1 < kv_rank) acc1[t] = fmaf(acc1[t], scale_old, w_new * kv1);
                m[t] = m_new;
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int t = 0; t < kT; ++t) {
        const float inv_l = (l[t] > 0.0f) ? (1.0f / l[t]) : 0.0f;
        __nv_bfloat16* out = attn_lat + (static_cast<size_t>(t) * local_heads + h) * kv_rank;
        out[d0] = __float2bfloat16(acc0[t] * inv_l);
        if (d1 < kv_rank) out[d1] = __float2bfloat16(acc1[t] * inv_l);
    }
}

/** Multi-token (`2 <= kT <= 16`) KV-sharing online-softmax MLA attention reading split-scaled FP8 E4M3FN KV rows. */
template <int kT>
__global__ void hy4_mla_attn_batch_fp8_kernel(
    const __nv_bfloat16* __restrict__ q_mla,
    const uint8_t* __restrict__ kv_cache_fp8,
    const float* __restrict__ kv_scale,
    const float* __restrict__ learnable_sink,
    __nv_bfloat16* __restrict__ attn_lat,
    int local_heads,
    int start_pos,
    const int32_t* __restrict__ d_pos,
    int kv_cap,
    int kv_rank,
    int rope_dim,
    int sliding_window,
    float softmax_scale) {
    const int h = blockIdx.x;
    if (h >= local_heads) return;
    const int kv_stride = kv_rank + rope_dim;
    const int sp = (d_pos != nullptr) ? d_pos[0] : start_pos;
    const int max_pos = sp + kT - 1;
    int j_start = 0;
    if (sliding_window > 0 && sp + 1 > sliding_window) {
        j_start = sp + 1 - sliding_window;
    }

    extern __shared__ __nv_bfloat16 s_q_all[];
    for (int t = 0; t < kT; ++t) {
        const __nv_bfloat16* qt = q_mla + (static_cast<size_t>(t) * local_heads + h) * kv_stride;
        __nv_bfloat16* dst = s_q_all + static_cast<size_t>(t) * kv_stride;
        for (int i = threadIdx.x; i < kv_stride; i += blockDim.x) dst[i] = qt[i];
    }
    __syncthreads();

    float m[kT];
    float l[kT];
    float acc0[kT];
    float acc1[kT];
    const float init_m = (learnable_sink != nullptr) ? learnable_sink[h] : -CUDART_INF_F;
    const float init_l = (learnable_sink != nullptr) ? 1.0f : 0.0f;
    #pragma unroll
    for (int t = 0; t < kT; ++t) {
        m[t] = init_m;
        l[t] = init_l;
        acc0[t] = 0.0f;
        acc1[t] = 0.0f;
    }

    const int d0 = threadIdx.x;
    const int d1 = threadIdx.x + 256;
    const int d2 = threadIdx.x + 512;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    __shared__ float s_dot[8][kT];

    for (int j = j_start; j <= max_pos; ++j) {
        const int phys_j = hy4_ring_slot(j, kv_cap);
        const uint8_t* kv = kv_cache_fp8 + static_cast<size_t>(phys_j) * kv_stride;
        const float sc_c = kv_scale[static_cast<size_t>(phys_j) * 2u];
        const float sc_pe = kv_scale[static_cast<size_t>(phys_j) * 2u + 1u];
        const float kv0 = hy4_fp8_e4m3_to_f32(kv[d0]) * ((d0 < kv_rank) ? sc_c : sc_pe);
        const float kv1 = (d1 < kv_stride) ? (hy4_fp8_e4m3_to_f32(kv[d1]) * ((d1 < kv_rank) ? sc_c : sc_pe)) : 0.0f;
        const float kv2 = (d2 < kv_stride) ? (hy4_fp8_e4m3_to_f32(kv[d2]) * ((d2 < kv_rank) ? sc_c : sc_pe)) : 0.0f;

        #pragma unroll
        for (int t = 0; t < kT; ++t) {
            const __nv_bfloat16* qt = s_q_all + static_cast<size_t>(t) * kv_stride;
            float partial = __bfloat162float(qt[d0]) * kv0;
            if (d1 < kv_stride) partial = fmaf(__bfloat162float(qt[d1]), kv1, partial);
            if (d2 < kv_stride) partial = fmaf(__bfloat162float(qt[d2]), kv2, partial);
            #pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) partial += __shfl_xor_sync(0xFFFFFFFFu, partial, mask);
            if (lane == 0) s_dot[warp][t] = partial;
        }
        __syncthreads();
        if (threadIdx.x < kT) {
            const int t = threadIdx.x;
            float tot = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) tot += s_dot[w][t];
            s_dot[0][t] = tot * softmax_scale;
        }
        __syncthreads();
        #pragma unroll
        for (int t = 0; t < kT; ++t) {
            const int cur_pos = sp + t;
            const int t_start = (sliding_window > 0 && cur_pos + 1 > sliding_window) ? (cur_pos + 1 - sliding_window) : 0;
            if (j >= t_start && j <= cur_pos) {
                const float score = s_dot[0][t];
                const float m_new = fmaxf(m[t], score);
                const float scale_old = expf(m[t] - m_new);
                const float w_new = expf(score - m_new);
                l[t] = l[t] * scale_old + w_new;
                acc0[t] = fmaf(acc0[t], scale_old, w_new * kv0);
                if (d1 < kv_rank) acc1[t] = fmaf(acc1[t], scale_old, w_new * kv1);
                m[t] = m_new;
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int t = 0; t < kT; ++t) {
        const float inv_l = (l[t] > 0.0f) ? (1.0f / l[t]) : 0.0f;
        __nv_bfloat16* out = attn_lat + (static_cast<size_t>(t) * local_heads + h) * kv_rank;
        out[d0] = __float2bfloat16(acc0[t] * inv_l);
        if (d1 < kv_rank) out[d1] = __float2bfloat16(acc1[t] * inv_l);
    }
}

/** Warp-cooperative fused un-absorb `W_UV` and elementwise Gated MLA sigmoid multiplication. */
__global__ void hy4_mla_unabsorb_v_gate_kernel(
    const __nv_bfloat16* __restrict__ attn_lat,
    const __nv_bfloat16* __restrict__ kv_b,
    const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16* __restrict__ attn_v,
    int T,
    int local_heads,
    int qk_nope,
    int v_dim,
    int kv_rank) {
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int vd = blockIdx.x * (blockDim.x >> 5) + warp_in_block;
    const int h = blockIdx.y;
    const int t = blockIdx.z;
    if (t >= T || h >= local_heads) return;
    const __nv_bfloat16* lat = attn_lat + (static_cast<size_t>(t) * local_heads + h) * kv_rank;
    __shared__ __nv_bfloat16 s_lat[512];
    for (int i = threadIdx.x * 8; i < kv_rank; i += blockDim.x * 8) {
        *reinterpret_cast<float4*>(s_lat + i) = *reinterpret_cast<const float4*>(lat + i);
    }
    __syncthreads();
    if (vd >= v_dim) return;
    const __nv_bfloat16* wuv = kv_b + (static_cast<size_t>(h) * (qk_nope + v_dim) + qk_nope + vd) * kv_rank;
    float acc = 0.0f;
    for (int r = lane * 8; r < kv_rank; r += 256) {
        const float4 l4 = *reinterpret_cast<const float4*>(s_lat + r);
        const float4 w4 = *reinterpret_cast<const float4*>(wuv + r);
        const __nv_bfloat162* lp = reinterpret_cast<const __nv_bfloat162*>(&l4);
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&w4);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 lf = __bfloat1622float2(lp[i]);
            const float2 wf = __bfloat1622float2(wp[i]);
            acc = fmaf(lf.x, wf.x, fmaf(lf.y, wf.y, acc));
        }
    }
    for (int mask = 16; mask > 0; mask >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, mask);
    if (lane == 0) {
        const size_t out_idx = (static_cast<size_t>(t) * local_heads + h) * v_dim + vd;
        if (gate != nullptr) {
            const float g = __bfloat162float(gate[out_idx]);
            acc *= 1.0f / (1.0f + expf(-g));
        }
        attn_v[out_idx] = __float2bfloat16(acc);
    }
}

/** Multi-token (`2 <= T <= 16`) weight-sharing fused un-absorb `W_UV` and Gated MLA sigmoid. */
template <int kT>
__global__ void hy4_mla_unabsorb_v_gate_batch_kernel(
    const __nv_bfloat16* __restrict__ attn_lat,
    const __nv_bfloat16* __restrict__ kv_b,
    const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16* __restrict__ attn_v,
    int local_heads,
    int qk_nope,
    int v_dim,
    int kv_rank) {
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int vd = blockIdx.x * (blockDim.x >> 5) + warp_in_block;
    const int h = blockIdx.y;
    if (h >= local_heads) return;

    extern __shared__ __nv_bfloat16 s_lat_all[];
    for (int t = 0; t < kT; ++t) {
        const __nv_bfloat16* lat = attn_lat + (static_cast<size_t>(t) * local_heads + h) * kv_rank;
        __nv_bfloat16* dst = s_lat_all + static_cast<size_t>(t) * kv_rank;
        for (int i = threadIdx.x * 8; i < kv_rank; i += blockDim.x * 8) {
            *reinterpret_cast<float4*>(dst + i) = *reinterpret_cast<const float4*>(lat + i);
        }
    }
    __syncthreads();
    if (vd >= v_dim) return;

    const __nv_bfloat16* wuv = kv_b + (static_cast<size_t>(h) * (qk_nope + v_dim) + qk_nope + vd) * kv_rank;
    float acc[kT];
    #pragma unroll
    for (int t = 0; t < kT; ++t) acc[t] = 0.0f;

    for (int r = lane * 8; r < kv_rank; r += 256) {
        const float4 w4 = *reinterpret_cast<const float4*>(wuv + r);
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&w4);
        float2 wf[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) wf[i] = __bfloat1622float2(wp[i]);
        #pragma unroll
        for (int t = 0; t < kT; ++t) {
            const float4 l4 = *reinterpret_cast<const float4*>(s_lat_all + static_cast<size_t>(t) * kv_rank + r);
            const __nv_bfloat162* lp = reinterpret_cast<const __nv_bfloat162*>(&l4);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 lf = __bfloat1622float2(lp[i]);
                acc[t] = fmaf(lf.x, wf[i].x, fmaf(lf.y, wf[i].y, acc[t]));
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < kT; ++t) {
        for (int mask = 16; mask > 0; mask >>= 1) acc[t] += __shfl_xor_sync(0xFFFFFFFFu, acc[t], mask);
        if (lane == 0) {
            const size_t out_idx = (static_cast<size_t>(t) * local_heads + h) * v_dim + vd;
            float v = acc[t];
            if (gate != nullptr) {
                const float g = __bfloat162float(gate[out_idx]);
                v *= 1.0f / (1.0f + expf(-g));
            }
            attn_v[out_idx] = __float2bfloat16(v);
        }
    }
}

/**
 * Rotary embedding of the trailing `dim` channels of IndexPool queries and group keys. `rows` holds the rotary
 * positions of each launched block and defaults to the token index. A group uses the positions of its first token.
 */
struct Hy4IndexRope {
    int dim = 0;
    float theta = 1.0f;
    bool interleaved = true;
    Hy4RopeRows rows;

    __device__ __forceinline__ float position(int block, int pair, int token) const {
        return rows.pos(block, pair, static_cast<float>(token));
    }
    __device__ __forceinline__ int first(int pair) const { return interleaved ? (2 * pair) : pair; }
    __device__ __forceinline__ int second(int pair) const { return interleaved ? (2 * pair + 1) : (dim / 2 + pair); }
    __device__ __forceinline__ float2 rotate(float x0, float x1, int pair, float position) const {
        const float ang = position * powf(theta, -static_cast<float>(2 * pair) / static_cast<float>(dim));
        const float c = cosf(ang);
        const float sn = sinf(ang);
        return make_float2(x0 * c - x1 * sn, x1 * c + x0 * sn);
    }
};

/** RMSNorms IndexPool token keys `[T, D]` and writes into `idx_token_k_cache[pos % idx_tok_cap]`. */
__global__ void hy4_indexpool_token_k_kernel(
    const __nv_bfloat16* __restrict__ raw_k,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* k_cache,
    __nv_bfloat16* const* k_by_slot,
    int T,
    Hy4RowMap rows,
    int idx_tok_cap,
    int D,
    float eps) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int pos_i = rows.pos(t);
    const int slot_pos = hy4_ring_slot(pos_i, idx_tok_cap);
    const __nv_bfloat16* src = raw_k + static_cast<size_t>(t) * D;
    __nv_bfloat16* dst = rows.cache(k_cache, k_by_slot, t) + static_cast<size_t>(slot_pos) * D;
    float sq = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        const float v = __bfloat162float(src[d]);
        sq += v * v;
    }
    for (int mask = 16; mask > 0; mask >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, mask);
    __shared__ float s_sq[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) s_sq[warp] = sq;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        const int nwarps = (blockDim.x + 31) >> 5;
        for (int w = 0; w < nwarps; ++w) tot += s_sq[w];
        s_sq[0] = rsqrtf(tot / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float inv = s_sq[0];
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        dst[d] = __float2bfloat16(__bfloat162float(src[d]) * inv * __bfloat162float(norm_w[d]));
    }
}

/** Pools one IndexPool group `g` of `R` token keys and writes the rotated key to `pool_k_cache[g]` (one thread per key dimension). */
__device__ __forceinline__ void hy4_indexpool_pool_group(
    const __nv_bfloat16* token_k_cache,
    const float* __restrict__ kv_proj,
    const float* __restrict__ kg_proj,
    const float* __restrict__ ape,
    const float* __restrict__ key_norm,
    __nv_bfloat16* pool_k_cache,
    int g,
    int idx_tok_cap,
    int R,
    int D,
    float eps,
    Hy4IndexRope rope) {
    const int d = threadIdx.x;
    if (d >= D) return;

    float vals[16];
    float gates[16];
    float peak = -CUDART_INF_F;
    for (int r = 0; r < R; ++r) {
        const int phys = hy4_ring_slot(g * R + r, idx_tok_cap);
        const __nv_bfloat16* tk = token_k_cache + static_cast<size_t>(phys) * D;
        float v_acc = 0.0f;
        float g_acc = 0.0f;
        const float* wv = kv_proj + static_cast<size_t>(d) * D;
        const float* wg = kg_proj + static_cast<size_t>(d) * D;
        for (int j = 0; j < D; ++j) {
            const float x = __bfloat162float(tk[j]);
            v_acc += x * wv[j];
            g_acc += x * wg[j];
        }
        g_acc += ape[static_cast<size_t>(r) * D + d];
        vals[r] = v_acc;
        gates[r] = g_acc;
        if (g_acc > peak) peak = g_acc;
    }
    float total = 0.0f;
    for (int r = 0; r < R; ++r) total += expf(gates[r] - peak);
    float pooled = 0.0f;
    for (int r = 0; r < R; ++r) pooled += (expf(gates[r] - peak) / total) * vals[r];

    float sq = pooled * pooled;
    for (int mask = 16; mask > 0; mask >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, mask);
    __shared__ float s_sq[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) s_sq[warp] = sq;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        const int nwarps = (D + 31) >> 5;
        for (int w = 0; w < nwarps; ++w) tot += s_sq[w];
        s_sq[0] = rsqrtf(tot / static_cast<float>(D) + eps);
    }
    __syncthreads();
    __shared__ float s_key[128];
    s_key[d] = __bfloat162float(__float2bfloat16(pooled * s_sq[0] * key_norm[d]));
    __syncthreads();
    __nv_bfloat16* dst = pool_k_cache + static_cast<size_t>(g) * D;
    const int plain = D - rope.dim;
    if (d < plain) dst[d] = __float2bfloat16(s_key[d]);
    if (d < rope.dim / 2) {
        const int i0 = plain + rope.first(d);
        const int i1 = plain + rope.second(d);
        const float2 v = rope.rotate(s_key[i0], s_key[i1], d, rope.position(blockIdx.x, d, g * R));
        dst[i0] = __float2bfloat16(v.x);
        dst[i1] = __float2bfloat16(v.y);
    }
}

/** Gated key pooling for IndexPool groups `[g_start .. g_end)` of size `R` into `idx_pool_k_cache`. */
__global__ void hy4_indexpool_gated_pool_kernel(
    const __nv_bfloat16* __restrict__ token_k_cache,
    const float* __restrict__ kv_proj,
    const float* __restrict__ kg_proj,
    const float* __restrict__ ape,
    const float* __restrict__ key_norm,
    __nv_bfloat16* __restrict__ pool_k_cache,
    int g_start,
    int n_groups,
    int idx_tok_cap,
    int R,
    int D,
    float eps,
    Hy4IndexRope rope) {
    if (blockIdx.x >= n_groups) return;
    hy4_indexpool_pool_group(token_k_cache, kv_proj, kg_proj, ape, key_norm, pool_k_cache, g_start + blockIdx.x, idx_tok_cap, R, D, eps, rope);
}

/** Pools the IndexPool group each row completes (`(pos + 1) % R == 0`) into that row's slot cache; other rows do nothing. */
__global__ void hy4_indexpool_gated_pool_rows_kernel(
    __nv_bfloat16* const* token_k_by_slot,
    const float* __restrict__ kv_proj,
    const float* __restrict__ kg_proj,
    const float* __restrict__ ape,
    const float* __restrict__ key_norm,
    __nv_bfloat16* const* pool_k_by_slot,
    Hy4RowMap rows,
    int T,
    int idx_tok_cap,
    int R,
    int D,
    float eps,
    Hy4IndexRope rope) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int pos = rows.pos(t);
    if ((pos + 1) % R != 0) return;
    const int slot = rows.d_row_slot[t];
    hy4_indexpool_pool_group(
        token_k_by_slot[slot], kv_proj, kg_proj, ape, key_norm, pool_k_by_slot[slot], pos / R, idx_tok_cap, R, D, eps, rope);
}

/** Maps a score and its index to an integer that is larger for a better score and, among equal scores, a lower index. */
__device__ __forceinline__ uint64_t hy4_score_entry(float score, int index) {
    if (!(score > -CUDART_INF_F)) return 0ull;
    const uint32_t bits = __float_as_uint(score + 0.0f);
    const uint32_t key = (bits & 0x80000000u) != 0u ? ~bits : (bits | 0x80000000u);
    return (static_cast<uint64_t>(key) << 32) | static_cast<uint32_t>(~index);
}

/**
 * Writes the `want` best of `groups` scores to `order`, best first and the lower index first among equal scores. The
 * low half of an entry is the complement of the group index. Returns the number of entries, which is lower than `want`
 * when fewer scores are above negative infinity. Finds the last entry to keep byte by byte from the counts of each byte
 * value. Needs a block of 256 threads.
 */
__device__ __forceinline__ int hy4_select_groups(const float* scores, int groups, int want, uint64_t* order) {
    __shared__ int s_bins[256];
    __shared__ int s_rank;
    __shared__ int s_found;
    __shared__ uint64_t s_bound;
    if (threadIdx.x == 0) s_bound = 0ull;
    for (int shift = 56; shift >= 0; shift -= 8) {
        s_bins[threadIdx.x] = 0;
        __syncthreads();
        const uint64_t bound = s_bound;
        for (int g = threadIdx.x; g < groups; g += blockDim.x) {
            const uint64_t entry = hy4_score_entry(scores[g], g);
            const bool prefix = shift == 56 || (entry >> (shift + 8)) == (bound >> (shift + 8));
            if (entry != 0ull && prefix) atomicAdd(&s_bins[(entry >> shift) & 0xFFull], 1);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            if (shift == 56) {
                int total = 0;
                for (int d = 0; d < 256; ++d) total += s_bins[d];
                s_found = s_rank = min(want, total);
            }
            int digit = 255;
            while (digit > 0 && s_bins[digit] < s_rank) s_rank -= s_bins[digit--];
            s_bound = bound | (static_cast<uint64_t>(digit) << shift);
        }
        __syncthreads();
    }
    const int found = s_found;
    const uint64_t bound = s_bound;
    if (found <= 0) return 0;
    order[threadIdx.x] = 0ull;
    order[threadIdx.x + 256] = 0ull;
    if (threadIdx.x == 0) s_rank = 0;
    __syncthreads();
    for (int g = threadIdx.x; g < groups; g += blockDim.x) {
        const uint64_t entry = hy4_score_entry(scores[g], g);
        if (entry != 0ull && entry >= bound) order[atomicAdd(&s_rank, 1)] = entry;
    }
    __syncthreads();
    for (int size = 2; size <= kMaxSelectedGroups; size <<= 1) {
        for (int half = size >> 1; half > 0; half >>= 1) {
            const int i = threadIdx.x;
            const int low = (i / half) * 2 * half + i % half;
            const bool descending = ((low / size) & 1) == 0;
            const uint64_t a = order[low];
            const uint64_t b = order[low + half];
            if ((a < b) == descending) {
                order[low] = b;
                order[low + half] = a;
            }
            __syncthreads();
        }
    }
    return found;
}

/** Rotates the IndexPool queries `idx_q` of each token in place. */
__global__ void hy4_indexpool_rotate_kernel(
    __nv_bfloat16* __restrict__ idx_q, Hy4RowMap rows, int n_idx_heads, int D, Hy4IndexRope rope) {
    const int t = blockIdx.x;
    const int half = rope.dim / 2;
    __nv_bfloat16* qt = idx_q + static_cast<size_t>(t) * n_idx_heads * D;
    for (int i = threadIdx.x; i < n_idx_heads * half; i += blockDim.x) {
        const int pair = i % half;
        __nv_bfloat16* tail = qt + static_cast<size_t>(i / half) * D + (D - rope.dim);
        __nv_bfloat16& q0 = tail[rope.first(pair)];
        __nv_bfloat16& q1 = tail[rope.second(pair)];
        const float2 v = rope.rotate(__bfloat162float(q0), __bfloat162float(q1), pair, rope.position(t, pair, rows.pos(t)));
        q0 = __float2bfloat16(v.x);
        q1 = __float2bfloat16(v.y);
    }
}

/** Scores the groups before the own group of token `blockIdx.y`, one group for each thread. */
__global__ void hy4_indexpool_score_kernel(
    const __nv_bfloat16* __restrict__ idx_q,
    const __nv_bfloat16* __restrict__ idx_w,
    __nv_bfloat16* pool_k_cache,
    __nv_bfloat16* const* pool_k_by_slot,
    float* __restrict__ scores,
    Hy4RowMap rows,
    int n_idx_heads,
    int D,
    int R,
    int max_groups) {
    const int t = blockIdx.y;
    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    const int own_group = rows.pos(t) / R;
    if (static_cast<int>(blockIdx.x * blockDim.x) >= own_group) return;
    const __nv_bfloat16* qt = idx_q + static_cast<size_t>(t) * n_idx_heads * D;
    const __nv_bfloat16* wt = idx_w + static_cast<size_t>(t) * n_idx_heads;
    __shared__ float s_q[kMaxIndexHeads * kMaxIndexHeadWidth];
    for (int i = threadIdx.x; i < n_idx_heads * D; i += blockDim.x) s_q[i] = __bfloat162float(qt[i]);
    __syncthreads();
    if (g >= own_group) return;
    const __nv_bfloat16* pk = rows.cache(pool_k_cache, pool_k_by_slot, t) + static_cast<size_t>(g) * D;
    float dot[kMaxIndexHeads] = {};
    for (int d = 0; d < D; ++d) {
        const float p = __bfloat162float(pk[d]);
        for (int h = 0; h < n_idx_heads; ++h) dot[h] += s_q[h * D + d] * p;
    }
    float total = 0.0f;
    for (int h = 0; h < n_idx_heads; ++h) total += __bfloat162float(wt[h]) * fmaxf(dot[h], 0.0f);
    scores[static_cast<size_t>(t) * max_groups + g] = total;
}

/**
 * Writes `candidate_topk` token indices per token: first the causal tokens of the own group, then the groups with the
 * best scores that fit in `candidate_topk - R` tokens, then -1.
 */
__global__ void hy4_indexpool_topk_kernel(
    const float* __restrict__ scores, int32_t* __restrict__ out_topk, Hy4RowMap rows, int R, int candidate_topk, int max_groups) {
    const int t = blockIdx.x;
    const int cur_pos = rows.pos(t);
    const int own_group = cur_pos / R;
    __shared__ uint64_t s_order[kMaxSelectedGroups];
    const int want = min(min(own_group, (candidate_topk - R) / R), kMaxSelectedGroups);
    const int found = hy4_select_groups(scores + static_cast<size_t>(t) * max_groups, own_group, want, s_order);
    int32_t* dst = out_topk + static_cast<size_t>(t) * candidate_topk;
    const int own_tokens = min(cur_pos - own_group * R + 1, candidate_topk);
    for (int i = threadIdx.x; i < candidate_topk; i += blockDim.x) {
        const int k = i - own_tokens;
        if (k < 0) {
            dst[i] = own_group * R + i;
        } else if (k / R < found) {
            dst[i] = static_cast<int32_t>(~static_cast<uint32_t>(s_order[k / R])) * R + k % R;
        } else {
            dst[i] = -1;
        }
    }
}

/**
 * Rotates the IndexPool queries of `T` tokens in place, scores the groups before each token's own group and selects
 * `candidate_topk` token indices per token. `end_pos` is one more than the largest position of the tokens.
 */
inline void launch_hy4_indexpool_topk(
    __nv_bfloat16* idx_q,
    const __nv_bfloat16* idx_w,
    __nv_bfloat16* pool_k_cache,
    __nv_bfloat16* const* pool_k_by_slot,
    float* scores,
    int32_t* out_topk,
    int T,
    int end_pos,
    Hy4RowMap rows,
    int n_idx_heads,
    int D,
    int R,
    int candidate_topk,
    int max_groups,
    Hy4IndexRope rope,
    cudaStream_t stream) {
    hy4_indexpool_rotate_kernel<<<T, 256, 0, stream>>>(idx_q, rows, n_idx_heads, D, rope);
    hy4_indexpool_score_kernel<<<dim3(max(1, (end_pos / R + 255) / 256), T), 256, 0, stream>>>(
        idx_q, idx_w, pool_k_cache, pool_k_by_slot, scores, rows, n_idx_heads, D, R, max_groups);
    hy4_indexpool_topk_kernel<<<T, 256, 0, stream>>>(scores, out_topk, rows, R, candidate_topk, max_groups);
}

/** Vectorized 128-bit FP8 E4M3FN `128x128` block-scaled dequantization to BF16 for Tensor Core GEMM. */
__global__ void hy4_fp8_b128_dequant_bf16_kernel(
    const uint8_t* __restrict__ w_fp8,
    const __nv_bfloat16* __restrict__ w_scale,
    __nv_bfloat16* __restrict__ out_bf16,
    int N,
    int K,
    int block_r,
    int block_c) {
    const size_t idx4 = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total4 = (static_cast<size_t>(N) * K) >> 2;
    if (idx4 >= total4) return;
    const size_t elem = idx4 << 2;
    const int r = static_cast<int>(elem / K);
    const int c = static_cast<int>(elem % K);
    const int scale_cols = (K + block_c - 1) / block_c;
    const float sc = __bfloat162float(w_scale[static_cast<size_t>(r / block_r) * scale_cols + (c / block_c)]);
    const uint32_t w4 = reinterpret_cast<const uint32_t*>(w_fp8)[idx4];
    __nv_bfloat16 out4[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint8_t b = static_cast<uint8_t>((w4 >> (8 * i)) & 0xFFu);
        const __nv_fp8_e4m3 f8 = *reinterpret_cast<const __nv_fp8_e4m3*>(&b);
        out4[i] = __float2bfloat16(static_cast<float>(f8) * sc);
    }
    *reinterpret_cast<uint2*>(out_bf16 + elem) = *reinterpret_cast<const uint2*>(out4);
}

/** Fused `T=1` BF16 2- or 3-way GEMV reading shared `x` once. */
__global__ void hy4_bf16_dual_gemv_t1_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w_a,
    __nv_bfloat16* __restrict__ y_a,
    int N_a,
    const __nv_bfloat16* __restrict__ w_b,
    __nv_bfloat16* __restrict__ y_b,
    int N_b,
    const __nv_bfloat16* __restrict__ w_c,
    __nv_bfloat16* __restrict__ y_c,
    int N_c,
    int K) {
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int idx = blockIdx.x * (blockDim.x >> 5) + warp_in_block;
    const int n_ab = N_a + N_b;
    if (idx >= n_ab + N_c) return;
    const __nv_bfloat16* wr = nullptr;
    __nv_bfloat16* y_dst = nullptr;
    int row = 0;
    if (idx < N_a) {
        row = idx;
        wr = w_a + static_cast<size_t>(row) * K;
        y_dst = y_a;
    } else if (idx < n_ab) {
        row = idx - N_a;
        wr = w_b + static_cast<size_t>(row) * K;
        y_dst = y_b;
    } else {
        row = idx - n_ab;
        wr = w_c + static_cast<size_t>(row) * K;
        y_dst = y_c;
    }
    float acc = 0.0f;
    for (int c = lane * 8; c < K; c += 256) {
        const float4 w4 = *reinterpret_cast<const float4*>(wr + c);
        const float4 x4 = *reinterpret_cast<const float4*>(x + c);
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&w4);
        const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&x4);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 wf = __bfloat1622float2(wp[i]);
            const float2 xf = __bfloat1622float2(xp[i]);
            acc = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, acc));
        }
    }
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, mask);
    if (lane == 0) y_dst[row] = __float2bfloat16(acc);
}

/** Fused `T=1` BF16 router logits (FP32) + routed_down_proj (BF16) reading `d_norm` once. */
__global__ void hy4_bf16_router_and_down_t1_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w_rtr,
    float* __restrict__ y_rtr,
    int N_rtr,
    const __nv_bfloat16* __restrict__ w_dn,
    __nv_bfloat16* __restrict__ y_dn,
    int N_dn,
    int K) {
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int idx = blockIdx.x * (blockDim.x >> 5) + warp_in_block;
    if (idx >= N_rtr + N_dn) return;
    const bool is_rtr = (idx < N_rtr);
    const int row = is_rtr ? idx : (idx - N_rtr);
    const __nv_bfloat16* wr = (is_rtr ? w_rtr : w_dn) + static_cast<size_t>(row) * K;
    float acc = 0.0f;
    for (int c = lane * 8; c < K; c += 256) {
        const float4 w4 = *reinterpret_cast<const float4*>(wr + c);
        const float4 x4 = *reinterpret_cast<const float4*>(x + c);
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&w4);
        const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&x4);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 wf = __bfloat1622float2(wp[i]);
            const float2 xf = __bfloat1622float2(xp[i]);
            acc = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, acc));
        }
    }
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, mask);
    if (lane == 0) {
        if (is_rtr) y_rtr[row] = acc;
        else y_dn[row] = __float2bfloat16(acc);
    }
}

/** Fused `T=1` BF16 `gate_proj + up_proj + swiglu` kernel reading `x` once. */
__global__ void hy4_bf16_gate_up_swiglu_t1_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ wg,
    const __nv_bfloat16* __restrict__ wu,
    __nv_bfloat16* __restrict__ out,
    int N,
    int K) {
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * (blockDim.x >> 5) + warp_in_block;
    if (row >= N) return;
    const __nv_bfloat16* wgr = wg + static_cast<size_t>(row) * K;
    const __nv_bfloat16* wur = wu + static_cast<size_t>(row) * K;
    float g_acc = 0.0f;
    float u_acc = 0.0f;
    for (int c = lane * 8; c < K; c += 256) {
        const float4 x4 = *reinterpret_cast<const float4*>(x + c);
        const float4 g4 = *reinterpret_cast<const float4*>(wgr + c);
        const float4 u4 = *reinterpret_cast<const float4*>(wur + c);
        const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&x4);
        const __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(&g4);
        const __nv_bfloat162* up = reinterpret_cast<const __nv_bfloat162*>(&u4);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 xf = __bfloat1622float2(xp[i]);
            const float2 gf = __bfloat1622float2(gp[i]);
            const float2 uf = __bfloat1622float2(up[i]);
            g_acc = fmaf(gf.x, xf.x, fmaf(gf.y, xf.y, g_acc));
            u_acc = fmaf(uf.x, xf.x, fmaf(uf.y, xf.y, u_acc));
        }
    }
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        g_acc += __shfl_xor_sync(0xFFFFFFFFu, g_acc, mask);
        u_acc += __shfl_xor_sync(0xFFFFFFFFu, u_acc, mask);
    }
    if (lane == 0) {
        out[row] = __float2bfloat16((g_acc / (1.0f + expf(-g_acc))) * u_acc);
    }
}

/** Fused `T=1` FP8 E4M3FN `128x128` `gate_proj + up_proj + swiglu` kernel reading `x` once. */
__global__ void hy4_fp8_b128_gate_up_swiglu_t1_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ wg_fp8,
    const __nv_bfloat16* __restrict__ sg,
    const uint8_t* __restrict__ wu_fp8,
    const __nv_bfloat16* __restrict__ su,
    __nv_bfloat16* __restrict__ out,
    int N,
    int K,
    int block_r,
    int block_c) {
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * (blockDim.x >> 5) + warp_in_block;
    if (row >= N) return;

    const int scale_cols = (K + block_c - 1) / block_c;
    const int sr = (block_r == 128) ? (row >> 7) : (row / block_r);
    const uint8_t* wgr = wg_fp8 + static_cast<size_t>(row) * K;
    const uint8_t* wur = wu_fp8 + static_cast<size_t>(row) * K;
    const __nv_bfloat16* sgr = sg + static_cast<size_t>(sr) * scale_cols;
    const __nv_bfloat16* sur = su + static_cast<size_t>(sr) * scale_cols;
    const bool bc128 = (block_c == 128);

    float g_acc = 0.0f;
    float u_acc = 0.0f;
    for (int c = lane * 16; c < K; c += 512) {
        const int sc_i = bc128 ? (c >> 7) : (c / block_c);
        const float sc_g = __bfloat162float(sgr[sc_i]);
        const float sc_u = __bfloat162float(sur[sc_i]);
        const uint4 wg16 = *reinterpret_cast<const uint4*>(wgr + c);
        const uint4 wu16 = *reinterpret_cast<const uint4*>(wur + c);
        const float4 xa = *reinterpret_cast<const float4*>(x + c);
        const float4 xb = *reinterpret_cast<const float4*>(x + c + 8);
        const uint32_t gw[4] = {wg16.x, wg16.y, wg16.z, wg16.w};
        const uint32_t uw[4] = {wu16.x, wu16.y, wu16.z, wu16.w};
        const __nv_bfloat162* xpa = reinterpret_cast<const __nv_bfloat162*>(&xa);
        const __nv_bfloat162* xpb = reinterpret_cast<const __nv_bfloat162*>(&xb);
        float gsub = 0.0f;
        float usub = 0.0f;
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            const uint32_t g4 = gw[g];
            const uint32_t u4 = uw[g];
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const float2 xf = __bfloat1622float2(xpa[g * 2 + i]);
                const uint8_t gb0 = static_cast<uint8_t>((g4 >> (16 * i)) & 0xFFu);
                const uint8_t gb1 = static_cast<uint8_t>((g4 >> (16 * i + 8)) & 0xFFu);
                const uint8_t ub0 = static_cast<uint8_t>((u4 >> (16 * i)) & 0xFFu);
                const uint8_t ub1 = static_cast<uint8_t>((u4 >> (16 * i + 8)) & 0xFFu);
                gsub = fmaf(static_cast<float>(*reinterpret_cast<const __nv_fp8_e4m3*>(&gb0)), xf.x,
                       fmaf(static_cast<float>(*reinterpret_cast<const __nv_fp8_e4m3*>(&gb1)), xf.y, gsub));
                usub = fmaf(static_cast<float>(*reinterpret_cast<const __nv_fp8_e4m3*>(&ub0)), xf.x,
                       fmaf(static_cast<float>(*reinterpret_cast<const __nv_fp8_e4m3*>(&ub1)), xf.y, usub));
            }
        }
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            const uint32_t g4 = gw[2 + g];
            const uint32_t u4 = uw[2 + g];
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const float2 xf = __bfloat1622float2(xpb[g * 2 + i]);
                const uint8_t gb0 = static_cast<uint8_t>((g4 >> (16 * i)) & 0xFFu);
                const uint8_t gb1 = static_cast<uint8_t>((g4 >> (16 * i + 8)) & 0xFFu);
                const uint8_t ub0 = static_cast<uint8_t>((u4 >> (16 * i)) & 0xFFu);
                const uint8_t ub1 = static_cast<uint8_t>((u4 >> (16 * i + 8)) & 0xFFu);
                gsub = fmaf(static_cast<float>(*reinterpret_cast<const __nv_fp8_e4m3*>(&gb0)), xf.x,
                       fmaf(static_cast<float>(*reinterpret_cast<const __nv_fp8_e4m3*>(&gb1)), xf.y, gsub));
                usub = fmaf(static_cast<float>(*reinterpret_cast<const __nv_fp8_e4m3*>(&ub0)), xf.x,
                       fmaf(static_cast<float>(*reinterpret_cast<const __nv_fp8_e4m3*>(&ub1)), xf.y, usub));
            }
        }
        g_acc = fmaf(gsub, sc_g, g_acc);
        u_acc = fmaf(usub, sc_u, u_acc);
    }
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        g_acc += __shfl_xor_sync(0xFFFFFFFFu, g_acc, mask);
        u_acc += __shfl_xor_sync(0xFFFFFFFFu, u_acc, mask);
    }
    if (lane == 0) {
        out[row] = __float2bfloat16((g_acc / (1.0f + expf(-g_acc))) * u_acc);
    }
}

/** Vectorized 128-bit warp-cooperative `compressed-tensors` FP8 E4M3FN `128x128` block-scaled GEMV. */
__global__ void hy4_fp8_b128_linear_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_fp8,
    const __nv_bfloat16* __restrict__ w_scale,
    __nv_bfloat16* __restrict__ y,
    int T,
    int N,
    int K,
    int block_r,
    int block_c) {
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * (blockDim.x >> 5) + warp_in_block;
    const int t = blockIdx.y;
    if (t >= T || row >= N) return;

    const int scale_cols = (K + block_c - 1) / block_c;
    const int sr = (block_r == 128) ? (row >> 7) : (row / block_r);
    const __nv_bfloat16* xt = x + static_cast<size_t>(t) * K;
    const uint8_t* wr = w_fp8 + static_cast<size_t>(row) * K;
    const __nv_bfloat16* srow = w_scale + static_cast<size_t>(sr) * scale_cols;
    const bool bc128 = (block_c == 128);

    float acc = 0.0f;
    for (int c = lane * 16; c < K; c += 512) {
        const float sc = __bfloat162float(srow[bc128 ? (c >> 7) : (c / block_c)]);
        const uint4 w16 = *reinterpret_cast<const uint4*>(wr + c);
        const float4 xa = *reinterpret_cast<const float4*>(xt + c);
        const float4 xb = *reinterpret_cast<const float4*>(xt + c + 8);
        const uint32_t words[4] = {w16.x, w16.y, w16.z, w16.w};
        const __nv_bfloat162* xpa = reinterpret_cast<const __nv_bfloat162*>(&xa);
        const __nv_bfloat162* xpb = reinterpret_cast<const __nv_bfloat162*>(&xb);
        float sub = 0.0f;
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            const uint32_t w4 = words[g];
            const float2 f0 = __half22float2(__nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(w4 & 0xFFFFu), __NV_E4M3));
            const float2 f1 = __half22float2(__nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(w4 >> 16), __NV_E4M3));
            const float2 x0 = __bfloat1622float2(xpa[g * 2]);
            const float2 x1 = __bfloat1622float2(xpa[g * 2 + 1]);
            sub = fmaf(f0.x, x0.x, fmaf(f0.y, x0.y, fmaf(f1.x, x1.x, fmaf(f1.y, x1.y, sub))));
        }
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            const uint32_t w4 = words[2 + g];
            const float2 f0 = __half22float2(__nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(w4 & 0xFFFFu), __NV_E4M3));
            const float2 f1 = __half22float2(__nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(w4 >> 16), __NV_E4M3));
            const float2 x0 = __bfloat1622float2(xpb[g * 2]);
            const float2 x1 = __bfloat1622float2(xpb[g * 2 + 1]);
            sub = fmaf(f0.x, x0.x, fmaf(f0.y, x0.y, fmaf(f1.x, x1.x, fmaf(f1.y, x1.y, sub))));
        }
        acc = fmaf(sub, sc, acc);
    }
    for (int mask = 16; mask > 0; mask >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, mask);
    if (lane == 0) y[static_cast<size_t>(t) * N + row] = __float2bfloat16(acc);
}

/** Multi-token (`2 <= kT <= 16`) weight-sharing 128-bit FP8 E4M3FN `128x128` block-scaled GEMV. */
template <int kT>
__global__ void hy4_fp8_b128_linear_bf16_batch_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_fp8,
    const __nv_bfloat16* __restrict__ w_scale,
    __nv_bfloat16* __restrict__ y,
    int N,
    int K,
    int block_r,
    int block_c) {
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * (blockDim.x >> 5) + warp_in_block;
    if (row >= N) return;

    const int scale_cols = (K + block_c - 1) / block_c;
    const int sr = (block_r == 128) ? (row >> 7) : (row / block_r);
    const uint8_t* wr = w_fp8 + static_cast<size_t>(row) * K;
    const __nv_bfloat16* srow = w_scale + static_cast<size_t>(sr) * scale_cols;
    const bool bc128 = (block_c == 128);

    float acc[kT];
    #pragma unroll
    for (int t = 0; t < kT; ++t) acc[t] = 0.0f;

    for (int c = lane * 16; c < K; c += 512) {
        const float sc = __bfloat162float(srow[bc128 ? (c >> 7) : (c / block_c)]);
        const uint4 w16 = *reinterpret_cast<const uint4*>(wr + c);
        const uint32_t words[4] = {w16.x, w16.y, w16.z, w16.w};
        float2 wf[8];
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t w4 = words[g];
            wf[g * 2] = __half22float2(__nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(w4 & 0xFFFFu), __NV_E4M3));
            wf[g * 2 + 1] = __half22float2(__nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(w4 >> 16), __NV_E4M3));
        }
        #pragma unroll
        for (int t = 0; t < kT; ++t) {
            const __nv_bfloat16* xt = x + static_cast<size_t>(t) * K + c;
            const float4 xa = *reinterpret_cast<const float4*>(xt);
            const float4 xb = *reinterpret_cast<const float4*>(xt + 8);
            const __nv_bfloat162* xpa = reinterpret_cast<const __nv_bfloat162*>(&xa);
            const __nv_bfloat162* xpb = reinterpret_cast<const __nv_bfloat162*>(&xb);
            float sub = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int j = i ^ 1;
                const float2 xv = __bfloat1622float2(xpa[j]);
                sub = fmaf(wf[j].x, xv.x, fmaf(wf[j].y, xv.y, sub));
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int j = i ^ 1;
                const float2 xv = __bfloat1622float2(xpb[j]);
                sub = fmaf(wf[4 + j].x, xv.x, fmaf(wf[4 + j].y, xv.y, sub));
            }
            acc[t] = fmaf(sub, sc, acc[t]);
        }
    }
    #pragma unroll
    for (int t = 0; t < kT; ++t) {
        for (int mask = 16; mask > 0; mask >>= 1) acc[t] += __shfl_xor_sync(0xFFFFFFFFu, acc[t], mask);
        if (lane == 0) y[static_cast<size_t>(t) * N + row] = __float2bfloat16(acc[t]);
    }
}

/** Multi-token (`2 <= kT <= 16`) fused BF16 `gate_proj` + `up_proj` + SwiGLU sharing weights across `kT` tokens. */
template <int kT>
__global__ void hy4_bf16_gate_up_swiglu_batch_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w_gate,
    const __nv_bfloat16* __restrict__ w_up,
    __nv_bfloat16* __restrict__ out,
    int N,
    int K) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * (blockDim.x >> 5) + warp;
    if (row >= N) return;
    const __nv_bfloat16* wg = w_gate + static_cast<size_t>(row) * K;
    const __nv_bfloat16* wu = w_up + static_cast<size_t>(row) * K;

    float g_acc[kT];
    float u_acc[kT];
    #pragma unroll
    for (int t = 0; t < kT; ++t) {
        g_acc[t] = 0.0f;
        u_acc[t] = 0.0f;
    }

    for (int c = lane * 8; c < K; c += 256) {
        const float4 wg4 = *reinterpret_cast<const float4*>(wg + c);
        const float4 wu4 = *reinterpret_cast<const float4*>(wu + c);
        const __nv_bfloat162* wgp = reinterpret_cast<const __nv_bfloat162*>(&wg4);
        const __nv_bfloat162* wup = reinterpret_cast<const __nv_bfloat162*>(&wu4);
        float2 gf[4], uf[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            gf[i] = __bfloat1622float2(wgp[i]);
            uf[i] = __bfloat1622float2(wup[i]);
        }
        #pragma unroll
        for (int t = 0; t < kT; ++t) {
            const float4 x4 = *reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * K + c);
            const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&x4);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 xf = __bfloat1622float2(xp[i]);
                g_acc[t] = fmaf(gf[i].x, xf.x, fmaf(gf[i].y, xf.y, g_acc[t]));
                u_acc[t] = fmaf(uf[i].x, xf.x, fmaf(uf[i].y, xf.y, u_acc[t]));
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < kT; ++t) {
        for (int mask = 16; mask > 0; mask >>= 1) {
            g_acc[t] += __shfl_xor_sync(0xFFFFFFFFu, g_acc[t], mask);
            u_acc[t] += __shfl_xor_sync(0xFFFFFFFFu, u_acc[t], mask);
        }
        if (lane == 0) {
            const float gv = g_acc[t];
            out[static_cast<size_t>(t) * N + row] = __float2bfloat16((gv / (1.0f + expf(-gv))) * u_acc[t]);
        }
    }
}

/** Multi-token (`2 <= kT <= 16`) fused FP8 `128x128` `gate_proj` + `up_proj` + SwiGLU sharing weights across `kT` tokens. */
template <int kT>
__global__ void hy4_fp8_b128_gate_up_swiglu_batch_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ wg_fp8,
    const __nv_bfloat16* __restrict__ sg,
    const uint8_t* __restrict__ wu_fp8,
    const __nv_bfloat16* __restrict__ su,
    __nv_bfloat16* __restrict__ out,
    int N,
    int K,
    int block_r,
    int block_c) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * (blockDim.x >> 5) + warp;
    if (row >= N) return;

    const int scale_cols = (K + block_c - 1) / block_c;
    const int sr = (block_r == 128) ? (row >> 7) : (row / block_r);
    const uint8_t* wgr = wg_fp8 + static_cast<size_t>(row) * K;
    const uint8_t* wur = wu_fp8 + static_cast<size_t>(row) * K;
    const __nv_bfloat16* sgr = sg + static_cast<size_t>(sr) * scale_cols;
    const __nv_bfloat16* sur = su + static_cast<size_t>(sr) * scale_cols;
    const bool bc128 = (block_c == 128);

    float g_acc[kT];
    float u_acc[kT];
    #pragma unroll
    for (int t = 0; t < kT; ++t) {
        g_acc[t] = 0.0f;
        u_acc[t] = 0.0f;
    }

    for (int c = lane * 16; c < K; c += 512) {
        const int sc_idx = bc128 ? (c >> 7) : (c / block_c);
        const float sc_g = __bfloat162float(sgr[sc_idx]);
        const float sc_u = __bfloat162float(sur[sc_idx]);
        const uint4 wg16 = *reinterpret_cast<const uint4*>(wgr + c);
        const uint4 wu16 = *reinterpret_cast<const uint4*>(wur + c);
        const uint32_t gwords[4] = {wg16.x, wg16.y, wg16.z, wg16.w};
        const uint32_t uwords[4] = {wu16.x, wu16.y, wu16.z, wu16.w};
        float2 gf[8], uf[8];
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            gf[g * 2] = __half22float2(__nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(gwords[g] & 0xFFFFu), __NV_E4M3));
            gf[g * 2 + 1] = __half22float2(__nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(gwords[g] >> 16), __NV_E4M3));
            uf[g * 2] = __half22float2(__nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(uwords[g] & 0xFFFFu), __NV_E4M3));
            uf[g * 2 + 1] = __half22float2(__nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(uwords[g] >> 16), __NV_E4M3));
        }
        #pragma unroll
        for (int t = 0; t < kT; ++t) {
            const __nv_bfloat16* xt = x + static_cast<size_t>(t) * K + c;
            const float4 xa = *reinterpret_cast<const float4*>(xt);
            const float4 xb = *reinterpret_cast<const float4*>(xt + 8);
            const __nv_bfloat162* xpa = reinterpret_cast<const __nv_bfloat162*>(&xa);
            const __nv_bfloat162* xpb = reinterpret_cast<const __nv_bfloat162*>(&xb);
            float gs = 0.0f;
            float us = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 xv = __bfloat1622float2(xpa[i]);
                gs = fmaf(gf[i].x, xv.x, fmaf(gf[i].y, xv.y, gs));
                us = fmaf(uf[i].x, xv.x, fmaf(uf[i].y, xv.y, us));
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 xv = __bfloat1622float2(xpb[i]);
                gs = fmaf(gf[4 + i].x, xv.x, fmaf(gf[4 + i].y, xv.y, gs));
                us = fmaf(uf[4 + i].x, xv.x, fmaf(uf[4 + i].y, xv.y, us));
            }
            g_acc[t] = fmaf(gs, sc_g, g_acc[t]);
            u_acc[t] = fmaf(us, sc_u, u_acc[t]);
        }
    }
    #pragma unroll
    for (int t = 0; t < kT; ++t) {
        for (int mask = 16; mask > 0; mask >>= 1) {
            g_acc[t] += __shfl_xor_sync(0xFFFFFFFFu, g_acc[t], mask);
            u_acc[t] += __shfl_xor_sync(0xFFFFFFFFu, u_acc[t], mask);
        }
        if (lane == 0) {
            const float gv = g_acc[t];
            out[static_cast<size_t>(t) * N + row] = __float2bfloat16((gv / (1.0f + expf(-gv))) * u_acc[t]);
        }
    }
}

/** Elementwise SwiGLU `out[i] = silu(gate[i]) * up[i]` with optional clamping. */
__global__ void hy4_swiglu_bf16_kernel(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    __nv_bfloat16* __restrict__ out,
    size_t n,
    float limit) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = __bfloat162float(gate[i]);
    float u = __bfloat162float(up[i]);
    if (limit > 0.0f) {
        if (g > limit) g = limit;
        if (u > limit) u = limit;
        if (u < -limit) u = -limit;
    }
    out[i] = __float2bfloat16((g / (1.0f + expf(-g))) * u);
}

/** Shared-memory warp-parallel LatentMoE sigmoid + expert-bias top-K router with zero local-memory spills. */
__global__ void hy4_latent_moe_route_fast_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_wts,
    Hy4LatFixed* __restrict__ lat_accum_zero,
    int d_lat_zero,
    int T,
    int E,
    int K,
    float routed_scaling_factor,
    bool norm_topk_prob) {
    const int t = blockIdx.x;
    if (t >= T) return;
    __shared__ float s_sig[1024];
    __shared__ float s_sel[1024];
    const float* lg = logits + static_cast<size_t>(t) * E;
    for (int e = threadIdx.x; e < E; e += blockDim.x) {
        const float sig = 1.0f / (1.0f + expf(-lg[e]));
        s_sig[e] = sig;
        s_sel[e] = sig + (bias != nullptr ? bias[e] : 0.0f);
    }
    if (lat_accum_zero != nullptr && t == 0) {
        for (int i = threadIdx.x; i < d_lat_zero; i += blockDim.x) {
            lat_accum_zero[i] = 0;
        }
    }
    __syncthreads();
    if (threadIdx.x >= 32) return;
    const int lane = threadIdx.x;
    int32_t* id_row = out_ids + static_cast<size_t>(t) * K;
    float* wt_row = out_wts + static_cast<size_t>(t) * K;
    float sum_w = 0.0f;
    for (int k = 0; k < K; ++k) {
        float lv = -CUDART_INF_F;
        int le = E;
        for (int e = lane; e < E; e += 32) {
            const float v = s_sel[e];
            if (v > lv) {
                lv = v;
                le = e;
            }
        }
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, lv, mask);
            const int oe = __shfl_xor_sync(0xFFFFFFFFu, le, mask);
            if (ov > lv || (ov == lv && oe < le)) {
                lv = ov;
                le = oe;
            }
        }
        if (lane == 0) {
            s_sel[le] = -CUDART_INF_F;
            id_row[k] = le;
            const float w = s_sig[le];
            wt_row[k] = w;
            sum_w += w;
        }
        __syncwarp();
    }
    if (lane == 0) {
        const float denom = (norm_topk_prob && sum_w > 1e-20f) ? sum_w : 1.0f;
        const float mult = routed_scaling_factor / denom;
        for (int k = 0; k < K; ++k) wt_row[k] *= mult;
    }
}

/** LatentMoE sigmoid + expert-bias top-K router writing `out_ids[T, K]` and `out_wts[T, K]`. */
__global__ void hy4_latent_moe_route_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_wts,
    int T,
    int E,
    int K,
    float routed_scaling_factor,
    bool norm_topk_prob) {
    const int t = blockIdx.x;
    if (t >= T) return;
    extern __shared__ float s_mem[];
    float* s_sig = s_mem;
    float* s_sel = s_mem + E;
    const float* lg = logits + static_cast<size_t>(t) * E;
    for (int e = threadIdx.x; e < E; e += blockDim.x) {
        const float sig = 1.0f / (1.0f + expf(-lg[e]));
        s_sig[e] = sig;
        s_sel[e] = sig + (bias ? bias[e] : 0.0f);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int32_t* id_row = out_ids + static_cast<size_t>(t) * K;
        float* wt_row = out_wts + static_cast<size_t>(t) * K;
        float sum_w = 0.0f;
        for (int k = 0; k < K; ++k) {
            int best_e = 0;
            float best_v = -CUDART_INF_F;
            for (int e = 0; e < E; ++e) {
                if (s_sel[e] > best_v) {
                    best_v = s_sel[e];
                    best_e = e;
                }
            }
            s_sel[best_e] = -CUDART_INF_F;
            id_row[k] = best_e;
            const float w = s_sig[best_e];
            wt_row[k] = w;
            sum_w += w;
        }
        const float denom = (norm_topk_prob && sum_w > 1e-20f) ? sum_w : 1.0f;
        for (int k = 0; k < K; ++k) {
            wt_row[k] = (wt_row[k] / denom) * routed_scaling_factor;
        }
    }
}

/** Fused SMEM-cached `compressed-tensors` INT4 group-128 `gate_up_proj` + `clamped_swiglu` for selected local LatentMoE experts. */
__global__ void hy4_ct_int4_moe_gate_up_swiglu_kernel(
    const __nv_bfloat16* __restrict__ lat_in,
    const int32_t* __restrict__ topk_ids,
    const uint32_t* __restrict__ gu_packed,
    const __nv_bfloat16* __restrict__ gu_scale,
    __nv_bfloat16* __restrict__ exp_act,
    int T,
    int K_top,
    int e_start,
    int e_count,
    int D_in,
    int D_inter,
    int group_size,
    float swiglu_limit) {
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * (blockDim.x >> 5) + warp_in_block;
    const int k = blockIdx.y;
    const int t = blockIdx.z;
    if (t >= T || k >= K_top) return;

    const int e_global = topk_ids[static_cast<size_t>(t) * K_top + k];
    const int e_local = e_global - e_start;
    if (e_local < 0 || e_local >= e_count) return;

    const __nv_bfloat16* xt = lat_in + static_cast<size_t>(t) * D_in;
    extern __shared__ __nv_bfloat16 s_x[];
    for (int i = threadIdx.x * 8; i < D_in; i += blockDim.x * 8) {
        *reinterpret_cast<float4*>(s_x + i) = *reinterpret_cast<const float4*>(xt + i);
    }
    __syncthreads();
    if (r >= D_inter) return;

    const int k_words = D_in >> 3;
    const int n_groups = D_in / group_size;
    const size_t exp_w_stride = static_cast<size_t>(2 * D_inter) * k_words;
    const size_t exp_s_stride = static_cast<size_t>(2 * D_inter) * n_groups;

    const uint32_t* wg = gu_packed + static_cast<size_t>(e_local) * exp_w_stride + static_cast<size_t>(r) * k_words;
    const uint32_t* wu = wg + static_cast<size_t>(D_inter) * k_words;
    const __nv_bfloat16* sg = gu_scale + static_cast<size_t>(e_local) * exp_s_stride + static_cast<size_t>(r) * n_groups;
    const __nv_bfloat16* su = sg + static_cast<size_t>(D_inter) * n_groups;

    float g_acc = 0.0f;
    float u_acc = 0.0f;
    ink::cuda_quant::CtInt4Group128Decoder::dot_gate_up_row_warp_bf16(
        wg, wu, sg, su, s_x, k_words, group_size, lane, g_acc, u_acc);
    if (lane == 0) {
        if (swiglu_limit > 0.0f) {
            if (g_acc > swiglu_limit) g_acc = swiglu_limit;
            if (u_acc > swiglu_limit) u_acc = swiglu_limit;
            if (u_acc < -swiglu_limit) u_acc = -swiglu_limit;
        }
        const float act = (g_acc / (1.0f + expf(-g_acc))) * u_acc;
        exp_act[(static_cast<size_t>(t) * K_top + k) * D_inter + r] = __float2bfloat16(act);
    }
}

/** Fused SMEM-cached `compressed-tensors` INT4 group-128 `down_proj` + weighted FP32 accumulate into `lat_accum[T, D_out]`. */
__global__ void hy4_ct_int4_moe_down_accum_kernel(
    const __nv_bfloat16* __restrict__ exp_act,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_wts,
    const uint32_t* __restrict__ down_packed,
    const __nv_bfloat16* __restrict__ down_scale,
    Hy4LatFixed* __restrict__ lat_accum,
    int T,
    int K_top,
    int e_start,
    int e_count,
    int D_inter,
    int D_out,
    int group_size) {
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * (blockDim.x >> 5) + warp_in_block;
    const int k = blockIdx.y;
    const int t = blockIdx.z;
    if (t >= T || k >= K_top) return;

    const int e_global = topk_ids[static_cast<size_t>(t) * K_top + k];
    const int e_local = e_global - e_start;
    if (e_local < 0 || e_local >= e_count) return;

    const __nv_bfloat16* at = exp_act + (static_cast<size_t>(t) * K_top + k) * D_inter;
    extern __shared__ __nv_bfloat16 s_a[];
    for (int i = threadIdx.x * 8; i < D_inter; i += blockDim.x * 8) {
        *reinterpret_cast<float4*>(s_a + i) = *reinterpret_cast<const float4*>(at + i);
    }
    __syncthreads();
    if (r >= D_out) return;

    const int k_words = D_inter >> 3;
    const int n_groups = D_inter / group_size;
    const size_t exp_w_stride = static_cast<size_t>(D_out) * k_words;
    const size_t exp_s_stride = static_cast<size_t>(D_out) * n_groups;

    const uint32_t* wd = down_packed + static_cast<size_t>(e_local) * exp_w_stride + static_cast<size_t>(r) * k_words;
    const __nv_bfloat16* sd = down_scale + static_cast<size_t>(e_local) * exp_s_stride + static_cast<size_t>(r) * n_groups;

    const float acc = ink::cuda_quant::CtInt4Group128Decoder::dot_row_warp_bf16(
        wd, sd, s_a, k_words, group_size, lane);
    if (lane == 0) {
        hy4_lat_add(lat_accum + static_cast<size_t>(t) * D_out + r, acc * topk_wts[static_cast<size_t>(t) * K_top + k]);
    }
}

/** Groups the `(row, k)` pairs of `2 <= T <= 16` rows by local expert, one expert per thread (`block = 256`, `T * K_top <= 256`). */
__global__ void hy4_moe_dedup_small_t_kernel(
    const int32_t* __restrict__ topk_ids,
    int T,
    int K_top,
    int e_start,
    int e_count,
    int32_t* __restrict__ out_n_uniq,
    int32_t* __restrict__ out_uniq_e,
    int32_t* __restrict__ out_uniq_cnt,
    int32_t* __restrict__ out_uniq_tk) {
    __shared__ int32_t s_ids[256];
    __shared__ int16_t s_cnt[1024];
    const int n_pairs = T * K_top;
    if (threadIdx.x < n_pairs) s_ids[threadIdx.x] = topk_ids[threadIdx.x] - e_start;
    __syncthreads();
    for (int e = threadIdx.x; e < e_count; e += blockDim.x) {
        int c = 0;
        for (int i = 0; i < n_pairs; ++i) c += (s_ids[i] == e) ? 1 : 0;
        s_cnt[e] = static_cast<int16_t>(c);
    }
    __syncthreads();
    __shared__ int16_t s_u[1024];
    if (threadIdx.x == 0) {
        int n = 0;
        for (int e = 0; e < e_count; ++e) {
            s_u[e] = static_cast<int16_t>(n);
            n += (s_cnt[e] > 0) ? 1 : 0;
        }
        out_n_uniq[0] = n;
    }
    __syncthreads();
    for (int e = threadIdx.x; e < e_count; e += blockDim.x) {
        if (s_cnt[e] == 0) continue;
        const int u = s_u[e];
        out_uniq_e[u] = e;
        out_uniq_cnt[u] = s_cnt[e];
        int c = 0;
        for (int i = 0; i < n_pairs; ++i) {
            if (s_ids[i] == e) out_uniq_tk[u * kHy4MaxShareRows + c++] = ((i / K_top) << 8) | (i % K_top);
        }
    }
}

/** Runs `f(std::integral_constant<int, C>{}, first)` over `cnt` pairs in register-resident chunks of `C <= 4`. */
template <typename F>
__device__ __forceinline__ void hy4_for_pair_chunks(int cnt, F&& f) {
    for (int m = 0; m < cnt; m += 4) {
        switch (cnt - m) {
            case 1: f(std::integral_constant<int, 1>{}, m); break;
            case 2: f(std::integral_constant<int, 2>{}, m); break;
            case 3: f(std::integral_constant<int, 3>{}, m); break;
            default: f(std::integral_constant<int, 4>{}, m); break;
        }
    }
}

/** Weight-sharing INT4 `gate_up_proj` + clamped SwiGLU over deduplicated experts; column `y` handles experts `y, y + grid.y, ...`. */
__global__ void hy4_ct_int4_moe_gate_up_swiglu_dedup_kernel(
    const __nv_bfloat16* __restrict__ lat_in,
    const int32_t* __restrict__ d_n_uniq,
    const int32_t* __restrict__ d_uniq_e,
    const int32_t* __restrict__ d_uniq_cnt,
    const int32_t* __restrict__ d_uniq_tk,
    const uint32_t* __restrict__ gu_packed,
    const __nv_bfloat16* __restrict__ gu_scale,
    __nv_bfloat16* __restrict__ exp_act,
    int K_top,
    int D_in,
    int D_inter,
    int group_size,
    float swiglu_limit) {
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (r >= D_inter) return;
    const int k_words = D_in >> 3;
    const int n_groups = D_in / group_size;
    const size_t exp_w_stride = static_cast<size_t>(2 * D_inter) * k_words;
    const size_t exp_s_stride = static_cast<size_t>(2 * D_inter) * n_groups;
    const int n_uniq = d_n_uniq[0];
    const bool g128 = (group_size == 128);
    for (int u = blockIdx.y; u < n_uniq; u += gridDim.y) {
        const int e_local = d_uniq_e[u];
        const uint32_t* wg = gu_packed + static_cast<size_t>(e_local) * exp_w_stride + static_cast<size_t>(r) * k_words;
        const uint32_t* wu = wg + static_cast<size_t>(D_inter) * k_words;
        const __nv_bfloat16* sg = gu_scale + static_cast<size_t>(e_local) * exp_s_stride + static_cast<size_t>(r) * n_groups;
        const __nv_bfloat16* su = sg + static_cast<size_t>(D_inter) * n_groups;
        hy4_for_pair_chunks(d_uniq_cnt[u], [&](auto tag, int first) {
            constexpr int C = decltype(tag)::value;
            const __nv_bfloat16* x[C];
            __nv_bfloat16* out[C];
            float g_acc[C], u_acc[C];
            #pragma unroll
            for (int m = 0; m < C; ++m) {
                const int tk = d_uniq_tk[u * kHy4MaxShareRows + first + m];
                x[m] = lat_in + static_cast<size_t>(tk >> 8) * D_in;
                out[m] = exp_act + (static_cast<size_t>(tk >> 8) * K_top + (tk & 0xFF)) * D_inter + r;
                g_acc[m] = 0.0f;
                u_acc[m] = 0.0f;
            }
            for (int w = lane * 2; w < k_words; w += 64) {
                const int col = w << 3;
                const float sc_g = __bfloat162float(sg[g128 ? (col >> 7) : (col / group_size)]);
                const float sc_u = __bfloat162float(su[g128 ? (col >> 7) : (col / group_size)]);
                const uint2 pg2 = *reinterpret_cast<const uint2*>(wg + w);
                const uint2 pu2 = *reinterpret_cast<const uint2*>(wu + w);
                #pragma unroll
                for (int m = 0; m < C; ++m) {
                    g_acc[m] = fmaf(ink::cuda_quant::CtInt4Group128Decoder::dot16_pair_bf16(pg2, x[m] + col), sc_g, g_acc[m]);
                    u_acc[m] = fmaf(ink::cuda_quant::CtInt4Group128Decoder::dot16_pair_bf16(pu2, x[m] + col), sc_u, u_acc[m]);
                }
            }
            #pragma unroll
            for (int m = 0; m < C; ++m) {
                float gv = g_acc[m];
                float uv = u_acc[m];
                #pragma unroll
                for (int mask = 16; mask > 0; mask >>= 1) {
                    gv += __shfl_xor_sync(0xFFFFFFFFu, gv, mask);
                    uv += __shfl_xor_sync(0xFFFFFFFFu, uv, mask);
                }
                if (lane == 0) {
                    if (swiglu_limit > 0.0f) {
                        if (gv > swiglu_limit) gv = swiglu_limit;
                        if (uv > swiglu_limit) uv = swiglu_limit;
                        if (uv < -swiglu_limit) uv = -swiglu_limit;
                    }
                    *out[m] = __float2bfloat16((gv / (1.0f + expf(-gv))) * uv);
                }
            }
        });
    }
}

/** Weight-sharing INT4 `down_proj` + fixed-point weighted accumulate over deduplicated experts, column layout as in the gate/up kernel. */
__global__ void hy4_ct_int4_moe_down_accum_dedup_kernel(
    const __nv_bfloat16* __restrict__ exp_act,
    const float* __restrict__ topk_wts,
    const int32_t* __restrict__ d_n_uniq,
    const int32_t* __restrict__ d_uniq_e,
    const int32_t* __restrict__ d_uniq_cnt,
    const int32_t* __restrict__ d_uniq_tk,
    const uint32_t* __restrict__ down_packed,
    const __nv_bfloat16* __restrict__ down_scale,
    Hy4LatFixed* __restrict__ lat_accum,
    int K_top,
    int D_inter,
    int D_out,
    int group_size) {
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (r >= D_out) return;
    const int k_words = D_inter >> 3;
    const int n_groups = D_inter / group_size;
    const size_t exp_w_stride = static_cast<size_t>(D_out) * k_words;
    const size_t exp_s_stride = static_cast<size_t>(D_out) * n_groups;
    const int n_uniq = d_n_uniq[0];
    const bool g128 = (group_size == 128);
    for (int u = blockIdx.y; u < n_uniq; u += gridDim.y) {
        const int e_local = d_uniq_e[u];
        const uint32_t* wd = down_packed + static_cast<size_t>(e_local) * exp_w_stride + static_cast<size_t>(r) * k_words;
        const __nv_bfloat16* sd = down_scale + static_cast<size_t>(e_local) * exp_s_stride + static_cast<size_t>(r) * n_groups;
        hy4_for_pair_chunks(d_uniq_cnt[u], [&](auto tag, int first) {
            constexpr int C = decltype(tag)::value;
            const __nv_bfloat16* a[C];
            int tk[C];
            float acc[C];
            #pragma unroll
            for (int m = 0; m < C; ++m) {
                tk[m] = d_uniq_tk[u * kHy4MaxShareRows + first + m];
                a[m] = exp_act + (static_cast<size_t>(tk[m] >> 8) * K_top + (tk[m] & 0xFF)) * D_inter;
                acc[m] = 0.0f;
            }
            for (int w = lane * 2; w < k_words; w += 64) {
                const int col = w << 3;
                const float sc = __bfloat162float(sd[g128 ? (col >> 7) : (col / group_size)]);
                const uint2 p2 = *reinterpret_cast<const uint2*>(wd + w);
                #pragma unroll
                for (int m = 0; m < C; ++m) {
                    acc[m] = fmaf(ink::cuda_quant::CtInt4Group128Decoder::dot16_pair_bf16(p2, a[m] + col), sc, acc[m]);
                }
            }
            #pragma unroll
            for (int m = 0; m < C; ++m) {
                float v = acc[m];
                #pragma unroll
                for (int mask = 16; mask > 0; mask >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, mask);
                if (lane == 0) {
                    const int t = tk[m] >> 8;
                    hy4_lat_add(
                        lat_accum + static_cast<size_t>(t) * D_out + r,
                        v * topk_wts[static_cast<size_t>(t) * K_top + (tk[m] & 0xFF)]);
                }
            }
        });
    }
}

/** Multiplies `attn_v[i]` in-place by `sigmoid(gate[i])` for batched Tensor-Core un-absorb prefill. */
__global__ void hy4_mul_sigmoid_inplace_bf16_kernel(
    __nv_bfloat16* __restrict__ attn_v,
    const __nv_bfloat16* __restrict__ gate,
    size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = __bfloat162float(attn_v[i]);
    const float g = __bfloat162float(gate[i]);
    attn_v[i] = __float2bfloat16(v / (1.0f + expf(-g)));
}

/** Gathers `win_len` logical KV rows from a BF16 ring buffer `[kv_cap, kv_stride]` into contiguous `out_bf16`. */
__global__ void hy4_mla_gather_ring_bf16_kernel(
    const __nv_bfloat16* __restrict__ ring_kv,
    __nv_bfloat16* __restrict__ out_bf16,
    int win_start,
    int win_len,
    int kv_cap,
    int kv_stride) {
    const int i = blockIdx.x;
    if (i >= win_len) return;
    const int phys = hy4_ring_slot(win_start + i, kv_cap);
    const __nv_bfloat16* src = ring_kv + static_cast<size_t>(phys) * kv_stride;
    __nv_bfloat16* dst = out_bf16 + static_cast<size_t>(i) * kv_stride;
    for (int d = threadIdx.x; d < kv_stride; d += blockDim.x) dst[d] = src[d];
}

/** Dequantizes `win_len` logical KV rows from split-scaled FP8 E4M3FN KV cache into contiguous BF16 `out_bf16`. */
__global__ void hy4_mla_dequant_kv_fp8_to_bf16_kernel(
    const uint8_t* __restrict__ kv_fp8,
    const float* __restrict__ kv_scale,
    __nv_bfloat16* __restrict__ out_bf16,
    int win_start,
    int win_len,
    int kv_cap,
    int kv_rank,
    int rope_dim) {
    const int i = blockIdx.x;
    if (i >= win_len) return;
    const int kv_stride = kv_rank + rope_dim;
    const int phys = hy4_ring_slot(win_start + i, kv_cap);
    const uint8_t* src = kv_fp8 + static_cast<size_t>(phys) * kv_stride;
    const float sc_c = kv_scale[static_cast<size_t>(phys) * 2u];
    const float sc_pe = kv_scale[static_cast<size_t>(phys) * 2u + 1u];
    __nv_bfloat16* dst = out_bf16 + static_cast<size_t>(i) * kv_stride;
    for (int d = threadIdx.x; d < kv_stride; d += blockDim.x) {
        const float sc = (d < kv_rank) ? sc_c : sc_pe;
        dst[d] = __float2bfloat16(hy4_fp8_e4m3_to_f32(src[d]) * sc);
    }
}

/** Causal/SWA/sink FP32 softmax over `[local_heads, T, kv_len]` scores covering logical `[kv_base_pos .. kv_base_pos + kv_len)`. */
__global__ void hy4_mla_prefill_softmax_kernel(
    const float* __restrict__ scores_f32,
    const float* __restrict__ learnable_sink,
    __nv_bfloat16* __restrict__ probs_bf16,
    int local_heads,
    int T,
    int start_pos,
    int kv_base_pos,
    int kv_len,
    int sliding_window,
    float softmax_scale) {
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    if (t >= T || h >= local_heads) return;
    const int cur_pos = start_pos + t;
    int j_start = 0;
    if (sliding_window > 0 && cur_pos + 1 > sliding_window) {
        j_start = cur_pos + 1 - sliding_window;
    }
    const size_t row_off = (static_cast<size_t>(h) * T + t) * kv_len;
    const float* s_row = scores_f32 + row_off;
    __nv_bfloat16* p_row = probs_bf16 + row_off;

    float m_local = (threadIdx.x == 0 && learnable_sink != nullptr) ? learnable_sink[h] : -CUDART_INF_F;
    for (int c = threadIdx.x; c < kv_len; c += blockDim.x) {
        const int j = kv_base_pos + c;
        if (j >= j_start && j <= cur_pos) {
            m_local = fmaxf(m_local, s_row[c] * softmax_scale);
        }
    }
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) m_local = fmaxf(m_local, __shfl_xor_sync(0xFFFFFFFFu, m_local, mask));
    __shared__ float s_buf[32];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) s_buf[warp] = m_local;
    __syncthreads();
    if (threadIdx.x == 0) {
        float m = -CUDART_INF_F;
        const int nw = (blockDim.x + 31) >> 5;
        for (int w = 0; w < nw; ++w) m = fmaxf(m, s_buf[w]);
        s_buf[0] = m;
    }
    __syncthreads();
    const float m_max = s_buf[0];

    float l_local = (threadIdx.x == 0 && learnable_sink != nullptr) ? expf(learnable_sink[h] - m_max) : 0.0f;
    for (int c = threadIdx.x; c < kv_len; c += blockDim.x) {
        const int j = kv_base_pos + c;
        if (j >= j_start && j <= cur_pos) {
            l_local += expf(s_row[c] * softmax_scale - m_max);
        }
    }
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) l_local += __shfl_xor_sync(0xFFFFFFFFu, l_local, mask);
    if (lane == 0) s_buf[warp] = l_local;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        const int nw = (blockDim.x + 31) >> 5;
        for (int w = 0; w < nw; ++w) tot += s_buf[w];
        s_buf[0] = (tot > 0.0f) ? (1.0f / tot) : 0.0f;
    }
    __syncthreads();
    const float inv_l = s_buf[0];

    for (int c = threadIdx.x; c < kv_len; c += blockDim.x) {
        const int j = kv_base_pos + c;
        if (j >= j_start && j <= cur_pos) {
            p_row[c] = __float2bfloat16(expf(s_row[c] * softmax_scale - m_max) * inv_l);
        } else {
            p_row[c] = __float2bfloat16(0.0f);
        }
    }
}

/** Dequantizes one `compressed-tensors` symmetric INT4 group-128 weight matrix `[N, K]` to BF16 using 128-bit `uint4` loads. */
__global__ void hy4_ct_int4_dequant_bf16_kernel(
    const uint32_t* __restrict__ packed,
    const __nv_bfloat16* __restrict__ scale,
    __nv_bfloat16* __restrict__ out_bf16,
    int N,
    int K,
    int group_size) {
    const int k_words4 = K >> 5;
    const size_t idx4 = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total4 = static_cast<size_t>(N) * k_words4;
    if (idx4 >= total4) return;
    const int r = static_cast<int>(idx4 / k_words4);
    const int w4_i = static_cast<int>(idx4 % k_words4);
    const int col = w4_i << 5;
    const int n_groups = K / group_size;
    const bool g_ge32 = (group_size >= 32 && (group_size & 31) == 0);
    const float sc_tile = g_ge32
        ? __bfloat162float(scale[static_cast<size_t>(r) * n_groups + ((group_size == 128) ? (col >> 7) : (col / group_size))])
        : 0.0f;
    const uint4 p4 = reinterpret_cast<const uint4*>(packed)[idx4];
    const uint32_t words[4] = {p4.x, p4.y, p4.z, p4.w};
    __nv_bfloat16* dst = out_bf16 + static_cast<size_t>(r) * K + col;
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        const float sc = g_ge32
            ? sc_tile
            : __bfloat162float(scale[static_cast<size_t>(r) * n_groups + ((col + g * 8) / group_size)]);
        const uint32_t word = words[g];
        __nv_bfloat162 out2[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float q0 = static_cast<float>(static_cast<int>((word >> (8 * i)) & 0xFu) - 8) * sc;
            const float q1 = static_cast<float>(static_cast<int>((word >> (8 * i + 4)) & 0xFu) - 8) * sc;
            out2[i] = __floats2bfloat162_rn(q0, q1);
        }
        *reinterpret_cast<float4*>(dst + g * 8) = *reinterpret_cast<const float4*>(out2);
    }
}

/** Gathers rows `src[perm_tok[i], 0..D-1]` into contiguous `dst[i, 0..D-1]` using 128-bit `float4` transfers. */
__global__ void hy4_gather_rows_bf16_kernel(
    const __nv_bfloat16* __restrict__ src,
    const int32_t* __restrict__ perm_tok,
    __nv_bfloat16* __restrict__ dst,
    int n_pairs,
    int D) {
    const int pair = blockIdx.x;
    const int d8 = (blockIdx.y * blockDim.x + threadIdx.x) * 8;
    if (pair >= n_pairs || d8 >= D) return;
    const int tok = perm_tok[pair];
    *reinterpret_cast<float4*>(dst + static_cast<size_t>(pair) * D + d8) =
        *reinterpret_cast<const float4*>(src + static_cast<size_t>(tok) * D + d8);
}

/** Applies clamped SwiGLU to `[m, 2*D]` (`gate` in `[0..D)`, `up` in `[D..2*D)`) writing `[m, D]`. */
__global__ void hy4_clamped_swiglu_rows_bf16_kernel(
    const __nv_bfloat16* __restrict__ gu,
    __nv_bfloat16* __restrict__ out,
    int m,
    int D,
    float limit) {
    const int row = blockIdx.y;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= m || d >= D) return;
    const __nv_bfloat16* rptr = gu + static_cast<size_t>(row) * (2 * D);
    float g = __bfloat162float(rptr[d]);
    float u = __bfloat162float(rptr[D + d]);
    if (limit > 0.0f) {
        if (g > limit) g = limit;
        if (u > limit) u = limit;
        if (u < -limit) u = -limit;
    }
    out[static_cast<size_t>(row) * D + d] = __float2bfloat16((g / (1.0f + expf(-g))) * u);
}

/** Scatter-adds `y_grouped[i, d] * perm_wt[i]` into FP32 `lat_accum[perm_tok[i], d]`. */
__global__ void hy4_scatter_weighted_add_bf16_to_f32_kernel(
    const __nv_bfloat16* __restrict__ y_grouped,
    const int32_t* __restrict__ perm_tok,
    const float* __restrict__ perm_wt,
    Hy4LatFixed* __restrict__ lat_accum,
    int n_pairs,
    int D) {
    const int pair = blockIdx.x;
    const int d = blockIdx.y * blockDim.x + threadIdx.x;
    if (pair >= n_pairs || d >= D) return;
    const int tok = perm_tok[pair];
    const float w = perm_wt[pair];
    const float v = __bfloat162float(y_grouped[static_cast<size_t>(pair) * D + d]);
    hy4_lat_add(lat_accum + static_cast<size_t>(tok) * D + d, v * w);
}

/** Converts the fixed-point latent accumulator to BF16. */
__global__ void hy4_lat_to_bf16_kernel(const Hy4LatFixed* __restrict__ src, __nv_bfloat16* __restrict__ dst, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2bfloat16(hy4_lat_to_f32(src[i]));
}

/** Adds BF16 buffer `b` into `a` in-place. */
__global__ void hy4_add_bf16_kernel(__nv_bfloat16* __restrict__ a, const __nv_bfloat16* __restrict__ b, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) a[i] = __float2bfloat16(__bfloat162float(a[i]) + __bfloat162float(b[i]));
}

/** Fused `T=1` BF16 GEMV reading FP32 input (rounded to BF16 in registers) to eliminate `f32_to_bf16`. */
__global__ void hy4_bf16_gemv_latin_t1_kernel(
    const Hy4LatFixed* __restrict__ x_lat,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    int N,
    int K) {
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * (blockDim.x >> 5) + warp_in_block;
    if (row >= N) return;
    const __nv_bfloat16* wr = w + static_cast<size_t>(row) * K;
    float acc = 0.0f;
    for (int c = lane * 8; c < K; c += 256) {
        const float4 w4 = *reinterpret_cast<const float4*>(wr + c);
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&w4);
        float xl[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) xl[i] = hy4_lat_to_f32(x_lat[c + i]);
        const float2 xf0 = __bfloat1622float2(__floats2bfloat162_rn(xl[0], xl[1]));
        const float2 xf1 = __bfloat1622float2(__floats2bfloat162_rn(xl[2], xl[3]));
        const float2 xf2 = __bfloat1622float2(__floats2bfloat162_rn(xl[4], xl[5]));
        const float2 xf3 = __bfloat1622float2(__floats2bfloat162_rn(xl[6], xl[7]));
        const float2 wf0 = __bfloat1622float2(wp[0]);
        const float2 wf1 = __bfloat1622float2(wp[1]);
        const float2 wf2 = __bfloat1622float2(wp[2]);
        const float2 wf3 = __bfloat1622float2(wp[3]);
        acc = fmaf(wf0.x, xf0.x, fmaf(wf0.y, xf0.y, acc));
        acc = fmaf(wf1.x, xf1.x, fmaf(wf1.y, xf1.y, acc));
        acc = fmaf(wf2.x, xf2.x, fmaf(wf2.y, xf2.y, acc));
        acc = fmaf(wf3.x, xf3.x, fmaf(wf3.y, xf3.y, acc));
    }
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, mask);
    if (lane == 0) y[row] = __float2bfloat16(acc);
}

/** Fused `T=1` 2-rows-per-warp BF16 GEMV accumulating directly into BF16 `y[row] += dot(W[row], x)`. */
__global__ void hy4_bf16_gemv_add_r2_t1_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    int N,
    int K) {
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * (blockDim.x >> 5) + warp_in_block) * 2;
    if (row0 >= N) return;
    const int row1 = row0 + 1;
    const bool has1 = (row1 < N);
    const __nv_bfloat16* wr0 = w + static_cast<size_t>(row0) * K;
    const __nv_bfloat16* wr1 = has1 ? (w + static_cast<size_t>(row1) * K) : wr0;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (int c = lane * 8; c < K; c += 256) {
        const float4 x4 = *reinterpret_cast<const float4*>(x + c);
        const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&x4);
        float2 xf[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) xf[i] = __bfloat1622float2(xp[i]);
        const float4 w0 = *reinterpret_cast<const float4*>(wr0 + c);
        const __nv_bfloat162* wp0 = reinterpret_cast<const __nv_bfloat162*>(&w0);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 wf = __bfloat1622float2(wp0[i]);
            acc0 = fmaf(wf.x, xf[i].x, fmaf(wf.y, xf[i].y, acc0));
        }
        if (has1) {
            const float4 w1 = *reinterpret_cast<const float4*>(wr1 + c);
            const __nv_bfloat162* wp1 = reinterpret_cast<const __nv_bfloat162*>(&w1);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 wf = __bfloat1622float2(wp1[i]);
                acc1 = fmaf(wf.x, xf[i].x, fmaf(wf.y, xf[i].y, acc1));
            }
        }
    }
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, mask);
        acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, mask);
    }
    if (lane == 0) {
        y[row0] = __float2bfloat16(__bfloat162float(y[row0]) + __bfloat162float(__float2bfloat16(acc0)));
        if (has1) y[row1] = __float2bfloat16(__bfloat162float(y[row1]) + __bfloat162float(__float2bfloat16(acc1)));
    }
}

/** Vectorized 128-bit warp-cooperative BF16 GEMV `[1, K] @ [N, K]^T -> [1, N]` (BF16 or FP32 out). */
template <bool OutF32>
__global__ void hy4_bf16_gemv_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    void* __restrict__ y,
    int N,
    int K) {
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * (blockDim.x >> 5) + warp_in_block;
    if (row >= N) return;
    const __nv_bfloat16* wr = w + static_cast<size_t>(row) * K;
    float acc = 0.0f;
    for (int c = lane * 8; c < K; c += 256) {
        const float4 w4 = *reinterpret_cast<const float4*>(wr + c);
        const float4 x4 = *reinterpret_cast<const float4*>(x + c);
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&w4);
        const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&x4);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 wf = __bfloat1622float2(wp[i]);
            const float2 xf = __bfloat1622float2(xp[i]);
            acc = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, acc));
        }
    }
    for (int mask = 16; mask > 0; mask >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, mask);
    if (lane == 0) {
        if constexpr (OutF32) {
            static_cast<float*>(y)[row] = acc;
        } else {
            static_cast<__nv_bfloat16*>(y)[row] = __float2bfloat16(acc);
        }
    }
}

/** Weight-sharing BF16 linear over `kT` rows, bit-identical per row to `hy4_bf16_gemv_kernel` (BF16 or FP32 out). */
template <int kT, bool OutF32>
__global__ void hy4_bf16_linear_batch_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    void* __restrict__ y,
    int N,
    int K) {
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (row >= N) return;
    const __nv_bfloat16* wr = w + static_cast<size_t>(row) * K;
    float acc[kT];
    #pragma unroll
    for (int t = 0; t < kT; ++t) acc[t] = 0.0f;
    for (int c = lane * 8; c < K; c += 256) {
        const float4 w4 = *reinterpret_cast<const float4*>(wr + c);
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&w4);
        float2 wf[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) wf[i] = __bfloat1622float2(wp[i]);
        #pragma unroll
        for (int t = 0; t < kT; ++t) {
            const float4 x4 = *reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * K + c);
            const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&x4);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 xf = __bfloat1622float2(xp[i]);
                acc[t] = fmaf(wf[i].x, xf.x, fmaf(wf[i].y, xf.y, acc[t]));
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < kT; ++t) {
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) acc[t] += __shfl_xor_sync(0xFFFFFFFFu, acc[t], mask);
        if (lane == 0) {
            const size_t o = static_cast<size_t>(t) * N + row;
            if constexpr (OutF32) static_cast<float*>(y)[o] = acc[t];
            else static_cast<__nv_bfloat16*>(y)[o] = __float2bfloat16(acc[t]);
        }
    }
}

/** Single-block FP32 argmax kernel writing winning `(value, index)` pair to device memory. */
__global__ void hy4_argmax_val_idx_f32_kernel(
    const float* __restrict__ logits,
    float* __restrict__ out_val,
    int32_t* __restrict__ out_idx,
    int n,
    int base_offset) {
    float best_v = -CUDART_INF_F;
    int best_i = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = logits[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    __shared__ float s_v[256];
    __shared__ int s_i[256];
    s_v[threadIdx.x] = best_v;
    s_i[threadIdx.x] = best_i;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            if (s_v[threadIdx.x + stride] > s_v[threadIdx.x] ||
                (s_v[threadIdx.x + stride] == s_v[threadIdx.x] && s_i[threadIdx.x + stride] < s_i[threadIdx.x])) {
                s_v[threadIdx.x] = s_v[threadIdx.x + stride];
                s_i[threadIdx.x] = s_i[threadIdx.x + stride];
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        out_val[0] = s_v[0];
        out_idx[0] = s_i[0] + base_offset;
    }
}

/** Single-block FP32 argmax kernel writing winning index `+ base_offset` to `out_idx`. */
__global__ void hy4_argmax_f32_kernel(
    const float* __restrict__ logits,
    int32_t* __restrict__ out_idx,
    int n,
    int base_offset) {
    float best_v = -CUDART_INF_F;
    int best_i = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = logits[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    __shared__ float s_v[256];
    __shared__ int s_i[256];
    s_v[threadIdx.x] = best_v;
    s_i[threadIdx.x] = best_i;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            if (s_v[threadIdx.x + stride] > s_v[threadIdx.x] ||
                (s_v[threadIdx.x + stride] == s_v[threadIdx.x] && s_i[threadIdx.x + stride] < s_i[threadIdx.x])) {
                s_v[threadIdx.x] = s_v[threadIdx.x + stride];
                s_i[threadIdx.x] = s_i[threadIdx.x + stride];
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) out_idx[0] = s_i[0] + base_offset;
}

}
}
