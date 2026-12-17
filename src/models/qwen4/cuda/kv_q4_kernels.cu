#include "models/qwen4/cuda/kv_q4_kernels.cuh"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <float.h>
#include <math.h>

namespace ink {
namespace {

// SPEC-24B Q4_1_G32 KV cache. Every fast path below assumes head_dim == 256:
//   per (token, kv head): 128 packed bytes (8 x uint4, one uint4 per 32-dim group)
//                         + 8 x {scale, min} __half2 (8 x uint32)
// Lane mapping of the GQA-8 / warp kernels: lane owns dims [8*lane, 8*lane+8) ->
//   one uint32 of packed nibbles, group = lane >> 2.

static constexpr int kQ4KvSplitK = 8;
static constexpr float kQ4KvInv15 = 1.0f / 15.0f;
static constexpr float kQ4KvMinScale = 1e-12f;
static constexpr float kQ4KvHalfMax = 65504.0f;

__device__ __forceinline__ float q4kv_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

// Exact uint (0..15) -> float conversion via the 2^23 magic-number trick
__device__ __forceinline__ float q4kv_nib(uint32_t w, int k) {
    return __int_as_float(0x4B000000 | ((w >> (4 * k)) & 0xFu)) - 8388608.0f;
}

// {scale, min} stored as __half2 bit pattern (scale in low 16 bits)
__device__ __forceinline__ float2 q4kv_sm(uint32_t raw) {
    __half2_raw hr;
    hr.x = static_cast<unsigned short>(raw & 0xFFFFu);
    hr.y = static_cast<unsigned short>(raw >> 16);
    return __half22float2(__half2(hr));
}

__device__ __forceinline__ float q4kv_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float q4kv_warp_allsum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float q4kv_block_sum(float v, float* smem) {
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int nwarps = (blockDim.x + 31) >> 5;
    v = q4kv_warp_sum(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    float out = (threadIdx.x < nwarps) ? smem[threadIdx.x] : 0.0f;
    if (wid == 0) out = q4kv_warp_sum(out);
    if (threadIdx.x == 0) smem[0] = out;
    __syncthreads();
    float res = smem[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ void q4kv_apply_rope_pair(
    float& x0, float& x1, int pair_idx, int pos, int rotary_dim, float rope_theta) {
    float freq = exp2f((-2.0f * (float)pair_idx / (float)rotary_dim) * __log2f(rope_theta));
    constexpr double kInvTwoPi = 0.15915494309189533577;
    constexpr double kTwoPi    = 6.28318530717958647693;
    double ang = (double)pos * (double)freq;
    double red = ang - rint(ang * kInvTwoPi) * kTwoPi;
    float s, c;
    __sincosf((float)red, &s, &c);
    float r0 = x0 * c - x1 * s;
    float r1 = x1 * c + x0 * s;
    x0 = r0;
    x1 = r1;
}

// dot(q[0..7], dequant(kw)) = scale * sum(q[k] * nib[k]) + min * sum(q[k])
__device__ __forceinline__ float q4kv_dot8(const float q_reg[8], float q_sum, uint32_t kw, float2 sm) {
    float dq = q_reg[0] * q4kv_nib(kw, 0);
    #pragma unroll
    for (int k = 1; k < 8; ++k) dq = fmaf(q_reg[k], q4kv_nib(kw, k), dq);
    return fmaf(sm.x, dq, sm.y * q_sum);
}

// acc[k] += pv * (nib[k] * scale + min)
__device__ __forceinline__ void q4kv_acc8(float acc[8], float pv, uint32_t vw, float2 sm) {
    const float a = pv * sm.x;
    const float b = pv * sm.y;
    #pragma unroll
    for (int k = 0; k < 8; ++k) acc[k] = fmaf(a, q4kv_nib(vw, k), acc[k] + b);
}

// Dequantize one 32-dim group (16 packed bytes) into 32 BF16 values (4 x uint4)
__device__ __forceinline__ void q4kv_x32_to_bf16(uint4 raw, float2 sm, uint4* dst) {
    const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint4 o;
        __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&o);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float x0 = fmaf(q4kv_nib(w[i], 2 * j),     sm.x, sm.y);
            float x1 = fmaf(q4kv_nib(w[i], 2 * j + 1), sm.x, sm.y);
            ob[j] = __floats2bfloat162_rn(x0, x1);
        }
        dst[i] = o;
    }
}

// Generic per-dimension dequant (any head_dim % 32 == 0)
__device__ __forceinline__ float q4kv_load_dim(
    const uint8_t* __restrict__ cache, const uint32_t* __restrict__ sc,
    size_t sc_idx, int d, int head_dim) {
    uint32_t byte = cache[sc_idx * (size_t)(head_dim >> 1) + (size_t)(d >> 1)];
    uint32_t nib = (d & 1) ? (byte >> 4) : (byte & 0xFu);
    float2 sm = q4kv_sm(sc[sc_idx * (size_t)(head_dim >> 5) + (size_t)(d >> 5)]);
    return fmaf((float)nib, sm.x, sm.y);
}

// Warp-cooperative Q4_1_G32 quantize + store of one 32-dim group.
// The calling warp holds 32 consecutive dims (d = 32*g + lane) of one (token, kv head).
//   cache_tok : packed bytes of this (token, head)  [head_dim / 2]
//   sc_tok    : {scale, min} entries of this (token, head) [head_dim / 32]
__device__ __forceinline__ void q4kv_quant_store_group(
    float val, int d, uint8_t* __restrict__ cache_tok, uint32_t* __restrict__ sc_tok) {
    const int lane = threadIdx.x & 31;
    float mn = val, mx = val;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        mn = fminf(mn, __shfl_xor_sync(0xFFFFFFFFu, mn, off));
        mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
    }
    // FP16-representable min/scale; quantize against the rounded values so the
    // dequantizer (which only sees the FP16 pair) reproduces the same grid.
    mn = fminf(fmaxf(mn, -kQ4KvHalfMax), kQ4KvHalfMax);
    const __half mn_h = __float2half_rn(mn);
    const float mn_f = __half2float(mn_h);
    const float range = fmaxf(mx - mn_f, 0.0f);
    const float sc = fminf(fmaxf(range * kQ4KvInv15, kQ4KvMinScale), kQ4KvHalfMax);
    const __half sc_h = __float2half_rn(sc);
    const float sc_f = __half2float(sc_h);
    // Degenerate group (mx == mn, or scale underflows FP16): q = 0, dequant = mn
    const float inv = (range > 0.0f && sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
    int q = __float2int_rn((val - mn_f) * inv);
    q = min(max(q, 0), 15);
    if (lane == 0) {
        sc_tok[d >> 5] = (uint32_t)__half_as_ushort(sc_h) | ((uint32_t)__half_as_ushort(mn_h) << 16);
    }
    // Pack 8 nibbles (dims 8j..8j+7) into one uint32: nibble k = dim 8j+k
    // (byte i: low nibble = even dim 2i, high nibble = odd dim 2i+1)
    uint32_t w = (uint32_t)q << (4 * (lane & 7));
    w |= __shfl_xor_sync(0xFFFFFFFFu, w, 1);
    w |= __shfl_xor_sync(0xFFFFFFFFu, w, 2);
    w |= __shfl_xor_sync(0xFFFFFFFFu, w, 4);
    if ((lane & 7) == 0) reinterpret_cast<uint32_t*>(cache_tok)[d >> 3] = w;
}

// ===========================================================================
// 1. WRITE KERNELS: Q/K prep + partial RoPE + dynamic Q4_1_G32 K/V cache write
//    (blockDim.x = head_dim; each 32-dim group is exactly one warp)
// ===========================================================================

__device__ __forceinline__ void q4kv_prep_kv_body(
    const __nv_bfloat16* __restrict__ q_proj_out,
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ gate_out,
    uint8_t* __restrict__ k_cache_q4,
    uint8_t* __restrict__ v_cache_q4,
    float* __restrict__ k_scale,
    float* __restrict__ v_scale,
    int tok_idx, int h, int d, int pos,
    int Hq, int Hkv, int head_dim, int rotary_dim,
    float rope_theta, float eps,
    float* smem, float* s_buf) {
    if (h < Hq) {
        size_t in_base = ((size_t)tok_idx * Hq + h) * (2 * head_dim);
        size_t out_base = ((size_t)tok_idx * Hq + h) * head_dim;
        float qv = __bfloat162float(q_proj_out[in_base + d]);
        gate_out[out_base + d] = q_proj_out[in_base + head_dim + d];
        float ss = q4kv_block_sum(qv * qv, smem);
        float inv = rsqrtf(ss / (float)head_dim + eps);
        s_buf[d] = qv * inv * (1.0f + __bfloat162float(q_norm_w[d]));
        __syncthreads();
        int half_r = rotary_dim / 2;
        if (d < half_r) {
            float x0 = s_buf[d];
            float x1 = s_buf[d + half_r];
            q4kv_apply_rope_pair(x0, x1, d, pos, rotary_dim, rope_theta);
            q_out[out_base + d] = __float2bfloat16(x0);
            q_out[out_base + d + half_r] = __float2bfloat16(x1);
        } else if (d >= rotary_dim) {
            q_out[out_base + d] = __float2bfloat16(s_buf[d]);
        }
    } else {
        int kh = h - Hq;
        size_t in_base = ((size_t)tok_idx * Hkv + kh) * head_dim;
        size_t tok_head = (size_t)pos * Hkv + kh;
        uint8_t* k_tok = k_cache_q4 + tok_head * (size_t)(head_dim >> 1);
        uint8_t* v_tok = v_cache_q4 + tok_head * (size_t)(head_dim >> 1);
        uint32_t* ks_tok = reinterpret_cast<uint32_t*>(k_scale) + tok_head * (size_t)(head_dim >> 5);
        uint32_t* vs_tok = reinterpret_cast<uint32_t*>(v_scale) + tok_head * (size_t)(head_dim >> 5);

        // 1. Dynamic per-group asymmetric 4-bit quantization of V (warp shuffles only)
        float vv = __bfloat162float(v_in[in_base + d]);
        q4kv_quant_store_group(vv, d, v_tok, vs_tok);

        // 2. K-norm (1+w) + partial RoPE + per-group asymmetric 4-bit quantization of K
        float kv = __bfloat162float(k_in[in_base + d]);
        float ss = q4kv_block_sum(kv * kv, smem);
        float inv = rsqrtf(ss / (float)head_dim + eps);
        s_buf[d] = kv * inv * (1.0f + __bfloat162float(k_norm_w[d]));
        __syncthreads();
        int half_r = rotary_dim / 2;
        if (d < half_r) {
            float x0 = s_buf[d];
            float x1 = s_buf[d + half_r];
            q4kv_apply_rope_pair(x0, x1, d, pos, rotary_dim, rope_theta);
            s_buf[d] = x0;
            s_buf[d + half_r] = x1;
        }
        __syncthreads();
        q4kv_quant_store_group(s_buf[d], d, k_tok, ks_tok);
    }
}

__global__ void qwen4_attn_qk_prep_q4_kernel(
    const __nv_bfloat16* __restrict__ q_proj_out,
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ gate_out,
    uint8_t* __restrict__ k_cache_q4,
    uint8_t* __restrict__ v_cache_q4,
    float* __restrict__ k_scale,
    float* __restrict__ v_scale,
    int start_pos, int Hq, int Hkv, int head_dim, int rotary_dim,
    float rope_theta, float eps) {
    int t = blockIdx.x;
    int h = blockIdx.y;
    int d = threadIdx.x;
    int pos = start_pos + t;
    __shared__ float smem[32];
    __shared__ float s_buf[256];
    q4kv_prep_kv_body(
        q_proj_out, k_in, v_in, q_norm_w, k_norm_w, q_out, gate_out,
        k_cache_q4, v_cache_q4, k_scale, v_scale,
        t, h, d, pos, Hq, Hkv, head_dim, rotary_dim, rope_theta, eps, smem, s_buf);
}

__global__ void qwen4_attn_qk_prep_decode_q4_dpos_kernel(
    const __nv_bfloat16* __restrict__ q_proj_out,
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ gate_out,
    uint8_t* __restrict__ k_cache_q4,
    uint8_t* __restrict__ v_cache_q4,
    float* __restrict__ k_scale,
    float* __restrict__ v_scale,
    const int32_t* __restrict__ d_pos,
    int Hq, int Hkv, int head_dim, int rotary_dim,
    float rope_theta, float eps) {
    int h = blockIdx.x;
    int d = threadIdx.x;
    int pos = *d_pos;
    __shared__ float smem[32];
    __shared__ float s_buf[256];
    q4kv_prep_kv_body(
        q_proj_out, k_in, v_in, q_norm_w, k_norm_w, q_out, gate_out,
        k_cache_q4, v_cache_q4, k_scale, v_scale,
        0, h, d, pos, Hq, Hkv, head_dim, rotary_dim, rope_theta, eps, smem, s_buf);
}

__global__ void qwen4_attn_qk_prep_q4_dpos_kernel(
    const __nv_bfloat16* __restrict__ q_proj_out,
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ gate_out,
    uint8_t* __restrict__ k_cache_q4,
    uint8_t* __restrict__ v_cache_q4,
    float* __restrict__ k_scale,
    float* __restrict__ v_scale,
    const int32_t* __restrict__ d_pos,
    int Hq, int Hkv, int head_dim, int rotary_dim,
    float rope_theta, float eps) {
    int t = blockIdx.x;
    int h = blockIdx.y;
    int d = threadIdx.x;
    int pos = (*d_pos) + t;
    __shared__ float smem[32];
    __shared__ float s_buf[256];
    q4kv_prep_kv_body(
        q_proj_out, k_in, v_in, q_norm_w, k_norm_w, q_out, gate_out,
        k_cache_q4, v_cache_q4, k_scale, v_scale,
        t, h, d, pos, Hq, Hkv, head_dim, rotary_dim, rope_theta, eps, smem, s_buf);
}

__global__ void qwen4_attn_qk_prep_batch_q4_kernel(
    const __nv_bfloat16* __restrict__ q_proj_out,
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ gate_out,
    uint8_t* const* __restrict__ d_k_caches_q4,
    uint8_t* const* __restrict__ d_v_caches_q4,
    float* const* __restrict__ d_k_scales,
    float* const* __restrict__ d_v_scales,
    int L, const int32_t* __restrict__ d_positions,
    int Hq, int Hkv, int head_dim, int rotary_dim,
    float rope_theta, float eps) {
    int gt = blockIdx.x;
    int b = gt / L;
    int t = gt - b * L;
    int h = blockIdx.y;
    int d = threadIdx.x;
    int pos = d_positions[b] + t;
    __shared__ float smem[32];
    __shared__ float s_buf[256];
    q4kv_prep_kv_body(
        q_proj_out, k_in, v_in, q_norm_w, k_norm_w, q_out, gate_out,
        (h >= Hq) ? d_k_caches_q4[b] : nullptr,
        (h >= Hq) ? d_v_caches_q4[b] : nullptr,
        (h >= Hq) ? d_k_scales[b] : nullptr,
        (h >= Hq) ? d_v_scales[b] : nullptr,
        gt, h, d, pos, Hq, Hkv, head_dim, rotary_dim, rope_theta, eps, smem, s_buf);
}

// ===========================================================================
// 2. SELF-CONTAINED QSA GROUP SCORING & TOP-K KERNELS (exact match to BF16)
// ===========================================================================

__global__ void qwen4_q4kv_qsa_score_groups_wmma_kernel(
    const __nv_bfloat16* __restrict__ idx_q,
    const __nv_bfloat16* __restrict__ comp_k_cache,
    float* __restrict__ scores,
    int T, int start_pos, int num_groups_stride, int compress_ratio) {
    using namespace nvcuda;
    int g0 = blockIdx.x * 16;
    int t0 = blockIdx.y * 4;
    int lane = threadIdx.x;

    __shared__ __nv_bfloat16 s_Q[16 * 128];
    __shared__ __nv_bfloat16 s_K[16 * 128];
    __shared__ float s_S[16 * 16];

    int t_valid = min(4, T - t0);
    int g_valid = min(16, num_groups_stride - g0);
    #pragma unroll
    for (int step = 0; step < 8; ++step) {
        int u = step * 32 + lane;
        int r = u >> 4;
        int d8 = u & 15;
        int dt = r >> 2;
        uint4* dst = reinterpret_cast<uint4*>(s_Q + r * 128 + d8 * 8);
        if (dt < t_valid) {
            *dst = *reinterpret_cast<const uint4*>(idx_q + ((size_t)(t0 + dt) * 4 + (r & 3)) * 128 + d8 * 8);
        } else {
            *dst = make_uint4(0, 0, 0, 0);
        }
    }
    #pragma unroll
    for (int step = 0; step < 8; ++step) {
        int u = step * 32 + lane;
        int r = u >> 4;
        int d8 = u & 15;
        uint4* dst = reinterpret_cast<uint4*>(s_K + r * 128 + d8 * 8);
        if (r < g_valid) {
            *dst = *reinterpret_cast<const uint4*>(comp_k_cache + (size_t)(g0 + r) * 128 + d8 * 8);
        } else {
            *dst = make_uint4(0, 0, 0, 0);
        }
    }
    __syncwarp();

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
    wmma::fill_fragment(acc, 0.0f);
    #pragma unroll
    for (int k = 0; k < 128; k += 16) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> qa;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> kb;
        wmma::load_matrix_sync(qa, s_Q + k, 128);
        wmma::load_matrix_sync(kb, s_K + k, 128);
        wmma::mma_sync(acc, qa, kb, acc);
    }
    wmma::store_matrix_sync(s_S, acc, 16, wmma::mem_row_major);
    __syncwarp();

    const float scale = 0.08838834764831845f;
    for (int idx = lane; idx < 64; idx += 32) {
        int dt = idx >> 4;
        int dg = idx & 15;
        int t = t0 + dt;
        int g = g0 + dg;
        if (t < T && g < num_groups_stride) {
            int complete_groups = (start_pos + t + 1) / compress_ratio;
            if (g >= complete_groups) {
                scores[(size_t)t * num_groups_stride + g] = -FLT_MAX;
            } else {
                float sum = 0.0f;
                #pragma unroll
                for (int h = 0; h < 4; ++h) {
                    float v = s_S[(dt * 4 + h) * 16 + dg];
                    if (v > 0.0f) sum += v;
                }
                scores[(size_t)t * num_groups_stride + g] = sum * scale;
            }
        }
    }
}

__global__ void qwen4_q4kv_qsa_score_groups_kernel(
    const __nv_bfloat16* __restrict__ idx_q,
    const __nv_bfloat16* __restrict__ comp_k_cache,
    float* __restrict__ scores,
    int T, int start_pos, int num_groups_stride, int idx_heads, int idx_dim, int compress_ratio) {
    int t = blockIdx.y;
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    int pos = start_pos + t;
    int complete_groups = (pos + 1) / compress_ratio;
    if (g >= num_groups_stride) return;
    if (g >= complete_groups) {
        scores[(size_t)t * num_groups_stride + g] = -FLT_MAX;
        return;
    }
    const uint4* ck4 = reinterpret_cast<const uint4*>(comp_k_cache + (size_t)g * idx_dim);
    int d8 = idx_dim / 8;
    float total = 0.0f;
    for (int h = 0; h < idx_heads; ++h) {
        const uint4* iq4 = reinterpret_cast<const uint4*>(idx_q + ((size_t)t * idx_heads + h) * idx_dim);
        float dot = 0.0f;
        for (int i = 0; i < d8; ++i) {
            uint4 qv = iq4[i];
            uint4 kv = ck4[i];
            const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qv);
            const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&kv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 qf = __bfloat1622float2(qb[j]);
                float2 kf = __bfloat1622float2(kb[j]);
                dot += qf.x * kf.x + qf.y * kf.y;
            }
        }
        if (dot > 0.0f) total += dot;
    }
    scores[(size_t)t * num_groups_stride + g] = total * rsqrtf((float)idx_dim);
}

__device__ __forceinline__ void q4kv_qsa_topk_row(
    const float* __restrict__ row,
    int32_t* __restrict__ out,
    int complete_groups, int group_budget) {
    if (complete_groups <= group_budget) {
        for (int i = threadIdx.x; i < group_budget; i += blockDim.x) {
            out[i] = (i < complete_groups) ? i : -1;
        }
        return;
    }

    __shared__ float s_val[256];
    __shared__ int32_t s_idx[256];
    const int sink_groups = min(4, complete_groups);
    const int local_start = max(sink_groups, complete_groups - 16);
    const int reserved = sink_groups + (complete_groups - local_start);
    const int rem_budget = max(0, group_budget - reserved);

    float local_min = FLT_MAX, local_max = -FLT_MAX;
    for (int g = sink_groups + threadIdx.x; g < local_start; g += blockDim.x) {
        float v = row[g];
        if (v < local_min) local_min = v;
        if (v > local_max) local_max = v;
    }
    s_val[threadIdx.x] = local_min;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s && s_val[threadIdx.x + s] < s_val[threadIdx.x]) s_val[threadIdx.x] = s_val[threadIdx.x + s];
        __syncthreads();
    }
    float lo = s_val[0];
    __syncthreads();
    s_val[threadIdx.x] = local_max;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s && s_val[threadIdx.x + s] > s_val[threadIdx.x]) s_val[threadIdx.x] = s_val[threadIdx.x + s];
        __syncthreads();
    }
    float hi = s_val[0];
    __syncthreads();

    for (int it = 0; it < 24; ++it) {
        float mid = 0.5f * (lo + hi);
        int cnt = 0;
        for (int g = sink_groups + threadIdx.x; g < local_start; g += blockDim.x) {
            if (row[g] >= mid) ++cnt;
        }
        s_idx[threadIdx.x] = cnt;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (threadIdx.x < s) s_idx[threadIdx.x] += s_idx[threadIdx.x + s];
            __syncthreads();
        }
        if (s_idx[0] >= rem_budget) lo = mid;
        else hi = mid;
        __syncthreads();
    }
    float thresh = lo;

    __shared__ int32_t s_wp;
    __shared__ int32_t s_warp_cnt[8];
    __shared__ int32_t s_warp_off[8];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;

    for (int g = tid; g < sink_groups; g += blockDim.x) {
        if (g < group_budget) out[g] = g;
    }
    const int local_cnt = complete_groups - local_start;
    for (int i = tid; i < local_cnt; i += blockDim.x) {
        int dst = sink_groups + i;
        if (dst < group_budget) out[dst] = local_start + i;
    }
    if (tid == 0) s_wp = min(group_budget, reserved);
    __syncthreads();

    auto select_pass = [&](bool gt_mode) {
        if (s_wp >= group_budget) return;
        for (int chunk_hi = local_start - 1; chunk_hi >= sink_groups; chunk_hi -= 256) {
            int g = chunk_hi - tid;
            bool hit = (g >= sink_groups) && (gt_mode ? (row[g] > thresh) : (row[g] == thresh));
            uint32_t mask = __ballot_sync(0xFFFFFFFFu, hit);
            int in_warp_off = __popc(mask & ((1u << lane) - 1u));
            if (lane == 0) s_warp_cnt[wid] = __popc(mask);
            __syncthreads();
            if (tid == 0) {
                int sum = 0;
                for (int w = 0; w < 8; ++w) {
                    s_warp_off[w] = sum;
                    sum += s_warp_cnt[w];
                }
                s_warp_cnt[0] = sum;
            }
            __syncthreads();
            int base_wp = s_wp;
            if (hit) {
                int dst = base_wp + s_warp_off[wid] + in_warp_off;
                if (dst < group_budget) out[dst] = g;
            }
            __syncthreads();
            if (tid == 0) s_wp = min(group_budget, base_wp + s_warp_cnt[0]);
            __syncthreads();
            if (s_wp >= group_budget) break;
        }
    };
    select_pass(true);
    select_pass(false);
    for (int i = s_wp + tid; i < group_budget; i += blockDim.x) {
        out[i] = -1;
    }
}

__global__ void qwen4_q4kv_qsa_topk_groups_kernel(
    const float* __restrict__ scores,
    int32_t* __restrict__ selected_groups,
    int T, int start_pos, int num_groups_stride, int compress_ratio, int group_budget) {
    int t = blockIdx.x;
    int pos = start_pos + t;
    int complete_groups = (pos + 1) / compress_ratio;
    q4kv_qsa_topk_row(
        scores + (size_t)t * num_groups_stride,
        selected_groups + (size_t)t * group_budget,
        complete_groups, group_budget);
}

__global__ void qwen4_q4kv_qsa_score_groups_dpos_kernel(
    const __nv_bfloat16* __restrict__ idx_q,
    const __nv_bfloat16* __restrict__ comp_k_cache,
    float* __restrict__ scores,
    int T, const int32_t* __restrict__ d_pos, int max_groups_stride,
    int idx_heads, int idx_dim, int compress_ratio, int budget) {
    int start_pos = *d_pos;
    if (start_pos + T <= budget) return;
    int t = blockIdx.y;
    int pos = start_pos + t;
    if (pos + 1 <= budget) return;
    int complete_groups = (pos + 1) / compress_ratio;
    int d8 = idx_dim / 8;
    float inv_sqrt = rsqrtf((float)idx_dim);
    int g_stride = gridDim.x * blockDim.x;
    for (int g = blockIdx.x * blockDim.x + threadIdx.x; g < complete_groups; g += g_stride) {
        const uint4* ck4 = reinterpret_cast<const uint4*>(comp_k_cache + (size_t)g * idx_dim);
        float total = 0.0f;
        for (int h = 0; h < idx_heads; ++h) {
            const uint4* iq4 = reinterpret_cast<const uint4*>(idx_q + ((size_t)t * idx_heads + h) * idx_dim);
            float dot = 0.0f;
            for (int i = 0; i < d8; ++i) {
                uint4 qv = iq4[i];
                uint4 kv = ck4[i];
                const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qv);
                const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&kv);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 qf = __bfloat1622float2(qb[j]);
                    float2 kf = __bfloat1622float2(kb[j]);
                    dot += qf.x * kf.x + qf.y * kf.y;
                }
            }
            if (dot > 0.0f) total += dot;
        }
        scores[(size_t)t * max_groups_stride + g] = total * inv_sqrt;
    }
}

__global__ void qwen4_q4kv_qsa_topk_groups_dpos_kernel(
    const float* __restrict__ scores,
    int32_t* __restrict__ selected_groups,
    int T, const int32_t* __restrict__ d_pos, int max_groups_stride,
    int compress_ratio, int group_budget, int budget) {
    int start_pos = *d_pos;
    if (start_pos + T <= budget) return;
    int t = blockIdx.x;
    int pos = start_pos + t;
    if (pos + 1 <= budget) return;
    int complete_groups = (pos + 1) / compress_ratio;
    q4kv_qsa_topk_row(
        scores + (size_t)t * max_groups_stride,
        selected_groups + (size_t)t * group_budget,
        complete_groups, group_budget);
}

__global__ void qwen4_q4kv_qsa_score_groups_batch_hw128_kernel(
    const __nv_bfloat16* __restrict__ idx_q,
    __nv_bfloat16* const* __restrict__ d_comp_ks,
    float* __restrict__ scores,
    int L, const int32_t* __restrict__ d_positions, int max_groups_stride,
    int idx_heads, int compress_ratio, int budget) {
    int b = blockIdx.y;
    int start_pos = d_positions[b];
    if (start_pos + L <= budget) return;
    int max_pos = start_pos + L - 1;
    int max_complete_groups = (max_pos + 1) / compress_ratio;
    const __nv_bfloat16* comp_k_cache = d_comp_ks[b];

    extern __shared__ __nv_bfloat16 s_idx_q[];
    int total_u4 = L * idx_heads * 16;
    const uint4* g_iq4 = reinterpret_cast<const uint4*>(idx_q + (size_t)(b * L) * idx_heads * 128);
    uint4* s_iq4 = reinterpret_cast<uint4*>(s_idx_q);
    for (int i = threadIdx.x; i < total_u4; i += blockDim.x) {
        s_iq4[i] = g_iq4[i];
    }
    __syncthreads();

    int hw = threadIdx.x >> 4;
    int lane = threadIdx.x & 15;
    unsigned hw_mask = (threadIdx.x & 16) ? 0xFFFF0000u : 0x0000FFFFu;
    int g_stride = gridDim.x * 16;
    float inv_sqrt = rsqrtf(128.0f);

    for (int g = blockIdx.x * 16 + hw; g < max_complete_groups; g += g_stride) {
        uint4 kv = __ldg(reinterpret_cast<const uint4*>(comp_k_cache + (size_t)g * 128 + lane * 8));
        const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&kv);
        float kf[8];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(kb[j]);
            kf[2 * j]     = f.x;
            kf[2 * j + 1] = f.y;
        }
        for (int t = 0; t < L; ++t) {
            int pos = start_pos + t;
            if (pos + 1 <= budget) continue;
            int complete_groups = (pos + 1) / compress_ratio;
            if (g >= complete_groups) continue;
            float total = 0.0f;
            for (int h = 0; h < idx_heads; ++h) {
                uint4 qv = s_iq4[((size_t)t * idx_heads + h) * 16 + lane];
                const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qv);
                float dot = 0.0f;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 qf = __bfloat1622float2(qb[j]);
                    dot = fmaf(qf.x, kf[2 * j], dot);
                    dot = fmaf(qf.y, kf[2 * j + 1], dot);
                }
                dot += __shfl_xor_sync(hw_mask, dot, 8);
                dot += __shfl_xor_sync(hw_mask, dot, 4);
                dot += __shfl_xor_sync(hw_mask, dot, 2);
                dot += __shfl_xor_sync(hw_mask, dot, 1);
                if (dot > 0.0f) total += dot;
            }
            if (lane == 0) {
                scores[(size_t)(b * L + t) * max_groups_stride + g] = total * inv_sqrt;
            }
        }
    }
}

__global__ void qwen4_q4kv_qsa_score_groups_batch_generic_kernel(
    const __nv_bfloat16* __restrict__ idx_q,
    __nv_bfloat16* const* __restrict__ d_comp_ks,
    float* __restrict__ scores,
    int L, const int32_t* __restrict__ d_positions, int max_groups_stride,
    int idx_heads, int idx_dim, int compress_ratio, int budget) {
    int gt = blockIdx.y;
    int b = gt / L;
    int t = gt - b * L;
    int pos = d_positions[b] + t;
    if (pos + 1 <= budget) return;
    int complete_groups = (pos + 1) / compress_ratio;
    const __nv_bfloat16* comp_k_cache = d_comp_ks[b];
    int d8 = idx_dim / 8;
    float inv_sqrt = rsqrtf((float)idx_dim);
    int g_stride = gridDim.x * blockDim.x;
    for (int g = blockIdx.x * blockDim.x + threadIdx.x; g < complete_groups; g += g_stride) {
        const uint4* ck4 = reinterpret_cast<const uint4*>(comp_k_cache + (size_t)g * idx_dim);
        float total = 0.0f;
        for (int h = 0; h < idx_heads; ++h) {
            const uint4* iq4 = reinterpret_cast<const uint4*>(idx_q + ((size_t)gt * idx_heads + h) * idx_dim);
            float dot = 0.0f;
            for (int i = 0; i < d8; ++i) {
                uint4 qv = iq4[i];
                uint4 kv = ck4[i];
                const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qv);
                const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&kv);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 qf = __bfloat1622float2(qb[j]);
                    float2 kf = __bfloat1622float2(kb[j]);
                    dot += qf.x * kf.x + qf.y * kf.y;
                }
            }
            if (dot > 0.0f) total += dot;
        }
        scores[(size_t)gt * max_groups_stride + g] = total * inv_sqrt;
    }
}

__global__ void qwen4_q4kv_qsa_topk_groups_batch_kernel(
    const float* __restrict__ scores,
    int32_t* __restrict__ selected_groups,
    int L, const int32_t* __restrict__ d_positions, int max_groups_stride,
    int compress_ratio, int group_budget, int budget) {
    int gt = blockIdx.x;
    int b = gt / L;
    int t = gt - b * L;
    int pos = d_positions[b] + t;
    if (pos + 1 <= budget) return;
    int complete_groups = (pos + 1) / compress_ratio;
    q4kv_qsa_topk_row(
        scores + (size_t)gt * max_groups_stride,
        selected_groups + (size_t)gt * group_budget,
        complete_groups, group_budget);
}

// ===========================================================================
// 3. READ KERNELS: Q4_1_G32 KV Attention (FP32 accumulation)
// ===========================================================================

// One warp stages one (token, kv head) into shared memory with all 32 lanes busy:
//   lanes  0..7  : 8 x uint4 packed K    lanes 16..23 : 8 x {scale,min} K
//   lanes  8..15 : 8 x uint4 packed V    lanes 24..31 : 8 x {scale,min} V
template <bool kStream>
__device__ __forceinline__ void q4kv_warp_load_token(
    const uint8_t* __restrict__ k_cache, const uint8_t* __restrict__ v_cache,
    const uint32_t* __restrict__ ks, const uint32_t* __restrict__ vs,
    size_t tok_head, uint4* sK, uint4* sV, uint32_t* sKs, uint32_t* sVs, int lane) {
    if (lane < 8) {
        const uint4* src = reinterpret_cast<const uint4*>(k_cache + tok_head * 128) + lane;
        sK[lane] = kStream ? __ldcs(src) : __ldg(src);
    } else if (lane < 16) {
        const uint4* src = reinterpret_cast<const uint4*>(v_cache + tok_head * 128) + (lane - 8);
        sV[lane - 8] = kStream ? __ldcs(src) : __ldg(src);
    } else if (lane < 24) {
        sKs[lane - 16] = __ldg(ks + tok_head * 8 + (lane - 16));
    } else {
        sVs[lane - 24] = __ldg(vs + tok_head * 8 + (lane - 24));
    }
}

__device__ __forceinline__ void q4kv_load_q_reg(
    const __nv_bfloat16* __restrict__ q, size_t q_base, float scale,
    float q_reg[8], float& q_sum) {
    uint4 qv = *reinterpret_cast<const uint4*>(q + q_base);
    const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qv);
    q_sum = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 qf = __bfloat1622float2(qb[j]);
        q_reg[2 * j]     = qf.x * scale;
        q_reg[2 * j + 1] = qf.y * scale;
        q_sum += q_reg[2 * j] + q_reg[2 * j + 1];
    }
}

__device__ __forceinline__ void q4kv_store_gated(
    const __nv_bfloat16* __restrict__ gate, __nv_bfloat16* __restrict__ out,
    size_t q_base, const float acc[8], float l_i) {
    float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    uint4 gv = *reinterpret_cast<const uint4*>(gate + q_base);
    const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&gv);
    uint4 ov;
    __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ov);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 gf = __bfloat1622float2(gb[j]);
        float o0 = acc[2 * j]     * inv_l * q4kv_sigmoid(gf.x);
        float o1 = acc[2 * j + 1] * inv_l * q4kv_sigmoid(gf.y);
        ob[j] = __floats2bfloat162_rn(o0, o1);
    }
    *reinterpret_cast<uint4*>(out + q_base) = ov;
}

// GQA-8 block (256 threads = 8 warps = 8 Q heads): stage up to 4 KV tokens and fold them
// into the per-warp online softmax state (one rescale per group).
__device__ __forceinline__ void q4kv_gqa8_process_group4(
    const uint8_t* __restrict__ k_cache, const uint8_t* __restrict__ v_cache,
    const uint32_t* __restrict__ ks, const uint32_t* __restrict__ vs,
    int base_p, int valid_cnt, int Hkv, int hkv,
    uint4 (*s_K)[8], uint4 (*s_V)[8], uint32_t (*s_ks)[8], uint32_t (*s_vs)[8],
    const float q_reg[8], float q_sum, float& m_i, float& l_i, float acc[8]) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (wid < valid_cnt) {
        size_t th = (size_t)(base_p + wid) * Hkv + hkv;
        q4kv_warp_load_token<false>(k_cache, v_cache, ks, vs, th,
                                    s_K[wid], s_V[wid], s_ks[wid], s_vs[wid], lane);
    }
    __syncthreads();

    float dots[4];
    float g_max = -FLT_MAX;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        if (r < valid_cnt) {
            uint32_t kw = reinterpret_cast<const uint32_t*>(s_K[r])[lane];
            float dot = q4kv_dot8(q_reg, q_sum, kw, q4kv_sm(s_ks[r][lane >> 2]));
            dot = q4kv_warp_allsum(dot);
            dots[r] = dot;
            g_max = fmaxf(g_max, dot);
        } else {
            dots[r] = -FLT_MAX;
        }
    }

    float m_new = fmaxf(m_i, g_max);
    float alpha = (m_i > -1e30f) ? __expf(m_i - m_new) : 0.0f;
    l_i *= alpha;
    #pragma unroll
    for (int j = 0; j < 8; ++j) acc[j] *= alpha;
    m_i = m_new;

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        if (r < valid_cnt) {
            float p = __expf(dots[r] - m_new);
            l_i += p;
            uint32_t vw = reinterpret_cast<const uint32_t*>(s_V[r])[lane];
            q4kv_acc8(acc, p, vw, q4kv_sm(s_vs[r][lane >> 2]));
        }
    }
    __syncthreads();
}

// GQA-8 block: stage up to 8 KV tokens (one per warp) and fold them token by token.
template <bool kStream>
__device__ __forceinline__ void q4kv_gqa8_process_block8(
    const uint8_t* __restrict__ k_cache, const uint8_t* __restrict__ v_cache,
    const uint32_t* __restrict__ ks, const uint32_t* __restrict__ vs,
    int base_p, int n_tok, int Hkv, int hkv,
    uint4 (*s_K)[8], uint4 (*s_V)[8], uint32_t (*s_ks)[8], uint32_t (*s_vs)[8],
    const float q_reg[8], float q_sum, float& m_i, float& l_i, float acc[8]) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (wid < n_tok) {
        size_t th = (size_t)(base_p + wid) * Hkv + hkv;
        q4kv_warp_load_token<kStream>(k_cache, v_cache, ks, vs, th,
                                      s_K[wid], s_V[wid], s_ks[wid], s_vs[wid], lane);
    }
    __syncthreads();
    for (int ti = 0; ti < n_tok; ++ti) {
        uint32_t kw = reinterpret_cast<const uint32_t*>(s_K[ti])[lane];
        float dot = q4kv_dot8(q_reg, q_sum, kw, q4kv_sm(s_ks[ti][lane >> 2]));
        dot = q4kv_warp_allsum(dot);
        float m_new = fmaxf(m_i, dot);
        float alpha = (m_i > -1e30f) ? expf(m_i - m_new) : 0.0f;
        float p = expf(dot - m_new);
        l_i = l_i * alpha + p;
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[j] *= alpha;
        uint32_t vw = reinterpret_cast<const uint32_t*>(s_V[ti])[lane];
        q4kv_acc8(acc, p, vw, q4kv_sm(s_vs[ti][lane >> 2]));
        m_i = m_new;
    }
    __syncthreads();
}

// WMMA BF16 Tensor Core Dense Causal Prefill over a Q4 KV cache (head_dim = 256)
// Grid: ((T + 15) / 16, Hq), Block: 128 threads (4 warps)
// Each thread dequantizes exactly one 32-dim group (uint4 + {scale,min}) per tile.
__global__ void qwen4_dense_attn_prefill_q4_wmma_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ gate,
    const uint8_t* __restrict__ k_cache_q4,
    const uint8_t* __restrict__ v_cache_q4,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    __nv_bfloat16* __restrict__ out,
    int T, int start_pos, int Hq, int Hkv, int head_dim) {
    using namespace nvcuda;
    int tb = blockIdx.x * 16;
    int hq = blockIdx.y;
    int hkv = hq / (Hq / Hkv);
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int t_valid = min(16, T - tb);
    if (t_valid <= 0) return;

    const uint32_t* ks = reinterpret_cast<const uint32_t*>(k_scale);
    const uint32_t* vs = reinterpret_cast<const uint32_t*>(v_scale);
    float scale = rsqrtf((float)head_dim);

    __shared__ __nv_bfloat16 s_Q[16 * 256];
    __shared__ __nv_bfloat16 s_KV[16 * 256];
    __shared__ float s_S[4][256];
    __shared__ __nv_bfloat16 s_P[16 * 16];
    __shared__ float s_m[16];
    __shared__ float s_l[16];
    __shared__ float s_alpha[16];
    __shared__ float s_O[16 * 256];

    for (int idx = tid; idx < 16 * 32; idx += 128) {
        int r = idx >> 5;
        int c8 = idx & 31;
        uint4* dst = reinterpret_cast<uint4*>(s_Q + r * 256 + c8 * 8);
        if (r < t_valid) {
            *dst = *reinterpret_cast<const uint4*>(
                q + ((size_t)(tb + r) * Hq + hq) * 256 + c8 * 8);
        } else {
            *dst = make_uint4(0, 0, 0, 0);
        }
    }
    for (int i = tid; i < 16 * 256; i += 128) s_O[i] = 0.0f;
    if (tid < 16) {
        s_m[tid] = -FLT_MAX;
        s_l[tid] = 0.0f;
    }
    __syncthreads();

    int max_kv_pos = start_pos + tb + t_valid - 1;
    for (int kv0 = 0; kv0 <= max_kv_pos; kv0 += 16) {
        int kv_valid = min(16, max_kv_pos - kv0 + 1);
        // Load + dequantize K tile [16, 256]: 16 tokens x 8 groups = 128 groups (1 per thread)
        for (int idx = tid; idx < 16 * 8; idx += 128) {
            int c = idx >> 3;
            int g = idx & 7;
            uint4* dst = reinterpret_cast<uint4*>(s_KV + c * 256 + g * 32);
            if (c < kv_valid) {
                size_t th = (size_t)(kv0 + c) * Hkv + hkv;
                uint4 raw = __ldg(reinterpret_cast<const uint4*>(k_cache_q4 + th * 128) + g);
                q4kv_x32_to_bf16(raw, q4kv_sm(__ldg(ks + th * 8 + g)), dst);
            } else {
                dst[0] = make_uint4(0, 0, 0, 0);
                dst[1] = make_uint4(0, 0, 0, 0);
                dst[2] = make_uint4(0, 0, 0, 0);
                dst[3] = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        wmma::fragment<wmma::accumulator, 16, 16, 16, float> s_acc;
        wmma::fill_fragment(s_acc, 0.0f);
        int d_start = wid * 64;
        for (int k = 0; k < 64; k += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> qa;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> kb;
            wmma::load_matrix_sync(qa, s_Q + d_start + k, 256);
            wmma::load_matrix_sync(kb, s_KV + d_start + k, 256);
            wmma::mma_sync(s_acc, qa, kb, s_acc);
        }
        wmma::store_matrix_sync(s_S[wid], s_acc, 16, wmma::mem_row_major);
        __syncthreads();

        for (int i = tid; i < 256; i += 128) {
            int r = i >> 4;
            int c = i & 15;
            int q_pos = start_pos + tb + r;
            int k_pos = kv0 + c;
            if (r < t_valid && c < kv_valid && k_pos <= q_pos) {
                float sum = s_S[0][i] + s_S[1][i] + s_S[2][i] + s_S[3][i];
                s_S[0][i] = sum * scale;
            } else {
                s_S[0][i] = -FLT_MAX;
            }
        }
        __syncthreads();

        if (tid < 16) {
            int r = tid;
            float m_old = s_m[r];
            float m_new = m_old;
            for (int c = 0; c < 16; ++c) m_new = fmaxf(m_new, s_S[0][r * 16 + c]);
            float alpha = (m_old > -1e30f) ? expf(m_old - m_new) : 0.0f;
            float l_sum = 0.0f;
            for (int c = 0; c < 16; ++c) {
                float v = s_S[0][r * 16 + c];
                float p = (v > -1e30f) ? expf(v - m_new) : 0.0f;
                s_P[r * 16 + c] = __float2bfloat16(p);
                l_sum += p;
            }
            s_m[r] = m_new;
            s_l[r] = s_l[r] * alpha + l_sum;
            s_alpha[r] = alpha;
        }
        __syncthreads();

        // Load + dequantize V tile [16, 256]
        for (int idx = tid; idx < 16 * 8; idx += 128) {
            int c = idx >> 3;
            int g = idx & 7;
            uint4* dst = reinterpret_cast<uint4*>(s_KV + c * 256 + g * 32);
            if (c < kv_valid) {
                size_t th = (size_t)(kv0 + c) * Hkv + hkv;
                uint4 raw = __ldg(reinterpret_cast<const uint4*>(v_cache_q4 + th * 128) + g);
                q4kv_x32_to_bf16(raw, q4kv_sm(__ldg(vs + th * 8 + g)), dst);
            } else {
                dst[0] = make_uint4(0, 0, 0, 0);
                dst[1] = make_uint4(0, 0, 0, 0);
                dst[2] = make_uint4(0, 0, 0, 0);
                dst[3] = make_uint4(0, 0, 0, 0);
            }
        }
        for (int i = tid; i < 16 * 256; i += 128) {
            int r = i >> 8;
            s_O[i] *= s_alpha[r];
        }
        __syncthreads();

        wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> pa;
        wmma::load_matrix_sync(pa, s_P, 16);
        for (int j = 0; j < 4; ++j) {
            int d0 = wid * 64 + j * 16;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> vb;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> o_acc;
            wmma::load_matrix_sync(vb, s_KV + d0, 256);
            wmma::load_matrix_sync(o_acc, s_O + d0, 256, wmma::mem_row_major);
            wmma::mma_sync(o_acc, pa, vb, o_acc);
            wmma::store_matrix_sync(s_O + d0, o_acc, 256, wmma::mem_row_major);
        }
        __syncthreads();
    }

    for (int i = tid; i < t_valid * 256; i += 128) {
        int r = i >> 8;
        int d = i & 255;
        float inv_l = (s_l[r] > 0.0f) ? (1.0f / s_l[r]) : 0.0f;
        size_t o_off = ((size_t)(tb + r) * Hq + hq) * 256 + d;
        float g_val = q4kv_sigmoid(__bfloat162float(gate[o_off]));
        out[o_off] = __float2bfloat16(s_O[i] * inv_l * g_val);
    }
}

// GQA-8 Q4 Sparse/Dense Attention for Prefill & Eager Decode
// (head_dim=256, compress_ratio=4, Hq == Hkv * 8)
// Grid: (T, Hkv), Block: 256 threads (8 warps = 8 Q heads sharing 1 KV head)
__global__ void qwen4_sparse_attn_prefill_q4_gqa8_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ gate,
    const uint8_t* __restrict__ k_cache_q4,
    const uint8_t* __restrict__ v_cache_q4,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    const int32_t* __restrict__ selected_groups,
    __nv_bfloat16* __restrict__ out,
    int start_pos, int Hq, int Hkv, int compress_ratio, int group_budget) {
    const int t = blockIdx.x;
    const int hkv = blockIdx.y;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int hq = hkv * 8 + wid;
    const int pos = start_pos + t;
    const uint32_t* ks = reinterpret_cast<const uint32_t*>(k_scale);
    const uint32_t* vs = reinterpret_cast<const uint32_t*>(v_scale);

    size_t q_base = ((size_t)t * Hq + hq) * 256 + lane * 8;
    float q_reg[8], q_sum;
    q4kv_load_q_reg(q, q_base, rsqrtf(256.0f), q_reg, q_sum);

    __shared__ uint4 s_K[4][8];
    __shared__ uint4 s_V[4][8];
    __shared__ uint32_t s_ks[4][8];
    __shared__ uint32_t s_vs[4][8];

    float m_i = -FLT_MAX;
    float l_i = 0.0f;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    if (selected_groups == nullptr || (pos + 1) <= group_budget * compress_ratio) {
        int n_blks = (pos + 4) / 4;
        for (int b = 0; b < n_blks; ++b) {
            int base_p = b * 4;
            q4kv_gqa8_process_group4(k_cache_q4, v_cache_q4, ks, vs, base_p, min(4, pos + 1 - base_p),
                                     Hkv, hkv, s_K, s_V, s_ks, s_vs, q_reg, q_sum, m_i, l_i, acc);
        }
    } else {
        const int32_t* grps = selected_groups + (size_t)t * group_budget;
        for (int gi = 0; gi < group_budget; ++gi) {
            int32_t g = grps[gi];
            if (g < 0) continue;
            int base_p = g * compress_ratio;
            int valid_cnt = min(4, pos + 1 - base_p);
            if (valid_cnt > 0) {
                q4kv_gqa8_process_group4(k_cache_q4, v_cache_q4, ks, vs, base_p, valid_cnt,
                                         Hkv, hkv, s_K, s_V, s_ks, s_vs, q_reg, q_sum, m_i, l_i, acc);
            }
        }
        int complete_groups = (pos + 1) / compress_ratio;
        int tail_start = complete_groups * compress_ratio;
        int tail_cnt = pos + 1 - tail_start;
        if (tail_cnt > 0) {
            q4kv_gqa8_process_group4(k_cache_q4, v_cache_q4, ks, vs, tail_start, tail_cnt,
                                     Hkv, hkv, s_K, s_V, s_ks, s_vs, q_reg, q_sum, m_i, l_i, acc);
        }
    }

    q4kv_store_gated(gate, out, q_base, acc, l_i);
}

// Generic fallback sparse/dense Q4 attention for arbitrary head_dim (% 32 == 0) / Hq / Hkv
__global__ void qwen4_sparse_attn_q4_generic_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ gate,
    const uint8_t* __restrict__ k_cache_q4,
    const uint8_t* __restrict__ v_cache_q4,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    const int32_t* __restrict__ selected_groups,
    __nv_bfloat16* __restrict__ out,
    int start_pos, int Hq, int Hkv, int head_dim,
    int compress_ratio, int group_budget) {
    int t = blockIdx.x;
    int hq = blockIdx.y;
    int hkv = hq / (Hq / Hkv);
    int d = threadIdx.x;
    int pos = start_pos + t;
    float scale = rsqrtf((float)head_dim);
    const uint32_t* ks = reinterpret_cast<const uint32_t*>(k_scale);
    const uint32_t* vs = reinterpret_cast<const uint32_t*>(v_scale);

    size_t q_base = ((size_t)t * Hq + hq) * head_dim;
    float q_val = __bfloat162float(q[q_base + d]) * scale;

    __shared__ float smem[32];
    float m_i = -FLT_MAX;
    float l_i = 0.0f;
    float acc = 0.0f;

    auto attend_token = [&](int kv_pos) {
        size_t th = (size_t)kv_pos * Hkv + hkv;
        float k_val = q4kv_load_dim(k_cache_q4, ks, th, d, head_dim);
        float score = q4kv_block_sum(q_val * k_val, smem);
        float m_new = fmaxf(m_i, score);
        float alpha = (m_i > -1e30f) ? expf(m_i - m_new) : 0.0f;
        float p = expf(score - m_new);
        l_i = l_i * alpha + p;
        float v_val = q4kv_load_dim(v_cache_q4, vs, th, d, head_dim);
        acc = acc * alpha + p * v_val;
        m_i = m_new;
    };

    if (selected_groups == nullptr || (pos + 1) <= group_budget * compress_ratio) {
        for (int kv_pos = 0; kv_pos <= pos; ++kv_pos) attend_token(kv_pos);
    } else {
        const int32_t* grps = selected_groups + (size_t)t * group_budget;
        for (int gi = 0; gi < group_budget; ++gi) {
            int32_t g = grps[gi];
            if (g < 0) continue;
            int base_p = g * compress_ratio;
            for (int r = 0; r < compress_ratio; ++r) {
                int kv_pos = base_p + r;
                if (kv_pos <= pos) attend_token(kv_pos);
            }
        }
        int complete_groups = (pos + 1) / compress_ratio;
        int tail_start = complete_groups * compress_ratio;
        for (int kv_pos = tail_start; kv_pos <= pos; ++kv_pos) attend_token(kv_pos);
    }

    float o_val = (l_i > 0.0f) ? (acc / l_i) : 0.0f;
    float g_val = q4kv_sigmoid(__bfloat162float(gate[q_base + d]));
    out[q_base + d] = __float2bfloat16(o_val * g_val);
}

// GQA-8 Split-K FlashDecoding Q4 kernel (dpos, dense <= budget and sparse > budget)
// Grid: (T, Hkv, S=8), Block: 256 threads
__global__ void qwen4_sparse_attn_splitk_q4_dpos_kernel(
    const __nv_bfloat16* __restrict__ q,
    const uint8_t* __restrict__ k_cache_q4,
    const uint8_t* __restrict__ v_cache_q4,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    const int32_t* __restrict__ selected_groups,
    float* __restrict__ part_o,
    float* __restrict__ part_ml,
    const int32_t* __restrict__ d_pos,
    int Hq, int Hkv, int compress_ratio, int group_budget, int budget) {
    const int t = blockIdx.x;
    const int hkv = blockIdx.y;
    const int s = blockIdx.z;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int hq = hkv * 8 + wid;
    const int pos = (*d_pos) + t;
    const uint32_t* ks = reinterpret_cast<const uint32_t*>(k_scale);
    const uint32_t* vs = reinterpret_cast<const uint32_t*>(v_scale);

    size_t q_base = ((size_t)t * Hq + hq) * 256 + lane * 8;
    float q_reg[8], q_sum;
    q4kv_load_q_reg(q, q_base, rsqrtf(256.0f), q_reg, q_sum);

    __shared__ uint4 s_K[4][8];
    __shared__ uint4 s_V[4][8];
    __shared__ uint32_t s_ks[4][8];
    __shared__ uint32_t s_vs[4][8];

    float m_i = -FLT_MAX;
    float l_i = 0.0f;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    if ((pos + 1) <= budget) {
        int n_blks = (pos + 4) / 4;
        int b_start = (n_blks * s) / kQ4KvSplitK;
        int b_end   = (n_blks * (s + 1)) / kQ4KvSplitK;
        for (int b = b_start; b < b_end; ++b) {
            int base_p = b * 4;
            q4kv_gqa8_process_group4(k_cache_q4, v_cache_q4, ks, vs, base_p, min(4, pos + 1 - base_p),
                                     Hkv, hkv, s_K, s_V, s_ks, s_vs, q_reg, q_sum, m_i, l_i, acc);
        }
    } else {
        const int32_t* grps = selected_groups + (size_t)t * group_budget;
        int gi_start = (group_budget * s) / kQ4KvSplitK;
        int gi_end   = (group_budget * (s + 1)) / kQ4KvSplitK;
        for (int gi = gi_start; gi < gi_end; ++gi) {
            int32_t g = grps[gi];
            if (g < 0) continue;
            int base_p = g * compress_ratio;
            int valid_cnt = min(4, pos + 1 - base_p);
            if (valid_cnt > 0) {
                q4kv_gqa8_process_group4(k_cache_q4, v_cache_q4, ks, vs, base_p, valid_cnt,
                                         Hkv, hkv, s_K, s_V, s_ks, s_vs, q_reg, q_sum, m_i, l_i, acc);
            }
        }
        if (s == kQ4KvSplitK - 1) {
            int complete_groups = (pos + 1) / compress_ratio;
            int tail_start = complete_groups * compress_ratio;
            int tail_cnt = pos + 1 - tail_start;
            if (tail_cnt > 0) {
                q4kv_gqa8_process_group4(k_cache_q4, v_cache_q4, ks, vs, tail_start, tail_cnt,
                                         Hkv, hkv, s_K, s_V, s_ks, s_vs, q_reg, q_sum, m_i, l_i, acc);
            }
        }
    }

    size_t ml_idx = (((size_t)t * Hq + hq) * kQ4KvSplitK + s) * 2;
    if (lane == 0) {
        part_ml[ml_idx]     = m_i;
        part_ml[ml_idx + 1] = l_i;
    }
    size_t o_base = (((size_t)t * Hq + hq) * kQ4KvSplitK + s) * 256 + lane * 8;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        part_o[o_base + j] = acc[j];
    }
}

// Split-K merge + sigmoid gate (identical d_part_o / d_part_ml layout to the FP8 path)
__global__ void qwen4_q4_splitk_reduce_kernel(
    const float* __restrict__ part_o,
    const float* __restrict__ part_ml,
    const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16* __restrict__ out,
    int Hq) {
    const int t = blockIdx.x;
    const int hq = blockIdx.y;
    const int d = threadIdx.x;

    float m_max = -FLT_MAX;
    float m_arr[kQ4KvSplitK], l_arr[kQ4KvSplitK];
    size_t ml_base = ((size_t)t * Hq + hq) * kQ4KvSplitK * 2;
    #pragma unroll
    for (int s = 0; s < kQ4KvSplitK; ++s) {
        m_arr[s] = part_ml[ml_base + s * 2];
        l_arr[s] = part_ml[ml_base + s * 2 + 1];
        if (l_arr[s] > 0.0f && m_arr[s] > m_max) m_max = m_arr[s];
    }
    float l_tot = 0.0f;
    float o_acc = 0.0f;
    size_t o_base = ((size_t)t * Hq + hq) * kQ4KvSplitK * 256 + d;
    #pragma unroll
    for (int s = 0; s < kQ4KvSplitK; ++s) {
        if (l_arr[s] > 0.0f) {
            float w = expf(m_arr[s] - m_max);
            l_tot += w * l_arr[s];
            o_acc += w * part_o[o_base + (size_t)s * 256];
        }
    }
    float o_val = (l_tot > 0.0f) ? (o_acc / l_tot) : 0.0f;
    size_t q_base = ((size_t)t * Hq + hq) * 256 + d;
    float g_val = q4kv_sigmoid(__bfloat162float(gate[q_base]));
    out[q_base] = __float2bfloat16(o_val * g_val);
}

__global__ void qwen4_sparse_attn_q4_dpos_generic_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ gate,
    const uint8_t* __restrict__ k_cache_q4,
    const uint8_t* __restrict__ v_cache_q4,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    const int32_t* __restrict__ selected_groups,
    __nv_bfloat16* __restrict__ out,
    const int32_t* __restrict__ d_pos,
    int Hq, int Hkv, int head_dim, int compress_ratio, int group_budget, int budget) {
    int t = blockIdx.x;
    int hq = blockIdx.y;
    int hkv = hq / (Hq / Hkv);
    int d = threadIdx.x;
    int pos = (*d_pos) + t;
    float scale = rsqrtf((float)head_dim);
    const uint32_t* ks = reinterpret_cast<const uint32_t*>(k_scale);
    const uint32_t* vs = reinterpret_cast<const uint32_t*>(v_scale);

    size_t q_base = ((size_t)t * Hq + hq) * head_dim;
    float q_val = __bfloat162float(q[q_base + d]) * scale;

    __shared__ float smem[32];
    float m_i = -FLT_MAX, l_i = 0.0f, acc = 0.0f;

    auto attend_token = [&](int kv_pos) {
        size_t th = (size_t)kv_pos * Hkv + hkv;
        float k_val = q4kv_load_dim(k_cache_q4, ks, th, d, head_dim);
        float score = q4kv_block_sum(q_val * k_val, smem);
        float m_new = fmaxf(m_i, score);
        float alpha = (m_i > -1e30f) ? expf(m_i - m_new) : 0.0f;
        float p = expf(score - m_new);
        l_i = l_i * alpha + p;
        float v_val = q4kv_load_dim(v_cache_q4, vs, th, d, head_dim);
        acc = acc * alpha + p * v_val;
        m_i = m_new;
    };

    if ((pos + 1) <= budget) {
        for (int kv_pos = 0; kv_pos <= pos; ++kv_pos) attend_token(kv_pos);
    } else {
        const int32_t* grps = selected_groups + (size_t)t * group_budget;
        for (int gi = 0; gi < group_budget; ++gi) {
            int32_t g = grps[gi];
            if (g < 0) continue;
            int base_p = g * compress_ratio;
            for (int r = 0; r < compress_ratio; ++r) {
                int kv_pos = base_p + r;
                if (kv_pos <= pos) attend_token(kv_pos);
            }
        }
        int complete_groups = (pos + 1) / compress_ratio;
        int tail_start = complete_groups * compress_ratio;
        for (int kv_pos = tail_start; kv_pos <= pos; ++kv_pos) attend_token(kv_pos);
    }

    float o_val = (l_i > 0.0f) ? (acc / l_i) : 0.0f;
    float g_val = q4kv_sigmoid(__bfloat162float(gate[q_base + d]));
    out[q_base + d] = __float2bfloat16(o_val * g_val);
}

// GQA-8 Dense Q4 Attention (dpos, T >= 1, head_dim=256, Hq == Hkv * 8)
// Grid: (T, Hkv), Block: 256 threads; 8 warps stage 8 tokens (K, V, scales) per pass.
__global__ void qwen4_dense_attn_q4_gqa8_dpos_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ gate,
    const uint8_t* __restrict__ k_cache_q4,
    const uint8_t* __restrict__ v_cache_q4,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    __nv_bfloat16* __restrict__ out,
    const int32_t* __restrict__ d_pos,
    int Hq, int Hkv) {
    const int t = blockIdx.x;
    const int hkv = blockIdx.y;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int hq = hkv * 8 + wid;
    const int pos = (*d_pos) + t;
    const int kv_len = pos + 1;
    const uint32_t* ks = reinterpret_cast<const uint32_t*>(k_scale);
    const uint32_t* vs = reinterpret_cast<const uint32_t*>(v_scale);

    size_t q_base = ((size_t)t * Hq + hq) * 256 + lane * 8;
    float q_reg[8], q_sum;
    q4kv_load_q_reg(q, q_base, rsqrtf(256.0f), q_reg, q_sum);

    __shared__ uint4 s_K[8][8];
    __shared__ uint4 s_V[8][8];
    __shared__ uint32_t s_ks[8][8];
    __shared__ uint32_t s_vs[8][8];

    float m_i = -FLT_MAX;
    float l_i = 0.0f;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int base_p = 0; base_p < kv_len; base_p += 8) {
        q4kv_gqa8_process_block8<false>(k_cache_q4, v_cache_q4, ks, vs, base_p, min(8, kv_len - base_p),
                                        Hkv, hkv, s_K, s_V, s_ks, s_vs, q_reg, q_sum, m_i, l_i, acc);
    }

    q4kv_store_gated(gate, out, q_base, acc, l_i);
}

__global__ void qwen4_dense_attn_q4_dpos_generic_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ gate,
    const uint8_t* __restrict__ k_cache_q4,
    const uint8_t* __restrict__ v_cache_q4,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    __nv_bfloat16* __restrict__ out,
    const int32_t* __restrict__ d_pos,
    int Hq, int Hkv, int head_dim) {
    int t = blockIdx.x;
    int hq = blockIdx.y;
    int hkv = hq / (Hq / Hkv);
    int d = threadIdx.x;
    int pos = (*d_pos) + t;
    float scale = rsqrtf((float)head_dim);
    const uint32_t* ks = reinterpret_cast<const uint32_t*>(k_scale);
    const uint32_t* vs = reinterpret_cast<const uint32_t*>(v_scale);

    size_t q_base = ((size_t)t * Hq + hq) * head_dim;
    float q_val = __bfloat162float(q[q_base + d]) * scale;

    __shared__ float smem[32];
    float m_i = -FLT_MAX, l_i = 0.0f, acc = 0.0f;
    for (int kv_pos = 0; kv_pos <= pos; ++kv_pos) {
        size_t th = (size_t)kv_pos * Hkv + hkv;
        float k_val = q4kv_load_dim(k_cache_q4, ks, th, d, head_dim);
        float score = q4kv_block_sum(q_val * k_val, smem);
        float m_new = fmaxf(m_i, score);
        float alpha = (m_i > -1e30f) ? expf(m_i - m_new) : 0.0f;
        float p = expf(score - m_new);
        l_i = l_i * alpha + p;
        float v_val = q4kv_load_dim(v_cache_q4, vs, th, d, head_dim);
        acc = acc * alpha + p * v_val;
        m_i = m_new;
    }
    float o_val = (l_i > 0.0f) ? (acc / l_i) : 0.0f;
    float g_val = q4kv_sigmoid(__bfloat162float(gate[q_base + d]));
    out[q_base + d] = __float2bfloat16(o_val * g_val);
}

// ===========================================================================
// 4. BATCHED MULTI-SLOT Q4 ATTENTION KERNELS
// ===========================================================================

// Batched Split-K (8 splits) GQA-8 Q4 Dense Attention
// Grid: (B * L, Hkv, 8), Block: 256 threads
__global__ void qwen4_dense_attn_batch_splitk_q4_gqa8_kernel(
    const __nv_bfloat16* __restrict__ q,
    uint8_t* const* __restrict__ d_k_caches_q4,
    uint8_t* const* __restrict__ d_v_caches_q4,
    float* const* __restrict__ d_k_scales,
    float* const* __restrict__ d_v_scales,
    float* __restrict__ part_o,
    float* __restrict__ part_ml,
    int L, const int32_t* __restrict__ d_positions,
    int Hq, int Hkv) {
    constexpr int HD = 256;
    constexpr int SPLITS = kQ4KvSplitK;
    int gt = blockIdx.x;
    int b = gt / L;
    int t = gt - b * L;
    int hkv = blockIdx.y;
    int sp = blockIdx.z;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int hq = hkv * 8 + wid;

    int total_len = d_positions[b] + t + 1;
    int chunk = (total_len + SPLITS - 1) / SPLITS;
    int kv_start = sp * chunk;
    int kv_end = min(total_len, kv_start + chunk);

    size_t ml_off = ((size_t)gt * Hq + hq) * SPLITS + sp;
    if (kv_start >= kv_end) {
        if (lane == 0) {
            part_ml[ml_off * 2 + 0] = -FLT_MAX;
            part_ml[ml_off * 2 + 1] = 0.0f;
        }
        return;
    }

    const uint8_t* k_cache_q4 = d_k_caches_q4[b];
    const uint8_t* v_cache_q4 = d_v_caches_q4[b];
    const uint32_t* ks = reinterpret_cast<const uint32_t*>(d_k_scales[b]);
    const uint32_t* vs = reinterpret_cast<const uint32_t*>(d_v_scales[b]);

    size_t q_base = ((size_t)gt * Hq + hq) * HD + lane * 8;
    float q_reg[8], q_sum;
    q4kv_load_q_reg(q, q_base, rsqrtf((float)HD), q_reg, q_sum);

    float m_i = -FLT_MAX;
    float l_i = 0.0f;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    __shared__ uint4 s_K[8][8];
    __shared__ uint4 s_V[8][8];
    __shared__ uint32_t s_ks[8][8];
    __shared__ uint32_t s_vs[8][8];

    for (int base_p = kv_start; base_p < kv_end; base_p += 8) {
        q4kv_gqa8_process_block8<true>(k_cache_q4, v_cache_q4, ks, vs, base_p, min(8, kv_end - base_p),
                                       Hkv, hkv, s_K, s_V, s_ks, s_vs, q_reg, q_sum, m_i, l_i, acc);
    }

    float* po = part_o + ml_off * HD + lane * 8;
    #pragma unroll
    for (int j = 0; j < 8; ++j) po[j] = acc[j];
    if (lane == 0) {
        part_ml[ml_off * 2 + 0] = m_i;
        part_ml[ml_off * 2 + 1] = l_i;
    }
}

// Batched Split-K warp-per-split Q4 Dense Attention (non-GQA8 head_dim=256)
// Grid: (B * L, Hq, 8), Block: 32 threads
__global__ void qwen4_dense_attn_batch_splitk_q4_warp_kernel(
    const __nv_bfloat16* __restrict__ q,
    uint8_t* const* __restrict__ d_k_caches_q4,
    uint8_t* const* __restrict__ d_v_caches_q4,
    float* const* __restrict__ d_k_scales,
    float* const* __restrict__ d_v_scales,
    float* __restrict__ part_o,
    float* __restrict__ part_ml,
    int L, const int32_t* __restrict__ d_positions,
    int Hq, int Hkv) {
    constexpr int HD = 256;
    constexpr int SPLITS = kQ4KvSplitK;
    int gt = blockIdx.x;
    int hq = blockIdx.y;
    int sp = blockIdx.z;
    int lane = threadIdx.x;

    int b = gt / L;
    int t = gt - b * L;
    int pos = d_positions[b] + t;
    int kv_len = pos + 1;
    int chunk = (kv_len + SPLITS - 1) / SPLITS;
    int kv_start = sp * chunk;
    int kv_end = min(kv_len, kv_start + chunk);

    size_t ml_off = ((size_t)gt * Hq + hq) * SPLITS + sp;
    if (kv_start >= kv_end) {
        if (lane == 0) {
            part_ml[ml_off * 2 + 0] = -FLT_MAX;
            part_ml[ml_off * 2 + 1] = 0.0f;
        }
        return;
    }

    int hkv = hq / (Hq / Hkv);
    const uint8_t* k_cache_q4 = d_k_caches_q4[b];
    const uint8_t* v_cache_q4 = d_v_caches_q4[b];
    const uint32_t* ks = reinterpret_cast<const uint32_t*>(d_k_scales[b]);
    const uint32_t* vs = reinterpret_cast<const uint32_t*>(d_v_scales[b]);

    size_t q_base = ((size_t)gt * Hq + hq) * HD + lane * 8;
    float q_reg[8], q_sum;
    q4kv_load_q_reg(q, q_base, rsqrtf((float)HD), q_reg, q_sum);

    float m_i = -FLT_MAX;
    float l_i = 0.0f;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int kv_pos = kv_start; kv_pos < kv_end; ++kv_pos) {
        size_t th = (size_t)kv_pos * Hkv + hkv;
        uint32_t kw = __ldg(reinterpret_cast<const uint32_t*>(k_cache_q4 + th * 128) + lane);
        uint32_t vw = __ldg(reinterpret_cast<const uint32_t*>(v_cache_q4 + th * 128) + lane);
        float2 ksm = q4kv_sm(__ldg(ks + th * 8 + (lane >> 2)));
        float2 vsm = q4kv_sm(__ldg(vs + th * 8 + (lane >> 2)));
        float dot = q4kv_warp_allsum(q4kv_dot8(q_reg, q_sum, kw, ksm));
        float m_new = fmaxf(m_i, dot);
        float alpha = (m_i > -1e30f) ? expf(m_i - m_new) : 0.0f;
        float p = expf(dot - m_new);
        l_i = l_i * alpha + p;
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[j] *= alpha;
        q4kv_acc8(acc, p, vw, vsm);
        m_i = m_new;
    }

    float* po = part_o + ml_off * HD + lane * 8;
    #pragma unroll
    for (int j = 0; j < 8; ++j) po[j] = acc[j];
    if (lane == 0) {
        part_ml[ml_off * 2 + 0] = m_i;
        part_ml[ml_off * 2 + 1] = l_i;
    }
}

__global__ void qwen4_dense_attn_batch_q4_generic_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ gate,
    uint8_t* const* __restrict__ d_k_caches_q4,
    uint8_t* const* __restrict__ d_v_caches_q4,
    float* const* __restrict__ d_k_scales,
    float* const* __restrict__ d_v_scales,
    __nv_bfloat16* __restrict__ out,
    int L, const int32_t* __restrict__ d_positions,
    int Hq, int Hkv, int head_dim) {
    int gt = blockIdx.x;
    int b = gt / L;
    int t = gt - b * L;
    int hq = blockIdx.y;
    int hkv = hq / (Hq / Hkv);
    int d = threadIdx.x;
    int pos = d_positions[b] + t;
    const uint8_t* k_cache_q4 = d_k_caches_q4[b];
    const uint8_t* v_cache_q4 = d_v_caches_q4[b];
    const uint32_t* ks = reinterpret_cast<const uint32_t*>(d_k_scales[b]);
    const uint32_t* vs = reinterpret_cast<const uint32_t*>(d_v_scales[b]);
    float scale = rsqrtf((float)head_dim);

    size_t q_base = ((size_t)gt * Hq + hq) * head_dim;
    float q_val = __bfloat162float(q[q_base + d]) * scale;

    __shared__ float smem[32];
    float m_i = -FLT_MAX, l_i = 0.0f, acc = 0.0f;
    for (int kv_pos = 0; kv_pos <= pos; ++kv_pos) {
        size_t th = (size_t)kv_pos * Hkv + hkv;
        float k_val = q4kv_load_dim(k_cache_q4, ks, th, d, head_dim);
        float score = q4kv_block_sum(q_val * k_val, smem);
        float m_new = fmaxf(m_i, score);
        float alpha = (m_i > -1e30f) ? expf(m_i - m_new) : 0.0f;
        float p = expf(score - m_new);
        l_i = l_i * alpha + p;
        float v_val = q4kv_load_dim(v_cache_q4, vs, th, d, head_dim);
        acc = acc * alpha + p * v_val;
        m_i = m_new;
    }
    float o_val = (l_i > 0.0f) ? (acc / l_i) : 0.0f;
    float g_val = q4kv_sigmoid(__bfloat162float(gate[q_base + d]));
    out[q_base + d] = __float2bfloat16(o_val * g_val);
}

// Batched GQA-8 Split-K Q4 Sparse/Dense QSA FlashDecoding
// Grid: (B * L, Hkv, S=8), Block: 256 threads
__global__ void qwen4_sparse_attn_splitk_batch_q4_kernel(
    const __nv_bfloat16* __restrict__ q,
    uint8_t* const* __restrict__ d_k_caches_q4,
    uint8_t* const* __restrict__ d_v_caches_q4,
    float* const* __restrict__ d_k_scales,
    float* const* __restrict__ d_v_scales,
    const int32_t* __restrict__ selected_groups,
    float* __restrict__ part_o,
    float* __restrict__ part_ml,
    int L, const int32_t* __restrict__ d_positions,
    int Hq, int Hkv, int compress_ratio, int group_budget, int budget) {
    const int gt = blockIdx.x;
    const int b = gt / L;
    const int t = gt - b * L;
    const int hkv = blockIdx.y;
    const int s = blockIdx.z;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int hq = hkv * 8 + wid;
    const int pos = d_positions[b] + t;

    const uint8_t* k_cache_q4 = d_k_caches_q4[b];
    const uint8_t* v_cache_q4 = d_v_caches_q4[b];
    const uint32_t* ks = reinterpret_cast<const uint32_t*>(d_k_scales[b]);
    const uint32_t* vs = reinterpret_cast<const uint32_t*>(d_v_scales[b]);

    size_t q_base = ((size_t)gt * Hq + hq) * 256 + lane * 8;
    float q_reg[8], q_sum;
    q4kv_load_q_reg(q, q_base, rsqrtf(256.0f), q_reg, q_sum);

    __shared__ uint4 s_K[4][8];
    __shared__ uint4 s_V[4][8];
    __shared__ uint32_t s_ks[4][8];
    __shared__ uint32_t s_vs[4][8];

    float m_i = -FLT_MAX;
    float l_i = 0.0f;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    if ((pos + 1) <= budget) {
        int n_blks = (pos + 4) / 4;
        int b_start = (n_blks * s) / kQ4KvSplitK;
        int b_end   = (n_blks * (s + 1)) / kQ4KvSplitK;
        for (int bi = b_start; bi < b_end; ++bi) {
            int base_p = bi * 4;
            q4kv_gqa8_process_group4(k_cache_q4, v_cache_q4, ks, vs, base_p, min(4, pos + 1 - base_p),
                                     Hkv, hkv, s_K, s_V, s_ks, s_vs, q_reg, q_sum, m_i, l_i, acc);
        }
    } else {
        const int32_t* grps = selected_groups + (size_t)gt * group_budget;
        int gi_start = (group_budget * s) / kQ4KvSplitK;
        int gi_end   = (group_budget * (s + 1)) / kQ4KvSplitK;
        for (int gi = gi_start; gi < gi_end; ++gi) {
            int32_t g = grps[gi];
            if (g < 0) continue;
            int base_p = g * compress_ratio;
            int valid_cnt = min(4, pos + 1 - base_p);
            if (valid_cnt > 0) {
                q4kv_gqa8_process_group4(k_cache_q4, v_cache_q4, ks, vs, base_p, valid_cnt,
                                         Hkv, hkv, s_K, s_V, s_ks, s_vs, q_reg, q_sum, m_i, l_i, acc);
            }
        }
        if (s == kQ4KvSplitK - 1) {
            int complete_groups = (pos + 1) / compress_ratio;
            int tail_start = complete_groups * compress_ratio;
            int tail_cnt = pos + 1 - tail_start;
            if (tail_cnt > 0) {
                q4kv_gqa8_process_group4(k_cache_q4, v_cache_q4, ks, vs, tail_start, tail_cnt,
                                         Hkv, hkv, s_K, s_V, s_ks, s_vs, q_reg, q_sum, m_i, l_i, acc);
            }
        }
    }

    size_t ml_idx = (((size_t)gt * Hq + hq) * kQ4KvSplitK + s) * 2;
    if (lane == 0) {
        part_ml[ml_idx]     = m_i;
        part_ml[ml_idx + 1] = l_i;
    }
    size_t o_base = (((size_t)gt * Hq + hq) * kQ4KvSplitK + s) * 256 + lane * 8;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        part_o[o_base + j] = acc[j];
    }
}

__global__ void qwen4_sparse_attn_batch_q4_generic_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ gate,
    uint8_t* const* __restrict__ d_k_caches_q4,
    uint8_t* const* __restrict__ d_v_caches_q4,
    float* const* __restrict__ d_k_scales,
    float* const* __restrict__ d_v_scales,
    const int32_t* __restrict__ selected_groups,
    __nv_bfloat16* __restrict__ out,
    int L, const int32_t* __restrict__ d_positions,
    int Hq, int Hkv, int head_dim, int compress_ratio, int group_budget, int budget) {
    int gt = blockIdx.x;
    int b = gt / L;
    int t = gt - b * L;
    int hq = blockIdx.y;
    int hkv = hq / (Hq / Hkv);
    int d = threadIdx.x;
    int pos = d_positions[b] + t;
    const uint8_t* k_cache_q4 = d_k_caches_q4[b];
    const uint8_t* v_cache_q4 = d_v_caches_q4[b];
    const uint32_t* ks = reinterpret_cast<const uint32_t*>(d_k_scales[b]);
    const uint32_t* vs = reinterpret_cast<const uint32_t*>(d_v_scales[b]);
    float scale = rsqrtf((float)head_dim);

    size_t q_base = ((size_t)gt * Hq + hq) * head_dim;
    float q_val = __bfloat162float(q[q_base + d]) * scale;

    __shared__ float smem[32];
    float m_i = -FLT_MAX, l_i = 0.0f, acc = 0.0f;

    auto attend_token = [&](int kv_pos) {
        size_t th = (size_t)kv_pos * Hkv + hkv;
        float k_val = q4kv_load_dim(k_cache_q4, ks, th, d, head_dim);
        float score = q4kv_block_sum(q_val * k_val, smem);
        float m_new = fmaxf(m_i, score);
        float alpha = (m_i > -1e30f) ? expf(m_i - m_new) : 0.0f;
        float p = expf(score - m_new);
        l_i = l_i * alpha + p;
        float v_val = q4kv_load_dim(v_cache_q4, vs, th, d, head_dim);
        acc = acc * alpha + p * v_val;
        m_i = m_new;
    };

    if ((pos + 1) <= budget) {
        for (int kv_pos = 0; kv_pos <= pos; ++kv_pos) attend_token(kv_pos);
    } else {
        const int32_t* grps = selected_groups + (size_t)gt * group_budget;
        for (int gi = 0; gi < group_budget; ++gi) {
            int32_t g = grps[gi];
            if (g < 0) continue;
            int base_p = g * compress_ratio;
            for (int r = 0; r < compress_ratio; ++r) {
                int kv_pos = base_p + r;
                if (kv_pos <= pos) attend_token(kv_pos);
            }
        }
        int complete_groups = (pos + 1) / compress_ratio;
        int tail_start = complete_groups * compress_ratio;
        for (int kv_pos = tail_start; kv_pos <= pos; ++kv_pos) attend_token(kv_pos);
    }

    float o_val = (l_i > 0.0f) ? (acc / l_i) : 0.0f;
    float g_val = q4kv_sigmoid(__bfloat162float(gate[q_base + d]));
    out[q_base + d] = __float2bfloat16(o_val * g_val);
}

} // anonymous namespace

// ===========================================================================
// 5. PUBLIC LAUNCHERS
// ===========================================================================

void launch_qwen4_attn_qk_prep_and_cache_q4(
    const __nv_bfloat16* q_proj_out, const __nv_bfloat16* k_in, const __nv_bfloat16* v_in,
    const __nv_bfloat16* q_norm_w, const __nv_bfloat16* k_norm_w,
    __nv_bfloat16* q_out, __nv_bfloat16* gate_out,
    uint8_t* k_cache_q4, uint8_t* v_cache_q4,
    float* k_scale, float* v_scale,
    int T, int start_pos, int Hq, int Hkv, int head_dim, int rotary_dim,
    float rope_theta, float eps, cudaStream_t stream) {
    dim3 grid(T, Hq + Hkv);
    qwen4_attn_qk_prep_q4_kernel<<<grid, head_dim, 0, stream>>>(
        q_proj_out, k_in, v_in, q_norm_w, k_norm_w,
        q_out, gate_out, k_cache_q4, v_cache_q4, k_scale, v_scale,
        start_pos, Hq, Hkv, head_dim, rotary_dim, rope_theta, eps);
}

void launch_qwen4_attn_qk_prep_decode_q4_dpos(
    const __nv_bfloat16* q_proj_out, const __nv_bfloat16* k_in, const __nv_bfloat16* v_in,
    const __nv_bfloat16* q_norm_w, const __nv_bfloat16* k_norm_w,
    __nv_bfloat16* q_out, __nv_bfloat16* gate_out,
    uint8_t* k_cache_q4, uint8_t* v_cache_q4,
    float* k_scale, float* v_scale,
    const int32_t* d_pos, int Hq, int Hkv, int head_dim, int rotary_dim,
    float rope_theta, float eps, cudaStream_t stream) {
    qwen4_attn_qk_prep_decode_q4_dpos_kernel<<<Hq + Hkv, head_dim, 0, stream>>>(
        q_proj_out, k_in, v_in, q_norm_w, k_norm_w,
        q_out, gate_out, k_cache_q4, v_cache_q4, k_scale, v_scale,
        d_pos, Hq, Hkv, head_dim, rotary_dim, rope_theta, eps);
}

void launch_qwen4_attn_qk_prep_q4_dpos(
    const __nv_bfloat16* q_proj_out, const __nv_bfloat16* k_in, const __nv_bfloat16* v_in,
    const __nv_bfloat16* q_norm_w, const __nv_bfloat16* k_norm_w,
    __nv_bfloat16* q_out, __nv_bfloat16* gate_out,
    uint8_t* k_cache_q4, uint8_t* v_cache_q4,
    float* k_scale, float* v_scale,
    int T, const int32_t* d_pos, int Hq, int Hkv, int head_dim, int rotary_dim,
    float rope_theta, float eps, cudaStream_t stream) {
    qwen4_attn_qk_prep_q4_dpos_kernel<<<dim3(T, Hq + Hkv), head_dim, 0, stream>>>(
        q_proj_out, k_in, v_in, q_norm_w, k_norm_w,
        q_out, gate_out, k_cache_q4, v_cache_q4, k_scale, v_scale,
        d_pos, Hq, Hkv, head_dim, rotary_dim, rope_theta, eps);
}

void launch_qwen4_attn_qk_prep_batch_q4(
    const __nv_bfloat16* q_proj_out, const __nv_bfloat16* k_in, const __nv_bfloat16* v_in,
    const __nv_bfloat16* q_norm_w, const __nv_bfloat16* k_norm_w,
    __nv_bfloat16* q_out, __nv_bfloat16* gate_out,
    uint8_t* const* d_k_caches_q4, uint8_t* const* d_v_caches_q4,
    float* const* d_k_scales, float* const* d_v_scales,
    int B, int L, const int32_t* d_positions,
    int Hq, int Hkv, int head_dim, int rotary_dim, float rope_theta, float eps,
    cudaStream_t stream) {
    qwen4_attn_qk_prep_batch_q4_kernel<<<dim3(B * L, Hq + Hkv), head_dim, 0, stream>>>(
        q_proj_out, k_in, v_in, q_norm_w, k_norm_w, q_out, gate_out,
        d_k_caches_q4, d_v_caches_q4, d_k_scales, d_v_scales,
        L, d_positions, Hq, Hkv, head_dim, rotary_dim, rope_theta, eps);
}

void launch_qwen4_sparse_attn_q4(
    const __nv_bfloat16* q, const __nv_bfloat16* gate,
    const uint8_t* k_cache_q4, const uint8_t* v_cache_q4,
    const float* k_scale, const float* v_scale,
    const __nv_bfloat16* idx_q, const __nv_bfloat16* comp_k_cache,
    float* d_group_scores, int32_t* d_selected_groups,
    __nv_bfloat16* out,
    int T, int start_pos, int Hq, int Hkv, int head_dim,
    int idx_heads, int idx_dim, int compress_ratio, int budget,
    cudaStream_t stream) {
    int max_pos = start_pos + T - 1;
    int group_budget = budget / compress_ratio;

    // Fast path: split straddling chunk so [0 .. budget) uses dense WMMA
    if (start_pos < budget && max_pos + 1 > budget && head_dim == 256) {
        int dense_T = budget - start_pos;
        if (dense_T >= 16) {
            dim3 fgrid((dense_T + 15) / 16, Hq);
            qwen4_dense_attn_prefill_q4_wmma_kernel<<<fgrid, 128, 0, stream>>>(
                q, gate, k_cache_q4, v_cache_q4, k_scale, v_scale, out,
                dense_T, start_pos, Hq, Hkv, head_dim);
            q      += (size_t)dense_T * Hq * head_dim;
            gate   += (size_t)dense_T * Hq * head_dim;
            out    += (size_t)dense_T * Hq * head_dim;
            idx_q  += (size_t)dense_T * idx_heads * idx_dim;
            start_pos += dense_T;
            T         -= dense_T;
            if (T <= 0) return;
        }
    }

    const int32_t* sel_ptr = nullptr;
    if (max_pos + 1 > budget) {
        int max_groups = (max_pos + 1) / compress_ratio;
        if (idx_heads == 4 && idx_dim == 128 && T >= 4) {
            dim3 sgrid((max_groups + 15) / 16, (T + 3) / 4);
            qwen4_q4kv_qsa_score_groups_wmma_kernel<<<sgrid, 32, 0, stream>>>(
                idx_q, comp_k_cache, d_group_scores, T, start_pos, max_groups, compress_ratio);
        } else {
            int threads = 128;
            dim3 sgrid((max_groups + threads - 1) / threads, T);
            qwen4_q4kv_qsa_score_groups_kernel<<<sgrid, threads, 0, stream>>>(
                idx_q, comp_k_cache, d_group_scores, T, start_pos, max_groups,
                idx_heads, idx_dim, compress_ratio);
        }
        qwen4_q4kv_qsa_topk_groups_kernel<<<T, 256, 0, stream>>>(
            d_group_scores, d_selected_groups, T, start_pos, max_groups, compress_ratio, group_budget);
        sel_ptr = d_selected_groups;
    } else if (T >= 16 && head_dim == 256) {
        dim3 fgrid((T + 15) / 16, Hq);
        qwen4_dense_attn_prefill_q4_wmma_kernel<<<fgrid, 128, 0, stream>>>(
            q, gate, k_cache_q4, v_cache_q4, k_scale, v_scale, out,
            T, start_pos, Hq, Hkv, head_dim);
        return;
    }

    if (head_dim == 256 && compress_ratio == 4 && Hq == Hkv * 8) {
        qwen4_sparse_attn_prefill_q4_gqa8_kernel<<<dim3(T, Hkv), 256, 0, stream>>>(
            q, gate, k_cache_q4, v_cache_q4, k_scale, v_scale, sel_ptr, out,
            start_pos, Hq, Hkv, compress_ratio, group_budget);
    } else {
        qwen4_sparse_attn_q4_generic_kernel<<<dim3(T, Hq), head_dim, 0, stream>>>(
            q, gate, k_cache_q4, v_cache_q4, k_scale, v_scale, sel_ptr, out,
            start_pos, Hq, Hkv, head_dim, compress_ratio, group_budget);
    }
}

void launch_qwen4_sparse_attn_q4_dpos(
    const __nv_bfloat16* q, const __nv_bfloat16* gate,
    const uint8_t* k_cache_q4, const uint8_t* v_cache_q4,
    const float* k_scale, const float* v_scale,
    const __nv_bfloat16* idx_q, const __nv_bfloat16* comp_k_cache,
    float* d_group_scores, int32_t* d_selected_groups,
    float* d_part_o, float* d_part_ml,
    __nv_bfloat16* out,
    int T, const int32_t* d_pos, int max_groups_stride, int Hq, int Hkv, int head_dim,
    int idx_heads, int idx_dim, int compress_ratio, int budget,
    cudaStream_t stream) {
    int group_budget = budget / compress_ratio;
    qwen4_q4kv_qsa_score_groups_dpos_kernel<<<dim3(64, T), 128, 0, stream>>>(
        idx_q, comp_k_cache, d_group_scores, T, d_pos, max_groups_stride,
        idx_heads, idx_dim, compress_ratio, budget);
    qwen4_q4kv_qsa_topk_groups_dpos_kernel<<<T, 256, 0, stream>>>(
        d_group_scores, d_selected_groups, T, d_pos, max_groups_stride,
        compress_ratio, group_budget, budget);
    if (d_part_o && d_part_ml && head_dim == 256 && compress_ratio == 4 && Hq == Hkv * 8) {
        qwen4_sparse_attn_splitk_q4_dpos_kernel<<<dim3(T, Hkv, kQ4KvSplitK), 256, 0, stream>>>(
            q, k_cache_q4, v_cache_q4, k_scale, v_scale, d_selected_groups,
            d_part_o, d_part_ml, d_pos, Hq, Hkv, compress_ratio, group_budget, budget);
        qwen4_q4_splitk_reduce_kernel<<<dim3(T, Hq), 256, 0, stream>>>(
            d_part_o, d_part_ml, gate, out, Hq);
    } else {
        qwen4_sparse_attn_q4_dpos_generic_kernel<<<dim3(T, Hq), head_dim, 0, stream>>>(
            q, gate, k_cache_q4, v_cache_q4, k_scale, v_scale, d_selected_groups,
            out, d_pos, Hq, Hkv, head_dim, compress_ratio, group_budget, budget);
    }
}

void launch_qwen4_dense_attn_decode_q4_dpos(
    const __nv_bfloat16* q, const __nv_bfloat16* gate,
    const uint8_t* k_cache_q4, const uint8_t* v_cache_q4,
    const float* k_scale, const float* v_scale,
    __nv_bfloat16* out, const int32_t* d_pos, int Hq, int Hkv, int head_dim,
    cudaStream_t stream) {
    if (head_dim == 256 && Hq == Hkv * 8) {
        qwen4_dense_attn_q4_gqa8_dpos_kernel<<<dim3(1, Hkv), 256, 0, stream>>>(
            q, gate, k_cache_q4, v_cache_q4, k_scale, v_scale, out, d_pos, Hq, Hkv);
    } else {
        qwen4_dense_attn_q4_dpos_generic_kernel<<<dim3(1, Hq), head_dim, 0, stream>>>(
            q, gate, k_cache_q4, v_cache_q4, k_scale, v_scale, out, d_pos, Hq, Hkv, head_dim);
    }
}

void launch_qwen4_dense_attn_q4_dpos(
    const __nv_bfloat16* q, const __nv_bfloat16* gate,
    const uint8_t* k_cache_q4, const uint8_t* v_cache_q4,
    const float* k_scale, const float* v_scale,
    __nv_bfloat16* out, int T, const int32_t* d_pos, int Hq, int Hkv, int head_dim,
    cudaStream_t stream) {
    if (head_dim == 256 && Hq == Hkv * 8) {
        qwen4_dense_attn_q4_gqa8_dpos_kernel<<<dim3(T, Hkv), 256, 0, stream>>>(
            q, gate, k_cache_q4, v_cache_q4, k_scale, v_scale, out, d_pos, Hq, Hkv);
    } else {
        qwen4_dense_attn_q4_dpos_generic_kernel<<<dim3(T, Hq), head_dim, 0, stream>>>(
            q, gate, k_cache_q4, v_cache_q4, k_scale, v_scale, out, d_pos, Hq, Hkv, head_dim);
    }
}

void launch_qwen4_dense_attn_batch_q4(
    const __nv_bfloat16* q, const __nv_bfloat16* gate,
    uint8_t* const* d_k_caches_q4, uint8_t* const* d_v_caches_q4,
    float* const* d_k_scales, float* const* d_v_scales,
    float* d_part_o, float* d_part_ml,
    __nv_bfloat16* out, int B, int L, const int32_t* d_positions,
    int Hq, int Hkv, int head_dim, cudaStream_t stream) {
    if (head_dim == 256 && d_part_o && d_part_ml) {
        if (Hq == Hkv * 8) {
            qwen4_dense_attn_batch_splitk_q4_gqa8_kernel<<<dim3(B * L, Hkv, kQ4KvSplitK), 256, 0, stream>>>(
                q, d_k_caches_q4, d_v_caches_q4, d_k_scales, d_v_scales,
                d_part_o, d_part_ml, L, d_positions, Hq, Hkv);
        } else {
            qwen4_dense_attn_batch_splitk_q4_warp_kernel<<<dim3(B * L, Hq, kQ4KvSplitK), 32, 0, stream>>>(
                q, d_k_caches_q4, d_v_caches_q4, d_k_scales, d_v_scales,
                d_part_o, d_part_ml, L, d_positions, Hq, Hkv);
        }
        qwen4_q4_splitk_reduce_kernel<<<dim3(B * L, Hq), 256, 0, stream>>>(
            d_part_o, d_part_ml, gate, out, Hq);
        return;
    }
    qwen4_dense_attn_batch_q4_generic_kernel<<<dim3(B * L, Hq), head_dim, 0, stream>>>(
        q, gate, d_k_caches_q4, d_v_caches_q4, d_k_scales, d_v_scales,
        out, L, d_positions, Hq, Hkv, head_dim);
}

void launch_qwen4_sparse_attn_batch_q4(
    const __nv_bfloat16* q, const __nv_bfloat16* gate,
    uint8_t* const* d_k_caches_q4, uint8_t* const* d_v_caches_q4,
    float* const* d_k_scales, float* const* d_v_scales,
    const __nv_bfloat16* idx_q, __nv_bfloat16* const* d_comp_ks,
    float* d_group_scores, int32_t* d_selected_groups,
    float* d_part_o, float* d_part_ml,
    __nv_bfloat16* out,
    int B, int L, const int32_t* d_positions, int max_groups_stride,
    int Hq, int Hkv, int head_dim,
    int idx_heads, int idx_dim, int compress_ratio, int budget,
    cudaStream_t stream) {
    const int T = B * L;
    int group_budget = budget / compress_ratio;
    size_t smem_bytes = (size_t)L * idx_heads * 128 * sizeof(__nv_bfloat16);
    if (idx_dim == 128 && smem_bytes <= 48 * 1024) {
        qwen4_q4kv_qsa_score_groups_batch_hw128_kernel<<<dim3(32, B), 256, smem_bytes, stream>>>(
            idx_q, d_comp_ks, d_group_scores, L, d_positions, max_groups_stride,
            idx_heads, compress_ratio, budget);
    } else {
        qwen4_q4kv_qsa_score_groups_batch_generic_kernel<<<dim3(64, T), 128, 0, stream>>>(
            idx_q, d_comp_ks, d_group_scores, L, d_positions, max_groups_stride,
            idx_heads, idx_dim, compress_ratio, budget);
    }
    qwen4_q4kv_qsa_topk_groups_batch_kernel<<<T, 256, 0, stream>>>(
        d_group_scores, d_selected_groups, L, d_positions, max_groups_stride,
        compress_ratio, group_budget, budget);
    if (d_part_o && d_part_ml && head_dim == 256 && compress_ratio == 4 && Hq == Hkv * 8) {
        qwen4_sparse_attn_splitk_batch_q4_kernel<<<dim3(T, Hkv, kQ4KvSplitK), 256, 0, stream>>>(
            q, d_k_caches_q4, d_v_caches_q4, d_k_scales, d_v_scales,
            d_selected_groups, d_part_o, d_part_ml, L, d_positions,
            Hq, Hkv, compress_ratio, group_budget, budget);
        qwen4_q4_splitk_reduce_kernel<<<dim3(T, Hq), 256, 0, stream>>>(
            d_part_o, d_part_ml, gate, out, Hq);
    } else {
        qwen4_sparse_attn_batch_q4_generic_kernel<<<dim3(T, Hq), head_dim, 0, stream>>>(
            q, gate, d_k_caches_q4, d_v_caches_q4, d_k_scales, d_v_scales,
            d_selected_groups, out, L, d_positions,
            Hq, Hkv, head_dim, compress_ratio, group_budget, budget);
    }
}

} // namespace ink
