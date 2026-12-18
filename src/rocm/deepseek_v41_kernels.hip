#include "rocm/deepseek_v41_kernels.hpp"
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace ink {
namespace rocm_ds41 {

namespace {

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

struct Ds41Scratch {
    hipblasHandle_t blas = nullptr;
    uint16_t* x_bf16 = nullptr;
    size_t x_bf16_elems = 0;

    void ensure_blas() {
        if (!blas) check_hipblas(hipblasCreate(&blas), "ds41_hipblasCreate");
    }

    uint16_t* ensure_x_bf16(size_t elems) {
        if (elems > x_bf16_elems) {
            if (x_bf16) (void)hipFree(x_bf16);
            check_hip(hipMalloc(&x_bf16, elems * sizeof(uint16_t)), "ds41_x_bf16");
            x_bf16_elems = elems;
        }
        return x_bf16;
    }

    void release() {
        if (x_bf16) { (void)hipFree(x_bf16); x_bf16 = nullptr; x_bf16_elems = 0; }
        if (blas) { (void)hipblasDestroy(blas); blas = nullptr; }
    }
};

static std::mutex g_ds_mu;
static std::unordered_map<int, Ds41Scratch> g_ds_scratch;

static Ds41Scratch& get_ds_scratch() {
    int dev = 0;
    (void)hipGetDevice(&dev);
    std::lock_guard<std::mutex> lk(g_ds_mu);
    return g_ds_scratch[dev];
}

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    return __uint_as_float((uint32_t)b << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu)) return (uint16_t)((u >> 16) | 0x0040u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

__device__ __forceinline__ float f16_to_f32(uint16_t h) {
    return __half2float(__ushort_as_half(h));
}

__device__ __forceinline__ uint16_t f32_to_f16(float f) {
    return __half_as_ushort(__float2half(f));
}

__device__ __forceinline__ float block_reduce_sum(float v, float* smem) {
    uint32_t sw = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t n_sw = blockDim.x >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
    if (lane == 0u) smem[sw] = v;
    __syncthreads();
    if (sw == 0u) {
        float s = (lane < n_sw) ? smem[lane] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) s += __shfl_xor(s, off, 32);
        if (lane == 0u) smem[0] = s;
    }
    __syncthreads();
    return smem[0];
}

__global__ void k_rmsnorm(const float* __restrict__ x, const float* __restrict__ w,
                          float* __restrict__ y, uint32_t T, uint32_t D, float eps) {
    uint32_t t = blockIdx.x;
    if (t >= T) return;
    const float* xt = x + (size_t)t * D;
    float* yt = y + (size_t)t * D;
    float ss = 0.0f;
    for (uint32_t d = threadIdx.x; d < D; d += blockDim.x) {
        float v = xt[d];
        ss = fmaf(v, v, ss);
    }
    __shared__ float smem[32];
    float total = block_reduce_sum(ss, smem);
    float inv = rsqrtf(total / (float)D + eps);
    for (uint32_t d = threadIdx.x; d < D; d += blockDim.x) {
        float v = xt[d] * inv;
        yt[d] = w ? (v * w[d]) : v;
    }
}

__global__ void k_rmsnorm_inv_bf16(const uint16_t* __restrict__ x, float* __restrict__ inv_out,
                                   uint32_t T, uint32_t D, float eps) {
    uint32_t t = blockIdx.x;
    if (t >= T) return;
    const uint16_t* xt = x + (size_t)t * D;
    float ss = 0.0f;
    for (uint32_t d = threadIdx.x; d < D; d += blockDim.x) {
        float v = bf16_to_f32(xt[d]);
        ss = fmaf(v, v, ss);
    }
    __shared__ float smem[32];
    float total = block_reduce_sum(ss, smem);
    if (threadIdx.x == 0u) inv_out[t] = rsqrtf(total / (float)D + eps);
}

__global__ void k_mhc_expand_bf16(const float* __restrict__ x, uint16_t* __restrict__ streams,
                                  uint32_t T, uint32_t D, uint32_t hc) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t total = T * hc * D;
    if (idx >= total) return;
    uint32_t d = idx % D;
    uint32_t t = (idx / D) / hc;
    streams[idx] = f32_to_bf16(x[(size_t)t * D + d]);
}

__global__ void k_bf16_stream0_to_f32(const uint16_t* __restrict__ streams, float* __restrict__ out_hidden,
                                      uint32_t T, uint32_t D, uint32_t hc) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * D) return;
    uint32_t t = idx / D;
    uint32_t d = idx - t * D;
    out_hidden[idx] = bf16_to_f32(streams[(size_t)t * hc * D + d]);
}

__global__ void k_hc_mixes(const float* __restrict__ raw, const float* __restrict__ scale,
                           const float* __restrict__ base,
                           float* __restrict__ out_pre, float* __restrict__ out_post,
                           float* __restrict__ out_comb,
                           uint32_t T, uint32_t hc, uint32_t sinkhorn_iters, float eps,
                           const float* __restrict__ inv_rms) {
    uint32_t t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T) return;
    uint32_t stride = hc * 2u + hc * hc;
    const float* rt = raw + (size_t)t * stride;
    float inv = inv_rms ? inv_rms[t] : 1.0f;
    float s_pre = scale[0];
    float s_post = scale[1];
    float s_comb = scale[2];

    for (uint32_t i = 0; i < hc; ++i) {
        float vp = rt[i] * inv * s_pre + base[i];
        out_pre[(size_t)t * hc + i] = 1.0f / (1.0f + expf(-vp));
        float vo = rt[hc + i] * inv * s_post + base[hc + i];
        out_post[(size_t)t * hc + i] = 2.0f / (1.0f + expf(-vo));
    }

    float M[16];
    float mx = -FLT_MAX;
    for (uint32_t i = 0; i < hc * hc; ++i) {
        float v = rt[2u * hc + i] * inv * s_comb + base[2u * hc + i];
        M[i] = v;
        if (v > mx) mx = v;
    }
    for (uint32_t i = 0; i < hc * hc; ++i) M[i] = expf(M[i] - mx);
    for (uint32_t it = 0; it < sinkhorn_iters; ++it) {
        for (uint32_t r = 0; r < hc; ++r) {
            float rs = eps;
            for (uint32_t c = 0; c < hc; ++c) rs += M[r * hc + c];
            float irs = 1.0f / rs;
            for (uint32_t c = 0; c < hc; ++c) M[r * hc + c] *= irs;
        }
        for (uint32_t c = 0; c < hc; ++c) {
            float cs = eps;
            for (uint32_t r = 0; r < hc; ++r) cs += M[r * hc + c];
            float ics = 1.0f / cs;
            for (uint32_t r = 0; r < hc; ++r) M[r * hc + c] *= ics;
        }
    }
    for (uint32_t i = 0; i < hc * hc; ++i) {
        out_comb[(size_t)t * hc * hc + i] = M[i];
    }
}

__global__ void k_hc_pre_bf16(const uint16_t* __restrict__ streams, const float* __restrict__ pre_w,
                              float* __restrict__ out_hidden, uint32_t T, uint32_t D, uint32_t hc) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * D) return;
    uint32_t t = idx / D;
    uint32_t d = idx - t * D;
    float acc = 0.0f;
    for (uint32_t s = 0; s < hc; ++s) {
        acc = fmaf(pre_w[(size_t)t * hc + s], bf16_to_f32(streams[((size_t)t * hc + s) * D + d]), acc);
    }
    out_hidden[idx] = acc;
}

__global__ void k_hc_post_bf16(const float* __restrict__ sub, const uint16_t* __restrict__ residual,
                               const float* __restrict__ post_w, const float* __restrict__ comb_w,
                               uint16_t* __restrict__ out_streams, uint32_t T, uint32_t D, uint32_t hc) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * D) return;
    uint32_t t = idx / D;
    uint32_t d = idx - t * D;
    float rv[4];
    for (uint32_t s = 0; s < hc; ++s) rv[s] = bf16_to_f32(residual[((size_t)t * hc + s) * D + d]);
    float sv = sub[idx];
    for (uint32_t o = 0; o < hc; ++o) {
        float acc = post_w[(size_t)t * hc + o] * sv;
        for (uint32_t i = 0; i < hc; ++i) {
            acc = fmaf(comb_w[(size_t)t * hc * hc + i * hc + o], rv[i], acc);
        }
        out_streams[((size_t)t * hc + o) * D + d] = f32_to_bf16(acc);
    }
}

__global__ void k_engram_apply_bf16(uint16_t* __restrict__ streams, const float* __restrict__ ekv,
                                    const float* __restrict__ gate, uint32_t T, uint32_t D,
                                    uint32_t hc, float eps) {
    uint32_t t = blockIdx.x;
    uint32_t s = blockIdx.y;
    if (t >= T || s >= hc) return;
    uint16_t* st = streams + ((size_t)t * hc + s) * D;
    const float* ek = ekv + ((size_t)t * (hc + 1u) + s) * D;
    const float* ev = ekv + ((size_t)t * (hc + 1u) + hc) * D;
    const float* gs = gate + (size_t)s * D;

    float ss_q = 0.0f, ss_k = 0.0f, dot = 0.0f;
    for (uint32_t d = threadIdx.x; d < D; d += blockDim.x) {
        float qv = bf16_to_f32(st[d]);
        float kv = ek[d];
        ss_q = fmaf(qv, qv, ss_q);
        ss_k = fmaf(kv, kv, ss_k);
        dot = fmaf(qv * kv, gs[d], dot);
    }
    __shared__ float smem[32];
    float tq = block_reduce_sum(ss_q, smem);
    float tk = block_reduce_sum(ss_k, smem);
    float td = block_reduce_sum(dot, smem);
    float inv_q = rsqrtf(tq / (float)D + eps);
    float inv_k = rsqrtf(tk / (float)D + eps);
    float g = (td * inv_q * inv_k) * rsqrtf((float)D);
    float sg = copysignf(sqrtf(fmaxf(fabsf(g), 1e-6f)), g);
    float alpha = 1.0f / (1.0f + expf(-sg));

    for (uint32_t d = threadIdx.x; d < D; d += blockDim.x) {
        float cur = bf16_to_f32(st[d]);
        st[d] = f32_to_bf16(fmaf(alpha, ev[d], cur));
    }
}

__global__ void k_rope_partial(float* __restrict__ x, uint32_t T, uint32_t start_pos, uint32_t pos_stride,
                               uint32_t n_heads, uint32_t head_dim, uint32_t n_nope,
                               uint32_t n_rot, uint32_t inverse, float freq_base) {
    uint32_t half_rot = n_rot >> 1;
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t total = T * n_heads * half_rot;
    if (idx >= total) return;
    uint32_t i = idx % half_rot;
    uint32_t tmp = idx / half_rot;
    uint32_t h = tmp % n_heads;
    uint32_t t = tmp / n_heads;
    float pos = (float)(start_pos + t * pos_stride);
    float freq = powf(freq_base, -2.0f * (float)i / (float)n_rot);
    float ang = pos * freq;
    float c = cosf(ang);
    float s = inverse ? -sinf(ang) : sinf(ang);
    float* p = x + ((size_t)t * n_heads + h) * head_dim + n_nope;
    float a = p[2u * i];
    float b = p[2u * i + 1u];
    p[2u * i] = a * c - b * s;
    p[2u * i + 1u] = a * s + b * c;
}

__global__ void k_comp_group_reduce(const float* __restrict__ raw_kv, const float* __restrict__ raw_score,
                                    const float* __restrict__ norm_w, uint16_t* __restrict__ comp_kv_f16,
                                    uint32_t n_blocks, uint32_t start_comp, uint32_t ratio,
                                    uint32_t head_dim, float eps, uint32_t start_raw_pos, uint32_t raw_cap) {
    uint32_t b = blockIdx.x;
    if (b >= n_blocks) return;
    uint32_t d = threadIdx.x;
    if (d >= head_dim) return;

    float val = 0.0f;
    if (raw_score && ratio > 1u) {
        float mx = -FLT_MAX;
        for (uint32_t r = 0; r < ratio; ++r) {
            uint32_t rp = start_raw_pos + b * ratio + r;
            if (raw_cap > 0u) rp %= raw_cap;
            float sc = raw_score[(size_t)rp * head_dim + d];
            if (sc > mx) mx = sc;
        }
        float wsum = 0.0f;
        float acc = 0.0f;
        for (uint32_t r = 0; r < ratio; ++r) {
            uint32_t rp = start_raw_pos + b * ratio + r;
            if (raw_cap > 0u) rp %= raw_cap;
            float w = expf(raw_score[(size_t)rp * head_dim + d] - mx);
            wsum += w;
            acc = fmaf(w, raw_kv[(size_t)rp * head_dim + d], acc);
        }
        val = acc / fmaxf(wsum, 1e-12f);
    } else {
        float acc = 0.0f;
        for (uint32_t r = 0; r < ratio; ++r) {
            uint32_t rp = start_raw_pos + b * ratio + r;
            if (raw_cap > 0u) rp %= raw_cap;
            acc += raw_kv[(size_t)rp * head_dim + d];
        }
        val = acc / (float)ratio;
    }
    __shared__ float smem[32];
    float ss = block_reduce_sum(val * val, smem);
    float inv = rsqrtf(ss / (float)head_dim + eps);
    float out_v = val * inv * (norm_w ? norm_w[d] : 1.0f);
    comp_kv_f16[(size_t)(start_comp + b) * head_dim + d] = f32_to_f16(out_v);
}

__global__ void k_indexer_score(const float* __restrict__ idx_q, const uint16_t* __restrict__ comp_ik,
                                const float* __restrict__ idx_w, float* __restrict__ scores,
                                uint32_t T, uint32_t start_pos, uint32_t n_comp, uint32_t max_comp,
                                uint32_t n_idx_head, uint32_t idx_dim, uint32_t ratio,
                                uint32_t sliding_window, float iw_scale) {
    uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t t = blockIdx.y;
    if (t >= T || c >= n_comp) return;
    uint32_t qpos = start_pos + t;
    uint32_t n_eligible = (qpos + 1u) / ratio;
    float sc = -FLT_MAX;
    if (c < n_eligible) {
        const float* qt = idx_q + (size_t)t * n_idx_head * idx_dim;
        const uint16_t* kt = comp_ik + (size_t)c * idx_dim;
        const float* wt = idx_w + (size_t)t * n_idx_head;
        float sum = 0.0f;
        for (uint32_t h = 0; h < n_idx_head; ++h) {
            const float* qh = qt + (size_t)h * idx_dim;
            float dot = 0.0f;
            for (uint32_t d = 0; d < idx_dim; ++d) {
                dot = fmaf(qh[d], f16_to_f32(kt[d]), dot);
            }
            sum = fmaf(wt[h] * iw_scale, fmaxf(dot, 0.0f), sum);
        }
        sc = sum;
    }
    scores[(size_t)t * max_comp + c] = sc;
}

__global__ void k_indexer_select_topk(const float* __restrict__ scores, int32_t* __restrict__ out_topk,
                                      uint32_t T, uint32_t n_comp, uint32_t max_comp, uint32_t top_k) {
    uint32_t t = blockIdx.x;
    if (t >= T || threadIdx.x != 0u) return;
    const float* st = scores + (size_t)t * max_comp;
    int32_t* dst = out_topk + (size_t)t * top_k;
    uint32_t valid = 0u;
    for (uint32_t k = 0; k < top_k; ++k) dst[k] = -1;
    if (n_comp <= top_k) {
        for (uint32_t c = 0; c < n_comp; ++c) {
            if (st[c] > -1e30f) dst[valid++] = (int32_t)c;
        }
        return;
    }
    for (uint32_t k = 0; k < top_k; ++k) {
        float best_v = -1e30f;
        int32_t best_i = -1;
        for (uint32_t c = 0; c < n_comp; ++c) {
            float v = st[c];
            if (v <= best_v) continue;
            bool used = false;
            for (uint32_t p = 0; p < k; ++p) {
                if (dst[p] == (int32_t)c) { used = true; break; }
            }
            if (!used) { best_v = v; best_i = (int32_t)c; }
        }
        if (best_i < 0) break;
        dst[k] = best_i;
    }
}

__global__ void k_kv_write_f16(const float* __restrict__ src, uint16_t* __restrict__ kv_cache_slot,
                               uint32_t T, uint32_t start_pos, uint32_t head_dim, uint32_t ring_cap) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * head_dim) return;
    uint32_t t = idx / head_dim;
    uint32_t d = idx - t * head_dim;
    uint32_t pos = start_pos + t;
    if (ring_cap > 0u) pos %= ring_cap;
    kv_cache_slot[(size_t)pos * head_dim + d] = f32_to_f16(src[idx]);
}

__global__ void k_mqa_sink_attn(const float* __restrict__ q, const uint16_t* __restrict__ kv_cache,
                                const uint16_t* __restrict__ comp_kv, const int32_t* __restrict__ topk_sel,
                                const float* __restrict__ sinks, float* __restrict__ out,
                                uint32_t T, uint32_t start_pos, uint32_t n_heads, uint32_t head_dim,
                                uint32_t sliding_window, uint32_t n_comp_sel, float scale,
                                uint32_t kv_ring_cap, uint32_t swa_min_pos) {
    uint32_t h = blockIdx.x;
    uint32_t t = blockIdx.y;
    if (h >= n_heads || t >= T) return;
    uint32_t d = threadIdx.x;
    if (d >= head_dim) return;

    const float* qh = q + ((size_t)t * n_heads + h) * head_dim;
    float qd = qh[d];
    uint32_t qpos = start_pos + t;
    uint32_t w_start = (qpos + 1u > sliding_window) ? (qpos + 1u - sliding_window) : 0u;
    if (w_start < swa_min_pos) w_start = swa_min_pos;

    float m_max = sinks ? sinks[h] : -FLT_MAX;
    float l_sum = sinks ? 1.0f : 0.0f;
    float acc = 0.0f;
    __shared__ float smem[32];

    if (comp_kv && topk_sel && n_comp_sel > 0u) {
        const int32_t* sel = topk_sel + (size_t)t * n_comp_sel;
        for (uint32_t i = 0; i < n_comp_sel; ++i) {
            int32_t cid = sel[i];
            if (cid < 0) break;
            float kd = f16_to_f32(comp_kv[(size_t)cid * head_dim + d]);
            float dot = block_reduce_sum(qd * kd, smem) * scale;
            float nm = fmaxf(m_max, dot);
            float alpha = expf(m_max - nm);
            float beta = expf(dot - nm);
            acc = acc * alpha + beta * kd;
            l_sum = l_sum * alpha + beta;
            m_max = nm;
        }
    }

    for (uint32_t p = w_start; p <= qpos; ++p) {
        uint32_t rp = (kv_ring_cap > 0u) ? (p % kv_ring_cap) : p;
        float kd = f16_to_f32(kv_cache[(size_t)rp * head_dim + d]);
        float dot = block_reduce_sum(qd * kd, smem) * scale;
        float nm = fmaxf(m_max, dot);
        float alpha = expf(m_max - nm);
        float beta = expf(dot - nm);
        acc = acc * alpha + beta * kd;
        l_sum = l_sum * alpha + beta;
        m_max = nm;
    }

    out[((size_t)t * n_heads + h) * head_dim + d] = (l_sum > 0.0f) ? (acc / l_sum) : 0.0f;
}

__global__ void k_router_sqrtsoftplus_topk(const float* __restrict__ logits, const float* __restrict__ bias,
                                           int32_t* __restrict__ out_ids, float* __restrict__ out_w,
                                           uint32_t T, uint32_t E, uint32_t top_k,
                                           uint32_t has_bias, float route_scale,
                                           float router_top_p, uint32_t router_min_k) {
    uint32_t t = blockIdx.x;
    if (t >= T || threadIdx.x != 0u) return;
    const float* lt = logits + (size_t)t * E;
    int32_t* ids = out_ids + (size_t)t * top_k;
    float* ws = out_w + (size_t)t * top_k;

    float scores[512];
    float raw_w[512];
    for (uint32_t e = 0; e < E; ++e) {
        float x = lt[e];
        float sp = (x > 20.0f) ? x : log1pf(expf(x));
        float rw = sqrtf(fmaxf(sp, 0.0f));
        raw_w[e] = rw;
        scores[e] = has_bias ? (rw + bias[e]) : rw;
    }
    float wsum = 0.0f;
    for (uint32_t k = 0; k < top_k; ++k) {
        float bv = -FLT_MAX;
        int32_t bi = 0;
        for (uint32_t e = 0; e < E; ++e) {
            if (scores[e] > bv) { bv = scores[e]; bi = (int32_t)e; }
        }
        ids[k] = bi;
        ws[k] = raw_w[bi];
        wsum += raw_w[bi];
        scores[bi] = -FLT_MAX;
    }
    float inv = (wsum > 1e-12f) ? (route_scale / wsum) : 0.0f;
    for (uint32_t k = 0; k < top_k; ++k) ws[k] *= inv;
    if (router_top_p < 1.0f && top_k > 1u) {
        uint32_t min_k = (router_min_k > 0u && router_min_k <= top_k) ? router_min_k : 1u;
        float cum = 0.0f;
        uint32_t keep = 0u;
        for (uint32_t k = 0; k < top_k; ++k) {
            cum += ws[k] / fmaxf(route_scale, 1e-12f);
            keep = k + 1u;
            if (keep >= min_k && cum >= router_top_p) break;
        }
        for (uint32_t k = keep; k < top_k; ++k) {
            ids[k] = -1;
            ws[k] = 0.0f;
        }
    }
}

__global__ void k_embed_lookup_bf16(const uint16_t* __restrict__ embed_bf16, const int32_t* __restrict__ tokens,
                                    float* __restrict__ out_f32, uint32_t T, uint32_t D, uint32_t vocab_size) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * D) return;
    uint32_t t = idx / D;
    uint32_t d = idx - t * D;
    int32_t tok = tokens[t];
    if (tok < 0 || (uint32_t)tok >= vocab_size) {
        out_f32[idx] = 0.0f;
        return;
    }
    out_f32[idx] = bf16_to_f32(embed_bf16[(size_t)tok * D + d]);
}

__global__ void k_argmax_batch(const float* __restrict__ logits, int32_t* __restrict__ out_toks,
                               uint32_t B, uint32_t vocab_size) {
    uint32_t b = blockIdx.x;
    if (b >= B) return;
    const float* lb = logits + (size_t)b * vocab_size;
    float best_v = -FLT_MAX;
    int32_t best_i = 0;
    for (uint32_t i = threadIdx.x; i < vocab_size; i += blockDim.x) {
        float v = lb[i];
        if (v > best_v) { best_v = v; best_i = (int32_t)i; }
    }
    uint32_t sw = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t n_sw = blockDim.x >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float pv = __shfl_xor(best_v, off, 32);
        int32_t pi = __shfl_xor(best_i, off, 32);
        if (pv > best_v || (pv == best_v && pi < best_i)) { best_v = pv; best_i = pi; }
    }
    __shared__ float sm_v[32];
    __shared__ int32_t sm_i[32];
    if (lane == 0u) { sm_v[sw] = best_v; sm_i[sw] = best_i; }
    __syncthreads();
    if (sw == 0u) {
        float v = (lane < n_sw) ? sm_v[lane] : -FLT_MAX;
        int32_t id = (lane < n_sw) ? sm_i[lane] : 0;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float pv = __shfl_xor(v, off, 32);
            int32_t pi = __shfl_xor(id, off, 32);
            if (pv > v || (pv == v && pi < id)) { v = pv; id = pi; }
        }
        if (lane == 0u) out_toks[b] = id;
    }
}

__global__ void k_hc_mean_to_tap_bf16(const uint16_t* __restrict__ streams, float* __restrict__ dst_taps,
                                      uint32_t T, uint32_t D, uint32_t hc, uint32_t n_taps, uint32_t tap_idx) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * D) return;
    uint32_t t = idx / D;
    uint32_t d = idx - t * D;
    float acc = 0.0f;
    for (uint32_t s = 0; s < hc; ++s) acc += bf16_to_f32(streams[((size_t)t * hc + s) * D + d]);
    dst_taps[((size_t)t * n_taps + tap_idx) * D + d] = acc / (float)hc;
}

__global__ void k_dspark_kv_ring_write(const float* __restrict__ kv_in, float* __restrict__ kv_ring,
                                       uint32_t count, uint32_t start_pos, uint32_t n_swa, uint32_t head_dim) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count * head_dim) return;
    uint32_t c = idx / head_dim;
    uint32_t d = idx - c * head_dim;
    uint32_t pos = (start_pos + c) % n_swa;
    kv_ring[(size_t)pos * head_dim + d] = kv_in[idx];
}

__global__ void k_dspark_mqa_sink_attn(const float* __restrict__ q, const float* __restrict__ kv_ring,
                                       const float* __restrict__ kv_blk, const float* __restrict__ sinks,
                                       float* __restrict__ out, uint32_t B, uint32_t n_heads,
                                       uint32_t head_dim, uint32_t anchor_pos, uint32_t n_swa, float scale) {
    uint32_t h = blockIdx.x;
    uint32_t b = blockIdx.y;
    if (h >= n_heads || b >= B) return;
    uint32_t d = threadIdx.x;
    if (d >= head_dim) return;

    const float* qh = q + ((size_t)b * n_heads + h) * head_dim;
    float qd = qh[d];
    float m_max = sinks ? sinks[h] : -FLT_MAX;
    float l_sum = sinks ? 1.0f : 0.0f;
    float acc = 0.0f;
    __shared__ float smem[32];

    uint32_t hist_len = (anchor_pos < n_swa) ? anchor_pos : n_swa;
    uint32_t hist_start = anchor_pos - hist_len;
    for (uint32_t p = hist_start; p < anchor_pos; ++p) {
        float kd = kv_ring[(size_t)(p % n_swa) * head_dim + d];
        float dot = block_reduce_sum(qd * kd, smem) * scale;
        float nm = fmaxf(m_max, dot);
        float alpha = expf(m_max - nm);
        float beta = expf(dot - nm);
        acc = acc * alpha + beta * kd;
        l_sum = l_sum * alpha + beta;
        m_max = nm;
    }
    for (uint32_t j = 0; j <= b; ++j) {
        float kd = kv_blk[(size_t)j * head_dim + d];
        float dot = block_reduce_sum(qd * kd, smem) * scale;
        float nm = fmaxf(m_max, dot);
        float alpha = expf(m_max - nm);
        float beta = expf(dot - nm);
        acc = acc * alpha + beta * kd;
        l_sum = l_sum * alpha + beta;
        m_max = nm;
    }
    out[((size_t)b * n_heads + h) * head_dim + d] = (l_sum > 0.0f) ? (acc / l_sum) : 0.0f;
}

__global__ void k_add_f32(float* __restrict__ dst, const float* __restrict__ src, uint32_t n) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

__global__ void k_f32_to_bf16_vec(const float* __restrict__ src, uint16_t* __restrict__ dst, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = f32_to_bf16(src[i]);
}

__global__ void k_bf16_to_f32_vec(const uint16_t* __restrict__ src, float* __restrict__ dst, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = bf16_to_f32(src[i]);
}

__global__ void k_f16_to_f32_vec(const uint16_t* __restrict__ src, float* __restrict__ dst, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = f16_to_f32(src[i]);
}

}

void launch_rmsnorm(const float* x, const float* w, float* y, uint32_t T, uint32_t D, float eps, hipStream_t stream) {
    if (T == 0u || D == 0u) return;
    k_rmsnorm<<<T, 256u, 0, stream>>>(x, w, y, T, D, eps);
}

void launch_rmsnorm_unweighted(const float* x, float* y, uint32_t T, uint32_t D, float eps, hipStream_t stream) {
    launch_rmsnorm(x, nullptr, y, T, D, eps, stream);
}

void launch_rmsnorm_inv_bf16(const uint16_t* x, float* inv_out, uint32_t T, uint32_t D, float eps, hipStream_t stream) {
    if (T == 0u || D == 0u) return;
    k_rmsnorm_inv_bf16<<<T, 256u, 0, stream>>>(x, inv_out, T, D, eps);
}

void launch_mhc_expand_bf16(const float* x, uint16_t* streams, uint32_t T, uint32_t D, uint32_t hc, hipStream_t stream) {
    uint32_t total = T * hc * D;
    if (total == 0u) return;
    k_mhc_expand_bf16<<<(total + 255u) / 256u, 256u, 0, stream>>>(x, streams, T, D, hc);
}

void launch_bf16_stream0_to_f32(const uint16_t* streams, float* out_hidden, uint32_t T, uint32_t D, uint32_t hc, hipStream_t stream) {
    uint32_t total = T * D;
    if (total == 0u) return;
    k_bf16_stream0_to_f32<<<(total + 255u) / 256u, 256u, 0, stream>>>(streams, out_hidden, T, D, hc);
}

void launch_hc_mixes(const float* raw, const float* scale, const float* base,
                     float* out_pre, float* out_post, float* out_comb,
                     uint32_t T, uint32_t hc, uint32_t sinkhorn_iters, float eps,
                     hipStream_t stream, const float* inv_rms) {
    if (T == 0u) return;
    k_hc_mixes<<<(T + 63u) / 64u, 64u, 0, stream>>>(raw, scale, base, out_pre, out_post, out_comb, T, hc, sinkhorn_iters, eps, inv_rms);
}

void launch_hc_pre_bf16(const uint16_t* streams, const float* pre_w, float* out_hidden,
                        uint32_t T, uint32_t D, uint32_t hc, hipStream_t stream) {
    uint32_t total = T * D;
    if (total == 0u) return;
    k_hc_pre_bf16<<<(total + 255u) / 256u, 256u, 0, stream>>>(streams, pre_w, out_hidden, T, D, hc);
}

void launch_hc_post_bf16(const float* sub, const uint16_t* residual, const float* post_w,
                         const float* comb_w, uint16_t* out_streams,
                         uint32_t T, uint32_t D, uint32_t hc, hipStream_t stream) {
    uint32_t total = T * D;
    if (total == 0u) return;
    k_hc_post_bf16<<<(total + 255u) / 256u, 256u, 0, stream>>>(sub, residual, post_w, comb_w, out_streams, T, D, hc);
}

void launch_engram_apply_bf16(uint16_t* streams, const float* ekv, const float* gate,
                              uint32_t T, uint32_t D, uint32_t hc, float eps, hipStream_t stream) {
    if (T == 0u || D == 0u || hc == 0u) return;
    dim3 grid(T, hc);
    k_engram_apply_bf16<<<grid, 256u, 0, stream>>>(streams, ekv, gate, T, D, hc, eps);
}

void launch_rope_partial(float* x, uint32_t T, uint32_t start_pos, uint32_t pos_stride,
                         uint32_t n_heads, uint32_t head_dim, uint32_t n_nope,
                         uint32_t n_rot, uint32_t inverse, float freq_base, hipStream_t stream) {
    uint32_t total = T * n_heads * (n_rot >> 1);
    if (total == 0u) return;
    k_rope_partial<<<(total + 255u) / 256u, 256u, 0, stream>>>(
        x, T, start_pos, pos_stride, n_heads, head_dim, n_nope, n_rot, inverse, freq_base);
}

void launch_comp_group_reduce(const float* raw_kv, const float* raw_score, const float* norm_w,
                              uint16_t* comp_kv_f16, uint32_t n_blocks, uint32_t start_comp,
                              uint32_t ratio, uint32_t head_dim, float eps, hipStream_t stream,
                              uint32_t start_raw_pos, uint32_t raw_cap) {
    if (n_blocks == 0u || head_dim == 0u) return;
    k_comp_group_reduce<<<n_blocks, head_dim, 0, stream>>>(
        raw_kv, raw_score, norm_w, comp_kv_f16, n_blocks, start_comp, ratio, head_dim, eps, start_raw_pos, raw_cap);
}

void launch_indexer_score_topk(const float* idx_q, const uint16_t* comp_ik, const float* idx_w,
                               float* scratch_scores, int32_t* out_topk,
                               uint32_t T, uint32_t start_pos, uint32_t n_comp, uint32_t max_comp,
                               uint32_t n_idx_head, uint32_t idx_dim, uint32_t ratio,
                               uint32_t sliding_window, uint32_t top_k, float iw_scale, hipStream_t stream) {
    if (T == 0u || top_k == 0u) return;
    if (n_comp > 0u) {
        dim3 grid((n_comp + 63u) / 64u, T);
        k_indexer_score<<<grid, 64u, 0, stream>>>(
            idx_q, comp_ik, idx_w, scratch_scores, T, start_pos, n_comp, max_comp,
            n_idx_head, idx_dim, ratio, sliding_window, iw_scale);
    }
    k_indexer_select_topk<<<T, 1u, 0, stream>>>(scratch_scores, out_topk, T, n_comp, max_comp, top_k);
}

void launch_kv_write_f16(const float* src, uint16_t* kv_cache_slot, uint32_t T, uint32_t start_pos,
                         uint32_t head_dim, hipStream_t stream, uint32_t ring_cap) {
    uint32_t total = T * head_dim;
    if (total == 0u) return;
    k_kv_write_f16<<<(total + 255u) / 256u, 256u, 0, stream>>>(src, kv_cache_slot, T, start_pos, head_dim, ring_cap);
}

void launch_mqa_sink_attn(const float* q, const uint16_t* kv_cache, const float* sinks, float* out,
                          uint32_t T, uint32_t start_pos, uint32_t n_heads, uint32_t head_dim,
                          uint32_t sliding_window, float scale, hipStream_t stream,
                          uint32_t kv_ring_cap, uint32_t swa_min_pos) {
    if (T == 0u || n_heads == 0u || head_dim == 0u) return;
    dim3 grid(n_heads, T);
    k_mqa_sink_attn<<<grid, head_dim, 0, stream>>>(
        q, kv_cache, nullptr, nullptr, sinks, out, T, start_pos, n_heads, head_dim,
        sliding_window, 0u, scale, kv_ring_cap, swa_min_pos);
}

void launch_mqa_sink_comp_attn(const float* q, const uint16_t* kv_cache, const uint16_t* comp_kv,
                               const int32_t* topk_sel, const float* sinks, float* out,
                               uint32_t T, uint32_t start_pos, uint32_t n_heads, uint32_t head_dim,
                               uint32_t sliding_window, uint32_t n_comp_sel, float scale, hipStream_t stream,
                               uint32_t kv_ring_cap, uint32_t swa_min_pos) {
    if (T == 0u || n_heads == 0u || head_dim == 0u) return;
    dim3 grid(n_heads, T);
    k_mqa_sink_attn<<<grid, head_dim, 0, stream>>>(
        q, kv_cache, comp_kv, topk_sel, sinks, out, T, start_pos, n_heads, head_dim,
        sliding_window, n_comp_sel, scale, kv_ring_cap, swa_min_pos);
}

void launch_router_sqrtsoftplus_topk(const float* logits, const float* bias,
                                     int32_t* out_ids, float* out_w,
                                     uint32_t T, uint32_t E, uint32_t top_k,
                                     uint32_t has_bias, float route_scale, hipStream_t stream,
                                     float router_top_p, uint32_t router_min_k) {
    if (T == 0u || E == 0u || top_k == 0u) return;
    k_router_sqrtsoftplus_topk<<<T, 1u, 0, stream>>>(
        logits, bias, out_ids, out_w, T, E, top_k, has_bias, route_scale, router_top_p, router_min_k);
}

void launch_embed_lookup_bf16(const uint16_t* embed_bf16, const int32_t* tokens, float* out_f32,
                              uint32_t T, uint32_t D, uint32_t vocab_size, hipStream_t stream) {
    uint32_t total = T * D;
    if (total == 0u) return;
    k_embed_lookup_bf16<<<(total + 255u) / 256u, 256u, 0, stream>>>(embed_bf16, tokens, out_f32, T, D, vocab_size);
}

void launch_bf16_linear_xbf16_f32(const uint16_t* x_bf16, const uint16_t* w_bf16, float* y_f32,
                                  uint32_t M, uint32_t N, uint32_t K, hipStream_t stream) {
    if (M == 0u || N == 0u || K == 0u) return;
    auto& sc = get_ds_scratch();
    sc.ensure_blas();
    check_hipblas(hipblasSetStream(sc.blas, stream), "ds41_setStream");
    float alpha = 1.0f, beta = 0.0f;
    check_hipblas(hipblasGemmEx(
        sc.blas, HIPBLAS_OP_T, HIPBLAS_OP_N,
        (int)N, (int)M, (int)K,
        &alpha,
        w_bf16, HIP_R_16BF, (int)K,
        x_bf16, HIP_R_16BF, (int)K,
        &beta,
        y_f32, HIP_R_32F, (int)N,
        HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT), "ds41_bf16_gemm");
}

void launch_bf16_linear_f32(const float* x_f32, const uint16_t* w_bf16, float* y_f32,
                            uint32_t M, uint32_t N, uint32_t K, hipStream_t stream) {
    if (M == 0u || N == 0u || K == 0u) return;
    auto& sc = get_ds_scratch();
    uint16_t* xb = sc.ensure_x_bf16((size_t)M * K);
    launch_f32_to_bf16(x_f32, xb, (size_t)M * K, stream);
    launch_bf16_linear_xbf16_f32(xb, w_bf16, y_f32, M, N, K, stream);
}

void launch_argmax_batch(const float* logits, int32_t* out_toks, uint32_t B, uint32_t vocab_size, hipStream_t stream) {
    if (B == 0u || vocab_size == 0u) return;
    k_argmax_batch<<<B, 256u, 0, stream>>>(logits, out_toks, B, vocab_size);
}

void launch_hc_mean_to_tap_bf16(const uint16_t* streams, float* dst_taps, uint32_t T, uint32_t D,
                                uint32_t hc, uint32_t n_taps, uint32_t tap_idx, hipStream_t stream) {
    uint32_t total = T * D;
    if (total == 0u) return;
    k_hc_mean_to_tap_bf16<<<(total + 255u) / 256u, 256u, 0, stream>>>(streams, dst_taps, T, D, hc, n_taps, tap_idx);
}

void launch_dspark_kv_ring_write(const float* kv_in, float* kv_ring, uint32_t count,
                                 uint32_t start_pos, uint32_t n_swa, uint32_t head_dim, hipStream_t stream) {
    uint32_t total = count * head_dim;
    if (total == 0u) return;
    k_dspark_kv_ring_write<<<(total + 255u) / 256u, 256u, 0, stream>>>(kv_in, kv_ring, count, start_pos, n_swa, head_dim);
}

void launch_dspark_mqa_sink_attn(const float* q, const float* kv_ring, const float* kv_blk,
                                 const float* sinks, float* out, uint32_t B, uint32_t n_heads,
                                 uint32_t head_dim, uint32_t anchor_pos, uint32_t n_swa,
                                 float scale, hipStream_t stream) {
    if (B == 0u || n_heads == 0u || head_dim == 0u) return;
    dim3 grid(n_heads, B);
    k_dspark_mqa_sink_attn<<<grid, head_dim, 0, stream>>>(
        q, kv_ring, kv_blk, sinks, out, B, n_heads, head_dim, anchor_pos, n_swa, scale);
}

void launch_add_f32(float* dst, const float* src, uint32_t n, hipStream_t stream) {
    if (n == 0u) return;
    k_add_f32<<<(n + 255u) / 256u, 256u, 0, stream>>>(dst, src, n);
}

void launch_zero_f32(float* dst, uint32_t n, hipStream_t stream) {
    if (n == 0u) return;
    (void)hipMemsetAsync(dst, 0, (size_t)n * sizeof(float), stream);
}

void launch_f32_to_bf16(const float* src, uint16_t* dst, size_t n, hipStream_t stream) {
    if (n == 0u) return;
    k_f32_to_bf16_vec<<<(uint32_t)((n + 255u) / 256u), 256u, 0, stream>>>(src, dst, n);
}

void launch_bf16_to_f32(const uint16_t* src, float* dst, size_t n, hipStream_t stream) {
    if (n == 0u) return;
    k_bf16_to_f32_vec<<<(uint32_t)((n + 255u) / 256u), 256u, 0, stream>>>(src, dst, n);
}

void launch_f16_to_f32(const uint16_t* src, float* dst, size_t n, hipStream_t stream) {
    if (n == 0u) return;
    k_f16_to_f32_vec<<<(uint32_t)((n + 255u) / 256u), 256u, 0, stream>>>(src, dst, n);
}

void release_ds41_rocm_scratch() {
    std::lock_guard<std::mutex> lk(g_ds_mu);
    for (auto& kv : g_ds_scratch) kv.second.release();
    g_ds_scratch.clear();
}

}
}
