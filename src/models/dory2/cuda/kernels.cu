#include "models/dory2/cuda/kernels.cuh"
#include <cmath>

namespace ink::dory2_cuda {

namespace {

__device__ __forceinline__ float d_silu(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float d_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float d_softplus(float x) {
    return (x <= 20.0f) ? log1pf(expf(x)) : x;
}

__device__ __forceinline__ float d_fp8_e4m3(uint8_t v) {
    uint32_t s = (v >> 7) & 1u;
    uint32_t e = (v >> 3) & 0xFu;
    uint32_t m = v & 0x7u;
    float val;
    if (e == 0u) {
        if (m == 0u) return s ? -0.0f : 0.0f;
        val = ldexpf(static_cast<float>(m), -9);
    } else if (e == 15u && m == 7u) {
        return 0.0f;
    } else {
        val = ldexpf(1.0f + static_cast<float>(m) * 0.125f, static_cast<int>(e) - 7);
    }
    return s ? -val : val;
}

__device__ __forceinline__ float d_ue8m0(uint8_t e) {
    if (e == 255u) return 0.0f;
    uint32_t bits = static_cast<uint32_t>(e) << 23u;
    return __uint_as_float(bits);
}

__device__ __forceinline__ float d_fp4_e2m1(uint32_t nib) {
    static constexpr float kLut[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return kLut[nib & 0xFu];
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

__global__ void k_embed_rows(const int32_t* ids, const __nv_bfloat16* table, __nv_bfloat16* out, int T, int D) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (d >= D || t >= T) return;
    int32_t id = ids[t];
    out[static_cast<int64_t>(t) * D + d] = table[static_cast<int64_t>(id) * D + d];
}

__global__ void k_argmax_f32(const float* logits, int32_t* out_id, int V) {
    __shared__ float sv[32];
    __shared__ int32_t si[32];
    int tid = threadIdx.x;
    float bv = -INFINITY;
    int32_t bi = 0;
    for (int i = tid; i < V; i += blockDim.x) {
        float v = logits[i];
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
        if (lane == 0) out_id[0] = idx;
    }
}

__global__ void k_bf16_linear(const __nv_bfloat16* x, const __nv_bfloat16* w, const __nv_bfloat16* bias,
                              __nv_bfloat16* y_bf, float* y_f32, int T, int N, int K,
                              int apply_relu2, int out_fp32) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n = blockIdx.x * 4 + warp;
    int t = blockIdx.y;
    if (n >= N || t >= T) return;
    const __nv_bfloat16* xr = x + static_cast<int64_t>(t) * K;
    const __nv_bfloat16* wr = w + static_cast<int64_t>(n) * K;
    float acc = 0.0f;
    int k2 = K >> 1;
    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(xr);
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(wr);
    for (int i = lane; i < k2; i += 32) {
        float2 xf = __bfloat1622float2(x2[i]);
        float2 wf = __bfloat1622float2(w2[i]);
        acc = fmaf(xf.x, wf.x, fmaf(xf.y, wf.y, acc));
    }
    if ((K & 1) && lane == 0) acc = fmaf(__bfloat162float(xr[K - 1]), __bfloat162float(wr[K - 1]), acc);
    acc = warp_sum(acc);
    if (lane == 0) {
        if (bias) acc += __bfloat162float(bias[n]);
        if (apply_relu2) {
            acc = fmaxf(acc, 0.0f);
            acc *= acc;
        }
        int64_t dst = static_cast<int64_t>(t) * N + n;
        if (out_fp32) y_f32[dst] = acc;
        else y_bf[dst] = __float2bfloat16(acc);
    }
}

__global__ void k_mxfp8_linear(const __nv_bfloat16* x, const uint8_t* w_fp8, const uint8_t* w_sc, const __nv_bfloat16* bias,
                               __nv_bfloat16* y_bf, float* y_f32, int T, int N, int K,
                               int apply_relu2, int out_fp32) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n = blockIdx.x * 4 + warp;
    int t = blockIdx.y;
    if (n >= N || t >= T) return;
    int n_blocks = K >> 5;
    const __nv_bfloat16* xr = x + static_cast<int64_t>(t) * K;
    const uint8_t* wr = w_fp8 + static_cast<int64_t>(n) * K;
    const uint8_t* sr = w_sc + static_cast<int64_t>(n) * n_blocks;
    float acc = 0.0f;
    for (int k = lane; k < K; k += 32) {
        float wv = d_fp8_e4m3(wr[k]) * d_ue8m0(sr[k >> 5]);
        acc = fmaf(wv, __bfloat162float(xr[k]), acc);
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        if (bias) acc += __bfloat162float(bias[n]);
        if (apply_relu2) {
            acc = fmaxf(acc, 0.0f);
            acc *= acc;
        }
        int64_t dst = static_cast<int64_t>(t) * N + n;
        if (out_fp32) y_f32[dst] = acc;
        else y_bf[dst] = __float2bfloat16(acc);
    }
}

__global__ void k_nvfp4_linear(const __nv_bfloat16* x, const uint8_t* w_pk, const uint8_t* w_sc, float scale2,
                               const __nv_bfloat16* bias, __nv_bfloat16* y_bf, float* y_f32, int T, int N, int K,
                               int apply_relu2, int out_fp32) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n = blockIdx.x * 4 + warp;
    int t = blockIdx.y;
    if (n >= N || t >= T) return;
    int pk = K >> 1;
    int n_blocks = K >> 4;
    const __nv_bfloat16* xr = x + static_cast<int64_t>(t) * K;
    const uint8_t* wr = w_pk + static_cast<int64_t>(n) * pk;
    const uint8_t* sr = w_sc + static_cast<int64_t>(n) * n_blocks;
    float acc = 0.0f;
    for (int i = lane; i < pk; i += 32) {
        int k0 = i << 1;
        float sc = d_fp8_e4m3(sr[k0 >> 4]) * scale2;
        uint8_t byte = wr[i];
        float w0 = d_fp4_e2m1(byte & 0xFu) * sc;
        float w1 = d_fp4_e2m1((byte >> 4) & 0xFu) * sc;
        acc = fmaf(w0, __bfloat162float(xr[k0]), fmaf(w1, __bfloat162float(xr[k0 + 1]), acc));
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        if (bias) acc += __bfloat162float(bias[n]);
        if (apply_relu2) {
            acc = fmaxf(acc, 0.0f);
            acc *= acc;
        }
        int64_t dst = static_cast<int64_t>(t) * N + n;
        if (out_fp32) y_f32[dst] = acc;
        else y_bf[dst] = __float2bfloat16(acc);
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

__global__ void k_mul_vec_bf16(__nv_bfloat16* x, const __nv_bfloat16* v, int T, int D) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (d >= D || t >= T) return;
    int64_t idx = static_cast<int64_t>(t) * D + d;
    x[idx] = __float2bfloat16(__bfloat162float(x[idx]) * __bfloat162float(v[d]));
}

__global__ void k_gated_residual_add_bf16(__nv_bfloat16* residual, const __nv_bfloat16* branch, const __nv_bfloat16* gate, int T, int D) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (d >= D || t >= T) return;
    int64_t idx = static_cast<int64_t>(t) * D + d;
    residual[idx] = __float2bfloat16(fmaf(__bfloat162float(branch[idx]), __bfloat162float(gate[d]), __bfloat162float(residual[idx])));
}

__global__ void k_add_bf16(const __nv_bfloat16* a, const __nv_bfloat16* b, __nv_bfloat16* out, int T, int D) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (d >= D || t >= T) return;
    int64_t idx = static_cast<int64_t>(t) * D + d;
    out[idx] = __float2bfloat16(__bfloat162float(a[idx]) + __bfloat162float(b[idx]));
}

__global__ void k_concat_vkq_bf16(const __nv_bfloat16* v_in, const __nv_bfloat16* k_in, const __nv_bfloat16* q_in,
                                  __nv_bfloat16* out, int T, int v_dim, int k_dim, int q_dim) {
    int cd = v_dim + k_dim + q_dim;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (c >= cd || t >= T) return;
    __nv_bfloat16 val;
    if (c < v_dim) val = v_in[static_cast<int64_t>(t) * v_dim + c];
    else if (c < v_dim + k_dim) val = k_in[static_cast<int64_t>(t) * k_dim + (c - v_dim)];
    else val = q_in[static_cast<int64_t>(t) * q_dim + (c - v_dim - k_dim)];
    out[static_cast<int64_t>(t) * cd + c] = val;
}

__global__ void k_gdp_conv1d_silu(const __nv_bfloat16* x_in, const __nv_bfloat16* w_conv,
                                  __nv_bfloat16* conv_state, __nv_bfloat16* x_out, int T, int C, int K) {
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
    }
    if (hist > 0) st[0] = s0;
    if (hist > 1) st[1] = s1;
    if (hist > 2) st[2] = s2;
}

__global__ void k_gdp_recurrence(const __nv_bfloat16* conv_out, const __nv_bfloat16* b_in, const __nv_bfloat16* a_in,
                                 const float* A_log, const float* dt_bias, float* ssm_state, __nv_bfloat16* out,
                                 int T, int M, int H, int HV, int K, int V) {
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

    for (int t = 0; t < T; ++t) {
        const __nv_bfloat16* row = conv_out + static_cast<int64_t>(t) * cdim;
        if (tid == 0) {
            float a_val = __bfloat162float(a_in[static_cast<int64_t>(t) * HV + hv]);
            s_decay = expf(neg_A * d_softplus(a_val + dt_b));
            for (int s = 0; s < M; ++s) {
                s_beta[s] = d_sigmoid(__bfloat162float(b_in[(static_cast<int64_t>(t) * M + s) * HV + hv]));
            }
        }
        if (tid < K) {
            s_q[tid] = __bfloat162float(row[static_cast<int64_t>(M) * vdim + static_cast<int64_t>(M) * kdim + h * K + tid]);
        }
        __syncthreads();
        float qsq = (tid < K) ? (s_q[tid] * s_q[tid]) : 0.0f;
        float qinv = scale * rsqrtf(block_sum(qsq, s_red) + 1e-6f);
        if (tid < K) s_q[tid] *= qinv;

        for (int s = 0; s < M; ++s) {
            if (tid < K) {
                s_k[s][tid] = __bfloat162float(row[static_cast<int64_t>(M) * vdim + static_cast<int64_t>(s) * kdim + h * K + tid]);
            }
            if (tid < V) {
                s_v[s][tid] = __bfloat162float(row[static_cast<int64_t>(s) * vdim + hv * V + tid]);
            }
            __syncthreads();
            float ksq = (tid < K) ? (s_k[s][tid] * s_k[s][tid]) : 0.0f;
            float kinv = rsqrtf(block_sum(ksq, s_red) + 1e-6f);
            if (tid < K) s_k[s][tid] *= kinv;
        }
        __syncthreads();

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
        __syncthreads();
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
    float ss = 0.0f;
    for (int i = threadIdx.x; i < group_size; i += blockDim.x) {
        float y = __bfloat162float(x[row_base + i]) * d_silu(__bfloat162float(z[row_base + i]));
        ss = fmaf(y, y, ss);
    }
    float total = block_sum(ss, smem);
    float rstd = rsqrtf(total / static_cast<float>(group_size) + eps);
    for (int i = threadIdx.x; i < group_size; i += blockDim.x) {
        float y = __bfloat162float(x[row_base + i]) * d_silu(__bfloat162float(z[row_base + i]));
        float n0 = __bfloat162float(__float2bfloat16(y * rstd));
        out[row_base + i] = __float2bfloat16(n0 * __bfloat162float(w[w_base + i]));
    }
}

__global__ void k_kv_cache_write(const __nv_bfloat16* k_in, const __nv_bfloat16* v_in,
                                 __nv_bfloat16* k_cache, __nv_bfloat16* v_cache,
                                 int T, int kv_dim, int start_pos) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (idx >= kv_dim || t >= T) return;
    int64_t dst = static_cast<int64_t>(start_pos + t) * kv_dim + idx;
    int64_t src = static_cast<int64_t>(t) * kv_dim + idx;
    k_cache[dst] = k_in[src];
    v_cache[dst] = v_in[src];
}

__global__ void k_gqa_attn(const __nv_bfloat16* q_in, const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache,
                           __nv_bfloat16* out, int T, int n_q_heads, int n_kv_heads, int head_dim,
                           int start_pos, float scale) {
    int qh = blockIdx.x;
    int t = blockIdx.y;
    int lane = threadIdx.x & 31;
    if (qh >= n_q_heads || t >= T) return;
    int kv_h = qh / (n_q_heads / n_kv_heads);
    int kv_dim = n_kv_heads * head_dim;
    int q_dim = n_q_heads * head_dim;
    int seq_len = start_pos + t + 1;

    const __nv_bfloat16* qr = q_in + static_cast<int64_t>(t) * q_dim + qh * head_dim;
    float q0 = __bfloat162float(qr[lane * 4 + 0]);
    float q1 = __bfloat162float(qr[lane * 4 + 1]);
    float q2 = __bfloat162float(qr[lane * 4 + 2]);
    float q3 = __bfloat162float(qr[lane * 4 + 3]);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float m_max = -INFINITY;
    float l_sum = 0.0f;

    for (int pos = 0; pos < seq_len; ++pos) {
        int64_t off = static_cast<int64_t>(pos) * kv_dim + kv_h * head_dim + lane * 4;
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

}

void embed_rows(const int32_t* ids, const __nv_bfloat16* table, __nv_bfloat16* out, int T, int D, cudaStream_t s) {
    k_embed_rows<<<dim3((D + 255) / 256, T), 256, 0, s>>>(ids, table, out, T, D);
}

void argmax_f32(const float* logits, int32_t* out_id, int V, cudaStream_t s) {
    k_argmax_f32<<<1, 256, 0, s>>>(logits, out_id, V);
}

void bf16_linear(const __nv_bfloat16* x, const __nv_bfloat16* w, const __nv_bfloat16* bias,
                 __nv_bfloat16* y_bf, float* y_f32, int T, int N, int K,
                 bool apply_relu2, bool out_fp32, cudaStream_t s) {
    k_bf16_linear<<<dim3((N + 3) / 4, T), 128, 0, s>>>(x, w, bias, y_bf, y_f32, T, N, K, apply_relu2 ? 1 : 0, out_fp32 ? 1 : 0);
}

void mxfp8_linear(const __nv_bfloat16* x, const uint8_t* w_fp8, const uint8_t* w_sc, const __nv_bfloat16* bias,
                  __nv_bfloat16* y_bf, float* y_f32, int T, int N, int K,
                  bool apply_relu2, bool out_fp32, cudaStream_t s) {
    k_mxfp8_linear<<<dim3((N + 3) / 4, T), 128, 0, s>>>(x, w_fp8, w_sc, bias, y_bf, y_f32, T, N, K, apply_relu2 ? 1 : 0, out_fp32 ? 1 : 0);
}

void nvfp4_linear(const __nv_bfloat16* x, const uint8_t* w_pk, const uint8_t* w_sc, float scale2, const __nv_bfloat16* bias,
                  __nv_bfloat16* y_bf, float* y_f32, int T, int N, int K,
                  bool apply_relu2, bool out_fp32, cudaStream_t s) {
    k_nvfp4_linear<<<dim3((N + 3) / 4, T), 128, 0, s>>>(x, w_pk, w_sc, scale2, bias, y_bf, y_f32, T, N, K, apply_relu2 ? 1 : 0, out_fp32 ? 1 : 0);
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

void mul_vec_bf16(__nv_bfloat16* x, const __nv_bfloat16* v, int T, int D, cudaStream_t s) {
    k_mul_vec_bf16<<<dim3((D + 255) / 256, T), 256, 0, s>>>(x, v, T, D);
}

void gated_residual_add_bf16(__nv_bfloat16* residual, const __nv_bfloat16* branch, const __nv_bfloat16* gate, int T, int D, cudaStream_t s) {
    k_gated_residual_add_bf16<<<dim3((D + 255) / 256, T), 256, 0, s>>>(residual, branch, gate, T, D);
}

void add_bf16(const __nv_bfloat16* a, const __nv_bfloat16* b, __nv_bfloat16* out, int T, int D, cudaStream_t s) {
    k_add_bf16<<<dim3((D + 255) / 256, T), 256, 0, s>>>(a, b, out, T, D);
}

void concat_vkq_bf16(const __nv_bfloat16* v_in, const __nv_bfloat16* k_in, const __nv_bfloat16* q_in,
                     __nv_bfloat16* out, int T, int v_dim, int k_dim, int q_dim, cudaStream_t s) {
    int cd = v_dim + k_dim + q_dim;
    k_concat_vkq_bf16<<<dim3((cd + 255) / 256, T), 256, 0, s>>>(v_in, k_in, q_in, out, T, v_dim, k_dim, q_dim);
}

void gdp_conv1d_silu(const __nv_bfloat16* x_in, const __nv_bfloat16* w_conv, __nv_bfloat16* conv_state,
                     __nv_bfloat16* x_out, int T, int C, int K, cudaStream_t s) {
    k_gdp_conv1d_silu<<<(C + 255) / 256, 256, 0, s>>>(x_in, w_conv, conv_state, x_out, T, C, K);
}

void gdp_recurrence(const __nv_bfloat16* conv_out, const __nv_bfloat16* b_in, const __nv_bfloat16* a_in,
                    const float* A_log, const float* dt_bias, float* ssm_state, __nv_bfloat16* out,
                    int T, int M, int H, int HV, int K, int V, cudaStream_t s) {
    k_gdp_recurrence<<<HV, 256, 0, s>>>(conv_out, b_in, a_in, A_log, dt_bias, ssm_state, out, T, M, H, HV, K, V);
}

void gdp_gated_group_rmsnorm(const __nv_bfloat16* x, const __nv_bfloat16* z, const __nv_bfloat16* w,
                             __nv_bfloat16* out, int T, int D, int group_size, float eps, cudaStream_t s) {
    k_gdp_gated_group_rmsnorm<<<dim3(D / group_size, T), 256, 0, s>>>(x, z, w, out, T, D, group_size, eps);
}

void kv_cache_write(const __nv_bfloat16* k_in, const __nv_bfloat16* v_in,
                    __nv_bfloat16* k_cache, __nv_bfloat16* v_cache,
                    int T, int n_kv_heads, int head_dim, int start_pos, cudaStream_t s) {
    int kv_dim = n_kv_heads * head_dim;
    k_kv_cache_write<<<dim3((kv_dim + 255) / 256, T), 256, 0, s>>>(k_in, v_in, k_cache, v_cache, T, kv_dim, start_pos);
}

void gqa_attn(const __nv_bfloat16* q_in, const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache,
              __nv_bfloat16* out, int T, int n_q_heads, int n_kv_heads, int head_dim,
              int start_pos, float scale, cudaStream_t s) {
    k_gqa_attn<<<dim3(n_q_heads, T), 32, 0, s>>>(q_in, k_cache, v_cache, out, T, n_q_heads, n_kv_heads, head_dim, start_pos, scale);
}

}
