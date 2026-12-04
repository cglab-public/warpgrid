#include "qwen4_kernels.cuh"
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <float.h>
#include <math.h>
#include <algorithm>

namespace ink {

__device__ __forceinline__ float q4_fp8_e4m3_to_f32(uint8_t b) {
    __nv_fp8_e4m3 v;
    v.__x = b;
    return (float)v;
}

__device__ __forceinline__ float q4_e2m1_to_f32(uint8_t nib) {
    static constexpr float kLut[16] = {
         0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return kLut[nib & 0xF];
}

__device__ __forceinline__ float q4_silu(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float q4_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float q4_softplus(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

__device__ __forceinline__ float q4_warp_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFF, v, off);
    return v;
}

__device__ __forceinline__ float q4_block_sum(float v, float* smem) {
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int nwarps = (blockDim.x + 31) >> 5;
    v = q4_warp_sum(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    float out = (threadIdx.x < nwarps) ? smem[threadIdx.x] : 0.0f;
    if (wid == 0) out = q4_warp_sum(out);
    if (threadIdx.x == 0) smem[0] = out;
    __syncthreads();
    return smem[0];
}

// ---------------------------------------------------------------------------
// 1. Gemma-style (1 + w) RMSNorm (supports grouped normalization)
// ---------------------------------------------------------------------------
__global__ void qwen4_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int total_dim, int group_size, float eps) {
    int num_groups = total_dim / group_size;
    int row = blockIdx.x / num_groups;
    int g   = blockIdx.x % num_groups;
    int base = row * total_dim + g * group_size;
    int wbase = g * group_size;

    __shared__ float smem[32];
    float ss = 0.0f;
    for (int i = threadIdx.x; i < group_size; i += blockDim.x) {
        float v = __bfloat162float(x[base + i]);
        ss += v * v;
    }
    ss = q4_block_sum(ss, smem);
    float inv = rsqrtf(ss / (float)group_size + eps);
    for (int i = threadIdx.x; i < group_size; i += blockDim.x) {
        float v = __bfloat162float(x[base + i]);
        float wi = 1.0f + __bfloat162float(w[wbase + i]);
        out[base + i] = __float2bfloat16(v * inv * wi);
    }
}

void launch_qwen4_rmsnorm(
    const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* out,
    int rows, int total_dim, int group_size, float eps, cudaStream_t stream) {
    int num_groups = total_dim / group_size;
    int blocks = rows * num_groups;
    int threads = (group_size >= 256) ? 256 : 128;
    qwen4_rmsnorm_kernel<<<blocks, threads, 0, stream>>>(x, w, out, total_dim, group_size, eps);
}

// ---------------------------------------------------------------------------
// 2. Hyper-Connections helpers
// ---------------------------------------------------------------------------
__global__ void qwen4_hc_silu_scale_kernel(__nv_bfloat16* x, int n, float inv_hc) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float v = __bfloat162float(x[idx]) * inv_hc;
        x[idx] = __float2bfloat16(q4_silu(v));
    }
}

void launch_qwen4_hc_silu_scale(__nv_bfloat16* x, int n, float inv_hc, cudaStream_t stream) {
    int threads = 256;
    qwen4_hc_silu_scale_kernel<<<(n + threads - 1) / threads, threads, 0, stream>>>(x, n, inv_hc);
}

__global__ void qwen4_hc_mix_kernel(
    const __nv_bfloat16* __restrict__ x_norm,
    const __nv_bfloat16* __restrict__ up_logits,
    __nv_bfloat16* __restrict__ mixed_out,
    int T, int hc_count, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * D) return;
    int t = idx / D;
    int d = idx % D;
    float acc = 0.0f;
    for (int s = 0; s < hc_count; ++s) {
        int off = (t * hc_count + s) * D + d;
        float w = q4_sigmoid(__bfloat162float(up_logits[off]));
        acc += w * __bfloat162float(x_norm[off]);
    }
    mixed_out[idx] = __float2bfloat16(acc / (float)hc_count);
}

void launch_qwen4_hc_mix(
    const __nv_bfloat16* x_norm, const __nv_bfloat16* up_logits, __nv_bfloat16* mixed_out,
    int T, int hc_count, int D, cudaStream_t stream) {
    int n = T * D;
    int threads = 256;
    qwen4_hc_mix_kernel<<<(n + threads - 1) / threads, threads, 0, stream>>>(
        x_norm, up_logits, mixed_out, T, hc_count, D);
}

__global__ void qwen4_hc_inject_kernel(
    const __nv_bfloat16* __restrict__ hyper_in,
    const __nv_bfloat16* __restrict__ sub_out,
    const __nv_bfloat16* __restrict__ inj_logits,
    __nv_bfloat16* __restrict__ hyper_out,
    int T, int hc_count, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = T * hc_count * D;
    if (idx >= total) return;
    int d = idx % D;
    int ts = idx / D;
    int t = ts / hc_count;
    int s = ts % hc_count;
    float w = 2.0f * q4_sigmoid(__bfloat162float(inj_logits[t * hc_count + s]) / (float)hc_count);
    float val = __bfloat162float(hyper_in[idx]) + w * __bfloat162float(sub_out[t * D + d]);
    hyper_out[idx] = __float2bfloat16(val);
}

void launch_qwen4_hc_inject(
    const __nv_bfloat16* hyper_in, const __nv_bfloat16* sub_out,
    const __nv_bfloat16* inj_logits, __nv_bfloat16* hyper_out,
    int T, int hc_count, int D, cudaStream_t stream) {
    int n = T * hc_count * D;
    int threads = 256;
    qwen4_hc_inject_kernel<<<(n + threads - 1) / threads, threads, 0, stream>>>(
        hyper_in, sub_out, inj_logits, hyper_out, T, hc_count, D);
}

__global__ void qwen4_repeat_hc_kernel(
    const __nv_bfloat16* __restrict__ embed, __nv_bfloat16* __restrict__ hyper_out,
    int T, int hc_count, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * hc_count * D) return;
    int d = idx % D;
    int t = (idx / D) / hc_count;
    hyper_out[idx] = embed[t * D + d];
}

void launch_qwen4_repeat_hc(
    const __nv_bfloat16* embed, __nv_bfloat16* hyper_out,
    int T, int hc_count, int D, cudaStream_t stream) {
    int n = T * hc_count * D;
    int threads = 256;
    qwen4_repeat_hc_kernel<<<(n + threads - 1) / threads, threads, 0, stream>>>(embed, hyper_out, T, hc_count, D);
}

// ---------------------------------------------------------------------------
// 3. PLE N-gram Embedding Lookup (128-shard FP8) + Gate + Dilated Conv1d
// ---------------------------------------------------------------------------
__global__ void qwen4_ple_ngram_lookup_kernel(
    const int32_t* __restrict__ d_tokens, int T, int32_t eos_token_id,
    int64_t* __restrict__ d_slot_tok_hist,
    const int64_t* __restrict__ d_mult,
    const int64_t* __restrict__ d_head_vs,
    const int64_t* __restrict__ d_head_off,
    const uint8_t* const* __restrict__ d_shard_ptrs,
    int64_t rows_per_shard, float weight_scale,
    __nv_bfloat16* __restrict__ d_out) {
    // Grid: (T, 16), Block: 128 threads (1 head_dim_per_ngram = 128)
    int t = blockIdx.x;
    int h = blockIdx.y;
    int d = threadIdx.x;

    // Fetch token history at positions [t+2, t+1, t] in [hist0, hist1, tok[0..T-1]]
    auto get_hist = [&](int idx) -> int64_t {
        if (idx < 2) return d_slot_tok_hist[idx];
        return (int64_t)d_tokens[idx - 2];
    };
    int cur_idx = t + 2;
    int64_t s0 = get_hist(cur_idx);
    int64_t prev1 = get_hist(cur_idx - 1);
    int64_t prev2 = get_hist(cur_idx - 2);
    // _shift_right_ignore_eos: if prev1 == eos, segment starts at cur_idx -> both s1 and s2 = eos
    // if prev1 != eos and prev2 == eos, segment starts at cur_idx-1 -> s1 = prev1, s2 = eos
    int64_t s1 = (prev1 == (int64_t)eos_token_id) ? (int64_t)eos_token_id : prev1;
    int64_t s2 = (prev1 == (int64_t)eos_token_id || prev2 == (int64_t)eos_token_id)
                     ? (int64_t)eos_token_id
                     : prev2;

    int64_t mixed = (s0 * d_mult[0]) ^ (s1 * d_mult[1]);
    if (h >= 8) {
        mixed ^= (s2 * d_mult[2]);
    }
    int64_t vs = d_head_vs[h];
    int64_t r = mixed % vs;
    if (r < 0) r += vs;
    int64_t global_row = r + d_head_off[h];
    int64_t shard = global_row / rows_per_shard;
    int64_t local_row = global_row % rows_per_shard;

    uint8_t q8 = d_shard_ptrs[shard][local_row * 128 + d];
    float val = q4_fp8_e4m3_to_f32(q8) * weight_scale;
    d_out[(size_t)t * 2048 + h * 128 + d] = __float2bfloat16(val);
}

__global__ void qwen4_ple_update_hist_kernel(
    const int32_t* __restrict__ d_tokens, int T, int64_t* __restrict__ d_slot_tok_hist) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        if (T >= 2) {
            d_slot_tok_hist[0] = (int64_t)d_tokens[T - 2];
            d_slot_tok_hist[1] = (int64_t)d_tokens[T - 1];
        } else if (T == 1) {
            d_slot_tok_hist[0] = d_slot_tok_hist[1];
            d_slot_tok_hist[1] = (int64_t)d_tokens[0];
        }
    }
}

void launch_qwen4_ple_ngram_lookup(
    const int32_t* d_tokens, int T, int32_t eos_token_id,
    int64_t* d_slot_tok_hist,
    const int64_t* d_layer_multipliers,
    const int64_t* d_head_vocab_sizes,
    const int64_t* d_head_offsets,
    const uint8_t* const* d_shard_ptrs,
    int64_t rows_per_shard, float weight_scale,
    __nv_bfloat16* d_out, cudaStream_t stream) {
    dim3 grid(T, 16);
    qwen4_ple_ngram_lookup_kernel<<<grid, 128, 0, stream>>>(
        d_tokens, T, eos_token_id, d_slot_tok_hist,
        d_layer_multipliers, d_head_vocab_sizes, d_head_offsets,
        d_shard_ptrs, rows_per_shard, weight_scale, d_out);
    qwen4_ple_update_hist_kernel<<<1, 1, 0, stream>>>(d_tokens, T, d_slot_tok_hist);
}

__global__ void qwen4_ple_gate_kernel(
    const __nv_bfloat16* __restrict__ key_norm,
    const __nv_bfloat16* __restrict__ query_norm,
    const __nv_bfloat16* __restrict__ value,
    __nv_bfloat16* __restrict__ gated_out,
    int hc_count, int D) {
    int ts = blockIdx.x;
    int t = ts / hc_count;
    int base = ts * D;

    __shared__ float smem[32];
    float dot = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        dot += __bfloat162float(key_norm[base + d]) * __bfloat162float(query_norm[base + d]);
    }
    dot = q4_block_sum(dot, smem);
    float g = dot * rsqrtf((float)D);
    float gs = copysignf(sqrtf(fmaxf(fabsf(g), 1e-6f)), g);
    float gate = q4_sigmoid(gs);
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        gated_out[base + d] = __float2bfloat16(gate * __bfloat162float(value[t * D + d]));
    }
}

void launch_qwen4_ple_gate(
    const __nv_bfloat16* key_norm, const __nv_bfloat16* query_norm,
    const __nv_bfloat16* value, __nv_bfloat16* gated_out,
    int T, int hc_count, int D, cudaStream_t stream) {
    qwen4_ple_gate_kernel<<<T * hc_count, 256, 0, stream>>>(
        key_norm, query_norm, value, gated_out, hc_count, D);
}

__global__ void qwen4_dilated_conv1d_silu_add_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ conv_w,
    __nv_bfloat16* __restrict__ conv_state,
    __nv_bfloat16* __restrict__ out,
    int T, int C, int K, int dilation) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    int state_len = (K - 1) * dilation;
    float w0 = __bfloat162float(conv_w[c * K + 0]);
    float w1 = __bfloat162float(conv_w[c * K + 1]);
    float w2 = __bfloat162float(conv_w[c * K + 2]);
    float w3 = __bfloat162float(conv_w[c * K + 3]);

    // Keep ring of last state_len values in local array (max state_len = 9)
    float hist[12];
    for (int i = 0; i < state_len; ++i) {
        hist[i] = __bfloat162float(conv_state[(size_t)i * C + c]);
    }
    for (int t = 0; t < T; ++t) {
        float cur = __bfloat162float(x[(size_t)t * C + c]);
        // Tap positions: cur (t), t - d, t - 2d, t - 3d
        // In hist (oldest at 0, newest at state_len-1):
        // t - 3d = hist[0], t - 2d = hist[d], t - d = hist[2d]
        float acc = w0 * hist[0] + w1 * hist[dilation] + w2 * hist[2 * dilation] + w3 * cur;
        float res = __bfloat162float(residual[(size_t)t * C + c]);
        out[(size_t)t * C + c] = __float2bfloat16(res + q4_silu(acc));
        for (int i = 0; i < state_len - 1; ++i) hist[i] = hist[i + 1];
        hist[state_len - 1] = cur;
    }
    for (int i = 0; i < state_len; ++i) {
        conv_state[(size_t)i * C + c] = __float2bfloat16(hist[i]);
    }
}

void launch_qwen4_dilated_conv1d_silu_add(
    const __nv_bfloat16* x, const __nv_bfloat16* residual,
    const __nv_bfloat16* conv_w, __nv_bfloat16* conv_state,
    __nv_bfloat16* out, int T, int C, int K, int dilation, cudaStream_t stream) {
    int threads = 256;
    qwen4_dilated_conv1d_silu_add_kernel<<<(C + threads - 1) / threads, threads, 0, stream>>>(
        x, residual, conv_w, conv_state, out, T, C, K, dilation);
}

// ---------------------------------------------------------------------------
// 4. Linear Attention (Gated DeltaNet)
// ---------------------------------------------------------------------------
__global__ void qwen4_causal_conv1d_silu_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ conv_w,
    __nv_bfloat16* __restrict__ conv_state,
    __nv_bfloat16* __restrict__ out,
    int T, int C, int K) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float w0 = __bfloat162float(conv_w[c * K + 0]);
    float w1 = __bfloat162float(conv_w[c * K + 1]);
    float w2 = __bfloat162float(conv_w[c * K + 2]);
    float w3 = __bfloat162float(conv_w[c * K + 3]);
    float s0 = __bfloat162float(conv_state[0 * C + c]);
    float s1 = __bfloat162float(conv_state[1 * C + c]);
    float s2 = __bfloat162float(conv_state[2 * C + c]);
    for (int t = 0; t < T; ++t) {
        float cur = __bfloat162float(x[(size_t)t * C + c]);
        float acc = w0 * s0 + w1 * s1 + w2 * s2 + w3 * cur;
        out[(size_t)t * C + c] = __float2bfloat16(q4_silu(acc));
        s0 = s1;
        s1 = s2;
        s2 = cur;
    }
    conv_state[0 * C + c] = __float2bfloat16(s0);
    conv_state[1 * C + c] = __float2bfloat16(s1);
    conv_state[2 * C + c] = __float2bfloat16(s2);
}

void launch_qwen4_causal_conv1d_silu(
    const __nv_bfloat16* x, const __nv_bfloat16* conv_w, __nv_bfloat16* conv_state,
    __nv_bfloat16* out, int T, int C, int K, cudaStream_t stream) {
    int threads = 256;
    qwen4_causal_conv1d_silu_kernel<<<(C + threads - 1) / threads, threads, 0, stream>>>(
        x, conv_w, conv_state, out, T, C, K);
}

// 1 block per V-head (32 blocks), 128 threads per block (thread j owns column j of S[hv, 0..127, j])
__global__ void qwen4_gated_delta_rule_kernel(
    const __nv_bfloat16* __restrict__ qkv_conv,
    const __nv_bfloat16* __restrict__ a_in,
    const __nv_bfloat16* __restrict__ b_in,
    const __nv_bfloat16* __restrict__ A_log,
    const __nv_bfloat16* __restrict__ dt_bias,
    float* __restrict__ state, // [num_v_heads, 128, 128]
    __nv_bfloat16* __restrict__ out, // [T, num_v_heads, 128]
    int T, int num_k_heads, int num_v_heads, int head_dim) {
    int hv = blockIdx.x;
    int hk = hv / (num_v_heads / num_k_heads);
    int j = threadIdx.x; // 0..127 (v_dim col)

    int key_dim = num_k_heads * head_dim;
    int val_dim = num_v_heads * head_dim;
    int qkv_stride = key_dim * 2 + val_dim;

    float* S_head = state + (size_t)hv * head_dim * head_dim;
    float s_col[128];
    #pragma unroll 4
    for (int i = 0; i < 128; ++i) {
        s_col[i] = S_head[i * 128 + j];
    }

    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float smem[32];

    float neg_exp_A = -expf(__bfloat162float(A_log[hv]));
    float dt_b = __bfloat162float(dt_bias[hv]);
    float q_scale = rsqrtf((float)head_dim);

    for (int t = 0; t < T; ++t) {
        const __nv_bfloat16* row = qkv_conv + (size_t)t * qkv_stride;
        float q_val = __bfloat162float(row[hk * 128 + j]);
        float k_val = __bfloat162float(row[key_dim + hk * 128 + j]);
        float v_val = __bfloat162float(row[2 * key_dim + hv * 128 + j]);

        // L2-norm Q and K across 128 dims (FLA style: rsqrt(sum(x^2) + 1e-6))
        float q_ss = q4_block_sum(q_val * q_val, smem);
        s_q[j] = q_val * rsqrtf(q_ss + 1e-6f) * q_scale;
        float k_ss = q4_block_sum(k_val * k_val, smem);
        s_k[j] = k_val * rsqrtf(k_ss + 1e-6f);
        __syncthreads();

        float a_val = __bfloat162float(a_in[(size_t)t * num_v_heads + hv]);
        float b_val = __bfloat162float(b_in[(size_t)t * num_v_heads + hv]);
        float beta = q4_sigmoid(b_val);
        float decay = expf(neg_exp_A * q4_softplus(a_val + dt_b));

        float kv_mem = 0.0f;
        #pragma unroll 4
        for (int i = 0; i < 128; ++i) {
            float s_ij = s_col[i] * decay;
            s_col[i] = s_ij;
            kv_mem += s_ij * s_k[i];
        }
        float delta = (v_val - kv_mem) * beta;
        float o_j = 0.0f;
        #pragma unroll 4
        for (int i = 0; i < 128; ++i) {
            float s_ij = s_col[i] + s_k[i] * delta;
            s_col[i] = s_ij;
            o_j += s_ij * s_q[i];
        }
        out[(size_t)t * val_dim + hv * 128 + j] = __float2bfloat16(o_j);
        __syncthreads();
    }

    #pragma unroll 4
    for (int i = 0; i < 128; ++i) {
        S_head[i * 128 + j] = s_col[i];
    }
}

void launch_qwen4_gated_delta_rule(
    const __nv_bfloat16* qkv_conv, const __nv_bfloat16* a, const __nv_bfloat16* b,
    const __nv_bfloat16* A_log, const __nv_bfloat16* dt_bias,
    float* state, __nv_bfloat16* out,
    int T, int num_k_heads, int num_v_heads, int head_dim, cudaStream_t stream) {
    qwen4_gated_delta_rule_kernel<<<num_v_heads, 128, 0, stream>>>(
        qkv_conv, a, b, A_log, dt_bias, state, out, T, num_k_heads, num_v_heads, head_dim);
}

__global__ void qwen4_rmsnorm_gated_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ z,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int head_dim, float eps, bool use_sigmoid) {
    int row = blockIdx.x;
    int base = row * head_dim;
    __shared__ float smem[32];
    float ss = 0.0f;
    for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
        float v = __bfloat162float(x[base + i]);
        ss += v * v;
    }
    ss = q4_block_sum(ss, smem);
    float inv = rsqrtf(ss / (float)head_dim + eps);
    for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
        float v = __bfloat162float(x[base + i]) * inv;
        // 1-centered weight (NO 1+w)
        float vn = __bfloat162float(__float2bfloat16(v)) * __bfloat162float(w[i]);
        float gv = __bfloat162float(z[base + i]);
        float g = use_sigmoid ? q4_sigmoid(gv) : q4_silu(gv);
        out[base + i] = __float2bfloat16(vn * g);
    }
}

void launch_qwen4_rmsnorm_gated(
    const __nv_bfloat16* x, const __nv_bfloat16* z, const __nv_bfloat16* w,
    __nv_bfloat16* out, int rows, int head_dim, float eps, bool use_sigmoid, cudaStream_t stream) {
    qwen4_rmsnorm_gated_kernel<<<rows, 128, 0, stream>>>(x, z, w, out, head_dim, eps, use_sigmoid);
}

// ---------------------------------------------------------------------------
// 5. Full Attention Q/K Prep + Partial RoPE + KV Cache + QSA Indexer
// ---------------------------------------------------------------------------
__device__ __forceinline__ void q4_apply_rope_pair(
    float& x0, float& x1, int pair_idx, int pos, int rotary_dim, float rope_theta) {
    float freq = powf(rope_theta, -2.0f * (float)pair_idx / (float)rotary_dim);
    float ang = (float)pos * freq;
    float c = cosf(ang);
    float s = sinf(ang);
    float r0 = x0 * c - x1 * s;
    float r1 = x1 * c + x0 * s;
    x0 = r0;
    x1 = r1;
}

__global__ void qwen4_attn_qk_prep_kernel(
    const __nv_bfloat16* __restrict__ q_proj_out, // [T, Hq, 2*HD]
    const __nv_bfloat16* __restrict__ k_in,       // [T, Hkv, HD]
    const __nv_bfloat16* __restrict__ v_in,       // [T, Hkv, HD]
    const __nv_bfloat16* __restrict__ q_norm_w,   // [HD]
    const __nv_bfloat16* __restrict__ k_norm_w,   // [HD]
    __nv_bfloat16* __restrict__ q_out,            // [T, Hq, HD]
    __nv_bfloat16* __restrict__ gate_out,         // [T, Hq, HD]
    __nv_bfloat16* __restrict__ k_cache,          // [max_seq, Hkv, HD]
    __nv_bfloat16* __restrict__ v_cache,          // [max_seq, Hkv, HD]
    int T, int start_pos, int Hq, int Hkv, int head_dim, int rotary_dim,
    float rope_theta, float eps) {
    // Grid: (T, Hq + Hkv), Block: 256 (head_dim=256)
    int t = blockIdx.x;
    int h = blockIdx.y;
    int d = threadIdx.x;
    int pos = start_pos + t;
    __shared__ float smem[32];
    __shared__ float s_buf[256];

    if (h < Hq) {
        size_t in_base = ((size_t)t * Hq + h) * (2 * head_dim);
        size_t out_base = ((size_t)t * Hq + h) * head_dim;
        float qv = __bfloat162float(q_proj_out[in_base + d]);
        gate_out[out_base + d] = q_proj_out[in_base + head_dim + d];
        float ss = q4_block_sum(qv * qv, smem);
        float inv = rsqrtf(ss / (float)head_dim + eps);
        s_buf[d] = qv * inv * (1.0f + __bfloat162float(q_norm_w[d]));
        __syncthreads();
        int half_r = rotary_dim / 2;
        if (d < half_r) {
            float x0 = s_buf[d];
            float x1 = s_buf[d + half_r];
            q4_apply_rope_pair(x0, x1, d, pos, rotary_dim, rope_theta);
            q_out[out_base + d] = __float2bfloat16(x0);
            q_out[out_base + d + half_r] = __float2bfloat16(x1);
        } else if (d >= rotary_dim) {
            q_out[out_base + d] = __float2bfloat16(s_buf[d]);
        }
    } else {
        int kh = h - Hq;
        size_t in_base = ((size_t)t * Hkv + kh) * head_dim;
        size_t cache_base = ((size_t)pos * Hkv + kh) * head_dim;
        v_cache[cache_base + d] = v_in[in_base + d];
        float kv = __bfloat162float(k_in[in_base + d]);
        float ss = q4_block_sum(kv * kv, smem);
        float inv = rsqrtf(ss / (float)head_dim + eps);
        s_buf[d] = kv * inv * (1.0f + __bfloat162float(k_norm_w[d]));
        __syncthreads();
        int half_r = rotary_dim / 2;
        if (d < half_r) {
            float x0 = s_buf[d];
            float x1 = s_buf[d + half_r];
            q4_apply_rope_pair(x0, x1, d, pos, rotary_dim, rope_theta);
            k_cache[cache_base + d] = __float2bfloat16(x0);
            k_cache[cache_base + d + half_r] = __float2bfloat16(x1);
        } else if (d >= rotary_dim) {
            k_cache[cache_base + d] = __float2bfloat16(s_buf[d]);
        }
    }
}

void launch_qwen4_attn_qk_prep_and_cache(
    const __nv_bfloat16* q_proj_out, const __nv_bfloat16* k_in, const __nv_bfloat16* v_in,
    const __nv_bfloat16* q_norm_w, const __nv_bfloat16* k_norm_w,
    __nv_bfloat16* q_out, __nv_bfloat16* gate_out,
    __nv_bfloat16* k_cache, __nv_bfloat16* v_cache,
    int T, int start_pos, int Hq, int Hkv, int head_dim, int rotary_dim,
    float rope_theta, float eps, cudaStream_t stream) {
    dim3 grid(T, Hq + Hkv);
    qwen4_attn_qk_prep_kernel<<<grid, head_dim, 0, stream>>>(
        q_proj_out, k_in, v_in, q_norm_w, k_norm_w,
        q_out, gate_out, k_cache, v_cache,
        T, start_pos, Hq, Hkv, head_dim, rotary_dim, rope_theta, eps);
}

// QSA Indexer Q prep (norm + partial RoPE)
__global__ void qwen4_qsa_q_prep_kernel(
    const __nv_bfloat16* __restrict__ idx_qk, // [T, (n_heads+1)*head_dim]
    const __nv_bfloat16* __restrict__ q_norm_w,
    __nv_bfloat16* __restrict__ idx_q_out,    // [T, n_heads, head_dim]
    int T, int start_pos, int n_heads, int head_dim, int rotary_dim,
    float rope_theta, float eps) {
    int t = blockIdx.x;
    int h = blockIdx.y;
    int d = threadIdx.x;
    int pos = start_pos + t;
    __shared__ float smem[32];
    __shared__ float s_buf[128];

    size_t in_base = (size_t)t * (n_heads + 1) * head_dim + h * head_dim;
    size_t out_base = ((size_t)t * n_heads + h) * head_dim;
    float qv = __bfloat162float(idx_qk[in_base + d]);
    float ss = q4_block_sum(qv * qv, smem);
    float inv = rsqrtf(ss / (float)head_dim + eps);
    s_buf[d] = qv * inv * (1.0f + __bfloat162float(q_norm_w[d]));
    __syncthreads();
    int half_r = rotary_dim / 2;
    if (d < half_r) {
        float x0 = s_buf[d];
        float x1 = s_buf[d + half_r];
        q4_apply_rope_pair(x0, x1, d, pos, rotary_dim, rope_theta);
        idx_q_out[out_base + d] = __float2bfloat16(x0);
        idx_q_out[out_base + d + half_r] = __float2bfloat16(x1);
    } else if (d >= rotary_dim) {
        idx_q_out[out_base + d] = __float2bfloat16(s_buf[d]);
    }
}

// QSA Indexer K compression: mean-pool complete 4-token groups -> k_norm -> RoPE at group_start_pos
__global__ void qwen4_qsa_k_compress_kernel(
    const __nv_bfloat16* __restrict__ idx_qk,
    const __nv_bfloat16* __restrict__ k_norm_w,
    __nv_bfloat16* __restrict__ k_tail,
    __nv_bfloat16* __restrict__ comp_k_cache,
    int T, int start_pos, int n_heads, int head_dim, int rotary_dim,
    int compress_ratio, float rope_theta, float eps) {
    // Single block of 128 threads handles sequential tail + completed groups cleanly
    int d = threadIdx.x;
    __shared__ float smem[32];
    __shared__ float s_buf[128];

    int k_offset = n_heads * head_dim;
    int stride = (n_heads + 1) * head_dim;

    for (int t = 0; t < T; ++t) {
        int pos = start_pos + t;
        int slot_in_grp = pos % compress_ratio;
        k_tail[slot_in_grp * head_dim + d] = idx_qk[(size_t)t * stride + k_offset + d];
        __syncthreads();
        if (slot_in_grp == compress_ratio - 1) {
            float sum = 0.0f;
            for (int r = 0; r < compress_ratio; ++r) {
                sum += __bfloat162float(k_tail[r * head_dim + d]);
            }
            float mean_v = __bfloat162float(__float2bfloat16(sum / (float)compress_ratio));
            float ss = q4_block_sum(mean_v * mean_v, smem);
            float inv = rsqrtf(ss / (float)head_dim + eps);
            s_buf[d] = mean_v * inv * (1.0f + __bfloat162float(k_norm_w[d]));
            __syncthreads();
            int grp_idx = pos / compress_ratio;
            int grp_start_pos = grp_idx * compress_ratio;
            int half_r = rotary_dim / 2;
            if (d < half_r) {
                float x0 = s_buf[d];
                float x1 = s_buf[d + half_r];
                q4_apply_rope_pair(x0, x1, d, grp_start_pos, rotary_dim, rope_theta);
                comp_k_cache[(size_t)grp_idx * head_dim + d] = __float2bfloat16(x0);
                comp_k_cache[(size_t)grp_idx * head_dim + d + half_r] = __float2bfloat16(x1);
            } else if (d >= rotary_dim) {
                comp_k_cache[(size_t)grp_idx * head_dim + d] = __float2bfloat16(s_buf[d]);
            }
            __syncthreads();
        }
    }
}

void launch_qwen4_qsa_prep_and_compress(
    const __nv_bfloat16* idx_qk,
    const __nv_bfloat16* q_norm_w, const __nv_bfloat16* k_norm_w,
    __nv_bfloat16* idx_q_out, __nv_bfloat16* k_tail, __nv_bfloat16* comp_k_cache,
    int T, int start_pos, int n_heads, int head_dim, int rotary_dim,
    int compress_ratio, float rope_theta, float eps, cudaStream_t stream) {
    dim3 qgrid(T, n_heads);
    qwen4_qsa_q_prep_kernel<<<qgrid, head_dim, 0, stream>>>(
        idx_qk, q_norm_w, idx_q_out, T, start_pos, n_heads, head_dim, rotary_dim, rope_theta, eps);
    qwen4_qsa_k_compress_kernel<<<1, head_dim, 0, stream>>>(
        idx_qk, k_norm_w, k_tail, comp_k_cache, T, start_pos, n_heads, head_dim, rotary_dim,
        compress_ratio, rope_theta, eps);
}

// QSA group scoring kernel: scores[t, g] = sum_{h=0..3} relu(dot(idx_q[t, h], comp_k[g])) / sqrt(128)
__global__ void qwen4_qsa_score_groups_kernel(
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
    const __nv_bfloat16* ck = comp_k_cache + (size_t)g * idx_dim;
    float total = 0.0f;
    for (int h = 0; h < idx_heads; ++h) {
        const __nv_bfloat16* iq = idx_q + ((size_t)t * idx_heads + h) * idx_dim;
        float dot = 0.0f;
        for (int d = 0; d < idx_dim; ++d) {
            dot += __bfloat162float(iq[d]) * __bfloat162float(ck[d]);
        }
        if (dot > 0.0f) total += dot;
    }
    scores[(size_t)t * num_groups_stride + g] = total * rsqrtf((float)idx_dim);
}

// Select top group_budget groups per query token t (block per t, 256 threads)
__global__ void qwen4_qsa_topk_groups_kernel(
    const float* __restrict__ scores,
    int32_t* __restrict__ selected_groups, // [T, group_budget]
    int T, int start_pos, int num_groups_stride, int compress_ratio, int group_budget) {
    int t = blockIdx.x;
    int pos = start_pos + t;
    int complete_groups = (pos + 1) / compress_ratio;
    int32_t* out = selected_groups + (size_t)t * group_budget;

    if (complete_groups <= group_budget) {
        for (int i = threadIdx.x; i < group_budget; i += blockDim.x) {
            out[i] = (i < complete_groups) ? i : -1;
        }
        return;
    }

    // Simple parallel threshold / top-K via radix/selection on single thread for now (complete_groups <= 65K)
    // Optimize to parallel bitonic/radix topk in hill-climbing if needed.
    const float* row = scores + (size_t)t * num_groups_stride;
    __shared__ float s_val[256];
    __shared__ int32_t s_idx[256];
    // Iterative top-k in chunks: find max, mark selected in shared or use threshold binary search!
    // Binary search on score threshold in 24 iterations -> O(complete_groups / 256 * 24) = super fast!
    float local_min = FLT_MAX, local_max = -FLT_MAX;
    for (int g = threadIdx.x; g < complete_groups; g += blockDim.x) {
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
    s_val[threadIdx.x] = local_max;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s && s_val[threadIdx.x + s] > s_val[threadIdx.x]) s_val[threadIdx.x] = s_val[threadIdx.x + s];
        __syncthreads();
    }
    float hi = s_val[0];

    for (int it = 0; it < 24; ++it) {
        float mid = 0.5f * (lo + hi);
        int cnt = 0;
        for (int g = threadIdx.x; g < complete_groups; g += blockDim.x) {
            if (row[g] >= mid) ++cnt;
        }
        s_idx[threadIdx.x] = cnt;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (threadIdx.x < s) s_idx[threadIdx.x] += s_idx[threadIdx.x + s];
            __syncthreads();
        }
        if (s_idx[0] >= group_budget) lo = mid;
        else hi = mid;
    }
    float thresh = lo;

    __shared__ int write_pos;
    if (threadIdx.x == 0) write_pos = 0;
    __syncthreads();
    // Pass 1: strictly > thresh
    for (int g = threadIdx.x; g < complete_groups; g += blockDim.x) {
        if (row[g] > thresh) {
            int p = atomicAdd(&write_pos, 1);
            if (p < group_budget) out[p] = g;
        }
    }
    __syncthreads();
    // Pass 2: == thresh to fill remaining
    for (int g = threadIdx.x; g < complete_groups; g += blockDim.x) {
        if (row[g] == thresh) {
            int p = atomicAdd(&write_pos, 1);
            if (p < group_budget) out[p] = g;
        }
    }
    __syncthreads();
    for (int i = write_pos + threadIdx.x; i < group_budget; i += blockDim.x) {
        out[i] = -1;
    }
}

// Sparse / Full GQA-8 Attention (head_dim=256) + sigmoid(gate)
// Grid: (T, Hq), Block: 256 threads (1 thread per head_dim element)
__global__ void qwen4_sparse_attn_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ selected_groups, // nullptr if dense (pos+1 <= budget)
    __nv_bfloat16* __restrict__ out,
    int T, int start_pos, int Hq, int Hkv, int head_dim,
    int compress_ratio, int group_budget) {
    int t = blockIdx.x;
    int hq = blockIdx.y;
    int hkv = hq / (Hq / Hkv);
    int d = threadIdx.x; // 0..255
    int pos = start_pos + t;
    float scale = rsqrtf((float)head_dim);

    size_t q_base = ((size_t)t * Hq + hq) * head_dim;
    float q_val = __bfloat162float(q[q_base + d]) * scale;

    __shared__ float smem[32];
    float m_i = -FLT_MAX;
    float l_i = 0.0f;
    float acc = 0.0f;

    auto attend_token = [&](int kv_pos) {
        size_t kv_base = ((size_t)kv_pos * Hkv + hkv) * head_dim;
        float k_val = __bfloat162float(k_cache[kv_base + d]);
        float score = q4_block_sum(q_val * k_val, smem);
        float m_new = fmaxf(m_i, score);
        float alpha = expf(m_i - m_new);
        float p = expf(score - m_new);
        l_i = l_i * alpha + p;
        acc = acc * alpha + p * __bfloat162float(v_cache[kv_base + d]);
        m_i = m_new;
    };

    if (selected_groups == nullptr || (pos + 1) <= group_budget * compress_ratio) {
        for (int kv_pos = 0; kv_pos <= pos; ++kv_pos) {
            attend_token(kv_pos);
        }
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
        // Unfinished tail group
        int complete_groups = (pos + 1) / compress_ratio;
        int tail_start = complete_groups * compress_ratio;
        for (int kv_pos = tail_start; kv_pos <= pos; ++kv_pos) {
            attend_token(kv_pos);
        }
    }

    float o_val = (l_i > 0.0f) ? (acc / l_i) : 0.0f;
    float g_val = q4_sigmoid(__bfloat162float(gate[q_base + d]));
    out[q_base + d] = __float2bfloat16(o_val * g_val);
}

void launch_qwen4_sparse_attn(
    const __nv_bfloat16* q, const __nv_bfloat16* gate,
    const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache,
    const __nv_bfloat16* idx_q, const __nv_bfloat16* comp_k_cache,
    float* d_group_scores, int32_t* d_selected_groups,
    __nv_bfloat16* out,
    int T, int start_pos, int Hq, int Hkv, int head_dim,
    int idx_heads, int idx_dim, int compress_ratio, int budget,
    cudaStream_t stream) {
    int max_pos = start_pos + T - 1;
    int group_budget = budget / compress_ratio;
    const int32_t* sel_ptr = nullptr;
    if (max_pos + 1 > budget) {
        int max_groups = (max_pos + 1) / compress_ratio;
        int threads = 128;
        dim3 sgrid((max_groups + threads - 1) / threads, T);
        qwen4_qsa_score_groups_kernel<<<sgrid, threads, 0, stream>>>(
            idx_q, comp_k_cache, d_group_scores, T, start_pos, max_groups, idx_heads, idx_dim, compress_ratio);
        qwen4_qsa_topk_groups_kernel<<<T, 256, 0, stream>>>(
            d_group_scores, d_selected_groups, T, start_pos, max_groups, compress_ratio, group_budget);
        sel_ptr = d_selected_groups;
    }
    dim3 agrid(T, Hq);
    qwen4_sparse_attn_kernel<<<agrid, head_dim, 0, stream>>>(
        q, gate, k_cache, v_cache, sel_ptr, out, T, start_pos, Hq, Hkv, head_dim, compress_ratio, group_budget);
}

// ---------------------------------------------------------------------------
// 6. MoE Router (E=256, top-8, softmax + norm_topk_prob)
// ---------------------------------------------------------------------------
__global__ void qwen4_moe_router_kernel(
    const __nv_bfloat16* __restrict__ logits,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    int E, int K, bool norm_topk_prob) {
    int t = blockIdx.x;
    int tid = threadIdx.x; // 256 threads for E=256
    __shared__ float s_prob[256];
    __shared__ float smem[32];

    float val = (tid < E) ? __bfloat162float(logits[(size_t)t * E + tid]) : -FLT_MAX;
    // Max reduce
    s_prob[tid] = val;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s && s_prob[tid + s] > s_prob[tid]) s_prob[tid] = s_prob[tid + s];
        __syncthreads();
    }
    float max_v = s_prob[0];
    float ex = (tid < E) ? expf(val - max_v) : 0.0f;
    float sum_ex = q4_block_sum(ex, smem);
    s_prob[tid] = ex / sum_ex;
    __syncthreads();

    if (tid == 0) {
        float wsum = 0.0f;
        for (int k = 0; k < K; ++k) {
            float best_v = -1.0f;
            int best_i = 0;
            for (int e = 0; e < E; ++e) {
                if (s_prob[e] > best_v) {
                    best_v = s_prob[e];
                    best_i = e;
                }
            }
            topk_ids[t * K + k] = best_i;
            topk_weights[t * K + k] = best_v;
            wsum += best_v;
            s_prob[best_i] = -2.0f;
        }
        if (norm_topk_prob && wsum > 0.0f) {
            for (int k = 0; k < K; ++k) topk_weights[t * K + k] /= wsum;
        }
    }
}

void launch_qwen4_moe_router(
    const __nv_bfloat16* logits, int32_t* topk_ids, float* topk_weights,
    int T, int E, int K, bool norm_topk_prob, cudaStream_t stream) {
    qwen4_moe_router_kernel<<<T, 256, 0, stream>>>(logits, topk_ids, topk_weights, E, K, norm_topk_prob);
}

// ---------------------------------------------------------------------------
// 7. ModelOpt NVFP4 MoE (gate_proj + up_proj -> SiLU * up -> down_proj)
// ---------------------------------------------------------------------------
// Pass 1: gate & up + SiLU -> act_buf[t * K + k, inter]
// Grid: (T * K, inter / 4), Block: 128 threads (4 warps, 1 warp per output row)
__global__ void qwen4_moe_nvfp4_gate_up_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int32_t* __restrict__ topk_ids,
    const uint8_t* __restrict__ w_gate, const uint8_t* __restrict__ w_gate_sc, const float* __restrict__ w_gate_gs,
    const uint8_t* __restrict__ w_up,   const uint8_t* __restrict__ w_up_sc,   const float* __restrict__ w_up_gs,
    __nv_bfloat16* __restrict__ act_buf,
    int D, int inter, int K) {
    int tk = blockIdx.x;
    int t = tk / K;
    int e = topk_ids[tk];
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.y * 4 + wid;
    if (row >= inter) return;

    const __nv_bfloat16* x_row = x + (size_t)t * D;
    size_t w_stride_row = (size_t)D / 2;
    size_t sc_stride_row = (size_t)D / 16;
    size_t e_w_off = ((size_t)e * inter + row) * w_stride_row;
    size_t e_sc_off = ((size_t)e * inter + row) * sc_stride_row;

    const uint8_t* wg = w_gate + e_w_off;
    const uint8_t* wg_sc = w_gate_sc + e_sc_off;
    const uint8_t* wu = w_up + e_w_off;
    const uint8_t* wu_sc = w_up_sc + e_sc_off;

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    // Each group of 16 elements = 8 packed bytes. D/16 = 128 groups -> 4 groups per lane!
    int num_groups = D / 16;
    for (int g = lane; g < num_groups; g += 32) {
        float sg = q4_fp8_e4m3_to_f32(wg_sc[g]);
        float su = q4_fp8_e4m3_to_f32(wu_sc[g]);
        float lg = 0.0f, lu = 0.0f;
        int col_base = g * 16;
        int byte_base = g * 8;
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            uint8_t bg = wg[byte_base + b];
            uint8_t bu = wu[byte_base + b];
            float x0 = __bfloat162float(x_row[col_base + b * 2]);
            float x1 = __bfloat162float(x_row[col_base + b * 2 + 1]);
            lg += x0 * q4_e2m1_to_f32(bg & 0xF) + x1 * q4_e2m1_to_f32(bg >> 4);
            lu += x0 * q4_e2m1_to_f32(bu & 0xF) + x1 * q4_e2m1_to_f32(bu >> 4);
        }
        acc_g += lg * sg;
        acc_u += lu * su;
    }
    acc_g = q4_warp_sum(acc_g) * w_gate_gs[e];
    acc_u = q4_warp_sum(acc_u) * w_up_gs[e];
    if (lane == 0) {
        act_buf[(size_t)tk * inter + row] = __float2bfloat16(q4_silu(acc_g) * acc_u);
    }
}

// Pass 2: down_proj weighted sum across K experts -> out[t, D]
// Grid: (T, D / 4), Block: 128 threads (4 warps, 1 warp per output dim d)
__global__ void qwen4_moe_nvfp4_down_kernel(
    const __nv_bfloat16* __restrict__ act_buf,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    const uint8_t* __restrict__ w_down, const uint8_t* __restrict__ w_down_sc, const float* __restrict__ w_down_gs,
    __nv_bfloat16* __restrict__ out,
    int D, int inter, int K) {
    int t = blockIdx.x;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int d = blockIdx.y * 4 + wid;
    if (d >= D) return;

    size_t w_stride_row = (size_t)inter / 2;
    size_t sc_stride_row = (size_t)inter / 16;
    int num_groups = inter / 16; // 512 / 16 = 32 groups -> 1 group per lane!

    float total = 0.0f;
    for (int k = 0; k < K; ++k) {
        int tk = t * K + k;
        int e = topk_ids[tk];
        float rw = topk_weights[tk];
        const __nv_bfloat16* a_row = act_buf + (size_t)tk * inter;
        size_t e_w_off = ((size_t)e * D + d) * w_stride_row;
        size_t e_sc_off = ((size_t)e * D + d) * sc_stride_row;
        const uint8_t* wd = w_down + e_w_off;
        const uint8_t* wd_sc = w_down_sc + e_sc_off;

        float acc = 0.0f;
        for (int g = lane; g < num_groups; g += 32) {
            float sd = q4_fp8_e4m3_to_f32(wd_sc[g]);
            float ld = 0.0f;
            int col_base = g * 16;
            int byte_base = g * 8;
            #pragma unroll
            for (int b = 0; b < 8; ++b) {
                uint8_t bd = wd[byte_base + b];
                float a0 = __bfloat162float(a_row[col_base + b * 2]);
                float a1 = __bfloat162float(a_row[col_base + b * 2 + 1]);
                ld += a0 * q4_e2m1_to_f32(bd & 0xF) + a1 * q4_e2m1_to_f32(bd >> 4);
            }
            acc += ld * sd;
        }
        acc = q4_warp_sum(acc) * w_down_gs[e];
        total += acc * rw;
    }
    if (lane == 0) {
        out[(size_t)t * D + d] = __float2bfloat16(total);
    }
}

void launch_qwen4_moe_nvfp4(
    const __nv_bfloat16* x,
    const int32_t* topk_ids, const float* topk_weights,
    const uint8_t* w_gate, const uint8_t* w_gate_sc, const float* w_gate_gs,
    const uint8_t* w_up,   const uint8_t* w_up_sc,   const float* w_up_gs,
    const uint8_t* w_down, const uint8_t* w_down_sc, const float* w_down_gs,
    __nv_bfloat16* act_buf, __nv_bfloat16* out,
    int T, int D, int inter, int K, cudaStream_t stream) {
    dim3 g1(T * K, (inter + 3) / 4);
    qwen4_moe_nvfp4_gate_up_kernel<<<g1, 128, 0, stream>>>(
        x, topk_ids, w_gate, w_gate_sc, w_gate_gs, w_up, w_up_sc, w_up_gs, act_buf, D, inter, K);
    dim3 g2(T, (D + 3) / 4);
    qwen4_moe_nvfp4_down_kernel<<<g2, 128, 0, stream>>>(
        act_buf, topk_ids, topk_weights, w_down, w_down_sc, w_down_gs, out, D, inter, K);
}

// ---------------------------------------------------------------------------
// 8. Shared Expert, Embed, Argmax
// ---------------------------------------------------------------------------
__global__ void qwen4_swiglu_kernel(
    const __nv_bfloat16* __restrict__ gate, const __nv_bfloat16* __restrict__ up,
    __nv_bfloat16* __restrict__ out, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        out[idx] = __float2bfloat16(q4_silu(__bfloat162float(gate[idx])) * __bfloat162float(up[idx]));
    }
}

void launch_qwen4_swiglu(
    const __nv_bfloat16* gate, const __nv_bfloat16* up, __nv_bfloat16* out,
    int n, cudaStream_t stream) {
    int threads = 256;
    qwen4_swiglu_kernel<<<(n + threads - 1) / threads, threads, 0, stream>>>(gate, up, out, n);
}

__global__ void qwen4_add_gated_shared_kernel(
    __nv_bfloat16* __restrict__ moe_out,
    const __nv_bfloat16* __restrict__ shared_out,
    const __nv_bfloat16* __restrict__ shared_gate_logit,
    int T, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * D) return;
    int t = idx / D;
    float g = q4_sigmoid(__bfloat162float(shared_gate_logit[t]));
    float v = __bfloat162float(moe_out[idx]) + g * __bfloat162float(shared_out[idx]);
    moe_out[idx] = __float2bfloat16(v);
}

void launch_qwen4_add_gated_shared(
    __nv_bfloat16* moe_out, const __nv_bfloat16* shared_out,
    const __nv_bfloat16* shared_gate_logit, int T, int D, cudaStream_t stream) {
    int n = T * D;
    int threads = 256;
    qwen4_add_gated_shared_kernel<<<(n + threads - 1) / threads, threads, 0, stream>>>(
        moe_out, shared_out, shared_gate_logit, T, D);
}

__global__ void qwen4_embed_kernel(
    const __nv_bfloat16* __restrict__ embed_w, const int32_t* __restrict__ d_tokens,
    __nv_bfloat16* __restrict__ out, int T, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * D) return;
    int t = idx / D;
    int d = idx % D;
    int tok = d_tokens[t];
    out[idx] = embed_w[(size_t)tok * D + d];
}

void launch_qwen4_embed(
    const __nv_bfloat16* embed_w, const int32_t* d_tokens, __nv_bfloat16* out,
    int T, int D, cudaStream_t stream) {
    int n = T * D;
    int threads = 256;
    qwen4_embed_kernel<<<(n + threads - 1) / threads, threads, 0, stream>>>(embed_w, d_tokens, out, T, D);
}

__global__ void qwen4_argmax_kernel(
    const __nv_bfloat16* __restrict__ logits, int V, int32_t* __restrict__ d_out_id) {
    __shared__ float s_val[256];
    __shared__ int32_t s_idx[256];
    float best_v = -FLT_MAX;
    int32_t best_i = 0;
    for (int i = threadIdx.x; i < V; i += blockDim.x) {
        float v = __bfloat162float(logits[i]);
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    s_val[threadIdx.x] = best_v;
    s_idx[threadIdx.x] = best_i;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s && s_val[threadIdx.x + s] > s_val[threadIdx.x]) {
            s_val[threadIdx.x] = s_val[threadIdx.x + s];
            s_idx[threadIdx.x] = s_idx[threadIdx.x + s];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) *d_out_id = s_idx[0];
}

void launch_qwen4_argmax(
    const __nv_bfloat16* logits, int V, int32_t* d_out_id, cudaStream_t stream) {
    qwen4_argmax_kernel<<<1, 256, 0, stream>>>(logits, V, d_out_id);
}

} // namespace ink
