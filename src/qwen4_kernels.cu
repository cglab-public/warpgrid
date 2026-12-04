#include "qwen4_kernels.cuh"
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <mma.h>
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
    int T, int C, int K, int dilation,
    __nv_bfloat16* __restrict__ snap_states) {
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
        float acc = w0 * hist[0] + w1 * hist[dilation] + w2 * hist[2 * dilation] + w3 * cur;
        float res = __bfloat162float(residual[(size_t)t * C + c]);
        out[(size_t)t * C + c] = __float2bfloat16(res + q4_silu(acc));
        for (int i = 0; i < state_len - 1; ++i) hist[i] = hist[i + 1];
        hist[state_len - 1] = cur;
        if (snap_states) {
            __nv_bfloat16* dst = snap_states + (size_t)t * state_len * C;
            for (int i = 0; i < state_len; ++i) dst[(size_t)i * C + c] = __float2bfloat16(hist[i]);
        }
    }
    for (int i = 0; i < state_len; ++i) {
        conv_state[(size_t)i * C + c] = __float2bfloat16(hist[i]);
    }
}

void launch_qwen4_dilated_conv1d_silu_add(
    const __nv_bfloat16* x, const __nv_bfloat16* residual,
    const __nv_bfloat16* conv_w, __nv_bfloat16* conv_state,
    __nv_bfloat16* out, int T, int C, int K, int dilation, cudaStream_t stream,
    __nv_bfloat16* snap_states) {
    int threads = 256;
    qwen4_dilated_conv1d_silu_add_kernel<<<(C + threads - 1) / threads, threads, 0, stream>>>(
        x, residual, conv_w, conv_state, out, T, C, K, dilation, snap_states);
}

// ---------------------------------------------------------------------------
// 4. Linear Attention (Gated DeltaNet)
// ---------------------------------------------------------------------------
__global__ void qwen4_causal_conv1d_silu_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ conv_w,
    __nv_bfloat16* __restrict__ conv_state,
    __nv_bfloat16* __restrict__ out,
    int T, int C, int K,
    __nv_bfloat16* __restrict__ snap_states) {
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
        if (snap_states) {
            __nv_bfloat16* dst = snap_states + (size_t)t * 3 * C;
            dst[0 * C + c] = __float2bfloat16(s0);
            dst[1 * C + c] = __float2bfloat16(s1);
            dst[2 * C + c] = __float2bfloat16(s2);
        }
    }
    conv_state[0 * C + c] = __float2bfloat16(s0);
    conv_state[1 * C + c] = __float2bfloat16(s1);
    conv_state[2 * C + c] = __float2bfloat16(s2);
}

void launch_qwen4_causal_conv1d_silu(
    const __nv_bfloat16* x, const __nv_bfloat16* conv_w, __nv_bfloat16* conv_state,
    __nv_bfloat16* out, int T, int C, int K, cudaStream_t stream,
    __nv_bfloat16* snap_states) {
    int threads = 256;
    qwen4_causal_conv1d_silu_kernel<<<(C + threads - 1) / threads, threads, 0, stream>>>(
        x, conv_w, conv_state, out, T, C, K, snap_states);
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
    int T, int num_k_heads, int num_v_heads, int head_dim,
    float* __restrict__ snap_states) {
    // 4 blocks per v-head -> 128 blocks total, 32 columns/block, 4 threads/column (32 floats/thread, zero register spill!)
    int hv = blockIdx.x;
    int col_blk = blockIdx.y; // 0..3
    int hk = hv / (num_v_heads / num_k_heads);
    int tid = threadIdx.x; // 0..127
    int col_local = tid >> 2; // 0..31
    int sub = tid & 3;        // 0..3 (owns rows sub*32 .. sub*32+31)
    int j = col_blk * 32 + col_local;
    int i_base = sub * 32;

    int key_dim = num_k_heads * head_dim;
    int val_dim = num_v_heads * head_dim;
    int qkv_stride = key_dim * 2 + val_dim;

    float* S_head = state + (size_t)hv * head_dim * head_dim;
    float s_reg[32];
    #pragma unroll 4
    for (int r = 0; r < 32; ++r) {
        s_reg[r] = S_head[(i_base + r) * 128 + j];
    }

    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float smem[32];

    float neg_exp_A = -expf(__bfloat162float(A_log[hv]));
    float dt_b = __bfloat162float(dt_bias[hv]);
    float q_scale = rsqrtf((float)head_dim);

    for (int t = 0; t < T; ++t) {
        const __nv_bfloat16* row = qkv_conv + (size_t)t * qkv_stride;
        float q_val = __bfloat162float(row[hk * 128 + tid]);
        float k_val = __bfloat162float(row[key_dim + hk * 128 + tid]);
        float v_val = __bfloat162float(row[2 * key_dim + hv * 128 + j]);

        float q_ss = q4_block_sum(q_val * q_val, smem);
        s_q[tid] = q_val * rsqrtf(q_ss + 1e-6f) * q_scale;
        float k_ss = q4_block_sum(k_val * k_val, smem);
        s_k[tid] = k_val * rsqrtf(k_ss + 1e-6f);
        __syncthreads();

        float a_val = __bfloat162float(a_in[(size_t)t * num_v_heads + hv]);
        float b_val = __bfloat162float(b_in[(size_t)t * num_v_heads + hv]);
        float beta = q4_sigmoid(b_val);
        float decay = expf(neg_exp_A * q4_softplus(a_val + dt_b));

        float kv_mem = 0.0f;
        #pragma unroll 4
        for (int r = 0; r < 32; ++r) {
            float s_ij = s_reg[r] * decay;
            s_reg[r] = s_ij;
            kv_mem += s_ij * s_k[i_base + r];
        }
        kv_mem += __shfl_xor_sync(0xffffffff, kv_mem, 1);
        kv_mem += __shfl_xor_sync(0xffffffff, kv_mem, 2);

        float delta = (v_val - kv_mem) * beta;
        float o_j = 0.0f;
        #pragma unroll 4
        for (int r = 0; r < 32; ++r) {
            float s_ij = s_reg[r] + s_k[i_base + r] * delta;
            s_reg[r] = s_ij;
            o_j += s_ij * s_q[i_base + r];
        }
        o_j += __shfl_xor_sync(0xffffffff, o_j, 1);
        o_j += __shfl_xor_sync(0xffffffff, o_j, 2);

        if (sub == 0) {
            out[(size_t)t * val_dim + hv * 128 + j] = __float2bfloat16(o_j);
        }
        if (snap_states && t < T - 1) {
            float* S_snap = snap_states + ((size_t)t * num_v_heads + hv) * head_dim * head_dim;
            #pragma unroll 4
            for (int r = 0; r < 32; ++r) {
                S_snap[(i_base + r) * 128 + j] = s_reg[r];
            }
        }
        __syncthreads();
    }

    #pragma unroll 4
    for (int r = 0; r < 32; ++r) {
        S_head[(i_base + r) * 128 + j] = s_reg[r];
    }
}

void launch_qwen4_gated_delta_rule(
    const __nv_bfloat16* qkv_conv, const __nv_bfloat16* a, const __nv_bfloat16* b,
    const __nv_bfloat16* A_log, const __nv_bfloat16* dt_bias,
    float* state, __nv_bfloat16* out,
    int T, int num_k_heads, int num_v_heads, int head_dim, cudaStream_t stream,
    float* snap_states) {
    dim3 grid(num_v_heads, 4);
    qwen4_gated_delta_rule_kernel<<<grid, 128, 0, stream>>>(
        qkv_conv, a, b, A_log, dt_bias, state, out, T, num_k_heads, num_v_heads, head_dim, snap_states);
}

__global__ void qwen4_bf16_to_f32_bulk_kernel(const __nv_bfloat16* __restrict__ src, float* __restrict__ dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __bfloat162float(src[i]);
}

void launch_qwen4_bf16_to_f32(const __nv_bfloat16* src, float* dst, int n, cudaStream_t stream) {
    qwen4_bf16_to_f32_bulk_kernel<<<(n + 255) / 256, 256, 0, stream>>>(src, dst, n);
}

__global__ void qwen4_hc_mean_kernel(
    const __nv_bfloat16* __restrict__ hyper, __nv_bfloat16* __restrict__ out,
    int T, int hc_count, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * D) return;
    int t = idx / D;
    int d = idx % D;
    float acc = 0.0f;
    for (int s = 0; s < hc_count; ++s) {
        acc += __bfloat162float(hyper[(size_t)(t * hc_count + s) * D + d]);
    }
    out[idx] = __float2bfloat16(acc / (float)hc_count);
}

void launch_qwen4_hc_mean(
    const __nv_bfloat16* hyper, __nv_bfloat16* out, int T, int hc_count, int D, cudaStream_t stream) {
    int n = T * D;
    qwen4_hc_mean_kernel<<<(n + 255) / 256, 256, 0, stream>>>(hyper, out, T, hc_count, D);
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
    int compress_ratio, float rope_theta, float eps,
    __nv_bfloat16* __restrict__ snap_tail) {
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
        if (snap_tail && t < T - 1) {
            __nv_bfloat16* dst = snap_tail + (size_t)t * compress_ratio * head_dim;
            for (int r = 0; r < compress_ratio; ++r) dst[r * head_dim + d] = k_tail[r * head_dim + d];
        }
    }
}

void launch_qwen4_qsa_prep_and_compress(
    const __nv_bfloat16* idx_qk,
    const __nv_bfloat16* q_norm_w, const __nv_bfloat16* k_norm_w,
    __nv_bfloat16* idx_q_out, __nv_bfloat16* k_tail, __nv_bfloat16* comp_k_cache,
    int T, int start_pos, int n_heads, int head_dim, int rotary_dim,
    int compress_ratio, float rope_theta, float eps, cudaStream_t stream,
    __nv_bfloat16* snap_tail) {
    dim3 qgrid(T, n_heads);
    qwen4_qsa_q_prep_kernel<<<qgrid, head_dim, 0, stream>>>(
        idx_qk, q_norm_w, idx_q_out, T, start_pos, n_heads, head_dim, rotary_dim, rope_theta, eps);
    qwen4_qsa_k_compress_kernel<<<1, head_dim, 0, stream>>>(
        idx_qk, k_norm_w, k_tail, comp_k_cache, T, start_pos, n_heads, head_dim, rotary_dim,
        compress_ratio, rope_theta, eps, snap_tail);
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
    const int sink_groups = min(4, complete_groups);
    const int local_start = max(sink_groups, complete_groups - 16);
    const int reserved = sink_groups + (complete_groups - local_start);
    const int rem_budget = max(0, group_budget - reserved);

    // Binary search on score threshold over non-reserved middle groups [sink_groups, local_start)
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
    }
    float thresh = lo;

    // Parallel deterministic top-K group selection with recency-first tie-breaking.
    // Always preserve attention sinks (first 4 groups) and recent local window (last 16 groups)
    // so QSA never blinds the model to the system header or immediately preceding context.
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

// WMMA BF16 Tensor Core FlashAttention-2 for dense causal prefill (T >= 16, head_dim = 256)
// Grid: ((T + 15) / 16, Hq), Block: 128 threads (4 warps)
__global__ void qwen4_dense_attn_prefill_wmma_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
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

    float scale = rsqrtf((float)head_dim);

    __shared__ __nv_bfloat16 s_Q[16 * 256];     // 8 KB
    __shared__ __nv_bfloat16 s_KV[16 * 256];    // 8 KB (reused for K then V)
    __shared__ float s_S[4][256];               // 4 KB (4 warps partial QK^T)
    __shared__ __nv_bfloat16 s_P[16 * 16];      // 512 B
    __shared__ float s_m[16];
    __shared__ float s_l[16];
    __shared__ float s_alpha[16];
    __shared__ float s_O[16 * 256];             // 16 KB running output

    // Load s_Q[16, 256] (512 uint4s = 4 per thread) and zero s_O
    for (int idx = tid; idx < 16 * 32; idx += 128) {
        int r = idx >> 5;
        int c8 = idx & 31;
        uint4* dst = reinterpret_cast<uint4*>(s_Q + r * 256 + c8 * 8);
        if (r < t_valid) {
            const uint4* src = reinterpret_cast<const uint4*>(
                q + ((size_t)(tb + r) * Hq + hq) * 256 + c8 * 8);
            *dst = *src;
        } else {
            *dst = make_uint4(0, 0, 0, 0);
        }
    }
    for (int i = tid; i < 16 * 256; i += 128) s_O[i] = 0.0f;
    if (tid < 16) { s_m[tid] = -FLT_MAX; s_l[tid] = 0.0f; }
    __syncthreads();

    int max_kv_pos = start_pos + tb + t_valid - 1;
    for (int kv0 = 0; kv0 <= max_kv_pos; kv0 += 16) {
        int kv_valid = min(16, max_kv_pos - kv0 + 1);
        // Load K tile [16, 256]
        for (int idx = tid; idx < 16 * 32; idx += 128) {
            int c = idx >> 5;
            int d8 = idx & 31;
            uint4* dst = reinterpret_cast<uint4*>(s_KV + c * 256 + d8 * 8);
            if (c < kv_valid) {
                const uint4* src = reinterpret_cast<const uint4*>(
                    k_cache + ((size_t)(kv0 + c) * Hkv + hkv) * 256 + d8 * 8);
                *dst = *src;
            } else {
                *dst = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        // QK^T: each warp accumulates 64 dims (4 x 16)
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

        // Sum 4 warps + scale + causal mask -> s_S[0][r*16 + c]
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

        // Online softmax: 16 threads (1 per row r)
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
        // Load V tile [16, 256] into s_KV in parallel? Wait for softmax sync first so s_KV is free
        __syncthreads();

        for (int idx = tid; idx < 16 * 32; idx += 128) {
            int c = idx >> 5;
            int d8 = idx & 31;
            uint4* dst = reinterpret_cast<uint4*>(s_KV + c * 256 + d8 * 8);
            if (c < kv_valid) {
                const uint4* src = reinterpret_cast<const uint4*>(
                    v_cache + ((size_t)(kv0 + c) * Hkv + hkv) * 256 + d8 * 8);
                *dst = *src;
            } else {
                *dst = make_uint4(0, 0, 0, 0);
            }
        }
        // Rescale s_O by s_alpha[r]
        for (int i = tid; i < 16 * 256; i += 128) {
            int r = i >> 8;
            s_O[i] *= s_alpha[r];
        }
        __syncthreads();

        // PV: each warp handles 4 tiles of 16 dims (64 dims/warp)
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

    // Final normalize + sigmoid(gate) + write out
    for (int i = tid; i < t_valid * 256; i += 128) {
        int r = i >> 8;
        int d = i & 255;
        float inv_l = (s_l[r] > 0.0f) ? (1.0f / s_l[r]) : 0.0f;
        size_t o_off = ((size_t)(tb + r) * Hq + hq) * 256 + d;
        float g_val = q4_sigmoid(__bfloat162float(gate[o_off]));
        out[o_off] = __float2bfloat16(s_O[i] * inv_l * g_val);
    }
}

// GQA-8 Warp-Vectorized Sparse Attention for Prefill (T >= 1, head_dim=256, compress_ratio=4, Hq == Hkv * 8)
// Grid: (T, Hkv), Block: 256 threads (8 warps = 8 Q heads sharing 1 KV head, 32 lanes * 8 elems = 256)
__global__ void qwen4_sparse_attn_prefill_gqa8_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ selected_groups,
    __nv_bfloat16* __restrict__ out,
    int start_pos, int Hq, int Hkv, int compress_ratio, int group_budget) {
    const int t = blockIdx.x;
    const int hkv = blockIdx.y;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int hq = hkv * 8 + wid;
    const int pos = start_pos + t;
    const float scale = 0.0625f;

    size_t q_base = ((size_t)t * Hq + hq) * 256 + lane * 8;
    uint4 qv = *reinterpret_cast<const uint4*>(q + q_base);
    const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qv);
    float q_reg[8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 qf = __bfloat1622float2(qb[j]);
        q_reg[2 * j]     = qf.x * scale;
        q_reg[2 * j + 1] = qf.y * scale;
    }

    __shared__ uint4 s_K[4][32];
    __shared__ uint4 s_V[4][32];

    float m_i = -FLT_MAX;
    float l_i = 0.0f;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    auto process_group = [&](int base_p, int valid_cnt) {
        if (wid < 4) {
            if (wid < valid_cnt) {
                size_t kv_base = ((size_t)(base_p + wid) * Hkv + hkv) * 256 + lane * 8;
                s_K[wid][lane] = *reinterpret_cast<const uint4*>(k_cache + kv_base);
            }
        } else {
            int r = wid - 4;
            if (r < valid_cnt) {
                size_t kv_base = ((size_t)(base_p + r) * Hkv + hkv) * 256 + lane * 8;
                s_V[r][lane] = *reinterpret_cast<const uint4*>(v_cache + kv_base);
            }
        }
        __syncthreads();

        for (int r = 0; r < valid_cnt; ++r) {
            uint4 kv = s_K[r][lane];
            const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&kv);
            float dot = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 kf = __bfloat1622float2(kb[j]);
                dot += q_reg[2 * j] * kf.x + q_reg[2 * j + 1] * kf.y;
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
            }
            float m_new = fmaxf(m_i, dot);
            float alpha = (m_i > -1e30f) ? expf(m_i - m_new) : 0.0f;
            float p = expf(dot - m_new);
            l_i = l_i * alpha + p;
            m_i = m_new;

            uint4 vv = s_V[r][lane];
            const __nv_bfloat162* vb = reinterpret_cast<const __nv_bfloat162*>(&vv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 vf = __bfloat1622float2(vb[j]);
                acc[2 * j]     = acc[2 * j]     * alpha + p * vf.x;
                acc[2 * j + 1] = acc[2 * j + 1] * alpha + p * vf.y;
            }
        }
        __syncthreads();
    };

    if (selected_groups == nullptr || (pos + 1) <= group_budget * compress_ratio) {
        int n_blks = (pos + 4) / 4;
        for (int b = 0; b < n_blks; ++b) {
            int base_p = b * 4;
            process_group(base_p, min(4, pos + 1 - base_p));
        }
    } else {
        const int32_t* grps = selected_groups + (size_t)t * group_budget;
        for (int gi = 0; gi < group_budget; ++gi) {
            int32_t g = grps[gi];
            if (g < 0) continue;
            int base_p = g * compress_ratio;
            int valid_cnt = min(4, pos + 1 - base_p);
            if (valid_cnt > 0) process_group(base_p, valid_cnt);
        }
        int complete_groups = (pos + 1) / compress_ratio;
        int tail_start = complete_groups * compress_ratio;
        int tail_cnt = pos + 1 - tail_start;
        if (tail_cnt > 0) process_group(tail_start, tail_cnt);
    }

    float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    uint4 gv = *reinterpret_cast<const uint4*>(gate + q_base);
    const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&gv);
    uint4 ov;
    __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ov);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 gf = __bfloat1622float2(gb[j]);
        float o0 = acc[2 * j]     * inv_l * q4_sigmoid(gf.x);
        float o1 = acc[2 * j + 1] * inv_l * q4_sigmoid(gf.y);
        ob[j] = __floats2bfloat162_rn(o0, o1);
    }
    *reinterpret_cast<uint4*>(out + q_base) = ov;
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
    } else if (T >= 16 && head_dim == 256) {
        dim3 fgrid((T + 15) / 16, Hq);
        qwen4_dense_attn_prefill_wmma_kernel<<<fgrid, 128, 0, stream>>>(
            q, gate, k_cache, v_cache, out, T, start_pos, Hq, Hkv, head_dim);
        return;
    }
    if (head_dim == 256 && compress_ratio == 4 && Hq == Hkv * 8) {
        qwen4_sparse_attn_prefill_gqa8_kernel<<<dim3(T, Hkv), 256, 0, stream>>>(
            q, gate, k_cache, v_cache, sel_ptr, out, start_pos, Hq, Hkv, compress_ratio, group_budget);
    } else {
        dim3 agrid(T, Hq);
        qwen4_sparse_attn_kernel<<<agrid, head_dim, 0, stream>>>(
            q, gate, k_cache, v_cache, sel_ptr, out, T, start_pos, Hq, Hkv, head_dim, compress_ratio, group_budget);
    }
}

// CUDA-Graph-safe T=1 decode kernels reading pos from device pointer d_pos
__global__ void qwen4_attn_qk_prep_decode_dpos_kernel(
    const __nv_bfloat16* __restrict__ q_proj_out,
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ gate_out,
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ d_pos,
    int Hq, int Hkv, int head_dim, int rotary_dim, float rope_theta, float eps) {
    int h = blockIdx.x;
    int d = threadIdx.x;
    int pos = *d_pos;
    __shared__ float smem[32];
    __shared__ float s_buf[256];

    if (h < Hq) {
        size_t in_base = (size_t)h * (2 * head_dim);
        size_t out_base = (size_t)h * head_dim;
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
        size_t in_base = (size_t)kh * head_dim;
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

void launch_qwen4_attn_qk_prep_decode_dpos(
    const __nv_bfloat16* q_proj_out, const __nv_bfloat16* k_in, const __nv_bfloat16* v_in,
    const __nv_bfloat16* q_norm_w, const __nv_bfloat16* k_norm_w,
    __nv_bfloat16* q_out, __nv_bfloat16* gate_out,
    __nv_bfloat16* k_cache, __nv_bfloat16* v_cache,
    const int32_t* d_pos, int Hq, int Hkv, int head_dim, int rotary_dim,
    float rope_theta, float eps, cudaStream_t stream) {
    qwen4_attn_qk_prep_decode_dpos_kernel<<<Hq + Hkv, head_dim, 0, stream>>>(
        q_proj_out, k_in, v_in, q_norm_w, k_norm_w, q_out, gate_out, k_cache, v_cache,
        d_pos, Hq, Hkv, head_dim, rotary_dim, rope_theta, eps);
}

__global__ void qwen4_qsa_k_compress_decode_dpos_kernel(
    const __nv_bfloat16* __restrict__ idx_qk,
    const __nv_bfloat16* __restrict__ k_norm_w,
    __nv_bfloat16* __restrict__ k_tail,
    __nv_bfloat16* __restrict__ comp_k_cache,
    const int32_t* __restrict__ d_pos, int n_heads, int head_dim, int rotary_dim,
    int compress_ratio, float rope_theta, float eps) {
    int d = threadIdx.x;
    int pos = *d_pos;
    int slot_in_grp = pos % compress_ratio;
    int k_offset = n_heads * head_dim;
    k_tail[slot_in_grp * head_dim + d] = idx_qk[k_offset + d];
    __syncthreads();
    if (slot_in_grp == compress_ratio - 1) {
        __shared__ float smem[32];
        __shared__ float s_buf[128];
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
    }
}

void launch_qwen4_qsa_prep_decode_dpos(
    const __nv_bfloat16* idx_qk,
    const __nv_bfloat16* q_norm_w, const __nv_bfloat16* k_norm_w,
    __nv_bfloat16* idx_q_out, __nv_bfloat16* k_tail, __nv_bfloat16* comp_k_cache,
    const int32_t* d_pos, int n_heads, int head_dim, int rotary_dim,
    int compress_ratio, float rope_theta, float eps, cudaStream_t stream) {
    (void)q_norm_w; (void)idx_q_out; // dense decode (pos < budget) only needs K compression maintained
    qwen4_qsa_k_compress_decode_dpos_kernel<<<1, head_dim, 0, stream>>>(
        idx_qk, k_norm_w, k_tail, comp_k_cache, d_pos, n_heads, head_dim, rotary_dim,
        compress_ratio, rope_theta, eps);
}

__global__ void qwen4_dense_attn_decode_dpos_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    __nv_bfloat16* __restrict__ out,
    const int32_t* __restrict__ d_pos,
    int Hq, int Hkv, int head_dim) {
    int hq = blockIdx.x;
    int hkv = hq / (Hq / Hkv);
    int d = threadIdx.x;
    int pos = *d_pos;
    float scale = rsqrtf((float)head_dim);

    size_t q_base = (size_t)hq * head_dim;
    float q_val = __bfloat162float(q[q_base + d]) * scale;

    __shared__ float smem[32];
    float m_i = -FLT_MAX;
    float l_i = 0.0f;
    float acc = 0.0f;
    for (int kv_pos = 0; kv_pos <= pos; ++kv_pos) {
        size_t kv_base = ((size_t)kv_pos * Hkv + hkv) * head_dim;
        float k_val = __bfloat162float(k_cache[kv_base + d]);
        float score = q4_block_sum(q_val * k_val, smem);
        float m_new = fmaxf(m_i, score);
        float alpha = expf(m_i - m_new);
        float p = expf(score - m_new);
        l_i = l_i * alpha + p;
        acc = acc * alpha + p * __bfloat162float(v_cache[kv_base + d]);
        m_i = m_new;
    }
    float o_val = (l_i > 0.0f) ? (acc / l_i) : 0.0f;
    float g_val = q4_sigmoid(__bfloat162float(gate[q_base + d]));
    out[q_base + d] = __float2bfloat16(o_val * g_val);
}

void launch_qwen4_dense_attn_decode_dpos(
    const __nv_bfloat16* q, const __nv_bfloat16* gate,
    const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache,
    __nv_bfloat16* out, const int32_t* d_pos, int Hq, int Hkv, int head_dim,
    cudaStream_t stream) {
    qwen4_dense_attn_decode_dpos_kernel<<<Hq, head_dim, 0, stream>>>(
        q, gate, k_cache, v_cache, out, d_pos, Hq, Hkv, head_dim);
}

// General T>=1 CUDA-Graph-safe verify kernels reading start_pos from d_pos
__global__ void qwen4_attn_qk_prep_dpos_kernel(
    const __nv_bfloat16* __restrict__ q_proj_out, const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in, const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w, __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ gate_out, __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache, const int32_t* __restrict__ d_pos,
    int Hq, int Hkv, int head_dim, int rotary_dim, float rope_theta, float eps) {
    int t = blockIdx.x;
    int h = blockIdx.y;
    int d = threadIdx.x;
    int pos = (*d_pos) + t;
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
            float x0 = s_buf[d], x1 = s_buf[d + half_r];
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
            float x0 = s_buf[d], x1 = s_buf[d + half_r];
            q4_apply_rope_pair(x0, x1, d, pos, rotary_dim, rope_theta);
            k_cache[cache_base + d] = __float2bfloat16(x0);
            k_cache[cache_base + d + half_r] = __float2bfloat16(x1);
        } else if (d >= rotary_dim) {
            k_cache[cache_base + d] = __float2bfloat16(s_buf[d]);
        }
    }
}

void launch_qwen4_attn_qk_prep_dpos(
    const __nv_bfloat16* q_proj_out, const __nv_bfloat16* k_in, const __nv_bfloat16* v_in,
    const __nv_bfloat16* q_norm_w, const __nv_bfloat16* k_norm_w,
    __nv_bfloat16* q_out, __nv_bfloat16* gate_out,
    __nv_bfloat16* k_cache, __nv_bfloat16* v_cache,
    int T, const int32_t* d_pos, int Hq, int Hkv, int head_dim, int rotary_dim,
    float rope_theta, float eps, cudaStream_t stream) {
    qwen4_attn_qk_prep_dpos_kernel<<<dim3(T, Hq + Hkv), head_dim, 0, stream>>>(
        q_proj_out, k_in, v_in, q_norm_w, k_norm_w, q_out, gate_out, k_cache, v_cache,
        d_pos, Hq, Hkv, head_dim, rotary_dim, rope_theta, eps);
}

__global__ void qwen4_qsa_k_compress_dpos_kernel(
    const __nv_bfloat16* __restrict__ idx_qk, const __nv_bfloat16* __restrict__ k_norm_w,
    __nv_bfloat16* __restrict__ k_tail, __nv_bfloat16* __restrict__ comp_k_cache,
    int T, const int32_t* __restrict__ d_pos, int n_heads, int head_dim, int rotary_dim,
    int compress_ratio, float rope_theta, float eps,
    __nv_bfloat16* __restrict__ snap_tail) {
    int d = threadIdx.x;
    int start_pos = *d_pos;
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
            for (int r = 0; r < compress_ratio; ++r) sum += __bfloat162float(k_tail[r * head_dim + d]);
            float mean_v = __bfloat162float(__float2bfloat16(sum / (float)compress_ratio));
            float ss = q4_block_sum(mean_v * mean_v, smem);
            float inv = rsqrtf(ss / (float)head_dim + eps);
            s_buf[d] = mean_v * inv * (1.0f + __bfloat162float(k_norm_w[d]));
            __syncthreads();
            int grp_idx = pos / compress_ratio;
            int grp_start_pos = grp_idx * compress_ratio;
            int half_r = rotary_dim / 2;
            if (d < half_r) {
                float x0 = s_buf[d], x1 = s_buf[d + half_r];
                q4_apply_rope_pair(x0, x1, d, grp_start_pos, rotary_dim, rope_theta);
                comp_k_cache[(size_t)grp_idx * head_dim + d] = __float2bfloat16(x0);
                comp_k_cache[(size_t)grp_idx * head_dim + d + half_r] = __float2bfloat16(x1);
            } else if (d >= rotary_dim) {
                comp_k_cache[(size_t)grp_idx * head_dim + d] = __float2bfloat16(s_buf[d]);
            }
            __syncthreads();
        }
        if (snap_tail && t < T - 1) {
            __nv_bfloat16* dst = snap_tail + (size_t)t * compress_ratio * head_dim;
            for (int r = 0; r < compress_ratio; ++r) dst[r * head_dim + d] = k_tail[r * head_dim + d];
        }
    }
}

void launch_qwen4_qsa_k_compress_dpos(
    const __nv_bfloat16* idx_qk, const __nv_bfloat16* k_norm_w,
    __nv_bfloat16* k_tail, __nv_bfloat16* comp_k_cache,
    int T, const int32_t* d_pos, int n_heads, int head_dim, int rotary_dim,
    int compress_ratio, float rope_theta, float eps, cudaStream_t stream,
    __nv_bfloat16* snap_tail) {
    qwen4_qsa_k_compress_dpos_kernel<<<1, head_dim, 0, stream>>>(
        idx_qk, k_norm_w, k_tail, comp_k_cache, T, d_pos, n_heads, head_dim, rotary_dim,
        compress_ratio, rope_theta, eps, snap_tail);
}

__global__ void qwen4_dense_attn_dpos_kernel(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ k_cache, const __nv_bfloat16* __restrict__ v_cache,
    __nv_bfloat16* __restrict__ out, const int32_t* __restrict__ d_pos,
    int Hq, int Hkv, int head_dim) {
    int t = blockIdx.x;
    int hq = blockIdx.y;
    int hkv = hq / (Hq / Hkv);
    int d = threadIdx.x;
    int pos = (*d_pos) + t;
    float scale = rsqrtf((float)head_dim);
    size_t q_base = ((size_t)t * Hq + hq) * head_dim;
    float q_val = __bfloat162float(q[q_base + d]) * scale;
    __shared__ float smem[32];
    float m_i = -FLT_MAX, l_i = 0.0f, acc = 0.0f;
    for (int kv_pos = 0; kv_pos <= pos; ++kv_pos) {
        size_t kv_base = ((size_t)kv_pos * Hkv + hkv) * head_dim;
        float score = q4_block_sum(q_val * __bfloat162float(k_cache[kv_base + d]), smem);
        float m_new = fmaxf(m_i, score);
        float alpha = expf(m_i - m_new);
        float p = expf(score - m_new);
        l_i = l_i * alpha + p;
        acc = acc * alpha + p * __bfloat162float(v_cache[kv_base + d]);
        m_i = m_new;
    }
    float o_val = (l_i > 0.0f) ? (acc / l_i) : 0.0f;
    float g_val = q4_sigmoid(__bfloat162float(gate[q_base + d]));
    out[q_base + d] = __float2bfloat16(o_val * g_val);
}

void launch_qwen4_dense_attn_dpos(
    const __nv_bfloat16* q, const __nv_bfloat16* gate,
    const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache,
    __nv_bfloat16* out, int T, const int32_t* d_pos, int Hq, int Hkv, int head_dim,
    cudaStream_t stream) {
    qwen4_dense_attn_dpos_kernel<<<dim3(T, Hq), head_dim, 0, stream>>>(
        q, gate, k_cache, v_cache, out, d_pos, Hq, Hkv, head_dim);
}

// CUDA-Graph-safe QSA Q prep (no-op when start_pos + T <= budget)
__global__ void qwen4_qsa_q_prep_dpos_kernel(
    const __nv_bfloat16* __restrict__ idx_qk,
    const __nv_bfloat16* __restrict__ q_norm_w,
    __nv_bfloat16* __restrict__ idx_q_out,
    int T, const int32_t* __restrict__ d_pos, int n_heads, int head_dim, int rotary_dim,
    int budget, float rope_theta, float eps) {
    int start_pos = *d_pos;
    if (start_pos + T <= budget) return;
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

void launch_qwen4_qsa_prep_and_compress_dpos(
    const __nv_bfloat16* idx_qk,
    const __nv_bfloat16* q_norm_w, const __nv_bfloat16* k_norm_w,
    __nv_bfloat16* idx_q_out, __nv_bfloat16* k_tail, __nv_bfloat16* comp_k_cache,
    int T, const int32_t* d_pos, int n_heads, int head_dim, int rotary_dim,
    int compress_ratio, int budget, float rope_theta, float eps, cudaStream_t stream,
    __nv_bfloat16* snap_tail) {
    qwen4_qsa_q_prep_dpos_kernel<<<dim3(T, n_heads), head_dim, 0, stream>>>(
        idx_qk, q_norm_w, idx_q_out, T, d_pos, n_heads, head_dim, rotary_dim, budget, rope_theta, eps);
    qwen4_qsa_k_compress_dpos_kernel<<<1, head_dim, 0, stream>>>(
        idx_qk, k_norm_w, k_tail, comp_k_cache, T, d_pos, n_heads, head_dim, rotary_dim,
        compress_ratio, rope_theta, eps, snap_tail);
}

// CUDA-Graph-safe grid-stride QSA group scoring (fixed grid (64, T), no-op when pos+1 <= budget)
__global__ void qwen4_qsa_score_groups_dpos_kernel(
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

// CUDA-Graph-safe parallel deterministic top-K group selection (no-op when pos+1 <= budget)
__global__ void qwen4_qsa_topk_groups_dpos_kernel(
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
    int32_t* out = selected_groups + (size_t)t * group_budget;

    if (complete_groups <= group_budget) {
        for (int i = threadIdx.x; i < group_budget; i += blockDim.x) {
            out[i] = (i < complete_groups) ? i : -1;
        }
        return;
    }

    const float* row = scores + (size_t)t * max_groups_stride;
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

// CUDA-Graph-safe unified dense-or-sparse attention reading *d_pos
__global__ void qwen4_sparse_attn_dpos_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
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

    size_t q_base = ((size_t)t * Hq + hq) * head_dim;
    float q_val = __bfloat162float(q[q_base + d]) * scale;

    __shared__ float smem[32];
    float m_i = -FLT_MAX, l_i = 0.0f, acc = 0.0f;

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

    if ((pos + 1) <= budget) {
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

// GQA-8 Warp-Vectorized Split-K FlashDecoding for both Dense (pos+1 <= budget) and Sparse QSA (pos+1 > budget)
// Grid: (T, Hkv, S=8), Block: 256 threads (8 warps = 8 Q heads per KV head, 32 lanes * 8 elems = 256 head_dim)
static constexpr int kQ4SplitK = 8;

__global__ void qwen4_sparse_attn_splitk_dpos_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ selected_groups,
    float* __restrict__ part_o,   // [T, Hq, S, 256]
    float* __restrict__ part_ml,  // [T, Hq, S, 2]
    const int32_t* __restrict__ d_pos,
    int Hq, int Hkv, int compress_ratio, int group_budget, int budget) {
    const int t = blockIdx.x;
    const int hkv = blockIdx.y;
    const int s = blockIdx.z;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;   // 0..7 (Q head within GQA-8 group)
    const int lane = tid & 31;  // 0..31 (owns 8 consecutive BF16 dims)
    const int hq = hkv * 8 + wid;
    const int pos = (*d_pos) + t;
    const float scale = 0.0625f; // rsqrtf(256.0f)

    // Load Q[t, hq, lane*8 .. lane*8+7] into registers
    size_t q_base = ((size_t)t * Hq + hq) * 256 + lane * 8;
    uint4 qv = *reinterpret_cast<const uint4*>(q + q_base);
    const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qv);
    float q_reg[8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 qf = __bfloat1622float2(qb[j]);
        q_reg[2 * j]     = qf.x * scale;
        q_reg[2 * j + 1] = qf.y * scale;
    }

    __shared__ uint4 s_K[4][32];
    __shared__ uint4 s_V[4][32];

    float m_i = -FLT_MAX;
    float l_i = 0.0f;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    auto process_group = [&](int base_p, int valid_cnt) {
        if (wid < 4) {
            if (wid < valid_cnt) {
                size_t kv_base = ((size_t)(base_p + wid) * Hkv + hkv) * 256 + lane * 8;
                s_K[wid][lane] = *reinterpret_cast<const uint4*>(k_cache + kv_base);
            }
        } else {
            int r = wid - 4;
            if (r < valid_cnt) {
                size_t kv_base = ((size_t)(base_p + r) * Hkv + hkv) * 256 + lane * 8;
                s_V[r][lane] = *reinterpret_cast<const uint4*>(v_cache + kv_base);
            }
        }
        __syncthreads();

        for (int r = 0; r < valid_cnt; ++r) {
            uint4 kv = s_K[r][lane];
            const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&kv);
            float dot = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 kf = __bfloat1622float2(kb[j]);
                dot += q_reg[2 * j] * kf.x + q_reg[2 * j + 1] * kf.y;
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
            }
            float m_new = fmaxf(m_i, dot);
            float alpha = (m_i > -1e30f) ? expf(m_i - m_new) : 0.0f;
            float p = expf(dot - m_new);
            l_i = l_i * alpha + p;
            m_i = m_new;

            uint4 vv = s_V[r][lane];
            const __nv_bfloat162* vb = reinterpret_cast<const __nv_bfloat162*>(&vv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 vf = __bfloat1622float2(vb[j]);
                acc[2 * j]     = acc[2 * j]     * alpha + p * vf.x;
                acc[2 * j + 1] = acc[2 * j + 1] * alpha + p * vf.y;
            }
        }
        __syncthreads();
    };

    if ((pos + 1) <= budget) {
        int n_blks = (pos + 4) / 4;
        int b_start = (n_blks * s) / kQ4SplitK;
        int b_end   = (n_blks * (s + 1)) / kQ4SplitK;
        for (int b = b_start; b < b_end; ++b) {
            int base_p = b * 4;
            int valid_cnt = min(4, pos + 1 - base_p);
            process_group(base_p, valid_cnt);
        }
    } else {
        const int32_t* grps = selected_groups + (size_t)t * group_budget;
        int gi_start = (group_budget * s) / kQ4SplitK;
        int gi_end   = (group_budget * (s + 1)) / kQ4SplitK;
        for (int gi = gi_start; gi < gi_end; ++gi) {
            int32_t g = grps[gi];
            if (g < 0) continue;
            int base_p = g * compress_ratio;
            int valid_cnt = min(4, pos + 1 - base_p);
            if (valid_cnt > 0) process_group(base_p, valid_cnt);
        }
        if (s == kQ4SplitK - 1) {
            int complete_groups = (pos + 1) / compress_ratio;
            int tail_start = complete_groups * compress_ratio;
            int tail_cnt = pos + 1 - tail_start;
            if (tail_cnt > 0) process_group(tail_start, tail_cnt);
        }
    }

    size_t ml_idx = (((size_t)t * Hq + hq) * kQ4SplitK + s) * 2;
    if (lane == 0) {
        part_ml[ml_idx]     = m_i;
        part_ml[ml_idx + 1] = l_i;
    }
    size_t o_base = (((size_t)t * Hq + hq) * kQ4SplitK + s) * 256 + lane * 8;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        part_o[o_base + j] = acc[j];
    }
}

__global__ void qwen4_sparse_attn_splitk_reduce_kernel(
    const float* __restrict__ part_o,
    const float* __restrict__ part_ml,
    const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16* __restrict__ out,
    int Hq) {
    const int t = blockIdx.x;
    const int hq = blockIdx.y;
    const int d = threadIdx.x; // 0..255

    float m_max = -FLT_MAX;
    float m_arr[kQ4SplitK], l_arr[kQ4SplitK];
    size_t ml_base = ((size_t)t * Hq + hq) * kQ4SplitK * 2;
    #pragma unroll
    for (int s = 0; s < kQ4SplitK; ++s) {
        m_arr[s] = part_ml[ml_base + s * 2];
        l_arr[s] = part_ml[ml_base + s * 2 + 1];
        if (l_arr[s] > 0.0f && m_arr[s] > m_max) m_max = m_arr[s];
    }
    float l_tot = 0.0f;
    float o_acc = 0.0f;
    size_t o_base = ((size_t)t * Hq + hq) * kQ4SplitK * 256 + d;
    #pragma unroll
    for (int s = 0; s < kQ4SplitK; ++s) {
        if (l_arr[s] > 0.0f) {
            float w = expf(m_arr[s] - m_max);
            l_tot += w * l_arr[s];
            o_acc += w * part_o[o_base + (size_t)s * 256];
        }
    }
    float o_val = (l_tot > 0.0f) ? (o_acc / l_tot) : 0.0f;
    size_t q_base = ((size_t)t * Hq + hq) * 256 + d;
    float g_val = q4_sigmoid(__bfloat162float(gate[q_base]));
    out[q_base] = __float2bfloat16(o_val * g_val);
}

void launch_qwen4_sparse_attn_dpos(
    const __nv_bfloat16* q, const __nv_bfloat16* gate,
    const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache,
    const __nv_bfloat16* idx_q, const __nv_bfloat16* comp_k_cache,
    float* d_group_scores, int32_t* d_selected_groups,
    float* d_part_o, float* d_part_ml,
    __nv_bfloat16* out,
    int T, const int32_t* d_pos, int max_groups_stride, int Hq, int Hkv, int head_dim,
    int idx_heads, int idx_dim, int compress_ratio, int budget,
    cudaStream_t stream) {
    int group_budget = budget / compress_ratio;
    qwen4_qsa_score_groups_dpos_kernel<<<dim3(64, T), 128, 0, stream>>>(
        idx_q, comp_k_cache, d_group_scores, T, d_pos, max_groups_stride,
        idx_heads, idx_dim, compress_ratio, budget);
    qwen4_qsa_topk_groups_dpos_kernel<<<T, 256, 0, stream>>>(
        d_group_scores, d_selected_groups, T, d_pos, max_groups_stride,
        compress_ratio, group_budget, budget);
    if (d_part_o && d_part_ml && head_dim == 256 && compress_ratio == 4 && Hq == Hkv * 8) {
        qwen4_sparse_attn_splitk_dpos_kernel<<<dim3(T, Hkv, kQ4SplitK), 256, 0, stream>>>(
            q, k_cache, v_cache, d_selected_groups, d_part_o, d_part_ml, d_pos,
            Hq, Hkv, compress_ratio, group_budget, budget);
        qwen4_sparse_attn_splitk_reduce_kernel<<<dim3(T, Hq), 256, 0, stream>>>(
            d_part_o, d_part_ml, gate, out, Hq);
    } else {
        qwen4_sparse_attn_dpos_kernel<<<dim3(T, Hq), head_dim, 0, stream>>>(
            q, gate, k_cache, v_cache, d_selected_groups, out, d_pos,
            Hq, Hkv, head_dim, compress_ratio, group_budget, budget);
    }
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
// 7. ModelOpt NVFP4 MoE (Vectorized uint2 + uint4 loads)
// ---------------------------------------------------------------------------
// Pass 1: gate & up + SiLU -> act_buf[t * K + k, inter]
// Grid: (T * K, inter / 4), Block: 128 threads (4 warps, 1 warp per output row)
__global__ void qwen4_moe_nvfp4_gate_up_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int32_t* __restrict__ topk_ids,
    const uint8_t* __restrict__ w_gate, const uint8_t* __restrict__ w_gate_sc, const float* __restrict__ w_gate_gs,
    const uint8_t* __restrict__ w_up,   const uint8_t* __restrict__ w_up_sc,   const float* __restrict__ w_up_gs,
    __nv_bfloat16* __restrict__ act_buf,
    int D, int inter, int K, int e_start, int e_count) {
    int tk = blockIdx.x;
    int t = tk / K;
    int e = topk_ids[tk] - e_start;
    if (e < 0 || e >= e_count) return;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.y * 4 + wid;
    if (row >= inter) return;

    const __nv_bfloat16* x_row = x + (size_t)t * D;
    size_t w_stride_row = (size_t)D / 2;
    size_t sc_stride_row = (size_t)D / 16;
    size_t e_w_off = ((size_t)e * inter + row) * w_stride_row;
    size_t e_sc_off = ((size_t)e * inter + row) * sc_stride_row;

    const uint2* wg2 = reinterpret_cast<const uint2*>(w_gate + e_w_off);
    const uint8_t* wg_sc = w_gate_sc + e_sc_off;
    const uint2* wu2 = reinterpret_cast<const uint2*>(w_up + e_w_off);
    const uint8_t* wu_sc = w_up_sc + e_sc_off;
    const uint4* x4 = reinterpret_cast<const uint4*>(x_row);

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    int num_groups = D / 16;
    for (int g = lane; g < num_groups; g += 32) {
        float sg = q4_fp8_e4m3_to_f32(wg_sc[g]);
        float su = q4_fp8_e4m3_to_f32(wu_sc[g]);
        uint2 bg2 = wg2[g];
        uint2 bu2 = wu2[g];
        uint4 xv0 = x4[g * 2];
        uint4 xv1 = x4[g * 2 + 1];
        const __nv_bfloat162* xb0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
        const __nv_bfloat162* xb1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);

        float lg = 0.0f, lu = 0.0f;
        uint32_t gword = bg2.x, uword = bu2.x;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            float2 xf = __bfloat1622float2(xb0[b]);
            lg += xf.x * q4_e2m1_to_f32(gword & 0xF) + xf.y * q4_e2m1_to_f32((gword >> 4) & 0xF);
            lu += xf.x * q4_e2m1_to_f32(uword & 0xF) + xf.y * q4_e2m1_to_f32((uword >> 4) & 0xF);
            gword >>= 8;
            uword >>= 8;
        }
        gword = bg2.y; uword = bu2.y;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            float2 xf = __bfloat1622float2(xb1[b]);
            lg += xf.x * q4_e2m1_to_f32(gword & 0xF) + xf.y * q4_e2m1_to_f32((gword >> 4) & 0xF);
            lu += xf.x * q4_e2m1_to_f32(uword & 0xF) + xf.y * q4_e2m1_to_f32((uword >> 4) & 0xF);
            gword >>= 8;
            uword >>= 8;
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
    int D, int inter, int K, int e_start, int e_count) {
    int t = blockIdx.x;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int d = blockIdx.y * 4 + wid;
    if (d >= D) return;

    size_t w_stride_row = (size_t)inter / 2;
    size_t sc_stride_row = (size_t)inter / 16;
    int num_groups = inter / 16; // 32 groups -> 1 group per lane

    float total = 0.0f;
    for (int k = 0; k < K; ++k) {
        int tk = t * K + k;
        int e = topk_ids[tk] - e_start;
        if (e < 0 || e >= e_count) continue;
        float rw = topk_weights[tk];
        const uint4* a4 = reinterpret_cast<const uint4*>(act_buf + (size_t)tk * inter);
        size_t e_w_off = ((size_t)e * D + d) * w_stride_row;
        size_t e_sc_off = ((size_t)e * D + d) * sc_stride_row;
        const uint2* wd2 = reinterpret_cast<const uint2*>(w_down + e_w_off);
        const uint8_t* wd_sc = w_down_sc + e_sc_off;

        float acc = 0.0f;
        for (int g = lane; g < num_groups; g += 32) {
            float sd = q4_fp8_e4m3_to_f32(wd_sc[g]);
            uint2 bd2 = wd2[g];
            uint4 av0 = a4[g * 2];
            uint4 av1 = a4[g * 2 + 1];
            const __nv_bfloat162* ab0 = reinterpret_cast<const __nv_bfloat162*>(&av0);
            const __nv_bfloat162* ab1 = reinterpret_cast<const __nv_bfloat162*>(&av1);
            float ld = 0.0f;
            uint32_t dword = bd2.x;
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                float2 af = __bfloat1622float2(ab0[b]);
                ld += af.x * q4_e2m1_to_f32(dword & 0xF) + af.y * q4_e2m1_to_f32((dword >> 4) & 0xF);
                dword >>= 8;
            }
            dword = bd2.y;
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                float2 af = __bfloat1622float2(ab1[b]);
                ld += af.x * q4_e2m1_to_f32(dword & 0xF) + af.y * q4_e2m1_to_f32((dword >> 4) & 0xF);
                dword >>= 8;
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
    int T, int D, int inter, int K, cudaStream_t stream,
    int e_start, int e_count) {
    dim3 g1(T * K, (inter + 3) / 4);
    qwen4_moe_nvfp4_gate_up_kernel<<<g1, 128, 0, stream>>>(
        x, topk_ids, w_gate, w_gate_sc, w_gate_gs, w_up, w_up_sc, w_up_gs, act_buf, D, inter, K, e_start, e_count);
    dim3 g2(T, (D + 3) / 4);
    qwen4_moe_nvfp4_down_kernel<<<g2, 128, 0, stream>>>(
        act_buf, topk_ids, topk_weights, w_down, w_down_sc, w_down_gs, out, D, inter, K, e_start, e_count);
}

// ---------------------------------------------------------------------------
// 7b. Grouped WMMA BF16 Tensor Core NVFP4 MoE for Prefill (T >= 16)
// Reads each expert's NVFP4 weights ONCE per layer with zero DRAM dequant writes
// ---------------------------------------------------------------------------
__global__ void qwen4_moe_count_experts_kernel(
    const int32_t* __restrict__ topk_ids, int TK, int e_start, int e_count, int32_t* __restrict__ counts) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < TK) {
        int el = topk_ids[i] - e_start;
        if (el >= 0 && el < e_count) atomicAdd(&counts[el], 1);
    }
}

__global__ void qwen4_moe_prefix_sum_kernel(
    const int32_t* __restrict__ counts, int32_t* __restrict__ offsets, int32_t* __restrict__ cursors, int E) {
    if (threadIdx.x != 0) return;
    int sum = 0;
    for (int e = 0; e < E; ++e) {
        offsets[e] = sum;
        cursors[e] = sum;
        sum += counts[e];
    }
    offsets[E] = sum;
}

__global__ void qwen4_moe_scatter_route_kernel(
    const int32_t* __restrict__ topk_ids, int TK, int e_start, int e_count,
    int32_t* __restrict__ cursors, int32_t* __restrict__ sorted_tk, int32_t* __restrict__ tk_to_sorted) {
    int tk = blockIdx.x * blockDim.x + threadIdx.x;
    if (tk < TK) {
        int el = topk_ids[tk] - e_start;
        if (el >= 0 && el < e_count) {
            int pos = atomicAdd(&cursors[el], 1);
            sorted_tk[pos] = tk;
            tk_to_sorted[tk] = pos;
        } else {
            tk_to_sorted[tk] = -1;
        }
    }
}

__global__ void qwen4_moe_gather_x_kernel(
    const __nv_bfloat16* __restrict__ x, const int32_t* __restrict__ sorted_tk,
    const int32_t* __restrict__ offsets, int e_count,
    __nv_bfloat16* __restrict__ x_sorted, int D, int K) {
    int s = blockIdx.x;
    if (s >= offsets[e_count]) return;
    int t = sorted_tk[s] / K;
    int D8 = D / 8;
    const uint4* src = reinterpret_cast<const uint4*>(x + (size_t)t * D);
    uint4* dst = reinterpret_cast<uint4*>(x_sorted + (size_t)s * D);
    for (int i = threadIdx.x; i < D8; i += blockDim.x) {
        dst[i] = src[i];
    }
}

__device__ __forceinline__ void q4_dequant_16_fp4_to_bf16(
    uint2 packed, uint8_t sc_byte, __nv_bfloat16* __restrict__ dst) {
    float sc = q4_fp8_e4m3_to_f32(sc_byte);
    uint32_t w = packed.x;
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        dst[b * 2]     = __float2bfloat16(q4_e2m1_to_f32(w & 0xF) * sc);
        dst[b * 2 + 1] = __float2bfloat16(q4_e2m1_to_f32((w >> 4) & 0xF) * sc);
        w >>= 8;
    }
    w = packed.y;
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        dst[8 + b * 2]     = __float2bfloat16(q4_e2m1_to_f32(w & 0xF) * sc);
        dst[8 + b * 2 + 1] = __float2bfloat16(q4_e2m1_to_f32((w >> 4) & 0xF) * sc);
        w >>= 8;
    }
}

// Grid: (E, inter / 32), Block: 128 threads (4 warps: W0/W1=gate[0..15/16..31], W2/W3=up[0..15/16..31])
__global__ void qwen4_moe_nvfp4_gate_up_wmma_kernel(
    const __nv_bfloat16* __restrict__ x_sorted,
    const int32_t* __restrict__ offsets,
    const uint8_t* __restrict__ w_gate, const uint8_t* __restrict__ w_gate_sc, const float* __restrict__ w_gate_gs,
    const uint8_t* __restrict__ w_up,   const uint8_t* __restrict__ w_up_sc,   const float* __restrict__ w_up_gs,
    __nv_bfloat16* __restrict__ act_sorted,
    int D, int inter) {
    using namespace nvcuda;
    int e = blockIdx.x;
    int start = offsets[e];
    int cnt = offsets[e + 1] - start;
    if (cnt <= 0) return;

    int row0 = blockIdx.y * 32;
    int tid = threadIdx.x;
    int wid = tid >> 5;

    __shared__ __nv_bfloat16 s_A0[16 * 16];
    __shared__ __nv_bfloat16 s_A1[16 * 16];
    __shared__ __nv_bfloat16 s_Wg[32 * 16];
    __shared__ __nv_bfloat16 s_Wu[32 * 16];
    __shared__ float s_out[4][256];

    size_t w_stride_row = (size_t)D / 2;
    size_t sc_stride_row = (size_t)D / 16;
    float gs_g = w_gate_gs[e];
    float gs_u = w_up_gs[e];
    int num_groups = D / 16;

    for (int m0 = 0; m0 < cnt; m0 += 32) {
        int m_valid0 = min(16, cnt - m0);
        int m_valid1 = max(0, min(16, cnt - (m0 + 16)));
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc0, acc1;
        wmma::fill_fragment(acc0, 0.0f);
        if (m_valid1 > 0) wmma::fill_fragment(acc1, 0.0f);

        for (int g = 0; g < num_groups; ++g) {
            int k0 = g * 16;
            // Warp 0 (threads 0..31): load s_A0[16, 16]
            if (tid < 32) {
                int m = tid >> 1;
                int half = tid & 1;
                uint4* dst4 = reinterpret_cast<uint4*>(s_A0 + m * 16 + half * 8);
                if (m < m_valid0) {
                    const uint4* src4 = reinterpret_cast<const uint4*>(
                        x_sorted + (size_t)(start + m0 + m) * D + k0 + half * 8);
                    *dst4 = *src4;
                } else {
                    *dst4 = make_uint4(0, 0, 0, 0);
                }
            }
            // Warp 1 (threads 32..63): dequantize 32 rows of w_gate
            else if (tid < 64) {
                int r = tid - 32;
                int row = row0 + r;
                size_t w_off = ((size_t)e * inter + row) * w_stride_row + (size_t)g * 8;
                size_t sc_off = ((size_t)e * inter + row) * sc_stride_row + g;
                uint2 packed = *reinterpret_cast<const uint2*>(w_gate + w_off);
                q4_dequant_16_fp4_to_bf16(packed, w_gate_sc[sc_off], s_Wg + r * 16);
            }
            // Warp 2 (threads 64..95): dequantize 32 rows of w_up
            else if (tid < 96) {
                int r = tid - 64;
                int row = row0 + r;
                size_t w_off = ((size_t)e * inter + row) * w_stride_row + (size_t)g * 8;
                size_t sc_off = ((size_t)e * inter + row) * sc_stride_row + g;
                uint2 packed = *reinterpret_cast<const uint2*>(w_up + w_off);
                q4_dequant_16_fp4_to_bf16(packed, w_up_sc[sc_off], s_Wu + r * 16);
            }
            // Warp 3 (threads 96..127): load s_A1[16, 16] when m_valid1 > 0
            else if (m_valid1 > 0) {
                int t3 = tid - 96;
                int m = t3 >> 1;
                int half = t3 & 1;
                uint4* dst4 = reinterpret_cast<uint4*>(s_A1 + m * 16 + half * 8);
                if (m < m_valid1) {
                    const uint4* src4 = reinterpret_cast<const uint4*>(
                        x_sorted + (size_t)(start + m0 + 16 + m) * D + k0 + half * 8);
                    *dst4 = *src4;
                } else {
                    *dst4 = make_uint4(0, 0, 0, 0);
                }
            }
            __syncthreads();

            wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a_frag;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> b_frag;
            const __nv_bfloat16* w_ptr = ((wid < 2) ? s_Wg : s_Wu) + (wid & 1) * 256;
            wmma::load_matrix_sync(b_frag, w_ptr, 16);
            wmma::load_matrix_sync(a_frag, s_A0, 16);
            wmma::mma_sync(acc0, a_frag, b_frag, acc0);
            if (m_valid1 > 0) {
                wmma::load_matrix_sync(a_frag, s_A1, 16);
                wmma::mma_sync(acc1, a_frag, b_frag, acc1);
            }
            __syncthreads();
        }

        wmma::store_matrix_sync(s_out[wid], acc0, 16, wmma::mem_row_major);
        __syncthreads();
        for (int idx = tid; idx < m_valid0 * 32; idx += 128) {
            int m = idx >> 5;
            int r = idx & 31;
            int sub = r >> 4;
            int rr = r & 15;
            float gv = s_out[sub][m * 16 + rr] * gs_g;
            float uv = s_out[2 + sub][m * 16 + rr] * gs_u;
            act_sorted[(size_t)(start + m0 + m) * inter + row0 + r] = __float2bfloat16(q4_silu(gv) * uv);
        }
        __syncthreads();

        if (m_valid1 > 0) {
            wmma::store_matrix_sync(s_out[wid], acc1, 16, wmma::mem_row_major);
            __syncthreads();
            for (int idx = tid; idx < m_valid1 * 32; idx += 128) {
                int m = idx >> 5;
                int r = idx & 31;
                int sub = r >> 4;
                int rr = r & 15;
                float gv = s_out[sub][m * 16 + rr] * gs_g;
                float uv = s_out[2 + sub][m * 16 + rr] * gs_u;
                act_sorted[(size_t)(start + m0 + 16 + m) * inter + row0 + r] = __float2bfloat16(q4_silu(gv) * uv);
            }
            __syncthreads();
        }
    }
}

// Grid: (E, D / 64), Block: 128 threads (4 warps, each computes 16 output dims)
__global__ void qwen4_moe_nvfp4_down_wmma_kernel(
    const __nv_bfloat16* __restrict__ act_sorted,
    const int32_t* __restrict__ offsets,
    const uint8_t* __restrict__ w_down, const uint8_t* __restrict__ w_down_sc, const float* __restrict__ w_down_gs,
    __nv_bfloat16* __restrict__ down_sorted,
    int D, int inter) {
    using namespace nvcuda;
    int e = blockIdx.x;
    int start = offsets[e];
    int cnt = offsets[e + 1] - start;
    if (cnt <= 0) return;

    int d0 = blockIdx.y * 64;
    int tid = threadIdx.x;
    int wid = tid >> 5;

    __shared__ __nv_bfloat16 s_A0[16 * 16];
    __shared__ __nv_bfloat16 s_A1[16 * 16];
    __shared__ __nv_bfloat16 s_Wd[64 * 16];
    __shared__ float s_out[4][256];

    size_t w_stride_row = (size_t)inter / 2;
    size_t sc_stride_row = (size_t)inter / 16;
    float gs_d = w_down_gs[e];
    int num_groups = inter / 16;

    for (int m0 = 0; m0 < cnt; m0 += 32) {
        int m_valid0 = min(16, cnt - m0);
        int m_valid1 = max(0, min(16, cnt - (m0 + 16)));
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc0, acc1;
        wmma::fill_fragment(acc0, 0.0f);
        if (m_valid1 > 0) wmma::fill_fragment(acc1, 0.0f);

        for (int g = 0; g < num_groups; ++g) {
            int k0 = g * 16;
            if (tid < 32) {
                int m = tid >> 1;
                int half = tid & 1;
                uint4* dst4 = reinterpret_cast<uint4*>(s_A0 + m * 16 + half * 8);
                if (m < m_valid0) {
                    const uint4* src4 = reinterpret_cast<const uint4*>(
                        act_sorted + (size_t)(start + m0 + m) * inter + k0 + half * 8);
                    *dst4 = *src4;
                } else {
                    *dst4 = make_uint4(0, 0, 0, 0);
                }
            } else if (tid < 64) {
                if (m_valid1 > 0) {
                    int t1 = tid - 32;
                    int m = t1 >> 1;
                    int half = t1 & 1;
                    uint4* dst4 = reinterpret_cast<uint4*>(s_A1 + m * 16 + half * 8);
                    if (m < m_valid1) {
                        const uint4* src4 = reinterpret_cast<const uint4*>(
                            act_sorted + (size_t)(start + m0 + 16 + m) * inter + k0 + half * 8);
                        *dst4 = *src4;
                    } else {
                        *dst4 = make_uint4(0, 0, 0, 0);
                    }
                }
            } else {
                int r = tid - 64; // 0..63
                int d = d0 + r;
                size_t w_off = ((size_t)e * D + d) * w_stride_row + (size_t)g * 8;
                size_t sc_off = ((size_t)e * D + d) * sc_stride_row + g;
                uint2 packed = *reinterpret_cast<const uint2*>(w_down + w_off);
                q4_dequant_16_fp4_to_bf16(packed, w_down_sc[sc_off], s_Wd + r * 16);
            }
            __syncthreads();

            wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a_frag;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> b_frag;
            wmma::load_matrix_sync(b_frag, s_Wd + wid * 256, 16);
            wmma::load_matrix_sync(a_frag, s_A0, 16);
            wmma::mma_sync(acc0, a_frag, b_frag, acc0);
            if (m_valid1 > 0) {
                wmma::load_matrix_sync(a_frag, s_A1, 16);
                wmma::mma_sync(acc1, a_frag, b_frag, acc1);
            }
            __syncthreads();
        }

        wmma::store_matrix_sync(s_out[wid], acc0, 16, wmma::mem_row_major);
        __syncthreads();
        for (int idx = tid; idx < m_valid0 * 64; idx += 128) {
            int m = idx >> 6;
            int r = idx & 63;
            int sub = r >> 4;
            int rr = r & 15;
            down_sorted[(size_t)(start + m0 + m) * D + d0 + r] = __float2bfloat16(s_out[sub][m * 16 + rr] * gs_d);
        }
        __syncthreads();

        if (m_valid1 > 0) {
            wmma::store_matrix_sync(s_out[wid], acc1, 16, wmma::mem_row_major);
            __syncthreads();
            for (int idx = tid; idx < m_valid1 * 64; idx += 128) {
                int m = idx >> 6;
                int r = idx & 63;
                int sub = r >> 4;
                int rr = r & 15;
                down_sorted[(size_t)(start + m0 + 16 + m) * D + d0 + r] = __float2bfloat16(s_out[sub][m * 16 + rr] * gs_d);
            }
            __syncthreads();
        }
    }
}

__global__ void qwen4_moe_scatter_add_kernel(
    const __nv_bfloat16* __restrict__ down_sorted,
    const int32_t* __restrict__ tk_to_sorted,
    const float* __restrict__ topk_weights,
    __nv_bfloat16* __restrict__ out,
    int T, int D, int K) {
    int t = blockIdx.x;
    int d = blockIdx.y * blockDim.x + threadIdx.x;
    if (d >= D) return;
    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        int tk = t * K + k;
        int pos = tk_to_sorted[tk];
        if (pos < 0) continue;
        sum += __bfloat162float(down_sorted[(size_t)pos * D + d]) * topk_weights[tk];
    }
    out[(size_t)t * D + d] = __float2bfloat16(sum);
}

void launch_qwen4_moe_nvfp4_prefill(
    const __nv_bfloat16* x,
    const int32_t* topk_ids, const float* topk_weights,
    const uint8_t* w_gate, const uint8_t* w_gate_sc, const float* w_gate_gs,
    const uint8_t* w_up,   const uint8_t* w_up_sc,   const float* w_up_gs,
    const uint8_t* w_down, const uint8_t* w_down_sc, const float* w_down_gs,
    int32_t* d_exp_counts, int32_t* d_exp_offsets, int32_t* d_exp_cursors,
    int32_t* d_sorted_tk, int32_t* d_tk_to_sorted,
    __nv_bfloat16* d_x_sorted, __nv_bfloat16* act_buf, __nv_bfloat16* d_down_sorted,
    __nv_bfloat16* out, int T, int E, int D, int inter, int K, cudaStream_t stream,
    int e_start, int e_count) {
    if (T <= 0) return;
    if (e_count < 0) e_count = E;
    int TK = T * K;
    cudaMemsetAsync(d_exp_counts, 0, sizeof(int32_t) * e_count, stream);
    qwen4_moe_count_experts_kernel<<<(TK + 255) / 256, 256, 0, stream>>>(topk_ids, TK, e_start, e_count, d_exp_counts);
    qwen4_moe_prefix_sum_kernel<<<1, 1, 0, stream>>>(d_exp_counts, d_exp_offsets, d_exp_cursors, e_count);
    qwen4_moe_scatter_route_kernel<<<(TK + 255) / 256, 256, 0, stream>>>(
        topk_ids, TK, e_start, e_count, d_exp_cursors, d_sorted_tk, d_tk_to_sorted);
    qwen4_moe_gather_x_kernel<<<TK, 256, 0, stream>>>(x, d_sorted_tk, d_exp_offsets, e_count, d_x_sorted, D, K);

    dim3 g1(e_count, inter / 32);
    qwen4_moe_nvfp4_gate_up_wmma_kernel<<<g1, 128, 0, stream>>>(
        d_x_sorted, d_exp_offsets,
        w_gate, w_gate_sc, w_gate_gs, w_up, w_up_sc, w_up_gs,
        act_buf, D, inter);

    dim3 g2(e_count, D / 64);
    qwen4_moe_nvfp4_down_wmma_kernel<<<g2, 128, 0, stream>>>(
        act_buf, d_exp_offsets, w_down, w_down_sc, w_down_gs, d_down_sorted, D, inter);

    dim3 g3(T, (D + 255) / 256);
    qwen4_moe_scatter_add_kernel<<<g3, 256, 0, stream>>>(
        d_down_sorted, d_tk_to_sorted, topk_weights, out, T, D, K);
}

__global__ void qwen4_argmax_batch_kernel(
    const __nv_bfloat16* __restrict__ logits, int V, int32_t* __restrict__ d_out_ids) {
    int b = blockIdx.x;
    const __nv_bfloat16* row = logits + (size_t)b * V;
    __shared__ float s_val[256];
    __shared__ int32_t s_idx[256];
    float best_v = -FLT_MAX;
    int32_t best_i = 0;
    for (int i = threadIdx.x; i < V; i += blockDim.x) {
        float v = __bfloat162float(row[i]);
        if (v > best_v) { best_v = v; best_i = i; }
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
    if (threadIdx.x == 0) d_out_ids[b] = s_idx[0];
}

void launch_qwen4_argmax_batch(
    const __nv_bfloat16* logits, int B, int V, int32_t* d_out_ids, cudaStream_t stream) {
    qwen4_argmax_batch_kernel<<<B, 256, 0, stream>>>(logits, V, d_out_ids);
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

// Fast vectorized BF16 GEMV for M=1 tiny-N projections (block_inject, in_proj_a/b, router, shared_gate)
__global__ void qwen4_bf16_gemv_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int N, int K) {
    int row = blockIdx.x;
    if (row >= N) return;
    int K8 = K / 8;
    const uint4* x4 = reinterpret_cast<const uint4*>(x);
    const uint4* w4 = reinterpret_cast<const uint4*>(w + (size_t)row * K);
    float acc = 0.0f;
    for (int i = threadIdx.x; i < K8; i += blockDim.x) {
        uint4 xv = x4[i];
        uint4 wv = w4[i];
        const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 xf = __bfloat1622float2(xb[j]);
            float2 wf = __bfloat1622float2(wb[j]);
            acc += xf.x * wf.x + xf.y * wf.y;
        }
    }
    __shared__ float smem[32];
    acc = q4_block_sum(acc, smem);
    if (threadIdx.x == 0) out[row] = __float2bfloat16(acc);
}

void launch_qwen4_bf16_gemv(
    const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* out,
    int N, int K, cudaStream_t stream) {
    int threads = (K >= 2048) ? 256 : 128;
    qwen4_bf16_gemv_kernel<<<N, threads, 0, stream>>>(x, w, out, N, K);
}

void launch_qwen4_argmax(
    const __nv_bfloat16* logits, int V, int32_t* d_out_id, cudaStream_t stream) {
    qwen4_argmax_kernel<<<1, 256, 0, stream>>>(logits, V, d_out_id);
}

// ---------------------------------------------------------------------------
// 9. Batched multi-slot kernels (B concurrent slots, L tokens/slot, T = B * L)
// ---------------------------------------------------------------------------
__global__ void qwen4_causal_conv1d_silu_batch_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* const* __restrict__ d_states,
    __nv_bfloat16* __restrict__ out,
    int L, int C, int ksize,
    __nv_bfloat16* const* __restrict__ d_snap_states) {
    int b = blockIdx.y;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    int S = ksize - 1;
    __nv_bfloat16* conv_state = d_states[b];
    __nv_bfloat16* snap_state = d_snap_states ? d_snap_states[b] : nullptr;

    float h[4] = {};
    for (int i = 0; i < S; ++i) h[i] = __bfloat162float(conv_state[(size_t)i * C + c]);
    float wk[4] = {};
    for (int k = 0; k < ksize; ++k) wk[k] = __bfloat162float(w[(size_t)c * ksize + k]);

    int tok_base = b * L;
    for (int t = 0; t < L; ++t) {
        float xt = __bfloat162float(x[(size_t)(tok_base + t) * C + c]);
        float acc = xt * wk[ksize - 1];
        for (int i = 0; i < S; ++i) acc += h[i] * wk[i];
        out[(size_t)(tok_base + t) * C + c] = __float2bfloat16(q4_silu(acc));
        for (int i = 0; i < S - 1; ++i) h[i] = h[i + 1];
        if (S > 0) h[S - 1] = xt;
        if (snap_state) {
            for (int i = 0; i < S; ++i) {
                snap_state[(size_t)(t * S + i) * C + c] = __float2bfloat16(h[i]);
            }
        }
    }
    for (int i = 0; i < S; ++i) conv_state[(size_t)i * C + c] = __float2bfloat16(h[i]);
}

void launch_qwen4_causal_conv1d_silu_batch(
    const __nv_bfloat16* x, const __nv_bfloat16* w,
    __nv_bfloat16* const* d_states, __nv_bfloat16* out,
    int B, int L, int C, int ksize, cudaStream_t stream,
    __nv_bfloat16* const* d_snap_states) {
    dim3 grid((C + 255) / 256, B);
    qwen4_causal_conv1d_silu_batch_kernel<<<grid, 256, 0, stream>>>(
        x, w, d_states, out, L, C, ksize, d_snap_states);
}

__global__ void qwen4_gated_delta_rule_batch_kernel(
    const __nv_bfloat16* __restrict__ qkv_conv,
    const __nv_bfloat16* __restrict__ a_in,
    const __nv_bfloat16* __restrict__ b_in,
    const __nv_bfloat16* __restrict__ A_log,
    const __nv_bfloat16* __restrict__ dt_bias,
    float* const* __restrict__ d_states,
    __nv_bfloat16* __restrict__ out,
    int L, int num_k_heads, int num_v_heads, int head_dim,
    float* const* __restrict__ d_snap_states) {
    int hv = blockIdx.x;
    int col_blk = blockIdx.y; // 0..3
    int b = blockIdx.z;
    int hk = hv / (num_v_heads / num_k_heads);
    int tid = threadIdx.x; // 0..127
    int col_local = tid >> 2; // 0..31
    int sub = tid & 3;        // 0..3
    int j = col_blk * 32 + col_local;
    int i_base = sub * 32;

    int key_dim = num_k_heads * head_dim;
    int val_dim = num_v_heads * head_dim;
    int qkv_stride = key_dim * 2 + val_dim;

    float* S_head = d_states[b] + (size_t)hv * head_dim * head_dim;
    float* snap_states = d_snap_states ? d_snap_states[b] : nullptr;

    float s_reg[32];
    #pragma unroll 4
    for (int r = 0; r < 32; ++r) s_reg[r] = S_head[(i_base + r) * 128 + j];

    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float smem[32];

    float neg_exp_A = -expf(__bfloat162float(A_log[hv]));
    float dt_b = __bfloat162float(dt_bias[hv]);
    float q_scale = rsqrtf((float)head_dim);

    int tok_base = b * L;
    for (int t = 0; t < L; ++t) {
        int gt = tok_base + t;
        const __nv_bfloat16* row = qkv_conv + (size_t)gt * qkv_stride;
        float q_val = __bfloat162float(row[hk * 128 + tid]);
        float k_val = __bfloat162float(row[key_dim + hk * 128 + tid]);
        float v_val = __bfloat162float(row[2 * key_dim + hv * 128 + j]);

        float q_ss = q4_block_sum(q_val * q_val, smem);
        s_q[tid] = q_val * rsqrtf(q_ss + 1e-6f) * q_scale;
        float k_ss = q4_block_sum(k_val * k_val, smem);
        s_k[tid] = k_val * rsqrtf(k_ss + 1e-6f);
        __syncthreads();

        float a_val = __bfloat162float(a_in[(size_t)gt * num_v_heads + hv]);
        float b_val = __bfloat162float(b_in[(size_t)gt * num_v_heads + hv]);
        float beta = q4_sigmoid(b_val);
        float decay = expf(neg_exp_A * q4_softplus(a_val + dt_b));

        float kv_mem = 0.0f;
        #pragma unroll 4
        for (int r = 0; r < 32; ++r) {
            float s_ij = s_reg[r] * decay;
            s_reg[r] = s_ij;
            kv_mem += s_ij * s_k[i_base + r];
        }
        kv_mem += __shfl_xor_sync(0xffffffff, kv_mem, 1);
        kv_mem += __shfl_xor_sync(0xffffffff, kv_mem, 2);

        float delta = (v_val - kv_mem) * beta;
        float o_j = 0.0f;
        #pragma unroll 4
        for (int r = 0; r < 32; ++r) {
            float s_ij = s_reg[r] + s_k[i_base + r] * delta;
            s_reg[r] = s_ij;
            o_j += s_ij * s_q[i_base + r];
        }
        o_j += __shfl_xor_sync(0xffffffff, o_j, 1);
        o_j += __shfl_xor_sync(0xffffffff, o_j, 2);

        if (sub == 0) out[(size_t)gt * val_dim + hv * 128 + j] = __float2bfloat16(o_j);
        if (snap_states && t < L - 1) {
            float* S_snap = snap_states + ((size_t)t * num_v_heads + hv) * head_dim * head_dim;
            #pragma unroll 4
            for (int r = 0; r < 32; ++r) S_snap[(i_base + r) * 128 + j] = s_reg[r];
        }
        __syncthreads();
    }

    #pragma unroll 4
    for (int r = 0; r < 32; ++r) S_head[(i_base + r) * 128 + j] = s_reg[r];
}

void launch_qwen4_gated_delta_rule_batch(
    const __nv_bfloat16* qkv_conv, const __nv_bfloat16* a, const __nv_bfloat16* b,
    const __nv_bfloat16* A_log, const __nv_bfloat16* dt_bias,
    float* const* d_states, __nv_bfloat16* out,
    int B, int L, int num_k_heads, int num_v_heads, int head_dim, cudaStream_t stream,
    float* const* d_snap_states) {
    dim3 grid(num_v_heads, 4, B);
    qwen4_gated_delta_rule_batch_kernel<<<grid, 128, 0, stream>>>(
        qkv_conv, a, b, A_log, dt_bias, d_states, out, L, num_k_heads, num_v_heads, head_dim, d_snap_states);
}

__global__ void qwen4_attn_qk_prep_batch_kernel(
    const __nv_bfloat16* __restrict__ q_proj_out, const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in, const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w, __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ gate_out,
    __nv_bfloat16* const* __restrict__ d_k_caches, __nv_bfloat16* const* __restrict__ d_v_caches,
    int L, const int32_t* __restrict__ d_positions,
    int Hq, int Hkv, int head_dim, int rotary_dim, float rope_theta, float eps) {
    int gt = blockIdx.x;
    int b = gt / L;
    int t = gt % L;
    int h = blockIdx.y;
    int d = threadIdx.x;
    int pos = d_positions[b] + t;
    __shared__ float smem[32];
    __shared__ float s_buf[256];
    if (h < Hq) {
        size_t in_base = ((size_t)gt * Hq + h) * (2 * head_dim);
        size_t out_base = ((size_t)gt * Hq + h) * head_dim;
        float qv = __bfloat162float(q_proj_out[in_base + d]);
        gate_out[out_base + d] = q_proj_out[in_base + head_dim + d];
        float ss = q4_block_sum(qv * qv, smem);
        float inv = rsqrtf(ss / (float)head_dim + eps);
        s_buf[d] = qv * inv * (1.0f + __bfloat162float(q_norm_w[d]));
        __syncthreads();
        int half_r = rotary_dim / 2;
        if (d < half_r) {
            float x0 = s_buf[d], x1 = s_buf[d + half_r];
            q4_apply_rope_pair(x0, x1, d, pos, rotary_dim, rope_theta);
            q_out[out_base + d] = __float2bfloat16(x0);
            q_out[out_base + d + half_r] = __float2bfloat16(x1);
        } else if (d >= rotary_dim) {
            q_out[out_base + d] = __float2bfloat16(s_buf[d]);
        }
    } else {
        int kh = h - Hq;
        __nv_bfloat16* k_cache = d_k_caches[b];
        __nv_bfloat16* v_cache = d_v_caches[b];
        size_t in_base = ((size_t)gt * Hkv + kh) * head_dim;
        size_t cache_base = ((size_t)pos * Hkv + kh) * head_dim;
        v_cache[cache_base + d] = v_in[in_base + d];
        float kv = __bfloat162float(k_in[in_base + d]);
        float ss = q4_block_sum(kv * kv, smem);
        float inv = rsqrtf(ss / (float)head_dim + eps);
        s_buf[d] = kv * inv * (1.0f + __bfloat162float(k_norm_w[d]));
        __syncthreads();
        int half_r = rotary_dim / 2;
        if (d < half_r) {
            float x0 = s_buf[d], x1 = s_buf[d + half_r];
            q4_apply_rope_pair(x0, x1, d, pos, rotary_dim, rope_theta);
            k_cache[cache_base + d] = __float2bfloat16(x0);
            k_cache[cache_base + d + half_r] = __float2bfloat16(x1);
        } else if (d >= rotary_dim) {
            k_cache[cache_base + d] = __float2bfloat16(s_buf[d]);
        }
    }
}

void launch_qwen4_attn_qk_prep_batch(
    const __nv_bfloat16* q_proj_out, const __nv_bfloat16* k_in, const __nv_bfloat16* v_in,
    const __nv_bfloat16* q_norm_w, const __nv_bfloat16* k_norm_w,
    __nv_bfloat16* q_out, __nv_bfloat16* gate_out,
    __nv_bfloat16* const* d_k_caches, __nv_bfloat16* const* d_v_caches,
    int B, int L, const int32_t* d_positions,
    int Hq, int Hkv, int head_dim, int rotary_dim, float rope_theta, float eps,
    cudaStream_t stream) {
    qwen4_attn_qk_prep_batch_kernel<<<dim3(B * L, Hq + Hkv), head_dim, 0, stream>>>(
        q_proj_out, k_in, v_in, q_norm_w, k_norm_w, q_out, gate_out, d_k_caches, d_v_caches,
        L, d_positions, Hq, Hkv, head_dim, rotary_dim, rope_theta, eps);
}

__global__ void qwen4_qsa_k_compress_batch_kernel(
    const __nv_bfloat16* __restrict__ idx_qk, const __nv_bfloat16* __restrict__ k_norm_w,
    __nv_bfloat16* const* __restrict__ d_k_tails, __nv_bfloat16* const* __restrict__ d_comp_ks,
    int L, const int32_t* __restrict__ d_positions,
    int n_heads, int head_dim, int rotary_dim, int compress_ratio, float rope_theta, float eps,
    __nv_bfloat16* const* __restrict__ d_snap_tails) {
    int b = blockIdx.x;
    int d = threadIdx.x;
    int start_pos = d_positions[b];
    __nv_bfloat16* k_tail = d_k_tails[b];
    __nv_bfloat16* comp_k_cache = d_comp_ks[b];
    __nv_bfloat16* snap_tail = d_snap_tails ? d_snap_tails[b] : nullptr;

    __shared__ float smem[32];
    __shared__ float s_buf[128];
    int k_offset = n_heads * head_dim;
    int stride = (n_heads + 1) * head_dim;
    int tok_base = b * L;
    for (int t = 0; t < L; ++t) {
        int pos = start_pos + t;
        int slot_in_grp = pos % compress_ratio;
        k_tail[slot_in_grp * head_dim + d] = idx_qk[(size_t)(tok_base + t) * stride + k_offset + d];
        __syncthreads();
        if (slot_in_grp == compress_ratio - 1) {
            float sum = 0.0f;
            for (int r = 0; r < compress_ratio; ++r) sum += __bfloat162float(k_tail[r * head_dim + d]);
            float mean_v = __bfloat162float(__float2bfloat16(sum / (float)compress_ratio));
            float ss = q4_block_sum(mean_v * mean_v, smem);
            float inv = rsqrtf(ss / (float)head_dim + eps);
            s_buf[d] = mean_v * inv * (1.0f + __bfloat162float(k_norm_w[d]));
            __syncthreads();
            int grp_idx = pos / compress_ratio;
            int grp_start_pos = grp_idx * compress_ratio;
            int half_r = rotary_dim / 2;
            if (d < half_r) {
                float x0 = s_buf[d], x1 = s_buf[d + half_r];
                q4_apply_rope_pair(x0, x1, d, grp_start_pos, rotary_dim, rope_theta);
                comp_k_cache[(size_t)grp_idx * head_dim + d] = __float2bfloat16(x0);
                comp_k_cache[(size_t)grp_idx * head_dim + d + half_r] = __float2bfloat16(x1);
            } else if (d >= rotary_dim) {
                comp_k_cache[(size_t)grp_idx * head_dim + d] = __float2bfloat16(s_buf[d]);
            }
            __syncthreads();
        }
        if (snap_tail && t < L - 1) {
            __nv_bfloat16* dst = snap_tail + (size_t)t * compress_ratio * head_dim;
            for (int r = 0; r < compress_ratio; ++r) dst[r * head_dim + d] = k_tail[r * head_dim + d];
        }
    }
}

void launch_qwen4_qsa_k_compress_batch(
    const __nv_bfloat16* idx_qk, const __nv_bfloat16* k_norm_w,
    __nv_bfloat16* const* d_k_tails, __nv_bfloat16* const* d_comp_ks,
    int B, int L, const int32_t* d_positions,
    int n_heads, int head_dim, int rotary_dim, int compress_ratio,
    float rope_theta, float eps, cudaStream_t stream,
    __nv_bfloat16* const* d_snap_tails) {
    qwen4_qsa_k_compress_batch_kernel<<<B, head_dim, 0, stream>>>(
        idx_qk, k_norm_w, d_k_tails, d_comp_ks, L, d_positions,
        n_heads, head_dim, rotary_dim, compress_ratio, rope_theta, eps, d_snap_tails);
}

__global__ void qwen4_dense_attn_batch_kernel(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16* const* __restrict__ d_k_caches, __nv_bfloat16* const* __restrict__ d_v_caches,
    __nv_bfloat16* __restrict__ out, int L, const int32_t* __restrict__ d_positions,
    int Hq, int Hkv, int head_dim) {
    int gt = blockIdx.x;
    int b = gt / L;
    int t = gt % L;
    int hq = blockIdx.y;
    int hkv = hq / (Hq / Hkv);
    int d = threadIdx.x;
    int pos = d_positions[b] + t;
    const __nv_bfloat16* k_cache = d_k_caches[b];
    const __nv_bfloat16* v_cache = d_v_caches[b];
    float scale = rsqrtf((float)head_dim);

    size_t q_base = ((size_t)gt * Hq + hq) * head_dim;
    float q_val = __bfloat162float(q[q_base + d]) * scale;

    __shared__ float smem[32];
    float m_i = -FLT_MAX, l_i = 0.0f, acc = 0.0f;
    for (int kv_pos = 0; kv_pos <= pos; ++kv_pos) {
        size_t kv_base = ((size_t)kv_pos * Hkv + hkv) * head_dim;
        float score = q4_block_sum(q_val * __bfloat162float(k_cache[kv_base + d]), smem);
        float m_new = fmaxf(m_i, score);
        float alpha = expf(m_i - m_new);
        float p = expf(score - m_new);
        l_i = l_i * alpha + p;
        acc = acc * alpha + p * __bfloat162float(v_cache[kv_base + d]);
        m_i = m_new;
    }
    float o_val = (l_i > 0.0f) ? (acc / l_i) : 0.0f;
    float g_val = q4_sigmoid(__bfloat162float(gate[q_base + d]));
    out[q_base + d] = __float2bfloat16(o_val * g_val);
}

void launch_qwen4_dense_attn_batch(
    const __nv_bfloat16* q, const __nv_bfloat16* gate,
    __nv_bfloat16* const* d_k_caches, __nv_bfloat16* const* d_v_caches,
    __nv_bfloat16* out, int B, int L, const int32_t* d_positions,
    int Hq, int Hkv, int head_dim, cudaStream_t stream) {
    qwen4_dense_attn_batch_kernel<<<dim3(B * L, Hq), head_dim, 0, stream>>>(
        q, gate, d_k_caches, d_v_caches, out, L, d_positions, Hq, Hkv, head_dim);
}

} // namespace ink
