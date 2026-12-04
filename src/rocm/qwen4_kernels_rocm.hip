#include "qwen4_kernels_rocm.hpp"
#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>
#include <cfloat>
#include <cmath>
#include <cstdint>

namespace ink {

__device__ __forceinline__ int q4_min(int a, int b) { return a < b ? a : b; }
__device__ __forceinline__ int q4_max(int a, int b) { return a > b ? a : b; }

__device__ __forceinline__ float2 q4_bf16x2_u32_to_f32x2(uint32_t u) {
    return make_float2(__uint_as_float((u & 0xFFFFu) << 16), __uint_as_float(u & 0xFFFF0000u));
}

__device__ __forceinline__ float q4_fp8_e4m3_to_f32(uint8_t b) {
#if defined(__gfx950__)
    if ((b & 0x7Fu) == 0x7Fu) return 0.0f;
    return __builtin_amdgcn_cvt_f32_fp8((uint32_t)b, 0);
#else
    uint32_t u = (uint32_t)b;
    uint32_t ab = u & 0x7Fu;
    uint32_t sign = (u & 0x80u) << 24;
    if (ab == 0x7Fu) return 0.0f;
    if (ab < 8u) {
        float sub = (float)ab * 0.001953125f;
        return __uint_as_float(__float_as_uint(sub) | sign);
    }
    uint32_t exp = (ab >> 3) + 120u;
    uint32_t mant = (ab & 7u) << 20;
    return __uint_as_float(sign | (exp << 23) | mant);
#endif
}

__device__ __forceinline__ float q4_e2m1_to_f32(uint32_t n) {
    uint32_t mag = n & 7u;
    uint32_t sign = (n & 8u) << 28;
    uint32_t bits = (mag == 0u) ? 0u
                  : (mag == 1u) ? 0x3F000000u
                  : (((126u + (mag >> 1)) << 23) | ((mag & 1u) << 22));
    return __uint_as_float(sign | bits);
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

// Wavefront-portable reductions (wave32 on RDNA / gfx1151, wave64 on CDNA / gfx950)
__device__ __forceinline__ float q4_warp_sum(float v) {
    for (int off = warpSize >> 1; off > 0; off >>= 1) {
        v += __shfl_down(v, off);
    }
    return v;
}

// Fixed 32-lane sub-warp sum (works identically on wave32 and wave64)
__device__ __forceinline__ float q4_subwarp32_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down(v, off, 32);
    }
    return v;
}

__device__ __forceinline__ float q4_block_sum(float v, float* smem) {
    int lane = threadIdx.x & (warpSize - 1);
    int wid = threadIdx.x / warpSize;
    int nwarps = (blockDim.x + warpSize - 1) / warpSize;
    v = q4_warp_sum(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    float out = 0.0f;
    if (wid == 0) {
        out = (lane < nwarps) ? smem[lane] : 0.0f;
        out = q4_warp_sum(out);
        if (lane == 0) smem[0] = out;
    }
    __syncthreads();
    float res = smem[0];
    __syncthreads();
    return res;
}

// ---------------------------------------------------------------------------
// 1. Gemma-style (1 + w) RMSNorm (supports grouped normalization)
// ---------------------------------------------------------------------------
__global__ void qwen4_rmsnorm_kernel(
    const __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ w,
    __hip_bfloat16* __restrict__ out,
    int total_dim, int group_size, float eps) {
    int num_groups = total_dim / group_size;
    int row = blockIdx.x / num_groups;
    int g   = blockIdx.x % num_groups;
    size_t base = (size_t)row * total_dim + (size_t)g * group_size;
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
    const __hip_bfloat16* x, const __hip_bfloat16* w, __hip_bfloat16* out,
    int rows, int total_dim, int group_size, float eps, hipStream_t stream) {
    if (rows <= 0 || total_dim <= 0 || group_size <= 0) return;
    int num_groups = total_dim / group_size;
    int blocks = rows * num_groups;
    int threads = (group_size >= 256) ? 256 : 128;
    hipLaunchKernelGGL(qwen4_rmsnorm_kernel, dim3(blocks), dim3(threads), 0, stream,
                       x, w, out, total_dim, group_size, eps);
}

// ---------------------------------------------------------------------------
// 2. Hyper-Connections helpers
// ---------------------------------------------------------------------------
__global__ void qwen4_hc_silu_scale_kernel(__hip_bfloat16* x, int n, float inv_hc) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float v = __bfloat162float(x[idx]) * inv_hc;
        x[idx] = __float2bfloat16(q4_silu(v));
    }
}

void launch_qwen4_hc_silu_scale(__hip_bfloat16* x, int n, float inv_hc, hipStream_t stream) {
    if (n <= 0) return;
    int threads = 256;
    hipLaunchKernelGGL(qwen4_hc_silu_scale_kernel, dim3((n + threads - 1) / threads), dim3(threads), 0, stream,
                       x, n, inv_hc);
}

__global__ void qwen4_hc_mix_kernel(
    const __hip_bfloat16* __restrict__ x_norm,
    const __hip_bfloat16* __restrict__ up_logits,
    __hip_bfloat16* __restrict__ mixed_out,
    int T, int hc_count, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * D) return;
    int t = idx / D;
    int d = idx % D;
    float acc = 0.0f;
    for (int s = 0; s < hc_count; ++s) {
        size_t off = (size_t)(t * hc_count + s) * D + d;
        float w = q4_sigmoid(__bfloat162float(up_logits[off]));
        acc += w * __bfloat162float(x_norm[off]);
    }
    mixed_out[idx] = __float2bfloat16(acc / (float)hc_count);
}

void launch_qwen4_hc_mix(
    const __hip_bfloat16* x_norm, const __hip_bfloat16* up_logits, __hip_bfloat16* mixed_out,
    int T, int hc_count, int D, hipStream_t stream) {
    int n = T * D;
    if (n <= 0) return;
    int threads = 256;
    hipLaunchKernelGGL(qwen4_hc_mix_kernel, dim3((n + threads - 1) / threads), dim3(threads), 0, stream,
                       x_norm, up_logits, mixed_out, T, hc_count, D);
}

__global__ void qwen4_hc_inject_kernel(
    const __hip_bfloat16* __restrict__ hyper_in,
    const __hip_bfloat16* __restrict__ sub_out,
    const __hip_bfloat16* __restrict__ inj_logits,
    __hip_bfloat16* __restrict__ hyper_out,
    int T, int hc_count, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = T * hc_count * D;
    if (idx >= total) return;
    int d = idx % D;
    int ts = idx / D;
    int t = ts / hc_count;
    int s = ts % hc_count;
    float w = 2.0f * q4_sigmoid(__bfloat162float(inj_logits[t * hc_count + s]) / (float)hc_count);
    float val = __bfloat162float(hyper_in[idx]) + w * __bfloat162float(sub_out[(size_t)t * D + d]);
    hyper_out[idx] = __float2bfloat16(val);
}

void launch_qwen4_hc_inject(
    const __hip_bfloat16* hyper_in, const __hip_bfloat16* sub_out,
    const __hip_bfloat16* inj_logits, __hip_bfloat16* hyper_out,
    int T, int hc_count, int D, hipStream_t stream) {
    int n = T * hc_count * D;
    if (n <= 0) return;
    int threads = 256;
    hipLaunchKernelGGL(qwen4_hc_inject_kernel, dim3((n + threads - 1) / threads), dim3(threads), 0, stream,
                       hyper_in, sub_out, inj_logits, hyper_out, T, hc_count, D);
}

__global__ void qwen4_repeat_hc_kernel(
    const __hip_bfloat16* __restrict__ embed, __hip_bfloat16* __restrict__ hyper_out,
    int T, int hc_count, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * hc_count * D) return;
    int d = idx % D;
    int t = (idx / D) / hc_count;
    hyper_out[idx] = embed[(size_t)t * D + d];
}

void launch_qwen4_repeat_hc(
    const __hip_bfloat16* embed, __hip_bfloat16* hyper_out,
    int T, int hc_count, int D, hipStream_t stream) {
    int n = T * hc_count * D;
    if (n <= 0) return;
    int threads = 256;
    hipLaunchKernelGGL(qwen4_repeat_hc_kernel, dim3((n + threads - 1) / threads), dim3(threads), 0, stream,
                       embed, hyper_out, T, hc_count, D);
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
    __hip_bfloat16* __restrict__ d_out) {
    int t = blockIdx.x;
    int h = blockIdx.y;
    int d = threadIdx.x;

    auto get_hist = [&](int idx) -> int64_t {
        if (idx < 2) return d_slot_tok_hist[idx];
        return (int64_t)d_tokens[idx - 2];
    };
    int cur_idx = t + 2;
    int64_t s0 = get_hist(cur_idx);
    int64_t prev1 = get_hist(cur_idx - 1);
    int64_t prev2 = get_hist(cur_idx - 2);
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
    __hip_bfloat16* d_out, hipStream_t stream) {
    if (T <= 0) return;
    hipLaunchKernelGGL(qwen4_ple_ngram_lookup_kernel, dim3(T, 16), dim3(128), 0, stream,
                       d_tokens, T, eos_token_id, d_slot_tok_hist,
                       d_layer_multipliers, d_head_vocab_sizes, d_head_offsets,
                       d_shard_ptrs, rows_per_shard, weight_scale, d_out);
    hipLaunchKernelGGL(qwen4_ple_update_hist_kernel, dim3(1), dim3(1), 0, stream,
                       d_tokens, T, d_slot_tok_hist);
}

__global__ void qwen4_ple_gate_kernel(
    const __hip_bfloat16* __restrict__ key_norm,
    const __hip_bfloat16* __restrict__ query_norm,
    const __hip_bfloat16* __restrict__ value,
    __hip_bfloat16* __restrict__ gated_out,
    int hc_count, int D) {
    int ts = blockIdx.x;
    int t = ts / hc_count;
    size_t base = (size_t)ts * D;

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
        gated_out[base + d] = __float2bfloat16(gate * __bfloat162float(value[(size_t)t * D + d]));
    }
}

void launch_qwen4_ple_gate(
    const __hip_bfloat16* key_norm, const __hip_bfloat16* query_norm,
    const __hip_bfloat16* value, __hip_bfloat16* gated_out,
    int T, int hc_count, int D, hipStream_t stream) {
    if (T <= 0 || hc_count <= 0) return;
    hipLaunchKernelGGL(qwen4_ple_gate_kernel, dim3(T * hc_count), dim3(256), 0, stream,
                       key_norm, query_norm, value, gated_out, hc_count, D);
}

__global__ void qwen4_dilated_conv1d_silu_add_kernel(
    const __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ residual,
    const __hip_bfloat16* __restrict__ conv_w,
    __hip_bfloat16* __restrict__ conv_state,
    __hip_bfloat16* __restrict__ out,
    int T, int C, int K, int dilation,
    __hip_bfloat16* __restrict__ snap_states) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    int state_len = (K - 1) * dilation;
    float w0 = __bfloat162float(conv_w[(size_t)c * K + 0]);
    float w1 = __bfloat162float(conv_w[(size_t)c * K + 1]);
    float w2 = __bfloat162float(conv_w[(size_t)c * K + 2]);
    float w3 = __bfloat162float(conv_w[(size_t)c * K + 3]);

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
            __hip_bfloat16* dst = snap_states + (size_t)t * state_len * C;
            for (int i = 0; i < state_len; ++i) dst[(size_t)i * C + c] = __float2bfloat16(hist[i]);
        }
    }
    for (int i = 0; i < state_len; ++i) {
        conv_state[(size_t)i * C + c] = __float2bfloat16(hist[i]);
    }
}

void launch_qwen4_dilated_conv1d_silu_add(
    const __hip_bfloat16* x, const __hip_bfloat16* residual,
    const __hip_bfloat16* conv_w, __hip_bfloat16* conv_state,
    __hip_bfloat16* out, int T, int C, int K, int dilation, hipStream_t stream,
    __hip_bfloat16* snap_states) {
    if (T <= 0 || C <= 0) return;
    int threads = 256;
    hipLaunchKernelGGL(qwen4_dilated_conv1d_silu_add_kernel, dim3((C + threads - 1) / threads), dim3(threads), 0, stream,
                       x, residual, conv_w, conv_state, out, T, C, K, dilation, snap_states);
}

// ---------------------------------------------------------------------------
// 4. Linear Attention (Gated DeltaNet)
// ---------------------------------------------------------------------------
__global__ void qwen4_causal_conv1d_silu_kernel(
    const __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ conv_w,
    __hip_bfloat16* __restrict__ conv_state,
    __hip_bfloat16* __restrict__ out,
    int T, int C, int K,
    __hip_bfloat16* __restrict__ snap_states) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float w0 = __bfloat162float(conv_w[(size_t)c * K + 0]);
    float w1 = __bfloat162float(conv_w[(size_t)c * K + 1]);
    float w2 = __bfloat162float(conv_w[(size_t)c * K + 2]);
    float w3 = __bfloat162float(conv_w[(size_t)c * K + 3]);
    float s0 = __bfloat162float(conv_state[0 * (size_t)C + c]);
    float s1 = __bfloat162float(conv_state[1 * (size_t)C + c]);
    float s2 = __bfloat162float(conv_state[2 * (size_t)C + c]);
    for (int t = 0; t < T; ++t) {
        float cur = __bfloat162float(x[(size_t)t * C + c]);
        float acc = w0 * s0 + w1 * s1 + w2 * s2 + w3 * cur;
        out[(size_t)t * C + c] = __float2bfloat16(q4_silu(acc));
        s0 = s1;
        s1 = s2;
        s2 = cur;
        if (snap_states) {
            __hip_bfloat16* dst = snap_states + (size_t)t * 3 * C;
            dst[0 * (size_t)C + c] = __float2bfloat16(s0);
            dst[1 * (size_t)C + c] = __float2bfloat16(s1);
            dst[2 * (size_t)C + c] = __float2bfloat16(s2);
        }
    }
    conv_state[0 * (size_t)C + c] = __float2bfloat16(s0);
    conv_state[1 * (size_t)C + c] = __float2bfloat16(s1);
    conv_state[2 * (size_t)C + c] = __float2bfloat16(s2);
}

void launch_qwen4_causal_conv1d_silu(
    const __hip_bfloat16* x, const __hip_bfloat16* conv_w, __hip_bfloat16* conv_state,
    __hip_bfloat16* out, int T, int C, int K, hipStream_t stream,
    __hip_bfloat16* snap_states) {
    if (T <= 0 || C <= 0) return;
    int threads = 256;
    hipLaunchKernelGGL(qwen4_causal_conv1d_silu_kernel, dim3((C + threads - 1) / threads), dim3(threads), 0, stream,
                       x, conv_w, conv_state, out, T, C, K, snap_states);
}

// 4 blocks per V-head (32 cols/block, 4 threads/col, 32 floats/thread)
__global__ void qwen4_gated_delta_rule_kernel(
    const __hip_bfloat16* __restrict__ qkv_conv,
    const __hip_bfloat16* __restrict__ a_in,
    const __hip_bfloat16* __restrict__ b_in,
    const __hip_bfloat16* __restrict__ A_log,
    const __hip_bfloat16* __restrict__ dt_bias,
    float* __restrict__ state,
    __hip_bfloat16* __restrict__ out,
    int T, int num_k_heads, int num_v_heads, int head_dim,
    float* __restrict__ snap_states) {
    int hv = blockIdx.x;
    int col_blk = blockIdx.y; // 0..3
    int hk = hv / (num_v_heads / num_k_heads);
    int tid = threadIdx.x;    // 0..127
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
        const __hip_bfloat16* row = qkv_conv + (size_t)t * qkv_stride;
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
        // XOR 1 and 2 stay within 4-lane groups (safe on both wave32 and wave64)
        kv_mem += __shfl_xor(kv_mem, 1);
        kv_mem += __shfl_xor(kv_mem, 2);

        float delta = (v_val - kv_mem) * beta;
        float o_j = 0.0f;
        #pragma unroll 4
        for (int r = 0; r < 32; ++r) {
            float s_ij = s_reg[r] + s_k[i_base + r] * delta;
            s_reg[r] = s_ij;
            o_j += s_ij * s_q[i_base + r];
        }
        o_j += __shfl_xor(o_j, 1);
        o_j += __shfl_xor(o_j, 2);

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
    const __hip_bfloat16* qkv_conv, const __hip_bfloat16* a, const __hip_bfloat16* b,
    const __hip_bfloat16* A_log, const __hip_bfloat16* dt_bias,
    float* state, __hip_bfloat16* out,
    int T, int num_k_heads, int num_v_heads, int head_dim, hipStream_t stream,
    float* snap_states) {
    if (T <= 0 || num_v_heads <= 0) return;
    hipLaunchKernelGGL(qwen4_gated_delta_rule_kernel, dim3(num_v_heads, 4), dim3(128), 0, stream,
                       qkv_conv, a, b, A_log, dt_bias, state, out, T, num_k_heads, num_v_heads, head_dim, snap_states);
}

__global__ void qwen4_bf16_to_f32_bulk_kernel(const __hip_bfloat16* __restrict__ src, float* __restrict__ dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __bfloat162float(src[i]);
}

void launch_qwen4_bf16_to_f32(const __hip_bfloat16* src, float* dst, int n, hipStream_t stream) {
    if (n <= 0) return;
    hipLaunchKernelGGL(qwen4_bf16_to_f32_bulk_kernel, dim3((n + 255) / 256), dim3(256), 0, stream, src, dst, n);
}

__global__ void qwen4_bf16_add_inplace_kernel(__hip_bfloat16* __restrict__ dst, const __hip_bfloat16* __restrict__ src, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2bfloat16(__bfloat162float(dst[i]) + __bfloat162float(src[i]));
}

void launch_qwen4_bf16_add_inplace(__hip_bfloat16* dst, const __hip_bfloat16* src, int n, hipStream_t stream) {
    if (n <= 0) return;
    hipLaunchKernelGGL(qwen4_bf16_add_inplace_kernel, dim3((n + 255) / 256), dim3(256), 0, stream, dst, src, n);
}

__global__ void qwen4_hc_mean_kernel(
    const __hip_bfloat16* __restrict__ hyper, __hip_bfloat16* __restrict__ out,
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
    const __hip_bfloat16* hyper, __hip_bfloat16* out, int T, int hc_count, int D, hipStream_t stream) {
    int n = T * D;
    if (n <= 0) return;
    hipLaunchKernelGGL(qwen4_hc_mean_kernel, dim3((n + 255) / 256), dim3(256), 0, stream, hyper, out, T, hc_count, D);
}

__global__ void qwen4_rmsnorm_gated_kernel(
    const __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ z,
    const __hip_bfloat16* __restrict__ w,
    __hip_bfloat16* __restrict__ out,
    int head_dim, float eps, bool use_sigmoid) {
    int row = blockIdx.x;
    size_t base = (size_t)row * head_dim;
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
    const __hip_bfloat16* x, const __hip_bfloat16* z, const __hip_bfloat16* w,
    __hip_bfloat16* out, int rows, int head_dim, float eps, bool use_sigmoid, hipStream_t stream) {
    if (rows <= 0) return;
    hipLaunchKernelGGL(qwen4_rmsnorm_gated_kernel, dim3(rows), dim3(128), 0, stream,
                       x, z, w, out, head_dim, eps, use_sigmoid);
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
    const __hip_bfloat16* __restrict__ q_proj_out,
    const __hip_bfloat16* __restrict__ k_in,
    const __hip_bfloat16* __restrict__ v_in,
    const __hip_bfloat16* __restrict__ q_norm_w,
    const __hip_bfloat16* __restrict__ k_norm_w,
    __hip_bfloat16* __restrict__ q_out,
    __hip_bfloat16* __restrict__ gate_out,
    __hip_bfloat16* __restrict__ k_cache,
    __hip_bfloat16* __restrict__ v_cache,
    int T, int start_pos, int Hq, int Hkv, int head_dim, int rotary_dim,
    float rope_theta, float eps) {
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
    const __hip_bfloat16* q_proj_out, const __hip_bfloat16* k_in, const __hip_bfloat16* v_in,
    const __hip_bfloat16* q_norm_w, const __hip_bfloat16* k_norm_w,
    __hip_bfloat16* q_out, __hip_bfloat16* gate_out,
    __hip_bfloat16* k_cache, __hip_bfloat16* v_cache,
    int T, int start_pos, int Hq, int Hkv, int head_dim, int rotary_dim,
    float rope_theta, float eps, hipStream_t stream) {
    if (T <= 0) return;
    hipLaunchKernelGGL(qwen4_attn_qk_prep_kernel, dim3(T, Hq + Hkv), dim3(head_dim), 0, stream,
                       q_proj_out, k_in, v_in, q_norm_w, k_norm_w,
                       q_out, gate_out, k_cache, v_cache,
                       T, start_pos, Hq, Hkv, head_dim, rotary_dim, rope_theta, eps);
}

__global__ void qwen4_qsa_q_prep_kernel(
    const __hip_bfloat16* __restrict__ idx_qk,
    const __hip_bfloat16* __restrict__ q_norm_w,
    __hip_bfloat16* __restrict__ idx_q_out,
    int T, int start_pos, int n_heads, int head_dim, int rotary_dim,
    float rope_theta, float eps) {
    int t = blockIdx.x;
    int h = blockIdx.y;
    int d = threadIdx.x;
    int pos = start_pos + t;
    __shared__ float smem[32];
    __shared__ float s_buf[128];

    size_t in_base = (size_t)t * (n_heads + 1) * head_dim + (size_t)h * head_dim;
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

__global__ void qwen4_qsa_k_compress_kernel(
    const __hip_bfloat16* __restrict__ idx_qk,
    const __hip_bfloat16* __restrict__ k_norm_w,
    __hip_bfloat16* __restrict__ k_tail,
    __hip_bfloat16* __restrict__ comp_k_cache,
    int T, int start_pos, int n_heads, int head_dim, int rotary_dim,
    int compress_ratio, float rope_theta, float eps,
    __hip_bfloat16* __restrict__ snap_tail) {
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
            __hip_bfloat16* dst = snap_tail + (size_t)t * compress_ratio * head_dim;
            for (int r = 0; r < compress_ratio; ++r) dst[r * head_dim + d] = k_tail[r * head_dim + d];
        }
    }
}

void launch_qwen4_qsa_prep_and_compress(
    const __hip_bfloat16* idx_qk,
    const __hip_bfloat16* q_norm_w, const __hip_bfloat16* k_norm_w,
    __hip_bfloat16* idx_q_out, __hip_bfloat16* k_tail, __hip_bfloat16* comp_k_cache,
    int T, int start_pos, int n_heads, int head_dim, int rotary_dim,
    int compress_ratio, float rope_theta, float eps, hipStream_t stream,
    __hip_bfloat16* snap_tail) {
    if (T <= 0) return;
    hipLaunchKernelGGL(qwen4_qsa_q_prep_kernel, dim3(T, n_heads), dim3(head_dim), 0, stream,
                       idx_qk, q_norm_w, idx_q_out, T, start_pos, n_heads, head_dim, rotary_dim, rope_theta, eps);
    hipLaunchKernelGGL(qwen4_qsa_k_compress_kernel, dim3(1), dim3(head_dim), 0, stream,
                       idx_qk, k_norm_w, k_tail, comp_k_cache, T, start_pos, n_heads, head_dim, rotary_dim,
                       compress_ratio, rope_theta, eps, snap_tail);
}

__global__ void qwen4_qsa_score_groups_kernel(
    const __hip_bfloat16* __restrict__ idx_q,
    const __hip_bfloat16* __restrict__ comp_k_cache,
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
            float2 q0 = q4_bf16x2_u32_to_f32x2(qv.x); float2 k0 = q4_bf16x2_u32_to_f32x2(kv.x);
            float2 q1 = q4_bf16x2_u32_to_f32x2(qv.y); float2 k1 = q4_bf16x2_u32_to_f32x2(kv.y);
            float2 q2 = q4_bf16x2_u32_to_f32x2(qv.z); float2 k2 = q4_bf16x2_u32_to_f32x2(kv.z);
            float2 q3 = q4_bf16x2_u32_to_f32x2(qv.w); float2 k3 = q4_bf16x2_u32_to_f32x2(kv.w);
            dot += q0.x * k0.x + q0.y * k0.y + q1.x * k1.x + q1.y * k1.y
                 + q2.x * k2.x + q2.y * k2.y + q3.x * k3.x + q3.y * k3.y;
        }
        if (dot > 0.0f) total += dot;
    }
    scores[(size_t)t * num_groups_stride + g] = total * rsqrtf((float)idx_dim);
}

// Wavefront-portable deterministic top-K group selection with recency-first tie-breaking
__device__ __forceinline__ void qwen4_qsa_topk_groups_impl(
    const float* __restrict__ row,
    int32_t* __restrict__ out,
    int complete_groups, int group_budget) {
    const int tid = threadIdx.x;
    if (complete_groups <= group_budget) {
        for (int i = tid; i < group_budget; i += blockDim.x) {
            out[i] = (i < complete_groups) ? i : -1;
        }
        return;
    }

    __shared__ float s_val[256];
    __shared__ int32_t s_idx[256];
    const int sink_groups = q4_min(4, complete_groups);
    const int local_start = q4_max(sink_groups, complete_groups - 16);
    const int reserved = sink_groups + (complete_groups - local_start);
    const int rem_budget = q4_max(0, group_budget - reserved);

    float thresh = 0.0f;
    if (rem_budget > 0 && local_start > sink_groups) {
        float local_min = FLT_MAX, local_max = -FLT_MAX;
        for (int g = sink_groups + tid; g < local_start; g += blockDim.x) {
            float v = row[g];
            if (v < local_min) local_min = v;
            if (v > local_max) local_max = v;
        }
        s_val[tid] = local_min;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s && s_val[tid + s] < s_val[tid]) s_val[tid] = s_val[tid + s];
            __syncthreads();
        }
        float lo = s_val[0];
        __syncthreads();
        s_val[tid] = local_max;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s && s_val[tid + s] > s_val[tid]) s_val[tid] = s_val[tid + s];
            __syncthreads();
        }
        float hi = s_val[0];

        for (int it = 0; it < 24; ++it) {
            float mid = 0.5f * (lo + hi);
            int cnt = 0;
            for (int g = sink_groups + tid; g < local_start; g += blockDim.x) {
                if (row[g] >= mid) ++cnt;
            }
            s_idx[tid] = cnt;
            __syncthreads();
            for (int s = 128; s > 0; s >>= 1) {
                if (tid < s) s_idx[tid] += s_idx[tid + s];
                __syncthreads();
            }
            if (s_idx[0] >= rem_budget) lo = mid;
            else hi = mid;
            __syncthreads();
        }
        thresh = lo;
    }

    __shared__ int32_t s_wp;
    __shared__ int32_t s_warp_cnt[8];
    __shared__ int32_t s_warp_off[8];
    const int lane = tid & (warpSize - 1);
    const int wid = tid / warpSize;
    const int nwarps = blockDim.x / warpSize; // 8 on wave32, 4 on wave64

    for (int g = tid; g < sink_groups; g += blockDim.x) {
        if (g < group_budget) out[g] = g;
    }
    const int local_cnt = complete_groups - local_start;
    for (int i = tid; i < local_cnt; i += blockDim.x) {
        int dst = sink_groups + i;
        if (dst < group_budget) out[dst] = local_start + i;
    }
    if (tid == 0) s_wp = q4_min(group_budget, reserved);
    __syncthreads();

    auto select_pass = [&](bool gt_mode) {
        if (s_wp >= group_budget) return;
        for (int chunk_hi = local_start - 1; chunk_hi >= sink_groups; chunk_hi -= 256) {
            int g = chunk_hi - tid;
            bool hit = (g >= sink_groups) && (gt_mode ? (row[g] > thresh) : (row[g] == thresh));
            uint64_t mask = __ballot(hit);
            uint64_t lower_mask = (lane == 0) ? 0ull : ((1ull << lane) - 1ull);
            int in_warp_off = __popcll(mask & lower_mask);
            if (lane == 0) s_warp_cnt[wid] = __popcll(mask);
            __syncthreads();
            if (tid == 0) {
                int sum = 0;
                for (int w = 0; w < nwarps; ++w) {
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
            if (tid == 0) s_wp = q4_min(group_budget, base_wp + s_warp_cnt[0]);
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

__global__ void qwen4_qsa_topk_groups_kernel(
    const float* __restrict__ scores,
    int32_t* __restrict__ selected_groups,
    int T, int start_pos, int num_groups_stride, int compress_ratio, int group_budget) {
    int t = blockIdx.x;
    int pos = start_pos + t;
    int complete_groups = (pos + 1) / compress_ratio;
    const float* row = scores + (size_t)t * num_groups_stride;
    int32_t* out = selected_groups + (size_t)t * group_budget;
    qwen4_qsa_topk_groups_impl(row, out, complete_groups, group_budget);
}

__global__ void qwen4_sparse_attn_kernel(
    const __hip_bfloat16* __restrict__ q,
    const __hip_bfloat16* __restrict__ gate,
    const __hip_bfloat16* __restrict__ k_cache,
    const __hip_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ selected_groups,
    __hip_bfloat16* __restrict__ out,
    int T, int start_pos, int Hq, int Hkv, int head_dim,
    int compress_ratio, int group_budget) {
    int t = blockIdx.x;
    int hq = blockIdx.y;
    int hkv = hq / (Hq / Hkv);
    int d = threadIdx.x;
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
    const __hip_bfloat16* q, const __hip_bfloat16* gate,
    const __hip_bfloat16* k_cache, const __hip_bfloat16* v_cache,
    const __hip_bfloat16* idx_q, const __hip_bfloat16* comp_k_cache,
    float* d_group_scores, int32_t* d_selected_groups,
    __hip_bfloat16* out,
    int T, int start_pos, int Hq, int Hkv, int head_dim,
    int idx_heads, int idx_dim, int compress_ratio, int budget,
    hipStream_t stream) {
    if (T <= 0) return;
    int max_pos = start_pos + T - 1;
    int group_budget = budget / compress_ratio;
    const int32_t* sel_ptr = nullptr;
    if (max_pos + 1 > budget) {
        int max_groups = (max_pos + 1) / compress_ratio;
        int threads = 128;
        hipLaunchKernelGGL(qwen4_qsa_score_groups_kernel, dim3((max_groups + threads - 1) / threads, T), dim3(threads), 0, stream,
                           idx_q, comp_k_cache, d_group_scores, T, start_pos, max_groups, idx_heads, idx_dim, compress_ratio);
        hipLaunchKernelGGL(qwen4_qsa_topk_groups_kernel, dim3(T), dim3(256), 0, stream,
                           d_group_scores, d_selected_groups, T, start_pos, max_groups, compress_ratio, group_budget);
        sel_ptr = d_selected_groups;
    }
    hipLaunchKernelGGL(qwen4_sparse_attn_kernel, dim3(T, Hq), dim3(head_dim), 0, stream,
                       q, gate, k_cache, v_cache, sel_ptr, out, T, start_pos, Hq, Hkv, head_dim, compress_ratio, group_budget);
}

// HIP-Graph-safe T=1 decode kernels reading pos from device pointer d_pos
__global__ void qwen4_attn_qk_prep_decode_dpos_kernel(
    const __hip_bfloat16* __restrict__ q_proj_out,
    const __hip_bfloat16* __restrict__ k_in,
    const __hip_bfloat16* __restrict__ v_in,
    const __hip_bfloat16* __restrict__ q_norm_w,
    const __hip_bfloat16* __restrict__ k_norm_w,
    __hip_bfloat16* __restrict__ q_out,
    __hip_bfloat16* __restrict__ gate_out,
    __hip_bfloat16* __restrict__ k_cache,
    __hip_bfloat16* __restrict__ v_cache,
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
    const __hip_bfloat16* q_proj_out, const __hip_bfloat16* k_in, const __hip_bfloat16* v_in,
    const __hip_bfloat16* q_norm_w, const __hip_bfloat16* k_norm_w,
    __hip_bfloat16* q_out, __hip_bfloat16* gate_out,
    __hip_bfloat16* k_cache, __hip_bfloat16* v_cache,
    const int32_t* d_pos, int Hq, int Hkv, int head_dim, int rotary_dim,
    float rope_theta, float eps, hipStream_t stream) {
    hipLaunchKernelGGL(qwen4_attn_qk_prep_decode_dpos_kernel, dim3(Hq + Hkv), dim3(head_dim), 0, stream,
                       q_proj_out, k_in, v_in, q_norm_w, k_norm_w, q_out, gate_out, k_cache, v_cache,
                       d_pos, Hq, Hkv, head_dim, rotary_dim, rope_theta, eps);
}

__global__ void qwen4_qsa_k_compress_decode_dpos_kernel(
    const __hip_bfloat16* __restrict__ idx_qk,
    const __hip_bfloat16* __restrict__ k_norm_w,
    __hip_bfloat16* __restrict__ k_tail,
    __hip_bfloat16* __restrict__ comp_k_cache,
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
    const __hip_bfloat16* idx_qk,
    const __hip_bfloat16* q_norm_w, const __hip_bfloat16* k_norm_w,
    __hip_bfloat16* idx_q_out, __hip_bfloat16* k_tail, __hip_bfloat16* comp_k_cache,
    const int32_t* d_pos, int n_heads, int head_dim, int rotary_dim,
    int compress_ratio, float rope_theta, float eps, hipStream_t stream) {
    (void)q_norm_w; (void)idx_q_out;
    hipLaunchKernelGGL(qwen4_qsa_k_compress_decode_dpos_kernel, dim3(1), dim3(head_dim), 0, stream,
                       idx_qk, k_norm_w, k_tail, comp_k_cache, d_pos, n_heads, head_dim, rotary_dim,
                       compress_ratio, rope_theta, eps);
}

__global__ void qwen4_dense_attn_decode_dpos_kernel(
    const __hip_bfloat16* __restrict__ q,
    const __hip_bfloat16* __restrict__ gate,
    const __hip_bfloat16* __restrict__ k_cache,
    const __hip_bfloat16* __restrict__ v_cache,
    __hip_bfloat16* __restrict__ out,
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
    const __hip_bfloat16* q, const __hip_bfloat16* gate,
    const __hip_bfloat16* k_cache, const __hip_bfloat16* v_cache,
    __hip_bfloat16* out, const int32_t* d_pos, int Hq, int Hkv, int head_dim,
    hipStream_t stream) {
    hipLaunchKernelGGL(qwen4_dense_attn_decode_dpos_kernel, dim3(Hq), dim3(head_dim), 0, stream,
                       q, gate, k_cache, v_cache, out, d_pos, Hq, Hkv, head_dim);
}

// General T>=1 HIP-Graph-safe kernels reading start_pos from d_pos
__global__ void qwen4_attn_qk_prep_dpos_kernel(
    const __hip_bfloat16* __restrict__ q_proj_out, const __hip_bfloat16* __restrict__ k_in,
    const __hip_bfloat16* __restrict__ v_in, const __hip_bfloat16* __restrict__ q_norm_w,
    const __hip_bfloat16* __restrict__ k_norm_w, __hip_bfloat16* __restrict__ q_out,
    __hip_bfloat16* __restrict__ gate_out, __hip_bfloat16* __restrict__ k_cache,
    __hip_bfloat16* __restrict__ v_cache, const int32_t* __restrict__ d_pos,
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
    const __hip_bfloat16* q_proj_out, const __hip_bfloat16* k_in, const __hip_bfloat16* v_in,
    const __hip_bfloat16* q_norm_w, const __hip_bfloat16* k_norm_w,
    __hip_bfloat16* q_out, __hip_bfloat16* gate_out,
    __hip_bfloat16* k_cache, __hip_bfloat16* v_cache,
    int T, const int32_t* d_pos, int Hq, int Hkv, int head_dim, int rotary_dim,
    float rope_theta, float eps, hipStream_t stream) {
    if (T <= 0) return;
    hipLaunchKernelGGL(qwen4_attn_qk_prep_dpos_kernel, dim3(T, Hq + Hkv), dim3(head_dim), 0, stream,
                       q_proj_out, k_in, v_in, q_norm_w, k_norm_w, q_out, gate_out, k_cache, v_cache,
                       d_pos, Hq, Hkv, head_dim, rotary_dim, rope_theta, eps);
}

__global__ void qwen4_qsa_k_compress_dpos_kernel(
    const __hip_bfloat16* __restrict__ idx_qk, const __hip_bfloat16* __restrict__ k_norm_w,
    __hip_bfloat16* __restrict__ k_tail, __hip_bfloat16* __restrict__ comp_k_cache,
    int T, const int32_t* __restrict__ d_pos, int n_heads, int head_dim, int rotary_dim,
    int compress_ratio, float rope_theta, float eps,
    __hip_bfloat16* __restrict__ snap_tail) {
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
            __hip_bfloat16* dst = snap_tail + (size_t)t * compress_ratio * head_dim;
            for (int r = 0; r < compress_ratio; ++r) dst[r * head_dim + d] = k_tail[r * head_dim + d];
        }
    }
}

void launch_qwen4_qsa_k_compress_dpos(
    const __hip_bfloat16* idx_qk, const __hip_bfloat16* k_norm_w,
    __hip_bfloat16* k_tail, __hip_bfloat16* comp_k_cache,
    int T, const int32_t* d_pos, int n_heads, int head_dim, int rotary_dim,
    int compress_ratio, float rope_theta, float eps, hipStream_t stream,
    __hip_bfloat16* snap_tail) {
    if (T <= 0) return;
    hipLaunchKernelGGL(qwen4_qsa_k_compress_dpos_kernel, dim3(1), dim3(head_dim), 0, stream,
                       idx_qk, k_norm_w, k_tail, comp_k_cache, T, d_pos, n_heads, head_dim, rotary_dim,
                       compress_ratio, rope_theta, eps, snap_tail);
}

__global__ void qwen4_dense_attn_dpos_kernel(
    const __hip_bfloat16* __restrict__ q, const __hip_bfloat16* __restrict__ gate,
    const __hip_bfloat16* __restrict__ k_cache, const __hip_bfloat16* __restrict__ v_cache,
    __hip_bfloat16* __restrict__ out, const int32_t* __restrict__ d_pos,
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
    const __hip_bfloat16* q, const __hip_bfloat16* gate,
    const __hip_bfloat16* k_cache, const __hip_bfloat16* v_cache,
    __hip_bfloat16* out, int T, const int32_t* d_pos, int Hq, int Hkv, int head_dim,
    hipStream_t stream) {
    if (T <= 0) return;
    hipLaunchKernelGGL(qwen4_dense_attn_dpos_kernel, dim3(T, Hq), dim3(head_dim), 0, stream,
                       q, gate, k_cache, v_cache, out, d_pos, Hq, Hkv, head_dim);
}

__global__ void qwen4_qsa_q_prep_dpos_kernel(
    const __hip_bfloat16* __restrict__ idx_qk,
    const __hip_bfloat16* __restrict__ q_norm_w,
    __hip_bfloat16* __restrict__ idx_q_out,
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

    size_t in_base = (size_t)t * (n_heads + 1) * head_dim + (size_t)h * head_dim;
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
    const __hip_bfloat16* idx_qk,
    const __hip_bfloat16* q_norm_w, const __hip_bfloat16* k_norm_w,
    __hip_bfloat16* idx_q_out, __hip_bfloat16* k_tail, __hip_bfloat16* comp_k_cache,
    int T, const int32_t* d_pos, int n_heads, int head_dim, int rotary_dim,
    int compress_ratio, int budget, float rope_theta, float eps, hipStream_t stream,
    __hip_bfloat16* snap_tail) {
    if (T <= 0) return;
    hipLaunchKernelGGL(qwen4_qsa_q_prep_dpos_kernel, dim3(T, n_heads), dim3(head_dim), 0, stream,
                       idx_qk, q_norm_w, idx_q_out, T, d_pos, n_heads, head_dim, rotary_dim, budget, rope_theta, eps);
    hipLaunchKernelGGL(qwen4_qsa_k_compress_dpos_kernel, dim3(1), dim3(head_dim), 0, stream,
                       idx_qk, k_norm_w, k_tail, comp_k_cache, T, d_pos, n_heads, head_dim, rotary_dim,
                       compress_ratio, rope_theta, eps, snap_tail);
}

__global__ void qwen4_qsa_score_groups_dpos_kernel(
    const __hip_bfloat16* __restrict__ idx_q,
    const __hip_bfloat16* __restrict__ comp_k_cache,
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
                float2 q0 = q4_bf16x2_u32_to_f32x2(qv.x); float2 k0 = q4_bf16x2_u32_to_f32x2(kv.x);
                float2 q1 = q4_bf16x2_u32_to_f32x2(qv.y); float2 k1 = q4_bf16x2_u32_to_f32x2(kv.y);
                float2 q2 = q4_bf16x2_u32_to_f32x2(qv.z); float2 k2 = q4_bf16x2_u32_to_f32x2(kv.z);
                float2 q3 = q4_bf16x2_u32_to_f32x2(qv.w); float2 k3 = q4_bf16x2_u32_to_f32x2(kv.w);
                dot += q0.x * k0.x + q0.y * k0.y + q1.x * k1.x + q1.y * k1.y
                     + q2.x * k2.x + q2.y * k2.y + q3.x * k3.x + q3.y * k3.y;
            }
            if (dot > 0.0f) total += dot;
        }
        scores[(size_t)t * max_groups_stride + g] = total * inv_sqrt;
    }
}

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
    const float* row = scores + (size_t)t * max_groups_stride;
    int32_t* out = selected_groups + (size_t)t * group_budget;
    qwen4_qsa_topk_groups_impl(row, out, complete_groups, group_budget);
}

__global__ void qwen4_sparse_attn_dpos_kernel(
    const __hip_bfloat16* __restrict__ q,
    const __hip_bfloat16* __restrict__ gate,
    const __hip_bfloat16* __restrict__ k_cache,
    const __hip_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ selected_groups,
    __hip_bfloat16* __restrict__ out,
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

void launch_qwen4_sparse_attn_dpos(
    const __hip_bfloat16* q, const __hip_bfloat16* gate,
    const __hip_bfloat16* k_cache, const __hip_bfloat16* v_cache,
    const __hip_bfloat16* idx_q, const __hip_bfloat16* comp_k_cache,
    float* d_group_scores, int32_t* d_selected_groups,
    __hip_bfloat16* out,
    int T, const int32_t* d_pos, int max_groups_stride, int Hq, int Hkv, int head_dim,
    int idx_heads, int idx_dim, int compress_ratio, int budget,
    hipStream_t stream) {
    if (T <= 0) return;
    int group_budget = budget / compress_ratio;
    hipLaunchKernelGGL(qwen4_qsa_score_groups_dpos_kernel, dim3(64, T), dim3(128), 0, stream,
                       idx_q, comp_k_cache, d_group_scores, T, d_pos, max_groups_stride,
                       idx_heads, idx_dim, compress_ratio, budget);
    hipLaunchKernelGGL(qwen4_qsa_topk_groups_dpos_kernel, dim3(T), dim3(256), 0, stream,
                       d_group_scores, d_selected_groups, T, d_pos, max_groups_stride,
                       compress_ratio, group_budget, budget);
    hipLaunchKernelGGL(qwen4_sparse_attn_dpos_kernel, dim3(T, Hq), dim3(head_dim), 0, stream,
                       q, gate, k_cache, v_cache, d_selected_groups, out, d_pos,
                       Hq, Hkv, head_dim, compress_ratio, group_budget, budget);
}

// ---------------------------------------------------------------------------
// 6. MoE Router (E=256, top-8, softmax + norm_topk_prob)
// ---------------------------------------------------------------------------
__global__ void qwen4_moe_router_kernel(
    const __hip_bfloat16* __restrict__ logits,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    int E, int K, bool norm_topk_prob) {
    int t = blockIdx.x;
    int tid = threadIdx.x; // 256 threads
    __shared__ float s_prob[256];
    __shared__ float smem[32];

    float val = (tid < E) ? __bfloat162float(logits[(size_t)t * E + tid]) : -FLT_MAX;
    s_prob[tid] = val;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s && s_prob[tid + s] > s_prob[tid]) s_prob[tid] = s_prob[tid + s];
        __syncthreads();
    }
    float max_v = s_prob[0];
    float ex = (tid < E) ? expf(val - max_v) : 0.0f;
    float sum_ex = q4_block_sum(ex, smem);
    s_prob[tid] = (sum_ex > 0.0f) ? (ex / sum_ex) : 0.0f;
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
            topk_ids[(size_t)t * K + k] = best_i;
            topk_weights[(size_t)t * K + k] = best_v;
            wsum += best_v;
            s_prob[best_i] = -2.0f;
        }
        if (norm_topk_prob && wsum > 0.0f) {
            for (int k = 0; k < K; ++k) topk_weights[(size_t)t * K + k] /= wsum;
        }
    }
}

void launch_qwen4_moe_router(
    const __hip_bfloat16* logits, int32_t* topk_ids, float* topk_weights,
    int T, int E, int K, bool norm_topk_prob, hipStream_t stream) {
    if (T <= 0) return;
    hipLaunchKernelGGL(qwen4_moe_router_kernel, dim3(T), dim3(256), 0, stream,
                       logits, topk_ids, topk_weights, E, K, norm_topk_prob);
}

// ---------------------------------------------------------------------------
// 7. ModelOpt NVFP4 MoE (group_size=16, wave32/wave64-portable 32-lane sub-warps)
// ---------------------------------------------------------------------------
__global__ void qwen4_moe_nvfp4_gate_up_kernel(
    const __hip_bfloat16* __restrict__ x,
    const int32_t* __restrict__ topk_ids,
    const uint8_t* __restrict__ w_gate, const uint8_t* __restrict__ w_gate_sc, const float* __restrict__ w_gate_gs,
    const uint8_t* __restrict__ w_up,   const uint8_t* __restrict__ w_up_sc,   const float* __restrict__ w_up_gs,
    __hip_bfloat16* __restrict__ act_buf,
    int D, int inter, int K, int e_start, int e_count) {
    int tk = blockIdx.x;
    int t = tk / K;
    int e = topk_ids[tk] - e_start;
    if (e < 0 || e >= e_count) return;
    int sub_wid = threadIdx.x >> 5;
    int sub_lane = threadIdx.x & 31;
    int row = blockIdx.y * 4 + sub_wid;
    if (row >= inter) return;

    const __hip_bfloat16* x_row = x + (size_t)t * D;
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
    for (int g = sub_lane; g < num_groups; g += 32) {
        float sg = q4_fp8_e4m3_to_f32(wg_sc[g]);
        float su = q4_fp8_e4m3_to_f32(wu_sc[g]);
        uint2 bg2 = wg2[g];
        uint2 bu2 = wu2[g];
        uint4 xv0 = x4[g * 2];
        uint4 xv1 = x4[g * 2 + 1];

        uint32_t xw0[4] = { xv0.x, xv0.y, xv0.z, xv0.w };
        uint32_t xw1[4] = { xv1.x, xv1.y, xv1.z, xv1.w };

        float lg = 0.0f, lu = 0.0f;
        uint32_t gword = bg2.x, uword = bu2.x;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            float2 xf = q4_bf16x2_u32_to_f32x2(xw0[b]);
            lg += xf.x * q4_e2m1_to_f32(gword & 0xFu) + xf.y * q4_e2m1_to_f32((gword >> 4) & 0xFu);
            lu += xf.x * q4_e2m1_to_f32(uword & 0xFu) + xf.y * q4_e2m1_to_f32((uword >> 4) & 0xFu);
            gword >>= 8;
            uword >>= 8;
        }
        gword = bg2.y; uword = bu2.y;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            float2 xf = q4_bf16x2_u32_to_f32x2(xw1[b]);
            lg += xf.x * q4_e2m1_to_f32(gword & 0xFu) + xf.y * q4_e2m1_to_f32((gword >> 4) & 0xFu);
            lu += xf.x * q4_e2m1_to_f32(uword & 0xFu) + xf.y * q4_e2m1_to_f32((uword >> 4) & 0xFu);
            gword >>= 8;
            uword >>= 8;
        }
        acc_g += lg * sg;
        acc_u += lu * su;
    }
    acc_g = q4_subwarp32_sum(acc_g) * w_gate_gs[e];
    acc_u = q4_subwarp32_sum(acc_u) * w_up_gs[e];
    if (sub_lane == 0) {
        act_buf[(size_t)tk * inter + row] = __float2bfloat16(q4_silu(acc_g) * acc_u);
    }
}

__global__ void qwen4_moe_nvfp4_down_kernel(
    const __hip_bfloat16* __restrict__ act_buf,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    const uint8_t* __restrict__ w_down, const uint8_t* __restrict__ w_down_sc, const float* __restrict__ w_down_gs,
    __hip_bfloat16* __restrict__ out,
    int D, int inter, int K, int e_start, int e_count) {
    int t = blockIdx.x;
    int sub_wid = threadIdx.x >> 5;
    int sub_lane = threadIdx.x & 31;
    int d = blockIdx.y * 4 + sub_wid;
    if (d >= D) return;

    size_t w_stride_row = (size_t)inter / 2;
    size_t sc_stride_row = (size_t)inter / 16;
    int num_groups = inter / 16;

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
        for (int g = sub_lane; g < num_groups; g += 32) {
            float sd = q4_fp8_e4m3_to_f32(wd_sc[g]);
            uint2 bd2 = wd2[g];
            uint4 av0 = a4[g * 2];
            uint4 av1 = a4[g * 2 + 1];
            uint32_t aw0[4] = { av0.x, av0.y, av0.z, av0.w };
            uint32_t aw1[4] = { av1.x, av1.y, av1.z, av1.w };

            float ld = 0.0f;
            uint32_t dword = bd2.x;
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                float2 af = q4_bf16x2_u32_to_f32x2(aw0[b]);
                ld += af.x * q4_e2m1_to_f32(dword & 0xFu) + af.y * q4_e2m1_to_f32((dword >> 4) & 0xFu);
                dword >>= 8;
            }
            dword = bd2.y;
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                float2 af = q4_bf16x2_u32_to_f32x2(aw1[b]);
                ld += af.x * q4_e2m1_to_f32(dword & 0xFu) + af.y * q4_e2m1_to_f32((dword >> 4) & 0xFu);
                dword >>= 8;
            }
            acc += ld * sd;
        }
        acc = q4_subwarp32_sum(acc) * w_down_gs[e];
        total += acc * rw;
    }
    if (sub_lane == 0) {
        out[(size_t)t * D + d] = __float2bfloat16(total);
    }
}

void launch_qwen4_moe_nvfp4(
    const __hip_bfloat16* x,
    const int32_t* topk_ids, const float* topk_weights,
    const uint8_t* w_gate, const uint8_t* w_gate_sc, const float* w_gate_gs,
    const uint8_t* w_up,   const uint8_t* w_up_sc,   const float* w_up_gs,
    const uint8_t* w_down, const uint8_t* w_down_sc, const float* w_down_gs,
    __hip_bfloat16* act_buf, __hip_bfloat16* out,
    int T, int D, int inter, int K, hipStream_t stream,
    int e_start, int e_count) {
    if (T <= 0) return;
    hipLaunchKernelGGL(qwen4_moe_nvfp4_gate_up_kernel, dim3(T * K, (inter + 3) / 4), dim3(128), 0, stream,
                       x, topk_ids, w_gate, w_gate_sc, w_gate_gs, w_up, w_up_sc, w_up_gs,
                       act_buf, D, inter, K, e_start, e_count);
    hipLaunchKernelGGL(qwen4_moe_nvfp4_down_kernel, dim3(T, (D + 3) / 4), dim3(128), 0, stream,
                       act_buf, topk_ids, topk_weights, w_down, w_down_sc, w_down_gs,
                       out, D, inter, K, e_start, e_count);
}

// ---------------------------------------------------------------------------
// 7b. Grouped Register-Tiled NVFP4 MoE for Prefill (portable across CDNA & RDNA)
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
    const __hip_bfloat16* __restrict__ x, const int32_t* __restrict__ sorted_tk,
    const int32_t* __restrict__ offsets, int e_count,
    __hip_bfloat16* __restrict__ x_sorted, int D, int K) {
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

__global__ void qwen4_moe_nvfp4_gate_up_grouped_kernel(
    const __hip_bfloat16* __restrict__ x_sorted,
    const int32_t* __restrict__ offsets,
    const uint8_t* __restrict__ w_gate, const uint8_t* __restrict__ w_gate_sc, const float* __restrict__ w_gate_gs,
    const uint8_t* __restrict__ w_up,   const uint8_t* __restrict__ w_up_sc,   const float* __restrict__ w_up_gs,
    __hip_bfloat16* __restrict__ act_sorted,
    int D, int inter) {
    int e = blockIdx.x;
    int start = offsets[e];
    int cnt = offsets[e + 1] - start;
    if (cnt <= 0) return;

    int sub_wid = threadIdx.x >> 5;
    int sub_lane = threadIdx.x & 31;
    int row = blockIdx.y * 4 + sub_wid;
    if (row >= inter) return;

    size_t w_stride_row = (size_t)D / 2;
    size_t sc_stride_row = (size_t)D / 16;
    size_t e_w_off = ((size_t)e * inter + row) * w_stride_row;
    size_t e_sc_off = ((size_t)e * inter + row) * sc_stride_row;
    const uint2* wg2 = reinterpret_cast<const uint2*>(w_gate + e_w_off);
    const uint8_t* wg_sc = w_gate_sc + e_sc_off;
    const uint2* wu2 = reinterpret_cast<const uint2*>(w_up + e_w_off);
    const uint8_t* wu_sc = w_up_sc + e_sc_off;
    float gs_g = w_gate_gs[e];
    float gs_u = w_up_gs[e];
    int num_groups = D / 16;

    for (int m0 = 0; m0 < cnt; m0 += 8) {
        int m_valid = q4_min(8, cnt - m0);
        float acc_g[8] = {};
        float acc_u[8] = {};
        for (int g = sub_lane; g < num_groups; g += 32) {
            float sg = q4_fp8_e4m3_to_f32(wg_sc[g]);
            float su = q4_fp8_e4m3_to_f32(wu_sc[g]);
            uint2 bg2 = wg2[g];
            uint2 bu2 = wu2[g];
            float gw[16], uw[16];
            uint32_t gword = bg2.x, uword = bu2.x;
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                gw[b * 2]     = q4_e2m1_to_f32(gword & 0xFu) * sg;
                gw[b * 2 + 1] = q4_e2m1_to_f32((gword >> 4) & 0xFu) * sg;
                uw[b * 2]     = q4_e2m1_to_f32(uword & 0xFu) * su;
                uw[b * 2 + 1] = q4_e2m1_to_f32((uword >> 4) & 0xFu) * su;
                gword >>= 8;
                uword >>= 8;
            }
            gword = bg2.y; uword = bu2.y;
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                gw[8 + b * 2]     = q4_e2m1_to_f32(gword & 0xFu) * sg;
                gw[8 + b * 2 + 1] = q4_e2m1_to_f32((gword >> 4) & 0xFu) * sg;
                uw[8 + b * 2]     = q4_e2m1_to_f32(uword & 0xFu) * su;
                uw[8 + b * 2 + 1] = q4_e2m1_to_f32((uword >> 4) & 0xFu) * su;
                gword >>= 8;
                uword >>= 8;
            }

            for (int m = 0; m < m_valid; ++m) {
                const uint4* x4 = reinterpret_cast<const uint4*>(x_sorted + (size_t)(start + m0 + m) * D);
                uint4 xv0 = x4[g * 2];
                uint4 xv1 = x4[g * 2 + 1];
                uint32_t xw0[4] = { xv0.x, xv0.y, xv0.z, xv0.w };
                uint32_t xw1[4] = { xv1.x, xv1.y, xv1.z, xv1.w };
                float lg = 0.0f, lu = 0.0f;
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    float2 xf = q4_bf16x2_u32_to_f32x2(xw0[b]);
                    lg += xf.x * gw[b * 2] + xf.y * gw[b * 2 + 1];
                    lu += xf.x * uw[b * 2] + xf.y * uw[b * 2 + 1];
                }
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    float2 xf = q4_bf16x2_u32_to_f32x2(xw1[b]);
                    lg += xf.x * gw[8 + b * 2] + xf.y * gw[8 + b * 2 + 1];
                    lu += xf.x * uw[8 + b * 2] + xf.y * uw[8 + b * 2 + 1];
                }
                acc_g[m] += lg;
                acc_u[m] += lu;
            }
        }
        for (int m = 0; m < m_valid; ++m) {
            float ag = q4_subwarp32_sum(acc_g[m]) * gs_g;
            float au = q4_subwarp32_sum(acc_u[m]) * gs_u;
            if (sub_lane == 0) {
                act_sorted[(size_t)(start + m0 + m) * inter + row] = __float2bfloat16(q4_silu(ag) * au);
            }
        }
    }
}

__global__ void qwen4_moe_nvfp4_down_grouped_kernel(
    const __hip_bfloat16* __restrict__ act_sorted,
    const int32_t* __restrict__ offsets,
    const uint8_t* __restrict__ w_down, const uint8_t* __restrict__ w_down_sc, const float* __restrict__ w_down_gs,
    __hip_bfloat16* __restrict__ down_sorted,
    int D, int inter) {
    int e = blockIdx.x;
    int start = offsets[e];
    int cnt = offsets[e + 1] - start;
    if (cnt <= 0) return;

    int sub_wid = threadIdx.x >> 5;
    int sub_lane = threadIdx.x & 31;
    int d = blockIdx.y * 4 + sub_wid;
    if (d >= D) return;

    size_t w_stride_row = (size_t)inter / 2;
    size_t sc_stride_row = (size_t)inter / 16;
    size_t e_w_off = ((size_t)e * D + d) * w_stride_row;
    size_t e_sc_off = ((size_t)e * D + d) * sc_stride_row;
    const uint2* wd2 = reinterpret_cast<const uint2*>(w_down + e_w_off);
    const uint8_t* wd_sc = w_down_sc + e_sc_off;
    float gs_d = w_down_gs[e];
    int num_groups = inter / 16;

    for (int m0 = 0; m0 < cnt; m0 += 8) {
        int m_valid = q4_min(8, cnt - m0);
        float acc[8] = {};
        for (int g = sub_lane; g < num_groups; g += 32) {
            float sd = q4_fp8_e4m3_to_f32(wd_sc[g]);
            uint2 bd2 = wd2[g];
            float dw[16];
            uint32_t dword = bd2.x;
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                dw[b * 2]     = q4_e2m1_to_f32(dword & 0xFu) * sd;
                dw[b * 2 + 1] = q4_e2m1_to_f32((dword >> 4) & 0xFu) * sd;
                dword >>= 8;
            }
            dword = bd2.y;
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                dw[8 + b * 2]     = q4_e2m1_to_f32(dword & 0xFu) * sd;
                dw[8 + b * 2 + 1] = q4_e2m1_to_f32((dword >> 4) & 0xFu) * sd;
                dword >>= 8;
            }

            for (int m = 0; m < m_valid; ++m) {
                const uint4* a4 = reinterpret_cast<const uint4*>(act_sorted + (size_t)(start + m0 + m) * inter);
                uint4 av0 = a4[g * 2];
                uint4 av1 = a4[g * 2 + 1];
                uint32_t aw0[4] = { av0.x, av0.y, av0.z, av0.w };
                uint32_t aw1[4] = { av1.x, av1.y, av1.z, av1.w };
                float ld = 0.0f;
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    float2 af = q4_bf16x2_u32_to_f32x2(aw0[b]);
                    ld += af.x * dw[b * 2] + af.y * dw[b * 2 + 1];
                }
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    float2 af = q4_bf16x2_u32_to_f32x2(aw1[b]);
                    ld += af.x * dw[8 + b * 2] + af.y * dw[8 + b * 2 + 1];
                }
                acc[m] += ld;
            }
        }
        for (int m = 0; m < m_valid; ++m) {
            float val = q4_subwarp32_sum(acc[m]) * gs_d;
            if (sub_lane == 0) {
                down_sorted[(size_t)(start + m0 + m) * D + d] = __float2bfloat16(val);
            }
        }
    }
}

__global__ void qwen4_moe_scatter_add_kernel(
    const __hip_bfloat16* __restrict__ down_sorted,
    const int32_t* __restrict__ tk_to_sorted,
    const float* __restrict__ topk_weights,
    __hip_bfloat16* __restrict__ out,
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
    const __hip_bfloat16* x,
    const int32_t* topk_ids, const float* topk_weights,
    const uint8_t* w_gate, const uint8_t* w_gate_sc, const float* w_gate_gs,
    const uint8_t* w_up,   const uint8_t* w_up_sc,   const float* w_up_gs,
    const uint8_t* w_down, const uint8_t* w_down_sc, const float* w_down_gs,
    int32_t* d_exp_counts, int32_t* d_exp_offsets, int32_t* d_exp_cursors,
    int32_t* d_sorted_tk, int32_t* d_tk_to_sorted,
    __hip_bfloat16* d_x_sorted, __hip_bfloat16* act_buf, __hip_bfloat16* d_down_sorted,
    __hip_bfloat16* out, int T, int E, int D, int inter, int K, hipStream_t stream,
    int e_start, int e_count) {
    if (T <= 0) return;
    if (e_count < 0) e_count = E;
    int TK = T * K;
    (void)hipMemsetAsync(d_exp_counts, 0, sizeof(int32_t) * e_count, stream);
    hipLaunchKernelGGL(qwen4_moe_count_experts_kernel, dim3((TK + 255) / 256), dim3(256), 0, stream,
                       topk_ids, TK, e_start, e_count, d_exp_counts);
    hipLaunchKernelGGL(qwen4_moe_prefix_sum_kernel, dim3(1), dim3(1), 0, stream,
                       d_exp_counts, d_exp_offsets, d_exp_cursors, e_count);
    hipLaunchKernelGGL(qwen4_moe_scatter_route_kernel, dim3((TK + 255) / 256), dim3(256), 0, stream,
                       topk_ids, TK, e_start, e_count, d_exp_cursors, d_sorted_tk, d_tk_to_sorted);
    hipLaunchKernelGGL(qwen4_moe_gather_x_kernel, dim3(TK), dim3(256), 0, stream,
                       x, d_sorted_tk, d_exp_offsets, e_count, d_x_sorted, D, K);

    hipLaunchKernelGGL(qwen4_moe_nvfp4_gate_up_grouped_kernel, dim3(e_count, (inter + 3) / 4), dim3(128), 0, stream,
                       d_x_sorted, d_exp_offsets,
                       w_gate, w_gate_sc, w_gate_gs, w_up, w_up_sc, w_up_gs,
                       act_buf, D, inter);

    hipLaunchKernelGGL(qwen4_moe_nvfp4_down_grouped_kernel, dim3(e_count, (D + 3) / 4), dim3(128), 0, stream,
                       act_buf, d_exp_offsets, w_down, w_down_sc, w_down_gs, d_down_sorted, D, inter);

    hipLaunchKernelGGL(qwen4_moe_scatter_add_kernel, dim3(T, (D + 255) / 256), dim3(256), 0, stream,
                       d_down_sorted, d_tk_to_sorted, topk_weights, out, T, D, K);
}

// ---------------------------------------------------------------------------
// 8. Shared Expert, Embed, BF16 GEMV, Argmax
// ---------------------------------------------------------------------------
__global__ void qwen4_swiglu_kernel(
    const __hip_bfloat16* __restrict__ gate, const __hip_bfloat16* __restrict__ up,
    __hip_bfloat16* __restrict__ out, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        out[idx] = __float2bfloat16(q4_silu(__bfloat162float(gate[idx])) * __bfloat162float(up[idx]));
    }
}

void launch_qwen4_swiglu(
    const __hip_bfloat16* gate, const __hip_bfloat16* up, __hip_bfloat16* out,
    int n, hipStream_t stream) {
    if (n <= 0) return;
    int threads = 256;
    hipLaunchKernelGGL(qwen4_swiglu_kernel, dim3((n + threads - 1) / threads), dim3(threads), 0, stream, gate, up, out, n);
}

__global__ void qwen4_add_gated_shared_kernel(
    __hip_bfloat16* __restrict__ moe_out,
    const __hip_bfloat16* __restrict__ shared_out,
    const __hip_bfloat16* __restrict__ shared_gate_logit,
    int T, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * D) return;
    int t = idx / D;
    float g = q4_sigmoid(__bfloat162float(shared_gate_logit[t]));
    float v = __bfloat162float(moe_out[idx]) + g * __bfloat162float(shared_out[idx]);
    moe_out[idx] = __float2bfloat16(v);
}

void launch_qwen4_add_gated_shared(
    __hip_bfloat16* moe_out, const __hip_bfloat16* shared_out,
    const __hip_bfloat16* shared_gate_logit, int T, int D, hipStream_t stream) {
    int n = T * D;
    if (n <= 0) return;
    int threads = 256;
    hipLaunchKernelGGL(qwen4_add_gated_shared_kernel, dim3((n + threads - 1) / threads), dim3(threads), 0, stream,
                       moe_out, shared_out, shared_gate_logit, T, D);
}

__global__ void qwen4_embed_kernel(
    const __hip_bfloat16* __restrict__ embed_w, const int32_t* __restrict__ d_tokens,
    __hip_bfloat16* __restrict__ out, int T, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * D) return;
    int t = idx / D;
    int d = idx % D;
    int tok = d_tokens[t];
    out[idx] = embed_w[(size_t)tok * D + d];
}

void launch_qwen4_embed(
    const __hip_bfloat16* embed_w, const int32_t* d_tokens, __hip_bfloat16* out,
    int T, int D, hipStream_t stream) {
    int n = T * D;
    if (n <= 0) return;
    int threads = 256;
    hipLaunchKernelGGL(qwen4_embed_kernel, dim3((n + threads - 1) / threads), dim3(threads), 0, stream,
                       embed_w, d_tokens, out, T, D);
}

__global__ void qwen4_bf16_gemv_kernel(
    const __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ w,
    __hip_bfloat16* __restrict__ out,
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
        float2 x0 = q4_bf16x2_u32_to_f32x2(xv.x); float2 w0 = q4_bf16x2_u32_to_f32x2(wv.x);
        float2 x1 = q4_bf16x2_u32_to_f32x2(xv.y); float2 w1 = q4_bf16x2_u32_to_f32x2(wv.y);
        float2 x2 = q4_bf16x2_u32_to_f32x2(xv.z); float2 w2 = q4_bf16x2_u32_to_f32x2(wv.z);
        float2 x3 = q4_bf16x2_u32_to_f32x2(xv.w); float2 w3 = q4_bf16x2_u32_to_f32x2(wv.w);
        acc += x0.x * w0.x + x0.y * w0.y + x1.x * w1.x + x1.y * w1.y
             + x2.x * w2.x + x2.y * w2.y + x3.x * w3.x + x3.y * w3.y;
    }
    __shared__ float smem[32];
    acc = q4_block_sum(acc, smem);
    if (threadIdx.x == 0) out[row] = __float2bfloat16(acc);
}

void launch_qwen4_bf16_gemv(
    const __hip_bfloat16* x, const __hip_bfloat16* w, __hip_bfloat16* out,
    int N, int K, hipStream_t stream) {
    if (N <= 0 || K <= 0) return;
    int threads = (K >= 2048) ? 256 : 128;
    hipLaunchKernelGGL(qwen4_bf16_gemv_kernel, dim3(N), dim3(threads), 0, stream, x, w, out, N, K);
}

__global__ void qwen4_argmax_batch_kernel(
    const __hip_bfloat16* __restrict__ logits, int V, int32_t* __restrict__ d_out_ids) {
    int b = blockIdx.x;
    const __hip_bfloat16* row = logits + (size_t)b * V;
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
    const __hip_bfloat16* logits, int B, int V, int32_t* d_out_ids, hipStream_t stream) {
    if (B <= 0 || V <= 0) return;
    hipLaunchKernelGGL(qwen4_argmax_batch_kernel, dim3(B), dim3(256), 0, stream, logits, V, d_out_ids);
}

void launch_qwen4_argmax(
    const __hip_bfloat16* logits, int V, int32_t* d_out_id, hipStream_t stream) {
    launch_qwen4_argmax_batch(logits, 1, V, d_out_id, stream);
}

// ---------------------------------------------------------------------------
// 9. Batched multi-slot kernels (B concurrent slots, L tokens/slot, T = B * L)
// ---------------------------------------------------------------------------
__global__ void qwen4_causal_conv1d_silu_batch_kernel(
    const __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ w,
    __hip_bfloat16* const* __restrict__ d_states,
    __hip_bfloat16* __restrict__ out,
    int L, int C, int ksize,
    __hip_bfloat16* const* __restrict__ d_snap_states) {
    int b = blockIdx.y;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    int S = ksize - 1;
    __hip_bfloat16* conv_state = d_states[b];
    __hip_bfloat16* snap_state = d_snap_states ? d_snap_states[b] : nullptr;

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
    const __hip_bfloat16* x, const __hip_bfloat16* w,
    __hip_bfloat16* const* d_states, __hip_bfloat16* out,
    int B, int L, int C, int ksize, hipStream_t stream,
    __hip_bfloat16* const* d_snap_states) {
    if (B <= 0 || L <= 0 || C <= 0) return;
    hipLaunchKernelGGL(qwen4_causal_conv1d_silu_batch_kernel, dim3((C + 255) / 256, B), dim3(256), 0, stream,
                       x, w, d_states, out, L, C, ksize, d_snap_states);
}

__global__ void qwen4_gated_delta_rule_batch_kernel(
    const __hip_bfloat16* __restrict__ qkv_conv,
    const __hip_bfloat16* __restrict__ a_in,
    const __hip_bfloat16* __restrict__ b_in,
    const __hip_bfloat16* __restrict__ A_log,
    const __hip_bfloat16* __restrict__ dt_bias,
    float* const* __restrict__ d_states,
    __hip_bfloat16* __restrict__ out,
    int L, int num_k_heads, int num_v_heads, int head_dim,
    float* const* __restrict__ d_snap_states) {
    int hv = blockIdx.x;
    int col_blk = blockIdx.y; // 0..3
    int b = blockIdx.z;
    int hk = hv / (num_v_heads / num_k_heads);
    int tid = threadIdx.x;    // 0..127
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
        const __hip_bfloat16* row = qkv_conv + (size_t)gt * qkv_stride;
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
        kv_mem += __shfl_xor(kv_mem, 1);
        kv_mem += __shfl_xor(kv_mem, 2);

        float delta = (v_val - kv_mem) * beta;
        float o_j = 0.0f;
        #pragma unroll 4
        for (int r = 0; r < 32; ++r) {
            float s_ij = s_reg[r] + s_k[i_base + r] * delta;
            s_reg[r] = s_ij;
            o_j += s_ij * s_q[i_base + r];
        }
        o_j += __shfl_xor(o_j, 1);
        o_j += __shfl_xor(o_j, 2);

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
    const __hip_bfloat16* qkv_conv, const __hip_bfloat16* a, const __hip_bfloat16* b,
    const __hip_bfloat16* A_log, const __hip_bfloat16* dt_bias,
    float* const* d_states, __hip_bfloat16* out,
    int B, int L, int num_k_heads, int num_v_heads, int head_dim, hipStream_t stream,
    float* const* d_snap_states) {
    if (B <= 0 || L <= 0 || num_v_heads <= 0) return;
    hipLaunchKernelGGL(qwen4_gated_delta_rule_batch_kernel, dim3(num_v_heads, 4, B), dim3(128), 0, stream,
                       qkv_conv, a, b, A_log, dt_bias, d_states, out, L, num_k_heads, num_v_heads, head_dim, d_snap_states);
}

__global__ void qwen4_attn_qk_prep_batch_kernel(
    const __hip_bfloat16* __restrict__ q_proj_out, const __hip_bfloat16* __restrict__ k_in,
    const __hip_bfloat16* __restrict__ v_in, const __hip_bfloat16* __restrict__ q_norm_w,
    const __hip_bfloat16* __restrict__ k_norm_w, __hip_bfloat16* __restrict__ q_out,
    __hip_bfloat16* __restrict__ gate_out,
    __hip_bfloat16* const* __restrict__ d_k_caches, __hip_bfloat16* const* __restrict__ d_v_caches,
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
        __hip_bfloat16* k_cache = d_k_caches[b];
        __hip_bfloat16* v_cache = d_v_caches[b];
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
    const __hip_bfloat16* q_proj_out, const __hip_bfloat16* k_in, const __hip_bfloat16* v_in,
    const __hip_bfloat16* q_norm_w, const __hip_bfloat16* k_norm_w,
    __hip_bfloat16* q_out, __hip_bfloat16* gate_out,
    __hip_bfloat16* const* d_k_caches, __hip_bfloat16* const* d_v_caches,
    int B, int L, const int32_t* d_positions,
    int Hq, int Hkv, int head_dim, int rotary_dim, float rope_theta, float eps,
    hipStream_t stream) {
    if (B <= 0 || L <= 0) return;
    hipLaunchKernelGGL(qwen4_attn_qk_prep_batch_kernel, dim3(B * L, Hq + Hkv), dim3(head_dim), 0, stream,
                       q_proj_out, k_in, v_in, q_norm_w, k_norm_w, q_out, gate_out, d_k_caches, d_v_caches,
                       L, d_positions, Hq, Hkv, head_dim, rotary_dim, rope_theta, eps);
}

__global__ void qwen4_qsa_k_compress_batch_kernel(
    const __hip_bfloat16* __restrict__ idx_qk, const __hip_bfloat16* __restrict__ k_norm_w,
    __hip_bfloat16* const* __restrict__ d_k_tails, __hip_bfloat16* const* __restrict__ d_comp_ks,
    int L, const int32_t* __restrict__ d_positions,
    int n_heads, int head_dim, int rotary_dim, int compress_ratio, float rope_theta, float eps,
    __hip_bfloat16* const* __restrict__ d_snap_tails) {
    int b = blockIdx.x;
    int d = threadIdx.x;
    int start_pos = d_positions[b];
    __hip_bfloat16* k_tail = d_k_tails[b];
    __hip_bfloat16* comp_k_cache = d_comp_ks[b];
    __hip_bfloat16* snap_tail = d_snap_tails ? d_snap_tails[b] : nullptr;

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
            __hip_bfloat16* dst = snap_tail + (size_t)t * compress_ratio * head_dim;
            for (int r = 0; r < compress_ratio; ++r) dst[r * head_dim + d] = k_tail[r * head_dim + d];
        }
    }
}

void launch_qwen4_qsa_k_compress_batch(
    const __hip_bfloat16* idx_qk, const __hip_bfloat16* k_norm_w,
    __hip_bfloat16* const* d_k_tails, __hip_bfloat16* const* d_comp_ks,
    int B, int L, const int32_t* d_positions,
    int n_heads, int head_dim, int rotary_dim, int compress_ratio,
    float rope_theta, float eps, hipStream_t stream,
    __hip_bfloat16* const* d_snap_tails) {
    if (B <= 0 || L <= 0) return;
    hipLaunchKernelGGL(qwen4_qsa_k_compress_batch_kernel, dim3(B), dim3(head_dim), 0, stream,
                       idx_qk, k_norm_w, d_k_tails, d_comp_ks, L, d_positions,
                       n_heads, head_dim, rotary_dim, compress_ratio, rope_theta, eps, d_snap_tails);
}

__global__ void qwen4_dense_attn_batch_kernel(
    const __hip_bfloat16* __restrict__ q, const __hip_bfloat16* __restrict__ gate,
    __hip_bfloat16* const* __restrict__ d_k_caches, __hip_bfloat16* const* __restrict__ d_v_caches,
    __hip_bfloat16* __restrict__ out, int L, const int32_t* __restrict__ d_positions,
    int Hq, int Hkv, int head_dim) {
    int gt = blockIdx.x;
    int b = gt / L;
    int t = gt % L;
    int hq = blockIdx.y;
    int hkv = hq / (Hq / Hkv);
    int d = threadIdx.x;
    int pos = d_positions[b] + t;
    const __hip_bfloat16* k_cache = d_k_caches[b];
    const __hip_bfloat16* v_cache = d_v_caches[b];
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
    const __hip_bfloat16* q, const __hip_bfloat16* gate,
    __hip_bfloat16* const* d_k_caches, __hip_bfloat16* const* d_v_caches,
    __hip_bfloat16* out, int B, int L, const int32_t* d_positions,
    int Hq, int Hkv, int head_dim, hipStream_t stream) {
    if (B <= 0 || L <= 0) return;
    hipLaunchKernelGGL(qwen4_dense_attn_batch_kernel, dim3(B * L, Hq), dim3(head_dim), 0, stream,
                       q, gate, d_k_caches, d_v_caches, out, L, d_positions, Hq, Hkv, head_dim);
}

// ---------------------------------------------------------------------------
// 10. Qwen4 DFlash2 Helper Kernels (wave32/wave64-portable)
// ---------------------------------------------------------------------------
__global__ void qwen4_df2_concat_taps_kernel(
    const __hip_bfloat16* __restrict__ taps, int stride,
    __hip_bfloat16* __restrict__ out, int T, int D, int n_taps) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (idx >= n_taps * D || t >= T) return;
    int tap = idx / D;
    int d = idx % D;
    out[(size_t)t * (n_taps * D) + idx] = taps[((size_t)tap * stride + t) * D + d];
}

void launch_qwen4_df2_concat_taps(
    const __hip_bfloat16* taps, int stride, __hip_bfloat16* out,
    int T, int D, int n_taps, hipStream_t stream) {
    if (T <= 0 || D <= 0 || n_taps <= 0) return;
    hipLaunchKernelGGL(qwen4_df2_concat_taps_kernel, dim3((n_taps * D + 255) / 256, T), dim3(256), 0, stream,
                       taps, stride, out, T, D, n_taps);
}

__global__ void qwen4_df2_embed_block_kernel(
    const int32_t* __restrict__ d_anchor_tok, int32_t mask_id,
    const __hip_bfloat16* __restrict__ embed_w, __hip_bfloat16* __restrict__ out, int B, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * D) return;
    int b = idx / D;
    int d = idx % D;
    int32_t tok = (b == 0) ? *d_anchor_tok : mask_id;
    out[idx] = embed_w[(size_t)tok * D + d];
}

void launch_qwen4_df2_embed_block(
    const int32_t* d_anchor_tok, int32_t mask_id,
    const __hip_bfloat16* embed_w, __hip_bfloat16* out,
    int B, int D, hipStream_t stream) {
    int n = B * D;
    if (n <= 0) return;
    hipLaunchKernelGGL(qwen4_df2_embed_block_kernel, dim3((n + 255) / 256), dim3(256), 0, stream,
                       d_anchor_tok, mask_id, embed_w, out, B, D);
}

__global__ void qwen4_df2_head_norm_rope_kernel(
    __hip_bfloat16* __restrict__ x, const __hip_bfloat16* __restrict__ w,
    int T, int H, int HD, int start_pos, float theta, float eps) {
    int t = blockIdx.x;
    int h = blockIdx.y;
    int d = threadIdx.x;
    __hip_bfloat16* row = x + ((size_t)t * H + h) * HD;
    __shared__ float smem[32];
    __shared__ float buf[128];

    float v = __bfloat162float(row[d]);
    float ss = q4_block_sum(v * v, smem);
    float inv = rsqrtf(ss / (float)HD + eps);
    buf[d] = v * inv * __bfloat162float(w[d]);
    __syncthreads();

    int half = HD / 2;
    if (d < half) {
        float freq = powf(theta, -2.0f * (float)d / (float)HD);
        float ang = (float)(start_pos + t) * freq;
        float c = cosf(ang), s = sinf(ang);
        float x0 = buf[d], x1 = buf[d + half];
        row[d] = __float2bfloat16(x0 * c - x1 * s);
        row[d + half] = __float2bfloat16(x1 * c + x0 * s);
    }
}

void launch_qwen4_df2_head_norm_rope(
    __hip_bfloat16* x, const __hip_bfloat16* w,
    int T, int H, int HD, int start_pos, float theta, float eps, hipStream_t stream) {
    if (T <= 0 || H <= 0) return;
    hipLaunchKernelGGL(qwen4_df2_head_norm_rope_kernel, dim3(T, H), dim3(HD), 0, stream,
                       x, w, T, H, HD, start_pos, theta, eps);
}

__global__ void qwen4_df2_store_ring_kv_kernel(
    const __hip_bfloat16* __restrict__ k_in, const __hip_bfloat16* __restrict__ v_in,
    __hip_bfloat16* __restrict__ k_cache, __hip_bfloat16* __restrict__ v_cache,
    int T, int start_pos, int cap, int kv_dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * kv_dim) return;
    int t = idx / kv_dim;
    int d = idx % kv_dim;
    int pos = (start_pos + t) % cap;
    k_cache[(size_t)pos * kv_dim + d] = k_in[idx];
    v_cache[(size_t)pos * kv_dim + d] = v_in[idx];
}

void launch_qwen4_df2_store_ring_kv(
    const __hip_bfloat16* k_in, const __hip_bfloat16* v_in,
    __hip_bfloat16* k_cache, __hip_bfloat16* v_cache,
    int T, int start_pos, int cap, int kv_dim, hipStream_t stream) {
    int n = T * kv_dim;
    if (n <= 0) return;
    hipLaunchKernelGGL(qwen4_df2_store_ring_kv_kernel, dim3((n + 255) / 256), dim3(256), 0, stream,
                       k_in, v_in, k_cache, v_cache, T, start_pos, cap, kv_dim);
}

} // namespace ink
