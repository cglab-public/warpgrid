#include <metal_stdlib>
using namespace metal;

constant float kQ4E2M1Lut[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

// Symmetric 2-bit Lloyd-Max Gaussian optimal reconstruction levels (group_size=32, FP8 E4M3 scale)
constant float kQ4Q2LmLut[4] = {
    -1.5104f, -0.4528f, 0.4528f, 1.5104f
};

constant float kQ4E4M3Lut[256] = {
    0.0f, 0.001953125f, 0.00390625f, 0.005859375f, 0.0078125f, 0.009765625f, 0.01171875f, 0.013671875f,
    0.015625f, 0.017578125f, 0.01953125f, 0.021484375f, 0.0234375f, 0.025390625f, 0.02734375f, 0.029296875f,
    0.03125f, 0.03515625f, 0.0390625f, 0.04296875f, 0.046875f, 0.05078125f, 0.0546875f, 0.05859375f,
    0.0625f, 0.0703125f, 0.078125f, 0.0859375f, 0.09375f, 0.1015625f, 0.109375f, 0.1171875f,
    0.125f, 0.140625f, 0.15625f, 0.171875f, 0.1875f, 0.203125f, 0.21875f, 0.234375f,
    0.25f, 0.28125f, 0.3125f, 0.34375f, 0.375f, 0.40625f, 0.4375f, 0.46875f,
    0.5f, 0.5625f, 0.625f, 0.6875f, 0.75f, 0.8125f, 0.875f, 0.9375f,
    1.0f, 1.125f, 1.25f, 1.375f, 1.5f, 1.625f, 1.75f, 1.875f,
    2.0f, 2.25f, 2.5f, 2.75f, 3.0f, 3.25f, 3.5f, 3.75f,
    4.0f, 4.5f, 5.0f, 5.5f, 6.0f, 6.5f, 7.0f, 7.5f,
    8.0f, 9.0f, 10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f,
    16.0f, 18.0f, 20.0f, 22.0f, 24.0f, 26.0f, 28.0f, 30.0f,
    32.0f, 36.0f, 40.0f, 44.0f, 48.0f, 52.0f, 56.0f, 60.0f,
    64.0f, 72.0f, 80.0f, 88.0f, 96.0f, 104.0f, 112.0f, 120.0f,
    128.0f, 144.0f, 160.0f, 176.0f, 192.0f, 208.0f, 224.0f, 240.0f,
    256.0f, 288.0f, 320.0f, 352.0f, 384.0f, 416.0f, 448.0f, 0.0f,
    -0.0f, -0.001953125f, -0.00390625f, -0.005859375f, -0.0078125f, -0.009765625f, -0.01171875f, -0.013671875f,
    -0.015625f, -0.017578125f, -0.01953125f, -0.021484375f, -0.0234375f, -0.025390625f, -0.02734375f, -0.029296875f,
    -0.03125f, -0.03515625f, -0.0390625f, -0.04296875f, -0.046875f, -0.05078125f, -0.0546875f, -0.05859375f,
    -0.0625f, -0.0703125f, -0.078125f, -0.0859375f, -0.09375f, -0.1015625f, -0.109375f, -0.1171875f,
    -0.125f, -0.140625f, -0.15625f, -0.171875f, -0.1875f, -0.203125f, -0.21875f, -0.234375f,
    -0.25f, -0.28125f, -0.3125f, -0.34375f, -0.375f, -0.40625f, -0.4375f, -0.46875f,
    -0.5f, -0.5625f, -0.625f, -0.6875f, -0.75f, -0.8125f, -0.875f, -0.9375f,
    -1.0f, -1.125f, -1.25f, -1.375f, -1.5f, -1.625f, -1.75f, -1.875f,
    -2.0f, -2.25f, -2.5f, -2.75f, -3.0f, -3.25f, -3.5f, -3.75f,
    -4.0f, -4.5f, -5.0f, -5.5f, -6.0f, -6.5f, -7.0f, -7.5f,
    -8.0f, -9.0f, -10.0f, -11.0f, -12.0f, -13.0f, -14.0f, -15.0f,
    -16.0f, -18.0f, -20.0f, -22.0f, -24.0f, -26.0f, -28.0f, -30.0f,
    -32.0f, -36.0f, -40.0f, -44.0f, -48.0f, -52.0f, -56.0f, -60.0f,
    -64.0f, -72.0f, -80.0f, -88.0f, -96.0f, -104.0f, -112.0f, -120.0f,
    -128.0f, -144.0f, -160.0f, -176.0f, -192.0f, -208.0f, -224.0f, -240.0f,
    -256.0f, -288.0f, -320.0f, -352.0f, -384.0f, -416.0f, -448.0f, 0.0f
};

inline float q4_fp8_e4m3_to_f32(uchar b) {
    return kQ4E4M3Lut[b];
}

inline float q4_e2m1_to_f32(uint nib) {
    return kQ4E2M1Lut[nib & 0xFu];
}

inline float q4_q2_to_f32(uint code) {
    return kQ4Q2LmLut[code & 3u];
}

inline float q4_q2_dot16(uint w32, float4 v0, float4 v1, float4 v2, float4 v3) {
    float4 f0 = float4(kQ4Q2LmLut[w32 & 3u],         kQ4Q2LmLut[(w32 >> 2) & 3u],
                       kQ4Q2LmLut[(w32 >> 4) & 3u],  kQ4Q2LmLut[(w32 >> 6) & 3u]);
    float4 f1 = float4(kQ4Q2LmLut[(w32 >> 8) & 3u],  kQ4Q2LmLut[(w32 >> 10) & 3u],
                       kQ4Q2LmLut[(w32 >> 12) & 3u], kQ4Q2LmLut[(w32 >> 14) & 3u]);
    float4 f2 = float4(kQ4Q2LmLut[(w32 >> 16) & 3u], kQ4Q2LmLut[(w32 >> 18) & 3u],
                       kQ4Q2LmLut[(w32 >> 20) & 3u], kQ4Q2LmLut[(w32 >> 22) & 3u]);
    float4 f3 = float4(kQ4Q2LmLut[(w32 >> 24) & 3u], kQ4Q2LmLut[(w32 >> 26) & 3u],
                       kQ4Q2LmLut[(w32 >> 28) & 3u], kQ4Q2LmLut[(w32 >> 30) & 3u]);
    return dot(f0, v0) + dot(f1, v1) + dot(f2, v2) + dot(f3, v3);
}

inline float q4_silu(float x) {
    return x / (1.0f + exp(-x));
}

inline float q4_sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

inline float q4_softplus(float x) {
    return (x > 20.0f) ? x : log(1.0f + exp(x));
}

inline float q4_tg_reduce_sum(float v, uint tid, uint tg_size, threadgroup float* sm) {
    uint lane = tid & 31u;
    uint wid = tid >> 5;
    v = simd_sum(v);
    if (lane == 0u) sm[wid] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint nw = (tg_size + 31u) >> 5;
    float acc = (tid < nw) ? sm[lane] : 0.0f;
    if (wid == 0u) acc = simd_sum(acc);
    if (tid == 0u) sm[0] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float res = sm[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return res;
}

inline void q4_apply_rope_pair(thread float& x0, thread float& x1, uint pair_idx, uint pos, uint rotary_dim, float rope_theta) {
    float freq = pow(rope_theta, -2.0f * float(pair_idx) / float(rotary_dim));
    float ang = float(pos) * freq;
    float c = cos(ang);
    float s = sin(ang);
    float r0 = x0 * c - x1 * s;
    float r1 = x1 * c + x0 * s;
    x0 = r0;
    x1 = r1;
}

// ---------------------------------------------------------------------------
// 0. Embedding & Utility Kernels
// ---------------------------------------------------------------------------
struct Q4EmbedParams {
    uint T;
    uint D;
};

kernel void qwen4_embed_kernel(
    device const bfloat* embed_w [[buffer(0)]],
    device const int* tokens     [[buffer(1)]],
    device bfloat* out           [[buffer(2)]],
    constant Q4EmbedParams& p    [[buffer(3)]],
    uint gid                     [[thread_position_in_grid]])
{
    uint total = p.T * p.D;
    if (gid >= total) return;
    uint t = gid / p.D;
    uint d = gid % p.D;
    int tok = tokens[t];
    out[gid] = embed_w[long(tok) * long(p.D) + long(d)];
}

struct Q4EmbedNvfp4Params {
    uint T;
    uint D;
    float gscale;
};

kernel void qwen4_embed_nvfp4_kernel(
    device const uchar* embed_w  [[buffer(0)]],
    device const uchar* embed_sc [[buffer(1)]],
    device const int* tokens     [[buffer(2)]],
    device bfloat* out           [[buffer(3)]],
    constant Q4EmbedNvfp4Params& p [[buffer(4)]],
    uint gid                     [[thread_position_in_grid]])
{
    uint total = p.T * p.D;
    if (gid >= total) return;
    uint t = gid / p.D;
    uint d = gid % p.D;
    int tok = tokens[t];
    long row_w = long(tok) * long(p.D >> 1);
    long row_sc = long(tok) * long(p.D >> 4);
    uchar packed = embed_w[row_w + long(d >> 1)];
    uint nib = ((d & 1u) == 0u) ? (uint(packed) & 0xFu) : ((uint(packed) >> 4) & 0xFu);
    float sc = q4_fp8_e4m3_to_f32(embed_sc[row_sc + long(d >> 4)]) * p.gscale;
    out[gid] = bfloat(q4_e2m1_to_f32(nib) * sc);
}

struct Q4LinearNvfp4Params {
    uint M;
    uint N;
    uint K;
    uint out_fp32;
    float gscale;
};

// Grid: ((N + 3) / 4, M), TG: 128 (4 simdgroups, 1 simdgroup per output row)
kernel void qwen4_linear_nvfp4_kernel(
    device const bfloat* X       [[buffer(0)]],
    device const uchar* W        [[buffer(1)]],
    device const uchar* W_sc     [[buffer(2)]],
    device bfloat* Y_bf          [[buffer(3)]],
    device float* Y_f32          [[buffer(4)]],
    constant Q4LinearNvfp4Params& p [[buffer(5)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint sg_id                   [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]])
{
    uint n = tgid.x * 4u + sg_id;
    uint m = tgid.y;
    if (n >= p.N || m >= p.M) return;

    long w_stride_row = long(p.K >> 1);
    long sc_stride_row = long(p.K >> 4);
    device const uint2* w2 = reinterpret_cast<device const uint2*>(W + long(n) * w_stride_row);
    device const uchar* wsc = W_sc + long(n) * sc_stride_row;
    device const bfloat4* x4 = reinterpret_cast<device const bfloat4*>(X + long(m) * long(p.K));

    uint num_groups = p.K >> 4;
    float acc = 0.0f;
    for (uint g = lane; g < num_groups; g += 32u) {
        float sc = q4_fp8_e4m3_to_f32(wsc[g]);
        uint2 bw = w2[g];
        float4 xv0 = float4(x4[g * 4u + 0u]);
        float4 xv1 = float4(x4[g * 4u + 1u]);
        float4 xv2 = float4(x4[g * 4u + 2u]);
        float4 xv3 = float4(x4[g * 4u + 3u]);

        uint w0 = bw.x;
        float ld = xv0.x * q4_e2m1_to_f32(w0 & 0xFu)        + xv0.y * q4_e2m1_to_f32((w0 >> 4) & 0xFu)
                 + xv0.z * q4_e2m1_to_f32((w0 >> 8) & 0xFu)  + xv0.w * q4_e2m1_to_f32((w0 >> 12) & 0xFu)
                 + xv1.x * q4_e2m1_to_f32((w0 >> 16) & 0xFu) + xv1.y * q4_e2m1_to_f32((w0 >> 20) & 0xFu)
                 + xv1.z * q4_e2m1_to_f32((w0 >> 24) & 0xFu) + xv1.w * q4_e2m1_to_f32((w0 >> 28) & 0xFu);
        uint w1 = bw.y;
        ld += xv2.x * q4_e2m1_to_f32(w1 & 0xFu)        + xv2.y * q4_e2m1_to_f32((w1 >> 4) & 0xFu)
            + xv2.z * q4_e2m1_to_f32((w1 >> 8) & 0xFu)  + xv2.w * q4_e2m1_to_f32((w1 >> 12) & 0xFu)
            + xv3.x * q4_e2m1_to_f32((w1 >> 16) & 0xFu) + xv3.y * q4_e2m1_to_f32((w1 >> 20) & 0xFu)
            + xv3.z * q4_e2m1_to_f32((w1 >> 24) & 0xFu) + xv3.w * q4_e2m1_to_f32((w1 >> 28) & 0xFu);
        acc = fma(ld, sc, acc);
    }
    acc = simd_sum(acc) * p.gscale;
    if (lane == 0u) {
        long idx = long(m) * long(p.N) + long(n);
        if (p.out_fp32 != 0u) {
            Y_f32[idx] = acc;
        } else {
            Y_bf[idx] = bfloat(acc);
        }
    }
}

struct Q4ElemParams {
    uint n;
};

kernel void qwen4_bf16_add_inplace_kernel(
    device bfloat* dst        [[buffer(0)]],
    device const bfloat* src  [[buffer(1)]],
    constant Q4ElemParams& p  [[buffer(2)]],
    uint gid                  [[thread_position_in_grid]])
{
    if (gid < p.n) {
        dst[gid] = bfloat(float(dst[gid]) + float(src[gid]));
    }
}

kernel void qwen4_bf16_to_f32_kernel(
    device const bfloat* src  [[buffer(0)]],
    device float* dst         [[buffer(1)]],
    constant Q4ElemParams& p  [[buffer(2)]],
    uint gid                  [[thread_position_in_grid]])
{
    if (gid < p.n) {
        dst[gid] = float(src[gid]);
    }
}

// ---------------------------------------------------------------------------
// 1. Gemma-style (1 + w) Grouped RMSNorm & 1-centered Gated RMSNorm
// ---------------------------------------------------------------------------
struct Q4RmsNormParams {
    uint total_dim;
    uint group_size;
    float eps;
};

kernel void qwen4_rmsnorm_kernel(
    device const bfloat* x      [[buffer(0)]],
    device const bfloat* w      [[buffer(1)]],
    device bfloat* out          [[buffer(2)]],
    constant Q4RmsNormParams& p [[buffer(3)]],
    uint tgid                   [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint tg_size                [[threads_per_threadgroup]])
{
    uint num_groups = p.total_dim / p.group_size;
    uint row = tgid / num_groups;
    uint g = tgid % num_groups;
    long base = long(row) * long(p.total_dim) + long(g) * long(p.group_size);
    long wbase = long(g) * long(p.group_size);

    threadgroup float smem[32];
    float ss = 0.0f;
    for (uint i = tid; i < p.group_size; i += tg_size) {
        float v = float(x[base + i]);
        ss += v * v;
    }
    ss = q4_tg_reduce_sum(ss, tid, tg_size, smem);
    float inv = rsqrt(ss / float(p.group_size) + p.eps);
    for (uint i = tid; i < p.group_size; i += tg_size) {
        float v = float(x[base + i]);
        float wi = 1.0f + float(w[wbase + i]);
        out[base + i] = bfloat(v * inv * wi);
    }
}

struct Q4RmsNormGatedParams {
    uint head_dim;
    float eps;
    uint use_sigmoid;
};

kernel void qwen4_rmsnorm_gated_kernel(
    device const bfloat* x           [[buffer(0)]],
    device const bfloat* z           [[buffer(1)]],
    device const bfloat* w           [[buffer(2)]],
    device bfloat* out               [[buffer(3)]],
    constant Q4RmsNormGatedParams& p [[buffer(4)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint tg_size                     [[threads_per_threadgroup]])
{
    long base = long(tgid) * long(p.head_dim);
    threadgroup float smem[32];
    float ss = 0.0f;
    for (uint i = tid; i < p.head_dim; i += tg_size) {
        float v = float(x[base + i]);
        ss += v * v;
    }
    ss = q4_tg_reduce_sum(ss, tid, tg_size, smem);
    float inv = rsqrt(ss / float(p.head_dim) + p.eps);
    for (uint i = tid; i < p.head_dim; i += tg_size) {
        float v = float(x[base + i]) * inv;
        // 1-centered weight (NO 1+w)
        float vn = float(bfloat(v)) * float(w[i]);
        float gv = float(z[base + i]);
        float g = (p.use_sigmoid != 0u) ? q4_sigmoid(gv) : q4_silu(gv);
        out[base + i] = bfloat(vn * g);
    }
}

// ---------------------------------------------------------------------------
// 2. Hyper-Connections Helpers
// ---------------------------------------------------------------------------
struct Q4HcSiluScaleParams {
    uint n;
    float inv_hc;
};

kernel void qwen4_hc_silu_scale_kernel(
    device bfloat* x                [[buffer(0)]],
    constant Q4HcSiluScaleParams& p [[buffer(1)]],
    uint gid                        [[thread_position_in_grid]])
{
    if (gid < p.n) {
        float v = float(x[gid]) * p.inv_hc;
        x[gid] = bfloat(q4_silu(v));
    }
}

struct Q4HcParams {
    uint T;
    uint hc_count;
    uint D;
};

kernel void qwen4_hc_mix_kernel(
    device const bfloat* x_norm    [[buffer(0)]],
    device const bfloat* up_logits [[buffer(1)]],
    device bfloat* mixed_out       [[buffer(2)]],
    constant Q4HcParams& p         [[buffer(3)]],
    uint gid                       [[thread_position_in_grid]])
{
    if (gid >= p.T * p.D) return;
    uint t = gid / p.D;
    uint d = gid % p.D;
    float acc = 0.0f;
    for (uint s = 0u; s < p.hc_count; ++s) {
        long off = long(t * p.hc_count + s) * long(p.D) + long(d);
        float w = q4_sigmoid(float(up_logits[off]));
        acc += w * float(x_norm[off]);
    }
    mixed_out[gid] = bfloat(acc / float(p.hc_count));
}

kernel void qwen4_hc_inject_kernel(
    device const bfloat* hyper_in   [[buffer(0)]],
    device const bfloat* sub_out    [[buffer(1)]],
    device const bfloat* inj_logits [[buffer(2)]],
    device bfloat* hyper_out        [[buffer(3)]],
    constant Q4HcParams& p          [[buffer(4)]],
    uint gid                        [[thread_position_in_grid]])
{
    uint total = p.T * p.hc_count * p.D;
    if (gid >= total) return;
    uint d = gid % p.D;
    uint ts = gid / p.D;
    uint t = ts / p.hc_count;
    uint s = ts % p.hc_count;
    float w = 2.0f * q4_sigmoid(float(inj_logits[t * p.hc_count + s]) / float(p.hc_count));
    float val = float(hyper_in[gid]) + w * float(sub_out[long(t) * long(p.D) + long(d)]);
    hyper_out[gid] = bfloat(val);
}

kernel void qwen4_repeat_hc_kernel(
    device const bfloat* embed [[buffer(0)]],
    device bfloat* hyper_out   [[buffer(1)]],
    constant Q4HcParams& p     [[buffer(2)]],
    uint gid                   [[thread_position_in_grid]])
{
    if (gid >= p.T * p.hc_count * p.D) return;
    uint d = gid % p.D;
    uint t = (gid / p.D) / p.hc_count;
    hyper_out[gid] = embed[long(t) * long(p.D) + long(d)];
}

kernel void qwen4_hc_mean_kernel(
    device const bfloat* hyper [[buffer(0)]],
    device bfloat* out         [[buffer(1)]],
    constant Q4HcParams& p     [[buffer(2)]],
    uint gid                   [[thread_position_in_grid]])
{
    if (gid >= p.T * p.D) return;
    uint t = gid / p.D;
    uint d = gid % p.D;
    float acc = 0.0f;
    for (uint s = 0u; s < p.hc_count; ++s) {
        acc += float(hyper[long(t * p.hc_count + s) * long(p.D) + long(d)]);
    }
    out[gid] = bfloat(acc / float(p.hc_count));
}

// ---------------------------------------------------------------------------
// 3. PLE N-gram Embedding Lookup (128-shard FP8) + Gate + Dilated Conv1d
// ---------------------------------------------------------------------------
struct Q4PleLookupParams {
    uint T;
    int eos_token_id;
    long rows_per_shard;
    float weight_scale;
};

struct Q4ShardPtr {
    device const uchar* ptr;
};

kernel void qwen4_ple_ngram_lookup_kernel(
    device const int* tokens                 [[buffer(0)]],
    device const long* slot_tok_hist         [[buffer(1)]],
    device const long* mult                  [[buffer(2)]],
    device const long* head_vs               [[buffer(3)]],
    device const long* head_off              [[buffer(4)]],
    device const Q4ShardPtr* shard_ptrs      [[buffer(5)]],
    device bfloat* out                       [[buffer(6)]],
    constant Q4PleLookupParams& p            [[buffer(7)]],
    uint2 tgid                               [[threadgroup_position_in_grid]],
    uint d                                   [[thread_index_in_threadgroup]])
{
    // Grid: (T, 16), TG: 128 threads
    uint t = tgid.x;
    uint h = tgid.y;
    if (t >= p.T || h >= 16u || d >= 128u) return;

    int cur_idx = int(t) + 2;
    long s0 = (cur_idx < 2) ? slot_tok_hist[cur_idx] : long(tokens[cur_idx - 2]);
    long prev1 = (cur_idx - 1 < 2) ? slot_tok_hist[cur_idx - 1] : long(tokens[cur_idx - 3]);
    long prev2 = (cur_idx - 2 < 2) ? slot_tok_hist[cur_idx - 2] : long(tokens[cur_idx - 4]);

    long eos = long(p.eos_token_id);
    long s1 = (prev1 == eos) ? eos : prev1;
    long s2 = (prev1 == eos || prev2 == eos) ? eos : prev2;

    long mixed = long(ulong(s0) * ulong(mult[0])) ^ long(ulong(s1) * ulong(mult[1]));
    if (h >= 8u) {
        mixed ^= long(ulong(s2) * ulong(mult[2]));
    }
    long vs = head_vs[h];
    long r = mixed % vs;
    if (r < 0L) r += vs;
    long global_row = r + head_off[h];
    long shard = global_row / p.rows_per_shard;
    long local_row = global_row % p.rows_per_shard;

    uchar q8 = shard_ptrs[shard].ptr[local_row * 128L + long(d)];
    float val = q4_fp8_e4m3_to_f32(q8) * p.weight_scale;
    out[long(t) * 2048L + long(h) * 128L + long(d)] = bfloat(val);
}

struct Q4PleDequantParams {
    uint n;
    float weight_scale;
};

kernel void qwen4_ple_dequant_staged_kernel(
    device const uchar* staged_fp8 [[buffer(0)]],
    device bfloat* out             [[buffer(1)]],
    constant Q4PleDequantParams& p [[buffer(2)]],
    uint gid                       [[thread_position_in_grid]])
{
    if (gid < p.n) {
        float val = q4_fp8_e4m3_to_f32(staged_fp8[gid]) * p.weight_scale;
        out[gid] = bfloat(val);
    }
}

struct Q4PleUpdateHistParams {
    uint T;
};

kernel void qwen4_ple_update_hist_kernel(
    device const int* tokens          [[buffer(0)]],
    device long* slot_tok_hist        [[buffer(1)]],
    constant Q4PleUpdateHistParams& p [[buffer(2)]],
    uint gid                          [[thread_position_in_grid]])
{
    if (gid != 0u) return;
    if (p.T >= 2u) {
        slot_tok_hist[0] = long(tokens[p.T - 2u]);
        slot_tok_hist[1] = long(tokens[p.T - 1u]);
    } else if (p.T == 1u) {
        slot_tok_hist[0] = slot_tok_hist[1];
        slot_tok_hist[1] = long(tokens[0]);
    }
}

kernel void qwen4_ple_gate_kernel(
    device const bfloat* key_norm   [[buffer(0)]],
    device const bfloat* query_norm [[buffer(1)]],
    device const bfloat* value      [[buffer(2)]],
    device bfloat* gated_out        [[buffer(3)]],
    constant Q4HcParams& p          [[buffer(4)]],
    uint tgid                       [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint tg_size                    [[threads_per_threadgroup]])
{
    uint ts = tgid;
    uint t = ts / p.hc_count;
    long base = long(ts) * long(p.D);

    threadgroup float smem[32];
    float dot = 0.0f;
    for (uint d = tid; d < p.D; d += tg_size) {
        dot += float(key_norm[base + d]) * float(query_norm[base + d]);
    }
    dot = q4_tg_reduce_sum(dot, tid, tg_size, smem);
    float g = dot * rsqrt(float(p.D));
    float gs = copysign(sqrt(max(fabs(g), 1e-6f)), g);
    float gate = q4_sigmoid(gs);
    long vbase = long(t) * long(p.D);
    for (uint d = tid; d < p.D; d += tg_size) {
        gated_out[base + d] = bfloat(gate * float(value[vbase + d]));
    }
}

struct Q4DilatedConvParams {
    uint T;
    uint C;
    uint K;
    uint dilation;
};

kernel void qwen4_dilated_conv1d_silu_add_kernel(
    device const bfloat* x         [[buffer(0)]],
    device const bfloat* residual  [[buffer(1)]],
    device const bfloat* conv_w    [[buffer(2)]],
    device bfloat* conv_state      [[buffer(3)]],
    device bfloat* out             [[buffer(4)]],
    constant Q4DilatedConvParams& p [[buffer(5)]],
    uint c                         [[thread_position_in_grid]])
{
    if (c >= p.C) return;
    uint state_len = (p.K - 1u) * p.dilation;
    float w0 = float(conv_w[long(c) * long(p.K) + 0L]);
    float w1 = float(conv_w[long(c) * long(p.K) + 1L]);
    float w2 = float(conv_w[long(c) * long(p.K) + 2L]);
    float w3 = float(conv_w[long(c) * long(p.K) + 3L]);

    float hist[12];
    for (uint i = 0u; i < state_len; ++i) {
        hist[i] = float(conv_state[long(i) * long(p.C) + long(c)]);
    }
    for (uint t = 0u; t < p.T; ++t) {
        long off = long(t) * long(p.C) + long(c);
        float cur = float(x[off]);
        float acc = w0 * hist[0] + w1 * hist[p.dilation] + w2 * hist[2u * p.dilation] + w3 * cur;
        float res = float(residual[off]);
        out[off] = bfloat(res + q4_silu(acc));
        for (uint i = 0u; i < state_len - 1u; ++i) hist[i] = hist[i + 1u];
        hist[state_len - 1u] = cur;
    }
    for (uint i = 0u; i < state_len; ++i) {
        conv_state[long(i) * long(p.C) + long(c)] = bfloat(hist[i]);
    }
}

// ---------------------------------------------------------------------------
// 4. Linear Attention (Gated DeltaNet)
// ---------------------------------------------------------------------------
struct Q4CausalConvParams {
    uint T;
    uint C;
    uint K;
};

kernel void qwen4_causal_conv1d_silu_kernel(
    device const bfloat* x         [[buffer(0)]],
    device const bfloat* conv_w    [[buffer(1)]],
    device bfloat* conv_state      [[buffer(2)]],
    device bfloat* out             [[buffer(3)]],
    constant Q4CausalConvParams& p [[buffer(4)]],
    uint c                         [[thread_position_in_grid]])
{
    if (c >= p.C) return;
    float w0 = float(conv_w[long(c) * long(p.K) + 0L]);
    float w1 = float(conv_w[long(c) * long(p.K) + 1L]);
    float w2 = float(conv_w[long(c) * long(p.K) + 2L]);
    float w3 = float(conv_w[long(c) * long(p.K) + 3L]);
    float s0 = float(conv_state[0L * long(p.C) + long(c)]);
    float s1 = float(conv_state[1L * long(p.C) + long(c)]);
    float s2 = float(conv_state[2L * long(p.C) + long(c)]);
    for (uint t = 0u; t < p.T; ++t) {
        long off = long(t) * long(p.C) + long(c);
        float cur = float(x[off]);
        float acc = w0 * s0 + w1 * s1 + w2 * s2 + w3 * cur;
        out[off] = bfloat(q4_silu(acc));
        s0 = s1;
        s1 = s2;
        s2 = cur;
    }
    conv_state[0L * long(p.C) + long(c)] = bfloat(s0);
    conv_state[1L * long(p.C) + long(c)] = bfloat(s1);
    conv_state[2L * long(p.C) + long(c)] = bfloat(s2);
}

struct Q4DeltaRuleParams {
    uint T;
    uint num_k_heads;
    uint num_v_heads;
    uint head_dim;
};

// Grid: (num_v_heads, 4), TG: 128 threads
// 32 columns per threadgroup, 4 threads per column (32 floats/thread)
kernel void qwen4_gated_delta_rule_kernel(
    device const bfloat* qkv_conv  [[buffer(0)]],
    device const bfloat* a_in      [[buffer(1)]],
    device const bfloat* b_in      [[buffer(2)]],
    device const bfloat* A_log     [[buffer(3)]],
    device const bfloat* dt_bias   [[buffer(4)]],
    device float* state            [[buffer(5)]],
    device bfloat* out             [[buffer(6)]],
    constant Q4DeltaRuleParams& p  [[buffer(7)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]])
{
    uint hv = tgid.x;
    uint col_blk = tgid.y; // 0..3
    uint hk = hv / (p.num_v_heads / p.num_k_heads);
    uint sub = tid >> 5;        // 0..3 (simdgroup index -> i_base)
    uint col_local = tid & 31u; // 0..31 (lane index -> coalesced j)
    uint j = col_blk * 32u + col_local;
    uint i_base = sub * 32u;

    uint key_dim = p.num_k_heads * p.head_dim;
    uint val_dim = p.num_v_heads * p.head_dim;
    uint qkv_stride = key_dim * 2u + val_dim;

    device float* S_head = state + long(hv) * long(p.head_dim) * long(p.head_dim);
    float s_reg[32];
    for (uint r = 0u; r < 32u; ++r) {
        s_reg[r] = S_head[(i_base + r) * 128u + j];
    }

    threadgroup float s_q[128];
    threadgroup float s_k[128];
    threadgroup float s_red[4][32];
    threadgroup float smem[32];

    float neg_exp_A = -exp(float(A_log[hv]));
    float dt_b = float(dt_bias[hv]);
    float q_scale = rsqrt(float(p.head_dim));

    for (uint t = 0u; t < p.T; ++t) {
        device const bfloat* row = qkv_conv + long(t) * long(qkv_stride);
        float q_val = float(row[hk * 128u + tid]);
        float k_val = float(row[key_dim + hk * 128u + tid]);
        float v_val = float(row[2u * key_dim + hv * 128u + j]);

        float q_ss = q4_tg_reduce_sum(q_val * q_val, tid, 128u, smem);
        s_q[tid] = q_val * rsqrt(q_ss + 1e-6f) * q_scale;
        float k_ss = q4_tg_reduce_sum(k_val * k_val, tid, 128u, smem);
        s_k[tid] = k_val * rsqrt(k_ss + 1e-6f);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float a_val = float(a_in[long(t) * long(p.num_v_heads) + long(hv)]);
        float b_val = float(b_in[long(t) * long(p.num_v_heads) + long(hv)]);
        float beta = q4_sigmoid(b_val);
        float decay = exp(neg_exp_A * q4_softplus(a_val + dt_b));

        float kv_mem = 0.0f;
        for (uint r = 0u; r < 32u; ++r) {
            float s_ij = s_reg[r] * decay;
            s_reg[r] = s_ij;
            kv_mem = fma(s_ij, s_k[i_base + r], kv_mem);
        }
        s_red[sub][col_local] = kv_mem;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        kv_mem = (s_red[0][col_local] + s_red[1][col_local]) + (s_red[2][col_local] + s_red[3][col_local]);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float delta = (v_val - kv_mem) * beta;
        float o_j = 0.0f;
        for (uint r = 0u; r < 32u; ++r) {
            float s_ij = fma(s_k[i_base + r], delta, s_reg[r]);
            s_reg[r] = s_ij;
            o_j = fma(s_ij, s_q[i_base + r], o_j);
        }
        s_red[sub][col_local] = o_j;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sub == 0u) {
            float o_tot = (s_red[0][col_local] + s_red[1][col_local]) + (s_red[2][col_local] + s_red[3][col_local]);
            out[long(t) * long(val_dim) + long(hv) * 128L + long(j)] = bfloat(o_tot);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint r = 0u; r < 32u; ++r) {
        S_head[(i_base + r) * 128u + j] = s_reg[r];
    }
}

// ---------------------------------------------------------------------------
// 5. Full Attention Q/K Prep + Partial RoPE + KV Cache + QSA Indexer
// ---------------------------------------------------------------------------
struct Q4AttnQkPrepParams {
    uint T;
    uint start_pos;
    uint Hq;
    uint Hkv;
    uint head_dim;
    uint rotary_dim;
    float rope_theta;
    float eps;
};

// Grid: (T, Hq + Hkv), TG: head_dim (256)
kernel void qwen4_attn_qk_prep_kernel(
    device const bfloat* q_proj_out [[buffer(0)]],
    device const bfloat* k_in       [[buffer(1)]],
    device const bfloat* v_in       [[buffer(2)]],
    device const bfloat* q_norm_w   [[buffer(3)]],
    device const bfloat* k_norm_w   [[buffer(4)]],
    device bfloat* q_out            [[buffer(5)]],
    device bfloat* gate_out         [[buffer(6)]],
    device bfloat* k_cache          [[buffer(7)]],
    device bfloat* v_cache          [[buffer(8)]],
    constant Q4AttnQkPrepParams& p  [[buffer(9)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint d                          [[thread_index_in_threadgroup]],
    uint2 tg_size2                  [[threads_per_threadgroup]])
{
    uint tg_size = tg_size2.x;
    uint t = tgid.x;
    uint h = tgid.y;
    uint pos = p.start_pos + t;
    threadgroup float smem[32];
    threadgroup float s_buf[256];

    if (h < p.Hq) {
        long in_base = (long(t) * long(p.Hq) + long(h)) * long(2u * p.head_dim);
        long out_base = (long(t) * long(p.Hq) + long(h)) * long(p.head_dim);
        float qv = float(q_proj_out[in_base + d]);
        gate_out[out_base + d] = q_proj_out[in_base + p.head_dim + d];
        float ss = q4_tg_reduce_sum(qv * qv, d, tg_size, smem);
        float inv = rsqrt(ss / float(p.head_dim) + p.eps);
        s_buf[d] = qv * inv * (1.0f + float(q_norm_w[d]));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint half_r = p.rotary_dim >> 1;
        if (d < half_r) {
            float x0 = s_buf[d];
            float x1 = s_buf[d + half_r];
            q4_apply_rope_pair(x0, x1, d, pos, p.rotary_dim, p.rope_theta);
            q_out[out_base + d] = bfloat(x0);
            q_out[out_base + d + half_r] = bfloat(x1);
        } else if (d >= p.rotary_dim) {
            q_out[out_base + d] = bfloat(s_buf[d]);
        }
    } else {
        uint kh = h - p.Hq;
        long in_base = (long(t) * long(p.Hkv) + long(kh)) * long(p.head_dim);
        long cache_base = (long(pos) * long(p.Hkv) + long(kh)) * long(p.head_dim);
        v_cache[cache_base + d] = v_in[in_base + d];
        float kv = float(k_in[in_base + d]);
        float ss = q4_tg_reduce_sum(kv * kv, d, tg_size, smem);
        float inv = rsqrt(ss / float(p.head_dim) + p.eps);
        s_buf[d] = kv * inv * (1.0f + float(k_norm_w[d]));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint half_r = p.rotary_dim >> 1;
        if (d < half_r) {
            float x0 = s_buf[d];
            float x1 = s_buf[d + half_r];
            q4_apply_rope_pair(x0, x1, d, pos, p.rotary_dim, p.rope_theta);
            k_cache[cache_base + d] = bfloat(x0);
            k_cache[cache_base + d + half_r] = bfloat(x1);
        } else if (d >= p.rotary_dim) {
            k_cache[cache_base + d] = bfloat(s_buf[d]);
        }
    }
}

struct Q4QsaPrepParams {
    uint T;
    uint start_pos;
    uint n_heads;
    uint head_dim;
    uint rotary_dim;
    uint compress_ratio;
    float rope_theta;
    float eps;
};

// Grid: (T, n_heads), TG: head_dim (128)
kernel void qwen4_qsa_q_prep_kernel(
    device const bfloat* idx_qk   [[buffer(0)]],
    device const bfloat* q_norm_w [[buffer(1)]],
    device bfloat* idx_q_out      [[buffer(2)]],
    constant Q4QsaPrepParams& p   [[buffer(3)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint d                        [[thread_index_in_threadgroup]],
    uint2 tg_size2                [[threads_per_threadgroup]])
{
    uint tg_size = tg_size2.x;
    uint t = tgid.x;
    uint h = tgid.y;
    uint pos = p.start_pos + t;
    threadgroup float smem[32];
    threadgroup float s_buf[128];

    long in_base = long(t) * long((p.n_heads + 1u) * p.head_dim) + long(h) * long(p.head_dim);
    long out_base = (long(t) * long(p.n_heads) + long(h)) * long(p.head_dim);
    float qv = float(idx_qk[in_base + d]);
    float ss = q4_tg_reduce_sum(qv * qv, d, tg_size, smem);
    float inv = rsqrt(ss / float(p.head_dim) + p.eps);
    s_buf[d] = qv * inv * (1.0f + float(q_norm_w[d]));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint half_r = p.rotary_dim >> 1;
    if (d < half_r) {
        float x0 = s_buf[d];
        float x1 = s_buf[d + half_r];
        q4_apply_rope_pair(x0, x1, d, pos, p.rotary_dim, p.rope_theta);
        idx_q_out[out_base + d] = bfloat(x0);
        idx_q_out[out_base + d + half_r] = bfloat(x1);
    } else if (d >= p.rotary_dim) {
        idx_q_out[out_base + d] = bfloat(s_buf[d]);
    }
}

// Grid: (1, 1), TG: head_dim (128)
kernel void qwen4_qsa_k_compress_kernel(
    device const bfloat* idx_qk   [[buffer(0)]],
    device const bfloat* k_norm_w [[buffer(1)]],
    device bfloat* k_tail         [[buffer(2)]],
    device bfloat* comp_k_cache   [[buffer(3)]],
    constant Q4QsaPrepParams& p   [[buffer(4)]],
    uint d                        [[thread_index_in_threadgroup]],
    uint tg_size                  [[threads_per_threadgroup]])
{
    threadgroup float smem[32];
    threadgroup float s_buf[128];

    uint k_offset = p.n_heads * p.head_dim;
    uint stride = (p.n_heads + 1u) * p.head_dim;

    for (uint t = 0u; t < p.T; ++t) {
        uint pos = p.start_pos + t;
        uint slot_in_grp = pos % p.compress_ratio;
        k_tail[slot_in_grp * p.head_dim + d] = idx_qk[long(t) * long(stride) + long(k_offset) + long(d)];
        threadgroup_barrier(mem_flags::mem_device);
        if (slot_in_grp == p.compress_ratio - 1u) {
            float sum = 0.0f;
            for (uint r = 0u; r < p.compress_ratio; ++r) {
                sum += float(k_tail[r * p.head_dim + d]);
            }
            float mean_v = float(bfloat(sum / float(p.compress_ratio)));
            float ss = q4_tg_reduce_sum(mean_v * mean_v, d, tg_size, smem);
            float inv = rsqrt(ss / float(p.head_dim) + p.eps);
            s_buf[d] = mean_v * inv * (1.0f + float(k_norm_w[d]));
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint grp_idx = pos / p.compress_ratio;
            uint grp_start_pos = grp_idx * p.compress_ratio;
            uint half_r = p.rotary_dim >> 1;
            if (d < half_r) {
                float x0 = s_buf[d];
                float x1 = s_buf[d + half_r];
                q4_apply_rope_pair(x0, x1, d, grp_start_pos, p.rotary_dim, p.rope_theta);
                comp_k_cache[long(grp_idx) * long(p.head_dim) + long(d)] = bfloat(x0);
                comp_k_cache[long(grp_idx) * long(p.head_dim) + long(d + half_r)] = bfloat(x1);
            } else if (d >= p.rotary_dim) {
                comp_k_cache[long(grp_idx) * long(p.head_dim) + long(d)] = bfloat(s_buf[d]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

struct Q4QsaScoreParams {
    uint T;
    uint start_pos;
    uint num_groups_stride;
    uint idx_heads;
    uint idx_dim;
    uint compress_ratio;
};

// Grid: ((num_groups_stride + 127) / 128, T), TG: 128
kernel void qwen4_qsa_score_groups_kernel(
    device const bfloat* idx_q        [[buffer(0)]],
    device const bfloat* comp_k_cache [[buffer(1)]],
    device float* scores              [[buffer(2)]],
    constant Q4QsaScoreParams& p      [[buffer(3)]],
    uint2 gid                         [[thread_position_in_grid]])
{
    uint g = gid.x;
    uint t = gid.y;
    if (t >= p.T || g >= p.num_groups_stride) return;
    uint pos = p.start_pos + t;
    uint complete_groups = (pos + 1u) / p.compress_ratio;
    if (g >= complete_groups) {
        scores[long(t) * long(p.num_groups_stride) + long(g)] = -FLT_MAX;
        return;
    }
    device const bfloat4* ck4 = reinterpret_cast<device const bfloat4*>(comp_k_cache + long(g) * long(p.idx_dim));
    uint d4 = p.idx_dim >> 2;
    float total = 0.0f;
    for (uint h = 0u; h < p.idx_heads; ++h) {
        device const bfloat4* iq4 = reinterpret_cast<device const bfloat4*>(
            idx_q + (long(t) * long(p.idx_heads) + long(h)) * long(p.idx_dim));
        float dot = 0.0f;
        for (uint i = 0u; i < d4; ++i) {
            float4 qv = float4(iq4[i]);
            float4 kv = float4(ck4[i]);
            dot = fma(qv.x, kv.x, fma(qv.y, kv.y, fma(qv.z, kv.z, fma(qv.w, kv.w, dot))));
        }
        if (dot > 0.0f) total += dot;
    }
    scores[long(t) * long(p.num_groups_stride) + long(g)] = total * rsqrt(float(p.idx_dim));
}

struct Q4QsaTopkParams {
    uint T;
    uint start_pos;
    uint num_groups_stride;
    uint compress_ratio;
    uint group_budget;
};

// Grid: (T, 1), TG: 256
kernel void qwen4_qsa_topk_groups_kernel(
    device const float* scores      [[buffer(0)]],
    device int* selected_groups     [[buffer(1)]],
    constant Q4QsaTopkParams& p     [[buffer(2)]],
    uint tgid                       [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint tg_size                    [[threads_per_threadgroup]])
{
    uint t = tgid;
    uint pos = p.start_pos + t;
    uint complete_groups = (pos + 1u) / p.compress_ratio;
    device int* out = selected_groups + long(t) * long(p.group_budget);

    if (complete_groups <= p.group_budget) {
        for (uint i = tid; i < p.group_budget; i += tg_size) {
            out[i] = (i < complete_groups) ? int(i) : -1;
        }
        return;
    }

    device const float* row = scores + long(t) * long(p.num_groups_stride);
    threadgroup float s_val[256];
    threadgroup int s_idx[256];

    uint sink_groups = min(4u, complete_groups);
    uint local_start = max(sink_groups, (complete_groups > 16u) ? (complete_groups - 16u) : 0u);
    uint reserved = sink_groups + (complete_groups - local_start);
    int rem_budget = (p.group_budget > reserved) ? int(p.group_budget - reserved) : 0;

    float local_min = FLT_MAX;
    float local_max = -FLT_MAX;
    for (uint g = sink_groups + tid; g < local_start; g += tg_size) {
        float v = row[g];
        if (v < local_min) local_min = v;
        if (v > local_max) local_max = v;
    }
    s_val[tid] = local_min;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128u; s > 0u; s >>= 1) {
        if (tid < s && s_val[tid + s] < s_val[tid]) s_val[tid] = s_val[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float lo = s_val[0];
    s_val[tid] = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128u; s > 0u; s >>= 1) {
        if (tid < s && s_val[tid + s] > s_val[tid]) s_val[tid] = s_val[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float hi = s_val[0];

    for (uint it = 0u; it < 24u; ++it) {
        float mid = 0.5f * (lo + hi);
        int cnt = 0;
        for (uint g = sink_groups + tid; g < local_start; g += tg_size) {
            if (row[g] >= mid) ++cnt;
        }
        s_idx[tid] = cnt;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 128u; s > 0u; s >>= 1) {
            if (tid < s) s_idx[tid] += s_idx[tid + s];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (s_idx[0] >= rem_budget) lo = mid;
        else hi = mid;
    }
    float thresh = lo;

    if (tid == 0u) {
        uint wp = 0u;
        for (uint g = 0u; g < sink_groups && wp < p.group_budget; ++g) out[wp++] = int(g);
        for (uint g = local_start; g < complete_groups && wp < p.group_budget; ++g) out[wp++] = int(g);
        for (int g = int(local_start) - 1; g >= int(sink_groups) && wp < p.group_budget; --g) {
            if (row[g] > thresh) out[wp++] = g;
        }
        for (int g = int(local_start) - 1; g >= int(sink_groups) && wp < p.group_budget; --g) {
            if (row[g] == thresh) out[wp++] = g;
        }
        while (wp < p.group_budget) out[wp++] = -1;
    }
}

struct Q4SparseAttnParams {
    uint T;
    uint start_pos;
    uint Hq;
    uint Hkv;
    uint head_dim;
    uint compress_ratio;
    uint group_budget;
    uint use_sparse;
};

// Grid: (T, Hq), TG: head_dim (256)
kernel void qwen4_sparse_attn_kernel(
    device const bfloat* q           [[buffer(0)]],
    device const bfloat* gate        [[buffer(1)]],
    device const bfloat* k_cache     [[buffer(2)]],
    device const bfloat* v_cache     [[buffer(3)]],
    device const int* selected_groups [[buffer(4)]],
    device bfloat* out               [[buffer(5)]],
    constant Q4SparseAttnParams& p   [[buffer(6)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint d                           [[thread_index_in_threadgroup]],
    uint2 tg_size2                   [[threads_per_threadgroup]])
{
    uint tg_size = tg_size2.x;
    uint t = tgid.x;
    uint hq = tgid.y;
    uint hkv = hq / (p.Hq / p.Hkv);
    uint pos = p.start_pos + t;
    float scale = rsqrt(float(p.head_dim));

    long q_base = (long(t) * long(p.Hq) + long(hq)) * long(p.head_dim);
    float q_val = float(q[q_base + d]) * scale;

    threadgroup float smem[32];
    float m_i = -FLT_MAX;
    float l_i = 0.0f;
    float acc = 0.0f;

    if (p.use_sparse == 0u || (pos + 1u) <= p.group_budget * p.compress_ratio) {
        for (uint kv_pos = 0u; kv_pos <= pos; ++kv_pos) {
            long kv_base = (long(kv_pos) * long(p.Hkv) + long(hkv)) * long(p.head_dim);
            float k_val = float(k_cache[kv_base + d]);
            float score = q4_tg_reduce_sum(q_val * k_val, d, tg_size, smem);
            float m_new = max(m_i, score);
            float alpha = (m_i > -1e30f) ? exp(m_i - m_new) : 0.0f;
            float pr = exp(score - m_new);
            l_i = l_i * alpha + pr;
            acc = acc * alpha + pr * float(v_cache[kv_base + d]);
            m_i = m_new;
        }
    } else {
        device const int* grps = selected_groups + long(t) * long(p.group_budget);
        for (uint gi = 0u; gi < p.group_budget; ++gi) {
            int g = grps[gi];
            if (g < 0) continue;
            uint base_p = uint(g) * p.compress_ratio;
            for (uint r = 0u; r < p.compress_ratio; ++r) {
                uint kv_pos = base_p + r;
                if (kv_pos <= pos) {
                    long kv_base = (long(kv_pos) * long(p.Hkv) + long(hkv)) * long(p.head_dim);
                    float k_val = float(k_cache[kv_base + d]);
                    float score = q4_tg_reduce_sum(q_val * k_val, d, tg_size, smem);
                    float m_new = max(m_i, score);
                    float alpha = (m_i > -1e30f) ? exp(m_i - m_new) : 0.0f;
                    float pr = exp(score - m_new);
                    l_i = l_i * alpha + pr;
                    acc = acc * alpha + pr * float(v_cache[kv_base + d]);
                    m_i = m_new;
                }
            }
        }
        uint complete_groups = (pos + 1u) / p.compress_ratio;
        uint tail_start = complete_groups * p.compress_ratio;
        for (uint kv_pos = tail_start; kv_pos <= pos; ++kv_pos) {
            long kv_base = (long(kv_pos) * long(p.Hkv) + long(hkv)) * long(p.head_dim);
            float k_val = float(k_cache[kv_base + d]);
            float score = q4_tg_reduce_sum(q_val * k_val, d, tg_size, smem);
            float m_new = max(m_i, score);
            float alpha = (m_i > -1e30f) ? exp(m_i - m_new) : 0.0f;
            float pr = exp(score - m_new);
            l_i = l_i * alpha + pr;
            acc = acc * alpha + pr * float(v_cache[kv_base + d]);
            m_i = m_new;
        }
    }

    float o_val = (l_i > 0.0f) ? (acc / l_i) : 0.0f;
    float g_val = q4_sigmoid(float(gate[q_base + d]));
    out[q_base + d] = bfloat(o_val * g_val);
}

// ---------------------------------------------------------------------------
// 6. MoE Router (E=256, top-8, softmax + norm_topk_prob)
// ---------------------------------------------------------------------------
struct Q4MoeRouterParams {
    uint E;
    uint K;
    uint norm_topk_prob;
};

// Grid: (T, 1), TG: 256
kernel void qwen4_moe_router_kernel(
    device const bfloat* logits    [[buffer(0)]],
    device int* topk_ids           [[buffer(1)]],
    device float* topk_weights     [[buffer(2)]],
    constant Q4MoeRouterParams& p  [[buffer(3)]],
    uint tgid                      [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint tg_size                   [[threads_per_threadgroup]])
{
    uint t = tgid;
    threadgroup float s_prob[256];
    threadgroup float smem[32];

    float val = (tid < p.E) ? float(logits[long(t) * long(p.E) + long(tid)]) : -FLT_MAX;
    s_prob[tid] = val;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128u; s > 0u; s >>= 1) {
        if (tid < s && s_prob[tid + s] > s_prob[tid]) s_prob[tid] = s_prob[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float max_v = s_prob[0];
    float ex = (tid < p.E) ? exp(val - max_v) : 0.0f;
    float sum_ex = q4_tg_reduce_sum(ex, tid, tg_size, smem);
    s_prob[tid] = ex / sum_ex;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float wsum = 0.0f;
        for (uint k = 0u; k < p.K; ++k) {
            float best_v = -1.0f;
            int best_i = 0;
            for (uint e = 0u; e < p.E; ++e) {
                if (s_prob[e] > best_v) {
                    best_v = s_prob[e];
                    best_i = int(e);
                }
            }
            topk_ids[t * p.K + k] = best_i;
            topk_weights[t * p.K + k] = best_v;
            wsum += best_v;
            s_prob[best_i] = -2.0f;
        }
        if (p.norm_topk_prob != 0u && wsum > 0.0f) {
            for (uint k = 0u; k < p.K; ++k) topk_weights[t * p.K + k] /= wsum;
        }
    }
}

// ---------------------------------------------------------------------------
// 7. ModelOpt NVFP4 MoE (group_size=16) + SwiGLU + Gated Shared Expert
// ---------------------------------------------------------------------------
struct Q4MoeNvfp4Params {
    uint D;
    uint inter;
    uint K;
    uint e_count;
};

inline float q4_nvfp4_dot16(uint2 b2, float4 x0, float4 x1, float4 x2, float4 x3) {
    uint w0 = b2.x;
    uint w1 = b2.y;
    float s = fma(x0.x, kQ4E2M1Lut[w0 & 0xFu],
              fma(x0.y, kQ4E2M1Lut[(w0 >> 4) & 0xFu],
              fma(x0.z, kQ4E2M1Lut[(w0 >> 8) & 0xFu],
                  x0.w * kQ4E2M1Lut[(w0 >> 12) & 0xFu])));
    s = fma(x1.x, kQ4E2M1Lut[(w0 >> 16) & 0xFu],
        fma(x1.y, kQ4E2M1Lut[(w0 >> 20) & 0xFu],
        fma(x1.z, kQ4E2M1Lut[(w0 >> 24) & 0xFu],
        fma(x1.w, kQ4E2M1Lut[(w0 >> 28) & 0xFu], s))));
    s = fma(x2.x, kQ4E2M1Lut[w1 & 0xFu],
        fma(x2.y, kQ4E2M1Lut[(w1 >> 4) & 0xFu],
        fma(x2.z, kQ4E2M1Lut[(w1 >> 8) & 0xFu],
        fma(x2.w, kQ4E2M1Lut[(w1 >> 12) & 0xFu], s))));
    s = fma(x3.x, kQ4E2M1Lut[(w1 >> 16) & 0xFu],
        fma(x3.y, kQ4E2M1Lut[(w1 >> 20) & 0xFu],
        fma(x3.z, kQ4E2M1Lut[(w1 >> 24) & 0xFu],
        fma(x3.w, kQ4E2M1Lut[(w1 >> 28) & 0xFu], s))));
    return s;
}

// Pass 1 (2-row reuse): gate & up + SiLU -> act_buf[t * K + k, inter]
// Grid: (T * K, (inter + 7) / 8), TG: 128 (4 simdgroups, 2 output rows per simdgroup)
kernel void qwen4_moe_nvfp4_gate_up_2row_kernel(
    device const bfloat* x          [[buffer(0)]],
    device const int* topk_ids      [[buffer(1)]],
    device const uchar* w_gate      [[buffer(2)]],
    device const uchar* w_gate_sc   [[buffer(3)]],
    device const float* w_gate_gs   [[buffer(4)]],
    device const uchar* w_up        [[buffer(5)]],
    device const uchar* w_up_sc     [[buffer(6)]],
    device const float* w_up_gs     [[buffer(7)]],
    device bfloat* act_buf          [[buffer(8)]],
    constant Q4MoeNvfp4Params& p    [[buffer(9)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint sg_id                      [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]])
{
    uint tk = tgid.x;
    uint t = tk / p.K;
    int e = topk_ids[tk];
    if (e < 0 || uint(e) >= p.e_count) return;
    uint row0 = tgid.y * 8u + sg_id * 2u;
    if (row0 >= p.inter) return;
    uint row1 = row0 + 1u;
    bool has1 = (row1 < p.inter);

    long w_stride_row = long(p.D) / 2L;
    long sc_stride_row = long(p.D) / 16L;
    long base_w0 = (long(e) * long(p.inter) + long(row0)) * w_stride_row;
    long base_sc0 = (long(e) * long(p.inter) + long(row0)) * sc_stride_row;

    device const uint2* wg0 = reinterpret_cast<device const uint2*>(w_gate + base_w0);
    device const uchar* wg_sc0 = w_gate_sc + base_sc0;
    device const uint2* wu0 = reinterpret_cast<device const uint2*>(w_up + base_w0);
    device const uchar* wu_sc0 = w_up_sc + base_sc0;

    device const uint2* wg1 = has1 ? reinterpret_cast<device const uint2*>(w_gate + base_w0 + w_stride_row) : wg0;
    device const uchar* wg_sc1 = has1 ? (w_gate_sc + base_sc0 + sc_stride_row) : wg_sc0;
    device const uint2* wu1 = has1 ? reinterpret_cast<device const uint2*>(w_up + base_w0 + w_stride_row) : wu0;
    device const uchar* wu_sc1 = has1 ? (w_up_sc + base_sc0 + sc_stride_row) : wu_sc0;

    device const bfloat4* x4 = reinterpret_cast<device const bfloat4*>(x + long(t) * long(p.D));

    float acc_g0 = 0.0f, acc_u0 = 0.0f;
    float acc_g1 = 0.0f, acc_u1 = 0.0f;
    uint num_groups = p.D >> 4;
    for (uint g = lane; g < num_groups; g += 32u) {
        float4 xv0 = float4(x4[g * 4u + 0u]);
        float4 xv1 = float4(x4[g * 4u + 1u]);
        float4 xv2 = float4(x4[g * 4u + 2u]);
        float4 xv3 = float4(x4[g * 4u + 3u]);

        acc_g0 = fma(q4_nvfp4_dot16(wg0[g], xv0, xv1, xv2, xv3), kQ4E4M3Lut[wg_sc0[g]], acc_g0);
        acc_u0 = fma(q4_nvfp4_dot16(wu0[g], xv0, xv1, xv2, xv3), kQ4E4M3Lut[wu_sc0[g]], acc_u0);
        if (has1) {
            acc_g1 = fma(q4_nvfp4_dot16(wg1[g], xv0, xv1, xv2, xv3), kQ4E4M3Lut[wg_sc1[g]], acc_g1);
            acc_u1 = fma(q4_nvfp4_dot16(wu1[g], xv0, xv1, xv2, xv3), kQ4E4M3Lut[wu_sc1[g]], acc_u1);
        }
    }
    float gs_g = w_gate_gs[e];
    float gs_u = w_up_gs[e];
    acc_g0 = simd_sum(acc_g0) * gs_g;
    acc_u0 = simd_sum(acc_u0) * gs_u;
    if (has1) {
        acc_g1 = simd_sum(acc_g1) * gs_g;
        acc_u1 = simd_sum(acc_u1) * gs_u;
    }
    if (lane == 0u) {
        long out_base = long(tk) * long(p.inter);
        act_buf[out_base + long(row0)] = bfloat(q4_silu(acc_g0) * acc_u0);
        if (has1) act_buf[out_base + long(row1)] = bfloat(q4_silu(acc_g1) * acc_u1);
    }
}

// Pass 2 (2-row reuse): down_proj weighted sum across K experts -> out[t, D]
// Grid: (T, (D + 7) / 8), TG: 128 (4 simdgroups, 2 output dims per simdgroup)
kernel void qwen4_moe_nvfp4_down_2row_kernel(
    device const bfloat* act_buf      [[buffer(0)]],
    device const int* topk_ids        [[buffer(1)]],
    device const float* topk_weights  [[buffer(2)]],
    device const uchar* w_down        [[buffer(3)]],
    device const uchar* w_down_sc     [[buffer(4)]],
    device const float* w_down_gs     [[buffer(5)]],
    device bfloat* out                [[buffer(6)]],
    constant Q4MoeNvfp4Params& p      [[buffer(7)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint sg_id                        [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]])
{
    uint t = tgid.x;
    uint d0 = tgid.y * 8u + sg_id * 2u;
    if (d0 >= p.D) return;
    uint d1 = d0 + 1u;
    bool has1 = (d1 < p.D);

    long w_stride_row = long(p.inter) / 2L;
    long sc_stride_row = long(p.inter) / 16L;
    uint num_groups = p.inter >> 4;

    float tot0 = 0.0f;
    float tot1 = 0.0f;
    for (uint k = 0u; k < p.K; ++k) {
        uint tk = t * p.K + k;
        int e = topk_ids[tk];
        if (e < 0 || uint(e) >= p.e_count) continue;
        float w_eff = w_down_gs[e] * topk_weights[tk];
        device const bfloat4* a4 = reinterpret_cast<device const bfloat4*>(act_buf + long(tk) * long(p.inter));
        long base_w0 = (long(e) * long(p.D) + long(d0)) * w_stride_row;
        long base_sc0 = (long(e) * long(p.D) + long(d0)) * sc_stride_row;
        device const uint2* wd0 = reinterpret_cast<device const uint2*>(w_down + base_w0);
        device const uchar* wd_sc0 = w_down_sc + base_sc0;
        device const uint2* wd1 = has1 ? reinterpret_cast<device const uint2*>(w_down + base_w0 + w_stride_row) : wd0;
        device const uchar* wd_sc1 = has1 ? (w_down_sc + base_sc0 + sc_stride_row) : wd_sc0;

        float acc0 = 0.0f;
        float acc1 = 0.0f;
        for (uint g = lane; g < num_groups; g += 32u) {
            float4 av0 = float4(a4[g * 4u + 0u]);
            float4 av1 = float4(a4[g * 4u + 1u]);
            float4 av2 = float4(a4[g * 4u + 2u]);
            float4 av3 = float4(a4[g * 4u + 3u]);
            acc0 = fma(q4_nvfp4_dot16(wd0[g], av0, av1, av2, av3), kQ4E4M3Lut[wd_sc0[g]], acc0);
            if (has1) {
                acc1 = fma(q4_nvfp4_dot16(wd1[g], av0, av1, av2, av3), kQ4E4M3Lut[wd_sc1[g]], acc1);
            }
        }
        tot0 = fma(simd_sum(acc0), w_eff, tot0);
        if (has1) tot1 = fma(simd_sum(acc1), w_eff, tot1);
    }
    if (lane == 0u) {
        long out_base = long(t) * long(p.D);
        out[out_base + long(d0)] = bfloat(tot0);
        if (has1) out[out_base + long(d1)] = bfloat(tot1);
    }
}

// Pass 1: gate & up + SiLU -> act_buf[t * K + k, inter]
// Grid: (T * K, (inter + 3) / 4), TG: 128 (4 simdgroups, 1 simdgroup per output row)
kernel void qwen4_moe_nvfp4_gate_up_kernel(
    device const bfloat* x          [[buffer(0)]],
    device const int* topk_ids      [[buffer(1)]],
    device const uchar* w_gate      [[buffer(2)]],
    device const uchar* w_gate_sc   [[buffer(3)]],
    device const float* w_gate_gs   [[buffer(4)]],
    device const uchar* w_up        [[buffer(5)]],
    device const uchar* w_up_sc     [[buffer(6)]],
    device const float* w_up_gs     [[buffer(7)]],
    device bfloat* act_buf          [[buffer(8)]],
    constant Q4MoeNvfp4Params& p    [[buffer(9)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint sg_id                      [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]])
{
    uint tk = tgid.x;
    uint t = tk / p.K;
    int e = topk_ids[tk];
    if (e < 0 || uint(e) >= p.e_count) return;
    uint row = tgid.y * 4u + sg_id;
    if (row >= p.inter) return;

    long w_stride_row = long(p.D) / 2L;
    long sc_stride_row = long(p.D) / 16L;
    long e_w_off = (long(e) * long(p.inter) + long(row)) * w_stride_row;
    long e_sc_off = (long(e) * long(p.inter) + long(row)) * sc_stride_row;

    device const uint2* wg2 = reinterpret_cast<device const uint2*>(w_gate + e_w_off);
    device const uchar* wg_sc = w_gate_sc + e_sc_off;
    device const uint2* wu2 = reinterpret_cast<device const uint2*>(w_up + e_w_off);
    device const uchar* wu_sc = w_up_sc + e_sc_off;
    device const bfloat4* x4 = reinterpret_cast<device const bfloat4*>(x + long(t) * long(p.D));

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    uint num_groups = p.D >> 4;
    for (uint g = lane; g < num_groups; g += 32u) {
        float sg = q4_fp8_e4m3_to_f32(wg_sc[g]);
        float su = q4_fp8_e4m3_to_f32(wu_sc[g]);
        uint2 bg2 = wg2[g];
        uint2 bu2 = wu2[g];

        float4 xv0 = float4(x4[g * 4u + 0u]);
        float4 xv1 = float4(x4[g * 4u + 1u]);
        float4 xv2 = float4(x4[g * 4u + 2u]);
        float4 xv3 = float4(x4[g * 4u + 3u]);

        uint gw = bg2.x;
        uint uw = bu2.x;
        float lg = xv0.x * q4_e2m1_to_f32(gw & 0xFu)        + xv0.y * q4_e2m1_to_f32((gw >> 4) & 0xFu)
                 + xv0.z * q4_e2m1_to_f32((gw >> 8) & 0xFu)  + xv0.w * q4_e2m1_to_f32((gw >> 12) & 0xFu)
                 + xv1.x * q4_e2m1_to_f32((gw >> 16) & 0xFu) + xv1.y * q4_e2m1_to_f32((gw >> 20) & 0xFu)
                 + xv1.z * q4_e2m1_to_f32((gw >> 24) & 0xFu) + xv1.w * q4_e2m1_to_f32((gw >> 28) & 0xFu);
        float lu = xv0.x * q4_e2m1_to_f32(uw & 0xFu)        + xv0.y * q4_e2m1_to_f32((uw >> 4) & 0xFu)
                 + xv0.z * q4_e2m1_to_f32((uw >> 8) & 0xFu)  + xv0.w * q4_e2m1_to_f32((uw >> 12) & 0xFu)
                 + xv1.x * q4_e2m1_to_f32((uw >> 16) & 0xFu) + xv1.y * q4_e2m1_to_f32((uw >> 20) & 0xFu)
                 + xv1.z * q4_e2m1_to_f32((uw >> 24) & 0xFu) + xv1.w * q4_e2m1_to_f32((uw >> 28) & 0xFu);

        gw = bg2.y;
        uw = bu2.y;
        lg += xv2.x * q4_e2m1_to_f32(gw & 0xFu)        + xv2.y * q4_e2m1_to_f32((gw >> 4) & 0xFu)
            + xv2.z * q4_e2m1_to_f32((gw >> 8) & 0xFu)  + xv2.w * q4_e2m1_to_f32((gw >> 12) & 0xFu)
            + xv3.x * q4_e2m1_to_f32((gw >> 16) & 0xFu) + xv3.y * q4_e2m1_to_f32((gw >> 20) & 0xFu)
            + xv3.z * q4_e2m1_to_f32((gw >> 24) & 0xFu) + xv3.w * q4_e2m1_to_f32((gw >> 28) & 0xFu);
        lu += xv2.x * q4_e2m1_to_f32(uw & 0xFu)        + xv2.y * q4_e2m1_to_f32((uw >> 4) & 0xFu)
            + xv2.z * q4_e2m1_to_f32((uw >> 8) & 0xFu)  + xv2.w * q4_e2m1_to_f32((uw >> 12) & 0xFu)
            + xv3.x * q4_e2m1_to_f32((uw >> 16) & 0xFu) + xv3.y * q4_e2m1_to_f32((uw >> 20) & 0xFu)
            + xv3.z * q4_e2m1_to_f32((uw >> 24) & 0xFu) + xv3.w * q4_e2m1_to_f32((uw >> 28) & 0xFu);

        acc_g = fma(lg, sg, acc_g);
        acc_u = fma(lu, su, acc_u);
    }
    acc_g = simd_sum(acc_g) * w_gate_gs[e];
    acc_u = simd_sum(acc_u) * w_up_gs[e];
    if (lane == 0u) {
        act_buf[long(tk) * long(p.inter) + long(row)] = bfloat(q4_silu(acc_g) * acc_u);
    }
}

// Pass 2: down_proj weighted sum across K experts -> out[t, D]
// Grid: (T, (D + 3) / 4), TG: 128 (4 simdgroups, 1 simdgroup per output dim d)
kernel void qwen4_moe_nvfp4_down_kernel(
    device const bfloat* act_buf      [[buffer(0)]],
    device const int* topk_ids        [[buffer(1)]],
    device const float* topk_weights  [[buffer(2)]],
    device const uchar* w_down        [[buffer(3)]],
    device const uchar* w_down_sc     [[buffer(4)]],
    device const float* w_down_gs     [[buffer(5)]],
    device bfloat* out                [[buffer(6)]],
    constant Q4MoeNvfp4Params& p      [[buffer(7)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint sg_id                        [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]])
{
    uint t = tgid.x;
    uint d = tgid.y * 4u + sg_id;
    if (d >= p.D) return;

    long w_stride_row = long(p.inter) / 2L;
    long sc_stride_row = long(p.inter) / 16L;
    uint num_groups = p.inter >> 4;

    float total = 0.0f;
    for (uint k = 0u; k < p.K; ++k) {
        uint tk = t * p.K + k;
        int e = topk_ids[tk];
        if (e < 0 || uint(e) >= p.e_count) continue;
        float rw = topk_weights[tk];
        device const bfloat4* a4 = reinterpret_cast<device const bfloat4*>(act_buf + long(tk) * long(p.inter));
        long e_w_off = (long(e) * long(p.D) + long(d)) * w_stride_row;
        long e_sc_off = (long(e) * long(p.D) + long(d)) * sc_stride_row;
        device const uint2* wd2 = reinterpret_cast<device const uint2*>(w_down + e_w_off);
        device const uchar* wd_sc = w_down_sc + e_sc_off;

        float acc = 0.0f;
        for (uint g = lane; g < num_groups; g += 32u) {
            float sd = q4_fp8_e4m3_to_f32(wd_sc[g]);
            uint2 bd2 = wd2[g];
            float4 av0 = float4(a4[g * 4u + 0u]);
            float4 av1 = float4(a4[g * 4u + 1u]);
            float4 av2 = float4(a4[g * 4u + 2u]);
            float4 av3 = float4(a4[g * 4u + 3u]);

            uint dw = bd2.x;
            float ld = av0.x * q4_e2m1_to_f32(dw & 0xFu)        + av0.y * q4_e2m1_to_f32((dw >> 4) & 0xFu)
                     + av0.z * q4_e2m1_to_f32((dw >> 8) & 0xFu)  + av0.w * q4_e2m1_to_f32((dw >> 12) & 0xFu)
                     + av1.x * q4_e2m1_to_f32((dw >> 16) & 0xFu) + av1.y * q4_e2m1_to_f32((dw >> 20) & 0xFu)
                     + av1.z * q4_e2m1_to_f32((dw >> 24) & 0xFu) + av1.w * q4_e2m1_to_f32((dw >> 28) & 0xFu);
            dw = bd2.y;
            ld += av2.x * q4_e2m1_to_f32(dw & 0xFu)        + av2.y * q4_e2m1_to_f32((dw >> 4) & 0xFu)
                + av2.z * q4_e2m1_to_f32((dw >> 8) & 0xFu)  + av2.w * q4_e2m1_to_f32((dw >> 12) & 0xFu)
                + av3.x * q4_e2m1_to_f32((dw >> 16) & 0xFu) + av3.y * q4_e2m1_to_f32((dw >> 20) & 0xFu)
                + av3.z * q4_e2m1_to_f32((dw >> 24) & 0xFu) + av3.w * q4_e2m1_to_f32((dw >> 28) & 0xFu);
            acc = fma(ld, sd, acc);
        }
        acc = simd_sum(acc) * w_down_gs[e];
        total = fma(acc, rw, total);
    }
    if (lane == 0u) {
        out[long(t) * long(p.D) + long(d)] = bfloat(total);
    }
}

// ---------------------------------------------------------------------------
// 7b. Q2_G32_SYM_FP8 MoE (group_size=32, 2.25 bpw, Lloyd-Max 4-level LUT)
// ---------------------------------------------------------------------------
// Pass 1: gate & up + SiLU -> act_buf[t * K + k, inter]
// Grid: (T * K, (inter + 3) / 4), TG: 128 (4 simdgroups, 1 simdgroup per output row)
kernel void qwen4_moe_q2_gate_up_kernel(
    device const bfloat* x          [[buffer(0)]],
    device const int* topk_ids      [[buffer(1)]],
    device const uchar* w_gate      [[buffer(2)]],
    device const uchar* w_gate_sc   [[buffer(3)]],
    device const float* w_gate_gs   [[buffer(4)]],
    device const uchar* w_up        [[buffer(5)]],
    device const uchar* w_up_sc     [[buffer(6)]],
    device const float* w_up_gs     [[buffer(7)]],
    device bfloat* act_buf          [[buffer(8)]],
    constant Q4MoeNvfp4Params& p    [[buffer(9)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint sg_id                      [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]])
{
    uint tk = tgid.x;
    uint t = tk / p.K;
    int e = topk_ids[tk];
    if (e < 0 || uint(e) >= p.e_count) return;
    uint row = tgid.y * 4u + sg_id;
    if (row >= p.inter) return;

    long w_stride_row = long(p.D >> 2);
    long sc_stride_row = long(p.D >> 5);
    long e_w_off = (long(e) * long(p.inter) + long(row)) * w_stride_row;
    long e_sc_off = (long(e) * long(p.inter) + long(row)) * sc_stride_row;

    device const uint2* wg2 = reinterpret_cast<device const uint2*>(w_gate + e_w_off);
    device const uchar* wg_sc = w_gate_sc + e_sc_off;
    device const uint2* wu2 = reinterpret_cast<device const uint2*>(w_up + e_w_off);
    device const uchar* wu_sc = w_up_sc + e_sc_off;
    device const bfloat4* x4 = reinterpret_cast<device const bfloat4*>(x + long(t) * long(p.D));

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    uint num_groups = p.D >> 5;
    for (uint g = lane; g < num_groups; g += 32u) {
        float sg = q4_fp8_e4m3_to_f32(wg_sc[g]);
        float su = q4_fp8_e4m3_to_f32(wu_sc[g]);
        uint2 bg2 = wg2[g];
        uint2 bu2 = wu2[g];

        float4 xv0 = float4(x4[g * 8u + 0u]);
        float4 xv1 = float4(x4[g * 8u + 1u]);
        float4 xv2 = float4(x4[g * 8u + 2u]);
        float4 xv3 = float4(x4[g * 8u + 3u]);
        float4 xv4 = float4(x4[g * 8u + 4u]);
        float4 xv5 = float4(x4[g * 8u + 5u]);
        float4 xv6 = float4(x4[g * 8u + 6u]);
        float4 xv7 = float4(x4[g * 8u + 7u]);

        float lg = q4_q2_dot16(bg2.x, xv0, xv1, xv2, xv3)
                 + q4_q2_dot16(bg2.y, xv4, xv5, xv6, xv7);
        float lu = q4_q2_dot16(bu2.x, xv0, xv1, xv2, xv3)
                 + q4_q2_dot16(bu2.y, xv4, xv5, xv6, xv7);

        acc_g = fma(lg, sg, acc_g);
        acc_u = fma(lu, su, acc_u);
    }
    acc_g = simd_sum(acc_g) * w_gate_gs[e];
    acc_u = simd_sum(acc_u) * w_up_gs[e];
    if (lane == 0u) {
        act_buf[long(tk) * long(p.inter) + long(row)] = bfloat(q4_silu(acc_g) * acc_u);
    }
}

// Pass 2: down_proj weighted sum across K experts -> out[t, D]
// Grid: (T, (D + 3) / 4), TG: 128 (4 simdgroups, 1 simdgroup per output dim d)
kernel void qwen4_moe_q2_down_kernel(
    device const bfloat* act_buf      [[buffer(0)]],
    device const int* topk_ids        [[buffer(1)]],
    device const float* topk_weights  [[buffer(2)]],
    device const uchar* w_down        [[buffer(3)]],
    device const uchar* w_down_sc     [[buffer(4)]],
    device const float* w_down_gs     [[buffer(5)]],
    device bfloat* out                [[buffer(6)]],
    constant Q4MoeNvfp4Params& p      [[buffer(7)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint sg_id                        [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]])
{
    uint t = tgid.x;
    uint d = tgid.y * 4u + sg_id;
    if (d >= p.D) return;

    long w_stride_row = long(p.inter >> 2);
    long sc_stride_row = long(p.inter >> 5);
    uint num_groups = p.inter >> 5;

    float total = 0.0f;
    for (uint k = 0u; k < p.K; ++k) {
        uint tk = t * p.K + k;
        int e = topk_ids[tk];
        if (e < 0 || uint(e) >= p.e_count) continue;
        float rw = topk_weights[tk];
        device const bfloat4* a4 = reinterpret_cast<device const bfloat4*>(act_buf + long(tk) * long(p.inter));
        long e_w_off = (long(e) * long(p.D) + long(d)) * w_stride_row;
        long e_sc_off = (long(e) * long(p.D) + long(d)) * sc_stride_row;
        device const uint2* wd2 = reinterpret_cast<device const uint2*>(w_down + e_w_off);
        device const uchar* wd_sc = w_down_sc + e_sc_off;

        float acc = 0.0f;
        for (uint g = lane; g < num_groups; g += 32u) {
            float sd = q4_fp8_e4m3_to_f32(wd_sc[g]);
            uint2 bd2 = wd2[g];
            float4 av0 = float4(a4[g * 8u + 0u]);
            float4 av1 = float4(a4[g * 8u + 1u]);
            float4 av2 = float4(a4[g * 8u + 2u]);
            float4 av3 = float4(a4[g * 8u + 3u]);
            float4 av4 = float4(a4[g * 8u + 4u]);
            float4 av5 = float4(a4[g * 8u + 5u]);
            float4 av6 = float4(a4[g * 8u + 6u]);
            float4 av7 = float4(a4[g * 8u + 7u]);

            float ld = q4_q2_dot16(bd2.x, av0, av1, av2, av3)
                     + q4_q2_dot16(bd2.y, av4, av5, av6, av7);
            acc = fma(ld, sd, acc);
        }
        acc = simd_sum(acc) * w_down_gs[e];
        total = fma(acc, rw, total);
    }
    if (lane == 0u) {
        out[long(t) * long(p.D) + long(d)] = bfloat(total);
    }
}

kernel void qwen4_swiglu_kernel(
    device const bfloat* gate [[buffer(0)]],
    device const bfloat* up   [[buffer(1)]],
    device bfloat* out        [[buffer(2)]],
    constant Q4ElemParams& p  [[buffer(3)]],
    uint gid                  [[thread_position_in_grid]])
{
    if (gid < p.n) {
        out[gid] = bfloat(q4_silu(float(gate[gid])) * float(up[gid]));
    }
}

struct Q4AddGatedSharedParams {
    uint T;
    uint D;
};

kernel void qwen4_add_gated_shared_kernel(
    device bfloat* moe_out               [[buffer(0)]],
    device const bfloat* shared_out      [[buffer(1)]],
    device const bfloat* shared_glogit   [[buffer(2)]],
    constant Q4AddGatedSharedParams& p   [[buffer(3)]],
    uint gid                             [[thread_position_in_grid]])
{
    if (gid >= p.T * p.D) return;
    uint t = gid / p.D;
    float g = q4_sigmoid(float(shared_glogit[t]));
    moe_out[gid] = bfloat(float(moe_out[gid]) + g * float(shared_out[gid]));
}

// ---------------------------------------------------------------------------
// 8. Two-Stage Argmax over [V] BF16 Logits
// ---------------------------------------------------------------------------
struct Q4ArgmaxParams {
    uint V;
    uint num_blocks;
};

kernel void qwen4_argmax_stage1_kernel(
    device const bfloat* logits [[buffer(0)]],
    device float* partial_vals  [[buffer(1)]],
    device int* partial_idxs    [[buffer(2)]],
    constant Q4ArgmaxParams& p  [[buffer(3)]],
    uint tgid                   [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint tg_size                [[threads_per_threadgroup]])
{
    threadgroup float s_v[256];
    threadgroup int s_i[256];

    float best_v = -FLT_MAX;
    int best_i = 0;
    uint stride = p.num_blocks * tg_size;
    for (uint idx = tgid * tg_size + tid; idx < p.V; idx += stride) {
        float v = float(logits[idx]);
        if (v > best_v || (v == best_v && int(idx) < best_i)) {
            best_v = v;
            best_i = int(idx);
        }
    }
    s_v[tid] = best_v;
    s_i[tid] = best_i;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1; s > 0u; s >>= 1) {
        if (tid < s) {
            float ov = s_v[tid + s];
            int oi = s_i[tid + s];
            if (ov > s_v[tid] || (ov == s_v[tid] && oi < s_i[tid])) {
                s_v[tid] = ov;
                s_i[tid] = oi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        partial_vals[tgid] = s_v[0];
        partial_idxs[tgid] = s_i[0];
    }
}

kernel void qwen4_argmax_stage2_kernel(
    device const float* partial_vals [[buffer(0)]],
    device const int* partial_idxs   [[buffer(1)]],
    device int* out_id               [[buffer(2)]],
    constant Q4ArgmaxParams& p       [[buffer(3)]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint tg_size                     [[threads_per_threadgroup]])
{
    threadgroup float s_v[256];
    threadgroup int s_i[256];

    if (tid < p.num_blocks) {
        s_v[tid] = partial_vals[tid];
        s_i[tid] = partial_idxs[tid];
    } else {
        s_v[tid] = -FLT_MAX;
        s_i[tid] = 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1; s > 0u; s >>= 1) {
        if (tid < s) {
            float ov = s_v[tid + s];
            int oi = s_i[tid + s];
            if (ov > s_v[tid] || (ov == s_v[tid] && oi < s_i[tid])) {
                s_v[tid] = ov;
                s_i[tid] = oi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        out_id[0] = s_i[0];
    }
}
