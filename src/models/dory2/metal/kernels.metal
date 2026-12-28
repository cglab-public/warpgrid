#include <metal_stdlib>
#if __METAL_VERSION__ >= 400
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
#endif
using namespace metal;

struct Dory2LinearParams {
    uint T;
    uint N;
    uint K;
    uint has_bias;
    uint apply_relu2;
    uint out_fp32;
    float scale2;
    uint out_stride;
    uint out_col_off;
    uint has_gate;
    uint add_residual;
};

struct Dory2NormParams {
    uint T;
    uint D;
    float eps;
};

struct Dory2GroupNormParams {
    uint T;
    uint D;
    uint group_size;
    float eps;
};

struct Dory2ConvParams {
    uint T;
    uint C;
    uint K;
    uint is_batch;
    uint slot_stride;
};

struct Dory2GdpParams {
    uint T;
    uint M;
    uint H;
    uint HV;
    uint K;
    uint V;
    uint is_batch;
    uint slot_stride;
};

struct Dory2KvWriteParams {
    uint T;
    uint n_kv_heads;
    uint head_dim;
    uint start_pos;
    uint max_seq;
    uint is_batch;
};

struct Dory2AttnParams {
    uint T;
    uint n_q_heads;
    uint n_kv_heads;
    uint head_dim;
    uint start_pos;
    uint max_seq;
    float scale;
    uint is_batch;
};

struct Dory2AttnSplitKParams {
    uint T;
    uint n_q_heads;
    uint n_kv_heads;
    uint head_dim;
    uint start_pos;
    uint n_splits;
    float scale;
    uint is_batch;
};

struct Dory2ElemParams {
    uint T;
    uint D;
};

struct Dory2ConcatParams {
    uint T;
    uint v_dim;
    uint k_dim;
    uint q_dim;
};

static inline float dory2_silu(float x) {
    return x / (1.0f + exp(-x));
}

static inline float dory2_sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

static inline float dory2_softplus(float x) {
    return (x <= 20.0f) ? log(1.0f + exp(x)) : x;
}

static inline float dory2_e4m3_to_f32_fast(uchar b) {
    uint u = uint(b);
    uint sign = (u & 0x80u) << 24u;
    uint exp_m = u & 0x7Fu;
    uint e = exp_m >> 3u;
    uint m = exp_m & 7u;
    float norm = as_type<float>(sign | ((e + 120u) << 23u) | (m << 20u));
    float sub = as_type<float>(sign | as_type<uint>(float(m) * 0.001953125f));
    float val = select(norm, sub, e == 0u);
    return select(val, 0.0f, exp_m == 0u || exp_m == 0x7Fu);
}

static inline float4 dory2_e4m3x4_to_f32(uchar4 b) {
    return float4(
        dory2_e4m3_to_f32_fast(b.x), dory2_e4m3_to_f32_fast(b.y),
        dory2_e4m3_to_f32_fast(b.z), dory2_e4m3_to_f32_fast(b.w));
}

static inline uchar dory2_f32_to_e4m3(float v) {
    uint sign = (v < 0.0f) ? 0x80u : 0u;
    float av = fabs(v);
    if (!(av > 0.0f)) return uchar(sign);
    if (av >= 448.0f) return uchar(sign | 0x7Eu);
    if (av < 0.015625f) {
        uint m = uint(rint(av * 512.0f));
        if (m >= 8u) return uchar(sign | 0x08u);
        return uchar(sign | m);
    }
    uint bits = as_type<uint>(av);
    int fexp = int((bits >> 23) & 0xFFu) - 127;
    uint fmant = bits & 0x7FFFFFu;
    int e4 = fexp + 7;
    uint m3 = (fmant + (1u << 19)) >> 20;
    if (m3 >= 8u) {
        m3 = 0u;
        e4 += 1;
    }
    if (e4 >= 15 && m3 >= 7u) return uchar(sign | 0x7Eu);
    if (e4 <= 0) return uchar(sign);
    return uchar(sign | (uint(e4) << 3) | (m3 & 0x7u));
}

constant float kDory2Fp8E4M3Lut[256] = {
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

static inline float dory2_ue8m0(uchar e) {
    if (e == 255u) return 0.0f;
    uint bits = uint(e) << 23u;
    return as_type<float>(bits);
}

constant float kDory2Fp4Lut[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

static inline float dory2_nvfp4_dot16(uint2 bw, float4 xv0, float4 xv1, float4 xv2, float4 xv3) {
    uint w0 = bw.x;
    uint w1 = bw.y;
    float4 f0 = float4(kDory2Fp4Lut[w0 & 0xFu],         kDory2Fp4Lut[(w0 >> 4u) & 0xFu],
                       kDory2Fp4Lut[(w0 >> 8u) & 0xFu],  kDory2Fp4Lut[(w0 >> 12u) & 0xFu]);
    float4 f1 = float4(kDory2Fp4Lut[(w0 >> 16u) & 0xFu], kDory2Fp4Lut[(w0 >> 20u) & 0xFu],
                       kDory2Fp4Lut[(w0 >> 24u) & 0xFu], kDory2Fp4Lut[(w0 >> 28u) & 0xFu]);
    float4 f2 = float4(kDory2Fp4Lut[w1 & 0xFu],         kDory2Fp4Lut[(w1 >> 4u) & 0xFu],
                       kDory2Fp4Lut[(w1 >> 8u) & 0xFu],  kDory2Fp4Lut[(w1 >> 12u) & 0xFu]);
    float4 f3 = float4(kDory2Fp4Lut[(w1 >> 16u) & 0xFu], kDory2Fp4Lut[(w1 >> 20u) & 0xFu],
                       kDory2Fp4Lut[(w1 >> 24u) & 0xFu], kDory2Fp4Lut[(w1 >> 28u) & 0xFu]);
    return dot(f0, xv0) + dot(f1, xv1) + dot(f2, xv2) + dot(f3, xv3);
}

static inline float dory2_mxfp8_dot8(uint2 bw, float4 xv0, float4 xv1) {
    uint w0 = bw.x;
    uint w1 = bw.y;
    float4 f0 = float4(kDory2Fp8E4M3Lut[w0 & 0xFFu],         kDory2Fp8E4M3Lut[(w0 >> 8u) & 0xFFu],
                       kDory2Fp8E4M3Lut[(w0 >> 16u) & 0xFFu], kDory2Fp8E4M3Lut[(w0 >> 24u) & 0xFFu]);
    float4 f1 = float4(kDory2Fp8E4M3Lut[w1 & 0xFFu],         kDory2Fp8E4M3Lut[(w1 >> 8u) & 0xFFu],
                       kDory2Fp8E4M3Lut[(w1 >> 16u) & 0xFFu], kDory2Fp8E4M3Lut[(w1 >> 24u) & 0xFFu]);
    return dot(f0, xv0) + dot(f1, xv1);
}

static inline void dory2_store_linear(
    float acc, uint n, uint t, constant Dory2LinearParams& p,
    device const bfloat* bias, device const bfloat* gate,
    device bfloat* Y_bf, device float* Y_f32)
{
    if (p.has_bias != 0u) acc += float(bias[n]);
    if (p.apply_relu2 != 0u) {
        acc = max(acc, 0.0f);
        acc *= acc;
    }
    if (p.has_gate != 0u) acc = float(bfloat(acc)) * float(gate[n]);
    uint stride = (p.out_stride != 0u) ? p.out_stride : p.N;
    long dst = long(t) * long(stride) + long(p.out_col_off + n);
    if (p.out_fp32 != 0u) {
        Y_f32[dst] = acc;
    } else if (p.add_residual != 0u) {
        Y_bf[dst] = bfloat(float(Y_bf[dst]) + acc);
    } else {
        Y_bf[dst] = bfloat(acc);
    }
}

static inline float dory2_tg_sum(float v, threadgroup float* scratch, uint tid, uint tg_size) {
    float s = simd_sum(v);
    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    if (lane == 0u) scratch[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint n_sg = (tg_size + 31u) >> 5u;
    float tot = (tid < n_sg) ? scratch[tid] : 0.0f;
    tot = simd_sum(tot);
    if (tid == 0u) scratch[0] = tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return scratch[0];
}

kernel void dory2_embed_rows(
    device const int* ids [[buffer(0)]],
    device const bfloat* table [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant Dory2ElemParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint d = gid.x;
    uint t = gid.y;
    if (d >= p.D || t >= p.T) return;
    int id = ids[t];
    out[long(t) * long(p.D) + long(d)] = table[long(id) * long(p.D) + long(d)];
}

kernel void dory2_copy2_bf16(
    device const bfloat* src [[buffer(0)]],
    device bfloat* dst0 [[buffer(1)]],
    device bfloat* dst1 [[buffer(2)]],
    constant Dory2ElemParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint d = gid.x;
    uint t = gid.y;
    if (d >= p.D || t >= p.T) return;
    long idx = long(t) * long(p.D) + long(d);
    bfloat v = src[idx];
    dst0[idx] = v;
    dst1[idx] = v;
}

kernel void dory2_add_copy_bf16(
    device const bfloat* a [[buffer(0)]],
    device const bfloat* b [[buffer(1)]],
    device bfloat* dst0 [[buffer(2)]],
    device bfloat* dst1 [[buffer(3)]],
    constant Dory2ElemParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint d = gid.x;
    uint t = gid.y;
    if (d >= p.D || t >= p.T) return;
    long idx = long(t) * long(p.D) + long(d);
    bfloat v = bfloat(float(a[idx]) + float(b[idx]));
    dst0[idx] = v;
    dst1[idx] = v;
}

kernel void dory2_argmax_f32(
    device const float* logits [[buffer(0)]],
    device int* out_ids [[buffer(1)]],
    constant Dory2ElemParams& p [[buffer(2)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    uint row = tgid;
    if (row >= p.T) return;
    device const float* lr = logits + long(row) * long(p.D);
    float best_v = -INFINITY;
    int best_i = 0;
    for (uint i = tid; i < p.D; i += tg_size) {
        float v = lr[i];
        if (v > best_v) {
            best_v = v;
            best_i = int(i);
        }
    }
    threadgroup float sv[32];
    threadgroup int si[32];
    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    for (uint off = 16u; off > 0u; off >>= 1u) {
        float ov = simd_shuffle_down(best_v, off);
        int oi = simd_shuffle_down(best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane == 0u) {
        sv[sg] = best_v;
        si[sg] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        uint n_sg = (tg_size + 31u) >> 5u;
        float v = (lane < n_sg) ? sv[lane] : -INFINITY;
        int idx = (lane < n_sg) ? si[lane] : 0;
        for (uint off = 16u; off > 0u; off >>= 1u) {
            float ov = simd_shuffle_down(v, off);
            int oi = simd_shuffle_down(idx, off);
            if (ov > v || (ov == v && oi < idx)) {
                v = ov;
                idx = oi;
            }
        }
        if (lane == 0u) out_ids[row] = idx;
    }
}

kernel void dory2_bf16_gemv_t1(
    device const bfloat* X [[buffer(0)]],
    device const bfloat* W [[buffer(1)]],
    device const bfloat* bias [[buffer(2)]],
    device bfloat* Y_bf [[buffer(3)]],
    device float* Y_f32 [[buffer(4)]],
    constant Dory2LinearParams& p [[buffer(5)]],
    device const bfloat* gate [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    uint n0 = (tgid * (tg_size >> 5u) + sgitg) * 2u;
    if (n0 >= p.N) return;
    bool ok1 = (n0 + 1u) < p.N;

    device const bfloat* w0 = W + long(n0) * long(p.K);
    device const bfloat* w1 = ok1 ? (w0 + long(p.K)) : w0;

    float acc0 = 0.0f, acc1 = 0.0f;
    uint k4 = p.K >> 2u;
    device const bfloat4* x4 = reinterpret_cast<device const bfloat4*>(X);
    device const bfloat4* w0_4 = reinterpret_cast<device const bfloat4*>(w0);
    device const bfloat4* w1_4 = reinterpret_cast<device const bfloat4*>(w1);

    for (uint i = lane; i < k4; i += 32u) {
        float4 xv = float4(x4[i]);
        acc0 += dot(xv, float4(w0_4[i]));
        if (ok1) acc1 += dot(xv, float4(w1_4[i]));
    }
    for (uint k = (k4 << 2u) + lane; k < p.K; k += 32u) {
        float xv = float(X[k]);
        acc0 = fma(xv, float(w0[k]), acc0);
        if (ok1) acc1 = fma(xv, float(w1[k]), acc1);
    }

    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);

    if (lane == 0u) {
        dory2_store_linear(acc0, n0, 0u, p, bias, gate, Y_bf, Y_f32);
        if (ok1) dory2_store_linear(acc1, n0 + 1u, 0u, p, bias, gate, Y_bf, Y_f32);
    }
}

kernel void dory2_bf16_gemm(
    device const bfloat* X [[buffer(0)]],
    device const bfloat* W [[buffer(1)]],
    device const bfloat* bias [[buffer(2)]],
    device bfloat* Y_bf [[buffer(3)]],
    device float* Y_f32 [[buffer(4)]],
    constant Dory2LinearParams& p [[buffer(5)]],
    device const bfloat* gate [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint n = tgid.x * 4u + sgitg;
    uint t0 = tgid.y * 4u;
    if (n >= p.N || t0 >= p.T) return;
    bool ok1 = (t0 + 1u) < p.T;
    bool ok2 = (t0 + 2u) < p.T;
    bool ok3 = (t0 + 3u) < p.T;

    device const bfloat* wr = W + long(n) * long(p.K);
    device const bfloat* x0 = X + long(t0) * long(p.K);
    device const bfloat* x1 = ok1 ? (x0 + long(p.K)) : x0;
    device const bfloat* x2 = ok2 ? (x0 + 2L * long(p.K)) : x0;
    device const bfloat* x3 = ok3 ? (x0 + 3L * long(p.K)) : x0;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    uint k4 = p.K >> 2u;
    device const bfloat4* w4 = reinterpret_cast<device const bfloat4*>(wr);
    device const bfloat4* x0_4 = reinterpret_cast<device const bfloat4*>(x0);
    device const bfloat4* x1_4 = reinterpret_cast<device const bfloat4*>(x1);
    device const bfloat4* x2_4 = reinterpret_cast<device const bfloat4*>(x2);
    device const bfloat4* x3_4 = reinterpret_cast<device const bfloat4*>(x3);

    for (uint i = lane; i < k4; i += 32u) {
        float4 wv = float4(w4[i]);
        acc0 += dot(wv, float4(x0_4[i]));
        if (ok1) acc1 += dot(wv, float4(x1_4[i]));
        if (ok2) acc2 += dot(wv, float4(x2_4[i]));
        if (ok3) acc3 += dot(wv, float4(x3_4[i]));
    }
    for (uint k = (k4 << 2u) + lane; k < p.K; k += 32u) {
        float wv = float(wr[k]);
        acc0 = fma(wv, float(x0[k]), acc0);
        if (ok1) acc1 = fma(wv, float(x1[k]), acc1);
        if (ok2) acc2 = fma(wv, float(x2[k]), acc2);
        if (ok3) acc3 = fma(wv, float(x3[k]), acc3);
    }

    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    acc2 = simd_sum(acc2);
    acc3 = simd_sum(acc3);

    if (lane == 0u) {
        dory2_store_linear(acc0, n, t0, p, bias, gate, Y_bf, Y_f32);
        if (ok1) dory2_store_linear(acc1, n, t0 + 1u, p, bias, gate, Y_bf, Y_f32);
        if (ok2) dory2_store_linear(acc2, n, t0 + 2u, p, bias, gate, Y_bf, Y_f32);
        if (ok3) dory2_store_linear(acc3, n, t0 + 3u, p, bias, gate, Y_bf, Y_f32);
    }
}

kernel void dory2_mxfp8_gemv_t1(
    device const bfloat* X [[buffer(0)]],
    device const uchar* W_fp8 [[buffer(1)]],
    device const uchar* W_sc [[buffer(2)]],
    device const bfloat* bias [[buffer(3)]],
    device bfloat* Y_bf [[buffer(4)]],
    device float* Y_f32 [[buffer(5)]],
    constant Dory2LinearParams& p [[buffer(6)]],
    device const bfloat* gate [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    uint n0 = (tgid * (tg_size >> 5u) + sgitg) * 2u;
    if (n0 >= p.N) return;
    bool ok1 = (n0 + 1u) < p.N;

    uint n_blocks = p.K >> 5u;
    device const bfloat4* x4 = reinterpret_cast<device const bfloat4*>(X);
    device const uint2* w0 = reinterpret_cast<device const uint2*>(W_fp8 + long(n0) * long(p.K));
    device const uint2* w1 = ok1 ? reinterpret_cast<device const uint2*>(W_fp8 + long(n0 + 1u) * long(p.K)) : w0;
    device const uchar* s0 = W_sc + long(n0) * long(n_blocks);
    device const uchar* s1 = ok1 ? (s0 + long(n_blocks)) : s0;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint blk = lane; blk < n_blocks; blk += 32u) {
        uint xb = blk * 8u;
        uint wb = blk * 4u;
        float d0 = 0.0f, d1 = 0.0f;
        for (uint q = 0u; q < 4u; ++q) {
            float4 xv0 = float4(x4[xb + q * 2u]);
            float4 xv1 = float4(x4[xb + q * 2u + 1u]);
            d0 += dory2_mxfp8_dot8(w0[wb + q], xv0, xv1);
            if (ok1) d1 += dory2_mxfp8_dot8(w1[wb + q], xv0, xv1);
        }
        acc0 = fma(d0, dory2_ue8m0(s0[blk]), acc0);
        if (ok1) acc1 = fma(d1, dory2_ue8m0(s1[blk]), acc1);
    }
    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    if (lane == 0u) {
        dory2_store_linear(acc0, n0, 0u, p, bias, gate, Y_bf, Y_f32);
        if (ok1) dory2_store_linear(acc1, n0 + 1u, 0u, p, bias, gate, Y_bf, Y_f32);
    }
}

kernel void dory2_nvfp4_gemv_t1(
    device const bfloat* X [[buffer(0)]],
    device const uchar* W_pk [[buffer(1)]],
    device const uchar* W_sc [[buffer(2)]],
    device const bfloat* bias [[buffer(3)]],
    device bfloat* Y_bf [[buffer(4)]],
    device float* Y_f32 [[buffer(5)]],
    constant Dory2LinearParams& p [[buffer(6)]],
    device const bfloat* gate [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    uint n0 = (tgid * (tg_size >> 5u) + sgitg) * 2u;
    if (n0 >= p.N) return;
    bool ok1 = (n0 + 1u) < p.N;

    uint n_blocks = p.K >> 4u;
    long pk = long(p.K >> 1u);
    device const bfloat4* x4 = reinterpret_cast<device const bfloat4*>(X);
    device const uint2* w0 = reinterpret_cast<device const uint2*>(W_pk + long(n0) * pk);
    device const uint2* w1 = ok1 ? reinterpret_cast<device const uint2*>(W_pk + long(n0 + 1u) * pk) : w0;
    device const uchar* s0 = W_sc + long(n0) * long(n_blocks);
    device const uchar* s1 = ok1 ? (s0 + long(n_blocks)) : s0;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint blk = lane; blk < n_blocks; blk += 32u) {
        float4 xv0 = float4(x4[blk * 4u + 0u]);
        float4 xv1 = float4(x4[blk * 4u + 1u]);
        float4 xv2 = float4(x4[blk * 4u + 2u]);
        float4 xv3 = float4(x4[blk * 4u + 3u]);

        acc0 = fma(dory2_nvfp4_dot16(w0[blk], xv0, xv1, xv2, xv3), kDory2Fp8E4M3Lut[s0[blk]], acc0);
        if (ok1) acc1 = fma(dory2_nvfp4_dot16(w1[blk], xv0, xv1, xv2, xv3), kDory2Fp8E4M3Lut[s1[blk]], acc1);
    }
    acc0 = simd_sum(acc0) * p.scale2;
    acc1 = simd_sum(acc1) * p.scale2;
    if (lane == 0u) {
        dory2_store_linear(acc0, n0, 0u, p, bias, gate, Y_bf, Y_f32);
        if (ok1) dory2_store_linear(acc1, n0 + 1u, 0u, p, bias, gate, Y_bf, Y_f32);
    }
}

kernel void dory2_mxfp8_linear(
    device const bfloat* X [[buffer(0)]],
    device const uchar* W_fp8 [[buffer(1)]],
    device const uchar* W_sc [[buffer(2)]],
    device const bfloat* bias [[buffer(3)]],
    device bfloat* Y_bf [[buffer(4)]],
    device float* Y_f32 [[buffer(5)]],
    constant Dory2LinearParams& p [[buffer(6)]],
    device const bfloat* gate [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint n = tgid.x * 4u + sgitg;
    uint t0 = tgid.y * 4u;
    if (n >= p.N || t0 >= p.T) return;
    bool ok1 = (t0 + 1u) < p.T;
    bool ok2 = (t0 + 2u) < p.T;
    bool ok3 = (t0 + 3u) < p.T;

    uint n_blocks = p.K >> 5u;
    device const uint2* wr = reinterpret_cast<device const uint2*>(W_fp8 + long(n) * long(p.K));
    device const uchar* sr = W_sc + long(n) * long(n_blocks);
    device const bfloat4* x0 = reinterpret_cast<device const bfloat4*>(X + long(t0) * long(p.K));
    device const bfloat4* x1 = ok1 ? reinterpret_cast<device const bfloat4*>(X + long(t0 + 1u) * long(p.K)) : x0;
    device const bfloat4* x2 = ok2 ? reinterpret_cast<device const bfloat4*>(X + long(t0 + 2u) * long(p.K)) : x0;
    device const bfloat4* x3 = ok3 ? reinterpret_cast<device const bfloat4*>(X + long(t0 + 3u) * long(p.K)) : x0;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (uint blk = lane; blk < n_blocks; blk += 32u) {
        float sc = dory2_ue8m0(sr[blk]);
        uint wb = blk * 4u;
        uint xb = blk * 8u;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        for (uint q = 0u; q < 4u; ++q) {
            uint2 bw = wr[wb + q];
            uint w0 = bw.x;
            uint w1 = bw.y;
            float4 f0 = float4(kDory2Fp8E4M3Lut[w0 & 0xFFu],         kDory2Fp8E4M3Lut[(w0 >> 8u) & 0xFFu],
                               kDory2Fp8E4M3Lut[(w0 >> 16u) & 0xFFu], kDory2Fp8E4M3Lut[(w0 >> 24u) & 0xFFu]);
            float4 f1 = float4(kDory2Fp8E4M3Lut[w1 & 0xFFu],         kDory2Fp8E4M3Lut[(w1 >> 8u) & 0xFFu],
                               kDory2Fp8E4M3Lut[(w1 >> 16u) & 0xFFu], kDory2Fp8E4M3Lut[(w1 >> 24u) & 0xFFu]);
            d0 += dot(f0, float4(x0[xb + q * 2u])) + dot(f1, float4(x0[xb + q * 2u + 1u]));
            if (ok1) d1 += dot(f0, float4(x1[xb + q * 2u])) + dot(f1, float4(x1[xb + q * 2u + 1u]));
            if (ok2) d2 += dot(f0, float4(x2[xb + q * 2u])) + dot(f1, float4(x2[xb + q * 2u + 1u]));
            if (ok3) d3 += dot(f0, float4(x3[xb + q * 2u])) + dot(f1, float4(x3[xb + q * 2u + 1u]));
        }
        acc0 = fma(d0, sc, acc0);
        if (ok1) acc1 = fma(d1, sc, acc1);
        if (ok2) acc2 = fma(d2, sc, acc2);
        if (ok3) acc3 = fma(d3, sc, acc3);
    }

    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    acc2 = simd_sum(acc2);
    acc3 = simd_sum(acc3);

    if (lane == 0u) {
        dory2_store_linear(acc0, n, t0, p, bias, gate, Y_bf, Y_f32);
        if (ok1) dory2_store_linear(acc1, n, t0 + 1u, p, bias, gate, Y_bf, Y_f32);
        if (ok2) dory2_store_linear(acc2, n, t0 + 2u, p, bias, gate, Y_bf, Y_f32);
        if (ok3) dory2_store_linear(acc3, n, t0 + 3u, p, bias, gate, Y_bf, Y_f32);
    }
}

kernel void dory2_nvfp4_linear(
    device const bfloat* X [[buffer(0)]],
    device const uchar* W_pk [[buffer(1)]],
    device const uchar* W_sc [[buffer(2)]],
    device const bfloat* bias [[buffer(3)]],
    device bfloat* Y_bf [[buffer(4)]],
    device float* Y_f32 [[buffer(5)]],
    constant Dory2LinearParams& p [[buffer(6)]],
    device const bfloat* gate [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint n = tgid.x * 4u + sgitg;
    uint t0 = tgid.y * 4u;
    if (n >= p.N || t0 >= p.T) return;
    bool ok1 = (t0 + 1u) < p.T;
    bool ok2 = (t0 + 2u) < p.T;
    bool ok3 = (t0 + 3u) < p.T;

    uint n_blocks = p.K >> 4u;
    long pk = long(p.K >> 1u);
    device const uint2* wr = reinterpret_cast<device const uint2*>(W_pk + long(n) * pk);
    device const uchar* sr = W_sc + long(n) * long(n_blocks);
    device const bfloat4* x0 = reinterpret_cast<device const bfloat4*>(X + long(t0) * long(p.K));
    device const bfloat4* x1 = ok1 ? reinterpret_cast<device const bfloat4*>(X + long(t0 + 1u) * long(p.K)) : x0;
    device const bfloat4* x2 = ok2 ? reinterpret_cast<device const bfloat4*>(X + long(t0 + 2u) * long(p.K)) : x0;
    device const bfloat4* x3 = ok3 ? reinterpret_cast<device const bfloat4*>(X + long(t0 + 3u) * long(p.K)) : x0;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (uint blk = lane; blk < n_blocks; blk += 32u) {
        float sc = kDory2Fp8E4M3Lut[sr[blk]];
        uint2 bw = wr[blk];
        uint w0 = bw.x;
        uint w1 = bw.y;
        float4 f0 = float4(kDory2Fp4Lut[w0 & 0xFu],         kDory2Fp4Lut[(w0 >> 4u) & 0xFu],
                           kDory2Fp4Lut[(w0 >> 8u) & 0xFu],  kDory2Fp4Lut[(w0 >> 12u) & 0xFu]);
        float4 f1 = float4(kDory2Fp4Lut[(w0 >> 16u) & 0xFu], kDory2Fp4Lut[(w0 >> 20u) & 0xFu],
                           kDory2Fp4Lut[(w0 >> 24u) & 0xFu], kDory2Fp4Lut[(w0 >> 28u) & 0xFu]);
        float4 f2 = float4(kDory2Fp4Lut[w1 & 0xFu],         kDory2Fp4Lut[(w1 >> 4u) & 0xFu],
                           kDory2Fp4Lut[(w1 >> 8u) & 0xFu],  kDory2Fp4Lut[(w1 >> 12u) & 0xFu]);
        float4 f3 = float4(kDory2Fp4Lut[(w1 >> 16u) & 0xFu], kDory2Fp4Lut[(w1 >> 20u) & 0xFu],
                           kDory2Fp4Lut[(w1 >> 24u) & 0xFu], kDory2Fp4Lut[(w1 >> 28u) & 0xFu]);
        uint xb = blk * 4u;
        float d0 = dot(f0, float4(x0[xb])) + dot(f1, float4(x0[xb + 1u])) + dot(f2, float4(x0[xb + 2u])) + dot(f3, float4(x0[xb + 3u]));
        acc0 = fma(d0, sc, acc0);
        if (ok1) {
            float d1 = dot(f0, float4(x1[xb])) + dot(f1, float4(x1[xb + 1u])) + dot(f2, float4(x1[xb + 2u])) + dot(f3, float4(x1[xb + 3u]));
            acc1 = fma(d1, sc, acc1);
        }
        if (ok2) {
            float d2 = dot(f0, float4(x2[xb])) + dot(f1, float4(x2[xb + 1u])) + dot(f2, float4(x2[xb + 2u])) + dot(f3, float4(x2[xb + 3u]));
            acc2 = fma(d2, sc, acc2);
        }
        if (ok3) {
            float d3 = dot(f0, float4(x3[xb])) + dot(f1, float4(x3[xb + 1u])) + dot(f2, float4(x3[xb + 2u])) + dot(f3, float4(x3[xb + 3u]));
            acc3 = fma(d3, sc, acc3);
        }
    }

    acc0 = simd_sum(acc0) * p.scale2;
    acc1 = simd_sum(acc1) * p.scale2;
    acc2 = simd_sum(acc2) * p.scale2;
    acc3 = simd_sum(acc3) * p.scale2;

    if (lane == 0u) {
        dory2_store_linear(acc0, n, t0, p, bias, gate, Y_bf, Y_f32);
        if (ok1) dory2_store_linear(acc1, n, t0 + 1u, p, bias, gate, Y_bf, Y_f32);
        if (ok2) dory2_store_linear(acc2, n, t0 + 2u, p, bias, gate, Y_bf, Y_f32);
        if (ok3) dory2_store_linear(acc3, n, t0 + 3u, p, bias, gate, Y_bf, Y_f32);
    }
}

#if __METAL_VERSION__ >= 400
kernel void dory2_bf16_gemm_mpp(
    device const bfloat* X [[buffer(0)]],
    device const bfloat* W [[buffer(1)]],
    device const bfloat* bias [[buffer(2)]],
    device bfloat* Y_bf [[buffer(3)]],
    device float* Y_f32 [[buffer(4)]],
    constant Dory2LinearParams& p [[buffer(5)]],
    device const bfloat* gate [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint n0 = tgid.x * 64u;
    uint m0 = tgid.y * 32u;
    if (n0 >= p.N || m0 >= p.T) return;

    threadgroup bfloat sMem[32 * 64 + 64 * 64];
    threadgroup bfloat* sA = sMem;
    threadgroup bfloat* sB = sMem + 32 * 64;
    threadgroup float* sC = reinterpret_cast<threadgroup float*>(sMem);

    auto tA = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(sA, extents<int32_t, 64, 32>());
    auto tB = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(sB, extents<int32_t, 64, 64>());
    auto tC = tensor<threadgroup float, extents<int32_t, 64, 32>, tensor_inline>(sC, extents<int32_t, 64, 32>());

    constexpr auto desc = matmul2d_descriptor(32, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cOut = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    for (uint i = 0u; i < cOut.get_capacity(); ++i) if (cOut.is_valid_element(i)) cOut[i] = 0.0f;

    uint ar = tid >> 2u;
    uint ac = (tid & 3u) * 16u;

    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        uint gm = m0 + ar;
        uint gk = k0 + ac;
        threadgroup bfloat4* da = reinterpret_cast<threadgroup bfloat4*>(sA + ar * 64u + ac);
        if (gm < p.T && gk + 15u < p.K) {
            device const bfloat4* xp = reinterpret_cast<device const bfloat4*>(X + long(gm) * long(p.K) + long(gk));
            da[0] = xp[0]; da[1] = xp[1]; da[2] = xp[2]; da[3] = xp[3];
        } else {
            da[0] = bfloat4(bfloat(0.0f)); da[1] = bfloat4(bfloat(0.0f)); da[2] = bfloat4(bfloat(0.0f)); da[3] = bfloat4(bfloat(0.0f));
        }

        for (uint p2 = 0u; p2 < 2u; ++p2) {
            uint br = ar + p2 * 32u;
            uint gn = n0 + br;
            threadgroup bfloat4* db = reinterpret_cast<threadgroup bfloat4*>(sB + br * 64u + ac);
            if (gn < p.N && gk + 15u < p.K) {
                device const bfloat4* wp = reinterpret_cast<device const bfloat4*>(W + long(gn) * long(p.K) + long(gk));
                db[0] = wp[0]; db[1] = wp[1]; db[2] = wp[2]; db[3] = wp[3];
            } else {
                db[0] = bfloat4(bfloat(0.0f)); db[1] = bfloat4(bfloat(0.0f)); db[2] = bfloat4(bfloat(0.0f)); db[3] = bfloat4(bfloat(0.0f));
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, cOut);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    cOut.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < 32u * 64u; i += 128u) {
        uint lr = i >> 6u;
        uint lc = i & 63u;
        uint gm = m0 + lr;
        uint gn = n0 + lc;
        if (gm < p.T && gn < p.N) {
            dory2_store_linear(sC[i], gn, gm, p, bias, gate, Y_bf, Y_f32);
        }
    }
}

kernel void dory2_mxfp8_linear_mpp(
    device const bfloat* X [[buffer(0)]],
    device const uchar* W_fp8 [[buffer(1)]],
    device const uchar* W_sc [[buffer(2)]],
    device const bfloat* bias [[buffer(3)]],
    device bfloat* Y_bf [[buffer(4)]],
    device float* Y_f32 [[buffer(5)]],
    constant Dory2LinearParams& p [[buffer(6)]],
    device const bfloat* gate [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint n0 = tgid.x * 64u;
    uint m0 = tgid.y * 32u;
    if (n0 >= p.N || m0 >= p.T) return;

    threadgroup bfloat sMem[32 * 64 + 64 * 64];
    threadgroup bfloat* sA = sMem;
    threadgroup bfloat* sB = sMem + 32 * 64;
    threadgroup float* sC = reinterpret_cast<threadgroup float*>(sMem);

    auto tA = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(sA, extents<int32_t, 64, 32>());
    auto tB = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(sB, extents<int32_t, 64, 64>());
    auto tC = tensor<threadgroup float, extents<int32_t, 64, 32>, tensor_inline>(sC, extents<int32_t, 64, 32>());

    constexpr auto desc = matmul2d_descriptor(32, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cOut = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    for (uint i = 0u; i < cOut.get_capacity(); ++i) if (cOut.is_valid_element(i)) cOut[i] = 0.0f;

    uint ar = tid >> 2u;
    uint ac = (tid & 3u) * 16u;
    long sc_stride = long(p.K >> 5u);

    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        uint gm = m0 + ar;
        uint gk = k0 + ac;
        threadgroup bfloat4* da = reinterpret_cast<threadgroup bfloat4*>(sA + ar * 64u + ac);
        if (gm < p.T && gk + 15u < p.K) {
            device const bfloat4* xp = reinterpret_cast<device const bfloat4*>(X + long(gm) * long(p.K) + long(gk));
            da[0] = xp[0]; da[1] = xp[1]; da[2] = xp[2]; da[3] = xp[3];
        } else {
            da[0] = bfloat4(bfloat(0.0f)); da[1] = bfloat4(bfloat(0.0f)); da[2] = bfloat4(bfloat(0.0f)); da[3] = bfloat4(bfloat(0.0f));
        }

        for (uint p2 = 0u; p2 < 2u; ++p2) {
            uint br = ar + p2 * 32u;
            uint gn = n0 + br;
            threadgroup bfloat4* db = reinterpret_cast<threadgroup bfloat4*>(sB + br * 64u + ac);
            if (gn < p.N && gk + 15u < p.K) {
                float sc = dory2_ue8m0(W_sc[long(gn) * sc_stride + long(gk >> 5u)]);
                uint4 bw = reinterpret_cast<device const uint4*>(W_fp8 + long(gn) * long(p.K) + long(gk))[0];
                uint w0 = bw.x, w1 = bw.y, w2 = bw.z, w3 = bw.w;
                db[0] = bfloat4(float4(kDory2Fp8E4M3Lut[w0 & 0xFFu], kDory2Fp8E4M3Lut[(w0 >> 8u) & 0xFFu],
                                       kDory2Fp8E4M3Lut[(w0 >> 16u) & 0xFFu], kDory2Fp8E4M3Lut[(w0 >> 24u) & 0xFFu]) * sc);
                db[1] = bfloat4(float4(kDory2Fp8E4M3Lut[w1 & 0xFFu], kDory2Fp8E4M3Lut[(w1 >> 8u) & 0xFFu],
                                       kDory2Fp8E4M3Lut[(w1 >> 16u) & 0xFFu], kDory2Fp8E4M3Lut[(w1 >> 24u) & 0xFFu]) * sc);
                db[2] = bfloat4(float4(kDory2Fp8E4M3Lut[w2 & 0xFFu], kDory2Fp8E4M3Lut[(w2 >> 8u) & 0xFFu],
                                       kDory2Fp8E4M3Lut[(w2 >> 16u) & 0xFFu], kDory2Fp8E4M3Lut[(w2 >> 24u) & 0xFFu]) * sc);
                db[3] = bfloat4(float4(kDory2Fp8E4M3Lut[w3 & 0xFFu], kDory2Fp8E4M3Lut[(w3 >> 8u) & 0xFFu],
                                       kDory2Fp8E4M3Lut[(w3 >> 16u) & 0xFFu], kDory2Fp8E4M3Lut[(w3 >> 24u) & 0xFFu]) * sc);
            } else {
                db[0] = bfloat4(bfloat(0.0f)); db[1] = bfloat4(bfloat(0.0f)); db[2] = bfloat4(bfloat(0.0f)); db[3] = bfloat4(bfloat(0.0f));
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, cOut);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    cOut.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < 32u * 64u; i += 128u) {
        uint lr = i >> 6u;
        uint lc = i & 63u;
        uint gm = m0 + lr;
        uint gn = n0 + lc;
        if (gm < p.T && gn < p.N) {
            dory2_store_linear(sC[i], gn, gm, p, bias, gate, Y_bf, Y_f32);
        }
    }
}

kernel void dory2_nvfp4_linear_mpp(
    device const bfloat* X [[buffer(0)]],
    device const uchar* W_pk [[buffer(1)]],
    device const uchar* W_sc [[buffer(2)]],
    device const bfloat* bias [[buffer(3)]],
    device bfloat* Y_bf [[buffer(4)]],
    device float* Y_f32 [[buffer(5)]],
    constant Dory2LinearParams& p [[buffer(6)]],
    device const bfloat* gate [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint n0 = tgid.x * 64u;
    uint m0 = tgid.y * 32u;
    if (n0 >= p.N || m0 >= p.T) return;

    threadgroup bfloat sMem[32 * 64 + 64 * 64];
    threadgroup bfloat* sA = sMem;
    threadgroup bfloat* sB = sMem + 32 * 64;
    threadgroup float* sC = reinterpret_cast<threadgroup float*>(sMem);

    auto tA = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(sA, extents<int32_t, 64, 32>());
    auto tB = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(sB, extents<int32_t, 64, 64>());
    auto tC = tensor<threadgroup float, extents<int32_t, 64, 32>, tensor_inline>(sC, extents<int32_t, 64, 32>());

    constexpr auto desc = matmul2d_descriptor(32, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cOut = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    for (uint i = 0u; i < cOut.get_capacity(); ++i) if (cOut.is_valid_element(i)) cOut[i] = 0.0f;

    uint ar = tid >> 2u;
    uint ac = (tid & 3u) * 16u;
    long w_stride = long(p.K >> 1u);
    long sc_stride = long(p.K >> 4u);

    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        uint gm = m0 + ar;
        uint gk = k0 + ac;
        threadgroup bfloat4* da = reinterpret_cast<threadgroup bfloat4*>(sA + ar * 64u + ac);
        if (gm < p.T && gk + 15u < p.K) {
            device const bfloat4* xp = reinterpret_cast<device const bfloat4*>(X + long(gm) * long(p.K) + long(gk));
            da[0] = xp[0]; da[1] = xp[1]; da[2] = xp[2]; da[3] = xp[3];
        } else {
            da[0] = bfloat4(bfloat(0.0f)); da[1] = bfloat4(bfloat(0.0f)); da[2] = bfloat4(bfloat(0.0f)); da[3] = bfloat4(bfloat(0.0f));
        }

        for (uint p2 = 0u; p2 < 2u; ++p2) {
            uint br = ar + p2 * 32u;
            uint gn = n0 + br;
            threadgroup bfloat4* db = reinterpret_cast<threadgroup bfloat4*>(sB + br * 64u + ac);
            if (gn < p.N && gk + 15u < p.K) {
                uint g = gk >> 4u;
                float sc = kDory2Fp8E4M3Lut[W_sc[long(gn) * sc_stride + long(g)]] * p.scale2;
                uint2 bw = reinterpret_cast<device const uint2*>(W_pk + long(gn) * w_stride)[g];
                uint w0 = bw.x;
                uint w1 = bw.y;
                db[0] = bfloat4(float4(kDory2Fp4Lut[w0 & 0xFu],         kDory2Fp4Lut[(w0 >> 4u) & 0xFu],
                                       kDory2Fp4Lut[(w0 >> 8u) & 0xFu],  kDory2Fp4Lut[(w0 >> 12u) & 0xFu]) * sc);
                db[1] = bfloat4(float4(kDory2Fp4Lut[(w0 >> 16u) & 0xFu], kDory2Fp4Lut[(w0 >> 20u) & 0xFu],
                                       kDory2Fp4Lut[(w0 >> 24u) & 0xFu], kDory2Fp4Lut[(w0 >> 28u) & 0xFu]) * sc);
                db[2] = bfloat4(float4(kDory2Fp4Lut[w1 & 0xFu],         kDory2Fp4Lut[(w1 >> 4u) & 0xFu],
                                       kDory2Fp4Lut[(w1 >> 8u) & 0xFu],  kDory2Fp4Lut[(w1 >> 12u) & 0xFu]) * sc);
                db[3] = bfloat4(float4(kDory2Fp4Lut[(w1 >> 16u) & 0xFu], kDory2Fp4Lut[(w1 >> 20u) & 0xFu],
                                       kDory2Fp4Lut[(w1 >> 24u) & 0xFu], kDory2Fp4Lut[(w1 >> 28u) & 0xFu]) * sc);
            } else {
                db[0] = bfloat4(bfloat(0.0f)); db[1] = bfloat4(bfloat(0.0f)); db[2] = bfloat4(bfloat(0.0f)); db[3] = bfloat4(bfloat(0.0f));
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, cOut);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    cOut.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < 32u * 64u; i += 128u) {
        uint lr = i >> 6u;
        uint lc = i & 63u;
        uint gm = m0 + lr;
        uint gn = n0 + lc;
        if (gm < p.T && gn < p.N) {
            dory2_store_linear(sC[i], gn, gm, p, bias, gate, Y_bf, Y_f32);
        }
    }
}
#endif

kernel void dory2_rmsnorm_bf16(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* weight [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant Dory2NormParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    uint t = tgid;
    if (t >= p.T) return;
    threadgroup float scratch[32];
    device const bfloat* xr = x + long(t) * long(p.D);
    device bfloat* yr = out + long(t) * long(p.D);
    if (p.D == 3072u && tg_size == 256u) {
        device const bfloat4* x4 = reinterpret_cast<device const bfloat4*>(xr);
        device const bfloat4* w4 = reinterpret_cast<device const bfloat4*>(weight);
        device bfloat4* y4 = reinterpret_cast<device bfloat4*>(yr);
        float4 v0 = float4(x4[tid]);
        float4 v1 = float4(x4[tid + 256u]);
        float4 v2 = float4(x4[tid + 512u]);
        float ss = dot(v0, v0) + dot(v1, v1) + dot(v2, v2);
        float rstd = rsqrt(dory2_tg_sum(ss, scratch, tid, 256u) / 3072.0f + p.eps);
        y4[tid]        = bfloat4(float4(bfloat4(v0 * rstd)) * float4(w4[tid]));
        y4[tid + 256u] = bfloat4(float4(bfloat4(v1 * rstd)) * float4(w4[tid + 256u]));
        y4[tid + 512u] = bfloat4(float4(bfloat4(v2 * rstd)) * float4(w4[tid + 512u]));
        return;
    }
    float ss = 0.0f;
    for (uint i = tid; i < p.D; i += tg_size) {
        float v = float(xr[i]);
        ss = fma(v, v, ss);
    }
    float total = dory2_tg_sum(ss, scratch, tid, tg_size);
    float rstd = rsqrt(total / float(p.D) + p.eps);
    for (uint i = tid; i < p.D; i += tg_size) {
        float n0 = float(bfloat(float(xr[i]) * rstd));
        yr[i] = bfloat(n0 * float(weight[i]));
    }
}

kernel void dory2_rmsnorm_film_bf16(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* weight [[buffer(1)]],
    device const bfloat* scale [[buffer(2)]],
    device const bfloat* shift [[buffer(3)]],
    device bfloat* out [[buffer(4)]],
    constant Dory2NormParams& p [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    uint t = tgid;
    if (t >= p.T) return;
    threadgroup float scratch[32];
    device const bfloat* xr = x + long(t) * long(p.D);
    device bfloat* yr = out + long(t) * long(p.D);
    if (p.D == 3072u && tg_size == 256u) {
        device const bfloat4* x4 = reinterpret_cast<device const bfloat4*>(xr);
        device const bfloat4* w4 = reinterpret_cast<device const bfloat4*>(weight);
        device const bfloat4* sc4 = reinterpret_cast<device const bfloat4*>(scale);
        device const bfloat4* sh4 = reinterpret_cast<device const bfloat4*>(shift);
        device bfloat4* y4 = reinterpret_cast<device bfloat4*>(yr);
        float4 v0 = float4(x4[tid]);
        float4 v1 = float4(x4[tid + 256u]);
        float4 v2 = float4(x4[tid + 512u]);
        float ss = dot(v0, v0) + dot(v1, v1) + dot(v2, v2);
        float rstd = rsqrt(dory2_tg_sum(ss, scratch, tid, 256u) / 3072.0f + p.eps);
        float4 n0 = float4(bfloat4(float4(bfloat4(v0 * rstd)) * float4(w4[tid])));
        float4 n1 = float4(bfloat4(float4(bfloat4(v1 * rstd)) * float4(w4[tid + 256u])));
        float4 n2 = float4(bfloat4(float4(bfloat4(v2 * rstd)) * float4(w4[tid + 512u])));
        y4[tid]        = bfloat4(fma(n0, float4(sc4[tid]),        float4(sh4[tid])));
        y4[tid + 256u] = bfloat4(fma(n1, float4(sc4[tid + 256u]), float4(sh4[tid + 256u])));
        y4[tid + 512u] = bfloat4(fma(n2, float4(sc4[tid + 512u]), float4(sh4[tid + 512u])));
        return;
    }
    float ss = 0.0f;
    for (uint i = tid; i < p.D; i += tg_size) {
        float v = float(xr[i]);
        ss = fma(v, v, ss);
    }
    float total = dory2_tg_sum(ss, scratch, tid, tg_size);
    float rstd = rsqrt(total / float(p.D) + p.eps);
    for (uint i = tid; i < p.D; i += tg_size) {
        float n0 = float(bfloat(float(xr[i]) * rstd));
        float normed = float(bfloat(n0 * float(weight[i])));
        yr[i] = bfloat(fma(normed, float(scale[i]), float(shift[i])));
    }
}

kernel void dory2_seam_entry_bf16(
    device const bfloat* loop_input [[buffer(0)]],
    device const bfloat* input_h [[buffer(1)]],
    device const bfloat* entry_norm_w [[buffer(2)]],
    device const bfloat* entry_scale [[buffer(3)]],
    device const bfloat* entry_shift [[buffer(4)]],
    device const bfloat* input_mix [[buffer(5)]],
    device bfloat* out [[buffer(6)]],
    constant Dory2NormParams& p [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    uint t = tgid;
    if (t >= p.T) return;
    threadgroup float scratch[32];
    device const bfloat* xr = loop_input + long(t) * long(p.D);
    device const bfloat* ih = input_h + long(t) * long(p.D);
    device bfloat* yr = out + long(t) * long(p.D);
    float ss = 0.0f;
    for (uint i = tid; i < p.D; i += tg_size) {
        float v = float(xr[i]);
        ss = fma(v, v, ss);
    }
    float total = dory2_tg_sum(ss, scratch, tid, tg_size);
    float rstd = rsqrt(total / float(p.D) + p.eps);
    for (uint i = tid; i < p.D; i += tg_size) {
        float n0 = float(bfloat(float(xr[i]) * rstd));
        float normed = float(bfloat(n0 * float(entry_norm_w[i])));
        float y = float(bfloat(fma(normed, float(entry_scale[i]), float(entry_shift[i]))));
        y = fma(float(input_mix[i]), float(ih[i]), y);
        yr[i] = bfloat(y);
    }
}

kernel void dory2_state_update_exit_bf16(
    device bfloat* state [[buffer(0)]],
    device const bfloat* cur [[buffer(1)]],
    device const bfloat* proj_logits [[buffer(2)]],
    device const float* alpha [[buffer(3)]],
    device const bfloat* exit_gate [[buffer(4)]],
    constant Dory2ElemParams& p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint d = gid.x;
    uint t = gid.y;
    if (d >= p.D || t >= p.T) return;
    long idx = long(t) * long(p.D) + long(d);
    float s = float(state[idx]);
    float c = float(cur[idx]);
    float beta = float(bfloat(float(bfloat(dory2_sigmoid(float(proj_logits[idx])))) * float(bfloat(alpha[d]))));
    float ns = float(bfloat(fma(beta, float(bfloat(c - s)), s)));
    float out_s = fma(float(exit_gate[d]), float(bfloat(ns - s)), s);
    state[idx] = bfloat(out_s);
}

kernel void dory2_mul_vec_bf16(
    device bfloat* x [[buffer(0)]],
    device const bfloat* v [[buffer(1)]],
    constant Dory2ElemParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint d = gid.x;
    uint t = gid.y;
    if (d >= p.D || t >= p.T) return;
    long idx = long(t) * long(p.D) + long(d);
    x[idx] = bfloat(float(x[idx]) * float(v[d]));
}

kernel void dory2_gated_residual_add_bf16(
    device bfloat* residual [[buffer(0)]],
    device const bfloat* branch [[buffer(1)]],
    device const bfloat* gate [[buffer(2)]],
    constant Dory2ElemParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint d = gid.x;
    uint t = gid.y;
    if (d >= p.D || t >= p.T) return;
    long idx = long(t) * long(p.D) + long(d);
    residual[idx] = bfloat(fma(float(branch[idx]), float(gate[d]), float(residual[idx])));
}

kernel void dory2_add_bf16(
    device const bfloat* a [[buffer(0)]],
    device const bfloat* b [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant Dory2ElemParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint d = gid.x;
    uint t = gid.y;
    if (d >= p.D || t >= p.T) return;
    long idx = long(t) * long(p.D) + long(d);
    out[idx] = bfloat(float(a[idx]) + float(b[idx]));
}

kernel void dory2_concat_vkq_bf16(
    device const bfloat* v_in [[buffer(0)]],
    device const bfloat* k_in [[buffer(1)]],
    device const bfloat* q_in [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant Dory2ConcatParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint cd = p.v_dim + p.k_dim + p.q_dim;
    uint c = gid.x;
    uint t = gid.y;
    if (c >= cd || t >= p.T) return;
    bfloat val;
    if (c < p.v_dim) {
        val = v_in[long(t) * long(p.v_dim) + long(c)];
    } else if (c < p.v_dim + p.k_dim) {
        val = k_in[long(t) * long(p.k_dim) + long(c - p.v_dim)];
    } else {
        val = q_in[long(t) * long(p.q_dim) + long(c - p.v_dim - p.k_dim)];
    }
    out[long(t) * long(cd) + long(c)] = val;
}

kernel void dory2_gdp_conv1d_silu(
    device const bfloat* x_in [[buffer(0)]],
    device const bfloat* w_conv [[buffer(1)]],
    device bfloat* conv_state [[buffer(2)]],
    device bfloat* x_out [[buffer(3)]],
    device const int* d_slots [[buffer(4)]],
    constant Dory2ConvParams& p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint c = gid.x;
    if (c >= p.C) return;
    uint hist = p.K - 1u;
    device const bfloat* wc = w_conv + long(c) * long(p.K);
    float w0 = float(wc[0]);
    float w1 = float(wc[1]);
    float w2 = (p.K > 2u) ? float(wc[2]) : 0.0f;
    float w3 = (p.K > 3u) ? float(wc[3]) : 0.0f;

    if (p.is_batch != 0u) {
        uint b = gid.y;
        if (b >= p.T) return;
        int sl = d_slots[b];
        device bfloat* st = conv_state + long(sl) * long(p.slot_stride) + long(c) * long(hist);
        bfloat xt = x_in[long(b) * long(p.C) + long(c)];
        float acc = 0.0f;
        if (p.K == 4u) {
            bfloat s0 = st[0], s1 = st[1], s2 = st[2];
            acc = float(s0) * w0 + float(s1) * w1 + float(s2) * w2 + float(xt) * w3;
            st[0] = s1; st[1] = s2; st[2] = xt;
        } else if (p.K == 3u) {
            bfloat s0 = st[0], s1 = st[1];
            acc = float(s0) * w0 + float(s1) * w1 + float(xt) * w2;
            st[0] = s1; st[1] = xt;
        } else {
            bfloat s0 = st[0];
            acc = float(s0) * w0 + float(xt) * w1;
            st[0] = xt;
        }
        x_out[long(b) * long(p.C) + long(c)] = bfloat(dory2_silu(acc));
        return;
    }

    device bfloat* st = conv_state + long(c) * long(hist);
    bfloat s0 = (hist > 0u) ? st[0] : bfloat(0.0f);
    bfloat s1 = (hist > 1u) ? st[1] : bfloat(0.0f);
    bfloat s2 = (hist > 2u) ? st[2] : bfloat(0.0f);
    for (uint t = 0u; t < p.T; ++t) {
        bfloat xt = x_in[long(t) * long(p.C) + long(c)];
        float acc;
        if (p.K == 4u) {
            acc = float(s0) * w0 + float(s1) * w1 + float(s2) * w2 + float(xt) * w3;
            s0 = s1; s1 = s2; s2 = xt;
        } else if (p.K == 3u) {
            acc = float(s0) * w0 + float(s1) * w1 + float(xt) * w2;
            s0 = s1; s1 = xt;
        } else {
            acc = float(s0) * w0 + float(xt) * w1;
            s0 = xt;
        }
        x_out[long(t) * long(p.C) + long(c)] = bfloat(dory2_silu(acc));
    }
    if (hist > 0u) st[0] = s0;
    if (hist > 1u) st[1] = s1;
    if (hist > 2u) st[2] = s2;
}

kernel void dory2_gdp_conv1d_silu_ckpt(
    device const bfloat* x_in [[buffer(0)]],
    device const bfloat* w_conv [[buffer(1)]],
    device bfloat* conv_state [[buffer(2)]],
    device bfloat* x_out [[buffer(3)]],
    device bfloat* conv_ckpt [[buffer(4)]],
    constant Dory2ConvParams& p [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    uint c = gid;
    if (c >= p.C) return;
    uint hist = p.K - 1u;
    device const bfloat* wc = w_conv + long(c) * long(p.K);
    float w0 = float(wc[0]);
    float w1 = float(wc[1]);
    float w2 = (p.K > 2u) ? float(wc[2]) : 0.0f;
    float w3 = (p.K > 3u) ? float(wc[3]) : 0.0f;

    device bfloat* st = conv_state + long(c) * long(hist);
    bfloat s0 = (hist > 0u) ? st[0] : bfloat(0.0f);
    bfloat s1 = (hist > 1u) ? st[1] : bfloat(0.0f);
    bfloat s2 = (hist > 2u) ? st[2] : bfloat(0.0f);
    long ckpt_stride = long(p.C) * long(hist);
    for (uint t = 0u; t < p.T; ++t) {
        bfloat xt = x_in[long(t) * long(p.C) + long(c)];
        float acc;
        if (p.K == 4u) {
            acc = float(s0) * w0 + float(s1) * w1 + float(s2) * w2 + float(xt) * w3;
            s0 = s1; s1 = s2; s2 = xt;
        } else if (p.K == 3u) {
            acc = float(s0) * w0 + float(s1) * w1 + float(xt) * w2;
            s0 = s1; s1 = xt;
        } else {
            acc = float(s0) * w0 + float(xt) * w1;
            s0 = xt;
        }
        x_out[long(t) * long(p.C) + long(c)] = bfloat(dory2_silu(acc));
        if (t + 1u < p.T) {
            device bfloat* ck = conv_ckpt + long(t) * ckpt_stride + long(c) * long(hist);
            if (hist > 0u) ck[0] = s0;
            if (hist > 1u) ck[1] = s1;
            if (hist > 2u) ck[2] = s2;
        }
    }
    if (hist > 0u) st[0] = s0;
    if (hist > 1u) st[1] = s1;
    if (hist > 2u) st[2] = s2;
}

kernel void dory2_gdp_recurrence(
    device const bfloat* conv_out [[buffer(0)]],
    device const bfloat* b_in [[buffer(1)]],
    device const bfloat* a_in [[buffer(2)]],
    device const float* A_log [[buffer(3)]],
    device const float* dt_bias [[buffer(4)]],
    device float* ssm_state [[buffer(5)]],
    device bfloat* out [[buffer(6)]],
    device const int* d_slots [[buffer(7)]],
    constant Dory2GdpParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_dims [[threads_per_threadgroup]])
{
    uint hv = tgid.x;
    if (hv >= p.HV) return;
    uint batch_b = (p.is_batch != 0u) ? tgid.y : 0u;
    if (p.is_batch != 0u && batch_b >= p.T) return;

    uint rep = p.HV / p.H;
    uint h = hv / rep;
    uint vdim = p.HV * p.V;
    uint kdim = p.H * p.K;
    uint cdim = p.M * vdim + (p.M + 1u) * kdim;

    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint n_sg = tg_dims.x >> 5u;

    long ssm_base = (p.is_batch != 0u) ? (long(d_slots[batch_b]) * long(p.slot_stride)) : 0L;
    device float* S_h = ssm_state + ssm_base + long(hv) * long(p.V) * long(p.K);

    threadgroup float s_q[64];
    threadgroup float s_k[4][64];
    threadgroup float s_v[4][32];
    threadgroup float s_beta[4];
    threadgroup float s_decay;
    threadgroup float s_red[32];

    float2 s_reg[4];
    for (uint i = 0u; i < 4u; ++i) {
        uint r = sg + i * n_sg;
        if (r < p.V && (lane * 2u + 1u) < p.K) {
            s_reg[i] = reinterpret_cast<device const float2*>(S_h + long(r) * long(p.K))[lane];
        } else {
            s_reg[i] = float2(0.0f);
        }
    }

    float neg_A = -exp(A_log[hv]);
    float dt_b = dt_bias[hv];
    float scale = rsqrt(float(p.K));
    uint t_begin = (p.is_batch != 0u) ? batch_b : 0u;
    uint t_end = (p.is_batch != 0u) ? (batch_b + 1u) : p.T;
    bool fast_m3_k64 = (p.K == 64u && p.V == 32u && p.M == 3u && n_sg >= 8u);

    for (uint t = t_begin; t < t_end; ++t) {
        device const bfloat* row = conv_out + long(t) * long(cdim);
        if (fast_m3_k64) {
            uint c0 = lane * 2u;
            if (sg == 0u) {
                long qoff = long(3u) * long(vdim) + long(3u) * long(kdim) + long(h) * 64L + long(c0);
                float q0 = float(row[qoff]);
                float q1 = float(row[qoff + 1L]);
                float qinv = scale * rsqrt(simd_sum(q0 * q0 + q1 * q1) + 1e-6f);
                s_q[c0] = q0 * qinv;
                s_q[c0 + 1u] = q1 * qinv;
            } else if (sg <= 3u) {
                uint s = sg - 1u;
                long koff = long(3u) * long(vdim) + long(s) * long(kdim) + long(h) * 64L + long(c0);
                float k0 = float(row[koff]);
                float k1 = float(row[koff + 1L]);
                float kinv = rsqrt(simd_sum(k0 * k0 + k1 * k1) + 1e-6f);
                s_k[s][c0] = k0 * kinv;
                s_k[s][c0 + 1u] = k1 * kinv;
            } else if (sg <= 6u) {
                uint s = sg - 4u;
                s_v[s][lane] = float(row[long(s) * long(vdim) + long(hv) * 32L + long(lane)]);
            } else if (sg == 7u && lane == 0u) {
                float a_val = float(a_in[long(t) * long(p.HV) + long(hv)]);
                s_decay = exp(neg_A * dory2_softplus(a_val + dt_b));
                for (uint s = 0u; s < 3u; ++s) {
                    float bv = float(b_in[(long(t) * 3L + long(s)) * long(p.HV) + long(hv)]);
                    s_beta[s] = dory2_sigmoid(bv);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            if (tid == 0u) {
                float a_val = float(a_in[long(t) * long(p.HV) + long(hv)]);
                float g = neg_A * dory2_softplus(a_val + dt_b);
                s_decay = exp(g);
                for (uint s = 0u; s < p.M; ++s) {
                    float bv = float(b_in[(long(t) * long(p.M) + long(s)) * long(p.HV) + long(hv)]);
                    s_beta[s] = dory2_sigmoid(bv);
                }
            }
            if (tid < p.K) {
                s_q[tid] = float(row[long(p.M) * long(vdim) + long(p.M) * long(kdim) + long(h) * long(p.K) + long(tid)]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float qsq = (tid < p.K) ? (s_q[tid] * s_q[tid]) : 0.0f;
            float qinv = scale * rsqrt(dory2_tg_sum(qsq, s_red, tid, tg_dims.x) + 1e-6f);
            if (tid < p.K) s_q[tid] *= qinv;

            for (uint s = 0u; s < p.M; ++s) {
                if (tid < p.K) {
                    s_k[s][tid] = float(row[long(p.M) * long(vdim) + long(s) * long(kdim) + long(h) * long(p.K) + long(tid)]);
                }
                if (tid < p.V) {
                    s_v[s][tid] = float(row[long(s) * long(vdim) + long(hv) * long(p.V) + long(tid)]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float ksq = (tid < p.K) ? (s_k[s][tid] * s_k[s][tid]) : 0.0f;
                float kinv = rsqrt(dory2_tg_sum(ksq, s_red, tid, tg_dims.x) + 1e-6f);
                if (tid < p.K) s_k[s][tid] *= kinv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        float dm = s_decay;
        for (uint i = 0u; i < 4u; ++i) s_reg[i] *= dm;

        uint c0 = lane * 2u;
        for (uint s = 0u; s < p.M; ++s) {
            float2 kv = float2(s_k[s][c0], s_k[s][c0 + 1u]);
            float bs = s_beta[s];
            for (uint i = 0u; i < 4u; ++i) {
                uint r = sg + i * n_sg;
                if (r < p.V) {
                    float pred = simd_sum(dot(s_reg[i], kv));
                    float dv = (s_v[s][r] - pred) * bs;
                    s_reg[i] = fma(float2(dv), kv, s_reg[i]);
                }
            }
        }

        float2 qv = float2(s_q[c0], s_q[c0 + 1u]);
        for (uint i = 0u; i < 4u; ++i) {
            uint r = sg + i * n_sg;
            if (r < p.V) {
                float acc = simd_sum(dot(s_reg[i], qv));
                if (lane == 0u) {
                    out[long(t) * long(vdim) + long(hv) * long(p.V) + long(r)] = bfloat(acc);
                }
            }
        }
        if (t + 1u < t_end) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = 0u; i < 4u; ++i) {
        uint r = sg + i * n_sg;
        if (r < p.V && (lane * 2u + 1u) < p.K) {
            reinterpret_cast<device float2*>(S_h + long(r) * long(p.K))[lane] = s_reg[i];
        }
    }
}

kernel void dory2_gdp_recurrence_ckpt(
    device const bfloat* conv_out [[buffer(0)]],
    device const bfloat* b_in [[buffer(1)]],
    device const bfloat* a_in [[buffer(2)]],
    device const float* A_log [[buffer(3)]],
    device const float* dt_bias [[buffer(4)]],
    device float* ssm_state [[buffer(5)]],
    device bfloat* out [[buffer(6)]],
    device float* ssm_ckpt [[buffer(7)]],
    constant Dory2GdpParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_dims [[threads_per_threadgroup]])
{
    uint hv = tgid.x;
    if (hv >= p.HV) return;

    uint rep = p.HV / p.H;
    uint h = hv / rep;
    uint vdim = p.HV * p.V;
    uint kdim = p.H * p.K;
    uint cdim = p.M * vdim + (p.M + 1u) * kdim;

    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint n_sg = tg_dims.x >> 5u;

    device float* S_h = ssm_state + long(hv) * long(p.V) * long(p.K);
    long ckpt_stride = long(p.HV) * long(p.V) * long(p.K);

    threadgroup float s_q[64];
    threadgroup float s_k[4][64];
    threadgroup float s_v[4][32];
    threadgroup float s_beta[4];
    threadgroup float s_decay;
    threadgroup float s_red[32];

    float2 s_reg[4];
    for (uint i = 0u; i < 4u; ++i) {
        uint r = sg + i * n_sg;
        if (r < p.V && (lane * 2u + 1u) < p.K) {
            s_reg[i] = reinterpret_cast<device const float2*>(S_h + long(r) * long(p.K))[lane];
        } else {
            s_reg[i] = float2(0.0f);
        }
    }

    float neg_A = -exp(A_log[hv]);
    float dt_b = dt_bias[hv];
    float scale = rsqrt(float(p.K));
    bool fast_m3_k64 = (p.K == 64u && p.V == 32u && p.M == 3u && n_sg >= 8u);

    for (uint t = 0u; t < p.T; ++t) {
        device const bfloat* row = conv_out + long(t) * long(cdim);
        if (fast_m3_k64) {
            uint c0 = lane * 2u;
            if (sg == 0u) {
                long qoff = long(3u) * long(vdim) + long(3u) * long(kdim) + long(h) * 64L + long(c0);
                float q0 = float(row[qoff]);
                float q1 = float(row[qoff + 1L]);
                float qinv = scale * rsqrt(simd_sum(q0 * q0 + q1 * q1) + 1e-6f);
                s_q[c0] = q0 * qinv;
                s_q[c0 + 1u] = q1 * qinv;
            } else if (sg <= 3u) {
                uint s = sg - 1u;
                long koff = long(3u) * long(vdim) + long(s) * long(kdim) + long(h) * 64L + long(c0);
                float k0 = float(row[koff]);
                float k1 = float(row[koff + 1L]);
                float kinv = rsqrt(simd_sum(k0 * k0 + k1 * k1) + 1e-6f);
                s_k[s][c0] = k0 * kinv;
                s_k[s][c0 + 1u] = k1 * kinv;
            } else if (sg <= 6u) {
                uint s = sg - 4u;
                s_v[s][lane] = float(row[long(s) * long(vdim) + long(hv) * 32L + long(lane)]);
            } else if (sg == 7u && lane == 0u) {
                float a_val = float(a_in[long(t) * long(p.HV) + long(hv)]);
                s_decay = exp(neg_A * dory2_softplus(a_val + dt_b));
                for (uint s = 0u; s < 3u; ++s) {
                    float bv = float(b_in[(long(t) * 3L + long(s)) * long(p.HV) + long(hv)]);
                    s_beta[s] = dory2_sigmoid(bv);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            if (tid == 0u) {
                float a_val = float(a_in[long(t) * long(p.HV) + long(hv)]);
                s_decay = exp(neg_A * dory2_softplus(a_val + dt_b));
                for (uint s = 0u; s < p.M; ++s) {
                    float bv = float(b_in[(long(t) * long(p.M) + long(s)) * long(p.HV) + long(hv)]);
                    s_beta[s] = dory2_sigmoid(bv);
                }
            }
            if (tid < p.K) s_q[tid] = float(row[long(p.M) * long(vdim) + long(p.M) * long(kdim) + long(h) * long(p.K) + long(tid)]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float qsq = (tid < p.K) ? (s_q[tid] * s_q[tid]) : 0.0f;
            float qinv = scale * rsqrt(dory2_tg_sum(qsq, s_red, tid, tg_dims.x) + 1e-6f);
            if (tid < p.K) s_q[tid] *= qinv;
            for (uint s = 0u; s < p.M; ++s) {
                if (tid < p.K) s_k[s][tid] = float(row[long(p.M) * long(vdim) + long(s) * long(kdim) + long(h) * long(p.K) + long(tid)]);
                if (tid < p.V) s_v[s][tid] = float(row[long(s) * long(vdim) + long(hv) * long(p.V) + long(tid)]);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float ksq = (tid < p.K) ? (s_k[s][tid] * s_k[s][tid]) : 0.0f;
                float kinv = rsqrt(dory2_tg_sum(ksq, s_red, tid, tg_dims.x) + 1e-6f);
                if (tid < p.K) s_k[s][tid] *= kinv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        float dm = s_decay;
        for (uint i = 0u; i < 4u; ++i) s_reg[i] *= dm;

        uint c0 = lane * 2u;
        for (uint s = 0u; s < p.M; ++s) {
            float2 kv = float2(s_k[s][c0], s_k[s][c0 + 1u]);
            float bs = s_beta[s];
            for (uint i = 0u; i < 4u; ++i) {
                uint r = sg + i * n_sg;
                if (r < p.V) {
                    float pred = simd_sum(dot(s_reg[i], kv));
                    float dv = (s_v[s][r] - pred) * bs;
                    s_reg[i] = fma(float2(dv), kv, s_reg[i]);
                }
            }
        }

        float2 qv = float2(s_q[c0], s_q[c0 + 1u]);
        for (uint i = 0u; i < 4u; ++i) {
            uint r = sg + i * n_sg;
            if (r < p.V) {
                float acc = simd_sum(dot(s_reg[i], qv));
                if (lane == 0u) {
                    out[long(t) * long(vdim) + long(hv) * long(p.V) + long(r)] = bfloat(acc);
                }
            }
        }
        if (t + 1u < p.T) {
            device float* C_h = ssm_ckpt + long(t) * ckpt_stride + long(hv) * long(p.V) * long(p.K);
            for (uint i = 0u; i < 4u; ++i) {
                uint r = sg + i * n_sg;
                if (r < p.V && (lane * 2u + 1u) < p.K) {
                    reinterpret_cast<device float2*>(C_h + long(r) * long(p.K))[lane] = s_reg[i];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    for (uint i = 0u; i < 4u; ++i) {
        uint r = sg + i * n_sg;
        if (r < p.V && (lane * 2u + 1u) < p.K) {
            reinterpret_cast<device float2*>(S_h + long(r) * long(p.K))[lane] = s_reg[i];
        }
    }
}

kernel void dory2_gdp_gated_group_rmsnorm(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* z [[buffer(1)]],
    device const bfloat* weight [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant Dory2GroupNormParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_dims [[threads_per_threadgroup]])
{
    uint g = tgid.x;
    uint t = tgid.y;
    uint n_groups = p.D / p.group_size;
    if (g >= n_groups || t >= p.T) return;

    threadgroup float scratch[32];
    long row_base = long(t) * long(p.D) + long(g) * long(p.group_size);
    uint w_base = g * p.group_size;

    float y0 = 0.0f, y1 = 0.0f;
    if (p.group_size <= tg_dims.x * 2u) {
        float ss = 0.0f;
        if (tid < p.group_size) {
            y0 = float(x[row_base + long(tid)]) * dory2_silu(float(z[row_base + long(tid)]));
            ss = fma(y0, y0, ss);
        }
        uint i1 = tid + tg_dims.x;
        if (i1 < p.group_size) {
            y1 = float(x[row_base + long(i1)]) * dory2_silu(float(z[row_base + long(i1)]));
            ss = fma(y1, y1, ss);
        }
        float total = dory2_tg_sum(ss, scratch, tid, tg_dims.x);
        float rstd = rsqrt(total / float(p.group_size) + p.eps);
        if (tid < p.group_size) {
            out[row_base + long(tid)] = bfloat(float(bfloat(y0 * rstd)) * float(weight[w_base + tid]));
        }
        if (i1 < p.group_size) {
            out[row_base + long(i1)] = bfloat(float(bfloat(y1 * rstd)) * float(weight[w_base + i1]));
        }
        return;
    }

    float ss = 0.0f;
    for (uint i = tid; i < p.group_size; i += tg_dims.x) {
        float y = float(x[row_base + long(i)]) * dory2_silu(float(z[row_base + long(i)]));
        ss = fma(y, y, ss);
    }
    float total = dory2_tg_sum(ss, scratch, tid, tg_dims.x);
    float rstd = rsqrt(total / float(p.group_size) + p.eps);
    for (uint i = tid; i < p.group_size; i += tg_dims.x) {
        float y = float(x[row_base + long(i)]) * dory2_silu(float(z[row_base + long(i)]));
        out[row_base + long(i)] = bfloat(float(bfloat(y * rstd)) * float(weight[w_base + i]));
    }
}

kernel void dory2_kv_cache_write(
    device const bfloat* k_in [[buffer(0)]],
    device const bfloat* v_in [[buffer(1)]],
    device bfloat* k_cache [[buffer(2)]],
    device bfloat* v_cache [[buffer(3)]],
    device const int* block_table [[buffer(4)]],
    device const int* d_positions [[buffer(5)]],
    constant Dory2KvWriteParams& p [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint kv_dim = p.n_kv_heads * p.head_dim;
    uint idx = gid.x;
    uint t = gid.y;
    if (idx >= kv_dim || t >= p.T) return;
    uint pos = (p.is_batch != 0u) ? uint(d_positions[t]) : (p.start_pos + t);
    uint phys_pos = (uint(block_table[pos >> 6u]) << 6u) | (pos & 63u);
    long dst = long(phys_pos) * long(kv_dim) + long(idx);
    long src = long(t) * long(kv_dim) + long(idx);
    k_cache[dst] = k_in[src];
    v_cache[dst] = v_in[src];
}

kernel void dory2_kv_cache_write_fp8(
    device const bfloat* k_in [[buffer(0)]],
    device const bfloat* v_in [[buffer(1)]],
    device uchar* k_cache [[buffer(2)]],
    device uchar* v_cache [[buffer(3)]],
    device float* k_scale [[buffer(4)]],
    device float* v_scale [[buffer(5)]],
    device const int* block_table [[buffer(6)]],
    device const int* d_positions [[buffer(7)]],
    constant Dory2KvWriteParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint kv_h = tgid.x;
    uint t = tgid.y;
    if (kv_h >= p.n_kv_heads || t >= p.T) return;
    uint lane = tid & 31u;
    uint pos = (p.is_batch != 0u) ? uint(d_positions[t]) : (p.start_pos + t);
    uint phys_pos = (uint(block_table[pos >> 6u]) << 6u) | (pos & 63u);
    long src_off = (long(t) * long(p.n_kv_heads) + long(kv_h)) * long(p.head_dim);
    float4 k4 = float4(reinterpret_cast<device const bfloat4*>(k_in + src_off)[lane]);
    float4 v4 = float4(reinterpret_cast<device const bfloat4*>(v_in + src_off)[lane]);
    float km = max(max(fabs(k4.x), fabs(k4.y)), max(fabs(k4.z), fabs(k4.w)));
    float vm = max(max(fabs(v4.x), fabs(v4.y)), max(fabs(v4.z), fabs(v4.w)));
    float k_amax = simd_max(km);
    float v_amax = simd_max(vm);
    float ks = (k_amax > 0.0f) ? (k_amax / 448.0f) : 1.0f;
    float vs = (v_amax > 0.0f) ? (v_amax / 448.0f) : 1.0f;
    float inv_ks = 1.0f / ks;
    float inv_vs = 1.0f / vs;
    long sc_idx = long(phys_pos) * long(p.n_kv_heads) + long(kv_h);
    if (lane == 0u) {
        k_scale[sc_idx] = ks;
        v_scale[sc_idx] = vs;
    }
    device uchar4* kdst = reinterpret_cast<device uchar4*>(k_cache + sc_idx * long(p.head_dim));
    device uchar4* vdst = reinterpret_cast<device uchar4*>(v_cache + sc_idx * long(p.head_dim));
    kdst[lane] = uchar4(
        dory2_f32_to_e4m3(k4.x * inv_ks), dory2_f32_to_e4m3(k4.y * inv_ks),
        dory2_f32_to_e4m3(k4.z * inv_ks), dory2_f32_to_e4m3(k4.w * inv_ks));
    vdst[lane] = uchar4(
        dory2_f32_to_e4m3(v4.x * inv_vs), dory2_f32_to_e4m3(v4.y * inv_vs),
        dory2_f32_to_e4m3(v4.z * inv_vs), dory2_f32_to_e4m3(v4.w * inv_vs));
}

kernel void dory2_gqa_attn(
    device const bfloat* q_in [[buffer(0)]],
    device const bfloat* k_cache [[buffer(1)]],
    device const bfloat* v_cache [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    device const int* block_table [[buffer(4)]],
    device const int* d_positions [[buffer(5)]],
    constant Dory2AttnParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_dims [[threads_per_threadgroup]])
{
    uint qh = tgid.x;
    uint t = tgid.y;
    if (qh >= p.n_q_heads || t >= p.T) return;
    uint kv_h = qh / (p.n_q_heads / p.n_kv_heads);
    uint kv_dim = p.n_kv_heads * p.head_dim;
    uint q_dim = p.n_q_heads * p.head_dim;

    uint seq_len = (p.is_batch != 0u) ? (uint(d_positions[t]) + 1u) : (p.start_pos + t + 1u);

    device const bfloat* qr = q_in + long(t) * long(q_dim) + long(qh) * long(p.head_dim);

    uint lane = tid & 31u;
    float4 q4 = float4(reinterpret_cast<device const bfloat4*>(qr)[lane]);
    float4 acc = float4(0.0f);
    float m_max = -INFINITY;
    float l_sum = 0.0f;

    for (uint pos = 0u; pos < seq_len; ++pos) {
        uint phys_pos = (uint(block_table[pos >> 6u]) << 6u) | (pos & 63u);
        long off = long(phys_pos) * long(kv_dim) + long(kv_h) * long(p.head_dim);
        float4 k4 = float4(reinterpret_cast<device const bfloat4*>(k_cache + off)[lane]);
        float score = simd_sum(dot(q4, k4)) * p.scale;
        float m_new = max(m_max, score);
        float exp_old = (m_max == -INFINITY) ? 0.0f : exp(m_max - m_new);
        float exp_cur = exp(score - m_new);
        l_sum = l_sum * exp_old + exp_cur;
        float4 v4 = float4(reinterpret_cast<device const bfloat4*>(v_cache + off)[lane]);
        acc = acc * exp_old + v4 * exp_cur;
        m_max = m_new;
    }

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    device bfloat4* dst4 = reinterpret_cast<device bfloat4*>(out + long(t) * long(q_dim) + long(qh) * long(p.head_dim));
    dst4[lane] = bfloat4(acc * inv_l);
}

kernel void dory2_gqa_attn_fp8(
    device const bfloat* q_in [[buffer(0)]],
    device const uchar* k_cache [[buffer(1)]],
    device const uchar* v_cache [[buffer(2)]],
    device const float* k_scale [[buffer(3)]],
    device const float* v_scale [[buffer(4)]],
    device bfloat* out [[buffer(5)]],
    device const int* block_table [[buffer(6)]],
    device const int* d_positions [[buffer(7)]],
    constant Dory2AttnParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint qh = tgid.x;
    uint t = tgid.y;
    if (qh >= p.n_q_heads || t >= p.T) return;
    uint kv_h = qh / (p.n_q_heads / p.n_kv_heads);
    uint q_dim = p.n_q_heads * p.head_dim;
    uint seq_len = (p.is_batch != 0u) ? (uint(d_positions[t]) + 1u) : (p.start_pos + t + 1u);

    device const bfloat* qr = q_in + long(t) * long(q_dim) + long(qh) * long(p.head_dim);
    uint lane = tid & 31u;
    float4 q4 = float4(reinterpret_cast<device const bfloat4*>(qr)[lane]);
    float4 acc = float4(0.0f);
    float m_max = -INFINITY;
    float l_sum = 0.0f;

    for (uint pos = 0u; pos < seq_len; ++pos) {
        uint phys_pos = (uint(block_table[pos >> 6u]) << 6u) | (pos & 63u);
        long sc_idx = long(phys_pos) * long(p.n_kv_heads) + long(kv_h);
        long off = sc_idx * long(p.head_dim);
        uchar4 kb = reinterpret_cast<device const uchar4*>(k_cache + off)[lane];
        float4 k4 = float4(kDory2Fp8E4M3Lut[kb.x], kDory2Fp8E4M3Lut[kb.y], kDory2Fp8E4M3Lut[kb.z], kDory2Fp8E4M3Lut[kb.w]);
        float score = simd_sum(dot(q4, k4)) * (p.scale * k_scale[sc_idx]);
        float m_new = max(m_max, score);
        float exp_old = (m_max == -INFINITY) ? 0.0f : exp(m_max - m_new);
        float exp_cur = exp(score - m_new);
        l_sum = l_sum * exp_old + exp_cur;
        uchar4 vb = reinterpret_cast<device const uchar4*>(v_cache + off)[lane];
        float4 v4 = float4(kDory2Fp8E4M3Lut[vb.x], kDory2Fp8E4M3Lut[vb.y], kDory2Fp8E4M3Lut[vb.z], kDory2Fp8E4M3Lut[vb.w]);
        acc = acc * exp_old + v4 * (exp_cur * v_scale[sc_idx]);
        m_max = m_new;
    }

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    device bfloat4* dst4 = reinterpret_cast<device bfloat4*>(out + long(t) * long(q_dim) + long(qh) * long(p.head_dim));
    dst4[lane] = bfloat4(acc * inv_l);
}

kernel void dory2_gqa_attn_splitk(
    device const bfloat* q_in [[buffer(0)]],
    device const bfloat* k_cache [[buffer(1)]],
    device const bfloat* v_cache [[buffer(2)]],
    device const int* block_table [[buffer(3)]],
    device const int* d_positions [[buffer(4)]],
    device float* part_o [[buffer(5)]],
    device float* part_ml [[buffer(6)]],
    constant Dory2AttnSplitKParams& p [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tg_dims [[threads_per_threadgroup]])
{
    uint kv_h = tgid.x;
    uint sp = tgid.y;
    if (kv_h >= p.n_kv_heads || sp >= p.n_splits) return;
    uint gqa_ratio = p.n_q_heads / p.n_kv_heads;
    uint t_tile = max(1u, min(8u, 32u / gqa_ratio));
    uint t_base = tgid.z * t_tile;
    if (t_base >= p.T) return;
    uint nt = min(t_tile, p.T - t_base);
    uint n_warps = gqa_ratio * nt;
    uint warp = tid >> 5u;
    uint lane = tid & 31u;
    uint kv_dim = p.n_kv_heads * p.head_dim;
    uint q_dim = p.n_q_heads * p.head_dim;

    uint max_seq_len = 0u;
    if (p.is_batch != 0u) {
        for (uint i = 0u; i < nt; ++i) {
            max_seq_len = max(max_seq_len, uint(d_positions[t_base + i]) + 1u);
        }
    } else {
        max_seq_len = p.start_pos + t_base + nt;
    }
    uint chunk = (max_seq_len + p.n_splits - 1u) / p.n_splits;
    uint p0 = sp * chunk;
    uint p1 = min(max_seq_len, p0 + chunk);

    uint t = 0u;
    uint qh = 0u;
    uint my_q_pos = 0u;
    float4 q4 = float4(0.0f);
    if (warp < n_warps) {
        uint t_loc = warp / gqa_ratio;
        uint g = warp - t_loc * gqa_ratio;
        t = t_base + t_loc;
        qh = kv_h * gqa_ratio + g;
        my_q_pos = (p.is_batch != 0u) ? uint(d_positions[t]) : (p.start_pos + t);
        if (p0 < p1) {
            device const bfloat* qr = q_in + long(t) * long(q_dim) + long(qh) * long(p.head_dim);
            q4 = float4(reinterpret_cast<device const bfloat4*>(qr)[lane]);
        }
    }

    float4 acc = float4(0.0f);
    float m_max = -INFINITY;
    float l_sum = 0.0f;

    threadgroup bfloat4 sK[16 * 32];
    threadgroup bfloat4 sV[16 * 32];

    for (uint kp0 = p0; kp0 < p1; kp0 += 16u) {
        uint n_kv = min(16u, p1 - kp0);
        for (uint i = tid; i < n_kv * 32u; i += tg_dims.x) {
            uint r = i >> 5u;
            uint c = i & 31u;
            uint kp = kp0 + r;
            uint phys = (uint(block_table[kp >> 6u]) << 6u) | (kp & 63u);
            long off = long(phys) * long(kv_dim) + long(kv_h) * long(p.head_dim);
            sK[r * 32u + c] = reinterpret_cast<device const bfloat4*>(k_cache + off)[c];
            sV[r * 32u + c] = reinterpret_cast<device const bfloat4*>(v_cache + off)[c];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (warp < n_warps && my_q_pos >= kp0) {
            uint lim = min(n_kv, my_q_pos - kp0 + 1u);
            for (uint j = 0u; j < lim; ++j) {
                float4 k4 = float4(sK[j * 32u + lane]);
                float score = simd_sum(dot(q4, k4)) * p.scale;
                float m_new = max(m_max, score);
                float exp_old = (m_max == -INFINITY) ? 0.0f : exp(m_max - m_new);
                float exp_cur = exp(score - m_new);
                l_sum = l_sum * exp_old + exp_cur;
                float4 v4 = float4(sV[j * 32u + lane]);
                acc = acc * exp_old + v4 * exp_cur;
                m_max = m_new;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (warp < n_warps) {
        long slot_idx = (long(t) * long(p.n_q_heads) + long(qh)) * long(p.n_splits) + long(sp);
        device float4* dst_o = reinterpret_cast<device float4*>(part_o + slot_idx * long(p.head_dim));
        dst_o[lane] = acc;
        if (lane == 0u) {
            part_ml[slot_idx * 2L + 0L] = m_max;
            part_ml[slot_idx * 2L + 1L] = l_sum;
        }
    }
}

kernel void dory2_gqa_attn_splitk_fp8(
    device const bfloat* q_in [[buffer(0)]],
    device const uchar* k_cache [[buffer(1)]],
    device const uchar* v_cache [[buffer(2)]],
    device const float* k_scale [[buffer(3)]],
    device const float* v_scale [[buffer(4)]],
    device const int* block_table [[buffer(5)]],
    device const int* d_positions [[buffer(6)]],
    device float* part_o [[buffer(7)]],
    device float* part_ml [[buffer(8)]],
    constant Dory2AttnSplitKParams& p [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tg_dims [[threads_per_threadgroup]])
{
    uint kv_h = tgid.x;
    uint sp = tgid.y;
    if (kv_h >= p.n_kv_heads || sp >= p.n_splits) return;
    uint gqa_ratio = p.n_q_heads / p.n_kv_heads;
    uint t_tile = max(1u, min(8u, 32u / gqa_ratio));
    uint t_base = tgid.z * t_tile;
    if (t_base >= p.T) return;
    uint nt = min(t_tile, p.T - t_base);
    uint n_warps = gqa_ratio * nt;
    uint warp = tid >> 5u;
    uint lane = tid & 31u;
    uint q_dim = p.n_q_heads * p.head_dim;

    uint max_seq_len = 0u;
    if (p.is_batch != 0u) {
        for (uint i = 0u; i < nt; ++i) {
            max_seq_len = max(max_seq_len, uint(d_positions[t_base + i]) + 1u);
        }
    } else {
        max_seq_len = p.start_pos + t_base + nt;
    }
    uint chunk = (max_seq_len + p.n_splits - 1u) / p.n_splits;
    uint p0 = sp * chunk;
    uint p1 = min(max_seq_len, p0 + chunk);

    uint t = 0u;
    uint qh = 0u;
    uint my_q_pos = 0u;
    float4 q4 = float4(0.0f);
    if (warp < n_warps) {
        uint t_loc = warp / gqa_ratio;
        uint g = warp - t_loc * gqa_ratio;
        t = t_base + t_loc;
        qh = kv_h * gqa_ratio + g;
        my_q_pos = (p.is_batch != 0u) ? uint(d_positions[t]) : (p.start_pos + t);
        if (p0 < p1) {
            device const bfloat* qr = q_in + long(t) * long(q_dim) + long(qh) * long(p.head_dim);
            q4 = float4(reinterpret_cast<device const bfloat4*>(qr)[lane]);
        }
    }

    float4 acc = float4(0.0f);
    float m_max = -INFINITY;
    float l_sum = 0.0f;

    threadgroup bfloat4 sK[16 * 32];
    threadgroup bfloat4 sV[16 * 32];

    for (uint kp0 = p0; kp0 < p1; kp0 += 16u) {
        uint n_kv = min(16u, p1 - kp0);
        for (uint i = tid; i < n_kv * 32u; i += tg_dims.x) {
            uint r = i >> 5u;
            uint c = i & 31u;
            uint kp = kp0 + r;
            uint phys = (uint(block_table[kp >> 6u]) << 6u) | (kp & 63u);
            long sc_idx = long(phys) * long(p.n_kv_heads) + long(kv_h);
            long off = sc_idx * long(p.head_dim);
            float ks = simd_broadcast_first(c == 0u ? k_scale[sc_idx] : 0.0f);
            float vs = simd_broadcast_first(c == 0u ? v_scale[sc_idx] : 0.0f);
            uchar4 kb = reinterpret_cast<device const uchar4*>(k_cache + off)[c];
            uchar4 vb = reinterpret_cast<device const uchar4*>(v_cache + off)[c];
            sK[r * 32u + c] = bfloat4(dory2_e4m3x4_to_f32(kb) * ks);
            sV[r * 32u + c] = bfloat4(dory2_e4m3x4_to_f32(vb) * vs);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (warp < n_warps && my_q_pos >= kp0) {
            uint lim = min(n_kv, my_q_pos - kp0 + 1u);
            for (uint j = 0u; j < lim; ++j) {
                float4 k4 = float4(sK[j * 32u + lane]);
                float score = simd_sum(dot(q4, k4)) * p.scale;
                float m_new = max(m_max, score);
                float exp_old = (m_max == -INFINITY) ? 0.0f : exp(m_max - m_new);
                float exp_cur = exp(score - m_new);
                l_sum = l_sum * exp_old + exp_cur;
                float4 v4 = float4(sV[j * 32u + lane]);
                acc = acc * exp_old + v4 * exp_cur;
                m_max = m_new;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (warp < n_warps) {
        long slot_idx = (long(t) * long(p.n_q_heads) + long(qh)) * long(p.n_splits) + long(sp);
        device float4* dst_o = reinterpret_cast<device float4*>(part_o + slot_idx * long(p.head_dim));
        dst_o[lane] = acc;
        if (lane == 0u) {
            part_ml[slot_idx * 2L + 0L] = m_max;
            part_ml[slot_idx * 2L + 1L] = l_sum;
        }
    }
}

kernel void dory2_gqa_attn_splitk_reduce(
    device const float* part_o [[buffer(0)]],
    device const float* part_ml [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant Dory2AttnSplitKParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint qh = tgid.x;
    uint t = tgid.y;
    if (qh >= p.n_q_heads || t >= p.T) return;
    uint lane = tid & 31u;
    uint q_dim = p.n_q_heads * p.head_dim;
    long base = (long(t) * long(p.n_q_heads) + long(qh)) * long(p.n_splits);

    float m_tot = -INFINITY;
    for (uint s = 0u; s < p.n_splits; ++s) {
        float ms = part_ml[(base + long(s)) * 2L + 0L];
        m_tot = max(m_tot, ms);
    }

    float l_tot = 0.0f;
    float4 acc_tot = float4(0.0f);
    for (uint s = 0u; s < p.n_splits; ++s) {
        float ls = part_ml[(base + long(s)) * 2L + 1L];
        if (ls <= 0.0f) continue;
        float ms = part_ml[(base + long(s)) * 2L + 0L];
        float w = exp(ms - m_tot);
        l_tot += ls * w;
        device const float4* src_o = reinterpret_cast<device const float4*>(part_o + (base + long(s)) * long(p.head_dim));
        acc_tot += src_o[lane] * w;
    }

    float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    device bfloat4* dst4 = reinterpret_cast<device bfloat4*>(out + long(t) * long(q_dim) + long(qh) * long(p.head_dim));
    dst4[lane] = bfloat4(acc_tot * inv_l);
}

#if __METAL_VERSION__ >= 400
kernel void dory2_gqa_attn_prefill_mpp(
    device const bfloat* q_in [[buffer(0)]],
    device const bfloat* k_cache [[buffer(1)]],
    device const bfloat* v_cache [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant Dory2AttnParams& p [[buffer(4)]],
    device const int* block_table [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint qh = tgid.x;
    uint tg_t_base = tgid.y * 32u;
    if (qh >= p.n_q_heads || tg_t_base >= p.T) return;
    uint nt = min(32u, p.T - tg_t_base);
    uint kv_h = qh / (p.n_q_heads / p.n_kv_heads);
    uint kv_dim = p.n_kv_heads * p.head_dim;
    uint q_dim = p.n_q_heads * p.head_dim;
    uint k_end_max = p.start_pos + tg_t_base + nt;

    threadgroup bfloat sQ[32 * 128];
    threadgroup bfloat sKV[32 * 128];
    threadgroup float sS[32 * 32];
    threadgroup bfloat sP[32 * 32];
    threadgroup float sM[32];
    threadgroup float sL[32];
    threadgroup float sAlpha[32];

    uint r_load = tid >> 2u;
    uint c_load = (tid & 3u) * 32u;

    if (r_load < nt) {
        device const bfloat4* qp = reinterpret_cast<device const bfloat4*>(
            q_in + long(tg_t_base + r_load) * long(q_dim) + long(qh) * 128L + long(c_load));
        threadgroup bfloat4* dq = reinterpret_cast<threadgroup bfloat4*>(sQ + r_load * 128u + c_load);
        for (uint i = 0u; i < 8u; ++i) {
            dq[i] = bfloat4(float4(qp[i]) * p.scale);
        }
    } else {
        threadgroup bfloat4* dq = reinterpret_cast<threadgroup bfloat4*>(sQ + r_load * 128u + c_load);
        for (uint i = 0u; i < 8u; ++i) dq[i] = bfloat4(bfloat(0.0f));
    }
    if (tid < 32u) {
        sM[tid] = -1e30f;
        sL[tid] = 0.0f;
        sAlpha[tid] = 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto tQ = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>(sQ, extents<int32_t, 128, 32>());
    auto tK = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>(sKV, extents<int32_t, 128, 32>());
    auto tS = tensor<threadgroup float, extents<int32_t, 32, 32>, tensor_inline>(sS, extents<int32_t, 32, 32>());
    auto tP = tensor<threadgroup bfloat, extents<int32_t, 32, 32>, tensor_inline>(sP, extents<int32_t, 32, 32>());
    auto tV = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>(sKV, extents<int32_t, 128, 32>());

    constexpr auto descQK = matmul2d_descriptor(32, 32, 128, false, true, true);
    matmul2d<descQK, execution_simdgroups<4>> opQK;
    constexpr auto descPV = matmul2d_descriptor(32, 128, 32, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descPV, execution_simdgroups<4>> opPV;
    auto cO = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    for (uint i = 0u; i < cO.get_capacity(); ++i) if (cO.is_valid_element(i)) cO[i] = 0.0f;

    for (uint kp0 = 0u; kp0 < k_end_max; kp0 += 32u) {
        uint n_kv = min(32u, k_end_max - kp0);
        uint phys_kp = 0u;
        if (r_load < n_kv) {
            uint kp = kp0 + r_load;
            phys_kp = (uint(block_table[kp >> 6u]) << 6u) | (kp & 63u);
        }
        threadgroup bfloat4* dkv = reinterpret_cast<threadgroup bfloat4*>(sKV + r_load * 128u + c_load);
        if (r_load < n_kv) {
            device const bfloat4* kp4 = reinterpret_cast<device const bfloat4*>(
                k_cache + long(phys_kp) * long(kv_dim) + long(kv_h) * 128L + long(c_load));
            for (uint i = 0u; i < 8u; ++i) dkv[i] = kp4[i];
        } else {
            for (uint i = 0u; i < 8u; ++i) dkv[i] = bfloat4(bfloat(0.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        opQK.run(tQ, tK, tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            uint q_row = tid >> 2u;
            uint sub_c = tid & 3u;
            uint j0_s = sub_c * 8u;
            if (q_row < nt) {
                uint qp = p.start_pos + tg_t_base + q_row;
                float vals[8];
                float m_loc = -1e30f;
                for (uint jj = 0u; jj < 8u; ++jj) {
                    uint j = j0_s + jj;
                    uint kp = kp0 + j;
                    if (j < n_kv && kp <= qp) {
                        float val = sS[q_row * 32u + j];
                        vals[jj] = val;
                        m_loc = max(m_loc, val);
                    } else {
                        vals[jj] = -1e30f;
                    }
                }
                m_loc = max(m_loc, simd_shuffle_xor(m_loc, 1u));
                m_loc = max(m_loc, simd_shuffle_xor(m_loc, 2u));
                float m_old = sM[q_row];
                float m_new = max(m_old, m_loc);
                float al = (m_old <= -1e29f) ? 0.0f : exp(m_old - m_new);
                float l_loc = 0.0f;
                for (uint jj = 0u; jj < 8u; ++jj) {
                    uint j = j0_s + jj;
                    uint kp = kp0 + j;
                    if (j < n_kv && kp <= qp) {
                        float pr = exp(vals[jj] - m_new);
                        l_loc += pr;
                        sP[q_row * 32u + j] = bfloat(pr);
                    } else {
                        sP[q_row * 32u + j] = bfloat(0.0f);
                    }
                }
                l_loc += simd_shuffle_xor(l_loc, 1u);
                l_loc += simd_shuffle_xor(l_loc, 2u);
                if (sub_c == 0u) {
                    sAlpha[q_row] = al;
                    sM[q_row] = m_new;
                    sL[q_row] = sL[q_row] * al + l_loc;
                }
            } else {
                for (uint jj = 0u; jj < 8u; ++jj) sP[q_row * 32u + j0_s + jj] = bfloat(0.0f);
                if (sub_c == 0u) sAlpha[q_row] = 1.0f;
            }
        }
        if (r_load < n_kv) {
            device const bfloat4* vp4 = reinterpret_cast<device const bfloat4*>(
                v_cache + long(phys_kp) * long(kv_dim) + long(kv_h) * 128L + long(c_load));
            for (uint i = 0u; i < 8u; ++i) dkv[i] = vp4[i];
        } else {
            for (uint i = 0u; i < 8u; ++i) dkv[i] = bfloat4(bfloat(0.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = 0u; i < cO.get_capacity(); ++i) {
            if (cO.is_valid_element(i)) {
                auto idx = cO.get_multidimensional_index(i);
                cO[i] *= sAlpha[uint(idx[1])];
            }
        }
        opPV.run(tP, tV, cO);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = 0u; i < cO.get_capacity(); ++i) {
        if (cO.is_valid_element(i)) {
            auto idx = cO.get_multidimensional_index(i);
            uint r = uint(idx[1]);
            uint d = uint(idx[0]);
            if (r < nt) {
                uint tt = tg_t_base + r;
                long off = long(tt) * long(q_dim) + long(qh) * 128L + long(d);
                float inv_l = (sL[r] > 0.0f) ? (1.0f / sL[r]) : 0.0f;
                out[off] = bfloat(cO[i] * inv_l);
            }
        }
    }
}

kernel void dory2_gqa_attn_prefill_mpp_fp8(
    device const bfloat* q_in [[buffer(0)]],
    device const uchar* k_cache [[buffer(1)]],
    device const uchar* v_cache [[buffer(2)]],
    device const float* k_scale [[buffer(3)]],
    device const float* v_scale [[buffer(4)]],
    device bfloat* out [[buffer(5)]],
    constant Dory2AttnParams& p [[buffer(6)]],
    device const int* block_table [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint qh = tgid.x;
    uint tg_t_base = tgid.y * 32u;
    if (qh >= p.n_q_heads || tg_t_base >= p.T) return;
    uint nt = min(32u, p.T - tg_t_base);
    uint kv_h = qh / (p.n_q_heads / p.n_kv_heads);
    uint q_dim = p.n_q_heads * p.head_dim;
    uint k_end_max = p.start_pos + tg_t_base + nt;

    threadgroup bfloat sQ[32 * 128];
    threadgroup bfloat sKV[32 * 128];
    threadgroup float sS[32 * 32];
    threadgroup bfloat sP[32 * 32];
    threadgroup float sM[32];
    threadgroup float sL[32];
    threadgroup float sAlpha[32];

    uint r_load = tid >> 2u;
    uint c_load = (tid & 3u) * 32u;

    if (r_load < nt) {
        device const bfloat4* qp = reinterpret_cast<device const bfloat4*>(
            q_in + long(tg_t_base + r_load) * long(q_dim) + long(qh) * 128L + long(c_load));
        threadgroup bfloat4* dq = reinterpret_cast<threadgroup bfloat4*>(sQ + r_load * 128u + c_load);
        for (uint i = 0u; i < 8u; ++i) {
            dq[i] = bfloat4(float4(qp[i]) * p.scale);
        }
    } else {
        threadgroup bfloat4* dq = reinterpret_cast<threadgroup bfloat4*>(sQ + r_load * 128u + c_load);
        for (uint i = 0u; i < 8u; ++i) dq[i] = bfloat4(bfloat(0.0f));
    }
    if (tid < 32u) {
        sM[tid] = -1e30f;
        sL[tid] = 0.0f;
        sAlpha[tid] = 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto tQ = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>(sQ, extents<int32_t, 128, 32>());
    auto tK = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>(sKV, extents<int32_t, 128, 32>());
    auto tS = tensor<threadgroup float, extents<int32_t, 32, 32>, tensor_inline>(sS, extents<int32_t, 32, 32>());
    auto tP = tensor<threadgroup bfloat, extents<int32_t, 32, 32>, tensor_inline>(sP, extents<int32_t, 32, 32>());
    auto tV = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>(sKV, extents<int32_t, 128, 32>());

    constexpr auto descQK = matmul2d_descriptor(32, 32, 128, false, true, true);
    matmul2d<descQK, execution_simdgroups<4>> opQK;
    constexpr auto descPV = matmul2d_descriptor(32, 128, 32, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descPV, execution_simdgroups<4>> opPV;
    auto cO = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    for (uint i = 0u; i < cO.get_capacity(); ++i) if (cO.is_valid_element(i)) cO[i] = 0.0f;

    for (uint kp0 = 0u; kp0 < k_end_max; kp0 += 32u) {
        uint n_kv = min(32u, k_end_max - kp0);
        long sc_idx = 0L;
        if (r_load < n_kv) {
            uint kp = kp0 + r_load;
            uint phys_kp = (uint(block_table[kp >> 6u]) << 6u) | (kp & 63u);
            sc_idx = long(phys_kp) * long(p.n_kv_heads) + long(kv_h);
        }
        threadgroup bfloat4* dkv = reinterpret_cast<threadgroup bfloat4*>(sKV + r_load * 128u + c_load);
        if (r_load < n_kv) {
            float ks = k_scale[sc_idx];
            device const uchar4* kp4 = reinterpret_cast<device const uchar4*>(k_cache + sc_idx * 128L + long(c_load));
            for (uint i = 0u; i < 8u; ++i) {
                dkv[i] = bfloat4(dory2_e4m3x4_to_f32(kp4[i]) * ks);
            }
        } else {
            for (uint i = 0u; i < 8u; ++i) dkv[i] = bfloat4(bfloat(0.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        opQK.run(tQ, tK, tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            uint q_row = tid >> 2u;
            uint sub_c = tid & 3u;
            uint j0_s = sub_c * 8u;
            if (q_row < nt) {
                uint qp = p.start_pos + tg_t_base + q_row;
                float vals[8];
                float m_loc = -1e30f;
                for (uint jj = 0u; jj < 8u; ++jj) {
                    uint j = j0_s + jj;
                    uint kp = kp0 + j;
                    if (j < n_kv && kp <= qp) {
                        float val = sS[q_row * 32u + j];
                        vals[jj] = val;
                        m_loc = max(m_loc, val);
                    } else {
                        vals[jj] = -1e30f;
                    }
                }
                m_loc = max(m_loc, simd_shuffle_xor(m_loc, 1u));
                m_loc = max(m_loc, simd_shuffle_xor(m_loc, 2u));
                float m_old = sM[q_row];
                float m_new = max(m_old, m_loc);
                float al = (m_old <= -1e29f) ? 0.0f : exp(m_old - m_new);
                float l_loc = 0.0f;
                for (uint jj = 0u; jj < 8u; ++jj) {
                    uint j = j0_s + jj;
                    uint kp = kp0 + j;
                    if (j < n_kv && kp <= qp) {
                        float pr = exp(vals[jj] - m_new);
                        l_loc += pr;
                        sP[q_row * 32u + j] = bfloat(pr);
                    } else {
                        sP[q_row * 32u + j] = bfloat(0.0f);
                    }
                }
                l_loc += simd_shuffle_xor(l_loc, 1u);
                l_loc += simd_shuffle_xor(l_loc, 2u);
                if (sub_c == 0u) {
                    sAlpha[q_row] = al;
                    sM[q_row] = m_new;
                    sL[q_row] = sL[q_row] * al + l_loc;
                }
            } else {
                for (uint jj = 0u; jj < 8u; ++jj) sP[q_row * 32u + j0_s + jj] = bfloat(0.0f);
                if (sub_c == 0u) sAlpha[q_row] = 1.0f;
            }
        }
        if (r_load < n_kv) {
            float vs = v_scale[sc_idx];
            device const uchar4* vp4 = reinterpret_cast<device const uchar4*>(v_cache + sc_idx * 128L + long(c_load));
            for (uint i = 0u; i < 8u; ++i) {
                dkv[i] = bfloat4(dory2_e4m3x4_to_f32(vp4[i]) * vs);
            }
        } else {
            for (uint i = 0u; i < 8u; ++i) dkv[i] = bfloat4(bfloat(0.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = 0u; i < cO.get_capacity(); ++i) {
            if (cO.is_valid_element(i)) {
                auto idx = cO.get_multidimensional_index(i);
                cO[i] *= sAlpha[uint(idx[1])];
            }
        }
        opPV.run(tP, tV, cO);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = 0u; i < cO.get_capacity(); ++i) {
        if (cO.is_valid_element(i)) {
            auto idx = cO.get_multidimensional_index(i);
            uint r = uint(idx[1]);
            uint d = uint(idx[0]);
            if (r < nt) {
                uint tt = tg_t_base + r;
                long off = long(tt) * long(q_dim) + long(qh) * 128L + long(d);
                float inv_l = (sL[r] > 0.0f) ? (1.0f / sL[r]) : 0.0f;
                out[off] = bfloat(cO[i] * inv_l);
            }
        }
    }
}
#endif
