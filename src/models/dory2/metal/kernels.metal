#include <metal_stdlib>
using namespace metal;

struct Dory2LinearParams {
    uint T;
    uint N;
    uint K;
    uint has_bias;
    uint apply_relu2;
    uint out_fp32;
    float scale2;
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

static inline float dory2_fp8_e4m3(uchar v) {
    uint s = (uint(v) >> 7u) & 1u;
    uint e = (uint(v) >> 3u) & 0xFu;
    uint m = uint(v) & 0x7u;
    float val;
    if (e == 0u) {
        if (m == 0u) return s ? -0.0f : 0.0f;
        val = ldexp(float(m), -9);
    } else if (e == 15u && m == 7u) {
        return 0.0f;
    } else {
        val = ldexp(1.0f + float(m) * 0.125f, int(e) - 7);
    }
    return s ? -val : val;
}

static inline float dory2_ue8m0(uchar e) {
    if (e == 255u) return 0.0f;
    uint bits = uint(e) << 23u;
    return as_type<float>(bits);
}

constant float kDory2Fp4Lut[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

static inline float dory2_fp4_e2m1(uint nib) {
    return kDory2Fp4Lut[nib & 0xFu];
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
    uint tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint n0 = (tgid * 4u + sgitg) * 4u;
    if (n0 >= p.N) return;
    bool ok1 = (n0 + 1u) < p.N;
    bool ok2 = (n0 + 2u) < p.N;
    bool ok3 = (n0 + 3u) < p.N;

    device const bfloat* w0 = W + long(n0) * long(p.K);
    device const bfloat* w1 = ok1 ? (w0 + long(p.K)) : w0;
    device const bfloat* w2 = ok2 ? (w0 + 2L * long(p.K)) : w0;
    device const bfloat* w3 = ok3 ? (w0 + 3L * long(p.K)) : w0;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    uint k4 = p.K >> 2u;
    device const bfloat4* x4 = reinterpret_cast<device const bfloat4*>(X);
    device const bfloat4* w0_4 = reinterpret_cast<device const bfloat4*>(w0);
    device const bfloat4* w1_4 = reinterpret_cast<device const bfloat4*>(w1);
    device const bfloat4* w2_4 = reinterpret_cast<device const bfloat4*>(w2);
    device const bfloat4* w3_4 = reinterpret_cast<device const bfloat4*>(w3);

    for (uint i = lane; i < k4; i += 32u) {
        float4 xv = float4(x4[i]);
        acc0 += dot(xv, float4(w0_4[i]));
        if (ok1) acc1 += dot(xv, float4(w1_4[i]));
        if (ok2) acc2 += dot(xv, float4(w2_4[i]));
        if (ok3) acc3 += dot(xv, float4(w3_4[i]));
    }
    for (uint k = (k4 << 2u) + lane; k < p.K; k += 32u) {
        float xv = float(X[k]);
        acc0 = fma(xv, float(w0[k]), acc0);
        if (ok1) acc1 = fma(xv, float(w1[k]), acc1);
        if (ok2) acc2 = fma(xv, float(w2[k]), acc2);
        if (ok3) acc3 = fma(xv, float(w3[k]), acc3);
    }

    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    acc2 = simd_sum(acc2);
    acc3 = simd_sum(acc3);

    if (lane == 0u) {
        if (p.has_bias != 0u) {
            acc0 += float(bias[n0]);
            if (ok1) acc1 += float(bias[n0 + 1u]);
            if (ok2) acc2 += float(bias[n0 + 2u]);
            if (ok3) acc3 += float(bias[n0 + 3u]);
        }
        if (p.apply_relu2 != 0u) {
            acc0 = max(acc0, 0.0f); acc0 *= acc0;
            acc1 = max(acc1, 0.0f); acc1 *= acc1;
            acc2 = max(acc2, 0.0f); acc2 *= acc2;
            acc3 = max(acc3, 0.0f); acc3 *= acc3;
        }
        if (p.out_fp32 != 0u) {
            Y_f32[n0] = acc0;
            if (ok1) Y_f32[n0 + 1u] = acc1;
            if (ok2) Y_f32[n0 + 2u] = acc2;
            if (ok3) Y_f32[n0 + 3u] = acc3;
        } else {
            Y_bf[n0] = bfloat(acc0);
            if (ok1) Y_bf[n0 + 1u] = bfloat(acc1);
            if (ok2) Y_bf[n0 + 2u] = bfloat(acc2);
            if (ok3) Y_bf[n0 + 3u] = bfloat(acc3);
        }
    }
}

kernel void dory2_bf16_gemm(
    device const bfloat* X [[buffer(0)]],
    device const bfloat* W [[buffer(1)]],
    device const bfloat* bias [[buffer(2)]],
    device bfloat* Y_bf [[buffer(3)]],
    device float* Y_f32 [[buffer(4)]],
    constant Dory2LinearParams& p [[buffer(5)]],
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
        float bv = (p.has_bias != 0u) ? float(bias[n]) : 0.0f;
        acc0 += bv; acc1 += bv; acc2 += bv; acc3 += bv;
        if (p.apply_relu2 != 0u) {
            acc0 = max(acc0, 0.0f); acc0 *= acc0;
            acc1 = max(acc1, 0.0f); acc1 *= acc1;
            acc2 = max(acc2, 0.0f); acc2 *= acc2;
            acc3 = max(acc3, 0.0f); acc3 *= acc3;
        }
        if (p.out_fp32 != 0u) {
            Y_f32[long(t0) * long(p.N) + long(n)] = acc0;
            if (ok1) Y_f32[long(t0 + 1u) * long(p.N) + long(n)] = acc1;
            if (ok2) Y_f32[long(t0 + 2u) * long(p.N) + long(n)] = acc2;
            if (ok3) Y_f32[long(t0 + 3u) * long(p.N) + long(n)] = acc3;
        } else {
            Y_bf[long(t0) * long(p.N) + long(n)] = bfloat(acc0);
            if (ok1) Y_bf[long(t0 + 1u) * long(p.N) + long(n)] = bfloat(acc1);
            if (ok2) Y_bf[long(t0 + 2u) * long(p.N) + long(n)] = bfloat(acc2);
            if (ok3) Y_bf[long(t0 + 3u) * long(p.N) + long(n)] = bfloat(acc3);
        }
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
    uint tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint n0 = (tgid * 4u + sgitg) * 4u;
    if (n0 >= p.N) return;
    bool ok1 = (n0 + 1u) < p.N;
    bool ok2 = (n0 + 2u) < p.N;
    bool ok3 = (n0 + 3u) < p.N;

    uint n_blocks = p.K >> 5u;
    uint k4 = p.K >> 2u;
    device const bfloat4* x4 = reinterpret_cast<device const bfloat4*>(X);
    device const uchar4* w0 = reinterpret_cast<device const uchar4*>(W_fp8 + long(n0) * long(p.K));
    device const uchar4* w1 = ok1 ? reinterpret_cast<device const uchar4*>(W_fp8 + long(n0 + 1u) * long(p.K)) : w0;
    device const uchar4* w2 = ok2 ? reinterpret_cast<device const uchar4*>(W_fp8 + long(n0 + 2u) * long(p.K)) : w0;
    device const uchar4* w3 = ok3 ? reinterpret_cast<device const uchar4*>(W_fp8 + long(n0 + 3u) * long(p.K)) : w0;
    device const uchar* s0 = W_sc + long(n0) * long(n_blocks);
    device const uchar* s1 = ok1 ? (s0 + long(n_blocks)) : s0;
    device const uchar* s2 = ok2 ? (s0 + 2L * long(n_blocks)) : s0;
    device const uchar* s3 = ok3 ? (s0 + 3L * long(n_blocks)) : s0;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (uint i = lane; i < k4; i += 32u) {
        uint blk = i >> 3u;
        float4 xv = float4(x4[i]);
        uchar4 b0 = w0[i];
        float4 fv0 = float4(dory2_fp8_e4m3(b0.x), dory2_fp8_e4m3(b0.y), dory2_fp8_e4m3(b0.z), dory2_fp8_e4m3(b0.w));
        acc0 = fma(dot(xv, fv0), dory2_ue8m0(s0[blk]), acc0);
        if (ok1) {
            uchar4 b1 = w1[i];
            float4 fv1 = float4(dory2_fp8_e4m3(b1.x), dory2_fp8_e4m3(b1.y), dory2_fp8_e4m3(b1.z), dory2_fp8_e4m3(b1.w));
            acc1 = fma(dot(xv, fv1), dory2_ue8m0(s1[blk]), acc1);
        }
        if (ok2) {
            uchar4 b2 = w2[i];
            float4 fv2 = float4(dory2_fp8_e4m3(b2.x), dory2_fp8_e4m3(b2.y), dory2_fp8_e4m3(b2.z), dory2_fp8_e4m3(b2.w));
            acc2 = fma(dot(xv, fv2), dory2_ue8m0(s2[blk]), acc2);
        }
        if (ok3) {
            uchar4 b3 = w3[i];
            float4 fv3 = float4(dory2_fp8_e4m3(b3.x), dory2_fp8_e4m3(b3.y), dory2_fp8_e4m3(b3.z), dory2_fp8_e4m3(b3.w));
            acc3 = fma(dot(xv, fv3), dory2_ue8m0(s3[blk]), acc3);
        }
    }
    acc0 = simd_sum(acc0); acc1 = simd_sum(acc1); acc2 = simd_sum(acc2); acc3 = simd_sum(acc3);
    if (lane == 0u) {
        if (p.has_bias != 0u) {
            acc0 += float(bias[n0]);
            if (ok1) acc1 += float(bias[n0 + 1u]);
            if (ok2) acc2 += float(bias[n0 + 2u]);
            if (ok3) acc3 += float(bias[n0 + 3u]);
        }
        if (p.apply_relu2 != 0u) {
            acc0 = max(acc0, 0.0f); acc0 *= acc0;
            acc1 = max(acc1, 0.0f); acc1 *= acc1;
            acc2 = max(acc2, 0.0f); acc2 *= acc2;
            acc3 = max(acc3, 0.0f); acc3 *= acc3;
        }
        if (p.out_fp32 != 0u) {
            Y_f32[n0] = acc0;
            if (ok1) Y_f32[n0 + 1u] = acc1;
            if (ok2) Y_f32[n0 + 2u] = acc2;
            if (ok3) Y_f32[n0 + 3u] = acc3;
        } else {
            Y_bf[n0] = bfloat(acc0);
            if (ok1) Y_bf[n0 + 1u] = bfloat(acc1);
            if (ok2) Y_bf[n0 + 2u] = bfloat(acc2);
            if (ok3) Y_bf[n0 + 3u] = bfloat(acc3);
        }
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
    uint tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint n0 = (tgid * 4u + sgitg) * 4u;
    if (n0 >= p.N) return;
    bool ok1 = (n0 + 1u) < p.N;
    bool ok2 = (n0 + 2u) < p.N;
    bool ok3 = (n0 + 3u) < p.N;

    uint n_blocks = p.K >> 4u;
    uint pk = p.K >> 1u;
    device const bfloat4* x4 = reinterpret_cast<device const bfloat4*>(X);
    device const uchar* w0 = W_pk + long(n0) * long(pk);
    device const uchar* w1 = ok1 ? (w0 + long(pk)) : w0;
    device const uchar* w2 = ok2 ? (w0 + 2L * long(pk)) : w0;
    device const uchar* w3 = ok3 ? (w0 + 3L * long(pk)) : w0;
    device const uchar* s0 = W_sc + long(n0) * long(n_blocks);
    device const uchar* s1 = ok1 ? (s0 + long(n_blocks)) : s0;
    device const uchar* s2 = ok2 ? (s0 + 2L * long(n_blocks)) : s0;
    device const uchar* s3 = ok3 ? (s0 + 3L * long(n_blocks)) : s0;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (uint blk = lane; blk < n_blocks; blk += 32u) {
        float4 xv0 = float4(x4[blk * 4u + 0u]);
        float4 xv1 = float4(x4[blk * 4u + 1u]);
        float4 xv2 = float4(x4[blk * 4u + 2u]);
        float4 xv3 = float4(x4[blk * 4u + 3u]);
        uint bo = blk * 8u;

        auto dot16 = [&](device const uchar* wr) -> float {
            uchar b0 = wr[bo + 0u], b1 = wr[bo + 1u], b2 = wr[bo + 2u], b3 = wr[bo + 3u];
            uchar b4 = wr[bo + 4u], b5 = wr[bo + 5u], b6 = wr[bo + 6u], b7 = wr[bo + 7u];
            float4 f0 = float4(dory2_fp4_e2m1(b0 & 0xFu), dory2_fp4_e2m1(b0 >> 4u), dory2_fp4_e2m1(b1 & 0xFu), dory2_fp4_e2m1(b1 >> 4u));
            float4 f1 = float4(dory2_fp4_e2m1(b2 & 0xFu), dory2_fp4_e2m1(b2 >> 4u), dory2_fp4_e2m1(b3 & 0xFu), dory2_fp4_e2m1(b3 >> 4u));
            float4 f2 = float4(dory2_fp4_e2m1(b4 & 0xFu), dory2_fp4_e2m1(b4 >> 4u), dory2_fp4_e2m1(b5 & 0xFu), dory2_fp4_e2m1(b5 >> 4u));
            float4 f3 = float4(dory2_fp4_e2m1(b6 & 0xFu), dory2_fp4_e2m1(b6 >> 4u), dory2_fp4_e2m1(b7 & 0xFu), dory2_fp4_e2m1(b7 >> 4u));
            return dot(xv0, f0) + dot(xv1, f1) + dot(xv2, f2) + dot(xv3, f3);
        };

        acc0 = fma(dot16(w0), dory2_fp8_e4m3(s0[blk]) * p.scale2, acc0);
        if (ok1) acc1 = fma(dot16(w1), dory2_fp8_e4m3(s1[blk]) * p.scale2, acc1);
        if (ok2) acc2 = fma(dot16(w2), dory2_fp8_e4m3(s2[blk]) * p.scale2, acc2);
        if (ok3) acc3 = fma(dot16(w3), dory2_fp8_e4m3(s3[blk]) * p.scale2, acc3);
    }
    acc0 = simd_sum(acc0); acc1 = simd_sum(acc1); acc2 = simd_sum(acc2); acc3 = simd_sum(acc3);
    if (lane == 0u) {
        if (p.has_bias != 0u) {
            acc0 += float(bias[n0]);
            if (ok1) acc1 += float(bias[n0 + 1u]);
            if (ok2) acc2 += float(bias[n0 + 2u]);
            if (ok3) acc3 += float(bias[n0 + 3u]);
        }
        if (p.apply_relu2 != 0u) {
            acc0 = max(acc0, 0.0f); acc0 *= acc0;
            acc1 = max(acc1, 0.0f); acc1 *= acc1;
            acc2 = max(acc2, 0.0f); acc2 *= acc2;
            acc3 = max(acc3, 0.0f); acc3 *= acc3;
        }
        if (p.out_fp32 != 0u) {
            Y_f32[n0] = acc0;
            if (ok1) Y_f32[n0 + 1u] = acc1;
            if (ok2) Y_f32[n0 + 2u] = acc2;
            if (ok3) Y_f32[n0 + 3u] = acc3;
        } else {
            Y_bf[n0] = bfloat(acc0);
            if (ok1) Y_bf[n0 + 1u] = bfloat(acc1);
            if (ok2) Y_bf[n0 + 2u] = bfloat(acc2);
            if (ok3) Y_bf[n0 + 3u] = bfloat(acc3);
        }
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
    device const uchar* wr = W_fp8 + long(n) * long(p.K);
    device const uchar* sr = W_sc + long(n) * long(n_blocks);
    device const bfloat* x0 = X + long(t0) * long(p.K);
    device const bfloat* x1 = ok1 ? (x0 + long(p.K)) : x0;
    device const bfloat* x2 = ok2 ? (x0 + 2L * long(p.K)) : x0;
    device const bfloat* x3 = ok3 ? (x0 + 3L * long(p.K)) : x0;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (uint k = lane; k < p.K; k += 32u) {
        float wv = dory2_fp8_e4m3(wr[k]) * dory2_ue8m0(sr[k >> 5u]);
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
        float bv = (p.has_bias != 0u) ? float(bias[n]) : 0.0f;
        acc0 += bv; acc1 += bv; acc2 += bv; acc3 += bv;
        if (p.apply_relu2 != 0u) {
            acc0 = max(acc0, 0.0f); acc0 *= acc0;
            acc1 = max(acc1, 0.0f); acc1 *= acc1;
            acc2 = max(acc2, 0.0f); acc2 *= acc2;
            acc3 = max(acc3, 0.0f); acc3 *= acc3;
        }
        if (p.out_fp32 != 0u) {
            Y_f32[long(t0) * long(p.N) + long(n)] = acc0;
            if (ok1) Y_f32[long(t0 + 1u) * long(p.N) + long(n)] = acc1;
            if (ok2) Y_f32[long(t0 + 2u) * long(p.N) + long(n)] = acc2;
            if (ok3) Y_f32[long(t0 + 3u) * long(p.N) + long(n)] = acc3;
        } else {
            Y_bf[long(t0) * long(p.N) + long(n)] = bfloat(acc0);
            if (ok1) Y_bf[long(t0 + 1u) * long(p.N) + long(n)] = bfloat(acc1);
            if (ok2) Y_bf[long(t0 + 2u) * long(p.N) + long(n)] = bfloat(acc2);
            if (ok3) Y_bf[long(t0 + 3u) * long(p.N) + long(n)] = bfloat(acc3);
        }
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

    uint packed_k = p.K >> 1u;
    uint n_blocks = p.K >> 4u;
    device const uchar* wr = W_pk + long(n) * long(packed_k);
    device const uchar* sr = W_sc + long(n) * long(n_blocks);
    device const bfloat* x0 = X + long(t0) * long(p.K);
    device const bfloat* x1 = ok1 ? (x0 + long(p.K)) : x0;
    device const bfloat* x2 = ok2 ? (x0 + 2L * long(p.K)) : x0;
    device const bfloat* x3 = ok3 ? (x0 + 3L * long(p.K)) : x0;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (uint pk = lane; pk < packed_k; pk += 32u) {
        uint k0 = pk << 1u;
        float sc = dory2_fp8_e4m3(sr[k0 >> 4u]) * p.scale2;
        uchar byte = wr[pk];
        float w0 = dory2_fp4_e2m1(uint(byte) & 0xFu) * sc;
        float w1 = dory2_fp4_e2m1((uint(byte) >> 4u) & 0xFu) * sc;
        acc0 = fma(w0, float(x0[k0]), fma(w1, float(x0[k0 + 1u]), acc0));
        if (ok1) acc1 = fma(w0, float(x1[k0]), fma(w1, float(x1[k0 + 1u]), acc1));
        if (ok2) acc2 = fma(w0, float(x2[k0]), fma(w1, float(x2[k0 + 1u]), acc2));
        if (ok3) acc3 = fma(w0, float(x3[k0]), fma(w1, float(x3[k0 + 1u]), acc3));
    }

    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    acc2 = simd_sum(acc2);
    acc3 = simd_sum(acc3);

    if (lane == 0u) {
        float bv = (p.has_bias != 0u) ? float(bias[n]) : 0.0f;
        acc0 += bv; acc1 += bv; acc2 += bv; acc3 += bv;
        if (p.apply_relu2 != 0u) {
            acc0 = max(acc0, 0.0f); acc0 *= acc0;
            acc1 = max(acc1, 0.0f); acc1 *= acc1;
            acc2 = max(acc2, 0.0f); acc2 *= acc2;
            acc3 = max(acc3, 0.0f); acc3 *= acc3;
        }
        if (p.out_fp32 != 0u) {
            Y_f32[long(t0) * long(p.N) + long(n)] = acc0;
            if (ok1) Y_f32[long(t0 + 1u) * long(p.N) + long(n)] = acc1;
            if (ok2) Y_f32[long(t0 + 2u) * long(p.N) + long(n)] = acc2;
            if (ok3) Y_f32[long(t0 + 3u) * long(p.N) + long(n)] = acc3;
        } else {
            Y_bf[long(t0) * long(p.N) + long(n)] = bfloat(acc0);
            if (ok1) Y_bf[long(t0 + 1u) * long(p.N) + long(n)] = bfloat(acc1);
            if (ok2) Y_bf[long(t0 + 2u) * long(p.N) + long(n)] = bfloat(acc2);
            if (ok3) Y_bf[long(t0 + 3u) * long(p.N) + long(n)] = bfloat(acc3);
        }
    }
}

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

    for (uint t = t_begin; t < t_end; ++t) {
        device const bfloat* row = conv_out + long(t) * long(cdim);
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
        threadgroup_barrier(mem_flags::mem_threadgroup);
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
    device const int* d_slots [[buffer(4)]],
    device const int* d_positions [[buffer(5)]],
    constant Dory2KvWriteParams& p [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint kv_dim = p.n_kv_heads * p.head_dim;
    uint idx = gid.x;
    uint t = gid.y;
    if (idx >= kv_dim || t >= p.T) return;
    long slot_off = (p.is_batch != 0u) ? (long(d_slots[t]) * long(p.max_seq) * long(kv_dim)) : 0L;
    uint pos = (p.is_batch != 0u) ? uint(d_positions[t]) : (p.start_pos + t);
    long dst = slot_off + long(pos) * long(kv_dim) + long(idx);
    long src = long(t) * long(kv_dim) + long(idx);
    k_cache[dst] = k_in[src];
    v_cache[dst] = v_in[src];
}

kernel void dory2_gqa_attn(
    device const bfloat* q_in [[buffer(0)]],
    device const bfloat* k_cache [[buffer(1)]],
    device const bfloat* v_cache [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    device const int* d_slots [[buffer(4)]],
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

    long slot_off = (p.is_batch != 0u) ? (long(d_slots[t]) * long(p.max_seq) * long(kv_dim)) : 0L;
    uint seq_len = (p.is_batch != 0u) ? (uint(d_positions[t]) + 1u) : (p.start_pos + t + 1u);

    device const bfloat* qr = q_in + long(t) * long(q_dim) + long(qh) * long(p.head_dim);
    device const bfloat* kc = k_cache + slot_off;
    device const bfloat* vc = v_cache + slot_off;

    uint lane = tid & 31u;
    float4 q4 = float4(reinterpret_cast<device const bfloat4*>(qr)[lane]);
    float4 acc = float4(0.0f);
    float m_max = -INFINITY;
    float l_sum = 0.0f;

    for (uint pos = 0u; pos < seq_len; ++pos) {
        long off = long(pos) * long(kv_dim) + long(kv_h) * long(p.head_dim);
        float4 k4 = float4(reinterpret_cast<device const bfloat4*>(kc + off)[lane]);
        float score = simd_sum(dot(q4, k4)) * p.scale;
        float m_new = max(m_max, score);
        float exp_old = (m_max == -INFINITY) ? 0.0f : exp(m_max - m_new);
        float exp_cur = exp(score - m_new);
        l_sum = l_sum * exp_old + exp_cur;
        float4 v4 = float4(reinterpret_cast<device const bfloat4*>(vc + off)[lane]);
        acc = acc * exp_old + v4 * exp_cur;
        m_max = m_new;
    }

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    device bfloat4* dst4 = reinterpret_cast<device bfloat4*>(out + long(t) * long(q_dim) + long(qh) * long(p.head_dim));
    dst4[lane] = bfloat4(acc * inv_l);
}
