#include <metal_stdlib>
using namespace metal;

struct GqaKvWriteParams {
    uint T;
    uint start_pos;
    uint Hkv;
    uint HD;
    uint kv_cap;
    uint slot_id;
    ulong slot_tok_stride;
    ulong slot_sb_stride;
};

struct GqaKvAttnParams {
    uint T;
    uint start_pos;
    uint Hq;
    uint Hkv;
    uint HD;
    uint kv_cap;
    uint slot_id;
    ulong slot_tok_stride;
    uint n_splits;
    uint has_gate;
    ulong slot_sb_stride;
};

static inline float gqa_fp8_e4m3_to_f32(uchar code) {
    uint mag = uint(code & 0x7Fu);
    if (mag == 0x7Fu) return 0.0f;
    uint sign = uint(code & 0x80u) << 24;
    if (mag < 8u) {
        float sub = float(mag) * 0x1p-9f;
        return (code & 0x80u) ? -sub : sub;
    }
    uint bits = sign | ((mag << 20) + (120u << 23));
    return as_type<float>(bits);
}

static inline uchar gqa_f32_to_fp8_e4m3(float x) {
    if (!isfinite(x)) return (x < 0.0f) ? uchar(0xFEu) : uchar(0x7Eu);
    uchar sign = (x < 0.0f) ? uchar(0x80u) : uchar(0x00u);
    float ax = fabs(x);
    if (ax >= 448.0f) return sign | uchar(0x7Eu);
    if (ax < 0x1p-10f) return sign;
    if (ax < 0x1p-6f) {
        int m = int(rint(ax * 512.0f));
        if (m <= 0) return sign;
        if (m >= 8) return sign | uchar(0x08u);
        return sign | uchar(m);
    }
    uint bits = as_type<uint>(ax);
    int exp = int((bits >> 23) & 0xFFu) - 127 + 7;
    uint mant = bits & 0x007FFFFFu;
    uint rounded = mant + (1u << 19) - 1u + ((mant >> 20) & 1u);
    if (rounded >= (1u << 23)) {
        rounded = 0u;
        ++exp;
    }
    uint m3 = rounded >> 20;
    if (exp >= 15 && m3 >= 7u) {
        exp = 15;
        m3 = 6u;
    }
    return sign | uchar((uint(exp) << 3) | m3);
}

static inline uint gqa_quant4(float val, float sc) {
    if (sc <= 0.0f) return 8u;
    int q = int(rint(val / sc)) + 8;
    return uint(clamp(q, 0, 15));
}

static inline void gqa_fp8_write_one(
    device const bfloat* k_in,
    device const bfloat* v_in,
    device uchar* k_cache,
    device uchar* v_cache,
    device float* k_scale,
    device float* v_scale,
    uint row,
    uint kh,
    uint pos,
    uint slot_id,
    uint Hkv,
    uint HD,
    ulong slot_tok_stride,
    uint lane)
{
    uint elems_per_lane = HD >> 5;
    ulong in_base = (ulong(row) * Hkv + kh) * HD;
    ulong tok_idx = ulong(slot_id) * slot_tok_stride + ulong(pos) * Hkv + kh;
    ulong dst_base = tok_idx * HD;

    float kv[8];
    float vv[8];
    float kmax = 0.0f;
    float vmax = 0.0f;
    for (uint i = 0; i < elems_per_lane; ++i) {
        uint d = lane + (i << 5);
        kv[i] = float(k_in[in_base + d]);
        vv[i] = float(v_in[in_base + d]);
        kmax = fmax(kmax, fabs(kv[i]));
        vmax = fmax(vmax, fabs(vv[i]));
    }
    kmax = simd_max(kmax);
    vmax = simd_max(vmax);
    float ksc = fmax(kmax * (1.0f / 448.0f), 1e-12f);
    float vsc = fmax(vmax * (1.0f / 448.0f), 1e-12f);
    float kinv = 1.0f / ksc;
    float vinv = 1.0f / vsc;
    if (lane == 0u) {
        k_scale[tok_idx] = ksc;
        v_scale[tok_idx] = vsc;
    }
    for (uint i = 0; i < elems_per_lane; ++i) {
        uint d = lane + (i << 5);
        k_cache[dst_base + d] = gqa_f32_to_fp8_e4m3(kv[i] * kinv);
        v_cache[dst_base + d] = gqa_f32_to_fp8_e4m3(vv[i] * vinv);
    }
}

kernel void gqa_kv_fp8_write(
    device const bfloat* k_in [[buffer(0)]],
    device const bfloat* v_in [[buffer(1)]],
    device uchar* k_cache [[buffer(2)]],
    device uchar* v_cache [[buffer(3)]],
    device float* k_scale [[buffer(4)]],
    device float* v_scale [[buffer(5)]],
    constant GqaKvWriteParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]])
{
    uint kh = tgid.x;
    uint t = tgid.y;
    if (kh >= p.Hkv || t >= p.T) return;
    gqa_fp8_write_one(
        k_in, v_in, k_cache, v_cache, k_scale, v_scale,
        t, kh, p.start_pos + t, p.slot_id, p.Hkv, p.HD, p.slot_tok_stride, lane);
}

kernel void gqa_kv_fp8_write_batch(
    device const bfloat* k_in [[buffer(0)]],
    device const bfloat* v_in [[buffer(1)]],
    device uchar* k_cache [[buffer(2)]],
    device uchar* v_cache [[buffer(3)]],
    device float* k_scale [[buffer(4)]],
    device float* v_scale [[buffer(5)]],
    device const int* slots [[buffer(6)]],
    device const int* positions [[buffer(7)]],
    constant GqaKvWriteParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]])
{
    uint kh = tgid.x;
    uint b = tgid.y;
    if (kh >= p.Hkv || b >= p.T) return;
    gqa_fp8_write_one(
        k_in, v_in, k_cache, v_cache, k_scale, v_scale,
        b, kh, uint(positions[b]), uint(slots[b]), p.Hkv, p.HD, p.slot_tok_stride, lane);
}

static inline void gqa_attn_fp8_split_body(
    device const bfloat* q,
    device const uchar* k_cache,
    device const uchar* v_cache,
    device const float* k_scale,
    device const float* v_scale,
    device float* part_m,
    device float* part_l,
    device float* part_o,
    uint row,
    uint hq,
    uint sp,
    uint q_pos,
    uint slot_id,
    constant GqaKvAttnParams& p,
    uint lane)
{
    uint kh = hq / (p.Hq / p.Hkv);
    uint elems_per_lane = p.HD >> 5;
    uint k_len = q_pos + 1u;
    uint chunk = (k_len + p.n_splits - 1u) / p.n_splits;
    uint ks = sp * chunk;
    uint ke = min(k_len, ks + chunk);

    ulong slot_idx = ((ulong(row) * p.Hq + hq) * p.n_splits + sp);
    if (ks >= ke) {
        if (lane == 0u) {
            part_m[slot_idx] = -1e30f;
            part_l[slot_idx] = 0.0f;
        }
        for (uint i = 0; i < elems_per_lane; ++i) {
            part_o[slot_idx * p.HD + lane + (i << 5)] = 0.0f;
        }
        return;
    }

    float qv[8];
    float acc[8];
    ulong q_base = (ulong(row) * p.Hq + hq) * p.HD;
    for (uint i = 0; i < elems_per_lane; ++i) {
        qv[i] = float(q[q_base + lane + (i << 5)]);
        acc[i] = 0.0f;
    }
    float inv_sqrt_d = rsqrt(float(p.HD));
    float m_val = -1e30f;
    float l_val = 0.0f;

    ulong slot_tok_base = ulong(slot_id) * p.slot_tok_stride;
    for (uint kp = ks; kp < ke; ++kp) {
        ulong tok_idx = slot_tok_base + ulong(kp) * p.Hkv + kh;
        ulong kv_base = tok_idx * p.HD;
        float ksc = k_scale[tok_idx];
        float vsc = v_scale[tok_idx];
        float dot = 0.0f;
        for (uint i = 0; i < elems_per_lane; ++i) {
            uint d = lane + (i << 5);
            dot = fma(qv[i], gqa_fp8_e4m3_to_f32(k_cache[kv_base + d]), dot);
        }
        dot = simd_sum(dot) * ksc * inv_sqrt_d;
        float m_new = fmax(m_val, dot);
        float alpha = (l_val > 0.0f) ? exp(m_val - m_new) : 0.0f;
        float pr = exp(dot - m_new);
        float prv = pr * vsc;
        l_val = l_val * alpha + pr;
        for (uint i = 0; i < elems_per_lane; ++i) {
            uint d = lane + (i << 5);
            acc[i] = fma(prv, gqa_fp8_e4m3_to_f32(v_cache[kv_base + d]), acc[i] * alpha);
        }
        m_val = m_new;
    }

    if (lane == 0u) {
        part_m[slot_idx] = m_val;
        part_l[slot_idx] = l_val;
    }
    for (uint i = 0; i < elems_per_lane; ++i) {
        part_o[slot_idx * p.HD + lane + (i << 5)] = acc[i];
    }
}

kernel void gqa_attn_fp8_splitk(
    device const bfloat* q [[buffer(0)]],
    device const uchar* k_cache [[buffer(1)]],
    device const uchar* v_cache [[buffer(2)]],
    device const float* k_scale [[buffer(3)]],
    device const float* v_scale [[buffer(4)]],
    device float* part_m [[buffer(5)]],
    device float* part_l [[buffer(6)]],
    device float* part_o [[buffer(7)]],
    constant GqaKvAttnParams& p [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]])
{
    uint hq = tgid.x;
    uint t = tgid.y;
    uint sp = tgid.z;
    if (hq >= p.Hq || t >= p.T || sp >= p.n_splits) return;
    gqa_attn_fp8_split_body(
        q, k_cache, v_cache, k_scale, v_scale, part_m, part_l, part_o,
        t, hq, sp, p.start_pos + t, p.slot_id, p, lane);
}

kernel void gqa_attn_fp8_batch_splitk(
    device const bfloat* q [[buffer(0)]],
    device const uchar* k_cache [[buffer(1)]],
    device const uchar* v_cache [[buffer(2)]],
    device const float* k_scale [[buffer(3)]],
    device const float* v_scale [[buffer(4)]],
    device float* part_m [[buffer(5)]],
    device float* part_l [[buffer(6)]],
    device float* part_o [[buffer(7)]],
    device const int* slots [[buffer(8)]],
    device const int* positions [[buffer(9)]],
    constant GqaKvAttnParams& p [[buffer(10)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]])
{
    uint hq = tgid.x;
    uint b = tgid.y;
    uint sp = tgid.z;
    if (hq >= p.Hq || b >= p.T || sp >= p.n_splits) return;
    gqa_attn_fp8_split_body(
        q, k_cache, v_cache, k_scale, v_scale, part_m, part_l, part_o,
        b, hq, sp, uint(positions[b]), uint(slots[b]), p, lane);
}

static inline void gqa_attn_splitk_reduce_body(
    device const bfloat* gate,
    device const float* part_m,
    device const float* part_l,
    device const float* part_o,
    device bfloat* out,
    uint row,
    uint hq,
    constant GqaKvAttnParams& p,
    uint lane)
{
    uint elems_per_lane = p.HD >> 5;
    ulong base_slot = (ulong(row) * p.Hq + hq) * p.n_splits;
    float m_tot = -1e30f;
    float l_tot = 0.0f;
    float acc[8];
    for (uint i = 0; i < elems_per_lane; ++i) acc[i] = 0.0f;

    for (uint sp = 0; sp < p.n_splits; ++sp) {
        ulong sidx = base_slot + sp;
        float ls = part_l[sidx];
        if (ls <= 0.0f) continue;
        float ms = part_m[sidx];
        float m_new = fmax(m_tot, ms);
        float a_old = (l_tot > 0.0f) ? exp(m_tot - m_new) : 0.0f;
        float a_new = exp(ms - m_new);
        l_tot = l_tot * a_old + ls * a_new;
        for (uint i = 0; i < elems_per_lane; ++i) {
            acc[i] = acc[i] * a_old + part_o[sidx * p.HD + lane + (i << 5)] * a_new;
        }
        m_tot = m_new;
    }

    float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    ulong out_base = (ulong(row) * p.Hq + hq) * p.HD;
    for (uint i = 0; i < elems_per_lane; ++i) {
        uint d = lane + (i << 5);
        float v = acc[i] * inv_l;
        if (p.has_gate != 0u) {
            float gv = float(gate[out_base + d]);
            v *= (1.0f / (1.0f + exp(-gv)));
        }
        out[out_base + d] = bfloat(v);
    }
}

kernel void gqa_attn_fp8_splitk_reduce(
    device const bfloat* gate [[buffer(0)]],
    device const float* part_m [[buffer(1)]],
    device const float* part_l [[buffer(2)]],
    device const float* part_o [[buffer(3)]],
    device bfloat* out [[buffer(4)]],
    constant GqaKvAttnParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]])
{
    if (tgid.x >= p.Hq || tgid.y >= p.T) return;
    gqa_attn_splitk_reduce_body(gate, part_m, part_l, part_o, out, tgid.y, tgid.x, p, lane);
}

kernel void gqa_attn_fp8_batch_splitk_reduce(
    device const bfloat* gate [[buffer(0)]],
    device const float* part_m [[buffer(1)]],
    device const float* part_l [[buffer(2)]],
    device const float* part_o [[buffer(3)]],
    device bfloat* out [[buffer(4)]],
    constant GqaKvAttnParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]])
{
    if (tgid.x >= p.Hq || tgid.y >= p.T) return;
    gqa_attn_splitk_reduce_body(gate, part_m, part_l, part_o, out, tgid.y, tgid.x, p, lane);
}

kernel void gqa_kv_sealkv_seal16(
    device const bfloat* k_in [[buffer(0)]],
    device const bfloat* v_in [[buffer(1)]],
    device uchar* k_i4 [[buffer(2)]],
    device uchar* v_i4 [[buffer(3)]],
    device half* k_sc [[buffer(4)]],
    device half* v_sc [[buffer(5)]],
    device uchar* k_mu [[buffer(6)]],
    device uchar* v_mu [[buffer(7)]],
    device half* k_mu_sc [[buffer(8)]],
    device half* v_mu_sc [[buffer(9)]],
    constant GqaKvWriteParams& p [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint kh = tgid.x;
    uint sb = tgid.y;
    if (kh >= p.Hkv || sb >= p.T || tid >= p.HD) return;

    uint pos0 = p.start_pos + sb * 16u;
    uint half_hd = p.HD >> 1;
    uint wid = tid >> 5;
    uint lane = tid & 31u;
    uint nwarps = p.HD >> 5;

    threadgroup float red_k[8];
    threadgroup float red_v[8];
    threadgroup uchar pack_k[256];
    threadgroup uchar pack_v[256];

    float k16[16];
    float v16[16];
    float sum_k = 0.0f;
    float sum_v = 0.0f;
    for (uint j = 0; j < 16u; ++j) {
        ulong in_off = (ulong(sb * 16u + j) * p.Hkv + kh) * p.HD + tid;
        float kv = float(k_in[in_off]);
        float vv = float(v_in[in_off]);
        k16[j] = kv;
        v16[j] = vv;
        sum_k += kv;
        sum_v += vv;
    }

    float mu_k = sum_k * 0.0625f;
    float mu_v = sum_v * 0.0625f;
    float mk_p = simd_max(fabs(mu_k));
    float mv_p = simd_max(fabs(mu_v));
    if (lane == 0u) {
        red_k[wid] = mk_p;
        red_v[wid] = mv_p;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float amax_mk = 0.0f;
    float amax_mv = 0.0f;
    for (uint w = 0; w < nwarps; ++w) {
        amax_mk = fmax(amax_mk, red_k[w]);
        amax_mv = fmax(amax_mv, red_v[w]);
    }
    half sc_mk_h = (amax_mk > 1e-8f) ? half(amax_mk * (1.0f / 7.0f)) : half(0.0h);
    half sc_mv_h = (amax_mv > 1e-8f) ? half(amax_mv * (1.0f / 7.0f)) : half(0.0h);
    float sc_mk = float(sc_mk_h);
    float sc_mv = float(sc_mv_h);
    uint q_mk = gqa_quant4(mu_k, sc_mk);
    uint q_mv = gqa_quant4(mu_v, sc_mv);
    float mu_hat_k = float(int(q_mk) - 8) * sc_mk;
    float mu_hat_v = float(int(q_mv) - 8) * sc_mv;

    pack_k[tid] = uchar(q_mk);
    pack_v[tid] = uchar(q_mv);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    ulong mu_idx = ulong(p.slot_id) * p.slot_sb_stride + ulong(pos0 >> 4) * p.Hkv + kh;
    if (tid == 0u) {
        k_mu_sc[mu_idx] = sc_mk_h;
        v_mu_sc[mu_idx] = sc_mv_h;
    }
    if (tid < half_hd) {
        k_mu[mu_idx * half_hd + tid] = uchar(pack_k[tid * 2u] | (pack_k[tid * 2u + 1u] << 4));
        v_mu[mu_idx * half_hd + tid] = uchar(pack_v[tid * 2u] | (pack_v[tid * 2u + 1u] << 4));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint j = 0; j < 16u; ++j) {
        float ek = k16[j] - mu_hat_k;
        float ev = v16[j] - mu_hat_v;
        float ek_p = simd_max(fabs(ek));
        float ev_p = simd_max(fabs(ev));
        if (lane == 0u) {
            red_k[wid] = ek_p;
            red_v[wid] = ev_p;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float amax_ek = 0.0f;
        float amax_ev = 0.0f;
        for (uint w = 0; w < nwarps; ++w) {
            amax_ek = fmax(amax_ek, red_k[w]);
            amax_ev = fmax(amax_ev, red_v[w]);
        }
        half sc_ek_h = (amax_ek > 1e-8f) ? half(amax_ek * (1.0f / 7.0f)) : half(0.0h);
        half sc_ev_h = (amax_ev > 1e-8f) ? half(amax_ev * (1.0f / 7.0f)) : half(0.0h);
        float sc_ek = float(sc_ek_h);
        float sc_ev = float(sc_ev_h);
        pack_k[tid] = uchar(gqa_quant4(ek, sc_ek));
        pack_v[tid] = uchar(gqa_quant4(ev, sc_ev));
        threadgroup_barrier(mem_flags::mem_threadgroup);

        ulong tok_idx = ulong(p.slot_id) * p.slot_tok_stride + ulong(pos0 + j) * p.Hkv + kh;
        if (tid == 0u) {
            k_sc[tok_idx] = sc_ek_h;
            v_sc[tok_idx] = sc_ev_h;
        }
        if (tid < half_hd) {
            k_i4[tok_idx * half_hd + tid] = uchar(pack_k[tid * 2u] | (pack_k[tid * 2u + 1u] << 4));
            v_i4[tok_idx * half_hd + tid] = uchar(pack_v[tid * 2u] | (pack_v[tid * 2u + 1u] << 4));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

static inline void gqa_sealkv_write_one(
    device const bfloat* k_in,
    device const bfloat* v_in,
    device uchar* k_i4,
    device uchar* v_i4,
    device half* k_sc,
    device half* v_sc,
    device uchar* k_mu,
    device uchar* v_mu,
    device half* k_mu_sc,
    device half* v_mu_sc,
    uint row,
    uint kh,
    uint pos,
    uint slot_id,
    uint Hkv,
    uint HD,
    ulong slot_tok_stride,
    ulong slot_sb_stride,
    uint lane)
{
    uint half_hd = HD >> 1;
    uint pairs_per_lane = half_hd >> 5;
    ulong tok_idx = ulong(slot_id) * slot_tok_stride + ulong(pos) * Hkv + kh;
    ulong mu_idx = ulong(slot_id) * slot_sb_stride + ulong(pos >> 4) * Hkv + kh;

    float mks = 0.0f;
    float mvs = 0.0f;
    if ((pos & 15u) == 0u) {
        if (lane == 0u) {
            k_mu_sc[mu_idx] = half(0.0h);
            v_mu_sc[mu_idx] = half(0.0h);
        }
        for (uint i = 0; i < pairs_per_lane; ++i) {
            uint p_idx = lane + (i << 5);
            k_mu[mu_idx * half_hd + p_idx] = uchar(0x88u);
            v_mu[mu_idx * half_hd + p_idx] = uchar(0x88u);
        }
    } else {
        mks = float(k_mu_sc[mu_idx]);
        mvs = float(v_mu_sc[mu_idx]);
    }

    ulong in_base = (ulong(row) * Hkv + kh) * HD;
    float rk0[4], rk1[4], rv0[4], rv1[4];
    float kmax = 0.0f;
    float vmax = 0.0f;
    for (uint i = 0; i < pairs_per_lane; ++i) {
        uint p_idx = lane + (i << 5);
        uint d0 = p_idx * 2u;
        float k0 = float(k_in[in_base + d0]);
        float k1 = float(k_in[in_base + d0 + 1u]);
        float v0 = float(v_in[in_base + d0]);
        float v1 = float(v_in[in_base + d0 + 1u]);
        if (mks != 0.0f) {
            uchar mk = k_mu[mu_idx * half_hd + p_idx];
            k0 -= float(int(mk & 0xFu) - 8) * mks;
            k1 -= float(int(mk >> 4) - 8) * mks;
        }
        if (mvs != 0.0f) {
            uchar mv = v_mu[mu_idx * half_hd + p_idx];
            v0 -= float(int(mv & 0xFu) - 8) * mvs;
            v1 -= float(int(mv >> 4) - 8) * mvs;
        }
        rk0[i] = k0; rk1[i] = k1;
        rv0[i] = v0; rv1[i] = v1;
        kmax = fmax(kmax, fmax(fabs(k0), fabs(k1)));
        vmax = fmax(vmax, fmax(fabs(v0), fabs(v1)));
    }
    kmax = simd_max(kmax);
    vmax = simd_max(vmax);
    half ks_h = (kmax > 1e-8f) ? half(kmax * (1.0f / 7.0f)) : half(0.0h);
    half vs_h = (vmax > 1e-8f) ? half(vmax * (1.0f / 7.0f)) : half(0.0h);
    float ks = float(ks_h);
    float vs = float(vs_h);
    if (lane == 0u) {
        k_sc[tok_idx] = ks_h;
        v_sc[tok_idx] = vs_h;
    }
    for (uint i = 0; i < pairs_per_lane; ++i) {
        uint p_idx = lane + (i << 5);
        uint qk0 = gqa_quant4(rk0[i], ks);
        uint qk1 = gqa_quant4(rk1[i], ks);
        uint qv0 = gqa_quant4(rv0[i], vs);
        uint qv1 = gqa_quant4(rv1[i], vs);
        k_i4[tok_idx * half_hd + p_idx] = uchar(qk0 | (qk1 << 4));
        v_i4[tok_idx * half_hd + p_idx] = uchar(qv0 | (qv1 << 4));
    }
}

kernel void gqa_kv_sealkv_write_tok(
    device const bfloat* k_in [[buffer(0)]],
    device const bfloat* v_in [[buffer(1)]],
    device uchar* k_i4 [[buffer(2)]],
    device uchar* v_i4 [[buffer(3)]],
    device half* k_sc [[buffer(4)]],
    device half* v_sc [[buffer(5)]],
    device uchar* k_mu [[buffer(6)]],
    device uchar* v_mu [[buffer(7)]],
    device half* k_mu_sc [[buffer(8)]],
    device half* v_mu_sc [[buffer(9)]],
    constant GqaKvWriteParams& p [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]])
{
    uint kh = tgid.x;
    uint t = tgid.y;
    if (kh >= p.Hkv || t >= p.T) return;
    gqa_sealkv_write_one(
        k_in, v_in, k_i4, v_i4, k_sc, v_sc, k_mu, v_mu, k_mu_sc, v_mu_sc,
        t, kh, p.start_pos + t, p.slot_id, p.Hkv, p.HD, p.slot_tok_stride, p.slot_sb_stride, lane);
}

kernel void gqa_kv_sealkv_write_batch(
    device const bfloat* k_in [[buffer(0)]],
    device const bfloat* v_in [[buffer(1)]],
    device uchar* k_i4 [[buffer(2)]],
    device uchar* v_i4 [[buffer(3)]],
    device half* k_sc [[buffer(4)]],
    device half* v_sc [[buffer(5)]],
    device uchar* k_mu [[buffer(6)]],
    device uchar* v_mu [[buffer(7)]],
    device half* k_mu_sc [[buffer(8)]],
    device half* v_mu_sc [[buffer(9)]],
    device const int* slots [[buffer(10)]],
    device const int* positions [[buffer(11)]],
    constant GqaKvWriteParams& p [[buffer(12)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]])
{
    uint kh = tgid.x;
    uint b = tgid.y;
    if (kh >= p.Hkv || b >= p.T) return;
    gqa_sealkv_write_one(
        k_in, v_in, k_i4, v_i4, k_sc, v_sc, k_mu, v_mu, k_mu_sc, v_mu_sc,
        b, kh, uint(positions[b]), uint(slots[b]), p.Hkv, p.HD, p.slot_tok_stride, p.slot_sb_stride, lane);
}

static inline void gqa_attn_sealkv_split_body(
    device const bfloat* q,
    device const uchar* k_i4,
    device const uchar* v_i4,
    device const half* k_sc,
    device const half* v_sc,
    device const uchar* k_mu,
    device const uchar* v_mu,
    device const half* k_mu_sc,
    device const half* v_mu_sc,
    device float* part_m,
    device float* part_l,
    device float* part_o,
    uint row,
    uint hq,
    uint sp,
    uint q_pos,
    uint slot_id,
    constant GqaKvAttnParams& p,
    uint lane)
{
    uint kh = hq / (p.Hq / p.Hkv);
    uint half_hd = p.HD >> 1;
    uint pairs_per_lane = half_hd >> 5;
    uint k_len = q_pos + 1u;
    uint chunk = (k_len + p.n_splits - 1u) / p.n_splits;
    uint ks = sp * chunk;
    uint ke = min(k_len, ks + chunk);

    ulong slot_idx = ((ulong(row) * p.Hq + hq) * p.n_splits + sp);
    if (ks >= ke) {
        if (lane == 0u) {
            part_m[slot_idx] = -1e30f;
            part_l[slot_idx] = 0.0f;
        }
        for (uint i = 0; i < pairs_per_lane; ++i) {
            uint d0 = (lane + (i << 5)) * 2u;
            part_o[slot_idx * p.HD + d0] = 0.0f;
            part_o[slot_idx * p.HD + d0 + 1u] = 0.0f;
        }
        return;
    }

    float q0[4], q1[4];
    float a0[4], a1[4];
    ulong q_base = (ulong(row) * p.Hq + hq) * p.HD;
    for (uint i = 0; i < pairs_per_lane; ++i) {
        uint d0 = (lane + (i << 5)) * 2u;
        q0[i] = float(q[q_base + d0]);
        q1[i] = float(q[q_base + d0 + 1u]);
        a0[i] = 0.0f;
        a1[i] = 0.0f;
    }

    float inv_sqrt_d = rsqrt(float(p.HD));
    float m_val = -1e30f;
    float l_val = 0.0f;

    ulong slot_tok_base = ulong(slot_id) * p.slot_tok_stride;
    ulong slot_sb_base = ulong(slot_id) * p.slot_sb_stride;
    uint cur_sb = 0xFFFFFFFFu;
    float mks = 0.0f, mvs = 0.0f;
    float mk0[4], mk1[4], mv0[4], mv1[4];

    for (uint kp = ks; kp < ke; ++kp) {
        uint sb = kp >> 4;
        if (sb != cur_sb) {
            cur_sb = sb;
            ulong mu_idx = slot_sb_base + ulong(sb) * p.Hkv + kh;
            mks = float(k_mu_sc[mu_idx]);
            mvs = float(v_mu_sc[mu_idx]);
            for (uint i = 0; i < pairs_per_lane; ++i) {
                uint p_idx = lane + (i << 5);
                uchar mk = k_mu[mu_idx * half_hd + p_idx];
                uchar mv = v_mu[mu_idx * half_hd + p_idx];
                mk0[i] = float(int(mk & 0xFu) - 8) * mks;
                mk1[i] = float(int(mk >> 4) - 8) * mks;
                mv0[i] = float(int(mv & 0xFu) - 8) * mvs;
                mv1[i] = float(int(mv >> 4) - 8) * mvs;
            }
        }
        ulong tok_idx = slot_tok_base + ulong(kp) * p.Hkv + kh;
        float rks = float(k_sc[tok_idx]);
        float rvs = float(v_sc[tok_idx]);
        float dot = 0.0f;
        for (uint i = 0; i < pairs_per_lane; ++i) {
            uint p_idx = lane + (i << 5);
            uchar pk = k_i4[tok_idx * half_hd + p_idx];
            float kv0 = fma(float(int(pk & 0xFu) - 8), rks, mk0[i]);
            float kv1 = fma(float(int(pk >> 4) - 8), rks, mk1[i]);
            dot = fma(q0[i], kv0, fma(q1[i], kv1, dot));
        }
        dot = simd_sum(dot) * inv_sqrt_d;
        float m_new = fmax(m_val, dot);
        float alpha = (l_val > 0.0f) ? exp(m_val - m_new) : 0.0f;
        float pr = exp(dot - m_new);
        l_val = l_val * alpha + pr;
        for (uint i = 0; i < pairs_per_lane; ++i) {
            uint p_idx = lane + (i << 5);
            uchar pv = v_i4[tok_idx * half_hd + p_idx];
            float vv0 = fma(float(int(pv & 0xFu) - 8), rvs, mv0[i]);
            float vv1 = fma(float(int(pv >> 4) - 8), rvs, mv1[i]);
            a0[i] = fma(pr, vv0, a0[i] * alpha);
            a1[i] = fma(pr, vv1, a1[i] * alpha);
        }
        m_val = m_new;
    }

    if (lane == 0u) {
        part_m[slot_idx] = m_val;
        part_l[slot_idx] = l_val;
    }
    for (uint i = 0; i < pairs_per_lane; ++i) {
        uint d0 = (lane + (i << 5)) * 2u;
        part_o[slot_idx * p.HD + d0] = a0[i];
        part_o[slot_idx * p.HD + d0 + 1u] = a1[i];
    }
}

kernel void gqa_attn_sealkv_splitk(
    device const bfloat* q [[buffer(0)]],
    device const uchar* k_i4 [[buffer(1)]],
    device const uchar* v_i4 [[buffer(2)]],
    device const half* k_sc [[buffer(3)]],
    device const half* v_sc [[buffer(4)]],
    device const uchar* k_mu [[buffer(5)]],
    device const uchar* v_mu [[buffer(6)]],
    device const half* k_mu_sc [[buffer(7)]],
    device const half* v_mu_sc [[buffer(8)]],
    device float* part_m [[buffer(9)]],
    device float* part_l [[buffer(10)]],
    device float* part_o [[buffer(11)]],
    constant GqaKvAttnParams& p [[buffer(12)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]])
{
    uint hq = tgid.x;
    uint t = tgid.y;
    uint sp = tgid.z;
    if (hq >= p.Hq || t >= p.T || sp >= p.n_splits) return;
    gqa_attn_sealkv_split_body(
        q, k_i4, v_i4, k_sc, v_sc, k_mu, v_mu, k_mu_sc, v_mu_sc,
        part_m, part_l, part_o, t, hq, sp, p.start_pos + t, p.slot_id, p, lane);
}

kernel void gqa_attn_sealkv_batch_splitk(
    device const bfloat* q [[buffer(0)]],
    device const uchar* k_i4 [[buffer(1)]],
    device const uchar* v_i4 [[buffer(2)]],
    device const half* k_sc [[buffer(3)]],
    device const half* v_sc [[buffer(4)]],
    device const uchar* k_mu [[buffer(5)]],
    device const uchar* v_mu [[buffer(6)]],
    device const half* k_mu_sc [[buffer(7)]],
    device const half* v_mu_sc [[buffer(8)]],
    device float* part_m [[buffer(9)]],
    device float* part_l [[buffer(10)]],
    device float* part_o [[buffer(11)]],
    device const int* slots [[buffer(12)]],
    device const int* positions [[buffer(13)]],
    constant GqaKvAttnParams& p [[buffer(14)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]])
{
    uint hq = tgid.x;
    uint b = tgid.y;
    uint sp = tgid.z;
    if (hq >= p.Hq || b >= p.T || sp >= p.n_splits) return;
    gqa_attn_sealkv_split_body(
        q, k_i4, v_i4, k_sc, v_sc, k_mu, v_mu, k_mu_sc, v_mu_sc,
        part_m, part_l, part_o, b, hq, sp, uint(positions[b]), uint(slots[b]), p, lane);
}

kernel void gqa_attn_sealkv_splitk_reduce(
    device const bfloat* gate [[buffer(0)]],
    device const float* part_m [[buffer(1)]],
    device const float* part_l [[buffer(2)]],
    device const float* part_o [[buffer(3)]],
    device bfloat* out [[buffer(4)]],
    constant GqaKvAttnParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]])
{
    if (tgid.x >= p.Hq || tgid.y >= p.T) return;
    gqa_attn_splitk_reduce_body(gate, part_m, part_l, part_o, out, tgid.y, tgid.x, p, lane);
}

kernel void gqa_attn_sealkv_batch_splitk_reduce(
    device const bfloat* gate [[buffer(0)]],
    device const float* part_m [[buffer(1)]],
    device const float* part_l [[buffer(2)]],
    device const float* part_o [[buffer(3)]],
    device bfloat* out [[buffer(4)]],
    constant GqaKvAttnParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]])
{
    if (tgid.x >= p.Hq || tgid.y >= p.T) return;
    gqa_attn_splitk_reduce_body(gate, part_m, part_l, part_o, out, tgid.y, tgid.x, p, lane);
}

kernel void gqa_attn_fp8_gqa4_splitk(
    device const bfloat* q [[buffer(0)]],
    device const uchar* k_cache [[buffer(1)]],
    device const uchar* v_cache [[buffer(2)]],
    device const float* k_scale [[buffer(3)]],
    device const float* v_scale [[buffer(4)]],
    device float* part_m [[buffer(5)]],
    device float* part_l [[buffer(6)]],
    device float* part_o [[buffer(7)]],
    constant GqaKvAttnParams& p [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint wid = tid >> 5;
    uint lane = tid & 31u;
    uint hq = tgid.x * 4u + wid;
    uint t = tgid.y;
    uint sp = tgid.z;
    if (t >= p.T || sp >= p.n_splits) return;
    uint kh = (tgid.x * 4u) / (p.Hq / p.Hkv);
    uint q_pos = p.start_pos + t;
    uint k_len = q_pos + 1u;
    uint chunk = (k_len + p.n_splits - 1u) / p.n_splits;
    uint ks = sp * chunk;
    uint ke = min(k_len, ks + chunk);

    ulong slot_idx = ((ulong(t) * p.Hq + hq) * p.n_splits + sp);
    if (ks >= ke) {
        if (hq < p.Hq) {
            if (lane == 0u) {
                part_m[slot_idx] = -1e30f;
                part_l[slot_idx] = 0.0f;
            }
            part_o[slot_idx * 128u + lane] = 0.0f;
            part_o[slot_idx * 128u + lane + 32u] = 0.0f;
            part_o[slot_idx * 128u + lane + 64u] = 0.0f;
            part_o[slot_idx * 128u + lane + 96u] = 0.0f;
        }
        return;
    }

    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
    if (hq < p.Hq) {
        ulong q_base = (ulong(t) * p.Hq + hq) * 128u;
        q0 = float(q[q_base + lane]);
        q1 = float(q[q_base + lane + 32u]);
        q2 = float(q[q_base + lane + 64u]);
        q3 = float(q[q_base + lane + 96u]);
    }
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float m_val = -1e30f;
    float l_val = 0.0f;
    float inv_sqrt_d = rsqrt(128.0f);

    threadgroup half k_tg[16][128];
    threadgroup half v_tg[16][128];
    threadgroup float ks_tg[16];
    threadgroup float vs_tg[16];

    uint r = tid >> 3;
    uint c0 = (tid & 7u) * 16u;
    ulong slot_tok_base = ulong(p.slot_id) * p.slot_tok_stride;

    for (uint kp0 = ks; kp0 < ke; kp0 += 16u) {
        uint tile_len = min(16u, ke - kp0);
        if (r < tile_len) {
            ulong tok_idx = slot_tok_base + ulong(kp0 + r) * p.Hkv + kh;
            if ((tid & 7u) == 0u) {
                ks_tg[r] = k_scale[tok_idx] * inv_sqrt_d;
                vs_tg[r] = v_scale[tok_idx];
            }
            ulong kv_base = tok_idx * 128u + c0;
            device const uchar4* kp4 = reinterpret_cast<device const uchar4*>(k_cache + kv_base);
            device const uchar4* vp4 = reinterpret_cast<device const uchar4*>(v_cache + kv_base);
            for (uint i = 0; i < 4u; ++i) {
                uchar4 kb = kp4[i];
                uchar4 vb = vp4[i];
                uint col = c0 + i * 4u;
                k_tg[r][col + 0u] = half(gqa_fp8_e4m3_to_f32(kb.x));
                k_tg[r][col + 1u] = half(gqa_fp8_e4m3_to_f32(kb.y));
                k_tg[r][col + 2u] = half(gqa_fp8_e4m3_to_f32(kb.z));
                k_tg[r][col + 3u] = half(gqa_fp8_e4m3_to_f32(kb.w));
                v_tg[r][col + 0u] = half(gqa_fp8_e4m3_to_f32(vb.x));
                v_tg[r][col + 1u] = half(gqa_fp8_e4m3_to_f32(vb.y));
                v_tg[r][col + 2u] = half(gqa_fp8_e4m3_to_f32(vb.z));
                v_tg[r][col + 3u] = half(gqa_fp8_e4m3_to_f32(vb.w));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (hq < p.Hq) {
            for (uint j = 0; j < tile_len; ++j) {
                float dot = fma(q0, float(k_tg[j][lane]),
                            fma(q1, float(k_tg[j][lane + 32u]),
                            fma(q2, float(k_tg[j][lane + 64u]),
                                q3 * float(k_tg[j][lane + 96u]))));
                dot = simd_sum(dot) * ks_tg[j];
                float m_new = fmax(m_val, dot);
                float alpha = (l_val > 0.0f) ? exp(m_val - m_new) : 0.0f;
                float pr = exp(dot - m_new);
                float prv = pr * vs_tg[j];
                l_val = l_val * alpha + pr;
                a0 = fma(prv, float(v_tg[j][lane]),       a0 * alpha);
                a1 = fma(prv, float(v_tg[j][lane + 32u]), a1 * alpha);
                a2 = fma(prv, float(v_tg[j][lane + 64u]), a2 * alpha);
                a3 = fma(prv, float(v_tg[j][lane + 96u]), a3 * alpha);
                m_val = m_new;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (hq < p.Hq) {
        if (lane == 0u) {
            part_m[slot_idx] = m_val;
            part_l[slot_idx] = l_val;
        }
        part_o[slot_idx * 128u + lane] = a0;
        part_o[slot_idx * 128u + lane + 32u] = a1;
        part_o[slot_idx * 128u + lane + 64u] = a2;
        part_o[slot_idx * 128u + lane + 96u] = a3;
    }
}

kernel void gqa_attn_sealkv_gqa4_splitk(
    device const bfloat* q [[buffer(0)]],
    device const uchar* k_i4 [[buffer(1)]],
    device const uchar* v_i4 [[buffer(2)]],
    device const half* k_sc [[buffer(3)]],
    device const half* v_sc [[buffer(4)]],
    device const uchar* k_mu [[buffer(5)]],
    device const uchar* v_mu [[buffer(6)]],
    device const half* k_mu_sc [[buffer(7)]],
    device const half* v_mu_sc [[buffer(8)]],
    device float* part_m [[buffer(9)]],
    device float* part_l [[buffer(10)]],
    device float* part_o [[buffer(11)]],
    constant GqaKvAttnParams& p [[buffer(12)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint wid = tid >> 5;
    uint lane = tid & 31u;
    uint hq = tgid.x * 4u + wid;
    uint t = tgid.y;
    uint sp = tgid.z;
    if (t >= p.T || sp >= p.n_splits) return;
    uint kh = (tgid.x * 4u) / (p.Hq / p.Hkv);
    uint q_pos = p.start_pos + t;
    uint k_len = q_pos + 1u;
    uint chunk = (k_len + p.n_splits - 1u) / p.n_splits;
    uint ks = sp * chunk;
    uint ke = min(k_len, ks + chunk);

    ulong slot_idx = ((ulong(t) * p.Hq + hq) * p.n_splits + sp);
    if (ks >= ke) {
        if (hq < p.Hq) {
            if (lane == 0u) {
                part_m[slot_idx] = -1e30f;
                part_l[slot_idx] = 0.0f;
            }
            part_o[slot_idx * 128u + lane] = 0.0f;
            part_o[slot_idx * 128u + lane + 32u] = 0.0f;
            part_o[slot_idx * 128u + lane + 64u] = 0.0f;
            part_o[slot_idx * 128u + lane + 96u] = 0.0f;
        }
        return;
    }

    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
    if (hq < p.Hq) {
        ulong q_base = (ulong(t) * p.Hq + hq) * 128u;
        q0 = float(q[q_base + lane]);
        q1 = float(q[q_base + lane + 32u]);
        q2 = float(q[q_base + lane + 64u]);
        q3 = float(q[q_base + lane + 96u]);
    }
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float m_val = -1e30f;
    float l_val = 0.0f;
    float inv_sqrt_d = rsqrt(128.0f);

    threadgroup half k_tg[16][128];
    threadgroup half v_tg[16][128];

    uint r = tid >> 3;
    uint p0 = (tid & 7u) * 8u;
    ulong slot_tok_base = ulong(p.slot_id) * p.slot_tok_stride;
    ulong slot_sb_base = ulong(p.slot_id) * p.slot_sb_stride;

    for (uint kp0 = ks; kp0 < ke; kp0 += 16u) {
        uint tile_len = min(16u, ke - kp0);
        if (r < tile_len) {
            uint kp = kp0 + r;
            ulong tok_idx = slot_tok_base + ulong(kp) * p.Hkv + kh;
            ulong mu_idx = slot_sb_base + ulong(kp >> 4) * p.Hkv + kh;
            float rks = float(k_sc[tok_idx]);
            float rvs = float(v_sc[tok_idx]);
            float mks = float(k_mu_sc[mu_idx]);
            float mvs = float(v_mu_sc[mu_idx]);
            device const uchar4* pk4 = reinterpret_cast<device const uchar4*>(k_i4 + tok_idx * 64u + p0);
            device const uchar4* pv4 = reinterpret_cast<device const uchar4*>(v_i4 + tok_idx * 64u + p0);
            device const uchar4* mk4 = reinterpret_cast<device const uchar4*>(k_mu + mu_idx * 64u + p0);
            device const uchar4* mv4 = reinterpret_cast<device const uchar4*>(v_mu + mu_idx * 64u + p0);
            for (uint w = 0; w < 2u; ++w) {
                uchar4 pk = pk4[w];
                uchar4 pv = pv4[w];
                uchar4 mk = mk4[w];
                uchar4 mv = mv4[w];
                uint col = (p0 + w * 4u) * 2u;
                uchar pkb[4] = {pk.x, pk.y, pk.z, pk.w};
                uchar pvb[4] = {pv.x, pv.y, pv.z, pv.w};
                uchar mkb[4] = {mk.x, mk.y, mk.z, mk.w};
                uchar mvb[4] = {mv.x, mv.y, mv.z, mv.w};
                for (uint i = 0; i < 4u; ++i) {
                    k_tg[r][col + i * 2u + 0u] = half(fma(float(int(pkb[i] & 0xFu) - 8), rks, float(int(mkb[i] & 0xFu) - 8) * mks));
                    k_tg[r][col + i * 2u + 1u] = half(fma(float(int(pkb[i] >> 4) - 8),   rks, float(int(mkb[i] >> 4) - 8)   * mks));
                    v_tg[r][col + i * 2u + 0u] = half(fma(float(int(pvb[i] & 0xFu) - 8), rvs, float(int(mvb[i] & 0xFu) - 8) * mvs));
                    v_tg[r][col + i * 2u + 1u] = half(fma(float(int(pvb[i] >> 4) - 8),   rvs, float(int(mvb[i] >> 4) - 8)   * mvs));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (hq < p.Hq) {
            for (uint j = 0; j < tile_len; ++j) {
                float dot = fma(q0, float(k_tg[j][lane]),
                            fma(q1, float(k_tg[j][lane + 32u]),
                            fma(q2, float(k_tg[j][lane + 64u]),
                                q3 * float(k_tg[j][lane + 96u]))));
                dot = simd_sum(dot) * inv_sqrt_d;
                float m_new = fmax(m_val, dot);
                float alpha = (l_val > 0.0f) ? exp(m_val - m_new) : 0.0f;
                float pr = exp(dot - m_new);
                l_val = l_val * alpha + pr;
                a0 = fma(pr, float(v_tg[j][lane]),       a0 * alpha);
                a1 = fma(pr, float(v_tg[j][lane + 32u]), a1 * alpha);
                a2 = fma(pr, float(v_tg[j][lane + 64u]), a2 * alpha);
                a3 = fma(pr, float(v_tg[j][lane + 96u]), a3 * alpha);
                m_val = m_new;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (hq < p.Hq) {
        if (lane == 0u) {
            part_m[slot_idx] = m_val;
            part_l[slot_idx] = l_val;
        }
        part_o[slot_idx * 128u + lane] = a0;
        part_o[slot_idx * 128u + lane + 32u] = a1;
        part_o[slot_idx * 128u + lane + 64u] = a2;
        part_o[slot_idx * 128u + lane + 96u] = a3;
    }
}
