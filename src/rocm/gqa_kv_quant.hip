#include "rocm/gqa_kv_quant.hpp"
#include <hip/hip_fp16.h>
#include <algorithm>
#include <cmath>

namespace ink {
namespace {

__device__ __forceinline__ float gqa_hip_block32_sum(float v, float* smem) {
    int tid = threadIdx.x;
    smem[tid] = v;
    __syncthreads();
    for (int s = 16; s > 0; s >>= 1) {
        if (tid < s) smem[tid] += smem[tid + s];
        __syncthreads();
    }
    return smem[0];
}

__device__ __forceinline__ float gqa_hip_block32_max(float v, float* smem) {
    int tid = threadIdx.x;
    smem[tid] = v;
    __syncthreads();
    for (int s = 16; s > 0; s >>= 1) {
        if (tid < s) smem[tid] = fmaxf(smem[tid], smem[tid + s]);
        __syncthreads();
    }
    return smem[0];
}

__device__ __forceinline__ float gqa_hip_f16u_to_f32(uint16_t bits) {
    __half h;
    *reinterpret_cast<uint16_t*>(&h) = bits;
    return __half2float(h);
}

__device__ __forceinline__ uint16_t gqa_hip_f32_to_f16u(float f) {
    __half h = __float2half(f);
    return *reinterpret_cast<uint16_t*>(&h);
}

__device__ __forceinline__ float gqa_hip_fp8_to_f32(uint8_t code) {
    uint32_t mag = static_cast<uint32_t>(code & 0x7Fu);
    if (mag == 0x7Fu) return 0.0f;
    uint32_t sign = static_cast<uint32_t>(code & 0x80u) << 24;
    if (mag < 8u) {
        float sub = static_cast<float>(mag) * 0x1p-9f;
        return (code & 0x80u) ? -sub : sub;
    }
    uint32_t bits = sign | ((mag << 20) + (120u << 23));
    return __uint_as_float(bits);
}

__device__ __forceinline__ uint8_t gqa_hip_f32_to_fp8(float x) {
    if (!isfinite(x)) return (x < 0.0f) ? 0xFEu : 0x7Eu;
    uint8_t sign = (x < 0.0f) ? 0x80u : 0x00u;
    float ax = fabsf(x);
    if (ax >= 448.0f) return static_cast<uint8_t>(sign | 0x7Eu);
    if (ax < 0x1p-10f) return sign;
    if (ax < 0x1p-6f) {
        int m = __float2int_rn(ax * 512.0f);
        if (m <= 0) return sign;
        if (m >= 8) return static_cast<uint8_t>(sign | 0x08u);
        return static_cast<uint8_t>(sign | static_cast<uint8_t>(m));
    }
    uint32_t bits = __float_as_uint(ax);
    int exp = static_cast<int>((bits >> 23) & 0xFFu) - 127 + 7;
    uint32_t mant = bits & 0x007FFFFFu;
    uint32_t rounded = mant + (1u << 19) - 1u + ((mant >> 20) & 1u);
    if (rounded >= (1u << 23)) {
        rounded = 0u;
        ++exp;
    }
    uint32_t m3 = rounded >> 20;
    if (exp >= 15 && m3 >= 7u) {
        exp = 15;
        m3 = 6u;
    }
    return static_cast<uint8_t>(sign | (static_cast<uint32_t>(exp) << 3) | m3);
}

__device__ __forceinline__ int gqa_hip_quant4(float val, float sc) {
    if (sc <= 0.0f) return 8;
    int q = __float2int_rn(val / sc) + 8;
    return max(0, min(15, q));
}

__device__ __forceinline__ void gqa_hip_fp8_write_one(
    const __hip_bfloat16* k_in,
    const __hip_bfloat16* v_in,
    const GqaFp8KvSlotRocm& slot,
    int row,
    int kh,
    int pos,
    int Hkv,
    int HD,
    int lane,
    float* smem)
{
    int elems = HD >> 5;
    int64_t in_base = ((int64_t)row * Hkv + kh) * HD;
    int64_t tok_idx = (int64_t)pos * Hkv + kh;
    int64_t dst_base = tok_idx * HD;

    float kv[8], vv[8];
    float kmax = 0.0f, vmax = 0.0f;
    for (int i = 0; i < elems; ++i) {
        int d = lane + (i << 5);
        kv[i] = __bfloat162float(k_in[in_base + d]);
        vv[i] = __bfloat162float(v_in[in_base + d]);
        kmax = fmaxf(kmax, fabsf(kv[i]));
        vmax = fmaxf(vmax, fabsf(vv[i]));
    }
    kmax = gqa_hip_block32_max(kmax, smem);
    vmax = gqa_hip_block32_max(vmax, smem);
    float ksc = fmaxf(kmax * (1.0f / 448.0f), 1e-12f);
    float vsc = fmaxf(vmax * (1.0f / 448.0f), 1e-12f);
    float kinv = 1.0f / ksc;
    float vinv = 1.0f / vsc;
    if (lane == 0) {
        slot.k_scale[tok_idx] = ksc;
        slot.v_scale[tok_idx] = vsc;
    }
    for (int i = 0; i < elems; ++i) {
        int d = lane + (i << 5);
        slot.k_fp8[dst_base + d] = gqa_hip_f32_to_fp8(kv[i] * kinv);
        slot.v_fp8[dst_base + d] = gqa_hip_f32_to_fp8(vv[i] * vinv);
    }
}

__global__ void gqa_hip_fp8_write_kernel(
    const __hip_bfloat16* __restrict__ k_in,
    const __hip_bfloat16* __restrict__ v_in,
    GqaFp8KvSlotRocm slot,
    int T,
    int start_pos,
    const int32_t* __restrict__ d_pos,
    int Hkv,
    int HD)
{
    __shared__ float smem[32];
    int kh = blockIdx.x;
    int t = blockIdx.y;
    int lane = threadIdx.x;
    if (kh >= Hkv || t >= T) return;
    int pos = (d_pos ? *d_pos : start_pos) + t;
    gqa_hip_fp8_write_one(k_in, v_in, slot, t, kh, pos, Hkv, HD, lane, smem);
}

__global__ void gqa_hip_fp8_write_batch_kernel(
    const __hip_bfloat16* __restrict__ k_in,
    const __hip_bfloat16* __restrict__ v_in,
    const GqaFp8KvSlotRocm* __restrict__ d_slots,
    const int32_t* __restrict__ d_positions,
    int B,
    int Hkv,
    int HD)
{
    __shared__ float smem[32];
    int kh = blockIdx.x;
    int b = blockIdx.y;
    int lane = threadIdx.x;
    if (kh >= Hkv || b >= B) return;
    gqa_hip_fp8_write_one(k_in, v_in, d_slots[b], b, kh, d_positions[b], Hkv, HD, lane, smem);
}

__device__ __forceinline__ void gqa_hip_attn_fp8_split_dev(
    const __hip_bfloat16* q,
    const GqaFp8KvSlotRocm& slot,
    float* part_m,
    float* part_l,
    float* part_o,
    int row,
    int hq,
    int sp,
    int q_pos,
    int Hq,
    int Hkv,
    int HD,
    int n_splits,
    int lane,
    float* smem)
{
    int kh = hq / (Hq / Hkv);
    int elems = HD >> 5;
    int k_len = q_pos + 1;
    int chunk = (k_len + n_splits - 1) / n_splits;
    int ks = sp * chunk;
    int ke = min(k_len, ks + chunk);

    int64_t slot_idx = ((int64_t)row * Hq + hq) * n_splits + sp;
    if (ks >= ke) {
        if (lane == 0) {
            part_m[slot_idx] = -1e30f;
            part_l[slot_idx] = 0.0f;
        }
        for (int i = 0; i < elems; ++i) {
            part_o[slot_idx * HD + lane + (i << 5)] = 0.0f;
        }
        return;
    }

    float qv[8], acc[8];
    int64_t q_base = ((int64_t)row * Hq + hq) * HD;
    for (int i = 0; i < elems; ++i) {
        qv[i] = __bfloat162float(q[q_base + lane + (i << 5)]);
        acc[i] = 0.0f;
    }
    float inv_sqrt_d = rsqrtf((float)HD);
    float m_val = -1e30f;
    float l_val = 0.0f;

    for (int kp = ks; kp < ke; ++kp) {
        int64_t tok_idx = (int64_t)kp * Hkv + kh;
        int64_t kv_base = tok_idx * HD;
        float ksc = slot.k_scale[tok_idx];
        float vsc = slot.v_scale[tok_idx];
        float dot = 0.0f;
        for (int i = 0; i < elems; ++i) {
            int d = lane + (i << 5);
            dot = fmaf(qv[i], gqa_hip_fp8_to_f32(slot.k_fp8[kv_base + d]), dot);
        }
        dot = gqa_hip_block32_sum(dot, smem) * ksc * inv_sqrt_d;
        float m_new = fmaxf(m_val, dot);
        float alpha = (l_val > 0.0f) ? expf(m_val - m_new) : 0.0f;
        float pr = expf(dot - m_new);
        float prv = pr * vsc;
        l_val = l_val * alpha + pr;
        for (int i = 0; i < elems; ++i) {
            int d = lane + (i << 5);
            acc[i] = fmaf(prv, gqa_hip_fp8_to_f32(slot.v_fp8[kv_base + d]), acc[i] * alpha);
        }
        m_val = m_new;
    }

    if (lane == 0) {
        part_m[slot_idx] = m_val;
        part_l[slot_idx] = l_val;
    }
    for (int i = 0; i < elems; ++i) {
        part_o[slot_idx * HD + lane + (i << 5)] = acc[i];
    }
}

__global__ void gqa_hip_attn_fp8_splitk_kernel(
    const __hip_bfloat16* __restrict__ q,
    GqaFp8KvSlotRocm slot,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    int T,
    int start_pos,
    const int32_t* __restrict__ d_pos,
    int Hq,
    int Hkv,
    int HD,
    int n_splits)
{
    __shared__ float smem[32];
    int hq = blockIdx.x;
    int t = blockIdx.y;
    int sp = blockIdx.z;
    int lane = threadIdx.x;
    if (hq >= Hq || t >= T || sp >= n_splits) return;
    int q_pos = (d_pos ? *d_pos : start_pos) + t;
    gqa_hip_attn_fp8_split_dev(q, slot, part_m, part_l, part_o, t, hq, sp, q_pos, Hq, Hkv, HD, n_splits, lane, smem);
}

__global__ void gqa_hip_attn_fp8_batch_splitk_kernel(
    const __hip_bfloat16* __restrict__ q,
    const GqaFp8KvSlotRocm* __restrict__ d_slots,
    const int32_t* __restrict__ d_positions,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    int B,
    int Hq,
    int Hkv,
    int HD,
    int n_splits)
{
    __shared__ float smem[32];
    int hq = blockIdx.x;
    int b = blockIdx.y;
    int sp = blockIdx.z;
    int lane = threadIdx.x;
    if (hq >= Hq || b >= B || sp >= n_splits) return;
    gqa_hip_attn_fp8_split_dev(q, d_slots[b], part_m, part_l, part_o, b, hq, sp, d_positions[b], Hq, Hkv, HD, n_splits, lane, smem);
}

__global__ void gqa_hip_attn_splitk_reduce_kernel(
    const __hip_bfloat16* __restrict__ gate,
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    const float* __restrict__ part_o,
    __hip_bfloat16* __restrict__ out,
    int rows,
    int Hq,
    int HD,
    int n_splits)
{
    int hq = blockIdx.x;
    int row = blockIdx.y;
    int lane = threadIdx.x;
    if (hq >= Hq || row >= rows) return;

    int elems = HD >> 5;
    int64_t base_slot = ((int64_t)row * Hq + hq) * n_splits;
    float m_tot = -1e30f;
    float l_tot = 0.0f;
    float acc[8];
    for (int i = 0; i < elems; ++i) acc[i] = 0.0f;

    for (int sp = 0; sp < n_splits; ++sp) {
        int64_t sidx = base_slot + sp;
        float ls = part_l[sidx];
        if (ls <= 0.0f) continue;
        float ms = part_m[sidx];
        float m_new = fmaxf(m_tot, ms);
        float a_old = (l_tot > 0.0f) ? expf(m_tot - m_new) : 0.0f;
        float a_new = expf(ms - m_new);
        l_tot = l_tot * a_old + ls * a_new;
        for (int i = 0; i < elems; ++i) {
            acc[i] = acc[i] * a_old + part_o[sidx * HD + lane + (i << 5)] * a_new;
        }
        m_tot = m_new;
    }

    float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    int64_t out_base = ((int64_t)row * Hq + hq) * HD;
    for (int i = 0; i < elems; ++i) {
        int d = lane + (i << 5);
        float v = acc[i] * inv_l;
        if (gate != nullptr) {
            float gv = __bfloat162float(gate[out_base + d]);
            v *= (1.0f / (1.0f + expf(-gv)));
        }
        out[out_base + d] = __float2bfloat16(v);
    }
}

__global__ void gqa_hip_sealkv_seal16_kernel(
    const __hip_bfloat16* __restrict__ k_in,
    const __hip_bfloat16* __restrict__ v_in,
    GqaSealKvSlotRocm slot,
    int first_sb_pos,
    int num_sb,
    int Hkv,
    int HD)
{
    int kh = blockIdx.x;
    int sb = blockIdx.y;
    int tid = threadIdx.x;
    if (kh >= Hkv || sb >= num_sb || tid >= HD) return;

    int pos0 = first_sb_pos + sb * 16;
    int half_hd = HD >> 1;

    __shared__ float red_k[256];
    __shared__ float red_v[256];
    __shared__ uint8_t pack_k[256];
    __shared__ uint8_t pack_v[256];

    float k16[16], v16[16];
    float sum_k = 0.0f, sum_v = 0.0f;
    for (int j = 0; j < 16; ++j) {
        int64_t in_off = ((int64_t)(sb * 16 + j) * Hkv + kh) * HD + tid;
        float kv = __bfloat162float(k_in[in_off]);
        float vv = __bfloat162float(v_in[in_off]);
        k16[j] = kv;
        v16[j] = vv;
        sum_k += kv;
        sum_v += vv;
    }

    float mu_k = sum_k * 0.0625f;
    float mu_v = sum_v * 0.0625f;
    red_k[tid] = fabsf(mu_k);
    red_v[tid] = fabsf(mu_v);
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s && tid + s < HD) {
            red_k[tid] = fmaxf(red_k[tid], red_k[tid + s]);
            red_v[tid] = fmaxf(red_v[tid], red_v[tid + s]);
        }
        __syncthreads();
    }
    uint16_t sc_mk_u = (red_k[0] > 1e-8f) ? gqa_hip_f32_to_f16u(red_k[0] / 7.0f) : 0u;
    uint16_t sc_mv_u = (red_v[0] > 1e-8f) ? gqa_hip_f32_to_f16u(red_v[0] / 7.0f) : 0u;
    float sc_mk = gqa_hip_f16u_to_f32(sc_mk_u);
    float sc_mv = gqa_hip_f16u_to_f32(sc_mv_u);
    int q_mk = gqa_hip_quant4(mu_k, sc_mk);
    int q_mv = gqa_hip_quant4(mu_v, sc_mv);
    float mu_hat_k = (float)(q_mk - 8) * sc_mk;
    float mu_hat_v = (float)(q_mv - 8) * sc_mv;

    pack_k[tid] = (uint8_t)q_mk;
    pack_v[tid] = (uint8_t)q_mv;
    __syncthreads();

    int64_t mu_idx = (int64_t)(pos0 >> 4) * Hkv + kh;
    if (tid == 0) {
        slot.k_mu_scale[mu_idx] = sc_mk_u;
        slot.v_mu_scale[mu_idx] = sc_mv_u;
    }
    if (tid < half_hd) {
        slot.k_mu[mu_idx * half_hd + tid] = (uint8_t)(pack_k[tid * 2] | (pack_k[tid * 2 + 1] << 4));
        slot.v_mu[mu_idx * half_hd + tid] = (uint8_t)(pack_v[tid * 2] | (pack_v[tid * 2 + 1] << 4));
    }
    __syncthreads();

    for (int j = 0; j < 16; ++j) {
        float ek = k16[j] - mu_hat_k;
        float ev = v16[j] - mu_hat_v;
        red_k[tid] = fabsf(ek);
        red_v[tid] = fabsf(ev);
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s && tid + s < HD) {
                red_k[tid] = fmaxf(red_k[tid], red_k[tid + s]);
                red_v[tid] = fmaxf(red_v[tid], red_v[tid + s]);
            }
            __syncthreads();
        }
        uint16_t sc_ek_u = (red_k[0] > 1e-8f) ? gqa_hip_f32_to_f16u(red_k[0] / 7.0f) : 0u;
        uint16_t sc_ev_u = (red_v[0] > 1e-8f) ? gqa_hip_f32_to_f16u(red_v[0] / 7.0f) : 0u;
        float sc_ek = gqa_hip_f16u_to_f32(sc_ek_u);
        float sc_ev = gqa_hip_f16u_to_f32(sc_ev_u);
        pack_k[tid] = (uint8_t)gqa_hip_quant4(ek, sc_ek);
        pack_v[tid] = (uint8_t)gqa_hip_quant4(ev, sc_ev);
        __syncthreads();

        int64_t tok_idx = (int64_t)(pos0 + j) * Hkv + kh;
        if (tid == 0) {
            slot.k_scale[tok_idx] = sc_ek_u;
            slot.v_scale[tok_idx] = sc_ev_u;
        }
        if (tid < half_hd) {
            slot.k_i4[tok_idx * half_hd + tid] = (uint8_t)(pack_k[tid * 2] | (pack_k[tid * 2 + 1] << 4));
            slot.v_i4[tok_idx * half_hd + tid] = (uint8_t)(pack_v[tid * 2] | (pack_v[tid * 2 + 1] << 4));
        }
        __syncthreads();
    }
}

__device__ __forceinline__ void gqa_hip_sealkv_write_one(
    const __hip_bfloat16* k_in,
    const __hip_bfloat16* v_in,
    const GqaSealKvSlotRocm& slot,
    int row,
    int kh,
    int pos,
    int Hkv,
    int HD,
    int lane,
    float* smem)
{
    int half_hd = HD >> 1;
    int pairs = half_hd >> 5;
    int64_t tok_idx = (int64_t)pos * Hkv + kh;
    int64_t mu_idx = (int64_t)(pos >> 4) * Hkv + kh;

    float mks = 0.0f, mvs = 0.0f;
    if ((pos & 15) == 0) {
        if (lane == 0) {
            slot.k_mu_scale[mu_idx] = 0u;
            slot.v_mu_scale[mu_idx] = 0u;
        }
        for (int i = 0; i < pairs; ++i) {
            int p_idx = lane + (i << 5);
            slot.k_mu[mu_idx * half_hd + p_idx] = 0x88u;
            slot.v_mu[mu_idx * half_hd + p_idx] = 0x88u;
        }
    } else {
        mks = gqa_hip_f16u_to_f32(slot.k_mu_scale[mu_idx]);
        mvs = gqa_hip_f16u_to_f32(slot.v_mu_scale[mu_idx]);
    }

    int64_t in_base = ((int64_t)row * Hkv + kh) * HD;
    float rk0[4], rk1[4], rv0[4], rv1[4];
    float kmax = 0.0f, vmax = 0.0f;
    for (int i = 0; i < pairs; ++i) {
        int p_idx = lane + (i << 5);
        int d0 = p_idx * 2;
        float k0 = __bfloat162float(k_in[in_base + d0]);
        float k1 = __bfloat162float(k_in[in_base + d0 + 1]);
        float v0 = __bfloat162float(v_in[in_base + d0]);
        float v1 = __bfloat162float(v_in[in_base + d0 + 1]);
        if (mks != 0.0f) {
            uint8_t mk = slot.k_mu[mu_idx * half_hd + p_idx];
            k0 -= (float)((int)(mk & 0xFu) - 8) * mks;
            k1 -= (float)((int)(mk >> 4) - 8) * mks;
        }
        if (mvs != 0.0f) {
            uint8_t mv = slot.v_mu[mu_idx * half_hd + p_idx];
            v0 -= (float)((int)(mv & 0xFu) - 8) * mvs;
            v1 -= (float)((int)(mv >> 4) - 8) * mvs;
        }
        rk0[i] = k0; rk1[i] = k1;
        rv0[i] = v0; rv1[i] = v1;
        kmax = fmaxf(kmax, fmaxf(fabsf(k0), fabsf(k1)));
        vmax = fmaxf(vmax, fmaxf(fabsf(v0), fabsf(v1)));
    }
    kmax = gqa_hip_block32_max(kmax, smem);
    vmax = gqa_hip_block32_max(vmax, smem);
    uint16_t ks_u = (kmax > 1e-8f) ? gqa_hip_f32_to_f16u(kmax / 7.0f) : 0u;
    uint16_t vs_u = (vmax > 1e-8f) ? gqa_hip_f32_to_f16u(vmax / 7.0f) : 0u;
    float ks = gqa_hip_f16u_to_f32(ks_u);
    float vs = gqa_hip_f16u_to_f32(vs_u);
    if (lane == 0) {
        slot.k_scale[tok_idx] = ks_u;
        slot.v_scale[tok_idx] = vs_u;
    }
    for (int i = 0; i < pairs; ++i) {
        int p_idx = lane + (i << 5);
        int qk0 = gqa_hip_quant4(rk0[i], ks);
        int qk1 = gqa_hip_quant4(rk1[i], ks);
        int qv0 = gqa_hip_quant4(rv0[i], vs);
        int qv1 = gqa_hip_quant4(rv1[i], vs);
        slot.k_i4[tok_idx * half_hd + p_idx] = (uint8_t)(qk0 | (qk1 << 4));
        slot.v_i4[tok_idx * half_hd + p_idx] = (uint8_t)(qv0 | (qv1 << 4));
    }
}

__global__ void gqa_hip_sealkv_write_tok_kernel(
    const __hip_bfloat16* __restrict__ k_in,
    const __hip_bfloat16* __restrict__ v_in,
    GqaSealKvSlotRocm slot,
    int T,
    int start_pos,
    const int32_t* __restrict__ d_pos,
    int Hkv,
    int HD)
{
    __shared__ float smem[32];
    int kh = blockIdx.x;
    int t = blockIdx.y;
    int lane = threadIdx.x;
    if (kh >= Hkv || t >= T) return;
    int pos = (d_pos ? *d_pos : start_pos) + t;
    gqa_hip_sealkv_write_one(k_in, v_in, slot, t, kh, pos, Hkv, HD, lane, smem);
}

__global__ void gqa_hip_sealkv_write_batch_kernel(
    const __hip_bfloat16* __restrict__ k_in,
    const __hip_bfloat16* __restrict__ v_in,
    const GqaSealKvSlotRocm* __restrict__ d_slots,
    const int32_t* __restrict__ d_positions,
    int B,
    int Hkv,
    int HD)
{
    __shared__ float smem[32];
    int kh = blockIdx.x;
    int b = blockIdx.y;
    int lane = threadIdx.x;
    if (kh >= Hkv || b >= B) return;
    gqa_hip_sealkv_write_one(k_in, v_in, d_slots[b], b, kh, d_positions[b], Hkv, HD, lane, smem);
}

__device__ __forceinline__ void gqa_hip_attn_sealkv_split_dev(
    const __hip_bfloat16* q,
    const GqaSealKvSlotRocm& slot,
    float* part_m,
    float* part_l,
    float* part_o,
    int row,
    int hq,
    int sp,
    int q_pos,
    int Hq,
    int Hkv,
    int HD,
    int n_splits,
    int lane,
    float* smem)
{
    int kh = hq / (Hq / Hkv);
    int half_hd = HD >> 1;
    int pairs = half_hd >> 5;
    int k_len = q_pos + 1;
    int chunk = (k_len + n_splits - 1) / n_splits;
    int ks = sp * chunk;
    int ke = min(k_len, ks + chunk);

    int64_t slot_idx = ((int64_t)row * Hq + hq) * n_splits + sp;
    if (ks >= ke) {
        if (lane == 0) {
            part_m[slot_idx] = -1e30f;
            part_l[slot_idx] = 0.0f;
        }
        for (int i = 0; i < pairs; ++i) {
            int d0 = (lane + (i << 5)) * 2;
            part_o[slot_idx * HD + d0] = 0.0f;
            part_o[slot_idx * HD + d0 + 1] = 0.0f;
        }
        return;
    }

    float q0[4], q1[4], a0[4], a1[4];
    int64_t q_base = ((int64_t)row * Hq + hq) * HD;
    for (int i = 0; i < pairs; ++i) {
        int d0 = (lane + (i << 5)) * 2;
        q0[i] = __bfloat162float(q[q_base + d0]);
        q1[i] = __bfloat162float(q[q_base + d0 + 1]);
        a0[i] = 0.0f;
        a1[i] = 0.0f;
    }

    float inv_sqrt_d = rsqrtf((float)HD);
    float m_val = -1e30f;
    float l_val = 0.0f;

    int cur_sb = -1;
    float mks = 0.0f, mvs = 0.0f;
    float mk0[4], mk1[4], mv0[4], mv1[4];

    for (int kp = ks; kp < ke; ++kp) {
        int sb = kp >> 4;
        if (sb != cur_sb) {
            cur_sb = sb;
            int64_t mu_idx = (int64_t)sb * Hkv + kh;
            mks = gqa_hip_f16u_to_f32(slot.k_mu_scale[mu_idx]);
            mvs = gqa_hip_f16u_to_f32(slot.v_mu_scale[mu_idx]);
            for (int i = 0; i < pairs; ++i) {
                int p_idx = lane + (i << 5);
                uint8_t mk = slot.k_mu[mu_idx * half_hd + p_idx];
                uint8_t mv = slot.v_mu[mu_idx * half_hd + p_idx];
                mk0[i] = (float)((int)(mk & 0xFu) - 8) * mks;
                mk1[i] = (float)((int)(mk >> 4) - 8) * mks;
                mv0[i] = (float)((int)(mv & 0xFu) - 8) * mvs;
                mv1[i] = (float)((int)(mv >> 4) - 8) * mvs;
            }
        }
        int64_t tok_idx = (int64_t)kp * Hkv + kh;
        float rks = gqa_hip_f16u_to_f32(slot.k_scale[tok_idx]);
        float rvs = gqa_hip_f16u_to_f32(slot.v_scale[tok_idx]);
        float dot = 0.0f;
        for (int i = 0; i < pairs; ++i) {
            int p_idx = lane + (i << 5);
            uint8_t pk = slot.k_i4[tok_idx * half_hd + p_idx];
            float kv0 = fmaf((float)((int)(pk & 0xFu) - 8), rks, mk0[i]);
            float kv1 = fmaf((float)((int)(pk >> 4) - 8), rks, mk1[i]);
            dot = fmaf(q0[i], kv0, fmaf(q1[i], kv1, dot));
        }
        dot = gqa_hip_block32_sum(dot, smem) * inv_sqrt_d;
        float m_new = fmaxf(m_val, dot);
        float alpha = (l_val > 0.0f) ? expf(m_val - m_new) : 0.0f;
        float pr = expf(dot - m_new);
        l_val = l_val * alpha + pr;
        for (int i = 0; i < pairs; ++i) {
            int p_idx = lane + (i << 5);
            uint8_t pv = slot.v_i4[tok_idx * half_hd + p_idx];
            float vv0 = fmaf((float)((int)(pv & 0xFu) - 8), rvs, mv0[i]);
            float vv1 = fmaf((float)((int)(pv >> 4) - 8), rvs, mv1[i]);
            a0[i] = fmaf(pr, vv0, a0[i] * alpha);
            a1[i] = fmaf(pr, vv1, a1[i] * alpha);
        }
        m_val = m_new;
    }

    if (lane == 0) {
        part_m[slot_idx] = m_val;
        part_l[slot_idx] = l_val;
    }
    for (int i = 0; i < pairs; ++i) {
        int d0 = (lane + (i << 5)) * 2;
        part_o[slot_idx * HD + d0] = a0[i];
        part_o[slot_idx * HD + d0 + 1] = a1[i];
    }
}

__global__ void gqa_hip_attn_sealkv_splitk_kernel(
    const __hip_bfloat16* __restrict__ q,
    GqaSealKvSlotRocm slot,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    int T,
    int start_pos,
    const int32_t* __restrict__ d_pos,
    int Hq,
    int Hkv,
    int HD,
    int n_splits)
{
    __shared__ float smem[32];
    int hq = blockIdx.x;
    int t = blockIdx.y;
    int sp = blockIdx.z;
    int lane = threadIdx.x;
    if (hq >= Hq || t >= T || sp >= n_splits) return;
    int q_pos = (d_pos ? *d_pos : start_pos) + t;
    gqa_hip_attn_sealkv_split_dev(q, slot, part_m, part_l, part_o, t, hq, sp, q_pos, Hq, Hkv, HD, n_splits, lane, smem);
}

__global__ void gqa_hip_attn_sealkv_batch_splitk_kernel(
    const __hip_bfloat16* __restrict__ q,
    const GqaSealKvSlotRocm* __restrict__ d_slots,
    const int32_t* __restrict__ d_positions,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    int B,
    int Hq,
    int Hkv,
    int HD,
    int n_splits)
{
    __shared__ float smem[32];
    int hq = blockIdx.x;
    int b = blockIdx.y;
    int sp = blockIdx.z;
    int lane = threadIdx.x;
    if (hq >= Hq || b >= B || sp >= n_splits) return;
    gqa_hip_attn_sealkv_split_dev(q, d_slots[b], part_m, part_l, part_o, b, hq, sp, d_positions[b], Hq, Hkv, HD, n_splits, lane, smem);
}

static int gqa_hip_choose_splits(int rows, int start_pos, bool has_dpos, int max_splits) {
    if (max_splits <= 1 || rows >= 32) return 1;
    if (has_dpos) return std::min(max_splits, (rows <= 4) ? 16 : 8);
    int k_len = start_pos + rows;
    if (k_len < 256) return 1;
    int s = (k_len + 511) / 512;
    return std::max(1, std::min(max_splits, s));
}

static int gqa_hip_effective_max_splits(const GqaKvAttnScratchRocm& scratch, int rows, int Hq, int HD) {
    if (!scratch.part_m || scratch.max_hq < Hq || scratch.max_hd < HD || rows <= 0) return 1;
    int64_t cap = (int64_t)scratch.max_rows * (int64_t)std::max(1, scratch.max_splits);
    int64_t per_row = cap / (int64_t)rows;
    if (per_row <= 1) return 1;
    return (int)std::min<int64_t>(per_row, (int64_t)std::max(1, scratch.max_splits));
}

}

void launch_gqa_kv_fp8_write_rocm(
    const __hip_bfloat16* k_in,
    const __hip_bfloat16* v_in,
    const GqaFp8KvSlotRocm& slot,
    int T,
    int start_pos,
    const int32_t* d_pos,
    int Hkv,
    int HD,
    hipStream_t stream)
{
    if (T <= 0 || Hkv <= 0) return;
    hipLaunchKernelGGL(gqa_hip_fp8_write_kernel, dim3(Hkv, T), dim3(32), 0, stream,
                       k_in, v_in, slot, T, start_pos, d_pos, Hkv, HD);
}

void launch_gqa_kv_fp8_write_batch_rocm(
    const __hip_bfloat16* k_in,
    const __hip_bfloat16* v_in,
    const GqaFp8KvSlotRocm* d_slots,
    const int32_t* d_positions,
    int B,
    int Hkv,
    int HD,
    hipStream_t stream)
{
    if (B <= 0 || Hkv <= 0) return;
    hipLaunchKernelGGL(gqa_hip_fp8_write_batch_kernel, dim3(Hkv, B), dim3(32), 0, stream,
                       k_in, v_in, d_slots, d_positions, B, Hkv, HD);
}

void launch_gqa_attn_fp8_rocm(
    const __hip_bfloat16* q,
    const __hip_bfloat16* gate,
    const GqaFp8KvSlotRocm& slot,
    __hip_bfloat16* out,
    const GqaKvAttnScratchRocm& scratch,
    int T,
    int start_pos,
    const int32_t* d_pos,
    int Hq,
    int Hkv,
    int HD,
    hipStream_t stream)
{
    if (T <= 0 || Hq <= 0 || Hkv <= 0) return;
    int max_sp = gqa_hip_effective_max_splits(scratch, T, Hq, HD);
    int n_splits = gqa_hip_choose_splits(T, start_pos, d_pos != nullptr, max_sp);
    hipLaunchKernelGGL(gqa_hip_attn_fp8_splitk_kernel, dim3(Hq, T, n_splits), dim3(32), 0, stream,
                       q, slot, scratch.part_m, scratch.part_l, scratch.part_o, T, start_pos, d_pos, Hq, Hkv, HD, n_splits);
    hipLaunchKernelGGL(gqa_hip_attn_splitk_reduce_kernel, dim3(Hq, T), dim3(32), 0, stream,
                       gate, scratch.part_m, scratch.part_l, scratch.part_o, out, T, Hq, HD, n_splits);
}

void launch_gqa_attn_fp8_batch_rocm(
    const __hip_bfloat16* q,
    const __hip_bfloat16* gate,
    const GqaFp8KvSlotRocm* d_slots,
    const int32_t* d_positions,
    __hip_bfloat16* out,
    const GqaKvAttnScratchRocm& scratch,
    int B,
    int Hq,
    int Hkv,
    int HD,
    hipStream_t stream)
{
    if (B <= 0 || Hq <= 0 || Hkv <= 0) return;
    int max_sp = gqa_hip_effective_max_splits(scratch, B, Hq, HD);
    int n_splits = std::min(max_sp, (B <= 4) ? 16 : 8);
    hipLaunchKernelGGL(gqa_hip_attn_fp8_batch_splitk_kernel, dim3(Hq, B, n_splits), dim3(32), 0, stream,
                       q, d_slots, d_positions, scratch.part_m, scratch.part_l, scratch.part_o, B, Hq, Hkv, HD, n_splits);
    hipLaunchKernelGGL(gqa_hip_attn_splitk_reduce_kernel, dim3(Hq, B), dim3(32), 0, stream,
                       gate, scratch.part_m, scratch.part_l, scratch.part_o, out, B, Hq, HD, n_splits);
}

void launch_gqa_kv_sealkv_write_rocm(
    const __hip_bfloat16* k_in,
    const __hip_bfloat16* v_in,
    const GqaSealKvSlotRocm& slot,
    int T,
    int start_pos,
    const int32_t* d_pos,
    int Hkv,
    int HD,
    hipStream_t stream)
{
    if (T <= 0 || Hkv <= 0) return;
    if (d_pos != nullptr || T < 16) {
        hipLaunchKernelGGL(gqa_hip_sealkv_write_tok_kernel, dim3(Hkv, T), dim3(32), 0, stream,
                           k_in, v_in, slot, T, start_pos, d_pos, Hkv, HD);
        return;
    }
    int first_sb_pos = (start_pos + 15) & ~15;
    int end_pos = start_pos + T;
    int num_sb = (end_pos > first_sb_pos) ? ((end_pos - first_sb_pos) >> 4) : 0;
    if (num_sb <= 0) {
        hipLaunchKernelGGL(gqa_hip_sealkv_write_tok_kernel, dim3(Hkv, T), dim3(32), 0, stream,
                           k_in, v_in, slot, T, start_pos, nullptr, Hkv, HD);
        return;
    }
    int lead_T = first_sb_pos - start_pos;
    if (lead_T > 0) {
        hipLaunchKernelGGL(gqa_hip_sealkv_write_tok_kernel, dim3(Hkv, lead_T), dim3(32), 0, stream,
                           k_in, v_in, slot, lead_T, start_pos, nullptr, Hkv, HD);
    }
    size_t sb_off = (size_t)lead_T * Hkv * HD;
    hipLaunchKernelGGL(gqa_hip_sealkv_seal16_kernel, dim3(Hkv, num_sb), dim3(HD), 0, stream,
                       k_in + sb_off, v_in + sb_off, slot, first_sb_pos, num_sb, Hkv, HD);
    int tail_start = first_sb_pos + num_sb * 16;
    int tail_T = end_pos - tail_start;
    if (tail_T > 0) {
        size_t tail_off = (size_t)(tail_start - start_pos) * Hkv * HD;
        hipLaunchKernelGGL(gqa_hip_sealkv_write_tok_kernel, dim3(Hkv, tail_T), dim3(32), 0, stream,
                           k_in + tail_off, v_in + tail_off, slot, tail_T, tail_start, nullptr, Hkv, HD);
    }
}

void launch_gqa_kv_sealkv_write_batch_rocm(
    const __hip_bfloat16* k_in,
    const __hip_bfloat16* v_in,
    const GqaSealKvSlotRocm* d_slots,
    const int32_t* d_positions,
    int B,
    int Hkv,
    int HD,
    hipStream_t stream)
{
    if (B <= 0 || Hkv <= 0) return;
    hipLaunchKernelGGL(gqa_hip_sealkv_write_batch_kernel, dim3(Hkv, B), dim3(32), 0, stream,
                       k_in, v_in, d_slots, d_positions, B, Hkv, HD);
}

void launch_gqa_attn_sealkv_rocm(
    const __hip_bfloat16* q,
    const __hip_bfloat16* gate,
    const GqaSealKvSlotRocm& slot,
    __hip_bfloat16* out,
    const GqaKvAttnScratchRocm& scratch,
    int T,
    int start_pos,
    const int32_t* d_pos,
    int Hq,
    int Hkv,
    int HD,
    hipStream_t stream)
{
    if (T <= 0 || Hq <= 0 || Hkv <= 0) return;
    int max_sp = gqa_hip_effective_max_splits(scratch, T, Hq, HD);
    int n_splits = gqa_hip_choose_splits(T, start_pos, d_pos != nullptr, max_sp);
    hipLaunchKernelGGL(gqa_hip_attn_sealkv_splitk_kernel, dim3(Hq, T, n_splits), dim3(32), 0, stream,
                       q, slot, scratch.part_m, scratch.part_l, scratch.part_o, T, start_pos, d_pos, Hq, Hkv, HD, n_splits);
    hipLaunchKernelGGL(gqa_hip_attn_splitk_reduce_kernel, dim3(Hq, T), dim3(32), 0, stream,
                       gate, scratch.part_m, scratch.part_l, scratch.part_o, out, T, Hq, HD, n_splits);
}

void launch_gqa_attn_sealkv_batch_rocm(
    const __hip_bfloat16* q,
    const __hip_bfloat16* gate,
    const GqaSealKvSlotRocm* d_slots,
    const int32_t* d_positions,
    __hip_bfloat16* out,
    const GqaKvAttnScratchRocm& scratch,
    int B,
    int Hq,
    int Hkv,
    int HD,
    hipStream_t stream)
{
    if (B <= 0 || Hq <= 0 || Hkv <= 0) return;
    int max_sp = gqa_hip_effective_max_splits(scratch, B, Hq, HD);
    int n_splits = std::min(max_sp, (B <= 4) ? 16 : 8);
    hipLaunchKernelGGL(gqa_hip_attn_sealkv_batch_splitk_kernel, dim3(Hq, B, n_splits), dim3(32), 0, stream,
                       q, d_slots, d_positions, scratch.part_m, scratch.part_l, scratch.part_o, B, Hq, Hkv, HD, n_splits);
    hipLaunchKernelGGL(gqa_hip_attn_splitk_reduce_kernel, dim3(Hq, B), dim3(32), 0, stream,
                       gate, scratch.part_m, scratch.part_l, scratch.part_o, out, B, Hq, HD, n_splits);
}

}
