#include "cuda/gqa_kv_quant.cuh"
#include <cuda_fp8.h>
#include <algorithm>
#include <cmath>

namespace ink {
namespace {

__device__ __forceinline__ float gqa_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float gqa_warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

__device__ __forceinline__ uint8_t gqa_f32_to_fp8(float x) {
    return static_cast<uint8_t>(__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3));
}

__device__ __forceinline__ float gqa_fp8_to_f32(uint8_t raw) {
    __half_raw hr = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(raw), __NV_E4M3);
    return __half2float(__half(hr));
}

__device__ __forceinline__ int gqa_quant4(float val, float sc) {
    if (sc <= 0.0f) return 8;
    int q = __float2int_rn(val / sc) + 8;
    return max(0, min(15, q));
}

__device__ __forceinline__ void gqa_fp8_write_one_dev(
    const __nv_bfloat16* k_in,
    const __nv_bfloat16* v_in,
    const GqaFp8KvSlot& slot,
    int row,
    int kh,
    int pos,
    int Hkv,
    int HD,
    int lane)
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
    kmax = gqa_warp_max(kmax);
    vmax = gqa_warp_max(vmax);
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
        slot.k_fp8[dst_base + d] = gqa_f32_to_fp8(kv[i] * kinv);
        slot.v_fp8[dst_base + d] = gqa_f32_to_fp8(vv[i] * vinv);
    }
}

__global__ void gqa_kv_fp8_write_kernel(
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    GqaFp8KvSlot slot,
    int T,
    int start_pos,
    const int32_t* __restrict__ d_pos,
    int Hkv,
    int HD)
{
    int kh = blockIdx.x;
    int t = blockIdx.y;
    int lane = threadIdx.x;
    if (kh >= Hkv || t >= T) return;
    int pos = (d_pos ? *d_pos : start_pos) + t;
    gqa_fp8_write_one_dev(k_in, v_in, slot, t, kh, pos, Hkv, HD, lane);
}

__global__ void gqa_kv_fp8_write_batch_kernel(
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    const GqaFp8KvSlot* __restrict__ d_slots,
    const int32_t* __restrict__ d_positions,
    int B,
    int Hkv,
    int HD)
{
    int kh = blockIdx.x;
    int b = blockIdx.y;
    int lane = threadIdx.x;
    if (kh >= Hkv || b >= B) return;
    gqa_fp8_write_one_dev(k_in, v_in, d_slots[b], b, kh, d_positions[b], Hkv, HD, lane);
}

__device__ __forceinline__ void gqa_attn_fp8_split_dev(
    const __nv_bfloat16* q,
    const GqaFp8KvSlot& slot,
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
    int lane)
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
            dot = fmaf(qv[i], gqa_fp8_to_f32(slot.k_fp8[kv_base + d]), dot);
        }
        dot = gqa_warp_sum(dot) * ksc * inv_sqrt_d;
        float m_new = fmaxf(m_val, dot);
        float alpha = (l_val > 0.0f) ? expf(m_val - m_new) : 0.0f;
        float pr = expf(dot - m_new);
        float prv = pr * vsc;
        l_val = l_val * alpha + pr;
        for (int i = 0; i < elems; ++i) {
            int d = lane + (i << 5);
            acc[i] = fmaf(prv, gqa_fp8_to_f32(slot.v_fp8[kv_base + d]), acc[i] * alpha);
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

__global__ void gqa_attn_fp8_splitk_kernel(
    const __nv_bfloat16* __restrict__ q,
    GqaFp8KvSlot slot,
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
    int hq = blockIdx.x;
    int t = blockIdx.y;
    int sp = blockIdx.z;
    int lane = threadIdx.x;
    if (hq >= Hq || t >= T || sp >= n_splits) return;
    int q_pos = (d_pos ? *d_pos : start_pos) + t;
    gqa_attn_fp8_split_dev(q, slot, part_m, part_l, part_o, t, hq, sp, q_pos, Hq, Hkv, HD, n_splits, lane);
}

__global__ void gqa_attn_fp8_batch_splitk_kernel(
    const __nv_bfloat16* __restrict__ q,
    const GqaFp8KvSlot* __restrict__ d_slots,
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
    int hq = blockIdx.x;
    int b = blockIdx.y;
    int sp = blockIdx.z;
    int lane = threadIdx.x;
    if (hq >= Hq || b >= B || sp >= n_splits) return;
    gqa_attn_fp8_split_dev(q, d_slots[b], part_m, part_l, part_o, b, hq, sp, d_positions[b], Hq, Hkv, HD, n_splits, lane);
}

__global__ void gqa_attn_splitk_reduce_kernel(
    const __nv_bfloat16* __restrict__ gate,
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    const float* __restrict__ part_o,
    __nv_bfloat16* __restrict__ out,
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

__global__ void gqa_kv_sealkv_seal16_kernel(
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    GqaSealKvSlot slot,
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
    int wid = tid >> 5;
    int lane = tid & 31;
    int nwarps = HD >> 5;

    __shared__ float red_k[8];
    __shared__ float red_v[8];
    __shared__ uint8_t pack_k[256];
    __shared__ uint8_t pack_v[256];

    float k16[16], v16[16];
    float sum_k = 0.0f, sum_v = 0.0f;
    #pragma unroll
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
    float mk_p = gqa_warp_max(fabsf(mu_k));
    float mv_p = gqa_warp_max(fabsf(mu_v));
    if (lane == 0) {
        red_k[wid] = mk_p;
        red_v[wid] = mv_p;
    }
    __syncthreads();
    float amax_mk = 0.0f, amax_mv = 0.0f;
    for (int w = 0; w < nwarps; ++w) {
        amax_mk = fmaxf(amax_mk, red_k[w]);
        amax_mv = fmaxf(amax_mv, red_v[w]);
    }
    __half sc_mk_h = (amax_mk > 1e-8f) ? __float2half(amax_mk / 7.0f) : __float2half(0.0f);
    __half sc_mv_h = (amax_mv > 1e-8f) ? __float2half(amax_mv / 7.0f) : __float2half(0.0f);
    float sc_mk = __half2float(sc_mk_h);
    float sc_mv = __half2float(sc_mv_h);
    int q_mk = gqa_quant4(mu_k, sc_mk);
    int q_mv = gqa_quant4(mu_v, sc_mv);
    float mu_hat_k = (float)(q_mk - 8) * sc_mk;
    float mu_hat_v = (float)(q_mv - 8) * sc_mv;

    pack_k[tid] = (uint8_t)q_mk;
    pack_v[tid] = (uint8_t)q_mv;
    __syncthreads();

    int64_t mu_idx = (int64_t)(pos0 >> 4) * Hkv + kh;
    if (tid == 0) {
        slot.k_mu_scale[mu_idx] = sc_mk_h;
        slot.v_mu_scale[mu_idx] = sc_mv_h;
    }
    if (tid < half_hd) {
        slot.k_mu[mu_idx * half_hd + tid] = (uint8_t)(pack_k[tid * 2] | (pack_k[tid * 2 + 1] << 4));
        slot.v_mu[mu_idx * half_hd + tid] = (uint8_t)(pack_v[tid * 2] | (pack_v[tid * 2 + 1] << 4));
    }
    __syncthreads();

    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        float ek = k16[j] - mu_hat_k;
        float ev = v16[j] - mu_hat_v;
        float ek_p = gqa_warp_max(fabsf(ek));
        float ev_p = gqa_warp_max(fabsf(ev));
        if (lane == 0) {
            red_k[wid] = ek_p;
            red_v[wid] = ev_p;
        }
        __syncthreads();
        float amax_ek = 0.0f, amax_ev = 0.0f;
        for (int w = 0; w < nwarps; ++w) {
            amax_ek = fmaxf(amax_ek, red_k[w]);
            amax_ev = fmaxf(amax_ev, red_v[w]);
        }
        __half sc_ek_h = (amax_ek > 1e-8f) ? __float2half(amax_ek / 7.0f) : __float2half(0.0f);
        __half sc_ev_h = (amax_ev > 1e-8f) ? __float2half(amax_ev / 7.0f) : __float2half(0.0f);
        float sc_ek = __half2float(sc_ek_h);
        float sc_ev = __half2float(sc_ev_h);
        pack_k[tid] = (uint8_t)gqa_quant4(ek, sc_ek);
        pack_v[tid] = (uint8_t)gqa_quant4(ev, sc_ev);
        __syncthreads();

        int64_t tok_idx = (int64_t)(pos0 + j) * Hkv + kh;
        if (tid == 0) {
            slot.k_scale[tok_idx] = sc_ek_h;
            slot.v_scale[tok_idx] = sc_ev_h;
        }
        if (tid < half_hd) {
            slot.k_i4[tok_idx * half_hd + tid] = (uint8_t)(pack_k[tid * 2] | (pack_k[tid * 2 + 1] << 4));
            slot.v_i4[tok_idx * half_hd + tid] = (uint8_t)(pack_v[tid * 2] | (pack_v[tid * 2 + 1] << 4));
        }
        __syncthreads();
    }
}

__device__ __forceinline__ void gqa_sealkv_write_one_dev(
    const __nv_bfloat16* k_in,
    const __nv_bfloat16* v_in,
    const GqaSealKvSlot& slot,
    int row,
    int kh,
    int pos,
    int Hkv,
    int HD,
    int lane)
{
    int half_hd = HD >> 1;
    int pairs = half_hd >> 5;
    int64_t tok_idx = (int64_t)pos * Hkv + kh;
    int64_t mu_idx = (int64_t)(pos >> 4) * Hkv + kh;

    float mks = 0.0f, mvs = 0.0f;
    if ((pos & 15) == 0) {
        if (lane == 0) {
            slot.k_mu_scale[mu_idx] = __float2half(0.0f);
            slot.v_mu_scale[mu_idx] = __float2half(0.0f);
        }
        for (int i = 0; i < pairs; ++i) {
            int p_idx = lane + (i << 5);
            slot.k_mu[mu_idx * half_hd + p_idx] = 0x88u;
            slot.v_mu[mu_idx * half_hd + p_idx] = 0x88u;
        }
    } else {
        mks = __half2float(slot.k_mu_scale[mu_idx]);
        mvs = __half2float(slot.v_mu_scale[mu_idx]);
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
    kmax = gqa_warp_max(kmax);
    vmax = gqa_warp_max(vmax);
    __half ks_h = (kmax > 1e-8f) ? __float2half(kmax / 7.0f) : __float2half(0.0f);
    __half vs_h = (vmax > 1e-8f) ? __float2half(vmax / 7.0f) : __float2half(0.0f);
    float ks = __half2float(ks_h);
    float vs = __half2float(vs_h);
    if (lane == 0) {
        slot.k_scale[tok_idx] = ks_h;
        slot.v_scale[tok_idx] = vs_h;
    }
    for (int i = 0; i < pairs; ++i) {
        int p_idx = lane + (i << 5);
        int qk0 = gqa_quant4(rk0[i], ks);
        int qk1 = gqa_quant4(rk1[i], ks);
        int qv0 = gqa_quant4(rv0[i], vs);
        int qv1 = gqa_quant4(rv1[i], vs);
        slot.k_i4[tok_idx * half_hd + p_idx] = (uint8_t)(qk0 | (qk1 << 4));
        slot.v_i4[tok_idx * half_hd + p_idx] = (uint8_t)(qv0 | (qv1 << 4));
    }
}

__global__ void gqa_kv_sealkv_write_tok_kernel(
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    GqaSealKvSlot slot,
    int T,
    int start_pos,
    const int32_t* __restrict__ d_pos,
    int Hkv,
    int HD)
{
    int kh = blockIdx.x;
    int t = blockIdx.y;
    int lane = threadIdx.x;
    if (kh >= Hkv || t >= T) return;
    int pos = (d_pos ? *d_pos : start_pos) + t;
    gqa_sealkv_write_one_dev(k_in, v_in, slot, t, kh, pos, Hkv, HD, lane);
}

__global__ void gqa_kv_sealkv_write_batch_kernel(
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    const GqaSealKvSlot* __restrict__ d_slots,
    const int32_t* __restrict__ d_positions,
    int B,
    int Hkv,
    int HD)
{
    int kh = blockIdx.x;
    int b = blockIdx.y;
    int lane = threadIdx.x;
    if (kh >= Hkv || b >= B) return;
    gqa_sealkv_write_one_dev(k_in, v_in, d_slots[b], b, kh, d_positions[b], Hkv, HD, lane);
}

__device__ __forceinline__ void gqa_attn_sealkv_split_dev(
    const __nv_bfloat16* q,
    const GqaSealKvSlot& slot,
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
    int lane)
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
            mks = __half2float(slot.k_mu_scale[mu_idx]);
            mvs = __half2float(slot.v_mu_scale[mu_idx]);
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
        float rks = __half2float(slot.k_scale[tok_idx]);
        float rvs = __half2float(slot.v_scale[tok_idx]);
        float dot = 0.0f;
        for (int i = 0; i < pairs; ++i) {
            int p_idx = lane + (i << 5);
            uint8_t pk = slot.k_i4[tok_idx * half_hd + p_idx];
            float kv0 = fmaf((float)((int)(pk & 0xFu) - 8), rks, mk0[i]);
            float kv1 = fmaf((float)((int)(pk >> 4) - 8), rks, mk1[i]);
            dot = fmaf(q0[i], kv0, fmaf(q1[i], kv1, dot));
        }
        dot = gqa_warp_sum(dot) * inv_sqrt_d;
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

__global__ void gqa_attn_sealkv_splitk_kernel(
    const __nv_bfloat16* __restrict__ q,
    GqaSealKvSlot slot,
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
    int hq = blockIdx.x;
    int t = blockIdx.y;
    int sp = blockIdx.z;
    int lane = threadIdx.x;
    if (hq >= Hq || t >= T || sp >= n_splits) return;
    int q_pos = (d_pos ? *d_pos : start_pos) + t;
    gqa_attn_sealkv_split_dev(q, slot, part_m, part_l, part_o, t, hq, sp, q_pos, Hq, Hkv, HD, n_splits, lane);
}

__global__ void gqa_attn_sealkv_batch_splitk_kernel(
    const __nv_bfloat16* __restrict__ q,
    const GqaSealKvSlot* __restrict__ d_slots,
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
    int hq = blockIdx.x;
    int b = blockIdx.y;
    int sp = blockIdx.z;
    int lane = threadIdx.x;
    if (hq >= Hq || b >= B || sp >= n_splits) return;
    gqa_attn_sealkv_split_dev(q, d_slots[b], part_m, part_l, part_o, b, hq, sp, d_positions[b], Hq, Hkv, HD, n_splits, lane);
}

static int gqa_choose_splits(int rows, int start_pos, bool has_dpos, int max_splits) {
    if (max_splits <= 1 || rows >= 32) return 1;
    if (has_dpos) return std::min(max_splits, (rows <= 4) ? 16 : 8);
    int k_len = start_pos + rows;
    if (k_len < 256) return 1;
    int s = (k_len + 511) / 512;
    return std::max(1, std::min(max_splits, s));
}

static int gqa_effective_max_splits(const GqaKvAttnScratch& scratch, int rows, int Hq, int HD) {
    if (!scratch.part_m || scratch.max_hq < Hq || scratch.max_hd < HD || rows <= 0) return 1;
    int64_t cap = (int64_t)scratch.max_rows * (int64_t)std::max(1, scratch.max_splits);
    int64_t per_row = cap / (int64_t)rows;
    if (per_row <= 1) return 1;
    return (int)std::min<int64_t>(per_row, (int64_t)std::max(1, scratch.max_splits));
}

}

void launch_gqa_kv_fp8_write(
    const __nv_bfloat16* k_in,
    const __nv_bfloat16* v_in,
    const GqaFp8KvSlot& slot,
    int T,
    int start_pos,
    const int32_t* d_pos,
    int Hkv,
    int HD,
    cudaStream_t stream)
{
    if (T <= 0 || Hkv <= 0) return;
    gqa_kv_fp8_write_kernel<<<dim3(Hkv, T), 32, 0, stream>>>(k_in, v_in, slot, T, start_pos, d_pos, Hkv, HD);
}

void launch_gqa_kv_fp8_write_batch(
    const __nv_bfloat16* k_in,
    const __nv_bfloat16* v_in,
    const GqaFp8KvSlot* d_slots,
    const int32_t* d_positions,
    int B,
    int Hkv,
    int HD,
    cudaStream_t stream)
{
    if (B <= 0 || Hkv <= 0) return;
    gqa_kv_fp8_write_batch_kernel<<<dim3(Hkv, B), 32, 0, stream>>>(k_in, v_in, d_slots, d_positions, B, Hkv, HD);
}

void launch_gqa_attn_fp8(
    const __nv_bfloat16* q,
    const __nv_bfloat16* gate,
    const GqaFp8KvSlot& slot,
    __nv_bfloat16* out,
    const GqaKvAttnScratch& scratch,
    int T,
    int start_pos,
    const int32_t* d_pos,
    int Hq,
    int Hkv,
    int HD,
    cudaStream_t stream)
{
    if (T <= 0 || Hq <= 0 || Hkv <= 0) return;
    int max_sp = gqa_effective_max_splits(scratch, T, Hq, HD);
    int n_splits = gqa_choose_splits(T, start_pos, d_pos != nullptr, max_sp);
    gqa_attn_fp8_splitk_kernel<<<dim3(Hq, T, n_splits), 32, 0, stream>>>(
        q, slot, scratch.part_m, scratch.part_l, scratch.part_o, T, start_pos, d_pos, Hq, Hkv, HD, n_splits);
    gqa_attn_splitk_reduce_kernel<<<dim3(Hq, T), 32, 0, stream>>>(
        gate, scratch.part_m, scratch.part_l, scratch.part_o, out, T, Hq, HD, n_splits);
}

void launch_gqa_attn_fp8_batch(
    const __nv_bfloat16* q,
    const __nv_bfloat16* gate,
    const GqaFp8KvSlot* d_slots,
    const int32_t* d_positions,
    __nv_bfloat16* out,
    const GqaKvAttnScratch& scratch,
    int B,
    int Hq,
    int Hkv,
    int HD,
    cudaStream_t stream)
{
    if (B <= 0 || Hq <= 0 || Hkv <= 0) return;
    int max_sp = gqa_effective_max_splits(scratch, B, Hq, HD);
    int n_splits = std::min(max_sp, (B <= 4) ? 16 : 8);
    gqa_attn_fp8_batch_splitk_kernel<<<dim3(Hq, B, n_splits), 32, 0, stream>>>(
        q, d_slots, d_positions, scratch.part_m, scratch.part_l, scratch.part_o, B, Hq, Hkv, HD, n_splits);
    gqa_attn_splitk_reduce_kernel<<<dim3(Hq, B), 32, 0, stream>>>(
        gate, scratch.part_m, scratch.part_l, scratch.part_o, out, B, Hq, HD, n_splits);
}

void launch_gqa_kv_sealkv_write(
    const __nv_bfloat16* k_in,
    const __nv_bfloat16* v_in,
    const GqaSealKvSlot& slot,
    int T,
    int start_pos,
    const int32_t* d_pos,
    int Hkv,
    int HD,
    cudaStream_t stream)
{
    if (T <= 0 || Hkv <= 0) return;
    if (d_pos != nullptr || T < 16) {
        gqa_kv_sealkv_write_tok_kernel<<<dim3(Hkv, T), 32, 0, stream>>>(k_in, v_in, slot, T, start_pos, d_pos, Hkv, HD);
        return;
    }
    int first_sb_pos = (start_pos + 15) & ~15;
    int end_pos = start_pos + T;
    int num_sb = (end_pos > first_sb_pos) ? ((end_pos - first_sb_pos) >> 4) : 0;
    if (num_sb <= 0) {
        gqa_kv_sealkv_write_tok_kernel<<<dim3(Hkv, T), 32, 0, stream>>>(k_in, v_in, slot, T, start_pos, nullptr, Hkv, HD);
        return;
    }
    int lead_T = first_sb_pos - start_pos;
    if (lead_T > 0) {
        gqa_kv_sealkv_write_tok_kernel<<<dim3(Hkv, lead_T), 32, 0, stream>>>(
            k_in, v_in, slot, lead_T, start_pos, nullptr, Hkv, HD);
    }
    size_t sb_off = (size_t)lead_T * Hkv * HD;
    gqa_kv_sealkv_seal16_kernel<<<dim3(Hkv, num_sb), HD, 0, stream>>>(
        k_in + sb_off, v_in + sb_off, slot, first_sb_pos, num_sb, Hkv, HD);
    int tail_start = first_sb_pos + num_sb * 16;
    int tail_T = end_pos - tail_start;
    if (tail_T > 0) {
        size_t tail_off = (size_t)(tail_start - start_pos) * Hkv * HD;
        gqa_kv_sealkv_write_tok_kernel<<<dim3(Hkv, tail_T), 32, 0, stream>>>(
            k_in + tail_off, v_in + tail_off, slot, tail_T, tail_start, nullptr, Hkv, HD);
    }
}

void launch_gqa_kv_sealkv_write_batch(
    const __nv_bfloat16* k_in,
    const __nv_bfloat16* v_in,
    const GqaSealKvSlot* d_slots,
    const int32_t* d_positions,
    int B,
    int Hkv,
    int HD,
    cudaStream_t stream)
{
    if (B <= 0 || Hkv <= 0) return;
    gqa_kv_sealkv_write_batch_kernel<<<dim3(Hkv, B), 32, 0, stream>>>(k_in, v_in, d_slots, d_positions, B, Hkv, HD);
}

void launch_gqa_attn_sealkv(
    const __nv_bfloat16* q,
    const __nv_bfloat16* gate,
    const GqaSealKvSlot& slot,
    __nv_bfloat16* out,
    const GqaKvAttnScratch& scratch,
    int T,
    int start_pos,
    const int32_t* d_pos,
    int Hq,
    int Hkv,
    int HD,
    cudaStream_t stream)
{
    if (T <= 0 || Hq <= 0 || Hkv <= 0) return;
    int max_sp = gqa_effective_max_splits(scratch, T, Hq, HD);
    int n_splits = gqa_choose_splits(T, start_pos, d_pos != nullptr, max_sp);
    gqa_attn_sealkv_splitk_kernel<<<dim3(Hq, T, n_splits), 32, 0, stream>>>(
        q, slot, scratch.part_m, scratch.part_l, scratch.part_o, T, start_pos, d_pos, Hq, Hkv, HD, n_splits);
    gqa_attn_splitk_reduce_kernel<<<dim3(Hq, T), 32, 0, stream>>>(
        gate, scratch.part_m, scratch.part_l, scratch.part_o, out, T, Hq, HD, n_splits);
}

void launch_gqa_attn_sealkv_batch(
    const __nv_bfloat16* q,
    const __nv_bfloat16* gate,
    const GqaSealKvSlot* d_slots,
    const int32_t* d_positions,
    __nv_bfloat16* out,
    const GqaKvAttnScratch& scratch,
    int B,
    int Hq,
    int Hkv,
    int HD,
    cudaStream_t stream)
{
    if (B <= 0 || Hq <= 0 || Hkv <= 0) return;
    int max_sp = gqa_effective_max_splits(scratch, B, Hq, HD);
    int n_splits = std::min(max_sp, (B <= 4) ? 16 : 8);
    gqa_attn_sealkv_batch_splitk_kernel<<<dim3(Hq, B, n_splits), 32, 0, stream>>>(
        q, d_slots, d_positions, scratch.part_m, scratch.part_l, scratch.part_o, B, Hq, Hkv, HD, n_splits);
    gqa_attn_splitk_reduce_kernel<<<dim3(Hq, B), 32, 0, stream>>>(
        gate, scratch.part_m, scratch.part_l, scratch.part_o, out, B, Hq, HD, n_splits);
}

}
