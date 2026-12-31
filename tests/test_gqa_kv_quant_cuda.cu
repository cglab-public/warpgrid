#include "gqa_kv_quant.hpp"
#include "cuda/gqa_kv_quant.cuh"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define CHECK_CUDA(x) do { \
    cudaError_t err = (x); \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        return 1; \
    } \
} while (0)

static float cosine_sim_bf16(const std::vector<__nv_bfloat16>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < b.size(); ++i) {
        double av = (double)__bfloat162float(a[i]);
        double bv = (double)b[i];
        dot += av * bv;
        na += av * av;
        nb += bv * bv;
    }
    if (na <= 0.0 || nb <= 0.0) return 0.0f;
    return (float)(dot / (std::sqrt(na) * std::sqrt(nb)));
}

int main() {
    std::mt19937 rng(2026);
    std::normal_distribution<float> nd(0.0f, 0.6f);
    const int Hq = 32, Hkv = 2, HD = 128, kv_cap = 64, n_slots = 4;
    const int prefill_T = 37, verify_T = 6;
    const int total_T = prefill_T + 1 + verify_T;
    const int num_sb = (int)ink::gqa_kv_subblocks(kv_cap);
    const int max_splits = 8;

    std::vector<float> bias((size_t)Hkv * HD);
    for (float& x : bias) x = nd(rng) * 2.5f;
    std::vector<float> q_f((size_t)total_T * Hq * HD), k_f((size_t)total_T * Hkv * HD);
    std::vector<float> v_f((size_t)total_T * Hkv * HD), g_f((size_t)total_T * Hq * HD);
    for (float& x : q_f) x = nd(rng);
    for (float& x : g_f) x = nd(rng);
    for (int t = 0; t < total_T; ++t) {
        for (int h = 0; h < Hkv; ++h) {
            for (int d = 0; d < HD; ++d) {
                k_f[((size_t)t * Hkv + h) * HD + d] = bias[(size_t)h * HD + d] + nd(rng) * 0.4f;
                v_f[((size_t)t * Hkv + h) * HD + d] = bias[(size_t)h * HD + d] * 0.5f + nd(rng) * 0.4f;
            }
        }
    }

    std::vector<__nv_bfloat16> q_b(q_f.size()), k_b(k_f.size()), v_b(v_f.size()), g_b(g_f.size());
    for (size_t i = 0; i < q_f.size(); ++i) q_b[i] = __float2bfloat16(q_f[i]);
    for (size_t i = 0; i < k_f.size(); ++i) k_b[i] = __float2bfloat16(k_f[i]);
    for (size_t i = 0; i < v_f.size(); ++i) v_b[i] = __float2bfloat16(v_f[i]);
    for (size_t i = 0; i < g_f.size(); ++i) g_b[i] = __float2bfloat16(g_f[i]);

    __nv_bfloat16 *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_g = nullptr, *d_out = nullptr;
    CHECK_CUDA(cudaMalloc(&d_q, q_b.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_k, k_b.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_v, v_b.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_g, g_b.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_out, (size_t)total_T * Hq * HD * 2));
    CHECK_CUDA(cudaMemcpy(d_q, q_b.data(), q_b.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_k, k_b.data(), k_b.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_v, v_b.data(), v_b.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_g, g_b.data(), g_b.size() * 2, cudaMemcpyHostToDevice));

    ink::GqaKvAttnScratch scratch{};
    scratch.max_rows = total_T;
    scratch.max_hq = Hq;
    scratch.max_hd = HD;
    scratch.max_splits = max_splits;
    CHECK_CUDA(cudaMalloc(&scratch.part_m, (size_t)total_T * Hq * max_splits * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&scratch.part_l, (size_t)total_T * Hq * max_splits * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&scratch.part_o, (size_t)total_T * Hq * max_splits * HD * sizeof(float)));

    int32_t* d_pos = nullptr;
    CHECK_CUDA(cudaMalloc(&d_pos, sizeof(int32_t)));

    const size_t slot_toks = (size_t)kv_cap * Hkv;
    const size_t slot_sbs = (size_t)num_sb * Hkv;

    std::vector<ink::GqaFp8KvSlot> fp8_slots(n_slots);
    for (int s = 0; s < n_slots; ++s) {
        CHECK_CUDA(cudaMalloc(&fp8_slots[s].k_fp8, slot_toks * HD));
        CHECK_CUDA(cudaMalloc(&fp8_slots[s].v_fp8, slot_toks * HD));
        CHECK_CUDA(cudaMalloc(&fp8_slots[s].k_scale, slot_toks * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&fp8_slots[s].v_scale, slot_toks * sizeof(float)));
    }

    ink::launch_gqa_kv_fp8_write(d_k, d_v, fp8_slots[0], prefill_T, 0, nullptr, Hkv, HD, 0);
    ink::launch_gqa_attn_fp8(d_q, d_g, fp8_slots[0], d_out, scratch, prefill_T, 0, nullptr, Hq, Hkv, HD, 0);
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> h_out((size_t)prefill_T * Hq * HD);
    CHECK_CUDA(cudaMemcpy(h_out.data(), d_out, h_out.size() * 2, cudaMemcpyDeviceToHost));
    std::vector<float> o_ref((size_t)prefill_T * Hq * HD);
    ink::gqa_attention_ref_cpu(q_f.data(), k_f.data(), v_f.data(), g_f.data(), o_ref.data(), prefill_T, 0, Hq, Hkv, HD);
    float cs = cosine_sim_bf16(h_out, o_ref);
    if (!(cs > 0.998f)) {
        fprintf(stderr, "FAIL cuda fp8 prefill cos=%.6f\n", cs);
        return 1;
    }

    int32_t dec_pos = prefill_T;
    CHECK_CUDA(cudaMemcpy(d_pos, &dec_pos, sizeof(int32_t), cudaMemcpyHostToDevice));
    ink::launch_gqa_kv_fp8_write(d_k + (size_t)prefill_T * Hkv * HD, d_v + (size_t)prefill_T * Hkv * HD, fp8_slots[0], 1, 0, d_pos, Hkv, HD, 0);
    ink::launch_gqa_attn_fp8(d_q + (size_t)prefill_T * Hq * HD, d_g + (size_t)prefill_T * Hq * HD, fp8_slots[0], d_out, scratch, 1, 0, d_pos, Hq, Hkv, HD, 0);
    CHECK_CUDA(cudaDeviceSynchronize());
    h_out.resize((size_t)Hq * HD);
    o_ref.resize((size_t)Hq * HD);
    CHECK_CUDA(cudaMemcpy(h_out.data(), d_out, h_out.size() * 2, cudaMemcpyDeviceToHost));
    ink::gqa_attention_ref_cpu(&q_f[(size_t)prefill_T * Hq * HD], k_f.data(), v_f.data(), &g_f[(size_t)prefill_T * Hq * HD], o_ref.data(), 1, prefill_T, Hq, Hkv, HD);
    cs = cosine_sim_bf16(h_out, o_ref);
    if (!(cs > 0.998f)) {
        fprintf(stderr, "FAIL cuda fp8 decode cos=%.6f\n", cs);
        return 1;
    }

    ink::launch_gqa_kv_fp8_write(d_k + (size_t)(prefill_T + 1) * Hkv * HD, d_v + (size_t)(prefill_T + 1) * Hkv * HD, fp8_slots[0], verify_T, prefill_T + 1, nullptr, Hkv, HD, 0);
    ink::launch_gqa_attn_fp8(d_q + (size_t)(prefill_T + 1) * Hq * HD, nullptr, fp8_slots[0], d_out, scratch, verify_T, prefill_T + 1, nullptr, Hq, Hkv, HD, 0);
    CHECK_CUDA(cudaDeviceSynchronize());
    h_out.resize((size_t)verify_T * Hq * HD);
    o_ref.resize((size_t)verify_T * Hq * HD);
    CHECK_CUDA(cudaMemcpy(h_out.data(), d_out, h_out.size() * 2, cudaMemcpyDeviceToHost));
    ink::gqa_attention_ref_cpu(&q_f[(size_t)(prefill_T + 1) * Hq * HD], k_f.data(), v_f.data(), nullptr, o_ref.data(), verify_T, prefill_T + 1, Hq, Hkv, HD);
    cs = cosine_sim_bf16(h_out, o_ref);
    if (!(cs > 0.998f)) {
        fprintf(stderr, "FAIL cuda fp8 verify cos=%.6f\n", cs);
        return 1;
    }

    std::vector<ink::GqaSealKvSlot> skv_slots(n_slots);
    for (int s = 0; s < n_slots; ++s) {
        CHECK_CUDA(cudaMalloc(&skv_slots[s].k_i4, slot_toks * (HD / 2)));
        CHECK_CUDA(cudaMalloc(&skv_slots[s].v_i4, slot_toks * (HD / 2)));
        CHECK_CUDA(cudaMalloc(&skv_slots[s].k_scale, slot_toks * sizeof(__half)));
        CHECK_CUDA(cudaMalloc(&skv_slots[s].v_scale, slot_toks * sizeof(__half)));
        CHECK_CUDA(cudaMalloc(&skv_slots[s].k_mu, slot_sbs * (HD / 2)));
        CHECK_CUDA(cudaMalloc(&skv_slots[s].v_mu, slot_sbs * (HD / 2)));
        CHECK_CUDA(cudaMalloc(&skv_slots[s].k_mu_scale, slot_sbs * sizeof(__half)));
        CHECK_CUDA(cudaMalloc(&skv_slots[s].v_mu_scale, slot_sbs * sizeof(__half)));
        CHECK_CUDA(cudaMemset(skv_slots[s].k_mu_scale, 0, slot_sbs * sizeof(__half)));
        CHECK_CUDA(cudaMemset(skv_slots[s].v_mu_scale, 0, slot_sbs * sizeof(__half)));
    }

    ink::launch_gqa_kv_sealkv_write(d_k, d_v, skv_slots[0], prefill_T, 0, nullptr, Hkv, HD, 0);
    ink::launch_gqa_attn_sealkv(d_q, d_g, skv_slots[0], d_out, scratch, prefill_T, 0, nullptr, Hq, Hkv, HD, 0);
    CHECK_CUDA(cudaDeviceSynchronize());
    h_out.resize((size_t)prefill_T * Hq * HD);
    o_ref.resize((size_t)prefill_T * Hq * HD);
    CHECK_CUDA(cudaMemcpy(h_out.data(), d_out, h_out.size() * 2, cudaMemcpyDeviceToHost));
    ink::gqa_attention_ref_cpu(q_f.data(), k_f.data(), v_f.data(), g_f.data(), o_ref.data(), prefill_T, 0, Hq, Hkv, HD);
    cs = cosine_sim_bf16(h_out, o_ref);
    if (!(cs > 0.990f)) {
        fprintf(stderr, "FAIL cuda sealkv prefill cos=%.6f\n", cs);
        return 1;
    }

    ink::launch_gqa_kv_sealkv_write(d_k + (size_t)prefill_T * Hkv * HD, d_v + (size_t)prefill_T * Hkv * HD, skv_slots[0], 1, 0, d_pos, Hkv, HD, 0);
    ink::launch_gqa_attn_sealkv(d_q + (size_t)prefill_T * Hq * HD, d_g + (size_t)prefill_T * Hq * HD, skv_slots[0], d_out, scratch, 1, 0, d_pos, Hq, Hkv, HD, 0);
    CHECK_CUDA(cudaDeviceSynchronize());
    h_out.resize((size_t)Hq * HD);
    o_ref.resize((size_t)Hq * HD);
    CHECK_CUDA(cudaMemcpy(h_out.data(), d_out, h_out.size() * 2, cudaMemcpyDeviceToHost));
    ink::gqa_attention_ref_cpu(&q_f[(size_t)prefill_T * Hq * HD], k_f.data(), v_f.data(), &g_f[(size_t)prefill_T * Hq * HD], o_ref.data(), 1, prefill_T, Hq, Hkv, HD);
    cs = cosine_sim_bf16(h_out, o_ref);
    if (!(cs > 0.990f)) {
        fprintf(stderr, "FAIL cuda sealkv decode cos=%.6f\n", cs);
        return 1;
    }

    ink::launch_gqa_kv_sealkv_write(d_k + (size_t)(prefill_T + 1) * Hkv * HD, d_v + (size_t)(prefill_T + 1) * Hkv * HD, skv_slots[0], verify_T, prefill_T + 1, nullptr, Hkv, HD, 0);
    ink::launch_gqa_attn_sealkv(d_q + (size_t)(prefill_T + 1) * Hq * HD, nullptr, skv_slots[0], d_out, scratch, verify_T, prefill_T + 1, nullptr, Hq, Hkv, HD, 0);
    CHECK_CUDA(cudaDeviceSynchronize());
    h_out.resize((size_t)verify_T * Hq * HD);
    o_ref.resize((size_t)verify_T * Hq * HD);
    CHECK_CUDA(cudaMemcpy(h_out.data(), d_out, h_out.size() * 2, cudaMemcpyDeviceToHost));
    ink::gqa_attention_ref_cpu(&q_f[(size_t)(prefill_T + 1) * Hq * HD], k_f.data(), v_f.data(), nullptr, o_ref.data(), verify_T, prefill_T + 1, Hq, Hkv, HD);
    cs = cosine_sim_bf16(h_out, o_ref);
    if (!(cs > 0.990f)) {
        fprintf(stderr, "FAIL cuda sealkv verify cos=%.6f\n", cs);
        return 1;
    }

    const int B = 4;
    const int32_t h_pos[4] = {15, 16, 31, 37};
    for (int b = 1; b < B; ++b) {
        ink::launch_gqa_kv_fp8_write(d_k, d_v, fp8_slots[b], h_pos[b], 0, nullptr, Hkv, HD, 0);
        ink::launch_gqa_kv_sealkv_write(d_k, d_v, skv_slots[b], h_pos[b], 0, nullptr, Hkv, HD, 0);
    }
    ink::GqaFp8KvSlot* d_fp8_batch = nullptr;
    ink::GqaSealKvSlot* d_skv_batch = nullptr;
    int32_t* d_bpos = nullptr;
    CHECK_CUDA(cudaMalloc(&d_fp8_batch, B * sizeof(ink::GqaFp8KvSlot)));
    CHECK_CUDA(cudaMalloc(&d_skv_batch, B * sizeof(ink::GqaSealKvSlot)));
    CHECK_CUDA(cudaMalloc(&d_bpos, B * sizeof(int32_t)));
    CHECK_CUDA(cudaMemcpy(d_fp8_batch, fp8_slots.data(), B * sizeof(ink::GqaFp8KvSlot), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_skv_batch, skv_slots.data(), B * sizeof(ink::GqaSealKvSlot), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_bpos, h_pos, B * sizeof(int32_t), cudaMemcpyHostToDevice));

    std::vector<__nv_bfloat16> qb_b(B * Hq * HD), kb_b(B * Hkv * HD), vb_b(B * Hkv * HD), gb_b(B * Hq * HD);
    for (int b = 0; b < B; ++b) {
        const size_t p = (size_t)h_pos[b];
        std::memcpy(&qb_b[b * Hq * HD], &q_b[p * Hq * HD], Hq * HD * 2);
        std::memcpy(&kb_b[b * Hkv * HD], &k_b[p * Hkv * HD], Hkv * HD * 2);
        std::memcpy(&vb_b[b * Hkv * HD], &v_b[p * Hkv * HD], Hkv * HD * 2);
        std::memcpy(&gb_b[b * Hq * HD], &g_b[p * Hq * HD], Hq * HD * 2);
    }
    __nv_bfloat16 *db_q = nullptr, *db_k = nullptr, *db_v = nullptr, *db_g = nullptr;
    CHECK_CUDA(cudaMalloc(&db_q, qb_b.size() * 2));
    CHECK_CUDA(cudaMalloc(&db_k, kb_b.size() * 2));
    CHECK_CUDA(cudaMalloc(&db_v, vb_b.size() * 2));
    CHECK_CUDA(cudaMalloc(&db_g, gb_b.size() * 2));
    CHECK_CUDA(cudaMemcpy(db_q, qb_b.data(), qb_b.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(db_k, kb_b.data(), kb_b.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(db_v, vb_b.data(), vb_b.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(db_g, gb_b.data(), gb_b.size() * 2, cudaMemcpyHostToDevice));

    ink::launch_gqa_kv_fp8_write_batch(db_k, db_v, d_fp8_batch, d_bpos, B, Hkv, HD, 0);
    ink::launch_gqa_attn_fp8_batch(db_q, db_g, d_fp8_batch, d_bpos, d_out, scratch, B, Hq, Hkv, HD, 0);
    CHECK_CUDA(cudaDeviceSynchronize());
    h_out.resize((size_t)B * Hq * HD);
    CHECK_CUDA(cudaMemcpy(h_out.data(), d_out, h_out.size() * 2, cudaMemcpyDeviceToHost));
    for (int b = 0; b < B; ++b) {
        std::vector<float> br((size_t)Hq * HD);
        std::vector<__nv_bfloat16> bo(h_out.begin() + (size_t)b * Hq * HD, h_out.begin() + (size_t)(b + 1) * Hq * HD);
        ink::gqa_attention_ref_cpu(&q_f[(size_t)h_pos[b] * Hq * HD], k_f.data(), v_f.data(), &g_f[(size_t)h_pos[b] * Hq * HD], br.data(), 1, h_pos[b], Hq, Hkv, HD);
        cs = cosine_sim_bf16(bo, br);
        if (!(cs > 0.998f)) {
            fprintf(stderr, "FAIL cuda fp8 batch b=%d cos=%.6f\n", b, cs);
            return 1;
        }
    }

    ink::launch_gqa_kv_sealkv_write_batch(db_k, db_v, d_skv_batch, d_bpos, B, Hkv, HD, 0);
    ink::launch_gqa_attn_sealkv_batch(db_q, db_g, d_skv_batch, d_bpos, d_out, scratch, B, Hq, Hkv, HD, 0);
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(h_out.data(), d_out, h_out.size() * 2, cudaMemcpyDeviceToHost));
    for (int b = 0; b < B; ++b) {
        std::vector<float> br((size_t)Hq * HD);
        std::vector<__nv_bfloat16> bo(h_out.begin() + (size_t)b * Hq * HD, h_out.begin() + (size_t)(b + 1) * Hq * HD);
        ink::gqa_attention_ref_cpu(&q_f[(size_t)h_pos[b] * Hq * HD], k_f.data(), v_f.data(), &g_f[(size_t)h_pos[b] * Hq * HD], br.data(), 1, h_pos[b], Hq, Hkv, HD);
        cs = cosine_sim_bf16(bo, br);
        if (!(cs > 0.990f)) {
            fprintf(stderr, "FAIL cuda sealkv batch b=%d cos=%.6f\n", b, cs);
            return 1;
        }
    }

    printf("CUDA GQA KV quant tests: ALL PASSED\n");
    return 0;
}
