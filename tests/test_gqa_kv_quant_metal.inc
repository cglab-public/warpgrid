#include "gqa_kv_quant.hpp"
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

namespace gqa_kv_quant_metal_test {

static uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

static float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

static float cos_sim_bf16_vs_f32(const uint16_t* a_bf16, const float* b_f32, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double a = (double)bf16_to_f32(a_bf16[i]);
        double b = (double)b_f32[i];
        dot += a * b;
        na += a * a;
        nb += b * b;
    }
    if (na <= 0.0 || nb <= 0.0) return 0.0f;
    return (float)(dot / (std::sqrt(na) * std::sqrt(nb)));
}

static void run_fp8_suite() {
    id<MTLComputePipelineState> p_w = g_ctx.pso("gqa_kv_fp8_write");
    id<MTLComputePipelineState> p_wb = g_ctx.pso("gqa_kv_fp8_write_batch");
    id<MTLComputePipelineState> p_sk = g_ctx.pso("gqa_attn_fp8_splitk");
    id<MTLComputePipelineState> p_red = g_ctx.pso("gqa_attn_fp8_splitk_reduce");
    id<MTLComputePipelineState> p_bsk = g_ctx.pso("gqa_attn_fp8_batch_splitk");
    id<MTLComputePipelineState> p_bred = g_ctx.pso("gqa_attn_fp8_batch_splitk_reduce");
    EXPECT_TRUE(p_w != nil && p_wb != nil && p_sk != nil && p_red != nil && p_bsk != nil && p_bred != nil);
    if (!p_w || !p_wb || !p_sk || !p_red || !p_bsk || !p_bred) return;

    std::mt19937 rng(777);
    std::normal_distribution<float> nd(0.0f, 0.8f);
    const uint32_t Hq = 32, Hkv = 2, HD = 128, kv_cap = 64, n_slots = 4;
    const uint32_t prefill_T = 37, verify_T = 6;
    const uint32_t total_T = prefill_T + 1 + verify_T;
    const uint32_t max_splits = 8;

    std::vector<float> q_f((size_t)total_T * Hq * HD), k_f((size_t)total_T * Hkv * HD);
    std::vector<float> v_f((size_t)total_T * Hkv * HD), g_f((size_t)total_T * Hq * HD);
    for (float& x : q_f) x = nd(rng);
    for (float& x : k_f) x = nd(rng);
    for (float& x : v_f) x = nd(rng);
    for (float& x : g_f) x = nd(rng);

    std::vector<uint16_t> q_b(q_f.size()), k_b(k_f.size()), v_b(v_f.size()), g_b(g_f.size());
    for (size_t i = 0; i < q_f.size(); ++i) q_b[i] = f32_to_bf16(q_f[i]);
    for (size_t i = 0; i < k_f.size(); ++i) k_b[i] = f32_to_bf16(k_f[i]);
    for (size_t i = 0; i < v_f.size(); ++i) v_b[i] = f32_to_bf16(v_f[i]);
    for (size_t i = 0; i < g_f.size(); ++i) g_b[i] = f32_to_bf16(g_f[i]);

    const uint64_t slot_tok_stride = (uint64_t)kv_cap * Hkv;
    id<MTLBuffer> b_q = g_ctx.buf(q_b.size() * 2, q_b.data());
    id<MTLBuffer> b_k = g_ctx.buf(k_b.size() * 2, k_b.data());
    id<MTLBuffer> b_v = g_ctx.buf(v_b.size() * 2, v_b.data());
    id<MTLBuffer> b_g = g_ctx.buf(g_b.size() * 2, g_b.data());
    id<MTLBuffer> b_kc = g_ctx.buf((size_t)n_slots * slot_tok_stride * HD);
    id<MTLBuffer> b_vc = g_ctx.buf((size_t)n_slots * slot_tok_stride * HD);
    id<MTLBuffer> b_ks = g_ctx.buf((size_t)n_slots * slot_tok_stride * sizeof(float));
    id<MTLBuffer> b_vs = g_ctx.buf((size_t)n_slots * slot_tok_stride * sizeof(float));
    id<MTLBuffer> b_out = g_ctx.buf((size_t)total_T * Hq * HD * 2);
    id<MTLBuffer> b_pm = g_ctx.buf((size_t)total_T * Hq * max_splits * sizeof(float));
    id<MTLBuffer> b_pl = g_ctx.buf((size_t)total_T * Hq * max_splits * sizeof(float));
    id<MTLBuffer> b_po = g_ctx.buf((size_t)total_T * Hq * max_splits * HD * sizeof(float));

    auto run_step = [&](uint32_t T, uint32_t start_pos, uint32_t slot_id, uint32_t n_splits, uint32_t has_gate) {
        ink::GqaKvWriteParams wp{T, start_pos, Hkv, HD, kv_cap, slot_id, slot_tok_stride, 0u};
        ink::GqaKvAttnParams ap{T, start_pos, Hq, Hkv, HD, kv_cap, slot_id, slot_tok_stride, n_splits, has_gate};
        id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:p_w];
        [enc setBuffer:b_k offset:(size_t)start_pos * Hkv * HD * 2 atIndex:0];
        [enc setBuffer:b_v offset:(size_t)start_pos * Hkv * HD * 2 atIndex:1];
        [enc setBuffer:b_kc offset:0 atIndex:2];
        [enc setBuffer:b_vc offset:0 atIndex:3];
        [enc setBuffer:b_ks offset:0 atIndex:4];
        [enc setBuffer:b_vs offset:0 atIndex:5];
        [enc setBytes:&wp length:sizeof(wp) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(Hkv, T, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        [enc setComputePipelineState:p_sk];
        [enc setBuffer:b_q offset:(size_t)start_pos * Hq * HD * 2 atIndex:0];
        [enc setBuffer:b_kc offset:0 atIndex:1];
        [enc setBuffer:b_vc offset:0 atIndex:2];
        [enc setBuffer:b_ks offset:0 atIndex:3];
        [enc setBuffer:b_vs offset:0 atIndex:4];
        [enc setBuffer:b_pm offset:0 atIndex:5];
        [enc setBuffer:b_pl offset:0 atIndex:6];
        [enc setBuffer:b_po offset:0 atIndex:7];
        [enc setBytes:&ap length:sizeof(ap) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(Hq, T, n_splits) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        [enc setComputePipelineState:p_red];
        [enc setBuffer:b_g offset:(size_t)start_pos * Hq * HD * 2 atIndex:0];
        [enc setBuffer:b_pm offset:0 atIndex:1];
        [enc setBuffer:b_pl offset:0 atIndex:2];
        [enc setBuffer:b_po offset:0 atIndex:3];
        [enc setBuffer:b_out offset:0 atIndex:4];
        [enc setBytes:&ap length:sizeof(ap) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(Hq, T, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [enc endEncoding];
        EXPECT_TRUE(g_ctx.run_cb(cb));
    };

    run_step(prefill_T, 0, 0, 1, 1);
    std::vector<float> o_ref((size_t)prefill_T * Hq * HD);
    ink::gqa_attention_ref_cpu(q_f.data(), k_f.data(), v_f.data(), g_f.data(), o_ref.data(), (int)prefill_T, 0, (int)Hq, (int)Hkv, (int)HD);
    EXPECT_TRUE(cos_sim_bf16_vs_f32((const uint16_t*)b_out.contents, o_ref.data(), o_ref.size()) > 0.998f);

    run_step(1, prefill_T, 0, 4, 1);
    o_ref.resize((size_t)Hq * HD);
    ink::gqa_attention_ref_cpu(&q_f[(size_t)prefill_T * Hq * HD], k_f.data(), v_f.data(), &g_f[(size_t)prefill_T * Hq * HD], o_ref.data(), 1, (int)prefill_T, (int)Hq, (int)Hkv, (int)HD);
    EXPECT_TRUE(cos_sim_bf16_vs_f32((const uint16_t*)b_out.contents, o_ref.data(), o_ref.size()) > 0.998f);

    run_step(verify_T, prefill_T + 1, 0, 4, 0);
    o_ref.resize((size_t)verify_T * Hq * HD);
    ink::gqa_attention_ref_cpu(&q_f[(size_t)(prefill_T + 1) * Hq * HD], k_f.data(), v_f.data(), nullptr, o_ref.data(), (int)verify_T, (int)(prefill_T + 1), (int)Hq, (int)Hkv, (int)HD);
    EXPECT_TRUE(cos_sim_bf16_vs_f32((const uint16_t*)b_out.contents, o_ref.data(), o_ref.size()) > 0.998f);

    const uint32_t B = 4;
    const int32_t h_slots[4] = {0, 1, 2, 3};
    const int32_t h_pos[4] = {15, 16, 31, 37};
    for (uint32_t b = 0; b < B; ++b) {
        if (b == 0) continue;
        run_step((uint32_t)h_pos[b], 0, (uint32_t)h_slots[b], 1, 1);
    }
    std::vector<uint16_t> qb_b(B * Hq * HD), kb_b(B * Hkv * HD), vb_b(B * Hkv * HD), gb_b(B * Hq * HD);
    for (uint32_t b = 0; b < B; ++b) {
        const size_t p = (size_t)h_pos[b];
        std::memcpy(&qb_b[b * Hq * HD], &q_b[p * Hq * HD], Hq * HD * 2);
        std::memcpy(&kb_b[b * Hkv * HD], &k_b[p * Hkv * HD], Hkv * HD * 2);
        std::memcpy(&vb_b[b * Hkv * HD], &v_b[p * Hkv * HD], Hkv * HD * 2);
        std::memcpy(&gb_b[b * Hq * HD], &g_b[p * Hq * HD], Hq * HD * 2);
    }
    id<MTLBuffer> bb_q = g_ctx.buf(qb_b.size() * 2, qb_b.data());
    id<MTLBuffer> bb_k = g_ctx.buf(kb_b.size() * 2, kb_b.data());
    id<MTLBuffer> bb_v = g_ctx.buf(vb_b.size() * 2, vb_b.data());
    id<MTLBuffer> bb_g = g_ctx.buf(gb_b.size() * 2, gb_b.data());
    id<MTLBuffer> bb_s = g_ctx.buf(sizeof(h_slots), h_slots);
    id<MTLBuffer> bb_p = g_ctx.buf(sizeof(h_pos), h_pos);

    ink::GqaKvWriteParams bwp{B, 0u, Hkv, HD, kv_cap, 0u, slot_tok_stride, 0u};
    ink::GqaKvAttnParams bap{B, 0u, Hq, Hkv, HD, kv_cap, 0u, slot_tok_stride, 4u, 1u};
    id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:p_wb];
    [enc setBuffer:bb_k offset:0 atIndex:0];
    [enc setBuffer:bb_v offset:0 atIndex:1];
    [enc setBuffer:b_kc offset:0 atIndex:2];
    [enc setBuffer:b_vc offset:0 atIndex:3];
    [enc setBuffer:b_ks offset:0 atIndex:4];
    [enc setBuffer:b_vs offset:0 atIndex:5];
    [enc setBuffer:bb_s offset:0 atIndex:6];
    [enc setBuffer:bb_p offset:0 atIndex:7];
    [enc setBytes:&bwp length:sizeof(bwp) atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake(Hkv, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

    [enc setComputePipelineState:p_bsk];
    [enc setBuffer:bb_q offset:0 atIndex:0];
    [enc setBuffer:b_kc offset:0 atIndex:1];
    [enc setBuffer:b_vc offset:0 atIndex:2];
    [enc setBuffer:b_ks offset:0 atIndex:3];
    [enc setBuffer:b_vs offset:0 atIndex:4];
    [enc setBuffer:b_pm offset:0 atIndex:5];
    [enc setBuffer:b_pl offset:0 atIndex:6];
    [enc setBuffer:b_po offset:0 atIndex:7];
    [enc setBuffer:bb_s offset:0 atIndex:8];
    [enc setBuffer:bb_p offset:0 atIndex:9];
    [enc setBytes:&bap length:sizeof(bap) atIndex:10];
    [enc dispatchThreadgroups:MTLSizeMake(Hq, B, 4) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

    [enc setComputePipelineState:p_bred];
    [enc setBuffer:bb_g offset:0 atIndex:0];
    [enc setBuffer:b_pm offset:0 atIndex:1];
    [enc setBuffer:b_pl offset:0 atIndex:2];
    [enc setBuffer:b_po offset:0 atIndex:3];
    [enc setBuffer:b_out offset:0 atIndex:4];
    [enc setBytes:&bap length:sizeof(bap) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(Hq, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    [enc endEncoding];
    EXPECT_TRUE(g_ctx.run_cb(cb));

    for (uint32_t b = 0; b < B; ++b) {
        std::vector<float> br((size_t)Hq * HD);
        ink::gqa_attention_ref_cpu(&q_f[(size_t)h_pos[b] * Hq * HD], k_f.data(), v_f.data(), &g_f[(size_t)h_pos[b] * Hq * HD], br.data(), 1, h_pos[b], (int)Hq, (int)Hkv, (int)HD);
        EXPECT_TRUE(cos_sim_bf16_vs_f32(((const uint16_t*)b_out.contents) + b * Hq * HD, br.data(), br.size()) > 0.998f);
    }
}

static void run_sealkv_suite() {
    id<MTLComputePipelineState> p_seal = g_ctx.pso("gqa_kv_sealkv_seal16");
    id<MTLComputePipelineState> p_wt = g_ctx.pso("gqa_kv_sealkv_write_tok");
    id<MTLComputePipelineState> p_wb = g_ctx.pso("gqa_kv_sealkv_write_batch");
    id<MTLComputePipelineState> p_sk = g_ctx.pso("gqa_attn_sealkv_splitk");
    id<MTLComputePipelineState> p_red = g_ctx.pso("gqa_attn_sealkv_splitk_reduce");
    id<MTLComputePipelineState> p_bsk = g_ctx.pso("gqa_attn_sealkv_batch_splitk");
    id<MTLComputePipelineState> p_bred = g_ctx.pso("gqa_attn_sealkv_batch_splitk_reduce");
    EXPECT_TRUE(p_seal != nil && p_wt != nil && p_wb != nil && p_sk != nil && p_red != nil && p_bsk != nil && p_bred != nil);
    if (!p_seal || !p_wt || !p_wb || !p_sk || !p_red || !p_bsk || !p_bred) return;

    std::mt19937 rng(999);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    const uint32_t Hq = 32, Hkv = 2, HD = 128, kv_cap = 64, n_slots = 4;
    const uint32_t num_sb = (uint32_t)ink::gqa_kv_subblocks((int)kv_cap);
    const uint32_t prefill_T = 37, verify_T = 6;
    const uint32_t total_T = prefill_T + 1 + verify_T;
    const uint32_t max_splits = 8;

    std::vector<float> bias((size_t)Hkv * HD);
    for (float& x : bias) x = nd(rng) * 2.5f;
    std::vector<float> q_f((size_t)total_T * Hq * HD), k_f((size_t)total_T * Hkv * HD);
    std::vector<float> v_f((size_t)total_T * Hkv * HD), g_f((size_t)total_T * Hq * HD);
    for (float& x : q_f) x = nd(rng);
    for (float& x : g_f) x = nd(rng);
    for (uint32_t t = 0; t < total_T; ++t) {
        for (uint32_t h = 0; h < Hkv; ++h) {
            for (uint32_t d = 0; d < HD; ++d) {
                k_f[((size_t)t * Hkv + h) * HD + d] = bias[(size_t)h * HD + d] + nd(rng) * 0.4f;
                v_f[((size_t)t * Hkv + h) * HD + d] = bias[(size_t)h * HD + d] * 0.5f + nd(rng) * 0.4f;
            }
        }
    }

    std::vector<uint16_t> q_b(q_f.size()), k_b(k_f.size()), v_b(v_f.size()), g_b(g_f.size());
    for (size_t i = 0; i < q_f.size(); ++i) q_b[i] = f32_to_bf16(q_f[i]);
    for (size_t i = 0; i < k_f.size(); ++i) k_b[i] = f32_to_bf16(k_f[i]);
    for (size_t i = 0; i < v_f.size(); ++i) v_b[i] = f32_to_bf16(v_f[i]);
    for (size_t i = 0; i < g_f.size(); ++i) g_b[i] = f32_to_bf16(g_f[i]);

    const uint64_t slot_tok_stride = (uint64_t)kv_cap * Hkv;
    const uint64_t slot_sb_stride = (uint64_t)num_sb * Hkv;
    id<MTLBuffer> b_q = g_ctx.buf(q_b.size() * 2, q_b.data());
    id<MTLBuffer> b_k = g_ctx.buf(k_b.size() * 2, k_b.data());
    id<MTLBuffer> b_v = g_ctx.buf(v_b.size() * 2, v_b.data());
    id<MTLBuffer> b_g = g_ctx.buf(g_b.size() * 2, g_b.data());
    id<MTLBuffer> b_ki = g_ctx.buf((size_t)n_slots * slot_tok_stride * (HD / 2));
    id<MTLBuffer> b_vi = g_ctx.buf((size_t)n_slots * slot_tok_stride * (HD / 2));
    id<MTLBuffer> b_ks = g_ctx.buf((size_t)n_slots * slot_tok_stride * 2);
    id<MTLBuffer> b_vs = g_ctx.buf((size_t)n_slots * slot_tok_stride * 2);
    id<MTLBuffer> b_km = g_ctx.buf((size_t)n_slots * slot_sb_stride * (HD / 2));
    id<MTLBuffer> b_vm = g_ctx.buf((size_t)n_slots * slot_sb_stride * (HD / 2));
    id<MTLBuffer> b_kms = g_ctx.buf((size_t)n_slots * slot_sb_stride * 2);
    id<MTLBuffer> b_vms = g_ctx.buf((size_t)n_slots * slot_sb_stride * 2);
    id<MTLBuffer> b_out = g_ctx.buf((size_t)total_T * Hq * HD * 2);
    id<MTLBuffer> b_pm = g_ctx.buf((size_t)total_T * Hq * max_splits * sizeof(float));
    id<MTLBuffer> b_pl = g_ctx.buf((size_t)total_T * Hq * max_splits * sizeof(float));
    id<MTLBuffer> b_po = g_ctx.buf((size_t)total_T * Hq * max_splits * HD * sizeof(float));

    auto run_step = [&](uint32_t T, uint32_t start_pos, uint32_t slot_id, uint32_t n_splits, uint32_t has_gate) {
        const uint32_t first_sb_pos = (start_pos + 15u) & ~15u;
        const uint32_t end_pos = start_pos + T;
        const uint32_t sealed_sbs = (end_pos > first_sb_pos) ? ((end_pos - first_sb_pos) >> 4) : 0u;
        const uint32_t lead_T = (sealed_sbs > 0u) ? (first_sb_pos - start_pos) : T;
        const uint32_t tail_start = (sealed_sbs > 0u) ? (first_sb_pos + sealed_sbs * 16u) : end_pos;
        const uint32_t tail_T = end_pos - tail_start;

        id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (lead_T > 0u) {
            ink::GqaKvWriteParams wp{lead_T, start_pos, Hkv, HD, kv_cap, slot_id, slot_tok_stride, slot_sb_stride};
            [enc setComputePipelineState:p_wt];
            [enc setBuffer:b_k offset:(size_t)start_pos * Hkv * HD * 2 atIndex:0];
            [enc setBuffer:b_v offset:(size_t)start_pos * Hkv * HD * 2 atIndex:1];
            [enc setBuffer:b_ki offset:0 atIndex:2];
            [enc setBuffer:b_vi offset:0 atIndex:3];
            [enc setBuffer:b_ks offset:0 atIndex:4];
            [enc setBuffer:b_vs offset:0 atIndex:5];
            [enc setBuffer:b_km offset:0 atIndex:6];
            [enc setBuffer:b_vm offset:0 atIndex:7];
            [enc setBuffer:b_kms offset:0 atIndex:8];
            [enc setBuffer:b_vms offset:0 atIndex:9];
            [enc setBytes:&wp length:sizeof(wp) atIndex:10];
            [enc dispatchThreadgroups:MTLSizeMake(Hkv, lead_T, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }
        if (sealed_sbs > 0u) {
            ink::GqaKvWriteParams wp{sealed_sbs, first_sb_pos, Hkv, HD, kv_cap, slot_id, slot_tok_stride, slot_sb_stride};
            [enc setComputePipelineState:p_seal];
            [enc setBuffer:b_k offset:(size_t)first_sb_pos * Hkv * HD * 2 atIndex:0];
            [enc setBuffer:b_v offset:(size_t)first_sb_pos * Hkv * HD * 2 atIndex:1];
            [enc setBuffer:b_ki offset:0 atIndex:2];
            [enc setBuffer:b_vi offset:0 atIndex:3];
            [enc setBuffer:b_ks offset:0 atIndex:4];
            [enc setBuffer:b_vs offset:0 atIndex:5];
            [enc setBuffer:b_km offset:0 atIndex:6];
            [enc setBuffer:b_vm offset:0 atIndex:7];
            [enc setBuffer:b_kms offset:0 atIndex:8];
            [enc setBuffer:b_vms offset:0 atIndex:9];
            [enc setBytes:&wp length:sizeof(wp) atIndex:10];
            [enc dispatchThreadgroups:MTLSizeMake(Hkv, sealed_sbs, 1) threadsPerThreadgroup:MTLSizeMake(HD, 1, 1)];
        }
        if (tail_T > 0u) {
            ink::GqaKvWriteParams wp{tail_T, tail_start, Hkv, HD, kv_cap, slot_id, slot_tok_stride, slot_sb_stride};
            [enc setComputePipelineState:p_wt];
            [enc setBuffer:b_k offset:(size_t)tail_start * Hkv * HD * 2 atIndex:0];
            [enc setBuffer:b_v offset:(size_t)tail_start * Hkv * HD * 2 atIndex:1];
            [enc setBuffer:b_ki offset:0 atIndex:2];
            [enc setBuffer:b_vi offset:0 atIndex:3];
            [enc setBuffer:b_ks offset:0 atIndex:4];
            [enc setBuffer:b_vs offset:0 atIndex:5];
            [enc setBuffer:b_km offset:0 atIndex:6];
            [enc setBuffer:b_vm offset:0 atIndex:7];
            [enc setBuffer:b_kms offset:0 atIndex:8];
            [enc setBuffer:b_vms offset:0 atIndex:9];
            [enc setBytes:&wp length:sizeof(wp) atIndex:10];
            [enc dispatchThreadgroups:MTLSizeMake(Hkv, tail_T, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }

        ink::GqaKvAttnParams ap{T, start_pos, Hq, Hkv, HD, kv_cap, slot_id, slot_tok_stride, n_splits, has_gate, slot_sb_stride};
        [enc setComputePipelineState:p_sk];
        [enc setBuffer:b_q offset:(size_t)start_pos * Hq * HD * 2 atIndex:0];
        [enc setBuffer:b_ki offset:0 atIndex:1];
        [enc setBuffer:b_vi offset:0 atIndex:2];
        [enc setBuffer:b_ks offset:0 atIndex:3];
        [enc setBuffer:b_vs offset:0 atIndex:4];
        [enc setBuffer:b_km offset:0 atIndex:5];
        [enc setBuffer:b_vm offset:0 atIndex:6];
        [enc setBuffer:b_kms offset:0 atIndex:7];
        [enc setBuffer:b_vms offset:0 atIndex:8];
        [enc setBuffer:b_pm offset:0 atIndex:9];
        [enc setBuffer:b_pl offset:0 atIndex:10];
        [enc setBuffer:b_po offset:0 atIndex:11];
        [enc setBytes:&ap length:sizeof(ap) atIndex:12];
        [enc dispatchThreadgroups:MTLSizeMake(Hq, T, n_splits) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        [enc setComputePipelineState:p_red];
        [enc setBuffer:b_g offset:(size_t)start_pos * Hq * HD * 2 atIndex:0];
        [enc setBuffer:b_pm offset:0 atIndex:1];
        [enc setBuffer:b_pl offset:0 atIndex:2];
        [enc setBuffer:b_po offset:0 atIndex:3];
        [enc setBuffer:b_out offset:0 atIndex:4];
        [enc setBytes:&ap length:sizeof(ap) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(Hq, T, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [enc endEncoding];
        EXPECT_TRUE(g_ctx.run_cb(cb));
    };

    run_step(prefill_T, 0, 0, 1, 1);
    std::vector<float> o_ref((size_t)prefill_T * Hq * HD);
    ink::gqa_attention_ref_cpu(q_f.data(), k_f.data(), v_f.data(), g_f.data(), o_ref.data(), (int)prefill_T, 0, (int)Hq, (int)Hkv, (int)HD);
    EXPECT_TRUE(cos_sim_bf16_vs_f32((const uint16_t*)b_out.contents, o_ref.data(), o_ref.size()) > 0.990f);

    run_step(1, prefill_T, 0, 4, 1);
    o_ref.resize((size_t)Hq * HD);
    ink::gqa_attention_ref_cpu(&q_f[(size_t)prefill_T * Hq * HD], k_f.data(), v_f.data(), &g_f[(size_t)prefill_T * Hq * HD], o_ref.data(), 1, (int)prefill_T, (int)Hq, (int)Hkv, (int)HD);
    EXPECT_TRUE(cos_sim_bf16_vs_f32((const uint16_t*)b_out.contents, o_ref.data(), o_ref.size()) > 0.990f);

    run_step(verify_T, prefill_T + 1, 0, 4, 0);
    o_ref.resize((size_t)verify_T * Hq * HD);
    ink::gqa_attention_ref_cpu(&q_f[(size_t)(prefill_T + 1) * Hq * HD], k_f.data(), v_f.data(), nullptr, o_ref.data(), (int)verify_T, (int)(prefill_T + 1), (int)Hq, (int)Hkv, (int)HD);
    EXPECT_TRUE(cos_sim_bf16_vs_f32((const uint16_t*)b_out.contents, o_ref.data(), o_ref.size()) > 0.990f);

    const uint32_t B = 4;
    const int32_t h_slots[4] = {0, 1, 2, 3};
    const int32_t h_pos[4] = {15, 16, 31, 37};
    for (uint32_t b = 1; b < B; ++b) {
        run_step((uint32_t)h_pos[b], 0, (uint32_t)h_slots[b], 1, 1);
    }
    std::vector<uint16_t> qb_b(B * Hq * HD), kb_b(B * Hkv * HD), vb_b(B * Hkv * HD), gb_b(B * Hq * HD);
    for (uint32_t b = 0; b < B; ++b) {
        const size_t p = (size_t)h_pos[b];
        std::memcpy(&qb_b[b * Hq * HD], &q_b[p * Hq * HD], Hq * HD * 2);
        std::memcpy(&kb_b[b * Hkv * HD], &k_b[p * Hkv * HD], Hkv * HD * 2);
        std::memcpy(&vb_b[b * Hkv * HD], &v_b[p * Hkv * HD], Hkv * HD * 2);
        std::memcpy(&gb_b[b * Hq * HD], &g_b[p * Hq * HD], Hq * HD * 2);
    }
    id<MTLBuffer> bb_q = g_ctx.buf(qb_b.size() * 2, qb_b.data());
    id<MTLBuffer> bb_k = g_ctx.buf(kb_b.size() * 2, kb_b.data());
    id<MTLBuffer> bb_v = g_ctx.buf(vb_b.size() * 2, vb_b.data());
    id<MTLBuffer> bb_g = g_ctx.buf(gb_b.size() * 2, gb_b.data());
    id<MTLBuffer> bb_s = g_ctx.buf(sizeof(h_slots), h_slots);
    id<MTLBuffer> bb_p = g_ctx.buf(sizeof(h_pos), h_pos);

    ink::GqaKvWriteParams bwp{B, 0u, Hkv, HD, kv_cap, 0u, slot_tok_stride, slot_sb_stride};
    ink::GqaKvAttnParams bap{B, 0u, Hq, Hkv, HD, kv_cap, 0u, slot_tok_stride, 4u, 1u, slot_sb_stride};
    id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:p_wb];
    [enc setBuffer:bb_k offset:0 atIndex:0];
    [enc setBuffer:bb_v offset:0 atIndex:1];
    [enc setBuffer:b_ki offset:0 atIndex:2];
    [enc setBuffer:b_vi offset:0 atIndex:3];
    [enc setBuffer:b_ks offset:0 atIndex:4];
    [enc setBuffer:b_vs offset:0 atIndex:5];
    [enc setBuffer:b_km offset:0 atIndex:6];
    [enc setBuffer:b_vm offset:0 atIndex:7];
    [enc setBuffer:b_kms offset:0 atIndex:8];
    [enc setBuffer:b_vms offset:0 atIndex:9];
    [enc setBuffer:bb_s offset:0 atIndex:10];
    [enc setBuffer:bb_p offset:0 atIndex:11];
    [enc setBytes:&bwp length:sizeof(bwp) atIndex:12];
    [enc dispatchThreadgroups:MTLSizeMake(Hkv, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

    [enc setComputePipelineState:p_bsk];
    [enc setBuffer:bb_q offset:0 atIndex:0];
    [enc setBuffer:b_ki offset:0 atIndex:1];
    [enc setBuffer:b_vi offset:0 atIndex:2];
    [enc setBuffer:b_ks offset:0 atIndex:3];
    [enc setBuffer:b_vs offset:0 atIndex:4];
    [enc setBuffer:b_km offset:0 atIndex:5];
    [enc setBuffer:b_vm offset:0 atIndex:6];
    [enc setBuffer:b_kms offset:0 atIndex:7];
    [enc setBuffer:b_vms offset:0 atIndex:8];
    [enc setBuffer:b_pm offset:0 atIndex:9];
    [enc setBuffer:b_pl offset:0 atIndex:10];
    [enc setBuffer:b_po offset:0 atIndex:11];
    [enc setBuffer:bb_s offset:0 atIndex:12];
    [enc setBuffer:bb_p offset:0 atIndex:13];
    [enc setBytes:&bap length:sizeof(bap) atIndex:14];
    [enc dispatchThreadgroups:MTLSizeMake(Hq, B, 4) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

    [enc setComputePipelineState:p_bred];
    [enc setBuffer:bb_g offset:0 atIndex:0];
    [enc setBuffer:b_pm offset:0 atIndex:1];
    [enc setBuffer:b_pl offset:0 atIndex:2];
    [enc setBuffer:b_po offset:0 atIndex:3];
    [enc setBuffer:b_out offset:0 atIndex:4];
    [enc setBytes:&bap length:sizeof(bap) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(Hq, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    [enc endEncoding];
    EXPECT_TRUE(g_ctx.run_cb(cb));

    for (uint32_t b = 0; b < B; ++b) {
        std::vector<float> br((size_t)Hq * HD);
        ink::gqa_attention_ref_cpu(&q_f[(size_t)h_pos[b] * Hq * HD], k_f.data(), v_f.data(), &g_f[(size_t)h_pos[b] * Hq * HD], br.data(), 1, h_pos[b], (int)Hq, (int)Hkv, (int)HD);
        EXPECT_TRUE(cos_sim_bf16_vs_f32(((const uint16_t*)b_out.contents) + b * Hq * HD, br.data(), br.size()) > 0.990f);
    }
}

static void run_all() {
    run_test("gqa_kv_quant_metal_fp8_prefill_decode_verify_batch", run_fp8_suite);
    run_test("gqa_kv_quant_metal_sealkv_int4_bms_prefill_decode_verify_batch", run_sealkv_suite);
}

}
