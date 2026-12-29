#include "models/muse_glimmer/config.hpp"
#include "pinforge_kv.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace muse_glimmer_c_gt_1_metal_test {

struct TestMgLmHeadParams {
    uint32_t M;
    uint32_t V;
    uint32_t K;
    float gscale;
    float out_mult;
    float softcap;
};

struct TestMgGateUpParams {
    uint32_t M;
    uint32_t inter;
    uint32_t K;
    float gsg;
    float gsu;
};

struct TestMgPinForgeEncodeParams {
    uint32_t T;
    uint32_t start_pos;
    uint32_t Hq;
    uint32_t Hkv;
    uint32_t HD;
    uint32_t kv_cap;
    uint32_t slot_id;
    uint64_t slot_tok_stride;
    float eps;
    float qk_scale;
};

struct TestMgPinForgeAttnParams {
    uint32_t T;
    uint32_t start_pos;
    uint32_t Hq;
    uint32_t Hkv;
    uint32_t HD;
    uint32_t kv_cap;
    uint32_t slot_id;
    uint64_t slot_tok_stride;
    uint32_t num_splits;
};

static id<MTLBuffer> mg_alloc_zero(size_t bytes) {
    size_t sz = std::max<size_t>(16u, bytes);
    id<MTLBuffer> b = [g_ctx.dev newBufferWithLength:sz options:MTLResourceStorageModeShared];
    std::memset(b.contents, 0, sz);
    return b;
}

template <typename T>
static id<MTLBuffer> mg_alloc_vec(const std::vector<T>& v) {
    size_t bytes = v.size() * sizeof(T);
    size_t sz = std::max<size_t>(16u, bytes);
    id<MTLBuffer> b = [g_ctx.dev newBufferWithLength:sz options:MTLResourceStorageModeShared];
    std::memset(b.contents, 0, sz);
    if (bytes > 0) std::memcpy(b.contents, v.data(), bytes);
    return b;
}

static void test_mg_nvfp4_lm_head_mpp16_parity() {
    auto p_lm16 = g_ctx.pso("mg_nvfp4_lm_head_mpp16");
    EXPECT_TRUE(p_lm16 != nil);
    if (p_lm16 == nil) return;

    static const float fp4_lut[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    const uint32_t V = 256u;
    const uint32_t K = 256u;
    const float gscale = 0.05f;
    const uint32_t m_cases[4] = {4u, 8u, 12u, 16u};

    std::mt19937 rng(4101);
    std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
    std::uniform_int_distribution<int> qd(0, 15);

    std::vector<uint8_t> w_fp4(V * (K / 2u), 0u);
    std::vector<uint8_t> w_sc(V * (K / 16u), 0x38u);
    std::vector<float> fw(V * K, 0.0f);
    for (uint32_t n = 0; n < V; ++n) {
        for (uint32_t k = 0; k < K; k += 2u) {
            uint8_t q0 = static_cast<uint8_t>(qd(rng));
            uint8_t q1 = static_cast<uint8_t>(qd(rng));
            w_fp4[n * (K / 2u) + (k / 2u)] = static_cast<uint8_t>(q0 | (q1 << 4u));
            fw[n * K + k] = fp4_lut[q0] * gscale;
            fw[n * K + k + 1u] = fp4_lut[q1] * gscale;
        }
    }
    auto bfp4 = mg_alloc_vec(w_fp4);
    auto bsc = mg_alloc_vec(w_sc);

    for (uint32_t M : m_cases) {
        std::vector<uint16_t> hx(M * K);
        std::vector<float> fx(M * K);
        for (size_t i = 0; i < fx.size(); ++i) {
            hx[i] = f32_to_bf16(ud(rng));
            fx[i] = bf16_to_f32(hx[i]);
        }
        auto bx = mg_alloc_vec(hx);

        for (int sc_mode = 0; sc_mode < 2; ++sc_mode) {
            const float out_mult = (sc_mode == 0) ? 0.196116135f : 1.0f;
            const float softcap = (sc_mode == 0) ? 20.0f : 0.0f;
            std::vector<float> ref(M * V, 0.0f);
            for (uint32_t m = 0; m < M; ++m) {
                for (uint32_t n = 0; n < V; ++n) {
                    float acc = 0.0f;
                    for (uint32_t k = 0; k < K; ++k) acc += fx[m * K + k] * fw[n * K + k];
                    ref[m * V + n] = acc;
                }
                ink::muse_glimmer_logit_softcap_cpu(ref.data() + m * V, static_cast<int>(V), out_mult, softcap);
            }
            auto bout = mg_alloc_zero(M * V * sizeof(float));
            TestMgLmHeadParams lp{M, V, K, gscale, out_mult, softcap};
            id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:p_lm16];
            [enc setBuffer:bx offset:0 atIndex:0];
            [enc setBuffer:bfp4 offset:0 atIndex:1];
            [enc setBuffer:bsc offset:0 atIndex:2];
            [enc setBuffer:bout offset:0 atIndex:3];
            [enc setBytes:&lp length:sizeof(lp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((V + 31u) / 32u, (M + 15u) / 16u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
            EXPECT_TRUE(g_ctx.run_cb(cb));
            const float* got = static_cast<const float*>(bout.contents);
            for (uint32_t i = 0; i < M * V; ++i) {
                const float tol = 0.08f + 0.02f * std::fabs(ref[i]);
                EXPECT_TRUE(std::fabs(got[i] - ref[i]) < tol);
            }
        }
    }
}

static void test_mg_nvfp4_gate_up_swiglu_mpp16_parity() {
    auto p_gu16 = g_ctx.pso("mg_nvfp4_gate_up_swiglu_mpp16");
    EXPECT_TRUE(p_gu16 != nil);
    if (p_gu16 == nil) return;

    static const float fp4_lut[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    const uint32_t I = 256u;
    const uint32_t K = 256u;
    const float gsg = 0.04f;
    const float gsu = 0.05f;
    const uint32_t m_cases[4] = {4u, 8u, 12u, 16u};

    std::mt19937 rng(4102);
    std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
    std::uniform_int_distribution<int> qd(0, 15);

    std::vector<uint8_t> wg_fp4(I * (K / 2u), 0u), wu_fp4(I * (K / 2u), 0u);
    std::vector<uint8_t> wg_sc(I * (K / 16u), 0x38u), wu_sc(I * (K / 16u), 0x38u);
    std::vector<float> fg(I * K, 0.0f), fu(I * K, 0.0f);
    for (uint32_t n = 0; n < I; ++n) {
        for (uint32_t k = 0; k < K; k += 2u) {
            uint8_t g0 = static_cast<uint8_t>(qd(rng)), g1 = static_cast<uint8_t>(qd(rng));
            uint8_t u0 = static_cast<uint8_t>(qd(rng)), u1 = static_cast<uint8_t>(qd(rng));
            wg_fp4[n * (K / 2u) + (k / 2u)] = static_cast<uint8_t>(g0 | (g1 << 4u));
            wu_fp4[n * (K / 2u) + (k / 2u)] = static_cast<uint8_t>(u0 | (u1 << 4u));
            fg[n * K + k] = fp4_lut[g0] * gsg;
            fg[n * K + k + 1u] = fp4_lut[g1] * gsg;
            fu[n * K + k] = fp4_lut[u0] * gsu;
            fu[n * K + k + 1u] = fp4_lut[u1] * gsu;
        }
    }
    auto bwg = mg_alloc_vec(wg_fp4), bsg = mg_alloc_vec(wg_sc);
    auto bwu = mg_alloc_vec(wu_fp4), bsu = mg_alloc_vec(wu_sc);

    for (uint32_t M : m_cases) {
        std::vector<uint16_t> hx(M * K);
        std::vector<float> fx(M * K);
        for (size_t i = 0; i < fx.size(); ++i) {
            hx[i] = f32_to_bf16(ud(rng));
            fx[i] = bf16_to_f32(hx[i]);
        }
        std::vector<float> ref(M * I, 0.0f);
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t n = 0; n < I; ++n) {
                float ga = 0.0f, ua = 0.0f;
                for (uint32_t k = 0; k < K; ++k) {
                    ga += fx[m * K + k] * fg[n * K + k];
                    ua += fx[m * K + k] * fu[n * K + k];
                }
                ref[m * I + n] = (ga / (1.0f + std::exp(-ga))) * ua;
            }
        }
        auto bx = mg_alloc_vec(hx);
        auto by = mg_alloc_zero(M * I * 2u);
        TestMgGateUpParams gup{M, I, K, gsg, gsu};
        id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:p_gu16];
        [enc setBuffer:bx offset:0 atIndex:0];
        [enc setBuffer:bwg offset:0 atIndex:1];
        [enc setBuffer:bsg offset:0 atIndex:2];
        [enc setBuffer:bwu offset:0 atIndex:3];
        [enc setBuffer:bsu offset:0 atIndex:4];
        [enc setBuffer:by offset:0 atIndex:5];
        [enc setBytes:&gup length:sizeof(gup) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((I + 31u) / 32u, (M + 15u) / 16u, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        EXPECT_TRUE(g_ctx.run_cb(cb));
        const uint16_t* got = static_cast<const uint16_t*>(by.contents);
        for (uint32_t i = 0; i < M * I; ++i) {
            const float tol = 0.12f + 0.025f * std::fabs(ref[i]);
            EXPECT_TRUE(std::fabs(bf16_to_f32(got[i]) - ref[i]) < tol);
        }
    }
}

static void test_mg_pinforge_nolu_single_and_batch_parity() {
    auto p_mu = g_ctx.pso("mg_pinforge_compute_mu_k");
    auto p_enc = g_ctx.pso("mg_pinforge_qk_norm_encode_kv");
    auto p_enc_b = g_ctx.pso("mg_pinforge_qk_norm_encode_kv_batch");
    auto p_sk = g_ctx.pso("mg_pinforge_attn_gated_splitk");
    auto p_sk_red = g_ctx.pso("mg_pinforge_attn_gated_splitk_reduce");
    auto p_bsk = g_ctx.pso("mg_pinforge_attn_gated_batch_splitk");
    auto p_bsk_red = g_ctx.pso("mg_pinforge_attn_gated_batch_splitk_reduce");
    EXPECT_TRUE(p_mu != nil && p_enc != nil && p_enc_b != nil &&
                p_sk != nil && p_sk_red != nil && p_bsk != nil && p_bsk_red != nil);
    if (p_mu == nil || p_enc == nil || p_enc_b == nil ||
        p_sk == nil || p_sk_red == nil || p_bsk == nil || p_bsk_red == nil) {
        return;
    }

    const auto budget = ink::pinforge_kv_memory_budget(13u, 16u, 262144u, 2u, 128u);
    EXPECT_TRUE(budget.ratio_vs_bf16 > 7.5);
    EXPECT_TRUE(budget.total_bytes < 8ull * 1024ull * 1024ull * 1024ull);

    const uint32_t Hq = 32u;
    const uint32_t Hkv = 2u;
    const uint32_t HD = 128u;
    const uint32_t n_slots = 2u;
    const uint32_t kv_cap = 128u;
    const uint64_t slot_tok_stride = static_cast<uint64_t>(kv_cap) * static_cast<uint64_t>(Hkv);
    const uint32_t T_prefill = 64u;
    const float eps = 1e-5f;
    const float qk_scale = 3.87f;
    const uint32_t n_splits = 4u;

    std::mt19937 rng(4103);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    auto b_k_i2 = mg_alloc_zero(n_slots * slot_tok_stride * 32u);
    auto b_v_i2 = mg_alloc_zero(n_slots * slot_tok_stride * 32u);
    auto b_k_sc = mg_alloc_zero(n_slots * slot_tok_stride * sizeof(uint16_t));
    auto b_v_sc = mg_alloc_zero(n_slots * slot_tok_stride * sizeof(uint16_t));
    auto b_mu_k = mg_alloc_zero(n_slots * Hkv * HD * sizeof(uint16_t));

    std::vector<std::vector<float>> slot_k_norm(n_slots);
    std::vector<std::vector<float>> slot_v_raw(n_slots);
    std::vector<std::vector<uint16_t>> slot_mu_ref(n_slots, std::vector<uint16_t>(Hkv * HD, 0u));

    for (uint32_t sid = 0; sid < n_slots; ++sid) {
        std::vector<float> q_f(T_prefill * Hq * HD), g_f(T_prefill * Hq * HD);
        std::vector<float> k_f(T_prefill * Hkv * HD), v_f(T_prefill * Hkv * HD);
        std::vector<uint16_t> q_h(q_f.size()), g_h(g_f.size()), k_h(k_f.size()), v_h(v_f.size());
        std::vector<float> dc_bias(Hkv * HD);
        for (size_t i = 0; i < dc_bias.size(); ++i) dc_bias[i] = nd(rng) * 2.5f;
        for (uint32_t t = 0; t < T_prefill; ++t) {
            for (uint32_t h = 0; h < Hq; ++h) {
                for (uint32_t d = 0; d < HD; ++d) {
                    size_t idx = (t * Hq + h) * HD + d;
                    q_h[idx] = f32_to_bf16(nd(rng) * 0.5f);
                    q_f[idx] = bf16_to_f32(q_h[idx]);
                    g_h[idx] = f32_to_bf16(nd(rng) * 0.5f);
                    g_f[idx] = bf16_to_f32(g_h[idx]);
                }
            }
            for (uint32_t kh = 0; kh < Hkv; ++kh) {
                for (uint32_t d = 0; d < HD; ++d) {
                    size_t idx = (t * Hkv + kh) * HD + d;
                    k_h[idx] = f32_to_bf16(nd(rng) * 0.6f + dc_bias[kh * HD + d]);
                    k_f[idx] = bf16_to_f32(k_h[idx]);
                    v_h[idx] = f32_to_bf16(nd(rng) * 0.5f);
                    v_f[idx] = bf16_to_f32(v_h[idx]);
                }
            }
        }

        slot_k_norm[sid].resize(T_prefill * Hkv * HD);
        slot_v_raw[sid] = v_f;
        std::vector<float> q_norm_ref(T_prefill * Hq * HD);
        for (uint32_t t = 0; t < T_prefill; ++t) {
            ink::muse_glimmer_qk_norm_cpu(
                q_f.data() + t * Hq * HD, k_f.data() + t * Hkv * HD,
                q_norm_ref.data() + t * Hq * HD, slot_k_norm[sid].data() + t * Hkv * HD,
                static_cast<int>(Hq), static_cast<int>(Hkv), static_cast<int>(HD), eps, qk_scale);
        }
        for (uint32_t kh = 0; kh < Hkv; ++kh) {
            std::vector<float> kh_rows(T_prefill * HD);
            for (uint32_t t = 0; t < T_prefill; ++t) {
                std::memcpy(kh_rows.data() + t * HD, slot_k_norm[sid].data() + (t * Hkv + kh) * HD, HD * sizeof(float));
            }
            ink::pinforge_compute_channel_mean_f16(kh_rows.data(), T_prefill, slot_mu_ref[sid].data() + kh * HD);
        }

        auto bq = mg_alloc_vec(q_h);
        auto bg = mg_alloc_vec(g_h);
        auto bk = mg_alloc_vec(k_h);
        auto bv = mg_alloc_vec(v_h);
        auto bqb = mg_alloc_zero(T_prefill * Hq * sizeof(float));
        auto bpart_ml = mg_alloc_zero(T_prefill * Hq * n_splits * 2u * sizeof(float));
        auto bpart_o = mg_alloc_zero(T_prefill * Hq * n_splits * HD * sizeof(float));
        auto bout = mg_alloc_zero(T_prefill * Hq * HD * 2u);

        TestMgPinForgeEncodeParams ep{T_prefill, 0u, Hq, Hkv, HD, kv_cap, sid, slot_tok_stride, eps, qk_scale};
        TestMgPinForgeAttnParams ap{T_prefill, 0u, Hq, Hkv, HD, kv_cap, sid, slot_tok_stride, n_splits};

        id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:p_mu];
        [enc setBuffer:bk offset:0 atIndex:0];
        [enc setBuffer:b_mu_k offset:0 atIndex:1];
        [enc setBytes:&ep length:sizeof(ep) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(Hkv, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        [enc setComputePipelineState:p_enc];
        [enc setBuffer:bq offset:0 atIndex:0];
        [enc setBuffer:bk offset:0 atIndex:1];
        [enc setBuffer:bv offset:0 atIndex:2];
        [enc setBuffer:b_mu_k offset:0 atIndex:3];
        [enc setBuffer:b_k_i2 offset:0 atIndex:4];
        [enc setBuffer:b_v_i2 offset:0 atIndex:5];
        [enc setBuffer:b_k_sc offset:0 atIndex:6];
        [enc setBuffer:b_v_sc offset:0 atIndex:7];
        [enc setBuffer:bqb offset:0 atIndex:8];
        [enc setBytes:&ep length:sizeof(ep) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(Hq + Hkv, T_prefill, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        [enc setComputePipelineState:p_sk];
        [enc setBuffer:bq offset:0 atIndex:0];
        [enc setBuffer:bqb offset:0 atIndex:1];
        [enc setBuffer:b_k_i2 offset:0 atIndex:2];
        [enc setBuffer:b_v_i2 offset:0 atIndex:3];
        [enc setBuffer:b_k_sc offset:0 atIndex:4];
        [enc setBuffer:b_v_sc offset:0 atIndex:5];
        [enc setBuffer:bpart_ml offset:0 atIndex:6];
        [enc setBuffer:bpart_o offset:0 atIndex:7];
        [enc setBytes:&ap length:sizeof(ap) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(Hq / 4u, T_prefill, n_splits) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:p_sk_red];
        [enc setBuffer:bg offset:0 atIndex:0];
        [enc setBuffer:bpart_ml offset:0 atIndex:1];
        [enc setBuffer:bpart_o offset:0 atIndex:2];
        [enc setBuffer:bout offset:0 atIndex:3];
        [enc setBytes:&ap length:sizeof(ap) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(Hq, T_prefill, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [enc endEncoding];
        EXPECT_TRUE(g_ctx.run_cb(cb));

        const uint16_t* got_mu = static_cast<const uint16_t*>(b_mu_k.contents) + sid * Hkv * HD;
        for (uint32_t i = 0; i < Hkv * HD; ++i) {
            float gm = ink::pinforge_f16_to_f32(got_mu[i]);
            float rm = ink::pinforge_f16_to_f32(slot_mu_ref[sid][i]);
            EXPECT_TRUE(std::fabs(gm - rm) < 2e-2f);
        }

        const uint16_t* got_out = static_cast<const uint16_t*>(bout.contents);
        const uint8_t* gpu_k_i2 = static_cast<const uint8_t*>(b_k_i2.contents);
        const uint8_t* gpu_v_i2 = static_cast<const uint8_t*>(b_v_i2.contents);
        const uint16_t* gpu_k_sc = static_cast<const uint16_t*>(b_k_sc.contents);
        const uint16_t* gpu_v_sc = static_cast<const uint16_t*>(b_v_sc.contents);

        const uint32_t check_t = T_prefill - 1u;
        const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(HD));
        double dot_ref = 0.0, n_got = 0.0, n_ref = 0.0;
        double dot_exact = 0.0, n_exact = 0.0;
        for (uint32_t h = 0; h < Hq; ++h) {
            const uint32_t kh = h / (Hq / Hkv);
            float q_rot[128];
            const float* qn = q_norm_ref.data() + (check_t * Hq + h) * HD;
            ink::pinforge_rotate128(qn, q_rot);
            float q_mu = 0.0f;
            for (uint32_t d = 0; d < HD; ++d) {
                q_mu += qn[d] * ink::pinforge_f16_to_f32(got_mu[kh * HD + d]);
            }
            std::vector<float> scores(check_t + 1u), scores_ex(check_t + 1u);
            float smax = -1e30f, smax_ex = -1e30f;
            for (uint32_t t = 0; t <= check_t; ++t) {
                uint64_t tok_idx = sid * slot_tok_stride + static_cast<uint64_t>(t) * Hkv + kh;
                float s = ink::pinforge_dot_nolu_rotated_128(
                    q_rot, gpu_k_i2 + tok_idx * 32u, gpu_k_sc[tok_idx], q_mu) * inv_sqrt_d;
                scores[t] = s;
                if (s > smax) smax = s;
                float sex = 0.0f;
                const float* kn = slot_k_norm[sid].data() + (t * Hkv + kh) * HD;
                for (uint32_t d = 0; d < HD; ++d) sex += qn[d] * kn[d];
                sex *= inv_sqrt_d;
                scores_ex[t] = sex;
                if (sex > smax_ex) smax_ex = sex;
            }
            float ssum = 0.0f, ssum_ex = 0.0f;
            for (uint32_t t = 0; t <= check_t; ++t) {
                scores[t] = std::exp(scores[t] - smax);
                ssum += scores[t];
                scores_ex[t] = std::exp(scores_ex[t] - smax_ex);
                ssum_ex += scores_ex[t];
            }
            float o_rot[128] = {};
            float o_ex[128] = {};
            for (uint32_t t = 0; t <= check_t; ++t) {
                float p = scores[t] / ssum;
                float pex = scores_ex[t] / ssum_ex;
                uint64_t tok_idx = sid * slot_tok_stride + static_cast<uint64_t>(t) * Hkv + kh;
                float vdec[128];
                ink::pinforge_decode_nolu_rotated_128(gpu_v_i2 + tok_idx * 32u, gpu_v_sc[tok_idx], vdec);
                const float* vr = slot_v_raw[sid].data() + (t * Hkv + kh) * HD;
                for (uint32_t d = 0; d < HD; ++d) {
                    o_rot[d] += p * vdec[d];
                    o_ex[d] += pex * vr[d];
                }
            }
            float o_unrot[128];
            ink::pinforge_unrotate128(o_rot, o_unrot);
            float o_gated[128], o_ex_gated[128];
            const float* gr = g_f.data() + (check_t * Hq + h) * HD;
            ink::muse_glimmer_attn_gate_cpu(o_unrot, gr, o_gated, static_cast<int>(HD));
            ink::muse_glimmer_attn_gate_cpu(o_ex, gr, o_ex_gated, static_cast<int>(HD));
            const uint16_t* got_h = got_out + (check_t * Hq + h) * HD;
            for (uint32_t d = 0; d < HD; ++d) {
                float gv = bf16_to_f32(got_h[d]);
                EXPECT_TRUE(std::fabs(gv - o_gated[d]) < 4e-2f);
                dot_ref += static_cast<double>(gv) * static_cast<double>(o_gated[d]);
                n_got += static_cast<double>(gv) * static_cast<double>(gv);
                n_ref += static_cast<double>(o_gated[d]) * static_cast<double>(o_gated[d]);
                dot_exact += static_cast<double>(gv) * static_cast<double>(o_ex_gated[d]);
                n_exact += static_cast<double>(o_ex_gated[d]) * static_cast<double>(o_ex_gated[d]);
            }
        }
        double cos_ref = dot_ref / (std::sqrt(n_got * n_ref) + 1e-12);
        double cos_ex = dot_exact / (std::sqrt(n_got * n_exact) + 1e-12);
        EXPECT_TRUE(cos_ref > 0.998);
        EXPECT_TRUE(cos_ex > 0.70);
    }

    const uint32_t B = 2u;
    std::vector<int32_t> h_slots = {0, 1};
    std::vector<int32_t> h_pos = {static_cast<int32_t>(T_prefill), static_cast<int32_t>(T_prefill)};
    std::vector<float> bq_f(B * Hq * HD), bg_f(B * Hq * HD), bk_f(B * Hkv * HD), bv_f(B * Hkv * HD);
    std::vector<uint16_t> bq_h(bq_f.size()), bg_h(bg_f.size()), bk_h(bk_f.size()), bv_h(bv_f.size());
    for (size_t i = 0; i < bq_f.size(); ++i) {
        bq_h[i] = f32_to_bf16(nd(rng) * 0.5f);
        bq_f[i] = bf16_to_f32(bq_h[i]);
        bg_h[i] = f32_to_bf16(nd(rng) * 0.5f);
        bg_f[i] = bf16_to_f32(bg_h[i]);
    }
    for (size_t i = 0; i < bk_f.size(); ++i) {
        bk_h[i] = f32_to_bf16(nd(rng) * 0.6f);
        bk_f[i] = bf16_to_f32(bk_h[i]);
        bv_h[i] = f32_to_bf16(nd(rng) * 0.5f);
        bv_f[i] = bf16_to_f32(bv_h[i]);
    }

    auto b_slots = mg_alloc_vec(h_slots);
    auto b_pos = mg_alloc_vec(h_pos);
    auto bq = mg_alloc_vec(bq_h);
    auto bg = mg_alloc_vec(bg_h);
    auto bk = mg_alloc_vec(bk_h);
    auto bv = mg_alloc_vec(bv_h);
    auto bqb = mg_alloc_zero(B * Hq * sizeof(float));
    auto bpart_ml = mg_alloc_zero(B * Hq * n_splits * 2u * sizeof(float));
    auto bpart_o = mg_alloc_zero(B * Hq * n_splits * HD * sizeof(float));
    auto bout = mg_alloc_zero(B * Hq * HD * 2u);

    TestMgPinForgeEncodeParams bep{B, 0u, Hq, Hkv, HD, kv_cap, 0u, slot_tok_stride, eps, qk_scale};
    TestMgPinForgeAttnParams bap{B, 0u, Hq, Hkv, HD, kv_cap, 0u, slot_tok_stride, n_splits};

    id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:p_enc_b];
    [enc setBuffer:bq offset:0 atIndex:0];
    [enc setBuffer:bk offset:0 atIndex:1];
    [enc setBuffer:bv offset:0 atIndex:2];
    [enc setBuffer:b_mu_k offset:0 atIndex:3];
    [enc setBuffer:b_k_i2 offset:0 atIndex:4];
    [enc setBuffer:b_v_i2 offset:0 atIndex:5];
    [enc setBuffer:b_k_sc offset:0 atIndex:6];
    [enc setBuffer:b_v_sc offset:0 atIndex:7];
    [enc setBuffer:bqb offset:0 atIndex:8];
    [enc setBuffer:b_slots offset:0 atIndex:9];
    [enc setBuffer:b_pos offset:0 atIndex:10];
    [enc setBytes:&bep length:sizeof(bep) atIndex:11];
    [enc dispatchThreadgroups:MTLSizeMake(Hq + Hkv, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

    [enc setComputePipelineState:p_bsk];
    [enc setBuffer:bq offset:0 atIndex:0];
    [enc setBuffer:bqb offset:0 atIndex:1];
    [enc setBuffer:b_k_i2 offset:0 atIndex:2];
    [enc setBuffer:b_v_i2 offset:0 atIndex:3];
    [enc setBuffer:b_k_sc offset:0 atIndex:4];
    [enc setBuffer:b_v_sc offset:0 atIndex:5];
    [enc setBuffer:bpart_ml offset:0 atIndex:6];
    [enc setBuffer:bpart_o offset:0 atIndex:7];
    [enc setBuffer:b_slots offset:0 atIndex:8];
    [enc setBuffer:b_pos offset:0 atIndex:9];
    [enc setBytes:&bap length:sizeof(bap) atIndex:10];
    [enc dispatchThreadgroups:MTLSizeMake(Hq / 4u, B, n_splits) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [enc setComputePipelineState:p_bsk_red];
    [enc setBuffer:bg offset:0 atIndex:0];
    [enc setBuffer:bpart_ml offset:0 atIndex:1];
    [enc setBuffer:bpart_o offset:0 atIndex:2];
    [enc setBuffer:bout offset:0 atIndex:3];
    [enc setBytes:&bap length:sizeof(bap) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(Hq, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    [enc endEncoding];
    EXPECT_TRUE(g_ctx.run_cb(cb));

    const uint16_t* got_b_out = static_cast<const uint16_t*>(bout.contents);
    const uint8_t* gpu_k_i2 = static_cast<const uint8_t*>(b_k_i2.contents);
    const uint8_t* gpu_v_i2 = static_cast<const uint8_t*>(b_v_i2.contents);
    const uint16_t* gpu_k_sc = static_cast<const uint16_t*>(b_k_sc.contents);
    const uint16_t* gpu_v_sc = static_cast<const uint16_t*>(b_v_sc.contents);
    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(HD));

    for (uint32_t b = 0; b < B; ++b) {
        const uint32_t sid = static_cast<uint32_t>(h_slots[b]);
        const uint32_t pos = static_cast<uint32_t>(h_pos[b]);
        const uint16_t* got_mu = static_cast<const uint16_t*>(b_mu_k.contents) + sid * Hkv * HD;
        std::vector<float> q_norm(Hq * HD), k_norm(Hkv * HD);
        ink::muse_glimmer_qk_norm_cpu(
            bq_f.data() + b * Hq * HD, bk_f.data() + b * Hkv * HD,
            q_norm.data(), k_norm.data(),
            static_cast<int>(Hq), static_cast<int>(Hkv), static_cast<int>(HD), eps, qk_scale);
        double dot_ref = 0.0, n_got = 0.0, n_ref = 0.0;
        for (uint32_t h = 0; h < Hq; ++h) {
            const uint32_t kh = h / (Hq / Hkv);
            float q_rot[128];
            const float* qn = q_norm.data() + h * HD;
            ink::pinforge_rotate128(qn, q_rot);
            float q_mu = 0.0f;
            for (uint32_t d = 0; d < HD; ++d) {
                q_mu += qn[d] * ink::pinforge_f16_to_f32(got_mu[kh * HD + d]);
            }
            std::vector<float> scores(pos + 1u);
            float smax = -1e30f;
            for (uint32_t t = 0; t <= pos; ++t) {
                uint64_t tok_idx = sid * slot_tok_stride + static_cast<uint64_t>(t) * Hkv + kh;
                float s = ink::pinforge_dot_nolu_rotated_128(
                    q_rot, gpu_k_i2 + tok_idx * 32u, gpu_k_sc[tok_idx], q_mu) * inv_sqrt_d;
                scores[t] = s;
                if (s > smax) smax = s;
            }
            float ssum = 0.0f;
            for (uint32_t t = 0; t <= pos; ++t) {
                scores[t] = std::exp(scores[t] - smax);
                ssum += scores[t];
            }
            float o_rot[128] = {};
            for (uint32_t t = 0; t <= pos; ++t) {
                float p = scores[t] / ssum;
                uint64_t tok_idx = sid * slot_tok_stride + static_cast<uint64_t>(t) * Hkv + kh;
                float vdec[128];
                ink::pinforge_decode_nolu_rotated_128(gpu_v_i2 + tok_idx * 32u, gpu_v_sc[tok_idx], vdec);
                for (uint32_t d = 0; d < HD; ++d) o_rot[d] += p * vdec[d];
            }
            float o_unrot[128], o_gated[128];
            ink::pinforge_unrotate128(o_rot, o_unrot);
            ink::muse_glimmer_attn_gate_cpu(o_unrot, bg_f.data() + (b * Hq + h) * HD, o_gated, static_cast<int>(HD));
            const uint16_t* got_h = got_b_out + (b * Hq + h) * HD;
            for (uint32_t d = 0; d < HD; ++d) {
                float gv = bf16_to_f32(got_h[d]);
                EXPECT_TRUE(std::fabs(gv - o_gated[d]) < 4e-2f);
                dot_ref += static_cast<double>(gv) * static_cast<double>(o_gated[d]);
                n_got += static_cast<double>(gv) * static_cast<double>(gv);
                n_ref += static_cast<double>(o_gated[d]) * static_cast<double>(o_gated[d]);
            }
        }
        double cos_ref = dot_ref / (std::sqrt(n_got * n_ref) + 1e-12);
        EXPECT_TRUE(cos_ref > 0.998);
    }
}

static void run_all() {
    run_test("mg_nvfp4_lm_head_mpp16_parity", test_mg_nvfp4_lm_head_mpp16_parity);
    run_test("mg_nvfp4_gate_up_swiglu_mpp16_parity", test_mg_nvfp4_gate_up_swiglu_mpp16_parity);
    run_test("mg_pinforge_nolu_single_and_batch_parity", test_mg_pinforge_nolu_single_and_batch_parity);
}

}
