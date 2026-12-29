#include "models/dory2/reference.hpp"

namespace dory2_metal_test {

struct Dory2ConvParams {
    uint32_t T, C, K, is_batch, slot_stride;
};

struct Dory2GdpParams {
    uint32_t T, M, H, HV, K, V, is_batch, slot_stride;
};

struct Dory2GroupNormParams {
    uint32_t T, D, group_size;
    float eps;
};

struct Dory2LinearParams {
    uint32_t T, N, K, has_bias, apply_relu2, out_fp32;
    float scale2;
    uint32_t out_stride, out_col_off, has_gate, add_residual;
};

inline void run_all() {
    run_test("dory2_metal_gdp_conv1d_and_recurrence_parity", []() {
        const uint32_t T = 3, M = 3, H = 8, HV = 96, K = 64, V = 32, CK = 4;
        const uint32_t vdim = HV * V;
        const uint32_t kdim = H * K;
        const uint32_t C = M * vdim + (M + 1) * kdim;

        std::vector<float> x_f(T * C), w_f(C * CK), b_f(T * M * HV), a_f(T * HV);
        std::vector<float> A_log(HV), dt_bias(HV);
        for (size_t i = 0; i < x_f.size(); ++i) x_f[i] = ink::dory2_bf16_to_f32(ink::dory2_f32_to_bf16(std::sin(0.013f * float(i + 1)) * 0.25f));
        for (size_t i = 0; i < w_f.size(); ++i) w_f[i] = ink::dory2_bf16_to_f32(ink::dory2_f32_to_bf16(std::cos(0.019f * float(i + 1)) * 0.3f));
        for (size_t i = 0; i < b_f.size(); ++i) b_f[i] = ink::dory2_bf16_to_f32(ink::dory2_f32_to_bf16(-0.2f + 0.05f * float(i % 9)));
        for (size_t i = 0; i < a_f.size(); ++i) a_f[i] = ink::dory2_bf16_to_f32(ink::dory2_f32_to_bf16(0.1f * float(int(i % 7) - 3)));
        for (uint32_t i = 0; i < HV; ++i) {
            A_log[i] = -0.4f + 0.01f * float(i);
            dt_bias[i] = 0.2f;
        }

        std::vector<float> conv_state_ref((CK - 1) * C, 0.0f);
        std::vector<float> conv_out_ref(T * C, 0.0f);
        ink::dory2_causal_conv1d_silu_ref(x_f.data(), w_f.data(), conv_state_ref.data(), conv_out_ref.data(), T, C, CK);
        for (float& v : conv_out_ref) v = ink::dory2_bf16_to_f32(ink::dory2_f32_to_bf16(v));

        std::vector<float> ssm_ref(HV * V * K, 0.0f);
        std::vector<float> out_ref(T * vdim, 0.0f);
        for (uint32_t t = 0; t < T; ++t) {
            ink::dory2_gdp_step_ref(
                conv_out_ref.data() + size_t(t) * C, b_f.data() + size_t(t) * M * HV,
                a_f.data() + size_t(t) * HV, A_log.data(), dt_bias.data(),
                ssm_ref.data(), out_ref.data() + size_t(t) * vdim, M, H, HV, K, V);
        }

        auto to_bf = [](const std::vector<float>& src) {
            std::vector<uint16_t> dst(src.size());
            for (size_t i = 0; i < src.size(); ++i) dst[i] = ink::dory2_f32_to_bf16(src[i]);
            return dst;
        };
        auto x_bf = to_bf(x_f), w_bf = to_bf(w_f), b_bf = to_bf(b_f), a_bf = to_bf(a_f);

        id<MTLBuffer> b_x = g_ctx.buf(x_bf.size() * 2); std::memcpy(b_x.contents, x_bf.data(), x_bf.size() * 2);
        id<MTLBuffer> b_w = g_ctx.buf(w_bf.size() * 2); std::memcpy(b_w.contents, w_bf.data(), w_bf.size() * 2);
        id<MTLBuffer> b_cs = g_ctx.buf((CK - 1) * C * 2); std::memset(b_cs.contents, 0, (CK - 1) * C * 2);
        id<MTLBuffer> b_co = g_ctx.buf(T * C * 2);
        id<MTLBuffer> b_b = g_ctx.buf(b_bf.size() * 2); std::memcpy(b_b.contents, b_bf.data(), b_bf.size() * 2);
        id<MTLBuffer> b_a = g_ctx.buf(a_bf.size() * 2); std::memcpy(b_a.contents, a_bf.data(), a_bf.size() * 2);
        id<MTLBuffer> b_al = g_ctx.buf(HV * 4); std::memcpy(b_al.contents, A_log.data(), HV * 4);
        id<MTLBuffer> b_dt = g_ctx.buf(HV * 4); std::memcpy(b_dt.contents, dt_bias.data(), HV * 4);
        id<MTLBuffer> b_ssm = g_ctx.buf(HV * V * K * 4); std::memset(b_ssm.contents, 0, HV * V * K * 4);
        id<MTLBuffer> b_out = g_ctx.buf(T * vdim * 2);
        id<MTLBuffer> b_dum = g_ctx.buf(16);

        id<MTLComputePipelineState> p_conv = g_ctx.pso("dory2_gdp_conv1d_silu");
        id<MTLComputePipelineState> p_rec = g_ctx.pso("dory2_gdp_recurrence");
        id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        Dory2ConvParams cp{T, C, CK, 0u, 0u};
        [enc setComputePipelineState:p_conv];
        [enc setBuffer:b_x offset:0 atIndex:0];
        [enc setBuffer:b_w offset:0 atIndex:1];
        [enc setBuffer:b_cs offset:0 atIndex:2];
        [enc setBuffer:b_co offset:0 atIndex:3];
        [enc setBuffer:b_dum offset:0 atIndex:4];
        [enc setBytes:&cp length:sizeof(cp) atIndex:5];
        [enc dispatchThreads:MTLSizeMake(C, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        Dory2GdpParams gp{T, M, H, HV, K, V, 0u, 0u};
        [enc setComputePipelineState:p_rec];
        [enc setBuffer:b_co offset:0 atIndex:0];
        [enc setBuffer:b_b offset:0 atIndex:1];
        [enc setBuffer:b_a offset:0 atIndex:2];
        [enc setBuffer:b_al offset:0 atIndex:3];
        [enc setBuffer:b_dt offset:0 atIndex:4];
        [enc setBuffer:b_ssm offset:0 atIndex:5];
        [enc setBuffer:b_out offset:0 atIndex:6];
        [enc setBuffer:b_dum offset:0 atIndex:7];
        [enc setBytes:&gp length:sizeof(gp) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(HV, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        EXPECT_TRUE(g_ctx.run_cb(cb));

        const uint16_t* got = (const uint16_t*)b_out.contents;
        float max_err = 0.0f;
        for (size_t i = 0; i < out_ref.size(); ++i) {
            float d = std::fabs(ink::dory2_bf16_to_f32(got[i]) - out_ref[i]);
            if (d > max_err) max_err = d;
        }
        EXPECT_TRUE(max_err < 2e-3f);
    });

    run_test("dory2_metal_gated_group_rmsnorm_and_quant_linear_parity", []() {
        const uint32_t T = 2, D = 3072, G = 384;
        std::vector<float> x_f(T * D), z_f(T * D), w_f(D), ref(T * D);
        for (size_t i = 0; i < x_f.size(); ++i) {
            x_f[i] = ink::dory2_bf16_to_f32(ink::dory2_f32_to_bf16(std::sin(0.017f * float(i + 1))));
            z_f[i] = ink::dory2_bf16_to_f32(ink::dory2_f32_to_bf16(std::cos(0.011f * float(i + 1))));
        }
        for (uint32_t i = 0; i < D; ++i) w_f[i] = ink::dory2_bf16_to_f32(ink::dory2_f32_to_bf16(0.9f + 0.0001f * float(i)));
        ink::dory2_gated_group_rms_norm_ref(x_f.data(), z_f.data(), w_f.data(), ref.data(), T, D, G, 1e-5f);

        auto to_bf = [](const std::vector<float>& src) {
            std::vector<uint16_t> dst(src.size());
            for (size_t i = 0; i < src.size(); ++i) dst[i] = ink::dory2_f32_to_bf16(src[i]);
            return dst;
        };
        auto x_bf = to_bf(x_f), z_bf = to_bf(z_f), w_bf = to_bf(w_f);
        id<MTLBuffer> bx = g_ctx.buf(x_bf.size() * 2); std::memcpy(bx.contents, x_bf.data(), x_bf.size() * 2);
        id<MTLBuffer> bz = g_ctx.buf(z_bf.size() * 2); std::memcpy(bz.contents, z_bf.data(), z_bf.size() * 2);
        id<MTLBuffer> bw = g_ctx.buf(w_bf.size() * 2); std::memcpy(bw.contents, w_bf.data(), w_bf.size() * 2);
        id<MTLBuffer> bo = g_ctx.buf(T * D * 2);

        id<MTLComputePipelineState> p_gn = g_ctx.pso("dory2_gdp_gated_group_rmsnorm");
        id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        Dory2GroupNormParams gnp{T, D, G, 1e-5f};
        [enc setComputePipelineState:p_gn];
        [enc setBuffer:bx offset:0 atIndex:0];
        [enc setBuffer:bz offset:0 atIndex:1];
        [enc setBuffer:bw offset:0 atIndex:2];
        [enc setBuffer:bo offset:0 atIndex:3];
        [enc setBytes:&gnp length:sizeof(gnp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(D / G, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        EXPECT_TRUE(g_ctx.run_cb(cb));

        const uint16_t* got = (const uint16_t*)bo.contents;
        float max_err = 0.0f;
        for (size_t i = 0; i < ref.size(); ++i) {
            float d = std::fabs(ink::dory2_bf16_to_f32(got[i]) - ref[i]);
            if (d > max_err) max_err = d;
        }
        EXPECT_TRUE(max_err < 2e-2f);
    });

    run_test("dory2_metal_mpp_prefill_and_fused_linear_parity", []() {
        const uint32_t T = 37, N = 128, K = 128;
        auto to_bf = [](const std::vector<float>& src) {
            std::vector<uint16_t> dst(src.size());
            for (size_t i = 0; i < src.size(); ++i) dst[i] = ink::dory2_f32_to_bf16(src[i]);
            return dst;
        };
        std::vector<float> x_f(T * K), w_bf_f(N * K), gate_f(N), res_f(T * N);
        for (size_t i = 0; i < x_f.size(); ++i) x_f[i] = ink::dory2_bf16_to_f32(ink::dory2_f32_to_bf16(std::sin(0.017f * float(i + 1)) * 0.5f));
        for (size_t i = 0; i < w_bf_f.size(); ++i) w_bf_f[i] = ink::dory2_bf16_to_f32(ink::dory2_f32_to_bf16(std::cos(0.013f * float(i + 1)) * 0.4f));
        for (uint32_t i = 0; i < N; ++i) gate_f[i] = ink::dory2_bf16_to_f32(ink::dory2_f32_to_bf16(0.5f + 0.003f * float(i)));
        for (size_t i = 0; i < res_f.size(); ++i) res_f[i] = ink::dory2_bf16_to_f32(ink::dory2_f32_to_bf16(0.1f * std::sin(0.029f * float(i + 1))));

        std::vector<uint8_t> mx_w(N * K), mx_s(N * (K / 32));
        for (size_t i = 0; i < mx_w.size(); ++i) mx_w[i] = static_cast<uint8_t>(((i & 1u) << 7u) | (0x28u + (i * 7u) % 24u));
        for (size_t i = 0; i < mx_s.size(); ++i) mx_s[i] = static_cast<uint8_t>(125 + (i % 3));
        std::vector<float> mx_wf(N * K);
        ink::dory2_dequant_mxfp8(mx_w.data(), mx_s.data(), mx_wf.data(), N, K);

        std::vector<uint8_t> fp4_w(N * (K / 2)), fp4_s(N * (K / 16));
        for (size_t i = 0; i < fp4_w.size(); ++i) fp4_w[i] = static_cast<uint8_t>((i * 53 + 7) & 0xFF);
        for (size_t i = 0; i < fp4_s.size(); ++i) fp4_s[i] = static_cast<uint8_t>(0x34 + (i % 5));
        const float sc2 = 0.25f;
        std::vector<float> fp4_wf(N * K);
        ink::dory2_dequant_nvfp4(fp4_w.data(), fp4_s.data(), sc2, fp4_wf.data(), N, K);

        auto x_bf = to_bf(x_f), w_bf = to_bf(w_bf_f), g_bf = to_bf(gate_f), r_bf = to_bf(res_f);
        id<MTLBuffer> bx = g_ctx.buf(x_bf.size() * 2); std::memcpy(bx.contents, x_bf.data(), x_bf.size() * 2);
        id<MTLBuffer> bw_bf = g_ctx.buf(w_bf.size() * 2); std::memcpy(bw_bf.contents, w_bf.data(), w_bf.size() * 2);
        id<MTLBuffer> bmx_w = g_ctx.buf(mx_w.size()); std::memcpy(bmx_w.contents, mx_w.data(), mx_w.size());
        id<MTLBuffer> bmx_s = g_ctx.buf(mx_s.size()); std::memcpy(bmx_s.contents, mx_s.data(), mx_s.size());
        id<MTLBuffer> bfp4_w = g_ctx.buf(fp4_w.size()); std::memcpy(bfp4_w.contents, fp4_w.data(), fp4_w.size());
        id<MTLBuffer> bfp4_s = g_ctx.buf(fp4_s.size()); std::memcpy(bfp4_s.contents, fp4_s.data(), fp4_s.size());
        id<MTLBuffer> bg = g_ctx.buf(g_bf.size() * 2); std::memcpy(bg.contents, g_bf.data(), g_bf.size() * 2);
        id<MTLBuffer> by_bf = g_ctx.buf(T * N * 2); std::memcpy(by_bf.contents, r_bf.data(), r_bf.size() * 2);
        id<MTLBuffer> by_mx = g_ctx.buf(T * N * 2);
        id<MTLBuffer> by_fp4 = g_ctx.buf(T * N * 2);
        id<MTLBuffer> bdum = g_ctx.buf(64);

        id<MTLComputePipelineState> p_bf = g_ctx.pso("dory2_bf16_gemm_mpp");
        id<MTLComputePipelineState> p_mx = g_ctx.pso("dory2_mxfp8_linear_mpp");
        id<MTLComputePipelineState> p_fp4 = g_ctx.pso("dory2_nvfp4_linear_mpp");
        id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        Dory2LinearParams lp_bf{T, N, K, 0u, 0u, 0u, 1.0f, N, 0u, 1u, 1u};
        [enc setComputePipelineState:p_bf];
        [enc setBuffer:bx offset:0 atIndex:0];
        [enc setBuffer:bw_bf offset:0 atIndex:1];
        [enc setBuffer:bdum offset:0 atIndex:2];
        [enc setBuffer:by_bf offset:0 atIndex:3];
        [enc setBuffer:bdum offset:0 atIndex:4];
        [enc setBytes:&lp_bf length:sizeof(lp_bf) atIndex:5];
        [enc setBuffer:bg offset:0 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((N + 63) / 64, (T + 31) / 32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        Dory2LinearParams lp_mx{T, N, K, 0u, 0u, 0u, 1.0f, N, 0u, 0u, 0u};
        [enc setComputePipelineState:p_mx];
        [enc setBuffer:bx offset:0 atIndex:0];
        [enc setBuffer:bmx_w offset:0 atIndex:1];
        [enc setBuffer:bmx_s offset:0 atIndex:2];
        [enc setBuffer:bdum offset:0 atIndex:3];
        [enc setBuffer:by_mx offset:0 atIndex:4];
        [enc setBuffer:bdum offset:0 atIndex:5];
        [enc setBytes:&lp_mx length:sizeof(lp_mx) atIndex:6];
        [enc setBuffer:bdum offset:0 atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake((N + 63) / 64, (T + 31) / 32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        Dory2LinearParams lp_fp4{T, N, K, 0u, 1u, 0u, sc2, N, 0u, 0u, 0u};
        [enc setComputePipelineState:p_fp4];
        [enc setBuffer:bx offset:0 atIndex:0];
        [enc setBuffer:bfp4_w offset:0 atIndex:1];
        [enc setBuffer:bfp4_s offset:0 atIndex:2];
        [enc setBuffer:bdum offset:0 atIndex:3];
        [enc setBuffer:by_fp4 offset:0 atIndex:4];
        [enc setBuffer:bdum offset:0 atIndex:5];
        [enc setBytes:&lp_fp4 length:sizeof(lp_fp4) atIndex:6];
        [enc setBuffer:bdum offset:0 atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake((N + 63) / 64, (T + 31) / 32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc endEncoding];
        EXPECT_TRUE(g_ctx.run_cb(cb));

        const uint16_t* got_bf = (const uint16_t*)by_bf.contents;
        const uint16_t* got_mx = (const uint16_t*)by_mx.contents;
        const uint16_t* got_fp4 = (const uint16_t*)by_fp4.contents;
        float err_bf = 0.0f, err_mx = 0.0f, err_fp4 = 0.0f;
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t n = 0; n < N; ++n) {
                float a_bf = 0.0f, a_mx = 0.0f, a_fp4 = 0.0f;
                for (uint32_t k = 0; k < K; ++k) {
                    float xv = x_f[t * K + k];
                    a_bf += xv * w_bf_f[n * K + k];
                    a_mx += xv * mx_wf[n * K + k];
                    a_fp4 += xv * fp4_wf[n * K + k];
                }
                float a_bf_q = ink::dory2_bf16_to_f32(ink::dory2_f32_to_bf16(a_bf));
                float ref_bf = res_f[t * N + n] + a_bf_q * gate_f[n];
                float ref_fp4 = std::max(a_fp4, 0.0f);
                ref_fp4 *= ref_fp4;
                err_bf = std::max(err_bf, std::fabs(ink::dory2_bf16_to_f32(got_bf[t * N + n]) - ref_bf));
                err_mx = std::max(err_mx, std::fabs(ink::dory2_bf16_to_f32(got_mx[t * N + n]) - a_mx));
                err_fp4 = std::max(err_fp4, std::fabs(ink::dory2_bf16_to_f32(got_fp4[t * N + n]) - ref_fp4));
            }
        }
        EXPECT_TRUE(err_bf < 8e-2f);
        EXPECT_TRUE(err_mx < 8e-2f);
        EXPECT_TRUE(err_fp4 < 8e-2f);
    });

    run_test("dory2_metal_gqa_splitk_long_context_parity", []() {
        struct Dory2AttnP {
            uint32_t T, n_q_heads, n_kv_heads, head_dim, start_pos, max_seq;
            float scale;
            uint32_t is_batch;
        };
        struct Dory2SplitKP {
            uint32_t T, n_q_heads, n_kv_heads, head_dim, start_pos, n_splits;
            float scale;
            uint32_t is_batch;
        };

        auto p_ref = g_ctx.pso("dory2_gqa_attn");
        auto p_sk = g_ctx.pso("dory2_gqa_attn_splitk");
        auto p_red = g_ctx.pso("dory2_gqa_attn_splitk_reduce");

        const uint32_t QH = 24, KVH = 8, HD = 128, start_pos = 1020, n_splits = 16;
        const uint32_t gqa_ratio = QH / KVH;
        const uint32_t max_T = 8;
        const uint32_t total_pos = start_pos + max_T;
        const uint32_t n_blocks = (total_pos + 63) / 64;
        const uint32_t kv_dim = KVH * HD;
        const uint32_t q_dim = QH * HD;

        std::vector<int32_t> bt(n_blocks);
        for (uint32_t b = 0; b < n_blocks; ++b) bt[b] = static_cast<int32_t>(n_blocks - 1 - b);

        std::vector<uint16_t> q_bf(max_T * q_dim);
        std::vector<uint16_t> k_bf(n_blocks * 64 * kv_dim);
        std::vector<uint16_t> v_bf(n_blocks * 64 * kv_dim);
        for (size_t i = 0; i < q_bf.size(); ++i) q_bf[i] = ink::dory2_f32_to_bf16(0.5f * std::sin(float(i) * 0.13f) + 0.35f);
        for (size_t i = 0; i < k_bf.size(); ++i) k_bf[i] = ink::dory2_f32_to_bf16(0.5f * std::cos(float(i) * 0.07f) + ((i % 17 == 0) ? 0.8f : 0.0f));
        for (size_t i = 0; i < v_bf.size(); ++i) v_bf[i] = ink::dory2_f32_to_bf16(0.6f * std::sin(float(i) * 0.11f + 0.5f) + 0.5f);

        id<MTLBuffer> bq = g_ctx.buf(q_bf.size() * sizeof(uint16_t), q_bf.data());
        id<MTLBuffer> bk = g_ctx.buf(k_bf.size() * sizeof(uint16_t), k_bf.data());
        id<MTLBuffer> bv = g_ctx.buf(v_bf.size() * sizeof(uint16_t), v_bf.data());
        id<MTLBuffer> bbt = g_ctx.buf(bt.size() * sizeof(int32_t), bt.data());
        id<MTLBuffer> bdum = g_ctx.buf(64);
        id<MTLBuffer> bo_ref = g_ctx.buf(max_T * q_dim * sizeof(uint16_t));
        id<MTLBuffer> bo_sk = g_ctx.buf(max_T * q_dim * sizeof(uint16_t));
        id<MTLBuffer> bpart_o = g_ctx.buf(max_T * QH * n_splits * HD * sizeof(float));
        id<MTLBuffer> bpart_ml = g_ctx.buf(max_T * QH * n_splits * 2 * sizeof(float));

        const uint32_t test_Ts[] = {1u, 3u, 4u, 8u};
        for (uint32_t T : test_Ts) {
            Dory2AttnP ap{T, QH, KVH, HD, start_pos, 4096, 1.0f / std::sqrt(float(HD)), 0u};
            Dory2SplitKP sp{T, QH, KVH, HD, start_pos, n_splits, 1.0f / std::sqrt(float(HD)), 0u};

            id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            [enc setComputePipelineState:p_ref];
            [enc setBuffer:bq offset:0 atIndex:0];
            [enc setBuffer:bk offset:0 atIndex:1];
            [enc setBuffer:bv offset:0 atIndex:2];
            [enc setBuffer:bo_ref offset:0 atIndex:3];
            [enc setBuffer:bbt offset:0 atIndex:4];
            [enc setBuffer:bdum offset:0 atIndex:5];
            [enc setBytes:&ap length:sizeof(ap) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(QH, T, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            uint32_t t_tile = std::max<uint32_t>(1u, std::min<uint32_t>(8u, 32u / gqa_ratio));
            uint32_t t_tiles = (T + t_tile - 1u) / t_tile;
            uint32_t tg_warps = gqa_ratio * std::min<uint32_t>(t_tile, T);
            EXPECT_TRUE(tg_warps * 32u <= 1024u);
            [enc setComputePipelineState:p_sk];
            [enc setBuffer:bq offset:0 atIndex:0];
            [enc setBuffer:bk offset:0 atIndex:1];
            [enc setBuffer:bv offset:0 atIndex:2];
            [enc setBuffer:bbt offset:0 atIndex:3];
            [enc setBuffer:bdum offset:0 atIndex:4];
            [enc setBuffer:bpart_o offset:0 atIndex:5];
            [enc setBuffer:bpart_ml offset:0 atIndex:6];
            [enc setBytes:&sp length:sizeof(sp) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(KVH, n_splits, t_tiles)
                 threadsPerThreadgroup:MTLSizeMake(tg_warps * 32u, 1, 1)];

            [enc setComputePipelineState:p_red];
            [enc setBuffer:bpart_o offset:0 atIndex:0];
            [enc setBuffer:bpart_ml offset:0 atIndex:1];
            [enc setBuffer:bo_sk offset:0 atIndex:2];
            [enc setBytes:&sp length:sizeof(sp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(QH, T, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            [enc endEncoding];
            EXPECT_TRUE(g_ctx.run_cb(cb));

            const uint16_t* r = (const uint16_t*)bo_ref.contents;
            const uint16_t* g = (const uint16_t*)bo_sk.contents;
            float max_err = 0.0f;
            float max_ref = 0.0f;
            for (size_t i = 0; i < T * q_dim; ++i) {
                float rv = ink::dory2_bf16_to_f32(r[i]);
                max_ref = std::max(max_ref, std::fabs(rv));
                max_err = std::max(max_err, std::fabs(rv - ink::dory2_bf16_to_f32(g[i])));
            }
            EXPECT_TRUE(max_ref > 0.25f);
            EXPECT_TRUE(max_err < 1e-2f);
        }
    });

    run_test("dory2_metal_fp8_kv_store_and_splitk_parity", []() {
        struct Dory2KvWriteP {
            uint32_t T, n_kv_heads, head_dim, start_pos, max_seq, is_batch;
        };
        struct Dory2AttnP {
            uint32_t T, n_q_heads, n_kv_heads, head_dim, start_pos, max_seq;
            float scale;
            uint32_t is_batch;
        };
        struct Dory2SplitKP {
            uint32_t T, n_q_heads, n_kv_heads, head_dim, start_pos, n_splits;
            float scale;
            uint32_t is_batch;
        };

        auto p_kw_bf = g_ctx.pso("dory2_kv_cache_write");
        auto p_kw_fp8 = g_ctx.pso("dory2_kv_cache_write_fp8");
        auto p_ref = g_ctx.pso("dory2_gqa_attn");
        auto p_attn_fp8 = g_ctx.pso("dory2_gqa_attn_fp8");
        auto p_sk_fp8 = g_ctx.pso("dory2_gqa_attn_splitk_fp8");
        auto p_red = g_ctx.pso("dory2_gqa_attn_splitk_reduce");
        auto p_prefill_fp8 = g_ctx.pso("dory2_gqa_attn_prefill_mpp_fp8");

        const uint32_t QH = 24, KVH = 8, HD = 128, n_splits = 16;
        const uint32_t gqa_ratio = QH / KVH;
        const uint32_t seq_len = 520;
        const uint32_t n_blocks = (seq_len + 63) / 64;
        const uint32_t kv_dim = KVH * HD;
        const uint32_t q_dim = QH * HD;

        std::vector<int32_t> bt(n_blocks);
        for (uint32_t b = 0; b < n_blocks; ++b) bt[b] = static_cast<int32_t>(n_blocks - 1 - b);

        std::vector<uint16_t> k_in(seq_len * kv_dim);
        std::vector<uint16_t> v_in(seq_len * kv_dim);
        std::vector<uint16_t> q_in(37 * q_dim);
        for (size_t i = 0; i < k_in.size(); ++i) k_in[i] = ink::dory2_f32_to_bf16(0.5f * std::cos(float(i) * 0.07f) + ((i % 19 == 0) ? 0.6f : 0.0f));
        for (size_t i = 0; i < v_in.size(); ++i) v_in[i] = ink::dory2_f32_to_bf16(0.6f * std::sin(float(i) * 0.11f + 0.3f) + 0.4f);
        for (size_t i = 0; i < q_in.size(); ++i) q_in[i] = ink::dory2_f32_to_bf16(0.5f * std::sin(float(i) * 0.13f) + 0.3f);

        id<MTLBuffer> bkin = g_ctx.buf(k_in.size() * sizeof(uint16_t), k_in.data());
        id<MTLBuffer> bvin = g_ctx.buf(v_in.size() * sizeof(uint16_t), v_in.data());
        id<MTLBuffer> bq = g_ctx.buf(q_in.size() * sizeof(uint16_t), q_in.data());
        id<MTLBuffer> bk_bf = g_ctx.buf(n_blocks * 64 * kv_dim * sizeof(uint16_t));
        id<MTLBuffer> bv_bf = g_ctx.buf(n_blocks * 64 * kv_dim * sizeof(uint16_t));
        id<MTLBuffer> bk_fp8 = g_ctx.buf(n_blocks * 64 * kv_dim * sizeof(uint8_t));
        id<MTLBuffer> bv_fp8 = g_ctx.buf(n_blocks * 64 * kv_dim * sizeof(uint8_t));
        id<MTLBuffer> bk_sc = g_ctx.buf(n_blocks * 64 * KVH * sizeof(float));
        id<MTLBuffer> bv_sc = g_ctx.buf(n_blocks * 64 * KVH * sizeof(float));
        id<MTLBuffer> bbt = g_ctx.buf(bt.size() * sizeof(int32_t), bt.data());
        id<MTLBuffer> bdum = g_ctx.buf(64);
        id<MTLBuffer> bo_ref = g_ctx.buf(37 * q_dim * sizeof(uint16_t));
        id<MTLBuffer> bo_fp8 = g_ctx.buf(37 * q_dim * sizeof(uint16_t));
        id<MTLBuffer> bo_sk = g_ctx.buf(4 * q_dim * sizeof(uint16_t));
        id<MTLBuffer> bo_pf = g_ctx.buf(37 * q_dim * sizeof(uint16_t));
        id<MTLBuffer> bpart_o = g_ctx.buf(4 * QH * n_splits * HD * sizeof(float));
        id<MTLBuffer> bpart_ml = g_ctx.buf(4 * QH * n_splits * 2 * sizeof(float));

        id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        Dory2KvWriteP kp{seq_len, KVH, HD, 0u, seq_len, 0u};
        [enc setComputePipelineState:p_kw_bf];
        [enc setBuffer:bkin offset:0 atIndex:0];
        [enc setBuffer:bvin offset:0 atIndex:1];
        [enc setBuffer:bk_bf offset:0 atIndex:2];
        [enc setBuffer:bv_bf offset:0 atIndex:3];
        [enc setBuffer:bbt offset:0 atIndex:4];
        [enc setBuffer:bdum offset:0 atIndex:5];
        [enc setBytes:&kp length:sizeof(kp) atIndex:6];
        [enc dispatchThreads:MTLSizeMake(kv_dim, seq_len, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:p_kw_fp8];
        [enc setBuffer:bkin offset:0 atIndex:0];
        [enc setBuffer:bvin offset:0 atIndex:1];
        [enc setBuffer:bk_fp8 offset:0 atIndex:2];
        [enc setBuffer:bv_fp8 offset:0 atIndex:3];
        [enc setBuffer:bk_sc offset:0 atIndex:4];
        [enc setBuffer:bv_sc offset:0 atIndex:5];
        [enc setBuffer:bbt offset:0 atIndex:6];
        [enc setBuffer:bdum offset:0 atIndex:7];
        [enc setBytes:&kp length:sizeof(kp) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(KVH, seq_len, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        const uint32_t T_dec = 4;
        const uint32_t start_dec = seq_len - T_dec;
        Dory2AttnP ap_dec{T_dec, QH, KVH, HD, start_dec, seq_len, 1.0f / std::sqrt(float(HD)), 0u};
        Dory2SplitKP sp_dec{T_dec, QH, KVH, HD, start_dec, n_splits, 1.0f / std::sqrt(float(HD)), 0u};

        [enc setComputePipelineState:p_ref];
        [enc setBuffer:bq offset:0 atIndex:0];
        [enc setBuffer:bk_bf offset:0 atIndex:1];
        [enc setBuffer:bv_bf offset:0 atIndex:2];
        [enc setBuffer:bo_ref offset:0 atIndex:3];
        [enc setBuffer:bbt offset:0 atIndex:4];
        [enc setBuffer:bdum offset:0 atIndex:5];
        [enc setBytes:&ap_dec length:sizeof(ap_dec) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(QH, T_dec, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        [enc setComputePipelineState:p_attn_fp8];
        [enc setBuffer:bq offset:0 atIndex:0];
        [enc setBuffer:bk_fp8 offset:0 atIndex:1];
        [enc setBuffer:bv_fp8 offset:0 atIndex:2];
        [enc setBuffer:bk_sc offset:0 atIndex:3];
        [enc setBuffer:bv_sc offset:0 atIndex:4];
        [enc setBuffer:bo_fp8 offset:0 atIndex:5];
        [enc setBuffer:bbt offset:0 atIndex:6];
        [enc setBuffer:bdum offset:0 atIndex:7];
        [enc setBytes:&ap_dec length:sizeof(ap_dec) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(QH, T_dec, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        [enc setComputePipelineState:p_sk_fp8];
        [enc setBuffer:bq offset:0 atIndex:0];
        [enc setBuffer:bk_fp8 offset:0 atIndex:1];
        [enc setBuffer:bv_fp8 offset:0 atIndex:2];
        [enc setBuffer:bk_sc offset:0 atIndex:3];
        [enc setBuffer:bv_sc offset:0 atIndex:4];
        [enc setBuffer:bbt offset:0 atIndex:5];
        [enc setBuffer:bdum offset:0 atIndex:6];
        [enc setBuffer:bpart_o offset:0 atIndex:7];
        [enc setBuffer:bpart_ml offset:0 atIndex:8];
        [enc setBytes:&sp_dec length:sizeof(sp_dec) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(KVH, n_splits, 1)
             threadsPerThreadgroup:MTLSizeMake(gqa_ratio * T_dec * 32u, 1, 1)];

        [enc setComputePipelineState:p_red];
        [enc setBuffer:bpart_o offset:0 atIndex:0];
        [enc setBuffer:bpart_ml offset:0 atIndex:1];
        [enc setBuffer:bo_sk offset:0 atIndex:2];
        [enc setBytes:&sp_dec length:sizeof(sp_dec) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(QH, T_dec, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        const uint32_t T_pf = 37;
        const uint32_t start_pf = seq_len - T_pf;
        Dory2AttnP ap_pf{T_pf, QH, KVH, HD, start_pf, seq_len, 1.0f / std::sqrt(float(HD)), 0u};
        [enc setComputePipelineState:p_prefill_fp8];
        [enc setBuffer:bq offset:0 atIndex:0];
        [enc setBuffer:bk_fp8 offset:0 atIndex:1];
        [enc setBuffer:bv_fp8 offset:0 atIndex:2];
        [enc setBuffer:bk_sc offset:0 atIndex:3];
        [enc setBuffer:bv_sc offset:0 atIndex:4];
        [enc setBuffer:bo_pf offset:0 atIndex:5];
        [enc setBytes:&ap_pf length:sizeof(ap_pf) atIndex:6];
        [enc setBuffer:bbt offset:0 atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(QH, (T_pf + 31u) / 32u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc endEncoding];
        EXPECT_TRUE(g_ctx.run_cb(cb));

        const uint16_t* r = (const uint16_t*)bo_ref.contents;
        const uint16_t* g_fp8 = (const uint16_t*)bo_fp8.contents;
        const uint16_t* g_sk = (const uint16_t*)bo_sk.contents;
        float max_err_fp8 = 0.0f, max_err_sk = 0.0f, max_sk_vs_fp8 = 0.0f;
        for (size_t i = 0; i < T_dec * q_dim; ++i) {
            float rv = ink::dory2_bf16_to_f32(r[i]);
            float fv = ink::dory2_bf16_to_f32(g_fp8[i]);
            float sv = ink::dory2_bf16_to_f32(g_sk[i]);
            max_err_fp8 = std::max(max_err_fp8, std::fabs(rv - fv));
            max_err_sk = std::max(max_err_sk, std::fabs(rv - sv));
            max_sk_vs_fp8 = std::max(max_sk_vs_fp8, std::fabs(fv - sv));
        }
        EXPECT_TRUE(max_err_fp8 < 4e-2f);
        EXPECT_TRUE(max_err_sk < 4e-2f);
        EXPECT_TRUE(max_sk_vs_fp8 < 1e-2f);

        id<MTLCommandBuffer> cb2 = [g_ctx.q commandBuffer];
        id<MTLComputeCommandEncoder> enc2 = [cb2 computeCommandEncoder];
        [enc2 setComputePipelineState:p_ref];
        [enc2 setBuffer:bq offset:0 atIndex:0];
        [enc2 setBuffer:bk_bf offset:0 atIndex:1];
        [enc2 setBuffer:bv_bf offset:0 atIndex:2];
        [enc2 setBuffer:bo_ref offset:0 atIndex:3];
        [enc2 setBuffer:bbt offset:0 atIndex:4];
        [enc2 setBuffer:bdum offset:0 atIndex:5];
        [enc2 setBytes:&ap_pf length:sizeof(ap_pf) atIndex:6];
        [enc2 dispatchThreadgroups:MTLSizeMake(QH, T_pf, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [enc2 endEncoding];
        EXPECT_TRUE(g_ctx.run_cb(cb2));

        const uint16_t* r_pf = (const uint16_t*)bo_ref.contents;
        const uint16_t* g_pf = (const uint16_t*)bo_pf.contents;
        float max_err_pf = 0.0f;
        for (size_t i = 0; i < T_pf * q_dim; ++i) {
            max_err_pf = std::max(max_err_pf, std::fabs(ink::dory2_bf16_to_f32(r_pf[i]) - ink::dory2_bf16_to_f32(g_pf[i])));
        }
        EXPECT_TRUE(max_err_pf < 4e-2f);
    });

    run_test("dory2_metal_gdp_wy_prefill_parity", []() {
        id<MTLComputePipelineState> p_prep = g_ctx.pso_opt("dory2_gdp_wy_prepare");
        id<MTLComputePipelineState> p_scan = g_ctx.pso_opt("dory2_gdp_wy_scan");
        id<MTLComputePipelineState> p_out = g_ctx.pso_opt("dory2_gdp_wy_output");
        if (!p_prep || !p_scan || !p_out) {
            return;
        }
        const uint32_t T = 37, M = 3, H = 8, HV = 96, K = 64, V = 32;
        const uint32_t n_chunks = (T + 15u) / 16u;
        const uint32_t vdim = HV * V;
        const uint32_t kdim = H * K;
        const uint32_t C = M * vdim + (M + 1u) * kdim;

        std::vector<uint16_t> conv_bf(T * C), b_bf(T * M * HV), a_bf(T * HV);
        std::vector<float> A_log(HV), dt_bias(HV), ssm_init(HV * V * K);
        for (size_t i = 0; i < conv_bf.size(); ++i) conv_bf[i] = ink::dory2_f32_to_bf16(std::sin(0.007f * float(i + 1)) * 0.2f);
        for (size_t i = 0; i < b_bf.size(); ++i) b_bf[i] = ink::dory2_f32_to_bf16(-0.3f + 0.08f * float(i % 11));
        for (size_t i = 0; i < a_bf.size(); ++i) a_bf[i] = ink::dory2_f32_to_bf16(0.15f * float(int(i % 9) - 4));
        for (uint32_t i = 0; i < HV; ++i) {
            A_log[i] = -0.5f + 0.008f * float(i);
            dt_bias[i] = 0.25f;
        }
        for (size_t i = 0; i < ssm_init.size(); ++i) ssm_init[i] = std::cos(0.003f * float(i + 1)) * 0.05f;

        id<MTLBuffer> b_co = g_ctx.buf(conv_bf.size() * 2); std::memcpy(b_co.contents, conv_bf.data(), conv_bf.size() * 2);
        id<MTLBuffer> b_b = g_ctx.buf(b_bf.size() * 2); std::memcpy(b_b.contents, b_bf.data(), b_bf.size() * 2);
        id<MTLBuffer> b_a = g_ctx.buf(a_bf.size() * 2); std::memcpy(b_a.contents, a_bf.data(), a_bf.size() * 2);
        id<MTLBuffer> b_al = g_ctx.buf(HV * 4); std::memcpy(b_al.contents, A_log.data(), HV * 4);
        id<MTLBuffer> b_dt = g_ctx.buf(HV * 4); std::memcpy(b_dt.contents, dt_bias.data(), HV * 4);
        id<MTLBuffer> b_ssm_ref = g_ctx.buf(ssm_init.size() * 4); std::memcpy(b_ssm_ref.contents, ssm_init.data(), ssm_init.size() * 4);
        id<MTLBuffer> b_ssm_wy = g_ctx.buf(ssm_init.size() * 4); std::memcpy(b_ssm_wy.contents, ssm_init.data(), ssm_init.size() * 4);
        id<MTLBuffer> b_out_ref = g_ctx.buf(T * vdim * 2);
        id<MTLBuffer> b_out_wy = g_ctx.buf(T * vdim * 2);
        id<MTLBuffer> b_u = g_ctx.buf(size_t(n_chunks) * HV * 48 * 32 * 2);
        id<MTLBuffer> b_w = g_ctx.buf(size_t(n_chunks) * HV * 48 * 64 * 2);
        id<MTLBuffer> b_kn = g_ctx.buf(size_t(n_chunks) * H * 48 * 64 * 2);
        id<MTLBuffer> b_g = g_ctx.buf(size_t(n_chunks) * HV * 16 * 4);
        id<MTLBuffer> b_sh = g_ctx.buf(size_t(n_chunks) * HV * 32 * 64 * 2);
        id<MTLBuffer> b_dum = g_ctx.buf(16);

        struct Dory2GdpWyParams { uint32_t T, H, HV, n_chunks; };
        Dory2GdpParams gp{T, M, H, HV, K, V, 0u, 0u};
        Dory2GdpWyParams wp{T, H, HV, n_chunks};

        id<MTLComputePipelineState> p_rec = g_ctx.pso("dory2_gdp_recurrence");
        id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        [enc setComputePipelineState:p_rec];
        [enc setBuffer:b_co offset:0 atIndex:0];
        [enc setBuffer:b_b offset:0 atIndex:1];
        [enc setBuffer:b_a offset:0 atIndex:2];
        [enc setBuffer:b_al offset:0 atIndex:3];
        [enc setBuffer:b_dt offset:0 atIndex:4];
        [enc setBuffer:b_ssm_ref offset:0 atIndex:5];
        [enc setBuffer:b_out_ref offset:0 atIndex:6];
        [enc setBuffer:b_dum offset:0 atIndex:7];
        [enc setBytes:&gp length:sizeof(gp) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(HV, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:p_prep];
        [enc setBuffer:b_co offset:0 atIndex:0];
        [enc setBuffer:b_b offset:0 atIndex:1];
        [enc setBuffer:b_a offset:0 atIndex:2];
        [enc setBuffer:b_al offset:0 atIndex:3];
        [enc setBuffer:b_dt offset:0 atIndex:4];
        [enc setBuffer:b_u offset:0 atIndex:5];
        [enc setBuffer:b_w offset:0 atIndex:6];
        [enc setBuffer:b_kn offset:0 atIndex:7];
        [enc setBuffer:b_g offset:0 atIndex:8];
        [enc setBytes:&wp length:sizeof(wp) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(n_chunks, HV, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:p_scan];
        [enc setBuffer:b_u offset:0 atIndex:0];
        [enc setBuffer:b_w offset:0 atIndex:1];
        [enc setBuffer:b_kn offset:0 atIndex:2];
        [enc setBuffer:b_g offset:0 atIndex:3];
        [enc setBuffer:b_ssm_wy offset:0 atIndex:4];
        [enc setBuffer:b_sh offset:0 atIndex:5];
        [enc setBytes:&wp length:sizeof(wp) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(HV, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:p_out];
        [enc setBuffer:b_co offset:0 atIndex:0];
        [enc setBuffer:b_u offset:0 atIndex:1];
        [enc setBuffer:b_kn offset:0 atIndex:2];
        [enc setBuffer:b_sh offset:0 atIndex:3];
        [enc setBuffer:b_g offset:0 atIndex:4];
        [enc setBuffer:b_out_wy offset:0 atIndex:5];
        [enc setBytes:&wp length:sizeof(wp) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(n_chunks, HV, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc endEncoding];
        EXPECT_TRUE(g_ctx.run_cb(cb));

        const uint16_t* o_ref = (const uint16_t*)b_out_ref.contents;
        const uint16_t* o_wy = (const uint16_t*)b_out_wy.contents;
        float max_out_err = 0.0f;
        for (size_t i = 0; i < size_t(T) * vdim; ++i) {
            max_out_err = std::max(max_out_err, std::fabs(ink::dory2_bf16_to_f32(o_ref[i]) - ink::dory2_bf16_to_f32(o_wy[i])));
        }
        const float* s_ref = (const float*)b_ssm_ref.contents;
        const float* s_wy = (const float*)b_ssm_wy.contents;
        float max_s_err = 0.0f;
        for (size_t i = 0; i < ssm_init.size(); ++i) {
            max_s_err = std::max(max_s_err, std::fabs(s_ref[i] - s_wy[i]));
        }
        EXPECT_TRUE(max_out_err < 3e-2f);
        EXPECT_TRUE(max_s_err < 3e-2f);
    });

    run_test("dory2_metal_mpp_64x64_gemm_parity", []() {
        id<MTLComputePipelineState> p_bf = g_ctx.pso_opt("dory2_bf16_gemm_mpp64");
        id<MTLComputePipelineState> p_fp8 = g_ctx.pso_opt("dory2_mxfp8_linear_mpp64");
        id<MTLComputePipelineState> p_fp4 = g_ctx.pso_opt("dory2_nvfp4_linear_mpp64");
        if (!p_bf || !p_fp8 || !p_fp4) return;

        const uint32_t T = 97, N = 192, K = 256;
        std::vector<uint16_t> x_bf(T * K), w_bf(N * K);
        for (size_t i = 0; i < x_bf.size(); ++i) x_bf[i] = ink::dory2_f32_to_bf16(std::sin(0.011f * float(i + 1)) * 0.5f);
        for (size_t i = 0; i < w_bf.size(); ++i) w_bf[i] = ink::dory2_f32_to_bf16(std::cos(0.013f * float(i + 1)) * 0.5f);

        std::vector<float> ref_bf(T * N, 0.0f);
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t n = 0; n < N; ++n) {
                float acc = 0.0f;
                for (uint32_t k = 0; k < K; ++k) {
                    acc += ink::dory2_bf16_to_f32(x_bf[t * K + k]) * ink::dory2_bf16_to_f32(w_bf[n * K + k]);
                }
                ref_bf[t * N + n] = acc;
            }
        }

        id<MTLBuffer> bx = g_ctx.buf(x_bf.size() * 2); std::memcpy(bx.contents, x_bf.data(), x_bf.size() * 2);
        id<MTLBuffer> bw = g_ctx.buf(w_bf.size() * 2); std::memcpy(bw.contents, w_bf.data(), w_bf.size() * 2);
        id<MTLBuffer> by = g_ctx.buf(T * N * 4);
        id<MTLBuffer> bdum = g_ctx.buf(16);

        Dory2LinearParams lp{T, N, K, 0u, 0u, 1u, 1.0f, N, 0u, 0u, 0u};
        id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:p_bf];
        [enc setBuffer:bx offset:0 atIndex:0];
        [enc setBuffer:bw offset:0 atIndex:1];
        [enc setBuffer:bdum offset:0 atIndex:2];
        [enc setBuffer:bdum offset:0 atIndex:3];
        [enc setBuffer:by offset:0 atIndex:4];
        [enc setBytes:&lp length:sizeof(lp) atIndex:5];
        [enc setBuffer:bdum offset:0 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, (T + 63u) / 64u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        EXPECT_TRUE(g_ctx.run_cb(cb));

        const float* got = (const float*)by.contents;
        float max_err = 0.0f;
        for (size_t i = 0; i < ref_bf.size(); ++i) max_err = std::max(max_err, std::fabs(got[i] - ref_bf[i]));
        EXPECT_TRUE(max_err < 2e-2f);
    });
}

}
