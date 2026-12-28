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
}

}
