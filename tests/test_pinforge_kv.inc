#include "pinforge_kv.hpp"
#include "config_file.hpp"
#include "metal/metal_smallbox.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

namespace pinforge_kv_tests {

static void test_algebraic_nolu_identity() {
    for (uint32_t idx = 0; idx < 4; ++idx) {
        float b1 = (idx >= 2u) ? 1.0f : -1.0f;
        float b2 = ((idx & 1u) != 0u) ? 1.0f : -1.0f;
        float nolu = ink::kPinForgeAlpha1 * b1 + ink::kPinForgeAlpha2 * b2;
        float ref = ink::kPinForgeLm2Centroids[idx];
        EXPECT_TRUE(std::fabs(nolu - ref) < 1e-6f);
    }

    EXPECT_TRUE(std::fabs(ink::kPinForgeLm2Thresholds[0] - (-0.9815988f)) < 1e-6f);
    EXPECT_TRUE(std::fabs(ink::kPinForgeLm2Thresholds[1] - 0.0f) < 1e-6f);
    EXPECT_TRUE(std::fabs(ink::kPinForgeLm2Thresholds[2] - 0.9815988f) < 1e-6f);
}

static void test_fwht128_orthogonality_and_inner_product() {
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    float x[128], y[128], rx[128], ry[128], ux[128];
    float dot_orig = 0.0f, norm_x = 0.0f;
    for (int i = 0; i < 128; ++i) {
        x[i] = nd(rng);
        y[i] = nd(rng);
        dot_orig += x[i] * y[i];
        norm_x += x[i] * x[i];
    }

    float h_copy[128];
    std::memcpy(h_copy, x, sizeof(x));
    ink::pinforge_fwht128_inplace(h_copy);
    ink::pinforge_fwht128_inplace(h_copy);
    for (int i = 0; i < 128; ++i) {
        EXPECT_TRUE(std::fabs(h_copy[i] - x[i]) < 1e-4f);
    }

    ink::pinforge_rotate128(x, rx);
    ink::pinforge_rotate128(y, ry);
    ink::pinforge_unrotate128(rx, ux);

    float dot_rot = 0.0f, norm_rx = 0.0f, max_err = 0.0f;
    for (int i = 0; i < 128; ++i) {
        dot_rot += rx[i] * ry[i];
        norm_rx += rx[i] * rx[i];
        max_err = std::max(max_err, std::fabs(ux[i] - x[i]));
    }
    EXPECT_TRUE(max_err < 1e-4f);
    EXPECT_TRUE(std::fabs(norm_rx - norm_x) < 1e-3f);
    EXPECT_TRUE(std::fabs(dot_rot - dot_orig) < 1e-3f);
}

static void test_pack_decode_nolu_and_dc_gain() {
    std::mt19937 rng(1337);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    constexpr size_t N = 128;
    std::vector<float> mu_true(128);
    for (int d = 0; d < 128; ++d) {
        mu_true[d] = nd(rng) * 14.1f;
    }

    std::vector<float> K(N * 128);
    for (size_t t = 0; t < N; ++t) {
        for (int d = 0; d < 128; ++d) {
            K[t * 128 + d] = mu_true[d] + nd(rng);
        }
    }

    uint16_t mu_f16[128];
    ink::pinforge_compute_channel_mean_f16(K.data(), N, mu_f16);

    double mse_centered = 0.0;
    double mse_uncentered = 0.0;
    for (size_t t = 0; t < N; ++t) {
        uint8_t pk_c[32], pk_u[32];
        uint16_t sc_c = 0, sc_u = 0;
        float dec_c[128], dec_u[128];

        ink::pinforge_encode_token_128(K.data() + t * 128, mu_f16, pk_c, &sc_c);
        ink::pinforge_decode_nolu_128(pk_c, sc_c, mu_f16, dec_c);

        ink::pinforge_encode_token_128(K.data() + t * 128, nullptr, pk_u, &sc_u);
        ink::pinforge_decode_nolu_128(pk_u, sc_u, nullptr, dec_u);

        for (int d = 0; d < 128; ++d) {
            double ec = static_cast<double>(dec_c[d] - K[t * 128 + d]);
            double eu = static_cast<double>(dec_u[d] - K[t * 128 + d]);
            mse_centered += ec * ec;
            mse_uncentered += eu * eu;
        }
    }
    EXPECT_TRUE(mse_uncentered / std::max(mse_centered, 1e-12) > 100.0);

    float q[128], q_rot[128];
    for (int d = 0; d < 128; ++d) q[d] = nd(rng);
    ink::pinforge_rotate128(q, q_rot);
    float q_dot_mu = 0.0f;
    for (int d = 0; d < 128; ++d) q_dot_mu += q[d] * ink::pinforge_f16_to_f32(mu_f16[d]);

    uint8_t pk[32];
    uint16_t sc = 0;
    float dec[128];
    ink::pinforge_encode_token_128(K.data(), mu_f16, pk, &sc);
    ink::pinforge_decode_nolu_128(pk, sc, mu_f16, dec);

    float dot_direct = 0.0f;
    for (int d = 0; d < 128; ++d) dot_direct += q[d] * dec[d];
    float dot_nolu = ink::pinforge_dot_nolu_rotated_128(q_rot, pk, sc, q_dot_mu);
    EXPECT_TRUE(std::fabs(dot_nolu - dot_direct) < 1e-3f);
}

static void test_kv_memory_budget_and_smallbox() {
    auto b = ink::pinforge_kv_memory_budget(8, 1, 131072, 8, 128);
    EXPECT_EQ(b.kv_packed_bytes, static_cast<size_t>(8) * 131072 * 8 * 64);
    EXPECT_EQ(b.scale_bytes, static_cast<size_t>(8) * 131072 * 8 * 4);
    EXPECT_EQ(b.mu_bytes, static_cast<size_t>(8) * 8 * 128 * 2);
    EXPECT_TRUE(std::fabs(b.bytes_per_tok_head_kv - 68.0) < 1e-9);
    EXPECT_TRUE(std::fabs(b.effective_bpe - 2.125) < 1e-6);
    EXPECT_TRUE(b.ratio_vs_sealkv_int4 > 2.05 && b.ratio_vs_sealkv_int4 < 2.07);
    EXPECT_TRUE(b.ratio_vs_fp8 > 3.87 && b.ratio_vs_fp8 < 3.90);
    EXPECT_TRUE(b.ratio_vs_bf16 > 7.50 && b.ratio_vs_bf16 < 7.55);

    double global_gib = static_cast<double>(b.total_bytes) / (1024.0 * 1024.0 * 1024.0);
    EXPECT_TRUE(global_gib < 0.54);

    ink::MetalMemoryPlanInput pin{};
    pin.n_global_visits = 8;
    pin.n_local_visits = 40;
    pin.kv_dim = 1024;
    pin.num_kv_heads = 8;
    pin.sliding_window_size = 1024;
    pin.max_batch_tokens = 256;
    pin.kv_int4 = true;
    pin.kv_int2 = false;
    double kv_i4_gib = ink::estimate_metal_kv_gib(pin, 1, 131072, 0);

    pin.kv_int4 = false;
    pin.kv_int2 = true;
    double kv_i2_gib = ink::estimate_metal_kv_gib(pin, 1, 131072, 0);
    EXPECT_TRUE(kv_i2_gib < 0.75);
    EXPECT_TRUE(kv_i2_gib < kv_i4_gib * 0.65);

    EXPECT_EQ(ink::pinforge_kv_block_bytes(8, 128), static_cast<size_t>(64) * 8 * 68);
}

static void test_config_file_kv_int2_flag() {
    EXPECT_EQ(ink::detail::lookup_config_key("kv-int2"), ink::ConfigKeyKind::Bool);
    EXPECT_EQ(ink::detail::lookup_config_key("kv-int4"), ink::ConfigKeyKind::Bool);
}

static void test_host_niah_retrieval_100pct() {
    std::mt19937 rng(2026);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    constexpr size_t ctx_len = 2048;
    constexpr size_t n_trials = 16;
    const float inv_sqrt_d = 1.0f / std::sqrt(128.0f);

    std::vector<float> mu_true(128);
    for (int d = 0; d < 128; ++d) mu_true[d] = nd(rng) * 10.0f;

    std::vector<float> K(ctx_len * 128);
    for (size_t t = 0; t < ctx_len; ++t) {
        for (int d = 0; d < 128; ++d) {
            K[t * 128 + d] = mu_true[d] + nd(rng);
        }
    }

    std::vector<size_t> depths(n_trials);
    std::vector<std::vector<float>> queries(n_trials, std::vector<float>(128));
    for (size_t i = 0; i < n_trials; ++i) {
        depths[i] = 64 + i * 120;
        float u[128];
        float norm_sq = 0.0f;
        for (int d = 0; d < 128; ++d) {
            u[d] = nd(rng);
            norm_sq += u[d] * u[d];
        }
        float inv_n = 1.0f / std::sqrt(norm_sq);
        for (int d = 0; d < 128; ++d) {
            u[d] *= inv_n;
            K[depths[i] * 128 + d] = mu_true[d] + u[d] * std::sqrt(128.0f);
            queries[i][d] = u[d] * 14.0f;
        }
    }

    uint16_t mu_f16[128];
    ink::pinforge_compute_channel_mean_f16(K.data(), ctx_len, mu_f16);

    std::vector<uint8_t> k_packed(ctx_len * 32);
    std::vector<uint16_t> k_scales(ctx_len);
    for (size_t t = 0; t < ctx_len; ++t) {
        ink::pinforge_encode_token_128(K.data() + t * 128, mu_f16,
                                       k_packed.data() + t * 32, &k_scales[t]);
    }

    size_t hits = 0;
    for (size_t i = 0; i < n_trials; ++i) {
        float q_rot[128];
        ink::pinforge_rotate128(queries[i].data(), q_rot);
        float q_dot_mu = 0.0f;
        for (int d = 0; d < 128; ++d) {
            q_dot_mu += queries[i][d] * ink::pinforge_f16_to_f32(mu_f16[d]);
        }
        size_t best_t = 0;
        float best_s = -1e30f;
        for (size_t t = 0; t < ctx_len; ++t) {
            float s = ink::pinforge_dot_nolu_rotated_128(
                          q_rot, k_packed.data() + t * 32, k_scales[t], q_dot_mu) * inv_sqrt_d;
            if (s > best_s) {
                best_s = s;
                best_t = t;
            }
        }
        if (best_t == depths[i]) ++hits;
    }
    EXPECT_EQ(hits, n_trials);
}

}
