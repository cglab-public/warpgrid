#include "gqa_kv_quant.hpp"
#include "models/muse_glimmer/config.hpp"
#include <cmath>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

namespace gqa_kv_quant_tests {

static float cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += (double)a[i] * (double)b[i];
        na += (double)a[i] * (double)a[i];
        nb += (double)b[i] * (double)b[i];
    }
    if (na <= 0.0 || nb <= 0.0) return 0.0f;
    return (float)(dot / (std::sqrt(na) * std::sqrt(nb)));
}

static void test_cli_dtype_and_memory_accounting() {
    ink::GqaKvDtype dt = ink::GqaKvDtype::BF16;
    EXPECT_TRUE(ink::gqa_kv_dtype_from_string("bf16", dt));
    EXPECT_EQ((int)dt, (int)ink::GqaKvDtype::BF16);
    EXPECT_EQ(std::string(ink::gqa_kv_dtype_name(dt)), "bf16");
    EXPECT_EQ(std::string(ink::gqa_kv_dtype_label(dt)), "BF16");

    EXPECT_TRUE(ink::gqa_kv_dtype_from_string("fp8", dt));
    EXPECT_EQ((int)dt, (int)ink::GqaKvDtype::FP8);
    EXPECT_EQ(std::string(ink::gqa_kv_dtype_name(dt)), "fp8");
    EXPECT_EQ(std::string(ink::gqa_kv_dtype_label(dt)), "FP8");

    EXPECT_TRUE(ink::gqa_kv_dtype_from_string("int4_bms", dt));
    EXPECT_EQ((int)dt, (int)ink::GqaKvDtype::INT4_BMS);
    EXPECT_EQ(std::string(ink::gqa_kv_dtype_name(dt)), "int4_bms");
    EXPECT_EQ(std::string(ink::gqa_kv_dtype_label(dt)), "SealKV-INT4+BMS");

    EXPECT_TRUE(!ink::gqa_kv_dtype_from_string("int8", dt));
    EXPECT_TRUE(!ink::gqa_kv_dtype_from_string("FP8", dt));
    EXPECT_TRUE(!ink::gqa_kv_dtype_from_string("", dt));

    EXPECT_TRUE(!ink::gqa_kv_layer_eligible(ink::GqaKvDtype::BF16, false, 128));
    EXPECT_TRUE(!ink::gqa_kv_layer_eligible(ink::GqaKvDtype::FP8, true, 128));
    EXPECT_TRUE(!ink::gqa_kv_layer_eligible(ink::GqaKvDtype::INT4_BMS, true, 128));
    EXPECT_TRUE(ink::gqa_kv_layer_eligible(ink::GqaKvDtype::FP8, false, 128));
    EXPECT_TRUE(ink::gqa_kv_layer_eligible(ink::GqaKvDtype::FP8, false, 96));
    EXPECT_TRUE(ink::gqa_kv_layer_eligible(ink::GqaKvDtype::INT4_BMS, false, 64));
    EXPECT_TRUE(ink::gqa_kv_layer_eligible(ink::GqaKvDtype::INT4_BMS, false, 128));
    EXPECT_TRUE(ink::gqa_kv_layer_eligible(ink::GqaKvDtype::INT4_BMS, false, 192));
    EXPECT_TRUE(ink::gqa_kv_layer_eligible(ink::GqaKvDtype::INT4_BMS, false, 256));
    EXPECT_TRUE(!ink::gqa_kv_layer_eligible(ink::GqaKvDtype::INT4_BMS, false, 32));
    EXPECT_TRUE(!ink::gqa_kv_layer_eligible(ink::GqaKvDtype::INT4_BMS, false, 96));
    EXPECT_TRUE(!ink::gqa_kv_layer_eligible(ink::GqaKvDtype::INT4_BMS, false, 96 - 1));

    const int kv_cap = 262144;
    const int Hkv = 2;
    const int HD = 128;
    const size_t b_bf16 = ink::gqa_kv_bytes_per_slot(ink::GqaKvDtype::BF16, kv_cap, Hkv, HD);
    const size_t b_fp8 = ink::gqa_kv_bytes_per_slot(ink::GqaKvDtype::FP8, kv_cap, Hkv, HD);
    const size_t b_i4 = ink::gqa_kv_bytes_per_slot(ink::GqaKvDtype::INT4_BMS, kv_cap, Hkv, HD);
    EXPECT_TRUE(b_fp8 * 2 > b_bf16);
    EXPECT_TRUE((double)b_bf16 / (double)b_fp8 > 1.90);
    EXPECT_TRUE((double)b_bf16 / (double)b_i4 > 3.50);
    EXPECT_TRUE(ink::gqa_kv_compression_ratio(ink::GqaKvDtype::FP8, 128) > 1.90);
    EXPECT_TRUE(ink::gqa_kv_compression_ratio(ink::GqaKvDtype::INT4_BMS, 128) > 3.50);

    const size_t non_mult_sb = ink::gqa_kv_subblocks(37);
    EXPECT_EQ(non_mult_sb, 3u);
}

static void test_fp8_quant_and_attention_cpu() {
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const int Hq = 32, Hkv = 2, HD = 128;
    const int total_T = 43;
    const int prefill_T = 37;
    const int decode_T = 1;
    const int verify_T = 5;

    std::vector<float> k_ref((size_t)total_T * Hkv * HD);
    std::vector<float> v_ref((size_t)total_T * Hkv * HD);
    std::vector<float> q_all((size_t)total_T * Hq * HD);
    std::vector<float> g_all((size_t)total_T * Hq * HD);
    for (float& x : k_ref) x = nd(rng);
    for (float& x : v_ref) x = nd(rng);
    for (float& x : q_all) x = nd(rng);
    for (float& x : g_all) x = nd(rng);

    std::vector<uint8_t> k_fp8((size_t)total_T * Hkv * HD, 0);
    std::vector<uint8_t> v_fp8((size_t)total_T * Hkv * HD, 0);
    std::vector<float> k_sc((size_t)total_T * Hkv, 0.0f);
    std::vector<float> v_sc((size_t)total_T * Hkv, 0.0f);

    for (int t = 0; t < total_T; ++t) {
        for (int h = 0; h < Hkv; ++h) {
            const size_t idx = (size_t)t * Hkv + h;
            ink::gqa_fp8_quantize_vec_cpu(&k_ref[idx * HD], HD, &k_fp8[idx * HD], &k_sc[idx]);
            ink::gqa_fp8_quantize_vec_cpu(&v_ref[idx * HD], HD, &v_fp8[idx * HD], &v_sc[idx]);
        }
    }

    std::vector<float> k_deq(k_ref.size()), v_deq(v_ref.size());
    for (int t = 0; t < total_T; ++t) {
        for (int h = 0; h < Hkv; ++h) {
            const size_t idx = (size_t)t * Hkv + h;
            ink::gqa_fp8_dequantize_vec_cpu(&k_fp8[idx * HD], k_sc[idx], HD, &k_deq[idx * HD]);
            ink::gqa_fp8_dequantize_vec_cpu(&v_fp8[idx * HD], v_sc[idx], HD, &v_deq[idx * HD]);
        }
    }
    EXPECT_TRUE(cosine_sim(k_ref, k_deq) > 0.998f);
    EXPECT_TRUE(cosine_sim(v_ref, v_deq) > 0.998f);

    std::vector<float> zero_in(HD, 0.0f), zero_out(HD, 1.0f);
    std::vector<uint8_t> zero_fp8(HD, 1);
    float zero_sc = 1.0f;
    ink::gqa_fp8_quantize_vec_cpu(zero_in.data(), HD, zero_fp8.data(), &zero_sc);
    ink::gqa_fp8_dequantize_vec_cpu(zero_fp8.data(), zero_sc, HD, zero_out.data());
    for (float z : zero_out) EXPECT_TRUE(std::fabs(z) < 1e-6f);

    std::vector<float> o_ref((size_t)prefill_T * Hq * HD), o_q((size_t)prefill_T * Hq * HD);
    ink::gqa_attention_ref_cpu(q_all.data(), k_ref.data(), v_ref.data(), g_all.data(), o_ref.data(), prefill_T, 0, Hq, Hkv, HD);
    ink::gqa_attention_ref_cpu(q_all.data(), k_deq.data(), v_deq.data(), g_all.data(), o_q.data(), prefill_T, 0, Hq, Hkv, HD);
    EXPECT_TRUE(cosine_sim(o_ref, o_q) > 0.999f);

    std::vector<float> od_ref((size_t)decode_T * Hq * HD), od_q((size_t)decode_T * Hq * HD);
    ink::gqa_attention_ref_cpu(&q_all[(size_t)prefill_T * Hq * HD], k_ref.data(), v_ref.data(), &g_all[(size_t)prefill_T * Hq * HD], od_ref.data(), decode_T, prefill_T, Hq, Hkv, HD);
    ink::gqa_attention_ref_cpu(&q_all[(size_t)prefill_T * Hq * HD], k_deq.data(), v_deq.data(), &g_all[(size_t)prefill_T * Hq * HD], od_q.data(), decode_T, prefill_T, Hq, Hkv, HD);
    EXPECT_TRUE(cosine_sim(od_ref, od_q) > 0.999f);

    std::vector<float> ov_ref((size_t)verify_T * Hq * HD), ov_q((size_t)verify_T * Hq * HD);
    const int v_start = prefill_T + decode_T;
    ink::gqa_attention_ref_cpu(&q_all[(size_t)v_start * Hq * HD], k_ref.data(), v_ref.data(), nullptr, ov_ref.data(), verify_T, v_start, Hq, Hkv, HD);
    ink::gqa_attention_ref_cpu(&q_all[(size_t)v_start * Hq * HD], k_deq.data(), v_deq.data(), nullptr, ov_q.data(), verify_T, v_start, Hq, Hkv, HD);
    EXPECT_TRUE(cosine_sim(ov_ref, ov_q) > 0.999f);
}

static void test_sealkv_int4_bms_cpu_and_edge_cases() {
    std::mt19937 rng(123);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    const int Hq = 32, Hkv = 2, HD = 128;
    const int kv_cap = 64;
    const int num_sb = (int)ink::gqa_kv_subblocks(kv_cap);
    const int half_hd = HD / 2;

    std::vector<float> bias((size_t)Hkv * HD);
    for (float& x : bias) x = nd(rng) * 3.0f;

    std::vector<float> k_ref((size_t)kv_cap * Hkv * HD);
    std::vector<float> v_ref((size_t)kv_cap * Hkv * HD);
    for (int t = 0; t < kv_cap; ++t) {
        for (int h = 0; h < Hkv; ++h) {
            for (int d = 0; d < HD; ++d) {
                k_ref[((size_t)t * Hkv + h) * HD + d] = bias[(size_t)h * HD + d] + nd(rng) * 0.4f;
                v_ref[((size_t)t * Hkv + h) * HD + d] = bias[(size_t)h * HD + d] * 0.5f + nd(rng) * 0.4f;
            }
        }
    }

    std::vector<uint8_t> k_i4((size_t)kv_cap * Hkv * half_hd, 0x88);
    std::vector<uint8_t> v_i4((size_t)kv_cap * Hkv * half_hd, 0x88);
    std::vector<uint16_t> k_sc((size_t)kv_cap * Hkv, 0);
    std::vector<uint16_t> v_sc((size_t)kv_cap * Hkv, 0);
    std::vector<uint8_t> k_mu((size_t)num_sb * Hkv * half_hd, 0x88);
    std::vector<uint8_t> v_mu((size_t)num_sb * Hkv * half_hd, 0x88);
    std::vector<uint16_t> k_mu_sc((size_t)num_sb * Hkv, 0);
    std::vector<uint16_t> v_mu_sc((size_t)num_sb * Hkv, 0);

    for (int sb = 0; sb < 2; ++sb) {
        for (int h = 0; h < Hkv; ++h) {
            std::vector<float> k16(16 * HD), v16(16 * HD);
            for (int j = 0; j < 16; ++j) {
                const int pos = sb * 16 + j;
                std::memcpy(&k16[(size_t)j * HD], &k_ref[((size_t)pos * Hkv + h) * HD], HD * sizeof(float));
                std::memcpy(&v16[(size_t)j * HD], &v_ref[((size_t)pos * Hkv + h) * HD], HD * sizeof(float));
            }
            std::vector<uint8_t> rk(16 * half_hd), rv(16 * half_hd);
            std::vector<uint16_t> sk(16), sv(16);
            const size_t mu_idx = (size_t)sb * Hkv + h;
            ink::gqa_sealkv_seal_subblock_cpu(k16.data(), HD, &k_mu[mu_idx * half_hd], &k_mu_sc[mu_idx], rk.data(), sk.data());
            ink::gqa_sealkv_seal_subblock_cpu(v16.data(), HD, &v_mu[mu_idx * half_hd], &v_mu_sc[mu_idx], rv.data(), sv.data());
            for (int j = 0; j < 16; ++j) {
                const size_t tidx = (size_t)(sb * 16 + j) * Hkv + h;
                std::memcpy(&k_i4[tidx * half_hd], &rk[(size_t)j * half_hd], half_hd);
                std::memcpy(&v_i4[tidx * half_hd], &rv[(size_t)j * half_hd], half_hd);
                k_sc[tidx] = sk[j];
                v_sc[tidx] = sv[j];
            }
        }
    }

    for (int pos = 32; pos < 53; ++pos) {
        for (int h = 0; h < Hkv; ++h) {
            const size_t tidx = (size_t)pos * Hkv + h;
            const size_t mu_idx = (size_t)(pos >> 4) * Hkv + h;
            ink::gqa_sealkv_write_token_cpu(
                &k_ref[tidx * HD], pos, HD,
                &k_mu[mu_idx * half_hd], &k_mu_sc[mu_idx],
                &k_i4[tidx * half_hd], &k_sc[tidx]);
            ink::gqa_sealkv_write_token_cpu(
                &v_ref[tidx * HD], pos, HD,
                &v_mu[mu_idx * half_hd], &v_mu_sc[mu_idx],
                &v_i4[tidx * half_hd], &v_sc[tidx]);
        }
    }

    const int overwrite_pos = 10;
    for (int h = 0; h < Hkv; ++h) {
        const size_t tidx = (size_t)overwrite_pos * Hkv + h;
        const size_t mu_idx = (size_t)(overwrite_pos >> 4) * Hkv + h;
        for (int d = 0; d < HD; ++d) {
            k_ref[tidx * HD + d] = bias[(size_t)h * HD + d] + nd(rng) * 0.5f;
            v_ref[tidx * HD + d] = bias[(size_t)h * HD + d] * 0.5f + nd(rng) * 0.5f;
        }
        ink::gqa_sealkv_write_token_cpu(
            &k_ref[tidx * HD], overwrite_pos, HD,
            &k_mu[mu_idx * half_hd], &k_mu_sc[mu_idx],
            &k_i4[tidx * half_hd], &k_sc[tidx]);
        ink::gqa_sealkv_write_token_cpu(
            &v_ref[tidx * HD], overwrite_pos, HD,
            &v_mu[mu_idx * half_hd], &v_mu_sc[mu_idx],
            &v_i4[tidx * half_hd], &v_sc[tidx]);
    }

    std::vector<float> k_deq((size_t)53 * Hkv * HD), v_deq((size_t)53 * Hkv * HD);
    std::vector<float> k_sub(k_ref.begin(), k_ref.begin() + (size_t)53 * Hkv * HD);
    std::vector<float> v_sub(v_ref.begin(), v_ref.begin() + (size_t)53 * Hkv * HD);
    for (int pos = 0; pos < 53; ++pos) {
        for (int h = 0; h < Hkv; ++h) {
            const size_t tidx = (size_t)pos * Hkv + h;
            const size_t mu_idx = (size_t)(pos >> 4) * Hkv + h;
            ink::gqa_sealkv_dequantize_token_cpu(
                &k_i4[tidx * half_hd], k_sc[tidx],
                &k_mu[mu_idx * half_hd], k_mu_sc[mu_idx],
                HD, &k_deq[tidx * HD]);
            ink::gqa_sealkv_dequantize_token_cpu(
                &v_i4[tidx * half_hd], v_sc[tidx],
                &v_mu[mu_idx * half_hd], v_mu_sc[mu_idx],
                HD, &v_deq[tidx * HD]);
        }
    }

    EXPECT_TRUE(cosine_sim(k_sub, k_deq) > 0.995f);
    EXPECT_TRUE(cosine_sim(v_sub, v_deq) > 0.995f);

    std::vector<float> ow_ref(HD), ow_deq(HD);
    const size_t ow_idx = (size_t)overwrite_pos * Hkv;
    std::memcpy(ow_ref.data(), &k_ref[ow_idx * HD], HD * sizeof(float));
    std::memcpy(ow_deq.data(), &k_deq[ow_idx * HD], HD * sizeof(float));
    EXPECT_TRUE(cosine_sim(ow_ref, ow_deq) > 0.995f);

    std::vector<float> q_all((size_t)53 * Hq * HD), g_all((size_t)53 * Hq * HD);
    for (float& x : q_all) x = nd(rng);
    for (float& x : g_all) x = nd(rng);
    std::vector<float> o_ref((size_t)53 * Hq * HD), o_q((size_t)53 * Hq * HD);
    ink::gqa_attention_ref_cpu(q_all.data(), k_sub.data(), v_sub.data(), g_all.data(), o_ref.data(), 53, 0, Hq, Hkv, HD);
    ink::gqa_attention_ref_cpu(q_all.data(), k_deq.data(), v_deq.data(), g_all.data(), o_q.data(), 53, 0, Hq, Hkv, HD);
    EXPECT_TRUE(cosine_sim(o_ref, o_q) > 0.992f);
}

}
