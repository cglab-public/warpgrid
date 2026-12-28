#include "models/dory2/config.hpp"
#include "models/dory2/reference.hpp"
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

static std::string make_canonical_dory2_config_json(const std::string& kv_mode = "per_loop", bool with_quant = false) {
    std::string s = R"({
  "architectures": ["Dory2ForCausalLM"],
  "model_type": "dory2",
  "vocab_size": 131072,
  "hidden_size": 3072,
  "tie_word_embeddings": false,
  "rms_norm_eps": 1e-05,
  "max_position_embeddings": 262144,
  "bos_token_id": 1,
  "eos_token_id": 11,
  "pad_token_id": 11,
  "num_hidden_layers": 52,
  "num_attention_heads": 24,
  "num_key_value_heads": 8,
  "head_dim": 128,
  "intermediate_size": 12288,
  "hidden_act": "relu2",
  "linear_num_value_heads": 96,
  "linear_value_head_dim": 32,
  "linear_num_key_heads": 8,
  "linear_key_head_dim": 64,
  "linear_conv_kernel_dim": 4,
  "linear_num_householder": 3,
  "n_input_layers": 14,
  "n_recurrent_layers": 24,
  "n_output_layers": 14,
  "n_recurrent_loops": 4,
  "loop_conditioning_hidden_size": 256,
  "loop_conditioning_max_loops": 4,
  "loop_adapter_rank": 256,
  "loop_input_mixing": true,
  "recurrent_kv_cache_mode": ")" + kv_mode + R"(",
  "layer_types": [
    "linear_attention","mlp","linear_attention","mlp","linear_attention","full_attention","mlp",
    "linear_attention","mlp","linear_attention","mlp","linear_attention","full_attention","mlp",
    "linear_attention","mlp","linear_attention","mlp","linear_attention","full_attention","mlp",
    "linear_attention","mlp","linear_attention","mlp","linear_attention","full_attention","mlp",
    "linear_attention","mlp","linear_attention","mlp","linear_attention","full_attention","mlp",
    "linear_attention","mlp","linear_attention","mlp","linear_attention","mlp","linear_attention",
    "full_attention","mlp","linear_attention","mlp","linear_attention","mlp","linear_attention",
    "mlp","linear_attention","mlp"
  ])";
    if (with_quant) {
        s += R"(,
  "per_tensor_quantization": {
    "version": 1,
    "recipe": "searched-3p5gb",
    "allocation": "quantization_allocation.json",
    "activations": "bfloat16"
  })";
    }
    s += "\n}\n";
    return s;
}

static void test_dory2_config_parse_and_validation() {
    auto cfg = ink::Dory2Config::parse_config_json(make_canonical_dory2_config_json("per_loop", false));
    EXPECT_EQ(cfg.vocab_size, 131072);
    EXPECT_EQ(cfg.hidden_size, 3072);
    EXPECT_EQ(cfg.num_hidden_layers, 52);
    EXPECT_EQ(cfg.n_input_layers, 14);
    EXPECT_EQ(cfg.n_recurrent_layers, 24);
    EXPECT_EQ(cfg.n_output_layers, 14);
    EXPECT_EQ(cfg.n_recurrent_loops, 4);
    EXPECT_EQ(cfg.num_attention_heads, 24);
    EXPECT_EQ(cfg.num_key_value_heads, 8);
    EXPECT_EQ(cfg.head_dim, 128);
    EXPECT_EQ(cfg.intermediate_size, 12288);
    EXPECT_EQ(cfg.linear_num_value_heads, 96);
    EXPECT_EQ(cfg.linear_value_head_dim, 32);
    EXPECT_EQ(cfg.linear_num_key_heads, 8);
    EXPECT_EQ(cfg.linear_key_head_dim, 64);
    EXPECT_EQ(cfg.linear_conv_kernel_dim, 4);
    EXPECT_EQ(cfg.linear_num_householder, 3);
    EXPECT_EQ(cfg.key_dim(), 512);
    EXPECT_EQ(cfg.value_dim(), 3072);
    EXPECT_EQ(cfg.conv_dim(), 11264);
    EXPECT_EQ(cfg.gated_norm_group_size(), 384);
    EXPECT_TRUE(cfg.kv_cache_mode == ink::Dory2KvCacheMode::PerLoop);
    EXPECT_TRUE(!cfg.has_per_tensor_quantization);

    auto qcfg = ink::Dory2Config::parse_config_json(make_canonical_dory2_config_json("last_loop", true));
    EXPECT_TRUE(qcfg.kv_cache_mode == ink::Dory2KvCacheMode::LastLoop);
    EXPECT_TRUE(qcfg.has_per_tensor_quantization);
    EXPECT_EQ(qcfg.quantization_allocation_file, std::string("quantization_allocation.json"));

    bool threw = false;
    try {
        (void)ink::Dory2Config::parse_config_json(make_canonical_dory2_config_json("bad_mode", false));
    } catch (const std::exception&) {
        threw = true;
    }
    EXPECT_TRUE(threw);

    ink::Dory2Config bad = cfg;
    bad.n_output_layers = 10;
    threw = false;
    try {
        bad.validate();
    } catch (const std::exception&) {
        threw = true;
    }
    EXPECT_TRUE(threw);
}

static void test_dory2_kv_cache_layout_per_loop_vs_last_loop() {
    auto per = ink::Dory2Config::parse_config_json(make_canonical_dory2_config_json("per_loop", false));
    auto last = ink::Dory2Config::parse_config_json(make_canonical_dory2_config_json("last_loop", false));

    EXPECT_EQ(per.num_full_attn_caches(), 15);
    EXPECT_EQ(last.num_full_attn_caches(), 6);
    EXPECT_EQ(per.num_linear_attn_caches(), 56);
    EXPECT_EQ(last.num_linear_attn_caches(), 56);

    const size_t per_bpt = per.kv_cache_bytes_per_token(2);
    const size_t last_bpt = last.kv_cache_bytes_per_token(2);
    EXPECT_EQ(per_bpt, (size_t)15 * 2 * 8 * 128 * 2);
    EXPECT_EQ(last_bpt, (size_t)6 * 2 * 8 * 128 * 2);
    EXPECT_EQ(per_bpt * 2, last_bpt * 5);

    EXPECT_EQ(per.attn_cache_index(5, 0), 0);
    EXPECT_EQ(per.attn_cache_index(12, 0), 1);
    EXPECT_EQ(per.attn_cache_index(19, 0), 2);
    EXPECT_EQ(per.attn_cache_index(19, 3), 5);
    EXPECT_EQ(last.attn_cache_index(19, 0), 2);
    EXPECT_EQ(last.attn_cache_index(19, 3), 2);
    EXPECT_EQ(last.attn_cache_index(42, 0), 5);
}

static void test_dory2_model_family_detection() {
    EXPECT_TRUE(ink::classify_arch("dory2") == ink::ModelFamily::Dory2);
    EXPECT_EQ(std::string(ink::model_family_name(ink::ModelFamily::Dory2)), std::string("Dory2"));

    namespace fs = std::filesystem;
    fs::path tmp = fs::temp_directory_path() / "wg_test_dory2_detect";
    std::error_code ec;
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp, ec);
    {
        std::ofstream f(tmp / "config.json");
        f << make_canonical_dory2_config_json("per_loop", false);
    }
    EXPECT_TRUE(ink::Dory2Config::is_dory2_model_dir(tmp.string()));
    auto info = ink::detect_model_family(tmp.string());
    EXPECT_TRUE(info.family == ink::ModelFamily::Dory2);
    EXPECT_EQ(info.num_layers, 52);
    EXPECT_EQ(info.hidden_size, 3072);
    fs::remove_all(tmp, ec);
}

static void test_dory2_rectangular_gdp_rank3_householder_parity() {
    const int H = 2;
    const int HV = 6;
    const int K = 8;
    const int V = 4;
    const int M = 3;
    const int vdim = HV * V;
    const int kdim = H * K;
    const int conv_dim = M * vdim + (M + 1) * kdim;

    std::vector<float> conv_out(conv_dim);
    for (int i = 0; i < conv_dim; ++i) {
        conv_out[i] = std::sin(0.17f * (float)(i + 1)) * 0.4f;
    }
    std::vector<float> b(M * HV);
    for (int i = 0; i < M * HV; ++i) b[i] = -0.3f + 0.1f * (float)(i % 7);
    std::vector<float> a(HV);
    std::vector<float> A_log(HV);
    std::vector<float> dt_bias(HV);
    for (int hv = 0; hv < HV; ++hv) {
        a[hv] = 0.2f * (float)(hv - 2);
        A_log[hv] = -0.5f + 0.1f * (float)hv;
        dt_bias[hv] = 0.3f;
    }

    std::vector<float> ssm_ref(HV * V * K);
    for (size_t i = 0; i < ssm_ref.size(); ++i) ssm_ref[i] = std::cos(0.11f * (float)(i + 1)) * 0.25f;
    std::vector<float> ssm_naive = ssm_ref;

    std::vector<float> out_ref(vdim, 0.0f);
    ink::dory2_gdp_step_ref(
        conv_out.data(), b.data(), a.data(), A_log.data(), dt_bias.data(),
        ssm_ref.data(), out_ref.data(), M, H, HV, K, V);

    std::vector<float> out_naive(vdim, 0.0f);
    const int rep = HV / H;
    const float scale = 1.0f / std::sqrt((float)K);
    for (int hv = 0; hv < HV; ++hv) {
        const int h = hv / rep;
        const float x = a[hv] + dt_bias[hv];
        const float sp = (x <= 20.0f) ? std::log1p(std::exp(x)) : x;
        const float decay = std::exp(-std::exp(A_log[hv]) * sp);
        float* S = ssm_naive.data() + hv * V * K;
        for (int i = 0; i < V * K; ++i) S[i] *= decay;
        for (int s = 0; s < M; ++s) {
            const float* vs = conv_out.data() + s * vdim + hv * V;
            const float* ks_raw = conv_out.data() + M * vdim + s * kdim + h * K;
            float kn2 = 0.0f;
            for (int k = 0; k < K; ++k) kn2 += ks_raw[k] * ks_raw[k];
            const float kinv = 1.0f / std::sqrt(kn2 + 1e-6f);
            const float beta = 1.0f / (1.0f + std::exp(-b[s * HV + hv]));
            for (int v = 0; v < V; ++v) {
                float pred = 0.0f;
                for (int k = 0; k < K; ++k) pred += S[v * K + k] * (ks_raw[k] * kinv);
                const float delta = (vs[v] - pred) * beta;
                for (int k = 0; k < K; ++k) S[v * K + k] += delta * (ks_raw[k] * kinv);
            }
        }
        const float* qr = conv_out.data() + M * vdim + M * kdim + h * K;
        float qn2 = 0.0f;
        for (int k = 0; k < K; ++k) qn2 += qr[k] * qr[k];
        const float qinv = scale / std::sqrt(qn2 + 1e-6f);
        for (int v = 0; v < V; ++v) {
            float acc = 0.0f;
            for (int k = 0; k < K; ++k) acc += S[v * K + k] * (qr[k] * qinv);
            out_naive[hv * V + v] = acc;
        }
    }

    for (int i = 0; i < vdim; ++i) {
        EXPECT_TRUE(std::fabs(out_ref[i] - out_naive[i]) < 1e-5f);
    }
    for (size_t i = 0; i < ssm_ref.size(); ++i) {
        EXPECT_TRUE(std::fabs(ssm_ref[i] - ssm_naive[i]) < 1e-5f);
    }
}

static void test_dory2_causal_conv1d_silu_and_gated_group_rmsnorm() {
    const int C = 16;
    const int K = 4;
    const int T = 3;
    std::vector<float> state((K - 1) * C, 0.0f);
    std::vector<float> w(C * K, 0.0f);
    for (int c = 0; c < C; ++c) {
        for (int k = 0; k < K; ++k) w[c * K + k] = 0.25f * (float)(k + 1) - 0.3f;
    }
    std::vector<float> in(T * C, 0.0f);
    for (int i = 0; i < T * C; ++i) in[i] = std::sin(0.3f * (float)(i + 1));

    std::vector<float> out_bulk(T * C, 0.0f);
    ink::dory2_causal_conv1d_silu_ref(in.data(), w.data(), state.data(), out_bulk.data(), T, C, K);

    std::vector<float> state_step((K - 1) * C, 0.0f);
    std::vector<float> out_step(T * C, 0.0f);
    for (int t = 0; t < T; ++t) {
        ink::dory2_causal_conv1d_silu_ref(
            in.data() + t * C, w.data(), state_step.data(), out_step.data() + t * C, 1, C, K);
    }
    for (int i = 0; i < T * C; ++i) {
        EXPECT_TRUE(std::fabs(out_bulk[i] - out_step[i]) < 1e-6f);
    }
    for (size_t i = 0; i < state.size(); ++i) {
        EXPECT_TRUE(std::fabs(state[i] - state_step[i]) < 1e-6f);
    }

    const int D = 768;
    const int G = 384;
    std::vector<float> x(D), z(D), gw(D), gout(D);
    for (int i = 0; i < D; ++i) {
        x[i] = std::sin(0.05f * (float)(i + 1));
        z[i] = std::cos(0.03f * (float)(i + 1));
        gw[i] = 0.8f + 0.001f * (float)i;
    }
    ink::dory2_gated_group_rms_norm_ref(x.data(), z.data(), gw.data(), gout.data(), 1, D, G, 1e-5f);
    for (int g = 0; g < D / G; ++g) {
        float ss = 0.0f;
        for (int i = 0; i < G; ++i) {
            float zi = z[g * G + i];
            float yi = x[g * G + i] * (zi / (1.0f + std::exp(-zi)));
            ss += yi * yi;
        }
        float rstd = 1.0f / std::sqrt(ss / (float)G + 1e-5f);
        for (int i = 0; i < G; ++i) {
            float zi = z[g * G + i];
            float yi = x[g * G + i] * (zi / (1.0f + std::exp(-zi)));
            float expected = yi * rstd * gw[g * G + i];
            EXPECT_TRUE(std::fabs(gout[g * G + i] - expected) < 1e-5f);
        }
    }
}

static void test_dory2_loop_conditioning_seam_and_state_update() {
    EXPECT_EQ(ink::dory2_loop_table_row(1, 0), 0);
    EXPECT_EQ(ink::dory2_loop_table_row(1, 1), 1);
    EXPECT_EQ(ink::dory2_loop_table_row(2, 0), 2);
    EXPECT_EQ(ink::dory2_loop_table_row(2, 2), 4);
    EXPECT_EQ(ink::dory2_loop_table_row(4, 0), 9);
    EXPECT_EQ(ink::dory2_loop_table_row(4, 4), 13);
    EXPECT_EQ(ink::dory2_total_loop_table_rows(4), 14);

    std::vector<float> emb;
    ink::dory2_sinusoidal_embedding(0.5f, 8, emb);
    EXPECT_EQ((int)emb.size(), 8);
    EXPECT_TRUE(std::fabs(emb[0] - std::cos(50.0f)) < 1e-5f);
    EXPECT_TRUE(std::fabs(emb[4] - std::sin(50.0f)) < 1e-5f);

    const int D = 4;
    float state[D] = {1.0f, 2.0f, -1.0f, 0.5f};
    float new_state[D] = {3.0f, 0.0f, 1.0f, 2.5f};
    float proj_logits[D] = {0.0f, 0.0f, 0.0f, 0.0f};
    float base_alpha_raw[D] = {0.0f, 0.0f, 0.0f, 0.0f};
    float out_upd[D] = {};
    ink::dory2_state_update_ref(state, new_state, proj_logits, base_alpha_raw, out_upd, D);
    const float expected_beta = 0.5f * std::log(2.0f);
    for (int i = 0; i < D; ++i) {
        float exp_v = state[i] + expected_beta * (new_state[i] - state[i]);
        EXPECT_TRUE(std::fabs(out_upd[i] - exp_v) < 1e-6f);
    }

    float exit_gate[D] = {1.0f, 0.5f, 0.0f, 1.0f};
    float out_exit[D] = {};
    ink::dory2_loop_seam_exit_ref(state, out_upd, exit_gate, out_exit, D);
    EXPECT_TRUE(std::fabs(out_exit[0] - out_upd[0]) < 1e-6f);
    EXPECT_TRUE(std::fabs(out_exit[2] - state[2]) < 1e-6f);
}

static void test_dory2_mxfp8_and_nvfp4_dequant_parity() {
    uint8_t fp8_one = 0x38;
    uint8_t ue8m0_two = 128;
    std::vector<uint8_t> mx_w(32, fp8_one);
    std::vector<uint8_t> mx_s(1, ue8m0_two);
    std::vector<float> mx_out(32, 0.0f);
    ink::dory2_dequant_mxfp8(mx_w.data(), mx_s.data(), mx_out.data(), 1, 32);
    for (int i = 0; i < 32; ++i) {
        EXPECT_TRUE(std::fabs(mx_out[i] - 2.0f) < 1e-6f);
    }

    std::vector<uint8_t> fp4_w(8, 0x32);
    std::vector<uint8_t> fp4_s(1, fp8_one);
    std::vector<float> fp4_out(16, 0.0f);
    ink::dory2_dequant_nvfp4(fp4_w.data(), fp4_s.data(), 0.5f, fp4_out.data(), 1, 16);
    for (int i = 0; i < 16; i += 2) {
        EXPECT_TRUE(std::fabs(fp4_out[i] - 0.5f) < 1e-6f);
        EXPECT_TRUE(std::fabs(fp4_out[i + 1] - 0.75f) < 1e-6f);
    }
}

static void test_dory2_http_num_loops_parsing_and_validation() {
    int loops = 0;
    std::string err, param;

    auto req_empty = json::parse(R"({"messages":[{"role":"user","content":"hi"}]})");
    EXPECT_TRUE(ink::parse_requested_num_loops(req_empty, 4, 4, loops, err, param));
    EXPECT_EQ(loops, 4);

    auto req_top = json::parse(R"({"num_loops": 2})");
    EXPECT_TRUE(ink::parse_requested_num_loops(req_top, 4, 4, loops, err, param));
    EXPECT_EQ(loops, 2);

    auto req_vllm = json::parse(R"({"vllm_xargs": {"num_loops": 3}})");
    EXPECT_TRUE(ink::parse_requested_num_loops(req_vllm, 4, 4, loops, err, param));
    EXPECT_EQ(loops, 3);

    auto req_extra = json::parse(R"({"extra_body": {"vllm_xargs": {"num_loops": 1}}})");
    EXPECT_TRUE(ink::parse_requested_num_loops(req_extra, 4, 4, loops, err, param));
    EXPECT_EQ(loops, 1);

    auto req_oob = json::parse(R"({"num_loops": 5})");
    EXPECT_TRUE(!ink::parse_requested_num_loops(req_oob, 4, 4, loops, err, param));
    EXPECT_EQ(param, std::string("num_loops"));

    auto req_zero = json::parse(R"({"vllm_xargs": {"num_loops": 0}})");
    EXPECT_TRUE(!ink::parse_requested_num_loops(req_zero, 4, 4, loops, err, param));

    auto req_float = json::parse(R"({"num_loops": 2.5})");
    EXPECT_TRUE(!ink::parse_requested_num_loops(req_float, 4, 4, loops, err, param));

    auto req_str = json::parse(R"({"num_loops": "2"})");
    EXPECT_TRUE(!ink::parse_requested_num_loops(req_str, 4, 4, loops, err, param));

    const int32_t prompt[4] = {10, 25708, 1010, 11};
    std::vector<int64_t> k1, k4;
    for (int32_t t : prompt) {
        k1.push_back(static_cast<int64_t>(t) ^ (static_cast<int64_t>(1) << 32));
        k4.push_back(static_cast<int64_t>(t) ^ (static_cast<int64_t>(4) << 32));
    }
    EXPECT_TRUE(k1 != k4);
}

static void test_dory2_self_spec_checkpoint_rollback_ref() {
    const int T = 5, M = 3, H = 2, HV = 4, K = 8, V = 4, CK = 4;
    const int vdim = HV * V;
    const int kdim = H * K;
    const int C = M * vdim + (M + 1) * kdim;

    std::vector<float> x_f(T * C), w_f(C * CK), b_f(T * M * HV), a_f(T * HV);
    std::vector<float> A_log(HV), dt_bias(HV);
    for (size_t i = 0; i < x_f.size(); ++i) x_f[i] = std::sin(0.031f * float(i + 1)) * 0.2f;
    for (size_t i = 0; i < w_f.size(); ++i) w_f[i] = std::cos(0.023f * float(i + 1)) * 0.25f;
    for (size_t i = 0; i < b_f.size(); ++i) b_f[i] = -0.1f + 0.07f * float(i % 7);
    for (size_t i = 0; i < a_f.size(); ++i) a_f[i] = 0.08f * float(int(i % 5) - 2);
    for (int i = 0; i < HV; ++i) {
        A_log[i] = -0.35f + 0.05f * float(i);
        dt_bias[i] = 0.15f;
    }

    for (int emitted = 1; emitted <= T; ++emitted) {
        std::vector<float> cs_exact((CK - 1) * C, 0.0f);
        std::vector<float> co_exact(emitted * C, 0.0f);
        ink::dory2_causal_conv1d_silu_ref(x_f.data(), w_f.data(), cs_exact.data(), co_exact.data(), emitted, C, CK);
        std::vector<float> ssm_exact(HV * V * K, 0.0f);
        std::vector<float> out_exact(emitted * vdim, 0.0f);
        for (int t = 0; t < emitted; ++t) {
            ink::dory2_gdp_step_ref(
                co_exact.data() + size_t(t) * C, b_f.data() + size_t(t) * M * HV,
                a_f.data() + size_t(t) * HV, A_log.data(), dt_bias.data(),
                ssm_exact.data(), out_exact.data() + size_t(t) * vdim, M, H, HV, K, V);
        }

        std::vector<float> cs_all((CK - 1) * C, 0.0f);
        std::vector<std::vector<float>> cs_ckpts(T);
        std::vector<float> co_all(T * C, 0.0f);
        for (int t = 0; t < T; ++t) {
            ink::dory2_causal_conv1d_silu_ref(x_f.data() + size_t(t) * C, w_f.data(), cs_all.data(), co_all.data() + size_t(t) * C, 1, C, CK);
            cs_ckpts[t] = cs_all;
        }
        std::vector<float> ssm_all(HV * V * K, 0.0f);
        std::vector<std::vector<float>> ssm_ckpts(T);
        std::vector<float> out_all(T * vdim, 0.0f);
        for (int t = 0; t < T; ++t) {
            ink::dory2_gdp_step_ref(
                co_all.data() + size_t(t) * C, b_f.data() + size_t(t) * M * HV,
                a_f.data() + size_t(t) * HV, A_log.data(), dt_bias.data(),
                ssm_all.data(), out_all.data() + size_t(t) * vdim, M, H, HV, K, V);
            ssm_ckpts[t] = ssm_all;
        }

        const auto& cs_rolled = cs_ckpts[emitted - 1];
        const auto& ssm_rolled = ssm_ckpts[emitted - 1];
        for (size_t i = 0; i < cs_exact.size(); ++i) EXPECT_TRUE(std::fabs(cs_rolled[i] - cs_exact[i]) < 1e-6f);
        for (size_t i = 0; i < ssm_exact.size(); ++i) EXPECT_TRUE(std::fabs(ssm_rolled[i] - ssm_exact[i]) < 1e-6f);
    }
}

static void test_dory2_prefix_cache_resume_self_spec() {
    EXPECT_TRUE(ink::can_resume_dspark_in_place(0, 17024, 17024, 19010, 0, 0));
    EXPECT_TRUE(ink::can_resume_dspark_in_place(0, 64, 64, 128, 0, 0));
    EXPECT_TRUE(!ink::can_resume_dspark_in_place(-1, 0, 17024, 19010, 0, 0));
}

static void test_dory2_runtime_profile_and_telemetry() {
    ink::Dory2Config cfg;
    cfg.num_hidden_layers = 52;
    cfg.n_input_layers = 14;
    cfg.n_recurrent_layers = 24;
    cfg.n_output_layers = 14;
    cfg.n_recurrent_loops = 4;
    cfg.num_key_value_heads = 8;
    cfg.head_dim = 128;
    cfg.layer_types.assign(52, ink::Dory2LayerType::Mlp);
    cfg.layer_types[6] = ink::Dory2LayerType::FullAttention;
    cfg.layer_types[12] = ink::Dory2LayerType::FullAttention;
    cfg.layer_types[20] = ink::Dory2LayerType::FullAttention;
    cfg.layer_types[32] = ink::Dory2LayerType::FullAttention;
    cfg.layer_types[42] = ink::Dory2LayerType::FullAttention;
    cfg.layer_types[48] = ink::Dory2LayerType::FullAttention;
    cfg.has_per_tensor_quantization = true;
    cfg.kv_cache_mode = ink::Dory2KvCacheMode::PerLoop;

    ink::RuntimeProfile p_per_loop;
    const size_t per_loop_bytes = static_cast<size_t>(4) * 262144u * cfg.kv_cache_bytes_per_token(2);
    cfg.fill_runtime_profile(p_per_loop, per_loop_bytes, 2.35, "Apple M5 Max", 98304.0, true, 32, false);
    EXPECT_EQ(p_per_loop.gpu_name, std::string("Apple M5 Max"));
    EXPECT_EQ(p_per_loop.weight_format, std::string("NVFP4+MXFP8"));
    EXPECT_EQ(p_per_loop.kv_format, std::string("BF16 (per_loop)"));
    EXPECT_TRUE(std::fabs(p_per_loop.kv_compression_ratio - 1.0) < 1e-6);
    EXPECT_TRUE(std::fabs(p_per_loop.kv_bytes_per_token - 49152.0) < 1e-6);
    EXPECT_TRUE(std::fabs(p_per_loop.kv_total_mib - 49152.0) < 1e-3);
    EXPECT_TRUE(std::fabs(p_per_loop.model_load_s - 2.35) < 1e-6);
    EXPECT_TRUE(std::fabs(p_per_loop.vram_total_mib - 98304.0) < 1e-6);
    EXPECT_TRUE(p_per_loop.unified_memory);
    EXPECT_EQ(p_per_loop.prefix_snapshots, 32);

    cfg.has_per_tensor_quantization = false;
    cfg.kv_cache_mode = ink::Dory2KvCacheMode::LastLoop;
    ink::RuntimeProfile p_last_loop;
    const size_t last_loop_bytes = static_cast<size_t>(4) * 262144u * cfg.kv_cache_bytes_per_token(2);
    cfg.fill_runtime_profile(p_last_loop, last_loop_bytes, 1.8, "NVIDIA GB10", 122880.0, true, 32, false);
    EXPECT_EQ(p_last_loop.weight_format, std::string("BF16"));
    EXPECT_EQ(p_last_loop.kv_format, std::string("BF16 (last_loop)"));
    EXPECT_TRUE(std::fabs(p_last_loop.kv_compression_ratio - 1.0) < 1e-6);
    EXPECT_TRUE(std::fabs(p_last_loop.kv_bytes_per_token - 24576.0) < 1e-6);
    EXPECT_TRUE(std::fabs(p_last_loop.kv_total_mib - 24576.0) < 1e-3);

    cfg.has_per_tensor_quantization = true;
    ink::RuntimeProfile p_fp8;
    const size_t fp8_bytes = static_cast<size_t>(4) * 262144u * 6u * 2u * 8u * (128u + sizeof(float));
    cfg.fill_runtime_profile(p_fp8, fp8_bytes, 1.9, "Apple M4", 12288.0, true, 32, true);
    EXPECT_EQ(p_fp8.kv_format, std::string("FP8 (last_loop)"));
    EXPECT_TRUE(std::fabs(p_fp8.kv_bytes_per_token - 12672.0) < 1e-6);
    EXPECT_TRUE(std::fabs(p_fp8.kv_compression_ratio - (256.0 / 132.0)) < 1e-6);

    struct MockDory2ProfiledModel {
        ink::Dory2Config c;
        size_t kv_bytes = 0;
        void fill_runtime_profile(ink::RuntimeProfile& p) const {
            c.fill_runtime_profile(p, kv_bytes, 1.42, "Apple M5 Max", 98304.0, true, 32, false);
        }
    };
    MockDory2ProfiledModel mock{cfg, last_loop_bytes};
    ink::RuntimeProfile collected = ink::collect_runtime_profile(mock);
    EXPECT_EQ(collected.gpu_name, std::string("Apple M5 Max"));
    EXPECT_EQ(collected.weight_format, std::string("NVFP4+MXFP8"));
    EXPECT_TRUE(!collected.cpu_isa.empty());

    ink::ServerMetrics metrics("Dory2.0-4B", "metal", 4, 262144, false, false);
    metrics.set_runtime_profile(collected);
    auto st = json::parse(metrics.format_status_json());
    EXPECT_TRUE(st["runtime_profile"]["available"].as_bool(false));
    EXPECT_EQ(st["runtime_profile"]["gpu_name"].as_str(), std::string("Apple M5 Max"));
    EXPECT_EQ(st["runtime_profile"]["weight_format"].as_str(), std::string("NVFP4+MXFP8"));
    EXPECT_EQ(st["runtime_profile"]["kv_format"].as_str(), std::string("BF16 (last_loop)"));
    EXPECT_TRUE(std::fabs(st["runtime_profile"]["kv_compression_ratio"].as_double(0.0) - 1.0) < 1e-6);
    EXPECT_TRUE(std::fabs(st["runtime_profile"]["model_load_s"].as_double(0.0) - 1.42) < 1e-6);
}
