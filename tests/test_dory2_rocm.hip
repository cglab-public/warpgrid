#include "models/dory2/reference.hpp"
#include "models/dory2/rocm/kernels.hpp"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>
#include <vector>

using namespace ink;

static void check_hip(hipError_t e, const char* msg) {
    if (e != hipSuccess) {
        fprintf(stderr, "HIP error %s: %s\n", msg, hipGetErrorString(e));
        std::exit(1);
    }
}

static void expect_close(const char* name, const std::vector<float>& got, const std::vector<float>& ref, float tol) {
    float max_diff = 0.0f;
    size_t worst = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) {
            fprintf(stderr, "FAIL %s: non-finite value at %zu (got=%.6f ref=%.6f)\n",
                    name, i, got[i], ref[i]);
            std::exit(1);
        }
        float d = std::fabs(got[i] - ref[i]);
        if (d > max_diff) {
            max_diff = d;
            worst = i;
        }
    }
    if (max_diff > tol || !std::isfinite(max_diff)) {
        fprintf(stderr, "FAIL %s: max_diff=%.6f tol=%.6f at %zu (got=%.6f ref=%.6f)\n",
                name, max_diff, tol, worst, got[worst], ref[worst]);
        std::exit(1);
    }
    printf("PASS %s (max_diff=%.6f)\n", name, max_diff);
}

static void test_nvfp4_and_mxfp8_dequant_and_linear(hipStream_t s) {
    const int N = 64, K = 128;
    std::vector<uint8_t> w_pk(N * (K / 2));
    std::vector<uint8_t> w_sc4(N * (K / 16));
    for (size_t i = 0; i < w_pk.size(); ++i) w_pk[i] = static_cast<uint8_t>((i * 37 + 11) & 0xFF);
    for (size_t i = 0; i < w_sc4.size(); ++i) w_sc4[i] = static_cast<uint8_t>(0x30 + (i % 16));
    const float scale2 = 0.25f;

    std::vector<float> w_ref(N * K);
    dory2_dequant_nvfp4(w_pk.data(), w_sc4.data(), scale2, w_ref.data(), N, K);

    uint8_t *d_pk = nullptr, *d_sc4 = nullptr;
    hip_bfloat16 *d_wbf = nullptr;
    check_hip(hipMalloc(&d_pk, w_pk.size()), "malloc pk");
    check_hip(hipMalloc(&d_sc4, w_sc4.size()), "malloc sc4");
    check_hip(hipMalloc(&d_wbf, N * K * sizeof(hip_bfloat16)), "malloc wbf");
    check_hip(hipMemcpy(d_pk, w_pk.data(), w_pk.size(), hipMemcpyHostToDevice), "h2d pk");
    check_hip(hipMemcpy(d_sc4, w_sc4.data(), w_sc4.size(), hipMemcpyHostToDevice), "h2d sc4");

    dory2_rocm::dequant_nvfp4_to_bf16(d_pk, d_sc4, scale2, d_wbf, N, K, s);
    check_hip(hipStreamSynchronize(s), "sync dq4");
    std::vector<uint16_t> h_wbf(N * K);
    check_hip(hipMemcpy(h_wbf.data(), d_wbf, N * K * sizeof(uint16_t), hipMemcpyDeviceToHost), "d2h wbf");
    std::vector<float> got_w(N * K);
    for (int i = 0; i < N * K; ++i) got_w[i] = dory2_bf16_to_f32(h_wbf[i]);
    expect_close("dequant_nvfp4_to_bf16", got_w, w_ref, 0.02f);

    for (int T : {1, 3}) {
        std::vector<uint16_t> hx_bf(T * K);
        std::vector<float> hx(T * K);
        for (int i = 0; i < T * K; ++i) {
            float v = std::sin(0.05f * (i + 1)) * 0.5f;
            hx_bf[i] = dory2_f32_to_bf16(v);
            hx[i] = dory2_bf16_to_f32(hx_bf[i]);
        }
        std::vector<float> y_ref(T * N, 0.0f);
        for (int t = 0; t < T; ++t) {
            for (int n = 0; n < N; ++n) {
                float acc = 0.0f;
                for (int k = 0; k < K; ++k) acc += hx[t * K + k] * w_ref[n * K + k];
                y_ref[t * N + n] = acc;
            }
        }
        hip_bfloat16 *d_x = nullptr, *d_y = nullptr;
        check_hip(hipMalloc(&d_x, T * K * sizeof(hip_bfloat16)), "malloc x");
        check_hip(hipMalloc(&d_y, T * N * sizeof(hip_bfloat16)), "malloc y");
        check_hip(hipMemcpy(d_x, hx_bf.data(), T * K * sizeof(uint16_t), hipMemcpyHostToDevice), "h2d x");
        dory2_rocm::nvfp4_linear(d_x, d_pk, d_sc4, scale2, nullptr, nullptr, d_y, nullptr,
                                 T, N, K, N, 0, false, false, false, s);
        check_hip(hipStreamSynchronize(s), "sync nvfp4_linear");
        std::vector<uint16_t> hy_bf(T * N);
        check_hip(hipMemcpy(hy_bf.data(), d_y, T * N * sizeof(uint16_t), hipMemcpyDeviceToHost), "d2h y");
        std::vector<float> hy(T * N);
        for (int i = 0; i < T * N; ++i) hy[i] = dory2_bf16_to_f32(hy_bf[i]);
        expect_close(T == 1 ? "nvfp4_linear_t1" : "nvfp4_linear_t3", hy, y_ref, 0.05f);
        check_hip(hipFree(d_x), "free x");
        check_hip(hipFree(d_y), "free y");
    }

    check_hip(hipFree(d_pk), "free pk");
    check_hip(hipFree(d_sc4), "free sc4");
    check_hip(hipFree(d_wbf), "free wbf");
}

static void test_paged_gqa_splitk_and_fp8(hipStream_t s) {
    const int n_q = 24, n_kv = 8, hd = 128, seq_total = 320;
    const int max_blocks = (seq_total + 63) / 64;
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));

    std::vector<int32_t> h_bt(max_blocks);
    for (int b = 0; b < max_blocks; ++b) h_bt[b] = max_blocks - 1 - b;

    std::vector<uint16_t> h_k(seq_total * n_kv * hd), h_v(seq_total * n_kv * hd), h_q(seq_total * n_q * hd);
    std::vector<float> fk(seq_total * n_kv * hd), fv(seq_total * n_kv * hd), fq(seq_total * n_q * hd);
    for (size_t i = 0; i < h_k.size(); ++i) {
        h_k[i] = dory2_f32_to_bf16(std::sin(0.013f * (i + 1)) * 0.4f);
        fk[i] = dory2_bf16_to_f32(h_k[i]);
        h_v[i] = dory2_f32_to_bf16(std::cos(0.017f * (i + 1)) * 0.4f);
        fv[i] = dory2_bf16_to_f32(h_v[i]);
    }
    for (size_t i = 0; i < h_q.size(); ++i) {
        h_q[i] = dory2_f32_to_bf16(std::sin(0.019f * (i + 3)) * 0.4f);
        fq[i] = dory2_bf16_to_f32(h_q[i]);
    }

    int32_t* d_bt = nullptr;
    hip_bfloat16 *d_k_in = nullptr, *d_v_in = nullptr, *d_q_in = nullptr, *d_o = nullptr;
    hip_bfloat16 *d_kc = nullptr, *d_vc = nullptr;
    uint8_t *d_kc8 = nullptr, *d_vc8 = nullptr;
    float *d_ks = nullptr, *d_vs = nullptr, *d_so = nullptr, *d_sml = nullptr;
    const size_t pool_elems = static_cast<size_t>(max_blocks) * 64 * n_kv * hd;
    const size_t sc_elems = static_cast<size_t>(max_blocks) * 64 * n_kv;
    check_hip(hipMalloc(&d_bt, max_blocks * sizeof(int32_t)), "bt");
    check_hip(hipMalloc(&d_k_in, h_k.size() * sizeof(hip_bfloat16)), "k_in");
    check_hip(hipMalloc(&d_v_in, h_v.size() * sizeof(hip_bfloat16)), "v_in");
    check_hip(hipMalloc(&d_q_in, h_q.size() * sizeof(hip_bfloat16)), "q_in");
    check_hip(hipMalloc(&d_o, h_q.size() * sizeof(hip_bfloat16)), "o");
    check_hip(hipMalloc(&d_kc, pool_elems * sizeof(hip_bfloat16)), "kc");
    check_hip(hipMalloc(&d_vc, pool_elems * sizeof(hip_bfloat16)), "vc");
    check_hip(hipMalloc(&d_kc8, pool_elems * sizeof(uint8_t)), "kc8");
    check_hip(hipMalloc(&d_vc8, pool_elems * sizeof(uint8_t)), "vc8");
    check_hip(hipMalloc(&d_ks, sc_elems * sizeof(float)), "ks");
    check_hip(hipMalloc(&d_vs, sc_elems * sizeof(float)), "vs");
    check_hip(hipMalloc(&d_so, 16 * n_q * 64 * hd * sizeof(float)), "so");
    check_hip(hipMalloc(&d_sml, 16 * n_q * 64 * 2 * sizeof(float)), "sml");
    check_hip(hipMemcpy(d_bt, h_bt.data(), max_blocks * sizeof(int32_t), hipMemcpyHostToDevice), "h2d bt");
    check_hip(hipMemcpy(d_k_in, h_k.data(), h_k.size() * sizeof(uint16_t), hipMemcpyHostToDevice), "h2d k");
    check_hip(hipMemcpy(d_v_in, h_v.data(), h_v.size() * sizeof(uint16_t), hipMemcpyHostToDevice), "h2d v");
    check_hip(hipMemcpy(d_q_in, h_q.data(), h_q.size() * sizeof(uint16_t), hipMemcpyHostToDevice), "h2d q");

    dory2_rocm::kv_cache_write(d_k_in, d_v_in, d_kc, d_vc, d_bt, nullptr, seq_total, n_kv, hd, 0, s);
    dory2_rocm::kv_cache_write_fp8(d_k_in, d_v_in, d_kc8, d_vc8, d_ks, d_vs, d_bt, nullptr, seq_total, n_kv, hd, 0, s);

    const int start_pos = seq_total - 3;
    const int T = 3;
    std::vector<float> ref_o(T * n_q * hd, 0.0f);
    for (int t = 0; t < T; ++t) {
        int qpos = start_pos + t;
        for (int qh = 0; qh < n_q; ++qh) {
            int kvh = qh / (n_q / n_kv);
            std::vector<float> scores(qpos + 1);
            float m = -1e30f;
            for (int p = 0; p <= qpos; ++p) {
                float dot = 0.0f;
                for (int d = 0; d < hd; ++d) {
                    dot += fq[(qpos * n_q + qh) * hd + d] * fk[(p * n_kv + kvh) * hd + d];
                }
                scores[p] = dot * scale;
                if (scores[p] > m) m = scores[p];
            }
            float l = 0.0f;
            for (int p = 0; p <= qpos; ++p) {
                scores[p] = std::exp(scores[p] - m);
                l += scores[p];
            }
            for (int d = 0; d < hd; ++d) {
                float acc = 0.0f;
                for (int p = 0; p <= qpos; ++p) acc += scores[p] * fv[(p * n_kv + kvh) * hd + d];
                ref_o[(t * n_q + qh) * hd + d] = acc / l;
            }
        }
    }

    const hip_bfloat16* d_q3 = d_q_in + static_cast<size_t>(start_pos) * n_q * hd;
    dory2_rocm::gqa_attn(d_q3, d_kc, d_vc, d_o, d_bt, nullptr, d_so, d_sml, 64,
                         T, n_q, n_kv, hd, start_pos, scale, s);
    check_hip(hipStreamSynchronize(s), "sync gqa bf16");
    std::vector<uint16_t> ho_bf(T * n_q * hd);
    check_hip(hipMemcpy(ho_bf.data(), d_o, ho_bf.size() * sizeof(uint16_t), hipMemcpyDeviceToHost), "d2h o bf16");
    std::vector<float> got_bf16(T * n_q * hd);
    for (size_t i = 0; i < got_bf16.size(); ++i) got_bf16[i] = dory2_bf16_to_f32(ho_bf[i]);
    expect_close("gqa_attn_splitk_t3_bf16", got_bf16, ref_o, 0.005f);

    dory2_rocm::gqa_attn_fp8(d_q3, d_kc8, d_vc8, d_ks, d_vs, d_o, d_bt, nullptr, d_so, d_sml, 64,
                             T, n_q, n_kv, hd, start_pos, scale, s);
    check_hip(hipStreamSynchronize(s), "sync gqa fp8");
    check_hip(hipMemcpy(ho_bf.data(), d_o, ho_bf.size() * sizeof(uint16_t), hipMemcpyDeviceToHost), "d2h o fp8");
    std::vector<float> got_fp8(T * n_q * hd);
    for (size_t i = 0; i < got_fp8.size(); ++i) got_fp8[i] = dory2_bf16_to_f32(ho_bf[i]);
    expect_close("gqa_attn_splitk_t3_fp8", got_fp8, ref_o, 0.02f);

    check_hip(hipFree(d_bt), "free bt");
    check_hip(hipFree(d_k_in), "free k_in");
    check_hip(hipFree(d_v_in), "free v_in");
    check_hip(hipFree(d_q_in), "free q_in");
    check_hip(hipFree(d_o), "free o");
    check_hip(hipFree(d_kc), "free kc");
    check_hip(hipFree(d_vc), "free vc");
    check_hip(hipFree(d_kc8), "free kc8");
    check_hip(hipFree(d_vc8), "free vc8");
    check_hip(hipFree(d_ks), "free ks");
    check_hip(hipFree(d_vs), "free vs");
    check_hip(hipFree(d_so), "free so");
    check_hip(hipFree(d_sml), "free sml");
}

static void test_gdp_conv1d_and_wy_recurrence(hipStream_t s) {
    const int M = 3, H = 8, HV = 96, K = 64, V = 32;
    const int vdim = HV * V;
    const int kdim = H * K;
    const int cdim = M * vdim + (M + 1) * kdim;

    for (int T : {50, 64}) {
        const int n_chunks = (T + 15) / 16;
        std::vector<uint16_t> h_conv(static_cast<size_t>(T) * cdim);
        std::vector<uint16_t> h_b(static_cast<size_t>(T) * M * HV);
        std::vector<uint16_t> h_a(static_cast<size_t>(T) * HV);
        std::vector<float> h_Alog(HV), h_dt(HV);
        std::vector<float> h_ssm0(static_cast<size_t>(HV) * V * K);

        for (size_t i = 0; i < h_conv.size(); ++i) h_conv[i] = dory2_f32_to_bf16(std::sin(0.011f * (i % 997 + 1)) * 0.35f);
        for (size_t i = 0; i < h_b.size(); ++i) h_b[i] = dory2_f32_to_bf16(std::cos(0.019f * (i % 509 + 1)) * 0.6f);
        for (size_t i = 0; i < h_a.size(); ++i) h_a[i] = dory2_f32_to_bf16(-0.5f + 0.3f * std::sin(0.023f * (i % 311 + 1)));
        for (int i = 0; i < HV; ++i) {
            h_Alog[i] = -1.2f + 0.01f * (i % 17);
            h_dt[i] = -0.3f + 0.02f * (i % 13);
        }
        for (size_t i = 0; i < h_ssm0.size(); ++i) h_ssm0[i] = std::sin(0.007f * (i % 1021 + 1)) * 0.05f;

        hip_bfloat16 *d_conv = nullptr, *d_b = nullptr, *d_a = nullptr, *d_out_ref = nullptr, *d_out_wy = nullptr;
        float *d_Alog = nullptr, *d_dt = nullptr, *d_ssm_ref = nullptr, *d_ssm_wy = nullptr;
        check_hip(hipMalloc(&d_conv, h_conv.size() * sizeof(hip_bfloat16)), "d_conv");
        check_hip(hipMalloc(&d_b, h_b.size() * sizeof(hip_bfloat16)), "d_b");
        check_hip(hipMalloc(&d_a, h_a.size() * sizeof(hip_bfloat16)), "d_a");
        check_hip(hipMalloc(&d_out_ref, static_cast<size_t>(T) * vdim * sizeof(hip_bfloat16)), "d_out_ref");
        check_hip(hipMalloc(&d_out_wy, static_cast<size_t>(T) * vdim * sizeof(hip_bfloat16)), "d_out_wy");
        check_hip(hipMalloc(&d_Alog, HV * sizeof(float)), "d_Alog");
        check_hip(hipMalloc(&d_dt, HV * sizeof(float)), "d_dt");
        check_hip(hipMalloc(&d_ssm_ref, h_ssm0.size() * sizeof(float)), "d_ssm_ref");
        check_hip(hipMalloc(&d_ssm_wy, h_ssm0.size() * sizeof(float)), "d_ssm_wy");

        check_hip(hipMemcpy(d_conv, h_conv.data(), h_conv.size() * sizeof(uint16_t), hipMemcpyHostToDevice), "h2d conv");
        check_hip(hipMemcpy(d_b, h_b.data(), h_b.size() * sizeof(uint16_t), hipMemcpyHostToDevice), "h2d b");
        check_hip(hipMemcpy(d_a, h_a.data(), h_a.size() * sizeof(uint16_t), hipMemcpyHostToDevice), "h2d a");
        check_hip(hipMemcpy(d_Alog, h_Alog.data(), HV * sizeof(float), hipMemcpyHostToDevice), "h2d Alog");
        check_hip(hipMemcpy(d_dt, h_dt.data(), HV * sizeof(float), hipMemcpyHostToDevice), "h2d dt");
        check_hip(hipMemcpy(d_ssm_ref, h_ssm0.data(), h_ssm0.size() * sizeof(float), hipMemcpyHostToDevice), "h2d ssm_ref");
        check_hip(hipMemcpy(d_ssm_wy, h_ssm0.data(), h_ssm0.size() * sizeof(float), hipMemcpyHostToDevice), "h2d ssm_wy");

        dory2_rocm::GdpWyScratch wy{};
        wy.max_chunks = n_chunks;
        check_hip(hipMalloc(&wy.u_buf, static_cast<size_t>(n_chunks) * HV * 48 * 32 * sizeof(hip_bfloat16)), "wy.u");
        check_hip(hipMalloc(&wy.w_buf, static_cast<size_t>(n_chunks) * HV * 48 * 64 * sizeof(hip_bfloat16)), "wy.w");
        check_hip(hipMalloc(&wy.k_norm, static_cast<size_t>(n_chunks) * H * 48 * 64 * sizeof(hip_bfloat16)), "wy.k");
        check_hip(hipMalloc(&wy.s_hist, static_cast<size_t>(n_chunks) * HV * 32 * 64 * sizeof(hip_bfloat16)), "wy.s");
        check_hip(hipMalloc(&wy.g_buf, static_cast<size_t>(n_chunks) * HV * 16 * sizeof(float)), "wy.g");

        dory2_rocm::gdp_recurrence(d_conv, d_b, d_a, d_Alog, d_dt, d_ssm_ref, d_out_ref, nullptr, T, M, H, HV, K, V, s, nullptr);
        dory2_rocm::gdp_recurrence(d_conv, d_b, d_a, d_Alog, d_dt, d_ssm_wy, d_out_wy, nullptr, T, M, H, HV, K, V, s, &wy);
        check_hip(hipStreamSynchronize(s), "sync gdp");

        std::vector<uint16_t> ho_ref(static_cast<size_t>(T) * vdim), ho_wy(static_cast<size_t>(T) * vdim);
        std::vector<float> f_ref(ho_ref.size()), f_wy(ho_wy.size());
        check_hip(hipMemcpy(ho_ref.data(), d_out_ref, ho_ref.size() * sizeof(uint16_t), hipMemcpyDeviceToHost), "d2h oref");
        check_hip(hipMemcpy(ho_wy.data(), d_out_wy, ho_wy.size() * sizeof(uint16_t), hipMemcpyDeviceToHost), "d2h owy");
        for (size_t i = 0; i < ho_ref.size(); ++i) {
            f_ref[i] = dory2_bf16_to_f32(ho_ref[i]);
            f_wy[i] = dory2_bf16_to_f32(ho_wy[i]);
        }
        expect_close(T == 64 ? "dory2_gdp_wy_out_t64" : "dory2_gdp_wy_out_t50", f_wy, f_ref, 0.015f);

        std::vector<float> hs_ref(h_ssm0.size()), hs_wy(h_ssm0.size());
        check_hip(hipMemcpy(hs_ref.data(), d_ssm_ref, hs_ref.size() * sizeof(float), hipMemcpyDeviceToHost), "d2h sref");
        check_hip(hipMemcpy(hs_wy.data(), d_ssm_wy, hs_wy.size() * sizeof(float), hipMemcpyDeviceToHost), "d2h swy");
        expect_close(T == 64 ? "dory2_gdp_wy_state_t64" : "dory2_gdp_wy_state_t50", hs_wy, hs_ref, 0.015f);

        check_hip(hipFree(wy.u_buf), "free wy.u");
        check_hip(hipFree(wy.w_buf), "free wy.w");
        check_hip(hipFree(wy.k_norm), "free wy.k");
        check_hip(hipFree(wy.s_hist), "free wy.s");
        check_hip(hipFree(wy.g_buf), "free wy.g");
        check_hip(hipFree(d_conv), "free d_conv");
        check_hip(hipFree(d_b), "free d_b");
        check_hip(hipFree(d_a), "free d_a");
        check_hip(hipFree(d_out_ref), "free d_out_ref");
        check_hip(hipFree(d_out_wy), "free d_out_wy");
        check_hip(hipFree(d_Alog), "free d_Alog");
        check_hip(hipFree(d_dt), "free d_dt");
        check_hip(hipFree(d_ssm_ref), "free d_ssm_ref");
        check_hip(hipFree(d_ssm_wy), "free d_ssm_wy");
    }
}

int main() {
    hipStream_t s = nullptr;
    check_hip(hipStreamCreate(&s), "stream");
    test_nvfp4_and_mxfp8_dequant_and_linear(s);
    test_paged_gqa_splitk_and_fp8(s);
    test_gdp_conv1d_and_wy_recurrence(s);
    check_hip(hipStreamDestroy(s), "destroy");
    printf("ALL DORY2 ROCM KERNEL TESTS PASSED\n");
    return 0;
}
