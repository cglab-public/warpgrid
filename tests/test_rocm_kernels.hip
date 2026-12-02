#include "../src/rocm/kernels_rocm.hpp"
#include "../src/sampling.hpp"
#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define CHECK_HIP(x) do { \
    hipError_t _e = (x); \
    if (_e != hipSuccess) { \
        fprintf(stderr, "HIP error %d (%s) at %s:%d\n", (int)_e, hipGetErrorString(_e), __FILE__, __LINE__); \
        exit(1); \
    } \
} while (0)

static int g_pass = 0;
static int g_fail = 0;

static void check_close(const char* name, const std::vector<float>& got, const std::vector<float>& ref, float atol, float rtol = 1e-2f) {
    float max_diff = 0.0f;
    float worst_limit = atol;
    size_t worst_idx = 0;
    bool failed = false;
    for (size_t i = 0; i < got.size(); ++i) {
        float d = std::fabs(got[i] - ref[i]);
        float limit = atol + rtol * std::fabs(ref[i]);
        if (std::isnan(got[i]) || std::isinf(got[i]) || d > limit) {
            if (!failed || d > max_diff) {
                max_diff = d;
                worst_limit = limit;
                worst_idx = i;
            }
            failed = true;
        } else if (!failed && d > max_diff) {
            max_diff = d;
            worst_limit = limit;
            worst_idx = i;
        }
    }
    if (failed) {
        fprintf(stderr, "FAIL %-40s max_diff=%.6g (limit=%.6g) at idx=%zu (got=%.6g ref=%.6g)\n",
                name, max_diff, worst_limit, worst_idx, got[worst_idx], ref[worst_idx]);
        ++g_fail;
    } else {
        printf("PASS %-40s max_diff=%.6g (limit=%.6g)\n", name, max_diff, worst_limit);
        ++g_pass;
    }
}

static void check_true(const char* name, bool ok) {
    if (ok) {
        printf("PASS %s\n", name);
        ++g_pass;
    } else {
        fprintf(stderr, "FAIL %s\n", name);
        ++g_fail;
    }
}

static __hip_bfloat16 h_f2bf(float x) {
    return __float2bfloat16(x);
}

static float h_bf2f(__hip_bfloat16 x) {
    return __bfloat162float(x);
}

static float cpu_e2m1(uint8_t nib) {
    static const float lut[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return lut[nib & 0xF];
}

static float cpu_e4m3(uint8_t b) {
    int sign = (b >> 7) & 1;
    int exp = (b >> 3) & 0xF;
    int mant = b & 0x7;
    if (exp == 15 && mant == 7) return 0.0f;
    float val;
    if (exp == 0) {
        val = std::ldexp((float)mant, -9);
    } else {
        val = std::ldexp(1.0f + (float)mant / 8.0f, exp - 7);
    }
    return sign ? -val : val;
}

static float cpu_ue8m0(uint8_t e) {
    if (e == 0) return 5.877471754111438e-39f;
    if (e == 255) return NAN;
    uint32_t bits = (uint32_t)e << 23;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

static void test_rmsnorm() {
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    const int T = 7, D = 2304;
    const float eps = 1e-6f;
    std::vector<__hip_bfloat16> hx(T * D), hw(D), ho(T * D);
    for (int i = 0; i < T * D; ++i) hx[i] = h_f2bf(dist(rng));
    for (int i = 0; i < D; ++i) hw[i] = h_f2bf(0.5f + 0.5f * dist(rng));

    std::vector<float> ref(T * D);
    for (int t = 0; t < T; ++t) {
        float ss = 0.0f;
        for (int d = 0; d < D; ++d) {
            float v = h_bf2f(hx[t * D + d]);
            ss += v * v;
        }
        float rstd = 1.0f / std::sqrt(ss / D + eps);
        for (int d = 0; d < D; ++d) {
            ref[t * D + d] = h_bf2f(hx[t * D + d]) * rstd * h_bf2f(hw[d]);
        }
    }

    __hip_bfloat16 *dx, *dw, *dout;
    CHECK_HIP(hipMalloc(&dx, hx.size() * 2));
    CHECK_HIP(hipMalloc(&dw, hw.size() * 2));
    CHECK_HIP(hipMalloc(&dout, ho.size() * 2));
    CHECK_HIP(hipMemcpy(dx, hx.data(), hx.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dw, hw.data(), hw.size() * 2, hipMemcpyHostToDevice));

    ink::launch_rmsnorm(dx, dw, dout, T, D, eps, nullptr);
    CHECK_HIP(hipDeviceSynchronize());
    CHECK_HIP(hipMemcpy(ho.data(), dout, ho.size() * 2, hipMemcpyDeviceToHost));

    std::vector<float> got(T * D);
    for (int i = 0; i < T * D; ++i) got[i] = h_bf2f(ho[i]);
    check_close("rmsnorm", got, ref, 2e-2f);

    CHECK_HIP(hipFree(dx));
    CHECK_HIP(hipFree(dw));
    CHECK_HIP(hipFree(dout));
}

static void test_sconv_static_and_dynamic() {
    std::mt19937 rng(123);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    const int T = 6, C = 1024;
    std::vector<__hip_bfloat16> hx(T * C), hw(C * 4), hs(3 * C), ho(T * C), hsnap(T * 3 * C);
    for (auto& v : hx) v = h_f2bf(dist(rng));
    for (auto& v : hw) v = h_f2bf(dist(rng));
    for (auto& v : hs) v = h_f2bf(dist(rng));

    std::vector<float> ref(T * C);
    std::vector<float> st(3 * C);
    for (int i = 0; i < 3 * C; ++i) st[i] = h_bf2f(hs[i]);
    const float inv_sqrt5 = 0.44721359549995793f;
    for (int t = 0; t < T; ++t) {
        for (int c = 0; c < C; ++c) {
            float xt = h_bf2f(hx[t * C + c]);
            float y = (h_bf2f(hw[c * 4 + 0]) * st[0 * C + c] +
                       h_bf2f(hw[c * 4 + 1]) * st[1 * C + c] +
                       h_bf2f(hw[c * 4 + 2]) * st[2 * C + c] +
                       h_bf2f(hw[c * 4 + 3]) * xt + xt) * inv_sqrt5;
            ref[t * C + c] = y;
            st[0 * C + c] = st[1 * C + c];
            st[1 * C + c] = st[2 * C + c];
            st[2 * C + c] = xt;
        }
    }

    __hip_bfloat16 *dx, *dw, *ds, *dout, *dsnap;
    CHECK_HIP(hipMalloc(&dx, hx.size() * 2));
    CHECK_HIP(hipMalloc(&dw, hw.size() * 2));
    CHECK_HIP(hipMalloc(&ds, hs.size() * 2));
    CHECK_HIP(hipMalloc(&dout, ho.size() * 2));
    CHECK_HIP(hipMalloc(&dsnap, hsnap.size() * 2));
    CHECK_HIP(hipMemcpy(dx, hx.data(), hx.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dw, hw.data(), hw.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(ds, hs.data(), hs.size() * 2, hipMemcpyHostToDevice));

    ink::launch_sconv_static(dx, dw, ds, dout, T, C, nullptr, dsnap);
    CHECK_HIP(hipDeviceSynchronize());
    CHECK_HIP(hipMemcpy(ho.data(), dout, ho.size() * 2, hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(hsnap.data(), dsnap, hsnap.size() * 2, hipMemcpyDeviceToHost));

    std::vector<float> got(T * C);
    for (int i = 0; i < T * C; ++i) got[i] = h_bf2f(ho[i]);
    check_close("sconv_static", got, ref, 2e-2f);

    std::vector<float> got_last_snap(3 * C);
    for (int i = 0; i < 3 * C; ++i) got_last_snap[i] = h_bf2f(hsnap[(T - 1) * 3 * C + i]);
    check_close("sconv_static_snap", got_last_snap, st, 2e-2f);

    const int n_kv_heads = 8, head_dim = 128;
    std::vector<__hip_bfloat16> hsw(4 * C), hdw(T * n_kv_heads * 4);
    for (auto& v : hsw) v = h_f2bf(dist(rng));
    for (auto& v : hdw) v = h_f2bf(dist(rng));
    for (int i = 0; i < 3 * C; ++i) st[i] = h_bf2f(hs[i]);
    for (int t = 0; t < T; ++t) {
        for (int c = 0; c < C; ++c) {
            int h = c / head_dim;
            float xt = h_bf2f(hx[t * C + c]);
            float tap0 = h_bf2f(hsw[0 * C + c]) + h_bf2f(hdw[t * n_kv_heads * 4 + h * 4 + 0]);
            float tap1 = h_bf2f(hsw[1 * C + c]) + h_bf2f(hdw[t * n_kv_heads * 4 + h * 4 + 1]);
            float tap2 = h_bf2f(hsw[2 * C + c]) + h_bf2f(hdw[t * n_kv_heads * 4 + h * 4 + 2]);
            float tap3 = h_bf2f(hsw[3 * C + c]) + h_bf2f(hdw[t * n_kv_heads * 4 + h * 4 + 3]);
            ref[t * C + c] = (tap0 * xt + tap1 * st[2 * C + c] + tap2 * st[1 * C + c] + tap3 * st[0 * C + c] + xt) / 3.0f;
            st[0 * C + c] = st[1 * C + c];
            st[1 * C + c] = st[2 * C + c];
            st[2 * C + c] = xt;
        }
    }

    __hip_bfloat16 *dsw, *ddw;
    CHECK_HIP(hipMalloc(&dsw, hsw.size() * 2));
    CHECK_HIP(hipMalloc(&ddw, hdw.size() * 2));
    CHECK_HIP(hipMemcpy(dsw, hsw.data(), hsw.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(ddw, hdw.data(), hdw.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(ds, hs.data(), hs.size() * 2, hipMemcpyHostToDevice));

    ink::launch_sconv_dynamic(dx, dsw, ddw, ds, dout, T, n_kv_heads, head_dim, nullptr, dsnap);
    CHECK_HIP(hipDeviceSynchronize());
    CHECK_HIP(hipMemcpy(ho.data(), dout, ho.size() * 2, hipMemcpyDeviceToHost));
    for (int i = 0; i < T * C; ++i) got[i] = h_bf2f(ho[i]);
    check_close("sconv_dynamic", got, ref, 2e-2f);

    CHECK_HIP(hipFree(dx));
    CHECK_HIP(hipFree(dw));
    CHECK_HIP(hipFree(ds));
    CHECK_HIP(hipFree(dout));
    CHECK_HIP(hipFree(dsnap));
    CHECK_HIP(hipFree(dsw));
    CHECK_HIP(hipFree(ddw));
}

static void test_moe_nvfp4_and_mxfp8() {
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> fdist(-0.5f, 0.5f);
    std::uniform_int_distribution<int> u8dist(0, 255);
    std::uniform_int_distribution<int> scdist(48, 72);

    const int T = 2, D = 256, inter = 128, E = 4, K = 2;
    const float gate_cap = 4.0f, up_cap = 25.0f;

    std::vector<__hip_bfloat16> hx(T * D), ho(T * D);
    for (auto& v : hx) v = h_f2bf(fdist(rng));
    std::vector<int32_t> topk_ids = {0, 2, 1, 3};
    std::vector<float> topk_w = {0.6f, 0.4f, 0.3f, 0.7f};

    std::vector<uint8_t> w13_u8(E * 2 * inter * (D / 2));
    std::vector<uint8_t> w13_sc(E * 2 * inter * (D / 16));
    std::vector<float> w13_amax = {1.2f, 0.9f, 1.5f, 1.1f};
    float w13_denom = 6.0f;

    std::vector<uint8_t> w2_u8(E * D * (inter / 2));
    std::vector<uint8_t> w2_sc(E * D * (inter / 16));
    std::vector<float> w2_amax = {0.8f, 1.3f, 0.7f, 1.0f};
    float w2_denom = 6.0f;

    for (auto& b : w13_u8) b = (uint8_t)u8dist(rng);
    for (auto& b : w13_sc) b = (uint8_t)scdist(rng);
    for (auto& b : w2_u8) b = (uint8_t)u8dist(rng);
    for (auto& b : w2_sc) b = (uint8_t)scdist(rng);

    std::vector<float> ref_nvfp4(T * D, 0.0f);
    for (int t = 0; t < T; ++t) {
        for (int k = 0; k < K; ++k) {
            int e = topk_ids[t * K + k];
            float gamma = topk_w[t * K + k];
            float gs13 = w13_amax[e] / w13_denom;
            float gs2 = w2_amax[e] / w2_denom;
            std::vector<float> act(inter);
            for (int j = 0; j < inter; ++j) {
                float ag = 0.0f, au = 0.0f;
                for (int blk = 0; blk < D / 16; ++blk) {
                    float bsg = cpu_e4m3(w13_sc[((e * 2 * inter) + 2 * j) * (D / 16) + blk]);
                    float bsu = cpu_e4m3(w13_sc[((e * 2 * inter) + 2 * j + 1) * (D / 16) + blk]);
                    float lg = 0.0f, lu = 0.0f;
                    for (int bi = 0; bi < 8; ++bi) {
                        uint8_t bg = w13_u8[((e * 2 * inter) + 2 * j) * (D / 2) + blk * 8 + bi];
                        uint8_t bu = w13_u8[((e * 2 * inter) + 2 * j + 1) * (D / 2) + blk * 8 + bi];
                        float x0 = h_bf2f(hx[t * D + blk * 16 + bi * 2]);
                        float x1 = h_bf2f(hx[t * D + blk * 16 + bi * 2 + 1]);
                        lg += cpu_e2m1(bg & 0xF) * x0 + cpu_e2m1(bg >> 4) * x1;
                        lu += cpu_e2m1(bu & 0xF) * x0 + cpu_e2m1(bu >> 4) * x1;
                    }
                    ag += lg * bsg;
                    au += lu * bsu;
                }
                ag *= gs13;
                au *= gs13;
                float sig = 1.0f / (1.0f + std::exp(-ag));
                float gc = std::tanh(ag / gate_cap) * gate_cap;
                float uc = std::tanh(au / up_cap) * up_cap;
                act[j] = h_bf2f(h_f2bf((gc * sig * uc) * gamma));
            }
            for (int d = 0; d < D; ++d) {
                float acc = 0.0f;
                for (int blk = 0; blk < inter / 16; ++blk) {
                    float bs = cpu_e4m3(w2_sc[(e * D + d) * (inter / 16) + blk]);
                    float loc = 0.0f;
                    for (int bi = 0; bi < 8; ++bi) {
                        uint8_t bw = w2_u8[(e * D + d) * (inter / 2) + blk * 8 + bi];
                        loc += cpu_e2m1(bw & 0xF) * act[blk * 16 + bi * 2]
                             + cpu_e2m1(bw >> 4) * act[blk * 16 + bi * 2 + 1];
                    }
                    acc += loc * bs;
                }
                ref_nvfp4[t * D + d] += acc * gs2;
            }
        }
    }

    __hip_bfloat16 *dx, *dout;
    int32_t *d_ids;
    float *d_w, *d_act, *d_a13, *d_d13, *d_a2, *d_d2;
    uint8_t *d_w13, *d_s13, *d_w2, *d_s2;
    CHECK_HIP(hipMalloc(&dx, hx.size() * 2));
    CHECK_HIP(hipMalloc(&dout, ho.size() * 2));
    CHECK_HIP(hipMalloc(&d_ids, topk_ids.size() * 4));
    CHECK_HIP(hipMalloc(&d_w, topk_w.size() * 4));
    CHECK_HIP(hipMalloc(&d_act, T * K * inter * 4));
    CHECK_HIP(hipMalloc(&d_w13, w13_u8.size()));
    CHECK_HIP(hipMalloc(&d_s13, w13_sc.size()));
    CHECK_HIP(hipMalloc(&d_a13, E * 4));
    CHECK_HIP(hipMalloc(&d_d13, 4));
    CHECK_HIP(hipMalloc(&d_w2, w2_u8.size()));
    CHECK_HIP(hipMalloc(&d_s2, w2_sc.size()));
    CHECK_HIP(hipMalloc(&d_a2, E * 4));
    CHECK_HIP(hipMalloc(&d_d2, 4));

    CHECK_HIP(hipMemcpy(dx, hx.data(), hx.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_ids, topk_ids.data(), topk_ids.size() * 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_w, topk_w.data(), topk_w.size() * 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_w13, w13_u8.data(), w13_u8.size(), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_s13, w13_sc.data(), w13_sc.size(), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_a13, w13_amax.data(), E * 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_d13, &w13_denom, 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_w2, w2_u8.data(), w2_u8.size(), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_s2, w2_sc.data(), w2_sc.size(), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_a2, w2_amax.data(), E * 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_d2, &w2_denom, 4, hipMemcpyHostToDevice));

    ink::launch_moe_nvfp4(dx, d_ids, d_w, d_w13, d_s13, d_a13, d_d13,
                          d_w2, d_s2, d_a2, d_d2, d_act, dout,
                          T, D, inter, K, gate_cap, up_cap, nullptr);
    CHECK_HIP(hipDeviceSynchronize());
    CHECK_HIP(hipMemcpy(ho.data(), dout, ho.size() * 2, hipMemcpyDeviceToHost));
    std::vector<float> got(T * D);
    for (int i = 0; i < T * D; ++i) got[i] = h_bf2f(ho[i]);
    check_close("moe_nvfp4", got, ref_nvfp4, 1e-1f);

    std::vector<uint8_t> mx_w13(E * 2 * inter * D);
    std::vector<uint8_t> mx_s13(E * 2 * inter * (D / 32));
    std::vector<uint8_t> mx_w2(E * D * inter);
    std::vector<uint8_t> mx_s2(E * D * (inter / 32));
    std::uniform_int_distribution<int> e8dist(124, 129);
    for (auto& b : mx_w13) b = (uint8_t)(u8dist(rng) & 0x7F);
    for (auto& b : mx_s13) b = (uint8_t)e8dist(rng);
    for (auto& b : mx_w2) b = (uint8_t)(u8dist(rng) & 0x7F);
    for (auto& b : mx_s2) b = (uint8_t)e8dist(rng);

    std::vector<float> ref_mx(T * D, 0.0f);
    for (int t = 0; t < T; ++t) {
        for (int k = 0; k < K; ++k) {
            int e = topk_ids[t * K + k];
            float gamma = topk_w[t * K + k];
            std::vector<float> act(inter);
            for (int j = 0; j < inter; ++j) {
                float ag = 0.0f, au = 0.0f;
                for (int blk = 0; blk < D / 32; ++blk) {
                    float bsg = cpu_ue8m0(mx_s13[((e * 2 * inter) + 2 * j) * (D / 32) + blk]);
                    float bsu = cpu_ue8m0(mx_s13[((e * 2 * inter) + 2 * j + 1) * (D / 32) + blk]);
                    float lg = 0.0f, lu = 0.0f;
                    for (int i = 0; i < 32; ++i) {
                        float xv = h_bf2f(hx[t * D + blk * 32 + i]);
                        lg += cpu_e4m3(mx_w13[((e * 2 * inter) + 2 * j) * D + blk * 32 + i]) * xv;
                        lu += cpu_e4m3(mx_w13[((e * 2 * inter) + 2 * j + 1) * D + blk * 32 + i]) * xv;
                    }
                    ag += lg * bsg;
                    au += lu * bsu;
                }
                float sig = 1.0f / (1.0f + std::exp(-ag));
                float gc = std::tanh(ag / gate_cap) * gate_cap;
                float uc = std::tanh(au / up_cap) * up_cap;
                act[j] = h_bf2f(h_f2bf((gc * sig * uc) * gamma));
            }
            for (int d = 0; d < D; ++d) {
                float acc = 0.0f;
                for (int blk = 0; blk < inter / 32; ++blk) {
                    float bs = cpu_ue8m0(mx_s2[(e * D + d) * (inter / 32) + blk]);
                    float loc = 0.0f;
                    for (int i = 0; i < 32; ++i) {
                        loc += cpu_e4m3(mx_w2[(e * D + d) * inter + blk * 32 + i]) * act[blk * 32 + i];
                    }
                    acc += loc * bs;
                }
                ref_mx[t * D + d] += acc;
            }
        }
    }

    uint8_t *dm13, *dms13, *dm2, *dms2;
    CHECK_HIP(hipMalloc(&dm13, mx_w13.size()));
    CHECK_HIP(hipMalloc(&dms13, mx_s13.size()));
    CHECK_HIP(hipMalloc(&dm2, mx_w2.size()));
    CHECK_HIP(hipMalloc(&dms2, mx_s2.size()));
    CHECK_HIP(hipMemcpy(dm13, mx_w13.data(), mx_w13.size(), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dms13, mx_s13.data(), mx_s13.size(), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dm2, mx_w2.data(), mx_w2.size(), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dms2, mx_s2.data(), mx_s2.size(), hipMemcpyHostToDevice));

    ink::launch_moe_mxfp8(dx, d_ids, d_w, dm13, dms13, dm2, dms2, d_act, dout,
                          T, D, inter, K, gate_cap, up_cap, nullptr);
    CHECK_HIP(hipDeviceSynchronize());
    CHECK_HIP(hipMemcpy(ho.data(), dout, ho.size() * 2, hipMemcpyDeviceToHost));
    for (int i = 0; i < T * D; ++i) got[i] = h_bf2f(ho[i]);
    check_close("moe_mxfp8", got, ref_mx, 2e-1f);

    CHECK_HIP(hipFree(dx));
    CHECK_HIP(hipFree(dout));
    CHECK_HIP(hipFree(d_ids));
    CHECK_HIP(hipFree(d_w));
    CHECK_HIP(hipFree(d_act));
    CHECK_HIP(hipFree(d_w13));
    CHECK_HIP(hipFree(d_s13));
    CHECK_HIP(hipFree(d_a13));
    CHECK_HIP(hipFree(d_d13));
    CHECK_HIP(hipFree(d_w2));
    CHECK_HIP(hipFree(d_s2));
    CHECK_HIP(hipFree(d_a2));
    CHECK_HIP(hipFree(d_d2));
    CHECK_HIP(hipFree(dm13));
    CHECK_HIP(hipFree(dms13));
    CHECK_HIP(hipFree(dm2));
    CHECK_HIP(hipFree(dms2));
}

static void test_attention_local_and_global_paged() {
    std::mt19937 rng(999);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    const int T = 4, n_heads = 6, n_kv_heads = 2, head_dim = 128, d_rel = 16, rel_extent = 16;
    const int cache_cap = 128, window_size = 64;
    const float qk_clip = 22.62741699f, rel_clip = 8.0f, eps = 1e-6f;

    std::vector<__hip_bfloat16> hQ(T * n_heads * head_dim);
    std::vector<__hip_bfloat16> hK(T * n_kv_heads * head_dim);
    std::vector<__hip_bfloat16> hV(T * n_kv_heads * head_dim);
    std::vector<__hip_bfloat16> hR(T * n_heads * d_rel);
    std::vector<__hip_bfloat16> hqs(n_heads * head_dim, h_f2bf(1.0f));
    std::vector<__hip_bfloat16> hrs(n_heads * d_rel, h_f2bf(1.0f));
    std::vector<__hip_bfloat16> hrel(T * n_heads * rel_extent);
    std::vector<__hip_bfloat16> hgate(T * n_heads * head_dim);
    std::vector<__hip_bfloat16> hsinks(T * n_heads);
    std::vector<__hip_bfloat16> hout(T * n_heads * head_dim);

    for (auto& v : hQ) v = h_f2bf(dist(rng));
    for (auto& v : hK) v = h_f2bf(dist(rng));
    for (auto& v : hV) v = h_f2bf(dist(rng));
    for (auto& v : hR) v = h_f2bf(dist(rng));
    for (auto& v : hrel) v = h_f2bf(0.1f * dist(rng));
    for (auto& v : hgate) v = h_f2bf(dist(rng));
    for (auto& v : hsinks) v = h_f2bf(dist(rng));

    std::vector<float> q_ref(hQ.size()), k_ref(hK.size()), v_ref(hV.size());
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < n_heads; ++h) {
            float ss = 0.0f;
            for (int d = 0; d < head_dim; ++d) {
                float v = h_bf2f(hQ[(t * n_heads + h) * head_dim + d]);
                q_ref[(t * n_heads + h) * head_dim + d] = v;
                ss += v * v;
            }
            float sc = std::min(1.0f, qk_clip / (std::sqrt(ss) + 1e-6f));
            for (int d = 0; d < head_dim; ++d) q_ref[(t * n_heads + h) * head_dim + d] *= sc;
        }
        for (int h = 0; h < n_kv_heads; ++h) {
            float kss = 0.0f, vss = 0.0f;
            for (int d = 0; d < head_dim; ++d) {
                float kv = h_bf2f(hK[(t * n_kv_heads + h) * head_dim + d]);
                float vv = h_bf2f(hV[(t * n_kv_heads + h) * head_dim + d]);
                k_ref[(t * n_kv_heads + h) * head_dim + d] = kv;
                v_ref[(t * n_kv_heads + h) * head_dim + d] = vv;
                kss += kv * kv;
                vss += vv * vv;
            }
            float ksc = std::min(1.0f, qk_clip / (std::sqrt(kss) + 1e-6f));
            float vrstd = 1.0f / std::sqrt(vss / head_dim + eps);
            for (int d = 0; d < head_dim; ++d) {
                k_ref[(t * n_kv_heads + h) * head_dim + d] *= ksc;
                v_ref[(t * n_kv_heads + h) * head_dim + d] *= vrstd;
            }
        }
    }

    std::vector<float> ref(T * n_heads * head_dim, 0.0f);
    float inv_sd = 1.0f / std::sqrt((float)head_dim);
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < n_heads; ++h) {
            int kvh = h / (n_heads / n_kv_heads);
            float m = h_bf2f(hsinks[t * n_heads + h]);
            float l = 1.0f;
            std::vector<float> acc(head_dim, 0.0f);
            for (int kp = 0; kp <= t; ++kp) {
                float dot = 0.0f;
                for (int d = 0; d < head_dim; ++d) {
                    dot += q_ref[(t * n_heads + h) * head_dim + d] * k_ref[(kp * n_kv_heads + kvh) * head_dim + d];
                }
                dot *= inv_sd;
                int dist_k = t - kp;
                if (dist_k >= 0 && dist_k < rel_extent) dot += h_bf2f(hrel[(t * n_heads + h) * rel_extent + dist_k]);
                float mn = std::max(m, dot);
                float alpha = std::exp(m - mn);
                float p = std::exp(dot - mn);
                l = l * alpha + p;
                for (int d = 0; d < head_dim; ++d) {
                    acc[d] = acc[d] * alpha + p * v_ref[(kp * n_kv_heads + kvh) * head_dim + d];
                }
                m = mn;
            }
            for (int d = 0; d < head_dim; ++d) {
                float g = h_bf2f(hgate[(t * n_heads + h) * head_dim + d]);
                float sig = 1.0f / (1.0f + std::exp(-g));
                ref[(t * n_heads + h) * head_dim + d] = (acc[d] / l) * sig;
            }
        }
    }

    __hip_bfloat16 *dQ, *dK, *dV, *dR, *dqs, *drs, *dkc, *dvc, *drel, *dgate, *dsinks, *dout;
    uint8_t *dkf, *dvf;
    float *dks, *dvs;
    int32_t *dbt;
    std::vector<int32_t> hbt = {1, 0};

    CHECK_HIP(hipMalloc(&dQ, hQ.size() * 2));
    CHECK_HIP(hipMalloc(&dK, hK.size() * 2));
    CHECK_HIP(hipMalloc(&dV, hV.size() * 2));
    CHECK_HIP(hipMalloc(&dR, hR.size() * 2));
    CHECK_HIP(hipMalloc(&dqs, hqs.size() * 2));
    CHECK_HIP(hipMalloc(&drs, hrs.size() * 2));
    CHECK_HIP(hipMalloc(&dkc, cache_cap * n_kv_heads * head_dim * 2));
    CHECK_HIP(hipMalloc(&dvc, cache_cap * n_kv_heads * head_dim * 2));
    CHECK_HIP(hipMalloc(&dkf, cache_cap * n_kv_heads * head_dim));
    CHECK_HIP(hipMalloc(&dvf, cache_cap * n_kv_heads * head_dim));
    CHECK_HIP(hipMalloc(&dks, cache_cap * n_kv_heads * 4));
    CHECK_HIP(hipMalloc(&dvs, cache_cap * n_kv_heads * 4));
    CHECK_HIP(hipMalloc(&dbt, hbt.size() * 4));
    CHECK_HIP(hipMalloc(&drel, hrel.size() * 2));
    CHECK_HIP(hipMalloc(&dgate, hgate.size() * 2));
    CHECK_HIP(hipMalloc(&dsinks, hsinks.size() * 2));
    CHECK_HIP(hipMalloc(&dout, hout.size() * 2));

    CHECK_HIP(hipMemcpy(dQ, hQ.data(), hQ.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dK, hK.data(), hK.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dV, hV.data(), hV.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dR, hR.data(), hR.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dqs, hqs.data(), hqs.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(drs, hrs.data(), hrs.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(drel, hrel.data(), hrel.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dgate, hgate.data(), hgate.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dsinks, hsinks.data(), hsinks.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dbt, hbt.data(), hbt.size() * 4, hipMemcpyHostToDevice));

    ink::launch_attn_prep(dQ, dK, dV, dR, dqs, drs, dkc, dvc,
                          0, nullptr, T, cache_cap, true,
                          n_heads, n_kv_heads, head_dim, d_rel,
                          qk_clip, rel_clip, 8192.0f, 0.1f, eps, nullptr);
    ink::launch_attention(dQ, dkc, dvc, drel, dgate, dsinks, dout, nullptr,
                          0, nullptr, T, cache_cap, true, window_size,
                          n_heads, n_kv_heads, head_dim, rel_extent, nullptr);
    CHECK_HIP(hipDeviceSynchronize());
    CHECK_HIP(hipMemcpy(hout.data(), dout, hout.size() * 2, hipMemcpyDeviceToHost));
    std::vector<float> got(hout.size());
    for (size_t i = 0; i < hout.size(); ++i) got[i] = h_bf2f(hout[i]);
    check_close("attention_local_bf16", got, ref, 2e-2f);

    CHECK_HIP(hipMemcpy(dQ, hQ.data(), hQ.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dR, hR.data(), hR.size() * 2, hipMemcpyHostToDevice));
    ink::launch_attn_prep(dQ, dK, dV, dR, dqs, drs, nullptr, nullptr,
                          0, nullptr, T, cache_cap, false,
                          n_heads, n_kv_heads, head_dim, d_rel,
                          qk_clip, rel_clip, 8192.0f, 0.1f, eps, nullptr,
                          dkf, dvf, dks, dvs, dbt);
    ink::launch_attention(dQ, nullptr, nullptr, drel, dgate, dsinks, dout, nullptr,
                          0, nullptr, T, cache_cap, false, window_size,
                          n_heads, n_kv_heads, head_dim, rel_extent, nullptr,
                          dkf, dvf, dks, dvs, dbt);
    CHECK_HIP(hipDeviceSynchronize());
    CHECK_HIP(hipMemcpy(hout.data(), dout, hout.size() * 2, hipMemcpyDeviceToHost));
    for (size_t i = 0; i < hout.size(); ++i) got[i] = h_bf2f(hout[i]);
    check_close("attention_global_paged_fp8", got, ref, 5e-2f);

    CHECK_HIP(hipFree(dQ));
    CHECK_HIP(hipFree(dK));
    CHECK_HIP(hipFree(dV));
    CHECK_HIP(hipFree(dR));
    CHECK_HIP(hipFree(dqs));
    CHECK_HIP(hipFree(drs));
    CHECK_HIP(hipFree(dkc));
    CHECK_HIP(hipFree(dvc));
    CHECK_HIP(hipFree(dkf));
    CHECK_HIP(hipFree(dvf));
    CHECK_HIP(hipFree(dks));
    CHECK_HIP(hipFree(dvs));
    CHECK_HIP(hipFree(dbt));
    CHECK_HIP(hipFree(drel));
    CHECK_HIP(hipFree(dgate));
    CHECK_HIP(hipFree(dsinks));
    CHECK_HIP(hipFree(dout));
}

static void test_dflash2_kernels() {
    std::mt19937 rng(2026);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    const int T = 4, D = 64, group_size = 16;
    const int n_groups = D / group_size;

    std::vector<__hip_bfloat16> hx(T * D), hbase(2 * D), hdyn(T * 4 * n_groups), ho(T * D);
    for (auto& v : hx) v = h_f2bf(dist(rng));
    for (auto& v : hbase) v = h_f2bf(dist(rng));
    for (auto& v : hdyn) v = h_f2bf(dist(rng));

    const int half_idx = 1;
    std::vector<float> ref(T * D, 0.0f);
    for (int t = 0; t < T; ++t) {
        for (int c = 0; c < D; ++c) {
            int g = c / group_size;
            int d_base = t * 4 * n_groups + half_idx * 2 * n_groups + g;
            float w0 = h_bf2f(hbase[c]) + h_bf2f(hdyn[d_base]);
            float w1 = h_bf2f(hbase[D + c]) + h_bf2f(hdyn[d_base + n_groups]);
            float x0 = h_bf2f(hx[t * D + c]);
            float x1 = (t > 0) ? h_bf2f(hx[(t - 1) * D + c]) : 0.0f;
            ref[t * D + c] = w0 * x0 + w1 * x1;
        }
    }

    __hip_bfloat16 *dx, *dbase, *ddyn, *dout;
    CHECK_HIP(hipMalloc(&dx, hx.size() * 2));
    CHECK_HIP(hipMalloc(&dbase, hbase.size() * 2));
    CHECK_HIP(hipMalloc(&ddyn, hdyn.size() * 2));
    CHECK_HIP(hipMalloc(&dout, ho.size() * 2));
    CHECK_HIP(hipMemcpy(dx, hx.data(), hx.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dbase, hbase.data(), hbase.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(ddyn, hdyn.data(), hdyn.size() * 2, hipMemcpyHostToDevice));

    ink::launch_dflash2_grouped_dyn_conv(dx, dbase, ddyn, dout, T, D, group_size, 1, nullptr);
    CHECK_HIP(hipDeviceSynchronize());
    CHECK_HIP(hipMemcpy(ho.data(), dout, ho.size() * 2, hipMemcpyDeviceToHost));
    std::vector<float> got(T * D);
    for (int i = 0; i < T * D; ++i) got[i] = h_bf2f(ho[i]);
    check_close("dflash2_grouped_dyn_conv", got, ref, 2e-2f);

    CHECK_HIP(hipFree(dx));
    CHECK_HIP(hipFree(dbase));
    CHECK_HIP(hipFree(ddyn));
    CHECK_HIP(hipFree(dout));
}

static void test_gpu_sparse_dry_sampled_verify() {
    const int V = 1024;
    const float softcap = 30.0f;
    std::vector<float> hlogits(V);
    for (int i = 0; i < V; ++i) hlogits[i] = -5.0f;
    hlogits[10] = 6.0f;
    hlogits[20] = 5.5f;
    hlogits[30] = 1.0f;

    std::vector<ink::SparseDryEntry> dry_entries = {{10, 4.0f}};
    std::vector<int32_t> dry_offsets = {0, 1};

    float* d_logits;
    ink::SampledRowSummary* d_sum;
    ink::SampledCand* d_cands;
    ink::SparseDryEntry* d_dry;
    int32_t* d_doff;
    CHECK_HIP(hipMalloc(&d_logits, V * 4));
    CHECK_HIP(hipMalloc(&d_sum, sizeof(ink::SampledRowSummary)));
    CHECK_HIP(hipMalloc(&d_cands, ink::kSampledVerifyMaxCand * sizeof(ink::SampledCand)));
    CHECK_HIP(hipMalloc(&d_dry, sizeof(ink::SparseDryEntry)));
    CHECK_HIP(hipMalloc(&d_doff, 2 * sizeof(int32_t)));
    CHECK_HIP(hipMemcpy(d_logits, hlogits.data(), V * 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_dry, dry_entries.data(), sizeof(ink::SparseDryEntry), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_doff, dry_offsets.data(), 2 * sizeof(int32_t), hipMemcpyHostToDevice));

    ink::SampledVerifyExtractArgs args{};
    args.inv_temps[0] = 1.0f;
    args.top_ps[0] = 0.95f;
    args.top_ks[0] = 0;
    args.bias_toks[0] = -1;
    args.bias_vals[0] = 0.0f;

    ink::launch_sampled_verify_extract(d_logits, d_sum, d_cands, 1, 0, V, 0, V, softcap, args, nullptr, d_dry, d_doff);
    CHECK_HIP(hipDeviceSynchronize());

    ink::SampledRowSummary hsum{};
    std::vector<ink::SampledCand> hcands(ink::kSampledVerifyMaxCand);
    CHECK_HIP(hipMemcpy(&hsum, d_sum, sizeof(hsum), hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(hcands.data(), d_cands, hcands.size() * sizeof(ink::SampledCand), hipMemcpyDeviceToHost));

    check_true("gpu_sparse_dry_demotes_penalized_token", hsum.count >= 1 && hcands[0].id == 20);

    CHECK_HIP(hipFree(d_logits));
    CHECK_HIP(hipFree(d_sum));
    CHECK_HIP(hipFree(d_cands));
    CHECK_HIP(hipFree(d_dry));
    CHECK_HIP(hipFree(d_doff));
}

static void test_bf16_and_nvfp4_gemv() {
    std::mt19937 rng(701);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    const int M = 4, N = 64, K = 256;
    std::vector<__hip_bfloat16> hx(M * K), hw(N * K), hy_bf16(M * N);
    std::vector<float> hy_fp32(M * N), ref(M * N, 0.0f);
    for (auto& v : hx) v = h_f2bf(dist(rng));
    for (auto& v : hw) v = h_f2bf(dist(rng));
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            float acc = 0.0f;
            for (int k = 0; k < K; ++k) acc += h_bf2f(hx[m * K + k]) * h_bf2f(hw[n * K + k]);
            ref[m * N + n] = acc;
        }
    }

    __hip_bfloat16 *dx, *dw, *dy_bf16;
    float* dy_fp32;
    uint8_t *dw_fp4, *dw_sc;
    CHECK_HIP(hipMalloc(&dx, hx.size() * 2));
    CHECK_HIP(hipMalloc(&dw, hw.size() * 2));
    CHECK_HIP(hipMalloc(&dy_bf16, hy_bf16.size() * 2));
    CHECK_HIP(hipMalloc(&dy_fp32, hy_fp32.size() * 4));
    CHECK_HIP(hipMalloc(&dw_fp4, (size_t)N * (K >> 1)));
    CHECK_HIP(hipMalloc(&dw_sc, (size_t)N * (K >> 4)));
    CHECK_HIP(hipMemcpy(dx, hx.data(), hx.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dw, hw.data(), hw.size() * 2, hipMemcpyHostToDevice));

    ink::launch_bf16_gemv(dx, dw, dy_bf16, M, N, K, nullptr);
    ink::launch_bf16_gemv_fp32(dx, dw, dy_fp32, M, N, K, nullptr);
    CHECK_HIP(hipDeviceSynchronize());
    CHECK_HIP(hipMemcpy(hy_bf16.data(), dy_bf16, hy_bf16.size() * 2, hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(hy_fp32.data(), dy_fp32, hy_fp32.size() * 4, hipMemcpyDeviceToHost));
    std::vector<float> got_bf16(M * N);
    for (int i = 0; i < M * N; ++i) got_bf16[i] = h_bf2f(hy_bf16[i]);
    check_close("bf16_gemv", got_bf16, ref, 2e-2f);
    check_close("bf16_gemv_fp32", hy_fp32, ref, 1e-2f);

    ink::launch_quantize_bf16_to_nvfp4(dw, dw_fp4, dw_sc, N, K, nullptr);
    ink::launch_nvfp4_gemv(dx, dw_fp4, dw_sc, dy_bf16, M, N, K, nullptr);
    ink::launch_nvfp4_gemv_fp32(dx, dw_fp4, dw_sc, dy_fp32, M, N, K, nullptr);
    CHECK_HIP(hipDeviceSynchronize());
    CHECK_HIP(hipMemcpy(hy_bf16.data(), dy_bf16, hy_bf16.size() * 2, hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(hy_fp32.data(), dy_fp32, hy_fp32.size() * 4, hipMemcpyDeviceToHost));
    for (int i = 0; i < M * N; ++i) got_bf16[i] = h_bf2f(hy_bf16[i]);
    check_close("nvfp4_gemv", got_bf16, ref, 2.0f);
    check_close("nvfp4_gemv_fp32", hy_fp32, ref, 2.0f);

    CHECK_HIP(hipFree(dx));
    CHECK_HIP(hipFree(dw));
    CHECK_HIP(hipFree(dy_bf16));
    CHECK_HIP(hipFree(dy_fp32));
    CHECK_HIP(hipFree(dw_fp4));
    CHECK_HIP(hipFree(dw_sc));
}

static void test_moe_router_fused() {
    std::mt19937 rng(702);
    std::uniform_real_distribution<float> dist(-0.3f, 0.3f);
    const int T = 4, D = 256, E = 64, K = 8;
    const float route_scale = 2.5f;
    std::vector<__hip_bfloat16> hx(T * D), hw(E * D);
    std::vector<float> hbias(E);
    for (auto& v : hx) v = h_f2bf(dist(rng));
    for (auto& v : hw) v = h_f2bf(dist(rng));
    for (auto& v : hbias) v = dist(rng) * 0.2f;

    std::vector<int32_t> ref_ids(T * K);
    std::vector<float> ref_w(T * K);
    for (int t = 0; t < T; ++t) {
        std::vector<std::pair<float, int>> sc(E);
        std::vector<float> probs(E);
        for (int e = 0; e < E; ++e) {
            float acc = 0.0f;
            for (int d = 0; d < D; ++d) acc += h_bf2f(hx[t * D + d]) * h_bf2f(hw[e * D + d]);
            float p = 1.0f / (1.0f + std::exp(-acc));
            probs[e] = p;
            sc[e] = {p + hbias[e], -e};
        }
        std::sort(sc.begin(), sc.end(), std::greater<std::pair<float, int>>());
        float sum_w = 0.0f;
        for (int k = 0; k < K; ++k) {
            int e = -sc[k].second;
            ref_ids[t * K + k] = e;
            ref_w[t * K + k] = probs[e];
            sum_w += probs[e];
        }
        for (int k = 0; k < K; ++k) ref_w[t * K + k] *= route_scale / sum_w;
    }

    __hip_bfloat16 *dx, *dw;
    float *dbias, *dlogits, *dtopk_w;
    int32_t* dtopk_i;
    CHECK_HIP(hipMalloc(&dx, hx.size() * 2));
    CHECK_HIP(hipMalloc(&dw, hw.size() * 2));
    CHECK_HIP(hipMalloc(&dbias, hbias.size() * 4));
    CHECK_HIP(hipMalloc(&dlogits, T * E * 4));
    CHECK_HIP(hipMalloc(&dtopk_i, T * K * 4));
    CHECK_HIP(hipMalloc(&dtopk_w, T * K * 4));
    CHECK_HIP(hipMemcpy(dx, hx.data(), hx.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dw, hw.data(), hw.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dbias, hbias.data(), hbias.size() * 4, hipMemcpyHostToDevice));

    ink::launch_moe_router(dx, dw, dbias, dlogits, dtopk_i, dtopk_w, T, D, E, K, route_scale, nullptr);
    CHECK_HIP(hipDeviceSynchronize());
    std::vector<int32_t> got_ids(T * K);
    std::vector<float> got_w(T * K);
    CHECK_HIP(hipMemcpy(got_ids.data(), dtopk_i, got_ids.size() * 4, hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(got_w.data(), dtopk_w, got_w.size() * 4, hipMemcpyDeviceToHost));
    check_true("moe_router_fused_ids", got_ids == ref_ids);
    check_close("moe_router_fused_weights", got_w, ref_w, 1e-3f);

    CHECK_HIP(hipFree(dx));
    CHECK_HIP(hipFree(dw));
    CHECK_HIP(hipFree(dbias));
    CHECK_HIP(hipFree(dlogits));
    CHECK_HIP(hipFree(dtopk_i));
    CHECK_HIP(hipFree(dtopk_w));
}

static void test_attention_fa2_mfma_prefill() {
    std::mt19937 rng(703);
    std::uniform_real_distribution<float> dist(-0.4f, 0.4f);
    const int T = 48, H = 4, HKV = 2, D = 128, rel_ext = 32, cap = 64, win = 32;
    std::vector<__hip_bfloat16> hq(T * H * D), hk(cap * HKV * D), hv(cap * HKV * D);
    std::vector<__hip_bfloat16> hrel(T * H * rel_ext), hgate(T * H * D), hsinks(T * H);
    for (auto& v : hq) v = h_f2bf(dist(rng));
    for (auto& v : hk) v = h_f2bf(dist(rng));
    for (auto& v : hv) v = h_f2bf(dist(rng));
    for (auto& v : hrel) v = h_f2bf(dist(rng) * 0.2f);
    for (auto& v : hgate) v = h_f2bf(dist(rng));
    for (auto& v : hsinks) v = h_f2bf(dist(rng) * 0.1f);

    std::vector<float> ref(T * H * D, 0.0f);
    float inv_sqrt_d = 1.0f / std::sqrt((float)D);
    for (int t = 0; t < T; ++t) {
        int k_lo = std::max(0, t - win + 1);
        for (int h = 0; h < H; ++h) {
            int kvh = h / (H / HKV);
            float m = h_bf2f(hsinks[t * H + h]);
            std::vector<float> scores(t - k_lo + 1);
            for (int kp = k_lo; kp <= t; ++kp) {
                float dot = 0.0f;
                for (int d = 0; d < D; ++d) {
                    dot += h_bf2f(hq[(t * H + h) * D + d]) * h_bf2f(hk[(kp * HKV + kvh) * D + d]);
                }
                dot *= inv_sqrt_d;
                int dist_k = t - kp;
                if (dist_k < rel_ext) dot += h_bf2f(hrel[(t * H + h) * rel_ext + dist_k]);
                scores[kp - k_lo] = dot;
                m = std::max(m, dot);
            }
            float l = std::exp(h_bf2f(hsinks[t * H + h]) - m);
            std::vector<float> acc(D, 0.0f);
            for (int kp = k_lo; kp <= t; ++kp) {
                float p = std::exp(scores[kp - k_lo] - m);
                l += p;
                for (int d = 0; d < D; ++d) acc[d] += p * h_bf2f(hv[(kp * HKV + kvh) * D + d]);
            }
            for (int d = 0; d < D; ++d) {
                float gv = h_bf2f(hgate[(t * H + h) * D + d]);
                float sig = 1.0f / (1.0f + std::exp(-gv));
                ref[(t * H + h) * D + d] = (acc[d] / l) * sig;
            }
        }
    }

    __hip_bfloat16 *dq, *dk, *dv, *drel, *dgate, *dsinks, *dout;
    CHECK_HIP(hipMalloc(&dq, hq.size() * 2));
    CHECK_HIP(hipMalloc(&dk, hk.size() * 2));
    CHECK_HIP(hipMalloc(&dv, hv.size() * 2));
    CHECK_HIP(hipMalloc(&drel, hrel.size() * 2));
    CHECK_HIP(hipMalloc(&dgate, hgate.size() * 2));
    CHECK_HIP(hipMalloc(&dsinks, hsinks.size() * 2));
    CHECK_HIP(hipMalloc(&dout, hq.size() * 2));
    CHECK_HIP(hipMemcpy(dq, hq.data(), hq.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dk, hk.data(), hk.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dv, hv.data(), hv.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(drel, hrel.data(), hrel.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dgate, hgate.data(), hgate.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dsinks, hsinks.data(), hsinks.size() * 2, hipMemcpyHostToDevice));

    ink::launch_attention(dq, dk, dv, drel, dgate, dsinks, dout, nullptr,
                          0, nullptr, T, cap, true, win, H, HKV, D, rel_ext, nullptr);
    CHECK_HIP(hipDeviceSynchronize());
    std::vector<__hip_bfloat16> ho(hq.size());
    CHECK_HIP(hipMemcpy(ho.data(), dout, ho.size() * 2, hipMemcpyDeviceToHost));
    std::vector<float> got(hq.size());
    for (size_t i = 0; i < ho.size(); ++i) got[i] = h_bf2f(ho[i]);
    check_close("attention_fa2_mfma_prefill", got, ref, 3e-2f);

    CHECK_HIP(hipFree(dq));
    CHECK_HIP(hipFree(dk));
    CHECK_HIP(hipFree(dv));
    CHECK_HIP(hipFree(drel));
    CHECK_HIP(hipFree(dgate));
    CHECK_HIP(hipFree(dsinks));
    CHECK_HIP(hipFree(dout));
}

static void test_dflash2_batched_conv_and_topk16() {
    std::mt19937 rng(704);
    std::uniform_real_distribution<float> dist(-0.6f, 0.6f);
    const int B_seq = 4, blk = 8, D = 128, group_size = 16;
    const int T = B_seq * blk;
    const int n_groups = D / group_size;
    std::vector<__hip_bfloat16> hx(T * D), hbase(2 * D), hdyn(T * 4 * n_groups), ho(T * D);
    for (auto& v : hx) v = h_f2bf(dist(rng));
    for (auto& v : hbase) v = h_f2bf(dist(rng));
    for (auto& v : hdyn) v = h_f2bf(dist(rng));

    std::vector<float> ref(T * D, 0.0f);
    for (int b = 0; b < B_seq; ++b) {
        for (int l = 0; l < blk; ++l) {
            int row = b * blk + l;
            for (int c = 0; c < D; ++c) {
                int g = c / group_size;
                int d_base = row * 4 * n_groups + g;
                float w0 = h_bf2f(hbase[c]) + h_bf2f(hdyn[d_base]);
                float w1 = h_bf2f(hbase[D + c]) + h_bf2f(hdyn[d_base + n_groups]);
                float x0 = h_bf2f(hx[row * D + c]);
                float x1 = (l > 0) ? h_bf2f(hx[(row - 1) * D + c]) : 0.0f;
                ref[row * D + c] = w0 * x0 + w1 * x1;
            }
        }
    }

    __hip_bfloat16 *dx, *dbase, *ddyn, *dout;
    CHECK_HIP(hipMalloc(&dx, hx.size() * 2));
    CHECK_HIP(hipMalloc(&dbase, hbase.size() * 2));
    CHECK_HIP(hipMalloc(&ddyn, hdyn.size() * 2));
    CHECK_HIP(hipMalloc(&dout, ho.size() * 2));
    CHECK_HIP(hipMemcpy(dx, hx.data(), hx.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dbase, hbase.data(), hbase.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(ddyn, hdyn.data(), hdyn.size() * 2, hipMemcpyHostToDevice));

    ink::launch_dflash2_grouped_dyn_conv_batched(dx, dbase, ddyn, dout, B_seq, blk, D, group_size, 0, nullptr);
    CHECK_HIP(hipDeviceSynchronize());
    CHECK_HIP(hipMemcpy(ho.data(), dout, ho.size() * 2, hipMemcpyDeviceToHost));
    std::vector<float> got(T * D);
    for (int i = 0; i < T * D; ++i) got[i] = h_bf2f(ho[i]);
    check_close("dflash2_grouped_dyn_conv_batched", got, ref, 2e-2f);

    CHECK_HIP(hipFree(dx));
    CHECK_HIP(hipFree(dbase));
    CHECK_HIP(hipFree(ddyn));
    CHECK_HIP(hipFree(dout));

    const int M = 4, V = 4096;
    std::vector<float> hlogits(M * V);
    for (auto& v : hlogits) v = dist(rng) * 5.0f;
    for (int m = 0; m < M; ++m) hlogits[m * V + 100 + m * 17] = 20.0f;

    float *dlogits, *dtopv;
    int32_t* dtopi;
    CHECK_HIP(hipMalloc(&dlogits, hlogits.size() * 4));
    CHECK_HIP(hipMalloc(&dtopv, M * 16 * 4));
    CHECK_HIP(hipMalloc(&dtopi, M * 16 * 4));
    CHECK_HIP(hipMemcpy(dlogits, hlogits.data(), hlogits.size() * 4, hipMemcpyHostToDevice));
    ink::launch_dflash2_topk16(dlogits, dtopv, dtopi, nullptr, M, V, nullptr);
    CHECK_HIP(hipDeviceSynchronize());
    std::vector<int32_t> htopi(M * 16);
    CHECK_HIP(hipMemcpy(htopi.data(), dtopi, htopi.size() * 4, hipMemcpyDeviceToHost));
    bool ok = true;
    for (int m = 0; m < M; ++m) {
        if (htopi[m * 16] != 100 + m * 17) ok = false;
    }
    check_true("dflash2_topk16_splitv", ok);
    CHECK_HIP(hipFree(dlogits));
    CHECK_HIP(hipFree(dtopv));
    CHECK_HIP(hipFree(dtopi));
}

int main() {
    hipDeviceProp_t prop{};
    CHECK_HIP(hipGetDeviceProperties(&prop, 0));
    printf("=== ROCm Kernel Tests on %s (%s, warpSize=%d) ===\n",
           prop.name, prop.gcnArchName, prop.warpSize);

    test_rmsnorm();
    test_sconv_static_and_dynamic();
    test_moe_nvfp4_and_mxfp8();
    test_attention_local_and_global_paged();
    test_dflash2_kernels();
    test_gpu_sparse_dry_sampled_verify();
    test_bf16_and_nvfp4_gemv();
    test_moe_router_fused();
    test_attention_fa2_mfma_prefill();
    test_dflash2_batched_conv_and_topk16();

    printf("=== Summary: %d PASS, %d FAIL ===\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
