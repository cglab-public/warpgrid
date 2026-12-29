// Independent CUDA Parity Test for SPEC-24B: Dynamic Asymmetric 4-Bit KV Cache (Q4_1_G32)
#include "models/qwen4/cuda/kernels.cuh"
#include "models/qwen4/cuda/kv_q4_kernels.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#define CUDA_CHECK(expr)                                                                         \
    do {                                                                                         \
        cudaError_t _e = (expr);                                                                 \
        if (_e != cudaSuccess) {                                                                 \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,                     \
                    cudaGetErrorString(_e));                                                     \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (0)

struct ParityMetrics {
    double cosine = 0.0;
    double l2_rel = 1.0;
    double max_abs = 0.0;
    bool all_finite = true;
};

static ParityMetrics compare_bf16(const std::vector<__nv_bfloat16>& a,
                                  const std::vector<__nv_bfloat16>& b) {
    ParityMetrics m{};
    double dot = 0.0, na = 0.0, nb = 0.0, diff_sq = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        double fa = static_cast<double>(__bfloat162float(a[i]));
        double fb = static_cast<double>(__bfloat162float(b[i]));
        if (!std::isfinite(fa) || !std::isfinite(fb)) {
            m.all_finite = false;
            continue;
        }
        dot += fa * fb;
        na += fa * fa;
        nb += fb * fb;
        double d = fa - fb;
        diff_sq += d * d;
        double ad = std::abs(d);
        if (ad > m.max_abs) m.max_abs = ad;
    }
    m.cosine = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
    m.l2_rel = (nb > 0.0) ? (std::sqrt(diff_sq) / std::sqrt(nb)) : std::sqrt(diff_sq);
    return m;
}

static void assert_parity(const char* name, const ParityMetrics& m,
                          double min_cos = 0.990, double max_l2 = 0.14) {
    printf("  [%-44s] cos=%.6f  l2_rel=%.6f  max_abs=%.5f  finite=%d\n",
           name, m.cosine, m.l2_rel, m.max_abs, m.all_finite ? 1 : 0);
    if (!m.all_finite || m.cosine < min_cos || m.l2_rel > max_l2) {
        fprintf(stderr, "FAIL %s: expected finite=1, cos>=%.4f, l2_rel<=%.4f\n",
                name, min_cos, max_l2);
        std::exit(1);
    }
}

static std::vector<__nv_bfloat16> rand_bf16(size_t n, std::mt19937& rng, float sd = 0.5f) {
    std::normal_distribution<float> dist(0.0f, sd);
    std::vector<__nv_bfloat16> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = __float2bfloat16(dist(rng));
    return v;
}

int main() {
    using namespace ink;
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));

    const int Hq = 16;
    const int Hkv = 2;
    const int HD = 256;
    const int rotary_dim = 64;
    const float rope_theta = 1000000.0f;
    const float eps = 1e-6f;
    const int idx_heads = 4;
    const int idx_dim = 128;
    const int compress_ratio = 4;
    const int budget = 64; // triggers sparse mode once pos >= 64
    const int max_seq = 128;
    const int max_groups = max_seq / compress_ratio + 2;
    const int q4_bph = qwen4_kv_q4_bytes_per_head(HD);
    const int q4_gph = qwen4_kv_q4_groups_per_head(HD);

    std::mt19937 rng(2404);
    auto h_qn = rand_bf16(HD, rng, 0.2f);
    auto h_kn = rand_bf16(HD, rng, 0.2f);
    auto h_iqn = rand_bf16(idx_dim, rng, 0.2f);
    auto h_ikn = rand_bf16(idx_dim, rng, 0.2f);
    auto h_qproj = rand_bf16((size_t)max_seq * Hq * 2 * HD, rng, 0.6f);
    auto h_kin = rand_bf16((size_t)max_seq * Hkv * HD, rng, 0.6f);
    auto h_vin = rand_bf16((size_t)max_seq * Hkv * HD, rng, 0.6f);
    auto h_idx = rand_bf16((size_t)max_seq * (idx_heads + 1) * idx_dim, rng, 0.5f);

    // Allocate device buffers (2 slots for batch tests too)
    __nv_bfloat16 *d_qn, *d_kn, *d_iqn, *d_ikn, *d_qproj, *d_kin, *d_vin, *d_idx;
    __nv_bfloat16 *d_q_bf16, *d_g_bf16, *d_q_q4, *d_g_q4, *d_idx_q, *d_out_bf16, *d_out_q4;
    __nv_bfloat16 *d_k_bf16[2], *d_v_bf16[2], *d_tail[2], *d_comp[2];
    uint8_t *d_k_q4[2], *d_v_q4[2];
    float *d_ks_q4[2], *d_vs_q4[2];
    float *d_scores, *d_part_o, *d_part_ml;
    int32_t *d_sel, *d_pos;

    auto alloc_copy = [&](auto*& ptr, const auto& vec) {
        CUDA_CHECK(cudaMalloc(&ptr, vec.size() * sizeof(vec[0])));
        CUDA_CHECK(cudaMemcpy(ptr, vec.data(), vec.size() * sizeof(vec[0]), cudaMemcpyHostToDevice));
    };
    alloc_copy(d_qn, h_qn);
    alloc_copy(d_kn, h_kn);
    alloc_copy(d_iqn, h_iqn);
    alloc_copy(d_ikn, h_ikn);
    alloc_copy(d_qproj, h_qproj);
    alloc_copy(d_kin, h_kin);
    alloc_copy(d_vin, h_vin);
    alloc_copy(d_idx, h_idx);

    const int max_T = 64;
    CUDA_CHECK(cudaMalloc(&d_q_bf16, (size_t)max_T * Hq * HD * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_g_bf16, (size_t)max_T * Hq * HD * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_q_q4, (size_t)max_T * Hq * HD * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_g_q4, (size_t)max_T * Hq * HD * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_idx_q, (size_t)max_T * idx_heads * idx_dim * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_out_bf16, (size_t)max_T * Hq * HD * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_out_q4, (size_t)max_T * Hq * HD * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_scores, (size_t)max_T * max_groups * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sel, (size_t)max_T * (budget / compress_ratio) * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_part_o, (size_t)max_T * Hq * 8 * HD * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_part_ml, (size_t)max_T * Hq * 8 * 2 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_pos, 4 * sizeof(int32_t)));

    for (int s = 0; s < 2; ++s) {
        CUDA_CHECK(cudaMalloc(&d_k_bf16[s], (size_t)max_seq * Hkv * HD * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_v_bf16[s], (size_t)max_seq * Hkv * HD * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_k_q4[s], (size_t)max_seq * Hkv * q4_bph));
        CUDA_CHECK(cudaMalloc(&d_v_q4[s], (size_t)max_seq * Hkv * q4_bph));
        CUDA_CHECK(cudaMalloc(&d_ks_q4[s], (size_t)max_seq * Hkv * q4_gph * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_vs_q4[s], (size_t)max_seq * Hkv * q4_gph * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_tail[s], (size_t)compress_ratio * idx_dim * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_comp[s], (size_t)max_groups * idx_dim * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMemset(d_tail[s], 0, (size_t)compress_ratio * idx_dim * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMemset(d_comp[s], 0, (size_t)max_groups * idx_dim * sizeof(__nv_bfloat16)));
    }

    auto fetch = [&](__nv_bfloat16* ptr, size_t n) {
        std::vector<__nv_bfloat16> out(n);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaMemcpy(out.data(), ptr, n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        return out;
    };

    printf("SPEC-24B Q4_1_G32 KV Cache CUDA Parity Suite (HD=%d, G=32, Hq=%d, Hkv=%d):\n", HD, Hq, Hkv);

    // 1. Prefill dense chunk 0 (T=32, start_pos=0) into both slots (slot 0 & slot 1)
    for (int s = 0; s < 2; ++s) {
        int T = 32, sp = 0;
        launch_qwen4_attn_qk_prep_and_cache(
            d_qproj, d_kin, d_vin, d_qn, d_kn, d_q_bf16, d_g_bf16,
            d_k_bf16[s], d_v_bf16[s], T, sp, Hq, Hkv, HD, rotary_dim, rope_theta, eps, stream);
        launch_qwen4_attn_qk_prep_and_cache_q4(
            d_qproj, d_kin, d_vin, d_qn, d_kn, d_q_q4, d_g_q4,
            d_k_q4[s], d_v_q4[s], d_ks_q4[s], d_vs_q4[s],
            T, sp, Hq, Hkv, HD, rotary_dim, rope_theta, eps, stream);
        launch_qwen4_qsa_prep_and_compress(
            d_idx, d_iqn, d_ikn, d_idx_q, d_tail[s], d_comp[s],
            T, sp, idx_heads, idx_dim, rotary_dim, compress_ratio, rope_theta, eps, stream);
        if (s == 0) {
            launch_qwen4_sparse_attn(
                d_q_bf16, d_g_bf16, d_k_bf16[0], d_v_bf16[0], d_idx_q, d_comp[0],
                d_scores, d_sel, d_out_bf16, T, sp, Hq, Hkv, HD, idx_heads, idx_dim, compress_ratio, budget, stream);
            launch_qwen4_sparse_attn_q4(
                d_q_q4, d_g_q4, d_k_q4[0], d_v_q4[0], d_ks_q4[0], d_vs_q4[0], d_idx_q, d_comp[0],
                d_scores, d_sel, d_out_q4, T, sp, Hq, Hkv, HD, idx_heads, idx_dim, compress_ratio, budget, stream);
            assert_parity("1. prefill_dense_T32_pos0",
                          compare_bf16(fetch(d_out_q4, (size_t)T * Hq * HD),
                                       fetch(d_out_bf16, (size_t)T * Hq * HD)));
        }
    }

    // 2. Prefill chunk 1 crossing sparse budget (T=48, start_pos=32 -> pos up to 79 > budget 64)
    for (int s = 0; s < 2; ++s) {
        int T = 48, sp = 32;
        size_t qo = (size_t)sp * Hq * 2 * HD;
        size_t kvo = (size_t)sp * Hkv * HD;
        size_t io = (size_t)sp * (idx_heads + 1) * idx_dim;
        launch_qwen4_attn_qk_prep_and_cache(
            d_qproj + qo, d_kin + kvo, d_vin + kvo, d_qn, d_kn, d_q_bf16, d_g_bf16,
            d_k_bf16[s], d_v_bf16[s], T, sp, Hq, Hkv, HD, rotary_dim, rope_theta, eps, stream);
        launch_qwen4_attn_qk_prep_and_cache_q4(
            d_qproj + qo, d_kin + kvo, d_vin + kvo, d_qn, d_kn, d_q_q4, d_g_q4,
            d_k_q4[s], d_v_q4[s], d_ks_q4[s], d_vs_q4[s],
            T, sp, Hq, Hkv, HD, rotary_dim, rope_theta, eps, stream);
        launch_qwen4_qsa_prep_and_compress(
            d_idx + io, d_iqn, d_ikn, d_idx_q, d_tail[s], d_comp[s],
            T, sp, idx_heads, idx_dim, rotary_dim, compress_ratio, rope_theta, eps, stream);
        if (s == 0) {
            launch_qwen4_sparse_attn(
                d_q_bf16, d_g_bf16, d_k_bf16[0], d_v_bf16[0], d_idx_q, d_comp[0],
                d_scores, d_sel, d_out_bf16, T, sp, Hq, Hkv, HD, idx_heads, idx_dim, compress_ratio, budget, stream);
            launch_qwen4_sparse_attn_q4(
                d_q_q4, d_g_q4, d_k_q4[0], d_v_q4[0], d_ks_q4[0], d_vs_q4[0], d_idx_q, d_comp[0],
                d_scores, d_sel, d_out_q4, T, sp, Hq, Hkv, HD, idx_heads, idx_dim, compress_ratio, budget, stream);
            assert_parity("2. prefill_sparse_T48_pos32",
                          compare_bf16(fetch(d_out_q4, (size_t)T * Hq * HD),
                                       fetch(d_out_bf16, (size_t)T * Hq * HD)));
        }
    }

    // 3. T=1 decode_dpos (sparse mode at pos=80 > budget=64)
    {
        int32_t pos_val = 80;
        CUDA_CHECK(cudaMemcpy(d_pos, &pos_val, sizeof(int32_t), cudaMemcpyHostToDevice));
        size_t qo = (size_t)pos_val * Hq * 2 * HD;
        size_t kvo = (size_t)pos_val * Hkv * HD;
        size_t io = (size_t)pos_val * (idx_heads + 1) * idx_dim;
        launch_qwen4_attn_qk_prep_decode_dpos(
            d_qproj + qo, d_kin + kvo, d_vin + kvo, d_qn, d_kn, d_q_bf16, d_g_bf16,
            d_k_bf16[0], d_v_bf16[0], d_pos, Hq, Hkv, HD, rotary_dim, rope_theta, eps, stream);
        launch_qwen4_attn_qk_prep_decode_q4_dpos(
            d_qproj + qo, d_kin + kvo, d_vin + kvo, d_qn, d_kn, d_q_q4, d_g_q4,
            d_k_q4[0], d_v_q4[0], d_ks_q4[0], d_vs_q4[0], d_pos, Hq, Hkv, HD, rotary_dim, rope_theta, eps, stream);
        launch_qwen4_qsa_prep_and_compress_dpos(
            d_idx + io, d_iqn, d_ikn, d_idx_q, d_tail[0], d_comp[0],
            1, d_pos, idx_heads, idx_dim, rotary_dim, compress_ratio, budget, rope_theta, eps, stream);
        launch_qwen4_sparse_attn_dpos(
            d_q_bf16, d_g_bf16, d_k_bf16[0], d_v_bf16[0], d_idx_q, d_comp[0],
            d_scores, d_sel, d_part_o, d_part_ml, d_out_bf16,
            1, d_pos, max_groups, Hq, Hkv, HD, idx_heads, idx_dim, compress_ratio, budget, stream);
        launch_qwen4_sparse_attn_q4_dpos(
            d_q_q4, d_g_q4, d_k_q4[0], d_v_q4[0], d_ks_q4[0], d_vs_q4[0], d_idx_q, d_comp[0],
            d_scores, d_sel, d_part_o, d_part_ml, d_out_q4,
            1, d_pos, max_groups, Hq, Hkv, HD, idx_heads, idx_dim, compress_ratio, budget, stream);
        assert_parity("3. decode_dpos_sparse_T1_pos80",
                      compare_bf16(fetch(d_out_q4, (size_t)Hq * HD),
                                   fetch(d_out_bf16, (size_t)Hq * HD)));

        // Also test dense decode dpos at pos=80
        launch_qwen4_dense_attn_decode_dpos(
            d_q_bf16, d_g_bf16, d_k_bf16[0], d_v_bf16[0], d_out_bf16, d_pos, Hq, Hkv, HD, stream);
        launch_qwen4_dense_attn_decode_q4_dpos(
            d_q_q4, d_g_q4, d_k_q4[0], d_v_q4[0], d_ks_q4[0], d_vs_q4[0], d_out_q4, d_pos, Hq, Hkv, HD, stream);
        assert_parity("4. decode_dpos_dense_T1_pos80",
                      compare_bf16(fetch(d_out_q4, (size_t)Hq * HD),
                                   fetch(d_out_bf16, (size_t)Hq * HD)));
    }

    // 4. T=4 verify dpos (sparse + dense at pos=81)
    {
        int32_t pos_val = 81;
        int T = 4;
        CUDA_CHECK(cudaMemcpy(d_pos, &pos_val, sizeof(int32_t), cudaMemcpyHostToDevice));
        size_t qo = (size_t)pos_val * Hq * 2 * HD;
        size_t kvo = (size_t)pos_val * Hkv * HD;
        size_t io = (size_t)pos_val * (idx_heads + 1) * idx_dim;
        launch_qwen4_attn_qk_prep_dpos(
            d_qproj + qo, d_kin + kvo, d_vin + kvo, d_qn, d_kn, d_q_bf16, d_g_bf16,
            d_k_bf16[0], d_v_bf16[0], T, d_pos, Hq, Hkv, HD, rotary_dim, rope_theta, eps, stream);
        launch_qwen4_attn_qk_prep_q4_dpos(
            d_qproj + qo, d_kin + kvo, d_vin + kvo, d_qn, d_kn, d_q_q4, d_g_q4,
            d_k_q4[0], d_v_q4[0], d_ks_q4[0], d_vs_q4[0], T, d_pos, Hq, Hkv, HD, rotary_dim, rope_theta, eps, stream);
        launch_qwen4_qsa_prep_and_compress_dpos(
            d_idx + io, d_iqn, d_ikn, d_idx_q, d_tail[0], d_comp[0],
            T, d_pos, idx_heads, idx_dim, rotary_dim, compress_ratio, budget, rope_theta, eps, stream);
        launch_qwen4_sparse_attn_dpos(
            d_q_bf16, d_g_bf16, d_k_bf16[0], d_v_bf16[0], d_idx_q, d_comp[0],
            d_scores, d_sel, d_part_o, d_part_ml, d_out_bf16,
            T, d_pos, max_groups, Hq, Hkv, HD, idx_heads, idx_dim, compress_ratio, budget, stream);
        launch_qwen4_sparse_attn_q4_dpos(
            d_q_q4, d_g_q4, d_k_q4[0], d_v_q4[0], d_ks_q4[0], d_vs_q4[0], d_idx_q, d_comp[0],
            d_scores, d_sel, d_part_o, d_part_ml, d_out_q4,
            T, d_pos, max_groups, Hq, Hkv, HD, idx_heads, idx_dim, compress_ratio, budget, stream);
        assert_parity("5. verify_dpos_sparse_T4_pos81",
                      compare_bf16(fetch(d_out_q4, (size_t)T * Hq * HD),
                                   fetch(d_out_bf16, (size_t)T * Hq * HD)));

        launch_qwen4_dense_attn_dpos(
            d_q_bf16, d_g_bf16, d_k_bf16[0], d_v_bf16[0], d_out_bf16, T, d_pos, Hq, Hkv, HD, stream);
        launch_qwen4_dense_attn_q4_dpos(
            d_q_q4, d_g_q4, d_k_q4[0], d_v_q4[0], d_ks_q4[0], d_vs_q4[0], d_out_q4, T, d_pos, Hq, Hkv, HD, stream);
        assert_parity("6. verify_dpos_dense_T4_pos81",
                      compare_bf16(fetch(d_out_q4, (size_t)T * Hq * HD),
                                   fetch(d_out_bf16, (size_t)T * Hq * HD)));
    }

    // 5. Batched B=2, L=4 dense & sparse attention
    {
        const int B = 2, L = 4;
        int32_t bpos[2] = {85, 80};
        CUDA_CHECK(cudaMemcpy(d_pos, bpos, sizeof(bpos), cudaMemcpyHostToDevice));
        __nv_bfloat16 **dk_b, **dv_b, **dt_b, **dc_b;
        uint8_t **dk_q, **dv_q;
        float **dks_q, **dvs_q;
        CUDA_CHECK(cudaMalloc(&dk_b, 2 * sizeof(void*)));
        CUDA_CHECK(cudaMalloc(&dv_b, 2 * sizeof(void*)));
        CUDA_CHECK(cudaMalloc(&dt_b, 2 * sizeof(void*)));
        CUDA_CHECK(cudaMalloc(&dc_b, 2 * sizeof(void*)));
        CUDA_CHECK(cudaMalloc(&dk_q, 2 * sizeof(void*)));
        CUDA_CHECK(cudaMalloc(&dv_q, 2 * sizeof(void*)));
        CUDA_CHECK(cudaMalloc(&dks_q, 2 * sizeof(void*)));
        CUDA_CHECK(cudaMalloc(&dvs_q, 2 * sizeof(void*)));
        CUDA_CHECK(cudaMemcpy(dk_b, d_k_bf16, 2 * sizeof(void*), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dv_b, d_v_bf16, 2 * sizeof(void*), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dt_b, d_tail, 2 * sizeof(void*), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dc_b, d_comp, 2 * sizeof(void*), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dk_q, d_k_q4, 2 * sizeof(void*), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dv_q, d_v_q4, 2 * sizeof(void*), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dks_q, d_ks_q4, 2 * sizeof(void*), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dvs_q, d_vs_q4, 2 * sizeof(void*), cudaMemcpyHostToDevice));

        launch_qwen4_attn_qk_prep_batch(
            d_qproj, d_kin, d_vin, d_qn, d_kn, d_q_bf16, d_g_bf16, dk_b, dv_b,
            B, L, d_pos, Hq, Hkv, HD, rotary_dim, rope_theta, eps, stream);
        launch_qwen4_attn_qk_prep_batch_q4(
            d_qproj, d_kin, d_vin, d_qn, d_kn, d_q_q4, d_g_q4, dk_q, dv_q, dks_q, dvs_q,
            B, L, d_pos, Hq, Hkv, HD, rotary_dim, rope_theta, eps, stream);
        launch_qwen4_qsa_prep_and_compress_batch(
            d_idx, d_iqn, d_ikn, d_idx_q, dt_b, dc_b,
            B, L, d_pos, idx_heads, idx_dim, rotary_dim, compress_ratio, budget, rope_theta, eps, stream);

        launch_qwen4_dense_attn_batch(
            d_q_bf16, d_g_bf16, dk_b, dv_b, d_part_o, d_part_ml, d_out_bf16, B, L, d_pos, Hq, Hkv, HD, stream);
        launch_qwen4_dense_attn_batch_q4(
            d_q_q4, d_g_q4, dk_q, dv_q, dks_q, dvs_q, d_part_o, d_part_ml, d_out_q4, B, L, d_pos, Hq, Hkv, HD, stream);
        assert_parity("7. batch_dense_B2_L4",
                      compare_bf16(fetch(d_out_q4, (size_t)B * L * Hq * HD),
                                   fetch(d_out_bf16, (size_t)B * L * Hq * HD)));

        launch_qwen4_sparse_attn_batch(
            d_q_bf16, d_g_bf16, dk_b, dv_b, d_idx_q, dc_b, d_scores, d_sel, d_part_o, d_part_ml, d_out_bf16,
            B, L, d_pos, max_groups, Hq, Hkv, HD, idx_heads, idx_dim, compress_ratio, budget, stream);
        launch_qwen4_sparse_attn_batch_q4(
            d_q_q4, d_g_q4, dk_q, dv_q, dks_q, dvs_q, d_idx_q, dc_b, d_scores, d_sel, d_part_o, d_part_ml, d_out_q4,
            B, L, d_pos, max_groups, Hq, Hkv, HD, idx_heads, idx_dim, compress_ratio, budget, stream);
        assert_parity("8. batch_sparse_B2_L4",
                      compare_bf16(fetch(d_out_q4, (size_t)B * L * Hq * HD),
                                   fetch(d_out_bf16, (size_t)B * L * Hq * HD)));
    }

    printf("\nSPEC-24B Q4_1_G32 KV Cache CUDA parity tests: ALL 8 PASSED!\n");
    cudaStreamDestroy(stream);
    return 0;
}
