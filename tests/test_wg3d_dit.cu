#include "../src/models/wg3d/config.hpp"
#include "../src/models/wg3d/gguf_loader.hpp"
#include "../src/models/wg3d/cuda/kernels.cuh"
#include "../src/models/wg3d/cuda/dit_model.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

#define CHECK_COND(cond, msg)                                                           \
    do {                                                                                \
        if (cond) {                                                                     \
            ++g_pass;                                                                   \
            std::printf("  [PASS] %s\n", msg);                                          \
        } else {                                                                        \
            ++g_fail;                                                                   \
            std::printf("  [FAIL] %s (line %d)\n", msg, __LINE__);                      \
        }                                                                               \
    } while (0)

struct DiffStats {
    double max_abs = 0.0;
    double rms_rel = 0.0;
    double cosine = 0.0;
    size_t non_finite = 0;
};

DiffStats compare_vecs(const std::vector<float>& a, const std::vector<float>& b) {
    DiffStats s{};
    if (a.size() != b.size() || a.empty()) {
        s.max_abs = 1e9;
        return s;
    }
    double dot = 0.0, na = 0.0, nb = 0.0, err2 = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            ++s.non_finite;
            continue;
        }
        double da = a[i], db = b[i];
        double diff = std::fabs(da - db);
        if (diff > s.max_abs) s.max_abs = diff;
        err2 += diff * diff;
        dot += da * db;
        na += da * da;
        nb += db * db;
    }
    s.rms_rel = (nb > 0.0) ? std::sqrt(err2 / nb) : std::sqrt(err2);
    s.cosine = (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 0.0;
    return s;
}

std::vector<float> make_rand_f32(size_t n, uint32_t seed, float scale = 0.5f) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, scale);
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = dist(rng);
    return v;
}

// ---- Pure CPU FP32 Oracle helpers (matching trellis.cpp dit.cpp bit-for-bit) ----
void cpu_linear(const float* X, const float* W, const float* B, float* Y,
                int M, int N, int K) {
    for (int m = 0; m < M; ++m) {
        const float* xr = X + (size_t)m * K;
        float* yr = Y + (size_t)m * N;
        for (int n = 0; n < N; ++n) {
            const float* wr = W + (size_t)n * K;
            double acc = B ? (double)B[n] : 0.0;
            for (int k = 0; k < K; ++k) acc += (double)xr[k] * (double)wr[k];
            yr[n] = (float)acc;
        }
    }
}

void cpu_layernorm(const float* X, const float* w, const float* b,
                   const float* scale, const float* shift,
                   float* Y, int L, int D, float eps) {
    for (int t = 0; t < L; ++t) {
        const float* xr = X + (size_t)t * D;
        float* yr = Y + (size_t)t * D;
        double mean = 0.0;
        for (int d = 0; d < D; ++d) mean += xr[d];
        mean /= (double)D;
        double var = 0.0;
        for (int d = 0; d < D; ++d) {
            double df = xr[d] - mean;
            var += df * df;
        }
        double inv = 1.0 / std::sqrt(var / (double)D + (double)eps);
        for (int d = 0; d < D; ++d) {
            double v = (xr[d] - mean) * inv;
            if (w) v *= w[d];
            if (b) v += b[d];
            if (scale) v *= (1.0 + scale[d]);
            if (shift) v += shift[d];
            yr[d] = (float)v;
        }
    }
}

void cpu_rmsnorm_head(float* x, const float* gamma, int L, int nh, int hd, float eps) {
    for (int t = 0; t < L; ++t) {
        for (int h = 0; h < nh; ++h) {
            float* ptr = x + ((size_t)h * L + t) * hd;
            const float* g = gamma + h * hd;
            double ss = 0.0;
            for (int d = 0; d < hd; ++d) ss += (double)ptr[d] * ptr[d];
            double inv = 1.0 / std::sqrt(ss / (double)hd + (double)eps);
            for (int d = 0; d < hd; ++d) ptr[d] = (float)((double)ptr[d] * inv * g[d]);
        }
    }
}

void cpu_rope3d(float* x, const float* rcos, const float* rsin, int L, int nh, int hd) {
    const int half = hd / 2;
    for (int t = 0; t < L; ++t) {
        const float* cp = rcos + (size_t)t * half;
        const float* sp = rsin + (size_t)t * half;
        for (int h = 0; h < nh; ++h) {
            float* ptr = x + ((size_t)h * L + t) * hd;
            for (int p = 0; p < half; ++p) {
                float e = ptr[2 * p];
                float o = ptr[2 * p + 1];
                ptr[2 * p] = e * cp[p] - o * sp[p];
                ptr[2 * p + 1] = o * cp[p] + e * sp[p];
            }
        }
    }
}

void cpu_sdpa(const float* Q, const float* K, const float* V, float* O,
              int Lq, int Lk, int nh, int hd) {
    const double scale = 1.0 / std::sqrt((double)hd);
    const int D = nh * hd;
    std::vector<double> scores((size_t)Lk);
    for (int h = 0; h < nh; ++h) {
        for (int q = 0; q < Lq; ++q) {
            const float* qr = Q + ((size_t)h * Lq + q) * hd;
            double m = -1e300;
            for (int k = 0; k < Lk; ++k) {
                const float* kr = K + ((size_t)h * Lk + k) * hd;
                double dot = 0.0;
                for (int d = 0; d < hd; ++d) dot += (double)qr[d] * kr[d];
                scores[(size_t)k] = dot * scale;
                if (scores[(size_t)k] > m) m = scores[(size_t)k];
            }
            double sum = 0.0;
            for (int k = 0; k < Lk; ++k) {
                scores[(size_t)k] = std::exp(scores[(size_t)k] - m);
                sum += scores[(size_t)k];
            }
            float* orow = O + (size_t)q * D + h * hd;
            for (int d = 0; d < hd; ++d) {
                double acc = 0.0;
                for (int k = 0; k < Lk; ++k) {
                    const float* vr = V + ((size_t)h * Lk + k) * hd;
                    acc += (scores[(size_t)k] / sum) * vr[d];
                }
                orow[d] = (float)acc;
            }
        }
    }
}

// ---- T2: Synthetic GPU Kernel Parity Tests ----
void test_kernels_synthetic() {
    std::printf("\n=== T2: Synthetic sm_89 Kernel Parity ===\n");
    cudaStream_t st = nullptr;
    cudaStreamCreate(&st);

    // 2.1 LayerNorm + AdaLN-Zero
    {
        const int L = 64, D = 1536;
        auto h = make_rand_f32((size_t)L * D, 101);
        auto sc = make_rand_f32(D, 102, 0.2f);
        auto sh = make_rand_f32(D, 103, 0.2f);
        std::vector<float> ref((size_t)L * D);
        cpu_layernorm(h.data(), nullptr, nullptr, sc.data(), sh.data(), ref.data(), L, D, 1e-6f);

        float *dh, *dsc, *dsh, *dout_f32;
        __nv_bfloat16* dout_bf16;
        cudaMalloc(&dh, h.size() * 4);
        cudaMalloc(&dsc, D * 4);
        cudaMalloc(&dsh, D * 4);
        cudaMalloc(&dout_f32, h.size() * 4);
        cudaMalloc(&dout_bf16, h.size() * 2);
        cudaMemcpy(dh, h.data(), h.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dsc, sc.data(), D * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dsh, sh.data(), D * 4, cudaMemcpyHostToDevice);

        wg3d::cuda::launch_layernorm_f32(dh, nullptr, nullptr, dsc, dsh, dout_f32, L, D, 1e-6f, st);
        wg3d::cuda::launch_layernorm_modulate_bf16(dh, nullptr, nullptr, dsc, dsh, dout_bf16, L, D, 1e-6f, st);
        std::vector<float> got_f32(h.size());
        std::vector<uint16_t> got_bf16_u16(h.size());
        cudaMemcpyAsync(got_f32.data(), dout_f32, h.size() * 4, cudaMemcpyDeviceToHost, st);
        cudaMemcpyAsync(got_bf16_u16.data(), dout_bf16, h.size() * 2, cudaMemcpyDeviceToHost, st);
        cudaStreamSynchronize(st);

        std::vector<float> got_bf16(h.size());
        for (size_t i = 0; i < h.size(); ++i) got_bf16[i] = wg3d::bf16_bits_to_f32(got_bf16_u16[i]);

        auto df32 = compare_vecs(got_f32, ref);
        auto dbf16 = compare_vecs(got_bf16, ref);
        std::printf("  LN+AdaLN F32 : max|d|=%.3e rms_rel=%.3e cos=%.7f\n", df32.max_abs, df32.rms_rel, df32.cosine);
        std::printf("  LN+AdaLN BF16: max|d|=%.3e rms_rel=%.3e cos=%.7f\n", dbf16.max_abs, dbf16.rms_rel, dbf16.cosine);
        CHECK_COND(df32.max_abs < 1e-5 && df32.non_finite == 0, "LN+AdaLN F32 exact parity");
        CHECK_COND(dbf16.rms_rel < 3e-3 && dbf16.cosine > 0.99999 && dbf16.non_finite == 0, "LN+AdaLN BF16 parity");

        cudaFree(dh); cudaFree(dsc); cudaFree(dsh); cudaFree(dout_f32); cudaFree(dout_bf16);
    }

    // 2.2 Bidirectional WMMA FA2 (D=128) on unaligned Lq=137, Lk=211 (ZERO padding mask!)
    {
        const int Lq = 137, Lk = 211, nh = 12, hd = 128;
        auto q = make_rand_f32((size_t)nh * Lq * hd, 201, 0.4f);
        auto k = make_rand_f32((size_t)nh * Lk * hd, 202, 0.4f);
        auto v = make_rand_f32((size_t)nh * Lk * hd, 203, 0.4f);
        std::vector<float> ref((size_t)Lq * nh * hd);
        cpu_sdpa(q.data(), k.data(), v.data(), ref.data(), Lq, Lk, nh, hd);

        float *dq_f, *dk_f, *dv_f;
        __nv_bfloat16 *dq_b, *dk_b, *dv_b, *do_b;
        cudaMalloc(&dq_f, q.size() * 4); cudaMalloc(&dk_f, k.size() * 4); cudaMalloc(&dv_f, v.size() * 4);
        cudaMalloc(&dq_b, q.size() * 2); cudaMalloc(&dk_b, k.size() * 2); cudaMalloc(&dv_b, v.size() * 2);
        cudaMalloc(&do_b, ref.size() * 2);
        cudaMemcpy(dq_f, q.data(), q.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dk_f, k.data(), k.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dv_f, v.data(), v.size() * 4, cudaMemcpyHostToDevice);

        wg3d::cuda::launch_f32_to_bf16(dq_f, dq_b, q.size(), st);
        wg3d::cuda::launch_f32_to_bf16(dk_f, dk_b, k.size(), st);
        wg3d::cuda::launch_f32_to_bf16(dv_f, dv_b, v.size(), st);
        wg3d::cuda::launch_fa2_bidir_bf16(dq_b, dk_b, dv_b, do_b, Lq, Lk, nh, st);

        std::vector<uint16_t> out_u16(ref.size());
        cudaMemcpyAsync(out_u16.data(), do_b, ref.size() * 2, cudaMemcpyDeviceToHost, st);
        cudaStreamSynchronize(st);
        std::vector<float> got(ref.size());
        for (size_t i = 0; i < ref.size(); ++i) got[i] = wg3d::bf16_bits_to_f32(out_u16[i]);

        auto d = compare_vecs(got, ref);
        std::printf("  FA2 bidir (Lq=137,Lk=211): max|d|=%.3e rms_rel=%.3e cos=%.7f nan=%zu\n",
                    d.max_abs, d.rms_rel, d.cosine, d.non_finite);
        CHECK_COND(d.non_finite == 0 && d.cosine > 0.9999 && d.rms_rel < 1e-2,
                   "FA2 bidir D=128 unaligned Lq/Lk parity (0 padding mask)");

        cudaFree(dq_f); cudaFree(dk_f); cudaFree(dv_f);
        cudaFree(dq_b); cudaFree(dk_b); cudaFree(dv_b); cudaFree(do_b);
    }

    // 2.3 Exact FP32 SDPA (Pixal3D Lk=5 global tokens)
    {
        const int Lq = 128, Lk = 5, nh = 12, hd = 128;
        auto q = make_rand_f32((size_t)nh * Lq * hd, 301, 0.5f);
        auto k = make_rand_f32((size_t)nh * Lk * hd, 302, 0.5f);
        auto v = make_rand_f32((size_t)nh * Lk * hd, 303, 0.5f);
        std::vector<float> ref((size_t)Lq * nh * hd);
        cpu_sdpa(q.data(), k.data(), v.data(), ref.data(), Lq, Lk, nh, hd);

        float *dq, *dk, *dv, *dout;
        cudaMalloc(&dq, q.size() * 4); cudaMalloc(&dk, k.size() * 4);
        cudaMalloc(&dv, v.size() * 4); cudaMalloc(&dout, ref.size() * 4);
        cudaMemcpy(dq, q.data(), q.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dk, k.data(), k.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dv, v.data(), v.size() * 4, cudaMemcpyHostToDevice);

        wg3d::cuda::launch_sdpa_exact_f32(dq, dk, dv, nullptr, dout, Lq, Lk, nh, st);
        std::vector<float> got(ref.size());
        cudaMemcpyAsync(got.data(), dout, ref.size() * 4, cudaMemcpyDeviceToHost, st);
        cudaStreamSynchronize(st);

        auto d = compare_vecs(got, ref);
        std::printf("  SDPA exact F32 (Lk=5): max|d|=%.3e rms_rel=%.3e cos=%.7f\n",
                    d.max_abs, d.rms_rel, d.cosine);
        CHECK_COND(d.non_finite == 0 && d.max_abs < 1e-5 && d.cosine > 0.999999,
                   "Exact FP32 SDPA Lk=5 (Pixal3D) parity");

        cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dout);
    }

    // 2.4 Q4_0 GPU dequant vs Host Q4_0 dequant
    {
        const size_t nblocks = 128;
        const size_t numel = nblocks * 32;
        std::vector<uint8_t> q4(nblocks * 18);
        std::mt19937 rng(404);
        for (size_t b = 0; b < nblocks; ++b) {
            uint16_t d_f16 = 0x3800u;  // 0.5 in F16
            q4[b * 18 + 0] = (uint8_t)(d_f16 & 0xFFu);
            q4[b * 18 + 1] = (uint8_t)(d_f16 >> 8);
            for (int j = 0; j < 16; ++j) q4[b * 18 + 2 + j] = (uint8_t)(rng() & 0xFFu);
        }
        std::vector<float> ref(numel);
        wg3d::dequant_q4_0_to_f32(q4.data(), ref.data(), numel);

        uint8_t* dq4;
        float* df32;
        __nv_bfloat16* dbf16;
        cudaMalloc(&dq4, q4.size());
        cudaMalloc(&df32, numel * 4);
        cudaMalloc(&dbf16, numel * 2);
        cudaMemcpy(dq4, q4.data(), q4.size(), cudaMemcpyHostToDevice);
        wg3d::cuda::launch_dequant_q4_0_to_f32(dq4, df32, numel, st);
        wg3d::cuda::launch_dequant_q4_0_to_bf16(dq4, dbf16, numel, st);

        std::vector<float> got_f32(numel);
        std::vector<uint16_t> got_b16(numel);
        cudaMemcpyAsync(got_f32.data(), df32, numel * 4, cudaMemcpyDeviceToHost, st);
        cudaMemcpyAsync(got_b16.data(), dbf16, numel * 2, cudaMemcpyDeviceToHost, st);
        cudaStreamSynchronize(st);
        std::vector<float> got_bf(numel);
        for (size_t i = 0; i < numel; ++i) got_bf[i] = wg3d::bf16_bits_to_f32(got_b16[i]);

        auto df = compare_vecs(got_f32, ref);
        auto db = compare_vecs(got_bf, ref);
        CHECK_COND(df.max_abs == 0.0, "Q4_0 GPU->F32 bit-exact vs host");
        CHECK_COND(db.max_abs < 2e-2 && db.cosine > 0.99999, "Q4_0 GPU->BF16 parity");
        cudaFree(dq4); cudaFree(df32); cudaFree(dbf16);
    }

    cudaStreamDestroy(st);
}

// ---- T3: Real GGUF Block-0 Pure CPU FP32 Oracle vs GPU DiTModel ----
void test_real_block0_parity(const std::string& gguf_path, const char* label,
                             int R, int Lc, bool expect_proj) {
    std::printf("\n=== T3: Real GGUF Block-0 CPU FP32 Parity (%s) ===\n", label);
    wg3d::GgufModel gm;
    gm.open(gguf_path);
    wg3d::DiTConfig cfg = gm.infer_dit_config();
    std::printf("  config: arch=%s blocks=%d D=%d nh=%d hd=%d mlp=%d in=%d out=%d proj=%d(%d) orig_restored=%d\n",
                cfg.arch.c_str(), cfg.n_blocks, cfg.d_model, cfg.n_heads, cfg.head_dim,
                cfg.d_mlp, cfg.in_ch, cfg.out_ch, (int)cfg.proj_mode, cfg.proj_ch,
                gm.restored_orig_shapes());
    CHECK_COND(cfg.proj_mode == expect_proj, "DiTConfig proj_mode auto-detection");
    CHECK_COND(cfg.n_blocks == 30 && cfg.d_model == 1536 && cfg.head_dim == 128, "DiTConfig dims match");

    const int L = R * R * R;
    const int D = cfg.d_model;
    const int nh = cfg.n_heads;
    const int hd = cfg.head_dim;

    auto xt = make_rand_f32((size_t)L * cfg.in_ch, 501, 0.5f);
    auto cond = make_rand_f32((size_t)Lc * cfg.d_cond, 502, 0.5f);
    std::vector<float> proj;
    if (cfg.proj_mode) proj = make_rand_f32((size_t)L * cfg.proj_ch, 503, 0.5f);
    const float t_scaled = 750.0f;

    // Run GPU DiTModel
    wg3d::cuda::DiTModel model;
    model.load(gguf_path);
    model.prepare_dense(R, Lc);
    wg3d::FlowCond fc{cond.data(), Lc, cfg.proj_mode ? proj.data() : nullptr};
    std::vector<float> gpu_out, gpu_after_in, gpu_tmod, gpu_after_b0;
    model.forward_with_intermediates(xt, t_scaled, fc, gpu_out, &gpu_after_in, &gpu_tmod, &gpu_after_b0);
    std::printf("  GPU mode=%s weight_vram=%.1f MiB pinned=%.1f MiB act_vram=%.1f MiB\n",
                model.stats().streamed_blocks ? "2-bank-streamed" : "resident",
                model.stats().weight_vram_bytes / (1024.0 * 1024.0),
                model.stats().host_pinned_bytes / (1024.0 * 1024.0),
                model.stats().activation_vram_bytes / (1024.0 * 1024.0));

    // Check full 30-block output has 0 NaN/Inf
    size_t bad = 0;
    for (float v : gpu_out) if (!std::isfinite(v)) ++bad;
    CHECK_COND(bad == 0 && (int)gpu_out.size() == L * cfg.out_ch, "Full 30-block forward finite output");

    // Pure CPU FP32 Oracle for input_layer + t_embedder + adaLN + Block 0
    auto load_f32 = [&](const std::string& name) {
        std::vector<float> v;
        gm.load_tensor_f32(name, v);
        return v;
    };

    // 1) input_layer
    std::vector<float> cpu_h((size_t)L * D);
    {
        auto w = load_f32("input_layer.weight");
        auto b = load_f32("input_layer.bias");
        cpu_linear(xt.data(), w.data(), b.data(), cpu_h.data(), L, D, cfg.in_ch);
        auto d = compare_vecs(gpu_after_in, cpu_h);
        std::printf("  after_input: max|d|=%.3e rms_rel=%.3e cos=%.7f\n", d.max_abs, d.rms_rel, d.cosine);
        CHECK_COND(d.max_abs < 1e-4 && d.cosine > 0.999999, "after_input FP32 parity");
    }

    // 2) t_embedder + adaLN_modulation.1
    std::vector<float> cpu_mod((size_t)(6 * D));
    {
        float tfreq[256];
        wg3d::timestep_embedding(t_scaled, tfreq);
        std::vector<float> te(D), te2(D);
        auto w0 = load_f32("t_embedder.mlp.0.weight");
        auto b0 = load_f32("t_embedder.mlp.0.bias");
        cpu_linear(tfreq, w0.data(), b0.data(), te.data(), 1, D, 256);
        for (float& x : te) x = x / (1.0f + std::exp(-x));
        auto w2 = load_f32("t_embedder.mlp.2.weight");
        auto b2 = load_f32("t_embedder.mlp.2.bias");
        cpu_linear(te.data(), w2.data(), b2.data(), te2.data(), 1, D, D);
        for (float& x : te2) x = x / (1.0f + std::exp(-x));
        auto wm = load_f32("adaLN_modulation.1.weight");
        auto bm = load_f32("adaLN_modulation.1.bias");
        cpu_linear(te2.data(), wm.data(), bm.data(), cpu_mod.data(), 1, 6 * D, D);
        auto d = compare_vecs(gpu_tmod, cpu_mod);
        std::printf("  t_emb_mod  : max|d|=%.3e rms_rel=%.3e cos=%.7f\n", d.max_abs, d.rms_rel, d.cosine);
        CHECK_COND(d.max_abs < 1e-4 && d.cosine > 0.999999, "t_emb_mod FP32 parity");
    }

    // 3) Block 0
    {
        std::vector<float> rcos, rsin;
        wg3d::fill_rope3d_dense(R, hd, rcos, rsin);

        auto bmod = load_f32("blocks.0.modulation");
        std::vector<float> mb(6 * D);
        for (int i = 0; i < 6 * D; ++i) mb[i] = bmod[i] + cpu_mod[i];
        const float* shift_msa = mb.data() + 0 * D;
        const float* scale_msa = mb.data() + 1 * D;
        const float* gate_msa  = mb.data() + 2 * D;
        const float* shift_mlp = mb.data() + 3 * D;
        const float* scale_mlp = mb.data() + 4 * D;
        const float* gate_mlp  = mb.data() + 5 * D;

        // Self-attention
        std::vector<float> hh((size_t)L * D);
        cpu_layernorm(cpu_h.data(), nullptr, nullptr, scale_msa, shift_msa, hh.data(), L, D, cfg.ln_eps);
        std::vector<float> qkv((size_t)L * 3 * D);
        {
            auto w = load_f32("blocks.0.self_attn.to_qkv.weight");
            auto b = load_f32("blocks.0.self_attn.to_qkv.bias");
            cpu_linear(hh.data(), w.data(), b.data(), qkv.data(), L, 3 * D, D);
        }
        std::vector<float> Q((size_t)nh * L * hd), K((size_t)nh * L * hd), V((size_t)nh * L * hd);
        for (int t = 0; t < L; ++t) {
            for (int h = 0; h < nh; ++h) {
                std::memcpy(&Q[((size_t)h * L + t) * hd], &qkv[(size_t)t * 3 * D + h * hd], hd * 4);
                std::memcpy(&K[((size_t)h * L + t) * hd], &qkv[(size_t)t * 3 * D + D + h * hd], hd * 4);
                std::memcpy(&V[((size_t)h * L + t) * hd], &qkv[(size_t)t * 3 * D + 2 * D + h * hd], hd * 4);
            }
        }
        auto qg = load_f32("blocks.0.self_attn.q_rms_norm.gamma");
        auto kg = load_f32("blocks.0.self_attn.k_rms_norm.gamma");
        cpu_rmsnorm_head(Q.data(), qg.data(), L, nh, hd, cfg.rms_eps);
        cpu_rmsnorm_head(K.data(), kg.data(), L, nh, hd, cfg.rms_eps);
        cpu_rope3d(Q.data(), rcos.data(), rsin.data(), L, nh, hd);
        cpu_rope3d(K.data(), rcos.data(), rsin.data(), L, nh, hd);
        std::vector<float> attn((size_t)L * D), sub((size_t)L * D);
        cpu_sdpa(Q.data(), K.data(), V.data(), attn.data(), L, L, nh, hd);
        {
            auto w = load_f32("blocks.0.self_attn.to_out.weight");
            auto b = load_f32("blocks.0.self_attn.to_out.bias");
            cpu_linear(attn.data(), w.data(), b.data(), sub.data(), L, D, D);
        }
        for (int t = 0; t < L; ++t)
            for (int d = 0; d < D; ++d)
                cpu_h[(size_t)t * D + d] += sub[(size_t)t * D + d] * gate_msa[d];

        // Cross-attention
        auto n2w = load_f32("blocks.0.norm2.weight");
        auto n2b = load_f32("blocks.0.norm2.bias");
        cpu_layernorm(cpu_h.data(), n2w.data(), n2b.data(), nullptr, nullptr, hh.data(), L, D, cfg.ln_eps);
        const std::string ca = cfg.proj_mode ? "blocks.0.cross_attn.cross_attn_block" : "blocks.0.cross_attn";
        std::vector<float> cq_raw((size_t)L * D), ckv_raw((size_t)Lc * 2 * D);
        {
            auto wq = load_f32(ca + ".to_q.weight");
            auto bq = load_f32(ca + ".to_q.bias");
            cpu_linear(hh.data(), wq.data(), bq.data(), cq_raw.data(), L, D, D);
            auto wkv = load_f32(ca + ".to_kv.weight");
            auto bkv = load_f32(ca + ".to_kv.bias");
            cpu_linear(cond.data(), wkv.data(), bkv.data(), ckv_raw.data(), Lc, 2 * D, cfg.d_cond);
        }
        std::vector<float> cQ((size_t)nh * L * hd), cK((size_t)nh * Lc * hd), cV((size_t)nh * Lc * hd);
        for (int t = 0; t < L; ++t)
            for (int h = 0; h < nh; ++h)
                std::memcpy(&cQ[((size_t)h * L + t) * hd], &cq_raw[(size_t)t * D + h * hd], hd * 4);
        for (int t = 0; t < Lc; ++t)
            for (int h = 0; h < nh; ++h) {
                std::memcpy(&cK[((size_t)h * Lc + t) * hd], &ckv_raw[(size_t)t * 2 * D + h * hd], hd * 4);
                std::memcpy(&cV[((size_t)h * Lc + t) * hd], &ckv_raw[(size_t)t * 2 * D + D + h * hd], hd * 4);
            }
        auto cqg = load_f32(ca + ".q_rms_norm.gamma");
        auto ckg = load_f32(ca + ".k_rms_norm.gamma");
        cpu_rmsnorm_head(cQ.data(), cqg.data(), L, nh, hd, cfg.rms_eps);
        cpu_rmsnorm_head(cK.data(), ckg.data(), Lc, nh, hd, cfg.rms_eps);
        cpu_sdpa(cQ.data(), cK.data(), cV.data(), attn.data(), L, Lc, nh, hd);
        {
            auto w = load_f32(ca + ".to_out.weight");
            auto b = load_f32(ca + ".to_out.bias");
            cpu_linear(attn.data(), w.data(), b.data(), sub.data(), L, D, D);
        }
        for (size_t i = 0; i < cpu_h.size(); ++i) cpu_h[i] += sub[i];

        if (cfg.proj_mode) {
            auto wp = load_f32("blocks.0.cross_attn.proj_linear.weight");
            auto bp = load_f32("blocks.0.cross_attn.proj_linear.bias");
            cpu_linear(proj.data(), wp.data(), bp.data(), sub.data(), L, D, cfg.proj_ch);
            for (size_t i = 0; i < cpu_h.size(); ++i) cpu_h[i] += sub[i];
        }

        // MLP
        cpu_layernorm(cpu_h.data(), nullptr, nullptr, scale_mlp, shift_mlp, hh.data(), L, D, cfg.ln_eps);
        std::vector<float> mid((size_t)L * cfg.d_mlp);
        {
            auto w0 = load_f32("blocks.0.mlp.mlp.0.weight");
            auto b0 = load_f32("blocks.0.mlp.mlp.0.bias");
            cpu_linear(hh.data(), w0.data(), b0.data(), mid.data(), L, cfg.d_mlp, D);
        }
        constexpr float kSqrt2OverPi = 0.7978845608028654f;
        for (float& x : mid) {
            x = 0.5f * x * (1.0f + std::tanh(kSqrt2OverPi * (x + 0.044715f * x * x * x)));
        }
        {
            auto w2 = load_f32("blocks.0.mlp.mlp.2.weight");
            auto b2 = load_f32("blocks.0.mlp.mlp.2.bias");
            cpu_linear(mid.data(), w2.data(), b2.data(), sub.data(), L, D, cfg.d_mlp);
        }
        for (int t = 0; t < L; ++t)
            for (int d = 0; d < D; ++d)
                cpu_h[(size_t)t * D + d] += sub[(size_t)t * D + d] * gate_mlp[d];

        auto d = compare_vecs(gpu_after_b0, cpu_h);
        std::printf("  after_blk0 : max|d|=%.3e rms_rel=%.3e cos=%.7f\n", d.max_abs, d.rms_rel, d.cosine);
        CHECK_COND(d.non_finite == 0 && d.cosine > 0.9999 && d.rms_rel < 1e-2,
                   "Block-0 end-to-end GPU BF16 vs CPU FP32 parity");
    }
}

// ---- T4: Full-Scale RTX 4050 sm_89 Benchmark & VRAM Budget Audit ----
void bench_real_dit(const std::string& gguf_path, const char* label,
                    int L, int Lc, bool is_dense, int R, int iters) {
    std::printf("\n=== T4: Full-Scale Benchmark (%s, L=%d, Lc=%d) ===\n", label, L, Lc);
    wg3d::cuda::DiTModel model;
    model.load(gguf_path);
    const auto& cfg = model.config();

    if (is_dense) {
        model.prepare_dense(R, Lc);
    } else {
        std::vector<std::array<int, 3>> coords((size_t)L);
        for (int i = 0; i < L; ++i) {
            coords[(size_t)i] = {i & 63, (i >> 6) & 63, (i >> 12) & 63};
        }
        model.prepare_sparse(coords, Lc);
    }

    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    double used_mib = (double)(total_b - free_b) / (1024.0 * 1024.0);
    double total_mib = (double)total_b / (1024.0 * 1024.0);

    auto xt = make_rand_f32((size_t)L * cfg.in_ch, 701, 0.5f);
    auto cond = make_rand_f32((size_t)Lc * cfg.d_cond, 702, 0.5f);
    std::vector<float> proj;
    if (cfg.proj_mode) proj = make_rand_f32((size_t)L * cfg.proj_ch, 703, 0.5f);
    wg3d::FlowCond fc{cond.data(), Lc, cfg.proj_mode ? proj.data() : nullptr};
    std::vector<float> v_out;

    // Warmup
    model.forward(xt, 1000.0f, fc, v_out);
    size_t bad = 0;
    for (float x : v_out) if (!std::isfinite(x)) ++bad;

    // Timed runs
    double sum_ms = 0.0, min_ms = 1e9;
    for (int it = 0; it < iters; ++it) {
        model.forward(xt, 1000.0f - it * 80.0f, fc, v_out);
        double ms = model.stats().last_forward_ms;
        sum_ms += ms;
        if (ms < min_ms) min_ms = ms;
    }
    double avg_ms = sum_ms / iters;

    cudaMemGetInfo(&free_b, &total_b);
    double peak_used_mib = (double)(total_b - free_b) / (1024.0 * 1024.0);

    std::printf("  mode=%s  weights=%.1f MiB  pinned=%.1f MiB  acts=%.1f MiB\n",
                model.stats().streamed_blocks ? "2-bank-streamed" : "resident",
                model.stats().weight_vram_bytes / (1024.0 * 1024.0),
                model.stats().host_pinned_bytes / (1024.0 * 1024.0),
                model.stats().activation_vram_bytes / (1024.0 * 1024.0));
    std::printf("  VRAM total=%.0f MiB  used_after_load=%.0f MiB  used_after_run=%.0f MiB\n",
                total_mib, used_mib, peak_used_mib);
    std::printf("  avg_fwd=%.1f ms  min_fwd=%.1f ms  (22-fwd=%.2f s, 20-fwd=%.2f s)  nan=%zu\n",
                avg_ms, min_ms, avg_ms * 22.0 / 1000.0, avg_ms * 20.0 / 1000.0, bad);

    CHECK_COND(bad == 0, "Full-scale forward 0 NaN/Inf");
    CHECK_COND(peak_used_mib <= 5200.0, "VRAM stays under 5200 MiB hard cap (0 OOM)");
}

}  // namespace

int main() {
    std::printf("=== WarpGrid 3D (wg3d) M1 DiT Parity & Benchmark Suite ===\n");
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess) {
        std::printf("GPU: %s (sm_%d%d, %d SMs, %.0f MiB VRAM)\n",
                    prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                    prop.totalGlobalMem / (1024.0 * 1024.0));
    }

    // T2: Always runs (zero external model dependency)
    test_kernels_synthetic();

    // T1 / T3 / T4: Run on real TRELLIS.2 & Pixal3D GGUFs when WARPGRID_TRELLIS_MODELS_DIR is set
    const char* env_dir = std::getenv("WARPGRID_TRELLIS_MODELS_DIR");
    if (!env_dir || env_dir[0] == '\0') {
        std::printf("\n[SKIP] Real GGUF parity/benchmark skipped (set WARPGRID_TRELLIS_MODELS_DIR to run).\n");
    } else {
        namespace fs = std::filesystem;
        const std::string root(env_dir);
        const std::string q4_ss = root + "/q4/ss_flow.gguf";
        const std::string q4_sh1024 = root + "/q4/shape_flow_1024.gguf";
        const std::string px_bf16_ss = root + "/pixal3d/pixal3d_ss_flow.gguf";
        const std::string px_bf16_sh1024 = root + "/pixal3d/pixal3d_shape_flow_1024.gguf";

        // T1: Header & orig_shape inventory validation
        std::printf("\n=== T1: Multi-Model GGUF Loader & orig_shape Audit ===\n");
        if (fs::exists(px_bf16_ss)) {
            wg3d::GgufModel gm;
            gm.open(px_bf16_ss);
            auto cfg = gm.infer_dit_config();
            CHECK_COND(gm.restored_orig_shapes() == 122, "pixal3d_ss_flow BF16 restores 122 orig_shape tensors");
            CHECK_COND(cfg.in_ch == 8 && cfg.d_model == 1536 && cfg.proj_mode && cfg.proj_ch == 1024,
                       "pixal3d_ss_flow BF16 inferred config exact");
        }
        if (fs::exists(px_bf16_sh1024)) {
            wg3d::GgufModel gm;
            gm.open(px_bf16_sh1024);
            auto cfg = gm.infer_dit_config();
            CHECK_COND(cfg.in_ch == 32 && cfg.out_ch == 32 && cfg.proj_mode && cfg.proj_ch == 2048,
                       "pixal3d_shape_flow_1024 BF16 inferred config exact");
        }

        // T3: Real GGUF Block-0 CPU FP32 parity
        if (fs::exists(q4_ss)) {
            test_real_block0_parity(q4_ss, "TRELLIS.2 ss_flow Q4_0", /*R=*/4, /*Lc=*/37, false);
        }
        if (fs::exists(px_bf16_ss)) {
            test_real_block0_parity(px_bf16_ss, "Pixal3D ss_flow BF16 (2-bank streamed)", /*R=*/4, /*Lc=*/5, true);
        }

        // T4: Full-scale benchmarks on RTX 4050 sm_89
        if (fs::exists(q4_ss)) {
            bench_real_dit(q4_ss, "TRELLIS.2 ss_flow Q4_0", 4096, 1029, true, 16, 5);
        }
        if (fs::exists(px_bf16_ss)) {
            bench_real_dit(px_bf16_ss, "Pixal3D ss_flow BF16 (2-bank streamed)", 4096, 5, true, 16, 5);
        }
        if (fs::exists(q4_sh1024)) {
            bench_real_dit(q4_sh1024, "TRELLIS.2 shape_flow_1024 Q4_0 (32768 sparse)", 32768, 1029, false, 64, 2);
        }
        if (fs::exists(px_bf16_sh1024)) {
            bench_real_dit(px_bf16_sh1024, "Pixal3D shape_flow_1024 BF16 (32768 sparse, 2-bank streamed)",
                           32768, 5, false, 64, 2);
        }
    }

    std::printf("\n=== SUMMARY: %d passed, %d failed ===\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
