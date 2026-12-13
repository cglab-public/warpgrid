#include "../src/models/wg3d/config.hpp"
#include "../src/models/wg3d/gguf_loader.hpp"
#include "../src/models/wg3d/cuda/dinov3.hpp"
#include "../src/models/wg3d/cuda/dit_model.hpp"
#include "../src/models/wg3d/cuda/kernels.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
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

static constexpr float SHAPE_MEAN[32] = {
    0.781296f, 0.018091f, -0.495192f, -0.558457f, 1.060530f, 0.093252f, 1.518149f, -0.933218f,
    -0.732996f, 2.604095f, -0.118341f, -2.143904f, 0.495076f, -2.179512f, -2.130751f, -0.996944f,
    0.261421f, -2.217463f, 1.260067f, -0.150213f, 3.790713f, 1.481266f, -1.046058f, -1.523667f,
    -0.059621f, 2.220780f, 1.621212f, 0.877230f, 0.567247f, -3.175944f, -3.186688f, 1.578665f
};
static constexpr float SHAPE_STD[32] = {
    5.972266f, 4.706852f, 5.445010f, 5.209927f, 5.320220f, 4.547237f, 5.020802f, 5.444004f,
    5.226681f, 5.683095f, 4.831436f, 5.286469f, 5.652043f, 5.367606f, 5.525084f, 4.730578f,
    4.805265f, 5.124013f, 5.530808f, 5.619001f, 5.103930f, 5.417670f, 5.269677f, 5.547194f,
    5.634698f, 5.235274f, 6.110351f, 5.511298f, 6.237273f, 4.879207f, 5.347008f, 5.405691f
};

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
    double mean_abs = 0.0;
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
    double dot = 0.0, na = 0.0, nb = 0.0, err2 = 0.0, sum_abs = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            ++s.non_finite;
            continue;
        }
        double da = a[i], db = b[i];
        double diff = std::fabs(da - db);
        if (diff > s.max_abs) s.max_abs = diff;
        sum_abs += diff;
        err2 += diff * diff;
        dot += da * db;
        na += da * da;
        nb += db * db;
    }
    s.mean_abs = sum_abs / (double)a.size();
    s.rms_rel = (nb > 0.0) ? std::sqrt(err2 / nb) : std::sqrt(err2);
    s.cosine = (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 0.0;
    return s;
}

void print_vec_stats(const char* tag, const std::vector<float>& v) {
    double sum = 0.0, sq = 0.0, mn = 1e30, mx = -1e30;
    size_t bad = 0;
    for (float x : v) {
        if (!std::isfinite(x)) { ++bad; continue; }
        sum += x;
        sq += (double)x * x;
        if (x < mn) mn = x;
        if (x > mx) mx = x;
    }
    double n = (double)(v.size() - bad);
    double mean = n > 0 ? sum / n : 0.0;
    double sd = n > 0 ? std::sqrt(std::max(0.0, sq / n - mean * mean)) : 0.0;
    std::printf("  [stats] %-28s n=%zu mean=%.4f std=%.4f min=%.3f max=%.3f nan=%zu\n",
                tag, v.size(), mean, sd, mn, mx, bad);
}

double vram_used_mib() {
    size_t f = 0, t = 0;
    cudaMemGetInfo(&f, &t);
    return (double)(t - f) / (1024.0 * 1024.0);
}

std::vector<float> make_rand_f32(size_t n, uint32_t seed, float scale = 0.5f) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, scale);
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = dist(rng);
    return v;
}

// A/B benchmark & 30-block full-forward parity: BF16 vs MixedFP8 (with ldmatrix FA2)
void run_bf16_vs_fp8_ab(const std::string& gguf_path, const char* label,
                        int L, int Lc, bool is_dense, int R, int iters) {
    std::printf("\n=== A/B BF16 vs MixedFP8 (%s, L=%d, Lc=%d) ===\n", label, L, Lc);
    std::vector<std::array<int, 3>> coords;
    if (!is_dense) {
        coords.resize((size_t)L);
        for (int i = 0; i < L; ++i) coords[(size_t)i] = {i & 63, (i >> 6) & 63, (i >> 12) & 63};
    }

    std::vector<float> out_bf16, out_fp8;
    double ms_bf16 = 0.0, ms_fp8 = 0.0;
    double vram_bf16 = 0.0, vram_fp8 = 0.0;
    double pin_bf16 = 0.0, pin_fp8 = 0.0;

    // 1) BF16
    {
        wg3d::cuda::DiTModel m;
        wg3d::cuda::DiTLoadOptions opt;
        opt.precision = wg3d::cuda::PrecisionMode::BF16;
        m.load(gguf_path, opt);
        const auto& cfg = m.config();
        if (is_dense) m.prepare_dense(R, Lc);
        else m.prepare_sparse(coords, Lc);

        auto xt = make_rand_f32((size_t)L * cfg.in_ch, 801, 0.5f);
        auto cond = make_rand_f32((size_t)Lc * cfg.d_cond, 802, 0.5f);
        std::vector<float> proj;
        if (cfg.proj_mode) proj = make_rand_f32((size_t)L * cfg.proj_ch, 803, 0.5f);
        wg3d::FlowCond fc{cond.data(), Lc, cfg.proj_mode ? proj.data() : nullptr};

        m.forward(xt, 750.0f, fc, out_bf16);  // warmup + parity capture
        double sum = 0.0, mn = 1e9;
        std::vector<float> tmp;
        for (int it = 0; it < iters; ++it) {
            m.forward(xt, 750.0f, fc, tmp);
            sum += m.stats().last_forward_ms;
            mn = std::min(mn, m.stats().last_forward_ms);
        }
        ms_bf16 = sum / iters;
        vram_bf16 = vram_used_mib();
        pin_bf16 = m.stats().host_pinned_bytes / (1024.0 * 1024.0);
        std::printf("  BF16    : avg=%.1f ms (min=%.1f ms, 22-fwd=%.2fs) VRAM=%.0f MiB pinned=%.0f MiB mode=%s\n",
                    ms_bf16, mn, ms_bf16 * 22.0 / 1000.0, vram_bf16, pin_bf16,
                    m.stats().streamed_blocks ? "streamed" : "resident");
    }

    // 2) MixedFP8 (blocks 0 & 29 BF16, interior 1..28 FP8 E4M3 W8A8, proj_linear FP32)
    {
        wg3d::cuda::DiTModel m;
        wg3d::cuda::DiTLoadOptions opt;
        opt.precision = wg3d::cuda::PrecisionMode::MixedFP8;
        m.load(gguf_path, opt);
        const auto& cfg = m.config();
        if (is_dense) m.prepare_dense(R, Lc);
        else m.prepare_sparse(coords, Lc);

        auto xt = make_rand_f32((size_t)L * cfg.in_ch, 801, 0.5f);
        auto cond = make_rand_f32((size_t)Lc * cfg.d_cond, 802, 0.5f);
        std::vector<float> proj;
        if (cfg.proj_mode) proj = make_rand_f32((size_t)L * cfg.proj_ch, 803, 0.5f);
        wg3d::FlowCond fc{cond.data(), Lc, cfg.proj_mode ? proj.data() : nullptr};

        m.forward(xt, 750.0f, fc, out_fp8);  // warmup + parity capture
        double sum = 0.0, mn = 1e9;
        std::vector<float> tmp;
        for (int it = 0; it < iters; ++it) {
            m.forward(xt, 750.0f, fc, tmp);
            sum += m.stats().last_forward_ms;
            mn = std::min(mn, m.stats().last_forward_ms);
        }
        ms_fp8 = sum / iters;
        vram_fp8 = vram_used_mib();
        pin_fp8 = m.stats().host_pinned_bytes / (1024.0 * 1024.0);
        std::printf("  MixedFP8: avg=%.1f ms (min=%.1f ms, 22-fwd=%.2fs) VRAM=%.0f MiB pinned=%.0f MiB mode=%s\n",
                    ms_fp8, mn, ms_fp8 * 22.0 / 1000.0, vram_fp8, pin_fp8,
                    m.stats().streamed_blocks ? "streamed" : "resident");
    }

    auto d = compare_vecs(out_fp8, out_bf16);
    std::printf("  Parity (MixedFP8 vs BF16, 30 blocks): cos=%.6f rms_rel=%.4e mean|d|=%.4e max|d|=%.4e nan=%zu | speedup=%.2fx\n",
                d.cosine, d.rms_rel, d.mean_abs, d.max_abs, d.non_finite, ms_bf16 / ms_fp8);
    CHECK_COND(d.non_finite == 0 && d.cosine > 0.995, "MixedFP8 30-block parity vs BF16 (cos > 0.995, 0 NaN)");
    CHECK_COND(vram_bf16 <= 5200.0 && vram_fp8 <= 5200.0, "VRAM <= 5200 MiB for both BF16 and MixedFP8");
}

// Load /tmp/hr_slat.bin dumped by trellis-cli --dump-slat
bool load_hr_slat_bin(const std::string& path, int& N, int& res,
                      std::vector<std::array<int, 3>>& coords,
                      std::vector<float>& slat_dn) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    if (std::fread(&N, 4, 1, f) != 1 || std::fread(&res, 4, 1, f) != 1 || N <= 0) {
        std::fclose(f);
        return false;
    }
    coords.resize((size_t)N);
    for (int i = 0; i < N; ++i) {
        int xyz[3] = {0, 0, 0};
        if (std::fread(xyz, 4, 3, f) != 3) { std::fclose(f); return false; }
        coords[(size_t)i] = {xyz[0], xyz[1], xyz[2]};
    }
    slat_dn.resize((size_t)N * 32u);
    if (std::fread(slat_dn.data(), 4, slat_dn.size(), f) != slat_dn.size()) {
        std::fclose(f);
        return false;
    }
    std::fclose(f);
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    std::string models_root;
    std::string cutout_path;
    std::string hr_slat_path;
    uint32_t seed = 42;
    int steps = 12;
    int n_lr = 0;  // active voxels @res32 from trellis-cli log (to sync exact RNG draw for HR!)

    if (const char* e = std::getenv("WARPGRID_TRELLIS_MODELS_DIR")) models_root = e;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--models" && i + 1 < argc) models_root = argv[++i];
        else if (a == "--cutout" && i + 1 < argc) cutout_path = argv[++i];
        else if (a == "--hr-slat" && i + 1 < argc) hr_slat_path = argv[++i];
        else if (a == "--seed" && i + 1 < argc) seed = (uint32_t)std::strtoul(argv[++i], nullptr, 10);
        else if (a == "--steps" && i + 1 < argc) steps = std::atoi(argv[++i]);
        else if (a == "--n-lr" && i + 1 < argc) n_lr = std::atoi(argv[++i]);
    }

    std::printf("=== WarpGrid 3D (wg3d) M2A Parity & FP8/ldmatrix Benchmark ===\n");
    if (models_root.empty()) {
        std::printf("[SKIP] Pass --models <dir> or set WARPGRID_TRELLIS_MODELS_DIR.\n");
        return 0;
    }

    namespace fs = std::filesystem;
    const std::string q4_ss = models_root + "/q4/ss_flow.gguf";
    const std::string q4_sh1024 = models_root + "/q4/shape_flow_1024.gguf";
    const std::string q4_dino = models_root + "/q4/dinov3.gguf";
    const std::string px_bf16_ss = models_root + "/pixal3d/pixal3d_ss_flow.gguf";

    // Part 1: A/B ldmatrix FA2 + BF16 vs MixedFP8
    if (fs::exists(q4_ss)) {
        run_bf16_vs_fp8_ab(q4_ss, "TRELLIS.2 ss_flow Q4_0", 4096, 1029, true, 16, 5);
    }
    if (fs::exists(px_bf16_ss)) {
        run_bf16_vs_fp8_ab(px_bf16_ss, "Pixal3D ss_flow BF16 (2-bank streamed)", 4096, 5, true, 16, 5);
    }

    // Part 2: Exact End-to-End Bell Parity vs trellis-cli (--dump-bg + --dump-slat)
    if (!cutout_path.empty() && !hr_slat_path.empty() && fs::exists(q4_dino) && fs::exists(q4_sh1024)) {
        std::printf("\n=== Part 2: Exact Bell Parity vs trellis-cli (--dump-slat) ===\n");
        int N_hr = 0, res_hr = 0;
        std::vector<std::array<int, 3>> shc;
        std::vector<float> ref_slat_dn;
        if (!load_hr_slat_bin(hr_slat_path, N_hr, res_hr, shc, ref_slat_dn)) {
            std::printf("  [FAIL] Could not read %s\n", hr_slat_path.c_str());
            return 1;
        }
        std::printf("  Loaded trellis-cli hr_slat: N_hr=%d res=%d\n", N_hr, res_hr);
        print_vec_stats("trellis-cli HR slat_dn", ref_slat_dn);

        // 2.1 DINOv3@512 and DINOv3@1024 on exact BiRefNet cutout
        auto t_d0 = std::chrono::steady_clock::now();
        std::vector<float> chw512 = wg3d::cuda::load_cutout_chw(cutout_path, 512);
        std::vector<float> cond512 = wg3d::cuda::dinov3_encode_cuda(q4_dino, chw512, 512);
        std::vector<float> chw1024 = wg3d::cuda::load_cutout_chw(cutout_path, 1024);
        std::vector<float> cond1024 = wg3d::cuda::dinov3_encode_cuda(q4_dino, chw1024, 1024);
        double dino_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_d0).count();
        std::printf("  wg3d DINOv3 (512 + 1024) finished in %.1f ms\n", dino_ms);
        print_vec_stats("wg3d cond_512 (DINOv3@512)", cond512);
        print_vec_stats("wg3d cond_1024 (DINOv3@1024)", cond1024);

        // Replay EXACT trellis-cli RNG sequence (std::mt19937(seed), normal_distribution<float>(0, 1))
        std::mt19937 rng(seed);
        std::normal_distribution<float> randn(0.0f, 1.0f);
        auto draw_noise = [&](size_t n) {
            std::vector<float> v(n);
            for (auto& x : v) x = randn(rng);
            return v;
        };
        std::vector<float> noise_ss = draw_noise(8u * 4096u);
        if (n_lr > 0) {
            // Advance RNG past LR shape_flow_512 noise draw so HR noise matches trellis-cli bit-for-bit!
            (void)draw_noise((size_t)32u * (size_t)n_lr);
        }
        std::vector<float> noise_hr = draw_noise((size_t)32u * (size_t)N_hr);

        // 2.2 ss_flow 12-step sampler: BF16 vs MixedFP8
        std::vector<float> neg512(cond512.size(), 0.0f);
        wg3d::FlowCond fc512{cond512.data(), (int)(cond512.size() / 1024u), nullptr};
        wg3d::FlowCond nfc512{neg512.data(), (int)(neg512.size() / 1024u), nullptr};
        wg3d::SamplerConfig sp_ss;
        sp_ss.steps = steps;
        sp_ss.guidance_strength = 7.5f;
        sp_ss.guidance_rescale = 0.7f;
        sp_ss.gi0 = 0.6f;
        sp_ss.gi1 = 1.0f;
        sp_ss.rescale_t = 5.0f;

        std::vector<float> z_ss_bf16, z_ss_fp8;
        for (int mode = 0; mode < 2; ++mode) {
            wg3d::cuda::DiTModel m;
            wg3d::cuda::DiTLoadOptions opt;
            opt.precision = (mode == 0) ? wg3d::cuda::PrecisionMode::BF16
                                        : wg3d::cuda::PrecisionMode::MixedFP8;
            m.load(q4_ss, opt);
            m.prepare_dense(16, fc512.n_cond);
            int nfwd = 0;
            auto ts0 = std::chrono::steady_clock::now();
            auto z = wg3d::sample_flow_euler(
                [&](const std::vector<float>& x, float ts, const wg3d::FlowCond& c, std::vector<float>& v) {
                    m.forward(x, ts, c, v);
                },
                noise_ss, fc512, nfc512, sp_ss, &nfwd);
            double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - ts0).count();
            std::printf("  ss_flow %s (%d steps, %d fwds): %.2f s (%.1f ms/fwd) VRAM=%.0f MiB\n",
                        mode == 0 ? "BF16    " : "MixedFP8", steps, nfwd, secs,
                        secs * 1000.0 / nfwd, vram_used_mib());
            if (mode == 0) z_ss_bf16 = std::move(z);
            else z_ss_fp8 = std::move(z);
        }
        auto d_ss = compare_vecs(z_ss_fp8, z_ss_bf16);
        std::printf("  ss_flow 12-step latent (MixedFP8 vs BF16): cos=%.6f rms_rel=%.4e max|d|=%.4e\n",
                    d_ss.cosine, d_ss.rms_rel, d_ss.max_abs);
        CHECK_COND(d_ss.non_finite == 0 && d_ss.cosine > 0.98, "ss_flow 12-step MixedFP8 vs BF16 parity (cos > 0.98)");

        // 2.3 shape_flow_1024 12-step sampler on EXACT Bell shc coords vs trellis-cli /tmp/hr_slat.bin!
        std::vector<float> neg1024(cond1024.size(), 0.0f);
        wg3d::FlowCond fc1024{cond1024.data(), (int)(cond1024.size() / 1024u), nullptr};
        wg3d::FlowCond nfc1024{neg1024.data(), (int)(neg1024.size() / 1024u), nullptr};
        wg3d::SamplerConfig sp_sh;
        sp_sh.steps = steps;
        sp_sh.guidance_strength = 7.5f;
        sp_sh.guidance_rescale = 0.5f;
        sp_sh.gi0 = 0.6f;
        sp_sh.gi1 = 1.0f;
        sp_sh.rescale_t = 3.0f;

        std::vector<float> hr_bf16, hr_fp8;
        for (int mode = 0; mode < 2; ++mode) {
            wg3d::cuda::DiTModel m;
            wg3d::cuda::DiTLoadOptions opt;
            opt.precision = (mode == 0) ? wg3d::cuda::PrecisionMode::BF16
                                        : wg3d::cuda::PrecisionMode::MixedFP8;
            m.load(q4_sh1024, opt);
            m.prepare_sparse(shc, fc1024.n_cond);
            int nfwd = 0;
            auto ts0 = std::chrono::steady_clock::now();
            auto sn = wg3d::sample_flow_euler(
                [&](const std::vector<float>& x, float ts, const wg3d::FlowCond& c, std::vector<float>& v) {
                    m.forward(x, ts, c, v);
                },
                noise_hr, fc1024, nfc1024, sp_sh, &nfwd);
            double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - ts0).count();
            double vram = vram_used_mib();

            // Denormalize matching trellis-cli
            std::vector<float> dn(sn.size());
            for (int n = 0; n < N_hr; ++n) {
                for (int c = 0; c < 32; ++c) {
                    dn[(size_t)n * 32u + c] = sn[(size_t)n * 32u + c] * SHAPE_STD[c] + SHAPE_MEAN[c];
                }
            }
            const char* tag = (mode == 0) ? "wg3d HR BF16    " : "wg3d HR MixedFP8";
            std::printf("  shape_flow_1024 %s (N=%d, %d steps, %d fwds): %.2f s (%.1f ms/fwd) VRAM=%.0f MiB\n",
                        tag, N_hr, steps, nfwd, secs, secs * 1000.0 / nfwd, vram);
            print_vec_stats(tag, dn);
            auto dr = compare_vecs(dn, ref_slat_dn);
            std::printf("  >>> %s vs trellis-cli /tmp/hr_slat.bin: cos=%.6f rms_rel=%.4e mean|d|=%.4e max|d|=%.4e nan=%zu\n",
                        tag, dr.cosine, dr.rms_rel, dr.mean_abs, dr.max_abs, dr.non_finite);
            CHECK_COND(dr.non_finite == 0 && vram <= 5200.0, "shape_flow_1024 0 NaN & VRAM <= 5200 MiB");
            if (n_lr > 0) {
                CHECK_COND(dr.cosine > 0.98, "shape_flow_1024 12-step trajectory matches trellis-cli hr_slat (cos > 0.98)");
            }
            if (mode == 0) hr_bf16 = std::move(dn);
            else hr_fp8 = std::move(dn);
        }
        auto d_hr_ab = compare_vecs(hr_fp8, hr_bf16);
        std::printf("  shape_flow_1024 12-step (MixedFP8 vs BF16): cos=%.6f rms_rel=%.4e mean|d|=%.4e max|d|=%.4e\n",
                    d_hr_ab.cosine, d_hr_ab.rms_rel, d_hr_ab.mean_abs, d_hr_ab.max_abs);
        CHECK_COND(d_hr_ab.non_finite == 0 && d_hr_ab.cosine > 0.98,
                   "shape_flow_1024 12-step MixedFP8 vs BF16 parity (cos > 0.98)");
    }

    std::printf("\n=== M2A SUMMARY: %d passed, %d failed ===\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
