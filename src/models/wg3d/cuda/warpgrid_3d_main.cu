// warpgrid-3d: sm_89 CUDA runtime for TRELLIS.2 and Pixal3D image-to-3D (.glb).
// Drop-in CLI compatible with trellis-cli flags + WarpGrid 3D extensions
// (--precision bf16|mixed-fp8, --vram-budget-mib, --json-metrics, --cutout).

#include "../config.hpp"
#include "../gguf_loader.hpp"
#include "../mesh_export.hpp"
#include "../pixal3d_proj.hpp"
#include "dinov3.hpp"
#include "dit_model.hpp"
#include "sparse_decoder.hpp"
#include "ss_decoder.hpp"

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
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

double current_vram_used_mib() {
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return 0.0;
    return (double)(total_b - free_b) / (1024.0 * 1024.0);
}

struct CliConfig {
    std::string model = "trellis";       // trellis | pixal3d
    std::string image_path;
    std::string cutout_path;
    std::string output_path = "out.glb";
    std::string models_dir;
    std::string precision = "bf16";      // bf16 | mixed-fp8
    std::string bg_removal = "auto";     // auto | threshold | none
    std::string json_metrics_path;
    int res = 1024;                      // 512 | 1024 | 1536
    int steps = 12;
    uint32_t seed = 42;
    int max_tokens = 49152;
    size_t vram_budget_mib = 5200;
    float gss = 7.5f;
    float gsh = 7.5f;
    float fov_deg = 40.0f;
    float mesh_scale = 0.85f;
    int extend_pixel = 0;
    bool texture = true;
    bool no_naf = false;
    bool dump_slat = false;
    bool verbose = false;
};

void print_usage(const char* prog) {
    std::printf(
        "Usage: %s [options] -i <image> -m <models_dir> -o <output.glb>\n"
        "       %s <image> <output.glb> [models_dir] [seed]\n\n"
        "WarpGrid 3D (wg3d sm_89) — TRELLIS.2 & Pixal3D CUDA Runtime\n\n"
        "Options:\n"
        "  --model <trellis|pixal3d>     Model family (default: trellis)\n"
        "  -i, --image <path>            Input image (PNG/JPG)\n"
        "  --cutout <path>               Pre-matted square RGBA cutout PNG (bypasses bg removal)\n"
        "  -o, --output <path>           Output .glb path (default: out.glb)\n"
        "  -m, --models <dir>            Directory containing GGUF weights\n"
        "  --res <512|1024|1536>         Target FlexiDualGrid resolution (default: 1024)\n"
        "  --steps <N>                   Flow sampling steps per stage (default: 12)\n"
        "  -s, --seed <N>                RNG seed (default: 42)\n"
        "  --precision <bf16|mixed-fp8>  DiT precision (default: bf16; mixed-fp8 is opt-in A/B)\n"
        "  --vram-budget-mib <MiB>       Soft VRAM budget for streaming/chunking (default: 5200)\n"
        "  --no-texture                  Geometry only (skip tex_flow + tex_dec)\n"
        "  --bg-removal <auto|threshold|none>  Background handling (default: auto)\n"
        "  --max-tokens <N>              HR cascade token cap before backoff (default: 49152)\n"
        "  --gss <F>                     Sparse-structure CFG strength (default: 7.5)\n"
        "  --gsh <F>                     Shape SLAT CFG strength (default: 7.5)\n"
        "  --fov <deg>                   Pixal3D camera horizontal FOV deg (default: 40.0)\n"
        "  --mesh-scale <F>              Pixal3D mesh scale (default: 0.85)\n"
        "  --extend-pixel <N>            Pixal3D border extend pixels (default: 0)\n"
        "  --no-naf                      Pixal3D: disable NAF upsampler (duplicate LR proj)\n"
        "  --dump-slat                   Dump HR shape SLAT to /tmp/hr_slat.bin\n"
        "  --json-metrics <path>         Write structured JSON timings/counts/VRAM telemetry\n"
        "  -v, --verbose                 Verbose per-stage logging\n"
        "  -h, --help                    Show this help\n",
        prog, prog);
}

bool parse_args(int argc, char** argv, CliConfig& cfg) {
    if (const char* e = std::getenv("WARPGRID_TRELLIS_MODELS_DIR")) cfg.models_dir = e;
    std::vector<std::string> pos;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char* name) -> std::string {
            if (i + 1 >= argc) throw std::runtime_error(std::string("missing value for ") + name);
            return argv[++i];
        };
        if (a == "-h" || a == "--help") {
            print_usage(argv[0]);
            return false;
        } else if (a == "--model") cfg.model = need("--model");
        else if (a == "-i" || a == "--image") cfg.image_path = need("--image");
        else if (a == "--cutout") cfg.cutout_path = need("--cutout");
        else if (a == "-o" || a == "--output") cfg.output_path = need("--output");
        else if (a == "-m" || a == "--models") cfg.models_dir = need("--models");
        else if (a == "--res") cfg.res = std::atoi(need("--res").c_str());
        else if (a == "--steps") cfg.steps = std::atoi(need("--steps").c_str());
        else if (a == "-s" || a == "--seed") cfg.seed = (uint32_t)std::strtoul(need("--seed").c_str(), nullptr, 10);
        else if (a == "--precision") cfg.precision = need("--precision");
        else if (a == "--vram-budget-mib") cfg.vram_budget_mib = (size_t)std::strtoull(need("--vram-budget-mib").c_str(), nullptr, 10);
        else if (a == "--no-texture") cfg.texture = false;
        else if (a == "--bg-removal") cfg.bg_removal = need("--bg-removal");
        else if (a == "--max-tokens") cfg.max_tokens = std::atoi(need("--max-tokens").c_str());
        else if (a == "--gss") cfg.gss = std::strtof(need("--gss").c_str(), nullptr);
        else if (a == "--gsh") cfg.gsh = std::strtof(need("--gsh").c_str(), nullptr);
        else if (a == "--fov") cfg.fov_deg = std::strtof(need("--fov").c_str(), nullptr);
        else if (a == "--mesh-scale") cfg.mesh_scale = std::strtof(need("--mesh-scale").c_str(), nullptr);
        else if (a == "--extend-pixel") cfg.extend_pixel = std::atoi(need("--extend-pixel").c_str());
        else if (a == "--no-naf") cfg.no_naf = true;
        else if (a == "--dump-slat") cfg.dump_slat = true;
        else if (a == "--json-metrics") cfg.json_metrics_path = need("--json-metrics");
        else if (a == "-v" || a == "--verbose") cfg.verbose = true;
        // Compatibility no-ops for trellis-cli flags passed by external callers
        else if (a == "--band" || a == "--atlas" || a == "--tex-res" || a == "--gpu" || a == "--backend") {
            (void)need(a.c_str());
        } else if (a == "--webp" || a == "--f32" || a == "--no-f32") {
            // accepted for drop-in CLI compatibility
        } else if (!a.empty() && a[0] == '-') {
            throw std::runtime_error("unknown option: " + a);
        } else {
            pos.push_back(a);
        }
    }
    if (cfg.image_path.empty() && cfg.cutout_path.empty() && !pos.empty()) cfg.image_path = pos[0];
    if (pos.size() >= 2 && cfg.output_path == "out.glb") cfg.output_path = pos[1];
    if (pos.size() >= 3 && cfg.models_dir.empty()) cfg.models_dir = pos[2];
    if (pos.size() >= 4) cfg.seed = (uint32_t)std::strtoul(pos[3].c_str(), nullptr, 10);

    if (cfg.image_path.empty() && cfg.cutout_path.empty()) {
        throw std::runtime_error("input image required (-i/--image or --cutout)");
    }
    if (cfg.models_dir.empty()) {
        throw std::runtime_error("models directory required (-m/--models or WARPGRID_TRELLIS_MODELS_DIR)");
    }
    if (cfg.model != "trellis" && cfg.model != "pixal3d") {
        throw std::runtime_error("invalid --model '" + cfg.model + "' (expected trellis or pixal3d)");
    }
    if (cfg.precision != "bf16" && cfg.precision != "mixed-fp8") {
        throw std::runtime_error("invalid --precision '" + cfg.precision + "' (expected bf16 or mixed-fp8)");
    }
    if (cfg.res != 512 && cfg.res != 1024 && cfg.res != 1536) {
        throw std::runtime_error("invalid --res " + std::to_string(cfg.res) + " (expected 512, 1024, or 1536)");
    }
    if (cfg.steps <= 0) {
        throw std::runtime_error("invalid --steps " + std::to_string(cfg.steps));
    }
    return true;
}

std::string resolve_gguf(const std::string& models_dir, const std::string& filename, bool is_pix) {
    namespace fs = std::filesystem;
    if (is_pix) {
        fs::path prefixed = fs::path(models_dir) / ("pixal3d_" + filename);
        if (fs::exists(prefixed)) return prefixed.string();
    }
    fs::path plain = fs::path(models_dir) / filename;
    if (fs::exists(plain)) return plain.string();
    throw std::runtime_error("missing GGUF checkpoint: " + plain.string());
}

void pixal3d_to_trellis_frame(std::vector<float>& verts) {
    for (size_t i = 0; i + 2 < verts.size(); i += 3) {
        const float y = verts[i + 1];
        const float z = verts[i + 2];
        verts[i + 1] = -z;
        verts[i + 2] = y;
    }
}

void print_stats(const char* tag, const std::vector<float>& v) {
    double s = 0.0, s2 = 0.0;
    float mn = 1e30f, mx = -1e30f;
    size_t bad = 0;
    for (float x : v) {
        if (!std::isfinite(x)) { ++bad; continue; }
        s += x;
        s2 += (double)x * x;
        if (x < mn) mn = x;
        if (x > mx) mx = x;
    }
    double n = (double)(v.size() - bad);
    double mean = n > 0 ? s / n : 0.0;
    double sd = n > 0 ? std::sqrt(std::max(0.0, s2 / n - mean * mean)) : 0.0;
    std::printf("      [stats] %s n=%zu mean=%.4f std=%.4f min=%.3f max=%.3f nan=%zu\n",
                tag, v.size(), mean, sd, mn, mx, bad);
}

}  // namespace

int main(int argc, char** argv) {
    try {
        CliConfig cfg;
        if (!parse_args(argc, argv, cfg)) return 0;

        const auto t_total = Clock::now();
        const bool is_pix = (cfg.model == "pixal3d");
        const bool cascade = (cfg.res >= 1024);
        const auto prec_mode = (cfg.precision == "mixed-fp8")
                                   ? wg3d::cuda::PrecisionMode::MixedFP8
                                   : wg3d::cuda::PrecisionMode::BF16;

        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) {
            throw std::runtime_error("CUDA device 0 unavailable");
        }

        double peak_vram = 0.0;
        auto track_vram = [&](double extra = 0.0) {
            peak_vram = std::max(peak_vram, std::max(current_vram_used_mib(), extra));
        };

        wg3d::RunMetrics metrics;
        metrics.model = cfg.model;
        metrics.precision = cfg.precision;
        metrics.input_path = cfg.cutout_path.empty() ? cfg.image_path : cfg.cutout_path;
        metrics.output_path = cfg.output_path;
        metrics.target_res = cfg.res;
        metrics.final_res = cfg.res;
        metrics.steps = cfg.steps;
        metrics.seed = cfg.seed;
        metrics.vram_budget_mib = (double)cfg.vram_budget_mib;

        std::printf("=== warpgrid-3d (wg3d sm_%d%d) ===\n", prop.major, prop.minor);
        std::printf("  GPU: %s (%.0f MiB) | model=%s | precision=%s | res=%d | steps=%d | seed=%u | budget=%zu MiB\n",
                    prop.name, (double)prop.totalGlobalMem / (1024.0 * 1024.0),
                    cfg.model.c_str(), cfg.precision.c_str(), cfg.res, cfg.steps, cfg.seed,
                    cfg.vram_budget_mib);

        // Configure DiT weight residency budget safely under vram_budget_mib:
        // Q4_0 (~730 MiB) stays 100% resident; BF16 (~2.6 GiB) automatically streams via 2 ping-pong banks.
        wg3d::cuda::DiTLoadOptions dit_opts;
        dit_opts.precision = prec_mode;
        dit_opts.max_weight_vram_mib = std::min<size_t>(1200, cfg.vram_budget_mib / 4);

        wg3d::cuda::SparseDecodeOptions dec_opts;
        dec_opts.chunk_budget_mib = (cfg.vram_budget_mib <= 4800) ? 192 : 256;
        dec_opts.verbose = cfg.verbose;

        std::mt19937 rng(cfg.seed);
        auto sample_noise = [&](size_t n) {
            std::normal_distribution<float> dist(0.0f, 1.0f);
            std::vector<float> z(n);
            for (size_t i = 0; i < n; ++i) z[i] = dist(rng);
            return z;
        };

        // ------------------------------------------------------------------
        // [1/6] Image load + DINOv3 conditioning (512 + optional 1024)
        // ------------------------------------------------------------------
        std::printf("[1/6] DINOv3 conditioning%s\n", cascade ? " (512 + 1024)" : " (512)");
        const auto t_dino = Clock::now();
        std::vector<float> chw512, chw1024;
        if (!cfg.cutout_path.empty()) {
            chw512 = wg3d::cuda::load_cutout_chw(cfg.cutout_path, 512);
            if (cascade) chw1024 = wg3d::cuda::load_cutout_chw(cfg.cutout_path, 1024);
        } else {
            chw512 = wg3d::cuda::load_image_chw(cfg.image_path, 512, cfg.bg_removal);
            if (cascade) chw1024 = wg3d::cuda::load_image_chw(cfg.image_path, 1024, cfg.bg_removal);
        }

        const std::string dino_path = resolve_gguf(cfg.models_dir, "dinov3.gguf", false);
        std::vector<float> dino512 = wg3d::cuda::dinov3_encode_cuda(dino_path, chw512, 512);
        std::vector<float>().swap(chw512);
        std::vector<float> dino1024;
        if (cascade) {
            dino1024 = wg3d::cuda::dinov3_encode_cuda(dino_path, chw1024, 1024);
            std::vector<float>().swap(chw1024);
        }
        metrics.dinov3_ms = elapsed_ms(t_dino);
        track_vram();

        constexpr size_t kGlobalFloats = 5u * 1024u;
        std::vector<float> cond512 = is_pix
            ? std::vector<float>(dino512.begin(), dino512.begin() + kGlobalFloats)
            : dino512;
        std::vector<float> cond1024;
        if (cascade) {
            cond1024 = is_pix
                ? std::vector<float>(dino1024.begin(), dino1024.begin() + kGlobalFloats)
                : dino1024;
        }
        const int Lc512 = (int)(cond512.size() / 1024u);
        const int Lc1024 = cascade ? (int)(cond1024.size() / 1024u) : 0;
        std::vector<float> neg512(cond512.size(), 0.0f);
        std::vector<float> neg1024(cond1024.size(), 0.0f);

        std::printf("      DINOv3 done in %.2f s (Lc512=%d%s) | VRAM=%.0f MiB\n",
                    metrics.dinov3_ms / 1000.0, Lc512,
                    cascade ? (", Lc1024=" + std::to_string(Lc1024)).c_str() : "",
                    current_vram_used_mib());
        if (cfg.verbose) {
            print_stats("cond_512", cond512);
            if (cascade) print_stats("cond_1024", cond1024);
        }

        // Pixal3D camera (only used when is_pix == true)
        wg3d::Pixal3DCamera cam512{}, cam1024{};
        if (is_pix) {
            const float fov_rad = cfg.fov_deg * (3.14159265358979323846f / 180.0f);
            cam512 = wg3d::pixal3d_camera(fov_rad, cfg.mesh_scale, 512, cfg.extend_pixel);
            cam1024 = wg3d::pixal3d_camera(fov_rad, cfg.mesh_scale, 1024, cfg.extend_pixel);
        }

        // ------------------------------------------------------------------
        // [2/6] Sparse-structure flow (16^3 dense) + ss_dec -> coords @res32
        // ------------------------------------------------------------------
        std::printf("[2/6] Sparse-structure flow + ss_dec\n");
        std::vector<float> z_ss;
        {
            const auto t_ss = Clock::now();
            wg3d::cuda::DiTModel m;
            m.load(resolve_gguf(cfg.models_dir, "ss_flow.gguf", is_pix), dit_opts);
            const auto& dc = m.config();
            if (is_pix && !dc.proj_mode) {
                throw std::runtime_error("--model pixal3d but ss_flow has no proj_linear (TRELLIS.2 weights?)");
            }
            if (!is_pix && dc.proj_mode) {
                throw std::runtime_error("--model trellis but ss_flow has proj_linear (pass --model pixal3d)");
            }

            wg3d::Pixal3DProjCond pc;
            if (is_pix) {
                pc = wg3d::pixal3d_proj_cond(dino512, 512, 16, dc.proj_ch, cam512, nullptr, nullptr, cfg.verbose);
            }
            m.prepare_dense(16, Lc512);

            wg3d::SamplerConfig sp;
            sp.steps = cfg.steps;
            sp.guidance_strength = cfg.gss;
            sp.guidance_rescale = 0.7f;
            sp.gi0 = 0.6f;
            sp.gi1 = 1.0f;
            sp.rescale_t = 5.0f;

            wg3d::FlowCond fc_pos{cond512.data(), Lc512, is_pix ? pc.proj.data() : nullptr};
            wg3d::FlowCond fc_neg{neg512.data(), Lc512, nullptr};

            auto z0 = sample_noise(4096u * 8u);
            z_ss = wg3d::sample_flow_euler(
                [&](const std::vector<float>& xt, float ts, const wg3d::FlowCond& c, std::vector<float>& v) {
                    m.forward(xt, ts, c, v);
                },
                z0, fc_pos, fc_neg, sp);

            metrics.ss_flow_ms = elapsed_ms(t_ss);
            track_vram();
            std::printf("      ss_flow: %.2f s (%s, %s) | VRAM=%.0f MiB\n",
                        metrics.ss_flow_ms / 1000.0,
                        m.stats().streamed_blocks ? "streamed" : "resident",
                        cfg.precision.c_str(), current_vram_used_mib());
            m.unload();
        }

        std::vector<std::array<int, 3>> lr_coords;
        {
            const auto t_dec = Clock::now();
            auto logits = wg3d::cuda::ss_decode_cuda(resolve_gguf(cfg.models_dir, "ss_dec.gguf", false), z_ss);
            lr_coords = wg3d::cuda::ss_coords_from_logits(logits, 64, 32);
            metrics.ss_dec_ms = elapsed_ms(t_dec);
            track_vram();
        }
        metrics.n_lr_tokens = (int)lr_coords.size();
        std::printf("      ss_dec:  %.1f ms -> %d active voxels @res32\n",
                    metrics.ss_dec_ms, metrics.n_lr_tokens);
        if (lr_coords.empty()) {
            throw std::runtime_error("ss_dec produced 0 active voxels");
        }

        // Helper for sparse shape flow stages
        auto run_shape_flow = [&](const std::string& gguf_name,
                                  const std::vector<std::array<int, 3>>& cds,
                                  const std::vector<float>& cond_vec,
                                  const std::vector<float>& neg_vec,
                                  int Lc, int grid_res, int S,
                                  const std::vector<float>& dino_full,
                                  const wg3d::Pixal3DCamera& cam,
                                  double& out_ms) -> std::vector<float> {
            const auto t0 = Clock::now();
            wg3d::cuda::DiTModel m;
            m.load(resolve_gguf(cfg.models_dir, gguf_name, is_pix), dit_opts);
            const auto& dc = m.config();

            wg3d::Pixal3DProjCond pc;
            if (is_pix) {
                pc = wg3d::pixal3d_proj_cond(dino_full, S, grid_res, dc.proj_ch, cam, &cds, nullptr, cfg.verbose);
            }
            m.prepare_sparse(cds, Lc);

            wg3d::SamplerConfig sp;
            sp.steps = cfg.steps;
            sp.guidance_strength = cfg.gsh;
            sp.guidance_rescale = 0.5f;
            sp.gi0 = 0.6f;
            sp.gi1 = 1.0f;
            sp.rescale_t = 3.0f;

            wg3d::FlowCond fc_pos{cond_vec.data(), Lc, is_pix ? pc.proj.data() : nullptr};
            wg3d::FlowCond fc_neg{neg_vec.data(), Lc, nullptr};

            auto z0 = sample_noise(cds.size() * 32u);
            auto out = wg3d::sample_flow_euler(
                [&](const std::vector<float>& xt, float ts, const wg3d::FlowCond& c, std::vector<float>& v) {
                    m.forward(xt, ts, c, v);
                },
                z0, fc_pos, fc_neg, sp);

            out_ms = elapsed_ms(t0);
            track_vram();
            std::printf("      %s (N=%zu, grid=%d): %.2f s (%s) | VRAM=%.0f MiB\n",
                        gguf_name.c_str(), cds.size(), grid_res, out_ms / 1000.0,
                        m.stats().streamed_blocks ? "streamed" : "resident",
                        current_vram_used_mib());
            m.unload();
            return out;
        };

        // ------------------------------------------------------------------
        // [3/6] Shape SLAT flow (LR 512 + optional cascade -> HR 1024/1536)
        // ------------------------------------------------------------------
        std::vector<float> lr_norm, slat_norm, slat_dn;
        std::vector<std::array<int, 3>> shc;
        int final_res = 512;

        if (cascade) {
            std::printf("[3/6] Shape SLAT cascade (512 -> upsample -> %d, max_tokens=%d)\n",
                        cfg.res, cfg.max_tokens);
            lr_norm = run_shape_flow("shape_flow_512.gguf", lr_coords, cond512, neg512,
                                     Lc512, 32, 512, dino512, cam512, metrics.shape_lr_ms);

            std::vector<float> lr_dn(lr_norm.size());
            for (size_t n = 0; n < lr_coords.size(); ++n) {
                for (int c = 0; c < 32; ++c) {
                    lr_dn[n * 32u + c] = lr_norm[n * 32u + c] * wg3d::kShapeStd[c] + wg3d::kShapeMean[c];
                }
            }

            const auto t_up = Clock::now();
            auto fine_coords = wg3d::cuda::shape_upsample_cuda(
                resolve_gguf(cfg.models_dir, "shape_dec.gguf", false), lr_dn, lr_coords, dec_opts);
            metrics.shape_upsample_ms = elapsed_ms(t_up);
            track_vram();

            shc = wg3d::quantize_with_backoff(fine_coords, 512, cfg.res, cfg.max_tokens, is_pix, final_res);
            metrics.final_res = final_res;
            metrics.n_hr_tokens = (int)shc.size();
            std::printf("      shape_upsample: %.2f s -> fine=%zu -> quantized @res%d (grid=%d) = %d tokens\n",
                        metrics.shape_upsample_ms / 1000.0, fine_coords.size(),
                        final_res, final_res / 16, metrics.n_hr_tokens);

            slat_norm = run_shape_flow("shape_flow_1024.gguf", shc, cond1024, neg1024,
                                       Lc1024, final_res / 16, 1024, dino1024, cam1024, metrics.shape_hr_ms);
        } else {
            std::printf("[3/6] Shape SLAT flow (512)\n");
            shc = lr_coords;
            final_res = 512;
            metrics.final_res = 512;
            metrics.n_hr_tokens = (int)shc.size();
            slat_norm = run_shape_flow("shape_flow_512.gguf", shc, cond512, neg512,
                                       Lc512, 32, 512, dino512, cam512, metrics.shape_lr_ms);
        }

        slat_dn.resize(slat_norm.size());
        for (size_t n = 0; n < shc.size(); ++n) {
            for (int c = 0; c < 32; ++c) {
                slat_dn[n * 32u + c] = slat_norm[n * 32u + c] * wg3d::kShapeStd[c] + wg3d::kShapeMean[c];
            }
        }
        if (cfg.verbose) print_stats("shape_slat_dn", slat_dn);

        if (cascade && cfg.dump_slat) {
            FILE* f = std::fopen("/tmp/hr_slat.bin", "wb");
            if (f) {
                int n = (int)shc.size(), r = final_res;
                std::fwrite(&n, 4, 1, f);
                std::fwrite(&r, 4, 1, f);
                for (const auto& c : shc) {
                    int xyz[3] = {c[0], c[1], c[2]};
                    std::fwrite(xyz, 4, 3, f);
                }
                std::fwrite(slat_dn.data(), 4, slat_dn.size(), f);
                std::fclose(f);
                std::printf("      [dump] /tmp/hr_slat.bin: N=%d res=%d\n", n, r);
            }
        }

        // ------------------------------------------------------------------
        // [4/6] FlexiDualGrid shape decode -> MeshData
        // ------------------------------------------------------------------
        std::printf("[4/6] FlexiDualGrid shape_dec @res%d -> mesh\n", final_res);
        wg3d::cuda::ShapeDecodeOutput so = wg3d::cuda::shape_decode_cuda(
            resolve_gguf(cfg.models_dir, "shape_dec.gguf", false),
            slat_dn, shc, final_res, dec_opts);
        metrics.shape_dec_ms = so.decode_ms;
        metrics.decoded_voxels = (int64_t)so.coords.size();
        track_vram(so.peak_vram_mib);

        const auto t_dg = Clock::now();
        wg3d::MeshData mesh = wg3d::dual_grid_to_mesh(so.coords, so.feats7, so.resolution);
        std::vector<float>().swap(so.feats7);  // release immediately before texture / export
        metrics.mesh_export_ms += elapsed_ms(t_dg);
        metrics.mesh_verts = mesh.num_verts();
        metrics.mesh_faces = mesh.num_faces();

        std::printf("      shape_dec: %.2f s | voxels=%lld | mesh V=%lld F=%lld | peak VRAM=%.0f MiB\n",
                    so.decode_ms / 1000.0, (long long)metrics.decoded_voxels,
                    (long long)metrics.mesh_verts, (long long)metrics.mesh_faces,
                    so.peak_vram_mib);

        // ------------------------------------------------------------------
        // [5/6] Optional texture SLAT flow + guided PBR decode
        // ------------------------------------------------------------------
        bool do_tex = cfg.texture;
        if (do_tex && is_pix && !cascade) {
            namespace fs = std::filesystem;
            if (!fs::exists(fs::path(cfg.models_dir) / "pixal3d_tex_flow_512.gguf") &&
                !fs::exists(fs::path(cfg.models_dir) / "tex_flow_512.gguf")) {
                std::printf("[5/6] (pixal3d ships no res-512 texture flow — geometry only)\n");
                do_tex = false;
            }
        }

        std::vector<float> vertex_colors;
        if (do_tex) {
            metrics.textured = true;
            std::printf("[5/6] Texture SLAT flow + guided PBR decode @res%d\n", final_res);
            const std::string tflow_name = cascade ? "tex_flow_1024.gguf" : "tex_flow_512.gguf";
            const auto& tcond = cascade ? cond1024 : cond512;
            const auto& tneg = cascade ? neg1024 : neg512;
            const int tLc = cascade ? Lc1024 : Lc512;
            const int tgrid = cascade ? (final_res / 16) : 32;
            const int tS = cascade ? 1024 : 512;
            const auto& tdino = cascade ? dino1024 : dino512;
            const auto& tcam = cascade ? cam1024 : cam512;
            const size_t tN = shc.size();

            std::vector<float> tex_lat;
            {
                const auto t_tf = Clock::now();
                wg3d::cuda::DiTModel m;
                m.load(resolve_gguf(cfg.models_dir, tflow_name, is_pix), dit_opts);
                const auto& dc = m.config();

                wg3d::Pixal3DProjCond pc;
                if (is_pix) {
                    pc = wg3d::pixal3d_proj_cond(tdino, tS, tgrid, dc.proj_ch, tcam, &shc, nullptr, cfg.verbose);
                }
                m.prepare_sparse(shc, tLc);

                wg3d::SamplerConfig sp;
                sp.steps = cfg.steps;
                sp.guidance_strength = 1.0f;
                sp.guidance_rescale = 0.0f;
                sp.gi0 = 0.6f;
                sp.gi1 = 0.9f;
                sp.rescale_t = 3.0f;

                wg3d::FlowCond fc_pos{tcond.data(), tLc, is_pix ? pc.proj.data() : nullptr};
                wg3d::FlowCond fc_neg{tneg.data(), tLc, nullptr};

                auto z0 = sample_noise(tN * 32u);
                tex_lat = wg3d::sample_flow_euler(
                    [&](const std::vector<float>& st, float ts, const wg3d::FlowCond& c, std::vector<float>& v) {
                        std::vector<float> x64(tN * 64u);
                        for (size_t n = 0; n < tN; ++n) {
                            std::memcpy(&x64[n * 64u], &st[n * 32u], 32u * sizeof(float));
                            std::memcpy(&x64[n * 64u + 32u], &slat_norm[n * 32u], 32u * sizeof(float));
                        }
                        m.forward(x64, ts, c, v);
                    },
                    z0, fc_pos, fc_neg, sp);

                metrics.tex_flow_ms = elapsed_ms(t_tf);
                track_vram();
                std::printf("      %s: %.2f s | VRAM=%.0f MiB\n",
                            tflow_name.c_str(), metrics.tex_flow_ms / 1000.0, current_vram_used_mib());
                m.unload();
            }

            for (size_t n = 0; n < tN; ++n) {
                for (int c = 0; c < 32; ++c) {
                    tex_lat[n * 32u + c] = tex_lat[n * 32u + c] * wg3d::kTexStd[c] + wg3d::kTexMean[c];
                }
            }

            double td_ms = 0.0, td_vram = 0.0;
            std::vector<float> pbr6 = wg3d::cuda::tex_decode_cuda(
                resolve_gguf(cfg.models_dir, "tex_dec.gguf", false),
                tex_lat, shc, so.subdiv_masks, dec_opts, &td_ms, &td_vram);
            metrics.tex_dec_ms = td_ms;
            track_vram(td_vram);

            const int64_t Mv = (int64_t)(pbr6.size() / 6u);
            if (Mv == mesh.num_verts()) {
                vertex_colors.resize((size_t)Mv * 3u);
                for (int64_t i = 0; i < Mv; ++i) {
                    for (int k = 0; k < 3; ++k) {
                        float v = pbr6[(size_t)i * 6u + (size_t)k] * 0.5f + 0.5f;
                        vertex_colors[(size_t)i * 3u + (size_t)k] = std::clamp(v, 0.0f, 1.0f);
                    }
                }
            }
            std::printf("      tex_dec: %.2f s | PBR voxels=%lld | peak VRAM=%.0f MiB\n",
                        td_ms / 1000.0, (long long)Mv, td_vram);
        } else {
            std::printf("[5/6] Texture stage skipped (--no-texture)\n");
        }
        std::vector<std::vector<uint8_t>>().swap(so.subdiv_masks);
        std::vector<std::array<int, 3>>().swap(so.coords);

        // ------------------------------------------------------------------
        // [6/6] Export glTF 2.0 .glb (+ optional JSON metrics)
        // ------------------------------------------------------------------
        std::printf("[6/6] Writing glTF 2.0 -> %s\n", cfg.output_path.c_str());
        const auto t_exp = Clock::now();
        if (is_pix) {
            pixal3d_to_trellis_frame(mesh.verts);
        }
        if (!wg3d::write_glb(cfg.output_path, mesh,
                             vertex_colors.empty() ? nullptr : &vertex_colors,
                             (int64_t)cfg.seed)) {
            throw std::runtime_error("failed to write .glb output: " + cfg.output_path);
        }
        metrics.mesh_export_ms += elapsed_ms(t_exp);
        metrics.total_ms = elapsed_ms(t_total);
        metrics.peak_vram_mib = peak_vram;

        if (!cfg.json_metrics_path.empty()) {
            if (!wg3d::write_json_metrics(cfg.json_metrics_path, metrics)) {
                std::fprintf(stderr, "[warn] failed to write JSON metrics: %s\n",
                             cfg.json_metrics_path.c_str());
            } else {
                std::printf("      metrics -> %s\n", cfg.json_metrics_path.c_str());
            }
        }

        std::printf("=== DONE in %.2f s | V=%lld F=%lld | peak VRAM=%.0f MiB (budget=%zu MiB, OOM=0) ===\n",
                    metrics.total_ms / 1000.0, (long long)metrics.mesh_verts,
                    (long long)metrics.mesh_faces, metrics.peak_vram_mib, cfg.vram_budget_mib);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[warpgrid-3d] ERROR: %s\n", e.what());
        return 1;
    }
}
