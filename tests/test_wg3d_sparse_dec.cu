#include "../src/models/wg3d/config.hpp"
#include "../src/models/wg3d/cuda/dinov3.hpp"
#include "../src/models/wg3d/cuda/dit_model.hpp"
#include "../src/models/wg3d/cuda/sparse_decoder.hpp"
#include "../src/models/wg3d/cuda/ss_decoder.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

#define CHECK(cond, msg)                                                  \
    do {                                                                  \
        if (cond) {                                                       \
            ++g_pass;                                                     \
            std::printf("  [PASS] %s\n", msg);                            \
        } else {                                                          \
            ++g_fail;                                                     \
            std::printf("  [FAIL] %s (line %d)\n", msg, __LINE__);        \
        }                                                                 \
    } while (0)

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

    if (const char* e = std::getenv("WARPGRID_TRELLIS_MODELS_DIR")) models_root = e;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--models" && i + 1 < argc) models_root = argv[++i];
        else if (a == "--cutout" && i + 1 < argc) cutout_path = argv[++i];
        else if (a == "--hr-slat" && i + 1 < argc) hr_slat_path = argv[++i];
    }

    std::printf("=== WarpGrid 3D (wg3d) M2B-1 Sparse Conv 3D & Decoders Verification ===\n");

    // 1. Neighbor table unit test (synthetic 3x3x3 cube -> center has 27 neighbors, corner has 8)
    {
        std::vector<std::array<int, 3>> cube;
        for (int x = 0; x < 3; ++x)
            for (int y = 0; y < 3; ++y)
                for (int z = 0; z < 3; ++z)
                    cube.push_back({x, y, z});
        auto nbr = wg3d::cuda::build_sparse_neighbor_table(cube);
        int center = 13, corner = 0;
        int c_cnt = 0, k_cnt = 0;
        for (int t = 0; t < 27; ++t) {
            if (nbr[(size_t)t * 27 + center] != 27) ++c_cnt;
            if (nbr[(size_t)t * 27 + corner] != 27) ++k_cnt;
        }
        CHECK(c_cnt == 27 && k_cnt == 8, "3D neighbor table 27-tap connectivity (center=27, corner=8)");
    }

    if (models_root.empty()) {
        std::printf("[SKIP] Model decoder tests skipped (set WARPGRID_TRELLIS_MODELS_DIR or --models).\n");
        std::printf("\n=== SUMMARY: %d passed, %d failed ===\n", g_pass, g_fail);
        return g_fail == 0 ? 0 : 1;
    }

    namespace fs = std::filesystem;
    const std::string q4_ss = models_root + "/q4/ss_flow.gguf";
    const std::string q4_ss_dec = models_root + "/q4/ss_dec.gguf";
    const std::string q4_dino = models_root + "/q4/dinov3.gguf";
    const std::string q4_sh_dec = models_root + "/q4/shape_dec.gguf";
    const std::string q4_tx_dec = models_root + "/q4/tex_dec.gguf";

    // 2. Test ss_flow -> ss_dec on Bell cutout (compare active voxels @res32 vs trellis-cli's 1975!)
    if (!cutout_path.empty() && fs::exists(q4_ss) && fs::exists(q4_ss_dec) && fs::exists(q4_dino)) {
        std::printf("\n=== Test 2: ss_flow + ss_dec (Bell 02_funny_caricatura.jpg) ===\n");
        auto chw512 = wg3d::cuda::load_cutout_chw(cutout_path, 512);
        auto cond512 = wg3d::cuda::dinov3_encode_cuda(q4_dino, chw512, 512);
        std::vector<float> neg512(cond512.size(), 0.0f);

        std::mt19937 rng(42);
        std::normal_distribution<float> randn(0.0f, 1.0f);
        std::vector<float> noise_ss(8u * 4096u);
        for (float& x : noise_ss) x = randn(rng);

        wg3d::cuda::DiTModel ss_m;
        ss_m.load(q4_ss);
        ss_m.prepare_dense(16, (int)(cond512.size() / 1024u));
        wg3d::SamplerConfig sp;
        sp.steps = 12; sp.guidance_strength = 7.5f; sp.guidance_rescale = 0.7f;
        sp.gi0 = 0.6f; sp.gi1 = 1.0f; sp.rescale_t = 5.0f;
        wg3d::FlowCond fc{cond512.data(), (int)(cond512.size() / 1024u), nullptr};
        wg3d::FlowCond nfc{neg512.data(), (int)(neg512.size() / 1024u), nullptr};
        auto z_ss = wg3d::sample_flow_euler(
            [&](const std::vector<float>& x, float ts, const wg3d::FlowCond& c, std::vector<float>& v) {
                ss_m.forward(x, ts, c, v);
            },
            noise_ss, fc, nfc, sp);
        ss_m.unload();

        auto t0 = std::chrono::steady_clock::now();
        auto logits = wg3d::cuda::ss_decode_cuda(q4_ss_dec, z_ss);
        auto coords32 = wg3d::cuda::ss_coords_from_logits(logits, 64, 32);
        double dec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        size_t bad = 0;
        for (float x : logits) if (!std::isfinite(x)) ++bad;
        std::printf("  ss_dec finished in %.1f ms | active voxels @res32 = %zu (trellis-cli ref = 1975) | nan=%zu\n",
                    dec_ms, coords32.size(), bad);
        CHECK(bad == 0, "ss_dec 0 NaN/Inf");
        CHECK(coords32.size() >= 1800 && coords32.size() <= 2150,
              "ss_dec active voxels @res32 matches trellis-cli Bell (~1975 +/- 10%)");
    }

    // 3. Test tiled shape_dec + tex_dec on exact trellis-cli Bell /tmp/hr_slat.bin (N=8734 -> ~3.57M voxels!)
    if (!hr_slat_path.empty() && fs::exists(q4_sh_dec)) {
        std::printf("\n=== Test 3: Tiled shape_dec + tex_dec on Bell /tmp/hr_slat.bin (res=1024) ===\n");
        int N_hr = 0, res_hr = 0;
        std::vector<std::array<int, 3>> shc;
        std::vector<float> slat_dn;
        if (!load_hr_slat_bin(hr_slat_path, N_hr, res_hr, shc, slat_dn)) {
            std::printf("  [FAIL] Cannot load %s\n", hr_slat_path.c_str());
            return 1;
        }
        wg3d::cuda::SparseDecodeOptions opt;
        opt.chunk_budget_mib = 256;
        opt.max_chunk_voxels = 32768;
        opt.verbose = true;

        auto so = wg3d::cuda::shape_decode_cuda(q4_sh_dec, slat_dn, shc, res_hr, opt);
        size_t bad = 0;
        double sum = 0.0;
        for (float x : so.feats7) {
            if (!std::isfinite(x)) ++bad;
            else sum += x;
        }
        std::printf("  shape_dec: %.2f s | decoded voxels @res%d = %zu (trellis-cli ref = 3567551) | peak_vram=%.0f MiB | mean=%.4f | nan=%zu\n",
                    so.decode_ms / 1000.0, so.resolution, so.coords.size(), so.peak_vram_mib,
                    so.feats7.empty() ? 0.0 : sum / so.feats7.size(), bad);
        CHECK(bad == 0, "shape_dec feats7 0 NaN/Inf");
        CHECK(so.peak_vram_mib <= 4800.0, "shape_dec peak VRAM <= 4800 MiB (0 OOM @res1024)");
        double rel_vox_diff = std::fabs((double)so.coords.size() - 3567551.0) / 3567551.0;
        std::printf("  voxel count diff vs trellis-cli = %.3f%%\n", rel_vox_diff * 100.0);
        CHECK(rel_vox_diff < 0.02, "shape_dec decoded voxel count within 2% of trellis-cli (3,567,551)");

        // Free feats7 before tex_dec just like production pipeline
        std::vector<float>().swap(so.feats7);

        if (fs::exists(q4_tx_dec)) {
            double tex_ms = 0.0, tex_vram = 0.0;
            // Use synthetic zero-mean tex latent of same shape [N_hr, 32] to test tex_dec guided by real subdiv_masks
            std::vector<float> tex_lat((size_t)N_hr * 32u, 0.1f);
            auto pbr6 = wg3d::cuda::tex_decode_cuda(q4_tx_dec, tex_lat, shc, so.subdiv_masks, opt,
                                                    &tex_ms, &tex_vram);
            size_t tbad = 0;
            for (float x : pbr6) if (!std::isfinite(x)) ++tbad;
            std::printf("  tex_dec  : %.2f s | PBR voxels = %zu (x6=%zu) | peak_vram=%.0f MiB | nan=%zu\n",
                        tex_ms / 1000.0, pbr6.size() / 6u, pbr6.size(), tex_vram, tbad);
            CHECK(tbad == 0 && pbr6.size() == so.coords.size() * 6u, "tex_dec guided PBR 6-ch finite & exact voxel match");
            CHECK(tex_vram <= 4800.0, "tex_dec peak VRAM <= 4800 MiB (0 OOM @res1024)");
        }
    }

    std::printf("\n=== M2B-1 SUMMARY: %d passed, %d failed ===\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
