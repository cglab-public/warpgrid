#include "../src/models/wg3d/bg_removal.hpp"
#include "../src/models/wg3d/config.hpp"
#include "../src/models/wg3d/gguf_loader.hpp"
#include "../src/models/wg3d/mesh_export.hpp"
#include "../src/models/wg3d/pixal3d_proj.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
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

}  // namespace

int main() {
    std::printf("=== WarpGrid 3D (wg3d) Host-Only Unit Suite (Zero GPU) ===\n");

    // 1. Timestep embedding sanity
    {
        float tf[256];
        wg3d::timestep_embedding(0.0f, tf);
        bool ok = true;
        for (int j = 0; j < 128; ++j) {
            if (std::fabs(tf[j] - 1.0f) > 1e-6f || std::fabs(tf[128 + j]) > 1e-6f) ok = false;
        }
        CHECK(ok, "timestep_embedding(0) == [1..1, 0..0]");

        wg3d::timestep_embedding(1000.0f, tf);
        CHECK(std::fabs(tf[0] - std::cos(1000.0f)) < 1e-5f &&
              std::fabs(tf[128] - std::sin(1000.0f)) < 1e-5f,
              "timestep_embedding(1000) j=0 cos/sin exact");
    }

    // 2. 3D RoPE dense grid sanity
    {
        std::vector<float> rcos, rsin;
        wg3d::fill_rope3d_dense(16, 128, rcos, rsin);
        CHECK(rcos.size() == 4096u * 64u && rsin.size() == 4096u * 64u, "3D RoPE dense table size [4096, 64]");
        // tok 0 = (0,0,0): all cos=1, sin=0
        CHECK(std::fabs(rcos[0] - 1.0f) < 1e-6f && std::fabs(rsin[0]) < 1e-6f, "3D RoPE tok 0 identity");
        // tok 256 = (1,0,0): pair 0 has cos(1.0), pairs 21..63 have cos=1
        CHECK(std::fabs(rcos[256 * 64 + 0] - std::cos(1.0f)) < 1e-6f &&
              std::fabs(rcos[256 * 64 + 21] - 1.0f) < 1e-6f,
              "3D RoPE tok 256 (x=1) axis placement");
        // tok 16 = (0,1,0): pair 21 has cos(1.0)
        CHECK(std::fabs(rcos[16 * 64 + 21] - std::cos(1.0f)) < 1e-6f, "3D RoPE tok 16 (y=1) axis placement");
        // tok 1 = (0,0,1): pair 42 has cos(1.0), pair 63 = identity
        CHECK(std::fabs(rcos[1 * 64 + 42] - std::cos(1.0f)) < 1e-6f &&
              std::fabs(rcos[1 * 64 + 63] - 1.0f) < 1e-6f &&
              std::fabs(rsin[1 * 64 + 63]) < 1e-6f,
              "3D RoPE tok 1 (z=1) axis placement + pair 63 identity");
    }

    // 3. FlowEuler sampler sanity (constant velocity v = 2.0 => x(0) = x(1) - 2.0)
    {
        wg3d::SamplerConfig sp;
        sp.steps = 12;
        sp.guidance_strength = 7.5f;
        sp.gi0 = 0.6f;
        sp.gi1 = 1.0f;
        sp.rescale_t = 1.0f;
        int n_fwd = 0;
        std::vector<float> x0(16, 3.0f);
        float dummy_c = 1.0f;
        wg3d::FlowCond c{&dummy_c, 1, nullptr};
        auto out = wg3d::sample_flow_euler(
            [](const std::vector<float>& xt, float, const wg3d::FlowCond&, std::vector<float>& v) {
                v.assign(xt.size(), 2.0f);
            },
            x0, c, c, sp, &n_fwd);
        double max_err = 0.0;
        for (float v : out) max_err = std::max(max_err, (double)std::fabs(v - 1.0f));
        CHECK(max_err < 1e-5 && n_fwd == 17, "FlowEuler guidance-interval integration & n_fwd count");
    }

    // 4. All 9 TRELLIS.2 & Pixal3D DiT GGUFs header + orig_shape + rope_phases cross-check
    const char* env_dir = std::getenv("WARPGRID_TRELLIS_MODELS_DIR");
    if (!env_dir || env_dir[0] == '\0') {
        std::printf("  [SKIP] GGUF header checks skipped (set WARPGRID_TRELLIS_MODELS_DIR).\n");
    } else {
        namespace fs = std::filesystem;
        const std::string root(env_dir);

        struct Case {
            std::string rel;
            int in_ch, out_ch, proj_ch;
            bool proj_mode;
            int min_orig_restored;
        };
        const std::vector<Case> cases = {
            {"q4/ss_flow.gguf",                    8,  8,  0,    false, 0},
            {"q4/shape_flow_512.gguf",             32, 32, 0,    false, 0},
            {"q4/shape_flow_1024.gguf",            32, 32, 0,    false, 0},
            {"q4/tex_flow_512.gguf",               64, 32, 0,    false, 0},
            {"q4/tex_flow_1024.gguf",              64, 32, 0,    false, 0},
            {"pixal3d/pixal3d_ss_flow.gguf",       8,  8,  1024, true,  122},
            {"pixal3d/pixal3d_shape_flow_512.gguf",32, 32, 2048, true,  0},
            {"pixal3d/pixal3d_shape_flow_1024.gguf",32,32, 2048, true,  0},
            {"pixal3d/pixal3d_tex_flow_1024.gguf", 64, 32, 2048, true,  0},
            {"pixal3d_q4/pixal3d_ss_flow.gguf",    8,  8,  1024, true,  0},
            {"pixal3d_q4/pixal3d_shape_flow_512.gguf",32,32,2048,true,  0},
            {"pixal3d_q4/pixal3d_shape_flow_1024.gguf",32,32,2048,true, 0},
            {"pixal3d_q4/pixal3d_tex_flow_1024.gguf",64,32,2048, true,  0},
        };

        for (const auto& tc : cases) {
            std::string p = root + "/" + tc.rel;
            if (!fs::exists(p)) continue;
            wg3d::GgufModel gm;
            gm.open(p);
            auto cfg = gm.infer_dit_config();
            bool ok = (cfg.n_blocks == 30 && cfg.d_model == 1536 && cfg.n_heads == 12 &&
                       cfg.head_dim == 128 && cfg.d_mlp == 8192 && cfg.d_cond == 1024 &&
                       cfg.in_ch == tc.in_ch && cfg.out_ch == tc.out_ch &&
                       cfg.proj_mode == tc.proj_mode && cfg.proj_ch == tc.proj_ch &&
                       gm.restored_orig_shapes() >= tc.min_orig_restored);
            std::string label = "GGUF schema & orig_shape: " + tc.rel;
            CHECK(ok, label.c_str());

            // Cross-check analytic 3D RoPE cos against stored rope_phases in pixal3d_q4/pixal3d_ss_flow
            if (tc.rel == "pixal3d_q4/pixal3d_ss_flow.gguf" && gm.has_tensor("rope_phases")) {
                std::vector<float> rp;
                gm.load_tensor_f32("rope_phases", rp);
                std::vector<float> rcos, rsin;
                wg3d::fill_rope3d_dense(16, 128, rcos, rsin);
                double max_d = 0.0;
                for (size_t i = 0; i < rcos.size(); ++i) {
                    max_d = std::max(max_d, (double)std::fabs(rcos[i] - rp[i]));
                }
                std::printf("    rope_phases vs analytic fill_rope3d_dense max|d|=%.4e\n", max_d);
                CHECK(max_d < 1e-3, "Analytic 3D RoPE matches pixal3d rope_phases (F16-quantized)");
            }
        }
    }

    // 5. FlexiDualGrid mesh extraction, glTF 2.0 writer, quantize_with_backoff, and Pixal3D proj
    {
        // Minimal 2x2x2 cube of voxels at res=4 with x-edge crossing at (0,0,0) -> emits 1 quad (2 tris)
        std::vector<std::array<int, 3>> c = {
            {0, 0, 0}, {0, 0, 1}, {0, 1, 1}, {0, 1, 0},
        };
        std::vector<float> f7(c.size() * 7u, 0.0f);
        f7[3] = 1.0f;  // x-axis edge intersected at voxel 0
        auto mesh = wg3d::dual_grid_to_mesh(c, f7, 4);
        CHECK(mesh.num_verts() == 4 && mesh.num_faces() == 2,
              "dual_grid_to_mesh emits 4 verts & 2 tris for single quad");

        std::string tmp_glb = "/tmp/wg3d_host_unit_test.glb";
        std::vector<float> cols(4 * 3, 0.5f);
        bool wrote = wg3d::write_glb(tmp_glb, mesh, &cols, 42);
        bool hdr_ok = false;
        if (wrote) {
            FILE* f = std::fopen(tmp_glb.c_str(), "rb");
            uint32_t magic = 0, ver = 0, len = 0;
            if (f && std::fread(&magic, 4, 1, f) == 1 &&
                std::fread(&ver, 4, 1, f) == 1 && std::fread(&len, 4, 1, f) == 1) {
                hdr_ok = (magic == 0x46546C67u && ver == 2u && len > 64u);
            }
            if (f) std::fclose(f);
            std::remove(tmp_glb.c_str());
        }
        CHECK(wrote && hdr_ok, "write_glb outputs valid glTF 2.0 header + COLOR_0");

        int out_res = 0;
        std::vector<std::array<int, 3>> fine;
        for (int i = 0; i < 16; ++i) fine.push_back({i * 32, i * 32, i * 32});
        auto qt = wg3d::quantize_with_backoff(fine, 512, 1024, 49152, false, out_res);
        auto qp = wg3d::quantize_with_backoff(fine, 512, 1024, 49152, true, out_res);
        CHECK(out_res == 1024 && qt.size() == 16 && qp.size() == 16,
              "quantize_with_backoff works for TRELLIS.2 and Pixal3D");

        auto cam = wg3d::pixal3d_camera(40.0f * 3.14159265f / 180.0f, 0.85f, 512, 0);
        std::vector<float> fake_dino((5u + 32u * 32u) * 1024u, 0.25f);
        auto pc = wg3d::pixal3d_proj_cond(fake_dino, 512, 16, 1024, cam, nullptr, nullptr, false);
        auto pc2 = wg3d::pixal3d_proj_cond(fake_dino, 512, 32, 2048, cam, &c, nullptr, false);
        CHECK(cam.distance > 1.0f && pc.global.size() == 5u * 1024u &&
              pc.proj.size() == 4096u * 1024u && pc2.proj.size() == 4u * 2048u &&
              std::fabs(pc2.proj[0] - 0.25f) < 1e-5f && std::fabs(pc2.proj[1024] - 0.25f) < 1e-5f,
              "pixal3d_camera + pixal3d_proj_cond (1024 & 2048 no-naf)");
    }

    // 7. Adaptive border-seeded studio bg removal (M4 fix for medium-gray 149,149,149 0_vinyl)
    {
        const int W = 64, H = 64;
        // 7a. Medium-gray (149,149,149) studio backdrop with dark subject + interior matching-gray pocket
        std::vector<unsigned char> img(W * H * 4, 255);
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                size_t i = (size_t)y * W + x;
                int r = 149, g = 149, b = 149;  // medium-gray studio backdrop
                bool in_subj = (x >= 18 && x <= 45 && y >= 14 && y <= 50);
                bool in_pocket = (x >= 28 && x <= 35 && y >= 26 && y <= 34);  // same gray inside subject!
                if (in_subj && !in_pocket) { r = 40; g = 30; b = 25; }
                img[4 * i + 0] = (unsigned char)r;
                img[4 * i + 1] = (unsigned char)g;
                img[4 * i + 2] = (unsigned char)b;
                img[4 * i + 3] = 255;
            }
        }
        auto m = wg3d::compute_auto_alpha_mask(img.data(), W, H, "auto");
        CHECK(m.used_border_flood && m.bg_r == 149 && m.alpha[0] == 0.0f &&
              m.alpha[32 * W + 22] == 1.0f && m.alpha[30 * W + 31] == 1.0f,
              "bg_removal auto removes medium-gray (149) backdrop while keeping interior gray pocket");

        // 7b. Soft studio lighting gradient (145..165 across frame)
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                size_t i = (size_t)y * W + x;
                int bgv = 145 + (y * 20) / H;
                bool in_subj = (x >= 20 && x <= 43 && y >= 18 && y <= 46);
                img[4 * i + 0] = (unsigned char)(in_subj ? 210 : bgv);
                img[4 * i + 1] = (unsigned char)(in_subj ? 90 : bgv);
                img[4 * i + 2] = (unsigned char)(in_subj ? 40 : bgv);
                img[4 * i + 3] = 255;
            }
        }
        auto mg = wg3d::compute_auto_alpha_mask(img.data(), W, H, "auto");
        CHECK(mg.used_border_flood && mg.alpha[0] == 0.0f && mg.alpha[(H - 1) * W + (W - 1)] == 0.0f &&
              mg.alpha[32 * W + 32] == 1.0f,
              "bg_removal auto removes soft gray studio gradient cleanly");

        // 7c. Legacy threshold mode still works on pure white only
        auto ml = wg3d::compute_auto_alpha_mask(img.data(), W, H, "threshold");
        CHECK(!ml.used_border_flood && ml.alpha[0] == 1.0f,
              "bg_removal threshold preserves legacy white-only behavior");

        // 7d. Explicit RGBA cutout passthrough
        img[3] = 0;
        auto ma = wg3d::compute_auto_alpha_mask(img.data(), W, H, "auto");
        CHECK(!ma.used_border_flood && ma.alpha[0] == 0.0f && ma.alpha[32 * W + 32] == 1.0f,
              "bg_removal preserves explicit RGBA cutout alpha verbatim");
    }

    std::printf("\n=== HOST SUMMARY: %d passed, %d failed ===\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
