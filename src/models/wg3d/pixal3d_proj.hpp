#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace wg3d {

// Pixal3D frontal perspective camera + pixel-aligned DINOv3 projection conditioning
// (exact match to trellis.cpp pixal3d.cpp).
struct Pixal3DCamera {
    float camera_angle_x = 0.69115038f;  // ~39.6 deg (Blender 50mm on 32mm sensor)
    float mesh_scale = 0.85f;
    float distance = 1.0f;
};

struct Pixal3DProjCond {
    int n_global = 5;
    int proj_ch = 1024;
    std::vector<float> global;  // [5 * 1024] CLS + 4 register tokens
    std::vector<float> proj;    // [N * proj_ch] per-voxel projected features
};

inline float pixal3d_focal_pixels(float camera_angle_x, int resolution) {
    const float focal = 16.0f / std::tan(camera_angle_x * 0.5f);
    return focal * (float)resolution / 32.0f;
}

inline Pixal3DCamera pixal3d_camera(float camera_angle_x, float mesh_scale,
                                    int image_resolution, int extend_pixel) {
    if (!std::isfinite(camera_angle_x) || camera_angle_x <= 0.0f ||
        camera_angle_x >= 3.14159265358979323846f ||
        !std::isfinite(mesh_scale) || mesh_scale <= 0.0f ||
        image_resolution <= 0 || extend_pixel < 0) {
        throw std::invalid_argument("wg3d pixal3d: invalid camera parameters");
    }
    Pixal3DCamera cam;
    cam.camera_angle_x = camera_angle_x;
    cam.mesh_scale = mesh_scale;
    const float f_px = pixal3d_focal_pixels(camera_angle_x, image_resolution);
    const float x_world = -0.5f / mesh_scale;
    const float x_ndc = -(float)extend_pixel - (float)image_resolution * 0.5f;
    cam.distance = f_px * x_world / x_ndc;
    if (!std::isfinite(cam.distance) || cam.distance <= 0.0f) {
        throw std::invalid_argument("wg3d pixal3d: camera distance is not finite/positive");
    }
    return cam;
}

inline void pixal3d_project_cell(int R, int cx, int cy, int cz,
                                 const Pixal3DCamera& cam, int image_resolution,
                                 float& px, float& py) {
    const float den = R > 1 ? (float)(R - 1) : 1.0f;
    const float gx = -1.0f + 2.0f * (float)cx / den;
    const float gy = -1.0f + 2.0f * (float)cy / den;
    const float gz = -1.0f + 2.0f * (float)cz / den;
    const float s = 1.0f / (2.0f * cam.mesh_scale);
    const float wx = gx * s;
    const float wy = -gz * s;
    const float wz = gy * s;
    const float depth = wy + cam.distance;
    const float f_px = pixal3d_focal_pixels(cam.camera_angle_x, image_resolution);
    const float inv = 1.0f / (depth + 1e-8f);
    px = f_px * wx * inv + (float)image_resolution * 0.5f;
    py = -f_px * wz * inv + (float)image_resolution * 0.5f;
    if (!std::isfinite(px) || !std::isfinite(py)) {
        throw std::invalid_argument("wg3d pixal3d: projected non-finite cell coordinates");
    }
}

inline void pixal3d_sample_bilinear(const float* map, int Hf, int Wf, int C, int S,
                                    float px, float py, float* dst) {
    float gx = (px + 0.5f) * (float)Wf / (float)S - 0.5f;
    float gy = (py + 0.5f) * (float)Hf / (float)S - 0.5f;
    gx = std::min(std::max(gx, 0.0f), (float)(Wf - 1));
    gy = std::min(std::max(gy, 0.0f), (float)(Hf - 1));
    const int x0 = (int)std::floor(gx);
    const int y0 = (int)std::floor(gy);
    const int x1 = std::min(x0 + 1, Wf - 1);
    const int y1 = std::min(y0 + 1, Hf - 1);
    const float ax = gx - (float)x0;
    const float ay = gy - (float)y0;
    const float w00 = (1.0f - ax) * (1.0f - ay);
    const float w10 = ax * (1.0f - ay);
    const float w01 = (1.0f - ax) * ay;
    const float w11 = ax * ay;
    const float* p00 = map + (size_t)C * ((size_t)y0 * (size_t)Wf + (size_t)x0);
    const float* p10 = map + (size_t)C * ((size_t)y0 * (size_t)Wf + (size_t)x1);
    const float* p01 = map + (size_t)C * ((size_t)y1 * (size_t)Wf + (size_t)x0);
    const float* p11 = map + (size_t)C * ((size_t)y1 * (size_t)Wf + (size_t)x1);
    for (int j = 0; j < C; ++j) {
        dst[j] = w00 * p00[j] + w10 * p10[j] + w01 * p01[j] + w11 * p11[j];
    }
}

// Build Pixal3D global (5 tokens) + projected per-voxel conditioning ([N, proj_ch]).
// Note: when proj_ch == 2048 and hr_override is null (--no-naf mode), mirrors trellis.cpp
// by replicating the LR bilinear samples into the upper 1024 channels.
inline Pixal3DProjCond pixal3d_proj_cond(const std::vector<float>& dino,
                                         int S, int grid_res, int proj_ch,
                                         const Pixal3DCamera& cam,
                                         const std::vector<std::array<int, 3>>* coords = nullptr,
                                         const std::vector<float>* hr_override = nullptr,
                                         bool verbose = false) {
    constexpr int kDinoD = 1024;
    constexpr int kNGlobal = 5;
    constexpr int kPatch = 16;

    if (proj_ch != kDinoD && proj_ch != 2 * kDinoD) {
        throw std::runtime_error("wg3d pixal3d: unsupported proj_in_channels=" + std::to_string(proj_ch));
    }
    const int Hp = S / kPatch;
    const size_t ntok = dino.size() / kDinoD;
    if (ntok != (size_t)kNGlobal + (size_t)Hp * (size_t)Hp) {
        throw std::runtime_error("wg3d pixal3d: DINOv3 token count mismatch for S=" + std::to_string(S));
    }

    Pixal3DProjCond out;
    out.n_global = kNGlobal;
    out.proj_ch = proj_ch;
    out.global.assign(dino.begin(), dino.begin() + (size_t)kDinoD * kNGlobal);

    const float* patches = dino.data() + (size_t)kDinoD * kNGlobal;
    const size_t N = coords ? coords->size() : (size_t)grid_res * (size_t)grid_res * (size_t)grid_res;
    std::vector<float> pts(2u * N);

    size_t inside = 0;
    for (size_t t = 0; t < N; ++t) {
        int cx, cy, cz;
        if (coords) {
            cx = (*coords)[t][0];
            cy = (*coords)[t][1];
            cz = (*coords)[t][2];
        } else {
            const int R = grid_res;
            cx = (int)(t / ((size_t)R * (size_t)R));
            cy = (int)((t / (size_t)R) % (size_t)R);
            cz = (int)(t % (size_t)R);
        }
        pixal3d_project_cell(grid_res, cx, cy, cz, cam, S, pts[2u * t], pts[2u * t + 1u]);
        if (pts[2u * t] >= 0.0f && pts[2u * t] < (float)S &&
            pts[2u * t + 1u] >= 0.0f && pts[2u * t + 1u] < (float)S) {
            ++inside;
        }
    }

    out.proj.assign((size_t)proj_ch * N, 0.0f);
    for (size_t t = 0; t < N; ++t) {
        pixal3d_sample_bilinear(patches, Hp, Hp, kDinoD, S,
                                pts[2u * t], pts[2u * t + 1u],
                                &out.proj[(size_t)proj_ch * t]);
    }

    if (proj_ch == 2 * kDinoD) {
        if (hr_override && hr_override->size() == (size_t)kDinoD * N) {
            for (size_t t = 0; t < N; ++t) {
                std::copy(hr_override->begin() + (size_t)kDinoD * t,
                          hr_override->begin() + (size_t)kDinoD * (t + 1u),
                          out.proj.begin() + (size_t)proj_ch * t + kDinoD);
            }
        } else {
            for (size_t t = 0; t < N; ++t) {
                std::copy(out.proj.begin() + (size_t)proj_ch * t,
                          out.proj.begin() + (size_t)proj_ch * t + kDinoD,
                          out.proj.begin() + (size_t)proj_ch * t + kDinoD);
            }
        }
    }

    if (verbose && N > 0) {
        std::printf("      [pixal3d] proj: %.0f%% cells inside frame (grid=%d, S=%d, proj_ch=%d)\n",
                    100.0 * (double)inside / (double)N, grid_res, S, proj_ch);
    }
    return out;
}

}  // namespace wg3d
