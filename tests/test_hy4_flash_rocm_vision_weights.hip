#include "models/hy4_flash/rocm/model.hpp"
#include "models/hy4_flash/vision.hpp"
#include "safetensors.hpp"
#include "test_hy4_flash_rocm_common.hpp"
#include <chrono>
#include <filesystem>

namespace {

using hy4_rocm_test::check;

struct Distance {
    double relative = 0.0;
    double worst_cosine = 1.0;
};

/** Relative RMS distance and the lowest row cosine of `got [rows, cols]` against `want`. */
Distance distance(const float* got, const float* want, int rows, int cols) {
    Distance d;
    double err = 0.0, norm = 0.0;
    for (int r = 0; r < rows; ++r) {
        double gg = 0.0, ww = 0.0, gw = 0.0;
        for (int c = 0; c < cols; ++c) {
            const double g = got[static_cast<size_t>(r) * cols + c];
            const double w = want[static_cast<size_t>(r) * cols + c];
            gg += g * g;
            ww += w * w;
            gw += g * w;
        }
        err += gg + ww - 2.0 * gw;
        norm += ww;
        d.worst_cosine = std::min(d.worst_cosine, gw / std::sqrt(gg * ww));
    }
    d.relative = std::sqrt(std::max(err, 0.0) / norm);
    return d;
}

template <typename T>
std::vector<T> read(const SafetensorsFile& file, const std::string& name) {
    std::vector<T> v(file.info(name).nbytes / sizeof(T));
    file.pread_slice(name, 0u, v.data(), v.size() * sizeof(T));
    return v;
}

}

/** Usage: `test_hy4_flash_rocm_vision_weights <FITQ2 checkpoint> <directory of upstream tower outputs>`. */
int main(int argc, char** argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: %s <checkpoint> <reference directory>\n", argv[0]);
        return 2;
    }
    ink::Hy4FlashModel model;
    model.load(argv[1], 4096, 1024, 1);
    std::vector<std::filesystem::path> files;
    for (const auto& e : std::filesystem::directory_iterator(argv[2])) {
        if (e.path().extension() == ".safetensors") files.push_back(e.path());
    }
    std::sort(files.begin(), files.end());
    check("hy4_vision_reference_files_present", !files.empty());
    for (const auto& path : files) {
        SafetensorsFile ref;
        ref.open(path.string());
        const std::string name = path.stem().string();
        const auto rgb = read<uint8_t>(ref, "rgb");
        const auto& shape = ref.info("rgb").shape;
        const auto grid = read<int64_t>(ref, "grid_thw");
        const auto pixels = read<float>(ref, "pixel_values");
        const auto want = read<float>(ref, "features");
        ink::PreprocessedImage image = ink::hy4_vision::preprocess_rgb(
            rgb.data(), static_cast<int>(shape[1]), static_cast<int>(shape[0]), model.vision.cfg);
        const bool same_grid = image.vit_grid_h == grid[1] && image.vit_grid_w == grid[2] && image.patches_f32.size() == pixels.size();
        check((name + " patch grid").c_str(), same_grid);
        if (!same_grid) continue;
        const float level = 1.01f / (255.0f * model.vision.cfg.std_dev[0]);
        size_t off = 0;
        float worst = 0.0f;
        for (size_t i = 0; i < pixels.size(); ++i) {
            const float d = std::fabs(image.patches_f32[i] - pixels[i]);
            off += d > 1e-5f;
            worst = std::max(worst, d);
        }
        printf("  %s: %zu of %zu pixel values differ, by at most %.2g\n", name.c_str(), off, pixels.size(), worst);
        check((name + " pixels within one 8-bit level").c_str(), worst < level && off * 2000u <= pixels.size());
        const auto start = std::chrono::steady_clock::now();
        const auto rows = model.encode_image(image);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        const int width = model.vision.cfg.out_hidden;
        const bool same_size = static_cast<size_t>(rows->tokens) * static_cast<size_t>(width) == want.size();
        check((name + " token count").c_str(), same_size);
        if (!same_size) continue;
        std::vector<float> got(want.size());
        for (size_t i = 0; i < got.size(); ++i) got[i] = __bfloat162float(rows->rows[i]);
        const Distance d = distance(got.data(), want.data(), rows->tokens, width);
        printf("  %s: %d tokens in %.1f ms, relative distance %.2e, lowest row cosine %.6f\n", name.c_str(), rows->tokens, ms, d.relative, d.worst_cosine);
        check((name + " features").c_str(), d.relative < 0.01 && d.worst_cosine > 0.9995);
    }
    return hy4_rocm_test::summary("Hy4Flash ROCm vision with real weights");
}
