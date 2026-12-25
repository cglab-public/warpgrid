#pragma once
#include "models/hy4_flash/vision.hpp"
#include <cstddef>
#include <cstdint>
#include <vector>

namespace hy4_vision_test {

/** Returns `n` deterministic weights in [-1.001, 1.001], the pattern used to compute the golden values. */
inline std::vector<float> pattern(size_t n, int salt) {
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) {
        const int64_t r = (static_cast<int64_t>(i) * 7919 + static_cast<int64_t>(salt) * 104729) % 2003 - 1001;
        v[i] = static_cast<float>(static_cast<double>(r) / 1000.0);
    }
    return v;
}

/** Returns a two-block tower small enough to compare element by element. */
inline ink::hy4_vision::VisionConfig tiny_config() {
    ink::hy4_vision::VisionConfig c;
    c.layers = 2;
    c.hidden = 8;
    c.heads = 2;
    c.intermediate = 12;
    c.patch = 2;
    c.merge = 2;
    c.out_hidden = 6;
    c.position_edge = 5;
    return c;
}

/** Fills every weight of `c` with `pattern`, numbering the tensors in forward order from salt 1. */
inline ink::hy4_vision::TowerWeights pattern_weights(const ink::hy4_vision::VisionConfig& c) {
    int salt = 0;
    const auto next = [&](size_t n) { return pattern(n, ++salt); };
    const size_t h = static_cast<size_t>(c.hidden);
    const size_t f = static_cast<size_t>(c.intermediate);
    const size_t m = static_cast<size_t>(c.merged_hidden());
    const size_t o = static_cast<size_t>(c.out_hidden);
    ink::hy4_vision::TowerWeights w;
    w.patch_w = next(h * static_cast<size_t>(c.patch_dim()));
    w.patch_b = next(h);
    w.position = next((static_cast<size_t>(c.position_edge) * static_cast<size_t>(c.position_edge) + 1u) * h);
    for (int l = 0; l < c.layers; ++l) {
        ink::hy4_vision::BlockWeights b;
        b.norm1_w = next(h);
        b.norm1_b = next(h);
        b.q_w = next(h * h);
        b.q_b = next(h);
        b.k_w = next(h * h);
        b.k_b = next(h);
        b.v_w = next(h * h);
        b.v_b = next(h);
        b.o_w = next(h * h);
        b.o_b = next(h);
        b.norm2_w = next(h);
        b.norm2_b = next(h);
        b.fc1_w = next(f * h);
        b.fc1_b = next(f);
        b.fc2_w = next(h * f);
        b.fc2_b = next(h);
        w.blocks.push_back(std::move(b));
    }
    w.merger_norm = next(h);
    w.proj0_w = next(m * h * static_cast<size_t>(c.merge) * static_cast<size_t>(c.merge));
    w.proj0_b = next(m);
    w.proj2_w = next(o * m);
    w.proj2_b = next(o);
    w.newline = next(o);
    return w;
}

/** Returns a preprocessed image with the given merged grid and optional patch values. */
inline ink::PreprocessedImage image_of(
    const ink::hy4_vision::VisionConfig& c, int rows, int cols, std::vector<float> patches = {}) {
    ink::PreprocessedImage img;
    img.grid_h = rows;
    img.grid_w = cols;
    img.vit_grid_h = rows * c.merge;
    img.vit_grid_w = cols * c.merge;
    img.total_tokens = rows * (cols + 1);
    img.patches_f32 = std::move(patches);
    return img;
}

/** Returns the interleaved RGB test pattern used for the resize golden values. */
inline std::vector<uint8_t> rgb_pattern(int width, int height) {
    std::vector<uint8_t> v;
    v.reserve(static_cast<size_t>(width) * static_cast<size_t>(height) * 3u);
    for (int y = 0; y < height; ++y)
        for (int x = 0; x < width; ++x)
            for (int c = 0; c < 3; ++c)
                v.push_back(static_cast<uint8_t>((x * 37 + y * 91 + c * 53 + (x * y) % 17 * 11) % 256));
    return v;
}

}
