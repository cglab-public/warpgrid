#include "models/hy4_flash/cuda/vision_kernels.cuh"
#include "hy4_cuda_test_util.hpp"
#include "hy4_fitq2_fixture.hpp"
#include "hy4_vision_fixture.hpp"
#include "hy4_vision_golden.hpp"
#include "models/hy4_flash/reference.hpp"
#include "safetensors.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace ink::hy4_cuda;
using namespace hy4_cuda_test;
using ink::hy4_vision::BlockWeights;
using ink::hy4_vision::TowerWeights;
using ink::hy4_vision::VisionConfig;

bool same_bits(const std::vector<__nv_bfloat16>& a, const std::vector<__nv_bfloat16>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(__nv_bfloat16)) == 0;
}

/** Returns the largest element difference, or infinity on a size mismatch or a non-finite value. */
double max_error(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return INFINITY;
    double worst = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i])) return INFINITY;
        worst = std::max(worst, std::fabs(static_cast<double>(a[i]) - b[i]));
    }
    return worst;
}

std::vector<float> rand_f32(size_t n, float scale) { return to_f32(rand_bf16(n, scale)); }

double exact_gelu(double x) { return 0.5 * x * (1.0 + std::erf(x / std::sqrt(2.0))); }

/** Computes `y = x @ w^T + b` for `[n, in]` rows. */
std::vector<float> dense(const std::vector<float>& x, const std::vector<float>& w, const std::vector<float>& b, size_t in) {
    const size_t out = b.size();
    const size_t n = x.size() / in;
    std::vector<float> y(n * out);
    for (size_t r = 0; r < n; ++r) {
        for (size_t o = 0; o < out; ++o) {
            double acc = b[o];
            for (size_t i = 0; i < in; ++i) acc += static_cast<double>(w[o * in + i]) * x[r * in + i];
            y[r * out + o] = static_cast<float>(acc);
        }
    }
    return y;
}

std::vector<float> layer_norm(const std::vector<float>& x, const std::vector<float>& w, const std::vector<float>& b, double eps) {
    const size_t h = w.size();
    std::vector<float> y(x.size());
    for (size_t r = 0; r < x.size() / h; ++r) {
        double mean = 0.0;
        double var = 0.0;
        for (size_t i = 0; i < h; ++i) mean += x[r * h + i];
        mean /= static_cast<double>(h);
        for (size_t i = 0; i < h; ++i) var += (x[r * h + i] - mean) * (x[r * h + i] - mean);
        const double inv = 1.0 / std::sqrt(var / static_cast<double>(h) + eps);
        for (size_t i = 0; i < h; ++i) y[r * h + i] = static_cast<float>((x[r * h + i] - mean) * inv * w[i] + b[i]);
    }
    return y;
}

/** Host reference of one encoder block, checked against the upstream golden output before it is used. */
std::vector<float> reference_block(const BlockWeights& w, const VisionConfig& c, std::vector<float> x) {
    const size_t h = static_cast<size_t>(c.hidden);
    const size_t n = x.size() / h;
    const size_t hd = static_cast<size_t>(c.head_dim());
    const auto a = layer_norm(x, w.norm1_w, w.norm1_b, c.norm_eps);
    const auto q = dense(a, w.q_w, w.q_b, h);
    const auto k = dense(a, w.k_w, w.k_b, h);
    const auto v = dense(a, w.v_w, w.v_b, h);
    std::vector<float> att(n * h);
    std::vector<double> p(n);
    for (size_t head = 0; head < static_cast<size_t>(c.heads); ++head) {
        const size_t at = head * hd;
        for (size_t i = 0; i < n; ++i) {
            double top = -INFINITY;
            for (size_t j = 0; j < n; ++j) {
                double dot = 0.0;
                for (size_t d = 0; d < hd; ++d) dot += static_cast<double>(q[i * h + at + d]) * k[j * h + at + d];
                p[j] = dot / std::sqrt(static_cast<double>(hd));
                top = std::max(top, p[j]);
            }
            double sum = 0.0;
            for (auto& s : p) sum += (s = std::exp(s - top));
            std::vector<double> row(hd, 0.0);
            for (size_t j = 0; j < n; ++j)
                for (size_t d = 0; d < hd; ++d) row[d] += p[j] / sum * v[j * h + at + d];
            for (size_t d = 0; d < hd; ++d) att[i * h + at + d] = static_cast<float>(row[d]);
        }
    }
    const auto o = dense(att, w.o_w, w.o_b, h);
    for (size_t i = 0; i < x.size(); ++i) x[i] += o[i];
    auto f = dense(layer_norm(x, w.norm2_w, w.norm2_b, c.norm_eps), w.fc1_w, w.fc1_b, h);
    for (auto& e : f) e = static_cast<float>(exact_gelu(e));
    const auto m = dense(f, w.fc2_w, w.fc2_b, static_cast<size_t>(c.intermediate));
    for (size_t i = 0; i < x.size(); ++i) x[i] += m[i];
    return x;
}

/** Writes a vision tower as raw BF16 `vit.*` tensors. */
void write_tower(hy4_fitq2_test::TinyArchive& a, const VisionConfig& c, const TowerWeights& w) {
    const auto add = [&](const std::string& name, const std::vector<int>& shape, const std::vector<float>& values) {
        std::vector<uint16_t> bits(values.size());
        for (size_t i = 0; i < bits.size(); ++i) bits[i] = ink::fitq2::f32_to_bf16_rn(values[i]);
        std::string dims;
        for (const int d : shape) dims += (dims.empty() ? "" : ",") + std::to_string(d);
        a.part("vit." + name + ".data", "BF16", dims, bits);
        a.record("vit." + name, "\"kind\":\"exact\",\"shape\":[" + dims + "],\"parts\":{\"data\":\"vit." + name +
                                    ".data\"},\"dtype\":\"BF16\"");
    };
    const int h = c.hidden;
    const int f = c.intermediate;
    const int m = c.merged_hidden();
    add("embeddings.patch_embedding.weight", {h, c.channels, c.patch, c.patch}, w.patch_w);
    add("embeddings.patch_embedding.bias", {h}, w.patch_b);
    add("embeddings.position_embedding.weight", {c.position_edge * c.position_edge + 1, h}, w.position);
    for (size_t l = 0; l < w.blocks.size(); ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        const auto& b = w.blocks[l];
        add(p + "input_layernorm.weight", {h}, b.norm1_w);
        add(p + "input_layernorm.bias", {h}, b.norm1_b);
        add(p + "self_attn.q_proj.weight", {h, h}, b.q_w);
        add(p + "self_attn.q_proj.bias", {h}, b.q_b);
        add(p + "self_attn.k_proj.weight", {h, h}, b.k_w);
        add(p + "self_attn.k_proj.bias", {h}, b.k_b);
        add(p + "self_attn.v_proj.weight", {h, h}, b.v_w);
        add(p + "self_attn.v_proj.bias", {h}, b.v_b);
        add(p + "self_attn.o_proj.weight", {h, h}, b.o_w);
        add(p + "self_attn.o_proj.bias", {h}, b.o_b);
        add(p + "post_attention_layernorm.weight", {h}, b.norm2_w);
        add(p + "post_attention_layernorm.bias", {h}, b.norm2_b);
        add(p + "mlp.dense_h_to_4h.weight", {f, h}, b.fc1_w);
        add(p + "mlp.dense_h_to_4h.bias", {f}, b.fc1_b);
        add(p + "mlp.dense_4h_to_h.weight", {h, f}, b.fc2_w);
        add(p + "mlp.dense_4h_to_h.bias", {h}, b.fc2_b);
    }
    add("perceive.norm.weight", {h}, w.merger_norm);
    add("perceive.proj.0.weight", {m, h, c.merge, c.merge}, w.proj0_w);
    add("perceive.proj.0.bias", {m}, w.proj0_b);
    add("perceive.proj.2.weight", {c.out_hidden, m}, w.proj2_w);
    add("perceive.proj.2.bias", {c.out_hidden}, w.proj2_b);
    add("perceive.image_newline", {c.out_hidden}, w.newline);
    a.write();
}

/** Rounds every weight to BF16, the precision the device tower holds. */
TowerWeights rounded(TowerWeights w) {
    const auto round = [](std::vector<float>& v) {
        for (auto& x : v) x = ink::fitq2::bf16_to_f32(ink::fitq2::f32_to_bf16_rn(x));
    };
    for (auto* v : {&w.patch_w, &w.patch_b, &w.position, &w.merger_norm, &w.proj0_w, &w.proj0_b, &w.proj2_w, &w.proj2_b, &w.newline}) round(*v);
    for (auto& b : w.blocks) {
        for (auto* v : {&b.norm1_w, &b.norm1_b, &b.q_w, &b.q_b, &b.k_w, &b.k_b, &b.v_w, &b.v_b, &b.o_w, &b.o_b,
                        &b.norm2_w, &b.norm2_b, &b.fc1_w, &b.fc1_b, &b.fc2_w, &b.fc2_b}) round(*v);
    }
    return w;
}

/** Compares each stage with the host reference, which is itself pinned to upstream, on the same BF16 weights. */
void test_tower_matches_host_reference() {
    constexpr double kTol = 4e-3;
    const auto cfg = hy4_vision_test::tiny_config();
    const auto weights = rounded(hy4_vision_test::pattern_weights(cfg));
    const auto image = hy4_vision_test::image_of(cfg, 2, 3, hy4_vision_test::pattern(24u * 12u, 99));
    const size_t hidden = static_cast<size_t>(cfg.hidden);
    const size_t text_dim = static_cast<size_t>(cfg.out_hidden);
    hy4_fitq2_test::TinyArchive files("cuda_vision_tiny");
    write_tower(files, cfg, weights);
    ink::fitq2::Fitq2ModelArchive archive;
    archive.open(files.path());
    VisionTower tower;
    load_vision_tower(archive, cfg, 30, tower);
    std::vector<float> expected;
    const std::array<std::array<int, 2>, 3> grids{{{4, 6}, {5, 6}, {5, 5}}};
    for (const auto& [rows, cols] : grids) {
        const size_t n = static_cast<size_t>(rows * cols);
        auto grid = image;
        grid.vit_grid_h = rows;
        grid.vit_grid_w = cols;
        grid.patches_f32 = hy4_vision_test::pattern(n * 12u, 99);
        ink::hy4_vision::embed_patches(weights, cfg, grid, expected);
        Buf<float> patches(grid.patches_f32);
        Buf<float> x(n * hidden);
        launch_vision_embed(tower, patches.d, rows, cols, x.d, nullptr);
        check(relative_error(x.get(), expected) < 1e-5,
              "vision patch and position embedding " + std::to_string(rows) + "x" + std::to_string(cols));
    }
    Buf<float> y(hy4_vision_golden::embedded);
    launch_vision_block(tower, 0, 24, y.d, nullptr);
    expected = hy4_vision_golden::embedded;
    ink::hy4_vision::encoder_block(weights.blocks[0], cfg, 24, expected);
    check(relative_error(y.get(), expected) < 1e-4, "vision encoder block");
    Buf<float> z(hy4_vision_golden::embedded);
    Buf<__nv_bfloat16> merged(8u * text_dim);
    launch_vision_merge(tower, 4, 6, z.d, merged.d, nullptr);
    ink::hy4_vision::merge_patches(weights, cfg, 4, 6, hy4_vision_golden::embedded, expected);
    check(relative_error(to_f32(merged.get()), expected) < kTol, "vision projector and newline rows");
    Buf<__nv_bfloat16> encoded(8u * text_dim);
    launch_vision_encode(tower, image, encoded.d, nullptr);
    ink::hy4_vision::encode_image(weights, cfg, image, expected);
    check(relative_error(to_f32(encoded.get()), expected) < kTol, "vision tower output");
    bool rejected = false;
    try {
        launch_vision_encode(tower, hy4_vision_test::image_of(cfg, 3, 3, std::vector<float>(36u * 12u)), encoded.d, nullptr);
    } catch (const std::exception&) {
        rejected = true;
    }
    check(rejected, "vision tower rejects an image above its patch limit");
    free_vision_tower(tower);
    check(tower.patch_w == nullptr && tower.device_bytes == 0u, "vision tower released");
}

/** Checks one block at checkpoint width with a patch count that is not a power of two. */
void test_block_at_checkpoint_width() {
    const auto tiny = hy4_vision_test::tiny_config();
    const auto golden = reference_block(
        hy4_vision_test::pattern_weights(tiny).blocks[0], tiny, hy4_vision_golden::embedded);
    check(max_error(golden, hy4_vision_golden::block0) < 2e-5, "vision block reference matches upstream");

    constexpr int kPatches = 210;
    VisionConfig cfg;
    cfg.layers = 1;
    cfg.position_edge = 4;
    const size_t h = static_cast<size_t>(cfg.hidden);
    const size_t f = static_cast<size_t>(cfg.intermediate);
    const size_t m = static_cast<size_t>(cfg.merged_hidden());
    const size_t o = static_cast<size_t>(cfg.out_hidden);
    TowerWeights w;
    w.patch_w.assign(h * static_cast<size_t>(cfg.patch_dim()), 0.0f);
    w.patch_b.assign(h, 0.0f);
    w.position.assign(17u * h, 0.0f);
    w.merger_norm.assign(h, 1.0f);
    w.proj0_w.assign(m * h * 4u, 0.0f);
    w.proj0_b.assign(m, 0.0f);
    w.proj2_w.assign(o * m, 0.0f);
    w.proj2_b.assign(o, 0.0f);
    w.newline.assign(o, 0.0f);
    BlockWeights b;
    for (auto* norm : {&b.norm1_w, &b.norm2_w}) norm->assign(h, 1.25f);
    for (auto* bias : {&b.norm1_b, &b.norm2_b, &b.q_b, &b.k_b, &b.v_b, &b.o_b, &b.fc2_b}) *bias = rand_f32(h, 0.1f);
    for (auto* mat : {&b.q_w, &b.k_w}) *mat = rand_f32(h * h, 0.04f);
    for (auto* mat : {&b.v_w, &b.o_w}) *mat = rand_f32(h * h, 0.03f);
    b.fc1_w = rand_f32(f * h, 0.03f);
    b.fc1_b = rand_f32(f, 0.1f);
    b.fc2_w = rand_f32(h * f, 0.02f);
    w.blocks.push_back(b);
    const auto x = rand_f32(static_cast<size_t>(kPatches) * h, 1.0f);
    const auto expected = reference_block(w.blocks[0], cfg, x);
    check(relative_error(x, expected) > 0.1, "vision block changes its input");

    hy4_fitq2_test::TinyArchive files("cuda_vision_block");
    write_tower(files, cfg, w);
    ink::fitq2::Fitq2ModelArchive archive;
    archive.open(files.path());
    VisionTower tower;
    load_vision_tower(archive, cfg, kPatches, tower);
    Buf<float> dx(x);
    launch_vision_block(tower, 0, kPatches, dx.d, nullptr);
    check(relative_error(dx.get(), expected) < 5e-3, "vision block at checkpoint width");
    free_vision_tower(tower);
}

/** Checks the activation tightly enough to tell the exact GELU from the tanh approximation. */
void test_gelu_is_exact() {
    std::vector<float> x;
    for (int i = -640; i <= 640; ++i) x.push_back(static_cast<float>(i) / 80.0f);
    std::vector<float> expected;
    for (const float v : x) expected.push_back(static_cast<float>(exact_gelu(v)));
    Buf<float> dx(x);
    Buf<float> dy(x.size());
    launch_vision_gelu(dx.d, dy.d, static_cast<int>(x.size()), nullptr);
    check(max_error(dy.get(), expected) < 2e-6, "vision activation is the exact gelu");
}

/** Reads one FP32 tensor of a safetensors file. */
std::vector<float> read_f32(const SafetensorsFile& file, const std::string& name) {
    const auto& meta = file.info(name);
    if (meta.dtype != "F32") throw std::runtime_error("expected FP32 values in " + name);
    std::vector<float> v(meta.nbytes / sizeof(float));
    file.pread_nocache_slice(name, 0u, v.data(), meta.nbytes);
    return v;
}

/** Runs the checkpoint's vision tower on saved upstream images and compares every saved stage. */
void test_checkpoint_tower(const std::string& model_dir, const std::string& golden_dir) {
    ink::fitq2::Fitq2ModelArchive archive;
    archive.open(model_dir);
    const VisionConfig cfg;
    constexpr int kMaxPatches = 16384;
    VisionTower tower;
    load_vision_tower(archive, cfg, kMaxPatches, tower);
    printf("vision tower device bytes %zu\n", tower.device_bytes);
    int images = 0;
    for (const auto& entry : std::filesystem::directory_iterator(golden_dir)) {
        if (entry.path().extension() != ".safetensors") continue;
        ++images;
        const std::string tag = " " + entry.path().stem().string();
        SafetensorsFile golden;
        golden.open(entry.path().string());
        const auto stage = [&](const Buf<float>& x, const std::string& name, double limit) {
            const double err = relative_error(x.get(), read_f32(golden, name));
            char what[160];
            snprintf(what, sizeof(what), "checkpoint vision %s%s rel_err=%.2e", name.c_str(), tag.c_str(), err);
            check(err < limit, what);
        };
        std::vector<int64_t> grid(3);
        golden.pread_nocache_slice("grid_thw", 0u, grid.data(), 24u);
        const auto& shape = golden.info("rgb").shape;
        std::vector<uint8_t> rgb(golden.info("rgb").nbytes);
        golden.pread_nocache_slice("rgb", 0u, rgb.data(), rgb.size());
        const auto image = ink::hy4_vision::preprocess_rgb(
            rgb.data(), static_cast<int>(shape[1]), static_cast<int>(shape[0]), cfg);
        check(image.vit_grid_h == grid[1] && image.vit_grid_w == grid[2], "checkpoint vision grid" + tag);
        check(max_error(image.patches_f32, read_f32(golden, "pixel_values")) < 2.0 / 255.0 + 1e-6,
              "checkpoint vision pixels within one 8-bit level" + tag);
        const int patches = image.vit_grid_h * image.vit_grid_w;
        Buf<float> pixels(image.patches_f32);
        Buf<float> x(static_cast<size_t>(patches) * static_cast<size_t>(cfg.hidden));
        launch_vision_embed(tower, pixels.d, image.vit_grid_h, image.vit_grid_w, x.d, nullptr);
        stage(x, "embeddings", 1e-3);
        for (int layer = 0; layer < cfg.layers; ++layer) {
            launch_vision_block(tower, layer, patches, x.d, nullptr);
            if (layer == 0) stage(x, "block0", 1e-3);
            if (layer == 13) stage(x, "block13", 1e-2);
        }
        stage(x, "last_hidden", 2e-2);
        Buf<__nv_bfloat16> out(static_cast<size_t>(image.total_tokens) * static_cast<size_t>(cfg.out_hidden));
        cuda_ok(cudaDeviceSynchronize());
        const auto start = std::chrono::steady_clock::now();
        launch_vision_encode(tower, image, out.d, nullptr);
        cuda_ok(cudaDeviceSynchronize());
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        const double err = relative_error(to_f32(out.get()), read_f32(golden, "features"));
        char what[160];
        snprintf(what, sizeof(what), "checkpoint vision features%s rel_err=%.2e (%d patches, %.1f ms)", tag.c_str(), err, patches, ms);
        check(err < 2e-2, what);
    }
    check(images > 0, "saved upstream images found");
    free_vision_tower(tower);
}

/** Checks that image rows replace every residual stream and text rows keep their bits. */
void test_splice_image_rows() {
    constexpr size_t T = 7u;
    constexpr size_t kHc = 4u;
    constexpr size_t H = 3072u;
    const std::vector<int32_t> rows = {-1, 2, 3, -1, 0, 4, -1};
    const auto embeds = rand_bf16(5u * H, 1.0f);
    const auto before = rand_bf16(T * kHc * H, 1.0f);
    auto expected = before;
    for (size_t t = 0; t < T; ++t) {
        if (rows[t] < 0) continue;
        for (size_t c = 0; c < kHc; ++c) {
            std::copy_n(embeds.begin() + rows[t] * static_cast<std::ptrdiff_t>(H), H,
                        expected.begin() + static_cast<std::ptrdiff_t>((t * kHc + c) * H));
        }
    }
    Buf<int32_t> drows(rows);
    Buf<__nv_bfloat16> dembeds(embeds);
    Buf<__nv_bfloat16> res(before);
    launch_splice_image_rows(drows.d, dembeds.d, res.d, T, kHc, H, nullptr);
    check(same_bits(res.get(), expected), "image rows replace the token embedding in every stream");
}

/** Checks that placeholder rows get no Engram output and other rows match the existing gate. */
void test_engram_gate_skips_placeholders() {
    constexpr int T = 5;
    constexpr int kHeads = 16;
    constexpr int kHc = 4;
    constexpr int H = 3072;
    constexpr float kEps = 1e-5f;
    std::vector<int32_t> hashes(static_cast<size_t>(T) * kHeads, 17);
    for (const int t : {1, 2}) std::fill_n(hashes.begin() + t * kHeads, kHeads, -1);
    const auto before = rand_bf16(static_cast<size_t>(T) * kHc * H, 1.0f);
    Buf<__nv_bfloat16> proj(rand_bf16(static_cast<size_t>(T) * (kHc + 1) * H, 1.0f));
    Buf<__nv_bfloat16> bias(rand_bf16(static_cast<size_t>(kHc + 1) * H, 0.5f));
    Buf<__nv_bfloat16> key(rand_bf16(static_cast<size_t>(kHc) * H, 1.0f));
    Buf<__nv_bfloat16> query(rand_bf16(static_cast<size_t>(kHc) * H, 1.0f));
    Buf<__nv_bfloat16> gamma(rand_bf16(H, 1.0f));
    Buf<__nv_bfloat16> scales(rand_bf16(static_cast<size_t>(kHc) * H, 1.0f));
    Buf<int32_t> dhashes(hashes);
    Buf<__nv_bfloat16> plain(before);
    Buf<__nv_bfloat16> masked(before);
    launch_engram_gate_add(
        proj.d, EngramGateWeights{bias.d, key.d, query.d, gamma.d, scales.d}, dhashes.d, kHeads, masked.d, T, kHc, H,
        kEps, nullptr);
    hy4_engram_gate_add_kernel<<<T, 256>>>(
        proj.d, bias.d, key.d, query.d, gamma.d, scales.d, plain.d, T, kHc, H, kEps);
    auto expected = plain.get();
    check(!same_bits(expected, before), "engram gate changes text rows");
    for (const int t : {1, 2}) {
        const std::ptrdiff_t at = static_cast<std::ptrdiff_t>(t) * kHc * H;
        std::copy_n(before.begin() + at, kHc * H, expected.begin() + at);
    }
    check(relative_error(to_f32(masked.get()), to_f32(expected)) < 4e-3, "engram gate output outside placeholders");
    const auto got = masked.get();
    const std::ptrdiff_t from = static_cast<std::ptrdiff_t>(kHc) * H;
    check(std::memcmp(got.data() + from, before.data() + from, 2u * static_cast<size_t>(from) * sizeof(__nv_bfloat16)) == 0,
          "engram gate leaves placeholder rows unchanged");
}

constexpr int kRank = 512;
constexpr int kRope = 64;
constexpr int kStride = kRank + kRope;
constexpr int kNope = 192;
constexpr int kQk = kNope + kRope;
constexpr int kValue = 256;
constexpr float kNormEps = 1e-5f;

/** Rotates 64 interleaved values with pair `i` using axis `i % 3` for the first 30 pairs and time for the last 2. */
void reference_rope(const float* x, const int32_t* thw, float theta, float* y) {
    for (int i = 0; i < kRope / 2; ++i) {
        const double pos = thw[i < 30 ? i % 3 : 0];
        const double angle = pos * std::pow(static_cast<double>(theta), -2.0 * i / kRope);
        y[2 * i] = static_cast<float>(x[2 * i] * std::cos(angle) - x[2 * i + 1] * std::sin(angle));
        y[2 * i + 1] = static_cast<float>(x[2 * i + 1] * std::cos(angle) + x[2 * i] * std::sin(angle));
    }
}

/** Host reference of the normalized and rotated `[T, 576]` keys. */
std::vector<float> reference_keys(const std::vector<float>& kv_a, const std::vector<float>& norm, const std::vector<int32_t>& thw, float theta) {
    std::vector<float> y(kv_a.size());
    for (size_t t = 0; t < kv_a.size() / kStride; ++t) {
        const float* src = &kv_a[t * kStride];
        double sq = 0.0;
        for (int d = 0; d < kRank; ++d) sq += static_cast<double>(src[d]) * src[d];
        const double inv = 1.0 / std::sqrt(sq / kRank + kNormEps);
        for (int d = 0; d < kRank; ++d) y[t * kStride + static_cast<size_t>(d)] = static_cast<float>(src[d] * inv * norm[static_cast<size_t>(d)]);
        reference_rope(src + kRank, &thw[t * 3u], theta, &y[t * kStride + kRank]);
    }
    return y;
}

/** Text at 20, a 2 by 2 image with newlines at 21, and text resuming at 24, as token rows 40 to 47. */
const std::vector<int32_t> kImageThw = {
    20, 20, 20, 21, 21, 21, 21, 21, 22, 21, 21, 23, 21, 22, 21, 21, 22, 22, 21, 22, 23, 24, 24, 24};
constexpr int kRows = 8;
constexpr int kStart = 40;

/** Returns rows whose three axes all equal the token index. */
std::vector<int32_t> text_thw() {
    std::vector<int32_t> v;
    for (int t = 0; t < kRows; ++t) v.insert(v.end(), 3u, kStart + t);
    return v;
}

/** Checks 3-axis rotation of BF16 and FP8 target keys, which stay at their token index in the ring buffer. */
void test_mla_keys_use_three_axes(float theta, int kv_cap) {
    const size_t n = static_cast<size_t>(kv_cap) * kStride;
    const size_t scales = static_cast<size_t>(kv_cap) * 2u;
    const std::string tag = kv_cap < kStart + kRows ? " in a wrapped ring" : "";
    const auto kv_a = rand_bf16(static_cast<size_t>(kRows) * kStride, 1.0f);
    const auto norm = rand_bf16(kRank, 1.0f);
    Buf<__nv_bfloat16> da(kv_a), dn(norm), cache(n), old(n);
    Buf<uint8_t> cache8(n), old8(n);
    Buf<float> scale(scales), old_scale(scales);
    Buf<int32_t> thw(kImageThw), same(text_thw());
    Hy4RowMap rows;
    rows.start_pos = kStart;
    const auto keys = reference_keys(to_f32(kv_a), to_f32(norm), kImageThw, theta);
    std::vector<float> expected(n, 0.0f);
    std::vector<float> expected8(n, 0.0f);
    std::vector<bool> written(static_cast<size_t>(kv_cap), false);
    for (int t = 0; t < kRows; ++t) {
        const size_t at = static_cast<size_t>((kStart + t) % kv_cap);
        written[at] = true;
        const float* key = &keys[static_cast<size_t>(t) * kStride];
        std::copy_n(key, kStride, &expected[at * kStride]);
        for (const auto& [from, count] : {std::pair<int, int>{0, kRank}, std::pair<int, int>{kRank, kRope}}) {
            std::vector<uint8_t> codes(static_cast<size_t>(count));
            float s = 0.0f;
            ink::hy4_flash_ref::fp8_e4m3_quantize_token(key + from, count, codes.data(), s);
            ink::hy4_flash_ref::fp8_e4m3_dequantize_token(codes.data(), s, count, &expected8[at * kStride + static_cast<size_t>(from)]);
        }
    }
    launch_mla_kv_rope(da.d, dn.d, cache.d, nullptr, kRows, rows, kv_cap, Hy4RopeRows{thw.d}, theta, kNormEps, nullptr);
    launch_mla_kv_rope_fp8(
        da.d, dn.d, cache8.d, nullptr, scale.d, nullptr, kRows, rows, kv_cap, Hy4RopeRows{thw.d}, theta, kNormEps, nullptr);
    const auto got = to_f32(cache.get());
    const auto codes = cache8.get();
    const auto got_scale = scale.get();
    std::vector<float> got8(n);
    bool untouched = true;
    for (size_t at = 0; at < static_cast<size_t>(kv_cap); ++at) {
        for (int d = 0; d < kStride; ++d) {
            const size_t i = at * kStride + static_cast<size_t>(d);
            got8[i] = ink::hy4_flash_ref::fp8_e4m3fn_to_f32(codes[i]) * got_scale[at * 2u + (d < kRank ? 0u : 1u)];
            if (!written[at]) untouched = untouched && got[i] == 0.0f && codes[i] == 0u;
        }
    }
    check(relative_error(got, expected) < 4e-3, "target keys rotate by three axes" + tag);
    check(relative_error(got8, expected8) < 1e-2, "fp8 target keys rotate by three axes" + tag);
    check(untouched, "target keys stay at their token index" + tag);

    hy4_mla_prep_kv_rope_kernel<<<kRows, 256>>>(da.d, dn.d, old.d, nullptr, kRows, rows, kv_cap, kRank, kRope, theta, kNormEps, true);
    hy4_mla_prep_kv_rope_fp8_kernel<<<kRows, 256>>>(da.d, dn.d, old8.d, nullptr, old_scale.d, nullptr, kRows, rows, kv_cap, kRank, kRope, theta, kNormEps, true);
    for (const int32_t* axes : {static_cast<const int32_t*>(nullptr), static_cast<const int32_t*>(same.d)}) {
        Buf<__nv_bfloat16> a(n);
        Buf<uint8_t> b(n);
        Buf<float> c(scales);
        launch_mla_kv_rope(da.d, dn.d, a.d, nullptr, kRows, rows, kv_cap, Hy4RopeRows{axes}, theta, kNormEps, nullptr);
        launch_mla_kv_rope_fp8(da.d, dn.d, b.d, nullptr, c.d, nullptr, kRows, rows, kv_cap, Hy4RopeRows{axes}, theta, kNormEps, nullptr);
        check(same_bits(a.get(), old.get()) && b.get() == old8.get() && c.get() == old_scale.get(),
              (axes == nullptr ? "text-only target keys are unchanged" : "equal axes give the text-only target keys") + tag);
    }
}

/** Checks 3-axis rotation of the queries in the prefill and decode paths. */
void test_mla_queries_use_three_axes(float theta) {
    constexpr int kHeads = 3;
    const auto q_b = rand_bf16(static_cast<size_t>(kRows) * kHeads * kQk, 1.0f);
    const auto kv_b = rand_bf16(static_cast<size_t>(kHeads) * (kNope + kValue) * kRank, 0.05f);
    const auto qf = to_f32(q_b);
    std::vector<float> expected(static_cast<size_t>(kRows) * kHeads * kRope);
    for (size_t i = 0; i < static_cast<size_t>(kRows) * kHeads; ++i) {
        reference_rope(&qf[i * kQk + kNope], &kImageThw[i / kHeads * 3u], theta, &expected[i * kRope]);
    }
    const auto split = [](const std::vector<__nv_bfloat16>& q_mla, bool rotary) {
        std::vector<__nv_bfloat16> v;
        for (size_t at = 0; at < q_mla.size(); at += kStride) {
            const auto row = q_mla.begin() + static_cast<std::ptrdiff_t>(at);
            v.insert(v.end(), row + (rotary ? kRank : 0), row + (rotary ? kStride : kRank));
        }
        return v;
    };
    const size_t n = static_cast<size_t>(kRows) * kHeads * kStride;
    Buf<__nv_bfloat16> dq(q_b), dk(kv_b), prefill(n), decode(n), old_prefill(n), old_decode(n);
    Buf<int32_t> thw(kImageThw), same(text_thw());
    Hy4RowMap rows;
    rows.start_pos = kStart;
    launch_mla_q_rope(dq.d, prefill.d, kRows, kHeads, rows, Hy4RopeRows{thw.d}, theta, nullptr);
    check(relative_error(to_f32(split(prefill.get(), true)), expected) < 4e-3, "prefill queries rotate by three axes");
    launch_mla_absorb_q_rope(dq.d, dk.d, decode.d, kRows, kHeads, rows, Hy4RopeRows{thw.d}, theta, nullptr);
    check(relative_error(to_f32(split(decode.get(), true)), expected) < 4e-3, "decode queries rotate by three axes");

    hy4_mla_q_rope_write_kernel<<<dim3(kHeads, kRows), 32>>>(
        dq.d, old_prefill.d, kRows, kHeads, rows, kNope, kRope, kRank, theta, true);
    hy4_mla_absorb_q_rope_t1_kernel<<<dim3(2, kRows, kHeads), 128>>>(
        dq.d, dk.d, old_decode.d, kHeads, rows, kNope, kRope, kValue, kRank, theta, true);
    check(same_bits(split(decode.get(), false), split(old_decode.get(), false)), "absorbed query latents do not depend on position");
    for (const int32_t* axes : {static_cast<const int32_t*>(nullptr), static_cast<const int32_t*>(same.d)}) {
        Buf<__nv_bfloat16> a(n), b(n);
        launch_mla_q_rope(dq.d, a.d, kRows, kHeads, rows, Hy4RopeRows{axes}, theta, nullptr);
        launch_mla_absorb_q_rope(dq.d, dk.d, b.d, kRows, kHeads, rows, Hy4RopeRows{axes}, theta, nullptr);
        check(same_bits(a.get(), old_prefill.get()) && same_bits(b.get(), old_decode.get()),
              axes == nullptr ? "text-only queries are unchanged" : "equal axes give the text-only queries");
    }
}

/** Checks that DFly2.1 draft keys after an image use the shifted rotary position. */
void test_dfly_keys_use_three_axes(float theta) {
    const auto kv_a = rand_bf16(static_cast<size_t>(kRows) * kStride, 1.0f);
    const auto norm = rand_bf16(kRank, 1.0f);
    const size_t n = static_cast<size_t>(kRows) * kStride;
    std::vector<int32_t> shifted = text_thw();
    for (auto& p : shifted) p -= 3;
    Buf<__nv_bfloat16> da(kv_a), dn(norm), moved(n), text(n), old(n);
    Buf<int32_t> thw(shifted);
    launch_dfly_kv_rope(da.d, dn.d, moved.d, kRows, kStart, Hy4RopeRows{thw.d}, theta, kNormEps, nullptr);
    check(relative_error(to_f32(moved.get()), reference_keys(to_f32(kv_a), to_f32(norm), shifted, theta)) < 4e-3,
          "draft keys use the rotary position after an image");
    launch_dfly_kv_rope(da.d, dn.d, text.d, kRows, kStart, Hy4RopeRows{}, theta, kNormEps, nullptr);
    hy4_dfly_prep_kv_rope_local_kernel<<<kRows, 256>>>(
        da.d, dn.d, old.d, kRows, kStart, nullptr, kRank, kRope, theta, kNormEps, true);
    check(same_bits(text.get(), old.get()), "text-only draft keys are unchanged");
}

}

int main() {
    run("vision_tower_matches_host_reference", test_tower_matches_host_reference);
    run("vision_block_at_checkpoint_width", test_block_at_checkpoint_width);
    run("vision_gelu_is_exact", test_gelu_is_exact);
    run("splice_image_rows", test_splice_image_rows);
    run("engram_gate_skips_placeholders", test_engram_gate_skips_placeholders);
    for (const float theta : {10000.0f, 10000000.0f}) {
        for (const int kv_cap : {64, 43}) {
            run("mla_keys_use_three_axes", [theta, kv_cap] { test_mla_keys_use_three_axes(theta, kv_cap); });
        }
        run("mla_queries_use_three_axes", [theta] { test_mla_queries_use_three_axes(theta); });
    }
    run("dfly_keys_use_three_axes", [] { test_dfly_keys_use_three_axes(10000000.0f); });
    const char* model_dir = std::getenv("HY4_TEST_MODEL_DIR");
    const char* golden_dir = std::getenv("HY4_TEST_VISION_GOLDEN_DIR");
    if (model_dir != nullptr && golden_dir != nullptr) {
        run("checkpoint_tower", [=] { test_checkpoint_tower(model_dir, golden_dir); });
    }
    printf("Hy4.1-flash vision CUDA tests: %s (%d failed)\n", g_failed == 0 ? "OK" : "FAILED", g_failed);
    return g_failed == 0 ? 0 : 1;
}
