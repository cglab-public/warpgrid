#include "hy4_vision_fixture.hpp"
#include "hy4_vision_golden.hpp"
#include "test_hy4_flash_rocm_common.hpp"
#include <memory>

namespace {

using namespace hy4_rocm_test;
using namespace ink::hy4_rocm;
using ink::hy4_vision::BlockWeights;
using ink::hy4_vision::VisionConfig;
namespace golden = hy4_vision_golden;

constexpr float kTol = 0.01f;

/** Device copy of one block, with `rounded` holding the FP32 values of its BF16 weights. */
struct DeviceBlock {
    std::vector<std::unique_ptr<In>> store;
    BlockWeights rounded;
    Hy4VitBlock view{};
    explicit DeviceBlock(const BlockWeights& w) {
        const auto put = [&](const std::vector<float>& src, std::vector<float>& dst, const Bf16*& ptr) {
            store.push_back(std::make_unique<In>(src));
            dst = store.back()->h;
            ptr = store.back()->d.d;
        };
        put(w.norm1_w, rounded.norm1_w, view.norm1_w);
        put(w.norm1_b, rounded.norm1_b, view.norm1_b);
        put(w.q_w, rounded.q_w, view.q_w);
        put(w.q_b, rounded.q_b, view.q_b);
        put(w.k_w, rounded.k_w, view.k_w);
        put(w.k_b, rounded.k_b, view.k_b);
        put(w.v_w, rounded.v_w, view.v_w);
        put(w.v_b, rounded.v_b, view.v_b);
        put(w.o_w, rounded.o_w, view.o_w);
        put(w.o_b, rounded.o_b, view.o_b);
        put(w.norm2_w, rounded.norm2_w, view.norm2_w);
        put(w.norm2_b, rounded.norm2_b, view.norm2_b);
        put(w.fc1_w, rounded.fc1_w, view.fc1_w);
        put(w.fc1_b, rounded.fc1_b, view.fc1_b);
        put(w.fc2_w, rounded.fc2_w, view.fc2_w);
        put(w.fc2_b, rounded.fc2_b, view.fc2_b);
    }
};

double gelu(double x, bool tanh_form) {
    if (tanh_form) return 0.5 * x * (1.0 + std::tanh(std::sqrt(2.0 / M_PI) * (x + 0.044715 * x * x * x)));
    return 0.5 * x * (1.0 + std::erf(x / std::sqrt(2.0)));
}

/** Computes `x W^T + b` for `[n, in]` rows. */
std::vector<double> linear(const std::vector<double>& x, const std::vector<float>& w, const std::vector<float>& b, size_t in) {
    const size_t out = b.size();
    const size_t n = x.size() / in;
    std::vector<double> y(n * out);
    for (size_t r = 0; r < n; ++r) {
        for (size_t o = 0; o < out; ++o) {
            double acc = b[o];
            for (size_t i = 0; i < in; ++i) acc += x[r * in + i] * w[o * in + i];
            y[r * out + o] = acc;
        }
    }
    return y;
}

std::vector<double> layer_norm(const std::vector<double>& x, const std::vector<float>& w, const std::vector<float>& b, double eps) {
    const size_t H = w.size();
    std::vector<double> y(x.size());
    for (size_t r = 0; r < x.size() / H; ++r) {
        double mean = 0.0;
        double var = 0.0;
        for (size_t d = 0; d < H; ++d) mean += x[r * H + d] / static_cast<double>(H);
        for (size_t d = 0; d < H; ++d) var += (x[r * H + d] - mean) * (x[r * H + d] - mean) / static_cast<double>(H);
        for (size_t d = 0; d < H; ++d) y[r * H + d] = (x[r * H + d] - mean) / std::sqrt(var + eps) * w[d] + b[d];
    }
    return y;
}

/** Double-precision encoder block, checked against the upstream golden values before it is used as a reference. */
std::vector<float> block_ref(const BlockWeights& w, const std::vector<float>& x0, int heads, double eps, bool tanh_form = false) {
    const size_t H = w.norm1_w.size();
    const size_t N = x0.size() / H;
    const size_t hd = H / static_cast<size_t>(heads);
    std::vector<double> x(x0.begin(), x0.end());
    const auto n1 = layer_norm(x, w.norm1_w, w.norm1_b, eps);
    const auto q = linear(n1, w.q_w, w.q_b, H);
    const auto k = linear(n1, w.k_w, w.k_b, H);
    const auto v = linear(n1, w.v_w, w.v_b, H);
    std::vector<double> mix(N * H, 0.0), p(N);
    for (size_t h = 0; h < static_cast<size_t>(heads); ++h) {
        for (size_t i = 0; i < N; ++i) {
            double peak = -1e300;
            for (size_t j = 0; j < N; ++j) {
                double dot = 0.0;
                for (size_t d = 0; d < hd; ++d) dot += q[i * H + h * hd + d] * k[j * H + h * hd + d];
                p[j] = dot / std::sqrt(static_cast<double>(hd));
                peak = std::max(peak, p[j]);
            }
            double sum = 0.0;
            for (double& e : p) sum += (e = std::exp(e - peak));
            for (size_t j = 0; j < N; ++j) {
                for (size_t d = 0; d < hd; ++d) mix[i * H + h * hd + d] += p[j] / sum * v[j * H + h * hd + d];
            }
        }
    }
    const auto o = linear(mix, w.o_w, w.o_b, H);
    for (size_t i = 0; i < x.size(); ++i) x[i] += o[i];
    auto f = linear(layer_norm(x, w.norm2_w, w.norm2_b, eps), w.fc1_w, w.fc1_b, H);
    for (double& e : f) e = gelu(e, tanh_form);
    const auto m = linear(f, w.fc2_w, w.fc2_b, w.fc1_b.size());
    std::vector<float> out(x.size());
    for (size_t i = 0; i < x.size(); ++i) out[i] = static_cast<float>(x[i] + m[i]);
    return out;
}

/** Samples both axes of the position grid, whatever their size, with the scale `(size + 0.1) / edge`. */
std::vector<float> positions_ref(const std::vector<float>& position, int edge, int rows, int cols, int H) {
    struct Tap {
        int lo, hi;
        double w;
    };
    const auto tap = [&](int i, int size) {
        const double at = (i + 0.5) * edge / (size + 0.1) - 0.5;
        const int lo = static_cast<int>(std::floor(at));
        return Tap{std::clamp(lo, 0, edge - 1), std::clamp(lo + 1, 0, edge - 1), at - lo};
    };
    std::vector<float> out;
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            const Tap y = tap(r, rows);
            const Tap x = tap(c, cols);
            for (int d = 0; d < H; ++d) {
                const auto at = [&](int gy, int gx) {
                    return static_cast<double>(position[(static_cast<size_t>(gy) * edge + gx + 1) * H + d]);
                };
                out.push_back(static_cast<float>(
                    (1.0 - y.w) * ((1.0 - x.w) * at(y.lo, x.lo) + x.w * at(y.lo, x.hi)) +
                    y.w * ((1.0 - x.w) * at(y.hi, x.lo) + x.w * at(y.hi, x.hi))));
            }
        }
    }
    return out;
}

void test_tiny_tower_against_upstream() {
    const VisionConfig c = hy4_vision_test::tiny_config();
    const auto w = hy4_vision_test::pattern_weights(c);
    const auto patches = hy4_vision_test::pattern(24u * 12u, 99);
    const int N = 24;
    In pos(w.position), pw(w.patch_w), pb(w.patch_b);
    Buf<float> grid(static_cast<size_t>(N) * c.hidden), d_patches(patches), x(static_cast<size_t>(N) * c.hidden);
    launch_hy4_vit_positions(pos.d.d, grid.d, c.position_edge, 4, 6, c.hidden, nullptr);
    check("hy4_vit_positions_match_upstream", near_ref("positions", grid.get(), golden::positions, kTol));
    const int edge = c.position_edge;
    Buf<float> full(static_cast<size_t>(edge) * edge * c.hidden);
    launch_hy4_vit_positions(pos.d.d, full.d, edge, edge, edge, c.hidden, nullptr);
    check("hy4_vit_positions_copy_the_full_grid", full.get() == std::vector<float>(pos.h.begin() + c.hidden, pos.h.end()));
    bool sampled = near_ref("position reference", positions_ref(w.position, edge, 4, 6, c.hidden), golden::positions, 1e-5f);
    for (const auto& [rows, cols] : {std::pair<int, int>{edge, 3}, std::pair<int, int>{7, edge}}) {
        Buf<float> g(static_cast<size_t>(rows) * cols * c.hidden);
        launch_hy4_vit_positions(pos.d.d, g.d, edge, rows, cols, c.hidden, nullptr);
        sampled = near_ref("one full axis", g.get(), positions_ref(pos.h, edge, rows, cols, c.hidden), 1e-4f) && sampled;
    }
    check("hy4_vit_positions_sample_an_axis_equal_to_the_edge", sampled);
    Buf<float> d_golden_pos(golden::positions);
    launch_hy4_vit_embed(d_patches.d, pw.d.d, pb.d.d, d_golden_pos.d, x.d, N, c.patch_dim(), c.hidden, nullptr);
    check("hy4_vit_patch_embed_matches_upstream", near_ref("embedded", x.get(), golden::embedded, kTol));

    std::vector<std::unique_ptr<DeviceBlock>> blocks;
    for (const auto& b : w.blocks) blocks.push_back(std::make_unique<DeviceBlock>(b));
    Buf<float> scratch(hy4_vit_scratch_floats(N, c.hidden, c.heads, c.intermediate, 7) + static_cast<size_t>(N) * c.merged_hidden());
    Buf<float> bx(golden::embedded);
    launch_hy4_vit_block(blocks[0]->view, bx.d, scratch.d, N, c.hidden, c.heads, c.intermediate, 7, c.norm_eps, nullptr);
    const bool ref_ok = near_ref("block reference", block_ref(w.blocks[0], golden::embedded, c.heads, c.norm_eps), golden::block0, 2e-5f);
    const bool block_ok = near_ref("block0", bx.get(), golden::block0, 0.02f);
    check("hy4_vit_block_matches_upstream", ref_ok && block_ok);
    const auto exact = block_ref(blocks[0]->rounded, golden::embedded, c.heads, c.norm_eps);
    const auto approx = block_ref(blocks[0]->rounded, golden::embedded, c.heads, c.norm_eps, true);
    const auto got = bx.get();
    float err = 0.0f;
    float gap = 0.0f;
    for (size_t i = 0; i < exact.size(); ++i) {
        err = std::max(err, std::fabs(got[i] - exact[i]));
        gap = std::max(gap, std::fabs(approx[i] - exact[i]));
    }
    printf("  gelu: max_err=%g, distance between the two forms=%g\n", err, gap);
    check("hy4_vit_block_uses_exact_gelu", gap > 1e-3f && err < 0.25f * gap);

    In mn(w.merger_norm), p0(w.proj0_w), b0(w.proj0_b), p2(w.proj2_w), b2(w.proj2_b), nl(w.newline);
    Buf<float> ex(golden::embedded);
    Buf<Bf16> out(golden::merged_embedded.size());
    launch_hy4_vit_merge(
        ex.d, mn.d.d, p0.d.d, b0.d.d, p2.d.d, b2.d.d, nl.d.d, scratch.d, out.d, 4, 6, c.hidden, c.out_hidden, c.norm_eps, nullptr);
    check("hy4_vit_merge_with_newlines_matches_upstream", near_ref("merge", out, golden::merged_embedded, 0.02f));

    launch_hy4_vit_positions(pos.d.d, grid.d, c.position_edge, 4, 6, c.hidden, nullptr);
    launch_hy4_vit_embed(d_patches.d, pw.d.d, pb.d.d, grid.d, x.d, N, c.patch_dim(), c.hidden, nullptr);
    for (const auto& b : blocks) {
        launch_hy4_vit_block(b->view, x.d, scratch.d, N, c.hidden, c.heads, c.intermediate, 7, c.norm_eps, nullptr);
    }
    Buf<Bf16> enc(golden::encoded.size());
    launch_hy4_vit_merge(
        x.d, mn.d.d, p0.d.d, b0.d.d, p2.d.d, b2.d.d, nl.d.d, scratch.d, enc.d, 4, 6, c.hidden, c.out_hidden, c.norm_eps, nullptr);
    check("hy4_vit_full_tower_matches_upstream", near_ref("encoded", enc, golden::encoded, 0.03f));
}

void test_real_width_block() {
    const VisionConfig c;
    const size_t H = static_cast<size_t>(c.hidden);
    const size_t F = static_cast<size_t>(c.intermediate);
    const int N = 300;
    const int tile = 128;
    BlockWeights w;
    w.norm1_w = normal(H, 0.2f, 1.0f);
    w.norm1_b = normal(H, 0.1f);
    w.q_w = normal(H * H, 0.03f);
    w.q_b = normal(H, 0.1f);
    w.k_w = normal(H * H, 0.03f);
    w.k_b = normal(H, 0.1f);
    w.v_w = normal(H * H, 0.03f);
    w.v_b = normal(H, 0.1f);
    w.o_w = normal(H * H, 0.03f);
    w.o_b = normal(H, 0.1f);
    w.norm2_w = normal(H, 0.2f, 1.0f);
    w.norm2_b = normal(H, 0.1f);
    w.fc1_w = normal(F * H, 0.03f);
    w.fc1_b = normal(F, 0.1f);
    w.fc2_w = normal(H * F, 0.015f);
    w.fc2_b = normal(H, 0.1f);
    const DeviceBlock d(w);
    const auto x0 = normal(static_cast<size_t>(N) * H, 1.0f);
    const auto r = block_ref(d.rounded, x0, c.heads, c.norm_eps);
    Buf<float> x(x0), scratch(hy4_vit_scratch_floats(N, c.hidden, c.heads, c.intermediate, tile));
    launch_hy4_vit_block(d.view, x.d, scratch.d, N, c.hidden, c.heads, c.intermediate, tile, c.norm_eps, nullptr);
    check("hy4_vit_block_real_width_across_attention_tiles", near_ref("real block", x.get(), r, 0.01f));
}

void test_splice() {
    const int T = 5, H = 3072;
    In h(normal(static_cast<size_t>(T) * H, 1.0f)), emb(normal(static_cast<size_t>(4) * H, 1.0f));
    const std::vector<int32_t> rows = {-1, 2, 3, -1, 0};
    Buf<int32_t> d_rows(rows);
    std::vector<float> r = h.h;
    for (int t = 0; t < T; ++t) {
        if (rows[static_cast<size_t>(t)] < 0) continue;
        std::copy_n(emb.h.data() + static_cast<size_t>(rows[static_cast<size_t>(t)]) * H, H, r.data() + static_cast<size_t>(t) * H);
    }
    launch_hy4_image_splice(h.d.d, d_rows.d, emb.d.d, T, H, nullptr);
    check("hy4_image_splice_replaces_only_placeholders", In::widen(h.d.get()) == r);
}

}

int main() {
    if (hy4_rocm_test::skip_device("Hy4Flash ROCm vision")) return 0;
    test_tiny_tower_against_upstream();
    test_real_width_block();
    test_splice();
    return hy4_rocm_test::summary("Hy4Flash ROCm vision");
}
