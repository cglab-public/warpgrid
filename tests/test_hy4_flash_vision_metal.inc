#include "hy4_vision_fixture.hpp"
#include "hy4_vision_golden.hpp"
#include "models/hy4_flash/vision.hpp"

namespace hy4_metal_test {

struct VitEmbedParams { uint32_t rows; uint32_t cols; uint32_t patch_dim; uint32_t H; uint32_t edge; };
struct VitNormParams { uint32_t n; uint32_t H; float eps; };
struct VitLinearParams { uint32_t n; uint32_t in; uint32_t out; };
struct VitAttnParams { uint32_t n; uint32_t heads; uint32_t head_dim; uint32_t first_query; };
struct VitSizeParams { uint32_t n; };
struct VitGatherParams { uint32_t rows; uint32_t cols; uint32_t H; uint32_t merge; float eps; };
struct VitRowsParams { uint32_t rows; uint32_t cols; uint32_t H; };
struct SpliceParams { uint32_t T; uint32_t hc; uint32_t H; };

static constexpr double kVitTol = 1e-4;

/** Largest absolute difference between two vectors, or infinity when their sizes differ. */
static double max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return std::numeric_limits<double>::infinity();
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
    return m;
}

/** Returns `x * Phi(x)`, the GELU without the tanh approximation. */
static double exact_gelu(double x) { return 0.5 * x * std::erfc(-x / std::sqrt(2.0)); }

/** Multiplies `[n, in]` by an `[out, in]` matrix and adds `b`. */
static std::vector<float> linear_ref(const std::vector<float>& x, const std::vector<float>& w, const std::vector<float>& b) {
    const size_t out = b.size(), in = w.size() / out, n = x.size() / in;
    std::vector<float> y(n * out);
    for (size_t i = 0; i < n; ++i) {
        for (size_t o = 0; o < out; ++o) {
            double acc = b[o];
            for (size_t k = 0; k < in; ++k) acc += static_cast<double>(w[o * in + k]) * static_cast<double>(x[i * in + k]);
            y[i * out + o] = static_cast<float>(acc);
        }
    }
    return y;
}

/** Applies LayerNorm with weight and bias to each row. */
static std::vector<float> layernorm_ref(const std::vector<float>& x, const std::vector<float>& w, const std::vector<float>& b, float eps) {
    const size_t H = w.size();
    std::vector<float> y(x.size());
    for (size_t r = 0; r < x.size(); r += H) {
        double mean = 0.0, var = 0.0;
        for (size_t d = 0; d < H; ++d) mean += x[r + d];
        mean /= static_cast<double>(H);
        for (size_t d = 0; d < H; ++d) var += (x[r + d] - mean) * (x[r + d] - mean);
        const double inv = 1.0 / std::sqrt(var / static_cast<double>(H) + eps);
        for (size_t d = 0; d < H; ++d) y[r + d] = static_cast<float>((x[r + d] - mean) * inv * w[d] + b[d]);
    }
    return y;
}

/** Computes softmax attention of every row over all rows, without masks or rotary positions. */
static std::vector<float> attention_ref(
    const std::vector<float>& q, const std::vector<float>& k, const std::vector<float>& v, int heads, int head_dim) {
    const size_t H = static_cast<size_t>(heads) * static_cast<size_t>(head_dim), D = static_cast<size_t>(head_dim), n = q.size() / H;
    std::vector<float> out(q.size());
    std::vector<double> score(n);
    for (size_t i = 0; i < n; ++i) {
        for (size_t o = 0; o < H; o += D) {
            double top = -std::numeric_limits<double>::infinity(), sum = 0.0;
            for (size_t j = 0; j < n; ++j) {
                double dot = 0.0;
                for (size_t d = 0; d < D; ++d) dot += static_cast<double>(q[i * H + o + d]) * static_cast<double>(k[j * H + o + d]);
                score[j] = dot / std::sqrt(static_cast<double>(D));
                top = std::max(top, score[j]);
            }
            for (double& s : score) sum += (s = std::exp(s - top));
            for (size_t d = 0; d < D; ++d) {
                double acc = 0.0;
                for (size_t j = 0; j < n; ++j) acc += score[j] * static_cast<double>(v[j * H + o + d]);
                out[i * H + o + d] = static_cast<float>(acc / sum);
            }
        }
    }
    return out;
}

/** Projects patches and adds positions sampled at `(i + 0.5) * edge / (size + 0.1) - 0.5` on both axes. */
static std::vector<float> embed_ref(
    const ink::hy4_vision::TowerWeights& w, const std::vector<float>& patches, int rows, int cols, int edge) {
    const size_t H = w.patch_b.size();
    std::vector<float> x = linear_ref(patches, w.patch_w, w.patch_b);
    const auto sample = [&](int i, int size, int& lo, int& hi) {
        if (rows == edge && cols == edge) {
            lo = hi = i;
            return 0.0;
        }
        const double at = std::clamp((i + 0.5) * edge / (size + 0.1) - 0.5, 0.0, static_cast<double>(edge - 1));
        lo = static_cast<int>(at);
        hi = std::min(lo + 1, edge - 1);
        return at - lo;
    };
    const auto cell = [&](int r, int c, size_t d) {
        return static_cast<double>(w.position[(static_cast<size_t>(r) * static_cast<size_t>(edge) + static_cast<size_t>(c) + 1u) * H + d]);
    };
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int r0 = 0, r1 = 0, c0 = 0, c1 = 0;
            const double fr = sample(r, rows, r0, r1), fc = sample(c, cols, c0, c1);
            float* out = x.data() + (static_cast<size_t>(r) * static_cast<size_t>(cols) + static_cast<size_t>(c)) * H;
            for (size_t d = 0; d < H; ++d) {
                out[d] += static_cast<float>((1.0 - fr) * ((1.0 - fc) * cell(r0, c0, d) + fc * cell(r0, c1, d)) +
                                             fr * ((1.0 - fc) * cell(r1, c0, d) + fc * cell(r1, c1, d)));
            }
        }
    }
    return x;
}

/** Applies one pre-norm encoder block. */
static std::vector<float> block_ref(const ink::hy4_vision::BlockWeights& b, std::vector<float> x, int heads, int head_dim, float eps) {
    const std::vector<float> a = layernorm_ref(x, b.norm1_w, b.norm1_b, eps);
    const std::vector<float> o = linear_ref(
        attention_ref(linear_ref(a, b.q_w, b.q_b), linear_ref(a, b.k_w, b.k_b), linear_ref(a, b.v_w, b.v_b), heads, head_dim), b.o_w, b.o_b);
    for (size_t i = 0; i < x.size(); ++i) x[i] += o[i];
    std::vector<float> f = linear_ref(layernorm_ref(x, b.norm2_w, b.norm2_b, eps), b.fc1_w, b.fc1_b);
    for (float& v : f) v = static_cast<float>(exact_gelu(v));
    f = linear_ref(f, b.fc2_w, b.fc2_b);
    for (size_t i = 0; i < x.size(); ++i) x[i] += f[i];
    return x;
}

/** RMSNorms every patch and lays each `merge x merge` cell out as `[H, merge, merge]`, the input order of the projector. */
static std::vector<float> gather_ref(const std::vector<float>& x, const std::vector<float>& norm, int rows, int cols, int merge, float eps) {
    const size_t H = norm.size(), M = static_cast<size_t>(merge);
    std::vector<float> normed(x.size()), out(x.size());
    for (size_t r = 0; r < x.size(); r += H) dref::rmsnorm_f32(x.data() + r, norm.data(), normed.data() + r, static_cast<int>(H), eps);
    for (size_t r = 0; r < static_cast<size_t>(rows); ++r) {
        for (size_t c = 0; c < static_cast<size_t>(cols); ++c) {
            float* cell = out.data() + (r / M * (static_cast<size_t>(cols) / M) + c / M) * H * M * M;
            const float* in = normed.data() + (r * static_cast<size_t>(cols) + c) * H;
            for (size_t d = 0; d < H; ++d) cell[(d * M + r % M) * M + c % M] = in[d];
        }
    }
    return out;
}

/** Merges and projects patches, ending every row of merged cells with the newline embedding. */
static std::vector<float> merge_ref(
    const ink::hy4_vision::TowerWeights& w, const std::vector<float>& x, int rows, int cols, int merge, float eps) {
    std::vector<float> f = linear_ref(gather_ref(x, w.merger_norm, rows, cols, merge, eps), w.proj0_w, w.proj0_b);
    for (float& v : f) v = static_cast<float>(exact_gelu(v));
    f = linear_ref(f, w.proj2_w, w.proj2_b);
    std::vector<float> out;
    const std::ptrdiff_t row = static_cast<std::ptrdiff_t>(cols / merge) * static_cast<std::ptrdiff_t>(w.newline.size());
    for (int r = 0; r < rows / merge; ++r) {
        out.insert(out.end(), f.begin() + r * row, f.begin() + (r + 1) * row);
        out.insert(out.end(), w.newline.begin(), w.newline.end());
    }
    return out;
}

/** Uploads `v` as BF16 and replaces it with the values the device sees. */
static id<MTLBuffer> bf16_weight(std::vector<float>& v) {
    std::vector<uint16_t> bits(v.size());
    for (size_t i = 0; i < v.size(); ++i) {
        bits[i] = f32_to_bf16(v[i]);
        v[i] = bf16_to_f32(bits[i]);
    }
    return to_buffer(bits);
}

static id<MTLBuffer> f32_buffer(size_t n) { return g_ctx.buf(n * sizeof(float)); }

/** Kernels of the vision tower and projector. Hidden states are FP32 and weights are BF16. */
struct VitKernels {
    id<MTLComputePipelineState> embed = g_ctx.pso("hy4_vit_embed_f32");
    id<MTLComputePipelineState> norm = g_ctx.pso("hy4_vit_layernorm_f32");
    id<MTLComputePipelineState> linear = g_ctx.pso("hy4_vit_linear_f32");
    id<MTLComputePipelineState> attn = g_ctx.pso("hy4_vit_attn_f32");
    id<MTLComputePipelineState> gelu = g_ctx.pso("hy4_vit_gelu_f32");
    id<MTLComputePipelineState> add = g_ctx.pso("hy4_vit_add_f32");
    id<MTLComputePipelineState> gather = g_ctx.pso("hy4_vit_merge_gather_f32");
    id<MTLComputePipelineState> rows = g_ctx.pso("hy4_vit_write_rows_bf16");
    bool ready() const { return embed && norm && linear && attn && gelu && add && gather && rows; }
};

/** Encodes a linear layer, one threadgroup per tile of 8 rows by 32 outputs. */
static void encode_linear(
    id<MTLComputeCommandEncoder> enc, const VitKernels& k, id<MTLBuffer> x, id<MTLBuffer> w, id<MTLBuffer> b, id<MTLBuffer> y,
    size_t n, size_t in, size_t out) {
    encode(enc, k.linear, {x, w, b, y}, VitLinearParams{static_cast<uint32_t>(n), static_cast<uint32_t>(in), static_cast<uint32_t>(out)},
           MTLSizeMake((out + 31u) / 32u, (n + 7u) / 8u, 1), 256);
}

/** Encodes attention in chunks of `chunk` query rows, so that no command holds the GPU for a whole large image. */
static void encode_attention(
    id<MTLComputeCommandEncoder> enc, const VitKernels& k, const std::vector<id<MTLBuffer>>& qkvo, uint32_t n, uint32_t heads,
    uint32_t head_dim, uint32_t chunk) {
    for (uint32_t at = 0; at < n; at += chunk) {
        encode(enc, k.attn, qkvo, VitAttnParams{n, heads, head_dim, at}, MTLSizeMake(heads, std::min(chunk, n - at), 1), 32);
    }
}

/** Runs one encoder block on the device over `x`, rounding `b` to BF16. */
static bool run_block(const VitKernels& k, ink::hy4_vision::BlockWeights& b, id<MTLBuffer> x, size_t n, int heads, float eps) {
    const size_t H = b.norm1_w.size(), F = b.fc1_b.size();
    const uint32_t un = static_cast<uint32_t>(n), uH = static_cast<uint32_t>(H), uh = static_cast<uint32_t>(heads);
    auto normed = f32_buffer(n * H), q = f32_buffer(n * H), key = f32_buffer(n * H), v = f32_buffer(n * H);
    auto a = f32_buffer(n * H), o = f32_buffer(n * H), f = f32_buffer(n * F);
    const VitSizeParams all{static_cast<uint32_t>(n * H)};
    const MTLSize all_groups = MTLSizeMake((n * H + 255u) / 256u, 1, 1);
    auto n1w = bf16_weight(b.norm1_w), n1b = bf16_weight(b.norm1_b), n2w = bf16_weight(b.norm2_w), n2b = bf16_weight(b.norm2_b);
    auto qw = bf16_weight(b.q_w), qb = bf16_weight(b.q_b), kw = bf16_weight(b.k_w), kb = bf16_weight(b.k_b);
    auto vw = bf16_weight(b.v_w), vb = bf16_weight(b.v_b), ow = bf16_weight(b.o_w), ob = bf16_weight(b.o_b);
    auto f1w = bf16_weight(b.fc1_w), f1b = bf16_weight(b.fc1_b), f2w = bf16_weight(b.fc2_w), f2b = bf16_weight(b.fc2_b);
    return run_pass([&](id<MTLComputeCommandEncoder> enc) {
        encode(enc, k.norm, {x, n1w, n1b, normed}, VitNormParams{un, uH, eps}, MTLSizeMake(n, 1, 1), 128);
        encode_linear(enc, k, normed, qw, qb, q, n, H, H);
        encode_linear(enc, k, normed, kw, kb, key, n, H, H);
        encode_linear(enc, k, normed, vw, vb, v, n, H, H);
        encode_attention(enc, k, {q, key, v, a}, un, uh, uH / uh, 17u);
        encode_linear(enc, k, a, ow, ob, o, n, H, H);
        encode(enc, k.add, {x, o}, all, all_groups, 256);
        encode(enc, k.norm, {x, n2w, n2b, normed}, VitNormParams{un, uH, eps}, MTLSizeMake(n, 1, 1), 128);
        encode_linear(enc, k, normed, f1w, f1b, f, n, H, F);
        encode(enc, k.gelu, {f}, VitSizeParams{static_cast<uint32_t>(n * F)}, MTLSizeMake((n * F + 255u) / 256u, 1, 1), 256);
        encode_linear(enc, k, f, f2w, f2b, o, n, F, H);
        encode(enc, k.add, {x, o}, all, all_groups, 256);
    });
}

/** Runs the projector on the device, rounding its weights to BF16, and returns `[rows * (cols + 1), out]` BF16 rows. */
static id<MTLBuffer> run_merge(const VitKernels& k, ink::hy4_vision::TowerWeights& w, id<MTLBuffer> x, int rows, int cols, int merge, float eps) {
    const size_t cells = static_cast<size_t>(rows / merge) * static_cast<size_t>(cols / merge);
    const size_t M = w.proj0_b.size(), O = w.newline.size(), in = w.merger_norm.size() * static_cast<size_t>(merge) * static_cast<size_t>(merge);
    auto gathered = f32_buffer(cells * in), mid = f32_buffer(cells * M), feat = f32_buffer(cells * O);
    auto out = g_ctx.buf((cells + static_cast<size_t>(rows / merge)) * O * sizeof(uint16_t));
    const uint32_t ur = static_cast<uint32_t>(rows), uc = static_cast<uint32_t>(cols), um = static_cast<uint32_t>(merge);
    auto norm = bf16_weight(w.merger_norm), p0w = bf16_weight(w.proj0_w), p0b = bf16_weight(w.proj0_b);
    auto p2w = bf16_weight(w.proj2_w), p2b = bf16_weight(w.proj2_b), newline = bf16_weight(w.newline);
    const bool ok = run_pass([&](id<MTLComputeCommandEncoder> enc) {
        encode(enc, k.gather, {x, norm, gathered}, VitGatherParams{ur, uc, static_cast<uint32_t>(w.merger_norm.size()), um, eps},
               MTLSizeMake(static_cast<size_t>(rows) * static_cast<size_t>(cols), 1, 1), 128);
        encode_linear(enc, k, gathered, p0w, p0b, mid, cells, in, M);
        encode(enc, k.gelu, {mid}, VitSizeParams{static_cast<uint32_t>(cells * M)}, MTLSizeMake((cells * M + 255u) / 256u, 1, 1), 256);
        encode_linear(enc, k, mid, p2w, p2b, feat, cells, M, O);
        encode(enc, k.rows, {feat, newline, out}, VitRowsParams{ur / um, uc / um, static_cast<uint32_t>(O)},
               MTLSizeMake(static_cast<size_t>(cols / merge + 1), static_cast<size_t>(rows / merge), 1), 128);
    });
    return ok ? out : nil;
}

/** Checks the device embedding of `rows x cols` patches against the host reference. */
static void check_vit_embed(ink::hy4_vision::TowerWeights& w, id<MTLComputePipelineState> pso, int rows, int cols, int edge) {
    Rng rng(static_cast<uint32_t>(rows * 131 + cols));
    const size_t n = static_cast<size_t>(rows) * static_cast<size_t>(cols), H = w.patch_b.size(), P = w.patch_w.size() / H;
    const std::vector<float> patches = random_f32(rng, n * P, -1.0f, 1.0f);
    auto pw = bf16_weight(w.patch_w), pb = bf16_weight(w.patch_b), pos = bf16_weight(w.position), out = f32_buffer(n * H);
    EXPECT_TRUE(run_pass([&](id<MTLComputeCommandEncoder> enc) {
        encode(enc, pso, {to_buffer(patches), pw, pb, pos, out},
               VitEmbedParams{static_cast<uint32_t>(rows), static_cast<uint32_t>(cols), static_cast<uint32_t>(P), static_cast<uint32_t>(H),
                              static_cast<uint32_t>(edge)},
               MTLSizeMake((H + 31u) / 32u, n, 1), 32);
    }));
    EXPECT_TRUE(rel_l2(read_f32(out, n * H), embed_ref(w, patches, rows, cols, edge)) < kVitTol);
}

/** Checks the host reference of this file against the upstream values, so that the device checks inherit them. */
static void test_vision_reference_and_embed() {
    const auto cfg = hy4_vision_test::tiny_config();
    auto w = hy4_vision_test::pattern_weights(cfg);
    const std::vector<float> patches = hy4_vision_test::pattern(24u * 12u, 99);
    EXPECT_TRUE(max_abs_diff(embed_ref(w, patches, 4, 6, 5), hy4_vision_golden::embedded) < 1e-5);
    EXPECT_TRUE(max_abs_diff(block_ref(w.blocks[0], hy4_vision_golden::embedded, 2, 4, cfg.norm_eps), hy4_vision_golden::block0) < 2e-5);
    EXPECT_TRUE(max_abs_diff(merge_ref(w, hy4_vision_golden::embedded, 4, 6, 2, cfg.norm_eps), hy4_vision_golden::merged_embedded) < 2e-5);
    auto grid_only = w;
    std::fill(grid_only.patch_b.begin(), grid_only.patch_b.end(), 0.0f);
    EXPECT_TRUE(max_abs_diff(embed_ref(grid_only, std::vector<float>(30u * 12u, 0.0f), 5, 6, 5), hy4_vision_golden::positions_5x6) < 1e-5);
    EXPECT_TRUE(max_abs_diff(embed_ref(grid_only, std::vector<float>(30u * 12u, 0.0f), 6, 5, 5), hy4_vision_golden::positions_6x5) < 1e-5);

    auto pso = g_ctx.pso("hy4_vit_embed_f32");
    EXPECT_TRUE(pso != nil);
    for (const auto& [rows, cols] : std::vector<std::pair<int, int>>{{4, 6}, {5, 5}, {5, 6}, {6, 5}, {2, 14}}) check_vit_embed(w, pso, rows, cols, 5);
    Rng rng(42);
    ink::hy4_vision::TowerWeights full;
    full.patch_w = random_f32(rng, 1152u * 768u, -0.05f, 0.05f);
    full.patch_b = random_f32(rng, 1152u, -0.5f, 0.5f);
    full.position = random_f32(rng, (128u * 128u + 1u) * 1152u, -1.0f, 1.0f);
    check_vit_embed(full, pso, 128, 2, 128);
    check_vit_embed(full, pso, 6, 10, 128);
}

static void test_vision_exact_gelu() {
    auto pso = g_ctx.pso("hy4_vit_gelu_f32");
    EXPECT_TRUE(pso != nil);
    std::vector<float> x;
    for (int i = -4000; i <= 4000; ++i) x.push_back(static_cast<float>(i) / 400.0f);
    auto b = to_buffer(x);
    EXPECT_TRUE(run_pass([&](id<MTLComputeCommandEncoder> enc) {
        encode(enc, pso, {b}, VitSizeParams{static_cast<uint32_t>(x.size())}, MTLSizeMake((x.size() + 255u) / 256u, 1, 1), 256);
    }));
    std::vector<float> want;
    for (const float v : x) want.push_back(static_cast<float>(exact_gelu(v)));
    EXPECT_TRUE(max_abs_diff(read_f32(b, x.size()), want) < 1e-5);
}

static void test_vision_encoder_block() {
    const VitKernels k;
    EXPECT_TRUE(k.ready());
    const auto cfg = hy4_vision_test::tiny_config();
    auto small = hy4_vision_test::pattern_weights(cfg);
    auto x = to_buffer(hy4_vision_golden::embedded);
    EXPECT_TRUE(run_block(k, small.blocks[0], x, 24u, 2, cfg.norm_eps));
    EXPECT_TRUE(rel_l2(read_f32(x, 24u * 8u), block_ref(small.blocks[0], hy4_vision_golden::embedded, 2, 4, cfg.norm_eps)) < kVitTol);

    Rng rng(43);
    const size_t H = 1152u, F = 4304u, n = 42u;
    ink::hy4_vision::BlockWeights b;
    for (std::vector<float>* w : {&b.norm1_w, &b.norm2_w}) *w = random_f32(rng, H, 0.5f, 1.5f);
    for (std::vector<float>* w : {&b.norm1_b, &b.norm2_b, &b.q_b, &b.k_b, &b.v_b, &b.o_b, &b.fc2_b}) *w = random_f32(rng, H, -0.3f, 0.3f);
    for (std::vector<float>* w : {&b.q_w, &b.k_w}) *w = random_f32(rng, H * H, -0.08f, 0.08f);
    for (std::vector<float>* w : {&b.v_w, &b.o_w}) *w = random_f32(rng, H * H, -0.05f, 0.05f);
    b.fc1_w = random_f32(rng, F * H, -0.05f, 0.05f);
    b.fc1_b = random_f32(rng, F, -0.3f, 0.3f);
    b.fc2_w = random_f32(rng, H * F, -0.03f, 0.03f);
    const std::vector<float> in = random_f32(rng, n * H, -2.0f, 2.0f);
    x = to_buffer(in);
    EXPECT_TRUE(run_block(k, b, x, n, 16, 1e-5f));
    EXPECT_TRUE(rel_l2(read_f32(x, n * H), block_ref(b, in, 16, 72, 1e-5f)) < kVitTol);
}

static void test_vision_merge_and_newline() {
    const VitKernels k;
    EXPECT_TRUE(k.ready());
    const auto cfg = hy4_vision_test::tiny_config();
    auto small = hy4_vision_test::pattern_weights(cfg);
    auto out = run_merge(k, small, to_buffer(hy4_vision_golden::embedded), 4, 6, 2, cfg.norm_eps);
    EXPECT_TRUE(out != nil);
    const std::vector<float> want_small = merge_ref(small, hy4_vision_golden::embedded, 4, 6, 2, cfg.norm_eps);
    EXPECT_TRUE(rel_l2(read_bf16(out, want_small.size()), want_small) < kBf16Tol);

    Rng rng(44);
    const size_t H = 1152u, M = 4u * H, O = 3072u;
    ink::hy4_vision::TowerWeights w;
    w.merger_norm = random_f32(rng, H, 0.5f, 1.5f);
    w.proj0_w = random_f32(rng, M * M, -0.03f, 0.03f);
    w.proj0_b = random_f32(rng, M, -0.3f, 0.3f);
    w.proj2_w = random_f32(rng, O * M, -0.03f, 0.03f);
    w.proj2_b = random_f32(rng, O, -0.3f, 0.3f);
    w.newline = random_f32(rng, O, -1.0f, 1.0f);
    const std::vector<float> x = random_f32(rng, 4u * 10u * H, -2.0f, 2.0f);
    out = run_merge(k, w, to_buffer(x), 4, 10, 2, 1e-5f);
    EXPECT_TRUE(out != nil);
    const std::vector<float> want = merge_ref(w, x, 4, 10, 2, 1e-5f), got = read_bf16(out, want.size());
    EXPECT_TRUE(rel_l2(got, want) < kBf16Tol);
    for (const size_t row : {5u, 11u}) EXPECT_TRUE(std::memcmp(got.data() + row * O, w.newline.data(), O * sizeof(float)) == 0);
}

static void test_vision_splice_image_rows() {
    Rng rng(45);
    const int T = 5, hc = 4, H = 3072;
    const std::vector<int32_t> image_rows = {-1, 6, 2, -1, 0};
    const Bf16Tensor embeds = random_bf16(rng, static_cast<size_t>(7) * H, -2.0f, 2.0f);
    const Bf16Tensor before = random_bf16(rng, static_cast<size_t>(T) * hc * H, -2.0f, 2.0f);
    std::vector<uint16_t> want = before.bf;
    for (int t = 0; t < T; ++t) {
        for (int c = 0; c < hc && image_rows[static_cast<size_t>(t)] >= 0; ++c) {
            std::copy_n(embeds.bf.begin() + static_cast<std::ptrdiff_t>(image_rows[static_cast<size_t>(t)]) * H, H,
                        want.begin() + (static_cast<std::ptrdiff_t>(t) * hc + c) * H);
        }
    }
    auto pso = g_ctx.pso("hy4_splice_image_rows_bf16");
    EXPECT_TRUE(pso != nil);
    auto res = before.buffer();
    EXPECT_TRUE(run_pass([&](id<MTLComputeCommandEncoder> enc) {
        encode(enc, pso, {to_buffer(image_rows), embeds.buffer(), res}, SpliceParams{5u, 4u, 3072u}, MTLSizeMake(hc, T, 1), 128);
    }));
    EXPECT_TRUE(std::memcmp(res.contents, want.data(), want.size() * sizeof(uint16_t)) == 0);
}

/** Runs every Hy4.1-flash vision Metal test. */
static void run_vision() {
    run_test("hy4_metal_vision_reference_and_embed", test_vision_reference_and_embed);
    run_test("hy4_metal_vision_exact_gelu", test_vision_exact_gelu);
    run_test("hy4_metal_vision_encoder_block", test_vision_encoder_block);
    run_test("hy4_metal_vision_merge_and_newline", test_vision_merge_and_newline);
    run_test("hy4_metal_vision_splice_image_rows", test_vision_splice_image_rows);
}

}
