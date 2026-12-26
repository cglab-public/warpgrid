#include "models/hy4_flash/dfly_reference.hpp"
#include "models/hy4_flash/reference.hpp"
#include "hy4_indexpool_golden.hpp"
#include <functional>
#include <limits>
#include <set>

namespace hy4_metal_test {

namespace ref = ink::hy4_flash_ref;
namespace dref = ink::hy4_flash_dfly_ref;

/** Deterministic uniform generator for parity inputs. */
struct Rng {
    std::mt19937 gen;
    explicit Rng(uint32_t seed) : gen(seed) {}
    float uniform(float lo, float hi) { return std::uniform_real_distribution<float>(lo, hi)(gen); }
    uint32_t bits() { return gen(); }
};

/** BF16 tensor together with the exact FP32 values it represents. */
struct Bf16Tensor {
    std::vector<uint16_t> bf;
    std::vector<float> f;
    size_t size() const { return bf.size(); }
    id<MTLBuffer> buffer() const { return g_ctx.buf(bf.size() * sizeof(uint16_t), bf.data()); }
    void set(size_t i, float v) {
        bf[i] = f32_to_bf16(v);
        f[i] = bf16_to_f32(bf[i]);
    }
};

static Bf16Tensor zeros_bf16(size_t n) {
    Bf16Tensor t;
    t.bf.assign(n, 0u);
    t.f.assign(n, 0.0f);
    return t;
}

static Bf16Tensor random_bf16(Rng& rng, size_t n, float lo, float hi) {
    Bf16Tensor t = zeros_bf16(n);
    for (size_t i = 0; i < n; ++i) t.set(i, rng.uniform(lo, hi));
    return t;
}

static std::vector<float> random_f32(Rng& rng, size_t n, float lo, float hi) {
    std::vector<float> v(n);
    for (float& x : v) x = rng.uniform(lo, hi);
    return v;
}

template <typename T>
static id<MTLBuffer> to_buffer(const std::vector<T>& v) {
    return g_ctx.buf(v.size() * sizeof(T), v.data());
}

static std::vector<float> read_f32(id<MTLBuffer> b, size_t n) {
    const float* p = static_cast<const float*>(b.contents);
    return std::vector<float>(p, p + n);
}

static std::vector<float> read_bf16(id<MTLBuffer> b, size_t n) {
    const uint16_t* p = static_cast<const uint16_t*>(b.contents);
    std::vector<float> out(n);
    for (size_t i = 0; i < n; ++i) out[i] = bf16_to_f32(p[i]);
    return out;
}

/** Returns the relative L2 error of `got` against `want`, or infinity when any element is not finite. */
static double rel_l2(const float* got, const float* want, size_t n) {
    double num = 0.0;
    double den = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(got[i])) return std::numeric_limits<double>::infinity();
        const double d = static_cast<double>(got[i]) - static_cast<double>(want[i]);
        num += d * d;
        den += static_cast<double>(want[i]) * static_cast<double>(want[i]);
    }
    return std::sqrt(num) / std::max(std::sqrt(den), 1e-12);
}

static double rel_l2(const std::vector<float>& got, const std::vector<float>& want) {
    if (got.size() != want.size()) return std::numeric_limits<double>::infinity();
    return rel_l2(got.data(), want.data(), got.size());
}

/** A buffer with a byte offset. */
struct BufAt {
    id<MTLBuffer> b;
    size_t off;
    BufAt(id<MTLBuffer> buffer, size_t offset = 0) : b(buffer), off(offset) {}
};

/** Encodes one dispatch with `bufs` at indices `0..n-1` and `params` at index `n`. */
template <typename Params>
static void encode(
    id<MTLComputeCommandEncoder> enc,
    id<MTLComputePipelineState> pso,
    const std::vector<BufAt>& bufs,
    const Params& params,
    MTLSize groups,
    NSUInteger threads) {
    [enc setComputePipelineState:pso];
    for (size_t i = 0; i < bufs.size(); ++i) [enc setBuffer:bufs[i].b offset:bufs[i].off atIndex:i];
    [enc setBytes:&params length:sizeof(Params) atIndex:bufs.size()];
    [enc dispatchThreadgroups:groups threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
}

/** Runs `body` inside one serial compute encoder and returns true when the command buffer completes. */
static bool run_pass(const std::function<void(id<MTLComputeCommandEncoder>)>& body) {
    id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    body(enc);
    [enc endEncoding];
    return g_ctx.run_cb(cb);
}

/** Returns the FP32 inverse RoPE frequencies `theta^(-2i/dim)` shared by the reference and the kernels. */
static std::vector<float> rope_inv_freq(float theta, int dim) {
    std::vector<float> f(static_cast<size_t>(dim / 2));
    for (int i = 0; i < dim / 2; ++i) {
        f[static_cast<size_t>(i)] = static_cast<float>(
            1.0 / std::pow(static_cast<double>(theta), static_cast<double>(2 * i) / static_cast<double>(dim)));
    }
    return f;
}

/** Returns the axis of each rotary pair for the sections 12, 10, 10: `i % 3` for the first 30 pairs, then time. */
static std::vector<uint8_t> rope_pair_axes() {
    std::vector<uint8_t> axes(32, 0u);
    for (size_t i = 0; i < 30u; ++i) axes[i] = static_cast<uint8_t>(i % 3u);
    return axes;
}

/** Rotates `x[0..dim)` at `thw` with interleaved `(2i, 2i+1)` or split-half `(i, dim/2+i)` pairs. */
static void rope_ref(const float* x, const std::vector<float>& inv_freq, const int32_t* thw, bool interleaved, float* out) {
    const std::vector<uint8_t> axes = rope_pair_axes();
    const int half = static_cast<int>(inv_freq.size());
    for (int i = 0; i < half; ++i) {
        const float ang = static_cast<float>(thw[axes[static_cast<size_t>(i)]]) * inv_freq[static_cast<size_t>(i)];
        const double c = std::cos(static_cast<double>(ang));
        const double s = std::sin(static_cast<double>(ang));
        const int i0 = interleaved ? 2 * i : i;
        const int i1 = interleaved ? 2 * i + 1 : half + i;
        out[i0] = static_cast<float>(x[i0] * c - x[i1] * s);
        out[i1] = static_cast<float>(x[i1] * c + x[i0] * s);
    }
}

/** Encodes one value to the nearest finite FP8 E4M3FN byte. */
static uint8_t encode_e4m3(float v) {
    uint8_t best = 0u;
    float best_err = std::numeric_limits<float>::infinity();
    for (int code = 0; code <= 0x7E; ++code) {
        const float err = std::fabs(std::fabs(v) - ref::fp8_e4m3fn_to_f32(static_cast<uint8_t>(code)));
        if (err < best_err) {
            best_err = err;
            best = static_cast<uint8_t>(code);
        }
    }
    return static_cast<uint8_t>(best | (v < 0.0f ? 0x80u : 0u));
}

/** Quantizes one KV row to FP8 with separate scales for `[0, kv_rank)` and `[kv_rank, stride)`. */
static void quantize_kv_row(const float* row, int kv_rank, int rope_dim, uint8_t* bytes, float* scales, float* dequant) {
    const int begin[2] = {0, kv_rank};
    const int len[2] = {kv_rank, rope_dim};
    for (int part = 0; part < 2; ++part) {
        float peak = 0.0f;
        for (int d = 0; d < len[part]; ++d) peak = std::max(peak, std::fabs(row[begin[part] + d]));
        const float sc = peak / 448.0f;
        scales[part] = sc;
        for (int d = 0; d < len[part]; ++d) {
            const int i = begin[part] + d;
            bytes[i] = sc > 0.0f ? encode_e4m3(row[i] / sc) : 0u;
            dequant[i] = ref::fp8_e4m3fn_to_f32(bytes[i]) * sc;
        }
    }
}

struct IhcParams { uint32_t T; uint32_t hc; uint32_t H; float magnitude; float hc_eps; float norm_eps; };
struct EmbedParams { uint32_t T; uint32_t hc; uint32_t H; uint32_t vocab; };
struct EngramNormParams { uint32_t T; uint32_t heads; uint32_t D; float eps; };
struct EngramGateParams { uint32_t T; uint32_t hc; uint32_t H; uint32_t heads; float eps; };
struct KvPrepParams { uint32_t T; uint32_t kv_rank; uint32_t rope_dim; uint32_t kv_cap; uint32_t rope_interleaved; float eps; };
struct AbsorbParams { uint32_t T; uint32_t heads; uint32_t qk_nope; uint32_t rope_dim; uint32_t v_dim; uint32_t kv_rank; uint32_t rope_interleaved; };
struct SwaAttnParams { uint32_t T; uint32_t heads; uint32_t kv_rank; uint32_t rope_dim; uint32_t kv_cap; uint32_t window; float softmax_scale; };
struct SparseAttnParams { uint32_t T; uint32_t heads; uint32_t kv_rank; uint32_t rope_dim; uint32_t kv_cap; uint32_t sparse_k; float softmax_scale; };
struct UnabsorbParams { uint32_t T; uint32_t heads; uint32_t qk_nope; uint32_t v_dim; uint32_t kv_rank; uint32_t gated; };
struct IdxTokenParams { uint32_t T; uint32_t D; uint32_t token_cap; float eps; };
struct IdxPoolParams { uint32_t T; uint32_t R; uint32_t D; uint32_t rope_dim; uint32_t token_cap; uint32_t max_groups; float eps; };
struct IdxScoreParams { uint32_t T; uint32_t heads; uint32_t D; uint32_t R; uint32_t max_groups; };
struct IdxRopeParams { uint32_t T; uint32_t heads; uint32_t D; uint32_t rope_dim; };
struct IdxTopkParams { uint32_t T; uint32_t R; uint32_t candidate_topk; uint32_t max_groups; };
struct RouteParams { uint32_t T; uint32_t E; uint32_t K; uint32_t norm_topk; float scale; };
struct RotInParams { uint32_t M; uint32_t D; uint32_t block; uint32_t has_signs; uint32_t is_inv; };
struct MoeGuParams { uint32_t T; uint32_t K_top; uint32_t D; uint32_t inter; uint32_t dn_rot_in; float swiglu_limit; };
struct MoeDnParams { uint32_t T; uint32_t K_top; uint32_t D; uint32_t inter; uint32_t dn_rot_out; };
struct MoeMidParams { uint32_t slots; uint32_t inter; uint32_t dn_rot_in; float swiglu_limit; };
struct SwigluParams { uint32_t n; float limit; };
struct FusionPrepParams { uint32_t G; uint32_t Q; uint32_t H; float eps; };
struct FusionAddParams { uint32_t G; uint32_t Q; uint32_t H; uint32_t fuse012; };
struct ReuseIndexParams { uint32_t Q; uint32_t topk_len; uint32_t local_window; int32_t anchor_pos; };
struct ReuseAttnParams { uint32_t Q; uint32_t heads; uint32_t kv_rank; uint32_t rope_dim; int32_t anchor_pos; uint32_t reuse_k; float softmax_scale; };
struct LcPrepParams { uint32_t G; uint32_t H; uint32_t vocab; float eps; };
struct LcOutParams { uint32_t G; uint32_t rank; uint32_t vocab; float lc_scale; };
struct ConfidenceParams { uint32_t G; uint32_t H; uint32_t rank; uint32_t with_lc; float bias; float lc_scale; };
struct LinearParams { uint32_t M; uint32_t N; uint32_t K; uint32_t out_fp32; uint32_t use_f32_scale; float clamp_relu2_scale; };

static constexpr float kNormEps = 1e-5f;
static constexpr float kEngramEps = std::numeric_limits<float>::epsilon();
static constexpr float kHcEps = 1e-6f;
static constexpr double kBf16Tol = 5e-3;

static void test_embed_ihc() {
    Rng rng(11);
    const uint32_t T = 3, hc = 4, H = 256, V = 32;
    const Bf16Tensor embed = random_bf16(rng, V * H, -1.0f, 1.0f);
    const std::vector<int32_t> tokens = {31, 0, 7};
    auto pso = g_ctx.pso("hy4_embed_ihc_bf16");
    EXPECT_TRUE(pso != nil);
    auto out = g_ctx.buf(T * hc * H * sizeof(uint16_t));
    EXPECT_TRUE(run_pass([&](id<MTLComputeCommandEncoder> enc) {
        encode(enc, pso, {to_buffer(tokens), embed.buffer(), out}, EmbedParams{T, hc, H, V}, MTLSizeMake(T, 1, 1), 64);
    }));
    const uint16_t* got = static_cast<const uint16_t*>(out.contents);
    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t c = 0; c < hc; ++c) {
            EXPECT_TRUE(std::memcmp(
                got + (t * hc + c) * H, embed.bf.data() + static_cast<size_t>(tokens[t]) * H, H * sizeof(uint16_t)) == 0);
        }
    }
}

static void test_ihc_pre_norm_and_norm_post() {
    Rng rng(12);
    const int T = 3, hc = 4, H = 3072;
    const IhcParams params{3u, 4u, 3072u, 2.0f, kHcEps, kNormEps};
    const Bf16Tensor residual = random_bf16(rng, static_cast<size_t>(T) * hc * H, -2.0f, 2.0f);
    const std::vector<float> hc_fn = random_f32(rng, static_cast<size_t>(2 * hc) * hc * H, -0.02f, 0.02f);
    const std::vector<float> hc_scale = {0.8f, -1.3f};
    const std::vector<float> hc_base = {0.4f, -0.7f, 1.1f, -1.6f, 0.9f, -0.2f, -1.2f, 0.3f};
    const Bf16Tensor in_norm = random_bf16(rng, H, 0.5f, 1.5f);
    const Bf16Tensor sub_out = random_bf16(rng, static_cast<size_t>(T) * H, -3.0f, 3.0f);
    const Bf16Tensor out_norm = random_bf16(rng, H, 0.1f, 0.9f);

    std::vector<float> reduced(static_cast<size_t>(T) * H), want_post(static_cast<size_t>(T) * hc), want_x(reduced.size());
    ref::ihc_pre(residual.f.data(), hc_fn.data(), hc_scale.data(), hc_base.data(), reduced.data(), want_post.data(), T, hc, H);
    std::vector<float> want_res = residual.f, normed(reduced.size());
    for (int t = 0; t < T; ++t) {
        const size_t o = static_cast<size_t>(t) * H;
        dref::rmsnorm_f32(reduced.data() + o, in_norm.f.data(), want_x.data() + o, H, kNormEps);
        dref::rmsnorm_f32(sub_out.f.data() + o, out_norm.f.data(), normed.data() + o, H, kNormEps);
    }
    ref::ihc_post(normed.data(), want_post.data(), want_res.data(), T, hc, H);

    auto p_pre = g_ctx.pso("hy4_ihc_pre_norm_bf16");
    auto p_post = g_ctx.pso("hy4_rmsnorm_ihc_post_bf16");
    EXPECT_TRUE(p_pre != nil && p_post != nil);
    auto b_res = residual.buffer();
    auto b_x = g_ctx.buf(want_x.size() * sizeof(uint16_t));
    auto b_post = g_ctx.buf(want_post.size() * sizeof(float));
    EXPECT_TRUE(run_pass([&](id<MTLComputeCommandEncoder> enc) {
        encode(enc, p_pre, {b_res, to_buffer(hc_fn), to_buffer(hc_scale), to_buffer(hc_base), in_norm.buffer(), b_x, b_post},
               params, MTLSizeMake(T, 1, 1), 256);
        encode(enc, p_post, {sub_out.buffer(), out_norm.buffer(), b_post, b_res}, params, MTLSizeMake(T, 1, 1), 256);
    }));
    EXPECT_TRUE(rel_l2(read_f32(b_post, want_post.size()), want_post) < 1e-4);
    EXPECT_TRUE(rel_l2(read_bf16(b_x, want_x.size()), want_x) < kBf16Tol);
    EXPECT_TRUE(rel_l2(read_bf16(b_res, want_res.size()), want_res) < kBf16Tol);
}

static void test_ihc_head_norm() {
    Rng rng(13);
    const int T = 2, hc = 4, H = 3072;
    const Bf16Tensor residual = random_bf16(rng, static_cast<size_t>(T) * hc * H, -2.0f, 2.0f);
    const std::vector<float> fn = random_f32(rng, static_cast<size_t>(hc) * hc * H, -0.03f, 0.03f);
    const std::vector<float> scale = {1.7f};
    const std::vector<float> base = {-0.5f, 0.6f, 1.4f, -1.1f};
    const Bf16Tensor norm = random_bf16(rng, H, 0.5f, 1.5f);
    std::vector<float> merged(static_cast<size_t>(T) * H), want(merged.size());
    ref::ihc_head(residual.f.data(), fn.data(), scale[0], base.data(), merged.data(), T, hc, H);
    for (int t = 0; t < T; ++t) {
        dref::rmsnorm_f32(merged.data() + static_cast<size_t>(t) * H, norm.f.data(), want.data() + static_cast<size_t>(t) * H, H, kNormEps);
    }
    auto pso = g_ctx.pso("hy4_ihc_head_norm_bf16");
    EXPECT_TRUE(pso != nil);
    auto out = g_ctx.buf(want.size() * sizeof(uint16_t));
    EXPECT_TRUE(run_pass([&](id<MTLComputeCommandEncoder> enc) {
        encode(enc, pso, {residual.buffer(), to_buffer(fn), to_buffer(scale), to_buffer(base), norm.buffer(), out},
               IhcParams{2u, 4u, 3072u, 2.0f, kHcEps, kNormEps}, MTLSizeMake(T, 1, 1), 256);
    }));
    EXPECT_TRUE(rel_l2(read_bf16(out, want.size()), want) < kBf16Tol);
}

static void test_engram_norm_rows() {
    Rng rng(14);
    const int T = 2, heads = 16, D = 96;
    Bf16Tensor rows = random_bf16(rng, static_cast<size_t>(T) * heads * D, -0.3f, 0.3f);
    for (int d = 0; d < D; ++d) rows.set(static_cast<size_t>(5) * D + d, 0.0f);
    const Bf16Tensor head_norm = random_bf16(rng, static_cast<size_t>(heads) * D, 0.5f, 1.5f);
    std::vector<float> want(rows.size());
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < heads; ++h) {
            const size_t o = (static_cast<size_t>(t) * heads + h) * D;
            dref::rmsnorm_f32(rows.f.data() + o, head_norm.f.data() + static_cast<size_t>(h) * D, want.data() + o, D, kEngramEps);
        }
    }
    auto pso = g_ctx.pso("hy4_engram_norm_rows_bf16");
    EXPECT_TRUE(pso != nil);
    auto out = g_ctx.buf(want.size() * sizeof(uint16_t));
    EXPECT_TRUE(run_pass([&](id<MTLComputeCommandEncoder> enc) {
        encode(enc, pso, {rows.buffer(), head_norm.buffer(), out}, EngramNormParams{2u, 16u, 96u, kEngramEps},
               MTLSizeMake(heads, T, 1), 32);
    }));
    EXPECT_TRUE(rel_l2(read_bf16(out, want.size()), want) < kBf16Tol);
}

/**
 * Checks the Engram residual `(gate + scale) * pre_gamma * rmsnorm(value)` with
 * `gate = sigmoid(sign(s) * sqrt(max(|s|, 1e-6)))`, and that a row without any hash bucket keeps its bits.
 */
static void test_engram_gate_add_and_placeholder_skip() {
    Rng rng(41);
    const int T = 4, heads = 16, hc = 4, H = 3072;
    std::vector<int32_t> hashes(static_cast<size_t>(T) * heads, 17);
    for (const int t : {1, 2}) std::fill_n(hashes.begin() + t * heads, heads, -1);
    const size_t n_proj = static_cast<size_t>(hc + 1) * H, n_row = static_cast<size_t>(hc) * H;
    Bf16Tensor proj = random_bf16(rng, static_cast<size_t>(T) * n_proj, -1.0f, 1.0f);
    std::fill_n(proj.bf.begin() + static_cast<std::ptrdiff_t>(2 * n_proj), n_proj, static_cast<uint16_t>(0));
    std::fill_n(proj.f.begin() + static_cast<std::ptrdiff_t>(2 * n_proj), n_proj, 0.0f);
    const Bf16Tensor bias = random_bf16(rng, n_proj, -0.2f, 0.2f);
    const Bf16Tensor key_norm = random_bf16(rng, n_row, 0.5f, 1.5f);
    const Bf16Tensor query_norm = random_bf16(rng, n_row, 0.5f, 1.5f);
    const Bf16Tensor gamma = random_bf16(rng, H, 0.5f, 1.5f);
    const Bf16Tensor hc_scales = random_bf16(rng, n_row, -1.1f, 0.1f);
    Bf16Tensor residual = random_bf16(rng, static_cast<size_t>(T) * n_row, -1.0f, 1.0f);
    for (int d = 0; d < H; ++d) {
        residual.set(static_cast<size_t>(d), 0.2f * proj.f[static_cast<size_t>(d)] + residual.f[static_cast<size_t>(d)]);
        residual.set(static_cast<size_t>(H + d), -0.2f * proj.f[static_cast<size_t>(H + d)] + residual.f[static_cast<size_t>(H + d)]);
    }

    std::vector<float> want = residual.f;
    std::vector<float> key(H), query(H), value(H), biased(H);
    for (const int t : {0, 3}) {
        const float* pt = proj.f.data() + static_cast<size_t>(t) * n_proj;
        for (int d = 0; d < H; ++d) biased[d] = pt[n_row + d] + bias.f[n_row + d];
        dref::rmsnorm_f32(biased.data(), gamma.f.data(), value.data(), H, kEngramEps);
        for (int c = 0; c < hc; ++c) {
            const size_t o = static_cast<size_t>(c) * H;
            float* rc = want.data() + static_cast<size_t>(t) * n_row + o;
            for (int d = 0; d < H; ++d) biased[d] = pt[o + d] + bias.f[o + d];
            dref::rmsnorm_f32(biased.data(), key_norm.f.data() + o, key.data(), H, kEngramEps);
            dref::rmsnorm_f32(rc, query_norm.f.data() + o, query.data(), H, kEngramEps);
            double s = 0.0;
            for (int d = 0; d < H; ++d) s += static_cast<double>(key[d]) * static_cast<double>(query[d]);
            s /= std::sqrt(static_cast<double>(H));
            const double gate = 1.0 / (1.0 + std::exp(-std::copysign(std::sqrt(std::max(std::fabs(s), 1e-6)), s)));
            for (int d = 0; d < H; ++d) rc[d] += static_cast<float>((gate + hc_scales.f[o + d]) * value[d]);
        }
    }

    auto pso = g_ctx.pso("hy4_engram_gate_add_bf16");
    EXPECT_TRUE(pso != nil);
    auto out = residual.buffer();
    EXPECT_TRUE(run_pass([&](id<MTLComputeCommandEncoder> enc) {
        encode(enc, pso,
               {proj.buffer(), bias.buffer(), key_norm.buffer(), query_norm.buffer(), gamma.buffer(), hc_scales.buffer(),
                to_buffer(hashes), out},
               EngramGateParams{4u, 4u, 3072u, 16u, kEngramEps}, MTLSizeMake(T, 1, 1), 256);
    }));
    const std::vector<float> got = read_bf16(out, want.size());
    for (const int t : {0, 3}) {
        for (int c = 0; c < hc; ++c) {
            const size_t o = static_cast<size_t>(t) * n_row + static_cast<size_t>(c) * H;
            EXPECT_TRUE(rel_l2(got.data() + o, want.data() + o, H) < kBf16Tol);
        }
    }
    EXPECT_TRUE(std::memcmp(static_cast<const uint16_t*>(out.contents) + n_row, residual.bf.data() + n_row, 2u * n_row * sizeof(uint16_t)) == 0);
}

/**
 * Checks BF16 ring and split-scaled FP8 KV writes, including RoPE at the last position of a 262144 context. Rows are
 * stored at their token index and rotated by separate three-axis positions, which differ inside an image. A text row
 * must have the same bits alone and next to image rows.
 */
static void check_kv_prep(bool fp8) {
    Rng rng(fp8 ? 16u : 15u);
    const int T = 3, kv_rank = 512, rope_dim = 64, stride = kv_rank + rope_dim, cap = 1536, n_slots = 3;
    const std::vector<int32_t> pos = {262143, 5, 1600};
    const std::vector<int32_t> thw = {262143, 262143, 262143, 3, 5, 9, 1210, 1204, 1200};
    const std::vector<int32_t> slot = {2, 0, 1};
    const std::vector<float> inv_freq = rope_inv_freq(fp8 ? 1.0e7f : 1.0e4f, rope_dim);
    const Bf16Tensor kv_a = random_bf16(rng, static_cast<size_t>(T) * stride, -2.0f, 2.0f);
    const Bf16Tensor norm = random_bf16(rng, kv_rank, 0.5f, 1.5f);
    std::vector<float> want(kv_a.size());
    for (int t = 0; t < T; ++t) {
        const size_t o = static_cast<size_t>(t) * stride;
        dref::rmsnorm_f32(kv_a.f.data() + o, norm.f.data(), want.data() + o, kv_rank, kNormEps);
        rope_ref(kv_a.f.data() + o + kv_rank, inv_freq, thw.data() + 3 * t, true, want.data() + o + kv_rank);
    }
    auto pso = g_ctx.pso(fp8 ? "hy4_mla_prep_kv_rope_fp8" : "hy4_mla_prep_kv_rope_bf16");
    EXPECT_TRUE(pso != nil);

    const size_t n_rows = static_cast<size_t>(n_slots) * cap;
    const size_t elem = fp8 ? 1u : 2u;
    auto b_kv = g_ctx.buf(n_rows * stride * elem);
    std::memset(b_kv.contents, 0x5A, n_rows * stride * elem);
    auto b_scale = to_buffer(std::vector<float>(n_rows * 2u, -7.0f));
    std::vector<BufAt> bufs = {kv_a.buffer(), norm.buffer(), to_buffer(inv_freq), to_buffer(rope_pair_axes()), to_buffer(thw),
                                       to_buffer(pos), to_buffer(slot), b_kv};
    if (fp8) bufs.push_back(b_scale);
    EXPECT_TRUE(run_pass([&](id<MTLComputeCommandEncoder> enc) {
        encode(enc, pso, bufs, KvPrepParams{3u, 512u, 64u, 1536u, 1u, kNormEps}, MTLSizeMake(T, 1, 1), 128);
    }));
    auto b_alone = g_ctx.buf(n_rows * stride * elem);
    bufs[7] = b_alone;
    if (fp8) bufs[8] = g_ctx.buf(n_rows * 2u * sizeof(float));
    EXPECT_TRUE(run_pass([&](id<MTLComputeCommandEncoder> enc) {
        encode(enc, pso, bufs, KvPrepParams{1u, 512u, 64u, 1536u, 1u, kNormEps}, MTLSizeMake(1, 1, 1), 128);
    }));
    const size_t text_at = (static_cast<size_t>(slot[0]) * cap + static_cast<size_t>(pos[0] % cap)) * stride * elem;
    EXPECT_TRUE(std::memcmp(static_cast<const uint8_t*>(b_kv.contents) + text_at,
                            static_cast<const uint8_t*>(b_alone.contents) + text_at, stride * elem) == 0);

    std::set<size_t> written;
    const float* scales = static_cast<const float*>(b_scale.contents);
    for (int t = 0; t < T; ++t) {
        const size_t row = static_cast<size_t>(slot[t]) * cap + static_cast<size_t>(pos[t] % cap);
        written.insert(row);
        const float* w = want.data() + static_cast<size_t>(t) * stride;
        if (!fp8) {
            const uint16_t* got = static_cast<const uint16_t*>(b_kv.contents) + row * stride;
            std::vector<float> g(stride);
            for (int d = 0; d < stride; ++d) g[d] = bf16_to_f32(got[d]);
            EXPECT_TRUE(rel_l2(g.data(), w, kv_rank) < kBf16Tol);
            EXPECT_TRUE(rel_l2(g.data() + kv_rank, w + kv_rank, rope_dim) < kBf16Tol);
            continue;
        }
        const uint8_t* got = static_cast<const uint8_t*>(b_kv.contents) + row * stride;
        std::vector<uint8_t> bytes(stride);
        std::vector<float> dequant(stride), g(stride);
        float sc[2];
        quantize_kv_row(w, kv_rank, rope_dim, bytes.data(), sc, dequant.data());
        for (int part = 0; part < 2; ++part) {
            EXPECT_TRUE(std::fabs(scales[row * 2 + part] - sc[part]) <= 1e-4f * sc[part]);
        }
        for (int d = 0; d < stride; ++d) {
            g[d] = ref::fp8_e4m3fn_to_f32(got[d]) * scales[row * 2 + (d < kv_rank ? 0 : 1)];
        }
        const double best_c = rel_l2(dequant.data(), w, kv_rank);
        const double best_pe = rel_l2(dequant.data() + kv_rank, w + kv_rank, rope_dim);
        EXPECT_TRUE(rel_l2(g.data(), w, kv_rank) < 1.02 * best_c + 1e-4);
        EXPECT_TRUE(rel_l2(g.data() + kv_rank, w + kv_rank, rope_dim) < 1.02 * best_pe + 1e-4);
    }
    const uint8_t* raw = static_cast<const uint8_t*>(b_kv.contents);
    for (size_t r = 0; r < n_rows; ++r) {
        if (written.count(r) != 0u) continue;
        EXPECT_TRUE(raw[r * stride * elem] == 0x5A && raw[(r + 1) * stride * elem - 1] == 0x5A);
        if (fp8) EXPECT_TRUE(scales[r * 2] == -7.0f && scales[r * 2 + 1] == -7.0f);
    }
}

static void test_mla_prep_kv_rope_bf16_ring() { check_kv_prep(false); }
static void test_mla_prep_kv_rope_fp8_split_scale() { check_kv_prep(true); }

static void test_mla_absorb_q_rope_and_unabsorb_gate() {
    Rng rng(17);
    const int T = 2, heads = 3, nope = 192, rope_dim = 64, v_dim = 256, kv_rank = 512;
    const int qk_dim = nope + rope_dim, stride = kv_rank + rope_dim;
    const std::vector<int32_t> thw = {262143, 262143, 262143, 17, 21, 30};
    const std::vector<float> inv_freq = rope_inv_freq(1.0e7f, rope_dim);
    const Bf16Tensor q_b = random_bf16(rng, static_cast<size_t>(T) * heads * qk_dim, -1.0f, 1.0f);
    const Bf16Tensor kv_b = random_bf16(rng, static_cast<size_t>(heads) * (nope + v_dim) * kv_rank, -0.1f, 0.1f);
    const Bf16Tensor lat = random_bf16(rng, static_cast<size_t>(T) * heads * kv_rank, -1.0f, 1.0f);
    const Bf16Tensor gate = random_bf16(rng, static_cast<size_t>(T) * heads * v_dim, -4.0f, 4.0f);
    std::vector<float> want_q(static_cast<size_t>(T) * heads * stride), want_v(gate.size()), want_v_open(gate.size());
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < heads; ++h) {
            const size_t th = static_cast<size_t>(t) * heads + h;
            const float* qn = q_b.f.data() + th * qk_dim;
            const float* w = kv_b.f.data() + static_cast<size_t>(h) * (nope + v_dim) * kv_rank;
            for (int r = 0; r < kv_rank; ++r) {
                double acc = 0.0;
                for (int d = 0; d < nope; ++d) acc += static_cast<double>(qn[d]) * w[static_cast<size_t>(d) * kv_rank + r];
                want_q[th * stride + r] = static_cast<float>(acc);
            }
            rope_ref(qn + nope, inv_freq, thw.data() + 3 * t, true, want_q.data() + th * stride + kv_rank);
            for (int v = 0; v < v_dim; ++v) {
                double acc = 0.0;
                for (int r = 0; r < kv_rank; ++r) acc += static_cast<double>(lat.f[th * kv_rank + r]) * w[static_cast<size_t>(nope + v) * kv_rank + r];
                want_v_open[th * v_dim + v] = static_cast<float>(acc);
                want_v[th * v_dim + v] = static_cast<float>(acc / (1.0 + std::exp(-static_cast<double>(gate.f[th * v_dim + v]))));
            }
        }
    }
    auto p_absorb = g_ctx.pso("hy4_mla_absorb_q_rope_bf16");
    auto p_unabsorb = g_ctx.pso("hy4_mla_unabsorb_v_gate_bf16");
    EXPECT_TRUE(p_absorb != nil && p_unabsorb != nil);
    auto b_q = g_ctx.buf(want_q.size() * sizeof(uint16_t));
    auto b_v = g_ctx.buf(want_v.size() * sizeof(uint16_t));
    auto b_v_open = g_ctx.buf(want_v.size() * sizeof(uint16_t));
    auto b_w = kv_b.buffer();
    EXPECT_TRUE(run_pass([&](id<MTLComputeCommandEncoder> enc) {
        encode(enc, p_absorb, {q_b.buffer(), b_w, to_buffer(inv_freq), to_buffer(rope_pair_axes()), to_buffer(thw), b_q},
               AbsorbParams{2u, 3u, 192u, 64u, 256u, 512u, 1u}, MTLSizeMake(heads, T, 1), 128);
        encode(enc, p_unabsorb, {lat.buffer(), b_w, gate.buffer(), b_v},
               UnabsorbParams{2u, 3u, 192u, 256u, 512u, 1u}, MTLSizeMake(heads, T, 1), 256);
        encode(enc, p_unabsorb, {lat.buffer(), b_w, gate.buffer(), b_v_open},
               UnabsorbParams{2u, 3u, 192u, 256u, 512u, 0u}, MTLSizeMake(heads, T, 1), 256);
    }));
    const std::vector<float> got_q = read_bf16(b_q, want_q.size());
    for (size_t th = 0; th < static_cast<size_t>(T) * heads; ++th) {
        EXPECT_TRUE(rel_l2(got_q.data() + th * stride, want_q.data() + th * stride, kv_rank) < kBf16Tol);
        EXPECT_TRUE(rel_l2(got_q.data() + th * stride + kv_rank, want_q.data() + th * stride + kv_rank, rope_dim) < kBf16Tol);
    }
    EXPECT_TRUE(rel_l2(read_bf16(b_v, want_v.size()), want_v) < kBf16Tol);
    EXPECT_TRUE(rel_l2(read_bf16(b_v_open, want_v.size()), want_v_open) < kBf16Tol);
}

/** Computes one attention row over the listed logical positions with the host online-softmax reference. */
static void attention_row_ref(
    const float* q, const std::vector<float>& logical_kv, const std::vector<float>& sink,
    const std::vector<int32_t>& positions, int cur_pos, int heads, int kv_rank, int rope_dim, float scale, float* out) {
    const size_t stride = static_cast<size_t>(kv_rank + rope_dim);
    dref::mla_draft_attention_reuse(
        q, logical_kv.data(), logical_kv.data() + static_cast<size_t>(cur_pos) * stride, sink.data(),
        positions.data(), static_cast<int>(positions.size()), out, 1, heads, cur_pos, kv_rank, rope_dim, scale);
}

static void test_mla_attn_swa_ring_bf16() {
    Rng rng(18);
    const int T = 4, heads = 4, kv_rank = 512, rope_dim = 64, stride = kv_rank + rope_dim;
    const int cap = 640, window = 512, n_slots = 2;
    const std::vector<int32_t> slot = {0, 0, 1, 1};
    const std::vector<int32_t> pos = {698, 699, 511, 512};
    const int last[2] = {699, 512};
    const float scale = 1.0f / 16.0f;
    const std::vector<float> sink = {2.0f, -1.0f, 4.0f, 6.0f};
    const Bf16Tensor q = random_bf16(rng, static_cast<size_t>(T) * heads * stride, -1.0f, 1.0f);
    Bf16Tensor ring = zeros_bf16(static_cast<size_t>(n_slots) * cap * stride);
    std::vector<std::vector<float>> logical(n_slots);
    for (int s = 0; s < n_slots; ++s) {
        const Bf16Tensor kv = random_bf16(rng, static_cast<size_t>(last[s] + 1) * stride, -1.0f, 1.0f);
        logical[s] = kv.f;
        for (int j = 0; j <= last[s]; ++j) {
            std::memcpy(ring.bf.data() + (static_cast<size_t>(s) * cap + j % cap) * stride,
                        kv.bf.data() + static_cast<size_t>(j) * stride, static_cast<size_t>(stride) * sizeof(uint16_t));
        }
    }
    std::vector<float> want(static_cast<size_t>(T) * heads * kv_rank);
    for (int t = 0; t < T; ++t) {
        std::vector<int32_t> visible;
        for (int j = std::max(0, pos[t] + 1 - window); j <= pos[t]; ++j) visible.push_back(j);
        attention_row_ref(q.f.data() + static_cast<size_t>(t) * heads * stride, logical[slot[t]], sink, visible, pos[t],
                          heads, kv_rank, rope_dim, scale, want.data() + static_cast<size_t>(t) * heads * kv_rank);
    }
    auto pso = g_ctx.pso("hy4_mla_attn_swa_bf16");
    EXPECT_TRUE(pso != nil);
    auto out = g_ctx.buf(want.size() * sizeof(uint16_t));
    EXPECT_TRUE(run_pass([&](id<MTLComputeCommandEncoder> enc) {
        encode(enc, pso, {q.buffer(), ring.buffer(), to_buffer(sink), to_buffer(pos), to_buffer(slot), out},
               SwaAttnParams{4u, 4u, 512u, 64u, 640u, 512u, scale}, MTLSizeMake(heads, T, 1), 256);
    }));
    const std::vector<float> got = read_bf16(out, want.size());
    const size_t row = static_cast<size_t>(heads) * kv_rank;
    for (int t = 0; t < T; ++t) EXPECT_TRUE(rel_l2(got.data() + t * row, want.data() + t * row, row) < kBf16Tol);
}

static void test_mla_attn_sparse_and_dense_fp8() {
    Rng rng(19);
    const int T = 3, heads = 4, kv_rank = 512, rope_dim = 64, stride = kv_rank + rope_dim;
    const int cap = 1024, sparse_k = 128, n_slots = 2;
    const std::vector<int32_t> slot = {1, 0, 1};
    const std::vector<int32_t> pos = {900, 127, 901};
    const float scale = 1.0f / 16.0f;
    const std::vector<float> sink = {2.0f, -1.0f, 4.0f, 6.0f};
    const Bf16Tensor q = random_bf16(rng, static_cast<size_t>(T) * heads * stride, -1.0f, 1.0f);
    std::vector<uint8_t> kv_fp8(static_cast<size_t>(n_slots) * cap * stride);
    std::vector<float> kv_scale(static_cast<size_t>(n_slots) * cap * 2u);
    std::vector<std::vector<float>> logical(n_slots, std::vector<float>(static_cast<size_t>(cap) * stride));
    for (int s = 0; s < n_slots; ++s) {
        for (int j = 0; j < cap; ++j) {
            std::vector<float> row = random_f32(rng, kv_rank, -1.0f, 1.0f);
            const std::vector<float> pe = random_f32(rng, rope_dim, -9.0f, 9.0f);
            row.insert(row.end(), pe.begin(), pe.end());
            const size_t phys = static_cast<size_t>(s) * cap + j;
            quantize_kv_row(row.data(), kv_rank, rope_dim, kv_fp8.data() + phys * stride, kv_scale.data() + phys * 2u,
                            logical[s].data() + static_cast<size_t>(j) * stride);
        }
    }
    std::vector<int32_t> topk(static_cast<size_t>(T) * sparse_k, -1);
    std::vector<float> want(static_cast<size_t>(T) * heads * kv_rank);
    for (int t = 0; t < T; ++t) {
        std::vector<int32_t> visible;
        if (pos[t] + 1 > sparse_k) {
            for (int i = 0; i < sparse_k - 2; ++i) {
                topk[static_cast<size_t>(t) * sparse_k + i] = pos[t] - i * 7;
                visible.push_back(pos[t] - i * 7);
            }
        } else {
            for (int j = 0; j <= pos[t]; ++j) visible.push_back(j);
        }
        attention_row_ref(q.f.data() + static_cast<size_t>(t) * heads * stride, logical[slot[t]], sink, visible, pos[t],
                          heads, kv_rank, rope_dim, scale, want.data() + static_cast<size_t>(t) * heads * kv_rank);
    }
    auto pso = g_ctx.pso_const_u32("hy4_mla_attn_sparse_fp8", 0u, 22);
    EXPECT_TRUE(pso != nil);
    auto out = g_ctx.buf(want.size() * sizeof(uint16_t));
    EXPECT_TRUE(run_pass([&](id<MTLComputeCommandEncoder> enc) {
        encode(enc, pso,
               {q.buffer(), to_buffer(kv_fp8), to_buffer(kv_scale), to_buffer(sink), to_buffer(topk), to_buffer(pos), to_buffer(slot), out},
               SparseAttnParams{3u, 4u, 512u, 64u, 1024u, 128u, scale}, MTLSizeMake(heads, T, 1), 256);
    }));
    const std::vector<float> got = read_bf16(out, want.size());
    const size_t row = static_cast<size_t>(heads) * kv_rank;
    for (int t = 0; t < T; ++t) EXPECT_TRUE(rel_l2(got.data() + t * row, want.data() + t * row, row) < kBf16Tol);

    std::vector<uint16_t> kv_bf16;
    for (const auto& rows : logical) {
        for (const float v : rows) kv_bf16.push_back(f32_to_bf16(v));
    }
    auto pso_bf16 = g_ctx.pso_const_u32("hy4_mla_attn_sparse_fp8", 1u, 22);
    EXPECT_TRUE(pso_bf16 != nil);
    EXPECT_TRUE(run_pass([&](id<MTLComputeCommandEncoder> enc) {
        encode(enc, pso_bf16,
               {q.buffer(), to_buffer(kv_bf16), to_buffer(kv_scale), to_buffer(sink), to_buffer(topk), to_buffer(pos), to_buffer(slot), out},
               SparseAttnParams{3u, 4u, 512u, 64u, 1024u, 128u, scale}, MTLSizeMake(heads, T, 1), 256);
    }));
    EXPECT_TRUE(rel_l2(read_bf16(out, want.size()), want) < 0.02);
}

struct AttnStepParams {
    uint32_t rows, heads, rank, stride, kv_cap, window, first_pos, masked, mask_words, group, span;
    float softmax_scale;
};

/** Encodes the weights and the product with the values for all rows of `p` in one step. */
static void encode_attention_step(id<MTLComputeCommandEncoder> enc, AttnStepParams p, const char* type, BufAt q, BufAt keys, BufAt sink, BufAt seen, BufAt out, id<MTLBuffer> listed = nil) {
    const uint32_t end = p.first_pos + p.rows;
    p.group = 128u;
    if (listed == nil) p.span = p.window < p.kv_cap ? (p.window + p.group + 126u) / 64u * 64u : (end + 63u) / 64u * 64u;
    const size_t rows = static_cast<size_t>(p.rows) * p.heads;
    auto weights = g_ctx.buf((rows + 128u) * p.span * 2u), peaks = g_ctx.buf(rows * p.span / 16u), share = g_ctx.buf(rows * 4u);
    std::memset(weights.contents, 0x7E, weights.length);
    const std::string score = "hy4_attn_weights_" + std::to_string(p.stride) + "_" + type, sum = std::string("hy4_attn_values_") + type;
    encode(enc, g_ctx.pso(score.c_str()), {q, keys, sink, seen, weights, peaks, share, listed != nil ? listed : share}, p, MTLSizeMake(p.heads, (p.rows + 63u) / 64u, 1), 128);
    encode(enc, g_ctx.pso(sum.c_str()), {weights, keys, share, out, listed != nil ? listed : share}, p, MTLSizeMake(p.rank / 64u, (p.rows + 127u) / 128u, p.heads), 128);
}

/**
 * Checks attention over the listed keys of row groups against the kernel for single rows. The second group selects more
 * keys than a list holds: the steps must leave its rows alone and hand it to the kernel for single rows.
 */
static void test_listed_keys_match_single_rows() {
    Rng rng(91);
    const uint32_t T = 300, heads = 5, rank = 512, stride = 576, first = 3000, sparse_k = 192, cap = 3328, limit = 1024, words = (first + T + 31u) / 32u;
    const float scale = 1.0f / 16.0f;
    std::vector<uint8_t> kv(static_cast<size_t>(cap) * stride);
    std::vector<float> scales(static_cast<size_t>(cap) * 2u), back(stride);
    for (size_t r = 0; r < cap; ++r) quantize_kv_row(random_f32(rng, stride, -1.0f, 1.0f).data(), rank, 64, kv.data() + r * stride, scales.data() + r * 2u, back.data());
    std::vector<int32_t> pos(T), slot(T, 0), topk(static_cast<size_t>(T) * sparse_k, -1);
    std::iota(pos.begin(), pos.end(), static_cast<int32_t>(first));
    for (uint32_t t = 0; t < T; ++t) {
        const uint32_t step = t / 128u == 1u ? 13u : 2u, count = sparse_k - t % 7u;
        for (uint32_t i = 0; i < count; ++i) topk[static_cast<size_t>(t) * sparse_k + i] = static_cast<int32_t>(first + t - i * step);
    }
    const size_t th = static_cast<size_t>(T) * heads, groups = 3;
    auto b_q = random_bf16(rng, static_cast<size_t>(T + 64u) * heads * stride, -1.0f, 1.0f).buffer();
    auto b_kv = to_buffer(kv), b_scale = to_buffer(scales), b_topk = to_buffer(topk), b_pos = to_buffer(pos), b_slot = to_buffer(slot);
    auto b_sink = to_buffer(std::vector<float>{2.0f, -1.0f, 4.0f, 0.0f, 9.0f}), one = g_ctx.buf(th * rank * 2u), all = g_ctx.buf(th * rank * 2u);
    auto bits = g_ctx.buf(groups * words * 4u), rank_of = g_ctx.buf(groups * words * 4u), list = g_ctx.buf(groups * limit * 4u), found = g_ctx.buf(groups * 4u);
    auto single = g_ctx.buf(groups * 12u), seen = g_ctx.buf(static_cast<size_t>(T) * (limit / 32u) * 4u), rows = g_ctx.buf(groups * limit * stride * 2u);
    std::memset(rows.contents, 0x7E, rows.length);
    std::memset(all.contents, 0x55, all.length);
    const struct { uint32_t rows, group, sparse_k, words, limit, heads, mask_words; } lp{T, 128u, sparse_k, words, limit, heads, limit / 32u};
    EXPECT_TRUE(run_pass([&](id<MTLComputeCommandEncoder> enc) {
        encode(enc, g_ctx.pso_const_u32("hy4_mla_attn_sparse_fp8", 0u, 22), {b_q, b_kv, b_scale, b_sink, b_topk, b_pos, b_slot, one},
               SparseAttnParams{T, heads, rank, 64u, cap, sparse_k, scale}, MTLSizeMake(heads, T, 1), 256);
        encode(enc, g_ctx.pso("hy4_key_lists"), {b_topk, bits, rank_of, list, found, single}, lp, MTLSizeMake(groups, 1, 1), 256);
        encode(enc, g_ctx.pso("hy4_listed_key_mask"), {b_topk, bits, rank_of, seen}, lp, MTLSizeMake(T, 1, 1), 256);
        encode(enc, g_ctx.pso_const_u32("hy4_kv_unpack_listed", 0u, 22), {b_kv, b_scale, list, found, rows}, lp, MTLSizeMake(limit, groups, 1), 32);
        encode_attention_step(enc, AttnStepParams{T, heads, rank, stride, 0u, 0u, 0u, 2u, limit / 32u, 0u, limit, scale}, "half", b_q, rows, b_sink, seen, all, found);
    }));
    const uint32_t* counts = static_cast<const uint32_t*>(found.contents);
    const uint32_t* direct = static_cast<const uint32_t*>(single.contents);
    const int32_t* listed = static_cast<const int32_t*>(list.contents);
    for (uint32_t g = 0; g < groups; ++g) {
        std::vector<int32_t> want;
        for (size_t i = static_cast<size_t>(g) * 128u * sparse_k; i < std::min<size_t>(T, (g + 1u) * 128u) * sparse_k; ++i) {
            if (topk[i] >= 0) want.push_back(topk[i]);
        }
        std::sort(want.begin(), want.end());
        want.erase(std::unique(want.begin(), want.end()), want.end());
        EXPECT_TRUE(counts[g] == want.size());
        EXPECT_TRUE((want.size() > limit) == (g == 1u));
        EXPECT_TRUE(std::equal(want.begin(), want.begin() + static_cast<long>(std::min<size_t>(want.size(), limit)), listed + g * limit));
        EXPECT_TRUE(direct[g * 3u] == (g == 1u ? heads : 0u) && direct[g * 3u + 1u] == std::min(128u, T - g * 128u) && direct[g * 3u + 2u] == 1u);
    }
    const std::vector<float> want = read_bf16(one, th * rank), got = read_bf16(all, th * rank);
    const uint16_t* raw = static_cast<const uint16_t*>(all.contents);
    double worst = 0.0;
    bool untouched = true;
    for (size_t i = 0; i < th; ++i) {
        if (i / heads / 128u == 1u) untouched = untouched && std::all_of(raw + i * rank, raw + (i + 1u) * rank, [](uint16_t v) { return v == 0x5555u; });
        else worst = std::max(worst, rel_l2(got.data() + i * rank, want.data() + i * rank, rank));
    }
    printf("  listed keys: worst head row %.2e\n", worst);
    EXPECT_TRUE(untouched);
    EXPECT_TRUE(worst < 6.0e-3);
}

/** Checks the two attention steps against FP64 for a rank, stride and head count of another model. */
static void test_attention_steps_match_fp64() {
    Rng rng(77);
    const uint32_t T = 150, heads = 3, rank = 256, stride = 320, first = 700, cap = 896;
    const float scale = 0.05f;
    const Bf16Tensor q = random_bf16(rng, static_cast<size_t>(T + 64u) * heads * stride, -1.0f, 1.0f);
    const std::vector<float> keys = random_f32(rng, static_cast<size_t>(cap) * stride, -1.0f, 1.0f), sink = {0.0f, 2.0f, -3.0f};
    std::vector<__fp16> half_keys(keys.begin(), keys.end());
    auto b_q = q.buffer(), b_keys = to_buffer(half_keys), b_sink = to_buffer(sink), seen = g_ctx.buf(4), out = g_ctx.buf(static_cast<size_t>(T) * heads * rank * 2u);
    EXPECT_TRUE(run_pass([&](id<MTLComputeCommandEncoder> enc) {
        encode_attention_step(enc, AttnStepParams{T, heads, rank, stride, cap, cap, first, 0u, 0u, 0u, 0u, scale}, "half", b_q, b_keys, b_sink, seen, out);
    }));
    const std::vector<float> query = read_bf16(b_q, static_cast<size_t>(T) * heads * stride);
    std::vector<float> want(static_cast<size_t>(T) * heads * rank);
    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t h = 0; h < heads; ++h) {
            const size_t row = static_cast<size_t>(t) * heads + h;
            std::vector<double> weight(first + t + 1u), sum(rank, 0.0);
            double total = std::exp(static_cast<double>(sink[h]));
            for (size_t k = 0; k < weight.size(); ++k) {
                double dot = 0.0;
                for (uint32_t d = 0; d < stride; ++d) dot += static_cast<double>(query[row * stride + d]) * static_cast<double>(half_keys[k * stride + d]);
                weight[k] = std::exp(dot * static_cast<double>(scale));
                total += weight[k];
            }
            for (size_t k = 0; k < weight.size(); ++k) {
                for (uint32_t d = 0; d < rank; ++d) sum[d] += weight[k] / total * static_cast<double>(half_keys[k * stride + d]);
            }
            for (uint32_t d = 0; d < rank; ++d) want[row * rank + d] = static_cast<float>(sum[d]);
        }
    }
    const double error = rel_l2(read_bf16(out, want.size()), want);
    printf("  attention steps against FP64: %.2e\n", error);
    EXPECT_TRUE(error < 3.0e-3);
}

/**
 * Checks the kernels that take many rows at once against the kernels for single rows, for both head counts of the model and
 * up to the last position the full cache kernels serve, and that a row's bits do not depend on its slot.
 */
static void test_mla_tiles_match_single_rows() {
    Rng rng(65);
    const uint32_t stride = 576, rank = 512, nope = 192, v_dim = 256;
    const float scale = 1.0f / 16.0f;
    const std::vector<float> inv_freq = rope_inv_freq(1.0e7f, 64);
    struct Case { uint32_t T, first, heads; };
    for (const Case c : {Case{45, 0, 8}, Case{17, 1500, 64}, Case{1024, 1100, 8}, Case{1000, 7192, 32}, Case{33, 8159, 64}}) {
        const uint32_t T = c.T, heads = c.heads, end = c.first + T, ring_cap = 1536, cap = 8192, sparse_k = 1536, words = 256;
        std::vector<float> sink;
        for (uint32_t h = 0; h < heads; ++h) sink.push_back(std::vector<float>{2.0f, -1.0f, 4.0f, 6.0f, 0.0f, 1.0f, -3.0f, 9.0f}[h % 8u]);
        const size_t slot_rows = static_cast<size_t>(cap) + 64u, th = static_cast<size_t>(T) * heads;
        std::vector<int32_t> pos(T), slot(T, 0), thw;
        std::iota(pos.begin(), pos.end(), static_cast<int32_t>(c.first));
        for (const int32_t p : pos) thw.insert(thw.end(), 3u, p);
        const auto near = [&](id<MTLBuffer> a, id<MTLBuffer> b, size_t row, const char* what) {
            const std::vector<float> want = read_bf16(a, th * row), got = read_bf16(b, th * row);
            double worst = 0.0;
            for (size_t i = 0; i < th; ++i) worst = std::max(worst, rel_l2(got.data() + i * row, want.data() + i * row, row));
            printf("  %s, %u rows from %u: worst head row %.2e\n", what, T, c.first, worst);
            return worst < 6.0e-3;
        };
        const auto pad = [&](size_t row) { return random_bf16(rng, (th + 64u * heads) * row, -1.0f, 1.0f); };
        const Bf16Tensor q_b = pad(nope + 64u), lat = pad(rank), gate = pad(v_dim), q = pad(stride);
        auto b_w = random_bf16(rng, static_cast<size_t>(heads) * (nope + v_dim) * rank, -0.1f, 0.1f).buffer();
        auto b_freq = to_buffer(inv_freq), b_axes = to_buffer(rope_pair_axes()), b_thw = to_buffer(thw), b_pos = to_buffer(pos), b_slot = to_buffer(slot);
        auto b_sink = to_buffer(sink), b_q = q.buffer(), b_lat = lat.buffer(), b_gate = gate.buffer();
        const auto out = [&](size_t row) { return g_ctx.buf(th * row * 2u); };
        auto one_q = out(stride), all_q = out(stride), one_v = out(v_dim), all_v = out(v_dim);
        const uint32_t tiles = (T + 31u) / 32u;
        const AbsorbParams ap{T, heads, nope, 64u, v_dim, rank, 1u};
        const UnabsorbParams up{T, heads, nope, v_dim, rank, 1u};
        EXPECT_TRUE(run_pass([&](id<MTLComputeCommandEncoder> enc) {
            encode(enc, g_ctx.pso("hy4_mla_absorb_q_rope_bf16"), {q_b.buffer(), b_w, b_freq, b_axes, b_thw, one_q}, ap, MTLSizeMake(heads, T, 1), 128);
            encode(enc, g_ctx.pso("hy4_mla_absorb_tile_bf16"), {q_b.buffer(), b_w, b_freq, b_axes, b_thw, all_q}, ap, MTLSizeMake(heads, tiles, 1), 128);
            encode(enc, g_ctx.pso("hy4_mla_unabsorb_v_gate_bf16"), {b_lat, b_w, b_gate, one_v}, up, MTLSizeMake(heads, T, 1), 256);
            encode(enc, g_ctx.pso("hy4_mla_unabsorb_tile_bf16"), {b_lat, b_w, b_gate, all_v}, up, MTLSizeMake(heads, tiles, v_dim / 64u), 128);
        }));
        EXPECT_TRUE(near(one_q, all_q, stride, "absorb") && near(one_v, all_v, v_dim, "unabsorb"));

        const size_t ring_bytes = static_cast<size_t>(ring_cap) * stride * 2u;
        const Bf16Tensor ring_rows = random_bf16(rng, static_cast<size_t>(ring_cap) * stride, -1.0f, 1.0f);
        std::vector<uint16_t> ring(ring_rows.bf);
        ring.insert(ring.end(), ring_rows.bf.begin(), ring_rows.bf.end());
        ring.insert(ring.end(), 64u * stride, 0x7FC0u);
        auto b_ring = to_buffer(ring);
        id<MTLBuffer> all_swa[2] = {out(rank), out(rank)};
        auto one_swa = out(rank);
        EXPECT_TRUE(run_pass([&](id<MTLComputeCommandEncoder> enc) {
            encode(enc, g_ctx.pso("hy4_mla_attn_swa_bf16"), {b_q, b_ring, b_sink, b_pos, b_slot, one_swa},
                   SwaAttnParams{T, heads, rank, 64u, ring_cap, 512u, scale}, MTLSizeMake(heads, T, 1), 256);
            for (size_t s = 0; s < 2u; ++s) {
                encode_attention_step(enc, AttnStepParams{T, heads, rank, stride, ring_cap, 512u, c.first, 0u, 0u, 0u, 0u, scale},
                                      "bf16", b_q, {b_ring, s * ring_bytes}, b_sink, b_sink, all_swa[s]);
            }
        }));
        EXPECT_TRUE(near(one_swa, all_swa[0], rank, "sliding window"));
        EXPECT_TRUE(std::memcmp(all_swa[0].contents, all_swa[1].contents, th * rank * 2u) == 0);

        std::vector<uint8_t> kv(slot_rows * 2u * stride);
        std::vector<float> scales(slot_rows * 4u);
        std::vector<uint16_t> kv_bf16(slot_rows * 2u * stride);
        for (size_t r = 0; r < slot_rows; ++r) {
            const std::vector<float> row = random_f32(rng, stride, -1.0f, 1.0f);
            std::vector<float> back(stride);
            for (const size_t at : {r, r + slot_rows}) {
                quantize_kv_row(row.data(), rank, 64, kv.data() + at * stride, scales.data() + at * 2u, back.data());
                for (size_t d = 0; d < stride; ++d) kv_bf16[at * stride + d] = f32_to_bf16(row[d]);
            }
        }
        std::vector<int32_t> topk(static_cast<size_t>(T) * sparse_k, -1);
        for (uint32_t t = 0; t < T; ++t) {
            for (int32_t i = 0; i < static_cast<int32_t>(sparse_k) && pos[t] - i - i / 3 >= 0; ++i) topk[static_cast<size_t>(t) * sparse_k + i] = pos[t] - i - i / 3;
        }
        auto b_scale = to_buffer(scales), b_topk = to_buffer(topk);
        for (const uint32_t bf16 : {0u, 1u}) {
            const size_t row_bytes = stride * (bf16 != 0u ? 2u : 1u);
            auto b_kv = bf16 != 0u ? to_buffer(kv_bf16) : to_buffer(kv), one = out(rank);
            id<MTLBuffer> all[2] = {out(rank), out(rank)};
            EXPECT_TRUE(run_pass([&](id<MTLComputeCommandEncoder> enc) {
                encode(enc, g_ctx.pso_const_u32("hy4_mla_attn_sparse_fp8", bf16, 22), {b_q, b_kv, b_scale, b_sink, b_topk, b_pos, b_slot, one},
                       SparseAttnParams{T, heads, rank, 64u, static_cast<uint32_t>(slot_rows), sparse_k, scale}, MTLSizeMake(heads, T, 1), 256);
            }));
            for (size_t s = 0; s < 2u; ++s) {
                auto b_rows = g_ctx.buf(slot_rows * stride * 2u), b_seen = g_ctx.buf(static_cast<size_t>(T) * words * 4u);
                EXPECT_TRUE(run_pass([&](id<MTLComputeCommandEncoder> enc) {
                    encode(enc, g_ctx.pso_const_u32("hy4_kv_unpack_half", bf16, 22),
                           {{b_kv, s * slot_rows * row_bytes}, {b_scale, s * slot_rows * 8u}, b_rows}, end, MTLSizeMake(end, 1, 1), 32);
                    struct { uint32_t rows, sparse_k, words, first_pos; } mask{T, sparse_k, words, c.first};
                    encode(enc, g_ctx.pso("hy4_selected_key_mask"), {b_topk, b_seen}, mask, MTLSizeMake(T, 1, 1), 256);
                    encode_attention_step(enc, AttnStepParams{T, heads, rank, stride, cap, cap, c.first, 1u, words, 0u, 0u, scale},
                                          "half", b_q, b_rows, b_sink, b_seen, all[s]);
                }));
            }
            EXPECT_TRUE(near(one, all[0], rank, bf16 != 0u ? "selected keys, BF16 cache" : "selected keys"));
            EXPECT_TRUE(std::memcmp(all[0].contents, all[1].contents, th * rank * 2u) == 0);
        }
    }
}

/** Pools a completed group and rotates the last 64 values of its key at the position of the group's first token. */
static void test_indexpool_token_key_and_gated_pool() {
    Rng rng(20);
    const int T = 5, R = 4, D = 128, token_cap = 16, max_groups = 64, n_slots = 2;
    const std::vector<int32_t> slot = {0, 0, 1, 1, 1};
    const std::vector<int32_t> pos = {38, 39, 16, 17, 18};
    const std::vector<int32_t> group_thw = {30, 32, 35, 30, 32, 35, 16, 16, 16, 16, 16, 16, 16, 16, 16};
    const std::vector<float> inv_freq = rope_inv_freq(1.0e7f, 64);
    const Bf16Tensor raw_k = random_bf16(rng, static_cast<size_t>(T) * D, -2.0f, 2.0f);
    const Bf16Tensor token_norm = random_bf16(rng, D, 0.5f, 1.5f);
    Bf16Tensor ring = random_bf16(rng, static_cast<size_t>(n_slots) * token_cap * D, -1.0f, 1.0f);
    const std::vector<float> wv = random_f32(rng, D * D, -0.2f, 0.2f);
    const std::vector<float> wg = random_f32(rng, D * D, -0.2f, 0.2f);
    const std::vector<float> ape = random_f32(rng, R * D, -1.0f, 1.0f);
    const std::vector<float> key_norm = random_f32(rng, D, 0.5f, 1.5f);

    std::vector<float> want_ring = ring.f;
    for (int t = 0; t < T; ++t) {
        dref::rmsnorm_f32(raw_k.f.data() + static_cast<size_t>(t) * D, token_norm.f.data(),
                          want_ring.data() + (static_cast<size_t>(slot[t]) * token_cap + pos[t] % token_cap) * D, D, kNormEps);
    }
    std::vector<float> val_gate(static_cast<size_t>(R) * 2 * D), want_key(D);
    for (int r = 0; r < R; ++r) {
        const float* tk = want_ring.data() + static_cast<size_t>((36 + r) % token_cap) * D;
        for (int d = 0; d < D; ++d) {
            double v = 0.0, g = 0.0;
            for (int j = 0; j < D; ++j) {
                v += static_cast<double>(tk[j]) * wv[static_cast<size_t>(d) * D + j];
                g += static_cast<double>(tk[j]) * wg[static_cast<size_t>(d) * D + j];
            }
            val_gate[static_cast<size_t>(r) * 2 * D + d] = static_cast<float>(v);
            val_gate[static_cast<size_t>(r) * 2 * D + D + d] = static_cast<float>(g);
        }
    }
    ref::indexpool_gated_pool(val_gate.data(), ape.data(), key_norm.data(), want_key.data(), R, D, kNormEps);
    const std::vector<float> unrotated = want_key;
    rope_ref(unrotated.data() + 64, inv_freq, group_thw.data() + 3, true, want_key.data() + 64);

    auto p_token = g_ctx.pso("hy4_indexpool_token_k_bf16");
    auto p_pool = g_ctx.pso("hy4_indexpool_gated_pool_bf16");
    EXPECT_TRUE(p_token != nil && p_pool != nil);
    auto b_ring = ring.buffer();
    auto b_pos = to_buffer(pos);
    auto b_slot = to_buffer(slot);
    const size_t pool_elems = static_cast<size_t>(n_slots) * max_groups * D;
    auto b_pool = to_buffer(std::vector<uint16_t>(pool_elems, 0x5A5Au));
    EXPECT_TRUE(run_pass([&](id<MTLComputeCommandEncoder> enc) {
        encode(enc, p_token, {raw_k.buffer(), token_norm.buffer(), b_pos, b_slot, b_ring},
               IdxTokenParams{5u, 128u, 16u, kNormEps}, MTLSizeMake(T, 1, 1), 32);
        encode(enc, p_pool, {b_ring, to_buffer(wv), to_buffer(wg), to_buffer(ape), to_buffer(key_norm), to_buffer(inv_freq),
                             to_buffer(rope_pair_axes()), to_buffer(group_thw), b_pos, b_slot, b_pool},
               IdxPoolParams{5u, 4u, 128u, 64u, 16u, 64u, kNormEps}, MTLSizeMake(T, 1, 1), 128);
    }));
    EXPECT_TRUE(rel_l2(read_bf16(b_ring, want_ring.size()), want_ring) < kBf16Tol);
    const std::vector<float> got_pool = read_bf16(b_pool, pool_elems);
    EXPECT_TRUE(rel_l2(got_pool.data() + static_cast<size_t>(9) * D, want_key.data(), D) < 2.0 * kBf16Tol);
    const uint16_t* raw_pool = static_cast<const uint16_t*>(b_pool.contents);
    for (size_t i = 0; i < pool_elems; ++i) {
        if (i / D != 9u) EXPECT_TRUE(raw_pool[i] == 0x5A5Au);
    }
}

static void test_indexpool_query_rope() {
    Rng rng(46);
    const int T = 2, heads = 16, D = 128;
    const std::vector<int32_t> thw = {262143, 262143, 262143, 40, 43, 51};
    const std::vector<float> inv_freq = rope_inv_freq(1.0e7f, 64);
    const Bf16Tensor q = random_bf16(rng, static_cast<size_t>(T) * heads * D, -1.0f, 1.0f);
    std::vector<float> want = q.f;
    for (int row = 0; row < T * heads; ++row) {
        const size_t o = static_cast<size_t>(row) * D + 64;
        rope_ref(q.f.data() + o, inv_freq, thw.data() + 3 * (row / heads), true, want.data() + o);
    }
    auto pso = g_ctx.pso("hy4_indexpool_q_rope_bf16");
    EXPECT_TRUE(pso != nil);
    auto out = q.buffer();
    EXPECT_TRUE(run_pass([&](id<MTLComputeCommandEncoder> enc) {
        encode(enc, pso, {out, to_buffer(inv_freq), to_buffer(rope_pair_axes()), to_buffer(thw)}, IdxRopeParams{2u, 16u, 128u, 64u},
               MTLSizeMake(heads, T, 1), 32);
    }));
    const std::vector<float> got = read_bf16(out, want.size());
    for (int t = 0; t < T; ++t) {
        const size_t o = static_cast<size_t>(t) * heads * D;
        EXPECT_TRUE(rel_l2(got.data() + o, want.data() + o, static_cast<size_t>(heads) * D) < kBf16Tol);
    }
}

/** Selects IndexPool candidates: the query's own group up to the query, then the best earlier groups, ties to the lowest index. */
static std::vector<int32_t> candidate_ref(const float* scores, int cur_pos, int R, int candidate_topk) {
    const int full = cur_pos / R;
    std::vector<int32_t> out;
    for (int p = full * R; p <= cur_pos; ++p) out.push_back(p);
    const int want = std::min(full, candidate_topk / R - 1);
    std::vector<int> order(static_cast<size_t>(full));
    std::iota(order.begin(), order.end(), 0);
    std::partial_sort(order.begin(), order.begin() + want, order.end(), [&](int a, int b) {
        return scores[a] != scores[b] ? scores[a] > scores[b] : a < b;
    });
    for (int k = 0; k < want; ++k) {
        for (int r = 0; r < R; ++r) out.push_back(order[static_cast<size_t>(k)] * R + r);
    }
    out.resize(static_cast<size_t>(candidate_topk), -1);
    std::sort(out.begin(), out.end());
    return out;
}

static void test_indexpool_score() {
    Rng rng(21);
    const int T = 3, heads = 16, D = 128, R = 4, max_groups = 700, n_slots = 2;
    const std::vector<int32_t> slot = {1, 0, 1};
    const std::vector<int32_t> pos = {2799, 1203, 2};
    const Bf16Tensor idx_q = random_bf16(rng, static_cast<size_t>(T) * heads * D, -1.0f, 1.0f);
    const Bf16Tensor idx_w = random_bf16(rng, static_cast<size_t>(T) * heads, -1.0f, 1.0f);
    const Bf16Tensor pool = random_bf16(rng, static_cast<size_t>(n_slots) * max_groups * D, -1.0f, 1.0f);
    auto pso = g_ctx.pso("hy4_indexpool_score_f32");
    EXPECT_TRUE(pso != nil);
    auto out = g_ctx.buf(static_cast<size_t>(T) * max_groups * sizeof(float));
    EXPECT_TRUE(run_pass([&](id<MTLComputeCommandEncoder> enc) {
        encode(enc, pso, {idx_q.buffer(), idx_w.buffer(), pool.buffer(), to_buffer(pos), to_buffer(slot), out},
               IdxScoreParams{3u, 16u, 128u, 4u, 700u}, MTLSizeMake((max_groups + 255) / 256, T, 1), 256);
    }));
    const std::vector<float> got = read_f32(out, static_cast<size_t>(T) * max_groups);
    for (int t = 0; t < T; ++t) {
        const int full = pos[t] / R;
        std::vector<float> want(static_cast<size_t>(full));
        for (int g = 0; g < full; ++g) {
            const float* key = pool.f.data() + (static_cast<size_t>(slot[t]) * max_groups + g) * D;
            double total = 0.0;
            for (int h = 0; h < heads; ++h) {
                const float* qh = idx_q.f.data() + (static_cast<size_t>(t) * heads + h) * D;
                double dot = 0.0;
                for (int d = 0; d < D; ++d) dot += static_cast<double>(qh[d]) * key[d];
                total += idx_w.f[static_cast<size_t>(t) * heads + h] * std::max(dot, 0.0);
            }
            want[static_cast<size_t>(g)] = static_cast<float>(total);
        }
        if (full > 0) EXPECT_TRUE(rel_l2(got.data() + static_cast<size_t>(t) * max_groups, want.data(), want.size()) < 1e-4);
    }
}

static void test_indexpool_topk_select_full_context() {
    Rng rng(22);
    const int T = 5, R = 4, candidate_topk = 2048, max_groups = 65536;
    const std::vector<int32_t> pos = {262143, 262141, 200000, 9000, 2051};
    std::vector<float> scores = random_f32(rng, static_cast<size_t>(T) * max_groups, -5.0f, 5.0f);
    std::fill(scores.begin() + 2 * static_cast<size_t>(max_groups), scores.begin() + 3 * static_cast<size_t>(max_groups), 0.0f);
    for (int g = 0; g < max_groups; ++g) {
        float& s = scores[3 * static_cast<size_t>(max_groups) + g];
        s = std::floor(s);
    }
    scores[65535] = -100.0f;
    const std::vector<float> input = scores;
    auto pso = g_ctx.pso("hy4_indexpool_topk_select");
    EXPECT_TRUE(pso != nil);
    auto out = g_ctx.buf(static_cast<size_t>(T) * candidate_topk * sizeof(int32_t));
    EXPECT_TRUE(run_pass([&](id<MTLComputeCommandEncoder> enc) {
        encode(enc, pso, {to_buffer(scores), to_buffer(pos), out}, IdxTopkParams{5u, 4u, 2048u, 65536u},
               MTLSizeMake(T, 1, 1), pso.maxTotalThreadsPerThreadgroup);
    }));
    const int32_t* raw = static_cast<const int32_t*>(out.contents);
    for (int t = 0; t < T; ++t) {
        std::vector<int32_t> got(raw + static_cast<size_t>(t) * candidate_topk, raw + static_cast<size_t>(t + 1) * candidate_topk);
        std::sort(got.begin(), got.end());
        EXPECT_TRUE(got == candidate_ref(input.data() + static_cast<size_t>(t) * max_groups, pos[t], R, candidate_topk));
    }
}

/** Runs the IndexPool kernels on the inputs of the upstream golden run and compares keys, query and selection. */
static void test_indexpool_matches_upstream() {
    namespace gold = hy4_indexpool_golden;
    const int T = gold::kTokens, W = gold::kWidth, H = gold::kHeads, D = gold::kDim, R = gold::kRatio, groups = T / R;
    const auto random = [](uint64_t seed, int n) {
        std::vector<float> v(static_cast<size_t>(n));
        for (auto& x : v) {
            seed = seed * 48271u % 2147483647u;
            x = static_cast<float>((static_cast<int>(seed % 2001u) - 1000) / 1000.0);
        }
        return v;
    };
    const auto project = [&](const std::vector<float>& w, const std::vector<float>& x, int rows) {
        Bf16Tensor y;
        for (int t = 0; t < T; ++t) {
            for (int r = 0; r < rows; ++r) {
                double acc = 0.0;
                for (int c = 0; c < W; ++c) acc += static_cast<double>(w[static_cast<size_t>(r * W + c)]) * x[static_cast<size_t>(t * W + c)];
                y.bf.push_back(f32_to_bf16(static_cast<float>(acc)));
                y.f.push_back(bf16_to_f32(y.bf.back()));
            }
        }
        return y;
    };
    const auto rounded = [](const std::vector<float>& v) {
        std::vector<uint16_t> out;
        for (const float x : v) out.push_back(f32_to_bf16(x));
        return out;
    };
    auto head_w = random(4, H * W), gate_w = random(6, D * D), hidden = random(9, T * W);
    for (auto& x : head_w) x = std::fabs(x);
    for (auto& x : hidden) x = std::fabs(x);
    for (auto& x : gate_w) x *= 0.1f;
    const Bf16Tensor raw_k = project(random(2, D * W), hidden, D), raw_q = project(random(1, H * D * W), random(10, T * W), H * D);
    const Bf16Tensor weights = project(head_w, hidden, H);
    auto p_token = g_ctx.pso("hy4_indexpool_token_k_bf16"), p_pool = g_ctx.pso("hy4_indexpool_gated_pool_bf16");
    auto p_rope = g_ctx.pso("hy4_indexpool_q_rope_bf16"), p_score = g_ctx.pso("hy4_indexpool_score_f32");
    auto p_select = g_ctx.pso("hy4_indexpool_topk_select");
    EXPECT_TRUE(p_token != nil && p_pool != nil && p_rope != nil && p_score != nil && p_select != nil);
    const uint32_t ut = static_cast<uint32_t>(T), uh = static_cast<uint32_t>(H), ud = static_cast<uint32_t>(D), ur = static_cast<uint32_t>(R);
    const uint32_t ug = static_cast<uint32_t>(groups), rope_dim = static_cast<uint32_t>(gold::kRopeDim), budget = static_cast<uint32_t>(gold::kBudget);
    int swapped = 0;
    for (const bool shifted : {false, true}) {
        std::vector<int32_t> pos(static_cast<size_t>(T)), slot(static_cast<size_t>(T), 0), thw, group_thw;
        std::iota(pos.begin(), pos.end(), 0);
        const auto rope_pos = [shifted](int t) { return shifted && t >= 21 ? t + 3001 : t; };
        for (int t = 0; t < T; ++t) {
            thw.insert(thw.end(), 3u, rope_pos(t));
            group_thw.insert(group_thw.end(), 3u, rope_pos(t / R * R));
        }
        auto b_pos = to_buffer(pos), b_slot = to_buffer(slot), b_freq = to_buffer(rope_inv_freq(gold::kTheta, gold::kRopeDim));
        auto b_axes = to_buffer(rope_pair_axes()), b_q = raw_q.buffer();
        auto b_ring = g_ctx.buf(static_cast<size_t>(T * D) * 2u), b_pool = g_ctx.buf(static_cast<size_t>(groups * D) * 2u);
        auto b_scores = g_ctx.buf(static_cast<size_t>(T * groups) * 4u), b_out = g_ctx.buf(static_cast<size_t>(T) * budget * 4u);
        EXPECT_TRUE(run_pass([&](id<MTLComputeCommandEncoder> enc) {
            encode(enc, p_token, {raw_k.buffer(), to_buffer(rounded(random(3, D))), b_pos, b_slot, b_ring},
                   IdxTokenParams{ut, ud, ut, gold::kEps}, MTLSizeMake(ut, 1, 1), 32);
            encode(enc, p_pool, {b_ring, to_buffer(random(5, D * D)), to_buffer(gate_w), to_buffer(random(7, R * D)), to_buffer(random(8, D)),
                                 b_freq, b_axes, to_buffer(group_thw), b_pos, b_slot, b_pool},
                   IdxPoolParams{ut, ur, ud, rope_dim, ut, ug, gold::kEps}, MTLSizeMake(ut, 1, 1), 128);
            encode(enc, p_rope, {b_q, b_freq, b_axes, to_buffer(thw)}, IdxRopeParams{ut, uh, ud, rope_dim}, MTLSizeMake(uh, ut, 1), 32);
            encode(enc, p_score, {b_q, weights.buffer(), b_pool, b_pos, b_slot, b_scores}, IdxScoreParams{ut, uh, ud, ur, ug}, MTLSizeMake(1, ut, 1), 256);
        }));
        const std::vector<float> scores = read_f32(b_scores, static_cast<size_t>(T * groups));
        EXPECT_TRUE(run_pass([&](id<MTLComputeCommandEncoder> enc) {
            encode(enc, p_select, {b_scores, b_pos, b_out}, IdxTopkParams{ut, ur, budget, ug}, MTLSizeMake(ut, 1, 1),
                   p_select.maxTotalThreadsPerThreadgroup);
        }));
        const std::vector<float> keys = read_bf16(b_pool, static_cast<size_t>(groups * D)), q = read_bf16(b_q, static_cast<size_t>(T * H * D));
        for (int i = 0; i < 3; ++i) {
            EXPECT_TRUE(rel_l2(&keys[static_cast<size_t>(gold::kGroups[i] * D)], (shifted ? gold::kShiftedKeys : gold::kTextKeys) + i * D, static_cast<size_t>(D)) < 2.0 * kBf16Tol);
        }
        EXPECT_TRUE(rel_l2(&q[static_cast<size_t>((T - 1) * H * D)], shifted ? gold::kShiftedQuery : gold::kTextQuery, static_cast<size_t>(D)) < kBf16Tol);
        const int32_t* ids = static_cast<const int32_t*>(b_out.contents);
        for (int t = 0; t < T; ++t) {
            const auto set_of = [&](const int32_t* row) {
                std::vector<int32_t> v(row, row + budget);
                v.erase(std::remove(v.begin(), v.end(), -1), v.end());
                std::sort(v.begin(), v.end());
                return v;
            };
            const auto got = set_of(ids + static_cast<size_t>(t) * budget), want = set_of((shifted ? gold::kShiftedIndices : gold::kTextIndices)[t]);
            if (got == want) continue;
            std::vector<int32_t> added, missed;
            std::set_difference(got.begin(), got.end(), want.begin(), want.end(), std::back_inserter(added));
            std::set_difference(want.begin(), want.end(), got.begin(), got.end(), std::back_inserter(missed));
            EXPECT_TRUE(added.size() == static_cast<size_t>(R) && missed.size() == added.size());
            if (added.empty() || missed.empty()) continue;
            const float* row = &scores[static_cast<size_t>(t * groups)];
            const float a = row[added.front() / R], b = row[missed.front() / R];
            EXPECT_TRUE(added.front() / R != t / R && missed.front() / R != t / R && std::fabs(a - b) <= std::max(std::fabs(a), std::fabs(b)) / 128.0f);
            ++swapped;
        }
    }
    printf("  IndexPool: %d of %d selections swap two groups within two BF16 roundings\n", swapped, 2 * T);
    EXPECT_TRUE(swapped <= 3);
}

static void test_latent_moe_route() {
    Rng rng(23);
    const int T = 3, E = 512, K = 16;
    std::vector<float> logits = random_f32(rng, static_cast<size_t>(T) * E, -6.0f, 6.0f);
    std::vector<float> bias = random_f32(rng, E, -0.3f, 0.3f);
    for (int e = 100; e < 140; ++e) {
        logits[static_cast<size_t>(E) + e] = 7.0f;
        bias[static_cast<size_t>(e)] = 0.35f;
    }
    std::vector<int32_t> want_ids(static_cast<size_t>(T) * K);
    std::vector<float> want_w(want_ids.size());
    ref::latent_moe_route(logits.data(), bias.data(), want_ids.data(), want_w.data(), T, E, K, 3.998f);
    EXPECT_TRUE(want_ids[K] == 100 && want_ids[2 * K - 1] == 115);
    auto pso = g_ctx.pso("hy4_latent_moe_route_f32");
    EXPECT_TRUE(pso != nil);
    auto b_ids = g_ctx.buf(want_ids.size() * sizeof(int32_t));
    auto b_w = g_ctx.buf(want_w.size() * sizeof(float));
    EXPECT_TRUE(run_pass([&](id<MTLComputeCommandEncoder> enc) {
        encode(enc, pso, {to_buffer(logits), to_buffer(bias), b_ids, b_w}, RouteParams{3u, 512u, 16u, 1u, 3.998f},
               MTLSizeMake(T, 1, 1), 256);
    }));
    EXPECT_TRUE(std::memcmp(b_ids.contents, want_ids.data(), want_ids.size() * sizeof(int32_t)) == 0);
    EXPECT_TRUE(rel_l2(read_f32(b_w, want_w.size()), want_w) < 1e-5);
}

/** Random FITQ2 experts using the checkpoint's `gate_up` fq2p5 and `down` fq3 / fq3p5 codes with `rot_out = 1`. */
struct Fitq2Experts {
    uint32_t D = 0, inter = 0;
    std::vector<ink::Qwen4FitqExpertDesc> descs;
    std::vector<uint32_t> gu_streams, dn_streams, gu_signs, dn_signs;
    std::vector<uint16_t> gu_srow, dn_srow;
    std::vector<std::vector<float>> gu_w, dn_w;
};

static Fitq2Experts make_experts(Rng& rng, uint32_t D, uint32_t inter, const std::vector<const char*>& down_codes) {
    Fitq2Experts x;
    x.D = D;
    x.inter = inter;
    x.gu_signs.resize(D / 32u);
    x.dn_signs.resize(inter / 32u);
    for (auto& w : x.gu_signs) w = rng.bits();
    for (auto& w : x.dn_signs) w = rng.bits();
    auto add = [&](const char* code_name, uint32_t N, uint32_t K, const std::vector<uint32_t>& signs,
                   std::vector<uint32_t>& streams, std::vector<uint16_t>& srow, std::vector<float>& dense) {
        const ink::fitq2::Fitq2CodeDesc code = ink::fitq2::lookup(code_name);
        const size_t bytes = ink::fitq2::packed_stream_bytes(code, N, K);
        const size_t first_word = streams.size();
        for (size_t i = 0; i < bytes / 4u; ++i) streams.push_back(rng.bits());
        std::vector<float> scale(N);
        for (uint32_t r = 0; r < N; ++r) {
            srow.push_back(ink::fitq2::f32_to_f16(rng.uniform(0.05f, 0.2f)));
            scale[r] = ink::fitq2::f16_to_f32(srow.back());
        }
        dense.resize(static_cast<size_t>(N) * K);
        ink::fitq2::reconstruct_unrotated_f32(
            code, reinterpret_cast<const uint8_t*>(streams.data() + first_word), bytes, scale.data(), scale.size(), N, K,
            128u, signs.data(), signs.size(), 1u, nullptr, 0u, dense.data(), dense.size());
    };
    for (const char* down_code : down_codes) {
        ink::Qwen4FitqExpertDesc d{};
        d.gu_streams_off = x.gu_streams.size();
        d.gu_srow_off = x.gu_srow.size();
        d.dn_streams_off = x.dn_streams.size();
        d.dn_srow_off = x.dn_srow.size();
        const ink::fitq2::Fitq2CodeDesc gc = ink::fitq2::lookup("fq2p5");
        const ink::fitq2::Fitq2CodeDesc dc = ink::fitq2::lookup(down_code);
        d.gu_code_id = static_cast<uint32_t>(ink::fitq2::code_index_by_id(gc.code_id));
        d.gu_W = static_cast<uint32_t>(gc.words());
        d.gu_unit = gc.unit_f32();
        d.gu_centre = gc.centre;
        d.dn_code_id = static_cast<uint32_t>(ink::fitq2::code_index_by_id(dc.code_id));
        d.dn_W = static_cast<uint32_t>(dc.words());
        d.dn_unit = dc.unit_f32();
        d.dn_centre = dc.centre;
        x.gu_w.emplace_back();
        x.dn_w.emplace_back();
        add("fq2p5", 2u * inter, D, x.gu_signs, x.gu_streams, x.gu_srow, x.gu_w.back());
        add(down_code, D, inter, x.dn_signs, x.dn_streams, x.dn_srow, x.dn_w.back());
        x.descs.push_back(d);
    }
    return x;
}

static void test_fitq2_moe_clamped_swiglu_parity() {
    Rng rng(24);
    const uint32_t T = 2, K_top = 2, D = 256, inter = 384;
    const float limit = 10.0f;
    const Fitq2Experts ex = make_experts(rng, D, inter, {"fq3p5", "fq3", "fq3"});
    const Bf16Tensor x = random_bf16(rng, static_cast<size_t>(T) * D, -3.0f, 3.0f);
    const std::vector<int32_t> ids = {2, 0, 1, 2};
    const std::vector<float> weights = {1.5f, 2.498f, 0.7f, 3.298f};
    std::vector<float> want(static_cast<size_t>(T) * D, 0.0f);
    int clamped = 0;
    for (uint32_t slot = 0; slot < T * K_top; ++slot) {
        const float* xt = x.f.data() + static_cast<size_t>(slot / K_top) * D;
        const size_t e = static_cast<size_t>(ids[slot]);
        std::vector<double> gu(2u * inter, 0.0);
        for (uint32_t r = 0; r < 2u * inter; ++r) {
            for (uint32_t c = 0; c < D; ++c) gu[r] += static_cast<double>(xt[c]) * ex.gu_w[e][static_cast<size_t>(r) * D + c];
        }
        std::vector<float> act(inter);
        for (uint32_t i = 0; i < inter; ++i) {
            const float g = static_cast<float>(gu[i]);
            const float u = static_cast<float>(gu[inter + i]);
            if (g > limit || std::fabs(u) > limit) ++clamped;
            act[i] = ref::clamped_swiglu(g, u, limit);
        }
        for (uint32_t r = 0; r < D; ++r) {
            double acc = 0.0;
            for (uint32_t c = 0; c < inter; ++c) acc += static_cast<double>(act[c]) * ex.dn_w[e][static_cast<size_t>(r) * inter + c];
            want[static_cast<size_t>(slot / K_top) * D + r] += static_cast<float>(acc * weights[slot]);
        }
    }
    EXPECT_TRUE(clamped > 20 && clamped < static_cast<int>(T * K_top * inter) - 20);

    auto p_rot = g_ctx.pso("fitq_fwht_rot_bf16_to_f32");
    auto p_down = g_ctx.pso("fitq2_qwen4_moe_fused_dn_unrot_reduce_bf16");
    auto p_gate_up = g_ctx.pso("fitq2_qwen4_moe_gate_up_f32");
    auto p_fused = g_ctx.pso("hy4_fitq2_moe_fused_gu_clamped_swiglu_rot_f32");
    auto p_mid = g_ctx.pso("hy4_moe_mid_clamped_swiglu_rot_f32");
    EXPECT_TRUE(p_rot != nil && p_down != nil && p_gate_up != nil);
    EXPECT_TRUE(p_fused != nil && p_mid != nil);
    auto b_x = g_ctx.buf(static_cast<size_t>(T) * D * sizeof(float));
    auto b_ids = to_buffer(ids);
    auto b_descs = to_buffer(ex.descs);
    auto b_gu = to_buffer(ex.gu_streams);
    auto b_gu_s = to_buffer(ex.gu_srow);
    auto b_dn_signs = to_buffer(ex.dn_signs);
    const std::vector<BufAt> act = {
        g_ctx.buf(static_cast<size_t>(T) * K_top * inter * sizeof(float)),
        g_ctx.buf(static_cast<size_t>(T) * K_top * inter * sizeof(float))};
    const std::vector<BufAt> out = {
        g_ctx.buf(want.size() * sizeof(uint16_t)), g_ctx.buf(want.size() * sizeof(uint16_t))};
    auto b_tilde = g_ctx.buf(static_cast<size_t>(T) * K_top * 2u * inter * sizeof(float));
    struct { uint32_t T; uint32_t K_top; uint32_t D; uint32_t inter2; } gate_up{T, K_top, D, 2u * inter};
    EXPECT_TRUE(run_pass([&](id<MTLComputeCommandEncoder> enc) {
        [enc setThreadgroupMemoryLength:128u * sizeof(float) atIndex:0];
        encode(enc, p_rot, {x.buffer(), to_buffer(ex.gu_signs), b_x}, RotInParams{T, D, 128u, 1u, 0u}, MTLSizeMake(D / 128u, T, 1), 32);
        encode(enc, p_fused, {b_x, b_ids, b_descs, b_gu, b_gu_s, b_dn_signs, act[0]},
               MoeGuParams{T, K_top, D, inter, 128u, limit}, MTLSizeMake(inter / 128u, T * K_top, 1), 256);
        encode(enc, p_gate_up, {b_x, b_ids, b_descs, b_gu, b_gu_s, b_tilde}, gate_up, MTLSizeMake(2u * inter / 16u, T * K_top, 1), 32);
        encode(enc, p_mid, {b_tilde, b_dn_signs, act[1]}, MoeMidParams{T * K_top, inter, 128u, limit},
               MTLSizeMake(inter / 128u, T * K_top, 1), 32);
        for (size_t v = 0; v < 2; ++v) {
            encode(enc, p_down,
                   {act[v], b_ids, to_buffer(weights), b_descs, to_buffer(ex.dn_streams), to_buffer(ex.dn_srow), b_dn_signs, out[v]},
                   MoeDnParams{T, K_top, D, inter, 1u}, MTLSizeMake(D / 128u, T, 1), 256);
        }
    }));
    EXPECT_TRUE(rel_l2(read_bf16(out[0].b, want.size()), want) < 1e-2);
    EXPECT_TRUE(rel_l2(read_bf16(out[1].b, want.size()), want) < 1e-2);

    auto p_each = g_ctx.pso("fitq2_qwen4_moe_dn_unrot128_weighted_f32");
    auto p_sum = g_ctx.pso("fitq_qwen4_moe_reduce_only_bf16");
    auto b_each = g_ctx.buf(static_cast<size_t>(T) * K_top * D * sizeof(float)), b_sum = g_ctx.buf(want.size() * sizeof(uint16_t));
    struct { uint32_t T; uint32_t K_top; uint32_t D; uint32_t dn_rot_out; } sum{T, K_top, D, 0u};
    EXPECT_TRUE(run_pass([&](id<MTLComputeCommandEncoder> enc) {
        encode(enc, p_each,
               {act[0], b_ids, to_buffer(weights), b_descs, to_buffer(ex.dn_streams), to_buffer(ex.dn_srow), b_dn_signs, b_each},
               MoeDnParams{T, K_top, D, inter, 1u}, MTLSizeMake(D / 128u, T * K_top, 1), 256);
        encode(enc, p_sum, {b_each, b_sum}, sum, MTLSizeMake(1, T, 1), 128);
    }));
    EXPECT_TRUE(rel_l2(read_bf16(b_sum, want.size()), want) < 1e-2);
}

/**
 * Compares the down projection that sums experts inside one threadgroup with the one that runs each expert on its own.
 * Rows use an odd number of experts, one expert in every row, experts in a single row, and slots without an expert.
 */
static void test_fitq2_moe_down_per_expert_matches_fused() {
    Rng rng(63);
    auto p_fused = g_ctx.pso("fitq2_qwen4_moe_fused_dn_unrot_reduce_bf16");
    auto p_each = g_ctx.pso("fitq2_qwen4_moe_dn_unrot128_weighted_f32");
    auto p_sum = g_ctx.pso("fitq_qwen4_moe_reduce_only_bf16");
    EXPECT_TRUE(p_fused != nil && p_each != nil && p_sum != nil);
    struct Case { uint32_t T, K_top, D, inter; int runs; std::vector<int32_t> ids; };
    std::vector<Case> cases = {{5, 3, 384, 256, 1, {0, 1, 2, 0, 2, 3, 0, 4, -1, 0, -1, -1, 5, 0, 2}}, {8, 16, 1536, 1536, 80, {}}};
    for (uint32_t i = 0; i < 8u * 16u; ++i) cases[1].ids.push_back(static_cast<int32_t>(rng.bits() % 6u));
    for (const Case& c : cases) {
        const uint32_t T = c.T, K_top = c.K_top, D = c.D, inter = c.inter;
        const Fitq2Experts ex = make_experts(rng, D, inter, {"fq3p5", "fq3", "fq2p5", "fq3", "fq3p5", "fq3"});
        const size_t slots = c.ids.size(), n = static_cast<size_t>(T) * D;
        const std::vector<float> stale(slots * D, 1.0e6f);
        auto b_each = to_buffer(stale), b_fused = g_ctx.buf(n * sizeof(uint16_t)), b_sum = g_ctx.buf(n * sizeof(uint16_t));
        const MoeDnParams params{T, K_top, D, inter, 1u};
        struct { uint32_t T; uint32_t K_top; uint32_t D; uint32_t dn_rot_out; } sum{T, K_top, D, 0u};
        auto b_ids = to_buffer(c.ids), b_descs = to_buffer(ex.descs), b_st = to_buffer(ex.dn_streams);
        auto b_sr = to_buffer(ex.dn_srow), b_sg = to_buffer(ex.dn_signs);
        size_t changed = 0, beyond = 0;
        double cancelled = 0.0;
        for (int run = 0; run < c.runs; ++run) {
            auto b_act = to_buffer(random_f32(rng, slots * inter, -40.0f, 40.0f)), b_w = to_buffer(random_f32(rng, slots, 0.01f, 4.0f));
            EXPECT_TRUE(run_pass([&](id<MTLComputeCommandEncoder> enc) {
                encode(enc, p_fused, {b_act, b_ids, b_w, b_descs, b_st, b_sr, b_sg, b_fused}, params, MTLSizeMake(D / 128u, T, 1), 256);
                encode(enc, p_each, {b_act, b_ids, b_w, b_descs, b_st, b_sr, b_sg, b_each}, params, MTLSizeMake(D / 128u, slots, 1), 256);
                encode(enc, p_sum, {b_each, b_sum}, sum, MTLSizeMake((D / 4u + 127u) / 128u, T, 1), 128);
            }));
            const std::vector<float> a = read_bf16(b_fused, n), b = read_bf16(b_sum, n);
            for (size_t i = 0; i < n; ++i) {
                if (a[i] == b[i]) continue;
                ++changed;
                const double d = std::fabs(static_cast<double>(a[i]) - b[i]);
                const double step = std::ldexp(1.0, std::ilogb(std::max(std::fabs(a[i]), std::fabs(b[i]))) - 7);
                if (d <= step) continue;
                const float* row = a.data() + i / D * D;
                const double top = std::fabs(*std::max_element(row, row + D, [](float x, float y) { return std::fabs(x) < std::fabs(y); }));
                ++beyond;
                cancelled = std::max(cancelled, d / top);
            }
        }
        const size_t total = n * static_cast<size_t>(c.runs);
        printf("  down projection %ux%u: %zu of %zu BF16 values differ, %zu by more than one step, those by %.2e of the row maximum at most\n",
               D, inter, changed, total, beyond, cancelled);
        EXPECT_TRUE(changed * 1000u <= total && cancelled <= 1.0e-6);
    }
}

/** Checks that the block kernels for many rows give the bits of the kernels with 32 rows per decode, for any row order. */
static void test_moe_grouped_blocks_match() {
    Rng rng(64);
    struct Case { uint32_t T, K_top, D, inter; std::vector<const char*> down; };
    const uint32_t E = 24;
    std::vector<const char*> mixed;
    for (uint32_t e = 0; e < E; ++e) mixed.push_back(e % 2u ? "fq3" : "fq3p5");
    const std::vector<Case> cases = {{1024, 16, 1536, 1536, std::vector<const char*>(E, "fq3p5")}, {1024, 8, 640, 384, mixed}};
    for (const Case& c : cases) {
        const uint32_t T = c.T, K_top = c.K_top, D = c.D, inter = c.inter;
        const Fitq2Experts ex = make_experts(rng, D, inter, c.down);
        std::vector<int32_t> order(static_cast<size_t>(T) * K_top), shuffled;
        std::vector<uint32_t> offsets(E), counts(E);
        std::iota(order.begin(), order.end(), 0);
        for (size_t i = order.size(); i > 1; --i) std::swap(order[i - 1], order[rng.bits() % i]);
        uint32_t at = 0;
        for (uint32_t e = 0; e < E; ++e) {
            offsets[e] = at;
            counts[e] = e + 1 == E ? T * K_top - at : std::vector<uint32_t>{0, 1, 16, 17, 32, 33, 64, 65, 129, 145, 257, 700}[e % 12];
            at += counts[e];
        }
        shuffled = order;
        for (uint32_t e = 0; e < E; ++e) {
            for (uint32_t i = counts[e]; i > 1; --i) std::swap(shuffled[offsets[e] + i - 1], shuffled[offsets[e] + rng.bits() % i]);
        }
        struct { uint32_t T, K_top, E, K_in, N_out; } gu{T, K_top, E, D, 2u * inter}, dn{T, K_top, E, inter, D};
        auto b_off = to_buffer(offsets), b_cnt = to_buffer(counts), b_descs = to_buffer(ex.descs), b_order = to_buffer(order), b_other = to_buffer(shuffled);
        for (const bool up : {true, false}) {
            const auto& p = up ? gu : dn;
            auto p_old = g_ctx.pso(up ? "fitq2_qwen4_moe_grouped_gu_mpp64_f32" : "fitq2_qwen4_moe_grouped_dn_mpp64_f32");
            const char* name = up ? "hy4_moe_grouped_gu_f32" : "hy4_moe_grouped_dn_f32";
            const bool shared = up || c.down[0] == c.down[1];
            const uint32_t code = up ? ex.descs[0].gu_code_id : ex.descs[0].dn_code_id;
            auto p_any = g_ctx.pso_const_u32(name, 0xFFFFFFFFu, 21), p_new = shared ? g_ctx.pso_const_u32(name, code, 21) : p_any;
            EXPECT_TRUE(p_old != nil && p_any != nil && p_new != nil && p_new.maxTotalThreadsPerThreadgroup >= 128u);
            const std::vector<float> x = random_f32(rng, static_cast<size_t>(up ? T : T * K_top) * p.K_in, -4.0f, 4.0f);
            std::vector<uint16_t> x_half(x.size());
            std::transform(x.begin(), x.end(), x_half.begin(), [](float v) { return ink::fitq2::f32_to_f16(v); });
            auto b_x = to_buffer(x), b_x_half = to_buffer(x_half);
            auto p_gather = g_ctx.pso(up ? "hy4_moe_gather_half_rows" : "hy4_moe_gather_rows_half");
            auto b_st = up ? to_buffer(ex.gu_streams) : to_buffer(ex.dn_streams), b_sr = up ? to_buffer(ex.gu_srow) : to_buffer(ex.dn_srow);
            const size_t bytes = static_cast<size_t>(T) * K_top * p.N_out * sizeof(float);
            auto b_want = g_ctx.buf(bytes), b_got = g_ctx.buf(bytes), b_again = g_ctx.buf(bytes);
            auto b_half = g_ctx.buf((static_cast<size_t>(T) * K_top + 128u) * p.K_in * 2u);
            const auto timed = [&](id<MTLComputePipelineState> pso, id<MTLBuffer> rows, id<MTLBuffer> out) -> double {
                const auto t0 = std::chrono::steady_clock::now();
                const bool done = run_pass([&](id<MTLComputeCommandEncoder> enc) {
                    struct { uint32_t width, per_row; } gather{p.K_in, up ? K_top : 1u};
                    if (pso != p_old) encode(enc, p_gather, {up ? b_x_half : b_x, rows, b_half}, gather, MTLSizeMake(T * K_top, 1, 1), 128);
                    encode(enc, pso, {pso != p_old ? b_half : b_x, b_off, b_cnt, rows, b_descs, b_st, b_sr, out}, p, MTLSizeMake(E, (p.N_out + 63u) / 64u, 1), 128);
                });
                if (!done) return -1.0;
                return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            };
            timed(p_old, b_order, b_want);
            const double before = timed(p_old, b_order, b_want), after = timed(p_new, b_order, b_got);
            EXPECT_TRUE(before > 0.0 && after > 0.0 && timed(p_any, b_other, b_again) > 0.0);
            EXPECT_TRUE(std::memcmp(b_want.contents, b_got.contents, bytes) == 0);
            EXPECT_TRUE(std::memcmp(b_got.contents, b_again.contents, bytes) == 0);
            printf("  grouped %s, %u rows of %u experts: %.1f ms with 32 rows per decode, %.1f ms with blocks\n", up ? "gate/up" : "down", T * K_top, E, before, after);
        }
    }
}

/** Multiplies one to eight rows by packed matrices of every code that the text model uses, with both output types. */
static void test_fitq2_linear_small_parity() {
    Rng rng(61);
    const uint32_t N = 256, K = 384;
    auto p_rot = g_ctx.pso("fitq_fwht_rot_bf16_to_f32");
    EXPECT_TRUE(p_rot != nil);
    for (const char* code : {"fq2p5", "fq3", "fq3p5", "fq4", "fq5", "fq6"}) {
        const Fitq2Experts ex = make_experts(rng, N, K, {code});
        const auto& d = ex.descs.front();
        for (const uint32_t M : {1u, 3u, 8u}) {
            MTLFunctionConstantValues* constants = [[MTLFunctionConstantValues alloc] init];
            [constants setConstantValue:&d.dn_code_id type:MTLDataTypeUInt atIndex:21];
            [constants setConstantValue:&M type:MTLDataTypeUInt atIndex:23];
            id<MTLFunction> fn = [g_ctx.lib newFunctionWithName:@"hy4_fitq2_linear_small_sc" constantValues:constants error:nil];
            auto pso_rows = [g_ctx.dev newComputePipelineStateWithFunction:fn error:nil];
            auto pso_any = g_ctx.pso_const_u32("hy4_fitq2_linear_small_sc", d.dn_code_id, 21);
            EXPECT_TRUE(pso_rows != nil && pso_any != nil);
            const Bf16Tensor x = random_bf16(rng, static_cast<size_t>(M) * K, -3.0f, 3.0f);
            std::vector<float> want(static_cast<size_t>(M) * N);
            for (uint32_t m = 0; m < M; ++m) {
                for (uint32_t r = 0; r < N; ++r) {
                    double acc = 0.0;
                    for (uint32_t c = 0; c < K; ++c) acc += static_cast<double>(x.f[m * K + c]) * ex.dn_w[0][static_cast<size_t>(r) * K + c];
                    want[m * N + r] = static_cast<float>(acc);
                }
            }
            auto b_x = g_ctx.buf(x.size() * sizeof(float));
            auto b_bf = g_ctx.buf(want.size() * sizeof(uint16_t)), b_f32 = g_ctx.buf(want.size() * sizeof(float));
            struct SmallParams { uint32_t M, N, K; float unit, centre; uint32_t out_fp32; };
            EXPECT_TRUE(run_pass([&](id<MTLComputeCommandEncoder> enc) {
                [enc setThreadgroupMemoryLength:128u * sizeof(float) atIndex:0];
                encode(enc, p_rot, {x.buffer(), to_buffer(ex.dn_signs), b_x}, RotInParams{M, K, 128u, 1u, 0u}, MTLSizeMake(K / 128u, M, 1), 32);
                for (const uint32_t f32 : {0u, 1u}) {
                    encode(enc, f32 != 0u ? pso_any : pso_rows, {b_x, to_buffer(ex.dn_streams), to_buffer(ex.dn_srow), b_bf, b_f32},
                           SmallParams{M, N, K, d.dn_unit, d.dn_centre, f32}, MTLSizeMake(N / 16u, 1, 1), f32 != 0u ? 256 : 128);
                }
            }));
            EXPECT_TRUE(rel_l2(read_bf16(b_bf, want.size()), want) < 1e-2);
            EXPECT_TRUE(rel_l2(read_f32(b_f32, want.size()), want) < 1e-3);
        }
    }
}

/** Checks that FP16 rotation and large blocks of decoded weights give the bits of FP32 rotation and 32-row blocks. */
static void test_packed_gemm_half_matches() {
    Rng rng(65);
    auto p_rot = g_ctx.pso("fitq_fwht_rot_bf16_to_f32"), p_old = g_ctx.pso("fitq2_gemm_f32_half_mpp"), p_cast = g_ctx.pso("hy4_f32_to_bf16");
    auto p_rot_half = g_ctx.pso("hy4_rotate_half"), p_new = g_ctx.pso("hy4_packed_gemm_half");
    EXPECT_TRUE(p_rot != nil && p_old != nil && p_cast != nil && p_rot_half != nil && p_new != nil);
    EXPECT_TRUE(p_new.maxTotalThreadsPerThreadgroup >= 128u);
    struct Case { const char* code; uint32_t M, N, K, step; };
    const std::vector<Case> cases = {
        {"fq5", 1024, 3072, 8192, 3072}, {"fq5", 300, 8192, 1024, 4096}, {"fq4", 64, 1536, 3072, 1536},
        {"fq4", 17, 256, 640, 256}, {"fq3", 65, 384, 384, 208}, {"fq6", 200, 384, 1536, 192}};
    for (const Case& c : cases) {
        const Fitq2Experts ex = make_experts(rng, c.N, c.K, {c.code});
        const auto& d = ex.descs.front();
        const size_t values = static_cast<size_t>(c.M) * c.N, rows = (c.M + 127u) / 128u * 128u;
        const Bf16Tensor x = random_bf16(rng, static_cast<size_t>(c.M) * c.K, -3.0f, 3.0f);
        auto b_x = x.buffer(), b_signs = to_buffer(ex.dn_signs), b_st = to_buffer(ex.dn_streams), b_sr = to_buffer(ex.dn_srow);
        auto b_f32 = g_ctx.buf(rows * c.K * 4u), b_f16 = g_ctx.buf(rows * c.K * 2u), b_w = g_ctx.buf(static_cast<size_t>(c.N + 64u) * c.K * 2u);
        auto b_wide = g_ctx.buf(values * 4u), b_want = g_ctx.buf(values * 2u), b_got = g_ctx.buf(values * 2u), b_got_wide = g_ctx.buf(values * 4u);
        std::memset(b_f16.contents, 0x7E, b_f16.length);
        struct { uint32_t n0, n, N, K, code; float unit, centre; } decode{0u, c.N, c.N, c.K, d.dn_code_id, d.dn_unit, d.dn_centre};
        struct { uint32_t M, N, K, n0, n; float unit; } old{c.M, c.N, c.K, 0u, c.N, d.dn_unit};
        struct { uint32_t M, K; } size{c.M, c.K};
        auto p_decode = g_ctx.pso_const_u32("fitq2_dequant_half_sc", d.dn_code_id, 20);
        EXPECT_TRUE(p_decode != nil && run_pass([&](id<MTLComputeCommandEncoder> enc) {
            [enc setThreadgroupMemoryLength:128u * sizeof(float) atIndex:0];
            encode(enc, p_rot, {b_x, b_signs, b_f32}, RotInParams{c.M, c.K, 128u, 1u, 0u}, MTLSizeMake(c.K / 128u, c.M, 1), 32);
            encode(enc, p_rot_half, {b_x, b_signs, b_f16}, size, MTLSizeMake(c.K / 128u, c.M, 1), 32);
            encode(enc, p_decode, {b_st, b_sr, b_w}, decode, MTLSizeMake(c.N / 16u, c.K / 16u, 1), 32);
            encode(enc, p_old, {b_f32, b_w, b_sr, b_wide}, old, MTLSizeMake((c.N + 63u) / 64u, (c.M + 31u) / 32u, 1), 128);
            encode(enc, p_cast, {b_wide, b_want}, static_cast<uint32_t>(values), MTLSizeMake((values / 4u + 255u) / 256u, 1, 1), 256);
        }));
        std::memset(b_got.contents, 0x7E, b_got.length);
        std::memset(b_got_wide.contents, 0x7E, b_got_wide.length);
        size_t outside = 0;
        for (uint32_t n0 = 0; n0 < c.N; n0 += c.step) {
            decode.n0 = n0;
            decode.n = std::min(c.step, c.N - n0);
            EXPECT_TRUE(run_pass([&](id<MTLComputeCommandEncoder> enc) {
                encode(enc, p_decode, {b_st, b_sr, b_w}, decode, MTLSizeMake(decode.n / 16u, c.K / 16u, 1), 32);
                for (const uint32_t f32 : {0u, 1u}) {
                    struct { uint32_t M, N, K, n0, n; float unit; uint32_t f32; } now{c.M, c.N, c.K, n0, decode.n, d.dn_unit, f32};
                    encode(enc, p_new, {b_f16, b_w, b_sr, b_got, b_got_wide}, now, MTLSizeMake((decode.n + 63u) / 64u, (c.M + 127u) / 128u, 1), 128);
                }
            }));
            const auto* narrow = static_cast<const uint16_t*>(b_got.contents);
            const auto* wide = static_cast<const uint32_t*>(b_got_wide.contents);
            for (size_t m = 0; m < c.M; ++m) {
                for (size_t n = n0 + decode.n; n < c.N; ++n) outside += narrow[m * c.N + n] != 0x7E7Eu || wide[m * c.N + n] != 0x7E7E7E7Eu ? 1u : 0u;
            }
        }
        EXPECT_TRUE(outside == 0u);
        const std::vector<float> want = read_f32(b_wide, values), got = read_f32(b_got_wide, values);
        size_t changed = 0;
        for (size_t i = 0; i < values; ++i) changed += want[i] != got[i] ? 1u : 0u;
        printf("  packed product %s %u rows, %ux%u: %zu of %zu FP32 values differ, relative difference %.1e\n",
               c.code, c.M, c.N, c.K, changed, values, rel_l2(got, want));
        EXPECT_TRUE(changed == 0u && std::memcmp(b_want.contents, b_got.contents, values * 2u) == 0);
    }
}

/** Groups the slots of 512 experts, with experts 0 and 511 in use and slots that name no expert left out. */
static void test_moe_group_sort_512() {
    Rng rng(62);
    const uint32_t T = 300, K = 16, E = 512;
    std::vector<int32_t> ids(static_cast<size_t>(T) * K);
    for (int32_t& e : ids) e = static_cast<int32_t>(rng.bits() % E);
    ids[0] = 511;
    ids[1] = 0;
    ids[7] = -1;
    auto pso = g_ctx.pso("hy4_moe_group_sort");
    EXPECT_TRUE(pso != nil);
    auto off = g_ctx.buf(E * sizeof(uint32_t)), cnt = g_ctx.buf(E * sizeof(uint32_t)), sorted = g_ctx.buf(ids.size() * sizeof(int32_t));
    struct SortParams { uint32_t T, K, E; };
    EXPECT_TRUE(run_pass([&](id<MTLComputeCommandEncoder> enc) {
        encode(enc, pso, {to_buffer(ids), off, cnt, sorted}, SortParams{T, K, E}, MTLSizeMake(1, 1, 1), 256);
    }));
    const uint32_t* o = static_cast<const uint32_t*>(off.contents);
    const uint32_t* c = static_cast<const uint32_t*>(cnt.contents);
    const int32_t* s = static_cast<const int32_t*>(sorted.contents);
    std::set<int32_t> seen;
    uint32_t at = 0;
    for (uint32_t e = 0; e < E; ++e) {
        EXPECT_TRUE(o[e] == at && c[e] == static_cast<uint32_t>(std::count(ids.begin(), ids.end(), static_cast<int32_t>(e))));
        for (uint32_t i = 0; i < c[e] && at + i < ids.size(); ++i) {
            const int32_t slot = s[at + i];
            EXPECT_TRUE(slot >= 0 && slot < static_cast<int32_t>(ids.size()) && ids[static_cast<size_t>(slot)] == static_cast<int32_t>(e));
            seen.insert(slot);
        }
        at += c[e];
    }
    EXPECT_TRUE(at == ids.size() - 1 && seen.size() == at && seen.count(7) == 0);
}

static void test_swiglu_bf16() {
    Rng rng(25);
    const uint32_t n = 4099;
    const Bf16Tensor gate = random_bf16(rng, n, -20.0f, 20.0f);
    const Bf16Tensor up = random_bf16(rng, n, -20.0f, 20.0f);
    auto pso = g_ctx.pso("hy4_swiglu_bf16");
    EXPECT_TRUE(pso != nil);
    for (const float limit : {0.0f, 10.0f}) {
        auto out = g_ctx.buf(n * sizeof(uint16_t));
        EXPECT_TRUE(run_pass([&](id<MTLComputeCommandEncoder> enc) {
            encode(enc, pso, {gate.buffer(), up.buffer(), out}, SwigluParams{n, limit}, MTLSizeMake((n + 255u) / 256u, 1, 1), 256);
        }));
        std::vector<float> want(n);
        for (uint32_t i = 0; i < n; ++i) want[i] = ref::clamped_swiglu(gate.f[i], up.f[i], limit);
        EXPECT_TRUE(rel_l2(read_bf16(out, n), want) < kBf16Tol);
    }
}

static void test_dfly_mtp_fusion() {
    Rng rng(26);
    const int G = 2, Q = 7, H = 512;
    const Bf16Tensor blocks = random_bf16(rng, static_cast<size_t>(G) * Q * H, -1.0f, 1.0f);
    const Bf16Tensor hidden = random_bf16(rng, static_cast<size_t>(G) * H, -4.0f, 4.0f);
    const Bf16Tensor enorm = random_bf16(rng, H, 0.5f, 1.5f), hnorm = random_bf16(rng, H, 0.5f, 1.5f);
    const Bf16Tensor eh = random_bf16(rng, static_cast<size_t>(H) * 2 * H, -0.05f, 0.05f);
    const Bf16Tensor g0 = random_bf16(rng, H, -1.0f, 1.0f), g1 = random_bf16(rng, H, -1.0f, 1.0f), g2 = random_bf16(rng, H, -1.0f, 1.0f);
    std::vector<float> want = blocks.f;
    for (int g = 0; g < G; ++g) {
        dref::mtp_fusion(want.data() + static_cast<size_t>(g) * Q * H, hidden.f.data() + static_cast<size_t>(g) * H,
                         enorm.f.data(), hnorm.f.data(), eh.f.data(), g0.f.data(), g1.f.data(), g2.f.data(), Q, H, kNormEps, true);
    }
    auto p_linear = g_ctx.pso("nc_bf16_linear_small_t");
    auto p_prep = g_ctx.pso("hy4_dfly_mtp_fusion_prep_bf16");
    auto p_add = g_ctx.pso("hy4_dfly_mtp_fusion_add_bf16");
    EXPECT_TRUE(p_linear != nil && p_prep != nil && p_add != nil);
    auto b_blocks = blocks.buffer();
    auto b_comb = g_ctx.buf(static_cast<size_t>(G) * 2 * H * sizeof(uint16_t));
    auto b_fused = g_ctx.buf(static_cast<size_t>(G) * H * sizeof(uint16_t));
    auto b_unused = g_ctx.buf(16);
    EXPECT_TRUE(run_pass([&](id<MTLComputeCommandEncoder> enc) {
        encode(enc, p_prep, {b_blocks, hidden.buffer(), enorm.buffer(), hnorm.buffer(), b_comb}, FusionPrepParams{2u, 7u, 512u, kNormEps},
               MTLSizeMake(2, G, 1), 128);
        encode(enc, p_linear, {b_comb, eh.buffer(), b_fused, b_unused}, LinearParams{2u, 512u, 1024u, 0u, 0u, 0.0f}, MTLSizeMake(H / 4, 1, 1), 128);
        encode(enc, p_add, {b_blocks, b_fused, g0.buffer(), g1.buffer(), g2.buffer()}, FusionAddParams{2u, 7u, 512u, 1u},
               MTLSizeMake(G, 1, 1), 128);
    }));
    EXPECT_TRUE(rel_l2(read_bf16(b_blocks, want.size()), want) < kBf16Tol);
}

static void test_dfly_reuse_indices_and_attention_fp8() {
    Rng rng(27);
    const int Q = 7, heads = 4, kv_rank = 512, rope_dim = 64, stride = kv_rank + rope_dim;
    const int anchor = 600, topk_len = 96, local_window = 5, reuse_k = topk_len + local_window + Q;
    const float scale = 1.0f / 16.0f;
    std::vector<int32_t> topk(topk_len, -1);
    for (int i = 0; i < topk_len - 3; ++i) topk[static_cast<size_t>(i)] = 599 - i * 6;
    std::vector<int32_t> want_idx;
    for (int q = 0; q < Q; ++q) {
        std::vector<int32_t> row;
        dref::build_reuse_sparse_indices(topk.data(), topk_len, anchor, local_window, Q, q, row);
        want_idx.insert(want_idx.end(), row.begin(), row.end());
    }
    std::vector<uint8_t> kv_fp8(static_cast<size_t>(anchor) * stride);
    std::vector<float> kv_scale(static_cast<size_t>(anchor) * 2u), target(kv_fp8.size());
    for (int j = 0; j < anchor; ++j) {
        const std::vector<float> row = random_f32(rng, stride, -1.0f, 1.0f);
        const size_t o = static_cast<size_t>(j) * stride;
        quantize_kv_row(row.data(), kv_rank, rope_dim, kv_fp8.data() + o, kv_scale.data() + static_cast<size_t>(j) * 2u, target.data() + o);
    }
    const Bf16Tensor draft = random_bf16(rng, static_cast<size_t>(Q) * stride, -1.0f, 1.0f);
    const Bf16Tensor q_mla = random_bf16(rng, static_cast<size_t>(Q) * heads * stride, -1.0f, 1.0f);
    const std::vector<float> sink = {2.0f, -1.0f, 4.0f, 6.0f};
    std::vector<float> want_sparse(static_cast<size_t>(Q) * heads * kv_rank), want_dense(want_sparse.size());
    dref::mla_draft_attention_reuse(q_mla.f.data(), target.data(), draft.f.data(), sink.data(), want_idx.data(), reuse_k,
                                    want_sparse.data(), Q, heads, anchor, kv_rank, rope_dim, scale);
    dref::mla_draft_attention_reuse(q_mla.f.data(), target.data(), draft.f.data(), sink.data(), nullptr, 0,
                                    want_dense.data(), Q, heads, anchor, kv_rank, rope_dim, scale);

    auto p_idx = g_ctx.pso("hy4_dfly_build_reuse_indices");
    auto p_attn = g_ctx.pso_const_u32("hy4_dfly_mla_attn_reuse_fp8", 0u, 22);
    EXPECT_TRUE(p_idx != nil && p_attn != nil);
    auto b_idx = g_ctx.buf(want_idx.size() * sizeof(int32_t));
    auto b_sparse = g_ctx.buf(want_sparse.size() * sizeof(uint16_t));
    auto b_dense = g_ctx.buf(want_dense.size() * sizeof(uint16_t));
    const std::vector<BufAt> in = {
        q_mla.buffer(), to_buffer(kv_fp8), to_buffer(kv_scale), draft.buffer(), to_buffer(sink), b_idx};
    EXPECT_TRUE(run_pass([&](id<MTLComputeCommandEncoder> enc) {
        encode(enc, p_idx, {to_buffer(topk), b_idx}, ReuseIndexParams{7u, 96u, 5u, 600}, MTLSizeMake(Q, 1, 1), 64);
        std::vector<BufAt> bufs = in;
        bufs.push_back(b_sparse);
        encode(enc, p_attn, bufs, ReuseAttnParams{7u, 4u, 512u, 64u, 600, static_cast<uint32_t>(reuse_k), scale}, MTLSizeMake(heads, Q, 1), 256);
        bufs.back() = b_dense;
        encode(enc, p_attn, bufs, ReuseAttnParams{7u, 4u, 512u, 64u, 600, 0u, scale}, MTLSizeMake(heads, Q, 1), 256);
    }));
    EXPECT_TRUE(std::memcmp(b_idx.contents, want_idx.data(), want_idx.size() * sizeof(int32_t)) == 0);
    EXPECT_TRUE(rel_l2(read_bf16(b_sparse, want_sparse.size()), want_sparse) < kBf16Tol);
    EXPECT_TRUE(rel_l2(read_bf16(b_dense, want_dense.size()), want_dense) < kBf16Tol);
}

static void test_dfly_logit_correction_and_confidence_bf16() {
    Rng rng(28);
    const int G = 2, H = 256, inter = 512, rank = 128, V = 1031;
    const float lc_scale = 0.75f, bias = -0.4f;
    const std::vector<int32_t> prev = {1030, 3};
    const Bf16Tensor hidden = random_bf16(rng, static_cast<size_t>(G) * H, -2.0f, 2.0f);
    const Bf16Tensor embed = random_bf16(rng, static_cast<size_t>(V) * H, -1.0f, 1.0f);
    const Bf16Tensor h_norm = random_bf16(rng, H, 0.5f, 1.5f), e_norm = random_bf16(rng, H, 0.5f, 1.5f);
    const Bf16Tensor gate = random_bf16(rng, static_cast<size_t>(inter) * 2 * H, -0.1f, 0.1f);
    const Bf16Tensor up = random_bf16(rng, static_cast<size_t>(inter) * 2 * H, -0.1f, 0.1f);
    const Bf16Tensor down = random_bf16(rng, static_cast<size_t>(rank) * inter, -0.1f, 0.1f);
    const Bf16Tensor out_w = random_bf16(rng, static_cast<size_t>(V) * rank, -0.3f, 0.3f);
    const Bf16Tensor conf_w = random_bf16(rng, H + rank, -0.05f, 0.05f);
    const std::vector<float> logits = random_f32(rng, static_cast<size_t>(G) * V, -1.0f, 1.0f);
    std::vector<float> want = logits, want_conf(G), low(rank);
    for (int g = 0; g < G; ++g) {
        const float* hg = hidden.f.data() + static_cast<size_t>(g) * H;
        dref::logit_correction_step(
            want.data() + static_cast<size_t>(g) * V, hg, embed.f.data() + static_cast<size_t>(prev[g]) * H, h_norm.f.data(), e_norm.f.data(),
            gate.f.data(), up.f.data(), down.f.data(), out_w.f.data(), lc_scale, low.data(), H, inter, rank, V, kNormEps);
        want_conf[g] = dref::confidence_head_prob(hg, low.data(), conf_w.f.data(), bias, H, rank, true);
    }
    EXPECT_TRUE(rel_l2(logits, want) > 0.05);

    auto p_linear = g_ctx.pso("nc_bf16_linear_small_t");
    auto p_swiglu = g_ctx.pso("hy4_swiglu_bf16");
    auto p_prep = g_ctx.pso("hy4_dfly_lc_prep_bf16");
    auto p_out = g_ctx.pso("hy4_dfly_lc_out_add_f32");
    auto p_conf = g_ctx.pso("hy4_dfly_confidence_head_f32");
    EXPECT_TRUE(p_linear != nil && p_swiglu != nil && p_prep != nil && p_out != nil && p_conf != nil);
    const size_t act_bytes = static_cast<size_t>(G) * inter * sizeof(uint16_t);
    auto b_comb = g_ctx.buf(static_cast<size_t>(G) * 2 * H * sizeof(uint16_t));
    auto b_gate = g_ctx.buf(act_bytes), b_up = g_ctx.buf(act_bytes), b_act = g_ctx.buf(act_bytes);
    auto b_low = g_ctx.buf(static_cast<size_t>(G) * rank * sizeof(uint16_t));
    auto b_logits = to_buffer(logits);
    auto b_conf = g_ctx.buf(static_cast<size_t>(G) * sizeof(float));
    auto b_unused = g_ctx.buf(16);
    EXPECT_TRUE(run_pass([&](id<MTLComputeCommandEncoder> enc) {
        encode(enc, p_prep, {hidden.buffer(), embed.buffer(), to_buffer(prev), h_norm.buffer(), e_norm.buffer(), b_comb},
               LcPrepParams{2u, 256u, 1031u, kNormEps}, MTLSizeMake(2, G, 1), 128);
        encode(enc, p_linear, {b_comb, gate.buffer(), b_gate, b_unused}, LinearParams{2u, 512u, 512u, 0u, 0u, 0.0f}, MTLSizeMake(inter / 4, 1, 1), 128);
        encode(enc, p_linear, {b_comb, up.buffer(), b_up, b_unused}, LinearParams{2u, 512u, 512u, 0u, 0u, 0.0f}, MTLSizeMake(inter / 4, 1, 1), 128);
        encode(enc, p_swiglu, {b_gate, b_up, b_act}, SwigluParams{1024u, 0.0f}, MTLSizeMake(4, 1, 1), 256);
        encode(enc, p_linear, {b_act, down.buffer(), b_low, b_unused}, LinearParams{2u, 128u, 512u, 0u, 0u, 0.0f}, MTLSizeMake(rank / 4, 1, 1), 128);
        encode(enc, p_out, {b_low, out_w.buffer(), b_logits}, LcOutParams{2u, 128u, 1031u, lc_scale}, MTLSizeMake((V + 3) / 4, 1, 1), 128);
        encode(enc, p_conf, {hidden.buffer(), b_low, conf_w.buffer(), b_conf}, ConfidenceParams{2u, 256u, 128u, 1u, bias, lc_scale},
               MTLSizeMake(G, 1, 1), 128);
    }));
    EXPECT_TRUE(rel_l2(read_f32(b_logits, want.size()), want) < 1e-2);
    EXPECT_TRUE(rel_l2(read_f32(b_conf, want_conf.size()), want_conf) < 1e-2);
}

/** Checks specialized expert-grouped decode MoE kernels against per-slot kernels and T=1 bit-invariance on non-Hy4.1 shapes. */
static void test_moe_decode_grouped_sc_parity_and_row_invariance() {
    Rng rng(91);
    const uint32_t T = 5, K_top = 3, E = 7, D = 384, inter = 256;
    const float limit = 10.0f;
    const std::vector<const char*> dn_codes(E, "fq3");
    const Fitq2Experts ex = make_experts(rng, D, inter, dn_codes);
    const std::vector<int32_t> ids = {2, 0, 5, 0, 2, 1, 2, 5, -1, 0, 2, 5, 1, -1, 0};
    const std::vector<float> weights = random_f32(rng, static_cast<size_t>(T) * K_top, 0.1f, 3.0f);
    const std::vector<float> x_rot = random_f32(rng, static_cast<size_t>(T) * D, -3.0f, 3.0f);

    const uint32_t gu_code = ex.descs[0].gu_code_id;
    const uint32_t dn_code = ex.descs[0].dn_code_id;
    auto p_sort = g_ctx.pso("hy4_moe_group_sort");
    auto p_gu_ref = g_ctx.pso("hy4_fitq2_moe_fused_gu_clamped_swiglu_rot_f32");
    auto p_dn_ref = g_ctx.pso("fitq2_qwen4_moe_dn_unrot128_weighted_f32");
    auto p_gu_new = g_ctx.pso_const_u32("hy4_fitq2_moe_gu_grouped_sc", gu_code, 21);
    auto p_dn_new = g_ctx.pso_const_u32("hy4_fitq2_moe_dn_grouped_sc", dn_code, 21);
    EXPECT_TRUE(p_sort != nil && p_gu_ref != nil && p_dn_ref != nil);
    EXPECT_TRUE(p_gu_new != nil && p_dn_new != nil);
    if (p_gu_new == nil || p_dn_new == nil) return;

    struct GroupSortParams { uint32_t T, K_top, E; };
    struct MoeGroupedDecodeGuParams { uint32_t T, K_top, E, D, inter, dn_rot_in; float swiglu_limit; };
    struct MoeGroupedDecodeDnParams { uint32_t T, K_top, E, D, inter; };

    const size_t slots = static_cast<size_t>(T) * K_top;
    auto b_x = to_buffer(x_rot), b_ids = to_buffer(ids), b_wts = to_buffer(weights);
    auto b_descs = to_buffer(ex.descs), b_gu = to_buffer(ex.gu_streams), b_gu_s = to_buffer(ex.gu_srow);
    auto b_dn = to_buffer(ex.dn_streams), b_dn_s = to_buffer(ex.dn_srow), b_dn_sg = to_buffer(ex.dn_signs);
    auto b_off = g_ctx.buf(E * sizeof(uint32_t)), b_cnt = g_ctx.buf(E * sizeof(uint32_t)), b_sorted = g_ctx.buf(slots * sizeof(uint32_t));
    auto b_act_ref = g_ctx.buf(slots * inter * sizeof(float)), b_act_new = g_ctx.buf(slots * inter * sizeof(float));
    auto b_dn_ref = g_ctx.buf(slots * D * sizeof(float)), b_dn_new = g_ctx.buf(slots * D * sizeof(float));

    EXPECT_TRUE(run_pass([&](id<MTLComputeCommandEncoder> enc) {
        encode(enc, p_gu_ref, {b_x, b_ids, b_descs, b_gu, b_gu_s, b_dn_sg, b_act_ref},
               MoeGuParams{T, K_top, D, inter, 128u, limit}, MTLSizeMake(inter / 128u, slots, 1), 256);
        encode(enc, p_dn_ref, {b_act_ref, b_ids, b_wts, b_descs, b_dn, b_dn_s, b_dn_sg, b_dn_ref},
               MoeDnParams{T, K_top, D, inter, 1u}, MTLSizeMake(D / 128u, slots, 1), 256);
        encode(enc, p_sort, {b_ids, b_off, b_cnt, b_sorted}, GroupSortParams{T, K_top, E}, MTLSizeMake(1, 1, 1), 256);
        encode(enc, p_gu_new, {b_x, b_off, b_cnt, b_sorted, b_descs, b_gu, b_gu_s, b_dn_sg, b_act_new},
               MoeGroupedDecodeGuParams{T, K_top, E, D, inter, 128u, limit}, MTLSizeMake(inter / 128u, E, 1), 256);
        encode(enc, p_dn_new, {b_act_new, b_wts, b_ids, b_off, b_cnt, b_sorted, b_descs, b_dn, b_dn_s, b_dn_new},
               MoeGroupedDecodeDnParams{T, K_top, E, D, inter}, MTLSizeMake(D / 16u, E, 1), 256);
    }));
    const std::vector<float> act_ref = read_f32(b_act_ref, slots * inter);
    const std::vector<float> act_new = read_f32(b_act_new, slots * inter);
    const std::vector<float> dn_ref = read_f32(b_dn_ref, slots * D);
    const std::vector<float> dn_new = read_f32(b_dn_new, slots * D);
    for (size_t s = 0; s < slots; ++s) {
        if (ids[s] < 0) continue;
        std::vector<float> ar(act_ref.begin() + s * inter, act_ref.begin() + (s + 1) * inter);
        std::vector<float> an(act_new.begin() + s * inter, act_new.begin() + (s + 1) * inter);
        std::vector<float> dr(dn_ref.begin() + s * D, dn_ref.begin() + (s + 1) * D);
        std::vector<float> dn(dn_new.begin() + s * D, dn_new.begin() + (s + 1) * D);
        EXPECT_TRUE(rel_l2(an, ar) < 1e-5);
        EXPECT_TRUE(rel_l2(dn, dr) < 1e-5);
    }

    for (uint32_t row = 0; row < T; ++row) {
        const std::vector<int32_t> r_ids(ids.begin() + row * K_top, ids.begin() + (row + 1) * K_top);
        const std::vector<float> r_wts(weights.begin() + row * K_top, weights.begin() + (row + 1) * K_top);
        const std::vector<float> r_x(x_rot.begin() + row * D, x_rot.begin() + (row + 1) * D);
        auto b_rx = to_buffer(r_x), b_rids = to_buffer(r_ids), b_rwts = to_buffer(r_wts);
        auto b_ract = g_ctx.buf(K_top * inter * sizeof(float)), b_rdn = g_ctx.buf(K_top * D * sizeof(float));
        EXPECT_TRUE(run_pass([&](id<MTLComputeCommandEncoder> enc) {
            encode(enc, p_sort, {b_rids, b_off, b_cnt, b_sorted}, GroupSortParams{1u, K_top, E}, MTLSizeMake(1, 1, 1), 256);
            encode(enc, p_gu_new, {b_rx, b_off, b_cnt, b_sorted, b_descs, b_gu, b_gu_s, b_dn_sg, b_ract},
                   MoeGroupedDecodeGuParams{1u, K_top, E, D, inter, 128u, limit}, MTLSizeMake(inter / 128u, E, 1), 256);
            encode(enc, p_dn_new, {b_ract, b_rwts, b_rids, b_off, b_cnt, b_sorted, b_descs, b_dn, b_dn_s, b_rdn},
                   MoeGroupedDecodeDnParams{1u, K_top, E, D, inter}, MTLSizeMake(D / 16u, E, 1), 256);
        }));
        const std::vector<float> ract = read_f32(b_ract, K_top * inter);
        const std::vector<float> rdn = read_f32(b_rdn, K_top * D);
        for (uint32_t k = 0; k < K_top; ++k) {
            if (r_ids[k] < 0) continue;
            const size_t s = static_cast<size_t>(row) * K_top + k;
            EXPECT_TRUE(std::memcmp(ract.data() + k * inter, act_new.data() + s * inter, inter * sizeof(float)) == 0);
            EXPECT_TRUE(std::memcmp(rdn.data() + k * D, dn_new.data() + s * D, D * sizeof(float)) == 0);
        }
    }
}

/** Checks shared-KV multi-head MLA decode parity on non-Hy4.1 head counts for SWA BF16 and Sparse FP8. */
static void test_mla_shared_kv_decode_parity() {
    Rng rng(92);
    const uint32_t T = 3, heads = 16, kv_rank = 512, rope_dim = 64, stride = kv_rank + rope_dim;
    const uint32_t kv_cap = 128, window = 64, sparse_k = 48;
    const float scale = 1.0f / 16.0f;
    const Bf16Tensor q = random_bf16(rng, static_cast<size_t>(T) * heads * stride, -1.0f, 1.0f);
    const Bf16Tensor swa_kv = random_bf16(rng, static_cast<size_t>(2) * kv_cap * stride, -1.0f, 1.0f);
    const std::vector<float> sink = random_f32(rng, heads, -2.0f, 3.0f);
    const std::vector<int32_t> pos = {20, 95, 160};
    const std::vector<int32_t> slot = {0, 1, 0};

    std::vector<uint8_t> sp_kv(static_cast<size_t>(2) * kv_cap * stride);
    std::vector<float> sp_sc(static_cast<size_t>(2) * kv_cap * 2u), sp_f(sp_kv.size());
    for (uint32_t j = 0; j < 2u * kv_cap; ++j) {
        const std::vector<float> row = random_f32(rng, stride, -1.0f, 1.0f);
        quantize_kv_row(row.data(), kv_rank, rope_dim, sp_kv.data() + j * stride, sp_sc.data() + j * 2u, sp_f.data() + j * stride);
    }
    const std::vector<int32_t> sp_pos = {30, 80, 110};
    std::vector<int32_t> topk(static_cast<size_t>(T) * sparse_k, -1);
    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t i = 0; i < sparse_k - 2u; ++i) topk[t * sparse_k + i] = static_cast<int32_t>((i * 2u + t) % (sp_pos[t] + 1));
    }

    auto p_swa_ref = g_ctx.pso("hy4_mla_attn_swa_bf16");
    auto p_sp_ref = g_ctx.pso_const_u32("hy4_mla_attn_sparse_fp8", 0u, 22);
    auto p_swa_new = g_ctx.pso("hy4_mla_attn_swa_shared_bf16");
    auto p_sp_new = g_ctx.pso_const_u32("hy4_mla_attn_sparse_shared_fp8", 0u, 22);
    EXPECT_TRUE(p_swa_ref != nil && p_sp_ref != nil);
    EXPECT_TRUE(p_swa_new != nil && p_sp_new != nil);
    if (p_swa_new == nil || p_sp_new == nil) return;

    const size_t out_n = static_cast<size_t>(T) * heads * kv_rank;
    auto b_swa_ref = g_ctx.buf(out_n * sizeof(uint16_t)), b_swa_new = g_ctx.buf(out_n * sizeof(uint16_t));
    auto b_sp_ref = g_ctx.buf(out_n * sizeof(uint16_t)), b_sp_new = g_ctx.buf(out_n * sizeof(uint16_t));
    auto b_q = q.buffer(), b_sink = to_buffer(sink), b_slot = to_buffer(slot);
    EXPECT_TRUE(run_pass([&](id<MTLComputeCommandEncoder> enc) {
        encode(enc, p_swa_ref, {b_q, swa_kv.buffer(), b_sink, to_buffer(pos), b_slot, b_swa_ref},
               SwaAttnParams{T, heads, kv_rank, rope_dim, kv_cap, window, scale}, MTLSizeMake(heads, T, 1), 256);
        encode(enc, p_swa_new, {b_q, swa_kv.buffer(), b_sink, to_buffer(pos), b_slot, b_swa_new},
               SwaAttnParams{T, heads, kv_rank, rope_dim, kv_cap, window, scale}, MTLSizeMake(heads / 8u, T, 1), 256);
        encode(enc, p_sp_ref, {b_q, to_buffer(sp_kv), to_buffer(sp_sc), b_sink, to_buffer(topk), to_buffer(sp_pos), b_slot, b_sp_ref},
               SparseAttnParams{T, heads, kv_rank, rope_dim, kv_cap, sparse_k, scale}, MTLSizeMake(heads, T, 1), 256);
        encode(enc, p_sp_new, {b_q, to_buffer(sp_kv), to_buffer(sp_sc), b_sink, to_buffer(topk), to_buffer(sp_pos), b_slot, b_sp_new},
               SparseAttnParams{T, heads, kv_rank, rope_dim, kv_cap, sparse_k, scale}, MTLSizeMake(heads / 8u, T, 1), 256);
    }));
    EXPECT_TRUE(rel_l2(read_bf16(b_swa_new, out_n), read_bf16(b_swa_ref, out_n)) < 1e-3);
    EXPECT_TRUE(rel_l2(read_bf16(b_sp_new, out_n), read_bf16(b_sp_ref, out_n)) < 1e-3);
}

/** Checks fused IHC post+pre norm is bit-exact with separate post and pre kernels on a non-Hy4.1 shape. */
static void test_ihc_post_pre_fused_bit_exact() {
    Rng rng(93);
    const uint32_t T = 3, hc = 4, H = 256;
    const Bf16Tensor sub = random_bf16(rng, static_cast<size_t>(T) * H, -2.0f, 2.0f);
    const Bf16Tensor post_norm = random_bf16(rng, H, 0.5f, 1.5f);
    const Bf16Tensor pre_norm = random_bf16(rng, H, 0.5f, 1.5f);
    const Bf16Tensor res_init = random_bf16(rng, static_cast<size_t>(T) * hc * H, -1.0f, 1.0f);
    const std::vector<float> post_init = random_f32(rng, static_cast<size_t>(T) * hc, 0.1f, 2.0f);
    const std::vector<float> hc_fn = random_f32(rng, static_cast<size_t>(2u * hc) * hc * H, -0.05f, 0.05f);
    const std::vector<float> hc_scale = {0.7f, 1.3f};
    const std::vector<float> hc_base = random_f32(rng, 2u * hc, -0.5f, 0.5f);

    auto p_post = g_ctx.pso("hy4_rmsnorm_ihc_post_bf16");
    auto p_pre = g_ctx.pso("hy4_ihc_pre_norm_bf16");
    auto p_fused = g_ctx.pso("hy4_ihc_post_pre_norm_bf16");
    EXPECT_TRUE(p_post != nil && p_pre != nil && p_fused != nil);

    auto b_res_a = to_buffer(res_init.bf), b_res_b = to_buffer(res_init.bf);
    auto b_post_a = to_buffer(post_init), b_post_b = to_buffer(post_init);
    auto b_out_a = g_ctx.buf(static_cast<size_t>(T) * H * sizeof(uint16_t));
    auto b_out_b = g_ctx.buf(static_cast<size_t>(T) * H * sizeof(uint16_t));
    const IhcParams p{T, hc, H, 2.0f, 1e-6f, kNormEps};
    EXPECT_TRUE(run_pass([&](id<MTLComputeCommandEncoder> enc) {
        encode(enc, p_post, {sub.buffer(), post_norm.buffer(), b_post_a, b_res_a}, p, MTLSizeMake(T, 1, 1), 256);
        encode(enc, p_pre, {b_res_a, to_buffer(hc_fn), to_buffer(hc_scale), to_buffer(hc_base), pre_norm.buffer(), b_out_a, b_post_a},
               p, MTLSizeMake(T, 1, 1), 256);
        encode(enc, p_fused, {sub.buffer(), post_norm.buffer(), b_post_b, b_res_b, to_buffer(hc_fn), to_buffer(hc_scale), to_buffer(hc_base), pre_norm.buffer(), b_out_b},
               p, MTLSizeMake(T, 1, 1), 256);
    }));
    EXPECT_TRUE(std::memcmp(b_res_a.contents, b_res_b.contents, res_init.bf.size() * sizeof(uint16_t)) == 0);
    EXPECT_TRUE(std::memcmp(b_post_a.contents, b_post_b.contents, post_init.size() * sizeof(float)) == 0);
    EXPECT_TRUE(std::memcmp(b_out_a.contents, b_out_b.contents, static_cast<size_t>(T) * H * sizeof(uint16_t)) == 0);
}

/** Checks 4-contiguous-tile Split-K linear and active-expert Split-K MoE kernels on non-Hy4.1 shapes. */
static void test_splitk_linear_and_active_moe_parity() {
    Rng rng(94);
    const uint32_t M = 4, N = 256, K = 384, S = 4;
    const Fitq2Experts ex = make_experts(rng, N, K, {"fq5"});
    const auto& d = ex.descs.front();
    const std::vector<float> x_rot = random_f32(rng, static_cast<size_t>(M) * K, -2.0f, 2.0f);

    auto p_ref = g_ctx.pso_const_u32("hy4_fitq2_linear_small_sc", d.dn_code_id, 21);
    auto p_sk = g_ctx.pso_const_u32("hy4_fitq2_linear_small_splitk_sc", d.dn_code_id, 21);
    auto p_red = g_ctx.pso("hy4_fitq2_linear_splitk_reduce");
    EXPECT_TRUE(p_ref != nil && p_sk != nil && p_red != nil);

    struct LinearSmallP { uint32_t M, N, K; float unit, centre; uint32_t out_fp32; };
    struct SplitKP { uint32_t M, N, K, S; float unit, centre; uint32_t out_fp32; };
    auto bx = to_buffer(x_rot), bs = to_buffer(ex.dn_streams), br = to_buffer(ex.dn_srow);
    auto b_ref = g_ctx.buf(static_cast<size_t>(M) * N * sizeof(float));
    auto b_part = g_ctx.buf(static_cast<size_t>(M) * S * N * sizeof(float));
    auto b_sk = g_ctx.buf(static_cast<size_t>(M) * N * sizeof(float));
    EXPECT_TRUE(run_pass([&](id<MTLComputeCommandEncoder> enc) {
        encode(enc, p_ref, {bx, bs, br, b_ref, b_ref}, LinearSmallP{M, N, K, d.dn_unit, d.dn_centre, 1u}, MTLSizeMake(N / 16u, 1, 1), 256);
        encode(enc, p_sk, {bx, bs, b_part}, SplitKP{M, N, K, S, d.dn_unit, d.dn_centre, 1u}, MTLSizeMake(N / 64u, S, 1), 256);
        [enc setComputePipelineState:p_red];
        [enc setBuffer:b_part offset:0 atIndex:0];
        [enc setBuffer:br offset:0 atIndex:1];
        [enc setBuffer:b_sk offset:0 atIndex:2];
        [enc setBuffer:b_sk offset:0 atIndex:3];
        SplitKP sp{M, N, K, S, d.dn_unit, d.dn_centre, 1u};
        [enc setBytes:&sp length:sizeof(sp) atIndex:4];
        [enc dispatchThreads:MTLSizeMake(N, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }));
    EXPECT_TRUE(rel_l2(read_f32(b_sk, static_cast<size_t>(M) * N), read_f32(b_ref, static_cast<size_t>(M) * N)) < 1e-5);

    auto p_sk1 = g_ctx.pso_const_u32("hy4_fitq2_linear_small_splitk_sc", d.dn_code_id, 21);
    auto b_sk1 = g_ctx.buf(N * sizeof(float));
    EXPECT_TRUE(run_pass([&](id<MTLComputeCommandEncoder> enc) {
        encode(enc, p_sk1, {bx, bs, b_part}, SplitKP{1u, N, K, S, d.dn_unit, d.dn_centre, 1u}, MTLSizeMake(N / 64u, S, 1), 256);
        [enc setComputePipelineState:p_red];
        [enc setBuffer:b_part offset:0 atIndex:0];
        [enc setBuffer:br offset:0 atIndex:1];
        [enc setBuffer:b_sk1 offset:0 atIndex:2];
        [enc setBuffer:b_sk1 offset:0 atIndex:3];
        SplitKP sp{1u, N, K, S, d.dn_unit, d.dn_centre, 1u};
        [enc setBytes:&sp length:sizeof(sp) atIndex:4];
        [enc dispatchThreads:MTLSizeMake(N, 1u, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }));
    const std::vector<float> sk_m = read_f32(b_sk, static_cast<size_t>(M) * N);
    const std::vector<float> sk_1 = read_f32(b_sk1, N);
    EXPECT_TRUE(std::memcmp(sk_m.data(), sk_1.data(), N * sizeof(float)) == 0);

    const uint32_t T = 3, K_top = 3, E = 5, D = 256, inter = 256;
    const Fitq2Experts mx = make_experts(rng, D, inter, std::vector<const char*>(E, "fq3"));
    const std::vector<int32_t> ids = {0, 2, 4, 2, 0, 1, 4, 2, 0};
    const std::vector<float> wts = random_f32(rng, T * K_top, 0.1f, 2.0f);
    const std::vector<float> x_m = random_f32(rng, T * D, -2.0f, 2.0f);
    auto p_sort = g_ctx.pso("hy4_moe_group_sort_active");
    auto p_gu_t1 = g_ctx.pso_const_u32("hy4_fitq2_moe_gu_sk_t1_sc", mx.descs[0].gu_code_id, 21);
    auto p_gu_act = g_ctx.pso_const_u32("hy4_fitq2_moe_gu_sk_active_sc", mx.descs[0].gu_code_id, 21);
    auto p_dn_t1 = g_ctx.pso_const_u32("hy4_fitq2_moe_dn_t1_sc", mx.descs[0].dn_code_id, 21);
    auto p_dn_act = g_ctx.pso_const_u32("hy4_fitq2_moe_dn_active_sc", mx.descs[0].dn_code_id, 21);
    EXPECT_TRUE(p_sort != nil && p_gu_t1 != nil && p_gu_act != nil && p_dn_t1 != nil && p_dn_act != nil);
    struct SortActP { uint32_t T, K, E, gu_bx, dn_bx; };
    struct GuSkP { uint32_t T, K_top, E, D, inter2; };
    struct DnP { uint32_t T, K_top, E, D, inter; };
    auto b_xm = to_buffer(x_m), b_ids = to_buffer(ids), b_wts = to_buffer(wts), b_desc = to_buffer(mx.descs);
    auto b_gu = to_buffer(mx.gu_streams), b_gus = to_buffer(mx.gu_srow), b_dn = to_buffer(mx.dn_streams), b_dns = to_buffer(mx.dn_srow);
    auto b_off = g_ctx.buf(E * 4u), b_cnt = g_ctx.buf(E * 4u), b_sorted = g_ctx.buf(T * K_top * 4u);
    auto b_act_e = g_ctx.buf(E * 4u), b_grids = g_ctx.buf(6u * 4u);
    auto b_yt_m = g_ctx.buf(T * K_top * 2u * inter * 4u), b_yt_1 = g_ctx.buf(K_top * 2u * inter * 4u);
    auto b_act_in = to_buffer(random_f32(rng, T * K_top * inter, -2.0f, 2.0f));
    auto b_do_m = g_ctx.buf(T * K_top * D * 4u), b_do_1 = g_ctx.buf(K_top * D * 4u);
    EXPECT_TRUE(run_pass([&](id<MTLComputeCommandEncoder> enc) {
        encode(enc, p_sort, {b_ids, b_off, b_cnt, b_sorted, b_act_e, b_grids}, SortActP{T, K_top, E, 2u * inter / 16u, D / 64u}, MTLSizeMake(1, 1, 1), 256);
        [enc setComputePipelineState:p_gu_act];
        std::vector<BufAt> gb = {b_xm, b_off, b_cnt, b_sorted, b_act_e, b_desc, b_gu, b_gus, b_yt_m};
        for (size_t i = 0; i < gb.size(); ++i) [enc setBuffer:gb[i].b offset:gb[i].off atIndex:i];
        GuSkP gp{T, K_top, E, D, 2u * inter};
        [enc setBytes:&gp length:sizeof(gp) atIndex:gb.size()];
        [enc dispatchThreadgroupsWithIndirectBuffer:b_grids indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc setComputePipelineState:p_dn_act];
        std::vector<BufAt> db = {b_act_in, b_wts, b_off, b_cnt, b_sorted, b_act_e, b_desc, b_dn, b_dns, b_do_m};
        for (size_t i = 0; i < db.size(); ++i) [enc setBuffer:db[i].b offset:db[i].off atIndex:i];
        DnP dp{T, K_top, E, D, inter};
        [enc setBytes:&dp length:sizeof(dp) atIndex:db.size()];
        [enc dispatchThreadgroupsWithIndirectBuffer:b_grids indirectBufferOffset:12 threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        encode(enc, p_gu_t1, {b_xm, b_ids, b_desc, b_gu, b_gus, b_yt_1}, GuSkP{1u, K_top, E, D, 2u * inter}, MTLSizeMake(2u * inter / 16u, K_top, 1), 256);
        encode(enc, p_dn_t1, {b_act_in, b_ids, b_wts, b_desc, b_dn, b_dns, b_do_1}, DnP{1u, K_top, E, D, inter}, MTLSizeMake(D / 64u, K_top, 1), 256);
    }));
    EXPECT_TRUE(std::memcmp(b_yt_m.contents, b_yt_1.contents, K_top * 2u * inter * sizeof(float)) == 0);
    EXPECT_TRUE(std::memcmp(b_do_m.contents, b_do_1.contents, K_top * D * sizeof(float)) == 0);

    auto p_mid_desc = g_ctx.pso("hy4_moe_mid_clamped_swiglu_rot_desc_f32");
    auto p_gu_fused = g_ctx.pso("hy4_fitq2_moe_fused_gu_clamped_swiglu_rot_f32");
    EXPECT_TRUE(p_mid_desc != nil && p_gu_fused != nil);
    auto b_act_desc = g_ctx.buf(T * K_top * inter * sizeof(float));
    auto b_act_fused = g_ctx.buf(T * K_top * inter * sizeof(float));
    const size_t sign_words = inter / 32u;
    std::vector<uint32_t> multi_signs(E * sign_words);
    for (size_t i = 0; i < multi_signs.size(); ++i) multi_signs[i] = static_cast<uint32_t>(rng.bits());
    auto multi_descs = mx.descs;
    for (uint32_t e = 0; e < E; ++e) multi_descs[e].dn_isigns_off = e * sign_words;
    auto b_mdescs = to_buffer(multi_descs);
    auto b_dnsg = to_buffer(multi_signs);
    EXPECT_TRUE(multi_descs[2].dn_isigns_off > 0u);
    EXPECT_TRUE(run_pass([&](id<MTLComputeCommandEncoder> enc) {
        encode(enc, p_mid_desc, {b_yt_m, b_ids, b_mdescs, b_dnsg, b_act_desc},
               MoeMidParams{T * K_top, inter, 128u, 10.0f}, MTLSizeMake(inter / 128u, T * K_top, 1), 32);
        encode(enc, p_gu_fused, {b_xm, b_ids, b_mdescs, b_gu, b_gus, b_dnsg, b_act_fused},
               MoeGuParams{T, K_top, D, inter, 128u, 10.0f}, MTLSizeMake(inter / 128u, T * K_top, 1), 256);
    }));
    EXPECT_TRUE(rel_l2(read_f32(b_act_desc, T * K_top * inter), read_f32(b_act_fused, T * K_top * inter)) < 1e-5);
}

/** Verifies exact bit parity between T=1 and T=17,20,24 for packed linear, Split-K linear, and active MoE kernels. */
static void test_packed_verify_rows_17_20_24_bit_parity() {
    Rng rng(107);
    const uint32_t max_t = 24u, N = 256u, K = 512u, S = 8u;
    const Fitq2Experts ex = make_experts(rng, K, N, {"fq3"});
    const auto& d = ex.descs[0];
    const std::vector<float> x = random_f32(rng, static_cast<size_t>(max_t) * K, -2.0f, 2.0f);
    auto bx = to_buffer(x), bs = to_buffer(ex.dn_streams), br = to_buffer(ex.dn_srow);
    auto p_lin1 = g_ctx.pso_const_u32("hy4_fitq2_linear_small_sc", d.dn_code_id, 21);
    auto p_sk1 = g_ctx.pso_const_u32("hy4_fitq2_linear_small_splitk_sc", d.dn_code_id, 21);
    auto p_red = g_ctx.pso("hy4_fitq2_linear_splitk_reduce");
    EXPECT_TRUE(p_lin1 != nil && p_sk1 != nil && p_red != nil);
    struct LinP { uint32_t M, N, K; float unit, centre; uint32_t out_fp32; };
    struct SplitKP { uint32_t M, N, K, S; float unit, centre; uint32_t out_fp32; };

    auto b_ref_lin = g_ctx.buf(static_cast<size_t>(max_t) * N * sizeof(float));
    auto b_ref_sk = g_ctx.buf(static_cast<size_t>(max_t) * N * sizeof(float));
    auto b_part = g_ctx.buf(static_cast<size_t>(max_t) * S * N * sizeof(float));
    for (uint32_t t = 0u; t < max_t; ++t) {
        EXPECT_TRUE(run_pass([&](id<MTLComputeCommandEncoder> enc) {
            encode(enc, p_lin1, {{bx, static_cast<size_t>(t) * K * 4u}, bs, br, {b_ref_lin, static_cast<size_t>(t) * N * 4u}, {b_ref_lin, static_cast<size_t>(t) * N * 4u}},
                   LinP{1u, N, K, d.dn_unit, d.dn_centre, 1u}, MTLSizeMake(N / 16u, 1, 1), 256);
            encode(enc, p_sk1, {{bx, static_cast<size_t>(t) * K * 4u}, bs, b_part},
                   SplitKP{1u, N, K, S, d.dn_unit, d.dn_centre, 1u}, MTLSizeMake(N / 64u, S, 1), 256);
            [enc setComputePipelineState:p_red];
            [enc setBuffer:b_part offset:0 atIndex:0];
            [enc setBuffer:br offset:0 atIndex:1];
            [enc setBuffer:b_ref_sk offset:static_cast<size_t>(t) * N * 4u atIndex:2];
            [enc setBuffer:b_ref_sk offset:static_cast<size_t>(t) * N * 4u atIndex:3];
            SplitKP sp{1u, N, K, S, d.dn_unit, d.dn_centre, 1u};
            [enc setBytes:&sp length:sizeof(sp) atIndex:4];
            [enc dispatchThreads:MTLSizeMake(N, 1u, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }));
    }
    const std::vector<float> ref_lin = read_f32(b_ref_lin, static_cast<size_t>(max_t) * N);
    const std::vector<float> ref_sk = read_f32(b_ref_sk, static_cast<size_t>(max_t) * N);
    for (const uint32_t T : {17u, 20u, 24u}) {
        auto b_got_lin = g_ctx.buf(static_cast<size_t>(T) * N * sizeof(float));
        auto b_got_sk = g_ctx.buf(static_cast<size_t>(T) * N * sizeof(float));
        EXPECT_TRUE(run_pass([&](id<MTLComputeCommandEncoder> enc) {
            encode(enc, p_lin1, {bx, bs, br, b_got_lin, b_got_lin},
                   LinP{T, N, K, d.dn_unit, d.dn_centre, 1u}, MTLSizeMake(N / 16u, 1, 1), 256);
            encode(enc, p_sk1, {bx, bs, b_part},
                   SplitKP{T, N, K, S, d.dn_unit, d.dn_centre, 1u}, MTLSizeMake(N / 64u, S, 1), 256);
            [enc setComputePipelineState:p_red];
            [enc setBuffer:b_part offset:0 atIndex:0];
            [enc setBuffer:br offset:0 atIndex:1];
            [enc setBuffer:b_got_sk offset:0 atIndex:2];
            [enc setBuffer:b_got_sk offset:0 atIndex:3];
            SplitKP sp{T, N, K, S, d.dn_unit, d.dn_centre, 1u};
            [enc setBytes:&sp length:sizeof(sp) atIndex:4];
            [enc dispatchThreads:MTLSizeMake(N, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }));
        const std::vector<float> got_lin = read_f32(b_got_lin, static_cast<size_t>(T) * N);
        const std::vector<float> got_sk = read_f32(b_got_sk, static_cast<size_t>(T) * N);
        EXPECT_TRUE(std::memcmp(got_lin.data(), ref_lin.data(), static_cast<size_t>(T) * N * sizeof(float)) == 0);
        EXPECT_TRUE(std::memcmp(got_sk.data(), ref_sk.data(), static_cast<size_t>(T) * N * sizeof(float)) == 0);
    }

    auto p_mpp = g_ctx.pso_const_u32("hy4_fitq2_linear_mpp_sc", d.dn_code_id, 21);
    auto p_mpp_sk = g_ctx.pso_const_u32("hy4_fitq2_linear_mpp_splitk_sc", d.dn_code_id, 21);
    EXPECT_TRUE(p_mpp != nil && p_mpp_sk != nil);
    std::vector<uint16_t> xh(static_cast<size_t>(32u) * K, 0u);
    for (size_t i = 0; i < x.size(); ++i) xh[i] = ink::fitq2::f32_to_f16(x[i]);
    auto bxh = to_buffer(xh);
    auto b_ref_mpp = g_ctx.buf(static_cast<size_t>(max_t) * N * sizeof(float));
    auto b_ref_mppsk = g_ctx.buf(static_cast<size_t>(max_t) * N * sizeof(float));
    for (uint32_t t = 0u; t < max_t; ++t) {
        EXPECT_TRUE(run_pass([&](id<MTLComputeCommandEncoder> enc) {
            encode(enc, p_mpp, {{bxh, static_cast<size_t>(t) * K * 2u}, bs, br, {b_ref_mpp, static_cast<size_t>(t) * N * 4u}, {b_ref_mpp, static_cast<size_t>(t) * N * 4u}},
                   LinP{1u, N, K, d.dn_unit, d.dn_centre, 1u}, MTLSizeMake(N / 32u, 1, 1), 128);
            encode(enc, p_mpp_sk, {{bxh, static_cast<size_t>(t) * K * 2u}, bs, b_part},
                   SplitKP{1u, N, K, 4u, d.dn_unit, d.dn_centre, 1u}, MTLSizeMake(N / 32u, 4u, 1), 128);
            [enc setComputePipelineState:p_red];
            [enc setBuffer:b_part offset:0 atIndex:0];
            [enc setBuffer:br offset:0 atIndex:1];
            [enc setBuffer:b_ref_mppsk offset:static_cast<size_t>(t) * N * 4u atIndex:2];
            [enc setBuffer:b_ref_mppsk offset:static_cast<size_t>(t) * N * 4u atIndex:3];
            SplitKP sp{1u, N, K, 4u, d.dn_unit, d.dn_centre, 1u};
            [enc setBytes:&sp length:sizeof(sp) atIndex:4];
            [enc dispatchThreads:MTLSizeMake(N, 1u, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }));
    }
    const std::vector<float> ref_mpp = read_f32(b_ref_mpp, static_cast<size_t>(max_t) * N);
    const std::vector<float> ref_mppsk = read_f32(b_ref_mppsk, static_cast<size_t>(max_t) * N);
    EXPECT_TRUE(rel_l2(ref_mpp, ref_lin) < 2e-3);
    EXPECT_TRUE(rel_l2(ref_mppsk, ref_lin) < 2e-3);
    for (const uint32_t T : {5u, 8u, 9u, 16u, 17u, 20u, 24u}) {
        auto b_got_mpp = g_ctx.buf(static_cast<size_t>(T) * N * sizeof(float));
        auto b_got_mppsk = g_ctx.buf(static_cast<size_t>(T) * N * sizeof(float));
        EXPECT_TRUE(run_pass([&](id<MTLComputeCommandEncoder> enc) {
            encode(enc, p_mpp, {bxh, bs, br, b_got_mpp, b_got_mpp},
                   LinP{T, N, K, d.dn_unit, d.dn_centre, 1u}, MTLSizeMake(N / 32u, 1, 1), 128);
            encode(enc, p_mpp_sk, {bxh, bs, b_part},
                   SplitKP{T, N, K, 4u, d.dn_unit, d.dn_centre, 1u}, MTLSizeMake(N / 32u, 4u, 1), 128);
            [enc setComputePipelineState:p_red];
            [enc setBuffer:b_part offset:0 atIndex:0];
            [enc setBuffer:br offset:0 atIndex:1];
            [enc setBuffer:b_got_mppsk offset:0 atIndex:2];
            [enc setBuffer:b_got_mppsk offset:0 atIndex:3];
            SplitKP sp{T, N, K, 4u, d.dn_unit, d.dn_centre, 1u};
            [enc setBytes:&sp length:sizeof(sp) atIndex:4];
            [enc dispatchThreads:MTLSizeMake(N, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }));
        const std::vector<float> got_mpp = read_f32(b_got_mpp, static_cast<size_t>(T) * N);
        const std::vector<float> got_mppsk = read_f32(b_got_mppsk, static_cast<size_t>(T) * N);
        EXPECT_TRUE(std::memcmp(got_mpp.data(), ref_mpp.data(), static_cast<size_t>(T) * N * sizeof(float)) == 0);
        EXPECT_TRUE(std::memcmp(got_mppsk.data(), ref_mppsk.data(), static_cast<size_t>(T) * N * sizeof(float)) == 0);
    }

    const uint32_t K_top = 4u, E = 8u, D = 256u, inter = 256u;
    const Fitq2Experts mx = make_experts(rng, D, inter, std::vector<const char*>(E, "fq3"));
    std::vector<int32_t> ids(static_cast<size_t>(max_t) * K_top);
    for (uint32_t t = 0u; t < max_t; ++t) {
        for (uint32_t k = 0u; k < K_top; ++k) ids[static_cast<size_t>(t) * K_top + k] = static_cast<int32_t>((t + k * 2u) % E);
    }
    const std::vector<float> wts = random_f32(rng, static_cast<size_t>(max_t) * K_top, 0.1f, 2.0f);
    const std::vector<float> x_m = random_f32(rng, static_cast<size_t>(max_t) * D, -2.0f, 2.0f);
    const std::vector<float> act_m = random_f32(rng, static_cast<size_t>(max_t) * K_top * inter, -2.0f, 2.0f);
    auto p_sort = g_ctx.pso("hy4_moe_group_sort_active");
    auto p_gu_t1 = g_ctx.pso_const_u32("hy4_fitq2_moe_gu_sk_t1_sc", mx.descs[0].gu_code_id, 21);
    auto p_gu_act = g_ctx.pso_const_u32("hy4_fitq2_moe_gu_sk_active_sc", mx.descs[0].gu_code_id, 21);
    auto p_dn_t1 = g_ctx.pso_const_u32("hy4_fitq2_moe_dn_t1_sc", mx.descs[0].dn_code_id, 21);
    auto p_dn_act = g_ctx.pso_const_u32("hy4_fitq2_moe_dn_active_sc", mx.descs[0].dn_code_id, 21);
    EXPECT_TRUE(p_sort != nil && p_gu_t1 != nil && p_gu_act != nil && p_dn_t1 != nil && p_dn_act != nil);
    struct SortActP { uint32_t T, K, E, gu_bx, dn_bx; };
    struct GuSkP { uint32_t T, K_top, E, D, inter2; };
    struct DnP { uint32_t T, K_top, E, D, inter; };
    auto b_xm = to_buffer(x_m), b_act = to_buffer(act_m), b_ids = to_buffer(ids), b_wts = to_buffer(wts), b_desc = to_buffer(mx.descs);
    auto b_gu = to_buffer(mx.gu_streams), b_gus = to_buffer(mx.gu_srow), b_dn = to_buffer(mx.dn_streams), b_dns = to_buffer(mx.dn_srow);
    auto b_off = g_ctx.buf(E * 4u), b_cnt = g_ctx.buf(E * 4u), b_sorted = g_ctx.buf(max_t * K_top * 4u);
    auto b_act_e = g_ctx.buf(E * 4u), b_grids = g_ctx.buf(6u * 4u);
    auto b_yt_ref = g_ctx.buf(max_t * K_top * 2u * inter * 4u), b_do_ref = g_ctx.buf(max_t * K_top * D * 4u);
    for (uint32_t t = 0u; t < max_t; ++t) {
        EXPECT_TRUE(run_pass([&](id<MTLComputeCommandEncoder> enc) {
            encode(enc, p_gu_t1,
                   {{b_xm, static_cast<size_t>(t) * D * 4u}, {b_ids, static_cast<size_t>(t) * K_top * 4u}, b_desc, b_gu, b_gus,
                    {b_yt_ref, static_cast<size_t>(t) * K_top * 2u * inter * 4u}},
                   GuSkP{1u, K_top, E, D, 2u * inter}, MTLSizeMake(2u * inter / 16u, K_top, 1), 256);
            encode(enc, p_dn_t1,
                   {{b_act, static_cast<size_t>(t) * K_top * inter * 4u}, {b_ids, static_cast<size_t>(t) * K_top * 4u},
                    {b_wts, static_cast<size_t>(t) * K_top * 4u}, b_desc, b_dn, b_dns,
                    {b_do_ref, static_cast<size_t>(t) * K_top * D * 4u}},
                   DnP{1u, K_top, E, D, inter}, MTLSizeMake(D / 64u, K_top, 1), 256);
        }));
    }
    const std::vector<float> yt_ref = read_f32(b_yt_ref, static_cast<size_t>(max_t) * K_top * 2u * inter);
    const std::vector<float> do_ref = read_f32(b_do_ref, static_cast<size_t>(max_t) * K_top * D);
    for (const uint32_t T : {17u, 20u, 24u}) {
        auto b_yt_m = g_ctx.buf(static_cast<size_t>(T) * K_top * 2u * inter * 4u);
        auto b_do_m = g_ctx.buf(static_cast<size_t>(T) * K_top * D * 4u);
        EXPECT_TRUE(run_pass([&](id<MTLComputeCommandEncoder> enc) {
            encode(enc, p_sort, {b_ids, b_off, b_cnt, b_sorted, b_act_e, b_grids},
                   SortActP{T, K_top, E, 2u * inter / 16u, D / 64u}, MTLSizeMake(1, 1, 1), 256);
            [enc setComputePipelineState:p_gu_act];
            std::vector<BufAt> gb = {b_xm, b_off, b_cnt, b_sorted, b_act_e, b_desc, b_gu, b_gus, b_yt_m};
            for (size_t i = 0; i < gb.size(); ++i) [enc setBuffer:gb[i].b offset:gb[i].off atIndex:i];
            GuSkP gp{T, K_top, E, D, 2u * inter};
            [enc setBytes:&gp length:sizeof(gp) atIndex:gb.size()];
            [enc dispatchThreadgroupsWithIndirectBuffer:b_grids indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc setComputePipelineState:p_dn_act];
            std::vector<BufAt> db = {b_act, b_wts, b_off, b_cnt, b_sorted, b_act_e, b_desc, b_dn, b_dns, b_do_m};
            for (size_t i = 0; i < db.size(); ++i) [enc setBuffer:db[i].b offset:db[i].off atIndex:i];
            DnP dp{T, K_top, E, D, inter};
            [enc setBytes:&dp length:sizeof(dp) atIndex:db.size()];
            [enc dispatchThreadgroupsWithIndirectBuffer:b_grids indirectBufferOffset:12 threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }));
        const std::vector<float> yt_m = read_f32(b_yt_m, static_cast<size_t>(T) * K_top * 2u * inter);
        const std::vector<float> do_m = read_f32(b_do_m, static_cast<size_t>(T) * K_top * D);
        EXPECT_TRUE(std::memcmp(yt_m.data(), yt_ref.data(), yt_m.size() * sizeof(float)) == 0);
        EXPECT_TRUE(std::memcmp(do_m.data(), do_ref.data(), do_m.size() * sizeof(float)) == 0);
    }
}

/** Verifies split hidden/embed DFly2.1 logit-correction prep matches the fused 2*H projection path. */
static void test_dfly_lc_split_prep_parity() {
    Rng rng(108);
    const uint32_t G = 4u, H = 128u, inter = 64u, V = 32u;
    const Bf16Tensor hidden = random_bf16(rng, static_cast<size_t>(G) * H, -1.0f, 1.0f);
    const Bf16Tensor embed = random_bf16(rng, static_cast<size_t>(V) * H, -1.0f, 1.0f);
    const Bf16Tensor hnorm = random_bf16(rng, H, 0.5f, 1.5f);
    const Bf16Tensor enorm = random_bf16(rng, H, 0.5f, 1.5f);
    const Bf16Tensor gate_w = random_bf16(rng, static_cast<size_t>(inter) * 2u * H, -0.2f, 0.2f);
    const Bf16Tensor up_w = random_bf16(rng, static_cast<size_t>(inter) * 2u * H, -0.2f, 0.2f);
    const std::vector<int32_t> prev = {3, 17, 0, 31};

    auto p_prep = g_ctx.pso("hy4_dfly_lc_prep_bf16");
    auto p_small = g_ctx.pso("nc_bf16_linear_small_t");
    auto p_swiglu = g_ctx.pso("hy4_swiglu_bf16");
    auto p_norm = g_ctx.pso("hy4_rmsnorm_bf16");
    auto p_enorm = g_ctx.pso("hy4_dfly_lc_embed_norm_bf16");
    auto p_strided = g_ctx.pso("hy4_bf16_linear_strided_t");
    auto p_swadd = g_ctx.pso("hy4_dfly_swiglu_add_bf16");
    EXPECT_TRUE(p_prep != nil && p_small != nil && p_swiglu != nil && p_norm != nil && p_enorm != nil && p_strided != nil && p_swadd != nil);

    struct LcPrepP { uint32_t G, H, vocab; float eps; };
    struct NormP { uint32_t T, H; float eps; };
    struct NcLinP { uint32_t M, N, K, out_fp32, use_f32_scale; float clamp_relu2_scale; };
    struct StridedP { uint32_t M, N, K, ldw, w_off; };
    struct SwiP { uint32_t n; float limit; };

    auto b_comb = g_ctx.buf(static_cast<size_t>(G) * 2u * H * 2u);
    auto b_mg = g_ctx.buf(static_cast<size_t>(G) * inter * 2u);
    auto b_mu = g_ctx.buf(static_cast<size_t>(G) * inter * 2u);
    auto b_ref = g_ctx.buf(static_cast<size_t>(G) * inter * 2u);
    auto b_hn = g_ctx.buf(static_cast<size_t>(G) * H * 2u);
    auto b_en = g_ctx.buf(static_cast<size_t>(G) * H * 2u);
    auto b_gh = g_ctx.buf(static_cast<size_t>(G) * inter * 2u);
    auto b_uh = g_ctx.buf(static_cast<size_t>(G) * inter * 2u);
    auto b_ge = g_ctx.buf(static_cast<size_t>(G) * inter * 2u);
    auto b_ue = g_ctx.buf(static_cast<size_t>(G) * inter * 2u);
    auto b_got = g_ctx.buf(static_cast<size_t>(G) * inter * 2u);
    auto b_prev = to_buffer(prev), b_gw = gate_w.buffer(), b_uw = up_w.buffer();

    EXPECT_TRUE(run_pass([&](id<MTLComputeCommandEncoder> enc) {
        encode(enc, p_prep, {hidden.buffer(), embed.buffer(), b_prev, hnorm.buffer(), enorm.buffer(), b_comb},
               LcPrepP{G, H, V, kNormEps}, MTLSizeMake(2, G, 1), 128);
        encode(enc, p_small, {b_comb, b_gw, b_mg, b_mg}, NcLinP{G, inter, 2u * H, 0u, 0u, 0.0f}, MTLSizeMake((inter + 3u) / 4u, 1, 1), 128);
        encode(enc, p_small, {b_comb, b_uw, b_mu, b_mu}, NcLinP{G, inter, 2u * H, 0u, 0u, 0.0f}, MTLSizeMake((inter + 3u) / 4u, 1, 1), 128);
        encode(enc, p_swiglu, {b_mg, b_mu, b_ref}, SwiP{G * inter, 0.0f}, MTLSizeMake((G * inter + 255u) / 256u, 1, 1), 256);

        encode(enc, p_norm, {hidden.buffer(), hnorm.buffer(), b_hn}, NormP{G, H, kNormEps}, MTLSizeMake(G, 1, 1), 256);
        encode(enc, p_strided, {b_hn, b_gw, b_gh}, StridedP{G, inter, H, 2u * H, 0u}, MTLSizeMake((inter + 3u) / 4u, 1, 1), 128);
        encode(enc, p_strided, {b_hn, b_uw, b_uh}, StridedP{G, inter, H, 2u * H, 0u}, MTLSizeMake((inter + 3u) / 4u, 1, 1), 128);
        encode(enc, p_enorm, {embed.buffer(), b_prev, enorm.buffer(), b_en}, LcPrepP{G, H, V, kNormEps}, MTLSizeMake(G, 1, 1), 128);
        encode(enc, p_strided, {b_en, b_gw, b_ge}, StridedP{G, inter, H, 2u * H, H}, MTLSizeMake((inter + 3u) / 4u, 1, 1), 128);
        encode(enc, p_strided, {b_en, b_uw, b_ue}, StridedP{G, inter, H, 2u * H, H}, MTLSizeMake((inter + 3u) / 4u, 1, 1), 128);
        encode(enc, p_swadd, {b_ge, b_ue, b_gh, b_uh, b_got}, SwiP{G * inter, 0.0f}, MTLSizeMake((G * inter + 255u) / 256u, 1, 1), 256);
    }));
    EXPECT_TRUE(rel_l2(read_bf16(b_got, static_cast<size_t>(G) * inter), read_bf16(b_ref, static_cast<size_t>(G) * inter)) < 2.0 * kBf16Tol);
}

/** Runs every Hy4.1-flash Metal parity test. */
static void run_all() {
    run_test("hy4_metal_embed_ihc", test_embed_ihc);
    run_test("hy4_metal_ihc_pre_norm_and_norm_post", test_ihc_pre_norm_and_norm_post);
    run_test("hy4_metal_ihc_head_norm", test_ihc_head_norm);
    run_test("hy4_metal_engram_norm_rows", test_engram_norm_rows);
    run_test("hy4_metal_engram_gate_add_and_placeholder_skip", test_engram_gate_add_and_placeholder_skip);
    run_test("hy4_metal_mla_prep_kv_rope_bf16_ring", test_mla_prep_kv_rope_bf16_ring);
    run_test("hy4_metal_mla_prep_kv_rope_fp8_split_scale", test_mla_prep_kv_rope_fp8_split_scale);
    run_test("hy4_metal_mla_absorb_q_rope_and_unabsorb_gate", test_mla_absorb_q_rope_and_unabsorb_gate);
    run_test("hy4_metal_mla_tiles_match_single_rows", test_mla_tiles_match_single_rows);
    run_test("hy4_metal_attention_steps_match_fp64", test_attention_steps_match_fp64);
    run_test("hy4_metal_listed_keys_match_single_rows", test_listed_keys_match_single_rows);
    run_test("hy4_metal_mla_attn_swa_ring_bf16", test_mla_attn_swa_ring_bf16);
    run_test("hy4_metal_mla_attn_sparse_and_dense_fp8", test_mla_attn_sparse_and_dense_fp8);
    run_test("hy4_metal_indexpool_token_key_and_gated_pool", test_indexpool_token_key_and_gated_pool);
    run_test("hy4_metal_indexpool_query_rope", test_indexpool_query_rope);
    run_test("hy4_metal_indexpool_score", test_indexpool_score);
    run_test("hy4_metal_indexpool_topk_select_full_context", test_indexpool_topk_select_full_context);
    run_test("hy4_metal_indexpool_matches_upstream", test_indexpool_matches_upstream);
    run_test("hy4_metal_latent_moe_route", test_latent_moe_route);
    run_test("hy4_metal_fitq2_moe_clamped_swiglu_parity", test_fitq2_moe_clamped_swiglu_parity);
    run_test("hy4_metal_fitq2_moe_down_per_expert_matches_fused", test_fitq2_moe_down_per_expert_matches_fused);
    run_test("hy4_metal_moe_grouped_blocks_match", test_moe_grouped_blocks_match);
    run_test("hy4_metal_packed_gemm_half_matches", test_packed_gemm_half_matches);
    run_test("hy4_metal_fitq2_linear_small_parity", test_fitq2_linear_small_parity);
    run_test("hy4_metal_moe_group_sort_512", test_moe_group_sort_512);
    run_test("hy4_metal_swiglu_bf16", test_swiglu_bf16);
    run_test("hy4_metal_dfly_mtp_fusion", test_dfly_mtp_fusion);
    run_test("hy4_metal_dfly_reuse_indices_and_attention_fp8", test_dfly_reuse_indices_and_attention_fp8);
    run_test("hy4_metal_dfly_logit_correction_and_confidence_bf16", test_dfly_logit_correction_and_confidence_bf16);
    run_test("hy4_metal_moe_decode_grouped_sc_parity_and_row_invariance", test_moe_decode_grouped_sc_parity_and_row_invariance);
    run_test("hy4_metal_mla_shared_kv_decode_parity", test_mla_shared_kv_decode_parity);
    run_test("hy4_metal_ihc_post_pre_fused_bit_exact", test_ihc_post_pre_fused_bit_exact);
    run_test("hy4_metal_splitk_linear_and_active_moe_parity", test_splitk_linear_and_active_moe_parity);
    run_test("hy4_metal_packed_verify_rows_17_20_24_bit_parity", test_packed_verify_rows_17_20_24_bit_parity);
    run_test("hy4_metal_dfly_lc_split_prep_parity", test_dfly_lc_split_prep_parity);
}

}
