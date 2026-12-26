#include "fitq2_format.hpp"
#include "hy4_engram_golden.hpp"
#include "hy4_indexpool_golden.hpp"
#include "models/hy4_flash/dfly_reference.hpp"
#include "models/hy4_flash/reference.hpp"
#include "models/qwen4/fitq_weights.hpp"
#include "test_hy4_flash_rocm_common.hpp"
#include <array>
#include <memory>
#include <set>

namespace {

using namespace hy4_rocm_test;
using namespace ink::hy4_rocm;
namespace ref = ink::hy4_flash_ref;
namespace dref = ink::hy4_flash_dfly_ref;

constexpr float kEps = 1e-5f;
constexpr float kEngramEps = ink::kHy4EngramNormEps;
constexpr float kBf16Tol = 0.01f;

void test_rmsnorm() {
    const int T = 5, H = 1024;
    In x(normal(static_cast<size_t>(T) * H, 4.0f)), w(normal(H, 0.3f, 1.0f));
    Buf<Bf16> y(static_cast<size_t>(T) * H);
    launch_hy4_rmsnorm_bf16(x.d.d, w.d.d, y.d, T, H, kEps, nullptr);
    std::vector<float> r(x.h.size());
    for (int t = 0; t < T; ++t) dref::rmsnorm_f32(x.h.data() + t * H, w.h.data(), r.data() + t * H, H, kEps);
    check("hy4_rmsnorm_matches_reference", near_ref("rmsnorm", y, r, kBf16Tol));
}

void test_linear() {
    bool ok = true;
    for (const auto& [T, N, K] : {std::array<int, 3>{1, 512, 3072}, std::array<int, 3>{35, 200, 88}}) {
        In x(normal(static_cast<size_t>(T) * K, 1.0f)), w(normal(static_cast<size_t>(N) * K, 0.05f)), b(normal(N, 1.0f));
        Buf<Bf16> narrow(static_cast<size_t>(T) * N);
        Buf<float> wide(narrow.n);
        launch_hy4_linear(x.d.d, w.d.d, b.d.d, narrow.d, nullptr, T, N, K, nullptr);
        launch_hy4_linear(x.d.d, w.d.d, nullptr, nullptr, wide.d, T, N, K, nullptr);
        std::vector<float> r(narrow.n), rb(narrow.n);
        for (int t = 0; t < T; ++t) {
            for (int n = 0; n < N; ++n) {
                double acc = 0.0;
                for (int k = 0; k < K; ++k) acc += static_cast<double>(x.h[static_cast<size_t>(t) * K + k]) * w.h[static_cast<size_t>(n) * K + k];
                r[static_cast<size_t>(t) * N + n] = static_cast<float>(acc);
                rb[static_cast<size_t>(t) * N + n] = static_cast<float>(acc + b.h[static_cast<size_t>(n)]);
            }
        }
        ok = near_ref("linear bf16", narrow, rb, kBf16Tol) && near_ref("linear f32", wide.get(), r, 1e-5f) && ok;
    }
    check("hy4_linear_matches_formula", ok);
}

/** Mixing 37 rows of another shape must match the formula and give each row the bits it gets alone. */
void test_ihc_pre_batches() {
    const int T = 37, hc = 3, H = 208;
    const size_t flat = static_cast<size_t>(hc) * H;
    In x(normal(T * flat, 1.0f));
    const auto fn = normal(2 * hc * flat, 0.05f);
    const std::vector<float> scale = {0.7f, -0.4f};
    const auto base = normal(2 * hc, 0.8f);
    Buf<float> d_fn(fn), d_scale(scale), d_base(base);
    Buf<Bf16> y(static_cast<size_t>(T) * H), one_y(static_cast<size_t>(T) * H);
    Buf<float> post(static_cast<size_t>(T) * hc), one_post(static_cast<size_t>(T) * hc);
    launch_hy4_ihc_pre(x.d.d, d_fn.d, d_scale.d, d_base.d, y.d, post.d, T, hc, H, 2.0f, 1e-6f, kEps, nullptr);
    for (int t = 0; t < T; ++t) {
        launch_hy4_ihc_pre(
            x.d.d + t * flat, d_fn.d, d_scale.d, d_base.d, one_y.d + static_cast<size_t>(t) * H, one_post.d + static_cast<size_t>(t) * hc, 1, hc,
            H, 2.0f, 1e-6f, kEps, nullptr);
    }
    std::vector<float> ry(static_cast<size_t>(T) * H), rp(static_cast<size_t>(T) * hc);
    ref::ihc_pre(x.h.data(), fn.data(), scale.data(), base.data(), ry.data(), rp.data(), T, hc, H);
    const bool near = near_ref("ihc_pre rows y", y, ry, kBf16Tol) && near_ref("ihc_pre rows post", post.get(), rp, 1e-4f);
    check("hy4_ihc_pre_of_many_rows_matches_reference", near);
    const auto all = y.get(), single = one_y.get();
    const auto all_post = post.get(), single_post = one_post.get();
    check("hy4_ihc_pre_rows_have_the_bits_of_single_rows",
          std::memcmp(all.data(), single.data(), all.size() * sizeof(all[0])) == 0 && all_post == single_post);
    const uint32_t ld = static_cast<uint32_t>(flat) + 24u;
    std::vector<float> spread(static_cast<size_t>(T) * ld, 7.0f);
    for (int t = 0; t < T; ++t) std::copy_n(x.h.begin() + t * flat, flat, spread.begin() + static_cast<size_t>(t) * ld);
    In wide(spread);
    launch_hy4_ihc_pre(wide.d.d, d_fn.d, d_scale.d, d_base.d, one_y.d, one_post.d, T, hc, H, 2.0f, 1e-6f, kEps, nullptr, ld);
    const auto gap_y = one_y.get();
    bool same = std::memcmp(all.data(), gap_y.data(), all.size() * sizeof(all[0])) == 0 && one_post.get() == all_post;
    launch_hy4_rmsnorm_ihc_post(y.d, nullptr, post.d, x.d.d, T, hc, H, kEps, nullptr);
    launch_hy4_rmsnorm_ihc_post(y.d, nullptr, post.d, wide.d.d, T, hc, H, kEps, nullptr, ld);
    const auto dense = x.d.get(), apart = wide.d.get();
    for (int t = 0; t < T; ++t) {
        same = std::memcmp(dense.data() + t * flat, apart.data() + static_cast<size_t>(t) * ld, flat * sizeof(dense[0])) == 0 && same;
    }
    check("hy4_ihc_rows_with_gaps_have_the_bits_of_dense_rows", same);
}

void test_ihc_pre_post_head() {
    const int T = 3, hc = 4, H = 3072;
    const size_t flat = static_cast<size_t>(hc) * H;
    In x(normal(T * flat, 1.0f));
    const auto fn = normal(2 * hc * flat, 0.02f);
    const std::vector<float> scale = {0.7f, -0.4f};
    const auto base = normal(2 * hc, 0.8f);
    Buf<float> d_fn(fn), d_scale(scale), d_base(base);
    Buf<Bf16> y(static_cast<size_t>(T) * H);
    Buf<float> post(static_cast<size_t>(T) * hc);
    launch_hy4_ihc_pre(x.d.d, d_fn.d, d_scale.d, d_base.d, y.d, post.d, T, hc, H, 2.0f, 1e-6f, kEps, nullptr);
    std::vector<float> ry(static_cast<size_t>(T) * H), rp(static_cast<size_t>(T) * hc);
    ref::ihc_pre(x.h.data(), fn.data(), scale.data(), base.data(), ry.data(), rp.data(), T, hc, H);
    const bool pre_y = near_ref("ihc_pre y", y, ry, kBf16Tol);
    const bool pre_post = near_ref("ihc_pre post", post.get(), rp, 1e-4f);
    check("hy4_ihc_pre_matches_reference", pre_y && pre_post);
    test_ihc_pre_batches();

    In sub(normal(static_cast<size_t>(T) * H, 3.0f));
    In norm(normal(H, 0.2f, 1.0f));
    Buf<float> d_post(rp);
    bool post_ok = true;
    for (bool with_norm : {true, false}) {
        In residual(x.h);
        launch_hy4_rmsnorm_ihc_post(
            sub.d.d, with_norm ? norm.d.d : nullptr, d_post.d, residual.d.d, T, hc, H, kEps, nullptr);
        std::vector<float> s = sub.h;
        if (with_norm) {
            for (int t = 0; t < T; ++t) {
                const size_t off = static_cast<size_t>(t) * H;
                dref::rmsnorm_f32(sub.h.data() + off, norm.h.data(), s.data() + off, H, kEps);
            }
        }
        std::vector<float> rr = x.h;
        ref::ihc_post(s.data(), rp.data(), rr.data(), T, hc, H);
        post_ok = near_ref(with_norm ? "ihc_post normed" : "ihc_post raw", residual.d, rr, kBf16Tol) && post_ok;
    }
    check("hy4_rmsnorm_ihc_post_matches_reference", post_ok);

    const auto head_fn = normal(hc * flat, 0.02f);
    const std::vector<float> head_scale = {0.9f};
    const auto head_base = normal(hc, 0.8f);
    Buf<float> d_hfn(head_fn), d_hs(head_scale), d_hb(head_base);
    Buf<Bf16> hy(static_cast<size_t>(T) * H);
    launch_hy4_ihc_head(x.d.d, d_hfn.d, d_hs.d, d_hb.d, hy.d, T, hc, H, 1e-6f, kEps, nullptr);
    std::vector<float> rh(static_cast<size_t>(T) * H);
    ref::ihc_head(x.h.data(), head_fn.data(), head_scale[0], head_base.data(), rh.data(), T, hc, H);
    check("hy4_ihc_head_matches_reference", near_ref("ihc_head", hy, rh, kBf16Tol));
}

void test_engram_lookup() {
    const int T = 4, heads = 16, D = 96;
    const int64_t n_rows = 1000;
    std::vector<uint8_t> q(static_cast<size_t>(n_rows) * D / 2);
    for (uint8_t& b : q) b = static_cast<uint8_t>((1u + g_rng() % 15u) | ((1u + g_rng() % 15u) << 4u));
    std::vector<uint16_t> sc(static_cast<size_t>(n_rows));
    std::uniform_real_distribution<float> ds(1e-3f, 4e-2f);
    for (uint16_t& s : sc) s = ink::fitq2::f32_to_f16(ds(g_rng));
    std::vector<int32_t> hashes(static_cast<size_t>(T) * heads);
    for (int32_t& h : hashes) h = static_cast<int32_t>(g_rng() % n_rows);
    hashes[0] = static_cast<int32_t>(n_rows - 1);
    hashes[1] = 0;
    for (int h = 0; h < heads; ++h) hashes[static_cast<size_t>(2) * heads + h] = -1;
    In norms(normal(static_cast<size_t>(heads) * D, 0.2f, 1.0f));

    std::vector<float> r(static_cast<size_t>(T) * heads * D, 0.0f);
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < heads; ++h) {
            const int32_t row = hashes[static_cast<size_t>(t) * heads + h];
            if (row < 0) continue;
            std::vector<float> v(D);
            for (int d = 0; d < D; ++d) {
                const uint8_t byte = q[static_cast<size_t>(row) * (D / 2) + d / 2];
                const int code = (d & 1) ? (byte >> 4) : (byte & 15);
                v[static_cast<size_t>(d)] = static_cast<float>(code - 8) * ink::fitq2::f16_to_f32(sc[static_cast<size_t>(row)]);
            }
            dref::rmsnorm_f32(
                v.data(), norms.h.data() + static_cast<size_t>(h) * D,
                r.data() + (static_cast<size_t>(t) * heads + h) * D, D, kEngramEps);
        }
    }
    Buf<int32_t> d_h(hashes);
    Buf<uint8_t> d_q(q);
    Buf<uint16_t> d_s(sc);
    Buf<Bf16> out(std::vector<Bf16>(r.size(), __float2bfloat16(7.0f)));
    launch_hy4_engram_lookup_int4(d_h.d, d_q.d, d_s.d, norms.d.d, out.d, T, heads, D, n_rows, kEngramEps, nullptr);
    const auto got = In::widen(out.get());
    bool skipped_zero = true;
    for (int i = 0; i < heads * D; ++i) skipped_zero = skipped_zero && got[static_cast<size_t>(2) * heads * D + i] == 0.0f;
    check("hy4_engram_int4_group96_lookup_matches_reference", near_ref("engram", got, r, kBf16Tol) && skipped_zero);
}

void test_engram_gate_add() {
    const int T = 2, hc = 4, H = 3072;
    const size_t sH = H;
    In bias(normal((hc + 1) * sH, 0.2f)), kn(normal(hc * sH, 0.2f, 1.0f)), qn(normal(hc * sH, 0.2f, 1.0f));
    In gamma(normal(sH, 0.5f)), scales(normal(hc * sH, 0.3f, 1.0f)), res(normal(T * hc * sH, 1.0f));
    auto correlated = normal(T * (hc + 1) * sH, 0.8f);
    for (int t = 0; t < T; ++t) {
        for (int c = 0; c < hc; ++c) {
            for (size_t d = 0; d < sH; ++d) correlated[(t * (hc + 1) + c) * sH + d] += 0.02f * (c + 1) * res.h[(t * hc + c) * sH + d];
        }
    }
    In proj(correlated);
    std::vector<float> r = res.h;
    ref::engram_gate_add_ref(
        proj.h.data(), bias.h.data(), kn.h.data(), qn.h.data(), gamma.h.data(), scales.h.data(), T, hc, H, kEngramEps, r.data());
    launch_hy4_engram_gate_add(
        proj.d.d, bias.d.d, kn.d.d, qn.d.d, gamma.d.d, scales.d.d, nullptr, res.d.d, T, hc, H, kEngramEps, nullptr);
    check("hy4_engram_gate_add_matches_formula", near_ref("engram gate", res.d, r, kBf16Tol));

    In masked(res.h);
    Buf<uint8_t> skip(std::vector<uint8_t>{1, 0});
    launch_hy4_engram_gate_add(
        proj.d.d, bias.d.d, kn.d.d, qn.d.d, gamma.d.d, scales.d.d, skip.d, masked.d.d, T, hc, H, kEngramEps, nullptr);
    std::copy(res.h.begin(), res.h.begin() + static_cast<long>(hc * sH), r.begin());
    const auto got = In::widen(masked.d.get());
    const bool untouched = std::equal(res.h.begin(), res.h.begin() + static_cast<long>(hc * sH), got.begin());
    check("hy4_engram_gate_skips_image_placeholder_rows", near_ref("engram skip", got, r, kBf16Tol) && untouched);
}

void test_engram_gate_golden_and_nan() {
    namespace g = hy4_engram_golden;
    const auto run = [](std::vector<float> key_norm) {
        In proj(std::vector<float>(std::begin(g::kProj), std::end(g::kProj)));
        In bias(std::vector<float>(std::begin(g::kProjBias), std::end(g::kProjBias)));
        In kn(key_norm), qn(std::vector<float>(std::begin(g::kQueryNorm), std::end(g::kQueryNorm)));
        In gamma(std::vector<float>(std::begin(g::kPreGamma), std::end(g::kPreGamma)));
        In scales(std::vector<float>(std::begin(g::kStreamScales), std::end(g::kStreamScales)));
        In res(std::vector<float>(std::begin(g::kResidual), std::end(g::kResidual)));
        launch_hy4_engram_gate_add(
            proj.d.d, bias.d.d, kn.d.d, qn.d.d, gamma.d.d, scales.d.d, nullptr, res.d.d, g::kT, g::kHc, g::kH, kEngramEps, nullptr);
        return In::widen(res.d.get());
    };
    std::vector<float> key_norm(std::begin(g::kKeyNorm), std::end(g::kKeyNorm));
    const auto got = run(key_norm);
    bool close = true;
    for (size_t i = 0; i < got.size(); ++i) {
        close = close && std::fabs(got[i] - g::kExpected[i]) <= 0.0045f * std::fabs(g::kExpected[i]) + 2e-4f;
    }
    check("hy4_engram_gate_matches_upstream_golden", close);

    key_norm[0] = std::numeric_limits<float>::quiet_NaN();
    const auto bad = run(key_norm);
    bool nan_stream = true, others = true;
    for (size_t i = 0; i < bad.size(); ++i) {
        if ((i / g::kH) % g::kHc == 0) nan_stream = nan_stream && std::isnan(bad[i]);
        else others = others && bad[i] == got[i];
    }
    check("hy4_engram_gate_keeps_a_nan_score", nan_stream && others);
}

/** Random FITQ2 streams, scales, and input signs. */
struct FitqMatrix {
    ink::fitq2::Fitq2CodeDesc code;
    uint32_t N, K;
    std::vector<uint32_t> streams, signs;
    std::vector<uint16_t> srow;
    FitqMatrix(int code_id, uint32_t n, uint32_t k, float lo, float hi)
        : code(ink::fitq2::lookup(code_id)), N(n), K(k),
          streams(static_cast<size_t>(n >> 4u) * (k >> 4u) * static_cast<size_t>(code.words())), signs((k + 31u) / 32u), srow(n) {
        std::uniform_real_distribution<float> dist(lo, hi);
        for (uint32_t& w : streams) w = g_rng();
        for (uint32_t& w : signs) w = g_rng();
        for (uint16_t& s : srow) s = ink::fitq2::f32_to_f16(dist(g_rng));
    }
    /** The matrix as it applies to unrotated inputs; with `rotated` false the inputs have no rotation. */
    std::vector<float> dense(const std::vector<uint32_t>& in_signs, bool rotated = true) const {
        std::vector<float> out(static_cast<size_t>(N) * K);
        ink::fitq2::reconstruct_rotated_f32(
            code, reinterpret_cast<const uint8_t*>(streams.data()), streams.size() * sizeof(uint32_t),
            srow.data(), srow.size(), N, K, out.data(), out.size(), code.unit_f32());
        if (!rotated) return out;
        std::vector<double> row(K);
        for (uint32_t r = 0; r < N; ++r) {
            float* p = out.data() + static_cast<size_t>(r) * K;
            std::copy(p, p + K, row.begin());
            ink::fitq2::apply_rot_inv_f64(row.data(), K, 128u, in_signs.data());
            for (uint32_t c = 0; c < K; ++c) p[c] = static_cast<float>(row[c]);
        }
        return out;
    }
};

void test_fitq2_unrotate() {
    bool ok = true;
    for (int code_id : {1035, 4}) {
        FitqMatrix m(code_id, 896u, 512u, 0.01f, 0.05f);
        Buf<uint32_t> st(m.streams), sg(m.signs);
        Buf<uint16_t> sr(m.srow);
        Buf<Bf16> out(static_cast<size_t>(m.N) * m.K);
        launch_hy4_fitq2_unrotate_bf16(
            st.d, sr.d, sg.d, out.d, m.N, m.K, static_cast<uint32_t>(code_id), m.code.unit_f32(), m.code.centre, 128u, nullptr);
        ok = near_ref(m.code.name, out, m.dense(m.signs), kBf16Tol) && ok;
    }
    check("hy4_fitq2_kv_b_unrotate_matches_reference", ok);
}

void test_fitq2_linear_rows() {
    const uint32_t max_rows = 129u;
    const uint32_t guard_rows = 128u;
    bool matches_reference = true;
    bool matches_one_row = true;
    bool reuses_rotation = true;
    bool stays_in_bounds = true;
    struct Shape {
        int code_id;
        uint32_t N;
        uint32_t K = 256u;
        uint32_t rot = 128u;
    };
    for (const Shape& shape : {Shape{1035, 12288u}, Shape{1035, 6144u}, Shape{1035, 3072u}, Shape{4, 576u}, Shape{1046, 4096u},
                               Shape{2030, 512u}, Shape{10235, 512u}, Shape{10325, 512u}, Shape{2020, 512u},
                               Shape{1035, 12288u, 80u, 1u}, Shape{1035, 6144u, 48u, 1u}, Shape{4, 3072u, 240u, 1u},
                               Shape{4, 576u, 16u, 1u}, Shape{4, 576u, 208u, 1u}}) {
        const uint32_t N = shape.N;
        const uint32_t K = shape.K;
        FitqMatrix m(shape.code_id, N, K, 0.01f, 0.05f);
        const std::vector<float> dense = m.dense(m.signs, shape.rot > 1u);
        In x(normal(static_cast<size_t>(max_rows) * K, 1.0f));
        std::vector<float> want(static_cast<size_t>(max_rows) * N);
        for (uint32_t t = 0; t < max_rows; ++t) {
            for (uint32_t n = 0; n < N; ++n) {
                double acc = 0.0;
                for (uint32_t k = 0; k < K; ++k) acc += static_cast<double>(dense[static_cast<size_t>(n) * K + k]) * x.h[static_cast<size_t>(t) * K + k];
                want[static_cast<size_t>(t) * N + n] = static_cast<float>(acc);
            }
        }
        Buf<uint32_t> st(m.streams), sg(m.signs);
        Buf<uint16_t> sr(m.srow);
        Buf<float> rot(static_cast<size_t>(max_rows) * K);
        const auto run = [&](const Bf16* in, uint32_t rows, Bf16* bf16, float* f32, bool reuse) {
            launch_hy4_fitq2_linear(
                in, st.d, sr.d, shape.rot > 1u ? sg.d : nullptr, rot.d, bf16, f32, rows, N, K, static_cast<uint32_t>(shape.code_id), m.code.unit_f32(),
                m.code.centre, shape.rot, reuse, nullptr);
        };
        Buf<float> single(static_cast<size_t>(max_rows) * N);
        for (uint32_t t = 0; t < max_rows; ++t) run(x.d.d + static_cast<size_t>(t) * K, 1u, nullptr, single.d + static_cast<size_t>(t) * N, false);
        const std::vector<float> one = single.get();
        for (const uint32_t rows : {1u, 2u, 5u, 8u, 9u, 16u, 17u, 32u, 33u, 64u, 65u, 128u, 129u}) {
            const size_t n = static_cast<size_t>(rows) * N;
            const float guard = -12345.0f;
            const float bf16_guard = __bfloat162float(__float2bfloat16(guard));
            const size_t lead = static_cast<size_t>(guard_rows) * N;
            const auto inner = [&](const std::vector<float>& all, float outside) {
                const auto is_guard = [&](float v) { return v == outside; };
                stays_in_bounds = stays_in_bounds && std::all_of(all.begin(), all.begin() + lead, is_guard) &&
                                  std::all_of(all.begin() + lead + n, all.end(), is_guard);
                return std::vector<float>(all.begin() + lead, all.begin() + lead + n);
            };
            Buf<float> y(std::vector<float>(2u * lead + n, guard));
            run(x.d.d, rows, nullptr, y.d + lead, false);
            const std::vector<float> got = inner(y.get(), guard);
            const std::string what = std::string(m.code.name) + " N=" + std::to_string(N) + " K=" + std::to_string(K) + " rows=" + std::to_string(rows);
            matches_reference = near_ref(what.c_str(), got, std::vector<float>(want.begin(), want.begin() + n), 1e-3f) && matches_reference;
            matches_one_row = matches_one_row && std::equal(got.begin(), got.end(), one.begin());
            Buf<Bf16> again(std::vector<Bf16>(2u * lead + n, __float2bfloat16(guard)));
            run(x.d.d, rows, again.d + lead, nullptr, true);
            const std::vector<float> narrow = inner(In::widen(again.get()), bf16_guard);
            reuses_rotation = near_ref(what.c_str(), narrow, got, kBf16Tol) && reuses_rotation;
        }
    }
    check("hy4_fitq2_linear_rows_match_reference", matches_reference);
    check("hy4_fitq2_linear_rows_have_the_same_bits_for_every_batch_size", matches_one_row);
    check("hy4_fitq2_linear_reuses_rotated_input", reuses_rotation);
    check("hy4_fitq2_linear_writes_only_its_rows", stays_in_bounds);
}

void test_mla_prep_absorb_unabsorb() {
    Hy4MlaDims dims;
    dims.heads = 3;
    const int stride = dims.kv_rank + dims.rope_dim;
    const int max_len = 64;
    RowSet rows({40, 17, 41}, {0, 1, 0});
    const int T = 3;
    In kv_a(normal(static_cast<size_t>(T) * stride, 2.0f)), norm(normal(dims.kv_rank, 0.2f, 1.0f));
    Buf<Bf16> kv0(static_cast<size_t>(max_len) * stride), kv1(static_cast<size_t>(max_len) * stride);
    Buf<Hy4KvView> views(std::vector<Hy4KvView>{{kv0.d, nullptr, nullptr, 0}, {kv1.d, nullptr, nullptr, 0}});
    launch_hy4_mla_prep_kv(kv_a.d.d, norm.d.d, views.d, rows.view(), dims, nullptr);
    std::vector<float> r0(kv0.n, 0.0f), r1(kv1.n, 0.0f);
    for (int t = 0; t < T; ++t) {
        float* dst = (rows.slot[t] ? r1 : r0).data() + static_cast<size_t>(rows.pos[t]) * stride;
        const float* src = kv_a.h.data() + static_cast<size_t>(t) * stride;
        dref::rmsnorm_f32(src, norm.h.data(), dst, dims.kv_rank, dims.eps);
        rope(src + dims.kv_rank, dst + dims.kv_rank, dims.rope_dim, rows.pos[t], dims.rope_theta);
    }
    const bool s0 = near_ref("kv slot0", kv0, r0, kBf16Tol);
    const bool s1 = near_ref("kv slot1", kv1, r1, kBf16Tol);
    check("hy4_mla_prep_kv_rope_writes_only_its_slot_rows", s0 && s1);

    const int qk = dims.qk_nope + dims.rope_dim;
    const int up = dims.qk_nope + dims.v_dim;
    In q_b(normal(static_cast<size_t>(T) * dims.heads * qk, 1.0f));
    In kv_b(normal(static_cast<size_t>(dims.heads) * up * dims.kv_rank, 0.05f));
    Buf<Bf16> q_mla(static_cast<size_t>(T) * dims.heads * stride);
    launch_hy4_mla_absorb_q(q_b.d.d, kv_b.d.d, q_mla.d, rows.view(), dims, nullptr);
    std::vector<float> rc(static_cast<size_t>(T) * dims.heads * dims.kv_rank), rr(static_cast<size_t>(T) * dims.heads * dims.rope_dim);
    std::vector<float> gc(rc.size()), gr(rr.size());
    const auto got_q = In::widen(q_mla.get());
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < dims.heads; ++h) {
            const size_t i = static_cast<size_t>(t) * dims.heads + h;
            const float* q = q_b.h.data() + i * qk;
            for (int k = 0; k < dims.kv_rank; ++k) {
                double acc = 0.0;
                for (int d = 0; d < dims.qk_nope; ++d) acc += static_cast<double>(q[d]) * kv_b.h[(static_cast<size_t>(h) * up + d) * dims.kv_rank + k];
                rc[i * dims.kv_rank + k] = static_cast<float>(acc);
                gc[i * dims.kv_rank + k] = got_q[i * stride + k];
            }
            rope(q + dims.qk_nope, rr.data() + i * dims.rope_dim, dims.rope_dim, rows.pos[t], dims.rope_theta);
            for (int d = 0; d < dims.rope_dim; ++d) gr[i * dims.rope_dim + d] = got_q[i * stride + dims.kv_rank + d];
        }
    }
    const bool content = near_ref("absorb content", gc, rc, kBf16Tol);
    const bool rotary = near_ref("absorb rope", gr, rr, kBf16Tol);
    check("hy4_mla_absorb_q_rope_matches_formula", content && rotary);

    In lat(normal(static_cast<size_t>(T) * dims.heads * dims.kv_rank, 1.0f));
    In gate(normal(static_cast<size_t>(T) * dims.heads * dims.v_dim, 2.0f));
    bool ok = true;
    for (bool gated : {true, false}) {
        Buf<Bf16> v(gate.h.size());
        launch_hy4_mla_unabsorb_v_gate(lat.d.d, kv_b.d.d, gated ? gate.d.d : nullptr, v.d, T, dims, nullptr);
        std::vector<float> rv(gate.h.size());
        for (int t = 0; t < T; ++t) {
            for (int h = 0; h < dims.heads; ++h) {
                const size_t i = static_cast<size_t>(t) * dims.heads + h;
                for (int d = 0; d < dims.v_dim; ++d) {
                    double acc = 0.0;
                    for (int k = 0; k < dims.kv_rank; ++k) {
                        acc += static_cast<double>(lat.h[i * dims.kv_rank + k]) * kv_b.h[(static_cast<size_t>(h) * up + dims.qk_nope + d) * dims.kv_rank + k];
                    }
                    const double g = gated ? 1.0 / (1.0 + std::exp(-static_cast<double>(gate.h[i * dims.v_dim + d]))) : 1.0;
                    rv[i * dims.v_dim + d] = static_cast<float>(acc * g);
                }
            }
        }
        ok = near_ref(gated ? "unabsorb gated" : "unabsorb", v, rv, kBf16Tol) && ok;
    }
    check("hy4_mla_unabsorb_v_gate_matches_formula", ok);
}

/** Rows with gaps between them, in a shape unlike Hy4.1's, get the bits of single rows without gaps and leave the gaps alone. */
void test_products_with_gaps_between_rows() {
    Hy4MlaDims dims;
    dims.heads = 5;
    dims.qk_nope = 48;
    dims.rope_dim = 32;
    dims.v_dim = 64;
    dims.kv_rank = 128;
    constexpr int T = 70;
    constexpr size_t gap = 24u;
    const size_t heads = 5u, qk = 80u, rank = 128u, stride = 160u, v_dim = 64u, up = 112u;
    const Bf16 mark = __float2bfloat16(-12345.0f);
    const auto spread = [&](const std::vector<float>& dense, size_t row) {
        std::vector<float> out((row + gap) * T, -12345.0f);
        for (size_t t = 0u; t < T; ++t) std::copy_n(dense.begin() + t * row, row, out.begin() + t * (row + gap));
        return out;
    };
    const auto same = [&](Buf<Bf16>& spread_out, Buf<Bf16>& dense, size_t row) {
        const std::vector<Bf16> a = spread_out.get(), b = dense.get();
        bool ok = true;
        for (size_t t = 0u; t < T; ++t) {
            ok = ok && std::memcmp(a.data() + t * (row + gap), b.data() + t * row, row * sizeof(Bf16)) == 0;
            for (size_t g = 0u; g < gap; ++g) ok = ok && std::memcmp(&a[t * (row + gap) + row + g], &mark, sizeof(Bf16)) == 0;
        }
        return ok;
    };
    std::vector<int> pos(T), slot(T, 0);
    for (int t = 0; t < T; ++t) pos[static_cast<size_t>(t)] = 3 * t;
    RowSet rows(pos, slot);
    const std::vector<float> h_q = normal(T * heads * qk, 1.0f), h_lat = normal(T * heads * rank, 1.0f), h_gate = normal(T * heads * v_dim, 2.0f);
    In kv_b(normal(heads * up * rank, 0.05f)), q(h_q), q_gap(spread(h_q, heads * qk)), lat(h_lat), lat_gap(spread(h_lat, heads * rank));
    In gate(h_gate), gate_gap(spread(h_gate, heads * v_dim));
    Buf<Bf16> mla(T * heads * stride), mla_one(T * heads * stride), v(std::vector<Bf16>(T * (heads * v_dim + gap), mark)), v_one(T * heads * v_dim);
    Hy4MlaDims wide = dims;
    wide.ld_q = static_cast<uint32_t>(heads * qk + gap);
    wide.ld_lat = static_cast<uint32_t>(heads * rank + gap);
    wide.ld_v = static_cast<uint32_t>(heads * v_dim + gap);
    launch_hy4_mla_absorb_q(q_gap.d.d, kv_b.d.d, mla.d, rows.view(), wide, nullptr);
    launch_hy4_mla_unabsorb_v_gate(lat_gap.d.d, kv_b.d.d, gate_gap.d.d, v.d, T, wide, nullptr);
    for (size_t t = 0u; t < T; ++t) {
        RowSet one({pos[t]}, {0});
        launch_hy4_mla_absorb_q(q.d.d + t * heads * qk, kv_b.d.d, mla_one.d + t * heads * stride, one.view(), dims, nullptr);
        launch_hy4_mla_unabsorb_v_gate(
            lat.d.d + t * heads * rank, kv_b.d.d, gate.d.d + t * heads * v_dim, v_one.d + t * heads * v_dim, 1, dims, nullptr);
        (void)hipDeviceSynchronize();
    }
    const std::vector<Bf16> a = mla.get(), b = mla_one.get();
    check("hy4_mla_absorb_q_rows_with_gaps_have_the_bits_of_single_rows", std::memcmp(a.data(), b.data(), a.size() * sizeof(Bf16)) == 0);
    check("hy4_mla_unabsorb_rows_with_gaps_have_the_bits_of_single_rows", same(v, v_one, heads * v_dim));

    const uint32_t N = 576u, K = 240u;
    FitqMatrix m(2030, N, K, 0.01f, 0.05f);
    const std::vector<float> h_x = normal(static_cast<size_t>(T) * K, 1.0f);
    In x(h_x), x_gap(spread(h_x, K));
    Buf<uint32_t> streams(m.streams);
    Buf<uint16_t> srow(m.srow);
    Buf<float> rot(static_cast<size_t>(T) * K);
    Buf<Bf16> y(static_cast<size_t>(T) * N), y_gap(std::vector<Bf16>(static_cast<size_t>(T) * (N + gap), mark));
    const auto run = [&](const Bf16* in, Bf16* out, uint32_t ldx, uint32_t ldy) {
        launch_hy4_fitq2_linear(
            in, streams.d, srow.d, nullptr, rot.d, out, nullptr, T, N, K, 2030u, m.code.unit_f32(), m.code.centre, 1u, false, nullptr, ldx, ldy);
    };
    run(x.d.d, y.d, 0u, 0u);
    run(x_gap.d.d, y_gap.d, K + static_cast<uint32_t>(gap), N + static_cast<uint32_t>(gap));
    check("hy4_fitq2_linear_rows_with_gaps_have_the_bits_of_dense_rows", same(y_gap, y, N));
}

void test_mla_three_axis_rope() {
    Hy4MlaDims dims;
    dims.heads = 2;
    dims.rope_theta = 1e4f;
    const int stride = dims.kv_rank + dims.rope_dim;
    const int qk = dims.qk_nope + dims.rope_dim;
    const int T = 4;
    RowSet rows({20, 21, 22, 23}, {0, 0, 0, 0});
    const std::vector<int32_t> thw = {15, 16, 15, 15, 16, 19, 15, 17, 18, 25, 25, 25};
    Buf<int32_t> d_thw(thw);
    Hy4Rows view = rows.view();
    view.d_rope_thw = d_thw.d;
    In kv_a(normal(static_cast<size_t>(T) * stride, 2.0f)), norm(normal(dims.kv_rank, 0.2f, 1.0f));
    Buf<Bf16> kv(static_cast<size_t>(32) * stride);
    Buf<Hy4KvView> views(std::vector<Hy4KvView>{{kv.d, nullptr, nullptr, 0}});
    launch_hy4_mla_prep_kv(kv_a.d.d, norm.d.d, views.d, view, dims, nullptr);
    std::vector<float> r(kv.n, 0.0f);
    In q_b(normal(static_cast<size_t>(T) * dims.heads * qk, 1.0f));
    In kv_b(normal(static_cast<size_t>(dims.heads) * (dims.qk_nope + dims.v_dim) * dims.kv_rank, 0.05f));
    Buf<Bf16> q_mla(static_cast<size_t>(T) * dims.heads * stride);
    launch_hy4_mla_absorb_q(q_b.d.d, kv_b.d.d, q_mla.d, view, dims, nullptr);
    const auto got_q = In::widen(q_mla.get());
    std::vector<float> rq(static_cast<size_t>(T) * dims.heads * dims.rope_dim), gq(rq.size());
    for (int t = 0; t < T; ++t) {
        const float* src = kv_a.h.data() + static_cast<size_t>(t) * stride;
        float* dst = r.data() + static_cast<size_t>(rows.pos[t]) * stride;
        dref::rmsnorm_f32(src, norm.h.data(), dst, dims.kv_rank, dims.eps);
        rope(src + dims.kv_rank, dst + dims.kv_rank, dims.rope_dim, thw.data() + 3 * t, dims.rope_theta);
        for (int h = 0; h < dims.heads; ++h) {
            const size_t i = static_cast<size_t>(t) * dims.heads + h;
            rope(q_b.h.data() + i * qk + dims.qk_nope, rq.data() + i * dims.rope_dim, dims.rope_dim, thw.data() + 3 * t, dims.rope_theta);
            std::copy_n(got_q.data() + i * stride + dims.kv_rank, dims.rope_dim, gq.data() + i * dims.rope_dim);
        }
    }
    const bool k = near_ref("thw key", kv, r, kBf16Tol);
    const bool q = near_ref("thw query", gq, rq, kBf16Tol);
    check("hy4_mla_three_axis_rope_keeps_kv_index", k && q);
}

void test_mla_attention_modes() {
    Hy4MlaDims dims;
    dims.heads = 3;
    const int stride = dims.kv_rank + dims.rope_dim;
    const int len = 96;
    const int sparse_k = 24;
    const float scale = 1.0f / 16.0f;
    RowSet rows({90, 50, 91}, {0, 1, 0});
    const int T = 3;
    In kv0(normal(static_cast<size_t>(len) * stride, 1.0f)), kv1(normal(static_cast<size_t>(len) * stride, 1.0f));
    Buf<Hy4KvView> views(std::vector<Hy4KvView>{{kv0.d.d, nullptr, nullptr, 0}, {kv1.d.d, nullptr, nullptr, 0}});
    In q(normal(static_cast<size_t>(T) * dims.heads * stride, 1.0f));
    const auto sink = normal(dims.heads, 1.0f, 2.0f);
    Buf<float> d_sink(sink);
    std::vector<int32_t> sparse(static_cast<size_t>(T) * sparse_k, -1);
    for (int t = 0; t < T; ++t) {
        std::vector<int32_t> all(static_cast<size_t>(rows.pos[t] + 1));
        for (size_t i = 0; i < all.size(); ++i) all[i] = static_cast<int32_t>(i);
        std::shuffle(all.begin(), all.end(), g_rng);
        std::copy(all.begin(), all.begin() + sparse_k - 2, sparse.begin() + t * sparse_k);
    }
    Buf<int32_t> d_sparse(sparse);
    struct Mode {
        const char* test;
        int window;
        int sparse_k;
    };
    for (const Mode& m : {Mode{"hy4_mla_attn_full_history_matches_reference", 0, 0},
                          Mode{"hy4_mla_attn_sliding_window_matches_reference", 20, 0},
                          Mode{"hy4_mla_attn_sparse_topk_matches_reference", 0, sparse_k}}) {
        std::vector<float> r(static_cast<size_t>(T) * dims.heads * dims.kv_rank);
        for (int t = 0; t < T; ++t) {
            const int pos = rows.pos[t];
            std::vector<int32_t> idx;
            if (m.sparse_k > 0) {
                idx.assign(sparse.begin() + t * sparse_k, sparse.begin() + (t + 1) * sparse_k);
            } else {
                for (int j = m.window > 0 ? pos + 1 - m.window : 0; j <= pos; ++j) idx.push_back(j);
            }
            const float* kv = (rows.slot[t] ? kv1 : kv0).h.data();
            dref::mla_draft_attention_reuse(
                q.h.data() + static_cast<size_t>(t) * dims.heads * stride, kv, kv + static_cast<size_t>(pos) * stride,
                sink.data(), idx.data(), static_cast<int>(idx.size()),
                r.data() + static_cast<size_t>(t) * dims.heads * dims.kv_rank, 1, dims.heads, pos, dims.kv_rank, dims.rope_dim, scale);
        }
        Buf<Bf16> out(r.size());
        const int max_keys = m.sparse_k > 0 ? m.sparse_k : (m.window > 0 ? m.window : 92);
        Buf<float> scores(static_cast<size_t>(2) * dims.heads * (max_keys + 15));
        launch_hy4_mla_attn(
            q.d.d, views.d, d_sink.d, m.sparse_k > 0 ? d_sparse.d : nullptr, scores.d, scores.n, out.d, rows.view(), dims,
            m.window, m.sparse_k, max_keys, scale, nullptr);
        check(m.test, near_ref(m.test, out, r, 0.015f));
    }
}

void test_indexpool() {
    const int D = 128, R = 4, heads = 16, max_pos = 400, cand = 64;
    const int max_groups = max_pos / R;
    RowSet rows({299, 201, 7}, {0, 1, 2});
    const int T = 3;
    const std::vector<int32_t> group_thw = {250, 252, 255, 9, 9, 9, 4, 4, 4};
    const Hy4IndexRope rotary;
    In raw(normal(static_cast<size_t>(T) * D, 2.0f)), tnorm(normal(D, 0.2f, 1.0f));
    std::vector<std::unique_ptr<In>> tok, pool;
    std::vector<Hy4IndexView> h_views;
    std::vector<std::vector<float>> r_tok, r_pool;
    for (int s = 0; s < T; ++s) {
        tok.push_back(std::make_unique<In>(normal(static_cast<size_t>(max_pos) * D, 1.0f)));
        pool.push_back(std::make_unique<In>(normal(static_cast<size_t>(max_groups) * D, 1.0f)));
        h_views.push_back({tok.back()->d.d, pool.back()->d.d, 0});
        r_tok.push_back(tok.back()->h);
        r_pool.push_back(pool.back()->h);
        dref::rmsnorm_f32(raw.h.data() + s * D, tnorm.h.data(), r_tok.back().data() + static_cast<size_t>(rows.pos[s]) * D, D, kEps);
    }
    Buf<Hy4IndexView> views(h_views);
    launch_hy4_indexpool_token_k(raw.d.d, tnorm.d.d, views.d, rows.view(), D, kEps, nullptr);
    bool tok_ok = true;
    for (size_t s = 0; s < 3; ++s) tok_ok = near_ref("token_k", tok[s]->d, r_tok[s], kBf16Tol) && tok_ok;
    check("hy4_indexpool_token_key_norm_writes_only_its_row", tok_ok);

    const auto wv = normal(static_cast<size_t>(D) * D, 0.09f), wg = normal(static_cast<size_t>(D) * D, 0.09f);
    const auto ape = normal(static_cast<size_t>(R) * D, 0.5f), kn = normal(D, 0.2f, 1.0f);
    for (int s = 0; s < T; ++s) {
        const int pos = rows.pos[s];
        if ((pos + 1) % R != 0) continue;
        std::vector<float> vg(static_cast<size_t>(R) * 2 * D);
        for (int m = 0; m < R; ++m) {
            const float* k = r_tok[static_cast<size_t>(s)].data() + static_cast<size_t>(pos / R * R + m) * D;
            for (int d = 0; d < D; ++d) {
                double v = 0.0, g = 0.0;
                for (int j = 0; j < D; ++j) {
                    v += static_cast<double>(k[j]) * wv[static_cast<size_t>(d) * D + j];
                    g += static_cast<double>(k[j]) * wg[static_cast<size_t>(d) * D + j];
                }
                vg[static_cast<size_t>(m) * 2 * D + d] = static_cast<float>(v);
                vg[static_cast<size_t>(m) * 2 * D + D + d] = static_cast<float>(g);
            }
        }
        std::vector<float> pooled(D);
        ref::indexpool_gated_pool(vg.data(), ape.data(), kn.data(), pooled.data(), R, D, kEps);
        float* dst = r_pool[static_cast<size_t>(s)].data() + static_cast<size_t>(pos / R) * D;
        std::copy(pooled.begin(), pooled.end(), dst);
        rope(pooled.data() + D - rotary.dim, dst + D - rotary.dim, rotary.dim, group_thw.data() + 3 * s, rotary.theta);
    }
    Buf<float> d_wv(wv), d_wg(wg), d_ape(ape), d_kn(kn);
    Buf<int32_t> d_group_thw(group_thw);
    launch_hy4_indexpool_pool(d_wv.d, d_wg.d, d_ape.d, d_kn.d, views.d, rows.view(), d_group_thw.d, R, D, rotary, kEps, nullptr);
    bool pool_ok = true;
    for (size_t s = 0; s < 3; ++s) pool_ok = near_ref("pool_k", pool[s]->d, r_pool[s], 0.02f) && pool_ok;
    check("hy4_indexpool_pools_and_rotates_completed_groups", pool_ok);

    In rq(normal(static_cast<size_t>(T) * heads * D, 1.0f));
    const std::vector<int32_t> query_thw = {299, 299, 299, 180, 187, 190, 7, 7, 7};
    Buf<int32_t> d_query_thw(query_thw);
    std::vector<float> want_q = rq.h;
    for (int i = 0; i < T * heads; ++i) {
        const size_t o = static_cast<size_t>(i) * D + D - rotary.dim;
        rope(rq.h.data() + o, want_q.data() + o, rotary.dim, query_thw.data() + 3 * (i / heads), rotary.theta);
    }
    Hy4Rows thw_rows = rows.view();
    thw_rows.d_rope_thw = d_query_thw.d;
    launch_hy4_indexpool_query_rope(rq.d.d, thw_rows, heads, D, rotary, nullptr);
    check("hy4_indexpool_query_rope_rotates_trailing_channels", near_ref("index query rope", rq.d, want_q, kBf16Tol));

    In iq(normal(static_cast<size_t>(T) * heads * D, 1.0f)), iw(normal(static_cast<size_t>(T) * heads, 0.5f, 0.6f));
    std::vector<std::unique_ptr<In>> keys;
    std::vector<Hy4IndexView> key_views;
    for (size_t s = 0; s < 3; ++s) {
        keys.push_back(std::make_unique<In>(r_pool[s]));
        key_views.push_back({nullptr, keys[s]->d.d, 0});
    }
    Buf<Hy4IndexView> d_key_views(key_views);
    Buf<float> scores(static_cast<size_t>(T) * max_groups);
    Buf<int32_t> topk(static_cast<size_t>(T) * cand);
    launch_hy4_indexpool_topk(iq.d.d, iw.d.d, d_key_views.d, scores.d, topk.d, rows.view(), heads, D, R, cand, max_groups, nullptr);
    const auto got = topk.get();
    bool topk_ok = true;
    for (int t = 0; t < T; ++t) {
        const int pos = rows.pos[t];
        const int groups = pos / R;
        const auto& key = keys[static_cast<size_t>(t)]->h;
        std::multiset<int32_t> want;
        for (int p = groups * R; p <= pos; ++p) want.insert(p);
        std::vector<std::pair<double, int>> sc;
        for (int g = 0; g < groups; ++g) {
            double tot = 0.0;
            for (int h = 0; h < heads; ++h) {
                double dot = 0.0;
                for (int d = 0; d < D; ++d) dot += static_cast<double>(iq.h[(static_cast<size_t>(t) * heads + h) * D + d]) * key[static_cast<size_t>(g) * D + d];
                tot += iw.h[static_cast<size_t>(t) * heads + h] * std::max(dot, 0.0);
            }
            sc.push_back({-tot, g});
        }
        std::sort(sc.begin(), sc.end());
        const int take = std::min(groups, cand / R - 1);
        if (take < groups && sc[static_cast<size_t>(take)].first - sc[static_cast<size_t>(take - 1)].first < 0.01) {
            printf("  topk row %d: reference cutoff is a near tie\n", t);
            topk_ok = false;
        }
        for (int k = 0; k < take; ++k) {
            for (int m = 0; m < R; ++m) want.insert(sc[static_cast<size_t>(k)].second * R + m);
        }
        while (static_cast<int>(want.size()) < cand) want.insert(-1);
        const std::multiset<int32_t> have(got.begin() + t * cand, got.begin() + (t + 1) * cand);
        if (have != want) {
            printf("  topk row %d differs from the reference selection\n", t);
            topk_ok = false;
        }
    }
    check("hy4_indexpool_topk_keeps_own_group_and_best_earlier_groups", topk_ok);
}

void test_indexpool_golden() {
    namespace g = hy4_indexpool_golden;
    constexpr int D = g::kDim;
    constexpr int R = g::kRatio;
    constexpr int T = g::kTokens;
    const auto random = [](uint64_t seed, int n) {
        std::vector<float> v(static_cast<size_t>(n));
        for (auto& x : v) {
            seed = seed * 48271u % 2147483647u;
            x = static_cast<float>((static_cast<int>(seed % 2001u) - 1000) / 1000.0);
        }
        return v;
    };
    In wq(random(1, g::kHeads * D * g::kWidth)), wk(random(2, D * g::kWidth)), k_norm(random(3, D));
    auto head = random(4, g::kHeads * g::kWidth), gate = random(6, D * D), hidden = random(9, T * g::kWidth);
    for (auto& x : head) x = std::fabs(x);
    for (auto& x : hidden) x = std::fabs(x);
    for (auto& x : gate) x *= 0.1f;
    In head_w(head), h(hidden), q_lora(random(10, T * g::kWidth));
    Buf<float> value_w(random(5, D * D)), gate_w(gate), ape(random(7, R * D)), pool_norm(random(8, D));
    Hy4IndexRope rotary;
    rotary.dim = g::kRopeDim;
    rotary.theta = g::kTheta;
    for (const bool shifted : {false, true}) {
        const auto rope_pos = [shifted](int t) { return (shifted && t >= 21) ? t + 3001 : t; };
        std::vector<int> pos(T), slot(T, 0);
        std::vector<int32_t> thw, group_thw;
        for (int t = 0; t < T; ++t) {
            pos[static_cast<size_t>(t)] = t;
            for (int axis = 0; axis < 3; ++axis) {
                thw.push_back(rope_pos(t));
                group_thw.push_back(rope_pos(t / R * R));
            }
        }
        RowSet rows(pos, slot);
        Buf<int32_t> d_thw(thw), d_group_thw(group_thw);
        Hy4Rows view = rows.view();
        view.d_rope_thw = d_thw.d;
        Buf<Bf16> tokens(static_cast<size_t>(T) * D), pooled(static_cast<size_t>(T / R) * D), raw(static_cast<size_t>(T) * D);
        Buf<Bf16> q(static_cast<size_t>(T) * g::kHeads * D), w(static_cast<size_t>(T) * g::kHeads);
        Buf<Hy4IndexView> views(std::vector<Hy4IndexView>{{tokens.d, pooled.d, 0}});
        launch_hy4_linear(h.d.d, wk.d.d, nullptr, raw.d, nullptr, T, D, g::kWidth, nullptr);
        launch_hy4_indexpool_token_k(raw.d, k_norm.d.d, views.d, view, D, g::kEps, nullptr);
        launch_hy4_indexpool_pool(
            value_w.d, gate_w.d, ape.d, pool_norm.d, views.d, view, d_group_thw.d, R, D, rotary, g::kEps, nullptr);
        launch_hy4_linear(q_lora.d.d, wq.d.d, nullptr, q.d, nullptr, T, g::kHeads * D, g::kWidth, nullptr);
        launch_hy4_linear(h.d.d, head_w.d.d, nullptr, w.d, nullptr, T, g::kHeads, g::kWidth, nullptr);
        launch_hy4_indexpool_query_rope(q.d, view, g::kHeads, D, rotary, nullptr);
        const int groups = (T - 1) / R;
        Buf<float> scores(static_cast<size_t>(T) * groups);
        Buf<int32_t> topk(static_cast<size_t>(T) * g::kBudget);
        launch_hy4_indexpool_topk(q.d, w.d, views.d, scores.d, topk.d, view, g::kHeads, D, R, g::kBudget, groups, nullptr);

        const std::vector<float> keys = In::widen(pooled.get());
        const float* want_keys = shifted ? g::kShiftedKeys : g::kTextKeys;
        bool keys_ok = true;
        for (int i = 0; i < 3; ++i) {
            const auto at = keys.begin() + static_cast<ptrdiff_t>(g::kGroups[i]) * D;
            keys_ok = near_ref("pooled key", std::vector<float>(at, at + D), std::vector<float>(want_keys + i * D, want_keys + (i + 1) * D), 0.01f) && keys_ok;
        }
        check(shifted ? "hy4_indexpool_golden_keys_at_shifted_positions" : "hy4_indexpool_golden_keys_at_text_positions", keys_ok);
        const std::vector<float> queries = In::widen(q.get());
        const auto last = queries.begin() + static_cast<ptrdiff_t>(T - 1) * g::kHeads * D;
        const float* want_q = shifted ? g::kShiftedQuery : g::kTextQuery;
        check(
            shifted ? "hy4_indexpool_golden_query_at_shifted_positions" : "hy4_indexpool_golden_query_at_text_positions",
            near_ref("index query", std::vector<float>(last, last + D), std::vector<float>(want_q, want_q + D), 0.01f));
        const std::vector<int32_t> got = topk.get();
        const std::vector<float> weights = In::widen(w.get());
        const float bf16_tie = 2.0f * 0x1p-8f;
        bool best = true;
        bool golden_ok = true;
        for (int t = 0; t < T; ++t) {
            const auto score = ref::indexpool_scores(
                queries.data() + static_cast<size_t>(t) * g::kHeads * D, weights.data() + static_cast<size_t>(t) * g::kHeads, keys.data(),
                t / R, g::kHeads, D);
            const auto sorted = [](std::vector<int32_t> v) {
                std::sort(v.begin(), v.end());
                return v;
            };
            const auto have = sorted(std::vector<int32_t>(got.begin() + t * g::kBudget, got.begin() + (t + 1) * g::kBudget));
            best = best && have == sorted(ref::indexpool_select(score, t, R, g::kBudget));
            const int32_t* want = shifted ? g::kShiftedIndices[t] : g::kTextIndices[t];
            const auto golden = sorted(std::vector<int32_t>(want, want + g::kBudget));
            std::vector<int32_t> extra, missing;
            std::set_difference(have.begin(), have.end(), golden.begin(), golden.end(), std::back_inserter(extra));
            std::set_difference(golden.begin(), golden.end(), have.begin(), have.end(), std::back_inserter(missing));
            if (extra.empty() && missing.empty()) continue;
            const bool one_group = extra.size() == static_cast<size_t>(R) && missing.size() == static_cast<size_t>(R) && missing[0] >= 0;
            const float a = one_group ? score[static_cast<size_t>(extra[0] / R)] : 0.0f;
            const float b = one_group ? score[static_cast<size_t>(missing[0] / R)] : 1.0f;
            const float gap = std::fabs(a - b) / std::max(a, b);
            printf("  row %d swaps one group for another whose score differs by %.4f%%\n", t, 100.0f * gap);
            golden_ok = golden_ok && one_group && gap <= bf16_tie;
        }
        check(
            shifted ? "hy4_indexpool_selects_the_best_groups_at_shifted_positions" : "hy4_indexpool_selects_the_best_groups_at_text_positions",
            best);
        check(
            shifted ? "hy4_indexpool_golden_selection_up_to_bf16_ties_at_shifted_positions" : "hy4_indexpool_golden_selection_up_to_bf16_ties_at_text_positions",
            golden_ok);
    }
}

void test_latent_moe_route() {
    const int T = 6, E = 512, K = 16;
    const auto lg = normal(static_cast<size_t>(T) * E, 1.5f), bias = normal(E, 0.1f);
    std::vector<int32_t> ri(static_cast<size_t>(T) * K);
    std::vector<float> rw(ri.size());
    ref::latent_moe_route(lg.data(), bias.data(), ri.data(), rw.data(), T, E, K, 3.998f);
    Buf<float> d_l(lg), d_b(bias), w(rw.size());
    Buf<int32_t> ids(ri.size());
    launch_hy4_latent_moe_route(d_l.d, d_b.d, ids.d, w.d, T, E, K, 3.998f, true, nullptr);
    const bool same = ids.get() == ri;
    check("hy4_latent_moe_route_matches_reference", near_ref("route weights", w.get(), rw, 1e-4f) && same);
}

void test_fitq2_latent_moe() {
    struct Shape {
        const char* test;
        uint32_t T, D, E;
    };
    const float limit = 10.0f;
    const uint32_t K_top = 16u;
    for (const Shape& s : {Shape{"hy4_fitq2_latent_moe_decode_clamped_swiglu_parity", 1u, 1536u, 16u},
                           Shape{"hy4_fitq2_latent_moe_prefill_clamped_swiglu_parity", 20u, 512u, 24u},
                           Shape{"hy4_fitq2_latent_moe_chunk_clamped_swiglu_parity", 150u, 512u, 19u},
                           Shape{"hy4_fitq2_latent_moe_tiles_of_64_rows_clamped_swiglu_parity", 300u, 512u, 19u}}) {
        const uint32_t inter = s.D;
        std::vector<ink::Qwen4FitqExpertDesc> descs(s.E);
        std::vector<uint32_t> gst, dst, gsign, dsign;
        std::vector<uint16_t> gsr, dsr;
        std::vector<std::vector<float>> gu_w, dn_w;
        for (uint32_t e = 0; e < s.E; ++e) {
            FitqMatrix gu(10325, 2u * inter, s.D, 0.1f, 0.3f);
            FitqMatrix dn((e % 3u) ? 2030 : 10235, s.D, inter, 0.01f, 0.05f);
            if (e == 0u) {
                gsign = gu.signs;
                dsign = dn.signs;
            }
            auto& d = descs[e];
            d = ink::Qwen4FitqExpertDesc{};
            d.gu_streams_off = gst.size();
            d.gu_srow_off = gsr.size();
            d.gu_code_id = static_cast<uint32_t>(gu.code.code_id);
            d.gu_W = static_cast<uint32_t>(gu.code.words());
            d.gu_unit = gu.code.unit_f32();
            d.gu_centre = gu.code.centre;
            d.dn_streams_off = dst.size();
            d.dn_srow_off = dsr.size();
            d.dn_code_id = static_cast<uint32_t>(dn.code.code_id);
            d.dn_W = static_cast<uint32_t>(dn.code.words());
            d.dn_unit = dn.code.unit_f32();
            d.dn_centre = dn.code.centre;
            gst.insert(gst.end(), gu.streams.begin(), gu.streams.end());
            gsr.insert(gsr.end(), gu.srow.begin(), gu.srow.end());
            dst.insert(dst.end(), dn.streams.begin(), dn.streams.end());
            dsr.insert(dsr.end(), dn.srow.begin(), dn.srow.end());
            gu_w.push_back(gu.dense(gsign));
            dn_w.push_back(dn.dense(dsign));
        }
        const uint32_t slots = s.T * K_top;
        In x(normal(static_cast<size_t>(s.T) * s.D, 1.0f));
        std::vector<int32_t> ids(slots);
        std::vector<float> wts(slots);
        std::uniform_real_distribution<float> dw(0.05f, 0.5f);
        for (uint32_t t = 0; t < s.T; ++t) {
            std::vector<int32_t> all(s.E);
            for (uint32_t e = 0; e < s.E; ++e) all[e] = static_cast<int32_t>(e);
            std::shuffle(all.begin(), all.end(), g_rng);
            for (uint32_t k = 0; k < K_top; ++k) {
                ids[t * K_top + k] = all[k];
                wts[t * K_top + k] = dw(g_rng);
            }
        }
        std::vector<float> r(static_cast<size_t>(s.T) * s.D, 0.0f);
        size_t clamped = 0;
        for (uint32_t t = 0; t < s.T; ++t) {
            const float* xt = x.h.data() + static_cast<size_t>(t) * s.D;
            for (uint32_t k = 0; k < K_top; ++k) {
                const size_t e = static_cast<size_t>(ids[t * K_top + k]);
                std::vector<float> gu(2u * inter), act(inter);
                for (uint32_t i = 0; i < 2u * inter; ++i) {
                    float acc = 0.0f;
                    for (uint32_t c = 0; c < s.D; ++c) acc += gu_w[e][static_cast<size_t>(i) * s.D + c] * xt[c];
                    gu[i] = acc;
                }
                for (uint32_t i = 0; i < inter; ++i) {
                    clamped += gu[i] > limit || std::fabs(gu[inter + i]) > limit;
                    act[i] = ref::clamped_swiglu(gu[i], gu[inter + i], limit);
                }
                for (uint32_t i = 0; i < s.D; ++i) {
                    float acc = 0.0f;
                    for (uint32_t c = 0; c < inter; ++c) acc += dn_w[e][static_cast<size_t>(i) * inter + c] * act[c];
                    r[static_cast<size_t>(t) * s.D + i] += wts[t * K_top + k] * acc;
                }
            }
        }
        Buf<int32_t> d_ids(ids);
        Buf<float> d_w(wts), xr(x.h.size()), ar(static_cast<size_t>(slots) * (hy4_padded_row(inter) / 2u + 1u));
        Buf<Bf16> at(static_cast<size_t>(slots) * inter), dt(static_cast<size_t>(slots) * s.D);
        Buf<ink::Qwen4FitqExpertDesc> d_descs(descs);
        Buf<uint32_t> d_gst(gst), d_dst(dst), d_gs(gsign), d_ds(dsign);
        Buf<uint16_t> d_gsr(gsr), d_dsr(dsr);
        Buf<Bf16> out(r.size());
        launch_hy4_fitq2_latent_moe_bf16(
            x.d.d, d_ids.d, d_w.d, d_descs.d, d_gst.d, d_gsr.d, d_gs.d, d_dst.d, d_dsr.d, d_ds.d,
            xr.d, at.d, ar.d, dt.d, out.d, s.T, K_top, s.D, inter, 128u, 128u, limit, nullptr);
        const size_t total = static_cast<size_t>(slots) * inter;
        const bool exercised = clamped > total / 100u && clamped < total;
        if (!exercised) printf("  clamp engaged on %zu of %zu activations\n", clamped, total);
        check(s.test, near_ref(s.test, out, r, 0.02f) && exercised);
        if (s.T < 16u) continue;
        const std::vector<float> want = In::widen(out.get());
        bool same = true;
        for (const uint32_t rows : {1u, 2u, 5u, 8u, 9u, 16u, 32u, 33u, 64u}) {
            for (uint32_t t0 = 0; t0 < s.T; t0 += rows) {
                const uint32_t n = std::min(rows, s.T - t0);
                Buf<Bf16> part(static_cast<size_t>(n) * s.D);
                launch_hy4_fitq2_latent_moe_bf16(
                    x.d.d + static_cast<size_t>(t0) * s.D, d_ids.d + t0 * K_top, d_w.d + t0 * K_top, d_descs.d, d_gst.d, d_gsr.d,
                    d_gs.d, d_dst.d, d_dsr.d, d_ds.d, xr.d, at.d, ar.d, dt.d, part.d, n, K_top, s.D, inter, 128u, 128u, limit, nullptr);
                const std::vector<float> got = In::widen(part.get());
                same = same && std::equal(got.begin(), got.end(), want.begin() + static_cast<size_t>(t0) * s.D);
            }
        }
        check(s.T > 32u ? "hy4_fitq2_latent_moe_chunk_has_the_bits_of_smaller_batches" : "hy4_fitq2_latent_moe_rows_have_the_same_bits_for_every_batch_size", same);
    }
}

void test_dfly_fusion_and_indices() {
    const int Q = 8, H = 1024;
    const size_t sH = H;
    In blocks(normal(Q * sH, 1.0f)), hidden(normal(sH, 2.0f)), en(normal(sH, 0.2f, 1.0f)), hn(normal(sH, 0.2f, 1.0f));
    In eh(normal(2 * sH * sH, 0.02f)), g0(normal(sH, 0.7f)), g1(normal(sH, 0.7f)), g2(normal(sH, 0.7f));
    bool ok = true;
    for (bool fuse012 : {true, false}) {
        In b(blocks.h);
        Buf<Bf16> comb(2 * sH), fused(sH);
        launch_hy4_dfly_mtp_fusion(
            b.d.d, hidden.d.d, en.d.d, hn.d.d, eh.d.d, g0.d.d, g1.d.d, g2.d.d, comb.d, fused.d, 1, Q, H, kEps, fuse012, nullptr);
        std::vector<float> r = blocks.h;
        dref::mtp_fusion(
            r.data(), hidden.h.data(), en.h.data(), hn.h.data(), eh.h.data(), g0.h.data(), g1.h.data(), g2.h.data(), Q, H, kEps, fuse012);
        ok = near_ref(fuse012 ? "fuse012" : "slot0", b.d, r, kBf16Tol) && ok;
    }
    check("hy4_dfly_mtp_fusion_matches_reference", ok);

    const int len = 40, window = 16;
    std::vector<int32_t> hist(len);
    for (int i = 0; i < len; ++i) hist[static_cast<size_t>(i)] = (i % 9 == 0) ? -1 : 3 * i;
    Buf<int32_t> d_hist(hist);
    bool idx_ok = true;
    for (int anchor : {100, 5}) {
        std::vector<int32_t> r;
        for (int q = 0; q < Q; ++q) {
            std::vector<int32_t> row;
            dref::build_reuse_sparse_indices(hist.data(), len, anchor, window, Q, q, row);
            r.insert(r.end(), row.begin(), row.end());
        }
        Buf<int32_t> out(r.size());
        launch_hy4_dfly_reuse_indices(d_hist.d, out.d, len, window, Q, anchor, nullptr);
        idx_ok = out.get() == r && idx_ok;
    }
    check("hy4_dfly_reuse_indices_match_reference", idx_ok);
}

void test_dfly_attention() {
    const int Q = 8, heads = 3, rank = 512, rdim = 64, anchor = 70, topk = 24;
    const int stride = rank + rdim;
    In target(normal(static_cast<size_t>(anchor) * stride, 1.0f)), draft(normal(static_cast<size_t>(Q) * stride, 1.0f));
    In q(normal(static_cast<size_t>(Q) * heads * stride, 1.0f));
    const auto sink = normal(heads, 1.0f, 2.0f);
    Buf<float> d_sink(sink);
    std::vector<int32_t> hist(topk);
    for (int i = 0; i < topk; ++i) hist[static_cast<size_t>(i)] = (i * 7) % anchor;
    const int w = topk + 16 + Q;
    std::vector<int32_t> idx;
    for (int s = 0; s < Q; ++s) {
        std::vector<int32_t> row;
        dref::build_reuse_sparse_indices(hist.data(), topk, anchor, 16, Q, s, row);
        idx.insert(idx.end(), row.begin(), row.end());
    }
    Buf<int32_t> d_idx(idx);
    Hy4MlaDims dims;
    dims.heads = heads;
    std::vector<int32_t> pos(Q);
    for (int s = 0; s < Q; ++s) pos[static_cast<size_t>(s)] = anchor + s;
    const RowSet rows(pos, std::vector<int32_t>(Q, 0));
    Buf<Hy4KvView> views(std::vector<Hy4KvView>{{target.d.d, nullptr, nullptr, 0}});
    bool ok = true;
    for (bool sparse : {true, false}) {
        std::vector<float> r(static_cast<size_t>(Q) * heads * rank);
        dref::mla_draft_attention_reuse(
            q.h.data(), target.h.data(), draft.h.data(), sink.data(), sparse ? idx.data() : nullptr, sparse ? w : 0,
            r.data(), Q, heads, anchor, rank, rdim, 1.0f / 16.0f);
        Buf<Bf16> out(r.size());
        const int max_keys = sparse ? w : anchor + Q;
        Buf<float> scores(static_cast<size_t>(Q) * heads * max_keys);
        launch_hy4_dfly_attn_reuse(
            q.d.d, views.d, draft.d.d, d_sink.d, sparse ? d_idx.d : nullptr, scores.d, scores.n, out.d, rows.view(), Q, dims,
            sparse ? w : 0, max_keys, 1.0f / 16.0f, nullptr);
        ok = near_ref(sparse ? "dfly sparse" : "dfly full", out, r, 0.015f) && ok;
    }
    check("hy4_dfly_attn_reuse_bf16_matches_reference", ok);
}

void test_dfly_logit_correction_and_confidence() {
    const int H = 1024, inter = 1024, rank = 128, V = 5000;
    const size_t sH = H;
    In hidden(normal(sH, 2.0f)), prev(normal(sH, 0.5f)), hn(normal(sH, 0.2f, 1.0f)), en(normal(sH, 0.2f, 1.0f));
    In gate(normal(2 * sH * inter, 0.03f)), up(normal(2 * sH * inter, 0.03f));
    In down(normal(static_cast<size_t>(rank) * inter, 0.05f)), outw(normal(static_cast<size_t>(V) * rank, 0.1f));
    const auto logits = normal(V, 0.5f);
    std::vector<float> r = logits, low(rank);
    dref::logit_correction_step(
        r.data(), hidden.h.data(), prev.h.data(), hn.h.data(), en.h.data(), gate.h.data(), up.h.data(), down.h.data(),
        outw.h.data(), 0.6f, low.data(), H, inter, rank, V, kEps);
    Buf<Bf16> comb(2 * sH), act(2 * inter), d_low(rank);
    Buf<float> d_logits(logits);
    launch_hy4_dfly_logit_correction(
        hidden.d.d, prev.d.d, hn.d.d, en.d.d, gate.d.d, up.d.d, down.d.d, outw.d.d, 0.6f, comb.d, act.d, d_low.d,
        d_logits.d, 1, H, inter, rank, V, kEps, nullptr);
    const bool l = near_ref("lc logits", d_logits.get(), r, 0.02f);
    const bool lo = near_ref("lc low", d_low, low, 0.02f);
    check("hy4_dfly_bf16_logit_correction_matches_reference", l && lo);

    In lc(normal(rank, 1.0f)), proj(normal(H + rank, 0.03f));
    const std::vector<float> bias = {0.3f};
    Buf<float> d_bias(bias);
    bool ok = true;
    for (bool with_lc : {true, false}) {
        Buf<float> prob(1);
        launch_hy4_dfly_confidence(hidden.d.d, with_lc ? lc.d.d : nullptr, proj.d.d, d_bias.d, prob.d, H, rank, nullptr);
        const float want = dref::confidence_head_prob(hidden.h.data(), lc.h.data(), proj.h.data(), bias[0], H, rank, with_lc);
        const float got = prob.get()[0];
        if (!(std::fabs(got - want) < 1e-3f)) {
            printf("  confidence with_lc=%d got=%g want=%g\n", with_lc, got, want);
            ok = false;
        }
    }
    check("hy4_dfly_confidence_matches_reference", ok);
}

void test_row_helpers() {
    const int rows = 5, H = 300, copies = 4;
    In table(normal(static_cast<size_t>(rows) * H, 1.0f));
    const std::vector<int32_t> ids = {3, -1, 0, 5, 4};
    Buf<int32_t> d_ids(ids);
    Buf<Bf16> out(ids.size() * copies * H);
    launch_hy4_take_rows(table.d.d, d_ids.d, out.d, static_cast<int>(ids.size()), rows, copies, H, nullptr);
    const auto got = In::widen(out.get());
    bool ok = true;
    for (size_t i = 0; i < got.size(); ++i) {
        const int32_t id = ids[i / (static_cast<size_t>(copies) * H)];
        const float want = id >= 0 && id < rows ? table.h[static_cast<size_t>(id) * H + i % H] : 0.0f;
        ok = ok && got[i] == want;
    }
    check("hy4_take_rows_copies_rows_and_zeroes_ids_outside_the_table", ok);

    const size_t n = 1031;
    In gate(normal(n, 6.0f)), up(normal(n, 20.0f));
    Buf<Bf16> act(n);
    launch_hy4_swiglu_bf16(gate.d.d, up.d.d, act.d, n, nullptr);
    std::vector<float> want(n), sum(n);
    for (size_t i = 0; i < n; ++i) {
        want[i] = gate.h[i] / (1.0f + std::exp(-gate.h[i])) * up.h[i];
        sum[i] = gate.h[i] + up.h[i];
    }
    const bool swiglu = near_ref("swiglu", act, want, 0.01f);
    launch_hy4_add_bf16(up.d.d, gate.d.d, n, nullptr);
    check("hy4_swiglu_and_add_match_reference", swiglu && near_ref("add", up.d, sum, 0.01f));

    const int T = 6, V = 1003;
    auto logits = normal(static_cast<size_t>(T) * V, 1.0f, -20.0f);
    const std::vector<int32_t> at = {0, 1002, 255, 256, 700, 511};
    for (int t = 0; t < T; ++t) logits[static_cast<size_t>(t) * V + at[static_cast<size_t>(t)]] = -1.0f;
    logits[3u * V + 900u] = -1.0f;
    Buf<float> d_logits(logits);
    Buf<int32_t> best(T);
    launch_hy4_argmax(d_logits.d, best.d, T, V, nullptr);
    check("hy4_argmax_returns_the_lowest_index_of_the_maximum", best.get() == at);
}

void test_decode_non_hy4_shapes_bit_parity() {
    {
        const int max_t = 16, N = 192, K = 640;
        In x(normal(static_cast<size_t>(max_t) * K, 1.0f)), w(normal(static_cast<size_t>(N) * K, 0.2f));
        Buf<float> one(static_cast<size_t>(max_t) * N);
        for (int t = 0; t < max_t; ++t) {
            launch_hy4_linear(x.d.d + static_cast<size_t>(t) * K, w.d.d, nullptr, nullptr, one.d + static_cast<size_t>(t) * N, 1, N, K, nullptr);
        }
        const std::vector<float> ref_one = one.get();
        bool same = true;
        for (int T : {1, 2, 4, 5, 8, 16}) {
            Buf<float> y(static_cast<size_t>(T) * N);
            launch_hy4_linear(x.d.d, w.d.d, nullptr, nullptr, y.d, T, N, K, nullptr);
            const std::vector<float> got = y.get();
            same = same && std::equal(got.begin(), got.end(), ref_one.begin());
        }
        check("hy4_linear_decode_rows_have_same_bits_non_hy4_shape", same);
    }
    {
        const int max_t = 16, hc = 3, H = 768;
        In x(normal(static_cast<size_t>(max_t) * hc * H, 1.0f)), nw(normal(H, 0.2f, 1.0f));
        const std::vector<float> fn = normal(static_cast<size_t>(2 * hc) * hc * H, 0.05f);
        const std::vector<float> sc = {0.4f, 0.6f};
        const std::vector<float> bs = normal(static_cast<size_t>(2 * hc), 0.3f);
        Buf<float> d_fn(fn), d_sc(sc), d_bs(bs);
        Buf<Bf16> one_y(static_cast<size_t>(max_t) * H);
        Buf<float> one_p(static_cast<size_t>(max_t) * hc);
        for (int t = 0; t < max_t; ++t) {
            launch_hy4_ihc_pre(
                x.d.d + static_cast<size_t>(t) * hc * H, d_fn.d, d_sc.d, d_bs.d, one_y.d + static_cast<size_t>(t) * H,
                one_p.d + static_cast<size_t>(t) * hc, 1, hc, H, 2.0f, 1e-6f, kEps, nullptr);
        }
        const std::vector<float> ref_y = In::widen(one_y.get()), ref_p = one_p.get();
        bool same = true;
        for (int T : {1, 4, 5, 16}) {
            Buf<Bf16> y(static_cast<size_t>(T) * H);
            Buf<float> p(static_cast<size_t>(T) * hc);
            launch_hy4_ihc_pre(x.d.d, d_fn.d, d_sc.d, d_bs.d, y.d, p.d, T, hc, H, 2.0f, 1e-6f, kEps, nullptr);
            const std::vector<float> gy = In::widen(y.get()), gp = p.get();
            same = same && std::equal(gy.begin(), gy.end(), ref_y.begin()) && std::equal(gp.begin(), gp.end(), ref_p.begin());
        }
        check("hy4_ihc_pre_decode_rows_have_same_bits_non_hy4_shape", same);
    }
    {
        Hy4MlaDims dims;
        dims.heads = 6;
        dims.qk_nope = 96;
        dims.rope_dim = 32;
        dims.v_dim = 128;
        dims.kv_rank = 256;
        const int max_t = 16;
        const size_t lat_row = static_cast<size_t>(dims.heads) * dims.kv_rank;
        const size_t v_row = static_cast<size_t>(dims.heads) * dims.v_dim;
        In lat(normal(static_cast<size_t>(max_t) * lat_row, 1.0f));
        In kv_b(normal(static_cast<size_t>(dims.heads) * (dims.qk_nope + dims.v_dim) * dims.kv_rank, 0.2f));
        In gate(normal(static_cast<size_t>(max_t) * v_row, 1.0f));
        Buf<Bf16> one(static_cast<size_t>(max_t) * v_row);
        for (int t = 0; t < max_t; ++t) {
            launch_hy4_mla_unabsorb_v_gate(
                lat.d.d + static_cast<size_t>(t) * lat_row, kv_b.d.d, gate.d.d + static_cast<size_t>(t) * v_row,
                one.d + static_cast<size_t>(t) * v_row, 1, dims, nullptr);
        }
        const std::vector<float> ref_one = In::widen(one.get());
        bool same = true;
        for (int T : {1, 4, 5, 16}) {
            Buf<Bf16> y(static_cast<size_t>(T) * v_row);
            launch_hy4_mla_unabsorb_v_gate(lat.d.d, kv_b.d.d, gate.d.d, y.d, T, dims, nullptr);
            const std::vector<float> got = In::widen(y.get());
            same = same && std::equal(got.begin(), got.end(), ref_one.begin());
        }
        check("hy4_mla_unabsorb_decode_rows_have_same_bits_non_hy4_shape", same);
    }
}

void test_packed_verify_rows_20_24_bit_parity() {
    {
        const int max_t = 24, N = 512, K = 640;
        In x(normal(static_cast<size_t>(max_t) * K, 1.0f)), w(normal(static_cast<size_t>(N) * K, 0.2f));
        Buf<float> one(static_cast<size_t>(max_t) * N);
        for (int t = 0; t < max_t; ++t) {
            launch_hy4_linear(x.d.d + static_cast<size_t>(t) * K, w.d.d, nullptr, nullptr, one.d + static_cast<size_t>(t) * N, 1, N, K, nullptr);
        }
        const std::vector<float> ref_one = one.get();
        bool same = true;
        for (int T : {17, 20, 24}) {
            Buf<float> y(static_cast<size_t>(T) * N);
            launch_hy4_linear(x.d.d, w.d.d, nullptr, nullptr, y.d, T, N, K, nullptr);
            const std::vector<float> got = y.get();
            same = same && std::equal(got.begin(), got.end(), ref_one.begin());
        }
        check("hy4_linear_rows_20_24_have_same_bits_as_single_row", same);
    }
    {
        const uint32_t max_t = 24u, N = 3072u, K = 512u;
        FitqMatrix m(1035u, N, K, 0.01f, 0.05f);
        In x(normal(static_cast<size_t>(max_t) * K, 1.0f));
        Buf<uint32_t> streams(m.streams);
        Buf<uint16_t> srow(m.srow);
        Buf<float> rot(static_cast<size_t>(max_t) * hy4_padded_row(K));
        Buf<Bf16> one(static_cast<size_t>(max_t) * N);
        for (uint32_t t = 0u; t < max_t; ++t) {
            launch_hy4_fitq2_linear(
                x.d.d + static_cast<size_t>(t) * K, streams.d, srow.d, nullptr, rot.d, one.d + static_cast<size_t>(t) * N, nullptr, 1u, N, K,
                1035u, m.code.unit_f32(), m.code.centre, 128u, false, nullptr);
        }
        const std::vector<Bf16> ref_one = one.get();
        bool same = true;
        for (uint32_t T : {17u, 20u, 24u}) {
            Buf<Bf16> y(static_cast<size_t>(T) * N);
            launch_hy4_fitq2_linear(
                x.d.d, streams.d, srow.d, nullptr, rot.d, y.d, nullptr, T, N, K, 1035u, m.code.unit_f32(), m.code.centre, 128u, false, nullptr);
            const std::vector<Bf16> got = y.get();
            same = same && std::memcmp(got.data(), ref_one.data(), got.size() * sizeof(Bf16)) == 0;
        }
        check("hy4_fitq2_linear_rows_20_24_have_same_bits_as_single_row", same);
    }
    {
        Hy4MlaDims dims;
        dims.heads = 4;
        dims.qk_nope = 192;
        dims.rope_dim = 64;
        dims.v_dim = 256;
        dims.kv_rank = 512;
        const int max_t = 20;
        const size_t qk = static_cast<size_t>(dims.qk_nope + dims.rope_dim);
        const size_t stride = static_cast<size_t>(dims.kv_rank + dims.rope_dim);
        const size_t lat_row = static_cast<size_t>(dims.heads) * dims.kv_rank;
        const size_t v_row = static_cast<size_t>(dims.heads) * dims.v_dim;
        In q_b(normal(static_cast<size_t>(max_t) * dims.heads * qk, 1.0f));
        In kv_b(normal(static_cast<size_t>(dims.heads) * (dims.qk_nope + dims.v_dim) * dims.kv_rank, 0.05f));
        In lat(normal(static_cast<size_t>(max_t) * lat_row, 1.0f));
        In gate(normal(static_cast<size_t>(max_t) * v_row, 1.0f));
        std::vector<int32_t> pos(max_t), slot(max_t, 0);
        for (int t = 0; t < max_t; ++t) pos[t] = 10 + t;
        RowSet rows(pos, slot);
        Buf<Bf16> q_one(static_cast<size_t>(max_t) * dims.heads * stride);
        Buf<Bf16> v_one(static_cast<size_t>(max_t) * v_row);
        for (int t = 0; t < max_t; ++t) {
            RowSet one_row({pos[t]}, {0});
            launch_hy4_mla_absorb_q(
                q_b.d.d + static_cast<size_t>(t) * dims.heads * qk, kv_b.d.d, q_one.d + static_cast<size_t>(t) * dims.heads * stride,
                one_row.view(), dims, nullptr);
            launch_hy4_mla_unabsorb_v_gate(
                lat.d.d + static_cast<size_t>(t) * lat_row, kv_b.d.d, gate.d.d + static_cast<size_t>(t) * v_row,
                v_one.d + static_cast<size_t>(t) * v_row, 1, dims, nullptr);
        }
        Buf<Bf16> q_batch(q_one.n), v_batch(v_one.n);
        launch_hy4_mla_absorb_q(q_b.d.d, kv_b.d.d, q_batch.d, rows.view(), dims, nullptr);
        launch_hy4_mla_unabsorb_v_gate(lat.d.d, kv_b.d.d, gate.d.d, v_batch.d, max_t, dims, nullptr);
        const auto q1 = q_one.get(), qb = q_batch.get();
        const auto v1 = v_one.get(), vb = v_batch.get();
        check("hy4_mla_rows_20_have_same_bits_as_single_row",
              std::memcmp(q1.data(), qb.data(), q1.size() * sizeof(Bf16)) == 0 &&
              std::memcmp(v1.data(), vb.data(), v1.size() * sizeof(Bf16)) == 0);
    }
}

}

int main() {
    if (hy4_rocm_test::skip_device("Hy4Flash ROCm kernels")) return 0;
    test_row_helpers();
    test_rmsnorm();
    test_linear();
    test_ihc_pre_post_head();
    test_decode_non_hy4_shapes_bit_parity();
    test_packed_verify_rows_20_24_bit_parity();
    test_engram_lookup();
    test_engram_gate_add();
    test_engram_gate_golden_and_nan();
    test_fitq2_unrotate();
    test_fitq2_linear_rows();
    test_products_with_gaps_between_rows();
    test_mla_prep_absorb_unabsorb();
    test_mla_three_axis_rope();
    test_mla_attention_modes();
    test_indexpool();
    test_indexpool_golden();
    test_latent_moe_route();
    test_fitq2_latent_moe();
    test_dfly_fusion_and_indices();
    test_dfly_attention();
    test_dfly_logit_correction_and_confidence();
    return hy4_rocm_test::summary("Hy4Flash ROCm kernels");
}
