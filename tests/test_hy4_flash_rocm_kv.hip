#include "models/hy4_flash/config.hpp"
#include "models/hy4_flash/dfly_reference.hpp"
#include "models/hy4_flash/reference.hpp"
#include "test_hy4_flash_rocm_common.hpp"

namespace {

using namespace hy4_rocm_test;
using namespace ink::hy4_rocm;
namespace ref = ink::hy4_flash_ref;
namespace dref = ink::hy4_flash_dfly_ref;

constexpr int kRank = 512;
constexpr int kRope = 64;
constexpr int kStride = kRank + kRope;

/** Split-scaled FP8 copy of `[n, kStride]` rows with the FP32 values it decodes to. */
struct Fp8Rows {
    std::vector<uint8_t> codes;
    std::vector<float> scales, decoded;
    explicit Fp8Rows(const std::vector<float>& v) : codes(v.size()), scales(v.size() / kStride * 2), decoded(v.size()) {
        for (size_t r = 0; r < v.size() / kStride; ++r) {
            const float* src = v.data() + r * kStride;
            uint8_t* dst = codes.data() + r * kStride;
            ref::fp8_e4m3_quantize_token(src, kRank, dst, scales[2 * r]);
            ref::fp8_e4m3_quantize_token(src + kRank, kRope, dst + kRank, scales[2 * r + 1]);
            ref::fp8_e4m3_dequantize_token(dst, scales[2 * r], kRank, decoded.data() + r * kStride);
            ref::fp8_e4m3_dequantize_token(dst + kRank, scales[2 * r + 1], kRope, decoded.data() + r * kStride + kRank);
        }
    }
};

void test_ring_prep_and_attention() {
    Hy4MlaDims dims;
    dims.heads = 3;
    dims.rope_theta = 1e4f;
    const int cap = 48, window = 20;
    const float scale = 1.0f / 16.0f;
    In kv(normal(static_cast<size_t>(cap) * kStride, 1.0f));
    Buf<Hy4KvView> views(std::vector<Hy4KvView>{{kv.d.d, nullptr, nullptr, cap}});
    RowSet rows({140, 141, 142, 143, 144, 145}, {0, 0, 0, 0, 0, 0});
    const int T = 6;
    In kv_a(normal(static_cast<size_t>(T) * kStride, 2.0f)), norm(normal(kRank, 0.2f, 1.0f));
    launch_hy4_mla_prep_kv(kv_a.d.d, norm.d.d, views.d, rows.view(), dims, nullptr);
    std::vector<float> r = kv.h;
    for (int t = 0; t < T; ++t) {
        const float* src = kv_a.h.data() + static_cast<size_t>(t) * kStride;
        float* dst = r.data() + static_cast<size_t>(ref::swa_ring_index(rows.pos[t], cap)) * kStride;
        dref::rmsnorm_f32(src, norm.h.data(), dst, kRank, dims.eps);
        rope(src + kRank, dst + kRank, kRope, rows.pos[t], dims.rope_theta);
    }
    check("hy4_swa_ring_prep_wraps_and_keeps_other_rows", near_ref("ring prep", kv.d, r, 0.01f));

    In full(r);
    Buf<Hy4KvView> full_views(std::vector<Hy4KvView>{{full.d.d, nullptr, nullptr, cap}});
    In q(normal(static_cast<size_t>(T) * dims.heads * kStride, 1.0f));
    const auto sink = normal(dims.heads, 1.0f, 2.0f);
    Buf<float> d_sink(sink);
    Buf<Bf16> out(static_cast<size_t>(T) * dims.heads * kRank);
    Buf<float> scores(static_cast<size_t>(T) * dims.heads * window);
    launch_hy4_mla_attn(
        q.d.d, full_views.d, d_sink.d, nullptr, scores.d, scores.n, out.d, rows.view(), dims, window, 0, window, scale, nullptr);
    std::vector<float> ra(out.n);
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < dims.heads; ++h) {
            const size_t i = static_cast<size_t>(t) * dims.heads + h;
            ref::swa_mla_attention_ref(
                q.h.data() + i * kStride, full.h.data(), cap, rows.pos[t], window, kRank, kRope, scale,
                sink[static_cast<size_t>(h)], ra.data() + i * kRank);
        }
    }
    check("hy4_swa_ring_attention_matches_reference_across_wrap", near_ref("ring attn", out, ra, 0.015f));
}

void test_fp8_prep() {
    Hy4MlaDims dims;
    const int len = 32;
    RowSet rows({9, 30, 10}, {0, 1, 0});
    In kv_a(normal(static_cast<size_t>(3) * kStride, 2.0f)), norm(normal(kRank, 0.2f, 1.0f));
    Buf<uint8_t> c0(static_cast<size_t>(len) * kStride), c1(static_cast<size_t>(len) * kStride);
    Buf<float> s0(static_cast<size_t>(len) * 2), s1(static_cast<size_t>(len) * 2);
    Buf<Hy4KvView> views(std::vector<Hy4KvView>{{nullptr, c0.d, s0.d, 0}, {nullptr, c1.d, s1.d, 0}});
    launch_hy4_mla_prep_kv(kv_a.d.d, norm.d.d, views.d, rows.view(), dims, nullptr);
    const std::vector<std::vector<uint8_t>> codes = {c0.get(), c1.get()};
    const std::vector<std::vector<float>> scales = {s0.get(), s1.get()};
    size_t nonzero = 0;
    size_t in_rows = 0;
    for (const auto& c : codes) nonzero += c.size() - static_cast<size_t>(std::count(c.begin(), c.end(), uint8_t{0}));
    bool ok = true;
    for (int t = 0; t < 3; ++t) {
        const float* src = kv_a.h.data() + static_cast<size_t>(t) * kStride;
        std::vector<float> want(kStride);
        dref::rmsnorm_f32(src, norm.h.data(), want.data(), kRank, dims.eps);
        rope(src + kRank, want.data() + kRank, kRope, rows.pos[t], dims.rope_theta);
        const size_t slot = static_cast<size_t>(rows.slot[t]);
        const size_t row = static_cast<size_t>(rows.pos[t]);
        for (int part = 0; part < 2; ++part) {
            const int off = part ? kRank : 0;
            const int n = part ? kRope : kRank;
            float peak = 0.0f;
            for (int d = 0; d < n; ++d) peak = std::max(peak, std::fabs(want[static_cast<size_t>(off + d)]));
            const float sc = scales[slot][2 * row + part];
            ok = ok && std::fabs(sc - peak / 448.0f) <= 1e-4f * peak / 448.0f;
            for (int d = 0; d < n; ++d) {
                const float v = want[static_cast<size_t>(off + d)];
                const uint8_t code = codes[slot][row * kStride + off + d];
                in_rows += code != 0u;
                ok = ok && std::fabs(ref::fp8_e4m3fn_to_f32(code) * sc - v) <= std::fabs(v) * 0.0627f + peak * 3e-6f;
            }
        }
    }
    check("hy4_fp8_kv_prep_split_scales_round_to_nearest", ok && nonzero > 0 && nonzero == in_rows);
}

void test_fp8_attention() {
    Hy4MlaDims dims;
    dims.heads = 3;
    const int len = 96, sparse_k = 24;
    const float scale = 1.0f / 16.0f;
    auto v = normal(static_cast<size_t>(len) * kStride, 1.0f);
    for (int r = 0; r < len; ++r) {
        for (int d = kRank; d < kStride; ++d) v[static_cast<size_t>(r) * kStride + d] *= 6.0f;
    }
    const Fp8Rows kv(v);
    Buf<uint8_t> codes(kv.codes);
    Buf<float> scales(kv.scales);
    Buf<Hy4KvView> views(std::vector<Hy4KvView>{{nullptr, codes.d, scales.d, 0}});
    RowSet rows({90, 60}, {0, 0});
    In q(normal(static_cast<size_t>(2) * dims.heads * kStride, 0.5f));
    const auto sink = normal(dims.heads, 1.0f, 2.0f);
    Buf<float> d_sink(sink);
    std::vector<int32_t> sparse;
    for (int t = 0; t < 2; ++t) {
        for (int i = 0; i < sparse_k; ++i) sparse.push_back((i * 11) % rows.pos[t]);
    }
    Buf<int32_t> d_sparse(sparse);
    bool ok = true;
    Buf<float> scores(static_cast<size_t>(8) * dims.heads * len);
    for (bool use_sparse : {false, true}) {
        Buf<Bf16> out(static_cast<size_t>(2) * dims.heads * kRank);
        std::vector<float> r(out.n);
        for (int t = 0; t < 2; ++t) {
            dref::mla_draft_attention_reuse(
                q.h.data() + static_cast<size_t>(t) * dims.heads * kStride, kv.decoded.data(),
                kv.decoded.data() + static_cast<size_t>(rows.pos[t]) * kStride, sink.data(),
                use_sparse ? sparse.data() + t * sparse_k : nullptr, use_sparse ? sparse_k : 0,
                r.data() + static_cast<size_t>(t) * dims.heads * kRank, 1, dims.heads, rows.pos[t], kRank, kRope, scale);
        }
        launch_hy4_mla_attn(
            q.d.d, views.d, d_sink.d, use_sparse ? d_sparse.d : nullptr, scores.d, scores.n, out.d, rows.view(), dims, 0,
            use_sparse ? sparse_k : 0, use_sparse ? sparse_k : 91, scale, nullptr);
        ok = near_ref(use_sparse ? "fp8 sparse" : "fp8 full", out, r, 0.015f) && ok;
    }
    check("hy4_fp8_kv_attention_matches_reference", ok);

    const int Q = 8, anchor = 70;
    In draft(normal(static_cast<size_t>(Q) * kStride, 1.0f)), dq(normal(static_cast<size_t>(Q) * dims.heads * kStride, 0.5f));
    const RowSet draft_rows({70, 71, 72, 73, 74, 75, 76, 77}, std::vector<int32_t>(Q, 0));
    std::vector<float> r(static_cast<size_t>(Q) * dims.heads * kRank);
    dref::mla_draft_attention_reuse(
        dq.h.data(), kv.decoded.data(), draft.h.data(), sink.data(), nullptr, 0, r.data(), Q, dims.heads, anchor, kRank, kRope, scale);
    Buf<Bf16> out(r.size());
    launch_hy4_dfly_attn_reuse(
        dq.d.d, views.d, draft.d.d, d_sink.d, nullptr, scores.d, scores.n, out.d, draft_rows.view(), Q, dims, 0, anchor + Q,
        scale, nullptr);
    check("hy4_dfly_attn_reuse_reads_fp8_target_kv", near_ref("dfly fp8", out, r, 0.015f));
}

void test_indexpool_token_ring() {
    const int D = 128, R = 4, cap = 16;
    In tok(normal(static_cast<size_t>(cap) * D, 1.0f)), raw(normal(static_cast<size_t>(4) * D, 2.0f)), norm(normal(D, 0.2f, 1.0f));
    Buf<Bf16> pool(static_cast<size_t>(32) * D);
    Buf<Hy4IndexView> views(std::vector<Hy4IndexView>{{tok.d.d, pool.d, cap}});
    RowSet rows({100, 101, 102, 103}, {0, 0, 0, 0});
    launch_hy4_indexpool_token_k(raw.d.d, norm.d.d, views.d, rows.view(), D, 1e-5f, nullptr);
    std::vector<float> rt = tok.h;
    for (int t = 0; t < 4; ++t) {
        dref::rmsnorm_f32(raw.h.data() + t * D, norm.h.data(),
                          rt.data() + static_cast<size_t>(ref::swa_ring_index(rows.pos[t], cap)) * D, D, 1e-5f);
    }
    const bool stored = near_ref("ring token_k", tok.d, rt, 0.01f);
    std::vector<float> eye(static_cast<size_t>(D) * D, 0.0f), zero(static_cast<size_t>(D) * D, 0.0f);
    for (int d = 0; d < D; ++d) eye[static_cast<size_t>(d) * D + d] = 1.0f;
    const auto ape = normal(static_cast<size_t>(R) * D, 0.5f), kn = normal(D, 0.2f, 1.0f);
    Buf<float> wv(eye), wg(zero), d_ape(ape), d_kn(kn);
    launch_hy4_indexpool_pool(wv.d, wg.d, d_ape.d, d_kn.d, views.d, rows.view(), nullptr, R, D, Hy4IndexRope{}, 1e-5f, nullptr);
    std::vector<float> vg(static_cast<size_t>(R) * 2 * D, 0.0f), rp(static_cast<size_t>(32) * D, 0.0f);
    for (int m = 0; m < R; ++m) {
        const float* row = rt.data() + static_cast<size_t>(ref::swa_ring_index(100 + m, cap)) * D;
        std::copy(row, row + D, vg.begin() + static_cast<long>(m) * 2 * D);
    }
    std::vector<float> pooled(D);
    ref::indexpool_gated_pool(vg.data(), ape.data(), kn.data(), pooled.data(), R, D, 1e-5f);
    std::copy(pooled.begin(), pooled.end(), rp.begin() + 25L * D);
    rope(pooled.data() + 64, rp.data() + static_cast<size_t>(25) * D + 64, 64, 100, 1e7f);
    check("hy4_indexpool_token_ring_pools_linear_group", near_ref("ring pool", pool, rp, 0.02f) && stored);
}

}

int main() {
    if (hy4_rocm_test::skip_device("Hy4Flash ROCm KV")) return 0;
    test_ring_prep_and_attention();
    test_fp8_prep();
    test_fp8_attention();
    test_indexpool_token_ring();
    return hy4_rocm_test::summary("Hy4Flash ROCm KV");
}
