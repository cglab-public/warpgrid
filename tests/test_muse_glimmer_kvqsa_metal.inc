#include "models/muse_glimmer/kvqsa.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <set>
#include <vector>

namespace muse_glimmer_kvqsa_metal_test {

template <typename T>
static id<MTLBuffer> alloc_vec(const std::vector<T>& v) {
    return [g_ctx.dev newBufferWithBytes:v.data()
                                  length:std::max<size_t>(16u, v.size() * sizeof(T))
                                 options:MTLResourceStorageModeShared];
}

static id<MTLBuffer> alloc_zero(size_t bytes) {
    id<MTLBuffer> b = [g_ctx.dev newBufferWithLength:std::max<size_t>(16u, bytes)
                                             options:MTLResourceStorageModeShared];
    memset(b.contents, 0, std::max<size_t>(16u, bytes));
    return b;
}

struct TestMgKvqsaNormParams {
    uint32_t T;
    uint32_t idx_heads;
    uint32_t idx_dim;
    float eps;
};

struct TestMgKvqsaCompressParams {
    uint32_t T;
    uint32_t start_pos;
    uint32_t idx_dim;
    uint32_t compress_ratio;
    uint32_t slot_id;
    uint32_t max_blocks;
    float eps;
    uint32_t save_snaps;
};

struct TestMgKvqsaScoreParams {
    uint32_t T;
    uint32_t start_pos;
    uint32_t max_pin0;
    uint32_t idx_heads;
    uint32_t idx_dim;
    uint32_t compress_ratio;
    uint32_t n_pin;
    uint32_t slot_id;
    uint32_t max_blocks;
};

struct TestMgKvqsaTopkParams {
    uint32_t T;
    uint32_t start_pos;
    uint32_t max_pin0;
    uint32_t compress_ratio;
    uint32_t n_sel;
    uint32_t n_pin;
};

struct TestMgAttnSparseSplitKParams {
    uint32_t T;
    uint32_t start_pos;
    uint32_t Hq;
    uint32_t Hkv;
    uint32_t HD;
    uint32_t kv_cap;
    uint32_t slot_id;
    uint64_t slot_stride;
    uint32_t num_splits;
    uint32_t compress_ratio;
    uint32_t n_sel;
    uint32_t n_pin;
};

struct TestMgAttnDenseSplitKParams {
    uint32_t T;
    uint32_t start_pos;
    uint32_t Hq;
    uint32_t Hkv;
    uint32_t HD;
    uint32_t kv_cap;
    uint32_t sliding_window;
    uint32_t slot_id;
    uint64_t slot_stride;
    uint32_t num_splits;
};

static void test_q_norm_and_k_compress_parity() {
    auto p_qnorm = g_ctx.pso("mg_kvqsa_q_norm");
    auto p_kcomp = g_ctx.pso("mg_kvqsa_k_compress");
    EXPECT_TRUE(p_qnorm != nil && p_kcomp != nil);

    const uint32_t idx_heads = 4;
    const uint32_t idx_dim = 128;
    const uint32_t r = 4;
    const uint32_t n_tokens = 20;
    const uint32_t max_blocks = 8;
    const float eps = 1e-5f;

    std::mt19937 rng(101);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    std::vector<float> q_in_f(n_tokens * idx_heads * idx_dim);
    std::vector<float> k_in_f(n_tokens * idx_dim);
    std::vector<float> qn_f(idx_dim), kn_f(idx_dim);
    for (auto& v : q_in_f) v = dist(rng);
    for (auto& v : k_in_f) v = dist(rng);
    for (uint32_t d = 0; d < idx_dim; ++d) {
        qn_f[d] = 0.25f + 0.002f * static_cast<float>(d);
        kn_f[d] = 0.30f + 0.001f * static_cast<float>(d);
    }

    std::vector<uint16_t> q_in_bf(q_in_f.size()), k_in_bf(k_in_f.size()), qn_bf(idx_dim), kn_bf(idx_dim);
    for (size_t i = 0; i < q_in_f.size(); ++i) q_in_bf[i] = ink::kvqsa_f32_to_bf16(q_in_f[i]);
    for (size_t i = 0; i < k_in_f.size(); ++i) k_in_bf[i] = ink::kvqsa_f32_to_bf16(k_in_f[i]);
    for (uint32_t d = 0; d < idx_dim; ++d) {
        qn_bf[d] = ink::kvqsa_f32_to_bf16(qn_f[d]);
        kn_bf[d] = ink::kvqsa_f32_to_bf16(kn_f[d]);
    }

    auto b_q = alloc_vec(q_in_bf);
    auto b_qn = alloc_vec(qn_bf);
    auto b_k = alloc_vec(k_in_bf);
    auto b_kn = alloc_vec(kn_bf);
    auto b_tail = alloc_zero(r * idx_dim * sizeof(uint16_t));
    auto b_blk = alloc_zero(max_blocks * idx_dim * sizeof(uint16_t));
    auto b_snaps = alloc_zero(16u * r * idx_dim * sizeof(uint16_t));

    id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

    TestMgKvqsaNormParams np{n_tokens, idx_heads, idx_dim, eps};
    [enc setComputePipelineState:p_qnorm];
    [enc setBuffer:b_q offset:0 atIndex:0];
    [enc setBuffer:b_qn offset:0 atIndex:1];
    [enc setBytes:&np length:sizeof(np) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(n_tokens, idx_heads, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    TestMgKvqsaCompressParams cp1{13u, 0u, idx_dim, r, 0u, max_blocks, eps, 0u};
    [enc setComputePipelineState:p_kcomp];
    [enc setBuffer:b_k offset:0 atIndex:0];
    [enc setBuffer:b_kn offset:0 atIndex:1];
    [enc setBuffer:b_tail offset:0 atIndex:2];
    [enc setBuffer:b_blk offset:0 atIndex:3];
    [enc setBuffer:b_snaps offset:0 atIndex:4];
    [enc setBytes:&cp1 length:sizeof(cp1) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    for (uint32_t t = 13u; t < n_tokens; ++t) {
        TestMgKvqsaCompressParams cp2{1u, t, idx_dim, r, 0u, max_blocks, eps, 0u};
        [enc setComputePipelineState:p_kcomp];
        [enc setBuffer:b_k offset:(size_t)t * idx_dim * sizeof(uint16_t) atIndex:0];
        [enc setBuffer:b_kn offset:0 atIndex:1];
        [enc setBuffer:b_tail offset:0 atIndex:2];
        [enc setBuffer:b_blk offset:0 atIndex:3];
        [enc setBuffer:b_snaps offset:0 atIndex:4];
        [enc setBytes:&cp2 length:sizeof(cp2) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    [enc endEncoding];
    EXPECT_TRUE(g_ctx.run_cb(cb));

    const auto* got_q = reinterpret_cast<const uint16_t*>(b_q.contents);
    for (uint32_t t = 0; t < n_tokens; ++t) {
        for (uint32_t h = 0; h < idx_heads; ++h) {
            std::vector<float> ref(idx_dim);
            ink::kvqsa_rmsnorm_cpu(
                q_in_f.data() + (t * idx_heads + h) * idx_dim, qn_f.data(), ref.data(), idx_dim, eps);
            for (uint32_t d = 0; d < idx_dim; ++d) {
                float err = std::fabs(ink::kvqsa_bf16_to_f32(got_q[(t * idx_heads + h) * idx_dim + d]) - ref[d]);
                EXPECT_TRUE(err < 2e-2f);
            }
        }
    }

    std::vector<float> ref_blk((n_tokens / r) * idx_dim, 0.0f);
    ink::kvqsa_compress_blocks_cpu(k_in_f.data(), kn_f.data(), ref_blk.data(), n_tokens, idx_dim, r, eps);
    const auto* got_blk = reinterpret_cast<const uint16_t*>(b_blk.contents);
    for (uint32_t b = 0; b < n_tokens / r; ++b) {
        for (uint32_t d = 0; d < idx_dim; ++d) {
            float err = std::fabs(ink::kvqsa_bf16_to_f32(got_blk[b * idx_dim + d]) - ref_blk[b * idx_dim + d]);
            EXPECT_TRUE(err < 2e-2f);
        }
    }
}

static void test_score_and_topk_parity() {
    auto p_score = g_ctx.pso("mg_kvqsa_score_blocks");
    auto p_topk = g_ctx.pso("mg_kvqsa_topk_blocks");
    EXPECT_TRUE(p_score != nil && p_topk != nil);

    const uint32_t idx_heads = 4;
    const uint32_t idx_dim = 128;
    const uint32_t r = 4;
    const uint32_t n_blocks = 1024;
    const uint32_t n_pin = 16;
    const uint32_t n_sel = 32;
    const uint32_t pos = n_blocks * r - 1;
    const uint32_t own = pos / r;
    const uint32_t pin0 = own - n_pin;

    std::mt19937 rng(202);
    std::uniform_real_distribution<float> dist(-0.3f, 0.3f);
    std::vector<float> q_f(idx_heads * idx_dim), blk_f(n_blocks * idx_dim);
    for (auto& v : q_f) v = dist(rng);
    for (auto& v : blk_f) v = dist(rng);

    const std::vector<uint32_t> planted = {7, 113, 405, 888};
    for (uint32_t pb : planted) {
        for (uint32_t d = 0; d < idx_dim; ++d) {
            blk_f[pb * idx_dim + d] = q_f[d] * 5.0f;
        }
    }

    std::vector<uint16_t> q_bf(q_f.size()), blk_bf(blk_f.size());
    for (size_t i = 0; i < q_f.size(); ++i) q_bf[i] = ink::kvqsa_f32_to_bf16(q_f[i]);
    for (size_t i = 0; i < blk_f.size(); ++i) blk_bf[i] = ink::kvqsa_f32_to_bf16(blk_f[i]);

    auto b_q = alloc_vec(q_bf);
    auto b_blk = alloc_vec(blk_bf);
    auto b_scores = alloc_zero(pin0 * sizeof(float));
    auto b_sel = alloc_zero(n_sel * sizeof(int32_t));

    id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

    TestMgKvqsaScoreParams sp{1u, pos, pin0, idx_heads, idx_dim, r, n_pin, 0u, n_blocks};
    [enc setComputePipelineState:p_score];
    [enc setBuffer:b_q offset:0 atIndex:0];
    [enc setBuffer:b_blk offset:0 atIndex:1];
    [enc setBuffer:b_scores offset:0 atIndex:2];
    [enc setBytes:&sp length:sizeof(sp) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((pin0 + 127u) / 128u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    TestMgKvqsaTopkParams tp{1u, pos, pin0, r, n_sel, n_pin};
    [enc setComputePipelineState:p_topk];
    [enc setBuffer:b_scores offset:0 atIndex:0];
    [enc setBuffer:b_sel offset:0 atIndex:1];
    [enc setBytes:&tp length:sizeof(tp) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    [enc endEncoding];
    EXPECT_TRUE(g_ctx.run_cb(cb));

    const auto* got_sel = reinterpret_cast<const int32_t*>(b_sel.contents);
    std::set<int32_t> uniq;
    for (uint32_t i = 0; i < n_sel; ++i) {
        EXPECT_TRUE(got_sel[i] >= 0 && got_sel[i] < static_cast<int32_t>(pin0));
        uniq.insert(got_sel[i]);
    }
    EXPECT_TRUE(uniq.size() == n_sel);
    for (uint32_t pb : planted) {
        EXPECT_TRUE(uniq.count(static_cast<int32_t>(pb)) == 1u);
    }
}

static void test_sparse_attn_dense_equivalence() {
    auto p_sparse = g_ctx.pso("mg_attn_gated_sparse_decode_splitk");
    auto p_dense = g_ctx.pso("mg_attn_gated_decode_splitk");
    auto p_red = g_ctx.pso("mg_attn_gated_splitk_reduce");
    EXPECT_TRUE(p_sparse != nil && p_dense != nil && p_red != nil);

    const uint32_t Hq = 8;
    const uint32_t Hkv = 2;
    const uint32_t HD = 128;
    const uint32_t r = 4;
    const uint32_t kv_cap = 256;
    const uint32_t num_splits = 4;

    std::mt19937 rng(303);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::vector<uint16_t> k_bf(kv_cap * Hkv * HD), v_bf(kv_cap * Hkv * HD);
    for (auto& x : k_bf) x = ink::kvqsa_f32_to_bf16(dist(rng));
    for (auto& x : v_bf) x = ink::kvqsa_f32_to_bf16(dist(rng));

    auto b_k = alloc_vec(k_bf);
    auto b_v = alloc_vec(v_bf);

    for (uint32_t pos : {128u, 129u, 130u, 131u}) {
        const uint32_t own = pos / r;
        const uint32_t n_pin = 4;
        const uint32_t pin0 = own - n_pin;
        const uint32_t n_sel = pin0;

        std::vector<uint16_t> q_bf(Hq * HD), g_bf(Hq * HD);
        for (auto& x : q_bf) x = ink::kvqsa_f32_to_bf16(dist(rng));
        for (auto& x : g_bf) x = ink::kvqsa_f32_to_bf16(dist(rng));
        std::vector<int32_t> sel(n_sel);
        for (uint32_t i = 0; i < n_sel; ++i) sel[i] = static_cast<int32_t>(i);

        auto b_q = alloc_vec(q_bf);
        auto b_g = alloc_vec(g_bf);
        auto b_sel = alloc_vec(sel);
        auto b_sk_m = alloc_zero(Hq * num_splits * sizeof(float));
        auto b_sk_l = alloc_zero(Hq * num_splits * sizeof(float));
        auto b_sk_o = alloc_zero(Hq * num_splits * HD * sizeof(float));
        auto b_out_s = alloc_zero(Hq * HD * sizeof(uint16_t));
        auto b_out_d = alloc_zero(Hq * HD * sizeof(uint16_t));

        id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        TestMgAttnSparseSplitKParams ssp{1u, pos, Hq, Hkv, HD, kv_cap, 0u, 0ull, num_splits, r, n_sel, n_pin};
        TestMgAttnDenseSplitKParams dsp{1u, pos, Hq, Hkv, HD, kv_cap, 0u, 0u, 0ull, num_splits};

        [enc setComputePipelineState:p_sparse];
        [enc setBuffer:b_q offset:0 atIndex:0];
        [enc setBuffer:b_k offset:0 atIndex:1];
        [enc setBuffer:b_v offset:0 atIndex:2];
        [enc setBuffer:b_sel offset:0 atIndex:3];
        [enc setBuffer:b_sk_m offset:0 atIndex:4];
        [enc setBuffer:b_sk_l offset:0 atIndex:5];
        [enc setBuffer:b_sk_o offset:0 atIndex:6];
        [enc setBytes:&ssp length:sizeof(ssp) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(Hq, 1, num_splits)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:p_red];
        [enc setBuffer:b_g offset:0 atIndex:0];
        [enc setBuffer:b_sk_m offset:0 atIndex:1];
        [enc setBuffer:b_sk_l offset:0 atIndex:2];
        [enc setBuffer:b_sk_o offset:0 atIndex:3];
        [enc setBuffer:b_out_s offset:0 atIndex:4];
        [enc setBytes:&dsp length:sizeof(dsp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(Hq, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        [enc setComputePipelineState:p_dense];
        [enc setBuffer:b_q offset:0 atIndex:0];
        [enc setBuffer:b_k offset:0 atIndex:1];
        [enc setBuffer:b_v offset:0 atIndex:2];
        [enc setBuffer:b_sk_m offset:0 atIndex:3];
        [enc setBuffer:b_sk_l offset:0 atIndex:4];
        [enc setBuffer:b_sk_o offset:0 atIndex:5];
        [enc setBytes:&dsp length:sizeof(dsp) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(Hq, 1, num_splits)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:p_red];
        [enc setBuffer:b_g offset:0 atIndex:0];
        [enc setBuffer:b_sk_m offset:0 atIndex:1];
        [enc setBuffer:b_sk_l offset:0 atIndex:2];
        [enc setBuffer:b_sk_o offset:0 atIndex:3];
        [enc setBuffer:b_out_d offset:0 atIndex:4];
        [enc setBytes:&dsp length:sizeof(dsp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(Hq, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        [enc endEncoding];
        EXPECT_TRUE(g_ctx.run_cb(cb));

        const auto* os = reinterpret_cast<const uint16_t*>(b_out_s.contents);
        const auto* od = reinterpret_cast<const uint16_t*>(b_out_d.contents);
        float max_err = 0.0f;
        for (uint32_t i = 0; i < Hq * HD; ++i) {
            max_err = std::max(max_err, std::fabs(ink::kvqsa_bf16_to_f32(os[i]) - ink::kvqsa_bf16_to_f32(od[i])));
        }
        EXPECT_TRUE(max_err < 1e-2f);
    }
}

static void test_bsa_k_summary_and_selection_parity() {
    auto p_sum = g_ctx.pso("mg_bsa_update_k_summary");
    auto p_score = g_ctx.pso("mg_bsa_score_blocks");
    auto p_topk = g_ctx.pso("mg_bsa_topk_blocks");
    auto p_sparse = g_ctx.pso("mg_attn_gated_sparse_decode_splitk");
    auto p_dense = g_ctx.pso("mg_attn_gated_decode_splitk");
    auto p_red = g_ctx.pso("mg_attn_gated_splitk_reduce");
    EXPECT_TRUE(p_sum != nil && p_score != nil && p_topk != nil && p_sparse != nil && p_dense != nil && p_red != nil);

    struct TestMgBsaSummaryParams {
        uint32_t b_begin;
        uint32_t b_end;
        uint32_t Hkv;
        uint32_t HD;
        uint32_t block_size;
        uint32_t slot_id;
        uint64_t slot_stride;
        uint32_t max_blocks;
    };
    struct TestMgBsaScoreParams {
        uint32_t T;
        uint32_t start_pos;
        uint32_t max_pin0;
        uint32_t Hq;
        uint32_t Hkv;
        uint32_t HD;
        uint32_t block_size;
        uint32_t sink_blocks;
        uint32_t local_blocks;
        uint32_t slot_id;
        uint32_t max_blocks;
    };
    struct TestMgBsaTopkParams {
        uint32_t T;
        uint32_t start_pos;
        uint32_t max_pin0;
        uint32_t block_size;
        uint32_t sink_blocks;
        uint32_t top_k_blocks;
        uint32_t local_blocks;
    };

    const uint32_t Hq = 32;
    const uint32_t Hkv = 2;
    const uint32_t HD = 128;
    const uint32_t bs = 16;
    const uint32_t n_blocks = 32;
    const uint32_t kv_cap = n_blocks * bs;
    const uint32_t pos = kv_cap - 1u;

    std::mt19937 rng(404);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    std::vector<float> k_f(kv_cap * Hkv * HD), v_f(kv_cap * Hkv * HD);
    std::vector<float> q_f(Hq * HD), g_f(Hq * HD);
    for (auto& x : k_f) x = dist(rng);
    for (auto& x : v_f) x = dist(rng);
    for (auto& x : q_f) x = dist(rng);
    for (auto& x : g_f) x = dist(rng);

    const uint32_t needle_blk = 13u;
    const uint32_t retrieval_head = 21u;
    const uint32_t retrieval_kv = retrieval_head / (Hq / Hkv);
    for (uint32_t d = 0; d < HD; ++d) {
        q_f[retrieval_head * HD + d] = (d % 2u == 0u) ? 2.5f : -2.5f;
        for (uint32_t j = 0; j < bs; ++j) {
            k_f[((needle_blk * bs + j) * Hkv + retrieval_kv) * HD + d] = q_f[retrieval_head * HD + d] * 4.0f;
        }
    }

    std::vector<uint16_t> k_bf(k_f.size()), v_bf(v_f.size()), q_bf(q_f.size()), g_bf(g_f.size());
    for (size_t i = 0; i < k_f.size(); ++i) k_bf[i] = ink::kvqsa_f32_to_bf16(k_f[i]);
    for (size_t i = 0; i < v_f.size(); ++i) v_bf[i] = ink::kvqsa_f32_to_bf16(v_f[i]);
    for (size_t i = 0; i < q_f.size(); ++i) q_bf[i] = ink::kvqsa_f32_to_bf16(q_f[i]);
    for (size_t i = 0; i < g_f.size(); ++i) g_bf[i] = ink::kvqsa_f32_to_bf16(g_f[i]);

    auto b_k = alloc_vec(k_bf);
    auto b_v = alloc_vec(v_bf);
    auto b_q = alloc_vec(q_bf);
    auto b_g = alloc_vec(g_bf);
    auto b_blk = alloc_zero(n_blocks * Hkv * HD * sizeof(uint16_t));

    const uint32_t sink_blocks = 2u;
    const uint32_t top_k_blocks = 6u;
    const uint32_t local_blocks = 4u;
    const uint32_t n_sel = sink_blocks + top_k_blocks;
    const uint32_t own = pos / bs;
    const uint32_t pin0 = own - local_blocks;

    auto b_scores = alloc_zero(pin0 * sizeof(float));
    auto b_sel = alloc_zero(n_sel * sizeof(int32_t));

    id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

    TestMgBsaSummaryParams sump{0u, n_blocks, Hkv, HD, bs, 0u, 0ull, n_blocks};
    [enc setComputePipelineState:p_sum];
    [enc setBuffer:b_k offset:0 atIndex:0];
    [enc setBuffer:b_blk offset:0 atIndex:1];
    [enc setBytes:&sump length:sizeof(sump) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(n_blocks, Hkv, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    TestMgBsaScoreParams scp{1u, pos, pin0, Hq, Hkv, HD, bs, sink_blocks, local_blocks, 0u, n_blocks};
    [enc setComputePipelineState:p_score];
    [enc setBuffer:b_q offset:0 atIndex:0];
    [enc setBuffer:b_blk offset:0 atIndex:1];
    [enc setBuffer:b_scores offset:0 atIndex:2];
    [enc setBytes:&scp length:sizeof(scp) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((pin0 + 127u) / 128u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    TestMgBsaTopkParams tkp{1u, pos, pin0, bs, sink_blocks, top_k_blocks, local_blocks};
    [enc setComputePipelineState:p_topk];
    [enc setBuffer:b_scores offset:0 atIndex:0];
    [enc setBuffer:b_sel offset:0 atIndex:1];
    [enc setBytes:&tkp length:sizeof(tkp) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    [enc endEncoding];
    EXPECT_TRUE(g_ctx.run_cb(cb));

    std::vector<float> ref_blk(n_blocks * Hkv * HD, 0.0f);
    ink::bsa_update_k_summary_cpu(k_f.data(), ref_blk.data(), 0, static_cast<int>(kv_cap), Hkv, HD, bs, n_blocks);
    const auto* got_blk = reinterpret_cast<const uint16_t*>(b_blk.contents);
    for (size_t i = 0; i < ref_blk.size(); ++i) {
        EXPECT_TRUE(std::fabs(ink::kvqsa_bf16_to_f32(got_blk[i]) - ref_blk[i]) < 2e-2f);
    }

    const auto* got_sel = reinterpret_cast<const int32_t*>(b_sel.contents);
    std::set<int32_t> uniq;
    for (uint32_t i = 0; i < n_sel; ++i) {
        EXPECT_TRUE(got_sel[i] >= 0 && got_sel[i] < static_cast<int32_t>(pin0));
        uniq.insert(got_sel[i]);
    }
    EXPECT_TRUE(uniq.size() == n_sel);
    EXPECT_TRUE(uniq.count(0) == 1u);
    EXPECT_TRUE(uniq.count(1) == 1u);
    EXPECT_TRUE(uniq.count(static_cast<int32_t>(needle_blk)) == 1u);

    const uint32_t full_topk = pin0;
    const uint32_t full_n_sel = sink_blocks + full_topk;
    auto b_sel_full = alloc_zero(full_n_sel * sizeof(int32_t));
    const uint32_t num_splits = 4u;
    auto b_sk_m = alloc_zero(Hq * num_splits * sizeof(float));
    auto b_sk_l = alloc_zero(Hq * num_splits * sizeof(float));
    auto b_sk_o = alloc_zero(Hq * num_splits * HD * sizeof(float));
    auto b_out_s = alloc_zero(Hq * HD * sizeof(uint16_t));
    auto b_out_d = alloc_zero(Hq * HD * sizeof(uint16_t));

    id<MTLCommandBuffer> cb2 = [g_ctx.q commandBuffer];
    id<MTLComputeCommandEncoder> enc2 = [cb2 computeCommandEncoder];

    TestMgBsaTopkParams tkp_full{1u, pos, pin0, bs, sink_blocks, full_topk, local_blocks};
    [enc2 setComputePipelineState:p_topk];
    [enc2 setBuffer:b_scores offset:0 atIndex:0];
    [enc2 setBuffer:b_sel_full offset:0 atIndex:1];
    [enc2 setBytes:&tkp_full length:sizeof(tkp_full) atIndex:2];
    [enc2 dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    TestMgAttnSparseSplitKParams ssp{1u, pos, Hq, Hkv, HD, kv_cap, 0u, 0ull, num_splits, bs, full_n_sel, local_blocks};
    TestMgAttnDenseSplitKParams dsp{1u, pos, Hq, Hkv, HD, kv_cap, 0u, 0u, 0ull, num_splits};

    [enc2 setComputePipelineState:p_sparse];
    [enc2 setBuffer:b_q offset:0 atIndex:0];
    [enc2 setBuffer:b_k offset:0 atIndex:1];
    [enc2 setBuffer:b_v offset:0 atIndex:2];
    [enc2 setBuffer:b_sel_full offset:0 atIndex:3];
    [enc2 setBuffer:b_sk_m offset:0 atIndex:4];
    [enc2 setBuffer:b_sk_l offset:0 atIndex:5];
    [enc2 setBuffer:b_sk_o offset:0 atIndex:6];
    [enc2 setBytes:&ssp length:sizeof(ssp) atIndex:7];
    [enc2 dispatchThreadgroups:MTLSizeMake(Hq, 1, num_splits)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [enc2 setComputePipelineState:p_red];
    [enc2 setBuffer:b_g offset:0 atIndex:0];
    [enc2 setBuffer:b_sk_m offset:0 atIndex:1];
    [enc2 setBuffer:b_sk_l offset:0 atIndex:2];
    [enc2 setBuffer:b_sk_o offset:0 atIndex:3];
    [enc2 setBuffer:b_out_s offset:0 atIndex:4];
    [enc2 setBytes:&dsp length:sizeof(dsp) atIndex:5];
    [enc2 dispatchThreadgroups:MTLSizeMake(Hq, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

    [enc2 setComputePipelineState:p_dense];
    [enc2 setBuffer:b_q offset:0 atIndex:0];
    [enc2 setBuffer:b_k offset:0 atIndex:1];
    [enc2 setBuffer:b_v offset:0 atIndex:2];
    [enc2 setBuffer:b_sk_m offset:0 atIndex:3];
    [enc2 setBuffer:b_sk_l offset:0 atIndex:4];
    [enc2 setBuffer:b_sk_o offset:0 atIndex:5];
    [enc2 setBytes:&dsp length:sizeof(dsp) atIndex:6];
    [enc2 dispatchThreadgroups:MTLSizeMake(Hq, 1, num_splits)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [enc2 setComputePipelineState:p_red];
    [enc2 setBuffer:b_g offset:0 atIndex:0];
    [enc2 setBuffer:b_sk_m offset:0 atIndex:1];
    [enc2 setBuffer:b_sk_l offset:0 atIndex:2];
    [enc2 setBuffer:b_sk_o offset:0 atIndex:3];
    [enc2 setBuffer:b_out_d offset:0 atIndex:4];
    [enc2 setBytes:&dsp length:sizeof(dsp) atIndex:5];
    [enc2 dispatchThreadgroups:MTLSizeMake(Hq, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

    [enc2 endEncoding];
    EXPECT_TRUE(g_ctx.run_cb(cb2));

    const auto* os = reinterpret_cast<const uint16_t*>(b_out_s.contents);
    const auto* od = reinterpret_cast<const uint16_t*>(b_out_d.contents);
    float max_err = 0.0f;
    for (uint32_t i = 0; i < Hq * HD; ++i) {
        max_err = std::max(max_err, std::fabs(ink::kvqsa_bf16_to_f32(os[i]) - ink::kvqsa_bf16_to_f32(od[i])));
    }
    EXPECT_TRUE(max_err < 1e-2f);
}

static void run_all() {
    run_test("muse_glimmer_metal_kvqsa_q_norm_and_k_compress_parity", test_q_norm_and_k_compress_parity);
    run_test("muse_glimmer_metal_kvqsa_score_and_topk_parity", test_score_and_topk_parity);
    run_test("muse_glimmer_metal_kvqsa_sparse_attn_dense_equivalence", test_sparse_attn_dense_equivalence);
    run_test("muse_glimmer_metal_bsa_k_summary_and_selection_parity", test_bsa_k_summary_and_selection_parity);
}

}
