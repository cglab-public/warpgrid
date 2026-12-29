#include "pinforge_kv.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace pinforge_kv_metal_test {

struct TestPinForgeEncodeParams {
    uint32_t start_pos;
    uint32_t T;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    float qk_clip;
    float eps;
    uint32_t slot_id;
    uint32_t apply_norms;
};

struct TestPinForgeQPrepParams {
    uint32_t T;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t slot_id;
    float inv_sqrt_d;
};

struct TestPinForgeSplitKParams {
    uint32_t start_pos;
    uint32_t T;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t rel_extent;
    uint32_t num_splits;
    uint32_t has_rel_gate_sink;
};

template <typename T>
static id<MTLBuffer> alloc_vec(const std::vector<T>& v) {
    size_t bytes = v.size() * sizeof(T);
    size_t sz = std::max<size_t>(16u, bytes);
    id<MTLBuffer> b = [g_ctx.dev newBufferWithLength:sz options:MTLResourceStorageModeShared];
    std::memset(b.contents, 0, sz);
    if (bytes > 0) std::memcpy(b.contents, v.data(), bytes);
    return b;
}

static id<MTLBuffer> alloc_zero(size_t bytes) {
    size_t sz = std::max<size_t>(16u, bytes);
    id<MTLBuffer> b = [g_ctx.dev newBufferWithLength:sz options:MTLResourceStorageModeShared];
    std::memset(b.contents, 0, sz);
    return b;
}

static void test_pinforge_encode_and_q_prep_parity() {
    auto p_enc = g_ctx.pso("pinforge_encode_kv_kernel");
    auto p_qprep = g_ctx.pso("pinforge_q_prep_kernel");
    EXPECT_TRUE(p_enc != nil && p_qprep != nil);

    const uint32_t T = 32;
    const uint32_t n_heads = 24;
    const uint32_t n_kv_heads = 8;
    const uint32_t hd = 128;

    std::mt19937 rng(9001);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    std::vector<uint16_t> mu_f16(n_kv_heads * hd);
    for (size_t i = 0; i < mu_f16.size(); ++i) {
        mu_f16[i] = ink::pinforge_f32_to_f16(nd(rng) * 6.0f);
    }

    std::vector<uint16_t> k_bf16(T * n_kv_heads * hd), v_bf16(T * n_kv_heads * hd);
    std::vector<float> k_f32(T * n_kv_heads * hd), v_f32(T * n_kv_heads * hd);
    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t h = 0; h < n_kv_heads; ++h) {
            for (uint32_t d = 0; d < hd; ++d) {
                size_t idx = (static_cast<size_t>(t) * n_kv_heads + h) * hd + d;
                float mu = ink::pinforge_f16_to_f32(mu_f16[h * hd + d]);
                k_bf16[idx] = ink::pinforge_f32_to_bf16(mu + nd(rng));
                v_bf16[idx] = ink::pinforge_f32_to_bf16(nd(rng));
                k_f32[idx] = ink::pinforge_bf16_to_f32(k_bf16[idx]);
                v_f32[idx] = ink::pinforge_bf16_to_f32(v_bf16[idx]);
            }
        }
    }

    std::vector<int32_t> block_table = {2, 0, 1};
    const size_t total_pos = 3 * 64;
    id<MTLBuffer> b_k_in = alloc_vec(k_bf16);
    id<MTLBuffer> b_v_in = alloc_vec(v_bf16);
    id<MTLBuffer> b_mu = alloc_vec(mu_f16);
    id<MTLBuffer> b_bt = alloc_vec(block_table);
    id<MTLBuffer> b_k_pk = alloc_zero(total_pos * n_kv_heads * 32);
    id<MTLBuffer> b_v_pk = alloc_zero(total_pos * n_kv_heads * 32);
    id<MTLBuffer> b_k_sc = alloc_zero(total_pos * n_kv_heads * sizeof(uint16_t));
    id<MTLBuffer> b_v_sc = alloc_zero(total_pos * n_kv_heads * sizeof(uint16_t));

    TestPinForgeEncodeParams ep{0u, T, n_kv_heads, hd, 22.627417f, 1e-6f, 0u, 0u};
    id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:p_enc];
    [enc setBuffer:b_k_in offset:0 atIndex:0];
    [enc setBuffer:b_v_in offset:0 atIndex:1];
    [enc setBuffer:b_mu offset:0 atIndex:2];
    [enc setBuffer:b_k_pk offset:0 atIndex:3];
    [enc setBuffer:b_v_pk offset:0 atIndex:4];
    [enc setBuffer:b_k_sc offset:0 atIndex:5];
    [enc setBuffer:b_v_sc offset:0 atIndex:6];
    [enc setBytes:&ep length:sizeof(ep) atIndex:7];
    [enc setBuffer:b_bt offset:0 atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake(n_kv_heads, T, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    [enc endEncoding];
    EXPECT_TRUE(g_ctx.run_cb(cb));

    const auto* gpu_k_pk = static_cast<const uint8_t*>(b_k_pk.contents);
    const auto* gpu_v_pk = static_cast<const uint8_t*>(b_v_pk.contents);
    const auto* gpu_k_sc = static_cast<const uint16_t*>(b_k_sc.contents);
    const auto* gpu_v_sc = static_cast<const uint16_t*>(b_v_sc.contents);

    for (uint32_t t = 0; t < T; ++t) {
        size_t phys_tok = static_cast<size_t>(block_table[t >> 6]) * 64 + (t & 63u);
        for (uint32_t h = 0; h < n_kv_heads; ++h) {
            uint8_t ref_k_pk[32], ref_v_pk[32];
            uint16_t ref_k_sc = 0, ref_v_sc = 0;
            size_t in_off = (static_cast<size_t>(t) * n_kv_heads + h) * hd;
            ink::pinforge_encode_token_128(k_f32.data() + in_off, mu_f16.data() + h * hd, ref_k_pk, &ref_k_sc);
            ink::pinforge_encode_token_128(v_f32.data() + in_off, nullptr, ref_v_pk, &ref_v_sc);

            size_t tok_idx = phys_tok * n_kv_heads + h;
            float gpu_ks = ink::pinforge_f16_to_f32(gpu_k_sc[tok_idx]);
            float ref_ks = ink::pinforge_f16_to_f32(ref_k_sc);
            float gpu_vs = ink::pinforge_f16_to_f32(gpu_v_sc[tok_idx]);
            float ref_vs = ink::pinforge_f16_to_f32(ref_v_sc);
            EXPECT_TRUE(std::fabs(gpu_ks - ref_ks) <= 2e-3f * std::max(1.0f, std::fabs(ref_ks)));
            EXPECT_TRUE(std::fabs(gpu_vs - ref_vs) <= 2e-3f * std::max(1.0f, std::fabs(ref_vs)));
            int bit_diffs_k = 0, bit_diffs_v = 0;
            for (int b = 0; b < 32; ++b) {
                bit_diffs_k += __builtin_popcount(static_cast<unsigned>(gpu_k_pk[tok_idx * 32 + b] ^ ref_k_pk[b]));
                bit_diffs_v += __builtin_popcount(static_cast<unsigned>(gpu_v_pk[tok_idx * 32 + b] ^ ref_v_pk[b]));
            }
            EXPECT_TRUE(bit_diffs_k <= 2);
            EXPECT_TRUE(bit_diffs_v <= 2);
        }
    }

    std::vector<uint16_t> q_bf16(n_heads * hd);
    std::vector<float> q_f32(n_heads * hd);
    for (size_t i = 0; i < q_bf16.size(); ++i) {
        q_bf16[i] = ink::pinforge_f32_to_bf16(nd(rng));
        q_f32[i] = ink::pinforge_bf16_to_f32(q_bf16[i]);
    }
    id<MTLBuffer> b_q_in = alloc_vec(q_bf16);
    id<MTLBuffer> b_q_rot = alloc_zero(n_heads * hd * sizeof(uint16_t));
    id<MTLBuffer> b_q_bias = alloc_zero(n_heads * sizeof(float));

    TestPinForgeQPrepParams qp{1u, n_heads, n_kv_heads, hd, 0u, 1.0f / std::sqrt(128.0f)};
    id<MTLCommandBuffer> cb2 = [g_ctx.q commandBuffer];
    id<MTLComputeCommandEncoder> enc2 = [cb2 computeCommandEncoder];
    [enc2 setComputePipelineState:p_qprep];
    [enc2 setBuffer:b_q_in offset:0 atIndex:0];
    [enc2 setBuffer:b_mu offset:0 atIndex:1];
    [enc2 setBuffer:b_q_rot offset:0 atIndex:2];
    [enc2 setBuffer:b_q_bias offset:0 atIndex:3];
    [enc2 setBytes:&qp length:sizeof(qp) atIndex:4];
    [enc2 dispatchThreadgroups:MTLSizeMake(n_heads, 1, 1)
         threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    [enc2 endEncoding];
    EXPECT_TRUE(g_ctx.run_cb(cb2));

    const auto* gpu_q_rot = static_cast<const uint16_t*>(b_q_rot.contents);
    const auto* gpu_q_bias = static_cast<const float*>(b_q_bias.contents);
    uint32_t gqa = n_heads / n_kv_heads;
    for (uint32_t h = 0; h < n_heads; ++h) {
        float ref_rot[128];
        ink::pinforge_rotate128(q_f32.data() + h * hd, ref_rot);
        uint32_t kvh = h / gqa;
        float ref_bias = 0.0f;
        for (uint32_t d = 0; d < hd; ++d) {
            ref_bias += q_f32[h * hd + d] * ink::pinforge_f16_to_f32(mu_f16[kvh * hd + d]);
            float gval = ink::pinforge_bf16_to_f32(gpu_q_rot[h * hd + d]);
            EXPECT_TRUE(std::fabs(gval - ref_rot[d]) < 0.05f);
        }
        ref_bias *= qp.inv_sqrt_d;
        EXPECT_TRUE(std::fabs(gpu_q_bias[h] - ref_bias) < 1e-3f);
    }
}

static void test_pinforge_decode_splitk_parity() {
    auto p_enc = g_ctx.pso("pinforge_encode_kv_kernel");
    auto p_qprep = g_ctx.pso("pinforge_q_prep_kernel");
    auto p_splitk = g_ctx.pso("pinforge_decode_attn_nolu_splitk_kernel");
    auto p_reduce = g_ctx.pso("pinforge_decode_attn_splitk_reduce_kernel");
    EXPECT_TRUE(p_enc != nil && p_qprep != nil && p_splitk != nil && p_reduce != nil);

    const uint32_t seq_len = 384;
    const uint32_t n_heads = 24;
    const uint32_t n_kv_heads = 8;
    const uint32_t hd = 128;
    const uint32_t num_splits = 8;
    const uint32_t rel_extent = 16;

    std::mt19937 rng(777);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    std::vector<uint16_t> mu_f16(n_kv_heads * hd);
    for (auto& v : mu_f16) v = ink::pinforge_f32_to_f16(nd(rng) * 8.0f);

    std::vector<uint16_t> k_bf16(seq_len * n_kv_heads * hd), v_bf16(seq_len * n_kv_heads * hd);
    for (uint32_t t = 0; t < seq_len; ++t) {
        for (uint32_t h = 0; h < n_kv_heads; ++h) {
            for (uint32_t d = 0; d < hd; ++d) {
                size_t idx = (static_cast<size_t>(t) * n_kv_heads + h) * hd + d;
                float mu = ink::pinforge_f16_to_f32(mu_f16[h * hd + d]);
                k_bf16[idx] = ink::pinforge_f32_to_bf16(mu + nd(rng));
                v_bf16[idx] = ink::pinforge_f32_to_bf16(nd(rng));
            }
        }
    }

    std::vector<uint16_t> q_bf16(n_heads * hd);
    for (auto& v : q_bf16) v = ink::pinforge_f32_to_bf16(nd(rng) * 0.5f);

    std::vector<uint16_t> rel_bf16(n_heads * rel_extent);
    std::vector<uint16_t> gate_bf16(n_heads * hd);
    std::vector<uint16_t> sink_bf16(n_heads);
    for (auto& v : rel_bf16) v = ink::pinforge_f32_to_bf16(nd(rng) * 0.2f);
    for (auto& v : gate_bf16) v = ink::pinforge_f32_to_bf16(nd(rng));
    for (auto& v : sink_bf16) v = ink::pinforge_f32_to_bf16(nd(rng) * 0.3f);

    uint32_t n_blocks = (seq_len + 63u) / 64u;
    std::vector<int32_t> block_table(n_blocks);
    for (uint32_t b = 0; b < n_blocks; ++b) block_table[b] = static_cast<int32_t>(n_blocks - 1u - b);

    id<MTLBuffer> b_k_in = alloc_vec(k_bf16);
    id<MTLBuffer> b_v_in = alloc_vec(v_bf16);
    id<MTLBuffer> b_mu = alloc_vec(mu_f16);
    id<MTLBuffer> b_bt = alloc_vec(block_table);
    id<MTLBuffer> b_k_pk = alloc_zero(n_blocks * 64 * n_kv_heads * 32);
    id<MTLBuffer> b_v_pk = alloc_zero(n_blocks * 64 * n_kv_heads * 32);
    id<MTLBuffer> b_k_sc = alloc_zero(n_blocks * 64 * n_kv_heads * sizeof(uint16_t));
    id<MTLBuffer> b_v_sc = alloc_zero(n_blocks * 64 * n_kv_heads * sizeof(uint16_t));

    id<MTLBuffer> b_q_in = alloc_vec(q_bf16);
    id<MTLBuffer> b_q_rot = alloc_zero(n_heads * hd * sizeof(uint16_t));
    id<MTLBuffer> b_q_bias = alloc_zero(n_heads * sizeof(float));
    id<MTLBuffer> b_rel = alloc_vec(rel_bf16);
    id<MTLBuffer> b_gate = alloc_vec(gate_bf16);
    id<MTLBuffer> b_sink = alloc_vec(sink_bf16);
    id<MTLBuffer> b_part_ml = alloc_zero(n_heads * num_splits * 2 * sizeof(float));
    id<MTLBuffer> b_part_acc = alloc_zero(n_heads * num_splits * hd * sizeof(float));
    id<MTLBuffer> b_out = alloc_zero(n_heads * hd * sizeof(uint16_t));

    TestPinForgeEncodeParams ep{0u, seq_len, n_kv_heads, hd, 22.627417f, 1e-6f, 0u, 0u};
    TestPinForgeQPrepParams qp{1u, n_heads, n_kv_heads, hd, 0u, 1.0f / std::sqrt(128.0f)};
    TestPinForgeSplitKParams sp{seq_len - 1u, 1u, n_heads, n_kv_heads, hd, rel_extent, num_splits, 1u};

    id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:p_enc];
    [enc setBuffer:b_k_in offset:0 atIndex:0];
    [enc setBuffer:b_v_in offset:0 atIndex:1];
    [enc setBuffer:b_mu offset:0 atIndex:2];
    [enc setBuffer:b_k_pk offset:0 atIndex:3];
    [enc setBuffer:b_v_pk offset:0 atIndex:4];
    [enc setBuffer:b_k_sc offset:0 atIndex:5];
    [enc setBuffer:b_v_sc offset:0 atIndex:6];
    [enc setBytes:&ep length:sizeof(ep) atIndex:7];
    [enc setBuffer:b_bt offset:0 atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake(n_kv_heads, seq_len, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    [enc setComputePipelineState:p_qprep];
    [enc setBuffer:b_q_in offset:0 atIndex:0];
    [enc setBuffer:b_mu offset:0 atIndex:1];
    [enc setBuffer:b_q_rot offset:0 atIndex:2];
    [enc setBuffer:b_q_bias offset:0 atIndex:3];
    [enc setBytes:&qp length:sizeof(qp) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(n_heads, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    [enc setComputePipelineState:p_splitk];
    [enc setBuffer:b_q_rot offset:0 atIndex:0];
    [enc setBuffer:b_q_bias offset:0 atIndex:1];
    [enc setBuffer:b_k_pk offset:0 atIndex:2];
    [enc setBuffer:b_v_pk offset:0 atIndex:3];
    [enc setBuffer:b_k_sc offset:0 atIndex:4];
    [enc setBuffer:b_v_sc offset:0 atIndex:5];
    [enc setBuffer:b_rel offset:0 atIndex:6];
    [enc setBuffer:b_part_ml offset:0 atIndex:7];
    [enc setBuffer:b_part_acc offset:0 atIndex:8];
    [enc setBytes:&sp length:sizeof(sp) atIndex:9];
    [enc setBuffer:b_bt offset:0 atIndex:10];
    [enc dispatchThreadgroups:MTLSizeMake(n_kv_heads, num_splits, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    [enc setComputePipelineState:p_reduce];
    [enc setBuffer:b_part_ml offset:0 atIndex:0];
    [enc setBuffer:b_part_acc offset:0 atIndex:1];
    [enc setBuffer:b_gate offset:0 atIndex:2];
    [enc setBuffer:b_sink offset:0 atIndex:3];
    [enc setBuffer:b_out offset:0 atIndex:4];
    [enc setBytes:&sp length:sizeof(sp) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(n_heads, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    [enc endEncoding];
    EXPECT_TRUE(g_ctx.run_cb(cb));

    const auto* gpu_k_pk = static_cast<const uint8_t*>(b_k_pk.contents);
    const auto* gpu_v_pk = static_cast<const uint8_t*>(b_v_pk.contents);
    const auto* gpu_k_sc = static_cast<const uint16_t*>(b_k_sc.contents);
    const auto* gpu_v_sc = static_cast<const uint16_t*>(b_v_sc.contents);
    const auto* gpu_q_rot = static_cast<const uint16_t*>(b_q_rot.contents);
    const auto* gpu_q_bias = static_cast<const float*>(b_q_bias.contents);
    const auto* gpu_out = static_cast<const uint16_t*>(b_out.contents);

    uint32_t gqa = n_heads / n_kv_heads;
    float max_abs_err = 0.0f;
    for (uint32_t h = 0; h < n_heads; ++h) {
        uint32_t kvh = h / gqa;
        float q_rot_f[128];
        for (uint32_t d = 0; d < hd; ++d) q_rot_f[d] = ink::pinforge_bf16_to_f32(gpu_q_rot[h * hd + d]);

        std::vector<float> scores(seq_len);
        float max_s = -1e30f;
        for (uint32_t t = 0; t < seq_len; ++t) {
            size_t phys_tok = static_cast<size_t>(block_table[t >> 6]) * 64 + (t & 63u);
            size_t tok_idx = phys_tok * n_kv_heads + kvh;
            float s = ink::pinforge_dot_nolu_rotated_128(
                          q_rot_f, gpu_k_pk + tok_idx * 32, gpu_k_sc[tok_idx], 0.0f) * qp.inv_sqrt_d +
                      gpu_q_bias[h];
            uint32_t dist = (seq_len - 1u) - t;
            if (dist < rel_extent) s += ink::pinforge_bf16_to_f32(rel_bf16[h * rel_extent + dist]);
            scores[t] = s;
            max_s = std::max(max_s, s);
        }
        float sink_v = ink::pinforge_bf16_to_f32(sink_bf16[h]);
        max_s = std::max(max_s, sink_v);
        float denom = std::exp(sink_v - max_s);
        float acc_rot[128] = {};
        for (uint32_t t = 0; t < seq_len; ++t) {
            float p = std::exp(scores[t] - max_s);
            denom += p;
            size_t phys_tok = static_cast<size_t>(block_table[t >> 6]) * 64 + (t & 63u);
            size_t tok_idx = phys_tok * n_kv_heads + kvh;
            float v_rot[128];
            ink::pinforge_decode_nolu_rotated_128(gpu_v_pk + tok_idx * 32, gpu_v_sc[tok_idx], v_rot);
            for (uint32_t d = 0; d < hd; ++d) acc_rot[d] += p * v_rot[d];
        }
        for (uint32_t d = 0; d < hd; ++d) acc_rot[d] /= denom;
        float out_ref[128];
        ink::pinforge_unrotate128(acc_rot, out_ref);
        for (uint32_t d = 0; d < hd; ++d) {
            float g = ink::pinforge_bf16_to_f32(gate_bf16[h * hd + d]);
            float sig = 1.0f / (1.0f + std::exp(-g));
            float expected = out_ref[d] * sig;
            float actual = ink::pinforge_bf16_to_f32(gpu_out[h * hd + d]);
            max_abs_err = std::max(max_abs_err, std::fabs(actual - expected));
        }
    }
    EXPECT_TRUE(max_abs_err < 0.02f);
}

static void test_pinforge_metal_niah_and_131k_speed() {
    auto p_enc = g_ctx.pso("pinforge_encode_kv_kernel");
    auto p_qprep = g_ctx.pso("pinforge_q_prep_kernel");
    auto p_splitk = g_ctx.pso("pinforge_decode_attn_nolu_splitk_kernel");
    auto p_reduce = g_ctx.pso("pinforge_decode_attn_splitk_reduce_kernel");
    auto p_int4_splitk = g_ctx.pso("attention_int4_bms_verify_shared_splitk_kernel");
    EXPECT_TRUE(p_enc != nil && p_qprep != nil && p_splitk != nil && p_reduce != nil);

    const uint32_t seq_len = 4096;
    const uint32_t n_heads = 24;
    const uint32_t n_kv_heads = 8;
    const uint32_t hd = 128;
    const uint32_t num_splits = 16;
    const uint32_t n_blocks = seq_len / 64u;

    std::mt19937 rng(4242);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    std::vector<uint16_t> mu_f16(n_kv_heads * hd);
    for (auto& v : mu_f16) v = ink::pinforge_f32_to_f16(nd(rng) * 12.0f);

    std::vector<uint16_t> k_bf16(seq_len * n_kv_heads * hd), v_bf16(seq_len * n_kv_heads * hd);
    for (uint32_t t = 0; t < seq_len; ++t) {
        for (uint32_t h = 0; h < n_kv_heads; ++h) {
            for (uint32_t d = 0; d < hd; ++d) {
                size_t idx = (static_cast<size_t>(t) * n_kv_heads + h) * hd + d;
                k_bf16[idx] = ink::pinforge_f32_to_bf16(ink::pinforge_f16_to_f32(mu_f16[h * hd + d]) + nd(rng));
                v_bf16[idx] = ink::pinforge_f32_to_bf16(nd(rng) * 0.25f);
            }
        }
    }

    const uint32_t needle_pos = 2731;
    std::vector<float> needle_v(n_kv_heads * hd);
    std::vector<uint16_t> q_bf16(n_heads * hd);
    for (uint32_t h = 0; h < n_kv_heads; ++h) {
        float u[128], nsq = 0.0f;
        for (uint32_t d = 0; d < hd; ++d) { u[d] = nd(rng); nsq += u[d] * u[d]; }
        float inv_n = 1.0f / std::sqrt(nsq);
        for (uint32_t d = 0; d < hd; ++d) {
            u[d] *= inv_n;
            size_t idx = (static_cast<size_t>(needle_pos) * n_kv_heads + h) * hd + d;
            k_bf16[idx] = ink::pinforge_f32_to_bf16(ink::pinforge_f16_to_f32(mu_f16[h * hd + d]) + u[d] * std::sqrt(128.0f));
            float nv = (d % 2 == 0) ? 2.0f : -2.0f;
            needle_v[h * hd + d] = nv;
            v_bf16[idx] = ink::pinforge_f32_to_bf16(nv);
        }
        for (uint32_t g = 0; g < 3u; ++g) {
            for (uint32_t d = 0; d < hd; ++d) {
                q_bf16[(h * 3u + g) * hd + d] = ink::pinforge_f32_to_bf16(u[d] * 16.0f);
            }
        }
    }

    std::vector<int32_t> bt(n_blocks);
    for (uint32_t b = 0; b < n_blocks; ++b) bt[b] = static_cast<int32_t>(b);

    id<MTLBuffer> b_k_in = alloc_vec(k_bf16);
    id<MTLBuffer> b_v_in = alloc_vec(v_bf16);
    id<MTLBuffer> b_mu = alloc_vec(mu_f16);
    id<MTLBuffer> b_bt = alloc_vec(bt);
    id<MTLBuffer> b_k_pk = alloc_zero(seq_len * n_kv_heads * 32);
    id<MTLBuffer> b_v_pk = alloc_zero(seq_len * n_kv_heads * 32);
    id<MTLBuffer> b_k_sc = alloc_zero(seq_len * n_kv_heads * sizeof(uint16_t));
    id<MTLBuffer> b_v_sc = alloc_zero(seq_len * n_kv_heads * sizeof(uint16_t));
    id<MTLBuffer> b_q_in = alloc_vec(q_bf16);
    id<MTLBuffer> b_q_rot = alloc_zero(n_heads * hd * sizeof(uint16_t));
    id<MTLBuffer> b_q_bias = alloc_zero(n_heads * sizeof(float));
    id<MTLBuffer> b_dummy = alloc_zero(n_heads * hd * sizeof(uint16_t));
    id<MTLBuffer> b_part_ml = alloc_zero(n_heads * num_splits * 2 * sizeof(float));
    id<MTLBuffer> b_part_acc = alloc_zero(n_heads * num_splits * hd * sizeof(float));
    id<MTLBuffer> b_out = alloc_zero(n_heads * hd * sizeof(uint16_t));

    TestPinForgeEncodeParams ep{0u, seq_len, n_kv_heads, hd, 22.627417f, 1e-6f, 0u, 0u};
    TestPinForgeQPrepParams qp{1u, n_heads, n_kv_heads, hd, 0u, 1.0f / std::sqrt(128.0f)};
    TestPinForgeSplitKParams sp{seq_len - 1u, 1u, n_heads, n_kv_heads, hd, 0u, num_splits, 0u};

    id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:p_enc];
    [enc setBuffer:b_k_in offset:0 atIndex:0];
    [enc setBuffer:b_v_in offset:0 atIndex:1];
    [enc setBuffer:b_mu offset:0 atIndex:2];
    [enc setBuffer:b_k_pk offset:0 atIndex:3];
    [enc setBuffer:b_v_pk offset:0 atIndex:4];
    [enc setBuffer:b_k_sc offset:0 atIndex:5];
    [enc setBuffer:b_v_sc offset:0 atIndex:6];
    [enc setBytes:&ep length:sizeof(ep) atIndex:7];
    [enc setBuffer:b_bt offset:0 atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake(n_kv_heads, seq_len, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    [enc setComputePipelineState:p_qprep];
    [enc setBuffer:b_q_in offset:0 atIndex:0];
    [enc setBuffer:b_mu offset:0 atIndex:1];
    [enc setBuffer:b_q_rot offset:0 atIndex:2];
    [enc setBuffer:b_q_bias offset:0 atIndex:3];
    [enc setBytes:&qp length:sizeof(qp) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(n_heads, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    [enc setComputePipelineState:p_splitk];
    [enc setBuffer:b_q_rot offset:0 atIndex:0];
    [enc setBuffer:b_q_bias offset:0 atIndex:1];
    [enc setBuffer:b_k_pk offset:0 atIndex:2];
    [enc setBuffer:b_v_pk offset:0 atIndex:3];
    [enc setBuffer:b_k_sc offset:0 atIndex:4];
    [enc setBuffer:b_v_sc offset:0 atIndex:5];
    [enc setBuffer:b_dummy offset:0 atIndex:6];
    [enc setBuffer:b_part_ml offset:0 atIndex:7];
    [enc setBuffer:b_part_acc offset:0 atIndex:8];
    [enc setBytes:&sp length:sizeof(sp) atIndex:9];
    [enc setBuffer:b_bt offset:0 atIndex:10];
    [enc dispatchThreadgroups:MTLSizeMake(n_kv_heads, num_splits, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    [enc setComputePipelineState:p_reduce];
    [enc setBuffer:b_part_ml offset:0 atIndex:0];
    [enc setBuffer:b_part_acc offset:0 atIndex:1];
    [enc setBuffer:b_dummy offset:0 atIndex:2];
    [enc setBuffer:b_dummy offset:0 atIndex:3];
    [enc setBuffer:b_out offset:0 atIndex:4];
    [enc setBytes:&sp length:sizeof(sp) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(n_heads, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    [enc endEncoding];
    EXPECT_TRUE(g_ctx.run_cb(cb));

    const auto* gpu_out = static_cast<const uint16_t*>(b_out.contents);
    for (uint32_t h = 0; h < n_heads; ++h) {
        uint32_t kvh = h / 3u;
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (uint32_t d = 0; d < hd; ++d) {
            double a = static_cast<double>(ink::pinforge_bf16_to_f32(gpu_out[h * hd + d]));
            double b = static_cast<double>(needle_v[kvh * hd + d]);
            dot += a * b;
            na += a * a;
            nb += b * b;
        }
        double cos_sim = dot / (std::sqrt(na * nb) + 1e-12);
        EXPECT_TRUE(cos_sim > 0.85);
    }

    const uint32_t bench_seq = 131072;
    const uint32_t bench_splits = 64;
    const uint32_t bench_blocks = bench_seq / 64u;
    std::vector<int32_t> bt131(bench_blocks);
    for (uint32_t b = 0; b < bench_blocks; ++b) bt131[b] = static_cast<int32_t>(b);

    id<MTLBuffer> b_bt131 = alloc_vec(bt131);
    id<MTLBuffer> b_k131 = alloc_zero(static_cast<size_t>(bench_seq) * n_kv_heads * 32);
    id<MTLBuffer> b_v131 = alloc_zero(static_cast<size_t>(bench_seq) * n_kv_heads * 32);
    id<MTLBuffer> b_ks131 = alloc_zero(static_cast<size_t>(bench_seq) * n_kv_heads * sizeof(uint16_t));
    id<MTLBuffer> b_vs131 = alloc_zero(static_cast<size_t>(bench_seq) * n_kv_heads * sizeof(uint16_t));
    id<MTLBuffer> b_ml131 = alloc_zero(n_heads * bench_splits * 2 * sizeof(float));
    id<MTLBuffer> b_acc131 = alloc_zero(n_heads * bench_splits * hd * sizeof(float));
    TestPinForgeSplitKParams sp131{bench_seq - 1u, 1u, n_heads, n_kv_heads, hd, 0u, bench_splits, 0u};

    auto bench_pinforge = [&]() -> double {
        auto t0 = std::chrono::steady_clock::now();
        id<MTLCommandBuffer> bcb = [g_ctx.q commandBuffer];
        id<MTLComputeCommandEncoder> benc = [bcb computeCommandEncoder];
        for (int it = 0; it < 10; ++it) {
            [benc setComputePipelineState:p_splitk];
            [benc setBuffer:b_q_rot offset:0 atIndex:0];
            [benc setBuffer:b_q_bias offset:0 atIndex:1];
            [benc setBuffer:b_k131 offset:0 atIndex:2];
            [benc setBuffer:b_v131 offset:0 atIndex:3];
            [benc setBuffer:b_ks131 offset:0 atIndex:4];
            [benc setBuffer:b_vs131 offset:0 atIndex:5];
            [benc setBuffer:b_dummy offset:0 atIndex:6];
            [benc setBuffer:b_ml131 offset:0 atIndex:7];
            [benc setBuffer:b_acc131 offset:0 atIndex:8];
            [benc setBytes:&sp131 length:sizeof(sp131) atIndex:9];
            [benc setBuffer:b_bt131 offset:0 atIndex:10];
            [benc dispatchThreadgroups:MTLSizeMake(n_kv_heads, bench_splits, 1)
                 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        [benc endEncoding];
        if (!g_ctx.run_cb(bcb)) return -1.0;
        auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::milli>(t1 - t0).count() / 10.0;
    };
    EXPECT_TRUE(bench_pinforge() > 0.0);
    double pinforge_ms = bench_pinforge();
    EXPECT_TRUE(pinforge_ms > 0.0);

    if (p_int4_splitk != nil) {
        struct LocalAttnSplitKParams {
            uint32_t start_pos, T, cache_cap, is_local, window_size, n_heads, n_kv_heads, head_dim, rel_extent, num_splits;
        };
        id<MTLBuffer> b_i4_k = alloc_zero(static_cast<size_t>(bench_seq) * n_kv_heads * 64);
        id<MTLBuffer> b_i4_v = alloc_zero(static_cast<size_t>(bench_seq) * n_kv_heads * 64);
        id<MTLBuffer> b_i4_mu = alloc_zero(static_cast<size_t>(bench_seq / 16u) * n_kv_heads * 64);
        id<MTLBuffer> b_i4_musc = alloc_zero(static_cast<size_t>(bench_seq / 16u) * n_kv_heads * sizeof(uint16_t));
        LocalAttnSplitKParams i4p{bench_seq - 1u, 1u, bench_seq, 0u, 1024u, n_heads, n_kv_heads, hd, 0u, bench_splits};
        auto bench_i4 = [&]() -> double {
            auto t0 = std::chrono::steady_clock::now();
            id<MTLCommandBuffer> bcb = [g_ctx.q commandBuffer];
            id<MTLComputeCommandEncoder> benc = [bcb computeCommandEncoder];
            for (int it = 0; it < 10; ++it) {
                [benc setComputePipelineState:p_int4_splitk];
                [benc setBuffer:b_q_in offset:0 atIndex:0];
                [benc setBuffer:b_i4_k offset:0 atIndex:1];
                [benc setBuffer:b_i4_v offset:0 atIndex:2];
                [benc setBuffer:b_ks131 offset:0 atIndex:3];
                [benc setBuffer:b_vs131 offset:0 atIndex:4];
                [benc setBuffer:b_i4_mu offset:0 atIndex:5];
                [benc setBuffer:b_i4_mu offset:0 atIndex:6];
                [benc setBuffer:b_i4_musc offset:0 atIndex:7];
                [benc setBuffer:b_i4_musc offset:0 atIndex:8];
                [benc setBuffer:b_dummy offset:0 atIndex:9];
                [benc setBuffer:b_ml131 offset:0 atIndex:10];
                [benc setBuffer:b_acc131 offset:0 atIndex:11];
                [benc setBytes:&i4p length:sizeof(i4p) atIndex:12];
                [benc setBuffer:b_bt131 offset:0 atIndex:13];
                [benc dispatchThreadgroups:MTLSizeMake(n_kv_heads, bench_splits, 1)
                     threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            [benc endEncoding];
            if (!g_ctx.run_cb(bcb)) return -1.0;
            auto t1 = std::chrono::steady_clock::now();
            return std::chrono::duration<double, std::milli>(t1 - t0).count() / 10.0;
        };
        EXPECT_TRUE(bench_i4() > 0.0);
        double int4_ms = bench_i4();
        EXPECT_TRUE(int4_ms > 0.0);
        printf("  [PinForge-NoLU Metal 131K bench] PinForge-INT2=%.3f ms vs SealKV-INT4=%.3f ms (%.2fx faster)\n",
               pinforge_ms, int4_ms, int4_ms / std::max(pinforge_ms, 1e-6));
        EXPECT_TRUE(pinforge_ms < int4_ms);
    }
}

static void run_all() {
    run_test("pinforge_encode_and_q_prep_parity", test_pinforge_encode_and_q_prep_parity);
    run_test("pinforge_decode_splitk_parity", test_pinforge_decode_splitk_parity);
    run_test("pinforge_metal_niah_and_131k_speed", test_pinforge_metal_niah_and_131k_speed);
}

}
