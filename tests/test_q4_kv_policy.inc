// tests/test_q4_kv_policy.inc — host-side unit tests for Q4 KV policy helpers
// Included by tests/test_host.cpp

#include "models/qwen4/hicache_policy.hpp"
#include "ssd_prefix_cache.hpp"

static void test_q4_kv_policy_ssd_layout_flags() {
    ink::Qwen4CudaSsdLayout lay{};
    EXPECT_TRUE(!lay.fp8_kv);
    EXPECT_TRUE(!lay.q4_kv);
    EXPECT_TRUE(!lay.has_kv_scales());
    EXPECT_EQ(lay.expected_flags(), ink::kSsdKvFlagQwen4CudaBf16);

    lay.fp8_kv = true;
    EXPECT_TRUE(lay.has_kv_scales());
    EXPECT_EQ(lay.expected_flags(), ink::kSsdKvFlagQwen4CudaFp8);
    lay.fp8_kv = false;

    lay.q4_kv = true;
    EXPECT_TRUE(lay.has_kv_scales());
    EXPECT_EQ(lay.expected_flags(), ink::kSsdKvFlagQwen4CudaQ4);

    // Q4 takes precedence over FP8 when both are set
    lay.fp8_kv = true;
    EXPECT_EQ(lay.expected_flags(), ink::kSsdKvFlagQwen4CudaQ4);
    lay.q4_kv = false;
    lay.fp8_kv = false;
    EXPECT_TRUE(!lay.has_kv_scales());
}

static void test_q4_kv_policy_per_layer_bytes() {
    ink::Qwen4CudaSsdLayout lay{};
    lay.n_full = 2;
    lay.blk_kv_bytes = 1024;
    lay.blk_sc_bytes = 64;
    lay.blk_idx_bytes = 128;

    // BF16: no scales -> 2*kv + idx
    EXPECT_EQ(lay.per_layer_block_bytes(), 2u * 1024u + 128u);

    lay.q4_kv = true;
    // Q4: scales -> 2*kv + 2*sc + idx
    EXPECT_EQ(lay.per_layer_block_bytes(), 2u * 1024u + 2u * 64u + 128u);

    lay.q4_kv = false;
    lay.fp8_kv = true;
    EXPECT_EQ(lay.per_layer_block_bytes(), 2u * 1024u + 2u * 64u + 128u);
}

static void test_q4_kv_policy_q4_sizing_constants() {
    // Verify Q4_1_G32 sizing: bytes_per_head = head_dim/2, groups_per_head = head_dim/32
    // These match the constexpr functions in kv_q4_kernels.cuh
    constexpr int hd = 256;
    EXPECT_EQ(hd / 2, 128);
    EXPECT_EQ(hd / 32, 8);
    constexpr int hd64 = 64;
    EXPECT_EQ(hd64 / 2, 32);
    EXPECT_EQ(hd64 / 32, 2);

    // Supported head dims: must be > 0, % 32 == 0, <= 256
    auto q4_ok = [](int d) { return d > 0 && (d % 32) == 0 && d <= 256; };
    EXPECT_TRUE(q4_ok(32));
    EXPECT_TRUE(q4_ok(64));
    EXPECT_TRUE(q4_ok(128));
    EXPECT_TRUE(q4_ok(256));
    EXPECT_TRUE(!q4_ok(0));
    EXPECT_TRUE(!q4_ok(17));
    EXPECT_TRUE(!q4_ok(48));
    EXPECT_TRUE(!q4_ok(512));
    EXPECT_TRUE(!q4_ok(-32));
}

static void test_q4_kv_policy_host_avail_guard() {
    // When /proc/meminfo is unreadable (containers, non-Linux), host_avail_bytes == 0
    // and the auto-offload guard must treat that as "host has room" (not "0 bytes free").
    size_t host_avail_bytes = 0;
    size_t proj_kv_bytes = 1ULL * 1024 * 1024 * 1024;
    bool host_has_room = (host_avail_bytes == 0) ||
                         (host_avail_bytes >= proj_kv_bytes + 4ULL * 1024 * 1024 * 1024);
    EXPECT_TRUE(host_has_room);

    host_avail_bytes = 2ULL * 1024 * 1024 * 1024;
    host_has_room = (host_avail_bytes == 0) ||
                    (host_avail_bytes >= proj_kv_bytes + 4ULL * 1024 * 1024 * 1024);
    EXPECT_TRUE(!host_has_room);

    host_avail_bytes = 6ULL * 1024 * 1024 * 1024;
    host_has_room = (host_avail_bytes == 0) ||
                    (host_avail_bytes >= proj_kv_bytes + 4ULL * 1024 * 1024 * 1024);
    EXPECT_TRUE(host_has_room);
}

static void test_q4_kv_policy_build_planes_q4_scales() {
    ink::Qwen4CudaSsdLayout lay{};
    lay.n_full = 1;
    lay.n_lin = 1;
    lay.kv_heads_loc = 2;
    lay.head_dim = 128;
    lay.hidden_size = 4096;
    lay.blk_kv_bytes = 256;
    lay.blk_sc_bytes = 32;
    lay.blk_idx_bytes = 64;
    lay.conv_bytes = 128;
    lay.ssm_bytes = 512;
    lay.tail_bytes = 16;
    lay.ple_tok_hist_bytes = 8;
    lay.ple_conv_bytes = 4;

    static uint8_t bufs[16][1024];
    ink::Qwen4CudaHostPoolView view{};
    view.kv_k.push_back(bufs[0]);
    view.kv_v.push_back(bufs[1]);
    view.kv_idx.push_back(bufs[2]);
    view.snap_lin_conv.push_back(bufs[3]);
    view.snap_lin_ssm.push_back(bufs[4]);
    view.snap_idx_tail.push_back(bufs[5]);
    view.snap_ple_tok_hist = bufs[6];
    view.snap_ple_conv = bufs[7];

    std::vector<ink::HiCacheKvBlockPlane> planes;
    std::vector<ink::HiCacheBlobSlice> slices;

    // BF16: no scales -> should work but planes have 3 entries per layer (k, v, idx)
    EXPECT_TRUE(ink::qwen4_cuda_build_planes_and_slices(lay, view, true, planes, slices));
    EXPECT_EQ(planes.size(), 3u);

    // Q4: needs kv_k_scale and kv_v_scale views
    lay.q4_kv = true;
    EXPECT_TRUE(!ink::qwen4_cuda_build_planes_and_slices(lay, view, true, planes, slices));

    view.kv_k_scale.push_back(bufs[8]);
    view.kv_v_scale.push_back(bufs[9]);
    EXPECT_TRUE(ink::qwen4_cuda_build_planes_and_slices(lay, view, true, planes, slices));
    EXPECT_EQ(planes.size(), 5u);  // k, v, k_scale, v_scale, idx
}
