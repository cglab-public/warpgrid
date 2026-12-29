#include "models/nemochonk/prefill_plan.hpp"

static void test_nemochonk_exl3_scratch_sizing() {
    const size_t f16_16k = ink::nemochonk_exl3_moe_inter_bytes(16384, 10, 7168, true);
    const size_t f32_16k = ink::nemochonk_exl3_moe_inter_bytes(16384, 10, 7168, false);
    EXPECT_EQ(f16_16k, static_cast<size_t>(16384) * 10u * 7168u * sizeof(uint16_t));
    EXPECT_EQ(f32_16k, static_cast<size_t>(16384) * 10u * 7168u * sizeof(float));
    EXPECT_EQ(f16_16k * 2u, f32_16k);

    const size_t f16_8k = ink::nemochonk_exl3_moe_inter_bytes(8192, 10, 7168, true);
    EXPECT_EQ(f16_8k, static_cast<size_t>(8192) * 10u * 7168u * sizeof(uint16_t));

    const size_t f16_small = ink::nemochonk_exl3_moe_inter_bytes(16, 10, 7168, true);
    EXPECT_EQ(f16_small, static_cast<size_t>(16) * 10u * 7168u * sizeof(float));

    const size_t f16_tiny = ink::nemochonk_exl3_moe_inter_bytes(4, 10, 7168, true);
    EXPECT_EQ(f16_tiny, static_cast<size_t>(4) * 10u * 7168u * sizeof(float));

    EXPECT_EQ(ink::nemochonk_exl3_lin_subchunk(16384), 4096);
    EXPECT_EQ(ink::nemochonk_exl3_lin_subchunk(8192), 4096);
    EXPECT_EQ(ink::nemochonk_exl3_lin_subchunk(4096), 4096);
    EXPECT_EQ(ink::nemochonk_exl3_lin_subchunk(512), 512);
    EXPECT_EQ(ink::nemochonk_exl3_lin_subchunk(0), 1);
}

static void test_nemochonk_prefill_prune_plan() {
    auto exact = ink::nemochonk_prefill_prune_plan(0, 64, 10, 4096, 0, 4096);
    EXPECT_EQ(exact.prune_k, 0);
    EXPECT_EQ(exact.prune_limit, 0);

    auto short_p = ink::nemochonk_prefill_prune_plan(4, 64, 10, 16, 0, 16);
    EXPECT_EQ(short_p.prune_k, 0);
    EXPECT_EQ(short_p.prune_limit, 0);

    auto single_4k = ink::nemochonk_prefill_prune_plan(4, 64, 10, 4096, 0, 4096);
    EXPECT_EQ(single_4k.prune_k, 4);
    EXPECT_EQ(single_4k.prune_limit, 4032);

    auto first_8k = ink::nemochonk_prefill_prune_plan(4, 64, 10, 8192, 8192, 16384);
    EXPECT_EQ(first_8k.prune_k, 4);
    EXPECT_EQ(first_8k.prune_limit, 8192);

    auto second_8k = ink::nemochonk_prefill_prune_plan(4, 64, 10, 8192, 0, 16384);
    EXPECT_EQ(second_8k.prune_k, 4);
    EXPECT_EQ(second_8k.prune_limit, 8128);

    auto straddle = ink::nemochonk_prefill_prune_plan(5, 64, 10, 128, 20, 4096);
    EXPECT_EQ(straddle.prune_k, 5);
    EXPECT_EQ(straddle.prune_limit, 84);

    auto all_tail = ink::nemochonk_prefill_prune_plan(4, 64, 10, 32, 0, 4096);
    EXPECT_EQ(all_tail.prune_k, 0);
    EXPECT_EQ(all_tail.prune_limit, 0);

    auto noop_k = ink::nemochonk_prefill_prune_plan(10, 64, 10, 4096, 0, 4096);
    EXPECT_EQ(noop_k.prune_k, 0);
    EXPECT_EQ(noop_k.prune_limit, 0);

    EXPECT_TRUE(ink::nemochonk_rocm_effective_prefix_cache(true, 0, 10));
    EXPECT_TRUE(!ink::nemochonk_rocm_effective_prefix_cache(true, 4, 10));
    EXPECT_TRUE(ink::nemochonk_rocm_effective_prefix_cache(true, 10, 10));
    EXPECT_TRUE(!ink::nemochonk_rocm_effective_prefix_cache(false, 0, 10));
}
