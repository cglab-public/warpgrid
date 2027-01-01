#include "hy4_engram_golden.hpp"
#include "hy4_indexpool_golden.hpp"
static void test_hy4_flash_config_parsing_int4_and_fitq2() {
    const std::string int4_json = R"({
      "architectures": ["HYV4FlashForConditionalGeneration"],
      "model_type": "hy_v4_flash",
      "dfly_num_hidden_layers": 5,
      "dfly_block_size": 8,
      "dfly_target_index_layer": 37,
      "dfly_target_kv_layers": [29, 33, 37, 41, 41],
      "dfly_enable_logit_correction": true,
      "dfly_enable_confidence_head": true,
      "quantization_config": {
        "quant_method": "compressed-tensors",
        "format": "mixed-precision",
        "config_groups": {
          "linear_fp8": {
            "weights": {"num_bits": 8, "type": "float", "strategy": "block", "block_structure": [128, 128]}
          },
          "moe_int4": {
            "weights": {"num_bits": 4, "type": "int", "strategy": "group", "group_size": 128}
          }
        }
      },
      "text_config": {
        "model_type": "hy_v4_flash",
        "vocab_size": 120832,
        "hidden_size": 3072,
        "num_hidden_layers": 42,
        "num_attention_heads": 32,
        "swa_num_attention_heads": 64,
        "q_lora_rank": 1024,
        "kv_lora_rank": 512,
        "qk_nope_head_dim": 192,
        "qk_rope_head_dim": 64,
        "v_head_dim": 256,
        "enable_ihc": true,
        "hc_mult": 4,
        "hc_magnitude": 2.0,
        "hc_eps": 1e-6,
        "sliding_window": 512,
        "intermediate_size": 13824,
        "moe_intermediate_size": 1536,
        "routed_expert_hidden_size": 1536,
        "n_routed_experts": 512,
        "n_shared_experts": 1,
        "num_experts_per_tok": 16,
        "routed_scaling_factor": 3.998,
        "swiglu_limit": 10.0,
        "compressed_indexer_compress_ratio": 4,
        "compressed_indexer_group_topk": 512,
        "compressed_indexer_candidate_topk": 2048,
        "compressed_indexer_head_dim": 128,
        "compressed_indexer_num_attention_heads": 16,
        "engram_layer_ids": [2, 12, 22, 32],
        "engram_max_ngram_size": 3,
        "engram_n_embed_per_ngram": 768,
        "engram_n_head_per_ngram": 8,
        "engram_pad_id": 120002,
        "rope_parameters": {
          "sliding_attention": {"rope_theta": 10000, "mrope_interleaved": true, "mrope_section": [12, 10, 10]},
          "deepseek_sparse_attention": {"rope_theta": 10000000, "mrope_interleaved": true, "mrope_section": [12, 10, 10]}
        }
      }
    })";
    auto root = json::parse(int4_json);
    assert(ink::Hy4FlashConfig::is_hy4_flash_json(root));
    auto cfg = ink::Hy4FlashConfig::parse_json(root);
    cfg.validate();
    assert(cfg.vocab_size == 120832);
    assert(cfg.hidden_size == 3072);
    assert(cfg.num_hidden_layers == 42);
    assert(cfg.quant_method == ink::Hy4FlashQuantMethod::CompressedTensors);
    assert(cfg.ct_fp8_block_rows == 128 && cfg.ct_fp8_block_cols == 128);
    assert(cfg.ct_int4_group_size == 128);
    assert(cfg.dfly_num_hidden_layers == 5);
    assert(cfg.dfly_target_kv_layers.size() == 5);
    assert(cfg.rope_theta_sparse == 10000000.0f);
    assert(cfg.rope_theta_swa == 10000.0f);
    assert(!cfg.is_swa_layer(0) && !cfg.is_swa_layer(1) && cfg.is_swa_layer(2) && !cfg.is_swa_layer(5));
    assert(cfg.heads_for_layer(0) == 32 && cfg.heads_for_layer(2) == 64);
    assert(cfg.is_dense_layer(0) && !cfg.is_dense_layer(1));
    assert(cfg.engram_index_for_layer(1) == 0);
    assert(cfg.engram_index_for_layer(11) == 1);
    assert(cfg.engram_index_for_layer(0) == -1);
    assert(cfg.engram_total_heads() == 16 && cfg.engram_head_dim() == 96);

    auto info = ink::detect_from_config_json(root);
    assert(info.family == ink::ModelFamily::Hy4Flash);

    const std::string fitq2_json = R"({
      "architectures": ["HYV4FlashForConditionalGeneration"],
      "model_type": "hy_v4_flash",
      "quantization_config": {"quant_method": "fitq", "version": "2.0-dev", "manifest": "fitq_manifest.json"},
      "text_config": {"model_type": "hy_v4_flash", "hidden_size": 3072, "num_hidden_layers": 42}
    })";
    auto cfg_f2 = ink::Hy4FlashConfig::parse_json(json::parse(fitq2_json));
    cfg_f2.validate();
    assert(cfg_f2.quant_method == ink::Hy4FlashQuantMethod::Fitq2);
    assert(cfg_f2.fitq2_manifest_file == "fitq_manifest.json");
}

static void test_hy4_flash_ihc_pre_post_head() {
    const int T = 2, hc = 4, H = 8;
    std::vector<float> x(T * hc * H);
    for (size_t i = 0; i < x.size(); ++i) x[i] = 0.1f * static_cast<float>((static_cast<int>(i) % 7) - 3);
    std::vector<float> hc_fn(2 * hc * hc * H, 0.0f);
    for (int m = 0; m < 2 * hc; ++m) hc_fn[m * hc * H + m] = 0.25f;
    float hc_scale[2] = {0.01f, 0.01f};
    std::vector<float> hc_base(2 * hc, 0.0f);
    for (int c = 0; c < hc; ++c) hc_base[c] = -std::log(static_cast<float>(hc - 1));

    std::vector<float> y(T * H, 0.0f);
    std::vector<float> post(T * hc, 0.0f);
    ink::hy4_flash_ref::ihc_pre(x.data(), hc_fn.data(), hc_scale, hc_base.data(), y.data(), post.data(), T, hc, H);
    for (int t = 0; t < T; ++t) {
        for (int c = 0; c < hc; ++c) {
            assert(post[t * hc + c] > 0.5f && post[t * hc + c] < 1.5f);
        }
    }

    std::vector<float> residual = x;
    std::vector<float> sub_out(T * H, 0.5f);
    ink::hy4_flash_ref::ihc_post(sub_out.data(), post.data(), residual.data(), T, hc, H);
    for (int t = 0; t < T; ++t) {
        for (int c = 0; c < hc; ++c) {
            for (int d = 0; d < H; ++d) {
                const float expected = x[(t * hc + c) * H + d] + post[t * hc + c] * 0.5f;
                assert(std::abs(residual[(t * hc + c) * H + d] - expected) < 1e-5f);
            }
        }
    }

    std::vector<float> head_fn(hc * hc * H, 0.0f);
    std::vector<float> head_base(hc, -std::log(3.0f));
    std::vector<float> merged(T * H, 0.0f);
    ink::hy4_flash_ref::ihc_head(residual.data(), head_fn.data(), 0.01f, head_base.data(), merged.data(), T, hc, H);
    for (int t = 0; t < T; ++t) {
        for (int d = 0; d < H; ++d) {
            float avg = 0.0f;
            for (int c = 0; c < hc; ++c) avg += (0.25f + 1e-6f) * residual[(t * hc + c) * H + d];
            assert(std::abs(merged[t * H + d] - avg) < 1e-4f);
        }
    }
}

static void test_hy4_flash_indexpool_gated_pooling() {
    const int R = 4, D = 8;
    std::vector<float> vg(R * 2 * D, 0.0f);
    std::vector<float> ape(R * D, 0.0f);
    std::vector<float> norm_w(D, 1.0f);
    for (int r = 0; r < R; ++r) {
        for (int d = 0; d < D; ++d) {
            vg[r * 2 * D + d] = static_cast<float>(r + 1);
            vg[r * 2 * D + D + d] = (r == 2) ? 20.0f : 0.0f;
        }
    }
    std::vector<float> out(D, 0.0f);
    ink::hy4_flash_ref::indexpool_gated_pool(vg.data(), ape.data(), norm_w.data(), out.data(), R, D, 1e-5f);
    for (int d = 0; d < D; ++d) {
        assert(std::abs(out[d] - 1.0f) < 1e-4f);
    }
}

/** Runs the IndexPool references on the inputs of the upstream golden run and compares keys, query and selection. */
static void test_hy4_flash_indexpool_matches_upstream() {
    namespace g = hy4_indexpool_golden;
    const auto random = [](uint64_t seed, int n) {
        std::vector<float> v(static_cast<size_t>(n));
        for (auto& x : v) {
            seed = seed * 48271u % 2147483647u;
            x = static_cast<float>((static_cast<int>(seed % 2001u) - 1000) / 1000.0);
        }
        return v;
    };
    const auto matmul = [](const std::vector<float>& w, const float* x, int rows, int cols) {
        std::vector<float> y(static_cast<size_t>(rows));
        for (int r = 0; r < rows; ++r) {
            double acc = 0.0;
            for (int c = 0; c < cols; ++c) acc += static_cast<double>(w[static_cast<size_t>(r * cols + c)]) * x[c];
            y[static_cast<size_t>(r)] = static_cast<float>(acc);
        }
        return y;
    };
    const auto all_close = [](const float* got, const float* want, int n) {
        for (int i = 0; i < n; ++i) {
            if (!(std::fabs(got[i] - want[i]) < 2e-3f)) return false;
        }
        return true;
    };
    constexpr int D = g::kDim;
    constexpr int R = g::kRatio;
    const auto wq = random(1, g::kHeads * D * g::kWidth);
    const auto wk = random(2, D * g::kWidth);
    const auto k_norm = random(3, D);
    auto head_w = random(4, g::kHeads * g::kWidth);
    const auto value_w = random(5, D * D);
    auto gate_w = random(6, D * D);
    const auto ape = random(7, R * D);
    const auto pool_norm = random(8, D);
    auto hidden = random(9, g::kTokens * g::kWidth);
    const auto q_lora = random(10, g::kTokens * g::kWidth);
    for (auto& x : head_w) x = std::fabs(x);
    for (auto& x : hidden) x = std::fabs(x);
    for (auto& x : gate_w) x *= 0.1f;

    std::vector<float> val_gate(static_cast<size_t>(g::kTokens * 2 * D));
    for (int t = 0; t < g::kTokens; ++t) {
        auto k = matmul(wk, &hidden[static_cast<size_t>(t * g::kWidth)], D, g::kWidth);
        double sq = 0.0;
        for (const float x : k) sq += static_cast<double>(x) * x;
        for (int d = 0; d < D; ++d) k[static_cast<size_t>(d)] *= static_cast<float>(k_norm[static_cast<size_t>(d)] / std::sqrt(sq / D + g::kEps));
        const auto v = matmul(value_w, k.data(), D, D);
        const auto z = matmul(gate_w, k.data(), D, D);
        std::copy(v.begin(), v.end(), val_gate.begin() + t * 2 * D);
        std::copy(z.begin(), z.end(), val_gate.begin() + t * 2 * D + D);
    }
    for (const bool shifted : {false, true}) {
        const auto rope_pos = [shifted](int t) { return (shifted && t >= 21) ? t + 3001 : t; };
        const auto& want_idx = shifted ? g::kShiftedIndices : g::kTextIndices;
        const float* want_keys = shifted ? g::kShiftedKeys : g::kTextKeys;
        const float* want_query = shifted ? g::kShiftedQuery : g::kTextQuery;
        std::vector<float> keys(static_cast<size_t>(g::kTokens / R * D));
        for (int n = 0; n < g::kTokens / R; ++n) {
            float* key = &keys[static_cast<size_t>(n * D)];
            ink::hy4_flash_ref::indexpool_gated_pool(
                &val_gate[static_cast<size_t>(n * R * 2 * D)], ape.data(), pool_norm.data(), key, R, D, g::kEps);
            ink::hy4_flash_ref::indexpool_rope(key, D, g::kRopeDim, rope_pos(n * R), g::kTheta);
        }
        for (int i = 0; i < 3; ++i) EXPECT_TRUE(all_close(&keys[static_cast<size_t>(g::kGroups[i] * D)], want_keys + i * D, D));
        for (int t = 0; t < g::kTokens; ++t) {
            auto q = matmul(wq, &q_lora[static_cast<size_t>(t * g::kWidth)], g::kHeads * D, g::kWidth);
            for (int h = 0; h < g::kHeads; ++h) {
                ink::hy4_flash_ref::indexpool_rope(&q[static_cast<size_t>(h * D)], D, g::kRopeDim, rope_pos(t), g::kTheta);
            }
            if (t == g::kTokens - 1) EXPECT_TRUE(all_close(q.data(), want_query, D));
            const auto w = matmul(head_w, &hidden[static_cast<size_t>(t * g::kWidth)], g::kHeads, g::kWidth);
            const auto scores = ink::hy4_flash_ref::indexpool_scores(q.data(), w.data(), keys.data(), t / R, g::kHeads, D);
            auto got = ink::hy4_flash_ref::indexpool_select(scores, t, R, g::kBudget);
            const auto end = std::find(got.begin(), got.end(), -1);
            std::sort(got.begin(), end);
            EXPECT_TRUE(std::equal(got.begin(), got.end(), want_idx[t]));
        }
    }
}

static void test_hy4_flash_latent_moe_routing_and_clamped_swiglu() {
    const int T = 1, E = 8, K = 2;
    std::vector<float> logits = {-1.0f, 2.0f, 0.5f, -0.5f, 1.5f, 0.0f, -2.0f, 0.2f};
    std::vector<float> bias = {0.0f, 0.0f, 0.0f, 0.0f, 0.5f, 0.0f, 0.0f, 0.0f};
    std::vector<int32_t> ids(K);
    std::vector<float> wts(K);
    ink::hy4_flash_ref::latent_moe_route(logits.data(), bias.data(), ids.data(), wts.data(), T, E, K, 3.998f, true);
    assert(ids[0] == 4 || ids[0] == 1);
    assert((ids[0] == 4 && ids[1] == 1) || (ids[0] == 1 && ids[1] == 4));
    assert(std::abs((wts[0] + wts[1]) - 3.998f) < 1e-4f);

    const float clamped = ink::hy4_flash_ref::clamped_swiglu(25.0f, 25.0f, 10.0f);
    const float expected = (10.0f / (1.0f + std::exp(-10.0f))) * 10.0f;
    assert(std::abs(clamped - expected) < 1e-4f);
    const float neg_clamped = ink::hy4_flash_ref::clamped_swiglu(2.0f, -25.0f, 10.0f);
    const float neg_expected = (2.0f / (1.0f + std::exp(-2.0f))) * (-10.0f);
    assert(std::abs(neg_clamped - neg_expected) < 1e-4f);
}

static void test_hy4_flash_engram_hash_and_tp_partition() {
    auto mults = ink::hy4_flash_ref::compute_engram_multipliers(0, 2, 3, 92620);
    assert(mults.size() == 3);
    assert(mults[0] == 81853575799317LL);
    assert(mults[1] == 39690085502883LL);
    assert(mults[2] == 24229915018165LL);

    const std::vector<int32_t> token_map = {10, 20, 30, 40, 50};
    const std::vector<int32_t> input_ids = {1, 2, 4, 3};
    const std::vector<int64_t> primes = {97, 101, 103, 107};
    const std::vector<int64_t> offsets = {0, 97, 198, 301};
    std::vector<int32_t> buckets(4 * 4, 0);
    ink::hy4_flash_ref::compute_engram_hashes_seq(
        input_ids.data(), 4, token_map.data(), 5, 50, 4,
        mults.data(), primes.data(), offsets.data(), 3, 2, buckets.data());
    for (int c = 0; c < 4; ++c) {
        assert(buckets[0 * 4 + c] >= offsets[c] && buckets[0 * 4 + c] < offsets[c] + primes[c]);
        assert(buckets[2 * 4 + c] == -1);
        assert(buckets[3 * 4 + c] >= offsets[c] && buckets[3 * 4 + c] < offsets[c] + primes[c]);
    }

    auto r0 = ink::hy4_flash_ref::engram_head_range(primes, 2, 0);
    auto r1 = ink::hy4_flash_ref::engram_head_range(primes, 2, 1);
    assert(r0.first == 0 && r0.second == 2);
    assert(r1.first == 2 && r1.second == 4);
}

/** Checks that the multiplier bound comes from the highest compressed id and not from the length of the token map. */
static void test_hy4_flash_engram_multipliers_use_compressed_vocab() {
    std::vector<int32_t> checkpoint_map(120818);
    for (size_t i = 0; i < checkpoint_map.size(); ++i) checkpoint_map[i] = static_cast<int32_t>(i % 92620u);
    const std::vector<std::pair<int, std::vector<int64_t>>> upstream = {
        {2, {81853575799317LL, 39690085502883LL, 24229915018165LL}},
        {12, {19457948045719LL, 44729556510419LL, 84779352922315LL}},
        {22, {72974230057307LL, 21530602121221LL, 55998057243097LL}},
        {32, {29128509562787LL, 16745155128523LL, 22474588302733LL}},
    };
    for (const auto& [layer, want] : upstream) {
        EXPECT_TRUE(ink::hy4_flash_ref::engram_multipliers_for_map(0, layer, 3, checkpoint_map, 120832) == want);
    }
    EXPECT_TRUE(
        ink::hy4_flash_ref::engram_multipliers_for_map(0, 2, 3, {}, 120832) ==
        ink::hy4_flash_ref::compute_engram_multipliers(0, 2, 3, 120832));
}

/** Compares Engram buckets with the upstream layer on a token map that is longer than its highest id. */
static void test_hy4_flash_engram_buckets_match_upstream() {
    std::vector<int32_t> token_map(40);
    for (int i = 0; i < 40; ++i) token_map[static_cast<size_t>(i)] = (i * 7) % 23;
    const std::vector<int32_t> ids = {1, 2, 39, 3, 4, 17, 30, 30, 0, 38};
    const std::vector<int64_t> primes = {97, 101, 103, 107};
    const std::vector<int64_t> offsets = {0, 97, 198, 301};
    const std::vector<int32_t> want = {
        68, 197, 269, 367,
        43, 146, 237, 334,
        25, 168, 299, 312,
        31, 140, 271, 396,
        -1, -1, -1, -1,
        21, 108, 282, 357,
        49, 122, 228, 306,
        1, 178, 254, 339,
        36, 125, 273, 325,
        0, 193, 223, 375};
    const auto mults = ink::hy4_flash_ref::engram_multipliers_for_map(0, 2, 3, token_map, 48);
    std::vector<int32_t> got(want.size(), 0);
    ink::hy4_flash_ref::compute_engram_hashes_seq(
        ids.data(), static_cast<int>(ids.size()), token_map.data(), 40, token_map[4], 4,
        mults.data(), primes.data(), offsets.data(), 3, 2, got.data());
    EXPECT_TRUE(got == want);
}

/** Checks that ids past the end of the token map hash like padding, as upstream does, and that bad maps are refused. */
static void test_hy4_flash_engram_token_map_is_completed_and_validated() {
    std::vector<int32_t> token_map(40);
    for (int i = 0; i < 40; ++i) token_map[static_cast<size_t>(i)] = (i * 7) % 23;
    const int32_t pad = ink::hy4_flash_ref::complete_engram_token_map(token_map, 4, 48);
    EXPECT_EQ(pad, 5);
    EXPECT_EQ(token_map.size(), 48u);
    const std::vector<int32_t> ids = {1, 2, 43, 3, 47, 17};
    const std::vector<int64_t> primes = {97, 101, 103, 107};
    const std::vector<int64_t> offsets = {0, 97, 198, 301};
    const std::vector<int32_t> want = {
        68, 197, 269, 367,
        43, 146, 237, 334,
        48, 126, 221, 347,
        4, 98, 292, 347,
        56, 101, 278, 348,
        21, 108, 282, 357};
    const auto mults = ink::hy4_flash_ref::engram_multipliers_for_map(0, 2, 3, token_map, 48);
    std::vector<int32_t> got(want.size(), 0);
    ink::hy4_flash_ref::compute_engram_hashes_seq(
        ids.data(), static_cast<int>(ids.size()), token_map.data(), 48, pad, 4,
        mults.data(), primes.data(), offsets.data(), 3, 2, got.data());
    EXPECT_TRUE(got == want);

    const auto refused = [](std::vector<int32_t> map, int pad_id, int vocab) {
        try {
            ink::hy4_flash_ref::complete_engram_token_map(map, pad_id, vocab);
        } catch (const std::runtime_error&) {
            return true;
        }
        return false;
    };
    EXPECT_TRUE(refused({}, 0, 8));
    EXPECT_TRUE(refused({0, 1, 2}, 0, 2));
    EXPECT_TRUE(refused({0, 1, 2}, 3, 8));
    EXPECT_TRUE(refused({0, 1, 2}, -1, 8));
    EXPECT_TRUE(refused({-1, -1}, 0, 8));
    EXPECT_TRUE(refused({0, std::numeric_limits<int32_t>::max()}, 0, 8));
    EXPECT_TRUE(!refused({0, 7}, 1, 8));
}

static void test_hy4_flash_compressed_tensors_dequant() {
    const int N = 2, K = 128;
    std::vector<uint32_t> packed(N * (K / 8), 0u);
    for (int r = 0; r < N; ++r) {
        for (int w = 0; w < K / 8; ++w) {
            uint32_t word = 0u;
            for (int i = 0; i < 8; ++i) {
                const uint32_t u4 = static_cast<uint32_t>((r + i) & 0xF);
                word |= (u4 << (4 * i));
            }
            packed[r * (K / 8) + w] = word;
        }
    }
    std::vector<float> scales = {0.25f, 0.5f};
    std::vector<float> deq(N * K, 0.0f);
    ink::hy4_flash_ref::dequant_ct_int4_group(packed.data(), scales.data(), deq.data(), N, K, 128);
    for (int r = 0; r < N; ++r) {
        for (int c = 0; c < K; ++c) {
            const int q = ((r + (c % 8)) & 0xF) - 8;
            assert(std::abs(deq[r * K + c] - static_cast<float>(q) * scales[r]) < 1e-6f);
        }
    }

    const uint8_t fp8_one = 0x38u;
    const uint8_t fp8_neg_two = 0xC0u;
    assert(std::abs(ink::hy4_flash_ref::fp8_e4m3fn_to_f32(fp8_one) - 1.0f) < 1e-6f);
    assert(std::abs(ink::hy4_flash_ref::fp8_e4m3fn_to_f32(fp8_neg_two) - (-2.0f)) < 1e-6f);
    std::vector<uint8_t> w_fp8(2 * 128, fp8_one);
    w_fp8[128] = fp8_neg_two;
    std::vector<float> fp8_scales = {0.5f};
    std::vector<float> fp8_out(2 * 128, 0.0f);
    ink::hy4_flash_ref::dequant_fp8_block128(w_fp8.data(), fp8_scales.data(), fp8_out.data(), 2, 128, 128, 128);
    assert(std::abs(fp8_out[0] - 0.5f) < 1e-6f);
    assert(std::abs(fp8_out[128] - (-1.0f)) < 1e-6f);

    auto desc = ink::ct_int4::CtInt4TensorDesc::from_shapes({2, 16}, {2, 1}, 128);
    assert(desc.rows == 2 && desc.cols == 128 && desc.packed_bytes() == 128u && desc.scale_bf16_bytes() == 4u);
    auto bank = ink::ct_int4::CtInt4ExpertBankDesc::from_shapes({512, 3072, 192}, {512, 3072, 12}, 128);
    assert(bank.num_experts == 512 && bank.per_expert.cols == 1536);

    std::vector<float> orig(2 * 128);
    for (size_t i = 0; i < orig.size(); ++i) orig[i] = static_cast<float>((static_cast<int>(i) % 15) - 7) * 0.125f;
    std::vector<uint32_t> rt_packed;
    std::vector<float> rt_scales;
    ink::ct_int4::pack_matrix_symmetric_int4(orig.data(), 2, 128, 128, rt_packed, rt_scales);
    std::vector<float> rt_deq(2 * 128, 0.0f);
    ink::ct_int4::dequant_matrix_f32(rt_packed.data(), rt_scales.data(), rt_deq.data(), 2, 128, 128);
    for (size_t i = 0; i < orig.size(); ++i) {
        assert(std::abs(rt_deq[i] - orig[i]) < 1e-5f);
    }

    bool threw = false;
    try {
        (void)ink::ct_int4::CtInt4TensorDesc::from_shapes({2, 15}, {2, 1}, 128);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    assert(threw);
}

static void test_hy4_flash_swa_ring_capacity_and_memory_budget() {
    ink::Hy4FlashConfig cfg;
    cfg.num_hidden_layers = 42;
    cfg.sliding_window = 512;
    cfg.sliding_window_size = 512;
    cfg.kv_lora_rank = 512;
    cfg.qk_rope_head_dim = 64;
    cfg.compressed_indexer_compress_ratio = 4;
    cfg.compressed_indexer_head_dim = 128;

    const int max_seq = 262144;
    const int max_chunk = 1024;
    const int max_slots = 4;

    int n_swa = 0;
    int n_full = 0;
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        const int cap = cfg.kv_cache_capacity(l, max_seq, max_chunk);
        if (cfg.is_swa_layer(l)) {
            ++n_swa;
            assert(cap == 512 + 1024);
        } else {
            ++n_full;
            assert(cap == max_seq);
        }
    }
    assert(n_swa == 30 && n_full == 12);

    assert(cfg.kv_cache_capacity(2, 1024, 1024) == 1024);
    assert(cfg.kv_cache_capacity(2, 262144, 512) == 512 + 1024);

    const int idx_tok_cap = cfg.idx_token_k_capacity(max_seq, max_chunk);
    assert(idx_tok_cap > max_chunk);
    assert((idx_tok_cap % cfg.compressed_indexer_compress_ratio) == 0);
    assert(idx_tok_cap < max_seq);
    assert(cfg.idx_token_k_capacity(512, 1024) == 512);

    const size_t kv_stride = static_cast<size_t>(cfg.kv_lora_rank + cfg.qk_rope_head_dim);
    const size_t unopt_per_slot =
        static_cast<size_t>(cfg.num_hidden_layers) * static_cast<size_t>(max_seq) * kv_stride * 2u +
        static_cast<size_t>(n_full) * static_cast<size_t>(max_seq) * static_cast<size_t>(cfg.compressed_indexer_head_dim) * 2u +
        static_cast<size_t>(n_full) * static_cast<size_t>(max_seq / cfg.compressed_indexer_compress_ratio) *
            static_cast<size_t>(cfg.compressed_indexer_head_dim) * 2u;

    const size_t ring_bf16_per_slot = cfg.kv_cache_bytes_per_slot(max_seq, max_chunk, false);
    const size_t ring_fp8_per_slot = cfg.kv_cache_bytes_per_slot(max_seq, max_chunk, true);
    const double unopt_4_gib = static_cast<double>(unopt_per_slot * max_slots) / (1024.0 * 1024.0 * 1024.0);
    const double bf16_4_gib = static_cast<double>(ring_bf16_per_slot * max_slots) / (1024.0 * 1024.0 * 1024.0);
    const double fp8_4_gib = static_cast<double>(ring_fp8_per_slot * max_slots) / (1024.0 * 1024.0 * 1024.0);

    assert(unopt_4_gib > 50.0);
    assert(unopt_4_gib / bf16_4_gib > 3.1);
    assert(fp8_4_gib < 8.0);

    cfg.sliding_window = 4096;
    cfg.sliding_window_size = 4096;
    assert(cfg.kv_cache_capacity(2, max_seq, max_chunk) == 5120);
    const double bf16_4k_4_gib =
        static_cast<double>(cfg.kv_cache_bytes_per_slot(max_seq, max_chunk, false) * max_slots) /
        (1024.0 * 1024.0 * 1024.0);
    const double fp8_4k_4_gib =
        static_cast<double>(cfg.kv_cache_bytes_per_slot(max_seq, max_chunk, true) * max_slots) /
        (1024.0 * 1024.0 * 1024.0);
    assert(unopt_4_gib / bf16_4k_4_gib > 3.1);
    assert(fp8_4k_4_gib < 8.5);
}

static void test_hy4_flash_swa_ring_indexing_and_rollback_parity() {
    const int sw = 4096;
    const int max_chunk = 1024;
    const int kv_cap = sw + max_chunk;
    const int total_pos = 12000;
    const int kv_rank = 16;
    const int rope_dim = 4;
    const int kv_stride = kv_rank + rope_dim;
    const float scale = 1.0f / std::sqrt(static_cast<float>(kv_stride));
    const float sink = 0.25f;

    auto make_kv_row = [&](int pos, int tag, std::vector<float>& dst) {
        dst.resize(static_cast<size_t>(kv_stride));
        for (int d = 0; d < kv_stride; ++d) {
            const float x = static_cast<float>(((pos * 31 + d * 17 + tag * 97) % 101) - 50) * 0.02f;
            dst[static_cast<size_t>(d)] = x;
        }
    };
    auto make_q = [&](int pos, std::vector<float>& dst) {
        dst.resize(static_cast<size_t>(kv_stride));
        for (int d = 0; d < kv_stride; ++d) {
            dst[static_cast<size_t>(d)] = static_cast<float>(((pos * 13 + d * 29) % 73) - 36) * 0.03f;
        }
    };

    std::vector<float> linear_kv(static_cast<size_t>(total_pos + 64) * kv_stride, 0.0f);
    std::vector<float> ring_kv(static_cast<size_t>(kv_cap) * kv_stride, 0.0f);

    auto write_range = [&](int start_p, int len, int tag) {
        std::vector<float> row;
        for (int i = 0; i < len; ++i) {
            const int p = start_p + i;
            make_kv_row(p, tag, row);
            std::copy(row.begin(), row.end(), linear_kv.begin() + static_cast<size_t>(p) * kv_stride);
            const int slot = ink::hy4_flash_ref::swa_ring_index(p, kv_cap);
            std::copy(row.begin(), row.end(), ring_kv.begin() + static_cast<size_t>(slot) * kv_stride);
        }
    };

    auto verify_pos = [&](int cur_pos) {
        std::vector<float> q;
        make_q(cur_pos, q);
        std::vector<float> out_lin(static_cast<size_t>(kv_rank), 0.0f);
        std::vector<float> out_ring(static_cast<size_t>(kv_rank), 0.0f);
        ink::hy4_flash_ref::swa_mla_attention_ref(
            q.data(), linear_kv.data(), 0, cur_pos, sw, kv_rank, rope_dim, scale, sink, out_lin.data());
        ink::hy4_flash_ref::swa_mla_attention_ref(
            q.data(), ring_kv.data(), kv_cap, cur_pos, sw, kv_rank, rope_dim, scale, sink, out_ring.data());
        for (int d = 0; d < kv_rank; ++d) {
            assert(std::abs(out_lin[static_cast<size_t>(d)] - out_ring[static_cast<size_t>(d)]) < 1e-6f);
        }
    };

    auto verify_prefill_window = [&](int start_pos, int T) {
        const int win_start = (start_pos + 1 > sw) ? (start_pos + 1 - sw) : 0;
        const int win_len = (start_pos + T) - win_start;
        assert(win_len <= kv_cap);
        std::vector<float> gathered(static_cast<size_t>(win_len) * kv_stride, 0.0f);
        ink::hy4_flash_ref::swa_ring_gather_window(
            ring_kv.data(), kv_cap, win_start, win_len, kv_stride, gathered.data());
        for (int t = 0; t < T; t += std::max(1, T / 7)) {
            const int cur_pos = start_pos + t;
            std::vector<float> q;
            make_q(cur_pos, q);
            std::vector<float> out_lin(static_cast<size_t>(kv_rank), 0.0f);
            std::vector<float> out_gath(static_cast<size_t>(kv_rank), 0.0f);
            ink::hy4_flash_ref::swa_mla_attention_ref(
                q.data(), linear_kv.data(), 0, cur_pos, sw, kv_rank, rope_dim, scale, sink, out_lin.data());
            ink::hy4_flash_ref::swa_mla_attention_window_ref(
                q.data(), gathered.data(), win_start, win_len, cur_pos, sw, kv_rank, rope_dim, scale, sink, out_gath.data());
            for (int d = 0; d < kv_rank; ++d) {
                assert(std::abs(out_lin[static_cast<size_t>(d)] - out_gath[static_cast<size_t>(d)]) < 1e-6f);
            }
        }
    };

    int pos = 0;
    const int chunks[] = {512, 1024, 1024, 1024, 700, 1024, 1024, 1024, 1024, 1024, 1024, 1024, 548};
    for (int len : chunks) {
        write_range(pos, len, 0);
        verify_prefill_window(pos, len);
        verify_pos(pos);
        verify_pos(pos + len - 1);
        pos += len;
    }
    assert(pos == total_pos);

    const int anchor = pos;
    write_range(anchor, 8, 1);
    const int accepted = 2;
    const int committed = anchor + accepted + 1;
    write_range(committed, 1, 2);
    verify_pos(committed);

    write_range(committed + 1, 8, 3);
    const int committed2 = committed + 1 + 1;
    write_range(committed2, 1, 4);
    verify_pos(committed2);
}

static void test_hy4_flash_fp8_kv_quant_and_attention_parity() {
    const int kv_rank = 512;
    const int rope_dim = 64;
    const int kv_stride = kv_rank + rope_dim;
    const int seq_len = 256;
    const float scale = 1.0f / std::sqrt(static_cast<float>(kv_stride));
    const float sink = -0.1f;

    std::vector<float> kv_f32(static_cast<size_t>(seq_len) * kv_stride, 0.0f);
    std::vector<uint8_t> kv_fp8(static_cast<size_t>(seq_len) * kv_stride, 0u);
    std::vector<float> kv_scales(static_cast<size_t>(seq_len) * 2u, 0.0f);
    std::vector<float> kv_deq(static_cast<size_t>(seq_len) * kv_stride, 0.0f);

    for (int p = 0; p < seq_len; ++p) {
        float* row = kv_f32.data() + static_cast<size_t>(p) * kv_stride;
        for (int d = 0; d < kv_rank; ++d) {
            row[d] = (p == 0) ? 0.0f : std::sin(static_cast<float>(p * 7 + d * 3) * 0.13f) * 2.5f;
        }
        for (int d = 0; d < rope_dim; ++d) {
            row[kv_rank + d] = (p == 0) ? 0.0f : std::cos(static_cast<float>(p * 11 + d * 5) * 0.17f) * 18.0f;
        }
        uint8_t* dst_fp8 = kv_fp8.data() + static_cast<size_t>(p) * kv_stride;
        float* dst_sc = kv_scales.data() + static_cast<size_t>(p) * 2u;
        ink::hy4_flash_ref::fp8_e4m3_quantize_token(row, kv_rank, dst_fp8, dst_sc[0]);
        ink::hy4_flash_ref::fp8_e4m3_quantize_token(row + kv_rank, rope_dim, dst_fp8 + kv_rank, dst_sc[1]);
        float* deq_row = kv_deq.data() + static_cast<size_t>(p) * kv_stride;
        ink::hy4_flash_ref::fp8_e4m3_dequantize_token(dst_fp8, dst_sc[0], kv_rank, deq_row);
        ink::hy4_flash_ref::fp8_e4m3_dequantize_token(dst_fp8 + kv_rank, dst_sc[1], rope_dim, deq_row + kv_rank);
    }

    for (int d = 0; d < kv_stride; ++d) {
        assert(kv_deq[static_cast<size_t>(d)] == 0.0f);
    }

    std::vector<float> q(static_cast<size_t>(kv_stride));
    for (int d = 0; d < kv_stride; ++d) {
        q[static_cast<size_t>(d)] = std::sin(static_cast<float>(d * 19 + 5) * 0.07f) * 0.8f;
    }
    std::vector<float> out_ref(static_cast<size_t>(kv_rank), 0.0f);
    std::vector<float> out_fp8(static_cast<size_t>(kv_rank), 0.0f);
    ink::hy4_flash_ref::swa_mla_attention_ref(
        q.data(), kv_f32.data(), 0, seq_len - 1, 0, kv_rank, rope_dim, scale, sink, out_ref.data());
    ink::hy4_flash_ref::swa_mla_attention_ref(
        q.data(), kv_deq.data(), 0, seq_len - 1, 0, kv_rank, rope_dim, scale, sink, out_fp8.data());

    double dot = 0.0;
    double na = 0.0;
    double nb = 0.0;
    float max_err = 0.0f;
    for (int d = 0; d < kv_rank; ++d) {
        const float a = out_ref[static_cast<size_t>(d)];
        const float b = out_fp8[static_cast<size_t>(d)];
        dot += static_cast<double>(a) * static_cast<double>(b);
        na += static_cast<double>(a) * static_cast<double>(a);
        nb += static_cast<double>(b) * static_cast<double>(b);
        max_err = std::max(max_err, std::abs(a - b));
    }
    const double cos_sim = dot / (std::sqrt(na * nb) + 1e-12);
    assert(cos_sim > 0.999);
    assert(max_err < 0.05f);
}

/** Runs the host Engram gate on the golden inputs and returns the updated residual streams. */
static std::vector<float> hy4_flash_run_golden_engram_gate() {
    namespace g = hy4_engram_golden;
    std::vector<float> res(std::begin(g::kResidual), std::end(g::kResidual));
    ink::hy4_flash_ref::engram_gate_add_ref(
        g::kProj, g::kProjBias, g::kKeyNorm, g::kQueryNorm, g::kPreGamma, g::kStreamScales,
        g::kT, g::kHc, g::kH, ink::kHy4EngramNormEps, res.data());
    return res;
}

static void test_hy4_flash_engram_gate_matches_upstream() {
    namespace g = hy4_engram_golden;
    const std::vector<float> res = hy4_flash_run_golden_engram_gate();
    assert(res.size() == std::size(g::kExpected));
    float max_err = 0.0f;
    for (size_t i = 0; i < res.size(); ++i) max_err = std::max(max_err, std::abs(res[i] - g::kExpected[i]));
    assert(max_err < 2e-5f);
}

static void test_hy4_flash_engram_gate_value_signed_root() {
    using ink::hy4_flash_ref::engram_gate_value;
    assert(engram_gate_value(0.0f) == 0.5f);
    assert(std::abs(engram_gate_value(4.0f) - 0.880797f) < 1e-5f);
    assert(std::abs(engram_gate_value(-4.0f) - 0.119203f) < 1e-5f);
    assert(std::abs(engram_gate_value(1e-9f) - 0.50025f) < 1e-5f);
    assert(std::abs(engram_gate_value(-1e-9f) - 0.49975f) < 1e-5f);
    assert(std::isnan(engram_gate_value(std::numeric_limits<float>::quiet_NaN())));
}

static void test_hy4_flash_engram_norm_epsilon() {
    constexpr int H = 16;
    const std::vector<float> ones(H, 1.0f);
    const std::vector<float> zeros(2 * H, 0.0f);
    std::vector<float> proj(2 * H, 0.0f);
    std::fill(proj.begin() + H, proj.end(), 1e-4f);
    std::vector<float> res(H, 0.0f);
    ink::hy4_flash_ref::engram_gate_add_ref(
        proj.data(), zeros.data(), ones.data(), ones.data(), ones.data(), zeros.data(),
        1, 1, H, ink::kHy4EngramNormEps, res.data());
    for (const float v : res) assert(std::abs(v - 0.5f * 0.278197f) < 1e-5f);
}

static void test_hy4_flash_engram_zero_scale_keeps_gated_signal() {
    namespace g = hy4_engram_golden;
    const std::vector<float> zero(std::size(g::kStreamScales), 0.0f);
    std::vector<float> res(std::begin(g::kResidual), std::end(g::kResidual));
    ink::hy4_flash_ref::engram_gate_add_ref(
        g::kProj, g::kProjBias, g::kKeyNorm, g::kQueryNorm, g::kPreGamma, zero.data(),
        g::kT, g::kHc, g::kH, ink::kHy4EngramNormEps, res.data());
    float max_delta = 0.0f;
    for (size_t i = 0; i < res.size(); ++i) max_delta = std::max(max_delta, std::abs(res[i] - g::kResidual[i]));
    assert(max_delta > 0.1f);
}

static void test_hy4_flash_engram_fp8_onload_edge_cases() {
    namespace ref = ink::hy4_flash_ref;
    constexpr int D = 96;

    for (uint32_t b = 0u; b <= 0xFFFFu; ++b) {
        const float f = ref::bf16_bits_to_f32(static_cast<uint16_t>(b));
        if (!std::isfinite(f)) continue;
        const uint8_t fast_code = ref::f32_to_fp8_e4m3fn_fast(f);
        assert((fast_code & 0x7Fu) != 0x7Fu);
        const float fast_dec = ref::fp8_e4m3fn_to_f32(fast_code);
        const uint8_t ref_code = ref::f32_to_fp8_e4m3fn(f);
        const float ref_dec = ref::fp8_e4m3fn_to_f32(ref_code);
        const float clamped = std::max(-448.0f, std::min(448.0f, f));
        assert(std::fabs(std::fabs(clamped - fast_dec) - std::fabs(clamped - ref_dec)) <= 1e-6f);
    }

    assert(ref::f32_to_fp8_e4m3fn_fast(1.0625f) == 0x38u);
    assert(ref::f32_to_fp8_e4m3fn_fast(1.1875f) == 0x3Au);

    std::vector<uint16_t> rows(5u * D, 0u);
    for (int d = 0; d < D; ++d) {
        rows[1u * D + d] = ref::f32_to_bf16_bits((d % 2 == 0 ? 1.0f : -1.0f) * 1e-6f * static_cast<float>(d + 1));
        rows[2u * D + d] = ref::f32_to_bf16_bits((d % 2 == 0 ? 1.0f : -1.0f) * 1e-15f * static_cast<float>(d + 1));
        rows[3u * D + d] = ref::f32_to_bf16_bits((d % 2 == 0 ? 1.0f : -1.0f) * 1e2f * static_cast<float>(d + 1) / static_cast<float>(D));
        rows[4u * D + d] = ref::f32_to_bf16_bits(static_cast<float>(d - 48) * 0.05f);
    }
    rows[4u * D + 0] = 0x7FC0u;
    rows[4u * D + 1] = 0x7F80u;
    rows[4u * D + 2] = 0xFF80u;

    std::vector<uint8_t> codes(5u * D, 0xFFu);
    std::vector<uint16_t> scales(5u, 0xFFFFu);
    ref::engram_quantize_bf16_rows_to_fp8(rows.data(), 5u, D, codes.data(), scales.data());

    assert(scales[0] == 0u);
    std::vector<float> deq(D, 1.0f);
    ref::engram_dequantize_fp8_row(codes.data(), scales[0], D, deq.data());
    for (int d = 0; d < D; ++d) {
        assert(codes[d] == 0u);
        assert(deq[d] == 0.0f);
    }

    for (size_t r = 1u; r < 5u; ++r) {
        assert(scales[r] != 0u);
        const float sc = ref::bf16_bits_to_f32(scales[r]);
        assert(std::isfinite(sc) && sc > 0.0f);
        ref::engram_dequantize_fp8_row(codes.data() + r * D, scales[r], D, deq.data());
        for (int d = 0; d < D; ++d) {
            assert(std::isfinite(deq[d]));
        }
    }
    assert(codes[4u * D + 0] == 0u);
    assert(codes[4u * D + 1] == 0u);
    assert(codes[4u * D + 2] == 0u);

    ref::engram_dequantize_fp8_row(codes.data() + 3u * D, scales[3], D, deq.data());
    const float peak_src = ref::bf16_bits_to_f32(rows[3u * D + (D - 1)]);
    assert(std::fabs(deq[D - 1] - peak_src) / std::fabs(peak_src) < 0.02f);
}

static void test_hy4_flash_engram_fp8_onload_qat_parity_and_memory() {
    namespace ref = ink::hy4_flash_ref;
    constexpr int D = 96;
    constexpr size_t kTotalRows = 128u;
    constexpr size_t kVocabStart = 37u;
    constexpr size_t kLocalRows = kTotalRows - kVocabStart;

    std::vector<uint16_t> full_bf16(kTotalRows * D);
    uint64_t seed = 0x5EED1234ULL;
    for (size_t r = 0; r < kTotalRows; ++r) {
        const float row_mag = 0.02f * static_cast<float>((r % 9u) + 1u);
        for (int d = 0; d < D; ++d) {
            seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
            const float u = static_cast<float>(static_cast<int32_t>((seed >> 33u) % 2001u) - 1000) / 1000.0f;
            full_bf16[r * D + d] = ref::f32_to_bf16_bits(u * row_mag);
        }
    }

    std::vector<uint8_t> codes(kLocalRows * D, 0u);
    std::vector<uint16_t> scales(kLocalRows, 0u);
    constexpr size_t kChunkRows = 19u;
    for (size_t done = 0u; done < kLocalRows; done += kChunkRows) {
        const size_t cur = std::min(kChunkRows, kLocalRows - done);
        ref::engram_quantize_bf16_rows_to_fp8(
            full_bf16.data() + (kVocabStart + done) * D, cur, D,
            codes.data() + done * D, scales.data() + done);
    }

    std::vector<float> norm_w(D, 1.0f);
    for (int d = 0; d < D; ++d) norm_w[d] = 0.8f + 0.4f * static_cast<float>(d % 5) / 4.0f;

    auto rmsnorm = [&](const std::vector<float>& x, std::vector<float>& y) {
        double sq = 0.0;
        for (int d = 0; d < D; ++d) sq += static_cast<double>(x[d]) * static_cast<double>(x[d]);
        const float inv = 1.0f / std::sqrt(static_cast<float>(sq / static_cast<double>(D)) + ink::kHy4EngramNormEps);
        for (int d = 0; d < D; ++d) y[d] = x[d] * inv * norm_w[d];
    };

    double min_cos = 1.0;
    float worst_abs_err = 0.0f;
    float worst_qat_err = 0.0f;
    std::vector<float> src_f32(D), deq_f32(D), qat_f32(D), norm_src(D), norm_deq(D);

    for (size_t r = 0; r < kLocalRows; ++r) {
        const uint16_t* row_bf16 = full_bf16.data() + (kVocabStart + r) * D;
        float amax = 0.0f;
        for (int d = 0; d < D; ++d) {
            src_f32[d] = ref::bf16_bits_to_f32(row_bf16[d]);
            amax = std::max(amax, std::fabs(src_f32[d]));
        }
        const float qat_sc_f32 = std::max(amax, 1e-12f) / 448.0f;
        const uint16_t qat_sc_bits = ref::f32_to_bf16_bits(qat_sc_f32);
        const float qat_sc = ref::bf16_bits_to_f32(qat_sc_bits);
        for (int d = 0; d < D; ++d) {
            qat_f32[d] = ref::fp8_e4m3fn_to_f32(ref::f32_to_fp8_e4m3fn_fast(src_f32[d] / qat_sc_f32)) * qat_sc;
        }
        ref::engram_dequantize_fp8_row(codes.data() + r * D, scales[r], D, deq_f32.data());
        for (int d = 0; d < D; ++d) {
            worst_qat_err = std::max(worst_qat_err, std::fabs(deq_f32[d] - qat_f32[d]));
        }

        rmsnorm(src_f32, norm_src);
        rmsnorm(deq_f32, norm_deq);
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (int d = 0; d < D; ++d) {
            dot += static_cast<double>(norm_src[d]) * static_cast<double>(norm_deq[d]);
            na += static_cast<double>(norm_src[d]) * static_cast<double>(norm_src[d]);
            nb += static_cast<double>(norm_deq[d]) * static_cast<double>(norm_deq[d]);
            worst_abs_err = std::max(worst_abs_err, std::fabs(norm_src[d] - norm_deq[d]));
        }
        const double cos_sim = dot / (std::sqrt(na * nb) + 1e-12);
        min_cos = std::min(min_cos, cos_sim);
    }

    assert(worst_qat_err == 0.0f);
    assert(min_cos > 0.997);
    assert(worst_abs_err < 0.15f);

    const size_t sample_rows = 330'000'000ULL;
    const size_t bf16_bytes = ref::engram_table_bytes(sample_rows, D, false);
    const size_t fp8_bytes = ref::engram_table_bytes(sample_rows, D, true);
    assert(bf16_bytes == sample_rows * static_cast<size_t>(D) * 2u);
    assert(fp8_bytes == sample_rows * (static_cast<size_t>(D) + 2u));
    const double reduction = 1.0 - static_cast<double>(fp8_bytes) / static_cast<double>(bf16_bytes);
    assert(reduction > 0.48 && reduction < 0.50);
}

static void test_hy4_flash_inplace_prefix_max_truncate_bounds() {
    ink::Hy4FlashConfig cfg;
    cfg.num_hidden_layers = 42;
    cfg.sliding_window = 512;
    cfg.sliding_window_size = 512;
    cfg.use_compressed_indexer = true;
    cfg.compressed_indexer_compress_ratio = 4;

    assert(cfg.inplace_max_truncate_for(0, 1024) == 0);
    assert(cfg.inplace_max_truncate_for(-1, 1024) == 0);

    const int swa_cap_1k = cfg.kv_cache_capacity(2, 262144, 1024);
    const int idx_cap_1k = cfg.idx_token_k_capacity(262144, 1024);
    const int trunc_1k = cfg.inplace_max_truncate_for(262144, 1024);
    assert(trunc_1k == 1024);
    assert(trunc_1k <= swa_cap_1k - cfg.sliding_window);
    assert(trunc_1k <= idx_cap_1k - (cfg.compressed_indexer_compress_ratio - 1));

    assert(cfg.inplace_max_truncate_for(262144, 512) == 1024);
    assert(cfg.inplace_max_truncate_for(262144, 2048) == 2048);
    assert(cfg.inplace_max_truncate_for(1024, 1024) == 1024);

    cfg.compressed_indexer_compress_ratio = 16;
    const int idx_cap_r16 = cfg.idx_token_k_capacity(262144, 1024);
    assert(cfg.inplace_max_truncate_for(262144, 1024) == 1024);
    assert(cfg.inplace_max_truncate_for(262144, 1024) <= idx_cap_r16 - 15);

    cfg.compressed_indexer_compress_ratio = 4;
    cfg.layer_types.assign(static_cast<size_t>(cfg.num_hidden_layers), "full_attention");
    assert(cfg.inplace_max_truncate_for(262144, 1024) == idx_cap_1k - 3);

    cfg.use_compressed_indexer = false;
    assert(cfg.inplace_max_truncate_for(262144, 1024) == 262144);
}

static void test_hy4_flash_engram_fp8_scale_loading_and_math() {
    namespace ref = ink::hy4_flash_ref;
    constexpr int D = 96;
    constexpr int64_t kTotalRows = 12;
    constexpr int64_t kVocabStart = 3;
    constexpr int64_t kVocabEnd = 9;
    constexpr size_t kLocalRows = static_cast<size_t>(kVocabEnd - kVocabStart);

    const auto f32_to_f16 = [](float x) -> uint16_t {
        uint32_t u = 0u;
        std::memcpy(&u, &x, sizeof(u));
        const uint16_t sign = static_cast<uint16_t>((u >> 16u) & 0x8000u);
        const int32_t exp = static_cast<int32_t>((u >> 23u) & 0xFFu) - 127 + 15;
        const uint32_t mant = u & 0x7FFFFFu;
        if (exp <= 0) return sign;
        if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
        return static_cast<uint16_t>(sign | (static_cast<uint16_t>(exp) << 10u) | static_cast<uint16_t>(mant >> 13u));
    };

    std::vector<float> f32_scales(static_cast<size_t>(kTotalRows));
    std::vector<uint16_t> bf16_scales(static_cast<size_t>(kTotalRows));
    std::vector<uint16_t> f16_scales(static_cast<size_t>(kTotalRows));
    for (int64_t r = 0; r < kTotalRows; ++r) {
        const float sc = (r == 5) ? 0.0f : (r == 4 ? 1e-4f : 0.002f * static_cast<float>(r + 1));
        f32_scales[static_cast<size_t>(r)] = sc;
        bf16_scales[static_cast<size_t>(r)] = ref::f32_to_bf16_bits(sc);
        f16_scales[static_cast<size_t>(r)] = f32_to_f16(sc);
    }

    auto read_bytes = [](const void* base) {
        return [base](size_t off, void* dst, size_t n) {
            std::memcpy(dst, static_cast<const uint8_t*>(base) + off, n);
        };
    };

    const auto d_f32 = ref::engram_fp8_scale_desc(
        "s_f32", "F32", {kTotalRows}, f32_scales.size() * sizeof(float), kVocabStart, kVocabEnd);
    assert(d_f32.layout == ref::EngramScaleLayout::PerRow);
    assert(d_f32.elem_bytes == 4u);
    assert(d_f32.byte_offset == static_cast<size_t>(kVocabStart) * 4u);
    assert(d_f32.read_bytes == kLocalRows * 4u);

    std::vector<uint16_t> loaded_f32(kLocalRows, 0xFFFFu);
    ref::engram_load_fp8_scales(
        "s_f32", "F32", {kTotalRows}, f32_scales.size() * sizeof(float),
        kVocabStart, kVocabEnd, loaded_f32.data(), read_bytes(f32_scales.data()));
    for (size_t i = 0; i < kLocalRows; ++i) {
        assert(loaded_f32[i] == bf16_scales[static_cast<size_t>(kVocabStart) + i]);
    }

    std::vector<uint16_t> loaded_bf16_2d(kLocalRows, 0xFFFFu);
    ref::engram_load_fp8_scales(
        "s_bf16_2d", "BF16", {kTotalRows, 1}, bf16_scales.size() * sizeof(uint16_t),
        kVocabStart, kVocabEnd, loaded_bf16_2d.data(), read_bytes(bf16_scales.data()));
    for (size_t i = 0; i < kLocalRows; ++i) {
        assert(loaded_bf16_2d[i] == bf16_scales[static_cast<size_t>(kVocabStart) + i]);
    }

    std::vector<uint16_t> loaded_f16(kLocalRows, 0xFFFFu);
    ref::engram_load_fp8_scales(
        "s_f16", "F16", {kTotalRows}, f16_scales.size() * sizeof(uint16_t),
        kVocabStart, kVocabEnd, loaded_f16.data(), read_bytes(f16_scales.data()));
    for (size_t i = 0; i < kLocalRows; ++i) {
        const float expected = f32_scales[static_cast<size_t>(kVocabStart) + i];
        const float got = ref::bf16_bits_to_f32(loaded_f16[i]);
        if (expected == 0.0f) {
            assert(got == 0.0f);
        } else {
            assert(std::fabs(got - expected) / expected < 0.02f);
        }
    }

    const float scalar_val = 0.03125f;
    std::vector<uint16_t> loaded_scalar(kLocalRows, 0u);
    ref::engram_load_fp8_scales(
        "s_scalar", "F32", {1, 1}, sizeof(float),
        kVocabStart, kVocabEnd, loaded_scalar.data(), read_bytes(&scalar_val));
    for (size_t i = 0; i < kLocalRows; ++i) {
        assert(loaded_scalar[i] == ref::f32_to_bf16_bits(scalar_val));
    }

    const auto d_empty_scalar = ref::engram_fp8_scale_desc("s_empty", "BF16", {}, sizeof(uint16_t), kVocabStart, kVocabEnd);
    assert(d_empty_scalar.layout == ref::EngramScaleLayout::Scalar);

    bool empty_slice_read = false;
    ref::engram_load_fp8_scales(
        "s_zero_rows", "BF16", {kTotalRows}, bf16_scales.size() * sizeof(uint16_t),
        kVocabStart, kVocabStart, nullptr,
        [&](size_t, void*, size_t) { empty_slice_read = true; });
    assert(!empty_slice_read);

    const std::string base = "model.layers.1.engram_layer.multi_head_embedding.embedding.weight";
    assert(ref::engram_resolve_fp8_scale_name(
        [&](const std::string& n) { return (n == base + "_scale_inv" || n == base + "_scale") ? n : std::string(); },
        base) == base + "_scale_inv");
    assert(ref::engram_resolve_fp8_scale_name(
        [&](const std::string& n) { return (n == base + "_scale") ? n : std::string(); },
        base) == base + "_scale");
    assert(ref::engram_resolve_fp8_scale_name(
        [](const std::string&) { return std::string(); },
        base).empty());

    std::vector<uint8_t> small_codes(D);
    for (int d = 0; d < D; ++d) {
        const float q = (d % 2 == 0 ? 1.0f : -1.0f) * (1.0f + static_cast<float>(d % 7) * 0.25f);
        small_codes[static_cast<size_t>(d)] = ref::f32_to_fp8_e4m3fn_fast(q);
    }
    const uint16_t small_scale_bits = loaded_f32[1];
    std::vector<float> scaled_row(D), unscaled_row(D);
    ref::engram_dequantize_fp8_row(small_codes.data(), small_scale_bits, D, scaled_row.data());
    ref::engram_dequantize_fp8_row(small_codes.data(), ref::f32_to_bf16_bits(1.0f), D, unscaled_row.data());

    auto rmsnorm = [&](const std::vector<float>& x) {
        double sq = 0.0;
        for (int d = 0; d < D; ++d) sq += static_cast<double>(x[d]) * static_cast<double>(x[d]);
        const float inv = 1.0f / std::sqrt(static_cast<float>(sq / static_cast<double>(D)) + ink::kHy4EngramNormEps);
        std::vector<float> y(D);
        for (int d = 0; d < D; ++d) y[d] = x[d] * inv;
        return y;
    };
    const auto y_scaled = rmsnorm(scaled_row);
    const auto y_unscaled = rmsnorm(unscaled_row);
    float max_scaled = 0.0f;
    float max_unscaled = 0.0f;
    for (int d = 0; d < D; ++d) {
        max_scaled = std::max(max_scaled, std::fabs(y_scaled[d]));
        max_unscaled = std::max(max_unscaled, std::fabs(y_unscaled[d]));
    }
    assert(max_scaled < 0.70f);
    assert(max_unscaled > 1.25f);
    assert(std::fabs(max_unscaled - max_scaled) > 0.60f);

    std::vector<float> tiny_scaled(D);
    ref::engram_dequantize_fp8_row(small_codes.data(), ref::f32_to_bf16_bits(1e-5f), D, tiny_scaled.data());
    const auto y_tiny = rmsnorm(tiny_scaled);
    float max_tiny = 0.0f;
    for (int d = 0; d < D; ++d) max_tiny = std::max(max_tiny, std::fabs(y_tiny[d]));
    assert(max_tiny < 0.10f);
    assert(std::fabs(max_unscaled - max_tiny) > 1.15f);
}

static void test_hy4_flash_engram_fp8_scale_validation_errors() {
    namespace ref = ink::hy4_flash_ref;
    auto expect_throws = [](auto&& fn) {
        bool threw = false;
        try {
            fn();
        } catch (const std::runtime_error&) {
            threw = true;
        }
        assert(threw);
    };

    expect_throws([&] { ref::engram_fp8_scale_desc("bad_dtype", "I32", {16}, 64u, 0, 16); });
    expect_throws([&] { ref::engram_fp8_scale_desc("bad_dtype_fp8", "F8_E4M3", {16}, 16u, 0, 16); });
    expect_throws([&] { ref::engram_fp8_scale_desc("bad_cols", "BF16", {16, 2}, 64u, 0, 16); });
    expect_throws([&] { ref::engram_fp8_scale_desc("bad_rank3", "BF16", {16, 1, 1}, 32u, 0, 16); });
    expect_throws([&] { ref::engram_fp8_scale_desc("zero_dim", "BF16", {0}, 0u, 0, 0); });
    expect_throws([&] { ref::engram_fp8_scale_desc("neg_dim", "BF16", {-4}, 0u, 0, 0); });
    expect_throws([&] { ref::engram_fp8_scale_desc("short_rows", "F32", {8}, 32u, 0, 10); });
    expect_throws([&] { ref::engram_fp8_scale_desc("neg_start", "F32", {8}, 32u, -1, 4); });
    expect_throws([&] { ref::engram_fp8_scale_desc("inverted_range", "F32", {8}, 32u, 6, 4); });
    expect_throws([&] { ref::engram_fp8_scale_desc("bad_nbytes", "F32", {8}, 28u, 0, 8); });
    expect_throws([&] { ref::engram_fp8_scale_desc("bad_scalar_nbytes", "BF16", {1}, 4u, 0, 8); });
}
