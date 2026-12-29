namespace gumbo_spec_tests {

static void test_gumbo_gumbel_noise_determinism_and_distribution() {
    const uint64_t seed_a = ink::gumbo_node_seed(0x123456789ABCDEF0ULL, 0);
    const uint64_t seed_b = ink::gumbo_node_seed(0x123456789ABCDEF0ULL, 1);
    EXPECT_TRUE(seed_a != seed_b);

    const double g0 = ink::gumbo_gumbel_noise(seed_a, 42);
    const double g0_rep = ink::gumbo_gumbel_noise(seed_a, 42);
    const double g1 = ink::gumbo_gumbel_noise(seed_a, 43);
    const double g2 = ink::gumbo_gumbel_noise(seed_b, 42);
    EXPECT_TRUE(std::isfinite(g0));
    EXPECT_EQ(g0, g0_rep);
    EXPECT_TRUE(g0 != g1);
    EXPECT_TRUE(g0 != g2);

    const int N = 20000;
    double sum = 0.0;
    double sum2 = 0.0;
    for (int i = 0; i < N; ++i) {
        const double g = ink::gumbo_gumbel_noise(seed_a, i);
        EXPECT_TRUE(std::isfinite(g));
        sum += g;
        sum2 += g * g;
    }
    const double mean = sum / static_cast<double>(N);
    const double var = (sum2 / static_cast<double>(N)) - mean * mean;
    EXPECT_TRUE(std::fabs(mean - 0.5772156649) < 0.05);
    EXPECT_TRUE(std::fabs(var - 1.6449340668) < 0.12);
}

static void test_gumbo_tree_select_top_gumbel_scores() {
    const float top_vals[6] = {3.0f, 2.5f, 2.0f, 1.5f, 1.0f, 0.5f};
    const int32_t top_ids[6] = {10, 20, 30, 40, 50, 60};
    const uint64_t node_seed = ink::gumbo_node_seed(987654321ULL, 0);

    int32_t out_toks[3] = {-1, -1, -1};
    float out_scores[3] = {0.0f, 0.0f, 0.0f};
    ink::DraftTokenDist q{};
    const int got = ink::gumbo_select_children_from_topk(
        top_vals, top_ids, 6, 3, 1.0f, 1.0f, 0, 0.0f, 0.0f, node_seed, out_toks, out_scores, &q);
    EXPECT_EQ(got, 3);
    EXPECT_TRUE(out_toks[0] != out_toks[1]);
    EXPECT_TRUE(out_toks[0] != out_toks[2]);
    EXPECT_TRUE(out_toks[1] != out_toks[2]);
    EXPECT_TRUE(out_scores[0] >= out_scores[1]);
    EXPECT_TRUE(out_scores[1] >= out_scores[2]);

    double z = 0.0;
    for (int i = 0; i < 6; ++i) z += std::exp(static_cast<double>(top_vals[i] - top_vals[0]));
    std::vector<std::pair<double, int32_t>> expected;
    for (int i = 0; i < 6; ++i) {
        const double p = std::exp(static_cast<double>(top_vals[i] - top_vals[0])) / z;
        const double s = std::log(p) + ink::gumbo_gumbel_noise(node_seed, top_ids[i]);
        expected.push_back({s, top_ids[i]});
    }
    std::sort(expected.begin(), expected.end(), [](const auto& a, const auto& b) {
        return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
    });
    for (int i = 0; i < 3; ++i) {
        EXPECT_EQ(out_toks[i], expected[static_cast<size_t>(i)].second);
    }
}

static void test_gumbo_verify_drafter_invariant_exact_distribution() {
    const int V = 8;
    const float logits_root[V] = {2.0f, 1.6f, 1.2f, 0.8f, 0.4f, 0.0f, -0.5f, -1.0f};
    const float logits_c1[V] = {0.2f, 2.2f, 1.5f, 0.9f, 0.1f, -0.2f, -0.4f, -0.8f};
    const float logits_c2[V] = {1.8f, 0.3f, 2.1f, 0.6f, 0.2f, -0.1f, -0.3f, -0.7f};

    std::vector<float> all_logits(3 * V, 0.0f);
    std::copy(logits_root, logits_root + V, all_logits.data());
    std::copy(logits_c1, logits_c1 + V, all_logits.data() + V);
    std::copy(logits_c2, logits_c2 + V, all_logits.data() + 2 * V);

    ink::DFlash2TreeResult tree_good{};
    tree_good.num_nodes = 3;
    tree_good.token_id[0] = 0; tree_good.parent[0] = -1; tree_good.depth[0] = 0; tree_good.ancestor_mask[0] = 1u;
    tree_good.token_id[1] = 0; tree_good.parent[1] = 0;  tree_good.depth[1] = 1; tree_good.ancestor_mask[1] = 3u;
    tree_good.token_id[2] = 1; tree_good.parent[2] = 0;  tree_good.depth[2] = 1; tree_good.ancestor_mask[2] = 5u;

    ink::DFlash2TreeResult tree_bad = tree_good;
    tree_bad.token_id[1] = 6;
    tree_bad.token_id[2] = 7;

    std::vector<double> true_p(V, 0.0);
    double z = 0.0;
    for (int v = 0; v < V; ++v) z += std::exp(static_cast<double>(logits_root[v] - logits_root[0]));
    for (int v = 0; v < V; ++v) true_p[v] = std::exp(static_cast<double>(logits_root[v] - logits_root[0])) / z;

    std::vector<int> counts_good(V, 0);
    std::vector<int> counts_bad(V, 0);
    const int trials = 20000;
    std::mt19937 rng1(1337), rng2(1337);
    for (int t = 0; t < trials; ++t) {
        const uint64_t seed = 0x9E3779B97F4A7C15ULL * static_cast<uint64_t>(t + 1);
        const auto rg = ink::speculative_verify_tree_gumbo(
            tree_good, all_logits.data(), V, 1.0f, 1.0f, seed, rng1);
        const auto rb = ink::speculative_verify_tree_gumbo(
            tree_bad, all_logits.data(), V, 1.0f, 1.0f, seed, rng2);
        const int32_t tok_good = (rg.accepted > 0) ? rg.accepted_tokens[0] : rg.next_token;
        const int32_t tok_bad = (rb.accepted > 0) ? rb.accepted_tokens[0] : rb.next_token;
        EXPECT_EQ(tok_good, tok_bad);
        EXPECT_TRUE(tok_good >= 0 && tok_good < V);
        counts_good[static_cast<size_t>(tok_good)]++;
        counts_bad[static_cast<size_t>(tok_bad)]++;
    }

    double tvd = 0.0;
    for (int v = 0; v < V; ++v) {
        const double emp = static_cast<double>(counts_good[static_cast<size_t>(v)]) / static_cast<double>(trials);
        tvd += 0.5 * std::fabs(emp - true_p[static_cast<size_t>(v)]);
    }
    EXPECT_TRUE(tvd < 0.015);
}

static void test_gumbo_higher_acceptance_than_wor_at_temp1() {
    const int V = 16;
    const float target_l[V] = {
        2.10f, 1.95f, 1.80f, 1.65f, 1.50f, 1.30f, 1.10f, 0.90f,
        0.70f, 0.50f, 0.30f, 0.10f, -0.10f, -0.30f, -0.50f, -0.70f
    };
    const float draft_l[V] = {
        2.00f, 2.02f, 1.75f, 1.70f, 1.45f, 1.35f, 1.05f, 0.85f,
        0.75f, 0.45f, 0.25f, 0.15f, -0.15f, -0.25f, -0.55f, -0.65f
    };
    int32_t draft_ids[V];
    for (int i = 0; i < V; ++i) draft_ids[i] = i;

    std::vector<float> logits(3 * V, 0.0f);
    for (int r = 0; r < 3; ++r) {
        std::copy(target_l, target_l + V, logits.data() + r * V);
    }

    const int trials = 4000;
    int acc_gumbo = 0;
    int acc_wor = 0;
    std::mt19937 rng_g(4242), rng_w(4242);
    for (int t = 0; t < trials; ++t) {
        const uint64_t seed = 0x517CC1B727220A95ULL * static_cast<uint64_t>(t + 1);
        const uint64_t nseed = ink::gumbo_node_seed(seed, 0);

        int32_t g_kids[2] = {0, 0};
        float g_sc[2] = {0.0f, 0.0f};
        ink::DraftTokenDist gq{};
        ink::gumbo_select_children_from_topk(
            draft_l, draft_ids, V, 2, 1.0f, 1.0f, 0, 0.0f, 0.0f, nseed, g_kids, g_sc, &gq);

        ink::DFlash2TreeResult tg{};
        tg.num_nodes = 3;
        tg.token_id[0] = 0; tg.parent[0] = -1; tg.depth[0] = 0; tg.ancestor_mask[0] = 1u;
        tg.token_id[1] = g_kids[0]; tg.parent[1] = 0; tg.depth[1] = 1; tg.ancestor_mask[1] = 3u; tg.q_dist[1] = gq;
        tg.token_id[2] = g_kids[1]; tg.parent[2] = 0; tg.depth[2] = 1; tg.ancestor_mask[2] = 5u; tg.q_dist[2] = gq;
        acc_gumbo += ink::speculative_verify_tree_gumbo(tg, logits.data(), V, 1.0f, 1.0f, seed, rng_g).accepted;

        int32_t w_kids[2] = {0, 0};
        ink::DraftTokenDist wq{};
        ink::mtp_select_wor_from_topk(draft_l, draft_ids, V, 2, 1.0f, 1.0f, 0, 0.0f, seed, w_kids, &wq);

        ink::DFlash2TreeResult tw{};
        tw.num_nodes = 3;
        tw.token_id[0] = 0; tw.parent[0] = -1; tw.depth[0] = 0; tw.ancestor_mask[0] = 1u;
        tw.token_id[1] = w_kids[0]; tw.parent[1] = 0; tw.depth[1] = 1; tw.ancestor_mask[1] = 3u; tw.q_dist[1] = wq;
        tw.token_id[2] = w_kids[1]; tw.parent[2] = 0; tw.depth[2] = 1; tw.ancestor_mask[2] = 5u; tw.q_dist[2] = wq;
        acc_wor += ink::speculative_verify_tree_sampled(tw, logits.data(), V, 1.0f, 1.0f, rng_w).accepted;
    }

    EXPECT_TRUE(acc_gumbo > acc_wor);
}

static void gumbo_test_set_env(const char* key, const char* val) {
#ifdef _WIN32
    _putenv_s(key, val ? val : "");
#else
    if (val) setenv(key, val, 1);
    else unsetenv(key);
#endif
}

static void test_gumbo_edge_cases_and_env_toggle() {
    const int V = 4;
    const float logits[8] = {0.1f, 3.0f, 0.2f, 0.0f, 0.0f, 0.1f, 2.5f, 0.0f};
    ink::DFlash2TreeResult tree{};
    tree.num_nodes = 2;
    tree.token_id[0] = 0; tree.parent[0] = -1; tree.depth[0] = 0; tree.ancestor_mask[0] = 1u;
    tree.token_id[1] = 1; tree.parent[1] = 0;  tree.depth[1] = 1; tree.ancestor_mask[1] = 3u;

    std::mt19937 rng(7);
    const auto rg = ink::speculative_verify_tree_gumbo(tree, logits, V, 0.0f, 1.0f, 12345ULL, rng);
    EXPECT_EQ(rg.accepted, 1);
    EXPECT_EQ(rg.accepted_tokens[0], 1);
    EXPECT_EQ(rg.next_token, 2);

    ink::DFlash2TreeResult empty{};
    const auto re = ink::speculative_verify_tree_gumbo(empty, logits, V, 1.0f, 1.0f, 12345ULL, rng);
    EXPECT_EQ(re.accepted, 0);

    gumbo_test_set_env("WARPGRID_GUMBO_TREE", nullptr);
    EXPECT_TRUE(!ink::gumbo_tree_enabled(false));
    EXPECT_TRUE(ink::gumbo_tree_enabled(true));
    gumbo_test_set_env("WARPGRID_GUMBO_TREE", "1");
    EXPECT_TRUE(ink::gumbo_tree_enabled(false));
    gumbo_test_set_env("WARPGRID_GUMBO_TREE", "0");
    EXPECT_TRUE(!ink::gumbo_tree_enabled(true));
    gumbo_test_set_env("WARPGRID_GUMBO_TREE", nullptr);
}

}
