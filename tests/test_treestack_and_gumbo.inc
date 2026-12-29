namespace treestack_gumbo_tests {

static void test_treestack_ershov_last_bound_all_topologies() {
    {
        int32_t chain[16];
        chain[0] = -1;
        for (int i = 1; i < 16; ++i) chain[i] = i - 1;
        auto sched = ink::treestack_build_schedule(chain, 16);
        EXPECT_TRUE(sched.valid);
        EXPECT_TRUE(sched.num_nodes == 16);
        EXPECT_TRUE(sched.max_stack_depth == 0);
        for (int i = 0; i < 16; ++i) {
            EXPECT_TRUE(sched.steps[i].node_id == i);
            EXPECT_TRUE(sched.steps[i].restore_slot == -1);
            EXPECT_TRUE(sched.steps[i].save_slot == -1);
        }
    }

    {
        int32_t star[16];
        star[0] = -1;
        for (int i = 1; i < 16; ++i) star[i] = 0;
        auto sched = ink::treestack_build_schedule(star, 16);
        EXPECT_TRUE(sched.valid);
        EXPECT_TRUE(sched.num_nodes == 16);
        EXPECT_TRUE(sched.max_stack_depth == 1);
        EXPECT_TRUE(sched.max_stack_depth <= ink::treestack_max_aux_slots(16));
    }

    {
        int32_t bin15[15];
        bin15[0] = -1;
        for (int i = 1; i < 15; ++i) bin15[i] = (i - 1) / 2;
        auto sched = ink::treestack_build_schedule(bin15, 15);
        EXPECT_TRUE(sched.valid);
        EXPECT_TRUE(sched.num_nodes == 15);
        EXPECT_TRUE(sched.ershov_number[0] == 3);
        EXPECT_TRUE(sched.max_stack_depth == 3);
        EXPECT_TRUE(sched.max_stack_depth <= ink::treestack_max_aux_slots(15));
    }

    {
        int32_t skewed[10] = {-1, 0, 0, 1, 1, 3, 3, 4, 4, 2};
        auto sched = ink::treestack_build_schedule(skewed, 10);
        EXPECT_TRUE(sched.valid);
        EXPECT_TRUE(sched.ershov_number[1] == 2);
        EXPECT_TRUE(sched.ershov_number[2] == 0);
        EXPECT_TRUE(sched.ershov_number[0] == 2);
        EXPECT_TRUE(sched.max_stack_depth == 2);
        int pos_child1 = -1;
        int pos_child2 = -1;
        for (int s = 0; s < sched.num_nodes; ++s) {
            if (sched.steps[s].node_id == 1) pos_child1 = s;
            if (sched.steps[s].node_id == 2) pos_child2 = s;
        }
        EXPECT_TRUE(pos_child2 >= 0 && pos_child1 > pos_child2);
    }

    std::mt19937 rng(13362026u);
    for (int n = 1; n <= 32; ++n) {
        for (int trial = 0; trial < 20; ++trial) {
            int32_t par[32];
            par[0] = -1;
            for (int i = 1; i < n; ++i) {
                std::uniform_int_distribution<int> d(0, i - 1);
                par[i] = d(rng);
            }
            auto sched = ink::treestack_build_schedule(par, n);
            EXPECT_TRUE(sched.valid);
            EXPECT_TRUE(sched.num_nodes == n);
            EXPECT_TRUE(sched.max_stack_depth <= ink::treestack_max_aux_slots(n));

            int visited[32] = {};
            for (int s = 0; s < n; ++s) {
                const int u = sched.steps[s].node_id;
                EXPECT_TRUE(u >= 0 && u < n);
                EXPECT_TRUE(visited[u] == 0);
                if (par[u] >= 0) EXPECT_TRUE(visited[par[u]] == 1);
                if (sched.steps[s].restore_slot >= 0) {
                    EXPECT_TRUE(sched.steps[s].restore_slot < sched.max_stack_depth);
                }
                if (sched.steps[s].save_slot >= 0) {
                    EXPECT_TRUE(sched.steps[s].save_slot < sched.max_stack_depth);
                }
                visited[u] = 1;
            }
        }
    }
}

static void test_treestack_recurrent_state_bit_exact_vs_naive_snapshot() {
    constexpr int N = 16;
    constexpr int D = 8;
    const int32_t trees[3][N] = {
        {-1, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7},
        {-1, 0, 0, 0, 1, 1, 2, 2, 3, 4, 4, 5, 6, 9, 9, 13},
        {-1, 0, 1, 2, 3, 0, 5, 6, 0, 8, 9, 5, 11, 2, 13, 14}
    };

    auto step_state = [](const float* s_in, float* s_out, const float* q, const float* k, const float* v, float decay, float beta) -> float {
        float kv = 0.0f;
        for (int i = 0; i < D; ++i) {
            float si = s_in[i] * decay;
            s_out[i] = si;
            kv += si * k[i];
        }
        float delta = (v[0] - kv) * beta;
        float out = 0.0f;
        for (int i = 0; i < D; ++i) {
            s_out[i] = s_out[i] + k[i] * delta;
            out += s_out[i] * q[i];
        }
        return out;
    };

    std::mt19937 rng(4242u);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::uniform_real_distribution<float> d_decay(0.85f, 0.99f);
    std::uniform_real_distribution<float> d_beta(0.1f, 0.6f);

    float s_init[D];
    for (int i = 0; i < D; ++i) s_init[i] = dist(rng);

    float q[N][D], k[N][D], v[N][1], decay[N], beta[N];
    for (int t = 0; t < N; ++t) {
        for (int i = 0; i < D; ++i) {
            q[t][i] = dist(rng);
            k[t][i] = dist(rng);
        }
        v[t][0] = dist(rng);
        decay[t] = d_decay(rng);
        beta[t] = d_beta(rng);
    }

    for (int ti = 0; ti < 3; ++ti) {
        const int32_t* par = trees[ti];
        auto sched = ink::treestack_build_schedule(par, N);
        EXPECT_TRUE(sched.valid);
        EXPECT_TRUE(sched.max_stack_depth <= 4);

        float naive_states[N][D];
        float naive_out[N];
        for (int u = 0; u < N; ++u) {
            const float* prev = (par[u] < 0) ? s_init : naive_states[par[u]];
            naive_out[u] = step_state(prev, naive_states[u], q[u], k[u], v[u], decay[u], beta[u]);
        }

        float aux_stack[4][D] = {};
        float work[D];
        std::memcpy(work, s_init, sizeof(work));
        float ts_out[N] = {};
        for (int s = 0; s < N; ++s) {
            const auto& st = sched.steps[s];
            if (st.restore_slot >= 0) {
                std::memcpy(work, aux_stack[st.restore_slot], sizeof(work));
            }
            float next_w[D];
            ts_out[st.node_id] = step_state(work, next_w, q[st.node_id], k[st.node_id], v[st.node_id], decay[st.node_id], beta[st.node_id]);
            std::memcpy(work, next_w, sizeof(work));
            if (st.save_slot >= 0) {
                std::memcpy(aux_stack[st.save_slot], work, sizeof(work));
            }
        }

        for (int u = 0; u < N; ++u) {
            EXPECT_TRUE(std::memcmp(&ts_out[u], &naive_out[u], sizeof(float)) == 0);
        }

        for (int leaf = 0; leaf < N; ++leaf) {
            int32_t rev[N];
            int len = 0;
            for (int cur = leaf; cur >= 0; cur = par[cur]) rev[len++] = cur;
            float commit_w[D];
            std::memcpy(commit_w, s_init, sizeof(commit_w));
            for (int i = len - 1; i >= 0; --i) {
                int u = rev[i];
                float next_w[D];
                step_state(commit_w, next_w, q[u], k[u], v[u], decay[u], beta[u]);
                std::memcpy(commit_w, next_w, sizeof(commit_w));
            }
            EXPECT_TRUE(std::memcmp(commit_w, naive_states[leaf], sizeof(commit_w)) == 0);
        }
    }
}

static void test_treestack_qwen4_memory_budget_16_nodes() {
    constexpr size_t kMiB = 1024ULL * 1024ULL;
    const auto bf16_budget = ink::treestack_compute_memory_budget(30, 32, 128, 128, 2, 16);
    EXPECT_TRUE(bf16_budget.naive_snapshots == 16);
    EXPECT_TRUE(bf16_budget.treestack_aux_slots == 4);
    EXPECT_TRUE(bf16_budget.per_snapshot_all_layers_bytes == 30ULL * kMiB);
    EXPECT_TRUE(bf16_budget.naive_per_slot_bytes == 480ULL * kMiB);
    EXPECT_TRUE(bf16_budget.treestack_per_layer_per_slot_bytes == 120ULL * kMiB);
    EXPECT_TRUE(bf16_budget.treestack_shared_layer_per_slot_bytes == 4ULL * kMiB);

    const auto fp32_budget = ink::treestack_compute_memory_budget(30, 32, 128, 128, 4, 16);
    EXPECT_TRUE(fp32_budget.naive_per_slot_bytes == 960ULL * kMiB);
    EXPECT_TRUE(fp32_budget.treestack_per_layer_per_slot_bytes == 240ULL * kMiB);
    EXPECT_TRUE(fp32_budget.treestack_shared_layer_per_slot_bytes == 8ULL * kMiB);

    ink::Qwen4VerifySnapshotPlanInput in;
    in.num_linear_layers = 30;
    in.num_full_layers = 10;
    in.slots = 1;
    in.lin_conv_state_bytes = 3ULL * 8192ULL * 2ULL;
    in.lin_ssm_state_bytes = 32ULL * 128ULL * 128ULL * 2ULL;
    in.idx_k_tail_bytes = 4ULL * 128ULL * 2ULL;
    in.ple_conv_state_bytes = 9ULL * 8192ULL * 2ULL;
    in.dflash2_requested = true;
    in.dflash2_pipelines_ready = true;
    const auto ts_plan = ink::plan_qwen4_treestack_verify_snapshots(in, 16);
    EXPECT_TRUE(ts_plan.allocate);
    EXPECT_TRUE(ts_plan.ssm_snap_bytes == 4ULL * in.lin_ssm_state_bytes);
    EXPECT_TRUE(ts_plan.conv_snap_bytes == 0ULL);
    EXPECT_TRUE(30ULL * ts_plan.ssm_snap_bytes == 120ULL * kMiB);
}

static void test_treestack_invalid_trees_rejected() {
    EXPECT_TRUE(!ink::treestack_build_schedule(nullptr, 4).valid);
    int32_t single[1] = {-1};
    auto s1 = ink::treestack_build_schedule(single, 1);
    EXPECT_TRUE(s1.valid && s1.max_stack_depth == 0 && s1.steps[0].node_id == 0);
    EXPECT_TRUE(!ink::treestack_build_schedule(single, 0).valid);
    EXPECT_TRUE(!ink::treestack_build_schedule(single, ink::kMaxTreeStackNodes + 1).valid);

    int32_t bad_root[3] = {0, 0, 1};
    EXPECT_TRUE(!ink::treestack_build_schedule(bad_root, 3).valid);

    int32_t cycle[3] = {-1, 2, 1};
    EXPECT_TRUE(!ink::treestack_build_schedule(cycle, 3).valid);

    int32_t oob[3] = {-1, 0, 5};
    EXPECT_TRUE(!ink::treestack_build_schedule(oob, 3).valid);

    int32_t forest[3] = {-1, -1, 0};
    EXPECT_TRUE(!ink::treestack_build_schedule(forest, 3).valid);
}

static void test_gumbo_metal_rocm_host_tree_selection_and_verify_parity() {
    constexpr int V = 16;
    constexpr int K = 8;
    constexpr int D = 3;
    float top_vals[D * K];
    int32_t top_ids[D * K];
    for (int d = 0; d < D; ++d) {
        for (int k = 0; k < K; ++k) {
            top_ids[d * K + k] = (d * 3 + k) % V;
            top_vals[d * K + k] = 3.0f - 0.35f * static_cast<float>(k);
        }
    }

    ink::DFlash2SelectParams sel{};
    sel.inv_temp = 1.0f;
    sel.top_p = 1.0f;
    sel.top_k = 0;
    sel.softcap = 0.0f;
    sel.keyed_seed = 0xCAFEBABE12345678ULL;
    sel.use_gumbo = 1;

    ink::DFlash2TreeResult tree{};
    const int n = ink::treestack_select_tree_gumbo_host(
        7, top_vals, top_ids, D, K, 8, &sel, &tree);
    EXPECT_TRUE(n == 8);
    EXPECT_TRUE(tree.num_nodes == 8);
    EXPECT_TRUE(tree.use_gumbo == 1);
    EXPECT_TRUE(tree.gumbo_seed == sel.keyed_seed);
    EXPECT_TRUE(tree.token_id[0] == 7);
    EXPECT_TRUE(tree.parent[0] == -1);
    EXPECT_TRUE(tree.depth[0] == 0);
    EXPECT_TRUE(tree.ancestor_mask[0] == 1u);

    auto sched = ink::treestack_build_schedule(tree.parent, tree.num_nodes);
    EXPECT_TRUE(sched.valid);
    EXPECT_TRUE(sched.max_stack_depth <= ink::treestack_max_aux_slots(tree.num_nodes));

    int32_t ref_root_kids[2] = {-1, -1};
    const uint64_t seed0 = ink::gumbo_node_seed(sel.keyed_seed, 0);
    const int got0 = ink::gumbo_select_children_from_topk(
        top_vals, top_ids, K, 2, 1.0f, 1.0f, 0, 0.0f, 0.0f, seed0, ref_root_kids, nullptr, nullptr);
    EXPECT_TRUE(got0 == 2);
    EXPECT_TRUE(tree.token_id[1] == ref_root_kids[0]);

    std::vector<float> logits(static_cast<size_t>(n) * V, -2.0f);
    for (int i = 0; i < n; ++i) {
        for (int k = 0; k < K; ++k) {
            const int d = std::min(tree.depth[i], D - 1);
            logits[static_cast<size_t>(i) * V + top_ids[d * K + k]] = top_vals[d * K + k];
        }
    }
    std::mt19937 rng(77u);
    const auto vr = ink::speculative_verify_tree_gumbo(
        tree, logits.data(), V, 1.0f, 1.0f, tree.gumbo_seed, rng);
    EXPECT_TRUE(vr.accepted >= 1);
    EXPECT_TRUE(vr.path_nodes[0] == 0);
    for (int a = 1; a <= vr.accepted; ++a) {
        const int node = vr.path_nodes[a];
        EXPECT_TRUE(node > 0 && node < tree.num_nodes);
        EXPECT_TRUE(tree.parent[node] == vr.path_nodes[a - 1]);
        EXPECT_TRUE(tree.token_id[node] == vr.accepted_tokens[a - 1]);
    }
}

}
