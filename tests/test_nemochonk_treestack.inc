namespace nemochonk_treestack_tests {

static void test_nemochonk_treestack_snapshot_budget_422b() {
    constexpr size_t kMiB = 1024ULL * 1024ULL;
    ink::NemoChonkTreeStackSnapshotPlanInput in{};
    in.num_gdp_layers = 30;
    in.num_v_heads = 24;
    in.qk_head_dim = 128;
    in.v_head_dim = 64;
    in.elem_bytes = 4;
    in.slots = 1;
    in.tree_size = 16;
    in.tree_verify_enabled = true;
    in.pipelines_ready = true;

    const auto plan = ink::plan_nemochonk_treestack_verify_snapshots(in);
    EXPECT_TRUE(plan.allocate);
    EXPECT_TRUE(plan.naive_snapshots == 16);
    EXPECT_TRUE(plan.treestack_aux_slots == 4);
    EXPECT_TRUE(plan.treestack_aux_slots <= ink::treestack_max_aux_slots(16));
    EXPECT_TRUE(plan.conv_snap_bytes == 0ULL);
    EXPECT_TRUE(plan.per_layer_state_bytes == 24ULL * 128ULL * 64ULL * 4ULL);
    EXPECT_TRUE(plan.ssm_aux_per_layer_bytes == 4ULL * plan.per_layer_state_bytes);
    EXPECT_TRUE(plan.naive_per_slot_bytes == 360ULL * kMiB);
    EXPECT_TRUE(plan.treestack_per_layer_per_slot_bytes == 90ULL * kMiB);
    EXPECT_TRUE(plan.treestack_shared_layer_per_slot_bytes == 3ULL * kMiB);
    EXPECT_TRUE(plan.total_per_layer_bytes == 90ULL * kMiB);
    EXPECT_TRUE(plan.total_shared_bytes == 3ULL * kMiB);
    EXPECT_TRUE(std::fabs(plan.per_layer_reduction_ratio - 4.0) < 1e-9);
    EXPECT_TRUE(std::fabs(plan.cross_layer_reduction_ratio - 120.0) < 1e-9);

    auto multi_slot = in;
    multi_slot.slots = 4;
    const auto plan4 = ink::plan_nemochonk_treestack_verify_snapshots(multi_slot);
    EXPECT_TRUE(plan4.allocate);
    EXPECT_TRUE(plan4.total_shared_bytes == 12ULL * kMiB);
    EXPECT_TRUE(plan4.total_per_layer_bytes == 360ULL * kMiB);

    auto single_node = in;
    single_node.tree_size = 1;
    const auto plan1 = ink::plan_nemochonk_treestack_verify_snapshots(single_node);
    EXPECT_TRUE(plan1.allocate);
    EXPECT_TRUE(plan1.treestack_aux_slots == 0);
    EXPECT_TRUE(plan1.ssm_aux_per_layer_bytes == 0ULL);
    EXPECT_TRUE(plan1.total_shared_bytes == 0ULL);

    auto disabled = in;
    disabled.tree_verify_enabled = false;
    EXPECT_TRUE(!ink::plan_nemochonk_treestack_verify_snapshots(disabled).allocate);

    auto not_ready = in;
    not_ready.pipelines_ready = false;
    EXPECT_TRUE(!ink::plan_nemochonk_treestack_verify_snapshots(not_ready).allocate);

    auto zero_tree = in;
    zero_tree.tree_size = 0;
    EXPECT_TRUE(!ink::plan_nemochonk_treestack_verify_snapshots(zero_tree).allocate);

    auto over_tree = in;
    over_tree.tree_size = ink::kMaxTreeStackNodes + 1;
    EXPECT_TRUE(!ink::plan_nemochonk_treestack_verify_snapshots(over_tree).allocate);

    auto zero_layers = in;
    zero_layers.num_gdp_layers = 0;
    EXPECT_TRUE(!ink::plan_nemochonk_treestack_verify_snapshots(zero_layers).allocate);
}

static void test_nemochonk_treestack_householder_gdp_host_bit_exact() {
    constexpr int N = 16;
    constexpr int DK = 8;
    constexpr int DV = 4;
    constexpr int NH = 3;
    constexpr int S_ELEMS = DV * DK;
    const int32_t parent[N] = {-1, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7};
    const auto sched = ink::treestack_build_schedule(parent, N);
    EXPECT_TRUE(sched.valid);
    EXPECT_TRUE(sched.max_stack_depth <= 4);

    std::mt19937 rng(1336422u);
    std::uniform_real_distribution<float> dist(-0.35f, 0.35f);
    std::uniform_real_distribution<float> d_dec(0.85f, 0.99f);
    std::uniform_real_distribution<float> d_beta(0.05f, 0.5f);

    float s_init[S_ELEMS];
    for (int i = 0; i < S_ELEMS; ++i) s_init[i] = dist(rng);

    float q[N][DK];
    float k[N][NH][DK];
    float v[N][NH][DV];
    float dec[N];
    float beta[N][NH];
    for (int t = 0; t < N; ++t) {
        dec[t] = d_dec(rng);
        for (int c = 0; c < DK; ++c) q[t][c] = dist(rng);
        for (int j = 0; j < NH; ++j) {
            beta[t][j] = d_beta(rng);
            for (int c = 0; c < DK; ++c) k[t][j][c] = dist(rng);
            for (int r = 0; r < DV; ++r) v[t][j][r] = dist(rng);
        }
    }

    auto gdp_step = [&](const float* s_in, float* s_out, float* y_out, int t) {
        for (int i = 0; i < S_ELEMS; ++i) s_out[i] = s_in[i] * dec[t];
        for (int j = 0; j < NH; ++j) {
            float kn = 0.0f;
            for (int c = 0; c < DK; ++c) kn += k[t][j][c] * k[t][j][c];
            const float kinv = 1.0f / (std::sqrt(kn) + 1e-6f);
            float kh[DK];
            for (int c = 0; c < DK; ++c) kh[c] = k[t][j][c] * kinv;
            for (int r = 0; r < DV; ++r) {
                float pred = 0.0f;
                for (int c = 0; c < DK; ++c) pred += s_out[r * DK + c] * kh[c];
                const float err = beta[t][j] * (v[t][j][r] - pred);
                for (int c = 0; c < DK; ++c) s_out[r * DK + c] = std::fma(err, kh[c], s_out[r * DK + c]);
            }
        }
        float qn = 0.0f;
        for (int c = 0; c < DK; ++c) qn += q[t][c] * q[t][c];
        const float qinv = (1.0f / std::sqrt(static_cast<float>(DK))) / (std::sqrt(qn) + 1e-6f);
        for (int r = 0; r < DV; ++r) {
            float d = 0.0f;
            for (int c = 0; c < DK; ++c) d += s_out[r * DK + c] * (q[t][c] * qinv);
            y_out[r] = d;
        }
    };

    float naive_s[N][S_ELEMS];
    float naive_y[N][DV];
    for (int u = 0; u < N; ++u) {
        const float* prev = (parent[u] < 0) ? s_init : naive_s[parent[u]];
        gdp_step(prev, naive_s[u], naive_y[u], u);
    }

    float aux_stack[4][S_ELEMS] = {};
    float work[S_ELEMS];
    std::memcpy(work, s_init, sizeof(work));
    float ts_y[N][DV] = {};
    for (int s = 0; s < N; ++s) {
        const auto& st = sched.steps[s];
        if (st.restore_slot >= 0) {
            std::memcpy(work, aux_stack[st.restore_slot], sizeof(work));
        }
        float next_w[S_ELEMS];
        gdp_step(work, next_w, ts_y[st.node_id], st.node_id);
        std::memcpy(work, next_w, sizeof(work));
        if (st.save_slot >= 0) {
            std::memcpy(aux_stack[st.save_slot], work, sizeof(work));
        }
    }

    for (int u = 0; u < N; ++u) {
        EXPECT_TRUE(std::memcmp(ts_y[u], naive_y[u], sizeof(ts_y[u])) == 0);
    }

    const int32_t commit_path[5] = {0, 1, 3, 7, 15};
    float commit_w[S_ELEMS];
    std::memcpy(commit_w, s_init, sizeof(commit_w));
    for (int i = 0; i < 5; ++i) {
        float next_w[S_ELEMS];
        float dummy_y[DV];
        gdp_step(commit_w, next_w, dummy_y, commit_path[i]);
        std::memcpy(commit_w, next_w, sizeof(commit_w));
    }
    EXPECT_TRUE(std::memcmp(commit_w, naive_s[15], sizeof(commit_w)) == 0);
}

}
