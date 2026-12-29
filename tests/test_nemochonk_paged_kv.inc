static void test_nemochonk_cuda_prefix_cache_planner_uma_and_discrete() {
    constexpr size_t kGiB = 1024ull * 1024ull * 1024ull;
    ink::NemoChonkConfig nc;
    nc.dim = 3072;
    nc.head_dim = 256;
    nc.n_heads = 16;
    nc.n_kv_heads = 1;
    nc.hybrid_layer_pattern =
        "M-M-M-M-*M-M-M-M-*M-M-M-M-*M-M-M-M-*M-M-M-M-*M-M-M-M-*M-M-M-M-*M-M-M-M-*";
    nc.gdp.n_qk_heads = 24;
    nc.gdp.n_v_heads = 24;
    nc.gdp.qk_head_dim = 128;
    nc.gdp.v_head_dim = 64;
    nc.gdp.conv_kernel_size = 4;
    nc.gdp.num_householder = 3;
    nc.build_block_layout();
    const auto tp1 = ink::NemoChonkTpPlan::make(nc, 1, 0);
    const size_t df2_kv_row_bytes = 4ull * 2ull * 512ull * 2ull;

    const auto discrete_large = ink::nemochonk_plan_cuda_prefix_cache(
        nc, tp1, 262144, 4, ink::kKvBlockSize, 132u, 528u, false, 0u,
        80ull * kGiB, false, -1, -1.0, df2_kv_row_bytes, false);
    EXPECT_EQ(discrete_large.reserve_bytes, 12ull * kGiB);
    EXPECT_EQ(discrete_large.num_kv_blocks, 4 * (262144 / ink::kKvBlockSize));
    EXPECT_TRUE(discrete_large.num_snapshots >= 1);
    EXPECT_TRUE(discrete_large.total_alloc_bytes + discrete_large.reserve_bytes <= 80ull * kGiB);

    const auto discrete_fit_guard = ink::nemochonk_plan_cuda_prefix_cache(
        nc, tp1, 262144, 4, ink::kKvBlockSize, 132u, 528u, false, 0u,
        22ull * kGiB, false, -1, -1.0, df2_kv_row_bytes, false);
    EXPECT_EQ(discrete_fit_guard.reserve_bytes, 2ull * kGiB);
    EXPECT_TRUE(discrete_fit_guard.num_kv_blocks >= 4096);
    EXPECT_TRUE(discrete_fit_guard.num_snapshots >= 1);

    const auto uma_spark = ink::nemochonk_plan_cuda_prefix_cache(
        nc, tp1, 262144, 4, ink::kKvBlockSize, 132u, 528u, false, 0u,
        24ull * kGiB, false, -1, -1.0, df2_kv_row_bytes, true);
    EXPECT_TRUE(uma_spark.reserve_bytes >= 6ull * kGiB);
    EXPECT_TRUE(uma_spark.num_kv_blocks >= 4096);
    EXPECT_TRUE(uma_spark.num_snapshots >= 1);
    EXPECT_TRUE(uma_spark.total_alloc_bytes + 6ull * kGiB <= 24ull * kGiB);

    const auto uma_tight = ink::nemochonk_plan_cuda_prefix_cache(
        nc, tp1, 131072, 4, ink::kKvBlockSize, 132u, 528u, false, 0u,
        10ull * kGiB, false, -1, -1.0, df2_kv_row_bytes, true);
    EXPECT_TRUE(uma_tight.reserve_bytes >= 6ull * kGiB);
    EXPECT_TRUE(uma_tight.total_alloc_bytes + 6ull * kGiB <= 10ull * kGiB);

    const auto uma_starved = ink::nemochonk_plan_cuda_prefix_cache(
        nc, tp1, 131072, 4, ink::kKvBlockSize, 132u, 528u, false, 0u,
        5ull * kGiB, false, -1, -1.0, df2_kv_row_bytes, true);
    EXPECT_EQ(uma_starved.num_kv_blocks, 0);
    EXPECT_EQ(uma_starved.num_snapshots, 0);

    const auto uma_env_override = ink::nemochonk_plan_cuda_prefix_cache(
        nc, tp1, 262144, 4, ink::kKvBlockSize, 132u, 528u, false, 0u,
        20ull * kGiB, false, -1, 100.0, df2_kv_row_bytes, true);
    EXPECT_TRUE(uma_env_override.reserve_bytes >= 6ull * kGiB);
    EXPECT_TRUE(uma_env_override.total_alloc_bytes + 6ull * kGiB <= 20ull * kGiB);
}

static void test_server_shared_prefix_deferral_policy() {
    EXPECT_TRUE(ink::should_defer_for_active_prefill(
        true, false, false, false, 2048, 0, 512, 0, 30000));
    EXPECT_TRUE(!ink::should_defer_for_active_prefill(
        true, false, true, false, 2048, 0, 512, 0, 30000));
    EXPECT_TRUE(!ink::should_defer_for_active_prefill(
        true, false, false, true, 2048, 0, 512, 0, 30000));
    EXPECT_TRUE(!ink::should_defer_for_active_prefill(
        true, false, false, false, 2048, 0, 2048, 0, 30000));
    EXPECT_TRUE(!ink::should_defer_for_active_prefill(
        true, false, false, false, 2048, 0, 4096, 0, 30000));
    EXPECT_TRUE(!ink::should_defer_for_active_prefill(
        true, false, false, false, 2047, 0, 0, 0, 30000));
    EXPECT_TRUE(!ink::should_defer_for_active_prefill(
        true, false, false, false, 2048, 2048, 512, 0, 30000));
    EXPECT_TRUE(!ink::should_defer_for_active_prefill(
        false, false, false, false, 2048, 0, 512, 0, 30000));
    EXPECT_TRUE(!ink::should_defer_for_active_prefill(
        true, true, false, false, 2048, 0, 512, 0, 30000));
    EXPECT_TRUE(!ink::should_defer_for_active_prefill(
        true, false, false, false, 2048, 0, 512, 30000, 30000));
}

static void test_server_shared_prefix_admission_and_leader_cancel() {
    struct SharedPrefixModel : cov::ScriptedModel {
        std::atomic<int> restore_calls{0};
        std::atomic<int> save_calls{0};
        std::atomic<int> prefill_calls{0};
        std::atomic<bool> gate_first_prefill{false};
        std::mutex gate_mu;
        std::condition_variable gate_cv;
        bool gate_entered = false;
        bool gate_release = false;

        void arm_gate() {
            std::lock_guard<std::mutex> lk(gate_mu);
            gate_entered = false;
            gate_release = false;
            gate_first_prefill.store(true, std::memory_order_release);
        }
        void wait_gate_entered() {
            std::unique_lock<std::mutex> lk(gate_mu);
            gate_cv.wait_for(lk, std::chrono::seconds(5), [&]() { return gate_entered; });
        }
        void release_gate() {
            {
                std::lock_guard<std::mutex> lk(gate_mu);
                gate_release = true;
            }
            gate_cv.notify_all();
        }
        void maybe_wait_gate() {
            if (gate_first_prefill.exchange(false, std::memory_order_acq_rel)) {
                std::unique_lock<std::mutex> lk(gate_mu);
                gate_entered = true;
                gate_cv.notify_all();
                gate_cv.wait_for(lk, std::chrono::seconds(5), [&]() { return gate_release; });
            }
        }
        void forward_prefill_only(const int32_t* toks, int T, int start_pos, int slot_id = 0) {
            prefill_calls.fetch_add(1, std::memory_order_relaxed);
            maybe_wait_gate();
            note_prefill(slot_id, start_pos + T);
            (void)toks;
        }
        int32_t forward_and_greedy(const int32_t* toks, int T, int start_pos, int slot_id = 0) {
            if (T > 1) {
                prefill_calls.fetch_add(1, std::memory_order_relaxed);
                maybe_wait_gate();
            }
            return cov::ScriptedModel::forward_and_greedy(toks, T, start_pos, slot_id);
        }
        void save_boundary_snapshot(int slot_id, int snap_id) {
            save_calls.fetch_add(1, std::memory_order_relaxed);
            cov::ScriptedModel::save_boundary_snapshot(slot_id, snap_id);
        }
        bool restore_boundary_snapshot_checked(int slot_id, int snap_id) {
            restore_calls.fetch_add(1, std::memory_order_relaxed);
            cov::ScriptedModel::restore_boundary_snapshot(slot_id, snap_id);
            return true;
        }
    };

    const std::string gguf_path = e7::tmp_path("v1_shared_prefix_test.gguf");
    e7::TinySpec spec;
    e7::build_tiny_gguf(spec, gguf_path);
    SharedPrefixModel model;
    model.quiet = true;
    model.load(gguf_path, 8192, 256, 4);
    std::remove(gguf_path.c_str());
    model.num_kv_blocks = 256;
    model.num_snapshots = 16;

    auto& fx = cov::server_fixture();
    model.set_script({fx.tok->eos_id});
    ink::OpenAIServer<SharedPrefixModel> srv(model, *fx.tok, "shared-prefix-model", 0);
    std::thread srv_t([&]() { srv.run(); });
    for (int i = 0; i < 100 && srv.bound_port() == 0; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    int port = srv.bound_port();
    EXPECT_TRUE(port > 0);

    auto send_raw_post = [&](const std::string& body) -> ink::socket_t {
        std::string req = "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: " +
                          std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body;
        ink::socket_t fd = ::socket(AF_INET, SOCK_STREAM, 0);
        sockaddr_in ca{};
        ca.sin_family = AF_INET;
        ca.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        ca.sin_port = htons(static_cast<uint16_t>(port));
        if (::connect(fd, reinterpret_cast<sockaddr*>(&ca), sizeof(ca)) != 0) {
            ink::win32::close_socket(fd);
            return ink::kInvalidSocket;
        }
        (void)::send(fd, req.data(), static_cast<int>(req.size()), 0);
        return fd;
    };

    auto make_long_prompt = [](const std::string& tag, int words) {
        std::string s;
        s.reserve((size_t)words * 6u);
        for (int i = 0; i < words; ++i) {
            s += tag;
            s += " ";
        }
        return s;
    };

    const std::string prefix_a = make_long_prompt("alpha", 450);
    model.arm_gate();
    cov::HttpResp r_leader_a, r_follower_a;
    std::thread tl_a([&]() {
        r_leader_a = cov::http_req(port, "POST", "/v1/chat/completions",
                                   cov::chat_body(prefix_a + "tail_one", "\"temperature\":0.0,\"max_tokens\":2"));
    });
    model.wait_gate_entered();
    std::thread tf_a([&]() {
        r_follower_a = cov::http_req(port, "POST", "/v1/chat/completions",
                                     cov::chat_body(prefix_a + "tail_two", "\"temperature\":0.0,\"max_tokens\":2"));
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(40));
    model.release_gate();
    tl_a.join();
    tf_a.join();
    EXPECT_EQ(r_leader_a.status, 200);
    EXPECT_EQ(r_follower_a.status, 200);
    EXPECT_TRUE(model.save_calls.load() > 0);
    EXPECT_TRUE(model.restore_calls.load() > 0);

    const std::string prefix_b = make_long_prompt("bravo", 450);
    model.arm_gate();
    ink::socket_t leader_sock = send_raw_post(
        cov::chat_body(prefix_b + "lead_cancel", "\"temperature\":0.0,\"max_tokens\":2,\"stream\":true"));
    EXPECT_TRUE(leader_sock != ink::kInvalidSocket);
    model.wait_gate_entered();
    cov::HttpResp r_follower_b;
    std::thread tf_b([&]() {
        r_follower_b = cov::http_req(port, "POST", "/v1/chat/completions",
                                     cov::chat_body(prefix_b + "follow_after_cancel", "\"temperature\":0.0,\"max_tokens\":2"));
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(40));
    v1_force_rst_close(leader_sock);
    model.release_gate();
    tf_b.join();
    EXPECT_EQ(r_follower_b.status, 200);

    const std::string prefix_c = make_long_prompt("charlie", 450);
    model.arm_gate();
    cov::HttpResp r_leader_c;
    std::thread tl_c([&]() {
        r_leader_c = cov::http_req(port, "POST", "/v1/chat/completions",
                                   cov::chat_body(prefix_c + "lead_ok", "\"temperature\":0.0,\"max_tokens\":2"));
    });
    model.wait_gate_entered();
    ink::socket_t follower_sock = send_raw_post(
        cov::chat_body(prefix_c + "follow_cancel", "\"temperature\":0.0,\"max_tokens\":2,\"stream\":true"));
    EXPECT_TRUE(follower_sock != ink::kInvalidSocket);
    std::this_thread::sleep_for(std::chrono::milliseconds(40));
    v1_force_rst_close(follower_sock);
    std::this_thread::sleep_for(std::chrono::milliseconds(40));
    model.release_gate();
    tl_c.join();
    EXPECT_EQ(r_leader_c.status, 200);

    auto r_health = cov::http_req(port, "POST", "/v1/chat/completions",
                                  cov::chat_body("health_check", "\"temperature\":0.0,\"max_tokens\":2"));
    EXPECT_EQ(r_health.status, 200);

    srv.request_graceful_shutdown("test done");
    srv_t.join();
}
