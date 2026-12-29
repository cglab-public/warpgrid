static void test_main_dispatch_nemochonk_options() {
    auto cuda_dflash = ink::resolve_nemochonk_dispatch(
        ink::DispatchBackend::Cuda, 512, false, 8, false, false, 0,
        "/models/df2", true, "", false, "/tmp/rc");
    EXPECT_EQ(cuda_dflash.prefill_chunk, 2048);
    EXPECT_EQ(cuda_dflash.slots, 8);
    EXPECT_EQ(cuda_dflash.draft_k, 3);
    EXPECT_EQ(cuda_dflash.dflash2_dir, std::string("/models/df2"));
    EXPECT_EQ(cuda_dflash.mtp_model_dir, std::string(""));
    EXPECT_EQ(cuda_dflash.rank_cache_dir, std::string("/tmp/rc"));

    auto cuda_mtp = ink::resolve_nemochonk_dispatch(
        ink::DispatchBackend::Cuda, 1024, true, 8, false, true, 0,
        "/models/mtp", false, "", false, "/tmp/rc");
    EXPECT_EQ(cuda_mtp.prefill_chunk, 1024);
    EXPECT_EQ(cuda_mtp.slots, 1);
    EXPECT_EQ(cuda_mtp.draft_k, 3);
    EXPECT_EQ(cuda_mtp.dflash2_dir, std::string(""));
    EXPECT_EQ(cuda_mtp.mtp_model_dir, std::string("/models/mtp"));
    EXPECT_EQ(cuda_mtp.rank_cache_dir, std::string("/tmp/rc"));

    auto metal_bench = ink::resolve_nemochonk_dispatch(
        ink::DispatchBackend::Metal, 512, false, 4, true, true, 5,
        "/models/df2", false, "", false, "/tmp/rc");
    EXPECT_EQ(metal_bench.prefill_chunk, 1024);
    EXPECT_EQ(metal_bench.slots, 4);
    EXPECT_EQ(metal_bench.draft_k, 5);
    EXPECT_EQ(metal_bench.dflash2_dir, std::string("/models/df2"));
    EXPECT_EQ(metal_bench.mtp_model_dir, std::string(""));
    EXPECT_EQ(metal_bench.rank_cache_dir, std::string("/tmp/rc"));

    auto rocm_plain = ink::resolve_nemochonk_dispatch(
        ink::DispatchBackend::Rocm, 512, false, 4, false, false, 0,
        "", false, "", false, "/tmp/rc");
    EXPECT_EQ(rocm_plain.prefill_chunk, 2048);
    EXPECT_EQ(rocm_plain.slots, 4);
    EXPECT_EQ(rocm_plain.draft_k, 0);
    EXPECT_EQ(rocm_plain.rank_cache_dir, std::string(""));

    auto rocm_mtp_tree = ink::resolve_nemochonk_dispatch(
        ink::DispatchBackend::Rocm, 512, false, 4, false, false, 0,
        "", false, "", true, "/tmp/rc");
    EXPECT_EQ(rocm_mtp_tree.draft_k, 3);
}

static void test_main_dispatch_muse_glimmer_options() {
    auto cuda_df2 = ink::resolve_muse_glimmer_dispatch(
        ink::DispatchBackend::Cuda, 512, false, false, 0, 0,
        "/models/df2", false, false, 16);
    EXPECT_EQ(cuda_df2.prefill_chunk, 2048);
    EXPECT_EQ(cuda_df2.draft_k, 3);
    EXPECT_TRUE(cuda_df2.use_cuda_graph);
    EXPECT_TRUE(!cuda_df2.use_hip_graph);

    auto rocm_ngram = ink::resolve_muse_glimmer_dispatch(
        ink::DispatchBackend::Rocm, 1024, true, false, 0, 0,
        "", true, true, 16);
    EXPECT_EQ(rocm_ngram.prefill_chunk, 1024);
    EXPECT_EQ(rocm_ngram.draft_k, 5);
    EXPECT_TRUE(!rocm_ngram.use_cuda_graph);
    EXPECT_TRUE(!rocm_ngram.use_hip_graph);

    auto rocm_graph_on = ink::resolve_muse_glimmer_dispatch(
        ink::DispatchBackend::Rocm, 512, false, false, 0, 4,
        "", false, false, 16);
    EXPECT_EQ(rocm_graph_on.draft_k, 4);
    EXPECT_TRUE(rocm_graph_on.use_hip_graph);

    auto metal_serve = ink::resolve_muse_glimmer_dispatch(
        ink::DispatchBackend::Metal, 512, false, false, 0, 0,
        "/models/df2", false, false, 16);
    EXPECT_EQ(metal_serve.prefill_chunk, 2048);
    EXPECT_EQ(metal_serve.draft_k, 15);
    EXPECT_TRUE(!metal_serve.use_cuda_graph);
    EXPECT_TRUE(!metal_serve.use_hip_graph);

    auto metal_serve_clamped = ink::resolve_muse_glimmer_dispatch(
        ink::DispatchBackend::Metal, 512, false, false, 0, 12,
        "", true, false, 16);
    EXPECT_EQ(metal_serve_clamped.draft_k, 7);

    auto metal_bench_unclamped = ink::resolve_muse_glimmer_dispatch(
        ink::DispatchBackend::Metal, 512, false, true, 0, 12,
        "", true, false, 16);
    EXPECT_EQ(metal_bench_unclamped.draft_k, 12);
}

static void test_main_dispatch_server_launch_config() {
    ink::ServerLaunchConfig cfg;
    cfg.served_name = "TestModel";
    cfg.served_name_explicit = true;
    cfg.model_dir = "/tmp/model";
    cfg.bind_host = "0.0.0.0";
    cfg.port = 8099;
    cfg.default_temp = 0.7f;
    cfg.default_top_p = 0.9f;
    cfg.default_top_k = 40;

    cfg.apply_sampling_defaults(false, 1.0f, true, 0.95f, false, 20);
    EXPECT_EQ(cfg.default_temp, 1.0f);
    EXPECT_EQ(cfg.default_top_p, 0.9f);
    EXPECT_EQ(cfg.default_top_k, 20);

    struct DummyModel {};
    struct DummyTok {};
    struct FakeServer {
        std::string name;
        int port = 0;
        float temp = 0.0f;
        float top_p = 0.0f;
        int top_k = 0;
        std::string bind_host;
        std::string display_name;
        bool scout_set = false;
        bool configured = false;
        bool ran = false;

        FakeServer(DummyModel&, DummyTok&, std::string n, int p,
                   std::string, std::string, float t, float tp,
                   bool, bool, int, float, float, float, int, int,
                   bool, std::string, ink::LoopAction, bool, int,
                   int tk, int)
            : name(std::move(n)), port(p), temp(t), top_p(tp), top_k(tk) {}

        void set_bind_host(const std::string& h) { bind_host = h; }
        void set_model_display_name(const std::string& d) { display_name = d; }
        void set_prefill_scout(const ink::PrefillScoutConfig&) { scout_set = true; }
        void stop() {}
        void run() { ran = true; }
        std::vector<std::string> pending_relaunch_argv() const { return {}; }
    };

    DummyModel dm;
    DummyTok dt;
    FakeServer* observed = nullptr;
    ink::run_openai_server<FakeServer>(dm, dt, cfg, [&](FakeServer& s) {
        s.configured = true;
        observed = &s;
    });
    EXPECT_TRUE(observed != nullptr);
    EXPECT_EQ(cfg.port, 8099);

    bool ran_flag = false;
    std::string got_host;
    std::string got_display;
    ink::run_openai_server<FakeServer>(dm, dt, cfg, [&](FakeServer& s) {
        got_host = s.bind_host;
        got_display = s.display_name;
        ran_flag = s.scout_set;
    });
    EXPECT_EQ(got_host, std::string("0.0.0.0"));
    EXPECT_EQ(got_display, std::string("TestModel"));
    EXPECT_TRUE(ran_flag);
}

static void test_main_dispatch_reap_profile_helper() {
    struct MockReapModel {
        bool supported = false;
        int dump_calls = 0;
        bool supports_reap_profile() const { return supported; }
        std::string dump_reap_profile_tsv(bool) {
            ++dump_calls;
            return "layer\texpert\tcount\n0\t1\t42\n";
        }
    };

    const auto tmp_path = std::filesystem::temp_directory_path() / "wg_test_reap_dispatch.tsv";
    std::filesystem::remove(tmp_path);

    MockReapModel m;
    ink::maybe_write_reap_profile(m, tmp_path.string());
    EXPECT_EQ(m.dump_calls, 0);
    EXPECT_TRUE(!std::filesystem::exists(tmp_path));

    m.supported = true;
    ink::maybe_write_reap_profile(m, "");
    EXPECT_EQ(m.dump_calls, 0);

    ink::maybe_write_reap_profile(m, tmp_path.string());
    EXPECT_EQ(m.dump_calls, 1);
    EXPECT_TRUE(std::filesystem::exists(tmp_path));
    std::filesystem::remove(tmp_path);
}

static void test_main_dispatch_model_backend_parity() {
#if defined(WARPGRID_METAL)
    static_assert(std::is_base_of_v<ink::ModelBackend, ink::Hy4FlashModel>);
    static_assert(std::is_base_of_v<ink::ModelBackend, ink::MuseGlimmerModel>);
    static_assert(std::is_same_v<decltype(&ink::MuseGlimmerModel::max_slots), int ink::ModelBackend::*>);
    static_assert(std::is_same_v<decltype(&ink::MuseGlimmerModel::draft_k), int ink::ModelBackend::*>);

    auto check_unambiguous_sampled = [](auto& m) {
        int32_t toks[2] = {1, 2};
        std::mt19937 rng(0);
        (void)m.forward_verify_sampled(toks, 2, 0, 0.7f, 0.9f, rng);
    };
    static_assert(std::is_invocable_v<decltype(check_unambiguous_sampled), ink::MuseGlimmerModel&>);
#if defined(__APPLE__)
    static_assert(std::is_base_of_v<ink::ModelBackend, ink::NemoChonkModel>);
    static_assert(std::is_base_of_v<ink::ModelBackend, ink::Inkling2Model>);
    static_assert(std::is_base_of_v<ink::ModelBackend, ink::Qwen4Model>);
    static_assert(std::is_same_v<decltype(&ink::Inkling2Model::max_slots), int ink::ModelBackend::*>);
    static_assert(std::is_same_v<decltype(&ink::Inkling2Model::draft_k), int ink::ModelBackend::*>);
    static_assert(std::is_same_v<decltype(&ink::Qwen4Model::max_slots), int ink::ModelBackend::*>);
    static_assert(std::is_same_v<decltype(&ink::Qwen4Model::draft_k), int ink::ModelBackend::*>);
    static_assert(std::is_invocable_v<decltype(check_unambiguous_sampled), ink::Inkling2Model&>);
    static_assert(std::is_invocable_v<decltype(check_unambiguous_sampled), ink::Qwen4Model&>);
#endif
#endif
    EXPECT_TRUE(ink::active_dispatch_backend() == ink::DispatchBackend::Metal ||
                ink::active_dispatch_backend() == ink::DispatchBackend::Cuda ||
                ink::active_dispatch_backend() == ink::DispatchBackend::Rocm ||
                ink::active_dispatch_backend() == ink::DispatchBackend::Cpu);
}
