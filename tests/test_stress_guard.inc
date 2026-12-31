    run_test("stress_guard_disabled_by_default_noop", []() {
        int temp_calls = 0;
        int mem_calls = 0;
        ink::StressGuardConfig cfg{};
        EXPECT_TRUE(!cfg.enabled());
        ink::StressGuard guard(
            cfg,
            [&]() -> double { ++temp_calls; return 99.0; },
            [&]() -> double { ++mem_calls; return 0.1; });
        EXPECT_TRUE(!guard.enabled());
        guard.start();
        guard.poll_once();
        EXPECT_EQ(temp_calls, 0);
        EXPECT_EQ(mem_calls, 0);
        EXPECT_TRUE(!guard.throttled());
        EXPECT_TRUE(!guard.thermal_throttled());
        EXPECT_TRUE(!guard.mem_throttled());
        EXPECT_EQ(guard.effective_prefill_chunk(2048), 2048);
        EXPECT_EQ(guard.effective_prefill_chunk(512), 512);
        EXPECT_TRUE(guard.allow_slot_admission(0));
        EXPECT_TRUE(guard.allow_slot_admission(4));
        const auto snap = guard.snapshot();
        EXPECT_TRUE(!snap.enabled);
        EXPECT_TRUE(!snap.throttled);
        EXPECT_EQ(snap.thermal_events, 0ull);
        EXPECT_EQ(snap.mem_events, 0ull);
        guard.stop();
    });

    run_test("stress_guard_thermal_hysteresis_and_chunk_stepdown", []() {
        double fake_temp = 75.0;
        ink::StressGuardConfig cfg{};
        cfg.max_temp_c = 85.0;
        cfg.thermal_hysteresis_c = 5.0;
        cfg.thermal_cooldown_ms = 50;
        ink::StressGuard guard(
            cfg,
            [&]() -> double { return fake_temp; },
            []() -> double { return 64.0; });
        EXPECT_TRUE(guard.enabled());

        guard.poll_once();
        EXPECT_TRUE(!guard.thermal_throttled());
        EXPECT_TRUE(!guard.throttled());
        EXPECT_EQ(guard.thermal_events(), 0ull);
        EXPECT_EQ(guard.effective_prefill_chunk(2048), 2048);

        fake_temp = 85.0;
        guard.poll_once();
        EXPECT_TRUE(guard.thermal_throttled());
        EXPECT_TRUE(guard.throttled());
        EXPECT_TRUE(!guard.mem_throttled());
        EXPECT_EQ(guard.thermal_events(), 1ull);
        EXPECT_EQ(guard.effective_prefill_chunk(2048), 1024);
        EXPECT_EQ(guard.effective_prefill_chunk(200), 128);
        EXPECT_EQ(guard.effective_prefill_chunk(64), 64);
        EXPECT_TRUE(guard.allow_slot_admission(3));

        fake_temp = 82.0;
        guard.poll_once();
        EXPECT_TRUE(guard.thermal_throttled());
        EXPECT_EQ(guard.thermal_events(), 1ull);

        fake_temp = 80.0;
        guard.poll_once();
        EXPECT_TRUE(!guard.thermal_throttled());
        EXPECT_TRUE(!guard.throttled());
        EXPECT_EQ(guard.thermal_events(), 1ull);
        EXPECT_EQ(guard.effective_prefill_chunk(2048), 2048);

        fake_temp = 88.0;
        guard.poll_once();
        EXPECT_TRUE(guard.thermal_throttled());
        EXPECT_EQ(guard.thermal_events(), 2ull);

        fake_temp = -1.0;
        guard.poll_once();
        EXPECT_TRUE(guard.thermal_throttled());
        EXPECT_EQ(guard.thermal_events(), 2ull);
    });

    run_test("stress_guard_memory_floor_hysteresis_and_admission_non_deadlock", []() {
        double fake_free_gb = 12.0;
        ink::StressGuardConfig cfg{};
        cfg.min_free_mem_gb = 8.0;
        cfg.mem_hysteresis_gb = 0.5;
        ink::StressGuard guard(
            cfg,
            []() -> double { return 55.0; },
            [&]() -> double { return fake_free_gb; });
        EXPECT_TRUE(guard.enabled());

        int mem_wake_calls = 0;
        guard.set_mem_pressure_callback([&]() { ++mem_wake_calls; });

        guard.poll_once();
        EXPECT_TRUE(!guard.mem_throttled());
        EXPECT_EQ(guard.mem_events(), 0ull);
        EXPECT_EQ(mem_wake_calls, 0);
        EXPECT_TRUE(guard.allow_slot_admission(0));
        EXPECT_TRUE(guard.allow_slot_admission(2));
        EXPECT_EQ(guard.effective_prefill_chunk(2048), 2048);

        fake_free_gb = 8.0;
        guard.poll_once();
        EXPECT_TRUE(guard.mem_throttled());
        EXPECT_TRUE(guard.throttled());
        EXPECT_EQ(guard.mem_events(), 1ull);
        EXPECT_EQ(mem_wake_calls, 1);
        EXPECT_EQ(guard.effective_prefill_chunk(2048), 512);
        EXPECT_EQ(guard.effective_prefill_chunk(200), 128);
        EXPECT_EQ(guard.effective_prefill_chunk(64), 64);
        EXPECT_TRUE(guard.allow_slot_admission(0));
        EXPECT_TRUE(!guard.allow_slot_admission(1));
        EXPECT_TRUE(!guard.allow_slot_admission(3));

        fake_free_gb = 8.3;
        guard.poll_once();
        EXPECT_TRUE(guard.mem_throttled());
        EXPECT_EQ(guard.mem_events(), 1ull);
        EXPECT_EQ(mem_wake_calls, 1);
        EXPECT_TRUE(!guard.allow_slot_admission(1));

        fake_free_gb = 8.5;
        guard.poll_once();
        EXPECT_TRUE(!guard.mem_throttled());
        EXPECT_TRUE(!guard.throttled());
        EXPECT_EQ(guard.mem_events(), 1ull);
        EXPECT_EQ(mem_wake_calls, 1);
        EXPECT_TRUE(guard.allow_slot_admission(2));
        EXPECT_EQ(guard.effective_prefill_chunk(2048), 2048);

        fake_free_gb = 7.5;
        guard.poll_once();
        EXPECT_TRUE(guard.mem_throttled());
        EXPECT_EQ(guard.mem_events(), 2ull);
        EXPECT_EQ(mem_wake_calls, 2);
    });

    run_test("stress_guard_combined_throttling_and_interruptible_cooldown", []() {
        ink::StressGuardConfig cfg{};
        cfg.max_temp_c = 80.0;
        cfg.min_free_mem_gb = 6.0;
        cfg.thermal_cooldown_ms = 500;
        ink::StressGuard guard(
            cfg,
            []() -> double { return 90.0; },
            []() -> double { return 4.0; });
        guard.poll_once();
        EXPECT_TRUE(guard.thermal_throttled());
        EXPECT_TRUE(guard.mem_throttled());
        EXPECT_EQ(guard.effective_prefill_chunk(2048), 512);

        std::atomic<bool> stop_flag{true};
        auto t0 = std::chrono::steady_clock::now();
        guard.cooldown_if_thermal(stop_flag);
        auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - t0).count();
        EXPECT_TRUE(elapsed_ms < 100);
    });

    run_test("stress_guard_background_thread_lifecycle", []() {
        std::atomic<int> polls{0};
        ink::StressGuardConfig cfg{};
        cfg.max_temp_c = 80.0;
        cfg.poll_interval_ms = 15;
        ink::StressGuard guard(
            cfg,
            [&]() -> double {
                polls.fetch_add(1, std::memory_order_relaxed);
                return 85.0;
            },
            []() -> double { return 32.0; });
        guard.start();
        auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        while (!guard.thermal_throttled() && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        EXPECT_TRUE(guard.thermal_throttled());
        EXPECT_TRUE(polls.load(std::memory_order_relaxed) >= 1);
        guard.stop();
        int count_after_stop = polls.load(std::memory_order_relaxed);
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        EXPECT_EQ(polls.load(std::memory_order_relaxed), count_after_stop);
    });

    run_test("stress_guard_toml_config_parsing", []() {
        ink::ParsedConfigFile parsed;
        std::string err;
        const std::string toml =
            "max_temp = 82\n"
            "min_free_mem_gb = 6.5\n"
            "thermal_cooldown_ms = 75\n"
            "ssd_cache = \"/mnt/nvme/wg\"\n"
            "ssd_cache_gb = 16\n"
            "dashboard = true\n";
        EXPECT_TRUE(ink::parse_config_content(toml, "warpgrid.toml", parsed, err));
        EXPECT_TRUE(err.empty());
        EXPECT_EQ(parsed.entries.size(), 6u);
        EXPECT_EQ(parsed.entries[0].key, "max-temp");
        EXPECT_EQ(parsed.entries[0].value, "82");
        EXPECT_EQ(parsed.entries[1].key, "min-free-mem-gb");
        EXPECT_EQ(parsed.entries[1].value, "6.5");
        EXPECT_EQ(parsed.entries[2].key, "thermal-cooldown-ms");
        EXPECT_EQ(parsed.entries[2].value, "75");
        EXPECT_EQ(parsed.entries[3].key, "ssd-cache");
        EXPECT_EQ(parsed.entries[3].value, "/mnt/nvme/wg");
        EXPECT_EQ(parsed.entries[4].key, "ssd-cache-gb");
        EXPECT_EQ(parsed.entries[4].value, "16");
        EXPECT_EQ(parsed.entries[5].key, "dashboard");
        EXPECT_TRUE(parsed.entries[5].is_bool);
        EXPECT_TRUE(parsed.entries[5].bool_val);
    });

    run_test("stress_guard_prometheus_and_dashboard_telemetry", []() {
        ink::StressGuardConfig cfg{};
        cfg.max_temp_c = 80.0;
        cfg.min_free_mem_gb = 8.0;
        cfg.thermal_cooldown_ms = 50;
        ink::StressGuard guard(
            cfg,
            []() -> double { return 84.5; },
            []() -> double { return 5.25; });
        guard.poll_once();

        ink::ServerMetrics metrics("test-model", "metal", 4, 32768, false, false, "v1.0.0");
        metrics.set_stress_guard_sampler([&](ink::StressGuardSnapshot& out) {
            out = guard.snapshot();
            return true;
        });

        const std::string prom = metrics.format_prometheus();
        EXPECT_TRUE(prom.find("warpgrid_stress_throttled 1") != std::string::npos);
        EXPECT_TRUE(prom.find("warpgrid_stress_thermal_active 1") != std::string::npos);
        EXPECT_TRUE(prom.find("warpgrid_stress_mem_active 1") != std::string::npos);
        EXPECT_TRUE(prom.find("warpgrid_stress_temp_celsius 84.5") != std::string::npos);
        EXPECT_TRUE(prom.find("warpgrid_stress_free_mem_gb 5.25") != std::string::npos);
        EXPECT_TRUE(prom.find("warpgrid_stress_thermal_events_total 1") != std::string::npos);
        EXPECT_TRUE(prom.find("warpgrid_stress_mem_events_total 1") != std::string::npos);

        const std::string status_str = metrics.format_status_json();
        auto sj = json::parse(status_str);
        EXPECT_TRUE(sj.contains("stress_guard"));
        EXPECT_TRUE(sj["stress_guard"]["enabled"].as_bool(false));
        EXPECT_TRUE(sj["stress_guard"]["throttled"].as_bool(false));
        EXPECT_TRUE(sj["stress_guard"]["thermal_active"].as_bool(false));
        EXPECT_TRUE(sj["stress_guard"]["mem_active"].as_bool(false));
        EXPECT_EQ(sj["stress_guard"]["thermal_events"].as_int(0), 1);
        EXPECT_EQ(sj["stress_guard"]["mem_events"].as_int(0), 1);

        const std::string html(ink::kDashboardHtml);
        EXPECT_TRUE(html.find("stress-pill") != std::string::npos);
        EXPECT_TRUE(html.find("THROTTLED") != std::string::npos);
    });
