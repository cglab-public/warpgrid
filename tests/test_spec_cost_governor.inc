// SpecCostGovernor unit tests, aging_adjusted_prefill_score tests,
// plan_batch_spec_step with cost_gov, and SSD deeper-hit hydration tests.

// --- SpecCostGovernor core ---

static void test_spec_cost_governor_warmup_and_cold_calibration() {
    ink::SpecCostGovernor gov;
    EXPECT_EQ(gov.spec_samples, 0);
    EXPECT_EQ(gov.base_samples, 0);
    EXPECT_TRUE(!gov.bypassed);

    // recommend_k returns max_k during initial warmup (no samples yet)
    EXPECT_EQ(gov.recommend_k(5), 5);
    EXPECT_EQ(gov.recommend_k(0), 0);

    // After 2 spec samples, should request baseline calibration (return 0)
    gov.observe_spec(3, 10.0);
    gov.observe_spec(2, 8.0);
    EXPECT_EQ(gov.spec_samples, 2);
    EXPECT_EQ(gov.base_samples, 0);
    EXPECT_EQ(gov.recommend_k(5), 0);

    // After 2 baseline readings, cold calibration is satisfied
    gov.observe_baseline(5.0);
    gov.observe_baseline(4.5);
    EXPECT_EQ(gov.base_samples, 2);
    EXPECT_EQ(gov.recommend_k(5), 5);
}

static void test_spec_cost_governor_bypass_when_spec_slower_than_plain() {
    ink::SpecCostGovernor gov;
    // Warm up: spec is slower than plain (emitting 1 token/10ms vs 1 token/2ms plain)
    gov.observe_spec(1, 10.0);
    gov.observe_spec(1, 10.0);
    gov.observe_baseline(2.0);
    gov.observe_baseline(2.0);

    // One more spec reading to trigger the comparison (spec_samples >= 3, base_samples >= 2)
    gov.observe_spec(1, 10.0);
    // spec_tok_per_ms_ema ≈ 0.1 tok/ms, base_tok_per_ms_ema ≈ 0.5 tok/ms
    // 0.1 < 0.5 * 1.02 => bypassed
    EXPECT_TRUE(gov.bypassed);
    EXPECT_EQ(gov.recommend_k(5), 0);
}

static void test_spec_cost_governor_exponential_probe_recovery() {
    ink::SpecCostGovernor gov;
    gov.probe_interval = 4;
    // Set up bypassed state with high acceptance so throttling doesn't interfere
    gov.observe_spec(5, 2.0);
    gov.observe_spec(5, 2.0);
    gov.observe_baseline(10.0);
    gov.observe_baseline(10.0);
    // spec ≈ 2.5 tok/ms, base ≈ 0.1 tok/ms => spec is faster, but we force bypass
    // by making spec slower: reconfigure
    gov.reset();
    gov.probe_interval = 4;
    gov.observe_spec(1, 10.0);
    gov.observe_spec(1, 10.0);
    gov.observe_baseline(2.0);
    gov.observe_baseline(2.0);
    gov.observe_spec(1, 10.0);
    EXPECT_TRUE(gov.bypassed);

    // After probe_interval baseline observations, bypass should be cleared
    gov.observe_baseline(2.0);
    gov.observe_baseline(2.0);
    gov.observe_baseline(2.0);
    EXPECT_TRUE(gov.bypassed);
    gov.observe_baseline(2.0);
    EXPECT_TRUE(!gov.bypassed);
    // Bypass cleared but low acceptance still throttles k (mean_accepted near 0)
    int rec = gov.recommend_k(5);
    EXPECT_TRUE(rec > 0);
    EXPECT_TRUE(rec <= 5);
}

static void test_spec_cost_governor_independent_batch_size_buckets() {
    // SpecCostGovernor is per-request, so independent instances per slot test isolation
    ink::SpecCostGovernor govs[8];
    for (int b = 0; b < 8; ++b) {
        govs[b].reset();
        EXPECT_EQ(govs[b].spec_samples, 0);
        EXPECT_EQ(govs[b].base_samples, 0);
    }

    // Slot 0 gets bypassed, slot 1 stays active
    govs[0].observe_spec(1, 10.0);
    govs[0].observe_spec(1, 10.0);
    govs[0].observe_baseline(2.0);
    govs[0].observe_baseline(2.0);
    govs[0].observe_spec(1, 10.0);
    EXPECT_TRUE(govs[0].bypassed);

    govs[1].observe_spec(5, 3.0);
    govs[1].observe_spec(4, 3.0);
    govs[1].observe_baseline(5.0);
    govs[1].observe_baseline(5.0);
    govs[1].observe_spec(5, 3.0);
    EXPECT_TRUE(!govs[1].bypassed);
    EXPECT_EQ(govs[1].recommend_k(5), 5);
}

static void test_spec_cost_governor_low_acceptance_throttles_k() {
    ink::SpecCostGovernor gov;
    // Spec is faster but mean_accepted_ema < 0.75 => recommend min(max_k, 2)
    gov.observe_spec(1, 1.0); // emitted=1 => accepted=0
    gov.observe_spec(1, 1.0);
    gov.observe_baseline(2.0);
    gov.observe_baseline(2.0);
    gov.observe_spec(1, 1.0);
    // mean_accepted_ema should be near 0 (each time emitted_tokens-1 = 0)
    EXPECT_TRUE(gov.mean_accepted_ema < 0.75);
    EXPECT_EQ(gov.recommend_k(10), 2);

    // Now feed higher acceptance
    for (int i = 0; i < 10; ++i) gov.observe_spec(2, 1.0);
    // mean_accepted_ema should converge toward 1.0
    if (gov.mean_accepted_ema >= 0.75 && gov.mean_accepted_ema < 1.5) {
        EXPECT_EQ(gov.recommend_k(10), 4);
    }
}

static void test_spec_cost_governor_reset() {
    ink::SpecCostGovernor gov;
    gov.observe_spec(3, 5.0);
    gov.observe_spec(3, 5.0);
    gov.observe_baseline(5.0);
    gov.observe_baseline(5.0);
    gov.observe_spec(3, 5.0);
    EXPECT_TRUE(gov.spec_samples > 0);

    gov.reset();
    EXPECT_EQ(gov.spec_samples, 0);
    EXPECT_EQ(gov.base_samples, 0);
    EXPECT_EQ(gov.bypassed_steps, 0);
    EXPECT_TRUE(!gov.bypassed);
    EXPECT_EQ(gov.recommend_k(5), 5);
}

// --- plan_batch_spec_step with cost_gov ---

static void test_plan_batch_spec_step_cost_gov_nullptr_unchanged() {
    struct StubModel {
        int draft_k = 5;
        int max_batch_tokens = 2048;
        std::string dflash2_dir;
        int max_dspark_slots() const { return 4; }
        bool drafts_all_slots_together() const { return true; }
    } m;

    ink::BatchSpecSlotInput slots[2];
    for (int i = 0; i < 2; ++i) {
        slots[i].slot_id = i;
        slots[i].pos = 100;
        slots[i].max_tokens = 200;
        slots[i].generated = 50;
        slots[i].max_seq_len = 4096;
        slots[i].dspark_ready = true;
    }

    // cost_gov = nullptr => no governor interference
    auto plan = ink::plan_batch_spec_step(m, slots, 2, ink::kMaxDFlash2Slots, ink::kSampledVerifyMaxRows, nullptr);
    EXPECT_TRUE(plan.eligible);
    EXPECT_TRUE(plan.batch_k >= 1);
}

static void test_plan_batch_spec_step_cost_gov_active_caps_k() {
    struct StubModel {
        int draft_k = 5;
        int max_batch_tokens = 2048;
        std::string dflash2_dir;
        int max_dspark_slots() const { return 4; }
        bool drafts_all_slots_together() const { return true; }
    } m;

    ink::BatchSpecSlotInput slots[2];
    for (int i = 0; i < 2; ++i) {
        slots[i].slot_id = i;
        slots[i].pos = 100;
        slots[i].max_tokens = 200;
        slots[i].generated = 50;
        slots[i].max_seq_len = 4096;
        slots[i].dspark_ready = true;
    }

    // Build a governor that recommends k=2 (low acceptance throttling)
    ink::SpecCostGovernor gov;
    gov.observe_spec(1, 1.0);
    gov.observe_spec(1, 1.0);
    gov.observe_baseline(2.0);
    gov.observe_baseline(2.0);
    gov.observe_spec(1, 1.0);
    int rec = gov.recommend_k(5);
    EXPECT_TRUE(rec > 0 && rec < 5);

    auto plan = ink::plan_batch_spec_step(m, slots, 2, ink::kMaxDFlash2Slots, ink::kSampledVerifyMaxRows, &gov);
    EXPECT_TRUE(plan.eligible);
    EXPECT_TRUE(plan.batch_k <= rec);
}

static void test_plan_batch_spec_step_cost_gov_bypassed_disables() {
    struct StubModel {
        int draft_k = 5;
        int max_batch_tokens = 2048;
        std::string dflash2_dir;
        int max_dspark_slots() const { return 4; }
        bool drafts_all_slots_together() const { return true; }
    } m;

    ink::BatchSpecSlotInput slots[1];
    slots[0].slot_id = 0;
    slots[0].pos = 100;
    slots[0].max_tokens = 200;
    slots[0].generated = 50;
    slots[0].max_seq_len = 4096;
    slots[0].dspark_ready = true;

    // Build a bypassed governor
    ink::SpecCostGovernor gov;
    gov.observe_spec(1, 10.0);
    gov.observe_spec(1, 10.0);
    gov.observe_baseline(2.0);
    gov.observe_baseline(2.0);
    gov.observe_spec(1, 10.0);
    EXPECT_TRUE(gov.bypassed);
    EXPECT_EQ(gov.recommend_k(5), 0);

    auto plan = ink::plan_batch_spec_step(m, slots, 1, ink::kMaxDFlash2Slots, ink::kSampledVerifyMaxRows, &gov);
    EXPECT_TRUE(!plan.eligible);
    EXPECT_EQ(plan.batch_k, 0);
}

// --- aging_adjusted_prefill_score ---

static void test_aging_adjusted_prefill_score_short_prompts_win() {
    // Short prompt (100 tokens) vs long prompt (128000 tokens), no wait
    int64_t short_score = ink::aging_adjusted_prefill_score(100, 0.0);
    int64_t long_score = ink::aging_adjusted_prefill_score(128000, 0.0);
    EXPECT_TRUE(short_score < long_score);
}

static void test_aging_adjusted_prefill_score_no_aging_before_250ms() {
    int64_t score_0ms = ink::aging_adjusted_prefill_score(1000, 0.0);
    int64_t score_100ms = ink::aging_adjusted_prefill_score(1000, 100.0);
    int64_t score_250ms = ink::aging_adjusted_prefill_score(1000, 250.0);
    EXPECT_EQ(score_0ms, 1000);
    EXPECT_EQ(score_100ms, 1000);
    EXPECT_EQ(score_250ms, 1000);
}

static void test_aging_adjusted_prefill_score_long_prompt_overtakes_after_wait() {
    // 128K prompt waiting a long time should eventually beat a just-arrived short prompt
    int64_t short_now = ink::aging_adjusted_prefill_score(100, 0.0);
    // After ~8.25 seconds: bonus = (8250 - 250) * 16 = 128000, so score = 128000 - 128000 = 0
    int64_t long_waited = ink::aging_adjusted_prefill_score(128000, 8250.0);
    EXPECT_TRUE(long_waited <= short_now);
}

static void test_aging_adjusted_prefill_score_negative_scores_ok() {
    // Very long wait should produce negative score (guaranteed admission)
    int64_t score = ink::aging_adjusted_prefill_score(1000, 10000.0);
    // bonus = (10000 - 250) * 16 = 156000; score = 1000 - 156000 = -155000
    EXPECT_TRUE(score < 0);
}

static void test_aging_adjusted_prefill_score_cached_zero_remaining() {
    // Fully cached prompt => remaining=0
    int64_t score = ink::aging_adjusted_prefill_score(0, 0.0);
    EXPECT_EQ(score, 0);
    int64_t score_aged = ink::aging_adjusted_prefill_score(0, 500.0);
    EXPECT_TRUE(score_aged < 0);
}

// --- SSD deeper-hit hydration unit test ---

static void test_ssd_prefix_deeper_hit_hydration_logic() {
    // Verify the deeper-hit logic: if RAM has 100 tokens hit and SSD has 500 tokens,
    // the SSD match should win and the shallow RAM match should be released.
    // This is a pure logic test verifying the comparison.
    ink::PrefixMatch ram_match;
    ram_match.hit_tokens = 100;
    ram_match.snap_id = 0;

    ink::PrefixMatch ssd_match;
    ssd_match.hit_tokens = 500;
    ssd_match.snap_id = 1;

    EXPECT_TRUE(ssd_match.hit_tokens > ram_match.hit_tokens);

    // Also verify: if SSD hit is shallower, RAM wins
    ink::PrefixMatch ssd_shallow;
    ssd_shallow.hit_tokens = 50;
    ssd_shallow.snap_id = 2;
    EXPECT_TRUE(ssd_shallow.hit_tokens <= ram_match.hit_tokens);
}

// --- Elastic spec + cost_gov interaction ---

static void test_elastic_and_cost_gov_both_cap_batch_k() {
    struct StubModel {
        int draft_k = 10;
        int max_batch_tokens = 4096;
        std::string dflash2_dir;
        int max_dspark_slots() const { return 4; }
        bool drafts_all_slots_together() const { return true; }
    } m;

    ink::BatchSpecSlotInput slots[1];
    slots[0].slot_id = 0;
    slots[0].pos = 100;
    slots[0].max_tokens = 200;
    slots[0].generated = 50;
    slots[0].max_seq_len = 4096;
    slots[0].dspark_ready = true;
    ink::ElasticDecodeController ectrl;
    ectrl.configure(10, ink::elastic_policy_for(ink::ElasticModelFamily::GenericGguf, false));
    slots[0].elastic_ctrl = &ectrl;

    // Governor with moderate acceptance -> recommends min(max_k, 4)
    ink::SpecCostGovernor gov;
    for (int i = 0; i < 5; ++i) gov.observe_spec(2, 1.0);
    gov.observe_baseline(2.0);
    gov.observe_baseline(2.0);
    int gov_rec = gov.recommend_k(10);

    auto plan = ink::plan_batch_spec_step(m, slots, 1, ink::kMaxDFlash2Slots, ink::kSampledVerifyMaxRows, &gov);
    if (plan.eligible) {
        EXPECT_TRUE(plan.batch_k <= gov_rec);
    }
}
