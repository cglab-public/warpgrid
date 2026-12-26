static void test_speculative_capabilities_external_dflash2() {
    struct ExternalDFlash2Stub {
        int draft_k = 7;
        int max_batch_tokens = 1024;
        std::string dflash2_dir = "/models/dflash2";
        int max_dspark_slots() const { return 4; }
        int dspark_swa_window() const { return 2048; }
        int dspark_kv_cap() const { return 4096; }
        bool snapshots_include_dspark() const { return false; }
        int max_packed_verify_tokens() const { return 128; }
        ink::ElasticDecodePolicy elastic_decode_policy() const {
            return ink::elastic_policy_for(ink::ElasticModelFamily::Qwen4, true);
        }
    } m;

    const auto caps = ink::speculative_capabilities(m);
    EXPECT_EQ(caps.draft_k, 7);
    EXPECT_EQ(caps.max_dspark_slots, 4);
    EXPECT_EQ(caps.max_batch_tokens, 1024);
    EXPECT_EQ(caps.max_packed_verify_tokens, 128);
    EXPECT_EQ(caps.dspark_swa_window, 2048);
    EXPECT_EQ(caps.dspark_kv_cap, 4096);
    EXPECT_TRUE(caps.has_external_dflash2);
    EXPECT_TRUE(!caps.drafts_all_slots_together);
    EXPECT_TRUE(caps.supports_batched_all_slots());
    EXPECT_TRUE(!caps.snapshots_include_dspark);
    EXPECT_TRUE(!caps.supports_mtp_tap_ring);
    EXPECT_TRUE(!caps.supports_heterogeneous_batch_verify);
    EXPECT_EQ(caps.elastic_policy.max_solo_k, 15);
    EXPECT_TRUE(!caps.elastic_policy.allow_stochastic_batch);
}

static void test_speculative_capabilities_builtin_mtp_and_defaults() {
    struct BuiltinMtpStub {
        int draft_k = 3;
        int max_batch_tokens = 2048;
        std::string dflash2_dir;
        int max_dspark_slots() const { return 8; }
        int dspark_swa_window() const { return 0; }
        bool supports_mtp_tap_ring() const { return true; }
        bool supports_heterogeneous_batch_verify() const { return true; }
    } m;

    const auto caps = ink::speculative_capabilities(m);
    EXPECT_EQ(caps.draft_k, 3);
    EXPECT_EQ(caps.max_dspark_slots, 8);
    EXPECT_EQ(caps.max_packed_verify_tokens, ink::kSampledVerifyMaxRows);
    EXPECT_EQ(caps.dspark_swa_window, 0);
    EXPECT_EQ(caps.dspark_kv_cap, 0);
    EXPECT_TRUE(!caps.has_external_dflash2);
    EXPECT_TRUE(!caps.drafts_all_slots_together);
    EXPECT_TRUE(!caps.supports_batched_all_slots());
    EXPECT_TRUE(caps.snapshots_include_dspark);
    EXPECT_TRUE(caps.supports_mtp_tap_ring);
    EXPECT_TRUE(caps.supports_heterogeneous_batch_verify);
    EXPECT_EQ(caps.elastic_policy.max_batch_k_c4, 2);
}

static void test_speculative_capabilities_in_checkpoint_all_slots_no_c4_regression() {
    struct AllSlotsNoPolicyStub {
        int draft_k = 5;
        int max_batch_tokens = 2048;
        std::string dflash2_dir;
        int max_dspark_slots() const { return 4; }
        int dspark_swa_window() const { return 0; }
        bool drafts_all_slots_together() const { return true; }
    } m;

    const auto caps = ink::speculative_capabilities(m);
    EXPECT_TRUE(!caps.has_external_dflash2);
    EXPECT_TRUE(caps.drafts_all_slots_together);
    EXPECT_TRUE(caps.supports_batched_all_slots());
    EXPECT_TRUE(caps.elastic_policy.max_solo_k >= 5);
    EXPECT_TRUE(caps.elastic_policy.initial_solo_k >= 5);
    EXPECT_TRUE(caps.elastic_policy.max_batch_k_c2 >= 5);
    EXPECT_TRUE(caps.elastic_policy.max_batch_k_c4 >= 5);

    struct AllSlotsExplicitPolicyStub {
        int draft_k = 5;
        int max_batch_tokens = 2048;
        std::string dflash2_dir;
        int max_dspark_slots() const { return 4; }
        bool drafts_all_slots_together() const { return true; }
        ink::ElasticDecodePolicy elastic_decode_policy() const {
            ink::ElasticDecodePolicy p{};
            p.max_solo_k = 5;
            p.initial_solo_k = 4;
            p.max_batch_k_c2 = 4;
            p.max_batch_k_c4 = 3;
            p.max_batch_k_hi = 2;
            p.max_batch_spec_b = 8;
            p.max_total_verify_rows = 64;
            p.allow_stochastic_batch = true;
            p.allow_pause_to_zero = false;
            return p;
        }
    } m_explicit;

    const auto caps_exp = ink::speculative_capabilities(m_explicit);
    EXPECT_EQ(caps_exp.elastic_policy.initial_solo_k, 4);
    EXPECT_EQ(caps_exp.elastic_policy.max_batch_k_c4, 3);
    EXPECT_TRUE(!caps_exp.elastic_policy.allow_pause_to_zero);
}

static void test_plan_batch_spec_step_hy41_dfly_b1_b2_b4_k3_k4_k5() {
    struct Hy41DflyStub {
        int draft_k = 5;
        int max_batch_tokens = 2048;
        std::string dflash2_dir;
        int max_dspark_slots() const { return 4; }
        int dspark_swa_window() const { return 0; }
        bool drafts_all_slots_together() const { return true; }
        int effective_batch_draft_k(int B, int k, bool = false) const {
            if (B <= 0 || k <= 0) return 0;
            return std::min(k, draft_k);
        }
    };

    const int batch_sizes[] = {1, 2, 4};
    const int ks[] = {3, 4, 5};
    for (int k : ks) {
        Hy41DflyStub m;
        m.draft_k = k;
        for (int B : batch_sizes) {
            std::vector<ink::ElasticDecodeController> ctrls(static_cast<size_t>(B));
            std::vector<ink::BatchSpecSlotInput> slots(static_cast<size_t>(B));
            for (int b = 0; b < B; ++b) {
                slots[static_cast<size_t>(b)].slot_id = b;
                slots[static_cast<size_t>(b)].pos = 64 + b * 8;
                slots[static_cast<size_t>(b)].max_tokens = 256;
                slots[static_cast<size_t>(b)].generated = 10;
                slots[static_cast<size_t>(b)].max_seq_len = 8192;
                slots[static_cast<size_t>(b)].temperature = 0.0f;
                slots[static_cast<size_t>(b)].dspark_ready = true;
                slots[static_cast<size_t>(b)].dspark_slot_valid = false;
                slots[static_cast<size_t>(b)].elastic_ctrl = &ctrls[static_cast<size_t>(b)];
            }
            const auto plan = ink::plan_batch_spec_step(m, slots.data(), B);
            EXPECT_TRUE(plan.eligible);
            EXPECT_TRUE(plan.is_df_batch);
            EXPECT_TRUE(!plan.any_stochastic);
            EXPECT_EQ(plan.batch_size, B);
            EXPECT_EQ(plan.batch_k, k);
            EXPECT_EQ(plan.verify_k, k);
            EXPECT_EQ(plan.verify_len, k + 1);
        }
    }
}

static void test_plan_batch_spec_step_external_dflash2_and_slot_sync() {
    struct ExternalDf2Model {
        int draft_k = 5;
        int max_batch_tokens = 2048;
        std::string dflash2_dir = "/tmp/df2";
        int max_dspark_slots() const { return 4; }
        int dspark_swa_window() const { return 2048; }
        ink::ElasticDecodePolicy elastic_decode_policy() const {
            return ink::elastic_policy_for(ink::ElasticModelFamily::Qwen4, true);
        }
    } m;

    ink::ElasticDecodeController ctrls[2];
    ink::BatchSpecSlotInput slots[2];
    for (int b = 0; b < 2; ++b) {
        slots[b].slot_id = b;
        slots[b].pos = 128;
        slots[b].max_tokens = 256;
        slots[b].generated = 0;
        slots[b].max_seq_len = 4096;
        slots[b].temperature = 0.0f;
        slots[b].dspark_ready = true;
        slots[b].dspark_slot_valid = true;
        slots[b].dspark_slot_written = 128;
        slots[b].elastic_ctrl = &ctrls[b];
    }

    const auto ok_plan = ink::plan_batch_spec_step(m, slots, 2);
    EXPECT_TRUE(ok_plan.eligible);
    EXPECT_TRUE(ok_plan.is_df_batch);
    EXPECT_EQ(ok_plan.batch_k, 3);
    EXPECT_EQ(ok_plan.verify_len, 4);

    slots[1].dspark_slot_written = 127;
    const auto stale_plan = ink::plan_batch_spec_step(m, slots, 2);
    EXPECT_TRUE(!stale_plan.eligible);
    EXPECT_EQ(stale_plan.batch_k, 0);

    slots[1].dspark_slot_written = 128;
    slots[1].dspark_slot_valid = false;
    const auto invalid_plan = ink::plan_batch_spec_step(m, slots, 2);
    EXPECT_TRUE(!invalid_plan.eligible);
}

static void test_plan_batch_spec_step_stochastic_grammar_thinking_fallback() {
    struct GreedyBatchOnlyModel {
        int draft_k = 4;
        int max_batch_tokens = 2048;
        std::string dflash2_dir = "/tmp/df2";
        int max_dspark_slots() const { return 4; }
        ink::ElasticDecodePolicy elastic_decode_policy() const {
            return ink::elastic_policy_for(ink::ElasticModelFamily::Qwen4, true);
        }
    } m;

    auto make_slot = [](int sid, ink::ElasticDecodeController* ctrl) {
        ink::BatchSpecSlotInput s{};
        s.slot_id = sid;
        s.pos = 32;
        s.max_tokens = 128;
        s.generated = 0;
        s.max_seq_len = 2048;
        s.temperature = 0.0f;
        s.dspark_ready = true;
        s.dspark_slot_valid = true;
        s.dspark_slot_written = 32;
        s.elastic_ctrl = ctrl;
        return s;
    };

    {
        ink::ElasticDecodeController c0, c1;
        ink::BatchSpecSlotInput s[2] = {make_slot(0, &c0), make_slot(1, &c1)};
        s[1].temperature = 0.7f;
        const auto p = ink::plan_batch_spec_step(m, s, 2);
        EXPECT_TRUE(p.any_stochastic);
        EXPECT_TRUE(!p.eligible);
    }

    {
        ink::ElasticDecodeController c0;
        ink::BatchSpecSlotInput s[1] = {make_slot(0, &c0)};
        s[0].temperature = 0.7f;
        const auto p = ink::plan_batch_spec_step(m, s, 1);
        EXPECT_TRUE(p.any_stochastic);
        EXPECT_TRUE(p.eligible);
        EXPECT_EQ(p.batch_k, 4);
    }

    {
        ink::ElasticDecodeController c0, c1;
        ink::BatchSpecSlotInput s[2] = {make_slot(0, &c0), make_slot(1, &c1)};
        s[0].think_may_trigger = true;
        const auto p = ink::plan_batch_spec_step(m, s, 2);
        EXPECT_TRUE(p.any_stochastic);
        EXPECT_TRUE(!p.eligible);
    }

    {
        ink::ElasticDecodeController c0, c1;
        ink::BatchSpecSlotInput s[2] = {make_slot(0, &c0), make_slot(1, &c1)};
        s[1].grammar_constraining = true;
        const auto p = ink::plan_batch_spec_step(m, s, 2);
        EXPECT_TRUE(!p.eligible);
    }

    {
        ink::ElasticDecodeController c0;
        ink::BatchSpecSlotInput s[1] = {make_slot(0, &c0)};
        s[0].cancelled = true;
        const auto p = ink::plan_batch_spec_step(m, s, 1);
        EXPECT_TRUE(!p.eligible);
    }

    {
        struct TwoArgCapModel {
            int draft_k = 5;
            int max_batch_tokens = 2048;
            std::string dflash2_dir;
            int max_dspark_slots() const { return 4; }
            int effective_batch_draft_k(int B, int k) const { return (B > 1) ? std::min(k, 2) : k; }
        } m2;
        ink::ElasticDecodeController c0, c1;
        ink::BatchSpecSlotInput s[2] = {make_slot(0, &c0), make_slot(1, &c1)};
        const auto p = ink::plan_batch_spec_step(m2, s, 2);
        EXPECT_TRUE(p.eligible);
        EXPECT_EQ(p.batch_k, 2);
    }

    {
        ink::ElasticDecodeController c0;
        ink::BatchSpecSlotInput s[1] = {make_slot(0, &c0)};
        const auto p = ink::plan_batch_spec_step(m, s, 1, ink::kMaxDFlash2Slots, 2);
        EXPECT_TRUE(!p.eligible);
    }
}

static void test_commit_dspark_context_compat_dispatch() {
    struct FourArgModel {
        int count = -1;
        int pos = -1;
        int slot = -1;
        int aux = -1;
        void commit_dspark_context(int c, int p, int s, int a) {
            count = c;
            pos = p;
            slot = s;
            aux = a;
        }
        int rb_len = -1;
        int rb_slot = -1;
        void rollback_conv_states(int len, int s) {
            rb_len = len;
            rb_slot = s;
        }
        int verify_slot = -1;
        void forward_verify_greedy(const int32_t*, int, int, int32_t*, int s) {
            verify_slot = s;
        }
    } m4;

    ink::commit_dspark_context_compat(m4, 3, 42, 2, 7);
    EXPECT_EQ(m4.count, 3);
    EXPECT_EQ(m4.pos, 42);
    EXPECT_EQ(m4.slot, 2);
    EXPECT_EQ(m4.aux, 7);
    ink::rollback_conv_states_compat(m4, 2, 3);
    EXPECT_EQ(m4.rb_len, 2);
    EXPECT_EQ(m4.rb_slot, 3);
    int32_t dummy_in[2] = {1, 2};
    int32_t dummy_out[2] = {0, 0};
    ink::forward_verify_greedy_compat(m4, dummy_in, 2, 10, dummy_out, 5);
    EXPECT_EQ(m4.verify_slot, 5);

    struct ThreeArgModel {
        int count = -1;
        int pos = -1;
        int slot = -1;
        void commit_dspark_context(int c, int p, int s) {
            count = c;
            pos = p;
            slot = s;
        }
    } m3;

    ink::commit_dspark_context_compat(m3, 4, 100, 1, 9);
    EXPECT_EQ(m3.count, 4);
    EXPECT_EQ(m3.pos, 100);
    EXPECT_EQ(m3.slot, 1);

    struct TwoArgModel {
        int count = -1;
        int pos = -1;
        void commit_dspark_context(int c, int p) {
            count = c;
            pos = p;
        }
        int rb_len = -1;
        void rollback_conv_states(int len) {
            rb_len = len;
        }
        bool verify_called = false;
        void forward_verify_greedy(const int32_t*, int, int, int32_t*) {
            verify_called = true;
        }
    } m2;

    ink::commit_dspark_context_compat(m2, 5, 200, 3, 11);
    EXPECT_EQ(m2.count, 5);
    EXPECT_EQ(m2.pos, 200);
    ink::rollback_conv_states_compat(m2, 4, 2);
    EXPECT_EQ(m2.rb_len, 4);
    ink::forward_verify_greedy_compat(m2, dummy_in, 2, 10, dummy_out, 3);
    EXPECT_TRUE(m2.verify_called);
}

static void test_spec_accept_grammar_trigger_and_prefill_commit_helpers() {
    const int32_t drafts[4] = {10, 20, 30, 40};
    const int32_t verify_partial[5] = {10, 20, 99, 40, 50};
    const auto r_part = ink::evaluate_greedy_spec_accept(drafts, verify_partial, 4, 10);
    EXPECT_EQ(r_part.accepted, 2);
    EXPECT_EQ(r_part.next_token, 99);
    EXPECT_EQ(r_part.emitted, 3);
    EXPECT_TRUE(r_part.needs_rollback);

    const int32_t verify_full[5] = {10, 20, 30, 40, 77};
    const auto r_full = ink::evaluate_greedy_spec_accept(drafts, verify_full, 4, 10);
    EXPECT_EQ(r_full.accepted, 4);
    EXPECT_EQ(r_full.next_token, 77);
    EXPECT_EQ(r_full.emitted, 5);
    EXPECT_TRUE(!r_full.needs_rollback);

    const auto r_clamped = ink::evaluate_greedy_spec_accept(drafts, verify_full, 4, 2);
    EXPECT_EQ(r_clamped.accepted, 4);
    EXPECT_EQ(r_clamped.emitted, 2);
    EXPECT_TRUE(r_clamped.needs_rollback);

    ink::SpecVerifyResult sr{};
    sr.accepted = 3;
    sr.next_token = 88;
    const auto r_samp = ink::evaluate_sampled_spec_accept(sr, 3, 10);
    EXPECT_EQ(r_samp.accepted, 3);
    EXPECT_EQ(r_samp.next_token, 88);
    EXPECT_EQ(r_samp.emitted, 4);
    EXPECT_TRUE(!r_samp.needs_rollback);

    EXPECT_TRUE(ink::drafts_hit_grammar_trigger(7, drafts, 4, 7, true));
    EXPECT_TRUE(!ink::drafts_hit_grammar_trigger(7, drafts, 4, 7, false));
    EXPECT_TRUE(ink::drafts_hit_grammar_trigger(7, drafts, 4, 30, true));
    EXPECT_TRUE(!ink::drafts_hit_grammar_trigger(7, drafts, 4, 99, true));

    const auto w_no_swa = ink::plan_dspark_prefill_commit(0, 64, 512, 0);
    EXPECT_TRUE(w_no_swa.should_commit);
    EXPECT_EQ(w_no_swa.skip, 0);
    EXPECT_EQ(w_no_swa.commit_count, 64);
    EXPECT_EQ(w_no_swa.commit_start_pos, 0);

    const auto w_before = ink::plan_dspark_prefill_commit(0, 64, 1000, 256);
    EXPECT_TRUE(!w_before.should_commit);

    const auto w_straddle = ink::plan_dspark_prefill_commit(700, 100, 1000, 256);
    EXPECT_TRUE(w_straddle.should_commit);
    EXPECT_EQ(w_straddle.skip, 44);
    EXPECT_EQ(w_straddle.commit_count, 56);
    EXPECT_EQ(w_straddle.commit_start_pos, 744);
}
