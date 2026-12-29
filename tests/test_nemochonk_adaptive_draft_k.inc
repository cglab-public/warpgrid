#include "models/nemochonk/adaptive_draft_k.hpp"

static void test_nemochonk_adaptive_draft_k_governor() {
    ink::AdaptiveDraftKConfig cfg{};
    cfg.max_k = 5;
    cfg.pause_mean_a = 0.85;
    cfg.medium_mean_a = 1.60;
    cfg.high_mean_a = 2.60;
    cfg.min_rounds_before_pause = 3;
    cfg.pause_cooldown = 4;

    ink::AdaptiveDraftKGovernor gov(cfg);
    assert(gov.effective_k(5) == 5);
    assert(!gov.is_paused());

    for (int i = 0; i < 6; ++i) {
        gov.observe_spec_round(5, 4);
    }
    assert(gov.effective_k(5) == 5);
    assert(gov.rolling_mean_a() >= 2.60);

    for (int i = 0; i < 12; ++i) {
        gov.observe_spec_round(5, 2);
    }
    const int k_prose = gov.effective_k(5);
    assert(k_prose >= 2 && k_prose <= 3);

    for (int i = 0; i < 12; ++i) {
        gov.observe_spec_round(k_prose, 0);
    }
    assert(gov.is_paused());
    assert(gov.effective_k(5) == 0);

    for (int i = 0; i < 3; ++i) {
        gov.observe_plain_step();
        assert(gov.is_paused());
    }
    gov.observe_plain_step();
    assert(!gov.is_paused());
    assert(gov.effective_k(5) >= 2);

    gov.set_enabled(false);
    assert(gov.effective_k(5) == 5);
    assert(!gov.is_paused());
}

static void test_nemochonk_adaptive_draft_k_env_escape_hatch() {
    assert(ink::adaptive_draft_k_parse_env(nullptr) == true);
    assert(ink::adaptive_draft_k_parse_env("") == true);
    assert(ink::adaptive_draft_k_parse_env("1") == true);
    assert(ink::adaptive_draft_k_parse_env("0") == false);
    assert(ink::adaptive_draft_k_parse_env("false") == false);
    assert(ink::adaptive_draft_k_parse_env("off") == false);
}

static void test_nemochonk_elastic_controller_mean_a_governor() {
    auto p = ink::elastic_policy_for(ink::ElasticModelFamily::NemoChonk, true, false);
    p.use_mean_a_governor = true;
    p.max_solo_k = 5;
    p.initial_solo_k = 5;
    ink::ElasticDecodeController ctrl(5, p);

    for (int i = 0; i < 6; ++i) {
        auto plan = ctrl.plan_width(1, 5, 100, 1000, false, 4096);
        assert(plan.width == 5);
        ctrl.observe_spec_round(1, plan.width, 4, 5, 120.0);
    }

    for (int i = 0; i < 16; ++i) {
        auto plan = ctrl.plan_width(1, 5, 100, 1000, true, 4096);
        if (plan.width == 0) break;
        ctrl.observe_spec_round(1, plan.width, 0, 1, 120.0);
    }
    auto paused = ctrl.plan_width(1, 5, 100, 1000, true, 4096);
    assert(paused.width == 0);
    assert(paused.mode == ink::ElasticDecodeMode::Paused);
}
