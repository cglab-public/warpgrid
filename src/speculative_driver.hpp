#pragma once
#include "elastic_decode.hpp"
#include "prefix_cache.hpp"
#include "sampling.hpp"
#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstdint>
#include <type_traits>
#include <vector>

namespace ink {

struct SpecCostGovernor {
    double spec_tok_per_ms_ema = 0.0;
    double base_tok_per_ms_ema = 0.0;
    double mean_accepted_ema = 2.0;
    int spec_samples = 0;
    int base_samples = 0;
    int bypassed_steps = 0;
    int probe_interval = 16;
    double alpha = 0.25;
    double min_speedup_ratio = 1.02;
    bool bypassed = false;

    void reset() {
        spec_tok_per_ms_ema = 0.0;
        base_tok_per_ms_ema = 0.0;
        mean_accepted_ema = 2.0;
        spec_samples = 0;
        base_samples = 0;
        bypassed_steps = 0;
        bypassed = false;
    }

    void observe_baseline(double step_ms) {
        if (step_ms <= 0.0) return;
        const double tpm = 1.0 / step_ms;
        base_tok_per_ms_ema = (base_samples == 0) ? tpm : (alpha * tpm + (1.0 - alpha) * base_tok_per_ms_ema);
        ++base_samples;
        if (bypassed) {
            ++bypassed_steps;
            if (bypassed_steps >= probe_interval) {
                bypassed = false;
                bypassed_steps = 0;
            }
        }
    }

    void observe_spec(int emitted_tokens, double step_ms) {
        if (step_ms <= 0.0 || emitted_tokens < 1) return;
        const double tpm = static_cast<double>(emitted_tokens) / step_ms;
        spec_tok_per_ms_ema = (spec_samples == 0) ? tpm : (alpha * tpm + (1.0 - alpha) * spec_tok_per_ms_ema);
        mean_accepted_ema = (spec_samples == 0)
                                ? static_cast<double>(emitted_tokens - 1)
                                : (alpha * static_cast<double>(emitted_tokens - 1) + (1.0 - alpha) * mean_accepted_ema);
        ++spec_samples;
        if (base_samples >= 2 && spec_samples >= 3) {
            if (spec_tok_per_ms_ema < base_tok_per_ms_ema * min_speedup_ratio) {
                bypassed = true;
                bypassed_steps = 0;
            }
        }
    }

    int recommend_k(int max_k) const {
        if (max_k <= 0) return 0;
        if (spec_samples >= 2 && base_samples < 2) return 0;
        if (bypassed) return 0;
        if (spec_samples >= 3 && mean_accepted_ema < 0.75) {
            return std::min(max_k, 2);
        }
        if (spec_samples >= 3 && mean_accepted_ema < 1.5) {
            return std::min(max_k, 4);
        }
        return max_k;
    }
};

inline int64_t aging_adjusted_prefill_score(int64_t remaining_tokens, double wait_ms) {
    int64_t bonus = (wait_ms > 250.0)
        ? static_cast<int64_t>((wait_ms - 250.0) * 16.0)
        : 0;
    return remaining_tokens - bonus;
}

template <typename> struct member_fn_owner;
template <typename C, typename R, typename... A>
struct member_fn_owner<R (C::*)(A...)> { using type = C; };

struct SpeculativeCapabilities {
    int draft_k = 0;
    int max_dspark_slots = 0;
    int max_batch_tokens = 2048;
    int max_packed_verify_tokens = kSampledVerifyMaxRows;
    int dspark_swa_window = 0;
    int dspark_kv_cap = 0;
    bool has_external_dflash2 = false;
    bool has_dspine2 = false;
    bool zero_draft_kv = false;
    bool drafts_all_slots_together = false;
    bool snapshots_include_dspark = true;
    bool supports_mtp_tap_ring = false;
    bool supports_heterogeneous_batch_verify = false;
    ElasticDecodePolicy elastic_policy{};

    bool supports_batched_all_slots() const noexcept {
        return has_external_dflash2 || has_dspine2 || drafts_all_slots_together;
    }
};

template <typename M>
inline SpeculativeCapabilities speculative_capabilities(const M& model) {
    SpeculativeCapabilities caps{};
    if constexpr (requires { model.draft_k; }) {
        caps.draft_k = model.draft_k;
    }
    if constexpr (requires { { model.max_dspark_slots() } -> std::convertible_to<int>; }) {
        caps.max_dspark_slots = model.max_dspark_slots();
    }
    if constexpr (requires { model.max_batch_tokens; }) {
        caps.max_batch_tokens = model.max_batch_tokens;
    }
    if constexpr (requires { { model.max_packed_verify_tokens() } -> std::convertible_to<int>; }) {
        caps.max_packed_verify_tokens = model.max_packed_verify_tokens();
    }
    if constexpr (requires { { model.dspark_swa_window() } -> std::convertible_to<int>; }) {
        caps.dspark_swa_window = model.dspark_swa_window();
    }
    if constexpr (requires { { model.dspark_kv_cap() } -> std::convertible_to<int>; }) {
        caps.dspark_kv_cap = model.dspark_kv_cap();
    } else if constexpr (requires { { model.dspark_kv_capacity() } -> std::convertible_to<int>; }) {
        caps.dspark_kv_cap = model.dspark_kv_capacity();
    }
    if constexpr (requires { model.dflash2_dir.empty(); }) {
        caps.has_external_dflash2 = !model.dflash2_dir.empty();
    }
    if constexpr (requires { model.dspine2_dir.empty(); }) {
        caps.has_dspine2 = !model.dspine2_dir.empty();
    }
    if constexpr (requires { { model.dspine2_zero_draft_kv() } -> std::convertible_to<bool>; }) {
        caps.zero_draft_kv = model.dspine2_zero_draft_kv();
    }
    if constexpr (requires { { model.drafts_all_slots_together() } -> std::convertible_to<bool>; }) {
        caps.drafts_all_slots_together = model.drafts_all_slots_together();
    }
    if constexpr (requires { { model.snapshots_include_dspark() } -> std::convertible_to<bool>; }) {
        caps.snapshots_include_dspark = model.snapshots_include_dspark();
    }
    if constexpr (requires { { model.supports_mtp_tap_ring() } -> std::convertible_to<bool>; }) {
        caps.supports_mtp_tap_ring = model.supports_mtp_tap_ring();
    }
    if constexpr (requires { { model.supports_heterogeneous_batch_verify() } -> std::convertible_to<bool>; }) {
        caps.supports_heterogeneous_batch_verify = model.supports_heterogeneous_batch_verify();
    }
    if constexpr (requires { { model.elastic_decode_policy() } -> std::convertible_to<ElasticDecodePolicy>; }) {
        caps.elastic_policy = model.elastic_decode_policy();
    } else {
        caps.elastic_policy = elastic_policy_for(ElasticModelFamily::GenericGguf, caps.has_external_dflash2);
        if (caps.drafts_all_slots_together && caps.draft_k > 0) {
            caps.elastic_policy.max_solo_k = std::max(caps.elastic_policy.max_solo_k, caps.draft_k);
            caps.elastic_policy.initial_solo_k = std::max(caps.elastic_policy.initial_solo_k, caps.draft_k);
            caps.elastic_policy.max_batch_k_c2 = std::max(caps.elastic_policy.max_batch_k_c2, caps.draft_k);
            caps.elastic_policy.max_batch_k_c4 = std::max(caps.elastic_policy.max_batch_k_c4, caps.draft_k);
        }
    }
    return caps;
}

template <typename M>
inline int apply_pp_spec_gate_compat(M& model, int slot_id, int requested_k) {
    if (requested_k <= 0) return 0;
    if constexpr (requires { model.effective_pp_spec_draft_k(slot_id, requested_k); }) {
        return model.effective_pp_spec_draft_k(slot_id, requested_k);
    }
    return requested_k;
}

template <typename M>
inline int effective_batch_draft_k_compat(
    const M& model, int batch_size, int requested_k, bool any_stochastic = false) {
    if constexpr (requires(const M& m) { m.effective_batch_draft_k(batch_size, requested_k, any_stochastic); }) {
        return model.effective_batch_draft_k(batch_size, requested_k, any_stochastic);
    } else if constexpr (requires(const M& m) { m.effective_batch_draft_k(batch_size, requested_k); }) {
        return model.effective_batch_draft_k(batch_size, requested_k);
    } else {
        (void)model;
        (void)batch_size;
        (void)any_stochastic;
        return requested_k;
    }
}

template <typename M>
inline bool try_draft_tokens_batch_compat(
    M& model, const int32_t* anchors, const int32_t* positions, const int32_t* slots,
    int B, int k, int32_t* out_flat) {
    if constexpr (requires { { model.drafts_all_slots_together() } -> std::convertible_to<bool>; }) {
        if (k <= 0 || !model.drafts_all_slots_together()) return false;
        model.draft_tokens_batch(anchors, positions, slots, B, k, out_flat, nullptr, nullptr);
        return true;
    }
    return false;
}

template <typename M>
inline int try_draft_tokens_compat(
    M& model, int32_t anchor, int pos, int k, int32_t* out_drafts, int slot_id) {
    if constexpr (requires { model.try_draft_tokens(anchor, pos, k, out_drafts, slot_id); }) {
        if constexpr (requires { &M::draft_tokens; &M::try_draft_tokens; }) {
            if constexpr (std::is_same_v<typename member_fn_owner<decltype(&M::draft_tokens)>::type,
                                         typename member_fn_owner<decltype(&M::try_draft_tokens)>::type>) {
                return model.try_draft_tokens(anchor, pos, k, out_drafts, slot_id);
            } else {
                model.draft_tokens(anchor, pos, k, out_drafts, slot_id);
                return k;
            }
        } else {
            return model.try_draft_tokens(anchor, pos, k, out_drafts, slot_id);
        }
    } else {
        model.draft_tokens(anchor, pos, k, out_drafts, slot_id);
        return k;
    }
}

template <typename M>
inline bool try_forward_verify_commit_draft_compat(
    M& model, const int32_t* h_verify_in, int T, int start_pos, int next_B,
    int32_t* h_verify_out, int32_t* h_next_drafts, float* h_next_probs, int slot_id) {
    if constexpr (requires {
        model.forward_verify_commit_draft(
            h_verify_in, T, start_pos, next_B, h_verify_out, h_next_drafts, h_next_probs, slot_id);
    }) {
        return model.forward_verify_commit_draft(
            h_verify_in, T, start_pos, next_B, h_verify_out, h_next_drafts, h_next_probs, slot_id);
    } else {
        (void)model; (void)h_verify_in; (void)T; (void)start_pos; (void)next_B;
        (void)h_verify_out; (void)h_next_drafts; (void)h_next_probs; (void)slot_id;
        return false;
    }
}

template <typename M>
inline void commit_dspark_context_compat(
    M& model, int count, int start_pos, int slot_id = 0, int aux_tok_offset = 0) {
    if constexpr (requires(M& m, int c, int p, int s, int a) {
        m.commit_dspark_context(c, p, s, a);
    }) {
        model.commit_dspark_context(count, start_pos, slot_id, aux_tok_offset);
    } else if constexpr (requires(M& m, int c, int p, int s) {
        m.commit_dspark_context(c, p, s);
    }) {
        (void)aux_tok_offset;
        model.commit_dspark_context(count, start_pos, slot_id);
    } else if constexpr (requires(M& m, int c, int p) {
        m.commit_dspark_context(c, p);
    }) {
        (void)slot_id;
        (void)aux_tok_offset;
        model.commit_dspark_context(count, start_pos);
    }
}

template <typename M>
inline void rollback_conv_states_compat(M& model, int accepted_len, int slot_id = 0) {
    if constexpr (requires(M& m, int len, int s) { m.rollback_conv_states(len, s); }) {
        model.rollback_conv_states(accepted_len, slot_id);
    } else if constexpr (requires(M& m, int len) { m.rollback_conv_states(len); }) {
        (void)slot_id;
        model.rollback_conv_states(accepted_len);
    }
}

template <typename M>
inline void forward_verify_greedy_compat(
    M& model, const int32_t* h_tokens, int T, int start_pos, int32_t* h_out_tokens, int slot_id = 0) {
    if constexpr (requires(M& m, const int32_t* t, int len, int p, int32_t* out, int s) {
        m.forward_verify_greedy(t, len, p, out, s);
    }) {
        model.forward_verify_greedy(h_tokens, T, start_pos, h_out_tokens, slot_id);
    } else {
        (void)slot_id;
        model.forward_verify_greedy(h_tokens, T, start_pos, h_out_tokens);
    }
}

template <typename M>
inline bool supports_mtp_tap_ring_compat(const M& model) {
    return speculative_capabilities(model).supports_mtp_tap_ring;
}

template <typename M>
inline bool supports_heterogeneous_batch_verify_compat(const M& model) {
    return speculative_capabilities(model).supports_heterogeneous_batch_verify;
}

template <typename M>
inline int max_packed_verify_tokens_compat(const M& model) {
    return speculative_capabilities(model).max_packed_verify_tokens;
}

template <typename M>
inline ElasticDecodePolicy elastic_decode_policy_compat(const M& model) {
    return speculative_capabilities(model).elastic_policy;
}

struct BatchSpecSlotInput {
    int slot_id = -1;
    int pos = 0;
    int max_tokens = 0;
    int generated = 0;
    int max_seq_len = 0;
    float temperature = 0.0f;
    bool dspark_ready = false;
    bool cancelled = false;
    bool grammar_constraining = false;
    bool dspark_slot_valid = true;
    int dspark_slot_written = 0;
    bool think_may_trigger = false;
    ElasticDecodeController* elastic_ctrl = nullptr;
};

struct BatchSpecStepPlan {
    bool eligible = false;
    bool any_stochastic = false;
    bool is_df_batch = false;
    int batch_size = 0;
    int eff_rem = 0;
    int batch_k = 0;
    int verify_k = 0;
    int verify_len = 1;
};

template <typename M>
inline BatchSpecStepPlan plan_batch_spec_step(
    const M& model,
    const SpeculativeCapabilities& caps,
    const BatchSpecSlotInput* slots,
    int batch_size,
    int max_slots_cap = kMaxDFlash2Slots,
    int max_verify_rows = kSampledVerifyMaxRows,
    const SpecCostGovernor* cost_gov = nullptr) {
    BatchSpecStepPlan plan{};
    plan.batch_size = batch_size;
    if (batch_size <= 0 || !slots || caps.draft_k <= 0 || caps.max_dspark_slots <= 0 || batch_size > max_slots_cap) {
        return plan;
    }

    int min_rem = 1000000;
    int min_ctx_rem = 1000000;
    for (int b = 0; b < batch_size; ++b) {
        const auto& s = slots[b];
        if (s.grammar_constraining ||
            (caps.has_external_dflash2 && (!s.dspark_slot_valid || s.dspark_slot_written != s.pos)) ||
            !can_use_speculative_slot(
                s.dspark_ready, caps.draft_k, s.slot_id, caps.max_dspark_slots, s.cancelled, s.temperature)) {
            return plan;
        }
        if (s.temperature > 0.0f || s.think_may_trigger) {
            plan.any_stochastic = true;
        }
        min_rem = std::min(min_rem, s.max_tokens - s.generated);
        min_ctx_rem = std::min(min_ctx_rem, std::max(0, s.max_seq_len - s.pos - 1));
    }

    plan.eff_rem = std::min((batch_size > 1 && min_rem >= 1) ? caps.draft_k : min_rem, min_ctx_rem);
    plan.is_df_batch = caps.supports_batched_all_slots();
    int batch_k = select_batch_verify_k(
        plan.is_df_batch, batch_size, caps.draft_k, plan.eff_rem, caps.max_batch_tokens);
    batch_k = effective_batch_draft_k_compat(model, batch_size, batch_k, plan.any_stochastic);

    if (batch_k >= 1) {
        int elastic_batch_k = batch_k;
        for (int b = 0; b < batch_size; ++b) {
            const auto& s = slots[b];
            if (s.elastic_ctrl != nullptr) {
                if (!s.elastic_ctrl->configured()) {
                    s.elastic_ctrl->configure(caps.draft_k, caps.elastic_policy);
                }
                const int rem_b = std::max(1, s.max_tokens - s.generated);
                const int ctx_b = std::max(0, s.max_seq_len - s.pos - 1);
                const auto ep = s.elastic_ctrl->plan_width(
                    batch_size, batch_k, rem_b, ctx_b, plan.any_stochastic, caps.max_batch_tokens);
                elastic_batch_k = std::min(elastic_batch_k, ep.width);
            }
        }
        batch_k = elastic_batch_k;
    }

    if (batch_k >= 1 && cost_gov != nullptr) {
        int gov_k = cost_gov->recommend_k(batch_k);
        if (gov_k <= 0) {
            batch_k = 0;
        } else {
            batch_k = std::min(batch_k, gov_k);
        }
    }

    if (batch_k >= 1 && batch_size * (batch_k + 1) <= max_verify_rows) {
        plan.eligible = true;
        plan.batch_k = batch_k;
        plan.verify_k = batch_k;
        plan.verify_len = batch_k + 1;
    }
    return plan;
}

template <typename M>
inline BatchSpecStepPlan plan_batch_spec_step(
    const M& model,
    const BatchSpecSlotInput* slots,
    int batch_size,
    int max_slots_cap = kMaxDFlash2Slots,
    int max_verify_rows = kSampledVerifyMaxRows,
    const SpecCostGovernor* cost_gov = nullptr) {
    return plan_batch_spec_step(
        model, speculative_capabilities(model), slots, batch_size, max_slots_cap, max_verify_rows, cost_gov);
}

struct SpecAcceptOutcome {
    int accepted = 0;
    int32_t next_token = 0;
    int emitted = 1;
    bool needs_rollback = false;
};

inline SpecAcceptOutcome evaluate_greedy_spec_accept(
    const int32_t* drafts, const int32_t* verify_out, int verify_k, int rem_tokens) {
    SpecAcceptOutcome out{};
    int acc = 0;
    for (int j = 0; j < verify_k; ++j) {
        if (verify_out[j] == drafts[j]) ++acc;
        else break;
    }
    out.accepted = acc;
    out.next_token = verify_out[acc];
    out.emitted = std::min(acc + 1, std::max(1, rem_tokens));
    out.needs_rollback = (out.emitted < verify_k + 1);
    return out;
}

inline SpecAcceptOutcome evaluate_sampled_spec_accept(
    const SpecVerifyResult& sr, int verify_k, int rem_tokens) {
    SpecAcceptOutcome out{};
    out.accepted = sr.accepted;
    out.next_token = sr.next_token;
    out.emitted = std::min(sr.accepted + 1, std::max(1, rem_tokens));
    out.needs_rollback = (out.emitted < verify_k + 1);
    return out;
}

inline bool drafts_hit_grammar_trigger(
    int32_t last_tok, const int32_t* drafts, int count, int32_t trigger_tok, bool check_last_tok = true) {
    if (check_last_tok && last_tok == trigger_tok) return true;
    for (int j = 0; j < count; ++j) {
        if (drafts[j] == trigger_tok) return true;
    }
    return false;
}

struct DSparkCommitWindow {
    bool should_commit = false;
    int commit_count = 0;
    int commit_start_pos = 0;
    int skip = 0;
};

inline DSparkCommitWindow plan_dspark_prefill_commit(
    int chunk_start, int chunk_len, int target_end, int swa_window) {
    DSparkCommitWindow w{};
    if (chunk_len <= 0) return w;
    const int tail_start = (swa_window > 0) ? std::max(0, target_end - swa_window) : 0;
    if (chunk_start + chunk_len > tail_start) {
        w.skip = std::max(0, tail_start - chunk_start);
        w.commit_count = chunk_len - w.skip;
        w.commit_start_pos = chunk_start + w.skip;
        w.should_commit = (w.commit_count > 0);
    }
    return w;
}

}
