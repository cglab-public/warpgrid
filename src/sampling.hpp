#pragma once
#include "json.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <utility>
#include <vector>

namespace ink {

inline constexpr float kDefaultTemperature = 0.6f;
inline constexpr float kDefaultTopP = 0.95f;

struct SamplingParams {
    float temperature = kDefaultTemperature;
    float top_p = kDefaultTopP;
    uint32_t seed = 42;
    int thinking_budget = 0;
};

struct ThinkingBudgetTracker {
    int budget = 0;
    int32_t thinking_id = -1;
    int32_t end_message_id = -1;
    bool in_thinking = false;
    int thinking_tokens = 0;

    void on_token(int32_t tid) {
        if (budget <= 0 || thinking_id < 0 || end_message_id < 0) return;
        if (tid == thinking_id) {
            in_thinking = true;
            thinking_tokens = 0;
        } else if (tid == end_message_id) {
            in_thinking = false;
        } else if (in_thinking) {
            ++thinking_tokens;
        }
    }

    float end_message_bias() const {
        if (budget <= 0 || !in_thinking || thinking_tokens < budget) return 0.0f;
        int past = thinking_tokens - budget;
        return std::min(static_cast<float>(past + 1) * 0.5f, 30.0f);
    }

    bool may_trigger_within(int block_len) const {
        if (budget <= 0 || end_message_id < 0 || block_len <= 0) return false;
        if (in_thinking) return (thinking_tokens + block_len) > budget;
        return block_len > budget;
    }
};

struct SpecVerifyResult {
    int accepted = 0;
    int32_t next_token = 0;
};

inline SamplingParams parse_sampling_params(
    const json::Value& req,
    float default_temp = kDefaultTemperature,
    float default_top_p = kDefaultTopP,
    int default_thinking_budget = 0) {
    SamplingParams p;
    p.temperature = default_temp;
    p.top_p = default_top_p;
    p.thinking_budget = std::max(0, default_thinking_budget);
    if (req.contains("temperature") && req["temperature"].is_number()) {
        p.temperature = (float)req["temperature"].as_double(default_temp);
    }
    if (req.contains("top_p") && req["top_p"].is_number()) {
        p.top_p = (float)req["top_p"].as_double(default_top_p);
    }
    if (req.contains("seed") && req["seed"].is_number()) {
        p.seed = (uint32_t)req["seed"].as_i64(42);
    }
    if (req.contains("thinking_budget") && req["thinking_budget"].is_number()) {
        p.thinking_budget = std::max(0, req["thinking_budget"].as_int(p.thinking_budget));
    } else if (req.contains("thinking") && req["thinking"].is_object() &&
               req["thinking"].contains("budget_tokens") && req["thinking"]["budget_tokens"].is_number()) {
        p.thinking_budget = std::max(0, req["thinking"]["budget_tokens"].as_int(p.thinking_budget));
    }
    return p;
}

inline bool can_use_speculative_slot(
    bool dspark_ready, int draft_k, int slot_id, int max_dspark_slots, bool cancelled, float) {
    return !cancelled && dspark_ready && draft_k > 0 && slot_id >= 0 && slot_id < max_dspark_slots;
}

inline int32_t argmax_token(const float* logits, int vocab_size) {
    if (vocab_size <= 0 || !logits) return 0;
    int32_t best = 0;
    float bv = logits[0];
    for (int i = 1; i < vocab_size; ++i) {
        if (logits[i] > bv) {
            bv = logits[i];
            best = i;
        }
    }
    return best;
}

inline float apply_softcap_scalar(float v, float softcap, float inv_cap) {
    return (softcap > 0.0f) ? (std::tanh(v * inv_cap) * softcap) : v;
}

inline std::vector<std::pair<double, int32_t>> build_filtered_distribution(
    const float* logits, int vocab_size, float temp, float top_p, float softcap = 0.0f,
    int32_t bias_tok = -1, float bias_val = 0.0f) {
    std::vector<std::pair<double, int32_t>> probs;
    if (vocab_size <= 0 || !logits) return probs;
    const bool has_bias = (bias_tok >= 0 && bias_tok < vocab_size && bias_val != 0.0f);
    const float inv_cap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;
    if (temp <= 0.0f) {
        if (!has_bias) {
            probs.push_back({1.0, argmax_token(logits, vocab_size)});
            return probs;
        }
        int32_t best = 0;
        float bv = apply_softcap_scalar(logits[0], softcap, inv_cap) + (0 == bias_tok ? bias_val : 0.0f);
        for (int i = 1; i < vocab_size; ++i) {
            float v = apply_softcap_scalar(logits[i], softcap, inv_cap) + (i == bias_tok ? bias_val : 0.0f);
            if (v > bv) {
                bv = v;
                best = i;
            }
        }
        probs.push_back({1.0, best});
        return probs;
    }

    const float inv_t = 1.0f / temp;
    float max_raw = logits[0];
    for (int i = 1; i < vocab_size; ++i) {
        if (logits[i] > max_raw) max_raw = logits[i];
    }
    float max_l = apply_softcap_scalar(max_raw, softcap, inv_cap);
    if (has_bias) {
        float biased = apply_softcap_scalar(logits[bias_tok], softcap, inv_cap) + bias_val;
        if (biased > max_l) max_l = biased;
    }

    const double prune_eps = (vocab_size > 1024) ? 1e-9 : 0.0;
    probs.reserve(vocab_size > 1024 ? 1024 : (size_t)vocab_size);
    double sum = 0.0;
    for (int i = 0; i < vocab_size; ++i) {
        float v = apply_softcap_scalar(logits[i], softcap, inv_cap);
        if (has_bias && i == bias_tok) v += bias_val;
        double w = std::exp((double)(v - max_l) * (double)inv_t);
        sum += w;
        if (w > prune_eps) {
            probs.push_back({w, i});
        }
    }
    if (probs.empty() || sum <= 0.0) {
        probs.clear();
        probs.push_back({1.0, argmax_token(logits, vocab_size)});
        return probs;
    }

    if (top_p < 1.0f) {
        std::sort(probs.begin(), probs.end(), [](const auto& a, const auto& b) {
            if (a.first != b.first) return a.first > b.first;
            return a.second < b.second;
        });
        size_t cut = 1;
        if (top_p > 0.0f) {
            double cum = 0.0;
            cut = probs.size();
            for (size_t i = 0; i < probs.size(); ++i) {
                cum += probs[i].first / sum;
                if (cum >= (double)top_p) {
                    cut = i + 1;
                    break;
                }
            }
        }
        probs.resize(cut);
        sum = 0.0;
        for (const auto& kv : probs) sum += kv.first;
    }

    const double inv_sum = 1.0 / sum;
    for (auto& kv : probs) kv.first *= inv_sum;
    return probs;
}

inline int32_t sample_from_distribution(
    const std::vector<std::pair<double, int32_t>>& dist, std::mt19937& rng) {
    if (dist.empty()) return 0;
    std::uniform_real_distribution<double> udist(0.0, 1.0);
    double r = udist(rng);
    double acc = 0.0;
    for (const auto& kv : dist) {
        acc += kv.first;
        if (r < acc) return kv.second;
    }
    return dist.back().second;
}

inline int32_t sample_token(
    const float* logits, int vocab_size, float temp, float top_p, std::mt19937& rng,
    float softcap = 0.0f, int32_t bias_tok = -1, float bias_val = 0.0f) {
    if (temp <= 0.0f && !(bias_tok >= 0 && bias_tok < vocab_size && bias_val != 0.0f)) {
        return argmax_token(logits, vocab_size);
    }
    auto dist = build_filtered_distribution(logits, vocab_size, temp, top_p, softcap, bias_tok, bias_val);
    return sample_from_distribution(dist, rng);
}

inline int32_t sample_token(
    const std::vector<float>& logits, float temp, float top_p, std::mt19937& rng,
    float softcap = 0.0f, int32_t bias_tok = -1, float bias_val = 0.0f) {
    return sample_token(logits.data(), (int)logits.size(), temp, top_p, rng, softcap, bias_tok, bias_val);
}

inline double lookup_prob(const std::vector<std::pair<double, int32_t>>& dist, int32_t tid) {
    for (const auto& kv : dist) {
        if (kv.second == tid) return kv.first;
    }
    return 0.0;
}

inline bool speculative_accept_or_resample(
    const std::vector<std::pair<double, int32_t>>& p,
    int32_t draft_tok,
    const std::vector<std::pair<double, int32_t>>* q,
    std::mt19937& rng,
    int32_t& out_token) {
    const double p_x = lookup_prob(p, draft_tok);
    double alpha = 0.0;
    if (!q) {
        alpha = std::min(1.0, std::max(0.0, p_x));
    } else {
        const double q_x = lookup_prob(*q, draft_tok);
        alpha = (q_x > 0.0) ? std::min(1.0, std::max(0.0, p_x / q_x)) : 0.0;
    }

    std::uniform_real_distribution<double> udist(0.0, 1.0);
    if (udist(rng) < alpha) {
        out_token = draft_tok;
        return true;
    }

    std::vector<std::pair<double, int32_t>> residual;
    residual.reserve(p.size());
    double res_sum = 0.0;
    if (!q) {
        for (const auto& kv : p) {
            if (kv.second != draft_tok && kv.first > 0.0) {
                residual.push_back(kv);
                res_sum += kv.first;
            }
        }
    } else {
        for (const auto& kv : p) {
            double w = kv.first - lookup_prob(*q, kv.second);
            if (w > 0.0) {
                residual.push_back({w, kv.second});
                res_sum += w;
            }
        }
    }

    if (res_sum <= 0.0) {
        out_token = draft_tok;
        return false;
    }
    const double inv_sum = 1.0 / res_sum;
    for (auto& kv : residual) kv.first *= inv_sum;
    out_token = sample_from_distribution(residual, rng);
    return false;
}

inline SpecVerifyResult speculative_verify_sequence(
    const float* target_logits,
    int num_draft,
    int vocab_size,
    const int32_t* drafts,
    float temp,
    float top_p,
    std::mt19937& rng,
    float softcap = 0.0f,
    const std::vector<std::vector<std::pair<double, int32_t>>>* draft_dists = nullptr,
    const ThinkingBudgetTracker* think_tracker = nullptr) {
    SpecVerifyResult res;
    ThinkingBudgetTracker local_think = think_tracker ? *think_tracker : ThinkingBudgetTracker{};
    const bool use_think_bias = (local_think.budget > 0 && local_think.end_message_id >= 0);

    if (temp <= 0.0f && !use_think_bias) {
        for (int i = 0; i < num_draft; ++i) {
            int32_t t = argmax_token(target_logits + (size_t)i * (size_t)vocab_size, vocab_size);
            if (t == drafts[i]) {
                ++res.accepted;
            } else {
                res.next_token = t;
                return res;
            }
        }
        res.next_token = argmax_token(target_logits + (size_t)num_draft * (size_t)vocab_size, vocab_size);
        return res;
    }

    for (int i = 0; i < num_draft; ++i) {
        float bval = use_think_bias ? local_think.end_message_bias() : 0.0f;
        int32_t btok = (bval > 0.0f) ? local_think.end_message_id : -1;
        auto p_i = build_filtered_distribution(
            target_logits + (size_t)i * (size_t)vocab_size, vocab_size, temp, top_p, softcap, btok, bval);
        const std::vector<std::pair<double, int32_t>>* q_i =
            (draft_dists && i < (int)draft_dists->size()) ? &(*draft_dists)[i] : nullptr;
        int32_t tok = 0;
        if (speculative_accept_or_resample(p_i, drafts[i], q_i, rng, tok)) {
            ++res.accepted;
            if (use_think_bias) local_think.on_token(drafts[i]);
        } else {
            res.next_token = tok;
            return res;
        }
    }
    float bval_k = use_think_bias ? local_think.end_message_bias() : 0.0f;
    int32_t btok_k = (bval_k > 0.0f) ? local_think.end_message_id : -1;
    auto p_k = build_filtered_distribution(
        target_logits + (size_t)num_draft * (size_t)vocab_size, vocab_size, temp, top_p, softcap, btok_k, bval_k);
    res.next_token = sample_from_distribution(p_k, rng);
    return res;
}

struct LoopDetection {
    bool triggered = false;
    int period = 0;
    int repeats = 0;
};

class RepetitionLoopDetector {
    static constexpr size_t kMaxWindow = 512;
    std::vector<int32_t> hist_;
    size_t head_ = 0;
    size_t count_ = 0;

    int32_t at_rev(size_t rev_idx) const {
        size_t idx = (head_ + kMaxWindow - 1 - rev_idx) % kMaxWindow;
        return hist_[idx];
    }

    static int min_repeats_for_period(int period) {
        if (period == 1) return 64;
        if (period == 2) return 32;
        if (period == 3) return 22;
        if (period <= 8) return 16;
        if (period <= 32) return 10;
        return 6;
    }

public:
    RepetitionLoopDetector() : hist_(kMaxWindow, 0) {}

    LoopDetection push(int32_t tok) {
        hist_[head_] = tok;
        head_ = (head_ + 1) % kMaxWindow;
        if (count_ < kMaxWindow) ++count_;
        if (count_ < 64) return {};

        for (int p = 1; p <= 64; ++p) {
            int need = min_repeats_for_period(p);
            size_t total = static_cast<size_t>(p) * static_cast<size_t>(need);
            if (count_ < total) continue;
            bool match = true;
            for (size_t i = static_cast<size_t>(p); i < total; ++i) {
                if (at_rev(i) != at_rev(i % static_cast<size_t>(p))) {
                    match = false;
                    break;
                }
            }
            if (match) {
                return {true, p, need};
            }
        }
        return {};
    }
};

}
