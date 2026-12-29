#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>
#include "json.hpp"

namespace ink {

struct PapAceConfig {
    bool enabled = false;
    int interval = 64;
    float ce_threshold = 0.20f;
    int max_probe_tokens = 64;
    int top_k_dist = 20;
    bool require_stop = false;
};

struct PapAceTokenDist {
    static constexpr int kMaxTopK = 20;
    int count = 0;
    int32_t ids[kMaxTopK] = {};
    float probs[kMaxTopK] = {};
    float residual = 0.0f;
    float min_prob = 0.0f;
    int32_t argmax_id = -1;
};

struct PapAceProbeResult {
    std::vector<int32_t> tokens;
    std::vector<PapAceTokenDist> dists;
    bool hit_stop = false;
};

inline PapAceConfig clamp_pap_ace_config(PapAceConfig cfg) {
    cfg.interval = std::min(4096, std::max(1, cfg.interval));
    if (!std::isfinite(cfg.ce_threshold)) cfg.ce_threshold = 0.20f;
    cfg.ce_threshold = std::min(10.0f, std::max(0.0f, cfg.ce_threshold));
    cfg.max_probe_tokens = std::min(1024, std::max(1, cfg.max_probe_tokens));
    cfg.top_k_dist = std::min(PapAceTokenDist::kMaxTopK, std::max(1, cfg.top_k_dist));
    return cfg;
}

inline PapAceConfig parse_pap_ace_config(const json::Value& req, const PapAceConfig& defaults) {
    PapAceConfig cfg = clamp_pap_ace_config(defaults);
    if (!req.is_object() || !req.contains("pap_ace")) return cfg;
    const auto& v = req["pap_ace"];
    if (v.is_bool()) {
        cfg.enabled = v.as_bool();
        return clamp_pap_ace_config(cfg);
    }
    if (!v.is_object()) return cfg;
    cfg.enabled = v.contains("enabled") && v["enabled"].is_bool() ? v["enabled"].as_bool() : true;
    if (v.contains("interval") && v["interval"].is_number()) {
        cfg.interval = v["interval"].as_int(cfg.interval);
    }
    if (v.contains("ce_threshold") && v["ce_threshold"].is_number()) {
        cfg.ce_threshold = static_cast<float>(v["ce_threshold"].as_double(cfg.ce_threshold));
    }
    if (v.contains("max_probe_tokens") && v["max_probe_tokens"].is_number()) {
        cfg.max_probe_tokens = v["max_probe_tokens"].as_int(cfg.max_probe_tokens);
    }
    if (v.contains("top_k_dist") && v["top_k_dist"].is_number()) {
        cfg.top_k_dist = v["top_k_dist"].as_int(cfg.top_k_dist);
    }
    if (v.contains("require_stop") && v["require_stop"].is_bool()) {
        cfg.require_stop = v["require_stop"].as_bool();
    }
    return clamp_pap_ace_config(cfg);
}

inline PapAceTokenDist pap_ace_extract_top_k_dist(const float* logits, int vocab_size, int top_k = 20) {
    PapAceTokenDist out{};
    if (!logits || vocab_size <= 0) return out;
    const int k = std::min({PapAceTokenDist::kMaxTopK, std::max(1, top_k), vocab_size});

    float top_vals[PapAceTokenDist::kMaxTopK];
    int32_t top_ids[PapAceTokenDist::kMaxTopK];
    int filled = 0;

    float max_v = -std::numeric_limits<float>::infinity();
    for (int i = 0; i < vocab_size; ++i) {
        const float v = logits[i];
        if (!std::isfinite(v)) continue;
        if (v > max_v) max_v = v;
        if (filled < k || v > top_vals[filled - 1]) {
            int pos = (filled < k) ? filled++ : (filled - 1);
            while (pos > 0 && v > top_vals[pos - 1]) {
                top_vals[pos] = top_vals[pos - 1];
                top_ids[pos] = top_ids[pos - 1];
                --pos;
            }
            top_vals[pos] = v;
            top_ids[pos] = static_cast<int32_t>(i);
        }
    }
    if (filled == 0 || !std::isfinite(max_v)) return out;

    double sum_exp = 0.0;
    for (int i = 0; i < vocab_size; ++i) {
        const float v = logits[i];
        if (!std::isfinite(v)) continue;
        const double diff = static_cast<double>(v) - static_cast<double>(max_v);
        if (diff > -80.0) sum_exp += std::exp(diff);
    }
    if (!(sum_exp > 0.0) || !std::isfinite(sum_exp)) return out;

    double top_sum = 0.0;
    out.count = filled;
    out.argmax_id = top_ids[0];
    for (int i = 0; i < filled; ++i) {
        const double diff = static_cast<double>(top_vals[i]) - static_cast<double>(max_v);
        const double p = (diff > -80.0) ? (std::exp(diff) / sum_exp) : 0.0;
        out.ids[i] = top_ids[i];
        out.probs[i] = static_cast<float>(p);
        top_sum += p;
    }
    out.residual = static_cast<float>(std::max(0.0, 1.0 - top_sum));
    out.min_prob = out.probs[filled - 1];
    return out;
}

inline double pap_ace_token_cross_entropy(const PapAceTokenDist& p, const PapAceTokenDist& q) {
    if (p.count <= 0 || q.count <= 0) return std::numeric_limits<double>::infinity();
    static constexpr double kFloor = 1e-12;
    const double q_floor = std::max(kFloor, static_cast<double>(q.min_prob));
    double ce = 0.0;
    for (int i = 0; i < p.count; ++i) {
        const double pv = static_cast<double>(p.probs[i]);
        if (pv <= 0.0) continue;
        double qv = q_floor;
        for (int j = 0; j < q.count; ++j) {
            if (q.ids[j] == p.ids[i]) {
                qv = std::max(kFloor, static_cast<double>(q.probs[j]));
                break;
            }
        }
        ce -= pv * std::log(qv);
    }
    if (p.residual > 0.0f) {
        ce -= static_cast<double>(p.residual) * std::log(q_floor);
    }
    return std::max(0.0, ce);
}

inline double pap_ace_mean_cross_entropy(
    const std::vector<PapAceTokenDist>& p_seq,
    const std::vector<PapAceTokenDist>& q_seq) {
    if (p_seq.empty() || p_seq.size() != q_seq.size()) {
        return std::numeric_limits<double>::infinity();
    }
    double total = 0.0;
    for (size_t i = 0; i < p_seq.size(); ++i) {
        total += pap_ace_token_cross_entropy(p_seq[i], q_seq[i]);
    }
    return total / static_cast<double>(p_seq.size());
}

struct PapAceTracker {
    PapAceConfig cfg;
    int32_t thinking_id = -1;
    int32_t thinking_end_id = -1;
    bool in_thinking = false;
    int thinking_tokens = 0;
    int next_probe_at = 0;
    bool has_prev = false;
    PapAceProbeResult prev_probe;
    int probes_run = 0;
    bool triggered = false;
    double last_mean_ce = -1.0;
    int stopped_at_thinking_tokens = 0;

    void configure(const PapAceConfig& c, int32_t think_start, int32_t think_end, bool starts_in_thinking) {
        cfg = clamp_pap_ace_config(c);
        thinking_id = think_start;
        thinking_end_id = think_end;
        in_thinking = starts_in_thinking && (thinking_end_id >= 0);
        thinking_tokens = 0;
        next_probe_at = cfg.interval;
        has_prev = false;
        prev_probe = {};
        probes_run = 0;
        triggered = false;
        last_mean_ce = -1.0;
        stopped_at_thinking_tokens = 0;
    }

    void disable() {
        cfg.enabled = false;
    }

    void on_token(int32_t tid) {
        if (!cfg.enabled || thinking_end_id < 0) return;
        if (thinking_id >= 0 && tid == thinking_id) {
            in_thinking = true;
            thinking_tokens = 0;
            next_probe_at = cfg.interval;
            has_prev = false;
            prev_probe = {};
        } else if (tid == thinking_end_id) {
            in_thinking = false;
        } else if (in_thinking) {
            ++thinking_tokens;
        }
    }

    bool should_probe() const {
        return cfg.enabled && !triggered && in_thinking && thinking_end_id >= 0 &&
               thinking_tokens >= next_probe_at;
    }

    bool evaluate_probe(const PapAceProbeResult& cur) {
        ++probes_run;
        next_probe_at = thinking_tokens + cfg.interval;
        if (cur.tokens.empty() || cur.tokens.size() != cur.dists.size() ||
            (cfg.require_stop && !cur.hit_stop)) {
            has_prev = false;
            prev_probe = {};
            last_mean_ce = -1.0;
            return false;
        }
        if (has_prev && prev_probe.tokens == cur.tokens) {
            last_mean_ce = pap_ace_mean_cross_entropy(cur.dists, prev_probe.dists);
            if (std::isfinite(last_mean_ce) && last_mean_ce <= static_cast<double>(cfg.ce_threshold)) {
                triggered = true;
                stopped_at_thinking_tokens = thinking_tokens;
                return true;
            }
        } else {
            last_mean_ce = -1.0;
        }
        prev_probe = cur;
        has_prev = true;
        return false;
    }

    std::string format_header_value() const {
        char buf[128];
        if (triggered) {
            std::snprintf(buf, sizeof(buf), "stopped;probes=%d;ce=%.4f;think=%d",
                          probes_run, last_mean_ce, stopped_at_thinking_tokens);
        } else {
            std::snprintf(buf, sizeof(buf), "continued;probes=%d", probes_run);
        }
        return std::string(buf);
    }
};

}
