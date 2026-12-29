#pragma once
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <string>

namespace ink {

struct AdaptiveDraftKConfig {
    int max_k = 5;
    double ema_alpha = 0.20;
    double pause_mean_a = 0.85;
    double medium_mean_a = 1.60;
    double high_mean_a = 2.60;
    int min_rounds_before_pause = 3;
    int pause_cooldown = 16;
    int probe_k = 2;
};

inline bool adaptive_draft_k_parse_env(const char* raw) {
    if (raw == nullptr || raw[0] == '\0') return true;
    std::string s;
    for (const char* p = raw; *p != '\0'; ++p) {
        s.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(*p))));
    }
    if (s == "0" || s == "false" || s == "off" || s == "no" || s == "disable" || s == "disabled") {
        return false;
    }
    return true;
}

inline bool adaptive_draft_k_env_enabled() {
    return adaptive_draft_k_parse_env(std::getenv("WARPGRID_ADAPTIVE_DRAFT_K"));
}

class AdaptiveDraftKGovernor {
public:
    explicit AdaptiveDraftKGovernor(AdaptiveDraftKConfig cfg = {}) : cfg_(cfg) {
        reset(cfg_.max_k);
    }

    void reset(int max_k) {
        cfg_.max_k = std::max(0, max_k);
        rolling_mean_a_ = std::min(static_cast<double>(cfg_.max_k), cfg_.high_mean_a + 0.4);
        rounds_observed_ = 0;
        paused_ = false;
        pause_remaining_ = 0;
        in_probe_ = false;
        current_k_ = cfg_.max_k;
    }

    void set_enabled(bool enabled) {
        enabled_ = enabled;
        if (!enabled_) {
            paused_ = false;
            pause_remaining_ = 0;
            in_probe_ = false;
            current_k_ = cfg_.max_k;
        }
    }

    bool enabled() const { return enabled_; }
    bool is_paused() const { return enabled_ && paused_; }
    double rolling_mean_a() const { return rolling_mean_a_; }
    int rounds_observed() const { return rounds_observed_; }
    int current_k() const { return enabled_ ? (paused_ ? 0 : current_k_) : cfg_.max_k; }

    int effective_k(int requested_k) const {
        const int cap = std::min(std::max(0, requested_k), cfg_.max_k);
        if (cap <= 0) return 0;
        if (!enabled_) return cap;
        if (paused_) return 0;
        return std::clamp(current_k_, 1, cap);
    }

    void observe_spec_round(int verify_k, int accepted) {
        if (!enabled_ || cfg_.max_k <= 0 || verify_k <= 0) return;
        const int clamped_acc = std::clamp(accepted, 0, verify_k);
        ++rounds_observed_;
        if (rounds_observed_ == 1) {
            rolling_mean_a_ = static_cast<double>(clamped_acc);
        } else {
            rolling_mean_a_ = (1.0 - cfg_.ema_alpha) * rolling_mean_a_ +
                              cfg_.ema_alpha * static_cast<double>(clamped_acc);
        }

        if (in_probe_) {
            in_probe_ = false;
            if (clamped_acc == 0 && rolling_mean_a_ < cfg_.pause_mean_a) {
                paused_ = true;
                pause_remaining_ = std::max(1, cfg_.pause_cooldown);
                current_k_ = 0;
                return;
            }
        }

        if (rounds_observed_ >= cfg_.min_rounds_before_pause && rolling_mean_a_ < cfg_.pause_mean_a) {
            paused_ = true;
            pause_remaining_ = std::max(1, cfg_.pause_cooldown);
            current_k_ = 0;
            return;
        }

        paused_ = false;
        if (rolling_mean_a_ >= cfg_.high_mean_a) {
            current_k_ = cfg_.max_k;
        } else if (rolling_mean_a_ >= cfg_.medium_mean_a) {
            current_k_ = std::min(cfg_.max_k, 3);
        } else {
            current_k_ = std::min(cfg_.max_k, 2);
        }
    }

    void observe_plain_step() {
        if (!enabled_ || !paused_ || cfg_.max_k <= 0) return;
        if (pause_remaining_ > 0) --pause_remaining_;
        if (pause_remaining_ <= 0) {
            paused_ = false;
            in_probe_ = true;
            current_k_ = std::clamp(cfg_.probe_k, 1, cfg_.max_k);
        }
    }

private:
    AdaptiveDraftKConfig cfg_{};
    bool enabled_ = true;
    double rolling_mean_a_ = 3.0;
    int rounds_observed_ = 0;
    bool paused_ = false;
    int pause_remaining_ = 0;
    bool in_probe_ = false;
    int current_k_ = 5;
};

}
