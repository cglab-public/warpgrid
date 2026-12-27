#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace ink {

struct EditCopyDrafterStats {
    uint64_t lookups = 0;
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t gated_skips = 0;
    uint64_t drafted_tokens = 0;
    uint64_t accepted_tokens = 0;
    uint64_t verify_steps = 0;
};

class EditCopyDrafter {
public:
    static constexpr uint32_t kHashBits = 16;
    static constexpr uint32_t kHashSize = 1u << kHashBits;
    static constexpr uint32_t kHashMask = kHashSize - 1u;
    static constexpr int kMinOrder = 4;
    static constexpr int kMaxOrder = 16;
    static constexpr int kMaxChainWalk = 32;
    static constexpr int kCooldownTokens = 16;
    static constexpr int kProbeK = 2;
    static constexpr int kMinGateSteps = 3;
    static constexpr float kMinAcceptRate = 0.45f;

    EditCopyDrafter() {
        head4_.assign(kHashSize, -1);
    }

    void reset() {
        tokens_.clear();
        prev4_.clear();
        std::fill(head4_.begin(), head4_.end(), -1);
        reset_gate();
    }

    void reset_gate() {
        accept_ema_ = 1.0f;
        steps_ = 0;
        cooldown_ = 0;
        probe_next_ = false;
        last_drafted_ = 0;
    }

    void set_vocab_size(int32_t vocab_size) {
        vocab_size_ = vocab_size;
    }

    size_t size() const { return tokens_.size(); }
    const EditCopyDrafterStats& stats() const { return stats_; }
    void reset_stats() { stats_ = EditCopyDrafterStats{}; }

    void truncate(size_t new_len) {
        if (new_len >= tokens_.size()) return;
        if (new_len == 0) {
            tokens_.clear();
            prev4_.clear();
            std::fill(head4_.begin(), head4_.end(), -1);
            return;
        }
        for (size_t i = tokens_.size(); i > new_len; --i) {
            const size_t pos = i - 1;
            if (pos >= 3) {
                const uint32_t h = hash4(tokens_[pos - 3], tokens_[pos - 2], tokens_[pos - 1], tokens_[pos]);
                if (head4_[h] == static_cast<int32_t>(pos)) {
                    head4_[h] = prev4_[pos];
                }
            }
        }
        tokens_.resize(new_len);
        prev4_.resize(new_len);
    }

    void seed(const int32_t* toks, int count) {
        reset();
        if (toks && count > 0) {
            observe(0, toks, count);
        }
    }

    void observe(int start_pos, const int32_t* toks, int count) {
        if (!toks || count <= 0 || start_pos < 0) return;
        const size_t sp = static_cast<size_t>(start_pos);
        if (sp < tokens_.size()) {
            truncate(sp);
        } else if (sp > tokens_.size()) {
            reset();
            return;
        }
        const size_t needed = tokens_.size() + static_cast<size_t>(count);
        if (tokens_.capacity() < needed) {
            const size_t cap = std::max(tokens_.capacity() * 2, needed);
            tokens_.reserve(cap);
            prev4_.reserve(cap);
        }
        for (int i = 0; i < count; ++i) {
            const int32_t t = toks[i];
            const size_t pos = tokens_.size();
            tokens_.push_back(t);
            if (pos >= 3) {
                const uint32_t h = hash4(tokens_[pos - 3], tokens_[pos - 2], tokens_[pos - 1], t);
                prev4_.push_back(head4_[h]);
                head4_[h] = static_cast<int32_t>(pos);
            } else {
                prev4_.push_back(-1);
            }
        }
    }

    void on_commit(int start_pos, int emitted) {
        if (start_pos >= 0 && emitted >= 0) {
            const size_t committed_end = static_cast<size_t>(start_pos) + static_cast<size_t>(emitted);
            if (committed_end < tokens_.size()) {
                truncate(committed_end);
            }
        }
        if (last_drafted_ <= 0) return;
        const int acc = std::clamp(emitted - 1, 0, last_drafted_);
        const float rate = static_cast<float>(acc) / static_cast<float>(last_drafted_);
        stats_.verify_steps += 1;
        stats_.drafted_tokens += static_cast<uint64_t>(last_drafted_);
        stats_.accepted_tokens += static_cast<uint64_t>(acc);
        last_drafted_ = 0;
        steps_ += 1;
        if (probe_next_) {
            probe_next_ = false;
            if (rate < kMinAcceptRate) {
                accept_ema_ = rate;
                cooldown_ = kCooldownTokens;
            } else {
                accept_ema_ = std::max(0.50f, rate);
            }
            return;
        }
        accept_ema_ = (steps_ == 1) ? rate : (0.65f * accept_ema_ + 0.35f * rate);
        if (steps_ >= kMinGateSteps && accept_ema_ < kMinAcceptRate) {
            cooldown_ = kCooldownTokens;
        }
    }

    int try_draft(int32_t anchor_tok, int pos, int max_k, int32_t* out_drafts,
                  int min_order = kMinOrder, bool require_full_k = false) {
        if (!out_drafts || max_k <= 0 || pos < kMinOrder) {
            last_drafted_ = 0;
            return 0;
        }
        if (vocab_size_ > 0 && (anchor_tok < 0 || anchor_tok >= vocab_size_)) {
            last_drafted_ = 0;
            return 0;
        }
        if (static_cast<size_t>(pos) < tokens_.size()) {
            truncate(static_cast<size_t>(pos));
        }
        const int hlen = static_cast<int>(tokens_.size());
        if (hlen != pos || hlen < kMinOrder) {
            last_drafted_ = 0;
            return 0;
        }

        stats_.lookups += 1;
        int eff_k = max_k;
        if (cooldown_ > 0) {
            --cooldown_;
            if (cooldown_ == 0) probe_next_ = true;
            last_drafted_ = 0;
            stats_.gated_skips += 1;
            return 0;
        }
        if (probe_next_ && !require_full_k) {
            eff_k = std::min(eff_k, kProbeK);
        }

        const int clamped_min_order = std::clamp(min_order, kMinOrder, kMaxOrder);
        const int32_t t_m3 = tokens_[static_cast<size_t>(hlen - 3)];
        const int32_t t_m2 = tokens_[static_cast<size_t>(hlen - 2)];
        const int32_t t_m1 = tokens_[static_cast<size_t>(hlen - 1)];
        const uint32_t h = hash4(t_m3, t_m2, t_m1, anchor_tok);

        int best_order = 0;
        int best_end = -1;
        int best_avail = 0;
        int cur = head4_[h];
        int walked = 0;
        while (cur >= 3 && walked < kMaxChainWalk) {
            ++walked;
            if (cur + 1 < hlen &&
                tokens_[static_cast<size_t>(cur)] == anchor_tok &&
                tokens_[static_cast<size_t>(cur - 1)] == t_m1 &&
                tokens_[static_cast<size_t>(cur - 2)] == t_m2 &&
                tokens_[static_cast<size_t>(cur - 3)] == t_m3) {
                int order = 4;
                while (order < kMaxOrder &&
                       cur - order >= 0 &&
                       hlen - order >= 0 &&
                       tokens_[static_cast<size_t>(cur - order)] == tokens_[static_cast<size_t>(hlen - order)]) {
                    ++order;
                }
                const int cand_avail = std::min(eff_k, hlen - (cur + 1));
                if (order > best_order || (order == best_order && best_avail < eff_k && cand_avail > best_avail)) {
                    best_order = order;
                    best_end = cur;
                    best_avail = cand_avail;
                    if (best_order == kMaxOrder && best_avail >= eff_k) break;
                }
            }
            cur = prev4_[static_cast<size_t>(cur)];
        }

        if (best_end < 0 || best_order < clamped_min_order) {
            last_drafted_ = 0;
            stats_.misses += 1;
            return 0;
        }

        const int avail = std::min(eff_k, hlen - (best_end + 1));
        if (avail <= 0 || (require_full_k && avail < eff_k)) {
            last_drafted_ = 0;
            stats_.misses += 1;
            return 0;
        }

        for (int j = 0; j < avail; ++j) {
            const int32_t tok = tokens_[static_cast<size_t>(best_end + 1 + j)];
            if (vocab_size_ > 0 && (tok < 0 || tok >= vocab_size_)) {
                last_drafted_ = 0;
                stats_.misses += 1;
                return 0;
            }
            out_drafts[j] = tok;
        }

        stats_.hits += 1;
        last_drafted_ = avail;
        return avail;
    }

private:
    static inline uint32_t mix32(uint32_t x) {
        x ^= x >> 16;
        x *= 0x7feb352du;
        x ^= x >> 15;
        x *= 0x846ca68bu;
        x ^= x >> 16;
        return x;
    }

    static inline uint32_t hash4(int32_t a, int32_t b, int32_t c, int32_t d) {
        uint32_t h = static_cast<uint32_t>(a) * 0x9e3779b1u ^
                     mix32(static_cast<uint32_t>(b) + 0x85ebca6bu) ^
                     mix32(static_cast<uint32_t>(c) * 0xc2b2ae35u) ^
                     mix32(static_cast<uint32_t>(d) * 0x27d4eb2fu);
        return mix32(h) & kHashMask;
    }

    std::vector<int32_t> tokens_;
    std::vector<int32_t> prev4_;
    std::vector<int32_t> head4_;

    int32_t vocab_size_ = 0;
    float accept_ema_ = 1.0f;
    int steps_ = 0;
    int cooldown_ = 0;
    bool probe_next_ = false;
    int last_drafted_ = 0;

    EditCopyDrafterStats stats_{};
};

}
