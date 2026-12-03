#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ink {

struct MetalMemoryPlanInput {
    double phys_ram_gib = 16.0;
    double gpu_ws_gib = 14.0;
    double file_gib = 12.9;
    double outer_moe_gib = 0.0;
    double core_moe_gib = 0.0;
    double vision_gib = 0.0;
    size_t expert_bytes = 0;
    int n_outer_layers = 0;
    int n_experts_per_layer = 128;
    int n_global_visits = 8;
    int n_local_visits = 40;
    int kv_dim = 1024;
    int num_kv_heads = 8;
    int sliding_window_size = 1024;
    int max_batch_tokens = 256;
    bool has_dflash2 = false;
    bool has_dspark = false;
    bool has_vision = false;
    bool disable_vision = false;
    int requested_slots = 1;
    int requested_seq = 65536;
    bool low_mem_flag = false;
    bool hybrid_flag = false;
    bool no_hybrid_flag = false;
    double vram_budget_gb = 0.0;
    bool ssd_cache_enabled = false;
    bool kv_int4 = false;
};

struct MetalMemoryPlan {
    bool gpu_low_mem = false;
    bool enable_cold_moe = false;
    bool budget_impossible = false;
    int num_cold_outer_layers = 0;
    int cold_pool_slots = 0;
    int final_slots = 1;
    int final_seq = 32768;
    int final_snapshots = 0;
    double wired_budget_gib = 0.0;
    double avail_kv_gib = 0.0;
    double est_kv_gib = 0.0;
    double min_required_gib = 0.0;
};

inline double estimate_metal_kv_gib(const MetalMemoryPlanInput& in, int slots, int seq, int snaps) {
    constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
    double g_per_tok = in.kv_int4
        ? (1.0625 * (double)in.kv_dim + 4.25 * (double)in.num_kv_heads)
        : (2.0 * (double)in.kv_dim + 2.0 * (double)in.num_kv_heads * 4.0);
    double g_bytes = (double)in.n_global_visits * slots * seq * g_per_tok;
    double l_bytes = (double)in.n_local_visits * (slots + snaps) *
                     (in.sliding_window_size + in.max_batch_tokens) * 2.0 * in.kv_dim * 2.0;
    double d_bytes = 0.0;
    if (in.has_dflash2) {
        d_bytes = 5.0 * (double)(std::min(2, slots) + snaps) * 2072.0 * 2.0 * in.kv_dim * 2.0;
    } else if (in.has_dspark) {
        d_bytes = (double)std::min(2, slots) * (seq + 24) * 2.0 * in.kv_dim * 2.0;
    }
    return (g_bytes + l_bytes + d_bytes) / kGiB;
}

inline MetalMemoryPlan plan_metal_memory(const MetalMemoryPlanInput& in) {
    constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
    MetalMemoryPlan plan;
    plan.gpu_low_mem = in.low_mem_flag || (in.gpu_ws_gib <= 24.0);
    plan.final_slots = std::max(1, in.requested_slots);
    plan.final_seq = std::max(2048, in.requested_seq);

    double weight_mult = plan.gpu_low_mem ? 0.98 : 1.15;
    double draft_gib = in.has_dflash2 ? 0.85 : (in.has_dspark ? 0.60 : 0.0);
    double vision_saved_gib = (in.has_vision && in.disable_vision) ? in.vision_gib : 0.0;
    double eff_file_gib = std::max(0.1, in.file_gib - vision_saved_gib);
    double full_weight_gib = eff_file_gib * weight_mult + draft_gib;

    double full_budget_gib = (in.vram_budget_gb > 0.0)
        ? in.vram_budget_gb
        : (plan.gpu_low_mem
            ? std::min(in.phys_ram_gib - 1.2, std::max(in.gpu_ws_gib * 1.04, in.phys_ram_gib - 1.9))
            : (in.gpu_ws_gib * 0.90));

    auto default_snaps = [&](int slots) -> int {
        if (plan.gpu_low_mem && slots == 1) return in.ssd_cache_enabled ? 1 : 0;
        if (slots >= 4 && in.gpu_ws_gib >= 48.0) return std::min(16, std::max(slots, 12));
        return std::min(16, slots);
    };

    int req_snaps = default_snaps(plan.final_slots);
    double req_kv_gib = estimate_metal_kv_gib(in, plan.final_slots, plan.final_seq, req_snaps);
    bool full_fits = (full_weight_gib + req_kv_gib <= full_budget_gib);

    bool can_offload = !in.no_hybrid_flag && in.n_outer_layers > 0 &&
                       in.outer_moe_gib > 0.05 && in.expert_bytes > 0 && in.n_experts_per_layer > 0;
    bool want_hybrid = can_offload && (in.hybrid_flag || in.vram_budget_gb > 0.0 || !full_fits);

    if (!want_hybrid) {
        plan.enable_cold_moe = false;
        plan.num_cold_outer_layers = 0;
        plan.cold_pool_slots = 0;
        plan.wired_budget_gib = full_budget_gib;
        int min_snaps = in.ssd_cache_enabled ? 1 : 0;
        double min_kv_gib = estimate_metal_kv_gib(in, 1, 2048, min_snaps);
        plan.min_required_gib = full_weight_gib + min_kv_gib;
        if (in.vram_budget_gb > 0.0 && plan.min_required_gib > in.vram_budget_gb) {
            plan.budget_impossible = true;
            return plan;
        }
        plan.avail_kv_gib = std::max(min_kv_gib, full_budget_gib - full_weight_gib);

        while (plan.final_slots > 1 &&
               estimate_metal_kv_gib(in, plan.final_slots, plan.final_seq, default_snaps(plan.final_slots)) > plan.avail_kv_gib) {
            plan.final_slots -= 1;
        }
        while (plan.final_seq > 2048 &&
               estimate_metal_kv_gib(in, plan.final_slots, plan.final_seq, default_snaps(plan.final_slots)) > plan.avail_kv_gib) {
            plan.final_seq = std::max(2048, plan.final_seq / 2);
        }
        int snaps = default_snaps(plan.final_slots);
        if (snaps > 0 && !in.ssd_cache_enabled &&
            estimate_metal_kv_gib(in, plan.final_slots, plan.final_seq, snaps) > plan.avail_kv_gib) {
            snaps = 0;
        }
        if (plan.gpu_low_mem && plan.final_slots == 1 && snaps == 0 &&
            estimate_metal_kv_gib(in, plan.final_slots, plan.final_seq, 1) <= plan.avail_kv_gib) {
            snaps = 1;
        }
        plan.final_snapshots = snaps;
        plan.est_kv_gib = estimate_metal_kv_gib(in, plan.final_slots, plan.final_seq, plan.final_snapshots);
        return plan;
    }

    double hybrid_budget_gib = (in.vram_budget_gb > 0.0)
        ? in.vram_budget_gb
        : (plan.gpu_low_mem
            ? std::min(in.gpu_ws_gib * 0.94, std::max(in.phys_ram_gib - 2.4, in.gpu_ws_gib * 0.85))
            : (in.gpu_ws_gib * 0.90));

    double scratch_gib = (in.max_batch_tokens <= 256) ? 0.25 : 0.40;
    double resident_base_gib = std::max(0.1, full_weight_gib - in.outer_moe_gib * weight_mult) + scratch_gib;
    double per_expert_gib = (double)in.expert_bytes / kGiB;
    double per_outer_layer_gib = in.outer_moe_gib / (double)in.n_outer_layers;

    int min_snaps = in.ssd_cache_enabled ? 1 : 0;
    double min_kv_gib = estimate_metal_kv_gib(in, 1, 2048, min_snaps);
    int min_pool_slots = in.n_experts_per_layer;
    double min_pool_gib = (double)min_pool_slots * per_expert_gib;
    if (resident_base_gib + min_pool_gib + min_kv_gib > hybrid_budget_gib) {
        min_pool_slots = std::min(in.n_experts_per_layer, 64);
        min_pool_gib = (double)min_pool_slots * per_expert_gib;
    }

    plan.min_required_gib = resident_base_gib + min_pool_gib + min_kv_gib;
    if (in.vram_budget_gb > 0.0 && plan.min_required_gib > in.vram_budget_gb) {
        plan.budget_impossible = true;
        plan.enable_cold_moe = false;
        plan.wired_budget_gib = hybrid_budget_gib;
        return plan;
    }

    plan.enable_cold_moe = true;
    plan.wired_budget_gib = hybrid_budget_gib;
    plan.avail_kv_gib = std::max(min_kv_gib, hybrid_budget_gib - resident_base_gib - min_pool_gib);

    auto hybrid_snaps = [&](int slots) -> int {
        if (plan.gpu_low_mem && slots == 1) return 1;
        return default_snaps(slots);
    };

    while (plan.final_slots > 1 &&
           estimate_metal_kv_gib(in, plan.final_slots, plan.final_seq, hybrid_snaps(plan.final_slots)) > plan.avail_kv_gib) {
        plan.final_slots -= 1;
    }
    while (plan.final_seq > 2048 &&
           estimate_metal_kv_gib(in, plan.final_slots, plan.final_seq, hybrid_snaps(plan.final_slots)) > plan.avail_kv_gib) {
        plan.final_seq = std::max(2048, plan.final_seq / 2);
    }

    int snaps = hybrid_snaps(plan.final_slots);
    if (snaps > 0 && !in.ssd_cache_enabled &&
        estimate_metal_kv_gib(in, plan.final_slots, plan.final_seq, snaps) > plan.avail_kv_gib) {
        snaps = 0;
    }
    plan.final_snapshots = snaps;
    plan.est_kv_gib = estimate_metal_kv_gib(in, plan.final_slots, plan.final_seq, plan.final_snapshots);

    double leftover_gib = std::max(min_pool_gib, hybrid_budget_gib - resident_base_gib - plan.est_kv_gib);
    double desired_pool_gib = std::min(leftover_gib, std::max(min_pool_gib, 2.0 * (double)in.n_experts_per_layer * per_expert_gib));
    double extra_for_resident_gib = std::max(0.0, leftover_gib - desired_pool_gib);
    int resident_outer = (per_outer_layer_gib > 1e-6)
        ? std::min(in.n_outer_layers - 1, (int)std::floor(extra_for_resident_gib / (per_outer_layer_gib * weight_mult)))
        : 0;
    resident_outer = std::max(0, resident_outer);
    plan.num_cold_outer_layers = in.n_outer_layers - resident_outer;

    double pool_budget_gib = std::max(min_pool_gib, leftover_gib - (double)resident_outer * per_outer_layer_gib * weight_mult);
    int max_cold_experts = plan.num_cold_outer_layers * in.n_experts_per_layer;
    int computed_slots = (per_expert_gib > 1e-9) ? (int)std::floor(pool_budget_gib / per_expert_gib) : min_pool_slots;
    computed_slots = std::max(std::min(min_pool_slots, max_cold_experts), computed_slots);
    computed_slots = std::max(16, std::min(max_cold_experts, computed_slots));
    plan.cold_pool_slots = computed_slots;
    return plan;
}

class MetalColdExpertLru {
    struct SlotEntry {
        uint64_t key = UINT64_MAX;
        uint64_t last_used = 0;
        uint32_t freq = 0;
        bool pinned = false;
    };

    std::vector<SlotEntry> slots_;
    std::unordered_map<uint64_t, int> key_to_slot_;
    uint64_t tick_ = 1;
    uint64_t hits_ = 0;
    uint64_t misses_ = 0;
    uint64_t evictions_ = 0;

    void maybe_decay_freq() {
        const uint64_t period = std::max<uint64_t>(256u, static_cast<uint64_t>(slots_.size()) * 4u);
        if ((tick_ % period) == 0u) {
            for (auto& entry : slots_) {
                entry.freq >>= 1;
            }
        }
    }

    static uint64_t make_key(int layer_id, int expert_id) {
        return (static_cast<uint64_t>(static_cast<uint32_t>(layer_id)) << 32) |
               static_cast<uint64_t>(static_cast<uint32_t>(expert_id));
    }

public:
    void init(int num_slots) {
        slots_.assign(static_cast<size_t>(std::max(1, num_slots)), SlotEntry{});
        key_to_slot_.clear();
        key_to_slot_.reserve(slots_.size() * 2);
        tick_ = 1;
        hits_ = 0;
        misses_ = 0;
        evictions_ = 0;
    }

    int capacity() const { return static_cast<int>(slots_.size()); }
    uint64_t hits() const { return hits_; }
    uint64_t misses() const { return misses_; }
    uint64_t evictions() const { return evictions_; }

    void invalidate_slot_range(int start_slot, int count) {
        int s0 = std::max(0, start_slot);
        int s1 = std::min(static_cast<int>(slots_.size()), start_slot + std::max(0, count));
        for (int s = s0; s < s1; ++s) {
            auto& entry = slots_[static_cast<size_t>(s)];
            if (entry.key != UINT64_MAX) {
                key_to_slot_.erase(entry.key);
                entry.key = UINT64_MAX;
            }
            entry.last_used = 0;
            entry.freq = 0;
            entry.pinned = false;
        }
    }

    void populate_contiguous(int layer_id, int start_slot, int num_experts) {
        if (start_slot < 0 || num_experts <= 0 ||
            start_slot + num_experts > static_cast<int>(slots_.size())) {
            return;
        }
        invalidate_slot_range(start_slot, num_experts);
        for (int e = 0; e < num_experts; ++e) {
            uint64_t key = make_key(layer_id, e);
            auto it = key_to_slot_.find(key);
            if (it != key_to_slot_.end()) {
                auto& old_entry = slots_[static_cast<size_t>(it->second)];
                old_entry.key = UINT64_MAX;
                old_entry.last_used = 0;
                old_entry.freq = 0;
                old_entry.pinned = false;
                key_to_slot_.erase(it);
            }
            int s = start_slot + e;
            auto& entry = slots_[static_cast<size_t>(s)];
            entry.key = key;
            entry.last_used = ++tick_;
            entry.freq = 1;
            entry.pinned = false;
            key_to_slot_[key] = s;
        }
    }

    void prepare_batch(int layer_id, const int32_t* unique_experts, int count,
                       std::vector<int>& out_slots,
                       std::vector<std::pair<int, int>>& out_misses) {
        out_slots.assign(static_cast<size_t>(count), -1);
        out_misses.clear();
        std::vector<int> pinned_slots;
        pinned_slots.reserve(static_cast<size_t>(count));

        for (int i = 0; i < count; ++i) {
            uint64_t key = make_key(layer_id, unique_experts[i]);
            auto it = key_to_slot_.find(key);
            if (it != key_to_slot_.end()) {
                int s = it->second;
                auto& entry = slots_[static_cast<size_t>(s)];
                entry.last_used = ++tick_;
                if (entry.freq < 32u) ++entry.freq;
                entry.pinned = true;
                pinned_slots.push_back(s);
                out_slots[static_cast<size_t>(i)] = s;
                ++hits_;
                maybe_decay_freq();
            }
        }

        const uint64_t freq_weight = static_cast<uint64_t>(slots_.size());
        for (int i = 0; i < count; ++i) {
            if (out_slots[static_cast<size_t>(i)] >= 0) continue;
            int victim = -1;
            uint64_t best_score = UINT64_MAX;
            for (int s = 0; s < static_cast<int>(slots_.size()); ++s) {
                const auto& cand = slots_[static_cast<size_t>(s)];
                if (cand.pinned) continue;
                if (cand.key == UINT64_MAX) {
                    victim = s;
                    break;
                }
                uint64_t score = cand.last_used + static_cast<uint64_t>(cand.freq) * freq_weight;
                if (score < best_score) {
                    best_score = score;
                    victim = s;
                }
            }
            if (victim < 0) continue;
            auto& entry = slots_[static_cast<size_t>(victim)];
            if (entry.key != UINT64_MAX) {
                key_to_slot_.erase(entry.key);
                ++evictions_;
            }
            uint64_t key = make_key(layer_id, unique_experts[i]);
            entry.key = key;
            entry.last_used = ++tick_;
            entry.freq = 1u;
            entry.pinned = true;
            pinned_slots.push_back(victim);
            key_to_slot_[key] = victim;
            out_slots[static_cast<size_t>(i)] = victim;
            out_misses.emplace_back(unique_experts[i], victim);
            ++misses_;
            maybe_decay_freq();
        }

        for (int s : pinned_slots) {
            slots_[static_cast<size_t>(s)].pinned = false;
        }
    }
};

}
