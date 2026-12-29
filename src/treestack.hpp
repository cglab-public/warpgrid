#pragma once
#include "sampling.hpp"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace ink {

inline constexpr int kMaxTreeStackNodes = 32;
inline constexpr int kMaxTreeStackDepth = 5;

struct TreeStackStep {
    int32_t node_id = 0;
    int32_t restore_slot = -1;
    int32_t save_slot = -1;
};

struct TreeStackSchedule {
    int32_t num_nodes = 0;
    int32_t max_stack_depth = 0;
    int32_t ershov_number[kMaxTreeStackNodes] = {};
    TreeStackStep steps[kMaxTreeStackNodes] = {};
    bool valid = false;
};

inline constexpr int treestack_max_aux_slots(int num_nodes) {
    if (num_nodes <= 1) return 0;
    int lg = 0;
    int n = num_nodes;
    while (n > 1) {
        n >>= 1;
        ++lg;
    }
    return lg;
}

inline TreeStackSchedule treestack_build_schedule(const int32_t* parent, int num_nodes) {
    TreeStackSchedule sched{};
    if (!parent || num_nodes <= 0 || num_nodes > kMaxTreeStackNodes) return sched;
    if (parent[0] != -1) return sched;

    int32_t child_count[kMaxTreeStackNodes] = {};
    int32_t children[kMaxTreeStackNodes][kMaxTreeStackNodes] = {};
    for (int i = 1; i < num_nodes; ++i) {
        const int32_t p = parent[i];
        if (p < 0 || p >= num_nodes || p == i) return sched;
        children[p][child_count[p]++] = i;
    }

    int32_t bfs[kMaxTreeStackNodes] = {};
    uint8_t seen[kMaxTreeStackNodes] = {};
    int head = 0;
    int tail = 0;
    bfs[tail++] = 0;
    seen[0] = 1;
    while (head < tail) {
        const int32_t u = bfs[head++];
        for (int i = 0; i < child_count[u]; ++i) {
            const int32_t c = children[u][i];
            if (seen[c]) return sched;
            seen[c] = 1;
            bfs[tail++] = c;
        }
    }
    if (tail != num_nodes) return sched;

    int32_t subtree_size[kMaxTreeStackNodes] = {};
    for (int idx = num_nodes - 1; idx >= 0; --idx) {
        const int32_t u = bfs[idx];
        const int deg = child_count[u];
        int32_t sz = 1;
        for (int i = 0; i < deg; ++i) {
            sz += subtree_size[children[u][i]];
        }
        subtree_size[u] = sz;
        if (deg == 0) {
            sched.ershov_number[u] = 0;
        } else if (deg == 1) {
            sched.ershov_number[u] = sched.ershov_number[children[u][0]];
        } else {
            for (int i = 1; i < deg; ++i) {
                const int32_t key = children[u][i];
                const int32_t key_e = sched.ershov_number[key];
                const int32_t key_s = subtree_size[key];
                int j = i - 1;
                while (j >= 0) {
                    const int32_t cur = children[u][j];
                    const int32_t cur_e = sched.ershov_number[cur];
                    const int32_t cur_s = subtree_size[cur];
                    const bool greater = (cur_e > key_e) ||
                                         (cur_e == key_e && cur_s > key_s) ||
                                         (cur_e == key_e && cur_s == key_s && cur > key);
                    if (!greater) break;
                    children[u][j + 1] = cur;
                    --j;
                }
                children[u][j + 1] = key;
            }
            int32_t best = sched.ershov_number[children[u][deg - 1]];
            for (int i = 0; i < deg - 1; ++i) {
                const int32_t demand = 1 + sched.ershov_number[children[u][i]];
                if (demand > best) best = demand;
            }
            sched.ershov_number[u] = best;
        }
    }

    int32_t step_idx = 0;
    int32_t sp = 0;
    int32_t peak_sp = 0;

    struct Frame {
        int32_t u;
        int32_t next_child;
    };
    Frame call_stack[kMaxTreeStackNodes] = {};
    int call_top = 0;

    auto enter_node = [&](int32_t u, int32_t restore_slot) {
        int32_t save_slot = -1;
        if (child_count[u] >= 2) {
            save_slot = sp;
            ++sp;
            if (sp > peak_sp) peak_sp = sp;
        }
        sched.steps[step_idx++] = TreeStackStep{u, restore_slot, save_slot};
        call_stack[call_top++] = Frame{u, 0};
    };

    enter_node(0, -1);
    while (call_top > 0) {
        Frame& f = call_stack[call_top - 1];
        const int32_t u = f.u;
        const int32_t deg = child_count[u];
        if (f.next_child >= deg) {
            --call_top;
            continue;
        }
        const int32_t ci = f.next_child++;
        const int32_t child = children[u][ci];
        int32_t restore_slot = -1;
        if (ci > 0) {
            restore_slot = sp - 1;
            if (ci == deg - 1) {
                --sp;
            }
        }
        enter_node(child, restore_slot);
    }

    sched.num_nodes = num_nodes;
    sched.max_stack_depth = peak_sp;
    sched.valid = (step_idx == num_nodes && sp == 0);
    return sched;
}

struct TreeStackMemoryBudget {
    int naive_snapshots = 0;
    int treestack_aux_slots = 0;
    size_t per_layer_state_bytes = 0;
    size_t per_snapshot_all_layers_bytes = 0;
    size_t naive_per_slot_bytes = 0;
    size_t treestack_per_layer_per_slot_bytes = 0;
    size_t treestack_shared_layer_per_slot_bytes = 0;
};

inline TreeStackMemoryBudget treestack_compute_memory_budget(
    int num_linear_layers,
    int num_v_heads,
    int key_dim,
    int val_dim,
    int elem_bytes,
    int tree_size) {
    TreeStackMemoryBudget b{};
    if (num_linear_layers <= 0 || num_v_heads <= 0 || key_dim <= 0 ||
        val_dim <= 0 || elem_bytes <= 0 || tree_size <= 0) {
        return b;
    }
    b.naive_snapshots = tree_size;
    b.treestack_aux_slots = treestack_max_aux_slots(tree_size);
    b.per_layer_state_bytes =
        static_cast<size_t>(num_v_heads) * static_cast<size_t>(key_dim) *
        static_cast<size_t>(val_dim) * static_cast<size_t>(elem_bytes);
    b.per_snapshot_all_layers_bytes =
        static_cast<size_t>(num_linear_layers) * b.per_layer_state_bytes;
    b.naive_per_slot_bytes =
        static_cast<size_t>(b.naive_snapshots) * b.per_snapshot_all_layers_bytes;
    b.treestack_per_layer_per_slot_bytes =
        static_cast<size_t>(b.treestack_aux_slots) * b.per_snapshot_all_layers_bytes;
    b.treestack_shared_layer_per_slot_bytes =
        static_cast<size_t>(b.treestack_aux_slots) * b.per_layer_state_bytes;
    return b;
}

struct NemoChonkTreeStackSnapshotPlanInput {
    int num_gdp_layers = 30;
    int num_v_heads = 24;
    int qk_head_dim = 128;
    int v_head_dim = 64;
    int elem_bytes = 4;
    int slots = 1;
    int tree_size = 16;
    bool tree_verify_enabled = false;
    bool pipelines_ready = false;
};

struct NemoChonkTreeStackSnapshotPlan {
    bool allocate = false;
    int naive_snapshots = 0;
    int treestack_aux_slots = 0;
    size_t per_layer_state_bytes = 0;
    size_t conv_snap_bytes = 0;
    size_t ssm_aux_per_layer_bytes = 0;
    size_t naive_per_slot_bytes = 0;
    size_t treestack_per_layer_per_slot_bytes = 0;
    size_t treestack_shared_layer_per_slot_bytes = 0;
    size_t total_shared_bytes = 0;
    size_t total_per_layer_bytes = 0;
    double per_layer_reduction_ratio = 1.0;
    double cross_layer_reduction_ratio = 1.0;
};

inline NemoChonkTreeStackSnapshotPlan plan_nemochonk_treestack_verify_snapshots(
    const NemoChonkTreeStackSnapshotPlanInput& in) {
    NemoChonkTreeStackSnapshotPlan plan{};
    if (!in.tree_verify_enabled || !in.pipelines_ready ||
        in.num_gdp_layers <= 0 || in.num_v_heads <= 0 ||
        in.qk_head_dim <= 0 || in.v_head_dim <= 0 ||
        in.elem_bytes <= 0 || in.slots <= 0 ||
        in.tree_size <= 0 || in.tree_size > kMaxTreeStackNodes) {
        return plan;
    }
    const auto b = treestack_compute_memory_budget(
        in.num_gdp_layers, in.num_v_heads, in.qk_head_dim, in.v_head_dim,
        in.elem_bytes, in.tree_size);
    plan.allocate = true;
    plan.naive_snapshots = b.naive_snapshots;
    plan.treestack_aux_slots = b.treestack_aux_slots;
    plan.per_layer_state_bytes = b.per_layer_state_bytes;
    plan.conv_snap_bytes = 0u;
    plan.ssm_aux_per_layer_bytes =
        static_cast<size_t>(b.treestack_aux_slots) * b.per_layer_state_bytes;
    plan.naive_per_slot_bytes = b.naive_per_slot_bytes;
    plan.treestack_per_layer_per_slot_bytes = b.treestack_per_layer_per_slot_bytes;
    plan.treestack_shared_layer_per_slot_bytes = b.treestack_shared_layer_per_slot_bytes;
    plan.total_shared_bytes =
        static_cast<size_t>(in.slots) * plan.treestack_shared_layer_per_slot_bytes;
    plan.total_per_layer_bytes =
        static_cast<size_t>(in.slots) * plan.treestack_per_layer_per_slot_bytes;
    if (plan.treestack_per_layer_per_slot_bytes > 0u) {
        plan.per_layer_reduction_ratio =
            static_cast<double>(plan.naive_per_slot_bytes) /
            static_cast<double>(plan.treestack_per_layer_per_slot_bytes);
    } else if (plan.naive_per_slot_bytes > 0u) {
        plan.per_layer_reduction_ratio = static_cast<double>(plan.naive_snapshots);
    }
    if (plan.treestack_shared_layer_per_slot_bytes > 0u) {
        plan.cross_layer_reduction_ratio =
            static_cast<double>(plan.naive_per_slot_bytes) /
            static_cast<double>(plan.treestack_shared_layer_per_slot_bytes);
    } else if (plan.naive_per_slot_bytes > 0u) {
        plan.cross_layer_reduction_ratio =
            static_cast<double>(plan.naive_snapshots) * static_cast<double>(in.num_gdp_layers);
    }
    return plan;
}

inline int treestack_select_tree_gumbo_host(
    int32_t anchor_tok,
    const float* top_vals,
    const int32_t* top_ids,
    int num_draft,
    int cand_k,
    int tree_size,
    const DFlash2SelectParams* sel_params,
    DFlash2TreeResult* out_tree) {
    if (!top_vals || !top_ids || !out_tree || num_draft <= 0 || cand_k <= 0) return 0;
    const int cap_nodes = std::clamp(tree_size, 1, kMaxDf2TreeNodes);
    const float inv_temp = sel_params ? sel_params->inv_temp : 0.0f;
    const float top_p = sel_params ? sel_params->top_p : 1.0f;
    const int32_t top_k = sel_params ? sel_params->top_k : 0;
    const float min_p = sel_params ? sel_params->min_p : 0.0f;
    const float softcap = sel_params ? sel_params->softcap : 0.0f;
    const bool use_gumbo = (sel_params && sel_params->use_gumbo != 0 && inv_temp > 0.0f);
    const uint64_t base_seed = sel_params ? sel_params->keyed_seed : 0ULL;

    *out_tree = DFlash2TreeResult{};
    out_tree->num_nodes = 1;
    out_tree->token_id[0] = anchor_tok;
    out_tree->parent[0] = -1;
    out_tree->depth[0] = 0;
    out_tree->ancestor_mask[0] = 1u;
    out_tree->node_score[0] = 1.0f;
    out_tree->q_dist[0].count = 0;
    out_tree->q_dist[0].pre_conf = 1.0f;
    out_tree->use_gumbo = use_gumbo ? 1u : 0u;
    out_tree->gumbo_seed = base_seed;

    struct Cand {
        float priority;
        float prob;
        int32_t tok;
        int32_t parent;
        int32_t depth;
        DraftTokenDist q_dist;
        bool used;
    };
    Cand pq[64];
    int pq_len = 0;

    auto expand = [&](int32_t expand_node, float expand_cum_p, int32_t pos) {
        if (pos >= num_draft) return;
        const float* row_vals = top_vals + static_cast<size_t>(pos) * static_cast<size_t>(cand_k);
        const int32_t* row_ids = top_ids + static_cast<size_t>(pos) * static_cast<size_t>(cand_k);
        const int want = std::min(4, cap_nodes - out_tree->num_nodes);
        if (want <= 0) return;

        int32_t picked[4] = {};
        float pscores[4] = {};
        DraftTokenDist qd{};
        const uint64_t nseed = gumbo_node_seed(base_seed, expand_node);
        const int got = gumbo_select_children_from_topk(
            row_vals, row_ids, cand_k, want,
            use_gumbo ? inv_temp : 0.0f,
            top_p, top_k, min_p, softcap, nseed,
            picked, pscores, &qd);
        if (got <= 0) return;

        double w[4] = {};
        double wsum = 0.0;
        const double top_s = static_cast<double>(pscores[0]);
        for (int c = 0; c < got; ++c) {
            w[c] = std::exp(static_cast<double>(pscores[c]) - top_s);
            wsum += w[c];
        }
        const double inv_wsum = (wsum > 0.0) ? (1.0 / wsum) : 1.0;
        for (int c = 0; c < got && pq_len < 64; ++c) {
            const float slot_p = static_cast<float>(w[c] * inv_wsum);
            Cand tc{};
            tc.prob = slot_p;
            tc.priority = expand_cum_p * slot_p;
            tc.tok = picked[c];
            tc.parent = expand_node;
            tc.depth = pos + 1;
            tc.q_dist = qd;
            tc.used = false;
            pq[pq_len++] = tc;
        }
    };

    expand(0, 1.0f, 0);
    while (out_tree->num_nodes < cap_nodes) {
        int best_idx = -1;
        for (int i = 0; i < pq_len; ++i) {
            if (pq[i].used) continue;
            if (best_idx < 0 ||
                pq[i].priority > pq[best_idx].priority ||
                (pq[i].priority == pq[best_idx].priority && pq[i].depth < pq[best_idx].depth) ||
                (pq[i].priority == pq[best_idx].priority && pq[i].depth == pq[best_idx].depth &&
                 pq[i].tok < pq[best_idx].tok)) {
                best_idx = i;
            }
        }
        if (best_idx < 0) break;
        pq[best_idx].used = true;
        const Cand chosen = pq[best_idx];
        const int idx = out_tree->num_nodes++;
        out_tree->token_id[idx] = chosen.tok;
        out_tree->parent[idx] = chosen.parent;
        out_tree->depth[idx] = chosen.depth;
        out_tree->ancestor_mask[idx] = out_tree->ancestor_mask[chosen.parent] | (1u << idx);
        out_tree->node_score[idx] = chosen.priority;
        out_tree->q_dist[idx] = chosen.q_dist;
        if (chosen.depth < num_draft && out_tree->num_nodes < cap_nodes) {
            expand(idx, chosen.priority, chosen.depth);
        }
    }
    return out_tree->num_nodes;
}

}
