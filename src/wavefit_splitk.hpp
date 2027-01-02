#pragma once
#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define WG_WAVEFIT_HD __host__ __device__
#else
#define WG_WAVEFIT_HD
#endif

namespace ink {

static constexpr int kWaveFitMaxBatch = 256;
static constexpr int kWaveFitMaxTotalSplits = 512;

/// Configuration for WaveFit (arXiv:2612.48034) wave-aware split-K planning.
struct WaveFitConfig {
    int sm_count = 48;
    int n_heads = 24;
    int batch_size = 0;
    int max_splits = 64;
    int wave_fill_budget = 4;
    int min_kv_per_split = 256;
    int max_splits_per_seq = 32;
};

/// Flat CUDA-graph-compatible split-K schedule produced by WaveFit.
struct WaveFitPlan {
    int32_t total_splits = 0;
    int32_t batch_size = 0;
    int32_t target_waves = 0;
    int32_t actual_waves = 0;
    int32_t max_work_per_split = 0;
    float wave_utilization = 0.0f;
    bool use_splitk = false;
    int32_t seq_split_offset[kWaveFitMaxBatch];
    int32_t seq_split_count[kWaveFitMaxBatch];
    int32_t split_seq[kWaveFitMaxTotalSplits];
    int32_t split_k_start[kWaveFitMaxTotalSplits];
    int32_t split_k_end[kWaveFitMaxTotalSplits];
};

/// Returns the number of split_scratch slots required to store a WaveFitPlan header.
WG_WAVEFIT_HD inline size_t wavefit_plan_scratch_slots(int n_heads, int head_dim = 128) {
    if (n_heads <= 0 || head_dim <= 0) return 0;
    size_t slot_bytes = (size_t)n_heads * (size_t)(head_dim + 2) * sizeof(float);
    return (sizeof(WaveFitPlan) + slot_bytes - 1) / slot_bytes;
}

/// Returns the number of separate partial-O slots required to store a WaveFitPlan header.
WG_WAVEFIT_HD inline size_t wavefit_plan_o_slots(int n_heads, int head_dim) {
    if (n_heads <= 0 || head_dim <= 0) return 0;
    size_t slot_bytes = (size_t)n_heads * (size_t)head_dim * sizeof(float);
    return (sizeof(WaveFitPlan) + slot_bytes - 1) / slot_bytes;
}

/// Returns the effective KV length for a sequence position with optional window or top-k cap.
WG_WAVEFIT_HD inline int32_t wavefit_effective_kv_len(int32_t pos, int32_t window_or_cap = 0) {
    if (pos < 0) return 0;
    int32_t len = pos + 1;
    if (window_or_cap > 0 && len > window_or_cap) len = window_or_cap;
    return len;
}

/// Returns the effective KV length for hybrid compressed and sliding-window MQA attention.
WG_WAVEFIT_HD inline int32_t wavefit_deepseek_kv_len(
    int32_t pos, int32_t sliding_window, int32_t ratio, int32_t n_comp_sel, bool has_comp_sel) {
    if (pos < 0) return 0;
    int32_t win_len = wavefit_effective_kv_len(pos, sliding_window);
    int32_t total_comp = (ratio > 0) ? ((pos + 1) / ratio) : 0;
    int32_t n_comp_active = (has_comp_sel && n_comp_sel > 0 && total_comp > 0)
                                ? ((n_comp_sel < total_comp) ? n_comp_sel : total_comp)
                                : 0;
    return win_len + n_comp_active;
}

/// Computes the fixed CUDA-graph-compatible wave-aligned split budget.
WG_WAVEFIT_HD inline int wavefit_split_budget(
    int sm_count, int n_heads, int batch_size, int max_splits, int wave_fill_budget)
{
    if (batch_size <= 0 || batch_size > kWaveFitMaxBatch) return 0;
    int sm = (sm_count > 0) ? sm_count : 1;
    int h = (n_heads > 0) ? n_heads : 1;
    int wf = (wave_fill_budget > 0) ? wave_fill_budget : 1;
    int cap = (max_splits < kWaveFitMaxTotalSplits) ? max_splits : kWaveFitMaxTotalSplits;
    if (cap < batch_size) return 0;

    int64_t base_ctas = (int64_t)batch_size * (int64_t)h;
    int64_t base_waves = (base_ctas + sm - 1) / sm;
    int64_t target_waves = (wf > base_waves) ? (int64_t)wf : base_waves;
    int64_t wave_ctas = target_waves * (int64_t)sm;
    int64_t wave_splits = wave_ctas / h;
    if (wave_splits < batch_size) wave_splits = batch_size;
    if (wave_splits > cap) wave_splits = cap;
    return (int)wave_splits;
}

/// Computes a WaveFit wave-aware proportional split-K plan for a mixed-length batch.
WG_WAVEFIT_HD inline void wavefit_plan_splits(
    const WaveFitConfig& cfg, const int32_t* kv_lens, WaveFitPlan& out)
{
    out.total_splits = 0;
    out.batch_size = 0;
    out.target_waves = 0;
    out.actual_waves = 0;
    out.max_work_per_split = 0;
    out.wave_utilization = 0.0f;
    out.use_splitk = false;

    if (kv_lens == nullptr || cfg.batch_size <= 0 || cfg.batch_size > kWaveFitMaxBatch) {
        return;
    }

    int B = cfg.batch_size;
    int sm = (cfg.sm_count > 0) ? cfg.sm_count : 1;
    int h = (cfg.n_heads > 0) ? cfg.n_heads : 1;
    int wf = (cfg.wave_fill_budget > 0) ? cfg.wave_fill_budget : 1;
    int min_kv = (cfg.min_kv_per_split > 0) ? cfg.min_kv_per_split : 1;
    int max_per_seq = (cfg.max_splits_per_seq > 0) ? cfg.max_splits_per_seq : 1;

    int budget = wavefit_split_budget(sm, h, B, cfg.max_splits, wf);
    if (budget < B) {
        return;
    }

    int64_t base_ctas = (int64_t)B * (int64_t)h;
    int64_t base_waves = (base_ctas + sm - 1) / sm;
    out.target_waves = (int32_t)((wf > base_waves) ? (int64_t)wf : base_waves);
    out.batch_size = B;

    for (int b = 0; b < B; ++b) {
        out.seq_split_count[b] = 1;
    }
    int total = B;

    while (total < budget) {
        int best_b = -1;
        int64_t best_work = 0;
        int64_t best_len = 0;
        for (int b = 0; b < B; ++b) {
            int32_t len = (kv_lens[b] > 0) ? kv_lens[b] : 0;
            int32_t cur = out.seq_split_count[b];
            if (cur >= max_per_seq) continue;
            if ((int64_t)len < (int64_t)(cur + 1) * (int64_t)min_kv) continue;
            int64_t work = ((int64_t)len + cur - 1) / cur;
            if (best_b < 0 || work > best_work || (work == best_work && len > best_len)) {
                best_b = b;
                best_work = work;
                best_len = len;
            }
        }
        if (best_b < 0) break;
        out.seq_split_count[best_b] += 1;
        total += 1;
    }

    int cursor = 0;
    int32_t max_work = 0;
    for (int b = 0; b < B; ++b) {
        int32_t len = (kv_lens[b] > 0) ? kv_lens[b] : 0;
        int32_t ns = out.seq_split_count[b];
        out.seq_split_offset[b] = cursor;
        int32_t base_chunk = (ns > 0) ? (len / ns) : 0;
        int32_t rem = (ns > 0) ? (len % ns) : 0;
        int32_t k_pos = 0;
        for (int32_t s = 0; s < ns; ++s) {
            int32_t chunk = base_chunk + ((s < rem) ? 1 : 0);
            out.split_seq[cursor] = b;
            out.split_k_start[cursor] = k_pos;
            out.split_k_end[cursor] = k_pos + chunk;
            if (chunk > max_work) max_work = chunk;
            k_pos += chunk;
            cursor += 1;
        }
    }

    out.total_splits = cursor;
    out.max_work_per_split = max_work;
    int64_t total_ctas = (int64_t)cursor * (int64_t)h;
    int64_t waves = (total_ctas + sm - 1) / sm;
    out.actual_waves = (int32_t)waves;
    out.wave_utilization = (waves > 0) ? ((float)total_ctas / (float)(waves * (int64_t)sm)) : 0.0f;
    out.use_splitk = (cursor > B);
}

}
