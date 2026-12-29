#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace ink {

inline constexpr int kNemoChonkExl3LinSubchunk = 4096;

inline size_t nemochonk_exl3_moe_inter_bytes(
    int Tmax,
    int K_exp,
    int max_moe_inter,
    bool use_gfx11_wmma_f16) {
    const size_t t_sz = static_cast<size_t>(std::max(Tmax, 1));
    const size_t k_sz = static_cast<size_t>(std::max(K_exp, 1));
    const size_t i_sz = static_cast<size_t>(std::max(max_moe_inter, 1));
    if (use_gfx11_wmma_f16) {
        const size_t f16_bytes = t_sz * sizeof(uint16_t);
        const size_t decode_f32_bytes = static_cast<size_t>(std::min(std::max(Tmax, 1), 16)) * sizeof(float);
        return std::max(f16_bytes, decode_f32_bytes) * k_sz * i_sz;
    }
    return t_sz * k_sz * i_sz * sizeof(float);
}

inline int nemochonk_exl3_lin_subchunk(int Tmax) {
    return std::max(1, std::min(Tmax, kNemoChonkExl3LinSubchunk));
}

struct NemoChonkPrefillPrunePlan {
    int prune_k = 0;
    int prune_limit = 0;
};

inline NemoChonkPrefillPrunePlan nemochonk_prefill_prune_plan(
    int prefill_topk,
    int prefill_exact_tail,
    int num_experts_per_tok,
    int chunk_T,
    int rem_after,
    int total_prompt_rem) {
    NemoChonkPrefillPrunePlan out;
    if (prefill_topk <= 0 || prefill_topk >= num_experts_per_tok || chunk_T <= 0 || total_prompt_rem < 32) {
        return out;
    }
    const int exact_tail = std::max(0, prefill_exact_tail);
    const int rem = std::max(0, rem_after);
    const int tail_in_chunk = std::max(0, exact_tail - rem);
    const int limit = std::max(0, chunk_T - tail_in_chunk);
    if (limit <= 0) {
        return out;
    }
    out.prune_k = prefill_topk;
    out.prune_limit = limit;
    return out;
}

inline bool nemochonk_rocm_effective_prefix_cache(
    bool prefix_cache_enabled,
    int prefill_topk,
    int num_experts_per_tok) {
    if (!prefix_cache_enabled) return false;
    return !(prefill_topk > 0 && prefill_topk < num_experts_per_tok);
}

}
