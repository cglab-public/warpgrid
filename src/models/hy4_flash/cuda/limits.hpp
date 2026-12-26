#pragma once
#include "models/hy4_flash/batch_plan.hpp"
#include "models/hy4_flash/config.hpp"
#include <stdexcept>
#include <string>
#include <utility>

namespace ink {
namespace hy4_cuda {

/** Largest number of routed experts of one layer: size of the router's shared-memory score table. */
inline constexpr int kMaxRoutedExperts = 1024;

/** Largest number of experts for one token: 16 batched rows share a table of 256 pairs. */
inline constexpr int kMaxExpertsPerToken = 16;

/** Largest input and inner width of a routed expert: one BF16 row must fit in shared memory. */
inline constexpr int kMaxExpertWidth = 16384;

/** Largest query width without its rotary part: size of the shared-memory query row. */
inline constexpr int kMaxQueryNopeWidth = 256;

/** Largest group size of the IndexPool pooling kernel. */
inline constexpr int kMaxIndexRatio = 16;

/** Largest number of IndexPool heads, their largest width, and the most groups that one token can select. */
inline constexpr int kMaxIndexHeads = 16;
inline constexpr int kMaxIndexHeadWidth = 128;
inline constexpr int kMaxSelectedGroups = 512;

/** Prefill tokens in one block that reads its selected KV rows as one matrix. */
inline constexpr int kSharedBlockRows = 32;

/** Largest number of different KV rows for such a block. With more rows, the kernel that works per token is faster. */
inline constexpr int kMaxSharedColumns = 12288;

/** Attention scores that one matrix product writes at most. */
inline constexpr size_t kSharedAttentionCells = size_t{8} << 20;

/** Largest number of tokens in one of these matrix products. The scores of a sliding window then stay in the GPU cache. */
inline constexpr int kSharedAttentionRows = 32;

/** Prompt tokens of a FITQ 2.0 model between two decode steps: one box reads them in less than three seconds. */
inline constexpr int kPrefillTokensWhileDecoding = 1024;

/** Largest number of packed decode or verify rows handled in one pass by the CUDA backend. */
inline constexpr int kHy4CudaPackedRows = 32;

/** Returns the draft width of `slots` writing slots of a FITQ 2.0 model when `k` drafts are asked for. */
inline int fitq2_draft_k(int slots, int k) noexcept {
    if (slots <= 0 || k <= 0) return 0;
    return std::max(0, std::min(k, kHy4CudaPackedRows / slots - 1));
}

/** Prefill tokens that the IndexPool search scores in one step. */
inline constexpr int kIndexScoreRows = 128;

/** Largest width of one Engram head: three warps with four values for each thread. */
inline constexpr int kMaxEngramHeadWidth = 384;

/** Largest hidden size: the vectorised kernels use one thread for eight values. */
inline constexpr int kMaxHiddenSize = 8192;

/** Throws unless every size of `cfg` fits the fixed tables and buffers of the CUDA kernels. */
inline void check_model_limits(const Hy4FlashConfig& cfg) {
    const auto require = [](bool ok, const std::string& what) {
        if (!ok) throw std::runtime_error("Hy4Flash: this checkpoint does not fit the CUDA kernels: " + what);
    };
    const auto at_most = [&require](const char* name, int value, int limit) {
        require(value >= 1 && value <= limit,
                std::string(name) + " is " + std::to_string(value) + ", supported are 1 to " + std::to_string(limit));
    };
    at_most("n_routed_experts", cfg.n_routed_experts, kMaxRoutedExperts);
    at_most("num_experts_per_tok", cfg.num_experts_per_tok, kMaxExpertsPerToken);
    at_most("n_shared_experts", cfg.n_shared_experts, 1);
    at_most("routed_expert_hidden_size", cfg.routed_expert_hidden_size, kMaxExpertWidth);
    at_most("moe_intermediate_size", cfg.moe_intermediate_size, kMaxExpertWidth);
    at_most("qk_nope_head_dim", cfg.qk_nope_head_dim, kMaxQueryNopeWidth);
    at_most("compressed_indexer_compress_ratio", cfg.compressed_indexer_compress_ratio, kMaxIndexRatio);
    if (cfg.use_compressed_indexer) {
        at_most("compressed_indexer_num_attention_heads", cfg.compressed_indexer_num_attention_heads, kMaxIndexHeads);
        at_most("compressed_indexer_head_dim", cfg.compressed_indexer_head_dim, kMaxIndexHeadWidth);
        require(cfg.compressed_indexer_head_dim % 8 == 0, "compressed_indexer_head_dim must be a multiple of 8");
        at_most("compressed_indexer_candidate_topk", cfg.compressed_indexer_candidate_topk,
                kMaxSelectedGroups * cfg.compressed_indexer_compress_ratio);
        require(cfg.compressed_indexer_candidate_topk % cfg.compressed_indexer_compress_ratio == 0,
                "compressed_indexer_candidate_topk must be a multiple of compressed_indexer_compress_ratio");
    }
    at_most("hidden_size", cfg.hidden_size, kMaxHiddenSize);
    for (const auto& [name, width] : {std::pair{"hidden_size", cfg.hidden_size}, std::pair{"q_lora_rank", cfg.q_lora_rank},
                                      std::pair{"intermediate_size", cfg.intermediate_size},
                                      std::pair{"moe_intermediate_size", cfg.moe_intermediate_size},
                                      std::pair{"routed_expert_hidden_size", cfg.routed_expert_hidden_size}}) {
        require(width >= 16 && width % 16 == 0, std::string(name) + " must be a multiple of 16");
    }
    require(cfg.hc_mult == 4, "hc_mult is " + std::to_string(cfg.hc_mult) + ", supported is 4");
    require(cfg.swa_qk_nope_head_dim == cfg.qk_nope_head_dim && cfg.swa_qk_rope_head_dim == cfg.qk_rope_head_dim &&
                cfg.swa_v_head_dim == cfg.v_head_dim,
            "sliding-window layers must have the head sizes of the other layers");
    if (!cfg.engram_layer_ids.empty()) at_most("Engram head width", cfg.engram_head_dim(), kMaxEngramHeadWidth);
}

}
}
