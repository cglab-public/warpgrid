#pragma once
#include "models/hy4_flash/batch_plan.hpp"
#include "models/hy4_flash/config.hpp"
#include "models/hy4_flash/dfly_config.hpp"
#include "models/hy4_flash/vision.hpp"
#include <algorithm>
#include <stdexcept>
#include <string>

namespace ink {
namespace hy4_metal {

/** Largest number of packed decode or verify rows accepted in one Metal forward pass. */
inline constexpr int kMaxPackedRows = 32;

/** Returns the Metal speculative draft width for `B` active slots within one packed forward pass. */
inline int batch_draft_k(int B, int k) noexcept {
    if (B <= 0 || k <= 0) return 0;
    return std::max(0, std::min(k, kMaxPackedRows / B - 1));
}

/** Throws an error that names `rule` when `ok` is false. */
inline void require_size(bool ok, const char* rule) {
    if (!ok) throw std::runtime_error(std::string("Hy4Flash Metal: unsupported model size; needed: ") + rule);
}

/** Throws when a size of the text model or its draft layers exceeds what the kernels and scratch buffers support. */
inline void check_text_geometry(const Hy4FlashConfig& cfg, const Hy4FlashDFlyConfig& draft) {
    const int ratio = cfg.compressed_indexer_compress_ratio, topk = cfg.compressed_indexer_candidate_topk;
    const int index_heads = cfg.compressed_indexer_num_attention_heads;
    const int widest_row = std::max(cfg.intermediate_size, std::max(cfg.num_attention_heads, cfg.swa_num_attention_heads) * cfg.v_head_dim);
    require_size(cfg.hidden_size <= 4096 && cfg.hidden_size % 128 == 0, "hidden_size <= 4096 in steps of 128");
    require_size(cfg.hc_mult >= 1 && cfg.hc_mult <= 4, "1 to 4 residual streams");
    require_size(
        cfg.swa_qk_nope_head_dim == cfg.qk_nope_head_dim && cfg.swa_qk_rope_head_dim == cfg.qk_rope_head_dim &&
            cfg.swa_v_head_dim == cfg.v_head_dim,
        "the same head sizes in sliding-window and full attention");
    require_size(cfg.qk_nope_head_dim >= 64 && cfg.qk_nope_head_dim % 64 == 0 && cfg.v_head_dim >= 64 && cfg.v_head_dim % 64 == 0,
                 "attention head sizes in steps of 64");
    require_size(cfg.qk_nope_head_dim + cfg.qk_rope_head_dim <= cfg.v_head_dim, "query heads of at most v_head_dim values");
    require_size(widest_row <= 131072, "MLP and value rows of at most 131072 values");
    require_size(std::max({cfg.hidden_size, cfg.q_lora_rank, cfg.routed_expert_hidden_size}) <= widest_row,
                 "hidden_size, q_lora_rank and routed_expert_hidden_size of at most the widest MLP or value row");
    require_size(cfg.n_routed_experts <= 1024, "n_routed_experts <= 1024");
    require_size(cfg.num_experts_per_tok <= 32, "num_experts_per_tok <= 32");
    require_size(cfg.moe_intermediate_size % 128 == 0 && cfg.routed_expert_hidden_size % 128 == 0, "expert sizes in steps of 128");
    require_size(static_cast<int64_t>(cfg.n_shared_experts) * cfg.moe_intermediate_size <= cfg.intermediate_size,
                 "shared experts of at most intermediate_size");
    require_size(ratio >= 1 && ratio <= 16, "compressed_indexer_compress_ratio <= 16");
    require_size(index_heads >= 1 && index_heads <= 16, "1 to 16 compressed_indexer_num_attention_heads");
    require_size(topk >= 2 * ratio && topk % ratio == 0, "compressed_indexer_candidate_topk of at least two groups, in whole groups");
    require_size(cfg.engram_layer_ids.size() <= 4u && (cfg.engram_layer_ids.empty() || cfg.engram_head_dim() == 96),
                 "at most four Engram layers with heads of 96 values");
    if (!draft.enabled()) return;
    require_size(draft.target_index_topk == topk, "a draft target_index_topk equal to compressed_indexer_candidate_topk");
    require_size(draft.intermediate_size <= cfg.intermediate_size, "a draft intermediate_size of at most intermediate_size");
    require_size(!draft.enable_logit_correction ||
                     (draft.logit_correction_intermediate_size <= cfg.intermediate_size && draft.logit_correction_rank % 4 == 0),
                 "logit_correction with at most intermediate_size values and a rank in steps of 4");
}

/** Throws when the vision tower does not fit its kernels, its scratch, or the text embeddings of width `hidden`. */
inline void check_vision_geometry(const hy4_vision::VisionConfig& cfg, int hidden) {
    require_size(cfg.out_hidden == hidden, "a vision projector with the width of the text model");
    require_size(cfg.head_dim() <= 72 && cfg.head_dim() % 4 == 0, "vision heads of at most 72 values in steps of 4");
    require_size(cfg.out_hidden <= static_cast<int64_t>(cfg.hidden) * cfg.merge * cfg.merge, "a vision projector of at most the merged tower width");
}

}
}
