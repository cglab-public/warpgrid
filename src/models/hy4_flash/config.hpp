#pragma once
#include "json.hpp"
#include "model_config_loader.hpp"
#include <cmath>
#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace ink {

/** Epsilon of every RMSNorm inside the Engram layer (FP32 machine epsilon, unlike `rms_norm_eps`). */
inline constexpr float kHy4EngramNormEps = 1.1920929e-7f;

static constexpr int kHy4FlashDefaultIndexDim = 128;

/** Quantization format detected from Hy4.1-flash `config.json`. */
enum class Hy4FlashQuantMethod {
    None,
    CompressedTensors,
    Fitq2,
};

/** Configuration for HYV4FlashForConditionalGeneration (`model_type: hy_v4_flash`). */
struct Hy4FlashConfig {
    int vocab_size = 120832;
    int unpadded_vocab_size = 120832;
    int hidden_size = 3072;
    int num_hidden_layers = 42;
    float rms_norm_eps = 1e-5f;
    int max_position_embeddings = 1048576;
    bool tie_word_embeddings = false;
    bool enable_lm_head_fp32 = true;

    bool enable_ihc = true;
    int hc_mult = 4;
    float hc_magnitude = 2.0f;
    float hc_eps = 1e-6f;

    int num_attention_heads = 32;
    int num_key_value_heads = 32;
    int swa_num_attention_heads = 64;
    int q_lora_rank = 1024;
    int kv_lora_rank = 512;
    int qk_nope_head_dim = 192;
    int qk_rope_head_dim = 64;
    int qk_head_dim = 256;
    int v_head_dim = 256;
    int swa_qk_nope_head_dim = 192;
    int swa_qk_rope_head_dim = 64;
    int swa_v_head_dim = 256;
    bool attention_bias = false;
    bool gated_mla = true;
    std::string gating_type = "elementwise";
    bool learnable_sink = true;
    bool sandwich_norm = true;
    bool dsa_skip_attn_post_norm = false;
    bool qk_norm = true;
    int sliding_window = 512;
    int sliding_window_size = 512;
    int rel_extent = 0;
    float final_logit_softcapping = 0.0f;

    float rope_theta_sparse = 10000000.0f;
    float rope_theta_swa = 10000.0f;
    bool mrope_interleaved = true;
    std::vector<int> mrope_section = {12, 10, 10};

    bool use_compressed_indexer = true;
    int compressed_indexer_compress_ratio = 4;
    int compressed_indexer_num_attention_heads = 16;
    int compressed_indexer_head_dim = 128;
    int compressed_indexer_group_topk = 512;
    int compressed_indexer_candidate_topk = 2048;
    bool compressed_indexer_skip_fine_select = true;
    std::string compressed_indexer_key_pooling = "gated";
    int index_topk = 2048;

    int first_k_dense_replace = 1;
    int intermediate_size = 13824;
    int moe_intermediate_size = 1536;
    int routed_expert_hidden_size = 1536;
    int n_routed_experts = 512;
    int n_shared_experts = 1;
    int num_experts_per_tok = 16;
    int n_group = 1;
    int topk_group = 1;
    bool norm_topk_prob = true;
    bool moe_router_use_sigmoid = true;
    bool moe_router_enable_expert_bias = true;
    float routed_scaling_factor = 3.998f;
    float swiglu_limit = 10.0f;

    std::vector<std::string> layer_types;
    std::vector<std::string> mlp_layer_types;

    std::vector<int> engram_layer_ids = {2, 12, 22, 32};
    int engram_max_ngram_size = 3;
    int engram_n_embed_per_ngram = 768;
    int engram_n_head_per_ngram = 8;
    int engram_pad_id = 120002;
    int engram_lookup_table_size = 120818;
    int engram_seed = 0;
    bool engram_fp8_embedding = false;
    std::map<int, std::vector<std::vector<int64_t>>> engram_layer_head_vocab_sizes;

    int bos_token_id = 120000;
    int pad_token_id = 120002;
    int eos_token_id = 120025;
    int image_token_id = 120120;
    int video_token_id = -1;

    Hy4FlashQuantMethod quant_method = Hy4FlashQuantMethod::None;
    int ct_fp8_block_rows = 128;
    int ct_fp8_block_cols = 128;
    int ct_int4_group_size = 128;
    std::string fitq2_manifest_file = "fitq_manifest.json";

    int dfly_num_hidden_layers = 0;
    int dfly_block_size = 8;
    int dfly_context_local_window = 512;
    int dfly_mask_token_id = 120002;
    int dfly_target_index_layer = 37;
    int dfly_target_index_topk = 2048;
    std::vector<int> dfly_target_kv_layers;
    bool dfly_enable_logit_correction = false;
    bool dfly_enable_confidence_head = false;
    bool dfly_has_own_lm_head = false;

    /** Returns true when 0-based decoder layer `layer_idx` is a sliding-window attention layer. */
    bool is_swa_layer(int layer_idx) const noexcept {
        if (layer_idx >= 0 && layer_idx < static_cast<int>(layer_types.size())) {
            return layer_types[static_cast<size_t>(layer_idx)] == "sliding_attention";
        }
        return !(layer_idx == 0 || layer_idx == 1 || (layer_idx > 1 && (layer_idx - 1) % 4 == 0));
    }

    /** Returns true when 0-based decoder layer `layer_idx` uses a dense FFN instead of LatentMoE. */
    bool is_dense_layer(int layer_idx) const noexcept {
        if (layer_idx >= 0 && layer_idx < static_cast<int>(mlp_layer_types.size())) {
            return mlp_layer_types[static_cast<size_t>(layer_idx)] == "dense";
        }
        return layer_idx < first_k_dense_replace;
    }

    /** Returns the number of attention heads for 0-based decoder layer `layer_idx`. */
    int heads_for_layer(int layer_idx) const noexcept {
        return is_swa_layer(layer_idx) ? swa_num_attention_heads : num_attention_heads;
    }

    /** Returns the RoPE base theta for 0-based decoder layer `layer_idx`. */
    float rope_theta_for_layer(int layer_idx) const noexcept {
        return is_swa_layer(layer_idx) ? rope_theta_swa : rope_theta_sparse;
    }

    /** Returns the attention softmax scale `1 / sqrt(qk_nope_head_dim + qk_rope_head_dim)`. */
    float attention_softmax_scale(int layer_idx) const noexcept {
        const int dim = is_swa_layer(layer_idx)
                            ? (swa_qk_nope_head_dim + swa_qk_rope_head_dim)
                            : (qk_nope_head_dim + qk_rope_head_dim);
        return 1.0f / std::sqrt(static_cast<float>(dim));
    }

    /** Returns the 0-based index into `engram_layer_ids` if layer `layer_idx` has Engram, else -1. */
    int engram_index_for_layer(int layer_idx) const noexcept {
        const int one_based = layer_idx + 1;
        for (size_t i = 0; i < engram_layer_ids.size(); ++i) {
            if (engram_layer_ids[i] == one_based) return static_cast<int>(i);
        }
        return -1;
    }

    /** Returns total number of Engram hash columns `(max_ngram_size - 1) * n_head_per_ngram`. */
    int engram_total_heads() const noexcept {
        return (engram_max_ngram_size > 1 ? (engram_max_ngram_size - 1) : 0) * engram_n_head_per_ngram;
    }

    /** Returns per-head embedding dimension `engram_n_embed_per_ngram / engram_n_head_per_ngram`. */
    int engram_head_dim() const noexcept {
        return engram_n_head_per_ngram > 0 ? (engram_n_embed_per_ngram / engram_n_head_per_ngram) : 0;
    }

    /** Returns the physical KV cache row capacity for decoder layer `layer_idx` (ring-buffered for SWA layers). */
    int kv_cache_capacity(int layer_idx, int max_seq_len, int max_chunk) const noexcept {
        if (max_seq_len <= 0) return 0;
        if (!is_swa_layer(layer_idx) || sliding_window <= 0) return max_seq_len;
        const int margin = (max_chunk > 1024) ? max_chunk : 1024;
        const int ring_cap = sliding_window + margin;
        return (ring_cap < max_seq_len) ? ring_cap : max_seq_len;
    }

    /** Returns the ring-buffer row capacity for IndexPool `idx_token_k_cache`, aligned to `compressed_indexer_compress_ratio`. */
    int idx_token_k_capacity(int max_seq_len, int max_chunk) const noexcept {
        if (max_seq_len <= 0) return 0;
        const int ratio = (compressed_indexer_compress_ratio > 0) ? compressed_indexer_compress_ratio : 4;
        const int raw = ((max_chunk > 1024) ? max_chunk : 1024) + 64;
        const int aligned = ((raw + ratio - 1) / ratio) * ratio;
        return (aligned < max_seq_len) ? aligned : max_seq_len;
    }

    /** Returns the maximum trailing cached tokens that can be truncated in place without reading overwritten ring slots. */
    int inplace_max_truncate_for(int max_seq_len, int max_chunk) const noexcept {
        if (max_seq_len <= 0) return 0;
        int limit = max_seq_len;
        bool has_swa = false;
        for (int l = 0; l < num_hidden_layers; ++l) {
            if (is_swa_layer(l)) {
                has_swa = true;
                break;
            }
        }
        if (has_swa && sliding_window > 0) {
            const int margin = (max_chunk > 1024) ? max_chunk : 1024;
            const int ring_cap = sliding_window + margin;
            if (ring_cap < max_seq_len) {
                const int swa_slack = ring_cap - sliding_window;
                if (swa_slack < limit) limit = swa_slack;
            }
        }
        if (use_compressed_indexer) {
            const int ratio = (compressed_indexer_compress_ratio > 0) ? compressed_indexer_compress_ratio : 4;
            const int idx_cap = idx_token_k_capacity(max_seq_len, max_chunk);
            if (idx_cap < max_seq_len) {
                const int idx_slack = (idx_cap > ratio - 1) ? (idx_cap - (ratio - 1)) : 0;
                if (idx_slack < limit) limit = idx_slack;
            }
        }
        return limit;
    }

    /** Returns total KV + IndexPool cache bytes allocated per slot across all layers. */
    size_t kv_cache_bytes_per_slot(int max_seq_len, int max_chunk, bool fp8_full_kv) const noexcept {
        if (max_seq_len <= 0) return 0u;
        const size_t kv_stride = static_cast<size_t>(kv_lora_rank + qk_rope_head_dim);
        const int ratio = (compressed_indexer_compress_ratio > 0) ? compressed_indexer_compress_ratio : 4;
        const size_t max_groups = static_cast<size_t>((max_seq_len + ratio - 1) / ratio);
        const size_t idx_tok_cap = static_cast<size_t>(idx_token_k_capacity(max_seq_len, max_chunk));
        const size_t idx_dim = static_cast<size_t>(compressed_indexer_head_dim);
        size_t total = 0u;
        for (int l = 0; l < num_hidden_layers; ++l) {
            const size_t cap = static_cast<size_t>(kv_cache_capacity(l, max_seq_len, max_chunk));
            if (is_swa_layer(l)) {
                total += cap * kv_stride * 2u;
            } else {
                if (fp8_full_kv) {
                    total += cap * kv_stride * 1u + cap * 2u * sizeof(float);
                } else {
                    total += cap * kv_stride * 2u;
                }
                total += idx_tok_cap * idx_dim * 2u;
                total += ((max_groups > 0u) ? max_groups : 1u) * idx_dim * 2u;
            }
        }
        return total;
    }

    /** Validates structural invariants of the Hy4.1-flash configuration. */
    void validate() const {
        if (num_hidden_layers <= 0) throw std::invalid_argument("Hy4Flash: num_hidden_layers must be > 0");
        if (hidden_size <= 0) throw std::invalid_argument("Hy4Flash: hidden_size must be > 0");
        if (vocab_size <= 0) throw std::invalid_argument("Hy4Flash: vocab_size must be > 0");
        if (kv_lora_rank != 512 || qk_rope_head_dim != 64) {
            throw std::invalid_argument("Hy4Flash: requires kv_lora_rank=512 and qk_rope_head_dim=64");
        }
        if (enable_ihc && hc_mult < 1) throw std::invalid_argument("Hy4Flash: hc_mult must be >= 1");
        if (num_attention_heads <= 0 || swa_num_attention_heads <= 0) {
            throw std::invalid_argument("Hy4Flash: attention head counts must be > 0");
        }
        if (!layer_types.empty() && static_cast<int>(layer_types.size()) != num_hidden_layers) {
            throw std::invalid_argument("Hy4Flash: layer_types length must equal num_hidden_layers");
        }
        if (!mlp_layer_types.empty() && static_cast<int>(mlp_layer_types.size()) != num_hidden_layers) {
            throw std::invalid_argument("Hy4Flash: mlp_layer_types length must equal num_hidden_layers");
        }
        if (compressed_indexer_compress_ratio != 2 && compressed_indexer_compress_ratio != 4 &&
            compressed_indexer_compress_ratio != 8 && compressed_indexer_compress_ratio != 16) {
            throw std::invalid_argument("Hy4Flash: compressed_indexer_compress_ratio must be 2/4/8/16");
        }
        if (compressed_indexer_group_topk < 2) {
            throw std::invalid_argument("Hy4Flash: compressed_indexer_group_topk must be >= 2");
        }
        if (compressed_indexer_head_dim != kHy4FlashDefaultIndexDim) {
            throw std::invalid_argument("Hy4Flash: compressed_indexer_head_dim must be 128");
        }
        if (num_experts_per_tok < 1 || num_experts_per_tok > n_routed_experts) {
            throw std::invalid_argument("Hy4Flash: num_experts_per_tok out of range");
        }
        if (routed_expert_hidden_size <= 0) {
            throw std::invalid_argument("Hy4Flash: routed_expert_hidden_size must be > 0");
        }
        if (!engram_layer_ids.empty()) {
            if (!enable_ihc) throw std::invalid_argument("Hy4Flash: Engram requires enable_ihc=true");
            if (engram_max_ngram_size < 2 || engram_n_head_per_ngram < 1 ||
                (engram_n_embed_per_ngram % engram_n_head_per_ngram) != 0) {
                throw std::invalid_argument("Hy4Flash: invalid Engram n-gram / head dimensions");
            }
            for (int lid : engram_layer_ids) {
                if (lid < 1 || lid > num_hidden_layers) {
                    throw std::invalid_argument("Hy4Flash: engram_layer_ids must be 1-based layer indices");
                }
            }
        }
    }

    /** Returns true if a parsed JSON root describes a `hy_v4_flash` checkpoint. */
    static bool is_hy4_flash_json(const json::Value& root) {
        return cfg::matches_config_identity(
            root,
            {"hy_v4_flash", "hy_v4_flash_vl"},
            {"HYV4FlashForConditionalGeneration", "HYV4FlashVLForConditionalGeneration", "HYV4FlashForCausalLM"},
            {},
            true);
    }

    /** Returns true if `model_dir/config.json` describes a `hy_v4_flash` checkpoint. */
    static bool is_hy4_flash_model_dir(const std::string& model_dir) {
        json::Value root;
        return cfg::try_parse_dir_config_json(model_dir, root) && is_hy4_flash_json(root);
    }

    /** Parses a `Hy4FlashConfig` from a HuggingFace `config.json` root object. */
    static Hy4FlashConfig parse_json(const json::Value& root) {
        Hy4FlashConfig c;
        const json::Value& tc = cfg::unwrap_text_config(root);

        c.vocab_size = cfg::get_int(tc, "vocab_size", c.vocab_size);
        c.unpadded_vocab_size = c.vocab_size;
        c.hidden_size = cfg::get_int(tc, "hidden_size", c.hidden_size);
        c.num_hidden_layers = cfg::get_int(tc, "num_hidden_layers", c.num_hidden_layers);
        c.rms_norm_eps = cfg::get_float(tc, "rms_norm_eps", c.rms_norm_eps);
        c.max_position_embeddings = cfg::get_int(tc, "max_position_embeddings", c.max_position_embeddings);
        c.tie_word_embeddings = cfg::get_bool(tc, "tie_word_embeddings", c.tie_word_embeddings);
        c.enable_lm_head_fp32 = cfg::get_bool(tc, "enable_lm_head_fp32", c.enable_lm_head_fp32);

        c.enable_ihc = cfg::get_bool(tc, "enable_ihc", c.enable_ihc);
        c.hc_mult = cfg::get_int(tc, "hc_mult", c.hc_mult);
        c.hc_magnitude = cfg::get_float(tc, "hc_magnitude", c.hc_magnitude);
        c.hc_eps = cfg::get_float(tc, "hc_eps", c.hc_eps);

        c.num_attention_heads = cfg::get_int(tc, "num_attention_heads", c.num_attention_heads);
        c.num_key_value_heads = cfg::get_int(tc, "num_key_value_heads", c.num_attention_heads);
        c.swa_num_attention_heads = cfg::get_int(tc, "swa_num_attention_heads", c.num_attention_heads);
        c.q_lora_rank = cfg::get_int(tc, "q_lora_rank", c.q_lora_rank);
        c.kv_lora_rank = cfg::get_int(tc, "kv_lora_rank", c.kv_lora_rank);
        c.qk_nope_head_dim = cfg::get_int(tc, "qk_nope_head_dim", c.qk_nope_head_dim);
        c.qk_rope_head_dim = cfg::get_int(tc, "qk_rope_head_dim", c.qk_rope_head_dim);
        c.qk_head_dim = cfg::get_int(tc, "qk_head_dim", c.qk_nope_head_dim + c.qk_rope_head_dim);
        c.v_head_dim = cfg::get_int(tc, "v_head_dim", c.v_head_dim);
        c.swa_qk_nope_head_dim = cfg::get_int(tc, "swa_qk_nope_head_dim", c.qk_nope_head_dim);
        c.swa_qk_rope_head_dim = cfg::get_int(tc, "swa_qk_rope_head_dim", c.qk_rope_head_dim);
        c.swa_v_head_dim = cfg::get_int(tc, "swa_v_head_dim", c.v_head_dim);
        c.attention_bias = cfg::get_bool(tc, "attention_bias", c.attention_bias);
        c.gated_mla = cfg::get_bool(tc, "gated_mla", c.gated_mla);
        c.gating_type = cfg::get_str(tc, "gating_type", c.gating_type);
        c.learnable_sink = cfg::get_bool(tc, "learnable_sink", c.learnable_sink);
        c.sandwich_norm = cfg::get_bool(tc, "sandwich_norm", c.sandwich_norm);
        c.dsa_skip_attn_post_norm = cfg::get_bool(tc, "dsa_skip_attn_post_norm", c.dsa_skip_attn_post_norm);
        c.qk_norm = cfg::get_bool(tc, "qk_norm", c.qk_norm);
        c.sliding_window = cfg::get_int(tc, "sliding_window", c.sliding_window);
        c.sliding_window_size = c.sliding_window;

        if (const auto* rp = cfg::get_object(tc, "rope_parameters")) {
            auto parse_rope_sub = [&](const json::Value* sub, float& theta_out) {
                if (sub == nullptr) return;
                theta_out = cfg::get_float(*sub, "rope_theta", theta_out);
                c.mrope_interleaved = cfg::get_bool(*sub, "mrope_interleaved", c.mrope_interleaved);
                cfg::read_int_array(*sub, "mrope_section", c.mrope_section);
            };
            parse_rope_sub(cfg::get_object(*rp, "sliding_attention"), c.rope_theta_swa);
            parse_rope_sub(cfg::get_object(*rp, "deepseek_sparse_attention"), c.rope_theta_sparse);
            parse_rope_sub(cfg::get_object(*rp, "indexed_attention"), c.rope_theta_sparse);
            parse_rope_sub(cfg::get_object(*rp, "sparse_attention"), c.rope_theta_sparse);
            if (rp->contains("rope_theta") && (*rp)["rope_theta"].is_number()) {
                c.rope_theta_sparse = cfg::get_float(*rp, "rope_theta", c.rope_theta_sparse);
                c.rope_theta_swa = c.rope_theta_sparse;
            }
        }

        c.use_compressed_indexer = cfg::get_bool(tc, "use_compressed_indexer", c.use_compressed_indexer);
        c.compressed_indexer_compress_ratio = cfg::get_int(tc, "compressed_indexer_compress_ratio", c.compressed_indexer_compress_ratio);
        c.compressed_indexer_num_attention_heads = cfg::get_int_any(
            tc, {"compressed_indexer_num_attention_heads", "index_n_heads"}, c.compressed_indexer_num_attention_heads);
        c.compressed_indexer_head_dim = cfg::get_int_any(
            tc, {"compressed_indexer_head_dim", "index_head_dim"}, c.compressed_indexer_head_dim);
        c.compressed_indexer_group_topk = cfg::get_int(tc, "compressed_indexer_group_topk", c.compressed_indexer_group_topk);
        c.compressed_indexer_candidate_topk = cfg::get_int(tc, "compressed_indexer_candidate_topk", c.compressed_indexer_candidate_topk);
        c.compressed_indexer_skip_fine_select = cfg::get_bool(tc, "compressed_indexer_skip_fine_select", c.compressed_indexer_skip_fine_select);
        c.compressed_indexer_key_pooling = cfg::get_str(tc, "compressed_indexer_key_pooling", c.compressed_indexer_key_pooling);
        c.index_topk = cfg::get_int(tc, "index_topk", c.compressed_indexer_candidate_topk);

        c.first_k_dense_replace = cfg::get_int(tc, "first_k_dense_replace", c.first_k_dense_replace);
        c.intermediate_size = cfg::get_int(tc, "intermediate_size", c.intermediate_size);
        c.moe_intermediate_size = cfg::get_int(tc, "moe_intermediate_size", c.moe_intermediate_size);
        c.routed_expert_hidden_size = cfg::get_int(tc, "routed_expert_hidden_size", c.hidden_size);
        c.n_routed_experts = cfg::get_int(tc, "n_routed_experts", c.n_routed_experts);
        c.n_shared_experts = cfg::get_int(tc, "n_shared_experts", c.n_shared_experts);
        c.num_experts_per_tok = cfg::get_int(tc, "num_experts_per_tok", c.num_experts_per_tok);
        c.n_group = cfg::get_int(tc, "n_group", c.n_group);
        c.topk_group = cfg::get_int(tc, "topk_group", c.topk_group);
        c.norm_topk_prob = cfg::get_bool(tc, "norm_topk_prob", c.norm_topk_prob);
        c.moe_router_use_sigmoid = cfg::get_bool(tc, "moe_router_use_sigmoid", c.moe_router_use_sigmoid);
        c.moe_router_enable_expert_bias = cfg::get_bool(tc, "moe_router_enable_expert_bias", c.moe_router_enable_expert_bias);
        c.routed_scaling_factor = cfg::get_float(tc, "routed_scaling_factor", c.routed_scaling_factor);
        c.swiglu_limit = cfg::get_float(tc, "swiglu_limit", c.swiglu_limit);

        cfg::read_str_array(tc, "layer_types", c.layer_types);
        cfg::read_str_array(tc, "mlp_layer_types", c.mlp_layer_types);

        if (tc.contains("engram_layer_ids")) {
            c.engram_layer_ids.clear();
            cfg::read_int_array(tc, "engram_layer_ids", c.engram_layer_ids);
        }
        c.engram_max_ngram_size = cfg::get_int(tc, "engram_max_ngram_size", c.engram_max_ngram_size);
        c.engram_n_embed_per_ngram = cfg::get_int(tc, "engram_n_embed_per_ngram", c.engram_n_embed_per_ngram);
        c.engram_n_head_per_ngram = cfg::get_int(tc, "engram_n_head_per_ngram", c.engram_n_head_per_ngram);
        c.engram_pad_id = cfg::get_int(tc, "engram_pad_id", c.engram_pad_id);
        c.engram_lookup_table_size = cfg::get_int(tc, "engram_lookup_table_size", c.engram_lookup_table_size);
        c.engram_seed = cfg::get_int(tc, "engram_seed", c.engram_seed);
        c.engram_fp8_embedding = cfg::get_bool(tc, "engram_fp8_embedding", c.engram_fp8_embedding);
        if (const auto* ev = cfg::get_object(tc, "engram_layer_head_vocab_sizes")) {
            c.engram_layer_head_vocab_sizes.clear();
            for (const auto& kv : ev->obj) {
                int lid = std::stoi(kv.first);
                std::vector<std::vector<int64_t>> orders;
                if (kv.second.is_array()) {
                    for (const auto& order_val : kv.second.arr) {
                        std::vector<int64_t> primes;
                        if (order_val.is_array()) {
                            for (const auto& p : order_val.arr) {
                                if (p.is_number()) primes.push_back(p.as_i64());
                            }
                        }
                        orders.push_back(std::move(primes));
                    }
                }
                c.engram_layer_head_vocab_sizes[lid] = std::move(orders);
            }
        }

        c.bos_token_id = cfg::get_int(tc, "bos_token_id", c.bos_token_id);
        c.pad_token_id = cfg::get_int(tc, "pad_token_id", c.pad_token_id);
        c.eos_token_id = cfg::get_int(tc, "eos_token_id", c.eos_token_id);
        c.image_token_id = cfg::get_int(root, "image_token_id", c.image_token_id);
        c.video_token_id = cfg::get_int(root, "video_token_id", c.video_token_id);

        if (const auto* qc = cfg::get_object_fallback(root, tc, "quantization_config")) {
            const std::string qm = cfg::get_str(*qc, "quant_method", "");
            if (qm == "compressed-tensors") {
                c.quant_method = Hy4FlashQuantMethod::CompressedTensors;
                if (const auto* cg = cfg::get_object(*qc, "config_groups")) {
                    if (const auto* lf = cfg::get_object(*cg, "linear_fp8")) {
                        if (const auto* w = cfg::get_object(*lf, "weights")) {
                            std::vector<int> bs;
                            if (cfg::read_int_array(*w, "block_structure", bs) && bs.size() >= 2) {
                                c.ct_fp8_block_rows = bs[0];
                                c.ct_fp8_block_cols = bs[1];
                            }
                        }
                    }
                    if (const auto* mi = cfg::get_object(*cg, "moe_int4")) {
                        if (const auto* w = cfg::get_object(*mi, "weights")) {
                            c.ct_int4_group_size = cfg::get_int(*w, "group_size", c.ct_int4_group_size);
                        }
                    }
                }
            } else if (qm == "fitq" || qm == "fitq2") {
                c.quant_method = Hy4FlashQuantMethod::Fitq2;
                c.fitq2_manifest_file = cfg::get_str(*qc, "manifest", c.fitq2_manifest_file);
            }
        }

        c.dfly_num_hidden_layers = cfg::get_int(root, "dfly_num_hidden_layers", c.dfly_num_hidden_layers);
        c.dfly_block_size = cfg::get_int(root, "dfly_block_size", c.dfly_block_size);
        c.dfly_context_local_window = cfg::get_int(root, "dfly_context_local_window", c.dfly_context_local_window);
        c.dfly_mask_token_id = cfg::get_int(root, "dfly_mask_token_id", c.dfly_mask_token_id);
        c.dfly_target_index_layer = cfg::get_int(root, "dfly_target_index_layer", c.dfly_target_index_layer);
        c.dfly_target_index_topk = cfg::get_int(root, "dfly_target_index_topk", c.dfly_target_index_topk);
        c.dfly_enable_logit_correction = cfg::get_bool(root, "dfly_enable_logit_correction", c.dfly_enable_logit_correction);
        c.dfly_enable_confidence_head = cfg::get_bool(root, "dfly_enable_confidence_head", c.dfly_enable_confidence_head);
        c.dfly_has_own_lm_head = cfg::get_bool(root, "dfly_has_own_lm_head", c.dfly_has_own_lm_head);
        cfg::read_int_array(root, "dfly_target_kv_layers", c.dfly_target_kv_layers);

        return c;
    }

    /** Loads and validates `Hy4FlashConfig` from `model_dir/config.json`. */
    static Hy4FlashConfig load(const std::string& model_dir) {
        Hy4FlashConfig c = parse_json(cfg::load_dir_config_json(model_dir, "Hy4Flash: cannot open "));
        c.validate();
        return c;
    }
};

}
