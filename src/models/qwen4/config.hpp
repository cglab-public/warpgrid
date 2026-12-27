#pragma once
#include "json.hpp"
#include "model_config_loader.hpp"
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace ink {

struct Qwen4Config {
    int vocab_size = 248320;
    int hidden_size = 2048;
    int num_hidden_layers = 40;
    float rms_norm_eps = 1e-6f;
    int max_position_embeddings = 1048576;
    bool tie_word_embeddings = false;
    int bos_token_id = 248044;
    int eos_token_id = 248044;
    int im_end_token_id = 248046;

    // Hyper-Connections (Qwen4MoeTextGatedResidual)
    int hc_count = 4;
    int hc_lowrank = 256;

    // Layer schedule: true = linear_attention (Gated DeltaNet), false = full_attention (QSA)
    std::vector<bool> is_linear_layer;

    // Gated DeltaNet (linear_attention)
    int linear_conv_kernel_dim = 4;
    int linear_num_key_heads = 16;
    int linear_key_head_dim = 128;
    int linear_num_value_heads = 32;
    int linear_value_head_dim = 128;
    std::string output_gate_type = "sigmoid";

    // Full Attention + QSA Indexer
    int num_attention_heads = 16;
    int num_key_value_heads = 2;
    int head_dim = 256;
    float partial_rotary_factor = 0.25f;
    float rope_theta = 10000000.0f;
    int rotary_dim = 64; // head_dim * partial_rotary_factor

    int indexer_budget = 2048;
    int indexer_compress_ratio = 4;
    int indexer_head_dim = 128;
    int indexer_kv_heads = 1;
    int indexer_n_heads = 4;

    // MoE
    int num_experts = 256;
    int num_experts_per_tok = 8;
    int moe_intermediate_size = 512;
    int shared_expert_intermediate_size = 512;
    bool norm_topk_prob = true;

    // Per-Layer N-gram Embedding (PLE)
    std::vector<int> ple_layer_ids; // 1-indexed in config.json (e.g. [2] -> layer_idx = 1)
    int ple_embed_dim = 2048;
    int ple_conv_kernel_size = 4;
    int ngram_size = 3;
    int heads_per_ngram = 8;
    int64_t ngram_vocab_size_base = 10000000;
    int make_ngram_vocab_size_divisible_by = 512;
    int split_ngram_parts = 128;
    int seed = 1234;

    // MTP
    int mtp_num_hidden_layers = 1;
    bool mtp_hybrid = true;

    bool has_vision = false;
    int vision_depth = 27;
    int vision_hidden_size = 1152;
    int vision_intermediate_size = 4304;
    int vision_num_heads = 16;
    int vision_in_channels = 3;
    int vision_patch_size = 16;
    int vision_spatial_merge_size = 2;
    int vision_temporal_patch_size = 2;
    int vision_num_position_embeddings = 2304;
    int vision_out_hidden_size = 2048;
    float vision_layer_norm_eps = 1e-6f;
    float vision_rope_theta = 10000.0f;
    int image_token_id = 248056;
    int vision_start_token_id = 248053;
    int vision_end_token_id = 248054;

    // Compatibility fields for OpenAIServer<ModelT>
    int unpadded_vocab_size = 248320;
    int sliding_window_size = 2048;
    int rel_extent = 0;
    float final_logit_softcapping = 0.0f;

    bool is_linear(int layer_idx) const {
        return layer_idx >= 0 && layer_idx < (int)is_linear_layer.size() && is_linear_layer[layer_idx];
    }

    int ple_index_for_layer(int layer_idx) const {
        for (size_t i = 0; i < ple_layer_ids.size(); ++i) {
            if (ple_layer_ids[i] == layer_idx + 1) return (int)i;
        }
        return -1;
    }

    int num_linear_layers() const {
        int n = 0;
        for (bool b : is_linear_layer) if (b) ++n;
        return n;
    }

    int num_full_layers() const {
        return num_hidden_layers - num_linear_layers();
    }

    static bool is_prime(int64_t v) {
        if (v < 2) return false;
        if (v % 2 == 0) return v == 2;
        for (int64_t d = 3; d * d <= v; d += 2) {
            if (v % d == 0) return false;
        }
        return true;
    }

    static int64_t find_nth_prime_after(int64_t start, int count) {
        int64_t p = start;
        for (int i = 0; i < count; ++i) {
            ++p;
            while (!is_prime(p)) ++p;
        }
        return p;
    }

    static bool is_qwen4_model_dir(const std::string& model_dir) {
        return cfg::is_model_dir_matching(
            model_dir, {"qwen4_moe", "qwen4_moe_text"}, {}, {"Qwen4Moe"}, false);
    }

    static Qwen4Config load(const std::string& path) {
        auto root = cfg::load_json_file(path, "Cannot open Qwen4 config.json: ");
        const auto& tc = cfg::unwrap_text_config(root);

        Qwen4Config c;
        c.vocab_size = cfg::get_int(tc, "vocab_size", c.vocab_size);
        c.unpadded_vocab_size = c.vocab_size;
        c.hidden_size = cfg::get_int(tc, "hidden_size", c.hidden_size);
        c.num_hidden_layers = cfg::get_int(tc, "num_hidden_layers", c.num_hidden_layers);
        c.rms_norm_eps = cfg::get_float(tc, "rms_norm_eps", c.rms_norm_eps);
        c.max_position_embeddings = cfg::get_int(tc, "max_position_embeddings", c.max_position_embeddings);
        c.tie_word_embeddings = cfg::get_bool(tc, "tie_word_embeddings", false);
        c.bos_token_id = cfg::get_int(tc, "bos_token_id", c.bos_token_id);
        c.eos_token_id = cfg::get_eos_token_id(tc, "eos_token_id", c.eos_token_id);

        c.hc_count = cfg::get_int(tc, "hc_count", c.hc_count);
        c.hc_lowrank = cfg::get_int(tc, "hc_lowrank", c.hc_lowrank);

        int interval = cfg::get_int(tc, "full_attention_interval", 4);
        c.is_linear_layer = cfg::parse_layer_type_mask(
            tc, "layer_types", c.num_hidden_layers, "linear_attention",
            [interval](int i) { return ((i + 1) % interval != 0); });

        c.linear_conv_kernel_dim = cfg::get_int(tc, "linear_conv_kernel_dim", c.linear_conv_kernel_dim);
        c.linear_num_key_heads = cfg::get_int(tc, "linear_num_key_heads", c.linear_num_key_heads);
        c.linear_key_head_dim = cfg::get_int(tc, "linear_key_head_dim", c.linear_key_head_dim);
        c.linear_num_value_heads = cfg::get_int(tc, "linear_num_value_heads", c.linear_num_value_heads);
        c.linear_value_head_dim = cfg::get_int(tc, "linear_value_head_dim", c.linear_value_head_dim);
        c.output_gate_type = cfg::get_str(tc, "output_gate_type", c.output_gate_type);

        c.num_attention_heads = cfg::get_int(tc, "num_attention_heads", c.num_attention_heads);
        c.num_key_value_heads = cfg::get_int(tc, "num_key_value_heads", c.num_key_value_heads);
        c.head_dim = cfg::get_int(tc, "head_dim", c.head_dim);
        cfg::read_rope_params(tc, c.rope_theta, &c.partial_rotary_factor);
        c.rotary_dim = (int)std::round((double)c.head_dim * (double)c.partial_rotary_factor);

        c.indexer_budget = cfg::get_int(tc, "indexer_budget", c.indexer_budget);
        c.indexer_compress_ratio = cfg::get_int(tc, "indexer_compress_ratio", c.indexer_compress_ratio);
        c.indexer_head_dim = cfg::get_int(tc, "indexer_head_dim", c.indexer_head_dim);
        c.indexer_kv_heads = cfg::get_int(tc, "indexer_kv_heads", c.indexer_kv_heads);
        c.indexer_n_heads = cfg::get_int(tc, "indexer_n_heads", c.indexer_n_heads);

        c.num_experts = cfg::get_int(tc, "num_experts", c.num_experts);
        c.num_experts_per_tok = cfg::get_int(tc, "num_experts_per_tok", c.num_experts_per_tok);
        c.moe_intermediate_size = cfg::get_int(tc, "moe_intermediate_size", c.moe_intermediate_size);
        c.shared_expert_intermediate_size = cfg::get_int(tc, "shared_expert_intermediate_size", c.shared_expert_intermediate_size);
        c.norm_topk_prob = cfg::get_bool(tc, "norm_topk_prob", true);

        cfg::read_int_array(tc, "ple_layer_ids", c.ple_layer_ids);
        c.ple_embed_dim = cfg::get_int(tc, "ple_embed_dim", c.ple_embed_dim);
        c.ple_conv_kernel_size = cfg::get_int(tc, "ple_conv_kernel_size", c.ple_conv_kernel_size);
        c.ngram_size = cfg::get_int(tc, "ngram_size", c.ngram_size);
        c.heads_per_ngram = cfg::get_int(tc, "heads_per_ngram", c.heads_per_ngram);
        c.ngram_vocab_size_base = cfg::get_i64(tc, "ngram_vocab_size_base", c.ngram_vocab_size_base);
        c.make_ngram_vocab_size_divisible_by = cfg::get_int(tc, "make_ngram_vocab_size_divisible_by", c.make_ngram_vocab_size_divisible_by);
        c.split_ngram_parts = cfg::get_int(tc, "split_ngram_parts", c.split_ngram_parts);
        c.seed = cfg::get_int(tc, "seed", c.seed);

        c.mtp_num_hidden_layers = cfg::get_int(tc, "mtp_num_hidden_layers", c.mtp_num_hidden_layers);

        c.image_token_id = cfg::get_int(root, "image_token_id", c.image_token_id);
        c.vision_start_token_id = cfg::get_int(root, "vision_start_token_id", c.vision_start_token_id);
        c.vision_end_token_id = cfg::get_int(root, "vision_end_token_id", c.vision_end_token_id);
        bool lm_only = cfg::get_bool(root, "language_model_only", false);
        if (!lm_only) {
            if (const auto* vc = cfg::get_object(root, "vision_config")) {
                c.has_vision = true;
                c.vision_depth = cfg::get_int(*vc, "depth", c.vision_depth);
                c.vision_hidden_size = cfg::get_int(*vc, "hidden_size", c.vision_hidden_size);
                c.vision_intermediate_size = cfg::get_int(*vc, "intermediate_size", c.vision_intermediate_size);
                c.vision_num_heads = cfg::get_int(*vc, "num_heads", c.vision_num_heads);
                c.vision_in_channels = cfg::get_int(*vc, "in_channels", c.vision_in_channels);
                c.vision_patch_size = cfg::get_int(*vc, "patch_size", c.vision_patch_size);
                c.vision_spatial_merge_size = cfg::get_int(*vc, "spatial_merge_size", c.vision_spatial_merge_size);
                c.vision_temporal_patch_size = cfg::get_int(*vc, "temporal_patch_size", c.vision_temporal_patch_size);
                c.vision_num_position_embeddings = cfg::get_int(*vc, "num_position_embeddings", c.vision_num_position_embeddings);
                c.vision_out_hidden_size = cfg::get_int(*vc, "out_hidden_size", c.vision_out_hidden_size);
                c.vision_layer_norm_eps = cfg::get_float(*vc, "layer_norm_eps", c.vision_layer_norm_eps);
            }
        }
        return c;
    }
};

inline constexpr bool qwen4_rocm_verify_graph_eligible(
    bool use_cuda_graph, bool profile_stages, int L, bool has_verify_snaps,
    bool is_fitq_model, int fitq_ple_count) {
    return use_cuda_graph && !profile_stages && L >= 2 && L <= 8 &&
           has_verify_snaps && (!is_fitq_model || fitq_ple_count <= 1);
}

inline constexpr bool qwen4_rocm_use_grouped_wmma_moe(
    int T, int D, int inter, bool is_gfx11_wmma, bool is_fitq, bool is_cold, int min_t) {
    return is_gfx11_wmma && !is_fitq && !is_cold && min_t > 0 && T >= min_t &&
           D > 0 && inter > 0 && (D % 128) == 0 && (inter % 128) == 0;
}

inline constexpr bool qwen4_rocm_df2_use_nvfp4(bool fast_fp8, bool draft_nvfp4) {
    return fast_fp8 || draft_nvfp4;
}

} // namespace ink
