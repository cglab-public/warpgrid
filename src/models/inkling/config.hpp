#pragma once
#include "json.hpp"
#include "model_config_loader.hpp"
#include <set>
#include <string>
#include <vector>

struct InklingConfig {
    int vocab_size = 201024;
    int unpadded_vocab_size = 200058;
    int hidden_size = 2304;
    int num_hidden_layers = 24;
    int num_attention_heads = 24;
    int num_key_value_heads = 8;
    int head_dim = 128;
    int d_rel = 16;
    int rel_extent = 1024;
    int sliding_window_size = 1024;
    int sconv_kernel_size = 4;
    float rms_norm_eps = 1e-6f;
    float qk_l2_clip_threshold = 22.627416997969522f;
    float rel_l2_clip_threshold = 8.0f;
    float log_scaling_n_floor = 8192.0f;
    float log_scaling_alpha = 0.1f;
    float final_logit_softcapping = 30.0f;
    int n_layers_per_attn_res_block = 6;
    int n_routed_experts = 128;
    int num_experts_per_tok = 8;
    int intermediate_size = 1152;
    float mlp_gate_softcap = 4.0f;
    float mlp_up_softcap = 25.0f;
    float route_scale = 8.0f;

    // Loop config
    int loop_core_start = 6;
    int loop_core_end = 18;
    int loop_num_passes = 3;
    int loop_gate_rank = 64;

    bool has_vision = false;
    int vision_hidden_size = 1024;
    int vision_num_hidden_layers = 23;
    int vision_num_attention_heads = 16;
    int vision_intermediate_size = 4096;
    int vision_native_patch_size = 20;
    int vision_adapter_merge_size = 2;
    int vision_projection_hidden_dim = 4096;
    int vision_posemb_grid_size = 32;
    float vision_layer_norm_eps = 1e-5f;
    float vision_rope_theta = 10000.0f;

    int eos_token_id = 200006; // <|content_model_end_sampling|>
    int end_message_token_id = 200008;
    std::set<int> local_layer_ids;

    bool is_local(int layer_id) const { return local_layer_ids.count(layer_id) > 0; }
    bool is_loop_core(int layer_id) const { return layer_id >= loop_core_start && layer_id < loop_core_end; }
    int num_visits() const {
        return num_hidden_layers + (loop_num_passes - 1) * (loop_core_end - loop_core_start);
    }

    static InklingConfig load(const std::string& path) {
        auto root = ink::cfg::load_json_file(path, "Cannot open config.json: ");
        const auto& tc = ink::cfg::unwrap_text_config(root);

        InklingConfig c;
        c.eos_token_id = ink::cfg::get_eos_token_id(root, "eos_token_id", c.eos_token_id);
        c.vocab_size = ink::cfg::get_int(tc, "vocab_size", c.vocab_size);
        c.unpadded_vocab_size = ink::cfg::get_int(tc, "unpadded_vocab_size", c.unpadded_vocab_size);
        c.hidden_size = ink::cfg::get_int(tc, "hidden_size", c.hidden_size);
        c.num_hidden_layers = ink::cfg::get_int(tc, "num_hidden_layers", c.num_hidden_layers);
        c.num_attention_heads = ink::cfg::get_int(tc, "num_attention_heads", c.num_attention_heads);
        c.num_key_value_heads = ink::cfg::get_int(tc, "num_key_value_heads", c.num_key_value_heads);
        c.head_dim = ink::cfg::get_int(tc, "head_dim", c.head_dim);
        c.d_rel = ink::cfg::get_int(tc, "d_rel", c.d_rel);
        c.rel_extent = ink::cfg::get_int(tc, "rel_extent", c.rel_extent);
        c.sliding_window_size = ink::cfg::get_int(tc, "sliding_window_size", c.sliding_window_size);
        c.sconv_kernel_size = ink::cfg::get_int(tc, "sconv_kernel_size", c.sconv_kernel_size);
        c.rms_norm_eps = ink::cfg::get_float(tc, "rms_norm_eps", c.rms_norm_eps);
        c.qk_l2_clip_threshold = ink::cfg::get_float(tc, "qk_l2_clip_threshold", c.qk_l2_clip_threshold);
        c.rel_l2_clip_threshold = ink::cfg::get_float(tc, "rel_l2_clip_threshold", c.rel_l2_clip_threshold);
        c.log_scaling_n_floor = ink::cfg::get_float(tc, "log_scaling_n_floor", c.log_scaling_n_floor);
        c.log_scaling_alpha = ink::cfg::get_float(tc, "log_scaling_alpha", c.log_scaling_alpha);
        c.final_logit_softcapping = ink::cfg::get_float(tc, "final_logit_softcapping", c.final_logit_softcapping);
        c.n_layers_per_attn_res_block = ink::cfg::get_int(tc, "n_layers_per_attn_res_block", c.n_layers_per_attn_res_block);
        c.n_routed_experts = ink::cfg::get_int(tc, "n_routed_experts", c.n_routed_experts);
        c.num_experts_per_tok = ink::cfg::get_int(tc, "num_experts_per_tok", c.num_experts_per_tok);
        c.intermediate_size = ink::cfg::get_int(tc, "intermediate_size", c.intermediate_size);
        c.mlp_gate_softcap = ink::cfg::get_float(tc, "mlp_gate_softcap", c.mlp_gate_softcap);
        c.mlp_up_softcap = ink::cfg::get_float(tc, "mlp_up_softcap", c.mlp_up_softcap);
        c.route_scale = ink::cfg::get_float(tc, "route_scale", c.route_scale);

        ink::cfg::read_int_set(tc, "local_layer_ids", c.local_layer_ids);
        if (const auto* lc = ink::cfg::get_object(tc, "loop_config")) {
            c.loop_core_start = ink::cfg::get_int(*lc, "core_start", 6);
            c.loop_core_end = ink::cfg::get_int(*lc, "core_end", 18);
            c.loop_num_passes = ink::cfg::get_int(*lc, "num_passes", 3);
            c.loop_gate_rank = ink::cfg::get_int(*lc, "gate_rank", 64);
        }
        if (const auto* vc = ink::cfg::get_object(root, "vision_config")) {
            c.has_vision = true;
            c.vision_hidden_size = ink::cfg::get_int(*vc, "hidden_size", 1024);
            c.vision_num_hidden_layers = ink::cfg::get_int(*vc, "num_hidden_layers", 23);
            c.vision_num_attention_heads = ink::cfg::get_int(*vc, "num_attention_heads", 16);
            double mlp_ratio = ink::cfg::get_double(*vc, "mlp_ratio", 4.0);
            c.vision_intermediate_size = static_cast<int>(c.vision_hidden_size * mlp_ratio);
            c.vision_native_patch_size = ink::cfg::get_int(*vc, "native_patch_size", 20);
            c.vision_adapter_merge_size = ink::cfg::get_int(*vc, "adapter_merge_size", 2);
            c.vision_projection_hidden_dim = ink::cfg::get_int(*vc, "projection_hidden_dim", 4096);
            c.vision_posemb_grid_size = ink::cfg::get_int(*vc, "posemb_grid_size", 32);
            c.vision_layer_norm_eps = ink::cfg::get_float(*vc, "layer_norm_eps", 1e-5f);
        }
        return c;
    }
};
