#pragma once
#include "dflash2/config.hpp"
#include "json.hpp"
#include "model_config_loader.hpp"
#include "sampling.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace ink {

enum class NemoChonkMixerType {
    GDP,
    DSA,
};

enum class NemoChonkFfnType {
    None,
    Dense,
    MoE,
};

enum class NemoChonkDsaSharing {
    Off,
    Full,
    Shared,
};

enum class NemoChonkRouterBiasSpace {
    Score,
    Logit,
};

struct NemoChonkGdpConfig {
    int n_qk_heads = 24;
    int n_v_heads = 24;
    int qk_head_dim = 128;
    int v_head_dim = 64;
    int conv_kernel_size = 4;
    int num_householder = 3;
    std::string output_gate = "mamba2";
    std::string decay_activation = "softplus";
    bool has_decay_lower_bound = false;
    float decay_lower_bound = 0.0f;

    int q_dim() const { return n_qk_heads * qk_head_dim; }
    int k_dim() const { return n_qk_heads * num_householder * qk_head_dim; }
    int v_dim() const { return n_v_heads * num_householder * v_head_dim; }
    int out_dim() const { return n_v_heads * v_head_dim; }
    int conv_dim() const { return q_dim() + k_dim() + v_dim(); }
};

struct NemoChonkDsaConfig {
    int topk = 2048;
    int n_heads = 4;
    int head_dim = 128;
    float norm_eps = 1e-6f;
    bool fp8_indexer = true;
    bool fp8_kv_cache = true;
    std::vector<NemoChonkDsaSharing> sublayer_sharing;
};

struct NemoChonkMoeConfig {
    int num_experts = 512;
    int num_experts_per_tok = 10;
    float routed_scale = 3.16f;
    int expert_hidden_dim = 4096;
    int expert_latent_dim = 768;
    int num_shared_experts = 1;
    bool expert_latent_rms_norm = true;
    bool shortcut_moe_pos1 = true;
    bool use_load_balancing_bias = true;
    NemoChonkRouterBiasSpace router_bias_space = NemoChonkRouterBiasSpace::Score;
};

struct NemoChonkMtpConfig {
    bool enabled = false;
    int n_layers = 1;
    int depth = 3;
    std::string norm_strategy = "megatron";
    bool is_moe = true;
    bool shortcut_moe = true;
    int dsa_topk = 2048;
    int dsa_n_heads = 4;
    int dsa_head_dim = 128;
    float dsa_norm_eps = 1e-6f;
    bool dsa_fp8_indexer = true;
};

struct NemoChonkVisionConfig {
    bool enabled = false;
    int hidden_size = 2048;
    int num_hidden_layers = 30;
    int num_attention_heads = 16;
    int head_dim = 128;
    int intermediate_size = 6144;
    int patch_size = 14;
    int spatial_merge_size = 2;
    int num_channels = 3;
    int image_size = 1540;
    int max_image_size = 1540;
    float rope_theta = 10000.0f;
    float rms_norm_eps = 1e-5f;
    int image_token_id = 10;
    int image_break_token_id = 12;
    int image_end_token_id = 13;
    bool add_pre_mm_projector_layer_norm = true;
    bool adapter_bias = false;
    bool projector_gelu_tanh_approximate = true;

    int max_edge_features() const {
        int edge = (max_image_size > 0 ? max_image_size : image_size);
        return std::max(1, edge / std::max(1, patch_size));
    }
};

struct NemoChonkBlockSpec {
    int block_idx = 0;
    int mixer_sublayer = -1;
    int ffn_sublayer = -1;
    NemoChonkMixerType mixer = NemoChonkMixerType::GDP;
    NemoChonkFfnType ffn = NemoChonkFfnType::None;
    NemoChonkDsaSharing dsa_sharing = NemoChonkDsaSharing::Off;
    int dsa_indexer_source_block = -1;
    int gdp_idx = -1;
    int dsa_idx = -1;
    int dsa_indexer_idx = -1;
    int moe_idx = -1;
};

struct NemoChonkConfig {
    int dim = 3072;
    int n_layers = 72;
    int head_dim = 256;
    int hidden_dim = 12288;
    int n_heads = 16;
    int n_kv_heads = 1;
    float norm_eps = 1e-5f;
    int vocab_size = 262144;
    int unpadded_vocab_size = 262144;
    int sliding_window_size = 0;
    int rel_extent = 0;
    float final_logit_softcapping = 0.0f;
    int64_t max_position_embeddings = 1048576;
    std::string hybrid_layer_pattern;
    float clamped_relu2_scale = 16.0f;
    bool unemb_logits_in_fp32 = true;
    int num_residuals = 3;
    float max_forget = 0.1f;

    NemoChonkGdpConfig gdp;
    NemoChonkDsaConfig dsa;
    NemoChonkMoeConfig moe;
    NemoChonkMtpConfig mtp;
    NemoChonkVisionConfig vision;

    std::vector<int> sublayer_blocks;
    std::vector<NemoChonkBlockSpec> blocks;
    int num_gdp_blocks = 0;
    int num_dsa_blocks = 0;
    int num_dsa_indexers = 0;
    int num_moe_blocks = 0;
    int num_dense_ffn_blocks = 0;

    static bool is_nemochonk_model_dir(const std::string& model_dir) {
        json::Value root;
        if (cfg::try_parse_json_file(model_dir + "/params.json", root) &&
            root.is_object() &&
            root.contains("hybrid_layer_pattern") && root["hybrid_layer_pattern"].is_string() &&
            cfg::get_object(root, "gdp") != nullptr) {
            return true;
        }
        if (!cfg::try_parse_dir_config_json(model_dir, root) || !root.is_object()) return false;
        if (cfg::matches_model_type(root, {"nemochonk", "nemochonk_text", "mistral_large5"})) {
            return true;
        }
        if (const auto* tc = cfg::get_object(root, "text_config")) {
            if (cfg::matches_model_type(*tc, {"nemochonk_text", "mistral_large5"}) &&
                tc->contains("hybrid_layer_pattern") && (*tc)["hybrid_layer_pattern"].is_string()) {
                return true;
            }
        }
        return false;
    }

    static NemoChonkConfig from_json(const json::Value& root) {
        if (!root.is_object()) throw std::runtime_error("NemoChonk params.json root is not an object");
        NemoChonkConfig c;
        c.dim = cfg::get_int(root, "dim", c.dim);
        c.n_layers = cfg::get_int(root, "n_layers", c.n_layers);
        c.head_dim = cfg::get_int(root, "head_dim", c.head_dim);
        c.hidden_dim = cfg::get_int(root, "hidden_dim", c.hidden_dim);
        c.n_heads = cfg::get_int(root, "n_heads", c.n_heads);
        c.n_kv_heads = cfg::get_int(root, "n_kv_heads", c.n_kv_heads);
        c.norm_eps = cfg::get_float(root, "norm_eps", c.norm_eps);
        c.vocab_size = cfg::get_int(root, "vocab_size", c.vocab_size);
        c.unpadded_vocab_size = c.vocab_size;
        c.max_position_embeddings = cfg::get_i64(root, "max_position_embeddings", c.max_position_embeddings);
        c.hybrid_layer_pattern = cfg::get_str(root, "hybrid_layer_pattern", c.hybrid_layer_pattern);
        c.clamped_relu2_scale = cfg::get_float(root, "squared_relu_tanh_clamp_scale", c.clamped_relu2_scale);
        c.unemb_logits_in_fp32 = cfg::get_bool(root, "unemb_logits_in_fp32", c.unemb_logits_in_fp32);

        if (const auto* res = cfg::get_object(root, "residual")) {
            if (const auto* wr = cfg::get_object(*res, "wide_residual")) {
                c.num_residuals = cfg::get_int(*wr, "num_residuals", c.num_residuals);
                if (const auto* ret = cfg::get_object(*wr, "retention")) {
                    c.max_forget = cfg::get_float(*ret, "max_forget", c.max_forget);
                }
            }
        }

        if (const auto* g = cfg::get_object(root, "gdp")) {
            c.gdp.n_qk_heads = cfg::get_int(*g, "n_qk_heads", c.gdp.n_qk_heads);
            c.gdp.n_v_heads = cfg::get_int(*g, "n_v_heads", c.gdp.n_v_heads);
            c.gdp.qk_head_dim = cfg::get_int(*g, "qk_head_dim", c.gdp.qk_head_dim);
            c.gdp.v_head_dim = cfg::get_int(*g, "v_head_dim", c.gdp.v_head_dim);
            c.gdp.conv_kernel_size = cfg::get_int(*g, "conv_kernel_size", c.gdp.conv_kernel_size);
            c.gdp.num_householder = cfg::get_int(*g, "num_householder", c.gdp.num_householder);
            c.gdp.output_gate = cfg::get_str(*g, "output_gate", c.gdp.output_gate);
            if (const auto* dec = cfg::get_object(*g, "decay")) {
                c.gdp.decay_activation = cfg::get_str(*dec, "activation", c.gdp.decay_activation);
                if (dec->contains("lower_bound") && !(*dec)["lower_bound"].is_null()) {
                    c.gdp.has_decay_lower_bound = true;
                    c.gdp.decay_lower_bound = cfg::get_float(*dec, "lower_bound", 0.0f);
                }
            }
        }

        if (const auto* d = cfg::get_object(root, "dsa")) {
            c.dsa.topk = cfg::get_int(*d, "topk", c.dsa.topk);
            c.dsa.n_heads = cfg::get_int(*d, "n_heads", c.dsa.n_heads);
            c.dsa.head_dim = cfg::get_int(*d, "head_dim", c.dsa.head_dim);
            c.dsa.norm_eps = cfg::get_float(*d, "norm_eps", c.dsa.norm_eps);
            c.dsa.fp8_indexer = cfg::get_bool(*d, "fp8_indexer", c.dsa.fp8_indexer);
            c.dsa.fp8_kv_cache = cfg::get_bool(*d, "fp8_kv_cache", c.dsa.fp8_kv_cache);
            if (d->contains("sharing") && (*d)["sharing"].is_string()) {
                std::stringstream ss((*d)["sharing"].as_str());
                std::string tok;
                while (std::getline(ss, tok, ',')) {
                    if (tok == "full") c.dsa.sublayer_sharing.push_back(NemoChonkDsaSharing::Full);
                    else if (tok == "shared") c.dsa.sublayer_sharing.push_back(NemoChonkDsaSharing::Shared);
                    else c.dsa.sublayer_sharing.push_back(NemoChonkDsaSharing::Off);
                }
            }
        }

        if (const auto* m = cfg::get_object(root, "moe")) {
            c.moe.num_experts = cfg::get_int(*m, "num_experts", c.moe.num_experts);
            c.moe.num_experts_per_tok = cfg::get_int(*m, "num_experts_per_tok", c.moe.num_experts_per_tok);
            c.moe.routed_scale = cfg::get_float(*m, "routed_scale", c.moe.routed_scale);
            c.moe.expert_hidden_dim = cfg::get_int(*m, "expert_hidden_dim", c.moe.expert_hidden_dim);
            c.moe.expert_latent_dim = cfg::get_int(*m, "expert_latent_dim", c.moe.expert_latent_dim);
            c.moe.num_shared_experts = cfg::get_int(*m, "num_shared_experts", c.moe.num_shared_experts);
            c.moe.expert_latent_rms_norm = cfg::get_bool(*m, "expert_latent_rms_norm", c.moe.expert_latent_rms_norm);
            c.moe.shortcut_moe_pos1 = cfg::get_bool(*m, "shortcut_moe_pos1", c.moe.shortcut_moe_pos1);
            c.moe.use_load_balancing_bias = cfg::get_bool(*m, "use_load_balancing_bias", c.moe.use_load_balancing_bias);
            if (m->contains("router_bias_space") && (*m)["router_bias_space"].is_string()) {
                c.moe.router_bias_space = ((*m)["router_bias_space"].as_str() == "logit")
                    ? NemoChonkRouterBiasSpace::Logit
                    : NemoChonkRouterBiasSpace::Score;
            }
        }

        if (const auto* mp = cfg::get_object(root, "mtp")) {
            c.mtp.enabled = true;
            c.mtp.n_layers = cfg::get_int(*mp, "n_layers", c.mtp.n_layers);
            c.mtp.depth = cfg::get_int(*mp, "depth", c.mtp.depth);
            c.mtp.norm_strategy = cfg::get_str(*mp, "norm_strategy", c.mtp.norm_strategy);
            c.mtp.is_moe = cfg::get_bool(*mp, "is_moe", c.mtp.is_moe);
            c.mtp.shortcut_moe = cfg::get_bool(*mp, "shortcut_moe", c.mtp.shortcut_moe);
            if (const auto* md = cfg::get_object(*mp, "dsa")) {
                c.mtp.dsa_topk = cfg::get_int(*md, "topk", c.dsa.topk);
                c.mtp.dsa_n_heads = cfg::get_int(*md, "n_heads", c.dsa.n_heads);
                c.mtp.dsa_head_dim = cfg::get_int(*md, "head_dim", c.dsa.head_dim);
                c.mtp.dsa_norm_eps = cfg::get_float(*md, "norm_eps", c.dsa.norm_eps);
                c.mtp.dsa_fp8_indexer = cfg::get_bool(*md, "fp8_indexer", c.mtp.dsa_fp8_indexer);
            } else {
                c.mtp.dsa_topk = c.dsa.topk;
                c.mtp.dsa_n_heads = c.dsa.n_heads;
                c.mtp.dsa_head_dim = c.dsa.head_dim;
                c.mtp.dsa_norm_eps = c.dsa.norm_eps;
            }
        }

        if (root.contains("vision_encoder") && root["vision_encoder"].is_object()) {
            const auto& v = root["vision_encoder"];
            auto& vc = c.vision;
            vc.enabled = true;
            vc.hidden_size = v["hidden_size"].as_int(vc.hidden_size);
            vc.num_hidden_layers = v["num_hidden_layers"].as_int(vc.num_hidden_layers);
            vc.num_attention_heads = v["num_attention_heads"].as_int(vc.num_attention_heads);
            vc.intermediate_size = v["intermediate_size"].as_int(vc.intermediate_size);
            vc.patch_size = v["patch_size"].as_int(vc.patch_size);
            vc.spatial_merge_size = v["spatial_merge_size"].as_int(vc.spatial_merge_size);
            vc.num_channels = v["num_channels"].as_int(vc.num_channels);
            vc.image_size = v["image_size"].as_int(vc.image_size);
            vc.max_image_size = v["max_image_size"].as_int(vc.image_size);
            vc.rope_theta = (float)v["rope_theta"].as_double(vc.rope_theta);
            vc.rms_norm_eps = (float)v["rms_norm_eps"].as_double(vc.rms_norm_eps);
            vc.image_token_id = v["image_token_id"].as_int(vc.image_token_id);
            vc.image_break_token_id = v["image_break_token_id"].as_int(vc.image_break_token_id);
            vc.image_end_token_id = v["image_end_token_id"].as_int(vc.image_end_token_id);
            if (v.contains("add_pre_mm_projector_layer_norm") && v["add_pre_mm_projector_layer_norm"].is_bool()) {
                vc.add_pre_mm_projector_layer_norm = v["add_pre_mm_projector_layer_norm"].as_bool();
            }
            if (v.contains("adapter_bias") && v["adapter_bias"].is_bool()) {
                vc.adapter_bias = v["adapter_bias"].as_bool();
            }
            if (v.contains("projector_gelu_tanh_approximate") && v["projector_gelu_tanh_approximate"].is_bool()) {
                vc.projector_gelu_tanh_approximate = v["projector_gelu_tanh_approximate"].as_bool();
            }
            vc.head_dim = v.contains("head_dim") ? v["head_dim"].as_int(vc.head_dim)
                                                  : (vc.hidden_size / std::max(1, vc.num_attention_heads));
        }

        c.build_block_layout();
        return c;
    }

    static NemoChonkConfig from_hf_json(const json::Value& root) {
        if (!root.is_object()) throw std::runtime_error("NemoChonk config.json root is not an object");
        const json::Value& tc = cfg::unwrap_text_config(root);
        NemoChonkConfig c;
        c.dim = cfg::get_int(tc, "hidden_size", c.dim);
        c.n_layers = cfg::get_int(tc, "num_hidden_layers", c.n_layers);
        c.head_dim = cfg::get_int(tc, "head_dim", c.head_dim);
        c.hidden_dim = cfg::get_int(tc, "intermediate_size", c.hidden_dim);
        c.n_heads = cfg::get_int(tc, "num_attention_heads", c.n_heads);
        c.n_kv_heads = cfg::get_int(tc, "num_key_value_heads", c.n_kv_heads);
        c.norm_eps = cfg::get_float(tc, "rms_norm_eps", c.norm_eps);
        c.vocab_size = cfg::get_int(tc, "vocab_size", c.vocab_size);
        c.unpadded_vocab_size = c.vocab_size;
        c.max_position_embeddings = cfg::get_i64(tc, "max_position_embeddings", c.max_position_embeddings);
        c.hybrid_layer_pattern = cfg::get_str(tc, "hybrid_layer_pattern", c.hybrid_layer_pattern);
        c.clamped_relu2_scale = cfg::get_float_any(
            tc, {"squared_relu_tanh_clamp_scale", "activation_tanh_clamp_scale"}, c.clamped_relu2_scale);
        c.unemb_logits_in_fp32 = cfg::get_bool(tc, "unemb_logits_in_fp32", c.unemb_logits_in_fp32);
        c.num_residuals = cfg::get_int_any(tc, {"wide_residual_num_streams", "num_residual_streams"}, c.num_residuals);
        c.max_forget = cfg::get_float(tc, "wide_residual_max_forget", c.max_forget);

        c.gdp.n_qk_heads = cfg::get_int_any(tc, {"gdp_n_qk_heads", "linear_num_key_heads"}, c.gdp.n_qk_heads);
        c.gdp.n_v_heads = cfg::get_int_any(tc, {"gdp_n_v_heads", "linear_num_value_heads"}, c.gdp.n_v_heads);
        c.gdp.qk_head_dim = cfg::get_int_any(tc, {"gdp_qk_head_dim", "linear_key_head_dim"}, c.gdp.qk_head_dim);
        c.gdp.v_head_dim = cfg::get_int_any(tc, {"gdp_v_head_dim", "linear_value_head_dim"}, c.gdp.v_head_dim);
        c.gdp.conv_kernel_size = cfg::get_int_any(tc, {"gdp_conv_kernel_size", "linear_conv_kernel_dim"}, c.gdp.conv_kernel_size);
        c.gdp.num_householder = cfg::get_int_any(tc, {"gdp_num_householder", "linear_num_householder"}, c.gdp.num_householder);
        if (tc.contains("gdp_decay_lower_bound") && !tc["gdp_decay_lower_bound"].is_null()) {
            c.gdp.has_decay_lower_bound = true;
            c.gdp.decay_lower_bound = cfg::get_float(tc, "gdp_decay_lower_bound", 0.0f);
        } else if (tc.contains("linear_decay_lower_bound") && !tc["linear_decay_lower_bound"].is_null()) {
            c.gdp.has_decay_lower_bound = true;
            c.gdp.decay_lower_bound = cfg::get_float(tc, "linear_decay_lower_bound", 0.0f);
        }

        c.dsa.topk = cfg::get_int_any(tc, {"dsa_topk", "index_topk"}, c.dsa.topk);
        c.dsa.n_heads = cfg::get_int_any(tc, {"dsa_n_heads", "index_n_heads"}, c.dsa.n_heads);
        c.dsa.head_dim = cfg::get_int_any(tc, {"dsa_head_dim", "index_head_dim"}, c.dsa.head_dim);
        c.dsa.norm_eps = cfg::get_float_any(tc, {"dsa_norm_eps", "indexer_norm_eps"}, c.dsa.norm_eps);
        if (tc.contains("dsa_sharing") && tc["dsa_sharing"].is_string()) {
            std::stringstream ss(tc["dsa_sharing"].as_str());
            std::string tok;
            while (std::getline(ss, tok, ',')) {
                if (tok == "full") c.dsa.sublayer_sharing.push_back(NemoChonkDsaSharing::Full);
                else if (tok == "shared") c.dsa.sublayer_sharing.push_back(NemoChonkDsaSharing::Shared);
                else c.dsa.sublayer_sharing.push_back(NemoChonkDsaSharing::Off);
            }
        } else if (tc.contains("dsa_sharing") && tc["dsa_sharing"].is_array()) {
            for (const auto& el : tc["dsa_sharing"].arr) {
                const std::string& tok = el.as_str();
                if (tok == "full") c.dsa.sublayer_sharing.push_back(NemoChonkDsaSharing::Full);
                else if (tok == "shared") c.dsa.sublayer_sharing.push_back(NemoChonkDsaSharing::Shared);
                else c.dsa.sublayer_sharing.push_back(NemoChonkDsaSharing::Off);
            }
        }

        c.moe.num_experts = cfg::get_int_any(tc, {"moe_num_experts", "n_routed_experts"}, c.moe.num_experts);
        c.moe.num_experts_per_tok = cfg::get_int_any(tc, {"moe_num_experts_per_tok", "num_experts_per_tok"}, c.moe.num_experts_per_tok);
        c.moe.routed_scale = cfg::get_float_any(tc, {"moe_routed_scale", "routed_scaling_factor"}, c.moe.routed_scale);
        c.moe.expert_hidden_dim = cfg::get_int_any(tc, {"moe_expert_hidden_dim", "moe_intermediate_size"}, c.moe.expert_hidden_dim);
        c.moe.expert_latent_dim = cfg::get_int_any(tc, {"moe_expert_latent_dim", "moe_latent_size"}, c.moe.expert_latent_dim);
        c.moe.num_shared_experts = cfg::get_int_any(tc, {"moe_num_shared_experts", "n_shared_experts"}, c.moe.num_shared_experts);
        c.moe.expert_latent_rms_norm = cfg::get_bool(tc, "moe_expert_latent_rms_norm", c.moe.expert_latent_rms_norm);
        c.moe.shortcut_moe_pos1 = cfg::get_bool_any(tc, {"moe_shortcut_pos1", "shortcut_moe_pos1"}, c.moe.shortcut_moe_pos1);
        const std::string bs = cfg::get_str_any(tc, {"moe_router_bias_space", "router_bias_space"}, "");
        if (!bs.empty()) {
            c.moe.router_bias_space = (bs == "logit") ? NemoChonkRouterBiasSpace::Logit : NemoChonkRouterBiasSpace::Score;
        }

        if (cfg::get_int(tc, "mtp_num_hidden_layers", 0) > 0) {
            c.mtp.enabled = true;
            c.mtp.n_layers = cfg::get_int(tc, "mtp_num_hidden_layers", 1);
            c.mtp.depth = cfg::get_int(tc, "mtp_depth", c.mtp.depth);
            c.mtp.norm_strategy = cfg::get_str(tc, "mtp_norm_strategy", c.mtp.norm_strategy);
            c.mtp.is_moe = cfg::get_bool(tc, "mtp_is_moe", c.mtp.is_moe);
            c.mtp.shortcut_moe = cfg::get_bool(tc, "mtp_shortcut_moe", c.mtp.shortcut_moe);
            c.mtp.dsa_topk = cfg::get_int(tc, "mtp_dsa_topk", c.dsa.topk);
            c.mtp.dsa_n_heads = cfg::get_int(tc, "mtp_dsa_n_heads", c.dsa.n_heads);
            c.mtp.dsa_head_dim = cfg::get_int(tc, "mtp_dsa_head_dim", c.dsa.head_dim);
            c.mtp.dsa_norm_eps = cfg::get_float(tc, "mtp_dsa_norm_eps", c.dsa.norm_eps);
        }

        if (root.contains("vision_config") && root["vision_config"].is_object()) {
            const auto& v = root["vision_config"];
            auto& vc = c.vision;
            vc.enabled = true;
            vc.hidden_size = v["hidden_size"].as_int(vc.hidden_size);
            vc.num_hidden_layers = v["num_hidden_layers"].as_int(vc.num_hidden_layers);
            vc.num_attention_heads = v["num_attention_heads"].as_int(vc.num_attention_heads);
            vc.intermediate_size = v["intermediate_size"].as_int(vc.intermediate_size);
            vc.patch_size = v["patch_size"].as_int(vc.patch_size);
            vc.spatial_merge_size = root.contains("spatial_merge_size")
                ? root["spatial_merge_size"].as_int(vc.spatial_merge_size)
                : v["spatial_merge_size"].as_int(vc.spatial_merge_size);
            vc.num_channels = v["num_channels"].as_int(vc.num_channels);
            vc.image_size = v["image_size"].as_int(vc.image_size);
            vc.max_image_size = v["max_image_size"].as_int(vc.image_size);
            vc.rope_theta = (float)v["rope_theta"].as_double(vc.rope_theta);
            vc.rms_norm_eps = (float)v["rms_norm_eps"].as_double(vc.rms_norm_eps);
            vc.image_token_id = root.contains("image_token_id")
                ? root["image_token_id"].as_int(vc.image_token_id)
                : v["image_token_id"].as_int(vc.image_token_id);
            vc.image_break_token_id = root.contains("image_break_token_id")
                ? root["image_break_token_id"].as_int(vc.image_break_token_id)
                : v["image_break_token_id"].as_int(vc.image_break_token_id);
            vc.image_end_token_id = root.contains("image_end_token_id")
                ? root["image_end_token_id"].as_int(vc.image_end_token_id)
                : v["image_end_token_id"].as_int(vc.image_end_token_id);
            if (root.contains("projector_hidden_act") && root["projector_hidden_act"].is_string()) {
                vc.projector_gelu_tanh_approximate = (root["projector_hidden_act"].as_str() != "gelu");
            }
            if (root.contains("multimodal_projector_bias") && root["multimodal_projector_bias"].is_bool()) {
                vc.adapter_bias = root["multimodal_projector_bias"].as_bool();
            } else if (v.contains("adapter_bias") && v["adapter_bias"].is_bool()) {
                vc.adapter_bias = v["adapter_bias"].as_bool();
            }
            if (v.contains("head_dim")) vc.head_dim = v["head_dim"].as_int(vc.head_dim);
            else vc.head_dim = vc.hidden_size / std::max(1, vc.num_attention_heads);
        }

        c.build_block_layout();
        return c;
    }

    static NemoChonkConfig from_json_str(const std::string& s) {
        return from_json(json::parse(s));
    }

    static NemoChonkConfig load_from_dir(const std::string& model_dir) {
        std::error_code ec;
        std::string path = model_dir + "/params.json";
        if (std::filesystem::is_regular_file(path, ec)) {
            std::ifstream f(path, std::ios::binary);
            if (f) {
                std::ostringstream ss;
                ss << f.rdbuf();
                return from_json_str(ss.str());
            }
        }
        std::string cfg_path = model_dir + "/config.json";
        return from_hf_json(cfg::load_json_file(cfg_path, "Cannot open " + path + " or "));
    }

    void build_block_layout() {
        sublayer_blocks.clear();
        blocks.clear();
        num_gdp_blocks = 0;
        num_dsa_blocks = 0;
        num_dsa_indexers = 0;
        num_moe_blocks = 0;
        num_dense_ffn_blocks = 0;

        if (hybrid_layer_pattern.empty()) {
            throw std::runtime_error("NemoChonkConfig: hybrid_layer_pattern is empty");
        }
        sublayer_blocks.resize(hybrid_layer_pattern.size(), -1);
        int cur_block = -1;
        int last_full_dsa_block = -1;
        int last_full_dsa_indexer_idx = -1;

        for (size_t s = 0; s < hybrid_layer_pattern.size(); ++s) {
            char ch = hybrid_layer_pattern[s];
            if (ch == 'M' || ch == '*') {
                ++cur_block;
                NemoChonkBlockSpec spec;
                spec.block_idx = cur_block;
                spec.mixer_sublayer = (int)s;
                spec.mixer = (ch == 'M') ? NemoChonkMixerType::GDP : NemoChonkMixerType::DSA;
                if (ch == 'M') {
                    spec.gdp_idx = num_gdp_blocks++;
                } else {
                    spec.dsa_idx = num_dsa_blocks++;
                    NemoChonkDsaSharing sh = NemoChonkDsaSharing::Full;
                    if (s < dsa.sublayer_sharing.size()) sh = dsa.sublayer_sharing[s];
                    spec.dsa_sharing = sh;
                    if (sh == NemoChonkDsaSharing::Full) {
                        spec.dsa_indexer_idx = num_dsa_indexers++;
                        spec.dsa_indexer_source_block = cur_block;
                        last_full_dsa_block = cur_block;
                        last_full_dsa_indexer_idx = spec.dsa_indexer_idx;
                    } else if (sh == NemoChonkDsaSharing::Shared) {
                        spec.dsa_indexer_idx = last_full_dsa_indexer_idx;
                        spec.dsa_indexer_source_block = last_full_dsa_block;
                    }
                }
                blocks.push_back(spec);
                sublayer_blocks[s] = cur_block;
            } else if (ch == '-' || ch == 'E') {
                if (cur_block < 0) {
                    throw std::runtime_error("NemoChonkConfig: FFN sublayer before first mixer");
                }
                auto& spec = blocks[(size_t)cur_block];
                spec.ffn_sublayer = (int)s;
                if (ch == '-') {
                    spec.ffn = NemoChonkFfnType::Dense;
                    ++num_dense_ffn_blocks;
                } else {
                    spec.ffn = NemoChonkFfnType::MoE;
                    spec.moe_idx = num_moe_blocks++;
                }
                sublayer_blocks[s] = cur_block;
            } else {
                throw std::runtime_error(std::string("NemoChonkConfig: unexpected pattern char: ") + ch);
            }
        }
    }
};

inline float nemochonk_round_bf16_f32(float x) {
    uint32_t bits = 0;
    std::memcpy(&bits, &x, sizeof(bits));
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) return x;
    uint32_t lsb = (bits >> 16) & 1u;
    bits = (bits + 0x7FFFu + lsb) & 0xFFFF0000u;
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

inline float nemochonk_clamped_relu2(float x, float clamp_scale = 16.0f) {
    float c = clamp_scale * std::tanh(x / clamp_scale);
    float cb = nemochonk_round_bf16_f32(c);
    float r = cb > 0.0f ? cb : 0.0f;
    return r * r;
}

inline void nemochonk_wide_residual_write_ref(
    float* streams,
    int dim,
    int num_residuals,
    float update_val,
    const float* write_logit,
    const float* retention_logit,
    float max_forget) {
    auto sigmoid = [](float v) -> float { return 1.0f / (1.0f + std::exp(-v)); };
    for (int s = 0; s < num_residuals; ++s) {
        float w = 2.0f * sigmoid(write_logit[s]);
        float r = 1.0f - max_forget * sigmoid(-retention_logit[s]);
        for (int d = 0; d < dim; ++d) {
            streams[s * dim + d] = r * streams[s * dim + d] + w * update_val;
        }
    }
}

inline void nemochonk_wide_residual_read_ref(
    const float* streams,
    int dim,
    int num_residuals,
    const float* read_logit,
    float* out) {
    auto sigmoid = [](float v) -> float { return 1.0f / (1.0f + std::exp(-v)); };
    float factors[8] = {0.0f};
    for (int s = 0; s < num_residuals && s < 8; ++s) {
        factors[s] = nemochonk_round_bf16_f32(sigmoid(read_logit[s]));
    }
    for (int d = 0; d < dim; ++d) {
        float acc = 0.0f;
        for (int s = 0; s < num_residuals && s < 8; ++s) {
            acc += factors[s] * streams[s * dim + d];
        }
        out[d] = nemochonk_round_bf16_f32(acc);
    }
}

inline bool nemochonk_dflash2_needs_tp_ctrl_sync(int tp_size) {
    return tp_size > 1;
}

inline void nemochonk_route_topk_ref(
    const float* logits,
    const float* biases,
    int num_experts,
    int topk,
    float routed_scale,
    NemoChonkRouterBiasSpace bias_space,
    int32_t* out_ids,
    float* out_weights) {
    std::vector<float> scores((size_t)num_experts);
    std::vector<float> keys((size_t)num_experts);
    for (int e = 0; e < num_experts; ++e) {
        float s = 1.0f / (1.0f + std::exp(-logits[e]));
        scores[(size_t)e] = s;
        float b = biases ? biases[e] : 0.0f;
        keys[(size_t)e] = (bias_space == NemoChonkRouterBiasSpace::Logit) ? (logits[e] + b) : (s + b);
    }
    std::vector<int32_t> order((size_t)num_experts);
    for (int e = 0; e < num_experts; ++e) order[(size_t)e] = e;
    std::partial_sort(
        order.begin(),
        order.begin() + topk,
        order.end(),
        [&](int32_t a, int32_t b) {
            if (keys[(size_t)a] != keys[(size_t)b]) return keys[(size_t)a] > keys[(size_t)b];
            return a < b;
        });
    float sum = 0.0f;
    for (int k = 0; k < topk; ++k) {
        out_ids[k] = order[(size_t)k];
        sum += scores[(size_t)order[(size_t)k]];
    }
    float inv_sum = (sum > 0.0f) ? (routed_scale / sum) : 0.0f;
    for (int k = 0; k < topk; ++k) {
        out_weights[k] = scores[(size_t)out_ids[k]] * inv_sum;
    }
}

inline float nemochonk_mxfp4_e2m1(uint8_t nibble) {
    static constexpr float kLut[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return kLut[nibble & 0x0Fu];
}

inline float nemochonk_e8m0_to_f32(uint8_t exp_bits) {
    uint32_t u = (uint32_t)exp_bits << 23;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline float nemochonk_ue8m0_upward_po2_scale(float amax, float amax_floor = 1e-10f) {
    float a = amax > amax_floor ? amax : amax_floor;
    float s = a / 448.0f;
    uint32_t u = 0;
    std::memcpy(&u, &s, sizeof(u));
    u = (u + 0x007FFFFFu) & 0x7F800000u;
    float out = 0.0f;
    std::memcpy(&out, &u, sizeof(out));
    return out;
}

struct NemoChonkTpPlan {
    int tp_size = 1;
    int tp_rank = 0;
    int gdp_h_start = 0;
    int gdp_h_local = 0;
    int dsa_h_start = 0;
    int dsa_h_local = 0;
    int dense_i_start = 0;
    int dense_i_local = 0;
    int shared_i_start = 0;
    int shared_i_local = 0;
    int e_start = 0;
    int e_count = 0;
    int vocab_start = 0;
    int vocab_local = 0;

    static NemoChonkTpPlan make(const NemoChonkConfig& cfg, int tp_size, int tp_rank) {
        if (tp_size < 1) throw std::runtime_error("NemoChonkTpPlan: tp_size must be >= 1");
        if (tp_rank < 0 || tp_rank >= tp_size) throw std::runtime_error("NemoChonkTpPlan: tp_rank out of range");
        auto split_even = [&](int total, const char* name, int& start, int& local) {
            if (total % tp_size != 0) {
                throw std::runtime_error(std::string("NemoChonkTpPlan: ") + name + " not divisible by tp_size");
            }
            local = total / tp_size;
            start = tp_rank * local;
        };
        NemoChonkTpPlan p;
        p.tp_size = tp_size;
        p.tp_rank = tp_rank;
        split_even(cfg.gdp.n_v_heads, "gdp.n_v_heads", p.gdp_h_start, p.gdp_h_local);
        split_even(cfg.n_heads, "n_heads", p.dsa_h_start, p.dsa_h_local);
        split_even(cfg.hidden_dim, "hidden_dim", p.dense_i_start, p.dense_i_local);
        split_even(cfg.moe.expert_hidden_dim, "moe.expert_hidden_dim", p.shared_i_start, p.shared_i_local);
        split_even(cfg.vocab_size, "vocab_size", p.vocab_start, p.vocab_local);
        int base = cfg.moe.num_experts / tp_size;
        int rem = cfg.moe.num_experts % tp_size;
        p.e_count = base + (tp_rank < rem ? 1 : 0);
        p.e_start = tp_rank * base + std::min(tp_rank, rem);
        return p;
    }
};

struct NemoChonkColdMoePlan {
    int e_count = 0;
    int cold_pct = 0;
    int n_hot = 0;
    int n_cold = 0;
    int n_dyn_slots = 0;
    bool is_exl3 = false;
    size_t w1_bytes = 0;
    size_t w1s_bytes = 0;
    size_t w2_bytes = 0;
    size_t w2s_bytes = 0;
    size_t w1_suh_bytes = 0;
    size_t w1_svh_bytes = 0;
    size_t w2_suh_bytes = 0;
    size_t w2_svh_bytes = 0;
    size_t off_w1 = 0;
    size_t off_w1s = 0;
    size_t off_w2 = 0;
    size_t off_w2s = 0;
    size_t off_w1_suh = 0;
    size_t off_w1_svh = 0;
    size_t off_w2_suh = 0;
    size_t off_w2_svh = 0;
    size_t raw_expert_bytes = 0;
    size_t expert_bytes = 0;
    size_t aligned_expert_bytes = 0;

    static NemoChonkColdMoePlan make(int e_count, int cold_pct, int expert_hidden_dim, int expert_latent_dim, int min_dyn_slots = 16) {
        NemoChonkColdMoePlan p;
        p.e_count = e_count;
        p.cold_pct = std::clamp(cold_pct, 0, 100);
        p.n_cold = (p.cold_pct > 0) ? ((e_count * p.cold_pct) / 100) : 0;
        p.n_hot = e_count - p.n_cold;
        int cap = std::max(16, min_dyn_slots);
        p.n_dyn_slots = (p.n_cold > 0) ? std::min(p.n_cold, cap) : 0;
        p.w1_bytes = (size_t)expert_hidden_dim * (size_t)(expert_latent_dim / 2);
        p.w1s_bytes = (size_t)expert_hidden_dim * (size_t)(expert_latent_dim / 32);
        p.w2_bytes = (size_t)expert_latent_dim * (size_t)(expert_hidden_dim / 2);
        p.w2s_bytes = (size_t)expert_latent_dim * (size_t)(expert_hidden_dim / 32);
        p.off_w1 = 0;
        p.off_w1s = p.off_w1 + p.w1_bytes;
        p.off_w2 = p.off_w1s + p.w1s_bytes;
        p.off_w2s = p.off_w2 + p.w2_bytes;
        p.raw_expert_bytes = p.off_w2s + p.w2s_bytes;
        p.expert_bytes = p.raw_expert_bytes;
        p.aligned_expert_bytes = (p.raw_expert_bytes + 4095u) & ~size_t(4095u);
        return p;
    }

    static NemoChonkColdMoePlan make_exl3(
        int e_count,
        int cold_pct,
        int expert_hidden_dim,
        int expert_latent_dim,
        uint32_t w1_bits_x2,
        uint32_t w2_bits_x2,
        int min_dyn_slots = 16) {
        NemoChonkColdMoePlan p;
        p.is_exl3 = true;
        p.e_count = e_count;
        p.cold_pct = std::clamp(cold_pct, 0, 100);
        p.n_cold = (p.cold_pct > 0) ? ((e_count * p.cold_pct) / 100) : 0;
        p.n_hot = e_count - p.n_cold;
        int cap = std::max(16, min_dyn_slots);
        p.n_dyn_slots = (p.n_cold > 0) ? std::min(p.n_cold, cap) : 0;
        p.w1_bytes = (size_t)(expert_latent_dim / 16) * (size_t)(expert_hidden_dim / 16) * (size_t)(w1_bits_x2 * 16u);
        p.w1_suh_bytes = (size_t)expert_latent_dim * sizeof(uint16_t);
        p.w1_svh_bytes = (size_t)expert_hidden_dim * sizeof(uint16_t);
        p.w2_bytes = (size_t)(expert_hidden_dim / 16) * (size_t)(expert_latent_dim / 16) * (size_t)(w2_bits_x2 * 16u);
        p.w2_suh_bytes = (size_t)expert_hidden_dim * sizeof(uint16_t);
        p.w2_svh_bytes = (size_t)expert_latent_dim * sizeof(uint16_t);
        p.off_w1 = 0;
        p.off_w1_suh = p.off_w1 + p.w1_bytes;
        p.off_w1_svh = p.off_w1_suh + p.w1_suh_bytes;
        p.off_w2 = p.off_w1_svh + p.w1_svh_bytes;
        p.off_w2_suh = p.off_w2 + p.w2_bytes;
        p.off_w2_svh = p.off_w2_suh + p.w2_suh_bytes;
        p.raw_expert_bytes = p.off_w2_svh + p.w2_svh_bytes;
        p.expert_bytes = p.raw_expert_bytes;
        p.aligned_expert_bytes = (p.raw_expert_bytes + 4095u) & ~size_t(4095u);
        return p;
    }
};

inline int nemochonk_effective_layer_cold_moe_pct(
    int block_idx,
    int global_cold_moe_pct,
    const std::vector<bool>& peer_owned_layers,
    bool auto_peer_offload = false) {
    bool any_peer_owned = false;
    for (bool v : peer_owned_layers) {
        if (v) {
            any_peer_owned = true;
            break;
        }
    }
    if (!any_peer_owned) return std::clamp(global_cold_moe_pct, 0, 100);
    const bool is_peer_owned =
        (block_idx >= 0 && static_cast<size_t>(block_idx) < peer_owned_layers.size() &&
         peer_owned_layers[static_cast<size_t>(block_idx)]);
    if (is_peer_owned) {
        return (global_cold_moe_pct > 0 || auto_peer_offload) ? 100 : 0;
    }
    return 0;
}

inline bool should_skip_primary_exl3_layer(
    bool peer_owned,
    uint64_t free_vram_bytes,
    uint64_t estimated_remaining_exl3_bytes,
    uint64_t kv_reserve_bytes) {
    if (!peer_owned) return false;
    if (free_vram_bytes < kv_reserve_bytes) return true;
    return estimated_remaining_exl3_bytes > (free_vram_bytes - kv_reserve_bytes);
}

struct NemoChonkMetalColdBudget {
    int cold_pct = 0;
    int dyn_slots = 0;
    bool fits = true;
};

inline size_t nemochonk_metal_safe_budget_bytes(size_t rec_ws) {
    if (rec_ws == 0u) return 86ull * 1024ull * 1024ull * 1024ull;
    return (size_t)((double)rec_ws * 0.96);
}

inline NemoChonkMetalColdBudget nemochonk_plan_metal_cold_moe(
    int requested_cold_pct,
    int num_experts,
    int num_moe_layers,
    int num_experts_per_tok,
    size_t expert_bytes,
    size_t non_expert_bytes,
    size_t safe_budget_bytes) {
    NemoChonkMetalColdBudget out{};
    if (num_experts <= 0 || num_moe_layers <= 0 || expert_bytes == 0) return out;
    const size_t per_slot_all_layers = (size_t)num_moe_layers * expert_bytes;
    const size_t total_exp_bytes = (size_t)num_experts * per_slot_all_layers;
    if (requested_cold_pct <= 0 && non_expert_bytes + total_exp_bytes <= safe_budget_bytes) {
        return out;
    }
    const size_t avail_exp_bytes = (safe_budget_bytes > non_expert_bytes) ? (safe_budget_bytes - non_expert_bytes) : 0u;
    const int min_slots = std::min(num_experts, std::max(16, num_experts_per_tok));
    const int max_slots_per_layer = (int)(avail_exp_bytes / per_slot_all_layers);
    if (max_slots_per_layer < min_slots) {
        out.cold_pct = 100;
        out.dyn_slots = min_slots;
        out.fits = false;
        return out;
    }
    const int budget_slots = std::clamp(max_slots_per_layer, min_slots, num_experts);
    if (requested_cold_pct > 0) {
        out.cold_pct = std::clamp(requested_cold_pct, 1, 100);
        int n_cold = (num_experts * out.cold_pct) / 100;
        int n_hot = num_experts - n_cold;
        if (n_hot + min_slots > budget_slots) {
            out.cold_pct = 100;
            out.dyn_slots = std::min(num_experts, budget_slots);
        } else {
            int spare = budget_slots - n_hot;
            out.dyn_slots = std::min(n_cold, std::max(min_slots, spare));
        }
    } else {
        out.cold_pct = 100;
        out.dyn_slots = std::min(num_experts, budget_slots);
    }
    return out;
}

inline uint8_t nemochonk_f32_to_fp8_e4m3(float v) {
    if (!std::isfinite(v)) return 0x7Fu;
    uint8_t sign = (v < 0.0f) ? 0x80u : 0x00u;
    float a = std::fabs(v);
    if (a > 448.0f) a = 448.0f;
    if (a == 0.0f) return sign;
    int exp = 0;
    float frac = std::frexp(a, &exp);
    int e = exp - 1 + 7;
    if (e <= 0) {
        int m = (int)std::lrint(a * 512.0f);
        if (m > 7) return (uint8_t)(sign | (1u << 3));
        return (uint8_t)(sign | (uint8_t)m);
    }
    int m = (int)std::lrint((frac * 2.0f - 1.0f) * 8.0f);
    if (m >= 8) {
        m = 0;
        ++e;
    }
    if (e > 15) {
        e = 15;
        m = 6;
    } else if (e == 15 && m > 6) {
        m = 6;
    }
    return (uint8_t)(sign | ((uint8_t)e << 3) | (uint8_t)m);
}

inline float nemochonk_fp8_e4m3_to_f32(uint8_t b) {
    float sign = (b & 0x80u) ? -1.0f : 1.0f;
    int e = (b >> 3) & 0x0Fu;
    int m = b & 0x07u;
    if (e == 0) return sign * ((float)m / 512.0f);
    if (e == 15 && m == 7) return 0.0f;
    return sign * std::ldexp(1.0f + (float)m / 8.0f, e - 7);
}

inline void nemochonk_quantize_bf16_to_mxfp8_block32(
    const uint16_t* bf16_in,
    uint8_t* fp8_out,
    uint8_t* scale_u8_out,
    int rows,
    int cols) {
    int n_blocks = cols / 32;
    auto worker = [&](int r0, int r1) {
        for (int r = r0; r < r1; ++r) {
            const uint16_t* src = bf16_in + (size_t)r * cols;
            uint8_t* dst = fp8_out + (size_t)r * cols;
            uint8_t* sc_dst = scale_u8_out + (size_t)r * n_blocks;
            for (int b = 0; b < n_blocks; ++b) {
                float vals[32];
                float amax = 0.0f;
                for (int i = 0; i < 32; ++i) {
                    uint32_t u = (uint32_t)src[b * 32 + i] << 16;
                    float f = 0.0f;
                    std::memcpy(&f, &u, 4);
                    vals[i] = f;
                    float af = std::fabs(f);
                    if (af > amax) amax = af;
                }
                if (amax == 0.0f) {
                    sc_dst[b] = 0u;
                    std::memset(dst + b * 32, 0, 32);
                    continue;
                }
                float sc = nemochonk_ue8m0_upward_po2_scale(amax, 1e-12f);
                uint32_t su = 0;
                std::memcpy(&su, &sc, 4);
                sc_dst[b] = (uint8_t)((su >> 23) & 0xFFu);
                float inv_sc = 1.0f / sc;
                for (int i = 0; i < 32; ++i) {
                    dst[b * 32 + i] = nemochonk_f32_to_fp8_e4m3(vals[i] * inv_sc);
                }
            }
        }
    };
    int n_threads = (rows >= 512) ? (int)std::min<unsigned>(16u, std::max(1u, std::thread::hardware_concurrency())) : 1;
    if (n_threads <= 1) {
        worker(0, rows);
        return;
    }
    std::vector<std::thread> threads;
    threads.reserve((size_t)n_threads);
    int chunk = (rows + n_threads - 1) / n_threads;
    for (int t = 0; t < n_threads; ++t) {
        int r0 = t * chunk;
        int r1 = std::min(rows, r0 + chunk);
        if (r0 < r1) threads.emplace_back(worker, r0, r1);
    }
    for (auto& th : threads) th.join();
}

inline int nemochonk_verify_accept_count(const int32_t* drafts, const int32_t* verified, int draft_k) {
    int acc = 0;
    for (int i = 0; i < draft_k; ++i) {
        if (verified[i] == drafts[i]) ++acc;
        else break;
    }
    return acc;
}

inline bool nemochonk_should_quantize_lm_head(bool fast_fp8, int vocab_local, int dim) {
    return fast_fp8 && vocab_local > 0 && dim > 0 && (dim % 32 == 0);
}

struct NemoChonkHybridDraftPlan {
    int use_ngram = 0;
    int run_mtp = 0;
    int total_drafts = 0;
};

inline NemoChonkHybridDraftPlan nemochonk_hybrid_draft_plan(int k_req, int ngram_hits, bool mtp_loaded) {
    NemoChonkHybridDraftPlan p{};
    if (k_req <= 0) return p;
    int ng = std::max(0, std::min(ngram_hits, k_req));
    p.use_ngram = ng;
    p.run_mtp = mtp_loaded ? (k_req - ng) : 0;
    p.total_drafts = p.use_ngram + p.run_mtp;
    return p;
}

inline bool nemochonk_batch_graph_eligible(
    int B,
    int max_slots,
    bool use_cuda_graph,
    bool has_cold_moe,
    bool need_full_logits) {
    return use_cuda_graph && !has_cold_moe && !need_full_logits && B >= 1 && B <= max_slots;
}

inline size_t nemochonk_estimate_kv_bytes_per_slot(const NemoChonkConfig& cfg, int max_seq_len) {
    size_t dsa_kv = (size_t)cfg.num_dsa_blocks * (size_t)max_seq_len * 528u;
    size_t dsa_idx = (size_t)cfg.num_dsa_indexers * (size_t)max_seq_len * 132u;
    size_t mtp_kv = cfg.mtp.enabled ? ((size_t)max_seq_len * (528u + 132u)) : 0u;
    size_t gdp_ssm = (size_t)cfg.num_gdp_blocks * (size_t)cfg.gdp.n_v_heads *
                     (size_t)cfg.gdp.v_head_dim * (size_t)cfg.gdp.qk_head_dim * sizeof(float);
    return dsa_kv + dsa_idx + mtp_kv + gdp_ssm;
}

inline double nemochonk_cold_moe_hit_rate(uint64_t hits, uint64_t misses) {
    uint64_t tot = hits + misses;
    return (tot == 0) ? 1.0 : ((double)hits / (double)tot);
}

inline size_t nemochonk_estimate_non_expert_bytes(
    const NemoChonkConfig& cfg,
    const NemoChonkTpPlan& tp,
    bool fast_fp8,
    bool has_mtp) {
    const size_t D = (size_t)cfg.dim;
    auto lin_bytes = [&](size_t rows, size_t cols, bool allow_fp8) -> size_t {
        if (allow_fp8 && fast_fp8 && (cols % 32 == 0) && rows >= 128) {
            return rows * cols + rows * (cols / 32);
        }
        return rows * cols * 2u;
    };
    size_t total = (size_t)cfg.vocab_size * D * 2u;
    bool lm_fp8 = nemochonk_should_quantize_lm_head(fast_fp8, tp.vocab_local, cfg.dim);
    total += lin_bytes((size_t)tp.vocab_local, D, lm_fp8);

    const size_t q_dim_loc = (size_t)tp.gdp_h_local * (size_t)cfg.gdp.qk_head_dim;
    const size_t k_dim_loc = (size_t)tp.gdp_h_local * (size_t)cfg.gdp.num_householder * (size_t)cfg.gdp.qk_head_dim;
    const size_t v_dim_loc = (size_t)tp.gdp_h_local * (size_t)cfg.gdp.num_householder * (size_t)cfg.gdp.v_head_dim;
    const size_t out_dim_loc = (size_t)tp.gdp_h_local * (size_t)cfg.gdp.v_head_dim;
    const size_t gdp_per = lin_bytes(q_dim_loc + k_dim_loc + v_dim_loc + out_dim_loc, D, true)
                         + lin_bytes(D, out_dim_loc, true)
                         + lin_bytes((size_t)tp.gdp_h_local * (size_t)(1 + cfg.gdp.num_householder), D, false);
    total += (size_t)cfg.num_gdp_blocks * gdp_per;

    const size_t dsa_q_loc = (size_t)tp.dsa_h_local * (size_t)cfg.head_dim;
    const size_t dsa_kv = (size_t)cfg.n_kv_heads * (size_t)cfg.head_dim;
    const size_t dsa_per = lin_bytes(dsa_q_loc + 2u * dsa_kv, D, true)
                         + lin_bytes(D, dsa_q_loc, true);
    total += (size_t)cfg.num_dsa_blocks * dsa_per;
    const size_t idx_per = lin_bytes((size_t)cfg.dsa.n_heads * (size_t)cfg.dsa.head_dim, D, true)
                         + lin_bytes((size_t)cfg.dsa.head_dim, D, false)
                         + lin_bytes((size_t)cfg.dsa.n_heads, D, false);
    total += (size_t)cfg.num_dsa_indexers * idx_per;

    const size_t dense_per = lin_bytes((size_t)tp.dense_i_local, D, true)
                           + lin_bytes(D, (size_t)tp.dense_i_local, true);
    total += (size_t)cfg.num_dense_ffn_blocks * dense_per;

    const int n_moe = cfg.num_moe_blocks + (has_mtp ? 1 : 0);
    const size_t moe_non_exp = lin_bytes((size_t)cfg.moe.expert_latent_dim, D, true)
                             + lin_bytes(D, (size_t)cfg.moe.expert_latent_dim, true)
                             + lin_bytes((size_t)tp.shared_i_local, D, true)
                             + lin_bytes(D, (size_t)tp.shared_i_local, true)
                             + (size_t)cfg.moe.num_experts * D * 2u;
    total += (size_t)n_moe * moe_non_exp;

    if (has_mtp) {
        total += lin_bytes(D, 2u * D, true) + dsa_per;
        total += lin_bytes((size_t)cfg.mtp.dsa_n_heads * (size_t)cfg.mtp.dsa_head_dim, D, true);
    }
    return total;
}

inline NemoChonkColdMoePlan nemochonk_auto_cold_moe_plan(
    const NemoChonkConfig& cfg,
    const NemoChonkTpPlan& tp,
    int requested_cold_pct,
    size_t vram_budget_bytes,
    int max_seq_len,
    int n_slots,
    bool fast_fp8,
    bool has_mtp,
    int min_dyn_slots = 16,
    bool spec_enabled = false,
    int max_verify_t = 4,
    size_t extra_fixed_bytes = 0) {
    const int k_min = std::max(std::max(16, min_dyn_slots), cfg.moe.num_experts_per_tok);
    auto base = NemoChonkColdMoePlan::make(tp.e_count, requested_cold_pct, cfg.moe.expert_hidden_dim, cfg.moe.expert_latent_dim, k_min);
    if (vram_budget_bytes == 0 || cfg.num_moe_blocks == 0 || tp.e_count <= 0) {
        return base;
    }
    const int n_moe_layers = cfg.num_moe_blocks + (has_mtp ? 1 : 0);
    const size_t non_exp = nemochonk_estimate_non_expert_bytes(cfg, tp, fast_fp8, has_mtp);
    const size_t slots_n = (size_t)std::max(1, n_slots);
    const size_t kv_bytes = slots_n * nemochonk_estimate_kv_bytes_per_slot(cfg, max_seq_len);
    size_t ckpt_bytes = 0;
    if (has_mtp || spec_enabled) {
        const size_t conv_len = (size_t)std::max(0, cfg.gdp.conv_kernel_size - 1);
        const size_t qkv_conv_elems = (size_t)tp.gdp_h_local * (
            (size_t)cfg.gdp.qk_head_dim +
            (size_t)cfg.gdp.num_householder * (size_t)(cfg.gdp.qk_head_dim + cfg.gdp.v_head_dim));
        const size_t per_gdp_ckpt = qkv_conv_elems * conv_len * 2u +
            (size_t)tp.gdp_h_local * (size_t)cfg.gdp.v_head_dim * (size_t)cfg.gdp.qk_head_dim * sizeof(float);
        ckpt_bytes = slots_n * (size_t)std::max(1, max_verify_t) * (size_t)cfg.num_gdp_blocks * per_gdp_ckpt;
    }
    const size_t scratch_and_headroom = 6ull * 1024ull * 1024ull * 1024ull;
    const size_t fixed_bytes = non_exp + kv_bytes + ckpt_bytes + extra_fixed_bytes + scratch_and_headroom;
    const size_t full_exp_bytes = (size_t)n_moe_layers * (size_t)tp.e_count * base.raw_expert_bytes;

    if (requested_cold_pct <= 0 && fixed_bytes + full_exp_bytes <= vram_budget_bytes) {
        return base;
    }

    size_t avail_exp = (vram_budget_bytes > fixed_bytes) ? (vram_budget_bytes - fixed_bytes) : 0u;
    size_t per_layer_bytes = (n_moe_layers > 0) ? (avail_exp / (size_t)n_moe_layers) : 0u;
    int max_slots_per_layer = (base.raw_expert_bytes > 0) ? (int)(per_layer_bytes / base.raw_expert_bytes) : tp.e_count;
    max_slots_per_layer = std::clamp(max_slots_per_layer, std::min(tp.e_count, k_min), tp.e_count);

    if (requested_cold_pct <= 0) {
        return NemoChonkColdMoePlan::make(
            tp.e_count, 100, cfg.moe.expert_hidden_dim, cfg.moe.expert_latent_dim, max_slots_per_layer);
    }

    if (base.n_hot + base.n_dyn_slots <= max_slots_per_layer) {
        int extra_dyn = std::min(base.n_cold, max_slots_per_layer - base.n_hot);
        return NemoChonkColdMoePlan::make(
            tp.e_count, base.cold_pct, cfg.moe.expert_hidden_dim, cfg.moe.expert_latent_dim, std::max(k_min, extra_dyn));
    }

    int target_hot = std::max(0, max_slots_per_layer - k_min);
    int target_cold = tp.e_count - target_hot;
    int eff_pct = std::clamp((target_cold * 100 + tp.e_count - 1) / tp.e_count, 1, 100);
    auto upgraded = NemoChonkColdMoePlan::make(
        tp.e_count, eff_pct, cfg.moe.expert_hidden_dim, cfg.moe.expert_latent_dim, k_min);
    int dyn_fit = std::max(k_min, max_slots_per_layer - upgraded.n_hot);
    return NemoChonkColdMoePlan::make(
        tp.e_count, eff_pct, cfg.moe.expert_hidden_dim, cfg.moe.expert_latent_dim, dyn_fit);
}

inline float nemochonk_f16_bits_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (uint32_t)(h >> 10) & 0x1Fu;
    uint32_t mant = (uint32_t)(h & 0x03FFu);
    uint32_t u = 0;
    if (exp == 0u) {
        if (mant == 0u) {
            u = sign;
        } else {
            exp = 1u;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            u = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        u = sign | 0x7F800000u | (mant << 13);
    } else {
        u = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t nemochonk_f32_to_bf16_bits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    uint32_t lsb = (u >> 16) & 1u;
    return (uint16_t)((u + 0x7FFFu + lsb) >> 16);
}

inline size_t nemochonk_exl3_trellis_bytes_x2(int rows, int cols, uint32_t bits_x2) {
    if (rows <= 0 || cols <= 0 || (rows & 15) != 0 || (cols & 15) != 0 || bits_x2 < 2u || bits_x2 > 16u) return 0u;
    return (size_t)(cols / 16) * (size_t)(rows / 16) * (size_t)(bits_x2 * 16u);
}

inline size_t nemochonk_exl3_trellis_bytes(int rows, int cols, uint32_t bits) {
    if (rows <= 0 || cols <= 0 || (rows & 15) != 0 || (cols & 15) != 0 || bits == 0u) return 0u;
    return nemochonk_exl3_trellis_bytes_x2(rows, cols, bits * 2u);
}

inline bool nemochonk_exl3_dims_aligned(int full_rows, int full_cols, int slice_start, int slice_count) {
    if (full_rows <= 0 || full_cols <= 0 || slice_start < 0 || slice_count <= 0) return false;
    return ((full_rows & 127) == 0) && ((full_cols & 127) == 0) &&
           ((slice_start & 127) == 0) && ((slice_count & 127) == 0);
}

inline void nemochonk_exl3_slice_trellis_rows_x2(
    const uint8_t* full_trellis,
    int full_rows,
    int cols,
    uint32_t bits_x2,
    int row_start,
    int local_rows,
    std::vector<uint8_t>& out) {
    if (!nemochonk_exl3_dims_aligned(full_rows, cols, row_start, local_rows) ||
        row_start + local_rows > full_rows || bits_x2 < 2u || bits_x2 > 16u) {
        throw std::runtime_error("NemoChonk EXL3 row slice must be 128-aligned and in-bounds");
    }
    const size_t tile_bytes = (size_t)bits_x2 * 16u;
    const size_t tk_cnt = (size_t)(cols / 16);
    const size_t full_row_bytes = (size_t)(full_rows / 16) * tile_bytes;
    const size_t local_row_bytes = (size_t)(local_rows / 16) * tile_bytes;
    const size_t col_off = (size_t)(row_start / 16) * tile_bytes;
    out.resize(tk_cnt * local_row_bytes);
    for (size_t tk = 0; tk < tk_cnt; ++tk) {
        std::memcpy(
            out.data() + tk * local_row_bytes,
            full_trellis + tk * full_row_bytes + col_off,
            local_row_bytes);
    }
}

inline void nemochonk_exl3_slice_trellis_rows(
    const uint8_t* full_trellis,
    int full_rows,
    int cols,
    uint32_t bits,
    int row_start,
    int local_rows,
    std::vector<uint8_t>& out) {
    nemochonk_exl3_slice_trellis_rows_x2(full_trellis, full_rows, cols, bits * 2u, row_start, local_rows, out);
}

inline void nemochonk_exl3_slice_trellis_cols_x2(
    const uint8_t* full_trellis,
    int rows,
    int full_cols,
    uint32_t bits_x2,
    int col_start,
    int local_cols,
    std::vector<uint8_t>& out) {
    if (!nemochonk_exl3_dims_aligned(rows, full_cols, col_start, local_cols) ||
        col_start + local_cols > full_cols || bits_x2 < 2u || bits_x2 > 16u) {
        throw std::runtime_error("NemoChonk EXL3 col slice must be 128-aligned and in-bounds");
    }
    const size_t tile_bytes = (size_t)bits_x2 * 16u;
    const size_t full_row_bytes = (size_t)(rows / 16) * tile_bytes;
    const size_t tk_start = (size_t)(col_start / 16);
    const size_t tk_local = (size_t)(local_cols / 16);
    const size_t local_bytes = tk_local * full_row_bytes;
    out.resize(local_bytes);
    std::memcpy(out.data(), full_trellis + tk_start * full_row_bytes, local_bytes);
}

inline void nemochonk_exl3_slice_trellis_cols(
    const uint8_t* full_trellis,
    int rows,
    int full_cols,
    uint32_t bits,
    int col_start,
    int local_cols,
    std::vector<uint8_t>& out) {
    nemochonk_exl3_slice_trellis_cols_x2(full_trellis, rows, full_cols, bits * 2u, col_start, local_cols, out);
}

using NemoChonkDFlash2Config = DFlash2Config;

inline int nemochonk_dflash2_hot_vocab_size(int target_vocab_size, int requested_hot_vocab) {
    return dflash2_hot_vocab_size(target_vocab_size, requested_hot_vocab);
}

inline int nemochonk_dflash2_tp_hot_vocab_size(int target_vocab_size, int vocab_local, int requested_hot_vocab) {
    return dflash2_tp_hot_vocab_size(target_vocab_size, vocab_local, requested_hot_vocab);
}

inline int nemochonk_dflash2_kv_cap(bool is_sliding, int sliding_window, int max_seq_len) {
    return dflash2_kv_cap(is_sliding, sliding_window, max_seq_len);
}

inline int nemochonk_dflash2_server_swa_window(const NemoChonkDFlash2Config& cfg) {
    return dflash2_server_swa_window(cfg);
}

inline int nemochonk_dflash2_default_draft_k(int block_size, int requested_k, bool bench_mode) {
    return dflash2_default_draft_k(block_size, requested_k, bench_mode);
}

inline int nemochonk_metal_verify_cp_width(bool spec_enabled, int draft_k, int max_verify_t) {
    if (!spec_enabled || max_verify_t <= 0) return 0;
    return std::clamp(std::max(1, draft_k) + 1, 1, max_verify_t);
}

struct NemoChonkMetalPrefixCachePlan {
    size_t one_snap_bytes = 0;
    size_t bytes_per_kv_block = 0;
    int num_snapshots = 0;
    int num_kv_blocks = 0;
    bool include_dspark = false;
};

inline NemoChonkMetalPrefixCachePlan nemochonk_plan_metal_prefix_cache(
    const NemoChonkConfig& cfg,
    int max_seq_len,
    int max_slots,
    int kv_block_size,
    size_t idx_row_bytes,
    size_t kv_row_bytes,
    bool mtp_loaded,
    size_t df2_snap_bytes,
    size_t free_budget_bytes,
    bool cold_moe_active,
    int env_snapshots = -1,
    double env_prefix_gb = -1.0,
    size_t df2_kv_row_bytes = 0u) {
    NemoChonkMetalPrefixCachePlan out{};
    if (kv_block_size <= 0 || max_seq_len <= 0 || max_slots <= 0) return out;
    const int conv_state_len = std::max(0, cfg.gdp.conv_kernel_size - 1);
    const size_t conv_bytes = (size_t)cfg.gdp.conv_dim() * (size_t)conv_state_len * 2u;
    const size_t ssm_bytes = (size_t)cfg.gdp.n_v_heads * (size_t)cfg.gdp.v_head_dim * (size_t)cfg.gdp.qk_head_dim * 4u;
    const size_t mtp_h_bytes = mtp_loaded ? ((size_t)cfg.dim * 2u) : 0u;
    out.one_snap_bytes = (size_t)cfg.num_gdp_blocks * (conv_bytes + ssm_bytes) + mtp_h_bytes + df2_snap_bytes;

    const size_t n_dsa_idx = (size_t)cfg.num_dsa_indexers + (mtp_loaded ? 1u : 0u);
    const size_t n_dsa_kv = (size_t)cfg.num_dsa_blocks + (mtp_loaded ? 1u : 0u);
    out.bytes_per_kv_block = (size_t)kv_block_size * (n_dsa_idx * idx_row_bytes + n_dsa_kv * kv_row_bytes + df2_kv_row_bytes);

    constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
    const double free_gib = (double)free_budget_bytes / kGiB;
    const double one_snap_gib = (double)out.one_snap_bytes / kGiB;
    const double prefix_budget_gib = std::max(0.0, free_gib * 0.75);

    int req_snaps = 0;
    if (env_snapshots >= 0) {
        req_snaps = env_snapshots;
    } else if (!cold_moe_active && free_gib >= 0.5 && one_snap_gib > 0.0 && std::isfinite(prefix_budget_gib)) {
        constexpr double kDefaultSnapshotCapGiB = 2.0;
        const double snap_budget_gib = std::min(kDefaultSnapshotCapGiB, prefix_budget_gib * 0.25);
        const double raw = snap_budget_gib / one_snap_gib;
        if (std::isfinite(raw) && raw >= 1.0) {
            req_snaps = std::clamp((int)std::floor(raw), 0, 64);
        }
    }

    if (req_snaps <= 0 || out.bytes_per_kv_block == 0u) return out;

    const int blocks_per_seq = (max_seq_len + kv_block_size - 1) / kv_block_size;
    const int desired_blocks = std::max(blocks_per_seq, max_slots * blocks_per_seq);
    const double rem_for_pool_gib = std::max(0.0, prefix_budget_gib - (double)req_snaps * one_snap_gib);
    const double seq_pool_gib = ((double)blocks_per_seq * (double)out.bytes_per_kv_block) / kGiB;
    double cap_gib = (env_prefix_gb > 0.0) ? std::max(0.25, env_prefix_gb) : std::min(std::max(4.0, seq_pool_gib), rem_for_pool_gib);
    const int cap_blocks = (int)((cap_gib * kGiB) / (double)out.bytes_per_kv_block);
    const int min_blocks = std::min(256, blocks_per_seq);
    if (cap_blocks < min_blocks) return out;

    out.num_snapshots = req_snaps;
    out.num_kv_blocks = std::max(min_blocks, std::min(desired_blocks, cap_blocks));
    out.include_dspark = (df2_snap_bytes > 0u || df2_kv_row_bytes > 0u);
    return out;
}

inline size_t nemochonk_rocm_free_budget_bytes(
    size_t vram_budget_b,
    size_t accounted_alloc_b,
    bool is_integrated,
    size_t post_vram_free_b,
    bool has_env_budget_override) {
    const size_t budget_rem = (vram_budget_b > accounted_alloc_b) ? (vram_budget_b - accounted_alloc_b) : 0u;
    if (is_integrated) {
        return budget_rem;
    }
    if (has_env_budget_override) {
        return std::min(post_vram_free_b, budget_rem);
    }
    return post_vram_free_b;
}

inline NemoChonkMetalPrefixCachePlan nemochonk_plan_rocm_prefix_cache(
    const NemoChonkConfig& cfg,
    int max_seq_len,
    int max_slots,
    int kv_block_size,
    size_t idx_row_bytes,
    size_t kv_row_bytes,
    bool mtp_loaded,
    size_t df2_snap_bytes,
    size_t free_budget_bytes,
    bool cold_moe_active,
    bool prefix_cache_enabled = true,
    int env_prefix_cache = -1,
    int env_snapshots = -1,
    double env_prefix_gb = -1.0,
    size_t df2_kv_row_bytes = 0u) {
    if (!prefix_cache_enabled || env_prefix_cache == 0) {
        return {};
    }
    NemoChonkMetalPrefixCachePlan plan = nemochonk_plan_metal_prefix_cache(
        cfg, max_seq_len, max_slots, kv_block_size, idx_row_bytes, kv_row_bytes,
        mtp_loaded, df2_snap_bytes, free_budget_bytes, cold_moe_active,
        env_snapshots, env_prefix_gb, df2_kv_row_bytes);
    const int blocks_per_seq = (kv_block_size > 0 && max_seq_len > 0)
        ? ((max_seq_len + kv_block_size - 1) / kv_block_size) : 0;
    if (plan.num_kv_blocks < blocks_per_seq) {
        return {};
    }
    return plan;
}

struct NemoChonkCudaPrefixCachePlan {
    size_t one_snap_bytes = 0;
    size_t bytes_per_kv_block = 0;
    size_t reserve_bytes = 0;
    size_t total_alloc_bytes = 0;
    int num_snapshots = 0;
    int num_kv_blocks = 0;
    bool include_dspark = false;
};

inline NemoChonkCudaPrefixCachePlan nemochonk_plan_cuda_prefix_cache(
    const NemoChonkConfig& cfg,
    const NemoChonkTpPlan& tp_plan,
    int max_seq_len,
    int max_slots,
    int kv_block_size,
    size_t idx_row_bytes,
    size_t kv_row_bytes,
    bool mtp_loaded,
    size_t df2_snap_bytes,
    size_t free_vram_bytes,
    bool disable_prefix_cache = false,
    int env_snapshots = -1,
    double env_prefix_gb = -1.0,
    size_t df2_kv_row_bytes = 0u,
    bool unified_memory = false) {
    NemoChonkCudaPrefixCachePlan out{};
    if (disable_prefix_cache || kv_block_size <= 0 || max_seq_len <= 0 || max_slots <= 0) return out;
    if (env_snapshots == 0) return out;

    const int conv_state_len = std::max(0, cfg.gdp.conv_kernel_size - 1);
    const size_t q_dim_loc = (size_t)tp_plan.gdp_h_local * (size_t)cfg.gdp.qk_head_dim;
    const size_t k_dim_loc = (size_t)tp_plan.gdp_h_local * (size_t)cfg.gdp.num_householder * (size_t)cfg.gdp.qk_head_dim;
    const size_t v_dim_loc = (size_t)tp_plan.gdp_h_local * (size_t)cfg.gdp.num_householder * (size_t)cfg.gdp.v_head_dim;
    const size_t conv_bytes = (q_dim_loc + k_dim_loc + v_dim_loc) * (size_t)conv_state_len * 2u;
    const size_t ssm_bytes = (size_t)tp_plan.gdp_h_local * (size_t)cfg.gdp.v_head_dim * (size_t)cfg.gdp.qk_head_dim * 4u;
    const size_t mtp_h_bytes = mtp_loaded ? ((size_t)cfg.dim * 2u) : 0u;
    out.one_snap_bytes = (size_t)cfg.num_gdp_blocks * (conv_bytes + ssm_bytes) + mtp_h_bytes + df2_snap_bytes;

    const size_t n_dsa_idx = (size_t)cfg.num_dsa_indexers + (mtp_loaded ? 1u : 0u);
    const size_t n_dsa_kv = (size_t)cfg.num_dsa_blocks + (mtp_loaded ? 1u : 0u);
    out.bytes_per_kv_block = (size_t)kv_block_size * (n_dsa_idx * idx_row_bytes + n_dsa_kv * kv_row_bytes + df2_kv_row_bytes);
    if (out.bytes_per_kv_block == 0u || out.one_snap_bytes == 0u) return out;

    constexpr size_t kGiB = 1024ull * 1024ull * 1024ull;
    constexpr size_t kMinReserve = 12ull * kGiB;
    constexpr size_t kUmaMinReserve = 6ull * kGiB;
    if (unified_memory && free_vram_bytes <= kUmaMinReserve) return out;
    const int blocks_per_seq_pre = (max_seq_len + kv_block_size - 1) / kv_block_size;
    const size_t desired_blocks_pre = (size_t)std::max(blocks_per_seq_pre, max_slots * blocks_per_seq_pre);
    size_t reserve_target = std::min(std::max(kMinReserve, free_vram_bytes / 8u), free_vram_bytes / 3u);
    if (unified_memory) {
        reserve_target = std::max(reserve_target, kUmaMinReserve);
    }
    {
        const size_t need = desired_blocks_pre * out.bytes_per_kv_block + out.one_snap_bytes;
        const size_t usable_if_kept = (free_vram_bytes > reserve_target) ? (free_vram_bytes - reserve_target) : 0u;
        if ((usable_if_kept * 3u) / 4u < need) {
            reserve_target = unified_memory
                ? kUmaMinReserve
                : std::min<size_t>((size_t)(2ull * kGiB), free_vram_bytes / 3u);
        }
    }
    out.reserve_bytes = reserve_target;
    const size_t usable_bytes = (free_vram_bytes > out.reserve_bytes) ? (free_vram_bytes - out.reserve_bytes) : 0u;
    const size_t prefix_budget_bytes = (usable_bytes * 3u) / 4u;

    const int blocks_per_seq = (max_seq_len + kv_block_size - 1) / kv_block_size;
    const int desired_blocks = std::max(blocks_per_seq, max_slots * blocks_per_seq);
    const int min_blocks = blocks_per_seq;
    const size_t min_pool_bytes = (size_t)min_blocks * out.bytes_per_kv_block;

    int req_snaps = 0;
    if (env_snapshots > 0) {
        req_snaps = std::clamp(env_snapshots, 1, 64);
    } else if (prefix_budget_bytes >= out.one_snap_bytes + min_pool_bytes) {
        const size_t snap_budget = prefix_budget_bytes / 4u;
        const size_t raw = snap_budget / out.one_snap_bytes;
        if (raw >= 1u) {
            req_snaps = std::clamp((int)raw, 1, 64);
        } else {
            req_snaps = (prefix_budget_bytes >= 2u * out.one_snap_bytes + min_pool_bytes) ? 2 : 1;
        }
    } else {
        return out;
    }

    size_t snap_total_bytes = (size_t)req_snaps * out.one_snap_bytes;
    if (snap_total_bytes + min_pool_bytes > usable_bytes) {
        if (usable_bytes <= min_pool_bytes) return out;
        req_snaps = (int)((usable_bytes - min_pool_bytes) / out.one_snap_bytes);
        if (req_snaps <= 0) return out;
        snap_total_bytes = (size_t)req_snaps * out.one_snap_bytes;
    }

    const size_t max_pool_by_usable = usable_bytes - snap_total_bytes;
    const size_t rem_for_pool_bytes = (prefix_budget_bytes > snap_total_bytes)
        ? (prefix_budget_bytes - snap_total_bytes)
        : max_pool_by_usable;
    const size_t desired_pool_bytes = (size_t)desired_blocks * out.bytes_per_kv_block;
    size_t cap_bytes = std::min(std::max((size_t)(4ull * kGiB), desired_pool_bytes), rem_for_pool_bytes);
    if (env_prefix_gb > 0.0 && std::isfinite(env_prefix_gb)) {
        const double req_bytes_d = std::max(0.25, env_prefix_gb) * (double)kGiB;
        const size_t req_bytes = (req_bytes_d >= (double)max_pool_by_usable)
            ? max_pool_by_usable
            : (size_t)req_bytes_d;
        cap_bytes = std::min(max_pool_by_usable, req_bytes);
    }

    const int cap_blocks = (int)(cap_bytes / out.bytes_per_kv_block);
    if (cap_blocks < min_blocks) return out;

    out.num_snapshots = req_snaps;
    out.num_kv_blocks = std::max(min_blocks, std::min(desired_blocks, cap_blocks));
    out.total_alloc_bytes = (size_t)out.num_snapshots * out.one_snap_bytes +
                            (size_t)out.num_kv_blocks * out.bytes_per_kv_block;
    out.include_dspark = (df2_snap_bytes > 0u || df2_kv_row_bytes > 0u);
    return out;
}

struct NemoChonkBlockCopyRun {
    int logical_start = 0;
    int phys_start = 0;
    int count = 0;
};

inline std::vector<NemoChonkBlockCopyRun> nemochonk_coalesce_block_runs(
    const int32_t* block_table,
    int b_start,
    int b_end,
    int num_kv_blocks) {
    std::vector<NemoChonkBlockCopyRun> runs;
    if (!block_table || b_start >= b_end || num_kv_blocks <= 0) return runs;
    for (int b = std::max(0, b_start); b < b_end; ) {
        const int32_t phys = block_table[b];
        if (phys < 0 || phys >= num_kv_blocks) {
            ++b;
            continue;
        }
        int run = 1;
        while (b + run < b_end) {
            const int32_t next_phys = block_table[b + run];
            if (next_phys != phys + run || next_phys >= num_kv_blocks) break;
            ++run;
        }
        runs.push_back(NemoChonkBlockCopyRun{b, phys, run});
        b += run;
    }
    return runs;
}

struct NemoChonkDf2RingCopySpan {
    int ring_tok = 0;
    int pool_tok = 0;
    int count = 0;
};

inline void nemochonk_df2_record_commit(int& committed_start, int& committed_end, int start_pos, int count) {
    if (count <= 0 || start_pos < 0) return;
    if (committed_start < 0 || start_pos > committed_end) {
        committed_start = start_pos;
        committed_end = start_pos + count;
    } else {
        if (start_pos < committed_start) committed_start = start_pos;
        if (start_pos + count > committed_end) committed_end = start_pos + count;
    }
}

inline std::vector<NemoChonkDf2RingCopySpan> nemochonk_plan_df2_ring_block_copies(
    const int32_t* block_table,
    int b_start,
    int b_end,
    int total_blocks,
    int kv_block_size,
    int layer_kv_cap,
    int layer_window,
    int num_kv_blocks,
    bool is_restore,
    int committed_start = 0,
    int committed_end = -1) {
    std::vector<NemoChonkDf2RingCopySpan> spans;
    if (!block_table || b_start >= b_end || total_blocks <= 0 ||
        kv_block_size <= 0 || layer_kv_cap <= 0 || num_kv_blocks <= 0) {
        return spans;
    }
    const int clamped_end = std::min(b_end, total_blocks);
    const int total_pos = total_blocks * kv_block_size;
    const int live_b_start = (total_pos > layer_kv_cap)
        ? ((total_pos - layer_kv_cap + kv_block_size - 1) / kv_block_size)
        : 0;
    int lo = std::max({0, b_start, live_b_start});
    int min_tok = 0;
    if (is_restore) {
        const int need_toks = (layer_window > 0) ? std::min(layer_kv_cap, layer_window) : layer_kv_cap;
        const int win_b_start = (total_pos > need_toks)
            ? ((total_pos - need_toks) / kv_block_size)
            : 0;
        lo = std::max(lo, win_b_start);
    } else {
        const int eff_end = (committed_end < 0) ? total_pos : committed_end;
        if (committed_start < 0 || eff_end < total_pos) {
            return spans;
        }
        min_tok = std::max(0, committed_start);
        lo = std::max(lo, min_tok / kv_block_size);
    }
    auto emit_span = [&](int ring_tok, int pool_tok, int count) {
        if (count <= 0) return;
        if (!spans.empty()) {
            auto& prev = spans.back();
            if (prev.ring_tok + prev.count == ring_tok &&
                prev.pool_tok + prev.count == pool_tok) {
                prev.count += count;
                return;
            }
        }
        spans.push_back(NemoChonkDf2RingCopySpan{ring_tok, pool_tok, count});
    };
    for (int b = lo; b < clamped_end; ++b) {
        const int32_t phys = block_table[b];
        if (phys < 0 || phys >= num_kv_blocks) continue;
        const int blk_pos0 = b * kv_block_size;
        const int in_blk_off = (!is_restore && min_tok > blk_pos0) ? (min_tok - blk_pos0) : 0;
        if (in_blk_off >= kv_block_size) continue;
        int rem = kv_block_size - in_blk_off;
        int cur_ring = (blk_pos0 + in_blk_off) % layer_kv_cap;
        int cur_pool = phys * kv_block_size + in_blk_off;
        while (rem > 0) {
            const int take = std::min(rem, layer_kv_cap - cur_ring);
            emit_span(cur_ring, cur_pool, take);
            cur_ring = (cur_ring + take) % layer_kv_cap;
            cur_pool += take;
            rem -= take;
        }
    }
    return spans;
}

struct NemoChonkMtpExpertPlan {
    int num_experts = 0;
    int e_start = 0;
    int e_count = 0;
    int router_logits_width = 0;
};

inline NemoChonkMtpExpertPlan nemochonk_mtp_expert_plan(
    int mtp_num_experts,
    int target_num_experts,
    int tp_size,
    int tp_rank) {
    NemoChonkMtpExpertPlan out{};
    const int n_exp = (mtp_num_experts > 0) ? mtp_num_experts : std::max(0, target_num_experts);
    const int ts = std::max(1, tp_size);
    const int tr = std::clamp(tp_rank, 0, ts - 1);
    const int base = n_exp / ts;
    const int rem = n_exp % ts;
    out.num_experts = n_exp;
    out.e_count = base + (tr < rem ? 1 : 0);
    out.e_start = tr * base + std::min(tr, rem);
    out.router_logits_width = std::max(std::max(0, target_num_experts), n_exp);
    return out;
}

inline int nemochonk_mtp_chain_next_b(
    int start_pos,
    int verify_t,
    int requested_next_b,
    int max_seq_len) {
    if (verify_t < 2 || requested_next_b <= 0 || max_seq_len <= 0 || start_pos < 0) return 0;
    const int k = verify_t - 1;
    const int room = max_seq_len - (start_pos + k);
    if (room <= 0) return 0;
    return std::min(requested_next_b, room);
}

inline bool nemochonk_rocm_mtp_chain_graph_eligible(
    bool use_graph,
    int n_cold,
    bool has_exl3,
    int verify_t) {
    if (!use_graph || n_cold > 0 || verify_t < 2) return false;
    if (has_exl3 && verify_t >= 16) return false;
    return true;
}

inline constexpr bool nemochonk_rocm_mxfp4_moe_use_grouped_wmma(
    int T,
    int num_experts) {
    return T >= 12 && num_experts > 0 && num_experts <= 512;
}

inline constexpr int nemochonk_rocm_mtp_batch_draft_k(
    int B,
    int requested_k,
    int draft_k,
    int max_slots,
    int tp_size,
    bool is_integrated,
    int elastic_max_k = 3) {
    if (requested_k <= 0 || B <= 0 || draft_k <= 0) return 0;
    if (B == 1) return (requested_k < draft_k) ? requested_k : draft_k;
    if (is_integrated || tp_size != 1 || B > max_slots) return 0;
    int cap = (draft_k < elastic_max_k) ? draft_k : elastic_max_k;
    return (requested_k < cap) ? requested_k : cap;
}

inline bool nemochonk_rocm_df2_use_mxfp4_weights(const char* env_val) {
    if (!env_val || env_val[0] == '\0') return true;
    std::string s(env_val);
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (s == "bf16" || s == "0" || s == "off" || s == "false") return false;
    return true;
}

inline size_t nemochonk_rocm_uma_vram_budget_bytes(
    size_t vram_free_b,
    size_t vram_total_b,
    bool is_integrated,
    size_t gtt_total_b,
    size_t gtt_used_b,
    const char* env_vram_budget_gb = nullptr,
    size_t host_avail_b = 0u,
    size_t gtt_os_margin_b = (2ull << 30)) {
    if (env_vram_budget_gb && env_vram_budget_gb[0] != '\0') {
        char* endp = nullptr;
        double gb = std::strtod(env_vram_budget_gb, &endp);
        if (endp != env_vram_budget_gb && gb > 0.0) {
            return (size_t)(gb * (double)(1ull << 30));
        }
    }
    size_t base = (vram_free_b > 0u) ? vram_free_b : vram_total_b;
    if (is_integrated && gtt_total_b > gtt_used_b) {
        size_t gtt_free = gtt_total_b - gtt_used_b;
        size_t usable_pool = (host_avail_b > 0u) ? std::min(gtt_free, host_avail_b) : gtt_free;
        if (usable_pool > gtt_os_margin_b) {
            base += (usable_pool - gtt_os_margin_b);
        }
    }
    return base;
}

inline constexpr bool nemochonk_rocm_uma_should_spill_managed(
    bool is_integrated,
    size_t vram_free_b,
    size_t alloc_bytes,
    size_t vram_reserve_b = (1ull << 30)) {
    if (!is_integrated) return false;
    return vram_free_b < alloc_bytes || (vram_free_b - alloc_bytes) < vram_reserve_b;
}

struct NemoChonkMtpTreeTopology {
    int num_nodes = 0;
    int num_mtp_steps = 0;
    int step1_batch = 0;
    int32_t parent[kMaxMtpTreeNodes] = {};
    int32_t depth[kMaxMtpTreeNodes] = {};
    uint32_t ancestor_mask[kMaxMtpTreeNodes] = {};
    uint32_t step1_amask[2] = {1u, 2u};
};

inline NemoChonkMtpTreeTopology nemochonk_mtp_tree_topology(int tree_size) {
    NemoChonkMtpTreeTopology t{};
    const int sz = std::clamp(tree_size, 2, kMaxMtpTreeNodes);
    t.num_nodes = sz;
    t.parent[0] = -1;
    t.depth[0] = 0;
    t.ancestor_mask[0] = 1u;

    if (sz == 2) {
        t.num_mtp_steps = 1;
        t.step1_batch = 0;
        t.parent[1] = 0;
    } else if (sz == 3) {
        t.num_mtp_steps = 1;
        t.step1_batch = 0;
        t.parent[1] = 0;
        t.parent[2] = 0;
    } else if (sz == 4) {
        t.num_mtp_steps = 2;
        t.step1_batch = 1;
        t.parent[1] = 0;
        t.parent[2] = 0;
        t.parent[3] = 1;
    } else if (sz == 5) {
        t.num_mtp_steps = 2;
        t.step1_batch = 2;
        t.parent[1] = 0;
        t.parent[2] = 0;
        t.parent[3] = 1;
        t.parent[4] = 2;
    } else if (sz == 6) {
        t.num_mtp_steps = 3;
        t.step1_batch = 2;
        t.parent[1] = 0;
        t.parent[2] = 0;
        t.parent[3] = 1;
        t.parent[4] = 2;
        t.parent[5] = 3;
    } else if (sz == 7) {
        t.num_mtp_steps = 3;
        t.step1_batch = 2;
        t.parent[1] = 0;
        t.parent[2] = 0;
        t.parent[3] = 1;
        t.parent[4] = 1;
        t.parent[5] = 2;
        t.parent[6] = 3;
    } else {
        t.num_mtp_steps = 3;
        t.step1_batch = 2;
        t.parent[1] = 0;
        t.parent[2] = 0;
        t.parent[3] = 1;
        t.parent[4] = 1;
        t.parent[5] = 2;
        t.parent[6] = 3;
        t.parent[7] = 3;
    }

    for (int i = 1; i < sz; ++i) {
        const int p = t.parent[i];
        t.depth[i] = t.depth[p] + 1;
        t.ancestor_mask[i] = t.ancestor_mask[p] | (1u << i);
    }
    t.step1_amask[0] = 1u;
    t.step1_amask[1] = 2u;
    return t;
}

inline bool nemochonk_mtp_tree_can_draft(int anchor_pos, int tree_size, int max_seq_len) {
    if (anchor_pos < 1 || tree_size < 2 || tree_size > kMaxMtpTreeNodes || max_seq_len <= 0) return false;
    return (anchor_pos + tree_size) <= max_seq_len;
}

inline int nemochonk_mtp_tree_commit_plan(
    const int32_t* path_nodes,
    int emitted,
    int anchor_pos,
    int32_t* out_kv_positions,
    int32_t* out_tok_src_nodes,
    int32_t* out_h_src_nodes,
    int32_t& out_last_h_node) {
    if (!path_nodes || emitted <= 0) {
        out_last_h_node = 0;
        return 0;
    }
    const int acc = emitted - 1;
    for (int j = 0; j < acc; ++j) {
        if (out_kv_positions) out_kv_positions[j] = anchor_pos + j;
        if (out_tok_src_nodes) out_tok_src_nodes[j] = path_nodes[j + 1];
        if (out_h_src_nodes) out_h_src_nodes[j] = path_nodes[j];
    }
    out_last_h_node = path_nodes[acc];
    return acc;
}

inline bool nemochonk_rocm_mtp_mxfp4_eligible(
    bool draft_nvfp4,
    bool is_exl3,
    bool has_bf16_or_mxfp8,
    int rows,
    int cols) {
    return draft_nvfp4 && !is_exl3 && has_bf16_or_mxfp8 && rows > 0 && cols > 0 && (cols % 32) == 0;
}

inline void nemochonk_mxfp4_quantize_block32_cpu(
    const float* src32,
    uint8_t* dst16,
    uint8_t& out_scale_e8m0) {
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) {
        float a = std::fabs(src32[i]);
        if (a > amax) amax = a;
    }
    if (!(amax > 0.0f)) {
        out_scale_e8m0 = 0u;
        for (int i = 0; i < 16; ++i) dst16[i] = 0u;
        return;
    }
    int exp_unbiased = static_cast<int>(std::ceil(std::log2(amax / 6.0f)));
    if (exp_unbiased < -126) exp_unbiased = -126;
    if (exp_unbiased > 127) exp_unbiased = 127;
    out_scale_e8m0 = static_cast<uint8_t>(exp_unbiased + 127);
    const float inv_scale = std::ldexp(1.0f, -exp_unbiased);
    auto quant_nib = [&](float x) -> uint8_t {
        uint8_t sign = (x < 0.0f) ? 8u : 0u;
        float v = std::fabs(x) * inv_scale;
        uint8_t mag = 7u;
        if (v < 0.25f) mag = 0u;
        else if (v < 0.75f) mag = 1u;
        else if (v < 1.25f) mag = 2u;
        else if (v < 1.75f) mag = 3u;
        else if (v < 2.5f) mag = 4u;
        else if (v < 3.5f) mag = 5u;
        else if (v < 5.0f) mag = 6u;
        return static_cast<uint8_t>(sign | mag);
    };
    for (int i = 0; i < 16; ++i) {
        uint8_t lo = quant_nib(src32[2 * i]);
        uint8_t hi = quant_nib(src32[2 * i + 1]);
        dst16[i] = static_cast<uint8_t>((lo & 0x0Fu) | ((hi & 0x0Fu) << 4));
    }
}

inline void nemochonk_mxfp4_dequantize_block32_cpu(
    const uint8_t* src16,
    uint8_t scale_e8m0,
    float* dst32) {
    static constexpr float kLut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float scale = (scale_e8m0 == 0u) ? 0.0f : std::ldexp(1.0f, static_cast<int>(scale_e8m0) - 127);
    for (int i = 0; i < 16; ++i) {
        uint8_t b = src16[i];
        uint8_t lo = b & 0x0Fu;
        uint8_t hi = (b >> 4) & 0x0Fu;
        dst32[2 * i] = ((lo & 8u) ? -kLut[lo & 7u] : kLut[lo & 7u]) * scale;
        dst32[2 * i + 1] = ((hi & 8u) ? -kLut[hi & 7u] : kLut[hi & 7u]) * scale;
    }
}

inline uint8_t nemochonk_f32_to_e2m1_nibble(float v) {
    uint8_t sign = (v < 0.0f) ? 8u : 0u;
    float a = std::fabs(v);
    uint8_t mag = 0u;
    if (a >= 5.0f) mag = 7u;
    else if (a >= 3.5f) mag = 6u;
    else if (a >= 2.5f) mag = 5u;
    else if (a >= 1.75f) mag = 4u;
    else if (a >= 1.25f) mag = 3u;
    else if (a >= 0.75f) mag = 2u;
    else if (a >= 0.25f) mag = 1u;
    return (uint8_t)(sign | mag);
}

inline void nemochonk_quantize_bf16_to_nvfp4_block16(
    const uint16_t* bf16_in,
    uint8_t* packed_out,
    uint8_t* scale_e4m3_out,
    int rows,
    int cols) {
    if (!bf16_in || !packed_out || !scale_e4m3_out || rows <= 0 || cols <= 0 || (cols % 16) != 0) return;
    const int n_blk = cols / 16;
    const int half_c = cols / 2;
    for (int r = 0; r < rows; ++r) {
        const uint16_t* src = bf16_in + (size_t)r * (size_t)cols;
        uint8_t* dst = packed_out + (size_t)r * (size_t)half_c;
        uint8_t* sc_row = scale_e4m3_out + (size_t)r * (size_t)n_blk;
        for (int b = 0; b < n_blk; ++b) {
            float vals[16];
            float amax = 0.0f;
            for (int j = 0; j < 16; ++j) {
                uint32_t u = (uint32_t)src[b * 16 + j] << 16;
                float f = 0.0f;
                std::memcpy(&f, &u, sizeof(f));
                vals[j] = f;
                float af = std::fabs(f);
                if (af > amax) amax = af;
            }
            uint8_t sb = nemochonk_f32_to_fp8_e4m3(amax / 6.0f);
            sc_row[b] = sb;
            float sc_q = nemochonk_fp8_e4m3_to_f32(sb);
            float inv_sc = (sc_q > 0.0f) ? (1.0f / sc_q) : 0.0f;
            for (int j = 0; j < 16; j += 2) {
                uint8_t lo = nemochonk_f32_to_e2m1_nibble(vals[j] * inv_sc);
                uint8_t hi = nemochonk_f32_to_e2m1_nibble(vals[j + 1] * inv_sc);
                dst[b * 8 + (j >> 1)] = (uint8_t)(lo | (hi << 4));
            }
        }
    }
}

inline void nemochonk_quantize_bf16_to_mxfp4_block32(
    const uint16_t* bf16_in,
    uint8_t* packed_out,
    uint8_t* scale_e8m0_out,
    int rows,
    int cols) {
    if (!bf16_in || !packed_out || !scale_e8m0_out || rows <= 0 || cols <= 0 || (cols % 32) != 0) return;
    const int n_blk = cols / 32;
    const int half_c = cols / 2;
    for (int r = 0; r < rows; ++r) {
        const uint16_t* src = bf16_in + (size_t)r * (size_t)cols;
        uint8_t* dst = packed_out + (size_t)r * (size_t)half_c;
        uint8_t* sc_row = scale_e8m0_out + (size_t)r * (size_t)n_blk;
        for (int b = 0; b < n_blk; ++b) {
            float vals[32];
            float amax = 0.0f;
            for (int j = 0; j < 32; ++j) {
                uint32_t u = (uint32_t)src[b * 32 + j] << 16;
                float f = 0.0f;
                std::memcpy(&f, &u, sizeof(f));
                vals[j] = f;
                float af = std::fabs(f);
                if (af > amax) amax = af;
            }
            uint8_t e8 = 0u;
            float inv_sc = 0.0f;
            if (amax > 0.0f) {
                int exp_ceil = (int)std::ceil(std::log2(amax / 6.0f));
                exp_ceil = std::clamp(exp_ceil, -127, 127);
                e8 = (uint8_t)(exp_ceil + 127);
                float sc = std::ldexp(1.0f, exp_ceil);
                inv_sc = 1.0f / sc;
            }
            sc_row[b] = e8;
            for (int j = 0; j < 32; j += 2) {
                uint8_t lo = nemochonk_f32_to_e2m1_nibble(vals[j] * inv_sc);
                uint8_t hi = nemochonk_f32_to_e2m1_nibble(vals[j + 1] * inv_sc);
                dst[b * 16 + (j >> 1)] = (uint8_t)(lo | (hi << 4));
            }
        }
    }
}

inline void nemochonk_dequant_mxfp8_to_bf16(
    const uint8_t* fp8_in,
    const uint8_t* scale_u8,
    const float* scale_f32,
    uint16_t* bf16_out,
    int rows,
    int cols) {
    if (!fp8_in || (!scale_u8 && !scale_f32) || !bf16_out || rows <= 0 || cols <= 0 || (cols % 32) != 0) return;
    const int n_blk = cols / 32;
    for (int r = 0; r < rows; ++r) {
        const uint8_t* src = fp8_in + (size_t)r * (size_t)cols;
        uint16_t* dst = bf16_out + (size_t)r * (size_t)cols;
        for (int b = 0; b < n_blk; ++b) {
            float sc = scale_f32
                ? scale_f32[(size_t)r * (size_t)n_blk + (size_t)b]
                : std::ldexp(1.0f, (int)scale_u8[(size_t)r * (size_t)n_blk + (size_t)b] - 127);
            for (int j = 0; j < 32; ++j) {
                float f = nemochonk_fp8_e4m3_to_f32(src[b * 32 + j]) * sc;
                uint32_t u = 0;
                std::memcpy(&u, &f, sizeof(u));
                u += 0x7FFFu + ((u >> 16) & 1u);
                dst[b * 32 + j] = (uint16_t)(u >> 16);
            }
        }
    }
}

inline bool nemochonk_df2_can_gpu_select_path(
    int nd,
    int sel_rank,
    int cand_k,
    const DFlash2SelectParams* sel_params) {
    if (nd <= 0 || nd > 16) return false;
    if (sel_rank < 0 || sel_rank > 512) return false;
    if (cand_k <= 0 || cand_k > 64) return false;
    if (sel_params && sel_params->use_keyed_coupling != 0) return false;
    return true;
}

struct NemoChonkDf2PendingRollbacks {
    std::vector<int> lens;

    void reset(int n_slots) {
        lens.assign((size_t)std::max(0, n_slots), 0);
    }

    void defer(int slot_id, int accepted_len, int ck_w) {
        if (slot_id < 0 || slot_id >= (int)lens.size()) return;
        if (ck_w <= 0 || accepted_len <= 0 || accepted_len > ck_w) return;
        lens[(size_t)slot_id] = accepted_len;
    }

    int take(int slot_id) {
        if (slot_id < 0 || slot_id >= (int)lens.size()) return 0;
        int v = lens[(size_t)slot_id];
        lens[(size_t)slot_id] = 0;
        return v;
    }

    void clear_slot(int slot_id) {
        if (slot_id < 0 || slot_id >= (int)lens.size()) return;
        lens[(size_t)slot_id] = 0;
    }

    bool any() const {
        for (int v : lens) {
            if (v > 0) return true;
        }
        return false;
    }

    int size() const {
        return (int)lens.size();
    }
};

struct NemoChonkKeyResolver {
    bool is_hf = false;
    std::string hf_root;

    template <typename HasFn>
    static NemoChonkKeyResolver detect(HasFn&& has) {
        NemoChonkKeyResolver r;
        if (has("model.language_model.layers.0.attention_norm.weight")) {
            r.is_hf = true;
            r.hf_root = "model.language_model";
        } else if (has("model.layers.0.attention_norm.weight")) {
            r.is_hf = true;
            r.hf_root = "model";
        }
        return r;
    }

    template <typename HasFn>
    std::string embed_exl3_base(HasFn&& has) const {
        if (is_hf && has(hf_root + ".embed_tokens.trellis")) {
            return hf_root + ".embed_tokens";
        }
        if (has("model.language_model.embed_tokens.trellis")) {
            return "model.language_model.embed_tokens";
        }
        if (has("model.embed_tokens.trellis")) {
            return "model.embed_tokens";
        }
        return {};
    }

    template <typename HasFn>
    std::string embed_weight(HasFn&& has) const {
        if (has("tok_embeddings.weight")) return "tok_embeddings.weight";
        if (has("mm_embeddings.tok_embeddings.weight")) return "mm_embeddings.tok_embeddings.weight";
        if (is_hf && has(hf_root + ".embed_tokens.weight")) return hf_root + ".embed_tokens.weight";
        if (has("model.language_model.embed_tokens.weight")) return "model.language_model.embed_tokens.weight";
        if (has("model.embed_tokens.weight")) return "model.embed_tokens.weight";
        return is_hf ? (hf_root + ".embed_tokens.weight") : "tok_embeddings.weight";
    }

    std::string final_read_logit() const {
        return is_hf ? (hf_root + ".wide_residual_readout.read_logit") : "wide_residual_readout.read_logit";
    }

    std::string final_norm() const {
        return is_hf ? (hf_root + ".norm.weight") : "norm.weight";
    }

    template <typename HasFn>
    std::string lm_head_base(HasFn&& has) const {
        return (has("output.weight") || has("output.trellis")) ? "output" : "lm_head";
    }

    std::string hf_layer_prefix(size_t block_idx) const {
        return hf_root + ".layers." + std::to_string(block_idx);
    }

    std::string attn_prefix(size_t block_idx, int mixer_sublayer) const {
        return is_hf ? (hf_layer_prefix(block_idx) + ".mixer") : ("layers." + std::to_string(mixer_sublayer) + ".attention");
    }

    std::string wq(const std::string& ap) const { return is_hf ? (ap + ".q_proj") : (ap + ".wq"); }
    std::string wk(const std::string& ap) const { return is_hf ? (ap + ".k_proj") : (ap + ".wk"); }
    std::string wv(const std::string& ap) const { return is_hf ? (ap + ".v_proj") : (ap + ".wv"); }
    std::string wo(const std::string& ap) const { return is_hf ? (ap + ".o_proj") : (ap + ".wo"); }
    std::string wo_gate(const std::string& ap) const { return is_hf ? (ap + ".o_gate_proj") : (ap + ".wo_gate"); }
    std::string w_decay(const std::string& ap) const { return is_hf ? (ap + ".decay_proj") : (ap + ".w_decay"); }
    std::string w_beta(const std::string& ap) const { return is_hf ? (ap + ".beta_proj") : (ap + ".w_beta"); }
    std::string a_log(const std::string& ap) const { return is_hf ? (ap + ".A_log") : (ap + ".decay.A_log"); }
    std::string dt_bias(const std::string& ap) const { return is_hf ? (ap + ".dt_bias") : (ap + ".decay.dt_bias"); }
    std::string indexer_prefix(const std::string& ap) const { return is_hf ? (ap + ".indexer_") : (ap + ".indexer."); }

    template <typename HasFn>
    static bool mtp_is_hf(HasFn&& has) {
        return has("mtp.fc.weight") || has("mtp.fc.trellis");
    }

    template <typename HasFn>
    static bool has_mtp_weights(HasFn&& has) {
        return mtp_is_hf(has) || has("mtp_linear.weight") || has("mtp_linear.trellis");
    }
};

inline constexpr bool nemochonk_should_use_mxfp8_wmma_gfx11(int T, int N, int K) {
    return T >= 9 && N > 0 && K >= 64 && (K & 31) == 0;
}

inline constexpr bool nemochonk_should_use_batched_df2(int B, int num_draft, bool df2_loaded) {
    return df2_loaded && B > 1 && num_draft > 0;
}

}
