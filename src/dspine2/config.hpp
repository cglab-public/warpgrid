#pragma once
#include "json.hpp"
#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace ink {

enum class DSpine2Arch {
    Unknown,
    Qwen4,
    DeepSeekV4,
};

enum class DSpine2GdnMode {
    None,
    ReadOnly,
    InBlockWy,
};

enum class DSpine2TailMode {
    None,
    CausalDual,
};

enum class DSpine2HybridSwa {
    None,
    Residual,
};

struct DSpine2Config {
    DSpine2Arch arch = DSpine2Arch::Unknown;
    int version = 2;
    int num_layers = 5;
    int hidden_size = 2048;
    int intermediate_size = 6144;
    int num_heads = 16;
    int num_kv_heads = 2;
    int head_dim = 256;
    int rotary_dim = 64;
    int vocab_size = 248320;
    int draft_vocab_size = 248320;
    int block_size = 8;
    int num_proposals = 7;
    int verify_num_draft_tokens = 8;
    int mask_token_id = 248077;
    float rms_norm_eps = 1e-6f;
    float rope_theta = 10000000.0f;
    bool zero_draft_kv = true;
    bool sample_from_anchor = false;
    bool use_fp8_weights = false;

    std::vector<int> target_layer_ids = {19, 23, 27, 31, 35};
    std::vector<int> qsa_target_layers = {23, 27, 31, 35, 39};
    bool qsa_use_qo_adapter = true;
    bool use_sublayer_conv = true;
    int conv_kernel_size = 2;
    int conv_group_size = 16;

    int aux_fusion_rank = 512;
    int ctx_slot_rank = 512;
    bool use_per_layer_ctx_inject = true;
    bool aux_hidden_fusion = true;
    bool slot_embed_only = false;
    bool ctx_slot_init = true;

    bool enable_clsm_gdn = true;
    std::vector<int> gdn_layer_map = {-1, -1, 34, 34, 38};
    std::vector<DSpine2GdnMode> gdn_modes = {
        DSpine2GdnMode::None,
        DSpine2GdnMode::None,
        DSpine2GdnMode::ReadOnly,
        DSpine2GdnMode::InBlockWy,
        DSpine2GdnMode::InBlockWy,
    };
    bool gdn_use_conv_silu = true;
    std::string clsm_gate_mode = "static";
    float clsm_gate_base_init = 0.15f;

    bool enable_qsp_bridge = true;
    int qsp_core_k = 8192;
    int qsp_top_m = 16;
    std::string qsp_inject_pos = "pre_mlp";
    std::vector<int> qsp_hop_layers = {3, 4};
    int qsp_translator_rank = 384;
    int qsp_spine_dim = 512;
    int qsp_num_heads = 8;
    bool qsp_minimal_spine = true;

    DSpine2TailMode tail_mode = DSpine2TailMode::CausalDual;
    int tail_intermediate_size = 4096;
    int tail_num_heads = 16;
    bool tail_use_self_attn = false;
    bool tail_use_lm_head_emb = false;
    bool protect_slot0 = false;
    bool tail_protect_slot0 = false;

    int k_sel = 2048;
    int w_loc = 512;
    int pass1_topk_cand = 1024;

    int global_kv_layer = -1;
    std::vector<int> window_kv_layers;
    std::string multi_index;
    std::string block_attention_mode = "causal";
    DSpine2HybridSwa hybrid_swa = DSpine2HybridSwa::None;
    std::string mtp_fusion;

    static DSpine2Config qwen4_defaults() {
        DSpine2Config c;
        c.arch = DSpine2Arch::Qwen4;
        return c;
    }

    static DSpine2Config deepseek_v4_defaults() {
        DSpine2Config c;
        c.arch = DSpine2Arch::DeepSeekV4;
        c.num_layers = 3;
        c.hidden_size = 5120;
        c.intermediate_size = 5120;
        c.num_heads = 64;
        c.num_kv_heads = 1;
        c.head_dim = 512;
        c.rotary_dim = 64;
        c.vocab_size = 129280;
        c.draft_vocab_size = 129280;
        c.block_size = 8;
        c.num_proposals = 8;
        c.verify_num_draft_tokens = 9;
        c.mask_token_id = 128799;
        c.rms_norm_eps = 1e-20f;
        c.rope_theta = 10000.0f;
        c.zero_draft_kv = true;
        c.sample_from_anchor = true;
        c.target_layer_ids = {21, 37, 38, 39};
        c.qsa_target_layers.clear();
        c.qsa_use_qo_adapter = false;
        c.use_sublayer_conv = false;
        c.aux_fusion_rank = 1024;
        c.ctx_slot_rank = 512;
        c.slot_embed_only = true;
        c.ctx_slot_init = true;
        c.enable_clsm_gdn = false;
        c.gdn_layer_map.clear();
        c.gdn_modes.clear();
        c.enable_qsp_bridge = true;
        c.qsp_core_k = 8192;
        c.qsp_top_m = 16;
        c.qsp_hop_layers = {1, 2};
        c.qsp_translator_rank = 512;
        c.qsp_spine_dim = 512;
        c.qsp_num_heads = 8;
        c.tail_mode = DSpine2TailMode::CausalDual;
        c.tail_intermediate_size = 5120;
        c.tail_num_heads = 16;
        c.protect_slot0 = true;
        c.tail_protect_slot0 = true;
        c.k_sel = 768;
        c.w_loc = 128;
        c.pass1_topk_cand = 1024;
        c.global_kv_layer = 20;
        c.window_kv_layers = {37, 38, 39};
        c.multi_index = "union_l32_l36";
        c.hybrid_swa = DSpine2HybridSwa::Residual;
        c.mtp_fusion = "slot0";
        return c;
    }

    uint64_t draft_kv_bytes() const noexcept {
        return zero_draft_kv ? 0ull : static_cast<uint64_t>(num_layers) * static_cast<uint64_t>(num_kv_heads) * static_cast<uint64_t>(head_dim) * 2ull * 2ull;
    }

    int default_draft_k(int requested_k) const noexcept {
        const int max_k = std::max(1, num_proposals);
        if (requested_k <= 0) return max_k;
        return std::clamp(requested_k, 1, max_k);
    }

    bool uses_clsm_gdn_at(int layer_idx) const noexcept {
        if (!enable_clsm_gdn || layer_idx < 0 || layer_idx >= num_layers) return false;
        return gdn_target_layer_at(layer_idx) >= 0 && gdn_mode_at(layer_idx) != DSpine2GdnMode::None;
    }

    int gdn_target_layer_at(int layer_idx) const noexcept {
        if (layer_idx < 0 || static_cast<size_t>(layer_idx) >= gdn_layer_map.size()) return -1;
        return gdn_layer_map[static_cast<size_t>(layer_idx)];
    }

    DSpine2GdnMode gdn_mode_at(int layer_idx) const noexcept {
        if (layer_idx < 0 || static_cast<size_t>(layer_idx) >= gdn_modes.size()) return DSpine2GdnMode::None;
        return gdn_modes[static_cast<size_t>(layer_idx)];
    }

    bool is_qsp_hop_layer(int layer_idx) const noexcept {
        if (!enable_qsp_bridge) return false;
        for (int l : qsp_hop_layers) {
            if (l == layer_idx) return true;
        }
        return false;
    }

    int tap_slot_for_layer(int target_layer) const noexcept {
        for (size_t i = 0; i < target_layer_ids.size(); ++i) {
            if (target_layer_ids[i] == target_layer) return static_cast<int>(i);
        }
        return -1;
    }

    bool validate(std::string& err) const {
        err.clear();
        if (arch == DSpine2Arch::Unknown) {
            err = "DSpine2Config: unknown architecture";
            return false;
        }
        if (num_layers <= 0 || hidden_size <= 0 || num_heads <= 0 || num_kv_heads <= 0 || head_dim <= 0) {
            err = "DSpine2Config: invalid core model dimensions";
            return false;
        }
        if (num_heads % num_kv_heads != 0) {
            err = "DSpine2Config: num_heads must be divisible by num_kv_heads";
            return false;
        }
        if (block_size < 2 || block_size > 32) {
            err = "DSpine2Config: block_size out of range [2, 32]";
            return false;
        }
        if (num_proposals < 1 || num_proposals > block_size) {
            err = "DSpine2Config: num_proposals out of range";
            return false;
        }
        if (vocab_size <= 0 || draft_vocab_size <= 0 || draft_vocab_size > vocab_size) {
            err = "DSpine2Config: invalid vocab dimensions";
            return false;
        }
        if (enable_clsm_gdn && !gdn_modes.empty() && !gdn_layer_map.empty() &&
            gdn_modes.size() != gdn_layer_map.size()) {
            err = "DSpine2Config: gdn_modes and gdn_layer_map length mismatch";
            return false;
        }
        for (int hl : qsp_hop_layers) {
            if (hl < 0 || hl >= num_layers) {
                err = "DSpine2Config: qsp_hop_layers index out of range";
                return false;
            }
        }
        return true;
    }

    static DSpine2GdnMode parse_gdn_mode(const std::string& s) noexcept {
        if (s == "readonly") return DSpine2GdnMode::ReadOnly;
        if (s == "inblock_wy") return DSpine2GdnMode::InBlockWy;
        return DSpine2GdnMode::None;
    }

    static DSpine2TailMode parse_tail_mode(const std::string& s) noexcept {
        if (s == "causal_dual") return DSpine2TailMode::CausalDual;
        return DSpine2TailMode::None;
    }

    static DSpine2HybridSwa parse_hybrid_swa(const std::string& s) noexcept {
        if (s == "residual") return DSpine2HybridSwa::Residual;
        return DSpine2HybridSwa::None;
    }

    static bool is_dspine2_json(const json::Value& root) {
        if (!root.is_object()) return false;
        if (root.contains("dspine2_config") && root["dspine2_config"].is_object()) return true;
        if (root.contains("text_config") && root["text_config"].is_object() &&
            root["text_config"].contains("dspine2_config") &&
            root["text_config"]["dspine2_config"].is_object()) {
            return true;
        }
        if (root.contains("architectures") && root["architectures"].is_array()) {
            for (const auto& a : root["architectures"].arr) {
                const std::string name = a.as_str();
                if (name.find("DSpine2") != std::string::npos ||
                    name.find("dspine2") != std::string::npos) {
                    return true;
                }
            }
        }
        return false;
    }

    static bool is_dspine2_dir(const std::string& dir) {
        if (dir.empty()) return false;
        std::error_code ec;
        const std::string path = dir + "/config.json";
        if (!std::filesystem::is_regular_file(path, ec)) return false;
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        std::stringstream ss;
        ss << f.rdbuf();
        try {
            return is_dspine2_json(json::parse(ss.str()));
        } catch (...) {
            return false;
        }
    }

    static DSpine2Config from_json(const json::Value& root) {
        const bool has_text_cfg = root.contains("text_config") && root["text_config"].is_object();
        const json::Value& base = has_text_cfg ? root["text_config"] : root;
        const json::Value* ds_cfg = nullptr;
        if (base.contains("dspine2_config") && base["dspine2_config"].is_object()) {
            ds_cfg = &base["dspine2_config"];
        } else if (root.contains("dspine2_config") && root["dspine2_config"].is_object()) {
            ds_cfg = &root["dspine2_config"];
        }

        DSpine2Arch detected_arch = DSpine2Arch::Unknown;
        if (root.contains("architectures") && root["architectures"].is_array()) {
            for (const auto& a : root["architectures"].arr) {
                const std::string name = a.as_str();
                if (name.find("Qwen4DSpine2") != std::string::npos) {
                    detected_arch = DSpine2Arch::Qwen4;
                    break;
                }
                if (name.find("DeepseekV4DSpine2") != std::string::npos ||
                    name.find("DeepSeekV4DSpine2") != std::string::npos) {
                    detected_arch = DSpine2Arch::DeepSeekV4;
                    break;
                }
            }
        }
        if (detected_arch == DSpine2Arch::Unknown && ds_cfg != nullptr && ds_cfg->contains("arch")) {
            const std::string arch_s = (*ds_cfg)["arch"].as_str();
            if (arch_s.find("deepseek") != std::string::npos) {
                detected_arch = DSpine2Arch::DeepSeekV4;
            } else if (arch_s.find("qwen") != std::string::npos) {
                detected_arch = DSpine2Arch::Qwen4;
            }
        }
        if (detected_arch == DSpine2Arch::Unknown) {
            const std::string mt = root["model_type"].as_str();
            if (mt.find("deepseek") != std::string::npos) {
                detected_arch = DSpine2Arch::DeepSeekV4;
            } else if (ds_cfg != nullptr) {
                detected_arch = DSpine2Arch::Qwen4;
            }
        }

        DSpine2Config c = (detected_arch == DSpine2Arch::DeepSeekV4)
            ? deepseek_v4_defaults()
            : qwen4_defaults();
        c.arch = detected_arch;

        c.hidden_size = base["hidden_size"].as_int(c.hidden_size);
        c.intermediate_size = base["intermediate_size"].as_int(c.intermediate_size);
        c.vocab_size = base["vocab_size"].as_int(c.vocab_size);
        c.draft_vocab_size = base["draft_vocab_size"].as_int(c.vocab_size);
        c.num_heads = base["num_attention_heads"].as_int(c.num_heads);
        c.num_kv_heads = base["num_key_value_heads"].as_int(c.num_kv_heads);
        c.head_dim = base["head_dim"].as_int(c.head_dim);
        c.rms_norm_eps = static_cast<float>(base["rms_norm_eps"].as_double(c.rms_norm_eps));
        if (base.contains("rope_parameters") && base["rope_parameters"].is_object()) {
            c.rope_theta = static_cast<float>(base["rope_parameters"]["rope_theta"].as_double(c.rope_theta));
        } else {
            c.rope_theta = static_cast<float>(base["rope_theta"].as_double(c.rope_theta));
        }

        if (c.arch == DSpine2Arch::Qwen4) {
            c.num_layers = base["num_hidden_layers"].as_int(c.num_layers);
            const double prf = base["partial_rotary_factor"].as_double(0.25);
            c.rotary_dim = std::max(1, static_cast<int>(c.head_dim * prf));
        } else if (c.arch == DSpine2Arch::DeepSeekV4) {
            c.rotary_dim = base["qk_rope_head_dim"].as_int(c.rotary_dim);
            c.mask_token_id = base["dspark_noise_token_id"].as_int(c.mask_token_id);
        }

        if (base.contains("block_size")) c.block_size = base["block_size"].as_int(c.block_size);
        if (base.contains("num_proposals")) c.num_proposals = base["num_proposals"].as_int(c.num_proposals);

        const json::Value* df_cfg = nullptr;
        if (base.contains("dflash_config") && base["dflash_config"].is_object()) {
            df_cfg = &base["dflash_config"];
        } else if (root.contains("dflash_config") && root["dflash_config"].is_object()) {
            df_cfg = &root["dflash_config"];
        }
        if (df_cfg != nullptr) {
            c.mask_token_id = (*df_cfg)["mask_token_id"].as_int(c.mask_token_id);
            c.conv_kernel_size = (*df_cfg)["conv_kernel_size"].as_int(c.conv_kernel_size);
            c.conv_group_size = std::max(1, (*df_cfg)["conv_group_size"].as_int(c.conv_group_size));
            if (df_cfg->contains("zero_draft_kv")) {
                c.zero_draft_kv = (*df_cfg)["zero_draft_kv"].as_bool(c.zero_draft_kv);
            }
            if (df_cfg->contains("target_layer_ids") && (*df_cfg)["target_layer_ids"].is_array() &&
                !(*df_cfg)["target_layer_ids"].arr.empty()) {
                c.target_layer_ids.clear();
                for (const auto& v : (*df_cfg)["target_layer_ids"].arr) {
                    c.target_layer_ids.push_back(v.as_int());
                }
            }
        }

        if (ds_cfg != nullptr) {
            const auto& d = *ds_cfg;
            c.version = d["version"].as_int(c.version);
            c.block_size = d["block_size"].as_int(c.block_size);
            if (d.contains("num_stages")) {
                c.num_layers = d["num_stages"].as_int(c.num_layers);
            }
            if (d.contains("num_proposals")) {
                c.num_proposals = d["num_proposals"].as_int(c.num_proposals);
            } else if (d.contains("gamma")) {
                c.num_proposals = d["gamma"].as_int(c.num_proposals);
            }
            c.verify_num_draft_tokens = d["verify_num_draft_tokens"].as_int(c.num_proposals + 1);
            c.sample_from_anchor = d["sample_from_anchor"].as_bool(c.sample_from_anchor);
            c.use_fp8_weights = d["use_fp8_weights"].as_bool(c.use_fp8_weights);

            if (d.contains("target_layer_ids") && d["target_layer_ids"].is_array() &&
                !d["target_layer_ids"].arr.empty()) {
                c.target_layer_ids.clear();
                for (const auto& v : d["target_layer_ids"].arr) {
                    c.target_layer_ids.push_back(v.as_int());
                }
            }
            if (d.contains("qsa_target_layers") && d["qsa_target_layers"].is_array()) {
                c.qsa_target_layers.clear();
                for (const auto& v : d["qsa_target_layers"].arr) {
                    c.qsa_target_layers.push_back(v.as_int());
                }
            }
            c.head_dim = d["qsa_head_dim"].as_int(c.head_dim);
            c.rotary_dim = d["qsa_rotary_dim"].as_int(c.rotary_dim);
            c.num_heads = d["qsa_num_heads"].as_int(c.num_heads);
            c.num_kv_heads = d["qsa_num_kv_heads"].as_int(c.num_kv_heads);
            c.qsa_use_qo_adapter = d["qsa_use_qo_adapter"].as_bool(c.qsa_use_qo_adapter);
            c.use_sublayer_conv = d["use_sublayer_conv"].as_bool(c.use_sublayer_conv);
            c.conv_kernel_size = d["conv_kernel_size"].as_int(c.conv_kernel_size);
            c.conv_group_size = std::max(1, d["conv_group_size"].as_int(c.conv_group_size));

            c.aux_fusion_rank = d["aux_fusion_rank"].as_int(c.aux_fusion_rank);
            c.ctx_slot_rank = d["ctx_slot_rank"].as_int(c.ctx_slot_rank);
            c.use_per_layer_ctx_inject = d["use_per_layer_ctx_inject"].as_bool(c.use_per_layer_ctx_inject);
            c.aux_hidden_fusion = d["aux_hidden_fusion"].as_bool(c.aux_hidden_fusion);
            c.slot_embed_only = d["slot_embed_only"].as_bool(c.slot_embed_only);
            c.ctx_slot_init = d["ctx_slot_init"].as_bool(c.ctx_slot_init);

            c.enable_clsm_gdn = d["enable_clsm_gdn"].as_bool(c.enable_clsm_gdn);
            if (d.contains("gdn_layer_map") && d["gdn_layer_map"].is_array()) {
                c.gdn_layer_map.clear();
                for (const auto& v : d["gdn_layer_map"].arr) {
                    c.gdn_layer_map.push_back(v.is_null() ? -1 : v.as_int(-1));
                }
            }
            if (d.contains("gdn_modes") && d["gdn_modes"].is_array()) {
                c.gdn_modes.clear();
                for (const auto& v : d["gdn_modes"].arr) {
                    c.gdn_modes.push_back(parse_gdn_mode(v.as_str()));
                }
            }
            c.gdn_use_conv_silu = d["gdn_use_conv_silu"].as_bool(c.gdn_use_conv_silu);
            if (d.contains("clsm_gate_mode") && d["clsm_gate_mode"].is_string()) {
                c.clsm_gate_mode = d["clsm_gate_mode"].as_str();
            }
            c.clsm_gate_base_init = static_cast<float>(d["clsm_gate_base_init"].as_double(c.clsm_gate_base_init));

            c.enable_qsp_bridge = d["enable_qsp_bridge"].as_bool(c.enable_qsp_bridge);
            c.qsp_core_k = d["qsp_core_k"].as_int(c.qsp_core_k);
            c.qsp_top_m = d["qsp_top_m"].as_int(c.qsp_top_m);
            if (d.contains("qsp_inject_pos") && d["qsp_inject_pos"].is_string()) {
                c.qsp_inject_pos = d["qsp_inject_pos"].as_str();
            }
            if (d.contains("qsp_hop_layers") && d["qsp_hop_layers"].is_array()) {
                c.qsp_hop_layers.clear();
                for (const auto& v : d["qsp_hop_layers"].arr) {
                    c.qsp_hop_layers.push_back(v.as_int());
                }
            } else if (d.contains("qsp_hop_stages") && d["qsp_hop_stages"].is_array()) {
                c.qsp_hop_layers.clear();
                for (const auto& v : d["qsp_hop_stages"].arr) {
                    c.qsp_hop_layers.push_back(v.as_int());
                }
            }
            c.qsp_translator_rank = d["qsp_translator_rank"].as_int(c.qsp_translator_rank);
            c.qsp_spine_dim = d["qsp_spine_dim"].as_int(c.qsp_spine_dim);
            if (d.contains("qsp_num_heads")) {
                c.qsp_num_heads = d["qsp_num_heads"].as_int(c.qsp_num_heads);
            } else if (d.contains("qsp_spine_heads")) {
                c.qsp_num_heads = d["qsp_spine_heads"].as_int(c.qsp_num_heads);
            }
            c.qsp_minimal_spine = d["qsp_minimal_spine"].as_bool(c.qsp_minimal_spine);

            if (d.contains("tail_mode") && d["tail_mode"].is_string()) {
                c.tail_mode = parse_tail_mode(d["tail_mode"].as_str());
            }
            c.tail_intermediate_size = d["tail_intermediate_size"].as_int(c.tail_intermediate_size);
            c.tail_num_heads = d["tail_num_heads"].as_int(c.tail_num_heads);
            c.tail_use_self_attn = d["tail_use_self_attn"].as_bool(c.tail_use_self_attn);
            c.tail_use_lm_head_emb = d["tail_use_lm_head_emb"].as_bool(c.tail_use_lm_head_emb);
            c.protect_slot0 = d["protect_slot0"].as_bool(c.protect_slot0);
            c.tail_protect_slot0 = d["tail_protect_slot0"].as_bool(c.tail_protect_slot0);

            if (d.contains("k_sel")) c.k_sel = d["k_sel"].as_int(c.k_sel);
            else if (d.contains("sparse_topk")) c.k_sel = d["sparse_topk"].as_int(c.k_sel);
            if (d.contains("w_loc")) c.w_loc = d["w_loc"].as_int(c.w_loc);
            else if (d.contains("sliding_window")) c.w_loc = d["sliding_window"].as_int(c.w_loc);
            c.pass1_topk_cand = d["pass1_topk_cand"].as_int(c.pass1_topk_cand);

            c.global_kv_layer = d["global_kv_layer"].as_int(c.global_kv_layer);
            if (d.contains("window_kv_layers") && d["window_kv_layers"].is_array()) {
                c.window_kv_layers.clear();
                for (const auto& v : d["window_kv_layers"].arr) {
                    c.window_kv_layers.push_back(v.as_int());
                }
            }
            if (d.contains("multi_index") && d["multi_index"].is_string()) {
                c.multi_index = d["multi_index"].as_str();
            }
            if (d.contains("block_attention_mode") && d["block_attention_mode"].is_string()) {
                c.block_attention_mode = d["block_attention_mode"].as_str();
            }
            if (d.contains("hybrid_swa") && d["hybrid_swa"].is_string()) {
                c.hybrid_swa = parse_hybrid_swa(d["hybrid_swa"].as_str());
            }
            if (d.contains("mtp_fusion") && d["mtp_fusion"].is_string()) {
                c.mtp_fusion = d["mtp_fusion"].as_str();
            }
        }
        return c;
    }

    static DSpine2Config load_from_dir(const std::string& dir) {
        std::ifstream f(dir + "/config.json");
        if (!f) throw std::runtime_error("Cannot open DSpine2 config.json: " + dir);
        std::stringstream ss;
        ss << f.rdbuf();
        return from_json(json::parse(ss.str()));
    }
};

}
