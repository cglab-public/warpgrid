#pragma once
#include "json.hpp"
#include "model_config_loader.hpp"
#include "runtime_profile.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace ink {

enum class Dory2LayerType : uint8_t {
    LinearAttention,
    FullAttention,
    Mlp,
};

enum class Dory2KvCacheMode : uint8_t {
    PerLoop,
    LastLoop,
};

enum class Dory2WeightFormat : uint8_t {
    Bf16,
    MxFp8,
    NvFp4,
};

struct Dory2Config {
    int vocab_size = 131072;
    int unpadded_vocab_size = 131072;
    int hidden_size = 3072;
    int num_hidden_layers = 52;
    int n_input_layers = 14;
    int n_recurrent_layers = 24;
    int n_output_layers = 14;
    int n_recurrent_loops = 4;
    Dory2KvCacheMode kv_cache_mode = Dory2KvCacheMode::PerLoop;

    int num_attention_heads = 24;
    int num_key_value_heads = 8;
    int head_dim = 128;
    int intermediate_size = 12288;
    std::string hidden_act = "relu2";

    int linear_num_value_heads = 96;
    int linear_value_head_dim = 32;
    int linear_num_key_heads = 8;
    int linear_key_head_dim = 64;
    int linear_conv_kernel_dim = 4;
    int linear_num_householder = 3;

    int loop_conditioning_hidden_size = 256;
    int loop_conditioning_max_loops = 4;
    int loop_adapter_rank = 256;
    bool loop_input_mixing = true;

    float rms_norm_eps = 1e-5f;
    int max_position_embeddings = 262144;
    bool tie_word_embeddings = false;
    int bos_token_id = 1;
    int eos_token_id = 11;
    std::vector<int> eos_token_ids = {2, 11};
    int pad_token_id = 11;
    int sliding_window_size = 0;
    int rel_extent = 0;
    float final_logit_softcapping = 0.0f;

    std::vector<Dory2LayerType> layer_types;
    bool has_per_tensor_quantization = false;
    std::string quantization_allocation_file;
    std::unordered_map<std::string, Dory2WeightFormat> weight_formats;

    int key_dim() const noexcept { return linear_num_key_heads * linear_key_head_dim; }
    int value_dim() const noexcept { return linear_num_value_heads * linear_value_head_dim; }
    int conv_dim() const noexcept {
        return linear_num_householder * value_dim() + (linear_num_householder + 1) * key_dim();
    }
    int gated_norm_group_size() const noexcept {
        return value_dim() / std::max(1, linear_num_key_heads);
    }
    bool is_recurrent_layer(int layer_idx) const noexcept {
        return layer_idx >= n_input_layers && layer_idx < n_input_layers + n_recurrent_layers;
    }
    bool is_conditioned_layer(int layer_idx) const noexcept {
        return layer_idx >= n_input_layers;
    }
    bool is_loop_shared_kv_layer(int layer_idx) const noexcept {
        return kv_cache_mode == Dory2KvCacheMode::LastLoop &&
               is_recurrent_layer(layer_idx) &&
               layer_idx >= 0 && layer_idx < static_cast<int>(layer_types.size()) &&
               layer_types[static_cast<size_t>(layer_idx)] == Dory2LayerType::FullAttention;
    }

    int num_full_attn_caches() const noexcept {
        int count = 0;
        for (int i = 0; i < num_hidden_layers; ++i) {
            if (layer_types[static_cast<size_t>(i)] != Dory2LayerType::FullAttention) continue;
            if (is_recurrent_layer(i) && kv_cache_mode == Dory2KvCacheMode::PerLoop) {
                count += n_recurrent_loops;
            } else {
                count += 1;
            }
        }
        return count;
    }

    int num_linear_attn_caches() const noexcept {
        int count = 0;
        for (int i = 0; i < num_hidden_layers; ++i) {
            if (layer_types[static_cast<size_t>(i)] != Dory2LayerType::LinearAttention) continue;
            count += is_recurrent_layer(i) ? n_recurrent_loops : 1;
        }
        return count;
    }

    int attn_cache_index(int layer_idx, int loop_idx) const {
        if (layer_idx < 0 || layer_idx >= num_hidden_layers ||
            layer_types[static_cast<size_t>(layer_idx)] != Dory2LayerType::FullAttention) {
            return -1;
        }
        int base = 0;
        for (int i = 0; i < layer_idx; ++i) {
            if (layer_types[static_cast<size_t>(i)] != Dory2LayerType::FullAttention) continue;
            if (is_recurrent_layer(i) && kv_cache_mode == Dory2KvCacheMode::PerLoop) {
                base += n_recurrent_loops;
            } else {
                base += 1;
            }
        }
        if (is_recurrent_layer(layer_idx) && kv_cache_mode == Dory2KvCacheMode::PerLoop) {
            return base + std::clamp(loop_idx, 0, n_recurrent_loops - 1);
        }
        return base;
    }

    int linear_cache_index(int layer_idx, int loop_idx) const {
        if (layer_idx < 0 || layer_idx >= num_hidden_layers ||
            layer_types[static_cast<size_t>(layer_idx)] != Dory2LayerType::LinearAttention) {
            return -1;
        }
        int base = 0;
        for (int i = 0; i < layer_idx; ++i) {
            if (layer_types[static_cast<size_t>(i)] != Dory2LayerType::LinearAttention) continue;
            base += is_recurrent_layer(i) ? n_recurrent_loops : 1;
        }
        if (is_recurrent_layer(layer_idx)) {
            return base + std::clamp(loop_idx, 0, n_recurrent_loops - 1);
        }
        return base;
    }

    size_t kv_cache_bytes_per_token(size_t kv_bytes_per_elem = 2) const noexcept {
        return static_cast<size_t>(num_full_attn_caches()) * 2u *
               static_cast<size_t>(num_key_value_heads) *
               static_cast<size_t>(head_dim) * kv_bytes_per_elem;
    }

    void fill_runtime_profile(RuntimeProfile& p,
                              size_t kv_bytes_total,
                              double load_seconds,
                              const std::string& gpu_name,
                              double vram_total_mib,
                              bool unified_memory,
                              int prefix_snapshots,
                              bool kv_fp8 = false) const {
        const char* mode_tag = (kv_cache_mode == Dory2KvCacheMode::LastLoop) ? "last_loop" : "per_loop";
        const double bf16_bpt = static_cast<double>(kv_cache_bytes_per_token(2));
        const double actual_bpt = kv_fp8
            ? (static_cast<double>(num_full_attn_caches()) * 2.0 *
               static_cast<double>(num_key_value_heads) *
               (static_cast<double>(head_dim) + static_cast<double>(sizeof(float))))
            : bf16_bpt;
        p.kv_format = std::string(kv_fp8 ? "FP8 (" : "BF16 (") + mode_tag + ")";
        p.kv_bytes_per_token = actual_bpt;
        p.kv_compression_ratio = (actual_bpt > 0.0) ? (bf16_bpt / actual_bpt) : 1.0;
        p.kv_total_mib = static_cast<double>(kv_bytes_total) / (1024.0 * 1024.0);
        p.weight_format = has_per_tensor_quantization ? "NVFP4+MXFP8" : "BF16";
        p.model_load_s = load_seconds;
        p.gpu_name = gpu_name;
        p.vram_total_mib = vram_total_mib;
        p.unified_memory = unified_memory;
        p.prefix_snapshots = prefix_snapshots;
    }

    Dory2WeightFormat weight_format_for(const std::string& tensor_name) const {
        auto it = weight_formats.find(tensor_name);
        if (it != weight_formats.end()) return it->second;
        return Dory2WeightFormat::Bf16;
    }

    void validate() const {
        if (n_input_layers < 0 || n_recurrent_layers <= 0 || n_output_layers < 0) {
            throw std::invalid_argument("Dory2 layer partition counts are invalid");
        }
        if (n_input_layers + n_recurrent_layers + n_output_layers != num_hidden_layers) {
            throw std::invalid_argument("Dory2 layer partitions must sum to num_hidden_layers");
        }
        if (static_cast<int>(layer_types.size()) != num_hidden_layers) {
            throw std::invalid_argument("Dory2 layer_types length must equal num_hidden_layers");
        }
        if (n_recurrent_loops <= 0 || loop_conditioning_max_loops <= 0) {
            throw std::invalid_argument("Dory2 n_recurrent_loops and loop_conditioning_max_loops must be positive");
        }
        if (hidden_size <= 0 || intermediate_size <= 0 || vocab_size <= 0 ||
            num_attention_heads <= 0 || num_key_value_heads <= 0 || head_dim <= 0 ||
            linear_num_value_heads <= 0 || linear_value_head_dim <= 0 ||
            linear_num_key_heads <= 0 || linear_key_head_dim <= 0 ||
            linear_num_householder <= 0) {
            throw std::invalid_argument("Dory2 dimensions must be positive");
        }
        if (num_attention_heads % num_key_value_heads != 0) {
            throw std::invalid_argument("num_attention_heads must be divisible by num_key_value_heads");
        }
        if (linear_num_value_heads % linear_num_key_heads != 0) {
            throw std::invalid_argument("linear_num_value_heads must be divisible by linear_num_key_heads");
        }
        if (linear_conv_kernel_dim < 2 || linear_conv_kernel_dim > 4) {
            throw std::invalid_argument("linear_conv_kernel_dim must be 2, 3, or 4");
        }
        if (loop_conditioning_hidden_size <= 0 || (loop_conditioning_hidden_size % 2) != 0 ||
            loop_adapter_rank < 0) {
            throw std::invalid_argument("loop_conditioning_hidden_size must be positive even and loop_adapter_rank >= 0");
        }
        if (hidden_act != "relu2" || !(rms_norm_eps > 0.0f) || !std::isfinite(rms_norm_eps)) {
            throw std::invalid_argument("Dory2 requires relu2 activation and positive finite rms_norm_eps");
        }
    }

    static Dory2Config parse_config_json(const std::string& json_text) {
        json::Value root = json::parse(json_text);
        if (!root.is_object()) {
            throw std::invalid_argument("Dory2 config.json must be a JSON object");
        }
        Dory2Config c;
        c.vocab_size = root["vocab_size"].as_int(c.vocab_size);
        c.unpadded_vocab_size = c.vocab_size;
        c.hidden_size = root["hidden_size"].as_int(c.hidden_size);
        c.num_hidden_layers = root["num_hidden_layers"].as_int(c.num_hidden_layers);
        c.n_input_layers = root["n_input_layers"].as_int(c.n_input_layers);
        c.n_recurrent_layers = root["n_recurrent_layers"].as_int(c.n_recurrent_layers);
        c.n_output_layers = root["n_output_layers"].as_int(c.n_output_layers);
        c.n_recurrent_loops = root["n_recurrent_loops"].as_int(c.n_recurrent_loops);
        c.num_attention_heads = root["num_attention_heads"].as_int(c.num_attention_heads);
        c.num_key_value_heads = root["num_key_value_heads"].as_int(c.num_key_value_heads);
        c.head_dim = root["head_dim"].as_int(c.head_dim);
        c.intermediate_size = root["intermediate_size"].as_int(c.intermediate_size);
        if (root.contains("hidden_act") && root["hidden_act"].is_string()) {
            c.hidden_act = root["hidden_act"].as_str();
        }
        c.linear_num_value_heads = root["linear_num_value_heads"].as_int(c.linear_num_value_heads);
        c.linear_value_head_dim = root["linear_value_head_dim"].as_int(c.linear_value_head_dim);
        c.linear_num_key_heads = root["linear_num_key_heads"].as_int(c.linear_num_key_heads);
        c.linear_key_head_dim = root["linear_key_head_dim"].as_int(c.linear_key_head_dim);
        c.linear_conv_kernel_dim = root["linear_conv_kernel_dim"].as_int(c.linear_conv_kernel_dim);
        c.linear_num_householder = root["linear_num_householder"].as_int(c.linear_num_householder);
        c.loop_conditioning_hidden_size = root["loop_conditioning_hidden_size"].as_int(c.loop_conditioning_hidden_size);
        c.loop_conditioning_max_loops = root["loop_conditioning_max_loops"].as_int(c.loop_conditioning_max_loops);
        c.loop_adapter_rank = root["loop_adapter_rank"].as_int(c.loop_adapter_rank);
        c.loop_input_mixing = root["loop_input_mixing"].as_bool(c.loop_input_mixing);
        c.rms_norm_eps = static_cast<float>(root["rms_norm_eps"].as_double(c.rms_norm_eps));
        c.max_position_embeddings = root["max_position_embeddings"].as_int(c.max_position_embeddings);
        c.tie_word_embeddings = root["tie_word_embeddings"].as_bool(c.tie_word_embeddings);
        c.bos_token_id = root["bos_token_id"].as_int(c.bos_token_id);
        c.pad_token_id = root["pad_token_id"].as_int(c.pad_token_id);
        if (root.contains("eos_token_id")) {
            if (root["eos_token_id"].is_array()) {
                c.eos_token_ids.clear();
                for (const auto& v : root["eos_token_id"].arr) {
                    c.eos_token_ids.push_back(v.as_int(11));
                }
                if (!c.eos_token_ids.empty()) c.eos_token_id = c.eos_token_ids[0];
            } else {
                c.eos_token_id = root["eos_token_id"].as_int(c.eos_token_id);
                c.eos_token_ids = {c.eos_token_id};
            }
        }
        if (root.contains("recurrent_kv_cache_mode") && root["recurrent_kv_cache_mode"].is_string()) {
            const std::string mode = root["recurrent_kv_cache_mode"].as_str();
            if (mode == "per_loop") c.kv_cache_mode = Dory2KvCacheMode::PerLoop;
            else if (mode == "last_loop") c.kv_cache_mode = Dory2KvCacheMode::LastLoop;
            else throw std::invalid_argument("Unsupported Dory2 recurrent_kv_cache_mode: " + mode);
        }
        if (root.contains("layer_types") && root["layer_types"].is_array()) {
            c.layer_types.clear();
            c.layer_types.reserve(root["layer_types"].arr.size());
            for (const auto& item : root["layer_types"].arr) {
                const std::string s = item.as_str();
                if (s == "linear_attention") c.layer_types.push_back(Dory2LayerType::LinearAttention);
                else if (s == "full_attention") c.layer_types.push_back(Dory2LayerType::FullAttention);
                else if (s == "mlp") c.layer_types.push_back(Dory2LayerType::Mlp);
                else throw std::invalid_argument("Unsupported Dory2 layer_type: " + s);
            }
        }
        if (root.contains("per_tensor_quantization") && root["per_tensor_quantization"].is_object()) {
            const auto& ptq = root["per_tensor_quantization"];
            const int ver = ptq["version"].as_int(0);
            const std::string alloc = ptq["allocation"].as_str();
            if (ver != 1 || alloc.empty()) {
                throw std::invalid_argument("Dory2 per_tensor_quantization requires version 1 and allocation filename");
            }
            c.has_per_tensor_quantization = true;
            c.quantization_allocation_file = alloc;
        }
        c.validate();
        return c;
    }

    static bool is_dory2_model_dir(const std::string& model_dir) {
        namespace fs = std::filesystem;
        std::error_code ec;
        fs::path cfg_path = fs::path(model_dir) / "config.json";
        if (!fs::is_regular_file(cfg_path, ec) || ec) return false;
        std::ifstream f(cfg_path, std::ios::binary);
        if (!f) return false;
        std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        try {
            json::Value root = json::parse(text);
            if (!root.is_object()) return false;
            if (root.contains("model_type") && root["model_type"].is_string() &&
                root["model_type"].as_str() == "dory2") {
                return true;
            }
            if (root.contains("architectures") && root["architectures"].is_array()) {
                for (const auto& a : root["architectures"].arr) {
                    if (a.is_string() && a.as_str() == "Dory2ForCausalLM") return true;
                }
            }
        } catch (...) {
            return false;
        }
        return false;
    }

    static Dory2Config load_from_dir(const std::string& model_dir) {
        namespace fs = std::filesystem;
        std::ifstream f(fs::path(model_dir) / "config.json", std::ios::binary);
        if (!f) throw std::runtime_error("Cannot open Dory2 config.json in " + model_dir);
        std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        Dory2Config cfg = parse_config_json(text);

        std::ifstream gf(fs::path(model_dir) / "generation_config.json", std::ios::binary);
        if (gf) {
            std::string gtext((std::istreambuf_iterator<char>(gf)), std::istreambuf_iterator<char>());
            try {
                json::Value gr = json::parse(gtext);
                if (gr.is_object() && gr.contains("eos_token_id")) {
                    if (gr["eos_token_id"].is_array()) {
                        cfg.eos_token_ids.clear();
                        for (const auto& v : gr["eos_token_id"].arr) {
                            cfg.eos_token_ids.push_back(v.as_int(cfg.eos_token_id));
                        }
                    } else {
                        cfg.eos_token_id = gr["eos_token_id"].as_int(cfg.eos_token_id);
                    }
                }
            } catch (...) {
            }
        }

        if (cfg.has_per_tensor_quantization && !cfg.quantization_allocation_file.empty()) {
            std::ifstream af(fs::path(model_dir) / cfg.quantization_allocation_file, std::ios::binary);
            if (!af) {
                throw std::runtime_error("Missing Dory2 quantization allocation file: " + cfg.quantization_allocation_file);
            }
            std::string atext((std::istreambuf_iterator<char>(af)), std::istreambuf_iterator<char>());
            json::Value ar = json::parse(atext);
            if (!ar.is_object() || !ar.contains("formats") || !ar["formats"].is_object()) {
                throw std::runtime_error("Invalid Dory2 quantization allocation JSON");
            }
            for (const auto& kv : ar["formats"].obj) {
                const std::string fmt = kv.second.as_str();
                if (fmt == "BF16") cfg.weight_formats[kv.first] = Dory2WeightFormat::Bf16;
                else if (fmt == "MXFP8") cfg.weight_formats[kv.first] = Dory2WeightFormat::MxFp8;
                else if (fmt == "NVFP4") cfg.weight_formats[kv.first] = Dory2WeightFormat::NvFp4;
                else throw std::runtime_error("Unsupported Dory2 quantization format '" + fmt + "' for " + kv.first);
            }
        }
        return cfg;
    }
};

}
