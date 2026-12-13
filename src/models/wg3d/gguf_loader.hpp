#pragma once
#include "../../gguf.hpp"
#include "config.hpp"
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace wg3d {

struct TensorView {
    std::string name;
    std::vector<uint64_t> dims;  // GGML order: dims[0] is contiguous inner dim (K for Linear [K, N])
    ink::GgmlType type = ink::GgmlType::F32;
    const uint8_t* data = nullptr;
    size_t nbytes = 0;
    uint64_t numel = 0;
    bool orig_shape_restored = false;
};

class GgufModel {
    ink::GgufFile gguf_;
    std::unordered_map<std::string, TensorView> views_;
    int restored_orig_shapes_ = 0;

    static uint64_t calc_numel(const std::vector<uint64_t>& dims) {
        if (dims.empty()) return 0;
        uint64_t n = 1;
        for (uint64_t d : dims) n *= d;
        return n;
    }

    void build_views_and_restore_orig_shapes() {
        views_.clear();
        restored_orig_shapes_ = 0;

        for (const auto& [name, ti] : gguf_.all_tensors()) {
            TensorView tv;
            tv.name = name;
            tv.dims = ti.dims;
            tv.type = ti.type;
            tv.data = gguf_.tensor_data(name);
            tv.nbytes = ti.nbytes;
            tv.numel = calc_numel(ti.dims);
            views_.emplace(name, std::move(tv));
        }

        // Restore PyTorch shapes recorded by ComfyUI-GGUF (`*.orig_shape.<tensor_name>`).
        // Only apply to non-quantized tensors (block_size == 1) with matching total numel,
        // reversing from PyTorch [outer..inner] order into GGML [inner..outer] order.
        static constexpr const char* kMark = ".orig_shape.";
        const size_t mark_len = std::strlen(kMark);
        for (const auto& [k, v] : gguf_.all_kvs()) {
            size_t pos = k.find(kMark);
            if (pos == std::string::npos) continue;
            if (v.type != ink::GgufValType::ARRAY) continue;

            std::string tname = k.substr(pos + mark_len);
            auto it = views_.find(tname);
            if (it == views_.end()) continue;
            TensorView& tv = it->second;
            if (ink::ggml_block_size(tv.type) != 1) continue;

            std::vector<uint64_t> torch_shape;
            if (!v.i64_arr.empty()) {
                for (int64_t x : v.i64_arr) {
                    if (x <= 0) { torch_shape.clear(); break; }
                    torch_shape.push_back((uint64_t)x);
                }
            } else if (!v.u64_arr.empty()) {
                for (uint64_t x : v.u64_arr) {
                    if (x == 0) { torch_shape.clear(); break; }
                    torch_shape.push_back(x);
                }
            }
            if (torch_shape.empty()) continue;

            uint64_t orig_numel = calc_numel(torch_shape);
            if (orig_numel != tv.numel) continue;

            std::vector<uint64_t> ggml_dims(torch_shape.rbegin(), torch_shape.rend());
            tv.dims = std::move(ggml_dims);
            tv.orig_shape_restored = true;
            ++restored_orig_shapes_;
        }
    }

public:
    GgufModel() = default;

    void open(const std::string& path, bool random_access = false) {
        gguf_.open(path, random_access);
        build_views_and_restore_orig_shapes();
    }

    void close() {
        views_.clear();
        gguf_.close();
        restored_orig_shapes_ = 0;
    }

    int restored_orig_shapes() const { return restored_orig_shapes_; }
    size_t num_tensors() const { return views_.size(); }

    std::string get_str(const std::string& key, const std::string& def = "") const {
        return gguf_.get_str(key, def);
    }

    bool has_tensor(const std::string& name) const {
        return views_.count(name) > 0;
    }

    const TensorView& tensor(const std::string& name) const {
        auto it = views_.find(name);
        if (it == views_.end()) {
            throw std::runtime_error("wg3d: missing tensor in GGUF: " + name);
        }
        return it->second;
    }

    const TensorView* try_tensor(const std::string& name) const {
        auto it = views_.find(name);
        return (it != views_.end()) ? &it->second : nullptr;
    }

    // Dequantize / cast any supported tensor to contiguous FP32 on host.
    void load_tensor_f32(const std::string& name, std::vector<float>& out) const {
        const TensorView& tv = tensor(name);
        out.resize((size_t)tv.numel);
        switch (tv.type) {
            case ink::GgmlType::F32:
                std::memcpy(out.data(), tv.data, (size_t)tv.numel * sizeof(float));
                break;
            case ink::GgmlType::F16: {
                const uint16_t* src = reinterpret_cast<const uint16_t*>(tv.data);
                for (uint64_t i = 0; i < tv.numel; ++i) out[(size_t)i] = f16_bits_to_f32(src[i]);
                break;
            }
            case ink::GgmlType::BF16: {
                const uint16_t* src = reinterpret_cast<const uint16_t*>(tv.data);
                for (uint64_t i = 0; i < tv.numel; ++i) out[(size_t)i] = bf16_bits_to_f32(src[i]);
                break;
            }
            case ink::GgmlType::Q4_0:
                dequant_q4_0_to_f32(tv.data, out.data(), (size_t)tv.numel);
                break;
            case ink::GgmlType::Q8_0:
                dequant_q8_0_to_f32(tv.data, out.data(), (size_t)tv.numel);
                break;
            default:
                throw std::runtime_error("wg3d: unsupported dtype for load_tensor_f32: " + name);
        }
    }

    // Auto-detect TRELLIS.2 or Pixal3D DiT configuration directly from tensor schemas.
    DiTConfig infer_dit_config() const {
        DiTConfig cfg;
        cfg.arch = get_str("general.architecture", "");
        cfg.name = get_str("general.name", "");

        const TensorView& in_w = tensor("input_layer.weight");
        const TensorView& out_w = tensor("out_layer.weight");
        if (in_w.dims.size() < 2 || out_w.dims.size() < 2) {
            throw std::runtime_error("wg3d: input_layer/out_layer weights must be 2D");
        }
        cfg.in_ch = (int)in_w.dims[0];
        cfg.d_model = (int)in_w.dims[1];
        cfg.out_ch = (int)out_w.dims[1];
        if ((int)out_w.dims[0] != cfg.d_model) {
            throw std::runtime_error("wg3d: out_layer.weight dim0 mismatch with d_model");
        }

        cfg.proj_mode = has_tensor("blocks.0.cross_attn.proj_linear.weight");
        const std::string ca_pre = cfg.proj_mode
            ? "blocks.0.cross_attn.cross_attn_block"
            : "blocks.0.cross_attn";

        const TensorView& kv_w = tensor(ca_pre + ".to_kv.weight");
        cfg.d_cond = (int)kv_w.dims[0];

        const TensorView& mlp0_w = tensor("blocks.0.mlp.mlp.0.weight");
        cfg.d_mlp = (int)mlp0_w.dims[1];

        const TensorView& qg = tensor("blocks.0.self_attn.q_rms_norm.gamma");
        if (qg.dims.size() >= 2) {
            cfg.head_dim = (int)qg.dims[0];
            cfg.n_heads = (int)qg.dims[1];
        } else {
            cfg.head_dim = 128;
            cfg.n_heads = cfg.d_model / cfg.head_dim;
        }
        if (cfg.head_dim * cfg.n_heads != cfg.d_model) {
            throw std::runtime_error("wg3d: head_dim * n_heads != d_model");
        }

        if (cfg.proj_mode) {
            const TensorView& pw = tensor("blocks.0.cross_attn.proj_linear.weight");
            cfg.proj_ch = (int)pw.dims[0];
        } else {
            cfg.proj_ch = 0;
        }

        int nb = 0;
        while (has_tensor("blocks." + std::to_string(nb) + ".modulation")) {
            ++nb;
        }
        if (nb <= 0) {
            throw std::runtime_error("wg3d: no blocks.{i}.modulation tensors found");
        }
        cfg.n_blocks = nb;

        // Parse resolution hint from trellis.config_json if present
        std::string cj = get_str("trellis.config_json", "");
        if (!cj.empty()) {
            size_t rp = cj.find("\"resolution\"");
            if (rp != std::string::npos) {
                size_t col = cj.find(':', rp);
                if (col != std::string::npos) {
                    int r = std::atoi(cj.c_str() + col + 1);
                    if (r > 0) cfg.resolution = r;
                }
            }
        } else if (cfg.in_ch == 8) {
            cfg.resolution = 16;
        } else {
            cfg.resolution = 64;
        }

        return cfg;
    }
};

}  // namespace wg3d
