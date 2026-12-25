#pragma once
#include "fitq2_loader.hpp"
#include "models/hy4_flash/config.hpp"
#include "models/hy4_flash/dfly_config.hpp"
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

namespace hy4_fitq2_test {

/** Returns the Hy4.1-flash text config with the published Engram hash head sizes. */
inline ink::Hy4FlashConfig checkpoint_config() {
    ink::Hy4FlashConfig cfg;
    cfg.quant_method = ink::Hy4FlashQuantMethod::Fitq2;
    cfg.engram_layer_head_vocab_sizes[2] = {
        {10312007, 10312021, 10312039, 10312069, 10312091, 10312121, 10312123, 10312147},
        {10312177, 10312187, 10312207, 10312213, 10312229, 10312241, 10312249, 10312259}};
    cfg.engram_layer_head_vocab_sizes[12] = {
        {10312277, 10312283, 10312301, 10312343, 10312373, 10312397, 10312409, 10312453},
        {10312457, 10312483, 10312507, 10312513, 10312531, 10312543, 10312567, 10312571}};
    cfg.engram_layer_head_vocab_sizes[22] = {
        {10312613, 10312619, 10312633, 10312657, 10312681, 10312699, 10312723, 10312747},
        {10312759, 10312789, 10312811, 10312823, 10312867, 10312873, 10312889, 10312903}};
    cfg.engram_layer_head_vocab_sizes[32] = {
        {10312909, 10312919, 10312927, 10312957, 10312979, 10313011, 10313021, 10313057},
        {10313063, 10313117, 10313123, 10313129, 10313161, 10313179, 10313189, 10313201}};
    return cfg;
}

/** Returns the DFly2.1 config of the published checkpoint. */
inline ink::Hy4FlashDFlyConfig checkpoint_dfly_config() {
    ink::Hy4FlashDFlyConfig d;
    d.num_hidden_layers = 5;
    d.enable_logit_correction = true;
    d.enable_confidence_head = true;
    d.confidence_head_with_lc = true;
    d.target_kv_layers = {25, 29, 33, 37, 41};
    d.target_index_layers = {25, 29, 33, 37, 41};
    return d;
}

/** Builds in-memory manifest records without going through the JSON parser. */
struct ManifestBuilder {
    ink::fitq2::Fitq2Manifest m;

    /** Adds the shared sign table for input width `k` and returns its name. */
    std::string signs(int64_t k) {
        const std::string name = "fitq2.signs.b128.k" + std::to_string(k);
        auto& r = m.tensors[name];
        r.name = name;
        r.kind = ink::fitq2::Fitq2Kind::Signs;
        r.shape = {k};
        r.n = k;
        r.block = 128u;
        r.shard = 0;
        r.role = "signs";
        r.parts["bits"] = name + ".bits";
        return name;
    }

    /** Adds a packed matrix with input rotation 128 and no output rotation. */
    void packed(const std::string& name, const char* code, int64_t rows, int64_t cols, const char* role = "linear") {
        const auto desc = ink::fitq2::lookup(code);
        auto& r = m.tensors[name];
        r.name = name;
        r.kind = ink::fitq2::Fitq2Kind::Packed;
        r.shape = {rows, cols};
        r.code = code;
        r.code_id = desc.code_id;
        r.has_unit = true;
        r.unit = desc.unit_f32();
        r.tile_order = "input_major";
        r.rot_in = 128u;
        r.rot_out = 1u;
        r.has_sign_in = true;
        r.shard = 0;
        r.role = role;
        r.parts["streams"] = name + ".streams";
        r.parts["s_row"] = name + ".s_row";
        const std::string sign = signs(cols);
        m.tensors[name].sign_in = sign;
    }

    /** Adds a raw tensor. */
    ink::fitq2::Fitq2TensorRecord& exact(
        const std::string& name, ink::fitq2::Fitq2Dtype dtype, std::vector<int64_t> shape, const char* role = "norm") {
        auto& r = m.tensors[name];
        r.name = name;
        r.kind = ink::fitq2::Fitq2Kind::Exact;
        r.dtype = dtype;
        r.shape = std::move(shape);
        r.shard = 0;
        r.role = role;
        r.parts["data"] = name + ".data";
        return r;
    }
};

/** Reproduces the tensor inventory of the published Hy4.1-flash-FITQ2-3.05bpw manifest. Vision is one aggregate tensor. */
inline ink::fitq2::Fitq2Manifest checkpoint_manifest() {
    using D = ink::fitq2::Fitq2Dtype;
    ManifestBuilder b;
    b.m.format = "FITQ";
    b.m.version = 2;
    b.m.tile_order = "input_major";
    b.exact("model.embed_tokens.weight", D::BF16, {120832, 3072}, "embed");
    b.exact("model.norm.weight", D::BF16, {3072});
    b.exact("model.hc_head.hc_head_base", D::F32, {4});
    b.exact("model.hc_head.hc_head_fn", D::F32, {4, 12288});
    b.exact("model.hc_head.hc_head_scale", D::F32, {1});
    b.packed("lm_head.weight", "fq6", 120832, 3072, "lm_head");
    b.exact("vit.aggregate", D::BF16, {466629360}, "attn");
    for (int l = 0; l < 42; ++l) {
        const std::string p = "model.layers." + std::to_string(l) + ".";
        const std::string a = p + "self_attn.";
        const bool full = l < 2 || (l - 1) % 4 == 0;
        const int64_t heads = full ? 32 : 64;
        for (const char* hc : {"hc_attn_layer", "hc_mlp_layer"}) {
            b.exact(p + hc + ".hc_pre.hc_base", D::F32, {8});
            b.exact(p + hc + ".hc_pre.hc_fn", D::F32, {8, 12288});
            b.exact(p + hc + ".hc_pre.hc_scale", D::F32, {2});
        }
        b.exact(p + "input_layernorm.weight", D::BF16, {3072});
        b.exact(p + "post_attention_layernorm.weight", D::BF16, {3072});
        b.packed(a + "q_a_proj.weight", "fq5", 1024, 3072, "attn");
        b.exact(a + "q_a_layernorm.weight", D::BF16, {1024});
        b.packed(a + "q_b_proj.weight", "fq5", heads * 256, 1024, "attn");
        b.packed(a + "kv_a_proj_with_mqa.weight", "fq5", 576, 3072, "attn");
        b.exact(a + "kv_a_layernorm.weight", D::BF16, {512});
        b.packed(a + "kv_b_proj.weight", "fq5", heads * 448, 512, "attn");
        b.packed(a + "linear_gate.weight", "fq5", heads * 256, 3072, "attn");
        b.packed(a + "o_proj.weight", "fq5", 3072, heads * 256, "attn");
        b.exact(a + "post_proj_norm.weight", D::BF16, {3072});
        b.exact(a + "learnable_sink_param", D::F32, {heads});
        if (full) {
            const std::string i = a + "compressed_indexer.";
            b.exact(i + "query_projection.weight", D::BF16, {2048, 1024});
            b.exact(i + "head_weight_projection.weight", D::BF16, {16, 3072});
            b.exact(i + "token_key_projection.weight", D::BF16, {128, 3072});
            b.exact(i + "token_key_norm.weight", D::BF16, {128});
            b.exact(i + "key_value_projection.weight", D::F32, {128, 128});
            b.exact(i + "key_gate_projection.weight", D::F32, {128, 128});
            b.exact(i + "intra_group_ape", D::F32, {4, 128});
            b.exact(i + "key_norm.weight", D::F32, {128});
        }
        if (l == 0) {
            b.packed(p + "mlp.gate_proj.weight", "fq4", 13824, 3072);
            b.packed(p + "mlp.up_proj.weight", "fq4", 13824, 3072);
            b.packed(p + "mlp.down_proj.weight", "fq4", 3072, 13824);
            b.exact(p + "mlp.post_fc2_norm.weight", D::BF16, {3072});
        } else {
            b.exact(p + "mlp.gate.weight", D::BF16, {512, 3072});
            b.exact(p + "mlp.gate.e_score_correction_bias", D::F32, {512});
            b.exact(p + "mlp.combine_output_norm.weight", D::BF16, {3072});
            b.packed(p + "mlp.routed_expert_down_proj.weight", "fq4", 1536, 3072);
            b.packed(p + "mlp.routed_expert_up_proj.weight", "fq4", 3072, 1536);
            b.packed(p + "mlp.shared_experts.gate_proj.weight", "fq4", 1536, 3072, "shared_expert");
            b.packed(p + "mlp.shared_experts.up_proj.weight", "fq4", 1536, 3072, "shared_expert");
            b.packed(p + "mlp.shared_experts.down_proj.weight", "fq4", 3072, 1536, "shared_expert");
            const char* down = (l == 1 || (l >= 18 && l <= 22)) ? "fq3p5" : "fq3";
            for (int e = 0; e < 512; ++e) {
                const std::string x = p + "mlp.experts." + std::to_string(e) + ".";
                b.packed(x + "gate_up_proj.weight", "fq2p5", 3072, 1536, "moe_w2");
                b.packed(x + "down_proj.weight", down, 1536, 1536, "moe_w3");
            }
        }
        const int64_t engram_rows = l == 1 ? 164994380 : l == 11 ? 164999008 : l == 21 ? 165004086 : l == 31 ? 165008942 : 0;
        if (engram_rows > 0) {
            const std::string e = p + "engram_layer.";
            const std::string t = e + "multi_head_embedding.embedding.weight.";
            auto& q = b.exact(t + "qweight", D::U8, {engram_rows, 48}, "engram");
            q.engram_quant = "int4_group128";
            q.engram_group_size = 96u;
            b.exact(t + "scales", D::F16, {engram_rows, 1}, "engram");
            b.exact(e + "lookup_table", D::I32, {120818}, "engram");
            b.exact(e + "unified_pre_gamma", D::BF16, {3072}, "engram");
            b.exact(e + "value_proj.weight", D::BF16, {3072, 1536}, "engram");
            b.exact(e + "value_proj.bias", D::BF16, {3072}, "engram");
            for (int h = 0; h < 16; ++h) {
                b.exact(e + "lookup_per_head_norms." + std::to_string(h) + ".weight", D::BF16, {96}, "engram");
            }
            for (int c = 0; c < 4; ++c) {
                const std::string s = std::to_string(c);
                b.exact(e + "key_projs." + s + ".weight", D::BF16, {3072, 1536}, "engram");
                b.exact(e + "key_projs." + s + ".bias", D::BF16, {3072}, "engram");
                b.exact(e + "norm_key." + s + ".weight", D::BF16, {3072}, "engram");
                b.exact(e + "norm_query." + s + ".weight", D::BF16, {3072}, "engram");
                b.exact(e + "unified_per_hc_scales." + s, D::BF16, {3072}, "engram");
            }
        }
    }
    const std::string d = "model.dfly_layers.";
    for (int i = 0; i < 5; ++i) {
        const std::string p = d + std::to_string(i) + ".";
        const std::string a = p + "self_attn.";
        b.exact(p + "input_layernorm.weight", D::BF16, {3072});
        b.exact(p + "post_attention_layernorm.weight", D::BF16, {3072});
        b.packed(a + "q_a_proj.weight", "fq4", 1024, 3072);
        b.exact(a + "q_a_layernorm.weight", D::BF16, {1024});
        b.packed(a + "q_b_proj.weight", "fq4", 8192, 1024);
        b.packed(a + "kv_a_proj_with_mqa.weight", "fq4", 576, 3072);
        b.exact(a + "kv_a_layernorm.weight", D::BF16, {512});
        b.packed(a + "kv_b_proj.weight", "fq4", 14336, 512);
        b.packed(a + "linear_gate.weight", "fq4", 8192, 3072);
        b.packed(a + "o_proj.weight", "fq4", 3072, 8192);
        b.exact(a + "post_proj_norm.weight", D::BF16, {3072});
        b.exact(a + "learnable_sink_param", D::BF16, {32});
        b.packed(p + "mlp.gate_proj.weight", "fq4", 9216, 3072);
        b.packed(p + "mlp.up_proj.weight", "fq4", 9216, 3072);
        b.packed(p + "mlp.down_proj.weight", "fq4", 3072, 9216);
    }
    b.exact(d + "final_norm.weight", D::BF16, {3072});
    b.exact(d + "confidence_head.proj.weight", D::BF16, {1, 3200});
    b.exact(d + "confidence_head.proj.bias", D::BF16, {1});
    b.exact(d + "logit_correction.gate_proj.weight", D::BF16, {3072, 6144});
    b.exact(d + "logit_correction.up_proj.weight", D::BF16, {3072, 6144});
    b.exact(d + "logit_correction.down_proj.weight", D::BF16, {128, 3072});
    b.exact(d + "logit_correction.out_proj.weight", D::BF16, {120832, 128});
    b.exact(d + "logit_correction.hidden_norm.weight", D::BF16, {3072});
    b.exact(d + "logit_correction.embed_norm.weight", D::BF16, {3072});
    b.exact(d + "logit_correction.slot_scale", D::BF16, {7});
    b.exact(d + "mtp_fusion.eh_proj.weight", D::BF16, {3072, 6144});
    b.exact(d + "mtp_fusion.enorm.weight", D::BF16, {3072});
    b.exact(d + "mtp_fusion.hnorm.weight", D::BF16, {3072});
    b.exact(d + "mtp_fusion.gate", D::BF16, {3072});
    b.exact(d + "mtp_fusion.gate1", D::BF16, {3072});
    b.exact(d + "mtp_fusion.gate2", D::BF16, {3072});
    return b.m;
}

/** Writes a one-shard FITQ 2.0 model directory with random packed tensors and removes it on destruction. */
class TinyArchive {
public:
    /** Creates an empty directory unique to this process and `tag`. */
    explicit TinyArchive(const std::string& tag)
        : dir_(std::filesystem::temp_directory_path() / ("warpgrid_hy4_fitq2_" + tag + "_" + std::to_string(getpid()))) {
        std::filesystem::remove_all(dir_);
        std::filesystem::create_directories(dir_);
    }
    ~TinyArchive() {
        std::error_code ec;
        std::filesystem::remove_all(dir_, ec);
    }
    TinyArchive(const TinyArchive&) = delete;
    TinyArchive& operator=(const TinyArchive&) = delete;

    std::string path() const { return dir_.string(); }

    /** Adds one tensor part to the shard. */
    template <typename T>
    void part(const std::string& name, const char* dtype, const std::string& shape, const std::vector<T>& values) {
        while ((data_.size() & 7u) != 0u) data_.push_back(0u);
        const size_t begin = data_.size();
        const auto* src = reinterpret_cast<const uint8_t*>(values.data());
        data_.insert(data_.end(), src, src + values.size() * sizeof(T));
        header_ += ",\"" + name + "\":{\"dtype\":\"" + dtype + "\",\"shape\":[" + shape + "],\"data_offsets\":[" +
                   std::to_string(begin) + "," + std::to_string(data_.size()) + "]}";
    }

    /** Adds a manifest record given its JSON fields after `shard`, `layer` and `role`. */
    void record(const std::string& name, const std::string& fields) {
        if (!records_.empty()) records_ += ",";
        records_ += "\"" + name + "\":{\"shard\":0,\"layer\":0,\"role\":\"linear\"," + fields + "}";
    }

    /** Adds a random sign table for input width `k`. */
    std::string signs(int k) {
        const std::string name = "fitq2.signs.b128.k" + std::to_string(k);
        std::vector<uint32_t> bits(static_cast<size_t>(k) / 32u);
        for (auto& w : bits) w = rng_();
        part(name + ".bits", "U32", std::to_string(bits.size()), bits);
        record(name, "\"kind\":\"signs\",\"shape\":[" + std::to_string(k) + "],\"parts\":{\"bits\":\"" + name +
                         ".bits\"},\"n\":" + std::to_string(k) + ",\"block\":128");
        return name;
    }

    /** Adds a random packed matrix whose row scales are uniform in `[lo, hi]`. */
    void packed(const std::string& name, const char* code, int rows, int cols, const std::string& sign, float lo, float hi) {
        const auto desc = ink::fitq2::lookup(code);
        std::vector<uint32_t> streams(ink::fitq2::packed_stream_bytes(desc, rows, cols) / 4u);
        for (auto& w : streams) w = rng_();
        std::uniform_real_distribution<float> dist(lo, hi);
        std::vector<uint16_t> scale(static_cast<size_t>(rows));
        for (auto& s : scale) s = ink::fitq2::f32_to_f16(dist(rng_));
        part(name + ".streams", "U32", std::to_string(streams.size()), streams);
        part(name + ".s_row", "F16", std::to_string(rows), scale);
        record(name, "\"kind\":\"packed\",\"shape\":[" + std::to_string(rows) + "," + std::to_string(cols) +
                         "],\"parts\":{\"streams\":\"" + name + ".streams\",\"s_row\":\"" + name +
                         ".s_row\"},\"code\":\"" + code + "\",\"unit\":" + std::to_string(desc.unit_f32()) +
                         ",\"effort\":\"balanced\",\"tile_order\":\"input_major\",\"rot_in\":128,\"rot_out\":1,"
                         "\"sign_in\":\"" + sign + "\"");
    }

    /** Writes the shard and the signed manifest. */
    void write() const {
        const std::string hdr = "{\"__metadata__\":{\"format\":\"fitq\"}" + header_ + "}";
        std::vector<uint8_t> shard(8u);
        const uint64_t n = hdr.size();
        std::memcpy(shard.data(), &n, 8u);
        shard.insert(shard.end(), hdr.begin(), hdr.end());
        shard.insert(shard.end(), data_.begin(), data_.end());
        const std::string zeros(64u, '0');
        std::string manifest =
            "{\"format\":\"FITQ\",\"version\":2,\"tile_order\":\"input_major\",\"meta\":{\"required_features\":[],"
            "\"signature\":\"" + zeros + "\",\"shards\":[{\"file\":\"a.safetensors\",\"bytes\":" +
            std::to_string(shard.size()) + ",\"data_offset\":" + std::to_string(8u + hdr.size()) + ",\"sha256\":\"" +
            ink::fitq2::Fitq2Manifest::sha256_hex(shard.data(), shard.size()) +
            "\",\"group\":\"g\"}]},\"tensors\":{" + records_ + "}}";
        const std::string sig = ink::fitq2::Fitq2Manifest::sha256_hex(manifest.data(), manifest.size());
        manifest.replace(manifest.find(zeros), 64u, sig);
        std::ofstream(dir_ / "a.safetensors", std::ios::binary)
            .write(reinterpret_cast<const char*>(shard.data()), static_cast<std::streamsize>(shard.size()));
        std::ofstream(dir_ / "fitq_manifest.json", std::ios::binary) << manifest;
    }

private:
    std::filesystem::path dir_;
    std::string header_;
    std::string records_;
    std::vector<uint8_t> data_;
    std::mt19937 rng_{41u};
};

/** Writes the experts of MoE layer 1 (`gate_up` fq2p5, `down` with `down_code`) with latent and inner width `width`. */
inline void write_moe_layer(TinyArchive& a, int experts, int width, const char* down_code, float lo, float hi) {
    const std::string sign = a.signs(width);
    for (int e = 0; e < experts; ++e) {
        const std::string p = "model.layers.1.mlp.experts." + std::to_string(e) + ".";
        a.packed(p + "gate_up_proj.weight", "fq2p5", 2 * width, width, sign, lo, hi);
        a.packed(p + "down_proj.weight", down_code, width, width, sign, lo, hi);
    }
    a.write();
}

/** Returns the checkpoint config shrunk to `experts` experts of latent and inner width `width`. */
inline ink::Hy4FlashConfig tiny_moe_config(int experts, int width) {
    auto cfg = checkpoint_config();
    cfg.n_routed_experts = experts;
    cfg.routed_expert_hidden_size = width;
    cfg.moe_intermediate_size = width;
    return cfg;
}

/** Decodes a packed tensor element by element and undoes the input rotation, independently of the layout helpers. */
inline std::vector<float> reference_weight(const ink::fitq2::Fitq2ModelArchive& a, const std::string& name) {
    const auto& r = a.require(name);
    const auto desc = ink::fitq2::lookup(r.code);
    const size_t rows = static_cast<size_t>(r.shape[0]);
    const size_t cols = static_cast<size_t>(r.shape[1]);
    std::vector<uint8_t> streams(a.part_bytes(name, "streams"));
    a.read_part(name, "streams", streams.data(), streams.size());
    std::vector<uint16_t> scale(rows);
    a.read_part(name, "s_row", scale.data(), rows * 2u);
    std::vector<uint32_t> sign(cols / 32u);
    a.read_part(r.sign_in, "bits", sign.data(), sign.size() * 4u);
    std::vector<float> rotated(rows * cols);
    const size_t tile = ink::fitq2::tile_bytes(desc);
    for (size_t row = 0; row < rows; ++row) {
        for (size_t col = 0; col < cols; ++col) {
            const uint8_t* t = streams.data() + ((col / 16u) * (rows / 16u) + row / 16u) * tile;
            const int q = ink::fitq2::decode_elem(t, static_cast<int>((row % 16u) * 16u + col % 16u), desc);
            rotated[row * cols + col] = (static_cast<float>(q) - desc.centre) * r.unit * ink::fitq2::f16_to_f32(scale[row]);
        }
    }
    std::vector<float> out(rows * cols);
    ink::fitq2::unrotate_matrix_f32(rotated.data(), rows, cols, 128u, sign.data(), 1u, nullptr, out.data());
    return out;
}

}
