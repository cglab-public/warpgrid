#pragma once
#include "fitq2_loader.hpp"
#include "models/hy4_flash/config.hpp"
#include "models/hy4_flash/dfly_config.hpp"
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ink {
namespace hy4_fitq2 {

/** Storage form of one text or DFly2.1 tensor in a FITQ 2.0 Hy4.1-flash checkpoint. */
enum class TensorForm : uint8_t {
    Packed,
    ExactFloat,
    ExactU8,
    ExactI32,
};

/** Name, storage form and logical shape that the checkpoint must provide for one tensor. */
struct TensorSpec {
    std::string name;
    TensorForm form = TensorForm::ExactFloat;
    std::vector<int64_t> shape;
};

/** Trellis codes shared by all routed experts of one layer, as indices into `FITQ2_CODE_TABLE`. */
struct MoeLayerCodes {
    uint32_t gate_up = 0u;
    uint32_t down = 0u;
};

/** Names and geometry of one layer's INT4 Engram hash table (one scale per row). */
struct EngramTable {
    std::string qweight;
    std::string scales;
    std::string token_map;
    int64_t rows = 0;
    int head_dim = 0;
    size_t row_bytes = 0u;
};

/** Adds two byte counts and throws `std::overflow_error` when the sum does not fit. */
inline size_t checked_add(size_t a, size_t b) {
    if (b > std::numeric_limits<size_t>::max() - a) throw std::overflow_error("Hy4Flash FITQ 2.0: byte count overflow");
    return a + b;
}

/** Checkpoint payload bytes by component. `other` holds attention, iHC, norms, routers, dense and shared MLPs, and sign tables. */
struct WeightBytes {
    size_t experts = 0u;
    size_t engram_tables = 0u;
    size_t embed = 0u;
    size_t lm_head = 0u;
    size_t dfly = 0u;
    size_t vision = 0u;
    size_t other = 0u;

    /** Returns the payload bytes of the whole checkpoint. Throws `std::overflow_error` when the sum does not fit. */
    size_t total() const {
        size_t sum = 0u;
        for (const size_t part : {experts, engram_tables, embed, lm_head, dfly, vision, other}) sum = checked_add(sum, part);
        return sum;
    }
};

/** Serving configuration whose memory is planned. `widened_bytes` is the extra size of tensors held wider than stored. */
struct MemoryRequest {
    size_t kv_bytes_per_slot = 0u;
    int slots = 1;
    size_t scratch_bytes = 0u;
    size_t widened_bytes = 0u;
    size_t load_staging_bytes = 0u;
    size_t usable_bytes = 0u;
    bool load_dfly = true;
    bool load_vision = true;
};

/** Memory use derived from a `MemoryRequest`. `load_peak` is the resident set plus the transient staging copy. */
struct MemoryPlan {
    size_t weights = 0u;
    size_t kv = 0u;
    size_t scratch = 0u;
    size_t resident = 0u;
    size_t load_peak = 0u;
    size_t usable = 0u;

    /** Returns true when loading and serving both stay within the usable memory. */
    bool fits() const noexcept { return load_peak <= usable; }

    /** Returns the memory left while serving, or 0 when the plan is over budget. */
    size_t headroom() const noexcept { return usable > resident ? usable - resident : 0u; }
};

/** Throws because the named layout function has no implementation yet. */
[[noreturn]] inline void not_implemented(const char* fn) {
    throw std::runtime_error(std::string("Hy4Flash FITQ 2.0 layout: not implemented: ") + fn);
}

/** Returns the manifest name of the fused `[2 * moe_intermediate, latent]` gate and up matrix of one expert. */
inline std::string expert_gate_up_name(int layer, int expert) {
    return "model.layers." + std::to_string(layer) + ".mlp.experts." + std::to_string(expert) + ".gate_up_proj.weight";
}

/** Returns the manifest name of the `[latent, moe_intermediate]` down matrix of one expert. */
inline std::string expert_down_name(int layer, int expert) {
    return "model.layers." + std::to_string(layer) + ".mlp.experts." + std::to_string(expert) + ".down_proj.weight";
}

/** Returns the row count of the Engram table of 0-based `layer`. Throws when the hash head sizes are missing or invalid. */
inline int64_t engram_rows(const Hy4FlashConfig& cfg, int layer) {
    const auto it = cfg.engram_layer_head_vocab_sizes.find(layer + 1);
    if (cfg.engram_index_for_layer(layer) < 0 || it == cfg.engram_layer_head_vocab_sizes.end()) {
        throw std::runtime_error("Hy4Flash FITQ 2.0: no Engram hash heads for layer " + std::to_string(layer));
    }
    int64_t rows = 0;
    int heads = 0;
    for (const auto& order : it->second) {
        for (const int64_t size : order) {
            if (size < 1 || size > std::numeric_limits<int64_t>::max() - rows) {
                throw std::runtime_error("Hy4Flash FITQ 2.0: invalid Engram hash head size for layer " + std::to_string(layer));
            }
            rows += size;
            ++heads;
        }
    }
    if (heads != cfg.engram_total_heads()) {
        throw std::runtime_error("Hy4Flash FITQ 2.0: wrong number of Engram hash heads for layer " + std::to_string(layer));
    }
    return rows;
}

/** Returns the manifest record of `name`, or throws an error that names it. */
inline const fitq2::Fitq2TensorRecord& require_record(const fitq2::Fitq2Manifest& manifest, const std::string& name) {
    const auto it = manifest.tensors.find(name);
    if (it == manifest.tensors.end()) throw std::runtime_error("Hy4Flash FITQ 2.0: missing tensor " + name);
    return it->second;
}

/** Lists every text and DFly2.1 tensor the runtime reads, without vision tensors and sign tables. */
inline std::vector<TensorSpec> required_tensors(const Hy4FlashConfig& cfg, const Hy4FlashDFlyConfig& dfly) {
    std::vector<TensorSpec> out;
    const auto packed = [&](const std::string& name, int64_t rows, int64_t cols) {
        out.push_back({name, TensorForm::Packed, {rows, cols}});
    };
    const auto exact = [&](const std::string& name, std::vector<int64_t> shape, TensorForm form = TensorForm::ExactFloat) {
        out.push_back({name, form, std::move(shape)});
    };
    const int64_t h = cfg.hidden_size;
    const int64_t hc = cfg.hc_mult;
    const int64_t kv_dim = cfg.kv_lora_rank + cfg.qk_rope_head_dim;
    const auto attention = [&](const std::string& p, int64_t heads, int64_t qk_nope, int64_t qk_rope, int64_t v_dim) {
        const std::string a = p + "self_attn.";
        exact(p + "input_layernorm.weight", {h});
        exact(p + "post_attention_layernorm.weight", {h});
        packed(a + "q_a_proj.weight", cfg.q_lora_rank, h);
        exact(a + "q_a_layernorm.weight", {cfg.q_lora_rank});
        packed(a + "q_b_proj.weight", heads * (qk_nope + qk_rope), cfg.q_lora_rank);
        packed(a + "kv_a_proj_with_mqa.weight", kv_dim, h);
        exact(a + "kv_a_layernorm.weight", {cfg.kv_lora_rank});
        packed(a + "kv_b_proj.weight", heads * (qk_nope + v_dim), cfg.kv_lora_rank);
        packed(a + "linear_gate.weight", heads * v_dim, h);
        packed(a + "o_proj.weight", h, heads * v_dim);
        exact(a + "post_proj_norm.weight", {h});
        exact(a + "learnable_sink_param", {heads});
    };
    const auto dense_mlp = [&](const std::string& p, int64_t inner) {
        packed(p + "gate_proj.weight", inner, h);
        packed(p + "up_proj.weight", inner, h);
        packed(p + "down_proj.weight", h, inner);
    };

    exact("model.embed_tokens.weight", {cfg.vocab_size, h});
    exact("model.norm.weight", {h});
    exact("model.hc_head.hc_head_base", {hc});
    exact("model.hc_head.hc_head_fn", {hc, hc * h});
    exact("model.hc_head.hc_head_scale", {1});
    packed("lm_head.weight", cfg.vocab_size, h);
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        const std::string p = "model.layers." + std::to_string(l) + ".";
        const bool swa = cfg.is_swa_layer(l);
        for (const char* site : {"hc_attn_layer.hc_pre.", "hc_mlp_layer.hc_pre."}) {
            exact(p + site + "hc_base", {2 * hc});
            exact(p + site + "hc_fn", {2 * hc, hc * h});
            exact(p + site + "hc_scale", {2});
        }
        attention(p, cfg.heads_for_layer(l), swa ? cfg.swa_qk_nope_head_dim : cfg.qk_nope_head_dim,
                  swa ? cfg.swa_qk_rope_head_dim : cfg.qk_rope_head_dim, swa ? cfg.swa_v_head_dim : cfg.v_head_dim);
        if (!swa) {
            const std::string i = p + "self_attn.compressed_indexer.";
            const int64_t d = cfg.compressed_indexer_head_dim;
            const int64_t heads = cfg.compressed_indexer_num_attention_heads;
            exact(i + "query_projection.weight", {heads * d, cfg.q_lora_rank});
            exact(i + "head_weight_projection.weight", {heads, h});
            exact(i + "token_key_projection.weight", {d, h});
            exact(i + "token_key_norm.weight", {d});
            exact(i + "key_value_projection.weight", {d, d});
            exact(i + "key_gate_projection.weight", {d, d});
            exact(i + "intra_group_ape", {cfg.compressed_indexer_compress_ratio, d});
            exact(i + "key_norm.weight", {d});
        }
        if (cfg.is_dense_layer(l)) {
            dense_mlp(p + "mlp.", cfg.intermediate_size);
            exact(p + "mlp.post_fc2_norm.weight", {h});
        } else {
            const int64_t latent = cfg.routed_expert_hidden_size;
            const int64_t inner = cfg.moe_intermediate_size;
            exact(p + "mlp.gate.weight", {cfg.n_routed_experts, h});
            exact(p + "mlp.gate.e_score_correction_bias", {cfg.n_routed_experts});
            exact(p + "mlp.combine_output_norm.weight", {h});
            packed(p + "mlp.routed_expert_down_proj.weight", latent, h);
            packed(p + "mlp.routed_expert_up_proj.weight", h, latent);
            dense_mlp(p + "mlp.shared_experts.", inner * cfg.n_shared_experts);
            for (int e = 0; e < cfg.n_routed_experts; ++e) {
                packed(expert_gate_up_name(l, e), 2 * inner, latent);
                packed(expert_down_name(l, e), latent, inner);
            }
        }
        if (cfg.engram_index_for_layer(l) >= 0) {
            const std::string e = p + "engram_layer.";
            const std::string t = e + "multi_head_embedding.embedding.weight.";
            const int64_t rows = engram_rows(cfg, l);
            const int heads = cfg.engram_total_heads();
            const int64_t width = static_cast<int64_t>(heads) * cfg.engram_head_dim();
            exact(t + "qweight", {rows, cfg.engram_head_dim() / 2}, TensorForm::ExactU8);
            exact(t + "scales", {rows, 1});
            exact(e + "lookup_table", {cfg.engram_lookup_table_size}, TensorForm::ExactI32);
            exact(e + "unified_pre_gamma", {h});
            exact(e + "value_proj.weight", {h, width});
            exact(e + "value_proj.bias", {h});
            for (int k = 0; k < heads; ++k) {
                exact(e + "lookup_per_head_norms." + std::to_string(k) + ".weight", {cfg.engram_head_dim()});
            }
            for (int c = 0; c < cfg.hc_mult; ++c) {
                const std::string s = std::to_string(c);
                exact(e + "key_projs." + s + ".weight", {h, width});
                exact(e + "key_projs." + s + ".bias", {h});
                exact(e + "norm_key." + s + ".weight", {h});
                exact(e + "norm_query." + s + ".weight", {h});
                exact(e + "unified_per_hc_scales." + s, {h});
            }
        }
    }
    if (!dfly.enabled()) return out;
    const std::string d = "model.dfly_layers.";
    for (int i = 0; i < dfly.num_hidden_layers; ++i) {
        const std::string p = d + std::to_string(i) + ".";
        attention(p, cfg.num_attention_heads, cfg.qk_nope_head_dim, cfg.qk_rope_head_dim, cfg.v_head_dim);
        dense_mlp(p + "mlp.", dfly.intermediate_size);
    }
    exact(d + "final_norm.weight", {h});
    if (dfly.enable_confidence_head) {
        exact(d + "confidence_head.proj.weight", {1, dfly.confidence_input_size(cfg.hidden_size)});
        exact(d + "confidence_head.proj.bias", {1});
    }
    if (dfly.enable_logit_correction) {
        const std::string c = d + "logit_correction.";
        const int64_t inner = dfly.logit_correction_intermediate_size;
        const int64_t rank = dfly.logit_correction_rank;
        exact(c + "gate_proj.weight", {inner, 2 * h});
        exact(c + "up_proj.weight", {inner, 2 * h});
        exact(c + "down_proj.weight", {rank, inner});
        exact(c + "out_proj.weight", {cfg.vocab_size, rank});
        exact(c + "hidden_norm.weight", {h});
        exact(c + "embed_norm.weight", {h});
        exact(c + "slot_scale", {dfly.logit_correction_num_slots});
    }
    const std::string f = d + "mtp_fusion.";
    exact(f + "eh_proj.weight", {h, 2 * h});
    exact(f + "enorm.weight", {h});
    exact(f + "hnorm.weight", {h});
    exact(f + "gate", {h});
    if (dfly.is_fuse012()) {
        exact(f + "gate1", {h});
        exact(f + "gate2", {h});
    }
    return out;
}

/** Returns the codes of a MoE layer, or throws when its experts do not all use the same code and unit. */
inline MoeLayerCodes moe_layer_codes(
    const fitq2::Fitq2Manifest& manifest, const Hy4FlashConfig& cfg, int layer) {
    if (layer < 0 || layer >= cfg.num_hidden_layers || cfg.is_dense_layer(layer)) {
        throw std::runtime_error("Hy4Flash FITQ 2.0: layer " + std::to_string(layer) + " has no routed experts");
    }
    const auto shared = [&](auto&& name_of) {
        const auto& first = require_record(manifest, name_of(layer, 0));
        const uint32_t code = fitq2::code_idx_from_id(first.code_id);
        const float unit = fitq2::effective_unit(first, fitq2::FITQ2_CODE_TABLE[code]);
        for (int e = 0; e < cfg.n_routed_experts; ++e) {
            const auto& r = require_record(manifest, name_of(layer, e));
            if (r.kind != fitq2::Fitq2Kind::Packed || r.code_id != first.code_id ||
                fitq2::effective_unit(r, fitq2::FITQ2_CODE_TABLE[code]) != unit) {
                throw std::runtime_error("Hy4Flash FITQ 2.0: code differs from the rest of the layer for tensor " + r.name);
            }
        }
        return code;
    };
    MoeLayerCodes codes;
    codes.gate_up = shared(expert_gate_up_name);
    codes.down = shared(expert_down_name);
    return codes;
}

/**
 * Resolves the Engram table of 0-based `layer`. The group size comes from the tensor record, not from the
 * checkpoint-wide `engram_group_size`. Throws when it differs from the head width or when the row count differs
 * from the sum of the layer's hash head sizes.
 */
inline EngramTable engram_table(
    const fitq2::Fitq2Manifest& manifest, const Hy4FlashConfig& cfg, int layer) {
    const int64_t rows = engram_rows(cfg, layer);
    const std::string p = "model.layers." + std::to_string(layer) + ".engram_layer.";
    EngramTable t;
    t.qweight = p + "multi_head_embedding.embedding.weight.qweight";
    t.scales = p + "multi_head_embedding.embedding.weight.scales";
    t.token_map = p + "lookup_table";
    t.rows = rows;
    t.head_dim = cfg.engram_head_dim();
    if (t.head_dim < 2 || t.head_dim % 2 != 0) {
        throw std::runtime_error("Hy4Flash FITQ 2.0: INT4 Engram heads need an even width for tensor " + t.qweight);
    }
    t.row_bytes = static_cast<size_t>(t.head_dim) / 2u;
    const auto& q = require_record(manifest, t.qweight);
    const auto& s = require_record(manifest, t.scales);
    require_record(manifest, t.token_map);
    const std::vector<int64_t> q_shape = {rows, static_cast<int64_t>(t.row_bytes)};
    const std::vector<int64_t> s_shape = {rows, 1};
    if (q.dtype != fitq2::Fitq2Dtype::U8 || q.shape != q_shape || q.engram_group_size != static_cast<uint32_t>(t.head_dim) ||
        q.engram_quant.rfind("int4_", 0u) != 0u) {
        throw std::runtime_error("Hy4Flash FITQ 2.0: unexpected Engram table geometry for tensor " + t.qweight);
    }
    if (s.dtype != fitq2::Fitq2Dtype::F16 || s.shape != s_shape) {
        throw std::runtime_error("Hy4Flash FITQ 2.0: unexpected Engram scales for tensor " + t.scales);
    }
    return t;
}

/**
 * Checks that the manifest provides every required tensor with the expected form and shape, that each packed
 * tensor names an existing sign table of its input width, and that every MoE layer uses one code per projection.
 * Throws `std::runtime_error` naming the first tensor that does not match.
 */
inline void validate_layout(
    const fitq2::Fitq2Manifest& manifest, const Hy4FlashConfig& cfg, const Hy4FlashDFlyConfig& dfly) {
    using Kind = fitq2::Fitq2Kind;
    using Dtype = fitq2::Fitq2Dtype;
    for (const TensorSpec& spec : required_tensors(cfg, dfly)) {
        const auto& r = require_record(manifest, spec.name);
        const auto fail = [&](const char* what) {
            throw std::runtime_error("Hy4Flash FITQ 2.0: " + std::string(what) + " for tensor " + spec.name);
        };
        if (r.shape != spec.shape) fail("unexpected shape");
        if (spec.form == TensorForm::Packed) {
            if (r.kind != Kind::Packed) fail("expected packed storage");
            if (r.rot_out != 1u || r.tile_order != "input_major") fail("unsupported rotation or tile order");
            if (fitq2::code_index_by_id(r.code_id) < 0) fail("unknown code");
            if (r.rot_in > 1u) {
                const auto it = manifest.tensors.find(r.sign_in);
                if (it == manifest.tensors.end() || it->second.kind != Kind::Signs || it->second.n != spec.shape[1] ||
                    it->second.block != r.rot_in) {
                    fail("missing or mismatched sign table");
                }
            }
            continue;
        }
        if (r.kind != Kind::Exact) fail("expected exact storage");
        const bool dtype_ok = spec.form == TensorForm::ExactU8    ? r.dtype == Dtype::U8
                              : spec.form == TensorForm::ExactI32 ? r.dtype == Dtype::I32
                                                                  : (r.dtype == Dtype::BF16 || r.dtype == Dtype::F16 ||
                                                                     r.dtype == Dtype::F32);
        if (!dtype_ok) fail("unexpected dtype");
    }
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        if (!cfg.is_dense_layer(l)) moe_layer_codes(manifest, cfg, l);
        if (cfg.engram_index_for_layer(l) >= 0) engram_table(manifest, cfg, l);
    }
}

/**
 * Decodes one Engram row to FP32. Element `2 * i` is the low nibble of byte `i` and element `2 * i + 1` the high
 * nibble. Values are `(nibble - 8) * scale`, with the row's scale given as FP16 bits.
 */
inline void decode_engram_row(const uint8_t* qrow, uint16_t scale_f16, int head_dim, float* out) {
    const float scale = fitq2::f16_to_f32(scale_f16);
    for (int d = 0; d < head_dim; ++d) {
        const int nibble = (qrow[d / 2] >> ((d & 1) * 4)) & 15;
        out[d] = static_cast<float>(nibble - 8) * scale;
    }
}

/** Returns the payload bytes of one manifest tensor. Row scales of packed tensors take two bytes each. */
inline size_t record_payload_bytes(const fitq2::Fitq2TensorRecord& r) {
    size_t numel = 1u;
    for (const int64_t d : r.shape) numel = fitq2::checked_mul(numel, static_cast<size_t>(d), "payload size");
    if (r.kind == fitq2::Fitq2Kind::Packed) {
        const auto rows = static_cast<size_t>(r.shape.at(0));
        const size_t signs = r.rot_out > 1u ? rows / 8u : 0u;
        return fitq2::packed_stream_bytes(fitq2::lookup(r.code_id), rows, static_cast<size_t>(r.shape.at(1))) + rows * 2u + signs;
    }
    if (r.kind == fitq2::Fitq2Kind::Signs) return (static_cast<size_t>(r.n) + 31u) / 32u * 4u;
    if (r.kind == fitq2::Fitq2Kind::Exact) {
        switch (r.dtype) {
            case fitq2::Fitq2Dtype::U8: return numel;
            case fitq2::Fitq2Dtype::F16:
            case fitq2::Fitq2Dtype::BF16: return fitq2::checked_mul(numel, 2u, "payload size");
            case fitq2::Fitq2Dtype::I32:
            case fitq2::Fitq2Dtype::F32: return fitq2::checked_mul(numel, 4u, "payload size");
            default: break;
        }
    }
    throw std::runtime_error("Hy4Flash FITQ 2.0: unsupported storage for tensor " + r.name);
}

/** Returns the safetensors name of an exact tensor dtype, or an empty string when the runtime does not read it. */
inline std::string exact_dtype_name(fitq2::Fitq2Dtype dtype) {
    switch (dtype) {
        case fitq2::Fitq2Dtype::U8: return "U8";
        case fitq2::Fitq2Dtype::F16: return "F16";
        case fitq2::Fitq2Dtype::BF16: return "BF16";
        case fitq2::Fitq2Dtype::I32: return "I32";
        case fitq2::Fitq2Dtype::F32: return "F32";
        default: return {};
    }
}

/** Throws unless the shard entry of an exact tensor has the dtype, element count and byte size of its manifest record. */
inline void check_exact_payload(const fitq2::Fitq2TensorRecord& r, const TensorMeta& stored) {
    const auto elements = [](const std::vector<int64_t>& shape) {
        size_t n = 1u;
        for (const int64_t d : shape) n = fitq2::checked_mul(n, static_cast<size_t>(d), "payload size");
        return n;
    };
    if (r.kind != fitq2::Fitq2Kind::Exact || stored.dtype != exact_dtype_name(r.dtype) ||
        elements(stored.shape) != elements(r.shape) || stored.nbytes != record_payload_bytes(r)) {
        throw std::runtime_error("Hy4Flash FITQ 2.0: the shard does not match the manifest for tensor " + r.name);
    }
}

/**
 * Sums the payload bytes of the manifest tensors from their shape, code and dtype. Decoder layers from `layers` on are
 * left out, because a config with fewer layers does not load them.
 */
inline WeightBytes count_weight_bytes(
    const fitq2::Fitq2Manifest& manifest, int layers = std::numeric_limits<int>::max()) {
    WeightBytes b;
    const std::string prefix = "model.layers.";
    for (const auto& [name, r] : manifest.tensors) {
        if (name.rfind(prefix, 0u) == 0u && std::stoi(name.substr(prefix.size())) >= layers) continue;
        const size_t bytes = record_payload_bytes(r);
        const auto starts = [&tensor = name](const char* prefix) { return tensor.rfind(prefix, 0u) == 0u; };
        if (name.find(".mlp.experts.") != std::string::npos) {
            b.experts = checked_add(b.experts, bytes);
        } else if (name.find(".multi_head_embedding.") != std::string::npos) {
            b.engram_tables = checked_add(b.engram_tables, bytes);
        } else if (name == "model.embed_tokens.weight") {
            b.embed = checked_add(b.embed, bytes);
        } else if (name == "lm_head.weight") {
            b.lm_head = checked_add(b.lm_head, bytes);
        } else if (starts("model.dfly_layers.")) {
            b.dfly = checked_add(b.dfly, bytes);
        } else if (starts("vit.")) {
            b.vision = checked_add(b.vision, bytes);
        } else {
            b.other = checked_add(b.other, bytes);
        }
    }
    return b;
}

/** Plans resident and load-time memory for one serving configuration. */
inline MemoryPlan plan_memory(const WeightBytes& weights, const MemoryRequest& request) {
    if (request.slots < 1) throw std::invalid_argument("Hy4Flash FITQ 2.0: slots must be positive");
    MemoryPlan p;
    p.weights = weights.total();
    if (!request.load_dfly) p.weights -= weights.dfly;
    if (!request.load_vision) p.weights -= weights.vision;
    p.weights = checked_add(p.weights, request.widened_bytes);
    p.kv = fitq2::checked_mul(request.kv_bytes_per_slot, static_cast<size_t>(request.slots), "KV cache size");
    p.scratch = request.scratch_bytes;
    p.resident = checked_add(checked_add(p.weights, p.kv), p.scratch);
    p.load_peak = checked_add(p.resident, request.load_staging_bytes);
    p.usable = request.usable_bytes;
    return p;
}

/** Reads a packed tensor and undoes its input rotation, giving the `[rows, cols]` FP32 weight in row-major order. */
inline void read_packed_as_f32(
    const fitq2::Fitq2ModelArchive& archive, const std::string& name, std::vector<float>& out) {
    const auto& r = archive.require(name);
    if (r.kind != fitq2::Fitq2Kind::Packed || r.shape.size() != 2u || r.rot_out != 1u) {
        throw std::runtime_error("Hy4Flash FITQ 2.0: expected a packed matrix without output rotation: " + name);
    }
    const fitq2::Fitq2CodeDesc code = fitq2::lookup(r.code_id);
    const auto rows = static_cast<size_t>(r.shape[0]);
    const auto cols = static_cast<size_t>(r.shape[1]);
    const size_t stream_bytes = fitq2::packed_stream_bytes(code, rows, cols);
    if (archive.part_bytes(name, "streams") != stream_bytes) {
        throw std::runtime_error("Hy4Flash FITQ 2.0: unexpected stream size for tensor " + name);
    }
    std::vector<uint8_t> streams(stream_bytes);
    archive.read_part(name, "streams", streams.data(), streams.size());
    std::vector<uint16_t> scale_bits(rows);
    archive.read_srow_as_f16(name, scale_bits.data(), rows);
    std::vector<float> scales(rows);
    for (size_t i = 0u; i < rows; ++i) scales[i] = fitq2::f16_to_f32(scale_bits[i]);
    std::vector<uint32_t> signs;
    if (r.rot_in > 1u) {
        signs.resize((cols + 31u) / 32u);
        archive.read_part(r.sign_in, "bits", signs.data(), signs.size() * sizeof(uint32_t));
    }
    out.resize(rows * cols);
    fitq2::reconstruct_unrotated_f32(
        code, streams.data(), streams.size(), scales.data(), rows, rows, cols, r.rot_in,
        signs.empty() ? nullptr : signs.data(), signs.size(), 1u, nullptr, 0u, out.data(), out.size(),
        fitq2::effective_unit(r, code));
}

/**
 * Reads a packed or exact float tensor as BF16 bits in row-major order, rounding to nearest even. Backends without
 * a packed path for a matrix, such as `kv_b_proj`, use it to load an unrotated copy.
 */
inline void read_tensor_as_bf16(
    const fitq2::Fitq2ModelArchive& archive, const std::string& name, std::vector<uint16_t>& out) {
    if (archive.require(name).kind != fitq2::Fitq2Kind::Packed) {
        archive.read_exact_as_bf16(name, out);
        return;
    }
    std::vector<float> values;
    read_packed_as_f32(archive, name, values);
    out.resize(values.size());
    for (size_t i = 0u; i < values.size(); ++i) out[i] = fitq2::f32_to_bf16_rn(values[i]);
}

/** Packs all routed experts of one MoE layer into contiguous streams with descriptors using dense code indices. */
inline void pack_moe_layer(
    const fitq2::Fitq2ModelArchive& archive, const Hy4FlashConfig& cfg, int layer,
    Qwen4FitqPackedLayerExperts& out) {
    moe_layer_codes(archive.manifest(), cfg, layer);
    const auto latent = static_cast<uint32_t>(cfg.routed_expert_hidden_size);
    const auto inner = static_cast<uint32_t>(cfg.moe_intermediate_size);
    fitq2::pack_layer_experts(
        archive, cfg.n_routed_experts, 2u * inner, latent, latent, inner,
        [layer](int e, std::string& gate_up, std::string& down) {
            gate_up = expert_gate_up_name(layer, e);
            down = expert_down_name(layer, e);
        },
        out, true);
}

}
}
