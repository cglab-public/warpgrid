#include "models/hy4_flash/rocm/model.hpp"
#include "memory_budget.hpp"
#include "models/hy4_flash/reference.hpp"
#include "models/hy4_flash/rocm/load_checks.hpp"
#include "prefix_cache.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <unordered_set>

namespace ink {

namespace {

constexpr size_t kSmallBlock = size_t{32} << 20;
constexpr size_t kSmallLimit = size_t{4} << 20;
constexpr size_t kTablePiece = size_t{256} << 20;
constexpr size_t kVramReserve = size_t{1} << 30;
constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;

json::Value read_json(const std::filesystem::path& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return json::Value();
    std::ostringstream ss;
    ss << f.rdbuf();
    return json::parse(ss.str());
}

/** Releases the page cache of the shards that hold `names`. */
void evict_shards(const fitq2::Fitq2ModelArchive& ar, const std::vector<std::string>& names) {
    std::unordered_set<int> seen;
    for (const auto& name : names) {
        const auto& record = ar.require(name);
        if (seen.insert(static_cast<int>(record.shard)).second) ar.shard_for(record).evict_pages();
    }
}

}

Hy4RocmImage::~Hy4RocmImage() {
    if (rows != nullptr) (void)hipHostFree(rows);
}

Hy4FlashModel::~Hy4FlashModel() {
    if (!stages_.empty()) print_profile();
    if (stream_ != nullptr) (void)hipStreamSynchronize(stream_);
    if (aux_stream_ != nullptr) (void)hipStreamSynchronize(aux_stream_);
    destroy_graphs();
    image_cache_.clear();
    slots_.clear();
    for (void* p : vram_allocs_) (void)hipFree(p);
    for (void* p : gtt_allocs_) (void)hipHostFree(p);
    if (fork_ev_ != nullptr) (void)hipEventDestroy(fork_ev_);
    if (join_ev_ != nullptr) (void)hipEventDestroy(join_ev_);
    if (aux_stream_ != nullptr) (void)hipStreamDestroy(aux_stream_);
    if (stream_ != nullptr) (void)hipStreamDestroy(stream_);
}

void* Hy4FlashModel::vram_alloc(size_t bytes) {
    bytes = std::max<size_t>((bytes + 255u) & ~size_t{255}, 256u);
    const auto direct = [&](size_t n) {
        void* p = nullptr;
        if (hipMalloc(&p, n) != hipSuccess) {
            throw std::runtime_error(
                "Hy4Flash: out of VRAM after " + std::to_string(vram_bytes_ >> 20) + " MiB, allocating " +
                std::to_string(n >> 20) + " MiB");
        }
        vram_allocs_.push_back(p);
        vram_bytes_ += n;
        return p;
    };
    if (bytes > kSmallLimit) return direct(bytes);
    if (bytes > small_left_) {
        small_block_ = static_cast<char*>(direct(kSmallBlock));
        small_left_ = kSmallBlock;
    }
    void* p = small_block_;
    small_block_ += bytes;
    small_left_ -= bytes;
    return p;
}

void* Hy4FlashModel::gtt_alloc(size_t bytes) {
    void* p = nullptr;
    hy4_hip_check(hipHostMalloc(&p, bytes, hipHostMallocMapped | hipHostMallocNonCoherent), "hipHostMalloc");
    gtt_allocs_.push_back(p);
    gtt_bytes_ += bytes;
    return p;
}

void* Hy4FlashModel::table_alloc(size_t bytes) {
    size_t free_bytes = 0u;
    size_t total = 0u;
    hy4_hip_check(hipMemGetInfo(&free_bytes, &total), "hipMemGetInfo");
    void* p = nullptr;
    if (free_bytes > bytes + kVramReserve && hipMalloc(&p, bytes) == hipSuccess) {
        vram_allocs_.push_back(p);
        vram_bytes_ += bytes;
        return p;
    }
    hy4_rocm::check_host_memory(bytes + kTablePiece, read_mem_available_bytes());
    fprintf(stderr, "[hy4_flash] placing a %.2f GiB Engram table in GTT\n", static_cast<double>(bytes) / kGiB);
    return gtt_alloc(bytes);
}

template <typename T>
T* Hy4FlashModel::upload(const T* data, size_t count) {
    T* p = static_cast<T*>(vram_alloc(count * sizeof(T)));
    hy4_hip_check(hipMemcpy(p, data, count * sizeof(T), hipMemcpyHostToDevice), "upload");
    return p;
}

Hy4FlashModel::Bf16* Hy4FlashModel::load_bf16(const fitq2::Fitq2ModelArchive& ar, const std::string& name) {
    return load_bf16_stack(ar, {name});
}

Hy4FlashModel::Bf16* Hy4FlashModel::load_bf16_stack(
    const fitq2::Fitq2ModelArchive& ar, const std::vector<std::string>& names) {
    std::vector<uint16_t> all;
    std::vector<uint16_t> part;
    for (const auto& name : names) {
        ar.read_exact_as_bf16(name, part);
        all.insert(all.end(), part.begin(), part.end());
    }
    return reinterpret_cast<Bf16*>(upload(all.data(), all.size()));
}

float* Hy4FlashModel::load_f32(const fitq2::Fitq2ModelArchive& ar, const std::string& name) {
    std::vector<float> values;
    ar.read_exact_as_f32(name, values);
    return upload(values.data(), values.size());
}

uint32_t* Hy4FlashModel::load_signs(const fitq2::Fitq2ModelArchive& ar, const std::string& name) {
    const auto it = signs_.find(name);
    if (it != signs_.end()) return it->second;
    std::vector<uint32_t> bits(ar.part_bytes(name, "bits") / sizeof(uint32_t));
    ar.read_part(name, "bits", bits.data(), bits.size() * sizeof(uint32_t));
    return signs_[name] = upload(bits.data(), bits.size());
}

Hy4RocmLinear Hy4FlashModel::load_linear(const fitq2::Fitq2ModelArchive& ar, const std::string& name) {
    const auto& r = ar.require(name);
    const fitq2::Fitq2CodeDesc code = fitq2::lookup(r.code_id);
    Hy4RocmLinear w;
    w.rows = static_cast<int>(r.shape.at(0));
    w.cols = static_cast<int>(r.shape.at(1));
    w.code_id = static_cast<uint32_t>(r.code_id);
    w.rot_in = r.rot_in;
    w.unit = fitq2::effective_unit(r, code);
    w.centre = code.centre;
    std::vector<uint32_t> streams(ar.part_bytes(name, "streams") / sizeof(uint32_t));
    ar.read_part(name, "streams", streams.data(), streams.size() * sizeof(uint32_t));
    w.streams = upload(streams.data(), streams.size());
    std::vector<uint16_t> srow(static_cast<size_t>(w.rows));
    ar.read_srow_as_f16(name, srow.data(), srow.size());
    w.srow = upload(srow.data(), srow.size());
    if (r.rot_in > 1u) w.signs = load_signs(ar, r.sign_in);
    return w;
}

Hy4FlashModel::Bf16* Hy4FlashModel::load_unrotated(const fitq2::Fitq2ModelArchive& ar, const std::string& name) {
    const auto& r = ar.require(name);
    if (r.kind != fitq2::Fitq2Kind::Packed) return load_bf16(ar, name);
    const fitq2::Fitq2CodeDesc code = fitq2::lookup(r.code_id);
    const auto rows = static_cast<uint32_t>(r.shape.at(0));
    const auto cols = static_cast<uint32_t>(r.shape.at(1));
    const size_t stream_bytes = ar.part_bytes(name, "streams");
    Bump staging{scratch_base_};
    auto* streams = staging.take<uint32_t>(stream_bytes / sizeof(uint32_t));
    auto* srow = staging.take<uint16_t>(rows);
    if (staging.used > scratch_bytes_) throw std::runtime_error("Hy4Flash: scratch is too small to unrotate " + name);
    if (scratch_in_vram_) {
        std::vector<uint32_t> h_streams(stream_bytes / sizeof(uint32_t));
        std::vector<uint16_t> h_srow(rows);
        ar.read_part(name, "streams", h_streams.data(), stream_bytes);
        ar.read_srow_as_f16(name, h_srow.data(), rows);
        hy4_hip_check(hipMemcpy(streams, h_streams.data(), stream_bytes, hipMemcpyHostToDevice), "unrotate streams");
        hy4_hip_check(hipMemcpy(srow, h_srow.data(), static_cast<size_t>(rows) * sizeof(uint16_t), hipMemcpyHostToDevice), "unrotate srow");
    } else {
        ar.read_part(name, "streams", streams, stream_bytes);
        ar.read_srow_as_f16(name, srow, rows);
    }
    auto* out = static_cast<Bf16*>(vram_alloc(static_cast<size_t>(rows) * cols * sizeof(Bf16)));
    hy4_rocm::launch_hy4_fitq2_unrotate_bf16(
        streams, srow, load_signs(ar, r.sign_in), out, rows, cols, static_cast<uint32_t>(r.code_id),
        fitq2::effective_unit(r, code), code.centre, r.rot_in, stream_);
    sync();
    return out;
}

Hy4RocmAttention Hy4FlashModel::load_attention(
    const fitq2::Fitq2ModelArchive& ar, const std::string& prefix, int heads) {
    const std::string a = prefix + "self_attn.";
    Hy4RocmAttention w;
    w.heads = heads;
    w.input_norm = load_bf16(ar, prefix + "input_layernorm.weight");
    w.post_norm = load_bf16(ar, prefix + "post_attention_layernorm.weight");
    w.q_a = load_linear(ar, a + "q_a_proj.weight");
    w.q_a_norm = load_bf16(ar, a + "q_a_layernorm.weight");
    w.q_b = load_linear(ar, a + "q_b_proj.weight");
    w.kv_a = load_linear(ar, a + "kv_a_proj_with_mqa.weight");
    w.kv_a_norm = load_bf16(ar, a + "kv_a_layernorm.weight");
    w.kv_b = load_unrotated(ar, a + "kv_b_proj.weight");
    w.gate = load_linear(ar, a + "linear_gate.weight");
    w.o_proj = load_linear(ar, a + "o_proj.weight");
    w.post_proj_norm = load_bf16(ar, a + "post_proj_norm.weight");
    w.sink = load_f32(ar, a + "learnable_sink_param");
    return w;
}

Hy4RocmMlp Hy4FlashModel::load_mlp(const fitq2::Fitq2ModelArchive& ar, const std::string& prefix) {
    return {
        load_linear(ar, prefix + "gate_proj.weight"), load_linear(ar, prefix + "up_proj.weight"),
        load_linear(ar, prefix + "down_proj.weight")};
}

void Hy4FlashModel::load_layer(const fitq2::Fitq2ModelArchive& ar, int l) {
    const std::string p = "model.layers." + std::to_string(l) + ".";
    Hy4RocmLayer& w = layers_[static_cast<size_t>(l)];
    w.swa = cfg.is_swa_layer(l);
    w.dense = cfg.is_dense_layer(l);
    const auto hc = [&](const char* site) {
        const std::string b = p + site + ".hc_pre.hc_";
        return Hy4RocmHcWeights{load_f32(ar, b + "fn"), load_f32(ar, b + "scale"), load_f32(ar, b + "base")};
    };
    w.hc_attn = hc("hc_attn_layer");
    w.hc_mlp = hc("hc_mlp_layer");
    w.attn = load_attention(ar, p, cfg.heads_for_layer(l));
    if (!w.swa) {
        const std::string i = p + "self_attn.compressed_indexer.";
        w.indexer.query = load_bf16(ar, i + "query_projection.weight");
        w.indexer.head_weight = load_bf16(ar, i + "head_weight_projection.weight");
        w.indexer.token_key = load_bf16(ar, i + "token_key_projection.weight");
        w.indexer.token_key_norm = load_bf16(ar, i + "token_key_norm.weight");
        w.indexer.key_value = load_f32(ar, i + "key_value_projection.weight");
        w.indexer.key_gate = load_f32(ar, i + "key_gate_projection.weight");
        w.indexer.ape = load_f32(ar, i + "intra_group_ape");
        w.indexer.key_norm = load_f32(ar, i + "key_norm.weight");
    }
    if (w.dense) {
        w.mlp = load_mlp(ar, p + "mlp.");
        w.mlp_norm = load_bf16(ar, p + "mlp.post_fc2_norm.weight");
    } else {
        Hy4RocmMoe& m = w.moe;
        m.router = load_bf16(ar, p + "mlp.gate.weight");
        m.router_bias = load_f32(ar, p + "mlp.gate.e_score_correction_bias");
        m.latent_down = load_linear(ar, p + "mlp.routed_expert_down_proj.weight");
        m.latent_up = load_linear(ar, p + "mlp.routed_expert_up_proj.weight");
        w.mlp = load_mlp(ar, p + "mlp.shared_experts.");
        w.mlp_norm = load_bf16(ar, p + "mlp.combine_output_norm.weight");
        Qwen4FitqPackedLayerExperts packed;
        hy4_fitq2::pack_moe_layer(ar, cfg, l, packed);
        for (auto& d : packed.descs) {
            d.gu_code_id = static_cast<uint32_t>(fitq2::FITQ2_CODE_TABLE[d.gu_code_id].code_id);
            d.dn_code_id = static_cast<uint32_t>(fitq2::FITQ2_CODE_TABLE[d.dn_code_id].code_id);
            if (!hy4_rocm::hy4_fitq2_expert_code(d.gu_code_id) || !hy4_rocm::hy4_fitq2_expert_code(d.dn_code_id)) {
                throw std::runtime_error("Hy4Flash ROCm: unsupported FITQ2 expert code in layer " + std::to_string(l));
            }
        }
        m.descs = upload(packed.descs.data(), packed.descs.size());
        m.gu_streams = upload(packed.gu_streams.data(), packed.gu_streams.size());
        m.gu_srow = upload(packed.gu_srow.data(), packed.gu_srow.size());
        m.gu_signs = upload(packed.gu_in_signs.data(), packed.gu_in_signs.size());
        m.dn_streams = upload(packed.dn_streams.data(), packed.dn_streams.size());
        m.dn_srow = upload(packed.dn_srow.data(), packed.dn_srow.size());
        m.dn_signs = upload(packed.dn_in_signs.data(), packed.dn_in_signs.size());
        m.gu_rot_in = packed.gu_rot_in;
        m.dn_rot_in = packed.dn_rot_in;
        std::vector<std::string> names;
        for (int e = 0; e < cfg.n_routed_experts; ++e) names.push_back(hy4_fitq2::expert_gate_up_name(l, e));
        evict_shards(ar, names);
    }
    if (cfg.engram_index_for_layer(l) < 0) return;

    const std::string e = p + "engram_layer.";
    Hy4RocmEngram& g = w.engram;
    std::vector<std::string> head_norms, proj, bias, key_norm, query_norm, scales;
    for (int k = 0; k < cfg.engram_total_heads(); ++k) {
        head_norms.push_back(e + "lookup_per_head_norms." + std::to_string(k) + ".weight");
    }
    for (int c = 0; c < cfg.hc_mult; ++c) {
        const std::string s = std::to_string(c);
        proj.push_back(e + "key_projs." + s + ".weight");
        bias.push_back(e + "key_projs." + s + ".bias");
        key_norm.push_back(e + "norm_key." + s + ".weight");
        query_norm.push_back(e + "norm_query." + s + ".weight");
        scales.push_back(e + "unified_per_hc_scales." + s);
    }
    proj.push_back(e + "value_proj.weight");
    bias.push_back(e + "value_proj.bias");
    g.head_norms = load_bf16_stack(ar, head_norms);
    g.proj = load_bf16_stack(ar, proj);
    g.proj_bias = load_bf16_stack(ar, bias);
    g.key_norm = load_bf16_stack(ar, key_norm);
    g.query_norm = load_bf16_stack(ar, query_norm);
    g.hc_scales = load_bf16_stack(ar, scales);
    g.pre_gamma = load_bf16(ar, e + "unified_pre_gamma");
    const auto table = hy4_fitq2::engram_table(ar.manifest(), cfg, l);
    std::vector<int32_t> map(ar.part_bytes(table.token_map, "data") / sizeof(int32_t));
    ar.read_part(table.token_map, "data", map.data(), map.size() * sizeof(int32_t));
    const int32_t pad_mapped = hy4_flash_ref::complete_engram_token_map(map, cfg.engram_pad_id, cfg.vocab_size);
    g.multipliers =
        hy4_flash_ref::engram_multipliers_for_map(cfg.engram_seed, l + 1, cfg.engram_max_ngram_size, map, cfg.vocab_size);
    if (engram_map_.empty()) {
        engram_map_ = std::move(map);
        engram_pad_mapped_ = pad_mapped;
    } else if (engram_map_ != map) {
        throw std::runtime_error("Hy4Flash: Engram layers use different token maps");
    }
    int64_t offset = 0;
    for (const auto& order : cfg.engram_layer_head_vocab_sizes.at(l + 1)) {
        for (const int64_t size : order) {
            g.primes.push_back(size);
            g.offsets.push_back(offset);
            offset += size;
        }
    }
}

void Hy4FlashModel::load_engram_table(const fitq2::Fitq2ModelArchive& ar, int l) {
    const auto table = hy4_fitq2::engram_table(ar.manifest(), cfg, l);
    Hy4RocmEngram& g = layers_[static_cast<size_t>(l)].engram;
    g.rows = table.rows;
    const size_t bytes = static_cast<size_t>(table.rows) * table.row_bytes;
    const size_t scale_bytes = static_cast<size_t>(table.rows) * sizeof(uint16_t);
    g.table = static_cast<uint8_t*>(table_alloc(bytes));
    g.table_scale = static_cast<uint16_t*>(table_alloc(scale_bytes));
    std::vector<uint8_t> piece(kTablePiece);
    const auto stream_in = [&](const std::string& name, uint8_t* dst, size_t total) {
        for (size_t at = 0u; at < total; at += piece.size()) {
            const size_t n = std::min(piece.size(), total - at);
            ar.read_part(name, "data", piece.data(), n, at);
            hy4_hip_check(hipMemcpy(dst + at, piece.data(), n, hipMemcpyHostToDevice), "engram_table");
            evict_shards(ar, {name});
        }
    };
    stream_in(table.qweight, g.table, bytes);
    stream_in(table.scales, reinterpret_cast<uint8_t*>(g.table_scale), scale_bytes);
    g.present = true;
}

void Hy4FlashModel::load_dfly(const fitq2::Fitq2ModelArchive& ar) {
    const std::string d = "model.dfly_layers.";
    for (int i = 0; i < dfly.cfg.num_hidden_layers; ++i) {
        const std::string p = d + std::to_string(i) + ".";
        dfly.attn.push_back(load_attention(ar, p, cfg.num_attention_heads));
        dfly.mlp.push_back(load_mlp(ar, p + "mlp."));
    }
    dfly.final_norm = load_bf16(ar, d + "final_norm.weight");
    const std::string f = d + "mtp_fusion.";
    dfly.enorm = load_bf16(ar, f + "enorm.weight");
    dfly.hnorm = load_bf16(ar, f + "hnorm.weight");
    dfly.eh_proj = load_bf16(ar, f + "eh_proj.weight");
    dfly.gate = load_bf16(ar, f + "gate");
    if (dfly.cfg.is_fuse012()) {
        dfly.gate1 = load_bf16(ar, f + "gate1");
        dfly.gate2 = load_bf16(ar, f + "gate2");
    }
    if (dfly.cfg.enable_logit_correction) {
        const std::string c = d + "logit_correction.";
        dfly.lc_hidden_norm = load_bf16(ar, c + "hidden_norm.weight");
        dfly.lc_embed_norm = load_bf16(ar, c + "embed_norm.weight");
        dfly.lc_gate = load_bf16(ar, c + "gate_proj.weight");
        dfly.lc_up = load_bf16(ar, c + "up_proj.weight");
        dfly.lc_down = load_bf16(ar, c + "down_proj.weight");
        dfly.lc_out = load_bf16(ar, c + "out_proj.weight");
        ar.read_exact_as_f32(c + "slot_scale", dfly.lc_slot_scale);
    }
    if (dfly.cfg.enable_confidence_head) {
        dfly.conf_w = load_bf16(ar, d + "confidence_head.proj.weight");
        dfly.conf_b = load_f32(ar, d + "confidence_head.proj.bias");
    }
    dfly.loaded = true;
}

void Hy4FlashModel::load_vision(const fitq2::Fitq2ModelArchive& ar) {
    for (const auto& spec : hy4_vision::required_tensors(vision.cfg)) {
        const auto& r = ar.require(spec.name);
        if (r.kind != fitq2::Fitq2Kind::Exact || r.shape != spec.shape) {
            throw std::runtime_error("Hy4Flash vision: unexpected storage for tensor " + spec.name);
        }
    }
    const auto pair = [&](const std::string& name, const Bf16*& w, const Bf16*& b) {
        w = load_bf16(ar, name + ".weight");
        b = load_bf16(ar, name + ".bias");
    };
    for (int l = 0; l < vision.cfg.layers; ++l) {
        const std::string p = "vit.layers." + std::to_string(l) + ".";
        hy4_rocm::Hy4VitBlock w{};
        pair(p + "input_layernorm", w.norm1_w, w.norm1_b);
        pair(p + "self_attn.q_proj", w.q_w, w.q_b);
        pair(p + "self_attn.k_proj", w.k_w, w.k_b);
        pair(p + "self_attn.v_proj", w.v_w, w.v_b);
        pair(p + "self_attn.o_proj", w.o_w, w.o_b);
        pair(p + "post_attention_layernorm", w.norm2_w, w.norm2_b);
        pair(p + "mlp.dense_h_to_4h", w.fc1_w, w.fc1_b);
        pair(p + "mlp.dense_4h_to_h", w.fc2_w, w.fc2_b);
        vision.blocks.push_back(w);
    }
    vision.patch_w = load_bf16(ar, "vit.embeddings.patch_embedding.weight");
    vision.patch_b = load_bf16(ar, "vit.embeddings.patch_embedding.bias");
    vision.position = load_bf16(ar, "vit.embeddings.position_embedding.weight");
    vision.merger_norm = load_bf16(ar, "vit.perceive.norm.weight");
    vision.proj0_w = load_bf16(ar, "vit.perceive.proj.0.weight");
    vision.proj0_b = load_bf16(ar, "vit.perceive.proj.0.bias");
    vision.proj2_w = load_bf16(ar, "vit.perceive.proj.2.weight");
    vision.proj2_b = load_bf16(ar, "vit.perceive.proj.2.bias");
    vision.newline = load_bf16(ar, "vit.perceive.image_newline");
    vision.loaded = true;
}

void Hy4FlashModel::layout_text(Bump& io, Bump& b) {
    const size_t T = static_cast<size_t>(max_chunk);
    const size_t R = static_cast<size_t>(kHy4RocmPackedRows);
    const size_t H = static_cast<size_t>(cfg.hidden_size);
    const size_t hc = static_cast<size_t>(cfg.hc_mult);
    const size_t V = static_cast<size_t>(cfg.vocab_size);
    const size_t heads = static_cast<size_t>(std::max(cfg.num_attention_heads, cfg.swa_num_attention_heads));
    const size_t rank = static_cast<size_t>(cfg.kv_lora_rank);
    const size_t stride = rank + static_cast<size_t>(cfg.qk_rope_head_dim);
    const size_t qk = static_cast<size_t>(cfg.qk_nope_head_dim + cfg.qk_rope_head_dim);
    const size_t v_all = heads * static_cast<size_t>(cfg.v_head_dim);
    const size_t inner = static_cast<size_t>(cfg.moe_intermediate_size);
    const size_t latent = static_cast<size_t>(cfg.routed_expert_hidden_size);
    const size_t top_e = static_cast<size_t>(cfg.num_experts_per_tok);
    const size_t dense = static_cast<size_t>(hy4_rocm::widest_mlp_row(cfg, dfly.cfg.intermediate_size));
    const size_t eg_heads = static_cast<size_t>(cfg.engram_total_heads());
    const size_t topk = static_cast<size_t>(cfg.compressed_indexer_candidate_topk);
    const size_t idx_dim = static_cast<size_t>(cfg.compressed_indexer_head_dim);
    const size_t idx_heads = static_cast<size_t>(cfg.compressed_indexer_num_attention_heads);

    io_.tokens = io.take<int32_t>(T);
    io_.pos = io.take<int32_t>(T);
    io_.slot = io.take<int32_t>(T);
    io_.thw = io.take<int32_t>(3u * T);
    io_.group_thw = io.take<int32_t>(3u * T);
    io_.iota = io.take<int32_t>(T);
    io_.zeros = io.take<int32_t>(T);
    io_.skip = io.take<uint8_t>(T);
    io_.hashes = io.take<int32_t>(cfg.engram_layer_ids.size() * T * eg_heads);
    io_.argmax = io.take<int32_t>(8u * R);
    io_.order = io.take<int32_t>(2u * R);
    io_.conf = io.take<float>(8u * R);
    io_.logits = io.take<float>(R * V);

    s_.ld_res = static_cast<uint32_t>(hy4_rocm::hy4_padded_row(hc * H));
    s_.hc_res = b.take<Bf16>(T * s_.ld_res);
    s_.hc_post = b.take<float>(T * hc);
    s_.h = b.take<Bf16>(T * H);
    s_.norm = b.take<Bf16>(T * H);
    s_.rot_h = b.take<float>(T * H);
    s_.rot = b.take<float>(T * std::max({v_all, dense, H}));
    s_.q_a = b.take<Bf16>(T * static_cast<size_t>(cfg.q_lora_rank));
    s_.q_b = b.take<Bf16>(T * hy4_rocm::hy4_padded_row(heads * qk));
    s_.kv_a = b.take<Bf16>(T * stride);
    s_.q_mla = b.take<Bf16>(T * heads * stride);
    s_.attn_lat = b.take<Bf16>(T * hy4_rocm::hy4_padded_row(heads * rank));
    s_.attn_v = b.take<Bf16>(T * hy4_rocm::hy4_padded_row(v_all));
    s_.attn_gate = b.take<Bf16>(T * hy4_rocm::hy4_padded_row(v_all));
    s_.sub_out = b.take<Bf16>(T * H);
    s_.idx_q = b.take<Bf16>(T * idx_heads * idx_dim);
    s_.idx_w = b.take<Bf16>(T * idx_heads);
    s_.idx_k = b.take<Bf16>(T * idx_dim);
    s_.topk = b.take<int32_t>(T * topk);
    s_.scores = b.take<float>(kHy4RocmScoreFloats);
    s_.run_keys_bytes = hy4_run_scratch_bytes(
        std::max(cfg.sliding_window + max_chunk + 15, cfg.compressed_indexer_candidate_topk), mla_dims(cfg.num_attention_heads, 1.0f));
    s_.run_keys = b.take<char>(s_.run_keys_bytes);
    const size_t lc_inter = static_cast<size_t>(dfly.cfg.logit_correction_intermediate_size);
    const size_t mlp_buf = std::max(T * dense, R * lc_inter);
    s_.mlp_gate = b.take<Bf16>(mlp_buf);
    s_.mlp_up = b.take<Bf16>(mlp_buf);
    s_.mlp_act = b.take<Bf16>(T * dense);
    s_.shared_out = b.take<Bf16>(T * H);
    s_.router = b.take<float>(T * static_cast<size_t>(cfg.n_routed_experts));
    s_.moe_ids = b.take<int32_t>(T * top_e);
    s_.moe_weights = b.take<float>(T * top_e);
    s_.latent = b.take<Bf16>(T * latent);
    s_.expert_act = b.take<Bf16>(T * top_e * inner);
    s_.act_rot = b.take<float>(T * top_e * (hy4_rocm::hy4_padded_row(inner) / 2u + 1u));
    s_.expert_out = b.take<Bf16>(T * top_e * latent);
    s_.engram_x = b.take<Bf16>(T * eg_heads * static_cast<size_t>(cfg.engram_head_dim()));
    s_.engram_proj = b.take<Bf16>(T * (hc + 1u) * H);
    if (draft_k <= 0) return;
    const size_t draft_layers = static_cast<size_t>(dfly.cfg.num_hidden_layers);
    s_.captured_topk = b.take<int32_t>(draft_layers * R * topk);
    s_.draft_kv = b.take<Bf16>(R * stride);
    s_.draft_view = b.take<hy4_rocm::Hy4KvView>(1u);
    s_.reuse = b.take<int32_t>(R * (topk + static_cast<size_t>(dfly.cfg.context_local_window) + R));
    s_.combined = b.take<Bf16>(R * 2u * H);
    s_.fused = b.take<Bf16>(R * H);
    s_.target = b.take<Bf16>(R * H);
    s_.prev_embed = b.take<Bf16>(R * H);
    s_.lc_act = b.take<Bf16>(R * 2u * static_cast<size_t>(dfly.cfg.logit_correction_intermediate_size));
    s_.lc_low = b.take<Bf16>(R * static_cast<size_t>(dfly.cfg.logit_correction_rank));
    s_.draft_logits = b.take<float>(R * V);
}

void Hy4FlashModel::layout_vision(Bump& b) {
    const auto& v = vision.cfg;
    const size_t patches = static_cast<size_t>(v.max_pixels / (static_cast<int64_t>(v.patch) * v.patch));
    vit_.patches = b.take<float>(patches * static_cast<size_t>(v.patch_dim()));
    vit_.positions = b.take<float>(patches * static_cast<size_t>(v.hidden));
    vit_.x = b.take<float>(patches * static_cast<size_t>(v.hidden));
    vit_.work = b.take<float>(hy4_rocm::hy4_vit_scratch_floats(
        static_cast<int>(patches), v.hidden, v.heads, v.intermediate, vit_tile_rows_));
}

void Hy4FlashModel::plan_runtime(const fitq2::Fitq2Manifest& manifest) {
    Bump io, text, tower;
    layout_text(io, text);
    if (vision.cfg.layers > 0) layout_vision(tower);
    scratch_bytes_ = std::max(text.used, tower.used);
    size_t free_bytes = 0u;
    size_t total = 0u;
    hy4_hip_check(hipMemGetInfo(&free_bytes, &total), "hipMemGetInfo");
    hy4_fitq2::MemoryRequest request;
    request.kv_bytes_per_slot = cfg.kv_cache_bytes_per_slot(max_seq_len, max_chunk, kv_fp8);
    request.slots = max_slots;
    request.usable_bytes = free_bytes;
    request.load_dfly = draft_k > 0;
    const auto widen = [&](const std::string& name) {
        const auto& r = hy4_fitq2::require_record(manifest, name);
        const size_t wide = static_cast<size_t>(r.shape.at(0) * r.shape.at(1)) * sizeof(Bf16);
        const size_t packed = hy4_fitq2::record_payload_bytes(r);
        if (wide > packed) request.widened_bytes += wide - packed;
    };
    for (int l = 0; l < cfg.num_hidden_layers; ++l) widen("model.layers." + std::to_string(l) + ".self_attn.kv_b_proj.weight");
    for (int l = 0; draft_k > 0 && l < dfly.cfg.num_hidden_layers; ++l) {
        widen("model.dfly_layers." + std::to_string(l) + ".self_attn.kv_b_proj.weight");
    }
    const auto weights = hy4_fitq2::count_weight_bytes(manifest);
    const auto plan = hy4_fitq2::plan_memory(weights, request);
    fprintf(stderr,
            "[hy4_flash] memory plan: weights %.2f + KV %.2f (%d x %d) = %.2f GiB for %.2f GiB of free VRAM; scratch %.2f GiB in GTT\n",
            static_cast<double>(plan.weights) / kGiB, static_cast<double>(plan.kv) / kGiB, max_slots, max_seq_len,
            static_cast<double>(plan.resident) / kGiB, static_cast<double>(free_bytes) / kGiB,
            static_cast<double>(scratch_bytes_ + io.used) / kGiB);
    if (plan.resident > free_bytes + weights.engram_tables) {
        throw std::runtime_error("Hy4Flash: the model and its KV cache do not fit; lower --max-seq-len or --max-slots");
    }
    scratch_in_vram_ = free_bytes > plan.resident + scratch_bytes_ + kVramReserve;
    std::vector<size_t> tables;
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        if (cfg.engram_index_for_layer(l) < 0) continue;
        const auto table = hy4_fitq2::engram_table(manifest, cfg, l);
        tables.push_back(static_cast<size_t>(table.rows) * table.row_bytes);
        tables.push_back(static_cast<size_t>(table.rows) * sizeof(uint16_t));
    }
    const size_t others = plan.resident - weights.engram_tables;
    const size_t table_vram = free_bytes > others ? free_bytes - others : 0u;
    std::vector<size_t> expert_bytes(static_cast<size_t>(cfg.num_hidden_layers));
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        if (cfg.is_dense_layer(l)) continue;
        for (int e = 0; e < cfg.n_routed_experts; ++e) {
            for (const auto& name : {hy4_fitq2::expert_gate_up_name(l, e), hy4_fitq2::expert_down_name(l, e)}) {
                expert_bytes[static_cast<size_t>(l)] += hy4_fitq2::record_payload_bytes(hy4_fitq2::require_record(manifest, name));
            }
        }
    }
    const size_t weight_buffers = std::max(2u * weights.embed, *std::max_element(expert_bytes.begin(), expert_bytes.end()));
    const size_t table_phase = hy4_rocm::host_table_bytes(tables, table_vram, kVramReserve) + kTablePiece;
    hy4_rocm::check_host_memory(scratch_bytes_ + io.used + std::max(weight_buffers, table_phase), read_mem_available_bytes());
}

void Hy4FlashModel::allocate_runtime() {
    Bump io, scratch;
    layout_text(io, scratch);
    io = Bump{static_cast<char*>(gtt_alloc(io.used))};
    scratch_base_ = static_cast<char*>(scratch_in_vram_ ? vram_alloc(scratch_bytes_) : gtt_alloc(scratch_bytes_));
    scratch = Bump{scratch_base_};
    layout_text(io, scratch);
    if (vision.cfg.layers > 0) {
        Bump tower{scratch_base_};
        layout_vision(tower);
    }
    for (int i = 0; i < max_chunk; ++i) {
        io_.iota[i] = i;
        io_.zeros[i] = 0;
    }

    const size_t stride = static_cast<size_t>(cfg.kv_lora_rank + cfg.qk_rope_head_dim);
    const size_t idx_dim = static_cast<size_t>(cfg.compressed_indexer_head_dim);
    const int ratio = cfg.compressed_indexer_compress_ratio;
    const int token_cap = cfg.idx_token_k_capacity(max_seq_len, max_chunk);
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        const int cap = cfg.kv_cache_capacity(l, max_seq_len, max_chunk);
        const size_t rows = static_cast<size_t>(cap);
        std::vector<hy4_rocm::Hy4KvView> kv(static_cast<size_t>(max_slots));
        std::vector<hy4_rocm::Hy4IndexView> index(static_cast<size_t>(max_slots));
        for (int s = 0; s < max_slots; ++s) {
            auto& view = kv[static_cast<size_t>(s)];
            view.cap = cap < max_seq_len ? cap : 0;
            if (fp8_layer(l)) {
                view.fp8 = static_cast<uint8_t*>(vram_alloc(rows * stride));
                view.scale = static_cast<float*>(vram_alloc(rows * 2u * sizeof(float)));
            } else {
                view.bf16 = static_cast<Bf16*>(vram_alloc(rows * stride * sizeof(Bf16)));
            }
            if (cfg.is_swa_layer(l)) continue;
            auto& idx = index[static_cast<size_t>(s)];
            idx.token_k = static_cast<Bf16*>(vram_alloc(static_cast<size_t>(token_cap) * idx_dim * sizeof(Bf16)));
            idx.token_cap = token_cap < max_seq_len ? token_cap : 0;
            idx.pool_k = static_cast<Bf16*>(vram_alloc(
                static_cast<size_t>((max_seq_len + ratio - 1) / ratio) * idx_dim * sizeof(Bf16)));
        }
        kv_views_.push_back(upload(kv.data(), kv.size()));
        index_views_.push_back(upload(index.data(), index.size()));
        host_kv_views_.push_back(std::move(kv));
        host_index_views_.push_back(std::move(index));
    }

    slots_.resize(static_cast<size_t>(max_slots));
    if (draft_k <= 0) return;
    for (auto& slot : slots_) {
        slot.target_hidden = static_cast<Bf16*>(vram_alloc(static_cast<size_t>(cfg.hidden_size) * sizeof(Bf16)));
        hy4_hip_check(hipMemset(slot.target_hidden, 0, static_cast<size_t>(cfg.hidden_size) * sizeof(Bf16)), "target_hidden");
        for (int i = 0; i < dfly.cfg.num_hidden_layers; ++i) {
            slot.target_topk.push_back(static_cast<int32_t*>(
                vram_alloc(static_cast<size_t>(cfg.compressed_indexer_candidate_topk) * sizeof(int32_t))));
        }
    }
    const hy4_rocm::Hy4KvView dv{s_.draft_kv, nullptr, nullptr, 0};
    hy4_hip_check(hipMemcpy(s_.draft_view, &dv, sizeof(dv), hipMemcpyHostToDevice), "draft view");
}

void Hy4FlashModel::load(const std::string& model_path, int max_seq, int max_chunk_in, int n_slots) {
    const auto t0 = std::chrono::steady_clock::now();
    model_dir_ = model_path;
    if (tp_size > 1) throw std::runtime_error("Hy4Flash ROCm: tensor parallelism is not supported");
    int device = 0;
    hipDeviceProp_t properties{};
    hy4_hip_check(hipGetDevice(&device), "hipGetDevice");
    hy4_hip_check(hipGetDeviceProperties(&properties, device), "hipGetDeviceProperties");
    hy4_rocm::check_device(properties.gcnArchName, properties.warpSize);
    cfg = Hy4FlashConfig::load(model_path);
    if (cfg.quant_method != Hy4FlashQuantMethod::Fitq2) {
        throw std::runtime_error("Hy4Flash ROCm: only FITQ 2.0 checkpoints are supported");
    }
    hy4_rocm::check_text_geometry(cfg);
    max_seq_len = max_seq;
    max_slots = std::max(1, n_slots);
    max_chunk = std::max(kHy4RocmPackedRows, max_chunk_in);
    max_batch_tokens = max_chunk;
    num_kv_blocks = max_slots * ((max_seq_len + kKvBlockSize - 1) / kKvBlockSize);
    num_snapshots = 0;
    if (draft_k > 0) {
        dfly.cfg = Hy4FlashDFlyConfig::load(model_path, cfg);
        if (!dfly.cfg.enabled()) fprintf(stderr, "[hy4_flash] checkpoint has no DFly2.1 drafter; disabling --draft-k\n");
        draft_k = std::min(draft_k, dfly.cfg.max_speculative_tokens());
        if (draft_k > 0 && (dfly.cfg.has_own_lm_head || dfly.cfg.target_index_topk != cfg.compressed_indexer_candidate_topk)) {
            throw std::runtime_error("Hy4Flash ROCm: unsupported DFly2.1 configuration");
        }
    }
    fitq2::Fitq2ModelArchive ar;
    ar.open(model_path);
    hy4_fitq2::validate_layout(ar.manifest(), cfg, draft_k > 0 ? dfly.cfg : Hy4FlashDFlyConfig{});
    hy4_rocm::check_payloads(ar, draft_k > 0);
    const json::Value root = read_json(std::filesystem::path(model_path) / "config.json");
    vision.cfg.layers = 0;
    if (root.contains("vision_config") && root["vision_config"].is_object()) {
        vision.cfg = hy4_vision::parse_config(root, read_json(std::filesystem::path(model_path) / "processor_config.json"));
        hy4_rocm::check_vision_geometry(vision.cfg, cfg.hidden_size);
    }

    hy4_hip_check(hipStreamCreate(&stream_), "hipStreamCreate");
    hy4_hip_check(hipStreamCreateWithFlags(&aux_stream_, hipStreamNonBlocking), "hipStreamCreateWithFlags");
    hy4_hip_check(hipEventCreateWithFlags(&fork_ev_, hipEventDisableTiming), "hipEventCreateWithFlags");
    hy4_hip_check(hipEventCreateWithFlags(&join_ev_, hipEventDisableTiming), "hipEventCreateWithFlags");
    plan_runtime(ar.manifest());
    allocate_runtime();
    embed_ = load_bf16(ar, "model.embed_tokens.weight");
    hc_head_ = {
        load_f32(ar, "model.hc_head.hc_head_fn"), load_f32(ar, "model.hc_head.hc_head_scale"),
        load_f32(ar, "model.hc_head.hc_head_base")};
    final_norm_ = load_bf16(ar, "model.norm.weight");
    lm_head_ = load_linear(ar, "lm_head.weight");
    layers_.resize(static_cast<size_t>(cfg.num_hidden_layers));
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        load_layer(ar, l);
        if ((l + 1) % 7 == 0) fprintf(stderr, "[hy4_flash] loaded layer %d/%d\n", l + 1, cfg.num_hidden_layers);
    }
    if (draft_k > 0) load_dfly(ar);
    if (vision.cfg.layers > 0) load_vision(ar);
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        if (cfg.engram_index_for_layer(l) >= 0) load_engram_table(ar, l);
    }
    size_t free_bytes = 0u;
    size_t total = 0u;
    hy4_hip_check(hipMemGetInfo(&free_bytes, &total), "hipMemGetInfo");
    fprintf(stderr,
            "[hy4_flash] ready in %.1f s: VRAM %.2f GiB (%.2f free), GTT %.2f GiB, slots=%d seq=%d chunk=%d kv=%s dfly_k=%d vision=%s\n",
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(),
            static_cast<double>(vram_bytes_) / kGiB, static_cast<double>(free_bytes) / kGiB,
            static_cast<double>(gtt_bytes_) / kGiB, max_slots, max_seq_len, max_chunk, kv_fp8 ? "fp8" : "bf16", draft_k,
            vision.loaded ? "on" : "off");
}

}
