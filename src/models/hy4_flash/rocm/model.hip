#include "models/hy4_flash/rocm/model.hpp"
#include "models/hy4_flash/slot_state_format.hpp"
#include "hicache_policy.hpp"
#include "models/hy4_flash/dfly_reference.hpp"
#include "models/hy4_flash/rocm/load_checks.hpp"
#include "rocm/kernels_fitq.hpp"
#include "rocm/quant_skeleton.hpp"
#include "sampling.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace ink {

using namespace hy4_rocm;
using hy4_flash_batch::RowPlan;

namespace {

constexpr size_t kCachedImages = 8u;

bool profile_requested() {
    static const bool on = [] {
        const char* v = std::getenv("WARPGRID_HY4_PROFILE");
        return v != nullptr && v[0] == '1';
    }();
    return on;
}

bool graph_disabled() {
    static const bool off = [] {
        const char* v = std::getenv("WARPGRID_HY4_NO_GRAPH");
        return v != nullptr && v[0] == '1';
    }();
    return off;
}

int bucket_keys(int n, int limit) {
    int b = 128;
    while (b < n && b < limit) b <<= 1;
    return std::min(b, limit);
}

double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

}

void Hy4FlashModel::destroy_graphs() {
    for (auto& [_, g] : forward_graphs_) {
        if (g != nullptr) (void)hipGraphExecDestroy(g);
    }
    forward_graphs_.clear();
    for (auto& [_, g] : draft_graphs_) {
        if (g != nullptr) (void)hipGraphExecDestroy(g);
    }
    draft_graphs_.clear();
}

void Hy4FlashModel::sync() {
    hy4_hip_check(hipStreamSynchronize(stream_), "stream");
}

void Hy4FlashModel::mark(const char* stage) {
    if (!profile_stages && !profile_requested()) return;
    sync();
    const double t = now_ms();
    if (stage != nullptr) {
        Stage& s = stages_[stage];
        s.ms += t - stage_mark_;
        ++s.count;
    }
    stage_mark_ = t;
}

Hy4StageHook Hy4FlashModel::stage_hook() {
    if (!profile_stages && !profile_requested()) return {};
    return {[](void* self, const char* stage) { static_cast<Hy4FlashModel*>(self)->mark(stage); }, this};
}

void Hy4FlashModel::reset_profile() {
    stages_.clear();
    profiled_rows_ = 0;
}

void Hy4FlashModel::print_profile() const {
    std::vector<std::pair<std::string, Stage>> order(stages_.begin(), stages_.end());
    std::sort(order.begin(), order.end(), [](const auto& a, const auto& b) { return a.second.ms > b.second.ms; });
    double total = 0.0;
    for (const auto& [name, s] : order) total += s.ms;
    fprintf(stderr, "[hy4_flash profile] %ld rows in %.2f ms, %.1f rows/s with a wait after every stage\n", profiled_rows_, total,
            1000.0 * static_cast<double>(profiled_rows_) / std::max(total, 1e-9));
    for (const auto& [name, s] : order) {
        fprintf(stderr, "[hy4_flash profile] %-14s %10.2f ms %5.1f%% (%d)\n", name.c_str(), s.ms, 100.0 * s.ms / std::max(total, 1e-9), s.count);
    }
}

void Hy4FlashModel::check_slot(int slot_id) const {
    if (slot_id < 0 || slot_id >= max_slots) throw std::runtime_error("Hy4Flash: slot out of range");
}

void Hy4FlashModel::reset_cache(int slot_id) {
    check_slot(slot_id);
    Hy4RocmSlot& slot = slots_[static_cast<size_t>(slot_id)];
    slot.tokens.clear();
    slot.target_topk_len = 0;
    clear_slot_vision(slot_id);
}

void Hy4FlashModel::fill_runtime_profile(RuntimeProfile& p) const {
    p.kv_format = kv_fp8 ? "FP8" : "BF16";
    p.weight_format = "FITQ2";
    p.prefix_snapshots = num_snapshots;
    p.ssd_cache_enabled = ssd_cache_enabled();
}

bool Hy4FlashModel::supports_slot_state_spill() const {
    return tp_size == 1 && !layers_.empty() && !slots_.empty() &&
           host_kv_views_.size() == (size_t)cfg.num_hidden_layers;
}

uint64_t Hy4FlashModel::slot_state_fingerprint() const {
    Sha256Hasher sha;
    const char* tag = "hy4_flash_rocm_slot_v1";
    sha.update(tag, std::strlen(tag));
    if (!model_dir_.empty()) hicache_hash_checkpoint_files(sha, model_dir_);
    const uint64_t meta[] = {
        (uint64_t)cfg.vocab_size,
        (uint64_t)cfg.hidden_size,
        (uint64_t)cfg.num_hidden_layers,
        (uint64_t)cfg.kv_lora_rank,
        (uint64_t)cfg.qk_rope_head_dim,
        (uint64_t)cfg.sliding_window,
        (uint64_t)cfg.compressed_indexer_head_dim,
        (uint64_t)cfg.compressed_indexer_compress_ratio,
        (uint64_t)(kv_fp8 ? 1u : 0u),
    };
    sha.update(meta, sizeof(meta));
    return sha.finalize_u64();
}

bool Hy4FlashModel::export_slot_state(int slot_id, int valid_len, std::vector<uint8_t>& out) {
    if (!supports_slot_state_spill() || slot_id < 0 || slot_id >= max_slots ||
        valid_len <= 0 || valid_len > max_seq_len) {
        return false;
    }
    const int ratio = cfg.compressed_indexer_compress_ratio;
    const int token_cap = cfg.idx_token_k_capacity(max_seq_len, max_chunk);
    const int max_groups = (max_seq_len + ratio - 1) / ratio;
    Hy4SlotStateLayout lay{};
    lay.num_layers = cfg.num_hidden_layers;
    lay.kv_stride = cfg.kv_lora_rank + cfg.qk_rope_head_dim;
    lay.sliding_window = cfg.sliding_window;
    lay.max_seq_len = max_seq_len;
    lay.idx_dim = cfg.compressed_indexer_head_dim;
    lay.idx_compress_ratio = ratio;
    lay.idx_token_cap = token_cap;
    lay.idx_pool_cap = std::max(1, max_groups);
    lay.layer_is_swa.resize((size_t)lay.num_layers);
    lay.layer_is_fp8.resize((size_t)lay.num_layers);
    lay.layer_kv_cap.resize((size_t)lay.num_layers);
    for (int l = 0; l < lay.num_layers; ++l) {
        lay.layer_is_swa[(size_t)l] = cfg.is_swa_layer(l);
        lay.layer_is_fp8[(size_t)l] = fp8_layer(l);
        lay.layer_kv_cap[(size_t)l] = cfg.kv_cache_capacity(l, max_seq_len, max_chunk);
    }
    const size_t total = hy4_slot_state_compute_bytes(lay, valid_len);
    if (total == 0) return false;

    hy4_hip_check(hipStreamSynchronize(stream_), "hy4_rocm_export_sync");
    const auto& sl = slots_[(size_t)slot_id];

    Hy4SlotStateHeader hdr{};
    hdr.valid_len = (uint32_t)valid_len;
    hdr.num_layers = (uint32_t)lay.num_layers;
    hdr.kv_stride = (uint32_t)lay.kv_stride;
    hdr.sliding_window = (uint32_t)lay.sliding_window;
    hdr.idx_dim = (uint32_t)lay.idx_dim;
    hdr.idx_compress_ratio = (uint32_t)lay.idx_compress_ratio;
    hdr.idx_token_cap = (uint32_t)lay.idx_token_cap;
    hdr.fp8_layer_mask = hy4_fp8_layer_mask(lay);

    out.resize(total);
    size_t off = 0;
    std::memcpy(out.data() + off, &hdr, sizeof(hdr));
    off += sizeof(hdr);

    const size_t copy_toks = std::min(sl.tokens.size(), (size_t)valid_len);
    if (copy_toks > 0) std::memcpy(out.data() + off, sl.tokens.data(), copy_toks * sizeof(int32_t));
    if (copy_toks < (size_t)valid_len) {
        std::memset(out.data() + off + copy_toks * sizeof(int32_t), 0, ((size_t)valid_len - copy_toks) * sizeof(int32_t));
    }
    off += (size_t)valid_len * sizeof(int32_t);

    auto copy_ring_d2h = [&](const void* dev_base, size_t start_pos, size_t count, size_t cap, size_t row_bytes) {
        if (count == 0 || row_bytes == 0 || cap == 0) return;
        const uint8_t* p = reinterpret_cast<const uint8_t*>(dev_base);
        const size_t r0 = start_pos % cap;
        const size_t first = std::min(count, cap - r0);
        hy4_hip_check(hipMemcpy(out.data() + off, p + r0 * row_bytes, first * row_bytes, hipMemcpyDeviceToHost), "hy4_rocm_exp_a");
        off += first * row_bytes;
        if (first < count) {
            const size_t rem = count - first;
            hy4_hip_check(hipMemcpy(out.data() + off, p, rem * row_bytes, hipMemcpyDeviceToHost), "hy4_rocm_exp_b");
            off += rem * row_bytes;
        }
    };

    const size_t bf16_row = (size_t)lay.kv_stride * sizeof(uint16_t);
    const size_t fp8_row = (size_t)lay.kv_stride * sizeof(uint8_t);
    const size_t sc_row = 2u * sizeof(float);
    const size_t idx_row = (size_t)lay.idx_dim * sizeof(uint16_t);
    const size_t tok_rows = (lay.idx_token_cap > 0) ? (size_t)std::min(valid_len, lay.idx_token_cap) : 0u;
    const size_t tok_start = (size_t)valid_len - tok_rows;
    const size_t n_pools = std::min((size_t)lay.idx_pool_cap, (size_t)(valid_len / lay.idx_compress_ratio));

    for (int l = 0; l < lay.num_layers; ++l) {
        const auto& kv = host_kv_views_[(size_t)l][(size_t)slot_id];
        const size_t cap = (size_t)lay.layer_kv_cap[(size_t)l];
        uint32_t start = 0u, rows = (uint32_t)valid_len;
        if (lay.layer_is_swa[(size_t)l]) {
            hy4_slot_window(lay.sliding_window, lay.layer_kv_cap[(size_t)l], valid_len, start, rows);
        }
        if (lay.layer_is_fp8[(size_t)l]) {
            copy_ring_d2h(kv.fp8, start, rows, cap, fp8_row);
            copy_ring_d2h(kv.scale, start, rows, cap, sc_row);
        } else {
            copy_ring_d2h(kv.bf16, start, rows, cap, bf16_row);
        }
        if (!lay.layer_is_swa[(size_t)l]) {
            const auto& idx = host_index_views_[(size_t)l][(size_t)slot_id];
            if (tok_rows > 0) {
                copy_ring_d2h(idx.token_k, tok_start, tok_rows, (size_t)lay.idx_token_cap, idx_row);
            }
            if (n_pools > 0) {
                hy4_hip_check(hipMemcpy(out.data() + off, idx.pool_k, n_pools * idx_row, hipMemcpyDeviceToHost), "hy4_rocm_exp_pool");
                off += n_pools * idx_row;
            }
        }
    }
    return off == total;
}

bool Hy4FlashModel::import_slot_state(int slot_id, int valid_len, const std::vector<uint8_t>& in) {
    if (!supports_slot_state_spill() || slot_id < 0 || slot_id >= max_slots ||
        valid_len <= 0 || valid_len > max_seq_len) {
        return false;
    }
    const int ratio = cfg.compressed_indexer_compress_ratio;
    const int token_cap = cfg.idx_token_k_capacity(max_seq_len, max_chunk);
    const int max_groups = (max_seq_len + ratio - 1) / ratio;
    Hy4SlotStateLayout lay{};
    lay.num_layers = cfg.num_hidden_layers;
    lay.kv_stride = cfg.kv_lora_rank + cfg.qk_rope_head_dim;
    lay.sliding_window = cfg.sliding_window;
    lay.max_seq_len = max_seq_len;
    lay.idx_dim = cfg.compressed_indexer_head_dim;
    lay.idx_compress_ratio = ratio;
    lay.idx_token_cap = token_cap;
    lay.idx_pool_cap = std::max(1, max_groups);
    lay.layer_is_swa.resize((size_t)lay.num_layers);
    lay.layer_is_fp8.resize((size_t)lay.num_layers);
    lay.layer_kv_cap.resize((size_t)lay.num_layers);
    for (int l = 0; l < lay.num_layers; ++l) {
        lay.layer_is_swa[(size_t)l] = cfg.is_swa_layer(l);
        lay.layer_is_fp8[(size_t)l] = fp8_layer(l);
        lay.layer_kv_cap[(size_t)l] = cfg.kv_cache_capacity(l, max_seq_len, max_chunk);
    }
    if (!hy4_validate_slot_state(lay, valid_len, in)) return false;

    hy4_hip_check(hipStreamSynchronize(stream_), "hy4_rocm_import_sync");
    auto& sl = slots_[(size_t)slot_id];
    size_t off = sizeof(Hy4SlotStateHeader);
    sl.tokens.resize((size_t)valid_len);
    std::memcpy(sl.tokens.data(), in.data() + off, (size_t)valid_len * sizeof(int32_t));
    off += (size_t)valid_len * sizeof(int32_t);

    auto copy_ring_h2d = [&](void* dev_base, size_t start_pos, size_t count, size_t cap, size_t row_bytes) {
        if (count == 0 || row_bytes == 0 || cap == 0) return;
        uint8_t* p = reinterpret_cast<uint8_t*>(dev_base);
        const size_t r0 = start_pos % cap;
        const size_t first = std::min(count, cap - r0);
        hy4_hip_check(hipMemcpyAsync(p + r0 * row_bytes, in.data() + off, first * row_bytes, hipMemcpyHostToDevice, stream_), "hy4_rocm_imp_a");
        off += first * row_bytes;
        if (first < count) {
            const size_t rem = count - first;
            hy4_hip_check(hipMemcpyAsync(p, in.data() + off, rem * row_bytes, hipMemcpyHostToDevice, stream_), "hy4_rocm_imp_b");
            off += rem * row_bytes;
        }
    };

    const size_t bf16_row = (size_t)lay.kv_stride * sizeof(uint16_t);
    const size_t fp8_row = (size_t)lay.kv_stride * sizeof(uint8_t);
    const size_t sc_row = 2u * sizeof(float);
    const size_t idx_row = (size_t)lay.idx_dim * sizeof(uint16_t);
    const size_t tok_rows = (lay.idx_token_cap > 0) ? (size_t)std::min(valid_len, lay.idx_token_cap) : 0u;
    const size_t tok_start = (size_t)valid_len - tok_rows;
    const size_t n_pools = std::min((size_t)lay.idx_pool_cap, (size_t)(valid_len / lay.idx_compress_ratio));

    for (int l = 0; l < lay.num_layers; ++l) {
        const auto& kv = host_kv_views_[(size_t)l][(size_t)slot_id];
        const size_t cap = (size_t)lay.layer_kv_cap[(size_t)l];
        uint32_t start = 0u, rows = (uint32_t)valid_len;
        if (lay.layer_is_swa[(size_t)l]) {
            hy4_slot_window(lay.sliding_window, lay.layer_kv_cap[(size_t)l], valid_len, start, rows);
        }
        if (lay.layer_is_fp8[(size_t)l]) {
            copy_ring_h2d(kv.fp8, start, rows, cap, fp8_row);
            copy_ring_h2d(kv.scale, start, rows, cap, sc_row);
        } else {
            copy_ring_h2d(kv.bf16, start, rows, cap, bf16_row);
        }
        if (!lay.layer_is_swa[(size_t)l]) {
            const auto& idx = host_index_views_[(size_t)l][(size_t)slot_id];
            if (tok_rows > 0) {
                copy_ring_h2d(idx.token_k, tok_start, tok_rows, (size_t)lay.idx_token_cap, idx_row);
            }
            if (n_pools > 0) {
                hy4_hip_check(hipMemcpyAsync(idx.pool_k, in.data() + off, n_pools * idx_row, hipMemcpyHostToDevice, stream_), "hy4_rocm_imp_pool");
                off += n_pools * idx_row;
            }
        }
    }
    hy4_hip_check(hipStreamSynchronize(stream_), "hy4_rocm_import_done");
    sl.target_topk_len = 0;
    clear_slot_vision(slot_id);
    return off == in.size();
}

void Hy4FlashModel::clear_slot_vision(int slot_id) {
    check_slot(slot_id);
    Hy4RocmSlot& slot = slots_[static_cast<size_t>(slot_id)];
    slot.thw.clear();
    slot.rope_delta = 0;
    slot.spans.clear();
    slot.images.clear();
}

bool Hy4FlashModel::preprocess_images(const json::Value& req, std::vector<PreprocessedImage>& images) const {
    return hy4_rocm::preprocess_images(req, vision.cfg, vision.loaded, images);
}

void Hy4FlashModel::prepare_slot_mrope(
    int slot_id, const std::vector<PreprocessedImage>& images, const std::vector<int32_t>& prompt_ids, int32_t) {
    clear_slot_vision(slot_id);
    if (images.empty()) return;
    Hy4RocmSlot& slot = slots_[static_cast<size_t>(slot_id)];
    const auto spans = hy4_vision::find_spans(prompt_ids, images, vision.cfg);
    auto rope = hy4_vision::build_rope_positions(static_cast<int>(prompt_ids.size()), spans, images);
    slot.thw = std::move(rope.thw);
    slot.rope_delta = rope.delta;
}

void Hy4FlashModel::prepare_slot_vision(
    int slot_id, const std::vector<PreprocessedImage>& images, const std::vector<int32_t>& prompt_ids,
    int32_t image_token_id) {
    prepare_slot_mrope(slot_id, images, prompt_ids, image_token_id);
    if (images.empty()) return;
    if (!vision.loaded) throw std::runtime_error("Hy4Flash: the checkpoint has no vision tower");
    Hy4RocmSlot& slot = slots_[static_cast<size_t>(slot_id)];
    for (const auto& image : images) slot.images.push_back(encode_image(image));
    slot.spans = hy4_vision::find_spans(prompt_ids, images, vision.cfg);
}

std::shared_ptr<Hy4RocmImage> Hy4FlashModel::encode_image(const PreprocessedImage& image) {
    const auto hit = std::find_if(image_cache_.begin(), image_cache_.end(), [&](const auto& e) {
        return image.content_hash != 0u && e->hash == image.content_hash && e->tokens == image.num_tokens();
    });
    if (hit != image_cache_.end()) {
        std::rotate(image_cache_.begin(), hit, hit + 1);
        return image_cache_.front();
    }
    const auto& v = vision.cfg;
    const int rows = image.vit_grid_h;
    const int cols = image.vit_grid_w;
    const int N = rows * cols;
    if (static_cast<int64_t>(N) * v.patch * v.patch > v.max_pixels || image.num_tokens() != rows / 2 * (cols / 2 + 1) ||
        image.patches_f32.size() != static_cast<size_t>(N) * static_cast<size_t>(v.patch_dim())) {
        throw std::runtime_error("Hy4Flash vision: unexpected patch grid");
    }
    sync();
    mark(nullptr);
    auto out = std::make_shared<Hy4RocmImage>();
    out->hash = image.content_hash;
    out->tokens = image.num_tokens();
    void* p = nullptr;
    const size_t bytes = static_cast<size_t>(out->tokens) * static_cast<size_t>(v.out_hidden) * sizeof(Bf16);
    hy4_hip_check(hipHostMalloc(&p, bytes, hipHostMallocMapped | hipHostMallocNonCoherent), "image rows");
    out->rows = static_cast<Bf16*>(p);
    hy4_hip_check(
        hipMemcpyAsync(vit_.patches, image.patches_f32.data(), image.patches_f32.size() * sizeof(float), hipMemcpyHostToDevice, stream_),
        "image patches");
    launch_hy4_vit_positions(vision.position, vit_.positions, v.position_edge, rows, cols, v.hidden, stream_);
    launch_hy4_vit_embed(vit_.patches, vision.patch_w, vision.patch_b, vit_.positions, vit_.x, N, v.patch_dim(), v.hidden, stream_);
    for (const auto& block : vision.blocks) {
        launch_hy4_vit_block(block, vit_.x, vit_.work, N, v.hidden, v.heads, v.intermediate, vit_tile_rows_, v.norm_eps, stream_);
    }
    launch_hy4_vit_merge(
        vit_.x, vision.merger_norm, vision.proj0_w, vision.proj0_b, vision.proj2_w, vision.proj2_b, vision.newline, vit_.work,
        out->rows, rows, cols, v.hidden, v.out_hidden, v.norm_eps, stream_);
    sync();
    mark("vision");
    image_cache_.insert(image_cache_.begin(), out);
    if (image_cache_.size() > kCachedImages) image_cache_.pop_back();
    return out;
}

Hy4MlaDims Hy4FlashModel::mla_dims(int heads, float theta) const {
    Hy4MlaDims d;
    d.heads = heads;
    d.qk_nope = cfg.qk_nope_head_dim;
    d.rope_dim = cfg.qk_rope_head_dim;
    d.v_dim = cfg.v_head_dim;
    d.kv_rank = cfg.kv_lora_rank;
    d.rope_theta = theta;
    d.eps = cfg.rms_norm_eps;
    const size_t h = static_cast<size_t>(heads);
    d.ld_q = static_cast<uint32_t>(hy4_padded_row(h * static_cast<size_t>(d.qk_nope + d.rope_dim)));
    d.ld_lat = static_cast<uint32_t>(hy4_padded_row(h * static_cast<size_t>(d.kv_rank)));
    d.ld_v = static_cast<uint32_t>(hy4_padded_row(h * static_cast<size_t>(d.v_dim)));
    return d;
}

void Hy4FlashModel::linear(const Hy4RocmLinear& w, const Bf16* x, int T, Bf16* y_bf16, float* y_f32, uint32_t ldx, uint32_t ldy) {
    launch_hy4_fitq2_linear(
        x, w.streams, w.srow, w.signs, s_.rot, y_bf16, y_f32, static_cast<uint32_t>(T), static_cast<uint32_t>(w.rows),
        static_cast<uint32_t>(w.cols), w.code_id, w.unit, w.centre, w.rot_in, false, stream_, ldx, ldy);
}

void Hy4FlashModel::linear_norm(const Hy4RocmLinear& w, int T, Bf16* y, uint32_t ldy) {
    launch_hy4_fitq2_linear(
        s_.norm, w.streams, w.srow, w.signs, s_.rot_h, y, nullptr, static_cast<uint32_t>(T), static_cast<uint32_t>(w.rows),
        static_cast<uint32_t>(w.cols), w.code_id, w.unit, w.centre, w.rot_in,
        w.signs != nullptr && rotated_signs_ == w.signs, stream_, 0u, ldy);
    rotated_signs_ = w.signs;
}

void Hy4FlashModel::write_rope(int slot_id, int pos, int32_t* thw) const {
    const Hy4RocmSlot& slot = slots_[static_cast<size_t>(slot_id)];
    const size_t at = 3u * static_cast<size_t>(pos);
    for (size_t axis = 0u; axis < 3u; ++axis) {
        thw[axis] = at < slot.thw.size() ? slot.thw[at + axis] : pos + slot.rope_delta;
    }
}

void Hy4FlashModel::write_rows(const RowPlan& plan) {
    const int R = cfg.compressed_indexer_compress_ratio;
    const size_t heads = static_cast<size_t>(cfg.engram_total_heads());
    for (int t = 0; t < plan.n_rows; ++t) {
        const size_t i = static_cast<size_t>(t);
        const int32_t id = plan.tokens[i];
        io_.tokens[t] = id;
        io_.pos[t] = plan.row_pos[i];
        io_.slot[t] = plan.row_slot[i];
        io_.skip[t] = id == cfg.engram_pad_id || id == vision.cfg.image_token_id || id == vision.cfg.video_token_id;
        write_rope(plan.row_slot[i], plan.row_pos[i], io_.thw + 3 * t);
        write_rope(plan.row_slot[i], plan.row_pos[i] / R * R, io_.group_thw + 3 * t);
    }
    int32_t* dst = io_.hashes;
    for (const auto& layer : layers_) {
        const Hy4RocmEngram& g = layer.engram;
        if (!g.present) continue;
        hy4_flash_batch::EngramHashSpec spec;
        spec.token_map = engram_map_.data();
        spec.vocab_size = static_cast<int>(engram_map_.size());
        spec.pad_mapped_id = engram_pad_mapped_;
        spec.pad_id = cfg.engram_pad_id;
        spec.multipliers = g.multipliers.data();
        spec.primes = g.primes.data();
        spec.offsets = g.offsets.data();
        spec.max_ngram = cfg.engram_max_ngram_size;
        spec.heads_per_ngram = cfg.engram_n_head_per_ngram;
        for (int s = 0; s < plan.n_seqs; ++s) {
            const size_t i = static_cast<size_t>(s);
            hy4_flash_batch::engram_row_hashes(
                slots_[static_cast<size_t>(plan.seq_slot[i])].tokens, plan.seq_pos[i], plan.seq_len[i], spec, hash_scratch_,
                dst + static_cast<size_t>(plan.seq_off[i]) * heads);
        }
        for (int t = 0; t < plan.n_rows; ++t) {
            if (io_.skip[t]) std::fill_n(dst + static_cast<size_t>(t) * heads, heads, -1);
        }
        dst += static_cast<size_t>(plan.n_rows) * heads;
    }
}

void Hy4FlashModel::embed_rows(const RowPlan& plan) {
    const int T = plan.n_rows;
    const int H = cfg.hidden_size;
    bool image = false;
    const auto for_spans = [&](auto&& f) {
        for (int s = 0; s < plan.n_seqs; ++s) {
            const size_t i = static_cast<size_t>(s);
            const Hy4RocmSlot& slot = slots_[static_cast<size_t>(plan.seq_slot[i])];
            for (const auto& span : slot.spans) {
                const int first = std::max(plan.seq_pos[i], span.token_start);
                const int last = std::min(plan.seq_pos[i] + plan.seq_len[i], span.token_start + span.tokens);
                if (first < last) f(*slot.images[static_cast<size_t>(span.image)], span, plan.seq_off[i] + first - plan.seq_pos[i], first, last - first);
            }
        }
    };
    for_spans([&](const Hy4RocmImage&, const hy4_vision::ImageSpan&, int, int, int) { image = true; });
    if (!image) {
        launch_hy4_take_rows(embed_, io_.tokens, s_.hc_res, T, cfg.vocab_size, cfg.hc_mult, H, stream_, s_.ld_res);
        return;
    }
    launch_hy4_take_rows(embed_, io_.tokens, s_.h, T, cfg.vocab_size, 1, H, stream_);
    for_spans([&](const Hy4RocmImage& rows, const hy4_vision::ImageSpan& span, int row, int first, int n) {
        launch_hy4_image_splice(
            s_.h + static_cast<size_t>(row) * H, io_.iota, rows.rows + static_cast<size_t>(first - span.token_start) * H, n, H, stream_);
    });
    launch_hy4_take_rows(s_.h, io_.iota, s_.hc_res, T, T, cfg.hc_mult, H, stream_, s_.ld_res);
}

void Hy4FlashModel::engram_block(const Hy4RocmEngram& g, int ordinal, int T) {
    const int H = cfg.hidden_size;
    const int heads = cfg.engram_total_heads();
    const int D = cfg.engram_head_dim();
    launch_hy4_engram_lookup_int4(
        io_.hashes + static_cast<size_t>(ordinal) * T * heads, g.table, g.table_scale, g.head_norms, s_.engram_x, T, heads, D, g.rows,
        kHy4EngramNormEps, stream_);
    mark("engram_lookup");
    launch_hy4_linear(s_.engram_x, g.proj, nullptr, s_.engram_proj, nullptr, T, (cfg.hc_mult + 1) * H, heads * D, stream_);
    mark("engram_proj");
    launch_hy4_engram_gate_add(
        s_.engram_proj, g.proj_bias, g.key_norm, g.query_norm, g.pre_gamma, g.hc_scales, io_.skip, s_.hc_res, T, cfg.hc_mult, H,
        kHy4EngramNormEps, stream_, s_.ld_res);
}

const int32_t* Hy4FlashModel::index_block(int layer, Hy4Rows rows, int max_end) {
    const Hy4RocmIndexer& w = layers_[static_cast<size_t>(layer)].indexer;
    const Hy4IndexView* views = index_views_[static_cast<size_t>(layer)];
    const int T = rows.T;
    const int H = cfg.hidden_size;
    const int D = cfg.compressed_indexer_head_dim;
    const int R = cfg.compressed_indexer_compress_ratio;
    const int heads = cfg.compressed_indexer_num_attention_heads;
    const int topk = cfg.compressed_indexer_candidate_topk;
    Hy4IndexRope rope;
    rope.theta = cfg.rope_theta_sparse;
    launch_hy4_linear(s_.norm, w.token_key, nullptr, s_.idx_k, nullptr, T, D, H, stream_);
    launch_hy4_indexpool_token_k(s_.idx_k, w.token_key_norm, views, rows, D, cfg.rms_norm_eps, stream_);
    launch_hy4_indexpool_pool(
        w.key_value, w.key_gate, w.ape, w.key_norm, views, rows, io_.group_thw, R, D, rope, cfg.rms_norm_eps, stream_);
    if (max_end <= topk) return nullptr;
    launch_hy4_linear(s_.q_a, w.query, nullptr, s_.idx_q, nullptr, T, heads * D, cfg.q_lora_rank, stream_);
    launch_hy4_linear(s_.norm, w.head_weight, nullptr, s_.idx_w, nullptr, T, heads, H, stream_);
    launch_hy4_indexpool_query_rope(s_.idx_q, rows, heads, D, rope, stream_);
    const int groups = (max_end - 1) / R;
    const int tile = std::max(1, static_cast<int>(kHy4RocmScoreFloats / static_cast<size_t>(groups)));
    for (int t = 0; t < T; t += tile) {
        const size_t o = static_cast<size_t>(t);
        const Hy4Rows part{rows.d_pos + o, rows.d_slot + o, std::min(tile, T - t), rows.d_rope_thw + 3u * o};
        launch_hy4_indexpool_topk(
            s_.idx_q + o * static_cast<size_t>(heads * D), s_.idx_w + o * static_cast<size_t>(heads), views, s_.scores,
            s_.topk + o * static_cast<size_t>(topk), part, heads, D, R, topk, groups, stream_);
    }
    if (!dfly_active()) return s_.topk;
    const int kept = std::min(T, kHy4RocmPackedRows);
    for (size_t i = 0u; i < dfly.cfg.target_index_layers.size(); ++i) {
        if (dfly.cfg.target_index_layers[i] != layer) continue;
        launch_hy4_take_rows(
            reinterpret_cast<const Bf16*>(s_.topk + static_cast<size_t>(T - kept) * topk), io_.iota,
            reinterpret_cast<Bf16*>(s_.captured_topk + i * kHy4RocmPackedRows * static_cast<size_t>(topk)), kept, kept, 1, 2 * topk, stream_);
    }
    return s_.topk;
}

void Hy4FlashModel::attention_block(int l, Hy4Rows rows, int max_end) {
    const Hy4RocmLayer& w = layers_[static_cast<size_t>(l)];
    const Hy4RocmAttention& a = w.attn;
    const int T = rows.T;
    const Hy4MlaDims dims = mla_dims(a.heads, cfg.rope_theta_for_layer(l));
    const int topk = cfg.compressed_indexer_candidate_topk;
    linear_norm(a.q_a, T, s_.q_a);
    const bool fork_gate = capturing_graph_ && a.gate.signs != nullptr && rotated_signs_ == a.gate.signs && a.kv_a.signs == a.gate.signs;
    if (fork_gate) {
        hy4_hip_check(hipEventRecord(fork_ev_, stream_), "fork gate");
        hy4_hip_check(hipStreamWaitEvent(aux_stream_, fork_ev_, 0), "wait fork gate");
        launch_hy4_fitq2_linear(
            s_.norm, a.gate.streams, a.gate.srow, a.gate.signs, s_.rot_h, s_.attn_gate, nullptr, static_cast<uint32_t>(T),
            static_cast<uint32_t>(a.gate.rows), static_cast<uint32_t>(a.gate.cols), a.gate.code_id, a.gate.unit, a.gate.centre,
            a.gate.rot_in, true, aux_stream_, 0u, dims.ld_v);
        hy4_hip_check(hipEventRecord(join_ev_, aux_stream_), "join gate");
    }
    launch_hy4_rmsnorm_bf16(s_.q_a, a.q_a_norm, s_.q_a, T, cfg.q_lora_rank, cfg.rms_norm_eps, stream_);
    linear_norm(a.kv_a, T, s_.kv_a);
    launch_hy4_mla_prep_kv(s_.kv_a, a.kv_a_norm, kv_views_[static_cast<size_t>(l)], rows, dims, stream_);
    mark("attn_proj");
    const int32_t* sparse = w.swa ? nullptr : index_block(l, rows, max_end);
    mark("indexpool");
    linear(a.q_b, s_.q_a, T, s_.q_b, nullptr, 0u, dims.ld_q);
    mark("attn_q_b");
    const int window = w.swa ? cfg.sliding_window : 0;
    const int max_keys = std::min(max_end, w.swa ? window : (sparse != nullptr ? topk : max_end));
    const float softmax_scale = 1.0f / std::sqrt(static_cast<float>(dims.qk_nope + dims.rope_dim));
    launch_hy4_mla_absorb_and_attn(
        s_.q_b, a.kv_b, s_.q_mla, kv_views_[static_cast<size_t>(l)], a.sink, sparse, s_.run_keys, s_.run_keys_bytes, s_.scores,
        kHy4RocmScoreFloats, s_.attn_lat, rows, run_slot_, run_pos_, dims, window, topk, max_keys, softmax_scale, stream_, stage_hook());
    if (fork_gate) {
        hy4_hip_check(hipStreamWaitEvent(stream_, join_ev_, 0), "wait join gate");
    } else {
        linear_norm(a.gate, T, s_.attn_gate, dims.ld_v);
    }
    mark("attn_gate");
    launch_hy4_mla_unabsorb_v_gate(s_.attn_lat, a.kv_b, s_.attn_gate, s_.attn_v, T, dims, stream_);
    mark("attn_unabsorb");
    linear(a.o_proj, s_.attn_v, T, s_.sub_out, nullptr, dims.ld_v);
    mark("attn_o_proj");
}

void Hy4FlashModel::mlp_block(const Hy4RocmMlp& mlp, int T, Bf16* out, bool add_to_out) {
    linear_norm(mlp.gate, T, s_.mlp_gate);
    linear_norm(mlp.up, T, s_.mlp_up);
    if (T <= kHy4RocmPackedRows && mlp.gate.rows <= 9216) {
        launch_hy4_fitq2_swiglu_down(
            s_.mlp_gate, s_.mlp_up, mlp.down.streams, mlp.down.srow, mlp.down.signs, s_.rot, out, static_cast<uint32_t>(T),
            static_cast<uint32_t>(mlp.down.rows), static_cast<uint32_t>(mlp.down.cols), mlp.down.code_id, mlp.down.unit,
            mlp.down.centre, mlp.down.rot_in, stream_, add_to_out);
        return;
    }
    launch_hy4_swiglu_bf16(s_.mlp_gate, s_.mlp_up, s_.mlp_act, static_cast<size_t>(T) * mlp.gate.rows, stream_);
    launch_hy4_fitq2_linear(
        s_.mlp_act, mlp.down.streams, mlp.down.srow, mlp.down.signs, s_.rot, out, nullptr, static_cast<uint32_t>(T),
        static_cast<uint32_t>(mlp.down.rows), static_cast<uint32_t>(mlp.down.cols), mlp.down.code_id, mlp.down.unit,
        mlp.down.centre, mlp.down.rot_in, false, stream_, 0u, 0u, add_to_out);
}

void Hy4FlashModel::moe_block(const Hy4RocmMoe& m, const Hy4RocmMlp& shared, int T) {
    const int E = cfg.n_routed_experts;
    const int K = cfg.num_experts_per_tok;
    const int D = cfg.routed_expert_hidden_size;
    if (capturing_graph_ && T <= kHy4RocmPackedRows && shared.gate.rows <= 9216) {
        hy4_hip_check(hipEventRecord(fork_ev_, stream_), "fork moe");
        hy4_hip_check(hipStreamWaitEvent(aux_stream_, fork_ev_, 0), "wait fork moe");
        launch_hy4_linear(s_.norm, m.router, nullptr, nullptr, s_.router, T, E, cfg.hidden_size, aux_stream_);
        launch_hy4_latent_moe_route(
            s_.router, m.router_bias, s_.moe_ids, s_.moe_weights, T, E, K, cfg.routed_scaling_factor, cfg.norm_topk_prob, aux_stream_);
        hy4_hip_check(hipEventRecord(join_ev_, aux_stream_), "join moe");
        linear_norm(m.latent_down, T, s_.latent);
        linear_norm(shared.gate, T, s_.mlp_gate);
        linear_norm(shared.up, T, s_.mlp_up);
        hy4_hip_check(hipStreamWaitEvent(stream_, join_ev_, 0), "wait join moe");
        launch_hy4_fitq2_latent_moe_bf16(
            s_.latent, s_.moe_ids, s_.moe_weights, m.descs, m.gu_streams, m.gu_srow, m.gu_signs, m.dn_streams, m.dn_srow, m.dn_signs,
            s_.rot, s_.expert_act, s_.act_rot, s_.expert_out, s_.mlp_act, static_cast<uint32_t>(T), static_cast<uint32_t>(K),
            static_cast<uint32_t>(D), static_cast<uint32_t>(cfg.moe_intermediate_size), m.gu_rot_in, m.dn_rot_in, cfg.swiglu_limit,
            stream_, stage_hook(), m.latent_up.signs, s_.rot, m.latent_up.rot_in);
        launch_hy4_fitq2_linear(
            s_.mlp_act, m.latent_up.streams, m.latent_up.srow, m.latent_up.signs, s_.rot, s_.sub_out, nullptr,
            static_cast<uint32_t>(T), static_cast<uint32_t>(m.latent_up.rows), static_cast<uint32_t>(m.latent_up.cols),
            m.latent_up.code_id, m.latent_up.unit, m.latent_up.centre, m.latent_up.rot_in, true, stream_);
        launch_hy4_fitq2_swiglu_down(
            s_.mlp_gate, s_.mlp_up, shared.down.streams, shared.down.srow, shared.down.signs, s_.rot, s_.sub_out,
            static_cast<uint32_t>(T), static_cast<uint32_t>(shared.down.rows), static_cast<uint32_t>(shared.down.cols),
            shared.down.code_id, shared.down.unit, shared.down.centre, shared.down.rot_in, stream_, true);
        return;
    }
    launch_hy4_linear(s_.norm, m.router, nullptr, nullptr, s_.router, T, E, cfg.hidden_size, stream_);
    mark("moe_router");
    launch_hy4_latent_moe_route(
        s_.router, m.router_bias, s_.moe_ids, s_.moe_weights, T, E, K, cfg.routed_scaling_factor, cfg.norm_topk_prob, stream_);
    mark("moe_select");
    linear_norm(m.latent_down, T, s_.latent);
    mark("moe_latent");
    launch_hy4_fitq2_latent_moe_bf16(
        s_.latent, s_.moe_ids, s_.moe_weights, m.descs, m.gu_streams, m.gu_srow, m.gu_signs, m.dn_streams, m.dn_srow, m.dn_signs,
        s_.rot, s_.expert_act, s_.act_rot, s_.expert_out, s_.mlp_act, static_cast<uint32_t>(T), static_cast<uint32_t>(K),
        static_cast<uint32_t>(D), static_cast<uint32_t>(cfg.moe_intermediate_size), m.gu_rot_in, m.dn_rot_in, cfg.swiglu_limit,
        stream_, stage_hook());
    linear(m.latent_up, s_.mlp_act, T, s_.sub_out);
    mark("moe_latent");
    mlp_block(shared, T, s_.sub_out, true);
    mark("moe_shared");
}

void Hy4FlashModel::forward_rows(const RowPlan& plan, int first_logit_row) {
    const int T = plan.n_rows;
    if (T <= 0 || T > max_chunk || T - first_logit_row > kHy4RocmPackedRows) {
        throw std::runtime_error("Hy4Flash: row count out of range");
    }
    sync();
    for (int s = 0; s < plan.n_seqs; ++s) {
        const size_t i = static_cast<size_t>(s);
        hy4_flash_batch::record_tokens(
            slots_[static_cast<size_t>(plan.seq_slot[i])].tokens, plan.tokens.data() + plan.seq_off[i], plan.seq_len[i],
            plan.seq_pos[i], cfg.engram_pad_id);
    }
    mark(nullptr);
    write_rows(plan);
    profiled_rows_ += T;
    mark("host_rows");
    const int H = cfg.hidden_size;
    const int hc = cfg.hc_mult;
    const int max_end = plan.max_end();
    run_slot_ = plan.n_seqs == 1 && T > kHy4RocmPackedRows ? plan.seq_slot[0] : -1;
    run_pos_ = plan.seq_pos[0];
    bool has_image = false;
    for (int s = 0; s < plan.n_seqs && !has_image; ++s) {
        const size_t i = static_cast<size_t>(s);
        const Hy4RocmSlot& slot = slots_[static_cast<size_t>(plan.seq_slot[i])];
        for (const auto& span : slot.spans) {
            if (std::max(plan.seq_pos[i], span.token_start) < std::min(plan.seq_pos[i] + plan.seq_len[i], span.token_start + span.tokens)) {
                has_image = true;
                break;
            }
        }
    }
    const bool can_graph =
        use_hip_graph_ && !graph_disabled() && !profile_stages && !profile_requested() && T <= kHy4RocmPackedRows && first_logit_row == 0 && !has_image;
    const int topk = cfg.compressed_indexer_candidate_topk;
    const int R = cfg.compressed_indexer_compress_ratio;
    int eff_max_end = max_end;
    if (can_graph) {
        if (max_end <= topk) {
            eff_max_end = bucket_keys(max_end, topk);
        } else {
            const int g = (max_end - 1) / R;
            const int gb = std::min(((g + 511) / 512) * 512, (max_seq_len - 1) / R);
            eff_max_end = std::max(topk + 1, gb * R + 1);
        }
    }
    const Hy4Rows rows{io_.pos, io_.slot, T, io_.thw};
    const auto run_body = [&](int body_max_end) {
        embed_rows(plan);
        mark("embed");
        const auto pre = [&](const Hy4RocmHcWeights& w, const Bf16* norm) {
            launch_hy4_ihc_pre(
                s_.hc_res, w.fn, w.scale, w.base, s_.norm, s_.hc_post, T, hc, H, cfg.hc_magnitude, cfg.hc_eps, cfg.rms_norm_eps, stream_,
                s_.ld_res, norm);
            rotated_signs_ = nullptr;
            mark("ihc_pre");
        };
        const auto post = [&](const Bf16* norm) {
            launch_hy4_rmsnorm_ihc_post(s_.sub_out, norm, s_.hc_post, s_.hc_res, T, hc, H, cfg.rms_norm_eps, stream_, s_.ld_res);
            mark("ihc_post");
        };
        int ordinal = 0;
        for (int l = 0; l < cfg.num_hidden_layers; ++l) {
            const Hy4RocmLayer& w = layers_[static_cast<size_t>(l)];
            if (w.engram.present) {
                engram_block(w.engram, ordinal++, T);
                mark("engram_gate");
            }
            pre(w.hc_attn, w.attn.input_norm);
            attention_block(l, rows, body_max_end);
            post(w.attn.post_proj_norm);
            pre(w.hc_mlp, w.attn.post_norm);
            if (w.dense) {
                mlp_block(w.mlp, T, s_.sub_out);
                mark("dense_mlp");
            } else {
                moe_block(w.moe, w.mlp, T);
            }
            post(w.mlp_norm);
        }
        const int n = T - first_logit_row;
        if (n <= 0) return;
        const size_t off = static_cast<size_t>(first_logit_row) * static_cast<size_t>(H);
        launch_hy4_ihc_head(
            s_.hc_res + static_cast<size_t>(first_logit_row) * s_.ld_res, hc_head_.fn, hc_head_.scale, hc_head_.base, s_.h, n, hc, H, cfg.hc_eps,
            cfg.rms_norm_eps, stream_, s_.ld_res);
        launch_hy4_rmsnorm_bf16(s_.h, final_norm_, s_.norm + off, n, H, cfg.rms_norm_eps, stream_);
        linear(lm_head_, s_.norm + off, n, nullptr, io_.logits);
        launch_hy4_argmax(io_.logits, io_.argmax, n, cfg.vocab_size, stream_);
        mark("head");
    };
    if (can_graph) {
        {
            auto& groups = rocm_quant::Fitq2MoeGroupScratch::instance();
            std::lock_guard<std::mutex> lock(groups.mu);
            const uint32_t need = static_cast<uint32_t>(std::max(T, max_chunk) * cfg.num_experts_per_tok);
            auto* entry = groups.ensure(stream_, need);
            const void* cur_ptr = entry != nullptr ? static_cast<const void*>(entry->sorted_slots) : nullptr;
            if (moe_group_counts_ptr_ != nullptr && cur_ptr != moe_group_counts_ptr_) destroy_graphs();
            moe_group_counts_ptr_ = cur_ptr;
        }
        const uint64_t key =
            (static_cast<uint64_t>(T) << 32) | (static_cast<uint64_t>(eff_max_end) << 1) | (dfly_active() ? 1ull : 0ull);
        auto it = forward_graphs_.find(key);
        if (it == forward_graphs_.end()) {
            if (forward_graphs_.size() >= 64u) destroy_graphs();
            hipGraph_t graph = nullptr;
            hy4_hip_check(hipStreamBeginCapture(stream_, hipStreamCaptureModeThreadLocal), "forward graph begin");
            capturing_graph_ = true;
            run_body(eff_max_end);
            capturing_graph_ = false;
            hy4_hip_check(hipStreamEndCapture(stream_, &graph), "forward graph end");
            hipGraphExec_t exec = nullptr;
            hy4_hip_check(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "forward graph instantiate");
            (void)hipGraphDestroy(graph);
            it = forward_graphs_.emplace(key, exec).first;
        }
        hy4_hip_check(hipGraphLaunch(it->second, stream_), "forward graph launch");
    } else {
        run_body(max_end);
    }
}

void Hy4FlashModel::commit_row(int slot_id, int committed_len, int row, int n_rows) {
    Hy4RocmSlot& slot = slots_[static_cast<size_t>(slot_id)];
    slot.tokens.resize(static_cast<size_t>(committed_len), cfg.engram_pad_id);
    if (!dfly_active()) return;
    const int H = cfg.hidden_size;
    const int topk = cfg.compressed_indexer_candidate_topk;
    launch_hy4_take_rows(s_.norm + static_cast<size_t>(row) * H, io_.zeros, slot.target_hidden, 1, 1, 1, H, stream_);
    slot.target_topk_len = committed_len > topk ? topk : 0;
    if (slot.target_topk_len == 0) return;
    const size_t kept = static_cast<size_t>(row - std::max(0, n_rows - kHy4RocmPackedRows));
    for (size_t i = 0u; i < slot.target_topk.size(); ++i) {
        launch_hy4_take_rows(
            reinterpret_cast<const Bf16*>(s_.captured_topk + (i * kHy4RocmPackedRows + kept) * static_cast<size_t>(topk)), io_.zeros,
            reinterpret_cast<Bf16*>(slot.target_topk[i]), 1, 1, 1, 2 * topk, stream_);
    }
}

RowPlan Hy4FlashModel::prefill(const int32_t* h_tokens, int T, int start_pos, int slot_id) {
    RowPlan plan;
    for (int off = 0; off < T; off += max_chunk) {
        const int32_t slot = slot_id;
        const int32_t pos = start_pos + off;
        const int32_t len = std::min(max_chunk, T - off);
        plan = hy4_flash_batch::make_row_plan(h_tokens + off, &slot, &pos, &len, 1, max_slots, max_seq_len);
        const bool last = off + len == T;
        forward_rows(plan, last ? len - 1 : len);
        if (last) commit_row(slot_id, pos + len, len - 1, len);
    }
    sync();
    return plan;
}

int32_t Hy4FlashModel::forward_and_greedy(const int32_t* h_tokens, int T, int start_pos, int slot_id) {
    if (T <= 0) throw std::runtime_error("Hy4Flash: empty forward pass");
    prefill(h_tokens, T, start_pos, slot_id);
    return io_.argmax[0];
}

void Hy4FlashModel::forward_logits(const int32_t* h_tokens, int T, int start_pos, std::vector<float>& h_logits, int slot_id) {
    if (T <= 0) throw std::runtime_error("Hy4Flash: empty forward pass");
    prefill(h_tokens, T, start_pos, slot_id);
    h_logits.assign(io_.logits, io_.logits + cfg.vocab_size);
}

template <typename F>
void Hy4FlashModel::for_each_group(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions, const int32_t* h_lens, int B, F&& f) {
    (void)hy4_flash_batch::make_row_plan(h_tokens, h_slots, h_positions, h_lens, B, max_slots, max_seq_len);
    int off = 0;
    for (const auto& [first, last] : hy4_flash_batch::partition_rows(h_lens, B, kHy4RocmPackedRows)) {
        const RowPlan plan = hy4_flash_batch::make_row_plan(
            h_tokens + off, h_slots + first, h_positions + first, h_lens != nullptr ? h_lens + first : nullptr, last - first,
            max_slots, max_seq_len);
        forward_rows(plan, 0);
        sync();
        f(plan, first, off);
        off += plan.n_rows;
    }
}

void Hy4FlashModel::forward_batch_decode_greedy(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions, int B, int32_t* h_out_tokens) {
    if (B <= 0) return;
    for_each_group(h_tokens, h_slots, h_positions, nullptr, B, [&](const RowPlan& plan, int first, int) {
        std::copy_n(io_.argmax, plan.n_rows, h_out_tokens + first);
        for (int s = 0; s < plan.n_seqs; ++s) commit_row(plan.seq_slot[static_cast<size_t>(s)], plan.seq_pos[static_cast<size_t>(s)] + 1, s, plan.n_rows);
    });
}

void Hy4FlashModel::forward_batch_decode_logits(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions, int B, std::vector<float>& h_logits_flat) {
    if (B <= 0) return;
    const size_t V = static_cast<size_t>(cfg.vocab_size);
    h_logits_flat.resize(static_cast<size_t>(B) * V);
    for_each_group(h_tokens, h_slots, h_positions, nullptr, B, [&](const RowPlan& plan, int first, int) {
        std::copy_n(io_.logits, static_cast<size_t>(plan.n_rows) * V, h_logits_flat.data() + static_cast<size_t>(first) * V);
        for (int s = 0; s < plan.n_seqs; ++s) commit_row(plan.seq_slot[static_cast<size_t>(s)], plan.seq_pos[static_cast<size_t>(s)] + 1, s, plan.n_rows);
    });
}

void Hy4FlashModel::forward_batch_decode_sampled(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions, int B, const float* temps, const float* top_ps,
    std::mt19937* const* rngs, const ThinkingBudgetTracker* const* think_trackers, int32_t* h_out_tokens, const int* top_ks,
    const float* min_ps, const DryRepetitionTracker* const* dry_trackers) {
    if (B <= 0) return;
    const auto budget = [&](int b) { return think_trackers != nullptr ? think_trackers[b] : nullptr; };
    const auto dry = [&](int b) {
        return dry_trackers != nullptr && dry_trackers[b] != nullptr && dry_trackers[b]->enabled() ? dry_trackers[b] : nullptr;
    };
    bool greedy_fast = true;
    for (int b = 0; b < B; ++b) {
        greedy_fast = greedy_fast && !(temps != nullptr && temps[b] > 0.0f) && dry(b) == nullptr;
    }
    if (greedy_fast) {
        const size_t V = static_cast<size_t>(cfg.vocab_size);
        for_each_group(h_tokens, h_slots, h_positions, nullptr, B, [&](const RowPlan& plan, int first, int) {
            for (int s = 0; s < plan.n_seqs; ++s) {
                int32_t tok = io_.argmax[s];
                const ThinkingBudgetTracker* think = budget(first + s);
                if (think != nullptr && think->budget > 0 && think->end_message_id >= 0 &&
                    static_cast<size_t>(think->end_message_id) < V) {
                    const float bias = think->end_message_bias();
                    if (bias > 0.0f) {
                        const float* row = io_.logits + static_cast<size_t>(s) * V;
                        const float best_v = row[tok];
                        const float end_v = row[think->end_message_id] + bias;
                        if (end_v > best_v || (end_v == best_v && think->end_message_id < tok)) tok = think->end_message_id;
                    }
                }
                h_out_tokens[first + s] = tok;
                commit_row(plan.seq_slot[static_cast<size_t>(s)], plan.seq_pos[static_cast<size_t>(s)] + 1, s, plan.n_rows);
            }
        });
        return;
    }
    std::vector<float> logits;
    forward_batch_decode_logits(h_tokens, h_slots, h_positions, B, logits);
    for (int b = 0; b < B; ++b) {
        const ThinkingBudgetTracker* think = budget(b);
        std::vector<std::pair<int32_t, float>> penalties;
        if (dry(b) != nullptr) dry(b)->compute_penalties(nullptr, 0, penalties);
        h_out_tokens[b] = sample_token(
            logits.data() + static_cast<size_t>(b) * static_cast<size_t>(cfg.vocab_size), cfg.vocab_size,
            temps != nullptr ? temps[b] : 0.0f, top_ps != nullptr ? top_ps[b] : 1.0f, *rngs[b], 0.0f,
            think != nullptr ? think->end_message_id : -1, think != nullptr ? think->end_message_bias() : 0.0f,
            top_ks != nullptr ? top_ks[b] : 0, min_ps != nullptr ? min_ps[b] : 0.0f, penalties.empty() ? nullptr : &penalties);
    }
}

void Hy4FlashModel::forward_batch_verify_ragged_greedy(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions, const int32_t* h_lens, int B,
    int32_t* h_out_tokens) {
    if (B <= 0) return;
    for_each_group(h_tokens, h_slots, h_positions, h_lens, B, [&](const RowPlan& plan, int, int off) {
        std::copy_n(io_.argmax, plan.n_rows, h_out_tokens + off);
        for (int s = 0; s < plan.n_seqs; ++s) {
            const size_t i = static_cast<size_t>(s);
            const int32_t o = plan.seq_off[i];
            const int accepted = hy4_flash_batch::accepted_prefix(plan.tokens.data() + o, io_.argmax + o, plan.seq_len[i]);
            commit_row(plan.seq_slot[i], plan.seq_pos[i] + accepted + 1, o + accepted, plan.n_rows);
        }
    });
}

void Hy4FlashModel::forward_batch_verify_greedy(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions, int B, int L, int32_t* h_out_tokens) {
    const std::vector<int32_t> lens(static_cast<size_t>(std::max(0, B)), L);
    forward_batch_verify_ragged_greedy(h_tokens, h_slots, h_positions, lens.data(), B, h_out_tokens);
}

void Hy4FlashModel::forward_batch_verify_sampled(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions, int B, int L, const float* temps,
    const float* top_ps, std::mt19937* const* rngs, const ThinkingBudgetTracker* const* think_trackers,
    SpecVerifyResult* h_out_results, const int* top_ks,
    const std::vector<std::vector<std::pair<double, int32_t>>>* const* q_dists, const float* min_ps,
    const DryRepetitionTracker* const* dry_trackers) {
    if (B <= 0 || L <= 0) return;
    std::vector<Hy4RocmRowSampler> samplers(static_cast<size_t>(B));
    bool greedy_fast = true;
    for (int b = 0; b < B; ++b) {
        Hy4RocmRowSampler& p = samplers[static_cast<size_t>(b)];
        if (temps != nullptr) p.temperature = temps[b];
        if (top_ps != nullptr) p.top_p = top_ps[b];
        if (top_ks != nullptr) p.top_k = top_ks[b];
        if (min_ps != nullptr) p.min_p = min_ps[b];
        if (q_dists != nullptr) p.q_dists = q_dists[b];
        if (think_trackers != nullptr) p.think_tracker = think_trackers[b];
        if (dry_trackers != nullptr) p.dry_tracker = dry_trackers[b];
        p.rng = rngs[b];
        greedy_fast = greedy_fast && p.temperature <= 0.0f && (p.dry_tracker == nullptr || !p.dry_tracker->enabled());
    }
    if (greedy_fast) {
        const size_t V = static_cast<size_t>(cfg.vocab_size);
        const std::vector<int32_t> lens(static_cast<size_t>(B), L);
        for_each_group(h_tokens, h_slots, h_positions, lens.data(), B, [&](const RowPlan& plan, int first, int) {
            for (int s = 0; s < plan.n_seqs; ++s) {
                const size_t i = static_cast<size_t>(s);
                const Hy4RocmRowSampler& p = samplers[static_cast<size_t>(first + s)];
                const int32_t o = plan.seq_off[i];
                const int seq_len = plan.seq_len[i];
                ThinkingBudgetTracker tb = p.think_tracker != nullptr ? *p.think_tracker : ThinkingBudgetTracker{};
                int accepted = 0;
                int32_t next_tok = io_.argmax[o];
                for (int j = 0; j < seq_len; ++j) {
                    int32_t tok = io_.argmax[o + j];
                    if (tb.budget > 0 && tb.end_message_id >= 0 && static_cast<size_t>(tb.end_message_id) < V) {
                        const float bias = tb.end_message_bias();
                        if (bias > 0.0f) {
                            const float* row = io_.logits + static_cast<size_t>(o + j) * V;
                            const float best_v = row[tok];
                            const float end_v = row[tb.end_message_id] + bias;
                            if (end_v > best_v || (end_v == best_v && tb.end_message_id < tok)) tok = tb.end_message_id;
                        }
                    }
                    if (j < seq_len - 1 && tok == plan.tokens[static_cast<size_t>(o + 1 + j)]) {
                        ++accepted;
                        tb.on_token(tok);
                    } else {
                        next_tok = tok;
                        break;
                    }
                }
                h_out_results[first + s] = SpecVerifyResult{accepted, next_tok};
                commit_row(plan.seq_slot[i], plan.seq_pos[i] + accepted + 1, o + accepted, plan.n_rows);
            }
        });
        return;
    }
    const std::vector<int32_t> lens(static_cast<size_t>(B), L);
    for_each_group(h_tokens, h_slots, h_positions, lens.data(), B, [&](const RowPlan& plan, int first, int) {
        const std::vector<float> logits(io_.logits, io_.logits + static_cast<size_t>(plan.n_rows) * static_cast<size_t>(cfg.vocab_size));
        for (int s = 0; s < plan.n_seqs; ++s) {
            const size_t i = static_cast<size_t>(s);
            const Hy4RocmRowSampler& p = samplers[static_cast<size_t>(first + s)];
            const int32_t o = plan.seq_off[i];
            const SpecVerifyResult r = speculative_verify_sequence(
                logits.data() + static_cast<size_t>(o) * static_cast<size_t>(cfg.vocab_size), plan.seq_len[i] - 1, cfg.vocab_size,
                plan.tokens.data() + o + 1, p.temperature, p.top_p, *p.rng, 0.0f, p.q_dists, p.think_tracker, p.top_k, p.min_p,
                p.dry_tracker);
            h_out_results[first + s] = r;
            commit_row(plan.seq_slot[i], plan.seq_pos[i] + r.accepted + 1, o + r.accepted, plan.n_rows);
        }
    });
}

void Hy4FlashModel::forward_verify_greedy(const int32_t* h_tokens, int T, int start_pos, int32_t* h_out_tokens) {
    forward_verify_greedy(h_tokens, T, start_pos, h_out_tokens, 0);
}

void Hy4FlashModel::forward_verify_greedy(const int32_t* h_tokens, int T, int start_pos, int32_t* h_out_tokens, int slot_id) {
    if (T > 0) forward_batch_verify_greedy(h_tokens, &slot_id, &start_pos, 1, T, h_out_tokens);
}

SpecVerifyResult Hy4FlashModel::forward_verify_sampled(
    const int32_t* h_tokens, int T, int start_pos, float temperature, float top_p, std::mt19937& rng,
    const ThinkingBudgetTracker* think_tracker, int top_k,
    const std::vector<std::vector<std::pair<double, int32_t>>>* q_dists, float min_p, const DryRepetitionTracker* dry_tracker,
    int slot_id) {
    SpecVerifyResult out{};
    std::mt19937* rng_ptr = &rng;
    forward_batch_verify_sampled(
        h_tokens, &slot_id, &start_pos, 1, T, &temperature, &top_p, &rng_ptr, &think_tracker, &out, &top_k, &q_dists, &min_p,
        &dry_tracker);
    return out;
}

void Hy4FlashModel::draft_tokens(int32_t anchor_tok, int anchor_pos, int k, int32_t* h_out_drafts, int slot_id) {
    draft_tokens(anchor_tok, anchor_pos, k, h_out_drafts, slot_id, nullptr, nullptr);
}

void Hy4FlashModel::draft_tokens(
    int32_t anchor_tok, int anchor_pos, int k, int32_t* h_out_drafts, int slot_id, const DFlash2SelectParams* sel_params,
    DraftTokenDist* h_out_q) {
    draft_tokens_batch(&anchor_tok, &anchor_pos, &slot_id, 1, k, h_out_drafts, sel_params, h_out_q);
}

void Hy4FlashModel::draft_tokens_batch(
    const int32_t* h_anchors, const int32_t* h_positions, const int32_t* h_slots, int B, int k, int32_t* h_out_drafts,
    const DFlash2SelectParams*, DraftTokenDist* h_out_q) {
    if (B <= 0 || k <= 0) return;
    for (int i = 0; i < B * k; ++i) {
        if (h_out_drafts != nullptr) h_out_drafts[i] = h_anchors[i / k];
        if (h_out_q != nullptr) h_out_q[i] = DraftTokenDist{};
    }
    if (!dfly_active()) return;
    const int k_eff = std::min(k, dfly.cfg.max_speculative_tokens());
    const int Q = dfly.cfg.query_width(k_eff);
    const size_t cap = static_cast<size_t>(std::max(1, kHy4RocmPackedRows / Q));
    std::vector<int> group;
    for (int b = 0; b < B; ++b) {
        check_slot(h_slots[b]);
        if (h_positions[b] + Q <= max_seq_len) group.push_back(b);
        if (group.empty() || (group.size() < cap && b + 1 < B)) continue;
        draft_group(group, h_anchors, h_positions, h_slots, k, k_eff, h_out_drafts, h_out_q);
        group.clear();
    }
}

void Hy4FlashModel::draft_attention(
    int layer, const std::vector<int>& group, const int32_t* h_positions, const int32_t* h_slots, int Q, Hy4Rows rows,
    Hy4Rows block_rows) {
    const size_t li = static_cast<size_t>(layer);
    const Hy4RocmAttention& a = dfly.attn[li];
    const int N = rows.T;
    const int topk = dfly.cfg.target_index_topk;
    const int local = dfly.cfg.context_local_window;
    const Hy4MlaDims dims = mla_dims(a.heads, cfg.rope_theta_sparse);
    const size_t stride = static_cast<size_t>(dims.kv_rank + dims.rope_dim);
    linear_norm(a.q_a, N, s_.q_a);
    const bool fork_gate = capturing_graph_ && a.gate.signs != nullptr && rotated_signs_ == a.gate.signs && a.kv_a.signs == a.gate.signs;
    if (fork_gate) {
        hy4_hip_check(hipEventRecord(fork_ev_, stream_), "fork draft gate");
        hy4_hip_check(hipStreamWaitEvent(aux_stream_, fork_ev_, 0), "wait fork draft gate");
        launch_hy4_fitq2_linear(
            s_.norm, a.gate.streams, a.gate.srow, a.gate.signs, s_.rot_h, s_.attn_gate, nullptr, static_cast<uint32_t>(N),
            static_cast<uint32_t>(a.gate.rows), static_cast<uint32_t>(a.gate.cols), a.gate.code_id, a.gate.unit, a.gate.centre,
            a.gate.rot_in, true, aux_stream_, 0u, dims.ld_v);
        hy4_hip_check(hipEventRecord(join_ev_, aux_stream_), "join draft gate");
    }
    launch_hy4_rmsnorm_bf16(s_.q_a, a.q_a_norm, s_.q_a, N, cfg.q_lora_rank, dfly.cfg.rms_norm_eps, stream_);
    linear(a.q_b, s_.q_a, N, s_.q_b, nullptr, 0u, dims.ld_q);
    linear_norm(a.kv_a, N, s_.kv_a);
    launch_hy4_mla_prep_kv(s_.kv_a, a.kv_a_norm, s_.draft_view, block_rows, dims, stream_);
    launch_hy4_mla_absorb_q(s_.q_b, a.kv_b, s_.q_mla, rows, dims, stream_);
    for (size_t g = 0u; g < group.size(); ++g) {
        const size_t b = static_cast<size_t>(group[g]);
        const Hy4RocmSlot& slot = slots_[static_cast<size_t>(h_slots[b])];
        const int anchor = h_positions[b];
        const size_t row = g * static_cast<size_t>(Q);
        const bool reuse = slot.target_topk_len > 0 && anchor > topk + local;
        const int reuse_k = reuse ? topk + local + Q : 0;
        if (reuse) launch_hy4_dfly_reuse_indices(slot.target_topk[li], s_.reuse, topk, local, Q, anchor, stream_, rows.d_pos + row);
        const Hy4Rows part{rows.d_pos + row, rows.d_slot + row, Q, rows.d_rope_thw + 3u * row};
        launch_hy4_dfly_attn_reuse(
            s_.q_mla + row * static_cast<size_t>(a.heads) * stride, kv_views_[static_cast<size_t>(dfly.cfg.target_kv_layers[li])],
            s_.draft_kv + row * stride, a.sink, reuse ? s_.reuse : nullptr, s_.scores, kHy4RocmScoreFloats,
            s_.attn_lat + row * dims.ld_lat, part, Q, dims, reuse_k, reuse ? reuse_k : anchor + Q,
            1.0f / std::sqrt(static_cast<float>(dims.qk_nope + dims.rope_dim)), stream_);
    }
    if (fork_gate) {
        hy4_hip_check(hipStreamWaitEvent(stream_, join_ev_, 0), "wait join draft gate");
    } else {
        linear_norm(a.gate, N, s_.attn_gate, dims.ld_v);
    }
    launch_hy4_mla_unabsorb_v_gate(s_.attn_lat, a.kv_b, s_.attn_gate, s_.attn_v, N, dims, stream_);
    linear(a.o_proj, s_.attn_v, N, s_.sub_out, nullptr, dims.ld_v);
    launch_hy4_rmsnorm_bf16(s_.sub_out, a.post_proj_norm, s_.sub_out, N, cfg.hidden_size, dfly.cfg.rms_norm_eps, stream_);
}

void Hy4FlashModel::draft_group(
    const std::vector<int>& group, const int32_t* h_anchors, const int32_t* h_positions, const int32_t* h_slots, int k, int k_eff,
    int32_t* h_out_drafts, DraftTokenDist* h_out_q) {
    const int G = static_cast<int>(group.size());
    const int Q = dfly.cfg.query_width(k_eff);
    const int N = G * Q;
    const int H = cfg.hidden_size;
    const int V = cfg.vocab_size;
    const float eps = dfly.cfg.rms_norm_eps;
    const size_t n = static_cast<size_t>(N) * static_cast<size_t>(H);
    sync();
    mark(nullptr);
    std::vector<int32_t> ids;
    std::vector<int> positions;
    int32_t* anchors = io_.order + kHy4RocmPackedRows;
    uint64_t reuse_mask = 0ull;
    int max_draft_keys = 0;
    std::array<int32_t, 4> key_slots = {-1, -1, -1, -1};
    for (int g = 0; g < G; ++g) {
        const int b = group[static_cast<size_t>(g)];
        const Hy4RocmSlot& slot = slots_[static_cast<size_t>(h_slots[b])];
        if (slot.target_topk_len > 0 && h_positions[b] > dfly.cfg.target_index_topk + dfly.cfg.context_local_window) {
            reuse_mask |= (1ull << g);
        }
        max_draft_keys = std::max(max_draft_keys, h_positions[b] + Q);
        if (g < 4) key_slots[static_cast<size_t>(g)] = h_slots[b];
        hy4_flash_dfly_ref::build_query_block(h_anchors[b], h_positions[b], k_eff, dfly.cfg, ids, positions);
        for (int q = 0; q < Q; ++q) {
            const int row = g * Q + q;
            io_.tokens[row] = ids[static_cast<size_t>(q)];
            io_.pos[row] = positions[static_cast<size_t>(q)];
            io_.slot[row] = h_slots[b];
            write_rope(h_slots[b], positions[static_cast<size_t>(q)], io_.thw + 3 * row);
        }
        anchors[g] = h_anchors[b];
        for (int step = 0; step < k_eff; ++step) io_.order[step * G + g] = g * Q + dfly.cfg.slot_offset() + step;
    }
    const bool correct = dfly.cfg.enable_logit_correction;
    const bool confidence = h_out_q != nullptr && dfly.conf_w != nullptr;
    const int rank = dfly.cfg.logit_correction_rank;
    const bool can_graph =
        use_hip_graph_ && !graph_disabled() && !profile_stages && !profile_requested() && G >= 1 && G <= 4 && k_eff >= 1 && k_eff <= 7;
    const int reuse_thresh = dfly.cfg.target_index_topk + dfly.cfg.context_local_window;
    const int key_bucket = can_graph ? (reuse_mask == 0ull ? bucket_keys(max_draft_keys, reuse_thresh + Q) : reuse_thresh + Q) : 0;
    std::vector<int32_t> bucket_pos;
    const int32_t* pos_for_attn = h_positions;
    if (can_graph) {
        bucket_pos.assign(h_positions, h_positions + *std::max_element(group.begin(), group.end()) + 1);
        for (int g = 0; g < G; ++g) {
            const size_t b = static_cast<size_t>(group[static_cast<size_t>(g)]);
            bucket_pos[b] = ((reuse_mask >> g) & 1ull) ? (reuse_thresh + 1) : (key_bucket - Q);
        }
        pos_for_attn = bucket_pos.data();
    }
    const Hy4Rows rows{io_.pos, io_.slot, N, io_.thw};
    const Hy4Rows block_rows{io_.iota, io_.zeros, N, io_.thw};
    const auto run_draft = [&] {
        for (int g = 0; g < G; ++g) {
            const int b = group[static_cast<size_t>(g)];
            launch_hy4_take_rows(
                slots_[static_cast<size_t>(h_slots[b])].target_hidden, io_.zeros, s_.target + static_cast<size_t>(g) * H, 1, 1, 1, H, stream_);
        }
        launch_hy4_take_rows(embed_, io_.tokens, s_.h, N, V, 1, H, stream_);
        launch_hy4_dfly_mtp_fusion(
            s_.h, s_.target, dfly.enorm, dfly.hnorm, dfly.eh_proj, dfly.gate, dfly.gate1, dfly.gate2, s_.combined, s_.fused, G, Q, H, eps,
            dfly.cfg.is_fuse012(), stream_);
        for (int i = 0; i < dfly.cfg.num_hidden_layers; ++i) {
            const Hy4RocmAttention& a = dfly.attn[static_cast<size_t>(i)];
            launch_hy4_rmsnorm_bf16(s_.h, a.input_norm, s_.norm, N, H, eps, stream_);
            rotated_signs_ = nullptr;
            draft_attention(i, group, pos_for_attn, h_slots, Q, rows, block_rows);
            launch_hy4_add_bf16(s_.h, s_.sub_out, n, stream_);
            launch_hy4_rmsnorm_bf16(s_.h, a.post_norm, s_.norm, N, H, eps, stream_);
            rotated_signs_ = nullptr;
            mlp_block(dfly.mlp[static_cast<size_t>(i)], N, s_.h, true);
        }
        launch_hy4_rmsnorm_bf16(s_.h, dfly.final_norm, s_.norm, N, H, eps, stream_);
        mark("draft_body");
        const int steps = k_eff * G;
        const int lc_inter = dfly.cfg.logit_correction_intermediate_size;
        launch_hy4_take_rows(s_.norm, io_.order, s_.h, steps, N, 1, H, stream_);
        linear(lm_head_, s_.h, steps, nullptr, s_.draft_logits);
        if (correct) {
            launch_hy4_dfly_logit_correction_prep(
                s_.h, dfly.lc_hidden_norm, dfly.lc_gate, dfly.lc_up, s_.combined, s_.mlp_gate, s_.mlp_up, steps, H, lc_inter, eps, stream_);
        }
        for (int step = 0; step < k_eff; ++step) {
            const size_t row = static_cast<size_t>(step) * static_cast<size_t>(G);
            const Bf16* hidden = s_.h + row * static_cast<size_t>(H);
            float* logits = s_.draft_logits + row * static_cast<size_t>(V);
            if (correct) {
                launch_hy4_take_rows(embed_, step == 0 ? anchors : io_.argmax + row - G, s_.prev_embed, G, V, 1, H, stream_);
                launch_hy4_dfly_logit_correction_step(
                    s_.prev_embed, dfly.lc_embed_norm, dfly.lc_gate, dfly.lc_up, dfly.lc_down, dfly.lc_out,
                    s_.mlp_gate + row * static_cast<size_t>(lc_inter), s_.mlp_up + row * static_cast<size_t>(lc_inter),
                    dfly.lc_slot_scale[std::min(static_cast<size_t>(step), dfly.lc_slot_scale.size() - 1u)], s_.combined, s_.lc_act,
                    s_.lc_low, logits, G, H, lc_inter, rank, V, eps, stream_);
            }
            launch_hy4_argmax(logits, io_.argmax + row, G, V, stream_);
            for (int g = 0; confidence && g < G; ++g) {
                const bool with_low = correct && dfly.cfg.confidence_head_with_lc;
                launch_hy4_dfly_confidence(
                    hidden + static_cast<size_t>(g) * H, with_low ? s_.lc_low + static_cast<size_t>(g) * rank : nullptr, dfly.conf_w,
                    dfly.conf_b, io_.conf + row + g, H, rank, stream_);
            }
        }
    };
    if (can_graph) {
        const DraftGraphKey key{G, k_eff, key_bucket, reuse_mask, confidence, key_slots};
        auto it = draft_graphs_.find(key);
        if (it == draft_graphs_.end()) {
            if (draft_graphs_.size() >= 64u) destroy_graphs();
            hipGraph_t graph = nullptr;
            hy4_hip_check(hipStreamBeginCapture(stream_, hipStreamCaptureModeThreadLocal), "draft graph begin");
            capturing_graph_ = true;
            run_draft();
            capturing_graph_ = false;
            hy4_hip_check(hipStreamEndCapture(stream_, &graph), "draft graph end");
            hipGraphExec_t exec = nullptr;
            hy4_hip_check(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "draft graph instantiate");
            (void)hipGraphDestroy(graph);
            it = draft_graphs_.emplace(key, exec).first;
        }
        hy4_hip_check(hipGraphLaunch(it->second, stream_), "draft graph launch");
    } else {
        run_draft();
    }
    sync();
    mark("draft_head");
    for (int g = 0; g < G; ++g) {
        const size_t base = static_cast<size_t>(group[static_cast<size_t>(g)]) * static_cast<size_t>(k);
        for (int step = 0; step < k; ++step) {
            const int at = std::min(step, k_eff - 1) * G + g;
            if (h_out_drafts != nullptr) h_out_drafts[base + static_cast<size_t>(step)] = io_.argmax[at];
            if (h_out_q == nullptr || step >= k_eff) continue;
            DraftTokenDist& q = h_out_q[base + static_cast<size_t>(step)];
            q.ids[0] = io_.argmax[at];
            q.probs[0] = 1.0f;
            q.count = 1;
            q.pre_conf = confidence ? io_.conf[at] : 1.0f;
        }
    }
}

}
