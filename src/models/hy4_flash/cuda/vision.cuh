#pragma once
#include "models/hy4_flash/cuda/loader.cuh"
#include "models/hy4_flash/cuda/vision_kernels.cuh"
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace ink {

namespace {

/** Returns three-axis rotary rows starting at `row` of `d_thw`, or token-index rows when `d_thw` is null. */
inline hy4_cuda::Hy4RopeRows hy4_rope_rows(const int32_t* d_thw, const Hy4FlashConfig& cfg, size_t row = 0u) {
    if (d_thw == nullptr) return {};
    return {d_thw + 3u * row, cfg.mrope_section.at(1), cfg.mrope_section.at(2)};
}

}

Hy4FlashImageRows::~Hy4FlashImageRows() {
    if (rows != nullptr) cudaFree(rows);
}

void Hy4FlashModel::load_vision_config(const std::string& model_path) {
    engram_skip_ids = {cfg.engram_pad_id};
    const auto read_json = [&model_path](const char* file) {
        std::ifstream in(std::filesystem::path(model_path) / file, std::ios::binary);
        return in ? json::parse(std::string(std::istreambuf_iterator<char>(in), {})) : json::Value();
    };
    const json::Value root = read_json("config.json");
    if (fitq2_archive == nullptr || !root.contains("vision_config") || !root["vision_config"].is_object()) return;
    vision_cfg = hy4_vision::parse_config(root, read_json("processor_config.json"));
    if (vision_cfg.out_hidden != cfg.hidden_size) {
        throw std::runtime_error("Hy4Flash vision: the projector width does not match the text model");
    }
    if (cfg.mrope_section.size() != 3u || !cfg.mrope_interleaved) {
        throw std::runtime_error("Hy4Flash vision: images need interleaved three-axis rotary positions");
    }
    engram_skip_ids.push_back(vision_cfg.image_token_id);
    engram_skip_ids.push_back(vision_cfg.video_token_id);
    vision_enabled = true;
}

void Hy4FlashModel::load_vision() {
    if (!vision_enabled) return;
    const int max_patches = hy4_vision_max_patches(vision_cfg);
    std::shared_ptr<hy4_cuda::VisionTower> tower(new hy4_cuda::VisionTower, [](hy4_cuda::VisionTower* t) {
        hy4_cuda::free_vision_tower(*t);
        delete t;
    });
    hy4_cuda::load_vision_tower(*fitq2_archive, vision_cfg, max_patches, *tower, &weight_arena);
    const size_t rows = static_cast<size_t>(std::max(max_chunk, hy4_cuda::kHy4CudaPackedRows));
    d_rope_thw = static_cast<int32_t*>(gpu_alloc(rows * 3u * sizeof(int32_t)));
    d_group_rope_thw = static_cast<int32_t*>(gpu_alloc(rows * 3u * sizeof(int32_t)));
    d_image_rows = static_cast<int32_t*>(gpu_alloc(rows * sizeof(int32_t)));
    h_pinned_rope = static_cast<int32_t*>(
        host_pinned_alloc(static_cast<size_t>(hy4_cuda::kHy4CudaPackedRows) * 6u * sizeof(int32_t), nullptr));
    vision_tower = std::move(tower);
    fprintf(stderr, "[hy4_flash rank=%d] vision tower: %.2f GiB for images of up to %d patches\n",
            tp_rank, static_cast<double>(vision_tower->device_bytes) / (1024.0 * 1024.0 * 1024.0), max_patches);
}

bool Hy4FlashModel::preprocess_images(const json::Value& req, std::vector<PreprocessedImage>& images) const {
    return hy4_vision::preprocess_request(req, vision_cfg, images);
}

void Hy4FlashModel::clear_slot_vision(int slot_id) {
    if (slot_id < 0 || slot_id >= static_cast<int>(slots.size())) return;
    auto& slot = slots[static_cast<size_t>(slot_id)];
    slot.rope_thw.clear();
    slot.rope_delta = 0;
    slot.image_spans.clear();
    slot.images.clear();
}

void Hy4FlashModel::prepare_slot_mrope(
    int slot_id, const std::vector<PreprocessedImage>& images, const std::vector<int32_t>& prompt_ids, int32_t) {
    if (slot_id < 0 || slot_id >= max_slots) throw std::runtime_error("Hy4Flash invalid slot_id");
    clear_slot_vision(slot_id);
    if (images.empty()) return;
    if (!has_vision()) throw std::runtime_error("Hy4Flash: the loaded checkpoint has no vision tower");
    const auto spans = hy4_vision::find_spans(prompt_ids, images, vision_cfg);
    auto rope = hy4_vision::build_rope_positions(static_cast<int>(prompt_ids.size()), spans, images);
    auto& slot = slots[static_cast<size_t>(slot_id)];
    slot.rope_thw = std::move(rope.thw);
    slot.rope_delta = rope.delta;
}

void Hy4FlashModel::prepare_slot_vision(
    int slot_id, const std::vector<PreprocessedImage>& images, const std::vector<int32_t>& prompt_ids,
    int32_t image_token_id) {
    prepare_slot_mrope(slot_id, images, prompt_ids, image_token_id);
    if (images.empty()) return;
    auto& slot = slots[static_cast<size_t>(slot_id)];
    try {
        for (const auto& image : images) slot.images.push_back(encode_image(image));
    } catch (...) {
        clear_slot_vision(slot_id);
        throw;
    }
    slot.image_spans = hy4_vision::find_spans(prompt_ids, images, vision_cfg);
}

std::shared_ptr<Hy4FlashImageRows> Hy4FlashModel::encode_image(const PreprocessedImage& image) {
    const auto hit = std::find_if(image_cache.begin(), image_cache.end(), [&image](const auto& entry) {
        return image.content_hash != 0u && entry->hash == image.content_hash && entry->tokens == image.num_tokens();
    });
    if (hit != image_cache.end()) {
        std::rotate(image_cache.begin(), hit, hit + 1);
        return image_cache.front();
    }
    const int merge = vision_cfg.merge;
    if (image.num_tokens() != image.vit_grid_h / merge * (image.vit_grid_w / merge + 1)) {
        throw std::runtime_error("Hy4Flash vision: unexpected image token count");
    }
    auto out = std::make_shared<Hy4FlashImageRows>();
    out->hash = image.content_hash;
    out->tokens = image.num_tokens();
    void* rows = nullptr;
    hy4_cuda_check(
        cudaMalloc(&rows, static_cast<size_t>(out->tokens) * cfg.hidden_size * sizeof(__nv_bfloat16)), "image_rows");
    out->rows = static_cast<__nv_bfloat16*>(rows);
    hy4_cuda::launch_vision_encode(*vision_tower, image, out->rows, stream);
    hy4_cuda_check(cudaStreamSynchronize(stream), "vision_encode");
    image_cache.insert(image_cache.begin(), out);
    if (image_cache.size() > kHy4CachedImages) image_cache.pop_back();
    return out;
}

void Hy4FlashModel::write_rope_position(int slot_id, int pos, int32_t* thw) const {
    const auto& slot = slots[static_cast<size_t>(slot_id)];
    const size_t at = static_cast<size_t>(pos) * 3u;
    for (size_t axis = 0; axis < 3u; ++axis) {
        thw[axis] = at < slot.rope_thw.size() ? slot.rope_thw[at + axis] : pos + slot.rope_delta;
    }
}

void Hy4FlashModel::upload_rope_rows(const int32_t* row_slots, const int32_t* row_positions, int n) {
    if (!has_vision()) return;
    const int R = cfg.compressed_indexer_compress_ratio;
    int32_t* h_group = h_pinned_rope + 3 * hy4_cuda::kHy4CudaPackedRows;
    for (int t = 0; t < n; ++t) {
        write_rope_position(row_slots[t], row_positions[t], h_pinned_rope + 3 * t);
        write_rope_position(row_slots[t], row_positions[t] / R * R, h_group + 3 * t);
    }
    hy4_cuda_check(
        cudaMemcpyAsync(
            d_rope_thw, h_pinned_rope, static_cast<size_t>(n) * 3u * sizeof(int32_t), cudaMemcpyHostToDevice, stream),
        "rope_rows_h2d");
    hy4_cuda_check(
        cudaMemcpyAsync(
            d_group_rope_thw, h_group, static_cast<size_t>(n) * 3u * sizeof(int32_t), cudaMemcpyHostToDevice, stream),
        "group_rope_rows_h2d");
}

void Hy4FlashModel::upload_rope_chunk(int slot_id, int start_pos, int T) {
    if (!has_vision()) return;
    auto& thw = h_chunk_rope;
    thw.resize(static_cast<size_t>(T) * 3u);
    for (int t = 0; t < T; ++t) write_rope_position(slot_id, start_pos + t, thw.data() + 3 * t);
    hy4_cuda_check(
        cudaMemcpyAsync(d_rope_thw, thw.data(), thw.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream),
        "rope_chunk_h2d");
    const int R = cfg.compressed_indexer_compress_ratio;
    const int g_start = start_pos / R;
    const int groups = (start_pos + T) / R - g_start;
    if (groups <= 0) return;
    auto& group_thw = h_chunk_group_rope;
    group_thw.resize(static_cast<size_t>(groups) * 3u);
    for (int g = 0; g < groups; ++g) write_rope_position(slot_id, (g_start + g) * R, group_thw.data() + 3 * g);
    hy4_cuda_check(
        cudaMemcpyAsync(
            d_group_rope_thw, group_thw.data(), group_thw.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream),
        "group_rope_chunk_h2d");
}

bool Hy4FlashModel::chunk_has_image(int slot_id, int start_pos, int T) const {
    const auto& spans = slots[static_cast<size_t>(slot_id)].image_spans;
    return std::any_of(spans.begin(), spans.end(), [=](const hy4_vision::ImageSpan& s) {
        return s.token_start < start_pos + T && start_pos < s.token_start + s.tokens;
    });
}

void Hy4FlashModel::splice_images(int slot_id, int start_pos, int T) {
    if (!chunk_has_image(slot_id, start_pos, T)) return;
    const auto& slot = slots[static_cast<size_t>(slot_id)];
    auto& rows = h_chunk_image_rows;
    rows.resize(static_cast<size_t>(T));
    for (int t = 0; t < T; ++t) {
        rows[static_cast<size_t>(t)] = -1;
        for (const auto& s : slot.image_spans) {
            const int row = start_pos + t - s.token_start;
            if (row >= 0 && row < s.tokens) rows[static_cast<size_t>(t)] = row;
        }
    }
    hy4_cuda_check(
        cudaMemcpyAsync(d_image_rows, rows.data(), rows.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream),
        "image_rows_h2d");
    for (const auto& s : slot.image_spans) {
        const int first = std::max(start_pos, s.token_start) - start_pos;
        const int last = std::min(start_pos + T, s.token_start + s.tokens) - start_pos;
        if (first >= last) continue;
        hy4_cuda::launch_splice_image_rows(
            d_image_rows + first, slot.images[static_cast<size_t>(s.image)]->rows,
            d_hc_res + static_cast<size_t>(first) * cfg.hc_mult * cfg.hidden_size, last - first, cfg.hc_mult,
            cfg.hidden_size, stream);
    }
}

void Hy4FlashModel::skip_engram_rows(const int32_t* tokens, int n, int32_t* hashes) const {
    const ptrdiff_t heads = cfg.engram_total_heads();
    for (int t = 0; t < n; ++t) {
        if (std::find(engram_skip_ids.begin(), engram_skip_ids.end(), tokens[t]) != engram_skip_ids.end()) {
            std::fill(hashes + t * heads, hashes + (t + 1) * heads, -1);
        }
    }
}

}
