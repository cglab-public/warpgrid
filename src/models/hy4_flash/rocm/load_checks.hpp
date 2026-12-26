#pragma once
#include "models/hy4_flash/fitq2_layout.hpp"
#include "models/hy4_flash/vision.hpp"
#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

namespace ink {
namespace hy4_rocm {

/** Experts per layer that the grouping kernel `quant_moe_group_slots_kernel` can count. */
inline constexpr int kMaxExperts = 512;

/** Channels in one block of the FITQ2 input rotation. */
inline constexpr uint32_t kRotation = 128u;

/** Throws unless `arch` with this wave size is a gfx11 GPU, whose matrix instructions every kernel of the engine needs. */
inline void check_device(const std::string& arch, int wave_size) {
    if (arch.rfind("gfx11", 0) == 0 && wave_size == 32) return;
    throw std::runtime_error(
        "Hy4Flash ROCm: found GPU " + arch + " with wave size " + std::to_string(wave_size) +
        "; a gfx11 GPU with wave size 32 is needed");
}

/** Throws when a size of the text model exceeds what the kernels and scratch buffers of the engine support. */
inline void check_text_geometry(const Hy4FlashConfig& cfg) {
    const auto require = [](bool ok, const char* rule) {
        if (!ok) throw std::runtime_error(std::string("Hy4Flash ROCm: unsupported model size; needed: ") + rule);
    };
    const int ratio = cfg.compressed_indexer_compress_ratio;
    const int topk = cfg.compressed_indexer_candidate_topk;
    require(cfg.n_routed_experts <= kMaxExperts, "n_routed_experts <= 512");
    require(cfg.num_experts_per_tok <= 64, "num_experts_per_tok <= 64");
    require(cfg.moe_intermediate_size <= 2048, "moe_intermediate_size <= 2048, for the rotation of the expert activations");
    require(cfg.num_attention_heads <= 64 && cfg.swa_num_attention_heads <= 64, "at most 64 attention heads");
    require(
        cfg.swa_qk_nope_head_dim == cfg.qk_nope_head_dim && cfg.swa_qk_rope_head_dim == cfg.qk_rope_head_dim &&
            cfg.swa_v_head_dim == cfg.v_head_dim,
        "the same head sizes in sliding-window and full attention");
    require(ratio >= 1 && ratio <= 8, "compressed_indexer_compress_ratio <= 8");
    require(cfg.compressed_indexer_num_attention_heads >= 1 && cfg.compressed_indexer_num_attention_heads <= 16,
            "1 to 16 compressed_indexer_num_attention_heads");
    require(topk >= 2 * ratio && topk % ratio == 0, "compressed_indexer_candidate_topk of at least two groups, in whole groups");
    require(cfg.hc_mult >= 1 && cfg.hc_mult <= 8 && cfg.hc_mult * cfg.hidden_size % 4 == 0, "1 to 8 residual streams");
}

/** Throws when the vision tower does not fit the merger, its scratch, or the text embeddings of width `hidden`. */
inline void check_vision_geometry(const hy4_vision::VisionConfig& cfg, int hidden) {
    if (cfg.out_hidden == hidden && cfg.merge == 2 && cfg.out_hidden <= 4 * cfg.hidden) return;
    throw std::runtime_error(
        "Hy4Flash ROCm: unsupported vision tower with width " + std::to_string(cfg.hidden) + ", output width " +
        std::to_string(cfg.out_hidden) + " and merge size " + std::to_string(cfg.merge) + " for a text model of width " +
        std::to_string(hidden));
}

/** Returns the widest row that the buffers of the dense, shared, latent and draft MLPs hold. */
inline int widest_mlp_row(const Hy4FlashConfig& cfg, int draft_intermediate) {
    return std::max(
        {cfg.intermediate_size, draft_intermediate, cfg.moe_intermediate_size * std::max(1, cfg.n_shared_experts),
         cfg.routed_expert_hidden_size});
}

/** Preprocesses the images of a chat request. Without a vision tower, only requests that contain no image are accepted. */
inline bool preprocess_images(
    const json::Value& request, const hy4_vision::VisionConfig& cfg, bool has_tower, std::vector<PreprocessedImage>& images) {
    return hy4_vision::preprocess_request(request, cfg, images) && (has_tower || images.empty());
}

/**
 * Throws unless every packed matrix that the engine loads has the input rotation of the kernels and every tensor the bytes that its
 * shape and code need. The matrices of the drafter are loaded only with `drafter`.
 */
inline void check_payloads(const fitq2::Fitq2ModelArchive& archive, bool drafter) {
    const auto expect = [&](const std::string& name, const char* part, size_t bytes) {
        const size_t found = archive.part_bytes(name, part);
        if (found != bytes) {
            throw std::runtime_error(
                "Hy4Flash ROCm: " + name + "." + part + " has " + std::to_string(found) + " bytes instead of " +
                std::to_string(bytes));
        }
    };
    for (const auto& [name, r] : archive.manifest().tensors) {
        if (r.kind == fitq2::Fitq2Kind::Packed) {
            const bool loaded = drafter || name.rfind("model.dfly_layers.", 0) != 0;
            if (loaded && r.rot_in > 1u && r.rot_in != kRotation) {
                throw std::runtime_error(
                    "Hy4Flash ROCm: " + name + " rotates its input in blocks of " + std::to_string(r.rot_in) + "; blocks of " +
                    std::to_string(kRotation) + " are supported");
            }
            const auto rows = static_cast<size_t>(r.shape.at(0));
            const auto cols = static_cast<size_t>(r.shape.at(1));
            expect(name, "streams", fitq2::packed_stream_bytes(fitq2::lookup(r.code_id), rows, cols));
        } else {
            expect(name, r.kind == fitq2::Fitq2Kind::Signs ? "bits" : "data", hy4_fitq2::record_payload_bytes(r));
        }
    }
}

/**
 * Returns the bytes of `tables` that go to system memory when they are placed in order. A table is never split: it goes
 * to VRAM only when more than `reserve` bytes of `vram` stay free after it.
 */
inline size_t host_table_bytes(const std::vector<size_t>& tables, size_t vram, size_t reserve) {
    size_t host = 0u;
    for (const size_t bytes : tables) {
        if (vram > reserve && vram - reserve > bytes) {
            vram -= bytes;
        } else {
            host += bytes;
        }
    }
    return host;
}

/** Throws when `needed` bytes of system memory exceed `available`. An `available` of 0 means unknown. */
inline void check_host_memory(size_t needed, size_t available) {
    if (available == 0u || needed <= available) return;
    throw std::runtime_error(
        "Hy4Flash ROCm: loading needs " + std::to_string(needed >> 20) + " MiB of system memory for scratch, buffers and Engram tables, and " +
        std::to_string(available >> 20) + " MiB are available; lower --max-seq-len or --max-slots");
}

}
}
