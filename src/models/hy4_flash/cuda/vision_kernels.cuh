#pragma once
#include "models/hy4_flash/cuda/dfly_kernels.cuh"
#include "models/hy4_flash/cuda/kernels.cuh"
#include "models/hy4_flash/vision.hpp"
#include <cstddef>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <vector>

namespace ink {
namespace hy4_cuda {

/**
 * Rotary positions per row, `[T, 3]` in time, height, width order. They are separate from the token index that
 * addresses the KV cache. A null `d_thw` rotates by the token index, which is the text-only path. The interleaved
 * sections give rotary pair `i` the axis `i % 3` while that axis has pairs left, and time otherwise.
 */
struct Hy4RopeRows {
    const int32_t* d_thw = nullptr;
    int height_pairs = 10;
    int width_pairs = 10;
};

/** Device BF16 weights of one vision encoder block. */
struct VisionBlock {
    __nv_bfloat16 *norm1_w = nullptr, *norm1_b = nullptr;
    __nv_bfloat16 *q_w = nullptr, *q_b = nullptr;
    __nv_bfloat16 *k_w = nullptr, *k_b = nullptr;
    __nv_bfloat16 *v_w = nullptr, *v_b = nullptr;
    __nv_bfloat16 *o_w = nullptr, *o_b = nullptr;
    __nv_bfloat16 *norm2_w = nullptr, *norm2_b = nullptr;
    __nv_bfloat16 *fc1_w = nullptr, *fc1_b = nullptr;
    __nv_bfloat16 *fc2_w = nullptr, *fc2_b = nullptr;
};

/** Device vision tower with its scratch for images of up to `max_patches` patches. */
struct VisionTower {
    hy4_vision::VisionConfig cfg;
    __nv_bfloat16 *patch_w = nullptr, *patch_b = nullptr;
    __nv_bfloat16* position = nullptr;
    std::vector<VisionBlock> blocks;
    __nv_bfloat16* merger_norm = nullptr;
    __nv_bfloat16 *proj0_w = nullptr, *proj0_b = nullptr;
    __nv_bfloat16 *proj2_w = nullptr, *proj2_b = nullptr;
    __nv_bfloat16* newline = nullptr;
    float* scratch = nullptr;
    int max_patches = 0;
    size_t device_bytes = 0u;
};

/** Uploads the `vit.*` tensors and allocates scratch for `max_patches` patches. */
inline void load_vision_tower(
    const fitq2::Fitq2ModelArchive& /*archive*/, const hy4_vision::VisionConfig& /*cfg*/, int /*max_patches*/,
    VisionTower& /*out*/) {
    hy4_vision::not_implemented("load_vision_tower");
}

/** Frees the device buffers of `tower` and resets it. */
inline void free_vision_tower(VisionTower& /*tower*/) {
    hy4_vision::not_implemented("free_vision_tower");
}

/** Projects `[patches, channels, patch, patch]` FP32 patches and adds the resampled positions, giving `[patches, hidden]`. */
inline void launch_vision_embed(
    const VisionTower& /*tower*/, const float* /*patches*/, int /*patch_rows*/, int /*patch_cols*/, float* /*x*/,
    cudaStream_t /*stream*/) {
    hy4_vision::not_implemented("launch_vision_embed");
}

/** Applies encoder block `layer` in place to `[patches, hidden]`. */
inline void launch_vision_block(
    const VisionTower& /*tower*/, int /*layer*/, int /*patches*/, float* /*x*/, cudaStream_t /*stream*/) {
    hy4_vision::not_implemented("launch_vision_block");
}

/** Merges and projects `[patches, hidden]` to `[rows * (cols + 1), out_hidden]` with a newline ending each row. */
inline void launch_vision_merge(
    const VisionTower& /*tower*/, int /*patch_rows*/, int /*patch_cols*/, const float* /*x*/, __nv_bfloat16* /*out*/,
    cudaStream_t /*stream*/) {
    hy4_vision::not_implemented("launch_vision_merge");
}

/** Encodes one preprocessed host image to `[total_tokens, out_hidden]`. Throws when it exceeds `max_patches`. */
inline void launch_vision_encode(
    const VisionTower& /*tower*/, const PreprocessedImage& /*image*/, __nv_bfloat16* /*out*/, cudaStream_t /*stream*/) {
    hy4_vision::not_implemented("launch_vision_encode");
}

/** Applies the exact GELU `x * Phi(x)` used by the encoder blocks and the projector. */
inline void launch_vision_gelu(const float* /*x*/, float* /*y*/, int /*n*/, cudaStream_t /*stream*/) {
    hy4_vision::not_implemented("launch_vision_gelu");
}

/** Overwrites all `hc` residual streams of each row `t` with `image_rows[t] >= 0` by that image embedding row. */
inline void launch_splice_image_rows(
    const int32_t* /*image_rows*/, const __nv_bfloat16* /*embeds*/, __nv_bfloat16* /*hc_res*/, int /*T*/, int /*hc*/,
    int /*H*/, cudaStream_t /*stream*/) {
    hy4_vision::not_implemented("launch_splice_image_rows");
}

/** Device weights read by the Engram gate, in the layout of `hy4_engram_gate_add_kernel`. */
struct EngramGateWeights {
    const __nv_bfloat16* proj_b = nullptr;
    const __nv_bfloat16* key_norm = nullptr;
    const __nv_bfloat16* query_norm = nullptr;
    const __nv_bfloat16* pre_gamma = nullptr;
    const __nv_bfloat16* hc_scales = nullptr;
};

/**
 * Applies the Engram gate and leaves `hc_res[t]` unchanged where `hashes[t * heads]` is negative. Zeroing the lookup
 * alone does not do that, because the gate adds the value bias.
 */
inline void launch_engram_gate_add(
    const __nv_bfloat16* /*proj*/, const EngramGateWeights& /*weights*/, const int32_t* /*hashes*/, int /*heads*/,
    __nv_bfloat16* /*hc_res*/, int /*T*/, int /*hc*/, int /*H*/, float /*eps*/, cudaStream_t /*stream*/) {
    hy4_vision::not_implemented("launch_engram_gate_add");
}

/**
 * Normalizes and rotates `[T, 576]` MLA keys into a BF16 cache. Rows are written at their token index modulo
 * `kv_cap`, whatever their rotary position is.
 */
inline void launch_mla_kv_rope(
    const __nv_bfloat16* /*kv_a*/, const __nv_bfloat16* /*kv_norm_w*/, __nv_bfloat16* /*kv_cache*/,
    __nv_bfloat16* const* /*kv_by_slot*/, int /*T*/, Hy4RowMap /*rows*/, int /*kv_cap*/, Hy4RopeRows /*rope*/,
    float /*theta*/, float /*eps*/, cudaStream_t /*stream*/) {
    hy4_vision::not_implemented("launch_mla_kv_rope");
}

/** FP8 form of `launch_mla_kv_rope`, with separate latent and rotary scales `[kv_cap, 2]`. */
inline void launch_mla_kv_rope_fp8(
    const __nv_bfloat16* /*kv_a*/, const __nv_bfloat16* /*kv_norm_w*/, uint8_t* /*kv_cache*/,
    uint8_t* const* /*kv_by_slot*/, float* /*kv_scale*/, float* const* /*kv_scale_by_slot*/, int /*T*/,
    Hy4RowMap /*rows*/, int /*kv_cap*/, Hy4RopeRows /*rope*/, float /*theta*/, float /*eps*/, cudaStream_t /*stream*/) {
    hy4_vision::not_implemented("launch_mla_kv_rope_fp8");
}

/** Rotates the positional part of `[T, heads, 256]` queries into columns 512 to 575 of `q_mla`. */
inline void launch_mla_q_rope(
    const __nv_bfloat16* /*q_b*/, __nv_bfloat16* /*q_mla*/, int /*T*/, int /*heads*/, Hy4RowMap /*rows*/,
    Hy4RopeRows /*rope*/, float /*theta*/, cudaStream_t /*stream*/) {
    hy4_vision::not_implemented("launch_mla_q_rope");
}

/** Absorbs the key projection into the queries and rotates their positional part, for decode-sized `T`. */
inline void launch_mla_absorb_q_rope(
    const __nv_bfloat16* /*q_b*/, const __nv_bfloat16* /*kv_b*/, __nv_bfloat16* /*q_mla*/, int /*T*/, int /*heads*/,
    Hy4RowMap /*rows*/, Hy4RopeRows /*rope*/, float /*theta*/, cudaStream_t /*stream*/) {
    hy4_vision::not_implemented("launch_mla_absorb_q_rope");
}

/** Normalizes and rotates the keys of a DFly2.1 draft block into its local rows. */
inline void launch_dfly_kv_rope(
    const __nv_bfloat16* /*kv_a*/, const __nv_bfloat16* /*kv_norm_w*/, __nv_bfloat16* /*draft_kv_block*/, int /*Q*/,
    int /*anchor_pos*/, Hy4RopeRows /*rope*/, float /*theta*/, float /*eps*/, cudaStream_t /*stream*/) {
    hy4_vision::not_implemented("launch_dfly_kv_rope");
}

}
}
