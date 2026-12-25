#pragma once
#include "models/hy4_flash/cuda/device_arena.hpp"
#include "models/hy4_flash/cuda/dfly_kernels.cuh"
#include "models/hy4_flash/cuda/kernels.cuh"
#include "models/hy4_flash/vision.hpp"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>
#include <vector>

namespace ink {
namespace hy4_cuda {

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

/**
 * Device vision tower with its scratch for images of up to `max_patches` patches. The scratch holds six work areas
 * of `area` values, then `aux` values shared by one FP32 weight matrix and one block of attention scores.
 */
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
    size_t area = 0u;
    size_t aux = 0u;
    cublasHandle_t cublas = nullptr;
    int max_patches = 0;
    size_t device_bytes = 0u;
    DeviceArena* arena = nullptr;

    float* work(int index) const noexcept { return scratch + static_cast<size_t>(index) * area; }
    float* aux_work() const noexcept { return work(6); }
};

/** Throws a runtime error naming `what` when a CUDA call failed. */
inline void vision_cuda_check(cudaError_t err, const char* what) {
    if (err != cudaSuccess)
        throw std::runtime_error(std::string("Hy4Flash vision CUDA error (") + what + "): " + cudaGetErrorString(err));
}

/** Throws a runtime error naming `what` when a cuBLAS call failed. */
inline void vision_cublas_check(cublasStatus_t status, const char* what) {
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(
            std::string("Hy4Flash vision cuBLAS error (") + what + "): " + std::to_string(static_cast<int>(status)));
}

/** Calls `visit(member, name, values)` for every weight of `tower`, with its checkpoint name and element count. */
template <typename F>
inline void for_each_vision_weight(VisionTower& tower, F&& visit) {
    const auto& c = tower.cfg;
    const size_t hidden = static_cast<size_t>(c.hidden), inner = static_cast<size_t>(c.intermediate);
    const size_t merged = static_cast<size_t>(c.merged_hidden()), out = static_cast<size_t>(c.out_hidden);
    const size_t edge = static_cast<size_t>(c.position_edge);
    const auto affine = [&](__nv_bfloat16*& w, __nv_bfloat16*& b, const std::string& name, size_t rows, size_t cols) {
        visit(w, name + ".weight", rows * cols);
        visit(b, name + ".bias", rows);
    };
    affine(tower.patch_w, tower.patch_b, "vit.embeddings.patch_embedding", hidden, static_cast<size_t>(c.patch_dim()));
    visit(tower.position, "vit.embeddings.position_embedding.weight", (edge * edge + 1u) * hidden);
    for (size_t l = 0; l < tower.blocks.size(); ++l) {
        auto& b = tower.blocks[l];
        const std::string base = "vit.layers." + std::to_string(l) + ".";
        affine(b.norm1_w, b.norm1_b, base + "input_layernorm", hidden, 1u);
        affine(b.q_w, b.q_b, base + "self_attn.q_proj", hidden, hidden);
        affine(b.k_w, b.k_b, base + "self_attn.k_proj", hidden, hidden);
        affine(b.v_w, b.v_b, base + "self_attn.v_proj", hidden, hidden);
        affine(b.o_w, b.o_b, base + "self_attn.o_proj", hidden, hidden);
        affine(b.norm2_w, b.norm2_b, base + "post_attention_layernorm", hidden, 1u);
        affine(b.fc1_w, b.fc1_b, base + "mlp.dense_h_to_4h", inner, hidden);
        affine(b.fc2_w, b.fc2_b, base + "mlp.dense_4h_to_h", hidden, inner);
    }
    visit(tower.merger_norm, "vit.perceive.norm.weight", hidden);
    affine(tower.proj0_w, tower.proj0_b, "vit.perceive.proj.0", merged, merged);
    affine(tower.proj2_w, tower.proj2_b, "vit.perceive.proj.2", out, merged);
    visit(tower.newline, "vit.perceive.image_newline", out);
}

/** Sets the scratch sizes of `tower` for `max_patches` patches and returns the scratch bytes. */
inline size_t plan_vision_scratch(VisionTower& tower, int max_patches) {
    const auto& cfg = tower.cfg;
    if (max_patches < cfg.merge * cfg.merge) throw std::invalid_argument("Hy4Flash vision: patch limit is too small");
    size_t largest = 0u;
    for_each_vision_weight(tower, [&](__nv_bfloat16*& w, const std::string&, size_t values) {
        if (&w != &tower.position) largest = std::max(largest, values);
    });
    constexpr size_t kScoreRows = 128u;
    const size_t patches = static_cast<size_t>(max_patches);
    const size_t per_cell = static_cast<size_t>(cfg.merge * cfg.merge);
    tower.area = std::max(
        {patches * static_cast<size_t>(std::max(cfg.hidden, cfg.patch_dim())),
         (patches / per_cell + 1u) * static_cast<size_t>(cfg.out_hidden), static_cast<size_t>(cfg.intermediate)});
    tower.aux = std::max(largest, static_cast<size_t>(cfg.heads) * patches * std::min(patches, kScoreRows));
    return (6u * tower.area + tower.aux) * sizeof(float);
}

/** Frees the device buffers of `tower` and resets it. */
inline void free_vision_tower(VisionTower& tower) {
    const auto release = [&tower](void* p) {
        if (tower.arena != nullptr) tower.arena->free(p);
        else cudaFree(p);
    };
    for_each_vision_weight(tower, [&](__nv_bfloat16*& w, const std::string&, size_t) { release(w); });
    release(tower.scratch);
    if (tower.cublas != nullptr) cublasDestroy(tower.cublas);
    tower = VisionTower{};
}

/** Uploads the `vit.*` tensors and allocates scratch for `max_patches` patches. */
inline void load_vision_tower(
    const fitq2::Fitq2ModelArchive& archive, const hy4_vision::VisionConfig& cfg, int max_patches,
    VisionTower& out, DeviceArena* arena = nullptr) {
    free_vision_tower(out);
    out.arena = arena;
    out.cfg = cfg;
    out.blocks.resize(static_cast<size_t>(cfg.layers));
    const size_t scratch_bytes = plan_vision_scratch(out, max_patches);
    const auto allocate = [&out, arena](auto*& p, size_t values) {
        const size_t bytes = values * sizeof(*p);
        void* raw = nullptr;
        vision_cuda_check(arena != nullptr ? arena->allocate(&raw, bytes) : cudaMalloc(&raw, bytes), "allocation");
        p = static_cast<std::remove_reference_t<decltype(p)>>(raw);
        out.device_bytes += bytes;
    };
    try {
        std::vector<uint16_t> host;
        for_each_vision_weight(out, [&](__nv_bfloat16*& w, const std::string& name, size_t values) {
            hy4_fitq2::read_tensor_as_bf16(archive, name, host);
            if (host.size() != values) throw std::runtime_error("Hy4Flash vision: unexpected size of tensor " + name);
            allocate(w, values);
            vision_cuda_check(cudaMemcpy(w, host.data(), values * sizeof(uint16_t), cudaMemcpyHostToDevice), "upload");
        });
        allocate(out.scratch, scratch_bytes / sizeof(float));
        vision_cublas_check(cublasCreate(&out.cublas), "handle");
        out.max_patches = max_patches;
    } catch (...) {
        free_vision_tower(out);
        throw;
    }
}

/** Widens `n` BF16 values to FP32. */
__global__ void hy4_vision_widen_kernel(const __nv_bfloat16* __restrict__ x, float* __restrict__ y, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __bfloat162float(x[i]);
}

/** Adds the `[width]` bias to every row, then writes the exact GELU of the sum when `gelu` is set. */
__global__ void hy4_vision_bias_kernel(float* __restrict__ y, const __nv_bfloat16* __restrict__ b, size_t n, int width, bool gelu) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = y[i] + __bfloat162float(b[i % static_cast<size_t>(width)]);
    y[i] = gelu ? 0.5f * v * erfcf(-v * M_SQRT1_2f) : v;
}

/** Adds `y` to `x` element by element. */
__global__ void hy4_vision_add_kernel(float* __restrict__ x, const float* __restrict__ y, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) x[i] += y[i];
}

/** Writes the exact GELU of `n` values. */
__global__ void hy4_vision_gelu_kernel(const float* x, float* y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = 0.5f * x[i] * erfcf(-x[i] * M_SQRT1_2f);
}

/** Layer normalization of one row per block. */
__global__ void hy4_vision_layer_norm_kernel(
    const float* __restrict__ x, const __nv_bfloat16* __restrict__ w, const __nv_bfloat16* __restrict__ b,
    float* __restrict__ y, int hidden, float eps) {
    const float* src = x + static_cast<size_t>(blockIdx.x) * hidden;
    float* dst = y + static_cast<size_t>(blockIdx.x) * hidden;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) sum += src[i];
    const float mean = hy4_dfly_block_reduce_sum(sum) / static_cast<float>(hidden);
    float square = 0.0f;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) square += (src[i] - mean) * (src[i] - mean);
    const float inv = rsqrtf(hy4_dfly_block_reduce_sum(square) / static_cast<float>(hidden) + eps);
    for (int i = threadIdx.x; i < hidden; i += blockDim.x)
        dst[i] = (src[i] - mean) * inv * __bfloat162float(w[i]) + __bfloat162float(b[i]);
}

/** Softmax over one row of attention scores per block. */
__global__ void hy4_vision_softmax_kernel(float* scores, int patches) {
    float* row = scores + static_cast<size_t>(blockIdx.x) * patches;
    __shared__ float s_max[8];
    float top = -CUDART_INF_F;
    for (int i = threadIdx.x; i < patches; i += blockDim.x) top = fmaxf(top, row[i]);
    for (int mask = 16; mask > 0; mask >>= 1) top = fmaxf(top, __shfl_xor_sync(0xFFFFFFFFu, top, mask));
    if ((threadIdx.x & 31) == 0) s_max[threadIdx.x >> 5] = top;
    __syncthreads();
    top = s_max[0];
    for (int w = 1; w < 8; ++w) top = fmaxf(top, s_max[w]);
    float sum = 0.0f;
    for (int i = threadIdx.x; i < patches; i += blockDim.x) {
        const float e = expf(row[i] - top);
        row[i] = e;
        sum += e;
    }
    const float inv = 1.0f / hy4_dfly_block_reduce_sum(sum);
    for (int i = threadIdx.x; i < patches; i += blockDim.x) row[i] *= inv;
}

/** Adds the bilinear sample of the learned position grid to one patch per block. */
__global__ void hy4_vision_position_kernel(
    const __nv_bfloat16* __restrict__ grid, const hy4_vision::PositionSample* __restrict__ rows,
    const hy4_vision::PositionSample* __restrict__ cols, float* __restrict__ x, int patch_cols, int edge, int hidden) {
    const int patch = blockIdx.x;
    const hy4_vision::PositionSample r = rows[patch / patch_cols];
    const hy4_vision::PositionSample c = cols[patch % patch_cols];
    const __nv_bfloat16* a = grid + (static_cast<size_t>(r.low) * edge + c.low) * hidden;
    const __nv_bfloat16* b = grid + (static_cast<size_t>(r.low) * edge + c.high) * hidden;
    const __nv_bfloat16* d = grid + (static_cast<size_t>(r.high) * edge + c.low) * hidden;
    const __nv_bfloat16* e = grid + (static_cast<size_t>(r.high) * edge + c.high) * hidden;
    float* dst = x + static_cast<size_t>(patch) * hidden;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        const float top = (1.0f - c.weight) * __bfloat162float(a[i]) + c.weight * __bfloat162float(b[i]);
        const float low = (1.0f - c.weight) * __bfloat162float(d[i]) + c.weight * __bfloat162float(e[i]);
        dst[i] += (1.0f - r.weight) * top + r.weight * low;
    }
}

/** RMS-normalizes one patch per block and places it in its merged cell, grouped by channel then by cell position. */
__global__ void hy4_vision_merge_kernel(
    const float* __restrict__ x, const __nv_bfloat16* __restrict__ norm, float* __restrict__ cells, int patch_cols,
    int merge, int hidden, float eps) {
    const int patch = blockIdx.x;
    const int row = patch / patch_cols;
    const int col = patch % patch_cols;
    const float* src = x + static_cast<size_t>(patch) * hidden;
    float square = 0.0f;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) square += src[i] * src[i];
    const float inv = rsqrtf(hy4_dfly_block_reduce_sum(square) / static_cast<float>(hidden) + eps);
    const int per_cell = merge * merge;
    float* cell = cells + (static_cast<size_t>(row / merge) * (patch_cols / merge) + col / merge) * hidden * per_cell;
    const int offset = (row % merge) * merge + col % merge;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x)
        cell[i * per_cell + offset] = src[i] * inv * __bfloat162float(norm[i]);
}

/** Adds the projector bias and writes one output row per block, using the newline embedding after the last column. */
__global__ void hy4_vision_emit_kernel(
    const float* __restrict__ projected, const __nv_bfloat16* __restrict__ bias,
    const __nv_bfloat16* __restrict__ newline, __nv_bfloat16* __restrict__ out, int cols, int width) {
    const int token = blockIdx.x;
    const int row = token / (cols + 1);
    const int col = token % (cols + 1);
    const float* src = projected + (static_cast<size_t>(row) * cols + col) * width;
    __nv_bfloat16* dst = out + static_cast<size_t>(token) * width;
    for (int i = threadIdx.x; i < width; i += blockDim.x)
        dst[i] = col == cols ? newline[i] : __float2bfloat16(src[i] + __bfloat162float(bias[i]));
}

/** Returns the block count that covers `n` items with `per_block` items each. */
inline unsigned int vision_blocks(size_t n, size_t per_block) {
    return static_cast<unsigned int>((n + per_block - 1u) / per_block);
}

/** Computes `y = x @ w^T` for `[rows, in]` inputs, widening the BF16 weights into the shared scratch first. */
inline void launch_vision_matmul(
    const VisionTower& tower, const __nv_bfloat16* w, const float* x, float* y, int rows, int in, int out,
    cudaStream_t stream) {
    const size_t values = static_cast<size_t>(in) * out;
    hy4_vision_widen_kernel<<<vision_blocks(values, 256u), 256, 0, stream>>>(w, tower.aux_work(), values);
    const float one = 1.0f, zero = 0.0f;
    vision_cublas_check(cublasSetStream(tower.cublas, stream), "stream");
    vision_cublas_check(
        cublasSgemm(tower.cublas, CUBLAS_OP_T, CUBLAS_OP_N, out, rows, in, &one, tower.aux_work(), in, x, in, &zero, y, out),
        "projection");
}

/** Computes `y = x @ w^T + b`, followed by the exact GELU when `gelu` is set. */
inline void launch_vision_affine(
    const VisionTower& tower, const __nv_bfloat16* w, const __nv_bfloat16* b, const float* x, float* y, int rows,
    int in, int out, bool gelu, cudaStream_t stream) {
    launch_vision_matmul(tower, w, x, y, rows, in, out, stream);
    const size_t n = static_cast<size_t>(rows) * out;
    hy4_vision_bias_kernel<<<vision_blocks(n, 256u), 256, 0, stream>>>(y, b, n, out, gelu);
}

/** Projects `[patches, channels, patch, patch]` FP32 patches and adds the resampled positions, giving `[patches, hidden]`. */
inline void launch_vision_embed(
    const VisionTower& tower, const float* patches, int patch_rows, int patch_cols, float* x,
    cudaStream_t stream) {
    const auto& cfg = tower.cfg;
    const int count = patch_rows * patch_cols;
    launch_vision_affine(
        tower, tower.patch_w, tower.patch_b, patches, x, count, cfg.patch_dim(), cfg.hidden, false, stream);
    const int edge = cfg.position_edge;
    std::vector<hy4_vision::PositionSample> samples;
    if (patch_rows == edge && patch_cols == edge) {
        for (int axis = 0; axis < 2; ++axis)
            for (int i = 0; i < edge; ++i) samples.push_back({i, i, 0.0f});
    } else {
        samples = hy4_vision::position_samples(patch_rows, edge);
        const auto cols = hy4_vision::position_samples(patch_cols, edge);
        samples.insert(samples.end(), cols.begin(), cols.end());
    }
    auto* device = reinterpret_cast<hy4_vision::PositionSample*>(tower.aux_work());
    if (samples.size() * sizeof(samples[0]) > tower.aux * sizeof(float))
        throw std::runtime_error("Hy4Flash vision: position samples exceed the scratch");
    vision_cuda_check(
        cudaMemcpyAsync(device, samples.data(), samples.size() * sizeof(samples[0]), cudaMemcpyHostToDevice, stream),
        "position samples");
    vision_cuda_check(cudaStreamSynchronize(stream), "position samples");
    hy4_vision_position_kernel<<<count, 256, 0, stream>>>(
        tower.position + cfg.hidden, device, device + patch_rows, x, patch_cols, edge, cfg.hidden);
}

/** Computes multi-head attention of all patches over all patches, a block of query rows at a time. */
inline void launch_vision_attention(
    const VisionTower& tower, int patches, const float* q, const float* k, const float* v, float* out,
    cudaStream_t stream) {
    const int hidden = tower.cfg.hidden, heads = tower.cfg.heads, dim = tower.cfg.head_dim();
    const size_t per_row = static_cast<size_t>(heads) * patches;
    const int step = static_cast<int>(std::min(tower.aux / per_row, static_cast<size_t>(patches)));
    const float scale = 1.0f / std::sqrt(static_cast<float>(dim)), one = 1.0f, zero = 0.0f;
    float* scores = tower.aux_work();
    vision_cublas_check(cublasSetStream(tower.cublas, stream), "stream");
    for (int first = 0; first < patches; first += step) {
        const int rows = std::min(step, patches - first);
        const size_t offset = static_cast<size_t>(first) * hidden;
        const int64_t score_stride = static_cast<int64_t>(rows) * patches;
        vision_cublas_check(
            cublasSgemmStridedBatched_64(
                tower.cublas, CUBLAS_OP_T, CUBLAS_OP_N, patches, rows, dim, &scale, k, hidden, dim, q + offset, hidden,
                dim, &zero, scores, patches, score_stride, heads),
            "attention scores");
        hy4_vision_softmax_kernel<<<static_cast<unsigned int>(rows) * heads, 256, 0, stream>>>(scores, patches);
        vision_cublas_check(
            cublasSgemmStridedBatched_64(
                tower.cublas, CUBLAS_OP_N, CUBLAS_OP_N, dim, rows, patches, &one, v, hidden, dim, scores, patches,
                score_stride, &zero, out + offset, hidden, dim, heads),
            "attention values");
    }
}

/** Applies encoder block `layer` in place to `[patches, hidden]`. */
inline void launch_vision_block(
    const VisionTower& tower, int layer, int patches, float* x, cudaStream_t stream) {
    const auto& cfg = tower.cfg;
    const auto& b = tower.blocks.at(static_cast<size_t>(layer));
    if (patches < 1 || patches > tower.max_patches) throw std::invalid_argument("Hy4Flash vision: too many patches");
    const int h = cfg.hidden;
    const size_t n = static_cast<size_t>(patches) * h;
    float *normed = tower.work(1), *wide = tower.work(2), *attended = tower.work(5);
    hy4_vision_layer_norm_kernel<<<patches, 256, 0, stream>>>(x, b.norm1_w, b.norm1_b, normed, h, cfg.norm_eps);
    launch_vision_affine(tower, b.q_w, b.q_b, normed, tower.work(2), patches, h, h, false, stream);
    launch_vision_affine(tower, b.k_w, b.k_b, normed, tower.work(3), patches, h, h, false, stream);
    launch_vision_affine(tower, b.v_w, b.v_b, normed, tower.work(4), patches, h, h, false, stream);
    launch_vision_attention(tower, patches, tower.work(2), tower.work(3), tower.work(4), attended, stream);
    launch_vision_affine(tower, b.o_w, b.o_b, attended, normed, patches, h, h, false, stream);
    hy4_vision_add_kernel<<<vision_blocks(n, 256u), 256, 0, stream>>>(x, normed, n);
    hy4_vision_layer_norm_kernel<<<patches, 256, 0, stream>>>(x, b.norm2_w, b.norm2_b, normed, h, cfg.norm_eps);
    const int step = static_cast<int>(std::min(3u * tower.area / cfg.intermediate, static_cast<size_t>(patches)));
    for (int first = 0; first < patches; first += step) {
        const int rows = std::min(step, patches - first);
        const size_t offset = static_cast<size_t>(first) * h;
        launch_vision_affine(tower, b.fc1_w, b.fc1_b, normed + offset, wide, rows, h, cfg.intermediate, true, stream);
        launch_vision_affine(
            tower, b.fc2_w, b.fc2_b, wide, attended + offset, rows, cfg.intermediate, h, false, stream);
    }
    hy4_vision_add_kernel<<<vision_blocks(n, 256u), 256, 0, stream>>>(x, attended, n);
}

/** Merges and projects `[patches, hidden]` to `[rows * (cols + 1), out_hidden]` with a newline ending each row. */
inline void launch_vision_merge(
    const VisionTower& tower, int patch_rows, int patch_cols, const float* x, __nv_bfloat16* out,
    cudaStream_t stream) {
    const auto& cfg = tower.cfg;
    const int rows = patch_rows / cfg.merge, cols = patch_cols / cfg.merge, merged = cfg.merged_hidden();
    hy4_vision_merge_kernel<<<patch_rows * patch_cols, 256, 0, stream>>>(
        x, tower.merger_norm, tower.work(1), patch_cols, cfg.merge, cfg.hidden, cfg.norm_eps);
    launch_vision_affine(
        tower, tower.proj0_w, tower.proj0_b, tower.work(1), tower.work(2), rows * cols, merged, merged, true, stream);
    launch_vision_matmul(
        tower, tower.proj2_w, tower.work(2), tower.work(3), rows * cols, merged, cfg.out_hidden, stream);
    hy4_vision_emit_kernel<<<rows * (cols + 1), 256, 0, stream>>>(
        tower.work(3), tower.proj2_b, tower.newline, out, cols, cfg.out_hidden);
}

/** Encodes one preprocessed host image to `[total_tokens, out_hidden]`. Throws when it exceeds `max_patches`. */
inline void launch_vision_encode(
    const VisionTower& tower, const PreprocessedImage& image, __nv_bfloat16* out, cudaStream_t stream) {
    const auto& cfg = tower.cfg;
    const int rows = image.vit_grid_h, cols = image.vit_grid_w;
    if (rows < 1 || cols < 1 || rows % cfg.merge != 0 || cols % cfg.merge != 0)
        throw std::invalid_argument("Hy4Flash vision: invalid patch grid");
    if (static_cast<int64_t>(rows) * cols > tower.max_patches)
        throw std::invalid_argument("Hy4Flash vision: image exceeds the patch limit");
    const int patches = rows * cols;
    if (image.patches_f32.size() != static_cast<size_t>(patches) * cfg.patch_dim())
        throw std::invalid_argument("Hy4Flash vision: patch data does not match the grid");
    vision_cuda_check(
        cudaMemcpyAsync(
            tower.work(1), image.patches_f32.data(), image.patches_f32.size() * sizeof(float), cudaMemcpyHostToDevice,
            stream),
        "patch upload");
    float* x = tower.work(0);
    launch_vision_embed(tower, tower.work(1), rows, cols, x, stream);
    for (int layer = 0; layer < cfg.layers; ++layer) launch_vision_block(tower, layer, patches, x, stream);
    launch_vision_merge(tower, rows, cols, x, out, stream);
    vision_cuda_check(cudaGetLastError(), "kernel launch");
}

/** Applies the exact GELU `x * Phi(x)` used by the encoder blocks and the projector. */
inline void launch_vision_gelu(const float* x, float* y, int n, cudaStream_t stream) {
    hy4_vision_gelu_kernel<<<(n + 255) / 256, 256, 0, stream>>>(x, y, n);
}

/** Copies the image embedding of one token row per block into its residual streams. */
__global__ void hy4_splice_image_rows_kernel(
    const int32_t* __restrict__ image_rows, const __nv_bfloat16* __restrict__ embeds, __nv_bfloat16* __restrict__ hc_res,
    int hc, int H) {
    const int t = blockIdx.x;
    const int32_t row = image_rows[t];
    if (row < 0) return;
    const __nv_bfloat16* src = embeds + static_cast<size_t>(row) * H;
    for (int c = 0; c < hc; ++c) {
        __nv_bfloat16* dst = hc_res + (static_cast<size_t>(t) * hc + c) * H;
        for (int i = threadIdx.x; i < H; i += blockDim.x) dst[i] = src[i];
    }
}

/** Overwrites all `hc` residual streams of each row `t` with `image_rows[t] >= 0` by that image embedding row. */
inline void launch_splice_image_rows(
    const int32_t* image_rows, const __nv_bfloat16* embeds, __nv_bfloat16* hc_res, int T, int hc,
    int H, cudaStream_t stream) {
    hy4_splice_image_rows_kernel<<<T, 256, 0, stream>>>(image_rows, embeds, hc_res, hc, H);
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
 * alone does not do that, because the gate adds the value bias. A null `hashes` gates every row.
 */
inline void launch_engram_gate_add(
    const __nv_bfloat16* proj, const EngramGateWeights& weights, const int32_t* hashes, int heads,
    __nv_bfloat16* hc_res, int T, int hc, int H, float eps, cudaStream_t stream) {
    if (T <= kHy4MaxShareRows && (H & 7) == 0 && (H >> 3) <= 1024) {
        hy4_engram_gate_add_t1_kernel<<<T, (((H >> 3) + 31) / 32) * 32, 0, stream>>>(
            proj, weights.proj_b, weights.key_norm, weights.query_norm, weights.pre_gamma, weights.hc_scales, hc_res,
            hc, H, eps, hashes, heads);
        return;
    }
    hy4_engram_gate_add_kernel<<<T, 256, 0, stream>>>(
        proj, weights.proj_b, weights.key_norm, weights.query_norm, weights.pre_gamma, weights.hc_scales, hc_res, T,
        hc, H, eps, hashes, heads);
}

inline constexpr int kHy4KvRank = 512;
inline constexpr int kHy4RopeDim = 64;
inline constexpr int kHy4QueryNope = 192;
inline constexpr int kHy4ValueDim = 256;

/**
 * Normalizes and rotates `[T, 576]` MLA keys into a BF16 cache. Rows are written at their token index modulo
 * `kv_cap`, whatever their rotary position is.
 */
inline void launch_mla_kv_rope(
    const __nv_bfloat16* kv_a, const __nv_bfloat16* kv_norm_w, __nv_bfloat16* kv_cache,
    __nv_bfloat16* const* kv_by_slot, int T, Hy4RowMap rows, int kv_cap, Hy4RopeRows rope,
    float theta, float eps, cudaStream_t stream) {
    hy4_mla_prep_kv_rope_kernel<<<T, 256, 0, stream>>>(
        kv_a, kv_norm_w, kv_cache, kv_by_slot, T, rows, kv_cap, kHy4KvRank, kHy4RopeDim, theta, eps, true, rope);
}

/** FP8 form of `launch_mla_kv_rope`, with separate latent and rotary scales `[kv_cap, 2]`. */
inline void launch_mla_kv_rope_fp8(
    const __nv_bfloat16* kv_a, const __nv_bfloat16* kv_norm_w, uint8_t* kv_cache,
    uint8_t* const* kv_by_slot, float* kv_scale, float* const* kv_scale_by_slot, int T,
    Hy4RowMap rows, int kv_cap, Hy4RopeRows rope, float theta, float eps, cudaStream_t stream) {
    hy4_mla_prep_kv_rope_fp8_kernel<<<T, 256, 0, stream>>>(
        kv_a, kv_norm_w, kv_cache, kv_by_slot, kv_scale, kv_scale_by_slot, T, rows, kv_cap, kHy4KvRank, kHy4RopeDim,
        theta, eps, true, rope);
}

/** Rotates the positional part of `[T, heads, 256]` queries into columns 512 to 575 of `q_mla`. */
inline void launch_mla_q_rope(
    const __nv_bfloat16* q_b, __nv_bfloat16* q_mla, int T, int heads, Hy4RowMap rows,
    Hy4RopeRows rope, float theta, cudaStream_t stream) {
    hy4_mla_q_rope_write_kernel<<<dim3(heads, T), 32, 0, stream>>>(
        q_b, q_mla, T, heads, rows, kHy4QueryNope, kHy4RopeDim, kHy4KvRank, theta, true, rope);
}

/** Absorbs the key projection into the queries and rotates their positional part, for decode-sized `T`. */
inline void launch_mla_absorb_q_rope(
    const __nv_bfloat16* q_b, const __nv_bfloat16* kv_b, __nv_bfloat16* q_mla, int T, int heads,
    Hy4RowMap rows, Hy4RopeRows rope, float theta, cudaStream_t stream) {
    hy4_mla_absorb_q_rope_t1_kernel<<<dim3(2, T, heads), 128, 0, stream>>>(
        q_b, kv_b, q_mla, heads, rows, kHy4QueryNope, kHy4RopeDim, kHy4ValueDim, kHy4KvRank, theta, true, rope);
}

/** Normalizes and rotates the keys of a DFly2.1 draft block into its local rows. */
inline void launch_dfly_kv_rope(
    const __nv_bfloat16* kv_a, const __nv_bfloat16* kv_norm_w, __nv_bfloat16* draft_kv_block, int Q,
    int anchor_pos, Hy4RopeRows rope, float theta, float eps, cudaStream_t stream) {
    hy4_dfly_prep_kv_rope_local_kernel<<<Q, 256, 0, stream>>>(
        kv_a, kv_norm_w, draft_kv_block, Q, anchor_pos, nullptr, kHy4KvRank, kHy4RopeDim, theta, eps, true, rope);
}

}
}
