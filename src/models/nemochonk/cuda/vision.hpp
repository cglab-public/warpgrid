#pragma once
#include "models/nemochonk/config.hpp"
#include "safetensors.hpp"
#include "vision_preprocess.hpp"
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <functional>
#include <vector>

namespace ink {

struct NemoChonkVisionLayerWeights {
    __nv_bfloat16* attn_norm_w = nullptr;
    __nv_bfloat16* ffn_norm_w = nullptr;
    __nv_bfloat16* wq = nullptr;
    __nv_bfloat16* wk = nullptr;
    __nv_bfloat16* wv = nullptr;
    __nv_bfloat16* wo = nullptr;
    __nv_bfloat16* w1 = nullptr;
    __nv_bfloat16* w3 = nullptr;
    __nv_bfloat16* w2 = nullptr;
};

class NemoChonkVisionCuda {
public:
    bool loaded = false;
    int hidden_size = 2048;
    int num_layers = 30;
    int num_heads = 16;
    int head_dim = 128;
    int inter_size = 6144;
    int patch_size = 14;
    int merge_size = 2;
    int in_channels = 3;
    int text_hidden = 5632;
    int max_edge_features = 110;
    float rms_eps = 1e-5f;
    float rope_theta = 10000.0f;
    bool has_pre_mm_norm = true;

    __nv_bfloat16* patch_conv_w = nullptr;
    __nv_bfloat16* ln_pre_w = nullptr;
    __nv_bfloat16* pre_mm_norm_w = nullptr;
    __nv_bfloat16* merger_w = nullptr;
    __nv_bfloat16* adapter_in_w = nullptr;
    __nv_bfloat16* adapter_out_w = nullptr;
    std::vector<NemoChonkVisionLayerWeights> layers;
    std::vector<void*> allocs;
    std::vector<size_t> alloc_bytes;
    uint8_t* image_scratch = nullptr;
    size_t image_scratch_bytes = 0;

    NemoChonkVisionCuda() = default;
    ~NemoChonkVisionCuda();
    NemoChonkVisionCuda(const NemoChonkVisionCuda&) = delete;
    NemoChonkVisionCuda& operator=(const NemoChonkVisionCuda&) = delete;
    bool try_load(SafetensorsFile& st, const NemoChonkConfig& cfg, std::vector<uint8_t>& scratch);
    void stream_weights_to_peer(const std::function<void(const void*, size_t)>& send_fn) const;
    bool try_load_from_peer(const NemoChonkConfig& cfg, const std::function<void(void*, size_t)>& recv_fn);
    uint8_t* ensure_image_scratch(size_t nbytes);
    size_t scratch_bytes_for(int patch_tokens, int merged_tokens) const;
    void encode_image(
        const PreprocessedImage& img,
        __nv_bfloat16* d_out_embeds,
        cublasHandle_t cublas,
        cudaStream_t stream);
};

void launch_nemochonk_vision_scatter(
    __nv_bfloat16* streams,
    const __nv_bfloat16* vis_embeds,
    const int32_t* vis_positions,
    int n_vis,
    int start_pos,
    int T,
    int dim,
    int num_residuals,
    cudaStream_t stream, const int32_t* d_pos = nullptr);

}
