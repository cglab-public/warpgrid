#pragma once
#include "../config.hpp"
#include "../gguf_loader.hpp"
#include <cublas_v2.h>
#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <tuple>
#include <vector>

namespace wg3d::cuda {

enum class PrecisionMode {
    BF16,       // All 30 blocks in BF16 Tensor Cores (FP32 acc); Pixal3D proj_linear FP32
    MixedFP8,   // Facial-fidelity mixed: blocks 0 & last + control layers BF16/FP32,
                // interior blocks 1..N-2 in sm_89 FP8 E4M3 W8A8 TC; Pixal3D proj_linear FP32
};

struct DiTLoadOptions {
    // Maximum VRAM budget (MiB) for block weights before automatically enabling
    // 2-bank async block streaming from pinned host RAM.
    // Default 1200 MiB: Q4_0 (~700-748 MiB) stays 100% resident in VRAM, while
    // unquantized BF16 (~2560-2650 MiB) or MixedFP8-from-BF16 (~1380 MiB) streams
    // cleanly via 2 ping-pong banks (90-174 MiB VRAM).
    size_t max_weight_vram_mib = 1200;
    bool force_stream_blocks = false;
    bool force_resident_blocks = false;
    PrecisionMode precision = PrecisionMode::BF16;
};

struct DiTStats {
    bool streamed_blocks = false;
    PrecisionMode precision = PrecisionMode::BF16;
    size_t weight_vram_bytes = 0;
    size_t host_pinned_bytes = 0;
    size_t activation_vram_bytes = 0;
    size_t block_pack_bytes = 0;
    double last_forward_ms = 0.0;
};

class DiTModel {
public:
    DiTModel() = default;
    ~DiTModel();
    DiTModel(const DiTModel&) = delete;
    DiTModel& operator=(const DiTModel&) = delete;

    void load(const std::string& gguf_path, const DiTLoadOptions& opts = {});
    void unload();

    const DiTConfig& config() const { return cfg_; }
    const DiTStats& stats() const { return stats_; }

    void prepare_dense(int R, int n_cond);
    void prepare_sparse(const std::vector<std::array<int, 3>>& coords, int n_cond);

    void forward(const std::vector<float>& xt_host, float t_scaled,
                 const FlowCond& cond, std::vector<float>& v_out);

    void forward_with_intermediates(const std::vector<float>& xt_host, float t_scaled,
                                    const FlowCond& cond, std::vector<float>& v_out,
                                    std::vector<float>* out_after_input = nullptr,
                                    std::vector<float>* out_t_mod = nullptr,
                                    std::vector<float>* out_after_blk0 = nullptr);

private:
    struct WeightDesc {
        ink::GgmlType type = ink::GgmlType::F32;
        bool prequant_fp8 = false;  // true when packed blob stores raw FP8 E4M3 bytes
        int K = 0;
        int N = 0;
        size_t offset = 0;
        size_t nbytes = 0;
        float fp8_scale = 1.0f;     // amax / 448.0f
        int fp8_scale_idx = -1;     // index in d_fp8_w_scales_
    };

    struct BlockLayout {
        bool use_fp8 = false;  // false for blocks.0 and blocks.(n_blocks-1) (face-sensitive!)
        WeightDesc self_qkv;
        WeightDesc self_out;
        WeightDesc cross_q;
        WeightDesc cross_kv;
        WeightDesc cross_out;
        WeightDesc proj_linear;  // ALWAYS FP32 compute (Pixal3D)
        WeightDesc mlp_0;
        WeightDesc mlp_2;
        size_t packed_bytes = 0;

        float* d_modulation = nullptr;
        float* d_norm2_w = nullptr;
        float* d_norm2_b = nullptr;
        float* d_self_qkv_b = nullptr;
        float* d_self_out_b = nullptr;
        float* d_self_q_gamma = nullptr;
        float* d_self_k_gamma = nullptr;
        float* d_cross_q_b = nullptr;
        float* d_cross_kv_b = nullptr;
        float* d_cross_out_b = nullptr;
        float* d_cross_q_gamma = nullptr;
        float* d_cross_k_gamma = nullptr;
        float* d_proj_b = nullptr;
        float* d_mlp0_b = nullptr;
        float* d_mlp2_b = nullptr;

        uint8_t* d_resident_blob = nullptr;
        uint8_t* h_pinned_blob = nullptr;
    };

    DiTConfig cfg_{};
    DiTStats stats_{};

    cublasHandle_t cublas_ = nullptr;
    cublasLtHandle_t cublas_lt_ = nullptr;
    cublasLtMatmulDesc_t fp8_desc_ = nullptr;
    void* d_lt_workspace_ = nullptr;
    size_t lt_workspace_bytes_ = 0;
    struct LtAlgoEntry {
        cublasLtMatmulAlgo_t algo{};
        bool valid = false;
    };
    std::map<std::tuple<int, int, int>, LtAlgoEntry> fp8_algo_cache_;

    cudaStream_t compute_stream_ = nullptr;
    cudaStream_t copy_stream_ = nullptr;

    uint8_t* d_stream_banks_[2] = {nullptr, nullptr};
    cudaEvent_t bank_ready_[2] = {nullptr, nullptr};
    cudaEvent_t bank_consumed_[2] = {nullptr, nullptr};
    size_t max_block_bytes_ = 0;

    float* d_in_w_ = nullptr;
    float* d_in_b_ = nullptr;
    float* d_t0_w_ = nullptr;
    float* d_t0_b_ = nullptr;
    float* d_t2_w_ = nullptr;
    float* d_t2_b_ = nullptr;
    float* d_mod_w_ = nullptr;
    float* d_mod_b_ = nullptr;
    float* d_out_w_ = nullptr;
    float* d_out_b_ = nullptr;

    std::vector<BlockLayout> blocks_;

    // L2-hot reusable weight & activation scratches
    __nv_bfloat16* d_w_bf16_scratch_ = nullptr;
    uint8_t* d_w_fp8_scratch_ = nullptr;
    float* d_w_f32_scratch_ = nullptr;
    float* d_fp8_w_scales_ = nullptr;      // device array of per-weight FP8 scales
    float* d_act_amax_scale_ = nullptr;    // [2]: [0]=amax, [1]=scale=amax/448

    int L_ = 0;
    int L_pad_ = 0;
    int Lc_ = 0;
    int mlp_chunk_ = 8192;

    float* d_rope_cos_ = nullptr;
    float* d_rope_sin_ = nullptr;
    float* d_xt_ = nullptr;
    float* d_out_ = nullptr;
    float* d_tfreq_ = nullptr;
    float* d_te_ = nullptr;
    float* d_te2_ = nullptr;
    float* d_mod_ = nullptr;
    float* d_mb_ = nullptr;

    float* d_h_ = nullptr;
    float* d_h_ln_f32_ = nullptr;
    __nv_bfloat16* d_hh_bf16_ = nullptr;
    float* d_cond_f32_ = nullptr;
    __nv_bfloat16* d_cond_bf16_ = nullptr;
    float* d_proj_f32_ = nullptr;
    float* d_proj_out_f32_ = nullptr;

    __nv_bfloat16* d_qkv_bf16_ = nullptr;
    __nv_bfloat16* d_q_bf16_ = nullptr;
    __nv_bfloat16* d_k_bf16_ = nullptr;
    __nv_bfloat16* d_v_bf16_ = nullptr;
    __nv_bfloat16* d_kv_cross_ = nullptr;
    __nv_bfloat16* d_attn_out_ = nullptr;
    __nv_bfloat16* d_sub_bf16_ = nullptr;
    __nv_bfloat16* d_mlp_mid_ = nullptr;
    uint8_t* d_x_fp8_scratch_ = nullptr;   // max(L_pad * D, mchunk_pad * d_mlp)

    float* d_q_f32_ = nullptr;
    float* d_k_f32_ = nullptr;
    float* d_v_f32_ = nullptr;

    void free_activation_buffers();
    void allocate_activation_buffers(int L, int Lc);

    const __nv_bfloat16* materialize_bf16(const uint8_t* blob_base, const WeightDesc& w);
    const uint8_t* materialize_fp8(const uint8_t* blob_base, const WeightDesc& w);
    const float* materialize_f32(const uint8_t* blob_base, const WeightDesc& w);

    void linear_block_gemm(bool use_fp8, const uint8_t* blob_base, const WeightDesc& w,
                           const __nv_bfloat16* X, __nv_bfloat16* Y, int M, bool x_is_padded16);
    void gemm_bf16(const __nv_bfloat16* X, const __nv_bfloat16* W, __nv_bfloat16* Y,
                   int M, int N, int K);
    void gemm_fp8(const uint8_t* X_fp8, const float* d_scale_x,
                  const uint8_t* W_fp8, const float* d_scale_w,
                  __nv_bfloat16* Y_bf16, int M, int N, int K);
    void gemm_f32(const float* X, const float* W, float* Y, int M, int N, int K);
};

}  // namespace wg3d::cuda
