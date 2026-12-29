#pragma once
#include "dflash2/rocm/engine.hpp"
#include "models/nemochonk/config.hpp"
#include "models/nemochonk/rocm/kernels.hpp"
#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#include <cstdint>
#include <string>
#include <vector>

namespace ink {

bool nemochonk_rocm_load_pca_lm_head_host(
    const std::string& pca_path,
    int expected_hidden,
    int max_vocab,
    std::vector<__hip_bfloat16>& h_u_t,
    std::vector<__hip_bfloat16>& h_v,
    int& out_rank,
    int& out_vocab);

struct NemoChonkDf2Mxfp4Weight {
    uint8_t* data = nullptr;
    uint8_t* scale = nullptr;
    int N = 0;
    int K = 0;
};

struct NemoChonkDf2Mxfp4Layer {
    NemoChonkDf2Mxfp4Weight q_proj;
    NemoChonkDf2Mxfp4Weight k_proj;
    NemoChonkDf2Mxfp4Weight v_proj;
    NemoChonkDf2Mxfp4Weight o_proj;
    NemoChonkDf2Mxfp4Weight gate_proj;
    NemoChonkDf2Mxfp4Weight up_proj;
    NemoChonkDf2Mxfp4Weight down_proj;
    __hip_bfloat16* attn_conv_proj = nullptr;
    __hip_bfloat16* mlp_conv_proj = nullptr;
};

class NemoChonkDFlash2Rocm {
public:
    DFlash2RocmEngine engine;
    hipblasHandle_t hipblas = nullptr;
    hipStream_t stream = nullptr;

    const __hip_bfloat16* target_lm_bf16 = nullptr;
    const uint8_t* target_lm_fp8 = nullptr;
    const float* target_lm_scale_f32 = nullptr;
    const uint8_t* target_lm_scale_u8 = nullptr;
    const uint8_t* target_lm_exl3_trellis = nullptr;
    const uint16_t* target_lm_exl3_suh = nullptr;
    const uint16_t* target_lm_exl3_svh = nullptr;
    uint32_t target_lm_exl3_bits_x2 = 0;
    uint16_t* d_lm_exl3_xh = nullptr;
    int target_vocab_size = 262144;

    NemoChonkDFlash2Config cfg;
    int hot_vocab = 65536;
    int swa_window = 0;
    int max_kv_cap = 0;
    int max_slots = 1;
    bool loaded = false;
    bool use_hip_graph = true;
    bool use_mxfp4_weights = false;

    NemoChonkDf2Mxfp4Weight df2_fc_q;
    __hip_bfloat16* df2_sel_hproj_bf16 = nullptr;
    std::vector<NemoChonkDf2Mxfp4Layer> q_layers;
    float* d_logits_f32 = nullptr;

    __hip_bfloat16* pca_u_t_bf16 = nullptr;
    __hip_bfloat16* pca_v_bf16 = nullptr;
    __hip_bfloat16* d_pca_tmp_bf16 = nullptr;
    int pca_rank = 0;
    int pca_vocab = 0;
    bool use_pca_lm_head = false;

    ~NemoChonkDFlash2Rocm() = default;

    void load(const std::string& df2_dir,
              const __hip_bfloat16* embed_bf16,
              const __hip_bfloat16* lm_bf16,
              const uint8_t* lm_fp8,
              const float* lm_scale_f32,
              const uint8_t* lm_scale_u8,
              int vocab_size,
              int target_dim,
              int max_seq_len,
              hipblasHandle_t shared_hipblas,
              hipStream_t shared_stream,
              int max_ctx_chunk,
              int n_slots,
              const std::string& pca_head_path = "");

    void reset_slot(int slot_id);
    void preallocate_exl3_lm_head_scratch();
    void store_context_kv(const __hip_bfloat16* aux_taps, int aux_stride, int T, int start_pos, int slot_id = 0);
    int draft_tokens(int32_t anchor_tok, int anchor_pos, int num_draft, int32_t* h_out_drafts, int slot_id = 0,
                     const DFlash2SelectParams* sel_params = nullptr, DraftTokenDist* h_out_q = nullptr);
    void draft_tokens_batch(const int32_t* h_anchors, const int32_t* h_pos, const int32_t* h_slots,
                            int B_seq, int num_draft, int32_t* h_out_drafts_flat,
                            const DFlash2SelectParams* h_sel_params = nullptr,
                            DraftTokenDist* h_out_q_flat = nullptr);

private:
    void lm_head_f32(const __hip_bfloat16* X, float* Y, int M, hipStream_t st);
};

}
