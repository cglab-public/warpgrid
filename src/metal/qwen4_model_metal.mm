#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dispatch/dispatch.h>
#include "qwen4_model_metal.hpp"
#include "metal_smallbox.hpp"
#ifdef WARPGRID_METAL_PRECOMPILED
#include "kernels_metallib_embed.hpp"
#else
#include "kernels_source_embed.hpp"
#endif
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace ink {

namespace {

struct GemvParams { uint32_t M; uint32_t N; uint32_t K; uint32_t out_fp32; };
struct Q4EmbedParams { uint32_t T; uint32_t D; };
struct Q4EmbedNvfp4Params { uint32_t T; uint32_t D; float gscale; };
struct Q4LinearNvfp4Params { uint32_t M; uint32_t N; uint32_t K; uint32_t out_fp32; float gscale; };
struct Q4ElemParams { uint32_t n; };
struct Q4RmsNormParams { uint32_t total_dim; uint32_t group_size; float eps; };
struct Q4RmsNormGatedParams { uint32_t head_dim; float eps; uint32_t use_sigmoid; };
struct Q4HcSiluScaleParams { uint32_t n; float inv_hc; };
struct Q4HcParams { uint32_t T; uint32_t hc_count; uint32_t D; };
struct Q4PleLookupParams { uint32_t T; int32_t eos_token_id; int64_t rows_per_shard; float weight_scale; };
struct Q4PleDequantParams { uint32_t n; float weight_scale; };
struct Q4PleUpdateHistParams { uint32_t T; };
struct Q4DilatedConvParams { uint32_t T; uint32_t C; uint32_t K; uint32_t dilation; };
struct Q4CausalConvParams { uint32_t T; uint32_t C; uint32_t K; };
struct Q4DeltaRuleParams { uint32_t T; uint32_t num_k_heads; uint32_t num_v_heads; uint32_t head_dim; };
struct Q4AttnQkPrepParams {
    uint32_t T; uint32_t start_pos; uint32_t Hq; uint32_t Hkv;
    uint32_t head_dim; uint32_t rotary_dim; float rope_theta; float eps;
};
struct Q4QsaPrepParams {
    uint32_t T; uint32_t start_pos; uint32_t n_heads; uint32_t head_dim;
    uint32_t rotary_dim; uint32_t compress_ratio; float rope_theta; float eps;
};
struct Q4QsaScoreParams {
    uint32_t T; uint32_t start_pos; uint32_t num_groups_stride;
    uint32_t idx_heads; uint32_t idx_dim; uint32_t compress_ratio;
};
struct Q4QsaTopkParams {
    uint32_t T; uint32_t start_pos; uint32_t num_groups_stride;
    uint32_t compress_ratio; uint32_t group_budget;
};
struct Q4SparseAttnParams {
    uint32_t T; uint32_t start_pos; uint32_t Hq; uint32_t Hkv;
    uint32_t head_dim; uint32_t compress_ratio; uint32_t group_budget; uint32_t use_sparse;
};
struct Q4MoeRouterParams { uint32_t E; uint32_t K; uint32_t norm_topk_prob; };
struct Q4MoeNvfp4Params { uint32_t D; uint32_t inter; uint32_t K; uint32_t e_count; };
struct Q4AddGatedSharedParams { uint32_t T; uint32_t D; };
struct QuantParams { uint32_t N; uint32_t K; };
struct Q4ArgmaxParams { uint32_t V; uint32_t num_blocks; };

struct MetalQ4Linear {
    bool is_fp8 = false;
    bool is_nvfp4 = false;
    id<MTLBuffer> w = nil;
    id<MTLBuffer> w_sc = nil;
    float w_gs = 1.0f;
};

struct MetalQ4HCWeights {
    id<MTLBuffer> hc_norm = nil;
    MetalQ4Linear input_mix_weight_down;
    MetalQ4Linear input_mix_weight_up;
    MetalQ4Linear block_inject_weight;
};

struct MetalQ4PLEWeights {
    bool present = false;
    int ple_index = 0;
    id<MTLBuffer> conv1d_w = nil;
    MetalQ4Linear key_proj;
    MetalQ4Linear value_proj;
    id<MTLBuffer> norm_conv = nil;
    id<MTLBuffer> norm_key = nil;
    id<MTLBuffer> norm_query = nil;

    id<MTLBuffer> layer_multipliers = nil;
    id<MTLBuffer> head_vocab_sizes = nil;
    id<MTLBuffer> head_offsets = nil;
    id<MTLBuffer> shard_ptrs_buf = nil;
    std::vector<id<MTLBuffer>> shard_bufs;
    std::vector<__unsafe_unretained id<MTLResource>> shard_resources;
    int64_t rows_per_shard = 1250028;
    float ngram_weight_scale = 1.0f;

    // NVMe pread() PLE mode (saves ~19.1 GiB wired GPU RAM)
    bool nvme_mode = false;
    std::vector<int64_t> h_multipliers;
    std::vector<int64_t> h_head_vocab_sizes;
    std::vector<int64_t> h_head_offsets;
    std::vector<SafetensorsFile::ResolvedSlice> shard_slices;
    id<MTLBuffer> staged_fp8 = nil;
};

struct ColdExpertSlices {
    SafetensorsFile::ResolvedSlice w_gate;
    SafetensorsFile::ResolvedSlice w_gate_sc;
    SafetensorsFile::ResolvedSlice w_gate_gs;
    SafetensorsFile::ResolvedSlice w_up;
    SafetensorsFile::ResolvedSlice w_up_sc;
    SafetensorsFile::ResolvedSlice w_up_gs;
    SafetensorsFile::ResolvedSlice w_down;
    SafetensorsFile::ResolvedSlice w_down_sc;
    SafetensorsFile::ResolvedSlice w_down_gs;
};

struct MetalQ4LayerWeights {
    bool is_linear = true;
    int linear_idx = -1;
    int full_idx = -1;

    MetalQ4HCWeights attn_hc;
    MetalQ4HCWeights mlp_hc;
    MetalQ4PLEWeights ple;

    // Linear attention (Gated DeltaNet)
    id<MTLBuffer> lin_A_log = nil;
    id<MTLBuffer> lin_dt_bias = nil;
    id<MTLBuffer> lin_conv1d_w = nil;
    MetalQ4Linear lin_in_proj_qkv;
    MetalQ4Linear lin_in_proj_z;
    MetalQ4Linear lin_in_proj_a;
    MetalQ4Linear lin_in_proj_b;
    id<MTLBuffer> lin_norm_w = nil;
    MetalQ4Linear lin_out_proj;

    // Full attention + QSA indexer
    MetalQ4Linear attn_q_proj;
    MetalQ4Linear attn_k_proj;
    MetalQ4Linear attn_v_proj;
    MetalQ4Linear attn_o_proj;
    id<MTLBuffer> attn_q_norm = nil;
    id<MTLBuffer> attn_k_norm = nil;
    MetalQ4Linear idx_qk_proj;
    id<MTLBuffer> idx_q_norm = nil;
    id<MTLBuffer> idx_k_norm = nil;

    // MoE router + shared expert
    MetalQ4Linear moe_gate;
    MetalQ4Linear shared_gate_proj;
    MetalQ4Linear shared_up_proj;
    MetalQ4Linear shared_down_proj;
    MetalQ4Linear shared_expert_gate;

    // MoE routed experts (NVFP4 or Q2_G32_SYM_FP8, packed [E, ...], or cold-streamed via global LRU pool)
    bool moe_cold = false;
    bool moe_is_q2 = false;
    std::vector<ColdExpertSlices> cold_experts;
    id<MTLBuffer> w_gate = nil;
    id<MTLBuffer> w_gate_sc = nil;
    id<MTLBuffer> w_gate_gs = nil;
    id<MTLBuffer> w_up = nil;
    id<MTLBuffer> w_up_sc = nil;
    id<MTLBuffer> w_up_gs = nil;
    id<MTLBuffer> w_down = nil;
    id<MTLBuffer> w_down_sc = nil;
    id<MTLBuffer> w_down_gs = nil;
};

struct MetalQ4SlotState {
    std::vector<id<MTLBuffer>> lin_conv_state; // [30] each [3, 8192] BF16
    std::vector<id<MTLBuffer>> lin_ssm_state;  // [30] each [32, 128, 128] FP32
    std::vector<id<MTLBuffer>> k_cache;        // [10] each [max_seq, 2, 256] BF16
    std::vector<id<MTLBuffer>> v_cache;        // [10] each [max_seq, 2, 256] BF16
    std::vector<id<MTLBuffer>> idx_k_tail;     // [10] each [4, 128] BF16
    std::vector<id<MTLBuffer>> idx_comp_k;     // [10] each [max_groups, 128] BF16
    id<MTLBuffer> ple_tok_hist = nil;          // [2] int64
    id<MTLBuffer> ple_conv_state = nil;        // [9, 8192] BF16
};

} // namespace

struct Qwen4Model::Impl {
    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> lib = nil;

    // Reused BF16 & FP8 GEMV/GEMM pipelines from kernels.metal
    id<MTLComputePipelineState> pso_bf16_gemv = nil;
    id<MTLComputePipelineState> pso_bf16_gemv_1sg = nil;
    id<MTLComputePipelineState> pso_bf16_small_gemm = nil;
    id<MTLComputePipelineState> pso_bf16_gemm_tiled = nil;
    id<MTLComputePipelineState> pso_bf16_gemm_tiled64 = nil;
    id<MTLComputePipelineState> pso_bf16_gemm_tiled128x64 = nil;
    id<MTLComputePipelineState> pso_quant_fp8 = nil;
    id<MTLComputePipelineState> pso_fp8_gemv = nil;
    id<MTLComputePipelineState> pso_fp8_gemv_t1 = nil;
    id<MTLComputePipelineState> pso_fp8_small_gemm = nil;
    id<MTLComputePipelineState> pso_fp8_gemm_tiled = nil;
    id<MTLComputePipelineState> pso_fp8_gemm_mpp64 = nil;

    // Qwen4-specific pipelines from qwen4_kernels.metal
    id<MTLComputePipelineState> pso_embed = nil;
    id<MTLComputePipelineState> pso_embed_nvfp4 = nil;
    id<MTLComputePipelineState> pso_linear_nvfp4 = nil;
    id<MTLComputePipelineState> pso_bf16_add_inplace = nil;
    id<MTLComputePipelineState> pso_bf16_to_f32 = nil;
    id<MTLComputePipelineState> pso_rmsnorm = nil;
    id<MTLComputePipelineState> pso_rmsnorm_gated = nil;
    id<MTLComputePipelineState> pso_hc_silu_scale = nil;
    id<MTLComputePipelineState> pso_hc_mix = nil;
    id<MTLComputePipelineState> pso_hc_inject = nil;
    id<MTLComputePipelineState> pso_repeat_hc = nil;
    id<MTLComputePipelineState> pso_hc_mean = nil;
    id<MTLComputePipelineState> pso_ple_ngram_lookup = nil;
    id<MTLComputePipelineState> pso_ple_dequant_staged = nil;
    id<MTLComputePipelineState> pso_ple_update_hist = nil;
    id<MTLComputePipelineState> pso_ple_gate = nil;
    id<MTLComputePipelineState> pso_dilated_conv1d_silu_add = nil;
    id<MTLComputePipelineState> pso_causal_conv1d_silu = nil;
    id<MTLComputePipelineState> pso_gated_delta_rule = nil;
    id<MTLComputePipelineState> pso_attn_qk_prep = nil;
    id<MTLComputePipelineState> pso_qsa_q_prep = nil;
    id<MTLComputePipelineState> pso_qsa_k_compress = nil;
    id<MTLComputePipelineState> pso_qsa_score_groups = nil;
    id<MTLComputePipelineState> pso_qsa_topk_groups = nil;
    id<MTLComputePipelineState> pso_sparse_attn = nil;
    id<MTLComputePipelineState> pso_moe_router = nil;
    id<MTLComputePipelineState> pso_moe_nvfp4_gate_up = nil;
    id<MTLComputePipelineState> pso_moe_nvfp4_down = nil;
    id<MTLComputePipelineState> pso_moe_nvfp4_gate_up_2row = nil;
    id<MTLComputePipelineState> pso_moe_nvfp4_down_2row = nil;
    id<MTLComputePipelineState> pso_moe_q2_gate_up = nil;
    id<MTLComputePipelineState> pso_moe_q2_down = nil;
    id<MTLComputePipelineState> pso_swiglu = nil;
    id<MTLComputePipelineState> pso_add_gated_shared = nil;
    id<MTLComputePipelineState> pso_argmax_stage1 = nil;
    id<MTLComputePipelineState> pso_argmax_stage2 = nil;

    // Weights
    MetalQ4Linear embed_w;
    SafetensorsFile::ResolvedSlice embed_slice;
    MetalQ4Linear lm_head_w;
    MetalQ4HCWeights final_hc;
    std::vector<MetalQ4LayerWeights> layers;

    // Per-slot state
    std::vector<MetalQ4SlotState> slots;

    // Scratch buffers
    id<MTLBuffer> b_dummy = nil;
    id<MTLBuffer> b_tokens = nil;
    id<MTLBuffer> b_argmax = nil;
    id<MTLBuffer> b_argmax_vals = nil;
    id<MTLBuffer> b_argmax_idxs = nil;
    id<MTLBuffer> b_embed = nil;
    id<MTLBuffer> b_hyper = nil;
    id<MTLBuffer> b_hyper_norm = nil;
    id<MTLBuffer> b_hc_down = nil;
    id<MTLBuffer> b_hc_up = nil;
    id<MTLBuffer> b_hc_inj = nil;
    id<MTLBuffer> b_mixed = nil;
    id<MTLBuffer> b_sub_out = nil;

    // PLE scratch
    id<MTLBuffer> b_ple_emb = nil;
    id<MTLBuffer> b_ple_key = nil;
    id<MTLBuffer> b_ple_val = nil;
    id<MTLBuffer> b_ple_qnorm = nil;
    id<MTLBuffer> b_ple_gv = nil;
    id<MTLBuffer> b_ple_gv_norm = nil;

    // Linear attn scratch
    id<MTLBuffer> b_lin_qkv = nil;
    id<MTLBuffer> b_lin_qkv_conv = nil;
    id<MTLBuffer> b_lin_z = nil;
    id<MTLBuffer> b_lin_a = nil;
    id<MTLBuffer> b_lin_b = nil;
    id<MTLBuffer> b_lin_out = nil;

    // Full attn + QSA scratch
    id<MTLBuffer> b_attn_qproj = nil;
    id<MTLBuffer> b_attn_q = nil;
    id<MTLBuffer> b_attn_gate = nil;
    id<MTLBuffer> b_attn_k = nil;
    id<MTLBuffer> b_attn_v = nil;
    id<MTLBuffer> b_attn_out = nil;
    id<MTLBuffer> b_idx_qk = nil;
    id<MTLBuffer> b_idx_q = nil;
    id<MTLBuffer> b_qsa_scores = nil;
    id<MTLBuffer> b_qsa_sel = nil;

    // MoE scratch
    id<MTLBuffer> b_router_logits = nil;
    id<MTLBuffer> b_topk_ids = nil;
    id<MTLBuffer> b_topk_weights = nil;
    id<MTLBuffer> b_moe_act = nil;
    id<MTLBuffer> b_shared_gate = nil;
    id<MTLBuffer> b_shared_up = nil;
    id<MTLBuffer> b_shared_out = nil;
    id<MTLBuffer> b_shared_glogit = nil;

    // LM head logits
    id<MTLBuffer> b_logits = nil;
    id<MTLBuffer> b_logits_f32 = nil;

    // Low-memory / NVMe PLE / FP8 dense / Cold-MoE LRU pool state
    const SafetensorsFile* st_ptr = nullptr;
    bool gpu_low_mem = false;
    bool fp8_dense_active = false;
    bool nvme_embed_active = false;
    bool nvme_ple_active = false;
    bool cold_moe_active = false;
    bool moe_is_q2 = false;
    int cold_pool_slots = 0;
    size_t gate_w_one = 0;
    size_t gate_sc_one = 0;
    size_t down_w_one = 0;
    size_t down_sc_one = 0;
    MetalColdExpertLru cold_lru;
    id<MTLBuffer> pool_w_gate = nil;
    id<MTLBuffer> pool_w_gate_sc = nil;
    id<MTLBuffer> pool_w_gate_gs = nil;
    id<MTLBuffer> pool_w_up = nil;
    id<MTLBuffer> pool_w_up_sc = nil;
    id<MTLBuffer> pool_w_up_gs = nil;
    id<MTLBuffer> pool_w_down = nil;
    id<MTLBuffer> pool_w_down_sc = nil;
    id<MTLBuffer> pool_w_down_gs = nil;
    id<MTLBuffer> b_topk_pool_ids = nil;
    id<MTLBuffer> b_sub_out_wave = nil;
    uint64_t ple_nvme_reads = 0;
    bool cold_moe_nocache = false;

    // Per-stage profiler counters (active when profile_stages == true)
    bool profile_enabled = false;
    uint64_t prof_steps = 0;
    uint64_t prof_tokens = 0;
    uint64_t prof_cold_misses = 0;
    double prof_ple_nvme_ms = 0.0;
    double prof_attn_hc_gpu_ms = 0.0;
    double prof_cold_lru_ms = 0.0;
    double prof_cold_pread_ms = 0.0;
    double prof_moe_shared_gpu_ms = 0.0;
    double prof_lm_head_gpu_ms = 0.0;

    int max_groups = 0;

    id<MTLBuffer> alloc_buf(size_t bytes) {
        size_t sz = std::max<size_t>(16, bytes);
        id<MTLBuffer> b = [dev newBufferWithLength:sz options:MTLResourceStorageModeShared];
        if (!b) {
            throw std::runtime_error("Metal buffer allocation failed (" + std::to_string(sz) + " bytes)");
        }
        return b;
    }

    id<MTLComputePipelineState> make_pso(const char* name, bool optional = false) {
        id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
        if (!fn) {
            if (optional) return nil;
            throw std::runtime_error(std::string("Missing Metal kernel function: ") + name);
        }
        NSError* err = nil;
        id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) {
            if (optional) return nil;
            throw std::runtime_error(std::string("Failed to create Metal PSO for ") + name + ": " +
                                     (err ? err.localizedDescription.UTF8String : "unknown"));
        }
        return pso;
    }

    void init_metal() {
        dev = MTLCreateSystemDefaultDevice();
        if (!dev) throw std::runtime_error("No Metal device found");
        queue = [dev newCommandQueue];
        if (!queue) throw std::runtime_error("Failed to create Metal command queue");

        NSError* err = nil;
#ifdef WARPGRID_METAL_PRECOMPILED
        dispatch_data_t data = dispatch_data_create(
            kMetalLibBytes, kMetalLibLen, dispatch_get_main_queue(), DISPATCH_DATA_DESTRUCTOR_DEFAULT);
        lib = [dev newLibraryWithData:data error:&err];
#else
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        opts.languageVersion = MTLLanguageVersion3_1;
        if (@available(macOS 15.0, *)) {
            opts.mathMode = MTLMathModeSafe;
            opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
        } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            opts.fastMathEnabled = NO;
#pragma clang diagnostic pop
        }
        NSString* src = [[NSString alloc] initWithBytes:kMetalSourceBytes
                                                 length:kMetalSourceLen
                                               encoding:NSUTF8StringEncoding];
        lib = [dev newLibraryWithSource:src options:opts error:&err];
#endif
        if (!lib) {
            throw std::runtime_error(std::string("Failed to load Metal library: ") +
                                     (err ? err.localizedDescription.UTF8String : "unknown"));
        }

        pso_bf16_gemv = make_pso("bf16_gemv_kernel");
        pso_bf16_gemv_1sg = make_pso("bf16_gemv_1sg_kernel");
        pso_bf16_small_gemm = make_pso("bf16_small_gemm_kernel");
        pso_bf16_gemm_tiled = make_pso("bf16_gemm_tiled_kernel");
        pso_bf16_gemm_tiled64 = make_pso("bf16_gemm_tiled64_kernel");
        pso_bf16_gemm_tiled128x64 = make_pso("bf16_gemm_tiled128x64_kernel", true);
        pso_quant_fp8 = make_pso("quantize_bf16_to_fp8_rowwise_kernel");
        pso_fp8_gemv = make_pso("fp8_gemv_kernel");
        pso_fp8_gemv_t1 = make_pso("fp8_gemv_t1_kernel", true);
        pso_fp8_small_gemm = make_pso("fp8_small_gemm_kernel");
        pso_fp8_gemm_tiled = make_pso("fp8_gemm_tiled_kernel");
        pso_fp8_gemm_mpp64 = make_pso("fp8_gemm_mpp64_kernel", true);

        pso_embed = make_pso("qwen4_embed_kernel");
        pso_embed_nvfp4 = make_pso("qwen4_embed_nvfp4_kernel");
        pso_linear_nvfp4 = make_pso("qwen4_linear_nvfp4_kernel");
        pso_bf16_add_inplace = make_pso("qwen4_bf16_add_inplace_kernel");
        pso_bf16_to_f32 = make_pso("qwen4_bf16_to_f32_kernel");
        pso_rmsnorm = make_pso("qwen4_rmsnorm_kernel");
        pso_rmsnorm_gated = make_pso("qwen4_rmsnorm_gated_kernel");
        pso_hc_silu_scale = make_pso("qwen4_hc_silu_scale_kernel");
        pso_hc_mix = make_pso("qwen4_hc_mix_kernel");
        pso_hc_inject = make_pso("qwen4_hc_inject_kernel");
        pso_repeat_hc = make_pso("qwen4_repeat_hc_kernel");
        pso_hc_mean = make_pso("qwen4_hc_mean_kernel");
        pso_ple_ngram_lookup = make_pso("qwen4_ple_ngram_lookup_kernel");
        pso_ple_dequant_staged = make_pso("qwen4_ple_dequant_staged_kernel");
        pso_ple_update_hist = make_pso("qwen4_ple_update_hist_kernel");
        pso_ple_gate = make_pso("qwen4_ple_gate_kernel");
        pso_dilated_conv1d_silu_add = make_pso("qwen4_dilated_conv1d_silu_add_kernel");
        pso_causal_conv1d_silu = make_pso("qwen4_causal_conv1d_silu_kernel");
        pso_gated_delta_rule = make_pso("qwen4_gated_delta_rule_kernel");
        pso_attn_qk_prep = make_pso("qwen4_attn_qk_prep_kernel");
        pso_qsa_q_prep = make_pso("qwen4_qsa_q_prep_kernel");
        pso_qsa_k_compress = make_pso("qwen4_qsa_k_compress_kernel");
        pso_qsa_score_groups = make_pso("qwen4_qsa_score_groups_kernel");
        pso_qsa_topk_groups = make_pso("qwen4_qsa_topk_groups_kernel");
        pso_sparse_attn = make_pso("qwen4_sparse_attn_kernel");
        pso_moe_router = make_pso("qwen4_moe_router_kernel");
        pso_moe_nvfp4_gate_up = make_pso("qwen4_moe_nvfp4_gate_up_kernel");
        pso_moe_nvfp4_down = make_pso("qwen4_moe_nvfp4_down_kernel");
        pso_moe_nvfp4_gate_up_2row = make_pso("qwen4_moe_nvfp4_gate_up_2row_kernel");
        pso_moe_nvfp4_down_2row = make_pso("qwen4_moe_nvfp4_down_2row_kernel");
        pso_moe_q2_gate_up = make_pso("qwen4_moe_q2_gate_up_kernel");
        pso_moe_q2_down = make_pso("qwen4_moe_q2_down_kernel");
        pso_swiglu = make_pso("qwen4_swiglu_kernel");
        pso_add_gated_shared = make_pso("qwen4_add_gated_shared_kernel");
        pso_argmax_stage1 = make_pso("qwen4_argmax_stage1_kernel");
        pso_argmax_stage2 = make_pso("qwen4_argmax_stage2_kernel");
    }

    void encode_linear_bf16(id<MTLComputeCommandEncoder> enc,
                            id<MTLBuffer> X, size_t x_off,
                            id<MTLBuffer> W, size_t w_off,
                            id<MTLBuffer> Y_bf, size_t y_bf_off,
                            id<MTLBuffer> Y_f32, size_t y_f32_off,
                            uint32_t M, uint32_t N, uint32_t K, bool out_fp32)
    {
        if (!out_fp32 && M >= 128u && N >= 64u && (K & 31u) == 0u && pso_bf16_gemm_tiled128x64) {
            GemvParams gp{M, N, K, 0u};
            [enc setComputePipelineState:pso_bf16_gemm_tiled128x64];
            [enc setBuffer:X offset:x_off atIndex:0];
            [enc setBuffer:W offset:w_off atIndex:1];
            [enc setBuffer:Y_bf offset:y_bf_off atIndex:2];
            [enc setBytes:&gp length:sizeof(gp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, (M + 127u) / 128u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return;
        }
        if (!out_fp32 && M >= 32u && (K & 31u) == 0u) {
            GemvParams gp{M, N, K, 0u};
            [enc setComputePipelineState:pso_bf16_gemm_tiled64];
            [enc setBuffer:X offset:x_off atIndex:0];
            [enc setBuffer:W offset:w_off atIndex:1];
            [enc setBuffer:Y_bf offset:y_bf_off atIndex:2];
            [enc setBytes:&gp length:sizeof(gp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, (M + 63u) / 64u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return;
        }
        if (!out_fp32 && M >= 16u && (K & 31u) == 0u) {
            GemvParams gp{M, N, K, 0u};
            [enc setComputePipelineState:pso_bf16_gemm_tiled];
            [enc setBuffer:X offset:x_off atIndex:0];
            [enc setBuffer:W offset:w_off atIndex:1];
            [enc setBuffer:Y_bf offset:y_bf_off atIndex:2];
            [enc setBytes:&gp length:sizeof(gp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((N + 31u) / 32u, (M + 31u) / 32u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return;
        }
        GemvParams gp{M, N, K, out_fp32 ? 1u : 0u};
        if (M >= 2u && M <= 8u && N > 128u && (K & 3u) == 0u) {
            [enc setComputePipelineState:pso_bf16_small_gemm];
            [enc setBuffer:X offset:x_off atIndex:0];
            [enc setBuffer:W offset:w_off atIndex:1];
            [enc setBuffer:(Y_bf ? Y_bf : b_dummy) offset:y_bf_off atIndex:2];
            [enc setBuffer:(Y_f32 ? Y_f32 : b_dummy) offset:y_f32_off atIndex:3];
            [enc setBytes:&gp length:sizeof(gp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(N, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            return;
        }
        if (N <= 128u && (K & 3u) == 0u) {
            [enc setComputePipelineState:pso_bf16_gemv_1sg];
            [enc setBuffer:X offset:x_off atIndex:0];
            [enc setBuffer:W offset:w_off atIndex:1];
            [enc setBuffer:(Y_bf ? Y_bf : b_dummy) offset:y_bf_off atIndex:2];
            [enc setBuffer:(Y_f32 ? Y_f32 : b_dummy) offset:y_f32_off atIndex:3];
            [enc setBytes:&gp length:sizeof(gp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(N, M, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            return;
        }
        [enc setComputePipelineState:pso_bf16_gemv];
        [enc setBuffer:X offset:x_off atIndex:0];
        [enc setBuffer:W offset:w_off atIndex:1];
        [enc setBuffer:(Y_bf ? Y_bf : b_dummy) offset:y_bf_off atIndex:2];
        [enc setBuffer:(Y_f32 ? Y_f32 : b_dummy) offset:y_f32_off atIndex:3];
        [enc setBytes:&gp length:sizeof(gp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((N + 3u) / 4u, M, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    void encode_linear_fp8(id<MTLComputeCommandEncoder> enc,
                           id<MTLBuffer> X, size_t x_off,
                           id<MTLBuffer> W8, size_t w8_off,
                           id<MTLBuffer> Wsc, size_t wsc_off,
                           id<MTLBuffer> Y_bf, size_t y_bf_off,
                           id<MTLBuffer> Y_f32, size_t y_f32_off,
                           uint32_t M, uint32_t N, uint32_t K, bool out_fp32)
    {
        GemvParams gp{M, N, K, out_fp32 ? 1u : 0u};
        if (M >= 9u && (K & 63u) == 0u && pso_fp8_gemm_mpp64 != nil) {
            [enc setComputePipelineState:pso_fp8_gemm_mpp64];
            [enc setBuffer:X offset:x_off atIndex:0];
            [enc setBuffer:W8 offset:w8_off atIndex:1];
            [enc setBuffer:Wsc offset:wsc_off atIndex:2];
            [enc setBuffer:(Y_bf ? Y_bf : b_dummy) offset:y_bf_off atIndex:3];
            [enc setBuffer:(Y_f32 ? Y_f32 : b_dummy) offset:y_f32_off atIndex:4];
            [enc setBytes:&gp length:sizeof(gp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, (M + 31u) / 32u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return;
        }
        if (M >= 9u && (K & 31u) == 0u) {
            [enc setComputePipelineState:pso_fp8_gemm_tiled];
            [enc setBuffer:X offset:x_off atIndex:0];
            [enc setBuffer:W8 offset:w8_off atIndex:1];
            [enc setBuffer:Wsc offset:wsc_off atIndex:2];
            [enc setBuffer:(Y_bf ? Y_bf : b_dummy) offset:y_bf_off atIndex:3];
            [enc setBuffer:(Y_f32 ? Y_f32 : b_dummy) offset:y_f32_off atIndex:4];
            [enc setBytes:&gp length:sizeof(gp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((N + 31u) / 32u, (M + 31u) / 32u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return;
        }
        if (M >= 2u && M <= 8u && (K & 3u) == 0u) {
            [enc setComputePipelineState:pso_fp8_small_gemm];
            [enc setBuffer:X offset:x_off atIndex:0];
            [enc setBuffer:W8 offset:w8_off atIndex:1];
            [enc setBuffer:Wsc offset:wsc_off atIndex:2];
            [enc setBuffer:(Y_bf ? Y_bf : b_dummy) offset:y_bf_off atIndex:3];
            [enc setBuffer:(Y_f32 ? Y_f32 : b_dummy) offset:y_f32_off atIndex:4];
            [enc setBytes:&gp length:sizeof(gp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((N + 7u) / 8u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return;
        }
        if (M == 1u && (K & 3u) == 0u && pso_fp8_gemv_t1 != nil) {
            [enc setComputePipelineState:pso_fp8_gemv_t1];
            [enc setBuffer:X offset:x_off atIndex:0];
            [enc setBuffer:W8 offset:w8_off atIndex:1];
            [enc setBuffer:Wsc offset:wsc_off atIndex:2];
            [enc setBuffer:(Y_bf ? Y_bf : b_dummy) offset:y_bf_off atIndex:3];
            [enc setBuffer:(Y_f32 ? Y_f32 : b_dummy) offset:y_f32_off atIndex:4];
            [enc setBytes:&gp length:sizeof(gp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((N + 7u) / 8u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return;
        }
        [enc setComputePipelineState:pso_fp8_gemv];
        [enc setBuffer:X offset:x_off atIndex:0];
        [enc setBuffer:W8 offset:w8_off atIndex:1];
        [enc setBuffer:Wsc offset:wsc_off atIndex:2];
        [enc setBuffer:(Y_bf ? Y_bf : b_dummy) offset:y_bf_off atIndex:3];
        [enc setBuffer:(Y_f32 ? Y_f32 : b_dummy) offset:y_f32_off atIndex:4];
        [enc setBytes:&gp length:sizeof(gp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((N + 3u) / 4u, M, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    void encode_linear(id<MTLComputeCommandEncoder> enc,
                       id<MTLBuffer> X, size_t x_off,
                       const MetalQ4Linear& W,
                       id<MTLBuffer> Y_bf, size_t y_bf_off,
                       id<MTLBuffer> Y_f32, size_t y_f32_off,
                       uint32_t M, uint32_t N, uint32_t K, bool out_fp32)
    {
        if (W.is_nvfp4) {
            Q4LinearNvfp4Params p{M, N, K, out_fp32 ? 1u : 0u, W.w_gs};
            [enc setComputePipelineState:pso_linear_nvfp4];
            [enc setBuffer:X offset:x_off atIndex:0];
            [enc setBuffer:W.w offset:0 atIndex:1];
            [enc setBuffer:W.w_sc offset:0 atIndex:2];
            [enc setBuffer:(Y_bf ? Y_bf : b_dummy) offset:y_bf_off atIndex:3];
            [enc setBuffer:(Y_f32 ? Y_f32 : b_dummy) offset:y_f32_off atIndex:4];
            [enc setBytes:&p length:sizeof(p) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((N + 3u) / 4u, M, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return;
        }
        if (W.is_fp8) {
            encode_linear_fp8(enc, X, x_off, W.w, 0, W.w_sc, 0, Y_bf, y_bf_off, Y_f32, y_f32_off, M, N, K, out_fp32);
            return;
        }
        encode_linear_bf16(enc, X, x_off, W.w, 0, Y_bf, y_bf_off, Y_f32, y_f32_off, M, N, K, out_fp32);
    }

    void encode_rmsnorm(id<MTLComputeCommandEncoder> enc,
                        id<MTLBuffer> x, id<MTLBuffer> w, id<MTLBuffer> out,
                        uint32_t rows, uint32_t total_dim, uint32_t group_size, float eps)
    {
        uint32_t num_groups = total_dim / group_size;
        uint32_t blocks = rows * num_groups;
        uint32_t threads = (group_size >= 256u) ? 256u : 128u;
        Q4RmsNormParams p{total_dim, group_size, eps};
        [enc setComputePipelineState:pso_rmsnorm];
        [enc setBuffer:x offset:0 atIndex:0];
        [enc setBuffer:w offset:0 atIndex:1];
        [enc setBuffer:out offset:0 atIndex:2];
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(blocks, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    }

    void encode_hc_pre(id<MTLComputeCommandEncoder> enc, const Qwen4Config& cfg,
                       const MetalQ4HCWeights& w, uint32_t T, bool compute_inject)
    {
        uint32_t D = (uint32_t)cfg.hidden_size;
        uint32_t hc = (uint32_t)cfg.hc_count;
        uint32_t hc_D = hc * D;
        uint32_t lowrank = (uint32_t)cfg.hc_lowrank;

        encode_rmsnorm(enc, b_hyper, w.hc_norm, b_hyper_norm, T, hc_D, D, cfg.rms_norm_eps);
        encode_linear(enc, b_hyper_norm, 0, w.input_mix_weight_down, b_hc_down, 0, nil, 0, T, lowrank, hc_D, false);

        {
            uint32_t n = T * lowrank;
            Q4HcSiluScaleParams p{n, 1.0f / float(hc)};
            [enc setComputePipelineState:pso_hc_silu_scale];
            [enc setBuffer:b_hc_down offset:0 atIndex:0];
            [enc setBytes:&p length:sizeof(p) atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake((n + 255u) / 256u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        encode_linear(enc, b_hc_down, 0, w.input_mix_weight_up, b_hc_up, 0, nil, 0, T, hc_D, lowrank, false);

        {
            uint32_t n = T * D;
            Q4HcParams p{T, hc, D};
            [enc setComputePipelineState:pso_hc_mix];
            [enc setBuffer:b_hyper_norm offset:0 atIndex:0];
            [enc setBuffer:b_hc_up offset:0 atIndex:1];
            [enc setBuffer:b_mixed offset:0 atIndex:2];
            [enc setBytes:&p length:sizeof(p) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((n + 255u) / 256u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        if (compute_inject) {
            encode_linear(enc, b_hyper_norm, 0, w.block_inject_weight, b_hc_inj, 0, nil, 0, T, hc, hc_D, false);
        }
    }

    void encode_hc_inject(id<MTLComputeCommandEncoder> enc, const Qwen4Config& cfg, uint32_t T) {
        uint32_t D = (uint32_t)cfg.hidden_size;
        uint32_t hc = (uint32_t)cfg.hc_count;
        uint32_t n = T * hc * D;
        Q4HcParams p{T, hc, D};
        [enc setComputePipelineState:pso_hc_inject];
        [enc setBuffer:b_hyper offset:0 atIndex:0];
        [enc setBuffer:b_sub_out offset:0 atIndex:1];
        [enc setBuffer:b_hc_inj offset:0 atIndex:2];
        [enc setBuffer:b_hyper offset:0 atIndex:3];
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((n + 255u) / 256u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void stage_embed_nvme(const Qwen4Config& cfg, const int32_t* h_tokens, uint32_t T) {
        if (!nvme_embed_active || T == 0u) return;
        const size_t row_bytes = static_cast<size_t>(cfg.hidden_size) * sizeof(uint16_t);
        const int64_t vocab = static_cast<int64_t>(cfg.vocab_size);
        uint8_t* dst = static_cast<uint8_t*>(b_embed.contents);
        auto do_tok = [&](uint32_t t) {
            int32_t tok = h_tokens[t];
            if (tok < 0 || static_cast<int64_t>(tok) >= vocab) {
                std::memset(dst + static_cast<size_t>(t) * row_bytes, 0, row_bytes);
                return;
            }
            SafetensorsFile::pread_resolved(
                embed_slice,
                static_cast<size_t>(tok) * row_bytes,
                dst + static_cast<size_t>(t) * row_bytes,
                row_bytes);
        };
        if (T >= 8u) {
            std::mutex err_mu;
            std::exception_ptr io_err = nullptr;
            std::mutex* err_mu_ptr = &err_mu;
            std::exception_ptr* io_err_ptr = &io_err;
            dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
            dispatch_apply(static_cast<size_t>(T), q, ^(size_t ti) {
                try {
                    do_tok(static_cast<uint32_t>(ti));
                } catch (...) {
                    std::lock_guard<std::mutex> lk(*err_mu_ptr);
                    if (!*io_err_ptr) *io_err_ptr = std::current_exception();
                }
            });
            if (io_err) std::rethrow_exception(io_err);
        } else {
            for (uint32_t t = 0u; t < T; ++t) do_tok(t);
        }
    }

    void stage_ple_nvme(const Qwen4Config& cfg, const int32_t* h_tokens, uint32_t T, int slot_id) {
        if (!nvme_ple_active || T == 0u) return;
        auto tp0 = profile_enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        const int64_t* tok_hist = static_cast<const int64_t*>(slots[slot_id].ple_tok_hist.contents);
        for (auto& lw : layers) {
            if (!lw.ple.present || !lw.ple.nvme_mode) continue;
            uint8_t* dst = static_cast<uint8_t*>(lw.ple.staged_fp8.contents);
            const size_t n_shards = lw.ple.shard_slices.size();
            const auto* slices = lw.ple.shard_slices.data();
            auto do_token = [&](uint32_t t) {
                for (uint32_t h = 0u; h < 16u; ++h) {
                    Qwen4PleLocation loc = qwen4_ple_ngram_locate(
                        h_tokens, tok_hist,
                        lw.ple.h_multipliers.data(),
                        lw.ple.h_head_vocab_sizes.data(),
                        lw.ple.h_head_offsets.data(),
                        cfg.eos_token_id, lw.ple.rows_per_shard, t, h);
                    if (loc.shard < 0 || static_cast<size_t>(loc.shard) >= n_shards || loc.local_row < 0) {
                        throw std::runtime_error("NVMe PLE n-gram lookup out of bounds");
                    }
                    SafetensorsFile::pread_resolved(
                        slices[static_cast<size_t>(loc.shard)],
                        static_cast<size_t>(loc.local_row) * 128u,
                        dst + (static_cast<size_t>(t) * 16u + static_cast<size_t>(h)) * 128u,
                        128u);
                }
            };
            if (T >= 8u) {
                std::mutex err_mu;
                std::exception_ptr io_err = nullptr;
                std::mutex* err_mu_ptr = &err_mu;
                std::exception_ptr* io_err_ptr = &io_err;
                dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
                dispatch_apply(static_cast<size_t>(T), q, ^(size_t ti) {
                    try {
                        do_token(static_cast<uint32_t>(ti));
                    } catch (...) {
                        std::lock_guard<std::mutex> lk(*err_mu_ptr);
                        if (!*io_err_ptr) *io_err_ptr = std::current_exception();
                    }
                });
                if (io_err) std::rethrow_exception(io_err);
            } else {
                for (uint32_t t = 0u; t < T; ++t) do_token(t);
            }
            ple_nvme_reads += static_cast<uint64_t>(T) * 16u;
        }
        if (profile_enabled) {
            prof_ple_nvme_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
        }
    }

    void load_cold_expert_into_slot(const MetalQ4LayerWeights& lw, int expert_id, int pool_slot) {
        const auto& es = lw.cold_experts[static_cast<size_t>(expert_id)];
        const size_t s = static_cast<size_t>(pool_slot);
        const bool nc = cold_moe_nocache;
        uint8_t* p_wg    = static_cast<uint8_t*>(pool_w_gate.contents);
        uint8_t* p_wg_sc = static_cast<uint8_t*>(pool_w_gate_sc.contents);
        float*   p_wg_gs = static_cast<float*>(pool_w_gate_gs.contents);
        uint8_t* p_wu    = static_cast<uint8_t*>(pool_w_up.contents);
        uint8_t* p_wu_sc = static_cast<uint8_t*>(pool_w_up_sc.contents);
        float*   p_wu_gs = static_cast<float*>(pool_w_up_gs.contents);
        uint8_t* p_wd    = static_cast<uint8_t*>(pool_w_down.contents);
        uint8_t* p_wd_sc = static_cast<uint8_t*>(pool_w_down_sc.contents);
        float*   p_wd_gs = static_cast<float*>(pool_w_down_gs.contents);

        SafetensorsFile::pread_resolved(es.w_gate,    0, p_wg    + s * gate_w_one,  gate_w_one,    nc);
        SafetensorsFile::pread_resolved(es.w_gate_sc, 0, p_wg_sc + s * gate_sc_one, gate_sc_one,   nc);
        SafetensorsFile::pread_resolved(es.w_gate_gs, 0, &p_wg_gs[s],               sizeof(float), nc);

        SafetensorsFile::pread_resolved(es.w_up,      0, p_wu    + s * gate_w_one,  gate_w_one,    nc);
        SafetensorsFile::pread_resolved(es.w_up_sc,   0, p_wu_sc + s * gate_sc_one, gate_sc_one,   nc);
        SafetensorsFile::pread_resolved(es.w_up_gs,   0, &p_wu_gs[s],               sizeof(float), nc);

        SafetensorsFile::pread_resolved(es.w_down,    0, p_wd    + s * down_w_one,  down_w_one,    nc);
        SafetensorsFile::pread_resolved(es.w_down_sc, 0, p_wd_sc + s * down_sc_one, down_sc_one,   nc);
        SafetensorsFile::pread_resolved(es.w_down_gs, 0, &p_wd_gs[s],               sizeof(float), nc);
    }

    void encode_forward_hidden(__strong id<MTLCommandBuffer>& cb,
                               __strong id<MTLComputeCommandEncoder>& enc,
                               const Qwen4Config& cfg,
                               uint32_t T, uint32_t start_pos, int slot_id)
    {
        const uint32_t D = (uint32_t)cfg.hidden_size;
        const uint32_t hc = (uint32_t)cfg.hc_count;
        const uint32_t hc_D = hc * D;
        const uint32_t E = (uint32_t)cfg.num_experts;
        const uint32_t K = (uint32_t)cfg.num_experts_per_tok;
        const uint32_t inter = (uint32_t)cfg.moe_intermediate_size;
        const uint32_t sh_inter = (uint32_t)cfg.shared_expert_intermediate_size;
        const uint32_t lin_kh = (uint32_t)cfg.linear_num_key_heads;
        const uint32_t lin_vh = (uint32_t)cfg.linear_num_value_heads;
        const uint32_t lin_kdim = (uint32_t)cfg.linear_key_head_dim;
        const uint32_t lin_vdim = (uint32_t)cfg.linear_value_head_dim;
        const uint32_t lin_conv_dim = lin_kh * lin_kdim * 2u + lin_vh * lin_vdim;
        const uint32_t val_dim = lin_vh * lin_vdim;
        const uint32_t Hq = (uint32_t)cfg.num_attention_heads;
        const uint32_t Hkv = (uint32_t)cfg.num_key_value_heads;
        const uint32_t HD = (uint32_t)cfg.head_dim;
        const uint32_t q_dim = Hq * HD;
        const uint32_t kv_dim = Hkv * HD;
        const uint32_t idx_heads = (uint32_t)cfg.indexer_n_heads;
        const uint32_t idx_dim = (uint32_t)cfg.indexer_head_dim;
        const uint32_t idx_qk_dim = (idx_heads + (uint32_t)cfg.indexer_kv_heads) * idx_dim;
        const uint32_t compress_ratio = (uint32_t)cfg.indexer_compress_ratio;
        const uint32_t budget = (uint32_t)cfg.indexer_budget;
        const uint32_t group_budget = budget / compress_ratio;
        auto& sl = slots[slot_id];

        // Embed + repeat across hc_count streams
        if (!nvme_embed_active) {
            uint32_t n = T * D;
            if (embed_w.is_nvfp4) {
                Q4EmbedNvfp4Params p{T, D, embed_w.w_gs};
                [enc setComputePipelineState:pso_embed_nvfp4];
                [enc setBuffer:embed_w.w offset:0 atIndex:0];
                [enc setBuffer:embed_w.w_sc offset:0 atIndex:1];
                [enc setBuffer:b_tokens offset:0 atIndex:2];
                [enc setBuffer:b_embed offset:0 atIndex:3];
                [enc setBytes:&p length:sizeof(p) atIndex:4];
            } else {
                Q4EmbedParams p{T, D};
                [enc setComputePipelineState:pso_embed];
                [enc setBuffer:embed_w.w offset:0 atIndex:0];
                [enc setBuffer:b_tokens offset:0 atIndex:1];
                [enc setBuffer:b_embed offset:0 atIndex:2];
                [enc setBytes:&p length:sizeof(p) atIndex:3];
            }
            [enc dispatchThreadgroups:MTLSizeMake((n + 255u) / 256u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        {
            uint32_t n = T * hc_D;
            Q4HcParams p{T, hc, D};
            [enc setComputePipelineState:pso_repeat_hc];
            [enc setBuffer:b_embed offset:0 atIndex:0];
            [enc setBuffer:b_hyper offset:0 atIndex:1];
            [enc setBytes:&p length:sizeof(p) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((n + 255u) / 256u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        const bool prof = profile_enabled;
        auto t_stage = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        if (prof) {
            prof_steps += 1;
            prof_tokens += T;
        }

        for (int l = 0; l < cfg.num_hidden_layers; ++l) {
            const auto& lw = layers[l];

            // 1. Optional PLE N-gram injection (layer 1)
            if (lw.ple.present) {
                if (lw.ple.nvme_mode) {
                    uint32_t n_ple = T * 2048u;
                    Q4PleDequantParams dp{n_ple, lw.ple.ngram_weight_scale};
                    [enc setComputePipelineState:pso_ple_dequant_staged];
                    [enc setBuffer:lw.ple.staged_fp8 offset:0 atIndex:0];
                    [enc setBuffer:b_ple_emb offset:0 atIndex:1];
                    [enc setBytes:&dp length:sizeof(dp) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake((n_ple + 255u) / 256u, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else {
                    if (!lw.ple.shard_resources.empty()) {
                        [enc useResources:lw.ple.shard_resources.data()
                                    count:lw.ple.shard_resources.size()
                                    usage:MTLResourceUsageRead];
                    }
                    {
                        Q4PleLookupParams p{T, cfg.eos_token_id, lw.ple.rows_per_shard, lw.ple.ngram_weight_scale};
                        [enc setComputePipelineState:pso_ple_ngram_lookup];
                        [enc setBuffer:b_tokens offset:0 atIndex:0];
                        [enc setBuffer:sl.ple_tok_hist offset:0 atIndex:1];
                        [enc setBuffer:lw.ple.layer_multipliers offset:0 atIndex:2];
                        [enc setBuffer:lw.ple.head_vocab_sizes offset:0 atIndex:3];
                        [enc setBuffer:lw.ple.head_offsets offset:0 atIndex:4];
                        [enc setBuffer:lw.ple.shard_ptrs_buf offset:0 atIndex:5];
                        [enc setBuffer:b_ple_emb offset:0 atIndex:6];
                        [enc setBytes:&p length:sizeof(p) atIndex:7];
                        [enc dispatchThreadgroups:MTLSizeMake(T, 16, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                }
                {
                    Q4PleUpdateHistParams p{T};
                    [enc setComputePipelineState:pso_ple_update_hist];
                    [enc setBuffer:b_tokens offset:0 atIndex:0];
                    [enc setBuffer:sl.ple_tok_hist offset:0 atIndex:1];
                    [enc setBytes:&p length:sizeof(p) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
                }

                encode_linear(enc, b_ple_emb, 0, lw.ple.key_proj, b_ple_key, 0, nil, 0,
                              T, hc_D, (uint32_t)cfg.ple_embed_dim, false);
                encode_rmsnorm(enc, b_ple_key, lw.ple.norm_key, b_ple_key, T, hc_D, D, cfg.rms_norm_eps);
                encode_linear(enc, b_ple_emb, 0, lw.ple.value_proj, b_ple_val, 0, nil, 0,
                              T, D, (uint32_t)cfg.ple_embed_dim, false);
                encode_rmsnorm(enc, b_hyper, lw.ple.norm_query, b_ple_qnorm, T, hc_D, D, cfg.rms_norm_eps);

                {
                    Q4HcParams p{T, hc, D};
                    [enc setComputePipelineState:pso_ple_gate];
                    [enc setBuffer:b_ple_key offset:0 atIndex:0];
                    [enc setBuffer:b_ple_qnorm offset:0 atIndex:1];
                    [enc setBuffer:b_ple_val offset:0 atIndex:2];
                    [enc setBuffer:b_ple_gv offset:0 atIndex:3];
                    [enc setBytes:&p length:sizeof(p) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(T * hc, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                encode_rmsnorm(enc, b_ple_gv, lw.ple.norm_conv, b_ple_gv_norm, T, hc_D, D, cfg.rms_norm_eps);
                {
                    uint32_t n_hc = T * hc_D;
                    Q4ElemParams p{n_hc};
                    [enc setComputePipelineState:pso_bf16_add_inplace];
                    [enc setBuffer:b_hyper offset:0 atIndex:0];
                    [enc setBuffer:b_ple_gv offset:0 atIndex:1];
                    [enc setBytes:&p length:sizeof(p) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake((n_hc + 255u) / 256u, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                {
                    Q4DilatedConvParams p{T, hc_D, (uint32_t)cfg.ple_conv_kernel_size, (uint32_t)cfg.ngram_size};
                    [enc setComputePipelineState:pso_dilated_conv1d_silu_add];
                    [enc setBuffer:b_ple_gv_norm offset:0 atIndex:0];
                    [enc setBuffer:b_hyper offset:0 atIndex:1];
                    [enc setBuffer:lw.ple.conv1d_w offset:0 atIndex:2];
                    [enc setBuffer:sl.ple_conv_state offset:0 atIndex:3];
                    [enc setBuffer:b_hyper offset:0 atIndex:4];
                    [enc setBytes:&p length:sizeof(p) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake((hc_D + 255u) / 256u, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            }

            // 2. Attention HC pre-mix
            encode_hc_pre(enc, cfg, lw.attn_hc, T, true);

            // 3. Linear Attention (Gated DeltaNet) or Full Attention (QSA)
            if (lw.is_linear) {
                encode_linear(enc, b_mixed, 0, lw.lin_in_proj_qkv, b_lin_qkv, 0, nil, 0, T, lin_conv_dim, D, false);
                encode_linear(enc, b_mixed, 0, lw.lin_in_proj_z, b_lin_z, 0, nil, 0, T, val_dim, D, false);
                encode_linear(enc, b_mixed, 0, lw.lin_in_proj_a, b_lin_a, 0, nil, 0, T, lin_vh, D, false);
                encode_linear(enc, b_mixed, 0, lw.lin_in_proj_b, b_lin_b, 0, nil, 0, T, lin_vh, D, false);

                {
                    Q4CausalConvParams p{T, lin_conv_dim, (uint32_t)cfg.linear_conv_kernel_dim};
                    [enc setComputePipelineState:pso_causal_conv1d_silu];
                    [enc setBuffer:b_lin_qkv offset:0 atIndex:0];
                    [enc setBuffer:lw.lin_conv1d_w offset:0 atIndex:1];
                    [enc setBuffer:sl.lin_conv_state[lw.linear_idx] offset:0 atIndex:2];
                    [enc setBuffer:b_lin_qkv_conv offset:0 atIndex:3];
                    [enc setBytes:&p length:sizeof(p) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake((lin_conv_dim + 255u) / 256u, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                {
                    Q4DeltaRuleParams p{T, lin_kh, lin_vh, lin_vdim};
                    [enc setComputePipelineState:pso_gated_delta_rule];
                    [enc setBuffer:b_lin_qkv_conv offset:0 atIndex:0];
                    [enc setBuffer:b_lin_a offset:0 atIndex:1];
                    [enc setBuffer:b_lin_b offset:0 atIndex:2];
                    [enc setBuffer:lw.lin_A_log offset:0 atIndex:3];
                    [enc setBuffer:lw.lin_dt_bias offset:0 atIndex:4];
                    [enc setBuffer:sl.lin_ssm_state[lw.linear_idx] offset:0 atIndex:5];
                    [enc setBuffer:b_lin_out offset:0 atIndex:6];
                    [enc setBytes:&p length:sizeof(p) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(lin_vh, 4, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
                {
                    uint32_t use_sig = (cfg.output_gate_type == "sigmoid") ? 1u : 0u;
                    Q4RmsNormGatedParams p{lin_vdim, cfg.rms_norm_eps, use_sig};
                    [enc setComputePipelineState:pso_rmsnorm_gated];
                    [enc setBuffer:b_lin_out offset:0 atIndex:0];
                    [enc setBuffer:b_lin_z offset:0 atIndex:1];
                    [enc setBuffer:lw.lin_norm_w offset:0 atIndex:2];
                    [enc setBuffer:b_lin_out offset:0 atIndex:3];
                    [enc setBytes:&p length:sizeof(p) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(T * lin_vh, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
                encode_linear(enc, b_lin_out, 0, lw.lin_out_proj, b_sub_out, 0, nil, 0, T, D, val_dim, false);
            } else {
                encode_linear(enc, b_mixed, 0, lw.attn_q_proj, b_attn_qproj, 0, nil, 0, T, q_dim * 2u, D, false);
                encode_linear(enc, b_mixed, 0, lw.attn_k_proj, b_attn_k, 0, nil, 0, T, kv_dim, D, false);
                encode_linear(enc, b_mixed, 0, lw.attn_v_proj, b_attn_v, 0, nil, 0, T, kv_dim, D, false);
                encode_linear(enc, b_mixed, 0, lw.idx_qk_proj, b_idx_qk, 0, nil, 0, T, idx_qk_dim, D, false);

                {
                    Q4AttnQkPrepParams p{T, start_pos, Hq, Hkv, HD, (uint32_t)cfg.rotary_dim, cfg.rope_theta, cfg.rms_norm_eps};
                    [enc setComputePipelineState:pso_attn_qk_prep];
                    [enc setBuffer:b_attn_qproj offset:0 atIndex:0];
                    [enc setBuffer:b_attn_k offset:0 atIndex:1];
                    [enc setBuffer:b_attn_v offset:0 atIndex:2];
                    [enc setBuffer:lw.attn_q_norm offset:0 atIndex:3];
                    [enc setBuffer:lw.attn_k_norm offset:0 atIndex:4];
                    [enc setBuffer:b_attn_q offset:0 atIndex:5];
                    [enc setBuffer:b_attn_gate offset:0 atIndex:6];
                    [enc setBuffer:sl.k_cache[lw.full_idx] offset:0 atIndex:7];
                    [enc setBuffer:sl.v_cache[lw.full_idx] offset:0 atIndex:8];
                    [enc setBytes:&p length:sizeof(p) atIndex:9];
                    [enc dispatchThreadgroups:MTLSizeMake(T, Hq + Hkv, 1)
                        threadsPerThreadgroup:MTLSizeMake(HD, 1, 1)];
                }

                uint32_t max_pos = start_pos + T - 1u;
                bool use_sparse = (max_pos + 1u) > budget;

                {
                    Q4QsaPrepParams p{T, start_pos, idx_heads, idx_dim, (uint32_t)cfg.rotary_dim,
                                      compress_ratio, cfg.rope_theta, cfg.rms_norm_eps};
                    if (use_sparse) {
                        [enc setComputePipelineState:pso_qsa_q_prep];
                        [enc setBuffer:b_idx_qk offset:0 atIndex:0];
                        [enc setBuffer:lw.idx_q_norm offset:0 atIndex:1];
                        [enc setBuffer:b_idx_q offset:0 atIndex:2];
                        [enc setBytes:&p length:sizeof(p) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(T, idx_heads, 1)
                            threadsPerThreadgroup:MTLSizeMake(idx_dim, 1, 1)];
                    }
                    [enc setComputePipelineState:pso_qsa_k_compress];
                    [enc setBuffer:b_idx_qk offset:0 atIndex:0];
                    [enc setBuffer:lw.idx_k_norm offset:0 atIndex:1];
                    [enc setBuffer:sl.idx_k_tail[lw.full_idx] offset:0 atIndex:2];
                    [enc setBuffer:sl.idx_comp_k[lw.full_idx] offset:0 atIndex:3];
                    [enc setBytes:&p length:sizeof(p) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(idx_dim, 1, 1)];
                }

                if (use_sparse) {
                    uint32_t cur_max_groups = (max_pos + 1u) / compress_ratio;
                    {
                        Q4QsaScoreParams p{T, start_pos, cur_max_groups, idx_heads, idx_dim, compress_ratio};
                        [enc setComputePipelineState:pso_qsa_score_groups];
                        [enc setBuffer:b_idx_q offset:0 atIndex:0];
                        [enc setBuffer:sl.idx_comp_k[lw.full_idx] offset:0 atIndex:1];
                        [enc setBuffer:b_qsa_scores offset:0 atIndex:2];
                        [enc setBytes:&p length:sizeof(p) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake((cur_max_groups + 127u) / 128u, T, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                    {
                        Q4QsaTopkParams p{T, start_pos, cur_max_groups, compress_ratio, group_budget};
                        [enc setComputePipelineState:pso_qsa_topk_groups];
                        [enc setBuffer:b_qsa_scores offset:0 atIndex:0];
                        [enc setBuffer:b_qsa_sel offset:0 atIndex:1];
                        [enc setBytes:&p length:sizeof(p) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                }

                {
                    Q4SparseAttnParams p{T, start_pos, Hq, Hkv, HD, compress_ratio, group_budget, use_sparse ? 1u : 0u};
                    [enc setComputePipelineState:pso_sparse_attn];
                    [enc setBuffer:b_attn_q offset:0 atIndex:0];
                    [enc setBuffer:b_attn_gate offset:0 atIndex:1];
                    [enc setBuffer:sl.k_cache[lw.full_idx] offset:0 atIndex:2];
                    [enc setBuffer:sl.v_cache[lw.full_idx] offset:0 atIndex:3];
                    [enc setBuffer:b_qsa_sel offset:0 atIndex:4];
                    [enc setBuffer:b_attn_out offset:0 atIndex:5];
                    [enc setBytes:&p length:sizeof(p) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(T, Hq, 1)
                        threadsPerThreadgroup:MTLSizeMake(HD, 1, 1)];
                }

                encode_linear(enc, b_attn_out, 0, lw.attn_o_proj, b_sub_out, 0, nil, 0, T, D, q_dim, false);
            }

            // 4. Attention HC inject
            encode_hc_inject(enc, cfg, T);

            // 5. MLP HC pre-mix
            encode_hc_pre(enc, cfg, lw.mlp_hc, T, true);

            // 6. Sparse MoE (256 NVFP4 or Q2_G32_SYM_FP8 experts, top-8) + Gated Shared Expert
            encode_linear(enc, b_mixed, 0, lw.moe_gate, b_router_logits, 0, nil, 0, T, E, D, false);
            {
                Q4MoeRouterParams p{E, K, cfg.norm_topk_prob ? 1u : 0u};
                [enc setComputePipelineState:pso_moe_router];
                [enc setBuffer:b_router_logits offset:0 atIndex:0];
                [enc setBuffer:b_topk_ids offset:0 atIndex:1];
                [enc setBuffer:b_topk_weights offset:0 atIndex:2];
                [enc setBytes:&p length:sizeof(p) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            auto encode_shared_expert = [&](id<MTLComputeCommandEncoder> e_sh) {
                encode_linear(e_sh, b_mixed, 0, lw.shared_gate_proj, b_shared_gate, 0, nil, 0, T, sh_inter, D, false);
                encode_linear(e_sh, b_mixed, 0, lw.shared_up_proj, b_shared_up, 0, nil, 0, T, sh_inter, D, false);
                {
                    uint32_t n = T * sh_inter;
                    Q4ElemParams p{n};
                    [e_sh setComputePipelineState:pso_swiglu];
                    [e_sh setBuffer:b_shared_gate offset:0 atIndex:0];
                    [e_sh setBuffer:b_shared_up offset:0 atIndex:1];
                    [e_sh setBuffer:b_shared_gate offset:0 atIndex:2];
                    [e_sh setBytes:&p length:sizeof(p) atIndex:3];
                    [e_sh dispatchThreadgroups:MTLSizeMake((n + 255u) / 256u, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                encode_linear(e_sh, b_shared_gate, 0, lw.shared_down_proj, b_shared_out, 0, nil, 0, T, D, sh_inter, false);
                encode_linear(e_sh, b_mixed, 0, lw.shared_expert_gate, b_shared_glogit, 0, nil, 0, T, 1u, D, false);
            };

            id<MTLComputePipelineState> pso_moe_gu = lw.moe_is_q2 ? pso_moe_q2_gate_up : pso_moe_nvfp4_gate_up_2row;
            id<MTLComputePipelineState> pso_moe_dn = lw.moe_is_q2 ? pso_moe_q2_down : pso_moe_nvfp4_down_2row;
            const uint32_t moe_gu_tiles = lw.moe_is_q2 ? ((inter + 3u) / 4u) : ((inter + 7u) / 8u);
            const uint32_t moe_dn_tiles = lw.moe_is_q2 ? ((D + 3u) / 4u) : ((D + 7u) / 8u);
            bool shared_dispatched = false;
            if (lw.moe_cold) {
                // Flush router outputs to host, stage missing experts via LRU pool + pread(), then run MoE.
                [enc endEncoding];
                commit_and_wait(cb);
                if (prof) {
                    auto now = std::chrono::steady_clock::now();
                    prof_attn_hc_gpu_ms += std::chrono::duration<double, std::milli>(now - t_stage).count();
                    t_stage = now;
                }

                const int32_t* h_topk = static_cast<const int32_t*>(b_topk_ids.contents);
                const uint32_t tk_total = T * K;
                std::vector<uint8_t> seen(E, 0u);
                std::vector<int32_t> unique_experts;
                unique_experts.reserve(std::min<uint32_t>(tk_total, E));
                for (uint32_t i = 0u; i < tk_total; ++i) {
                    int32_t eid = h_topk[i];
                    if (eid >= 0 && static_cast<uint32_t>(eid) < E && !seen[static_cast<size_t>(eid)]) {
                        seen[static_cast<size_t>(eid)] = 1u;
                        unique_experts.push_back(eid);
                    }
                }

                auto load_misses = [&](const std::vector<std::pair<int, int>>& misses) {
                    auto tio0 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                    if (prof) prof_cold_misses += misses.size();
                    if (misses.size() == 1u) {
                        load_cold_expert_into_slot(lw, misses[0].first, misses[0].second);
                    } else if (misses.size() > 1u) {
                        const auto* miss_ptr = misses.data();
                        std::mutex err_mu;
                        std::exception_ptr io_err = nullptr;
                        std::mutex* err_mu_ptr = &err_mu;
                        std::exception_ptr* io_err_ptr = &io_err;
                        dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
                        dispatch_apply(misses.size(), q, ^(size_t mi) {
                            try {
                                load_cold_expert_into_slot(lw, miss_ptr[mi].first, miss_ptr[mi].second);
                            } catch (...) {
                                std::lock_guard<std::mutex> lk(*err_mu_ptr);
                                if (!*io_err_ptr) *io_err_ptr = std::current_exception();
                            }
                        });
                        if (io_err) std::rethrow_exception(io_err);
                    }
                    if (prof) {
                        prof_cold_pread_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tio0).count();
                    }
                };

                std::vector<int> wave_slots;
                std::vector<std::pair<int, int>> misses;
                std::vector<int32_t> e_to_slot(E, -1);
                int32_t* h_pool_ids = static_cast<int32_t*>(b_topk_pool_ids.contents);
                const size_t wave_cap = static_cast<size_t>(std::max(1, cold_pool_slots));

                if (unique_experts.size() <= wave_cap) {
                    cold_lru.prepare_batch(l, unique_experts.data(), static_cast<int>(unique_experts.size()), wave_slots, misses);
                    if (prof) {
                        auto now = std::chrono::steady_clock::now();
                        prof_cold_lru_ms += std::chrono::duration<double, std::milli>(now - t_stage).count();
                    }
                    if (!misses.empty()) {
                        // Overlap Shared Expert GPU compute with Cold-MoE NVMe pread()
                        id<MTLCommandBuffer> cb_sh = [queue commandBuffer];
                        id<MTLComputeCommandEncoder> enc_sh = [cb_sh computeCommandEncoder];
                        encode_shared_expert(enc_sh);
                        [enc_sh endEncoding];
                        [cb_sh commit];
                        shared_dispatched = true;
                    }
                    load_misses(misses);
                    if (prof) t_stage = std::chrono::steady_clock::now();
                    for (size_t i = 0; i < unique_experts.size(); ++i) {
                        e_to_slot[static_cast<size_t>(unique_experts[i])] = wave_slots[i];
                    }
                    for (uint32_t i = 0u; i < tk_total; ++i) {
                        int32_t eid = h_topk[i];
                        h_pool_ids[i] = (eid >= 0 && static_cast<uint32_t>(eid) < E) ? e_to_slot[static_cast<size_t>(eid)] : -1;
                    }

                    cb = [queue commandBuffer];
                    enc = [cb computeCommandEncoder];
                    Q4MoeNvfp4Params p{D, inter, K, static_cast<uint32_t>(cold_pool_slots)};
                    [enc setComputePipelineState:pso_moe_gu];
                    [enc setBuffer:b_mixed offset:0 atIndex:0];
                    [enc setBuffer:b_topk_pool_ids offset:0 atIndex:1];
                    [enc setBuffer:pool_w_gate offset:0 atIndex:2];
                    [enc setBuffer:pool_w_gate_sc offset:0 atIndex:3];
                    [enc setBuffer:pool_w_gate_gs offset:0 atIndex:4];
                    [enc setBuffer:pool_w_up offset:0 atIndex:5];
                    [enc setBuffer:pool_w_up_sc offset:0 atIndex:6];
                    [enc setBuffer:pool_w_up_gs offset:0 atIndex:7];
                    [enc setBuffer:b_moe_act offset:0 atIndex:8];
                    [enc setBytes:&p length:sizeof(p) atIndex:9];
                    [enc dispatchThreadgroups:MTLSizeMake(T * K, moe_gu_tiles, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    [enc setComputePipelineState:pso_moe_dn];
                    [enc setBuffer:b_moe_act offset:0 atIndex:0];
                    [enc setBuffer:b_topk_pool_ids offset:0 atIndex:1];
                    [enc setBuffer:b_topk_weights offset:0 atIndex:2];
                    [enc setBuffer:pool_w_down offset:0 atIndex:3];
                    [enc setBuffer:pool_w_down_sc offset:0 atIndex:4];
                    [enc setBuffer:pool_w_down_gs offset:0 atIndex:5];
                    [enc setBuffer:b_sub_out offset:0 atIndex:6];
                    [enc setBytes:&p length:sizeof(p) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(T, moe_dn_tiles, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    // Multi-wave fallback when pool capacity < unique experts in a prefill chunk
                    bool first_wave = true;
                    for (size_t w_off = 0; w_off < unique_experts.size(); w_off += wave_cap) {
                        size_t w_cnt = std::min(wave_cap, unique_experts.size() - w_off);
                        bool last_wave = (w_off + w_cnt >= unique_experts.size());
                        cold_lru.prepare_batch(l, unique_experts.data() + w_off, static_cast<int>(w_cnt), wave_slots, misses);
                        if (prof) {
                            auto now = std::chrono::steady_clock::now();
                            prof_cold_lru_ms += std::chrono::duration<double, std::milli>(now - t_stage).count();
                        }
                        load_misses(misses);
                        if (prof) t_stage = std::chrono::steady_clock::now();
                        std::fill(e_to_slot.begin(), e_to_slot.end(), -1);
                        for (size_t i = 0; i < w_cnt; ++i) {
                            e_to_slot[static_cast<size_t>(unique_experts[w_off + i])] = wave_slots[i];
                        }
                        for (uint32_t i = 0u; i < tk_total; ++i) {
                            int32_t eid = h_topk[i];
                            h_pool_ids[i] = (eid >= 0 && static_cast<uint32_t>(eid) < E) ? e_to_slot[static_cast<size_t>(eid)] : -1;
                        }

                        cb = [queue commandBuffer];
                        enc = [cb computeCommandEncoder];
                        Q4MoeNvfp4Params p{D, inter, K, static_cast<uint32_t>(cold_pool_slots)};
                        [enc setComputePipelineState:pso_moe_gu];
                        [enc setBuffer:b_mixed offset:0 atIndex:0];
                        [enc setBuffer:b_topk_pool_ids offset:0 atIndex:1];
                        [enc setBuffer:pool_w_gate offset:0 atIndex:2];
                        [enc setBuffer:pool_w_gate_sc offset:0 atIndex:3];
                        [enc setBuffer:pool_w_gate_gs offset:0 atIndex:4];
                        [enc setBuffer:pool_w_up offset:0 atIndex:5];
                        [enc setBuffer:pool_w_up_sc offset:0 atIndex:6];
                        [enc setBuffer:pool_w_up_gs offset:0 atIndex:7];
                        [enc setBuffer:b_moe_act offset:0 atIndex:8];
                        [enc setBytes:&p length:sizeof(p) atIndex:9];
                        [enc dispatchThreadgroups:MTLSizeMake(T * K, moe_gu_tiles, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                        id<MTLBuffer> wave_out = first_wave ? b_sub_out : b_sub_out_wave;
                        [enc setComputePipelineState:pso_moe_dn];
                        [enc setBuffer:b_moe_act offset:0 atIndex:0];
                        [enc setBuffer:b_topk_pool_ids offset:0 atIndex:1];
                        [enc setBuffer:b_topk_weights offset:0 atIndex:2];
                        [enc setBuffer:pool_w_down offset:0 atIndex:3];
                        [enc setBuffer:pool_w_down_sc offset:0 atIndex:4];
                        [enc setBuffer:pool_w_down_gs offset:0 atIndex:5];
                        [enc setBuffer:wave_out offset:0 atIndex:6];
                        [enc setBytes:&p length:sizeof(p) atIndex:7];
                        [enc dispatchThreadgroups:MTLSizeMake(T, moe_dn_tiles, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                        if (!first_wave) {
                            uint32_t n_out = T * D;
                            Q4ElemParams ep{n_out};
                            [enc setComputePipelineState:pso_bf16_add_inplace];
                            [enc setBuffer:b_sub_out offset:0 atIndex:0];
                            [enc setBuffer:b_sub_out_wave offset:0 atIndex:1];
                            [enc setBytes:&ep length:sizeof(ep) atIndex:2];
                            [enc dispatchThreadgroups:MTLSizeMake((n_out + 255u) / 256u, 1, 1)
                                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        }
                        first_wave = false;
                        if (!last_wave) {
                            [enc endEncoding];
                            commit_and_wait(cb);
                            if (prof) {
                                auto now = std::chrono::steady_clock::now();
                                prof_moe_shared_gpu_ms += std::chrono::duration<double, std::milli>(now - t_stage).count();
                                t_stage = now;
                            }
                        }
                    }
                }
            } else {
                Q4MoeNvfp4Params p{D, inter, K, E};
                [enc setComputePipelineState:pso_moe_gu];
                [enc setBuffer:b_mixed offset:0 atIndex:0];
                [enc setBuffer:b_topk_ids offset:0 atIndex:1];
                [enc setBuffer:lw.w_gate offset:0 atIndex:2];
                [enc setBuffer:lw.w_gate_sc offset:0 atIndex:3];
                [enc setBuffer:lw.w_gate_gs offset:0 atIndex:4];
                [enc setBuffer:lw.w_up offset:0 atIndex:5];
                [enc setBuffer:lw.w_up_sc offset:0 atIndex:6];
                [enc setBuffer:lw.w_up_gs offset:0 atIndex:7];
                [enc setBuffer:b_moe_act offset:0 atIndex:8];
                [enc setBytes:&p length:sizeof(p) atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake(T * K, moe_gu_tiles, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:pso_moe_dn];
                [enc setBuffer:b_moe_act offset:0 atIndex:0];
                [enc setBuffer:b_topk_ids offset:0 atIndex:1];
                [enc setBuffer:b_topk_weights offset:0 atIndex:2];
                [enc setBuffer:lw.w_down offset:0 atIndex:3];
                [enc setBuffer:lw.w_down_sc offset:0 atIndex:4];
                [enc setBuffer:lw.w_down_gs offset:0 atIndex:5];
                [enc setBuffer:b_sub_out offset:0 atIndex:6];
                [enc setBytes:&p length:sizeof(p) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(T, moe_dn_tiles, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }

            // Shared expert (skipped here if already dispatched in parallel with Cold-MoE pread)
            if (!shared_dispatched) {
                encode_shared_expert(enc);
            }
            {
                uint32_t n = T * D;
                Q4AddGatedSharedParams p{T, D};
                [enc setComputePipelineState:pso_add_gated_shared];
                [enc setBuffer:b_sub_out offset:0 atIndex:0];
                [enc setBuffer:b_shared_out offset:0 atIndex:1];
                [enc setBuffer:b_shared_glogit offset:0 atIndex:2];
                [enc setBytes:&p length:sizeof(p) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((n + 255u) / 256u, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            // 7. MLP HC inject
            encode_hc_inject(enc, cfg, T);
            if (prof && lw.moe_cold) {
                [enc endEncoding];
                commit_and_wait(cb);
                auto now = std::chrono::steady_clock::now();
                prof_moe_shared_gpu_ms += std::chrono::duration<double, std::milli>(now - t_stage).count();
                t_stage = now;
                cb = [queue commandBuffer];
                enc = [cb computeCommandEncoder];
            }
        }

        // Final HC mixer -> b_mixed [T, D]
        encode_hc_pre(enc, cfg, final_hc, T, false);
        if (prof) {
            [enc endEncoding];
            commit_and_wait(cb);
            auto now = std::chrono::steady_clock::now();
            if (!cold_moe_active) {
                prof_attn_hc_gpu_ms += std::chrono::duration<double, std::milli>(now - t_stage).count();
            } else {
                prof_lm_head_gpu_ms += std::chrono::duration<double, std::milli>(now - t_stage).count();
            }
            cb = [queue commandBuffer];
            enc = [cb computeCommandEncoder];
        }
    }

    void commit_and_wait(id<MTLCommandBuffer> cb) {
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted || cb.error != nil) {
            throw std::runtime_error(std::string("Metal command buffer failed: ") +
                                     (cb.error ? cb.error.localizedDescription.UTF8String : "unknown"));
        }
    }
};

Qwen4Model::Qwen4Model() : impl_(std::make_unique<Impl>()) {}
Qwen4Model::~Qwen4Model() = default;

void Qwen4Model::load(const std::string& model_dir, int max_seq, int max_chunk, int n_slots) {
    @autoreleasepool {
        auto t0 = std::chrono::steady_clock::now();
        cfg = Qwen4Config::load(model_dir + "/config.json");
        if (const char* qb = std::getenv("WARPGRID_Q4_QSA_BUDGET")) {
            int b = std::atoi(qb);
            if (b >= 256) cfg.indexer_budget = b;
        }
        max_seq_len = max_seq;
        max_slots = std::max(1, n_slots);
        max_batch_tokens = std::max(1, max_chunk);
        num_kv_blocks = max_slots * ((max_seq_len + kKvBlockSize - 1) / kKvBlockSize);
        num_snapshots = 0;
        if (draft_k > 0) {
            fprintf(stderr, "[warpgrid-qwen4-metal] Speculative drafting not yet wired on Metal; disabling draft_k=%d\n", draft_k);
            draft_k = 0;
        }

        impl_->init_metal();
        st.open(model_dir);
        impl_->st_ptr = &st;

        // Inspect CLI args and environment overrides for low-memory / FP8 dense / NVMe PLE / Cold-MoE
        bool cli_low_mem = low_mem;
        bool cli_fast_fp8 = fast_fp8;
        bool cli_hybrid = hybrid_moe;
        bool cli_no_hybrid = no_hybrid_moe;
        double cli_vram_budget = vram_budget_gb;
        {
            NSArray<NSString*>* args = [[NSProcessInfo processInfo] arguments];
            for (NSUInteger i = 1; i < args.count; ++i) {
                NSString* a = args[i];
                if ([a isEqualToString:@"--low-mem"]) cli_low_mem = true;
                else if ([a isEqualToString:@"--fast-fp8"]) cli_fast_fp8 = true;
                else if ([a isEqualToString:@"--hybrid-moe"]) cli_hybrid = true;
                else if ([a isEqualToString:@"--no-hybrid-moe"]) cli_no_hybrid = true;
                else if ([a isEqualToString:@"--vram-budget"] && i + 1 < args.count) {
                    cli_vram_budget = std::atof(args[++i].UTF8String);
                }
            }
        }
        if (const char* lm = std::getenv("WARPGRID_Q4_LOW_MEM")) {
            if (lm[0] == '1') cli_low_mem = true;
        }
        bool fp8_dense_env_set = false;
        bool fp8_dense_env_val = false;
        if (const char* f8 = std::getenv("WARPGRID_Q4_FP8_DENSE")) {
            if (f8[0] != '\0') {
                fp8_dense_env_set = true;
                fp8_dense_env_val = (std::atoi(f8) != 0);
            }
        }
        bool nvme_ple_env_set = false;
        bool nvme_ple_env_val = false;
        if (const char* np = std::getenv("WARPGRID_Q4_NVME_PLE")) {
            if (np[0] != '\0') {
                nvme_ple_env_set = true;
                nvme_ple_env_val = (std::atoi(np) != 0);
            }
        }
        bool nvme_embed_env_set = false;
        bool nvme_embed_env_val = false;
        if (const char* ne = std::getenv("WARPGRID_Q4_NVME_EMBED")) {
            if (ne[0] != '\0') {
                nvme_embed_env_set = true;
                nvme_embed_env_val = (std::atoi(ne) != 0);
            }
        }

        const int E = cfg.num_experts;
        const int D = cfg.hidden_size;
        const int inter = cfg.moe_intermediate_size;
        const bool checkpoint_moe_q2 =
            st.has("model.language_model.layers.0.mlp.experts.0.gate_proj.weight_q2");
        impl_->moe_is_q2 = checkpoint_moe_q2;
        const size_t gate_w_one = checkpoint_moe_q2 ? ((size_t)inter * (D / 4)) : ((size_t)inter * (D / 2));
        const size_t gate_sc_one = checkpoint_moe_q2 ? ((size_t)inter * (D / 32)) : ((size_t)inter * (D / 16));
        const size_t down_w_one = checkpoint_moe_q2 ? ((size_t)D * (inter / 4)) : ((size_t)D * (inter / 2));
        const size_t down_sc_one = checkpoint_moe_q2 ? ((size_t)D * (inter / 32)) : ((size_t)D * (inter / 16));
        impl_->gate_w_one = gate_w_one;
        impl_->gate_sc_one = gate_sc_one;
        impl_->down_w_one = down_w_one;
        impl_->down_sc_one = down_sc_one;

        auto is_fp8_quantizable_tensor = [](const std::string& name, const TensorMeta& m) -> bool {
            if (m.dtype != "BF16" || m.shape.size() != 2 || (m.shape[1] & 3) != 0) return false;
            if (name == "lm_head.weight") return true;
            auto ends_with = [&](const char* suf) {
                size_t slen = std::strlen(suf);
                return name.size() >= slen && name.compare(name.size() - slen, slen, suf) == 0;
            };
            return ends_with(".input_mix_weight_down.weight") ||
                   ends_with(".input_mix_weight_up.weight") ||
                   ends_with(".ple.key_proj.weight") ||
                   ends_with(".ple.value_proj.weight") ||
                   ends_with(".linear_attn.in_proj_qkv.weight") ||
                   ends_with(".linear_attn.in_proj_z.weight") ||
                   ends_with(".linear_attn.out_proj.weight") ||
                   ends_with(".self_attn.q_proj.weight") ||
                   ends_with(".self_attn.k_proj.weight") ||
                   ends_with(".self_attn.v_proj.weight") ||
                   ends_with(".self_attn.o_proj.weight") ||
                   ends_with(".self_attn.indexer.index_qk_proj.weight") ||
                   ends_with(".mlp.shared_expert.gate_proj.weight") ||
                   ends_with(".mlp.shared_expert.up_proj.weight") ||
                   ends_with(".mlp.shared_expert.down_proj.weight");
        };

        // Measure checkpoint breakdown for Metal memory planning
        constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
        size_t dense_bytes = 0;
        size_t fp8_quant_saved_bytes = 0;
        size_t embed_bytes = 0;
        size_t ple_table_bytes = 0;
        size_t moe_bytes = 0;
        for (const auto& kv : st.tensors()) {
            const std::string& name = kv.first;
            if (name.rfind("model.visual.", 0) == 0 || name.rfind("mtp.", 0) == 0) continue;
            if (name.find(".ple_embedding.ngram_embedding.shard_") != std::string::npos) {
                ple_table_bytes += kv.second.nbytes;
            } else if (name.find(".mlp.experts.") != std::string::npos) {
                moe_bytes += kv.second.nbytes;
            } else {
                dense_bytes += kv.second.nbytes;
                if (name == "model.language_model.embed_tokens.weight" && !cfg.tie_word_embeddings) {
                    embed_bytes += kv.second.nbytes;
                } else if (is_fp8_quantizable_tensor(name, kv.second)) {
                    size_t fp8_b = (kv.second.nbytes / 2u) + static_cast<size_t>(kv.second.shape[0]) * sizeof(float);
                    if (kv.second.nbytes > fp8_b) {
                        fp8_quant_saved_bytes += (kv.second.nbytes - fp8_b);
                    }
                }
            }
        }

        const bool embed_is_bf16 = st.has("model.language_model.embed_tokens.weight") &&
                                   st.info("model.language_model.embed_tokens.weight").dtype == "BF16";
        const bool can_offload_embed = embed_is_bf16 && !cfg.tie_word_embeddings;
        Qwen4MetalMemoryPlanInput pin;
        pin.phys_ram_gib = (double)[[NSProcessInfo processInfo] physicalMemory] / kGiB;
        pin.gpu_ws_gib = (double)impl_->dev.recommendedMaxWorkingSetSize / kGiB;
        pin.dense_gib = (dense_bytes > 0) ? ((double)dense_bytes / kGiB) : 5.30;
        pin.fp8_dense_saved_gib = (double)fp8_quant_saved_bytes / kGiB;
        pin.embed_gib = can_offload_embed ? ((double)embed_bytes / kGiB) : 0.0;
        pin.ple_table_gib = (double)ple_table_bytes / kGiB;
        pin.moe_gib = (double)moe_bytes / kGiB;
        pin.expert_bytes = gate_w_one * 2u + gate_sc_one * 2u + down_w_one + down_sc_one + 3u * sizeof(float);
        pin.num_layers = cfg.num_hidden_layers;
        pin.num_linear_layers = cfg.num_linear_layers();
        pin.num_full_layers = cfg.num_full_layers();
        pin.num_experts_per_layer = E;
        pin.num_kv_heads = cfg.num_key_value_heads;
        pin.head_dim = cfg.head_dim;
        pin.indexer_head_dim = cfg.indexer_head_dim;
        pin.indexer_compress_ratio = cfg.indexer_compress_ratio;
        pin.linear_num_value_heads = cfg.linear_num_value_heads;
        pin.linear_key_head_dim = cfg.linear_key_head_dim;
        pin.linear_value_head_dim = cfg.linear_value_head_dim;
        pin.requested_slots = max_slots;
        pin.requested_seq = max_seq_len;
        pin.requested_chunk = max_batch_tokens;
        pin.low_mem_flag = cli_low_mem;
        pin.fast_fp8_flag = cli_fast_fp8;
        pin.fp8_dense_env_set = fp8_dense_env_set;
        pin.fp8_dense_env_val = fp8_dense_env_val;
        pin.nvme_ple_env_set = nvme_ple_env_set;
        pin.nvme_ple_env_val = nvme_ple_env_val;
        pin.nvme_embed_env_set = nvme_embed_env_set;
        pin.nvme_embed_env_val = nvme_embed_env_val;
        pin.hybrid_flag = cli_hybrid;
        pin.no_hybrid_flag = cli_no_hybrid;
        pin.vram_budget_gb = cli_vram_budget;

        int orig_slots = max_slots;
        int orig_seq = max_seq_len;
        int orig_chunk = max_batch_tokens;
        Qwen4MetalMemoryPlan mem_plan = plan_qwen4_metal_memory(pin);
        if (mem_plan.budget_impossible) {
            char msg[256];
            std::snprintf(msg, sizeof(msg),
                "Requested --vram-budget %.2f GiB is smaller than minimum Qwen4 Metal requirement %.2f GiB",
                cli_vram_budget, mem_plan.min_required_gib);
            throw std::runtime_error(msg);
        }

        impl_->gpu_low_mem = mem_plan.gpu_low_mem;
        impl_->fp8_dense_active = mem_plan.fp8_dense;
        impl_->nvme_embed_active = mem_plan.nvme_embed && can_offload_embed;
        impl_->nvme_ple_active = mem_plan.nvme_ple;
        impl_->cold_moe_active = mem_plan.enable_cold_moe;
        impl_->cold_pool_slots = mem_plan.cold_pool_slots;
        if (impl_->cold_moe_active) {
            if (const char* env_nc = std::getenv("WARPGRID_Q4_COLD_MOE_NOCACHE")) {
                impl_->cold_moe_nocache = (std::atoi(env_nc) != 0);
            }
            if (const char* env_slots = std::getenv("WARPGRID_Q4_COLD_MOE_SLOTS")) {
                int s_ovr = std::atoi(env_slots);
                if (s_ovr >= 16) {
                    int max_e = std::max(16, mem_plan.num_cold_moe_layers * E);
                    impl_->cold_pool_slots = std::min(s_ovr, max_e);
                }
            }
        }

        max_slots = mem_plan.final_slots;
        max_seq_len = mem_plan.final_seq;
        max_batch_tokens = mem_plan.final_chunk;
        num_kv_blocks = max_slots * ((max_seq_len + kKvBlockSize - 1) / kKvBlockSize);

        fprintf(stderr, "[warpgrid-qwen4-metal] Loading %s on %s (RAM=%.1f GiB, ws=%.2f GiB, dense=%.2f GiB, moe=%.2f GiB [%s], layers=%d: %d linear + %d full, E=%d top-%d, hc=%d, max_seq=%d, slots=%d, low_mem=%d, fp8_dense=%d, nvme_embed=%d, nvme_ple=%d, cold_moe=%d)\n",
                model_dir.c_str(), impl_->dev.name.UTF8String,
                pin.phys_ram_gib, pin.gpu_ws_gib, pin.dense_gib, pin.moe_gib,
                checkpoint_moe_q2 ? "Q2_G32" : "NVFP4",
                cfg.num_hidden_layers, cfg.num_linear_layers(), cfg.num_full_layers(),
                cfg.num_experts, cfg.num_experts_per_tok, cfg.hc_count, max_seq_len, max_slots,
                impl_->gpu_low_mem ? 1 : 0, impl_->fp8_dense_active ? 1 : 0,
                impl_->nvme_embed_active ? 1 : 0, impl_->nvme_ple_active ? 1 : 0,
                impl_->cold_moe_active ? 1 : 0);
        if (impl_->cold_moe_active) {
            fprintf(stderr, "[warpgrid-qwen4-metal] Cold-MoE LRU pool: %d/%d layers streamed, pool=%d experts (%.2f GiB), wired budget=%.2f GiB\n",
                    mem_plan.num_cold_moe_layers, cfg.num_hidden_layers,
                    impl_->cold_pool_slots,
                    ((double)impl_->cold_pool_slots * (double)pin.expert_bytes) / kGiB,
                    mem_plan.wired_budget_gib);
        }
        if (max_slots != orig_slots || max_seq_len != orig_seq || max_batch_tokens != orig_chunk) {
            fprintf(stderr, "[warpgrid-qwen4-metal] Memory planner adjusted slots %d->%d, max_seq %d->%d, chunk %d->%d (est KV %.2f GiB <= %.2f GiB)\n",
                    orig_slots, max_slots, orig_seq, max_seq_len, orig_chunk, max_batch_tokens,
                    mem_plan.est_kv_gib, mem_plan.avail_kv_gib);
        }

        auto load_buf = [&](const std::string& name) -> id<MTLBuffer> {
            const auto& info = st.info(name);
            id<MTLBuffer> b = impl_->alloc_buf(info.nbytes);
            if (impl_->gpu_low_mem) {
                st.pread_nocache_slice(name, 0, b.contents, info.nbytes);
            } else {
                st.read_into(name, b.contents, info.nbytes);
            }
            return b;
        };

        // Reusable 64 MiB BF16 staging buffer for streaming GPU BF16->FP8 rowwise quantization
        const size_t kStageBytes = 64u * 1024u * 1024u;
        id<MTLBuffer> fp8_stage_bf16 = impl_->fp8_dense_active ? impl_->alloc_buf(kStageBytes) : nil;

        auto load_linear = [&](const std::string& name, bool allow_fp8 = true) -> MetalQ4Linear {
            MetalQ4Linear lin;
            const auto& info = st.info(name);
            if (info.dtype == "U8" && st.has(name + "_scale") && st.has(name + "_scale_2")) {
                lin.is_nvfp4 = true;
                lin.w = load_buf(name);
                lin.w_sc = load_buf(name + "_scale");
                st.read_into(name + "_scale_2", &lin.w_gs, sizeof(float));
                return lin;
            }
            if (!allow_fp8 || !impl_->fp8_dense_active || info.dtype != "BF16" || info.shape.size() != 2 || (info.shape[1] & 3) != 0) {
                lin.w = load_buf(name);
                return lin;
            }
            uint32_t N = static_cast<uint32_t>(info.shape[0]);
            uint32_t K = static_cast<uint32_t>(info.shape[1]);
            lin.w = impl_->alloc_buf(static_cast<size_t>(N) * static_cast<size_t>(K));
            lin.w_sc = impl_->alloc_buf(static_cast<size_t>(N) * sizeof(float));
            lin.is_fp8 = true;

            const size_t row_bf16_bytes = static_cast<size_t>(K) * sizeof(uint16_t);
            const uint32_t max_chunk_rows = std::max<uint32_t>(1u, static_cast<uint32_t>(kStageBytes / row_bf16_bytes));
            uint32_t row0 = 0u;
            while (row0 < N) {
                uint32_t rows = std::min<uint32_t>(max_chunk_rows, N - row0);
                size_t src_off = static_cast<size_t>(row0) * row_bf16_bytes;
                size_t chunk_bytes = static_cast<size_t>(rows) * row_bf16_bytes;
                if (impl_->gpu_low_mem) {
                    st.pread_nocache_slice(name, src_off, fp8_stage_bf16.contents, chunk_bytes);
                } else {
                    st.read_slice(name, src_off, fp8_stage_bf16.contents, chunk_bytes);
                }
                id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                QuantParams qp{rows, K};
                [enc setComputePipelineState:impl_->pso_quant_fp8];
                [enc setBuffer:fp8_stage_bf16 offset:0 atIndex:0];
                [enc setBuffer:lin.w offset:static_cast<size_t>(row0) * static_cast<size_t>(K) atIndex:1];
                [enc setBuffer:lin.w_sc offset:static_cast<size_t>(row0) * sizeof(float) atIndex:2];
                [enc setBytes:&qp length:sizeof(qp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];
                impl_->commit_and_wait(cb);
                row0 += rows;
            }
            return lin;
        };

        auto load_hc = [&](const std::string& prefix, bool with_inject) -> MetalQ4HCWeights {
            MetalQ4HCWeights hc;
            hc.hc_norm = load_buf(prefix + ".hc_norm.weight");
            hc.input_mix_weight_down = load_linear(prefix + ".input_mix_weight_down.weight");
            hc.input_mix_weight_up = load_linear(prefix + ".input_mix_weight_up.weight");
            if (with_inject) {
                hc.block_inject_weight = load_linear(prefix + ".block_inject_weight.weight", false);
            }
            return hc;
        };

        if (impl_->nvme_embed_active) {
            impl_->embed_slice = st.resolve("model.language_model.embed_tokens.weight");
            fprintf(stderr, "[warpgrid-qwen4-metal] NVMe pread() embed_tokens enabled (saved %.2f GiB)\n", pin.embed_gib);
        } else {
            impl_->embed_w = load_linear("model.language_model.embed_tokens.weight", false);
        }
        if (cfg.tie_word_embeddings) {
            impl_->lm_head_w = impl_->embed_w;
        } else {
            impl_->lm_head_w = load_linear("lm_head.weight");
        }
        impl_->final_hc = load_hc("model.language_model.hyper_connection_mixer", false);

        if (impl_->cold_moe_active && impl_->cold_pool_slots > 0) {
            const size_t S = static_cast<size_t>(impl_->cold_pool_slots);
            impl_->cold_lru.init(impl_->cold_pool_slots);
            impl_->pool_w_gate    = impl_->alloc_buf(S * gate_w_one);
            impl_->pool_w_gate_sc = impl_->alloc_buf(S * gate_sc_one);
            impl_->pool_w_gate_gs = impl_->alloc_buf(S * sizeof(float));
            impl_->pool_w_up      = impl_->alloc_buf(S * gate_w_one);
            impl_->pool_w_up_sc   = impl_->alloc_buf(S * gate_sc_one);
            impl_->pool_w_up_gs   = impl_->alloc_buf(S * sizeof(float));
            impl_->pool_w_down    = impl_->alloc_buf(S * down_w_one);
            impl_->pool_w_down_sc = impl_->alloc_buf(S * down_sc_one);
            impl_->pool_w_down_gs = impl_->alloc_buf(S * sizeof(float));
        }

        int lin_counter = 0;
        int full_counter = 0;
        impl_->layers.resize(cfg.num_hidden_layers);

        for (int l = 0; l < cfg.num_hidden_layers; ++l) {
            auto& lw = impl_->layers[l];
            std::string lp = "model.language_model.layers." + std::to_string(l);
            lw.is_linear = cfg.is_linear(l);
            if (lw.is_linear) lw.linear_idx = lin_counter++;
            else lw.full_idx = full_counter++;

            lw.attn_hc = load_hc(lp + ".attn_hyper_connection", true);
            lw.mlp_hc = load_hc(lp + ".mlp_hyper_connection", true);

            // PLE (layer 1 when ple_layer_ids = [2])
            int ple_idx = cfg.ple_index_for_layer(l);
            if (ple_idx >= 0) {
                lw.ple.present = true;
                lw.ple.ple_index = ple_idx;
                std::string pp = lp + ".ple";
                lw.ple.conv1d_w = load_buf(pp + ".conv1d.weight");
                lw.ple.key_proj = load_linear(pp + ".key_proj.weight");
                lw.ple.value_proj = load_linear(pp + ".value_proj.weight");
                lw.ple.norm_conv = load_buf(pp + ".norm_conv.weight");
                lw.ple.norm_key = load_buf(pp + ".norm_key.weight");
                lw.ple.norm_query = load_buf(pp + ".norm_query.weight");

                std::string ep = pp + ".ple_embedding";
                if (st.has(ep + ".ngram_embedding.weight_scale")) {
                    st.read_into(ep + ".ngram_embedding.weight_scale", &lw.ple.ngram_weight_scale, sizeof(float));
                }

                if (impl_->nvme_ple_active) {
                    lw.ple.nvme_mode = true;
                    auto load_i64_vec = [&](const std::string& name, size_t min_count) {
                        const auto& info = st.info(name);
                        size_t cnt = info.nbytes / sizeof(int64_t);
                        if (cnt < min_count || (info.nbytes % sizeof(int64_t)) != 0u) {
                            throw std::runtime_error("Invalid PLE metadata tensor: " + name);
                        }
                        std::vector<int64_t> v(cnt);
                        st.read_into(name, v.data(), info.nbytes);
                        return v;
                    };
                    lw.ple.h_multipliers = load_i64_vec(ep + ".layer_multipliers", 3u);
                    lw.ple.h_head_vocab_sizes = load_i64_vec(ep + ".ngram_heads_vocab_sizes", 16u);
                    lw.ple.h_head_offsets = load_i64_vec(ep + ".ngram_heads_offsets", 16u);
                    lw.ple.shard_slices.resize(cfg.split_ngram_parts);
                    for (int s = 0; s < cfg.split_ngram_parts; ++s) {
                        std::string sname = ep + ".ngram_embedding.shard_" + std::to_string(s) + ".weight";
                        const auto& m = st.info(sname);
                        if (s == 0) {
                            lw.ple.rows_per_shard = m.shape[0];
                        }
                        lw.ple.shard_slices[s] = st.resolve(sname);
                    }
                    lw.ple.staged_fp8 = impl_->alloc_buf(static_cast<size_t>(max_batch_tokens) * 16u * 128u);
                    fprintf(stderr, "[warpgrid-qwen4-metal] NVMe pread() PLE enabled: %d FP8 shards kept on disk (saved %.2f GiB, scale=%.6f, staging=%.1f KiB)\n",
                            cfg.split_ngram_parts, pin.ple_table_gib, lw.ple.ngram_weight_scale,
                            (double)(static_cast<size_t>(max_batch_tokens) * 2048u) / 1024.0);
                } else {
                    lw.ple.nvme_mode = false;
                    lw.ple.layer_multipliers = load_buf(ep + ".layer_multipliers");
                    lw.ple.head_vocab_sizes = load_buf(ep + ".ngram_heads_vocab_sizes");
                    lw.ple.head_offsets = load_buf(ep + ".ngram_heads_offsets");
                    fprintf(stderr, "[warpgrid-qwen4-metal] Loading %d FP8 PLE n-gram shards (scale=%.6f)...\n",
                            cfg.split_ngram_parts, lw.ple.ngram_weight_scale);
                    lw.ple.shard_bufs.resize(cfg.split_ngram_parts);
                    lw.ple.shard_resources.resize(cfg.split_ngram_parts);
                    lw.ple.shard_ptrs_buf = impl_->alloc_buf(sizeof(uint64_t) * cfg.split_ngram_parts);
                    uint64_t* ptr_tbl = (uint64_t*)lw.ple.shard_ptrs_buf.contents;
                    for (int s = 0; s < cfg.split_ngram_parts; ++s) {
                        std::string sname = ep + ".ngram_embedding.shard_" + std::to_string(s) + ".weight";
                        if (s == 0) {
                            const auto& m = st.info(sname);
                            lw.ple.rows_per_shard = m.shape[0];
                        }
                        id<MTLBuffer> sb = load_buf(sname);
                        lw.ple.shard_bufs[s] = sb;
                        lw.ple.shard_resources[s] = sb;
                        ptr_tbl[s] = sb.gpuAddress;
                    }
                }
            }

            if (lw.is_linear) {
                std::string ap = lp + ".linear_attn";
                lw.lin_A_log = load_buf(ap + ".A_log");
                lw.lin_dt_bias = load_buf(ap + ".dt_bias");
                lw.lin_conv1d_w = load_buf(ap + ".conv1d.weight");
                lw.lin_in_proj_qkv = load_linear(ap + ".in_proj_qkv.weight");
                lw.lin_in_proj_z = load_linear(ap + ".in_proj_z.weight");
                lw.lin_in_proj_a = load_linear(ap + ".in_proj_a.weight", false);
                lw.lin_in_proj_b = load_linear(ap + ".in_proj_b.weight", false);
                lw.lin_norm_w = load_buf(ap + ".norm.weight");
                lw.lin_out_proj = load_linear(ap + ".out_proj.weight");
            } else {
                std::string ap = lp + ".self_attn";
                lw.attn_q_proj = load_linear(ap + ".q_proj.weight");
                lw.attn_k_proj = load_linear(ap + ".k_proj.weight");
                lw.attn_v_proj = load_linear(ap + ".v_proj.weight");
                lw.attn_o_proj = load_linear(ap + ".o_proj.weight");
                lw.attn_q_norm = load_buf(ap + ".q_norm.weight");
                lw.attn_k_norm = load_buf(ap + ".k_norm.weight");
                lw.idx_qk_proj = load_linear(ap + ".indexer.index_qk_proj.weight");
                lw.idx_q_norm = load_buf(ap + ".indexer.q_layernorm.weight");
                lw.idx_k_norm = load_buf(ap + ".indexer.k_layernorm.weight");
            }

            // MoE router + shared expert
            std::string mp = lp + ".mlp";
            lw.moe_gate = load_linear(mp + ".gate.weight", false);
            lw.shared_gate_proj = load_linear(mp + ".shared_expert.gate_proj.weight");
            lw.shared_up_proj = load_linear(mp + ".shared_expert.up_proj.weight");
            lw.shared_down_proj = load_linear(mp + ".shared_expert.down_proj.weight");
            lw.shared_expert_gate = load_linear(mp + ".shared_expert_gate.weight", false);

            lw.moe_is_q2 = st.has(mp + ".experts.0.gate_proj.weight_q2");
            if (impl_->cold_moe_active && l >= mem_plan.num_resident_moe_layers) {
                lw.moe_cold = true;
                lw.cold_experts.resize(E);
                const std::string exp_base = mp + ".experts.";
                const char* w_suf  = lw.moe_is_q2 ? ".weight_q2"         : ".weight";
                const char* sc_suf = lw.moe_is_q2 ? ".weight_q2_scale"   : ".weight_scale";
                const char* gs_suf = lw.moe_is_q2 ? ".weight_q2_scale_2" : ".weight_scale_2";
                for (int e = 0; e < E; ++e) {
                    const std::string ep = exp_base + std::to_string(e);
                    auto& es = lw.cold_experts[static_cast<size_t>(e)];
                    es.w_gate    = st.resolve(ep + ".gate_proj" + w_suf);
                    es.w_gate_sc = st.resolve(ep + ".gate_proj" + sc_suf);
                    es.w_gate_gs = st.resolve(ep + ".gate_proj" + gs_suf);
                    es.w_up      = st.resolve(ep + ".up_proj" + w_suf);
                    es.w_up_sc   = st.resolve(ep + ".up_proj" + sc_suf);
                    es.w_up_gs   = st.resolve(ep + ".up_proj" + gs_suf);
                    es.w_down    = st.resolve(ep + ".down_proj" + w_suf);
                    es.w_down_sc = st.resolve(ep + ".down_proj" + sc_suf);
                    es.w_down_gs = st.resolve(ep + ".down_proj" + gs_suf);
                }
            } else {
                lw.moe_cold = false;
                const size_t l_gate_w = lw.moe_is_q2 ? ((size_t)inter * (D / 4)) : ((size_t)inter * (D / 2));
                const size_t l_gate_sc = lw.moe_is_q2 ? ((size_t)inter * (D / 32)) : ((size_t)inter * (D / 16));
                const size_t l_down_w = lw.moe_is_q2 ? ((size_t)D * (inter / 4)) : ((size_t)D * (inter / 2));
                const size_t l_down_sc = lw.moe_is_q2 ? ((size_t)D * (inter / 32)) : ((size_t)D * (inter / 16));
                const char* w_suf  = lw.moe_is_q2 ? ".weight_q2"         : ".weight";
                const char* sc_suf = lw.moe_is_q2 ? ".weight_q2_scale"   : ".weight_scale";
                const char* gs_suf = lw.moe_is_q2 ? ".weight_q2_scale_2" : ".weight_scale_2";

                // Pack all E routed experts contiguously into shared MTLBuffers
                lw.w_gate    = impl_->alloc_buf((size_t)E * l_gate_w);
                lw.w_gate_sc = impl_->alloc_buf((size_t)E * l_gate_sc);
                lw.w_gate_gs = impl_->alloc_buf((size_t)E * sizeof(float));
                lw.w_up      = impl_->alloc_buf((size_t)E * l_gate_w);
                lw.w_up_sc   = impl_->alloc_buf((size_t)E * l_gate_sc);
                lw.w_up_gs   = impl_->alloc_buf((size_t)E * sizeof(float));
                lw.w_down    = impl_->alloc_buf((size_t)E * l_down_w);
                lw.w_down_sc = impl_->alloc_buf((size_t)E * l_down_sc);
                lw.w_down_gs = impl_->alloc_buf((size_t)E * sizeof(float));

                uint8_t* p_wg = (uint8_t*)lw.w_gate.contents;
                uint8_t* p_wg_sc = (uint8_t*)lw.w_gate_sc.contents;
                float*   p_wg_gs = (float*)lw.w_gate_gs.contents;
                uint8_t* p_wu = (uint8_t*)lw.w_up.contents;
                uint8_t* p_wu_sc = (uint8_t*)lw.w_up_sc.contents;
                float*   p_wu_gs = (float*)lw.w_up_gs.contents;
                uint8_t* p_wd = (uint8_t*)lw.w_down.contents;
                uint8_t* p_wd_sc = (uint8_t*)lw.w_down_sc.contents;
                float*   p_wd_gs = (float*)lw.w_down_gs.contents;

                for (int e = 0; e < E; ++e) {
                    std::string ep = mp + ".experts." + std::to_string(e);
                    st.read_into(ep + ".gate_proj" + w_suf,  p_wg    + (size_t)e * l_gate_w,  l_gate_w);
                    st.read_into(ep + ".gate_proj" + sc_suf, p_wg_sc + (size_t)e * l_gate_sc, l_gate_sc);
                    st.read_into(ep + ".gate_proj" + gs_suf, &p_wg_gs[e], sizeof(float));

                    st.read_into(ep + ".up_proj" + w_suf,    p_wu    + (size_t)e * l_gate_w,  l_gate_w);
                    st.read_into(ep + ".up_proj" + sc_suf,   p_wu_sc + (size_t)e * l_gate_sc, l_gate_sc);
                    st.read_into(ep + ".up_proj" + gs_suf,   &p_wu_gs[e], sizeof(float));

                    st.read_into(ep + ".down_proj" + w_suf,  p_wd    + (size_t)e * l_down_w,  l_down_w);
                    st.read_into(ep + ".down_proj" + sc_suf, p_wd_sc + (size_t)e * l_down_sc, l_down_sc);
                    st.read_into(ep + ".down_proj" + gs_suf, &p_wd_gs[e], sizeof(float));
                }
            }
        }

        fp8_stage_bf16 = nil;
        if (impl_->gpu_low_mem) {
            st.advise_dontneed();
        }

        // Allocate per-slot state
        int n_lin = cfg.num_linear_layers();
        int n_full = cfg.num_full_layers();
        int lin_conv_dim = cfg.linear_num_key_heads * cfg.linear_key_head_dim * 2 +
                           cfg.linear_num_value_heads * cfg.linear_value_head_dim;
        int hc_D = cfg.hc_count * D;
        int ple_conv_state_len = (cfg.ple_conv_kernel_size - 1) * cfg.ngram_size;
        impl_->max_groups = max_seq_len / cfg.indexer_compress_ratio + 2;

        impl_->slots.resize(max_slots);
        for (int s = 0; s < max_slots; ++s) {
            auto& sl = impl_->slots[s];
            sl.lin_conv_state.resize(n_lin);
            sl.lin_ssm_state.resize(n_lin);
            for (int i = 0; i < n_lin; ++i) {
                sl.lin_conv_state[i] = impl_->alloc_buf(sizeof(uint16_t) * (cfg.linear_conv_kernel_dim - 1) * lin_conv_dim);
                sl.lin_ssm_state[i] = impl_->alloc_buf(sizeof(float) * cfg.linear_num_value_heads *
                                                       cfg.linear_key_head_dim * cfg.linear_value_head_dim);
            }
            sl.k_cache.resize(n_full);
            sl.v_cache.resize(n_full);
            sl.idx_k_tail.resize(n_full);
            sl.idx_comp_k.resize(n_full);
            for (int i = 0; i < n_full; ++i) {
                size_t kv_bytes = sizeof(uint16_t) * (size_t)max_seq_len * cfg.num_key_value_heads * cfg.head_dim;
                sl.k_cache[i] = impl_->alloc_buf(kv_bytes);
                sl.v_cache[i] = impl_->alloc_buf(kv_bytes);
                sl.idx_k_tail[i] = impl_->alloc_buf(sizeof(uint16_t) * cfg.indexer_compress_ratio * cfg.indexer_head_dim);
                sl.idx_comp_k[i] = impl_->alloc_buf(sizeof(uint16_t) * (size_t)impl_->max_groups * cfg.indexer_head_dim);
            }
            sl.ple_tok_hist = impl_->alloc_buf(sizeof(int64_t) * std::max(2, cfg.ngram_size - 1));
            sl.ple_conv_state = impl_->alloc_buf(sizeof(uint16_t) * ple_conv_state_len * hc_D);
            reset_cache(s);
        }

        // Allocate scratch buffers
        size_t T = (size_t)max_batch_tokens;
        int q_dim = cfg.num_attention_heads * cfg.head_dim;
        int kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        int idx_qk_dim = (cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim;
        int idx_q_dim = cfg.indexer_n_heads * cfg.indexer_head_dim;
        int grp_budget = std::min(impl_->max_groups, cfg.indexer_budget / cfg.indexer_compress_ratio);
        int val_dim = cfg.linear_num_value_heads * cfg.linear_value_head_dim;

        impl_->b_dummy         = impl_->alloc_buf(64);
        impl_->b_tokens        = impl_->alloc_buf(sizeof(int32_t) * T);
        impl_->b_argmax        = impl_->alloc_buf(sizeof(int32_t));
        impl_->b_argmax_vals   = impl_->alloc_buf(sizeof(float) * 256);
        impl_->b_argmax_idxs   = impl_->alloc_buf(sizeof(int32_t) * 256);
        impl_->b_embed         = impl_->alloc_buf(sizeof(uint16_t) * T * D);
        impl_->b_hyper         = impl_->alloc_buf(sizeof(uint16_t) * T * hc_D);
        impl_->b_hyper_norm    = impl_->alloc_buf(sizeof(uint16_t) * T * hc_D);
        impl_->b_hc_down       = impl_->alloc_buf(sizeof(uint16_t) * T * cfg.hc_lowrank);
        impl_->b_hc_up         = impl_->alloc_buf(sizeof(uint16_t) * T * hc_D);
        impl_->b_hc_inj        = impl_->alloc_buf(sizeof(uint16_t) * T * cfg.hc_count);
        impl_->b_mixed         = impl_->alloc_buf(sizeof(uint16_t) * T * D);
        impl_->b_sub_out       = impl_->alloc_buf(sizeof(uint16_t) * T * D);

        impl_->b_ple_emb       = impl_->alloc_buf(sizeof(uint16_t) * T * cfg.ple_embed_dim);
        impl_->b_ple_key       = impl_->alloc_buf(sizeof(uint16_t) * T * hc_D);
        impl_->b_ple_val       = impl_->alloc_buf(sizeof(uint16_t) * T * D);
        impl_->b_ple_qnorm     = impl_->alloc_buf(sizeof(uint16_t) * T * hc_D);
        impl_->b_ple_gv        = impl_->alloc_buf(sizeof(uint16_t) * T * hc_D);
        impl_->b_ple_gv_norm   = impl_->alloc_buf(sizeof(uint16_t) * T * hc_D);

        impl_->b_lin_qkv       = impl_->alloc_buf(sizeof(uint16_t) * T * lin_conv_dim);
        impl_->b_lin_qkv_conv  = impl_->alloc_buf(sizeof(uint16_t) * T * lin_conv_dim);
        impl_->b_lin_z         = impl_->alloc_buf(sizeof(uint16_t) * T * val_dim);
        impl_->b_lin_a         = impl_->alloc_buf(sizeof(uint16_t) * T * cfg.linear_num_value_heads);
        impl_->b_lin_b         = impl_->alloc_buf(sizeof(uint16_t) * T * cfg.linear_num_value_heads);
        impl_->b_lin_out       = impl_->alloc_buf(sizeof(uint16_t) * T * val_dim);

        impl_->b_attn_qproj    = impl_->alloc_buf(sizeof(uint16_t) * T * q_dim * 2);
        impl_->b_attn_q        = impl_->alloc_buf(sizeof(uint16_t) * T * q_dim);
        impl_->b_attn_gate     = impl_->alloc_buf(sizeof(uint16_t) * T * q_dim);
        impl_->b_attn_k        = impl_->alloc_buf(sizeof(uint16_t) * T * kv_dim);
        impl_->b_attn_v        = impl_->alloc_buf(sizeof(uint16_t) * T * kv_dim);
        impl_->b_attn_out      = impl_->alloc_buf(sizeof(uint16_t) * T * q_dim);
        impl_->b_idx_qk        = impl_->alloc_buf(sizeof(uint16_t) * T * idx_qk_dim);
        impl_->b_idx_q         = impl_->alloc_buf(sizeof(uint16_t) * T * idx_q_dim);
        impl_->b_qsa_scores    = impl_->alloc_buf(sizeof(float) * T * impl_->max_groups);
        impl_->b_qsa_sel       = impl_->alloc_buf(sizeof(int32_t) * T * grp_budget);

        impl_->b_router_logits = impl_->alloc_buf(sizeof(uint16_t) * T * E);
        impl_->b_topk_ids      = impl_->alloc_buf(sizeof(int32_t) * T * cfg.num_experts_per_tok);
        impl_->b_topk_weights  = impl_->alloc_buf(sizeof(float) * T * cfg.num_experts_per_tok);
        if (impl_->cold_moe_active) {
            impl_->b_topk_pool_ids = impl_->alloc_buf(sizeof(int32_t) * T * cfg.num_experts_per_tok);
            if (impl_->cold_pool_slots < E) {
                impl_->b_sub_out_wave = impl_->alloc_buf(sizeof(uint16_t) * T * D);
            }
        }
        impl_->b_moe_act       = impl_->alloc_buf(sizeof(uint16_t) * T * cfg.num_experts_per_tok * inter);
        impl_->b_shared_gate   = impl_->alloc_buf(sizeof(uint16_t) * T * cfg.shared_expert_intermediate_size);
        impl_->b_shared_up     = impl_->alloc_buf(sizeof(uint16_t) * T * cfg.shared_expert_intermediate_size);
        impl_->b_shared_out    = impl_->alloc_buf(sizeof(uint16_t) * T * D);
        impl_->b_shared_glogit = impl_->alloc_buf(sizeof(uint16_t) * T);

        impl_->b_logits        = impl_->alloc_buf(sizeof(uint16_t) * (size_t)cfg.vocab_size);
        impl_->b_logits_f32    = impl_->alloc_buf(sizeof(float) * (size_t)cfg.vocab_size);

        double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        fprintf(stderr, "[warpgrid-qwen4-metal] Loaded in %.2f s\n", load_s);
    }
}

void Qwen4Model::reset_cache(int slot_id) {
    if (slot_id < 0 || slot_id >= (int)impl_->slots.size()) return;
    auto& sl = impl_->slots[slot_id];
    for (auto& b : sl.lin_conv_state) memset(b.contents, 0, b.length);
    for (auto& b : sl.lin_ssm_state)  memset(b.contents, 0, b.length);
    for (auto& b : sl.idx_k_tail)     memset(b.contents, 0, b.length);
    int64_t* hist = (int64_t*)sl.ple_tok_hist.contents;
    hist[0] = (int64_t)cfg.eos_token_id;
    hist[1] = (int64_t)cfg.eos_token_id;
    memset(sl.ple_conv_state.contents, 0, sl.ple_conv_state.length);
}

int32_t Qwen4Model::forward_and_greedy(const int32_t* h_tokens, int T, int start_pos, int slot_id) {
    if (T <= 0) throw std::runtime_error("forward_and_greedy: T must be > 0");
    if (slot_id < 0 || slot_id >= max_slots) throw std::runtime_error("forward_and_greedy: invalid slot_id");
    if (start_pos < 0 || start_pos + T > max_seq_len) throw std::runtime_error("forward_and_greedy: sequence exceeds max_seq_len");

    @autoreleasepool {
        impl_->profile_enabled = profile_stages;
        int off = 0;
        while (off < T) {
            int n = std::min(max_batch_tokens, T - off);
            bool is_last = (off + n == T);
            memcpy(impl_->b_tokens.contents, h_tokens + off, sizeof(int32_t) * (size_t)n);
            impl_->stage_embed_nvme(cfg, h_tokens + off, (uint32_t)n);
            impl_->stage_ple_nvme(cfg, h_tokens + off, (uint32_t)n, slot_id);

            id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            impl_->encode_forward_hidden(cb, enc, cfg, (uint32_t)n, (uint32_t)(start_pos + off), slot_id);

            auto t_lm0 = profile_stages ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            if (is_last) {
                size_t last_off = (size_t)(n - 1) * (size_t)cfg.hidden_size * sizeof(uint16_t);
                impl_->encode_linear(enc, impl_->b_mixed, last_off, impl_->lm_head_w,
                                     impl_->b_logits, 0, nil, 0,
                                     1u, (uint32_t)cfg.vocab_size, (uint32_t)cfg.hidden_size, false);
                Q4ArgmaxParams ap{(uint32_t)cfg.vocab_size, 256u};
                [enc setComputePipelineState:impl_->pso_argmax_stage1];
                [enc setBuffer:impl_->b_logits offset:0 atIndex:0];
                [enc setBuffer:impl_->b_argmax_vals offset:0 atIndex:1];
                [enc setBuffer:impl_->b_argmax_idxs offset:0 atIndex:2];
                [enc setBytes:&ap length:sizeof(ap) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc setComputePipelineState:impl_->pso_argmax_stage2];
                [enc setBuffer:impl_->b_argmax_vals offset:0 atIndex:0];
                [enc setBuffer:impl_->b_argmax_idxs offset:0 atIndex:1];
                [enc setBuffer:impl_->b_argmax offset:0 atIndex:2];
                [enc setBytes:&ap length:sizeof(ap) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            [enc endEncoding];
            impl_->commit_and_wait(cb);
            if (profile_stages && is_last) {
                impl_->prof_lm_head_gpu_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_lm0).count();
            }
            off += n;
        }
        return ((const int32_t*)impl_->b_argmax.contents)[0];
    }
}

void Qwen4Model::forward_logits(const int32_t* h_tokens, int T, int start_pos, std::vector<float>& h_logits, int slot_id) {
    if (T <= 0) throw std::runtime_error("forward_logits: T must be > 0");
    if (slot_id < 0 || slot_id >= max_slots) throw std::runtime_error("forward_logits: invalid slot_id");
    if (start_pos < 0 || start_pos + T > max_seq_len) throw std::runtime_error("forward_logits: sequence exceeds max_seq_len");

    @autoreleasepool {
        impl_->profile_enabled = profile_stages;
        int off = 0;
        while (off < T) {
            int n = std::min(max_batch_tokens, T - off);
            bool is_last = (off + n == T);
            memcpy(impl_->b_tokens.contents, h_tokens + off, sizeof(int32_t) * (size_t)n);
            impl_->stage_embed_nvme(cfg, h_tokens + off, (uint32_t)n);
            impl_->stage_ple_nvme(cfg, h_tokens + off, (uint32_t)n, slot_id);

            id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            impl_->encode_forward_hidden(cb, enc, cfg, (uint32_t)n, (uint32_t)(start_pos + off), slot_id);

            auto t_lm0 = profile_stages ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            if (is_last) {
                size_t last_off = (size_t)(n - 1) * (size_t)cfg.hidden_size * sizeof(uint16_t);
                impl_->encode_linear(enc, impl_->b_mixed, last_off, impl_->lm_head_w,
                                     nil, 0, impl_->b_logits_f32, 0,
                                     1u, (uint32_t)cfg.vocab_size, (uint32_t)cfg.hidden_size, true);
            }
            [enc endEncoding];
            impl_->commit_and_wait(cb);
            if (profile_stages && is_last) {
                impl_->prof_lm_head_gpu_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_lm0).count();
            }
            off += n;
        }
        h_logits.resize(cfg.vocab_size);
        memcpy(h_logits.data(), impl_->b_logits_f32.contents, sizeof(float) * (size_t)cfg.vocab_size);
    }
}

void Qwen4Model::forward_batch_decode_greedy(const int32_t* h_tokens, const int32_t* h_slots,
                                             const int32_t* h_positions, int B, int32_t* h_out_tokens) {
    for (int b = 0; b < B; ++b) {
        h_out_tokens[b] = forward_and_greedy(&h_tokens[b], 1, h_positions[b], h_slots[b]);
    }
}

void Qwen4Model::forward_batch_decode_logits(const int32_t* h_tokens, const int32_t* h_slots,
                                             const int32_t* h_positions, int B, std::vector<float>& h_logits_flat) {
    h_logits_flat.resize((size_t)B * (size_t)cfg.vocab_size);
    std::vector<float> tmp;
    for (int b = 0; b < B; ++b) {
        forward_logits(&h_tokens[b], 1, h_positions[b], tmp, h_slots[b]);
        memcpy(h_logits_flat.data() + (size_t)b * (size_t)cfg.vocab_size,
               tmp.data(), sizeof(float) * (size_t)cfg.vocab_size);
    }
}

bool Qwen4Model::nvme_ple_enabled() const { return impl_->nvme_ple_active; }
bool Qwen4Model::cold_moe_enabled() const { return impl_->cold_moe_active; }
int  Qwen4Model::cold_moe_pool_slots() const { return impl_->cold_pool_slots; }

void Qwen4Model::reset_profile() {
    impl_->ple_nvme_reads = 0;
    impl_->prof_steps = 0;
    impl_->prof_tokens = 0;
    impl_->prof_cold_misses = 0;
    impl_->prof_ple_nvme_ms = 0.0;
    impl_->prof_attn_hc_gpu_ms = 0.0;
    impl_->prof_cold_lru_ms = 0.0;
    impl_->prof_cold_pread_ms = 0.0;
    impl_->prof_moe_shared_gpu_ms = 0.0;
    impl_->prof_lm_head_gpu_ms = 0.0;
}

void Qwen4Model::print_profile() {
    if (impl_->nvme_ple_active) {
        fprintf(stderr, "[warpgrid-qwen4-metal] NVMe PLE reads: %llu rows (%.2f MiB)\n",
                (unsigned long long)impl_->ple_nvme_reads,
                (double)(impl_->ple_nvme_reads * 128ull) / (1024.0 * 1024.0));
    }
    if (impl_->cold_moe_active) {
        uint64_t h = impl_->cold_lru.hits();
        uint64_t m = impl_->cold_lru.misses();
        uint64_t tot = h + m;
        double rate = (tot > 0) ? (100.0 * (double)h / (double)tot) : 0.0;
        fprintf(stderr, "[warpgrid-qwen4-metal] Cold-MoE LRU: cap=%d, hits=%llu, misses=%llu (hit_rate=%.1f%%), evictions=%llu\n",
                impl_->cold_pool_slots, (unsigned long long)h, (unsigned long long)m,
                rate, (unsigned long long)impl_->cold_lru.evictions());
    }
    if (impl_->prof_steps > 0) {
        double s = (double)impl_->prof_steps;
        double tot_ms = impl_->prof_ple_nvme_ms + impl_->prof_attn_hc_gpu_ms +
                        impl_->prof_cold_lru_ms + impl_->prof_cold_pread_ms +
                        impl_->prof_moe_shared_gpu_ms + impl_->prof_lm_head_gpu_ms;
        fprintf(stderr, "[warpgrid-qwen4-metal] Stage profile (%llu steps, %llu tok, %.2f ms/step, misses=%llu):\n"
                        "  ple_nvme   : %6.2f ms/step (%4.1f%%)\n"
                        "  attn+hc+rtr: %6.2f ms/step (%4.1f%%)\n"
                        "  cold_lru   : %6.2f ms/step (%4.1f%%)\n"
                        "  cold_pread : %6.2f ms/step (%4.1f%%)\n"
                        "  moe+shared : %6.2f ms/step (%4.1f%%)\n"
                        "  lm_head    : %6.2f ms/step (%4.1f%%)\n",
                (unsigned long long)impl_->prof_steps, (unsigned long long)impl_->prof_tokens,
                tot_ms / s, (unsigned long long)impl_->prof_cold_misses,
                impl_->prof_ple_nvme_ms / s, 100.0 * impl_->prof_ple_nvme_ms / std::max(1e-6, tot_ms),
                impl_->prof_attn_hc_gpu_ms / s, 100.0 * impl_->prof_attn_hc_gpu_ms / std::max(1e-6, tot_ms),
                impl_->prof_cold_lru_ms / s, 100.0 * impl_->prof_cold_lru_ms / std::max(1e-6, tot_ms),
                impl_->prof_cold_pread_ms / s, 100.0 * impl_->prof_cold_pread_ms / std::max(1e-6, tot_ms),
                impl_->prof_moe_shared_gpu_ms / s, 100.0 * impl_->prof_moe_shared_gpu_ms / std::max(1e-6, tot_ms),
                impl_->prof_lm_head_gpu_ms / s, 100.0 * impl_->prof_lm_head_gpu_ms / std::max(1e-6, tot_ms));
    }
}

} // namespace ink
