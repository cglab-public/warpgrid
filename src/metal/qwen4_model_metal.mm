#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dispatch/dispatch.h>
#include "qwen4_model_metal.hpp"
#ifdef WARPGRID_METAL_PRECOMPILED
#include "kernels_metallib_embed.hpp"
#else
#include "kernels_source_embed.hpp"
#endif
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace ink {

namespace {

struct GemvParams { uint32_t M; uint32_t N; uint32_t K; uint32_t out_fp32; };
struct Q4EmbedParams { uint32_t T; uint32_t D; };
struct Q4ElemParams { uint32_t n; };
struct Q4RmsNormParams { uint32_t total_dim; uint32_t group_size; float eps; };
struct Q4RmsNormGatedParams { uint32_t head_dim; float eps; uint32_t use_sigmoid; };
struct Q4HcSiluScaleParams { uint32_t n; float inv_hc; };
struct Q4HcParams { uint32_t T; uint32_t hc_count; uint32_t D; };
struct Q4PleLookupParams { uint32_t T; int32_t eos_token_id; int64_t rows_per_shard; float weight_scale; };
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
struct Q4ArgmaxParams { uint32_t V; uint32_t num_blocks; };

struct MetalQ4HCWeights {
    id<MTLBuffer> hc_norm = nil;
    id<MTLBuffer> input_mix_weight_down = nil;
    id<MTLBuffer> input_mix_weight_up = nil;
    id<MTLBuffer> block_inject_weight = nil;
};

struct MetalQ4PLEWeights {
    bool present = false;
    int ple_index = 0;
    id<MTLBuffer> conv1d_w = nil;
    id<MTLBuffer> key_proj = nil;
    id<MTLBuffer> value_proj = nil;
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
    id<MTLBuffer> lin_in_proj_qkv = nil;
    id<MTLBuffer> lin_in_proj_z = nil;
    id<MTLBuffer> lin_in_proj_a = nil;
    id<MTLBuffer> lin_in_proj_b = nil;
    id<MTLBuffer> lin_norm_w = nil;
    id<MTLBuffer> lin_out_proj = nil;

    // Full attention + QSA indexer
    id<MTLBuffer> attn_q_proj = nil;
    id<MTLBuffer> attn_k_proj = nil;
    id<MTLBuffer> attn_v_proj = nil;
    id<MTLBuffer> attn_o_proj = nil;
    id<MTLBuffer> attn_q_norm = nil;
    id<MTLBuffer> attn_k_norm = nil;
    id<MTLBuffer> idx_qk_proj = nil;
    id<MTLBuffer> idx_q_norm = nil;
    id<MTLBuffer> idx_k_norm = nil;

    // MoE router + shared expert
    id<MTLBuffer> moe_gate = nil;
    id<MTLBuffer> shared_gate_proj = nil;
    id<MTLBuffer> shared_up_proj = nil;
    id<MTLBuffer> shared_down_proj = nil;
    id<MTLBuffer> shared_expert_gate = nil;

    // MoE NVFP4 routed experts (packed [E, ...])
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

    // Reused BF16 GEMV/GEMM pipelines from kernels.metal
    id<MTLComputePipelineState> pso_bf16_gemv = nil;
    id<MTLComputePipelineState> pso_bf16_gemv_1sg = nil;
    id<MTLComputePipelineState> pso_bf16_small_gemm = nil;
    id<MTLComputePipelineState> pso_bf16_gemm_tiled = nil;
    id<MTLComputePipelineState> pso_bf16_gemm_tiled64 = nil;
    id<MTLComputePipelineState> pso_bf16_gemm_tiled128x64 = nil;

    // Qwen4-specific pipelines from qwen4_kernels.metal
    id<MTLComputePipelineState> pso_embed = nil;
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
    id<MTLComputePipelineState> pso_swiglu = nil;
    id<MTLComputePipelineState> pso_add_gated_shared = nil;
    id<MTLComputePipelineState> pso_argmax_stage1 = nil;
    id<MTLComputePipelineState> pso_argmax_stage2 = nil;

    // Weights
    id<MTLBuffer> embed_w = nil;
    id<MTLBuffer> lm_head_w = nil;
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

        pso_embed = make_pso("qwen4_embed_kernel");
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
        encode_linear_bf16(enc, b_hyper_norm, 0, w.input_mix_weight_down, 0, b_hc_down, 0, nil, 0, T, lowrank, hc_D, false);

        {
            uint32_t n = T * lowrank;
            Q4HcSiluScaleParams p{n, 1.0f / float(hc)};
            [enc setComputePipelineState:pso_hc_silu_scale];
            [enc setBuffer:b_hc_down offset:0 atIndex:0];
            [enc setBytes:&p length:sizeof(p) atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake((n + 255u) / 256u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        encode_linear_bf16(enc, b_hc_down, 0, w.input_mix_weight_up, 0, b_hc_up, 0, nil, 0, T, hc_D, lowrank, false);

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
            encode_linear_bf16(enc, b_hyper_norm, 0, w.block_inject_weight, 0, b_hc_inj, 0, nil, 0, T, hc, hc_D, false);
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

    void encode_forward_hidden(id<MTLComputeCommandEncoder> enc, const Qwen4Config& cfg,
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
        {
            uint32_t n = T * D;
            Q4EmbedParams p{T, D};
            [enc setComputePipelineState:pso_embed];
            [enc setBuffer:embed_w offset:0 atIndex:0];
            [enc setBuffer:b_tokens offset:0 atIndex:1];
            [enc setBuffer:b_embed offset:0 atIndex:2];
            [enc setBytes:&p length:sizeof(p) atIndex:3];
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

        for (int l = 0; l < cfg.num_hidden_layers; ++l) {
            const auto& lw = layers[l];

            // 1. Optional PLE N-gram injection (layer 1)
            if (lw.ple.present) {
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
                {
                    Q4PleUpdateHistParams p{T};
                    [enc setComputePipelineState:pso_ple_update_hist];
                    [enc setBuffer:b_tokens offset:0 atIndex:0];
                    [enc setBuffer:sl.ple_tok_hist offset:0 atIndex:1];
                    [enc setBytes:&p length:sizeof(p) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
                }

                encode_linear_bf16(enc, b_ple_emb, 0, lw.ple.key_proj, 0, b_ple_key, 0, nil, 0,
                                   T, hc_D, (uint32_t)cfg.ple_embed_dim, false);
                encode_rmsnorm(enc, b_ple_key, lw.ple.norm_key, b_ple_key, T, hc_D, D, cfg.rms_norm_eps);
                encode_linear_bf16(enc, b_ple_emb, 0, lw.ple.value_proj, 0, b_ple_val, 0, nil, 0,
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
                encode_linear_bf16(enc, b_mixed, 0, lw.lin_in_proj_qkv, 0, b_lin_qkv, 0, nil, 0, T, lin_conv_dim, D, false);
                encode_linear_bf16(enc, b_mixed, 0, lw.lin_in_proj_z, 0, b_lin_z, 0, nil, 0, T, val_dim, D, false);
                encode_linear_bf16(enc, b_mixed, 0, lw.lin_in_proj_a, 0, b_lin_a, 0, nil, 0, T, lin_vh, D, false);
                encode_linear_bf16(enc, b_mixed, 0, lw.lin_in_proj_b, 0, b_lin_b, 0, nil, 0, T, lin_vh, D, false);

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
                encode_linear_bf16(enc, b_lin_out, 0, lw.lin_out_proj, 0, b_sub_out, 0, nil, 0, T, D, val_dim, false);
            } else {
                encode_linear_bf16(enc, b_mixed, 0, lw.attn_q_proj, 0, b_attn_qproj, 0, nil, 0, T, q_dim * 2u, D, false);
                encode_linear_bf16(enc, b_mixed, 0, lw.attn_k_proj, 0, b_attn_k, 0, nil, 0, T, kv_dim, D, false);
                encode_linear_bf16(enc, b_mixed, 0, lw.attn_v_proj, 0, b_attn_v, 0, nil, 0, T, kv_dim, D, false);
                encode_linear_bf16(enc, b_mixed, 0, lw.idx_qk_proj, 0, b_idx_qk, 0, nil, 0, T, idx_qk_dim, D, false);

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

                encode_linear_bf16(enc, b_attn_out, 0, lw.attn_o_proj, 0, b_sub_out, 0, nil, 0, T, D, q_dim, false);
            }

            // 4. Attention HC inject
            encode_hc_inject(enc, cfg, T);

            // 5. MLP HC pre-mix
            encode_hc_pre(enc, cfg, lw.mlp_hc, T, true);

            // 6. Sparse MoE (256 NVFP4 experts, top-8) + Gated Shared Expert
            encode_linear_bf16(enc, b_mixed, 0, lw.moe_gate, 0, b_router_logits, 0, nil, 0, T, E, D, false);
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
            {
                Q4MoeNvfp4Params p{D, inter, K, E};
                [enc setComputePipelineState:pso_moe_nvfp4_gate_up];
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
                [enc dispatchThreadgroups:MTLSizeMake(T * K, (inter + 3u) / 4u, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:pso_moe_nvfp4_down];
                [enc setBuffer:b_moe_act offset:0 atIndex:0];
                [enc setBuffer:b_topk_ids offset:0 atIndex:1];
                [enc setBuffer:b_topk_weights offset:0 atIndex:2];
                [enc setBuffer:lw.w_down offset:0 atIndex:3];
                [enc setBuffer:lw.w_down_sc offset:0 atIndex:4];
                [enc setBuffer:lw.w_down_gs offset:0 atIndex:5];
                [enc setBuffer:b_sub_out offset:0 atIndex:6];
                [enc setBytes:&p length:sizeof(p) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(T, (D + 3u) / 4u, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }

            // Shared expert
            encode_linear_bf16(enc, b_mixed, 0, lw.shared_gate_proj, 0, b_shared_gate, 0, nil, 0, T, sh_inter, D, false);
            encode_linear_bf16(enc, b_mixed, 0, lw.shared_up_proj, 0, b_shared_up, 0, nil, 0, T, sh_inter, D, false);
            {
                uint32_t n = T * sh_inter;
                Q4ElemParams p{n};
                [enc setComputePipelineState:pso_swiglu];
                [enc setBuffer:b_shared_gate offset:0 atIndex:0];
                [enc setBuffer:b_shared_up offset:0 atIndex:1];
                [enc setBuffer:b_shared_gate offset:0 atIndex:2];
                [enc setBytes:&p length:sizeof(p) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((n + 255u) / 256u, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            encode_linear_bf16(enc, b_shared_gate, 0, lw.shared_down_proj, 0, b_shared_out, 0, nil, 0, T, D, sh_inter, false);
            encode_linear_bf16(enc, b_mixed, 0, lw.shared_expert_gate, 0, b_shared_glogit, 0, nil, 0, T, 1u, D, false);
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
        }

        // Final HC mixer -> b_mixed [T, D]
        encode_hc_pre(enc, cfg, final_hc, T, false);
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
        fprintf(stderr, "[warpgrid-qwen4-metal] Loading %s on %s (layers=%d: %d linear + %d full, E=%d top-%d, hc=%d, max_seq=%d, slots=%d)\n",
                model_dir.c_str(), impl_->dev.name.UTF8String,
                cfg.num_hidden_layers, cfg.num_linear_layers(), cfg.num_full_layers(),
                cfg.num_experts, cfg.num_experts_per_tok, cfg.hc_count, max_seq_len, max_slots);

        st.open(model_dir);

        auto load_buf = [&](const std::string& name) -> id<MTLBuffer> {
            const auto& info = st.info(name);
            id<MTLBuffer> b = impl_->alloc_buf(info.nbytes);
            st.read_into(name, b.contents, info.nbytes);
            return b;
        };

        auto load_hc = [&](const std::string& prefix, bool with_inject) -> MetalQ4HCWeights {
            MetalQ4HCWeights hc;
            hc.hc_norm = load_buf(prefix + ".hc_norm.weight");
            hc.input_mix_weight_down = load_buf(prefix + ".input_mix_weight_down.weight");
            hc.input_mix_weight_up = load_buf(prefix + ".input_mix_weight_up.weight");
            if (with_inject) {
                hc.block_inject_weight = load_buf(prefix + ".block_inject_weight.weight");
            }
            return hc;
        };

        impl_->embed_w = load_buf("model.language_model.embed_tokens.weight");
        impl_->lm_head_w = cfg.tie_word_embeddings ? impl_->embed_w : load_buf("lm_head.weight");
        impl_->final_hc = load_hc("model.language_model.hyper_connection_mixer", false);

        const int E = cfg.num_experts;
        const int D = cfg.hidden_size;
        const int inter = cfg.moe_intermediate_size;
        const size_t gate_w_one = (size_t)inter * (D / 2);
        const size_t gate_sc_one = (size_t)inter * (D / 16);
        const size_t down_w_one = (size_t)D * (inter / 2);
        const size_t down_sc_one = (size_t)D * (inter / 16);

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
                lw.ple.key_proj = load_buf(pp + ".key_proj.weight");
                lw.ple.value_proj = load_buf(pp + ".value_proj.weight");
                lw.ple.norm_conv = load_buf(pp + ".norm_conv.weight");
                lw.ple.norm_key = load_buf(pp + ".norm_key.weight");
                lw.ple.norm_query = load_buf(pp + ".norm_query.weight");

                std::string ep = pp + ".ple_embedding";
                lw.ple.layer_multipliers = load_buf(ep + ".layer_multipliers");
                lw.ple.head_vocab_sizes = load_buf(ep + ".ngram_heads_vocab_sizes");
                lw.ple.head_offsets = load_buf(ep + ".ngram_heads_offsets");

                if (st.has(ep + ".ngram_embedding.weight_scale")) {
                    st.read_into(ep + ".ngram_embedding.weight_scale", &lw.ple.ngram_weight_scale, sizeof(float));
                }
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

            if (lw.is_linear) {
                std::string ap = lp + ".linear_attn";
                lw.lin_A_log = load_buf(ap + ".A_log");
                lw.lin_dt_bias = load_buf(ap + ".dt_bias");
                lw.lin_conv1d_w = load_buf(ap + ".conv1d.weight");
                lw.lin_in_proj_qkv = load_buf(ap + ".in_proj_qkv.weight");
                lw.lin_in_proj_z = load_buf(ap + ".in_proj_z.weight");
                lw.lin_in_proj_a = load_buf(ap + ".in_proj_a.weight");
                lw.lin_in_proj_b = load_buf(ap + ".in_proj_b.weight");
                lw.lin_norm_w = load_buf(ap + ".norm.weight");
                lw.lin_out_proj = load_buf(ap + ".out_proj.weight");
            } else {
                std::string ap = lp + ".self_attn";
                lw.attn_q_proj = load_buf(ap + ".q_proj.weight");
                lw.attn_k_proj = load_buf(ap + ".k_proj.weight");
                lw.attn_v_proj = load_buf(ap + ".v_proj.weight");
                lw.attn_o_proj = load_buf(ap + ".o_proj.weight");
                lw.attn_q_norm = load_buf(ap + ".q_norm.weight");
                lw.attn_k_norm = load_buf(ap + ".k_norm.weight");
                lw.idx_qk_proj = load_buf(ap + ".indexer.index_qk_proj.weight");
                lw.idx_q_norm = load_buf(ap + ".indexer.q_layernorm.weight");
                lw.idx_k_norm = load_buf(ap + ".indexer.k_layernorm.weight");
            }

            // MoE router + shared expert
            std::string mp = lp + ".mlp";
            lw.moe_gate = load_buf(mp + ".gate.weight");
            lw.shared_gate_proj = load_buf(mp + ".shared_expert.gate_proj.weight");
            lw.shared_up_proj = load_buf(mp + ".shared_expert.up_proj.weight");
            lw.shared_down_proj = load_buf(mp + ".shared_expert.down_proj.weight");
            lw.shared_expert_gate = load_buf(mp + ".shared_expert_gate.weight");

            // Pack all E NVFP4 routed experts contiguously into shared MTLBuffers
            lw.w_gate    = impl_->alloc_buf((size_t)E * gate_w_one);
            lw.w_gate_sc = impl_->alloc_buf((size_t)E * gate_sc_one);
            lw.w_gate_gs = impl_->alloc_buf((size_t)E * sizeof(float));
            lw.w_up      = impl_->alloc_buf((size_t)E * gate_w_one);
            lw.w_up_sc   = impl_->alloc_buf((size_t)E * gate_sc_one);
            lw.w_up_gs   = impl_->alloc_buf((size_t)E * sizeof(float));
            lw.w_down    = impl_->alloc_buf((size_t)E * down_w_one);
            lw.w_down_sc = impl_->alloc_buf((size_t)E * down_sc_one);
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
                st.read_into(ep + ".gate_proj.weight", p_wg + (size_t)e * gate_w_one, gate_w_one);
                st.read_into(ep + ".gate_proj.weight_scale", p_wg_sc + (size_t)e * gate_sc_one, gate_sc_one);
                st.read_into(ep + ".gate_proj.weight_scale_2", &p_wg_gs[e], sizeof(float));

                st.read_into(ep + ".up_proj.weight", p_wu + (size_t)e * gate_w_one, gate_w_one);
                st.read_into(ep + ".up_proj.weight_scale", p_wu_sc + (size_t)e * gate_sc_one, gate_sc_one);
                st.read_into(ep + ".up_proj.weight_scale_2", &p_wu_gs[e], sizeof(float));

                st.read_into(ep + ".down_proj.weight", p_wd + (size_t)e * down_w_one, down_w_one);
                st.read_into(ep + ".down_proj.weight_scale", p_wd_sc + (size_t)e * down_sc_one, down_sc_one);
                st.read_into(ep + ".down_proj.weight_scale_2", &p_wd_gs[e], sizeof(float));
            }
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
        int off = 0;
        while (off < T) {
            int n = std::min(max_batch_tokens, T - off);
            bool is_last = (off + n == T);
            memcpy(impl_->b_tokens.contents, h_tokens + off, sizeof(int32_t) * (size_t)n);

            id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            impl_->encode_forward_hidden(enc, cfg, (uint32_t)n, (uint32_t)(start_pos + off), slot_id);

            if (is_last) {
                size_t last_off = (size_t)(n - 1) * (size_t)cfg.hidden_size * sizeof(uint16_t);
                impl_->encode_linear_bf16(enc, impl_->b_mixed, last_off, impl_->lm_head_w, 0,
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
        int off = 0;
        while (off < T) {
            int n = std::min(max_batch_tokens, T - off);
            bool is_last = (off + n == T);
            memcpy(impl_->b_tokens.contents, h_tokens + off, sizeof(int32_t) * (size_t)n);

            id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            impl_->encode_forward_hidden(enc, cfg, (uint32_t)n, (uint32_t)(start_pos + off), slot_id);

            if (is_last) {
                size_t last_off = (size_t)(n - 1) * (size_t)cfg.hidden_size * sizeof(uint16_t);
                impl_->encode_linear_bf16(enc, impl_->b_mixed, last_off, impl_->lm_head_w, 0,
                                          nil, 0, impl_->b_logits_f32, 0,
                                          1u, (uint32_t)cfg.vocab_size, (uint32_t)cfg.hidden_size, true);
            }
            [enc endEncoding];
            impl_->commit_and_wait(cb);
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

void Qwen4Model::reset_profile() {}
void Qwen4Model::print_profile() {}

} // namespace ink
