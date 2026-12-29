#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "models/dory2/metal/model.hpp"
#include "models/dory2/reference.hpp"
#include "safetensors.hpp"

#ifdef WARPGRID_METAL_PRECOMPILED
#include "metal/kernels_metallib_embed.hpp"
#else
#include "metal/kernels_source_embed.hpp"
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

struct Dory2LinearParams {
    uint32_t T;
    uint32_t N;
    uint32_t K;
    uint32_t has_bias;
    uint32_t apply_relu2;
    uint32_t out_fp32;
    float scale2;
    uint32_t out_stride;
    uint32_t out_col_off;
    uint32_t has_gate;
    uint32_t add_residual;
};

struct Dory2NormParams {
    uint32_t T;
    uint32_t D;
    float eps;
};

struct Dory2GroupNormParams {
    uint32_t T;
    uint32_t D;
    uint32_t group_size;
    float eps;
};

struct Dory2ConvParams {
    uint32_t T;
    uint32_t C;
    uint32_t K;
    uint32_t is_batch;
    uint32_t slot_stride;
};

struct Dory2GdpParams {
    uint32_t T;
    uint32_t M;
    uint32_t H;
    uint32_t HV;
    uint32_t K;
    uint32_t V;
    uint32_t is_batch;
    uint32_t slot_stride;
};

struct Dory2KvWriteParams {
    uint32_t T;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t start_pos;
    uint32_t max_seq;
    uint32_t is_batch;
};

struct Dory2AttnParams {
    uint32_t T;
    uint32_t n_q_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t start_pos;
    uint32_t max_seq;
    float scale;
    uint32_t is_batch;
};

struct Dory2AttnSplitKParams {
    uint32_t T;
    uint32_t n_q_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t start_pos;
    uint32_t n_splits;
    float scale;
    uint32_t is_batch;
};

struct Dory2ElemParams {
    uint32_t T;
    uint32_t D;
};

struct Dory2ConcatParams {
    uint32_t T;
    uint32_t v_dim;
    uint32_t k_dim;
    uint32_t q_dim;
};

struct MetalLinear {
    Dory2WeightFormat fmt = Dory2WeightFormat::Bf16;
    id<MTLBuffer> weight = nil;
    id<MTLBuffer> scale = nil;
    id<MTLBuffer> bias = nil;
    float scale2 = 1.0f;
    int rows = 0;
    int cols = 0;
};

struct MetalLayer {
    Dory2LayerType kind = Dory2LayerType::Mlp;
    id<MTLBuffer> norm_w = nil;

    MetalLinear q_proj;
    MetalLinear k_proj;
    MetalLinear v_proj;
    MetalLinear o_proj;

    MetalLinear z_proj;
    MetalLinear b_proj;
    MetalLinear a_proj;
    MetalLinear out_proj;
    id<MTLBuffer> conv1d_w = nil;
    id<MTLBuffer> A_log = nil;
    id<MTLBuffer> dt_bias = nil;
    id<MTLBuffer> gdp_norm_w = nil;

    MetalLinear up_proj;
    MetalLinear down_proj;

    bool has_cond = false;
    MetalLinear adapter_down;
    MetalLinear adapter_up;
    std::vector<id<MTLBuffer>> cond_scale;
    std::vector<id<MTLBuffer>> cond_shift;
    std::vector<id<MTLBuffer>> cond_gate;
    std::vector<id<MTLBuffer>> cond_adapter_gate;
};

struct SlotCache {
    int num_loops = 4;
    id<MTLBuffer> block_table = nil;
    std::vector<id<MTLBuffer>> conv_state;
    std::vector<id<MTLBuffer>> ssm_state;
};

struct SnapshotState {
    bool valid = false;
    std::vector<std::vector<uint8_t>> conv_bytes;
    std::vector<std::vector<uint8_t>> ssm_bytes;
};

id<MTLBuffer> make_buffer_uninit(id<MTLDevice> dev, size_t bytes) {
    size_t sz = std::max<size_t>(bytes, 16);
    id<MTLBuffer> buf = [dev newBufferWithLength:sz options:MTLResourceStorageModeShared];
    if (!buf) throw std::runtime_error("Metal buffer allocation failed (" + std::to_string(sz) + " bytes)");
    return buf;
}

id<MTLBuffer> make_buffer(id<MTLDevice> dev, size_t bytes) {
    id<MTLBuffer> buf = make_buffer_uninit(dev, bytes);
    std::memset([buf contents], 0, [buf length]);
    return buf;
}

id<MTLBuffer> upload_bytes(id<MTLDevice> dev, const void* data, size_t bytes) {
    id<MTLBuffer> buf = make_buffer(dev, bytes);
    if (bytes > 0) std::memcpy([buf contents], data, bytes);
    return buf;
}

size_t tensor_numel(const TensorMeta& meta) {
    size_t n = 1;
    for (int64_t d : meta.shape) n *= static_cast<size_t>(d);
    return n;
}

std::vector<float> read_tensor_f32(const SafetensorsFile& loader, const std::string& name) {
    if (!loader.has(name)) throw std::runtime_error("Missing Dory2 tensor: " + name);
    const TensorMeta& info = loader.info(name);
    size_t n = tensor_numel(info);
    std::vector<float> out(n);
    if (info.dtype == "F32") {
        loader.read_into(name, out.data(), n * sizeof(float));
    } else if (info.dtype == "BF16") {
        std::vector<uint16_t> tmp(n);
        loader.read_into(name, tmp.data(), n * sizeof(uint16_t));
        for (size_t i = 0; i < n; ++i) out[i] = dory2_bf16_to_f32(tmp[i]);
    } else {
        throw std::runtime_error("Unsupported float tensor dtype " + info.dtype + " for " + name);
    }
    return out;
}

std::vector<uint16_t> read_tensor_bf16(const SafetensorsFile& loader, const std::string& name) {
    if (!loader.has(name)) throw std::runtime_error("Missing Dory2 tensor: " + name);
    const TensorMeta& info = loader.info(name);
    size_t n = tensor_numel(info);
    std::vector<uint16_t> out(n);
    if (info.dtype == "BF16") {
        loader.read_into(name, out.data(), n * sizeof(uint16_t));
    } else if (info.dtype == "F32") {
        std::vector<float> tmp(n);
        loader.read_into(name, tmp.data(), n * sizeof(float));
        for (size_t i = 0; i < n; ++i) out[i] = dory2_f32_to_bf16(tmp[i]);
    } else {
        throw std::runtime_error("Unsupported bf16 tensor dtype " + info.dtype + " for " + name);
    }
    return out;
}

std::vector<float> read_linear_weight_f32(
    const SafetensorsFile& loader, const Dory2Config& cfg,
    const std::string& weight_name, int rows, int cols) {
    Dory2WeightFormat fmt = cfg.weight_format_for(weight_name);
    if (fmt == Dory2WeightFormat::Bf16) {
        return read_tensor_f32(loader, weight_name);
    }
    const std::string stem = weight_name.substr(0, weight_name.size() - 7);
    std::vector<float> out(static_cast<size_t>(rows) * cols);
    if (fmt == Dory2WeightFormat::MxFp8) {
        std::vector<uint8_t> w(static_cast<size_t>(rows) * cols);
        std::vector<uint8_t> sc(static_cast<size_t>(rows) * (cols / 32));
        loader.read_into(weight_name, w.data(), w.size());
        loader.read_into(stem + ".weight_scale", sc.data(), sc.size());
        dory2_dequant_mxfp8(w.data(), sc.data(), out.data(), rows, cols);
        return out;
    }
    std::vector<uint8_t> w(static_cast<size_t>(rows) * (cols / 2));
    std::vector<uint8_t> sc(static_cast<size_t>(rows) * (cols / 16));
    float sc2 = 1.0f;
    loader.read_into(weight_name, w.data(), w.size());
    loader.read_into(stem + ".weight_scale", sc.data(), sc.size());
    loader.read_into(stem + ".weight_scale_2", &sc2, sizeof(float));
    dory2_dequant_nvfp4(w.data(), sc.data(), sc2, out.data(), rows, cols);
    return out;
}

std::vector<float> cpu_linear_vec(
    const std::vector<float>& x, const std::vector<float>& w,
    const std::vector<float>* bias, int rows, int cols) {
    std::vector<float> y(static_cast<size_t>(rows), 0.0f);
    for (int r = 0; r < rows; ++r) {
        const float* wr = w.data() + static_cast<size_t>(r) * cols;
        float acc = 0.0f;
        for (int c = 0; c < cols; ++c) acc += wr[c] * x[static_cast<size_t>(c)];
        if (bias) acc += (*bias)[static_cast<size_t>(r)];
        y[static_cast<size_t>(r)] = acc;
    }
    return y;
}

MetalLinear load_metal_linear(
    id<MTLDevice> dev, const SafetensorsFile& loader, const Dory2Config& cfg,
    const std::string& prefix, int rows, int cols, bool with_bias = false) {
    MetalLinear ml;
    ml.rows = rows;
    ml.cols = cols;
    const std::string wname = prefix + ".weight";
    ml.fmt = cfg.weight_format_for(wname);
    if (ml.fmt == Dory2WeightFormat::Bf16) {
        auto v = read_tensor_bf16(loader, wname);
        ml.weight = upload_bytes(dev, v.data(), v.size() * sizeof(uint16_t));
    } else if (ml.fmt == Dory2WeightFormat::MxFp8) {
        std::vector<uint8_t> w(static_cast<size_t>(rows) * cols);
        std::vector<uint8_t> sc(static_cast<size_t>(rows) * (cols / 32));
        loader.read_into(wname, w.data(), w.size());
        loader.read_into(prefix + ".weight_scale", sc.data(), sc.size());
        ml.weight = upload_bytes(dev, w.data(), w.size());
        ml.scale = upload_bytes(dev, sc.data(), sc.size());
    } else {
        std::vector<uint8_t> w(static_cast<size_t>(rows) * (cols / 2));
        std::vector<uint8_t> sc(static_cast<size_t>(rows) * (cols / 16));
        float sc2 = 1.0f;
        loader.read_into(wname, w.data(), w.size());
        loader.read_into(prefix + ".weight_scale", sc.data(), sc.size());
        loader.read_into(prefix + ".weight_scale_2", &sc2, sizeof(float));
        ml.weight = upload_bytes(dev, w.data(), w.size());
        ml.scale = upload_bytes(dev, sc.data(), sc.size());
        ml.scale2 = sc2;
    }
    if (with_bias) {
        auto b = read_tensor_bf16(loader, prefix + ".bias");
        ml.bias = upload_bytes(dev, b.data(), b.size() * sizeof(uint16_t));
    }
    return ml;
}

id<MTLBuffer> upload_bf16_vec(id<MTLDevice> dev, const std::vector<float>& v, float add_prior = 0.0f) {
    std::vector<uint16_t> bf(v.size());
    for (size_t i = 0; i < v.size(); ++i) bf[i] = dory2_f32_to_bf16(v[i] + add_prior);
    return upload_bytes(dev, bf.data(), bf.size() * sizeof(uint16_t));
}

}

struct Dory2Model::Impl {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> library = nil;

    id<MTLComputePipelineState> p_embed = nil;
    id<MTLComputePipelineState> p_copy2 = nil;
    id<MTLComputePipelineState> p_add_copy = nil;
    id<MTLComputePipelineState> p_argmax = nil;
    id<MTLComputePipelineState> p_bf16_gemv_t1 = nil;
    id<MTLComputePipelineState> p_bf16_gemm = nil;
    id<MTLComputePipelineState> p_bf16_gemm_mpp = nil;
    id<MTLComputePipelineState> p_bf16_gemm_mpp64 = nil;
    id<MTLComputePipelineState> p_mxfp8_gemv_t1 = nil;
    id<MTLComputePipelineState> p_mxfp8_linear = nil;
    id<MTLComputePipelineState> p_mxfp8_linear_mpp = nil;
    id<MTLComputePipelineState> p_mxfp8_linear_mpp64 = nil;
    id<MTLComputePipelineState> p_nvfp4_gemv_t1 = nil;
    id<MTLComputePipelineState> p_nvfp4_linear = nil;
    id<MTLComputePipelineState> p_nvfp4_linear_mpp = nil;
    id<MTLComputePipelineState> p_nvfp4_linear_mpp64 = nil;
    id<MTLComputePipelineState> p_rmsnorm = nil;
    id<MTLComputePipelineState> p_rmsnorm_film = nil;
    id<MTLComputePipelineState> p_seam_entry = nil;
    id<MTLComputePipelineState> p_state_update_exit = nil;
    id<MTLComputePipelineState> p_mul_vec = nil;
    id<MTLComputePipelineState> p_gated_res_add = nil;
    id<MTLComputePipelineState> p_add = nil;
    id<MTLComputePipelineState> p_concat_vkq = nil;
    id<MTLComputePipelineState> p_conv1d_silu = nil;
    id<MTLComputePipelineState> p_conv1d_silu_ckpt = nil;
    id<MTLComputePipelineState> p_gdp_rec = nil;
    id<MTLComputePipelineState> p_gdp_rec_ckpt = nil;
    id<MTLComputePipelineState> p_gdp_wy_prep = nil;
    id<MTLComputePipelineState> p_gdp_wy_scan = nil;
    id<MTLComputePipelineState> p_gdp_wy_out = nil;
    id<MTLComputePipelineState> p_gdp_norm = nil;
    id<MTLComputePipelineState> p_kv_write = nil;
    id<MTLComputePipelineState> p_kv_write_fp8 = nil;
    id<MTLComputePipelineState> p_gqa_attn = nil;
    id<MTLComputePipelineState> p_gqa_attn_fp8 = nil;
    id<MTLComputePipelineState> p_gqa_attn_splitk = nil;
    id<MTLComputePipelineState> p_gqa_attn_splitk_fp8 = nil;
    id<MTLComputePipelineState> p_gqa_attn_splitk_reduce = nil;
    id<MTLComputePipelineState> p_gqa_attn_prefill_mpp = nil;
    id<MTLComputePipelineState> p_gqa_attn_prefill_mpp_fp8 = nil;

    id<MTLBuffer> embed_w = nil;
    id<MTLBuffer> norm_f_w = nil;
    MetalLinear lm_head;

    id<MTLBuffer> seam_entry_norm_w = nil;
    MetalLinear state_update_proj;
    id<MTLBuffer> state_update_alpha = nil;
    std::vector<id<MTLBuffer>> seam_entry_scale;
    std::vector<id<MTLBuffer>> seam_entry_shift;
    std::vector<id<MTLBuffer>> seam_input_mix;
    std::vector<id<MTLBuffer>> seam_exit_gate;

    std::vector<MetalLayer> layers;
    bool kv_fp8 = false;
    std::vector<id<MTLBuffer>> k_pool;
    std::vector<id<MTLBuffer>> v_pool;
    std::vector<id<MTLBuffer>> k_scale_pool;
    std::vector<id<MTLBuffer>> v_scale_pool;
    std::vector<SlotCache> slots;
    std::vector<SnapshotState> snapshots;

    static constexpr int kMaxSelfSpecDraft = 7;
    static constexpr int kMaxAttnSplits = 64;
    static constexpr int kMaxSplitKT = 16;
    id<MTLBuffer> attn_split_o_buf = nil;
    id<MTLBuffer> attn_split_ml_buf = nil;
    std::vector<id<MTLBuffer>> draft_backup_conv;
    std::vector<id<MTLBuffer>> draft_backup_ssm;
    std::vector<id<MTLBuffer>> verify_conv_ckpt;
    std::vector<id<MTLBuffer>> verify_ssm_ckpt;
    id<MTLBuffer> verify_logits_buf = nil;
    id<MTLBuffer> verify_out_ids_buf = nil;
    size_t conv_state_bytes = 0;
    size_t ssm_state_bytes = 0;
    size_t kv_bytes_total = 0;
    std::string gpu_name;
    double vram_total_mib = 0.0;
    bool unified_memory = true;
    int last_verify_T = 0;
    int last_verify_K = 0;

    id<MTLBuffer> dummy_buf = nil;
    id<MTLBuffer> ids_buf = nil;
    id<MTLBuffer> out_id_buf = nil;
    id<MTLBuffer> h_buf = nil;
    id<MTLBuffer> input_h_buf = nil;
    id<MTLBuffer> state_buf = nil;
    id<MTLBuffer> loop_in_buf = nil;
    id<MTLBuffer> norm_buf = nil;
    id<MTLBuffer> adapter_buf = nil;
    id<MTLBuffer> branch_buf = nil;
    id<MTLBuffer> mlp_up_buf = nil;
    id<MTLBuffer> attn_q_buf = nil;
    id<MTLBuffer> attn_k_buf = nil;
    id<MTLBuffer> attn_v_buf = nil;
    id<MTLBuffer> attn_o_buf = nil;
    id<MTLBuffer> gdp_z_buf = nil;
    id<MTLBuffer> gdp_v_buf = nil;
    id<MTLBuffer> gdp_k_buf = nil;
    id<MTLBuffer> gdp_q_buf = nil;
    id<MTLBuffer> gdp_b_buf = nil;
    id<MTLBuffer> gdp_a_buf = nil;
    id<MTLBuffer> gdp_mixed_buf = nil;
    id<MTLBuffer> gdp_conv_buf = nil;
    id<MTLBuffer> gdp_core_buf = nil;
    id<MTLBuffer> gdp_norm_buf = nil;
    id<MTLBuffer> gdp_wy_u_buf = nil;
    id<MTLBuffer> gdp_wy_w_buf = nil;
    id<MTLBuffer> gdp_wy_k_buf = nil;
    id<MTLBuffer> gdp_wy_g_buf = nil;
    id<MTLBuffer> gdp_wy_s_buf = nil;
    uint32_t gdp_wy_max_chunks = 0u;
    id<MTLBuffer> logits_buf = nil;

    id<MTLComputePipelineState> make_optional_pso(const char* name) {
        NSString* ns = [NSString stringWithUTF8String:name];
        id<MTLFunction> fn = [library newFunctionWithName:ns];
        if (!fn) return nil;
        NSError* err = nil;
        id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&err];
        return pso;
    }

    id<MTLComputePipelineState> make_pso(const char* name) {
        NSString* ns = [NSString stringWithUTF8String:name];
        id<MTLFunction> fn = [library newFunctionWithName:ns];
        if (!fn) throw std::runtime_error(std::string("Missing Metal kernel: ") + name);
        NSError* err = nil;
        id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) {
            std::string msg = err ? [[err localizedDescription] UTF8String] : "unknown error";
            throw std::runtime_error(std::string("Metal PSO failed for ") + name + ": " + msg);
        }
        return pso;
    }

    void encode_linear(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> x, const MetalLinear& w,
        id<MTLBuffer> y_bf, id<MTLBuffer> y_f32,
        int T, bool apply_relu2 = false, bool out_fp32 = false,
        uint32_t out_stride = 0u, uint32_t out_col_off = 0u,
        id<MTLBuffer> gate = nil, bool add_residual = false) {
        Dory2LinearParams p{};
        p.T = static_cast<uint32_t>(T);
        p.N = static_cast<uint32_t>(w.rows);
        p.K = static_cast<uint32_t>(w.cols);
        p.has_bias = (w.bias != nil) ? 1u : 0u;
        p.apply_relu2 = apply_relu2 ? 1u : 0u;
        p.out_fp32 = out_fp32 ? 1u : 0u;
        p.scale2 = w.scale2;
        p.out_stride = (out_stride != 0u) ? out_stride : static_cast<uint32_t>(w.rows);
        p.out_col_off = out_col_off;
        p.has_gate = (gate != nil) ? 1u : 0u;
        p.add_residual = add_residual ? 1u : 0u;
        id<MTLBuffer> bias = (w.bias != nil) ? w.bias : dummy_buf;
        id<MTLBuffer> gbuf = (gate != nil) ? gate : dummy_buf;
        id<MTLBuffer> yb = (y_bf != nil) ? y_bf : dummy_buf;
        id<MTLBuffer> yf = (y_f32 != nil) ? y_f32 : dummy_buf;
        const bool use_mpp = (T >= 16) && ((w.cols & 63) == 0);

        if (w.fmt == Dory2WeightFormat::Bf16) {
            if (T == 1) {
                [enc setComputePipelineState:p_bf16_gemv_t1];
                [enc setBuffer:x offset:0 atIndex:0];
                [enc setBuffer:w.weight offset:0 atIndex:1];
                [enc setBuffer:bias offset:0 atIndex:2];
                [enc setBuffer:yb offset:0 atIndex:3];
                [enc setBuffer:yf offset:0 atIndex:4];
                [enc setBytes:&p length:sizeof(p) atIndex:5];
                [enc setBuffer:gbuf offset:0 atIndex:6];
                NSUInteger tptg = (w.rows <= 512) ? 32u : 128u;
                NSUInteger rows_per_tg = (tptg >> 5u) * 2u;
                NSUInteger tg_x = (static_cast<NSUInteger>(w.rows) + rows_per_tg - 1u) / rows_per_tg;
                [enc dispatchThreadgroups:MTLSizeMake(tg_x, 1, 1) threadsPerThreadgroup:MTLSizeMake(tptg, 1, 1)];
            } else if (use_mpp && p_bf16_gemm_mpp != nil) {
                const bool use64 = (T > 32 && p_bf16_gemm_mpp64 != nil);
                [enc setComputePipelineState:(use64 ? p_bf16_gemm_mpp64 : p_bf16_gemm_mpp)];
                [enc setBuffer:x offset:0 atIndex:0];
                [enc setBuffer:w.weight offset:0 atIndex:1];
                [enc setBuffer:bias offset:0 atIndex:2];
                [enc setBuffer:yb offset:0 atIndex:3];
                [enc setBuffer:yf offset:0 atIndex:4];
                [enc setBytes:&p length:sizeof(p) atIndex:5];
                [enc setBuffer:gbuf offset:0 atIndex:6];
                NSUInteger tg_x = (static_cast<NSUInteger>(w.rows) + 63u) / 64u;
                NSUInteger tg_y = use64 ? ((static_cast<NSUInteger>(T) + 63u) / 64u) : ((static_cast<NSUInteger>(T) + 31u) / 32u);
                [enc dispatchThreadgroups:MTLSizeMake(tg_x, tg_y, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                [enc setComputePipelineState:p_bf16_gemm];
                [enc setBuffer:x offset:0 atIndex:0];
                [enc setBuffer:w.weight offset:0 atIndex:1];
                [enc setBuffer:bias offset:0 atIndex:2];
                [enc setBuffer:yb offset:0 atIndex:3];
                [enc setBuffer:yf offset:0 atIndex:4];
                [enc setBytes:&p length:sizeof(p) atIndex:5];
                [enc setBuffer:gbuf offset:0 atIndex:6];
                NSUInteger tg_x = (static_cast<NSUInteger>(w.rows) + 3u) / 4u;
                NSUInteger tg_y = (static_cast<NSUInteger>(T) + 3u) / 4u;
                [enc dispatchThreadgroups:MTLSizeMake(tg_x, tg_y, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
        } else if (w.fmt == Dory2WeightFormat::MxFp8) {
            if (T == 1) {
                [enc setComputePipelineState:p_mxfp8_gemv_t1];
                [enc setBuffer:x offset:0 atIndex:0];
                [enc setBuffer:w.weight offset:0 atIndex:1];
                [enc setBuffer:w.scale offset:0 atIndex:2];
                [enc setBuffer:bias offset:0 atIndex:3];
                [enc setBuffer:yb offset:0 atIndex:4];
                [enc setBuffer:yf offset:0 atIndex:5];
                [enc setBytes:&p length:sizeof(p) atIndex:6];
                [enc setBuffer:gbuf offset:0 atIndex:7];
                NSUInteger tptg = (w.rows <= 512) ? 32u : 128u;
                NSUInteger rows_per_tg = (tptg >> 5u) * 2u;
                NSUInteger tg_x = (static_cast<NSUInteger>(w.rows) + rows_per_tg - 1u) / rows_per_tg;
                [enc dispatchThreadgroups:MTLSizeMake(tg_x, 1, 1) threadsPerThreadgroup:MTLSizeMake(tptg, 1, 1)];
            } else if (use_mpp && p_mxfp8_linear_mpp != nil) {
                const bool use64 = (T > 32 && p_mxfp8_linear_mpp64 != nil);
                [enc setComputePipelineState:(use64 ? p_mxfp8_linear_mpp64 : p_mxfp8_linear_mpp)];
                [enc setBuffer:x offset:0 atIndex:0];
                [enc setBuffer:w.weight offset:0 atIndex:1];
                [enc setBuffer:w.scale offset:0 atIndex:2];
                [enc setBuffer:bias offset:0 atIndex:3];
                [enc setBuffer:yb offset:0 atIndex:4];
                [enc setBuffer:yf offset:0 atIndex:5];
                [enc setBytes:&p length:sizeof(p) atIndex:6];
                [enc setBuffer:gbuf offset:0 atIndex:7];
                NSUInteger tg_x = (static_cast<NSUInteger>(w.rows) + 63u) / 64u;
                NSUInteger tg_y = use64 ? ((static_cast<NSUInteger>(T) + 63u) / 64u) : ((static_cast<NSUInteger>(T) + 31u) / 32u);
                [enc dispatchThreadgroups:MTLSizeMake(tg_x, tg_y, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                [enc setComputePipelineState:p_mxfp8_linear];
                [enc setBuffer:x offset:0 atIndex:0];
                [enc setBuffer:w.weight offset:0 atIndex:1];
                [enc setBuffer:w.scale offset:0 atIndex:2];
                [enc setBuffer:bias offset:0 atIndex:3];
                [enc setBuffer:yb offset:0 atIndex:4];
                [enc setBuffer:yf offset:0 atIndex:5];
                [enc setBytes:&p length:sizeof(p) atIndex:6];
                [enc setBuffer:gbuf offset:0 atIndex:7];
                NSUInteger tg_x = (static_cast<NSUInteger>(w.rows) + 3u) / 4u;
                NSUInteger tg_y = (static_cast<NSUInteger>(T) + 3u) / 4u;
                [enc dispatchThreadgroups:MTLSizeMake(tg_x, tg_y, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
        } else {
            if (T == 1) {
                [enc setComputePipelineState:p_nvfp4_gemv_t1];
                [enc setBuffer:x offset:0 atIndex:0];
                [enc setBuffer:w.weight offset:0 atIndex:1];
                [enc setBuffer:w.scale offset:0 atIndex:2];
                [enc setBuffer:bias offset:0 atIndex:3];
                [enc setBuffer:yb offset:0 atIndex:4];
                [enc setBuffer:yf offset:0 atIndex:5];
                [enc setBytes:&p length:sizeof(p) atIndex:6];
                [enc setBuffer:gbuf offset:0 atIndex:7];
                NSUInteger tptg = (w.rows <= 512) ? 32u : 128u;
                NSUInteger rows_per_tg = (tptg >> 5u) * 2u;
                NSUInteger tg_x = (static_cast<NSUInteger>(w.rows) + rows_per_tg - 1u) / rows_per_tg;
                [enc dispatchThreadgroups:MTLSizeMake(tg_x, 1, 1) threadsPerThreadgroup:MTLSizeMake(tptg, 1, 1)];
            } else if (use_mpp && p_nvfp4_linear_mpp != nil) {
                const bool use64 = (T > 32 && p_nvfp4_linear_mpp64 != nil);
                [enc setComputePipelineState:(use64 ? p_nvfp4_linear_mpp64 : p_nvfp4_linear_mpp)];
                [enc setBuffer:x offset:0 atIndex:0];
                [enc setBuffer:w.weight offset:0 atIndex:1];
                [enc setBuffer:w.scale offset:0 atIndex:2];
                [enc setBuffer:bias offset:0 atIndex:3];
                [enc setBuffer:yb offset:0 atIndex:4];
                [enc setBuffer:yf offset:0 atIndex:5];
                [enc setBytes:&p length:sizeof(p) atIndex:6];
                [enc setBuffer:gbuf offset:0 atIndex:7];
                NSUInteger tg_x = (static_cast<NSUInteger>(w.rows) + 63u) / 64u;
                NSUInteger tg_y = use64 ? ((static_cast<NSUInteger>(T) + 63u) / 64u) : ((static_cast<NSUInteger>(T) + 31u) / 32u);
                [enc dispatchThreadgroups:MTLSizeMake(tg_x, tg_y, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                [enc setComputePipelineState:p_nvfp4_linear];
                [enc setBuffer:x offset:0 atIndex:0];
                [enc setBuffer:w.weight offset:0 atIndex:1];
                [enc setBuffer:w.scale offset:0 atIndex:2];
                [enc setBuffer:bias offset:0 atIndex:3];
                [enc setBuffer:yb offset:0 atIndex:4];
                [enc setBuffer:yf offset:0 atIndex:5];
                [enc setBytes:&p length:sizeof(p) atIndex:6];
                [enc setBuffer:gbuf offset:0 atIndex:7];
                NSUInteger tg_x = (static_cast<NSUInteger>(w.rows) + 3u) / 4u;
                NSUInteger tg_y = (static_cast<NSUInteger>(T) + 3u) / 4u;
                [enc dispatchThreadgroups:MTLSizeMake(tg_x, tg_y, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
        }
    }

    void encode_add(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> a, id<MTLBuffer> b, id<MTLBuffer> out, int T, int D) {
        Dory2ElemParams p{static_cast<uint32_t>(T), static_cast<uint32_t>(D)};
        [enc setComputePipelineState:p_add];
        [enc setBuffer:a offset:0 atIndex:0];
        [enc setBuffer:b offset:0 atIndex:1];
        [enc setBuffer:out offset:0 atIndex:2];
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(static_cast<NSUInteger>(D), static_cast<NSUInteger>(T), 1)
             threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(256, static_cast<NSUInteger>(D)), 1, 1)];
    }

    void encode_layer(
        id<MTLComputeCommandEncoder> enc, const Dory2Config& cfg,
        int layer_idx, int loop_idx, int cond_row,
        id<MTLBuffer> x_buf, int T, int start_pos, int slot_id, int max_seq_len,
        bool save_ckpt = false) {
        const MetalLayer& ly = layers[static_cast<size_t>(layer_idx)];
        const int H = cfg.hidden_size;

        if (ly.has_cond && cond_row >= 0) {
            Dory2NormParams np{static_cast<uint32_t>(T), static_cast<uint32_t>(H), cfg.rms_norm_eps};
            [enc setComputePipelineState:p_rmsnorm_film];
            [enc setBuffer:x_buf offset:0 atIndex:0];
            [enc setBuffer:ly.norm_w offset:0 atIndex:1];
            [enc setBuffer:ly.cond_scale[static_cast<size_t>(cond_row)] offset:0 atIndex:2];
            [enc setBuffer:ly.cond_shift[static_cast<size_t>(cond_row)] offset:0 atIndex:3];
            [enc setBuffer:norm_buf offset:0 atIndex:4];
            [enc setBytes:&np length:sizeof(np) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(T), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            if (cfg.loop_adapter_rank > 0) {
                encode_linear(enc, norm_buf, ly.adapter_down, adapter_buf, nil, T, false, false,
                              0u, 0u, ly.cond_adapter_gate[static_cast<size_t>(cond_row)], false);
                encode_linear(enc, adapter_buf, ly.adapter_up, norm_buf, nil, T, false, false,
                              0u, 0u, nil, true);
            }
        } else {
            Dory2NormParams np{static_cast<uint32_t>(T), static_cast<uint32_t>(H), cfg.rms_norm_eps};
            [enc setComputePipelineState:p_rmsnorm];
            [enc setBuffer:x_buf offset:0 atIndex:0];
            [enc setBuffer:ly.norm_w offset:0 atIndex:1];
            [enc setBuffer:norm_buf offset:0 atIndex:2];
            [enc setBytes:&np length:sizeof(np) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(T), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        id<MTLBuffer> res_gate = (ly.has_cond && cond_row >= 0) ? ly.cond_gate[static_cast<size_t>(cond_row)] : nil;

        if (ly.kind == Dory2LayerType::Mlp) {
            encode_linear(enc, norm_buf, ly.up_proj, mlp_up_buf, nil, T, true, false);
            encode_linear(enc, mlp_up_buf, ly.down_proj, x_buf, nil, T, false, false, 0u, 0u, res_gate, true);
        } else if (ly.kind == Dory2LayerType::FullAttention) {
            encode_linear(enc, norm_buf, ly.q_proj, attn_q_buf, nil, T);
            encode_linear(enc, norm_buf, ly.k_proj, attn_k_buf, nil, T);
            encode_linear(enc, norm_buf, ly.v_proj, attn_v_buf, nil, T);
            const int cidx = cfg.attn_cache_index(layer_idx, loop_idx);
            id<MTLBuffer> kc = k_pool[static_cast<size_t>(cidx)];
            id<MTLBuffer> vc = v_pool[static_cast<size_t>(cidx)];
            id<MTLBuffer> ks = kv_fp8 ? k_scale_pool[static_cast<size_t>(cidx)] : nil;
            id<MTLBuffer> vs = kv_fp8 ? v_scale_pool[static_cast<size_t>(cidx)] : nil;
            id<MTLBuffer> bt = slots[static_cast<size_t>(slot_id)].block_table;

            Dory2KvWriteParams kp{};
            kp.T = static_cast<uint32_t>(T);
            kp.n_kv_heads = static_cast<uint32_t>(cfg.num_key_value_heads);
            kp.head_dim = static_cast<uint32_t>(cfg.head_dim);
            kp.start_pos = static_cast<uint32_t>(start_pos);
            kp.max_seq = static_cast<uint32_t>(max_seq_len);
            kp.is_batch = 0u;
            if (kv_fp8) {
                [enc setComputePipelineState:p_kv_write_fp8];
                [enc setBuffer:attn_k_buf offset:0 atIndex:0];
                [enc setBuffer:attn_v_buf offset:0 atIndex:1];
                [enc setBuffer:kc offset:0 atIndex:2];
                [enc setBuffer:vc offset:0 atIndex:3];
                [enc setBuffer:ks offset:0 atIndex:4];
                [enc setBuffer:vs offset:0 atIndex:5];
                [enc setBuffer:bt offset:0 atIndex:6];
                [enc setBuffer:dummy_buf offset:0 atIndex:7];
                [enc setBytes:&kp length:sizeof(kp) atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(kp.n_kv_heads, static_cast<NSUInteger>(T), 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            } else {
                uint32_t kv_dim = kp.n_kv_heads * kp.head_dim;
                [enc setComputePipelineState:p_kv_write];
                [enc setBuffer:attn_k_buf offset:0 atIndex:0];
                [enc setBuffer:attn_v_buf offset:0 atIndex:1];
                [enc setBuffer:kc offset:0 atIndex:2];
                [enc setBuffer:vc offset:0 atIndex:3];
                [enc setBuffer:bt offset:0 atIndex:4];
                [enc setBuffer:dummy_buf offset:0 atIndex:5];
                [enc setBytes:&kp length:sizeof(kp) atIndex:6];
                [enc dispatchThreads:MTLSizeMake(kv_dim, static_cast<NSUInteger>(T), 1)
                     threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(256, kv_dim), 1, 1)];
            }

            Dory2AttnParams ap{};
            ap.T = static_cast<uint32_t>(T);
            ap.n_q_heads = static_cast<uint32_t>(cfg.num_attention_heads);
            ap.n_kv_heads = static_cast<uint32_t>(cfg.num_key_value_heads);
            ap.head_dim = static_cast<uint32_t>(cfg.head_dim);
            ap.start_pos = static_cast<uint32_t>(start_pos);
            ap.max_seq = static_cast<uint32_t>(max_seq_len);
            ap.scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));
            ap.is_batch = 0u;
            if (T >= 16 && cfg.head_dim == 128 && (kv_fp8 ? p_gqa_attn_prefill_mpp_fp8 : p_gqa_attn_prefill_mpp) != nil) {
                if (kv_fp8) {
                    [enc setComputePipelineState:p_gqa_attn_prefill_mpp_fp8];
                    [enc setBuffer:attn_q_buf offset:0 atIndex:0];
                    [enc setBuffer:kc offset:0 atIndex:1];
                    [enc setBuffer:vc offset:0 atIndex:2];
                    [enc setBuffer:ks offset:0 atIndex:3];
                    [enc setBuffer:vs offset:0 atIndex:4];
                    [enc setBuffer:attn_o_buf offset:0 atIndex:5];
                    [enc setBytes:&ap length:sizeof(ap) atIndex:6];
                    [enc setBuffer:bt offset:0 atIndex:7];
                } else {
                    [enc setComputePipelineState:p_gqa_attn_prefill_mpp];
                    [enc setBuffer:attn_q_buf offset:0 atIndex:0];
                    [enc setBuffer:kc offset:0 atIndex:1];
                    [enc setBuffer:vc offset:0 atIndex:2];
                    [enc setBuffer:attn_o_buf offset:0 atIndex:3];
                    [enc setBytes:&ap length:sizeof(ap) atIndex:4];
                    [enc setBuffer:bt offset:0 atIndex:5];
                }
                [enc dispatchThreadgroups:MTLSizeMake(ap.n_q_heads, (static_cast<NSUInteger>(T) + 31u) / 32u, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else if (T <= Impl::kMaxSplitKT && cfg.head_dim == 128 && (start_pos + T) >= 256 &&
                       (ap.n_q_heads / ap.n_kv_heads) <= 32u) {
                uint32_t n_splits = static_cast<uint32_t>(std::clamp((start_pos + T + 255) / 256, 2, Impl::kMaxAttnSplits));
                uint32_t gqa_ratio = ap.n_q_heads / ap.n_kv_heads;
                uint32_t t_tile = std::max<uint32_t>(1u, std::min<uint32_t>(8u, 32u / gqa_ratio));
                uint32_t t_tiles = (static_cast<uint32_t>(T) + t_tile - 1u) / t_tile;
                uint32_t tg_warps = gqa_ratio * std::min<uint32_t>(t_tile, static_cast<uint32_t>(T));
                Dory2AttnSplitKParams sp{};
                sp.T = static_cast<uint32_t>(T);
                sp.n_q_heads = ap.n_q_heads;
                sp.n_kv_heads = ap.n_kv_heads;
                sp.head_dim = ap.head_dim;
                sp.start_pos = ap.start_pos;
                sp.n_splits = n_splits;
                sp.scale = ap.scale;
                sp.is_batch = 0u;
                if (kv_fp8) {
                    [enc setComputePipelineState:p_gqa_attn_splitk_fp8];
                    [enc setBuffer:attn_q_buf offset:0 atIndex:0];
                    [enc setBuffer:kc offset:0 atIndex:1];
                    [enc setBuffer:vc offset:0 atIndex:2];
                    [enc setBuffer:ks offset:0 atIndex:3];
                    [enc setBuffer:vs offset:0 atIndex:4];
                    [enc setBuffer:bt offset:0 atIndex:5];
                    [enc setBuffer:dummy_buf offset:0 atIndex:6];
                    [enc setBuffer:attn_split_o_buf offset:0 atIndex:7];
                    [enc setBuffer:attn_split_ml_buf offset:0 atIndex:8];
                    [enc setBytes:&sp length:sizeof(sp) atIndex:9];
                } else {
                    [enc setComputePipelineState:p_gqa_attn_splitk];
                    [enc setBuffer:attn_q_buf offset:0 atIndex:0];
                    [enc setBuffer:kc offset:0 atIndex:1];
                    [enc setBuffer:vc offset:0 atIndex:2];
                    [enc setBuffer:bt offset:0 atIndex:3];
                    [enc setBuffer:dummy_buf offset:0 atIndex:4];
                    [enc setBuffer:attn_split_o_buf offset:0 atIndex:5];
                    [enc setBuffer:attn_split_ml_buf offset:0 atIndex:6];
                    [enc setBytes:&sp length:sizeof(sp) atIndex:7];
                }
                [enc dispatchThreadgroups:MTLSizeMake(sp.n_kv_heads, n_splits, t_tiles)
                    threadsPerThreadgroup:MTLSizeMake(static_cast<NSUInteger>(tg_warps) * 32u, 1, 1)];
                [enc setComputePipelineState:p_gqa_attn_splitk_reduce];
                [enc setBuffer:attn_split_o_buf offset:0 atIndex:0];
                [enc setBuffer:attn_split_ml_buf offset:0 atIndex:1];
                [enc setBuffer:attn_o_buf offset:0 atIndex:2];
                [enc setBytes:&sp length:sizeof(sp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(sp.n_q_heads, static_cast<NSUInteger>(T), 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            } else {
                if (kv_fp8) {
                    [enc setComputePipelineState:p_gqa_attn_fp8];
                    [enc setBuffer:attn_q_buf offset:0 atIndex:0];
                    [enc setBuffer:kc offset:0 atIndex:1];
                    [enc setBuffer:vc offset:0 atIndex:2];
                    [enc setBuffer:ks offset:0 atIndex:3];
                    [enc setBuffer:vs offset:0 atIndex:4];
                    [enc setBuffer:attn_o_buf offset:0 atIndex:5];
                    [enc setBuffer:bt offset:0 atIndex:6];
                    [enc setBuffer:dummy_buf offset:0 atIndex:7];
                    [enc setBytes:&ap length:sizeof(ap) atIndex:8];
                } else {
                    [enc setComputePipelineState:p_gqa_attn];
                    [enc setBuffer:attn_q_buf offset:0 atIndex:0];
                    [enc setBuffer:kc offset:0 atIndex:1];
                    [enc setBuffer:vc offset:0 atIndex:2];
                    [enc setBuffer:attn_o_buf offset:0 atIndex:3];
                    [enc setBuffer:bt offset:0 atIndex:4];
                    [enc setBuffer:dummy_buf offset:0 atIndex:5];
                    [enc setBytes:&ap length:sizeof(ap) atIndex:6];
                }
                [enc dispatchThreadgroups:MTLSizeMake(ap.n_q_heads, static_cast<NSUInteger>(T), 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }

            encode_linear(enc, attn_o_buf, ly.o_proj, x_buf, nil, T, false, false, 0u, 0u, res_gate, true);
        } else {
            const int m = cfg.linear_num_householder;
            const uint32_t v_dim = static_cast<uint32_t>(m * cfg.value_dim());
            const uint32_t k_dim = static_cast<uint32_t>(m * cfg.key_dim());
            const uint32_t q_dim = static_cast<uint32_t>(cfg.key_dim());
            const uint32_t c_dim = v_dim + k_dim + q_dim;

            encode_linear(enc, norm_buf, ly.z_proj, gdp_z_buf, nil, T);
            encode_linear(enc, norm_buf, ly.v_proj, gdp_mixed_buf, nil, T, false, false, c_dim, 0u);
            encode_linear(enc, norm_buf, ly.k_proj, gdp_mixed_buf, nil, T, false, false, c_dim, v_dim);
            encode_linear(enc, norm_buf, ly.q_proj, gdp_mixed_buf, nil, T, false, false, c_dim, v_dim + k_dim);
            encode_linear(enc, norm_buf, ly.b_proj, gdp_b_buf, nil, T);
            encode_linear(enc, norm_buf, ly.a_proj, gdp_a_buf, nil, T);

            const int cidx = cfg.linear_cache_index(layer_idx, loop_idx);
            id<MTLBuffer> cst = slots[static_cast<size_t>(slot_id)].conv_state[static_cast<size_t>(cidx)];
            id<MTLBuffer> sst = slots[static_cast<size_t>(slot_id)].ssm_state[static_cast<size_t>(cidx)];

            Dory2ConvParams conv_p{};
            conv_p.T = static_cast<uint32_t>(T);
            conv_p.C = c_dim;
            conv_p.K = static_cast<uint32_t>(cfg.linear_conv_kernel_dim);
            conv_p.is_batch = 0u;
            conv_p.slot_stride = 0u;
            if (save_ckpt && T > 1) {
                [enc setComputePipelineState:p_conv1d_silu_ckpt];
                [enc setBuffer:gdp_mixed_buf offset:0 atIndex:0];
                [enc setBuffer:ly.conv1d_w offset:0 atIndex:1];
                [enc setBuffer:cst offset:0 atIndex:2];
                [enc setBuffer:gdp_conv_buf offset:0 atIndex:3];
                [enc setBuffer:verify_conv_ckpt[static_cast<size_t>(cidx)] offset:0 atIndex:4];
                [enc setBytes:&conv_p length:sizeof(conv_p) atIndex:5];
                [enc dispatchThreads:MTLSizeMake(c_dim, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                [enc setComputePipelineState:p_conv1d_silu];
                [enc setBuffer:gdp_mixed_buf offset:0 atIndex:0];
                [enc setBuffer:ly.conv1d_w offset:0 atIndex:1];
                [enc setBuffer:cst offset:0 atIndex:2];
                [enc setBuffer:gdp_conv_buf offset:0 atIndex:3];
                [enc setBuffer:dummy_buf offset:0 atIndex:4];
                [enc setBytes:&conv_p length:sizeof(conv_p) atIndex:5];
                [enc dispatchThreads:MTLSizeMake(c_dim, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            Dory2GdpParams gp{};
            gp.T = static_cast<uint32_t>(T);
            gp.M = static_cast<uint32_t>(cfg.linear_num_householder);
            gp.H = static_cast<uint32_t>(cfg.linear_num_key_heads);
            gp.HV = static_cast<uint32_t>(cfg.linear_num_value_heads);
            gp.K = static_cast<uint32_t>(cfg.linear_key_head_dim);
            gp.V = static_cast<uint32_t>(cfg.linear_value_head_dim);
            gp.is_batch = 0u;
            gp.slot_stride = 0u;
            if (save_ckpt && T > 1) {
                [enc setComputePipelineState:p_gdp_rec_ckpt];
                [enc setBuffer:gdp_conv_buf offset:0 atIndex:0];
                [enc setBuffer:gdp_b_buf offset:0 atIndex:1];
                [enc setBuffer:gdp_a_buf offset:0 atIndex:2];
                [enc setBuffer:ly.A_log offset:0 atIndex:3];
                [enc setBuffer:ly.dt_bias offset:0 atIndex:4];
                [enc setBuffer:sst offset:0 atIndex:5];
                [enc setBuffer:gdp_core_buf offset:0 atIndex:6];
                [enc setBuffer:verify_ssm_ckpt[static_cast<size_t>(cidx)] offset:0 atIndex:7];
                [enc setBytes:&gp length:sizeof(gp) atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(gp.HV, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else if (!save_ckpt && T >= 64 &&
                       cfg.linear_num_householder == 3 &&
                       cfg.linear_key_head_dim == 64 &&
                       cfg.linear_value_head_dim == 32 &&
                       p_gdp_wy_prep != nil && p_gdp_wy_scan != nil && p_gdp_wy_out != nil &&
                       ((static_cast<uint32_t>(T) + 15u) / 16u) <= gdp_wy_max_chunks) {
                struct Dory2GdpWyParams { uint32_t T; uint32_t H; uint32_t HV; uint32_t n_chunks; };
                uint32_t n_chunks = (static_cast<uint32_t>(T) + 15u) / 16u;
                Dory2GdpWyParams wp{static_cast<uint32_t>(T), gp.H, gp.HV, n_chunks};
                [enc setComputePipelineState:p_gdp_wy_prep];
                [enc setBuffer:gdp_conv_buf offset:0 atIndex:0];
                [enc setBuffer:gdp_b_buf offset:0 atIndex:1];
                [enc setBuffer:gdp_a_buf offset:0 atIndex:2];
                [enc setBuffer:ly.A_log offset:0 atIndex:3];
                [enc setBuffer:ly.dt_bias offset:0 atIndex:4];
                [enc setBuffer:gdp_wy_u_buf offset:0 atIndex:5];
                [enc setBuffer:gdp_wy_w_buf offset:0 atIndex:6];
                [enc setBuffer:gdp_wy_k_buf offset:0 atIndex:7];
                [enc setBuffer:gdp_wy_g_buf offset:0 atIndex:8];
                [enc setBytes:&wp length:sizeof(wp) atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake(n_chunks, gp.HV, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:p_gdp_wy_scan];
                [enc setBuffer:gdp_wy_u_buf offset:0 atIndex:0];
                [enc setBuffer:gdp_wy_w_buf offset:0 atIndex:1];
                [enc setBuffer:gdp_wy_k_buf offset:0 atIndex:2];
                [enc setBuffer:gdp_wy_g_buf offset:0 atIndex:3];
                [enc setBuffer:sst offset:0 atIndex:4];
                [enc setBuffer:gdp_wy_s_buf offset:0 atIndex:5];
                [enc setBytes:&wp length:sizeof(wp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(gp.HV, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:p_gdp_wy_out];
                [enc setBuffer:gdp_conv_buf offset:0 atIndex:0];
                [enc setBuffer:gdp_wy_u_buf offset:0 atIndex:1];
                [enc setBuffer:gdp_wy_k_buf offset:0 atIndex:2];
                [enc setBuffer:gdp_wy_s_buf offset:0 atIndex:3];
                [enc setBuffer:gdp_wy_g_buf offset:0 atIndex:4];
                [enc setBuffer:gdp_core_buf offset:0 atIndex:5];
                [enc setBytes:&wp length:sizeof(wp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(n_chunks, gp.HV, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                [enc setComputePipelineState:p_gdp_rec];
                [enc setBuffer:gdp_conv_buf offset:0 atIndex:0];
                [enc setBuffer:gdp_b_buf offset:0 atIndex:1];
                [enc setBuffer:gdp_a_buf offset:0 atIndex:2];
                [enc setBuffer:ly.A_log offset:0 atIndex:3];
                [enc setBuffer:ly.dt_bias offset:0 atIndex:4];
                [enc setBuffer:sst offset:0 atIndex:5];
                [enc setBuffer:gdp_core_buf offset:0 atIndex:6];
                [enc setBuffer:dummy_buf offset:0 atIndex:7];
                [enc setBytes:&gp length:sizeof(gp) atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(gp.HV, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            Dory2GroupNormParams gnp{};
            gnp.T = static_cast<uint32_t>(T);
            gnp.D = static_cast<uint32_t>(cfg.value_dim());
            gnp.group_size = static_cast<uint32_t>(cfg.gated_norm_group_size());
            gnp.eps = cfg.rms_norm_eps;
            [enc setComputePipelineState:p_gdp_norm];
            [enc setBuffer:gdp_core_buf offset:0 atIndex:0];
            [enc setBuffer:gdp_z_buf offset:0 atIndex:1];
            [enc setBuffer:ly.gdp_norm_w offset:0 atIndex:2];
            [enc setBuffer:gdp_norm_buf offset:0 atIndex:3];
            [enc setBytes:&gnp length:sizeof(gnp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(gnp.D / gnp.group_size, static_cast<NSUInteger>(T), 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            encode_linear(enc, gdp_norm_buf, ly.out_proj, x_buf, nil, T, false, false, 0u, 0u, res_gate, true);
        }
    }

    void encode_forward_pass(
        id<MTLComputeCommandEncoder> enc,
        const Dory2Config& cfg, id<MTLBuffer> ids_src, size_t ids_off,
        int T, int start_pos, int slot_id, int max_seq_len, int K_loops,
        bool compute_logits, bool compute_argmax, bool all_rows, bool save_ckpt,
        id<MTLBuffer> logits_dst, id<MTLBuffer> argmax_dst, size_t argmax_off) {
        const int H = cfg.hidden_size;
        Dory2ElemParams ep{static_cast<uint32_t>(T), static_cast<uint32_t>(H)};
        [enc setComputePipelineState:p_embed];
        [enc setBuffer:ids_src offset:ids_off atIndex:0];
        [enc setBuffer:embed_w offset:0 atIndex:1];
        [enc setBuffer:h_buf offset:0 atIndex:2];
        [enc setBytes:&ep length:sizeof(ep) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(static_cast<NSUInteger>(H), static_cast<NSUInteger>(T), 1)
             threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        for (int i = 0; i < cfg.n_input_layers; ++i) {
            encode_layer(enc, cfg, i, 0, -1, h_buf, T, start_pos, slot_id, max_seq_len, save_ckpt);
        }

        [enc setComputePipelineState:p_copy2];
        [enc setBuffer:h_buf offset:0 atIndex:0];
        [enc setBuffer:input_h_buf offset:0 atIndex:1];
        [enc setBuffer:state_buf offset:0 atIndex:2];
        [enc setBytes:&ep length:sizeof(ep) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(static_cast<NSUInteger>(H), static_cast<NSUInteger>(T), 1)
             threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        const int K = std::clamp(K_loops, 1, cfg.n_recurrent_loops);
        for (int loop = 0; loop < K; ++loop) {
            const int row = dory2_loop_table_row(K, loop);
            if (loop == 0) {
                [enc setComputePipelineState:p_add_copy];
                [enc setBuffer:state_buf offset:0 atIndex:0];
                [enc setBuffer:input_h_buf offset:0 atIndex:1];
                [enc setBuffer:loop_in_buf offset:0 atIndex:2];
                [enc setBuffer:h_buf offset:0 atIndex:3];
                [enc setBytes:&ep length:sizeof(ep) atIndex:4];
                [enc dispatchThreads:MTLSizeMake(static_cast<NSUInteger>(H), static_cast<NSUInteger>(T), 1)
                     threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                encode_add(enc, state_buf, input_h_buf, loop_in_buf, T, H);
                Dory2NormParams np{static_cast<uint32_t>(T), static_cast<uint32_t>(H), cfg.rms_norm_eps};
                [enc setComputePipelineState:p_seam_entry];
                [enc setBuffer:loop_in_buf offset:0 atIndex:0];
                [enc setBuffer:input_h_buf offset:0 atIndex:1];
                [enc setBuffer:seam_entry_norm_w offset:0 atIndex:2];
                [enc setBuffer:seam_entry_scale[static_cast<size_t>(row)] offset:0 atIndex:3];
                [enc setBuffer:seam_entry_shift[static_cast<size_t>(row)] offset:0 atIndex:4];
                [enc setBuffer:seam_input_mix[static_cast<size_t>(row)] offset:0 atIndex:5];
                [enc setBuffer:h_buf offset:0 atIndex:6];
                [enc setBytes:&np length:sizeof(np) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(T), 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            for (int i = cfg.n_input_layers; i < cfg.n_input_layers + cfg.n_recurrent_layers; ++i) {
                encode_layer(enc, cfg, i, loop, row, h_buf, T, start_pos, slot_id, max_seq_len, save_ckpt);
            }

            encode_linear(enc, loop_in_buf, state_update_proj, branch_buf, nil, T);
            Dory2ElemParams sp{static_cast<uint32_t>(T), static_cast<uint32_t>(H)};
            [enc setComputePipelineState:p_state_update_exit];
            [enc setBuffer:state_buf offset:0 atIndex:0];
            [enc setBuffer:h_buf offset:0 atIndex:1];
            [enc setBuffer:branch_buf offset:0 atIndex:2];
            [enc setBuffer:state_update_alpha offset:0 atIndex:3];
            [enc setBuffer:seam_exit_gate[static_cast<size_t>(row)] offset:0 atIndex:4];
            [enc setBytes:&sp length:sizeof(sp) atIndex:5];
            [enc dispatchThreads:MTLSizeMake(static_cast<NSUInteger>(H), static_cast<NSUInteger>(T), 1)
                 threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        const int out_row = dory2_loop_table_row(K, K);
        for (int i = cfg.n_input_layers + cfg.n_recurrent_layers; i < cfg.num_hidden_layers; ++i) {
            encode_layer(enc, cfg, i, 0, out_row, state_buf, T, start_pos, slot_id, max_seq_len, save_ckpt);
        }

        if (compute_logits || compute_argmax) {
            const int n_out = all_rows ? T : 1;
            const size_t state_off = all_rows ? 0u : (static_cast<size_t>(T - 1) * H * sizeof(uint16_t));
            Dory2NormParams np{static_cast<uint32_t>(n_out), static_cast<uint32_t>(H), cfg.rms_norm_eps};
            [enc setComputePipelineState:p_rmsnorm];
            [enc setBuffer:state_buf offset:state_off atIndex:0];
            [enc setBuffer:norm_f_w offset:0 atIndex:1];
            [enc setBuffer:norm_buf offset:0 atIndex:2];
            [enc setBytes:&np length:sizeof(np) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(n_out), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            encode_linear(enc, norm_buf, lm_head, nil, logits_dst, n_out, false, true);

            if (compute_argmax) {
                Dory2ElemParams ap{static_cast<uint32_t>(n_out), static_cast<uint32_t>(cfg.vocab_size)};
                [enc setComputePipelineState:p_argmax];
                [enc setBuffer:logits_dst offset:0 atIndex:0];
                [enc setBuffer:argmax_dst offset:argmax_off atIndex:1];
                [enc setBytes:&ap length:sizeof(ap) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(n_out), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        }
    }

    void run_forward_chunk(
        const Dory2Config& cfg, const int32_t* h_tokens, int T, int start_pos,
        int slot_id, int max_seq_len, bool compute_logits, bool compute_argmax) {
        @autoreleasepool {
            std::memcpy([ids_buf contents], h_tokens, static_cast<size_t>(T) * sizeof(int32_t));
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            const int K = slots[static_cast<size_t>(slot_id)].num_loops;
            encode_forward_pass(enc, cfg, ids_buf, 0, T, start_pos, slot_id, max_seq_len, K,
                                compute_logits, compute_argmax, false, false, logits_buf, out_id_buf, 0);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if ([cb status] == MTLCommandBufferStatusError) {
                std::string msg = [[cb error].localizedDescription UTF8String];
                throw std::runtime_error("Metal Dory2 command buffer failed: " + msg);
            }
        }
    }
};

Dory2Model::Dory2Model() : impl(std::make_unique<Impl>()) {}
Dory2Model::~Dory2Model() = default;

void Dory2Model::set_slot_num_loops(int slot_id, int num_loops) {
    if (slot_id < 0 || slot_id >= static_cast<int>(impl->slots.size())) return;
    impl->slots[static_cast<size_t>(slot_id)].num_loops =
        std::clamp(num_loops, 1, cfg.n_recurrent_loops);
}

void Dory2Model::load(const std::string& model_path, int max_seq, int chunk, int n_slots) {
    auto t0 = std::chrono::steady_clock::now();
    cfg = Dory2Config::load_from_dir(model_path);
    if (kv_mode_override == 0) cfg.kv_cache_mode = Dory2KvCacheMode::PerLoop;
    else if (kv_mode_override == 1) cfg.kv_cache_mode = Dory2KvCacheMode::LastLoop;
    max_seq_len = std::min(max_seq, cfg.max_position_embeddings);
    max_chunk = std::max(1, chunk);
    max_slots = std::max(1, n_slots);
    max_batch_tokens = max_chunk;
    max_blocks_per_seq = (max_seq_len + 63) / 64;
    num_kv_blocks = max_slots * max_blocks_per_seq;
    num_snapshots = 32;

    @autoreleasepool {
        impl->device = MTLCreateSystemDefaultDevice();
        if (!impl->device) throw std::runtime_error("No Apple Metal device found");
        impl->queue = [impl->device newCommandQueue];
        impl->gpu_name = impl->device.name.UTF8String ? impl->device.name.UTF8String : "";
        impl->vram_total_mib = static_cast<double>([impl->device recommendedMaxWorkingSetSize]) / (1024.0 * 1024.0);
        impl->unified_memory = true;
        NSError* err = nil;
#ifdef WARPGRID_METAL_PRECOMPILED
        dispatch_data_t data = ink::metal::create_metallib_dispatch_data(kMetalLibZlibBytes, kMetalLibZlibLen, kMetalLibRawLen);
        impl->library = [impl->device newLibraryWithData:data error:&err];
#else
        NSString* src = [[NSString alloc] initWithBytes:kMetalSourceBytes length:kMetalSourceLen encoding:NSUTF8StringEncoding];
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        impl->library = [impl->device newLibraryWithSource:src options:opts error:&err];
#endif
        if (!impl->library) {
            std::string msg = err ? [[err localizedDescription] UTF8String] : "unknown";
            throw std::runtime_error("Failed to load Metal library for Dory2: " + msg);
        }

        impl->p_embed = impl->make_pso("dory2_embed_rows");
        impl->p_copy2 = impl->make_pso("dory2_copy2_bf16");
        impl->p_add_copy = impl->make_pso("dory2_add_copy_bf16");
        impl->p_argmax = impl->make_pso("dory2_argmax_f32");
        impl->p_bf16_gemv_t1 = impl->make_pso("dory2_bf16_gemv_t1");
        impl->p_bf16_gemm = impl->make_pso("dory2_bf16_gemm");
        impl->p_bf16_gemm_mpp = impl->make_optional_pso("dory2_bf16_gemm_mpp");
        impl->p_bf16_gemm_mpp64 = impl->make_optional_pso("dory2_bf16_gemm_mpp64");
        impl->p_mxfp8_gemv_t1 = impl->make_pso("dory2_mxfp8_gemv_t1");
        impl->p_mxfp8_linear = impl->make_pso("dory2_mxfp8_linear");
        impl->p_mxfp8_linear_mpp = impl->make_optional_pso("dory2_mxfp8_linear_mpp");
        impl->p_mxfp8_linear_mpp64 = impl->make_optional_pso("dory2_mxfp8_linear_mpp64");
        impl->p_nvfp4_gemv_t1 = impl->make_pso("dory2_nvfp4_gemv_t1");
        impl->p_nvfp4_linear = impl->make_pso("dory2_nvfp4_linear");
        impl->p_nvfp4_linear_mpp = impl->make_optional_pso("dory2_nvfp4_linear_mpp");
        impl->p_nvfp4_linear_mpp64 = impl->make_optional_pso("dory2_nvfp4_linear_mpp64");
        impl->p_rmsnorm = impl->make_pso("dory2_rmsnorm_bf16");
        impl->p_rmsnorm_film = impl->make_pso("dory2_rmsnorm_film_bf16");
        impl->p_seam_entry = impl->make_pso("dory2_seam_entry_bf16");
        impl->p_state_update_exit = impl->make_pso("dory2_state_update_exit_bf16");
        impl->p_mul_vec = impl->make_pso("dory2_mul_vec_bf16");
        impl->p_gated_res_add = impl->make_pso("dory2_gated_residual_add_bf16");
        impl->p_add = impl->make_pso("dory2_add_bf16");
        impl->p_concat_vkq = impl->make_pso("dory2_concat_vkq_bf16");
        impl->p_conv1d_silu = impl->make_pso("dory2_gdp_conv1d_silu");
        impl->p_conv1d_silu_ckpt = impl->make_pso("dory2_gdp_conv1d_silu_ckpt");
        impl->p_gdp_rec = impl->make_pso("dory2_gdp_recurrence");
        impl->p_gdp_rec_ckpt = impl->make_pso("dory2_gdp_recurrence_ckpt");
        impl->p_gdp_wy_prep = impl->make_optional_pso("dory2_gdp_wy_prepare");
        impl->p_gdp_wy_scan = impl->make_optional_pso("dory2_gdp_wy_scan");
        impl->p_gdp_wy_out = impl->make_optional_pso("dory2_gdp_wy_output");
        impl->p_gdp_norm = impl->make_pso("dory2_gdp_gated_group_rmsnorm");
        impl->p_kv_write = impl->make_pso("dory2_kv_cache_write");
        impl->p_kv_write_fp8 = impl->make_pso("dory2_kv_cache_write_fp8");
        impl->p_gqa_attn = impl->make_pso("dory2_gqa_attn");
        impl->p_gqa_attn_fp8 = impl->make_pso("dory2_gqa_attn_fp8");
        impl->p_gqa_attn_splitk = impl->make_pso("dory2_gqa_attn_splitk");
        impl->p_gqa_attn_splitk_fp8 = impl->make_pso("dory2_gqa_attn_splitk_fp8");
        impl->p_gqa_attn_splitk_reduce = impl->make_pso("dory2_gqa_attn_splitk_reduce");
        impl->p_gqa_attn_prefill_mpp = impl->make_optional_pso("dory2_gqa_attn_prefill_mpp");
        impl->p_gqa_attn_prefill_mpp_fp8 = impl->make_optional_pso("dory2_gqa_attn_prefill_mpp_fp8");

        SafetensorsFile loader;
        loader.open_dir(model_path);

        const int H = cfg.hidden_size;
        const int C = cfg.loop_conditioning_hidden_size;
        const int R = cfg.loop_adapter_rank;
        const int total_rows = dory2_total_loop_table_rows(cfg.n_recurrent_loops);

        auto emb = read_tensor_bf16(loader, "model.embed_tokens.weight");
        impl->embed_w = upload_bytes(impl->device, emb.data(), emb.size() * sizeof(uint16_t));
        auto nf = read_tensor_bf16(loader, "model.norm_f.weight");
        impl->norm_f_w = upload_bytes(impl->device, nf.data(), nf.size() * sizeof(uint16_t));
        impl->lm_head = load_metal_linear(impl->device, loader, cfg, "lm_head", cfg.vocab_size, H, false);

        auto mlp0_w = read_linear_weight_f32(loader, cfg, "model.loop_conditioner.mlp.0.weight", C, 2 * C);
        auto mlp0_b = read_tensor_f32(loader, "model.loop_conditioner.mlp.0.bias");
        auto mlp2_w = read_linear_weight_f32(loader, cfg, "model.loop_conditioner.mlp.2.weight", C, C);
        auto mlp2_b = read_tensor_f32(loader, "model.loop_conditioner.mlp.2.bias");

        std::vector<std::vector<float>> cond_vecs(static_cast<size_t>(total_rows));
        std::vector<int> cond_steps(static_cast<size_t>(total_rows), 0);
        for (int k = 1; k <= cfg.n_recurrent_loops; ++k) {
            const float budget = static_cast<float>(std::min(k, cfg.loop_conditioning_max_loops)) /
                                 static_cast<float>(cfg.loop_conditioning_max_loops);
            for (int t = 0; t <= k; ++t) {
                const float progress = (t < k) ? (static_cast<float>(t + 1) / static_cast<float>(k)) : 1.0f;
                std::vector<float> e_p, e_b;
                dory2_sinusoidal_embedding(progress, C, e_p);
                dory2_sinusoidal_embedding(budget, C, e_b);
                std::vector<float> inp(static_cast<size_t>(2 * C));
                for (int j = 0; j < C; ++j) {
                    inp[static_cast<size_t>(j)] = dory2_bf16_to_f32(dory2_f32_to_bf16(e_p[static_cast<size_t>(j)]));
                    inp[static_cast<size_t>(C + j)] = dory2_bf16_to_f32(dory2_f32_to_bf16(e_b[static_cast<size_t>(j)]));
                }
                auto h0 = cpu_linear_vec(inp, mlp0_w, &mlp0_b, C, 2 * C);
                for (float& v : h0) {
                    float bv = dory2_bf16_to_f32(dory2_f32_to_bf16(v));
                    v = dory2_bf16_to_f32(dory2_f32_to_bf16(bv / (1.0f + std::exp(-bv))));
                }
                const int row = dory2_loop_table_row(k, t);
                auto cvec = cpu_linear_vec(h0, mlp2_w, &mlp2_b, C, C);
                for (float& v : cvec) v = dory2_bf16_to_f32(dory2_f32_to_bf16(v));
                cond_vecs[static_cast<size_t>(row)] = std::move(cvec);
                cond_steps[static_cast<size_t>(row)] = t;
            }
        }

        auto enw = read_tensor_bf16(loader, "model.loop_seam.entry_norm.weight");
        impl->seam_entry_norm_w = upload_bytes(impl->device, enw.data(), enw.size() * sizeof(uint16_t));
        impl->state_update_proj = load_metal_linear(impl->device, loader, cfg, "model.state_update.proj", H, H, true);
        auto alpha_raw = read_tensor_f32(loader, "model.state_update.base_alpha_raw");
        std::vector<float> alpha(alpha_raw.size());
        for (size_t i = 0; i < alpha_raw.size(); ++i) {
            float x = alpha_raw[i];
            alpha[i] = (x <= 20.0f) ? std::log1p(std::exp(x)) : x;
        }
        impl->state_update_alpha = upload_bytes(impl->device, alpha.data(), alpha.size() * sizeof(float));

        auto eg_w = read_linear_weight_f32(loader, cfg, "model.loop_seam.entry_gamma.weight", H, C);
        auto eg_b = read_tensor_f32(loader, "model.loop_seam.entry_gamma.bias");
        auto eb_w = read_linear_weight_f32(loader, cfg, "model.loop_seam.entry_beta.weight", H, C);
        auto eb_b = read_tensor_f32(loader, "model.loop_seam.entry_beta.bias");
        auto xg_w = read_linear_weight_f32(loader, cfg, "model.loop_seam.exit_gate.weight", H, C);
        auto xg_b = read_tensor_f32(loader, "model.loop_seam.exit_gate.bias");
        std::vector<float> im_w, im_b;
        if (cfg.loop_input_mixing) {
            im_w = read_linear_weight_f32(loader, cfg, "model.loop_seam.input_mix.weight", H, C);
            im_b = read_tensor_f32(loader, "model.loop_seam.input_mix.bias");
        }

        impl->seam_entry_scale.resize(static_cast<size_t>(total_rows));
        impl->seam_entry_shift.resize(static_cast<size_t>(total_rows));
        impl->seam_input_mix.resize(static_cast<size_t>(total_rows));
        impl->seam_exit_gate.resize(static_cast<size_t>(total_rows));
        std::vector<float> zeros_h(static_cast<size_t>(H), 0.0f);
        for (int row = 0; row < total_rows; ++row) {
            const auto& cv = cond_vecs[static_cast<size_t>(row)];
            impl->seam_entry_scale[static_cast<size_t>(row)] = upload_bf16_vec(impl->device, cpu_linear_vec(cv, eg_w, &eg_b, H, C), 1.0f);
            impl->seam_entry_shift[static_cast<size_t>(row)] = upload_bf16_vec(impl->device, cpu_linear_vec(cv, eb_w, &eb_b, H, C), 0.0f);
            if (cfg.loop_input_mixing) {
                impl->seam_input_mix[static_cast<size_t>(row)] = upload_bf16_vec(impl->device, cpu_linear_vec(cv, im_w, &im_b, H, C), 0.0f);
            } else {
                impl->seam_input_mix[static_cast<size_t>(row)] = upload_bf16_vec(impl->device, zeros_h, 0.0f);
            }
            const float prior = (cond_steps[static_cast<size_t>(row)] == 0) ? 1.0f : 0.0f;
            impl->seam_exit_gate[static_cast<size_t>(row)] = upload_bf16_vec(impl->device, cpu_linear_vec(cv, xg_w, &xg_b, H, C), prior);
        }

        impl->layers.resize(static_cast<size_t>(cfg.num_hidden_layers));
        for (int i = 0; i < cfg.num_hidden_layers; ++i) {
            MetalLayer& ly = impl->layers[static_cast<size_t>(i)];
            ly.kind = cfg.layer_types[static_cast<size_t>(i)];
            const std::string p = "model.layers." + std::to_string(i);
            auto nw = read_tensor_bf16(loader, p + ".norm.weight");
            ly.norm_w = upload_bytes(impl->device, nw.data(), nw.size() * sizeof(uint16_t));

            if (ly.kind == Dory2LayerType::Mlp) {
                ly.up_proj = load_metal_linear(impl->device, loader, cfg, p + ".mixer.up_proj", cfg.intermediate_size, H);
                ly.down_proj = load_metal_linear(impl->device, loader, cfg, p + ".mixer.down_proj", H, cfg.intermediate_size);
            } else if (ly.kind == Dory2LayerType::FullAttention) {
                const int q_dim = cfg.num_attention_heads * cfg.head_dim;
                const int kv_dim = cfg.num_key_value_heads * cfg.head_dim;
                ly.q_proj = load_metal_linear(impl->device, loader, cfg, p + ".mixer.q_proj", q_dim, H);
                ly.k_proj = load_metal_linear(impl->device, loader, cfg, p + ".mixer.k_proj", kv_dim, H);
                ly.v_proj = load_metal_linear(impl->device, loader, cfg, p + ".mixer.v_proj", kv_dim, H);
                ly.o_proj = load_metal_linear(impl->device, loader, cfg, p + ".mixer.o_proj", H, q_dim);
            } else {
                const int m = cfg.linear_num_householder;
                ly.z_proj = load_metal_linear(impl->device, loader, cfg, p + ".mixer.z_proj", cfg.value_dim(), H);
                ly.v_proj = load_metal_linear(impl->device, loader, cfg, p + ".mixer.v_proj", m * cfg.value_dim(), H);
                ly.k_proj = load_metal_linear(impl->device, loader, cfg, p + ".mixer.k_proj", m * cfg.key_dim(), H);
                ly.q_proj = load_metal_linear(impl->device, loader, cfg, p + ".mixer.q_proj", cfg.key_dim(), H);
                ly.b_proj = load_metal_linear(impl->device, loader, cfg, p + ".mixer.b_proj", m * cfg.linear_num_value_heads, H);
                ly.a_proj = load_metal_linear(impl->device, loader, cfg, p + ".mixer.a_proj", cfg.linear_num_value_heads, H);
                ly.out_proj = load_metal_linear(impl->device, loader, cfg, p + ".mixer.out_proj", H, cfg.value_dim());

                auto cw = read_tensor_bf16(loader, p + ".mixer.conv1d.weight");
                ly.conv1d_w = upload_bytes(impl->device, cw.data(), cw.size() * sizeof(uint16_t));
                auto alog = read_tensor_f32(loader, p + ".mixer.A_log");
                ly.A_log = upload_bytes(impl->device, alog.data(), alog.size() * sizeof(float));
                auto dtb = read_tensor_f32(loader, p + ".mixer.dt_bias");
                ly.dt_bias = upload_bytes(impl->device, dtb.data(), dtb.size() * sizeof(float));
                auto gnw = read_tensor_bf16(loader, p + ".mixer.norm.weight");
                ly.gdp_norm_w = upload_bytes(impl->device, gnw.data(), gnw.size() * sizeof(uint16_t));
            }

            if (cfg.is_conditioned_layer(i)) {
                ly.has_cond = true;
                const std::string lc = p + ".loop_conditioning";
                auto gw = read_linear_weight_f32(loader, cfg, lc + ".gamma_head.weight", H, C);
                auto gb = read_tensor_f32(loader, lc + ".gamma_head.bias");
                auto bw = read_linear_weight_f32(loader, cfg, lc + ".beta_head.weight", H, C);
                auto bb = read_tensor_f32(loader, lc + ".beta_head.bias");
                auto tw = read_linear_weight_f32(loader, cfg, lc + ".gate_head.weight", H, C);
                auto tb = read_tensor_f32(loader, lc + ".gate_head.bias");
                std::vector<float> agw, agb;
                if (R > 0) {
                    ly.adapter_down = load_metal_linear(impl->device, loader, cfg, lc + ".down_proj", R, H);
                    ly.adapter_up = load_metal_linear(impl->device, loader, cfg, lc + ".up_proj", H, R);
                    agw = read_linear_weight_f32(loader, cfg, lc + ".adapter_gate.weight", R, C);
                    agb = read_tensor_f32(loader, lc + ".adapter_gate.bias");
                }
                ly.cond_scale.resize(static_cast<size_t>(total_rows));
                ly.cond_shift.resize(static_cast<size_t>(total_rows));
                ly.cond_gate.resize(static_cast<size_t>(total_rows));
                ly.cond_adapter_gate.resize(static_cast<size_t>(total_rows));
                for (int row = 0; row < total_rows; ++row) {
                    const auto& cv = cond_vecs[static_cast<size_t>(row)];
                    ly.cond_scale[static_cast<size_t>(row)] = upload_bf16_vec(impl->device, cpu_linear_vec(cv, gw, &gb, H, C), 1.0f);
                    ly.cond_shift[static_cast<size_t>(row)] = upload_bf16_vec(impl->device, cpu_linear_vec(cv, bw, &bb, H, C), 0.0f);
                    ly.cond_gate[static_cast<size_t>(row)] = upload_bf16_vec(impl->device, cpu_linear_vec(cv, tw, &tb, H, C), 1.0f);
                    if (R > 0) {
                        ly.cond_adapter_gate[static_cast<size_t>(row)] = upload_bf16_vec(impl->device, cpu_linear_vec(cv, agw, &agb, R, C), 0.0f);
                    }
                }
            }
        }

        impl->kv_fp8 = kv_fp8;
        const int n_attn_c = cfg.num_full_attn_caches();
        const int n_lin_c = cfg.num_linear_attn_caches();
        const size_t kv_elem_bytes = kv_fp8 ? sizeof(uint8_t) : sizeof(uint16_t);
        const size_t pool_kv_bytes = static_cast<size_t>(num_kv_blocks) * 64u * cfg.num_key_value_heads * cfg.head_dim * kv_elem_bytes;
        const size_t pool_scale_bytes = static_cast<size_t>(num_kv_blocks) * 64u * cfg.num_key_value_heads * sizeof(float);
        const size_t conv_bytes = static_cast<size_t>(cfg.conv_dim()) * (cfg.linear_conv_kernel_dim - 1) * sizeof(uint16_t);
        const size_t ssm_bytes = static_cast<size_t>(cfg.linear_num_value_heads) * cfg.linear_value_head_dim * cfg.linear_key_head_dim * sizeof(float);
        impl->conv_state_bytes = conv_bytes;
        impl->ssm_state_bytes = ssm_bytes;
        impl->kv_bytes_total = static_cast<size_t>(n_attn_c) * 2u * (pool_kv_bytes + (kv_fp8 ? pool_scale_bytes : 0u));

        impl->k_pool.resize(static_cast<size_t>(n_attn_c));
        impl->v_pool.resize(static_cast<size_t>(n_attn_c));
        if (kv_fp8) {
            impl->k_scale_pool.resize(static_cast<size_t>(n_attn_c));
            impl->v_scale_pool.resize(static_cast<size_t>(n_attn_c));
        }
        for (int c = 0; c < n_attn_c; ++c) {
            impl->k_pool[static_cast<size_t>(c)] = make_buffer_uninit(impl->device, pool_kv_bytes);
            impl->v_pool[static_cast<size_t>(c)] = make_buffer_uninit(impl->device, pool_kv_bytes);
            if (kv_fp8) {
                impl->k_scale_pool[static_cast<size_t>(c)] = make_buffer_uninit(impl->device, pool_scale_bytes);
                impl->v_scale_pool[static_cast<size_t>(c)] = make_buffer_uninit(impl->device, pool_scale_bytes);
            }
        }

        impl->slots.resize(static_cast<size_t>(max_slots));
        for (int s = 0; s < max_slots; ++s) {
            SlotCache& sc = impl->slots[static_cast<size_t>(s)];
            sc.num_loops = default_num_loops();
            sc.block_table = make_buffer(impl->device, static_cast<size_t>(max_blocks_per_seq) * sizeof(int32_t));
            int32_t* bt_ptr = reinterpret_cast<int32_t*>([sc.block_table contents]);
            for (int b = 0; b < max_blocks_per_seq; ++b) bt_ptr[b] = s * max_blocks_per_seq + b;
            sc.conv_state.resize(static_cast<size_t>(n_lin_c));
            sc.ssm_state.resize(static_cast<size_t>(n_lin_c));
            for (int c = 0; c < n_lin_c; ++c) {
                sc.conv_state[static_cast<size_t>(c)] = make_buffer(impl->device, conv_bytes);
                sc.ssm_state[static_cast<size_t>(c)] = make_buffer(impl->device, ssm_bytes);
            }
        }

        if (self_spec) {
            impl->draft_backup_conv.resize(static_cast<size_t>(n_lin_c));
            impl->draft_backup_ssm.resize(static_cast<size_t>(n_lin_c));
            impl->verify_conv_ckpt.resize(static_cast<size_t>(n_lin_c));
            impl->verify_ssm_ckpt.resize(static_cast<size_t>(n_lin_c));
            for (int c = 0; c < n_lin_c; ++c) {
                impl->draft_backup_conv[static_cast<size_t>(c)] = make_buffer_uninit(impl->device, conv_bytes);
                impl->draft_backup_ssm[static_cast<size_t>(c)] = make_buffer_uninit(impl->device, ssm_bytes);
                impl->verify_conv_ckpt[static_cast<size_t>(c)] = make_buffer_uninit(
                    impl->device, static_cast<size_t>(Impl::kMaxSelfSpecDraft) * conv_bytes);
                impl->verify_ssm_ckpt[static_cast<size_t>(c)] = make_buffer_uninit(
                    impl->device, static_cast<size_t>(Impl::kMaxSelfSpecDraft) * ssm_bytes);
            }
            impl->verify_logits_buf = make_buffer_uninit(
                impl->device, static_cast<size_t>(Impl::kMaxSelfSpecDraft + 1) * cfg.vocab_size * sizeof(float));
            impl->verify_out_ids_buf = make_buffer(
                impl->device, static_cast<size_t>(Impl::kMaxSelfSpecDraft + 1) * sizeof(int32_t));
        }

        const size_t Tmax = static_cast<size_t>(max_chunk);
        impl->dummy_buf = make_buffer(impl->device, 64);
        impl->ids_buf = make_buffer(impl->device, Tmax * sizeof(int32_t));
        impl->out_id_buf = make_buffer(impl->device, 16);
        impl->h_buf = make_buffer(impl->device, Tmax * H * sizeof(uint16_t));
        impl->input_h_buf = make_buffer(impl->device, Tmax * H * sizeof(uint16_t));
        impl->state_buf = make_buffer(impl->device, Tmax * H * sizeof(uint16_t));
        impl->loop_in_buf = make_buffer(impl->device, Tmax * H * sizeof(uint16_t));
        impl->norm_buf = make_buffer(impl->device, Tmax * H * sizeof(uint16_t));
        impl->adapter_buf = make_buffer(impl->device, Tmax * std::max(1, R) * sizeof(uint16_t));
        impl->branch_buf = make_buffer(impl->device, Tmax * H * sizeof(uint16_t));
        impl->mlp_up_buf = make_buffer(impl->device, Tmax * cfg.intermediate_size * sizeof(uint16_t));
        impl->attn_q_buf = make_buffer(impl->device, Tmax * cfg.num_attention_heads * cfg.head_dim * sizeof(uint16_t));
        impl->attn_k_buf = make_buffer(impl->device, Tmax * cfg.num_key_value_heads * cfg.head_dim * sizeof(uint16_t));
        impl->attn_v_buf = make_buffer(impl->device, Tmax * cfg.num_key_value_heads * cfg.head_dim * sizeof(uint16_t));
        impl->attn_o_buf = make_buffer(impl->device, Tmax * cfg.num_attention_heads * cfg.head_dim * sizeof(uint16_t));
        impl->attn_split_o_buf = make_buffer_uninit(
            impl->device, static_cast<size_t>(Impl::kMaxSplitKT) * cfg.num_attention_heads * Impl::kMaxAttnSplits * cfg.head_dim * sizeof(float));
        impl->attn_split_ml_buf = make_buffer_uninit(
            impl->device, static_cast<size_t>(Impl::kMaxSplitKT) * cfg.num_attention_heads * Impl::kMaxAttnSplits * 2u * sizeof(float));
        impl->gdp_z_buf = make_buffer(impl->device, Tmax * cfg.value_dim() * sizeof(uint16_t));
        impl->gdp_v_buf = make_buffer(impl->device, Tmax * cfg.linear_num_householder * cfg.value_dim() * sizeof(uint16_t));
        impl->gdp_k_buf = make_buffer(impl->device, Tmax * cfg.linear_num_householder * cfg.key_dim() * sizeof(uint16_t));
        impl->gdp_q_buf = make_buffer(impl->device, Tmax * cfg.key_dim() * sizeof(uint16_t));
        impl->gdp_b_buf = make_buffer(impl->device, Tmax * cfg.linear_num_householder * cfg.linear_num_value_heads * sizeof(uint16_t));
        impl->gdp_a_buf = make_buffer(impl->device, Tmax * cfg.linear_num_value_heads * sizeof(uint16_t));
        impl->gdp_mixed_buf = make_buffer(impl->device, Tmax * cfg.conv_dim() * sizeof(uint16_t));
        impl->gdp_conv_buf = make_buffer(impl->device, Tmax * cfg.conv_dim() * sizeof(uint16_t));
        impl->gdp_core_buf = make_buffer(impl->device, Tmax * cfg.value_dim() * sizeof(uint16_t));
        impl->gdp_norm_buf = make_buffer(impl->device, Tmax * cfg.value_dim() * sizeof(uint16_t));
        if (impl->p_gdp_wy_prep != nil && impl->p_gdp_wy_scan != nil && impl->p_gdp_wy_out != nil &&
            cfg.linear_num_householder == 3 && cfg.linear_key_head_dim == 64 && cfg.linear_value_head_dim == 32) {
            const uint32_t max_ch = static_cast<uint32_t>((Tmax + 15u) / 16u);
            impl->gdp_wy_max_chunks = max_ch;
            impl->gdp_wy_u_buf = make_buffer_uninit(impl->device, size_t(max_ch) * cfg.linear_num_value_heads * 48u * 32u * sizeof(uint16_t));
            impl->gdp_wy_w_buf = make_buffer_uninit(impl->device, size_t(max_ch) * cfg.linear_num_value_heads * 48u * 64u * sizeof(uint16_t));
            impl->gdp_wy_k_buf = make_buffer_uninit(impl->device, size_t(max_ch) * cfg.linear_num_key_heads * 48u * 64u * sizeof(uint16_t));
            impl->gdp_wy_g_buf = make_buffer_uninit(impl->device, size_t(max_ch) * cfg.linear_num_value_heads * 16u * sizeof(float));
            impl->gdp_wy_s_buf = make_buffer_uninit(impl->device, size_t(max_ch) * cfg.linear_num_value_heads * 32u * 64u * sizeof(uint16_t));
        }
        impl->logits_buf = make_buffer(impl->device, static_cast<size_t>(cfg.vocab_size) * sizeof(float));
    }

    model_load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    fprintf(stderr, "[warpgrid] Loaded Dory2.0-4B (Metal) in %.2fs: layers=%d (%d+%d+%d) loops=%d kv_mode=%s kv_dtype=%s caches=(attn:%d,gdp:%d) slots=%d max_seq=%d quant=%s\n",
            model_load_s, cfg.num_hidden_layers, cfg.n_input_layers, cfg.n_recurrent_layers, cfg.n_output_layers,
            default_num_loops(),
            cfg.kv_cache_mode == Dory2KvCacheMode::PerLoop ? "per_loop" : "last_loop",
            kv_fp8 ? "fp8" : "bf16",
            cfg.num_full_attn_caches(), cfg.num_linear_attn_caches(),
            max_slots, max_seq_len,
            cfg.has_per_tensor_quantization ? "nvfp4+mxfp8" : "bf16");
}

void Dory2Model::fill_runtime_profile(RuntimeProfile& p) const {
    if (!impl) return;
    cfg.fill_runtime_profile(
        p, impl->kv_bytes_total, model_load_s,
        impl->gpu_name, impl->vram_total_mib, impl->unified_memory,
        num_snapshots, impl->kv_fp8);
}

void Dory2Model::reset_cache(int slot_id) {
    if (slot_id < 0 || slot_id >= static_cast<int>(impl->slots.size())) return;
    SlotCache& sc = impl->slots[static_cast<size_t>(slot_id)];
    for (auto& b : sc.conv_state) std::memset([b contents], 0, [b length]);
    for (auto& b : sc.ssm_state) std::memset([b contents], 0, [b length]);
}

void Dory2Model::set_slot_block_table(int slot_id, const int32_t* blocks, int num_blocks) {
    if (slot_id < 0 || slot_id >= static_cast<int>(impl->slots.size()) || !blocks || num_blocks <= 0) return;
    int n = std::min(num_blocks, max_blocks_per_seq);
    std::memcpy([impl->slots[static_cast<size_t>(slot_id)].block_table contents], blocks,
                static_cast<size_t>(n) * sizeof(int32_t));
}

void Dory2Model::rollback_conv_states(int accepted_len, int slot_id) {
    if (!self_spec || slot_id < 0 || slot_id >= static_cast<int>(impl->slots.size())) return;
    if (accepted_len <= 0 || accepted_len >= impl->last_verify_T) return;
    const int ck_idx = accepted_len - 1;
    SlotCache& sc = impl->slots[static_cast<size_t>(slot_id)];
    const int K = std::clamp(impl->last_verify_K, 1, cfg.n_recurrent_loops);
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [impl->queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        const size_t c_off = static_cast<size_t>(ck_idx) * impl->conv_state_bytes;
        const size_t s_off = static_cast<size_t>(ck_idx) * impl->ssm_state_bytes;
        for (int i = 0; i < cfg.num_hidden_layers; ++i) {
            if (cfg.layer_types[static_cast<size_t>(i)] != Dory2LayerType::LinearAttention) continue;
            const int loops = (i >= cfg.n_input_layers && i < cfg.n_input_layers + cfg.n_recurrent_layers) ? K : 1;
            for (int lp = 0; lp < loops; ++lp) {
                const int cidx = cfg.linear_cache_index(i, lp);
                [blit copyFromBuffer:impl->verify_conv_ckpt[static_cast<size_t>(cidx)] sourceOffset:c_off
                            toBuffer:sc.conv_state[static_cast<size_t>(cidx)] destinationOffset:0
                                size:impl->conv_state_bytes];
                [blit copyFromBuffer:impl->verify_ssm_ckpt[static_cast<size_t>(cidx)] sourceOffset:s_off
                            toBuffer:sc.ssm_state[static_cast<size_t>(cidx)] destinationOffset:0
                                size:impl->ssm_state_bytes];
            }
        }
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
}

int Dory2Model::draft_tokens_adaptive(
    int32_t anchor_tok, int anchor_pos, int max_draft, int32_t* h_out_drafts, int slot_id) {
    if (!self_spec || !h_out_drafts || max_draft <= 0) return 0;
    if (slot_id < 0 || slot_id >= static_cast<int>(impl->slots.size())) return 0;
    SlotCache& sc = impl->slots[static_cast<size_t>(slot_id)];
    if (sc.num_loops <= 1) return 0;
    const int k = std::min(max_draft, Impl::kMaxSelfSpecDraft);
    if (anchor_pos + k >= max_seq_len) return 0;

    @autoreleasepool {
        *reinterpret_cast<int32_t*>([impl->ids_buf contents]) = anchor_tok;
        id<MTLCommandBuffer> cb = [impl->queue commandBuffer];
        id<MTLBlitCommandEncoder> blit_save = [cb blitCommandEncoder];
        for (int i = 0; i < cfg.num_hidden_layers; ++i) {
            if (cfg.layer_types[static_cast<size_t>(i)] != Dory2LayerType::LinearAttention) continue;
            const int cidx = cfg.linear_cache_index(i, 0);
            [blit_save copyFromBuffer:sc.conv_state[static_cast<size_t>(cidx)] sourceOffset:0
                             toBuffer:impl->draft_backup_conv[static_cast<size_t>(cidx)] destinationOffset:0
                                 size:impl->conv_state_bytes];
            [blit_save copyFromBuffer:sc.ssm_state[static_cast<size_t>(cidx)] sourceOffset:0
                             toBuffer:impl->draft_backup_ssm[static_cast<size_t>(cidx)] destinationOffset:0
                                 size:impl->ssm_state_bytes];
        }
        [blit_save endEncoding];

        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        for (int j = 0; j < k; ++j) {
            id<MTLBuffer> src_id = (j == 0) ? impl->ids_buf : impl->verify_out_ids_buf;
            size_t src_off = (j == 0) ? 0u : (static_cast<size_t>(j - 1) * sizeof(int32_t));
            impl->encode_forward_pass(
                enc, cfg, src_id, src_off, 1, anchor_pos + j, slot_id, max_seq_len, 1,
                false, true, false, false, impl->logits_buf, impl->verify_out_ids_buf,
                static_cast<size_t>(j) * sizeof(int32_t));
        }
        [enc endEncoding];

        id<MTLBlitCommandEncoder> blit_rest = [cb blitCommandEncoder];
        for (int i = 0; i < cfg.num_hidden_layers; ++i) {
            if (cfg.layer_types[static_cast<size_t>(i)] != Dory2LayerType::LinearAttention) continue;
            const int cidx = cfg.linear_cache_index(i, 0);
            [blit_rest copyFromBuffer:impl->draft_backup_conv[static_cast<size_t>(cidx)] sourceOffset:0
                             toBuffer:sc.conv_state[static_cast<size_t>(cidx)] destinationOffset:0
                                 size:impl->conv_state_bytes];
            [blit_rest copyFromBuffer:impl->draft_backup_ssm[static_cast<size_t>(cidx)] sourceOffset:0
                             toBuffer:sc.ssm_state[static_cast<size_t>(cidx)] destinationOffset:0
                                 size:impl->ssm_state_bytes];
        }
        [blit_rest endEncoding];

        [cb commit];
        [cb waitUntilCompleted];
        if ([cb status] == MTLCommandBufferStatusError) {
            std::string msg = [[cb error].localizedDescription UTF8String];
            throw std::runtime_error("Metal Dory2 self-spec draft failed: " + msg);
        }
    }

    std::memcpy(h_out_drafts, [impl->verify_out_ids_buf contents], static_cast<size_t>(k) * sizeof(int32_t));
    return k;
}

void Dory2Model::forward_verify_greedy(
    const int32_t* h_tokens, int T, int start_pos, int32_t* h_out_tokens, int slot_id) {
    if (T <= 0 || !h_tokens || !h_out_tokens) return;
    if (T == 1) {
        h_out_tokens[0] = forward_and_greedy(h_tokens, 1, start_pos, slot_id);
        impl->last_verify_T = 1;
        impl->last_verify_K = impl->slots[static_cast<size_t>(slot_id)].num_loops;
        return;
    }
    const int K = impl->slots[static_cast<size_t>(slot_id)].num_loops;
    impl->last_verify_T = T;
    impl->last_verify_K = K;
    @autoreleasepool {
        std::memcpy([impl->ids_buf contents], h_tokens, static_cast<size_t>(T) * sizeof(int32_t));
        id<MTLCommandBuffer> cb = [impl->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        impl->encode_forward_pass(
            enc, cfg, impl->ids_buf, 0, T, start_pos, slot_id, max_seq_len, K,
            false, true, true, true, impl->verify_logits_buf, impl->verify_out_ids_buf, 0);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if ([cb status] == MTLCommandBufferStatusError) {
            std::string msg = [[cb error].localizedDescription UTF8String];
            throw std::runtime_error("Metal Dory2 self-spec verify failed: " + msg);
        }
    }
    std::memcpy(h_out_tokens, [impl->verify_out_ids_buf contents], static_cast<size_t>(T) * sizeof(int32_t));
}

SpecVerifyResult Dory2Model::forward_verify_sampled(
    const int32_t* h_tokens, int T, int start_pos,
    float temperature, float top_p, std::mt19937& rng,
    const ThinkingBudgetTracker* think_tracker, int top_k,
    const std::vector<std::vector<std::pair<double, int32_t>>>* draft_q,
    float min_p, const DryRepetitionTracker* dry_tracker, int slot_id) {
    SpecVerifyResult res{};
    if (T <= 0 || !h_tokens) return res;
    const int K = impl->slots[static_cast<size_t>(slot_id)].num_loops;
    impl->last_verify_T = T;
    impl->last_verify_K = K;
    @autoreleasepool {
        std::memcpy([impl->ids_buf contents], h_tokens, static_cast<size_t>(T) * sizeof(int32_t));
        id<MTLCommandBuffer> cb = [impl->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        impl->encode_forward_pass(
            enc, cfg, impl->ids_buf, 0, T, start_pos, slot_id, max_seq_len, K,
            true, false, true, true, impl->verify_logits_buf, impl->verify_out_ids_buf, 0);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if ([cb status] == MTLCommandBufferStatusError) {
            std::string msg = [[cb error].localizedDescription UTF8String];
            throw std::runtime_error("Metal Dory2 self-spec sampled verify failed: " + msg);
        }
    }
    const float* all_logits = reinterpret_cast<const float*>([impl->verify_logits_buf contents]);
    const int V = cfg.vocab_size;
    std::vector<float> row(static_cast<size_t>(V));
    ThinkingBudgetTracker local_think;
    const bool use_think = (think_tracker != nullptr);
    if (use_think) local_think = *think_tracker;
    int acc = 0;
    for (int i = 0; i < T - 1; ++i) {
        std::memcpy(row.data(), all_logits + static_cast<size_t>(i) * V, static_cast<size_t>(V) * sizeof(float));
        int32_t bias_tok = -1;
        float bias = 0.0f;
        if (use_think) {
            bias_tok = local_think.end_message_id;
            bias = local_think.end_message_bias();
        }
        std::vector<std::pair<int32_t, float>> penalties;
        if (dry_tracker && dry_tracker->enabled()) {
            dry_tracker->compute_penalties(h_tokens + 1, i, penalties);
        }
        const int32_t sampled = (temperature > 0.0f || bias_tok >= 0 || !penalties.empty())
            ? sample_token(row.data(), V, temperature, top_p, rng, 0.0f, bias_tok, bias, top_k, min_p,
                           penalties.empty() ? nullptr : &penalties)
            : argmax_token(row.data(), V);
        if (sampled == h_tokens[i + 1]) {
            acc++;
            if (use_think) local_think.on_token(sampled);
        } else {
            res.accepted = acc;
            res.next_token = sampled;
            return res;
        }
    }
    std::memcpy(row.data(), all_logits + static_cast<size_t>(T - 1) * V, static_cast<size_t>(V) * sizeof(float));
    int32_t bias_tok = -1;
    float bias = 0.0f;
    if (use_think) {
        bias_tok = local_think.end_message_id;
        bias = local_think.end_message_bias();
    }
    std::vector<std::pair<int32_t, float>> penalties;
    if (dry_tracker && dry_tracker->enabled()) {
        dry_tracker->compute_penalties(h_tokens + 1, T - 1, penalties);
    }
    res.accepted = acc;
    res.next_token = (temperature > 0.0f || bias_tok >= 0 || !penalties.empty())
        ? sample_token(row.data(), V, temperature, top_p, rng, 0.0f, bias_tok, bias, top_k, min_p,
                       penalties.empty() ? nullptr : &penalties)
        : argmax_token(row.data(), V);
    return res;
}

void Dory2Model::save_boundary_snapshot(int slot_id, int snap_id) {
    if (slot_id < 0 || slot_id >= static_cast<int>(impl->slots.size()) || snap_id < 0) return;
    if (snap_id >= static_cast<int>(impl->snapshots.size())) {
        impl->snapshots.resize(static_cast<size_t>(snap_id + 1));
    }
    const SlotCache& sc = impl->slots[static_cast<size_t>(slot_id)];
    SnapshotState& dst = impl->snapshots[static_cast<size_t>(snap_id)];
    dst.conv_bytes.resize(sc.conv_state.size());
    dst.ssm_bytes.resize(sc.ssm_state.size());
    for (size_t i = 0; i < sc.conv_state.size(); ++i) {
        size_t len = [sc.conv_state[i] length];
        dst.conv_bytes[i].resize(len);
        std::memcpy(dst.conv_bytes[i].data(), [sc.conv_state[i] contents], len);
    }
    for (size_t i = 0; i < sc.ssm_state.size(); ++i) {
        size_t len = [sc.ssm_state[i] length];
        dst.ssm_bytes[i].resize(len);
        std::memcpy(dst.ssm_bytes[i].data(), [sc.ssm_state[i] contents], len);
    }
    dst.valid = true;
}

void Dory2Model::restore_boundary_snapshot(int slot_id, int snap_id) {
    if (slot_id < 0 || slot_id >= static_cast<int>(impl->slots.size())) return;
    if (snap_id < 0 || snap_id >= static_cast<int>(impl->snapshots.size())) return;
    const SnapshotState& src = impl->snapshots[static_cast<size_t>(snap_id)];
    if (!src.valid) return;
    SlotCache& sc = impl->slots[static_cast<size_t>(slot_id)];
    for (size_t i = 0; i < sc.conv_state.size() && i < src.conv_bytes.size(); ++i) {
        std::memcpy([sc.conv_state[i] contents], src.conv_bytes[i].data(), src.conv_bytes[i].size());
    }
    for (size_t i = 0; i < sc.ssm_state.size() && i < src.ssm_bytes.size(); ++i) {
        std::memcpy([sc.ssm_state[i] contents], src.ssm_bytes[i].data(), src.ssm_bytes[i].size());
    }
}

int32_t Dory2Model::forward_and_greedy(const int32_t* h_tokens, int T, int start_pos, int slot_id) {
    if (T <= 0) return 0;
    int pos = start_pos;
    int off = 0;
    while (off < T) {
        const int n = std::min(max_chunk, T - off);
        const bool is_last = (off + n == T);
        impl->run_forward_chunk(cfg, h_tokens + off, n, pos, slot_id, max_seq_len, false, is_last);
        off += n;
        pos += n;
    }
    return *reinterpret_cast<const int32_t*>([impl->out_id_buf contents]);
}

void Dory2Model::forward_logits(const int32_t* h_tokens, int T, int start_pos, std::vector<float>& h_logits, int slot_id) {
    h_logits.resize(static_cast<size_t>(cfg.vocab_size));
    if (T <= 0) {
        std::fill(h_logits.begin(), h_logits.end(), 0.0f);
        return;
    }
    int pos = start_pos;
    int off = 0;
    while (off < T) {
        const int n = std::min(max_chunk, T - off);
        const bool is_last = (off + n == T);
        impl->run_forward_chunk(cfg, h_tokens + off, n, pos, slot_id, max_seq_len, is_last, false);
        off += n;
        pos += n;
    }
    std::memcpy(h_logits.data(), [impl->logits_buf contents], static_cast<size_t>(cfg.vocab_size) * sizeof(float));
}

void Dory2Model::forward_batch_decode_greedy(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
    int B, int32_t* h_out_tokens) {
    for (int b = 0; b < B; ++b) {
        h_out_tokens[b] = forward_and_greedy(h_tokens + b, 1, h_positions[b], h_slots[b]);
    }
}

void Dory2Model::forward_batch_decode_logits(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
    int B, std::vector<float>& h_logits_flat) {
    h_logits_flat.resize(static_cast<size_t>(B) * cfg.vocab_size);
    std::vector<float> row;
    for (int b = 0; b < B; ++b) {
        forward_logits(h_tokens + b, 1, h_positions[b], row, h_slots[b]);
        std::memcpy(h_logits_flat.data() + static_cast<size_t>(b) * cfg.vocab_size,
                    row.data(), static_cast<size_t>(cfg.vocab_size) * sizeof(float));
    }
}

void Dory2Model::forward_batch_decode_sampled(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions, int B,
    const float* temps, const float* top_ps, std::mt19937* const* rngs,
    const ThinkingBudgetTracker* const* think_trackers, int32_t* h_out_tokens,
    const int* top_ks, const float* min_ps,
    const DryRepetitionTracker* const* dry_trackers) {
    std::vector<float> logits;
    for (int b = 0; b < B; ++b) {
        forward_logits(h_tokens + b, 1, h_positions[b], logits, h_slots[b]);
        int32_t bias_tok = -1;
        float bias = 0.0f;
        if (think_trackers && think_trackers[b]) {
            bias_tok = think_trackers[b]->end_message_id;
            bias = think_trackers[b]->end_message_bias();
        }
        std::vector<std::pair<int32_t, float>> penalties;
        if (dry_trackers && dry_trackers[b] && dry_trackers[b]->enabled()) {
            dry_trackers[b]->compute_penalties(nullptr, 0, penalties);
        }
        const float temp = temps ? temps[b] : 0.0f;
        const float tp = top_ps ? top_ps[b] : 1.0f;
        const int tk = top_ks ? top_ks[b] : 0;
        const float mp = min_ps ? min_ps[b] : 0.0f;
        h_out_tokens[b] = ((temp > 0.0f || bias_tok >= 0 || !penalties.empty()) && rngs && rngs[b])
            ? sample_token(logits.data(), cfg.vocab_size, temp, tp, *rngs[b], 0.0f, bias_tok, bias, tk, mp,
                           penalties.empty() ? nullptr : &penalties)
            : argmax_token(logits.data(), static_cast<int>(logits.size()));
    }
}

}
