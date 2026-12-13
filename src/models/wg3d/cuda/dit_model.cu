#include "dit_model.hpp"
#include "kernels.cuh"
#include <cuda_fp8.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace wg3d::cuda {

namespace {

#define WG3D_CUDA_CHECK(expr)                                                                    \
    do {                                                                                         \
        cudaError_t _err = (expr);                                                               \
        if (_err != cudaSuccess) {                                                               \
            throw std::runtime_error(std::string("wg3d CUDA error at ") + __FILE__ + ":" +       \
                                     std::to_string(__LINE__) + ": " +                           \
                                     cudaGetErrorString(_err));                                  \
        }                                                                                        \
    } while (0)

#define WG3D_CUBLAS_CHECK(expr)                                                                  \
    do {                                                                                         \
        cublasStatus_t _st = (expr);                                                             \
        if (_st != CUBLAS_STATUS_SUCCESS) {                                                      \
            throw std::runtime_error(std::string("wg3d cuBLAS error at ") + __FILE__ + ":" +     \
                                     std::to_string(__LINE__) + ": code " +                      \
                                     std::to_string((int)_st));                                  \
        }                                                                                        \
    } while (0)

inline size_t align_up(size_t x, size_t align = 256u) {
    return (x + align - 1u) & ~(align - 1u);
}

inline int align_up_int(int x, int align = 16) {
    return ((x + align - 1) / align) * align;
}

float* upload_f32_vec(const GgufModel& m, const std::string& name, size_t& vram_counter) {
    std::vector<float> tmp;
    m.load_tensor_f32(name, tmp);
    float* ptr = nullptr;
    size_t nb = tmp.size() * sizeof(float);
    WG3D_CUDA_CHECK(cudaMalloc(&ptr, nb));
    WG3D_CUDA_CHECK(cudaMemcpy(ptr, tmp.data(), nb, cudaMemcpyHostToDevice));
    vram_counter += nb;
    return ptr;
}

float* try_upload_f32_vec(const GgufModel& m, const std::string& name, size_t& vram_counter) {
    if (!m.has_tensor(name)) return nullptr;
    return upload_f32_vec(m, name, vram_counter);
}

// Compute exact amax of a GGUF weight tensor on host for FP8 E4M3 scaling.
float compute_tensor_amax(const TensorView& tv) {
    float amax = 0.0f;
    switch (tv.type) {
        case ink::GgmlType::BF16: {
            const uint16_t* p = reinterpret_cast<const uint16_t*>(tv.data);
            for (uint64_t i = 0; i < tv.numel; ++i) {
                float v = std::fabs(bf16_bits_to_f32(p[i]));
                if (v > amax) amax = v;
            }
            break;
        }
        case ink::GgmlType::F16: {
            const uint16_t* p = reinterpret_cast<const uint16_t*>(tv.data);
            for (uint64_t i = 0; i < tv.numel; ++i) {
                float v = std::fabs(f16_bits_to_f32(p[i]));
                if (v > amax) amax = v;
            }
            break;
        }
        case ink::GgmlType::F32: {
            const float* p = reinterpret_cast<const float*>(tv.data);
            for (uint64_t i = 0; i < tv.numel; ++i) {
                float v = std::fabs(p[i]);
                if (v > amax) amax = v;
            }
            break;
        }
        case ink::GgmlType::Q4_0: {
            const size_t nb = (size_t)(tv.numel / 32u);
            for (size_t b = 0; b < nb; ++b) {
                const uint8_t* blk = tv.data + b * 18u;
                uint16_t db = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
                float d = std::fabs(f16_bits_to_f32(db));
                if (d * 8.0f <= amax) continue;  // fast skip
                for (int j = 0; j < 16; ++j) {
                    uint8_t q = blk[2 + j];
                    int a = std::abs((int)(q & 0x0Fu) - 8);
                    int hi = std::abs((int)(q >> 4) - 8);
                    float m = (float)std::max(a, hi) * d;
                    if (m > amax) amax = m;
                }
            }
            break;
        }
        case ink::GgmlType::Q8_0: {
            const size_t nb = (size_t)(tv.numel / 32u);
            for (size_t b = 0; b < nb; ++b) {
                const uint8_t* blk = tv.data + b * 34u;
                uint16_t db = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
                float d = std::fabs(f16_bits_to_f32(db));
                if (d * 128.0f <= amax) continue;
                const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
                for (int j = 0; j < 32; ++j) {
                    float m = (float)std::abs((int)qs[j]) * d;
                    if (m > amax) amax = m;
                }
            }
            break;
        }
        default:
            break;
    }
    return amax;
}

void quantize_tensor_to_fp8_host(const TensorView& tv, uint8_t* dst, float inv_scale) {
    if (tv.type == ink::GgmlType::BF16) {
        const uint16_t* p = reinterpret_cast<const uint16_t*>(tv.data);
        for (uint64_t i = 0; i < tv.numel; ++i) {
            float v = bf16_bits_to_f32(p[i]) * inv_scale;
            dst[i] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3));
        }
    } else if (tv.type == ink::GgmlType::F16) {
        const uint16_t* p = reinterpret_cast<const uint16_t*>(tv.data);
        for (uint64_t i = 0; i < tv.numel; ++i) {
            float v = f16_bits_to_f32(p[i]) * inv_scale;
            dst[i] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3));
        }
    } else if (tv.type == ink::GgmlType::F32) {
        const float* p = reinterpret_cast<const float*>(tv.data);
        for (uint64_t i = 0; i < tv.numel; ++i) {
            float v = p[i] * inv_scale;
            dst[i] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3));
        }
    } else {
        throw std::runtime_error("wg3d: quantize_tensor_to_fp8_host unsupported type");
    }
}

}  // namespace

DiTModel::~DiTModel() {
    unload();
}

void DiTModel::free_activation_buffers() {
    auto freep = [](auto*& p) {
        if (p) {
            cudaFree(p);
            p = nullptr;
        }
    };
    freep(d_rope_cos_);
    freep(d_rope_sin_);
    freep(d_xt_);
    freep(d_out_);
    freep(d_tfreq_);
    freep(d_te_);
    freep(d_te2_);
    freep(d_mod_);
    freep(d_mb_);
    freep(d_h_);
    freep(d_h_ln_f32_);
    freep(d_hh_bf16_);
    freep(d_cond_f32_);
    freep(d_cond_bf16_);
    freep(d_proj_f32_);
    freep(d_proj_out_f32_);
    freep(d_qkv_bf16_);
    freep(d_q_bf16_);
    freep(d_k_bf16_);
    freep(d_v_bf16_);
    freep(d_kv_cross_);
    freep(d_attn_out_);
    freep(d_sub_bf16_);
    freep(d_mlp_mid_);
    freep(d_x_fp8_scratch_);
    freep(d_q_f32_);
    freep(d_k_f32_);
    freep(d_v_f32_);
    L_ = 0;
    L_pad_ = 0;
    Lc_ = 0;
    stats_.activation_vram_bytes = 0;
}

void DiTModel::unload() {
    if (compute_stream_) cudaStreamSynchronize(compute_stream_);
    if (copy_stream_) cudaStreamSynchronize(copy_stream_);

    free_activation_buffers();

    auto freep = [](auto*& p) {
        if (p) {
            cudaFree(p);
            p = nullptr;
        }
    };
    freep(d_in_w_);
    freep(d_in_b_);
    freep(d_t0_w_);
    freep(d_t0_b_);
    freep(d_t2_w_);
    freep(d_t2_b_);
    freep(d_mod_w_);
    freep(d_mod_b_);
    freep(d_out_w_);
    freep(d_out_b_);
    freep(d_w_bf16_scratch_);
    freep(d_w_fp8_scratch_);
    freep(d_w_f32_scratch_);
    freep(d_fp8_w_scales_);
    freep(d_act_amax_scale_);
    freep(d_lt_workspace_);
    lt_workspace_bytes_ = 0;
    fp8_algo_cache_.clear();

    for (int i = 0; i < 2; ++i) {
        freep(d_stream_banks_[i]);
        if (bank_ready_[i]) { cudaEventDestroy(bank_ready_[i]); bank_ready_[i] = nullptr; }
        if (bank_consumed_[i]) { cudaEventDestroy(bank_consumed_[i]); bank_consumed_[i] = nullptr; }
    }

    for (auto& b : blocks_) {
        freep(b.d_modulation);
        freep(b.d_norm2_w);
        freep(b.d_norm2_b);
        freep(b.d_self_qkv_b);
        freep(b.d_self_out_b);
        freep(b.d_self_q_gamma);
        freep(b.d_self_k_gamma);
        freep(b.d_cross_q_b);
        freep(b.d_cross_kv_b);
        freep(b.d_cross_out_b);
        freep(b.d_cross_q_gamma);
        freep(b.d_cross_k_gamma);
        freep(b.d_proj_b);
        freep(b.d_mlp0_b);
        freep(b.d_mlp2_b);
        freep(b.d_resident_blob);
        if (b.h_pinned_blob) {
            cudaFreeHost(b.h_pinned_blob);
            b.h_pinned_blob = nullptr;
        }
    }
    blocks_.clear();

    if (fp8_desc_) { cublasLtMatmulDescDestroy(fp8_desc_); fp8_desc_ = nullptr; }
    if (cublas_lt_) { cublasLtDestroy(cublas_lt_); cublas_lt_ = nullptr; }
    if (cublas_) { cublasDestroy(cublas_); cublas_ = nullptr; }
    if (compute_stream_) { cudaStreamDestroy(compute_stream_); compute_stream_ = nullptr; }
    if (copy_stream_) { cudaStreamDestroy(copy_stream_); copy_stream_ = nullptr; }

    stats_ = DiTStats{};
    max_block_bytes_ = 0;
}

void DiTModel::load(const std::string& gguf_path, const DiTLoadOptions& opts) {
    unload();

    GgufModel gm;
    gm.open(gguf_path, /*random_access=*/false);
    cfg_ = gm.infer_dit_config();
    if (cfg_.head_dim != 128) {
        throw std::runtime_error("wg3d: currently supports head_dim == 128, got " +
                                 std::to_string(cfg_.head_dim));
    }

    WG3D_CUDA_CHECK(cudaStreamCreateWithFlags(&compute_stream_, cudaStreamNonBlocking));
    WG3D_CUDA_CHECK(cudaStreamCreateWithFlags(&copy_stream_, cudaStreamNonBlocking));
    WG3D_CUBLAS_CHECK(cublasCreate(&cublas_));
    WG3D_CUBLAS_CHECK(cublasSetStream(cublas_, compute_stream_));
    WG3D_CUBLAS_CHECK(cublasSetMathMode(cublas_, CUBLAS_DEFAULT_MATH));

    const bool want_fp8 = (opts.precision == PrecisionMode::MixedFP8);
    if (want_fp8) {
        WG3D_CUBLAS_CHECK(cublasLtCreate(&cublas_lt_));
        WG3D_CUBLAS_CHECK(cublasLtMatmulDescCreate(&fp8_desc_, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        cublasOperation_t transA = CUBLAS_OP_T;
        cublasOperation_t transB = CUBLAS_OP_N;
        int8_t fast_accum = 1;
        WG3D_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
            fp8_desc_, CUBLASLT_MATMUL_DESC_TRANSA, &transA, sizeof(transA)));
        WG3D_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
            fp8_desc_, CUBLASLT_MATMUL_DESC_TRANSB, &transB, sizeof(transB)));
        WG3D_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
            fp8_desc_, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast_accum, sizeof(fast_accum)));
        lt_workspace_bytes_ = 32ull * 1024ull * 1024ull;
        WG3D_CUDA_CHECK(cudaMalloc(&d_lt_workspace_, lt_workspace_bytes_));
    }

    size_t vram_bytes = lt_workspace_bytes_;
    size_t pinned_bytes = 0;

    // 1. Upload non-block control weights in exact FP32 (tiny: ~28 MiB total)
    d_in_w_  = upload_f32_vec(gm, "input_layer.weight", vram_bytes);
    d_in_b_  = try_upload_f32_vec(gm, "input_layer.bias", vram_bytes);
    d_t0_w_  = upload_f32_vec(gm, "t_embedder.mlp.0.weight", vram_bytes);
    d_t0_b_  = try_upload_f32_vec(gm, "t_embedder.mlp.0.bias", vram_bytes);
    d_t2_w_  = upload_f32_vec(gm, "t_embedder.mlp.2.weight", vram_bytes);
    d_t2_b_  = try_upload_f32_vec(gm, "t_embedder.mlp.2.bias", vram_bytes);
    d_mod_w_ = upload_f32_vec(gm, "adaLN_modulation.1.weight", vram_bytes);
    d_mod_b_ = try_upload_f32_vec(gm, "adaLN_modulation.1.bias", vram_bytes);
    d_out_w_ = upload_f32_vec(gm, "out_layer.weight", vram_bytes);
    d_out_b_ = try_upload_f32_vec(gm, "out_layer.bias", vram_bytes);

    // 2. Plan packed block layouts (Facial-fidelity policy: blocks 0 & last stay BF16;
    //    interior blocks 1..N-2 use FP8 E4M3 when MixedFP8 is requested; proj_linear ALWAYS FP32!)
    blocks_.resize((size_t)cfg_.n_blocks);
    std::vector<float> host_fp8_scales;
    size_t total_block_bytes = 0;
    size_t max_bf16_elems = 0;
    size_t max_fp8_elems = 0;
    size_t max_proj_elems = 0;
    max_block_bytes_ = 0;

    auto reg_w = [&](const std::string& tname, WeightDesc& wd, size_t& cursor, bool allow_fp8) {
        const TensorView& tv = gm.tensor(tname);
        if (tv.dims.size() < 2) {
            throw std::runtime_error("wg3d: expected 2D weight tensor: " + tname);
        }
        wd.type = tv.type;
        wd.K = (int)tv.dims[0];
        wd.N = (int)tv.dims[1];
        size_t elems = (size_t)wd.K * (size_t)wd.N;
        if (elems > max_bf16_elems) max_bf16_elems = elems;

        // For float weights (BF16/F16/F32) in MixedFP8 interior blocks, pre-quantize to FP8 E4M3
        // at load time (cuts size & PCIe transfer in half!). For Q4_0/Q8_0, keep compact quantized
        // bytes in VRAM and dequant into L2-hot FP8 scratch on the fly.
        const bool is_float_w = (tv.type == ink::GgmlType::BF16 ||
                                 tv.type == ink::GgmlType::F16 ||
                                 tv.type == ink::GgmlType::F32);
        if (allow_fp8 && (wd.K % 16 == 0) && (wd.N % 16 == 0)) {
            float amax = compute_tensor_amax(tv);
            wd.fp8_scale = std::max(amax / 448.0f, 1e-12f);
            wd.fp8_scale_idx = (int)host_fp8_scales.size();
            host_fp8_scales.push_back(wd.fp8_scale);
            if (elems > max_fp8_elems) max_fp8_elems = elems;
            if (is_float_w) {
                wd.prequant_fp8 = true;
                wd.nbytes = elems;  // 1 byte/weight!
            } else {
                wd.prequant_fp8 = false;
                wd.nbytes = tv.nbytes;
            }
        } else {
            wd.prequant_fp8 = false;
            wd.nbytes = tv.nbytes;
        }

        cursor = align_up(cursor, 256u);
        wd.offset = cursor;
        cursor += wd.nbytes;
    };

    for (int i = 0; i < cfg_.n_blocks; ++i) {
        BlockLayout& bl = blocks_[(size_t)i];
        // Face-fidelity protection: blocks.0 and blocks.(n_blocks-1) NEVER drop to FP8
        bl.use_fp8 = want_fp8 && (i > 0) && (i < cfg_.n_blocks - 1);
        const std::string p = "blocks." + std::to_string(i);
        const std::string ca = cfg_.proj_mode ? (p + ".cross_attn.cross_attn_block") : (p + ".cross_attn");

        size_t cursor = 0;
        reg_w(p + ".self_attn.to_qkv.weight", bl.self_qkv, cursor, bl.use_fp8);
        reg_w(p + ".self_attn.to_out.weight", bl.self_out, cursor, bl.use_fp8);
        reg_w(ca + ".to_q.weight", bl.cross_q, cursor, bl.use_fp8);
        // Keep cross_kv in BF16 (Lc=1029 or 5 is tiny, <0.1ms, and conditioning K/V is high-leverage)
        reg_w(ca + ".to_kv.weight", bl.cross_kv, cursor, false);
        reg_w(ca + ".to_out.weight", bl.cross_out, cursor, bl.use_fp8);
        if (cfg_.proj_mode) {
            // Mandatory FP32 projection branch (NEVER FP8!)
            reg_w(p + ".cross_attn.proj_linear.weight", bl.proj_linear, cursor, false);
            size_t pe = (size_t)bl.proj_linear.K * (size_t)bl.proj_linear.N;
            if (pe > max_proj_elems) max_proj_elems = pe;
        }
        reg_w(p + ".mlp.mlp.0.weight", bl.mlp_0, cursor, bl.use_fp8);
        reg_w(p + ".mlp.mlp.2.weight", bl.mlp_2, cursor, bl.use_fp8);
        bl.packed_bytes = align_up(cursor, 256u);
        total_block_bytes += bl.packed_bytes;
        if (bl.packed_bytes > max_block_bytes_) max_block_bytes_ = bl.packed_bytes;
    }

    bool stream_blocks = false;
    if (opts.force_stream_blocks) {
        stream_blocks = true;
    } else if (opts.force_resident_blocks) {
        stream_blocks = false;
    } else {
        stream_blocks = (total_block_bytes > opts.max_weight_vram_mib * 1024ull * 1024ull);
    }

    // 3. Allocate L2-hot dequant scratches & FP8 scale arrays
    size_t bf16_scratch_bytes = max_bf16_elems * sizeof(__nv_bfloat16);
    WG3D_CUDA_CHECK(cudaMalloc(&d_w_bf16_scratch_, bf16_scratch_bytes));
    vram_bytes += bf16_scratch_bytes;

    if (want_fp8 && !host_fp8_scales.empty()) {
        size_t fp8_sc_bytes = host_fp8_scales.size() * sizeof(float);
        WG3D_CUDA_CHECK(cudaMalloc(&d_fp8_w_scales_, fp8_sc_bytes));
        WG3D_CUDA_CHECK(cudaMemcpy(d_fp8_w_scales_, host_fp8_scales.data(), fp8_sc_bytes, cudaMemcpyHostToDevice));
        vram_bytes += fp8_sc_bytes;

        WG3D_CUDA_CHECK(cudaMalloc(&d_act_amax_scale_, 2 * sizeof(float)));
        vram_bytes += 2 * sizeof(float);

        WG3D_CUDA_CHECK(cudaMalloc(&d_w_fp8_scratch_, max_fp8_elems));
        vram_bytes += max_fp8_elems;
    }

    if (cfg_.proj_mode && max_proj_elems > 0) {
        size_t f32_scratch_bytes = max_proj_elems * sizeof(float);
        WG3D_CUDA_CHECK(cudaMalloc(&d_w_f32_scratch_, f32_scratch_bytes));
        vram_bytes += f32_scratch_bytes;
    }

    if (stream_blocks) {
        for (int b = 0; b < 2; ++b) {
            WG3D_CUDA_CHECK(cudaMalloc(&d_stream_banks_[b], max_block_bytes_));
            vram_bytes += max_block_bytes_;
            WG3D_CUDA_CHECK(cudaEventCreateWithFlags(&bank_ready_[b], cudaEventDisableTiming));
            WG3D_CUDA_CHECK(cudaEventCreateWithFlags(&bank_consumed_[b], cudaEventDisableTiming));
        }
    }

    // 4. Pack each block's weights + upload small F32 vectors
    std::vector<uint8_t> stage_buf;
    if (!stream_blocks) stage_buf.resize(max_block_bytes_);

    auto copy_w = [&](uint8_t* dst_base, const std::string& tname, const WeightDesc& wd) {
        const TensorView& tv = gm.tensor(tname);
        if (wd.prequant_fp8) {
            quantize_tensor_to_fp8_host(tv, dst_base + wd.offset, 1.0f / wd.fp8_scale);
        } else {
            std::memcpy(dst_base + wd.offset, tv.data, wd.nbytes);
        }
    };

    for (int i = 0; i < cfg_.n_blocks; ++i) {
        BlockLayout& bl = blocks_[(size_t)i];
        const std::string p = "blocks." + std::to_string(i);
        const std::string ca = cfg_.proj_mode ? (p + ".cross_attn.cross_attn_block") : (p + ".cross_attn");

        bl.d_modulation    = upload_f32_vec(gm, p + ".modulation", vram_bytes);
        bl.d_norm2_w       = upload_f32_vec(gm, p + ".norm2.weight", vram_bytes);
        bl.d_norm2_b       = upload_f32_vec(gm, p + ".norm2.bias", vram_bytes);
        bl.d_self_qkv_b    = try_upload_f32_vec(gm, p + ".self_attn.to_qkv.bias", vram_bytes);
        bl.d_self_out_b    = try_upload_f32_vec(gm, p + ".self_attn.to_out.bias", vram_bytes);
        bl.d_self_q_gamma  = upload_f32_vec(gm, p + ".self_attn.q_rms_norm.gamma", vram_bytes);
        bl.d_self_k_gamma  = upload_f32_vec(gm, p + ".self_attn.k_rms_norm.gamma", vram_bytes);
        bl.d_cross_q_b     = try_upload_f32_vec(gm, ca + ".to_q.bias", vram_bytes);
        bl.d_cross_kv_b    = try_upload_f32_vec(gm, ca + ".to_kv.bias", vram_bytes);
        bl.d_cross_out_b   = try_upload_f32_vec(gm, ca + ".to_out.bias", vram_bytes);
        bl.d_cross_q_gamma = upload_f32_vec(gm, ca + ".q_rms_norm.gamma", vram_bytes);
        bl.d_cross_k_gamma = upload_f32_vec(gm, ca + ".k_rms_norm.gamma", vram_bytes);
        if (cfg_.proj_mode) {
            bl.d_proj_b    = try_upload_f32_vec(gm, p + ".cross_attn.proj_linear.bias", vram_bytes);
        }
        bl.d_mlp0_b        = try_upload_f32_vec(gm, p + ".mlp.mlp.0.bias", vram_bytes);
        bl.d_mlp2_b        = try_upload_f32_vec(gm, p + ".mlp.mlp.2.bias", vram_bytes);

        uint8_t* pack_dst = nullptr;
        if (stream_blocks) {
            WG3D_CUDA_CHECK(cudaHostAlloc(&bl.h_pinned_blob, bl.packed_bytes, cudaHostAllocDefault));
            pinned_bytes += bl.packed_bytes;
            pack_dst = bl.h_pinned_blob;
        } else {
            pack_dst = stage_buf.data();
        }
        std::memset(pack_dst, 0, bl.packed_bytes);
        copy_w(pack_dst, p + ".self_attn.to_qkv.weight", bl.self_qkv);
        copy_w(pack_dst, p + ".self_attn.to_out.weight", bl.self_out);
        copy_w(pack_dst, ca + ".to_q.weight", bl.cross_q);
        copy_w(pack_dst, ca + ".to_kv.weight", bl.cross_kv);
        copy_w(pack_dst, ca + ".to_out.weight", bl.cross_out);
        if (cfg_.proj_mode) {
            copy_w(pack_dst, p + ".cross_attn.proj_linear.weight", bl.proj_linear);
        }
        copy_w(pack_dst, p + ".mlp.mlp.0.weight", bl.mlp_0);
        copy_w(pack_dst, p + ".mlp.mlp.2.weight", bl.mlp_2);

        if (!stream_blocks) {
            WG3D_CUDA_CHECK(cudaMalloc(&bl.d_resident_blob, bl.packed_bytes));
            WG3D_CUDA_CHECK(cudaMemcpy(bl.d_resident_blob, pack_dst, bl.packed_bytes, cudaMemcpyHostToDevice));
            vram_bytes += bl.packed_bytes;
        }
    }

    stats_.streamed_blocks = stream_blocks;
    stats_.precision = opts.precision;
    stats_.weight_vram_bytes = vram_bytes;
    stats_.host_pinned_bytes = pinned_bytes;
    stats_.block_pack_bytes = max_block_bytes_;
}

void DiTModel::allocate_activation_buffers(int L, int Lc) {
    if (L == L_ && Lc == Lc_ && d_h_ != nullptr) return;
    free_activation_buffers();

    L_ = L;
    L_pad_ = align_up_int(L, 16);
    Lc_ = Lc;
    const int D = cfg_.d_model;
    const int nh = cfg_.n_heads;
    const int hd = cfg_.head_dim;
    const int max_lk = std::max(L, Lc);
    const int mchunk_pad = align_up_int(std::min(L, mlp_chunk_), 16);

    size_t act_bytes = 0;
    auto alloc = [&](auto*& ptr, size_t count) {
        size_t nb = count * sizeof(*ptr);
        WG3D_CUDA_CHECK(cudaMalloc(&ptr, nb));
        act_bytes += nb;
    };

    alloc(d_rope_cos_, (size_t)L * (size_t)(hd / 2));
    alloc(d_rope_sin_, (size_t)L * (size_t)(hd / 2));
    alloc(d_xt_,       (size_t)L * (size_t)cfg_.in_ch);
    alloc(d_out_,      (size_t)L * (size_t)cfg_.out_ch);
    alloc(d_tfreq_,    256u);
    alloc(d_te_,       (size_t)D);
    alloc(d_te2_,      (size_t)D);
    alloc(d_mod_,      (size_t)(6 * D));
    alloc(d_mb_,       (size_t)(6 * D));

    alloc(d_h_,        (size_t)L * (size_t)D);
    alloc(d_h_ln_f32_, (size_t)L * (size_t)D);
    alloc(d_hh_bf16_,  (size_t)L_pad_ * (size_t)D);
    alloc(d_cond_f32_, (size_t)Lc * (size_t)cfg_.d_cond);
    alloc(d_cond_bf16_,(size_t)Lc * (size_t)cfg_.d_cond);

    if (cfg_.proj_mode) {
        alloc(d_proj_f32_,     (size_t)L * (size_t)cfg_.proj_ch);
        alloc(d_proj_out_f32_, (size_t)L * (size_t)D);
    }

    alloc(d_qkv_bf16_, (size_t)L_pad_ * (size_t)(3 * D));
    alloc(d_q_bf16_,   (size_t)nh * (size_t)L * (size_t)hd);
    alloc(d_k_bf16_,   (size_t)nh * (size_t)max_lk * (size_t)hd);
    alloc(d_v_bf16_,   (size_t)nh * (size_t)max_lk * (size_t)hd);
    alloc(d_kv_cross_, (size_t)Lc * (size_t)(2 * D));
    alloc(d_attn_out_, (size_t)L_pad_ * (size_t)D);
    alloc(d_sub_bf16_, (size_t)L_pad_ * (size_t)D);
    alloc(d_mlp_mid_,  (size_t)mchunk_pad * (size_t)cfg_.d_mlp);

    if (stats_.precision == PrecisionMode::MixedFP8) {
        size_t x_fp8_elems = std::max((size_t)L_pad_ * (size_t)D,
                                      (size_t)mchunk_pad * (size_t)cfg_.d_mlp);
        alloc(d_x_fp8_scratch_, x_fp8_elems);
    }

    if (Lc < 64) {
        alloc(d_q_f32_, (size_t)nh * (size_t)L * (size_t)hd);
        alloc(d_k_f32_, (size_t)nh * (size_t)Lc * (size_t)hd);
        alloc(d_v_f32_, (size_t)nh * (size_t)Lc * (size_t)hd);
    }

    // Zero tail padding rows once so FP8 M_pad gemms never read NaN in rows [L..L_pad-1]
    if (L_pad_ > L) {
        size_t tail_rows = (size_t)(L_pad_ - L);
        WG3D_CUDA_CHECK(cudaMemset(d_hh_bf16_ + (size_t)L * D, 0, tail_rows * D * sizeof(__nv_bfloat16)));
        WG3D_CUDA_CHECK(cudaMemset(d_attn_out_ + (size_t)L * D, 0, tail_rows * D * sizeof(__nv_bfloat16)));
    }

    stats_.activation_vram_bytes = act_bytes;
}

void DiTModel::prepare_dense(int R, int n_cond) {
    std::vector<float> rcos, rsin;
    fill_rope3d_dense(R, cfg_.head_dim, rcos, rsin);
    const int L = R * R * R;
    allocate_activation_buffers(L, n_cond);
    WG3D_CUDA_CHECK(cudaMemcpyAsync(d_rope_cos_, rcos.data(), rcos.size() * sizeof(float),
                                    cudaMemcpyHostToDevice, compute_stream_));
    WG3D_CUDA_CHECK(cudaMemcpyAsync(d_rope_sin_, rsin.data(), rsin.size() * sizeof(float),
                                    cudaMemcpyHostToDevice, compute_stream_));
    WG3D_CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
}

void DiTModel::prepare_sparse(const std::vector<std::array<int, 3>>& coords, int n_cond) {
    std::vector<float> rcos, rsin;
    fill_rope3d_coords(coords, cfg_.head_dim, rcos, rsin);
    const int L = (int)coords.size();
    allocate_activation_buffers(L, n_cond);
    WG3D_CUDA_CHECK(cudaMemcpyAsync(d_rope_cos_, rcos.data(), rcos.size() * sizeof(float),
                                    cudaMemcpyHostToDevice, compute_stream_));
    WG3D_CUDA_CHECK(cudaMemcpyAsync(d_rope_sin_, rsin.data(), rsin.size() * sizeof(float),
                                    cudaMemcpyHostToDevice, compute_stream_));
    WG3D_CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
}

const __nv_bfloat16* DiTModel::materialize_bf16(const uint8_t* blob_base, const WeightDesc& w) {
    const uint8_t* src = blob_base + w.offset;
    const size_t numel = (size_t)w.K * (size_t)w.N;
    switch (w.type) {
        case ink::GgmlType::BF16:
            return reinterpret_cast<const __nv_bfloat16*>(src);
        case ink::GgmlType::Q4_0:
            launch_dequant_q4_0_to_bf16(src, d_w_bf16_scratch_, numel, compute_stream_);
            return d_w_bf16_scratch_;
        case ink::GgmlType::Q8_0:
            launch_dequant_q8_0_to_bf16(src, d_w_bf16_scratch_, numel, compute_stream_);
            return d_w_bf16_scratch_;
        case ink::GgmlType::F16:
            launch_f16_to_bf16(reinterpret_cast<const uint16_t*>(src), d_w_bf16_scratch_, numel, compute_stream_);
            return d_w_bf16_scratch_;
        case ink::GgmlType::F32:
            launch_f32_to_bf16(reinterpret_cast<const float*>(src), d_w_bf16_scratch_, numel, compute_stream_);
            return d_w_bf16_scratch_;
        default:
            throw std::runtime_error("wg3d: unsupported weight dtype in materialize_bf16");
    }
}

const uint8_t* DiTModel::materialize_fp8(const uint8_t* blob_base, const WeightDesc& w) {
    const uint8_t* src = blob_base + w.offset;
    if (w.prequant_fp8) {
        return src;
    }
    const size_t numel = (size_t)w.K * (size_t)w.N;
    const float inv_scale = 1.0f / w.fp8_scale;
    switch (w.type) {
        case ink::GgmlType::Q4_0:
            launch_dequant_q4_0_to_fp8(src, d_w_fp8_scratch_, numel, inv_scale, compute_stream_);
            return d_w_fp8_scratch_;
        case ink::GgmlType::Q8_0:
            launch_dequant_q8_0_to_fp8(src, d_w_fp8_scratch_, numel, inv_scale, compute_stream_);
            return d_w_fp8_scratch_;
        default:
            throw std::runtime_error("wg3d: unsupported weight dtype in materialize_fp8");
    }
}

const float* DiTModel::materialize_f32(const uint8_t* blob_base, const WeightDesc& w) {
    const uint8_t* src = blob_base + w.offset;
    const size_t numel = (size_t)w.K * (size_t)w.N;
    switch (w.type) {
        case ink::GgmlType::F32:
            return reinterpret_cast<const float*>(src);
        case ink::GgmlType::BF16:
            launch_bf16_to_f32(reinterpret_cast<const __nv_bfloat16*>(src), d_w_f32_scratch_, numel, compute_stream_);
            return d_w_f32_scratch_;
        case ink::GgmlType::F16:
            launch_f16_to_f32(reinterpret_cast<const uint16_t*>(src), d_w_f32_scratch_, numel, compute_stream_);
            return d_w_f32_scratch_;
        case ink::GgmlType::Q4_0:
            launch_dequant_q4_0_to_f32(src, d_w_f32_scratch_, numel, compute_stream_);
            return d_w_f32_scratch_;
        case ink::GgmlType::Q8_0:
            launch_dequant_q8_0_to_f32(src, d_w_f32_scratch_, numel, compute_stream_);
            return d_w_f32_scratch_;
        default:
            throw std::runtime_error("wg3d: unsupported weight dtype in materialize_f32");
    }
}

void DiTModel::gemm_bf16(const __nv_bfloat16* X, const __nv_bfloat16* W, __nv_bfloat16* Y,
                         int M, int N, int K) {
    const float alpha = 1.0f;
    const float beta = 0.0f;
    WG3D_CUBLAS_CHECK(cublasGemmEx(
        cublas_, CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        W, CUDA_R_16BF, K,
        X, CUDA_R_16BF, K,
        &beta,
        Y, CUDA_R_16BF, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

void DiTModel::gemm_fp8(const uint8_t* X_fp8, const float* d_scale_x,
                        const uint8_t* W_fp8, const float* d_scale_w,
                        __nv_bfloat16* Y_bf16, int M, int N, int K) {
    const float alpha = 1.0f;
    const float beta = 0.0f;

    WG3D_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
        fp8_desc_, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_scale_w, sizeof(d_scale_w)));
    WG3D_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
        fp8_desc_, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_scale_x, sizeof(d_scale_x)));

    cublasLtMatrixLayout_t a_desc = nullptr, b_desc = nullptr, c_desc = nullptr;
    // Col-major views: A(W) is [K, N] (OP_T -> [N, K]), B(X) is [K, M], C/D(Y) is [N, M]
    WG3D_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&a_desc, CUDA_R_8F_E4M3, K, N, K));
    WG3D_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&b_desc, CUDA_R_8F_E4M3, K, M, K));
    WG3D_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&c_desc, CUDA_R_16BF,    N, M, N));

    auto key = std::make_tuple(M, N, K);
    auto& entry = fp8_algo_cache_[key];
    if (!entry.valid) {
        cublasLtMatmulPreference_t pref = nullptr;
        WG3D_CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&pref));
        WG3D_CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(
            pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
            &lt_workspace_bytes_, sizeof(lt_workspace_bytes_)));
        cublasLtMatmulHeuristicResult_t heur{};
        int returned = 0;
        cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(
            cublas_lt_, fp8_desc_, a_desc, b_desc, c_desc, c_desc, pref, 1, &heur, &returned);
        cublasLtMatmulPreferenceDestroy(pref);
        if (st != CUBLAS_STATUS_SUCCESS || returned == 0) {
            cublasLtMatrixLayoutDestroy(a_desc);
            cublasLtMatrixLayoutDestroy(b_desc);
            cublasLtMatrixLayoutDestroy(c_desc);
            throw std::runtime_error("wg3d: cublasLtMatmulAlgoGetHeuristic failed for FP8 E4M3 (" +
                                     std::to_string(M) + "," + std::to_string(N) + "," + std::to_string(K) + ")");
        }
        entry.algo = heur.algo;
        entry.valid = true;
    }

    cublasStatus_t st = cublasLtMatmul(
        cublas_lt_, fp8_desc_,
        &alpha,
        W_fp8, a_desc,
        X_fp8, b_desc,
        &beta,
        Y_bf16, c_desc,
        Y_bf16, c_desc,
        &entry.algo,
        d_lt_workspace_, lt_workspace_bytes_,
        compute_stream_);

    cublasLtMatrixLayoutDestroy(a_desc);
    cublasLtMatrixLayoutDestroy(b_desc);
    cublasLtMatrixLayoutDestroy(c_desc);
    WG3D_CUBLAS_CHECK(st);
}

void DiTModel::linear_block_gemm(bool use_fp8, const uint8_t* blob_base, const WeightDesc& w,
                                 const __nv_bfloat16* X, __nv_bfloat16* Y, int M, bool x_is_padded16) {
    if (use_fp8 && w.fp8_scale_idx >= 0) {
        int M_use = x_is_padded16 ? align_up_int(M, 16) : M;
        if (M_use >= 16 && (M_use % 16 == 0) && (w.N % 16 == 0) && (w.K % 16 == 0)) {
            const uint8_t* W_fp8 = materialize_fp8(blob_base, w);
            launch_quant_bf16_to_fp8_dynamic(X, d_x_fp8_scratch_, (size_t)M_use * (size_t)w.K,
                                             d_act_amax_scale_, compute_stream_);
            gemm_fp8(d_x_fp8_scratch_, d_act_amax_scale_ + 1,
                     W_fp8, d_fp8_w_scales_ + w.fp8_scale_idx,
                     Y, M_use, w.N, w.K);
            return;
        }
    }
    if (w.prequant_fp8) {
        throw std::runtime_error("wg3d: prequant_fp8 weight reached non-FP8 fallback with M=" +
                                 std::to_string(M));
    }
    gemm_bf16(X, materialize_bf16(blob_base, w), Y, M, w.N, w.K);
}

void DiTModel::gemm_f32(const float* X, const float* W, float* Y, int M, int N, int K) {
    const float alpha = 1.0f;
    const float beta = 0.0f;
    WG3D_CUBLAS_CHECK(cublasSgemm(
        cublas_, CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        W, K,
        X, K,
        &beta,
        Y, N));
}

void DiTModel::forward(const std::vector<float>& xt_host, float t_scaled,
                       const FlowCond& cond, std::vector<float>& v_out) {
    forward_with_intermediates(xt_host, t_scaled, cond, v_out, nullptr, nullptr, nullptr);
}

void DiTModel::forward_with_intermediates(const std::vector<float>& xt_host, float t_scaled,
                                          const FlowCond& cond, std::vector<float>& v_out,
                                          std::vector<float>* out_after_input,
                                          std::vector<float>* out_t_mod,
                                          std::vector<float>* out_after_blk0) {
    if (L_ <= 0 || Lc_ <= 0) {
        throw std::runtime_error("wg3d: call prepare_dense() or prepare_sparse() before forward()");
    }
    if ((int)xt_host.size() != L_ * cfg_.in_ch) {
        throw std::runtime_error("wg3d: xt_host size mismatch");
    }
    if (!cond.cond || cond.n_cond != Lc_) {
        throw std::runtime_error("wg3d: cond pointer null or n_cond mismatch");
    }

    const auto t0 = std::chrono::steady_clock::now();
    const int L = L_;
    const int Lc = Lc_;
    const int D = cfg_.d_model;
    const int nh = cfg_.n_heads;

    if (stats_.streamed_blocks) {
        WG3D_CUDA_CHECK(cudaMemcpyAsync(d_stream_banks_[0], blocks_[0].h_pinned_blob,
                                        blocks_[0].packed_bytes, cudaMemcpyHostToDevice, copy_stream_));
        WG3D_CUDA_CHECK(cudaEventRecord(bank_ready_[0], copy_stream_));
    }

    float tfreq[256];
    timestep_embedding(t_scaled, tfreq);
    WG3D_CUDA_CHECK(cudaMemcpy(d_tfreq_, tfreq, sizeof(tfreq), cudaMemcpyHostToDevice));
    WG3D_CUDA_CHECK(cudaMemcpyAsync(d_xt_, xt_host.data(), xt_host.size() * sizeof(float),
                                    cudaMemcpyHostToDevice, compute_stream_));

    {
        const size_t cond_elems = (size_t)Lc * (size_t)cfg_.d_cond;
        WG3D_CUDA_CHECK(cudaMemcpyAsync(d_cond_f32_, cond.cond, cond_elems * sizeof(float),
                                        cudaMemcpyHostToDevice, compute_stream_));
        launch_f32_to_bf16(d_cond_f32_, d_cond_bf16_, cond_elems, compute_stream_);
    }

    if (cfg_.proj_mode) {
        const size_t proj_nb = (size_t)L * (size_t)cfg_.proj_ch * sizeof(float);
        if (cond.proj) {
            WG3D_CUDA_CHECK(cudaMemcpyAsync(d_proj_f32_, cond.proj, proj_nb,
                                            cudaMemcpyHostToDevice, compute_stream_));
        } else {
            WG3D_CUDA_CHECK(cudaMemsetAsync(d_proj_f32_, 0, proj_nb, compute_stream_));
        }
    }

    // 1. Input projection (FP32)
    gemm_f32(d_xt_, d_in_w_, d_h_, L, D, cfg_.in_ch);
    if (d_in_b_) launch_add_bias_f32(d_h_, d_in_b_, L, D, compute_stream_);

    if (out_after_input) {
        out_after_input->resize((size_t)L * (size_t)D);
        WG3D_CUDA_CHECK(cudaMemcpyAsync(out_after_input->data(), d_h_,
                                        out_after_input->size() * sizeof(float),
                                        cudaMemcpyDeviceToHost, compute_stream_));
    }

    // 2. Timestep embedder & shared AdaLN modulation (FP32)
    gemm_f32(d_tfreq_, d_t0_w_, d_te_, 1, D, 256);
    if (d_t0_b_) launch_add_bias_f32(d_te_, d_t0_b_, 1, D, compute_stream_);
    launch_silu_f32(d_te_, D, compute_stream_);
    gemm_f32(d_te_, d_t2_w_, d_te2_, 1, D, D);
    if (d_t2_b_) launch_add_bias_f32(d_te2_, d_t2_b_, 1, D, compute_stream_);
    launch_silu_f32(d_te2_, D, compute_stream_);
    gemm_f32(d_te2_, d_mod_w_, d_mod_, 1, 6 * D, D);
    if (d_mod_b_) launch_add_bias_f32(d_mod_, d_mod_b_, 1, 6 * D, compute_stream_);

    if (out_t_mod) {
        out_t_mod->resize((size_t)(6 * D));
        WG3D_CUDA_CHECK(cudaMemcpyAsync(out_t_mod->data(), d_mod_,
                                        out_t_mod->size() * sizeof(float),
                                        cudaMemcpyDeviceToHost, compute_stream_));
    }

    // 3. 30x ModulatedTransformerCrossBlock
    for (int i = 0; i < cfg_.n_blocks; ++i) {
        const BlockLayout& bl = blocks_[(size_t)i];
        const uint8_t* blob = nullptr;

        if (stats_.streamed_blocks) {
            int cur_bank = i & 1;
            WG3D_CUDA_CHECK(cudaStreamWaitEvent(compute_stream_, bank_ready_[cur_bank], 0));
            blob = d_stream_banks_[cur_bank];

            if (i + 1 < cfg_.n_blocks) {
                int nxt_bank = (i + 1) & 1;
                if (i >= 1) {
                    WG3D_CUDA_CHECK(cudaStreamWaitEvent(copy_stream_, bank_consumed_[nxt_bank], 0));
                }
                WG3D_CUDA_CHECK(cudaMemcpyAsync(d_stream_banks_[nxt_bank],
                                                blocks_[(size_t)(i + 1)].h_pinned_blob,
                                                blocks_[(size_t)(i + 1)].packed_bytes,
                                                cudaMemcpyHostToDevice, copy_stream_));
                WG3D_CUDA_CHECK(cudaEventRecord(bank_ready_[nxt_bank], copy_stream_));
            }
        } else {
            blob = bl.d_resident_blob;
        }

        launch_vec_add_f32(bl.d_modulation, d_mod_, d_mb_, 6 * D, compute_stream_);
        const float* shift_msa = d_mb_ + 0 * D;
        const float* scale_msa = d_mb_ + 1 * D;
        const float* gate_msa  = d_mb_ + 2 * D;
        const float* shift_mlp = d_mb_ + 3 * D;
        const float* scale_mlp = d_mb_ + 4 * D;
        const float* gate_mlp  = d_mb_ + 5 * D;

        // ---- (a) Self-Attention ----
        launch_layernorm_modulate_bf16(d_h_, nullptr, nullptr, scale_msa, shift_msa,
                                       d_hh_bf16_, L, D, cfg_.ln_eps, compute_stream_);
        linear_block_gemm(bl.use_fp8, blob, bl.self_qkv, d_hh_bf16_, d_qkv_bf16_, L, true);
        launch_qkv_bias_rmsnorm_rope3d_bf16(d_qkv_bf16_, bl.d_self_qkv_b,
                                            bl.d_self_q_gamma, bl.d_self_k_gamma,
                                            d_rope_cos_, d_rope_sin_,
                                            d_q_bf16_, d_k_bf16_, d_v_bf16_,
                                            L, nh, cfg_.rms_eps, compute_stream_);
        launch_fa2_bidir_bf16(d_q_bf16_, d_k_bf16_, d_v_bf16_, d_attn_out_, L, L, nh, compute_stream_);
        linear_block_gemm(bl.use_fp8, blob, bl.self_out, d_attn_out_, d_sub_bf16_, L, true);
        launch_gated_residual_add_bf16(d_h_, d_sub_bf16_, bl.d_self_out_b, gate_msa, L, D, compute_stream_);

        // ---- (b) Cross-Attention (+ optional Pixal3D FP32 projection branch) ----
        launch_layernorm_modulate_bf16(d_h_, bl.d_norm2_w, bl.d_norm2_b, nullptr, nullptr,
                                       d_hh_bf16_, L, D, cfg_.ln_eps, compute_stream_);
        linear_block_gemm(bl.use_fp8, blob, bl.cross_q, d_hh_bf16_, d_qkv_bf16_, L, true);
        // cross_kv stays BF16 (cond tokens are small & high-leverage)
        gemm_bf16(d_cond_bf16_, materialize_bf16(blob, bl.cross_kv), d_kv_cross_, Lc, 2 * D, cfg_.d_cond);

        if (Lc < 64) {
            launch_q_bias_rmsnorm_f32(d_qkv_bf16_, bl.d_cross_q_b, bl.d_cross_q_gamma,
                                      d_q_f32_, L, nh, cfg_.rms_eps, compute_stream_);
            launch_kv_bias_rmsnorm_f32(d_kv_cross_, bl.d_cross_kv_b, bl.d_cross_k_gamma,
                                       d_k_f32_, d_v_f32_, Lc, nh, cfg_.rms_eps, compute_stream_);
            launch_sdpa_exact_f32(d_q_f32_, d_k_f32_, d_v_f32_, d_attn_out_, nullptr,
                                  L, Lc, nh, compute_stream_);
        } else {
            launch_q_bias_rmsnorm_bf16(d_qkv_bf16_, bl.d_cross_q_b, bl.d_cross_q_gamma,
                                       d_q_bf16_, L, nh, cfg_.rms_eps, compute_stream_);
            launch_kv_bias_rmsnorm_bf16(d_kv_cross_, bl.d_cross_kv_b, bl.d_cross_k_gamma,
                                        d_k_bf16_, d_v_bf16_, Lc, nh, cfg_.rms_eps, compute_stream_);
            launch_fa2_bidir_bf16(d_q_bf16_, d_k_bf16_, d_v_bf16_, d_attn_out_, L, Lc, nh, compute_stream_);
        }
        linear_block_gemm(bl.use_fp8, blob, bl.cross_out, d_attn_out_, d_sub_bf16_, L, true);
        launch_gated_residual_add_bf16(d_h_, d_sub_bf16_, bl.d_cross_out_b, nullptr, L, D, compute_stream_);

        if (cfg_.proj_mode) {
            const float* w_proj = materialize_f32(blob, bl.proj_linear);
            gemm_f32(d_proj_f32_, w_proj, d_proj_out_f32_, L, D, cfg_.proj_ch);
            launch_residual_add_f32(d_h_, d_proj_out_f32_, bl.d_proj_b, L, D, compute_stream_);
        }

        // ---- (c) MLP (chunked over tokens when L > mlp_chunk_ to cap VRAM) ----
        launch_layernorm_modulate_bf16(d_h_, nullptr, nullptr, scale_mlp, shift_mlp,
                                       d_hh_bf16_, L, D, cfg_.ln_eps, compute_stream_);
        if (L <= mlp_chunk_) {
            linear_block_gemm(bl.use_fp8, blob, bl.mlp_0, d_hh_bf16_, d_mlp_mid_, L, true);
            launch_bias_gelu_tanh_bf16(d_mlp_mid_, bl.d_mlp0_b, d_mlp_mid_, L, cfg_.d_mlp, compute_stream_);
            if (L_pad_ > L) {
                WG3D_CUDA_CHECK(cudaMemsetAsync(d_mlp_mid_ + (size_t)L * cfg_.d_mlp, 0,
                                                (size_t)(L_pad_ - L) * cfg_.d_mlp * sizeof(__nv_bfloat16),
                                                compute_stream_));
            }
            linear_block_gemm(bl.use_fp8, blob, bl.mlp_2, d_mlp_mid_, d_sub_bf16_, L, true);
            launch_gated_residual_add_bf16(d_h_, d_sub_bf16_, bl.d_mlp2_b, gate_mlp, L, D, compute_stream_);
        } else {
            for (int r0 = 0; r0 < L; r0 += mlp_chunk_) {
                int nr = std::min(mlp_chunk_, L - r0);
                int nr_pad = align_up_int(nr, 16);
                const __nv_bfloat16* x_chunk = d_hh_bf16_ + (size_t)r0 * (size_t)D;
                // Note: d_hh_bf16_ has L_pad_ rows (tail zeroed), so r0+nr_pad <= L_pad_
                linear_block_gemm(bl.use_fp8, blob, bl.mlp_0, x_chunk, d_mlp_mid_, nr, true);
                launch_bias_gelu_tanh_bf16(d_mlp_mid_, bl.d_mlp0_b, d_mlp_mid_, nr, cfg_.d_mlp, compute_stream_);
                if (nr_pad > nr) {
                    WG3D_CUDA_CHECK(cudaMemsetAsync(d_mlp_mid_ + (size_t)nr * cfg_.d_mlp, 0,
                                                    (size_t)(nr_pad - nr) * cfg_.d_mlp * sizeof(__nv_bfloat16),
                                                    compute_stream_));
                }
                __nv_bfloat16* y_chunk = d_sub_bf16_ + (size_t)r0 * (size_t)D;
                linear_block_gemm(bl.use_fp8, blob, bl.mlp_2, d_mlp_mid_, y_chunk, nr, true);
                launch_gated_residual_add_bf16(d_h_ + (size_t)r0 * (size_t)D, y_chunk,
                                               bl.d_mlp2_b, gate_mlp, nr, D, compute_stream_);
            }
        }

        if (stats_.streamed_blocks) {
            WG3D_CUDA_CHECK(cudaEventRecord(bank_consumed_[i & 1], compute_stream_));
        }

        if (i == 0 && out_after_blk0) {
            out_after_blk0->resize((size_t)L * (size_t)D);
            WG3D_CUDA_CHECK(cudaMemcpyAsync(out_after_blk0->data(), d_h_,
                                            out_after_blk0->size() * sizeof(float),
                                            cudaMemcpyDeviceToHost, compute_stream_));
        }
    }

    // 4. Final LayerNorm (eps=1e-5, no affine) + Output projection (FP32)
    launch_layernorm_f32(d_h_, nullptr, nullptr, nullptr, nullptr,
                         d_h_ln_f32_, L, D, cfg_.final_ln_eps, compute_stream_);
    gemm_f32(d_h_ln_f32_, d_out_w_, d_out_, L, cfg_.out_ch, D);
    if (d_out_b_) launch_add_bias_f32(d_out_, d_out_b_, L, cfg_.out_ch, compute_stream_);

    v_out.resize((size_t)L * (size_t)cfg_.out_ch);
    WG3D_CUDA_CHECK(cudaMemcpyAsync(v_out.data(), d_out_, v_out.size() * sizeof(float),
                                    cudaMemcpyDeviceToHost, compute_stream_));
    WG3D_CUDA_CHECK(cudaStreamSynchronize(compute_stream_));

    const auto t1 = std::chrono::steady_clock::now();
    stats_.last_forward_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
}

}  // namespace wg3d::cuda
