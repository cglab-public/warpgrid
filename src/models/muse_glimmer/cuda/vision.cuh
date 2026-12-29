#pragma once
#include "models/muse_glimmer/cuda/model.hpp"
#include "models/muse_glimmer/vision.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace ink {
namespace mg_vis_cuda {

__device__ __forceinline__ float e4m3_to_f32(uint8_t code) {
    const uint32_t mag = static_cast<uint32_t>(code & 0x7Fu);
    if (mag == 0x7Fu) return 0.0f;
    const uint32_t sign = static_cast<uint32_t>(code & 0x80u) << 24;
    if (mag < 8u) {
        float sub = static_cast<float>(mag) * 0x1p-9f;
        return (code & 0x80u) ? -sub : sub;
    }
    const uint32_t bits = sign | ((mag << 20) + (120u << 23));
    return __uint_as_float(bits);
}

__device__ __forceinline__ float exact_gelu(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.70710678118654752440f));
}

__global__ void mg_vis_dequant_mxfp8_bf16_kernel(
    const uint8_t* __restrict__ w_fp8,
    const uint8_t* __restrict__ w_sc,
    __nv_bfloat16* __restrict__ out,
    int N,
    int K) {
    const size_t total = static_cast<size_t>(N) * static_cast<size_t>(K);
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const size_t r = idx / static_cast<size_t>(K);
    const size_t c = idx - r * static_cast<size_t>(K);
    const size_t n_blks = static_cast<size_t>(K >> 5);
    const uint32_t exp_bits = static_cast<uint32_t>(w_sc[r * n_blks + (c >> 5)]);
    const float sc = (exp_bits == 0u) ? 0.0f : __uint_as_float(exp_bits << 23);
    out[idx] = __float2bfloat16(e4m3_to_f32(w_fp8[idx]) * sc);
}

__global__ void mg_vis_add_pos_interp_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ pos_table,
    const int32_t* __restrict__ interp_idx,
    const float* __restrict__ interp_wt,
    int N,
    int D) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y;
    if (r >= N || d >= D) return;
    const size_t base = static_cast<size_t>(r) * 4u;
    float acc = __bfloat162float(x[static_cast<size_t>(r) * D + d]);
    for (int t = 0; t < 4; ++t) {
        const float wt = interp_wt[base + t];
        if (wt != 0.0f) {
            const int idx = interp_idx[base + t];
            acc += wt * __bfloat162float(pos_table[static_cast<size_t>(idx) * D + d]);
        }
    }
    x[static_cast<size_t>(r) * D + d] = __float2bfloat16(acc);
}

__global__ void mg_vis_layernorm_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ y,
    int N,
    int D,
    float eps) {
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    if (r >= N) return;
    const __nv_bfloat16* xr = x + static_cast<size_t>(r) * D;
    __nv_bfloat16* yr = y + static_cast<size_t>(r) * D;
    __shared__ float sm[256];
    float sum = 0.0f;
    for (int d = tid; d < D; d += blockDim.x) sum += __bfloat162float(xr[d]);
    sm[tid] = sum;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) sm[tid] += sm[tid + s];
        __syncthreads();
    }
    const float mean = sm[0] / static_cast<float>(D);
    __syncthreads();
    float vsum = 0.0f;
    for (int d = tid; d < D; d += blockDim.x) {
        const float diff = __bfloat162float(xr[d]) - mean;
        vsum += diff * diff;
    }
    sm[tid] = vsum;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) sm[tid] += sm[tid + s];
        __syncthreads();
    }
    const float inv = rsqrtf(sm[0] / static_cast<float>(D) + eps);
    for (int d = tid; d < D; d += blockDim.x) {
        const float v = (__bfloat162float(xr[d]) - mean) * inv * __bfloat162float(weight[d]) + __bfloat162float(bias[d]);
        yr[d] = __float2bfloat16(v);
    }
}

__global__ void mg_vis_rmsnorm_noscale_kernel(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ y,
    int N,
    int D,
    float eps) {
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    if (r >= N) return;
    const __nv_bfloat16* xr = x + static_cast<size_t>(r) * D;
    __nv_bfloat16* yr = y + static_cast<size_t>(r) * D;
    __shared__ float sm[256];
    float ss = 0.0f;
    for (int d = tid; d < D; d += blockDim.x) {
        const float v = __bfloat162float(xr[d]);
        ss += v * v;
    }
    sm[tid] = ss;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) sm[tid] += sm[tid + s];
        __syncthreads();
    }
    const float inv = rsqrtf(sm[0] / static_cast<float>(D) + eps);
    for (int d = tid; d < D; d += blockDim.x) {
        yr[d] = __float2bfloat16(__bfloat162float(xr[d]) * inv);
    }
}

__global__ void mg_vis_gather_rows_kernel(
    const __nv_bfloat16* __restrict__ src,
    const int32_t* __restrict__ idx,
    __nv_bfloat16* __restrict__ dst,
    int N,
    int D) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y;
    if (r >= N || d >= D) return;
    const int sr = idx[r];
    dst[static_cast<size_t>(r) * D + d] = src[static_cast<size_t>(sr) * D + d];
}

__global__ void mg_vis_bias_gelu_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ bias,
    const __nv_bfloat16* __restrict__ residual,
    int N,
    int D,
    int has_bias,
    int apply_gelu,
    int has_residual) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y;
    if (r >= N || d >= D) return;
    const size_t off = static_cast<size_t>(r) * D + d;
    float v = __bfloat162float(x[off]);
    if (has_bias) v += __bfloat162float(bias[d]);
    if (apply_gelu) v = exact_gelu(v);
    if (has_residual) v += __bfloat162float(residual[off]);
    x[off] = __float2bfloat16(v);
}

__global__ void mg_vis_rope_qkv_kernel(
    __nv_bfloat16* __restrict__ q,
    __nv_bfloat16* __restrict__ k,
    __nv_bfloat16* __restrict__ v,
    const __nv_bfloat16* __restrict__ q_bias,
    const __nv_bfloat16* __restrict__ k_bias,
    const __nv_bfloat16* __restrict__ v_bias,
    const float* __restrict__ cos_half,
    const float* __restrict__ sin_half,
    int N,
    int H,
    int HD) {
    const int half_d = HD >> 1;
    const int d = threadIdx.x;
    const int h = blockIdx.x;
    const int r = blockIdx.y;
    if (r >= N || h >= H || d >= half_d) return;
    const int D = H * HD;
    const size_t base = static_cast<size_t>(r) * D + static_cast<size_t>(h) * HD;
    const int c0 = h * HD + d;
    const int c1 = c0 + half_d;
    const float cs = cos_half[static_cast<size_t>(r) * half_d + d];
    const float sn = sin_half[static_cast<size_t>(r) * half_d + d];
    const float q0 = __bfloat162float(q[base + d]) + __bfloat162float(q_bias[c0]);
    const float q1 = __bfloat162float(q[base + d + half_d]) + __bfloat162float(q_bias[c1]);
    q[base + d] = __float2bfloat16(q0 * cs - q1 * sn);
    q[base + d + half_d] = __float2bfloat16(q1 * cs + q0 * sn);
    const float k0 = __bfloat162float(k[base + d]) + __bfloat162float(k_bias[c0]);
    const float k1 = __bfloat162float(k[base + d + half_d]) + __bfloat162float(k_bias[c1]);
    k[base + d] = __float2bfloat16(k0 * cs - k1 * sn);
    k[base + d + half_d] = __float2bfloat16(k1 * cs + k0 * sn);
    v[base + d] = __float2bfloat16(__bfloat162float(v[base + d]) + __bfloat162float(v_bias[c0]));
    v[base + d + half_d] = __float2bfloat16(__bfloat162float(v[base + d + half_d]) + __bfloat162float(v_bias[c1]));
}

__global__ void mg_vis_attn_varlen_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    const int32_t* __restrict__ cu_seqlens,
    __nv_bfloat16* __restrict__ out,
    int N,
    int H,
    int HD,
    int num_segs,
    float scale) {
    const int h = blockIdx.x;
    const int qi = blockIdx.y;
    const int tid = threadIdx.x;
    if (h >= H || qi >= N) return;

    int s0 = 0;
    int s1 = N;
    for (int s = 0; s < num_segs; ++s) {
        const int a = cu_seqlens[s];
        const int b = cu_seqlens[s + 1];
        if (qi >= a && qi < b) {
            s0 = a;
            s1 = b;
            break;
        }
    }

    const int D = H * HD;
    const __nv_bfloat16* qh = q + static_cast<size_t>(qi) * D + static_cast<size_t>(h) * HD;
    __shared__ float sm_q[128];
    __shared__ float sm_dot[128];
    if (tid < HD) sm_q[tid] = __bfloat162float(qh[tid]);
    __syncthreads();

    float m_val = -1e30f;
    float l_val = 0.0f;
    float o_val = 0.0f;

    for (int ki = s0; ki < s1; ++ki) {
        const __nv_bfloat16* kh = k + static_cast<size_t>(ki) * D + static_cast<size_t>(h) * HD;
        sm_dot[tid] = (tid < HD) ? (sm_q[tid] * __bfloat162float(kh[tid])) : 0.0f;
        __syncthreads();
        for (int s = 64; s > 0; s >>= 1) {
            if (tid < s) sm_dot[tid] += sm_dot[tid + s];
            __syncthreads();
        }
        const float score = sm_dot[0] * scale;
        const float m_new = fmaxf(m_val, score);
        const float alpha = (m_val <= -1e29f) ? 0.0f : expf(m_val - m_new);
        const float beta = expf(score - m_new);
        l_val = l_val * alpha + beta;
        m_val = m_new;
        if (tid < HD) {
            const __nv_bfloat16* vh = v + static_cast<size_t>(ki) * D + static_cast<size_t>(h) * HD;
            o_val = o_val * alpha + beta * __bfloat162float(vh[tid]);
        }
        __syncthreads();
    }

    if (tid < HD) {
        out[static_cast<size_t>(qi) * D + static_cast<size_t>(h) * HD + tid] =
            __float2bfloat16(l_val > 0.0f ? (o_val / l_val) : 0.0f);
    }
}

__global__ void mg_vis_pixel_shuffle_kernel(
    const __nv_bfloat16* __restrict__ src,
    const int32_t* __restrict__ shuf_idx,
    __nv_bfloat16* __restrict__ dst,
    int M,
    int D,
    int f2) {
    const int s = threadIdx.x;
    const int d = blockIdx.x * blockDim.y + threadIdx.y;
    const int m = blockIdx.y;
    if (m >= M || d >= D || s >= f2) return;
    const int sr = shuf_idx[static_cast<size_t>(m) * static_cast<size_t>(f2) + static_cast<size_t>(s)];
    const size_t merged_d = static_cast<size_t>(D) * static_cast<size_t>(f2);
    dst[static_cast<size_t>(m) * merged_d + static_cast<size_t>(d) * static_cast<size_t>(f2) + static_cast<size_t>(s)] =
        src[static_cast<size_t>(sr) * static_cast<size_t>(D) + static_cast<size_t>(d)];
}

__global__ void mg_vis_splice_image_rows_kernel(
    __nv_bfloat16* __restrict__ hidden,
    const __nv_bfloat16* __restrict__ img_embeds,
    int dst_row,
    int src_row,
    int count,
    int D) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y;
    if (r >= count || d >= D) return;
    hidden[static_cast<size_t>(dst_row + r) * D + d] =
        img_embeds[static_cast<size_t>(src_row + r) * D + d];
}

}

MuseGlimmerVisionLinearCuda MuseGlimmerModel::load_vision_linear_cuda(
    const std::string& prefix, int N, int K) {
    MuseGlimmerVisionLinearCuda out;
    out.N = N;
    out.K = K;
    const std::string w_name = prefix + ".weight";
    const auto& wi = st.info(w_name);
    if (wi.dtype == "BF16") {
        out.kind = MuseGlimmerVisionLinearCuda::Kind::Bf16;
        out.bf16 = load_bf16_tensor(w_name);
    } else if (wi.dtype == "F8_E4M3" && st.has(prefix + ".weight_scale_inv")) {
        out.kind = MuseGlimmerVisionLinearCuda::Kind::MxFp8;
        std::vector<uint8_t> h_fp8(wi.nbytes);
        st.read_into(w_name, h_fp8.data(), h_fp8.size());
        out.fp8 = reinterpret_cast<uint8_t*>(gpu_alloc(wi.nbytes));
        MG_CHECK_CUDA(cudaMemcpy(out.fp8, h_fp8.data(), wi.nbytes, cudaMemcpyHostToDevice));
        const auto& sci = st.info(prefix + ".weight_scale_inv");
        std::vector<uint8_t> h_sc(sci.nbytes);
        st.read_into(prefix + ".weight_scale_inv", h_sc.data(), h_sc.size());
        out.sc_u8 = reinterpret_cast<uint8_t*>(gpu_alloc(sci.nbytes));
        MG_CHECK_CUDA(cudaMemcpy(out.sc_u8, h_sc.data(), sci.nbytes, cudaMemcpyHostToDevice));
        weight_bytes_total_ += wi.nbytes + sci.nbytes;
    } else if (wi.dtype == "U8" && st.has(prefix + ".weight_scale")) {
        out.kind = MuseGlimmerVisionLinearCuda::Kind::NvFp4;
        out.nvfp4 = load_nvfp4_tensor(prefix, N, K, false);
    } else {
        throw std::runtime_error("Unsupported MuseGlimmer CUDA vision linear dtype " + wi.dtype + " for " + w_name);
    }
    return out;
}

void MuseGlimmerModel::load_vision_cuda(const std::string& model_dir) {
    if (disable_vision ||
        (pp_cfg.enabled() && pp_cfg.role != PpRole::Head) ||
        !st.has("model.vision_tower.patch_embedder.patch_embedding.weight")) {
        return;
    }
    if (tp_size > 1 && tp_rank > 0) {
        vis.slots.resize(static_cast<size_t>(max_slots));
        vis.loaded = true;
        return;
    }
    vis.cfg = muse_glimmer_vision::load_config(model_dir);
    const int vD = vis.cfg.hidden_size;
    const int vI = vis.cfg.intermediate_size;
    const int vMD = vis.cfg.out_hidden_size;
    const int vAD = vis.cfg.projector_hidden_size;
    const int vTD = vis.cfg.text_hidden_size;

    vis.patch_w = load_bf16_tensor("model.vision_tower.patch_embedder.patch_embedding.weight");
    vis.pos_emb = load_bf16_tensor("model.vision_tower.patch_embedder.position_embedding_table.weight");
    vis.ln_pre_w = load_bf16_tensor("model.vision_tower.ln_pre.weight");
    vis.ln_pre_b = load_bf16_tensor("model.vision_tower.ln_pre.bias");
    vis.ln_post_w = load_bf16_tensor("model.vision_tower.ln_post.weight");
    vis.ln_post_b = load_bf16_tensor("model.vision_tower.ln_post.bias");

    vis.layers.resize(static_cast<size_t>(vis.cfg.num_hidden_layers));
    for (int l = 0; l < vis.cfg.num_hidden_layers; ++l) {
        auto& vl = vis.layers[static_cast<size_t>(l)];
        const std::string lp = "model.vision_tower.layers." + std::to_string(l);
        vl.norm1_w = load_bf16_tensor(lp + ".norm1.weight");
        vl.norm1_b = load_bf16_tensor(lp + ".norm1.bias");
        vl.norm2_w = load_bf16_tensor(lp + ".norm2.weight");
        vl.norm2_b = load_bf16_tensor(lp + ".norm2.bias");
        vl.q_proj = load_vision_linear_cuda(lp + ".attn.q_proj", vD, vD);
        vl.k_proj = load_vision_linear_cuda(lp + ".attn.k_proj", vD, vD);
        vl.v_proj = load_vision_linear_cuda(lp + ".attn.v_proj", vD, vD);
        vl.o_proj = load_vision_linear_cuda(lp + ".attn.proj", vD, vD);
        vl.q_bias = load_bf16_tensor(lp + ".attn.q_proj.bias");
        vl.k_bias = load_bf16_tensor(lp + ".attn.k_proj.bias");
        vl.v_bias = load_bf16_tensor(lp + ".attn.v_proj.bias");
        vl.o_bias = load_bf16_tensor(lp + ".attn.proj.bias");
        vl.fc1 = load_vision_linear_cuda(lp + ".mlp.fc1", vI, vD);
        vl.fc2 = load_vision_linear_cuda(lp + ".mlp.fc2", vD, vI);
        vl.fc1_bias = load_bf16_tensor(lp + ".mlp.fc1.bias");
        vl.fc2_bias = load_bf16_tensor(lp + ".mlp.fc2.bias");
    }
    vis.adapter_fc1 = load_vision_linear_cuda("model.vision_adapter.fc1", vAD, vMD);
    vis.adapter_fc2 = load_vision_linear_cuda("model.vision_adapter.fc2", vAD, vAD);
    vis.proj = load_vision_linear_cuda("model.vision_projection", vTD, vAD);
    const size_t deq_elems = std::max({
        static_cast<size_t>(vD) * static_cast<size_t>(vI),
        static_cast<size_t>(vMD) * static_cast<size_t>(vAD),
        static_cast<size_t>(vTD) * static_cast<size_t>(vAD)
    });
    vis.d_w_deq = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(deq_elems * sizeof(__nv_bfloat16)));
    vis.slots.resize(static_cast<size_t>(max_slots));
    vis.loaded = true;
}

void MuseGlimmerModel::free_vision_runtime_cuda() {
    for (auto& sv : vis.slots) {
        if (sv.embeds) {
            (void)cudaFree(sv.embeds);
            sv.embeds = nullptr;
        }
        sv.spans.clear();
    }
    for (auto& ce : vis.cache) {
        if (ce.embeds) {
            (void)cudaFree(ce.embeds);
            ce.embeds = nullptr;
        }
    }
    vis.cache.clear();
}

void MuseGlimmerModel::run_vision_linear_cuda(
    int M, const __nv_bfloat16* A, const MuseGlimmerVisionLinearCuda& W, __nv_bfloat16* C) {
    const __nv_bfloat16* w_bf16 = W.bf16;
    if (W.kind == MuseGlimmerVisionLinearCuda::Kind::MxFp8) {
        const size_t total = static_cast<size_t>(W.N) * static_cast<size_t>(W.K);
        const int blocks = static_cast<int>((total + 255u) / 256u);
        mg_vis_cuda::mg_vis_dequant_mxfp8_bf16_kernel<<<blocks, 256, 0, stream>>>(
            W.fp8, W.sc_u8, vis.d_w_deq, W.N, W.K);
        w_bf16 = vis.d_w_deq;
    } else if (W.kind == MuseGlimmerVisionLinearCuda::Kind::NvFp4) {
        launch_mg_dequant_nvfp4_to_bf16(W.nvfp4.fp4, W.nvfp4.sc, W.nvfp4.global_scale, vis.d_w_deq, W.N, W.K, stream);
        w_bf16 = vis.d_w_deq;
    }
    const float alpha = 1.0f;
    const float beta = 0.0f;
    MG_CHECK_CUBLAS(cublasGemmEx(
        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        W.N, M, W.K,
        &alpha,
        w_bf16, CUDA_R_16BF, W.K,
        A, CUDA_R_16BF, W.K,
        &beta,
        C, CUDA_R_16BF, W.N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

__nv_bfloat16* MuseGlimmerModel::encode_image_cuda(const PreprocessedImage& img) {
    if (img.content_hash != 0u) {
        for (const auto& ce : vis.cache) {
            if (ce.hash == img.content_hash && ce.tokens == img.num_tokens() && ce.embeds) {
                return ce.embeds;
            }
        }
    }
    const int H_grid = img.vit_grid_h;
    const int W_grid = img.vit_grid_w;
    const int N = H_grid * W_grid;
    const int D = vis.cfg.hidden_size;
    const int I = vis.cfg.intermediate_size;
    const int H = vis.cfg.num_attention_heads;
    const int HD = vis.cfg.head_dim();
    const int Pdim = vis.cfg.patch_dim();
    const int f2 = vis.cfg.merge_size * vis.cfg.merge_size;
    const int M = N / f2;
    const int MD = D * f2;
    const int AD = vis.cfg.projector_hidden_size;
    const int TD = vis.cfg.text_hidden_size;

    struct CudaTempGuard {
        std::vector<void*> ptrs;
        ~CudaTempGuard() {
            for (void* p : ptrs) {
                if (p) (void)cudaFree(p);
            }
        }
    } temp_guard;
    auto alloc_tmp = [&](size_t bytes) -> void* {
        void* p = nullptr;
        MG_CHECK_CUDA(cudaMalloc(&p, std::max<size_t>(16u, bytes)));
        temp_guard.ptrs.push_back(p);
        return p;
    };
    auto upload_tmp = [&](const void* src, size_t bytes) -> void* {
        void* p = alloc_tmp(bytes);
        MG_CHECK_CUDA(cudaMemcpyAsync(p, src, bytes, cudaMemcpyHostToDevice, stream));
        return p;
    };

    std::vector<uint16_t> h_patches_bf16(img.patches_f32.size());
    for (size_t i = 0; i < img.patches_f32.size(); ++i) {
        uint32_t bits = 0u;
        std::memcpy(&bits, &img.patches_f32[i], 4);
        h_patches_bf16[i] = static_cast<uint16_t>((bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16);
    }

    const auto interp = muse_glimmer_vision::build_pos_interp(H_grid, W_grid, vis.cfg.pos_emb_height);
    const auto win = muse_glimmer_vision::build_window_index(H_grid, W_grid, vis.cfg.window_patches());
    const auto rope = muse_glimmer_vision::build_rope_cos_sin(H_grid, W_grid, win.window_index, HD, vis.cfg.rope_theta);
    const auto shuf = muse_glimmer_vision::build_pixel_shuffle_index(H_grid, W_grid, vis.cfg.merge_size);
    const std::vector<int32_t> cu_full = {0, N};

    __nv_bfloat16* b_patches = reinterpret_cast<__nv_bfloat16*>(upload_tmp(h_patches_bf16.data(), h_patches_bf16.size() * 2u));
    int32_t* b_iidx = reinterpret_cast<int32_t*>(upload_tmp(interp.indices.data(), interp.indices.size() * sizeof(int32_t)));
    float* b_iwt = reinterpret_cast<float*>(upload_tmp(interp.weights.data(), interp.weights.size() * sizeof(float)));
    int32_t* b_widx = reinterpret_cast<int32_t*>(upload_tmp(win.window_index.data(), win.window_index.size() * sizeof(int32_t)));
    int32_t* b_ridx = reinterpret_cast<int32_t*>(upload_tmp(win.reverse_index.data(), win.reverse_index.size() * sizeof(int32_t)));
    int32_t* b_cu_win = reinterpret_cast<int32_t*>(upload_tmp(win.cu_window_seqlens.data(), win.cu_window_seqlens.size() * sizeof(int32_t)));
    int32_t* b_cu_full = reinterpret_cast<int32_t*>(upload_tmp(cu_full.data(), cu_full.size() * sizeof(int32_t)));
    float* b_cos = reinterpret_cast<float*>(upload_tmp(rope.cos_half.data(), rope.cos_half.size() * sizeof(float)));
    float* b_sin = reinterpret_cast<float*>(upload_tmp(rope.sin_half.data(), rope.sin_half.size() * sizeof(float)));
    int32_t* b_shuf_idx = reinterpret_cast<int32_t*>(upload_tmp(shuf.data(), shuf.size() * sizeof(int32_t)));

    __nv_bfloat16* b_cur = reinterpret_cast<__nv_bfloat16*>(alloc_tmp(static_cast<size_t>(N) * D * 2u));
    __nv_bfloat16* b_norm = reinterpret_cast<__nv_bfloat16*>(alloc_tmp(static_cast<size_t>(N) * D * 2u));
    __nv_bfloat16* b_sub = reinterpret_cast<__nv_bfloat16*>(alloc_tmp(static_cast<size_t>(N) * D * 2u));
    __nv_bfloat16* b_q = reinterpret_cast<__nv_bfloat16*>(alloc_tmp(static_cast<size_t>(N) * D * 2u));
    __nv_bfloat16* b_k = reinterpret_cast<__nv_bfloat16*>(alloc_tmp(static_cast<size_t>(N) * D * 2u));
    __nv_bfloat16* b_v = reinterpret_cast<__nv_bfloat16*>(alloc_tmp(static_cast<size_t>(N) * D * 2u));
    __nv_bfloat16* b_ao = reinterpret_cast<__nv_bfloat16*>(alloc_tmp(static_cast<size_t>(N) * D * 2u));
    __nv_bfloat16* b_mid = reinterpret_cast<__nv_bfloat16*>(alloc_tmp(static_cast<size_t>(N) * I * 2u));
    __nv_bfloat16* b_shuf = reinterpret_cast<__nv_bfloat16*>(alloc_tmp(static_cast<size_t>(M) * MD * 2u));
    __nv_bfloat16* b_a1 = reinterpret_cast<__nv_bfloat16*>(alloc_tmp(static_cast<size_t>(M) * AD * 2u));
    __nv_bfloat16* b_a2 = reinterpret_cast<__nv_bfloat16*>(alloc_tmp(static_cast<size_t>(M) * AD * 2u));
    __nv_bfloat16* b_proj_raw = reinterpret_cast<__nv_bfloat16*>(alloc_tmp(static_cast<size_t>(M) * TD * 2u));

    struct CudaPtrGuard {
        __nv_bfloat16* ptr = nullptr;
        ~CudaPtrGuard() {
            if (ptr) (void)cudaFree(ptr);
        }
        __nv_bfloat16* release() {
            __nv_bfloat16* p = ptr;
            ptr = nullptr;
            return p;
        }
    } final_guard;
    MG_CHECK_CUDA(cudaMalloc(&final_guard.ptr, static_cast<size_t>(M) * static_cast<size_t>(TD) * sizeof(__nv_bfloat16)));
    __nv_bfloat16* b_final = final_guard.ptr;

    const float alpha = 1.0f;
    const float beta = 0.0f;
    MG_CHECK_CUBLAS(cublasGemmEx(
        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        D, N, Pdim,
        &alpha,
        vis.patch_w, CUDA_R_16BF, Pdim,
        b_patches, CUDA_R_16BF, Pdim,
        &beta,
        b_cur, CUDA_R_16BF, D,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));

    mg_vis_cuda::mg_vis_add_pos_interp_kernel<<<dim3((D + 255) / 256, N), 256, 0, stream>>>(
        b_cur, vis.pos_emb, b_iidx, b_iwt, N, D);
    mg_vis_cuda::mg_vis_layernorm_kernel<<<N, 256, 0, stream>>>(
        b_cur, vis.ln_pre_w, vis.ln_pre_b, b_norm, N, D, vis.cfg.layer_norm_eps);
    mg_vis_cuda::mg_vis_gather_rows_kernel<<<dim3((D + 255) / 256, N), 256, 0, stream>>>(
        b_norm, b_widx, b_cur, N, D);

    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(HD));
    const int n_win_segs = static_cast<int>(win.cu_window_seqlens.size() - 1u);

    for (int l = 0; l < vis.cfg.num_hidden_layers; ++l) {
        const auto& lw = vis.layers[static_cast<size_t>(l)];
        mg_vis_cuda::mg_vis_layernorm_kernel<<<N, 256, 0, stream>>>(
            b_cur, lw.norm1_w, lw.norm1_b, b_norm, N, D, vis.cfg.layer_norm_eps);
        run_vision_linear_cuda(N, b_norm, lw.q_proj, b_q);
        run_vision_linear_cuda(N, b_norm, lw.k_proj, b_k);
        run_vision_linear_cuda(N, b_norm, lw.v_proj, b_v);
        mg_vis_cuda::mg_vis_rope_qkv_kernel<<<dim3(H, N), HD / 2, 0, stream>>>(
            b_q, b_k, b_v, lw.q_bias, lw.k_bias, lw.v_bias, b_cos, b_sin, N, H, HD);
        const bool full = vis.cfg.is_full(l);
        mg_vis_cuda::mg_vis_attn_varlen_kernel<<<dim3(H, N), 128, 0, stream>>>(
            b_q, b_k, b_v, full ? b_cu_full : b_cu_win, b_ao, N, H, HD, full ? 1 : n_win_segs, attn_scale);
        run_vision_linear_cuda(N, b_ao, lw.o_proj, b_sub);
        mg_vis_cuda::mg_vis_bias_gelu_kernel<<<dim3((D + 255) / 256, N), 256, 0, stream>>>(
            b_sub, lw.o_bias, b_cur, N, D, 1, 0, 1);
        std::swap(b_cur, b_sub);

        mg_vis_cuda::mg_vis_layernorm_kernel<<<N, 256, 0, stream>>>(
            b_cur, lw.norm2_w, lw.norm2_b, b_norm, N, D, vis.cfg.layer_norm_eps);
        run_vision_linear_cuda(N, b_norm, lw.fc1, b_mid);
        mg_vis_cuda::mg_vis_bias_gelu_kernel<<<dim3((I + 255) / 256, N), 256, 0, stream>>>(
            b_mid, lw.fc1_bias, nullptr, N, I, 1, 1, 0);
        run_vision_linear_cuda(N, b_mid, lw.fc2, b_sub);
        mg_vis_cuda::mg_vis_bias_gelu_kernel<<<dim3((D + 255) / 256, N), 256, 0, stream>>>(
            b_sub, lw.fc2_bias, b_cur, N, D, 1, 0, 1);
        std::swap(b_cur, b_sub);
    }

    mg_vis_cuda::mg_vis_gather_rows_kernel<<<dim3((D + 255) / 256, N), 256, 0, stream>>>(
        b_cur, b_ridx, b_norm, N, D);
    mg_vis_cuda::mg_vis_layernorm_kernel<<<N, 256, 0, stream>>>(
        b_norm, vis.ln_post_w, vis.ln_post_b, b_cur, N, D, vis.cfg.layer_norm_eps);
    mg_vis_cuda::mg_vis_pixel_shuffle_kernel<<<dim3((D + 63) / 64, M), dim3(f2, 64), 0, stream>>>(
        b_cur, b_shuf_idx, b_shuf, M, D, f2);

    run_vision_linear_cuda(M, b_shuf, vis.adapter_fc1, b_a1);
    mg_vis_cuda::mg_vis_bias_gelu_kernel<<<dim3((AD + 255) / 256, M), 256, 0, stream>>>(
        b_a1, nullptr, nullptr, M, AD, 0, 1, 0);
    run_vision_linear_cuda(M, b_a1, vis.adapter_fc2, b_a2);
    mg_vis_cuda::mg_vis_bias_gelu_kernel<<<dim3((AD + 255) / 256, M), 256, 0, stream>>>(
        b_a2, nullptr, nullptr, M, AD, 0, 1, 0);
    run_vision_linear_cuda(M, b_a2, vis.proj, b_proj_raw);
    mg_vis_cuda::mg_vis_rmsnorm_noscale_kernel<<<M, 256, 0, stream>>>(
        b_proj_raw, b_final, M, TD, vis.cfg.text_rms_norm_eps);

    MG_CHECK_CUDA(cudaStreamSynchronize(stream));

    __nv_bfloat16* out_ptr = final_guard.release();
    if (img.content_hash != 0u) {
        if (vis.cache.size() >= 4u) {
            if (vis.cache.front().embeds) (void)cudaFree(vis.cache.front().embeds);
            vis.cache.erase(vis.cache.begin());
        }
        vis.cache.push_back({img.content_hash, img.num_tokens(), out_ptr});
    }
    return out_ptr;
}

bool MuseGlimmerModel::slot_vision_overlaps_cuda(int slot_id, int start_pos, int T) const {
    if (!vis.loaded || slot_id < 0 || slot_id >= static_cast<int>(vis.slots.size())) return false;
    const auto& sv = vis.slots[static_cast<size_t>(slot_id)];
    if (!sv.embeds || sv.spans.empty()) return false;
    const int seg_end = start_pos + T;
    for (const auto& sp : sv.spans) {
        if (std::max(start_pos, sp.token_start) < std::min(seg_end, sp.token_start + sp.tokens)) {
            return true;
        }
    }
    return false;
}

void MuseGlimmerModel::splice_vision_rows_cuda(int slot_id, int start_pos, int T, int D) {
    if (!vis.loaded || slot_id < 0 || slot_id >= static_cast<int>(vis.slots.size())) return;
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess && cap_st != cudaStreamCaptureStatusNone) return;
    const auto& sv = vis.slots[static_cast<size_t>(slot_id)];
    if (!sv.embeds || sv.spans.empty()) return;
    const int seg_end = start_pos + T;
    for (const auto& sp : sv.spans) {
        const int ov0 = std::max(start_pos, sp.token_start);
        const int ov1 = std::min(seg_end, sp.token_start + sp.tokens);
        if (ov0 >= ov1) continue;
        const int count = ov1 - ov0;
        mg_vis_cuda::mg_vis_splice_image_rows_kernel<<<dim3((D + 255) / 256, count), 256, 0, stream>>>(
            d_hidden, sv.embeds, ov0 - start_pos, sp.first_row + (ov0 - sp.token_start), count, D);
    }
}

bool MuseGlimmerModel::preprocess_images(const json::Value& req, std::vector<PreprocessedImage>& images) const {
    const muse_glimmer_vision::VisionConfig default_cfg;
    return muse_glimmer_vision::preprocess_request(req, vis.loaded ? vis.cfg : default_cfg, images);
}

void MuseGlimmerModel::prepare_slot_vision(
    int slot_id, const std::vector<PreprocessedImage>& images,
    const std::vector<int32_t>& prompt_ids, int32_t image_token_id) {
    if (!vis.loaded) throw std::runtime_error("prepare_slot_vision: vision encoder not loaded");
    if (slot_id < 0 || slot_id >= max_slots) throw std::runtime_error("prepare_slot_vision: invalid slot_id");
    if (images.empty()) {
        clear_slot_vision(slot_id);
        return;
    }
    auto& sv = vis.slots[static_cast<size_t>(slot_id)];
    if (sv.embeds) {
        (void)cudaFree(sv.embeds);
        sv.embeds = nullptr;
    }
    sv.spans = muse_glimmer_vision::find_spans(prompt_ids, images, image_token_id);
    size_t total_rows = 0;
    for (const auto& sp : sv.spans) total_rows += static_cast<size_t>(sp.tokens);
    const size_t row_bytes = static_cast<size_t>(cfg.hidden_size) * sizeof(__nv_bfloat16);
    MG_CHECK_CUDA(cudaMalloc(&sv.embeds, std::max<size_t>(16u, total_rows * row_bytes)));
    for (const auto& sp : sv.spans) {
        const auto& img = images[static_cast<size_t>(sp.image)];
        __nv_bfloat16* one = encode_image_cuda(img);
        MG_CHECK_CUDA(cudaMemcpyAsync(
            sv.embeds + static_cast<size_t>(sp.first_row) * cfg.hidden_size,
            one, static_cast<size_t>(sp.tokens) * row_bytes, cudaMemcpyDeviceToDevice, stream));
        if (img.content_hash == 0u) {
            MG_CHECK_CUDA(cudaStreamSynchronize(stream));
            (void)cudaFree(one);
        }
    }
    MG_CHECK_CUDA(cudaStreamSynchronize(stream));
    if (tp_size > 1 && tp_rank == 0) {
        std::vector<uint16_t> h_embeds(total_rows * static_cast<size_t>(cfg.hidden_size));
        if (total_rows > 0u) {
            MG_CHECK_CUDA(cudaMemcpy(
                h_embeds.data(), sv.embeds, total_rows * row_bytes, cudaMemcpyDeviceToHost));
        }
        MgTpCmd cmd{};
        cmd.op = MgTpOp::SetSlotVision;
        cmd.slot_id = slot_id;
        cmd.T = static_cast<int32_t>(total_rows);
        cmd.start_pos = static_cast<int32_t>(sv.spans.size());
        tp_comm.ctrl.broadcast_bytes(&cmd, sizeof(cmd));
        if (!sv.spans.empty()) {
            tp_comm.ctrl.broadcast_bytes(
                sv.spans.data(), sv.spans.size() * sizeof(muse_glimmer_vision::ImageSpan));
        }
        if (!h_embeds.empty()) {
            tp_comm.ctrl.broadcast_bytes(h_embeds.data(), h_embeds.size() * sizeof(uint16_t));
        }
    }
}

void MuseGlimmerModel::set_slot_vision_local(
    int slot_id,
    const std::vector<muse_glimmer_vision::ImageSpan>& spans,
    const uint16_t* h_embeds,
    size_t total_rows) {
    if (slot_id < 0 || slot_id >= static_cast<int>(vis.slots.size())) return;
    clear_slot_vision_local(slot_id);
    if (spans.empty() || total_rows == 0u || !h_embeds) return;
    auto& sv = vis.slots[static_cast<size_t>(slot_id)];
    sv.spans = spans;
    const size_t row_bytes = static_cast<size_t>(cfg.hidden_size) * sizeof(__nv_bfloat16);
    MG_CHECK_CUDA(cudaMalloc(&sv.embeds, std::max<size_t>(16u, total_rows * row_bytes)));
    MG_CHECK_CUDA(cudaMemcpyAsync(
        sv.embeds, h_embeds, total_rows * row_bytes, cudaMemcpyHostToDevice, stream));
    MG_CHECK_CUDA(cudaStreamSynchronize(stream));
}

void MuseGlimmerModel::clear_slot_vision_local(int slot_id) {
    if (slot_id < 0 || slot_id >= static_cast<int>(vis.slots.size())) return;
    auto& sv = vis.slots[static_cast<size_t>(slot_id)];
    if (sv.embeds) {
        (void)cudaFree(sv.embeds);
        sv.embeds = nullptr;
    }
    sv.spans.clear();
}

void MuseGlimmerModel::clear_slot_vision(int slot_id) {
    if (tp_size > 1 && tp_rank == 0) {
        MgTpCmd cmd{};
        cmd.op = MgTpOp::ClearSlotVision;
        cmd.slot_id = slot_id;
        tp_comm.ctrl.broadcast_bytes(&cmd, sizeof(cmd));
    }
    clear_slot_vision_local(slot_id);
}

}
