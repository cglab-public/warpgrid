#include "sparse_decoder.hpp"
#include "../gguf_loader.hpp"
#include "kernels.cuh"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace wg3d::cuda {

namespace {

#define SPD_CUDA_CHECK(expr)                                                                     \
    do {                                                                                         \
        cudaError_t _err = (expr);                                                               \
        if (_err != cudaSuccess) {                                                               \
            throw std::runtime_error(std::string("wg3d sparse_dec CUDA error at ") + __FILE__ +  \
                                     ":" + std::to_string(__LINE__) + ": " +                     \
                                     cudaGetErrorString(_err));                                  \
        }                                                                                        \
    } while (0)

#define SPD_CUBLAS_CHECK(expr)                                                                   \
    do {                                                                                         \
        cublasStatus_t _st = (expr);                                                             \
        if (_st != CUBLAS_STATUS_SUCCESS) {                                                      \
            throw std::runtime_error("wg3d sparse_dec cuBLAS error: " + std::to_string((int)_st)); \
        }                                                                                        \
    } while (0)

double probe_vram_mib() {
    size_t f = 0, t = 0;
    if (cudaMemGetInfo(&f, &t) != cudaSuccess) return 0.0;
    return (double)(t - f) / (1024.0 * 1024.0);
}

// Gather tap t of sparse features [N_src + 1, Ci] FP16 -> [nr, Ci] FP16 using local neighbor indices [nr].
// Sentinel index N_src points to a zero row in src_f16 (so no branch divergence on channel loads!).
__global__ void k_sparse_gather_f16(const __half* __restrict__ src_f16,
                                    const int32_t* __restrict__ tap_nbr,
                                    __half* __restrict__ dst_f16,
                                    int nr, int Ci) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)nr * (size_t)Ci;
    if (idx >= tot) return;
    int r = (int)(idx / (size_t)Ci);
    int c = (int)(idx % (size_t)Ci);
    int src_row = tap_nbr[r];
    dst_f16[idx] = src_f16[(size_t)src_row * (size_t)Ci + c];
}

__global__ void k_f32_to_f16(const float* __restrict__ src, __half* __restrict__ dst, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half(src[i]);
}

__global__ void k_add_bias_vec_f32(float* __restrict__ y, const float* __restrict__ bias, int nr, int C) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)nr * (size_t)C;
    if (idx >= tot) return;
    y[idx] += bias[idx % (size_t)C];
}

// Fused LN(eps=1e-6, optional affine) + optional SiLU -> FP32 (or FP16)
__global__ void k_sparse_ln_silu(const float* __restrict__ x,
                                 const float* __restrict__ w,
                                 const float* __restrict__ b,
                                 float* __restrict__ out_f32,
                                 __half* __restrict__ out_f16,
                                 int nr, int C, float eps, bool do_silu) {
    int r = blockIdx.x;
    if (r >= nr) return;
    int tid = threadIdx.x;
    const float* row = x + (size_t)r * (size_t)C;

    float sum = 0.0f;
    for (int c = tid; c < C; c += blockDim.x) sum += row[c];
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
    __shared__ float sm[8];
    int wid = tid >> 5, lane = tid & 31;
    if (lane == 0) sm[wid] = sum;
    __syncthreads();
    if (tid == 0) {
        float t = 0.0f;
        for (int i = 0; i < (blockDim.x >> 5); ++i) t += sm[i];
        sm[0] = t / (float)C;
    }
    __syncthreads();
    float mean = sm[0];

    float vs = 0.0f;
    for (int c = tid; c < C; c += blockDim.x) {
        float d = row[c] - mean;
        vs = fmaf(d, d, vs);
    }
    for (int off = 16; off > 0; off >>= 1) vs += __shfl_xor_sync(0xFFFFFFFFu, vs, off);
    if (lane == 0) sm[wid] = vs;
    __syncthreads();
    if (tid == 0) {
        float t = 0.0f;
        for (int i = 0; i < (blockDim.x >> 5); ++i) t += sm[i];
        sm[0] = rsqrtf(t / (float)C + eps);
    }
    __syncthreads();
    float inv = sm[0];

    for (int c = tid; c < C; c += blockDim.x) {
        float v = (row[c] - mean) * inv;
        if (w) v *= w[c];
        if (b) v += b[c];
        if (do_silu) v = v / (1.0f + expf(-v));
        size_t oidx = (size_t)r * (size_t)C + c;
        if (out_f32) out_f32[oidx] = v;
        if (out_f16) out_f16[oidx] = __float2half(v);
    }
}

__global__ void k_bias_silu_f16(const float* __restrict__ in_f32, const float* __restrict__ bias,
                                __half* __restrict__ out_f16, int nr, int D) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)nr * (size_t)D;
    if (idx >= tot) return;
    float v = in_f32[idx] + bias[idx % (size_t)D];
    v = v / (1.0f + expf(-v));
    out_f16[idx] = __float2half(v);
}

__global__ void k_add_bias_residual_f32(float* out,
                                        const float* __restrict__ sub,
                                        const float* __restrict__ bias,
                                        const float* res,
                                        int nr, int C) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)nr * (size_t)C;
    if (idx >= tot) return;
    out[idx] = sub[idx] + bias[idx % (size_t)C] + res[idx];
}

// Gather surviving octants from conv1 output [nr, 8*Cout] -> [mc, Cout]
__global__ void k_c2s_gather_octants(const float* __restrict__ conv1_out,
                                     const int32_t* __restrict__ idx_local,
                                     float* __restrict__ out,
                                     int mc, int Cout) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)mc * (size_t)Cout;
    if (idx >= tot) return;
    int m = (int)(idx / (size_t)Cout);
    int c = (int)(idx % (size_t)Cout);
    int src_col = idx_local[m];
    out[idx] = conv1_out[(size_t)src_col * (size_t)Cout + c];
}

struct CompactNeighbors {
    std::vector<int32_t> table;    // tap-major [27 * nr], local indices, sentinel = globals.size()
    std::vector<int32_t> globals;  // local row -> global row in full host table
};

CompactNeighbors compact_neighbors_host(const std::vector<int32_t>& full_nbr, int full_n,
                                        int r0, int nr, int sentinel) {
    CompactNeighbors cn;
    cn.table.resize((size_t)27 * (size_t)nr);
    std::unordered_map<int32_t, int32_t> remap;
    remap.reserve((size_t)nr * 2 + 16);
    for (int t = 0; t < 27; ++t) {
        const int32_t* src_t = full_nbr.data() + (size_t)t * (size_t)full_n + r0;
        int32_t* dst_t = cn.table.data() + (size_t)t * (size_t)nr;
        for (int j = 0; j < nr; ++j) {
            int32_t g = src_t[j];
            if (g == sentinel) {
                dst_t[j] = -1;
            } else {
                auto [it, inserted] = remap.emplace(g, (int32_t)cn.globals.size());
                if (inserted) cn.globals.push_back(g);
                dst_t[j] = it->second;
            }
        }
    }
    const int32_t local_sentinel = (int32_t)cn.globals.size();
    for (int32_t& x : cn.table) if (x < 0) x = local_sentinel;
    return cn;
}

// Persistent GPU workspace for tiled/streamed SparseUnetVaeDecoder (bounded VRAM <= 4.8 GiB)
struct SparseDecoderCtx {
    cudaStream_t stream = nullptr;
    cublasHandle_t cublas = nullptr;
    double peak_vram_mib = 0.0;

    // Reusable dynamically-grown scratch buffers (freed on destruction)
    __half* d_w_f16 = nullptr;    size_t cap_w_f16 = 0;
    float* d_b_f32 = nullptr;     size_t cap_b_f32 = 0;
    float* d_nw = nullptr;        size_t cap_nw = 0;
    float* d_nb = nullptr;        size_t cap_nb = 0;
    float* d_src_f32 = nullptr;   size_t cap_src_f32 = 0;
    __half* d_src_f16 = nullptr;  size_t cap_src_f16 = 0;
    __half* d_gath_f16 = nullptr; size_t cap_gath_f16 = 0;
    float* d_acc_f32 = nullptr;   size_t cap_acc_f32 = 0;
    float* d_tmp_f32 = nullptr;   size_t cap_tmp_f32 = 0;
    __half* d_tmp_f16 = nullptr;  size_t cap_tmp_f16 = 0;
    int32_t* d_nbr = nullptr;     size_t cap_nbr = 0;
    int32_t* d_idx = nullptr;     size_t cap_idx = 0;
    float* d_res_f32 = nullptr;   size_t cap_res_f32 = 0;

    SparseDecoderCtx() {
        SPD_CUDA_CHECK(cudaStreamCreate(&stream));
        SPD_CUBLAS_CHECK(cublasCreate(&cublas));
        SPD_CUBLAS_CHECK(cublasSetStream(cublas, stream));
    }
    ~SparseDecoderCtx() {
        auto freep = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        freep(d_w_f16); freep(d_b_f32); freep(d_nw); freep(d_nb);
        freep(d_src_f32); freep(d_src_f16); freep(d_gath_f16);
        freep(d_acc_f32); freep(d_tmp_f32); freep(d_tmp_f16);
        freep(d_nbr); freep(d_idx); freep(d_res_f32);
        if (cublas) cublasDestroy(cublas);
        if (stream) cudaStreamDestroy(stream);
    }

    template <typename T>
    void ensure(T*& ptr, size_t& cap, size_t need) {
        if (need <= cap) return;
        if (ptr) { cudaFree(ptr); ptr = nullptr; }
        SPD_CUDA_CHECK(cudaMalloc(&ptr, need * sizeof(T)));
        cap = need;
        peak_vram_mib = std::max(peak_vram_mib, probe_vram_mib());
    }

    // Upload a GGUF weight matrix (F16 or Q4_0 or F32) to d_w_f16 on GPU.
    void load_w_f16(const GgufModel& gm, const std::string& name) {
        const TensorView& tv = gm.tensor(name);
        ensure(d_w_f16, cap_w_f16, (size_t)tv.numel);
        if (tv.type == ink::GgmlType::F16) {
            SPD_CUDA_CHECK(cudaMemcpy(d_w_f16, tv.data, (size_t)tv.numel * sizeof(__half),
                                      cudaMemcpyHostToDevice));
        } else {
            std::vector<float> tmp;
            gm.load_tensor_f32(name, tmp);
            std::vector<__half> h16(tmp.size());
            for (size_t i = 0; i < tmp.size(); ++i) h16[i] = __float2half(tmp[i]);
            SPD_CUDA_CHECK(cudaMemcpy(d_w_f16, h16.data(), h16.size() * sizeof(__half),
                                      cudaMemcpyHostToDevice));
        }
    }

    void load_vec_f32(const GgufModel& gm, const std::string& name, float*& ptr, size_t& cap) {
        std::vector<float> tmp;
        gm.load_tensor_f32(name, tmp);
        ensure(ptr, cap, tmp.size());
        SPD_CUDA_CHECK(cudaMemcpy(ptr, tmp.data(), tmp.size() * sizeof(float), cudaMemcpyHostToDevice));
    }

    // Submanifold 3x3x3 conv via 27-tap strided FP16 Tensor Core GEMM with FP32 accumulation!
    // d_src_f16 has shape [nsrc + 1, Ci] (row nsrc == zeros).
    // d_nbr has shape [27, nr] (tap-major local indices in [0..nsrc]).
    // d_w_f16 has shape [Co, 27, Ci] (GGML [Ci, 27, Co] -> stride lda = 27*Ci!).
    // Output written to d_acc_f32 [nr, Co] (+ bias).
    void submconv3d_gpu(int nr, int Ci, int Co) {
        ensure(d_gath_f16, cap_gath_f16, (size_t)nr * (size_t)Ci);
        ensure(d_acc_f32, cap_acc_f32, (size_t)nr * (size_t)Co);

        const float alpha = 1.0f;
        const int lda = 27 * Ci;
        const size_t gath_tot = (size_t)nr * (size_t)Ci;
        const int gath_grid = (int)((gath_tot + 255u) / 256u);

        for (int t = 0; t < 27; ++t) {
            const int32_t* tap_nbr = d_nbr + (size_t)t * (size_t)nr;
            k_sparse_gather_f16<<<gath_grid, 256, 0, stream>>>(d_src_f16, tap_nbr, d_gath_f16, nr, Ci);

            const float beta = (t == 0) ? 0.0f : 1.0f;
            SPD_CUBLAS_CHECK(cublasGemmEx(
                cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                Co, nr, Ci,
                &alpha,
                d_w_f16 + (size_t)t * (size_t)Ci, CUDA_R_16F, lda,
                d_gath_f16, CUDA_R_16F, Ci,
                &beta,
                d_acc_f32, CUDA_R_32F, Co,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        }

        size_t y_tot = (size_t)nr * (size_t)Co;
        k_add_bias_vec_f32<<<(int)((y_tot + 255u) / 256u), 256, 0, stream>>>(d_acc_f32, d_b_f32, nr, Co);
    }

    // Per-voxel linear (optional non-affine LN(1e-5) first) streamed over host features.
    std::vector<float> linear_rows(const GgufModel& gm, const std::string& prefix,
                                   const std::vector<float>& in, int Cin, int Cout, int N,
                                   bool pre_norm, const SparseDecodeOptions& opts) {
        load_w_f16(gm, prefix + ".weight");
        load_vec_f32(gm, prefix + ".bias", d_b_f32, cap_b_f32);

        const size_t per_vox = (size_t)(Cin + Cout) * sizeof(float);
        int chunk = (int)std::max<size_t>(1, (opts.chunk_budget_mib * 1024ull * 1024ull) / std::max<size_t>(per_vox, 1));
        chunk = std::min(chunk, 131072);
        chunk = std::min(chunk, N);

        std::vector<float> out((size_t)N * (size_t)Cout);
        const float alpha = 1.0f, beta = 0.0f;
        for (int r0 = 0; r0 < N; r0 += chunk) {
            int nr = std::min(chunk, N - r0);
            ensure(d_src_f32, cap_src_f32, (size_t)nr * (size_t)Cin);
            ensure(d_tmp_f16, cap_tmp_f16, (size_t)nr * (size_t)Cin);
            ensure(d_acc_f32, cap_acc_f32, (size_t)nr * (size_t)Cout);

            SPD_CUDA_CHECK(cudaMemcpyAsync(d_src_f32, in.data() + (size_t)r0 * (size_t)Cin,
                                           (size_t)nr * (size_t)Cin * 4, cudaMemcpyHostToDevice, stream));
            if (pre_norm) {
                int threads = (Cin >= 128) ? 256 : 64;
                k_sparse_ln_silu<<<nr, threads, 0, stream>>>(
                    d_src_f32, nullptr, nullptr, nullptr, d_tmp_f16, nr, Cin, 1e-5f, false);
            } else {
                size_t tot = (size_t)nr * (size_t)Cin;
                k_f32_to_f16<<<(int)((tot + 255u) / 256u), 256, 0, stream>>>(d_src_f32, d_tmp_f16, tot);
            }
            SPD_CUBLAS_CHECK(cublasGemmEx(
                cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                Cout, nr, Cin,
                &alpha,
                d_w_f16, CUDA_R_16F, Cin,
                d_tmp_f16, CUDA_R_16F, Cin,
                &beta,
                d_acc_f32, CUDA_R_32F, Cout,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            size_t y_tot = (size_t)nr * (size_t)Cout;
            k_add_bias_vec_f32<<<(int)((y_tot + 255u) / 256u), 256, 0, stream>>>(d_acc_f32, d_b_f32, nr, Cout);
            SPD_CUDA_CHECK(cudaMemcpyAsync(out.data() + (size_t)r0 * (size_t)Cout, d_acc_f32,
                                           y_tot * 4, cudaMemcpyDeviceToHost, stream));
            SPD_CUDA_CHECK(cudaStreamSynchronize(stream));
        }
        return out;
    }

    // Run one SparseConvNeXtBlock3d on host feature table h [N, C] -> updated h [N, C].
    // Uses on-device whole-table input when N*C*2 <= 384 MiB (Stages 0, 1, 2, 3!), eliminating
    // host compaction/re-upload overhead while still chunking the 4C MLP to stay under budget!
    void run_convnext_block(const GgufModel& gm, const std::string& prefix,
                            std::vector<float>& h, int C,
                            const std::vector<int32_t>& nbr, int N,
                            const SparseDecodeOptions& opts) {
        const size_t full_f16_bytes = (size_t)(N + 1) * (size_t)C * sizeof(__half);
        const bool resident_src = (full_f16_bytes <= 384ull * 1024ull * 1024ull);

        const size_t per_vox_mlp = (size_t)(4 * C) * sizeof(float);
        int chunk = (int)std::max<size_t>(1, (opts.chunk_budget_mib * 1024ull * 1024ull) / std::max<size_t>(per_vox_mlp, 1));
        chunk = std::min(chunk, opts.max_chunk_voxels);
        chunk = std::min(chunk, N);

        // If full input fits in <= 384 MiB FP16, upload once for all chunks!
        if (resident_src) {
            ensure(d_src_f16, cap_src_f16, (size_t)(N + 1) * (size_t)C);
            // Convert in chunks to avoid allocating full FP32 on GPU
            for (int r0 = 0; r0 < N; r0 += chunk) {
                int nr = std::min(chunk, N - r0);
                ensure(d_src_f32, cap_src_f32, (size_t)nr * (size_t)C);
                SPD_CUDA_CHECK(cudaMemcpyAsync(d_src_f32, h.data() + (size_t)r0 * (size_t)C,
                                               (size_t)nr * (size_t)C * 4, cudaMemcpyHostToDevice, stream));
                size_t tot = (size_t)nr * (size_t)C;
                k_f32_to_f16<<<(int)((tot + 255u) / 256u), 256, 0, stream>>>(
                    d_src_f32, d_src_f16 + (size_t)r0 * (size_t)C, tot);
            }
            SPD_CUDA_CHECK(cudaMemsetAsync(d_src_f16 + (size_t)N * (size_t)C, 0,
                                           (size_t)C * sizeof(__half), stream));
            SPD_CUDA_CHECK(cudaStreamSynchronize(stream));
        }

        // Load block weights: conv (F16), norm (F32), mlp.0 (Q4->F16), mlp.2 (Q4->F16)
        // Note: conv weight is largest (up to 56 MB); load conv first, or reload per chunk?
        // Better: run conv for chunk, then load mlp weights? Wait: if chunk count is small (1..24),
        // keeping mlp.0 & mlp.2 in separate small device buffers (~16 MB max!) avoids reloading ANY weights!
        load_w_f16(gm, prefix + ".conv.weight");
        load_vec_f32(gm, prefix + ".conv.bias", d_b_f32, cap_b_f32);
        load_vec_f32(gm, prefix + ".norm.weight", d_nw, cap_nw);
        load_vec_f32(gm, prefix + ".norm.bias", d_nb, cap_nb);

        // Small dedicated buffers for this block's MLP weights & biases (<= 16 MiB total!)
        __half *d_mlp0_w = nullptr, *d_mlp2_w = nullptr;
        float *d_mlp0_b = nullptr, *d_mlp2_b = nullptr;
        auto upload_mlp_w = [&](const std::string& name, __half*& dst) {
            std::vector<float> tmp;
            gm.load_tensor_f32(name, tmp);
            std::vector<__half> h16(tmp.size());
            for (size_t i = 0; i < tmp.size(); ++i) h16[i] = __float2half(tmp[i]);
            SPD_CUDA_CHECK(cudaMalloc(&dst, h16.size() * sizeof(__half)));
            SPD_CUDA_CHECK(cudaMemcpy(dst, h16.data(), h16.size() * sizeof(__half), cudaMemcpyHostToDevice));
        };
        auto upload_mlp_b = [&](const std::string& name, float*& dst) {
            std::vector<float> tmp;
            gm.load_tensor_f32(name, tmp);
            SPD_CUDA_CHECK(cudaMalloc(&dst, tmp.size() * sizeof(float)));
            SPD_CUDA_CHECK(cudaMemcpy(dst, tmp.data(), tmp.size() * sizeof(float), cudaMemcpyHostToDevice));
        };
        upload_mlp_w(prefix + ".mlp.0.weight", d_mlp0_w);
        upload_mlp_b(prefix + ".mlp.0.bias",   d_mlp0_b);
        upload_mlp_w(prefix + ".mlp.2.weight", d_mlp2_w);
        upload_mlp_b(prefix + ".mlp.2.bias",   d_mlp2_b);

        std::vector<float> h_out(h.size());
        std::vector<int32_t> chunk_nbr;
        const float alpha = 1.0f, beta = 0.0f;

        for (int r0 = 0; r0 < N; r0 += chunk) {
            int nr = std::min(chunk, N - r0);
            ensure(d_nbr, cap_nbr, (size_t)27 * (size_t)nr);

            if (resident_src) {
                chunk_nbr.resize((size_t)27 * (size_t)nr);
                for (int t = 0; t < 27; ++t) {
                    std::memcpy(chunk_nbr.data() + (size_t)t * (size_t)nr,
                                nbr.data() + (size_t)t * (size_t)N + r0,
                                (size_t)nr * sizeof(int32_t));
                }
                SPD_CUDA_CHECK(cudaMemcpyAsync(d_nbr, chunk_nbr.data(),
                                               chunk_nbr.size() * sizeof(int32_t),
                                               cudaMemcpyHostToDevice, stream));
            } else {
                CompactNeighbors cn = compact_neighbors_host(nbr, N, r0, nr, N);
                const size_t nsrc = cn.globals.size();
                std::vector<__half> local_f16((nsrc + 1) * (size_t)C, __float2half(0.0f));
                for (size_t li = 0; li < nsrc; ++li) {
                    const float* sp = h.data() + (size_t)cn.globals[li] * (size_t)C;
                    __half* dp = local_f16.data() + li * (size_t)C;
                    for (int c = 0; c < C; ++c) dp[c] = __float2half(sp[c]);
                }
                ensure(d_src_f16, cap_src_f16, local_f16.size());
                SPD_CUDA_CHECK(cudaMemcpyAsync(d_src_f16, local_f16.data(),
                                               local_f16.size() * sizeof(__half),
                                               cudaMemcpyHostToDevice, stream));
                SPD_CUDA_CHECK(cudaMemcpyAsync(d_nbr, cn.table.data(),
                                               cn.table.size() * sizeof(int32_t),
                                               cudaMemcpyHostToDevice, stream));
            }

            // 1) Submanifold 3x3x3 conv -> d_acc_f32 [nr, C]
            submconv3d_gpu(nr, C, C);

            // 2) LayerNorm(1e-6, affine) -> d_tmp_f16 [nr, C]
            ensure(d_tmp_f16, cap_tmp_f16, (size_t)nr * (size_t)(4 * C));
            ensure(d_tmp_f32, cap_tmp_f32, (size_t)nr * (size_t)(4 * C));
            int threads = (C >= 128) ? 256 : 64;
            k_sparse_ln_silu<<<nr, threads, 0, stream>>>(
                d_acc_f32, d_nw, d_nb, nullptr, d_tmp_f16, nr, C, 1e-6f, false);

            // 3) MLP.0 [nr, C] -> [nr, 4C] + bias + SiLU -> d_tmp_f16 [nr, 4C]
            SPD_CUBLAS_CHECK(cublasGemmEx(
                cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                4 * C, nr, C,
                &alpha,
                d_mlp0_w, CUDA_R_16F, C,
                d_tmp_f16, CUDA_R_16F, C,
                &beta,
                d_tmp_f32, CUDA_R_32F, 4 * C,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            size_t mid_tot = (size_t)nr * (size_t)(4 * C);
            k_bias_silu_f16<<<(int)((mid_tot + 255u) / 256u), 256, 0, stream>>>(
                d_tmp_f32, d_mlp0_b, d_tmp_f16, nr, 4 * C);

            // 4) MLP.2 [nr, 4C] -> [nr, C] + bias + residual
            SPD_CUBLAS_CHECK(cublasGemmEx(
                cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                C, nr, 4 * C,
                &alpha,
                d_mlp2_w, CUDA_R_16F, 4 * C,
                d_tmp_f16, CUDA_R_16F, 4 * C,
                &beta,
                d_acc_f32, CUDA_R_32F, C,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));

            ensure(d_res_f32, cap_res_f32, (size_t)nr * (size_t)C);
            SPD_CUDA_CHECK(cudaMemcpyAsync(d_res_f32, h.data() + (size_t)r0 * (size_t)C,
                                           (size_t)nr * (size_t)C * 4, cudaMemcpyHostToDevice, stream));
            size_t out_tot = (size_t)nr * (size_t)C;
            k_add_bias_residual_f32<<<(int)((out_tot + 255u) / 256u), 256, 0, stream>>>(
                d_res_f32, d_acc_f32, d_mlp2_b, d_res_f32, nr, C);
            SPD_CUDA_CHECK(cudaMemcpyAsync(h_out.data() + (size_t)r0 * (size_t)C, d_res_f32,
                                           out_tot * 4, cudaMemcpyDeviceToHost, stream));
            SPD_CUDA_CHECK(cudaStreamSynchronize(stream));
        }

        peak_vram_mib = std::max(peak_vram_mib, probe_vram_mib());
        cudaFree(d_mlp0_w); cudaFree(d_mlp0_b);
        cudaFree(d_mlp2_w); cudaFree(d_mlp2_b);
        h = std::move(h_out);
    }

    // Run one SparseResBlockC2S3d: subdiv -> norm1+SiLU -> conv1(C->8*Cout) -> octant gather ->
    // norm2(no affine)+SiLU -> conv2(Cout->Cout) + repeat_interleave skip!
    void run_c2s_block(const GgufModel& gm, const std::string& prefix,
                       std::vector<float>& h_in, int Cin,
                       std::vector<std::array<int, 3>>& coords, int Cout,
                       const std::vector<int32_t>& nbr,
                       const std::vector<uint8_t>* ext_subdiv,
                       std::vector<uint8_t>* subdiv_out,
                       const SparseDecodeOptions& opts) {
        const int N = (int)coords.size();

        // 1) Predict subdivision mask [N, 8] from RAW h_in (or use external guide_subdiv)
        std::vector<float> subdiv_logits;
        if (!ext_subdiv) {
            subdiv_logits = linear_rows(gm, prefix + ".to_subdiv", h_in, Cin, 8, N, false, opts);
        }

        const int K = Cin / 8;
        const int R = Cout / K;
        std::vector<uint8_t> mask_used((size_t)N * 8u);
        std::vector<std::array<int, 3>> nc;
        std::vector<int32_t> gidx;
        std::vector<int32_t> mstart((size_t)N + 1u);
        nc.reserve((size_t)N * 4u);
        gidx.reserve((size_t)N * 4u);
        for (int i = 0; i < N; ++i) {
            mstart[(size_t)i] = (int32_t)gidx.size();
            int x = coords[(size_t)i][0], y = coords[(size_t)i][1], z = coords[(size_t)i][2];
            for (int o = 0; o < 8; ++o) {
                bool on = ext_subdiv ? ((*ext_subdiv)[(size_t)i * 8u + o] != 0)
                                     : (subdiv_logits[(size_t)i * 8u + o] > 0.0f);
                mask_used[(size_t)i * 8u + o] = on ? 1u : 0u;
                if (!on) continue;
                nc.push_back({2 * x + (o & 1), 2 * y + ((o >> 1) & 1), 2 * z + ((o >> 2) & 1)});
                gidx.push_back(8 * i + o);
            }
        }
        mstart[(size_t)N] = (int32_t)gidx.size();
        const int M = (int)nc.size();
        if (M == 0) {
            throw std::runtime_error("wg3d c2s: subdivision produced 0 active voxels in " + prefix);
        }
        if (subdiv_out) *subdiv_out = std::move(mask_used);
        std::vector<float>().swap(subdiv_logits);

        // 2) norm1 (affine, eps=1e-6) + SiLU -> host FP16 table hnorm_f16 [N + 1, Cin]
        // (Half the RAM and directly ready for conv1!)
        load_vec_f32(gm, prefix + ".norm1.weight", d_nw, cap_nw);
        load_vec_f32(gm, prefix + ".norm1.bias", d_nb, cap_nb);
        std::vector<__half> hnorm_f16((size_t)(N + 1) * (size_t)Cin, __float2half(0.0f));
        {
            int nchunk = std::min(N, 65536);
            int threads = (Cin >= 128) ? 256 : 64;
            for (int r0 = 0; r0 < N; r0 += nchunk) {
                int nr = std::min(nchunk, N - r0);
                ensure(d_src_f32, cap_src_f32, (size_t)nr * (size_t)Cin);
                ensure(d_tmp_f16, cap_tmp_f16, (size_t)nr * (size_t)Cin);
                SPD_CUDA_CHECK(cudaMemcpyAsync(d_src_f32, h_in.data() + (size_t)r0 * (size_t)Cin,
                                               (size_t)nr * (size_t)Cin * 4, cudaMemcpyHostToDevice, stream));
                k_sparse_ln_silu<<<nr, threads, 0, stream>>>(
                    d_src_f32, d_nw, d_nb, nullptr, d_tmp_f16, nr, Cin, 1e-6f, true);
                SPD_CUDA_CHECK(cudaMemcpyAsync(hnorm_f16.data() + (size_t)r0 * (size_t)Cin, d_tmp_f16,
                                               (size_t)nr * (size_t)Cin * sizeof(__half),
                                               cudaMemcpyDeviceToHost, stream));
                SPD_CUDA_CHECK(cudaStreamSynchronize(stream));
            }
        }

        // 3) conv1 [Cin -> 8*Cout] -> gather active octants -> norm2(no affine, 1e-6)+SiLU -> hn_f16 [M+1, Cout]
        load_w_f16(gm, prefix + ".conv1.weight");
        load_vec_f32(gm, prefix + ".conv1.bias", d_b_f32, cap_b_f32);

        const size_t full_norm_bytes = hnorm_f16.size() * sizeof(__half);
        const bool resident_norm = (full_norm_bytes <= 384ull * 1024ull * 1024ull);
        if (resident_norm) {
            ensure(d_src_f16, cap_src_f16, hnorm_f16.size());
            SPD_CUDA_CHECK(cudaMemcpy(d_src_f16, hnorm_f16.data(), full_norm_bytes, cudaMemcpyHostToDevice));
        }

        const size_t per_vox1 = (size_t)(8 * Cout) * sizeof(float);
        int chunk1 = (int)std::max<size_t>(1, (opts.chunk_budget_mib * 1024ull * 1024ull) / std::max<size_t>(per_vox1, 1));
        chunk1 = std::min(chunk1, opts.max_chunk_voxels);
        chunk1 = std::min(chunk1, N);

        std::vector<__half> hn_f16((size_t)(M + 1) * (size_t)Cout, __float2half(0.0f));
        std::vector<int32_t> chunk_nbr, idx_local;

        for (int r0 = 0; r0 < N; r0 += chunk1) {
            int r1 = std::min(r0 + chunk1, N);
            int nr = r1 - r0;
            int m0 = mstart[(size_t)r0], m1 = mstart[(size_t)r1];
            int mc = m1 - m0;
            if (mc == 0) continue;

            ensure(d_nbr, cap_nbr, (size_t)27 * (size_t)nr);
            if (resident_norm) {
                chunk_nbr.resize((size_t)27 * (size_t)nr);
                for (int t = 0; t < 27; ++t) {
                    std::memcpy(chunk_nbr.data() + (size_t)t * (size_t)nr,
                                nbr.data() + (size_t)t * (size_t)N + r0,
                                (size_t)nr * sizeof(int32_t));
                }
                SPD_CUDA_CHECK(cudaMemcpyAsync(d_nbr, chunk_nbr.data(),
                                               chunk_nbr.size() * sizeof(int32_t),
                                               cudaMemcpyHostToDevice, stream));
            } else {
                CompactNeighbors cn = compact_neighbors_host(nbr, N, r0, nr, N);
                const size_t nsrc = cn.globals.size();
                std::vector<__half> loc((nsrc + 1) * (size_t)Cin, __float2half(0.0f));
                for (size_t li = 0; li < nsrc; ++li) {
                    std::memcpy(loc.data() + li * (size_t)Cin,
                                hnorm_f16.data() + (size_t)cn.globals[li] * (size_t)Cin,
                                (size_t)Cin * sizeof(__half));
                }
                ensure(d_src_f16, cap_src_f16, loc.size());
                SPD_CUDA_CHECK(cudaMemcpyAsync(d_src_f16, loc.data(), loc.size() * sizeof(__half),
                                               cudaMemcpyHostToDevice, stream));
                SPD_CUDA_CHECK(cudaMemcpyAsync(d_nbr, cn.table.data(), cn.table.size() * sizeof(int32_t),
                                               cudaMemcpyHostToDevice, stream));
            }

            // conv1 -> d_acc_f32 [nr, 8*Cout]
            submconv3d_gpu(nr, Cin, 8 * Cout);

            // Gather surviving octants -> d_tmp_f32 [mc, Cout] -> LN(1e-6, no affine)+SiLU -> d_tmp_f16 [mc, Cout]
            idx_local.resize((size_t)mc);
            for (int j = 0; j < mc; ++j) idx_local[(size_t)j] = gidx[(size_t)m0 + j] - 8 * r0;
            ensure(d_idx, cap_idx, (size_t)mc);
            ensure(d_tmp_f32, cap_tmp_f32, (size_t)mc * (size_t)Cout);
            ensure(d_tmp_f16, cap_tmp_f16, (size_t)mc * (size_t)Cout);
            SPD_CUDA_CHECK(cudaMemcpyAsync(d_idx, idx_local.data(), (size_t)mc * sizeof(int32_t),
                                           cudaMemcpyHostToDevice, stream));
            size_t g_tot = (size_t)mc * (size_t)Cout;
            k_c2s_gather_octants<<<(int)((g_tot + 255u) / 256u), 256, 0, stream>>>(
                d_acc_f32, d_idx, d_tmp_f32, mc, Cout);
            int threads = (Cout >= 128) ? 256 : 64;
            k_sparse_ln_silu<<<mc, threads, 0, stream>>>(
                d_tmp_f32, nullptr, nullptr, nullptr, d_tmp_f16, mc, Cout, 1e-6f, true);
            SPD_CUDA_CHECK(cudaMemcpyAsync(hn_f16.data() + (size_t)m0 * (size_t)Cout, d_tmp_f16,
                                           g_tot * sizeof(__half), cudaMemcpyDeviceToHost, stream));
            SPD_CUDA_CHECK(cudaStreamSynchronize(stream));
        }
        std::vector<__half>().swap(hnorm_f16);

        // 4) Build post-subdivision neighbor table & run conv2 [Cout -> Cout] + repeat_interleave skip
        std::vector<int32_t> nnbr = build_sparse_neighbor_table(nc);
        load_w_f16(gm, prefix + ".conv2.weight");
        load_vec_f32(gm, prefix + ".conv2.bias", d_b_f32, cap_b_f32);

        const size_t full_hn_bytes = hn_f16.size() * sizeof(__half);
        // Even at M = 3.57M, Cout = 64: full_hn_bytes = 457 MiB -> fits easily under 512 MiB!
        const bool resident_hn = (full_hn_bytes <= 512ull * 1024ull * 1024ull);
        if (resident_hn) {
            ensure(d_src_f16, cap_src_f16, hn_f16.size());
            SPD_CUDA_CHECK(cudaMemcpy(d_src_f16, hn_f16.data(), full_hn_bytes, cudaMemcpyHostToDevice));
        }

        const size_t per_vox2 = (size_t)(3 * Cout) * sizeof(float);
        int chunk2 = (int)std::max<size_t>(1, (opts.chunk_budget_mib * 1024ull * 1024ull) / std::max<size_t>(per_vox2, 1));
        chunk2 = std::min(chunk2, 65536);
        chunk2 = std::min(chunk2, M);

        std::vector<float> outv((size_t)M * (size_t)Cout);
        for (int m0 = 0; m0 < M; m0 += chunk2) {
            int nr2 = std::min(chunk2, M - m0);
            ensure(d_nbr, cap_nbr, (size_t)27 * (size_t)nr2);

            if (resident_hn) {
                chunk_nbr.resize((size_t)27 * (size_t)nr2);
                for (int t = 0; t < 27; ++t) {
                    std::memcpy(chunk_nbr.data() + (size_t)t * (size_t)nr2,
                                nnbr.data() + (size_t)t * (size_t)M + m0,
                                (size_t)nr2 * sizeof(int32_t));
                }
                SPD_CUDA_CHECK(cudaMemcpyAsync(d_nbr, chunk_nbr.data(),
                                               chunk_nbr.size() * sizeof(int32_t),
                                               cudaMemcpyHostToDevice, stream));
            } else {
                CompactNeighbors cn = compact_neighbors_host(nnbr, M, m0, nr2, M);
                const size_t nsrc = cn.globals.size();
                std::vector<__half> loc((nsrc + 1) * (size_t)Cout, __float2half(0.0f));
                for (size_t li = 0; li < nsrc; ++li) {
                    std::memcpy(loc.data() + li * (size_t)Cout,
                                hn_f16.data() + (size_t)cn.globals[li] * (size_t)Cout,
                                (size_t)Cout * sizeof(__half));
                }
                ensure(d_src_f16, cap_src_f16, loc.size());
                SPD_CUDA_CHECK(cudaMemcpyAsync(d_src_f16, loc.data(), loc.size() * sizeof(__half),
                                               cudaMemcpyHostToDevice, stream));
                SPD_CUDA_CHECK(cudaMemcpyAsync(d_nbr, cn.table.data(), cn.table.size() * sizeof(int32_t),
                                               cudaMemcpyHostToDevice, stream));
            }

            submconv3d_gpu(nr2, Cout, Cout);
            SPD_CUDA_CHECK(cudaMemcpyAsync(outv.data() + (size_t)m0 * (size_t)Cout, d_acc_f32,
                                           (size_t)nr2 * (size_t)Cout * 4, cudaMemcpyDeviceToHost, stream));
            SPD_CUDA_CHECK(cudaStreamSynchronize(stream));

            // Add channel2spatial(raw h_in) repeat_interleave(R) skip on host
            for (int j = 0; j < nr2; ++j) {
                int mm = m0 + j;
                int src_col = gidx[(size_t)mm];
                const float* sp = h_in.data() + (size_t)src_col * (size_t)K;
                float* dp = outv.data() + (size_t)mm * (size_t)Cout;
                for (int k = 0; k < K; ++k) {
                    float sv = sp[k];
                    int c0 = k * R;
                    for (int r = 0; r < R; ++r) dp[c0 + r] += sv;
                }
            }
        }

        peak_vram_mib = std::max(peak_vram_mib, probe_vram_mib());
        h_in = std::move(outv);
        coords = std::move(nc);
    }
};

std::vector<float> decode_sparse_unet_cuda(const std::string& gguf_path,
                                           const std::vector<float>& latent_dn,
                                           int out_ch,
                                           std::vector<std::array<int, 3>>& coords,
                                           const std::vector<std::vector<uint8_t>>* guide_subs,
                                           std::vector<std::vector<uint8_t>>* subs_out,
                                           bool coords_only,
                                           const SparseDecodeOptions& opts,
                                           double* out_ms,
                                           double* out_peak_vram_mib) {
    const auto t0 = std::chrono::steady_clock::now();
    GgufModel gm;
    gm.open(gguf_path);
    SparseDecoderCtx ctx;

    int N = (int)coords.size();
    std::vector<float> h = ctx.linear_rows(gm, "from_latent", latent_dn, 32, 1024, N, false, opts);

    struct Stage { int C, nblk, Cout, c2si; const char* s; };
    const Stage stages[4] = {
        {1024, 4,  512, 4,  "0"},
        {512,  16, 256, 16, "1"},
        {256,  8,  128, 8,  "2"},
        {128,  4,  64,  4,  "3"},
    };

    for (int si = 0; si < 4; ++si) {
        const Stage& st = stages[si];
        std::vector<int32_t> nbr = build_sparse_neighbor_table(coords);
        if (opts.verbose) {
            std::printf("  [wg3d sparse_dec] stage %d: C=%d nblk=%d N=%d (vram=%.0f MiB)\n",
                        si, st.C, st.nblk, N, ctx.peak_vram_mib);
        }
        for (int j = 0; j < st.nblk; ++j) {
            std::string bp = std::string("blocks.") + st.s + "." + std::to_string(j);
            ctx.run_convnext_block(gm, bp, h, st.C, nbr, N, opts);
        }
        const std::vector<uint8_t>* ext = guide_subs ? &(*guide_subs)[(size_t)si] : nullptr;
        std::vector<uint8_t> sub_mask;
        std::string c2s_p = std::string("blocks.") + st.s + "." + std::to_string(st.c2si);
        ctx.run_c2s_block(gm, c2s_p, h, st.C, coords, st.Cout, nbr, ext,
                          subs_out ? &sub_mask : nullptr, opts);
        if (subs_out) subs_out->push_back(std::move(sub_mask));
        N = (int)coords.size();
    }

    std::vector<float> out;
    if (!coords_only) {
        out = ctx.linear_rows(gm, "output_layer", h, 64, out_ch, N, /*pre_norm=*/true, opts);
    }

    if (out_ms) {
        *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
    if (out_peak_vram_mib) *out_peak_vram_mib = ctx.peak_vram_mib;
    return out;
}

}  // namespace

std::vector<int32_t> build_sparse_neighbor_table(const std::vector<std::array<int, 3>>& coords) {
    const int N = (int)coords.size();
    std::unordered_map<uint64_t, int32_t> cmap;
    cmap.reserve((size_t)N * 2 + 16);
    auto pack = [](int x, int y, int z) -> uint64_t {
        return ((uint64_t)(uint32_t)x << 40) | ((uint64_t)(uint32_t)y << 20) | (uint32_t)z;
    };
    for (int i = 0; i < N; ++i) {
        cmap[pack(coords[(size_t)i][0], coords[(size_t)i][1], coords[(size_t)i][2])] = i;
    }
    std::vector<int32_t> nbr((size_t)27 * (size_t)N, N);
    for (int i = 0; i < N; ++i) {
        int x = coords[(size_t)i][0], y = coords[(size_t)i][1], z = coords[(size_t)i][2];
        for (int kd = 0; kd < 3; ++kd) {
            for (int kh = 0; kh < 3; ++kh) {
                for (int kw = 0; kw < 3; ++kw) {
                    int t = kd * 9 + kh * 3 + kw;
                    auto it = cmap.find(pack(x + kd - 1, y + kh - 1, z + kw - 1));
                    if (it != cmap.end()) nbr[(size_t)t * (size_t)N + i] = it->second;
                }
            }
        }
    }
    return nbr;
}

ShapeDecodeOutput shape_decode_cuda(const std::string& shape_dec_gguf_path,
                                    const std::vector<float>& latent_dn,
                                    const std::vector<std::array<int, 3>>& coords0,
                                    int resolution,
                                    const SparseDecodeOptions& opts) {
    ShapeDecodeOutput so;
    so.coords = coords0;
    so.resolution = resolution;
    so.feats7 = decode_sparse_unet_cuda(shape_dec_gguf_path, latent_dn, 7, so.coords,
                                        nullptr, &so.subdiv_masks, false, opts,
                                        &so.decode_ms, &so.peak_vram_mib);
    return so;
}

std::vector<std::array<int, 3>> shape_upsample_cuda(const std::string& shape_dec_gguf_path,
                                                    const std::vector<float>& latent_dn,
                                                    const std::vector<std::array<int, 3>>& coords0,
                                                    const SparseDecodeOptions& opts) {
    std::vector<std::array<int, 3>> coords = coords0;
    decode_sparse_unet_cuda(shape_dec_gguf_path, latent_dn, 7, coords,
                            nullptr, nullptr, /*coords_only=*/true, opts, nullptr, nullptr);
    return coords;
}

std::vector<float> tex_decode_cuda(const std::string& tex_dec_gguf_path,
                                   const std::vector<float>& tex_latent_dn,
                                   const std::vector<std::array<int, 3>>& coords0,
                                   const std::vector<std::vector<uint8_t>>& guide_subdiv_masks,
                                   const SparseDecodeOptions& opts,
                                   double* out_ms,
                                   double* out_peak_vram_mib) {
    std::vector<std::array<int, 3>> coords = coords0;
    return decode_sparse_unet_cuda(tex_dec_gguf_path, tex_latent_dn, 6, coords,
                                   &guide_subdiv_masks, nullptr, false, opts,
                                   out_ms, out_peak_vram_mib);
}

}  // namespace wg3d::cuda
