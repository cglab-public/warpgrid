#include "ss_decoder.hpp"
#include "../gguf_loader.hpp"
#include "kernels.cuh"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace wg3d::cuda {

namespace {

#define SSD_CUDA_CHECK(expr)                                                                     \
    do {                                                                                         \
        cudaError_t _err = (expr);                                                               \
        if (_err != cudaSuccess) {                                                               \
            throw std::runtime_error(std::string("wg3d ss_dec CUDA error: ") +                   \
                                     cudaGetErrorString(_err));                                  \
        }                                                                                        \
    } while (0)

#define SSD_CUBLAS_CHECK(expr)                                                                   \
    do {                                                                                         \
        cublasStatus_t _st = (expr);                                                             \
        if (_st != CUBLAS_STATUS_SUCCESS) {                                                      \
            throw std::runtime_error("wg3d ss_dec cuBLAS error: " + std::to_string((int)_st));   \
        }                                                                                        \
    } while (0)

// ChannelLayerNorm(eps=1e-5, affine) + SiLU on voxel-major [N, C] FP32 -> [N, C] FP32
__global__ void k_chln_silu_f32(const float* __restrict__ x,
                                const float* __restrict__ w,
                                const float* __restrict__ b,
                                float* __restrict__ out,
                                int N, int C) {
    int v = blockIdx.x;
    if (v >= N) return;
    int tid = threadIdx.x;
    const float* row = x + (size_t)v * C;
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
        sm[0] = rsqrtf(t / (float)C + 1e-5f);
    }
    __syncthreads();
    float inv = sm[0];

    float* dst = out + (size_t)v * C;
    for (int c = tid; c < C; c += blockDim.x) {
        float val = (row[c] - mean) * inv * w[c] + b[c];
        dst[c] = val / (1.0f + expf(-val));
    }
}

// 3D im2col for voxel-major input [R, R, R, IC] FP32 -> [n_vox, IC * 27] FP16
// Output row for voxel (x, y, z) lays out [ic][kx][ky][kz] matching PyTorch/GGML [OC, IC, 3, 3, 3].
__global__ void k_im2col_3d_f16(const float* __restrict__ in, __half* __restrict__ col,
                                int R, int IC, int x_start, int nx) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t n_vox = (size_t)nx * R * R;
    size_t k_dim = (size_t)IC * 27u;
    size_t tot = n_vox * k_dim;
    if (idx >= tot) return;

    size_t v = idx / k_dim;
    int k = (int)(idx % k_dim);
    int ic = k / 27;
    int tap = k % 27;
    int dx = (tap / 9) - 1;
    int dy = ((tap / 3) % 3) - 1;
    int dz = (tap % 3) - 1;

    int lx = (int)(v / ((size_t)R * R));
    int ly = (int)((v / R) % R);
    int lz = (int)(v % R);
    int sx = x_start + lx + dx;
    int sy = ly + dy;
    int sz = lz + dz;

    float val = 0.0f;
    if (sx >= 0 && sx < R && sy >= 0 && sy < R && sz >= 0 && sz < R) {
        val = in[(((size_t)sx * R + sy) * R + sz) * IC + ic];
    }
    col[idx] = __float2half(val);
}

__global__ void k_add_bias_and_skip_f32(float* dst,
                                        const float* y,
                                        const float* __restrict__ bias,
                                        const float* skip,
                                        int N, int C) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)N * C;
    if (idx >= tot) return;
    float v = y[idx] + bias[idx % (size_t)C];
    if (skip) v += skip[idx];
    dst[idx] = v;
}

// 3D PixelShuffle (scale 2): voxel-major [R, R, R, Co*8] -> [2R, 2R, 2R, Co]
// c = co*8 + s0*4 + s1*2 + s2; s0->x, s1->y, s2->z.
__global__ void k_pixel_shuffle_3d(const float* __restrict__ in, float* __restrict__ out,
                                   int R, int Co) {
    int R2 = 2 * R;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)R2 * R2 * R2 * Co;
    if (idx >= tot) return;

    int co = (int)(idx % (size_t)Co);
    size_t v = idx / (size_t)Co;
    int ox = (int)(v / ((size_t)R2 * R2));
    int oy = (int)((v / R2) % R2);
    int oz = (int)(v % R2);

    int ix = ox >> 1, iy = oy >> 1, iz = oz >> 1;
    int s = ((ox & 1) << 2) | ((oy & 1) << 1) | (oz & 1);
    int cc = co * 8 + s;
    out[idx] = in[(((size_t)ix * R + iy) * R + iz) * (Co * 8) + cc];
}

}  // namespace

std::vector<float> ss_decode_cuda(const std::string& ss_dec_gguf_path,
                                  const std::vector<float>& z_tok_major) {
    if (z_tok_major.size() != 4096u * 8u) {
        throw std::runtime_error("wg3d ss_decode_cuda: expected 4096*8 floats");
    }

    GgufModel gm;
    gm.open(ss_dec_gguf_path);

    cudaStream_t stream = nullptr;
    cublasHandle_t cublas = nullptr;
    SSD_CUDA_CHECK(cudaStreamCreate(&stream));
    SSD_CUBLAS_CHECK(cublasCreate(&cublas));
    SSD_CUBLAS_CHECK(cublasSetStream(cublas, stream));

    // Helper: Conv3d (3x3x3, pad=1) on voxel-major [R, R, R, IC] -> [R, R, R, OC], optional +skip.
    // Weight in GGUF is [3, 3, 3, IC*OC] F16 -> row-major [OC, IC*27] F16 directly!
    __half* d_w = nullptr;
    __half* d_col = nullptr;
    float* d_bias = nullptr;
    float* d_nw = nullptr;
    float* d_nb = nullptr;
    size_t d_w_cap = 0, d_col_cap = 0;

    SSD_CUDA_CHECK(cudaMalloc(&d_bias, 1024 * sizeof(float)));
    SSD_CUDA_CHECK(cudaMalloc(&d_nw, 512 * sizeof(float)));
    SSD_CUDA_CHECK(cudaMalloc(&d_nb, 512 * sizeof(float)));

    auto ensure_w = [&](size_t elems) {
        if (elems > d_w_cap) {
            if (d_w) cudaFree(d_w);
            SSD_CUDA_CHECK(cudaMalloc(&d_w, elems * sizeof(__half)));
            d_w_cap = elems;
        }
    };
    auto ensure_col = [&](size_t elems) {
        if (elems > d_col_cap) {
            if (d_col) cudaFree(d_col);
            SSD_CUDA_CHECK(cudaMalloc(&d_col, elems * sizeof(__half)));
            d_col_cap = elems;
        }
    };

    std::vector<float> tmp_f32;
    auto conv3d = [&](const std::string& p, const float* d_in, float* d_work_out,
                      float* d_final_dst, const float* d_skip, int R, int IC, int OC) {
        const TensorView& wtv = gm.tensor(p + ".weight");
        const size_t k_dim = (size_t)IC * 27u;
        const size_t w_elems = (size_t)OC * k_dim;
        if (wtv.numel != w_elems || wtv.type != ink::GgmlType::F16) {
            throw std::runtime_error("wg3d ss_dec: unexpected conv weight " + p);
        }
        ensure_w(w_elems);
        SSD_CUDA_CHECK(cudaMemcpy(d_w, wtv.data, w_elems * sizeof(__half), cudaMemcpyHostToDevice));
        gm.load_tensor_f32(p + ".bias", tmp_f32);
        SSD_CUDA_CHECK(cudaMemcpy(d_bias, tmp_f32.data(), (size_t)OC * 4, cudaMemcpyHostToDevice));

        // Chunk along X so im2col stays <= 128 MiB even at R=64
        const size_t bytes_per_x = (size_t)R * R * k_dim * sizeof(__half);
        int x_chunk = (int)std::max<size_t>(1, (128ull * 1024 * 1024) / std::max<size_t>(bytes_per_x, 1));
        x_chunk = std::min(x_chunk, R);
        ensure_col((size_t)x_chunk * R * R * k_dim);

        const float alpha = 1.0f, beta = 0.0f;
        for (int x0 = 0; x0 < R; x0 += x_chunk) {
            int nx = std::min(x_chunk, R - x0);
            int nvox = nx * R * R;
            size_t tot = (size_t)nvox * k_dim;
            k_im2col_3d_f16<<<(int)((tot + 255u) / 256u), 256, 0, stream>>>(
                d_in, d_col, R, IC, x0, nx);

            float* y_ptr = d_work_out + (size_t)x0 * R * R * OC;
            SSD_CUBLAS_CHECK(cublasGemmEx(
                cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                OC, nvox, (int)k_dim,
                &alpha,
                d_w, CUDA_R_16F, (int)k_dim,
                d_col, CUDA_R_16F, (int)k_dim,
                &beta,
                y_ptr, CUDA_R_32F, OC,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));

            float* dst_ptr = d_final_dst + (size_t)x0 * R * R * OC;
            const float* sk_ptr = d_skip ? (d_skip + (size_t)x0 * R * R * OC) : nullptr;
            size_t y_tot = (size_t)nvox * OC;
            k_add_bias_and_skip_f32<<<(int)((y_tot + 255u) / 256u), 256, 0, stream>>>(
                dst_ptr, y_ptr, d_bias, sk_ptr, nvox, OC);
        }
        SSD_CUDA_CHECK(cudaStreamSynchronize(stream));
    };

    auto chln_silu = [&](const std::string& p, const float* d_in, float* d_out, int N, int C) {
        gm.load_tensor_f32(p + ".weight", tmp_f32);
        SSD_CUDA_CHECK(cudaMemcpy(d_nw, tmp_f32.data(), (size_t)C * 4, cudaMemcpyHostToDevice));
        gm.load_tensor_f32(p + ".bias", tmp_f32);
        SSD_CUDA_CHECK(cudaMemcpy(d_nb, tmp_f32.data(), (size_t)C * 4, cudaMemcpyHostToDevice));
        int threads = (C >= 128) ? 256 : 32;
        k_chln_silu_f32<<<N, threads, 0, stream>>>(d_in, d_nw, d_nb, d_out, N, C);
        SSD_CUDA_CHECK(cudaStreamSynchronize(stream));
    };

    auto resblock = [&](const std::string& p, float* d_x, float* d_tmp1, float* d_tmp2, int R, int C) {
        int N = R * R * R;
        chln_silu(p + ".norm1", d_x, d_tmp1, N, C);
        conv3d(p + ".conv1", d_tmp1, d_tmp2, d_tmp2, nullptr, R, C, C);
        chln_silu(p + ".norm2", d_tmp2, d_tmp1, N, C);
        conv3d(p + ".conv2", d_tmp1, d_tmp2, d_x, d_x, R, C, C);  // d_x = conv2(d_tmp1) + bias + d_x
    };

    // Segment 1: R=16, 8 -> 512 -> 4 resblocks -> 1024 -> PixelShuffle -> [32^3, 128]
    float *d_a = nullptr, *d_b = nullptr, *d_c = nullptr;
    SSD_CUDA_CHECK(cudaMalloc(&d_a, 4096u * 1024u * 4));
    SSD_CUDA_CHECK(cudaMalloc(&d_b, 4096u * 1024u * 4));
    SSD_CUDA_CHECK(cudaMalloc(&d_c, 4096u * 1024u * 4));

    SSD_CUDA_CHECK(cudaMemcpy(d_a, z_tok_major.data(), z_tok_major.size() * 4, cudaMemcpyHostToDevice));
    conv3d("input_layer", d_a, d_b, d_b, nullptr, 16, 8, 512);
    resblock("middle_block.0", d_b, d_a, d_c, 16, 512);
    resblock("middle_block.1", d_b, d_a, d_c, 16, 512);
    resblock("blocks.0",       d_b, d_a, d_c, 16, 512);
    resblock("blocks.1",       d_b, d_a, d_c, 16, 512);
    conv3d("blocks.2.conv", d_b, d_a, d_a, nullptr, 16, 512, 1024);

    // PixelShuffle [16^3, 1024] -> [32^3, 128] (4,194,304 floats = 16 MiB)
    cudaFree(d_b); cudaFree(d_c);
    SSD_CUDA_CHECK(cudaMalloc(&d_b, 32768u * 256u * 4));
    SSD_CUDA_CHECK(cudaMalloc(&d_c, 32768u * 256u * 4));
    {
        size_t tot = 32768u * 128u;
        k_pixel_shuffle_3d<<<(int)((tot + 255u) / 256u), 256, 0, stream>>>(d_a, d_b, 16, 128);
        SSD_CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    cudaFree(d_a);
    SSD_CUDA_CHECK(cudaMalloc(&d_a, 32768u * 256u * 4));

    // Segment 2: R=32, 128 -> 2 resblocks -> 256 -> PixelShuffle -> [64^3, 32]
    resblock("blocks.3", d_b, d_a, d_c, 32, 128);
    resblock("blocks.4", d_b, d_a, d_c, 32, 128);
    conv3d("blocks.5.conv", d_b, d_a, d_a, nullptr, 32, 128, 256);

    // PixelShuffle [32^3, 256] -> [64^3, 32] (8,388,608 floats = 32 MiB)
    cudaFree(d_b); cudaFree(d_c);
    SSD_CUDA_CHECK(cudaMalloc(&d_b, 262144u * 32u * 4));
    SSD_CUDA_CHECK(cudaMalloc(&d_c, 262144u * 32u * 4));
    {
        size_t tot = 262144u * 32u;
        k_pixel_shuffle_3d<<<(int)((tot + 255u) / 256u), 256, 0, stream>>>(d_a, d_b, 32, 32);
        SSD_CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    cudaFree(d_a);
    SSD_CUDA_CHECK(cudaMalloc(&d_a, 262144u * 32u * 4));

    // Segment 3: R=64, 32 -> 2 resblocks -> out_layer.0 + SiLU -> out_layer.2 -> [64^3, 1]
    resblock("blocks.6", d_b, d_a, d_c, 64, 32);
    resblock("blocks.7", d_b, d_a, d_c, 64, 32);
    chln_silu("out_layer.0", d_b, d_a, 262144, 32);
    conv3d("out_layer.2", d_a, d_b, d_b, nullptr, 64, 32, 1);

    std::vector<float> logits(262144u);
    SSD_CUDA_CHECK(cudaMemcpy(logits.data(), d_b, logits.size() * 4, cudaMemcpyDeviceToHost));

    cudaFree(d_a); cudaFree(d_b); cudaFree(d_c);
    if (d_w) cudaFree(d_w);
    if (d_col) cudaFree(d_col);
    cudaFree(d_bias); cudaFree(d_nw); cudaFree(d_nb);
    cublasDestroy(cublas);
    cudaStreamDestroy(stream);
    return logits;
}

std::vector<std::array<int, 3>> ss_coords_from_logits(const std::vector<float>& logits,
                                                      int src_res, int out_res) {
    const int S = src_res;
    const int r = src_res / out_res;
    auto occ = [&](int x, int y, int z) {
        return logits[((size_t)x * S + y) * S + z] > 0.0f;
    };
    std::vector<std::array<int, 3>> out;
    for (int x = 0; x < out_res; ++x) {
        for (int y = 0; y < out_res; ++y) {
            for (int z = 0; z < out_res; ++z) {
                bool active = false;
                for (int i = 0; i < r && !active; ++i) {
                    for (int j = 0; j < r && !active; ++j) {
                        for (int k = 0; k < r; ++k) {
                            if (occ(x * r + i, y * r + j, z * r + k)) {
                                active = true;
                                break;
                            }
                        }
                    }
                }
                if (active) out.push_back({x, y, z});
            }
        }
    }
    return out;
}

}  // namespace wg3d::cuda
