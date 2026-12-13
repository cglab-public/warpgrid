#include "dinov3.hpp"
#include "../bg_removal.hpp"
#include "../config.hpp"
#include "../gguf_loader.hpp"
#include "kernels.cuh"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_IMPLEMENTATION
#endif
#ifndef STB_IMAGE_STATIC
#define STB_IMAGE_STATIC
#endif
#ifdef __CUDACC__
#ifndef STBI_NO_SIMD
#define STBI_NO_SIMD
#endif
#endif
#include "../../../../third_party/stb_image.h"

namespace wg3d::cuda {

namespace {

#define DINO_CUDA_CHECK(expr)                                                                    \
    do {                                                                                         \
        cudaError_t _err = (expr);                                                               \
        if (_err != cudaSuccess) {                                                               \
            throw std::runtime_error(std::string("wg3d dinov3 CUDA error: ") +                   \
                                     cudaGetErrorString(_err));                                  \
        }                                                                                        \
    } while (0)

#define DINO_CUBLAS_CHECK(expr)                                                                  \
    do {                                                                                         \
        cublasStatus_t _st = (expr);                                                             \
        if (_st != CUBLAS_STATUS_SUCCESS) {                                                      \
            throw std::runtime_error("wg3d dinov3 cuBLAS error: " + std::to_string((int)_st));   \
        }                                                                                        \
    } while (0)

// Split QKV [N, 3*1024] (no bias) -> head-major Q, K, V [16, N, 64] + 2D NeoX half-split RoPE on Q, K
__global__ void k_dino_qkv_rope2d(const float* __restrict__ qkv,
                                  const float* __restrict__ rcos,
                                  const float* __restrict__ rsin,
                                  float* __restrict__ q_out,
                                  float* __restrict__ k_out,
                                  float* __restrict__ v_out,
                                  int N) {
    int tok = blockIdx.x;
    int h = blockIdx.y;
    int d = threadIdx.x;  // 0..31 (handles d and d+32)
    if (tok >= N || h >= 16) return;

    const int D = 1024;
    const float* row = qkv + (size_t)tok * (size_t)(3 * D);
    const int h_off = h * 64;
    const float* cp = rcos + (size_t)tok * 64u;
    const float* sp = rsin + (size_t)tok * 64u;

    float q0 = row[h_off + d];
    float q1 = row[h_off + d + 32];
    float k0 = row[D + h_off + d];
    float k1 = row[D + h_off + d + 32];
    float v0 = row[2 * D + h_off + d];
    float v1 = row[2 * D + h_off + d + 32];

    const size_t dst = ((size_t)h * (size_t)N + (size_t)tok) * 64u;
    q_out[dst + d]      = q0 * cp[d]      - q1 * sp[d];
    q_out[dst + d + 32] = q1 * cp[d + 32] + q0 * sp[d + 32];
    k_out[dst + d]      = k0 * cp[d]      - k1 * sp[d];
    k_out[dst + d + 32] = k1 * cp[d + 32] + k0 * sp[d + 32];
    v_out[dst + d]      = v0;
    v_out[dst + d + 32] = v1;
}

// Exact FP32 softmax over rows of S [nh, nq, Lk] scaled by 1/sqrt(64) = 0.125
__global__ void k_dino_softmax_rows(float* __restrict__ S, int total_rows, int Lk) {
    int r = blockIdx.x;
    if (r >= total_rows) return;
    int tid = threadIdx.x;
    float* row = S + (size_t)r * (size_t)Lk;
    const float scale = 0.125f;

    float m = -FLT_MAX;
    for (int c = tid; c < Lk; c += blockDim.x) {
        float v = row[c] * scale;
        row[c] = v;
        m = fmaxf(m, v);
    }
    for (int off = 16; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, off));
    __shared__ float sm[8];
    int wid = tid >> 5, lane = tid & 31;
    if (lane == 0) sm[wid] = m;
    __syncthreads();
    if (tid == 0) {
        float bm = -FLT_MAX;
        for (int w = 0; w < (blockDim.x >> 5); ++w) bm = fmaxf(bm, sm[w]);
        sm[0] = bm;
    }
    __syncthreads();
    m = sm[0];

    float sum = 0.0f;
    for (int c = tid; c < Lk; c += blockDim.x) {
        float p = expf(row[c] - m);
        row[c] = p;
        sum += p;
    }
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
    if (lane == 0) sm[wid] = sum;
    __syncthreads();
    if (tid == 0) {
        float bs = 0.0f;
        for (int w = 0; w < (blockDim.x >> 5); ++w) bs += sm[w];
        sm[0] = (bs > 0.0f) ? (1.0f / bs) : 0.0f;
    }
    __syncthreads();
    float inv = sm[0];
    for (int c = tid; c < Lk; c += blockDim.x) row[c] *= inv;
}

// Transpose [nh=16, nq, 64] -> token-major [nq, 1024] at offset q0
__global__ void k_dino_attn_merge(const float* __restrict__ src, float* __restrict__ dst,
                                  int q0, int nq) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)nq * 1024u;
    if (idx >= tot) return;
    int q = (int)(idx / 1024u);
    int col = (int)(idx % 1024u);
    int h = col >> 6;
    int d = col & 63;
    dst[(size_t)(q0 + q) * 1024u + col] = src[((size_t)h * (size_t)nq + (size_t)q) * 64u + d];
}

__global__ void k_dino_bias_gelu_erf(float* __restrict__ x, const float* __restrict__ bias,
                                     int N, int D) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)N * (size_t)D;
    if (idx >= tot) return;
    float v = x[idx] + (bias ? bias[idx % (size_t)D] : 0.0f);
    x[idx] = 0.5f * v * (1.0f + erff(v * 0.7071067811865475244f));
}

__global__ void k_dino_gamma_residual(float* __restrict__ x, const float* __restrict__ sub,
                                      const float* __restrict__ bias, const float* __restrict__ gamma,
                                      int N, int D) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)N * (size_t)D;
    if (idx >= tot) return;
    int c = (int)(idx % (size_t)D);
    float v = sub[idx] + (bias ? bias[c] : 0.0f);
    x[idx] += v * gamma[c];
}

}  // namespace

std::vector<float> normalize_cutout_bilinear(const unsigned char* img, int W, int H, int ch, int S) {
    // High-quality area/bilinear resize matching standard [0,1] ImageNet normalization
    const float mean[3] = {0.485f, 0.456f, 0.406f};
    const float stdv[3] = {0.229f, 0.224f, 0.225f};
    std::vector<float> out((size_t)3 * (size_t)S * (size_t)S);

    for (int y = 0; y < S; ++y) {
        float sy = ((float)y + 0.5f) * (float)H / (float)S - 0.5f;
        sy = std::min(std::max(sy, 0.0f), (float)(H - 1));
        int y0 = (int)std::floor(sy), y1 = std::min(y0 + 1, H - 1);
        float ay = sy - (float)y0;
        for (int x = 0; x < S; ++x) {
            float sx = ((float)x + 0.5f) * (float)W / (float)S - 0.5f;
            sx = std::min(std::max(sx, 0.0f), (float)(W - 1));
            int x0 = (int)std::floor(sx), x1 = std::min(x0 + 1, W - 1);
            float ax = sx - (float)x0;
            const unsigned char* p00 = img + ((size_t)y0 * W + x0) * ch;
            const unsigned char* p10 = img + ((size_t)y0 * W + x1) * ch;
            const unsigned char* p01 = img + ((size_t)y1 * W + x0) * ch;
            const unsigned char* p11 = img + ((size_t)y1 * W + x1) * ch;
            for (int c = 0; c < 3; ++c) {
                float v = (1.0f - ax) * (1.0f - ay) * p00[c] +
                          ax * (1.0f - ay) * p10[c] +
                          (1.0f - ax) * ay * p01[c] +
                          ax * ay * p11[c];
                out[((size_t)c * S + y) * S + x] = (v / 255.0f - mean[c]) / stdv[c];
            }
        }
    }
    return out;
}

std::vector<float> load_cutout_chw(const std::string& image_path, int S) {
    int W = 0, H = 0, ch = 0;
    unsigned char* data = stbi_load(image_path.c_str(), &W, &H, &ch, 4);
    if (!data) {
        throw std::runtime_error("wg3d: failed to load cutout image: " + image_path);
    }
    std::vector<float> chw = normalize_cutout_bilinear(data, W, H, 4, S);
    stbi_image_free(data);
    return chw;
}

std::vector<float> load_image_chw(const std::string& image_path, int S,
                                  const std::string& bg_removal) {
    int W = 0, H = 0, ch = 0;
    unsigned char* img = stbi_load(image_path.c_str(), &W, &H, &ch, 4);
    if (!img) {
        throw std::runtime_error("wg3d: failed to load image: " + image_path);
    }
    if (bg_removal == "none") {
        std::vector<float> chw = normalize_cutout_bilinear(img, W, H, 4, S);
        stbi_image_free(img);
        return chw;
    }

    bool has_alpha = false;
    for (size_t i = 0; i < (size_t)W * (size_t)H; ++i) {
        if (img[4 * i + 3] < 250) {
            has_alpha = true;
            break;
        }
    }

    // Auto-detect already-cropped premultiplied square cutouts (e.g. trellis-cli --bg-only):
    // W == H and all 4 corners are transparent -> avoid double-premultiplying or re-cropping.
    if (bg_removal == "auto" && has_alpha && W == H && W >= 64) {
        const auto corner_a = [&](int x, int y) { return img[((size_t)y * W + x) * 4 + 3]; };
        if (corner_a(0, 0) < 10 && corner_a(W - 1, 0) < 10 &&
            corner_a(0, H - 1) < 10 && corner_a(W - 1, H - 1) < 10) {
            std::vector<float> chw = normalize_cutout_bilinear(img, W, H, 4, S);
            stbi_image_free(img);
            return chw;
        }
    }

    // Adaptive border-seeded studio flood-fill ("auto") / white threshold ("threshold") / explicit alpha
    auto mask = wg3d::compute_auto_alpha_mask(img, W, H, bg_removal);
    const std::vector<float>& alpha = mask.alpha;

    int xmin = W, ymin = H, xmax = -1, ymax = -1;
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            if (alpha[(size_t)y * W + x] > 0.8f) {
                xmin = std::min(xmin, x);
                ymin = std::min(ymin, y);
                xmax = std::max(xmax, x);
                ymax = std::max(ymax, y);
            }
        }
    }
    if (xmax < 0) {
        xmin = 0; ymin = 0; xmax = W - 1; ymax = H - 1;
    }
    int cx = (xmin + xmax) / 2;
    int cy = (ymin + ymax) / 2;
    int half = std::max(1, (int)((std::max(xmax - xmin, ymax - ymin) / 2 + 1) * 1.10f));
    int sz = 2 * half;
    std::vector<unsigned char> crop((size_t)sz * (size_t)sz * 4u, 0);
    for (int y = 0; y < sz; ++y) {
        for (int x = 0; x < sz; ++x) {
            int sx = cx - half + x;
            int sy = cy - half + y;
            if (sx < 0 || sy < 0 || sx >= W || sy >= H) continue;
            float a = std::clamp(alpha[(size_t)sy * W + sx], 0.0f, 1.0f);
            size_t dst = ((size_t)y * sz + x) * 4u;
            size_t src = ((size_t)sy * W + sx) * 4u;
            for (int c = 0; c < 3; ++c) {
                crop[dst + c] = (unsigned char)(img[src + c] * a);
            }
            crop[dst + 3] = (unsigned char)std::lround(255.0f * a);
        }
    }
    stbi_image_free(img);
    return normalize_cutout_bilinear(crop.data(), sz, sz, 4, S);
}

std::vector<float> dinov3_encode_cuda(const std::string& dinov3_gguf_path,
                                      const std::vector<float>& chw, int S) {
    constexpr int D = 1024;
    constexpr int NH = 16;
    constexpr int HD = 64;
    constexpr int NPREFIX = 5;
    constexpr int NLAYERS = 24;
    constexpr float kEps = 1e-5f;

    const int Hp = S / 16;
    const int NP = Hp * Hp;
    const int Ntok = NP + NPREFIX;
    if ((int)chw.size() != 3 * S * S) {
        throw std::runtime_error("wg3d dinov3: chw size mismatch");
    }

    GgufModel gm;
    gm.open(dinov3_gguf_path);

    // Build 2D half-split RoPE tables [Ntok, 64]
    std::vector<float> rcos((size_t)Ntok * HD, 1.0f), rsin((size_t)Ntok * HD, 0.0f);
    float inv[16];
    for (int j = 0; j < 16; ++j) inv[j] = 1.0f / std::pow(100.0f, (float)j / 16.0f);
    const float kTwoPi = 6.283185307179586f;
    for (int p = 0; p < NP; ++p) {
        int h = p / Hp, w = p % Hp;
        float ch = ((h + 0.5f) / (float)Hp) * 2.0f - 1.0f;
        float cw = ((w + 0.5f) / (float)Hp) * 2.0f - 1.0f;
        float ang[32];
        for (int j = 0; j < 16; ++j) {
            ang[j] = kTwoPi * ch * inv[j];
            ang[16 + j] = kTwoPi * cw * inv[j];
        }
        size_t base = (size_t)(p + NPREFIX) * HD;
        for (int d = 0; d < 64; ++d) {
            float a = ang[d % 32];
            rcos[base + d] = std::cos(a);
            rsin[base + d] = std::sin(a);
        }
    }

    // Im2col patches [NP, 3*16*16 = 768] matching patch_embed.proj.weight [16, 16, 3, 1024]
    std::vector<float> patches((size_t)NP * 768u);
    for (int py = 0; py < Hp; ++py) {
        for (int px = 0; px < Hp; ++px) {
            float* dst = patches.data() + ((size_t)py * Hp + px) * 768u;
            for (int c = 0; c < 3; ++c) {
                for (int ky = 0; ky < 16; ++ky) {
                    const float* src = chw.data() + ((size_t)c * S + (py * 16 + ky)) * S + (px * 16);
                    std::memcpy(dst + (c * 16 + ky) * 16, src, 16 * sizeof(float));
                }
            }
        }
    }

    cudaStream_t stream = nullptr;
    cublasHandle_t cublas = nullptr;
    DINO_CUDA_CHECK(cudaStreamCreate(&stream));
    DINO_CUBLAS_CHECK(cublasCreate(&cublas));
    DINO_CUBLAS_CHECK(cublasSetStream(cublas, stream));

    auto sgemm = [&](const float* X, const float* W, float* Y, int M, int N, int K) {
        float alpha = 1.0f, beta = 0.0f;
        DINO_CUBLAS_CHECK(cublasSgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                                      N, M, K, &alpha, W, K, X, K, &beta, Y, N));
    };

    // Allocate reusable device buffers
    const int kAttnChunk = 512;
    float *d_x = nullptr, *d_y = nullptr, *d_qkv = nullptr, *d_q = nullptr, *d_k = nullptr, *d_v = nullptr;
    float *d_s = nullptr, *d_ao_h = nullptr, *d_ao = nullptr, *d_fc = nullptr, *d_sub = nullptr;
    float *d_rcos = nullptr, *d_rsin = nullptr, *d_patches = nullptr, *d_w = nullptr, *d_b = nullptr;
    float *d_nw = nullptr, *d_nb = nullptr, *d_g = nullptr;

    DINO_CUDA_CHECK(cudaMalloc(&d_x,       (size_t)Ntok * D * 4));
    DINO_CUDA_CHECK(cudaMalloc(&d_y,       (size_t)Ntok * D * 4));
    DINO_CUDA_CHECK(cudaMalloc(&d_qkv,     (size_t)Ntok * 3 * D * 4));
    DINO_CUDA_CHECK(cudaMalloc(&d_q,       (size_t)NH * Ntok * HD * 4));
    DINO_CUDA_CHECK(cudaMalloc(&d_k,       (size_t)NH * Ntok * HD * 4));
    DINO_CUDA_CHECK(cudaMalloc(&d_v,       (size_t)NH * Ntok * HD * 4));
    DINO_CUDA_CHECK(cudaMalloc(&d_s,       (size_t)NH * kAttnChunk * Ntok * 4));
    DINO_CUDA_CHECK(cudaMalloc(&d_ao_h,    (size_t)NH * kAttnChunk * HD * 4));
    DINO_CUDA_CHECK(cudaMalloc(&d_ao,      (size_t)Ntok * D * 4));
    DINO_CUDA_CHECK(cudaMalloc(&d_fc,      (size_t)Ntok * 4096u * 4));
    DINO_CUDA_CHECK(cudaMalloc(&d_sub,     (size_t)Ntok * D * 4));
    DINO_CUDA_CHECK(cudaMalloc(&d_rcos,    rcos.size() * 4));
    DINO_CUDA_CHECK(cudaMalloc(&d_rsin,    rsin.size() * 4));
    DINO_CUDA_CHECK(cudaMalloc(&d_patches, patches.size() * 4));
    DINO_CUDA_CHECK(cudaMalloc(&d_w,       4096u * 1024u * 4));
    DINO_CUDA_CHECK(cudaMalloc(&d_b,       4096u * 4));
    DINO_CUDA_CHECK(cudaMalloc(&d_nw,      D * 4));
    DINO_CUDA_CHECK(cudaMalloc(&d_nb,      D * 4));
    DINO_CUDA_CHECK(cudaMalloc(&d_g,       D * 4));

    DINO_CUDA_CHECK(cudaMemcpyAsync(d_rcos, rcos.data(), rcos.size() * 4, cudaMemcpyHostToDevice, stream));
    DINO_CUDA_CHECK(cudaMemcpyAsync(d_rsin, rsin.data(), rsin.size() * 4, cudaMemcpyHostToDevice, stream));
    DINO_CUDA_CHECK(cudaMemcpyAsync(d_patches, patches.data(), patches.size() * 4, cudaMemcpyHostToDevice, stream));

    std::vector<float> tmp;
    auto upload_w = [&](const std::string& name, float* dst) {
        gm.load_tensor_f32(name, tmp);
        DINO_CUDA_CHECK(cudaMemcpy(dst, tmp.data(), tmp.size() * 4, cudaMemcpyHostToDevice));
    };

    // Prefix tokens + patch embed
    upload_w("cls_token", d_x);
    upload_w("reg_token", d_x + D);
    upload_w("patch_embed.proj.weight", d_w);
    upload_w("patch_embed.proj.bias", d_b);
    sgemm(d_patches, d_w, d_x + (size_t)NPREFIX * D, NP, D, 768);
    launch_add_bias_f32(d_x + (size_t)NPREFIX * D, d_b, NP, D, stream);

    // 24 ViT-L/16 blocks
    for (int i = 0; i < NLAYERS; ++i) {
        const std::string b = "blocks." + std::to_string(i);

        // Attention
        upload_w(b + ".norm1.weight", d_nw);
        upload_w(b + ".norm1.bias", d_nb);
        launch_layernorm_f32(d_x, d_nw, d_nb, nullptr, nullptr, d_y, Ntok, D, kEps, stream);

        upload_w(b + ".attn.qkv.weight", d_w);
        sgemm(d_y, d_w, d_qkv, Ntok, 3 * D, D);
        k_dino_qkv_rope2d<<<dim3(Ntok, NH), 32, 0, stream>>>(d_qkv, d_rcos, d_rsin, d_q, d_k, d_v, Ntok);

        // Exact chunked FP32 SDPA over queries: for each chunk [q0..q0+nq),
        // S[h, nq, Ntok] = Q[h, nq, 64] @ K[h, Ntok, 64]^T -> softmax -> O[h, nq, 64] = S @ V[h, Ntok, 64]
        for (int q0 = 0; q0 < Ntok; q0 += kAttnChunk) {
            int nq = std::min(kAttnChunk, Ntok - q0);
            float alpha = 1.0f, beta = 0.0f;
            // S_rm[nq, Ntok] -> S_cm[Ntok, nq] = K_cm[64, Ntok]^T @ Q_cm[64, nq]
            DINO_CUBLAS_CHECK(cublasSgemmStridedBatched(
                cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                Ntok, nq, HD,
                &alpha,
                d_k, HD, (long long)Ntok * HD,
                d_q + (size_t)q0 * HD, HD, (long long)Ntok * HD,
                &beta,
                d_s, Ntok, (long long)nq * Ntok,
                NH));
            k_dino_softmax_rows<<<NH * nq, 256, 0, stream>>>(d_s, NH * nq, Ntok);
            // O_rm[nq, 64] -> O_cm[64, nq] = V_cm[64, Ntok] @ S_cm[Ntok, nq]
            DINO_CUBLAS_CHECK(cublasSgemmStridedBatched(
                cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                HD, nq, Ntok,
                &alpha,
                d_v, HD, (long long)Ntok * HD,
                d_s, Ntok, (long long)nq * Ntok,
                &beta,
                d_ao_h, HD, (long long)nq * HD,
                NH));
            size_t tot = (size_t)nq * D;
            k_dino_attn_merge<<<(int)((tot + 255u) / 256u), 256, 0, stream>>>(d_ao_h, d_ao, q0, nq);
        }

        upload_w(b + ".attn.proj.weight", d_w);
        upload_w(b + ".attn.proj.bias", d_b);
        upload_w(b + ".gamma_1", d_g);
        sgemm(d_ao, d_w, d_sub, Ntok, D, D);
        k_dino_gamma_residual<<<(int)(((size_t)Ntok * D + 255u) / 256u), 256, 0, stream>>>(
            d_x, d_sub, d_b, d_g, Ntok, D);

        // MLP
        upload_w(b + ".norm2.weight", d_nw);
        upload_w(b + ".norm2.bias", d_nb);
        launch_layernorm_f32(d_x, d_nw, d_nb, nullptr, nullptr, d_y, Ntok, D, kEps, stream);

        upload_w(b + ".mlp.fc1.weight", d_w);
        upload_w(b + ".mlp.fc1.bias", d_b);
        sgemm(d_y, d_w, d_fc, Ntok, 4096, D);
        k_dino_bias_gelu_erf<<<(int)(((size_t)Ntok * 4096u + 255u) / 256u), 256, 0, stream>>>(
            d_fc, d_b, Ntok, 4096);

        upload_w(b + ".mlp.fc2.weight", d_w);
        upload_w(b + ".mlp.fc2.bias", d_b);
        upload_w(b + ".gamma_2", d_g);
        sgemm(d_fc, d_w, d_sub, Ntok, D, 4096);
        k_dino_gamma_residual<<<(int)(((size_t)Ntok * D + 255u) / 256u), 256, 0, stream>>>(
            d_x, d_sub, d_b, d_g, Ntok, D);
    }

    // Final non-affine LayerNorm (eps=1e-5)
    launch_layernorm_f32(d_x, nullptr, nullptr, nullptr, nullptr, d_y, Ntok, D, kEps, stream);

    std::vector<float> out((size_t)Ntok * D);
    DINO_CUDA_CHECK(cudaMemcpyAsync(out.data(), d_y, out.size() * 4, cudaMemcpyDeviceToHost, stream));
    DINO_CUDA_CHECK(cudaStreamSynchronize(stream));

    cudaFree(d_x); cudaFree(d_y); cudaFree(d_qkv); cudaFree(d_q); cudaFree(d_k); cudaFree(d_v);
    cudaFree(d_s); cudaFree(d_ao_h); cudaFree(d_ao); cudaFree(d_fc); cudaFree(d_sub);
    cudaFree(d_rcos); cudaFree(d_rsin); cudaFree(d_patches); cudaFree(d_w); cudaFree(d_b);
    cudaFree(d_nw); cudaFree(d_nb); cudaFree(d_g);
    cublasDestroy(cublas);
    cudaStreamDestroy(stream);
    return out;
}

}  // namespace wg3d::cuda
