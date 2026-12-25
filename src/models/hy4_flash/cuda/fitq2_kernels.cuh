#pragma once
#include "cuda/kernels_fitq.cuh"
#include "cuda/quant_skeleton.cuh"
#include "models/hy4_flash/cuda/fitq2_banks.hpp"
#include "models/hy4_flash/cuda/kernels.cuh"
#include "models/hy4_flash/fitq2_layout.hpp"
#include <algorithm>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <mutex>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace ink {
namespace hy4_cuda {

/** Smallest token count for which rows routed to the same expert share one decode of its weights. */
inline constexpr uint32_t kFitq2MoeGroupedRows = 8u;

/** Smallest mean number of rows per expert for which the weights are decoded to BF16 for a matrix product. */
inline constexpr uint32_t kFitq2MoeGemmRows = 8u;

/** Largest number of token and expert pairs of one call, from the grid limit and the scratch index type. */
inline constexpr uint32_t kFitq2MoeMaxPairs = 1u << 28u;

/** Largest number of tokens of one pass: the reduction uses one grid row for each token. */
inline constexpr uint32_t kFitq2MoeMaxRows = 65535u;

/** Weight rows decoded per matrix product, few enough for the decoded weights to stay in the GPU's L2 cache. */
inline constexpr uint32_t kFitq2MoeGemmChunk = 1536u;

/** Throws a runtime error naming `what` when a CUDA call failed. */
inline void fitq2_cuda_check(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("Hy4Flash FITQ 2.0 CUDA error (") + what + "): " + cudaGetErrorString(err));
    }
}

/** Frees the device buffers of `banks` and resets it. */
inline void free_fitq2_moe_layer(Fitq2MoeBanks& banks) {
    cudaFree(banks.descs);
    cudaFree(banks.gu_streams);
    cudaFree(banks.gu_srow);
    cudaFree(banks.gu_in_signs);
    cudaFree(banks.dn_streams);
    cudaFree(banks.dn_srow);
    cudaFree(banks.dn_in_signs);
    banks = Fitq2MoeBanks{};
}

/** Calls `f` with the trellis decoder of `code`; throws for codes that routed experts do not use. */
template <typename F>
inline void with_fitq2_expert_decoder(uint32_t code, F&& f) {
    using cuda_quant::Fitq2TrellisDecoder;
    switch (code) {
        case 7u: f(Fitq2TrellisDecoder<7u>{}); break;
        case 8u: f(Fitq2TrellisDecoder<8u>{}); break;
        case 9u: f(Fitq2TrellisDecoder<9u>{}); break;
        case 10u: f(Fitq2TrellisDecoder<10u>{}); break;
        case 12u: f(Fitq2TrellisDecoder<12u>{}); break;
        case 14u: f(Fitq2TrellisDecoder<14u>{}); break;
        default: throw std::runtime_error("Hy4Flash FITQ 2.0: unsupported expert code " + std::to_string(code));
    }
}

/** Uploads all routed experts of one MoE layer. The packed host copy is released before returning. */
inline void load_fitq2_moe_layer(
    const fitq2::Fitq2ModelArchive& archive, const Hy4FlashConfig& cfg, int layer, Fitq2MoeBanks& out) {
    const auto codes = hy4_fitq2::moe_layer_codes(archive.manifest(), cfg, layer);
    Qwen4FitqPackedLayerExperts host;
    hy4_fitq2::pack_moe_layer(archive, cfg, layer, host);
    if (host.gu_rot_out > 1u || host.dn_rot_out > 1u || host.dn_rot_in != 128u || !host.dn_has_in_signs ||
        host.moe_inter % 128u != 0u || host.hidden_size % 32u != 0u) {
        throw std::runtime_error("Hy4Flash FITQ 2.0: unsupported expert rotation in layer " + std::to_string(layer));
    }
    with_fitq2_expert_decoder(codes.gate_up, [](auto) {});
    with_fitq2_expert_decoder(codes.down, [](auto) {});
    std::vector<cuda_fitq::Fitq2NemoChonkExpertDesc> descs(host.descs.size());
    for (size_t e = 0u; e < descs.size(); ++e) {
        const auto& d = host.descs[e];
        descs[e] = {d.gu_streams_off, d.gu_srow_off, 0u, d.gu_code_id, d.gu_unit, d.gu_centre,
                    d.dn_streams_off, d.dn_srow_off, 0u, d.dn_isigns_off, d.dn_code_id, d.dn_unit, d.dn_centre};
    }
    free_fitq2_moe_layer(out);
    const auto upload = [&out](auto*& dst, const auto& src) {
        const size_t bytes = src.size() * sizeof(src[0]);
        if (bytes == 0u) return;
        void* p = nullptr;
        fitq2_cuda_check(cudaMalloc(&p, bytes), "expert bank allocation");
        dst = static_cast<std::remove_reference_t<decltype(dst)>>(p);
        fitq2_cuda_check(cudaMemcpy(p, src.data(), bytes, cudaMemcpyHostToDevice), "expert bank upload");
        out.device_bytes += bytes;
    };
    try {
        upload(out.descs, descs);
        upload(out.gu_streams, host.gu_streams);
        upload(out.gu_srow, host.gu_srow);
        upload(out.gu_in_signs, host.gu_in_signs);
        upload(out.dn_streams, host.dn_streams);
        upload(out.dn_srow, host.dn_srow);
        upload(out.dn_in_signs, host.dn_in_signs);
    } catch (...) {
        free_fitq2_moe_layer(out);
        throw;
    }
    out.host_descs = std::move(descs);
    out.experts = host.num_experts;
    out.latent = host.hidden_size;
    out.inter = host.moe_inter;
    out.gu_rot_in = host.gu_rot_in;
    out.dn_rot_in = host.dn_rot_in;
    out.gu_code = codes.gate_up;
    out.dn_code = codes.down;
}

/**
 * Applies the clamped SwiGLU to `[gate, up]` rows, then the input signs and Hadamard-128 of `down_proj`. With `Sorted`,
 * row `i` belongs to pair `sorted[i]`, the row scales of `gate_up_proj` are still to be applied, and the output is BF16.
 */
template <bool Sorted>
__global__ void hy4_fitq2_moe_swiglu_h128_kernel(
    const float* __restrict__ gate_up,
    const int32_t* __restrict__ topk_ids,
    const uint32_t* __restrict__ sorted,
    const cuda_fitq::Fitq2NemoChonkExpertDesc* __restrict__ descs,
    const uint16_t* __restrict__ gu_srow,
    const uint32_t* __restrict__ dn_in_signs,
    std::conditional_t<Sorted, __nv_bfloat16, float>* __restrict__ act_rot,
    uint32_t slots,
    uint32_t inter,
    uint32_t experts,
    float swiglu_limit) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t blk = blockIdx.y * (blockDim.x >> 5u) + (threadIdx.x >> 5u);
    const uint32_t row = blockIdx.x;
    if (blk >= (inter >> 7u) || row >= slots) return;
    const uint32_t n0 = (blk << 7u) + (lane << 2u);
    auto* dst = act_rot + static_cast<size_t>(row) * inter + n0;
    const auto store = [dst](float v0, float v1, float v2, float v3) {
        if constexpr (Sorted) {
            dst[0] = __float2bfloat16(v0);
            dst[1] = __float2bfloat16(v1);
            dst[2] = __float2bfloat16(v2);
            dst[3] = __float2bfloat16(v3);
        } else {
            *reinterpret_cast<float4*>(dst) = make_float4(v0, v1, v2, v3);
        }
    };
    uint32_t slot = row;
    if constexpr (Sorted) slot = sorted[row];
    const int32_t eid = slot < slots ? topk_ids[slot] : -1;
    if (eid < 0 || eid >= static_cast<int32_t>(experts)) {
        store(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }
    const cuda_fitq::Fitq2NemoChonkExpertDesc& desc = descs[eid];
    const float* src = gate_up + static_cast<size_t>(row) * inter * 2u + n0;
    const float4 g4 = *reinterpret_cast<const float4*>(src);
    const float4 u4 = *reinterpret_cast<const float4*>(src + inter);
    const uint32_t signs = __ldg(dn_in_signs + desc.w2_isigns_off + (n0 >> 5u)) >> (n0 & 31u);
    const uint16_t* scale = gu_srow + desc.w1_srow_off + n0;
    const float unit = desc.w1_unit;
    const auto act = [=](float g, float u, uint32_t i) {
        if constexpr (Sorted) {
            g *= unit * __half2float(__ushort_as_half(scale[i]));
            u *= unit * __half2float(__ushort_as_half(scale[inter + i]));
        }
        if (swiglu_limit > 0.0f) {
            g = fminf(g, swiglu_limit);
            u = fmaxf(fminf(u, swiglu_limit), -swiglu_limit);
        }
        const float a = (g / (1.0f + expf(-g))) * u;
        return ((signs >> i) & 1u) != 0u ? -a : a;
    };
    float v0 = act(g4.x, u4.x, 0u);
    float v1 = act(g4.y, u4.y, 1u);
    float v2 = act(g4.z, u4.z, 2u);
    float v3 = act(g4.w, u4.w, 3u);
    cuda_quant::quant_fwht_warp_128_f4(v0, v1, v2, v3, lane);
    store(v0, v1, v2, v3);
}

/** Loads four BF16 values as FP32. */
__device__ __forceinline__ float4 hy4_load_bf16x4(const __nv_bfloat16* p) {
    const uint2 u = *reinterpret_cast<const uint2*>(p);
    return make_float4(
        __uint_as_float(u.x << 16u), __uint_as_float(u.x & 0xFFFF0000u), __uint_as_float(u.y << 16u),
        __uint_as_float(u.y & 0xFFFF0000u));
}

/**
 * Projects the rows of one expert per block, `kRows` at a time, through 32 rows of its weights without unit and row
 * scales. `GateUp` reads the input of the pair's token, `down_proj` reads the row at the pair's sorted position.
 */
template <typename Decoder, bool GateUp>
__global__ void hy4_fitq2_moe_proj_grouped_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint32_t* __restrict__ offsets,
    const uint32_t* __restrict__ sorted,
    const cuda_fitq::Fitq2NemoChonkExpertDesc* __restrict__ descs,
    const uint32_t* __restrict__ streams,
    float* __restrict__ y,
    uint32_t K_top,
    uint32_t rows,
    uint32_t cols) {
    constexpr uint32_t kRows = 4u;
    constexpr uint32_t kTiles = 2u;
    constexpr uint32_t kWarps = 4u;
    __shared__ float partial[kWarps][kRows * kTiles * 16u];
    const uint32_t first_tile = blockIdx.x * kTiles;
    const uint32_t begin = offsets[blockIdx.y];
    const uint32_t end = offsets[blockIdx.y + 1u];
    const cuda_fitq::Fitq2NemoChonkExpertDesc& desc = descs[blockIdx.y];
    const uint32_t* base = streams + (GateUp ? desc.w1_streams_off : desc.w2_streams_off);
    const float centre = GateUp ? desc.w1_centre : desc.w2_centre;
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    for (uint32_t at = begin; at < end; at += kRows) {
        const uint32_t count = min(kRows, end - at);
        const __nv_bfloat16* in[kRows];
        float acc[kTiles * 2u][kRows];
        #pragma unroll
        for (uint32_t m = 0u; m < kRows; ++m) {
            const uint32_t pos = at + (m < count ? m : 0u);
            in[m] = x + static_cast<size_t>(GateUp ? sorted[pos] / K_top : pos) * cols + ((lane & 3u) << 2u);
            #pragma unroll
            for (uint32_t r = 0u; r < kTiles * 2u; ++r) acc[r][m] = 0.0f;
        }
        for (uint32_t tj = warp; tj < (cols >> 4u); tj += kWarps) {
            float4 w[kTiles * 2u];
            #pragma unroll
            for (uint32_t s = 0u; s < kTiles; ++s) {
                typename Decoder::TileRegs tile;
                const size_t index = static_cast<size_t>(tj) * (rows >> 4u) + first_tile + s;
                Decoder::load_tile(tile, base + index * Decoder::kWordsPerTile, lane);
                #pragma unroll
                for (uint32_t h = 0u; h < 2u; ++h) {
                    const uint32_t q = Decoder::decode_step(tile, lane + 32u * h);
                    w[s * 2u + h] = make_float4(
                        static_cast<float>(q & 0xFFu) - centre, static_cast<float>((q >> 8u) & 0xFFu) - centre,
                        static_cast<float>((q >> 16u) & 0xFFu) - centre, static_cast<float>(q >> 24u) - centre);
                }
            }
            #pragma unroll
            for (uint32_t m = 0u; m < kRows; ++m) {
                const float4 v = hy4_load_bf16x4(in[m] + (tj << 4u));
                #pragma unroll
                for (uint32_t r = 0u; r < kTiles * 2u; ++r) {
                    acc[r][m] = fmaf(w[r].x, v.x, fmaf(w[r].y, v.y, fmaf(w[r].z, v.z, fmaf(w[r].w, v.w, acc[r][m]))));
                }
            }
        }
        #pragma unroll
        for (uint32_t m = 0u; m < kRows; ++m) {
            #pragma unroll
            for (uint32_t r = 0u; r < kTiles * 2u; ++r) {
                float a = acc[r][m];
                a += __shfl_xor_sync(0xFFFFFFFFu, a, 1);
                a += __shfl_xor_sync(0xFFFFFFFFu, a, 2);
                if ((lane & 3u) == 0u) partial[warp][(m * kTiles * 2u + r) * 8u + (lane >> 2u)] = a;
            }
        }
        __syncthreads();
        if (threadIdx.x < count * kTiles * 16u) {
            float sum = 0.0f;
            #pragma unroll
            for (uint32_t i = 0u; i < kWarps; ++i) sum += partial[i][threadIdx.x];
            const uint32_t m = threadIdx.x / (kTiles * 16u);
            y[static_cast<size_t>(at + m) * rows + (first_tile << 4u) + threadIdx.x % (kTiles * 16u)] = sum;
        }
        __syncthreads();
    }
}

/** Decodes `chunk >> 4` tile rows from `first_tile` to a row-major BF16 matrix without unit and row scales. */
template <typename Decoder>
__global__ void hy4_fitq2_decode_bf16_kernel(
    const uint32_t* __restrict__ streams,
    __nv_bfloat16* __restrict__ out,
    uint32_t first_tile,
    uint32_t chunk,
    uint32_t rows,
    uint32_t cols,
    float centre) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t ti = blockIdx.x * (blockDim.x >> 5u) + (threadIdx.x >> 5u);
    const uint32_t tj = blockIdx.y;
    if (ti >= (chunk >> 4u)) return;
    typename Decoder::TileRegs tile;
    const size_t index = static_cast<size_t>(tj) * (rows >> 4u) + first_tile + ti;
    Decoder::load_tile(tile, streams + index * Decoder::kWordsPerTile, lane);
    #pragma unroll
    for (uint32_t h = 0u; h < 2u; ++h) {
        const uint32_t q = Decoder::decode_step(tile, lane + 32u * h);
        const auto pair = [q, centre](uint32_t shift) {
            const __nv_bfloat162 v = __floats2bfloat162_rn(
                static_cast<float>((q >> shift) & 0xFFu) - centre, static_cast<float>((q >> (shift + 8u)) & 0xFFu) - centre);
            return *reinterpret_cast<const uint32_t*>(&v);
        };
        const size_t row = static_cast<size_t>(ti << 4u) + (lane >> 2u) + 8u * h;
        *reinterpret_cast<uint2*>(out + row * cols + (tj << 4u) + ((lane & 3u) << 2u)) = make_uint2(pair(0u), pair(16u));
    }
}

/** Writes the pairs of one expert per block in ascending order, so that equal inputs always give equal products. */
__global__ void hy4_fitq2_moe_order_kernel(
    const uint32_t* __restrict__ offsets, const uint32_t* __restrict__ grouped, uint32_t* __restrict__ sorted) {
    const uint32_t begin = offsets[blockIdx.x];
    const uint32_t end = offsets[blockIdx.x + 1u];
    for (uint32_t i = begin + threadIdx.x; i < end; i += blockDim.x) {
        uint32_t rank = 0u;
        for (uint32_t j = begin; j < end; ++j) rank += grouped[j] < grouped[i] ? 1u : 0u;
        sorted[begin + rank] = grouped[i];
    }
}

/** Copies the token input of each sorted pair and stores the sorted position of every pair in `position`. */
__global__ void hy4_fitq2_moe_gather_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint32_t* __restrict__ offsets,
    const uint32_t* __restrict__ sorted,
    __nv_bfloat16* __restrict__ x_pairs,
    uint32_t* __restrict__ position,
    uint32_t experts,
    uint32_t K_top,
    uint32_t cols) {
    const uint32_t row = blockIdx.x;
    if (row >= offsets[experts]) return;
    const uint32_t slot = sorted[row];
    if (threadIdx.x == 0u) position[slot] = row;
    if (x_pairs == nullptr) return;
    const uint2* src = reinterpret_cast<const uint2*>(x + static_cast<size_t>(slot / K_top) * cols);
    uint2* dst = reinterpret_cast<uint2*>(x_pairs + static_cast<size_t>(row) * cols);
    for (uint32_t c = threadIdx.x; c < (cols >> 2u); c += blockDim.x) dst[c] = src[c];
}

/** Sums the expert outputs of each token by weight, applying the unit and row scales of `down_proj`. */
__global__ void hy4_fitq2_moe_reduce_sorted_kernel(
    const float* __restrict__ down,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_w,
    const uint32_t* __restrict__ position,
    const cuda_fitq::Fitq2NemoChonkExpertDesc* __restrict__ descs,
    const uint16_t* __restrict__ dn_srow,
    __nv_bfloat16* __restrict__ out,
    uint32_t K_top,
    uint32_t latent) {
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t t = blockIdx.y;
    if (d >= latent) return;
    float acc = 0.0f;
    for (uint32_t slot = t * K_top; slot < (t + 1u) * K_top; ++slot) {
        const uint32_t row = position[slot];
        if (row == 0xFFFFFFFFu) continue;
        const cuda_fitq::Fitq2NemoChonkExpertDesc& desc = descs[topk_ids[slot]];
        const float scale = desc.w2_unit * __half2float(__ushort_as_half(dn_srow[desc.w2_srow_off + d]));
        acc = fmaf(topk_w[slot] * scale, down[static_cast<size_t>(row) * latent + d], acc);
    }
    out[static_cast<size_t>(t) * latent + d] = __float2bfloat16(acc);
}

/** Computes `x_pairs @ W_e^T` for the sorted pairs of every expert `e`, decoding each `W_e` to BF16 first. */
template <bool GateUp>
inline void launch_fitq2_moe_gemm(
    const __nv_bfloat16* x_pairs,
    const Fitq2MoeBanks& banks,
    const std::vector<uint32_t>& offsets,
    float* y,
    cudaStream_t stream) {
    const uint32_t rows = GateUp ? 2u * banks.inter : banks.latent;
    const uint32_t cols = GateUp ? banks.latent : banks.inter;
    auto& cache = cuda_quant::fitq2_prefill_cublas_cache();
    std::lock_guard<std::mutex> lock(cache.mu);
    cublasHandle_t handle = nullptr;
    __nv_bfloat16* weights = nullptr;
    if (!cache.acquire(static_cast<size_t>(std::min(rows, kFitq2MoeGemmChunk)) * cols, stream, handle, weights) ||
        cublasSetStream(handle, stream) != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("Hy4Flash FITQ 2.0: cannot prepare the expert matrix products");
    }
    const float one = 1.0f;
    const float zero = 0.0f;
    cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
    with_fitq2_expert_decoder(GateUp ? banks.gu_code : banks.dn_code, [&](auto decoder) {
        for (uint32_t e = 0u; e < banks.experts; ++e) {
            const uint32_t count = offsets[e + 1u] - offsets[e];
            if (count == 0u) continue;
            const auto& desc = banks.host_descs[e];
            const uint32_t* streams = GateUp ? banks.gu_streams + desc.w1_streams_off : banks.dn_streams + desc.w2_streams_off;
            for (uint32_t row = 0u; row < rows && status == CUBLAS_STATUS_SUCCESS; row += kFitq2MoeGemmChunk) {
                const uint32_t chunk = std::min(rows - row, kFitq2MoeGemmChunk);
                hy4_fitq2_decode_bf16_kernel<decltype(decoder)><<<dim3(((chunk >> 4u) + 3u) >> 2u, cols >> 4u), 128, 0, stream>>>(
                    streams, weights, row >> 4u, chunk, rows, cols, GateUp ? desc.w1_centre : desc.w2_centre);
                status = cublasGemmEx(
                    handle, CUBLAS_OP_T, CUBLAS_OP_N, static_cast<int>(chunk), static_cast<int>(count), static_cast<int>(cols),
                    &one, weights, CUDA_R_16BF, static_cast<int>(cols),
                    x_pairs + static_cast<size_t>(offsets[e]) * cols, CUDA_R_16BF, static_cast<int>(cols),
                    &zero, y + static_cast<size_t>(offsets[e]) * rows + row, CUDA_R_32F, static_cast<int>(rows),
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            }
        }
    });
    cache.mark_done(stream);
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("Hy4Flash FITQ 2.0: expert matrix product failed with cuBLAS status " + std::to_string(status));
    }
}

/** Projects each `(token, expert)` pair through `gate_up_proj` (`GateUp`) or `down_proj`, decoding once per pair. */
template <bool GateUp>
inline void launch_fitq2_moe_proj_tiled(
    const float* x,
    const int32_t* topk_ids,
    const Fitq2MoeBanks& banks,
    float* y,
    uint32_t slots,
    uint32_t K_top,
    cudaStream_t stream) {
    const uint32_t rows = GateUp ? 2u * banks.inter : banks.latent;
    const uint32_t cols = GateUp ? banks.latent : banks.inter;
    with_fitq2_expert_decoder(GateUp ? banks.gu_code : banks.dn_code, [&](auto decoder) {
        using Dispatcher = cuda_quant::Fitq2SingleCodeDispatcher<decltype(decoder)>;
        cuda_quant::quant_nemochonk_moe_proj_tiled_kernel<Dispatcher, cuda_fitq::Fitq2NemoChonkExpertDesc, 4u, GateUp>
            <<<dim3(rows >> 4u, slots), 128, 0, stream>>>(
                x, topk_ids, banks.descs, GateUp ? banks.gu_streams : banks.dn_streams,
                GateUp ? banks.gu_srow : banks.dn_srow, y, slots, K_top, rows, cols, 0u, banks.experts);
    });
}

/** Projects the pairs through `gate_up_proj` (`GateUp`) or `down_proj`, decoding once per `kRows` pairs of an expert. */
template <bool GateUp>
inline void launch_fitq2_moe_proj_grouped(
    const __nv_bfloat16* x,
    const uint32_t* offsets,
    const uint32_t* sorted,
    const Fitq2MoeBanks& banks,
    float* y,
    uint32_t K_top,
    cudaStream_t stream) {
    const uint32_t rows = GateUp ? 2u * banks.inter : banks.latent;
    const uint32_t cols = GateUp ? banks.latent : banks.inter;
    with_fitq2_expert_decoder(GateUp ? banks.gu_code : banks.dn_code, [&](auto decoder) {
        hy4_fitq2_moe_proj_grouped_kernel<decltype(decoder), GateUp><<<dim3(rows >> 5u, banks.experts), 128, 0, stream>>>(
            x, offsets, sorted, banks.descs, GateUp ? banks.gu_streams : banks.dn_streams, y, K_top, rows, cols);
    });
}

/**
 * Computes `out[t] = sum_k w[t, k] * down_e(swiglu(gate_e(x[t]), up_e(x[t])))` in the latent space with FITQ 2.0
 * experts. With `swiglu_limit > 0` the gate is clamped from above and the up branch on both sides. From
 * `kFitq2MoeGroupedRows` tokens on, the pairs are sorted by expert so that each expert is decoded once for several rows.
 */
inline void launch_fitq2_moe_bf16(
    const __nv_bfloat16* x,
    const int32_t* topk_ids,
    const float* topk_w,
    const Fitq2MoeBanks& banks,
    const Fitq2MoeScratch& scratch,
    __nv_bfloat16* out,
    uint32_t T,
    uint32_t K_top,
    float swiglu_limit,
    cudaStream_t stream) {
    if (T == 0u || K_top == 0u) return;
    if (T > kFitq2MoeMaxRows || T > kFitq2MoeMaxPairs / K_top) {
        throw std::invalid_argument("Hy4Flash FITQ 2.0: too many token and expert pairs");
    }
    const uint32_t slots = T * K_top;
    const uint32_t experts = banks.experts;
    const uint32_t rot = std::max(1u, banks.gu_rot_in);
    const dim3 swiglu_grid(slots, ((banks.inter >> 7u) + 3u) >> 2u);
    const size_t index_words = 3u * static_cast<size_t>(experts) + 1u + 3u * static_cast<size_t>(slots);
    if (T < kFitq2MoeGroupedRows || 2u * index_words > static_cast<size_t>(slots) * banks.inter) {
        cuda_quant::launch_fwht_rot<true, false, false>(
            x, banks.gu_in_signs, scratch.x_rot, T, banks.latent, rot, stream);
        launch_fitq2_moe_proj_tiled<true>(scratch.x_rot, topk_ids, banks, scratch.gate_up, slots, K_top, stream);
        hy4_fitq2_moe_swiglu_h128_kernel<false><<<swiglu_grid, 128, 0, stream>>>(
            scratch.gate_up, topk_ids, nullptr, banks.descs, banks.gu_srow, banks.dn_in_signs, scratch.act_rot, slots,
            banks.inter, experts, swiglu_limit);
        launch_fitq2_moe_proj_tiled<false>(scratch.act_rot, topk_ids, banks, scratch.down, slots, K_top, stream);
        cuda_quant::quant_nemochonk_moe_reduce_kernel<cuda_fitq::Fitq2NemoChonkExpertDesc>
            <<<dim3((banks.latent + 255u) >> 8u, T), 256, 0, stream>>>(
                scratch.down, topk_ids, topk_w, banks.descs, nullptr, out, nullptr, T, K_top, banks.latent, 0u, experts, 1u);
        fitq2_cuda_check(cudaGetLastError(), "expert kernel launch");
        return;
    }

    auto* x_rot = reinterpret_cast<__nv_bfloat16*>(scratch.x_rot);
    auto* act_rot = reinterpret_cast<__nv_bfloat16*>(scratch.act_rot);
    auto* counts = reinterpret_cast<uint32_t*>(act_rot + static_cast<size_t>(slots) * banks.inter);
    uint32_t* offsets = counts + experts;
    uint32_t* cursor = offsets + experts + 1u;
    uint32_t* sorted = cursor + experts;
    uint32_t* position = sorted + slots;
    uint32_t* grouped = position + slots;
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    fitq2_cuda_check(cudaStreamIsCapturing(stream, &capture), "capture status");
    const bool gemm = capture == cudaStreamCaptureStatusNone && slots >= kFitq2MoeGemmRows * experts;
    auto* x_pairs = gemm ? reinterpret_cast<__nv_bfloat16*>(scratch.down) : nullptr;

    cuda_quant::launch_fwht_rot<true, true, false>(x, banks.gu_in_signs, x_rot, T, banks.latent, rot, stream);
    fitq2_cuda_check(cudaMemsetAsync(sorted, 0xFF, 2u * static_cast<size_t>(slots) * sizeof(uint32_t), stream), "expert groups");
    cuda_quant::quant_moe_group_slots_kernel<<<1, 256, 0, stream>>>(
        topk_ids, counts, offsets, cursor, grouped, slots, 0u, experts);
    hy4_fitq2_moe_order_kernel<<<experts, 128, 0, stream>>>(offsets, grouped, sorted);
    hy4_fitq2_moe_gather_kernel<<<slots, gemm ? 256 : 32, 0, stream>>>(
        x_rot, offsets, sorted, x_pairs, position, experts, K_top, banks.latent);
    std::vector<uint32_t> host_offsets;
    if (gemm) {
        host_offsets.resize(experts + 1u);
        fitq2_cuda_check(
            cudaMemcpyAsync(
                host_offsets.data(), offsets, host_offsets.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream),
            "expert groups");
        fitq2_cuda_check(cudaStreamSynchronize(stream), "expert groups");
        launch_fitq2_moe_gemm<true>(x_pairs, banks, host_offsets, scratch.gate_up, stream);
    } else {
        launch_fitq2_moe_proj_grouped<true>(x_rot, offsets, sorted, banks, scratch.gate_up, K_top, stream);
    }
    hy4_fitq2_moe_swiglu_h128_kernel<true><<<swiglu_grid, 128, 0, stream>>>(
        scratch.gate_up, topk_ids, sorted, banks.descs, banks.gu_srow, banks.dn_in_signs, act_rot, slots, banks.inter,
        experts, swiglu_limit);
    if (gemm) {
        launch_fitq2_moe_gemm<false>(act_rot, banks, host_offsets, scratch.down, stream);
    } else {
        launch_fitq2_moe_proj_grouped<false>(act_rot, offsets, sorted, banks, scratch.down, K_top, stream);
    }
    hy4_fitq2_moe_reduce_sorted_kernel<<<dim3((banks.latent + 255u) >> 8u, T), 256, 0, stream>>>(
        scratch.down, topk_ids, topk_w, position, banks.descs, banks.dn_srow, out, K_top, banks.latent);
    fitq2_cuda_check(cudaGetLastError(), "expert kernel launch");
}

/** Decodes one INT4 Engram row per block and applies the head's RMSNorm. */
__global__ void hy4_engram_lookup_norm_int4_kernel(
    const int32_t* __restrict__ hashes,
    const uint8_t* __restrict__ qweight,
    const uint16_t* __restrict__ scale_f16,
    const __nv_bfloat16* __restrict__ head_norms,
    __nv_bfloat16* __restrict__ out,
    int heads,
    int64_t rows,
    int D,
    float eps) {
    const int head = blockIdx.x;
    const size_t pair = static_cast<size_t>(blockIdx.y) * heads + head;
    const int64_t row = hashes[pair];
    __nv_bfloat16* dst = out + pair * D;
    if (row < 0 || row >= rows) {
        for (int d = threadIdx.x; d < D; d += blockDim.x) dst[d] = __float2bfloat16(0.0f);
        return;
    }
    const uint8_t* src = qweight + row * (D / 2);
    const float scale = __half2float(__ushort_as_half(scale_f16[row]));
    const auto value = [src, scale](int d) {
        return static_cast<float>(static_cast<int>((src[d >> 1] >> ((d & 1) * 4)) & 15) - 8) * scale;
    };
    float sq = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) sq += value(d) * value(d);
    for (int mask = 16; mask > 0; mask >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, mask);
    const float inv = rsqrtf(sq / static_cast<float>(D) + eps);
    const __nv_bfloat16* norm = head_norms + static_cast<size_t>(head) * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        dst[d] = __float2bfloat16(value(d) * inv * __bfloat162float(norm[d]));
    }
}

/**
 * Looks up INT4 Engram rows (one FP16 scale per row) and applies the per-head RMSNorm, giving `[T, heads * D]`.
 * Buckets outside `[0, rows)` give zeros. The table holds `D / 2` bytes per row, low nibble first, zero point 8.
 */
inline void launch_engram_lookup_norm_int4(
    const int32_t* hashes,
    const uint8_t* qweight,
    const uint16_t* scale_f16,
    const __nv_bfloat16* head_norms,
    __nv_bfloat16* out,
    int T,
    int heads,
    int64_t rows,
    int D,
    float eps,
    cudaStream_t stream) {
    if (T <= 0 || heads <= 0) return;
    hy4_engram_lookup_norm_int4_kernel<<<dim3(heads, T), 32, 0, stream>>>(
        hashes, qweight, scale_f16, head_norms, out, heads, rows, D, eps);
}

/** Computes the DFly2.1 logit-correction bottleneck `low = down(silu(gate(x)) * up(x))` with BF16 weights. */
inline void launch_dfly_lc_low_bf16(
    const __nv_bfloat16* combined,
    const __nv_bfloat16* gate_w,
    const __nv_bfloat16* up_w,
    const __nv_bfloat16* down_w,
    __nv_bfloat16* act,
    __nv_bfloat16* low,
    int inter,
    int cols,
    int rank,
    cudaStream_t stream) {
    hy4_bf16_gate_up_swiglu_t1_kernel<<<(inter + 7) / 8, 256, 0, stream>>>(combined, gate_w, up_w, act, inter, cols);
    hy4_bf16_gemv_kernel<false><<<(rank + 7) / 8, 256, 0, stream>>>(act, down_w, low, rank, inter);
}

/** Adds `out_w @ low` to `logits`, one warp per vocabulary row. */
__global__ void hy4_dfly_lc_out_add_bf16_kernel(
    const __nv_bfloat16* __restrict__ low,
    const __nv_bfloat16* __restrict__ out_w,
    float* __restrict__ logits,
    int vocab,
    int rank) {
    const int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= vocab) return;
    const __nv_bfloat16* w = out_w + static_cast<size_t>(row) * rank;
    float acc = 0.0f;
    for (int c = lane; c < rank; c += 32) acc = fmaf(__bfloat162float(w[c]), __bfloat162float(low[c]), acc);
    for (int mask = 16; mask > 0; mask >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, mask);
    if (lane == 0) logits[row] += acc;
}

/** Adds the DFly2.1 logit correction `out_w @ low` with BF16 weights to FP32 logits. */
inline void launch_dfly_lc_out_add_bf16(
    const __nv_bfloat16* low,
    const __nv_bfloat16* out_w,
    float* logits,
    int vocab,
    int rank,
    cudaStream_t stream) {
    hy4_dfly_lc_out_add_bf16_kernel<<<(vocab + 7) / 8, 256, 0, stream>>>(low, out_w, logits, vocab, rank);
}

}
}
