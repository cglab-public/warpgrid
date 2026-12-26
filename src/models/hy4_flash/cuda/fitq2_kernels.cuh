#pragma once
#include "cuda/kernels_fitq.cuh"
#include "cuda/quant_skeleton.cuh"
#include "models/hy4_flash/cuda/fitq2_banks.hpp"
#include "models/hy4_flash/cuda/kernels.cuh"
#include "models/hy4_flash/fitq2_layout.hpp"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <initializer_list>
#include <mutex>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace ink {
namespace hy4_cuda {

/** Smallest token count for which rows routed to the same expert share one decode of its weights. */
inline constexpr uint32_t kFitq2MoeGroupedRows = 1u;

/** Token threshold below which grouped experts use the small 8-row MMA tile and single-block sorter. */
inline constexpr uint32_t kFitq2MoeSmallRows = 8u;

/** Maximum `(token, expert)` pairs handled by `fitq2_moe_group_small_kernel`. */
inline constexpr uint32_t kFitq2MoeSmallMaxPairs = 256u;

/** Largest number of token and expert pairs of one call, from the grid limit and the scratch index type. */
inline constexpr uint32_t kFitq2MoeMaxPairs = 1u << 28u;

/** Largest number of tokens of one pass: the reduction uses one grid row for each token. */
inline constexpr uint32_t kFitq2MoeMaxRows = 65535u;

/** Throws a runtime error naming `what` when a CUDA call failed. */
inline void fitq2_cuda_check(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("Hy4Flash FITQ 2.0 CUDA error (") + what + "): " + cudaGetErrorString(err));
    }
}

/** Frees the device buffers of `banks` and resets it. */
inline void free_fitq2_moe_layer(Fitq2MoeBanks& banks) {
    for (void* p : std::initializer_list<void*>{
             banks.descs, banks.gu_streams, banks.gu_srow, banks.gu_in_signs, banks.dn_streams, banks.dn_srow, banks.dn_in_signs}) {
        if (banks.arena != nullptr) banks.arena->free(p);
        else cudaFree(p);
    }
    banks = Fitq2MoeBanks{};
}

/** Returns whether `with_fitq2_expert_decoder` knows `code`. */
inline constexpr bool is_fitq2_expert_code(uint32_t code) {
    return (code >= 7u && code <= 10u) || code == 12u || code == 14u;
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
    const fitq2::Fitq2ModelArchive& archive, const Hy4FlashConfig& cfg, int layer, Fitq2MoeBanks& out,
    DeviceArena* arena = nullptr) {
    const auto codes = hy4_fitq2::moe_layer_codes(archive.manifest(), cfg, layer);
    Qwen4FitqPackedLayerExperts host;
    hy4_fitq2::pack_moe_layer(archive, cfg, layer, host);
    if (host.gu_rot_out > 1u || host.dn_rot_out > 1u || host.dn_rot_in != 128u || !host.dn_has_in_signs ||
        host.moe_inter % 128u != 0u || host.hidden_size % 64u != 0u) {
        throw std::runtime_error("Hy4Flash FITQ 2.0: unsupported expert rotation or width in layer " + std::to_string(layer));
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
    out.arena = arena;
    const auto upload = [&out, arena](auto*& dst, const auto& src) {
        const size_t bytes = src.size() * sizeof(src[0]);
        if (bytes == 0u) return;
        void* p = nullptr;
        fitq2_cuda_check(arena != nullptr ? arena->allocate(&p, bytes) : cudaMalloc(&p, bytes), "expert bank allocation");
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

/** Applies the clamped SwiGLU to `[gate, up]` rows, then the input signs and Hadamard-128 of `down_proj`. */
__global__ void hy4_fitq2_moe_swiglu_h128_kernel(
    const float* __restrict__ gate_up,
    const int32_t* __restrict__ topk_ids,
    const cuda_fitq::Fitq2NemoChonkExpertDesc* __restrict__ descs,
    const uint32_t* __restrict__ dn_in_signs,
    float* __restrict__ act_rot,
    uint32_t slots,
    uint32_t inter,
    uint32_t experts,
    float swiglu_limit) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t blk = blockIdx.y * (blockDim.x >> 5u) + (threadIdx.x >> 5u);
    const uint32_t row = blockIdx.x;
    if (blk >= (inter >> 7u) || row >= slots) return;
    const uint32_t n0 = (blk << 7u) + (lane << 2u);
    auto* dst = reinterpret_cast<float4*>(act_rot + static_cast<size_t>(row) * inter + n0);
    const int32_t eid = topk_ids[row];
    if (eid < 0 || eid >= static_cast<int32_t>(experts)) {
        *dst = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }
    const float* src = gate_up + static_cast<size_t>(row) * inter * 2u + n0;
    const float4 g4 = *reinterpret_cast<const float4*>(src);
    const float4 u4 = *reinterpret_cast<const float4*>(src + inter);
    const uint32_t signs = __ldg(dn_in_signs + descs[eid].w2_isigns_off + (n0 >> 5u)) >> (n0 & 31u);
    const auto act = [=](float g, float u, uint32_t i) {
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
    *dst = make_float4(v0, v1, v2, v3);
}

/**
 * Adds the product of a 16 x 16 BF16 tile and 16 values of 8 vectors to 16 x 8 FP32 sums with the tensor cores. Lane
 * `l` holds the tile rows `l / 4` and `l / 4 + 8`, the values of vector `l / 4`, and the sums of vectors `2 * (l % 4)`
 * and the next. The four columns of a lane are consecutive in both factors, so the order of the columns does not matter.
 */
__device__ __forceinline__ void mma_16x8x16_bf16(float (&c)[4], const uint32_t (&a)[4], const uint2& b) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b.x), "r"(b.y));
}

/**
 * Lists the blocks of up to `block_rows` sorted pairs of every expert as `(expert, first pair)`. Unused entries get
 * the expert `experts`.
 */
__global__ void fitq2_expert_groups_kernel(
    const uint32_t* __restrict__ offsets, uint2* __restrict__ groups, uint32_t experts, uint32_t block_rows,
    uint32_t max_groups) {
    uint32_t n = 0u;
    for (uint32_t e = 0u; e < experts; ++e) {
        for (uint32_t at = offsets[e]; at < offsets[e + 1u]; at += block_rows) groups[n++] = make_uint2(e, at);
    }
    for (; n < max_groups; ++n) groups[n] = make_uint2(experts, 0u);
}

/** Pairs that share one decoding of an expert, and tile columns that a block loads at once. */
inline constexpr uint32_t kFitq2MmaRows = 32u;
inline constexpr uint32_t kFitq2MmaColumns = 4u;

/** Warps of the blocks of `fitq2_expert_mma_kernel`; `fitq2_expert_swiglu_kernel` has twice as many. */
inline constexpr uint32_t kFitq2MmaWarps = 8u;

/** Shared memory for the inputs of the pairs of one block, `kFitq2MmaColumns` tile columns at a time. */
template <uint32_t Rows>
using Fitq2TokenTiles = uint4[kFitq2MmaColumns][Rows * 2u];

/**
 * Adds `x @ W^T` for `count` pairs and the 16 weight rows of tile row `tile_row` to `acc`, one call per warp of a block
 * with `Warps` warps. Every tile is decoded once and multiplied with all pairs on the tensor cores. The warps share the
 * inputs in `shared`, and the next columns load while the current ones multiply. `input(i)` gives the input row of pair
 * `i`. `cols` is a multiple of `16 * kFitq2MmaColumns`. A warp with `active == false` only helps to load.
 */
template <typename Decoder, uint32_t Rows, uint32_t Warps, typename Input>
__device__ __forceinline__ void fitq2_accumulate_products(
    float (&acc)[Rows / 8u][4], Fitq2TokenTiles<Rows>& shared, Input&& input, const uint32_t* base, float centre,
    uint32_t count, uint32_t tile_row, uint32_t rows, uint32_t cols, bool active) {
    constexpr uint32_t kThreads = Warps * 32u;
    constexpr uint32_t kSplit = 2u * kFitq2MmaColumns;
    constexpr uint32_t kItems = Rows * kSplit;
    constexpr uint32_t kLoads = (kItems + kThreads - 1u) / kThreads;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t parts = (count + 7u) >> 3u;
    const uint4* in[kLoads];
    uint4 next[kLoads];
    typename Decoder::TileRegs tiles[kFitq2MmaColumns];
    const auto load = [&](uint32_t first) {
        #pragma unroll
        for (uint32_t i = 0u; i < kLoads; ++i) {
            if (in[i] != nullptr) next[i] = in[i][first >> 3u];
        }
    };
    #pragma unroll
    for (uint32_t i = 0u; i < kLoads; ++i) {
        const uint32_t item = threadIdx.x + i * kThreads;
        in[i] = item / kSplit >= count ? nullptr : reinterpret_cast<const uint4*>(input(item / kSplit)) + item % kSplit;
        next[i] = make_uint4(0u, 0u, 0u, 0u);
    }
    #pragma unroll
    for (uint32_t j = 0u; j < Rows / 8u; ++j) {
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) acc[j][i] = 0.0f;
    }
    load(0u);
    for (uint32_t first = 0u; first < cols; first += 16u * kFitq2MmaColumns) {
        __syncthreads();
        #pragma unroll
        for (uint32_t i = 0u; i < kLoads; ++i) {
            const uint32_t item = threadIdx.x + i * kThreads;
            if (item < kItems) shared[(item % kSplit) >> 1u][(item / kSplit) * 2u + (item & 1u)] = next[i];
        }
        __syncthreads();
        if (first + 16u * kFitq2MmaColumns < cols) load(first + 16u * kFitq2MmaColumns);
        if (!active) continue;
        #pragma unroll
        for (uint32_t c = 0u; c < kFitq2MmaColumns; ++c) {
            const size_t tile = static_cast<size_t>((first >> 4u) + c) * (rows >> 4u) + tile_row;
            Decoder::load_tile(tiles[c], base + tile * Decoder::kWordsPerTile, lane);
        }
        #pragma unroll
        for (uint32_t c = 0u; c < kFitq2MmaColumns; ++c) {
            uint32_t w[4];
            #pragma unroll
            for (uint32_t h = 0u; h < 2u; ++h) {
                const uint32_t q = Decoder::decode_step(tiles[c], lane + 32u * h);
                #pragma unroll
                for (uint32_t i = 0u; i < 2u; ++i) {
                    const __nv_bfloat162 v = __floats2bfloat162_rn(
                        static_cast<float>((q >> (16u * i)) & 0xFFu) - centre,
                        static_cast<float>((q >> (16u * i + 8u)) & 0xFFu) - centre);
                    w[h + 2u * i] = *reinterpret_cast<const uint32_t*>(&v);
                }
            }
            const uint2* vectors = reinterpret_cast<const uint2*>(shared[c]) + lane;
            #pragma unroll
            for (uint32_t j = 0u; j < Rows / 8u; ++j) {
                if (j < parts) mma_16x8x16_bf16(acc[j], w, vectors[j * 32u]);
            }
        }
    }
}

/** Calls `f(pair, row, value)` for the sums that this thread holds after `fitq2_accumulate_products`. */
template <uint32_t Rows, typename F>
__device__ __forceinline__ void fitq2_each_product(const float (&acc)[Rows / 8u][4], uint32_t count, F&& f) {
    const uint32_t lane = threadIdx.x & 31u;
    #pragma unroll
    for (uint32_t j = 0u; j < Rows / 8u; ++j) {
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            const uint32_t pair = j * 8u + ((lane & 3u) << 1u) + (i & 1u);
            if (pair < count) f(pair, (lane >> 2u) + 8u * (i >> 1u), acc[j][i]);
        }
    }
}

/** Converts an FP32 value to TF32 bits using round-to-nearest-away. */
__device__ __forceinline__ uint32_t fitq2_f32_to_tf32(float v) {
    uint32_t r;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(v));
    return r;
}

/** Adds the product of a 16 x 8 TF32 tile and 8 values of 8 vectors to 16 x 8 FP32 sums with the tensor cores. */
__device__ __forceinline__ void mma_16x8x8_tf32(float (&c)[4], const uint32_t (&a)[4], const uint2& b) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b.x), "r"(b.y));
}

/**
 * Adds `x @ W^T` for up to 8 pairs in FP32 and 16 weight rows using TF32 tensor cores. Every tile is decoded once and
 * multiplied with all active pairs while preserving FP32 input precision for small-batch decode parity.
 */
template <typename Decoder, uint32_t Warps, typename Input>
__device__ __forceinline__ void fitq2_accumulate_products_tf32(
    float (&acc)[1][4], float (&shared)[kFitq2MmaColumns][8][16], Input&& input, const uint32_t* base, float centre,
    uint32_t count, uint32_t tile_row, uint32_t rows, uint32_t cols, bool active) {
    constexpr uint32_t kThreads = Warps * 32u;
    constexpr uint32_t kSplit = 4u * kFitq2MmaColumns;
    constexpr uint32_t kItems = 8u * kSplit;
    constexpr uint32_t kLoads = (kItems + kThreads - 1u) / kThreads;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t b_vec = lane >> 2u;
    const uint32_t b_k = lane & 3u;
    const uint32_t base_l = lane & ~3u;
    const uint32_t sh = b_k << 3u;
    const float4* in[kLoads];
    float4 next[kLoads];
    typename Decoder::TileRegs tiles[kFitq2MmaColumns];
    const auto load = [&](uint32_t first) {
        #pragma unroll
        for (uint32_t i = 0u; i < kLoads; ++i) {
            if (in[i] != nullptr) next[i] = in[i][first >> 2u];
        }
    };
    #pragma unroll
    for (uint32_t i = 0u; i < kLoads; ++i) {
        const uint32_t item = threadIdx.x + i * kThreads;
        const uint32_t p = item / kSplit;
        in[i] = p >= count ? nullptr : reinterpret_cast<const float4*>(input(p)) + (item % kSplit);
        next[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    #pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) acc[0][i] = 0.0f;
    load(0u);
    for (uint32_t first = 0u; first < cols; first += 16u * kFitq2MmaColumns) {
        __syncthreads();
        #pragma unroll
        for (uint32_t i = 0u; i < kLoads; ++i) {
            const uint32_t item = threadIdx.x + i * kThreads;
            if (item < kItems) {
                const uint32_t p = item / kSplit;
                const uint32_t sub = item % kSplit;
                *reinterpret_cast<float4*>(&shared[sub >> 2u][p][(sub & 3u) << 2u]) = next[i];
            }
        }
        __syncthreads();
        if (first + 16u * kFitq2MmaColumns < cols) load(first + 16u * kFitq2MmaColumns);
        if (!active) continue;
        #pragma unroll
        for (uint32_t c = 0u; c < kFitq2MmaColumns; ++c) {
            const size_t tile = static_cast<size_t>((first >> 4u) + c) * (rows >> 4u) + tile_row;
            Decoder::load_tile(tiles[c], base + tile * Decoder::kWordsPerTile, lane);
        }
        #pragma unroll
        for (uint32_t c = 0u; c < kFitq2MmaColumns; ++c) {
            uint2 b0 = make_uint2(0u, 0u);
            uint2 b1 = make_uint2(0u, 0u);
            if (b_vec < count) {
                b0.x = fitq2_f32_to_tf32(shared[c][b_vec][b_k]);
                b0.y = fitq2_f32_to_tf32(shared[c][b_vec][b_k + 4u]);
                b1.x = fitq2_f32_to_tf32(shared[c][b_vec][b_k + 8u]);
                b1.y = fitq2_f32_to_tf32(shared[c][b_vec][b_k + 12u]);
            }
            const uint32_t q0 = Decoder::decode_step(tiles[c], lane);
            const uint32_t q1 = Decoder::decode_step(tiles[c], lane + 32u);
            uint32_t a0[4];
            a0[0] = fitq2_f32_to_tf32(static_cast<float>((__shfl_sync(0xFFFFFFFFu, q0, base_l + 0u) >> sh) & 0xFFu) - centre);
            a0[1] = fitq2_f32_to_tf32(static_cast<float>((__shfl_sync(0xFFFFFFFFu, q1, base_l + 0u) >> sh) & 0xFFu) - centre);
            a0[2] = fitq2_f32_to_tf32(static_cast<float>((__shfl_sync(0xFFFFFFFFu, q0, base_l + 1u) >> sh) & 0xFFu) - centre);
            a0[3] = fitq2_f32_to_tf32(static_cast<float>((__shfl_sync(0xFFFFFFFFu, q1, base_l + 1u) >> sh) & 0xFFu) - centre);
            mma_16x8x8_tf32(acc[0], a0, b0);
            uint32_t a1[4];
            a1[0] = fitq2_f32_to_tf32(static_cast<float>((__shfl_sync(0xFFFFFFFFu, q0, base_l + 2u) >> sh) & 0xFFu) - centre);
            a1[1] = fitq2_f32_to_tf32(static_cast<float>((__shfl_sync(0xFFFFFFFFu, q1, base_l + 2u) >> sh) & 0xFFu) - centre);
            a1[2] = fitq2_f32_to_tf32(static_cast<float>((__shfl_sync(0xFFFFFFFFu, q0, base_l + 3u) >> sh) & 0xFFu) - centre);
            a1[3] = fitq2_f32_to_tf32(static_cast<float>((__shfl_sync(0xFFFFFFFFu, q1, base_l + 3u) >> sh) & 0xFFu) - centre);
            mma_16x8x8_tf32(acc[0], a1, b1);
        }
    }
}

/** Small-batch TF32 MMA `down_proj` kernel for up to 8 sorted pairs per expert group. */
template <typename Decoder>
__global__ void fitq2_expert_mma_tf32_kernel(
    const float* __restrict__ x,
    const uint2* __restrict__ groups,
    const uint32_t* __restrict__ offsets,
    const cuda_fitq::Fitq2NemoChonkExpertDesc* __restrict__ descs,
    const uint32_t* __restrict__ streams,
    float* __restrict__ y,
    uint32_t experts,
    uint32_t rows,
    uint32_t cols) {
    __shared__ float shared[kFitq2MmaColumns][8][16];
    const uint2 group = groups[blockIdx.y];
    if (group.x >= experts) return;
    const uint32_t tile_row = blockIdx.x * kFitq2MmaWarps + (threadIdx.x >> 5u);
    const bool active = tile_row < (rows >> 4u);
    const uint32_t count = min(8u, offsets[group.x + 1u] - group.y);
    const cuda_fitq::Fitq2NemoChonkExpertDesc& desc = descs[group.x];
    float acc[1][4];
    fitq2_accumulate_products_tf32<Decoder, kFitq2MmaWarps>(
        acc, shared, [&](uint32_t i) { return x + static_cast<size_t>(group.y + i) * cols; }, streams + desc.w2_streams_off,
        desc.w2_centre, count, tile_row, rows, cols, active);
    if (!active) return;
    fitq2_each_product<8u>(acc, count, [&](uint32_t pair, uint32_t row, float value) {
        y[static_cast<size_t>(group.y + pair) * rows + (tile_row << 4u) + row] = value;
    });
}

/** Small-batch TF32 MMA fused `gate_up` + clamped SwiGLU + Hadamard-128 kernel for up to 8 sorted pairs per group. */
template <typename Decoder>
__global__ void fitq2_expert_swiglu_tf32_kernel(
    const float* __restrict__ x,
    const uint2* __restrict__ groups,
    const uint32_t* __restrict__ offsets,
    const uint32_t* __restrict__ sorted,
    const cuda_fitq::Fitq2NemoChonkExpertDesc* __restrict__ descs,
    const uint32_t* __restrict__ streams,
    const uint16_t* __restrict__ row_scales,
    const uint32_t* __restrict__ act_signs,
    float* __restrict__ act,
    uint32_t pairs_per_token,
    uint32_t experts,
    uint32_t inter,
    uint32_t cols,
    float swiglu_limit) {
    __shared__ float shared[kFitq2MmaColumns][8][16];
    __shared__ float values[8][128];
    const uint2 group = groups[blockIdx.y];
    if (group.x >= experts) return;
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const bool up = warp >= 8u;
    const uint32_t first = blockIdx.x * 128u;
    const uint32_t local = (warp & 7u) << 4u;
    const uint32_t count = min(8u, offsets[group.x + 1u] - group.y);
    const cuda_fitq::Fitq2NemoChonkExpertDesc& desc = descs[group.x];
    float acc[1][4];
    fitq2_accumulate_products_tf32<Decoder, 16u>(
        acc, shared,
        [&](uint32_t i) { return x + static_cast<size_t>(sorted[group.y + i] / pairs_per_token) * cols; },
        streams + desc.w1_streams_off, desc.w1_centre, count, (first + local + (up ? inter : 0u)) >> 4u, 2u * inter, cols,
        true);
    const uint16_t* scales = row_scales + desc.w1_srow_off + (up ? inter : 0u) + first + local;
    const float scale[2] = {
        desc.w1_unit * __half2float(__ushort_as_half(scales[lane >> 2u])),
        desc.w1_unit * __half2float(__ushort_as_half(scales[(lane >> 2u) + 8u]))};
    if (!up) {
        fitq2_each_product<8u>(acc, count, [&](uint32_t pair, uint32_t row, float value) {
            float g = value * scale[row >> 3u];
            if (swiglu_limit > 0.0f) g = fminf(g, swiglu_limit);
            values[pair][local + row] = g / (1.0f + expf(-g));
        });
    }
    __syncthreads();
    if (up) {
        fitq2_each_product<8u>(acc, count, [&](uint32_t pair, uint32_t row, float value) {
            float u = value * scale[row >> 3u];
            if (swiglu_limit > 0.0f) u = fmaxf(fminf(u, swiglu_limit), -swiglu_limit);
            values[pair][local + row] *= u;
        });
    }
    __syncthreads();
    const uint32_t signs = act_signs[desc.w2_isigns_off + ((first + (lane << 2u)) >> 5u)] >> ((lane << 2u) & 31u);
    const auto flip = [signs](float v, uint32_t i) { return ((signs >> i) & 1u) != 0u ? -v : v; };
    for (uint32_t pair = warp; pair < count; pair += 16u) {
        const float* v = values[pair] + (lane << 2u);
        float v0 = flip(v[0], 0u);
        float v1 = flip(v[1], 1u);
        float v2 = flip(v[2], 2u);
        float v3 = flip(v[3], 3u);
        cuda_quant::quant_fwht_warp_128_f4(v0, v1, v2, v3, lane);
        *reinterpret_cast<float4*>(act + static_cast<size_t>(group.y + pair) * inter + first + (lane << 2u)) =
            make_float4(v0, v1, v2, v3);
    }
}

/**
 * Computes `y = x @ W_e^T` for the pairs of one entry of `groups` per block, 16 rows of the second matrix of expert `e`
 * per warp, without unit and row scales. Row `i` of `x` and `y` belongs to sorted pair `i`.
 */
template <typename Decoder, uint32_t Rows>
__global__ void fitq2_expert_mma_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint2* __restrict__ groups,
    const uint32_t* __restrict__ offsets,
    const cuda_fitq::Fitq2NemoChonkExpertDesc* __restrict__ descs,
    const uint32_t* __restrict__ streams,
    float* __restrict__ y,
    uint32_t experts,
    uint32_t rows,
    uint32_t cols) {
    __shared__ Fitq2TokenTiles<Rows> shared;
    const uint2 group = groups[blockIdx.y];
    if (group.x >= experts) return;
    const uint32_t tile_row = blockIdx.x * kFitq2MmaWarps + (threadIdx.x >> 5u);
    const bool active = tile_row < (rows >> 4u);
    const uint32_t count = min(Rows, offsets[group.x + 1u] - group.y);
    const cuda_fitq::Fitq2NemoChonkExpertDesc& desc = descs[group.x];
    float acc[Rows / 8u][4];
    fitq2_accumulate_products<Decoder, Rows, kFitq2MmaWarps>(
        acc, shared, [&](uint32_t i) { return x + static_cast<size_t>(group.y + i) * cols; }, streams + desc.w2_streams_off,
        desc.w2_centre, count, tile_row, rows, cols, active);
    if (!active) return;
    fitq2_each_product<Rows>(acc, count, [&](uint32_t pair, uint32_t row, float value) {
        y[static_cast<size_t>(group.y + pair) * rows + (tile_row << 4u) + row] = value;
    });
}

/**
 * Computes the clamped SwiGLU of the fused gate and up matrix of the experts, 128 of the `inter` values per block for the
 * pairs of one entry of `groups`, then applies the input signs and the Hadamard-128 rotation of the second matrix. The
 * first 8 warps hold the gate rows and the others the up rows. `x` has one row per token, `act` one per sorted pair.
 */
template <typename Decoder, uint32_t Rows>
__global__ void fitq2_expert_swiglu_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint2* __restrict__ groups,
    const uint32_t* __restrict__ offsets,
    const uint32_t* __restrict__ sorted,
    const cuda_fitq::Fitq2NemoChonkExpertDesc* __restrict__ descs,
    const uint32_t* __restrict__ streams,
    const uint16_t* __restrict__ row_scales,
    const uint32_t* __restrict__ act_signs,
    __nv_bfloat16* __restrict__ act,
    uint32_t pairs_per_token,
    uint32_t experts,
    uint32_t inter,
    uint32_t cols,
    float swiglu_limit) {
    __shared__ Fitq2TokenTiles<Rows> shared;
    __shared__ float values[Rows][128];
    const uint2 group = groups[blockIdx.y];
    if (group.x >= experts) return;
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const bool up = warp >= 8u;
    const uint32_t first = blockIdx.x * 128u;
    const uint32_t local = (warp & 7u) << 4u;
    const uint32_t count = min(Rows, offsets[group.x + 1u] - group.y);
    const cuda_fitq::Fitq2NemoChonkExpertDesc& desc = descs[group.x];
    float acc[Rows / 8u][4];
    fitq2_accumulate_products<Decoder, Rows, 16u>(
        acc, shared,
        [&](uint32_t i) { return x + static_cast<size_t>(sorted[group.y + i] / pairs_per_token) * cols; },
        streams + desc.w1_streams_off, desc.w1_centre, count, (first + local + (up ? inter : 0u)) >> 4u, 2u * inter, cols,
        true);
    const uint16_t* scales = row_scales + desc.w1_srow_off + (up ? inter : 0u) + first + local;
    const float scale[2] = {
        desc.w1_unit * __half2float(__ushort_as_half(scales[lane >> 2u])),
        desc.w1_unit * __half2float(__ushort_as_half(scales[(lane >> 2u) + 8u]))};
    if (!up) {
        fitq2_each_product<Rows>(acc, count, [&](uint32_t pair, uint32_t row, float value) {
            float g = value * scale[row >> 3u];
            if (swiglu_limit > 0.0f) g = fminf(g, swiglu_limit);
            values[pair][local + row] = g / (1.0f + expf(-g));
        });
    }
    __syncthreads();
    if (up) {
        fitq2_each_product<Rows>(acc, count, [&](uint32_t pair, uint32_t row, float value) {
            float u = value * scale[row >> 3u];
            if (swiglu_limit > 0.0f) u = fmaxf(fminf(u, swiglu_limit), -swiglu_limit);
            values[pair][local + row] *= u;
        });
    }
    __syncthreads();
    const uint32_t signs = act_signs[desc.w2_isigns_off + ((first + (lane << 2u)) >> 5u)] >> ((lane << 2u) & 31u);
    const auto flip = [signs](float v, uint32_t i) { return ((signs >> i) & 1u) != 0u ? -v : v; };
    for (uint32_t pair = warp; pair < count; pair += 16u) {
        const float* v = values[pair] + (lane << 2u);
        float v0 = flip(v[0], 0u);
        float v1 = flip(v[1], 1u);
        float v2 = flip(v[2], 2u);
        float v3 = flip(v[3], 3u);
        cuda_quant::quant_fwht_warp_128_f4(v0, v1, v2, v3, lane);
        const __nv_bfloat162 a = __floats2bfloat162_rn(v0, v1);
        const __nv_bfloat162 b = __floats2bfloat162_rn(v2, v3);
        *reinterpret_cast<uint2*>(act + static_cast<size_t>(group.y + pair) * inter + first + (lane << 2u)) =
            make_uint2(*reinterpret_cast<const uint32_t*>(&a), *reinterpret_cast<const uint32_t*>(&b));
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

/** Stores the sorted position of every pair in `position`. */
__global__ void hy4_fitq2_moe_position_kernel(
    const uint32_t* __restrict__ offsets, const uint32_t* __restrict__ sorted, uint32_t* __restrict__ position,
    uint32_t experts, uint32_t slots) {
    const uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < slots && row < offsets[experts]) position[sorted[row]] = row;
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

/** Sorts up to `kFitq2MoeSmallMaxPairs` `(token, expert)` pairs in one block and builds expert group descriptors. */
__global__ void fitq2_moe_group_small_kernel(
    const int32_t* __restrict__ topk_ids,
    uint32_t* __restrict__ offsets,
    uint32_t* __restrict__ sorted,
    uint32_t* __restrict__ position,
    uint2* __restrict__ groups,
    uint32_t slots,
    uint32_t experts,
    uint32_t block_rows) {
    __shared__ int32_t s_eid[kFitq2MoeSmallMaxPairs];
    __shared__ uint32_t s_ord[kFitq2MoeSmallMaxPairs];
    __shared__ uint32_t s_valid;
    const uint32_t tid = threadIdx.x;
    if (tid == 0u) s_valid = 0u;
    if (tid < slots) {
        const int32_t e = topk_ids[tid];
        s_eid[tid] = (e >= 0 && e < static_cast<int32_t>(experts)) ? e : static_cast<int32_t>(experts);
        position[tid] = 0xFFFFFFFFu;
    }
    __syncthreads();
    if (tid < slots) {
        const int32_t my_e = s_eid[tid];
        if (my_e < static_cast<int32_t>(experts)) {
            uint32_t rank = 0u;
            for (uint32_t j = 0u; j < slots; ++j) {
                const int32_t ej = s_eid[j];
                if (ej < my_e || (ej == my_e && j < tid)) ++rank;
            }
            sorted[rank] = tid;
            position[tid] = rank;
            s_ord[rank] = static_cast<uint32_t>(my_e);
            atomicAdd(&s_valid, 1u);
        }
    }
    __syncthreads();
    const uint32_t valid = s_valid;
    if (tid == 0u) {
        uint32_t g = 0u;
        uint32_t i = 0u;
        while (i < valid) {
            const uint32_t e = s_ord[i];
            const uint32_t start = i;
            while (i < valid && s_ord[i] == e) ++i;
            offsets[e + 1u] = i;
            for (uint32_t at = start; at < i; at += block_rows) {
                groups[g++] = make_uint2(e, at);
            }
        }
        for (; g < slots; ++g) groups[g] = make_uint2(experts, 0u);
    }
}

/**
 * Applies the experts to the sorted pairs in two launches, decoding each expert once per entry of `groups`. `x` has one
 * rotated row per token; `act` and `down` have one row per sorted pair.
 */
template <uint32_t Rows = kFitq2MmaRows>
inline void launch_fitq2_experts(
    const __nv_bfloat16* x,
    const uint2* groups,
    uint32_t max_groups,
    const uint32_t* offsets,
    const uint32_t* sorted,
    const Fitq2MoeBanks& banks,
    __nv_bfloat16* act,
    float* down,
    uint32_t K_top,
    float swiglu_limit,
    cudaStream_t stream) {
    const uint32_t step = 16u * kFitq2MmaColumns;
    if (banks.latent % step != 0u || banks.inter % step != 0u) {
        throw std::invalid_argument("Hy4Flash FITQ 2.0: the expert widths must be multiples of " + std::to_string(step));
    }
    with_fitq2_expert_decoder(banks.gu_code, [&](auto decoder) {
        fitq2_expert_swiglu_kernel<decltype(decoder), Rows>
            <<<dim3(banks.inter >> 7u, max_groups), 512, 0, stream>>>(
                x, groups, offsets, sorted, banks.descs, banks.gu_streams, banks.gu_srow, banks.dn_in_signs, act, K_top,
                banks.experts, banks.inter, banks.latent, swiglu_limit);
    });
    const dim3 grid(((banks.latent >> 4u) + kFitq2MmaWarps - 1u) / kFitq2MmaWarps, max_groups);
    with_fitq2_expert_decoder(banks.dn_code, [&](auto decoder) {
        fitq2_expert_mma_kernel<decltype(decoder), Rows><<<grid, kFitq2MmaWarps * 32u, 0, stream>>>(
            act, groups, offsets, banks.descs, banks.dn_streams, down, banks.experts, banks.latent, banks.inter);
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
    const bool use_small_grouped = T >= kFitq2MoeGroupedRows && T < kFitq2MoeSmallRows && slots <= kFitq2MoeSmallMaxPairs;
    const size_t small_index_words =
        static_cast<size_t>(experts) + 2u + 4u * static_cast<size_t>(slots);
    const bool small_tables_fit = small_index_words <= static_cast<size_t>(slots) * 2u * banks.inter;
    if (use_small_grouped && small_tables_fit) {
        auto* offsets = reinterpret_cast<uint32_t*>(scratch.gate_up);
        uint32_t* sorted = offsets + experts + 1u;
        uint32_t* position = sorted + slots;
        auto* groups = reinterpret_cast<uint2*>(
            offsets + ((small_index_words - 2u * static_cast<size_t>(slots)) & ~size_t{1}));

        cuda_quant::launch_fwht_rot<true, false, false>(x, banks.gu_in_signs, scratch.x_rot, T, banks.latent, rot, stream);
        fitq2_moe_group_small_kernel<<<1, kFitq2MoeSmallMaxPairs, 0, stream>>>(
            topk_ids, offsets, sorted, position, groups, slots, experts, kFitq2MoeSmallRows);
        const uint32_t step = 16u * kFitq2MmaColumns;
        if (banks.latent % step != 0u || banks.inter % step != 0u) {
            throw std::invalid_argument("Hy4Flash FITQ 2.0: the expert widths must be multiples of " + std::to_string(step));
        }
        with_fitq2_expert_decoder(banks.gu_code, [&](auto decoder) {
            fitq2_expert_swiglu_tf32_kernel<decltype(decoder)>
                <<<dim3(banks.inter >> 7u, slots), 512, 0, stream>>>(
                    scratch.x_rot, groups, offsets, sorted, banks.descs, banks.gu_streams, banks.gu_srow, banks.dn_in_signs,
                    scratch.act_rot, K_top, banks.experts, banks.inter, banks.latent, swiglu_limit);
        });
        const dim3 grid(((banks.latent >> 4u) + kFitq2MmaWarps - 1u) / kFitq2MmaWarps, slots);
        with_fitq2_expert_decoder(banks.dn_code, [&](auto decoder) {
            fitq2_expert_mma_tf32_kernel<decltype(decoder)><<<grid, kFitq2MmaWarps * 32u, 0, stream>>>(
                scratch.act_rot, groups, offsets, banks.descs, banks.dn_streams, scratch.down,
                banks.experts, banks.latent, banks.inter);
        });
        hy4_fitq2_moe_reduce_sorted_kernel<<<dim3((banks.latent + 255u) >> 8u, T), 256, 0, stream>>>(
            scratch.down, topk_ids, topk_w, position, banks.descs, banks.dn_srow, out, K_top, banks.latent);
        fitq2_cuda_check(cudaGetLastError(), "expert kernel launch");
        return;
    }
    const uint32_t mma_rows = (T <= 32u) ? 16u : kFitq2MmaRows;
    const uint32_t max_groups = std::min(slots, experts + slots / mma_rows);
    const size_t index_words =
        3u * static_cast<size_t>(experts) + 2u + 3u * static_cast<size_t>(slots) + 2u * static_cast<size_t>(max_groups);
    const bool tables_fit = 2u * index_words <= static_cast<size_t>(slots) * banks.inter;
    if (T >= kFitq2MoeSmallRows && !tables_fit) {
        for (uint32_t t = 0u; t < T; t += kFitq2MoeSmallRows - 1u) {
            const size_t row = static_cast<size_t>(t) * banks.latent;
            const size_t pair = static_cast<size_t>(t) * K_top;
            launch_fitq2_moe_bf16(
                x + row, topk_ids + pair, topk_w + pair, banks, scratch, out + row, std::min(T - t, kFitq2MoeSmallRows - 1u),
                K_top, swiglu_limit, stream);
        }
        return;
    }
    if (T < kFitq2MoeSmallRows) {
        cuda_quant::launch_fwht_rot<true, false, false>(
            x, banks.gu_in_signs, scratch.x_rot, T, banks.latent, rot, stream);
        launch_fitq2_moe_proj_tiled<true>(scratch.x_rot, topk_ids, banks, scratch.gate_up, slots, K_top, stream);
        hy4_fitq2_moe_swiglu_h128_kernel<<<swiglu_grid, 128, 0, stream>>>(
            scratch.gate_up, topk_ids, banks.descs, banks.dn_in_signs, scratch.act_rot, slots, banks.inter, experts,
            swiglu_limit);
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
    auto* groups = reinterpret_cast<uint2*>(counts + ((index_words - 2u * static_cast<size_t>(max_groups)) & ~size_t{1}));

    cuda_quant::launch_fwht_rot<true, true, false>(x, banks.gu_in_signs, x_rot, T, banks.latent, rot, stream);
    fitq2_cuda_check(cudaMemsetAsync(sorted, 0xFF, 2u * static_cast<size_t>(slots) * sizeof(uint32_t), stream), "expert groups");
    cuda_quant::quant_moe_group_slots_kernel<<<1, 256, 0, stream>>>(
        topk_ids, counts, offsets, cursor, grouped, slots, 0u, experts);
    hy4_fitq2_moe_order_kernel<<<experts, 128, 0, stream>>>(offsets, grouped, sorted);
    hy4_fitq2_moe_position_kernel<<<(slots + 255u) >> 8u, 256, 0, stream>>>(offsets, sorted, position, experts, slots);
    fitq2_expert_groups_kernel<<<1, 1, 0, stream>>>(offsets, groups, experts, mma_rows, max_groups);
    if (mma_rows == 16u) {
        launch_fitq2_experts<16u>(
            x_rot, groups, max_groups, offsets, sorted, banks, act_rot, scratch.down, K_top, swiglu_limit, stream);
    } else {
        launch_fitq2_experts<kFitq2MmaRows>(
            x_rot, groups, max_groups, offsets, sorted, banks, act_rot, scratch.down, K_top, swiglu_limit, stream);
    }
    hy4_fitq2_moe_reduce_sorted_kernel<<<dim3((banks.latent + 255u) >> 8u, T), 256, 0, stream>>>(
        scratch.down, topk_ids, topk_w, position, banks.descs, banks.dn_srow, out, K_top, banks.latent);
    fitq2_cuda_check(cudaGetLastError(), "expert kernel launch");
}

/** One FITQ 2.0 matrix of `rows` x `cols` with input signs and an input rotation, and without an output rotation. */
struct Fitq2MatrixView {
    const uint32_t* streams = nullptr;
    const uint16_t* row_scales = nullptr;
    const uint32_t* in_signs = nullptr;
    uint32_t rows = 0u;
    uint32_t cols = 0u;
    uint32_t code = 0u;
    uint32_t rot_in = 1u;
    float unit = 1.0f;
    float centre = 0.0f;
};

/** Weight rows decoded for one matrix product: narrow matrices then stay in the L2 cache until they are multiplied. */
inline constexpr uint32_t fitq2_product_rows(uint32_t cols) {
    return cols <= 4096u ? 512u : 2048u;
}

/** Reports once per process that prompt projections use the slower tiled kernel, and why. */
inline void report_fitq2_product_fallback(const char* reason) {
    static std::once_flag reported;
    std::call_once(reported, [reason] {
        std::fprintf(stderr, "[hy4_flash] warning: %s, prompts are read with a slower kernel\n", reason);
    });
}

/** Largest token count of one call for which `QuantLinear` uses its tiled kernel and never cuBLAS. */
inline constexpr uint32_t kFitq2TiledRows = 32u;

/** Result of `launch_fitq2_matrix_product`. `kFailed` means that cuBLAS or its memory is not available. */
enum class Fitq2Product { kDone, kUnsupported, kFailed };

/**
 * Computes `y = x @ W^T` for many tokens in BF16 with cuBLAS. `x_rot` holds `[tokens, cols]` BF16 values. Does nothing for
 * a code without a decoder here and while the stream records a graph, which cuBLAS cannot do.
 */
inline Fitq2Product launch_fitq2_matrix_product(
    const __nv_bfloat16* x, const Fitq2MatrixView& w, __nv_bfloat16* x_rot, __nv_bfloat16* y, uint32_t tokens,
    cudaStream_t stream) {
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    fitq2_cuda_check(cudaStreamIsCapturing(stream, &capture), "capture status");
    if (capture != cudaStreamCaptureStatusNone || !is_fitq2_expert_code(w.code)) return Fitq2Product::kUnsupported;
    const uint32_t step = std::min(w.rows, fitq2_product_rows(w.cols));
    auto& cache = cuda_quant::fitq2_prefill_cublas_cache();
    std::lock_guard<std::mutex> lock(cache.mu);
    cublasHandle_t handle = nullptr;
    __nv_bfloat16* weights = nullptr;
    if (!cache.acquire(static_cast<size_t>(step) * w.cols, stream, handle, weights) ||
        cublasSetStream(handle, stream) != CUBLAS_STATUS_SUCCESS) {
        report_fitq2_product_fallback("cuBLAS or the memory for a FITQ 2.0 matrix product is not available");
        cudaGetLastError();
        return Fitq2Product::kFailed;
    }
    cuda_quant::launch_fwht_rot<true, true, false>(x, w.in_signs, x_rot, tokens, w.cols, std::max(1u, w.rot_in), stream);
    const float one = 1.0f;
    const float zero = 0.0f;
    cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
    with_fitq2_expert_decoder(w.code, [&](auto decoder) {
        for (uint32_t row = 0u; row < w.rows && status == CUBLAS_STATUS_SUCCESS; row += step) {
            const uint32_t count = std::min(step, w.rows - row);
            cuda_quant::quant_linear_im_dequant_bf16_kernel<decltype(decoder)>
                <<<dim3(((count >> 4u) + 3u) >> 2u, w.cols >> 4u), 128, 0, stream>>>(
                    w.streams, w.row_scales, weights, row >> 4u, count >> 4u, w.rows >> 4u, w.cols >> 4u, w.cols, w.unit,
                    w.centre);
            status = cublasGemmEx(
                handle, CUBLAS_OP_T, CUBLAS_OP_N, static_cast<int>(count), static_cast<int>(tokens),
                static_cast<int>(w.cols), &one, weights, CUDA_R_16BF, static_cast<int>(w.cols), x_rot, CUDA_R_16BF, static_cast<int>(w.cols), &zero,
                y + row, CUDA_R_16BF, static_cast<int>(w.rows), CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        }
    });
    cache.mark_done(stream);
    if (status != CUBLAS_STATUS_SUCCESS) {
        report_fitq2_product_fallback("a FITQ 2.0 matrix product failed in cuBLAS");
        return Fitq2Product::kFailed;
    }
    fitq2_cuda_check(cudaGetLastError(), "matrix product launch");
    return Fitq2Product::kDone;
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

/** Precomputes `gate_h` and `up_h` for up to 8 rows per block from the hidden-state half of BF16 logit correction. */
__global__ void hy4_dfly_lc_prep_hidden_bf16_kernel(
    const __nv_bfloat16* __restrict__ normed_h,
    const __nv_bfloat16* __restrict__ gate_w,
    const __nv_bfloat16* __restrict__ up_w,
    __nv_bfloat16* __restrict__ gate_h,
    __nv_bfloat16* __restrict__ up_h,
    int N,
    int H,
    int inter) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * (blockDim.x >> 5) + warp;
    const int m0 = blockIdx.y * 8;
    if (r >= inter || m0 >= N) return;
    const int cnt = min(8, N - m0);
    const size_t w_off = static_cast<size_t>(r) * static_cast<size_t>(2 * H);
    const __nv_bfloat16* gw = gate_w + w_off;
    const __nv_bfloat16* uw = up_w + w_off;

    float g_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float u_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if ((H & 7) == 0) {
        for (int c = lane * 8; c < H; c += 256) {
            const uint4 gv = *reinterpret_cast<const uint4*>(gw + c);
            const uint4 uv = *reinterpret_cast<const uint4*>(uw + c);
            const __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(&gv);
            const __nv_bfloat162* up = reinterpret_cast<const __nv_bfloat162*>(&uv);
            float2 gf[4], uf[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                gf[i] = __bfloat1622float2(gp[i]);
                uf[i] = __bfloat1622float2(up[i]);
            }
            for (int m = 0; m < cnt; ++m) {
                const uint4 xv = *reinterpret_cast<const uint4*>(normed_h + static_cast<size_t>(m0 + m) * H + c);
                const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 xf = __bfloat1622float2(xp[i]);
                    g_acc[m] = fmaf(gf[i].x, xf.x, fmaf(gf[i].y, xf.y, g_acc[m]));
                    u_acc[m] = fmaf(uf[i].x, xf.x, fmaf(uf[i].y, xf.y, u_acc[m]));
                }
            }
        }
    } else {
        for (int c = lane; c < H; c += 32) {
            const float gf = __bfloat162float(gw[c]);
            const float uf = __bfloat162float(uw[c]);
            for (int m = 0; m < cnt; ++m) {
                const float xf = __bfloat162float(normed_h[static_cast<size_t>(m0 + m) * H + c]);
                g_acc[m] = fmaf(gf, xf, g_acc[m]);
                u_acc[m] = fmaf(uf, xf, u_acc[m]);
            }
        }
    }
    for (int m = 0; m < cnt; ++m) {
        for (int mask = 16; mask > 0; mask >>= 1) {
            g_acc[m] += __shfl_xor_sync(0xFFFFFFFFu, g_acc[m], mask);
            u_acc[m] += __shfl_xor_sync(0xFFFFFFFFu, u_acc[m], mask);
        }
        if (lane == 0) {
            const size_t out_off = static_cast<size_t>(m0 + m) * inter + r;
            gate_h[out_off] = __float2bfloat16(g_acc[m]);
            up_h[out_off] = __float2bfloat16(u_acc[m]);
        }
    }
}

/** Precomputes the hidden-state half of BF16 DFly2.1 logit correction across `N` rows into `gate_h` and `up_h`. */
inline void launch_dfly_lc_prep_hidden_bf16(
    const __nv_bfloat16* normed_h,
    const __nv_bfloat16* gate_w,
    const __nv_bfloat16* up_w,
    __nv_bfloat16* gate_h,
    __nv_bfloat16* up_h,
    int N,
    int H,
    int inter,
    cudaStream_t stream,
    cublasHandle_t cublas = nullptr) {
    if (N <= 0 || H <= 0 || inter <= 0) return;
    if (cublas != nullptr && N > 8) {
        const float one = 1.0f;
        const float zero = 0.0f;
        if (cublasGemmEx(
                cublas, CUBLAS_OP_T, CUBLAS_OP_N, inter, N, H, &one,
                gate_w, CUDA_R_16BF, 2 * H, normed_h, CUDA_R_16BF, H, &zero,
                gate_h, CUDA_R_16BF, inter, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) == CUBLAS_STATUS_SUCCESS &&
            cublasGemmEx(
                cublas, CUBLAS_OP_T, CUBLAS_OP_N, inter, N, H, &one,
                up_w, CUDA_R_16BF, 2 * H, normed_h, CUDA_R_16BF, H, &zero,
                up_h, CUDA_R_16BF, inter, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) == CUBLAS_STATUS_SUCCESS) {
            return;
        }
    }
    hy4_dfly_lc_prep_hidden_bf16_kernel<<<dim3((inter + 7) / 8, (N + 7) / 8), 256, 0, stream>>>(
        normed_h, gate_w, up_w, gate_h, up_h, N, H, inter);
}

/** Fuses the embedding half of BF16 `gate`/`up` with precomputed `gate_h`/`up_h` and SwiGLU across `kG` rows. */
template <int kG>
__global__ void hy4_dfly_lc_gate_up_swiglu_add_bf16_batch_kernel(
    const __nv_bfloat16* __restrict__ normed_e,
    const __nv_bfloat16* __restrict__ gate_w,
    const __nv_bfloat16* __restrict__ up_w,
    const __nv_bfloat16* __restrict__ gate_h,
    const __nv_bfloat16* __restrict__ up_h,
    __nv_bfloat16* __restrict__ act,
    int H,
    int inter) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * (blockDim.x >> 5) + warp;
    if (r >= inter) return;
    const size_t w_off = static_cast<size_t>(r) * static_cast<size_t>(2 * H) + H;
    const __nv_bfloat16* gw = gate_w + w_off;
    const __nv_bfloat16* uw = up_w + w_off;

    float g_acc[kG];
    float u_acc[kG];
    #pragma unroll
    for (int g = 0; g < kG; ++g) {
        g_acc[g] = 0.0f;
        u_acc[g] = 0.0f;
    }
    if ((H & 7) == 0) {
        for (int c = lane * 8; c < H; c += 256) {
            const uint4 gv = *reinterpret_cast<const uint4*>(gw + c);
            const uint4 uv = *reinterpret_cast<const uint4*>(uw + c);
            const __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(&gv);
            const __nv_bfloat162* up = reinterpret_cast<const __nv_bfloat162*>(&uv);
            float2 gf[4], uf[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                gf[i] = __bfloat1622float2(gp[i]);
                uf[i] = __bfloat1622float2(up[i]);
            }
            #pragma unroll
            for (int g = 0; g < kG; ++g) {
                const uint4 xv = *reinterpret_cast<const uint4*>(normed_e + static_cast<size_t>(g) * H + c);
                const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 xf = __bfloat1622float2(xp[i]);
                    g_acc[g] = fmaf(gf[i].x, xf.x, fmaf(gf[i].y, xf.y, g_acc[g]));
                    u_acc[g] = fmaf(uf[i].x, xf.x, fmaf(uf[i].y, xf.y, u_acc[g]));
                }
            }
        }
    } else {
        for (int c = lane; c < H; c += 32) {
            const float gf = __bfloat162float(gw[c]);
            const float uf = __bfloat162float(uw[c]);
            #pragma unroll
            for (int g = 0; g < kG; ++g) {
                const float xf = __bfloat162float(normed_e[static_cast<size_t>(g) * H + c]);
                g_acc[g] = fmaf(gf, xf, g_acc[g]);
                u_acc[g] = fmaf(uf, xf, u_acc[g]);
            }
        }
    }
    #pragma unroll
    for (int g = 0; g < kG; ++g) {
        for (int mask = 16; mask > 0; mask >>= 1) {
            g_acc[g] += __shfl_xor_sync(0xFFFFFFFFu, g_acc[g], mask);
            u_acc[g] += __shfl_xor_sync(0xFFFFFFFFu, u_acc[g], mask);
        }
        if (lane == 0) {
            const size_t off = static_cast<size_t>(g) * inter + r;
            const float gv = g_acc[g] + __bfloat162float(gate_h[off]);
            const float uv = u_acc[g] + __bfloat162float(up_h[off]);
            act[off] = __float2bfloat16((gv / (1.0f + expf(-gv))) * uv);
        }
    }
}

/** Projects `act[kG, inter]` through `down_w[rank, inter]` and applies `slot_scale[step]` across `kG` rows. */
template <int kG>
__global__ void hy4_dfly_lc_down_scale_bf16_batch_kernel(
    const __nv_bfloat16* __restrict__ act,
    const __nv_bfloat16* __restrict__ down_w,
    const float* __restrict__ slot_scale,
    int step,
    __nv_bfloat16* __restrict__ low,
    int inter,
    int rank) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * (blockDim.x >> 5) + warp;
    if (r >= rank) return;
    const __nv_bfloat16* dw = down_w + static_cast<size_t>(r) * inter;
    const float sc = (slot_scale != nullptr) ? slot_scale[step] : 1.0f;

    float acc[kG];
    #pragma unroll
    for (int g = 0; g < kG; ++g) acc[g] = 0.0f;
    if ((inter & 7) == 0) {
        for (int c = lane * 8; c < inter; c += 256) {
            const uint4 wv = *reinterpret_cast<const uint4*>(dw + c);
            const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
            float2 wf[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) wf[i] = __bfloat1622float2(wp[i]);
            #pragma unroll
            for (int g = 0; g < kG; ++g) {
                const uint4 xv = *reinterpret_cast<const uint4*>(act + static_cast<size_t>(g) * inter + c);
                const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 xf = __bfloat1622float2(xp[i]);
                    acc[g] = fmaf(wf[i].x, xf.x, fmaf(wf[i].y, xf.y, acc[g]));
                }
            }
        }
    } else {
        for (int c = lane; c < inter; c += 32) {
            const float wf = __bfloat162float(dw[c]);
            #pragma unroll
            for (int g = 0; g < kG; ++g) {
                acc[g] = fmaf(wf, __bfloat162float(act[static_cast<size_t>(g) * inter + c]), acc[g]);
            }
        }
    }
    #pragma unroll
    for (int g = 0; g < kG; ++g) {
        for (int mask = 16; mask > 0; mask >>= 1) acc[g] += __shfl_xor_sync(0xFFFFFFFFu, acc[g], mask);
        if (lane == 0) low[static_cast<size_t>(g) * rank + r] = __float2bfloat16(acc[g] * sc);
    }
}

/** Dispatches `f(std::integral_constant<int, kG>{})` for `1 <= G <= 8`. */
template <int kG = 1, typename F>
inline void dfly_lc_dispatch_g(int G, F&& f) {
    if constexpr (kG <= 8) {
        if (G == kG) f(std::integral_constant<int, kG>{});
        else dfly_lc_dispatch_g<kG + 1>(G, f);
    }
}

/** Computes scaled DFly2.1 logit-correction bottleneck `low[G, rank]` using precomputed `gate_h` and `up_h`. */
inline void launch_dfly_lc_step_bf16(
    const __nv_bfloat16* normed_e,
    const __nv_bfloat16* gate_w,
    const __nv_bfloat16* up_w,
    const __nv_bfloat16* down_w,
    const __nv_bfloat16* gate_h,
    const __nv_bfloat16* up_h,
    const float* slot_scale,
    int step,
    __nv_bfloat16* act,
    __nv_bfloat16* low,
    int G,
    int H,
    int inter,
    int rank,
    cudaStream_t stream) {
    for (int off = 0; off < G; off += 8) {
        const int chunk = std::min(8, G - off);
        dfly_lc_dispatch_g(chunk, [&](auto tag) {
            constexpr int kG = decltype(tag)::value;
            hy4_dfly_lc_gate_up_swiglu_add_bf16_batch_kernel<kG><<<(inter + 7) / 8, 256, 0, stream>>>(
                normed_e + static_cast<size_t>(off) * H, gate_w, up_w,
                gate_h + static_cast<size_t>(off) * inter, up_h + static_cast<size_t>(off) * inter,
                act + static_cast<size_t>(off) * inter, H, inter);
            hy4_dfly_lc_down_scale_bf16_batch_kernel<kG><<<(rank + 7) / 8, 256, 0, stream>>>(
                act + static_cast<size_t>(off) * inter, down_w, slot_scale, step,
                low + static_cast<size_t>(off) * rank, inter, rank);
        });
    }
}

/** Adds `low[kG, rank] @ out_w^T` into `logits[kG, vocab]`, reading `out_w` once across all `kG` rows. */
template <int kG>
__global__ void hy4_dfly_lc_out_add_bf16_batch_kernel(
    const __nv_bfloat16* __restrict__ low,
    const __nv_bfloat16* __restrict__ out_w,
    float* __restrict__ logits,
    int vocab,
    int rank) {
    extern __shared__ __nv_bfloat16 s_low[];
    const int tot = kG * rank;
    for (int i = threadIdx.x; i < tot; i += blockDim.x) s_low[i] = low[i];
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int v = blockIdx.x * (blockDim.x >> 5) + warp;
    if (v >= vocab) return;
    const __nv_bfloat16* w = out_w + static_cast<size_t>(v) * rank;

    float acc[kG];
    #pragma unroll
    for (int g = 0; g < kG; ++g) acc[g] = 0.0f;
    if ((rank & 7) == 0) {
        for (int c = lane * 8; c < rank; c += 256) {
            const uint4 wv = *reinterpret_cast<const uint4*>(w + c);
            const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
            float2 wf[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) wf[i] = __bfloat1622float2(wp[i]);
            #pragma unroll
            for (int g = 0; g < kG; ++g) {
                const uint4 xv = *reinterpret_cast<const uint4*>(s_low + static_cast<size_t>(g) * rank + c);
                const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 xf = __bfloat1622float2(xp[i]);
                    acc[g] = fmaf(wf[i].x, xf.x, fmaf(wf[i].y, xf.y, acc[g]));
                }
            }
        }
    } else {
        for (int c = lane; c < rank; c += 32) {
            const float wf = __bfloat162float(w[c]);
            #pragma unroll
            for (int g = 0; g < kG; ++g) {
                acc[g] = fmaf(wf, __bfloat162float(s_low[static_cast<size_t>(g) * rank + c]), acc[g]);
            }
        }
    }
    #pragma unroll
    for (int g = 0; g < kG; ++g) {
        for (int mask = 16; mask > 0; mask >>= 1) acc[g] += __shfl_xor_sync(0xFFFFFFFFu, acc[g], mask);
        if (lane == 0) logits[static_cast<size_t>(g) * vocab + v] += acc[g];
    }
}

/** Adds `low[G, rank] @ out_w^T` into `logits[G, vocab]` in BF16, sharing `out_w` reads across `G` rows. */
inline void launch_dfly_lc_out_add_batch_bf16(
    const __nv_bfloat16* low,
    const __nv_bfloat16* out_w,
    float* logits,
    int G,
    int vocab,
    int rank,
    cudaStream_t stream) {
    for (int off = 0; off < G; off += 8) {
        const int chunk = std::min(8, G - off);
        dfly_lc_dispatch_g(chunk, [&](auto tag) {
            constexpr int kG = decltype(tag)::value;
            const size_t smem = static_cast<size_t>(kG) * static_cast<size_t>(rank) * sizeof(__nv_bfloat16);
            hy4_dfly_lc_out_add_bf16_batch_kernel<kG><<<(vocab + 7) / 8, 256, smem, stream>>>(
                low + static_cast<size_t>(off) * rank, out_w, logits + static_cast<size_t>(off) * vocab, vocab, rank);
        });
    }
}

}
}
