#pragma once
#include "cuda/kernels_fitq.cuh"
#include "cuda/quant_skeleton.cuh"
#include "models/hy4_flash/cuda/kernels.cuh"
#include "models/hy4_flash/fitq2_layout.hpp"
#include <algorithm>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace ink {
namespace hy4_cuda {

/** Device-resident FITQ 2.0 streams, row scales, input signs and descriptors of one routed MoE layer. */
struct Fitq2MoeBanks {
    cuda_fitq::Fitq2NemoChonkExpertDesc* descs = nullptr;
    uint32_t* gu_streams = nullptr;
    uint16_t* gu_srow = nullptr;
    uint32_t* gu_in_signs = nullptr;
    uint32_t* dn_streams = nullptr;
    uint16_t* dn_srow = nullptr;
    uint32_t* dn_in_signs = nullptr;
    uint32_t experts = 0u;
    uint32_t latent = 0u;
    uint32_t inter = 0u;
    uint32_t gu_rot_in = 1u;
    uint32_t dn_rot_in = 1u;
    uint32_t gu_code = 0u;
    uint32_t dn_code = 0u;
    size_t device_bytes = 0u;
};

/** Scratch for up to `T * K_top` token and expert pairs. `x_rot` is `[T, latent]`, the others are per pair. */
struct Fitq2MoeScratch {
    float* x_rot = nullptr;
    float* gate_up = nullptr;
    float* act_rot = nullptr;
    float* down = nullptr;
};

/** Smallest token count for which rows routed to the same expert share one decode of its weights. */
inline constexpr uint32_t kFitq2MoeGroupedRows = 8u;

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

/** Uploads all routed experts of one MoE layer. The host copy is released before returning. */
inline void load_fitq2_moe_layer(
    const fitq2::Fitq2ModelArchive& archive, const Hy4FlashConfig& cfg, int layer, Fitq2MoeBanks& out) {
    const auto codes = hy4_fitq2::moe_layer_codes(archive.manifest(), cfg, layer);
    Qwen4FitqPackedLayerExperts host;
    hy4_fitq2::pack_moe_layer(archive, cfg, layer, host);
    if (host.gu_rot_out > 1u || host.dn_rot_out > 1u || host.dn_rot_in != 128u || !host.dn_has_in_signs ||
        host.moe_inter % 128u != 0u) {
        throw std::runtime_error("Hy4Flash FITQ 2.0: unsupported expert rotation in layer " + std::to_string(layer));
    }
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
    const uint32_t blk = blockIdx.x * (blockDim.x >> 5u) + (threadIdx.x >> 5u);
    const uint32_t slot = blockIdx.y;
    if (blk >= (inter >> 7u) || slot >= slots) return;
    const uint32_t n0 = (blk << 7u) + (lane << 2u);
    float4* dst = reinterpret_cast<float4*>(act_rot + static_cast<size_t>(slot) * inter + n0);
    const int32_t eid = topk_ids[slot];
    if (eid < 0 || eid >= static_cast<int32_t>(experts)) {
        *dst = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }
    const float* src = gate_up + static_cast<size_t>(slot) * inter * 2u + n0;
    const float4 g4 = *reinterpret_cast<const float4*>(src);
    const float4 u4 = *reinterpret_cast<const float4*>(src + inter);
    const uint32_t signs = __ldg(dn_in_signs + descs[eid].w2_isigns_off + (n0 >> 5u)) >> (n0 & 31u);
    const auto act = [swiglu_limit, signs](float g, float u, uint32_t bit) {
        if (swiglu_limit > 0.0f) {
            g = fminf(g, swiglu_limit);
            u = fmaxf(fminf(u, swiglu_limit), -swiglu_limit);
        }
        const float a = (g / (1.0f + expf(-g))) * u;
        return ((signs >> bit) & 1u) != 0u ? -a : a;
    };
    float v0 = act(g4.x, u4.x, 0u);
    float v1 = act(g4.y, u4.y, 1u);
    float v2 = act(g4.z, u4.z, 2u);
    float v3 = act(g4.w, u4.w, 3u);
    cuda_quant::quant_fwht_warp_128_f4(v0, v1, v2, v3, lane);
    *dst = make_float4(v0, v1, v2, v3);
}

/**
 * Projects each `(token, expert)` pair through `gate_up_proj` (`GateUp`) or `down_proj`. `group_offsets` and
 * `group_slots` list the pairs by expert, or are null to decode the weights once per pair.
 */
template <typename Dispatcher, bool GateUp>
inline void launch_fitq2_moe_proj(
    const float* x,
    const int32_t* topk_ids,
    const Fitq2MoeBanks& banks,
    const uint32_t* group_offsets,
    const uint32_t* group_slots,
    float* y,
    uint32_t T,
    uint32_t K_top,
    cudaStream_t stream) {
    using Desc = cuda_fitq::Fitq2NemoChonkExpertDesc;
    const uint32_t rows = GateUp ? 2u * banks.inter : banks.latent;
    const uint32_t cols = GateUp ? banks.latent : banks.inter;
    const uint32_t* streams = GateUp ? banks.gu_streams : banks.dn_streams;
    const uint16_t* srow = GateUp ? banks.gu_srow : banks.dn_srow;
    if (group_offsets != nullptr) {
        cuda_quant::quant_nemochonk_moe_proj_grouped_wk_kernel<Dispatcher, Desc, 4u, 8u, GateUp>
            <<<dim3(rows >> 4u, banks.experts), 128, 0, stream>>>(
                x, group_offsets, group_slots, banks.descs, streams, srow, y, K_top, rows, cols, banks.experts);
        return;
    }
    cuda_quant::quant_nemochonk_moe_proj_tiled_kernel<Dispatcher, Desc, 4u, GateUp>
        <<<dim3(rows >> 4u, T * K_top), 128, 0, stream>>>(
            x, topk_ids, banks.descs, streams, srow, y, T * K_top, K_top, rows, cols, 0u, banks.experts);
}

/** Picks the single-code decoder of a routed expert matrix and forwards to `launch_fitq2_moe_proj`. */
template <bool GateUp, typename... Args>
inline void launch_fitq2_moe_proj_code(uint32_t code, Args&&... args) {
    using cuda_quant::Fitq2SingleCodeDispatcher;
    using cuda_quant::Fitq2TrellisDecoder;
    switch (code) {
        case 7u: launch_fitq2_moe_proj<Fitq2SingleCodeDispatcher<Fitq2TrellisDecoder<7u>>, GateUp>(args...); break;
        case 8u: launch_fitq2_moe_proj<Fitq2SingleCodeDispatcher<Fitq2TrellisDecoder<8u>>, GateUp>(args...); break;
        case 9u: launch_fitq2_moe_proj<Fitq2SingleCodeDispatcher<Fitq2TrellisDecoder<9u>>, GateUp>(args...); break;
        default: launch_fitq2_moe_proj<cuda_quant::Fitq2MoeDecoderDispatcher, GateUp>(args...); break;
    }
}

/**
 * Computes `out[t] = sum_k w[t, k] * down_e(swiglu(gate_e(x[t]), up_e(x[t])))` in the latent space with FITQ 2.0
 * experts. With `swiglu_limit > 0` the gate is clamped from above and the up branch on both sides.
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
    const uint32_t slots = T * K_top;
    cuda_quant::launch_fwht_rot<true, false, false>(
        x, banks.gu_in_signs, scratch.x_rot, T, banks.latent, std::max(1u, banks.gu_rot_in), stream);

    const size_t meta_words = 3u * static_cast<size_t>(banks.experts) + 1u + slots;
    const bool grouped = T >= kFitq2MoeGroupedRows && meta_words <= static_cast<size_t>(slots) * banks.latent;
    const auto offsets_of = [&](float* buf) {
        return grouped ? reinterpret_cast<uint32_t*>(buf) + banks.experts : nullptr;
    };
    const auto slots_of = [&](float* buf) {
        return grouped ? reinterpret_cast<uint32_t*>(buf) + 3u * banks.experts + 1u : nullptr;
    };
    if (grouped) {
        auto* counts = reinterpret_cast<uint32_t*>(scratch.down);
        cuda_quant::quant_moe_group_slots_kernel<<<1, 256, 0, stream>>>(
            topk_ids, counts, counts + banks.experts, counts + 2u * banks.experts + 1u,
            counts + 3u * banks.experts + 1u, slots, 0u, banks.experts);
    }
    launch_fitq2_moe_proj_code<true>(
        banks.gu_code, scratch.x_rot, topk_ids, banks, offsets_of(scratch.down), slots_of(scratch.down),
        scratch.gate_up, T, K_top, stream);
    hy4_fitq2_moe_swiglu_h128_kernel<<<dim3(((banks.inter >> 7u) + 3u) >> 2u, slots), 128, 0, stream>>>(
        scratch.gate_up, topk_ids, banks.descs, banks.dn_in_signs, scratch.act_rot, slots, banks.inter,
        banks.experts, swiglu_limit);
    if (grouped) {
        fitq2_cuda_check(
            cudaMemcpyAsync(
                scratch.gate_up, scratch.down, meta_words * sizeof(uint32_t), cudaMemcpyDeviceToDevice, stream),
            "expert groups");
    }
    launch_fitq2_moe_proj_code<false>(
        banks.dn_code, scratch.act_rot, topk_ids, banks, offsets_of(scratch.gate_up), slots_of(scratch.gate_up),
        scratch.down, T, K_top, stream);
    cuda_quant::quant_nemochonk_moe_reduce_kernel<cuda_fitq::Fitq2NemoChonkExpertDesc>
        <<<dim3((banks.latent + 255u) >> 8u, T), 256, 0, stream>>>(
            scratch.down, topk_ids, topk_w, banks.descs, nullptr, out, nullptr, T, K_top, banks.latent, 0u,
            banks.experts, 1u);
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
