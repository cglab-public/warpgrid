#pragma once
#include "cuda/kernels_fitq.cuh"
#include "models/hy4_flash/fitq2_layout.hpp"
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace ink {
namespace hy4_cuda {

/** Device-resident FITQ 2.0 streams, row scales, input signs and descriptors of one routed MoE layer. */
struct Fitq2MoeBanks {
    Qwen4FitqExpertDesc* descs = nullptr;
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
    size_t device_bytes = 0u;
};

/** Scratch for up to `T * K_top` token and expert pairs. `x_rot` is `[T, latent]`, the others are per pair. */
struct Fitq2MoeScratch {
    float* x_rot = nullptr;
    float* gate_up = nullptr;
    float* act_rot = nullptr;
    float* down = nullptr;
};

/** Uploads all routed experts of one MoE layer. The host copy is released before returning. */
inline void load_fitq2_moe_layer(
    const fitq2::Fitq2ModelArchive& /*archive*/, const Hy4FlashConfig& /*cfg*/, int /*layer*/, Fitq2MoeBanks& /*out*/) {
    hy4_fitq2::not_implemented("load_fitq2_moe_layer");
}

/** Frees the device buffers of `banks` and resets it. */
inline void free_fitq2_moe_layer(Fitq2MoeBanks& /*banks*/) {
    hy4_fitq2::not_implemented("free_fitq2_moe_layer");
}

/**
 * Computes `out[t] = sum_k w[t, k] * down_e(swiglu(gate_e(x[t]), up_e(x[t])))` in the latent space with FITQ 2.0
 * experts. With `swiglu_limit > 0` the gate is clamped from above and the up branch on both sides.
 */
inline void launch_fitq2_moe_bf16(
    const __nv_bfloat16* /*x*/,
    const int32_t* /*topk_ids*/,
    const float* /*topk_w*/,
    const Fitq2MoeBanks& /*banks*/,
    const Fitq2MoeScratch& /*scratch*/,
    __nv_bfloat16* /*out*/,
    uint32_t /*T*/,
    uint32_t /*K_top*/,
    float /*swiglu_limit*/,
    cudaStream_t /*stream*/) {
    hy4_fitq2::not_implemented("launch_fitq2_moe_bf16");
}

/**
 * Looks up INT4 Engram rows (one FP16 scale per row) and applies the per-head RMSNorm, giving `[T, heads * D]`.
 * Buckets outside `[0, rows)` give zeros. The table holds `D / 2` bytes per row, low nibble first, zero point 8.
 */
inline void launch_engram_lookup_norm_int4(
    const int32_t* /*hashes*/,
    const uint8_t* /*qweight*/,
    const uint16_t* /*scale_f16*/,
    const __nv_bfloat16* /*head_norms*/,
    __nv_bfloat16* /*out*/,
    int /*T*/,
    int /*heads*/,
    int64_t /*rows*/,
    int /*D*/,
    float /*eps*/,
    cudaStream_t /*stream*/) {
    hy4_fitq2::not_implemented("launch_engram_lookup_norm_int4");
}

/** Computes the DFly2.1 logit-correction bottleneck `low = down(silu(gate(x)) * up(x))` with BF16 weights. */
inline void launch_dfly_lc_low_bf16(
    const __nv_bfloat16* /*combined*/,
    const __nv_bfloat16* /*gate_w*/,
    const __nv_bfloat16* /*up_w*/,
    const __nv_bfloat16* /*down_w*/,
    __nv_bfloat16* /*act*/,
    __nv_bfloat16* /*low*/,
    int /*inter*/,
    int /*cols*/,
    int /*rank*/,
    cudaStream_t /*stream*/) {
    hy4_fitq2::not_implemented("launch_dfly_lc_low_bf16");
}

/** Adds the DFly2.1 logit correction `out_w @ low` with BF16 weights to FP32 logits. */
inline void launch_dfly_lc_out_add_bf16(
    const __nv_bfloat16* /*low*/,
    const __nv_bfloat16* /*out_w*/,
    float* /*logits*/,
    int /*vocab*/,
    int /*rank*/,
    cudaStream_t /*stream*/) {
    hy4_fitq2::not_implemented("launch_dfly_lc_out_add_bf16");
}

}
}
