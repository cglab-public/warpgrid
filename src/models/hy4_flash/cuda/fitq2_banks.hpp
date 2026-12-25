#pragma once
#include "cuda/kernels_fitq.cuh"
#include "models/hy4_flash/cuda/device_arena.hpp"
#include <cstddef>
#include <cstdint>
#include <vector>

namespace ink {
namespace hy4_cuda {

/** Device-resident FITQ 2.0 streams, row scales, input signs and descriptors of one routed MoE layer, from `arena` if set. */
struct Fitq2MoeBanks {
    std::vector<cuda_fitq::Fitq2NemoChonkExpertDesc> host_descs;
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
    DeviceArena* arena = nullptr;
};

/**
 * Scratch for up to `T * K_top` token and expert pairs. `x_rot` is `[T, latent]`, `act_rot` and `down` are per pair with
 * `inter` and `latent` values. `gate_up` has `2 * inter` values for the pairs of up to `kFitq2MoeGroupedRows` tokens.
 */
struct Fitq2MoeScratch {
    float* x_rot = nullptr;
    float* gate_up = nullptr;
    float* act_rot = nullptr;
    float* down = nullptr;
};

}
}
