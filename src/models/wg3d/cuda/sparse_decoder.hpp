#pragma once
#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace wg3d::cuda {

struct ShapeDecodeOutput {
    std::vector<std::array<int, 3>> coords;         // final active voxels @resolution
    std::vector<float> feats7;                      // [coords.size() * 7] FlexiDualGrid geometry
    std::vector<std::vector<uint8_t>> subdiv_masks; // 4 stages of [8 * N_stage] octant masks (for tex_dec)
    int resolution = 1024;
    double decode_ms = 0.0;
    double peak_vram_mib = 0.0;
};

struct SparseDecodeOptions {
    // Hard VRAM budget for tiled/chunked sparse conv intermediates (default 256 MiB per chunk,
    // keeping total decoder VRAM well under 4.8 GiB even at res=1024 / 3.57M+ voxels).
    size_t chunk_budget_mib = 256;
    int max_chunk_voxels = 32768;
    bool verbose = false;
};

// Build 27-neighbor submanifold lookup table [27 * N] (tap-major, sentinel = N).
std::vector<int32_t> build_sparse_neighbor_table(const std::vector<std::array<int, 3>>& coords);

// Decode shape SLAT (denormalized [N0 * 32]) via shape_dec.gguf -> FlexiDualGrid 7-ch + coords + subdiv masks.
ShapeDecodeOutput shape_decode_cuda(const std::string& shape_dec_gguf_path,
                                    const std::vector<float>& latent_dn,
                                    const std::vector<std::array<int, 3>>& coords0,
                                    int resolution,
                                    const SparseDecodeOptions& opts = {});

// Upsample LR shape SLAT (@res32) through shape_dec.gguf (coords_only=true) -> fine coords @res512.
std::vector<std::array<int, 3>> shape_upsample_cuda(const std::string& shape_dec_gguf_path,
                                                    const std::vector<float>& latent_dn,
                                                    const std::vector<std::array<int, 3>>& coords0,
                                                    const SparseDecodeOptions& opts = {});

// Decode texture SLAT (denormalized [N0 * 32]) via tex_dec.gguf guided by shape_dec subdiv_masks -> [M * 6] PBR.
std::vector<float> tex_decode_cuda(const std::string& tex_dec_gguf_path,
                                   const std::vector<float>& tex_latent_dn,
                                   const std::vector<std::array<int, 3>>& coords0,
                                   const std::vector<std::vector<uint8_t>>& guide_subdiv_masks,
                                   const SparseDecodeOptions& opts = {},
                                   double* out_ms = nullptr,
                                   double* out_peak_vram_mib = nullptr);

}  // namespace wg3d::cuda
