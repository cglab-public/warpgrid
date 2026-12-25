#include "models/hy4_flash/rocm/kernels.hpp"
#include "models/hy4_flash/rocm/wmma.hpp"
#include "rocm/kernels_fitq.hpp"
#include "models/qwen4/fitq_weights.hpp"
#include "rocm/quant_skeleton.hpp"
#include <algorithm>
#include <mutex>
#include <stdexcept>
#include <string>

namespace ink {
namespace hy4_rocm {

namespace {

using Bf16 = __hip_bfloat16;

/** Arguments of `y[m, n] = unit * srow[n] * sum_k x[m, k] * code[n, k]`; exactly one output is set. */
struct RowsArgs {
    const float* x = nullptr;
    const uint32_t* streams = nullptr;
    const uint16_t* srow = nullptr;
    Bf16* y_bf16 = nullptr;
    float* y_f32 = nullptr;
    uint32_t M = 0, N = 0, K = 0;
    float unit = 1.0f, centre = 0.0f;
};

/** Rewrites every 16 floats in place as 16 BF16 values followed by the 16 BF16 residues that restore their precision. */
__global__ __launch_bounds__(256) void split_rows_kernel(float* x, size_t n) {
    __shared__ float s[256];
    const size_t base = static_cast<size_t>(blockIdx.x) * 256u;
    const uint32_t i = threadIdx.x;
    if (base + i < n) s[i] = x[base + i];
    __syncthreads();
    if (base + i >= n) return;
    const uint32_t hi = bf16_bits(s[i]);
    uint16_t* out = reinterpret_cast<uint16_t*>(x + base + (i & ~15u));
    out[i & 15u] = static_cast<uint16_t>(hi);
    out[16u + (i & 15u)] = static_cast<uint16_t>(bf16_bits(s[i] - bf16_value(hi)));
}

__device__ __forceinline__ uint32_t swap_wave_halves(uint32_t v) {
#if WARPGRID_ROCM_QUANT_GFX11_WMMA
    return __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xfedcba98u, false, false);
#else
    return __shfl_xor(v, 16, 32);
#endif
}

/** Converts four code bytes to BF16; codes minus a half-integer centre are exact in BF16. */
__device__ __forceinline__ uint2 codes_to_bf16(uint32_t c, float centre) {
    const uint32_t v0 = __float_as_uint(static_cast<float>(c & 0xFFu) - centre);
    const uint32_t v1 = __float_as_uint(static_cast<float>((c >> 8u) & 0xFFu) - centre);
    const uint32_t v2 = __float_as_uint(static_cast<float>((c >> 16u) & 0xFFu) - centre);
    const uint32_t v3 = __float_as_uint(static_cast<float>((c >> 24u) & 0xFFu) - centre);
    return make_uint2((v0 >> 16) | (v1 & 0xFFFF0000u), (v2 >> 16) | (v3 & 0xFFFF0000u));
}

/**
 * Decodes `kColumns` neighbouring FITQ2 tiles per wave in registers; lane `l` gets row `l % 16` of each as BF16 codes
 * minus the centre.
 */
template <typename Decoder, uint32_t kColumns>
struct TileReader {
    typename Decoder::StepState step0, step1;
    typename Decoder::TileRegs cur[kColumns] = {};
    const uint32_t* tile = nullptr;
    size_t stride = 0;
    uint32_t left = 0;

    __device__ __forceinline__ TileReader(const uint32_t* first, size_t words, uint32_t tiles)
        : step0(Decoder::prepare((threadIdx.x & 15u) * 4u + ((threadIdx.x >> 4u) & 1u) * 2u)),
          step1(Decoder::prepare((threadIdx.x & 15u) * 4u + ((threadIdx.x >> 4u) & 1u) * 2u + 1u)), tile(first), stride(words),
          left(tiles) {
        if (left > 0u) load(cur);
    }

    __device__ __forceinline__ void load(typename Decoder::TileRegs (&regs)[kColumns]) const {
#pragma unroll
        for (uint32_t j = 0u; j < kColumns; ++j) {
            Decoder::load_tile_regs(regs[j], tile + static_cast<size_t>(j) * Decoder::kTileWords, threadIdx.x & 31u);
        }
    }

    __device__ __forceinline__ void next(float centre, Bf16x16 (&out)[kColumns]) {
        struct Row {
            uint2 v[4];
        };
        typename Decoder::TileRegs ahead[kColumns] = {};
        tile += stride;
        if (--left > 0u) load(ahead);
        const bool upper = (threadIdx.x & 16u) != 0u;
#pragma unroll
        for (uint32_t j = 0u; j < kColumns; ++j) {
            const uint32_t c0 = Decoder::decode4_u8_regs(cur[j], step0);
            const uint32_t c1 = Decoder::decode4_u8_regs(cur[j], step1);
            const uint32_t d0 = swap_wave_halves(c0);
            const uint32_t d1 = swap_wave_halves(c1);
            const Row row{{codes_to_bf16(upper ? d0 : c0, centre), codes_to_bf16(upper ? d1 : c1, centre),
                           codes_to_bf16(upper ? c0 : d0, centre), codes_to_bf16(upper ? c1 : d1, centre)}};
            out[j] = __builtin_bit_cast(Bf16x16, row);
            cur[j] = ahead[j];
        }
    }
};

/**
 * Multiplies `kBlocks * 16` input rows by `kColumns * 16` output rows of a FITQ2 matrix, decoding every tile once. The input channels
 * are summed in `kParts` ranges, by one wave each when `kShared` and one after the other when not, so that a row gets
 * the same bits whatever the number of rows.
 */
template <typename Decoder, uint32_t kBlocks, uint32_t kColumns, uint32_t kParts, bool kShared>
__global__ __launch_bounds__(kShared ? kParts * 32 : 32) void fitq2_rows_kernel(const RowsArgs a) {
    struct RowX {
        uint4 lo, hi;
    };
    static_assert(!kShared || kColumns == 1u);
    __shared__ float part[kShared ? kParts : 1u][kShared ? 16u * kBlocks : 1u][16];
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave = threadIdx.x >> 5u;
    const uint32_t row = lane & 15u;
    const uint32_t half = lane >> 4u;
    const uint32_t tn = blockIdx.x * kColumns;
    const uint32_t m0 = blockIdx.y * 16u * kBlocks;
    const uint32_t tiles_n = a.N >> 4u;
    const uint32_t tiles_k = a.K >> 4u;
    const uint32_t range = (tiles_k + kParts - 1u) / kParts;
    const uint32_t k0 = kShared ? min(wave * range, tiles_k) : 0u;
    const uint32_t k1 = kShared ? min(k0 + range, tiles_k) : tiles_k;
    const size_t stride = static_cast<size_t>(tiles_n) * Decoder::kTileWords;
    TileReader<Decoder, kColumns> weights(
        a.streams + k0 * stride + static_cast<size_t>(tn) * Decoder::kTileWords, stride, k1 - k0);
    const uint4* x = reinterpret_cast<const uint4*>(a.x + static_cast<size_t>(m0 + row) * a.K);
    F32x8 sum[kBlocks][kColumns] = {};
    F32x8 acc[kBlocks][kColumns] = {};
    for (uint32_t tk = k0; tk < k1; ++tk) {
        RowX xs[kBlocks][2] = {};
#pragma unroll
        for (uint32_t b = 0u; b < kBlocks; ++b) {
            if (m0 + b * 16u + row >= a.M) continue;
            const uint4* q = x + static_cast<size_t>(b) * 4u * a.K + static_cast<size_t>(tk) * 4u;
            xs[b][0] = {q[0], q[1]};
            xs[b][1] = {q[2], q[3]};
        }
        Bf16x16 w[kColumns];
        weights.next(a.centre, w);
#pragma unroll
        for (uint32_t b = 0u; b < kBlocks; ++b) {
#pragma unroll
            for (uint32_t j = 0u; j < kColumns; ++j) {
                acc[b][j] = wmma16(__builtin_bit_cast(Bf16x16, xs[b][0]), w[j], acc[b][j]);
                acc[b][j] = wmma16(__builtin_bit_cast(Bf16x16, xs[b][1]), w[j], acc[b][j]);
            }
        }
        if (!kShared && kParts > 1u && (tk + 1u) % range == 0u) {
#pragma unroll
            for (uint32_t b = 0u; b < kBlocks; ++b) {
#pragma unroll
                for (uint32_t j = 0u; j < kColumns; ++j) {
                    sum[b][j] += acc[b][j];
                    acc[b][j] = F32x8{};
                }
            }
        }
    }
    if constexpr (kShared) {
#pragma unroll
        for (uint32_t b = 0u; b < kBlocks; ++b) {
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) part[wave][16u * b + 2u * e + half][row] = acc[b][0][e];
        }
        __syncthreads();
        if (wave != 0u) return;
#pragma unroll
        for (uint32_t b = 0u; b < kBlocks; ++b) {
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
#pragma unroll
                for (uint32_t s = 0u; s < kParts; ++s) sum[b][0][e] += part[s][16u * b + 2u * e + half][row];
            }
        }
    } else {
#pragma unroll
        for (uint32_t b = 0u; b < kBlocks; ++b) {
#pragma unroll
            for (uint32_t j = 0u; j < kColumns; ++j) sum[b][j] += acc[b][j];
        }
    }
#pragma unroll
    for (uint32_t j = 0u; j < kColumns; ++j) {
        const uint32_t n = (tn + j) * 16u + row;
        const float scale = a.unit * __half2float(*reinterpret_cast<const __half*>(a.srow + n));
#pragma unroll
        for (uint32_t b = 0u; b < kBlocks; ++b) {
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                const uint32_t m = m0 + 16u * b + 2u * e + half;
                if (m >= a.M) continue;
                const size_t at = static_cast<size_t>(m) * a.N + n;
                if (a.y_bf16 != nullptr) {
                    a.y_bf16[at] = __float2bfloat16(sum[b][j][e] * scale);
                } else {
                    a.y_f32[at] = sum[b][j][e] * scale;
                }
            }
        }
    }
}

template <typename Decoder, uint32_t kParts>
void launch_parts(const RowsArgs& a, hipStream_t stream) {
    if (a.M > 16u && (a.N & 63u) == 0u) {
        hipLaunchKernelGGL(
            (fitq2_rows_kernel<Decoder, 2u, 4u, kParts, false>), dim3(a.N >> 6u, (a.M + 31u) >> 5u), 32, 0, stream, a);
    } else if (a.M > 16u) {
        hipLaunchKernelGGL(
            (fitq2_rows_kernel<Decoder, 2u, 1u, kParts, false>), dim3(a.N >> 4u, (a.M + 31u) >> 5u), 32, 0, stream, a);
    } else {
        hipLaunchKernelGGL((fitq2_rows_kernel<Decoder, 1u, 1u, kParts, true>), dim3(a.N >> 4u), kParts * 32u, 0, stream, a);
    }
}

template <typename Decoder>
void launch_rows(const RowsArgs& a, hipStream_t stream) {
    if (a.N >= 12288u) {
        launch_parts<Decoder, 1u>(a, stream);
    } else if (a.N >= 6144u) {
        launch_parts<Decoder, 2u>(a, stream);
    } else if (a.N >= 2560u) {
        launch_parts<Decoder, 4u>(a, stream);
    } else {
        launch_parts<Decoder, 8u>(a, stream);
    }
}

void dispatch_rows(uint32_t code_id, const RowsArgs& a, hipStream_t stream) {
    switch (code_id) {
        case 20050u: return launch_rows<rocm_quant::Fitq2Fq0p5Decoder>(a, stream);
        case 20075u: return launch_rows<rocm_quant::Fitq2Fq0p75Decoder>(a, stream);
        case 20100u: return launch_rows<rocm_quant::Fitq2Fq1Decoder>(a, stream);
        case 20125u: return launch_rows<rocm_quant::Fitq2Fq1p25Decoder>(a, stream);
        case 20150u: return launch_rows<rocm_quant::Fitq2Fq1p5Decoder>(a, stream);
        case 20175u: return launch_rows<rocm_quant::Fitq2Fq1p75Decoder>(a, stream);
        case 2020u: return launch_rows<rocm_quant::Fitq2Fq2Decoder>(a, stream);
        case 10325u: return launch_rows<rocm_quant::Fitq2Fq2p5Decoder>(a, stream);
        case 2030u: return launch_rows<rocm_quant::Fitq2Fq3Decoder>(a, stream);
        case 10235u: return launch_rows<rocm_quant::Fitq2Fq3p5Decoder>(a, stream);
        case 4u: return launch_rows<rocm_quant::Fitq2Fq4Decoder>(a, stream);
        case 10345u: return launch_rows<rocm_quant::Fitq2Fq4p5Decoder>(a, stream);
        case 1035u: return launch_rows<rocm_quant::Fitq2Fq5Decoder>(a, stream);
        case 10355u: return launch_rows<rocm_quant::Fitq2Fq5p5Decoder>(a, stream);
        case 1046u: return launch_rows<rocm_quant::Fitq2Fq6Decoder>(a, stream);
        default: throw std::invalid_argument("Hy4Flash ROCm: unsupported FITQ2 code " + std::to_string(code_id));
    }
}

/** Arguments of one grouped expert projection; every work tile holds up to `kBlocks * 16` slots of one expert. */
struct ExpertArgs {
    const float* x = nullptr;
    const int32_t* slots = nullptr;
    const int32_t* tile_expert = nullptr;
    const uint32_t* tile_first = nullptr;
    const uint32_t* tile_count = nullptr;
    const uint32_t* tiles = nullptr;
    const ink::Qwen4FitqExpertDesc* descs = nullptr;
    const uint32_t* streams = nullptr;
    const uint16_t* srow = nullptr;
    float* y = nullptr;
    uint32_t slots_per_x = 1, N = 0, K = 0;
    bool down = false;
};

/** Loads 16 floats rounded to BF16. */
__device__ __forceinline__ Bf16x16 load_rounded16(const float* p) {
    const uint4* q = reinterpret_cast<const uint4*>(p);
    struct Row {
        uint32_t v[8];
    } r;
#pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        const uint4 u = q[i];
        r.v[2u * i] = bf16_bits(__uint_as_float(u.x)) | (bf16_bits(__uint_as_float(u.y)) << 16);
        r.v[2u * i + 1u] = bf16_bits(__uint_as_float(u.z)) | (bf16_bits(__uint_as_float(u.w)) << 16);
    }
    return __builtin_bit_cast(Bf16x16, r);
}

template <typename Decoder, uint32_t kBlocks, uint32_t kColumns>
__device__ __forceinline__ void expert_rows(
    const ExpertArgs& a, const uint32_t* streams, float centre, const float* const (&x)[kBlocks],
    uint32_t blocks, F32x8 (&acc)[kBlocks][kColumns]) {
    const uint32_t tiles_n = a.N >> 4u;
    const uint32_t tiles_k = a.K >> 4u;
    TileReader<Decoder, kColumns> weights(
        streams + static_cast<size_t>(blockIdx.x * kColumns) * Decoder::kTileWords, static_cast<size_t>(tiles_n) * Decoder::kTileWords, tiles_k);
    for (uint32_t tk = 0u; tk < tiles_k; ++tk) {
        Bf16x16 xs[kBlocks] = {};
#pragma unroll
        for (uint32_t b = 0u; b < kBlocks; ++b) {
            if (x[b] != nullptr) xs[b] = load_rounded16(x[b] + static_cast<size_t>(tk) * 16u);
        }
        Bf16x16 w[kColumns];
        weights.next(centre, w);
#pragma unroll
        for (uint32_t b = 0u; b < kBlocks; ++b) {
            if (b >= blocks) break;
#pragma unroll
            for (uint32_t j = 0u; j < kColumns; ++j) acc[b][j] = wmma16(xs[b], w[j], acc[b][j]);
        }
    }
}

template <uint32_t kBlocks, uint32_t kColumns>
__global__ __launch_bounds__(32) void fitq2_expert_kernel(const ExpertArgs a) {
    const uint32_t wt = blockIdx.y;
    if (wt >= *a.tiles) return;
    const uint32_t lane = threadIdx.x;
    const uint32_t row = lane & 15u;
    const uint32_t half = lane >> 4u;
    const uint32_t count = a.tile_count[wt];
    const int32_t* slots = a.slots + a.tile_first[wt];
    const ink::Qwen4FitqExpertDesc& d = a.descs[a.tile_expert[wt]];
    const uint32_t code = a.down ? d.dn_code_id : d.gu_code_id;
    const float centre = a.down ? d.dn_centre : d.gu_centre;
    const uint32_t* streams = a.streams + (a.down ? d.dn_streams_off : d.gu_streams_off);
    const float* x[kBlocks];
#pragma unroll
    for (uint32_t b = 0u; b < kBlocks; ++b) {
        const uint32_t m = 16u * b + row;
        x[b] = m < count ? a.x + static_cast<size_t>(static_cast<uint32_t>(slots[m]) / a.slots_per_x) * a.K : nullptr;
    }
    const uint32_t blocks = (count + 15u) >> 4u;
    F32x8 acc[kBlocks][kColumns] = {};
    switch (code) {
        case 10325u: expert_rows<rocm_quant::Fitq2Fq2p5Decoder>(a, streams, centre, x, blocks, acc); break;
        case 2030u: expert_rows<rocm_quant::Fitq2Fq3Decoder>(a, streams, centre, x, blocks, acc); break;
        case 10235u: expert_rows<rocm_quant::Fitq2Fq3p5Decoder>(a, streams, centre, x, blocks, acc); break;
        default: return;
    }
    const uint16_t* srow = a.srow + (a.down ? d.dn_srow_off : d.gu_srow_off);
#pragma unroll
    for (uint32_t j = 0u; j < kColumns; ++j) {
        const uint32_t n = (blockIdx.x * kColumns + j) * 16u + row;
        const float scale = (a.down ? d.dn_unit : d.gu_unit) * __half2float(*reinterpret_cast<const __half*>(srow + n));
#pragma unroll
        for (uint32_t b = 0u; b < kBlocks; ++b) {
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                const uint32_t m = 16u * b + 2u * e + half;
                if (m < count) a.y[static_cast<size_t>(slots[m]) * a.N + n] = acc[b][j][e] * scale;
            }
        }
    }
}

template <uint32_t kColumns>
void launch_expert_columns(const ExpertArgs& a, uint32_t max_tiles, bool wide, hipStream_t stream) {
    const dim3 grid(a.N / (16u * kColumns), max_tiles);
    if (wide) {
        hipLaunchKernelGGL((fitq2_expert_kernel<2u, kColumns>), grid, 32, 0, stream, a);
    } else {
        hipLaunchKernelGGL((fitq2_expert_kernel<1u, kColumns>), grid, 32, 0, stream, a);
    }
}

void launch_expert_rows(const ExpertArgs& a, uint32_t max_tiles, bool wide, hipStream_t stream) {
    if ((a.N & 127u) == 0u) {
        launch_expert_columns<8u>(a, max_tiles, wide, stream);
    } else {
        launch_expert_columns<1u>(a, max_tiles, wide, stream);
    }
}

}

void launch_hy4_fitq2_linear(
    const Bf16* x, const uint32_t* streams, const uint16_t* srow_f16, const uint32_t* isigns, float* x_rot, Bf16* y_bf16,
    float* y_f32, uint32_t T, uint32_t N, uint32_t K, uint32_t code_id, float unit, float centre, uint32_t rot_in,
    bool reuse_rot, hipStream_t stream) {
    if (T == 0u) return;
    if (!rocm_quant::rocm_quant_is_gfx11_wmma()) {
        rocm_fitq::launch_fitq2_packed_linear_bf16(
            x, streams, srow_f16, isigns, nullptr, x_rot, nullptr, y_bf16, y_f32, T, N, K, code_id, unit, centre, rot_in, 1u,
            stream, reuse_rot);
        return;
    }
    if ((N & 15u) != 0u || (K & 15u) != 0u) throw std::invalid_argument("Hy4Flash ROCm: FITQ2 matrices are tiled by 16");
    if (!reuse_rot) {
        rocm_quant::launch_fwht_rot_bf16_to_f32(x, isigns, x_rot, T, K, rot_in, stream);
        const size_t n = static_cast<size_t>(T) * K;
        hipLaunchKernelGGL(split_rows_kernel, dim3(static_cast<uint32_t>((n + 255u) >> 8u)), 256, 0, stream, x_rot, n);
    }
    RowsArgs a;
    a.x = x_rot;
    a.streams = streams;
    a.srow = srow_f16;
    a.y_bf16 = y_bf16;
    a.y_f32 = y_f32;
    a.M = T;
    a.N = N;
    a.K = K;
    a.unit = unit;
    a.centre = centre;
    dispatch_rows(code_id, a, stream);
}

bool hy4_fitq2_expert_code(uint32_t code_id) { return code_id == 10325u || code_id == 2030u || code_id == 10235u; }

void launch_hy4_fitq2_latent_moe_bf16(
    const Bf16* x, const int32_t* ids, const float* weights, const ink::Qwen4FitqExpertDesc* descs, const uint32_t* gu_streams,
    const uint16_t* gu_srow_f16, const uint32_t* gu_isigns, const uint32_t* dn_streams, const uint16_t* dn_srow_f16,
    const uint32_t* dn_isigns, float* x_rot, float* gu_tilde, float* act_rot, float* dn_tilde, Bf16* out, uint32_t T,
    uint32_t K_top, uint32_t D, uint32_t inter, uint32_t gu_rot_in, uint32_t dn_rot_in, float swiglu_limit, hipStream_t stream) {
    const uint32_t slots = T * K_top;
    if (slots == 0u) return;
    auto& groups = rocm_quant::Fitq2MoeGroupScratch::instance();
    std::lock_guard<std::mutex> lock(groups.mu);
    auto* g = rocm_quant::rocm_quant_is_gfx11_wmma() ? groups.ensure(stream, slots) : nullptr;
    if (g == nullptr) {
        rocm_fitq::launch_fitq2_clamped_moe_bf16(
            x, ids, weights, descs, gu_streams, gu_srow_f16, gu_isigns, dn_streams, dn_srow_f16, dn_isigns, x_rot, gu_tilde,
            act_rot, dn_tilde, out, T, K_top, D, inter, gu_rot_in, dn_rot_in, swiglu_limit, stream);
        return;
    }
    const bool wide = T > 16u;
    const uint32_t rows = wide ? 32u : 16u;
    const uint32_t max_tiles = std::min(slots, slots / rows + 512u);
    rocm_quant::launch_fwht_rot_bf16_to_f32(x, gu_isigns, x_rot, T, D, gu_rot_in, stream);
    hipLaunchKernelGGL(
        rocm_quant::quant_moe_group_slots_kernel, dim3(1u), dim3(256u), 0, stream, ids, g->sorted_slots, g->tile_e, g->tile_off,
        g->tile_cnt, g->n_work_tiles, slots, rows);
    ExpertArgs a;
    a.x = x_rot;
    a.slots = g->sorted_slots;
    a.tile_expert = g->tile_e;
    a.tile_first = g->tile_off;
    a.tile_count = g->tile_cnt;
    a.tiles = g->n_work_tiles;
    a.descs = descs;
    a.streams = gu_streams;
    a.srow = gu_srow_f16;
    a.y = gu_tilde;
    a.slots_per_x = K_top;
    a.N = 2u * inter;
    a.K = D;
    launch_expert_rows(a, max_tiles, wide, stream);
    hipLaunchKernelGGL(
        (rocm_quant::quant_moe_mid_fast_kernel<ink::Qwen4FitqExpertDesc>), dim3(slots), dim3(256u),
        static_cast<size_t>(inter * 2u) * sizeof(float), stream, gu_tilde, ids, descs, nullptr, dn_isigns, act_rot, slots, inter,
        1u, dn_rot_in, swiglu_limit);
    a.x = act_rot;
    a.streams = dn_streams;
    a.srow = dn_srow_f16;
    a.y = dn_tilde;
    a.slots_per_x = 1u;
    a.N = D;
    a.K = inter;
    a.down = true;
    launch_expert_rows(a, max_tiles, wide, stream);
    hipLaunchKernelGGL(
        rocm_quant::quant_moe_weighted_sum_bf16_kernel, dim3((D / 4u + 63u) >> 6u, T), dim3(64u), 0, stream, dn_tilde, ids,
        weights, out, T, K_top, D);
}

}
}
