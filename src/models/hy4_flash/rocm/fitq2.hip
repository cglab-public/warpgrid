#include "models/hy4_flash/rocm/kernels.hpp"
#include "models/hy4_flash/rocm/wmma.hpp"
#include "rocm/kernels_fitq.hpp"
#include "models/qwen4/fitq_weights.hpp"
#include "rocm/quant_skeleton.hpp"
#include <algorithm>
#include <mutex>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace ink {
namespace hy4_rocm {

namespace {

using Bf16 = __hip_bfloat16;

/** Arguments of `y[m, n] = unit * srow[n] * x_scale[m] * sum_k x[m, k] * code[n, k]`; exactly one output is set. */
struct RowsArgs {
    const _Float16* x = nullptr;
    const float* x_scale = nullptr;
    const uint32_t* streams = nullptr;
    const uint16_t* srow = nullptr;
    Bf16* y_bf16 = nullptr;
    float* y_f32 = nullptr;
    uint32_t M = 0, N = 0, K = 0;
    float unit = 1.0f, centre = 0.0f;
};

/** Channels that one group of `rotate_rows_fp16_kernel` covers. */
constexpr uint32_t kRotateChannels = 1024u;

/** Returns the exponent of the power of two that keeps every rotated value of a BF16 row of `K` channels below 2^15. */
__device__ __forceinline__ int row_gain_exponent(const uint2* words, uint32_t K, uint32_t* s_max) {
    uint32_t top = 0u;
    for (uint32_t i = threadIdx.x; i < K / 4u; i += 256u) {
        const uint2 v = words[i];
        top = max(top, max(max(v.x & 0x7FFFu, (v.x >> 16) & 0x7FFFu), max(v.y & 0x7FFFu, (v.y >> 16) & 0x7FFFu)));
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) top = max(top, __shfl_xor(top, d, 32));
    if ((threadIdx.x & 31u) == 0u) s_max[threadIdx.x >> 5u] = top;
    __syncthreads();
#pragma unroll
    for (uint32_t w = 0u; w < 8u; ++w) top = max(top, s_max[w]);
    return top == 0u ? 0 : min(137 - static_cast<int>(top >> 7u), 120);
}

__device__ __forceinline__ float power_of_two(int e) { return __uint_as_float(static_cast<uint32_t>(e + 127) << 23); }

/** Writes the factor that undoes the gain of each BF16 row. */
__global__ __launch_bounds__(256) void row_scale_kernel(const Bf16* x, float* scale, uint32_t K) {
    __shared__ uint32_t s_max[8];
    const uint2* words = reinterpret_cast<const uint2*>(x + static_cast<size_t>(blockIdx.x) * K);
    const int up = row_gain_exponent(words, K, s_max);
    if (threadIdx.x == 0u) scale[blockIdx.x] = power_of_two(-up);
}

/**
 * Rotates BF16 rows and stores them as FP16 values times the gain of the row; `scale[m]` undoes it. A group covers
 * `kRotateChannels` channels, one block of 128 per wave, or copies them when `rotate` is false. It reads `scale` when `kScaled`
 * and otherwise finds and writes it.
 */
template <bool kScaled>
__global__ __launch_bounds__(256) void rotate_rows_fp16_kernel(
    const Bf16* x, const uint32_t* signs, _Float16* y, float* scale, uint32_t K, bool rotate) {
    const uint32_t m = blockIdx.y;
    const size_t at = static_cast<size_t>(m) * K;
    const uint2* words = reinterpret_cast<const uint2*>(x + at);
    float gain;
    if constexpr (kScaled) {
        gain = 1.0f / scale[m];
    } else {
        __shared__ uint32_t s_max[8];
        const int up = row_gain_exponent(words, K, s_max);
        gain = power_of_two(up);
        if (threadIdx.x == 0u) scale[m] = power_of_two(-up);
    }
    const uint32_t k = blockIdx.x * kRotateChannels + threadIdx.x * 4u;
    if (k >= K) return;
    const uint2 raw = words[k / 4u];
    float v[4] = {__uint_as_float(raw.x << 16), __uint_as_float(raw.x & 0xFFFF0000u), __uint_as_float(raw.y << 16),
                  __uint_as_float(raw.y & 0xFFFF0000u)};
    if (signs != nullptr) {
#pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            if (rocm_quant::read_sign_bit(signs, k + i)) v[i] = -v[i];
        }
    }
    float norm = gain;
    if (rotate) {
        rocm_quant::fwht_wave32_4x(v[0], v[1], v[2], v[3]);
        norm *= rocm_quant::kInvSqrt128;
    }
    struct Four {
        _Float16 v[4];
    } out;
#pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) out.v[i] = static_cast<_Float16>(v[i] * norm);
    reinterpret_cast<uint2*>(y + at)[k / 4u] = __builtin_bit_cast(uint2, out);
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

/** Converts four code bytes to FP16; codes minus a half-integer centre are exact in FP16. */
__device__ __forceinline__ uint2 codes_to_fp16(uint32_t c, float centre) {
    struct Four {
        _Float16 v[4];
    } r;
#pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) r.v[i] = static_cast<_Float16>(static_cast<float>((c >> (8u * i)) & 0xFFu) - centre);
    return __builtin_bit_cast(uint2, r);
}

/**
 * Decodes `kColumns` neighbouring FITQ2 tiles per wave in registers; lane `l` gets row `l % 16` of each as codes minus the
 * centre, in the element type of `V`.
 */
template <typename Decoder, uint32_t kColumns, typename V = Bf16x16>
struct TileReader {
    __device__ __forceinline__ static uint2 convert(uint32_t c, float centre) {
        if constexpr (std::is_same_v<V, Fp16x16>) {
            return codes_to_fp16(c, centre);
        } else {
            return codes_to_bf16(c, centre);
        }
    }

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

    __device__ __forceinline__ void next_codes(uint2 (&out)[kColumns]) {
        typename Decoder::TileRegs ahead[kColumns] = {};
        tile += stride;
        if (--left > 0u) load(ahead);
#pragma unroll
        for (uint32_t j = 0u; j < kColumns; ++j) {
            out[j] = make_uint2(Decoder::decode4_u8_regs(cur[j], step0), Decoder::decode4_u8_regs(cur[j], step1));
            cur[j] = ahead[j];
        }
    }

    __device__ __forceinline__ void next(float centre, V (&out)[kColumns]) {
        struct Row {
            uint2 v[4];
        };
        uint2 codes[kColumns];
        next_codes(codes);
        const bool upper = (threadIdx.x & 16u) != 0u;
#pragma unroll
        for (uint32_t j = 0u; j < kColumns; ++j) {
            const uint2 c = codes[j];
            const uint32_t d0 = swap_wave_halves(c.x);
            const uint32_t d1 = swap_wave_halves(c.y);
            const Row row{{convert(upper ? d0 : c.x, centre), convert(upper ? d1 : c.y, centre), convert(upper ? c.x : d0, centre),
                           convert(upper ? c.y : d1, centre)}};
            out[j] = __builtin_bit_cast(V, row);
        }
    }

    /** Like `next`, but lane `l` gets only columns `[8 * (l / 16), 8 * (l / 16) + 8)` of its row. */
    __device__ __forceinline__ void next_half(float centre, uint4 (&out)[kColumns]) {
        uint2 codes[kColumns];
        next_codes(codes);
#pragma unroll
        for (uint32_t j = 0u; j < kColumns; ++j) {
            const uint2 a = convert(codes[j].x, centre);
            const uint2 b = convert(codes[j].y, centre);
            out[j] = make_uint4(a.x, a.y, b.x, b.y);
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
        uint4 v[2];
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
    TileReader<Decoder, kColumns, Fp16x16> weights(
        a.streams + k0 * stride + static_cast<size_t>(tn) * Decoder::kTileWords, stride, k1 - k0);
    const uint4* x = reinterpret_cast<const uint4*>(a.x + static_cast<size_t>(m0 + row) * a.K);
    F32x8 sum[kBlocks][kColumns] = {};
    F32x8 acc[kBlocks][kColumns] = {};
    for (uint32_t tk = k0; tk < k1; ++tk) {
        Fp16x16 xs[kBlocks] = {};
#pragma unroll
        for (uint32_t b = 0u; b < kBlocks; ++b) {
            if (m0 + b * 16u + row >= a.M) continue;
            const uint4* q = x + static_cast<size_t>(b) * 2u * a.K + static_cast<size_t>(tk) * 2u;
            xs[b] = __builtin_bit_cast(Fp16x16, (RowX{q[0], q[1]}));
        }
        Fp16x16 w[kColumns];
        weights.next(a.centre, w);
#pragma unroll
        for (uint32_t b = 0u; b < kBlocks; ++b) {
#pragma unroll
            for (uint32_t j = 0u; j < kColumns; ++j) acc[b][j] = wmma16(xs[b], w[j], acc[b][j]);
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
                const float v = sum[b][j][e] * (scale * a.x_scale[m]);
                if (a.y_bf16 != nullptr) {
                    a.y_bf16[at] = __float2bfloat16(v);
                } else {
                    a.y_f32[at] = v;
                }
            }
        }
    }
}

/**
 * Does the work of `fitq2_rows_kernel` for `kWaves * kBlocks * 16` rows while decoding every tile once, and gives the same bits. Each
 * wave decodes every `kWaves`-th step of the input channels into shared memory and multiplies its own rows by all of them.
 */
template <typename Decoder, uint32_t kWaves, uint32_t kBlocks, uint32_t kColumns, uint32_t kParts>
__global__ __launch_bounds__(kWaves * 32) void fitq2_shared_rows_kernel(const RowsArgs a) {
    struct Row {
        uint4 v[2];
    };
    __shared__ uint4 s_w[2][kWaves][kColumns][16][2];
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave = threadIdx.x >> 5u;
    const uint32_t row = lane & 15u;
    const uint32_t half = lane >> 4u;
    const uint32_t tn = blockIdx.x * kColumns;
    const uint32_t m0 = (blockIdx.y * kWaves + wave) * 16u * kBlocks;
    const uint32_t tiles_k = a.K >> 4u;
    const uint32_t range = (tiles_k + kParts - 1u) / kParts;
    const uint32_t phases = (tiles_k + kWaves - 1u) / kWaves;
    const size_t stride = static_cast<size_t>(a.N >> 4u) * Decoder::kTileWords;
    TileReader<Decoder, kColumns, Fp16x16> weights(
        a.streams + wave * stride + static_cast<size_t>(tn) * Decoder::kTileWords, stride * kWaves,
        tiles_k > wave ? (tiles_k - wave + kWaves - 1u) / kWaves : 0u);
    const auto decode = [&](uint32_t phase) {
        if (phase * kWaves + wave >= tiles_k) return;
        uint4 w[kColumns];
        weights.next_half(a.centre, w);
#pragma unroll
        for (uint32_t j = 0u; j < kColumns; ++j) s_w[phase & 1u][wave][j][row][half] = w[j];
    };
    const uint4* x = reinterpret_cast<const uint4*>(a.x + static_cast<size_t>(m0 + row) * a.K);
    F32x8 sum[kBlocks][kColumns] = {};
    F32x8 acc[kBlocks][kColumns] = {};
    decode(0u);
    for (uint32_t phase = 0u; phase < phases; ++phase) {
        __syncthreads();
        if (phase + 1u < phases) decode(phase + 1u);
        if (m0 >= a.M) continue;
        for (uint32_t s = 0u; s < kWaves; ++s) {
            const uint32_t tk = phase * kWaves + s;
            if (tk >= tiles_k) break;
            Fp16x16 xs[kBlocks] = {};
#pragma unroll
            for (uint32_t b = 0u; b < kBlocks; ++b) {
                if (m0 + b * 16u + row >= a.M) continue;
                const uint4* q = x + static_cast<size_t>(b) * 2u * a.K + static_cast<size_t>(tk) * 2u;
                xs[b] = __builtin_bit_cast(Fp16x16, (Row{q[0], q[1]}));
            }
            Fp16x16 w[kColumns];
#pragma unroll
            for (uint32_t j = 0u; j < kColumns; ++j) {
                const uint4* q = s_w[phase & 1u][s][j][row];
                w[j] = __builtin_bit_cast(Fp16x16, (Row{q[0], q[1]}));
            }
#pragma unroll
            for (uint32_t b = 0u; b < kBlocks; ++b) {
#pragma unroll
                for (uint32_t j = 0u; j < kColumns; ++j) acc[b][j] = wmma16(xs[b], w[j], acc[b][j]);
            }
            if (kParts > 1u && (tk + 1u) % range == 0u) {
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
    }
    if (m0 >= a.M) return;
#pragma unroll
    for (uint32_t j = 0u; j < kColumns; ++j) {
        const uint32_t n = (tn + j) * 16u + row;
        const float scale = a.unit * __half2float(*reinterpret_cast<const __half*>(a.srow + n));
#pragma unroll
        for (uint32_t b = 0u; b < kBlocks; ++b) {
            sum[b][j] += acc[b][j];
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                const uint32_t m = m0 + 16u * b + 2u * e + half;
                if (m >= a.M) continue;
                const size_t at = static_cast<size_t>(m) * a.N + n;
                const float v = sum[b][j][e] * (scale * a.x_scale[m]);
                if (a.y_bf16 != nullptr) {
                    a.y_bf16[at] = __float2bfloat16(v);
                } else {
                    a.y_f32[at] = v;
                }
            }
        }
    }
}

template <typename Decoder, uint32_t kWaves, uint32_t kBlocks, uint32_t kColumns, uint32_t kParts>
void launch_shared_rows(const RowsArgs& a, hipStream_t stream) {
    constexpr uint32_t kRows = kWaves * kBlocks * 16u;
    hipLaunchKernelGGL(
        (fitq2_shared_rows_kernel<Decoder, kWaves, kBlocks, kColumns, kParts>),
        dim3(a.N / (16u * kColumns), (a.M + kRows - 1u) / kRows), kWaves * 32u, 0, stream, a);
}

template <typename Decoder, uint32_t kParts>
void launch_parts(const RowsArgs& a, hipStream_t stream) {
    if (a.M > 32u && (a.N & 63u) == 0u) {
        launch_shared_rows<Decoder, 4u, 2u, 4u, kParts>(a, stream);
    } else if (a.M > 16u && (a.N & 63u) == 0u) {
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

/** Rotates BF16 rows in blocks of 128 channels, or copies them when `rotate` is false, and rounds the result to BF16. */
__global__ __launch_bounds__(32) void rotate_rows_bf16_kernel(const Bf16* x, const uint32_t* signs, Bf16* y, uint32_t K, bool rotate) {
    const uint32_t k = blockIdx.x * 128u + threadIdx.x * 4u;
    if (k >= K) return;
    const size_t at = static_cast<size_t>(blockIdx.y) * K + k;
    float v[4];
#pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        v[i] = bf16_at(x + at + i);
        if (rocm_quant::read_sign_bit(signs, k + i)) v[i] = -v[i];
    }
    if (rotate) {
        rocm_quant::fwht_wave32_4x(v[0], v[1], v[2], v[3]);
#pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) v[i] *= rocm_quant::kInvSqrt128;
    }
    *reinterpret_cast<uint2*>(y + at) = make_uint2(bf16_bits(v[0]) | (bf16_bits(v[1]) << 16), bf16_bits(v[2]) | (bf16_bits(v[3]) << 16));
}

/** Clamped SwiGLU of one slot's gate and up halves, rotated for the expert's down projection and rounded to BF16. */
__global__ __launch_bounds__(32) void expert_act_kernel(
    const float* gu, const int32_t* ids, const ink::Qwen4FitqExpertDesc* descs, const uint32_t* signs, Bf16* act, uint32_t inter,
    bool rotate, float limit) {
    const uint32_t k = blockIdx.x * 128u + threadIdx.x * 4u;
    const uint32_t slot = blockIdx.y;
    if (k >= inter) return;
    uint2* out = reinterpret_cast<uint2*>(act + static_cast<size_t>(slot) * inter + k);
    if (ids[slot] < 0) {
        *out = make_uint2(0u, 0u);
        return;
    }
    const uint32_t* sign = rotate && signs != nullptr ? signs + descs[ids[slot]].dn_isigns_off : nullptr;
    const float* row = gu + static_cast<size_t>(slot) * 2u * inter + k;
    const float4 gate = *reinterpret_cast<const float4*>(row);
    const float4 up = *reinterpret_cast<const float4*>(row + inter);
    float v[4] = {gate.x, gate.y, gate.z, gate.w};
    const float u[4] = {up.x, up.y, up.z, up.w};
#pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        float g = v[i];
        float w = u[i];
        if (limit > 0.0f) {
            g = fminf(g, limit);
            w = fminf(fmaxf(w, -limit), limit);
        }
        v[i] = (g / (1.0f + expf(-g))) * w;
        if (rocm_quant::read_sign_bit(sign, k + i)) v[i] = -v[i];
    }
    if (rotate) {
        rocm_quant::fwht_wave32_4x(v[0], v[1], v[2], v[3]);
#pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) v[i] *= rocm_quant::kInvSqrt128;
    }
    *out = make_uint2(bf16_bits(v[0]) | (bf16_bits(v[1]) << 16), bf16_bits(v[2]) | (bf16_bits(v[3]) << 16));
}

/** Arguments of one grouped expert projection; every work tile holds up to `kBlocks * 16` slots of one expert. */
struct ExpertArgs {
    const Bf16* x = nullptr;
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

template <typename Decoder, uint32_t kBlocks, uint32_t kColumns>
__device__ __forceinline__ void expert_rows(
    const ExpertArgs& a, const uint32_t* streams, float centre, const Bf16* const (&x)[kBlocks],
    uint32_t blocks, F32x8 (&acc)[kBlocks][kColumns]) {
    const uint32_t tiles_n = a.N >> 4u;
    const uint32_t tiles_k = a.K >> 4u;
    TileReader<Decoder, kColumns> weights(
        streams + static_cast<size_t>(blockIdx.x * kColumns) * Decoder::kTileWords, static_cast<size_t>(tiles_n) * Decoder::kTileWords, tiles_k);
    for (uint32_t tk = 0u; tk < tiles_k; ++tk) {
        Bf16x16 xs[kBlocks] = {};
#pragma unroll
        for (uint32_t b = 0u; b < kBlocks; ++b) {
            if (x[b] != nullptr) xs[b] = load_bf16x16(x[b] + static_cast<size_t>(tk) * 16u, 16u);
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
    const Bf16* x[kBlocks];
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
    if ((N & 15u) != 0u || (K & 15u) != 0u) throw std::invalid_argument("Hy4Flash ROCm: FITQ2 matrices are tiled by 16");
    if (rot_in != 128u && rot_in > 1u) throw std::invalid_argument("Hy4Flash ROCm: FITQ2 rows rotate in blocks of 128");
    auto* packed = reinterpret_cast<_Float16*>(x_rot);
    float* scale = x_rot + static_cast<size_t>(T) * (K / 2u);
    if (!reuse_rot) {
        const uint32_t groups = (K + kRotateChannels - 1u) / kRotateChannels;
        if (groups > 1u) {
            hipLaunchKernelGGL(row_scale_kernel, dim3(T), 256, 0, stream, x, scale, K);
            hipLaunchKernelGGL(rotate_rows_fp16_kernel<true>, dim3(groups, T), 256, 0, stream, x, isigns, packed, scale, K, rot_in == 128u);
        } else {
            hipLaunchKernelGGL(rotate_rows_fp16_kernel<false>, dim3(groups, T), 256, 0, stream, x, isigns, packed, scale, K, rot_in == 128u);
        }
    }
    RowsArgs a;
    a.x = packed;
    a.x_scale = scale;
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
    uint32_t K_top, uint32_t D, uint32_t inter, uint32_t gu_rot_in, uint32_t dn_rot_in, float swiglu_limit, hipStream_t stream,
    Hy4StageHook stage) {
    const uint32_t slots = T * K_top;
    if (slots == 0u) return;
    auto& groups = rocm_quant::Fitq2MoeGroupScratch::instance();
    std::lock_guard<std::mutex> lock(groups.mu);
    auto* g = groups.ensure(stream, slots);
    if (g == nullptr) throw std::runtime_error("Hy4Flash ROCm: out of memory for the expert groups");
    const bool wide = T > 16u;
    const uint32_t rows = wide ? 32u : 16u;
    const uint32_t max_tiles = std::min(slots, slots / rows + 512u);
    if ((gu_rot_in != 128u && gu_rot_in > 1u) || (dn_rot_in != 128u && dn_rot_in > 1u) || (inter & 3u) != 0u || (D & 3u) != 0u) {
        throw std::invalid_argument("Hy4Flash ROCm: unsupported expert shape");
    }
    auto* x_rows = reinterpret_cast<Bf16*>(x_rot);
    auto* act_rows = reinterpret_cast<Bf16*>(act_rot);
    hipLaunchKernelGGL(rotate_rows_bf16_kernel, dim3((D + 127u) >> 7u, T), 32, 0, stream, x, gu_isigns, x_rows, D, gu_rot_in == 128u);
    hipLaunchKernelGGL(
        rocm_quant::quant_moe_group_slots_kernel, dim3(1u), dim3(256u), 0, stream, ids, g->sorted_slots, g->tile_e, g->tile_off,
        g->tile_cnt, g->n_work_tiles, slots, rows);
    stage("moe_group");
    ExpertArgs a;
    a.x = x_rows;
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
    stage("moe_gate_up");
    hipLaunchKernelGGL(
        expert_act_kernel, dim3((inter + 127u) >> 7u, slots), 32, 0, stream, gu_tilde, ids, descs, dn_isigns, act_rows, inter,
        dn_rot_in == 128u, swiglu_limit);
    stage("moe_act");
    a.x = act_rows;
    a.streams = dn_streams;
    a.srow = dn_srow_f16;
    a.y = dn_tilde;
    a.slots_per_x = 1u;
    a.N = D;
    a.K = inter;
    a.down = true;
    launch_expert_rows(a, max_tiles, wide, stream);
    stage("moe_down");
    hipLaunchKernelGGL(
        rocm_quant::quant_moe_weighted_sum_bf16_kernel, dim3((D / 4u + 63u) >> 6u, T), dim3(64u), 0, stream, dn_tilde, ids,
        weights, out, T, K_top, D);
    stage("moe_sum");
}

}
}
