#include "models/hy4_flash/rocm/fitq2_tiles.hpp"
#include "models/hy4_flash/rocm/kernels.hpp"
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

/** Arguments of `y[m, n] = unit * srow[n] * x_scale[m] * sum_k x[m, k] * code[n, k]`; exactly one output is set. */
struct RowsArgs {
    const _Float16* x = nullptr;
    const float* x_scale = nullptr;
    const uint32_t* streams = nullptr;
    const uint16_t* srow = nullptr;
    Bf16* y_bf16 = nullptr;
    float* y_f32 = nullptr;
    uint32_t M = 0, N = 0, K = 0, ldx = 0, ldy = 0;
    float unit = 1.0f, centre = 0.0f;
    bool add_to_y = false;
};

/** Channels that one group of `rotate_rows_fp16_kernel` covers. */
constexpr uint32_t kRotateChannels = 1024u;

/** Exponent of the power of two that keeps rotated blocks of 128 values below 2^15 when the largest value has this FP32 exponent field. */
__device__ __forceinline__ int gain_exponent(uint32_t field) { return field == 0u ? 0 : min(137 - static_cast<int>(field), 120); }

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
    return gain_exponent(top >> 7u);
}

__device__ __forceinline__ float power_of_two(int e) { return __uint_as_float(static_cast<uint32_t>(e + 127) << 23); }

/** Writes the factor that undoes the gain of each BF16 row. */
__global__ __launch_bounds__(256) void row_scale_kernel(const Bf16* x, float* scale, uint32_t K, uint32_t ldx) {
    __shared__ uint32_t s_max[8];
    const uint2* words = reinterpret_cast<const uint2*>(x + static_cast<size_t>(blockIdx.x) * ldx);
    const int up = row_gain_exponent(words, K, s_max);
    if (threadIdx.x == 0u) scale[blockIdx.x] = power_of_two(-up);
}

/**
 * Rotates BF16 rows and stores them as FP16 values times the gain of the row; `scale[m]` undoes it. A group covers
 * `kRotateChannels` channels, one block of 128 per wave, or copies them when `rotate` is false. It reads `scale` when `kScaled`
 * and otherwise finds and writes it. The channels are stored in the order of `packed_channel`.
 */
template <bool kScaled>
__global__ __launch_bounds__(256) void rotate_rows_fp16_kernel(
    const Bf16* x, const uint32_t* signs, _Float16* y, float* scale, uint32_t K, uint32_t ldx, uint32_t ldy, bool rotate) {
    const uint32_t m = blockIdx.y;
    const uint2* words = reinterpret_cast<const uint2*>(x + static_cast<size_t>(m) * ldx);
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
    for (uint32_t i = 0u; i < 4u; ++i) out.v[packed_channel(i)] = static_cast<_Float16>(v[i] * norm);
    reinterpret_cast<uint2*>(y + static_cast<size_t>(m) * ldy)[k / 4u] = __builtin_bit_cast(uint2, out);
}

/**
 * Multiplies `kBlocks * 16` input rows by `kColumns * 16` output rows of a FITQ2 matrix, decoding every tile once. The input channels
 * are summed in `kParts` ranges, by one wave each when `kShared` and one after the other when not, so that a row gets
 * the same bits whatever the number of rows.
 */
template <typename Decoder, uint32_t kBlocks, uint32_t kColumns, uint32_t kParts, bool kShared>
__global__ __launch_bounds__(kShared ? kParts * 32 : 32) void fitq2_rows_kernel(const RowsArgs a) {
    __shared__ float part[kShared ? kParts : 1u][kShared ? kColumns : 1u][kShared ? 16u * kBlocks : 1u][16];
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
        a.streams + k0 * stride + static_cast<size_t>(tn) * Decoder::kTileWords, stride, k1 - k0, a.centre);
    const _Float16* x = a.x + static_cast<size_t>(blockIdx.y * (blockDim.x >> 5u) * 16u * kBlocks) * a.ldx;
    uint32_t row_at[kBlocks];
#pragma unroll
    for (uint32_t b = 0u; b < kBlocks; ++b) {
        row_at[b] = (min(m0 + 16u * b + row, a.M - 1u) - blockIdx.y * (blockDim.x >> 5u) * 16u * kBlocks) * a.ldx * 2u;
    }
    F32x8 sum[kBlocks][kColumns] = {};
    F32x8 acc[kBlocks][kColumns] = {};
    for (uint32_t tk = k0; tk < k1; ++tk) {
        Fp16x16 xs[kBlocks];
#pragma unroll
        for (uint32_t b = 0u; b < kBlocks; ++b) xs[b] = load_row16<Fp16x16>(x + static_cast<size_t>(tk) * 16u, row_at[b]);
        Fp16x16 w[kColumns];
        weights.next(w);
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
        for (uint32_t j = 0u; j < kColumns; ++j) {
#pragma unroll
            for (uint32_t b = 0u; b < kBlocks; ++b) {
#pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) part[wave][j][16u * b + 2u * e + half][row] = acc[b][j][e];
            }
        }
        __syncthreads();
        if (wave != 0u) return;
#pragma unroll
        for (uint32_t j = 0u; j < kColumns; ++j) {
#pragma unroll
            for (uint32_t b = 0u; b < kBlocks; ++b) {
#pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) {
#pragma unroll
                    for (uint32_t s = 0u; s < kParts; ++s) sum[b][j][e] += part[s][j][16u * b + 2u * e + half][row];
                }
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
                const size_t at = static_cast<size_t>(m) * a.ldy + n;
                const float v = sum[b][j][e] * (scale * a.x_scale[m]);
                if (a.y_bf16 != nullptr) {
                    if (a.add_to_y) {
                        const float cur = __bfloat162float(a.y_bf16[at]);
                        const float add_v = __bfloat162float(__float2bfloat16(v));
                        a.y_bf16[at] = __float2bfloat16(cur + add_v);
                    } else {
                        a.y_bf16[at] = __float2bfloat16(v);
                    }
                } else {
                    a.y_f32[at] = a.add_to_y ? a.y_f32[at] + v : v;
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
    TileReader<Decoder, kColumns> weights(
        a.streams + wave * stride + static_cast<size_t>(tn) * Decoder::kTileWords, stride * kWaves,
        tiles_k > wave ? (tiles_k - wave + kWaves - 1u) / kWaves : 0u, a.centre);
    const auto decode = [&](uint32_t phase) {
        if (phase * kWaves + wave >= tiles_k) return;
        uint4 w[kColumns];
        weights.next_half(w);
#pragma unroll
        for (uint32_t j = 0u; j < kColumns; ++j) s_w[phase & 1u][wave][j][row][half] = w[j];
    };
    const _Float16* x = a.x + static_cast<size_t>(blockIdx.y * (blockDim.x >> 5u) * 16u * kBlocks) * a.ldx;
    uint32_t row_at[kBlocks];
#pragma unroll
    for (uint32_t b = 0u; b < kBlocks; ++b) {
        row_at[b] = (min(m0 + 16u * b + row, a.M - 1u) - blockIdx.y * (blockDim.x >> 5u) * 16u * kBlocks) * a.ldx * 2u;
    }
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
            Fp16x16 xs[kBlocks];
#pragma unroll
            for (uint32_t b = 0u; b < kBlocks; ++b) xs[b] = load_row16<Fp16x16>(x + static_cast<size_t>(tk) * 16u, row_at[b]);
            Fp16x16 w[kColumns];
#pragma unroll
            for (uint32_t j = 0u; j < kColumns; ++j) {
                const uint4* q = s_w[phase & 1u][s][j][row];
                w[j] = __builtin_bit_cast(Fp16x16, (RowWords{q[0], q[1]}));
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
                const size_t at = static_cast<size_t>(m) * a.ldy + n;
                const float v = sum[b][j][e] * (scale * a.x_scale[m]);
                if (a.y_bf16 != nullptr) {
                    if (a.add_to_y) {
                        const float cur = __bfloat162float(a.y_bf16[at]);
                        const float add_v = __bfloat162float(__float2bfloat16(v));
                        a.y_bf16[at] = __float2bfloat16(cur + add_v);
                    } else {
                        a.y_bf16[at] = __float2bfloat16(v);
                    }
                } else {
                    a.y_f32[at] = a.add_to_y ? a.y_f32[at] + v : v;
                }
            }
        }
    }
}

/** FP16 rows of the products below, `ld` channels apart, and the scales that undo their gains. */
struct PackedRows {
    _Float16* rows = nullptr;
    float* scale = nullptr;
    uint32_t ld = 0;
};

/** Places `T` rows of `K` channels and their scales in `buffer`. */
PackedRows packed_rows(float* buffer, uint32_t T, uint32_t K) {
    const uint32_t ld = static_cast<uint32_t>(hy4_padded_row(K));
    return {reinterpret_cast<_Float16*>(buffer), buffer + static_cast<size_t>(T) * (ld / 2u), ld};
}

/** Packs `T` BF16 rows of `K` channels that are `ldx` channels apart. */
__global__ __launch_bounds__(256) void rotate_rows_fp16_fused_kernel(
    const Bf16* x, const uint32_t* signs, _Float16* y, float* scale, uint32_t K, uint32_t ldx, uint32_t ldy, bool rotate) {
    __shared__ uint32_t s_max[8];
    const uint32_t m = blockIdx.x;
    const uint2* words = reinterpret_cast<const uint2*>(x + static_cast<size_t>(m) * ldx);
    const int up = row_gain_exponent(words, K, s_max);
    const float gain = power_of_two(up);
    if (threadIdx.x == 0u) scale[m] = power_of_two(-up);
    const float norm = rotate ? gain * rocm_quant::kInvSqrt128 : gain;
    uint2* dst = reinterpret_cast<uint2*>(y + static_cast<size_t>(m) * ldy);
    for (uint32_t base = 0u; base < K; base += kRotateChannels) {
        const uint32_t k = base + threadIdx.x * 4u;
        if (k >= K) break;
        const uint2 raw = words[k / 4u];
        float v[4] = {__uint_as_float(raw.x << 16), __uint_as_float(raw.x & 0xFFFF0000u), __uint_as_float(raw.y << 16),
                      __uint_as_float(raw.y & 0xFFFF0000u)};
        if (signs != nullptr) {
#pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                if (rocm_quant::read_sign_bit(signs, k + i)) v[i] = -v[i];
            }
        }
        if (rotate) rocm_quant::fwht_wave32_4x(v[0], v[1], v[2], v[3]);
        struct Four {
            _Float16 v[4];
        } out;
#pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) out.v[packed_channel(i)] = static_cast<_Float16>(v[i] * norm);
        dst[k / 4u] = __builtin_bit_cast(uint2, out);
    }
}

void launch_fp16_rows(
    const Bf16* x, uint32_t ldx, const uint32_t* signs, const PackedRows& y, uint32_t T, uint32_t K, bool rotate, hipStream_t stream) {
    const uint32_t groups = (K + kRotateChannels - 1u) / kRotateChannels;
    if (groups == 1u) {
        hipLaunchKernelGGL(
            rotate_rows_fp16_kernel<false>, dim3(1u, T), 256, 0, stream, x, signs, y.rows, y.scale, K, ldx, y.ld, rotate);
    } else if (T <= 32u && K <= 16384u) {
        hipLaunchKernelGGL(
            rotate_rows_fp16_fused_kernel, dim3(T), 256, 0, stream, x, signs, y.rows, y.scale, K, ldx, y.ld, rotate);
    } else {
        hipLaunchKernelGGL(row_scale_kernel, dim3(T), 256, 0, stream, x, y.scale, K, ldx);
        hipLaunchKernelGGL(
            rotate_rows_fp16_kernel<true>, dim3(groups, T), 256, 0, stream, x, signs, y.rows, y.scale, K, ldx, y.ld, rotate);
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
    constexpr bool kSplit = kParts > 1u;
    if (a.M > 128u && (a.N & 63u) == 0u) {
        launch_shared_rows<Decoder, 8u, 2u, 4u, kParts>(a, stream);
    } else if (a.M > 32u && (a.N & 63u) == 0u) {
        launch_shared_rows<Decoder, 4u, 2u, 4u, kParts>(a, stream);
    } else if (a.M > 32u) {
        hipLaunchKernelGGL(
            (fitq2_rows_kernel<Decoder, 2u, 1u, kParts, false>), dim3(a.N >> 4u, (a.M + 31u) >> 5u), 32, 0, stream, a);
    } else if (a.M > 16u) {
        if constexpr (kParts <= 4u) {
            if ((a.N & 31u) == 0u) {
                hipLaunchKernelGGL((fitq2_rows_kernel<Decoder, 2u, 2u, kParts, kSplit>), dim3(a.N >> 5u), kParts * 32u, 0, stream, a);
                return;
            }
        }
        hipLaunchKernelGGL((fitq2_rows_kernel<Decoder, 2u, 1u, kParts, kSplit>), dim3(a.N >> 4u), kParts * 32u, 0, stream, a);
    } else if ((a.N & 31u) == 0u) {
        hipLaunchKernelGGL((fitq2_rows_kernel<Decoder, 1u, 2u, kParts, kSplit>), dim3(a.N >> 5u), kParts * 32u, 0, stream, a);
    } else {
        hipLaunchKernelGGL((fitq2_rows_kernel<Decoder, 1u, 1u, kParts, kSplit>), dim3(a.N >> 4u), kParts * 32u, 0, stream, a);
    }
}

template <typename Decoder>
void launch_rows(const RowsArgs& a, hipStream_t stream) {
    if (a.N >= 12288u) {
        launch_parts<Decoder, 1u>(a, stream);
    } else if (a.N >= 6144u) {
        launch_parts<Decoder, 2u>(a, stream);
    } else if (a.N >= 2560u && a.K < 8192u) {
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

/**
 * Arguments of one grouped expert projection of `N` output channels; every work tile holds up to `kBlocks * 16` slots of one expert.
 * The first projection has `2 * N` rows of weights, gates first, and stores their clamped SwiGLU.
 */
struct ExpertArgs {
    const _Float16* x = nullptr;
    const float* x_scale = nullptr;
    const int32_t* slots = nullptr;
    const int32_t* tile_expert = nullptr;
    const uint32_t* tile_first = nullptr;
    const uint32_t* tile_count = nullptr;
    const uint32_t* tiles = nullptr;
    const ink::Qwen4FitqExpertDesc* descs = nullptr;
    const uint32_t* streams = nullptr;
    const uint16_t* srow = nullptr;
    Bf16* y = nullptr;
    uint32_t slots_per_x = 1, N = 0, K = 0, ldx = 0;
    float limit = 0.0f;
};

/** Largest expert width, in channels, that one group of `expert_rotate_kernel` covers. */
constexpr uint32_t kExpertChannels = 2048u;

/**
 * Rotates one row of activations for the down projection of its expert and stores it as FP16 values times a gain in the channel order
 * of `packed_channel`; `scale` undoes the gain. Rows are in the order of `a.slots`. One group covers the whole row.
 */
__global__ __launch_bounds__(kExpertChannels / 4u) void expert_rotate_kernel(
    const ExpertArgs a, const Bf16* act, const int32_t* ids, const ink::Qwen4FitqExpertDesc* descs, const uint32_t* signs, _Float16* y,
    float* scale, uint32_t inter, uint32_t ldy, bool rotate) {
    __shared__ uint32_t s_max[kExpertChannels / 128u];
    if (*a.tiles == 0u) return;
    const uint32_t last = *a.tiles - 1u;
    const uint32_t at = blockIdx.x;
    if (at >= a.tile_first[last] + a.tile_count[last]) return;
    const uint32_t slot = static_cast<uint32_t>(a.slots[at]);
    const uint32_t k = threadIdx.x * 4u;
    float v[4] = {};
    if (ids[slot] >= 0 && k < inter) {
        const uint32_t* sign = rotate && signs != nullptr ? signs + descs[ids[slot]].dn_isigns_off : nullptr;
        const uint2 raw = *reinterpret_cast<const uint2*>(act + static_cast<size_t>(at) * inter + k);
        const uint32_t bits[4] = {raw.x << 16, raw.x & 0xFFFF0000u, raw.y << 16, raw.y & 0xFFFF0000u};
#pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            v[i] = __uint_as_float(bits[i]);
            if (rocm_quant::read_sign_bit(sign, k + i)) v[i] = -v[i];
        }
    }
    uint32_t top = 0u;
#pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) top = max(top, __float_as_uint(v[i]) & 0x7FFFFFFFu);
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) top = max(top, __shfl_xor(top, d, 32));
    if ((threadIdx.x & 31u) == 0u) s_max[threadIdx.x >> 5u] = top;
    __syncthreads();
    for (uint32_t w = 0u; w < blockDim.x >> 5u; ++w) top = max(top, s_max[w]);
    const int up = gain_exponent(top >> 23u);
    if (threadIdx.x == 0u) scale[at] = power_of_two(-up);
    float norm = power_of_two(up);
    if (rotate) {
        rocm_quant::fwht_wave32_4x(v[0], v[1], v[2], v[3]);
        norm *= rocm_quant::kInvSqrt128;
    }
    if (k >= inter) return;
    struct Four {
        _Float16 v[4];
    } out;
#pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) out.v[packed_channel(i)] = static_cast<_Float16>(v[i] * norm);
    *reinterpret_cast<uint2*>(y + static_cast<size_t>(at) * ldy + k) = __builtin_bit_cast(uint2, out);
}

__global__ __launch_bounds__(32) void quant_moe_group_small_kernel(
    const int32_t* __restrict__ ids, int32_t* __restrict__ sorted_slots, int32_t* __restrict__ tile_e, uint32_t* __restrict__ tile_off,
    uint32_t* __restrict__ tile_cnt, uint32_t* __restrict__ n_work_tiles, uint32_t slots) {
    if (threadIdx.x != 0u) return;
    uint32_t tiles = 0u;
    uint32_t out_pos = 0u;
    bool done[32] = {};
    for (uint32_t i = 0u; i < slots; ++i) {
        if (done[i]) continue;
        const int32_t e = ids[i];
        if (e < 0) continue;
        const uint32_t start = out_pos;
        for (uint32_t j = i; j < slots; ++j) {
            if (!done[j] && ids[j] == e) {
                done[j] = true;
                sorted_slots[out_pos++] = static_cast<int32_t>(j);
            }
        }
        tile_e[tiles] = e;
        tile_off[tiles] = start;
        tile_cnt[tiles] = out_pos - start;
        ++tiles;
    }
    *n_work_tiles = tiles;
}

__global__ __launch_bounds__(256) void expert_sum_rotate_fp16_kernel(
    const Bf16* y, const int32_t* ids, const float* weights, const uint32_t* signs, _Float16* out_rot, float* out_scale,
    uint32_t K_top, uint32_t D, uint32_t ldy, bool rotate) {
    __shared__ uint32_t s_max[8];
    const uint32_t t = blockIdx.x;
    uint32_t top = 0u;
    for (uint32_t i = threadIdx.x; i < D / 4u; i += 256u) {
        const uint32_t d = i * 4u;
        float sum[4] = {};
        for (uint32_t slot = t * K_top; slot < (t + 1u) * K_top; ++slot) {
            if (ids[slot] < 0) continue;
            const uint2 v = *reinterpret_cast<const uint2*>(y + static_cast<size_t>(slot) * D + d);
            const float w = weights[slot];
            sum[0] = fmaf(w, __uint_as_float(v.x << 16), sum[0]);
            sum[1] = fmaf(w, __uint_as_float(v.x & 0xFFFF0000u), sum[1]);
            sum[2] = fmaf(w, __uint_as_float(v.y << 16), sum[2]);
            sum[3] = fmaf(w, __uint_as_float(v.y & 0xFFFF0000u), sum[3]);
        }
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) top = max(top, bf16_bits(sum[j]) & 0x7FFFu);
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) top = max(top, __shfl_xor(top, d, 32));
    if ((threadIdx.x & 31u) == 0u) s_max[threadIdx.x >> 5u] = top;
    __syncthreads();
#pragma unroll
    for (uint32_t w = 0u; w < 8u; ++w) top = max(top, s_max[w]);
    const int up = gain_exponent(top >> 7u);
    const float gain = power_of_two(up);
    if (threadIdx.x == 0u) out_scale[t] = power_of_two(-up);
    const float norm = rotate ? gain * rocm_quant::kInvSqrt128 : gain;
    uint2* dst = reinterpret_cast<uint2*>(out_rot + static_cast<size_t>(t) * ldy);
    for (uint32_t base = 0u; base < D; base += kRotateChannels) {
        const uint32_t d = base + threadIdx.x * 4u;
        if (d >= D) break;
        float sum[4] = {};
        for (uint32_t slot = t * K_top; slot < (t + 1u) * K_top; ++slot) {
            if (ids[slot] < 0) continue;
            const uint2 v = *reinterpret_cast<const uint2*>(y + static_cast<size_t>(slot) * D + d);
            const float w = weights[slot];
            sum[0] = fmaf(w, __uint_as_float(v.x << 16), sum[0]);
            sum[1] = fmaf(w, __uint_as_float(v.x & 0xFFFF0000u), sum[1]);
            sum[2] = fmaf(w, __uint_as_float(v.y << 16), sum[2]);
            sum[3] = fmaf(w, __uint_as_float(v.y & 0xFFFF0000u), sum[3]);
        }
        float v[4];
#pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            v[i] = bf16_value(bf16_bits(sum[i]));
            if (signs != nullptr && rocm_quant::read_sign_bit(signs, d + i)) v[i] = -v[i];
        }
        if (rotate) rocm_quant::fwht_wave32_4x(v[0], v[1], v[2], v[3]);
        struct Four {
            _Float16 v[4];
        } out;
#pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) out.v[packed_channel(i)] = static_cast<_Float16>(v[i] * norm);
        dst[d / 4u] = __builtin_bit_cast(uint2, out);
    }
}

__global__ __launch_bounds__(32) void expert_sum_kernel(
    const Bf16* y, const int32_t* ids, const float* weights, Bf16* out, uint32_t K_top, uint32_t D) {
    const uint32_t t = blockIdx.y;
    const uint32_t d = (blockIdx.x * 32u + threadIdx.x) * 4u;
    if (d >= D) return;
    float sum[4] = {};
    for (uint32_t slot = t * K_top; slot < (t + 1u) * K_top; ++slot) {
        if (ids[slot] < 0) continue;
        const uint2 v = *reinterpret_cast<const uint2*>(y + static_cast<size_t>(slot) * D + d);
        const float w = weights[slot];
        sum[0] = fmaf(w, __uint_as_float(v.x << 16), sum[0]);
        sum[1] = fmaf(w, __uint_as_float(v.x & 0xFFFF0000u), sum[1]);
        sum[2] = fmaf(w, __uint_as_float(v.y << 16), sum[2]);
        sum[3] = fmaf(w, __uint_as_float(v.y & 0xFFFF0000u), sum[3]);
    }
    *reinterpret_cast<uint2*>(out + static_cast<size_t>(t) * D + d) =
        make_uint2(bf16_bits(sum[0]) | (bf16_bits(sum[1]) << 16), bf16_bits(sum[2]) | (bf16_bits(sum[3]) << 16));
}

template <typename Decoder, bool kDown, uint32_t kBlocks, uint32_t kColumns>
__device__ __forceinline__ void expert_rows(
    const ExpertArgs& a, const _Float16* x, const uint32_t* streams, float centre, const uint32_t (&row_at)[kBlocks], uint32_t blocks,
    F32x8 (&acc)[kBlocks][kColumns]) {
    constexpr uint32_t kOut = kDown ? kColumns : kColumns / 2u;
    const uint32_t tiles_n = a.N >> 4u;
    const uint32_t tiles_k = a.K >> 4u;
    TileReader<Decoder, kColumns> weights(
        streams + static_cast<size_t>(blockIdx.x * kOut) * Decoder::kTileWords,
        static_cast<size_t>(kDown ? tiles_n : 2u * tiles_n) * Decoder::kTileWords, tiles_k, centre,
        kDown ? 0u : static_cast<size_t>(tiles_n - kOut) * Decoder::kTileWords);
    for (uint32_t tk = 0u; tk < tiles_k; ++tk, x += 16) {
        Fp16x16 xs[kBlocks];
#pragma unroll
        for (uint32_t b = 0u; b < kBlocks; ++b) xs[b] = load_row16<Fp16x16>(x, row_at[b]);
        Fp16x16 w[kColumns];
        weights.next(w);
#pragma unroll
        for (uint32_t b = 0u; b < kBlocks; ++b) {
            if (b >= blocks) break;
#pragma unroll
            for (uint32_t j = 0u; j < kColumns; ++j) acc[b][j] = wmma16(xs[b], w[j], acc[b][j]);
        }
    }
}

__device__ __forceinline__ float clamped_swiglu(float gate, float up, float limit) {
    if (limit > 0.0f) {
        gate = fminf(gate, limit);
        up = fminf(fmaxf(up, -limit), limit);
    }
    return (gate / (1.0f + expf(-gate))) * up;
}

template <bool kDown, uint32_t kBlocks, uint32_t kColumns>
__global__ __launch_bounds__(32) void fitq2_expert_kernel(const ExpertArgs a) {
    constexpr uint32_t kOut = kDown ? kColumns : kColumns / 2u;
    const uint32_t wt = blockIdx.y;
    if (wt >= *a.tiles) return;
    const uint32_t row = threadIdx.x & 15u;
    const uint32_t half = threadIdx.x >> 4u;
    const uint32_t count = a.tile_count[wt];
    const uint32_t first = a.tile_first[wt];
    const int32_t* slots = a.slots + first;
    const ink::Qwen4FitqExpertDesc& d = a.descs[a.tile_expert[wt]];
    const uint32_t code = kDown ? d.dn_code_id : d.gu_code_id;
    const float centre = kDown ? d.dn_centre : d.gu_centre;
    const uint32_t* streams = a.streams + (kDown ? d.dn_streams_off : d.gu_streams_off);
    const _Float16* x = a.x + (kDown ? static_cast<size_t>(first) * a.ldx : 0u);
    uint32_t row_at[kBlocks];
#pragma unroll
    for (uint32_t b = 0u; b < kBlocks; ++b) {
        const uint32_t m = min(16u * b + row, count - 1u);
        row_at[b] = (kDown ? m : static_cast<uint32_t>(slots[m]) / a.slots_per_x) * a.ldx * 2u;
    }
    const uint32_t blocks = (count + 15u) >> 4u;
    F32x8 acc[kBlocks][kColumns] = {};
    switch (code) {
        case 10325u: expert_rows<rocm_quant::Fitq2Fq2p5Decoder, kDown>(a, x, streams, centre, row_at, blocks, acc); break;
        case 2030u: expert_rows<rocm_quant::Fitq2Fq3Decoder, kDown>(a, x, streams, centre, row_at, blocks, acc); break;
        case 10235u: expert_rows<rocm_quant::Fitq2Fq3p5Decoder, kDown>(a, x, streams, centre, row_at, blocks, acc); break;
        default: return;
    }
    const uint32_t n = blockIdx.x * kOut * 16u + row;
    const uint16_t* srow = a.srow + (kDown ? d.dn_srow_off : d.gu_srow_off) + n;
    float scale[kColumns];
#pragma unroll
    for (uint32_t j = 0u; j < kColumns; ++j) {
        const uint32_t at = j < kOut ? 16u * j : a.N + 16u * (j - kOut);
        scale[j] = (kDown ? d.dn_unit : d.gu_unit) * __half2float(*reinterpret_cast<const __half*>(srow + at));
    }
#pragma unroll
    for (uint32_t b = 0u; b < kBlocks; ++b) {
        if (b >= blocks) break;
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            const uint32_t m = 16u * b + 2u * e + half;
            if (m >= count) break;
            const uint32_t slot = static_cast<uint32_t>(slots[m]);
            const float gain = a.x_scale[kDown ? first + m : slot / a.slots_per_x];
            Bf16* y = a.y + static_cast<size_t>(kDown ? slot : first + m) * a.N + n;
#pragma unroll
            for (uint32_t j = 0u; j < kOut; ++j) {
                float v = acc[b][j][e] * (scale[j] * gain);
                if constexpr (!kDown) v = clamped_swiglu(v, acc[b][j + kOut][e] * (scale[j + kOut] * gain), a.limit);
                store_bf16(y + 16u * j, v);
            }
        }
    }
}

uint32_t expert_tile_rows(uint32_t T) { return T > 256u ? 64u : (T > 32u ? 32u : 16u); }

template <bool kDown, uint32_t kBlocks, uint32_t kColumns>
void launch_expert_tiles(const ExpertArgs& a, uint32_t max_tiles, hipStream_t stream) {
    constexpr uint32_t kOut = 16u * (kDown ? kColumns : kColumns / 2u);
    hipLaunchKernelGGL((fitq2_expert_kernel<kDown, kBlocks, kColumns>), dim3(a.N / kOut, max_tiles), 32, 0, stream, a);
}

template <bool kDown>
void launch_expert_rows(const ExpertArgs& a, uint32_t max_tiles, uint32_t tile_rows, hipStream_t stream) {
    if ((a.N & 127u) != 0u) {
        launch_expert_tiles<kDown, 4u, 2u - (kDown ? 1u : 0u)>(a, max_tiles, stream);
    } else if (tile_rows == 64u) {
        launch_expert_tiles<kDown, 4u, 4u>(a, max_tiles, stream);
    } else if (tile_rows == 32u) {
        launch_expert_tiles<kDown, 2u, 8u>(a, max_tiles, stream);
    } else if constexpr (kDown) {
        if (max_tiles >= 32u) {
            launch_expert_tiles<true, 1u, 4u>(a, max_tiles, stream);
        } else {
            launch_expert_tiles<true, 1u, 2u>(a, max_tiles, stream);
        }
    } else {
        if (max_tiles >= 32u && (a.N % 48u) == 0u) {
            launch_expert_tiles<false, 1u, 6u>(a, max_tiles, stream);
        } else {
            launch_expert_tiles<false, 1u, 4u>(a, max_tiles, stream);
        }
    }
}

}

__global__ __launch_bounds__(256) void swiglu_rotate_rows_fp16_kernel(
    const Bf16* gate, const Bf16* up, const uint32_t* signs, _Float16* y, float* scale, uint32_t K, uint32_t ldy, bool rotate) {
    __shared__ uint32_t s_max[8];
    const uint32_t m = blockIdx.x;
    const uint2* gw = reinterpret_cast<const uint2*>(gate + static_cast<size_t>(m) * K);
    const uint2* uw = reinterpret_cast<const uint2*>(up + static_cast<size_t>(m) * K);
    uint32_t top = 0u;
    for (uint32_t i = threadIdx.x; i < K / 4u; i += 256u) {
        const uint2 gv = gw[i];
        const uint2 uv = uw[i];
        const float g[4] = {__uint_as_float(gv.x << 16), __uint_as_float(gv.x & 0xFFFF0000u), __uint_as_float(gv.y << 16),
                            __uint_as_float(gv.y & 0xFFFF0000u)};
        const float u[4] = {__uint_as_float(uv.x << 16), __uint_as_float(uv.x & 0xFFFF0000u), __uint_as_float(uv.y << 16),
                            __uint_as_float(uv.y & 0xFFFF0000u)};
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            const uint32_t b = bf16_bits(g[j] / (1.0f + expf(-g[j])) * u[j]);
            top = max(top, b & 0x7FFFu);
        }
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) top = max(top, __shfl_xor(top, d, 32));
    if ((threadIdx.x & 31u) == 0u) s_max[threadIdx.x >> 5u] = top;
    __syncthreads();
#pragma unroll
    for (uint32_t w = 0u; w < 8u; ++w) top = max(top, s_max[w]);
    const int e_up = gain_exponent(top >> 7u);
    const float gain = power_of_two(e_up);
    if (threadIdx.x == 0u) scale[m] = power_of_two(-e_up);
    const float norm = rotate ? gain * rocm_quant::kInvSqrt128 : gain;
    uint2* dst = reinterpret_cast<uint2*>(y + static_cast<size_t>(m) * ldy);
    for (uint32_t base = 0u; base < K; base += kRotateChannels) {
        const uint32_t k = base + threadIdx.x * 4u;
        if (k >= K) break;
        const uint2 gv = gw[k / 4u];
        const uint2 uv = uw[k / 4u];
        const float g[4] = {__uint_as_float(gv.x << 16), __uint_as_float(gv.x & 0xFFFF0000u), __uint_as_float(gv.y << 16),
                            __uint_as_float(gv.y & 0xFFFF0000u)};
        const float u[4] = {__uint_as_float(uv.x << 16), __uint_as_float(uv.x & 0xFFFF0000u), __uint_as_float(uv.y << 16),
                            __uint_as_float(uv.y & 0xFFFF0000u)};
        float v[4];
#pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            v[i] = bf16_value(bf16_bits(g[i] / (1.0f + expf(-g[i])) * u[i]));
            if (signs != nullptr && rocm_quant::read_sign_bit(signs, k + i)) v[i] = -v[i];
        }
        if (rotate) rocm_quant::fwht_wave32_4x(v[0], v[1], v[2], v[3]);
        struct Four {
            _Float16 v[4];
        } out;
#pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) out.v[packed_channel(i)] = static_cast<_Float16>(v[i] * norm);
        dst[k / 4u] = __builtin_bit_cast(uint2, out);
    }
}

void launch_hy4_fitq2_linear(
    const Bf16* x, const uint32_t* streams, const uint16_t* srow_f16, const uint32_t* isigns, float* x_rot, Bf16* y_bf16,
    float* y_f32, uint32_t T, uint32_t N, uint32_t K, uint32_t code_id, float unit, float centre, uint32_t rot_in,
    bool reuse_rot, hipStream_t stream, uint32_t ldx, uint32_t ldy, bool add_to_y) {
    if (T == 0u) return;
    if ((N & 15u) != 0u || (K & 15u) != 0u) throw std::invalid_argument("Hy4Flash ROCm: FITQ2 matrices are tiled by 16");
    if (rot_in != 128u && rot_in > 1u) throw std::invalid_argument("Hy4Flash ROCm: FITQ2 rows rotate in blocks of 128");
    const PackedRows packed = packed_rows(x_rot, T, K);
    if (!reuse_rot) launch_fp16_rows(x, ldx > 0u ? ldx : K, isigns, packed, T, K, rot_in == 128u, stream);
    RowsArgs a;
    a.x = packed.rows;
    a.x_scale = packed.scale;
    a.ldx = packed.ld;
    a.ldy = ldy > 0u ? ldy : N;
    a.streams = streams;
    a.srow = srow_f16;
    a.y_bf16 = y_bf16;
    a.y_f32 = y_f32;
    a.M = T;
    a.N = N;
    a.K = K;
    a.unit = unit;
    a.centre = centre;
    a.add_to_y = add_to_y;
    dispatch_rows(code_id, a, stream);
}

void launch_hy4_fitq2_swiglu_down(
    const Bf16* gate, const Bf16* up, const uint32_t* streams, const uint16_t* srow_f16, const uint32_t* isigns, float* x_rot,
    Bf16* y_bf16, uint32_t T, uint32_t N, uint32_t K, uint32_t code_id, float unit, float centre, uint32_t rot_in,
    hipStream_t stream, bool add_to_y) {
    if (T == 0u) return;
    if ((N & 15u) != 0u || (K & 15u) != 0u) throw std::invalid_argument("Hy4Flash ROCm: FITQ2 matrices are tiled by 16");
    if (rot_in != 128u && rot_in > 1u) throw std::invalid_argument("Hy4Flash ROCm: FITQ2 rows rotate in blocks of 128");
    const PackedRows packed = packed_rows(x_rot, T, K);
    hipLaunchKernelGGL(
        swiglu_rotate_rows_fp16_kernel, dim3(T), 256, 0, stream, gate, up, isigns, packed.rows, packed.scale, K, packed.ld,
        rot_in == 128u);
    RowsArgs a;
    a.x = packed.rows;
    a.x_scale = packed.scale;
    a.ldx = packed.ld;
    a.ldy = N;
    a.streams = streams;
    a.srow = srow_f16;
    a.y_bf16 = y_bf16;
    a.M = T;
    a.N = N;
    a.K = K;
    a.unit = unit;
    a.centre = centre;
    a.add_to_y = add_to_y;
    dispatch_rows(code_id, a, stream);
}

bool hy4_fitq2_expert_code(uint32_t code_id) { return code_id == 10325u || code_id == 2030u || code_id == 10235u; }

void launch_hy4_fitq2_latent_moe_bf16(
    const Bf16* x, const int32_t* ids, const float* weights, const ink::Qwen4FitqExpertDesc* descs, const uint32_t* gu_streams,
    const uint16_t* gu_srow_f16, const uint32_t* gu_isigns, const uint32_t* dn_streams, const uint16_t* dn_srow_f16,
    const uint32_t* dn_isigns, float* x_rot, Bf16* act, float* act_rot, Bf16* routed, Bf16* out, uint32_t T,
    uint32_t K_top, uint32_t D, uint32_t inter, uint32_t gu_rot_in, uint32_t dn_rot_in, float swiglu_limit, hipStream_t stream,
    Hy4StageHook stage, const uint32_t* out_isigns, float* out_rot, uint32_t out_rot_in) {
    const uint32_t slots = T * K_top;
    if (slots == 0u) return;
    auto& groups = rocm_quant::Fitq2MoeGroupScratch::instance();
    std::lock_guard<std::mutex> lock(groups.mu);
    auto* g = groups.ensure(stream, slots);
    if (g == nullptr) throw std::runtime_error("Hy4Flash ROCm: out of memory for the expert groups");
    const uint32_t rows = expert_tile_rows(T);
    const uint32_t max_tiles = std::min(slots, slots / rows + 512u);
    if ((gu_rot_in != 128u && gu_rot_in > 1u) || (dn_rot_in != 128u && dn_rot_in > 1u) || (inter & 15u) != 0u ||
        (D & 15u) != 0u || inter > kExpertChannels) {
        throw std::invalid_argument("Hy4Flash ROCm: unsupported expert shape");
    }
    const PackedRows x_rows = packed_rows(x_rot, T, D);
    const PackedRows act_rows = packed_rows(act_rot, slots, inter);
    launch_fp16_rows(x, D, gu_isigns, x_rows, T, D, gu_rot_in == 128u, stream);
    if (slots <= 32u && rows >= slots) {
        hipLaunchKernelGGL(
            quant_moe_group_small_kernel, dim3(1u), dim3(32u), 0, stream, ids, g->sorted_slots, g->tile_e, g->tile_off, g->tile_cnt,
            g->n_work_tiles, slots);
    } else {
        hipLaunchKernelGGL(
            rocm_quant::quant_moe_group_slots_kernel, dim3(1u), dim3(256u), 0, stream, ids, g->sorted_slots, g->tile_e, g->tile_off,
            g->tile_cnt, g->n_work_tiles, slots, rows);
    }
    stage("moe_group");
    ExpertArgs a;
    a.x = x_rows.rows;
    a.x_scale = x_rows.scale;
    a.ldx = x_rows.ld;
    a.slots = g->sorted_slots;
    a.tile_expert = g->tile_e;
    a.tile_first = g->tile_off;
    a.tile_count = g->tile_cnt;
    a.tiles = g->n_work_tiles;
    a.descs = descs;
    a.streams = gu_streams;
    a.srow = gu_srow_f16;
    a.y = act;
    a.slots_per_x = K_top;
    a.N = inter;
    a.K = D;
    a.limit = swiglu_limit;
    launch_expert_rows<false>(a, max_tiles, rows, stream);
    stage("moe_gate_up");
    hipLaunchKernelGGL(
        expert_rotate_kernel, dim3(slots), ((inter + 127u) >> 7u) * 32u, 0, stream, a, act, ids, descs, dn_isigns, act_rows.rows,
        act_rows.scale, inter, act_rows.ld, dn_rot_in == 128u);
    stage("moe_act");
    a.x = act_rows.rows;
    a.x_scale = act_rows.scale;
    a.ldx = act_rows.ld;
    a.streams = dn_streams;
    a.srow = dn_srow_f16;
    a.y = routed;
    a.N = D;
    a.K = inter;
    launch_expert_rows<true>(a, max_tiles, rows, stream);
    stage("moe_down");
    if (out_rot != nullptr && T <= 32u) {
        const PackedRows out_rows = packed_rows(out_rot, T, D);
        hipLaunchKernelGGL(
            expert_sum_rotate_fp16_kernel, dim3(T), 256, 0, stream, routed, ids, weights, out_isigns, out_rows.rows, out_rows.scale,
            K_top, D, out_rows.ld, out_rot_in == 128u);
    } else {
        hipLaunchKernelGGL(expert_sum_kernel, dim3((D + 127u) >> 7u, T), 32, 0, stream, routed, ids, weights, out, K_top, D);
    }
    stage("moe_sum");
}

}
}
