#include "models/hy4_flash/rocm/kernels.hpp"
#include "rocm/kernel_primitives.hiph"
#include "models/hy4_flash/rocm/wmma.hpp"
#include "rocm/kernels_fitq.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <mutex>
#include <stdexcept>
#include <utility>

namespace ink {
namespace hy4_rocm {

namespace {

using Bf16 = __hip_bfloat16;

constexpr uint32_t blocks_of(uint32_t n, uint32_t size) { return (n + size - 1u) / size; }

/** FP32 inverse frequencies and the position axis of every rotary channel pair. */
struct RopeTable {
    float inv[32];
    uint8_t axis[32];
    uint32_t pairs;
};

RopeTable make_rope(int dim, float theta, const int (&sections)[3]) {
    if (dim <= 0 || dim > 64 || (dim & 1) != 0) throw std::invalid_argument("Hy4Flash ROCm: rotary width must be even and at most 64");
    RopeTable r{};
    r.pairs = static_cast<uint32_t>(dim / 2);
    for (int i = 0; i < dim / 2; ++i) {
        r.inv[i] = 1.0f / std::pow(theta, static_cast<float>(2 * i) / static_cast<float>(dim));
        const int axis = i % 3;
        r.axis[i] = static_cast<uint8_t>(axis != 0 && i < 3 * sections[axis] ? axis : 0);
    }
    return r;
}

/** Rotates the channel pair `i` of `(a, b)` at text position `pos` or, when `thw` is given, at its axis position. */
__device__ __forceinline__ void rope_pair(const RopeTable& r, uint32_t i, int32_t pos, const int32_t* thw, float& a, float& b) {
    const float ang = static_cast<float>(thw != nullptr ? thw[r.axis[i]] : pos) * r.inv[i];
    float s = 0.0f;
    float c = 0.0f;
    sincosf(ang, &s, &c);
    const float x = a;
    a = x * c - b * s;
    b = b * c + x * s;
}

/** Sums `v` over a work group of whole waves; `s` holds one float per wave. */
__device__ __forceinline__ float group_sum(float v, float* s) {
    const uint32_t waves = blockDim.x >> 5u;
    const float w = wave_sum(v);
    if ((threadIdx.x & 31u) == 0u) s[threadIdx.x >> 5u] = w;
    __syncthreads();
    float total = 0.0f;
    for (uint32_t i = 0u; i < waves; ++i) total += s[i];
    __syncthreads();
    return total;
}

__device__ __forceinline__ float group_max(float v, float* s) {
    const uint32_t waves = blockDim.x >> 5u;
    const float w = wave_max(v);
    if ((threadIdx.x & 31u) == 0u) s[threadIdx.x >> 5u] = w;
    __syncthreads();
    float peak = s[0];
    for (uint32_t i = 1u; i < waves; ++i) peak = fmaxf(peak, s[i]);
    __syncthreads();
    return peak;
}

__device__ __forceinline__ float sigmoid(float x) { return wg_sigmoid(x); }

/**
 * Batched product `y[b, m, n] = scale * sum_k x[b, m, k] * w[b, n, k] + bias[n] + add[b, m, n]`, times
 * `sigmoid(gate[b, m, n])`. `add` and `gate` share the layout of `y`.
 */
struct GemmArgs {
    const void* x = nullptr;
    const void* w = nullptr;
    const Bf16* bias = nullptr;
    const Bf16* gate = nullptr;
    const float* add = nullptr;
    Bf16* y_bf16 = nullptr;
    float* y_f32 = nullptr;
    size_t batch_x = 0, batch_w = 0, batch_y = 0;
    uint32_t batch = 1, M = 0, N = 0, K = 0;
    uint32_t ldx = 0, ldw = 0, ldy = 0;
    float scale = 1.0f;
};

/** Finishes element `[m, n]` of the product of batch `blockIdx.z` and stores it. */
__device__ __forceinline__ void store_product(const GemmArgs& a, uint32_t m, uint32_t n, float v) {
    const size_t at = a.batch_y * blockIdx.z + static_cast<size_t>(m) * a.ldy + n;
    v = v * a.scale + (a.bias != nullptr ? bf16_at(a.bias + n) : 0.0f);
    if (a.gate != nullptr) v *= sigmoid(bf16_at(a.gate + at));
    if (a.add != nullptr) v += a.add[at];
    if (a.y_bf16 != nullptr) {
        store_bf16(a.y_bf16 + at, v);
    } else {
        a.y_f32[at] = v;
    }
}

template <typename XT, typename WT, uint32_t kRows, uint32_t kColumns>
__global__ __launch_bounds__(32) void gemm_kernel(const GemmArgs a, uint32_t split_steps = 0u) {
    constexpr bool kSplitX = std::is_same_v<XT, float>;
    constexpr bool kSplitW = std::is_same_v<WT, float>;
    const uint32_t lane = threadIdx.x;
    const uint32_t row = lane & 15u;
    const uint32_t half = lane >> 4u;
    const XT* x = static_cast<const XT*>(a.x) + a.batch_x * blockIdx.z;
    const WT* w = static_cast<const WT*>(a.w) + a.batch_w * blockIdx.z;
    const uint32_t m0 = blockIdx.y * 16u * kRows;
    const uint32_t n0 = blockIdx.x * 16u * kColumns;
    F32x8 sum[kRows][kColumns] = {};
    F32x8 acc[kRows][kColumns] = {};
    for (uint32_t k = 0u, step = 0u; k < a.K; k += 16u, ++step) {
        if (split_steps > 0u && step > 0u && step % split_steps == 0u) {
#pragma unroll
            for (uint32_t i = 0u; i < kRows; ++i) {
#pragma unroll
                for (uint32_t j = 0u; j < kColumns; ++j) {
                    sum[i][j] += acc[i][j];
                    acc[i][j] = F32x8{};
                }
            }
        }
        const uint32_t left = min(a.K - k, 16u);
        Split16 xs[kRows];
#pragma unroll
        for (uint32_t i = 0u; i < kRows; ++i) {
            const uint32_t m = m0 + 16u * i + row;
            xs[i] = load_split16(x + static_cast<size_t>(m) * a.ldx + k, m < a.M ? left : 0u);
        }
#pragma unroll
        for (uint32_t j = 0u; j < kColumns; ++j) {
            const uint32_t n = n0 + 16u * j + row;
            const Split16 ws = load_split16(w + static_cast<size_t>(n) * a.ldw + k, n < a.N ? left : 0u);
#pragma unroll
            for (uint32_t i = 0u; i < kRows; ++i) {
                acc[i][j] = wmma16(xs[i].hi, ws.hi, acc[i][j]);
                if constexpr (kSplitX) acc[i][j] = wmma16(xs[i].lo, ws.hi, acc[i][j]);
                if constexpr (kSplitW) acc[i][j] = wmma16(xs[i].hi, ws.lo, acc[i][j]);
            }
        }
    }
#pragma unroll
    for (uint32_t j = 0u; j < kColumns; ++j) {
        const uint32_t n = n0 + 16u * j + row;
        if (n >= a.N) continue;
#pragma unroll
        for (uint32_t i = 0u; i < kRows; ++i) {
            sum[i][j] += acc[i][j];
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                const uint32_t m = m0 + 16u * i + 2u * e + half;
                if (m >= a.M) continue;
                store_product(a, m, n, sum[i][j][e]);
            }
        }
    }
}

template <uint32_t kWaves, uint32_t kBlocks, uint32_t kColumns, bool kTransposed>
__global__ __launch_bounds__(kWaves * 32) void gemm_shared_kernel(const GemmArgs a, uint32_t split_steps = 0u) {
    __shared__ uint4 s_w[2][kWaves][kColumns][16][2];
    const uint32_t row = threadIdx.x & 15u;
    const uint32_t half = (threadIdx.x >> 4u) & 1u;
    const uint32_t n0 = blockIdx.x * 16u * kColumns;
    const uint32_t group_m0 = blockIdx.y * kWaves * 16u * kBlocks;
    const uint32_t m0 = group_m0 + (threadIdx.x >> 5u) * 16u * kBlocks;
    const Bf16* w = static_cast<const Bf16*>(a.w) + a.batch_w * blockIdx.z + static_cast<size_t>(n0) * (kTransposed ? 1u : a.ldw);
    const Bf16* x = static_cast<const Bf16*>(a.x) + a.batch_x * blockIdx.z + static_cast<size_t>(group_m0) * a.ldx;
    uint32_t row_at[kBlocks];
#pragma unroll
    for (uint32_t i = 0u; i < kBlocks; ++i) {
        row_at[i] = (min(m0 + 16u * i + row, a.M - 1u) - group_m0) * static_cast<uint32_t>(a.ldx) * 2u;
    }
    F32x8 sum[kBlocks][kColumns] = {};
    F32x8 acc[kBlocks][kColumns] = {};
    shared_weights_product<kTransposed>(s_w, w, a.ldw, a.N - n0, a.K / 16u, x, row_at, acc, m0 < a.M, [&](uint32_t step) {
        if (split_steps > 0u && step > 0u && step % split_steps == 0u) {
#pragma unroll
            for (uint32_t i = 0u; i < kBlocks; ++i) {
#pragma unroll
                for (uint32_t j = 0u; j < kColumns; ++j) {
                    sum[i][j] += acc[i][j];
                    acc[i][j] = F32x8{};
                }
            }
        }
    });
    if (m0 >= a.M) return;
#pragma unroll
    for (uint32_t i = 0u; i < kBlocks; ++i) {
#pragma unroll
        for (uint32_t j = 0u; j < kColumns; ++j) sum[i][j] += acc[i][j];
    }
#pragma unroll
    for (uint32_t i = 0u; i < kBlocks; ++i) {
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            const uint32_t m = m0 + 16u * i + 2u * e + half;
            if (m >= a.M) break;
#pragma unroll
            for (uint32_t j = 0u; j < kColumns; ++j) store_product(a, m, n0 + 16u * j + row, sum[i][j][e]);
        }
    }
}

template <uint32_t kWaves, uint32_t kBlocks, uint32_t kColumns, bool kTransposed>
void launch_shared_gemm(const GemmArgs& a, hipStream_t stream, uint32_t split_steps = 0u) {
    hipLaunchKernelGGL(
        (gemm_shared_kernel<kWaves, kBlocks, kColumns, kTransposed>),
        dim3(a.N / (16u * kColumns), blocks_of(a.M, kWaves * kBlocks * 16u), a.batch), kWaves * 32u, 0, stream, a, split_steps);
}

template <uint32_t kParts, uint32_t kBlocks = 1u>
__global__ __launch_bounds__(kParts * 32) void bf16_gemv_coalesced_kernel(const GemmArgs a) {
    __shared__ uint4 s_w[kParts][16][8];
    __shared__ float s_part[kParts > 1u ? kParts : 1u][16u * kBlocks][16];
    const uint32_t wave = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = lane & 15u;
    const uint32_t half = lane >> 4u;
    const uint32_t n0 = blockIdx.x * 16u;
    const Bf16* xb = static_cast<const Bf16*>(a.x) + a.batch_x * blockIdx.z;
    const Bf16* wb = static_cast<const Bf16*>(a.w) + a.batch_w * blockIdx.z;
    uint32_t x_off[kBlocks];
#pragma unroll
    for (uint32_t b = 0u; b < kBlocks; ++b) x_off[b] = min(16u * b + row, a.M - 1u) * a.ldx * 2u;
    const uint32_t ld_r = lane >> 3u;
    const uint32_t ld_c = lane & 7u;
    const uint32_t blocks_k = a.K >> 6u;
    const uint32_t range = (blocks_k + kParts - 1u) / kParts;
    const uint32_t b0 = min(wave * range, blocks_k);
    const uint32_t b1 = min(b0 + range, blocks_k);
    F32x8 acc[kBlocks] = {};
    for (uint32_t bk = b0; bk < b1; ++bk) {
        const uint32_t k0 = bk << 6u;
#pragma unroll
        for (uint32_t g = 0u; g < 4u; ++g) {
            const uint32_t r = min(n0 + g * 4u + ld_r, a.N - 1u);
            s_w[wave][g * 4u + ld_r][ld_c] = *reinterpret_cast<const uint4*>(wb + static_cast<size_t>(r) * a.ldw + k0 + ld_c * 8u);
        }
        __builtin_amdgcn_wave_barrier();
#pragma unroll
        for (uint32_t s = 0u; s < 4u; ++s) {
            const uint4* q = &s_w[wave][row][s * 2u];
            const Bf16x16 wv = __builtin_bit_cast(Bf16x16, (RowWords{q[0], q[1]}));
#pragma unroll
            for (uint32_t b = 0u; b < kBlocks; ++b) {
                const Bf16x16 xv = load_row16<Bf16x16>(xb + k0 + s * 16u, x_off[b]);
                acc[b] = wmma16(xv, wv, acc[b]);
            }
        }
    }
    if constexpr (kParts > 1u) {
#pragma unroll
        for (uint32_t b = 0u; b < kBlocks; ++b) {
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) s_part[wave][16u * b + 2u * e + half][row] = acc[b][e];
        }
        __syncthreads();
        if (wave != 0u) return;
#pragma unroll
        for (uint32_t b = 0u; b < kBlocks; ++b) {
            acc[b] = F32x8{};
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
#pragma unroll
                for (uint32_t s = 0u; s < kParts; ++s) acc[b][e] += s_part[s][16u * b + 2u * e + half][row];
            }
        }
    }
    const uint32_t n = n0 + row;
    if (n >= a.N) return;
#pragma unroll
    for (uint32_t b = 0u; b < kBlocks; ++b) {
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            const uint32_t m = 16u * b + 2u * e + half;
            if (m >= a.M) continue;
            store_product(a, m, n, acc[b][e]);
        }
    }
}

template <typename XT, typename WT>
void launch_gemm(const GemmArgs& a, hipStream_t stream) {
    if (a.M == 0u || a.N == 0u || a.K == 0u) return;
    uint32_t split_steps = 0u;
    if constexpr (std::is_same_v<XT, Bf16> && std::is_same_v<WT, Bf16>) {
        const uint32_t n_blocks = blocks_of(a.N, 16u);
        const uint32_t total_blocks = n_blocks * a.batch;
        const bool coalesced_ok = (a.K & 63u) == 0u;
        const uint32_t blocks_k = a.K >> 6u;
        const uint32_t parts = (coalesced_ok && blocks_k >= 4u && total_blocks < 4096u) ? 4u : 1u;
        if (parts > 1u) split_steps = ((blocks_k + parts - 1u) / parts) * 4u;
        const bool shared = a.K % 16u == 0u && a.N % 64u == 0u;
        if (shared && a.M > 128u) return launch_shared_gemm<8u, 2u, 4u, false>(a, stream, split_steps);
        if (shared && a.M > 32u) return launch_shared_gemm<4u, 2u, 4u, false>(a, stream, split_steps);
        if (a.M <= 16u && coalesced_ok) {
            if (parts == 4u) {
                hipLaunchKernelGGL((bf16_gemv_coalesced_kernel<4u, 1u>), dim3(n_blocks, 1u, a.batch), 128, 0, stream, a);
            } else {
                hipLaunchKernelGGL((bf16_gemv_coalesced_kernel<1u, 1u>), dim3(n_blocks, 1u, a.batch), 32, 0, stream, a);
            }
            return;
        }
        if (a.M <= 32u && coalesced_ok) {
            if (parts == 4u) {
                hipLaunchKernelGGL((bf16_gemv_coalesced_kernel<4u, 2u>), dim3(n_blocks, 1u, a.batch), 128, 0, stream, a);
            } else {
                hipLaunchKernelGGL((bf16_gemv_coalesced_kernel<1u, 2u>), dim3(n_blocks, 1u, a.batch), 32, 0, stream, a);
            }
            return;
        }
    }
    if (a.M <= 16u) {
        hipLaunchKernelGGL((gemm_kernel<XT, WT, 1u, 1u>), dim3(blocks_of(a.N, 16u), 1u, a.batch), 32, 0, stream, a, split_steps);
    } else if (a.batch > 1u && a.N >= 128u) {
        hipLaunchKernelGGL(
            (gemm_kernel<XT, WT, 2u, 8u>), dim3(blocks_of(a.N, 128u), blocks_of(a.M, 32u), a.batch), 32, 0, stream, a, split_steps);
    } else {
        hipLaunchKernelGGL(
            (gemm_kernel<XT, WT, 2u, 2u>), dim3(blocks_of(a.N, 32u), blocks_of(a.M, 32u), a.batch), 32, 0, stream, a, split_steps);
    }
}

/** Builds the arguments of the unbatched `[M, K] x [N, K]^T` product. */
GemmArgs gemm_args(const void* x, const void* w, uint32_t M, uint32_t N, uint32_t K) {
    GemmArgs a;
    a.x = x;
    a.w = w;
    a.M = M;
    a.N = N;
    a.K = K;
    a.ldx = K;
    a.ldw = K;
    a.ldy = N;
    return a;
}

__global__ __launch_bounds__(256) void rmsnorm_kernel(
    const Bf16* __restrict__ x, const Bf16* __restrict__ w, Bf16* __restrict__ y, uint32_t H, size_t ldx, size_t ldy, float eps) {
    __shared__ float s[8];
    const Bf16* xr = x + ldx * blockIdx.x;
    Bf16* yr = y + ldy * blockIdx.x;
    float ss = 0.0f;
    for (uint32_t i = threadIdx.x; i < H; i += 256u) {
        const float v = bf16_at(xr + i);
        ss += v * v;
    }
    const float inv = rsqrtf(group_sum(ss, s) / static_cast<float>(H) + eps);
    for (uint32_t i = threadIdx.x; i < H; i += 256u) yr[i] = __float2bfloat16(bf16_at(xr + i) * inv * bf16_at(w + i));
}

void launch_rmsnorm(const Bf16* x, const Bf16* w, Bf16* y, uint32_t rows, uint32_t H, size_t ldx, size_t ldy, float eps, hipStream_t stream) {
    if (rows == 0u) return;
    hipLaunchKernelGGL(rmsnorm_kernel, dim3(rows), 256, 0, stream, x, w, y, H, ldx, ldy, eps);
}

/** Rows that one group of `ihc_mix_kernel` mixes, and the waves that share their channels. */
constexpr uint32_t kIhcRows = 16u;
constexpr uint32_t kIhcWaves = 8u;
constexpr uint32_t kIhcSubParts = 4u;
constexpr uint32_t kIhcParts = kIhcWaves * kIhcSubParts;

/** Rows per launch of `ihc_mix_kernel`, which reads each row twice; more rows leave the last-level cache in between. */
constexpr int kIhcLaunchRows = 512;

__device__ __forceinline__ Split16 load_split16_vec(const float* p) {
    Split16 r = {};
    const float4* q = reinterpret_cast<const float4*>(p);
#pragma unroll
    for (uint32_t g = 0u; g < 4u; ++g) {
        const float4 f = q[g];
        const float vals[4] = {f.x, f.y, f.z, f.w};
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            const uint32_t hi = bf16_bits(vals[j]);
            r.hi[4u * g + j] = static_cast<short>(hi);
            r.lo[4u * g + j] = static_cast<short>(bf16_bits(vals[j] - bf16_value(hi)));
        }
    }
    return r;
}

/**
 * Mixes the `hc` streams of up to 16 rows with `sigmoid(rmsnorm(x) . fn * scale + base) + eps`; `post` is null for the head. `H` is a
 * multiple of 16 and there are at most 16 mixes. Each wave sums its own range of channels, so a row gets the same bits in any batch.
 */
__global__ __launch_bounds__(kIhcWaves * 32) void ihc_mix_kernel(
    const Bf16* __restrict__ x, const float* __restrict__ fn, const float* __restrict__ scale, const float* __restrict__ base,
    Bf16* __restrict__ y, float* __restrict__ post, uint32_t rows, uint32_t hc, uint32_t H, uint32_t ldx, float magnitude, float hc_eps,
    float norm_eps) {
    __shared__ float s_dot[kIhcWaves][kIhcRows][16];
    __shared__ float s_square[kIhcWaves][kIhcRows][2];
    const uint32_t row = threadIdx.x & 15u;
    const uint32_t half = (threadIdx.x >> 4u) & 1u;
    const uint32_t wave = threadIdx.x >> 5u;
    const uint32_t flat = hc * H;
    const uint32_t mixes = post != nullptr ? 2u * hc : hc;
    const uint32_t first = blockIdx.x * kIhcRows;
    const uint32_t r = first + row;
    const uint32_t steps = flat / 16u;
    const uint32_t part_range = (steps + kIhcParts - 1u) / kIhcParts;
    const Bf16* xs = x + static_cast<size_t>(first) * ldx;
    const uint32_t row_at = (min(r, rows - 1u) - first) * ldx * 2u;
    F32x8 sum = {};
    float sq_sum = 0.0f;
    for (uint32_t sub = 0u; sub < kIhcSubParts; ++sub) {
        const uint32_t p = wave * kIhcSubParts + sub;
        F32x8 acc = {};
        float square = 0.0f;
        for (uint32_t step = p * part_range; step < min((p + 1u) * part_range, steps); ++step) {
            const Bf16x16 v = load_row16<Bf16x16>(xs + 16u * step, row_at);
            const Split16 f = row < mixes ? load_split16_vec(fn + static_cast<size_t>(row) * flat + 16u * step) : Split16{};
            acc = wmma16(v, f.hi, acc);
            acc = wmma16(v, f.lo, acc);
#pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                const float c = bf16_value(static_cast<uint16_t>(v[8u * half + i]));
                square = fmaf(c, c, square);
            }
        }
        sum += acc;
        sq_sum += square;
    }
#pragma unroll
    for (uint32_t e = 0u; e < 8u; ++e) s_dot[wave][2u * e + half][row] = sum[e];
    s_square[wave][row][half] = sq_sum;
    __syncthreads();
    if (r >= rows) return;
    float squares = 0.0f;
#pragma unroll
    for (uint32_t w = 0u; w < kIhcWaves; ++w) squares += s_square[w][row][0] + s_square[w][row][1];
    const float inv = rsqrtf(squares / static_cast<float>(flat) + norm_eps);
    const auto mix = [&](uint32_t m, float by) {
        float dot = 0.0f;
#pragma unroll
        for (uint32_t w = 0u; w < kIhcWaves; ++w) dot += s_dot[w][row][m];
        return sigmoid(dot * inv * by + base[m]);
    };
    float pre[16];
    for (uint32_t c = 0u; c < hc; ++c) pre[c] = mix(c, scale[0]) + hc_eps;
    if (post != nullptr && threadIdx.x < kIhcRows) {
        for (uint32_t c = 0u; c < hc; ++c) post[static_cast<size_t>(r) * hc + c] = magnitude * mix(hc + c, scale[1]) + hc_eps;
    }
    const Bf16* xr = x + static_cast<size_t>(r) * ldx;
    for (uint32_t d = 8u * (2u * wave + half); d < H; d += 16u * kIhcWaves) {
        float sum_v[8] = {};
        for (uint32_t c = 0u; c < hc; ++c) {
            const uint4 v = *reinterpret_cast<const uint4*>(xr + c * H + d);
            const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                sum_v[2u * i] = fmaf(pre[c], __uint_as_float(w[i] << 16u), sum_v[2u * i]);
                sum_v[2u * i + 1u] = fmaf(pre[c], __uint_as_float(w[i] & 0xFFFF0000u), sum_v[2u * i + 1u]);
            }
        }
        uint32_t out[4];
#pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) out[i] = bf16_bits(sum_v[2u * i]) | (bf16_bits(sum_v[2u * i + 1u]) << 16u);
        *reinterpret_cast<uint4*>(y + static_cast<size_t>(r) * H + d) = make_uint4(out[0], out[1], out[2], out[3]);
    }
}

struct IhcDecodeScratch {
    static constexpr size_t kDotFloats = static_cast<size_t>(kIhcParts) * kIhcRows * 16u;
    static constexpr size_t kSqFloats = static_cast<size_t>(kIhcParts) * kIhcRows * 2u;
    static float* get(hipStream_t stream) {
        int dev = 0;
        if (hipGetDevice(&dev) != hipSuccess) return nullptr;
        const auto s_key = reinterpret_cast<uintptr_t>(stream);
        thread_local int cached_dev = -1;
        thread_local uintptr_t cached_stream = 0u;
        thread_local float* cached_ptr = nullptr;
        if (cached_ptr != nullptr && cached_dev == dev && cached_stream == s_key) return cached_ptr;
        static std::mutex mu;
        static std::map<std::pair<int, uintptr_t>, float*> bufs;
        std::lock_guard<std::mutex> lock(mu);
        const auto key = std::make_pair(dev, s_key);
        auto it = bufs.find(key);
        if (it == bufs.end()) {
            float* p = nullptr;
            if (hipMalloc(&p, (kDotFloats + kSqFloats) * sizeof(float)) != hipSuccess) return nullptr;
            it = bufs.emplace(key, p).first;
        }
        cached_dev = dev;
        cached_stream = s_key;
        cached_ptr = it->second;
        return it->second;
    }
};

__global__ __launch_bounds__(32) void ihc_mix_decode_part_kernel(
    const Bf16* __restrict__ x, const float* __restrict__ fn, float* __restrict__ partials, uint32_t rows, uint32_t mixes, uint32_t flat,
    uint32_t ldx) {
    __shared__ float4 s_fn[16][4];
    const uint32_t lane = threadIdx.x;
    const uint32_t row = lane & 15u;
    const uint32_t half = lane >> 4u;
    const uint32_t ld_r = lane >> 2u;
    const uint32_t ld_c = lane & 3u;
    const uint32_t p = blockIdx.x;
    const uint32_t steps = flat / 16u;
    const uint32_t part_range = (steps + kIhcParts - 1u) / kIhcParts;
    const uint32_t row_at = min(row, rows - 1u) * ldx * 2u;
    const bool valid_mix = row < mixes;
    F32x8 acc = {};
    float square = 0.0f;
    for (uint32_t step = p * part_range; step < min((p + 1u) * part_range, steps); ++step) {
        const Bf16x16 v = load_row16<Bf16x16>(x + 16u * step, row_at);
        if (ld_r < mixes) {
            s_fn[ld_r][ld_c] = *reinterpret_cast<const float4*>(fn + static_cast<size_t>(ld_r) * flat + 16u * step + 4u * ld_c);
        }
        if (ld_r + 8u < mixes) {
            s_fn[ld_r + 8u][ld_c] = *reinterpret_cast<const float4*>(fn + static_cast<size_t>(ld_r + 8u) * flat + 16u * step + 4u * ld_c);
        }
        __builtin_amdgcn_wave_barrier();
        const Split16 f = valid_mix ? load_split16_vec(reinterpret_cast<const float*>(&s_fn[row][0])) : Split16{};
        acc = wmma16(v, f.hi, acc);
        acc = wmma16(v, f.lo, acc);
#pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            const float c = bf16_value(static_cast<uint16_t>(v[8u * half + i]));
            square = fmaf(c, c, square);
        }
    }
    float* p_dot = partials;
    float* p_sq = partials + IhcDecodeScratch::kDotFloats;
#pragma unroll
    for (uint32_t e = 0u; e < 8u; ++e) p_dot[(p * kIhcRows + (2u * e + half)) * 16u + row] = acc[e];
    p_sq[(p * kIhcRows + row) * 2u + half] = square;
}

__global__ __launch_bounds__(128) void ihc_mix_decode_apply_kernel(
    const Bf16* __restrict__ x, const float* __restrict__ partials, const float* __restrict__ scale, const float* __restrict__ base,
    Bf16* __restrict__ y, float* __restrict__ post, uint32_t hc, uint32_t H, uint32_t ldx, float magnitude, float hc_eps, float norm_eps) {
    __shared__ float s_pre[8];
    const uint32_t r = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t flat = hc * H;
    const float* p_dot = partials;
    const float* p_sq = partials + IhcDecodeScratch::kDotFloats;
    if (tid == 0u) {
        float squares = 0.0f;
#pragma unroll
        for (uint32_t w = 0u; w < kIhcWaves; ++w) {
            float s0 = 0.0f;
            float s1 = 0.0f;
#pragma unroll
            for (uint32_t sub = 0u; sub < kIhcSubParts; ++sub) {
                const uint32_t p = w * kIhcSubParts + sub;
                s0 += p_sq[(p * kIhcRows + r) * 2u];
                s1 += p_sq[(p * kIhcRows + r) * 2u + 1u];
            }
            squares += s0 + s1;
        }
        const float inv = rsqrtf(squares / static_cast<float>(flat) + norm_eps);
        for (uint32_t c = 0u; c < hc; ++c) {
            float dot = 0.0f;
#pragma unroll
            for (uint32_t w = 0u; w < kIhcWaves; ++w) {
                float wd = 0.0f;
#pragma unroll
                for (uint32_t sub = 0u; sub < kIhcSubParts; ++sub) wd += p_dot[((w * kIhcSubParts + sub) * kIhcRows + r) * 16u + c];
                dot += wd;
            }
            s_pre[c] = sigmoid(dot * inv * scale[0] + base[c]) + hc_eps;
        }
        if (post != nullptr && blockIdx.x == 0u) {
            for (uint32_t c = 0u; c < hc; ++c) {
                float dot = 0.0f;
#pragma unroll
                for (uint32_t w = 0u; w < kIhcWaves; ++w) {
                    float wd = 0.0f;
#pragma unroll
                    for (uint32_t sub = 0u; sub < kIhcSubParts; ++sub) wd += p_dot[((w * kIhcSubParts + sub) * kIhcRows + r) * 16u + hc + c];
                    dot += wd;
                }
                post[static_cast<size_t>(r) * hc + c] = magnitude * sigmoid(dot * inv * scale[1] + base[hc + c]) + hc_eps;
            }
        }
    }
    __syncthreads();
    const uint32_t d = (blockIdx.x * 128u + tid) * 8u;
    if (d >= H) return;
    const Bf16* xr = x + static_cast<size_t>(r) * ldx;
    float sum[8] = {};
    for (uint32_t c = 0u; c < hc; ++c) {
        const float p = s_pre[c];
        const uint4 v = *reinterpret_cast<const uint4*>(xr + c * H + d);
        const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            sum[2u * i] = fmaf(p, __uint_as_float(w[i] << 16u), sum[2u * i]);
            sum[2u * i + 1u] = fmaf(p, __uint_as_float(w[i] & 0xFFFF0000u), sum[2u * i + 1u]);
        }
    }
    uint32_t out[4];
#pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) out[i] = bf16_bits(sum[2u * i]) | (bf16_bits(sum[2u * i + 1u]) << 16u);
    *reinterpret_cast<uint4*>(y + static_cast<size_t>(r) * H + d) = make_uint4(out[0], out[1], out[2], out[3]);
}

__global__ __launch_bounds__(256) void ihc_mix_decode_apply_norm_kernel(
    const Bf16* __restrict__ x, const float* __restrict__ partials, const float* __restrict__ scale, const float* __restrict__ base,
    const Bf16* __restrict__ norm_w, Bf16* __restrict__ y, float* __restrict__ post, uint32_t hc, uint32_t H, uint32_t ldx,
    float magnitude, float hc_eps, float norm_eps) {
    __shared__ float s_pre[8];
    __shared__ float s_red[8];
    __shared__ uint16_t s_y[3072];
    const uint32_t r = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t flat = hc * H;
    const float* p_dot = partials;
    const float* p_sq = partials + IhcDecodeScratch::kDotFloats;
    if (tid == 0u) {
        float squares = 0.0f;
#pragma unroll
        for (uint32_t w = 0u; w < kIhcWaves; ++w) {
            float s0 = 0.0f;
            float s1 = 0.0f;
#pragma unroll
            for (uint32_t sub = 0u; sub < kIhcSubParts; ++sub) {
                const uint32_t p = w * kIhcSubParts + sub;
                s0 += p_sq[(p * kIhcRows + r) * 2u];
                s1 += p_sq[(p * kIhcRows + r) * 2u + 1u];
            }
            squares += s0 + s1;
        }
        const float inv = rsqrtf(squares / static_cast<float>(flat) + norm_eps);
        for (uint32_t c = 0u; c < hc; ++c) {
            float dot = 0.0f;
#pragma unroll
            for (uint32_t w = 0u; w < kIhcWaves; ++w) {
                float wd = 0.0f;
#pragma unroll
                for (uint32_t sub = 0u; sub < kIhcSubParts; ++sub) wd += p_dot[((w * kIhcSubParts + sub) * kIhcRows + r) * 16u + c];
                dot += wd;
            }
            s_pre[c] = sigmoid(dot * inv * scale[0] + base[c]) + hc_eps;
        }
        if (post != nullptr) {
            for (uint32_t c = 0u; c < hc; ++c) {
                float dot = 0.0f;
#pragma unroll
                for (uint32_t w = 0u; w < kIhcWaves; ++w) {
                    float wd = 0.0f;
#pragma unroll
                    for (uint32_t sub = 0u; sub < kIhcSubParts; ++sub) wd += p_dot[((w * kIhcSubParts + sub) * kIhcRows + r) * 16u + hc + c];
                    dot += wd;
                }
                post[static_cast<size_t>(r) * hc + c] = magnitude * sigmoid(dot * inv * scale[1] + base[hc + c]) + hc_eps;
            }
        }
    }
    __syncthreads();
    const Bf16* xr = x + static_cast<size_t>(r) * ldx;
    float ss = 0.0f;
    for (uint32_t d = tid * 8u; d < H; d += 256u * 8u) {
        float sum[8] = {};
        for (uint32_t c = 0u; c < hc; ++c) {
            const float p = s_pre[c];
            const uint4 v = *reinterpret_cast<const uint4*>(xr + c * H + d);
            const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                sum[2u * i] = fmaf(p, __uint_as_float(w[i] << 16u), sum[2u * i]);
                sum[2u * i + 1u] = fmaf(p, __uint_as_float(w[i] & 0xFFFF0000u), sum[2u * i + 1u]);
            }
        }
#pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            const uint32_t b = bf16_bits(sum[i]);
            s_y[d + i] = static_cast<uint16_t>(b);
            const float fv = bf16_value(b);
            ss = fmaf(fv, fv, ss);
        }
    }
    const float inv_n = rsqrtf(group_sum(ss, s_red) / static_cast<float>(H) + norm_eps);
    Bf16* yr = y + static_cast<size_t>(r) * H;
    for (uint32_t i = tid; i < H; i += 256u) {
        yr[i] = __float2bfloat16(bf16_value(s_y[i]) * inv_n * bf16_at(norm_w + i));
    }
}

__global__ __launch_bounds__(256) void rmsnorm_ihc_post_kernel(
    const Bf16* __restrict__ sub, const Bf16* __restrict__ norm_w, const float* __restrict__ post, Bf16* __restrict__ residual,
    uint32_t hc, uint32_t H, uint32_t ldr, float eps) {
    __shared__ float s[8];
    const Bf16* xr = sub + static_cast<size_t>(blockIdx.x) * H;
    Bf16* rr = residual + static_cast<size_t>(blockIdx.x) * ldr;
    float p_val[8];
    for (uint32_t c = 0u; c < hc; ++c) p_val[c] = post[static_cast<size_t>(blockIdx.x) * hc + c];
    if ((H & 7u) == 0u) {
        const uint32_t vecs = H >> 3u;
        float inv = 1.0f;
        if (norm_w != nullptr) {
            float ss = 0.0f;
            for (uint32_t i = threadIdx.x; i < vecs; i += 256u) {
                const uint4 v = reinterpret_cast<const uint4*>(xr)[i];
                const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    const float a = __uint_as_float(w[j] << 16u);
                    const float b = __uint_as_float(w[j] & 0xFFFF0000u);
                    ss = fmaf(a, a, fmaf(b, b, ss));
                }
            }
            inv = rsqrtf(group_sum(ss, s) / static_cast<float>(H) + eps);
        }
        for (uint32_t i = threadIdx.x; i < vecs; i += 256u) {
            const uint4 xv = reinterpret_cast<const uint4*>(xr)[i];
            const uint4 nw = norm_w != nullptr ? reinterpret_cast<const uint4*>(norm_w)[i] : make_uint4(0x3F803F80u, 0x3F803F80u, 0x3F803F80u, 0x3F803F80u);
            const uint32_t xw[4] = {xv.x, xv.y, xv.z, xv.w};
            const uint32_t ww[4] = {nw.x, nw.y, nw.z, nw.w};
            float val[8];
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                val[2u * j] = __uint_as_float(xw[j] << 16u) * inv * __uint_as_float(ww[j] << 16u);
                val[2u * j + 1u] = __uint_as_float(xw[j] & 0xFFFF0000u) * inv * __uint_as_float(ww[j] & 0xFFFF0000u);
            }
            for (uint32_t c = 0u; c < hc; ++c) {
                uint4* rp = reinterpret_cast<uint4*>(rr + c * H) + i;
                const uint4 rv = *rp;
                const uint32_t rw[4] = {rv.x, rv.y, rv.z, rv.w};
                uint32_t ow[4];
#pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    const float o0 = fmaf(p_val[c], val[2u * j], __uint_as_float(rw[j] << 16u));
                    const float o1 = fmaf(p_val[c], val[2u * j + 1u], __uint_as_float(rw[j] & 0xFFFF0000u));
                    ow[j] = bf16_bits(o0) | (bf16_bits(o1) << 16u);
                }
                *rp = make_uint4(ow[0], ow[1], ow[2], ow[3]);
            }
        }
        return;
    }
    float inv = 1.0f;
    if (norm_w != nullptr) {
        float ss = 0.0f;
        for (uint32_t i = threadIdx.x; i < H; i += 256u) {
            const float v = bf16_at(xr + i);
            ss += v * v;
        }
        inv = rsqrtf(group_sum(ss, s) / static_cast<float>(H) + eps);
    }
    for (uint32_t i = threadIdx.x; i < H; i += 256u) {
        const float v = bf16_at(xr + i) * inv * (norm_w != nullptr ? bf16_at(norm_w + i) : 1.0f);
        for (uint32_t c = 0u; c < hc; ++c) {
            Bf16* r = rr + c * H + i;
            *r = __float2bfloat16(fmaf(p_val[c], v, bf16_at(r)));
        }
    }
}

__global__ __launch_bounds__(32) void engram_lookup_int4_kernel(
    const int32_t* __restrict__ hashes, const uint8_t* __restrict__ qweight, const uint16_t* __restrict__ scale_f16,
    const Bf16* __restrict__ head_norms, Bf16* __restrict__ out, uint32_t heads, uint32_t D, int64_t n_rows, float eps) {
    const uint32_t h = blockIdx.x;
    const size_t at = static_cast<size_t>(blockIdx.y) * heads + h;
    Bf16* dst = out + at * D;
    const int32_t row = hashes[at];
    if (row < 0 || row >= n_rows) {
        for (uint32_t i = threadIdx.x; i < D; i += 32u) dst[i] = __float2bfloat16(0.0f);
        return;
    }
    const uint8_t* src = qweight + static_cast<size_t>(row) * (D / 2u);
    const float scale = __half2float(*reinterpret_cast<const __half*>(scale_f16 + row));
    const auto value = [&](uint32_t i) {
        const uint32_t byte = src[i >> 1u];
        return static_cast<float>(static_cast<int32_t>((i & 1u) != 0u ? byte >> 4u : byte & 15u) - 8) * scale;
    };
    float ss = 0.0f;
    for (uint32_t i = threadIdx.x; i < D; i += 32u) ss += value(i) * value(i);
    const float inv = rsqrtf(wave_sum(ss) / static_cast<float>(D) + eps);
    for (uint32_t i = threadIdx.x; i < D; i += 32u) {
        dst[i] = __float2bfloat16(value(i) * inv * bf16_at(head_norms + static_cast<size_t>(h) * D + i));
    }
}

__global__ __launch_bounds__(256) void engram_gate_add_kernel(
    const Bf16* __restrict__ proj, const Bf16* __restrict__ proj_b, const Bf16* __restrict__ key_norm,
    const Bf16* __restrict__ query_norm, const Bf16* __restrict__ pre_gamma, const Bf16* __restrict__ hc_scales,
    const uint8_t* __restrict__ skip, Bf16* __restrict__ hc_res, uint32_t hc, uint32_t H, uint32_t ldr, float eps) {
    __shared__ float s[8];
    const size_t t = blockIdx.x;
    if (skip != nullptr && skip[t] != 0u) return;
    const uint32_t tid = threadIdx.x;
    const float width = static_cast<float>(H);
    const Bf16* rows = proj + t * (hc + 1u) * H;
    const auto biased = [&](uint32_t r, uint32_t i) {
        return bf16_at(rows + static_cast<size_t>(r) * H + i) + bf16_at(proj_b + static_cast<size_t>(r) * H + i);
    };
    float ss = 0.0f;
    for (uint32_t i = tid; i < H; i += 256u) ss += biased(hc, i) * biased(hc, i);
    const float v_inv = rsqrtf(group_sum(ss, s) / width + eps);
    for (uint32_t c = 0u; c < hc; ++c) {
        const size_t off = static_cast<size_t>(c) * H;
        Bf16* res = hc_res + t * ldr + off;
        float kk = 0.0f;
        float qq = 0.0f;
        float kq = 0.0f;
        for (uint32_t i = tid; i < H; i += 256u) {
            const float k = biased(c, i);
            const float q = bf16_at(res + i);
            kk += k * k;
            qq += q * q;
            kq += k * bf16_at(key_norm + off + i) * q * bf16_at(query_norm + off + i);
        }
        const float k_inv = rsqrtf(group_sum(kk, s) / width + eps);
        const float q_inv = rsqrtf(group_sum(qq, s) / width + eps);
        const float score = group_sum(kq, s) * k_inv * q_inv / sqrtf(width);
        const float root = sqrtf(fmaxf(fabsf(score), 1e-6f));
        const float gate = sigmoid(score > 0.0f ? root : (score < 0.0f ? -root : score));
        for (uint32_t i = tid; i < H; i += 256u) {
            const float signal = biased(hc, i) * v_inv * bf16_at(pre_gamma + i);
            res[i] = __float2bfloat16(fmaf(gate + bf16_at(hc_scales + off + i), signal, bf16_at(res + i)));
        }
    }
}

__global__ __launch_bounds__(128) void mla_prep_kv_kernel(
    const Bf16* __restrict__ kv_a, const Bf16* __restrict__ kv_norm, const Hy4KvView* __restrict__ d_views,
    const Hy4Rows rows, const RopeTable rope, uint32_t kv_rank, float eps) {
    __shared__ float s[4];
    __shared__ float s_v[1024];
    const uint32_t t = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t rope_dim = 2u * rope.pairs;
    const uint32_t stride = kv_rank + rope_dim;
    const Bf16* src = kv_a + static_cast<size_t>(t) * stride;
    const int32_t pos = rows.d_pos[t];
    const int32_t* thw = rows.d_rope_thw != nullptr ? rows.d_rope_thw + 3u * t : nullptr;
    float ss = 0.0f;
    for (uint32_t i = tid; i < kv_rank; i += 128u) {
        const float v = bf16_at(src + i);
        ss += v * v;
    }
    const float inv = rsqrtf(group_sum(ss, s) / static_cast<float>(kv_rank) + eps);
    for (uint32_t i = tid; i < kv_rank; i += 128u) s_v[i] = bf16_at(src + i) * inv * bf16_at(kv_norm + i);
    for (uint32_t i = tid; i < rope.pairs; i += 128u) {
        float a = bf16_at(src + kv_rank + 2u * i);
        float b = bf16_at(src + kv_rank + 2u * i + 1u);
        rope_pair(rope, i, pos, thw, a, b);
        s_v[kv_rank + 2u * i] = a;
        s_v[kv_rank + 2u * i + 1u] = b;
    }
    __syncthreads();
    const Hy4KvView view = d_views[rows.d_slot[t]];
    const size_t at = static_cast<size_t>(view.cap > 0 ? pos % view.cap : pos);
    if (view.fp8 == nullptr) {
        for (uint32_t i = tid; i < stride; i += 128u) view.bf16[at * stride + i] = __float2bfloat16(s_v[i]);
        return;
    }
    float peak[2] = {0.0f, 0.0f};
    for (uint32_t i = tid; i < stride; i += 128u) {
        const uint32_t part = i >= kv_rank ? 1u : 0u;
        peak[part] = fmaxf(peak[part], fabsf(s_v[i]));
    }
    peak[0] = group_max(peak[0], s);
    peak[1] = group_max(peak[1], s);
    if (tid < 2u) view.scale[2u * at + tid] = peak[tid] / 448.0f;
    for (uint32_t i = tid; i < stride; i += 128u) {
        const float p = peak[i >= kv_rank ? 1u : 0u];
        view.fp8[at * stride + i] = static_cast<uint8_t>(p > 0.0f ? fp8_e4m3_code(s_v[i] * (448.0f / p)) : 0u);
    }
}

/** Computes `q[t, h, :qk_nope] W_UK[h]` for 128 latent channels and up to `16 * kBlocks` rows. */
template <uint32_t kBlocks>
__global__ __launch_bounds__(256) void mla_absorb_kernel(
    const Bf16* __restrict__ q_b, const Bf16* __restrict__ kv_b, Bf16* __restrict__ q_mla, const Hy4Rows rows,
    const RopeTable rope, uint32_t T, uint32_t heads, uint32_t qk_nope, uint32_t qk_dim, uint32_t ldq, uint32_t up_dim,
    uint32_t kv_rank, size_t row_stride, size_t head_stride) {
    __shared__ short s_w[2][128][16];
    const uint32_t tid = threadIdx.x;
    const uint32_t row = tid & 15u;
    const uint32_t half = (tid >> 4u) & 1u;
    const uint32_t col0 = blockIdx.x * 128u;
    const uint32_t out_col = col0 + (tid >> 5u) * 16u + row;
    const uint32_t h = blockIdx.y;
    const uint32_t t0 = blockIdx.z * 16u * kBlocks;
    const Bf16* w = kv_b + static_cast<size_t>(h) * up_dim * kv_rank;
    const uint32_t t_end = min(t0 + 16u * kBlocks, T);
    uint32_t q_off[kBlocks];
#pragma unroll
    for (uint32_t i = 0u; i < kBlocks; ++i) {
        q_off[i] = (min(t0 + 16u * i + row, t_end - 1u) - t0) * ldq * 2u;
    }
    const Bf16* q_base = q_b + static_cast<size_t>(t0) * ldq + h * qk_dim;
    F32x8 acc[kBlocks] = {};
    for (uint32_t k = 0u, buf = 0u; k < qk_nope; k += 16u, buf ^= 1u) {
        const uint32_t d = tid >> 4u;
        const uint32_t c = (tid & 15u) * 8u;
        const bool in_bounds = (k + d < qk_nope) && (col0 + c + 7u < kv_rank);
        if (in_bounds) {
            const uint4 raw = *reinterpret_cast<const uint4*>(w + static_cast<size_t>(k + d) * kv_rank + col0 + c);
            const uint32_t rw[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                s_w[buf][c + 2u * i][d] = static_cast<short>(rw[i] & 0xFFFFu);
                s_w[buf][c + 2u * i + 1u][d] = static_cast<short>(rw[i] >> 16u);
            }
        } else {
            const short* src = reinterpret_cast<const short*>(w + static_cast<size_t>(k + d) * kv_rank + col0 + c);
#pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) s_w[buf][c + i][d] = k + d < qk_nope && col0 + c + i < kv_rank ? src[i] : static_cast<short>(0);
        }
        __syncthreads();
        const Bf16x16 b = load_bf16x16(reinterpret_cast<const Bf16*>(&s_w[buf][out_col - col0][0]), 16u);
        if (k + 16u <= qk_nope) {
#pragma unroll
            for (uint32_t i = 0u; i < kBlocks; ++i) acc[i] = wmma16(load_row16<Bf16x16>(q_base + k, q_off[i]), b, acc[i]);
        } else {
#pragma unroll
            for (uint32_t i = 0u; i < kBlocks; ++i) {
                const uint32_t t = t0 + 16u * i + row;
                const Bf16* q = q_b + static_cast<size_t>(t) * ldq + h * qk_dim + k;
                acc[i] = wmma16(load_bf16x16(q, t < T ? min(qk_nope - k, 16u) : 0u), b, acc[i]);
            }
        }
    }
    if (out_col < kv_rank) {
#pragma unroll
        for (uint32_t i = 0u; i < kBlocks; ++i) {
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                const uint32_t t = t0 + 16u * i + 2u * e + half;
                if (t < T) q_mla[t * row_stride + h * head_stride + out_col] = __float2bfloat16(acc[i][e]);
            }
        }
    }
    if (blockIdx.x == 0u && tid < rope.pairs) {
        for (uint32_t t = t0; t < t_end; ++t) {
            const Bf16* x = q_b + static_cast<size_t>(t) * ldq + h * qk_dim + qk_nope + 2u * tid;
            Bf16* y = q_mla + t * row_stride + h * head_stride + kv_rank + 2u * tid;
            float a = bf16_at(x);
            float b = bf16_at(x + 1);
            rope_pair(rope, tid, rows.d_pos[t], rows.d_rope_thw != nullptr ? rows.d_rope_thw + 3u * t : nullptr, a, b);
            y[0] = __float2bfloat16(a);
            y[1] = __float2bfloat16(b);
        }
    }
}

/** Copies `2 * rope.pairs` channels per head from `src + src_off` to `dst + dst_off`, rotated at each row's position. */
__global__ __launch_bounds__(32) void rope_heads_kernel(
    const Bf16* src, Bf16* dst, const Hy4Rows rows, const RopeTable rope, size_t src_row_stride, uint32_t src_stride, uint32_t src_off,
    size_t dst_row_stride, size_t dst_head_stride, uint32_t dst_off) {
    const uint32_t i = threadIdx.x;
    if (i >= rope.pairs) return;
    const uint32_t t = blockIdx.y;
    const uint32_t h = blockIdx.x;
    const Bf16* x = src + t * src_row_stride + h * src_stride + src_off + 2u * i;
    Bf16* y = dst + t * dst_row_stride + h * dst_head_stride + dst_off + 2u * i;
    float a = bf16_at(x);
    float b = bf16_at(x + 1);
    rope_pair(rope, i, rows.d_pos[t], rows.d_rope_thw != nullptr ? rows.d_rope_thw + 3u * t : nullptr, a, b);
    y[0] = __float2bfloat16(a);
    y[1] = __float2bfloat16(b);
}

/** Inputs shared by the score and value passes of MLA attention. `Q > 0` selects draft blocks of `Q` rows. */
struct AttnArgs {
    const Bf16* q_mla;
    const Hy4KvView* d_views;
    const Bf16* draft_kv;
    const int32_t* sparse;
    float* scores;
    Bf16* out;
    Hy4Rows rows;
    uint32_t first_row, heads, kv_rank, rope_dim, ld_out, sparse_k, n_keys, Q;
    int32_t window;
};

/** One stored key row; `fp8` is null for BF16 rows and both are null for an absent key. */
struct KeyRow {
    const Bf16* bf16;
    const uint8_t* fp8;
    float latent_scale, rope_scale;
};

/** Resolves the `i`-th key that row `t` attends; a sliding window starts at the multiple of 16 below its first key. */
__device__ __forceinline__ KeyRow attn_key(const AttnArgs& a, const Hy4KvView& view, uint32_t t, uint32_t i) {
    const int32_t pos = a.rows.d_pos[t];
    const KeyRow absent = {nullptr, nullptr, 0.0f, 0.0f};
    int32_t j = static_cast<int32_t>(i);
    if (a.sparse != nullptr && (a.Q > 0u || pos + 1 > static_cast<int32_t>(a.sparse_k))) {
        if (i >= a.sparse_k) return absent;
        j = a.sparse[static_cast<size_t>(t) * a.sparse_k + i];
    } else if (a.window > 0) {
        const int32_t first = max(0, pos + 1 - a.window);
        j += first & ~15;
        if (j < first) return absent;
    }
    if (j < 0 || j > pos) return absent;
    const uint32_t stride = a.kv_rank + a.rope_dim;
    if (a.Q > 0u) {
        const uint32_t row = a.first_row + t;
        const int32_t anchor = pos - static_cast<int32_t>(row % a.Q);
        if (j >= anchor) {
            const size_t block_row = static_cast<size_t>(row - row % a.Q) + static_cast<size_t>(j - anchor);
            return {a.draft_kv + block_row * stride, nullptr, 1.0f, 1.0f};
        }
    }
    const size_t at = static_cast<size_t>(view.cap > 0 ? j % view.cap : j);
    if (view.fp8 != nullptr) return {nullptr, view.fp8 + at * stride, view.scale[2u * at], view.scale[2u * at + 1u]};
    return {view.bf16 + at * stride, nullptr, 1.0f, 1.0f};
}

/** Writes the unscaled scores of up to 32 heads against 32 keys of one row; absent keys score minus infinity. */
__global__ __launch_bounds__(32) void mla_score_kernel(const AttnArgs a) {
    constexpr uint32_t kBlocks = 2u;
    const uint32_t row = threadIdx.x & 15u;
    const uint32_t half = threadIdx.x >> 4u;
    const uint32_t t = blockIdx.z;
    const uint32_t h0 = blockIdx.y * 16u * kBlocks;
    const uint32_t k0 = blockIdx.x * 16u * kBlocks;
    const uint32_t stride = a.kv_rank + a.rope_dim;
    const Hy4KvView view = a.d_views[a.rows.d_slot[t]];
    KeyRow keys[kBlocks];
#pragma unroll
    for (uint32_t j = 0u; j < kBlocks; ++j) {
        const uint32_t k = k0 + 16u * j + row;
        keys[j] = k < a.n_keys ? attn_key(a, view, t, k) : KeyRow{nullptr, nullptr, 0.0f, 0.0f};
    }
    F32x8 acc[kBlocks][kBlocks] = {};
    float finish[kBlocks];
#pragma unroll
    for (uint32_t j = 0u; j < kBlocks; ++j) finish[j] = keys[j].rope_scale > 0.0f ? keys[j].rope_scale : 1.0f;
    for (uint32_t d = 0u; d < stride; d += 16u) {
        if (d == a.kv_rank) {
#pragma unroll
            for (uint32_t j = 0u; j < kBlocks; ++j) {
                const float ratio = keys[j].latent_scale / finish[j];
#pragma unroll
                for (uint32_t i = 0u; i < kBlocks; ++i) acc[i][j] *= ratio;
            }
        }
        Bf16x16 q[kBlocks];
#pragma unroll
        for (uint32_t i = 0u; i < kBlocks; ++i) {
            const uint32_t h = h0 + 16u * i + row;
            q[i] = load_bf16x16(a.q_mla + (static_cast<size_t>(t) * a.heads + h) * stride + d, h < a.heads ? 16u : 0u);
        }
#pragma unroll
        for (uint32_t j = 0u; j < kBlocks; ++j) {
            const Bf16x16 k = keys[j].fp8 != nullptr ? load_fp8x16(keys[j].fp8 + d)
                                                     : load_bf16x16(keys[j].bf16 + d, keys[j].bf16 != nullptr ? 16u : 0u);
#pragma unroll
            for (uint32_t i = 0u; i < kBlocks; ++i) acc[i][j] = wmma16(q[i], k, acc[i][j]);
        }
    }
#pragma unroll
    for (uint32_t j = 0u; j < kBlocks; ++j) {
        const uint32_t k = k0 + 16u * j + row;
        if (k >= a.n_keys) continue;
        const bool absent = keys[j].fp8 == nullptr && keys[j].bf16 == nullptr;
#pragma unroll
        for (uint32_t i = 0u; i < kBlocks; ++i) {
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                const uint32_t h = h0 + 16u * i + 2u * e + half;
                if (h >= a.heads) continue;
                a.scores[(static_cast<size_t>(t) * a.heads + h) * a.n_keys + k] =
                    absent ? -INFINITY : acc[i][j][e] * finish[j];
            }
        }
    }
}

/** Softmaxes `scale * scores[r]` over `n` columns in place; `sink[r % heads]` joins the denominator when given. */
__global__ __launch_bounds__(256) void softmax_kernel(
    float* __restrict__ scores, const float* __restrict__ sink, uint32_t heads, uint32_t n, float scale) {
    __shared__ float s[8];
    float* p = scores + static_cast<size_t>(blockIdx.x) * n;
    const float base = sink != nullptr ? sink[blockIdx.x % heads] : -INFINITY;
    float peak = base;
    for (uint32_t i = threadIdx.x; i < n; i += 256u) peak = fmaxf(peak, p[i] * scale);
    peak = group_max(peak, s);
    float sum = 0.0f;
    for (uint32_t i = threadIdx.x; i < n; i += 256u) {
        const float e = expf(p[i] * scale - peak);
        p[i] = e;
        sum += e;
    }
    const float inv = 1.0f / (group_sum(sum, s) + (sink != nullptr ? expf(base - peak) : 0.0f));
    for (uint32_t i = threadIdx.x; i < n; i += 256u) p[i] *= inv;
}

/**
 * Turns the scores of one row and head into softmax weights times the latent scale of their keys, in place; `sink[head]` joins
 * the denominator when given. The fixed-point sum does not depend on the order of the keys.
 */
__global__ __launch_bounds__(32) void attn_softmax_kernel(const AttnArgs a, const float* sink, float scale) {
    const uint32_t n = a.n_keys;
    const uint32_t h = blockIdx.x;
    const uint32_t t = blockIdx.y;
    float* p = a.scores + (static_cast<size_t>(t) * a.heads + h) * n;
    const uint32_t first = threadIdx.x;
    const Hy4KvView view = a.d_views[a.rows.d_slot[t]];
    const float base = sink != nullptr ? sink[h] : -INFINITY;
    float peak = base;
    for (uint32_t i = first; i < n; i += 32u) peak = fmaxf(peak, p[i] * scale);
    peak = wave_max(peak);
    uint64_t sum = 0u;
    for (uint32_t i = first; i < n; i += 32u) {
        const float e = softmax_term(p[i], scale, peak);
        p[i] = e;
        sum += softmax_fixed(e);
    }
    const float inv = 1.0f / softmax_total(wave_sum_fixed<16>(sum), sink != nullptr ? expf(base - peak) : 0.0f);
    for (uint32_t i = first; i < n; i += 32u) p[i] = p[i] * inv * attn_key(a, view, t, i).latent_scale;
}

/** Accumulates 128 latent channels of one row for up to `16 * kBlocks` heads from `attn_softmax_kernel` weights. */
template <uint32_t kBlocks>
__global__ __launch_bounds__(256) void mla_value_kernel(const AttnArgs a) {
    __shared__ short s_k[2][128][16];
    const uint32_t tid = threadIdx.x;
    const uint32_t row = tid & 15u;
    const uint32_t half = (tid >> 4u) & 1u;
    const uint32_t t = blockIdx.y;
    const uint32_t col0 = blockIdx.x * 128u;
    const uint32_t col = (tid >> 5u) * 16u + row;
    const uint32_t stage_key = tid >> 4u;
    const uint32_t stage_col = (tid & 15u) * 8u;
    const Hy4KvView view = a.d_views[a.rows.d_slot[t]];
    F32x8 acc[kBlocks] = {};
    for (uint32_t k = 0u, buf = 0u; k < a.n_keys; k += 16u, buf ^= 1u) {
        const uint32_t key = k + stage_key;
        const KeyRow r = key < a.n_keys ? attn_key(a, view, t, key) : KeyRow{nullptr, nullptr, 0.0f, 0.0f};
        const uint32_t at = col0 + stage_col;
        if (r.fp8 != nullptr) {
            const uint2 raw = *reinterpret_cast<const uint2*>(r.fp8 + at);
#pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                const uint32_t code = (i < 4u ? raw.x : raw.y) >> ((i & 3u) * 8u);
                s_k[buf][stage_col + i][stage_key] = static_cast<short>(bf16_bits(fp8_e4m3_value(code & 0xFFu)));
            }
        } else {
            const short* src = reinterpret_cast<const short*>(r.bf16 + at);
#pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) s_k[buf][stage_col + i][stage_key] = r.bf16 != nullptr ? src[i] : static_cast<short>(0);
        }
        __syncthreads();
        const Bf16x16 values = load_bf16x16(reinterpret_cast<const Bf16*>(&s_k[buf][col][0]), 16u);
#pragma unroll
        for (uint32_t i = 0u; i < kBlocks; ++i) {
            const uint32_t h = 16u * i + row;
            const float* p = a.scores + (static_cast<size_t>(t) * a.heads + h) * a.n_keys + k;
            Bf16x16 weights = {};
            if (h < a.heads) {
                const uint32_t left = min(a.n_keys - k, 16u);
#pragma unroll
                for (uint32_t e = 0u; e < 16u; ++e) weights[e] = e < left ? static_cast<short>(bf16_bits(p[e])) : static_cast<short>(0);
            }
            acc[i] = wmma16(weights, values, acc[i]);
        }
    }
#pragma unroll
    for (uint32_t i = 0u; i < kBlocks; ++i) {
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            const uint32_t h = 16u * i + 2u * e + half;
            if (h < a.heads) store_bf16(a.out + static_cast<size_t>(t) * a.ld_out + h * a.kv_rank + col0 + col, acc[i][e]);
        }
    }
}

/** Exponent shift of the queries and weights in the fused kernels, and the factors that undo it for FP8 and BF16 key rows. */
constexpr uint32_t kRaiseBits = 60u;
constexpr float kRaise = 0x1p60f;
constexpr float kLowerFp8 = 0x1p52f;
constexpr float kLowerBf16 = 0x1p-60f;
constexpr uint32_t kAbsentKey = 0xFFFFFFFFu;

/** Waves in a full work group of the kernel that scores one row. */
constexpr uint32_t kMaxWaves = 32u;

/** Decodes the FP8 E4M3 bytes in the low halves of two 16-bit words to BF16 values times `2^-112`. */
__device__ __forceinline__ uint32_t fp8_pair_scaled(uint32_t codes) {
    using Half2 = _Float16 __attribute__((ext_vector_type(2)));
    using Short2 = unsigned short __attribute__((ext_vector_type(2)));
    const Half2 raw = __builtin_bit_cast(Half2, (codes & 0x007F007Fu) << 7u);
    const Short2 magnitude = __builtin_bit_cast(Short2, raw * Half2{256.0f16, 256.0f16}) >> 3u;
    return __builtin_bit_cast(uint32_t, magnitude) | ((codes << 8u) & 0x80008000u);
}

struct Words8 {
    uint32_t v[8];
};

__device__ __forceinline__ Bf16x16 load_fp8x16_scaled(const uint8_t* p) {
    const uint4 raw = *reinterpret_cast<const uint4*>(p);
    const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
    Words8 r;
#pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        r.v[2u * i] = fp8_pair_scaled((w[i] & 0xFFu) | ((w[i] & 0xFF00u) << 8u));
        r.v[2u * i + 1u] = fp8_pair_scaled(((w[i] >> 16u) & 0xFFu) | ((w[i] >> 8u) & 0xFF0000u));
    }
    return __builtin_bit_cast(Bf16x16, r);
}

/** Multiplies BF16 values by `kRaise`; a zero becomes `2^-67`, too small to change a sum. */
__device__ __forceinline__ Bf16x16 raise_bf16(Bf16x16 x) {
    Words8 r = __builtin_bit_cast(Words8, x);
#pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) r.v[i] += (kRaiseBits << 23u) | (kRaiseBits << 7u);
    return __builtin_bit_cast(Bf16x16, r);
}

/** Storage row of the `i`-th key that row `t` at position `pos` attends, or `kAbsentKey`. */
__device__ __forceinline__ uint32_t key_index(const AttnArgs& a, int32_t cap, int32_t pos, uint32_t t, uint32_t i) {
    int32_t j = static_cast<int32_t>(i);
    if (a.sparse != nullptr && pos + 1 > static_cast<int32_t>(a.sparse_k)) {
        if (i >= a.sparse_k) return kAbsentKey;
        j = a.sparse[static_cast<size_t>(t) * a.sparse_k + i];
    } else if (a.window > 0) {
        const int32_t first = max(0, pos + 1 - a.window);
        j += first & ~15;
        if (j < first) return kAbsentKey;
    }
    if (j < 0 || j > pos) return kAbsentKey;
    return static_cast<uint32_t>(cap > 0 ? j % cap : j);
}

/**
 * Writes the softmax weight times the latent scale of every key of one row for up to 32 heads, times `kRaise`. Each wave
 * scores `16 * kKeyTiles` keys. The denominator is a fixed-point sum, so it does not depend on the order of the keys.
 */
template <uint32_t kKeyTiles>
__global__ __launch_bounds__(1024) void fused_weights_kernel(const AttnArgs a, Bf16* weights, const float* sink, float scale) {
    constexpr uint32_t kHeadTiles = 2u;
    constexpr uint32_t kHeads = 16u * kHeadTiles;
    __shared__ uint64_t s_sum[kMaxWaves][kHeads];
    float (*s_peak)[kHeads] = reinterpret_cast<float (*)[kHeads]>(s_sum);
    const uint32_t wave = threadIdx.x >> 5u;
    const uint32_t waves = blockDim.x >> 5u;
    const uint32_t row = threadIdx.x & 15u;
    const uint32_t half = (threadIdx.x >> 4u) & 1u;
    const uint32_t h0 = blockIdx.x * kHeads;
    const uint32_t t = blockIdx.y;
    const uint32_t k0 = wave * 16u * kKeyTiles;
    const uint32_t stride = a.kv_rank + a.rope_dim;
    const Hy4KvView view = a.d_views[a.rows.d_slot[t]];
    const bool fp8 = view.fp8 != nullptr;
    const int32_t pos = a.rows.d_pos[t];
    const Bf16* q0 = a.q_mla + (static_cast<size_t>(t) * a.heads + h0 + row) * stride;
    uint32_t at[kKeyTiles];
#pragma unroll
    for (uint32_t j = 0u; j < kKeyTiles; ++j) at[j] = key_index(a, view.cap, pos, t, k0 + 16u * j + row);
    F32x8 acc[kHeadTiles][kKeyTiles] = {};
    const auto accumulate = [&](uint32_t d) {
        Bf16x16 q[kHeadTiles];
#pragma unroll
        for (uint32_t i = 0u; i < kHeadTiles; ++i) {
            q[i] = raise_bf16(load_bf16x16(q0 + static_cast<size_t>(16u * i) * stride + d, h0 + 16u * i + row < a.heads ? 16u : 0u));
        }
#pragma unroll
        for (uint32_t j = 0u; j < kKeyTiles; ++j) {
            const size_t from = static_cast<size_t>(at[j] == kAbsentKey ? 0u : at[j]) * stride + d;
            const Bf16x16 k = fp8 ? load_fp8x16_scaled(view.fp8 + from) : load_bf16x16(view.bf16 + from, 16u);
#pragma unroll
            for (uint32_t i = 0u; i < kHeadTiles; ++i) acc[i][j] = wmma16(q[i], k, acc[i][j]);
        }
    };
    for (uint32_t d = 0u; d < a.kv_rank; d += 16u) accumulate(d);
#pragma unroll
    for (uint32_t j = 0u; j < kKeyTiles; ++j) {
        if (at[j] == kAbsentKey || !fp8) continue;
        const float rope = view.scale[2u * at[j] + 1u];
        const float ratio = view.scale[2u * at[j]] / (rope > 0.0f ? rope : 1.0f);
#pragma unroll
        for (uint32_t i = 0u; i < kHeadTiles; ++i) acc[i][j] *= ratio;
    }
    for (uint32_t d = a.kv_rank; d < stride; d += 16u) accumulate(d);
    float peak[kHeadTiles][8];
#pragma unroll
    for (uint32_t j = 0u; j < kKeyTiles; ++j) {
        const bool absent = at[j] == kAbsentKey;
        const float rope = !absent && fp8 ? view.scale[2u * at[j] + 1u] : 1.0f;
        const float finish = (rope > 0.0f ? rope : 1.0f) * (fp8 ? kLowerFp8 : kLowerBf16);
#pragma unroll
        for (uint32_t i = 0u; i < kHeadTiles; ++i) {
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) acc[i][j][e] = absent ? -INFINITY : acc[i][j][e] * finish;
        }
    }
#pragma unroll
    for (uint32_t i = 0u; i < kHeadTiles; ++i) {
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            float m = -INFINITY;
#pragma unroll
            for (uint32_t j = 0u; j < kKeyTiles; ++j) m = fmaxf(m, acc[i][j][e] * scale);
            m = half_wave_max(m);
            if (row == 0u) s_peak[wave][16u * i + 2u * e + half] = m;
        }
    }
    __syncthreads();
#pragma unroll
    for (uint32_t i = 0u; i < kHeadTiles; ++i) {
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            const uint32_t h = 16u * i + 2u * e + half;
            float m = row < waves ? s_peak[row][h] : -INFINITY;
            if (row + 16u < waves) m = fmaxf(m, s_peak[row + 16u][h]);
            m = half_wave_max(m);
            peak[i][e] = sink != nullptr && h0 + h < a.heads ? fmaxf(m, sink[h0 + h]) : m;
        }
    }
    __syncthreads();
#pragma unroll
    for (uint32_t i = 0u; i < kHeadTiles; ++i) {
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            uint64_t sum = 0u;
#pragma unroll
            for (uint32_t j = 0u; j < kKeyTiles; ++j) {
                acc[i][j][e] = softmax_term(acc[i][j][e], scale, peak[i][e]);
                sum += softmax_fixed(acc[i][j][e]);
            }
            sum = wave_sum_fixed<8>(sum);
            if (row == 0u) s_sum[wave][16u * i + 2u * e + half] = sum;
        }
    }
    __syncthreads();
    float inv[kHeadTiles][8];
#pragma unroll
    for (uint32_t i = 0u; i < kHeadTiles; ++i) {
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            const uint32_t h = 16u * i + 2u * e + half;
            uint64_t sum = row < waves ? s_sum[row][h] : uint64_t{0};
            if (row + 16u < waves) sum += s_sum[row + 16u][h];
            sum = wave_sum_fixed<8>(sum);
            const float rest = sink != nullptr && h0 + h < a.heads ? expf(sink[h0 + h] - peak[i][e]) : 0.0f;
            inv[i][e] = kRaise / softmax_total(sum, rest);
        }
    }
#pragma unroll
    for (uint32_t j = 0u; j < kKeyTiles; ++j) {
        const uint32_t k = k0 + 16u * j + row;
        if (k >= a.n_keys) continue;
        const float latent = at[j] == kAbsentKey ? 0.0f : (fp8 ? view.scale[2u * at[j]] : 1.0f);
#pragma unroll
        for (uint32_t i = 0u; i < kHeadTiles; ++i) {
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                const uint32_t h = h0 + 16u * i + 2u * e + half;
                if (h < a.heads) store_bf16(weights + (static_cast<size_t>(t) * a.heads + h) * a.n_keys + k, acc[i][j][e] * inv[i][e] * latent);
            }
        }
    }
}

/** Sums `16 * kChannelTiles` latent channels of one row's keys for up to 32 heads from `fused_weights_kernel` weights. */
template <uint32_t kChannelTiles>
__global__ __launch_bounds__(32) void fused_value_kernel(const AttnArgs a, const Bf16* weights) {
    constexpr uint32_t kHeadTiles = 2u;
    constexpr uint32_t kSpan = 2u * kChannelTiles;
    __shared__ uint32_t s_v[16u * kChannelTiles][8];
    const uint32_t row = threadIdx.x & 15u;
    const uint32_t half = threadIdx.x >> 4u;
    const uint32_t t = blockIdx.y;
    const uint32_t h0 = blockIdx.z * 16u * kHeadTiles;
    const uint32_t c0 = blockIdx.x * 16u * kChannelTiles;
    const uint32_t quad = threadIdx.x & 3u;
    const uint32_t first = (threadIdx.x >> 2u) * kSpan;
    const uint32_t stride = a.kv_rank + a.rope_dim;
    const Hy4KvView view = a.d_views[a.rows.d_slot[t]];
    const bool fp8 = view.fp8 != nullptr;
    const int32_t pos = a.rows.d_pos[t];
    const Bf16* w0 = weights + (static_cast<size_t>(t) * a.heads + h0 + row) * a.n_keys;
    F32x8 acc[kHeadTiles][kChannelTiles] = {};
    for (uint32_t k = 0u; k < a.n_keys; k += 16u) {
        size_t from[4];
        uint32_t keep[4];
#pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            const uint32_t at = key_index(a, view.cap, pos, t, k + 4u * quad + i);
            from[i] = static_cast<size_t>(at == kAbsentKey ? 0u : at) * stride + c0 + first;
            keep[i] = at == kAbsentKey ? 0u : 0xFFFFFFFFu;
        }
        if (fp8) {
            uint32_t r[4][kSpan / 4u];
#pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
#pragma unroll
                for (uint32_t c = 0u; c < kSpan / 4u; ++c) r[i][c] = reinterpret_cast<const uint32_t*>(view.fp8 + from[i])[c] & keep[i];
            }
#pragma unroll
            for (uint32_t c = 0u; c < kSpan / 4u; ++c) {
#pragma unroll
                for (uint32_t i = 0u; i < 2u; ++i) {
                    const uint32_t x = r[2u * i][c];
                    const uint32_t y = r[2u * i + 1u][c];
                    uint32_t (*out)[8] = s_v + first + 4u * c;
                    const uint32_t g = 2u * quad + i;
                    out[0][g] = fp8_pair_scaled((x & 0xFFu) | ((y & 0xFFu) << 16u));
                    out[1][g] = fp8_pair_scaled(((x >> 8u) & 0xFFu) | ((y << 8u) & 0xFF0000u));
                    out[2][g] = fp8_pair_scaled(((x >> 16u) & 0xFFu) | (y & 0xFF0000u));
                    out[3][g] = fp8_pair_scaled((x >> 24u) | ((y >> 8u) & 0xFF0000u));
                }
            }
        } else {
            for (uint32_t c = 0u; c < kSpan; ++c) {
#pragma unroll
                for (uint32_t i = 0u; i < 2u; ++i) {
                    const uint16_t* bits = reinterpret_cast<const uint16_t*>(view.bf16);
                    const uint32_t lo = bits[from[2u * i] + c] & keep[2u * i];
                    const uint32_t hi = bits[from[2u * i + 1u] + c] & keep[2u * i + 1u];
                    s_v[first + c][2u * quad + i] = lo | (hi << 16u);
                }
            }
        }
        __syncthreads();
        Bf16x16 w[kHeadTiles];
#pragma unroll
        for (uint32_t i = 0u; i < kHeadTiles; ++i) {
            w[i] = load_bf16x16(w0 + static_cast<size_t>(16u * i) * a.n_keys + k, h0 + 16u * i + row < a.heads ? 16u : 0u);
        }
#pragma unroll
        for (uint32_t j = 0u; j < kChannelTiles; ++j) {
            const Bf16x16 v = load_bf16x16(reinterpret_cast<const Bf16*>(&s_v[16u * j + row][0]), 16u);
#pragma unroll
            for (uint32_t i = 0u; i < kHeadTiles; ++i) acc[i][j] = wmma16(w[i], v, acc[i][j]);
        }
        __syncthreads();
    }
#pragma unroll
    for (uint32_t j = 0u; j < kChannelTiles; ++j) {
#pragma unroll
        for (uint32_t i = 0u; i < kHeadTiles; ++i) {
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                const uint32_t h = h0 + 16u * i + 2u * e + half;
                if (h >= a.heads) continue;
                Bf16* y = a.out + static_cast<size_t>(t) * a.ld_out + h * a.kv_rank + c0 + 16u * j + row;
                store_bf16(y, acc[i][j][e] * (fp8 ? kLowerFp8 : kLowerBf16));
            }
        }
    }
}

/** Arguments of the rows from `t0` of `a`. */
AttnArgs rows_from(const AttnArgs& a, uint32_t t0, uint32_t n) {
    AttnArgs g = a;
    g.first_row = t0;
    g.q_mla += static_cast<size_t>(t0) * a.heads * (a.kv_rank + a.rope_dim);
    g.out += static_cast<size_t>(t0) * a.ld_out;
    g.rows.d_pos += t0;
    g.rows.d_slot += t0;
    g.rows.T = static_cast<int>(n);
    if (g.sparse != nullptr) g.sparse += static_cast<size_t>(t0) * a.sparse_k;
    return g;
}

/**
 * Runs attention without draft blocks with BF16 weights in `scores`, in groups of rows that fit in `scores_floats`. The tile
 * counts trade waves per row for work per wave and do not change the result.
 */
template <uint32_t kKeyTiles, uint32_t kChannelTiles>
void launch_fused_attention(
    AttnArgs a, const float* sink, size_t scores_floats, float softmax_scale, hipStream_t stream, Hy4StageHook stage) {
    const uint32_t T = static_cast<uint32_t>(a.rows.T);
    a.n_keys = (a.n_keys + 15u) & ~15u;
    const uint32_t waves = blocks_of(a.n_keys, 16u * kKeyTiles);
    const uint32_t head_blocks = blocks_of(a.heads, 32u);
    const uint32_t group = static_cast<uint32_t>(std::min<size_t>(2u * scores_floats / (static_cast<size_t>(a.heads) * a.n_keys), T));
    if (group == 0u) throw std::invalid_argument("Hy4Flash ROCm: attention score scratch is too small");
    Bf16* weights = reinterpret_cast<Bf16*>(a.scores);
    for (uint32_t t0 = 0u; t0 < T; t0 += group) {
        const uint32_t n = std::min(group, T - t0);
        const AttnArgs g = rows_from(a, t0, n);
        hipLaunchKernelGGL(
            (fused_weights_kernel<kKeyTiles>), dim3(head_blocks, n), 32u * waves, 0, stream, g, weights, sink, softmax_scale);
        stage("fused_weights");
        hipLaunchKernelGGL(
            (fused_value_kernel<kChannelTiles>), dim3(a.kv_rank / (16u * kChannelTiles), n, head_blocks), 32, 0, stream, g, weights);
        stage("fused_value");
    }
}

/** Runs the score, softmax and value passes over groups of rows that fit in `scores_floats`. */
__global__ __launch_bounds__(32) void attn_softmax_bf16_kernel(const AttnArgs a, Bf16* weights, const float* sink, float scale) {
    const uint32_t n = a.n_keys;
    const uint32_t h = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const size_t off = (static_cast<size_t>(t) * a.heads + h) * n;
    const float* p = a.scores + off;
    Bf16* w = weights + off;
    const uint32_t first = threadIdx.x;
    const Hy4KvView view = a.d_views[a.rows.d_slot[t]];
    const float base = sink != nullptr ? sink[h] : -INFINITY;
    float peak = base;
    for (uint32_t i = first; i < n; i += 32u) peak = fmaxf(peak, p[i] * scale);
    peak = wave_max(peak);
    uint64_t sum = 0u;
    for (uint32_t i = first; i < n; i += 32u) sum += softmax_fixed(softmax_term(p[i], scale, peak));
    const float inv = kRaise / softmax_total(wave_sum_fixed<16>(sum), sink != nullptr ? expf(base - peak) : 0.0f);
    for (uint32_t i = first; i < n; i += 32u) {
        const float e = softmax_term(p[i], scale, peak);
        store_bf16(w + i, e * inv * attn_key(a, view, t, i).latent_scale);
    }
}

void launch_attention(
    AttnArgs a, const float* sink, size_t scores_floats, float softmax_scale, hipStream_t stream, Hy4StageHook stage = {}) {
    const uint32_t T = static_cast<uint32_t>(a.rows.T);
    if (T == 0u) return;
    if (a.kv_rank % 128u != 0u || a.rope_dim % 16u != 0u || a.heads > 64u || a.n_keys == 0u) {
        throw std::invalid_argument("Hy4Flash ROCm: unsupported MLA attention shape");
    }
    if (a.Q == 0u && T > 16u && a.n_keys <= kMaxWaves * 64u) {
        launch_fused_attention<4u, 8u>(a, sink, scores_floats, softmax_scale, stream, stage);
        return;
    }
    if (a.Q == 0u && T > 16u && a.n_keys <= kMaxWaves * 128u) {
        launch_fused_attention<8u, 8u>(a, sink, scores_floats, softmax_scale, stream, stage);
        return;
    }
    if (a.Q == 0u && T <= 16u) {
        a.n_keys = (a.n_keys + 15u) & ~15u;
        const size_t need = static_cast<size_t>(a.heads) * a.n_keys;
        const uint32_t group = static_cast<uint32_t>(std::min<size_t>(scores_floats / (need + (need + 1u) / 2u), T));
        if (group > 0u) {
            const uint32_t head_blocks = blocks_of(a.heads, 32u);
            for (uint32_t t0 = 0u; t0 < T; t0 += group) {
                const uint32_t n = std::min(group, T - t0);
                const AttnArgs g = rows_from(a, t0, n);
                Bf16* weights = reinterpret_cast<Bf16*>(a.scores + static_cast<size_t>(n) * need);
                hipLaunchKernelGGL(mla_score_kernel, dim3(blocks_of(a.n_keys, 32u), head_blocks, n), 32, 0, stream, g);
                stage("attn_score");
                hipLaunchKernelGGL(attn_softmax_bf16_kernel, dim3(a.heads, n), 32, 0, stream, g, weights, sink, softmax_scale);
                stage("attn_softmax");
                hipLaunchKernelGGL(
                    (fused_value_kernel<2u>), dim3(a.kv_rank / 32u, n, head_blocks), 32, 0, stream, g, weights);
                stage("fused_value");
            }
            return;
        }
    }
    const uint32_t unit = std::max(a.Q, 1u);
    const size_t fit = scores_floats / (static_cast<size_t>(a.heads) * a.n_keys);
    const uint32_t group = static_cast<uint32_t>(std::min<size_t>(fit, T)) / unit * unit;
    if (group == 0u) throw std::invalid_argument("Hy4Flash ROCm: attention score scratch is too small");
    for (uint32_t t0 = 0u; t0 < T; t0 += group) {
        const uint32_t n = std::min(group, T - t0);
        const AttnArgs g = rows_from(a, t0, n);
        hipLaunchKernelGGL(mla_score_kernel, dim3(blocks_of(a.n_keys, 32u), blocks_of(a.heads, 32u), n), 32, 0, stream, g);
        stage("attn_score");
        hipLaunchKernelGGL(attn_softmax_kernel, dim3(a.heads, n), 32, 0, stream, g, sink, softmax_scale);
        stage("attn_softmax");
        if (a.heads <= 32u) {
            hipLaunchKernelGGL(mla_value_kernel<2u>, dim3(a.kv_rank / 128u, n), 256, 0, stream, g);
        } else {
            hipLaunchKernelGGL(mla_value_kernel<4u>, dim3(a.kv_rank / 128u, n), 256, 0, stream, g);
        }
        stage("attn_value");
    }
}

__global__ __launch_bounds__(128) void indexpool_token_k_kernel(
    const Bf16* __restrict__ raw_k, const Bf16* __restrict__ norm_w, const Hy4IndexView* __restrict__ d_views,
    const Hy4Rows rows, uint32_t D, float eps) {
    __shared__ float s[4];
    const uint32_t t = blockIdx.x;
    const Bf16* src = raw_k + static_cast<size_t>(t) * D;
    float ss = 0.0f;
    for (uint32_t i = threadIdx.x; i < D; i += 128u) ss += bf16_at(src + i) * bf16_at(src + i);
    const float inv = rsqrtf(group_sum(ss, s) / static_cast<float>(D) + eps);
    const Hy4IndexView view = d_views[rows.d_slot[t]];
    const int32_t pos = rows.d_pos[t];
    Bf16* dst = view.token_k + static_cast<size_t>(view.token_cap > 0 ? pos % view.token_cap : pos) * D;
    for (uint32_t i = threadIdx.x; i < D; i += 128u) dst[i] = __float2bfloat16(bf16_at(src + i) * inv * bf16_at(norm_w + i));
}

__global__ __launch_bounds__(128) void indexpool_pool_kernel(
    const float* __restrict__ kv_proj, const float* __restrict__ kg_proj, const float* __restrict__ ape,
    const float* __restrict__ key_norm, const Hy4IndexView* __restrict__ d_views, const Hy4Rows rows,
    const int32_t* __restrict__ d_group_thw, const RopeTable rope, uint32_t R, uint32_t D, float eps) {
    constexpr uint32_t kMaxR = 8u;
    __shared__ float s[4];
    __shared__ float s_k[256];
    const uint32_t t = blockIdx.x;
    const int32_t pos = rows.d_pos[t];
    if ((pos + 1) % static_cast<int32_t>(R) != 0) return;
    const int32_t group = pos / static_cast<int32_t>(R);
    const int32_t first = group * static_cast<int32_t>(R);
    const Hy4IndexView view = d_views[rows.d_slot[t]];
    float ss = 0.0f;
    for (uint32_t d = threadIdx.x; d < D; d += 128u) {
        float value[kMaxR];
        float gate[kMaxR];
        float peak = -INFINITY;
        for (uint32_t m = 0u; m < R; ++m) {
            const int32_t p = first + static_cast<int32_t>(m);
            const Bf16* k = view.token_k + static_cast<size_t>(view.token_cap > 0 ? p % view.token_cap : p) * D;
            float v = 0.0f;
            float g = 0.0f;
            for (uint32_t i = 0u; i < D; ++i) {
                const float x = bf16_at(k + i);
                v = fmaf(x, kv_proj[static_cast<size_t>(d) * D + i], v);
                g = fmaf(x, kg_proj[static_cast<size_t>(d) * D + i], g);
            }
            value[m] = v;
            gate[m] = g + ape[static_cast<size_t>(m) * D + d];
            peak = fmaxf(peak, gate[m]);
        }
        float num = 0.0f;
        float den = 0.0f;
        for (uint32_t m = 0u; m < R; ++m) {
            const float w = expf(gate[m] - peak);
            num += w * value[m];
            den += w;
        }
        const float pooled = num / den;
        s_k[d] = pooled;
        ss += pooled * pooled;
    }
    const float inv = rsqrtf(group_sum(ss, s) / static_cast<float>(D) + eps);
    for (uint32_t d = threadIdx.x; d < D; d += 128u) s_k[d] *= inv * key_norm[d];
    __syncthreads();
    const uint32_t tail = D - 2u * rope.pairs;
    if (threadIdx.x < rope.pairs) {
        const uint32_t at = tail + 2u * threadIdx.x;
        float a = s_k[at];
        float b = s_k[at + 1u];
        rope_pair(rope, threadIdx.x, first, d_group_thw != nullptr ? d_group_thw + 3u * t : nullptr, a, b);
        s_k[at] = a;
        s_k[at + 1u] = b;
    }
    __syncthreads();
    Bf16* dst = view.pool_k + static_cast<size_t>(group) * D;
    for (uint32_t d = threadIdx.x; d < D; d += 128u) dst[d] = __float2bfloat16(s_k[d]);
}

/** Scores 16 pooled groups for up to 32 rows as `sum_h w_h relu(q_h . key)`. */
__global__ __launch_bounds__(32) void indexpool_score_kernel(
    const Bf16* __restrict__ idx_q, const Bf16* __restrict__ idx_w, const Hy4IndexView* __restrict__ d_views,
    float* __restrict__ scores, const Hy4Rows rows, uint32_t heads, uint32_t R, uint32_t max_groups) {
    constexpr uint32_t kSteps = 8u;
    const uint32_t row = threadIdx.x & 15u;
    const uint32_t half = threadIdx.x >> 4u;
    const uint32_t g0 = blockIdx.x * 16u;
    const uint32_t t_end = min((blockIdx.y + 1u) * 32u, static_cast<uint32_t>(rows.T));
    Bf16x16 key[kSteps];
    int32_t loaded = -1;
    for (uint32_t t = blockIdx.y * 32u; t < t_end; ++t) {
        const uint32_t groups = min(static_cast<uint32_t>(rows.d_pos[t]) / R, max_groups);
        if (g0 >= groups) continue;
        const int32_t slot = rows.d_slot[t];
        if (slot != loaded) {
            const Bf16* k = d_views[slot].pool_k + static_cast<size_t>(g0 + row) * (16u * kSteps);
#pragma unroll
            for (uint32_t i = 0u; i < kSteps; ++i) key[i] = load_bf16x16(k + 16u * i, g0 + row < max_groups ? 16u : 0u);
            loaded = slot;
        }
        const Bf16* q = idx_q + (static_cast<size_t>(t) * heads + row) * (16u * kSteps);
        F32x8 acc = {};
#pragma unroll
        for (uint32_t i = 0u; i < kSteps; ++i) acc = wmma16(load_bf16x16(q + 16u * i, row < heads ? 16u : 0u), key[i], acc);
        float total = 0.0f;
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            const uint32_t h = 2u * e + half;
            if (h < heads) total += bf16_at(idx_w + static_cast<size_t>(t) * heads + h) * fmaxf(acc[e], 0.0f);
        }
        total += __shfl_xor(total, 16, 32);
        if (half == 0u && g0 + row < groups) scores[static_cast<size_t>(t) * max_groups + g0 + row] = total;
    }
}

/** Maps a float to an unsigned key with the same order. */
__device__ __forceinline__ uint32_t order_key(float v) {
    const uint32_t u = __float_as_uint(v);
    return (u & 0x80000000u) != 0u ? ~u : u | 0x80000000u;
}

/** Finds the exact selection threshold of one row by radix histograms, then writes the chosen groups in index order. */
__global__ __launch_bounds__(256) void indexpool_select_kernel(
    const float* __restrict__ scores, int32_t* __restrict__ out_topk, const Hy4Rows rows, uint32_t R, uint32_t candidate_topk,
    uint32_t max_groups) {
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_above[256];
    __shared__ uint32_t s_equal[256];
    __shared__ uint32_t s_state[2];
    const uint32_t tid = threadIdx.x;
    const uint32_t t = blockIdx.x;
    const uint32_t pos = static_cast<uint32_t>(rows.d_pos[t]);
    const uint32_t own = pos / R;
    const uint32_t groups = min(own, max_groups);
    const uint32_t want = min(groups, candidate_topk / R - 1u);
    const float* sc = scores + static_cast<size_t>(t) * max_groups;
    int32_t* out = out_topk + static_cast<size_t>(t) * candidate_topk;
    for (uint32_t i = tid; i < candidate_topk; i += 256u) {
        if (i < R) {
            out[i] = own * R + i <= pos ? static_cast<int32_t>(own * R + i) : -1;
        } else if (i >= R * (want + 1u)) {
            out[i] = -1;
        } else if (want == groups) {
            out[i] = static_cast<int32_t>(i - R);
        }
    }
    if (want == groups) return;
    uint32_t prefix = 0u;
    uint32_t need = want;
    for (int32_t shift = 24; shift >= 0; shift -= 8) {
        s_hist[tid] = 0u;
        __syncthreads();
        for (uint32_t g = tid; g < groups; g += 256u) {
            const uint32_t key = order_key(sc[g]);
            if (shift == 24 || (key >> (shift + 8)) == prefix) atomicAdd(&s_hist[(key >> shift) & 255u], 1u);
        }
        __syncthreads();
        if (tid == 0u) {
            uint32_t digit = 255u;
            uint32_t rest = need;
            while (digit > 0u && s_hist[digit] < rest) rest -= s_hist[digit--];
            s_state[0] = (prefix << 8u) | digit;
            s_state[1] = rest;
        }
        __syncthreads();
        prefix = s_state[0];
        need = s_state[1];
        __syncthreads();
    }
    const uint32_t chunk = blocks_of(groups, 256u);
    const uint32_t begin = min(tid * chunk, groups);
    const uint32_t end = min(begin + chunk, groups);
    uint32_t above = 0u;
    uint32_t equal = 0u;
    for (uint32_t g = begin; g < end; ++g) {
        const uint32_t key = order_key(sc[g]);
        above += key > prefix ? 1u : 0u;
        equal += key == prefix ? 1u : 0u;
    }
    s_above[tid] = above;
    s_equal[tid] = equal;
    __syncthreads();
    if (tid == 0u) {
        uint32_t a = 0u;
        uint32_t e = 0u;
        for (uint32_t i = 0u; i < 256u; ++i) {
            const uint32_t na = s_above[i];
            const uint32_t ne = s_equal[i];
            s_above[i] = a + min(e, need);
            s_equal[i] = e;
            a += na;
            e += ne;
        }
    }
    __syncthreads();
    uint32_t at = s_above[tid];
    uint32_t seen = s_equal[tid];
    for (uint32_t g = begin; g < end; ++g) {
        const uint32_t key = order_key(sc[g]);
        if (key < prefix || (key == prefix && seen++ >= need)) continue;
        ++at;
        for (uint32_t m = 0u; m < R; ++m) out[at * R + m] = static_cast<int32_t>(g * R + m);
    }
}

__global__ __launch_bounds__(256) void latent_moe_route_kernel(
    const float* __restrict__ logits, const float* __restrict__ bias, int32_t* __restrict__ ids, float* __restrict__ weights,
    uint32_t E, uint32_t K, float scale, bool normalize) {
    __shared__ float s_key[1024];
    __shared__ float s_sig[1024];
    __shared__ float s_w[64];
    __shared__ float s_wv[8];
    __shared__ uint32_t s_wi[8];
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const size_t t = blockIdx.x;
    const float* lg = logits + t * E;
    for (uint32_t e = tid; e < E; e += 256u) {
        const float sig = sigmoid(lg[e]);
        s_sig[e] = sig;
        s_key[e] = sig + (bias != nullptr ? bias[e] : 0.0f);
    }
    __syncthreads();
    for (uint32_t k = 0u; k < K; ++k) {
        float best_v = -INFINITY;
        uint32_t best_i = E;
        for (uint32_t e = tid; e < E; e += 256u) {
            const float v = s_key[e];
            if (v > best_v || (v == best_v && e < best_i)) {
                best_v = v;
                best_i = e;
            }
        }
#pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            const float ov = __shfl_xor(best_v, d, 32);
            const uint32_t oi = __shfl_xor(best_i, d, 32);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0u) {
            s_wv[wave] = best_v;
            s_wi[wave] = best_i;
        }
        __syncthreads();
        if (tid == 0u) {
            float bv = s_wv[0];
            uint32_t bi = s_wi[0];
#pragma unroll
            for (uint32_t w = 1u; w < 8u; ++w) {
                if (s_wv[w] > bv || (s_wv[w] == bv && s_wi[w] < bi)) {
                    bv = s_wv[w];
                    bi = s_wi[w];
                }
            }
            ids[t * K + k] = static_cast<int32_t>(bi);
            s_w[k] = bi < E ? s_sig[bi] : 0.0f;
            if (bi < E) s_key[bi] = -INFINITY;
        }
        __syncthreads();
    }
    if (tid >= K) return;
    float sum = 0.0f;
    for (uint32_t k = 0u; k < K; ++k) sum += s_w[k];
    weights[t * K + tid] = s_w[tid] / (normalize && sum > 1e-20f ? sum : 1.0f) * scale;
}

__global__ void dfly_fuse_kernel(
    Bf16* __restrict__ blocks, const Bf16* __restrict__ fused, const Bf16* __restrict__ gate, const Bf16* __restrict__ gate1,
    const Bf16* __restrict__ gate2, uint32_t Q, uint32_t H, uint32_t slots) {
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= H) return;
    const float f = bf16_at(fused + static_cast<size_t>(blockIdx.y) * H + d);
    const Bf16* gates[3] = {gate, gate1, gate2};
    for (uint32_t c = 0u; c < slots; ++c) {
        if (gates[c] == nullptr) continue;
        Bf16* b = blocks + (static_cast<size_t>(blockIdx.y) * Q + c) * H + d;
        *b = __float2bfloat16(fmaf(bf16_at(gates[c] + d), f, bf16_at(b)));
    }
}

__global__ void dfly_reuse_indices_kernel(
    const int32_t* __restrict__ target_topk, int32_t* __restrict__ out, int32_t topk_len, int32_t local_window, int32_t Q,
    int32_t anchor, const int32_t* __restrict__ d_anchor_pos) {
    const int32_t width = topk_len + local_window + Q;
    const int32_t i = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    const int32_t q = static_cast<int32_t>(blockIdx.y);
    if (i >= width) return;
    const int32_t a = d_anchor_pos != nullptr ? *d_anchor_pos : anchor;
    const int32_t window_start = a - local_window;
    int32_t p;
    if (i < topk_len) {
        p = target_topk != nullptr && target_topk[i] < window_start ? target_topk[i] : -1;
    } else if (i < topk_len + local_window) {
        p = window_start + i - topk_len;
    } else {
        const int32_t offset = i - topk_len - local_window;
        p = offset <= q ? a + offset : -1;
    }
    out[static_cast<size_t>(q) * width + i] = p >= 0 ? p : -1;
}

/** Writes `silu(gate + gate_h) * (up + up_h)` over the gate half of each `[gate, up]` row. */
__global__ void dfly_swiglu_add_kernel(Bf16* act, const Bf16* gate_h, const Bf16* up_h, uint32_t inter) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= inter) return;
    const size_t b = static_cast<size_t>(blockIdx.y);
    Bf16* row = act + b * 2u * inter;
    const float g = bf16_at(row + i) + bf16_at(gate_h + b * inter + i);
    const float u = bf16_at(row + inter + i) + bf16_at(up_h + b * inter + i);
    row[i] = __float2bfloat16(g * sigmoid(g) * u);
}

/** Writes `silu(gate) * up` over the gate half of each `[gate, up]` row. */
__global__ void dfly_swiglu_kernel(Bf16* act, uint32_t inter) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= inter) return;
    Bf16* row = act + static_cast<size_t>(blockIdx.y) * 2u * inter;
    const float g = bf16_at(row + i);
    row[i] = __float2bfloat16(g * sigmoid(g) * bf16_at(row + inter + i));
}

__global__ __launch_bounds__(256) void dfly_confidence_kernel(
    const Bf16* __restrict__ slot_hidden, const Bf16* __restrict__ low, const Bf16* __restrict__ proj_w,
    const float* __restrict__ proj_bias, float* __restrict__ prob, uint32_t H, uint32_t rank) {
    __shared__ float s[8];
    float acc = 0.0f;
    for (uint32_t i = threadIdx.x; i < H; i += 256u) acc = fmaf(bf16_at(slot_hidden + i), bf16_at(proj_w + i), acc);
    if (low != nullptr) {
        for (uint32_t i = threadIdx.x; i < rank; i += 256u) acc = fmaf(bf16_at(low + i), bf16_at(proj_w + H + i), acc);
    }
    const float total = group_sum(acc, s) + *proj_bias;
    if (threadIdx.x == 0u) *prob = sigmoid(total);
}

/** Bilinear sample position of output index `i` on an axis of `size` output rows. */
__device__ __forceinline__ void position_tap(uint32_t i, uint32_t size, uint32_t edge, uint32_t& lo, uint32_t& hi, float& w) {
    const float at = (static_cast<float>(i) + 0.5f) * (static_cast<float>(edge) / (static_cast<float>(size) + 0.1f)) - 0.5f;
    const float base = floorf(at);
    const int32_t last = static_cast<int32_t>(edge) - 1;
    lo = static_cast<uint32_t>(min(max(static_cast<int32_t>(base), 0), last));
    hi = static_cast<uint32_t>(min(max(static_cast<int32_t>(base) + 1, 0), last));
    w = at - base;
}

__global__ void vit_positions_kernel(
    const Bf16* __restrict__ position, float* __restrict__ out, uint32_t edge, uint32_t rows, uint32_t cols, uint32_t H) {
    const uint32_t p = blockIdx.x;
    const Bf16* grid = position + H;
    uint32_t y0 = p / cols, y1 = p / cols, x0 = p % cols, x1 = p % cols;
    float wy = 0.0f, wx = 0.0f;
    if (rows != edge || cols != edge) {
        position_tap(p / cols, rows, edge, y0, y1, wy);
        position_tap(p % cols, cols, edge, x0, x1, wx);
    }
    for (uint32_t d = threadIdx.x; d < H; d += blockDim.x) {
        const auto at = [&](uint32_t y, uint32_t x) { return bf16_at(grid + (static_cast<size_t>(y) * edge + x) * H + d); };
        const float top = (1.0f - wx) * at(y0, x0) + wx * at(y0, x1);
        const float bottom = (1.0f - wx) * at(y1, x0) + wx * at(y1, x1);
        out[static_cast<size_t>(p) * H + d] = (1.0f - wy) * top + wy * bottom;
    }
}

__global__ __launch_bounds__(256) void vit_layer_norm_kernel(
    const float* __restrict__ x, const Bf16* __restrict__ w, const Bf16* __restrict__ b, float* __restrict__ y, uint32_t H, float eps) {
    __shared__ float s[8];
    const float* xr = x + static_cast<size_t>(blockIdx.x) * H;
    float* yr = y + static_cast<size_t>(blockIdx.x) * H;
    float sum = 0.0f;
    for (uint32_t i = threadIdx.x; i < H; i += 256u) sum += xr[i];
    const float mean = group_sum(sum, s) / static_cast<float>(H);
    float var = 0.0f;
    for (uint32_t i = threadIdx.x; i < H; i += 256u) var += (xr[i] - mean) * (xr[i] - mean);
    const float inv = rsqrtf(group_sum(var, s) / static_cast<float>(H) + eps);
    for (uint32_t i = threadIdx.x; i < H; i += 256u) yr[i] = fmaf((xr[i] - mean) * inv, bf16_at(w + i), bf16_at(b + i));
}

__global__ void vit_transpose_kernel(const float* __restrict__ x, float* __restrict__ y, uint32_t N, uint32_t H) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < static_cast<size_t>(N) * H) y[(i % H) * N + i / H] = x[i];
}

__global__ void gelu_kernel(float* x, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) x[i] = 0.5f * x[i] * (1.0f + erff(x[i] * 0.70710678118654752f));
}

/** RMSNorms patch rows and gathers each 2 by 2 square as `[channel, row, column]` into one merged row. */
__global__ __launch_bounds__(256) void vit_gather_kernel(
    const float* __restrict__ x, const Bf16* __restrict__ w, float* __restrict__ y, uint32_t cols, uint32_t H, float eps) {
    __shared__ float s[8];
    const uint32_t r = blockIdx.x / cols;
    const uint32_t c = blockIdx.x % cols;
    const float* xr = x + static_cast<size_t>(blockIdx.x) * H;
    float* yr = y + (static_cast<size_t>(r / 2u) * (cols / 2u) + c / 2u) * 4u * H + (r & 1u) * 2u + (c & 1u);
    float ss = 0.0f;
    for (uint32_t i = threadIdx.x; i < H; i += 256u) ss += xr[i] * xr[i];
    const float inv = rsqrtf(group_sum(ss, s) / static_cast<float>(H) + eps);
    for (uint32_t i = threadIdx.x; i < H; i += 256u) yr[4u * i] = xr[i] * inv * bf16_at(w + i);
}

/** Writes merged rows of `cols` image tokens, each followed by the newline embedding. */
__global__ void vit_newline_kernel(
    const float* __restrict__ x, const Bf16* __restrict__ newline, Bf16* __restrict__ out, uint32_t cols, uint32_t H) {
    const uint32_t c = blockIdx.x;
    const uint32_t r = blockIdx.y;
    const float* src = x + (static_cast<size_t>(r) * cols + c) * H;
    Bf16* dst = out + (static_cast<size_t>(r) * (cols + 1u) + c) * H;
    for (uint32_t i = threadIdx.x; i < H; i += blockDim.x) dst[i] = c == cols ? newline[i] : __float2bfloat16(src[i]);
}

__global__ void take_rows_kernel(
    const Bf16* __restrict__ table, const int32_t* __restrict__ ids, Bf16* __restrict__ out, uint32_t n_rows, uint32_t copies,
    uint32_t H, uint32_t ld) {
    const int32_t id = ids[blockIdx.x];
    const bool valid = id >= 0 && static_cast<uint32_t>(id) < n_rows;
    for (uint32_t i = threadIdx.x; i < H; i += blockDim.x) {
        const Bf16 v = valid ? table[static_cast<size_t>(id) * H + i] : __float2bfloat16(0.0f);
        for (uint32_t c = 0u; c < copies; ++c) out[static_cast<size_t>(blockIdx.x) * ld + static_cast<size_t>(c) * H + i] = v;
    }
}

__global__ void swiglu_kernel(const Bf16* __restrict__ gate, const Bf16* __restrict__ up, Bf16* __restrict__ out, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g = __bfloat162float(gate[i]);
    out[i] = __float2bfloat16(g / (1.0f + expf(-g)) * __bfloat162float(up[i]));
}

__global__ void add_kernel(Bf16* __restrict__ y, const Bf16* __restrict__ x, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __float2bfloat16(__bfloat162float(y[i]) + __bfloat162float(x[i]));
}

__global__ void argmax_kernel(const float* __restrict__ logits, int32_t* __restrict__ ids, uint32_t V) {
    __shared__ float best_v[256];
    __shared__ uint32_t best_i[256];
    const float* row = logits + static_cast<size_t>(blockIdx.x) * V;
    float v = -INFINITY;
    uint32_t at = 0u;
    for (uint32_t i = threadIdx.x; i < V; i += 256u) {
        if (row[i] > v) {
            v = row[i];
            at = i;
        }
    }
    best_v[threadIdx.x] = v;
    best_i[threadIdx.x] = at;
    __syncthreads();
    for (uint32_t half = 128u; half > 0u; half >>= 1u) {
        if (threadIdx.x < half) {
            const float ov = best_v[threadIdx.x + half];
            const uint32_t oi = best_i[threadIdx.x + half];
            if (ov > best_v[threadIdx.x] || (ov == best_v[threadIdx.x] && oi < best_i[threadIdx.x])) {
                best_v[threadIdx.x] = ov;
                best_i[threadIdx.x] = oi;
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0u) ids[blockIdx.x] = static_cast<int32_t>(best_i[0]);
}

__global__ void image_splice_kernel(
    Bf16* __restrict__ h, const int32_t* __restrict__ image_rows, const Bf16* __restrict__ image_emb, uint32_t H) {
    const int32_t r = image_rows[blockIdx.x];
    if (r < 0) return;
    for (uint32_t i = threadIdx.x; i < H; i += blockDim.x) {
        h[static_cast<size_t>(blockIdx.x) * H + i] = image_emb[static_cast<size_t>(r) * H + i];
    }
}

}

void launch_hy4_linear(
    const Bf16* x, const Bf16* w, const Bf16* bias, Bf16* y_bf16, float* y_f32, int T, int N, int K, hipStream_t stream) {
    GemmArgs a = gemm_args(x, w, static_cast<uint32_t>(T), static_cast<uint32_t>(N), static_cast<uint32_t>(K));
    a.bias = bias;
    a.y_bf16 = y_bf16;
    a.y_f32 = y_f32;
    launch_gemm<Bf16, Bf16>(a, stream);
}

void launch_hy4_rmsnorm_bf16(const Bf16* x, const Bf16* w, Bf16* y, int T, int H, float eps, hipStream_t stream) {
    const size_t h = static_cast<size_t>(H);
    launch_rmsnorm(x, w, y, static_cast<uint32_t>(T), static_cast<uint32_t>(H), h, h, eps, stream);
}

void launch_hy4_ihc_pre(
    const Bf16* x, const float* hc_fn, const float* hc_scale, const float* hc_base, Bf16* y, float* post, int T, int hc, int H,
    float magnitude, float hc_eps, float norm_eps, hipStream_t stream, uint32_t ldx, const Bf16* norm_w) {
    if (T == 0) return;
    if (hc > 8 || H % 16 != 0) throw std::invalid_argument("Hy4Flash ROCm: unsupported iHC shape");
    const uint32_t ld = ldx > 0u ? ldx : static_cast<uint32_t>(hc * H);
    if (T <= static_cast<int>(kIhcRows)) {
        float* partials = IhcDecodeScratch::get(stream);
        if (partials != nullptr) {
            const uint32_t mixes = static_cast<uint32_t>(post != nullptr ? 2 * hc : hc);
            const uint32_t flat = static_cast<uint32_t>(hc * H);
            hipLaunchKernelGGL(
                ihc_mix_decode_part_kernel, dim3(kIhcParts), 32, 0, stream, x, hc_fn, partials, static_cast<uint32_t>(T), mixes, flat,
                ld);
            if (norm_w != nullptr && H <= 3072) {
                hipLaunchKernelGGL(
                    ihc_mix_decode_apply_norm_kernel, dim3(static_cast<uint32_t>(T)), 256, 0, stream, x, partials, hc_scale, hc_base,
                    norm_w, y, post, static_cast<uint32_t>(hc), static_cast<uint32_t>(H), ld, magnitude, hc_eps, norm_eps);
            } else {
                hipLaunchKernelGGL(
                    ihc_mix_decode_apply_kernel, dim3(blocks_of(static_cast<uint32_t>(H), 1024u), static_cast<uint32_t>(T)), 128, 0, stream,
                    x, partials, hc_scale, hc_base, y, post, static_cast<uint32_t>(hc), static_cast<uint32_t>(H), ld, magnitude, hc_eps,
                    norm_eps);
                if (norm_w != nullptr) launch_hy4_rmsnorm_bf16(y, norm_w, y, T, H, norm_eps, stream);
            }
            return;
        }
    }
    for (int t = 0; t < T; t += kIhcLaunchRows) {
        const size_t at = static_cast<size_t>(t);
        const uint32_t rows = static_cast<uint32_t>(std::min(kIhcLaunchRows, T - t));
        hipLaunchKernelGGL(
            ihc_mix_kernel, dim3(blocks_of(rows, kIhcRows)), kIhcWaves * 32u, 0, stream, x + at * ld, hc_fn, hc_scale, hc_base,
            y + at * static_cast<size_t>(H), post != nullptr ? post + at * static_cast<size_t>(hc) : nullptr, rows, static_cast<uint32_t>(hc),
            static_cast<uint32_t>(H), ld, magnitude, hc_eps, norm_eps);
    }
    if (norm_w != nullptr) launch_hy4_rmsnorm_bf16(y, norm_w, y, T, H, norm_eps, stream);
}

void launch_hy4_rmsnorm_ihc_post(
    const Bf16* sub_out, const Bf16* norm_w, const float* post, Bf16* residual, int T, int hc, int H, float eps, hipStream_t stream,
    uint32_t ldr) {
    if (T == 0) return;
    hipLaunchKernelGGL(
        rmsnorm_ihc_post_kernel, dim3(static_cast<uint32_t>(T)), 256, 0, stream, sub_out, norm_w, post, residual,
        static_cast<uint32_t>(hc), static_cast<uint32_t>(H), ldr > 0u ? ldr : static_cast<uint32_t>(hc * H), eps);
}

void launch_hy4_ihc_head(
    const Bf16* x, const float* fn, const float* scale, const float* base, Bf16* y, int T, int hc, int H, float hc_eps,
    float norm_eps, hipStream_t stream, uint32_t ldx) {
    launch_hy4_ihc_pre(x, fn, scale, base, y, nullptr, T, hc, H, 1.0f, hc_eps, norm_eps, stream, ldx);
}

void launch_hy4_engram_lookup_int4(
    const int32_t* hashes, const uint8_t* qweight, const uint16_t* scale_f16, const Bf16* head_norms, Bf16* out, int T,
    int heads, int D, int64_t n_rows, float eps, hipStream_t stream) {
    if (T == 0) return;
    hipLaunchKernelGGL(
        engram_lookup_int4_kernel, dim3(static_cast<uint32_t>(heads), static_cast<uint32_t>(T)), 32, 0, stream, hashes, qweight,
        scale_f16, head_norms, out, static_cast<uint32_t>(heads), static_cast<uint32_t>(D), n_rows, eps);
}

void launch_hy4_engram_gate_add(
    const Bf16* proj, const Bf16* proj_b, const Bf16* key_norm, const Bf16* query_norm, const Bf16* pre_gamma,
    const Bf16* hc_scales, const uint8_t* skip, Bf16* hc_res, int T, int hc, int H, float eps, hipStream_t stream,
    uint32_t ldr) {
    if (T == 0) return;
    hipLaunchKernelGGL(
        engram_gate_add_kernel, dim3(static_cast<uint32_t>(T)), 256, 0, stream, proj, proj_b, key_norm, query_norm, pre_gamma,
        hc_scales, skip, hc_res, static_cast<uint32_t>(hc), static_cast<uint32_t>(H), ldr > 0u ? ldr : static_cast<uint32_t>(hc * H), eps);
}

void launch_hy4_fitq2_unrotate_bf16(
    const uint32_t* streams, const uint16_t* s_row_f16, const uint32_t* sign_in_bits, Bf16* out, uint32_t N, uint32_t K,
    uint32_t code_id, float unit, float centre, uint32_t rot_in, hipStream_t stream) {
    if (rot_in != 128u) throw std::invalid_argument("Hy4Flash ROCm: unrotation needs an input rotation of block 128");
    rocm_fitq::launch_fitq2_unrotate_bf16(streams, s_row_f16, sign_in_bits, out, N, K, code_id, unit, centre, stream);
}

void launch_hy4_mla_prep_kv(
    const Bf16* kv_a, const Bf16* kv_norm, const Hy4KvView* d_views, Hy4Rows rows, const Hy4MlaDims& dims, hipStream_t stream) {
    if (rows.T == 0) return;
    if (dims.kv_rank + dims.rope_dim > 1024) throw std::invalid_argument("Hy4Flash ROCm: KV row is too wide");
    hipLaunchKernelGGL(
        mla_prep_kv_kernel, dim3(static_cast<uint32_t>(rows.T)), 128, 0, stream, kv_a, kv_norm, d_views, rows,
        make_rope(dims.rope_dim, dims.rope_theta, dims.rope_sections), static_cast<uint32_t>(dims.kv_rank), dims.eps);
}

void launch_hy4_mla_absorb_q(
    const Bf16* q_b, const Bf16* kv_b, Bf16* q_mla, Hy4Rows rows, const Hy4MlaDims& dims, hipStream_t stream, bool by_head) {
    if (rows.T == 0) return;
    const uint32_t T = static_cast<uint32_t>(rows.T);
    const uint32_t heads = static_cast<uint32_t>(dims.heads);
    const uint32_t qk_nope = static_cast<uint32_t>(dims.qk_nope);
    const uint32_t kv_rank = static_cast<uint32_t>(dims.kv_rank);
    const uint32_t qk_dim = qk_nope + static_cast<uint32_t>(dims.rope_dim);
    const uint32_t up_dim = qk_nope + static_cast<uint32_t>(dims.v_dim);
    const uint32_t ldq = dims.ld_q > 0u ? dims.ld_q : heads * qk_dim;
    const size_t stride = kv_rank + static_cast<uint32_t>(dims.rope_dim);
    const size_t row_stride = by_head ? stride : heads * stride;
    const size_t head_stride = by_head ? T * stride : stride;
    const RopeTable rope = make_rope(dims.rope_dim, dims.rope_theta, dims.rope_sections);
    const auto absorb = [&](auto kernel, uint32_t rows_per_group) {
        hipLaunchKernelGGL(
            kernel, dim3(blocks_of(kv_rank, 128u), heads, blocks_of(T, rows_per_group)), 256, 0, stream, q_b, kv_b, q_mla, rows,
            rope, T, heads, qk_nope, qk_dim, ldq, up_dim, kv_rank, row_stride, head_stride);
    };
    if (T > 32u && qk_nope % 16u == 0u && kv_rank % 64u == 0u) {
        GemmArgs a = gemm_args(q_b, kv_b, T, kv_rank, qk_nope);
        a.y_bf16 = q_mla;
        a.batch = heads;
        a.batch_x = qk_dim;
        a.batch_w = static_cast<size_t>(up_dim) * kv_rank;
        a.batch_y = head_stride;
        a.ldx = ldq;
        a.ldw = kv_rank;
        a.ldy = static_cast<uint32_t>(row_stride);
        launch_shared_gemm<4u, 2u, 4u, true>(a, stream);
        hipLaunchKernelGGL(
            rope_heads_kernel, dim3(heads, T), 32, 0, stream, q_b, q_mla, rows, rope, static_cast<size_t>(ldq), qk_dim, qk_nope,
            row_stride, head_stride, kv_rank);
    } else if (T <= 16u) {
        absorb(mla_absorb_kernel<1u>, 16u);
    } else if (T <= 32u) {
        absorb(mla_absorb_kernel<2u>, 32u);
    } else {
        absorb(mla_absorb_kernel<4u>, 64u);
    }
}

void launch_hy4_mla_attn(
    const Bf16* q_mla, const Hy4KvView* d_views, const float* sink, const int32_t* sparse_topk, float* scores,
    size_t scores_floats, Bf16* attn_lat, Hy4Rows rows, const Hy4MlaDims& dims, int sliding_window, int sparse_k, int max_keys,
    float softmax_scale, hipStream_t stream, Hy4StageHook stage) {
    AttnArgs a{};
    a.q_mla = q_mla;
    a.d_views = d_views;
    a.sparse = sparse_k > 0 ? sparse_topk : nullptr;
    a.scores = scores;
    a.out = attn_lat;
    a.rows = rows;
    a.heads = static_cast<uint32_t>(dims.heads);
    a.kv_rank = static_cast<uint32_t>(dims.kv_rank);
    a.rope_dim = static_cast<uint32_t>(dims.rope_dim);
    a.ld_out = dims.ld_lat > 0u ? dims.ld_lat : a.heads * a.kv_rank;
    a.sparse_k = static_cast<uint32_t>(sparse_k);
    a.n_keys = static_cast<uint32_t>(max_keys + (sliding_window > 0 ? 15 : 0));
    a.window = sliding_window;
    launch_attention(a, sink, scores_floats, softmax_scale, stream, stage);
}

void launch_hy4_mla_unabsorb_v_gate(
    const Bf16* attn_lat, const Bf16* kv_b, const Bf16* gate, Bf16* attn_v, int T, const Hy4MlaDims& dims, hipStream_t stream) {
    const uint32_t rank = static_cast<uint32_t>(dims.kv_rank);
    const uint32_t v_dim = static_cast<uint32_t>(dims.v_dim);
    const uint32_t heads = static_cast<uint32_t>(dims.heads);
    GemmArgs a = gemm_args(attn_lat, kv_b + static_cast<size_t>(dims.qk_nope) * rank, static_cast<uint32_t>(T), v_dim, rank);
    a.gate = gate;
    a.y_bf16 = attn_v;
    a.batch = heads;
    a.batch_x = rank;
    a.batch_w = static_cast<size_t>(dims.qk_nope + dims.v_dim) * rank;
    a.batch_y = v_dim;
    a.ldx = dims.ld_lat > 0u ? dims.ld_lat : heads * rank;
    a.ldy = dims.ld_v > 0u ? dims.ld_v : heads * v_dim;
    launch_gemm<Bf16, Bf16>(a, stream);
}

void launch_hy4_indexpool_token_k(
    const Bf16* raw_k, const Bf16* norm_w, const Hy4IndexView* d_views, Hy4Rows rows, int D, float eps, hipStream_t stream) {
    if (rows.T == 0) return;
    hipLaunchKernelGGL(
        indexpool_token_k_kernel, dim3(static_cast<uint32_t>(rows.T)), 128, 0, stream, raw_k, norm_w, d_views, rows,
        static_cast<uint32_t>(D), eps);
}

void launch_hy4_indexpool_pool(
    const float* kv_proj, const float* kg_proj, const float* ape, const float* key_norm, const Hy4IndexView* d_views,
    Hy4Rows rows, const int32_t* d_group_thw, int R, int D, const Hy4IndexRope& rope, float eps, hipStream_t stream) {
    if (rows.T == 0) return;
    if (D > 256 || R > 8) throw std::invalid_argument("Hy4Flash ROCm: unsupported IndexPool shape");
    hipLaunchKernelGGL(
        indexpool_pool_kernel, dim3(static_cast<uint32_t>(rows.T)), 128, 0, stream, kv_proj, kg_proj, ape, key_norm, d_views,
        rows, d_group_thw, make_rope(rope.dim, rope.theta, rope.sections), static_cast<uint32_t>(R), static_cast<uint32_t>(D), eps);
}

void launch_hy4_indexpool_query_rope(
    Bf16* idx_q, Hy4Rows rows, int heads, int D, const Hy4IndexRope& rope, hipStream_t stream) {
    if (rows.T == 0) return;
    const uint32_t d = static_cast<uint32_t>(D);
    const uint32_t off = d - static_cast<uint32_t>(rope.dim);
    hipLaunchKernelGGL(
        rope_heads_kernel, dim3(static_cast<uint32_t>(heads), static_cast<uint32_t>(rows.T)), 32, 0, stream, idx_q, idx_q, rows,
        make_rope(rope.dim, rope.theta, rope.sections), static_cast<size_t>(heads) * d, d, off, static_cast<size_t>(heads) * d,
        static_cast<size_t>(d), off);
}

void launch_hy4_indexpool_topk(
    const Bf16* idx_q, const Bf16* idx_w, const Hy4IndexView* d_views, float* scores, int32_t* out_topk, Hy4Rows rows,
    int heads, int D, int R, int candidate_topk, int max_groups, hipStream_t stream) {
    if (rows.T == 0) return;
    if (D != 128 || heads > 16 || candidate_topk < 2 * R || candidate_topk % R != 0) {
        throw std::invalid_argument("Hy4Flash ROCm: unsupported IndexPool selection shape");
    }
    const uint32_t T = static_cast<uint32_t>(rows.T);
    const uint32_t groups = static_cast<uint32_t>(max_groups);
    if (groups > static_cast<uint32_t>(candidate_topk / R - 1)) {
        hipLaunchKernelGGL(
            indexpool_score_kernel, dim3(blocks_of(groups, 16u), blocks_of(T, 32u)), 32, 0, stream, idx_q, idx_w, d_views, scores,
            rows, static_cast<uint32_t>(heads), static_cast<uint32_t>(R), groups);
    }
    hipLaunchKernelGGL(
        indexpool_select_kernel, dim3(T), 256, 0, stream, scores, out_topk, rows, static_cast<uint32_t>(R),
        static_cast<uint32_t>(candidate_topk), groups);
}

void launch_hy4_latent_moe_route(
    const float* logits, const float* bias, int32_t* ids, float* weights, int T, int E, int K, float routed_scaling_factor,
    bool norm_topk_prob, hipStream_t stream) {
    if (T == 0) return;
    if (E > 1024 || K > 64) throw std::invalid_argument("Hy4Flash ROCm: unsupported MoE routing shape");
    hipLaunchKernelGGL(
        latent_moe_route_kernel, dim3(static_cast<uint32_t>(T)), 256, 0, stream, logits, bias, ids, weights,
        static_cast<uint32_t>(E), static_cast<uint32_t>(K), routed_scaling_factor, norm_topk_prob);
}

void launch_hy4_dfly_mtp_fusion(
    Bf16* blocks, const Bf16* target_hidden, const Bf16* enorm, const Bf16* hnorm, const Bf16* eh_proj, const Bf16* gate,
    const Bf16* gate1, const Bf16* gate2, Bf16* combined, Bf16* fused, int B, int Q, int H, float eps, bool fuse012,
    hipStream_t stream) {
    if (B == 0) return;
    const uint32_t b = static_cast<uint32_t>(B);
    const uint32_t h = static_cast<uint32_t>(H);
    const size_t row = static_cast<size_t>(H);
    launch_rmsnorm(blocks, enorm, combined, b, h, row * static_cast<size_t>(Q), 2u * row, eps, stream);
    launch_rmsnorm(target_hidden, hnorm, combined + row, b, h, row, 2u * row, eps, stream);
    launch_hy4_linear(combined, eh_proj, nullptr, fused, nullptr, B, H, 2 * H, stream);
    const uint32_t slots = std::min(fuse012 ? 3u : 1u, static_cast<uint32_t>(Q));
    hipLaunchKernelGGL(
        dfly_fuse_kernel, dim3(blocks_of(h, 256u), b), 256, 0, stream, blocks, fused, gate, gate1, gate2,
        static_cast<uint32_t>(Q), h, slots);
}

void launch_hy4_dfly_reuse_indices(
    const int32_t* target_topk, int32_t* out, int topk_len, int local_window, int Q, int anchor_pos, hipStream_t stream,
    const int32_t* d_anchor_pos) {
    if (Q == 0) return;
    const uint32_t width = static_cast<uint32_t>(topk_len + local_window + Q);
    hipLaunchKernelGGL(
        dfly_reuse_indices_kernel, dim3(blocks_of(width, 256u), static_cast<uint32_t>(Q)), 256, 0, stream, target_topk, out,
        topk_len, local_window, Q, anchor_pos, d_anchor_pos);
}

void launch_hy4_dfly_attn_reuse(
    const Bf16* q_mla, const Hy4KvView* d_views, const Bf16* draft_kv, const float* sink, const int32_t* reuse_indices,
    float* scores, size_t scores_floats, Bf16* attn_lat, Hy4Rows rows, int Q, const Hy4MlaDims& dims, int reuse_k, int max_keys,
    float softmax_scale, hipStream_t stream) {
    if (Q <= 0) throw std::invalid_argument("Hy4Flash ROCm: draft blocks need at least one slot");
    AttnArgs a{};
    a.q_mla = q_mla;
    a.d_views = d_views;
    a.draft_kv = draft_kv;
    a.sparse = reuse_k > 0 ? reuse_indices : nullptr;
    a.scores = scores;
    a.out = attn_lat;
    a.rows = rows;
    a.heads = static_cast<uint32_t>(dims.heads);
    a.kv_rank = static_cast<uint32_t>(dims.kv_rank);
    a.rope_dim = static_cast<uint32_t>(dims.rope_dim);
    a.ld_out = dims.ld_lat > 0u ? dims.ld_lat : a.heads * a.kv_rank;
    a.sparse_k = static_cast<uint32_t>(reuse_k);
    a.n_keys = static_cast<uint32_t>(max_keys);
    a.Q = static_cast<uint32_t>(Q);
    launch_attention(a, sink, scores_floats, softmax_scale, stream);
}

void launch_hy4_dfly_logit_correction_prep(
    const Bf16* slot_hidden, const Bf16* hidden_norm, const Bf16* gate_w, const Bf16* up_w, Bf16* normed, Bf16* gate_h, Bf16* up_h,
    int N, int H, int inter, float eps, hipStream_t stream) {
    if (N == 0) return;
    const uint32_t n = static_cast<uint32_t>(N);
    const uint32_t h = static_cast<uint32_t>(H);
    const uint32_t width = static_cast<uint32_t>(inter);
    launch_rmsnorm(slot_hidden, hidden_norm, normed, n, h, h, h, eps, stream);
    GemmArgs a = gemm_args(normed, gate_w, n, width, h);
    a.ldw = 2u * h;
    a.y_bf16 = gate_h;
    launch_gemm<Bf16, Bf16>(a, stream);
    a.w = up_w;
    a.y_bf16 = up_h;
    launch_gemm<Bf16, Bf16>(a, stream);
}

void launch_hy4_dfly_logit_correction_step(
    const Bf16* prev_embed, const Bf16* embed_norm, const Bf16* gate_w, const Bf16* up_w, const Bf16* down_w, const Bf16* out_w,
    const Bf16* gate_h, const Bf16* up_h, float slot_scale, Bf16* normed, Bf16* act, Bf16* low, float* logits, int B, int H,
    int inter, int rank, int V, float eps, hipStream_t stream) {
    if (B == 0) return;
    const uint32_t b = static_cast<uint32_t>(B);
    const uint32_t h = static_cast<uint32_t>(H);
    const uint32_t width = static_cast<uint32_t>(inter);
    launch_rmsnorm(prev_embed, embed_norm, normed, b, h, h, h, eps, stream);
    GemmArgs a = gemm_args(normed, gate_w + h, b, width, h);
    a.ldw = 2u * h;
    a.ldy = 2u * width;
    a.y_bf16 = act;
    launch_gemm<Bf16, Bf16>(a, stream);
    a.w = up_w + h;
    a.y_bf16 = act + width;
    launch_gemm<Bf16, Bf16>(a, stream);
    hipLaunchKernelGGL(dfly_swiglu_add_kernel, dim3(blocks_of(width, 256u), b), 256, 0, stream, act, gate_h, up_h, width);
    GemmArgs down = gemm_args(act, down_w, b, static_cast<uint32_t>(rank), width);
    down.ldx = 2u * width;
    down.scale = slot_scale;
    down.y_bf16 = low;
    launch_gemm<Bf16, Bf16>(down, stream);
    GemmArgs out = gemm_args(low, out_w, b, static_cast<uint32_t>(V), static_cast<uint32_t>(rank));
    out.add = logits;
    out.y_f32 = logits;
    launch_gemm<Bf16, Bf16>(out, stream);
}

void launch_hy4_dfly_logit_correction(
    const Bf16* slot_hidden, const Bf16* prev_embed, const Bf16* hidden_norm, const Bf16* embed_norm, const Bf16* gate_w,
    const Bf16* up_w, const Bf16* down_w, const Bf16* out_w, float slot_scale, Bf16* combined, Bf16* act, Bf16* low,
    float* logits, int B, int H, int inter, int rank, int V, float eps, hipStream_t stream) {
    if (B == 0) return;
    const uint32_t b = static_cast<uint32_t>(B);
    const uint32_t width = static_cast<uint32_t>(inter);
    const size_t row = static_cast<size_t>(H);
    launch_rmsnorm(slot_hidden, hidden_norm, combined, b, static_cast<uint32_t>(H), row, 2u * row, eps, stream);
    launch_rmsnorm(prev_embed, embed_norm, combined + row, b, static_cast<uint32_t>(H), row, 2u * row, eps, stream);
    GemmArgs a = gemm_args(combined, gate_w, b, width, 2u * static_cast<uint32_t>(H));
    a.ldy = 2u * width;
    a.y_bf16 = act;
    launch_gemm<Bf16, Bf16>(a, stream);
    a.w = up_w;
    a.y_bf16 = act + width;
    launch_gemm<Bf16, Bf16>(a, stream);
    hipLaunchKernelGGL(dfly_swiglu_kernel, dim3(blocks_of(width, 256u), b), 256, 0, stream, act, width);
    GemmArgs down = gemm_args(act, down_w, b, static_cast<uint32_t>(rank), width);
    down.ldx = 2u * width;
    down.scale = slot_scale;
    down.y_bf16 = low;
    launch_gemm<Bf16, Bf16>(down, stream);
    GemmArgs out = gemm_args(low, out_w, b, static_cast<uint32_t>(V), static_cast<uint32_t>(rank));
    out.add = logits;
    out.y_f32 = logits;
    launch_gemm<Bf16, Bf16>(out, stream);
}

void launch_hy4_dfly_confidence(
    const Bf16* slot_hidden, const Bf16* low, const Bf16* proj_w, const float* proj_bias, float* prob, int H, int rank,
    hipStream_t stream) {
    hipLaunchKernelGGL(
        dfly_confidence_kernel, dim3(1), 256, 0, stream, slot_hidden, low, proj_w, proj_bias, prob, static_cast<uint32_t>(H),
        static_cast<uint32_t>(rank));
}

void launch_hy4_vit_positions(const Bf16* position, float* out, int edge, int rows, int cols, int H, hipStream_t stream) {
    if (rows <= 0 || cols <= 0) return;
    hipLaunchKernelGGL(
        vit_positions_kernel, dim3(static_cast<uint32_t>(rows * cols)), 128, 0, stream, position, out, static_cast<uint32_t>(edge),
        static_cast<uint32_t>(rows), static_cast<uint32_t>(cols), static_cast<uint32_t>(H));
}

void launch_hy4_vit_embed(
    const float* patches, const Bf16* w, const Bf16* b, const float* positions, float* x, int N, int patch_dim, int H,
    hipStream_t stream) {
    GemmArgs a = gemm_args(patches, w, static_cast<uint32_t>(N), static_cast<uint32_t>(H), static_cast<uint32_t>(patch_dim));
    a.bias = b;
    a.add = positions;
    a.y_f32 = x;
    launch_gemm<float, Bf16>(a, stream);
}

void launch_hy4_vit_block(
    const Hy4VitBlock& w, float* x, float* scratch, int N, int H, int heads, int intermediate, int tile_rows, float eps,
    hipStream_t stream) {
    if (N <= 0) return;
    const uint32_t n = static_cast<uint32_t>(N);
    const uint32_t h = static_cast<uint32_t>(H);
    const uint32_t hd = h / static_cast<uint32_t>(heads);
    const uint32_t F = static_cast<uint32_t>(intermediate);
    const size_t plane = static_cast<size_t>(N) * static_cast<size_t>(H);
    const size_t elems = static_cast<size_t>(N) * F;
    float* normed = scratch;
    float* q = scratch + plane;
    float* k = scratch + 2u * plane;
    float* v = scratch + 3u * plane;
    float* mlp = scratch + 4u * plane;
    float* scores = mlp + elems;
    const auto linear = [&](const float* in, const Bf16* weight, const Bf16* bias, const float* add, float* out, uint32_t out_dim, uint32_t in_dim) {
        GemmArgs a = gemm_args(in, weight, n, out_dim, in_dim);
        a.bias = bias;
        a.add = add;
        a.y_f32 = out;
        launch_gemm<float, Bf16>(a, stream);
    };
    hipLaunchKernelGGL(vit_layer_norm_kernel, dim3(n), 256, 0, stream, x, w.norm1_w, w.norm1_b, normed, h, eps);
    linear(normed, w.v_w, w.v_b, nullptr, k, h, h);
    hipLaunchKernelGGL(vit_transpose_kernel, dim3(static_cast<uint32_t>((plane + 255u) / 256u)), 256, 0, stream, k, v, n, h);
    linear(normed, w.q_w, w.q_b, nullptr, q, h, h);
    linear(normed, w.k_w, w.k_b, nullptr, k, h, h);
    for (uint32_t r0 = 0u; r0 < n; r0 += static_cast<uint32_t>(tile_rows)) {
        const uint32_t rows = std::min(static_cast<uint32_t>(tile_rows), n - r0);
        GemmArgs s = gemm_args(q + static_cast<size_t>(r0) * h, k, rows, n, hd);
        s.batch = static_cast<uint32_t>(heads);
        s.batch_x = hd;
        s.batch_w = hd;
        s.batch_y = static_cast<size_t>(rows) * n;
        s.ldx = h;
        s.ldw = h;
        s.y_f32 = scores;
        launch_gemm<float, float>(s, stream);
        hipLaunchKernelGGL(
            softmax_kernel, dim3(static_cast<uint32_t>(heads) * rows), 256, 0, stream, scores, nullptr, 1u, n,
            1.0f / std::sqrt(static_cast<float>(hd)));
        GemmArgs m = gemm_args(scores, v, rows, hd, n);
        m.batch = static_cast<uint32_t>(heads);
        m.batch_x = static_cast<size_t>(rows) * n;
        m.batch_w = static_cast<size_t>(hd) * n;
        m.batch_y = hd;
        m.ldy = h;
        m.y_f32 = normed + static_cast<size_t>(r0) * h;
        launch_gemm<float, float>(m, stream);
    }
    linear(normed, w.o_w, w.o_b, x, x, h, h);
    hipLaunchKernelGGL(vit_layer_norm_kernel, dim3(n), 256, 0, stream, x, w.norm2_w, w.norm2_b, normed, h, eps);
    linear(normed, w.fc1_w, w.fc1_b, nullptr, mlp, F, h);
    hipLaunchKernelGGL(gelu_kernel, dim3(static_cast<uint32_t>((elems + 255u) / 256u)), 256, 0, stream, mlp, elems);
    linear(mlp, w.fc2_w, w.fc2_b, x, x, h, F);
}

void launch_hy4_vit_merge(
    const float* x, const Bf16* norm_w, const Bf16* proj0_w, const Bf16* proj0_b, const Bf16* proj2_w, const Bf16* proj2_b,
    const Bf16* newline, float* scratch, Bf16* out, int patch_rows, int patch_cols, int H, int out_H, float eps,
    hipStream_t stream) {
    if (patch_rows <= 0 || patch_cols <= 0) return;
    if (patch_rows % 2 != 0 || patch_cols % 2 != 0) throw std::invalid_argument("Hy4Flash ROCm: patch grid must be even");
    const uint32_t patches = static_cast<uint32_t>(patch_rows * patch_cols);
    const uint32_t merged = patches / 4u;
    const uint32_t wide = 4u * static_cast<uint32_t>(H);
    const size_t elems = static_cast<size_t>(merged) * wide;
    float* mid = scratch + elems;
    hipLaunchKernelGGL(
        vit_gather_kernel, dim3(patches), 256, 0, stream, x, norm_w, scratch, static_cast<uint32_t>(patch_cols),
        static_cast<uint32_t>(H), eps);
    GemmArgs a = gemm_args(scratch, proj0_w, merged, wide, wide);
    a.bias = proj0_b;
    a.y_f32 = mid;
    launch_gemm<float, Bf16>(a, stream);
    hipLaunchKernelGGL(gelu_kernel, dim3(static_cast<uint32_t>((elems + 255u) / 256u)), 256, 0, stream, mid, elems);
    GemmArgs b = gemm_args(mid, proj2_w, merged, static_cast<uint32_t>(out_H), wide);
    b.bias = proj2_b;
    b.y_f32 = scratch;
    launch_gemm<float, Bf16>(b, stream);
    const uint32_t cols = static_cast<uint32_t>(patch_cols) / 2u;
    hipLaunchKernelGGL(
        vit_newline_kernel, dim3(cols + 1u, static_cast<uint32_t>(patch_rows) / 2u), 256, 0, stream, scratch, newline, out, cols,
        static_cast<uint32_t>(out_H));
}

void launch_hy4_image_splice(
    Bf16* h, const int32_t* image_rows, const Bf16* image_emb, int T, int H, hipStream_t stream) {
    if (T == 0) return;
    hipLaunchKernelGGL(image_splice_kernel, dim3(static_cast<uint32_t>(T)), 256, 0, stream, h, image_rows, image_emb, static_cast<uint32_t>(H));
}

void launch_hy4_take_rows(
    const Bf16* table, const int32_t* ids, Bf16* out, int T, int n_rows, int copies, int H, hipStream_t stream, uint32_t ld) {
    if (T == 0) return;
    hipLaunchKernelGGL(
        take_rows_kernel, dim3(static_cast<uint32_t>(T)), 256, 0, stream, table, ids, out, static_cast<uint32_t>(n_rows),
        static_cast<uint32_t>(copies), static_cast<uint32_t>(H), ld > 0u ? ld : static_cast<uint32_t>(copies * H));
}

void launch_hy4_swiglu_bf16(const Bf16* gate, const Bf16* up, Bf16* out, size_t n, hipStream_t stream) {
    if (n == 0u) return;
    hipLaunchKernelGGL(swiglu_kernel, dim3(static_cast<uint32_t>((n + 255u) / 256u)), 256, 0, stream, gate, up, out, n);
}

void launch_hy4_add_bf16(Bf16* y, const Bf16* x, size_t n, hipStream_t stream) {
    if (n == 0u) return;
    hipLaunchKernelGGL(add_kernel, dim3(static_cast<uint32_t>((n + 255u) / 256u)), 256, 0, stream, y, x, n);
}

void launch_hy4_argmax(const float* logits, int32_t* ids, int T, int V, hipStream_t stream) {
    if (T == 0) return;
    hipLaunchKernelGGL(argmax_kernel, dim3(static_cast<uint32_t>(T)), 256, 0, stream, logits, ids, static_cast<uint32_t>(V));
}

}
}
