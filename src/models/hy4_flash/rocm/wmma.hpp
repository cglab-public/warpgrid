#pragma once
#include "rocm/quant_skeleton.hpp"
#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>
#include <cstdint>

namespace ink {
namespace hy4_rocm {

using Bf16x16 = short __attribute__((ext_vector_type(16)));
using Fp16x16 = _Float16 __attribute__((ext_vector_type(16)));
using F32x8 = float __attribute__((ext_vector_type(8)));

/** Accumulates `a b^T`: lane `l` holds row `l % 16` of both operands and result elements `[2 * j + l / 16, l % 16]`. */
__device__ __forceinline__ F32x8 wmma16(Bf16x16 a, Bf16x16 b, F32x8 acc) {
#if WARPGRID_ROCM_QUANT_GFX11_WMMA
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, acc);
#else
    (void)a;
    (void)b;
    return acc;
#endif
}

__device__ __forceinline__ F32x8 wmma16(Fp16x16 a, Fp16x16 b, F32x8 acc) {
#if WARPGRID_ROCM_QUANT_GFX11_WMMA
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, acc);
#else
    (void)a;
    (void)b;
    return acc;
#endif
}

/** Rounds a finite value to BF16 bits, ties to even. */
__device__ __forceinline__ uint32_t bf16_bits(float v) {
    const uint32_t u = __float_as_uint(v);
    return (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
}

__device__ __forceinline__ float bf16_value(uint32_t bits) { return __uint_as_float(bits << 16); }

__device__ __forceinline__ float bf16_at(const __hip_bfloat16* p) {
    return bf16_value(*reinterpret_cast<const uint16_t*>(p));
}

__device__ __forceinline__ void store_bf16(__hip_bfloat16* p, float v) {
    *reinterpret_cast<uint16_t*>(p) = static_cast<uint16_t>(bf16_bits(v));
}

/** Loads `n` leading values (16 at most) of a BF16 row and zero-fills the rest. */
__device__ __forceinline__ Bf16x16 load_bf16x16(const __hip_bfloat16* p, uint32_t n) {
    struct Row {
        uint4 lo, hi;
    };
    if (n >= 16u) {
        const uint4* q = reinterpret_cast<const uint4*>(p);
        return __builtin_bit_cast(Bf16x16, Row{q[0], q[1]});
    }
    Bf16x16 r = {};
    const short* q = reinterpret_cast<const short*>(p);
#pragma unroll
    for (uint32_t i = 0u; i < 16u; ++i) r[i] = i < n ? q[i] : static_cast<short>(0);
    return r;
}

/** The 16 values of one row in channel order. Both lanes that hold a row must use this order, or its sums round differently. */
struct RowWords {
    uint4 v[2];
};

/** Reads the 16 values of 2 bytes that start `bytes` after `base`, with one base for the wave and a 32-bit offset for each lane. */
template <typename V>
__device__ __forceinline__ V load_row16(const void* base, uint32_t bytes) {
    asm("" : "+v"(bytes));
    return __builtin_bit_cast(V, *reinterpret_cast<const RowWords*>(static_cast<const char*>(base) + static_cast<size_t>(bytes)));
}

/** A 16-value operand; `lo` holds the residue of FP32 inputs so that `hi + lo` keeps 16 significant bits. */
struct Split16 {
    Bf16x16 hi, lo;
};

__device__ __forceinline__ Split16 load_split16(const __hip_bfloat16* p, uint32_t n) { return {load_bf16x16(p, n), Bf16x16{}}; }

__device__ __forceinline__ Split16 load_split16(const float* p, uint32_t n) {
    Split16 r = {};
    if (n == 0u) return r;
#pragma unroll
    for (uint32_t i = 0u; i < 16u; ++i) {
        const float v = i < n ? p[i] : 0.0f;
        const uint32_t hi = bf16_bits(v);
        r.hi[i] = static_cast<short>(hi);
        r.lo[i] = static_cast<short>(bf16_bits(v - bf16_value(hi)));
    }
    return r;
}

/** Decodes one finite FP8 E4M3 byte. */
__device__ __forceinline__ float fp8_e4m3_value(uint32_t c) {
    const uint32_t m = c & 0x7Fu;
    const float a = m < 8u ? static_cast<float>(m) * 0x1p-9f : __uint_as_float((m << 20) + (120u << 23));
    return __uint_as_float(__float_as_uint(a) | ((c & 0x80u) << 24));
}

/** Encodes a value of magnitude at most 448 to the nearest FP8 E4M3 byte. */
__device__ __forceinline__ uint32_t fp8_e4m3_code(float v) {
    const uint32_t bits = __float_as_uint(v);
    const float a = fminf(fabsf(v), 448.0f);
    const uint32_t u = __float_as_uint(a);
    const uint32_t m = a < 0x1p-6f ? static_cast<uint32_t>(rintf(a * 512.0f))
                                   : ((u + 0x7FFFFu + ((u >> 20) & 1u)) >> 20) - (120u << 3);
    return min(m, 0x7Eu) | ((bits >> 24) & 0x80u);
}

/** Decodes 16 FP8 E4M3 bytes to exact BF16. */
__device__ __forceinline__ Bf16x16 load_fp8x16(const uint8_t* p) {
    const uint4 raw = *reinterpret_cast<const uint4*>(p);
    const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
    Bf16x16 r;
#pragma unroll
    for (uint32_t i = 0u; i < 16u; ++i) {
        const uint32_t c = w[i >> 2] >> ((i & 3u) << 3);
        const uint32_t m = c & 0x7Fu;
        const uint32_t e = m < 8u ? __float_as_uint(static_cast<float>(m) * 0x1p-9f) >> 16 : (m << 4) + (120u << 7);
        r[i] = static_cast<short>(e | ((c & 0x80u) << 8));
    }
    return r;
}

/** Sums a value over the 32 lanes of a wave. */
__device__ __forceinline__ float wave_sum(float v) {
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) v += __shfl_xor(v, d, 32);
    return v;
}

/** One softmax term `exp(score * scale - peak)` with a single rounding of the exponent, so every kernel gets the same bits. */
__device__ __forceinline__ float softmax_term(float score, float scale, float peak) { return expf(fmaf(score, scale, -peak)); }

/** A softmax term as a 31-bit fixed-point number; sums of them do not depend on the order of the keys. */
__device__ __forceinline__ uint32_t softmax_fixed(float term) { return static_cast<uint32_t>(term * 0x1p31f); }

/** The softmax denominator from a fixed-point sum and the sink's term. */
__device__ __forceinline__ float softmax_total(uint64_t sum, float sink) { return static_cast<float>(sum) * 0x1p-31f + sink; }

/** Sums `v` over the lanes that differ in the bits below `2 * kFrom`. */
template <int kFrom>
__device__ __forceinline__ uint64_t wave_sum_fixed(uint64_t v) {
#pragma unroll
    for (int d = kFrom; d > 0; d >>= 1) {
        const uint32_t lo = __shfl_xor(static_cast<uint32_t>(v), d, 32);
        const uint32_t hi = __shfl_xor(static_cast<uint32_t>(v >> 32), d, 32);
        v += (static_cast<uint64_t>(hi) << 32) | lo;
    }
    return v;
}

__device__ __forceinline__ float wave_max(float v) {
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) v = fmaxf(v, __shfl_xor(v, d, 32));
    return v;
}

__device__ __forceinline__ float half_wave_max(float v) {
#pragma unroll
    for (int d = 8; d > 0; d >>= 1) v = fmaxf(v, __shfl_xor(v, d, 32));
    return v;
}

/**
 * Multiplies the rows of `kWaves` waves by one tile of `kColumns * 16` weight rows that is read from memory once. Each wave loads every
 * `kWaves`-th block of 16 input channels into `s_w` and multiplies its own rows by all of them; the sums have the bits of separate waves.
 * Weights are `[w_rows, ldw]`, or `[channels, ldw]` when `kTransposed`; tile rows at or beyond `w_rows` repeat the last one. The rows of
 * this wave start `row_at[i]` bytes after `x`. `before(step)` runs ahead of each block of 16 channels. Every wave of the group must call
 * this, also one without rows, which passes `active` as false.
 */
template <bool kTransposed, uint32_t kWaves, uint32_t kBlocks, uint32_t kColumns, typename Before>
__device__ __forceinline__ void shared_weights_product(
    uint4 (&s_w)[2][kWaves][kColumns][16][2], const __hip_bfloat16* w, size_t ldw, uint32_t w_rows, uint32_t steps, const __hip_bfloat16* x,
    const uint32_t (&row_at)[kBlocks], F32x8 (&acc)[kBlocks][kColumns], bool active, Before&& before) {
    const uint32_t row = threadIdx.x & 15u;
    const uint32_t half = (threadIdx.x >> 4u) & 1u;
    const uint32_t wave = threadIdx.x >> 5u;
    const uint32_t phases = (steps + kWaves - 1u) / kWaves;
    uint32_t ahead[kColumns][4] = {};
    const auto fetch = [&](uint32_t phase) {
        const uint32_t step = phase * kWaves + wave;
        if (step >= steps) return;
#pragma unroll
        for (uint32_t j = 0u; j < kColumns; ++j) {
            const size_t at = kTransposed ? static_cast<size_t>(16u * step + row) * ldw + 16u * j + 8u * half
                                          : static_cast<size_t>(min(16u * j + row, w_rows - 1u)) * ldw + 16u * step + 8u * half;
            const uint4 v = *reinterpret_cast<const uint4*>(w + at);
            ahead[j][0] = v.x;
            ahead[j][1] = v.y;
            ahead[j][2] = v.z;
            ahead[j][3] = v.w;
        }
    };
    const auto share = [&](uint32_t phase) {
        if (phase * kWaves + wave >= steps) return;
#pragma unroll
        for (uint32_t j = 0u; j < kColumns; ++j) {
            if constexpr (kTransposed) {
#pragma unroll
                for (uint32_t i = 0u; i < 8u; ++i) {
                    reinterpret_cast<uint16_t*>(s_w[phase & 1u][wave][j][8u * half + i])[row] =
                        static_cast<uint16_t>(ahead[j][i >> 1u] >> (16u * (i & 1u)));
                }
            } else {
                s_w[phase & 1u][wave][j][row][half] = make_uint4(ahead[j][0], ahead[j][1], ahead[j][2], ahead[j][3]);
            }
        }
    };
    fetch(0u);
    share(0u);
    fetch(1u);
    for (uint32_t phase = 0u; phase < phases; ++phase) {
        __syncthreads();
        if (phase + 1u < phases) {
            share(phase + 1u);
            fetch(phase + 2u);
        }
        if (!active) continue;
        for (uint32_t s = 0u; s < kWaves; ++s) {
            const uint32_t step = phase * kWaves + s;
            if (step >= steps) break;
            before(step);
            Bf16x16 xs[kBlocks];
#pragma unroll
            for (uint32_t i = 0u; i < kBlocks; ++i) xs[i] = load_row16<Bf16x16>(x + 16u * step, row_at[i]);
#pragma unroll
            for (uint32_t j = 0u; j < kColumns; ++j) {
                const uint4* q = s_w[phase & 1u][s][j][row];
                const Bf16x16 ws = __builtin_bit_cast(Bf16x16, (RowWords{q[0], q[1]}));
#pragma unroll
                for (uint32_t i = 0u; i < kBlocks; ++i) acc[i][j] = wmma16(xs[i], ws, acc[i][j]);
            }
        }
    }
}

}
}
