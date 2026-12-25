#pragma once

#include "models/hy4_flash/rocm/wmma.hpp"
#include "rocm/quant_skeleton.hpp"
#include <cstdint>

namespace ink {
namespace hy4_rocm {

/** Exchanges the values of the two halves of a wave. */
__device__ __forceinline__ uint32_t swap_wave_halves(uint32_t v) {
#if WARPGRID_ROCM_QUANT_GFX11_WMMA
    return __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xfedcba98u, true, true);
#else
    return __shfl_xor(v, 16, 32);
#endif
}

/** Reads `base + bytes` with one base for the wave and a 32-bit offset for each lane. */
template <typename T>
__device__ __forceinline__ T read_at(const void* base, uint32_t bytes) {
    asm("" : "+v"(bytes));
    return *reinterpret_cast<const T*>(static_cast<const char*>(base) + static_cast<size_t>(bytes));
}

/** The 16 FP16 values of one row in channel order. Both lanes that hold a row must use this order, or its sums round differently. */
struct RowWords {
    uint4 v[2];
};

/** Reads the row of 16 FP16 channels that starts `bytes` after `base`. */
__device__ __forceinline__ Fp16x16 load_fp16_row(const _Float16* base, uint32_t bytes) {
    asm("" : "+v"(bytes));
    return __builtin_bit_cast(Fp16x16, *reinterpret_cast<const RowWords*>(reinterpret_cast<const char*>(base) + static_cast<size_t>(bytes)));
}

/** Position of input channel `k` in a row of an FP16 product: FITQ2 tiles decode the channels of each 4 in the order 0, 2, 1, 3. */
__host__ __device__ constexpr uint32_t packed_channel(uint32_t k) { return (k & ~3u) | ((k & 1u) << 1u) | ((k >> 1u) & 1u); }

/** Arithmetic of one FITQ2 code: four codes from one window of the bit stream and their fine bits. */
template <typename>
struct TrellisCodes;

template <uint32_t kFamily, uint32_t kV, uint32_t kL, uint32_t kKs, uint32_t kFineBits, uint32_t kSc, uint32_t kDelta>
struct TrellisCodes<rocm_quant::Fitq2TrellisDecoder<kFamily, kV, kL, kKs, kFineBits, kSc, kDelta>> {
    using Decoder = rocm_quant::Fitq2TrellisDecoder<kFamily, kV, kL, kKs, kFineBits, kSc, kDelta>;
    static constexpr uint32_t kFine = kFineBits;

    __device__ __forceinline__ static uint32_t decode(uint32_t x, uint32_t fine, const typename Decoder::StepState& st) {
        constexpr uint32_t kLow = 0x0F0F0F0Fu;
        if constexpr (kL < 32u) x &= 0xFFFFFFFFu >> (32u - kL);
        const uint32_t p = x * st.k0;
        if constexpr (kFamily == rocm_quant::kFitq2V16Lin) {
            return (p >> (st.group << 1u)) & 0x03030303u;
        } else if constexpr (kFamily == rocm_quant::kFitq2V16Tern) {
            const uint32_t q = (p >> (st.group << 1u)) & 0x03030303u;
            return (q & 0x01010101u) + ((q >> 1u) & 0x01010101u);
        } else if constexpr (kFamily == rocm_quant::kFitq2U4V8) {
            return (p >> (st.group << 2u)) & kLow;
        } else {
            uint32_t c = (p & kLow) + ((p >> 4u) & kLow);
            if constexpr (kFamily == rocm_quant::kFitq2Q3 || kFamily == rocm_quant::kFitq2Q4) {
                const uint32_t q = x * st.k1;
                c += q & kLow;
                if constexpr (kFamily == rocm_quant::kFitq2Q4) c += (q >> 4u) & kLow;
            }
            if constexpr (kFineBits == 0u) return c;
            return kSc * c + kDelta * fine;
        }
    }
};

/**
 * Decodes `kColumns` neighbouring FITQ2 tiles per wave in registers. Lane `l` gets row `l % 16` of each tile as FP16 codes minus the
 * centre, in the channel order of `packed_channel`. Each lane loads only the words that hold its own codes. `jump` moves the second half
 * of the columns this many words further.
 */
template <typename Decoder, uint32_t kColumns>
struct TileReader {
    using Codes = TrellisCodes<Decoder>;
    using Half2 = _Float16 __attribute__((ext_vector_type(2)));
    static constexpr uint32_t kFineWords = Codes::kFine == 0u ? 0u : (Codes::kFine == 3u ? 3u : 1u);
    struct Words {
        uint32_t v[3u + kFineWords];
    };

    typename Decoder::StepState step0, step1;
    uint32_t at[3u + kFineWords];
    Words cur[kColumns] = {};
    const uint32_t* tile = nullptr;
    size_t stride = 0;
    size_t jump = 0;
    uint32_t left = 0;
    Half2 shift;
    bool same_word, split;

    __device__ __forceinline__ TileReader(
        const uint32_t* first, size_t words, uint32_t tiles, float centre, size_t second_half = 0)
        : step0(Decoder::prepare((threadIdx.x & 15u) * 4u + ((threadIdx.x >> 4u) & 1u) * 2u)),
          step1(Decoder::prepare((threadIdx.x & 15u) * 4u + ((threadIdx.x >> 4u) & 1u) * 2u + 1u)), tile(first), stride(words),
          jump(second_half), left(tiles) {
        const _Float16 s = static_cast<_Float16>(-512.0f - centre);
        shift = Half2{s, s};
        same_word = step0.w_cur == step1.w_cur;
        split = step0.f_m1 != 0u;
        at[0] = 4u * (same_word ? step1.w_prev : step0.w_prev);
        at[1] = 4u * step1.w_prev;
        at[2] = 4u * step1.w_cur;
        if constexpr (kFineWords > 0u) at[3] = 4u * step0.f_idx0;
        if constexpr (kFineWords == 3u) {
            at[4] = 4u * (split ? step0.f_idx1 : step0.f_idx0);
            at[5] = 4u * (step1.f_m1 != 0u ? step1.f_idx1 : step1.f_idx0);
        }
        if (left > 0u) load(cur);
    }

    __device__ __forceinline__ void load(Words (&words)[kColumns]) const {
#pragma unroll
        for (uint32_t j = 0u; j < kColumns; ++j) {
            const uint32_t* first = tile + j * Decoder::kTileWords + (2u * j >= kColumns ? jump : 0u);
#pragma unroll
            for (uint32_t i = 0u; i < 3u + kFineWords; ++i) words[j].v[i] = read_at<uint32_t>(first, at[i]);
        }
    }

    /** Converts code bytes `[0, 1, 2, 3]` to FP16 `[0, 2, 1, 3]` minus the centre; every step is exact for codes and half-integer centres. */
    __device__ __forceinline__ uint2 to_fp16(uint32_t c) const {
        const Half2 even = __builtin_bit_cast(Half2, ((c << 1u) & 0x01FE01FEu) | 0x60006000u) + shift;
        const Half2 odd = __builtin_bit_cast(Half2, ((c >> 7u) & 0x01FE01FEu) | 0x60006000u) + shift;
        return make_uint2(__builtin_bit_cast(uint32_t, even), __builtin_bit_cast(uint32_t, odd));
    }

    /** Gives lane `l` channels `[8 * (l / 16), 8 * (l / 16) + 8)` of its row. */
    __device__ __forceinline__ void next_half(uint4 (&out)[kColumns]) {
        Words ahead[kColumns] = {};
        tile += stride;
        if (--left > 0u) load(ahead);
#pragma unroll
        for (uint32_t j = 0u; j < kColumns; ++j) {
            const uint32_t* w = cur[j].v;
            uint32_t f0 = 0u;
            uint32_t f1 = 0u;
            if constexpr (kFineWords == 1u) {
                f0 = (w[3] >> step0.f_sh0) & step0.f_m0;
                f1 = (w[3] >> step1.f_sh0) & step1.f_m0;
            } else if constexpr (kFineWords == 3u) {
                f0 = ((w[3] >> step0.f_sh0) & step0.f_m0) | ((w[4] >> step0.f_sh1) & step0.f_m1);
                f1 = (((split ? w[4] : w[3]) >> step1.f_sh0) & step1.f_m0) | ((w[5] >> step1.f_sh1) & step1.f_m1);
            }
            const uint32_t x0 = __builtin_amdgcn_alignbit(w[0], same_word ? w[2] : w[1], step0.sh);
            const uint32_t x1 = __builtin_amdgcn_alignbit(w[1], w[2], step1.sh);
            const uint2 a = to_fp16(Codes::decode(x0, f0, step0));
            const uint2 b = to_fp16(Codes::decode(x1, f1, step1));
            out[j] = make_uint4(a.x, a.y, b.x, b.y);
            cur[j] = ahead[j];
        }
    }

    /** Gives lane `l` its whole row. */
    __device__ __forceinline__ void next(Fp16x16 (&out)[kColumns]) {
        struct Dwords {
            uint32_t v[8];
        };
        const bool upper = (threadIdx.x & 16u) != 0u;
        uint4 own[kColumns];
        next_half(own);
#pragma unroll
        for (uint32_t j = 0u; j < kColumns; ++j) {
            const uint32_t v[4] = {own[j].x, own[j].y, own[j].z, own[j].w};
            Dwords row;
#pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                const uint32_t other = swap_wave_halves(v[i]);
                row.v[i] = upper ? other : v[i];
                row.v[i + 4u] = upper ? v[i] : other;
            }
            out[j] = __builtin_bit_cast(Fp16x16, row);
        }
    }
};

}
}
