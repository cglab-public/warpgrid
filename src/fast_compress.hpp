#pragma once
// SPEC-24: Pure C++20 zero-dependency fast compression & FP16 state codecs for WarpGrid HiCache.
// - IEEE-754 FP32 <-> FP16 buffer conversion (AVX2+F16C fast path, portable scalar fallback)
//   with finite range clamping to [-65504, 65504] so DeltaNet SSM states never overflow to Inf.
// - Byte-shuffle / unshuffle (stride 1, 2, 4) to cluster exponent bytes of FP16/BF16/FP32 tensors.
// - Standard LZ4 block compress/decompress with strict bounds checking and zero UB.
// - Multi-threaded 256 KiB chunked container ("WGL4") with per-chunk raw fallback and
//   fail-closed header validation against truncated or forged inputs.

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <thread>
#include <vector>

#if !defined(__CUDA_ARCH__) && defined(__AVX2__) && defined(__F16C__)
#include <immintrin.h>
#define WARPGRID_FAST_COMPRESS_AVX2_F16C 1
#else
#define WARPGRID_FAST_COMPRESS_AVX2_F16C 0
#endif

namespace ink::fast_compress {

// ---------------------------------------------------------------------------
// 1. IEEE-754 FP32 <-> FP16 conversion (finite-clamped to [-65504, 65504])
// ---------------------------------------------------------------------------

inline uint16_t float_to_fp16_scalar(float x) noexcept {
    uint32_t bits = 0;
    std::memcpy(&bits, &x, sizeof(bits));
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const uint32_t exp  = (bits >> 23) & 0xFFu;
    const uint32_t mant = bits & 0x007FFFFFu;

    if (exp == 0xFFu) {
        if (mant == 0u) return static_cast<uint16_t>(sign | 0x7C00u); // +-Inf
        uint16_t qnan = static_cast<uint16_t>((mant >> 13) | 0x0200u);
        return static_cast<uint16_t>(sign | 0x7C00u | qnan);          // NaN
    }

    // Clamp finite values exceeding FP16 max (65504.0f) to +-65504.0f (0x7BFF)
    const uint32_t abs_bits = bits & 0x7FFFFFFFu;
    if (abs_bits >= 0x477FE000u) {
        return static_cast<uint16_t>(sign | 0x7BFFu);
    }

    int32_t unbiased = static_cast<int32_t>(exp) - 127;
    if (unbiased < -25) {
        return static_cast<uint16_t>(sign); // Underflow to +-0
    }
    if (unbiased == -25) {
        // Round-to-nearest-even at 2^-25 (halfway between 0 and smallest subnormal 2^-24):
        // mant == 0 ties to even (0), mant > 0 rounds up to 0x0001 (matches F16C _mm256_cvtps_ph).
        return static_cast<uint16_t>(sign | (mant > 0u ? 1u : 0u));
    }
    if (unbiased < -14) {
        // Subnormal FP16
        uint32_t sig = mant | 0x00800000u;
        uint32_t shift = static_cast<uint32_t>(-14 - unbiased);
        uint32_t half_mant = sig >> (shift + 13u);
        uint32_t rem_mask = (1u << (shift + 13u)) - 1u;
        uint32_t rem = sig & rem_mask;
        uint32_t halfway = 1u << (shift + 12u);
        if (rem > halfway || (rem == halfway && (half_mant & 1u))) {
            half_mant += 1u;
        }
        return static_cast<uint16_t>(sign | half_mant);
    }

    // Normal FP16 with round-to-nearest-even
    uint32_t h_exp = static_cast<uint32_t>(unbiased + 15);
    uint32_t h_mant = mant >> 13u;
    uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h_mant & 1u))) {
        h_mant += 1u;
        if (h_mant == 0x0400u) {
            h_mant = 0u;
            h_exp += 1u;
            if (h_exp >= 31u) return static_cast<uint16_t>(sign | 0x7BFFu);
        }
    }
    return static_cast<uint16_t>(sign | (h_exp << 10u) | h_mant);
}

inline float fp16_to_float_scalar(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16u;
    const uint32_t exp  = (h >> 10u) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;

    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            // Subnormal -> normalize
            uint32_t m = mant;
            uint32_t e = 127u - 14u;
            while ((m & 0x0400u) == 0u) {
                m <<= 1u;
                e -= 1u;
            }
            m &= 0x03FFu;
            bits = sign | (e << 23u) | (m << 13u);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13u);
    } else {
        bits = sign | ((exp + (127u - 15u)) << 23u) | (mant << 13u);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

inline void fp32_to_fp16_buf(const float* src, uint16_t* dst, size_t n) noexcept {
    size_t i = 0;
#if WARPGRID_FAST_COMPRESS_AVX2_F16C
    const __m256 v_max = _mm256_set1_ps(65504.0f);
    const __m256 v_min = _mm256_set1_ps(-65504.0f);
    const __m256i abs_mask = _mm256_set1_epi32(0x7FFFFFFF);
    const __m256i inf_bits = _mm256_set1_epi32(0x7F800000);
    for (; i + 8u <= n; i += 8u) {
        __m256 v = _mm256_loadu_ps(src + i);
        __m256i vi = _mm256_and_si256(_mm256_castps_si256(v), abs_mask);
        // finite_mask is all-1s for finite floats, 0 for +-Inf and NaN
        __m256i finite_i = _mm256_cmpgt_epi32(inf_bits, vi);
        __m256 clamped = _mm256_min_ps(_mm256_max_ps(v, v_min), v_max);
        __m256 safe = _mm256_blendv_ps(v, clamped, _mm256_castsi256_ps(finite_i));
        __m128i h = _mm256_cvtps_ph(safe, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), h);
    }
#endif
    for (; i < n; ++i) {
        dst[i] = float_to_fp16_scalar(src[i]);
    }
}

inline void fp16_to_fp32_buf(const uint16_t* src, float* dst, size_t n) noexcept {
    size_t i = 0;
#if WARPGRID_FAST_COMPRESS_AVX2_F16C
    for (; i + 8u <= n; i += 8u) {
        __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
        __m256 v = _mm256_cvtph_ps(h);
        _mm256_storeu_ps(dst + i, v);
    }
#endif
    for (; i < n; ++i) {
        dst[i] = fp16_to_float_scalar(src[i]);
    }
}

// ---------------------------------------------------------------------------
// 2. Byte-shuffle / unshuffle (stride 1, 2, 4)
// ---------------------------------------------------------------------------

inline void byte_shuffle(const uint8_t* src, uint8_t* dst, size_t n, uint8_t stride) noexcept {
    if (n == 0u) return;
    if (stride <= 1u || n < stride) {
        std::memcpy(dst, src, n);
        return;
    }
    const size_t elems = n / stride;
    const size_t body = elems * stride;
    if (stride == 2u) {
        uint8_t* p0 = dst;
        uint8_t* p1 = dst + elems;
        size_t i = 0;
#if WARPGRID_FAST_COMPRESS_AVX2_F16C
        const __m256i shuf = _mm256_setr_epi8(
            0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15,
            0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15);
        for (; i + 16u <= elems; i += 16u) {
            __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i * 2u));
            __m256i s = _mm256_shuffle_epi8(v, shuf);
            __m256i p = _mm256_permute4x64_epi64(s, 0xD8); // [lo0(8), hi0(8), lo1(8), hi1(8)]
            _mm_storeu_si128(reinterpret_cast<__m128i*>(p0 + i), _mm256_castsi256_si128(p));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(p1 + i), _mm256_extracti128_si256(p, 1));
        }
#endif
        for (; i < elems; ++i) {
            p0[i] = src[i * 2u];
            p1[i] = src[i * 2u + 1u];
        }
    } else if (stride == 4u) {
        uint8_t* p0 = dst;
        uint8_t* p1 = dst + elems;
        uint8_t* p2 = dst + elems * 2u;
        uint8_t* p3 = dst + elems * 3u;
        for (size_t i = 0; i < elems; ++i) {
            const size_t base = i * 4u;
            p0[i] = src[base];
            p1[i] = src[base + 1u];
            p2[i] = src[base + 2u];
            p3[i] = src[base + 3u];
        }
    } else {
        for (size_t i = 0; i < elems; ++i) {
            for (size_t s = 0; s < stride; ++s) {
                dst[s * elems + i] = src[i * stride + s];
            }
        }
    }
    if (body < n) {
        std::memcpy(dst + body, src + body, n - body);
    }
}

inline void byte_unshuffle(const uint8_t* src, uint8_t* dst, size_t n, uint8_t stride) noexcept {
    if (n == 0u) return;
    if (stride <= 1u || n < stride) {
        std::memcpy(dst, src, n);
        return;
    }
    const size_t elems = n / stride;
    const size_t body = elems * stride;
    if (stride == 2u) {
        const uint8_t* p0 = src;
        const uint8_t* p1 = src + elems;
        size_t i = 0;
#if WARPGRID_FAST_COMPRESS_AVX2_F16C
        for (; i + 16u <= elems; i += 16u) {
            __m128i a = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p0 + i));
            __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p1 + i));
            __m128i lo = _mm_unpacklo_epi8(a, b);
            __m128i hi = _mm_unpackhi_epi8(a, b);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i * 2u), lo);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i * 2u + 16u), hi);
        }
#endif
        for (; i < elems; ++i) {
            dst[i * 2u]      = p0[i];
            dst[i * 2u + 1u] = p1[i];
        }
    } else if (stride == 4u) {
        const uint8_t* p0 = src;
        const uint8_t* p1 = src + elems;
        const uint8_t* p2 = src + elems * 2u;
        const uint8_t* p3 = src + elems * 3u;
        for (size_t i = 0; i < elems; ++i) {
            const size_t base = i * 4u;
            dst[base]      = p0[i];
            dst[base + 1u] = p1[i];
            dst[base + 2u] = p2[i];
            dst[base + 3u] = p3[i];
        }
    } else {
        for (size_t i = 0; i < elems; ++i) {
            for (size_t s = 0; s < stride; ++s) {
                dst[i * stride + s] = src[s * elems + i];
            }
        }
    }
    if (body < n) {
        std::memcpy(dst + body, src + body, n - body);
    }
}

// ---------------------------------------------------------------------------
// 3. Standard LZ4 block codec (bounds-checked, zero UB)
// ---------------------------------------------------------------------------

inline uint32_t load_u32_le(const uint8_t* p) noexcept {
    uint32_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline uint64_t load_u64_le(const uint8_t* p) noexcept {
    uint64_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline void store_u16_le(uint8_t* p, uint16_t v) noexcept {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
}

inline void store_u32_le(uint8_t* p, uint32_t v) noexcept {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
    p[2] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
    p[3] = static_cast<uint8_t>((v >> 24u) & 0xFFu);
}

inline void store_u64_le(uint8_t* p, uint64_t v) noexcept {
    for (int i = 0; i < 8; ++i) p[i] = static_cast<uint8_t>((v >> (i * 8)) & 0xFFu);
}

inline uint16_t read_u16_le(const uint8_t* p) noexcept {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8u);
}

inline uint32_t read_u32_le(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8u) |
           (static_cast<uint32_t>(p[2]) << 16u) |
           (static_cast<uint32_t>(p[3]) << 24u);
}

inline uint64_t read_u64_le(const uint8_t* p) noexcept {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v |= (static_cast<uint64_t>(p[i]) << (i * 8));
    return v;
}

inline size_t lz4_compress_bound(size_t input_size) noexcept {
    return input_size + (input_size / 255u) + 16u;
}

// Returns compressed byte length (>0 for non-empty input, 0 if empty or dst_cap insufficient).
inline size_t lz4_compress_block(const uint8_t* src, size_t src_size,
                                 uint8_t* dst, size_t dst_cap) noexcept {
    if (src_size == 0u) return 0u;
    if (!src || !dst || dst_cap == 0u) return 0u;

    static constexpr int kHashLog = 12;
    static constexpr size_t kHashSize = 1u << kHashLog;
    static constexpr size_t kMinMatch = 4u;
    static constexpr size_t kLastLiterals = 5u;
    static constexpr size_t kMfLimit = 12u;
    static constexpr size_t kMaxDist = 65535u;

    uint8_t* op = dst;
    uint8_t* const oend = dst + dst_cap;

    auto emit_len = [&](size_t len) noexcept -> bool {
        while (len >= 255u) {
            if (op >= oend) return false;
            *op++ = 255u;
            len -= 255u;
        }
        if (op >= oend) return false;
        *op++ = static_cast<uint8_t>(len);
        return true;
    };

    const uint8_t* anchor = src;
    const uint8_t* const iend = src + src_size;

    if (src_size >= kMfLimit) {
        std::array<uint32_t, kHashSize> htab{};
        const uint8_t* const mflimit = iend - kMfLimit;
        const uint8_t* const matchlimit = iend - kLastLiterals;

        auto hash4 = [](const uint8_t* p) noexcept -> uint32_t {
            return (load_u32_le(p) * 2654435761u) >> (32 - kHashLog);
        };

        const uint8_t* ip = src + 1;
        htab[hash4(src)] = 0u;

        while (ip <= mflimit) {
            // Find match with adaptive skip step over incompressible spans
            const uint8_t* ref = nullptr;
            uint32_t step = 1u;
            uint32_t search_miss = 1u << 6;
            for (;;) {
                const uint32_t h = hash4(ip);
                const uint32_t cur_pos = static_cast<uint32_t>(ip - src);
                const uint32_t prev_pos = htab[h];
                htab[h] = cur_pos;
                const uint32_t dist = cur_pos - prev_pos;
                if (dist > 0u && dist <= kMaxDist &&
                    load_u32_le(src + prev_pos) == load_u32_le(ip)) {
                    ref = src + prev_pos;
                    break;
                }
                ip += step;
                if (ip > mflimit) goto emit_tail;
                step = search_miss++ >> 6;
            }

            // Catch up backwards if bytes before ip also match
            while (ip > anchor && ref > src && ip[-1] == ref[-1]) {
                --ip;
                --ref;
            }

            // Emit token + literal length + literals
            const size_t lit_len = static_cast<size_t>(ip - anchor);
            if (op >= oend) return 0u;
            uint8_t* token = op++;
            if (lit_len >= 15u) {
                *token = 0xF0u;
                if (!emit_len(lit_len - 15u)) return 0u;
            } else {
                *token = static_cast<uint8_t>(lit_len << 4u);
            }
            if (static_cast<size_t>(oend - op) < lit_len + 2u) return 0u;
            if (lit_len > 0u) {
                std::memcpy(op, anchor, lit_len);
                op += lit_len;
            }

            // Encode match loop (consecutive matches without rescanning)
            for (;;) {
                const uint16_t offset = static_cast<uint16_t>(ip - ref);
                store_u16_le(op, offset);
                op += 2;

                // Extend match length
                ip += kMinMatch;
                ref += kMinMatch;
                const uint8_t* const mstart = ip;
                while (ip + 8u <= matchlimit && load_u64_le(ip) == load_u64_le(ref)) {
                    ip += 8u;
                    ref += 8u;
                }
                while (ip < matchlimit && *ip == *ref) {
                    ++ip;
                    ++ref;
                }
                const size_t mlen_extra = static_cast<size_t>(ip - mstart);
                if (mlen_extra >= 15u) {
                    *token |= 0x0Fu;
                    if (!emit_len(mlen_extra - 15u)) return 0u;
                } else {
                    *token |= static_cast<uint8_t>(mlen_extra);
                }

                anchor = ip;
                if (ip > mflimit) goto emit_tail;

                // Update hash at ip - 2
                htab[hash4(ip - 2)] = static_cast<uint32_t>((ip - 2) - src);

                // Check immediate next match (zero literals between matches)
                const uint32_t h = hash4(ip);
                const uint32_t cur_pos = static_cast<uint32_t>(ip - src);
                const uint32_t prev_pos = htab[h];
                htab[h] = cur_pos;
                const uint32_t dist = cur_pos - prev_pos;
                if (dist > 0u && dist <= kMaxDist &&
                    load_u32_le(src + prev_pos) == load_u32_le(ip)) {
                    ref = src + prev_pos;
                    if (static_cast<size_t>(oend - op) < 3u) return 0u;
                    token = op++;
                    *token = 0u;
                    continue;
                }
                ++ip;
                break;
            }
        }
    }

emit_tail:
    const size_t last_lit = static_cast<size_t>(iend - anchor);
    if (op >= oend) return 0u;
    uint8_t* const tok = op++;
    if (last_lit >= 15u) {
        *tok = 0xF0u;
        if (!emit_len(last_lit - 15u)) return 0u;
    } else {
        *tok = static_cast<uint8_t>(last_lit << 4u);
    }
    if (static_cast<size_t>(oend - op) < last_lit) return 0u;
    if (last_lit > 0u) {
        std::memcpy(op, anchor, last_lit);
        op += last_lit;
    }
    return static_cast<size_t>(op - dst);
}

// Strict bounds-checked LZ4 block decoder. Returns true iff input decodes cleanly into
// exact_dst_size bytes (with zero unread trailing input bytes).
inline bool lz4_decompress_block(const uint8_t* src, size_t src_size,
                                 uint8_t* dst, size_t exact_dst_size) noexcept {
    if (exact_dst_size == 0u) return src_size == 0u;
    if (!src || !dst || src_size == 0u) return false;

    const uint8_t* ip = src;
    const uint8_t* const iend = src + src_size;
    uint8_t* op = dst;
    uint8_t* const oend = dst + exact_dst_size;

    while (ip < iend) {
        const uint8_t token = *ip++;
        size_t lit_len = static_cast<size_t>(token >> 4u);
        if (lit_len == 15u) {
            uint8_t s = 0;
            do {
                if (ip >= iend) return false;
                s = *ip++;
                if (lit_len > exact_dst_size) return false;
                lit_len += s;
            } while (s == 255u);
        }
        if (lit_len > static_cast<size_t>(iend - ip) ||
            lit_len > static_cast<size_t>(oend - op)) {
            return false;
        }
        if (lit_len > 0u) {
            std::memcpy(op, ip, lit_len);
            ip += lit_len;
            op += lit_len;
        }
        if (ip == iend) {
            return op == oend;
        }

        if (static_cast<size_t>(iend - ip) < 2u) return false;
        const size_t offset = read_u16_le(ip);
        ip += 2u;
        if (offset == 0u || offset > static_cast<size_t>(op - dst)) return false;

        size_t match_len = static_cast<size_t>(token & 0x0Fu) + 4u;
        if ((token & 0x0Fu) == 15u) {
            uint8_t s = 0;
            do {
                if (ip >= iend) return false;
                s = *ip++;
                if (match_len > exact_dst_size) return false;
                match_len += s;
            } while (s == 255u);
        }
        if (match_len > static_cast<size_t>(oend - op)) return false;

        const uint8_t* match = op - offset;
        if (offset >= match_len) {
            std::memcpy(op, match, match_len);
            op += match_len;
        } else if (offset >= 8u) {
            size_t rem = match_len;
            while (rem >= 8u) {
                std::memcpy(op, match, 8u);
                op += 8u;
                match += 8u;
                rem -= 8u;
            }
            while (rem > 0u) {
                *op++ = *match++;
                --rem;
            }
        } else {
            for (size_t k = 0; k < match_len; ++k) {
                *op++ = *match++;
            }
        }
    }
    return op == oend;
}

// ---------------------------------------------------------------------------
// 4. Fast Length-Limited Canonical Huffman (max 11-bit codes, 4 KiB L1 LUT)
//    Ideal for byte-shuffled neural exponent planes (FP16/BF16/FP32) & FP8 KV.
// ---------------------------------------------------------------------------

static constexpr uint8_t kHuffMaxBits = 11u;
static constexpr size_t kHuffLutSize = 1u << kHuffMaxBits; // 2048 entries (4 KiB, fits in L1D)
static constexpr size_t kHuffHeaderBytes = 1u + 128u;      // 1B max_len + 256 packed 4-bit lengths

// Compute canonical Huffman code lengths <= kHuffMaxBits from symbol frequencies.
// Returns max code length (0 if <=1 active symbol, 1..kHuffMaxBits otherwise).
inline uint8_t huff_build_lengths(const uint32_t freq[256], uint8_t lengths[256], uint8_t& single_sym) noexcept {
    std::memset(lengths, 0, 256);
    single_sym = 0u;
    int active[256];
    int n_act = 0;
    for (int s = 0; s < 256; ++s) {
        if (freq[s] > 0u) active[n_act++] = s;
    }
    if (n_act == 0) return 0u;
    if (n_act == 1) {
        single_sym = static_cast<uint8_t>(active[0]);
        return 0u;
    }

    // Build standard Huffman tree (at most 511 nodes)
    struct Node {
        uint64_t weight;
        int16_t left;
        int16_t right;
    };
    Node nodes[512];
    int heap[256];
    int heap_sz = 0;

    auto heap_push = [&](int idx) noexcept {
        int i = heap_sz++;
        heap[i] = idx;
        while (i > 0) {
            int p = (i - 1) >> 1;
            if (nodes[heap[p]].weight <= nodes[heap[i]].weight) break;
            std::swap(heap[p], heap[i]);
            i = p;
        }
    };
    auto heap_pop = [&]() noexcept -> int {
        int top = heap[0];
        heap[0] = heap[--heap_sz];
        int i = 0;
        for (;;) {
            int l = (i << 1) + 1;
            int r = l + 1;
            int best = i;
            if (l < heap_sz && nodes[heap[l]].weight < nodes[heap[best]].weight) best = l;
            if (r < heap_sz && nodes[heap[r]].weight < nodes[heap[best]].weight) best = r;
            if (best == i) break;
            std::swap(heap[i], heap[best]);
            i = best;
        }
        return top;
    };

    int n_nodes = 0;
    for (int i = 0; i < n_act; ++i) {
        nodes[n_nodes] = {freq[active[i]], static_cast<int16_t>(active[i]), -1};
        heap_push(n_nodes++);
    }
    while (heap_sz > 1) {
        int a = heap_pop();
        int b = heap_pop();
        nodes[n_nodes] = {nodes[a].weight + nodes[b].weight, static_cast<int16_t>(a), static_cast<int16_t>(b)};
        heap_push(n_nodes++);
    }
    int root = heap[0];

    // Compute depths via iterative stack
    uint8_t depth[512]{};
    int stk[512];
    int sp = 0;
    stk[sp++] = root;
    depth[root] = 0u;
    uint8_t max_d = 0u;
    while (sp > 0) {
        int u = stk[--sp];
        if (nodes[u].right < 0) {
            uint8_t d = depth[u] == 0u ? 1u : depth[u];
            lengths[nodes[u].left] = d;
            if (d > max_d) max_d = d;
        } else {
            int l = nodes[u].left;
            int r = nodes[u].right;
            depth[l] = static_cast<uint8_t>(depth[u] + 1u);
            depth[r] = static_cast<uint8_t>(depth[u] + 1u);
            stk[sp++] = l;
            stk[sp++] = r;
        }
    }

    // Clamp depths > kHuffMaxBits and rebalance Kraft sum to <= 2^kHuffMaxBits
    if (max_d > kHuffMaxBits) {
        for (int i = 0; i < n_act; ++i) {
            if (lengths[active[i]] > kHuffMaxBits) lengths[active[i]] = kHuffMaxBits;
        }
        // Sort active symbols by (length asc, freq desc) so we lengthen the least-frequent shortest codes
        std::sort(active, active + n_act, [&](int a, int b) {
            if (lengths[a] != lengths[b]) return lengths[a] < lengths[b];
            return freq[a] > freq[b];
        });
        constexpr uint32_t kKraftBudget = 1u << kHuffMaxBits;
        auto kraft_sum = [&]() noexcept -> uint32_t {
            uint32_t sum = 0u;
            for (int i = 0; i < n_act; ++i) sum += (1u << (kHuffMaxBits - lengths[active[i]]));
            return sum;
        };
        uint32_t ksum = kraft_sum();
        // Reduce oversubscription by incrementing lengths from longest<kHuffMaxBits downward
        while (ksum > kKraftBudget) {
            bool moved = false;
            for (int i = n_act - 1; i >= 0; --i) {
                uint8_t& l = lengths[active[i]];
                if (l < kHuffMaxBits) {
                    ksum -= (1u << (kHuffMaxBits - l - 1u));
                    ++l;
                    moved = true;
                    if (ksum <= kKraftBudget) break;
                }
            }
            if (!moved) break;
        }
        // Fill any remaining slack by shortening the highest-frequency symbols
        while (ksum < kKraftBudget) {
            bool moved = false;
            for (int i = 0; i < n_act; ++i) {
                uint8_t& l = lengths[active[i]];
                if (l > 1u) {
                    uint32_t delta = 1u << (kHuffMaxBits - l);
                    if (ksum + delta <= kKraftBudget) {
                        ksum += delta;
                        --l;
                        moved = true;
                        break;
                    }
                }
            }
            if (!moved) break;
        }
        max_d = 0u;
        for (int i = 0; i < n_act; ++i) {
            if (lengths[active[i]] > max_d) max_d = lengths[active[i]];
        }
    }
    return max_d;
}

inline uint16_t bit_reverse_n(uint16_t v, uint8_t n) noexcept {
    uint16_t r = 0u;
    for (uint8_t i = 0; i < n; ++i) {
        r = static_cast<uint16_t>((r << 1u) | (v & 1u));
        v >>= 1u;
    }
    return r;
}

inline bool huff_build_canonical_codes(const uint8_t lengths[256], uint8_t max_len,
                                       uint16_t rev_codes[256]) noexcept {
    if (max_len == 0u || max_len > kHuffMaxBits) return false;
    uint32_t bl_count[kHuffMaxBits + 1]{};
    for (int s = 0; s < 256; ++s) {
        if (lengths[s] > max_len) return false;
        if (lengths[s] > 0u) ++bl_count[lengths[s]];
    }
    // Validate Kraft inequality <= 2^max_len
    uint32_t kraft = 0u;
    uint32_t next_code[kHuffMaxBits + 1]{};
    uint32_t code = 0u;
    for (uint8_t bits = 1u; bits <= max_len; ++bits) {
        code = (code + bl_count[bits - 1u]) << 1u;
        next_code[bits] = code;
        kraft += bl_count[bits] << (max_len - bits);
    }
    if (kraft == 0u || kraft > (1u << max_len)) return false;

    for (int s = 0; s < 256; ++s) {
        uint8_t len = lengths[s];
        if (len > 0u) {
            uint16_t c = static_cast<uint16_t>(next_code[len]++);
            rev_codes[s] = bit_reverse_n(c, len);
        } else {
            rev_codes[s] = 0u;
        }
    }
    return true;
}

// Compress a block with canonical Huffman (max 11-bit). Returns compressed bytes (0 if failed/overflow).
inline size_t huff_compress_block(const uint8_t* src, size_t src_size,
                                  uint8_t* dst, size_t dst_cap,
                                  const uint32_t* precomputed_freq = nullptr) noexcept {
    if (src_size == 0u || !src || !dst) return 0u;
    uint32_t local_freq[256]{};
    const uint32_t* freq = precomputed_freq;
    if (!freq) {
        for (size_t i = 0; i < src_size; ++i) ++local_freq[src[i]];
        freq = local_freq;
    }

    uint8_t lengths[256];
    uint8_t single_sym = 0u;
    uint8_t max_len = huff_build_lengths(freq, lengths, single_sym);
    if (max_len == 0u) {
        // Single-symbol constant plane: 2-byte encoding [0, sym]
        if (dst_cap < 2u) return 0u;
        dst[0] = 0u;
        dst[1] = single_sym;
        return 2u;
    }

    uint16_t rev_codes[256];
    if (!huff_build_canonical_codes(lengths, max_len, rev_codes)) return 0u;
    if (dst_cap < kHuffHeaderBytes + 8u) return 0u;

    dst[0] = max_len;
    for (int i = 0; i < 128; ++i) {
        dst[1 + i] = static_cast<uint8_t>((lengths[2 * i] & 0x0Fu) | ((lengths[2 * i + 1] & 0x0Fu) << 4u));
    }

    uint8_t* op = dst + kHuffHeaderBytes;
    uint8_t* const oend = dst + dst_cap;
    uint64_t bitbuf = 0u;
    int bitcnt = 0;

    for (size_t i = 0; i < src_size; ++i) {
        const uint8_t sym = src[i];
        const uint8_t len = lengths[sym];
        bitbuf |= static_cast<uint64_t>(rev_codes[sym]) << bitcnt;
        bitcnt += len;
        if (bitcnt >= 32) {
            if (static_cast<size_t>(oend - op) < 4u) return 0u;
            store_u32_le(op, static_cast<uint32_t>(bitbuf));
            op += 4u;
            bitbuf >>= 32u;
            bitcnt -= 32;
        }
    }
    while (bitcnt > 0) {
        if (op >= oend) return 0u;
        *op++ = static_cast<uint8_t>(bitbuf & 0xFFu);
        bitbuf >>= 8u;
        bitcnt -= 8;
    }
    return static_cast<size_t>(op - dst);
}

// Strict bounds-checked canonical Huffman decoder using 2048-entry L1 LUT.
inline bool huff_decompress_block(const uint8_t* src, size_t src_size,
                                  uint8_t* dst, size_t exact_dst_size) noexcept {
    if (exact_dst_size == 0u) return src_size == 0u;
    if (!src || !dst || src_size < 2u) return false;

    const uint8_t max_len = src[0];
    if (max_len == 0u) {
        if (src_size != 2u) return false;
        std::memset(dst, src[1], exact_dst_size);
        return true;
    }
    if (max_len > kHuffMaxBits || src_size < kHuffHeaderBytes) return false;

    uint8_t lengths[256];
    for (int i = 0; i < 128; ++i) {
        const uint8_t packed = src[1 + i];
        lengths[2 * i] = packed & 0x0Fu;
        lengths[2 * i + 1] = packed >> 4u;
    }
    uint16_t rev_codes[256];
    if (!huff_build_canonical_codes(lengths, max_len, rev_codes)) return false;

    // Build direct LUT of size 2^max_len: entry = (len << 8) | sym
    const size_t lut_size = static_cast<size_t>(1u) << max_len;
    const uint64_t lut_mask = static_cast<uint64_t>(lut_size - 1u);
    uint16_t lut[kHuffLutSize]{};
    for (int s = 0; s < 256; ++s) {
        const uint8_t len = lengths[s];
        if (len == 0u) continue;
        const uint16_t entry = static_cast<uint16_t>((static_cast<uint16_t>(len) << 8u) | static_cast<uint16_t>(s));
        const size_t step = static_cast<size_t>(1u) << len;
        for (size_t idx = rev_codes[s]; idx < lut_size; idx += step) {
            lut[idx] = entry;
        }
    }

    const uint8_t* ip = src + kHuffHeaderBytes;
    const uint8_t* const iend = src + src_size;
    uint64_t bitbuf = 0u;
    int bitcnt = 0;

    // Fast loop: refill 32 bits when bitcnt < 32 while >= 4 bytes remain
    size_t i = 0u;
    while (i + 2u <= exact_dst_size && static_cast<size_t>(iend - ip) >= 4u) {
        if (bitcnt <= 32) {
            bitbuf |= static_cast<uint64_t>(read_u32_le(ip)) << bitcnt;
            ip += 4u;
            bitcnt += 32;
        }
        const uint16_t e0 = lut[bitbuf & lut_mask];
        const int l0 = e0 >> 8u;
        if (l0 == 0 || l0 > bitcnt) return false;
        dst[i] = static_cast<uint8_t>(e0 & 0xFFu);
        bitbuf >>= l0;
        bitcnt -= l0;

        const uint16_t e1 = lut[bitbuf & lut_mask];
        const int l1 = e1 >> 8u;
        if (l1 == 0 || l1 > bitcnt) return false;
        dst[i + 1u] = static_cast<uint8_t>(e1 & 0xFFu);
        bitbuf >>= l1;
        bitcnt -= l1;
        i += 2u;
    }

    // Safe tail loop
    for (; i < exact_dst_size; ++i) {
        while (bitcnt < static_cast<int>(max_len) && ip < iend) {
            bitbuf |= static_cast<uint64_t>(*ip++) << bitcnt;
            bitcnt += 8;
        }
        const uint16_t e = lut[bitbuf & lut_mask];
        const int len = e >> 8u;
        if (len == 0 || len > bitcnt) return false;
        dst[i] = static_cast<uint8_t>(e & 0xFFu);
        bitbuf >>= len;
        bitcnt -= len;
    }
    // Reject unread trailing bytes beyond byte-alignment padding (< 8 unused bits)
    if (ip != iend || bitcnt >= 8) return false;
    return true;
}

// ---------------------------------------------------------------------------
// 5. Multi-threaded chunked Per-Plane Adaptive (RAW | LZ4 | HUFF11) container ("WGL4")
//    v1: whole-chunk LZ4 + optional byte-shuffle
//    v2: ZipNN-style per-plane adaptive RAW | LZ4 | HUFF11 (compresses FP16/BF16
//        exponent planes with Huffman while bypassing incompressible mantissas at memcpy speed!)
// ---------------------------------------------------------------------------

static constexpr size_t kChunkedHeaderBytes = 24u;
static constexpr uint32_t kDefaultChunkBytes = 256u * 1024u;
static constexpr uint32_t kMinChunkBytes = 1024u;
static constexpr uint32_t kMaxChunkBytes = 4u * 1024u * 1024u;
static constexpr uint32_t kChunkRawFlag = 0x80000000u;
static constexpr uint8_t kPlaneModeRaw = 0u;
static constexpr uint8_t kPlaneModeLz4 = 1u;
static constexpr uint8_t kPlaneModeHuff = 2u;

inline bool chunked_lz4_compress(const uint8_t* src, size_t src_size,
                                 std::vector<uint8_t>& out,
                                 uint8_t stride = 1u,
                                 uint32_t chunk_bytes = kDefaultChunkBytes,
                                 int max_threads = 4) {
    if (stride != 1u && stride != 2u && stride != 4u) stride = 1u;
    chunk_bytes = std::clamp(chunk_bytes, kMinChunkBytes, kMaxChunkBytes);
    if (src_size == 0u) {
        out.assign(kChunkedHeaderBytes, 0u);
        out[0] = 'W'; out[1] = 'G'; out[2] = 'L'; out[3] = '4';
        out[4] = 2u;
        out[5] = stride;
        store_u32_le(out.data() + 8u, chunk_bytes);
        store_u32_le(out.data() + 12u, 0u);
        store_u64_le(out.data() + 16u, 0u);
        return true;
    }
    if (!src) return false;

    const uint64_t num_chunks_u64 = (static_cast<uint64_t>(src_size) + chunk_bytes - 1u) / chunk_bytes;
    if (num_chunks_u64 == 0u || num_chunks_u64 > (1ULL << 26)) return false;
    const size_t num_chunks = static_cast<size_t>(num_chunks_u64);

    std::vector<std::vector<uint8_t>> chunks(num_chunks);
    std::vector<uint32_t> descs(num_chunks, 0u);

    auto compress_one = [&](size_t ci, std::vector<uint8_t>& shuf_tmp,
                            std::vector<uint8_t>& lz4_tmp, std::vector<uint8_t>& huff_tmp) {
        const size_t off = ci * static_cast<size_t>(chunk_bytes);
        const size_t clen = std::min<size_t>(chunk_bytes, src_size - off);
        const uint8_t* raw_ptr = src + off;

        const size_t n_planes = (stride > 1u && clen >= stride) ? static_cast<size_t>(stride) : 1u;
        const size_t elems = (n_planes > 1u) ? (clen / n_planes) : clen;
        const size_t tail_bytes = (n_planes > 1u) ? (clen - elems * n_planes) : 0u;

        const uint8_t* base_ptr = raw_ptr;
        if (n_planes > 1u) {
            if (shuf_tmp.size() < clen) shuf_tmp.resize(clen);
            byte_shuffle(raw_ptr, shuf_tmp.data(), clen, static_cast<uint8_t>(n_planes));
            base_ptr = shuf_tmp.data();
        }

        // Per-plane adaptive compression: pick smallest of RAW, LZ4, HUFF11
        std::array<uint8_t, 4> p_modes{};
        std::array<std::vector<uint8_t>, 4> p_bufs;
        size_t total_plane_bytes = 1u + n_planes * 4u + tail_bytes;

        for (size_t p = 0; p < n_planes; ++p) {
            const uint8_t* psrc = base_ptr + p * elems;
            const size_t plen = elems;
            const size_t max_keep = plen - (plen >> 5u); // require >= ~3% savings

            // Quick histogram to decide whether Huffman is worthwhile (skips random mantissa planes!)
            uint32_t freq[256]{};
            for (size_t i = 0; i < plen; ++i) ++freq[psrc[i]];
            int active_syms = 0;
            uint32_t max_freq = 0u;
            uint64_t approx_bits = 0u;
            // Fast integer log2 entropy proxy: only need to detect >5% compressibility
            for (int s = 0; s < 256; ++s) {
                if (freq[s] > 0u) {
                    ++active_syms;
                    if (freq[s] > max_freq) max_freq = freq[s];
                    // ceil(log2(plen / freq[s]))
                    uint32_t ratio = static_cast<uint32_t>((plen + freq[s] - 1u) / freq[s]);
                    unsigned bits = 0u;
                    while ((1u << bits) < ratio && bits < 16u) ++bits;
                    approx_bits += static_cast<uint64_t>(freq[s]) * bits;
                }
            }
            const bool huff_likely = (active_syms <= 1) || ((approx_bits >> 3u) + kHuffHeaderBytes < max_keep);

            uint8_t best_mode = kPlaneModeRaw;
            size_t best_sz = plen;
            const uint8_t* best_ptr = psrc;

            // Try Huffman when symbol distribution is skewed
            size_t hsz = 0u;
            if (huff_likely) {
                const size_t hcap = plen + kHuffHeaderBytes + 16u;
                if (huff_tmp.size() < hcap) huff_tmp.resize(hcap);
                hsz = huff_compress_block(psrc, plen, huff_tmp.data(), hcap, freq);
                if (hsz > 0u && hsz < max_keep && hsz < best_sz) {
                    best_mode = kPlaneModeHuff;
                    best_sz = hsz;
                    best_ptr = huff_tmp.data();
                }
            }

            // Try LZ4 when Huffman didn't already win cleanly OR when strong runs exist (max_freq > 12.5%)
            const bool lz4_worth = (best_mode == kPlaneModeRaw && (n_planes == 1u || max_freq * 64u > plen)) ||
                                   (max_freq * 8u > plen);
            if (lz4_worth) {
                const size_t lcap = lz4_compress_bound(plen);
                if (lz4_tmp.size() < lcap) lz4_tmp.resize(lcap);
                const size_t lsz = lz4_compress_block(psrc, plen, lz4_tmp.data(), lcap);
                if (lsz > 0u && lsz < max_keep && lsz < best_sz) {
                    best_mode = kPlaneModeLz4;
                    best_sz = lsz;
                    best_ptr = lz4_tmp.data();
                }
            }

            p_modes[p] = best_mode;
            p_bufs[p].assign(best_ptr, best_ptr + best_sz);
            total_plane_bytes += best_sz;
        }

        // Only keep chunk encoded if combined planes beat raw by >= ~3%
        const size_t chunk_keep = clen - (clen >> 5u);
        if (total_plane_bytes < chunk_keep) {
            std::vector<uint8_t>& out_c = chunks[ci];
            out_c.resize(total_plane_bytes);
            uint8_t modes_byte = 0u;
            for (size_t p = 0; p < n_planes; ++p) {
                modes_byte |= static_cast<uint8_t>((p_modes[p] & 0x03u) << (p * 2u));
            }
            out_c[0] = modes_byte;
            uint8_t* wp = out_c.data() + 1u;
            for (size_t p = 0; p < n_planes; ++p) {
                store_u32_le(wp, static_cast<uint32_t>(p_bufs[p].size()));
                wp += 4u;
            }
            for (size_t p = 0; p < n_planes; ++p) {
                std::memcpy(wp, p_bufs[p].data(), p_bufs[p].size());
                wp += p_bufs[p].size();
            }
            if (tail_bytes > 0u) {
                std::memcpy(wp, base_ptr + elems * n_planes, tail_bytes);
            }
            descs[ci] = static_cast<uint32_t>(total_plane_bytes);
        } else {
            chunks[ci].assign(raw_ptr, raw_ptr + clen);
            descs[ci] = static_cast<uint32_t>(clen) | kChunkRawFlag;
        }
    };

    const int n_threads = (num_chunks >= 4u && max_threads > 1)
        ? std::min<int>(max_threads, static_cast<int>(num_chunks))
        : 1;

    if (n_threads <= 1) {
        std::vector<uint8_t> shuf_tmp, lz4_tmp, huff_tmp;
        for (size_t ci = 0; ci < num_chunks; ++ci) {
            compress_one(ci, shuf_tmp, lz4_tmp, huff_tmp);
        }
    } else {
        std::atomic<size_t> next_ci{0u};
        auto worker = [&]() {
            std::vector<uint8_t> shuf_tmp, lz4_tmp, huff_tmp;
            for (;;) {
                const size_t ci = next_ci.fetch_add(1u, std::memory_order_relaxed);
                if (ci >= num_chunks) break;
                compress_one(ci, shuf_tmp, lz4_tmp, huff_tmp);
            }
        };
        std::vector<std::thread> threads;
        threads.reserve(static_cast<size_t>(n_threads - 1));
        for (int t = 1; t < n_threads; ++t) {
            try {
                threads.emplace_back(worker);
            } catch (...) {
                break;
            }
        }
        worker();
        for (auto& th : threads) th.join();
    }

    size_t total_out = kChunkedHeaderBytes + num_chunks * sizeof(uint32_t);
    for (size_t ci = 0; ci < num_chunks; ++ci) {
        total_out += chunks[ci].size();
    }
    out.resize(total_out);
    out[0] = 'W'; out[1] = 'G'; out[2] = 'L'; out[3] = '4';
    out[4] = 2u;
    out[5] = stride;
    out[6] = 0u;
    out[7] = 0u;
    store_u32_le(out.data() + 8u, chunk_bytes);
    store_u32_le(out.data() + 12u, static_cast<uint32_t>(num_chunks));
    store_u64_le(out.data() + 16u, static_cast<uint64_t>(src_size));

    uint8_t* p = out.data() + kChunkedHeaderBytes;
    for (size_t ci = 0; ci < num_chunks; ++ci) {
        store_u32_le(p, descs[ci]);
        p += 4u;
    }
    for (size_t ci = 0; ci < num_chunks; ++ci) {
        if (!chunks[ci].empty()) {
            std::memcpy(p, chunks[ci].data(), chunks[ci].size());
            p += chunks[ci].size();
        }
    }
    return true;
}

inline bool chunked_lz4_decompress(const uint8_t* src, size_t src_size,
                                   std::vector<uint8_t>& dst,
                                   size_t max_out_bytes,
                                   int max_threads = 4) {
    if (!src || src_size < kChunkedHeaderBytes) return false;
    if (src[0] != 'W' || src[1] != 'G' || src[2] != 'L' || src[3] != '4') return false;
    const uint8_t ver = src[4];
    if (ver != 1u && ver != 2u) return false;
    const uint8_t stride = src[5];
    if (stride != 1u && stride != 2u && stride != 4u) return false;

    const uint32_t chunk_bytes = read_u32_le(src + 8u);
    const uint32_t num_chunks = read_u32_le(src + 12u);
    const uint64_t orig_size = read_u64_le(src + 16u);

    if (chunk_bytes < kMinChunkBytes || chunk_bytes > kMaxChunkBytes) return false;
    if (orig_size > static_cast<uint64_t>(max_out_bytes)) return false;

    if (orig_size == 0u) {
        if (num_chunks != 0u || src_size != kChunkedHeaderBytes) return false;
        dst.clear();
        return true;
    }

    const uint64_t expected_chunks = (orig_size + chunk_bytes - 1u) / chunk_bytes;
    if (expected_chunks != num_chunks) return false;

    const uint64_t table_bytes = static_cast<uint64_t>(num_chunks) * 4u;
    if (table_bytes > src_size - kChunkedHeaderBytes) return false;

    std::vector<uint32_t> descs(num_chunks);
    std::vector<size_t> src_offs(num_chunks);
    size_t cursor = kChunkedHeaderBytes + static_cast<size_t>(table_bytes);
    const uint8_t* tbl = src + kChunkedHeaderBytes;

    for (size_t ci = 0; ci < num_chunks; ++ci) {
        const uint32_t d = read_u32_le(tbl + ci * 4u);
        const bool is_raw = (d & kChunkRawFlag) != 0u;
        const size_t clen = static_cast<size_t>(d & ~kChunkRawFlag);
        const size_t orig_clen = static_cast<size_t>(
            std::min<uint64_t>(chunk_bytes, orig_size - static_cast<uint64_t>(ci) * chunk_bytes));
        if (clen == 0u || clen > src_size - cursor) return false;
        if (is_raw && clen != orig_clen) return false;
        descs[ci] = d;
        src_offs[ci] = cursor;
        cursor += clen;
    }
    if (cursor != src_size) return false;

    dst.resize(static_cast<size_t>(orig_size));
    std::atomic<bool> ok{true};

    auto decompress_one = [&](size_t ci, std::vector<uint8_t>& tmp) {
        if (!ok.load(std::memory_order_relaxed)) return;
        const uint32_t d = descs[ci];
        const bool is_raw = (d & kChunkRawFlag) != 0u;
        const size_t clen = static_cast<size_t>(d & ~kChunkRawFlag);
        const size_t dst_off = ci * static_cast<size_t>(chunk_bytes);
        const size_t orig_clen = static_cast<size_t>(
            std::min<uint64_t>(chunk_bytes, orig_size - dst_off));
        const uint8_t* in_ptr = src + src_offs[ci];
        uint8_t* out_ptr = dst.data() + dst_off;

        if (is_raw) {
            std::memcpy(out_ptr, in_ptr, orig_clen);
            return;
        }
        if (ver == 1u) {
            if (stride == 1u) {
                if (!lz4_decompress_block(in_ptr, clen, out_ptr, orig_clen)) {
                    ok.store(false, std::memory_order_relaxed);
                }
            } else {
                if (tmp.size() < orig_clen) tmp.resize(orig_clen);
                if (!lz4_decompress_block(in_ptr, clen, tmp.data(), orig_clen)) {
                    ok.store(false, std::memory_order_relaxed);
                    return;
                }
                byte_unshuffle(tmp.data(), out_ptr, orig_clen, stride);
            }
            return;
        }

        // v2: per-plane adaptive RAW | LZ4 | HUFF11
        const size_t n_planes = (stride > 1u && orig_clen >= stride) ? static_cast<size_t>(stride) : 1u;
        const size_t elems = (n_planes > 1u) ? (orig_clen / n_planes) : orig_clen;
        const size_t tail_bytes = (n_planes > 1u) ? (orig_clen - elems * n_planes) : 0u;
        const size_t hdr_sz = 1u + n_planes * 4u;
        if (clen < hdr_sz + tail_bytes) {
            ok.store(false, std::memory_order_relaxed);
            return;
        }
        const uint8_t modes_byte = in_ptr[0];
        std::array<size_t, 4> p_sizes{};
        size_t sum_p = 0u;
        for (size_t p = 0; p < n_planes; ++p) {
            p_sizes[p] = read_u32_le(in_ptr + 1u + p * 4u);
            if (p_sizes[p] > clen - hdr_sz - tail_bytes - sum_p) {
                ok.store(false, std::memory_order_relaxed);
                return;
            }
            sum_p += p_sizes[p];
        }
        if (hdr_sz + sum_p + tail_bytes != clen) {
            ok.store(false, std::memory_order_relaxed);
            return;
        }

        uint8_t* plane_dst = out_ptr;
        if (n_planes > 1u) {
            if (tmp.size() < orig_clen) tmp.resize(orig_clen);
            plane_dst = tmp.data();
        }

        const uint8_t* rp = in_ptr + hdr_sz;
        for (size_t p = 0; p < n_planes; ++p) {
            const uint8_t mode = (modes_byte >> (p * 2u)) & 0x03u;
            uint8_t* pd = plane_dst + p * elems;
            const size_t psz = p_sizes[p];
            bool p_ok = false;
            if (mode == kPlaneModeRaw) {
                p_ok = (psz == elems);
                if (p_ok) std::memcpy(pd, rp, elems);
            } else if (mode == kPlaneModeLz4) {
                p_ok = lz4_decompress_block(rp, psz, pd, elems);
            } else if (mode == kPlaneModeHuff) {
                p_ok = huff_decompress_block(rp, psz, pd, elems);
            }
            if (!p_ok) {
                ok.store(false, std::memory_order_relaxed);
                return;
            }
            rp += psz;
        }
        if (tail_bytes > 0u) {
            std::memcpy(plane_dst + elems * n_planes, rp, tail_bytes);
        }
        if (n_planes > 1u) {
            byte_unshuffle(plane_dst, out_ptr, orig_clen, static_cast<uint8_t>(n_planes));
        }
    };

    const int n_threads = (num_chunks >= 4u && max_threads > 1)
        ? std::min<int>(max_threads, static_cast<int>(num_chunks))
        : 1;

    if (n_threads <= 1) {
        std::vector<uint8_t> tmp;
        for (size_t ci = 0; ci < num_chunks; ++ci) {
            decompress_one(ci, tmp);
        }
    } else {
        std::atomic<size_t> next_ci{0u};
        auto worker = [&]() {
            std::vector<uint8_t> tmp;
            for (;;) {
                const size_t ci = next_ci.fetch_add(1u, std::memory_order_relaxed);
                if (ci >= num_chunks || !ok.load(std::memory_order_relaxed)) break;
                decompress_one(ci, tmp);
            }
        };
        std::vector<std::thread> threads;
        threads.reserve(static_cast<size_t>(n_threads - 1));
        for (int t = 1; t < n_threads; ++t) {
            try {
                threads.emplace_back(worker);
            } catch (...) {
                break;
            }
        }
        worker();
        for (auto& th : threads) th.join();
    }

    if (!ok.load(std::memory_order_relaxed)) {
        dst.clear();
        return false;
    }
    return true;
}

} // namespace ink::fast_compress
