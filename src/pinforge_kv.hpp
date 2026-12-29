#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace ink {

inline constexpr uint32_t kPinForgeHeadDim = 128u;
inline constexpr uint32_t kPinForgeBlockTokens = 64u;
inline constexpr uint32_t kPinForgePackedBytesPerTokHead = 32u;
inline constexpr uint32_t kPinForgeScaleBytesPerTokHead = 2u;
inline constexpr uint32_t kPinForgeBytesPerTokHead =
    kPinForgePackedBytesPerTokHead + kPinForgeScaleBytesPerTokHead;
inline constexpr uint32_t kPinForgeBytesPerTokHeadKv = 2u * kPinForgeBytesPerTokHead;
inline constexpr double kPinForgeEffectiveBpe = 2.125;

inline constexpr float kPinForgeInvSqrt128 = 0.08838834764831845f;
inline constexpr float kPinForgeAlpha1 = 0.9815988f;
inline constexpr float kPinForgeAlpha2 = 0.5288188f;
inline constexpr float kPinForgeLm2Centroids[4] = {
    -1.5104176f, -0.4527800f, 0.4527800f, 1.5104176f
};
inline constexpr float kPinForgeLm2Thresholds[3] = {
    -0.9815988f, 0.0f, 0.9815988f
};

inline constexpr float pinforge_sign(uint32_t d, uint32_t round) {
    uint32_t h = (d + round * 131u) * 0x9E3779B1u;
    h ^= h >> 15;
    h *= 0x85EBCA6Bu;
    h ^= h >> 13;
    return (h & 1u) ? 1.0f : -1.0f;
}

inline uint16_t pinforge_f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7F800000u) == 0x7F800000u) {
        return static_cast<uint16_t>(u >> 16);
    }
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

inline float pinforge_bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t pinforge_f32_to_f16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    uint32_t sign = (u >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant = (mant | 0x00800000u) >> (1 - exp);
        return static_cast<uint16_t>(sign | ((mant + 0x00001000u) >> 13));
    }
    if (exp >= 31) {
        if (exp == 31 && mant == 0u) return static_cast<uint16_t>(sign | 0x7C00u);
        return static_cast<uint16_t>(sign | 0x7BFFu);
    }
    uint32_t rounded = mant + 0x00001000u;
    if (rounded & 0x00800000u) {
        rounded = 0u;
        ++exp;
        if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (rounded >> 13));
}

inline float pinforge_f16_to_f32(uint16_t h) {
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t u = 0;
    if (exp == 0u) {
        if (mant == 0u) {
            u = sign;
        } else {
            exp = 1u;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            u = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        u = sign | 0x7F800000u | (mant << 13);
    } else {
        u = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline void pinforge_fwht128_inplace(float x[128]) {
    for (uint32_t len = 1u; len < 128u; len <<= 1) {
        uint32_t step = len << 1;
        for (uint32_t i = 0u; i < 128u; i += step) {
            for (uint32_t j = 0u; j < len; ++j) {
                float a = x[i + j];
                float b = x[i + j + len];
                x[i + j] = a + b;
                x[i + j + len] = a - b;
            }
        }
    }
    for (uint32_t i = 0u; i < 128u; ++i) {
        x[i] *= kPinForgeInvSqrt128;
    }
}

inline void pinforge_rotate128(const float in[128], float out[128]) {
    for (uint32_t d = 0u; d < 128u; ++d) {
        out[d] = in[d] * pinforge_sign(d, 0u);
    }
    pinforge_fwht128_inplace(out);
    for (uint32_t d = 0u; d < 128u; ++d) {
        out[d] *= pinforge_sign(d, 1u);
    }
    pinforge_fwht128_inplace(out);
}

inline void pinforge_unrotate128(const float in[128], float out[128]) {
    std::memcpy(out, in, 128u * sizeof(float));
    pinforge_fwht128_inplace(out);
    for (uint32_t d = 0u; d < 128u; ++d) {
        out[d] *= pinforge_sign(d, 1u);
    }
    pinforge_fwht128_inplace(out);
    for (uint32_t d = 0u; d < 128u; ++d) {
        out[d] *= pinforge_sign(d, 0u);
    }
}

inline void pinforge_compute_channel_mean_f16(const float* x, size_t n_tokens, uint16_t mu_f16[128]) {
    if (n_tokens == 0u || x == nullptr) {
        std::memset(mu_f16, 0, 128u * sizeof(uint16_t));
        return;
    }
    double sum[128] = {};
    for (size_t t = 0u; t < n_tokens; ++t) {
        const float* row = x + t * 128u;
        for (uint32_t d = 0u; d < 128u; ++d) {
            sum[d] += static_cast<double>(row[d]);
        }
    }
    const double inv_n = 1.0 / static_cast<double>(n_tokens);
    for (uint32_t d = 0u; d < 128u; ++d) {
        mu_f16[d] = pinforge_f32_to_f16(static_cast<float>(sum[d] * inv_n));
    }
}

inline void pinforge_encode_token_128(
    const float x[128],
    const uint16_t* mu_f16,
    uint8_t packed[32],
    uint16_t* scale_f16)
{
    float centered[128];
    if (mu_f16 != nullptr) {
        for (uint32_t d = 0u; d < 128u; ++d) {
            centered[d] = x[d] - pinforge_f16_to_f32(mu_f16[d]);
        }
    } else {
        std::memcpy(centered, x, 128u * sizeof(float));
    }

    float y[128];
    pinforge_rotate128(centered, y);

    float energy = 0.0f;
    for (uint32_t d = 0u; d < 128u; ++d) {
        energy += y[d] * y[d];
    }
    float sigma = std::sqrt(energy * (1.0f / 128.0f) + 1e-12f);
    float inv_sigma = 1.0f / sigma;

    float num = 0.0f;
    float den = 0.0f;
    for (uint32_t lane = 0u; lane < 32u; ++lane) {
        uint8_t b1_mask = 0u;
        uint8_t b2_mask = 0u;
        for (uint32_t j = 0u; j < 4u; ++j) {
            float v = y[lane * 4u + j];
            float vn = v * inv_sigma;
            uint32_t idx = 0u;
            if (vn >= kPinForgeLm2Thresholds[1]) {
                idx = (vn >= kPinForgeLm2Thresholds[2]) ? 3u : 2u;
            } else {
                idx = (vn >= kPinForgeLm2Thresholds[0]) ? 1u : 0u;
            }
            if (idx >= 2u) b1_mask |= static_cast<uint8_t>(1u << j);
            if ((idx & 1u) != 0u) b2_mask |= static_cast<uint8_t>(1u << j);
            float c = kPinForgeLm2Centroids[idx];
            num += v * c;
            den += c * c;
        }
        packed[lane] = static_cast<uint8_t>(b1_mask | (b2_mask << 4));
    }
    float s_star = (den > 1e-12f) ? (num / den) : 0.0f;
    *scale_f16 = pinforge_f32_to_f16(s_star);
}

inline void pinforge_decode_nolu_rotated_128(
    const uint8_t packed[32],
    uint16_t scale_f16,
    float out_rot[128])
{
    const float sc = pinforge_f16_to_f32(scale_f16);
    for (uint32_t lane = 0u; lane < 32u; ++lane) {
        const uint8_t pk = packed[lane];
        for (uint32_t j = 0u; j < 4u; ++j) {
            float b1 = (pk & (1u << j)) ? kPinForgeAlpha1 : -kPinForgeAlpha1;
            float b2 = (pk & (1u << (j + 4u))) ? kPinForgeAlpha2 : -kPinForgeAlpha2;
            out_rot[lane * 4u + j] = (b1 + b2) * sc;
        }
    }
}

inline void pinforge_decode_nolu_128(
    const uint8_t packed[32],
    uint16_t scale_f16,
    const uint16_t* mu_f16,
    float out[128])
{
    float rot[128];
    pinforge_decode_nolu_rotated_128(packed, scale_f16, rot);
    pinforge_unrotate128(rot, out);
    if (mu_f16 != nullptr) {
        for (uint32_t d = 0u; d < 128u; ++d) {
            out[d] += pinforge_f16_to_f32(mu_f16[d]);
        }
    }
}

inline float pinforge_dot_nolu_rotated_128(
    const float q_rot[128],
    const uint8_t k_packed[32],
    uint16_t k_scale_f16,
    float q_dot_mu_k)
{
    float acc = 0.0f;
    for (uint32_t lane = 0u; lane < 32u; ++lane) {
        const uint8_t pk = k_packed[lane];
        for (uint32_t j = 0u; j < 4u; ++j) {
            float b1 = (pk & (1u << j)) ? kPinForgeAlpha1 : -kPinForgeAlpha1;
            float b2 = (pk & (1u << (j + 4u))) ? kPinForgeAlpha2 : -kPinForgeAlpha2;
            acc += q_rot[lane * 4u + j] * (b1 + b2);
        }
    }
    return acc * pinforge_f16_to_f32(k_scale_f16) + q_dot_mu_k;
}

inline size_t pinforge_kv_block_bytes(int n_kv_heads, int head_dim = 128) {
    if (n_kv_heads <= 0 || head_dim <= 0) return 0u;
    size_t packed_per_tok_head = static_cast<size_t>(head_dim) / 4u;
    size_t bytes_per_tok_head_kv = 2u * (packed_per_tok_head + sizeof(uint16_t));
    return static_cast<size_t>(kPinForgeBlockTokens) * static_cast<size_t>(n_kv_heads) * bytes_per_tok_head_kv;
}

struct PinForgeKvBudget {
    size_t kv_packed_bytes = 0;
    size_t scale_bytes = 0;
    size_t mu_bytes = 0;
    size_t total_bytes = 0;
    double bytes_per_tok_head_kv = 0.0;
    double effective_bpe = 0.0;
    double ratio_vs_bf16 = 0.0;
    double ratio_vs_fp8 = 0.0;
    double ratio_vs_sealkv_int4 = 0.0;
};

inline PinForgeKvBudget pinforge_kv_memory_budget(
    size_t n_global_layers,
    size_t n_slots,
    size_t seq_len,
    size_t n_kv_heads,
    size_t head_dim = 128u)
{
    PinForgeKvBudget b{};
    if (n_global_layers == 0u || n_slots == 0u || seq_len == 0u || n_kv_heads == 0u || head_dim == 0u) {
        return b;
    }
    const size_t total_tok_heads = n_global_layers * n_slots * seq_len * n_kv_heads;
    const size_t packed_per_th = head_dim / 4u;
    b.kv_packed_bytes = total_tok_heads * 2u * packed_per_th;
    b.scale_bytes = total_tok_heads * 2u * sizeof(uint16_t);
    b.mu_bytes = n_global_layers * n_slots * n_kv_heads * head_dim * sizeof(uint16_t);
    b.total_bytes = b.kv_packed_bytes + b.scale_bytes + b.mu_bytes;

    const double b_per_th_kv = 2.0 * (static_cast<double>(packed_per_th) + 2.0);
    b.bytes_per_tok_head_kv = b_per_th_kv;
    b.effective_bpe = (b_per_th_kv * 8.0) / (2.0 * static_cast<double>(head_dim));

    const double bf16_b = 2.0 * static_cast<double>(head_dim) * 2.0;
    const double fp8_b = 2.0 * static_cast<double>(head_dim) + 8.0;
    const double sealkv_b = 1.0625 * static_cast<double>(head_dim) + 4.25;
    b.ratio_vs_bf16 = bf16_b / b_per_th_kv;
    b.ratio_vs_fp8 = fp8_b / b_per_th_kv;
    b.ratio_vs_sealkv_int4 = sealkv_b / b_per_th_kv;
    return b;
}

}
