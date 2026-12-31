#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace ink {

enum class GqaKvDtype : uint8_t {
    BF16 = 0,
    FP8 = 1,
    INT4_BMS = 2,
};

inline constexpr uint32_t kGqaSealKvSubBlockTokens = 16u;
inline constexpr float kGqaFp8E4M3Max = 448.0f;
inline constexpr float kGqaFp8MinScale = 1e-12f;

struct GqaKvWriteParams {
    uint32_t T;
    uint32_t start_pos;
    uint32_t Hkv;
    uint32_t HD;
    uint32_t kv_cap;
    uint32_t slot_id;
    uint64_t slot_tok_stride;
    uint64_t slot_sb_stride;
};

struct GqaKvAttnParams {
    uint32_t T;
    uint32_t start_pos;
    uint32_t Hq;
    uint32_t Hkv;
    uint32_t HD;
    uint32_t kv_cap;
    uint32_t slot_id;
    uint64_t slot_tok_stride;
    uint32_t n_splits;
    uint32_t has_gate;
    uint64_t slot_sb_stride = 0u;
};

inline bool gqa_kv_dtype_from_string(const std::string& s, GqaKvDtype& out) {
    if (s == "bf16") {
        out = GqaKvDtype::BF16;
        return true;
    }
    if (s == "fp8") {
        out = GqaKvDtype::FP8;
        return true;
    }
    if (s == "int4_bms") {
        out = GqaKvDtype::INT4_BMS;
        return true;
    }
    return false;
}

inline const char* gqa_kv_dtype_name(GqaKvDtype d) {
    switch (d) {
        case GqaKvDtype::FP8: return "fp8";
        case GqaKvDtype::INT4_BMS: return "int4_bms";
        case GqaKvDtype::BF16:
        default: return "bf16";
    }
}

inline const char* gqa_kv_dtype_label(GqaKvDtype d) {
    switch (d) {
        case GqaKvDtype::FP8: return "FP8";
        case GqaKvDtype::INT4_BMS: return "SealKV-INT4+BMS";
        case GqaKvDtype::BF16:
        default: return "BF16";
    }
}

inline constexpr size_t gqa_kv_subblocks(int kv_cap) {
    return (kv_cap > 0) ? static_cast<size_t>((kv_cap + 15) / 16) : 0u;
}

inline constexpr bool gqa_kv_layer_eligible(GqaKvDtype dtype, bool is_sliding, int head_dim) {
    if (dtype == GqaKvDtype::BF16 || is_sliding || head_dim > 256) return false;
    if (dtype == GqaKvDtype::INT4_BMS) {
        return head_dim >= 64 && (head_dim % 64) == 0;
    }
    return head_dim >= 32 && (head_dim % 32) == 0;
}

inline size_t gqa_kv_bytes_per_slot(GqaKvDtype dtype, int kv_cap, int n_kv_heads, int head_dim) {
    if (kv_cap <= 0 || n_kv_heads <= 0 || head_dim <= 0) return 0u;
    const size_t tok_heads = static_cast<size_t>(kv_cap) * static_cast<size_t>(n_kv_heads);
    switch (dtype) {
        case GqaKvDtype::FP8: {
            const size_t data_bytes = tok_heads * static_cast<size_t>(head_dim) * 2u;
            const size_t scale_bytes = tok_heads * sizeof(float) * 2u;
            return data_bytes + scale_bytes;
        }
        case GqaKvDtype::INT4_BMS: {
            const size_t sb_heads = gqa_kv_subblocks(kv_cap) * static_cast<size_t>(n_kv_heads);
            const size_t half_hd = static_cast<size_t>(head_dim / 2);
            const size_t res_bytes = tok_heads * (half_hd + sizeof(uint16_t)) * 2u;
            const size_t mu_bytes = sb_heads * (half_hd + sizeof(uint16_t)) * 2u;
            return res_bytes + mu_bytes;
        }
        case GqaKvDtype::BF16:
        default:
            return tok_heads * static_cast<size_t>(head_dim) * sizeof(uint16_t) * 2u;
    }
}

inline double gqa_kv_compression_ratio(GqaKvDtype dtype, int head_dim) {
    if (head_dim <= 0) return 1.0;
    const double bf16_bytes = static_cast<double>(head_dim) * 4.0;
    switch (dtype) {
        case GqaKvDtype::FP8:
            return bf16_bytes / (static_cast<double>(head_dim) * 2.0 + 8.0);
        case GqaKvDtype::INT4_BMS: {
            const double half_hd = static_cast<double>(head_dim) * 0.5;
            const double per_tok = (half_hd + 2.0) * 2.0 * (1.0 + 1.0 / 16.0);
            return bf16_bytes / per_tok;
        }
        case GqaKvDtype::BF16:
        default:
            return 1.0;
    }
}

inline uint16_t gqa_f32_to_f16_cpu(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    const uint32_t sign = (u >> 16) & 0x8000u;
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

inline float gqa_f16_to_f32_cpu(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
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

inline float gqa_fp8_e4m3_to_f32_cpu(uint8_t code) {
    const uint32_t mag = static_cast<uint32_t>(code & 0x7Fu);
    const uint32_t sign = static_cast<uint32_t>(code & 0x80u) << 24;
    if (mag == 0x7Fu) return 0.0f;
    if (mag < 8u) {
        const float sub = static_cast<float>(mag) * 0x1p-9f;
        return (code & 0x80u) ? -sub : sub;
    }
    const uint32_t bits = sign | ((mag << 20) + (120u << 23));
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

inline uint8_t gqa_f32_to_fp8_e4m3_cpu(float x) {
    if (!std::isfinite(x)) return (x < 0.0f) ? 0xFEu : 0x7Eu;
    const uint8_t sign = (x < 0.0f) ? 0x80u : 0x00u;
    float ax = std::fabs(x);
    if (ax >= kGqaFp8E4M3Max) return static_cast<uint8_t>(sign | 0x7Eu);
    if (ax < 0x1p-10f) return sign;
    if (ax < 0x1p-6f) {
        int m = static_cast<int>(std::nearbyint(ax * 512.0f));
        if (m <= 0) return sign;
        if (m >= 8) return static_cast<uint8_t>(sign | 0x08u);
        return static_cast<uint8_t>(sign | static_cast<uint8_t>(m));
    }
    uint32_t bits = 0;
    std::memcpy(&bits, &ax, sizeof(bits));
    int exp = static_cast<int>((bits >> 23) & 0xFFu) - 127 + 7;
    uint32_t mant = bits & 0x007FFFFFu;
    uint32_t half = 1u << 19;
    uint32_t rounded = mant + half - 1u + ((mant >> 20) & 1u);
    if (rounded >= (1u << 23)) {
        rounded = 0u;
        ++exp;
    }
    uint32_t m3 = rounded >> 20;
    if (exp >= 15 && m3 >= 7u) {
        exp = 15;
        m3 = 6u;
    }
    return static_cast<uint8_t>(sign | (static_cast<uint32_t>(exp) << 3) | m3);
}

inline void gqa_fp8_quantize_vec_cpu(const float* src, int head_dim, uint8_t* dst_fp8, float* dst_scale) {
    float amax = 0.0f;
    for (int d = 0; d < head_dim; ++d) {
        amax = std::max(amax, std::fabs(src[d]));
    }
    const float sc = std::max(amax / kGqaFp8E4M3Max, kGqaFp8MinScale);
    const float inv = 1.0f / sc;
    *dst_scale = sc;
    for (int d = 0; d < head_dim; ++d) {
        dst_fp8[d] = gqa_f32_to_fp8_e4m3_cpu(src[d] * inv);
    }
}

inline void gqa_fp8_dequantize_vec_cpu(const uint8_t* src_fp8, float scale, int head_dim, float* dst) {
    for (int d = 0; d < head_dim; ++d) {
        dst[d] = gqa_fp8_e4m3_to_f32_cpu(src_fp8[d]) * scale;
    }
}

inline int gqa_sealkv_quant4_cpu(float val, float sc) {
    if (sc <= 0.0f) return 8;
    int q = static_cast<int>(std::nearbyint(val / sc)) + 8;
    return std::max(0, std::min(15, q));
}

inline void gqa_sealkv_seal_subblock_cpu(
    const float* src_16,
    int head_dim,
    uint8_t* mu_packed,
    uint16_t* mu_scale_f16,
    uint8_t* res_packed_16,
    uint16_t* res_scales_f16_16)
{
    std::vector<float> mu(static_cast<size_t>(head_dim), 0.0f);
    for (int j = 0; j < 16; ++j) {
        const float* row = src_16 + static_cast<size_t>(j) * head_dim;
        for (int d = 0; d < head_dim; ++d) mu[d] += row[d];
    }
    float amax_mu = 0.0f;
    for (int d = 0; d < head_dim; ++d) {
        mu[d] *= 0.0625f;
        amax_mu = std::max(amax_mu, std::fabs(mu[d]));
    }
    const uint16_t sc_mu_h = (amax_mu > 1e-8f) ? gqa_f32_to_f16_cpu(amax_mu / 7.0f) : 0u;
    const float sc_mu = gqa_f16_to_f32_cpu(sc_mu_h);
    *mu_scale_f16 = sc_mu_h;

    std::vector<float> mu_hat(static_cast<size_t>(head_dim), 0.0f);
    const int half_hd = head_dim / 2;
    for (int d = 0; d < half_hd; ++d) {
        const int q0 = gqa_sealkv_quant4_cpu(mu[2 * d], sc_mu);
        const int q1 = gqa_sealkv_quant4_cpu(mu[2 * d + 1], sc_mu);
        mu_packed[d] = static_cast<uint8_t>(q0 | (q1 << 4));
        mu_hat[2 * d] = static_cast<float>(q0 - 8) * sc_mu;
        mu_hat[2 * d + 1] = static_cast<float>(q1 - 8) * sc_mu;
    }

    std::vector<float> res(static_cast<size_t>(head_dim), 0.0f);
    for (int j = 0; j < 16; ++j) {
        const float* row = src_16 + static_cast<size_t>(j) * head_dim;
        float amax_r = 0.0f;
        for (int d = 0; d < head_dim; ++d) {
            res[d] = row[d] - mu_hat[d];
            amax_r = std::max(amax_r, std::fabs(res[d]));
        }
        const uint16_t sc_r_h = (amax_r > 1e-8f) ? gqa_f32_to_f16_cpu(amax_r / 7.0f) : 0u;
        const float sc_r = gqa_f16_to_f32_cpu(sc_r_h);
        res_scales_f16_16[j] = sc_r_h;
        uint8_t* dst = res_packed_16 + static_cast<size_t>(j) * half_hd;
        for (int d = 0; d < half_hd; ++d) {
            const int q0 = gqa_sealkv_quant4_cpu(res[2 * d], sc_r);
            const int q1 = gqa_sealkv_quant4_cpu(res[2 * d + 1], sc_r);
            dst[d] = static_cast<uint8_t>(q0 | (q1 << 4));
        }
    }
}

inline void gqa_sealkv_write_token_cpu(
    const float* src,
    int pos,
    int head_dim,
    uint8_t* mu_packed,
    uint16_t* mu_scale_f16,
    uint8_t* res_packed,
    uint16_t* res_scale_f16)
{
    const int half_hd = head_dim / 2;
    float sc_mu = 0.0f;
    if ((pos & 15) == 0) {
        *mu_scale_f16 = 0u;
        std::memset(mu_packed, 0x88, static_cast<size_t>(half_hd));
    } else {
        sc_mu = gqa_f16_to_f32_cpu(*mu_scale_f16);
    }

    std::vector<float> res(static_cast<size_t>(head_dim), 0.0f);
    float amax_r = 0.0f;
    if (sc_mu != 0.0f) {
        for (int d = 0; d < half_hd; ++d) {
            const uint8_t pk = mu_packed[d];
            const float m0 = static_cast<float>(static_cast<int>(pk & 0xFu) - 8) * sc_mu;
            const float m1 = static_cast<float>(static_cast<int>(pk >> 4) - 8) * sc_mu;
            res[2 * d] = src[2 * d] - m0;
            res[2 * d + 1] = src[2 * d + 1] - m1;
            amax_r = std::max(amax_r, std::max(std::fabs(res[2 * d]), std::fabs(res[2 * d + 1])));
        }
    } else {
        for (int d = 0; d < head_dim; ++d) {
            res[d] = src[d];
            amax_r = std::max(amax_r, std::fabs(res[d]));
        }
    }

    const uint16_t sc_r_h = (amax_r > 1e-8f) ? gqa_f32_to_f16_cpu(amax_r / 7.0f) : 0u;
    const float sc_r = gqa_f16_to_f32_cpu(sc_r_h);
    *res_scale_f16 = sc_r_h;
    for (int d = 0; d < half_hd; ++d) {
        const int q0 = gqa_sealkv_quant4_cpu(res[2 * d], sc_r);
        const int q1 = gqa_sealkv_quant4_cpu(res[2 * d + 1], sc_r);
        res_packed[d] = static_cast<uint8_t>(q0 | (q1 << 4));
    }
}

inline void gqa_sealkv_dequantize_token_cpu(
    const uint8_t* res_packed,
    uint16_t res_scale_f16,
    const uint8_t* mu_packed,
    uint16_t mu_scale_f16,
    int head_dim,
    float* dst)
{
    const float sc_r = gqa_f16_to_f32_cpu(res_scale_f16);
    const float sc_mu = gqa_f16_to_f32_cpu(mu_scale_f16);
    const int half_hd = head_dim / 2;
    for (int d = 0; d < half_hd; ++d) {
        const uint8_t pr = res_packed[d];
        const uint8_t pm = mu_packed[d];
        dst[2 * d] = static_cast<float>(static_cast<int>(pr & 0xFu) - 8) * sc_r +
                     static_cast<float>(static_cast<int>(pm & 0xFu) - 8) * sc_mu;
        dst[2 * d + 1] = static_cast<float>(static_cast<int>(pr >> 4) - 8) * sc_r +
                         static_cast<float>(static_cast<int>(pm >> 4) - 8) * sc_mu;
    }
}

inline void gqa_attention_ref_cpu(
    const float* q,
    const float* k_cache,
    const float* v_cache,
    const float* gate,
    float* out,
    int T,
    int start_pos,
    int Hq,
    int Hkv,
    int HD)
{
    const int gqa = Hq / Hkv;
    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(HD));
    for (int t = 0; t < T; ++t) {
        const int q_pos = start_pos + t;
        for (int h = 0; h < Hq; ++h) {
            const int kh = h / gqa;
            const float* q_ptr = q + (static_cast<size_t>(t) * Hq + h) * HD;
            std::vector<float> acc(static_cast<size_t>(HD), 0.0f);
            float m_val = -1e30f;
            float l_val = 0.0f;
            for (int kp = 0; kp <= q_pos; ++kp) {
                const float* k_ptr = k_cache + (static_cast<size_t>(kp) * Hkv + kh) * HD;
                const float* v_ptr = v_cache + (static_cast<size_t>(kp) * Hkv + kh) * HD;
                float dot = 0.0f;
                for (int d = 0; d < HD; ++d) dot += q_ptr[d] * k_ptr[d];
                dot *= inv_sqrt_d;
                const float m_new = std::max(m_val, dot);
                const float alpha = (l_val > 0.0f) ? std::exp(m_val - m_new) : 0.0f;
                const float pr = std::exp(dot - m_new);
                l_val = l_val * alpha + pr;
                for (int d = 0; d < HD; ++d) acc[d] = acc[d] * alpha + pr * v_ptr[d];
                m_val = m_new;
            }
            const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
            float* o_ptr = out + (static_cast<size_t>(t) * Hq + h) * HD;
            if (gate != nullptr) {
                const float* g_ptr = gate + (static_cast<size_t>(t) * Hq + h) * HD;
                for (int d = 0; d < HD; ++d) {
                    const float sig = 1.0f / (1.0f + std::exp(-g_ptr[d]));
                    o_ptr[d] = acc[d] * inv_l * sig;
                }
            } else {
                for (int d = 0; d < HD; ++d) {
                    o_ptr[d] = acc[d] * inv_l;
                }
            }
        }
    }
}

}
