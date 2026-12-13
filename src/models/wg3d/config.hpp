#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

namespace wg3d {

struct DiTConfig {
    int n_blocks = 30;
    int d_model = 1536;
    int n_heads = 12;
    int head_dim = 128;
    int d_mlp = 8192;
    int d_cond = 1024;
    int in_ch = 8;
    int out_ch = 8;
    int resolution = 16;

    // Exact TRELLIS.2 / Pixal3D normalization epsilons
    float ln_eps = 1e-6f;
    float final_ln_eps = 1e-5f;
    float rms_eps = 1e-12f;

    // Pixal3D view-aligned projection conditioning mode
    bool proj_mode = false;
    int proj_ch = 0;  // 1024 for pixal3d_ss_flow, 2048 for pixal3d_shape/tex_flow

    std::string arch;
    std::string name;
};

struct SamplerConfig {
    int steps = 12;
    float guidance_strength = 7.5f;
    float guidance_rescale = 0.0f;
    float gi0 = 0.6f;
    float gi1 = 1.0f;
    float rescale_t = 1.0f;
    float sigma_min = 1e-5f;
};

struct FlowCond {
    const float* cond = nullptr;  // [Lc, d_cond] row-major (token-major)
    int n_cond = 0;
    const float* proj = nullptr;  // [L, proj_ch] row-major (Pixal3D only; nullptr = zeros)
};

// IEEE-754 half (F16) to F32 conversion (host, exact)
inline float f16_bits_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h >> 15) << 31;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

inline float bf16_bits_to_f32(uint16_t b) {
    uint32_t bits = (uint32_t)b << 16;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

// Host Q4_0 dequantization matching GGML block_q4_0 (18 bytes -> 32 floats).
inline void dequant_q4_0_to_f32(const uint8_t* src, float* dst, size_t numel) {
    if (numel % 32 != 0) {
        throw std::runtime_error("wg3d: dequant_q4_0_to_f32 numel not divisible by 32");
    }
    const size_t nblocks = numel / 32;
    for (size_t b = 0; b < nblocks; ++b) {
        const uint8_t* blk = src + b * 18;
        uint16_t d_bits = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
        float d = f16_bits_to_f32(d_bits);
        const uint8_t* qs = blk + 2;
        float* out = dst + b * 32;
        for (int j = 0; j < 16; ++j) {
            uint8_t q = qs[j];
            out[j] = (float)((int)(q & 0x0Fu) - 8) * d;
            out[j + 16] = (float)((int)(q >> 4) - 8) * d;
        }
    }
}

inline void dequant_q8_0_to_f32(const uint8_t* src, float* dst, size_t numel) {
    if (numel % 32 != 0) {
        throw std::runtime_error("wg3d: dequant_q8_0_to_f32 numel not divisible by 32");
    }
    const size_t nblocks = numel / 32;
    for (size_t b = 0; b < nblocks; ++b) {
        const uint8_t* blk = src + b * 34;
        uint16_t d_bits = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
        float d = f16_bits_to_f32(d_bits);
        const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
        float* out = dst + b * 32;
        for (int j = 0; j < 32; ++j) {
            out[j] = (float)qs[j] * d;
        }
    }
}

// Sinusoidal timestep embedding: [cos(t_scaled * freq_0..127), sin(t_scaled * freq_0..127)]
inline void timestep_embedding(float t_scaled, float out[256]) {
    const float log_max = std::log(10000.0f);
    for (int j = 0; j < 128; ++j) {
        float freq = std::exp(-log_max * (float)j / 128.0f);
        float ang = t_scaled * freq;
        out[j] = std::cos(ang);
        out[128 + j] = std::sin(ang);
    }
}

// 3D RoPE cos/sin tables: layout [N, half], where half = head_dim / 2 (64), fd = half / 3 (21).
// Pairs [0..20] = x, [21..41] = y, [42..62] = z, pair [63] = identity (cos=1, sin=0).
inline void fill_rope3d_coords(const std::vector<std::array<int, 3>>& coords, int head_dim,
                               std::vector<float>& rcos, std::vector<float>& rsin) {
    const size_t N = coords.size();
    const int half = head_dim / 2;
    const int fd = half / 3;
    std::vector<float> freqs((size_t)fd);
    for (int j = 0; j < fd; ++j) {
        freqs[(size_t)j] = 1.0f / std::pow(10000.0f, (float)j / (float)fd);
    }
    rcos.assign(N * (size_t)half, 1.0f);
    rsin.assign(N * (size_t)half, 0.0f);
    for (size_t tok = 0; tok < N; ++tok) {
        const int cx = coords[tok][0];
        const int cy = coords[tok][1];
        const int cz = coords[tok][2];
        float* cp = rcos.data() + tok * (size_t)half;
        float* sp = rsin.data() + tok * (size_t)half;
        for (int p = 0; p < fd; ++p) {
            float ax = (float)cx * freqs[(size_t)p];
            cp[p] = std::cos(ax);
            sp[p] = std::sin(ax);

            float ay = (float)cy * freqs[(size_t)p];
            cp[fd + p] = std::cos(ay);
            sp[fd + p] = std::sin(ay);

            float az = (float)cz * freqs[(size_t)p];
            cp[2 * fd + p] = std::cos(az);
            sp[2 * fd + p] = std::sin(az);
        }
    }
}

// Dense R x R x R grid (ij meshgrid, z fastest: cx = tok/(R*R), cy = (tok/R)%R, cz = tok%R).
inline void fill_rope3d_dense(int R, int head_dim,
                              std::vector<float>& rcos, std::vector<float>& rsin) {
    const size_t N = (size_t)R * (size_t)R * (size_t)R;
    std::vector<std::array<int, 3>> coords(N);
    for (size_t tok = 0; tok < N; ++tok) {
        coords[tok][0] = (int)(tok / ((size_t)R * (size_t)R));
        coords[tok][1] = (int)((tok / (size_t)R) % (size_t)R);
        coords[tok][2] = (int)(tok % (size_t)R);
    }
    fill_rope3d_coords(coords, head_dim, rcos, rsin);
}

// FlowEuler guidance-interval sampler (exact match to TRELLIS.2 / trellis.cpp flow_runner.cpp)
using FlowFwdFn = std::function<void(const std::vector<float>& xt, float t_scaled,
                                     const FlowCond& cond, std::vector<float>& v_out)>;

inline std::vector<float> sample_flow_euler(const FlowFwdFn& fwd,
                                            std::vector<float> sample,
                                            const FlowCond& cond,
                                            const FlowCond& neg_cond,
                                            const SamplerConfig& sp,
                                            int* out_n_fwd = nullptr) {
    const size_t nst = sample.size();
    std::vector<float> ts((size_t)sp.steps + 1);
    for (int i = 0; i <= sp.steps; ++i) {
        float u = 1.0f - (float)i / (float)sp.steps;
        ts[(size_t)i] = sp.rescale_t * u / (1.0f + (sp.rescale_t - 1.0f) * u);
    }

    std::vector<float> pos(nst), neg(nst), pred(nst);
    std::vector<float> x0p, x0c;
    if (sp.guidance_rescale > 0.0f) {
        x0p.resize(nst);
        x0c.resize(nst);
    }

    int n_fwd = 0;
    for (int i = 0; i < sp.steps; ++i) {
        const float t = ts[(size_t)i];
        const float tprev = ts[(size_t)i + 1];
        const float gs = (sp.gi0 <= t && t <= sp.gi1) ? sp.guidance_strength : 1.0f;
        const float t_scaled = 1000.0f * t;

        if (gs == 1.0f) {
            fwd(sample, t_scaled, cond, pred);
            ++n_fwd;
        } else if (gs == 0.0f) {
            fwd(sample, t_scaled, neg_cond, pred);
            ++n_fwd;
        } else {
            fwd(sample, t_scaled, cond, pos);
            fwd(sample, t_scaled, neg_cond, neg);
            n_fwd += 2;
            for (size_t k = 0; k < nst; ++k) {
                pred[k] = gs * pos[k] + (1.0f - gs) * neg[k];
            }
            if (sp.guidance_rescale > 0.0f && nst > 1) {
                const float a = 1.0f - sp.sigma_min;
                const float b = sp.sigma_min + (1.0f - sp.sigma_min) * t;
                double mp = 0.0, mc = 0.0;
                for (size_t k = 0; k < nst; ++k) {
                    x0p[k] = a * sample[k] - b * pos[k];
                    x0c[k] = a * sample[k] - b * pred[k];
                    mp += x0p[k];
                    mc += x0c[k];
                }
                mp /= (double)nst;
                mc /= (double)nst;
                double vp = 0.0, vc = 0.0;
                for (size_t k = 0; k < nst; ++k) {
                    double dp = x0p[k] - mp;
                    double dc = x0c[k] - mc;
                    vp += dp * dp;
                    vc += dc * dc;
                }
                float ratio = vc > 0.0
                    ? (float)(std::sqrt(vp / (double)(nst - 1)) / std::sqrt(vc / (double)(nst - 1)))
                    : 1.0f;
                if (!std::isfinite(ratio)) ratio = 1.0f;
                ratio = std::min(std::max(ratio, 0.2f), 5.0f);
                const float gr = sp.guidance_rescale;
                for (size_t k = 0; k < nst; ++k) {
                    float x0r = x0c[k] * ratio;
                    float x0 = gr * x0r + (1.0f - gr) * x0c[k];
                    pred[k] = (a * sample[k] - x0) / b;
                }
            }
        }

        const float dt = t - tprev;
        for (size_t k = 0; k < nst; ++k) {
            float v = std::isfinite(pred[k]) ? pred[k] : 0.0f;
            sample[k] -= dt * v;
        }
    }
    if (out_n_fwd) *out_n_fwd = n_fwd;
    return sample;
}

}  // namespace wg3d
