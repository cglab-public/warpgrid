#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace ink {

inline int dory2_loop_table_row(int num_loops, int step) noexcept {
    return (num_loops - 1) * (num_loops + 2) / 2 + step;
}

inline int dory2_total_loop_table_rows(int max_loops) noexcept {
    return max_loops * (max_loops + 3) / 2;
}

inline float dory2_bf16_to_f32(uint16_t b) noexcept {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t dory2_f32_to_bf16(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

inline float dory2_fp8_e4m3_to_f32(uint8_t v) noexcept {
    const uint32_t s = (v >> 7) & 1u;
    const uint32_t e = (v >> 3) & 0xFu;
    const uint32_t m = v & 0x7u;
    if (e == 0u) {
        if (m == 0u) return s ? -0.0f : 0.0f;
        const float val = std::ldexp(static_cast<float>(m), -9);
        return s ? -val : val;
    }
    if (e == 15u && m == 7u) return 0.0f;
    const float val = std::ldexp(1.0f + static_cast<float>(m) / 8.0f, static_cast<int>(e) - 7);
    return s ? -val : val;
}

inline float dory2_fp4_e2m1_to_f32(uint8_t nib) noexcept {
    static constexpr float kLut[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return kLut[nib & 0xFu];
}

inline float dory2_ue8m0_to_f32(uint8_t e) noexcept {
    if (e == 255u) return 0.0f;
    return std::ldexp(1.0f, static_cast<int>(e) - 127);
}

inline void dory2_dequant_mxfp8(const uint8_t* weight_fp8, const uint8_t* scale_ue8m0,
                                float* out_f32, int rows, int cols) {
    const int n_blocks = cols / 32;
    for (int r = 0; r < rows; ++r) {
        const uint8_t* wr = weight_fp8 + static_cast<size_t>(r) * cols;
        const uint8_t* sr = scale_ue8m0 + static_cast<size_t>(r) * n_blocks;
        float* dst = out_f32 + static_cast<size_t>(r) * cols;
        for (int b = 0; b < n_blocks; ++b) {
            const float sc = dory2_ue8m0_to_f32(sr[b]);
            for (int i = 0; i < 32; ++i) {
                dst[b * 32 + i] = dory2_fp8_e4m3_to_f32(wr[b * 32 + i]) * sc;
            }
        }
    }
}

inline void dory2_dequant_nvfp4(const uint8_t* weight_packed, const uint8_t* scale_fp8,
                                float scale_2, float* out_f32, int rows, int cols) {
    const int n_blocks = cols / 16;
    const int packed_cols = cols / 2;
    for (int r = 0; r < rows; ++r) {
        const uint8_t* wr = weight_packed + static_cast<size_t>(r) * packed_cols;
        const uint8_t* sr = scale_fp8 + static_cast<size_t>(r) * n_blocks;
        float* dst = out_f32 + static_cast<size_t>(r) * cols;
        for (int b = 0; b < n_blocks; ++b) {
            const float sc = dory2_fp8_e4m3_to_f32(sr[b]) * scale_2;
            for (int i = 0; i < 8; ++i) {
                const uint8_t byte = wr[b * 8 + i];
                dst[b * 16 + 2 * i] = dory2_fp4_e2m1_to_f32(byte & 0xFu) * sc;
                dst[b * 16 + 2 * i + 1] = dory2_fp4_e2m1_to_f32((byte >> 4) & 0xFu) * sc;
            }
        }
    }
}

inline void dory2_sinusoidal_embedding(float value, int dim, std::vector<float>& out) {
    const int half = dim / 2;
    out.resize(static_cast<size_t>(dim));
    const float log100 = std::log(100.0f);
    for (int i = 0; i < half; ++i) {
        const float freq = std::exp(-log100 * static_cast<float>(i) / static_cast<float>(half));
        const float arg = value * freq * 100.0f;
        out[static_cast<size_t>(i)] = std::cos(arg);
        out[static_cast<size_t>(half + i)] = std::sin(arg);
    }
}

inline void dory2_rms_norm_ref(const float* x, const float* weight, float* out, int T, int D, float eps) {
    for (int t = 0; t < T; ++t) {
        const float* xr = x + static_cast<size_t>(t) * D;
        float* yr = out + static_cast<size_t>(t) * D;
        float ss = 0.0f;
        for (int i = 0; i < D; ++i) ss += xr[i] * xr[i];
        const float rstd = 1.0f / std::sqrt(ss / static_cast<float>(D) + eps);
        for (int i = 0; i < D; ++i) yr[i] = xr[i] * rstd * weight[i];
    }
}

inline void dory2_gated_group_rms_norm_ref(const float* x, const float* z, const float* weight,
                                           float* out, int T, int D, int group_size, float eps) {
    const int num_groups = D / group_size;
    for (int t = 0; t < T; ++t) {
        const float* xr = x + static_cast<size_t>(t) * D;
        const float* zr = z + static_cast<size_t>(t) * D;
        float* yr = out + static_cast<size_t>(t) * D;
        for (int g = 0; g < num_groups; ++g) {
            const int off = g * group_size;
            float ss = 0.0f;
            for (int i = 0; i < group_size; ++i) {
                const float zi = zr[off + i];
                const float yi = xr[off + i] * (zi / (1.0f + std::exp(-zi)));
                yr[off + i] = yi;
                ss += yi * yi;
            }
            const float rstd = 1.0f / std::sqrt(ss / static_cast<float>(group_size) + eps);
            for (int i = 0; i < group_size; ++i) {
                yr[off + i] = yr[off + i] * rstd * weight[off + i];
            }
        }
    }
}

inline void dory2_causal_conv1d_silu_ref(const float* in, const float* weight,
                                         float* conv_state, float* out,
                                         int T, int C, int K) {
    const int hist = K - 1;
    std::vector<float> buf(static_cast<size_t>(hist + T) * C);
    std::memcpy(buf.data(), conv_state, static_cast<size_t>(hist) * C * sizeof(float));
    std::memcpy(buf.data() + static_cast<size_t>(hist) * C, in, static_cast<size_t>(T) * C * sizeof(float));
    for (int t = 0; t < T; ++t) {
        float* dst = out + static_cast<size_t>(t) * C;
        for (int c = 0; c < C; ++c) {
            float acc = 0.0f;
            for (int k = 0; k < K; ++k) {
                acc += buf[static_cast<size_t>(t + k) * C + c] * weight[static_cast<size_t>(c) * K + k];
            }
            dst[c] = acc / (1.0f + std::exp(-acc));
        }
    }
    std::memcpy(conv_state, buf.data() + static_cast<size_t>(T) * C, static_cast<size_t>(hist) * C * sizeof(float));
}

inline void dory2_gdp_step_ref(const float* conv_out, const float* b, const float* a,
                               const float* A_log, const float* dt_bias,
                               float* ssm_state, float* out,
                               int M, int H, int HV, int K, int V) {
    const int vdim = HV * V;
    const int kdim = H * K;
    const int rep = HV / H;
    const float scale = 1.0f / std::sqrt(static_cast<float>(K));
    std::vector<float> k_norm(static_cast<size_t>(K));
    std::vector<float> q_norm(static_cast<size_t>(K));

    for (int hv = 0; hv < HV; ++hv) {
        const int h = hv / rep;
        const float x = a[hv] + dt_bias[hv];
        const float sp = (x <= 20.0f) ? std::log1p(std::exp(x)) : x;
        const float decay = std::exp(-std::exp(A_log[hv]) * sp);
        float* S = ssm_state + static_cast<size_t>(hv) * V * K;
        for (int i = 0; i < V * K; ++i) S[i] *= decay;

        for (int s = 0; s < M; ++s) {
            const float* vs = conv_out + static_cast<size_t>(s) * vdim + static_cast<size_t>(hv) * V;
            const float* ks = conv_out + static_cast<size_t>(M) * vdim + static_cast<size_t>(s) * kdim + static_cast<size_t>(h) * K;
            float kn2 = 0.0f;
            for (int k = 0; k < K; ++k) kn2 += ks[k] * ks[k];
            const float kinv = 1.0f / std::sqrt(kn2 + 1e-6f);
            for (int k = 0; k < K; ++k) k_norm[static_cast<size_t>(k)] = ks[k] * kinv;

            const float beta = 1.0f / (1.0f + std::exp(-b[static_cast<size_t>(s) * HV + hv]));
            for (int v = 0; v < V; ++v) {
                float* row = S + static_cast<size_t>(v) * K;
                float pred = 0.0f;
                for (int k = 0; k < K; ++k) pred += row[k] * k_norm[static_cast<size_t>(k)];
                const float dv = (vs[v] - pred) * beta;
                for (int k = 0; k < K; ++k) row[k] += dv * k_norm[static_cast<size_t>(k)];
            }
        }

        const float* qr = conv_out + static_cast<size_t>(M) * vdim + static_cast<size_t>(M) * kdim + static_cast<size_t>(h) * K;
        float qn2 = 0.0f;
        for (int k = 0; k < K; ++k) qn2 += qr[k] * qr[k];
        const float qinv = scale / std::sqrt(qn2 + 1e-6f);
        for (int k = 0; k < K; ++k) q_norm[static_cast<size_t>(k)] = qr[k] * qinv;

        float* o_dst = out + static_cast<size_t>(hv) * V;
        for (int v = 0; v < V; ++v) {
            const float* row = S + static_cast<size_t>(v) * K;
            float acc = 0.0f;
            for (int k = 0; k < K; ++k) acc += row[k] * q_norm[static_cast<size_t>(k)];
            o_dst[v] = acc;
        }
    }
}

inline void dory2_state_update_ref(const float* state, const float* new_state,
                                   const float* proj_logits, const float* base_alpha_raw,
                                   float* out, int D) {
    for (int i = 0; i < D; ++i) {
        const float sig = 1.0f / (1.0f + std::exp(-proj_logits[i]));
        const float a = base_alpha_raw[i];
        const float sp = (a <= 20.0f) ? std::log1p(std::exp(a)) : a;
        const float beta = sig * sp;
        out[i] = state[i] + beta * (new_state[i] - state[i]);
    }
}

inline void dory2_loop_seam_exit_ref(const float* state, const float* new_state,
                                     const float* exit_gate, float* out, int D) {
    for (int i = 0; i < D; ++i) {
        out[i] = state[i] + exit_gate[i] * (new_state[i] - state[i]);
    }
}

}
