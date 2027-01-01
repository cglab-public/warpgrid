#pragma once
#include "models/muse_glimmer/config.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace ink {

inline uint16_t kvqsa_f32_to_bf16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    const uint32_t abs_u = u & 0x7FFFFFFFu;
    if (abs_u > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    const uint32_t lsb = (u >> 16) & 1u;
    const uint32_t rounding_bias = 0x7FFFu + lsb;
    return static_cast<uint16_t>((u + rounding_bias) >> 16);
}

inline float kvqsa_bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float x = 0.0f;
    std::memcpy(&x, &u, sizeof(x));
    return x;
}

struct KvqsaConfig {
    std::string dir;
    int top_k = 2048;
    int pin_recent = 0;
    int compress_ratio = 4;
    int idx_heads = 4;
    int idx_dim = 128;

    bool enabled() const {
        return !dir.empty();
    }

    int effective_ratio() const {
        return std::max(1, compress_ratio);
    }

    int n_sel_blocks() const {
        const int r = effective_ratio();
        return std::max(1, top_k / r);
    }

    int n_pin_blocks() const {
        const int r = effective_ratio();
        return std::max(0, pin_recent / r);
    }

    int pin0_for_pos(int pos) const {
        if (pos < 0) return 0;
        const int own = pos / effective_ratio();
        const int n_pin = n_pin_blocks();
        return (own > n_pin) ? (own - n_pin) : 0;
    }

    bool should_use_sparse(int pos) const {
        if (!enabled() || pos < 0) return false;
        return pin0_for_pos(pos) > n_sel_blocks();
    }
};

struct KvqsaLayerWeightsHost {
    int layer_idx = -1;
    int idx_heads = 4;
    int idx_dim = 128;
    int hidden_size = 6656;
    std::vector<uint16_t> q_proj_bf16;
    std::vector<uint16_t> k_proj_bf16;
    std::vector<uint16_t> q_norm_bf16;
    std::vector<uint16_t> k_norm_bf16;
    std::vector<float> q_norm_f32;
    std::vector<float> k_norm_f32;
};

inline std::vector<float> kvqsa_read_f32_tensor(const std::filesystem::path& path, size_t expected_elems) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f.good()) {
        throw std::runtime_error("Cannot open KVQSA weight file: " + path.string());
    }
    const std::streamoff sz = f.tellg();
    const size_t expected_bytes = expected_elems * sizeof(float);
    if (sz < 0 || static_cast<size_t>(sz) != expected_bytes) {
        throw std::runtime_error(
            "KVQSA weight file size mismatch for " + path.string() +
            ": got " + std::to_string(sz) + " bytes, expected " + std::to_string(expected_bytes));
    }
    f.seekg(0, std::ios::beg);
    std::vector<float> out(expected_elems);
    f.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(expected_bytes));
    if (!f.good()) {
        throw std::runtime_error("Failed reading KVQSA weight file: " + path.string());
    }
    for (size_t i = 0; i < expected_elems; ++i) {
        if (!std::isfinite(out[i])) {
            throw std::runtime_error("Non-finite value in KVQSA weight file: " + path.string());
        }
    }
    return out;
}

inline std::vector<KvqsaLayerWeightsHost> load_kvqsa_weights(
    const std::string& dir, const MuseGlimmerConfig& cfg, const KvqsaConfig& qcfg) {
    const std::filesystem::path base(dir);
    if (!std::filesystem::exists(base) || !std::filesystem::is_directory(base)) {
        throw std::runtime_error("KVQSA directory does not exist: " + dir);
    }
    const size_t q_elems = static_cast<size_t>(qcfg.idx_heads) * static_cast<size_t>(qcfg.idx_dim) *
                           static_cast<size_t>(cfg.hidden_size);
    const size_t k_elems = static_cast<size_t>(qcfg.idx_dim) * static_cast<size_t>(cfg.hidden_size);
    const size_t n_elems = static_cast<size_t>(qcfg.idx_dim);

    std::vector<KvqsaLayerWeightsHost> result;
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        if (cfg.is_sliding(l) || !cfg.is_nope(l)) continue;
        KvqsaLayerWeightsHost lw;
        lw.layer_idx = l;
        lw.idx_heads = qcfg.idx_heads;
        lw.idx_dim = qcfg.idx_dim;
        lw.hidden_size = cfg.hidden_size;

        const std::string pfx = std::to_string(l) + "-";
        const auto q_f32 = kvqsa_read_f32_tensor(base / (pfx + "query.f32"), q_elems);
        const auto k_f32 = kvqsa_read_f32_tensor(base / (pfx + "key.f32"), k_elems);
        lw.q_norm_f32 = kvqsa_read_f32_tensor(base / (pfx + "query_norm.f32"), n_elems);
        lw.k_norm_f32 = kvqsa_read_f32_tensor(base / (pfx + "key_norm.f32"), n_elems);

        lw.q_proj_bf16.resize(q_elems);
        lw.k_proj_bf16.resize(k_elems);
        lw.q_norm_bf16.resize(n_elems);
        lw.k_norm_bf16.resize(n_elems);
        for (size_t i = 0; i < q_elems; ++i) lw.q_proj_bf16[i] = kvqsa_f32_to_bf16(q_f32[i]);
        for (size_t i = 0; i < k_elems; ++i) lw.k_proj_bf16[i] = kvqsa_f32_to_bf16(k_f32[i]);
        for (size_t i = 0; i < n_elems; ++i) {
            lw.q_norm_bf16[i] = kvqsa_f32_to_bf16(lw.q_norm_f32[i]);
            lw.k_norm_bf16[i] = kvqsa_f32_to_bf16(lw.k_norm_f32[i]);
        }
        result.push_back(std::move(lw));
    }
    if (result.empty()) {
        throw std::runtime_error("No global NoPE layers found for KVQSA in config");
    }
    return result;
}

inline void kvqsa_rmsnorm_cpu(const float* x, const float* w, float* out, int dim, float eps) {
    double ss = 0.0;
    for (int d = 0; d < dim; ++d) {
        const double v = static_cast<double>(x[d]);
        ss += v * v;
    }
    const float inv = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(dim)) + eps);
    for (int d = 0; d < dim; ++d) {
        out[d] = x[d] * inv * w[d];
    }
}

inline void kvqsa_compress_blocks_cpu(
    const float* k_raw, const float* k_norm_w, float* blk_out,
    int n_tokens, int idx_dim, int r, float eps) {
    const int n_blocks = n_tokens / r;
    const float inv_r = 1.0f / static_cast<float>(r);
    std::vector<float> mean_buf(static_cast<size_t>(idx_dim));
    for (int b = 0; b < n_blocks; ++b) {
        for (int d = 0; d < idx_dim; ++d) {
            float sum = 0.0f;
            for (int j = 0; j < r; ++j) {
                sum += k_raw[(b * r + j) * idx_dim + d];
            }
            mean_buf[d] = sum * inv_r;
        }
        kvqsa_rmsnorm_cpu(mean_buf.data(), k_norm_w, blk_out + b * idx_dim, idx_dim, eps);
    }
}

inline void kvqsa_score_blocks_cpu(
    const float* q_idx, const float* blk_k, float* scores,
    int n_blocks, int idx_heads, int idx_dim) {
    for (int b = 0; b < n_blocks; ++b) {
        const float* kb = blk_k + b * idx_dim;
        float total = 0.0f;
        for (int h = 0; h < idx_heads; ++h) {
            const float* qh = q_idx + h * idx_dim;
            float dot = 0.0f;
            for (int d = 0; d < idx_dim; ++d) {
                dot += qh[d] * kb[d];
            }
            if (dot > 0.0f) total += dot;
        }
        scores[b] = total;
    }
}

inline void kvqsa_select_topk_blocks_cpu(
    const float* scores, int pin0, int n_sel, std::vector<int32_t>& out_blocks) {
    const int k = std::min(pin0, std::max(0, n_sel));
    std::vector<int32_t> idx(static_cast<size_t>(pin0));
    std::iota(idx.begin(), idx.end(), 0);
    auto cmp = [&](int32_t a, int32_t b) {
        if (scores[a] != scores[b]) return scores[a] > scores[b];
        return a < b;
    };
    if (k < pin0) {
        std::nth_element(idx.begin(), idx.begin() + k, idx.end(), cmp);
        idx.resize(static_cast<size_t>(k));
    }
    std::sort(idx.begin(), idx.end(), cmp);
    out_blocks = std::move(idx);
}

inline void kvqsa_dense_attn_head_cpu(
    const float* q, const float* gate, const float* k_all, const float* v_all,
    int pos, int HD, float* out) {
    const float scale = 1.0f / std::sqrt(static_cast<float>(HD));
    float m = -std::numeric_limits<float>::infinity();
    std::vector<float> logits(static_cast<size_t>(pos + 1));
    for (int k = 0; k <= pos; ++k) {
        float dot = 0.0f;
        for (int d = 0; d < HD; ++d) dot += q[d] * k_all[k * HD + d];
        logits[k] = dot * scale;
        if (logits[k] > m) m = logits[k];
    }
    float l = 0.0f;
    std::vector<float> acc(static_cast<size_t>(HD), 0.0f);
    for (int k = 0; k <= pos; ++k) {
        const float p = std::exp(logits[k] - m);
        l += p;
        for (int d = 0; d < HD; ++d) acc[d] += p * v_all[k * HD + d];
    }
    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    for (int d = 0; d < HD; ++d) {
        const float sig = 1.0f / (1.0f + std::exp(-gate[d]));
        out[d] = (acc[d] * inv_l) * sig;
    }
}

inline void kvqsa_sparse_attn_head_cpu(
    const float* q, const float* gate, const float* k_all, const float* v_all,
    const int32_t* selected_blocks, int n_sel, int pin0, int own, int pos, int r, int HD, float* out) {
    const float scale = 1.0f / std::sqrt(static_cast<float>(HD));
    const int n_pin = (own > pin0) ? (own - pin0) : 0;
    const int total_blocks = n_sel + n_pin + 1;

    float m = -std::numeric_limits<float>::infinity();
    float l = 0.0f;
    std::vector<float> acc(static_cast<size_t>(HD), 0.0f);

    for (int bi = 0; bi < total_blocks; ++bi) {
        int blk = own;
        if (bi < n_sel) {
            blk = selected_blocks[bi];
        } else if (bi < n_sel + n_pin) {
            blk = pin0 + (bi - n_sel);
        }
        const int tok0 = blk * r;
        const int tok_end = std::min(pos + 1, tok0 + r);
        for (int k = tok0; k < tok_end; ++k) {
            float dot = 0.0f;
            for (int d = 0; d < HD; ++d) dot += q[d] * k_all[k * HD + d];
            const float s = dot * scale;
            const float m_new = std::max(m, s);
            const float alpha = (m > -1e30f) ? std::exp(m - m_new) : 0.0f;
            const float p = std::exp(s - m_new);
            l = l * alpha + p;
            for (int d = 0; d < HD; ++d) {
                acc[d] = acc[d] * alpha + p * v_all[k * HD + d];
            }
            m = m_new;
        }
    }
    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    for (int d = 0; d < HD; ++d) {
        const float sig = 1.0f / (1.0f + std::exp(-gate[d]));
        out[d] = (acc[d] * inv_l) * sig;
    }
}

struct BlockSparseConfig {
    bool enabled = false;
    int block_size = 64;
    int top_k_blocks = 32;
    int sink_blocks = 2;
    int local_blocks = 16;

    int effective_block_size() const {
        return std::max(1, block_size);
    }

    int effective_sink_blocks() const {
        return std::max(0, sink_blocks);
    }

    int effective_local_blocks() const {
        return std::max(0, local_blocks);
    }

    int effective_top_k_blocks() const {
        return std::max(1, top_k_blocks);
    }

    int n_sel_blocks() const {
        return effective_sink_blocks() + effective_top_k_blocks();
    }

    int pin0_for_pos(int pos) const {
        if (pos < 0) return 0;
        const int own = pos / effective_block_size();
        const int n_loc = effective_local_blocks();
        return (own > n_loc) ? (own - n_loc) : 0;
    }

    bool should_use_sparse(int pos) const {
        if (!enabled || pos < 0) return false;
        return pin0_for_pos(pos) > n_sel_blocks();
    }

    void completed_block_range(int start_pos, int T, int& out_begin, int& out_end) const {
        if (T <= 0 || start_pos < 0) {
            out_begin = 0;
            out_end = 0;
            return;
        }
        const int bs = effective_block_size();
        out_begin = start_pos / bs;
        out_end = (start_pos + T) / bs;
        if (out_end < out_begin) out_end = out_begin;
    }
};

inline void bsa_update_k_summary_cpu(
    const float* k_cache, float* blk_k_summary,
    int start_pos, int T, int Hkv, int HD, int block_size, int max_blocks) {
    if (!k_cache || !blk_k_summary || T <= 0 || start_pos < 0 || Hkv <= 0 || HD <= 0 || block_size <= 0) {
        return;
    }
    const int b_begin = start_pos / block_size;
    const int b_end = std::min(max_blocks, (start_pos + T) / block_size);
    const float inv_bs = 1.0f / static_cast<float>(block_size);
    for (int b = b_begin; b < b_end; ++b) {
        for (int kh = 0; kh < Hkv; ++kh) {
            float* dst = blk_k_summary + (static_cast<size_t>(b) * Hkv + kh) * HD;
            for (int d = 0; d < HD; ++d) {
                float sum = 0.0f;
                for (int j = 0; j < block_size; ++j) {
                    const int tok = b * block_size + j;
                    sum += k_cache[(static_cast<size_t>(tok) * Hkv + kh) * HD + d];
                }
                dst[d] = sum * inv_bs;
            }
        }
    }
}

inline void bsa_score_blocks_cpu(
    const float* q, const float* blk_k_summary, float* scores,
    int pos, int Hq, int Hkv, int HD, const BlockSparseConfig& bcfg) {
    const int pin0 = bcfg.pin0_for_pos(pos);
    if (pin0 <= 0 || !q || !blk_k_summary || !scores || Hq <= 0 || Hkv <= 0 || HD <= 0) return;
    const int eff_sink = std::min(bcfg.effective_sink_blocks(), pin0);
    const int g = std::max(1, Hq / Hkv);
    const float scale = 1.0f / std::sqrt(static_cast<float>(HD));
    for (int b = 0; b < eff_sink; ++b) {
        scores[b] = 0.0f;
    }
    for (int b = eff_sink; b < pin0; ++b) {
        float best = -std::numeric_limits<float>::infinity();
        for (int kh = 0; kh < Hkv; ++kh) {
            const float* bk = blk_k_summary + (static_cast<size_t>(b) * Hkv + kh) * HD;
            const int h_begin = kh * g;
            const int h_end = std::min(Hq, h_begin + g);
            for (int h = h_begin; h < h_end; ++h) {
                const float* qh = q + static_cast<size_t>(h) * HD;
                float dot = 0.0f;
                for (int d = 0; d < HD; ++d) {
                    dot += qh[d] * bk[d];
                }
                const float s = dot * scale;
                if (s > best) best = s;
            }
        }
        scores[b] = best;
    }
}

inline void bsa_select_blocks_cpu(
    const float* scores, int pos, const BlockSparseConfig& bcfg, std::vector<int32_t>& out_blocks) {
    const int pin0 = bcfg.pin0_for_pos(pos);
    const int n_sel = bcfg.n_sel_blocks();
    out_blocks.clear();
    if (pin0 <= 0 || n_sel <= 0) return;
    if (pin0 <= n_sel) {
        out_blocks.resize(static_cast<size_t>(pin0));
        std::iota(out_blocks.begin(), out_blocks.end(), 0);
        return;
    }
    const int eff_sink = std::min(bcfg.effective_sink_blocks(), pin0);
    const int n_topk = std::min(pin0 - eff_sink, n_sel - eff_sink);
    out_blocks.reserve(static_cast<size_t>(eff_sink + n_topk));
    for (int b = 0; b < eff_sink; ++b) {
        out_blocks.push_back(b);
    }
    std::vector<int32_t> cand(static_cast<size_t>(pin0 - eff_sink));
    std::iota(cand.begin(), cand.end(), eff_sink);
    auto cmp = [&](int32_t a, int32_t b) {
        if (scores[a] != scores[b]) return scores[a] > scores[b];
        return a < b;
    };
    if (n_topk < static_cast<int>(cand.size())) {
        std::nth_element(cand.begin(), cand.begin() + n_topk, cand.end(), cmp);
        cand.resize(static_cast<size_t>(n_topk));
    }
    std::sort(cand.begin(), cand.end(), cmp);
    for (int32_t b : cand) out_blocks.push_back(b);
}

}
