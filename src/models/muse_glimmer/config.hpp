#pragma once
#include "json.hpp"
#include "model_config_loader.hpp"
#include "sampling.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace ink {

struct MuseGlimmerConfig {
    int vocab_size = 202048;
    int unpadded_vocab_size = 202048;
    int hidden_size = 6656;
    int intermediate_size = 19968;
    int num_hidden_layers = 52;
    int num_attention_heads = 32;
    int num_key_value_heads = 2;
    int head_dim = 128;
    int sliding_window = 2048;
    int sliding_window_size = 2048;
    int max_position_embeddings = 1048576;
    int rel_extent = 0;

    float rms_norm_eps = 1e-5f;
    float post_norm_eps = 1e-8f;
    float qk_scale_factor = 3.87f;
    float output_multiplier = 0.19611613513818404f;
    float final_logit_softcapping = 20.0f;
    float rope_theta = 500000.0f;

    int bos_token_id = 200000;
    int eos_token_id = 200001;
    int eot_token_id = 200008;
    int pad_token_id = 200018;
    bool tie_word_embeddings = false;

    std::vector<bool> is_sliding_layer;
    std::vector<float> layer_rope_theta;

    bool is_sliding(int layer_idx) const {
        return layer_idx >= 0 && layer_idx < (int)is_sliding_layer.size() && is_sliding_layer[layer_idx];
    }

    float rope_theta_for_layer(int layer_idx) const {
        if (layer_idx >= 0 && layer_idx < (int)layer_rope_theta.size()) {
            return layer_rope_theta[layer_idx];
        }
        return is_sliding(layer_idx) ? rope_theta : 0.0f;
    }

    bool is_nope(int layer_idx) const {
        return rope_theta_for_layer(layer_idx) <= 0.0f;
    }

    int num_sliding_layers() const {
        int n = 0;
        for (bool b : is_sliding_layer) {
            if (b) ++n;
        }
        return n;
    }

    int num_full_layers() const {
        return num_hidden_layers - num_sliding_layers();
    }

    static constexpr int kDefaultSwaSlack = 8192;

    int sliding_kv_cap_for(int max_seq_len, int max_batch_tokens) const {
        return std::min(max_seq_len, sliding_window + std::max(max_batch_tokens, kDefaultSwaSlack));
    }

    int inplace_max_truncate_for(int max_seq_len, int max_batch_tokens) const {
        const int cap = sliding_kv_cap_for(max_seq_len, max_batch_tokens);
        return (cap >= max_seq_len) ? max_seq_len : std::max(0, cap - sliding_window);
    }

    static int dflash2_kv_cap_for(int df2_window) {
        return std::max(df2_window, 2048) + kDefaultSwaSlack;
    }

    static bool is_muse_glimmer_model_dir(const std::string& model_dir) {
        return cfg::is_model_dir_matching(
            model_dir, {"muse_glimmer", "muse_glimmer_text"}, {}, {"MuseGlimmer"}, true);
    }

    static MuseGlimmerConfig parse(const json::Value& root) {
        const auto& tc = cfg::unwrap_text_config(root);
        MuseGlimmerConfig c;
        c.vocab_size = cfg::get_int(tc, "vocab_size", c.vocab_size);
        c.unpadded_vocab_size = c.vocab_size;
        c.hidden_size = cfg::get_int(tc, "hidden_size", c.hidden_size);
        c.intermediate_size = cfg::get_int(tc, "intermediate_size", c.intermediate_size);
        c.num_hidden_layers = cfg::get_int(tc, "num_hidden_layers", c.num_hidden_layers);
        c.num_attention_heads = cfg::get_int(tc, "num_attention_heads", c.num_attention_heads);
        c.num_key_value_heads = cfg::get_int(tc, "num_key_value_heads", c.num_key_value_heads);
        c.head_dim = cfg::get_int(tc, "head_dim", c.hidden_size / std::max(1, c.num_attention_heads));
        c.sliding_window = cfg::get_int(tc, "sliding_window", c.sliding_window);
        c.sliding_window_size = c.sliding_window;
        c.max_position_embeddings = cfg::get_int(tc, "max_position_embeddings", c.max_position_embeddings);
        c.rms_norm_eps = cfg::get_float(tc, "rms_norm_eps", c.rms_norm_eps);
        c.post_norm_eps = cfg::get_float(tc, "post_norm_eps", c.post_norm_eps);
        c.qk_scale_factor = cfg::get_float(tc, "qk_scale_factor", c.qk_scale_factor);
        c.output_multiplier = cfg::get_float(tc, "output_multiplier", c.output_multiplier);
        c.final_logit_softcapping = cfg::get_float(tc, "final_logit_softcapping", c.final_logit_softcapping);
        c.bos_token_id = cfg::get_int(tc, "bos_token_id", c.bos_token_id);
        c.eos_token_id = cfg::get_int(tc, "eos_token_id", c.eos_token_id);
        c.pad_token_id = cfg::get_int(tc, "pad_token_id", c.pad_token_id);
        c.tie_word_embeddings = cfg::get_bool(tc, "tie_word_embeddings", false);
        cfg::read_rope_params(tc, c.rope_theta);

        c.is_sliding_layer = cfg::parse_layer_type_mask(
            tc, "layer_types", c.num_hidden_layers, "sliding_attention",
            [](int i) { return ((i % 4) != 3); });

        c.layer_rope_theta.assign(c.num_hidden_layers, 0.0f);
        if (tc.contains("layer_rope_theta") && tc["layer_rope_theta"].is_array()) {
            const auto& arr = tc["layer_rope_theta"].arr;
            for (int i = 0; i < c.num_hidden_layers && i < (int)arr.size(); ++i) {
                c.layer_rope_theta[i] = (float)arr[i].as_double(0.0);
            }
        } else {
            for (int i = 0; i < c.num_hidden_layers; ++i) {
                c.layer_rope_theta[i] = c.is_sliding_layer[i] ? c.rope_theta : 0.0f;
            }
        }
        return c;
    }

    static MuseGlimmerConfig load(const std::string& path) {
        return parse(cfg::load_json_file(path, "Cannot open MuseGlimmer config.json: "));
    }
};

inline void muse_glimmer_rmsnorm_cpu(const float* x, const float* w, float* out, int dim, float eps) {
    double ss = 0.0;
    for (int i = 0; i < dim; ++i) {
        double v = (double)x[i];
        ss += v * v;
    }
    const float inv_rms = 1.0f / std::sqrt((float)(ss / (double)dim) + eps);
    if (w) {
        for (int i = 0; i < dim; ++i) out[i] = x[i] * inv_rms * w[i];
    } else {
        for (int i = 0; i < dim; ++i) out[i] = x[i] * inv_rms;
    }
}

inline void muse_glimmer_centered_rmsnorm_cpu(const float* x, const float* w, float* out, int dim, float eps) {
    double ss = 0.0;
    for (int i = 0; i < dim; ++i) {
        double v = (double)x[i];
        ss += v * v;
    }
    const float inv_rms = 1.0f / std::sqrt((float)(ss / (double)dim) + eps);
    for (int i = 0; i < dim; ++i) {
        out[i] = x[i] * inv_rms * (1.0f + w[i]);
    }
}

inline void muse_glimmer_normed_embedding_cpu(const float* raw_row, float* out, int dim, float eps) {
    muse_glimmer_rmsnorm_cpu(raw_row, nullptr, out, dim, eps);
}

inline void muse_glimmer_qk_norm_cpu(
    const float* q_in, const float* k_in, float* q_out, float* k_out,
    int n_q_heads, int n_kv_heads, int head_dim, float eps, float qk_scale_factor) {
    for (int h = 0; h < n_q_heads; ++h) {
        const float* src = q_in + h * head_dim;
        float* dst = q_out + h * head_dim;
        muse_glimmer_rmsnorm_cpu(src, nullptr, dst, head_dim, eps);
        for (int d = 0; d < head_dim; ++d) dst[d] *= qk_scale_factor;
    }
    for (int h = 0; h < n_kv_heads; ++h) {
        muse_glimmer_rmsnorm_cpu(k_in + h * head_dim, nullptr, k_out + h * head_dim, head_dim, eps);
    }
}

inline void muse_glimmer_attn_gate_cpu(const float* attn_out, const float* gate_in, float* out, int n) {
    for (int i = 0; i < n; ++i) {
        const float sig = 1.0f / (1.0f + std::exp(-gate_in[i]));
        out[i] = attn_out[i] * sig;
    }
}

inline void muse_glimmer_logit_softcap_cpu(float* logits, int vocab, float output_multiplier, float softcap) {
    if (softcap > 0.0f) {
        const float scale = output_multiplier / softcap;
        for (int i = 0; i < vocab; ++i) {
            logits[i] = softcap * std::tanh(logits[i] * scale);
        }
    } else if (output_multiplier != 1.0f) {
        for (int i = 0; i < vocab; ++i) {
            logits[i] *= output_multiplier;
        }
    }
}

inline int muse_glimmer_dflash2_tap_layer_idx(int target_layer_id) {
    return target_layer_id - 1;
}

inline int muse_glimmer_default_draft_k(int requested_k, int block_size) {
    const int max_k = std::max(1, block_size - 1);
    if (requested_k <= 0) return max_k;
    return std::min(requested_k, max_k);
}

inline float muse_glimmer_dflash2_embed_eps() {
    return -1.0f;
}

inline DFlash2SelectParams muse_glimmer_dflash2_resolve_select_params(
    const DFlash2SelectParams* user_sp, float output_multiplier, float target_logit_softcap) {
    DFlash2SelectParams sp{};
    sp.inv_temp = 0.0f;
    sp.top_p = 1.0f;
    sp.top_k = 0;
    sp.softcap = 0.0f;
    sp.min_p = 0.0f;
    if (!user_sp || user_sp->inv_temp <= 0.0f) {
        return sp;
    }
    sp = *user_sp;
    const float mult = (output_multiplier > 0.0f) ? output_multiplier : 1.0f;
    const float eff_cap = (sp.softcap > 0.0f) ? sp.softcap : target_logit_softcap;
    sp.inv_temp = user_sp->inv_temp * mult;
    sp.softcap = (eff_cap > 0.0f) ? (eff_cap / mult) : 0.0f;
    return sp;
}

inline constexpr int muse_glimmer_rocm_choose_split_k(int N, int K, int rows_per_block, int cu_count) {
    if (N <= 0 || K < 256 || rows_per_block <= 0 || cu_count <= 0) return 1;
    const int base_blocks = (N + rows_per_block - 1) / rows_per_block;
    const int k_pairs = K >> 5;
    int target_blocks = 1024;
    int min_pairs_per_split = 8;
    int max_sk = 16;
    if (cu_count <= 64) {
        target_blocks = cu_count * 4;
        min_pairs_per_split = 16;
        max_sk = 16;
    } else {
        const int scaled = cu_count * 3;
        target_blocks = (scaled > 512) ? scaled : 512;
        min_pairs_per_split = 16;
        max_sk = 16;
    }
    if (base_blocks >= target_blocks || k_pairs < min_pairs_per_split * 2) return 1;
    int sk = 1;
    while (base_blocks * sk < target_blocks && (k_pairs / (sk * 2)) >= min_pairs_per_split && sk < max_sk) {
        sk <<= 1;
    }
    return sk;
}

inline constexpr bool muse_glimmer_rocm_use_fused_nvfp4_gemv(int M) {
    return M >= 1 && M <= 16;
}

inline constexpr bool muse_glimmer_rocm_verify_graph_eligible(
    bool use_hip_graph, bool profile_stages, int L, int slot_id, int max_slots) {
    return use_hip_graph && !profile_stages && L >= 2 && L <= 16 && slot_id >= 0 && slot_id < max_slots;
}

inline float muse_glimmer_e4m3_branchless(uint8_t code) {
    const uint32_t mag = static_cast<uint32_t>(code & 0x7Fu);
    const uint32_t sign = static_cast<uint32_t>(code & 0x80u) << 24;
    const float sub_f = static_cast<float>(mag) * 0x1p-9f;
    uint32_t sub_bits = 0u;
    std::memcpy(&sub_bits, &sub_f, sizeof(uint32_t));
    const uint32_t norm_bits = (mag << 20) + (120u << 23);
    const uint32_t bits = (mag == 0x7Fu) ? 0u : (sign | ((mag < 8u) ? sub_bits : norm_bits));
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(float));
    return out;
}

inline constexpr int muse_glimmer_dflash2_tap_layer_index(int target_layer_id) {
    return target_layer_id - 1;
}

inline DFlash2SelectParams muse_glimmer_resolve_dflash2_select_params(
    const DFlash2SelectParams* in, float target_output_mult, float target_logit_softcap,
    bool allow_stochastic = false) {
    DFlash2SelectParams sp{};
    if (allow_stochastic && in && in->inv_temp > 0.0f) {
        sp = *in;
        if (sp.softcap <= 0.0f) sp.softcap = target_logit_softcap;
        if (target_output_mult > 0.0f && target_output_mult != 1.0f) {
            sp.inv_temp *= target_output_mult;
            if (sp.softcap > 0.0f) {
                sp.softcap /= target_output_mult;
            }
        }
        return sp;
    }
    sp.inv_temp = 0.0f;
    sp.top_p = 1.0f;
    sp.top_k = 0;
    sp.min_p = 0.0f;
    sp.softcap = target_logit_softcap;
    return sp;
}

inline constexpr bool muse_glimmer_rocm_uma_should_spill_managed(
    bool is_integrated,
    size_t vram_free_b,
    size_t alloc_bytes,
    size_t vram_reserve_b = (1ull << 30)) {
    if (!is_integrated) return false;
    return vram_free_b < alloc_bytes || (vram_free_b - alloc_bytes) < vram_reserve_b;
}

inline size_t muse_glimmer_rocm_uma_vram_budget_bytes(
    size_t vram_free_b,
    size_t vram_total_b,
    bool is_integrated,
    size_t gtt_total_b,
    size_t gtt_used_b,
    const char* env_vram_budget_gb = nullptr,
    size_t host_avail_b = 0u,
    size_t gtt_os_margin_b = (2ull << 30)) {
    if (env_vram_budget_gb && env_vram_budget_gb[0] != '\0') {
        char* endp = nullptr;
        double gb = std::strtod(env_vram_budget_gb, &endp);
        if (endp != env_vram_budget_gb && gb > 0.0) {
            return static_cast<size_t>(gb * static_cast<double>(1ull << 30));
        }
    }
    size_t base = (vram_free_b > 0u) ? vram_free_b : vram_total_b;
    if (is_integrated && gtt_total_b > gtt_used_b) {
        size_t gtt_free = gtt_total_b - gtt_used_b;
        size_t usable_pool = (host_avail_b > 0u) ? std::min(gtt_free, host_avail_b) : gtt_free;
        if (usable_pool > gtt_os_margin_b) {
            base += (usable_pool - gtt_os_margin_b);
        }
    }
    return base;
}
static constexpr int kMgAttnMaxSplits = 32;
static constexpr int kMgAttnSplitkMaxT = 16;

inline constexpr int muse_glimmer_rocm_attn_num_splits(
    int T, int start_pos, int sliding_window, bool has_device_pos, bool has_scratch) {
    if (!has_scratch || T < 1 || T > kMgAttnSplitkMaxT) return 1;
    if (sliding_window > 0) return 1;
    if (has_device_pos) return 16;
    const int eff_k_len = start_pos + T;
    if (eff_k_len < 1024) return 1;
    if (eff_k_len >= 8192) return 32;
    return 16;
}

inline constexpr bool muse_glimmer_rocm_use_wmma_nvfp4(int M, int N, int K, bool is_gfx11_wmma) {
    return is_gfx11_wmma && M >= 2 && M <= 16 && N > 0 && K > 0 && (K & 31) == 0;
}

inline constexpr bool muse_glimmer_rocm_sampled_verify_gpu_eligible(int L, float min_p) {
    return L >= 1 && L <= kSampledVerifyMaxRows && min_p <= 0.0f;
}

inline constexpr bool muse_glimmer_rocm_use_gqa_wmma_attn(
    int T, int Hq, int Hkv, int HD, bool is_gfx11_wmma) {
    return is_gfx11_wmma && T >= 1 && T <= kMgAttnSplitkMaxT && HD == 128 &&
           Hkv > 0 && Hq > 0 && (Hq % Hkv) == 0 && (Hq / Hkv) == 16;
}

inline constexpr bool muse_glimmer_rocm_use_gqa_wmma_batch_attn(
    int B, int Hq, int Hkv, int HD, bool is_gfx11_wmma) {
    return is_gfx11_wmma && B >= 1 && B <= kMgAttnSplitkMaxT && HD == 128 &&
           Hkv > 0 && Hq > 0 && (Hq % Hkv) == 0 && (Hq / Hkv) == 16;
}

inline constexpr bool muse_glimmer_rocm_pinforge_global_kv_eligible(
    bool kv_int2, bool is_sliding, float rope_theta, int head_dim, int Hq = 32, int Hkv = 2) {
    if (!kv_int2 || is_sliding || rope_theta > 0.0f || head_dim != 128) return false;
    if (Hkv <= 0 || Hq <= 0 || (Hq % Hkv) != 0) return false;
    const int g = Hq / Hkv;
    return g <= 4 || g == 8 || g == 16;
}

inline constexpr bool muse_glimmer_rocm_cascade_prefix_eligible(
    int B, int common_prefix_len, int sliding_window, int Hq, int Hkv, int HD, bool is_gfx11_wmma) {
    return is_gfx11_wmma && B >= 2 && B <= kMgAttnSplitkMaxT && sliding_window == 0 &&
           common_prefix_len >= 512 && HD == 128 && Hkv > 0 && Hq > 0 &&
           (Hq % Hkv) == 0 && (Hq / Hkv) == 16;
}

inline int muse_glimmer_common_prefix_len(
    const std::vector<int32_t>* const* seqs, const int32_t* positions, int B) {
    if (!seqs || !positions || B < 2) return 0;
    int max_len = positions[0];
    for (int b = 0; b < B; ++b) {
        if (!seqs[b] || positions[b] <= 0) return 0;
        const int lim = std::min(positions[b], static_cast<int>(seqs[b]->size()));
        if (lim < max_len) max_len = lim;
    }
    if (max_len < 16) return 0;
    const auto& ref = *seqs[0];
    int common = max_len;
    for (int b = 1; b < B; ++b) {
        const auto& cur = *seqs[b];
        int match = 0;
        while (match < common && cur[match] == ref[match]) {
            ++match;
        }
        common = match;
        if (common < 16) return 0;
    }
    return common & ~15;
}

inline constexpr int muse_glimmer_rocm_gqa_attn_num_splits(
    int T, int start_pos, int sliding_window, bool has_device_pos, bool has_scratch, int max_splits) {
    if (!has_scratch || T < 1 || T > kMgAttnSplitkMaxT || max_splits < 8) return 1;
    if (sliding_window > 0) {
        if (has_device_pos) return (max_splits < 8) ? max_splits : 8;
        const int eff_k = (start_pos + T < sliding_window) ? (start_pos + T) : sliding_window;
        if (eff_k < 512) return 1;
        if (eff_k >= 1024) return (max_splits < 8) ? max_splits : 8;
        return 4;
    }
    if (has_device_pos) return (max_splits < 32) ? max_splits : 32;
    const int eff_k = start_pos + T;
    if (eff_k < 512) return 1;
    if (eff_k >= 8192) return (max_splits < 32) ? max_splits : 32;
    if (eff_k >= 2048) return (max_splits < 16) ? max_splits : 16;
    return 8;
}

inline constexpr bool muse_glimmer_use_gqa_splitk_attn(
    int rows, int Hq, int Hkv, int HD) {
    if (rows <= 0 || HD != 128 || Hkv <= 0 || Hq <= 0) return false;
    if ((Hq % Hkv) != 0) return false;
    const int g = Hq / Hkv;
    return g == 4 || g == 8 || g == 16;
}

inline constexpr int muse_glimmer_pad_n_128(int N) {
    return (N > 0) ? (((N + 127) / 128) * 128) : 0;
}

inline constexpr bool muse_glimmer_kv_int2_eligible(bool kv_int2, bool is_sliding, int HD, bool is_nope = true) {
    return kv_int2 && !is_sliding && is_nope && HD == 128;
}

inline constexpr bool muse_glimmer_use_cascade_prefix_attn(
    int B, int common_prefix_len, int sliding_window, int Hq, int Hkv, int HD) {
    if (B < 2 || common_prefix_len < 512 || sliding_window > 0) return false;
    return muse_glimmer_use_gqa_splitk_attn(B, Hq, Hkv, HD);
}

inline constexpr int muse_glimmer_cascade_prefix_splits(
    int B, int Hkv, int common_prefix_len, int max_splits) {
    if (B < 2 || Hkv <= 0 || common_prefix_len < 512 || max_splits < 2) return 0;
    const int cap = (max_splits - 1 < kMgAttnMaxSplits - 1) ? (max_splits - 1) : (kMgAttnMaxSplits - 1);
    int s = (common_prefix_len >= 8192) ? 24 : ((common_prefix_len >= 2048) ? 16 : 8);
    const int b_tiles = (B + 7) / 8;
    if (Hkv * b_tiles >= 4 && s > 16) s = 16;
    if (s > cap) s = cap;
    return (s < 1) ? 1 : s;
}

inline constexpr int muse_glimmer_gqa_splitk_num_splits(
    int rows, int Hkv, int pos_hint, int sliding_window,
    bool has_device_pos, bool has_scratch, int max_splits) {
    if (!has_scratch || rows <= 0 || Hkv <= 0 || max_splits <= 1) return 1;
    const int cap = (max_splits < kMgAttnMaxSplits) ? max_splits : kMgAttnMaxSplits;
    if (sliding_window > 0) {
        if (!has_device_pos) {
            const int eff_k = (pos_hint + 1 < sliding_window) ? (pos_hint + 1) : sliding_window;
            if (eff_k < 512) return 1;
        }
        const int target_blocks = 32;
        const int base = rows * Hkv;
        int s = (target_blocks + base - 1) / base;
        if (s > 8) s = 8;
        if (s > cap) s = cap;
        return (s < 1) ? 1 : s;
    }
    if (!has_device_pos) {
        const int eff_k = pos_hint + 1;
        if (eff_k < 512) return 1;
        int s = (eff_k >= 8192) ? 32 : ((eff_k >= 2048) ? 16 : 8);
        if (rows * Hkv >= 16 && s > 16) s = 16;
        if (rows * Hkv >= 32 && s > 8) s = 8;
        return (s > cap) ? cap : s;
    }
    int s = 32;
    if (rows * Hkv >= 4) s = 16;
    if (rows * Hkv >= 16) s = 8;
    return (s > cap) ? cap : s;
}

inline constexpr int muse_glimmer_rocm_wmma_split_k(int M, int N, int K, int cu_count) {
    if (M < 2 || M > 16 || N <= 0 || K < 1024 || (K & 255) != 0) return 1;
    const int blocks_n = (N + 63) / 64;
    const int target = (cu_count > 0) ? (cu_count * 4) : 160;
    if (blocks_n >= target) return 1;
    const int tiles_k = K >> 8;
    int sk = 1;
    while (blocks_n * sk < target && (tiles_k / (sk * 2)) >= 4 && sk < 8) {
        sk <<= 1;
    }
    return sk;
}

inline constexpr int muse_glimmer_rocm_edit_copy_max_k(
    int max_verify_m, int max_seq_len, int pos, int rem_tokens) {
    if (max_verify_m <= 1 || max_seq_len <= 1 || pos < 0 || rem_tokens <= 1) return 0;
    const int lim_m = max_verify_m - 1;
    const int lim_seq = max_seq_len - 1 - pos;
    const int lim_rem = rem_tokens - 1;
    if (lim_seq <= 0) return 0;
    int k = 15;
    if (lim_m < k) k = lim_m;
    if (lim_seq < k) k = lim_seq;
    if (lim_rem < k) k = lim_rem;
    return (k > 0) ? k : 0;
}

inline constexpr bool muse_glimmer_tp_graph_fits(
    int tp_size, bool rdma_active, int rows, int hidden_size, size_t rdma_slot_elems) {
    if (tp_size <= 1) return true;
    if (tp_size != 2 || !rdma_active || rows <= 0 || hidden_size <= 0 || rdma_slot_elems == 0u) {
        return false;
    }
    return static_cast<size_t>(rows) * static_cast<size_t>(hidden_size) <= rdma_slot_elems * 4u;
}

struct MuseGlimmerTpPlan {
    int tp_size = 1;
    int tp_rank = 0;
    int q_heads = 0;
    int q_head_start = 0;
    int kv_heads = 0;
    int kv_head_start = 0;
    int inter_local = 0;
    int inter_start = 0;
    int q_dim_local = 0;
    int kv_dim_local = 0;

    static MuseGlimmerTpPlan make(const MuseGlimmerConfig& cfg, int tp_size, int tp_rank) {
        if (tp_size < 1) {
            throw std::runtime_error("tp_size must be >= 1");
        }
        if (tp_rank < 0 || tp_rank >= tp_size) {
            throw std::runtime_error("tp_rank out of range");
        }
        if (cfg.head_dim <= 0 || (cfg.head_dim & 15) != 0) {
            throw std::runtime_error("MuseGlimmer head_dim must be positive and 16-aligned");
        }
        if (cfg.num_attention_heads <= 0 || (cfg.num_attention_heads % tp_size) != 0) {
            throw std::runtime_error("MuseGlimmer num_attention_heads not divisible by tp_size");
        }
        if (cfg.num_key_value_heads <= 0) {
            throw std::runtime_error("MuseGlimmer num_key_value_heads must be positive");
        }
        if (cfg.intermediate_size <= 0 || (cfg.intermediate_size % tp_size) != 0) {
            throw std::runtime_error("MuseGlimmer intermediate_size not divisible by tp_size");
        }

        MuseGlimmerTpPlan p;
        p.tp_size = tp_size;
        p.tp_rank = tp_rank;
        p.q_heads = cfg.num_attention_heads / tp_size;
        p.q_head_start = tp_rank * p.q_heads;
        p.q_dim_local = p.q_heads * cfg.head_dim;
        p.inter_local = cfg.intermediate_size / tp_size;
        p.inter_start = tp_rank * p.inter_local;

        if (tp_size > 1 && (p.inter_local % 64) != 0) {
            throw std::runtime_error("MuseGlimmer sharded intermediate_size must be 64-aligned for NVFP4");
        }
        if (tp_size > 1 && (p.q_dim_local % 64) != 0) {
            throw std::runtime_error("MuseGlimmer sharded q_dim must be 64-aligned for NVFP4");
        }

        if (cfg.num_key_value_heads >= tp_size && (cfg.num_key_value_heads % tp_size) == 0) {
            p.kv_heads = cfg.num_key_value_heads / tp_size;
            p.kv_head_start = tp_rank * p.kv_heads;
        } else if ((tp_size % cfg.num_key_value_heads) == 0) {
            p.kv_heads = 1;
            p.kv_head_start = (tp_rank * cfg.num_key_value_heads) / tp_size;
        } else {
            throw std::runtime_error("MuseGlimmer num_key_value_heads incompatible with tp_size");
        }
        p.kv_dim_local = p.kv_heads * cfg.head_dim;
        return p;
    }

    size_t kv_bytes_per_rank(
        const MuseGlimmerConfig& cfg,
        int max_seq_len,
        int max_batch_tokens,
        int n_slots) const {
        if (max_seq_len <= 0 || n_slots <= 0) return 0u;
        const size_t sliding_cap = static_cast<size_t>(cfg.sliding_kv_cap_for(max_seq_len, max_batch_tokens));
        const size_t full_cap = static_cast<size_t>(max_seq_len);
        const size_t n_sliding = static_cast<size_t>(cfg.num_sliding_layers());
        const size_t n_full = static_cast<size_t>(cfg.num_full_layers());
        const size_t per_tok_kv_bytes = static_cast<size_t>(kv_dim_local) * sizeof(uint16_t) * 2u;
        const size_t per_slot_bytes = (n_sliding * sliding_cap + n_full * full_cap) * per_tok_kv_bytes;
        return per_slot_bytes * static_cast<size_t>(n_slots);
    }

    double kv_bytes_per_token_per_rank(const MuseGlimmerConfig& cfg) const {
        return static_cast<double>(cfg.num_full_layers()) *
               static_cast<double>(kv_dim_local) * 2.0 * 2.0;
    }
};
}
