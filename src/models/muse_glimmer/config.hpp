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

    // Extra retained tokens affect the sliding KV ring only, never activation buffers.
    static int cuda_swa_slack(const char* value, bool eligible) {
        return eligible && value && std::strcmp(value, "1") == 0 ? 16384 : kDefaultSwaSlack;
    }

    int sliding_kv_cap_for(int max_seq_len, int max_batch_tokens,
                           int slack = kDefaultSwaSlack) const {
        if (sliding_window < 0) throw std::invalid_argument("Negative Muse sliding_window");
        const int keep = std::max(max_batch_tokens, std::max(slack, kDefaultSwaSlack));
        if (sliding_window >= max_seq_len || keep >= max_seq_len - sliding_window)
            return max_seq_len;
        return sliding_window + keep;
    }

    int inplace_max_truncate_for(int max_seq_len, int max_batch_tokens,
                                 int slack = kDefaultSwaSlack) const {
        const int cap = sliding_kv_cap_for(max_seq_len, max_batch_tokens, slack);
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
    const DFlash2SelectParams* user_sp, float output_multiplier, float target_logit_softcap,
    bool allow_stochastic = false) {
    DFlash2SelectParams sp{};
    sp.inv_temp = 0.0f;
    sp.top_p = 1.0f;
    sp.top_k = 0;
    sp.softcap = 0.0f;
    sp.min_p = 0.0f;
    if (!allow_stochastic || !user_sp || user_sp->inv_temp <= 0.0f) {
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
        const int mult = (K >= 8192) ? 6 : 3;
        const int scaled = cu_count * mult;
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
    sp.softcap = 0.0f;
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
static constexpr int kMgAttnT1FastMaxSplits = 48;
static constexpr int kMgAttnRocmMaxSplits = 64;
static constexpr int kMgAttnSplitkMaxT = 16;

inline constexpr bool muse_glimmer_rocm_fused_qkvg_load_eligible(int Qdim, int KVdim, int D) {
    return Qdim > 0 && KVdim > 0 && D > 0 &&
           (Qdim % 128) == 0 && (KVdim % 128) == 0 && (D % 64) == 0;
}

inline constexpr bool muse_glimmer_rocm_fused_gate_up_load_eligible(int I, int D) {
    return I > 0 && D > 0 && (I % 128) == 0 && (D % 64) == 0;
}

inline constexpr int muse_glimmer_rocm_t1_gqa_attn_num_splits(
    int Hkv, int pos_hint, int sliding_window,
    bool has_device_pos, bool has_scratch, int max_splits, int cu_count = 40) {
    if (!has_scratch || Hkv <= 0 || max_splits < 8) return 1;
    const int cap = (max_splits < kMgAttnRocmMaxSplits) ? max_splits : kMgAttnRocmMaxSplits;
    if (sliding_window > 0) {
        const int swa_cap = (cap < 32) ? cap : 32;
        if (has_device_pos) {
            const int target_cu = (cu_count > 0) ? cu_count : 40;
            int s = (target_cu + Hkv - 1) / Hkv;
            if (s < 8) s = 8;
            if (s > swa_cap) s = swa_cap;
            return s;
        }
        const int eff_k = (pos_hint + 1 < sliding_window) ? (pos_hint + 1) : sliding_window;
        if (eff_k < 256) return 1;
        int s = eff_k / 64;
        if (s < 4) s = 4;
        if (s > swa_cap) s = swa_cap;
        return s;
    }
    if (has_device_pos) return cap;
    const int eff_k = pos_hint + 1;
    if (eff_k < 256) return 1;
    int s = eff_k / 64;
    if (s < 8) s = 8;
    if (s > cap) s = cap;
    return s;
}

struct MuseGlimmerRocmPrefillOpts {
    bool fused_qkvg = true;
    bool fused_gate_up = true;
    bool last_layer_m1 = true;
    bool t1_high_splitk = false;
    bool prefill_cpu_topk64 = false;
};

inline bool muse_glimmer_rocm_parse_flag_default(const char* env_val, bool default_val) {
    if (!env_val || env_val[0] == '\0') return default_val;
    if (std::strcmp(env_val, "0") == 0 || std::strcmp(env_val, "false") == 0 ||
        std::strcmp(env_val, "off") == 0 || std::strcmp(env_val, "OFF") == 0) {
        return false;
    }
    if (std::strcmp(env_val, "1") == 0 || std::strcmp(env_val, "true") == 0 ||
        std::strcmp(env_val, "on") == 0 || std::strcmp(env_val, "ON") == 0) {
        return true;
    }
    return std::atoi(env_val) != 0;
}

inline MuseGlimmerRocmPrefillOpts muse_glimmer_rocm_prefill_opts_from_strings(
    const char* fused_qkvg_env,
    const char* fused_gate_up_env,
    const char* last_layer_m1_env,
    const char* t1_high_splitk_env,
    const char* prefill_cpu_topk64_env) {
    MuseGlimmerRocmPrefillOpts o{};
    o.fused_qkvg = muse_glimmer_rocm_parse_flag_default(fused_qkvg_env, true);
    o.fused_gate_up = muse_glimmer_rocm_parse_flag_default(fused_gate_up_env, true);
    o.last_layer_m1 = muse_glimmer_rocm_parse_flag_default(last_layer_m1_env, true);
    o.t1_high_splitk = muse_glimmer_rocm_parse_flag_default(t1_high_splitk_env, false);
    o.prefill_cpu_topk64 = (prefill_cpu_topk64_env &&
                            prefill_cpu_topk64_env[0] == '1' &&
                            prefill_cpu_topk64_env[1] == '\0');
    return o;
}

inline MuseGlimmerRocmPrefillOpts muse_glimmer_rocm_prefill_opts_from_env() {
    return muse_glimmer_rocm_prefill_opts_from_strings(
        std::getenv("WARPGRID_MG_PREFILL_FUSED_QKVG"),
        std::getenv("WARPGRID_MG_PREFILL_FUSED_GATE_UP"),
        std::getenv("WARPGRID_MG_PREFILL_LAST_LAYER_M1"),
        std::getenv("WARPGRID_MG_ROCM_T1_HIGH_SPLITK"),
        std::getenv("WARPGRID_MG_PREFILL_CPU_TOPK64"));
}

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

inline constexpr bool muse_glimmer_rocm_use_cdna_mfma_nvfp4(int M, int N, int K, bool is_cdna_mfma) {
    return is_cdna_mfma && M >= 2 && M <= 64 && N > 0 && K > 0 && (K & 31) == 0;
}

inline constexpr int muse_glimmer_rocm_default_max_chunk(
    int current_max_batch, bool max_chunk_explicit, bool is_cdna_large_vram, uint64_t total_global_mem) {
    if (!max_chunk_explicit && current_max_batch == 2048 && is_cdna_large_vram &&
        total_global_mem >= (96ull << 30)) {
        return 4096;
    }
    return current_max_batch;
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

inline constexpr bool muse_glimmer_rocm_use_gqa_cdna_batch_attn(
    int B, int Hq, int Hkv, int HD, bool is_cdna_mfma) {
    return is_cdna_mfma && B >= 1 && B <= 64 && HD == 128 &&
           Hkv > 0 && Hq > 0 && (Hq % Hkv) == 0 && (Hq / Hkv) == 16;
}

inline constexpr bool muse_glimmer_rocm_pinforge_global_kv_eligible(
    bool kv_int2, bool is_sliding, float rope_theta, int head_dim, int Hq = 32, int Hkv = 2) {
    if (!kv_int2 || is_sliding || rope_theta > 0.0f || head_dim != 128) return false;
    if (Hkv <= 0 || Hq <= 0 || (Hq % Hkv) != 0) return false;
    const int g = Hq / Hkv;
    return g <= 4 || g == 8 || g == 16;
}

inline constexpr int kMgPinForgeBf16PrefixCap = 3072;

inline constexpr bool muse_glimmer_pinforge_use_bf16_prefix(
    bool use_pf, bool has_bf16_prefix, bool prefix_valid,
    int max_end_pos, bool graph_capture) {
    return use_pf && has_bf16_prefix && prefix_valid && !graph_capture &&
           max_end_pos > 0 && max_end_pos <= kMgPinForgeBf16PrefixCap;
}

inline constexpr bool muse_glimmer_pinforge_needs_mu_k_refresh(
    bool use_pf, bool has_bf16_prefix, bool prefix_valid,
    int mu_k_tokens, int start_pos, int T, bool force_int2 = false) {
    if (!use_pf || !has_bf16_prefix || !prefix_valid) return false;
    if (start_pos <= 0 || T <= 0) return false;
    const int prefix_len = (start_pos < kMgPinForgeBf16PrefixCap) ? start_pos : kMgPinForgeBf16PrefixCap;
    return mu_k_tokens < prefix_len && (force_int2 || (start_pos + T) > kMgPinForgeBf16PrefixCap);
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
    bool has_device_pos, bool has_scratch, int max_splits,
    bool batch_attn_fast = false, int sm_count = 188) {
    if (!has_scratch || rows <= 0 || Hkv <= 0 || max_splits <= 1) return 1;
    const int cap = (max_splits < kMgAttnMaxSplits) ? max_splits : kMgAttnMaxSplits;
    if (batch_attn_fast && rows >= 2) {
        if (!has_device_pos) {
            const int eff_k = (sliding_window > 0 && pos_hint + 1 > sliding_window)
                                  ? sliding_window
                                  : (pos_hint + 1);
            if (eff_k < 512) return 1;
        }
        const int target_blocks = (sm_count > 32) ? sm_count : 188;
        const int base = rows * Hkv;
        int s = (target_blocks + base - 1) / base;
        const int fast_cap = (cap < 16) ? cap : 16;
        if (s > fast_cap) s = fast_cap;
        return (s < 1) ? 1 : s;
    }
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

inline bool muse_glimmer_parse_env_flag(const char* env_val, bool default_val = false) {
    if (!env_val || env_val[0] == '\0') return default_val;
    const char* p = env_val;
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') ++p;
    if (*p == '\0') return default_val;
    char* endp = nullptr;
    const long v = std::strtol(p, &endp, 10);
    if (endp == p) return false;
    while (*endp == ' ' || *endp == '\t' || *endp == '\r' || *endp == '\n') ++endp;
    return (*endp == '\0' && v > 0);
}

inline int muse_glimmer_parse_coal256_pipe_mode(const char* env_val) {
    if (!env_val || env_val[0] == '\0') return 0;
    const char* p = env_val;
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') ++p;
    if (*p == '\0') return 0;
    char* endp = nullptr;
    const long v = std::strtol(p, &endp, 10);
    if (endp == p) return 0;
    while (*endp == ' ' || *endp == '\t' || *endp == '\r' || *endp == '\n') ++endp;
    if (*endp != '\0' || v <= 0) return 0;
    return 1;
}

inline bool muse_glimmer_parse_coal256_pipe(const char* env_val) {
    return muse_glimmer_parse_coal256_pipe_mode(env_val) > 0;
}

inline bool muse_glimmer_parse_coal256_v2(const char* env_val) {
    return muse_glimmer_parse_env_flag(env_val, false);
}

inline bool muse_glimmer_parse_coal256_v3(const char* env_val) {
    return muse_glimmer_parse_env_flag(env_val, true);
}

inline constexpr int muse_glimmer_c1_verify_o_proj_max_splitk(bool use_coal256_v3) {
    return use_coal256_v3 ? 2 : 4;
}

inline constexpr int muse_glimmer_c1_verify_down_proj_max_splitk(bool use_coal256_v3) {
    return use_coal256_v3 ? 3 : 4;
}

inline bool muse_glimmer_parse_gate_up_sk2(const char* env_val) {
    return muse_glimmer_parse_env_flag(env_val, true);
}

inline int muse_glimmer_parse_ffn_w4a4_tc_mode(const char* env_val) {
    if (!env_val || env_val[0] == '\0') return 0;
    const char* p = env_val;
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') ++p;
    if (*p == '\0') return 0;
    char* endp = nullptr;
    const long v = std::strtol(p, &endp, 10);
    if (endp == p) return 0;
    while (*endp == ' ' || *endp == '\t' || *endp == '\r' || *endp == '\n') ++endp;
    if (*endp != '\0' || v <= 0) return 0;
    if (v >= 7) return 7;
    return (int)v;
}

inline bool muse_glimmer_parse_ffn_w4a4_tc(const char* env_val) {
    return muse_glimmer_parse_ffn_w4a4_tc_mode(env_val) > 0;
}

inline int muse_glimmer_parse_w4a4_act_scale_mode(const char* env_val) {
    if (!env_val || env_val[0] == '\0') return 2;
    const char* p = env_val;
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') ++p;
    if (*p == '\0') return 2;
    auto eq_ci = [](const char* s, const char* lit) -> bool {
        while (*lit) {
            unsigned char a = static_cast<unsigned char>(*s);
            unsigned char b = static_cast<unsigned char>(*lit);
            if (a >= 'A' && a <= 'Z') a = static_cast<unsigned char>(a - 'A' + 'a');
            if (a != b) return false;
            ++s;
            ++lit;
        }
        while (*s == ' ' || *s == '\t' || *s == '\r' || *s == '\n') ++s;
        return *s == '\0';
    };
    if (eq_ci(p, "0") || eq_ci(p, "false") || eq_ci(p, "off") || eq_ci(p, "no")) return 0;
    if (eq_ci(p, "1") || eq_ci(p, "true") || eq_ci(p, "on") || eq_ci(p, "yes") || eq_ci(p, "static")) return 1;
    if (eq_ci(p, "2") || eq_ci(p, "dyn") || eq_ci(p, "dynamic")) return 2;
    char* endp = nullptr;
    const long v = std::strtol(p, &endp, 10);
    if (endp == p) return 2;
    while (*endp == ' ' || *endp == '\t' || *endp == '\r' || *endp == '\n') ++endp;
    if (*endp != '\0') return 2;
    if (v <= 0) return 0;
    if (v == 1) return 1;
    return 2;
}

inline bool muse_glimmer_parse_w4a4_act_scale(const char* env_val) {
    return muse_glimmer_parse_w4a4_act_scale_mode(env_val) > 0;
}

inline constexpr float muse_glimmer_w4a4_act_pre_scale(
    bool use_act_scale, float loaded_input_scale, float fallback_pre_scale) {
    if (!use_act_scale) return 1.0f;
    if (loaded_input_scale > 0.0f) {
        const float inv = 1.0f / loaded_input_scale;
        if (inv < 0.015625f) return 0.015625f;
        if (inv > 1024.0f) return 1024.0f;
        return inv;
    }
    return (fallback_pre_scale > 0.0f) ? fallback_pre_scale : 1.0f;
}

inline int muse_glimmer_parse_batch_decode_fast(const char* env_val) {
    if (!env_val || env_val[0] == '\0') return 0;
    const char* p = env_val;
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') ++p;
    if (*p == '\0') return 0;
    char* endp = nullptr;
    const long v = std::strtol(p, &endp, 10);
    if (endp == p) return 0;
    while (*endp == ' ' || *endp == '\t' || *endp == '\r' || *endp == '\n') ++endp;
    if (*endp != '\0' || v <= 0) return 0;
    if (v >= 3) return 3;
    return (v == 2) ? 2 : 1;
}

inline constexpr int muse_glimmer_o_proj_max_splitk(int batch_decode_fast_mode) {
    return (batch_decode_fast_mode >= 2) ? 2 : 4;
}

inline constexpr int muse_glimmer_down_proj_max_splitk(int batch_decode_fast_mode) {
    return (batch_decode_fast_mode >= 3) ? 3 : 4;
}

inline bool muse_glimmer_parse_radix_splitv(const char* env_val) {
    return muse_glimmer_parse_env_flag(env_val, false);
}

inline bool muse_glimmer_parse_prefill_ragged(const char* env_val) {
    return muse_glimmer_parse_env_flag(env_val, false);
}

inline int muse_glimmer_parse_prefill_coalesce_us(const char* env_val) {
    if (!env_val || env_val[0] == '\0') return 0;
    const char* p = env_val;
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') ++p;
    if (*p == '\0') return 0;
    char* endp = nullptr;
    const long v = std::strtol(p, &endp, 10);
    if (endp == p) return 0;
    while (*endp == ' ' || *endp == '\t' || *endp == '\r' || *endp == '\n') ++endp;
    if (*endp != '\0' || v <= 0) return 0;
    return (v > 500000L) ? 500000 : static_cast<int>(v);
}

inline constexpr bool muse_glimmer_batch_decode_use_gate_up_sk2(
    int batch_decode_fast_mode, bool use_gate_up_sk2) {
    if (batch_decode_fast_mode == 1) return true;
    if (batch_decode_fast_mode >= 2) return use_gate_up_sk2;
    return false;
}

inline int muse_glimmer_parse_batch_attn_fast_mode(const char* env_val) {
    if (!env_val || env_val[0] == '\0') return 0;
    const char* p = env_val;
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') ++p;
    if (*p == '\0') return 0;
    char* endp = nullptr;
    const long v = std::strtol(p, &endp, 10);
    if (endp == p) return 0;
    while (*endp == ' ' || *endp == '\t' || *endp == '\r' || *endp == '\n') ++endp;
    if (*endp != '\0' || v <= 0) return 0;
    return (v >= 2) ? 2 : 1;
}

inline bool muse_glimmer_parse_batch_attn_fast(const char* env_val) {
    return muse_glimmer_parse_batch_attn_fast_mode(env_val) > 0;
}

inline constexpr bool muse_glimmer_gqa16_splitk_tc_eligible(
    int Hq, int Hkv, int HD, int kv_cap) {
    return HD == 128 && kv_cap > 0 && Hkv > 0 && Hq == Hkv * 16;
}

inline int muse_glimmer_parse_verify_fast_epilogue_mode(const char* env_val) {
    if (!env_val || env_val[0] == '\0') return 2;
    const char* p = env_val;
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') ++p;
    if (*p == '\0') return 2;
    char* endp = nullptr;
    const long v = std::strtol(p, &endp, 10);
    if (endp == p) return 0;
    while (*endp == ' ' || *endp == '\t' || *endp == '\r' || *endp == '\n') ++endp;
    if (*endp != '\0' || v <= 0) return 0;
    return (v >= 2) ? 2 : 1;
}

inline bool muse_glimmer_parse_verify_fast_epilogue(const char* env_val) {
    return muse_glimmer_parse_verify_fast_epilogue_mode(env_val) > 0;
}

inline bool muse_glimmer_parse_vcap_dense_prior(const char* env_val) {
    return muse_glimmer_parse_env_flag(env_val, false);
}

inline constexpr bool muse_glimmer_gate_up_sk2_eligible(
    bool gate_up_sk2, bool coal256_v2, int M, int inter, int K) {
    return gate_up_sk2 && coal256_v2 && M >= 2 && M <= 16 &&
           inter > 0 && K >= 512 && (K & 255) == 0;
}

inline constexpr int muse_glimmer_verify_splitk_tc_layer_splits(
    int base_splits, bool is_sliding, bool layer_aware) {
    if (base_splits <= 0) return 0;
    if (layer_aware && is_sliding && base_splits > 16) return 16;
    return base_splits;
}

inline constexpr bool muse_glimmer_ffn_w4a4_tc_eligible(
    bool enabled, bool has_sm120_tc, int M, int D, int I) {
    return enabled && has_sm120_tc && M >= 2 && M <= 16 &&
           D > 0 && I > 0 && (D & 127) == 0 && (I & 127) == 0;
}

inline constexpr bool muse_glimmer_o_w4a4_tc_eligible(
    int mode, bool has_sm120_tc, int M, int D, int Qdim) {
    const bool enable_o = (mode == 2 || mode == 3 || mode == 4 || mode == 7);
    return enable_o && has_sm120_tc && M >= 2 && M <= 16 &&
           D > 0 && Qdim > 0 && Qdim <= D && (D & 127) == 0 && (Qdim & 127) == 0;
}

inline constexpr bool muse_glimmer_qkvg_w4a4_tc_eligible(
    int mode, bool has_sm120_tc, int M, int D, int Qdim, int KVdim) {
    const bool enable_qkvg = (mode == 3 || mode == 4 || mode == 6);
    return enable_qkvg && has_sm120_tc && M >= 2 && M <= 16 &&
           D > 0 && Qdim > 0 && KVdim > 0 && (D & 127) == 0;
}

inline constexpr bool muse_glimmer_lm_head_w4a4_tc_eligible(
    int mode, bool has_sm120_tc, int M, int V, int D) {
    const bool enable_lm = (mode >= 4);
    return enable_lm && has_sm120_tc && M >= 2 && M <= 16 &&
           V > 0 && D > 0 && (D & 255) == 0;
}

inline constexpr bool muse_glimmer_fused_lm_head_argmax_eligible(
    bool enabled, int decode_lt_lm_head_min_b, int M, int V, int K,
    float global_scale, float output_multiplier) {
    return enabled && decode_lt_lm_head_min_b == 0 && M >= 2 && M <= 16 &&
           V > 0 && K > 0 && (K & 255) == 0 &&
           global_scale > 0.0f && output_multiplier > 0.0f;
}

inline int muse_glimmer_parse_decode_lt_lm_head_min_b(const char* env_val, int default_val = 4) {
    if (!env_val || env_val[0] == '\0') return default_val;
    const char* p = env_val;
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') ++p;
    if (*p == '\0') return default_val;
    char* endp = nullptr;
    const long v = std::strtol(p, &endp, 10);
    if (endp == p) return default_val;
    while (*endp == ' ' || *endp == '\t' || *endp == '\r' || *endp == '\n') ++endp;
    if (*endp != '\0') return default_val;
    if (v <= 0) return 0;
    return (v > 1000000L) ? 1000000 : static_cast<int>(v);
}

inline int muse_glimmer_parse_verify_splitk_tc_splits(const char* env_val) {
    if (!env_val || env_val[0] == '\0') return 0;
    const char* p = env_val;
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') ++p;
    if (*p == '\0') return 0;
    char* endp = nullptr;
    const long v = std::strtol(p, &endp, 10);
    if (endp == p) return 0;
    while (*endp == ' ' || *endp == '\t' || *endp == '\r' || *endp == '\n') ++endp;
    if (*endp != '\0' || v <= 0) return 0;
    if (v == 1) return kMgAttnMaxSplits;
    if (v <= 4) return 4;
    if (v <= 8) return 8;
    if (v <= 16) return 16;
    return kMgAttnMaxSplits;
}

inline bool muse_glimmer_parse_df2_tc_attn(const char* env_val) {
    return muse_glimmer_parse_env_flag(env_val, true);
}

inline constexpr bool muse_glimmer_verify_splitk_tc_eligible(
    int num_splits, int T, int Hq, int Hkv, int HD,
    int max_rows, int max_Hq, int max_splits) {
    const bool valid_splits = (num_splits == 4 || num_splits == 8 || num_splits == 16 || num_splits == 32);
    if (!valid_splits) return false;
    if (T < 2 || T > kMgAttnSplitkMaxT || HD != 128) return false;
    if (Hq <= 0 || Hkv <= 0 || (Hq % Hkv) != 0 || ((Hq / Hkv) % 8) != 0) return false;
    return max_rows >= T && max_Hq >= Hq && max_splits >= num_splits;
}

inline constexpr bool muse_glimmer_df2_tc_attn_eligible(
    int B, int block_size, int n_heads, int n_kv_heads, int head_dim) {
    return B >= 2 && B <= 16 && B <= block_size && head_dim == 128 &&
           n_kv_heads > 0 && n_heads == n_kv_heads * 4;
}

static constexpr int kMgT1ArgmaxSplits = 128;
static constexpr int kMgVerifyArgmaxSplits = 12;

struct MuseGlimmerT1ExactConfig {
    int attn_fast = 0;       // 0=OFF, 1=2-Q-group HPW=2 (0 bit_diff), 2=2-Q-group + SWA S<=32, 3=2-Q-group + SWA/Full S<=48, 4=BF16 TC GQA-16 S<=48, 5=Q16 1-warp/head + sh_fac merge (S=8/32, 0 bit_diff vs 0/1), 6=Q16 1-warp/head + sh_fac merge (S<=48, 0 bit_diff vs 3)
    int gemv_fast = 0;       // 0=OFF, 1=wave-matched T=1 NVFP4 GEMVs (0 bit_diff)
    bool argmax_par = false; // false=OFF, true=2-stage Split-V argmax + pinned H2D/D2H (0 bit_diff)

    constexpr bool any_enabled() const {
        return attn_fast > 0 || gemv_fast > 0 || argmax_par;
    }
};

inline constexpr int muse_glimmer_t1_resolve_mode(int specific_val, int master_val, int max_mode) {
    int v = (specific_val >= 0) ? specific_val : ((master_val > 0) ? 1 : 0);
    if (v < 0) v = 0;
    if (v > max_mode) v = max_mode;
    return v;
}

inline constexpr MuseGlimmerT1ExactConfig muse_glimmer_t1_exact_resolve(
    int master_val, int attn_val, int gemv_val, int argmax_val) {
    MuseGlimmerT1ExactConfig c{};
    c.attn_fast = muse_glimmer_t1_resolve_mode(attn_val, master_val, 6);
    c.gemv_fast = muse_glimmer_t1_resolve_mode(gemv_val, master_val, 1);
    c.argmax_par = (muse_glimmer_t1_resolve_mode(argmax_val, master_val, 1) != 0);
    return c;
}

inline constexpr int muse_glimmer_cuda_attn_splitk_max_splits(int t1_attn_fast_mode) {
    return (t1_attn_fast_mode == 3 || t1_attn_fast_mode == 4 || t1_attn_fast_mode >= 6)
               ? kMgAttnT1FastMaxSplits
               : kMgAttnMaxSplits;
}

inline int muse_glimmer_parse_opt_int_str(const char* ev) {
    if (!ev || ev[0] == '\0') return -1;
    const char* p = ev;
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') ++p;
    if (*p == '\0') return -1;
    char* endp = nullptr;
    const long v = std::strtol(p, &endp, 10);
    if (endp == p) return -1;
    while (*endp == ' ' || *endp == '\t' || *endp == '\r' || *endp == '\n') ++endp;
    if (*endp != '\0') return -1;
    if (v < 0) return 0;
    return (v > 1000000L) ? 1000000 : static_cast<int>(v);
}

inline int muse_glimmer_parse_opt_env_int(const char* name) {
    if (!name || name[0] == '\0') return -1;
    return muse_glimmer_parse_opt_int_str(std::getenv(name));
}

inline MuseGlimmerT1ExactConfig muse_glimmer_t1_exact_from_env() {
    const int master_raw = muse_glimmer_parse_opt_env_int("WARPGRID_MG_T1_EXACT");
    const int master = (master_raw > 0) ? 1 : 0;
    const int attn = muse_glimmer_parse_opt_env_int("WARPGRID_MG_T1_ATTN_FAST");
    const int gemv = muse_glimmer_parse_opt_env_int("WARPGRID_MG_T1_GEMV_FAST");
    const int argmax = muse_glimmer_parse_opt_env_int("WARPGRID_MG_T1_ARGMAX_PAR");
    return muse_glimmer_t1_exact_resolve(master, attn, gemv, argmax);
}

inline constexpr bool muse_glimmer_t1_attn_use_q2(
    int T, int Hq, int Hkv, int HD, int attn_fast_mode) {
    return attn_fast_mode >= 1 && attn_fast_mode <= 3 && T == 1 && HD == 128 &&
           Hkv > 0 && Hq > 0 && (Hq % Hkv) == 0 && (Hq / Hkv) == 16;
}

inline constexpr bool muse_glimmer_t1_attn_use_tc(
    int T, int Hq, int Hkv, int HD, int kv_cap, int attn_fast_mode) {
    return attn_fast_mode == 4 && T == 1 &&
           muse_glimmer_gqa16_splitk_tc_eligible(Hq, Hkv, HD, kv_cap);
}

inline constexpr bool muse_glimmer_t1_attn_use_q16(
    int T, int Hq, int Hkv, int HD, int kv_cap, int attn_fast_mode) {
    return (attn_fast_mode == 5 || attn_fast_mode == 6) && T == 1 && HD == 128 &&
           kv_cap > 0 && Hkv > 0 && Hq > 0 && (Hq % Hkv) == 0 && (Hq / Hkv) == 16;
}

inline constexpr int muse_glimmer_gqa_splitk_t1_num_splits(
    int Hkv, int pos_hint, int sliding_window,
    bool has_device_pos, bool has_scratch, int max_splits, int attn_fast_mode) {
    if ((attn_fast_mode == 3 || attn_fast_mode == 4 || attn_fast_mode >= 6) &&
        has_scratch && Hkv > 0 && max_splits > 1) {
        const int cap = (max_splits < kMgAttnT1FastMaxSplits) ? max_splits : kMgAttnT1FastMaxSplits;
        if (!has_device_pos) {
            const int eff_k = (sliding_window > 0 && pos_hint + 1 > sliding_window)
                                  ? sliding_window
                                  : (pos_hint + 1);
            if (eff_k < 512) return 1;
            int s = eff_k / 32;
            if (s < 8) s = 8;
            if (s > cap) s = cap;
            return s;
        }
        return cap;
    }
    if (attn_fast_mode == 2 && sliding_window > 0 && has_scratch && Hkv > 0 && max_splits > 1) {
        const int cap = (max_splits < kMgAttnMaxSplits) ? max_splits : kMgAttnMaxSplits;
        if (!has_device_pos) {
            const int eff_k = (pos_hint + 1 < sliding_window) ? (pos_hint + 1) : sliding_window;
            if (eff_k < 512) return 1;
            int s = eff_k / 64;
            if (s < 8) s = 8;
            if (s > cap) s = cap;
            return s;
        }
        return cap;
    }
    return muse_glimmer_gqa_splitk_num_splits(
        1, Hkv, pos_hint, sliding_window, has_device_pos, has_scratch, max_splits);
}

enum class MuseGlimmerT1GemvOp : int {
    Linear = 0,
    Qkvg = 1,
    GateUpSwiGlu = 2,
    LmHeadSoftcap = 3,
};

struct MuseGlimmerT1GemvLaunch {
    int warps_per_block = 8;
    int rows_per_warp = 4;
};

inline constexpr MuseGlimmerT1GemvLaunch muse_glimmer_t1_gemv_plan(
    MuseGlimmerT1GemvOp op, int N, int K, int sm_count = 188) {
    if (N <= 0 || K <= 0 || K > 20480 || (K & 31) != 0) {
        return MuseGlimmerT1GemvLaunch{8, (op == MuseGlimmerT1GemvOp::GateUpSwiGlu) ? 2 : 4};
    }
    const int sms = (sm_count > 0) ? sm_count : 188;
    if (op == MuseGlimmerT1GemvOp::Linear) {
        int warps = (N + 2 * sms - 1) / (2 * sms);
        if (warps < 4) warps = 4;
        if (warps > 18) warps = 16;
        return MuseGlimmerT1GemvLaunch{warps, 2};
    }
    if (op == MuseGlimmerT1GemvOp::Qkvg) {
        int warps = 16;
        if (N <= sms * 24) {
            warps = (N + 2 * sms - 1) / (2 * sms);
        } else if (N <= sms * 48) {
            warps = (N + 4 * sms - 1) / (4 * sms);
        }
        if (warps < 4) warps = 4;
        if (warps > 16) warps = 16;
        return MuseGlimmerT1GemvLaunch{warps, 2};
    }
    if (op == MuseGlimmerT1GemvOp::GateUpSwiGlu) {
        int warps = (N + 6 * sms - 1) / (6 * sms);
        if (warps < 4) warps = 4;
        if (warps > 18) warps = 16;
        return MuseGlimmerT1GemvLaunch{warps, 2};
    }
    int warps = 16;
    if (N < sms * 64) {
        warps = (N + 4 * sms - 1) / (4 * sms);
        if (warps < 4) warps = 4;
        if (warps > 16) warps = 16;
    }
    return MuseGlimmerT1GemvLaunch{warps, 4};
}

inline constexpr bool muse_glimmer_t1_argmax_par_eligible(bool enabled, int V) {
    return enabled && V >= 4096;
}

inline bool muse_glimmer_parse_verify_argmax_par(const char* env_val) {
    return muse_glimmer_parse_env_flag(env_val, false);
}

inline constexpr bool muse_glimmer_verify_argmax_par_eligible(
    bool enabled, int rows, int max_rows, int V) {
    return enabled && rows >= 2 && rows <= max_rows && V >= 4096;
}

inline bool muse_glimmer_parse_df2_fix_swa(const char* env_val) {
    return muse_glimmer_parse_env_flag(env_val, true);
}

inline bool muse_glimmer_parse_df2_fast_commit(const char* env_val) {
    return muse_glimmer_parse_env_flag(env_val, true);
}

inline int muse_glimmer_parse_prefill_fast_mode(const char* env_val) {
    if (!env_val || env_val[0] == '\0') return 0;
    const char* p = env_val;
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') ++p;
    if (*p == '\0') return 0;
    char* endp = nullptr;
    const long v = std::strtol(p, &endp, 10);
    if (endp == p) return 0;
    while (*endp == ' ' || *endp == '\t' || *endp == '\r' || *endp == '\n') ++endp;
    if (*endp != '\0' || v <= 0) return 0;
    if (v >= 5) return 5;
    if (v == 4) return 4;
    if (v == 3) return 3;
    return (v == 2) ? 2 : 1;
}

#define MUSE_GLIMMER_E4M3_INV_LUT_VALUES \
    0.0f, 512.0f, 256.0f, 170.666672f, 128.0f, 102.400002f, 85.3333359f, 73.1428604f, \
    64.0f, 56.8888893f, 51.2000008f, 46.5454559f, 42.6666679f, 39.3846169f, 36.5714302f, 34.1333351f, \
    32.0f, 28.4444447f, 25.6000004f, 23.272728f, 21.333334f, 19.6923084f, 18.2857151f, 17.0666676f, \
    16.0f, 14.2222223f, 12.8000002f, 11.636364f, 10.666667f, 9.84615421f, 9.14285755f, 8.53333378f, \
    8.0f, 7.11111116f, 6.4000001f, 5.81818199f, 5.33333349f, 4.92307711f, 4.57142878f, 4.26666689f, \
    4.0f, 3.55555558f, 3.20000005f, 2.909091f, 2.66666675f, 2.46153855f, 2.28571439f, 2.13333344f, \
    2.0f, 1.77777779f, 1.60000002f, 1.4545455f, 1.33333337f, 1.23076928f, 1.14285719f, 1.06666672f, \
    1.0f, 0.888888896f, 0.800000012f, 0.727272749f, 0.666666687f, 0.615384638f, 0.571428597f, 0.533333361f, \
    0.5f, 0.444444448f, 0.400000006f, 0.363636374f, 0.333333343f, 0.307692319f, 0.285714298f, 0.266666681f, \
    0.25f, 0.222222224f, 0.200000003f, 0.181818187f, 0.166666672f, 0.15384616f, 0.142857149f, 0.13333334f, \
    0.125f, 0.111111112f, 0.100000001f, 0.0909090936f, 0.0833333358f, 0.0769230798f, 0.0714285746f, 0.0666666701f, \
    0.0625f, 0.055555556f, 0.0500000007f, 0.0454545468f, 0.0416666679f, 0.0384615399f, 0.0357142873f, 0.0333333351f, \
    0.03125f, 0.027777778f, 0.0250000004f, 0.0227272734f, 0.020833334f, 0.0192307699f, 0.0178571437f, 0.0166666675f, \
    0.015625f, 0.013888889f, 0.0125000002f, 0.0113636367f, 0.010416667f, 0.00961538497f, 0.00892857183f, 0.00833333377f, \
    0.0078125f, 0.0069444445f, 0.00625000009f, 0.00568181835f, 0.00520833349f, 0.00480769249f, 0.00446428591f, 0.00416666688f, \
    0.00390625f, 0.00347222225f, 0.00312500005f, 0.00284090918f, 0.00260416674f, 0.00240384624f, 0.00223214296f, 0.0f, \
    0.0f, -512.0f, -256.0f, -170.666672f, -128.0f, -102.400002f, -85.3333359f, -73.1428604f, \
    -64.0f, -56.8888893f, -51.2000008f, -46.5454559f, -42.6666679f, -39.3846169f, -36.5714302f, -34.1333351f, \
    -32.0f, -28.4444447f, -25.6000004f, -23.272728f, -21.333334f, -19.6923084f, -18.2857151f, -17.0666676f, \
    -16.0f, -14.2222223f, -12.8000002f, -11.636364f, -10.666667f, -9.84615421f, -9.14285755f, -8.53333378f, \
    -8.0f, -7.11111116f, -6.4000001f, -5.81818199f, -5.33333349f, -4.92307711f, -4.57142878f, -4.26666689f, \
    -4.0f, -3.55555558f, -3.20000005f, -2.909091f, -2.66666675f, -2.46153855f, -2.28571439f, -2.13333344f, \
    -2.0f, -1.77777779f, -1.60000002f, -1.4545455f, -1.33333337f, -1.23076928f, -1.14285719f, -1.06666672f, \
    -1.0f, -0.888888896f, -0.800000012f, -0.727272749f, -0.666666687f, -0.615384638f, -0.571428597f, -0.533333361f, \
    -0.5f, -0.444444448f, -0.400000006f, -0.363636374f, -0.333333343f, -0.307692319f, -0.285714298f, -0.266666681f, \
    -0.25f, -0.222222224f, -0.200000003f, -0.181818187f, -0.166666672f, -0.15384616f, -0.142857149f, -0.13333334f, \
    -0.125f, -0.111111112f, -0.100000001f, -0.0909090936f, -0.0833333358f, -0.0769230798f, -0.0714285746f, -0.0666666701f, \
    -0.0625f, -0.055555556f, -0.0500000007f, -0.0454545468f, -0.0416666679f, -0.0384615399f, -0.0357142873f, -0.0333333351f, \
    -0.03125f, -0.027777778f, -0.0250000004f, -0.0227272734f, -0.020833334f, -0.0192307699f, -0.0178571437f, -0.0166666675f, \
    -0.015625f, -0.013888889f, -0.0125000002f, -0.0113636367f, -0.010416667f, -0.00961538497f, -0.00892857183f, -0.00833333377f, \
    -0.0078125f, -0.0069444445f, -0.00625000009f, -0.00568181835f, -0.00520833349f, -0.00480769249f, -0.00446428591f, -0.00416666688f, \
    -0.00390625f, -0.00347222225f, -0.00312500005f, -0.00284090918f, -0.00260416674f, -0.00240384624f, -0.00223214296f, 0.0f

inline constexpr float kMuseGlimmerE4m3InvLut[256] = {
    MUSE_GLIMMER_E4M3_INV_LUT_VALUES
};

struct MuseGlimmerLongPrefillOpts {
    bool swiz_fast = false;                // L1: WARPGRID_MG_PREFILL_SWIZ_FAST (0/1; auto-ON if PF>=4 unless explicit 0)
    int mlp_slice = 0;                     // L2: WARPGRID_MG_PREFILL_MLP_SLICE (0=OFF, 1=auto, >1=slices; auto-1 if PF==4, auto-0 if PF>=5 unless explicit override)
    bool fused_qkvg = false;               // L3: WARPGRID_MG_PREFILL_FUSED_QKVG (0/1; auto-ON if PF>=4 unless explicit 0)
    bool last_layer_m1 = false;            // L5: WARPGRID_MG_PREFILL_LAST_LAYER_M1 (0/1; auto-ON if PF>=4 unless explicit 0)
    bool prefill_attn_fused_quant = false; // L4a: WARPGRID_MG_PREFILL_ATTN_FUSED_QUANT (0/1; auto-ON only if PF>=5 unless explicit 0)
    int prefill_fa2_v2_mode = 0;           // L4b: WARPGRID_MG_PREFILL_FA2_V2 (0=OFF, 1=staggered BQ64/BK64 XOR-swizzled; auto-1 only if PF>=5 unless explicit 0)
    int lt_autotune_level = 0;             // L6a: WARPGRID_MG_PREFILL_LT_AUTOTUNE (0=OFF, 1=heuristics, 2=expanded CTA_SWIZZLING+SPLITK+AlgoGetIds; auto-2 if PF>=5 unless explicit override)
    bool lt_autotune = false;              // lt_autotune_level > 0
    bool qkvg_zero_copy_g = false;         // L6b: WARPGRID_MG_PREFILL_QKVG_ZERO_COPY_G (0/1; auto-ON only if PF>=5 unless explicit 0)
    bool fused_gate_up = false;            // L6c: WARPGRID_MG_PREFILL_FUSED_GATE_UP (0/1; auto-ON only if PF>=5 unless explicit 0)
    bool qkvg_inplace_q = false;           // L6d: WARPGRID_MG_PREFILL_QKVG_INPLACE_Q (0/1; auto-ON if PF>=5 && qkvg_zero_copy_g unless explicit 0)
    bool prefill_gpu_sample = false;       // W5a: WARPGRID_MG_PREFILL_GPU_SAMPLE (0/1; auto-ON if PF>=5 unless explicit 0)
    bool prefill_cpu_topk64 = false;       // W5a: WARPGRID_MG_PREFILL_CPU_TOPK64 (0/1; auto-ON if PF>=5 unless explicit 0)

    constexpr bool any_enabled() const {
        return swiz_fast || mlp_slice > 0 || fused_qkvg || last_layer_m1 ||
               prefill_attn_fused_quant || prefill_fa2_v2_mode > 0 ||
               lt_autotune || qkvg_zero_copy_g || fused_gate_up || qkvg_inplace_q ||
               prefill_gpu_sample || prefill_cpu_topk64;
    }
};

inline constexpr MuseGlimmerLongPrefillOpts muse_glimmer_long_prefill_opts_resolve(
    int prefill_fast_mode,
    int swiz_fast_raw,
    int mlp_slice_raw,
    int fused_qkvg_raw,
    int last_layer_m1_raw,
    int attn_fused_quant_raw = -1,
    int fa2_v2_raw = -1,
    int lt_autotune_raw = -1,
    int qkvg_zero_copy_g_raw = -1,
    int fused_gate_up_raw = -1,
    int qkvg_inplace_q_raw = -1,
    int prefill_gpu_sample_raw = -1,
    int prefill_cpu_topk64_raw = -1) {
    MuseGlimmerLongPrefillOpts o{};
    const bool pf4 = (prefill_fast_mode >= 4);
    const bool pf5 = (prefill_fast_mode >= 5);
    o.swiz_fast = (swiz_fast_raw >= 0) ? (swiz_fast_raw > 0) : pf4;
    // PF==4 keeps Wave 1 mlp_slice=1; PF>=5 defaults mlp_slice=0 (MLP_SLICE=0 saved -3.55ms @ 4K on RTX).
    o.mlp_slice = (mlp_slice_raw >= 0) ? mlp_slice_raw : ((prefill_fast_mode == 4) ? 1 : 0);
    o.fused_qkvg = (fused_qkvg_raw >= 0) ? (fused_qkvg_raw > 0) : pf4;
    o.last_layer_m1 = (last_layer_m1_raw >= 0) ? (last_layer_m1_raw > 0) : pf4;
    o.prefill_attn_fused_quant = (attn_fused_quant_raw >= 0) ? (attn_fused_quant_raw > 0) : pf5;
    const int fa2_v = (fa2_v2_raw >= 0) ? fa2_v2_raw : (pf5 ? 1 : 0);
    o.prefill_fa2_v2_mode = (fa2_v > 0) ? 1 : 0;
    const int lt_lvl = (lt_autotune_raw >= 0) ? ((lt_autotune_raw >= 2) ? 2 : lt_autotune_raw) : (pf5 ? 2 : 0);
    o.lt_autotune_level = lt_lvl;
    o.lt_autotune = (lt_lvl > 0);
    o.qkvg_zero_copy_g = (qkvg_zero_copy_g_raw >= 0) ? (qkvg_zero_copy_g_raw > 0) : pf5;
    o.fused_gate_up = (fused_gate_up_raw >= 0) ? (fused_gate_up_raw > 0) : pf5;
    o.qkvg_inplace_q = (qkvg_inplace_q_raw >= 0) ? (qkvg_inplace_q_raw > 0) : (pf5 && o.qkvg_zero_copy_g);
    o.prefill_gpu_sample = (prefill_gpu_sample_raw >= 0) ? (prefill_gpu_sample_raw > 0) : pf5;
    o.prefill_cpu_topk64 = (prefill_cpu_topk64_raw >= 0) ? (prefill_cpu_topk64_raw > 0) : pf5;
    return o;
}

inline MuseGlimmerLongPrefillOpts muse_glimmer_long_prefill_opts_from_strings(
    int prefill_fast_mode,
    const char* swiz_fast_env,
    const char* mlp_slice_env,
    const char* fused_qkvg_env,
    const char* last_layer_m1_env,
    const char* attn_fused_quant_env = nullptr,
    const char* fa2_v2_env = nullptr,
    const char* lt_autotune_env = nullptr,
    const char* qkvg_zero_copy_g_env = nullptr,
    const char* fused_gate_up_env = nullptr,
    const char* qkvg_inplace_q_env = nullptr,
    const char* prefill_gpu_sample_env = nullptr,
    const char* prefill_cpu_topk64_env = nullptr) {
    const int cpu_topk64_raw =
        (prefill_cpu_topk64_env && prefill_cpu_topk64_env[0] != '\0')
            ? ((std::strcmp(prefill_cpu_topk64_env, "1") == 0) ? 1 : 0)
            : -1;
    return muse_glimmer_long_prefill_opts_resolve(
        prefill_fast_mode,
        muse_glimmer_parse_opt_int_str(swiz_fast_env),
        muse_glimmer_parse_opt_int_str(mlp_slice_env),
        muse_glimmer_parse_opt_int_str(fused_qkvg_env),
        muse_glimmer_parse_opt_int_str(last_layer_m1_env),
        muse_glimmer_parse_opt_int_str(attn_fused_quant_env),
        muse_glimmer_parse_opt_int_str(fa2_v2_env),
        muse_glimmer_parse_opt_int_str(lt_autotune_env),
        muse_glimmer_parse_opt_int_str(qkvg_zero_copy_g_env),
        muse_glimmer_parse_opt_int_str(fused_gate_up_env),
        muse_glimmer_parse_opt_int_str(qkvg_inplace_q_env),
        muse_glimmer_parse_opt_int_str(prefill_gpu_sample_env),
        cpu_topk64_raw);
}

inline MuseGlimmerLongPrefillOpts muse_glimmer_long_prefill_opts_from_env(int prefill_fast_mode) {
    return muse_glimmer_long_prefill_opts_from_strings(
        prefill_fast_mode,
        std::getenv("WARPGRID_MG_PREFILL_SWIZ_FAST"),
        std::getenv("WARPGRID_MG_PREFILL_MLP_SLICE"),
        std::getenv("WARPGRID_MG_PREFILL_FUSED_QKVG"),
        std::getenv("WARPGRID_MG_PREFILL_LAST_LAYER_M1"),
        std::getenv("WARPGRID_MG_PREFILL_ATTN_FUSED_QUANT"),
        std::getenv("WARPGRID_MG_PREFILL_FA2_V2"),
        std::getenv("WARPGRID_MG_PREFILL_LT_AUTOTUNE"),
        std::getenv("WARPGRID_MG_PREFILL_QKVG_ZERO_COPY_G"),
        std::getenv("WARPGRID_MG_PREFILL_FUSED_GATE_UP"),
        std::getenv("WARPGRID_MG_PREFILL_QKVG_INPLACE_Q"),
        std::getenv("WARPGRID_MG_PREFILL_GPU_SAMPLE"),
        std::getenv("WARPGRID_MG_PREFILL_CPU_TOPK64"));
}

inline constexpr bool muse_glimmer_solo_prefill_gpu_sample_eligible(
    bool prefill_gpu_sample_opt,
    int tp_size,
    bool pp_enabled,
    int max_slots,
    int vocab_size,
    int unpadded_vocab_size,
    float host_softcap,
    bool has_buffers) {
    return prefill_gpu_sample_opt &&
           tp_size == 1 &&
           !pp_enabled &&
           max_slots >= 1 &&
           vocab_size > 0 &&
           unpadded_vocab_size == vocab_size &&
           host_softcap == 0.0f &&
           has_buffers;
}

inline constexpr bool muse_glimmer_lt_autotune_eligible(
    bool lt_autotune_opt,
    int M_pad,
    bool has_device_ptrs,
    bool stream_capturing) {
    return lt_autotune_opt && M_pad >= 128 && has_device_ptrs && !stream_capturing;
}

inline constexpr bool muse_glimmer_qkvg_zero_copy_g_eligible(
    bool qkvg_zero_copy_g_opt,
    bool use_fused_qkvg_lt,
    int T,
    int head_dim,
    bool kv_int2_layer,
    bool verify_splitk_tc_ok,
    bool kvqsa_loaded,
    bool has_kvqsa,
    bool uses_fast_or_v2_attn) {
    return qkvg_zero_copy_g_opt &&
           use_fused_qkvg_lt &&
           T >= 32 &&
           head_dim == 128 &&
           !kv_int2_layer &&
           !verify_splitk_tc_ok &&
           !(kvqsa_loaded && has_kvqsa && T <= 16) &&
           uses_fast_or_v2_attn;
}

inline constexpr bool muse_glimmer_qkvg_inplace_q_eligible(
    bool qkvg_inplace_q_opt,
    bool use_fused_qkvg_lt,
    int T,
    int head_dim,
    bool kv_int2_layer,
    bool verify_splitk_tc_ok,
    bool kvqsa_loaded,
    bool has_kvqsa,
    bool uses_fast_or_v2_attn) {
    return muse_glimmer_qkvg_zero_copy_g_eligible(
        qkvg_inplace_q_opt, use_fused_qkvg_lt, T, head_dim,
        kv_int2_layer, verify_splitk_tc_ok, kvqsa_loaded, has_kvqsa,
        uses_fast_or_v2_attn);
}

inline constexpr bool muse_glimmer_fused_gate_up_load_eligible(
    bool fused_gate_up_opt, bool use_nvfp4_tc_prefill, int I, int D) {
    return fused_gate_up_opt && use_nvfp4_tc_prefill &&
           I > 0 && D > 0 && (I % 128) == 0 && (D % 64) == 0;
}

struct MuseGlimmerFusedGateUpLayout {
    int N_total = 0;
    size_t gate_fp4_off = 0u;
    size_t up_fp4_off = 0u;
    size_t gate_sc_off = 0u;
    size_t up_sc_off = 0u;
    size_t total_fp4_bytes = 0u;
    size_t total_sc_bytes = 0u;
};

inline constexpr MuseGlimmerFusedGateUpLayout muse_glimmer_fused_gate_up_layout(int I, int D) {
    MuseGlimmerFusedGateUpLayout l{};
    if (I <= 0 || D <= 0 || (I % 128) != 0 || (D % 64) != 0) {
        return l;
    }
    const size_t w_row = static_cast<size_t>(D >> 1);
    const size_t s_row = static_cast<size_t>(D >> 4);
    l.N_total = 2 * I;
    l.gate_fp4_off = 0u;
    l.up_fp4_off = static_cast<size_t>(I) * w_row;
    l.gate_sc_off = 0u;
    l.up_sc_off = static_cast<size_t>(I) * s_row;
    l.total_fp4_bytes = static_cast<size_t>(l.N_total) * w_row;
    l.total_sc_bytes = static_cast<size_t>(l.N_total) * s_row;
    return l;
}

inline float muse_glimmer_fused_pair_alpha_ref(float gs_a, float gs_b) {
    const float aa = std::isfinite(gs_a) ? std::fabs(gs_a) : 0.0f;
    const float ab = std::isfinite(gs_b) ? std::fabs(gs_b) : 0.0f;
    const float m = std::max(aa, ab);
    if (!(m > 0.0f)) return 1.0f;
    if (aa > 0.0f && m <= aa * 64.0f) return gs_a;
    return m;
}

inline constexpr bool muse_glimmer_prefill_attn_fused_quant_eligible(
    bool attn_fused_quant_opt,
    bool use_o_lt_layer,
    int T,
    int head_dim,
    int q_dim,
    bool verify_splitk_tc_ok,
    bool kvqsa_loaded,
    bool has_kvqsa,
    bool has_act_fp4_and_sc) {
    return attn_fused_quant_opt &&
           use_o_lt_layer &&
           T >= 32 &&
           head_dim == 128 &&
           q_dim > 0 && (q_dim & 63) == 0 &&
           !verify_splitk_tc_ok &&
           !(kvqsa_loaded && has_kvqsa && T <= 16) &&
           has_act_fp4_and_sc;
}

struct MuseGlimmerFa2V2PhaseBounds {
    int k_begin = 0;
    int k_limit = 0;
    int n_tiles = 0;
    int left_end = 0;
    int mid_start = 0;
    int mid_end = 0;
};

inline constexpr MuseGlimmerFa2V2PhaseBounds muse_glimmer_fa2_v2_phase_bounds(
    int q_base, int q_end, int start_pos, int sliding_window, int bk) {
    MuseGlimmerFa2V2PhaseBounds b{};
    if (q_end <= q_base || bk <= 0) return b;
    const int pos_min = start_pos + q_base;
    const int pos_max = start_pos + q_end - 1;
    b.k_begin = (sliding_window > 0 && pos_min >= sliding_window) ? (pos_min - sliding_window + 1) : 0;
    b.k_limit = pos_max + 1;
    if (b.k_limit <= b.k_begin) return b;
    b.n_tiles = (b.k_limit - b.k_begin + bk - 1) / bk;
    const int ks_max = (sliding_window > 0 && pos_max >= sliding_window) ? (pos_max - sliding_window + 1) : 0;
    int left_end = (ks_max > b.k_begin) ? ((ks_max - b.k_begin + bk - 1) / bk) : 0;
    if (left_end > b.n_tiles) left_end = b.n_tiles;
    b.left_end = left_end;
    b.mid_start = left_end;
    int mid_end = (pos_min + 1 > b.k_begin) ? ((pos_min + 1 - b.k_begin) / bk) : 0;
    if (mid_end < b.mid_start) mid_end = b.mid_start;
    if (mid_end > b.n_tiles) mid_end = b.n_tiles;
    b.mid_end = mid_end;
    return b;
}

inline constexpr int muse_glimmer_swiz128_col_host(int r, int c) {
    return c ^ ((r & 7) << 3);
}

inline constexpr size_t muse_glimmer_attn_fused_sc_swiz_offset_host(
    int q_base, int h, int Hq, int tk_local, int r_sub, int bq) {
    const int tm = q_base >> 7;
    const int tk = h * 2 + tk_local;
    const size_t tile_base =
        (static_cast<size_t>(tm) * static_cast<size_t>(Hq * 2) + static_cast<size_t>(tk)) * 512u;
    const size_t sub_off = (bq == 64)
                               ? (static_cast<size_t>((q_base >> 6) & 1) * 8u)
                               : (static_cast<size_t>((q_base >> 5) & 3) * 4u);
    return tile_base + static_cast<size_t>(r_sub) * 16u + sub_off;
}

inline constexpr size_t muse_glimmer_nvfp4_swizzle_idx_host(int row, int col, int K_s_pad) {
    const int tm = row >> 7;
    const int tk = col >> 2;
    const int m_in = row & 127;
    const int k_in = col & 3;
    return (static_cast<size_t>(tm) * static_cast<size_t>(K_s_pad >> 2) + static_cast<size_t>(tk)) * 512u
         + static_cast<size_t>(m_in & 31) * 16u + static_cast<size_t>(m_in >> 5) * 4u + static_cast<size_t>(k_in);
}

inline constexpr int muse_glimmer_prefill_norm_blk16_bdim(bool swiz_fast, int D) {
    if (!swiz_fast || D <= 0 || (D & 63) != 0) return 0;
    const int n_blk = D >> 4;
    if (n_blk <= 0 || n_blk > 1024) return 0;
    return (n_blk + 31) & ~31;
}

inline constexpr int muse_glimmer_prefill_mlp_num_slices(int mlp_slice_opt, int T, int I) {
    if (mlp_slice_opt <= 0 || T < 1024 || I <= 0 || (I % 128) != 0) return 1;
    const int want = (mlp_slice_opt > 1)
                         ? mlp_slice_opt
                         : ((T >= 6144) ? 12 : ((T >= 3072) ? 6 : 3));
    if (want <= 1) return 1;
    if ((I % want) == 0 && ((I / want) % 128) == 0) return want;
    for (int s = want; s >= 2; --s) {
        if ((I % s) == 0 && ((I / s) % 128) == 0) return s;
    }
    return 1;
}

inline constexpr bool muse_glimmer_prefill_mlp_slice_offsets(
    int row_start, int I_slice, int I_total, int K,
    size_t& out_w_fp4_off, size_t& out_w_sc_swiz_off) {
    if (row_start < 0 || I_slice <= 0 || row_start + I_slice > I_total ||
        (row_start % 128) != 0 || (I_slice % 128) != 0 || K <= 0 || (K % 64) != 0) {
        out_w_fp4_off = 0u;
        out_w_sc_swiz_off = 0u;
        return false;
    }
    out_w_fp4_off = static_cast<size_t>(row_start) * static_cast<size_t>(K >> 1);
    out_w_sc_swiz_off = static_cast<size_t>(row_start) * static_cast<size_t>(K >> 4);
    return true;
}

inline constexpr bool muse_glimmer_prefill_down_in_fits_mlp_act(
    int M_pad, int M_s_pad, int max_T, int I, size_t& out_sc_byte_off) {
    if (M_pad <= 0 || M_s_pad <= 0 || max_T <= 0 || I <= 0 || (I % 64) != 0) {
        out_sc_byte_off = 0u;
        return false;
    }
    const size_t fp4_bytes = static_cast<size_t>(M_pad) * static_cast<size_t>(I >> 1);
    const size_t sc_off = (fp4_bytes + 255u) & ~size_t{255u};
    const size_t sc_bytes = static_cast<size_t>(M_s_pad) * static_cast<size_t>(I >> 4);
    const size_t act_bytes = static_cast<size_t>(max_T) * static_cast<size_t>(I) * 2u;
    if (sc_off + sc_bytes > act_bytes) {
        out_sc_byte_off = 0u;
        return false;
    }
    out_sc_byte_off = sc_off;
    return true;
}

inline constexpr bool muse_glimmer_fused_qkvg_load_eligible(
    bool fused_qkvg_opt, bool use_nvfp4_tc_prefill, bool use_nvfp4_tc_attn,
    int Qdim, int KVdim, int D) {
    return fused_qkvg_opt && use_nvfp4_tc_prefill && use_nvfp4_tc_attn &&
           Qdim > 0 && KVdim > 0 && D > 0 &&
           (Qdim % 128) == 0 && (KVdim % 128) == 0 && (D % 64) == 0;
}

struct MuseGlimmerFusedQkvgLayout {
    int N_total = 0;
    size_t q_fp4_off = 0u, k_fp4_off = 0u, v_fp4_off = 0u, g_fp4_off = 0u;
    size_t q_sc_off = 0u, k_sc_off = 0u, v_sc_off = 0u, g_sc_off = 0u;
    size_t total_fp4_bytes = 0u;
    size_t total_sc_bytes = 0u;
};

inline constexpr MuseGlimmerFusedQkvgLayout muse_glimmer_fused_qkvg_layout(
    int Qdim, int KVdim, int D) {
    MuseGlimmerFusedQkvgLayout l{};
    if (Qdim <= 0 || KVdim <= 0 || D <= 0 || (Qdim % 128) != 0 || (KVdim % 128) != 0 || (D % 64) != 0) {
        return l;
    }
    const size_t w_row = static_cast<size_t>(D >> 1);
    const size_t s_row = static_cast<size_t>(D >> 4);
    l.N_total = Qdim + KVdim + KVdim + Qdim;
    l.q_fp4_off = 0u;
    l.k_fp4_off = static_cast<size_t>(Qdim) * w_row;
    l.v_fp4_off = static_cast<size_t>(Qdim + KVdim) * w_row;
    l.g_fp4_off = static_cast<size_t>(Qdim + 2 * KVdim) * w_row;
    l.q_sc_off = 0u;
    l.k_sc_off = static_cast<size_t>(Qdim) * s_row;
    l.v_sc_off = static_cast<size_t>(Qdim + KVdim) * s_row;
    l.g_sc_off = static_cast<size_t>(Qdim + 2 * KVdim) * s_row;
    l.total_fp4_bytes = static_cast<size_t>(l.N_total) * w_row;
    l.total_sc_bytes = static_cast<size_t>(l.N_total) * s_row;
    return l;
}

inline float muse_glimmer_fused_qkvg_alpha_ref(float gsq, float gsk, float gsv, float gsg) {
    const float aq = std::isfinite(gsq) ? std::fabs(gsq) : 0.0f;
    const float ak = std::isfinite(gsk) ? std::fabs(gsk) : 0.0f;
    const float av = std::isfinite(gsv) ? std::fabs(gsv) : 0.0f;
    const float ag = std::isfinite(gsg) ? std::fabs(gsg) : 0.0f;
    const float m = std::max(std::max(aq, ak), std::max(av, ag));
    if (!(m > 0.0f)) return 1.0f;
    if (aq > 0.0f && m <= aq * 64.0f) return gsq;
    return m;
}

inline float muse_glimmer_fused_kv_alpha_ref(float gsk, float gsv) {
    const float ak = std::isfinite(gsk) ? std::fabs(gsk) : 0.0f;
    const float av = std::isfinite(gsv) ? std::fabs(gsv) : 0.0f;
    const float m = std::max(ak, av);
    if (!(m > 0.0f)) return 1.0f;
    if (ak > 0.0f && m <= ak * 64.0f) return gsk;
    return m;
}

inline constexpr bool muse_glimmer_prefill_last_layer_m1_eligible(
    bool last_layer_m1_opt,
    int layer_idx,
    int eff_end,
    int num_hidden_layers,
    int T,
    bool run_lm_head,
    bool all_logits,
    bool df2_loaded,
    bool has_pp_taps,
    bool graph_t1,
    bool has_device_real_T,
    bool kv_int2,
    bool kvqsa_loaded,
    int tp_size,
    bool pp_enabled) {
    return last_layer_m1_opt &&
           num_hidden_layers > 0 &&
           layer_idx == num_hidden_layers - 1 &&
           layer_idx == eff_end &&
           T > 1 &&
           run_lm_head &&
           !all_logits &&
           !df2_loaded &&
           !has_pp_taps &&
           !graph_t1 &&
           !has_device_real_T &&
           !kv_int2 &&
           !kvqsa_loaded &&
           tp_size == 1 &&
           !pp_enabled;
}

inline bool muse_glimmer_parse_prefill_coalesce_adaptive(const char* env_val) {
    return muse_glimmer_parse_env_flag(env_val, false);
}

inline constexpr int muse_glimmer_prefill_coalesce_probe_us(int coalesce_us, bool adaptive) {
    if (coalesce_us <= 0) return 0;
    if (!adaptive) return coalesce_us;
    return (coalesce_us < 150) ? coalesce_us : 150;
}

inline constexpr int muse_glimmer_prefill_attn_min_t_effective(int base_min_t, int prefill_fast_mode) {
    if (prefill_fast_mode >= 2 && base_min_t > 64) return 64;
    return base_min_t;
}

inline constexpr int muse_glimmer_prefill_mlp_min_t_effective(int base_min_t, int prefill_fast_mode) {
    if (prefill_fast_mode >= 3 && base_min_t > 64) return 64;
    return base_min_t;
}

inline constexpr bool muse_glimmer_prefill_fused_norm_swiz_eligible(int prefill_fast_mode, int D) {
    return prefill_fast_mode >= 3 && D > 0 && (D & 63) == 0 && (D >> 3) <= 1024;
}

inline constexpr int muse_glimmer_prefill_graph_bucket(int T, int max_batch_tokens) {
    if (T < 17 || T > 256 || max_batch_tokens < 256) return 0;
    if (T <= 64) return 64;
    if (T <= 128) return 128;
    return 256;
}

inline constexpr int muse_glimmer_prefill_graph_bucket_idx(int T_bucket) {
    if (T_bucket == 64) return 0;
    if (T_bucket == 128) return 1;
    if (T_bucket == 256) return 2;
    return -1;
}

inline constexpr bool muse_glimmer_prefill_graph_eligible(
    int prefill_fast_mode, bool use_cuda_graph, bool profile_stages,
    int T, int start_pos, int slot_id, int max_slots, int max_batch_tokens,
    int tp_size, bool pp_enabled, bool df2_loaded, bool kvqsa_loaded, bool kv_int2,
    bool use_nvfp4_tc_prefill, bool use_nvfp4_tc_attn, bool vision_overlaps,
    int head_dim) {
    return prefill_fast_mode >= 3 && use_cuda_graph && !profile_stages &&
           muse_glimmer_prefill_graph_bucket(T, max_batch_tokens) > 0 &&
           start_pos >= 0 && slot_id >= 0 && slot_id < max_slots &&
           tp_size == 1 && !pp_enabled && !df2_loaded && !kvqsa_loaded && !kv_int2 &&
           use_nvfp4_tc_prefill && use_nvfp4_tc_attn && !vision_overlaps &&
           head_dim == 128;
}

inline constexpr int muse_glimmer_df2_resolve_override_kv_cap(
    bool fix_swa, int sliding_window, int swa_window) {
    if (!fix_swa) return sliding_window + 8192;
    return (swa_window > 0) ? (sliding_window + 8192) : 0;
}

inline constexpr int muse_glimmer_df2_resolve_window_size(
    bool fix_swa, int sliding_window, int swa_window) {
    return fix_swa ? swa_window : sliding_window;
}

struct MuseGlimmerDf2Opts {
    bool full_vocab = true;
    bool splitv_topk16 = true;
    bool select_par = true;
    bool tc_attn = true;
    int coal256_pipe_mode = 0;
    bool coal256_pipe = false;
    bool coal256_v2 = false;
    bool coal256_v3 = true;
    bool gate_up_sk2 = true;
    int verify_fast_epilogue_mode = 2;
    bool verify_fast_epilogue = true;
    bool fix_swa = true;
    bool fast_commit = true;
};

inline MuseGlimmerDf2Opts muse_glimmer_df2_opts_from_strings(
    const char* full_vocab_env,
    const char* splitv_topk16_env,
    const char* select_par_env,
    const char* tc_attn_env,
    const char* coal256_pipe_env,
    const char* fix_swa_env = nullptr,
    const char* fast_commit_env = nullptr,
    const char* coal256_v2_env = nullptr,
    const char* verify_fast_epilogue_env = nullptr,
    const char* gate_up_sk2_env = nullptr,
    const char* coal256_v3_env = nullptr) {
    MuseGlimmerDf2Opts o{};
    o.full_vocab = muse_glimmer_parse_env_flag(full_vocab_env, true);
    o.splitv_topk16 = muse_glimmer_parse_env_flag(splitv_topk16_env, true);
    o.select_par = muse_glimmer_parse_env_flag(select_par_env, true);
    o.tc_attn = muse_glimmer_parse_df2_tc_attn(tc_attn_env);
    o.coal256_pipe_mode = muse_glimmer_parse_coal256_pipe_mode(coal256_pipe_env);
    o.coal256_pipe = (o.coal256_pipe_mode > 0);
    o.coal256_v2 = muse_glimmer_parse_coal256_v2(coal256_v2_env);
    o.coal256_v3 = muse_glimmer_parse_coal256_v3(coal256_v3_env);
    o.gate_up_sk2 = muse_glimmer_parse_gate_up_sk2(gate_up_sk2_env);
    o.verify_fast_epilogue_mode = muse_glimmer_parse_verify_fast_epilogue_mode(verify_fast_epilogue_env);
    o.verify_fast_epilogue = (o.verify_fast_epilogue_mode > 0);
    o.fix_swa = muse_glimmer_parse_df2_fix_swa(fix_swa_env);
    o.fast_commit = muse_glimmer_parse_df2_fast_commit(fast_commit_env);
    return o;
}

inline MuseGlimmerDf2Opts muse_glimmer_df2_opts_from_env() {
    return muse_glimmer_df2_opts_from_strings(
        std::getenv("WARPGRID_MG_DF2_FULL_VOCAB"),
        std::getenv("WARPGRID_MG_DF2_SPLITV_TOPK16"),
        std::getenv("WARPGRID_MG_DF2_SELECT_PAR"),
        std::getenv("WARPGRID_MG_DF2_TC_ATTN"),
        std::getenv("WARPGRID_MG_COAL256_PIPE"),
        std::getenv("WARPGRID_MG_DF2_FIX_SWA"),
        std::getenv("WARPGRID_MG_DF2_FAST_COMMIT"),
        std::getenv("WARPGRID_MG_COAL256_V2"),
        std::getenv("WARPGRID_MG_VERIFY_FAST_EPILOGUE"),
        std::getenv("WARPGRID_MG_GATE_UP_SK2"),
        std::getenv("WARPGRID_MG_COAL256_V3"));
}

inline constexpr bool muse_glimmer_df2_use_full_vocab(
    bool opt_full_vocab, int vocab_size, bool has_lm_head_fp4, bool has_lm_head_sc) {
    return opt_full_vocab && vocab_size > 0 && has_lm_head_fp4 && has_lm_head_sc;
}

inline constexpr bool muse_glimmer_df2_needs_splitv_scratch(
    bool opt_splitv_topk16, int selector_top_k) {
    return opt_splitv_topk16 && selector_top_k == 16;
}

inline constexpr bool muse_glimmer_df2_use_splitv_topk16(
    bool opt_splitv_topk16,
    int selector_top_k,
    int nd,
    int topk_part_max_rows,
    int vocab_size,
    bool has_scratch) {
    return opt_splitv_topk16 && selector_top_k == 16 && has_scratch &&
           nd >= 1 && nd <= topk_part_max_rows && vocab_size >= 4096;
}

inline constexpr int muse_glimmer_rocm_wmma_split_k(int M, int N, int K, int cu_count) {
    if (M < 2 || M > 16 || N <= 0 || K < 1024 || (K & 255) != 0) return 1;
    const int blocks_n = (N + 63) / 64;
    const int target = (cu_count > 64) ? (cu_count * 6) : ((cu_count > 0) ? (cu_count * 4) : 160);
    if (blocks_n >= target) return 1;
    const int tiles_k = K >> 8;
    const int max_sk = (cu_count > 64) ? 16 : 8;
    const int min_tiles = (cu_count > 64) ? 2 : 4;
    int sk = 1;
    while (blocks_n * sk < target && (tiles_k / (sk * 2)) >= min_tiles && sk < max_sk) {
        sk <<= 1;
    }
    return sk;
}

inline constexpr int muse_glimmer_rocm_cdna_mfma_split_k(int M, int N, int K, int cu_count) {
    if (M < 2 || M > 64 || N <= 0 || K < 1024 || (K & 255) != 0) return 1;
    const int blocks_n = (N + 63) / 64;
    const int target = (cu_count > 64) ? (cu_count * 8) : ((cu_count > 0) ? (cu_count * 4) : 160);
    if (blocks_n >= target) return 1;
    const int tiles_k = K >> 8;
    const int max_sk = (M <= 16) ? 16 : ((M <= 32) ? 8 : 4);
    const int min_tiles = (cu_count > 64) ? 2 : 4;
    int sk = 1;
    while (blocks_n * sk < target && (tiles_k / (sk * 2)) >= min_tiles && sk < max_sk) {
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
        int n_slots,
        int slack = MuseGlimmerConfig::kDefaultSwaSlack) const {
        if (max_seq_len <= 0 || n_slots <= 0) return 0u;
        const size_t sliding_cap = static_cast<size_t>(cfg.sliding_kv_cap_for(max_seq_len, max_batch_tokens, slack));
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
