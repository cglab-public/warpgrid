#pragma once
#include "dspine2/config.hpp"
#include "sampling.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ink {

struct DSpine2SharedKvLayer {
    int target_layer_id = -1;
    int seq_len = 0;
    int num_kv_heads = 0;
    int head_dim = 0;
    std::vector<float> k_cache;
    std::vector<float> v_cache;
};

struct DSpine2GdnState {
    int target_layer_id = -1;
    int num_heads = 0;
    int head_dim = 0;
    std::vector<float> state;
};

struct DSpine2SharedTargetContext {
    std::vector<float> aux_taps;
    std::vector<DSpine2SharedKvLayer> shared_kv;
    std::vector<DSpine2GdnState> gdn_states;
};

struct DSpine2LayerWeights {
    std::vector<float> q_proj;
    std::vector<float> o_proj;
    std::vector<float> gdn_q_proj;
    std::vector<float> gdn_k_proj;
    std::vector<float> gdn_v_proj;
    std::vector<float> gdn_o_proj;
    float clsm_gate = 0.15f;
    std::vector<float> qsp_down;
    std::vector<float> qsp_up;
    float qsp_gate = 0.25f;
    std::vector<float> mlp_gate;
    std::vector<float> mlp_up;
    std::vector<float> mlp_down;
};

struct DSpine2Weights {
    std::vector<float> target_embed;
    std::vector<float> target_lm_head;
    std::vector<float> aux_down;
    std::vector<float> aux_up;
    std::vector<float> slot_embed;
    std::vector<DSpine2LayerWeights> layers;
    std::vector<float> tail_prev_proj;
    std::vector<float> tail_cur_proj;
    std::vector<float> tail_out_proj;
};

struct DSpine2VerifyResult {
    int accepted_count = 0;
    int32_t bonus_token = 0;
    int new_pos = 0;
    int rollback_pos = 0;
};

namespace dspine2_detail {

inline float silu(float x) noexcept {
    return x / (1.0f + std::exp(-x));
}

inline void rms_norm_row(const float* x, float* y, int D, float eps) {
    float ss = 0.0f;
    for (int i = 0; i < D; ++i) ss += x[i] * x[i];
    const float inv = 1.0f / std::sqrt(ss / static_cast<float>(D) + eps);
    for (int i = 0; i < D; ++i) y[i] = x[i] * inv;
}

inline void matvec(const float* W, const float* x, float* y, int out_dim, int in_dim) {
    for (int r = 0; r < out_dim; ++r) {
        const float* wr = W + static_cast<size_t>(r) * static_cast<size_t>(in_dim);
        float acc = 0.0f;
        for (int c = 0; c < in_dim; ++c) acc += wr[c] * x[c];
        y[r] = acc;
    }
}

inline void apply_partial_rope(float* vec, int head_dim, int rotary_dim, int pos, float theta) {
    const int pairs = std::min(rotary_dim, head_dim) / 2;
    for (int i = 0; i < pairs; ++i) {
        const float freq = std::pow(theta, -2.0f * static_cast<float>(i) / static_cast<float>(std::max(2, rotary_dim)));
        const float ang = static_cast<float>(pos) * freq;
        const float ca = std::cos(ang);
        const float sa = std::sin(ang);
        const float x0 = vec[2 * i];
        const float x1 = vec[2 * i + 1];
        vec[2 * i] = x0 * ca - x1 * sa;
        vec[2 * i + 1] = x0 * sa + x1 * ca;
    }
}

inline std::vector<float> fill_det(size_t n, uint32_t& state, float scale) {
    std::vector<float> out(n);
    for (size_t i = 0; i < n; ++i) {
        state = state * 1664525u + 1013904223u;
        const float u = static_cast<float>((state >> 8) & 0xFFFFu) / 32768.0f - 1.0f;
        out[i] = u * scale;
    }
    return out;
}

}

struct DSpine2SyntheticWeights {
    static DSpine2Weights make(const DSpine2Config& cfg, uint32_t seed) {
        uint32_t st = seed ^ 0x9E3779B9u;
        const int H = cfg.hidden_size;
        const int V = cfg.vocab_size;
        const int Qdim = cfg.num_heads * cfg.head_dim;
        const int I = cfg.intermediate_size;
        const int Taps = std::max(1, static_cast<int>(cfg.target_layer_ids.size()));
        const int Ar = std::max(1, cfg.aux_fusion_rank);
        const int Qr = std::max(1, cfg.qsp_translator_rank);

        DSpine2Weights w;
        w.target_embed = dspine2_detail::fill_det(static_cast<size_t>(V) * static_cast<size_t>(H), st, 0.25f);
        w.target_lm_head = dspine2_detail::fill_det(static_cast<size_t>(V) * static_cast<size_t>(H), st, 0.25f);
        w.aux_down = dspine2_detail::fill_det(static_cast<size_t>(Ar) * static_cast<size_t>(Taps * H), st, 0.15f);
        w.aux_up = dspine2_detail::fill_det(static_cast<size_t>(H) * static_cast<size_t>(Ar), st, 0.15f);
        w.slot_embed = dspine2_detail::fill_det(static_cast<size_t>(cfg.block_size) * static_cast<size_t>(H), st, 0.1f);

        w.layers.resize(static_cast<size_t>(cfg.num_layers));
        for (int l = 0; l < cfg.num_layers; ++l) {
            auto& lw = w.layers[static_cast<size_t>(l)];
            lw.q_proj = dspine2_detail::fill_det(static_cast<size_t>(Qdim) * static_cast<size_t>(H), st, 0.15f);
            lw.o_proj = dspine2_detail::fill_det(static_cast<size_t>(H) * static_cast<size_t>(Qdim), st, 0.15f);
            lw.gdn_q_proj = dspine2_detail::fill_det(static_cast<size_t>(Qdim) * static_cast<size_t>(H), st, 0.15f);
            lw.gdn_k_proj = dspine2_detail::fill_det(static_cast<size_t>(Qdim) * static_cast<size_t>(H), st, 0.15f);
            lw.gdn_v_proj = dspine2_detail::fill_det(static_cast<size_t>(Qdim) * static_cast<size_t>(H), st, 0.15f);
            lw.gdn_o_proj = dspine2_detail::fill_det(static_cast<size_t>(H) * static_cast<size_t>(Qdim), st, 0.15f);
            lw.clsm_gate = cfg.clsm_gate_base_init;
            lw.qsp_down = dspine2_detail::fill_det(static_cast<size_t>(Qr) * static_cast<size_t>(H), st, 0.2f);
            lw.qsp_up = dspine2_detail::fill_det(static_cast<size_t>(H) * static_cast<size_t>(Qr), st, 0.2f);
            lw.qsp_gate = 0.35f;
            lw.mlp_gate = dspine2_detail::fill_det(static_cast<size_t>(I) * static_cast<size_t>(H), st, 0.12f);
            lw.mlp_up = dspine2_detail::fill_det(static_cast<size_t>(I) * static_cast<size_t>(H), st, 0.12f);
            lw.mlp_down = dspine2_detail::fill_det(static_cast<size_t>(H) * static_cast<size_t>(I), st, 0.12f);
        }

        const int Ti = std::max(1, cfg.tail_intermediate_size);
        w.tail_prev_proj = dspine2_detail::fill_det(static_cast<size_t>(Ti) * static_cast<size_t>(H), st, 0.2f);
        w.tail_cur_proj = dspine2_detail::fill_det(static_cast<size_t>(Ti) * static_cast<size_t>(H), st, 0.2f);
        w.tail_out_proj = dspine2_detail::fill_det(static_cast<size_t>(H) * static_cast<size_t>(Ti), st, 0.2f);
        return w;
    }

    static DSpine2SharedTargetContext make_target_context(const DSpine2Config& cfg, int seq_len, uint32_t seed) {
        uint32_t st = seed ^ 0x517CC1B7u;
        DSpine2SharedTargetContext ctx;
        const int Taps = std::max(1, static_cast<int>(cfg.target_layer_ids.size()));
        ctx.aux_taps = dspine2_detail::fill_det(static_cast<size_t>(Taps * cfg.hidden_size), st, 0.2f);

        std::vector<int> kv_layers = !cfg.qsa_target_layers.empty() ? cfg.qsa_target_layers : cfg.window_kv_layers;
        if (kv_layers.empty()) kv_layers.push_back(0);
        for (int lid : kv_layers) {
            DSpine2SharedKvLayer kv;
            kv.target_layer_id = lid;
            kv.seq_len = seq_len;
            kv.num_kv_heads = cfg.num_kv_heads;
            kv.head_dim = cfg.head_dim;
            const size_t n = static_cast<size_t>(seq_len) * static_cast<size_t>(cfg.num_kv_heads) * static_cast<size_t>(cfg.head_dim);
            kv.k_cache = dspine2_detail::fill_det(n, st, 0.2f);
            kv.v_cache = dspine2_detail::fill_det(n, st, 0.2f);
            ctx.shared_kv.push_back(std::move(kv));
        }

        if (cfg.enable_clsm_gdn) {
            for (int gl : cfg.gdn_layer_map) {
                if (gl < 0) continue;
                bool exists = false;
                for (const auto& g : ctx.gdn_states) {
                    if (g.target_layer_id == gl) {
                        exists = true;
                        break;
                    }
                }
                if (!exists) {
                    DSpine2GdnState gs;
                    gs.target_layer_id = gl;
                    gs.num_heads = cfg.num_heads;
                    gs.head_dim = cfg.head_dim;
                    gs.state = dspine2_detail::fill_det(
                        static_cast<size_t>(cfg.num_heads) * static_cast<size_t>(cfg.head_dim) * static_cast<size_t>(cfg.head_dim),
                        st, 0.1f);
                    ctx.gdn_states.push_back(std::move(gs));
                }
            }
        }
        return ctx;
    }
};

class DSpine2ReferenceEngine {
public:
    DSpine2Config cfg;
    DSpine2Weights weights;

    DSpine2ReferenceEngine(DSpine2Config config, DSpine2Weights w)
        : cfg(std::move(config)), weights(std::move(w)) {
        std::string err;
        if (!cfg.validate(err)) {
            throw std::runtime_error(err);
        }
    }

    uint64_t draft_kv_bytes() const noexcept {
        return cfg.draft_kv_bytes();
    }

    void compute_block_hidden(
        int32_t anchor_tok,
        int anchor_pos,
        const DSpine2SharedTargetContext& ctx,
        std::vector<float>& out_hidden) const {
        const int B = cfg.block_size;
        const int H = cfg.hidden_size;
        const int V = cfg.vocab_size;
        const int Qdim = cfg.num_heads * cfg.head_dim;
        const int I = cfg.intermediate_size;
        const int Ar = std::max(1, cfg.aux_fusion_rank);
        const int Taps = std::max(1, static_cast<int>(cfg.target_layer_ids.size()));

        out_hidden.assign(static_cast<size_t>(B * H), 0.0f);

        std::vector<float> aux_fused(static_cast<size_t>(H), 0.0f);
        if (cfg.aux_hidden_fusion && static_cast<int>(ctx.aux_taps.size()) >= Taps * H) {
            std::vector<float> aux_mid(static_cast<size_t>(Ar), 0.0f);
            dspine2_detail::matvec(weights.aux_down.data(), ctx.aux_taps.data(), aux_mid.data(), Ar, Taps * H);
            for (float& v : aux_mid) v = dspine2_detail::silu(v);
            dspine2_detail::matvec(weights.aux_up.data(), aux_mid.data(), aux_fused.data(), H, Ar);
        }

        const int32_t safe_anchor = std::clamp(anchor_tok, 0, V - 1);
        const int32_t safe_mask = std::clamp(cfg.mask_token_id, 0, V - 1);
        for (int s = 0; s < B; ++s) {
            const int32_t tok = (s == 0) ? safe_anchor : safe_mask;
            const float* emb = weights.target_embed.data() + static_cast<size_t>(tok) * static_cast<size_t>(H);
            const float* se = weights.slot_embed.data() + static_cast<size_t>(s) * static_cast<size_t>(H);
            float* dst = out_hidden.data() + static_cast<size_t>(s) * static_cast<size_t>(H);
            for (int d = 0; d < H; ++d) {
                dst[d] = emb[d] + se[d] + aux_fused[static_cast<size_t>(d)];
            }
        }

        std::vector<float> norm_h(static_cast<size_t>(H));
        std::vector<float> q_buf(static_cast<size_t>(Qdim));
        std::vector<float> attn_heads(static_cast<size_t>(Qdim));
        std::vector<float> attn_out(static_cast<size_t>(H));
        std::vector<float> gdn_q(static_cast<size_t>(Qdim));
        std::vector<float> gdn_k(static_cast<size_t>(Qdim));
        std::vector<float> gdn_v(static_cast<size_t>(Qdim));
        std::vector<float> gdn_heads(static_cast<size_t>(Qdim));
        std::vector<float> gdn_out(static_cast<size_t>(H));
        std::vector<float> mlp_g(static_cast<size_t>(I));
        std::vector<float> mlp_u(static_cast<size_t>(I));
        std::vector<float> mlp_out(static_cast<size_t>(H));

        for (int l = 0; l < cfg.num_layers; ++l) {
            const auto& lw = weights.layers[static_cast<size_t>(l)];
            const DSpine2SharedKvLayer* kv = find_shared_kv(ctx, l);
            const bool use_gdn = cfg.uses_clsm_gdn_at(l);
            const DSpine2GdnMode gmode = cfg.gdn_mode_at(l);
            const DSpine2GdnState* src_gdn = use_gdn ? find_gdn_state(ctx, cfg.gdn_target_layer_at(l)) : nullptr;
            std::vector<float> local_gdn_state;
            if (src_gdn != nullptr) {
                local_gdn_state = src_gdn->state;
            }

            for (int s = 0; s < B; ++s) {
                float* hs = out_hidden.data() + static_cast<size_t>(s) * static_cast<size_t>(H);
                dspine2_detail::rms_norm_row(hs, norm_h.data(), H, cfg.rms_norm_eps);

                dspine2_detail::matvec(lw.q_proj.data(), norm_h.data(), q_buf.data(), Qdim, H);
                for (int hd = 0; hd < cfg.num_heads; ++hd) {
                    dspine2_detail::apply_partial_rope(
                        q_buf.data() + static_cast<size_t>(hd * cfg.head_dim),
                        cfg.head_dim, cfg.rotary_dim, anchor_pos + s, cfg.rope_theta);
                }

                std::fill(attn_heads.begin(), attn_heads.end(), 0.0f);
                if (kv != nullptr && kv->seq_len > 0) {
                    shared_sparse_attention(*kv, q_buf.data(), attn_heads.data());
                }
                dspine2_detail::matvec(lw.o_proj.data(), attn_heads.data(), attn_out.data(), H, Qdim);

                if (src_gdn != nullptr) {
                    dspine2_detail::matvec(lw.gdn_q_proj.data(), norm_h.data(), gdn_q.data(), Qdim, H);
                    dspine2_detail::matvec(lw.gdn_k_proj.data(), norm_h.data(), gdn_k.data(), Qdim, H);
                    dspine2_detail::matvec(lw.gdn_v_proj.data(), norm_h.data(), gdn_v.data(), Qdim, H);
                    if (cfg.gdn_use_conv_silu) {
                        for (float& x : gdn_q) x = dspine2_detail::silu(x);
                        for (float& x : gdn_k) x = dspine2_detail::silu(x);
                        for (float& x : gdn_v) x = dspine2_detail::silu(x);
                    }
                    const int D = cfg.head_dim;
                    for (int hd = 0; hd < cfg.num_heads; ++hd) {
                        float* S = local_gdn_state.data() + static_cast<size_t>(hd * D * D);
                        const float* qh = gdn_q.data() + static_cast<size_t>(hd * D);
                        const float* kh = gdn_k.data() + static_cast<size_t>(hd * D);
                        const float* vh = gdn_v.data() + static_cast<size_t>(hd * D);
                        float* oh = gdn_heads.data() + static_cast<size_t>(hd * D);
                        for (int dv = 0; dv < D; ++dv) {
                            float acc = 0.0f;
                            for (int dk = 0; dk < D; ++dk) {
                                acc += qh[dk] * S[static_cast<size_t>(dk * D + dv)];
                            }
                            oh[dv] = acc;
                        }
                        if (gmode == DSpine2GdnMode::InBlockWy) {
                            const float alpha = 0.05f;
                            for (int dk = 0; dk < D; ++dk) {
                                for (int dv = 0; dv < D; ++dv) {
                                    S[static_cast<size_t>(dk * D + dv)] =
                                        0.95f * S[static_cast<size_t>(dk * D + dv)] + alpha * kh[dk] * vh[dv];
                                }
                            }
                        }
                    }
                    dspine2_detail::matvec(lw.gdn_o_proj.data(), gdn_heads.data(), gdn_out.data(), H, Qdim);
                    for (int d = 0; d < H; ++d) {
                        attn_out[static_cast<size_t>(d)] += lw.clsm_gate * gdn_out[static_cast<size_t>(d)];
                    }
                }

                for (int d = 0; d < H; ++d) {
                    hs[d] += attn_out[static_cast<size_t>(d)];
                }
            }

            if (cfg.is_qsp_hop_layer(l)) {
                apply_token_spine(lw, out_hidden);
            }

            for (int s = 0; s < B; ++s) {
                float* hs = out_hidden.data() + static_cast<size_t>(s) * static_cast<size_t>(H);
                dspine2_detail::rms_norm_row(hs, norm_h.data(), H, cfg.rms_norm_eps);
                dspine2_detail::matvec(lw.mlp_gate.data(), norm_h.data(), mlp_g.data(), I, H);
                dspine2_detail::matvec(lw.mlp_up.data(), norm_h.data(), mlp_u.data(), I, H);
                for (int i = 0; i < I; ++i) {
                    mlp_g[static_cast<size_t>(i)] = dspine2_detail::silu(mlp_g[static_cast<size_t>(i)]) * mlp_u[static_cast<size_t>(i)];
                }
                dspine2_detail::matvec(lw.mlp_down.data(), mlp_g.data(), mlp_out.data(), H, I);
                for (int d = 0; d < H; ++d) {
                    hs[d] += mlp_out[static_cast<size_t>(d)];
                }
            }
        }
    }

    void draft_block(
        int32_t anchor_tok,
        int anchor_pos,
        int num_draft,
        const DSpine2SharedTargetContext& ctx,
        int32_t* out_drafts,
        DraftTokenDist* out_dists = nullptr,
        std::mt19937* rng = nullptr) const {
        const int max_slots = cfg.sample_from_anchor ? cfg.block_size : std::max(1, cfg.block_size - 1);
        const int K = std::clamp(num_draft, 1, std::min(cfg.num_proposals, max_slots));
        const int H = cfg.hidden_size;
        const int V = cfg.vocab_size;
        const int Ti = std::max(1, cfg.tail_intermediate_size);

        std::vector<float> block_h;
        compute_block_hidden(anchor_tok, anchor_pos, ctx, block_h);

        std::vector<float> logits(static_cast<size_t>(V));
        std::vector<float> refined(static_cast<size_t>(H));
        std::vector<float> tail_p(static_cast<size_t>(Ti));
        std::vector<float> tail_c(static_cast<size_t>(Ti));
        std::vector<float> tail_delta(static_cast<size_t>(H));

        int32_t prev_tok = std::clamp(anchor_tok, 0, V - 1);
        for (int p = 0; p < K; ++p) {
            const int slot = cfg.sample_from_anchor ? p : (p + 1);
            const float* hs = block_h.data() + static_cast<size_t>(slot) * static_cast<size_t>(H);
            std::copy(hs, hs + H, refined.begin());

            if (cfg.tail_mode == DSpine2TailMode::CausalDual && !(cfg.tail_protect_slot0 && slot == 0)) {
                const float* prev_emb = weights.target_embed.data() + static_cast<size_t>(prev_tok) * static_cast<size_t>(H);
                dspine2_detail::matvec(weights.tail_prev_proj.data(), prev_emb, tail_p.data(), Ti, H);
                dspine2_detail::matvec(weights.tail_cur_proj.data(), hs, tail_c.data(), Ti, H);
                for (int i = 0; i < Ti; ++i) {
                    tail_p[static_cast<size_t>(i)] = dspine2_detail::silu(tail_p[static_cast<size_t>(i)] + tail_c[static_cast<size_t>(i)]);
                }
                dspine2_detail::matvec(weights.tail_out_proj.data(), tail_p.data(), tail_delta.data(), H, Ti);
                for (int d = 0; d < H; ++d) {
                    refined[static_cast<size_t>(d)] += tail_delta[static_cast<size_t>(d)];
                }
            }

            dspine2_detail::matvec(weights.target_lm_head.data(), refined.data(), logits.data(), V, H);
            const int cand_k = std::min(V, std::max(1, cfg.pass1_topk_cand));
            std::vector<int32_t> idx(static_cast<size_t>(V));
            std::iota(idx.begin(), idx.end(), 0);
            std::partial_sort(idx.begin(), idx.begin() + cand_k, idx.end(), [&](int32_t a, int32_t b) {
                return logits[static_cast<size_t>(a)] > logits[static_cast<size_t>(b)];
            });

            const int keep = std::min(cand_k, 16);
            const float max_l = logits[static_cast<size_t>(idx[0])];
            double sum_e = 0.0;
            double exps[16] = {};
            for (int c = 0; c < keep; ++c) {
                exps[c] = std::exp(static_cast<double>(logits[static_cast<size_t>(idx[static_cast<size_t>(c)])] - max_l));
                sum_e += exps[c];
            }

            int32_t chosen_tok = idx[0];
            if (rng != nullptr) {
                std::uniform_real_distribution<double> u01(0.0, 1.0);
                double draw = u01(*rng) * sum_e;
                for (int c = 0; c < keep; ++c) {
                    draw -= exps[c];
                    if (draw <= 0.0 || c == keep - 1) {
                        chosen_tok = idx[static_cast<size_t>(c)];
                        break;
                    }
                }
            }
            out_drafts[p] = chosen_tok;
            prev_tok = chosen_tok;

            if (out_dists != nullptr) {
                if (rng != nullptr) {
                    out_dists[p].count = keep;
                    for (int c = 0; c < keep; ++c) {
                        out_dists[p].probs[c] = static_cast<float>(exps[c] / sum_e);
                        out_dists[p].ids[c] = idx[static_cast<size_t>(c)];
                    }
                    out_dists[p].pre_conf = (keep > 0) ? out_dists[p].probs[0] : 0.0f;
                } else {
                    out_dists[p].count = 1;
                    out_dists[p].probs[0] = 1.0f;
                    out_dists[p].ids[0] = chosen_tok;
                    out_dists[p].pre_conf = (keep > 0 && sum_e > 0.0) ? static_cast<float>(exps[0] / sum_e) : 1.0f;
                }
            }
        }
    }

private:
    const DSpine2SharedKvLayer* find_shared_kv(const DSpine2SharedTargetContext& ctx, int layer_idx) const {
        int want = -1;
        if (static_cast<size_t>(layer_idx) < cfg.qsa_target_layers.size()) {
            want = cfg.qsa_target_layers[static_cast<size_t>(layer_idx)];
        } else if (static_cast<size_t>(layer_idx) < cfg.window_kv_layers.size()) {
            want = cfg.window_kv_layers[static_cast<size_t>(layer_idx)];
        }
        for (const auto& kv : ctx.shared_kv) {
            if (kv.target_layer_id == want) return &kv;
        }
        return ctx.shared_kv.empty() ? nullptr : &ctx.shared_kv[0];
    }

    const DSpine2GdnState* find_gdn_state(const DSpine2SharedTargetContext& ctx, int target_layer) const {
        for (const auto& g : ctx.gdn_states) {
            if (g.target_layer_id == target_layer) return &g;
        }
        return nullptr;
    }

    void shared_sparse_attention(const DSpine2SharedKvLayer& kv, const float* q, float* out) const {
        const int S = kv.seq_len;
        const int D = cfg.head_dim;
        const int gqa = cfg.num_heads / cfg.num_kv_heads;
        const float scale = 1.0f / std::sqrt(static_cast<float>(D));
        const int loc_start = std::max(0, S - std::max(1, cfg.w_loc));
        const int top_sel = std::min(S, std::max(1, cfg.k_sel));

        std::vector<std::pair<float, int>> scores(static_cast<size_t>(S));
        for (int hd = 0; hd < cfg.num_heads; ++hd) {
            const int kvh = hd / gqa;
            const float* qh = q + static_cast<size_t>(hd * D);
            for (int t = 0; t < S; ++t) {
                const float* kh = kv.k_cache.data() + static_cast<size_t>((t * kv.num_kv_heads + kvh) * D);
                float dot = 0.0f;
                for (int d = 0; d < D; ++d) dot += qh[d] * kh[d];
                scores[static_cast<size_t>(t)] = {dot * scale, t};
            }
            std::vector<int> active;
            active.reserve(static_cast<size_t>(S));
            for (int t = loc_start; t < S; ++t) active.push_back(t);
            if (loc_start > 0 && top_sel > static_cast<int>(active.size())) {
                const int extra = std::min(loc_start, top_sel - static_cast<int>(active.size()));
                std::partial_sort(scores.begin(), scores.begin() + extra, scores.begin() + loc_start,
                                  [](const auto& a, const auto& b) { return a.first > b.first; });
                for (int i = 0; i < extra; ++i) active.push_back(scores[static_cast<size_t>(i)].second);
            }

            float max_s = -1e30f;
            for (int t : active) {
                const float* kh = kv.k_cache.data() + static_cast<size_t>((t * kv.num_kv_heads + kvh) * D);
                float dot = 0.0f;
                for (int d = 0; d < D; ++d) dot += qh[d] * kh[d];
                max_s = std::max(max_s, dot * scale);
            }
            float sum_w = 0.0f;
            float* oh = out + static_cast<size_t>(hd * D);
            std::fill(oh, oh + D, 0.0f);
            for (int t : active) {
                const float* kh = kv.k_cache.data() + static_cast<size_t>((t * kv.num_kv_heads + kvh) * D);
                const float* vh = kv.v_cache.data() + static_cast<size_t>((t * kv.num_kv_heads + kvh) * D);
                float dot = 0.0f;
                for (int d = 0; d < D; ++d) dot += qh[d] * kh[d];
                const float w = std::exp(dot * scale - max_s);
                sum_w += w;
                for (int d = 0; d < D; ++d) oh[d] += w * vh[d];
            }
            if (sum_w > 0.0f) {
                const float inv = 1.0f / sum_w;
                for (int d = 0; d < D; ++d) oh[d] *= inv;
            }
        }
    }

    void apply_token_spine(const DSpine2LayerWeights& lw, std::vector<float>& block_h) const {
        const int B = cfg.block_size;
        const int H = cfg.hidden_size;
        const int V = std::min(cfg.vocab_size, std::max(1, cfg.qsp_core_k));
        const int M = std::min(V, std::max(1, cfg.qsp_top_m));
        const int Qr = std::max(1, cfg.qsp_translator_rank);

        std::vector<float> expected_embs(static_cast<size_t>(B * H), 0.0f);
        std::vector<float> logits(static_cast<size_t>(V));
        std::vector<int32_t> idx(static_cast<size_t>(V));

        for (int s = 0; s < B; ++s) {
            const float* hs = block_h.data() + static_cast<size_t>(s) * static_cast<size_t>(H);
            dspine2_detail::matvec(weights.target_lm_head.data(), hs, logits.data(), V, H);
            std::iota(idx.begin(), idx.end(), 0);
            std::partial_sort(idx.begin(), idx.begin() + M, idx.end(), [&](int32_t a, int32_t b) {
                return logits[static_cast<size_t>(a)] > logits[static_cast<size_t>(b)];
            });
            const float max_l = logits[static_cast<size_t>(idx[0])];
            float sum_e = 0.0f;
            std::vector<float> wts(static_cast<size_t>(M));
            for (int m = 0; m < M; ++m) {
                wts[static_cast<size_t>(m)] = std::exp(logits[static_cast<size_t>(idx[static_cast<size_t>(m)])] - max_l);
                sum_e += wts[static_cast<size_t>(m)];
            }
            float* dst = expected_embs.data() + static_cast<size_t>(s) * static_cast<size_t>(H);
            for (int m = 0; m < M; ++m) {
                const float prob = wts[static_cast<size_t>(m)] / sum_e;
                const float* emb = weights.target_embed.data() + static_cast<size_t>(idx[static_cast<size_t>(m)]) * static_cast<size_t>(H);
                for (int d = 0; d < H; ++d) dst[d] += prob * emb[d];
            }
        }

        std::vector<float> mid(static_cast<size_t>(Qr));
        std::vector<float> inj(static_cast<size_t>(H));
        for (int s = 1; s < B; ++s) {
            const float* prev_exp = expected_embs.data() + static_cast<size_t>(s - 1) * static_cast<size_t>(H);
            dspine2_detail::matvec(lw.qsp_down.data(), prev_exp, mid.data(), Qr, H);
            for (float& x : mid) x = dspine2_detail::silu(x);
            dspine2_detail::matvec(lw.qsp_up.data(), mid.data(), inj.data(), H, Qr);
            float* hs = block_h.data() + static_cast<size_t>(s) * static_cast<size_t>(H);
            for (int d = 0; d < H; ++d) {
                hs[d] += lw.qsp_gate * inj[static_cast<size_t>(d)];
            }
        }
    }
};

inline DSpine2VerifyResult dspine2_verify_greedy(
    const std::vector<int32_t>& drafted,
    const std::vector<int32_t>& target_out,
    int start_pos) {
    DSpine2VerifyResult res{};
    const int k = static_cast<int>(drafted.size());
    int acc = 0;
    while (acc < k && acc < static_cast<int>(target_out.size()) &&
           drafted[static_cast<size_t>(acc)] == target_out[static_cast<size_t>(acc)]) {
        ++acc;
    }
    res.accepted_count = acc;
    res.bonus_token = (acc < static_cast<int>(target_out.size()))
        ? target_out[static_cast<size_t>(acc)]
        : 0;
    res.new_pos = start_pos + acc + 1;
    res.rollback_pos = res.new_pos;
    return res;
}

inline DSpine2VerifyResult dspine2_verify_sampled(
    const std::vector<int32_t>& drafted,
    const std::vector<DraftTokenDist>& draft_dists,
    const std::vector<std::vector<float>>& target_probs,
    int start_pos,
    std::mt19937& rng) {
    DSpine2VerifyResult res{};
    const int k = static_cast<int>(drafted.size());
    std::uniform_real_distribution<double> u01(0.0, 1.0);

    auto lookup_q = [&](int step, int32_t tok) -> double {
        if (step < 0 || static_cast<size_t>(step) >= draft_dists.size()) return 0.0;
        const auto& d = draft_dists[static_cast<size_t>(step)];
        const int n = std::min(d.count, 16);
        for (int c = 0; c < n; ++c) {
            if (d.ids[c] == tok) return static_cast<double>(d.probs[c]);
        }
        return 0.0;
    };

    int acc = 0;
    for (int i = 0; i < k; ++i) {
        const int32_t tok = drafted[static_cast<size_t>(i)];
        const auto& p_vec = target_probs[static_cast<size_t>(i)];
        const double p_x = (tok >= 0 && static_cast<size_t>(tok) < p_vec.size()) ? static_cast<double>(p_vec[static_cast<size_t>(tok)]) : 0.0;
        const double q_x = lookup_q(i, tok);
        const double accept_prob = (q_x <= 0.0) ? (p_x > 0.0 ? 1.0 : 0.0) : std::min(1.0, p_x / q_x);
        if (u01(rng) < accept_prob) {
            ++acc;
        } else {
            double sum_rem = 0.0;
            std::vector<double> rem(p_vec.size(), 0.0);
            for (size_t v = 0; v < p_vec.size(); ++v) {
                const double r = std::max(0.0, static_cast<double>(p_vec[v]) - lookup_q(i, static_cast<int32_t>(v)));
                rem[v] = r;
                sum_rem += r;
            }
            int32_t chosen = 0;
            if (sum_rem > 0.0) {
                double draw = u01(rng) * sum_rem;
                for (size_t v = 0; v < rem.size(); ++v) {
                    draw -= rem[v];
                    if (draw <= 0.0) {
                        chosen = static_cast<int32_t>(v);
                        break;
                    }
                }
            }
            res.accepted_count = acc;
            res.bonus_token = chosen;
            res.new_pos = start_pos + acc + 1;
            res.rollback_pos = res.new_pos;
            return res;
        }
    }

    res.accepted_count = acc;
    int32_t bonus = 0;
    if (static_cast<size_t>(acc) < target_probs.size() && !target_probs[static_cast<size_t>(acc)].empty()) {
        const auto& p_last = target_probs[static_cast<size_t>(acc)];
        double draw = u01(rng);
        for (size_t v = 0; v < p_last.size(); ++v) {
            draw -= static_cast<double>(p_last[v]);
            if (draw <= 0.0) {
                bonus = static_cast<int32_t>(v);
                break;
            }
        }
    }
    res.bonus_token = bonus;
    res.new_pos = start_pos + acc + 1;
    res.rollback_pos = res.new_pos;
    return res;
}

}
