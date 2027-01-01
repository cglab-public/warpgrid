#pragma once
#include "ct_int4_format.hpp"
#include "models/hy4_flash/config.hpp"
#include <algorithm>
#include <stdexcept>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>

namespace ink {
namespace hy4_flash_ref {

/**
 * Exact NumPy `SeedSequence` + `PCG64` implementation matching
 * `np.random.default_rng(seed).integers(0, bound, size=n, dtype=np.int64)`.
 */
class NumpyPcg64 {
public:
    /** Constructs a PCG64 generator seeded identically to `np.random.default_rng(seed)`. */
    explicit NumpyPcg64(uint64_t seed) {
        std::vector<uint32_t> entropy;
        if (seed == 0u) {
            entropy.push_back(0u);
        } else {
            uint64_t s = seed;
            while (s > 0u) {
                entropy.push_back(static_cast<uint32_t>(s & 0xFFFFFFFFu));
                s >>= 32u;
            }
        }
        uint32_t pool[4];
        seed_sequence_pool(entropy, pool);
        uint32_t words[8];
        generate_state(pool, words, 8);
        const __uint128_t u0 = (static_cast<__uint128_t>(words[1]) << 32u) | static_cast<__uint128_t>(words[0]);
        const __uint128_t u1 = (static_cast<__uint128_t>(words[3]) << 32u) | static_cast<__uint128_t>(words[2]);
        const __uint128_t u2 = (static_cast<__uint128_t>(words[5]) << 32u) | static_cast<__uint128_t>(words[4]);
        const __uint128_t u3 = (static_cast<__uint128_t>(words[7]) << 32u) | static_cast<__uint128_t>(words[6]);
        const __uint128_t init_state = (u0 << 64u) | u1;
        const __uint128_t init_inc = (u2 << 64u) | u3;
        state_ = 0u;
        inc_ = (init_inc << 1u) | static_cast<__uint128_t>(1u);
        step();
        state_ += init_state;
        step();
    }

    /** Generates the next 64-bit unsigned integer using PCG-XSL-RR-128/64. */
    uint64_t next_u64() {
        step();
        const uint64_t hi = static_cast<uint64_t>(state_ >> 64u);
        const uint64_t lo = static_cast<uint64_t>(state_);
        const uint64_t x = hi ^ lo;
        const unsigned rot = static_cast<unsigned>(state_ >> 122u);
        return rot == 0u ? x : ((x >> rot) | (x << (64u - rot)));
    }

    /** Draws a uniform integer in `[0, bound)` matching NumPy's Lemire `random_bounded_uint64`. */
    int64_t next_bounded_i64(int64_t bound) {
        if (bound <= 1) return 0;
        const uint64_t ub = static_cast<uint64_t>(bound);
        __uint128_t m = static_cast<__uint128_t>(next_u64()) * static_cast<__uint128_t>(ub);
        uint64_t lo = static_cast<uint64_t>(m);
        if (lo < ub) {
            const uint64_t thresh = (0ULL - ub) % ub;
            while (lo < thresh) {
                m = static_cast<__uint128_t>(next_u64()) * static_cast<__uint128_t>(ub);
                lo = static_cast<uint64_t>(m);
            }
        }
        return static_cast<int64_t>(m >> 64u);
    }

private:
    static constexpr __uint128_t kMul =
        (static_cast<__uint128_t>(2549297995355413924ULL) << 64u) |
        static_cast<__uint128_t>(4865540595714422341ULL);
    __uint128_t state_ = 0u;
    __uint128_t inc_ = 1u;

    void step() { state_ = state_ * kMul + inc_; }

    static uint32_t hashmix(uint32_t value, uint32_t& hash_const) {
        value ^= hash_const;
        hash_const *= 0x931E8875u;
        value *= hash_const;
        value ^= value >> 16u;
        return value;
    }

    static uint32_t mix(uint32_t x, uint32_t y) {
        uint32_t r = 0xCA01F9DDu * x - 0x4973F715u * y;
        r ^= r >> 16u;
        return r;
    }

    static void seed_sequence_pool(const std::vector<uint32_t>& entropy, uint32_t pool[4]) {
        uint32_t hash_const = 0x43B0D7E5u;
        for (size_t i = 0; i < 4; ++i) {
            pool[i] = hashmix(i < entropy.size() ? entropy[i] : 0u, hash_const);
        }
        for (size_t i = 0; i < 4; ++i) {
            for (size_t j = 0; j < 4; ++j) {
                if (i != j) pool[j] = mix(pool[j], hashmix(pool[i], hash_const));
            }
        }
        for (size_t i = 4; i < entropy.size(); ++i) {
            for (size_t j = 0; j < 4; ++j) {
                pool[j] = mix(pool[j], hashmix(entropy[i], hash_const));
            }
        }
    }

    static void generate_state(const uint32_t pool[4], uint32_t* out, size_t n) {
        uint32_t hash_const = 0x8B51F9DDu;
        for (size_t i = 0; i < n; ++i) {
            uint32_t val = pool[i % 4u];
            val ^= hash_const;
            hash_const *= 0x58F38DEDu;
            val *= hash_const;
            val ^= val >> 16u;
            out[i] = val;
        }
    }
};

/** Computes per-layer Engram hash multipliers matching `FlashEngramLayout::load_lookup`. */
inline std::vector<int64_t> compute_engram_multipliers(
    int seed,
    int layer_id_one_based,
    int max_ngram_size,
    int64_t compressed_vocab_size) {
    const int64_t max_i64 = std::numeric_limits<int64_t>::max();
    const int64_t bound = std::max<int64_t>(1, (max_i64 / compressed_vocab_size) / 2);
    const uint64_t rng_seed = static_cast<uint64_t>(static_cast<int64_t>(seed) + 10007LL * layer_id_one_based);
    NumpyPcg64 rng(rng_seed);
    std::vector<int64_t> out(static_cast<size_t>(max_ngram_size), 1);
    for (int i = 0; i < max_ngram_size; ++i) {
        out[static_cast<size_t>(i)] = rng.next_bounded_i64(bound) * 2 + 1;
    }
    return out;
}

/**
 * Computes the multipliers for a checkpoint's token map. The compressed vocabulary is the highest mapped id plus one,
 * which is smaller than the map because several tokens share an id. An empty map falls back to `vocab_size`.
 */
inline std::vector<int64_t> engram_multipliers_for_map(
    int seed,
    int layer_id_one_based,
    int max_ngram_size,
    const std::vector<int32_t>& token_map,
    int64_t vocab_size) {
    const int64_t compressed =
        token_map.empty() ? vocab_size : static_cast<int64_t>(*std::max_element(token_map.begin(), token_map.end())) + 1;
    return compute_engram_multipliers(seed, layer_id_one_based, max_ngram_size, compressed);
}

/**
 * Validates a checkpoint's token map and extends it to `vocab_size` with the compressed pad id, so that vocabulary rows
 * past the end of the map hash like padding. Returns the compressed pad id.
 */
inline int32_t complete_engram_token_map(std::vector<int32_t>& token_map, int pad_token_id, int vocab_size) {
    if (vocab_size <= 0 || token_map.empty() || token_map.size() > static_cast<size_t>(vocab_size)) {
        throw std::runtime_error("Hy4Flash Engram token map does not fit the vocabulary");
    }
    if (pad_token_id < 0 || static_cast<size_t>(pad_token_id) >= token_map.size()) {
        throw std::runtime_error("Hy4Flash engram_pad_id is outside the Engram token map");
    }
    for (const int32_t id : token_map) {
        if (id < 0 || id >= vocab_size) throw std::runtime_error("Hy4Flash Engram token map has an invalid id");
    }
    const int32_t pad_mapped = token_map[static_cast<size_t>(pad_token_id)];
    token_map.resize(static_cast<size_t>(vocab_size), pad_mapped);
    return pad_mapped;
}

/**
 * Computes Engram global hash buckets for a single sequence `input_ids[0..T-1]` on one Engram layer.
 * Output has shape `[T, (max_ngram_size - 1) * n_heads]` with `-1` for skipped tokens.
 */
inline void compute_engram_hashes_seq(
    const int32_t* input_ids,
    int T,
    const int32_t* token_map,
    int vocab_size,
    int32_t pad_mapped_id,
    int32_t pad_token_id,
    const int64_t* multipliers,
    const int64_t* primes,
    const int64_t* offsets,
    int max_ngram_size,
    int n_heads,
    int32_t* out_buckets) {
    const int cols = (max_ngram_size - 1) * n_heads;
    for (int t = 0; t < T; ++t) {
        const int32_t own = input_ids[t];
        const bool skip = (own < 0 || own >= vocab_size || own == pad_token_id);
        bool blocked = false;
        int64_t rolling = 0;
        for (int shift = 0; shift < max_ngram_size; ++shift) {
            const int hist = t - shift;
            int64_t source = pad_mapped_id;
            if (hist < 0) {
                blocked = true;
            } else {
                const int32_t src_id = input_ids[hist];
                if (src_id < 0 || src_id >= vocab_size) {
                    blocked = true;
                } else {
                    source = static_cast<int64_t>(token_map[src_id]);
                }
            }
            const int64_t term = (blocked ? static_cast<int64_t>(pad_mapped_id) : source) * multipliers[shift];
            rolling ^= term;
            if (shift > 0) {
                for (int h = 0; h < n_heads; ++h) {
                    const int col = (shift - 1) * n_heads + h;
                    if (skip) {
                        out_buckets[static_cast<size_t>(t) * cols + col] = -1;
                    } else {
                        const int64_t p = primes[col];
                        int64_t b = rolling % p;
                        if (b < 0) b += p;
                        b += offsets[col];
                        out_buckets[static_cast<size_t>(t) * cols + col] = static_cast<int32_t>(b);
                    }
                }
            }
        }
    }
}

/**
 * Computes balanced TP head partition `[head_start, head_end)` for Engram hash heads,
 * matching `vllm.models.hy_v4_flash.common.engram.head_range`.
 */
inline std::pair<int, int> engram_head_range(const std::vector<int64_t>& sizes, int tp, int rank) {
    const int n = static_cast<int>(sizes.size());
    std::vector<int64_t> prefix(static_cast<size_t>(n + 1), 0);
    for (int i = 0; i < n; ++i) prefix[static_cast<size_t>(i + 1)] = prefix[static_cast<size_t>(i)] + sizes[static_cast<size_t>(i)];
    std::vector<int> boundaries;
    boundaries.push_back(0);
    for (int r = 1; r < tp; ++r) {
        const double target = static_cast<double>(prefix[static_cast<size_t>(n)]) * static_cast<double>(r) / static_cast<double>(tp);
        int best = boundaries.back() + 1;
        double best_diff = std::abs(static_cast<double>(prefix[static_cast<size_t>(best)]) - target);
        for (int i = best + 1; i <= n - (tp - r); ++i) {
            const double diff = std::abs(static_cast<double>(prefix[static_cast<size_t>(i)]) - target);
            if (diff < best_diff) {
                best_diff = diff;
                best = i;
            }
        }
        boundaries.push_back(best);
    }
    boundaries.push_back(n);
    return {boundaries[static_cast<size_t>(rank)], boundaries[static_cast<size_t>(rank + 1)]};
}

/**
 * Reference FP32 iHC pre-layer (`HYV4HCPreLayer`):
 * reduces `x[T, hc, H]` into `y[T, H]` and emits `post_gates[T, hc]`.
 */
inline void ihc_pre(
    const float* x,
    const float* hc_fn,
    const float* hc_scale,
    const float* hc_base,
    float* out_y,
    float* out_post,
    int T,
    int hc,
    int H,
    float magnitude = 2.0f,
    float hc_eps = 1e-6f,
    float norm_eps = 1e-5f) {
    const int flat_dim = hc * H;
    const int mix_dim = 2 * hc;
    for (int t = 0; t < T; ++t) {
        const float* xt = x + static_cast<size_t>(t) * flat_dim;
        double sq = 0.0;
        for (int i = 0; i < flat_dim; ++i) sq += static_cast<double>(xt[i]) * static_cast<double>(xt[i]);
        const float inv_rms = static_cast<float>(1.0 / std::sqrt(sq / static_cast<double>(flat_dim) + static_cast<double>(norm_eps)));

        std::vector<float> pre(static_cast<size_t>(hc), 0.0f);
        for (int m = 0; m < mix_dim; ++m) {
            const float* w = hc_fn + static_cast<size_t>(m) * flat_dim;
            double dot = 0.0;
            for (int i = 0; i < flat_dim; ++i) dot += static_cast<double>(xt[i]) * static_cast<double>(w[i]);
            const float mix_val = static_cast<float>(dot) * inv_rms;
            if (m < hc) {
                const float logit = mix_val * hc_scale[0] + hc_base[m];
                pre[static_cast<size_t>(m)] = 1.0f / (1.0f + std::exp(-logit)) + hc_eps;
            } else {
                const int c = m - hc;
                const float logit = mix_val * hc_scale[1] + hc_base[m];
                out_post[static_cast<size_t>(t) * hc + c] = magnitude / (1.0f + std::exp(-logit)) + hc_eps;
            }
        }
        float* yt = out_y + static_cast<size_t>(t) * H;
        for (int d = 0; d < H; ++d) {
            double acc = 0.0;
            for (int c = 0; c < hc; ++c) {
                acc += static_cast<double>(pre[static_cast<size_t>(c)]) * static_cast<double>(xt[static_cast<size_t>(c) * H + d]);
            }
            yt[d] = static_cast<float>(acc);
        }
    }
}

/**
 * Reference FP32 iHC post-layer (`HYV4HCPostLayer`):
 * `residual[t, c, d] += post[t, c] * sub_out[t, d]`.
 */
inline void ihc_post(
    const float* sub_out,
    const float* post,
    float* residual,
    int T,
    int hc,
    int H) {
    for (int t = 0; t < T; ++t) {
        const float* st = sub_out + static_cast<size_t>(t) * H;
        for (int c = 0; c < hc; ++c) {
            const float p = post[static_cast<size_t>(t) * hc + c];
            float* rc = residual + (static_cast<size_t>(t) * hc + c) * H;
            for (int d = 0; d < H; ++d) {
                rc[d] += p * st[d];
            }
        }
    }
}

/**
 * Reference FP32 iHC head layer (`HYV4HCHeadLayer`):
 * merges `x[T, hc, H]` into `y[T, H]`.
 */
inline void ihc_head(
    const float* x,
    const float* hc_head_fn,
    float hc_head_scale,
    const float* hc_head_base,
    float* out_y,
    int T,
    int hc,
    int H,
    float hc_eps = 1e-6f,
    float norm_eps = 1e-5f) {
    const int flat_dim = hc * H;
    for (int t = 0; t < T; ++t) {
        const float* xt = x + static_cast<size_t>(t) * flat_dim;
        double sq = 0.0;
        for (int i = 0; i < flat_dim; ++i) sq += static_cast<double>(xt[i]) * static_cast<double>(xt[i]);
        const float inv_rms = static_cast<float>(1.0 / std::sqrt(sq / static_cast<double>(flat_dim) + static_cast<double>(norm_eps)));

        std::vector<float> pre(static_cast<size_t>(hc), 0.0f);
        for (int c = 0; c < hc; ++c) {
            const float* w = hc_head_fn + static_cast<size_t>(c) * flat_dim;
            double dot = 0.0;
            for (int i = 0; i < flat_dim; ++i) dot += static_cast<double>(xt[i]) * static_cast<double>(w[i]);
            const float logit = static_cast<float>(dot) * inv_rms * hc_head_scale + hc_head_base[c];
            pre[static_cast<size_t>(c)] = 1.0f / (1.0f + std::exp(-logit)) + hc_eps;
        }
        float* yt = out_y + static_cast<size_t>(t) * H;
        for (int d = 0; d < H; ++d) {
            double acc = 0.0;
            for (int c = 0; c < hc; ++c) {
                acc += static_cast<double>(pre[static_cast<size_t>(c)]) * static_cast<double>(xt[static_cast<size_t>(c) * H + d]);
            }
            yt[d] = static_cast<float>(acc);
        }
    }
}

/**
 * Reference FP32 gated key pooling for IndexPool (`_pool_lanes` + `key_norm`):
 * pools `R` members `[R, 2*D]` (`values` in `[0..D)`, `gates` in `[D..2*D)`)
 * using intra-group APE `[R, D]` and RMSNorm `norm_w[D]`.
 */
inline void indexpool_gated_pool(
    const float* val_gate,
    const float* ape,
    const float* norm_w,
    float* out_key,
    int R,
    int D,
    float eps = 1e-5f) {
    std::vector<float> pooled(static_cast<size_t>(D), 0.0f);
    for (int d = 0; d < D; ++d) {
        float peak = -std::numeric_limits<float>::infinity();
        for (int r = 0; r < R; ++r) {
            const float g = val_gate[static_cast<size_t>(r) * (2 * D) + D + d] + ape[static_cast<size_t>(r) * D + d];
            if (g > peak) peak = g;
        }
        double total = 0.0;
        for (int r = 0; r < R; ++r) {
            const float g = val_gate[static_cast<size_t>(r) * (2 * D) + D + d] + ape[static_cast<size_t>(r) * D + d];
            total += std::exp(static_cast<double>(g - peak));
        }
        double acc = 0.0;
        for (int r = 0; r < R; ++r) {
            const float g = val_gate[static_cast<size_t>(r) * (2 * D) + D + d] + ape[static_cast<size_t>(r) * D + d];
            const double w = std::exp(static_cast<double>(g - peak)) / total;
            acc += w * static_cast<double>(val_gate[static_cast<size_t>(r) * (2 * D) + d]);
        }
        pooled[static_cast<size_t>(d)] = static_cast<float>(acc);
    }
    double sq = 0.0;
    for (int d = 0; d < D; ++d) sq += static_cast<double>(pooled[static_cast<size_t>(d)]) * static_cast<double>(pooled[static_cast<size_t>(d)]);
    const float inv_rms = static_cast<float>(1.0 / std::sqrt(sq / static_cast<double>(D) + static_cast<double>(eps)));
    for (int d = 0; d < D; ++d) {
        out_key[d] = pooled[static_cast<size_t>(d)] * inv_rms * norm_w[d];
    }
}

/** Applies interleaved RoPE at `position` to the trailing `rope_dim` channels of an IndexPool query or group key `[D]`. */
inline void indexpool_rope(float* x, int D, int rope_dim, int position, float theta) {
    float* tail = x + (D - rope_dim);
    for (int i = 0; i < rope_dim / 2; ++i) {
        const float ang = static_cast<float>(position) * std::pow(theta, -static_cast<float>(2 * i) / static_cast<float>(rope_dim));
        const float c = std::cos(ang);
        const float s = std::sin(ang);
        const float x0 = tail[2 * i];
        const float x1 = tail[2 * i + 1];
        tail[2 * i] = x0 * c - x1 * s;
        tail[2 * i + 1] = x1 * c + x0 * s;
    }
}

/** Scores rotated group keys `[groups, D]` as `sum_h weight[h] * relu(dot(query[h], key))` for one token. */
inline std::vector<float> indexpool_scores(const float* query, const float* weight, const float* keys, int groups, int heads, int D) {
    std::vector<float> out(static_cast<size_t>(groups), 0.0f);
    for (int g = 0; g < groups; ++g) {
        double total = 0.0;
        for (int h = 0; h < heads; ++h) {
            double dot = 0.0;
            for (int d = 0; d < D; ++d) {
                dot += static_cast<double>(query[static_cast<size_t>(h) * D + d]) * keys[static_cast<size_t>(g) * D + d];
            }
            total += weight[h] * std::max(dot, 0.0);
        }
        out[static_cast<size_t>(g)] = static_cast<float>(total);
    }
    return out;
}

/**
 * Selects the token indices that the token at index `pos` may attend to: the causal tokens of its own group, the
 * best-scoring strictly earlier groups that fit in `budget - R` tokens, then -1. `scores` covers groups `[0, pos / R)`.
 */
inline std::vector<int32_t> indexpool_select(const std::vector<float>& scores, int pos, int R, int budget) {
    const int own = pos / R;
    std::vector<int> order(static_cast<size_t>(own));
    for (int g = 0; g < own; ++g) order[static_cast<size_t>(g)] = g;
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return scores[static_cast<size_t>(a)] > scores[static_cast<size_t>(b)]; });
    order.resize(static_cast<size_t>(std::min(own, (budget - R) / R)));
    std::vector<int32_t> out;
    for (int p = own * R; p <= pos; ++p) out.push_back(p);
    for (const int g : order) {
        for (int r = 0; r < R; ++r) out.push_back(g * R + r);
    }
    out.resize(static_cast<size_t>(budget), -1);
    return out;
}

/**
 * Reference FP32 LatentMoE routing (sigmoid + bias selection + top-k normalization + scaling).
 */
inline void latent_moe_route(
    const float* router_logits,
    const float* e_score_bias,
    int32_t* out_ids,
    float* out_weights,
    int T,
    int E,
    int K,
    float routed_scaling_factor,
    bool norm_topk_prob = true) {
    for (int t = 0; t < T; ++t) {
        const float* lg = router_logits + static_cast<size_t>(t) * E;
        std::vector<float> scores(static_cast<size_t>(E));
        std::vector<int> idx(static_cast<size_t>(E));
        for (int e = 0; e < E; ++e) {
            scores[static_cast<size_t>(e)] = 1.0f / (1.0f + std::exp(-lg[e]));
            idx[static_cast<size_t>(e)] = e;
        }
        auto sel_score = [&](int e) -> float {
            return scores[static_cast<size_t>(e)] + (e_score_bias ? e_score_bias[e] : 0.0f);
        };
        std::partial_sort(idx.begin(), idx.begin() + K, idx.end(), [&](int a, int b) {
            const float sa = sel_score(a);
            const float sb = sel_score(b);
            return sa != sb ? sa > sb : a < b;
        });
        double sum_w = 0.0;
        for (int k = 0; k < K; ++k) {
            const int e = idx[static_cast<size_t>(k)];
            out_ids[static_cast<size_t>(t) * K + k] = e;
            const float w = scores[static_cast<size_t>(e)];
            out_weights[static_cast<size_t>(t) * K + k] = w;
            sum_w += static_cast<double>(w);
        }
        const float denom = (norm_topk_prob && sum_w > 1e-20) ? static_cast<float>(sum_w) : 1.0f;
        for (int k = 0; k < K; ++k) {
            out_weights[static_cast<size_t>(t) * K + k] =
                (out_weights[static_cast<size_t>(t) * K + k] / denom) * routed_scaling_factor;
        }
    }
}

/** Reference clamped SwiGLU used by Hy4.1-flash routed experts (`swiglu_limit = 10.0`). */
inline float clamped_swiglu(float gate, float up, float limit) {
    if (limit > 0.0f) {
        if (gate > limit) gate = limit;
        if (up > limit) up = limit;
        if (up < -limit) up = -limit;
    }
    const float silu_g = gate / (1.0f + std::exp(-gate));
    return silu_g * up;
}

/** Decodes an IEEE-like FP8 E4M3FN byte to FP32 (matching CUDA `__nv_fp8_e4m3`). */
inline float fp8_e4m3fn_to_f32(uint8_t b) {
    const uint32_t sign = (b >> 7u) & 1u;
    const uint32_t exp = (b >> 3u) & 0xFu;
    const uint32_t mant = b & 0x7u;
    if (exp == 0xFu && mant == 0x7u) return std::numeric_limits<float>::quiet_NaN();
    float val = 0.0f;
    if (exp == 0u) {
        val = std::ldexp(static_cast<float>(mant), -9);
    } else {
        val = std::ldexp(1.0f + static_cast<float>(mant) / 8.0f, static_cast<int>(exp) - 7);
    }
    return sign ? -val : val;
}

/** Dequantizes a `compressed-tensors` `float-quantized` FP8 `128x128` block-scaled matrix `[N, K]`. */
inline void dequant_fp8_block128(
    const uint8_t* w_fp8,
    const float* scales,
    float* out_f32,
    int N,
    int K,
    int block_r = 128,
    int block_c = 128) {
    const int scale_cols = (K + block_c - 1) / block_c;
    for (int r = 0; r < N; ++r) {
        const int sr = r / block_r;
        for (int c = 0; c < K; ++c) {
            const int sc = c / block_c;
            const float s = scales[static_cast<size_t>(sr) * scale_cols + sc];
            out_f32[static_cast<size_t>(r) * K + c] = fp8_e4m3fn_to_f32(w_fp8[static_cast<size_t>(r) * K + c]) * s;
        }
    }
}

/**
 * Dequantizes a `compressed-tensors` `pack-quantized` symmetric INT4 group-128 matrix `[N, K]`
 * where `packed` has shape `[N, K / 8]` (`int32`, 8 unsigned nibbles with zero-point 8)
 * and `scales` has shape `[N, K / group_size]`.
 */
inline void dequant_ct_int4_group(
    const uint32_t* packed,
    const float* scales,
    float* out_f32,
    int N,
    int K,
    int group_size = 128) {
    ink::ct_int4::dequant_matrix_f32(packed, scales, out_f32, N, K, group_size);
}

/** Maps logical token position `pos` into physical ring-buffer slot `[0, kv_cap)` when `kv_cap > 0`. */
inline int swa_ring_index(int pos, int kv_cap) noexcept {
    if (kv_cap <= 0) return pos;
    const int r = pos % kv_cap;
    return (r < 0) ? (r + kv_cap) : r;
}

/** Gathers `win_len` logical KV rows starting at `win_start` from a ring buffer into contiguous `out_rows`. */
inline void swa_ring_gather_window(
    const float* ring_kv,
    int kv_cap,
    int win_start,
    int win_len,
    int kv_stride,
    float* out_rows) {
    for (int i = 0; i < win_len; ++i) {
        const int phys = swa_ring_index(win_start + i, kv_cap);
        const float* src = ring_kv + static_cast<size_t>(phys) * static_cast<size_t>(kv_stride);
        float* dst = out_rows + static_cast<size_t>(i) * static_cast<size_t>(kv_stride);
        std::copy(src, src + kv_stride, dst);
    }
}

/** Reference online-softmax MLA attention over linear (`kv_cap == 0`) or ring-buffered (`kv_cap > 0`) KV rows. */
inline void swa_mla_attention_ref(
    const float* q,
    const float* kv_cache,
    int kv_cap,
    int cur_pos,
    int sliding_window,
    int kv_rank,
    int rope_dim,
    float softmax_scale,
    float sink_logit,
    float* out_lat) {
    const int kv_stride = kv_rank + rope_dim;
    const int j_start = (sliding_window > 0 && cur_pos + 1 > sliding_window) ? (cur_pos + 1 - sliding_window) : 0;
    double m = static_cast<double>(sink_logit);
    std::vector<double> scores(static_cast<size_t>(cur_pos - j_start + 1), 0.0);
    for (int j = j_start; j <= cur_pos; ++j) {
        const int phys = swa_ring_index(j, kv_cap);
        const float* kv = kv_cache + static_cast<size_t>(phys) * static_cast<size_t>(kv_stride);
        double dot = 0.0;
        for (int d = 0; d < kv_stride; ++d) dot += static_cast<double>(q[d]) * static_cast<double>(kv[d]);
        const double sc = dot * static_cast<double>(softmax_scale);
        scores[static_cast<size_t>(j - j_start)] = sc;
        if (sc > m) m = sc;
    }
    double denom = std::exp(static_cast<double>(sink_logit) - m);
    std::vector<double> acc(static_cast<size_t>(kv_rank), 0.0);
    for (int j = j_start; j <= cur_pos; ++j) {
        const double w = std::exp(scores[static_cast<size_t>(j - j_start)] - m);
        denom += w;
        const int phys = swa_ring_index(j, kv_cap);
        const float* kv = kv_cache + static_cast<size_t>(phys) * static_cast<size_t>(kv_stride);
        for (int d = 0; d < kv_rank; ++d) acc[static_cast<size_t>(d)] += w * static_cast<double>(kv[d]);
    }
    const double inv = (denom > 0.0) ? (1.0 / denom) : 0.0;
    for (int d = 0; d < kv_rank; ++d) out_lat[d] = static_cast<float>(acc[static_cast<size_t>(d)] * inv);
}

/** Reference MLA attention over a contiguous window `[win_start, win_start + win_len)` gathered from a ring buffer. */
inline void swa_mla_attention_window_ref(
    const float* q,
    const float* win_kv,
    int win_start,
    int win_len,
    int cur_pos,
    int sliding_window,
    int kv_rank,
    int rope_dim,
    float softmax_scale,
    float sink_logit,
    float* out_lat) {
    const int kv_stride = kv_rank + rope_dim;
    const int j_start = (sliding_window > 0 && cur_pos + 1 > sliding_window) ? (cur_pos + 1 - sliding_window) : 0;
    double m = static_cast<double>(sink_logit);
    std::vector<double> scores(static_cast<size_t>(win_len), -std::numeric_limits<double>::infinity());
    for (int c = 0; c < win_len; ++c) {
        const int j = win_start + c;
        if (j < j_start || j > cur_pos) continue;
        const float* kv = win_kv + static_cast<size_t>(c) * static_cast<size_t>(kv_stride);
        double dot = 0.0;
        for (int d = 0; d < kv_stride; ++d) dot += static_cast<double>(q[d]) * static_cast<double>(kv[d]);
        const double sc = dot * static_cast<double>(softmax_scale);
        scores[static_cast<size_t>(c)] = sc;
        if (sc > m) m = sc;
    }
    double denom = std::exp(static_cast<double>(sink_logit) - m);
    std::vector<double> acc(static_cast<size_t>(kv_rank), 0.0);
    for (int c = 0; c < win_len; ++c) {
        const int j = win_start + c;
        if (j < j_start || j > cur_pos) continue;
        const double w = std::exp(scores[static_cast<size_t>(c)] - m);
        denom += w;
        const float* kv = win_kv + static_cast<size_t>(c) * static_cast<size_t>(kv_stride);
        for (int d = 0; d < kv_rank; ++d) acc[static_cast<size_t>(d)] += w * static_cast<double>(kv[d]);
    }
    const double inv = (denom > 0.0) ? (1.0 / denom) : 0.0;
    for (int d = 0; d < kv_rank; ++d) out_lat[d] = static_cast<float>(acc[static_cast<size_t>(d)] * inv);
}

/** Encodes a finite FP32 value to the nearest FP8 E4M3FN byte (clamped to `[-448, 448]`). */
inline uint8_t f32_to_fp8_e4m3fn(float v) noexcept {
    if (std::isnan(v)) return 0x7Fu;
    const uint8_t sign = (v < 0.0f) ? 0x80u : 0x00u;
    float a = std::fabs(v);
    if (a >= 448.0f) return static_cast<uint8_t>(sign | 0x7Eu);
    if (a == 0.0f) return sign;
    uint8_t best_code = 0u;
    float best_err = a;
    for (uint8_t code = 1u; code <= 0x7Eu; ++code) {
        const float cand = fp8_e4m3fn_to_f32(code);
        const float err = std::fabs(a - cand);
        if (err < best_err) {
            best_err = err;
            best_code = code;
        }
    }
    return static_cast<uint8_t>(sign | best_code);
}

/** Quantizes a vector `src[0..n)` to per-token-scaled FP8 E4M3FN (`scale = max(|src|) / 448`). */
inline void fp8_e4m3_quantize_token(const float* src, int n, uint8_t* out_fp8, float& out_scale) {
    float max_abs = 0.0f;
    for (int i = 0; i < n; ++i) max_abs = std::max(max_abs, std::fabs(src[i]));
    if (max_abs == 0.0f) {
        out_scale = 0.0f;
        std::fill(out_fp8, out_fp8 + n, static_cast<uint8_t>(0u));
        return;
    }
    out_scale = max_abs / 448.0f;
    const float inv = 1.0f / out_scale;
    for (int i = 0; i < n; ++i) out_fp8[i] = f32_to_fp8_e4m3fn(src[i] * inv);
}

/** Dequantizes a per-token-scaled FP8 E4M3FN vector `src_fp8[0..n)` back to FP32. */
inline void fp8_e4m3_dequantize_token(const uint8_t* src_fp8, float scale, int n, float* out_f32) {
    for (int i = 0; i < n; ++i) out_f32[i] = fp8_e4m3fn_to_f32(src_fp8[i]) * scale;
}

/** Converts a BF16 bit pattern to FP32. */
inline float bf16_bits_to_f32(uint16_t b) noexcept {
    const uint32_t u = static_cast<uint32_t>(b) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

/** Converts an FP32 value to a round-to-nearest-even BF16 bit pattern. */
inline uint16_t f32_to_bf16_bits(float f) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(float));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FC0u;
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16u) & 1u)) >> 16u);
}

/** Encodes an FP32 value to IEEE FP8 E4M3FN using O(1) round-to-nearest-even, clamped to `[-448, 448]`. */
inline uint8_t f32_to_fp8_e4m3fn_fast(float v) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &v, sizeof(float));
    const uint8_t sign = static_cast<uint8_t>((u >> 24u) & 0x80u);
    const uint32_t abs_u = u & 0x7FFFFFFFu;
    if (abs_u > 0x7F800000u) return 0x7Fu;
    if (abs_u >= 0x43E00000u) return static_cast<uint8_t>(sign | 0x7Eu);
    if (abs_u <= 0x3A800000u) return sign;
    if (abs_u < 0x3C800000u) {
        const uint32_t exp_f32 = abs_u >> 23u;
        const uint32_t mant_full = (1u << 23u) | (abs_u & 0x7FFFFFu);
        const uint32_t shift = 141u - exp_f32;
        uint32_t code = mant_full >> shift;
        const uint32_t half = 1u << (shift - 1u);
        const uint32_t rem = mant_full & ((1u << shift) - 1u);
        if (rem > half || (rem == half && (code & 1u) != 0u)) ++code;
        return static_cast<uint8_t>(sign | static_cast<uint8_t>(code));
    }
    const uint32_t exp_fp8 = (abs_u >> 23u) - 120u;
    const uint32_t mant23 = abs_u & 0x7FFFFFu;
    uint32_t code = (exp_fp8 << 3u) | (mant23 >> 20u);
    const uint32_t rem = mant23 & 0xFFFFFu;
    if (rem > 0x80000u || (rem == 0x80000u && (code & 1u) != 0u)) ++code;
    if (code > 0x7Eu) code = 0x7Eu;
    return static_cast<uint8_t>(sign | static_cast<uint8_t>(code));
}

/**
 * Quantizes `num_rows` contiguous BF16 Engram rows `[num_rows, D]` into per-row scaled FP8 E4M3FN
 * codes `[num_rows, D]` and BF16 per-row scales `[num_rows]`.
 */
inline void engram_quantize_bf16_rows_to_fp8(
    const uint16_t* src_bf16,
    size_t num_rows,
    int D,
    uint8_t* dst_fp8,
    uint16_t* dst_scale_bf16) noexcept {
    if (D <= 0 || num_rows == 0u) return;
    const size_t stride = static_cast<size_t>(D);
    for (size_t r = 0u; r < num_rows; ++r) {
        const uint16_t* row = src_bf16 + r * stride;
        uint8_t* out_row = dst_fp8 + r * stride;
        float amax = 0.0f;
        for (int d = 0; d < D; ++d) {
            const float v = bf16_bits_to_f32(row[d]);
            if (std::isfinite(v)) {
                const float av = std::fabs(v);
                if (av > amax) amax = av;
            }
        }
        if (amax == 0.0f) {
            dst_scale_bf16[r] = 0u;
            std::memset(out_row, 0, stride);
            continue;
        }
        const float scale = std::max(amax, 1e-12f) / 448.0f;
        dst_scale_bf16[r] = f32_to_bf16_bits(scale);
        for (int d = 0; d < D; ++d) {
            const float v = bf16_bits_to_f32(row[d]);
            out_row[d] = std::isfinite(v) ? f32_to_fp8_e4m3fn_fast(v / scale) : static_cast<uint8_t>(0u);
        }
    }
}

/** Dequantizes one per-row scaled FP8 E4M3FN Engram row `[D]` with BF16 scale to FP32. */
inline void engram_dequantize_fp8_row(
    const uint8_t* src_fp8,
    uint16_t scale_bf16,
    int D,
    float* dst_f32) noexcept {
    const float sc = bf16_bits_to_f32(scale_bf16);
    for (int d = 0; d < D; ++d) {
        dst_f32[d] = fp8_e4m3fn_to_f32(src_fp8[d]) * sc;
    }
}

/** Returns the byte size of `local_rows` Engram rows of width `D` in BF16 or per-row scaled FP8 E4M3FN. */
inline size_t engram_table_bytes(size_t local_rows, int D, bool fp8_scaled) noexcept {
    if (fp8_scaled) {
        return local_rows * static_cast<size_t>(D) * sizeof(uint8_t) + local_rows * sizeof(uint16_t);
    }
    return local_rows * static_cast<size_t>(D) * sizeof(uint16_t);
}

/** Converts an IEEE-754 FP16 bit pattern to FP32. */
inline float f16_bits_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16u;
    const uint32_t exp = (h >> 10u) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t u = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            u = sign;
        } else {
            uint32_t m = mant;
            int32_t e = -14;
            while ((m & 0x0400u) == 0u) {
                m <<= 1u;
                --e;
            }
            m &= 0x03FFu;
            u = sign | (static_cast<uint32_t>(e + 127) << 23u) | (m << 13u);
        }
    } else if (exp == 31u) {
        u = sign | 0x7F800000u | (mant << 13u);
    } else {
        u = sign | ((exp + 112u) << 23u) | (mant << 13u);
    }
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

/** Storage layout of an FP8 Engram scale tensor. */
enum class EngramScaleLayout {
    PerRow,
    Scalar,
};

/** Validated layout and byte geometry for an FP8 Engram scale tensor slice. */
struct EngramFp8ScaleDesc {
    EngramScaleLayout layout = EngramScaleLayout::PerRow;
    size_t elem_bytes = 0u;
    size_t byte_offset = 0u;
    size_t read_bytes = 0u;
};

/** Resolves the FP8 Engram scale tensor name, preferring `weight_scale_inv` and falling back to `weight_scale`. */
template <typename ResolveFn>
inline std::string engram_resolve_fp8_scale_name(ResolveFn&& resolve, const std::string& weight_prefix) {
    std::string name = resolve(weight_prefix + "_scale_inv");
    if (name.empty()) name = resolve(weight_prefix + "_scale");
    return name;
}

/** Validates an FP8 Engram scale tensor's dtype, shape, and byte size for rows `[vocab_start, vocab_end)`. */
inline EngramFp8ScaleDesc engram_fp8_scale_desc(
    const std::string& name,
    const std::string& dtype,
    const std::vector<int64_t>& shape,
    size_t nbytes,
    int64_t vocab_start,
    int64_t vocab_end) {
    if (vocab_start < 0 || vocab_end < vocab_start) {
        throw std::runtime_error("Hy4Flash invalid FP8 Engram row slice for scale tensor: " + name);
    }
    size_t elem_bytes = 0u;
    if (dtype == "BF16" || dtype == "F16") {
        elem_bytes = 2u;
    } else if (dtype == "F32") {
        elem_bytes = 4u;
    } else {
        throw std::runtime_error("Hy4Flash unsupported FP8 Engram scale dtype (" + name + "): " + dtype);
    }

    EngramFp8ScaleDesc desc;
    desc.elem_bytes = elem_bytes;
    const bool is_scalar =
        shape.empty() ||
        (shape.size() == 1u && shape[0] == 1) ||
        (shape.size() == 2u && shape[0] == 1 && shape[1] == 1);
    if (is_scalar) {
        if (nbytes != elem_bytes) {
            throw std::runtime_error("Hy4Flash unexpected FP8 Engram scalar scale byte size: " + name);
        }
        desc.layout = EngramScaleLayout::Scalar;
        desc.byte_offset = 0u;
        desc.read_bytes = elem_bytes;
        return desc;
    }

    const bool is_per_row =
        (shape.size() == 1u && shape[0] > 0) ||
        (shape.size() == 2u && shape[0] > 0 && shape[1] == 1);
    if (!is_per_row) {
        throw std::runtime_error("Hy4Flash unsupported FP8 Engram scale shape: " + name);
    }
    const uint64_t rows = static_cast<uint64_t>(shape[0]);
    if (static_cast<uint64_t>(vocab_end) > rows) {
        throw std::runtime_error("Hy4Flash FP8 Engram scale row count smaller than table slice: " + name);
    }
    if (rows > static_cast<uint64_t>(std::numeric_limits<size_t>::max()) / elem_bytes ||
        static_cast<size_t>(rows) * elem_bytes != nbytes) {
        throw std::runtime_error("Hy4Flash unexpected FP8 Engram scale byte size: " + name);
    }
    desc.layout = EngramScaleLayout::PerRow;
    desc.byte_offset = static_cast<size_t>(vocab_start) * elem_bytes;
    desc.read_bytes = static_cast<size_t>(vocab_end - vocab_start) * elem_bytes;
    return desc;
}

/** Converts raw FP8 Engram scale elements (`BF16`, `F32`, or `F16`) into `count` BF16 bit patterns. */
inline void engram_fp8_scales_to_bf16(
    const std::string& dtype,
    const void* src,
    size_t count,
    uint16_t* dst_bf16) {
    if (count == 0u) return;
    if (dtype == "BF16") {
        std::memcpy(dst_bf16, src, count * sizeof(uint16_t));
    } else if (dtype == "F32") {
        const auto* bytes = static_cast<const uint8_t*>(src);
        for (size_t i = 0u; i < count; ++i) {
            float v = 0.0f;
            std::memcpy(&v, bytes + i * sizeof(float), sizeof(float));
            dst_bf16[i] = f32_to_bf16_bits(v);
        }
    } else if (dtype == "F16") {
        const auto* bytes = static_cast<const uint8_t*>(src);
        for (size_t i = 0u; i < count; ++i) {
            uint16_t h = 0u;
            std::memcpy(&h, bytes + i * sizeof(uint16_t), sizeof(uint16_t));
            dst_bf16[i] = f32_to_bf16_bits(f16_bits_to_f32(h));
        }
    } else {
        throw std::runtime_error("Hy4Flash unsupported FP8 Engram scale dtype: " + dtype);
    }
}

/** Loads and converts an FP8 Engram scale slice for rows `[vocab_start, vocab_end)` into `dst_bf16`. */
template <typename ReadSliceFn>
inline void engram_load_fp8_scales(
    const std::string& name,
    const std::string& dtype,
    const std::vector<int64_t>& shape,
    size_t nbytes,
    int64_t vocab_start,
    int64_t vocab_end,
    uint16_t* dst_bf16,
    ReadSliceFn&& read_slice) {
    const EngramFp8ScaleDesc desc = engram_fp8_scale_desc(name, dtype, shape, nbytes, vocab_start, vocab_end);
    const size_t local_rows = static_cast<size_t>(vocab_end - vocab_start);
    if (local_rows == 0u) return;
    if (desc.layout == EngramScaleLayout::Scalar) {
        uint8_t raw[4]{};
        read_slice(0u, raw, desc.elem_bytes);
        uint16_t sc_bits = 0u;
        engram_fp8_scales_to_bf16(dtype, raw, 1u, &sc_bits);
        std::fill_n(dst_bf16, local_rows, sc_bits);
        return;
    }
    constexpr size_t kChunkBytes = 64ULL << 20;
    if (dtype == "BF16") {
        auto* dst_bytes = reinterpret_cast<uint8_t*>(dst_bf16);
        for (size_t done = 0u; done < desc.read_bytes; done += kChunkBytes) {
            const size_t cur = std::min(kChunkBytes, desc.read_bytes - done);
            read_slice(desc.byte_offset + done, dst_bytes + done, cur);
        }
        return;
    }
    const size_t chunk_rows = std::max<size_t>(1u, kChunkBytes / desc.elem_bytes);
    std::vector<uint8_t> buf(std::min(local_rows, chunk_rows) * desc.elem_bytes);
    for (size_t row_done = 0u; row_done < local_rows; row_done += chunk_rows) {
        const size_t cur_rows = std::min(chunk_rows, local_rows - row_done);
        const size_t cur_bytes = cur_rows * desc.elem_bytes;
        read_slice(desc.byte_offset + row_done * desc.elem_bytes, buf.data(), cur_bytes);
        engram_fp8_scales_to_bf16(dtype, buf.data(), cur_rows, dst_bf16 + row_done);
    }
}

/** Returns the Engram gate `sigmoid(sign(s) * sqrt(max(|s|, 1e-6)))`, where `sign(0) = 0` and NaN stays NaN. */
inline float engram_gate_value(float s) noexcept {
    const float root = std::sqrt(std::max(std::fabs(s), 1e-6f));
    const float signed_root = s > 0.0f ? root : (s < 0.0f ? -root : s);
    return 1.0f / (1.0f + std::exp(-signed_root));
}

/**
 * Adds the gated Engram signal to every residual stream:
 * `res[t, c] += (gate(dot(key, query) / sqrt(H)) + scales[c]) * pre_gamma * rmsnorm(value)`.
 *
 * `proj [T, hc + 1, H]` holds the bias-free key projections followed by the value projection.
 */
inline void engram_gate_add_ref(
    const float* proj, const float* proj_b, const float* key_norm, const float* query_norm,
    const float* pre_gamma, const float* scales, int T, int hc, int H, float eps, float* res) {
    const size_t h = static_cast<size_t>(H);
    const size_t streams = static_cast<size_t>(hc);
    std::vector<double> signal(h);
    const auto inv_rms = [&](double sum_sq) { return 1.0 / std::sqrt(sum_sq / static_cast<double>(H) + static_cast<double>(eps)); };
    for (size_t t = 0; t < static_cast<size_t>(T); ++t) {
        const float* row = proj + t * (streams + 1) * h;
        double v_sq = 0.0;
        for (size_t d = 0; d < h; ++d) {
            signal[d] = static_cast<double>(row[streams * h + d]) + static_cast<double>(proj_b[streams * h + d]);
            v_sq += signal[d] * signal[d];
        }
        const double v_inv = inv_rms(v_sq);
        for (size_t d = 0; d < h; ++d) signal[d] *= v_inv * static_cast<double>(pre_gamma[d]);
        for (size_t c = 0; c < streams; ++c) {
            float* r = res + (t * streams + c) * h;
            double k_sq = 0.0;
            double q_sq = 0.0;
            double dot = 0.0;
            for (size_t d = 0; d < h; ++d) {
                const double k = static_cast<double>(row[c * h + d]) + static_cast<double>(proj_b[c * h + d]);
                const double q = static_cast<double>(r[d]);
                k_sq += k * k;
                q_sq += q * q;
                dot += k * static_cast<double>(key_norm[c * h + d]) * q * static_cast<double>(query_norm[c * h + d]);
            }
            const double s = dot * inv_rms(k_sq) * inv_rms(q_sq) / std::sqrt(static_cast<double>(H));
            const double gate = static_cast<double>(engram_gate_value(static_cast<float>(s)));
            for (size_t d = 0; d < h; ++d) {
                r[d] = static_cast<float>(static_cast<double>(r[d]) + (gate + static_cast<double>(scales[c * h + d])) * signal[d]);
            }
        }
    }
}

}
}
