#pragma once

#include "json.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace ink {

// Dual-Drafter "Prefill Scout" (Speculative Prefill) — 100% opt-in (disabled by default).
// Pairs a fast prefill prompt compressor ("Scout") with DFlash2 decode drafting:
//   - "fast": built-in lexical BM25 + bigram + IDF information-density saliency scorer
//             (zero extra model downloads, <2 ms for 16K tokens).
//   - "<model_dir>": pluggable lightweight external scout model hook (0.5B-0.6B GGUF,
//             safetensors, or CoreML/ANE .mlpackage/.mlmodelc scorer via ChunkScorerFn).
//
// Invariants:
//   1. Disabled by default (mode.empty() -> no-op, bit-for-bit untouched).
//   2. Only activates when T > min_tokens (default 2048) and keep_ratio < 1.0.
//   3. Always preserves attention sinks [0 .. sink_tokens) (default 64) and
//      recent query window [T - tail_tokens .. T) (default 256).
//   4. Splits middle region into chunk_size-token chunks (default 32) and emits
//      all kept chunks in strictly ascending original document order.

struct PrefillScoutConfig {
    std::string mode;            // "" = disabled, "fast", or path to external scout model dir
    float keep_ratio = 0.40f;    // target fraction of prompt tokens to keep [0.10 .. 1.0]
    int min_tokens = 2048;       // only prune prompts strictly longer than min_tokens
    int chunk_size = 32;         // middle chunk granularity in tokens
    int sink_tokens = 64;        // attention sink prefix always preserved
    int tail_tokens = 256;       // recent query suffix always preserved
    bool log_stats = true;       // log compression summary to stderr
    bool mask_historical_tools = false;
    int mask_historical_tools_keep = 2;
};

inline constexpr const char* kMaskedToolResponsePlaceholder = "[tool output omitted]";

struct ToolMaskingConfig {
    bool enabled = false;
    int keep_latest = 2;
};

struct ToolMaskingStats {
    int total_tool_messages = 0;
    int masked_tool_messages = 0;
    size_t original_bytes = 0;
    size_t masked_bytes = 0;
    bool applied = false;
};

inline int clamp_tool_mask_keep(int k) {
    return std::clamp(k, 1, 4);
}

inline bool parse_tool_masking_config(const json::Value& req,
                                      const PrefillScoutConfig& defaults,
                                      ToolMaskingConfig& out,
                                      std::string& out_err,
                                      std::string& out_param) {
    out.enabled = defaults.mask_historical_tools;
    out.keep_latest = clamp_tool_mask_keep(defaults.mask_historical_tools_keep);
    out_err.clear();
    out_param.clear();
    if (!req.is_object()) return true;

    auto find_field = [&](const char* key) -> const json::Value* {
        if (req.contains(key) && req[key].type != json::Value::Null) {
            return &req[key];
        }
        if (req.contains("extra_body") && req["extra_body"].is_object()) {
            const auto& eb = req["extra_body"];
            if (eb.contains(key) && eb[key].type != json::Value::Null) {
                return &eb[key];
            }
        }
        return nullptr;
    };

    if (const json::Value* v = find_field("mask_historical_tools")) {
        if (!v->is_bool()) {
            out_err = "'mask_historical_tools' must be a boolean";
            out_param = "mask_historical_tools";
            return false;
        }
        out.enabled = v->as_bool(false);
    }

    if (const json::Value* v = find_field("mask_historical_tools_keep")) {
        if (!v->is_number()) {
            out_err = "'mask_historical_tools_keep' must be an integer";
            out_param = "mask_historical_tools_keep";
            return false;
        }
        const double d = v->as_double(0.0);
        if (!std::isfinite(d) || std::floor(d) != d) {
            out_err = "'mask_historical_tools_keep' must be an integer";
            out_param = "mask_historical_tools_keep";
            return false;
        }
        const int clamped = (d < 1.0) ? 1 : ((d > 4.0) ? 4 : static_cast<int>(d));
        out.keep_latest = clamped;
    }

    return true;
}

inline ToolMaskingStats mask_historical_tool_responses(json::Value& req,
                                                       const ToolMaskingConfig& cfg) {
    ToolMaskingStats stats;
    if (!cfg.enabled || !req.is_object() ||
        !req.contains("messages") || !req["messages"].is_array()) {
        return stats;
    }

    struct Target {
        size_t msg_idx = 0;
        int block_idx = -1;
    };
    auto& msgs = req["messages"].arr;
    std::vector<Target> targets;
    targets.reserve(msgs.size());

    for (size_t i = 0; i < msgs.size(); ++i) {
        const auto& m = msgs[i];
        if (!m.is_object() || !m.contains("role") || !m["role"].is_string()) continue;
        const std::string& role = m["role"].as_str();
        if (role == "tool") {
            targets.push_back(Target{i, -1});
        } else if (role == "user" && m.contains("content") && m["content"].is_array()) {
            const auto& blocks = m["content"].arr;
            for (size_t b = 0; b < blocks.size(); ++b) {
                const auto& blk = blocks[b];
                if (blk.is_object() && blk.contains("type") && blk["type"].is_string() &&
                    blk["type"].as_str() == "tool_result") {
                    targets.push_back(Target{i, static_cast<int>(b)});
                }
            }
        }
    }

    stats.total_tool_messages = static_cast<int>(targets.size());
    const int keep = clamp_tool_mask_keep(cfg.keep_latest);
    if (stats.total_tool_messages <= keep) {
        return stats;
    }

    const int mask_count = stats.total_tool_messages - keep;
    const std::string placeholder(kMaskedToolResponsePlaceholder);

    for (int t = 0; t < mask_count; ++t) {
        const Target& tgt = targets[static_cast<size_t>(t)];
        json::Value& holder = (tgt.block_idx < 0)
            ? msgs[tgt.msg_idx]
            : msgs[tgt.msg_idx]["content"].arr[static_cast<size_t>(tgt.block_idx)];

        size_t orig_len = 0;
        if (holder.contains("content") && !holder["content"].is_null()) {
            if (holder["content"].is_string()) {
                orig_len = holder["content"].as_str().size();
            } else {
                orig_len = json::dump(holder["content"]).size();
            }
        }
        stats.original_bytes += orig_len;
        stats.masked_bytes += placeholder.size();
        holder["content"] = json::Value{json::Value::String, false, 0, placeholder};
        ++stats.masked_tool_messages;
    }

    stats.applied = (stats.masked_tool_messages > 0);
    return stats;
}

struct PrefillScoutResult {
    std::vector<int32_t> pruned_tokens;
    std::vector<int32_t> kept_positions; // original 0-based token indices, strictly ascending
    int original_tokens = 0;
    int kept_tokens = 0;
    double compression_ratio = 1.0;
    double elapsed_ms = 0.0;
    bool applied = false;
};

class PrefillScout {
public:
    // External scorer callback: given full prompt tokens and chunking geometry, returns one
    // saliency score per middle chunk (size == num_middle_chunks). Higher score = more salient.
    using ChunkScorerFn = std::function<std::vector<float>(
        const std::vector<int32_t>& tokens, int chunk_size, int sink_tokens, int tail_tokens)>;

    PrefillScout() = default;
    explicit PrefillScout(const PrefillScoutConfig& cfg) { configure(cfg); }

    void configure(const PrefillScoutConfig& cfg) {
        cfg_ = cfg;
        cfg_.keep_ratio = std::clamp(cfg_.keep_ratio, 0.10f, 1.0f);
        cfg_.min_tokens = std::max(512, cfg_.min_tokens);
        cfg_.chunk_size = std::max(8, cfg_.chunk_size);
        cfg_.sink_tokens = std::max(0, cfg_.sink_tokens);
        cfg_.tail_tokens = std::max(0, cfg_.tail_tokens);
        cfg_.mask_historical_tools_keep = clamp_tool_mask_keep(cfg_.mask_historical_tools_keep);
        external_backend_desc_.clear();
        if (!cfg_.mode.empty() && cfg_.mode != "fast") {
            probe_external_model(cfg_.mode, external_backend_desc_);
        }
    }

    const PrefillScoutConfig& config() const { return cfg_; }
    bool enabled() const { return !cfg_.mode.empty() && cfg_.keep_ratio < 0.999f; }
    bool mask_historical_tools_enabled() const { return cfg_.mask_historical_tools; }
    int mask_historical_tools_keep() const { return cfg_.mask_historical_tools_keep; }
    const std::string& external_backend_desc() const { return external_backend_desc_; }

    void set_external_scorer(ChunkScorerFn fn) { external_scorer_ = std::move(fn); }

    static bool probe_external_model(const std::string& model_path, std::string& out_desc) {
        out_desc.clear();
        std::error_code ec;
        if (!std::filesystem::exists(model_path, ec)) {
            out_desc = "missing-path (fallback: fast)";
            return false;
        }
        if (std::filesystem::is_regular_file(model_path, ec)) {
            std::string ext = std::filesystem::path(model_path).extension().string();
            if (ext == ".gguf") {
                out_desc = "gguf:" + model_path;
                return true;
            }
            if (ext == ".safetensors") {
                out_desc = "safetensors:" + model_path;
                return true;
            }
        }
        if (std::filesystem::is_directory(model_path, ec)) {
            bool has_coreml = false, has_gguf = false, has_st = false;
            for (const auto& entry : std::filesystem::directory_iterator(model_path, ec)) {
                std::string ext = entry.path().extension().string();
                if (ext == ".mlpackage" || ext == ".mlmodelc") has_coreml = true;
                else if (ext == ".gguf") has_gguf = true;
                else if (ext == ".safetensors") has_st = true;
            }
            if (has_coreml) { out_desc = "coreml-ane:" + model_path; return true; }
            if (has_gguf)   { out_desc = "gguf-dir:" + model_path; return true; }
            if (has_st)     { out_desc = "safetensors-dir:" + model_path; return true; }
        }
        out_desc = "unrecognized (fallback: fast)";
        return false;
    }

    PrefillScoutResult prune(const std::vector<int32_t>& tokens) const {
        PrefillScoutResult res;
        const int T = static_cast<int>(tokens.size());
        res.original_tokens = T;
        res.kept_tokens = T;
        res.compression_ratio = 1.0;
        res.applied = false;

        if (!enabled() || T <= cfg_.min_tokens) {
            return res;
        }

        const int sink = std::min(cfg_.sink_tokens, T);
        const int tail = std::min(cfg_.tail_tokens, std::max(0, T - sink));
        const int mid_start = sink;
        const int mid_end = T - tail;
        const int mid_len = mid_end - mid_start;
        if (mid_len <= cfg_.chunk_size) {
            return res;
        }

        const int target_total = std::max(sink + tail, static_cast<int>(std::ceil((double)T * (double)cfg_.keep_ratio)));
        if (target_total >= T) {
            return res;
        }

        auto t0 = std::chrono::steady_clock::now();

        const int cs = cfg_.chunk_size;
        const int num_chunks = (mid_len + cs - 1) / cs;

        std::vector<float> scores;
        if (external_scorer_ && cfg_.mode != "fast") {
            scores = external_scorer_(tokens, cs, sink, tail);
        }
        if (static_cast<int>(scores.size()) != num_chunks) {
            scores = score_chunks_fast(tokens, mid_start, mid_end, cs, num_chunks);
        }

        // Select top salient chunks up to target middle budget, then restore original document order
        const int target_mid = std::max(0, target_total - (sink + tail));
        std::vector<int> order(static_cast<size_t>(num_chunks));
        for (int i = 0; i < num_chunks; ++i) order[static_cast<size_t>(i)] = i;
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
            if (scores[static_cast<size_t>(a)] != scores[static_cast<size_t>(b)]) {
                return scores[static_cast<size_t>(a)] > scores[static_cast<size_t>(b)];
            }
            return a < b;
        });

        std::vector<uint8_t> keep_chunk(static_cast<size_t>(num_chunks), 0u);
        int kept_mid = 0;
        for (int idx : order) {
            if (kept_mid >= target_mid) break;
            int c0 = mid_start + idx * cs;
            int c1 = std::min(mid_end, c0 + cs);
            keep_chunk[static_cast<size_t>(idx)] = 1u;
            kept_mid += (c1 - c0);
        }

        const int out_len = sink + kept_mid + tail;
        if (out_len >= T) {
            return res;
        }

        res.pruned_tokens.reserve(static_cast<size_t>(out_len));
        res.kept_positions.reserve(static_cast<size_t>(out_len));

        // 1. Attention sinks [0 .. sink)
        for (int i = 0; i < sink; ++i) {
            res.pruned_tokens.push_back(tokens[static_cast<size_t>(i)]);
            res.kept_positions.push_back(i);
        }
        // 2. Selected middle chunks in strictly ascending original document order
        for (int c = 0; c < num_chunks; ++c) {
            if (!keep_chunk[static_cast<size_t>(c)]) continue;
            int c0 = mid_start + c * cs;
            int c1 = std::min(mid_end, c0 + cs);
            for (int i = c0; i < c1; ++i) {
                res.pruned_tokens.push_back(tokens[static_cast<size_t>(i)]);
                res.kept_positions.push_back(i);
            }
        }
        // 3. Recent query window [mid_end .. T)
        for (int i = mid_end; i < T; ++i) {
            res.pruned_tokens.push_back(tokens[static_cast<size_t>(i)]);
            res.kept_positions.push_back(i);
        }

        auto t1 = std::chrono::steady_clock::now();
        res.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        res.kept_tokens = static_cast<int>(res.pruned_tokens.size());
        res.compression_ratio = (res.kept_tokens > 0) ? ((double)T / (double)res.kept_tokens) : 1.0;
        res.applied = true;

        if (cfg_.log_stats) {
            fprintf(stderr, "[warpgrid-scout] %d -> %d tok (%.2fx) in %.2f ms (mode=%s, keep=%.2f)\n",
                    res.original_tokens, res.kept_tokens, res.compression_ratio, res.elapsed_ms,
                    cfg_.mode.c_str(), cfg_.keep_ratio);
        }
        return res;
    }

private:
    static uint64_t pack_bigram(int32_t a, int32_t b) {
        return (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32) |
               static_cast<uint64_t>(static_cast<uint32_t>(b));
    }

    // Built-in zero-download saliency scorer:
    //   BM25-style IDF-weighted query overlap + query bigram bonus + chunk information density + mild edge prior
    static std::vector<float> score_chunks_fast(const std::vector<int32_t>& tokens,
                                                int mid_start, int mid_end,
                                                int cs, int num_chunks) {
        const int T = static_cast<int>(tokens.size());

        // 1. Document frequency across middle chunks
        std::unordered_map<int32_t, int> df;
        df.reserve(static_cast<size_t>(std::min(mid_end - mid_start, 8192)));
        std::unordered_set<int32_t> chunk_seen;
        chunk_seen.reserve(static_cast<size_t>(cs * 2));
        for (int c = 0; c < num_chunks; ++c) {
            chunk_seen.clear();
            int c0 = mid_start + c * cs;
            int c1 = std::min(mid_end, c0 + cs);
            for (int i = c0; i < c1; ++i) {
                int32_t tok = tokens[static_cast<size_t>(i)];
                if (chunk_seen.insert(tok).second) {
                    df[tok] += 1;
                }
            }
        }

        auto idf_of = [&](int32_t tok) -> float {
            auto it = df.find(tok);
            int d = (it != df.end()) ? it->second : 0;
            return std::log(((float)num_chunks + 1.0f) / ((float)d + 0.5f)) + 1.0f;
        };

        // 2. Query profile from recent window [mid_end .. T), weighting final 64 tokens 2x
        std::unordered_map<int32_t, float> q_weights;
        std::unordered_set<uint64_t> q_bigrams;
        const int hot_q_start = std::max(mid_end, T - 64);
        for (int i = mid_end; i < T; ++i) {
            int32_t tok = tokens[static_cast<size_t>(i)];
            float w = (i >= hot_q_start) ? 2.0f : 1.0f;
            q_weights[tok] = std::max(q_weights[tok], w);
            if (i + 1 < T) {
                q_bigrams.insert(pack_bigram(tok, tokens[static_cast<size_t>(i + 1)]));
            }
        }

        // 3. Score each middle chunk
        std::vector<float> scores(static_cast<size_t>(num_chunks), 0.0f);
        std::unordered_map<int32_t, int> tf;
        tf.reserve(static_cast<size_t>(cs * 2));
        for (int c = 0; c < num_chunks; ++c) {
            tf.clear();
            int c0 = mid_start + c * cs;
            int c1 = std::min(mid_end, c0 + cs);
            int clen = std::max(1, c1 - c0);

            int bigram_hits = 0;
            for (int i = c0; i < c1; ++i) {
                int32_t tok = tokens[static_cast<size_t>(i)];
                tf[tok] += 1;
                if (i + 1 < c1 && q_bigrams.count(pack_bigram(tok, tokens[static_cast<size_t>(i + 1)]))) {
                    bigram_hits += 1;
                }
            }

            float bm25 = 0.0f;
            float density = 0.0f;
            for (const auto& kv : tf) {
                float idf = idf_of(kv.first);
                density += idf;
                auto qit = q_weights.find(kv.first);
                if (qit != q_weights.end()) {
                    float f = static_cast<float>(kv.second);
                    float tf_sat = (f * 2.2f) / (f + 1.2f);
                    bm25 += qit->second * idf * tf_sat;
                }
            }

            float norm_len = static_cast<float>(clen);
            float avg_density = density / norm_len;
            float bigram_bonus = 2.5f * static_cast<float>(bigram_hits);
            // Mild U-shaped positional prior (start/end of document carry slightly higher saliency)
            float rel = (num_chunks > 1) ? ((float)c / (float)(num_chunks - 1)) : 0.5f;
            float edge_prior = 0.15f * std::abs(rel - 0.5f);

            scores[static_cast<size_t>(c)] = bm25 + bigram_bonus + 0.35f * avg_density + edge_prior;
        }
        return scores;
    }

    PrefillScoutConfig cfg_;
    std::string external_backend_desc_;
    ChunkScorerFn external_scorer_;
};

struct PrefillModeSettings {
    int prefill_topk = 0;
    int prefill_exact_tail = 64;
    PrefillScoutConfig scout;
};

// Parse top-level --prefill-mode exact|fast|turbo (case-sensitive).
// Returns false on unrecognized mode.
inline bool resolve_prefill_mode(const std::string& mode, PrefillModeSettings& out) {
    out = PrefillModeSettings{};
    if (mode.empty() || mode == "exact") {
        out.prefill_topk = 0;
        out.prefill_exact_tail = 64;
        out.scout.mode.clear();
        return true;
    }
    if (mode == "fast") {
        out.prefill_topk = 4;
        out.prefill_exact_tail = 64;
        out.scout.mode.clear();
        return true;
    }
    if (mode == "turbo") {
        out.prefill_topk = 4;
        out.prefill_exact_tail = 64;
        out.scout.mode = "fast";
        out.scout.keep_ratio = 0.40f;
        out.scout.min_tokens = 2048;
        return true;
    }
    return false;
}

} // namespace ink
