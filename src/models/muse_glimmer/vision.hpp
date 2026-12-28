#pragma once
#include "json.hpp"
#include "model_config_loader.hpp"
#include "vision_preprocess.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ink {
namespace muse_glimmer_vision {

/** Vision encoder, adapter, projector, and image processor configuration for Muse-Glimmer. */
struct VisionConfig {
    int hidden_size = 1536;
    int intermediate_size = 8960;
    int num_hidden_layers = 50;
    int num_attention_heads = 16;
    float layer_norm_eps = 1e-5f;
    int patch_size = 14;
    int patch_temporal = 2;
    int merge_size = 2;
    int pos_emb_height = 32;
    int pos_emb_width = 32;
    int max_position_embeddings = 1024;
    float rope_theta = 10000.0f;
    bool use_ij_pos_encoding = true;

    int out_hidden_size = 6144;
    int projector_hidden_size = 4096;
    int text_hidden_size = 6656;
    float text_rms_norm_eps = 1e-5f;

    int32_t image_token_id = 200092;
    int32_t image_start_token_id = 200080;
    int32_t image_end_token_id = 200081;
    int32_t video_token_id = 200091;

    int max_image_tokens = 4096;
    std::array<float, 3> image_mean{0.5f, 0.5f, 0.5f};
    std::array<float, 3> image_std{0.5f, 0.5f, 0.5f};
    float rescale_factor = 1.0f / 255.0f;

    int max_request_tokens = 65536;
    int64_t max_request_patch_bytes = 1LL << 30;

    std::vector<bool> is_full_attention;

    int head_dim() const noexcept { return hidden_size / std::max(1, num_attention_heads); }
    int patch_dim() const noexcept { return patch_temporal * 3 * patch_size * patch_size; }
    int merged_hidden() const noexcept { return hidden_size * merge_size * merge_size; }
    int cell_size() const noexcept { return patch_size * merge_size; }
    int window_patches() const noexcept { return pos_emb_height; }

    bool is_full(int layer_idx) const noexcept {
        if (layer_idx >= 0 && layer_idx < (int)is_full_attention.size()) {
            return is_full_attention[(size_t)layer_idx];
        }
        return ((layer_idx % 4) == 3) || (layer_idx == num_hidden_layers - 1);
    }
};

/** Returns true when vision weights should be loaded for this checkpoint and configuration. */
inline constexpr bool should_load_vision(
    bool disable_vision, bool is_pp_head_or_single, bool has_patch_weight) noexcept {
    return !disable_vision && is_pp_head_or_single && has_patch_weight;
}

/** Parses VisionConfig from config.json and optional processor_config.json. */
inline VisionConfig parse_config(const json::Value& root, const json::Value* proc_root = nullptr) {
    VisionConfig c;
    c.image_token_id = cfg::get_int(root, "image_token_id", c.image_token_id);
    c.video_token_id = cfg::get_int(root, "video_token_id", c.video_token_id);
    c.out_hidden_size = cfg::get_int(root, "out_hidden_size", c.out_hidden_size);
    c.projector_hidden_size = cfg::get_int(root, "projector_hidden_size", c.projector_hidden_size);

    const auto& tc = cfg::unwrap_text_config(root);
    c.text_hidden_size = cfg::get_int(tc, "hidden_size", c.text_hidden_size);
    c.text_rms_norm_eps = cfg::get_float(tc, "rms_norm_eps", c.text_rms_norm_eps);

    if (root.contains("vision_config") && root["vision_config"].is_object()) {
        const auto& vc = root["vision_config"];
        c.hidden_size = cfg::get_int(vc, "hidden_size", c.hidden_size);
        c.intermediate_size = cfg::get_int(vc, "intermediate_size", c.intermediate_size);
        c.num_hidden_layers = cfg::get_int(vc, "num_hidden_layers", c.num_hidden_layers);
        c.num_attention_heads = cfg::get_int(vc, "num_attention_heads", c.num_attention_heads);
        c.layer_norm_eps = cfg::get_float(vc, "layer_norm_eps", c.layer_norm_eps);
        c.patch_size = cfg::get_int(vc, "patch_size", c.patch_size);
        c.patch_temporal = cfg::get_int(vc, "patch_temporal", c.patch_temporal);
        c.merge_size = cfg::get_int(vc, "merge_size", c.merge_size);
        c.pos_emb_height = cfg::get_int(vc, "pos_emb_height", c.pos_emb_height);
        c.pos_emb_width = cfg::get_int(vc, "pos_emb_width", c.pos_emb_width);
        c.max_position_embeddings = cfg::get_int(vc, "max_position_embeddings", c.max_position_embeddings);
        c.use_ij_pos_encoding = cfg::get_bool(vc, "use_ij_pos_encoding", c.use_ij_pos_encoding);
        cfg::read_rope_params(vc, c.rope_theta);
        c.is_full_attention = cfg::parse_layer_type_mask(
            vc, "layer_types", c.num_hidden_layers, "full_attention",
            [&](int i) { return ((i % 4) == 3) || (i == c.num_hidden_layers - 1); });
    } else {
        c.is_full_attention.assign((size_t)c.num_hidden_layers, false);
        for (int i = 0; i < c.num_hidden_layers; ++i) {
            c.is_full_attention[(size_t)i] = ((i % 4) == 3) || (i == c.num_hidden_layers - 1);
        }
    }

    if (c.out_hidden_size <= 0) c.out_hidden_size = c.merged_hidden();

    if (proc_root && proc_root->is_object()) {
        const json::Value* ip = proc_root;
        if (proc_root->contains("image_processor") && (*proc_root)["image_processor"].is_object()) {
            ip = &(*proc_root)["image_processor"];
        }
        c.max_image_tokens = cfg::get_int(*ip, "max_image_tokens", c.max_image_tokens);
        c.patch_size = cfg::get_int(*ip, "patch_size", c.patch_size);
        c.patch_temporal = cfg::get_int(*ip, "temporal_patch_size", c.patch_temporal);
        c.merge_size = cfg::get_int(*ip, "merge_size", c.merge_size);
        c.rescale_factor = cfg::get_float(*ip, "rescale_factor", c.rescale_factor);
        if (ip->contains("image_mean") && (*ip)["image_mean"].is_array() && (*ip)["image_mean"].arr.size() >= 3u) {
            for (size_t k = 0; k < 3u; ++k) c.image_mean[k] = (float)(*ip)["image_mean"].arr[k].as_double(0.5);
        }
        if (ip->contains("image_std") && (*ip)["image_std"].is_array() && (*ip)["image_std"].arr.size() >= 3u) {
            for (size_t k = 0; k < 3u; ++k) c.image_std[k] = (float)(*ip)["image_std"].arr[k].as_double(0.5);
        }
    }
    return c;
}

/** Loads VisionConfig from a model directory's config.json and optional processor_config.json. */
inline VisionConfig load_config(const std::string& model_dir) {
    const auto root = cfg::load_json_file(model_dir + "/config.json", "Cannot open MuseGlimmer config.json: ");
    std::ifstream pf(model_dir + "/processor_config.json");
    if (pf.good()) {
        std::ostringstream ss;
        ss << pf.rdbuf();
        const auto proc = json::parse(ss.str());
        return parse_config(root, &proc);
    }
    return parse_config(root, nullptr);
}

/** Picks the integer cell grid closest to the input aspect ratio under max_tokens. */
inline std::pair<int, int> smart_resize(int height, int width, int cell, int max_tokens) {
    if (height <= 0 || width <= 0 || cell <= 0 || max_tokens <= 0) {
        return {std::max(1, cell), std::max(1, cell)};
    }
    double ideal_h = static_cast<double>(height) / static_cast<double>(cell);
    double ideal_w = static_cast<double>(width) / static_cast<double>(cell);
    const double ratio = (ideal_h > 0.0) ? (ideal_w / ideal_h) : 1.0;
    if (ideal_h * ideal_w > static_cast<double>(max_tokens)) {
        ideal_h = std::sqrt(static_cast<double>(max_tokens) / ratio);
        ideal_w = ideal_h * ratio;
    }
    const int fh = static_cast<int>(std::floor(ideal_h));
    const int ch = static_cast<int>(std::ceil(ideal_h));
    const int fw = static_cast<int>(std::floor(ideal_w));
    const int cw = static_cast<int>(std::ceil(ideal_w));

    const double target_ar = static_cast<double>(height) / static_cast<double>(width);
    bool found = false;
    int best_h = 1;
    int best_w = 1;
    double best_diff = 1e30;
    const int hs[2] = {fh, ch};
    const int ws[2] = {fw, cw};
    for (int ph : hs) {
        for (int pw : ws) {
            if (ph >= 1 && pw >= 1 && static_cast<int64_t>(ph) * static_cast<int64_t>(pw) <= max_tokens) {
                const double diff = std::fabs(static_cast<double>(ph) / static_cast<double>(pw) - target_ar);
                if (!found || diff < best_diff) {
                    found = true;
                    best_diff = diff;
                    best_h = ph;
                    best_w = pw;
                }
            }
        }
    }
    if (!found) {
        best_h = std::max(1, static_cast<int>(std::llround(ideal_h)));
        best_w = std::max(1, static_cast<int>(std::llround(ideal_w)));
        if (static_cast<int64_t>(best_h) * static_cast<int64_t>(best_w) > max_tokens) {
            if (best_h >= best_w) {
                best_h = std::clamp(best_h, 1, max_tokens);
                best_w = std::clamp(best_w, 1, std::max(1, max_tokens / best_h));
            } else {
                best_w = std::clamp(best_w, 1, max_tokens);
                best_h = std::clamp(best_h, 1, std::max(1, max_tokens / best_w));
            }
        }
    }
    return {best_h * cell, best_w * cell};
}

inline double lanczos3_weight(double x) noexcept {
    x = std::fabs(x);
    if (x < 1e-12) return 1.0;
    if (x >= 3.0) return 0.0;
    constexpr double kPi = 3.14159265358979323846;
    const double px = kPi * x;
    const double px3 = px / 3.0;
    return (std::sin(px) / px) * (std::sin(px3) / px3);
}

/** Resizes interleaved RGB uint8 image using antialiased Lanczos-3 resampling. */
inline void resize_lanczos3(
    const uint8_t* rgb, int in_w, int in_h, int out_w, int out_h, std::vector<float>& out_rgb) {
    out_rgb.assign(static_cast<size_t>(out_w) * static_cast<size_t>(out_h) * 3u, 0.0f);
    if (in_w == out_w && in_h == out_h) {
        for (size_t i = 0; i < out_rgb.size(); ++i) out_rgb[i] = static_cast<float>(rgb[i]);
        return;
    }

    struct AxisTap {
        int start = 0;
        std::vector<double> w;
    };
    auto build_taps = [](int in_n, int out_n) {
        std::vector<AxisTap> taps(static_cast<size_t>(out_n));
        const double scale = static_cast<double>(in_n) / static_cast<double>(out_n);
        const double filter = std::max(1.0, scale);
        const double support = 3.0 * filter;
        for (int o = 0; o < out_n; ++o) {
            const double center = (static_cast<double>(o) + 0.5) * scale;
            const int x0 = std::max(0, static_cast<int>(std::floor(center - support)));
            const int x1 = std::min(in_n, static_cast<int>(std::ceil(center + support)));
            taps[(size_t)o].start = x0;
            auto& ws = taps[(size_t)o].w;
            ws.reserve(static_cast<size_t>(std::max(1, x1 - x0)));
            double sum = 0.0;
            for (int x = x0; x < x1; ++x) {
                const double wt = lanczos3_weight(((static_cast<double>(x) + 0.5) - center) / filter);
                ws.push_back(wt);
                sum += wt;
            }
            if (sum != 0.0) {
                for (double& wt : ws) wt /= sum;
            } else if (!ws.empty()) {
                ws[0] = 1.0;
            }
        }
        return taps;
    };

    const auto x_taps = build_taps(in_w, out_w);
    const auto y_taps = build_taps(in_h, out_h);

    std::vector<float> tmp(static_cast<size_t>(in_h) * static_cast<size_t>(out_w) * 3u, 0.0f);
    for (int y = 0; y < in_h; ++y) {
        const uint8_t* src_row = rgb + static_cast<size_t>(y) * static_cast<size_t>(in_w) * 3u;
        float* dst_row = tmp.data() + static_cast<size_t>(y) * static_cast<size_t>(out_w) * 3u;
        for (int ox = 0; ox < out_w; ++ox) {
            const auto& t = x_taps[(size_t)ox];
            double r = 0.0, g = 0.0, b = 0.0;
            for (size_t k = 0; k < t.w.size(); ++k) {
                const size_t sx = static_cast<size_t>(t.start + static_cast<int>(k)) * 3u;
                const double wt = t.w[k];
                r += wt * static_cast<double>(src_row[sx + 0u]);
                g += wt * static_cast<double>(src_row[sx + 1u]);
                b += wt * static_cast<double>(src_row[sx + 2u]);
            }
            dst_row[(size_t)ox * 3u + 0u] = static_cast<float>(r);
            dst_row[(size_t)ox * 3u + 1u] = static_cast<float>(g);
            dst_row[(size_t)ox * 3u + 2u] = static_cast<float>(b);
        }
    }

    for (int oy = 0; oy < out_h; ++oy) {
        const auto& t = y_taps[(size_t)oy];
        float* dst_row = out_rgb.data() + static_cast<size_t>(oy) * static_cast<size_t>(out_w) * 3u;
        for (int ox = 0; ox < out_w; ++ox) {
            double r = 0.0, g = 0.0, b = 0.0;
            for (size_t k = 0; k < t.w.size(); ++k) {
                const int sy = t.start + static_cast<int>(k);
                const float* s = tmp.data() + (static_cast<size_t>(sy) * static_cast<size_t>(out_w) + static_cast<size_t>(ox)) * 3u;
                const double wt = t.w[k];
                r += wt * static_cast<double>(s[0]);
                g += wt * static_cast<double>(s[1]);
                b += wt * static_cast<double>(s[2]);
            }
            dst_row[(size_t)ox * 3u + 0u] = static_cast<float>(std::clamp(r, 0.0, 255.0));
            dst_row[(size_t)ox * 3u + 1u] = static_cast<float>(std::clamp(g, 0.0, 255.0));
            dst_row[(size_t)ox * 3u + 2u] = static_cast<float>(std::clamp(b, 0.0, 255.0));
        }
    }
}

/** Resizes, normalizes, and patchifies an RGB uint8 image into (temporal, channel, pH, pW) layout. */
inline bool preprocess_rgb(
    const uint8_t* rgb, int width, int height, const VisionConfig& cfg, PreprocessedImage& out) {
    if (!rgb || width <= 0 || height <= 0 || width > 65536 || height > 65536) return false;
    if (static_cast<int64_t>(width) * static_cast<int64_t>(height) > 256LL * 1024LL * 1024LL) return false;
    const auto [resized_h, resized_w] = smart_resize(height, width, cfg.cell_size(), cfg.max_image_tokens);
    const int vit_h = resized_h / cfg.patch_size;
    const int vit_w = resized_w / cfg.patch_size;
    const int grid_h = vit_h / cfg.merge_size;
    const int grid_w = vit_w / cfg.merge_size;
    if (vit_h <= 0 || vit_w <= 0 || grid_h <= 0 || grid_w <= 0) return false;

    std::vector<float> resized;
    resize_lanczos3(rgb, width, height, resized_w, resized_h, resized);

    const int P = cfg.patch_size;
    const int T = cfg.patch_temporal;
    const int frame_elems = 3 * P * P;
    const int patch_elems = T * frame_elems;
    const size_t n_patches = static_cast<size_t>(vit_h) * static_cast<size_t>(vit_w);

    out.vit_grid_h = vit_h;
    out.vit_grid_w = vit_w;
    out.grid_h = grid_h;
    out.grid_w = grid_w;
    out.total_tokens = grid_h * grid_w;
    out.patches_f32.assign(n_patches * static_cast<size_t>(patch_elems), 0.0f);

    for (int gh = 0; gh < vit_h; ++gh) {
        for (int gw = 0; gw < vit_w; ++gw) {
            float* dst = out.patches_f32.data() +
                         (static_cast<size_t>(gh) * static_cast<size_t>(vit_w) + static_cast<size_t>(gw)) *
                         static_cast<size_t>(patch_elems);
            for (int c = 0; c < 3; ++c) {
                const float inv_std = 1.0f / cfg.image_std[(size_t)c];
                const float mean = cfg.image_mean[(size_t)c];
                for (int py = 0; py < P; ++py) {
                    const int sy = gh * P + py;
                    for (int px = 0; px < P; ++px) {
                        const int sx = gw * P + px;
                        const float v = resized[(static_cast<size_t>(sy) * static_cast<size_t>(resized_w) + static_cast<size_t>(sx)) * 3u + static_cast<size_t>(c)];
                        const float norm = (v * cfg.rescale_factor - mean) * inv_std;
                        dst[(c * P + py) * P + px] = norm;
                    }
                }
            }
            for (int t = 1; t < T; ++t) {
                std::memcpy(dst + static_cast<size_t>(t) * static_cast<size_t>(frame_elems),
                            dst, static_cast<size_t>(frame_elems) * sizeof(float));
            }
        }
    }
    return true;
}

/** Decodes encoded image bytes (PNG/JPEG/etc.) and preprocesses them for Muse-Glimmer vision. */
inline bool preprocess_image_bytes(
    const std::vector<uint8_t>& bytes, const VisionConfig& cfg, PreprocessedImage& out) {
    int w = 0, h = 0, comp = 0;
    uint8_t* rgb = stbi_load_from_memory(bytes.data(), static_cast<int>(bytes.size()), &w, &h, &comp, 3);
    if (!rgb || w <= 0 || h <= 0) {
        if (rgb) stbi_image_free(rgb);
        return false;
    }
    const bool ok = preprocess_rgb(rgb, w, h, cfg, out);
    stbi_image_free(rgb);
    if (!ok) return false;
    out.content_hash = hash_image_content(out.vit_grid_h, out.vit_grid_w, bytes);
    return true;
}

/** Extracts and preprocesses all images from an OpenAI chat request for Muse-Glimmer. */
inline bool preprocess_request(
    const json::Value& req, const VisionConfig& cfg, std::vector<PreprocessedImage>& images) {
    images.clear();
    if (!req.contains("messages") || !req["messages"].is_array()) return true;
    int total_tokens = 0;
    int64_t total_patch_bytes = 0;
    for (const auto& m : req["messages"].arr) {
        if (!m.is_object() || !m.contains("content") || !m["content"].is_array()) continue;
        for (const auto& part : m["content"].arr) {
            if (!part.is_object() || !part.contains("type") || !part["type"].is_string()) continue;
            const std::string& ty = part["type"].as_str();
            if (ty != "image_url" && ty != "image" && ty != "input_image") continue;
            std::string url;
            if (part.contains("image_url")) {
                if (part["image_url"].is_string()) url = part["image_url"].as_str();
                else if (part["image_url"].is_object() && part["image_url"].contains("url") &&
                         part["image_url"]["url"].is_string()) {
                    url = part["image_url"]["url"].as_str();
                }
            } else if (part.contains("url") && part["url"].is_string()) {
                url = part["url"].as_str();
            } else if (part.contains("image") && part["image"].is_string()) {
                url = part["image"].as_str();
            }
            if (url.empty()) return false;
            std::vector<uint8_t> raw;
            if (!parse_data_url(url, raw)) return false;
            PreprocessedImage img;
            if (!preprocess_image_bytes(raw, cfg, img)) return false;
            total_tokens += img.num_tokens();
            total_patch_bytes += static_cast<int64_t>(img.patches_f32.size() * sizeof(float));
            if (total_tokens > cfg.max_request_tokens || total_patch_bytes > cfg.max_request_patch_bytes) {
                return false;
            }
            images.push_back(std::move(img));
        }
    }
    return true;
}

/** 4-tap bilinear interpolation indices and weights into a square position_embedding_table. */
struct PosInterp {
    std::vector<int32_t> indices;
    std::vector<float> weights;
};

/** Computes bilinear position-embedding interpolation matching grid_thw[:, [0, 2, 1]], align_corners=false, padding="zeros". */
inline PosInterp build_pos_interp(int vit_grid_h, int vit_grid_w, int side) {
    PosInterp out;
    const int N = vit_grid_h * vit_grid_w;
    out.indices.resize(static_cast<size_t>(N) * 4u);
    out.weights.resize(static_cast<size_t>(N) * 4u);

    auto axis_taps = [side](int index, int size, int out_taps[2], float out_w[2]) {
        const float src = (static_cast<float>(index) + 0.5f) * static_cast<float>(side) / static_cast<float>(size) - 0.5f;
        const int fl = static_cast<int>(std::floor(src));
        for (int k = 0; k < 2; ++k) {
            const int raw = fl + k;
            const float dist = std::fabs(src - static_cast<float>(raw));
            float w = std::max(0.0f, 1.0f - dist);
            if (raw < 0 || raw >= side) w = 0.0f;
            out_taps[k] = std::clamp(raw, 0, side - 1);
            out_w[k] = w;
        }
    };

    const int swapped_h = vit_grid_w;
    const int swapped_w = vit_grid_h;
    for (int p = 0; p < N; ++p) {
        const int row = p / swapped_w;
        const int col = p % swapped_w;
        int ht[2], wt[2];
        float hw[2], ww[2];
        axis_taps(row, swapped_h, ht, hw);
        axis_taps(col, swapped_w, wt, ww);
        int tap = 0;
        for (int i = 0; i < 2; ++i) {
            for (int j = 0; j < 2; ++j) {
                out.indices[static_cast<size_t>(p) * 4u + static_cast<size_t>(tap)] = ht[i] * side + wt[j];
                out.weights[static_cast<size_t>(p) * 4u + static_cast<size_t>(tap)] = hw[i] * ww[j];
                ++tap;
            }
        }
    }
    return out;
}

/** Window permutation, inverse permutation, and cumulative window lengths. */
struct WindowPlan {
    std::vector<int32_t> window_index;
    std::vector<int32_t> reverse_index;
    std::vector<int32_t> cu_window_seqlens;
};

/** Partitions a (vit_grid_h, vit_grid_w) patch grid into non-overlapping window_patches x window_patches windows. */
inline WindowPlan build_window_index(int vit_grid_h, int vit_grid_w, int window_patches) {
    WindowPlan plan;
    const int N = vit_grid_h * vit_grid_w;
    plan.window_index.reserve(static_cast<size_t>(N));
    plan.cu_window_seqlens.push_back(0);
    const int num_wh = (vit_grid_h + window_patches - 1) / window_patches;
    const int num_ww = (vit_grid_w + window_patches - 1) / window_patches;
    for (int wh = 0; wh < num_wh; ++wh) {
        const int h0 = wh * window_patches;
        const int h1 = std::min(vit_grid_h, h0 + window_patches);
        for (int ww = 0; ww < num_ww; ++ww) {
            const int w0 = ww * window_patches;
            const int w1 = std::min(vit_grid_w, w0 + window_patches);
            int cnt = 0;
            for (int h = h0; h < h1; ++h) {
                for (int w = w0; w < w1; ++w) {
                    plan.window_index.push_back(h * vit_grid_w + w);
                    ++cnt;
                }
            }
            if (cnt > 0) {
                plan.cu_window_seqlens.push_back(plan.cu_window_seqlens.back() + cnt);
            }
        }
    }
    plan.reverse_index.assign(static_cast<size_t>(N), 0);
    for (int i = 0; i < N; ++i) {
        plan.reverse_index[static_cast<size_t>(plan.window_index[static_cast<size_t>(i)])] = i;
    }
    return plan;
}

/** Precomputed half-dim 2D axial RoPE cos/sin tables in windowed token order. */
struct RopeTables {
    std::vector<float> cos_half;
    std::vector<float> sin_half;
};

/** Computes 2D axial RoPE cos/sin tables matching position_ids.flip(-1) + 1 in windowed token order. */
inline RopeTables build_rope_cos_sin(
    int vit_grid_h, int vit_grid_w, const std::vector<int32_t>& window_index,
    int head_dim, float rope_theta) {
    RopeTables out;
    const int N = static_cast<int>(window_index.size());
    const int half = head_dim / 2;
    const int n_freq = half / 2;
    std::vector<double> inv_freq(static_cast<size_t>(n_freq));
    for (int k = 0; k < n_freq; ++k) {
        inv_freq[(size_t)k] = 1.0 / std::pow(static_cast<double>(rope_theta), (2.0 * k) / static_cast<double>(half));
    }
    out.cos_half.resize(static_cast<size_t>(N) * static_cast<size_t>(half));
    out.sin_half.resize(static_cast<size_t>(N) * static_cast<size_t>(half));
    for (int i = 0; i < N; ++i) {
        const int p = window_index[(size_t)i];
        const int h = p / vit_grid_w;
        const int w = p % vit_grid_w;
        const double pos0 = static_cast<double>(w + 1);
        const double pos1 = static_cast<double>(h + 1);
        float* c_dst = out.cos_half.data() + static_cast<size_t>(i) * static_cast<size_t>(half);
        float* s_dst = out.sin_half.data() + static_cast<size_t>(i) * static_cast<size_t>(half);
        for (int k = 0; k < n_freq; ++k) {
            const double a0 = pos0 * inv_freq[(size_t)k];
            const double a1 = pos1 * inv_freq[(size_t)k];
            c_dst[k] = static_cast<float>(std::cos(a0));
            s_dst[k] = static_cast<float>(std::sin(a0));
            c_dst[n_freq + k] = static_cast<float>(std::cos(a1));
            s_dst[n_freq + k] = static_cast<float>(std::sin(a1));
        }
    }
    return out;
}

/** Builds gather indices grouping each merge_size x merge_size spatial block into consecutive rows. */
inline std::vector<int32_t> build_pixel_shuffle_index(int vit_grid_h, int vit_grid_w, int merge_size) {
    const int bh = vit_grid_h / merge_size;
    const int bw = vit_grid_w / merge_size;
    std::vector<int32_t> idx;
    idx.reserve(static_cast<size_t>(vit_grid_h) * static_cast<size_t>(vit_grid_w));
    for (int r = 0; r < bh; ++r) {
        for (int c = 0; c < bw; ++c) {
            for (int mr = 0; mr < merge_size; ++mr) {
                for (int mc = 0; mc < merge_size; ++mc) {
                    idx.push_back((r * merge_size + mr) * vit_grid_w + (c * merge_size + mc));
                }
            }
        }
    }
    return idx;
}

/** One contiguous run of image placeholder tokens in a prompt. */
struct ImageSpan {
    int image = 0;
    int token_start = 0;
    int tokens = 0;
    int first_row = 0;
};

/** Locates and validates all image placeholder token spans in prompt_ids against images. */
inline std::vector<ImageSpan> find_spans(
    const std::vector<int32_t>& prompt_ids, const std::vector<PreprocessedImage>& images, int32_t image_token_id) {
    std::vector<ImageSpan> spans;
    int img_idx = 0;
    int first_row = 0;
    const int n = static_cast<int>(prompt_ids.size());
    for (int i = 0; i < n; ) {
        if (prompt_ids[(size_t)i] != image_token_id) {
            ++i;
            continue;
        }
        int j = i;
        while (j < n && prompt_ids[(size_t)j] == image_token_id) ++j;
        const int run_len = j - i;
        if (img_idx >= static_cast<int>(images.size())) {
            throw std::runtime_error("prepare_slot_vision: more image spans than images");
        }
        const int expected = images[(size_t)img_idx].num_tokens();
        if (run_len != expected) {
            throw std::runtime_error("prepare_slot_vision: image token count mismatch");
        }
        spans.push_back({img_idx, i, run_len, first_row});
        first_row += run_len;
        ++img_idx;
        i = j;
    }
    if (img_idx != static_cast<int>(images.size())) {
        throw std::runtime_error("prepare_slot_vision: image token count mismatch");
    }
    return spans;
}

/** FP32 weights of one Muse-Glimmer vision encoder block for CPU reference testing. */
struct CpuLayerWeights {
    std::vector<float> norm1_w, norm1_b;
    std::vector<float> q_w, q_b, k_w, k_b, v_w, v_b, o_w, o_b;
    std::vector<float> norm2_w, norm2_b;
    std::vector<float> fc1_w, fc1_b, fc2_w, fc2_b;
};

/** FP32 weights of the full Muse-Glimmer vision tower, adapter, and projector. */
struct CpuTowerWeights {
    std::vector<float> patch_w;
    std::vector<float> pos_emb;
    std::vector<float> ln_pre_w, ln_pre_b;
    std::vector<CpuLayerWeights> layers;
    std::vector<float> ln_post_w, ln_post_b;
    std::vector<float> adapter_fc1_w, adapter_fc2_w;
    std::vector<float> proj_w;
};

inline float exact_gelu_f32(float x) noexcept {
    constexpr float kInvSqrt2 = 0.70710678118654752440f;
    return 0.5f * x * (1.0f + std::erff(x * kInvSqrt2));
}

/** Exact FP32 CPU reference forward pass matching modeling_muse_glimmer.py. */
inline std::vector<float> forward_cpu(
    const VisionConfig& cfg, const CpuTowerWeights& w, const PreprocessedImage& img) {
    const int H_grid = img.vit_grid_h;
    const int W_grid = img.vit_grid_w;
    const int N = H_grid * W_grid;
    const int D = cfg.hidden_size;
    const int I = cfg.intermediate_size;
    const int H = cfg.num_attention_heads;
    const int HD = cfg.head_dim();
    const int half = HD / 2;
    const int Pdim = cfg.patch_dim();

    auto linear = [](const float* x, const float* wt, const float* bias, float* y, int M, int N_out, int K) {
        for (int m = 0; m < M; ++m) {
            const float* xr = x + static_cast<size_t>(m) * static_cast<size_t>(K);
            float* yr = y + static_cast<size_t>(m) * static_cast<size_t>(N_out);
            for (int n = 0; n < N_out; ++n) {
                const float* wr = wt + static_cast<size_t>(n) * static_cast<size_t>(K);
                double acc = bias ? static_cast<double>(bias[n]) : 0.0;
                for (int k = 0; k < K; ++k) acc += static_cast<double>(xr[k]) * static_cast<double>(wr[k]);
                yr[n] = static_cast<float>(acc);
            }
        }
    };

    auto layernorm = [](const float* x, const float* gw, const float* gb, float* y, int M, int dim, float eps) {
        for (int m = 0; m < M; ++m) {
            const float* xr = x + static_cast<size_t>(m) * static_cast<size_t>(dim);
            float* yr = y + static_cast<size_t>(m) * static_cast<size_t>(dim);
            double mean = 0.0;
            for (int d = 0; d < dim; ++d) mean += static_cast<double>(xr[d]);
            mean /= static_cast<double>(dim);
            double var = 0.0;
            for (int d = 0; d < dim; ++d) {
                const double diff = static_cast<double>(xr[d]) - mean;
                var += diff * diff;
            }
            var /= static_cast<double>(dim);
            const double inv = 1.0 / std::sqrt(var + static_cast<double>(eps));
            for (int d = 0; d < dim; ++d) {
                yr[d] = static_cast<float>((static_cast<double>(xr[d]) - mean) * inv * static_cast<double>(gw[d]) + static_cast<double>(gb[d]));
            }
        }
    };

    std::vector<float> cur(static_cast<size_t>(N) * static_cast<size_t>(D), 0.0f);
    linear(img.patches_f32.data(), w.patch_w.data(), nullptr, cur.data(), N, D, Pdim);

    const auto interp = build_pos_interp(H_grid, W_grid, cfg.pos_emb_height);
    for (int p = 0; p < N; ++p) {
        float* row = cur.data() + static_cast<size_t>(p) * static_cast<size_t>(D);
        for (int t = 0; t < 4; ++t) {
            const int idx = interp.indices[static_cast<size_t>(p) * 4u + static_cast<size_t>(t)];
            const float wt = interp.weights[static_cast<size_t>(p) * 4u + static_cast<size_t>(t)];
            if (wt == 0.0f) continue;
            const float* pe = w.pos_emb.data() + static_cast<size_t>(idx) * static_cast<size_t>(D);
            for (int d = 0; d < D; ++d) row[d] += wt * pe[d];
        }
    }

    std::vector<float> normed(static_cast<size_t>(N) * static_cast<size_t>(D));
    layernorm(cur.data(), w.ln_pre_w.data(), w.ln_pre_b.data(), normed.data(), N, D, cfg.layer_norm_eps);

    const auto win = build_window_index(H_grid, W_grid, cfg.window_patches());
    const auto rope = build_rope_cos_sin(H_grid, W_grid, win.window_index, HD, cfg.rope_theta);
    const std::vector<int32_t> cu_full = {0, N};

    for (int i = 0; i < N; ++i) {
        std::memcpy(cur.data() + static_cast<size_t>(i) * static_cast<size_t>(D),
                    normed.data() + static_cast<size_t>(win.window_index[(size_t)i]) * static_cast<size_t>(D),
                    static_cast<size_t>(D) * sizeof(float));
    }

    std::vector<float> q(static_cast<size_t>(N) * static_cast<size_t>(D));
    std::vector<float> k(static_cast<size_t>(N) * static_cast<size_t>(D));
    std::vector<float> v(static_cast<size_t>(N) * static_cast<size_t>(D));
    std::vector<float> attn_out(static_cast<size_t>(N) * static_cast<size_t>(D));
    std::vector<float> sub(static_cast<size_t>(N) * static_cast<size_t>(D));
    std::vector<float> mid(static_cast<size_t>(N) * static_cast<size_t>(I));
    const float scale = 1.0f / std::sqrt(static_cast<float>(HD));

    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        const auto& lw = w.layers[(size_t)l];
        layernorm(cur.data(), lw.norm1_w.data(), lw.norm1_b.data(), normed.data(), N, D, cfg.layer_norm_eps);
        linear(normed.data(), lw.q_w.data(), lw.q_b.data(), q.data(), N, D, D);
        linear(normed.data(), lw.k_w.data(), lw.k_b.data(), k.data(), N, D, D);
        linear(normed.data(), lw.v_w.data(), lw.v_b.data(), v.data(), N, D, D);

        for (int i = 0; i < N; ++i) {
            const float* cs = rope.cos_half.data() + static_cast<size_t>(i) * static_cast<size_t>(half);
            const float* sn = rope.sin_half.data() + static_cast<size_t>(i) * static_cast<size_t>(half);
            for (int h = 0; h < H; ++h) {
                float* qh = q.data() + (static_cast<size_t>(i) * static_cast<size_t>(H) + static_cast<size_t>(h)) * static_cast<size_t>(HD);
                float* kh = k.data() + (static_cast<size_t>(i) * static_cast<size_t>(H) + static_cast<size_t>(h)) * static_cast<size_t>(HD);
                for (int d = 0; d < half; ++d) {
                    const float q0 = qh[d], q1 = qh[d + half];
                    const float k0 = kh[d], k1 = kh[d + half];
                    qh[d] = q0 * cs[d] - q1 * sn[d];
                    qh[d + half] = q1 * cs[d] + q0 * sn[d];
                    kh[d] = k0 * cs[d] - k1 * sn[d];
                    kh[d + half] = k1 * cs[d] + k0 * sn[d];
                }
            }
        }

        const auto& cu = cfg.is_full(l) ? cu_full : win.cu_window_seqlens;
        for (size_t seg = 0; seg + 1u < cu.size(); ++seg) {
            const int s0 = cu[seg], s1 = cu[seg + 1u];
            std::vector<float> scores(static_cast<size_t>(s1 - s0));
            for (int qi = s0; qi < s1; ++qi) {
                for (int h = 0; h < H; ++h) {
                    const float* qh = q.data() + (static_cast<size_t>(qi) * static_cast<size_t>(H) + static_cast<size_t>(h)) * static_cast<size_t>(HD);
                    float mx = -1e30f;
                    for (int ki = s0; ki < s1; ++ki) {
                        const float* kh = k.data() + (static_cast<size_t>(ki) * static_cast<size_t>(H) + static_cast<size_t>(h)) * static_cast<size_t>(HD);
                        double dot = 0.0;
                        for (int d = 0; d < HD; ++d) dot += static_cast<double>(qh[d]) * static_cast<double>(kh[d]);
                        scores[static_cast<size_t>(ki - s0)] = static_cast<float>(dot) * scale;
                        mx = std::max(mx, scores[static_cast<size_t>(ki - s0)]);
                    }
                    double denom = 0.0;
                    for (float& s : scores) { s = std::exp(s - mx); denom += static_cast<double>(s); }
                    float* oh = attn_out.data() + (static_cast<size_t>(qi) * static_cast<size_t>(H) + static_cast<size_t>(h)) * static_cast<size_t>(HD);
                    for (int d = 0; d < HD; ++d) {
                        double acc = 0.0;
                        for (int ki = s0; ki < s1; ++ki) {
                            const float* vh = v.data() + (static_cast<size_t>(ki) * static_cast<size_t>(H) + static_cast<size_t>(h)) * static_cast<size_t>(HD);
                            acc += (static_cast<double>(scores[static_cast<size_t>(ki - s0)]) / denom) * static_cast<double>(vh[d]);
                        }
                        oh[d] = static_cast<float>(acc);
                    }
                }
            }
        }

        linear(attn_out.data(), lw.o_w.data(), lw.o_b.data(), sub.data(), N, D, D);
        for (size_t i = 0; i < cur.size(); ++i) cur[i] += sub[i];

        layernorm(cur.data(), lw.norm2_w.data(), lw.norm2_b.data(), normed.data(), N, D, cfg.layer_norm_eps);
        linear(normed.data(), lw.fc1_w.data(), lw.fc1_b.data(), mid.data(), N, I, D);
        for (float& val : mid) val = exact_gelu_f32(val);
        linear(mid.data(), lw.fc2_w.data(), lw.fc2_b.data(), sub.data(), N, D, I);
        for (size_t i = 0; i < cur.size(); ++i) cur[i] += sub[i];
    }

    for (int i = 0; i < N; ++i) {
        std::memcpy(normed.data() + static_cast<size_t>(i) * static_cast<size_t>(D),
                    cur.data() + static_cast<size_t>(win.reverse_index[(size_t)i]) * static_cast<size_t>(D),
                    static_cast<size_t>(D) * sizeof(float));
    }
    layernorm(normed.data(), w.ln_post_w.data(), w.ln_post_b.data(), cur.data(), N, D, cfg.layer_norm_eps);

    const int f2 = cfg.merge_size * cfg.merge_size;
    const int M = N / f2;
    const int merged_d = D * f2;
    const auto shuf = build_pixel_shuffle_index(H_grid, W_grid, cfg.merge_size);
    std::vector<float> shuffled(static_cast<size_t>(M) * static_cast<size_t>(merged_d));
    for (int m = 0; m < M; ++m) {
        float* dst = shuffled.data() + static_cast<size_t>(m) * static_cast<size_t>(merged_d);
        for (int s = 0; s < f2; ++s) {
            const float* src = cur.data() + static_cast<size_t>(shuf[static_cast<size_t>(m * f2 + s)]) * static_cast<size_t>(D);
            for (int d = 0; d < D; ++d) {
                dst[d * f2 + s] = src[d];
            }
        }
    }

    std::vector<float> a1(static_cast<size_t>(M) * static_cast<size_t>(cfg.projector_hidden_size));
    std::vector<float> a2(static_cast<size_t>(M) * static_cast<size_t>(cfg.projector_hidden_size));
    std::vector<float> out(static_cast<size_t>(M) * static_cast<size_t>(cfg.text_hidden_size));
    linear(shuffled.data(), w.adapter_fc1_w.data(), nullptr, a1.data(), M, cfg.projector_hidden_size, merged_d);
    for (float& val : a1) val = exact_gelu_f32(val);
    linear(a1.data(), w.adapter_fc2_w.data(), nullptr, a2.data(), M, cfg.projector_hidden_size, cfg.projector_hidden_size);
    for (float& val : a2) val = exact_gelu_f32(val);
    linear(a2.data(), w.proj_w.data(), nullptr, out.data(), M, cfg.text_hidden_size, cfg.projector_hidden_size);

    for (int m = 0; m < M; ++m) {
        float* row = out.data() + static_cast<size_t>(m) * static_cast<size_t>(cfg.text_hidden_size);
        double ss = 0.0;
        for (int d = 0; d < cfg.text_hidden_size; ++d) ss += static_cast<double>(row[d]) * static_cast<double>(row[d]);
        const float inv = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(cfg.text_hidden_size)) + cfg.text_rms_norm_eps);
        for (int d = 0; d < cfg.text_hidden_size; ++d) row[d] *= inv;
    }
    return out;
}

}
}
