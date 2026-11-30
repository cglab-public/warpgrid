#pragma once
#include "json.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#ifndef STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_IMPLEMENTATION
#endif
#ifndef STB_IMAGE_STATIC
#define STB_IMAGE_STATIC
#endif
#ifndef STBI_NO_STDIO
#define STBI_NO_STDIO
#endif
#ifdef __CUDACC__
#ifndef STBI_NO_SIMD
#define STBI_NO_SIMD
#endif
#endif
#include "../third_party/stb_image.h"

namespace ink {

struct PreprocessedImage {
    int grid_h = 0;
    int grid_w = 0;
    uint64_t content_hash = 0;
    std::vector<float> patches_f32;

    int num_tokens() const { return grid_h * grid_w; }
    int num_native_patches() const { return grid_h * grid_w * 4; }
};

inline bool base64_decode(const std::string& b64, std::vector<uint8_t>& out, size_t max_bytes = 32u * 1024u * 1024u) {
    static const int8_t kDec[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
        52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-2,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
        15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
        41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1
    };
    out.clear();
    out.reserve(std::min(max_bytes, (b64.size() * 3) / 4 + 4));
    uint32_t val = 0;
    int valb = -8;
    for (unsigned char c : b64) {
        if (c == ' ' || c == '\n' || c == '\r' || c == '\t') continue;
        int8_t d = kDec[c];
        if (d == -2) break;
        if (d < 0) return false;
        val = (val << 6) | static_cast<uint32_t>(d);
        valb += 6;
        if (valb >= 0) {
            if (out.size() >= max_bytes) return false;
            out.push_back(static_cast<uint8_t>((val >> valb) & 0xFF));
            valb -= 8;
        }
    }
    return !out.empty();
}

inline bool parse_data_url(const std::string& url, std::vector<uint8_t>& out_bytes) {
    const std::string prefix = "data:image/";
    if (url.size() <= prefix.size() || url.compare(0, prefix.size(), prefix) != 0) return false;
    auto comma = url.find(',');
    if (comma == std::string::npos) return false;
    std::string meta = url.substr(prefix.size(), comma - prefix.size());
    if (meta.find(";base64") == std::string::npos) return false;
    return base64_decode(url.substr(comma + 1), out_bytes);
}

inline bool decode_and_preprocess_image(
    const std::string& data_url,
    PreprocessedImage& out,
    int max_merged_tokens = 576)
{
    std::vector<uint8_t> encoded;
    if (!parse_data_url(data_url, encoded)) return false;

    int src_w = 0, src_h = 0, src_c = 0;
    if (!stbi_info_from_memory(
            encoded.data(), static_cast<int>(encoded.size()), &src_w, &src_h, &src_c)) {
        return false;
    }
    if (src_w <= 0 || src_h <= 0 || src_w > 16384 || src_h > 16384 ||
        static_cast<int64_t>(src_w) * static_cast<int64_t>(src_h) > 64LL * 1024LL * 1024LL) {
        return false;
    }
    unsigned char* rgb = stbi_load_from_memory(
        encoded.data(), static_cast<int>(encoded.size()), &src_w, &src_h, &src_c, 3);
    if (!rgb || src_w <= 0 || src_h <= 0 || src_w > 16384 || src_h > 16384) {
        if (rgb) stbi_image_free(rgb);
        return false;
    }

    const int patch = 20;
    const int merge = 2;
    const int side = patch * merge;

    int gh = std::max(1, static_cast<int>(std::lround(static_cast<double>(src_h) / side)));
    int gw = std::max(1, static_cast<int>(std::lround(static_cast<double>(src_w) / side)));
    if (gh * gw > max_merged_tokens) {
        double scale = std::sqrt(static_cast<double>(max_merged_tokens) / static_cast<double>(gh * gw));
        gh = std::max(1, static_cast<int>(std::floor(gh * scale)));
        gw = std::max(1, static_cast<int>(std::floor(gw * scale)));
        while (gh * gw > max_merged_tokens) {
            if (gh >= gw && gh > 1) gh--;
            else if (gw > 1) gw--;
            else break;
        }
    }

    int dst_h = gh * side;
    int dst_w = gw * side;
    std::vector<float> resized(static_cast<size_t>(dst_h) * dst_w * 3);
    float scale_y = static_cast<float>(src_h) / static_cast<float>(dst_h);
    float scale_x = static_cast<float>(src_w) / static_cast<float>(dst_w);

    for (int y = 0; y < dst_h; ++y) {
        float sy = (static_cast<float>(y) + 0.5f) * scale_y - 0.5f;
        sy = std::max(0.0f, std::min(sy, static_cast<float>(src_h - 1)));
        int y0 = static_cast<int>(std::floor(sy));
        int y1 = std::min(y0 + 1, src_h - 1);
        float wy1 = sy - static_cast<float>(y0);
        float wy0 = 1.0f - wy1;
        for (int x = 0; x < dst_w; ++x) {
            float sx = (static_cast<float>(x) + 0.5f) * scale_x - 0.5f;
            sx = std::max(0.0f, std::min(sx, static_cast<float>(src_w - 1)));
            int x0 = static_cast<int>(std::floor(sx));
            int x1 = std::min(x0 + 1, src_w - 1);
            float wx1 = sx - static_cast<float>(x0);
            float wx0 = 1.0f - wx1;

            const unsigned char* p00 = rgb + (static_cast<size_t>(y0) * src_w + x0) * 3;
            const unsigned char* p01 = rgb + (static_cast<size_t>(y0) * src_w + x1) * 3;
            const unsigned char* p10 = rgb + (static_cast<size_t>(y1) * src_w + x0) * 3;
            const unsigned char* p11 = rgb + (static_cast<size_t>(y1) * src_w + x1) * 3;
            float* dst = resized.data() + (static_cast<size_t>(y) * dst_w + x) * 3;
            for (int c = 0; c < 3; ++c) {
                float v = wy0 * (wx0 * p00[c] + wx1 * p01[c]) + wy1 * (wx0 * p10[c] + wx1 * p11[c]);
                dst[c] = (v * (2.0f / 255.0f)) - 1.0f;
            }
        }
    }
    stbi_image_free(rgb);

    int hp = gh * merge;
    int wp = gw * merge;
    int feat = patch * patch * 3;
    out.grid_h = gh;
    out.grid_w = gw;
    uint64_t h = 14695981039346656037ULL;
    auto mix_u64 = [&](uint64_t v) {
        h ^= v;
        h *= 1099511628211ULL;
    };
    mix_u64(static_cast<uint64_t>(gh));
    mix_u64(static_cast<uint64_t>(gw));
    mix_u64(static_cast<uint64_t>(encoded.size()));
    for (uint8_t b : encoded) {
        h ^= static_cast<uint64_t>(b);
        h *= 1099511628211ULL;
    }
    out.content_hash = (h == 0) ? 1ULL : h;
    out.patches_f32.resize(static_cast<size_t>(hp) * wp * feat);
    for (int py = 0; py < hp; ++py) {
        for (int px = 0; px < wp; ++px) {
            float* dst = out.patches_f32.data() + (static_cast<size_t>(py) * wp + px) * feat;
            for (int dy = 0; dy < patch; ++dy) {
                int iy = py * patch + dy;
                const float* src_row = resized.data() + (static_cast<size_t>(iy) * dst_w + px * patch) * 3;
                float* dst_row = dst + static_cast<size_t>(dy) * patch * 3;
                std::copy(src_row, src_row + patch * 3, dst_row);
            }
        }
    }
    return true;
}

inline bool extract_and_preprocess_images(
    const json::Value& req,
    std::vector<PreprocessedImage>& images,
    int max_merged_tokens = 576)
{
    images.clear();
    if (!req.contains("messages") || !req["messages"].is_array()) return true;
    for (const auto& m : req["messages"].arr) {
        if (!m.contains("content") || !m["content"].is_array()) continue;
        for (const auto& part : m["content"].arr) {
            if (!part.is_object() || !part.contains("type") || !part["type"].is_string()) continue;
            const std::string& ptype = part["type"].as_str();
            if (ptype != "image_url" && ptype != "input_image" && ptype != "image") continue;
            std::string url;
            if (part.contains("image_url")) {
                if (part["image_url"].is_string()) url = part["image_url"].as_str();
                else if (part["image_url"].is_object() && part["image_url"].contains("url") && part["image_url"]["url"].is_string()) {
                    url = part["image_url"]["url"].as_str();
                }
            } else if (part.contains("url") && part["url"].is_string()) {
                url = part["url"].as_str();
            }
            if (url.empty()) return false;
            PreprocessedImage img;
            if (!decode_and_preprocess_image(url, img, max_merged_tokens)) return false;
            images.push_back(std::move(img));
        }
    }
    return true;
}

}
