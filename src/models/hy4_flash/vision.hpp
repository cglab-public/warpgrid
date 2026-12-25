#pragma once
#include "json.hpp"
#include "models/hy4_flash/fitq2_layout.hpp"
#include "tokenizer.hpp"
#include "vision_preprocess.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ink {
namespace hy4_vision {

/**
 * Vision tower, projector and image processor settings. Geometry comes from `vision_config` in `config.json`.
 * The pixel limits, mean and std come from `image_processor` in `processor_config.json`; the defaults are the
 * published values and apply when a checkpoint does not carry that file. `max_request_tokens` and
 * `max_request_patch_bytes` limit the image tokens of one request and the host memory of its FP32 patches.
 */
struct VisionConfig {
    int layers = 27;
    int hidden = 1152;
    int heads = 16;
    int intermediate = 4304;
    int channels = 3;
    int patch = 16;
    int merge = 2;
    int out_hidden = 3072;
    int position_edge = 128;
    float norm_eps = 1e-5f;
    int64_t min_pixels = 4096;
    int64_t max_pixels = 4194304;
    std::array<float, 3> mean{0.5f, 0.5f, 0.5f};
    std::array<float, 3> std_dev{0.5f, 0.5f, 0.5f};
    int max_request_tokens = 65536;
    int64_t max_request_patch_bytes = 1LL << 30;
    int32_t image_token_id = 120120;
    int32_t image_start_token_id = 120118;
    int32_t image_end_token_id = 120119;
    int32_t video_token_id = 120124;

    int head_dim() const noexcept { return hidden / heads; }
    int patch_dim() const noexcept { return channels * patch * patch; }
    int merged_hidden() const noexcept { return hidden * merge * merge; }
    int cell() const noexcept { return patch * merge; }
};

/** Patch grid of one resized image and the merged grid the text model sees. */
struct ImageGrid {
    int patch_rows = 0;
    int patch_cols = 0;
    int rows = 0;
    int cols = 0;

    int patches() const noexcept { return patch_rows * patch_cols; }

    /** Returns the placeholder count: every merged row ends with one newline embedding. */
    int tokens() const noexcept { return rows * (cols + 1); }
};

/** One run of placeholder tokens in a prompt. `first_row` is its offset in the concatenated image embeddings. */
struct ImageSpan {
    int image = 0;
    int token_start = 0;
    int tokens = 0;
    int first_row = 0;
};

/** Three-axis rotary positions, `[prompt, 3]` in time, height, width order. Later tokens use `index + delta`. */
struct RopePositions {
    std::vector<int32_t> thw;
    int delta = 0;
};

/** FP32 weights of one pre-norm encoder block, matrices in `[out, in]` row-major order. */
struct BlockWeights {
    std::vector<float> norm1_w, norm1_b;
    std::vector<float> q_w, q_b, k_w, k_b, v_w, v_b, o_w, o_b;
    std::vector<float> norm2_w, norm2_b;
    std::vector<float> fc1_w, fc1_b, fc2_w, fc2_b;
};

/** FP32 weights of the vision tower and projector. `position` keeps the unused class row 0. */
struct TowerWeights {
    std::vector<float> patch_w, patch_b;
    std::vector<float> position;
    std::vector<BlockWeights> blocks;
    std::vector<float> merger_norm;
    std::vector<float> proj0_w, proj0_b;
    std::vector<float> proj2_w, proj2_b;
    std::vector<float> newline;
};

/**
 * Parses `config.json` and, when it is an object, `processor_config.json`. Throws when the tower needs something
 * this layer does not provide: another projector or activation, 2D rotary positions, extra begin and end
 * embeddings, temporal patches, or a position interpolation other than bilinear.
 */
inline VisionConfig parse_config(const json::Value& root, const json::Value& processor = json::Value()) {
    if (!root.contains("vision_config") || !root["vision_config"].is_object())
        throw std::runtime_error("Hy4Flash vision: config.json has no vision_config object");
    const auto& vision = root["vision_config"];
    const auto integer = [](const json::Value& object, const char* key, int64_t fallback) {
        return object.contains(key) && object[key].is_number() ? object[key].as_i64() : fallback;
    };
    const auto require_text = [&](const char* key, const std::string& expected, bool optional) {
        const bool present = vision.contains(key) && vision[key].is_string();
        if ((!present && !optional) || (present && vision[key].as_str() != expected))
            throw std::runtime_error(std::string("Hy4Flash vision: unsupported ") + key);
    };
    require_text("projector_type", "rmsnorm_mlp_adapter", false);
    require_text("interpolate_mode", "bilinear", true);
    require_text("hidden_act", "gelu", true);
    if (vision.contains("use_2d_rope") && vision["use_2d_rope"].as_bool(false))
        throw std::runtime_error("Hy4Flash vision: unsupported use_2d_rope");
    if (integer(vision, "cat_extra_token", 0) != 0)
        throw std::runtime_error("Hy4Flash vision: unsupported cat_extra_token");
    if (integer(vision, "temporal_patch_size", 1) != 1)
        throw std::runtime_error("Hy4Flash vision: unsupported temporal_patch_size");

    const auto dimension = [&](const char* key, int fallback, int64_t limit) {
        const int64_t value = integer(vision, key, fallback);
        if (value < 1 || value > limit) throw std::runtime_error(std::string("Hy4Flash vision: invalid ") + key);
        return static_cast<int>(value);
    };

    VisionConfig cfg;
    cfg.layers = dimension("num_hidden_layers", cfg.layers, 1024);
    cfg.hidden = dimension("hidden_size", cfg.hidden, 65536);
    cfg.heads = dimension("num_attention_heads", cfg.heads, 65536);
    cfg.intermediate = dimension("intermediate_size", cfg.intermediate, 1 << 20);
    cfg.channels = dimension("num_channels", cfg.channels, 3);
    cfg.patch = dimension("patch_size", cfg.patch, 1024);
    cfg.merge = dimension("spatial_merge_size", cfg.merge, 64);
    cfg.out_hidden = dimension("out_hidden_size", cfg.out_hidden, 1 << 20);
    if (cfg.hidden % cfg.heads != 0 || cfg.channels != 3)
        throw std::runtime_error("Hy4Flash vision: invalid tower geometry");
    cfg.position_edge = dimension("max_image_size", cfg.position_edge * cfg.patch, 1 << 24) / cfg.patch;
    if (cfg.position_edge < 1) throw std::runtime_error("Hy4Flash vision: invalid max_image_size");

    if (processor.is_object() && processor.contains("image_processor")) {
        const auto& image = processor["image_processor"];
        cfg.min_pixels = integer(image, "min_pixels", cfg.min_pixels);
        cfg.max_pixels = integer(image, "max_pixels", cfg.max_pixels);
        const auto read_channels = [&](const char* key, std::array<float, 3>& out) {
            if (!image.contains(key)) return;
            if (!image[key].is_array() || image[key].arr.size() != out.size())
                throw std::runtime_error(std::string("Hy4Flash vision: invalid ") + key);
            for (size_t i = 0; i < out.size(); ++i) out[i] = static_cast<float>(image[key].arr[i].as_double());
        };
        read_channels("image_mean", cfg.mean);
        read_channels("image_std", cfg.std_dev);
    }
    const int64_t cell_pixels = static_cast<int64_t>(cfg.cell()) * cfg.cell();
    if (cfg.min_pixels < 1 || cfg.max_pixels < cell_pixels || cfg.max_pixels < cfg.min_pixels ||
        cfg.max_pixels > 64LL * 1024LL * 1024LL ||
        cfg.std_dev[0] <= 0.0f || cfg.std_dev[1] <= 0.0f || cfg.std_dev[2] <= 0.0f)
        throw std::runtime_error("Hy4Flash vision: invalid image processor limits");
    return cfg;
}

/** Lists the 441 raw BF16 `vit.*` tensors that the checkpoint must provide, by manifest name. */
inline std::vector<hy4_fitq2::TensorSpec> required_tensors(const VisionConfig& cfg) {
    std::vector<hy4_fitq2::TensorSpec> specs;
    const auto add = [&](const std::string& name, std::vector<int64_t> shape) {
        specs.push_back({name, hy4_fitq2::TensorForm::ExactFloat, std::move(shape)});
    };
    const auto add_affine = [&](const std::string& name, std::vector<int64_t> shape) {
        const int64_t rows = shape.front();
        add(name + ".weight", std::move(shape));
        add(name + ".bias", {rows});
    };
    const int64_t hidden = cfg.hidden, merged = cfg.merged_hidden(), edge = cfg.position_edge;
    add_affine("vit.embeddings.patch_embedding", {hidden, cfg.channels, cfg.patch, cfg.patch});
    add("vit.embeddings.position_embedding.weight", {edge * edge + 1, hidden});
    for (int layer = 0; layer < cfg.layers; ++layer) {
        const std::string base = "vit.layers." + std::to_string(layer) + ".";
        add_affine(base + "input_layernorm", {hidden});
        add_affine(base + "post_attention_layernorm", {hidden});
        for (const char* name : {"q_proj", "k_proj", "v_proj", "o_proj"})
            add_affine(base + "self_attn." + name, {hidden, hidden});
        add_affine(base + "mlp.dense_h_to_4h", {cfg.intermediate, hidden});
        add_affine(base + "mlp.dense_4h_to_h", {hidden, cfg.intermediate});
    }
    add("vit.perceive.norm.weight", {hidden});
    add_affine("vit.perceive.proj.0", {merged, hidden, cfg.merge, cfg.merge});
    add_affine("vit.perceive.proj.2", {cfg.out_hidden, merged, 1, 1});
    add("vit.perceive.image_newline", {cfg.out_hidden});
    return specs;
}

/**
 * Plans the resized grid of a `width` by `height` image. Sides round half to even to multiples of `cell()`, then
 * scale to stay within the pixel limits. Throws `std::invalid_argument` for an empty image or when one side is more
 * than 200 times the other.
 */
inline ImageGrid plan_grid(int width, int height, const VisionConfig& cfg) {
    if (width < 1 || height < 1) throw std::invalid_argument("Hy4Flash vision: empty image");
    if (std::max(width, height) > 200.0 * std::min(width, height))
        throw std::invalid_argument("Hy4Flash vision: image aspect ratio is above 200");
    const double w = width, h = height, cell = cfg.cell();
    double cell_rows = std::nearbyint(h / cell);
    double cell_cols = std::nearbyint(w / cell);
    const double pixels = cell_rows * cell_cols * cell * cell;
    if (pixels > static_cast<double>(cfg.max_pixels)) {
        const double shrink = std::sqrt(h * w / static_cast<double>(cfg.max_pixels));
        cell_rows = std::max(1.0, std::floor(h / shrink / cell));
        cell_cols = std::max(1.0, std::floor(w / shrink / cell));
    } else if (pixels < static_cast<double>(cfg.min_pixels)) {
        const double grow = std::sqrt(static_cast<double>(cfg.min_pixels) / (h * w));
        cell_rows = std::ceil(h * grow / cell);
        cell_cols = std::ceil(w * grow / cell);
    }
    ImageGrid grid;
    grid.rows = static_cast<int>(cell_rows);
    grid.cols = static_cast<int>(cell_cols);
    grid.patch_rows = grid.rows * cfg.merge;
    grid.patch_cols = grid.cols * cfg.merge;
    return grid;
}

/** Returns the largest `ImageGrid::tokens()` that `plan_grid` can produce for any accepted image. */
inline int max_tokens_per_image(const VisionConfig& cfg) {
    const int64_t cell = cfg.cell();
    const int64_t cells = cfg.max_pixels / (cell * cell);
    int best = 0;
    for (int64_t cols = 1; cols <= cells; ++cols) {
        const int64_t first = std::max<int64_t>(1, cell * cols - cell / 2);
        for (int64_t width = first; width <= cell * cols + cell / 2; ++width) {
            const int64_t height = std::min(cells / cols, 200 * width / cell) * cell;
            if (height < 1 || width > 200 * height) continue;
            best = std::max(best, plan_grid(static_cast<int>(width), static_cast<int>(height), cfg).tokens());
        }
    }
    return best;
}

/** Composites interleaved RGBA over white and writes interleaved RGB. */
inline void composite_on_white(const uint8_t* rgba, int width, int height, std::vector<uint8_t>& rgb) {
    const size_t pixels = static_cast<size_t>(width) * static_cast<size_t>(height);
    rgb.resize(pixels * 3);
    for (size_t i = 0; i < pixels; ++i) {
        const int alpha = rgba[4 * i + 3];
        for (size_t c = 0; c < 3; ++c)
            rgb[3 * i + c] = static_cast<uint8_t>((rgba[4 * i + c] * alpha + 255 * (255 - alpha) + 127) / 255);
    }
}

/** Cubic convolution kernel with `a = -0.5`. */
inline double bicubic_weight(double x) noexcept {
    constexpr double a = -0.5;
    x = std::fabs(x);
    if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
    if (x < 2.0) return (((x - 5.0) * x + 8.0) * x - 4.0) * a;
    return 0.0;
}

/**
 * Resamples RGB along one axis for `lines` lines, with 22-bit fixed point weights. `line_step` and `sample_step` are
 * the source distances in bytes between lines and between samples; the output keeps the axis that has the 3-byte step
 * contiguous, and `out_line_step` is its distance between lines.
 */
inline void resample_axis(
    const uint8_t* source, int lines, int size, int out_size, size_t line_step, size_t sample_step,
    size_t out_line_step, std::vector<uint8_t>& out) {
    constexpr int bits = 22;
    const size_t out_sample_step = sample_step == 3 ? 3 : static_cast<size_t>(lines) * 3;
    std::vector<uint8_t> result(static_cast<size_t>(lines) * out_size * 3);
    const double scale = static_cast<double>(size) / out_size;
    const double filter = std::max(1.0, scale), support = 2.0 * filter;
    std::vector<double> weights;
    std::vector<int64_t> fixed;
    for (int i = 0; i < out_size; ++i) {
        const double center = (i + 0.5) * scale;
        const int first = std::max(0, static_cast<int>(center - support + 0.5));
        const int last = std::min(size, static_cast<int>(center + support + 0.5));
        weights.clear();
        double total = 0.0;
        for (int x = first; x < last; ++x) {
            weights.push_back(bicubic_weight((x - center + 0.5) / filter));
            total += weights.back();
        }
        fixed.clear();
        for (const double weight : weights) {
            const double value = weight / total * (1 << bits);
            fixed.push_back(static_cast<int64_t>(value < 0.0 ? value - 0.5 : value + 0.5));
        }
        for (int line = 0; line < lines; ++line)
            for (size_t c = 0; c < 3; ++c) {
                const uint8_t* sample = source + line * line_step + first * sample_step + c;
                int64_t sum = int64_t{1} << (bits - 1);
                for (const int64_t weight : fixed) {
                    sum += weight * *sample;
                    sample += sample_step;
                }
                result[line * out_line_step + i * out_sample_step + c] =
                    static_cast<uint8_t>(std::clamp<int64_t>(sum >> bits, 0, 255));
            }
    }
    out.swap(result);
}

/**
 * Resizes interleaved RGB with the antialiased bicubic filter (`a = -0.5`, support scaled by the reduction),
 * horizontal pass first, with an 8-bit intermediate and a pass skipped when its size does not change.
 */
inline void resize_bicubic(
    const uint8_t* rgb, int width, int height, int out_width, int out_height,
    std::vector<uint8_t>& out) {
    std::vector<uint8_t> narrowed;
    const uint8_t* source = rgb;
    if (out_width != width) {
        resample_axis(rgb, height, width, out_width, static_cast<size_t>(width) * 3, 3,
                      static_cast<size_t>(out_width) * 3, narrowed);
        source = narrowed.data();
    }
    const size_t stride = static_cast<size_t>(out_width) * 3;
    if (out_height != height) {
        resample_axis(source, out_width, height, out_height, 3, stride, 3, out);
    } else {
        std::vector<uint8_t> copy(source, source + stride * static_cast<size_t>(height));
        out.swap(copy);
    }
}

/**
 * Resizes, normalizes and cuts an RGB image into row-major patches. `patches_f32` is `[patches, channels, patch,
 * patch]`, `grid_h` and `grid_w` are the merged rows and columns without the newline, and `total_tokens` is
 * `ImageGrid::tokens()`. The caller sets `content_hash`.
 */
inline PreprocessedImage preprocess_rgb(
    const uint8_t* rgb, int width, int height, const VisionConfig& cfg) {
    const ImageGrid grid = plan_grid(width, height, cfg);
    const int out_width = grid.patch_cols * cfg.patch, out_height = grid.patch_rows * cfg.patch;
    std::vector<uint8_t> resized;
    resize_bicubic(rgb, width, height, out_width, out_height, resized);
    PreprocessedImage image;
    image.grid_h = grid.rows;
    image.grid_w = grid.cols;
    image.vit_grid_h = grid.patch_rows;
    image.vit_grid_w = grid.patch_cols;
    image.total_tokens = grid.tokens();
    image.patches_f32.resize(static_cast<size_t>(grid.patches()) * cfg.patch_dim());
    float* out = image.patches_f32.data();
    for (int row = 0; row < grid.patch_rows; ++row)
        for (int col = 0; col < grid.patch_cols; ++col)
            for (int c = 0; c < cfg.channels; ++c)
                for (int y = 0; y < cfg.patch; ++y) {
                    const size_t line = static_cast<size_t>(row * cfg.patch + y) * out_width;
                    for (int x = 0; x < cfg.patch; ++x) {
                        const uint8_t value = resized[(line + col * cfg.patch + x) * 3 + c];
                        *out++ = (value / 255.0f - cfg.mean[c]) / cfg.std_dev[c];
                    }
                }
    return image;
}

/** Decodes one PNG, JPEG or WebP file to RGB; transparent PNG pixels go on white. Returns false for bad data. */
inline bool decode_image_rgb(
    const std::vector<uint8_t>& encoded, std::vector<uint8_t>& rgb, int& width, int& height) {
    if (is_webp_bytes(encoded.data(), encoded.size()))
        return decode_webp_rgb(encoded.data(), encoded.size(), rgb, width, height);
    const int size = static_cast<int>(encoded.size());
    int channels = 0;
    if (!stbi_info_from_memory(encoded.data(), size, &width, &height, &channels) || !vision_dims_valid(width, height))
        return false;
    uint8_t* rgba = stbi_load_from_memory(encoded.data(), size, &width, &height, &channels, 4);
    if (!rgba) return false;
    composite_on_white(rgba, width, height, rgb);
    stbi_image_free(rgba);
    return true;
}

/**
 * Decodes and preprocesses every image of a chat request, in the order of the rendered prompt. Returns false when one
 * cannot be used or when all together go over a limit of `cfg`; like the official template, it does not accept
 * images in system messages.
 */
inline bool preprocess_request(
    const json::Value& request, const VisionConfig& cfg, std::vector<PreprocessedImage>& images) {
    images.clear();
    const auto& messages = request["messages"].arr;
    json::Value ordered = json::parse(R"({"messages":[]})");
    for (const size_t i : Tokenizer::hy4_flash_message_order(messages)) {
        const auto& content = messages[i]["content"];
        const std::string& role = messages[i]["role"].as_str();
        if (!content.is_array() ||
            std::none_of(content.arr.begin(), content.arr.end(), Tokenizer::is_chat_image_part)) continue;
        if (role == "system" || role == "developer") return false;
        ordered["messages"].arr.push_back(messages[i]);
    }
    std::vector<std::string> urls;
    if (!extract_openai_image_urls(ordered, urls)) return false;
    int64_t tokens = 0, patch_bytes = 0;
    for (const auto& url : urls) {
        std::vector<uint8_t> encoded, rgb;
        int width = 0, height = 0;
        if (!parse_data_url(url, encoded) || !decode_image_rgb(encoded, rgb, width, height)) return false;
        try {
            const ImageGrid grid = plan_grid(width, height, cfg);
            tokens += grid.tokens();
            patch_bytes += static_cast<int64_t>(grid.patches()) * cfg.patch_dim() * static_cast<int64_t>(sizeof(float));
            if (tokens > cfg.max_request_tokens || patch_bytes > cfg.max_request_patch_bytes) return false;
            images.push_back(preprocess_rgb(rgb.data(), width, height, cfg));
        } catch (const std::invalid_argument&) {
            return false;
        }
        images.back().content_hash = hash_image_content(images.back().grid_h, images.back().grid_w, encoded);
    }
    return true;
}

/** Replaces the single placeholder of each image with that image's token count. Throws when the counts differ. */
inline std::vector<int32_t> expand_placeholders(
    const std::vector<int32_t>& ids, const std::vector<PreprocessedImage>& images,
    const VisionConfig& cfg) {
    size_t total = ids.size();
    for (const auto& image : images) total += static_cast<size_t>(image.num_tokens());
    std::vector<int32_t> expanded;
    expanded.reserve(total);
    size_t used = 0;
    for (const int32_t id : ids) {
        if (id != cfg.image_token_id) {
            expanded.push_back(id);
            continue;
        }
        if (used == images.size())
            throw std::runtime_error("Hy4Flash vision: more image placeholders than images");
        expanded.insert(expanded.end(), static_cast<size_t>(images[used++].num_tokens()), id);
    }
    if (used != images.size())
        throw std::runtime_error("Hy4Flash vision: fewer image placeholders than images");
    return expanded;
}

/** Locates the placeholder run of each image. Throws when runs and images do not match one to one. */
inline std::vector<ImageSpan> find_spans(
    const std::vector<int32_t>& ids, const std::vector<PreprocessedImage>& images,
    const VisionConfig& cfg) {
    std::vector<ImageSpan> spans;
    const int count = static_cast<int>(ids.size());
    int first_row = 0;
    for (int start = 0; start < count;) {
        if (ids[start] != cfg.image_token_id) {
            ++start;
            continue;
        }
        int end = start;
        while (end < count && ids[end] == cfg.image_token_id) ++end;
        const size_t image = spans.size();
        if (image >= images.size() || images[image].num_tokens() != end - start)
            throw std::runtime_error("Hy4Flash vision: a placeholder run does not match its image");
        spans.push_back({static_cast<int>(image), start, end - start, first_row});
        first_row += end - start;
        start = end;
    }
    if (spans.size() != images.size())
        throw std::runtime_error("Hy4Flash vision: an image has no placeholder run");
    return spans;
}

/**
 * Builds rotary positions for a prompt. Text advances all axes together. An image that starts at position `p` uses
 * `(p, p + row, p + col)` with its newline as the last column, and text resumes at `p + max(rows, cols + 1)`.
 */
inline RopePositions build_rope_positions(
    int prompt_len, const std::vector<ImageSpan>& spans, const std::vector<PreprocessedImage>& images) {
    RopePositions positions;
    positions.thw.reserve(static_cast<size_t>(prompt_len) * 3);
    const auto push = [&](int time, int row, int col) {
        positions.thw.push_back(time);
        positions.thw.push_back(row);
        positions.thw.push_back(col);
    };
    int next = 0, token = 0;
    for (const auto& span : spans) {
        for (; token < span.token_start; ++token, ++next) push(next, next, next);
        const auto& image = images.at(static_cast<size_t>(span.image));
        for (int row = 0; row < image.grid_h; ++row)
            for (int col = 0; col <= image.grid_w; ++col) push(next, next + row, next + col);
        next += std::max(image.grid_h, image.grid_w + 1);
        token += span.tokens;
    }
    for (; token < prompt_len; ++token, ++next) push(next, next, next);
    positions.delta = next - prompt_len;
    return positions;
}

/** Returns the axis (0 time, 1 height, 2 width) of each rotary pair for interleaved `sections`. */
inline std::vector<uint8_t> rope_axes(const std::array<int, 3>& sections) {
    std::vector<uint8_t> axes(static_cast<size_t>(sections[0] + sections[1] + sections[2]), 0);
    for (int axis = 1; axis < 3; ++axis)
        for (int i = 0; i < sections[axis]; ++i)
            axes.at(static_cast<size_t>(axis + 3 * i)) = static_cast<uint8_t>(axis);
    return axes;
}

/** Writes, for `ids[pos .. pos + len)`, the image embedding row that replaces each token embedding, or -1. */
inline void chunk_image_rows(
    const std::vector<ImageSpan>& spans, int pos, int len, int32_t* out) {
    std::fill(out, out + len, -1);
    for (const auto& span : spans) {
        const int first = std::max(pos, span.token_start);
        const int last = std::min(pos + len, span.token_start + span.tokens);
        for (int token = first; token < last; ++token) out[token - pos] = span.first_row + token - span.token_start;
    }
}

/**
 * Clears the Engram buckets `[len, heads]` of image and video placeholders to -1, so those rows receive no Engram
 * output. The gate must skip a row whose buckets are -1, because a zero lookup still adds the projection biases.
 * Placeholder ids still count as history in the n-grams of the text that follows them.
 */
inline void mask_engram_buckets(
    const int32_t* ids, int len, int heads, const VisionConfig& cfg, int32_t* buckets) {
    for (int i = 0; i < len; ++i)
        if (ids[i] == cfg.image_token_id || ids[i] == cfg.video_token_id)
            std::fill(buckets + static_cast<ptrdiff_t>(i) * heads, buckets + static_cast<ptrdiff_t>(i + 1) * heads, -1);
}

/** Source rows and weight of one linear sample along an axis of the stored position grid. */
struct PositionSample {
    int low = 0;
    int high = 0;
    float weight = 0.0f;
};

/** Returns the samples that resize an axis of `edge` positions to `size`. Samples outside the grid use its border. */
inline std::vector<PositionSample> position_samples(int size, int edge) {
    std::vector<PositionSample> samples(static_cast<size_t>(size));
    const double scale = edge / (size + 0.1);
    for (int i = 0; i < size; ++i) {
        const float unclamped = static_cast<float>((i + 0.5) * scale - 0.5);
        const float source = std::clamp(unclamped, 0.0f, static_cast<float>(edge - 1));
        const int low = static_cast<int>(source);
        samples[static_cast<size_t>(i)] = {low, std::min(low + 1, edge - 1), source - low};
    }
    return samples;
}

/** Exact GELU. */
inline double gelu(double x) noexcept {
    return 0.5 * x * std::erfc(-x / std::sqrt(2.0));
}

/** Computes `x * w^T + b` for `rows` rows with `w` in `[out, in]` order. The sizes come from `x` and `b`. */
inline void affine(
    const std::vector<float>& x, int rows, const std::vector<float>& w, const std::vector<float>& b,
    std::vector<float>& out) {
    const size_t count = static_cast<size_t>(rows), in = count ? x.size() / count : 0, width = b.size();
    if (x.size() != count * in || w.size() != in * width)
        throw std::runtime_error("Hy4Flash vision: matrix size mismatch");
    std::vector<float> result(count * width);
    for (size_t row = 0; row < count; ++row)
        for (size_t o = 0; o < width; ++o) {
            double sum = b[o];
            for (size_t i = 0; i < in; ++i) sum += static_cast<double>(w[o * in + i]) * x[row * in + i];
            result[row * width + o] = static_cast<float>(sum);
        }
    out.swap(result);
}

/** Layer normalization over the last axis, whose size comes from `w`. */
inline void layer_norm(
    const std::vector<float>& x, const std::vector<float>& w, const std::vector<float>& b, float eps,
    std::vector<float>& out) {
    const size_t hidden = w.size();
    out.resize(x.size());
    for (size_t start = 0; start < x.size(); start += hidden) {
        double mean = 0.0, variance = 0.0;
        for (size_t i = 0; i < hidden; ++i) mean += x[start + i];
        mean /= static_cast<double>(hidden);
        for (size_t i = 0; i < hidden; ++i) variance += (x[start + i] - mean) * (x[start + i] - mean);
        const double scale = 1.0 / std::sqrt(variance / static_cast<double>(hidden) + eps);
        for (size_t i = 0; i < hidden; ++i)
            out[start + i] = static_cast<float>((x[start + i] - mean) * scale * w[i] + b[i]);
    }
}

/** Softmax attention of every patch over all patches, with heads split along the last axis. */
inline void attention(
    const std::vector<float>& q, const std::vector<float>& k, const std::vector<float>& v, int patches, int heads,
    std::vector<float>& out) {
    const size_t count = static_cast<size_t>(patches), hidden = q.size() / count, dim = hidden / heads;
    out.assign(q.size(), 0.0f);
    std::vector<double> scores(count), sums(dim);
    for (size_t offset = 0; offset < hidden; offset += dim)
        for (size_t row = 0; row < count; ++row) {
            const float* query = &q[row * hidden + offset];
            double highest = -std::numeric_limits<double>::infinity(), total = 0.0;
            for (size_t other = 0; other < count; ++other) {
                double dot = 0.0;
                for (size_t d = 0; d < dim; ++d) dot += static_cast<double>(query[d]) * k[other * hidden + offset + d];
                scores[other] = dot / std::sqrt(static_cast<double>(dim));
                highest = std::max(highest, scores[other]);
            }
            std::fill(sums.begin(), sums.end(), 0.0);
            for (size_t other = 0; other < count; ++other) {
                const double weight = std::exp(scores[other] - highest);
                total += weight;
                for (size_t d = 0; d < dim; ++d) sums[d] += weight * v[other * hidden + offset + d];
            }
            for (size_t d = 0; d < dim; ++d) out[row * hidden + offset + d] = static_cast<float>(sums[d] / total);
        }
}

/**
 * Resamples the learned position grid to `[patch_rows * patch_cols, hidden]`. Sampling is bilinear without corner
 * alignment, using the inverse of the scale `(size + 0.1) / position_edge` on each axis.
 * A patch grid equal to the stored grid on both axes returns it unchanged. When only one axis equals `position_edge`,
 * both axes are still resampled, as the GPU kernels of the reference do.
 */
inline void interpolate_positions(
    const float* position, const VisionConfig& cfg, int patch_rows, int patch_cols,
    std::vector<float>& out) {
    const int edge = cfg.position_edge, hidden = cfg.hidden;
    const float* grid = position + hidden;
    const size_t values = static_cast<size_t>(patch_rows) * patch_cols * hidden;
    if (patch_rows == edge && patch_cols == edge) {
        out.assign(grid, grid + values);
        return;
    }
    const auto ys = position_samples(patch_rows, edge), xs = position_samples(patch_cols, edge);
    out.resize(values);
    float* target = out.data();
    for (const auto& y : ys)
        for (const auto& x : xs) {
            const float* a = grid + (static_cast<size_t>(y.low) * edge + x.low) * hidden;
            const float* b = grid + (static_cast<size_t>(y.low) * edge + x.high) * hidden;
            const float* c = grid + (static_cast<size_t>(y.high) * edge + x.low) * hidden;
            const float* d = grid + (static_cast<size_t>(y.high) * edge + x.high) * hidden;
            for (int i = 0; i < hidden; ++i)
                *target++ = (1.0f - y.weight) * ((1.0f - x.weight) * a[i] + x.weight * b[i]) +
                            y.weight * ((1.0f - x.weight) * c[i] + x.weight * d[i]);
        }
}

/** Projects patches and adds the resampled positions, giving `[patches, hidden]`. */
inline void embed_patches(
    const TowerWeights& weights, const VisionConfig& cfg, const PreprocessedImage& image,
    std::vector<float>& out) {
    interpolate_positions(weights.position.data(), cfg, image.vit_grid_h, image.vit_grid_w, out);
    std::vector<float> projected;
    affine(image.patches_f32, image.num_native_patches(), weights.patch_w, weights.patch_b, projected);
    for (size_t i = 0; i < out.size(); ++i) out[i] += projected[i];
}

/** Applies one encoder block in place. Attention covers the whole image and the activation is the exact GELU. */
inline void encoder_block(
    const BlockWeights& weights, const VisionConfig& cfg, int patches, std::vector<float>& x) {
    std::vector<float> normed, q, k, v, attended, projected;
    layer_norm(x, weights.norm1_w, weights.norm1_b, cfg.norm_eps, normed);
    affine(normed, patches, weights.q_w, weights.q_b, q);
    affine(normed, patches, weights.k_w, weights.k_b, k);
    affine(normed, patches, weights.v_w, weights.v_b, v);
    attention(q, k, v, patches, cfg.heads, attended);
    affine(attended, patches, weights.o_w, weights.o_b, projected);
    for (size_t i = 0; i < x.size(); ++i) x[i] += projected[i];
    layer_norm(x, weights.norm2_w, weights.norm2_b, cfg.norm_eps, normed);
    affine(normed, patches, weights.fc1_w, weights.fc1_b, projected);
    for (float& value : projected) value = static_cast<float>(gelu(value));
    affine(projected, patches, weights.fc2_w, weights.fc2_b, attended);
    for (size_t i = 0; i < x.size(); ++i) x[i] += attended[i];
}

/** Normalizes, merges 2 by 2 patches, projects to the text width and ends every row with the newline embedding. */
inline void merge_patches(
    const TowerWeights& weights, const VisionConfig& cfg, int patch_rows, int patch_cols,
    const std::vector<float>& x, std::vector<float>& out) {
    const int hidden = cfg.hidden, merge = cfg.merge, merged = cfg.merged_hidden();
    const int rows = patch_rows / merge, cols = patch_cols / merge;
    std::vector<float> cells(static_cast<size_t>(rows) * cols * merged);
    for (int patch_row = 0; patch_row < rows * merge; ++patch_row)
        for (int patch_col = 0; patch_col < cols * merge; ++patch_col) {
            const float* patch = &x[(static_cast<size_t>(patch_row) * patch_cols + patch_col) * hidden];
            double square = 0.0;
            for (int i = 0; i < hidden; ++i) square += static_cast<double>(patch[i]) * patch[i];
            const double scale = 1.0 / std::sqrt(square / hidden + cfg.norm_eps);
            float* cell = &cells[(static_cast<size_t>(patch_row / merge) * cols + patch_col / merge) * merged];
            const int offset = (patch_row % merge) * merge + patch_col % merge;
            for (int i = 0; i < hidden; ++i)
                cell[i * merge * merge + offset] = static_cast<float>(patch[i] * scale * weights.merger_norm[i]);
        }
    std::vector<float> activated, projected;
    affine(cells, rows * cols, weights.proj0_w, weights.proj0_b, activated);
    for (float& value : activated) value = static_cast<float>(gelu(value));
    affine(activated, rows * cols, weights.proj2_w, weights.proj2_b, projected);
    const size_t row_values = static_cast<size_t>(cols) * cfg.out_hidden;
    out.clear();
    out.reserve(static_cast<size_t>(rows) * (row_values + cfg.out_hidden));
    for (int row = 0; row < rows; ++row) {
        const float* source = projected.data() + row * row_values;
        out.insert(out.end(), source, source + row_values);
        out.insert(out.end(), weights.newline.begin(), weights.newline.end());
    }
}

/** Encodes one image to `[total_tokens, out_hidden]` text embeddings. */
inline void encode_image(
    const TowerWeights& weights, const VisionConfig& cfg, const PreprocessedImage& image,
    std::vector<float>& out) {
    std::vector<float> x;
    embed_patches(weights, cfg, image, x);
    for (const auto& block : weights.blocks) encoder_block(block, cfg, image.num_native_patches(), x);
    merge_patches(weights, cfg, image.vit_grid_h, image.vit_grid_w, x, out);
}

}
}
