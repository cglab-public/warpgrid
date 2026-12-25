#include "hy4_vision_fixture.hpp"
#include "hy4_vision_golden.hpp"

/** Returns the error text of `fn`, or an empty string when it does not throw. */
template <typename Fn>
static std::string hy4_vision_error(Fn&& fn) {
    try {
        fn();
    } catch (const std::exception& e) {
        return e.what();
    }
    return std::string();
}

/** Returns true when `fn` throws for a reason other than a missing implementation. */
template <typename Fn>
static bool hy4_vision_rejects(Fn&& fn) {
    const std::string err = hy4_vision_error(fn);
    return !err.empty() && err.find("not implemented") == std::string::npos;
}

/** Returns true when both vectors have one size and differ by at most `tol` per element. */
template <typename T>
static bool hy4_vision_near(const std::vector<T>& a, const std::vector<T>& b, double tol) {
    if (a.size() != b.size()) {
        fprintf(stderr, "size %zu != %zu\n", a.size(), b.size());
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (!(std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i])) <= tol)) {
            fprintf(stderr, "[%zu] %.7f != %.7f\n", i, static_cast<double>(a[i]), static_cast<double>(b[i]));
            return false;
        }
    }
    return true;
}

#define EXPECT_HY4V_OK(stmt) do { \
    const std::string _err = hy4_vision_error([&] { stmt; }); \
    if (!_err.empty()) fprintf(stderr, "threw: %s\n", _err.c_str()); \
    EXPECT_TRUE(_err.empty()); \
} while (0)

static const char* hy4_vision_config_json() {
    return R"({
      "image_token_id": 120120, "image_start_token_id": 120118, "image_end_token_id": 120119, "video_token_id": 120124,
      "vision_config": {"hidden_size": 1152, "num_attention_heads": 16, "intermediate_size": 4304,
        "num_hidden_layers": 27, "patch_size": 16, "spatial_merge_size": 2, "out_hidden_size": 3072,
        "max_image_size": 2048, "min_image_size": 512, "rms_norm_eps": 1e-05, "hidden_act": "gelu",
        "interpolate_mode": "bilinear", "projector_type": "rmsnorm_mlp_adapter", "cat_extra_token": 0,
        "temporal_patch_size": 1, "rope_2d_percent": 1.0, "rope_2d_theta": 10000.0}})";
}

static void test_hy4_flash_vision_config_parses_checkpoint() {
    ink::hy4_vision::VisionConfig c;
    EXPECT_HY4V_OK(c = ink::hy4_vision::parse_config(json::parse(hy4_vision_config_json())));
    EXPECT_EQ(c.layers, 27);
    EXPECT_EQ(c.head_dim(), 72);
    EXPECT_EQ(c.merged_hidden(), 4608);
    EXPECT_EQ(c.position_edge, 128);
    EXPECT_EQ(c.min_pixels, static_cast<int64_t>(4096));
    EXPECT_EQ(c.max_pixels, static_cast<int64_t>(4194304));
    EXPECT_HY4V_OK(c = ink::hy4_vision::parse_config(
        json::parse(hy4_vision_config_json()),
        json::parse(R"({"image_processor": {"min_pixels": 8192, "max_pixels": 1048576,
                        "image_mean": [0.4, 0.5, 0.6], "image_std": [0.2, 0.3, 0.4], "resample": 1}})")));
    EXPECT_EQ(c.min_pixels, static_cast<int64_t>(8192));
    EXPECT_EQ(c.max_pixels, static_cast<int64_t>(1048576));
    EXPECT_EQ(c.mean[2], 0.6f);
    EXPECT_EQ(c.std_dev[0], 0.2f);
}

static void test_hy4_flash_vision_config_rejects_other_towers() {
    const std::pair<const char*, const char*> edits[] = {
        {"\"rmsnorm_mlp_adapter\"", "\"other\""},
        {"\"bilinear\"", "\"bicubic\""},
        {"\"cat_extra_token\": 0", "\"cat_extra_token\": 1"},
        {"\"temporal_patch_size\": 1", "\"temporal_patch_size\": 2"},
        {"\"hidden_act\": \"gelu\"", "\"hidden_act\": \"silu\""},
        {"\"rope_2d_percent\": 1.0", "\"use_2d_rope\": true"},
    };
    for (const auto& e : edits) {
        std::string text = hy4_vision_config_json();
        const size_t at = text.find(e.first);
        EXPECT_TRUE(at != std::string::npos);
        text.replace(at, std::string(e.first).size(), e.second);
        EXPECT_TRUE(hy4_vision_rejects([&] { ink::hy4_vision::parse_config(json::parse(text)); }));
    }
    const std::pair<const char*, const char*> sizes[] = {
        {"\"hidden_size\": 1152", "\"hidden_size\": 4294968448"},
        {"\"patch_size\": 16", "\"patch_size\": 65536"},
        {"\"spatial_merge_size\": 2", "\"spatial_merge_size\": 65536"},
        {"\"num_hidden_layers\": 27", "\"num_hidden_layers\": 0"},
        {"\"max_image_size\": 2048", "\"max_image_size\": 4294969344"},
    };
    for (const auto& e : sizes) {
        std::string text = hy4_vision_config_json();
        const size_t at = text.find(e.first);
        EXPECT_TRUE(at != std::string::npos);
        text.replace(at, std::string(e.first).size(), e.second);
        EXPECT_TRUE(hy4_vision_rejects([&] { ink::hy4_vision::parse_config(json::parse(text)); }));
    }
    const auto processor = json::parse(R"({"image_processor": {"min_pixels": 4096, "max_pixels": 9007199254740992}})");
    EXPECT_TRUE(hy4_vision_rejects([&] { ink::hy4_vision::parse_config(json::parse(hy4_vision_config_json()), processor); }));
}

static void test_hy4_flash_vision_required_tensors_match_checkpoint() {
    std::vector<ink::hy4_fitq2::TensorSpec> specs;
    EXPECT_HY4V_OK(specs = ink::hy4_vision::required_tensors(ink::hy4_vision::VisionConfig{}));
    EXPECT_EQ(specs.size(), static_cast<size_t>(441));
    std::map<std::string, std::vector<int64_t>> shapes;
    size_t bytes = 0;
    for (const auto& s : specs) {
        EXPECT_TRUE(s.form == ink::hy4_fitq2::TensorForm::ExactFloat);
        size_t n = 2;
        for (int64_t d : s.shape) n *= static_cast<size_t>(d);
        bytes += n;
        shapes[s.name] = s.shape;
    }
    EXPECT_EQ(shapes.size(), specs.size());
    EXPECT_EQ(bytes, static_cast<size_t>(933258720));
    EXPECT_TRUE(shapes["vit.embeddings.patch_embedding.weight"] == (std::vector<int64_t>{1152, 3, 16, 16}));
    EXPECT_TRUE(shapes["vit.embeddings.position_embedding.weight"] == (std::vector<int64_t>{16385, 1152}));
    EXPECT_TRUE(shapes["vit.layers.26.mlp.dense_h_to_4h.weight"] == (std::vector<int64_t>{4304, 1152}));
    EXPECT_TRUE(shapes["vit.layers.0.self_attn.o_proj.bias"] == (std::vector<int64_t>{1152}));
    EXPECT_TRUE(shapes["vit.perceive.norm.weight"] == (std::vector<int64_t>{1152}));
    EXPECT_TRUE(shapes["vit.perceive.proj.0.weight"] == (std::vector<int64_t>{4608, 1152, 2, 2}));
    EXPECT_TRUE(shapes["vit.perceive.proj.2.weight"] == (std::vector<int64_t>{3072, 4608, 1, 1}));
    EXPECT_TRUE(shapes["vit.perceive.image_newline"] == (std::vector<int64_t>{3072}));
}

static void test_hy4_flash_vision_grid_matches_upstream_resize() {
    const int cases[][4] = {
        {1, 1, 4, 4}, {128, 128, 8, 8}, {96, 96, 6, 6}, {1024, 64, 4, 64}, {64, 1024, 64, 4}, {16, 16, 4, 4},
        {48, 48, 4, 4}, {80, 112, 8, 4}, {4000, 3000, 110, 146}, {2048, 2048, 128, 128}, {2049, 2048, 128, 128},
        {6400, 32, 2, 400}, {640, 480, 30, 40}, {200, 1, 2, 58}, {1, 200, 58, 2}, {33, 500, 32, 2},
        {8192, 8192, 128, 128},
    };
    const ink::hy4_vision::VisionConfig cfg;
    for (const auto& c : cases) {
        ink::hy4_vision::ImageGrid g;
        EXPECT_HY4V_OK(g = ink::hy4_vision::plan_grid(c[0], c[1], cfg));
        EXPECT_EQ(g.patch_rows, c[2]);
        EXPECT_EQ(g.patch_cols, c[3]);
        EXPECT_EQ(g.rows, c[2] / 2);
        EXPECT_EQ(g.cols, c[3] / 2);
        EXPECT_EQ(g.tokens(), (c[2] / 2) * (c[3] / 2 + 1));
    }
    EXPECT_TRUE(hy4_vision_rejects([&] { ink::hy4_vision::plan_grid(201, 1, cfg); }));
    EXPECT_TRUE(hy4_vision_rejects([&] { ink::hy4_vision::plan_grid(0, 8, cfg); }));
}

static void test_hy4_flash_vision_max_tokens_per_image() {
    int n = 0;
    EXPECT_HY4V_OK(n = ink::hy4_vision::max_tokens_per_image(ink::hy4_vision::VisionConfig{}));
    EXPECT_EQ(n, 819 * 6);
}

static void test_hy4_flash_vision_alpha_composites_on_white() {
    const std::vector<uint8_t> rgba = {10, 20, 30, 0, 10, 20, 30, 255, 10, 200, 30, 128, 0, 0, 0, 1, 250, 3, 77, 200};
    const std::vector<uint8_t> want = {255, 255, 255, 10, 20, 30, 132, 227, 142, 254, 254, 254, 251, 57, 115};
    std::vector<uint8_t> rgb;
    EXPECT_HY4V_OK(ink::hy4_vision::composite_on_white(rgba.data(), 5, 1, rgb));
    EXPECT_TRUE(rgb == want);
}

static void test_hy4_flash_vision_resize_matches_pillow_bicubic() {
    struct Case { int w, h, ow, oh; const std::vector<uint8_t>* want; };
    const Case cases[] = {
        {7, 5, 12, 10, &hy4_vision_golden::resize_7x5_to_12x10},
        {50, 41, 8, 6, &hy4_vision_golden::resize_50x41_to_8x6},
        {9, 6, 9, 4, &hy4_vision_golden::resize_9x6_to_9x4},
    };
    for (const auto& c : cases) {
        const auto src = hy4_vision_test::rgb_pattern(c.w, c.h);
        std::vector<uint8_t> out;
        EXPECT_HY4V_OK(ink::hy4_vision::resize_bicubic(src.data(), c.w, c.h, c.ow, c.oh, out));
        EXPECT_TRUE(hy4_vision_near(out, *c.want, 1.0));
    }
}

static void test_hy4_flash_vision_preprocess_matches_upstream_patches() {
    const auto src = hy4_vision_test::rgb_pattern(50, 70);
    ink::PreprocessedImage img;
    EXPECT_HY4V_OK(img = ink::hy4_vision::preprocess_rgb(src.data(), 50, 70, ink::hy4_vision::VisionConfig{}));
    EXPECT_EQ(img.vit_grid_h, 4);
    EXPECT_EQ(img.vit_grid_w, 4);
    EXPECT_EQ(img.grid_h, 2);
    EXPECT_EQ(img.grid_w, 2);
    EXPECT_EQ(img.num_tokens(), 6);
    EXPECT_EQ(img.patches_f32.size(), static_cast<size_t>(16 * 768));
    std::vector<float> got;
    for (int p : {0, 1, 4, 7, 15})
        for (int c = 0; c < 3; ++c)
            for (int at : {0, 1, 16, 255})
                got.push_back(img.patches_f32[static_cast<size_t>(p * 768 + c * 256 + at)]);
    EXPECT_TRUE(hy4_vision_near(got, hy4_vision_golden::patch_samples, 2.0 / 255.0 + 1e-5));
}

static void test_hy4_flash_vision_request_decodes_images_in_order() {
    const std::string rgba =
        "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAEAAAABACAYAAACqaXHeAAAAJ0lEQVR42u3BAQ0AAADCoPdPbQ43oAAAAAAAAAAAAAAAAAAAAIB3A0BAAAGveg7oAAAAAElFTkSuQmCC";
    const std::string red =
        "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAGAAAABACAIAAABqVuVZAAAAZUlEQVR42u3QMQ0AAAjAsPk3DQ64OZpUQZvioECQIEGCBAkSJAhBggQJEiRIkCAECRIkSJAgQYJQIEiQIEGCBAkShCBBggQJEiRIEIIECRIkSJAgQQgSJEiQIEGCBAlCkCBBgh5azsnpWtXQFHsAAAAASUVORK5CYII=";
    const std::string thin =
        "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAMkAAAABCAIAAAD7Hx2LAAAAEUlEQVR42mNgZGIeRaOIFggAj8kEt20u4hEAAAAASUVORK5CYII=";
    const auto request = [](const std::vector<std::string>& urls) {
        std::string body = R"({"messages":[{"role":"user","content":[{"type":"text","text":"a"})";
        for (const auto& u : urls) body += R"(,{"type":"image_url","image_url":{"url":")" + u + "\"}}";
        return json::parse(body + "]}]}");
    };
    const ink::hy4_vision::VisionConfig cfg;
    std::vector<ink::PreprocessedImage> images;
    bool ok = false;
    EXPECT_HY4V_OK(ok = ink::hy4_vision::preprocess_request(request({rgba, red}), cfg, images));
    EXPECT_TRUE(ok);
    EXPECT_EQ(images.size(), static_cast<size_t>(2));
    EXPECT_EQ(images[0].num_tokens(), 6);
    EXPECT_EQ(images[1].num_tokens(), 8);
    for (float v : images[0].patches_f32) EXPECT_TRUE(std::fabs(v - 1.0f) < 1e-6f);
    for (size_t i = 0; i < images[1].patches_f32.size(); ++i) {
        EXPECT_TRUE(std::fabs(images[1].patches_f32[i] - ((i / 256u) % 3u == 0u ? 1.0f : -1.0f)) < 1e-6f);
    }
    EXPECT_TRUE(images[0].content_hash != 0u);
    EXPECT_TRUE(images[0].content_hash != images[1].content_hash);
    ink::hy4_vision::VisionConfig limited;
    limited.max_request_tokens = 14;
    EXPECT_TRUE(ink::hy4_vision::preprocess_request(request({rgba, red}), limited, images));
    limited.max_request_tokens = 13;
    EXPECT_TRUE(!ink::hy4_vision::preprocess_request(request({rgba, red}), limited, images));
    limited = {};
    limited.max_request_patch_bytes = (64 * 64 + 96 * 64) * 3 * 4;
    EXPECT_TRUE(ink::hy4_vision::preprocess_request(request({rgba, red}), limited, images));
    limited.max_request_patch_bytes -= 1;
    EXPECT_TRUE(!ink::hy4_vision::preprocess_request(request({rgba, red}), limited, images));
    for (const std::string& bad : {thin, std::string("data:image/png;base64,iVBORw0KGgo="),
                                   std::string("data:image/png;base64,!!!NOT_B64!!!")}) {
        EXPECT_HY4V_OK(ok = ink::hy4_vision::preprocess_request(request({red, bad}), cfg, images));
        EXPECT_TRUE(!ok);
    }
}

static void test_hy4_flash_vision_placeholders_expand_and_locate() {
    const ink::hy4_vision::VisionConfig cfg;
    const int32_t s = cfg.image_start_token_id, p = cfg.image_token_id, e = cfg.image_end_token_id;
    const std::vector<ink::PreprocessedImage> images = {
        hy4_vision_test::image_of(cfg, 2, 2), hy4_vision_test::image_of(cfg, 1, 3)};
    const std::vector<int32_t> want = {120000, 5, s, p, p, p, p, p, p, e, 7, 8, s, p, p, p, p, e, 9};
    std::vector<int32_t> ids;
    EXPECT_HY4V_OK(ids = ink::hy4_vision::expand_placeholders({120000, 5, s, p, e, 7, 8, s, p, e, 9}, images, cfg));
    EXPECT_TRUE(ids == want);
    std::vector<ink::hy4_vision::ImageSpan> spans;
    EXPECT_HY4V_OK(spans = ink::hy4_vision::find_spans(ids, images, cfg));
    EXPECT_EQ(spans.size(), static_cast<size_t>(2));
    EXPECT_EQ(spans[0].token_start, 3);
    EXPECT_EQ(spans[0].tokens, 6);
    EXPECT_EQ(spans[0].first_row, 0);
    EXPECT_EQ(spans[1].image, 1);
    EXPECT_EQ(spans[1].token_start, 13);
    EXPECT_EQ(spans[1].tokens, 4);
    EXPECT_EQ(spans[1].first_row, 6);
    EXPECT_TRUE(hy4_vision_rejects([&] { ink::hy4_vision::expand_placeholders({5, s, p, e}, images, cfg); }));
    ids.erase(ids.begin() + 3);
    EXPECT_TRUE(hy4_vision_rejects([&] { ink::hy4_vision::find_spans(ids, images, cfg); }));
}

static void test_hy4_flash_vision_rope_positions_match_upstream() {
    const ink::hy4_vision::VisionConfig cfg;
    const std::vector<ink::PreprocessedImage> images = {
        hy4_vision_test::image_of(cfg, 2, 2), hy4_vision_test::image_of(cfg, 1, 3)};
    const std::vector<ink::hy4_vision::ImageSpan> spans = {{0, 3, 6, 0}, {1, 13, 4, 6}};
    const std::vector<int32_t> want = {
        0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 3, 3, 4, 3, 3, 5, 3, 4, 3, 3, 4, 4, 3, 4, 5, 6, 6, 6, 7, 7, 7,
        8, 8, 8, 9, 9, 9, 10, 10, 10, 10, 10, 11, 10, 10, 12, 10, 10, 13, 14, 14, 14, 15, 15, 15};
    ink::hy4_vision::RopePositions r;
    EXPECT_HY4V_OK(r = ink::hy4_vision::build_rope_positions(19, spans, images));
    EXPECT_TRUE(r.thw == want);
    EXPECT_EQ(r.delta, -3);
    EXPECT_HY4V_OK(r = ink::hy4_vision::build_rope_positions(3, {}, {}));
    EXPECT_TRUE(r.thw == (std::vector<int32_t>{0, 0, 0, 1, 1, 1, 2, 2, 2}));
    EXPECT_EQ(r.delta, 0);
}

static void test_hy4_flash_vision_rope_axes_interleave() {
    std::vector<uint8_t> axes;
    EXPECT_HY4V_OK(axes = ink::hy4_vision::rope_axes({12, 10, 10}));
    EXPECT_EQ(axes.size(), static_cast<size_t>(32));
    for (size_t i = 0; i < axes.size(); ++i) {
        EXPECT_EQ(static_cast<int>(axes[i]), i < 30u ? static_cast<int>(i % 3u) : 0);
    }
}

static void test_hy4_flash_vision_chunk_rows_cover_split_images() {
    const std::vector<ink::hy4_vision::ImageSpan> spans = {{0, 3, 6, 0}, {1, 13, 4, 6}};
    std::vector<int32_t> whole(19, -9);
    EXPECT_HY4V_OK(ink::hy4_vision::chunk_image_rows(spans, 0, 19, whole.data()));
    EXPECT_TRUE(whole == (std::vector<int32_t>{-1, -1, -1, 0, 1, 2, 3, 4, 5, -1, -1, -1, -1, 6, 7, 8, 9, -1, -1}));
    for (int chunk = 1; chunk <= 19; ++chunk) {
        std::vector<int32_t> parts(19, -9);
        for (int pos = 0; pos < 19; pos += chunk) {
            EXPECT_HY4V_OK(ink::hy4_vision::chunk_image_rows(spans, pos, std::min(chunk, 19 - pos), parts.data() + pos));
        }
        EXPECT_TRUE(parts == whole);
    }
}

static void test_hy4_flash_vision_engram_skips_only_placeholders() {
    const ink::hy4_vision::VisionConfig cfg;
    const std::vector<int32_t> ids = {
        7, cfg.image_start_token_id, cfg.image_token_id, cfg.video_token_id, cfg.image_end_token_id, 9};
    std::vector<int32_t> buckets(12);
    for (size_t i = 0; i < buckets.size(); ++i) buckets[i] = static_cast<int32_t>(100 + i);
    EXPECT_HY4V_OK(ink::hy4_vision::mask_engram_buckets(ids.data(), 6, 2, cfg, buckets.data()));
    EXPECT_TRUE(buckets == (std::vector<int32_t>{100, 101, 102, 103, -1, -1, -1, -1, 108, 109, 110, 111}));
}

static void test_hy4_flash_vision_tower_matches_upstream() {
    const auto cfg = hy4_vision_test::tiny_config();
    const auto w = hy4_vision_test::pattern_weights(cfg);
    const auto img = hy4_vision_test::image_of(cfg, 2, 3, hy4_vision_test::pattern(24u * 12u, 99));
    std::vector<float> out;
    EXPECT_HY4V_OK(ink::hy4_vision::interpolate_positions(w.position.data(), cfg, 4, 6, out));
    EXPECT_TRUE(hy4_vision_near(out, hy4_vision_golden::positions, 1e-5));
    EXPECT_HY4V_OK(ink::hy4_vision::interpolate_positions(w.position.data(), cfg, 5, 5, out));
    EXPECT_TRUE(out == std::vector<float>(w.position.begin() + cfg.hidden, w.position.end()));
    EXPECT_HY4V_OK(ink::hy4_vision::interpolate_positions(w.position.data(), cfg, 5, 6, out));
    EXPECT_TRUE(hy4_vision_near(out, hy4_vision_golden::positions_5x6, 1e-5));
    EXPECT_HY4V_OK(ink::hy4_vision::interpolate_positions(w.position.data(), cfg, 6, 5, out));
    EXPECT_TRUE(hy4_vision_near(out, hy4_vision_golden::positions_6x5, 1e-5));
    EXPECT_HY4V_OK(ink::hy4_vision::embed_patches(w, cfg, img, out));
    EXPECT_TRUE(hy4_vision_near(out, hy4_vision_golden::embedded, 1e-5));
    out = hy4_vision_golden::embedded;
    EXPECT_HY4V_OK(ink::hy4_vision::encoder_block(w.blocks[0], cfg, 24, out));
    EXPECT_TRUE(hy4_vision_near(out, hy4_vision_golden::block0, 2e-5));
    EXPECT_HY4V_OK(ink::hy4_vision::merge_patches(w, cfg, 4, 6, hy4_vision_golden::embedded, out));
    EXPECT_TRUE(hy4_vision_near(out, hy4_vision_golden::merged_embedded, 2e-5));
    EXPECT_HY4V_OK(ink::hy4_vision::encode_image(w, cfg, img, out));
    EXPECT_TRUE(hy4_vision_near(out, hy4_vision_golden::encoded, 5e-5));
}

/** Model with its own image rules, as Hy4.1-flash has. */
struct Hy4VisionHookModel {
    ink::hy4_vision::VisionConfig cfg;
    bool preprocess_images(const json::Value& req, std::vector<ink::PreprocessedImage>& images) const {
        return ink::hy4_vision::preprocess_request(req, cfg, images);
    }
};

/** Model that only names its patch geometry, as the other vision models do. */
struct GenericVisionModel {
    int vision_patch_size() const { return 16; }
    int vision_merge_size() const { return 2; }
};

static void test_hy4_flash_vision_server_uses_the_model_image_rules() {
    const auto req = json::parse(R"({"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":)"
        R"("data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAGAAAABACAIAAABqVuVZAAAAZUlEQVR42u3QMQ0AAAjAsPk3DQ64OZpUQZvioECQIEGCBAkSJAhBggQJEiRIkCAECRIkSJAgQYJQIEiQIEGCBAkShCBBggQJEiRIEIIECRIkSJAgQQgSJEiQIEGCBAlCkCBBgh5azsnpWtXQFHsAAAAASUVORK5CYII="}}]}]})");
    std::vector<ink::PreprocessedImage> own, generic, direct;
    EXPECT_TRUE(ink::preprocess_request_images(Hy4VisionHookModel{}, req, own));
    EXPECT_EQ(own.size(), static_cast<size_t>(1));
    EXPECT_EQ(own[0].num_tokens(), 8);
    EXPECT_EQ(own[0].patches_f32.size(), static_cast<size_t>(24 * 768));
    EXPECT_TRUE(ink::preprocess_request_images(GenericVisionModel{}, req, generic));
    EXPECT_TRUE(ink::extract_and_preprocess_images(req, direct, 576, 16, 2));
    EXPECT_EQ(generic.size(), static_cast<size_t>(1));
    EXPECT_EQ(generic[0].num_tokens(), direct[0].num_tokens());
    EXPECT_TRUE(generic[0].patches_f32 == direct[0].patches_f32);
}

static void test_hy4_flash_vision_tool_result_images_follow_the_calls() {
    const std::string wide = "iVBORw0KGgoAAAANSUhEUgAAAGAAAABACAIAAABqVuVZAAAAZUlEQVR42u3QMQ0AAAjAsPk3DQ64OZpUQZvioECQIEGCBAkSJAhBggQJEiRIkCAECRIkSJAgQYJQIEiQIEGCBAkShCBBggQJEiRIEIIECRIkSJAgQQgSJEiQIEGCBAlCkCBBgh5azsnpWtXQFHsAAAAASUVORK5CYII=";
    const auto image = [&](const std::string& data) {
        return R"({"type":"image_url","image_url":{"url":"data:image/png;base64,)" + data + "\"}}";
    };
    const auto chat = [&](const std::string& first, const std::string& second) {
        return json::parse(R"({"messages":[{"role":"user","content":"go"},{"role":"assistant","tool_calls":[)"
            R"({"id":"a","function":{"name":"f","arguments":"{}"}},{"id":"b","function":{"name":"g","arguments":"{}"}}]},)"
            R"({"role":"tool","tool_call_id":"b","content":[)" + second + R"(]},{"role":"tool","tool_call_id":"a","content":[)" + first + "]}]}");
    };
    const auto order = ink::Tokenizer::hy4_flash_message_order(chat("\"x\"", "\"y\"")["messages"].arr);
    EXPECT_TRUE(order == (std::vector<size_t>{0, 1, 3, 2}));
    std::vector<ink::PreprocessedImage> images;
    const ink::hy4_vision::VisionConfig cfg;
    EXPECT_TRUE(!ink::hy4_vision::preprocess_request(chat(image("AAAA"), image(wide)), cfg, images));
    EXPECT_TRUE(images.empty());
    EXPECT_TRUE(!ink::hy4_vision::preprocess_request(chat(image(wide), image("AAAA")), cfg, images));
    EXPECT_EQ(images.size(), static_cast<size_t>(1));
    std::string text;
    const std::vector<int> counts = {2, 1};
    for (const auto& seg : ink::Tokenizer::render_hy4_flash_segments(chat(image(wide) + ",\"x\"", "\"y\"," + image(wide)), &counts)) text += seg.text;
    const std::string pad = "<\xEF\xBD\x9Chy_image\xE2\x96\x81pad:opensource\xEF\xBD\x9C>";
    const size_t first = text.find(pad + pad), x = text.find("x</tool_response"), y = text.find("<tool_response:opensource>y");
    EXPECT_TRUE(first != std::string::npos && first < x && x < y && text.find(pad, y) != std::string::npos);
    EXPECT_TRUE(!ink::hy4_vision::preprocess_request(
        json::parse(R"({"messages":[{"role":"system","content":[)" + image(wide) + "]}]}"), cfg, images));
}

static void test_hy4_flash_vision_chat_renders_image_placeholders() {
    const std::string start = "<\xEF\xBD\x9Chy_image\xE2\x96\x81start:opensource\xEF\xBD\x9C>";
    const std::string pad = "<\xEF\xBD\x9Chy_image\xE2\x96\x81pad:opensource\xEF\xBD\x9C>";
    const std::string end = "<\xEF\xBD\x9Chy_image\xE2\x96\x81" "end:opensource\xEF\xBD\x9C>";
    const auto path = std::filesystem::temp_directory_path() / "warpgrid_hy4_vision_tokenizer.json";
    {
        std::ofstream f(path);
        f << "{\"model\":{\"vocab\":{\"a\":0,\"b\":1,\"c\":2},\"merges\":[]},\"added_tokens\":["
          << "{\"id\":120118,\"content\":\"" << start << "\",\"special\":true},"
          << "{\"id\":120119,\"content\":\"" << end << "\",\"special\":true},"
          << "{\"id\":120120,\"content\":\"" << pad << "\",\"special\":true}]}";
    }
    ink::Tokenizer tok;
    tok.load(path.string());
    std::filesystem::remove(path);
    tok.set_chat_template(ink::Tokenizer::ChatTemplate::Hy4Flash);
    EXPECT_EQ(tok.image_token_id, 120120);
    const auto req = json::parse(R"({"messages":[{"role":"user","content":[
        {"type":"text","text":"a"}, {"type":"image_url","image_url":{"url":"x"}},
        {"type":"text","text":"b"}, {"type":"image_url","image_url":{"url":"y"}},
        {"type":"text","text":"c"}]}]})");
    const std::vector<int> counts = {3, 2};
    std::vector<int32_t> ids;
    for (int32_t id : tok.encode_chat(req, &counts)) {
        if (id == 0 || id == 1 || id == 2 || id >= 120118) ids.push_back(id);
    }
    const std::vector<int32_t> body = {
        0, 120118, 120120, 120120, 120120, 120119, 1, 120118, 120120, 120120, 120119, 2};
    EXPECT_TRUE(std::search(ids.begin(), ids.end(), body.begin(), body.end()) != ids.end());
    const auto joined = ink::Tokenizer::render_hy4_flash_segments(json::parse(
        R"({"messages":[{"role":"user","content":["a",{"type":"text","text":"b"},{"type":"image_url","image_url":{"url":"x"}},"c"]}]})"));
    EXPECT_TRUE(std::any_of(joined.begin(), joined.end(), [](const auto& seg) { return !seg.allow_special && seg.text == "ab"; }));
    const auto literal = tok.encode_chat(json::parse(
        "{\"messages\":[{\"role\":\"user\",\"content\":\"" + pad + "\"}]}"));
    EXPECT_TRUE(std::find(literal.begin(), literal.end(), 120120) == literal.end());
}
