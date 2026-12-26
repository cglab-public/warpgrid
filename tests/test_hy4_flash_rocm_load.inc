static void test_hy4_flash_rocm_accepts_only_gfx11() {
    EXPECT_EQ(hy4_fitq2_error([&] { ink::hy4_rocm::check_device("gfx1151", 32); }), std::string());
    EXPECT_EQ(hy4_fitq2_error([&] { ink::hy4_rocm::check_device("gfx1100", 32); }), std::string());
    for (const char* arch : {"gfx1030", "gfx1201", "gfx90a", ""}) {
        const std::string err = hy4_fitq2_error([&] { ink::hy4_rocm::check_device(arch, 32); });
        EXPECT_TRUE(err.find(std::string("found GPU ") + arch) != std::string::npos);
        EXPECT_TRUE(err.find("a gfx11 GPU") != std::string::npos);
    }
    EXPECT_TRUE(!hy4_fitq2_error([] { ink::hy4_rocm::check_device("gfx1100", 64); }).empty());
}

static void test_hy4_flash_rocm_rejects_wrong_payload_sizes() {
    const auto error_with = [](size_t stream_words, size_t sign_words, size_t values, int block = 128, const std::string& name = "w",
                               bool drafter = true) {
        hy4_fitq2_test::TinyArchive a("rocm_payloads");
        a.part("w.streams", "U32", std::to_string(stream_words), std::vector<uint32_t>(stream_words));
        a.part("w.s_row", "F16", "448", std::vector<uint16_t>(448));
        a.record(name, "\"kind\":\"packed\",\"shape\":[448,512],\"parts\":{\"streams\":\"w.streams\",\"s_row\":\"w.s_row\"},"
                      "\"code\":\"fq4\",\"unit\":" + std::to_string(ink::fitq2::lookup("fq4").unit_f32()) +
                      ",\"effort\":\"balanced\",\"tile_order\":\"input_major\",\"rot_in\":" + std::to_string(block) +
                      ",\"rot_out\":1,\"sign_in\":\"signs\"");
        a.part("signs.bits", "U32", std::to_string(sign_words), std::vector<uint32_t>(sign_words));
        a.record("signs", "\"kind\":\"signs\",\"shape\":[512],\"parts\":{\"bits\":\"signs.bits\"},\"n\":512,\"block\":" + std::to_string(block));
        a.part("norm.data", "BF16", std::to_string(values), std::vector<uint16_t>(values));
        a.record("norm", "\"kind\":\"exact\",\"shape\":[8],\"parts\":{\"data\":\"norm.data\"},\"dtype\":\"BF16\"");
        a.write();
        return hy4_fitq2_error([&] {
            ink::fitq2::Fitq2ModelArchive archive;
            archive.open(a.path());
            ink::hy4_rocm::check_payloads(archive, drafter);
        });
    };
    const size_t words = ink::fitq2::packed_stream_bytes(ink::fitq2::lookup("fq4"), 448, 512) / 4u;
    EXPECT_EQ(error_with(words, 16, 8), std::string());
    EXPECT_TRUE(error_with(words - 1u, 16, 8).find("w.streams has") != std::string::npos);
    EXPECT_TRUE(error_with(words, 15, 8).find("signs.bits has") != std::string::npos);
    EXPECT_TRUE(error_with(words, 16, 7).find("norm.data has") != std::string::npos);
    EXPECT_TRUE(error_with(words, 16, 8, 64).find("w rotates its input in blocks of 64") != std::string::npos);
    EXPECT_TRUE(!error_with(words, 16, 8, 64, "w", false).empty());
    EXPECT_TRUE(!error_with(words, 16, 8, 64, "model.dfly_layers.0.w", true).empty());
    EXPECT_EQ(error_with(words, 16, 8, 64, "model.dfly_layers.0.w", false), std::string());
}

static void test_hy4_flash_rocm_places_whole_tables() {
    const auto host = [](const std::vector<size_t>& tables, size_t vram) {
        return ink::hy4_rocm::host_table_bytes(tables, vram, 10u);
    };
    EXPECT_EQ(host({100u, 5u}, 200u), static_cast<size_t>(0));
    EXPECT_EQ(host({100u, 5u}, 109u), static_cast<size_t>(100));
    EXPECT_EQ(host({100u, 5u}, 110u), static_cast<size_t>(100));
    EXPECT_EQ(host({100u, 5u}, 111u), static_cast<size_t>(5));
    EXPECT_EQ(host({100u, 5u, 100u}, 130u), static_cast<size_t>(100));
    EXPECT_EQ(host({100u, 5u}, 8u), static_cast<size_t>(105));
}

static void test_hy4_flash_rocm_reports_missing_system_memory() {
    constexpr size_t kMiB = size_t{1} << 20;
    EXPECT_EQ(hy4_fitq2_error([&] { ink::hy4_rocm::check_host_memory(500u * kMiB, 500u * kMiB); }), std::string());
    EXPECT_EQ(hy4_fitq2_error([&] { ink::hy4_rocm::check_host_memory(500u * kMiB, 0u); }), std::string());
    const std::string err = hy4_fitq2_error([] { ink::hy4_rocm::check_host_memory(700u * kMiB, 300u * kMiB); });
    EXPECT_TRUE(err.find("needs 700 MiB") != std::string::npos);
    EXPECT_TRUE(err.find("300 MiB are available") != std::string::npos);
}

static void test_hy4_flash_rocm_serves_text_without_a_vision_tower() {
    const json::Value text = json::parse(R"({"messages":[{"role":"user","content":"Hi"},{"role":"assistant","content":null},
        {"role":"user","content":[{"type":"text","text":"Hi"}]}]})");
    const json::Value image = json::parse(
        R"({"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,)"
        R"(iVBORw0KGgoAAAANSUhEUgAAAEAAAABACAYAAACqaXHeAAAAJ0lEQVR42u3BAQ0AAADCoPdPbQ43oAAAAAAAAAAAAAAAAAAAAIB3A0BAAAGveg7oAAAAAElFTkSuQmCC"}}]}]})");
    const ink::hy4_vision::VisionConfig cfg;
    std::vector<ink::PreprocessedImage> images;
    for (const bool has_tower : {false, true}) {
        EXPECT_TRUE(ink::hy4_rocm::preprocess_images(text, cfg, has_tower, images));
        EXPECT_TRUE(images.empty());
        EXPECT_EQ(ink::hy4_rocm::preprocess_images(image, cfg, has_tower, images), has_tower);
    }
    EXPECT_EQ(images.size(), static_cast<size_t>(1));
}

static void test_hy4_flash_rocm_refuses_unsupported_text_sizes() {
    using Config = ink::Hy4FlashConfig;
    const auto error_with = [](auto change) {
        Config cfg;
        change(cfg);
        return hy4_fitq2_error([&] { ink::hy4_rocm::check_text_geometry(cfg); });
    };
    EXPECT_EQ(error_with([](Config&) {}), std::string());
    EXPECT_EQ(error_with([](Config& c) { c.num_experts_per_tok = 64; c.num_attention_heads = 64; c.hc_mult = 8; }), std::string());
    EXPECT_TRUE(error_with([](Config& c) { c.n_routed_experts = 513; }).find("n_routed_experts") != std::string::npos);
    EXPECT_TRUE(error_with([](Config& c) { c.num_experts_per_tok = 65; }).find("num_experts_per_tok") != std::string::npos);
    EXPECT_EQ(error_with([](Config& c) { c.moe_intermediate_size = 2048; }), std::string());
    EXPECT_TRUE(error_with([](Config& c) { c.moe_intermediate_size = 2064; }).find("moe_intermediate_size") != std::string::npos);
    EXPECT_TRUE(error_with([](Config& c) { c.num_attention_heads = 65; }).find("attention heads") != std::string::npos);
    EXPECT_TRUE(error_with([](Config& c) { c.swa_num_attention_heads = 65; }).find("attention heads") != std::string::npos);
    EXPECT_TRUE(error_with([](Config& c) { c.swa_v_head_dim += 16; }).find("same head sizes") != std::string::npos);
    EXPECT_TRUE(error_with([](Config& c) { c.swa_qk_nope_head_dim += 16; }).find("same head sizes") != std::string::npos);
    EXPECT_TRUE(error_with([](Config& c) { c.compressed_indexer_compress_ratio = 16; }).find("compress_ratio") != std::string::npos);
    EXPECT_TRUE(error_with([](Config& c) { c.compressed_indexer_num_attention_heads = 17; }).find("indexer_num") != std::string::npos);
    EXPECT_TRUE(error_with([](Config& c) { c.compressed_indexer_candidate_topk = 2046; }).find("whole groups") != std::string::npos);
    EXPECT_TRUE(error_with([](Config& c) { c.hc_mult = 9; }).find("residual streams") != std::string::npos);
}

static void test_hy4_flash_rocm_refuses_unsupported_vision_sizes() {
    const auto error_with = [](int hidden, int out_hidden, int merge, int text) {
        ink::hy4_vision::VisionConfig cfg;
        cfg.hidden = hidden;
        cfg.out_hidden = out_hidden;
        cfg.merge = merge;
        return hy4_fitq2_error([&] { ink::hy4_rocm::check_vision_geometry(cfg, text); });
    };
    EXPECT_EQ(error_with(1152, 3072, 2, 3072), std::string());
    EXPECT_EQ(error_with(768, 3072, 2, 3072), std::string());
    EXPECT_TRUE(error_with(1152, 2048, 2, 3072).find("output width 2048") != std::string::npos);
    EXPECT_TRUE(error_with(764, 3072, 2, 3072).find("width 764") != std::string::npos);
    EXPECT_TRUE(error_with(1152, 3072, 4, 3072).find("merge size 4") != std::string::npos);
}

static void test_hy4_flash_rocm_mlp_buffers_hold_every_mlp() {
    ink::Hy4FlashConfig cfg;
    EXPECT_EQ(ink::hy4_rocm::widest_mlp_row(cfg, 9216), 13824);
    EXPECT_EQ(ink::hy4_rocm::widest_mlp_row(cfg, 16384), 16384);
    cfg.n_shared_experts = 10;
    EXPECT_EQ(ink::hy4_rocm::widest_mlp_row(cfg, 9216), 15360);
    cfg.routed_expert_hidden_size = 20480;
    EXPECT_EQ(ink::hy4_rocm::widest_mlp_row(cfg, 9216), 20480);
}
