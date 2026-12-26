static void test_model_config_loader_unwrap_text_config() {
    auto root_tc = json::parse(R"({"text_config":{"hidden_size":1024},"llm_config":{"hidden_size":512},"hidden_size":256})");
    EXPECT_EQ(ink::cfg::unwrap_text_config(root_tc)["hidden_size"].as_int(0), 1024);

    auto root_llm = json::parse(R"({"llm_config":{"hidden_size":512},"language_config":{"hidden_size":384},"hidden_size":256})");
    EXPECT_EQ(ink::cfg::unwrap_text_config(root_llm)["hidden_size"].as_int(0), 512);

    auto root_lang = json::parse(R"({"language_config":{"hidden_size":384},"hidden_size":256})");
    EXPECT_EQ(ink::cfg::unwrap_text_config(root_lang)["hidden_size"].as_int(0), 384);

    auto root_null_tc = json::parse(R"({"text_config":null,"llm_config":{"hidden_size":768},"hidden_size":256})");
    EXPECT_EQ(ink::cfg::unwrap_text_config(root_null_tc)["hidden_size"].as_int(0), 768);

    auto root_plain = json::parse(R"({"hidden_size":256})");
    EXPECT_EQ(ink::cfg::unwrap_text_config(root_plain)["hidden_size"].as_int(0), 256);
}

static void test_model_config_loader_typed_scalars_and_aliases() {
    auto obj = json::parse(R"({
        "i_val": 42,
        "i64_val": 10000000000,
        "f_val": 1.5,
        "b_val": true,
        "s_val": "gated",
        "null_val": null,
        "wrong_int": "not_a_number",
        "alias_b": 99,
        "alias_f2": 2.25,
        "alias_b2": false,
        "alias_s2": "fallback_str",
        "sub": {"k": 7}
    })");

    EXPECT_EQ(ink::cfg::get_int(obj, "i_val", 0), 42);
    EXPECT_EQ(ink::cfg::get_int(obj, "missing", 11), 11);
    EXPECT_EQ(ink::cfg::get_int(obj, "null_val", 12), 12);
    EXPECT_EQ(ink::cfg::get_int(obj, "wrong_int", 13), 13);

    EXPECT_EQ(ink::cfg::get_i64(obj, "i64_val", 0), 10000000000LL);
    EXPECT_EQ(ink::cfg::get_i64(obj, "missing", 55LL), 55LL);

    EXPECT_TRUE(std::abs(ink::cfg::get_float(obj, "f_val", 0.0f) - 1.5f) < 1e-6f);
    EXPECT_TRUE(std::abs(ink::cfg::get_float(obj, "wrong_int", 3.5f) - 3.5f) < 1e-6f);
    EXPECT_TRUE(std::abs(ink::cfg::get_double(obj, "f_val", 0.0) - 1.5) < 1e-9);

    EXPECT_TRUE(ink::cfg::get_bool(obj, "b_val", false));
    EXPECT_TRUE(!ink::cfg::get_bool(obj, "i_val", false));
    EXPECT_TRUE(ink::cfg::get_bool(obj, "missing", true));

    EXPECT_EQ(ink::cfg::get_str(obj, "s_val", "def"), std::string("gated"));
    EXPECT_EQ(ink::cfg::get_str(obj, "i_val", "def"), std::string("def"));

    EXPECT_EQ(ink::cfg::get_int_any(obj, {"null_val", "wrong_int", "alias_b"}, 5), 99);
    EXPECT_EQ(ink::cfg::get_int_any(obj, {"i_val", "alias_b"}, 5), 42);
    EXPECT_EQ(ink::cfg::get_int_any(obj, {"missing1", "missing2"}, 5), 5);

    EXPECT_EQ(ink::cfg::get_i64_any(obj, {"missing", "i64_val"}, 1LL), 10000000000LL);
    EXPECT_TRUE(std::abs(ink::cfg::get_float_any(obj, {"null_val", "alias_f2"}, 0.5f) - 2.25f) < 1e-6f);
    EXPECT_TRUE(std::abs(ink::cfg::get_double_any(obj, {"missing", "alias_f2"}, 0.5) - 2.25) < 1e-9);
    EXPECT_TRUE(!ink::cfg::get_bool_any(obj, {"missing", "alias_b2"}, true));
    EXPECT_EQ(ink::cfg::get_str_any(obj, {"i_val", "alias_s2"}, "none"), std::string("fallback_str"));

    auto root = json::parse(R"({"a":10,"b":20,"f":0.25,"flag":true,"name":"root_name","qc":{"m":"fitq2"}})");
    auto tc = json::parse(R"({"a":100,"flag":false,"name":"tc_name"})");

    int a = 0, b = 0, c = 7;
    float f = 0.0f;
    bool flag = true;
    std::string name = "init";
    ink::cfg::read_int(tc, root, "a", a);
    ink::cfg::read_int(tc, root, "b", b);
    ink::cfg::read_int(tc, root, "c", c);
    ink::cfg::read_float(tc, root, "f", f);
    ink::cfg::read_bool(tc, root, "flag", flag);
    ink::cfg::read_str(tc, root, "name", name);
    EXPECT_EQ(a, 100);
    EXPECT_EQ(b, 20);
    EXPECT_EQ(c, 7);
    EXPECT_TRUE(std::abs(f - 0.25f) < 1e-6f);
    EXPECT_TRUE(!flag);
    EXPECT_EQ(name, std::string("tc_name"));

    const json::Value* sub = ink::cfg::get_object(obj, "sub");
    EXPECT_TRUE(sub != nullptr && ink::cfg::get_int(*sub, "k", 0) == 7);
    EXPECT_TRUE(ink::cfg::get_object(obj, "i_val") == nullptr);
    const json::Value* qc = ink::cfg::get_object_fallback(tc, root, "qc");
    EXPECT_TRUE(qc != nullptr && ink::cfg::get_str(*qc, "m", "") == "fitq2");
    EXPECT_TRUE(ink::cfg::find_key_fallback(tc, root, "b") != nullptr);
    EXPECT_TRUE(ink::cfg::find_key_fallback(tc, root, "absent") == nullptr);
}

static void test_model_config_loader_arrays_eos_rope_and_layer_mask() {
    auto obj = json::parse(R"({
        "ints": [2, "skip", 12, 22],
        "floats": [1.0, 2.5, "bad", 4.0],
        "strs": ["dense", 123, "moe"],
        "eos_scalar": 200006,
        "eos_arr": [154820, 154827, 154829],
        "eos_empty": [],
        "rope_theta": 500000.0,
        "partial_rotary_factor": 0.5,
        "rope_parameters": {
            "rope_theta": 8000000.0,
            "partial_rotary_factor": 0.25,
            "mrope_section": [8, 12, 12]
        },
        "layer_types": ["linear_attention", "full_attention", "linear_attention", "full_attention"]
    })");

    std::vector<int> iv = {99};
    EXPECT_TRUE(ink::cfg::read_int_array(obj, "ints", iv));
    EXPECT_EQ(static_cast<int>(iv.size()), 3);
    EXPECT_EQ(iv[0], 2);
    EXPECT_EQ(iv[1], 12);
    EXPECT_EQ(iv[2], 22);
    EXPECT_TRUE(!ink::cfg::read_int_array(obj, "missing", iv));
    EXPECT_EQ(static_cast<int>(iv.size()), 3);

    std::set<int> iset = {77};
    EXPECT_TRUE(ink::cfg::read_int_set(obj, "ints", iset));
    EXPECT_EQ(static_cast<int>(iset.size()), 3);
    EXPECT_TRUE(iset.count(2) == 1 && iset.count(12) == 1 && iset.count(22) == 1);

    std::vector<float> fv;
    EXPECT_TRUE(ink::cfg::read_float_array(obj, "floats", fv));
    EXPECT_EQ(static_cast<int>(fv.size()), 3);
    EXPECT_TRUE(std::abs(fv[1] - 2.5f) < 1e-6f);

    std::vector<std::string> sv;
    EXPECT_TRUE(ink::cfg::read_str_array(obj, "strs", sv));
    EXPECT_EQ(static_cast<int>(sv.size()), 2);
    EXPECT_EQ(sv[0], std::string("dense"));
    EXPECT_EQ(sv[1], std::string("moe"));

    EXPECT_EQ(ink::cfg::get_eos_token_id(obj, "eos_scalar", -1), 200006);
    EXPECT_EQ(ink::cfg::get_eos_token_id(obj, "eos_arr", -1), 154820);
    EXPECT_EQ(ink::cfg::get_eos_token_id(obj, "eos_empty", -1), -1);
    EXPECT_EQ(ink::cfg::get_eos_token_id(obj, "missing", 9), 9);

    std::vector<int> eos_ids;
    EXPECT_TRUE(ink::cfg::read_eos_token_ids(obj, "eos_arr", eos_ids));
    EXPECT_EQ(static_cast<int>(eos_ids.size()), 3);
    EXPECT_EQ(eos_ids[2], 154829);
    EXPECT_TRUE(ink::cfg::read_eos_token_ids(obj, "eos_scalar", eos_ids));
    EXPECT_EQ(static_cast<int>(eos_ids.size()), 1);
    EXPECT_EQ(eos_ids[0], 200006);

    auto empty_tc = json::parse(R"({})");
    EXPECT_TRUE(ink::cfg::read_eos_token_ids_fallback(empty_tc, obj, "eos_arr", eos_ids));
    EXPECT_EQ(static_cast<int>(eos_ids.size()), 3);

    float theta = 10000.0f;
    float prf = 1.0f;
    std::vector<int> mrope;
    ink::cfg::read_rope_params(obj, theta, &prf, &mrope);
    EXPECT_TRUE(std::abs(theta - 8000000.0f) < 1e-2f);
    EXPECT_TRUE(std::abs(prf - 0.25f) < 1e-6f);
    EXPECT_EQ(static_cast<int>(mrope.size()), 3);
    EXPECT_EQ(mrope[0], 8);

    auto top_only = json::parse(R"({"rope_theta": 1000000.0, "rope_parameters": {}})");
    float theta2 = 10000.0f;
    ink::cfg::read_rope_params(top_only, theta2);
    EXPECT_TRUE(std::abs(theta2 - 1000000.0f) < 1e-2f);

    auto mask = ink::cfg::parse_layer_type_mask(
        obj, "layer_types", 4, "linear_attention", [](int i) { return (i % 2) == 1; });
    EXPECT_EQ(static_cast<int>(mask.size()), 4);
    EXPECT_TRUE(mask[0] && !mask[1] && mask[2] && !mask[3]);

    auto mask_fb = ink::cfg::parse_layer_type_mask(
        empty_tc, "layer_types", 4, "linear_attention", [](int i) { return ((i + 1) % 4) != 0; });
    EXPECT_TRUE(mask_fb[0] && mask_fb[1] && mask_fb[2] && !mask_fb[3]);
}

static void test_model_config_loader_file_io_and_identity() {
    namespace fs = std::filesystem;
    const fs::path base = fs::temp_directory_path() / "wg_test_model_config_loader";
    std::error_code ec;
    fs::remove_all(base, ec);
    fs::create_directories(base, ec);

    json::Value out;
    EXPECT_TRUE(!ink::cfg::try_parse_json_file((base / "missing.json").string(), out));
    EXPECT_TRUE(!ink::cfg::try_parse_json_file(base.string(), out));
    EXPECT_TRUE(!ink::cfg::try_parse_dir_config_json(base.string(), out));
    EXPECT_TRUE(!ink::cfg::try_parse_json_file((base / ".." / "config.json").string(), out));
    EXPECT_TRUE(!ink::cfg::try_parse_dir_config_json((base / "..").string(), out));

    bool threw_missing = false;
    std::string err_msg;
    try {
        (void)ink::cfg::load_json_file((base / "missing.json").string(), "Custom prefix: ");
    } catch (const std::runtime_error& e) {
        threw_missing = true;
        err_msg = e.what();
    }
    EXPECT_TRUE(threw_missing);
    EXPECT_TRUE(err_msg.rfind("Custom prefix: ", 0) == 0);

    {
        std::ofstream f(base / "config.json");
        f << "{ bad json";
    }
    EXPECT_TRUE(!ink::cfg::try_parse_dir_config_json(base.string(), out));
    bool threw_bad = false;
    try {
        (void)ink::cfg::load_dir_config_json(base.string(), "Cannot open: ");
    } catch (const std::exception&) {
        threw_bad = true;
    }
    EXPECT_TRUE(threw_bad);

    {
        std::ofstream f(base / "config.json");
        f << R"({"text_config":{"model_type":"glm_loop_text"},"architectures":["CustomArch"]})";
    }
    EXPECT_TRUE(ink::cfg::try_parse_dir_config_json(base.string(), out));
    EXPECT_TRUE(ink::cfg::is_model_dir_matching(base.string(), {"glm_loop", "glm_loop_text"}, {}, {}, true));
    EXPECT_TRUE(!ink::cfg::is_model_dir_matching(base.string(), {"glm_loop", "glm_loop_text"}, {}, {}, false));
    EXPECT_TRUE(ink::cfg::is_model_dir_matching(base.string(), {}, {"CustomArch"}, {}, false));
    EXPECT_TRUE(ink::cfg::is_model_dir_matching(base.string(), {}, {}, {"Custom"}, false));
    EXPECT_TRUE(!ink::cfg::is_model_dir_matching(base.string(), {"qwen4_moe"}, {"OtherArch"}, {"Other"}, true));

    const fs::path dotdot_name = base / "model..backup";
    fs::create_directories(dotdot_name, ec);
    {
        std::ofstream f(dotdot_name / "config.json");
        f << R"({"model_type":"ergo","vocab_size":4096})";
    }
    EXPECT_TRUE(ink::cfg::try_parse_dir_config_json(dotdot_name.string(), out));
    EXPECT_EQ(ink::cfg::get_int(out, "vocab_size", 0), 4096);

    fs::remove_all(base, ec);
}

static void test_model_config_loader_model_configs_parity() {
    namespace fs = std::filesystem;
    const fs::path base = fs::temp_directory_path() / "wg_test_model_config_parity";
    std::error_code ec;
    fs::remove_all(base, ec);
    fs::create_directories(base, ec);

    {
        const fs::path d = base / "qwen4";
        fs::create_directories(d, ec);
        std::ofstream f(d / "config.json");
        f << R"({
            "model_type": "qwen4_moe",
            "text_config": {
                "vocab_size": 1234,
                "hidden_size": 512,
                "num_hidden_layers": 4,
                "eos_token_id": [42, 43],
                "rope_parameters": {"rope_theta": 5000000.0, "partial_rotary_factor": 0.5},
                "head_dim": 128,
                "ple_layer_ids": [2]
            },
            "vision_config": {"depth": 12, "hidden_size": 768}
        })";
        f.close();
        EXPECT_TRUE(ink::Qwen4Config::is_qwen4_model_dir(d.string()));
        EXPECT_TRUE(!ink::MuseGlimmerConfig::is_muse_glimmer_model_dir(d.string()));
        auto c = ink::Qwen4Config::load((d / "config.json").string());
        EXPECT_EQ(c.vocab_size, 1234);
        EXPECT_EQ(c.eos_token_id, 42);
        EXPECT_TRUE(std::abs(c.rope_theta - 5000000.0f) < 1e-1f);
        EXPECT_EQ(c.rotary_dim, 64);
        EXPECT_EQ(static_cast<int>(c.ple_layer_ids.size()), 1);
        EXPECT_TRUE(c.has_vision);
        EXPECT_EQ(c.vision_depth, 12);
    }

    {
        const fs::path d = base / "inkling";
        fs::create_directories(d, ec);
        std::ofstream f(d / "config.json");
        f << R"({
            "eos_token_id": 200099,
            "text_config": {
                "vocab_size": 32000,
                "hidden_size": 1024,
                "local_layer_ids": [0, 2, 4],
                "loop_config": {"core_start": 2, "core_end": 6, "num_passes": 2, "gate_rank": 32}
            },
            "vision_config": {"hidden_size": 512, "mlp_ratio": 3.0}
        })";
        f.close();
        auto c = InklingConfig::load((d / "config.json").string());
        EXPECT_EQ(c.eos_token_id, 200099);
        EXPECT_EQ(c.vocab_size, 32000);
        EXPECT_TRUE(c.is_local(2) && !c.is_local(1));
        EXPECT_EQ(c.loop_core_start, 2);
        EXPECT_EQ(c.loop_gate_rank, 32);
        EXPECT_TRUE(c.has_vision);
        EXPECT_EQ(c.vision_intermediate_size, 1536);
    }

    {
        const fs::path d = base / "muse";
        fs::create_directories(d, ec);
        std::ofstream f(d / "config.json");
        f << R"({
            "text_config": {
                "model_type": "muse_glimmer_text",
                "vocab_size": 65536,
                "hidden_size": 1024,
                "num_hidden_layers": 4,
                "num_attention_heads": 8,
                "rope_parameters": {"rope_theta": 250000.0},
                "layer_types": ["sliding_attention", "full_attention", "sliding_attention", "full_attention"]
            }
        })";
        f.close();
        EXPECT_TRUE(ink::MuseGlimmerConfig::is_muse_glimmer_model_dir(d.string()));
        auto c = ink::MuseGlimmerConfig::load((d / "config.json").string());
        EXPECT_EQ(c.vocab_size, 65536);
        EXPECT_EQ(c.head_dim, 128);
        EXPECT_TRUE(std::abs(c.rope_theta - 250000.0f) < 1e-1f);
        EXPECT_TRUE(c.is_sliding(0) && !c.is_sliding(1));
    }

    {
        const fs::path d = base / "ergo";
        fs::create_directories(d, ec);
        std::ofstream f(d / "config.json");
        f << R"({
            "model_type": "ergo",
            "vocab_size": 32768,
            "eos_token_id": [7, 8],
            "quantization_config": {"quant_method": "exl3", "codebook": "mul1", "dense_bits": 4.5, "bits_per_projection": {"up_proj": 2.25, "down_proj": 3.0}}
        })";
        f.close();
        EXPECT_TRUE(ink::ErgoConfig::is_ergo_model_dir(d.string()));
        auto c = ink::ErgoConfig::load((d / "config.json").string());
        EXPECT_EQ(c.vocab_size, 32768);
        EXPECT_EQ(c.eos_token_id, 7);
        EXPECT_EQ(c.ctrl100_token_id, 8);
        EXPECT_TRUE(c.is_exl3());
        EXPECT_TRUE(std::abs(c.exl3_dense_bits - 4.5) < 1e-9);
        EXPECT_TRUE(std::abs(c.exl3_up_bits - 2.25) < 1e-9);
        EXPECT_TRUE(std::abs(c.exl3_down_bits - 3.0) < 1e-9);
    }

    {
        const fs::path d = base / "nemochonk_hf";
        fs::create_directories(d, ec);
        std::ofstream f(d / "config.json");
        f << R"({
            "text_config": {
                "model_type": "nemochonk_text",
                "hidden_size": 1024,
                "num_hidden_layers": 2,
                "hybrid_layer_pattern": "M-*-",
                "linear_num_key_heads": 8,
                "index_topk": 512,
                "n_routed_experts": 64
            }
        })";
        f.close();
        EXPECT_TRUE(ink::NemoChonkConfig::is_nemochonk_model_dir(d.string()));
        auto c = ink::NemoChonkConfig::load_from_dir(d.string());
        EXPECT_EQ(c.dim, 1024);
        EXPECT_EQ(c.gdp.n_qk_heads, 8);
        EXPECT_EQ(c.dsa.topk, 512);
        EXPECT_EQ(c.moe.num_experts, 64);
    }

    fs::remove_all(base, ec);
}
