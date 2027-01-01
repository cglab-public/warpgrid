    run_test("dspine2_config_parse_qwen4_b8_checkpoint", []() {
        const std::string raw = R"({
            "architectures": ["Qwen4DSpine2DraftModel"],
            "model_type": "qwen3",
            "hidden_size": 2048,
            "vocab_size": 248320,
            "draft_vocab_size": 248320,
            "num_hidden_layers": 5,
            "intermediate_size": 6144,
            "rms_norm_eps": 1e-6,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "rope_theta": 10000000,
            "partial_rotary_factor": 0.25,
            "block_size": 8,
            "num_proposals": 7,
            "dflash_config": {
                "block_size": 8,
                "target_layer_ids": [19, 23, 27, 31, 35],
                "mask_token_id": 248077,
                "conv_kernel_size": 2,
                "conv_group_size": 16,
                "zero_draft_kv": true
            },
            "dspine2_config": {
                "version": 2,
                "block_size": 8,
                "num_proposals": 7,
                "target_layer_ids": [19, 23, 27, 31, 35],
                "qsa_target_layers": [23, 27, 31, 35, 39],
                "qsa_head_dim": 256,
                "qsa_rotary_dim": 64,
                "qsa_num_heads": 16,
                "qsa_num_kv_heads": 2,
                "qsa_use_qo_adapter": true,
                "use_sublayer_conv": true,
                "conv_kernel_size": 2,
                "conv_group_size": 16,
                "aux_fusion_rank": 512,
                "ctx_slot_rank": 512,
                "use_per_layer_ctx_inject": true,
                "enable_clsm_gdn": true,
                "gdn_layer_map": [null, null, 34, 34, 38],
                "gdn_modes": ["none", "none", "readonly", "inblock_wy", "inblock_wy"],
                "gdn_use_conv_silu": true,
                "clsm_gate_mode": "static",
                "clsm_gate_base_init": 0.15,
                "enable_qsp_bridge": true,
                "qsp_core_k": 8192,
                "qsp_top_m": 16,
                "qsp_inject_pos": "pre_mlp",
                "qsp_hop_layers": [3, 4],
                "qsp_translator_rank": 384,
                "qsp_spine_dim": 512,
                "qsp_num_heads": 8,
                "qsp_minimal_spine": true,
                "tail_mode": "causal_dual",
                "tail_intermediate_size": 4096,
                "tail_num_heads": 16,
                "k_sel": 2048,
                "w_loc": 512,
                "pass1_topk_cand": 1024,
                "use_fp8_weights": true
            }
        })";
        const auto root = json::parse(raw);
        EXPECT_TRUE(ink::DSpine2Config::is_dspine2_json(root));
        const auto cfg = ink::DSpine2Config::from_json(root);
        std::string err;
        EXPECT_TRUE(cfg.validate(err));
        EXPECT_TRUE(err.empty());
        EXPECT_EQ(cfg.arch, ink::DSpine2Arch::Qwen4);
        EXPECT_EQ(cfg.num_layers, 5);
        EXPECT_EQ(cfg.hidden_size, 2048);
        EXPECT_EQ(cfg.num_heads, 16);
        EXPECT_EQ(cfg.num_kv_heads, 2);
        EXPECT_EQ(cfg.head_dim, 256);
        EXPECT_EQ(cfg.rotary_dim, 64);
        EXPECT_EQ(cfg.block_size, 8);
        EXPECT_EQ(cfg.num_proposals, 7);
        EXPECT_EQ(cfg.mask_token_id, 248077);
        EXPECT_TRUE(cfg.zero_draft_kv);
        EXPECT_EQ(cfg.draft_kv_bytes(), 0ull);
        EXPECT_EQ(cfg.default_draft_k(0), 7);
        EXPECT_EQ(cfg.default_draft_k(12), 7);
        EXPECT_EQ(cfg.default_draft_k(4), 4);
        EXPECT_TRUE(!cfg.uses_clsm_gdn_at(0));
        EXPECT_TRUE(!cfg.uses_clsm_gdn_at(1));
        EXPECT_TRUE(cfg.uses_clsm_gdn_at(2));
        EXPECT_EQ(cfg.gdn_target_layer_at(2), 34);
        EXPECT_EQ(cfg.gdn_mode_at(2), ink::DSpine2GdnMode::ReadOnly);
        EXPECT_EQ(cfg.gdn_mode_at(3), ink::DSpine2GdnMode::InBlockWy);
        EXPECT_EQ(cfg.gdn_target_layer_at(4), 38);
        EXPECT_EQ(cfg.gdn_mode_at(4), ink::DSpine2GdnMode::InBlockWy);
        EXPECT_TRUE(!cfg.is_qsp_hop_layer(2));
        EXPECT_TRUE(cfg.is_qsp_hop_layer(3));
        EXPECT_TRUE(cfg.is_qsp_hop_layer(4));
        EXPECT_EQ(cfg.tap_slot_for_layer(19), 0);
        EXPECT_EQ(cfg.tap_slot_for_layer(35), 4);
        EXPECT_EQ(cfg.tap_slot_for_layer(99), -1);
        EXPECT_EQ(cfg.tail_mode, ink::DSpine2TailMode::CausalDual);
        EXPECT_EQ(cfg.k_sel, 2048);
        EXPECT_EQ(cfg.w_loc, 512);
        EXPECT_EQ(cfg.pass1_topk_cand, 1024);
    });

    run_test("dspine2_config_parse_deepseek_v41_b8_checkpoint", []() {
        const std::string raw = R"({
            "architectures": ["DeepseekV4DSpine2DraftModel"],
            "model_type": "deepseek_v41",
            "text_config": {
                "vocab_size": 129280,
                "hidden_size": 5120,
                "num_hidden_layers": 40,
                "num_attention_heads": 64,
                "num_key_value_heads": 1,
                "head_dim": 512,
                "qk_rope_head_dim": 64,
                "rms_norm_eps": 1e-20,
                "dspark_noise_token_id": 128799,
                "dspine2_config": {
                    "arch": "deepseek_v4_dspine2",
                    "num_stages": 3,
                    "block_size": 8,
                    "gamma": 8,
                    "verify_num_draft_tokens": 9,
                    "sample_from_anchor": true,
                    "target_layer_ids": [21, 37, 38, 39],
                    "window_kv_layers": [37, 38, 39],
                    "global_kv_layer": 20,
                    "multi_index": "union_l32_l36",
                    "sliding_window": 128,
                    "sparse_topk": 768,
                    "block_attention_mode": "causal",
                    "hybrid_swa": "residual",
                    "mtp_fusion": "slot0",
                    "aux_hidden_fusion": true,
                    "aux_fusion_rank": 1024,
                    "slot_embed_only": true,
                    "ctx_slot_init": true,
                    "ctx_slot_rank": 512,
                    "qsp_num_hops": 2,
                    "qsp_hop_stages": [1, 2],
                    "qsp_core_k": 8192,
                    "qsp_top_m": 16,
                    "qsp_translator_rank": 512,
                    "qsp_spine_dim": 512,
                    "qsp_spine_heads": 8,
                    "protect_slot0": true,
                    "tail_intermediate_size": 5120,
                    "tail_protect_slot0": true,
                    "pass1_topk_cand": 1024
                }
            }
        })";
        const auto root = json::parse(raw);
        EXPECT_TRUE(ink::DSpine2Config::is_dspine2_json(root));
        const auto cfg = ink::DSpine2Config::from_json(root);
        std::string err;
        EXPECT_TRUE(cfg.validate(err));
        EXPECT_TRUE(err.empty());
        EXPECT_EQ(cfg.arch, ink::DSpine2Arch::DeepSeekV4);
        EXPECT_EQ(cfg.num_layers, 3);
        EXPECT_EQ(cfg.hidden_size, 5120);
        EXPECT_EQ(cfg.vocab_size, 129280);
        EXPECT_EQ(cfg.block_size, 8);
        EXPECT_EQ(cfg.num_proposals, 8);
        EXPECT_EQ(cfg.verify_num_draft_tokens, 9);
        EXPECT_EQ(cfg.global_kv_layer, 20);
        EXPECT_EQ(cfg.window_kv_layers.size(), 3u);
        EXPECT_EQ(cfg.w_loc, 128);
        EXPECT_EQ(cfg.k_sel, 768);
        EXPECT_EQ(cfg.hybrid_swa, ink::DSpine2HybridSwa::Residual);
        EXPECT_TRUE(cfg.protect_slot0);
        EXPECT_TRUE(cfg.tail_protect_slot0);
        EXPECT_TRUE(cfg.zero_draft_kv);
        EXPECT_EQ(cfg.draft_kv_bytes(), 0ull);
        EXPECT_EQ(cfg.default_draft_k(0), 8);
        EXPECT_EQ(cfg.default_draft_k(5), 5);
        EXPECT_TRUE(cfg.is_qsp_hop_layer(1));
        EXPECT_TRUE(cfg.is_qsp_hop_layer(2));
        EXPECT_TRUE(!cfg.is_qsp_hop_layer(0));
    });

    run_test("dspine2_config_dir_detection_and_validation_errors", []() {
        const auto base = std::filesystem::temp_directory_path() / "warpgrid_test_dspine2_dirs";
        std::error_code ec;
        std::filesystem::remove_all(base, ec);
        const auto q4_dir = base / "qwen4-dspine2";
        const auto ds_dir = base / "ds-dspine2";
        const auto df2_dir = base / "plain-dflash2";
        std::filesystem::create_directories(q4_dir, ec);
        std::filesystem::create_directories(ds_dir, ec);
        std::filesystem::create_directories(df2_dir, ec);

        {
            std::ofstream f(q4_dir / "config.json");
            f << R"({"architectures":["Qwen4DSpine2DraftModel"],"hidden_size":2048,"num_hidden_layers":5,"dspine2_config":{"block_size":8,"num_proposals":7}})";
        }
        {
            std::ofstream f(ds_dir / "config.json");
            f << R"({"architectures":["DeepseekV4DSpine2DraftModel"],"text_config":{"hidden_size":5120,"dspine2_config":{"num_stages":3,"block_size":8,"gamma":8}}})";
        }
        {
            std::ofstream f(df2_dir / "config.json");
            f << R"({"architectures":["DFlash2DraftModel"],"dflash_config":{"block_size":8}})";
        }

        EXPECT_TRUE(ink::DSpine2Config::is_dspine2_dir(q4_dir.string()));
        EXPECT_TRUE(ink::DSpine2Config::is_dspine2_dir(ds_dir.string()));
        EXPECT_TRUE(!ink::DSpine2Config::is_dspine2_dir(df2_dir.string()));
        EXPECT_TRUE(!ink::DSpine2Config::is_dspine2_dir((base / "nonexistent").string()));

        const auto loaded_q4 = ink::DSpine2Config::load_from_dir(q4_dir.string());
        EXPECT_EQ(loaded_q4.arch, ink::DSpine2Arch::Qwen4);
        const auto loaded_ds = ink::DSpine2Config::load_from_dir(ds_dir.string());
        EXPECT_EQ(loaded_ds.arch, ink::DSpine2Arch::DeepSeekV4);

        ink::DSpine2Config bad = ink::DSpine2Config::qwen4_defaults();
        bad.block_size = 1;
        std::string err;
        EXPECT_TRUE(!bad.validate(err));
        EXPECT_TRUE(!err.empty());

        std::filesystem::remove_all(base, ec);
    });

    run_test("dspine2_cli_option_and_toml_registration", []() {
        const auto* opt = ink::find_cli_option("dspine2");
        EXPECT_TRUE(opt != nullptr);
        EXPECT_EQ(opt->kind, ink::CliOptionKind::Value);
        EXPECT_TRUE(opt->allow_in_toml);
        EXPECT_EQ(ink::find_toml_option("dspine2"), opt);

        std::vector<std::string> argv_out;
        std::string err;
        EXPECT_TRUE(ink::parse_toml_config_to_argv("dspine2 = \"/models/qwen4-dspine2\"\n", argv_out, err));
        EXPECT_TRUE(err.empty());
        EXPECT_EQ(argv_out.size(), 2u);
        EXPECT_EQ(argv_out[0], std::string("--dspine2"));
        EXPECT_EQ(argv_out[1], std::string("/models/qwen4-dspine2"));
    });

    run_test("dspine2_speculative_capabilities_and_zero_draft_kv", []() {
        struct MockDSpine2Model {
            int draft_k = 7;
            std::string dflash2_dir;
            std::string dspine2_dir = "/models/qwen4-dspine2";
            int max_dspark_slots() const { return 4; }
            bool dspine2_zero_draft_kv() const { return true; }
        };
        MockDSpine2Model m;
        const auto caps = ink::speculative_capabilities(m);
        EXPECT_TRUE(caps.has_dspine2);
        EXPECT_TRUE(caps.zero_draft_kv);
        EXPECT_TRUE(caps.supports_batched_all_slots());
        EXPECT_EQ(caps.draft_k, 7);
    });

    run_test("dspine2_qwen4_synthetic_dual_path_token_spine_and_causal_tail", []() {
        ink::DSpine2Config cfg = ink::DSpine2Config::qwen4_defaults();
        cfg.num_layers = 4;
        cfg.hidden_size = 16;
        cfg.intermediate_size = 32;
        cfg.num_heads = 2;
        cfg.num_kv_heads = 1;
        cfg.head_dim = 8;
        cfg.rotary_dim = 4;
        cfg.vocab_size = 64;
        cfg.draft_vocab_size = 64;
        cfg.block_size = 8;
        cfg.num_proposals = 8;
        cfg.sample_from_anchor = true;
        cfg.mask_token_id = 63;
        cfg.target_layer_ids = {0, 1};
        cfg.qsa_target_layers = {0, 1, 2, 3};
        cfg.aux_fusion_rank = 8;
        cfg.ctx_slot_rank = 8;
        cfg.gdn_layer_map = {-1, -1, 2, 3};
        cfg.gdn_modes = {
            ink::DSpine2GdnMode::None,
            ink::DSpine2GdnMode::None,
            ink::DSpine2GdnMode::ReadOnly,
            ink::DSpine2GdnMode::InBlockWy
        };
        cfg.qsp_core_k = 32;
        cfg.qsp_top_m = 4;
        cfg.qsp_hop_layers = {2, 3};
        cfg.qsp_translator_rank = 8;
        cfg.qsp_spine_dim = 8;
        cfg.tail_intermediate_size = 16;
        cfg.k_sel = 8;
        cfg.w_loc = 4;
        cfg.pass1_topk_cand = 8;

        const auto weights = ink::DSpine2SyntheticWeights::make(cfg, 42u);
        ink::DSpine2ReferenceEngine engine(cfg, weights);
        EXPECT_EQ(engine.draft_kv_bytes(), 0ull);

        ink::DSpine2SharedTargetContext ctx = ink::DSpine2SyntheticWeights::make_target_context(cfg, 12, 99u);
        const std::vector<float> orig_gdn_state = ctx.gdn_states[0].state;

        std::vector<int32_t> drafts_full(4, -1);
        std::vector<ink::DraftTokenDist> dists_greedy(4);
        engine.draft_block(7, 12, 4, ctx, drafts_full.data(), dists_greedy.data(), nullptr);

        EXPECT_EQ(ctx.gdn_states[0].state.size(), orig_gdn_state.size());
        for (size_t i = 0; i < orig_gdn_state.size(); ++i) {
            EXPECT_TRUE(std::fabs(ctx.gdn_states[0].state[i] - orig_gdn_state[i]) < 1e-7f);
        }
        for (int p = 0; p < 4; ++p) {
            EXPECT_TRUE(drafts_full[(size_t)p] >= 0 && drafts_full[(size_t)p] < cfg.vocab_size);
            EXPECT_EQ(dists_greedy[(size_t)p].count, 1);
            EXPECT_EQ(dists_greedy[(size_t)p].ids[0], drafts_full[(size_t)p]);
            EXPECT_TRUE(std::fabs(dists_greedy[(size_t)p].probs[0] - 1.0f) < 1e-6f);
        }

        std::mt19937 draft_rng(2026u);
        std::vector<int32_t> drafts_stoch(4, -1);
        std::vector<ink::DraftTokenDist> dists_stoch(4);
        engine.draft_block(7, 12, 4, ctx, drafts_stoch.data(), dists_stoch.data(), &draft_rng);
        for (int p = 0; p < 4; ++p) {
            EXPECT_TRUE(drafts_stoch[(size_t)p] >= 0 && drafts_stoch[(size_t)p] < cfg.vocab_size);
            EXPECT_TRUE(dists_stoch[(size_t)p].count > 1 && dists_stoch[(size_t)p].count <= 16);
            double sum_p = 0.0;
            bool in_support = false;
            for (int c = 0; c < dists_stoch[(size_t)p].count; ++c) {
                EXPECT_TRUE(dists_stoch[(size_t)p].probs[c] >= 0.0f && dists_stoch[(size_t)p].probs[c] <= 1.0001f);
                sum_p += static_cast<double>(dists_stoch[(size_t)p].probs[c]);
                if (dists_stoch[(size_t)p].ids[c] == drafts_stoch[(size_t)p]) in_support = true;
            }
            EXPECT_TRUE(std::fabs(sum_p - 1.0) < 1e-4);
            EXPECT_TRUE(in_support);
        }

        ink::DSpine2Config cfg_no_spine = cfg;
        cfg_no_spine.enable_qsp_bridge = false;
        ink::DSpine2ReferenceEngine engine_no_spine(cfg_no_spine, weights);
        std::vector<float> h_with_spine, h_without_spine;
        engine.compute_block_hidden(7, 12, ctx, h_with_spine);
        engine_no_spine.compute_block_hidden(7, 12, ctx, h_without_spine);
        float max_diff = 0.0f;
        for (size_t i = (size_t)cfg.hidden_size; i < h_with_spine.size(); ++i) {
            max_diff = std::max(max_diff, std::fabs(h_with_spine[i] - h_without_spine[i]));
        }
        EXPECT_TRUE(max_diff > 1e-4f);
    });

    run_test("dspine2_deepseek_v41_synthetic_forward_and_slot0_protection", []() {
        ink::DSpine2Config cfg = ink::DSpine2Config::deepseek_v4_defaults();
        cfg.num_layers = 3;
        cfg.hidden_size = 16;
        cfg.intermediate_size = 32;
        cfg.num_heads = 2;
        cfg.num_kv_heads = 1;
        cfg.head_dim = 8;
        cfg.rotary_dim = 4;
        cfg.vocab_size = 64;
        cfg.draft_vocab_size = 64;
        cfg.block_size = 8;
        cfg.num_proposals = 8;
        cfg.sample_from_anchor = true;
        cfg.mask_token_id = 62;
        cfg.target_layer_ids = {0, 1};
        cfg.window_kv_layers = {0, 1, 2};
        cfg.global_kv_layer = 0;
        cfg.aux_fusion_rank = 8;
        cfg.ctx_slot_rank = 8;
        cfg.qsp_core_k = 32;
        cfg.qsp_top_m = 4;
        cfg.qsp_hop_layers = {1, 2};
        cfg.qsp_translator_rank = 8;
        cfg.qsp_spine_dim = 8;
        cfg.tail_intermediate_size = 16;
        cfg.k_sel = 6;
        cfg.w_loc = 4;
        cfg.pass1_topk_cand = 8;
        cfg.protect_slot0 = true;
        cfg.tail_protect_slot0 = true;

        const auto weights = ink::DSpine2SyntheticWeights::make(cfg, 77u);
        ink::DSpine2ReferenceEngine engine(cfg, weights);
        const auto ctx = ink::DSpine2SyntheticWeights::make_target_context(cfg, 10, 123u);

        std::vector<float> h_spine, h_no_spine;
        engine.compute_block_hidden(5, 10, ctx, h_spine);
        ink::DSpine2Config cfg_no_spine = cfg;
        cfg_no_spine.enable_qsp_bridge = false;
        ink::DSpine2ReferenceEngine engine_no_spine(cfg_no_spine, weights);
        engine_no_spine.compute_block_hidden(5, 10, ctx, h_no_spine);

        float slot0_diff = 0.0f;
        for (int d = 0; d < cfg.hidden_size; ++d) {
            slot0_diff = std::max(slot0_diff, std::fabs(h_spine[(size_t)d] - h_no_spine[(size_t)d]));
        }
        EXPECT_TRUE(std::fabs(slot0_diff) < 1e-6f);

        std::vector<int32_t> drafts(8, -1);
        engine.draft_block(5, 10, 8, ctx, drafts.data(), nullptr);
        for (int p = 0; p < 8; ++p) {
            EXPECT_TRUE(drafts[(size_t)p] >= 0 && drafts[(size_t)p] < cfg.vocab_size);
        }
    });

    run_test("dspine2_verify_greedy_and_sampled_lossless_rollback", []() {
        const std::vector<int32_t> drafted = {10, 20, 30, 40};
        const std::vector<int32_t> target_full = {10, 20, 30, 40, 50};
        const auto res_full = ink::dspine2_verify_greedy(drafted, target_full, 100);
        EXPECT_EQ(res_full.accepted_count, 4);
        EXPECT_EQ(res_full.bonus_token, 50);
        EXPECT_EQ(res_full.new_pos, 105);
        EXPECT_EQ(res_full.rollback_pos, 105);

        const std::vector<int32_t> target_partial = {10, 20, 99, 40, 50};
        const auto res_part = ink::dspine2_verify_greedy(drafted, target_partial, 100);
        EXPECT_EQ(res_part.accepted_count, 2);
        EXPECT_EQ(res_part.bonus_token, 99);
        EXPECT_EQ(res_part.new_pos, 103);
        EXPECT_EQ(res_part.rollback_pos, 103);

        const std::vector<int32_t> target_zero = {77, 20, 30, 40, 50};
        const auto res_zero = ink::dspine2_verify_greedy(drafted, target_zero, 100);
        EXPECT_EQ(res_zero.accepted_count, 0);
        EXPECT_EQ(res_zero.bonus_token, 77);
        EXPECT_EQ(res_zero.new_pos, 101);
        EXPECT_EQ(res_zero.rollback_pos, 101);

        std::vector<std::vector<float>> target_probs = {
            {0.1f, 0.8f, 0.1f, 0.0f},
            {0.0f, 0.0f, 1.0f, 0.0f},
            {0.0f, 0.0f, 0.0f, 1.0f},
        };
        std::vector<ink::DraftTokenDist> draft_dists(2);
        draft_dists[0].count = 2;
        draft_dists[0].probs[0] = 0.8f; draft_dists[0].ids[0] = 1;
        draft_dists[0].probs[1] = 0.2f; draft_dists[0].ids[1] = 0;
        draft_dists[0].pre_conf = 0.8f;
        draft_dists[1].count = 2;
        draft_dists[1].probs[0] = 0.9f; draft_dists[1].ids[0] = 2;
        draft_dists[1].probs[1] = 0.1f; draft_dists[1].ids[1] = 1;
        draft_dists[1].pre_conf = 0.9f;
        const std::vector<int32_t> sdraft = {1, 2};
        std::mt19937 rng(12345u);
        const auto sres = ink::dspine2_verify_sampled(sdraft, draft_dists, target_probs, 50, rng);
        EXPECT_EQ(sres.accepted_count, 2);
        EXPECT_EQ(sres.bonus_token, 3);
        EXPECT_EQ(sres.new_pos, 53);
    });
