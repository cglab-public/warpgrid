/** Sizes the Metal engine cannot run are refused at load, and the released sizes and exact limits are accepted. */
static void test_hy4_flash_metal_rejects_unsupported_sizes() {
    using Text = ink::Hy4FlashConfig;
    using Draft = ink::Hy4FlashDFlyConfig;
    using Vision = ink::hy4_vision::VisionConfig;
    const auto refused = [](const auto& check, const std::string& rule) {
        try {
            check();
        } catch (const std::runtime_error& e) {
            return std::string(e.what()).find(rule) != std::string::npos;
        }
        return false;
    };
    const auto text = [](void (*edit)(Text&, Draft&)) {
        Text cfg;
        Draft draft;
        draft.num_hidden_layers = 2;
        edit(cfg, draft);
        return [cfg, draft] { ink::hy4_metal::check_text_geometry(cfg, draft); };
    };
    const auto vision = [](void (*edit)(Vision&)) {
        Vision cfg;
        cfg.out_hidden = 3072;
        edit(cfg);
        return [cfg] { ink::hy4_metal::check_vision_geometry(cfg, 3072); };
    };
    text([](Text&, Draft&) {})();
    text([](Text& c, Draft&) { c.n_routed_experts = 1024; c.num_experts_per_tok = 32; c.compressed_indexer_compress_ratio = 16; })();
    text([](Text& c, Draft& d) { c.n_shared_experts = 9; d.intermediate_size = c.intermediate_size; })();
    text([](Text& c, Draft& d) { d.num_hidden_layers = 0; d.intermediate_size = c.intermediate_size + 128; })();
    vision([](Vision&) {})();

    EXPECT_TRUE(refused(text([](Text& c, Draft&) { c.hidden_size = 4224; }), "hidden_size <= 4096"));
    EXPECT_TRUE(refused(text([](Text& c, Draft&) { c.hc_mult = 5; }), "residual streams"));
    EXPECT_TRUE(refused(text([](Text& c, Draft&) { c.swa_v_head_dim = 128; }), "the same head sizes"));
    EXPECT_TRUE(refused(text([](Text& c, Draft&) { c.swa_qk_nope_head_dim = 128; }), "the same head sizes"));
    EXPECT_TRUE(refused(text([](Text& c, Draft&) { c.qk_nope_head_dim = c.swa_qk_nope_head_dim = 160; }), "steps of 64"));
    EXPECT_TRUE(refused(text([](Text& c, Draft&) { c.qk_nope_head_dim = c.swa_qk_nope_head_dim = 1024; }), "query heads"));
    EXPECT_TRUE(refused(text([](Text& c, Draft&) { c.intermediate_size = 131200; }), "131072 values"));
    EXPECT_TRUE(refused(text([](Text& c, Draft&) { c.engram_n_embed_per_ngram = 1024; }), "Engram"));
    EXPECT_TRUE(refused(text([](Text& c, Draft&) { c.engram_layer_ids.push_back(40); }), "Engram"));
    EXPECT_TRUE(refused(text([](Text&, Draft& d) { d.target_index_topk = 4096; }), "target_index_topk"));
    EXPECT_TRUE(refused(text([](Text&, Draft& d) { d.enable_logit_correction = true; d.logit_correction_rank = 130; }), "a rank in steps of 4"));
    EXPECT_TRUE(refused(text([](Text& c, Draft&) { c.q_lora_rank = 20480; }), "q_lora_rank"));
    EXPECT_TRUE(refused(text([](Text& c, Draft&) { c.n_routed_experts = 1025; }), "n_routed_experts <= 1024"));
    EXPECT_TRUE(refused(text([](Text& c, Draft&) { c.num_experts_per_tok = 33; }), "num_experts_per_tok <= 32"));
    EXPECT_TRUE(refused(text([](Text& c, Draft&) { c.moe_intermediate_size = 1500; }), "expert sizes"));
    EXPECT_TRUE(refused(text([](Text& c, Draft&) { c.n_shared_experts = 10; }), "shared experts"));
    EXPECT_TRUE(refused(text([](Text& c, Draft&) { c.compressed_indexer_compress_ratio = 32; }), "compress_ratio <= 16"));
    EXPECT_TRUE(refused(text([](Text& c, Draft&) { c.compressed_indexer_num_attention_heads = 17; }), "1 to 16"));
    EXPECT_TRUE(refused(text([](Text& c, Draft&) { c.compressed_indexer_candidate_topk = 2050; }), "whole groups"));
    EXPECT_TRUE(refused(text([](Text& c, Draft& d) { d.intermediate_size = c.intermediate_size + 128; }), "a draft intermediate_size"));
    EXPECT_TRUE(refused(vision([](Vision& c) { c.out_hidden = 4096; }), "width of the text model"));
    EXPECT_TRUE(refused(vision([](Vision& c) { c.hidden = 512; c.heads = 8; }), "merged tower width"));
    EXPECT_TRUE(refused(vision([](Vision& c) { c.heads = 8; }), "vision heads"));
}

/** Metal drafting caps width so all active slots fit in one packed 32-row verify pass. */
static void test_hy4_flash_metal_batch_draft_k_skips_multi_slot() {
    EXPECT_EQ(ink::hy4_metal::batch_draft_k(1, 3), 3);
    EXPECT_EQ(ink::hy4_metal::batch_draft_k(1, 5), 5);
    EXPECT_EQ(ink::hy4_metal::batch_draft_k(1, 40), 31);
    EXPECT_EQ(ink::hy4_metal::batch_draft_k(2, 4), 4);
    EXPECT_EQ(ink::hy4_metal::batch_draft_k(2, 20), 15);
    EXPECT_EQ(ink::hy4_metal::batch_draft_k(4, 4), 4);
    EXPECT_EQ(ink::hy4_metal::batch_draft_k(4, 5), 5);
    EXPECT_EQ(ink::hy4_metal::batch_draft_k(4, 10), 7);
    EXPECT_EQ(ink::hy4_metal::batch_draft_k(8, 5), 3);
    EXPECT_EQ(ink::hy4_metal::batch_draft_k(0, 3), 0);
    EXPECT_EQ(ink::hy4_metal::batch_draft_k(1, 0), 0);
    const std::vector<int> seq_b = {1, 2, 4, 2, 1, 3, 1};
    const std::vector<int> want = {4, 4, 4, 4, 4, 4, 4};
    for (size_t i = 0; i < seq_b.size(); ++i) {
        EXPECT_EQ(ink::hy4_metal::batch_draft_k(seq_b[i], 4), want[i]);
    }
}
