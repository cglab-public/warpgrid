#include "hy4_fitq2_fixture.hpp"

/** Returns the error text of `fn`, or an empty string when it does not throw. */
template <typename Fn>
static std::string hy4_fitq2_error(Fn&& fn) {
    try {
        fn();
    } catch (const std::exception& e) {
        return e.what();
    }
    return std::string();
}

#define EXPECT_HY4_OK(stmt) do { \
    const std::string _err = hy4_fitq2_error([&] { stmt; }); \
    if (!_err.empty()) fprintf(stderr, "threw: %s\n", _err.c_str()); \
    EXPECT_TRUE(_err.empty()); \
} while (0)

static void test_hy4_flash_fitq2_config_accepts_fitq2_quant_method() {
    const auto cfg = ink::Hy4FlashConfig::parse_json(json::parse(R"({
      "model_type": "hy_v4_flash",
      "quantization_config": {"quant_method": "fitq2", "format": "FITQ", "version": 2, "tile_order": "input_major"},
      "text_config": {"model_type": "hy_v4_flash"}
    })"));
    EXPECT_TRUE(cfg.quant_method == ink::Hy4FlashQuantMethod::Fitq2);
    EXPECT_EQ(cfg.fitq2_manifest_file, std::string("fitq_manifest.json"));
}

static void test_hy4_flash_fitq2_manifest_accepts_engram_group_fields() {
    const auto load = [](const std::string& extra) {
        hy4_fitq2_test::TinyArchive a("engram_fields");
        a.part("t.data", "U8", "2,48", std::vector<uint8_t>(96u, 0x88u));
        a.record("t", "\"kind\":\"exact\",\"shape\":[2,48],\"parts\":{\"data\":\"t.data\"},\"dtype\":\"U8\"" + extra);
        a.write();
        return ink::fitq2::Fitq2Manifest::load(a.path(), true);
    };
    ink::fitq2::Fitq2Manifest m;
    EXPECT_HY4_OK(m = load(",\"engram_quant\":\"int4_group128\",\"engram_group_size\":96"));
    EXPECT_EQ(m.tensors.at("t").engram_quant, std::string("int4_group128"));
    EXPECT_EQ(m.tensors.at("t").engram_group_size, 96u);
    EXPECT_TRUE(!hy4_fitq2_error([&] { load(",\"engram_group_size\":0"); }).empty());
    EXPECT_TRUE(!hy4_fitq2_error([&] { load(",\"engram_unknown\":1"); }).empty());
}

static void test_hy4_flash_fitq2_required_tensors_match_checkpoint() {
    using Form = ink::hy4_fitq2::TensorForm;
    const auto m = hy4_fitq2_test::checkpoint_manifest();
    std::vector<ink::hy4_fitq2::TensorSpec> specs;
    EXPECT_HY4_OK(specs = ink::hy4_fitq2::required_tensors(
                      hy4_fitq2_test::checkpoint_config(), hy4_fitq2_test::checkpoint_dfly_config()));
    EXPECT_EQ(specs.size(), static_cast<size_t>(43433));
    std::unordered_set<std::string> seen;
    for (const auto& s : specs) {
        const auto it = m.tensors.find(s.name);
        if (it == m.tensors.end()) fprintf(stderr, "not in checkpoint: %s\n", s.name.c_str());
        EXPECT_TRUE(it != m.tensors.end());
        EXPECT_TRUE(seen.insert(s.name).second);
        EXPECT_TRUE(s.shape == it->second.shape);
        const auto& r = it->second;
        const Form form = r.kind == ink::fitq2::Fitq2Kind::Packed      ? Form::Packed
                          : r.dtype == ink::fitq2::Fitq2Dtype::U8  ? Form::ExactU8
                          : r.dtype == ink::fitq2::Fitq2Dtype::I32 ? Form::ExactI32
                                                                    : Form::ExactFloat;
        EXPECT_TRUE(s.form == form);
    }
    EXPECT_EQ(ink::hy4_fitq2::expert_gate_up_name(7, 511), std::string("model.layers.7.mlp.experts.511.gate_up_proj.weight"));
    EXPECT_EQ(ink::hy4_fitq2::expert_down_name(41, 0), std::string("model.layers.41.mlp.experts.0.down_proj.weight"));
}

static void test_hy4_flash_fitq2_layout_rejects_wrong_geometry() {
    const auto cfg = hy4_fitq2_test::checkpoint_config();
    const auto dfly = hy4_fitq2_test::checkpoint_dfly_config();
    const auto good = hy4_fitq2_test::checkpoint_manifest();
    EXPECT_HY4_OK(ink::hy4_fitq2::validate_layout(good, cfg, dfly));

    const auto names_tensor = [&](const std::string& name, auto&& mutate) {
        auto m = good;
        mutate(m);
        return hy4_fitq2_error([&] { ink::hy4_fitq2::validate_layout(m, cfg, dfly); }).find(name) != std::string::npos;
    };
    const std::string expert = "model.layers.3.mlp.experts.17.gate_up_proj.weight";
    EXPECT_TRUE(names_tensor(expert, [&](auto& m) { m.tensors.erase(expert); }));
    EXPECT_TRUE(names_tensor(expert, [&](auto& m) { m.tensors.at(expert).shape = {1536, 1536}; }));
    const std::string o_proj = "model.layers.2.self_attn.o_proj.weight";
    EXPECT_TRUE(names_tensor(o_proj, [&](auto& m) { m.tensors.at(o_proj).shape = {3072, 8192}; }));
    EXPECT_TRUE(names_tensor(o_proj, [&](auto& m) { m.tensors.at(o_proj).sign_in = "fitq2.signs.b128.k8192"; }));
    EXPECT_TRUE(names_tensor(o_proj, [&](auto& m) { m.tensors.at(o_proj).sign_in = "absent"; }));
    const std::string norm = "model.dfly_layers.4.self_attn.kv_a_layernorm.weight";
    EXPECT_TRUE(names_tensor(norm, [&](auto& m) { m.tensors.at(norm).dtype = ink::fitq2::Fitq2Dtype::I32; }));

    auto no_dfly = good;
    for (auto it = no_dfly.tensors.begin(); it != no_dfly.tensors.end();) {
        it = it->first.rfind("model.dfly_layers.", 0u) == 0u ? no_dfly.tensors.erase(it) : std::next(it);
    }
    EXPECT_HY4_OK(ink::hy4_fitq2::validate_layout(no_dfly, cfg, ink::Hy4FlashDFlyConfig{}));
}

static void test_hy4_flash_fitq2_moe_layer_codes_per_layer() {
    const auto cfg = hy4_fitq2_test::checkpoint_config();
    auto m = hy4_fitq2_test::checkpoint_manifest();
    for (const int l : {1, 2, 17, 18, 22, 23, 41}) {
        ink::hy4_fitq2::MoeLayerCodes c;
        EXPECT_HY4_OK(c = ink::hy4_fitq2::moe_layer_codes(m, cfg, l));
        EXPECT_EQ(std::string(ink::fitq2::FITQ2_CODE_TABLE[c.gate_up].name), std::string("fq2p5"));
        const bool wide = l == 1 || (l >= 18 && l <= 22);
        EXPECT_EQ(std::string(ink::fitq2::FITQ2_CODE_TABLE[c.down].name), std::string(wide ? "fq3p5" : "fq3"));
    }
    EXPECT_TRUE(!hy4_fitq2_error([&] { ink::hy4_fitq2::moe_layer_codes(m, cfg, 0); }).empty());
    auto& odd = m.tensors.at("model.layers.2.mlp.experts.300.down_proj.weight");
    odd.code = "fq3p5";
    odd.code_id = ink::fitq2::lookup("fq3p5").code_id;
    EXPECT_TRUE(hy4_fitq2_error([&] { ink::hy4_fitq2::moe_layer_codes(m, cfg, 2); }).find("experts.300") != std::string::npos);
}

static void test_hy4_flash_fitq2_engram_table_geometry() {
    const auto cfg = hy4_fitq2_test::checkpoint_config();
    auto m = hy4_fitq2_test::checkpoint_manifest();
    const std::vector<std::pair<int, int64_t>> expected = {
        {1, 164994380}, {11, 164999008}, {21, 165004086}, {31, 165008942}};
    for (const auto& [layer, rows] : expected) {
        ink::hy4_fitq2::EngramTable t;
        EXPECT_HY4_OK(t = ink::hy4_fitq2::engram_table(m, cfg, layer));
        EXPECT_EQ(t.rows, rows);
        EXPECT_EQ(t.head_dim, 96);
        EXPECT_EQ(t.row_bytes, static_cast<size_t>(48));
        EXPECT_TRUE(m.tensors.count(t.qweight) == 1u && m.tensors.count(t.scales) == 1u && m.tensors.count(t.token_map) == 1u);
    }
    EXPECT_TRUE(!hy4_fitq2_error([&] { ink::hy4_fitq2::engram_table(m, cfg, 2); }).empty());
    const std::string q = "model.layers.1.engram_layer.multi_head_embedding.embedding.weight.qweight";
    m.tensors.at(q).engram_group_size = 128u;
    EXPECT_TRUE(hy4_fitq2_error([&] { ink::hy4_fitq2::engram_table(m, cfg, 1); }).find(q) != std::string::npos);
    m.tensors.at(q).engram_group_size = 96u;
    m.tensors.at(q).shape[0] -= 1;
    EXPECT_TRUE(hy4_fitq2_error([&] { ink::hy4_fitq2::engram_table(m, cfg, 1); }).find(q) != std::string::npos);
    m.tensors.at(q).shape = {164994380, 47};
    m.tensors.at(q).engram_group_size = 95u;
    auto odd = cfg;
    odd.engram_n_embed_per_ngram = 95 * odd.engram_n_head_per_ngram;
    EXPECT_EQ(odd.engram_head_dim(), 95);
    EXPECT_TRUE(hy4_fitq2_error([&] { ink::hy4_fitq2::engram_table(m, odd, 1); }).find(q) != std::string::npos);
    for (const int64_t bad : {int64_t{0}, int64_t{-5}, std::numeric_limits<int64_t>::max()}) {
        auto broken = cfg;
        broken.engram_layer_head_vocab_sizes.at(2).back().back() = bad;
        EXPECT_TRUE(!hy4_fitq2_error([&] { ink::hy4_fitq2::engram_rows(broken, 1); }).empty());
    }
}

static void test_hy4_flash_fitq2_engram_head_width_must_be_even() {
    auto cfg = hy4_fitq2_test::checkpoint_config();
    auto m = hy4_fitq2_test::checkpoint_manifest();
    const std::string q = "model.layers.1.engram_layer.multi_head_embedding.embedding.weight.qweight";
    const int odd = cfg.engram_head_dim() + 1;
    cfg.engram_n_embed_per_ngram += cfg.engram_n_embed_per_ngram / cfg.engram_head_dim();
    EXPECT_EQ(cfg.engram_head_dim(), odd);
    m.tensors.at(q).engram_group_size = static_cast<uint32_t>(odd);
    EXPECT_TRUE(hy4_fitq2_error([&] { ink::hy4_fitq2::engram_table(m, cfg, 1); }).find("even") != std::string::npos);
}

/** Both published checkpoints, FITQ 2.0 and INT4, have the same sizes. Only few writing slots of a FITQ 2.0 model draft. */
static void test_hy4_flash_cuda_limits() {
    auto int4 = ink::Hy4FlashConfig::parse_json(json::parse(R"({
      "model_type": "hy_v4_flash",
      "quantization_config": {"quant_method": "compressed-tensors", "format": "mixed-precision"},
      "vision_config": {"hidden_size": 1152, "out_hidden_size": 3072},
      "text_config": {
        "model_type": "hy_v4_flash", "hidden_size": 3072, "q_lora_rank": 1024, "intermediate_size": 13824, "hc_mult": 4, "n_routed_experts": 512, "num_experts_per_tok": 16,
        "n_shared_experts": 1, "moe_intermediate_size": 1536, "routed_expert_hidden_size": 1536, "qk_nope_head_dim": 192,
        "qk_rope_head_dim": 64, "v_head_dim": 256, "swa_qk_nope_head_dim": 192, "swa_qk_rope_head_dim": 64,
        "swa_v_head_dim": 256, "compressed_indexer_compress_ratio": 4, "compressed_indexer_num_attention_heads": 16,
        "engram_n_embed_per_ngram": 768, "engram_n_head_per_ngram": 8}
    })"));
    EXPECT_TRUE(int4.quant_method == ink::Hy4FlashQuantMethod::CompressedTensors);
    EXPECT_HY4_OK(ink::hy4_cuda::check_model_limits(int4));
    EXPECT_HY4_OK(ink::hy4_cuda::check_model_limits(hy4_fitq2_test::checkpoint_config()));
    const auto refused = [&](const std::string& name, auto&& mutate) {
        auto cfg = int4;
        mutate(cfg);
        return hy4_fitq2_error([&] { ink::hy4_cuda::check_model_limits(cfg); }).find(name) != std::string::npos;
    };
    EXPECT_TRUE(refused("n_routed_experts", [](auto& c) { c.n_routed_experts = 1025; }));
    EXPECT_TRUE(refused("num_experts_per_tok", [](auto& c) { c.num_experts_per_tok = 17; }));
    EXPECT_TRUE(refused("n_shared_experts", [](auto& c) { c.n_shared_experts = 2; }));
    EXPECT_TRUE(refused("routed_expert_hidden_size", [](auto& c) { c.routed_expert_hidden_size = 16385; }));
    EXPECT_TRUE(refused("moe_intermediate_size", [](auto& c) { c.moe_intermediate_size = 16385; }));
    EXPECT_TRUE(refused("qk_nope_head_dim", [](auto& c) { c.qk_nope_head_dim = c.swa_qk_nope_head_dim = 257; }));
    EXPECT_TRUE(refused("compress_ratio", [](auto& c) { c.compressed_indexer_compress_ratio = 32; }));
    EXPECT_TRUE(refused("indexer_num_attention_heads", [](auto& c) { c.compressed_indexer_num_attention_heads = 17; }));
    EXPECT_TRUE(refused("indexer_head_dim", [](auto& c) { c.compressed_indexer_head_dim = 129; }));
    EXPECT_TRUE(refused("indexer_head_dim must be a multiple of 8", [](auto& c) { c.compressed_indexer_head_dim = 124; }));
    EXPECT_TRUE(refused("indexer_candidate_topk", [](auto& c) { c.compressed_indexer_candidate_topk = 2049; }));
    EXPECT_TRUE(refused("candidate_topk must be a multiple", [](auto& c) { c.compressed_indexer_candidate_topk = 2046; }));
    EXPECT_TRUE(refused("hidden_size", [](auto& c) { c.hidden_size = 8200; }));
    EXPECT_TRUE(refused("hidden_size must be a multiple of 16", [](auto& c) { c.hidden_size = 3080; }));
    EXPECT_TRUE(refused("q_lora_rank must be a multiple of 16", [](auto& c) { c.q_lora_rank = 1032; }));
    EXPECT_TRUE(refused("hc_mult", [](auto& c) { c.hc_mult = 8; }));
    EXPECT_TRUE(refused("sliding-window", [](auto& c) { c.swa_qk_nope_head_dim = 128; }));
    EXPECT_TRUE(refused("sliding-window", [](auto& c) { c.swa_v_head_dim = 128; }));
    EXPECT_TRUE(refused("Engram head width", [](auto& c) { c.engram_n_embed_per_ngram = 8 * 385; }));
    EXPECT_EQ(ink::hy4_cuda::fitq2_draft_k(1, 3), 3);
    EXPECT_EQ(ink::hy4_cuda::fitq2_draft_k(1, 5), 5);
    EXPECT_EQ(ink::hy4_cuda::fitq2_draft_k(2, 5), 5);
    EXPECT_EQ(ink::hy4_cuda::fitq2_draft_k(3, 5), 5);
    EXPECT_EQ(ink::hy4_cuda::fitq2_draft_k(4, 4), 4);
    EXPECT_EQ(ink::hy4_cuda::fitq2_draft_k(4, 5), 5);
    EXPECT_EQ(ink::hy4_cuda::fitq2_draft_k(4, 8), 7);
    EXPECT_EQ(ink::hy4_cuda::fitq2_draft_k(8, 5), 3);
    EXPECT_EQ(ink::hy4_cuda::fitq2_draft_k(1, 0), 0);
    EXPECT_EQ(ink::hy4_cuda::fitq2_draft_k(0, 3), 0);
}

static void test_hy4_flash_fitq2_shard_payload_must_match_the_manifest() {
    const auto m = hy4_fitq2_test::checkpoint_manifest();
    const auto& record = m.tensors.at("model.norm.weight");
    TensorMeta good;
    good.dtype = ink::hy4_fitq2::exact_dtype_name(record.dtype);
    good.shape = record.shape;
    good.nbytes = ink::hy4_fitq2::record_payload_bytes(record);
    EXPECT_HY4_OK(ink::hy4_fitq2::check_exact_payload(record, good));
    const auto rejected = [&](auto&& mutate) {
        TensorMeta bad = good;
        mutate(bad);
        return hy4_fitq2_error([&] { ink::hy4_fitq2::check_exact_payload(record, bad); }).find("model.norm.weight") != std::string::npos;
    };
    EXPECT_TRUE(rejected([](auto& t) { t.shape = {1}; }));
    EXPECT_TRUE(rejected([](auto& t) { t.nbytes = 2u; }));
    EXPECT_TRUE(rejected([](auto& t) { t.dtype = "F16"; }));
}

static void test_hy4_flash_fitq2_engram_row_decode_matches_checkpoint() {
    const uint8_t q[48] = {
        0x92, 0xA6, 0x43, 0x1C, 0x76, 0xB1, 0x87, 0x84, 0x88, 0x59, 0x5B, 0x86, 0x65, 0xA3, 0x5B, 0x53,
        0x46, 0xBD, 0xDB, 0x39, 0xE8, 0x97, 0x1B, 0x97, 0xA7, 0x49, 0xC7, 0xAA, 0xB7, 0x5D, 0xA7, 0xAC,
        0xA5, 0x7B, 0x52, 0x44, 0x94, 0x76, 0x8B, 0x95, 0x38, 0x95, 0x78, 0x5C, 0x88, 0x66, 0x4A, 0x99};
    const uint16_t source_bf16[96] = {
        0xBFE6, 0x3EBE, 0xBEEC, 0x3F34, 0xBFBF, 0xBF81, 0x3FA4, 0xBFFA, 0xBEFC, 0xBE67, 0xC000, 0x3F61,
        0xBE8F, 0xBBC2, 0xBF87, 0x3DC9, 0xBDB5, 0xBDE8, 0x3EBE, 0xBF3D, 0x3F55, 0xBF7E, 0xBF36, 0x3DDB,
        0xBF76, 0xBF11, 0xBFC3, 0x3EF5, 0x3F72, 0xBF56, 0xBFB7, 0xBF73, 0xBF26, 0xBF8D, 0x3FAF, 0x3F52,
        0x3F4D, 0x3FC5, 0x3EDB, 0xBFB9, 0x3C93, 0x3FCB, 0xBE68, 0x3EA3, 0x3F5F, 0xC001, 0xBEC3, 0x3EDB,
        0xBE9B, 0x3EE6, 0x3E4D, 0xBF8D, 0xBE8D, 0x3F94, 0x3F12, 0x3F25, 0xBED6, 0x3F49, 0x3FC1, 0xBF3B,
        0xBE28, 0x3F09, 0x3F9F, 0x3EE8, 0xBF72, 0x3F27, 0x3F70, 0xBE4E, 0xBFCE, 0xBF59, 0xBF8B, 0xBF98,
        0xBF9D, 0x3E55, 0xBF37, 0xBEA8, 0x3F6A, 0x3B27, 0xBF46, 0x3E74, 0xBD9C, 0xBFC1, 0xBF79, 0x3ED5,
        0x3DD4, 0xBE44, 0x3F92, 0xBF55, 0xBDAB, 0x3C2F, 0xBF12, 0xBEE0, 0x3F04, 0xBFA2, 0x3E22, 0x3E98};
    const uint16_t scale_bits = 0x349B;
    const float scale = 0.287841796875f;
    std::vector<float> row(97u, -99.0f);
    EXPECT_HY4_OK(ink::hy4_fitq2::decode_engram_row(q, scale_bits, 96, row.data()));
    EXPECT_EQ(row[0], -6.0f * scale);
    EXPECT_EQ(row[1], 1.0f * scale);
    EXPECT_EQ(row[96], -99.0f);
    for (size_t i = 0; i < 96u; ++i) {
        EXPECT_TRUE(std::fabs(row[i] - ink::fitq2::bf16_to_f32(source_bf16[i])) <= 0.501f * scale);
    }
}

static void test_hy4_flash_fitq2_weight_bytes_match_checkpoint() {
    ink::hy4_fitq2::WeightBytes b;
    EXPECT_HY4_OK(b = ink::hy4_fitq2::count_weight_bytes(hy4_fitq2_test::checkpoint_manifest()));
    EXPECT_EQ(b.experts, static_cast<size_t>(50172788736ull));
    EXPECT_EQ(b.engram_tables, static_cast<size_t>(33000320800ull));
    EXPECT_EQ(b.embed, static_cast<size_t>(742391808ull));
    EXPECT_EQ(b.lm_head, static_cast<size_t>(278638592ull));
    EXPECT_EQ(b.dfly, static_cast<size_t>(535473360ull));
    EXPECT_EQ(b.vision, static_cast<size_t>(933258720ull));
    EXPECT_EQ(b.total(), static_cast<size_t>(89734883684ull));
    const auto manifest = hy4_fitq2_test::checkpoint_manifest();
    size_t two_layers = 0u;
    for (const auto& [name, record] : manifest.tensors) {
        if (name.rfind("model.layers.40.", 0u) == 0u || name.rfind("model.layers.41.", 0u) == 0u) {
            two_layers += ink::hy4_fitq2::record_payload_bytes(record);
        }
    }
    EXPECT_TRUE(two_layers > 0u);
    EXPECT_EQ(ink::hy4_fitq2::count_weight_bytes(manifest, 40).total(), b.total() - two_layers);
}

static void test_hy4_flash_fitq2_memory_plan_four_slots_256k() {
    ink::hy4_fitq2::WeightBytes w;
    w.experts = 50172788736ull;
    w.engram_tables = 33000320800ull;
    w.dfly = 535473360ull;
    w.vision = 933258720ull;
    w.other = 5093042068ull;
    ink::hy4_fitq2::MemoryRequest rq;
    rq.kv_bytes_per_slot = hy4_fitq2_test::checkpoint_config().kv_cache_bytes_per_slot(262144, 1024, true);
    EXPECT_EQ(rq.kv_bytes_per_slot, static_cast<size_t>(2094858240ull));
    rq.slots = 4;
    rq.scratch_bytes = 2ull << 30;
    rq.widened_bytes = 1130364928ull;
    rq.load_staging_bytes = 3ull << 30;
    rq.usable_bytes = 121ull << 30;
    ink::hy4_fitq2::MemoryPlan p;
    EXPECT_HY4_OK(p = ink::hy4_fitq2::plan_memory(w, rq));
    EXPECT_EQ(p.weights, static_cast<size_t>(89734883684ull + 1130364928ull));
    EXPECT_EQ(p.kv, static_cast<size_t>(8379432960ull));
    EXPECT_EQ(p.scratch, rq.scratch_bytes);
    EXPECT_EQ(p.resident, p.weights + p.kv + p.scratch);
    EXPECT_EQ(p.load_peak, p.resident + rq.load_staging_bytes);
    EXPECT_EQ(p.headroom(), rq.usable_bytes - p.resident);
    EXPECT_TRUE(p.fits());

    rq.load_vision = false;
    EXPECT_EQ(ink::hy4_fitq2::plan_memory(w, rq).weights, p.weights - w.vision);
    rq.load_vision = true;
    rq.load_dfly = false;
    EXPECT_EQ(ink::hy4_fitq2::plan_memory(w, rq).weights, p.weights - w.dfly);
    rq.load_dfly = true;

    rq.kv_bytes_per_slot = 42ull * 262144ull * 1152ull;
    EXPECT_TRUE(!ink::hy4_fitq2::plan_memory(w, rq).fits());
    EXPECT_EQ(ink::hy4_fitq2::plan_memory(w, rq).headroom(), static_cast<size_t>(0));
    rq.kv_bytes_per_slot = std::numeric_limits<size_t>::max() / 2u;
    EXPECT_TRUE(!hy4_fitq2_error([&] { ink::hy4_fitq2::plan_memory(w, rq); }).empty());
    rq.kv_bytes_per_slot = 0u;
    w.experts = std::numeric_limits<size_t>::max() - 1000u;
    EXPECT_TRUE(!hy4_fitq2_error([&] { ink::hy4_fitq2::plan_memory(w, rq); }).empty());
}

static void test_hy4_flash_fitq2_packed_tensor_reads_as_f32() {
    hy4_fitq2_test::TinyArchive a("read_packed");
    a.packed("w", "fq5", 448, 512, a.signs(512), 0.01f, 0.04f);
    a.write();
    ink::fitq2::Fitq2ModelArchive archive;
    archive.open(a.path());
    const auto expected = hy4_fitq2_test::reference_weight(archive, "w");
    std::vector<float> got;
    EXPECT_HY4_OK(ink::hy4_fitq2::read_packed_as_f32(archive, "w", got));
    EXPECT_EQ(got.size(), expected.size());
    for (size_t i = 0; i < got.size(); ++i) EXPECT_TRUE(std::fabs(got[i] - expected[i]) <= 1e-6f);
}

static void test_hy4_flash_fitq2_partial_sign_words_are_required() {
    const auto code = ink::fitq2::lookup("fq4");
    const std::vector<uint8_t> streams(ink::fitq2::packed_stream_bytes(code, 16u, 48u), 0x5au);
    const std::vector<float> scales(16u, 1.0f);
    const std::vector<uint32_t> signs = {0u, 0xffffu};
    std::vector<float> plain(16u * 48u), flipped(16u * 48u);
    const auto read = [&](const uint32_t* words, size_t count, std::vector<float>& out) {
        ink::fitq2::reconstruct_unrotated_f32(
            code, streams.data(), streams.size(), scales.data(), 16u, 16u, 48u, 16u, words, count, 1u, nullptr, 0u,
            out.data(), out.size(), code.unit_f32());
    };
    const std::vector<uint32_t> none = {0u, 0u};
    EXPECT_HY4_OK(read(none.data(), 2u, plain));
    EXPECT_HY4_OK(read(signs.data(), 2u, flipped));
    for (size_t i = 0; i < plain.size(); ++i) {
        EXPECT_EQ(flipped[i], i % 48u >= 32u ? -plain[i] : plain[i]);
    }
    EXPECT_TRUE(!hy4_fitq2_error([&] { read(signs.data(), 1u, flipped); }).empty());
}

static void test_hy4_flash_fitq2_tensors_read_as_bf16() {
    hy4_fitq2_test::TinyArchive a("read_bf16");
    const std::string sign = a.signs(512);
    a.packed("decoder", "fq5", 448, 512, sign, 0.01f, 0.04f);
    a.packed("dfly", "fq4", 448, 512, sign, 0.01f, 0.04f);
    const std::vector<uint16_t> raw = {0x3F80, 0xBF80, 0x0000, 0x4120, 0x3E22, 0xBFA2};
    a.part("exact.data", "BF16", "2,3", raw);
    a.record("exact", "\"kind\":\"exact\",\"shape\":[2,3],\"parts\":{\"data\":\"exact.data\"},\"dtype\":\"BF16\"");
    a.write();
    ink::fitq2::Fitq2ModelArchive archive;
    archive.open(a.path());
    std::vector<uint16_t> got;
    for (const char* name : {"decoder", "dfly"}) {
        const auto expected = hy4_fitq2_test::reference_weight(archive, name);
        EXPECT_HY4_OK(ink::hy4_fitq2::read_tensor_as_bf16(archive, name, got));
        EXPECT_EQ(got.size(), expected.size());
        for (size_t i = 0; i < got.size(); ++i) {
            const float tol = std::fabs(expected[i]) / 256.0f + 1e-6f;
            EXPECT_TRUE(std::fabs(ink::fitq2::bf16_to_f32(got[i]) - expected[i]) <= tol);
        }
    }
    EXPECT_HY4_OK(ink::hy4_fitq2::read_tensor_as_bf16(archive, "exact", got));
    EXPECT_TRUE(got == raw);
    EXPECT_TRUE(!hy4_fitq2_error([&] { ink::hy4_fitq2::read_tensor_as_bf16(archive, sign, got); }).empty());
}

static void test_hy4_flash_fitq2_moe_layer_packs_from_archive() {
    hy4_fitq2_test::TinyArchive a("pack_moe");
    hy4_fitq2_test::write_moe_layer(a, 3, 128, "fq3p5", 0.02f, 0.05f);
    ink::fitq2::Fitq2ModelArchive archive;
    archive.open(a.path());
    const auto cfg = hy4_fitq2_test::tiny_moe_config(3, 128);
    ink::Qwen4FitqPackedLayerExperts out;
    EXPECT_HY4_OK(ink::hy4_fitq2::pack_moe_layer(archive, cfg, 1, out));
    EXPECT_EQ(out.descs.size(), static_cast<size_t>(3));
    EXPECT_EQ(out.gu_srow.size(), static_cast<size_t>(3 * 256));
    EXPECT_EQ(out.dn_srow.size(), static_cast<size_t>(3 * 128));
    for (int e = 0; e < 3; ++e) {
        const std::string p = "model.layers.1.mlp.experts." + std::to_string(e) + ".";
        const auto& d = out.descs[static_cast<size_t>(e)];
        EXPECT_EQ(std::string(ink::fitq2::FITQ2_CODE_TABLE[d.gu_code_id].name), std::string("fq2p5"));
        EXPECT_EQ(std::string(ink::fitq2::FITQ2_CODE_TABLE[d.dn_code_id].name), std::string("fq3p5"));
        for (const bool gate_up : {true, false}) {
            const std::string name = p + (gate_up ? "gate_up_proj.weight" : "down_proj.weight");
            std::vector<uint32_t> streams(archive.part_bytes(name, "streams") / 4u);
            archive.read_part(name, "streams", streams.data(), streams.size() * 4u);
            const auto& bank = gate_up ? out.gu_streams : out.dn_streams;
            const size_t off = gate_up ? d.gu_streams_off : d.dn_streams_off;
            EXPECT_TRUE(off + streams.size() <= bank.size());
            EXPECT_TRUE(std::equal(streams.begin(), streams.end(), bank.begin() + static_cast<std::ptrdiff_t>(off)));
        }
    }
    EXPECT_TRUE(!hy4_fitq2_error([&] { ink::hy4_fitq2::pack_moe_layer(archive, cfg, 2, out); }).empty());
}

#undef EXPECT_HY4_OK
