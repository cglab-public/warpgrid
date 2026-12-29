namespace pap_ace_tests {
using namespace ink;

static Tokenizer make_pap_ace_tokenizer() {
    Tokenizer tok;
    std::vector<std::string> vocab(128);
    for (int i = 0; i < 128; ++i) {
        if (i == 120) vocab[i] = "<think>";
        else if (i == 121) vocab[i] = "</think>";
        else if (i >= 32 && i < 127) vocab[i] = std::string(1, static_cast<char>(i));
        else if (i == 10) vocab[i] = "\n";
        else if (i == 1) vocab[i] = "<|bos|>";
        else if (i == 2) vocab[i] = "<|endoftext|>";
        else if (i == 3) vocab[i] = "<|im_end|>";
        else if (i == 4) vocab[i] = "<|im_start|>";
        else vocab[i] = "<t" + std::to_string(i) + ">";
    }
    tok.load_from_vocab(vocab, nullptr, {}, true);
    tok.bos_id = 1;
    tok.eos_id = 2;
    tok.end_message_id = 3;
    tok.set_chat_template(Tokenizer::ChatTemplate::ChatML);
    tok.thinking_id = 120;
    tok.thinking_end_id = 121;
    return tok;
}

static void test_pap_ace_config_parsing_and_defaults() {
    PapAceConfig def;
    EXPECT_TRUE(!def.enabled);
    EXPECT_EQ(def.interval, 64);
    EXPECT_TRUE(std::abs(def.ce_threshold - 0.20f) < 1e-6f);
    EXPECT_EQ(def.max_probe_tokens, 64);
    EXPECT_EQ(def.top_k_dist, 20);
    EXPECT_TRUE(!def.require_stop);

    {
        json::Value req = json::parse(R"({"model":"x","messages":[]})");
        PapAceConfig cfg = parse_pap_ace_config(req, def);
        EXPECT_TRUE(!cfg.enabled);
        EXPECT_EQ(cfg.interval, 64);
    }
    {
        json::Value req = json::parse(R"({"pap_ace":true})");
        PapAceConfig cfg = parse_pap_ace_config(req, def);
        EXPECT_TRUE(cfg.enabled);
        EXPECT_EQ(cfg.interval, 64);
        EXPECT_TRUE(std::abs(cfg.ce_threshold - 0.20f) < 1e-6f);
    }
    {
        PapAceConfig srv_on = def;
        srv_on.enabled = true;
        srv_on.interval = 32;
        json::Value req = json::parse(R"({"pap_ace":false})");
        PapAceConfig cfg = parse_pap_ace_config(req, srv_on);
        EXPECT_TRUE(!cfg.enabled);
    }
    {
        json::Value req = json::parse(
            R"({"pap_ace":{"enabled":true,"interval":16,"ce_threshold":0.15,"max_probe_tokens":48,"top_k_dist":10,"require_stop":false}})");
        PapAceConfig cfg = parse_pap_ace_config(req, def);
        EXPECT_TRUE(cfg.enabled);
        EXPECT_EQ(cfg.interval, 16);
        EXPECT_TRUE(std::abs(cfg.ce_threshold - 0.15f) < 1e-6f);
        EXPECT_EQ(cfg.max_probe_tokens, 48);
        EXPECT_EQ(cfg.top_k_dist, 10);
        EXPECT_TRUE(!cfg.require_stop);
    }
    {
        json::Value req = json::parse(
            R"({"pap_ace":{"interval":0,"ce_threshold":-2.0,"max_probe_tokens":99999,"top_k_dist":999}})");
        PapAceConfig cfg = parse_pap_ace_config(req, def);
        EXPECT_TRUE(cfg.enabled);
        EXPECT_EQ(cfg.interval, 1);
        EXPECT_TRUE(cfg.ce_threshold >= 0.0f);
        EXPECT_EQ(cfg.max_probe_tokens, 1024);
        EXPECT_EQ(cfg.top_k_dist, PapAceTokenDist::kMaxTopK);
    }
}

static void test_pap_ace_top_k_dist_and_cross_entropy() {
    {
        float logits[4] = {100.0f, -100.0f, -100.0f, -100.0f};
        PapAceTokenDist p = pap_ace_extract_top_k_dist(logits, 4, 20);
        EXPECT_EQ(p.argmax_id, 0);
        EXPECT_EQ(p.count, 4);
        EXPECT_TRUE(std::abs(p.probs[0] - 1.0f) < 1e-5f);
        double ce = pap_ace_token_cross_entropy(p, p);
        EXPECT_TRUE(ce < 1e-4);
    }
    {
        float logits[2] = {0.0f, 0.0f};
        PapAceTokenDist p = pap_ace_extract_top_k_dist(logits, 2, 20);
        double ce = pap_ace_token_cross_entropy(p, p);
        EXPECT_TRUE(std::abs(ce - std::log(2.0)) < 1e-4);
    }
    {
        float logits[2] = {std::log(0.96f / 0.04f), 0.0f};
        PapAceTokenDist p = pap_ace_extract_top_k_dist(logits, 2, 20);
        double ce = pap_ace_token_cross_entropy(p, p);
        double expected = -(0.96 * std::log(0.96) + 0.04 * std::log(0.04));
        EXPECT_TRUE(std::abs(ce - expected) < 1e-3);
        EXPECT_TRUE(ce <= 0.20);
    }
    {
        float lp[2] = {std::log(0.95f / 0.05f), 0.0f};
        float lq[2] = {std::log(0.60f / 0.40f), 0.0f};
        PapAceTokenDist p = pap_ace_extract_top_k_dist(lp, 2, 20);
        PapAceTokenDist q = pap_ace_extract_top_k_dist(lq, 2, 20);
        double ce = pap_ace_token_cross_entropy(p, q);
        double expected = -(0.95 * std::log(0.60) + 0.05 * std::log(0.40));
        EXPECT_TRUE(std::abs(ce - expected) < 1e-3);
        EXPECT_TRUE(ce > 0.20);
    }
    {
        std::vector<float> lp(30, -10.0f);
        std::vector<float> lq(30, -10.0f);
        lp[0] = 5.0f;
        lp[25] = 4.0f;
        for (int i = 0; i < 20; ++i) lq[i] = 2.0f - 0.05f * static_cast<float>(i);
        PapAceTokenDist p = pap_ace_extract_top_k_dist(lp.data(), 30, 20);
        PapAceTokenDist q = pap_ace_extract_top_k_dist(lq.data(), 30, 20);
        double ce = pap_ace_token_cross_entropy(p, q);
        EXPECT_TRUE(std::isfinite(ce));
        EXPECT_TRUE(ce > 0.0);
    }
    {
        const float neg_inf = -std::numeric_limits<float>::infinity();
        const float nan_v = std::numeric_limits<float>::quiet_NaN();
        float logits[4] = {neg_inf, 2.0f, nan_v, 0.0f};
        PapAceTokenDist p = pap_ace_extract_top_k_dist(logits, 4, 20);
        EXPECT_EQ(p.argmax_id, 1);
        EXPECT_TRUE(std::isfinite(pap_ace_token_cross_entropy(p, p)));
    }
    {
        float l1[2] = {10.0f, 0.0f};
        float l2[2] = {0.0f, 0.0f};
        PapAceTokenDist d1 = pap_ace_extract_top_k_dist(l1, 2, 20);
        PapAceTokenDist d2 = pap_ace_extract_top_k_dist(l2, 2, 20);
        std::vector<PapAceTokenDist> s1 = {d1, d2};
        std::vector<PapAceTokenDist> s2 = {d1};
        EXPECT_TRUE(std::isinf(pap_ace_mean_cross_entropy(s1, s2)));
        EXPECT_TRUE(std::isinf(pap_ace_mean_cross_entropy({}, {})));
        double mean_ce = pap_ace_mean_cross_entropy(s1, s1);
        double expected = 0.5 * (pap_ace_token_cross_entropy(d1, d1) + pap_ace_token_cross_entropy(d2, d2));
        EXPECT_TRUE(std::abs(mean_ce - expected) < 1e-6);
    }
}

static void test_pap_ace_tracker_lifecycle_and_gating() {
    PapAceConfig cfg;
    cfg.enabled = true;
    cfg.interval = 4;
    cfg.ce_threshold = 0.20f;
    cfg.max_probe_tokens = 16;
    cfg.require_stop = true;

    PapAceTracker tr;
    tr.configure(cfg, 120, 121, false);
    EXPECT_TRUE(!tr.should_probe());

    tr.on_token(120);
    for (int i = 0; i < 3; ++i) {
        tr.on_token('a');
        EXPECT_TRUE(!tr.should_probe());
    }
    tr.on_token('a');
    EXPECT_TRUE(tr.should_probe());

    float sharp_a[4] = {20.0f, 0.0f, 0.0f, 0.0f};
    float flat[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    PapAceTokenDist d_sharp = pap_ace_extract_top_k_dist(sharp_a, 4, 20);
    PapAceTokenDist d_flat = pap_ace_extract_top_k_dist(flat, 4, 20);

    PapAceProbeResult p1;
    p1.tokens = {'X', 3};
    p1.dists = {d_sharp, d_sharp};
    p1.hit_stop = true;
    EXPECT_TRUE(!tr.evaluate_probe(p1));
    EXPECT_EQ(tr.probes_run, 1);
    EXPECT_TRUE(!tr.triggered);

    for (int i = 0; i < 5; ++i) tr.on_token('b');
    EXPECT_TRUE(tr.should_probe());

    PapAceProbeResult p_diff;
    p_diff.tokens = {'Y', 3};
    p_diff.dists = {d_sharp, d_sharp};
    p_diff.hit_stop = true;
    EXPECT_TRUE(!tr.evaluate_probe(p_diff));
    EXPECT_EQ(tr.probes_run, 2);

    for (int i = 0; i < 4; ++i) tr.on_token('c');
    EXPECT_TRUE(tr.should_probe());

    PapAceProbeResult p_high_ce;
    p_high_ce.tokens = {'Y', 3};
    p_high_ce.dists = {d_flat, d_flat};
    p_high_ce.hit_stop = true;
    EXPECT_TRUE(!tr.evaluate_probe(p_high_ce));
    EXPECT_TRUE(tr.last_mean_ce > 0.20);

    for (int i = 0; i < 4; ++i) tr.on_token('d');
    EXPECT_TRUE(tr.should_probe());

    PapAceProbeResult p_incomplete;
    p_incomplete.tokens = {'Y', 3};
    p_incomplete.dists = {d_sharp, d_sharp};
    p_incomplete.hit_stop = false;
    EXPECT_TRUE(!tr.evaluate_probe(p_incomplete));

    for (int i = 0; i < 4; ++i) tr.on_token('e');
    EXPECT_TRUE(tr.should_probe());
    EXPECT_TRUE(!tr.evaluate_probe(p1));

    for (int i = 0; i < 4; ++i) tr.on_token('f');
    EXPECT_TRUE(tr.should_probe());
    EXPECT_TRUE(tr.evaluate_probe(p1));
    EXPECT_TRUE(tr.triggered);
    EXPECT_TRUE(tr.last_mean_ce <= 0.20);
    EXPECT_TRUE(!tr.should_probe());
}

struct MockPapAceModel {
    openai_sampling_parity_tests::MockCfg cfg;
    int max_slots = 4;
    int max_seq_len = 2048;
    int max_batch_tokens = 1024;
    int num_kv_blocks = 128;
    int num_snapshots = 8;
    int draft_k = 0;
    int tp_size = 1;
    std::string dflash2_dir;

    struct SlotState {
        int think_emitted = 0;
        bool in_action = false;
        int action_step = 0;
    };
    std::vector<SlotState> slot_state = std::vector<SlotState>(8);
    std::vector<SlotState> saved_snaps = std::vector<SlotState>(8);
    int total_think_tokens = 24;
    bool high_entropy_probes = false;
    bool fail_next_restore = false;
    int probe_call_count = 0;
    int snapshot_saves = 0;
    int snapshot_restores = 0;
    std::vector<int32_t> action_tokens = {'O', 'K', 3};

    std::string backend_name() const { return "mock-pap-ace"; }
    bool has_vision() const { return false; }
    int max_dspark_slots() const { return 0; }
    int dspark_swa_window() const { return 0; }
    bool ssd_cache_enabled() const { return false; }
    bool snapshots_include_dspark() const { return false; }

    void set_common_prefix_pages(int) {}
    void set_slot_block_table(int, const int32_t*, int) {}
    void reset_cache(int slot) {
        if (slot >= 0 && slot < static_cast<int>(slot_state.size())) slot_state[slot] = {};
    }
    void save_boundary_snapshot(int slot, int32_t snap_id) {
        if (slot >= 0 && slot < static_cast<int>(slot_state.size()) &&
            snap_id >= 0 && snap_id < static_cast<int>(saved_snaps.size())) {
            saved_snaps[snap_id] = slot_state[slot];
            ++snapshot_saves;
        }
    }
    bool restore_boundary_snapshot(int slot, int32_t snap_id) {
        if (fail_next_restore) {
            fail_next_restore = false;
            return false;
        }
        if (slot >= 0 && slot < static_cast<int>(slot_state.size()) &&
            snap_id >= 0 && snap_id < static_cast<int>(saved_snaps.size())) {
            slot_state[slot] = saved_snaps[snap_id];
            ++snapshot_restores;
            return true;
        }
        return false;
    }
    void commit_dspark_context(int, int, int = 0, int = 0) {}
    bool import_prefix_from_ssd(const std::vector<int64_t>&, RadixPrefixCache&, PrefixMatch&) { return false; }
    bool export_prefix_to_ssd(int, const std::vector<int64_t>&, int, const std::vector<int32_t>&, int32_t) { return false; }
    void prepare_slot_vision(int, const std::vector<PreprocessedImage>&, const std::vector<int32_t>&, int32_t) {}
    void clear_slot_vision(int) {}
    bool supports_ragged_prefill() const { return false; }
    template <typename... Args> void forward_ragged_prefill_greedy(Args&&...) {}
    template <typename... Args> SpecVerifyResult forward_verify_sampled(Args&&...) { return {}; }
    template <typename... Args> void rollback_conv_states(Args&&...) {}
    template <typename... Args> void draft_tokens_batch(Args&&...) {}
    template <typename... Args> void forward_batch_verify_sampled(Args&&...) {}
    template <typename... Args> void rollback_conv_states_batch(Args&&...) {}
    template <typename... Args> void commit_dspark_context_batch(Args&&...) {}
    void draft_tokens(int32_t, int, int, int32_t*, int = 0, const DFlash2SelectParams* = nullptr, DraftTokenDist* = nullptr) {}
    void forward_verify_greedy(const int32_t*, int, int, int32_t*, int = 0) {}
    void forward_verify_logits(const int32_t*, int, int, std::vector<float>&, int = 0) {}
    void forward_batch_verify_greedy(const int32_t*, const int32_t*, const int32_t*, int, int, int32_t*) {}
    void forward_batch_verify_logits(const int32_t*, const int32_t*, const int32_t*, int, int, std::vector<float>&) {}

    void step_slot_logits(int slot, const int32_t* toks, int T, float* out) {
        for (int i = 0; i < cfg.unpadded_vocab_size; ++i) out[i] = -12.0f;
        auto& st = slot_state[slot];
        for (int i = 0; i < T; ++i) {
            if (toks[i] == 121) {
                st.in_action = true;
                st.action_step = 0;
                ++probe_call_count;
            }
        }
        int32_t next_tok = 3;
        if (!st.in_action) {
            if (st.think_emitted == 0 && T > 2) {
                next_tok = 120;
                st.think_emitted = 1;
            } else if (st.think_emitted <= total_think_tokens) {
                next_tok = static_cast<int32_t>('a' + ((st.think_emitted - 1) % 26));
                st.think_emitted++;
            } else {
                next_tok = 121;
                st.in_action = true;
                st.action_step = 0;
            }
            out[next_tok] = 12.0f;
        } else {
            next_tok = (st.action_step < static_cast<int>(action_tokens.size()))
                           ? action_tokens[st.action_step++]
                           : 3;
            if (high_entropy_probes && st.think_emitted <= total_think_tokens) {
                out[next_tok] = 1.0f;
                out[(next_tok == 'Z') ? (int)'Q' : (int)'Z'] = 0.9f;
            } else {
                out[next_tok] = 12.0f;
            }
        }
    }

    void forward_logits(const int32_t* toks, int T, int, std::vector<float>& logits, int slot) {
        logits.assign(cfg.unpadded_vocab_size, -12.0f);
        step_slot_logits(slot, toks, T, logits.data());
    }

    int32_t forward_and_greedy(const int32_t* toks, int T, int, int slot) {
        std::vector<float> logits(cfg.unpadded_vocab_size);
        step_slot_logits(slot, toks, T, logits.data());
        return argmax_token(logits.data(), cfg.unpadded_vocab_size);
    }

    void forward_batch_decode_logits(const int32_t* toks, const int32_t* slots, const int32_t*, int B, std::vector<float>& out) {
        out.assign(static_cast<size_t>(B) * cfg.unpadded_vocab_size, -12.0f);
        for (int b = 0; b < B; ++b) {
            step_slot_logits(slots[b], toks + b, 1, out.data() + static_cast<size_t>(b) * cfg.unpadded_vocab_size);
        }
    }

    void forward_batch_decode_greedy(const int32_t* toks, const int32_t* slots, const int32_t*, int B, int32_t* out) {
        std::vector<float> logits(cfg.unpadded_vocab_size);
        for (int b = 0; b < B; ++b) {
            step_slot_logits(slots[b], toks + b, 1, logits.data());
            out[b] = argmax_token(logits.data(), cfg.unpadded_vocab_size);
        }
    }
};

static void test_pap_ace_openai_server_early_stops_and_saves_tokens() {
    MockPapAceModel model;
    Tokenizer tok = make_pap_ace_tokenizer();
    int port = openai_sampling_parity_tests::pick_free_port();

    OpenAIServer<MockPapAceModel> srv(model, tok, "warpgrid-pap-ace-test", port,
                                      "", "", 0.0f, 1.0f, false, true);
    srv.set_bind_host("127.0.0.1");
    std::thread th([&]() { srv.run(); });
    struct Guard {
        OpenAIServer<MockPapAceModel>& s;
        std::thread& t;
        ~Guard() { s.request_stop(); if (t.joinable()) t.join(); }
    } guard{srv, th};
    std::this_thread::sleep_for(std::chrono::milliseconds(60));

    int baseline_completion_tokens = 0;
    {
        std::string body = R"({
            "model": "warpgrid-pap-ace-test",
            "messages": [{"role": "user", "content": "baseline"}],
            "max_tokens": 64,
            "temperature": 0.0
        })";
        std::string raw = openai_sampling_parity_tests::http_request(port, "POST", "/v1/chat/completions", body);
        EXPECT_TRUE(raw.find("200 OK") != std::string::npos);
        EXPECT_TRUE(raw.find("X-WarpGrid-PapAce:") == std::string::npos);
        json::Value j = json::parse(openai_sampling_parity_tests::http_body(raw));
        baseline_completion_tokens = j["usage"]["completion_tokens"].as_int();
        EXPECT_TRUE(baseline_completion_tokens >= 26);
        EXPECT_EQ(j["choices"].arr[0]["message"]["content"].as_str(), std::string("OK"));
        EXPECT_EQ(j["choices"].arr[0]["finish_reason"].as_str(), std::string("stop"));
    }

    {
        model.high_entropy_probes = false;
        std::string body = R"({
            "model": "warpgrid-pap-ace-test",
            "messages": [{"role": "user", "content": "early stop"}],
            "max_tokens": 64,
            "temperature": 0.0,
            "pap_ace": {"enabled": true, "interval": 4, "ce_threshold": 0.20, "max_probe_tokens": 16}
        })";
        std::string raw = openai_sampling_parity_tests::http_request(port, "POST", "/v1/chat/completions", body);
        EXPECT_TRUE(raw.find("200 OK") != std::string::npos);
        EXPECT_TRUE(raw.find("X-WarpGrid-PapAce: stopped;") != std::string::npos);
        json::Value j = json::parse(openai_sampling_parity_tests::http_body(raw));
        int pap_tokens = j["usage"]["completion_tokens"].as_int();
        EXPECT_TRUE(pap_tokens < baseline_completion_tokens);
        EXPECT_TRUE(pap_tokens <= 15);
        EXPECT_EQ(j["choices"].arr[0]["message"]["content"].as_str(), std::string("OK"));
        EXPECT_EQ(j["choices"].arr[0]["finish_reason"].as_str(), std::string("stop"));
        EXPECT_TRUE(model.snapshot_saves >= 2);
        EXPECT_TRUE(model.snapshot_restores >= 1);
    }

    {
        model.high_entropy_probes = true;
        int prev_restores = model.snapshot_restores;
        std::string body = R"({
            "model": "warpgrid-pap-ace-test",
            "messages": [{"role": "user", "content": "high entropy"}],
            "max_tokens": 64,
            "temperature": 0.0,
            "pap_ace": {"enabled": true, "interval": 4, "ce_threshold": 0.20, "max_probe_tokens": 16}
        })";
        std::string raw = openai_sampling_parity_tests::http_request(port, "POST", "/v1/chat/completions", body);
        EXPECT_TRUE(raw.find("200 OK") != std::string::npos);
        EXPECT_TRUE(raw.find("X-WarpGrid-PapAce: continued;") != std::string::npos);
        json::Value j = json::parse(openai_sampling_parity_tests::http_body(raw));
        EXPECT_EQ(j["usage"]["completion_tokens"].as_int(), baseline_completion_tokens);
        EXPECT_EQ(j["choices"].arr[0]["message"]["content"].as_str(), std::string("OK"));
        EXPECT_TRUE(model.snapshot_restores > prev_restores);
    }

    {
        model.high_entropy_probes = false;
        std::string body = R"({
            "model": "warpgrid-pap-ace-test",
            "messages": [{"role": "user", "content": "with logprobs"}],
            "max_tokens": 64,
            "temperature": 0.0,
            "logprobs": true,
            "top_logprobs": 2,
            "pap_ace": {"enabled": true, "interval": 4, "ce_threshold": 0.20, "max_probe_tokens": 16}
        })";
        std::string raw = openai_sampling_parity_tests::http_request(port, "POST", "/v1/chat/completions", body);
        EXPECT_TRUE(raw.find("200 OK") != std::string::npos);
        EXPECT_TRUE(raw.find("X-WarpGrid-PapAce: stopped;") != std::string::npos);
        json::Value j = json::parse(openai_sampling_parity_tests::http_body(raw));
        EXPECT_EQ(j["choices"].arr[0]["message"]["content"].as_str(), std::string("OK"));
        EXPECT_TRUE(j["choices"].arr[0]["logprobs"]["content"].is_array());
        EXPECT_EQ(static_cast<int>(j["choices"].arr[0]["logprobs"]["content"].arr.size()), 2);
    }

    {
        model.high_entropy_probes = false;
        std::string body = R"({
            "model": "warpgrid-pap-ace-test",
            "messages": [{"role": "user", "content": "logit bias respected"}],
            "max_tokens": 64,
            "temperature": 0.0,
            "logit_bias": {"79": -100.0, "88": 50.0},
            "pap_ace": {"enabled": true, "interval": 4, "ce_threshold": 0.20, "max_probe_tokens": 16}
        })";
        std::string raw = openai_sampling_parity_tests::http_request(port, "POST", "/v1/chat/completions", body);
        EXPECT_TRUE(raw.find("200 OK") != std::string::npos);
        json::Value j = json::parse(openai_sampling_parity_tests::http_body(raw));
        const std::string content = j["choices"].arr[0]["message"]["content"].as_str();
        EXPECT_TRUE(content.find('O') == std::string::npos);
    }

    {
        model.high_entropy_probes = false;
        model.fail_next_restore = true;
        std::string body = R"({
            "model": "warpgrid-pap-ace-test",
            "messages": [{"role": "user", "content": "restore fail"}],
            "max_tokens": 64,
            "temperature": 0.0,
            "pap_ace": {"enabled": true, "interval": 4, "ce_threshold": 0.20, "max_probe_tokens": 16}
        })";
        std::string raw = openai_sampling_parity_tests::http_request(port, "POST", "/v1/chat/completions", body);
        EXPECT_TRUE(raw.find("500") != std::string::npos);
    }
}

}
