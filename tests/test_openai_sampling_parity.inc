// OpenAI Sampling Parity Host Tests (PR #331 split 2/3)
// Tests: PenaltyTracker, compute_token_logprob, parse_sampling_params new fields,
//        and live HTTP logprobs/penalty/logit_bias on both OpenAIServer and DeepSeekOpenAIServer.
// Included by tests/test_host.cpp.
namespace openai_sampling_parity_tests {
using namespace ink;

// ---- Unit: PenaltyTracker ----

static void test_penalty_tracker_logit_bias() {
    PenaltyTracker pt;
    pt.logit_bias = {{5, 10.0f}, {10, -3.0f}};
    float logits[16] = {};
    pt.apply_logits(logits, 16);
    EXPECT_EQ(logits[5], 10.0f);
    EXPECT_EQ(logits[10], -3.0f);
    EXPECT_EQ(logits[0], 0.0f);
}

static void test_penalty_tracker_frequency_and_presence() {
    PenaltyTracker pt;
    pt.frequency_penalty = 2.0f;
    pt.presence_penalty = 1.0f;
    pt.on_token(5);
    pt.on_token(5);
    pt.on_token(10);

    float logits[16];
    for (int i = 0; i < 16; ++i) logits[i] = 1.0f;
    pt.apply_logits(logits, 16);
    // token 5: count=2 -> freq -4.0, pres -1.0 => 1.0 - 4.0 - 1.0 = -4.0
    EXPECT_TRUE(std::abs(logits[5] - (-4.0f)) < 1e-5f);
    // token 10: count=1 -> freq -2.0, pres -1.0 => 1.0 - 2.0 - 1.0 = -2.0
    EXPECT_TRUE(std::abs(logits[10] - (-2.0f)) < 1e-5f);
    // token 0: untouched
    EXPECT_TRUE(std::abs(logits[0] - 1.0f) < 1e-5f);
}

static void test_penalty_tracker_repetition_penalty() {
    PenaltyTracker pt;
    pt.repetition_penalty = 2.0f;
    pt.on_token(3);
    float logits[8] = {0.0f, 0.0f, 0.0f, 4.0f, 0.0f, 0.0f, 0.0f, -2.0f};
    pt.on_token(7);
    pt.apply_logits(logits, 8);
    // token 3: positive logit -> divide by rep_pen: 4.0 / 2.0 = 2.0
    EXPECT_TRUE(std::abs(logits[3] - 2.0f) < 1e-5f);
    // token 7: negative logit -> multiply by rep_pen: -2.0 * 2.0 = -4.0
    EXPECT_TRUE(std::abs(logits[7] - (-4.0f)) < 1e-5f);
    // token 0: untouched
    EXPECT_TRUE(std::abs(logits[0] - 0.0f) < 1e-5f);
}

static void test_penalty_tracker_active_flag() {
    PenaltyTracker pt;
    EXPECT_TRUE(!pt.active());
    pt.frequency_penalty = 0.5f;
    EXPECT_TRUE(pt.active());
    pt.frequency_penalty = 0.0f;
    EXPECT_TRUE(!pt.active());
    pt.logit_bias = {{1, 1.0f}};
    EXPECT_TRUE(pt.active());
}

static void test_penalty_tracker_reset() {
    PenaltyTracker pt;
    pt.frequency_penalty = 1.0f;
    pt.on_token(5);
    pt.on_token(5);
    pt.reset();
    float logits[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f};
    pt.apply_logits(logits, 8);
    EXPECT_TRUE(std::abs(logits[5] - 1.0f) < 1e-5f);
}

// ---- Unit: compute_token_logprob ----

static void test_compute_token_logprob_basic() {
    float logits[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    auto entry = compute_token_logprob(logits, 4, 0, 0);
    EXPECT_TRUE(std::abs(entry.logprob - std::log(0.25f)) < 1e-4f);
    EXPECT_TRUE(entry.top.empty());
}

static void test_compute_token_logprob_top_k() {
    float logits[6] = {10.0f, 5.0f, 3.0f, 1.0f, 0.0f, 0.0f};
    auto entry = compute_token_logprob(logits, 6, 0, 3);
    EXPECT_TRUE(entry.logprob <= 0.0f);
    EXPECT_TRUE(entry.top.size() == 3);
    EXPECT_EQ(entry.top[0].first, 0);
}

static void test_compute_token_logprob_neg_inf() {
    float logits[4] = {-std::numeric_limits<float>::infinity(), 5.0f, 3.0f, 1.0f};
    auto entry = compute_token_logprob(logits, 4, 1, 2);
    EXPECT_TRUE(std::isfinite(entry.logprob));
    EXPECT_TRUE(entry.logprob <= 0.0f);
}

static void test_compute_token_logprob_softcap() {
    float logits[4] = {100.0f, 0.0f, 0.0f, 0.0f};
    auto entry_no_cap = compute_token_logprob(logits, 4, 0, 0, 0.0f);
    auto entry_cap = compute_token_logprob(logits, 4, 0, 0, 30.0f);
    EXPECT_TRUE(entry_cap.logprob < entry_no_cap.logprob || std::abs(entry_cap.logprob - entry_no_cap.logprob) < 1e-3f);
    EXPECT_TRUE(entry_cap.logprob <= 0.0f);
}

static void test_compute_token_logprob_all_nonfinite() {
    const float neg_inf = -std::numeric_limits<float>::infinity();
    const float nan_v = std::numeric_limits<float>::quiet_NaN();

    float all_neg_inf[4] = {neg_inf, neg_inf, neg_inf, neg_inf};
    auto e1 = compute_token_logprob(all_neg_inf, 4, 1, 2);
    EXPECT_TRUE(std::isfinite(e1.logprob));
    EXPECT_TRUE(e1.top.empty());

    float all_nan[4] = {nan_v, nan_v, nan_v, nan_v};
    auto e2 = compute_token_logprob(all_nan, 4, 0, 2);
    EXPECT_TRUE(std::isfinite(e2.logprob));
    EXPECT_TRUE(e2.top.empty());

    float chosen_neg_inf[4] = {neg_inf, 2.0f, 1.0f, 0.0f};
    auto e3 = compute_token_logprob(chosen_neg_inf, 4, 0, 2);
    EXPECT_TRUE(std::isfinite(e3.logprob));

    float chosen_nan[4] = {nan_v, 2.0f, 1.0f, 0.0f};
    auto e4 = compute_token_logprob(chosen_nan, 4, 0, 2);
    EXPECT_TRUE(std::isfinite(e4.logprob));

    std::vector<TokenLogprobEntry> entries = {e1, e2, e3, e4};
    json::Value j = build_openai_logprobs_json(entries, [](int32_t) { return std::string("x"); });
    std::string dumped = json::dump(j);
    EXPECT_TRUE(dumped.find("inf") == std::string::npos);
    EXPECT_TRUE(dumped.find("nan") == std::string::npos);
    EXPECT_TRUE(dumped.find("NaN") == std::string::npos);
    auto parsed = json::parse(dumped);
    EXPECT_EQ(parsed["content"].arr.size(), (size_t)4);
}

static void test_sanitize_utf8_in_logprobs() {
    TokenLogprobEntry e;
    e.token_id = 0;
    e.logprob = -0.5f;
    e.top = {{1, -1.0f}};
    std::string surrogate("\xED\xA0\x80", 3);
    std::string overlong("\xE0\x80\xAF", 3);
    json::Value j = build_openai_logprobs_json({e}, [&](int32_t id) {
        return (id == 0) ? surrogate : overlong;
    });
    const auto& item = j["content"].arr[0];
    EXPECT_TRUE(item["token"].as_str() == "\xEF\xBF\xBD\xEF\xBF\xBD\xEF\xBF\xBD");
    EXPECT_EQ(item["bytes"].arr.size(), (size_t)3);
    EXPECT_EQ(item["bytes"].arr[0].as_int(), 0xED);
    EXPECT_TRUE(item["top_logprobs"].arr[0]["token"].as_str() == "\xEF\xBF\xBD\xEF\xBF\xBD\xEF\xBF\xBD");
}

// ---- Unit: parse_sampling_params for new fields ----

static void test_parse_sampling_params_new_fields() {
    std::string raw = R"({
        "temperature": 0.5,
        "frequency_penalty": 1.5,
        "presence_penalty": 0.8,
        "repetition_penalty": 1.2,
        "logit_bias": {"5": 10.0, "10": -3.0},
        "logprobs": true,
        "top_logprobs": 5
    })";
    auto req = json::parse(raw);
    auto sp = parse_sampling_params(req, 0.6f, 0.95f, 0, 0);
    EXPECT_TRUE(std::abs(sp.frequency_penalty - 1.5f) < 1e-5f);
    EXPECT_TRUE(std::abs(sp.presence_penalty - 0.8f) < 1e-5f);
    EXPECT_TRUE(std::abs(sp.repetition_penalty - 1.2f) < 1e-5f);
    EXPECT_TRUE(sp.return_logprobs == true);
    EXPECT_EQ(sp.top_logprobs, 5);
    EXPECT_EQ(sp.logit_bias.size(), (size_t)2);
    bool found5 = false, found10 = false;
    for (const auto& kv : sp.logit_bias) {
        if (kv.first == 5 && std::abs(kv.second - 10.0f) < 1e-5f) found5 = true;
        if (kv.first == 10 && std::abs(kv.second - (-3.0f)) < 1e-5f) found10 = true;
    }
    EXPECT_TRUE(found5);
    EXPECT_TRUE(found10);
}

static void test_parse_sampling_params_defaults() {
    auto req = json::parse(R"({"temperature": 0.5})");
    auto sp = parse_sampling_params(req, 0.6f, 0.95f, 0, 0);
    EXPECT_TRUE(sp.frequency_penalty == 0.0f);
    EXPECT_TRUE(sp.presence_penalty == 0.0f);
    EXPECT_TRUE(sp.repetition_penalty == 1.0f);
    EXPECT_TRUE(sp.return_logprobs == false);
    EXPECT_EQ(sp.top_logprobs, 0);
    EXPECT_TRUE(sp.logit_bias.empty());
    EXPECT_TRUE(!sp.has_penalties_or_bias());
}

// ---- Synthetic Tokenizer + MockModel for live HTTP dogfooding ----

static Tokenizer make_synthetic_tokenizer() {
    Tokenizer tok;
    std::vector<std::string> vocab(128);
    for (int i = 0; i < 128; ++i) {
        if (i >= 32 && i < 127) vocab[i] = std::string(1, static_cast<char>(i));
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
    return tok;
}

struct MockCfg {
    int unpadded_vocab_size = 128;
    float final_logit_softcapping = 0.0f;
    int sliding_window_size = 0;
    int rel_extent = 0;
};

struct MockModel {
    MockCfg cfg;
    int max_slots = 4;
    int max_seq_len = 2048;
    int max_batch_tokens = 1024;
    int num_kv_blocks = 128;
    int num_snapshots = 8;
    int draft_k = 0;
    int tp_size = 1;
    std::string dflash2_dir;

    std::vector<int32_t> scripted_tokens;
    std::vector<int> slot_gen_step = std::vector<int>(8, 0);

    std::string backend_name() const { return "mock-cpu"; }
    bool has_vision() const { return false; }
    int max_dspark_slots() const { return 0; }
    int dspark_swa_window() const { return 0; }
    bool ssd_cache_enabled() const { return false; }
    bool snapshots_include_dspark() const { return false; }

    void set_common_prefix_pages(int) {}
    void set_slot_block_table(int, const int32_t*, int) {}
    void reset_cache(int slot) { if (slot >= 0 && slot < (int)slot_gen_step.size()) slot_gen_step[slot] = 0; }
    void save_boundary_snapshot(int, int32_t) {}
    bool restore_boundary_snapshot(int slot, int32_t) { reset_cache(slot); return true; }
    void commit_dspark_context(int, int, int = 0, int = 0) {}

    bool import_prefix_from_ssd(const std::vector<int64_t>&, RadixPrefixCache&, PrefixMatch&) { return false; }
    bool export_prefix_to_ssd(int, const std::vector<int64_t>&, int, const std::vector<int32_t>&, int32_t) { return false; }

    void fill_logits_for_slot(int slot, float* out, bool is_prefill = false) {
        for (int i = 0; i < cfg.unpadded_vocab_size; ++i) out[i] = -2.0f;
        int step = 0;
        if (is_prefill) {
            step = 0;
            if (slot >= 0 && slot < (int)slot_gen_step.size()) slot_gen_step[slot] = 1;
        } else {
            step = (slot >= 0 && slot < (int)slot_gen_step.size()) ? slot_gen_step[slot]++ : 0;
        }
        int32_t tok = (step < (int)scripted_tokens.size()) ? scripted_tokens[step] : 3;
        out[tok] = 6.0f;
        out[(tok == 'A') ? (int)'B' : (int)'A'] = 4.5f;
        out[(tok == 'C') ? (int)'D' : (int)'C'] = 3.0f;
    }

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

    void forward_logits(const int32_t*, int, int, std::vector<float>& logits, int slot) {
        logits.assign(cfg.unpadded_vocab_size, 0.0f);
        fill_logits_for_slot(slot, logits.data(), true);
    }

    int32_t forward_and_greedy(const int32_t*, int, int, int slot) {
        std::vector<float> logits(cfg.unpadded_vocab_size);
        fill_logits_for_slot(slot, logits.data(), true);
        return argmax_token(logits.data(), cfg.unpadded_vocab_size);
    }

    void forward_batch_decode_logits(const int32_t*, const int32_t* slots, const int32_t*, int B, std::vector<float>& out) {
        out.assign((size_t)B * cfg.unpadded_vocab_size, 0.0f);
        for (int b = 0; b < B; ++b) {
            fill_logits_for_slot(slots[b], out.data() + (size_t)b * cfg.unpadded_vocab_size);
        }
    }

    void forward_batch_decode_greedy(const int32_t*, const int32_t* slots, const int32_t*, int B, int32_t* out) {
        std::vector<float> logits(cfg.unpadded_vocab_size);
        for (int b = 0; b < B; ++b) {
            fill_logits_for_slot(slots[b], logits.data());
            out[b] = argmax_token(logits.data(), cfg.unpadded_vocab_size);
        }
    }

    void draft_tokens(int32_t, int, int, int32_t*, int = 0, const DFlash2SelectParams* = nullptr, DraftTokenDist* = nullptr) {}
    void forward_verify_greedy(const int32_t*, int, int, int32_t*, int = 0) {}
    void forward_verify_logits(const int32_t*, int, int, std::vector<float>&, int = 0) {}
    void forward_batch_verify_greedy(const int32_t*, const int32_t*, const int32_t*, int, int, int32_t*) {}
    void forward_batch_verify_logits(const int32_t*, const int32_t*, const int32_t*, int, int, std::vector<float>&) {}
};

struct MockDeepSeekBackend : public ModelBackend {
    int vocab_size = 128;
    std::vector<int32_t> scripted_tokens = {'H', 'e', 'l', 'l', 'o', '!', 3};
    std::vector<int> slot_step = std::vector<int>(8, 0);

    MockDeepSeekBackend() {
        max_slots = 4;
        max_seq_len = 2048;
        max_batch_tokens = 256;
        num_kv_blocks = 128;
        num_snapshots = 4;
        draft_k = 0;
    }

    std::string arch_name() const override { return "deepseek-mock"; }
    void load(const std::string&, int, int, int) override {}
    void reset_cache(int slot_id = 0) override {
        if (slot_id >= 0 && slot_id < (int)slot_step.size()) slot_step[slot_id] = 0;
    }

    void fill_logits(int slot, std::vector<float>& out, bool is_prefill = false) {
        out.assign((size_t)vocab_size, 0.0f);
        int step = 0;
        if (is_prefill) {
            step = 0;
            if (slot >= 0 && slot < (int)slot_step.size()) slot_step[slot] = 1;
        } else {
            step = (slot >= 0 && slot < (int)slot_step.size()) ? slot_step[slot]++ : 0;
        }
        int32_t tok = (step < (int)scripted_tokens.size()) ? scripted_tokens[step] : 3;
        out[tok] = 6.0f;
        out[(tok == 'A') ? (int)'B' : (int)'A'] = 4.5f;
        out[(tok == 'C') ? (int)'D' : (int)'C'] = 3.0f;
    }

    int32_t forward_and_greedy(const int32_t*, int, int, int slot_id = 0) override {
        std::vector<float> logits;
        fill_logits(slot_id, logits, true);
        return argmax_token(logits.data(), (int)logits.size());
    }

    void forward_batch_decode_greedy(const int32_t*, const int32_t* slots, const int32_t*, int B, int32_t* out) override {
        std::vector<float> logits;
        for (int b = 0; b < B; ++b) {
            fill_logits(slots[b], logits, false);
            out[b] = argmax_token(logits.data(), (int)logits.size());
        }
    }

    void forward_logits(const int32_t*, int T, int, std::vector<float>& h_logits, int slot_id = 0) override {
        fill_logits(slot_id, h_logits, T > 1);
    }
};

// Minimal TCP HTTP client
static std::string http_request(int port, const std::string& method, const std::string& path,
                                const std::string& body = "", const std::string& extra_hdrs = "") {
    ink::socket_t fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd == ink::kInvalidSocket) return "";
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(port));
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    for (int attempt = 0; attempt < 40; ++attempt) {
        if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0) break;
        if (attempt == 39) { ink::win32::close_socket(fd); return ""; }
        std::this_thread::sleep_for(std::chrono::milliseconds(15));
    }
    std::ostringstream req;
    req << method << " " << path << " HTTP/1.1\r\n"
        << "Host: 127.0.0.1:" << port << "\r\n"
        << "Content-Type: application/json\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << extra_hdrs
        << "Connection: close\r\n\r\n"
        << body;
    std::string s = req.str();
    size_t sent = 0;
    while (sent < s.size()) {
        int n = static_cast<int>(::send(fd, s.data() + sent, static_cast<int>(s.size() - sent), 0));
        if (n <= 0) break;
        sent += (size_t)n;
    }
    std::string resp;
    char buf[4096];
    while (true) {
        int n = static_cast<int>(::recv(fd, buf, static_cast<int>(sizeof(buf)), 0));
        if (n <= 0) break;
        resp.append(buf, (size_t)n);
    }
    ink::win32::close_socket(fd);
    return resp;
}

static std::string http_body(const std::string& raw) {
    size_t p = raw.find("\r\n\r\n");
    return (p == std::string::npos) ? "" : raw.substr(p + 4);
}

static int pick_free_port() {
    ink::socket_t fd = ::socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = 0;
    ::bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr));
    socklen_t len = sizeof(addr);
    ::getsockname(fd, reinterpret_cast<sockaddr*>(&addr), &len);
    int port = ntohs(addr.sin_port);
    ink::win32::close_socket(fd);
    return port;
}

// ---- Live HTTP: OpenAIServer logit_bias + frequency_penalty + logprobs ----
static void test_openai_server_sampling_parity() {
    MockModel model;
    model.scripted_tokens = {'H', 'e', 'l', 'l', 'o', '!', 3};
    Tokenizer tok = make_synthetic_tokenizer();
    int port = pick_free_port();

    OpenAIServer<MockModel> srv(model, tok, "warpgrid-sp-test", port,
                                "", "secret-key", 0.0f, 1.0f, false, true);
    srv.set_bind_host("127.0.0.1");
    std::thread th([&]() { srv.run(); });
    struct Guard {
        OpenAIServer<MockModel>& s;
        std::thread& t;
        ~Guard() { s.request_stop(); if (t.joinable()) t.join(); }
    } guard{srv, th};
    std::this_thread::sleep_for(std::chrono::milliseconds(60));

    const std::string auth = "Authorization: Bearer secret-key\r\n";

    // logit_bias forces 'Z' (90) over scripted 'H' (logit 6.0); with logprobs
    {
        std::string body = R"({
            "model": "warpgrid-sp-test",
            "messages": [{"role": "user", "content": "bias test"}],
            "max_tokens": 2,
            "temperature": 0.0,
            "logit_bias": {"90": 20.0},
            "frequency_penalty": 0.5,
            "logprobs": true,
            "top_logprobs": 3
        })";
        std::string raw = http_request(port, "POST", "/v1/chat/completions", body, auth);
        EXPECT_TRUE(raw.find("HTTP/1.1 200 OK") != std::string::npos);
        auto j = json::parse(http_body(raw));
        EXPECT_TRUE(j["choices"].arr[0]["message"]["content"].as_str() == "ZZ");
        EXPECT_TRUE(j["choices"].arr[0].contains("logprobs"));
        const auto& lpc = j["choices"].arr[0]["logprobs"]["content"];
        EXPECT_TRUE(lpc.is_array() && lpc.arr.size() == 2);
        EXPECT_TRUE(lpc.arr[0]["token"].as_str() == "Z");
        EXPECT_TRUE(lpc.arr[0]["logprob"].as_double(1.0) <= 0.0);
        EXPECT_TRUE(lpc.arr[0]["top_logprobs"].arr.size() == 3);
        EXPECT_TRUE(lpc.arr[0].contains("bytes") && lpc.arr[0]["bytes"].is_array());
    }

    // logprobs with stop sequence: "llo" trims logprobs to only "H" and "e"
    {
        std::string body = R"({
            "model": "warpgrid-sp-test",
            "messages": [{"role": "user", "content": "stop logprob test"}],
            "max_tokens": 16,
            "temperature": 0.0,
            "stop": ["llo"],
            "logprobs": true,
            "top_logprobs": 2
        })";
        std::string raw = http_request(port, "POST", "/v1/chat/completions", body, auth);
        EXPECT_TRUE(raw.find("HTTP/1.1 200 OK") != std::string::npos);
        auto j = json::parse(http_body(raw));
        EXPECT_TRUE(j["choices"].arr[0]["message"]["content"].as_str() == "He");
        const auto& lpc = j["choices"].arr[0]["logprobs"]["content"];
        EXPECT_TRUE(lpc.is_array() && lpc.arr.size() == 2);
        EXPECT_TRUE(lpc.arr[0]["token"].as_str() == "H");
        EXPECT_TRUE(lpc.arr[1]["token"].as_str() == "e");
    }

    printf("[PASS] test_openai_server_sampling_parity\n");
}

// ---- Live HTTP: DeepSeekOpenAIServer logit_bias + frequency_penalty + logprobs ----
static void test_deepseek_server_sampling_parity() {
    MockDeepSeekBackend backend;
    Tokenizer tok = make_synthetic_tokenizer();
    tok.eos_id = 3;
    int port = pick_free_port();

    DeepSeekOpenAIServer srv(backend, tok, "ds-sp-test", port, "", "ds-secret", false, "", nullptr, 0.0f, 0);
    srv.set_bind_host("127.0.0.1");
    std::thread th([&]() { srv.run(); });
    struct Guard {
        DeepSeekOpenAIServer& s;
        std::thread& t;
        ~Guard() { s.request_stop(); if (t.joinable()) t.join(); }
    } guard{srv, th};
    std::this_thread::sleep_for(std::chrono::milliseconds(60));

    const std::string auth = "Authorization: Bearer ds-secret\r\n";

    // logprobs with stop sequence
    {
        std::string body = R"({
            "model": "ds-sp-test",
            "messages": [{"role": "user", "content": "stop logprob test"}],
            "max_tokens": 16,
            "temperature": 0.0,
            "stop": ["llo"],
            "logprobs": true,
            "top_logprobs": 2
        })";
        std::string raw = http_request(port, "POST", "/v1/chat/completions", body, auth);
        EXPECT_TRUE(raw.find("HTTP/1.1 200 OK") != std::string::npos);
        auto j = json::parse(http_body(raw));
        EXPECT_TRUE(j["choices"].arr[0]["message"]["content"].as_str() == "He");
        const auto& lpc = j["choices"].arr[0]["logprobs"]["content"];
        EXPECT_TRUE(lpc.is_array() && lpc.arr.size() == 2);
        EXPECT_TRUE(lpc.arr[0]["token"].as_str() == "H");
        EXPECT_TRUE(lpc.arr[1]["token"].as_str() == "e");
    }

    // logit_bias + frequency_penalty + logprobs
    {
        std::string body = R"({
            "model": "ds-sp-test",
            "messages": [{"role": "user", "content": "bias"}],
            "max_tokens": 2,
            "temperature": 0.0,
            "logit_bias": {"90": 20.0},
            "frequency_penalty": 0.5,
            "logprobs": true,
            "top_logprobs": 2
        })";
        std::string raw = http_request(port, "POST", "/v1/chat/completions", body, auth);
        EXPECT_TRUE(raw.find("HTTP/1.1 200 OK") != std::string::npos);
        auto j = json::parse(http_body(raw));
        EXPECT_TRUE(j["choices"].arr[0]["message"]["content"].as_str() == "ZZ");
        EXPECT_TRUE(j["choices"].arr[0]["logprobs"]["content"].arr.size() == 2);
        EXPECT_TRUE(j["choices"].arr[0]["logprobs"]["content"].arr[0]["token"].as_str() == "Z");
    }

    printf("[PASS] test_deepseek_server_sampling_parity\n");
}

static std::vector<json::Value> parse_sse_chunks(const std::string& raw) {
    std::vector<json::Value> chunks;
    std::string body = http_body(raw);
    std::istringstream iss(body);
    std::string line;
    while (std::getline(iss, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.rfind("data: ", 0) == 0) {
            std::string payload = line.substr(6);
            if (payload == "[DONE]") continue;
            chunks.push_back(json::parse(payload));
        }
    }
    return chunks;
}

struct MockSampledModel : MockModel {
    std::atomic<int> sampled_decode_calls{0};
    std::atomic<int> logits_decode_calls{0};

    void forward_batch_decode_logits(const int32_t* t, const int32_t* slots, const int32_t* p, int B, std::vector<float>& out) {
        logits_decode_calls.fetch_add(1, std::memory_order_relaxed);
        MockModel::forward_batch_decode_logits(t, slots, p, B, out);
    }

    void forward_batch_decode_sampled(const int32_t*, const int32_t* slots, const int32_t*, int B,
                                      const float*, const float*, std::mt19937* const*,
                                      const ThinkingBudgetTracker* const*, int32_t* out,
                                      const int*, const float*, const DryRepetitionTracker* const*) {
        sampled_decode_calls.fetch_add(1, std::memory_order_relaxed);
        for (int b = 0; b < B; ++b) {
            std::vector<float> logits(cfg.unpadded_vocab_size);
            fill_logits_for_slot(slots[b], logits.data());
            out[b] = argmax_token(logits.data(), cfg.unpadded_vocab_size);
        }
    }
};

static void test_decode_fast_path_bypass() {
    MockSampledModel model;
    model.scripted_tokens = {'H', 'e', 'l', 'l', 'o', 3};
    Tokenizer tok = make_synthetic_tokenizer();
    int port = pick_free_port();

    OpenAIServer<MockSampledModel> srv(model, tok, "warpgrid-fastpath-test", port,
                                       "", "secret-key", 0.0f, 1.0f, false, true);
    srv.set_bind_host("127.0.0.1");
    std::thread th([&]() { srv.run(); });
    struct Guard {
        OpenAIServer<MockSampledModel>& s;
        std::thread& t;
        ~Guard() { s.request_stop(); if (t.joinable()) t.join(); }
    } guard{srv, th};
    std::this_thread::sleep_for(std::chrono::milliseconds(60));

    const std::string auth = "Authorization: Bearer secret-key\r\n";

    {
        model.sampled_decode_calls.store(0);
        model.logits_decode_calls.store(0);
        std::string body = R"({
            "model": "warpgrid-fastpath-test",
            "messages": [{"role": "user", "content": "host logits decode"}],
            "max_tokens": 4,
            "temperature": 0.0,
            "logit_bias": {"90": 20.0},
            "frequency_penalty": 0.5,
            "logprobs": true,
            "top_logprobs": 2
        })";
        std::string raw = http_request(port, "POST", "/v1/chat/completions", body, auth);
        EXPECT_TRUE(raw.find("HTTP/1.1 200 OK") != std::string::npos);
        auto j = json::parse(http_body(raw));
        EXPECT_TRUE(j["choices"].arr[0]["message"]["content"].as_str() == "ZZZZ");
        EXPECT_EQ(model.sampled_decode_calls.load(), 0);
        EXPECT_TRUE(model.logits_decode_calls.load() >= 3);
        const auto& lpc = j["choices"].arr[0]["logprobs"]["content"];
        EXPECT_TRUE(lpc.is_array() && lpc.arr.size() == 4);
        for (size_t i = 0; i < 4; ++i) {
            EXPECT_TRUE(lpc.arr[i]["token"].as_str() == "Z");
            EXPECT_TRUE(lpc.arr[i]["top_logprobs"].arr.size() == 2);
        }
    }

    {
        model.sampled_decode_calls.store(0);
        std::string body = R"({
            "model": "warpgrid-fastpath-test",
            "messages": [{"role": "user", "content": "fast path still works"}],
            "max_tokens": 3,
            "temperature": 0.7
        })";
        std::string raw = http_request(port, "POST", "/v1/chat/completions", body, auth);
        EXPECT_TRUE(raw.find("HTTP/1.1 200 OK") != std::string::npos);
        EXPECT_TRUE(model.sampled_decode_calls.load() >= 2);
    }
}

static void test_openai_sse_streaming_logprobs() {
    MockModel model;
    model.scripted_tokens = {'H', 'e', 'l', 'l', 'o', '!', 3};
    Tokenizer tok = make_synthetic_tokenizer();
    int port = pick_free_port();

    OpenAIServer<MockModel> srv(model, tok, "warpgrid-sse-lp", port,
                                "", "secret-key", 0.0f, 1.0f, false, true);
    srv.set_bind_host("127.0.0.1");
    std::thread th([&]() { srv.run(); });
    struct Guard {
        OpenAIServer<MockModel>& s;
        std::thread& t;
        ~Guard() { s.request_stop(); if (t.joinable()) t.join(); }
    } guard{srv, th};
    std::this_thread::sleep_for(std::chrono::milliseconds(60));

    const std::string auth = "Authorization: Bearer secret-key\r\n";

    {
        std::string body = R"({
            "model": "warpgrid-sse-lp",
            "messages": [{"role": "user", "content": "stream lp"}],
            "max_tokens": 6,
            "temperature": 0.0,
            "stream": true,
            "logprobs": true,
            "top_logprobs": 2
        })";
        std::string raw = http_request(port, "POST", "/v1/chat/completions", body, auth);
        EXPECT_TRUE(raw.find("HTTP/1.1 200 OK") != std::string::npos);
        auto chunks = parse_sse_chunks(raw);
        std::string assembled;
        std::string lp_tokens;
        int lp_frames = 0;
        for (const auto& c : chunks) {
            if (!c.contains("choices") || !c["choices"].is_array() || c["choices"].arr.empty()) continue;
            const auto& ch = c["choices"].arr[0];
            if (ch.contains("delta") && ch["delta"].contains("content")) {
                assembled += ch["delta"]["content"].as_str();
                EXPECT_TRUE(ch.contains("logprobs") && ch["logprobs"].is_object());
                const auto& lpc = ch["logprobs"]["content"];
                EXPECT_TRUE(lpc.is_array() && !lpc.arr.empty());
                for (const auto& item : lpc.arr) {
                    lp_tokens += item["token"].as_str();
                    EXPECT_TRUE(item["logprob"].as_double(1.0) <= 0.0);
                    EXPECT_EQ(item["top_logprobs"].arr.size(), (size_t)2);
                    EXPECT_TRUE(item["bytes"].is_array() && !item["bytes"].arr.empty());
                }
                ++lp_frames;
            }
        }
        EXPECT_TRUE(assembled == "Hello!");
        EXPECT_TRUE(lp_tokens == "Hello!");
        EXPECT_EQ(lp_frames, 6);
    }

    {
        std::string body = R"({
            "model": "warpgrid-sse-lp",
            "messages": [{"role": "user", "content": "stream stop lp"}],
            "max_tokens": 16,
            "temperature": 0.0,
            "stream": true,
            "stop": ["llo"],
            "logprobs": true,
            "top_logprobs": 2
        })";
        std::string raw = http_request(port, "POST", "/v1/chat/completions", body, auth);
        EXPECT_TRUE(raw.find("HTTP/1.1 200 OK") != std::string::npos);
        auto chunks = parse_sse_chunks(raw);
        std::string assembled;
        std::string lp_tokens;
        for (const auto& c : chunks) {
            if (!c.contains("choices") || !c["choices"].is_array() || c["choices"].arr.empty()) continue;
            const auto& ch = c["choices"].arr[0];
            if (ch.contains("delta") && ch["delta"].contains("content")) {
                assembled += ch["delta"]["content"].as_str();
                for (const auto& item : ch["logprobs"]["content"].arr) {
                    lp_tokens += item["token"].as_str();
                }
            }
        }
        EXPECT_TRUE(assembled == "He");
        EXPECT_TRUE(lp_tokens == "He");
    }

    {
        std::string body = R"({
            "model": "warpgrid-sse-lp",
            "messages": [{"role": "user", "content": "stream no lp"}],
            "max_tokens": 3,
            "temperature": 0.0,
            "stream": true,
            "logprobs": false
        })";
        std::string raw = http_request(port, "POST", "/v1/chat/completions", body, auth);
        EXPECT_TRUE(raw.find("HTTP/1.1 200 OK") != std::string::npos);
        auto chunks = parse_sse_chunks(raw);
        for (const auto& c : chunks) {
            if (!c.contains("choices") || !c["choices"].is_array() || c["choices"].arr.empty()) continue;
            const auto& ch = c["choices"].arr[0];
            if (ch.contains("delta") && ch["delta"].contains("content")) {
                EXPECT_TRUE(!ch.contains("logprobs") || ch["logprobs"].is_null());
            }
        }
    }
}

static void test_tool_tag_modes_logprobs() {
    const std::string auth = "Authorization: Bearer secret-key\r\n";

    {
        MockModel model;
        model.scripted_tokens = {'H', 'i', '!', 3};
        Tokenizer tok = make_synthetic_tokenizer();
        int port = pick_free_port();

        OpenAIServer<MockModel> srv(model, tok, "warpgrid-tooltags-lp", port,
                                    "", "secret-key", 0.0f, 1.0f, false, true);
        srv.set_bind_host("127.0.0.1");
        std::thread th([&]() { srv.run(); });
        struct Guard {
            OpenAIServer<MockModel>& s;
            std::thread& t;
            ~Guard() { s.request_stop(); if (t.joinable()) t.join(); }
        } guard{srv, th};
        std::this_thread::sleep_for(std::chrono::milliseconds(60));

        std::string body = R"({
            "model": "warpgrid-tooltags-lp",
            "messages": [{"role": "user", "content": "hello with tools"}],
            "tools": [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}],
            "max_tokens": 8,
            "temperature": 0.0,
            "logprobs": true,
            "top_logprobs": 2
        })";
        std::string raw = http_request(port, "POST", "/v1/chat/completions", body, auth);
        EXPECT_TRUE(raw.find("HTTP/1.1 200 OK") != std::string::npos);
        auto j = json::parse(http_body(raw));
        EXPECT_TRUE(j["choices"].arr[0]["message"]["content"].as_str() == "Hi!");
        EXPECT_TRUE(j["choices"].arr[0].contains("logprobs"));
        const auto& lpc = j["choices"].arr[0]["logprobs"]["content"];
        EXPECT_TRUE(lpc.is_array() && lpc.arr.size() == 3);
        EXPECT_TRUE(lpc.arr[0]["token"].as_str() == "H");
        EXPECT_TRUE(lpc.arr[1]["token"].as_str() == "i");
        EXPECT_TRUE(lpc.arr[2]["token"].as_str() == "!");
    }

    {
        MockModel model;
        model.scripted_tokens = {5, 'O', 'K', '!', 2};
        Tokenizer tok = make_synthetic_tokenizer();
        tok.set_chat_template(Tokenizer::ChatTemplate::MuseGlimmer);
        tok.eos_id = 2;
        tok.end_message_id = 3;
        tok.muse_message_id = 5;
        int port = pick_free_port();

        OpenAIServer<MockModel> srv(model, tok, "warpgrid-muse-lp", port,
                                    "", "secret-key", 0.0f, 1.0f, false, true);
        srv.set_bind_host("127.0.0.1");
        std::thread th([&]() { srv.run(); });
        struct Guard {
            OpenAIServer<MockModel>& s;
            std::thread& t;
            ~Guard() { s.request_stop(); if (t.joinable()) t.join(); }
        } guard{srv, th};
        std::this_thread::sleep_for(std::chrono::milliseconds(60));

        std::string body = R"({
            "model": "warpgrid-muse-lp",
            "messages": [{"role": "user", "content": "muse atem logprobs"}],
            "max_tokens": 8,
            "temperature": 0.0,
            "logprobs": true,
            "top_logprobs": 2
        })";
        std::string raw = http_request(port, "POST", "/v1/chat/completions", body, auth);
        EXPECT_TRUE(raw.find("HTTP/1.1 200 OK") != std::string::npos);
        auto j = json::parse(http_body(raw));
        EXPECT_TRUE(j["choices"].arr[0]["message"]["content"].as_str() == "OK!");
        EXPECT_TRUE(j["choices"].arr[0].contains("logprobs"));
        const auto& lpc = j["choices"].arr[0]["logprobs"]["content"];
        EXPECT_TRUE(lpc.is_array() && lpc.arr.size() == 3);
        EXPECT_TRUE(lpc.arr[0]["token"].as_str() == "O");
        EXPECT_TRUE(lpc.arr[1]["token"].as_str() == "K");
        EXPECT_TRUE(lpc.arr[2]["token"].as_str() == "!");
    }
}

static void test_deepseek_sse_streaming_logprobs() {
    MockDeepSeekBackend backend;
    Tokenizer tok = make_synthetic_tokenizer();
    tok.eos_id = 3;
    int port = pick_free_port();

    DeepSeekOpenAIServer srv(backend, tok, "ds-sse-lp", port, "", "ds-secret", false, "", nullptr, 0.0f, 0);
    srv.set_bind_host("127.0.0.1");
    std::thread th([&]() { srv.run(); });
    struct Guard {
        DeepSeekOpenAIServer& s;
        std::thread& t;
        ~Guard() { s.request_stop(); if (t.joinable()) t.join(); }
    } guard{srv, th};
    std::this_thread::sleep_for(std::chrono::milliseconds(60));

    const std::string auth = "Authorization: Bearer ds-secret\r\n";

    {
        std::string body = R"({
            "model": "ds-sse-lp",
            "messages": [{"role": "user", "content": "deepseek stream logprobs test"}],
            "max_tokens": 16,
            "temperature": 0.0,
            "stream": true,
            "logprobs": true,
            "top_logprobs": 2
        })";
        std::string raw = http_request(port, "POST", "/v1/chat/completions", body, auth);
        EXPECT_TRUE(raw.find("HTTP/1.1 200 OK") != std::string::npos);
        auto chunks = parse_sse_chunks(raw);
        std::string assembled;
        std::string lp_tokens;
        int lp_frames = 0;
        for (const auto& c : chunks) {
            if (!c.contains("choices") || !c["choices"].is_array() || c["choices"].arr.empty()) continue;
            const auto& ch = c["choices"].arr[0];
            if (ch.contains("delta") && ch["delta"].contains("content")) {
                assembled += ch["delta"]["content"].as_str();
                EXPECT_TRUE(ch.contains("logprobs") && ch["logprobs"].is_object());
                const auto& lpc = ch["logprobs"]["content"];
                EXPECT_TRUE(lpc.is_array() && !lpc.arr.empty());
                for (const auto& item : lpc.arr) {
                    lp_tokens += item["token"].as_str();
                    EXPECT_TRUE(item["logprob"].as_double(1.0) <= 0.0);
                    EXPECT_EQ(item["top_logprobs"].arr.size(), (size_t)2);
                }
                ++lp_frames;
            }
        }
        EXPECT_TRUE(assembled == "Hello!");
        EXPECT_TRUE(lp_tokens == "Hello!");
        EXPECT_EQ(lp_frames, 6);
    }

    {
        std::string body = R"({
            "model": "ds-sse-lp",
            "messages": [{"role": "user", "content": "ds stream no lp"}],
            "max_tokens": 3,
            "temperature": 0.0,
            "stream": true,
            "logprobs": false
        })";
        std::string raw = http_request(port, "POST", "/v1/chat/completions", body, auth);
        EXPECT_TRUE(raw.find("HTTP/1.1 200 OK") != std::string::npos);
        auto chunks = parse_sse_chunks(raw);
        for (const auto& c : chunks) {
            if (!c.contains("choices") || !c["choices"].is_array() || c["choices"].arr.empty()) continue;
            const auto& ch = c["choices"].arr[0];
            if (ch.contains("delta") && ch["delta"].contains("content")) {
                EXPECT_TRUE(!ch.contains("logprobs") || ch["logprobs"].is_null());
            }
        }
    }
}

static void test_softcap_penalty_and_suppressed_special_tokens() {
    float logits[2] = {100.0f, 80.0f};
    apply_final_logit_softcap(logits, 2, 30.0f);
    PenaltyTracker pt;
    pt.frequency_penalty = 2.0f;
    pt.on_token(0);
    pt.apply_logits(logits, 2);
    EXPECT_TRUE(logits[1] > logits[0]);

    MockModel model;
    model.scripted_tokens = {'H', 1, 'e', 3};
    Tokenizer tok = make_synthetic_tokenizer();
    int port = pick_free_port();

    OpenAIServer<MockModel> srv(model, tok, "warpgrid-special-lp", port,
                                "", "secret-key", 0.0f, 1.0f, false, true);
    srv.set_bind_host("127.0.0.1");
    std::thread th([&]() { srv.run(); });
    struct Guard {
        OpenAIServer<MockModel>& s;
        std::thread& t;
        ~Guard() { s.request_stop(); if (t.joinable()) t.join(); }
    } guard{srv, th};
    std::this_thread::sleep_for(std::chrono::milliseconds(60));

    const std::string auth = "Authorization: Bearer secret-key\r\n";
    std::string body = R"({
        "model": "warpgrid-special-lp",
        "messages": [{"role": "user", "content": "special token filter"}],
        "max_tokens": 8,
        "temperature": 0.0,
        "logprobs": true,
        "top_logprobs": 2
    })";
    std::string raw = http_request(port, "POST", "/v1/chat/completions", body, auth);
    EXPECT_TRUE(raw.find("HTTP/1.1 200 OK") != std::string::npos);
    auto j = json::parse(http_body(raw));
    EXPECT_TRUE(j["choices"].arr[0]["message"]["content"].as_str() == "He");
    const auto& lpc = j["choices"].arr[0]["logprobs"]["content"];
    EXPECT_TRUE(lpc.is_array() && lpc.arr.size() == 2);
    EXPECT_TRUE(lpc.arr[0]["token"].as_str() == "H");
    EXPECT_TRUE(lpc.arr[1]["token"].as_str() == "e");
}

} // namespace openai_sampling_parity_tests
