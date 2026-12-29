namespace detok_props_cmpl_tests {

using namespace ink;

// ---- Helpers for DeepSeek server tests ----

struct DpcMockBackend : public ModelBackend {
    int vocab_size = 128;
    std::vector<int32_t> scripted_tokens = {'H', 'i', 3};
    std::vector<int> slot_step = std::vector<int>(8, 0);

    DpcMockBackend() {
        max_slots = 2;
        max_seq_len = 2048;
        max_batch_tokens = 256;
        num_kv_blocks = 64;
        num_snapshots = 2;
        draft_k = 0;
    }

    std::string arch_name() const override { return "dpc-mock"; }
    void load(const std::string&, int, int, int) override {}
    void reset_cache(int slot_id = 0) override {
        if (slot_id >= 0 && slot_id < (int)slot_step.size()) slot_step[slot_id] = 0;
    }

    int32_t forward_and_greedy(const int32_t*, int, int, int slot_id = 0) override {
        if (slot_id >= 0 && slot_id < (int)slot_step.size()) slot_step[slot_id] = 1;
        return scripted_tokens.empty() ? 3 : scripted_tokens[0];
    }

    void forward_batch_decode_greedy(const int32_t*, const int32_t* slots, const int32_t*, int B, int32_t* out) override {
        for (int b = 0; b < B; ++b) {
            int slot = slots[b];
            int step = (slot >= 0 && slot < (int)slot_step.size()) ? slot_step[slot]++ : 0;
            out[b] = (step < (int)scripted_tokens.size()) ? scripted_tokens[step] : 3;
        }
    }

    void forward_logits(const int32_t*, int, int, std::vector<float>& h_logits, int slot_id = 0) override {
        h_logits.assign((size_t)vocab_size, -10.0f);
        if (slot_id >= 0 && slot_id < (int)slot_step.size()) slot_step[slot_id] = 1;
        int32_t tok = scripted_tokens.empty() ? 3 : scripted_tokens[0];
        h_logits[(size_t)tok] = 10.0f;
    }
};

static Tokenizer make_dpc_tokenizer() {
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

static int dpc_pick_port() {
    socket_t fd = ::socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = 0;
    ::bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr));
    socklen_t len = sizeof(addr);
    ::getsockname(fd, reinterpret_cast<sockaddr*>(&addr), &len);
    int port = ntohs(addr.sin_port);
    win32::close_socket(fd);
    return port;
}

static cov::HttpResp dpc_http_req(int port, const std::string& method, const std::string& path,
                                   const std::string& body = "", const std::string& extra_headers = "") {
    std::string req = method + " " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\n" + extra_headers;
    if (!body.empty() || method == "POST") {
        req += "Content-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\n";
    }
    req += "Connection: close\r\n\r\n" + body;
    return cov::http_raw(port, {req});
}

// ---- OpenAI server tests (reuse cov::chat_port()) ----

static void test_detokenize_basic() {
    auto& fx = cov::server_fixture();
    const int port = cov::chat_port();

    auto ids = cov::byte_ids(*fx.tok, "Hi");
    std::string tokens_arr = "[";
    for (size_t i = 0; i < ids.size(); ++i) {
        if (i > 0) tokens_arr += ",";
        tokens_arr += std::to_string(ids[i]);
    }
    tokens_arr += "]";

    auto r = cov::http_req(port, "POST", "/detokenize", "{\"tokens\":" + tokens_arr + "}");
    EXPECT_EQ(r.status, 200);
    auto j = json::parse(r.body);
    EXPECT_EQ(j["content"].as_str(), std::string("Hi"));
    printf("[PASS] test_detokenize_basic\n");
}

static void test_detokenize_v1_path() {
    auto& fx = cov::server_fixture();
    const int port = cov::chat_port();

    auto ids = cov::byte_ids(*fx.tok, "AB");
    std::string tokens_arr = "[";
    for (size_t i = 0; i < ids.size(); ++i) {
        if (i > 0) tokens_arr += ",";
        tokens_arr += std::to_string(ids[i]);
    }
    tokens_arr += "]";

    auto r = cov::http_req(port, "POST", "/v1/detokenize", "{\"tokens\":" + tokens_arr + "}");
    EXPECT_EQ(r.status, 200);
    auto j = json::parse(r.body);
    EXPECT_EQ(j["content"].as_str(), std::string("AB"));
    printf("[PASS] test_detokenize_v1_path\n");
}

static void test_detokenize_missing_tokens() {
    const int port = cov::chat_port();
    auto r = cov::http_req(port, "POST", "/detokenize", "{\"text\":\"hello\"}");
    EXPECT_EQ(r.status, 400);
    auto j = json::parse(r.body);
    EXPECT_TRUE(j["error"]["message"].as_str().find("tokens") != std::string::npos);
    printf("[PASS] test_detokenize_missing_tokens\n");
}

static void test_detokenize_non_array_tokens() {
    const int port = cov::chat_port();
    auto r = cov::http_req(port, "POST", "/detokenize", "{\"tokens\":\"not_array\"}");
    EXPECT_EQ(r.status, 400);
    printf("[PASS] test_detokenize_non_array_tokens\n");
}

static void test_detokenize_negative_token() {
    const int port = cov::chat_port();
    auto r = cov::http_req(port, "POST", "/detokenize", "{\"tokens\":[-1]}");
    EXPECT_EQ(r.status, 400);
    auto j = json::parse(r.body);
    EXPECT_TRUE(j["error"]["message"].as_str().find("non-negative") != std::string::npos);
    printf("[PASS] test_detokenize_negative_token\n");
}

static void test_detokenize_non_integer_token() {
    const int port = cov::chat_port();
    auto r = cov::http_req(port, "POST", "/detokenize", "{\"tokens\":[\"abc\"]}");
    EXPECT_EQ(r.status, 400);
    printf("[PASS] test_detokenize_non_integer_token\n");
}

static void test_detokenize_empty_tokens() {
    const int port = cov::chat_port();
    auto r = cov::http_req(port, "POST", "/detokenize", "{\"tokens\":[]}");
    EXPECT_EQ(r.status, 200);
    auto j = json::parse(r.body);
    EXPECT_EQ(j["content"].as_str(), std::string(""));
    printf("[PASS] test_detokenize_empty_tokens\n");
}

static void test_props_basic() {
    const int port = cov::chat_port();
    auto r = cov::http_req(port, "GET", "/props");
    EXPECT_EQ(r.status, 200);
    auto j = json::parse(r.body);
    EXPECT_TRUE(j.contains("default_generation_settings"));
    EXPECT_TRUE(j["default_generation_settings"].is_object());
    EXPECT_TRUE(j.contains("total_slots"));
    EXPECT_TRUE(j.contains("model_path"));
    EXPECT_TRUE(j.contains("n_ctx"));
    EXPECT_TRUE(j["total_slots"].is_number());
    EXPECT_TRUE(j["n_ctx"].is_number());
    printf("[PASS] test_props_basic\n");
}

static void test_completion_echo_nonstream() {
    auto& fx = cov::server_fixture();
    const int port = cov::chat_port();
    fx.model->set_script({fx.tok->eos_id});

    auto r = cov::http_req(port, "POST", "/v1/completions",
                           R"({"prompt":"Hello ","echo":true,"max_tokens":10,"temperature":0})");
    EXPECT_EQ(r.status, 200);
    auto j = json::parse(r.body);
    std::string text = j["choices"].arr.at(0)["text"].as_str();
    EXPECT_TRUE(text.rfind("Hello ", 0) == 0);
    printf("[PASS] test_completion_echo_nonstream\n");
}

static void test_completion_suffix_nonstream() {
    auto& fx = cov::server_fixture();
    const int port = cov::chat_port();
    fx.model->set_script({fx.tok->eos_id});

    auto r = cov::http_req(port, "POST", "/v1/completions",
                           R"({"prompt":"test","suffix":" END","max_tokens":10,"temperature":0})");
    EXPECT_EQ(r.status, 200);
    auto j = json::parse(r.body);
    std::string text = j["choices"].arr.at(0)["text"].as_str();
    EXPECT_TRUE(text.size() >= 4 && text.substr(text.size() - 4) == " END");
    printf("[PASS] test_completion_suffix_nonstream\n");
}

static void test_completion_echo_stream() {
    auto& fx = cov::server_fixture();
    const int port = cov::chat_port();
    fx.model->set_script({fx.tok->eos_id});

    auto r = cov::http_req(port, "POST", "/v1/completions",
                           R"({"prompt":"echo_me","echo":true,"stream":true,"max_tokens":10,"temperature":0})");
    EXPECT_EQ(r.status, 200);
    bool saw_done = false;
    auto frames = cov::sse_frames(r.body, &saw_done);
    EXPECT_TRUE(saw_done);
    EXPECT_TRUE(!frames.empty());
    std::string first_text = frames[0]["choices"].arr.at(0)["text"].as_str();
    EXPECT_EQ(first_text, std::string("echo_me"));
    printf("[PASS] test_completion_echo_stream\n");
}

static void test_completion_stream_include_usage() {
    auto& fx = cov::server_fixture();
    const int port = cov::chat_port();
    fx.model->set_script({fx.tok->eos_id});

    auto r = cov::http_req(port, "POST", "/v1/completions",
                           R"({"prompt":"test","stream":true,"stream_options":{"include_usage":true},"max_tokens":10,"temperature":0})");
    EXPECT_EQ(r.status, 200);
    bool saw_done = false;
    auto frames = cov::sse_frames(r.body, &saw_done);
    EXPECT_TRUE(saw_done);
    bool found_usage = false;
    for (const auto& f : frames) {
        if (f.contains("usage") && f["usage"].is_object()) {
            found_usage = true;
            EXPECT_TRUE(f["usage"].contains("prompt_tokens"));
            EXPECT_TRUE(f["usage"].contains("completion_tokens"));
            EXPECT_TRUE(f["usage"].contains("total_tokens"));
        }
    }
    EXPECT_TRUE(found_usage);
    printf("[PASS] test_completion_stream_include_usage\n");
}

// ---- DeepSeek server tests ----

struct DpcDeepSeekFixture {
    DpcMockBackend backend;
    Tokenizer tok;
    int port = 0;
    DeepSeekOpenAIServer* srv = nullptr;
    std::thread srv_thread;

    DpcDeepSeekFixture() {
        tok = make_dpc_tokenizer();
        port = dpc_pick_port();
        srv = new DeepSeekOpenAIServer(backend, tok, "dpc-ds-test", port);
        srv->set_bind_host("127.0.0.1");
        srv_thread = std::thread([this]() { srv->run(); });
        std::this_thread::sleep_for(std::chrono::milliseconds(80));
    }

    ~DpcDeepSeekFixture() {
        srv->request_stop();
        if (srv_thread.joinable()) srv_thread.join();
        delete srv;
    }
};

static DpcDeepSeekFixture* g_ds_fixture = nullptr;
static DpcDeepSeekFixture& ds_fixture() {
    if (!g_ds_fixture) g_ds_fixture = new DpcDeepSeekFixture;
    return *g_ds_fixture;
}

static void test_deepseek_detokenize() {
    auto& ds = ds_fixture();
    auto ids = ds.tok.encode("Hi", false);
    std::string tokens_arr = "[";
    for (size_t i = 0; i < ids.size(); ++i) {
        if (i > 0) tokens_arr += ",";
        tokens_arr += std::to_string(ids[i]);
    }
    tokens_arr += "]";

    auto r = dpc_http_req(ds.port, "POST", "/detokenize", "{\"tokens\":" + tokens_arr + "}");
    EXPECT_EQ(r.status, 200);
    auto j = json::parse(r.body);
    EXPECT_EQ(j["content"].as_str(), std::string("Hi"));
    printf("[PASS] test_deepseek_detokenize\n");
}

static void test_deepseek_props() {
    auto& ds = ds_fixture();
    auto r = dpc_http_req(ds.port, "GET", "/props");
    EXPECT_EQ(r.status, 200);
    auto j = json::parse(r.body);
    EXPECT_TRUE(j.contains("default_generation_settings"));
    EXPECT_TRUE(j.contains("total_slots"));
    EXPECT_TRUE(j.contains("model_path"));
    EXPECT_TRUE(j.contains("n_ctx"));
    EXPECT_EQ(j["model_path"].as_str(), std::string("dpc-ds-test"));
    printf("[PASS] test_deepseek_props\n");
}

static void test_deepseek_completion_basic() {
    auto& ds = ds_fixture();
    ds.backend.scripted_tokens = {'H', 'i', 3};
    for (auto& s : ds.backend.slot_step) s = 0;

    auto r = dpc_http_req(ds.port, "POST", "/v1/completions",
                          R"({"prompt":"test","max_tokens":10,"temperature":0})");
    EXPECT_EQ(r.status, 200);
    auto j = json::parse(r.body);
    EXPECT_EQ(j["object"].as_str(), std::string("text_completion"));
    EXPECT_TRUE(j.contains("choices"));
    EXPECT_TRUE(!j["choices"].arr.empty());
    EXPECT_TRUE(j.contains("usage"));
    EXPECT_TRUE(j["usage"]["prompt_tokens"].is_number());
    printf("[PASS] test_deepseek_completion_basic\n");
}

static void test_deepseek_completion_stream() {
    auto& ds = ds_fixture();
    ds.backend.scripted_tokens = {'O', 'K', 3};
    for (auto& s : ds.backend.slot_step) s = 0;

    auto r = dpc_http_req(ds.port, "POST", "/v1/completions",
                          R"({"prompt":"test","stream":true,"max_tokens":10,"temperature":0})");
    EXPECT_EQ(r.status, 200);
    bool saw_done = false;
    auto frames = cov::sse_frames(r.body, &saw_done);
    EXPECT_TRUE(saw_done);
    EXPECT_TRUE(!frames.empty());
    bool found_finish = false;
    for (const auto& f : frames) {
        if (f.contains("choices") && !f["choices"].arr.empty()) {
            auto& fr = f["choices"].arr[0]["finish_reason"];
            if (!fr.is_null() && fr.as_str() == "stop") found_finish = true;
        }
    }
    EXPECT_TRUE(found_finish);
    printf("[PASS] test_deepseek_completion_stream\n");
}

static void test_deepseek_completion_echo_suffix() {
    auto& ds = ds_fixture();
    ds.backend.scripted_tokens = {3};
    for (auto& s : ds.backend.slot_step) s = 0;

    auto r = dpc_http_req(ds.port, "POST", "/v1/completions",
                          R"({"prompt":"Hello","echo":true,"suffix":" END","max_tokens":10,"temperature":0})");
    EXPECT_EQ(r.status, 200);
    auto j = json::parse(r.body);
    std::string text = j["choices"].arr.at(0)["text"].as_str();
    EXPECT_TRUE(text.rfind("Hello", 0) == 0);
    EXPECT_TRUE(text.size() >= 4 && text.substr(text.size() - 4) == " END");
    printf("[PASS] test_deepseek_completion_echo_suffix\n");
}

static void test_deepseek_completion_stream_usage() {
    auto& ds = ds_fixture();
    ds.backend.scripted_tokens = {3};
    for (auto& s : ds.backend.slot_step) s = 0;

    auto r = dpc_http_req(ds.port, "POST", "/v1/completions",
                          R"({"prompt":"test","stream":true,"stream_options":{"include_usage":true},"max_tokens":10,"temperature":0})");
    EXPECT_EQ(r.status, 200);
    bool saw_done = false;
    auto frames = cov::sse_frames(r.body, &saw_done);
    EXPECT_TRUE(saw_done);
    bool found_usage = false;
    for (const auto& f : frames) {
        if (f.contains("usage") && f["usage"].is_object()) {
            found_usage = true;
            EXPECT_TRUE(f["usage"].contains("prompt_tokens"));
            EXPECT_TRUE(f["usage"].contains("total_tokens"));
        }
    }
    EXPECT_TRUE(found_usage);
    printf("[PASS] test_deepseek_completion_stream_usage\n");
}

} // namespace detok_props_cmpl_tests
