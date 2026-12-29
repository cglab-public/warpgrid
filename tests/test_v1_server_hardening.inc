#include "config_file.hpp"
#include "metal/metallib_decompress.hpp"

static void v1_force_rst_close(ink::socket_t fd) {
    if (fd == ink::kInvalidSocket) return;
    struct linger lg{};
    lg.l_onoff = 1;
    lg.l_linger = 0;
    ::setsockopt(fd, SOL_SOCKET, SO_LINGER, reinterpret_cast<const char*>(&lg), sizeof(lg));
    ink::win32::close_socket(fd);
}

static void test_v1_client_disconnect_aborts_prefill_and_decode() {
    ink::socket_t lfd = ::socket(AF_INET, SOCK_STREAM, 0);
    EXPECT_TRUE(lfd != ink::kInvalidSocket);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = 0;
    EXPECT_EQ(::bind(lfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)), 0);
    EXPECT_EQ(::listen(lfd, 2), 0);
    socklen_t alen = sizeof(addr);
    EXPECT_EQ(::getsockname(lfd, reinterpret_cast<sockaddr*>(&addr), &alen), 0);

    ink::socket_t cfd = ::socket(AF_INET, SOCK_STREAM, 0);
    EXPECT_EQ(::connect(cfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)), 0);
    ink::socket_t sfd = ::accept(lfd, nullptr, nullptr);
    EXPECT_TRUE(sfd != ink::kInvalidSocket);

    ink::RequestChannel ch;
    ch.client_fd.store(sfd, std::memory_order_relaxed);
    EXPECT_TRUE(!ch.check_cancelled());

    v1_force_rst_close(cfd);
    bool detected = false;
    for (int i = 0; i < 40; ++i) {
        if (ch.check_cancelled()) {
            detected = true;
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    EXPECT_TRUE(detected);
    EXPECT_TRUE(ch.cancelled.load(std::memory_order_relaxed));
    ink::win32::close_socket(sfd);
    ink::win32::close_socket(lfd);

    struct CountingCancelModel : cov::ScriptedModel {
        std::atomic<int> prefill_calls{0};
        std::atomic<int> decode_calls{0};

        void forward_prefill_only(const int32_t* toks, int T, int start_pos, int slot_id = 0) {
            prefill_calls.fetch_add(1, std::memory_order_relaxed);
            prefill_pause();
            note_prefill(slot_id, start_pos + T);
            (void)toks;
        }
        int32_t forward_and_greedy(const int32_t* toks, int T, int start_pos, int slot_id = 0) {
            prefill_calls.fetch_add(1, std::memory_order_relaxed);
            return cov::ScriptedModel::forward_and_greedy(toks, T, start_pos, slot_id);
        }
        void forward_batch_decode_greedy(const int32_t* t, const int32_t* s, const int32_t* p, int B, int32_t* out) {
            decode_calls.fetch_add(1, std::memory_order_relaxed);
            cov::ScriptedModel::forward_batch_decode_greedy(t, s, p, B, out);
        }
    };

    const std::string gguf_path = e7::tmp_path("v1_cancel_test.gguf");
    e7::TinySpec spec;
    e7::build_tiny_gguf(spec, gguf_path);
    CountingCancelModel model;
    model.quiet = true;
    model.load(gguf_path, 512, 8, 1);
    std::remove(gguf_path.c_str());

    auto& fx = cov::server_fixture();
    ink::OpenAIServer<CountingCancelModel> srv(model, *fx.tok, "cancel-test", 0);
    std::thread srv_t([&]() { srv.run(); });
    for (int i = 0; i < 100 && srv.bound_port() == 0; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    int port = srv.bound_port();
    EXPECT_TRUE(port > 0);

    auto connect_and_send = [&](const std::string& req) -> ink::socket_t {
        ink::socket_t fd = ::socket(AF_INET, SOCK_STREAM, 0);
        sockaddr_in ca{};
        ca.sin_family = AF_INET;
        ca.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        ca.sin_port = htons(static_cast<uint16_t>(port));
        if (::connect(fd, reinterpret_cast<sockaddr*>(&ca), sizeof(ca)) != 0) {
            ink::win32::close_socket(fd);
            return ink::kInvalidSocket;
        }
        (void)::send(fd, req.data(), static_cast<int>(req.size()), 0);
        return fd;
    };

    {
        model.prefill_calls.store(0);
        model.decode_calls.store(0);
        model.set_script({42}, 0, 15);
        std::string body = R"({"messages":[{"role":"user","content":"hi"}],"stream":true,"max_tokens":120,"temperature":0.0})";
        std::string req = "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: " +
                          std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body;
        ink::socket_t fd = connect_and_send(req);
        EXPECT_TRUE(fd != ink::kInvalidSocket);
        char buf[512];
        ssize_t nr = ::recv(fd, buf, sizeof(buf), 0);
        EXPECT_TRUE(nr > 0);
        v1_force_rst_close(fd);

        for (int i = 0; i < 80 && srv.active_connections() > 0; ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(15));
        }
        EXPECT_TRUE(model.decode_calls.load() < 40);
    }

    {
        model.prefill_calls.store(0);
        model.decode_calls.store(0);
        model.set_script({42}, 25, 5);
        std::string long_msg(180, 'a');
        std::string body = "{\"messages\":[{\"role\":\"user\",\"content\":\"" + long_msg +
                           "\"}],\"stream\":false,\"max_tokens\":50,\"temperature\":0.0}";
        std::string req = "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: " +
                          std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body;
        ink::socket_t fd = connect_and_send(req);
        EXPECT_TRUE(fd != ink::kInvalidSocket);
        for (int i = 0; i < 40 && model.prefill_calls.load() < 2; ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        v1_force_rst_close(fd);
        for (int i = 0; i < 100 && srv.active_connections() > 0; ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(15));
        }
        EXPECT_EQ(model.decode_calls.load(), 0);
    }

    {
        model.prefill_calls.store(0);
        model.decode_calls.store(0);
        model.set_script({42}, 0, 15);
        std::string body = R"({"prompt":"hello","stream":false,"max_tokens":120,"temperature":0.0})";
        std::string req = "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: " +
                          std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body;
        ink::socket_t fd = connect_and_send(req);
        EXPECT_TRUE(fd != ink::kInvalidSocket);
        for (int i = 0; i < 40 && model.decode_calls.load() < 2; ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        v1_force_rst_close(fd);
        for (int i = 0; i < 100 && srv.active_connections() > 0; ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(15));
        }
        EXPECT_TRUE(model.decode_calls.load() < 40);
    }

    model.set_script({42, fx.tok->eos_id}, 0, 0);
    auto r_ok = cov::http_req(port, "POST", "/v1/chat/completions",
                              cov::chat_body("still works", "\"temperature\":0.0,\"max_tokens\":2"));
    EXPECT_EQ(r_ok.status, 200);

    srv.request_stop();
    srv_t.join();
}

static void test_v1_graceful_drain_rejects_all_v1_routes_and_waits_for_inflight() {
    struct DrainTestServer : public ink::HttpServerBase {
        std::atomic<bool> in_chat{false};
        std::atomic<bool> release_chat{false};
        std::atomic<bool> chat_completed{false};

        explicit DrainTestServer(int port)
            : ink::HttpServerBase("drain-model", port, "", "", false, "", "test", 1, 512, false) {}

        void log_listening() const override {}

        void handle_chat(ink::socket_t fd, const json::Value&) override {
            in_chat.store(true, std::memory_order_release);
            for (int i = 0; i < 200 && !release_chat.load(std::memory_order_acquire); ++i) {
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
            send_json(fd, 200, R"({"ok":true})");
            chat_completed.store(true, std::memory_order_release);
        }
        void handle_completion(ink::socket_t fd, const json::Value&) override {
            send_json(fd, 200, R"({"ok":true})");
        }
        void handle_tokenize(ink::socket_t fd, const json::Value&, const std::string&) override {
            send_json(fd, 200, R"({"tokens":[]})");
        }
    };

    DrainTestServer srv(0);
    EXPECT_EQ(srv.drain_timeout_ms(), 30000);
    srv.set_drain_timeout_ms(2000);
    EXPECT_EQ(srv.drain_timeout_ms(), 2000);

    std::thread srv_t([&]() { srv.run(); });
    for (int i = 0; i < 100 && srv.bound_port() == 0; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    int port = srv.bound_port();
    EXPECT_TRUE(port > 0);
    EXPECT_EQ(cov::http_req(port, "GET", "/health").status, 200);
    EXPECT_EQ(cov::http_req(port, "GET", "/v1/models").status, 200);

    cov::HttpResp inflight_resp;
    std::thread inflight_t([&]() {
        inflight_resp = cov::http_req(port, "POST", "/v1/chat/completions",
                                      R"({"messages":[{"role":"user","content":"slow"}]})");
    });
    for (int i = 0; i < 100 && !srv.in_chat.load(std::memory_order_acquire); ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    EXPECT_TRUE(srv.in_chat.load(std::memory_order_acquire));

    std::thread shutdown_t([&]() {
        srv.request_graceful_shutdown("SIGTERM drain");
    });
    for (int i = 0; i < 100 && !srv.is_draining(); ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    EXPECT_TRUE(srv.is_draining());
    EXPECT_EQ(cov::http_req(port, "GET", "/health").status, 503);
    EXPECT_EQ(cov::http_req(port, "GET", "/v1/models").status, 503);
    EXPECT_EQ(cov::http_req(port, "POST", "/v1/tokenize", R"({"text":"hi"})").status, 503);
    EXPECT_EQ(cov::http_req(port, "POST", "/v1/completions", R"({"prompt":"hi"})").status, 503);
    EXPECT_EQ(cov::http_req(port, "POST", "/v1/messages",
                            R"({"model":"m","max_tokens":8,"messages":[{"role":"user","content":"hi"}]})").status, 503);
    EXPECT_EQ(cov::http_req(port, "POST", "/v1/messages/count_tokens",
                            R"({"model":"m","messages":[{"role":"user","content":"hi"}]})").status, 503);
    EXPECT_EQ(cov::http_req(port, "POST", "/v1/chat/completions",
                            R"({"messages":[{"role":"user","content":"new"}]})").status, 503);

    srv.release_chat.store(true, std::memory_order_release);
    inflight_t.join();
    shutdown_t.join();
    srv_t.join();
    EXPECT_TRUE(srv.chat_completed.load(std::memory_order_acquire));
    EXPECT_EQ(inflight_resp.status, 200);
}

static void test_v1_declarative_config_json_and_kv_parsing_and_overrides() {
    const std::string json_cfg = R"({
        "model": "/models/dory2",
        "host": "0.0.0.0",
        "port": 9000,
        "max_seq_len": 262144,
        "max_slots": 4,
        "drain_timeout_ms": 45000,
        "default_temp": 0.6,
        "api_key": "secret-token",
        "verbose": true,
        "no_dashboard": false,
        "expert_peer": ["10.0.0.2:9100", "10.0.0.3:9100"]
    })";
    ink::ParsedConfigFile parsed;
    std::string err;
    EXPECT_TRUE(ink::parse_config_content(json_cfg, "serve.json", parsed, err));
    EXPECT_TRUE(err.empty());
    EXPECT_TRUE(parsed.entries.size() >= 10u);

    const std::string kv_cfg =
        "# WarpGrid declarative config\n"
        "[server]\n"
        "model = \"/models/qwen4\"\n"
        "port = 8888\n"
        "max-seq-len = 262144\n"
        "max_slots = 4\n"
        "drain_timeout_ms = 15000\n"
        "verbose = true\n"
        "no_dashboard = false\n"
        "expert_peer = [\"10.0.0.5:9000\", \"10.0.0.6:9000\"]\n";
    ink::ParsedConfigFile parsed_kv;
    EXPECT_TRUE(ink::parse_config_content(kv_cfg, "serve.toml", parsed_kv, err));
    EXPECT_TRUE(err.empty());

    ink::ParsedConfigFile bad_key;
    EXPECT_TRUE(!ink::parse_config_content(R"({"nonexistent_option": 123})", "bad.json", bad_key, err));
    EXPECT_TRUE(err.find("nonexistent-option") != std::string::npos || err.find("unknown") != std::string::npos);

    ink::ParsedConfigFile bad_type;
    EXPECT_TRUE(!ink::parse_config_content(R"({"verbose": "yes_please"})", "bad.json", bad_type, err));
    EXPECT_TRUE(!err.empty());

    ink::ParsedConfigFile missing;
    EXPECT_TRUE(!ink::load_config_file("/tmp/warpgrid_nonexistent_config_999999.json", missing, err));
    EXPECT_TRUE(!err.empty());

    std::string tmp_path = "/tmp/warpgrid_test_cfg_" + std::to_string(static_cast<unsigned long long>(::getpid())) + ".json";
    {
        std::ofstream ofs(tmp_path);
        ofs << json_cfg;
    }
    std::vector<std::string> raw_args = {
        "warpgrid", "--config", tmp_path, "--port", "9999", "--max-slots", "8", "--print-config"
    };
    std::vector<char*> argv_ptrs;
    for (auto& s : raw_args) argv_ptrs.push_back(s.data());

    std::vector<std::string> expanded;
    std::string cfg_path;
    bool print_cfg = false;
    EXPECT_TRUE(ink::expand_config_argv(static_cast<int>(argv_ptrs.size()), argv_ptrs.data(),
                                        expanded, cfg_path, print_cfg, err));
    EXPECT_EQ(cfg_path, tmp_path);
    EXPECT_TRUE(print_cfg);
    EXPECT_TRUE(expanded.size() > 6u);

    std::string resolved_json = ink::format_resolved_config_json(expanded, cfg_path);
    auto j = json::parse(resolved_json);
    EXPECT_EQ(j["port"].as_str(), std::string("9999"));
    EXPECT_EQ(j["max-slots"].as_str(), std::string("8"));
    EXPECT_EQ(j["model"].as_str(), std::string("/models/dory2"));
    EXPECT_EQ(j["drain-timeout-ms"].as_str(), std::string("45000"));
    EXPECT_EQ(j["api-key"].as_str(), std::string("***"));
    EXPECT_TRUE(resolved_json.find("secret-token") == std::string::npos);

    std::string tmp_edge = "/tmp/warpgrid_test_edge_" + std::to_string(static_cast<unsigned long long>(::getpid())) + ".json";
    {
        std::ofstream ofs(tmp_edge);
        ofs << R"({"api_key_file":"/nonexistent/old.key","pp_spec_batch":false,"api_key":"--dash-secret"})";
    }
    std::vector<std::string> edge_args = {
        "warpgrid", "--config", tmp_edge, "--api-key-file", "/valid/new.key", "--print-config"
    };
    std::vector<char*> edge_ptrs;
    for (auto& s : edge_args) edge_ptrs.push_back(s.data());
    std::vector<std::string> edge_expanded;
    std::string edge_cfg_path;
    bool edge_print = false;
    EXPECT_TRUE(ink::expand_config_argv(static_cast<int>(edge_ptrs.size()), edge_ptrs.data(),
                                        edge_expanded, edge_cfg_path, edge_print, err));
    bool saw_old_key_file = false;
    bool saw_no_pp_spec = false;
    for (const auto& tok : edge_expanded) {
        if (tok == "/nonexistent/old.key") saw_old_key_file = true;
        if (tok == "--no-pp-spec-batch") saw_no_pp_spec = true;
    }
    EXPECT_TRUE(!saw_old_key_file);
    EXPECT_TRUE(saw_no_pp_spec);
    std::string edge_json = ink::format_resolved_config_json(edge_expanded, edge_cfg_path);
    auto ej = json::parse(edge_json);
    EXPECT_EQ(ej["api-key"].as_str(), std::string("***"));
    EXPECT_TRUE(edge_json.find("--dash-secret") == std::string::npos);
    std::remove(tmp_edge.c_str());

    std::remove(tmp_path.c_str());
}

static void test_v1_metallib_zlib_decompress_roundtrip_and_errors() {
#ifdef WARPGRID_HAS_ZLIB
    std::vector<uint8_t> raw(65536);
    for (size_t i = 0; i < raw.size(); ++i) {
        raw[i] = static_cast<uint8_t>((i * 31u + (i >> 4)) & 0xFFu);
    }
    uLongf comp_cap = ::compressBound(static_cast<uLong>(raw.size()));
    std::vector<unsigned char> comp(comp_cap);
    EXPECT_EQ(::compress2(comp.data(), &comp_cap, raw.data(), static_cast<uLong>(raw.size()), Z_BEST_COMPRESSION), Z_OK);
    comp.resize(comp_cap);

    std::vector<uint8_t> decoded;
    std::string err;
    EXPECT_TRUE(ink::metal::decompress_metallib(comp.data(), comp.size(), raw.size(), decoded, err));
    EXPECT_TRUE(err.empty());
    EXPECT_EQ(decoded.size(), raw.size());
    EXPECT_TRUE(std::memcmp(decoded.data(), raw.data(), raw.size()) == 0);

    EXPECT_TRUE(!ink::metal::decompress_metallib(comp.data(), comp.size(), raw.size() + 16, decoded, err));
    EXPECT_TRUE(!err.empty());

    std::vector<unsigned char> corrupt = comp;
    corrupt[corrupt.size() / 2] ^= 0xFFu;
    EXPECT_TRUE(!ink::metal::decompress_metallib(corrupt.data(), corrupt.size(), raw.size(), decoded, err));
    EXPECT_TRUE(!err.empty());

    EXPECT_TRUE(!ink::metal::decompress_metallib(nullptr, 0, 100, decoded, err));
    EXPECT_TRUE(!ink::metal::decompress_metallib(comp.data(), comp.size(), 0, decoded, err));
#endif
}
