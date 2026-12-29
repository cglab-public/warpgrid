namespace mask_historical_tools_tests {
using namespace ink;

static Tokenizer make_mask_tools_tokenizer() {
    Tokenizer tok;
    std::vector<std::string> vocab(128);
    for (int i = 0; i < 128; ++i) {
        if (i == 32) vocab[i] = "\xC4\xA0";
        else if (i > 32 && i < 127) vocab[i] = std::string(1, static_cast<char>(i));
        else if (i == 10) vocab[i] = "\xC4\x8A";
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

static json::Value make_openai_tool_trace(int turns, size_t payload_repeat) {
    json::Value req;
    req["model"] = json::Value{json::Value::String, false, 0, "dory2-test"};
    req["messages"].type = json::Value::Array;

    json::Value sys;
    sys["role"] = json::Value{json::Value::String, false, 0, "system"};
    sys["content"] = json::Value{json::Value::String, false, 0, "You are a coding agent."};
    req["messages"].arr.push_back(std::move(sys));

    json::Value usr;
    usr["role"] = json::Value{json::Value::String, false, 0, "user"};
    usr["content"] = json::Value{json::Value::String, false, 0, "Inspect the repository and fix the bug."};
    req["messages"].arr.push_back(std::move(usr));

    for (int t = 0; t < turns; ++t) {
        const std::string call_id = "call_" + std::to_string(t);
        const std::string tool_name = "read_file";
        const std::string args = "{\"path\":\"src/module_" + std::to_string(t) + ".cpp\"}";

        json::Value asst;
        asst["role"] = json::Value{json::Value::String, false, 0, "assistant"};
        asst["content"] = json::Value{json::Value::String, false, 0, "Checking file " + std::to_string(t)};
        asst["tool_calls"].type = json::Value::Array;
        json::Value tc;
        tc["id"] = json::Value{json::Value::String, false, 0, call_id};
        tc["type"] = json::Value{json::Value::String, false, 0, "function"};
        tc["function"]["name"] = json::Value{json::Value::String, false, 0, tool_name};
        tc["function"]["arguments"] = json::Value{json::Value::String, false, 0, args};
        asst["tool_calls"].arr.push_back(std::move(tc));
        req["messages"].arr.push_back(std::move(asst));

        std::string body = "PAYLOAD_TURN_" + std::to_string(t) + "_";
        for (size_t r = 0; r < payload_repeat; ++r) {
            body += "line_" + std::to_string(r) + ": int val = compute_metric(alpha, beta, gamma);\n";
        }
        json::Value tool_msg;
        tool_msg["role"] = json::Value{json::Value::String, false, 0, "tool"};
        tool_msg["tool_call_id"] = json::Value{json::Value::String, false, 0, call_id};
        tool_msg["name"] = json::Value{json::Value::String, false, 0, tool_name};
        tool_msg["content"] = json::Value{json::Value::String, false, 0, body};
        req["messages"].arr.push_back(std::move(tool_msg));
    }
    return req;
}

static json::Value make_anthropic_tool_trace(int turns, size_t payload_repeat) {
    json::Value req;
    req["model"] = json::Value{json::Value::String, false, 0, "dory2-test"};
    req["max_tokens"] = json::Value{json::Value::Number, false, 32.0};
    req["system"] = json::Value{json::Value::String, false, 0, "You are a coding agent."};
    req["messages"].type = json::Value::Array;

    json::Value usr0;
    usr0["role"] = json::Value{json::Value::String, false, 0, "user"};
    usr0["content"] = json::Value{json::Value::String, false, 0, "Inspect the repository."};
    req["messages"].arr.push_back(std::move(usr0));

    for (int t = 0; t < turns; ++t) {
        const std::string call_id = "toolu_" + std::to_string(t);
        json::Value asst;
        asst["role"] = json::Value{json::Value::String, false, 0, "assistant"};
        asst["content"].type = json::Value::Array;
        json::Value tu;
        tu["type"] = json::Value{json::Value::String, false, 0, "tool_use"};
        tu["id"] = json::Value{json::Value::String, false, 0, call_id};
        tu["name"] = json::Value{json::Value::String, false, 0, "grep_files"};
        tu["input"]["query"] = json::Value{json::Value::String, false, 0, "needle_" + std::to_string(t)};
        asst["content"].arr.push_back(std::move(tu));
        req["messages"].arr.push_back(std::move(asst));

        std::string body = "ANTHROPIC_BODY_" + std::to_string(t) + "_";
        for (size_t r = 0; r < payload_repeat; ++r) {
            body += "match_" + std::to_string(r) + ": src/file.cpp:42: return status_ok;\n";
        }
        json::Value tr_msg;
        tr_msg["role"] = json::Value{json::Value::String, false, 0, "user"};
        tr_msg["content"].type = json::Value::Array;
        json::Value blk;
        blk["type"] = json::Value{json::Value::String, false, 0, "tool_result"};
        blk["tool_use_id"] = json::Value{json::Value::String, false, 0, call_id};
        blk["content"] = json::Value{json::Value::String, false, 0, body};
        tr_msg["content"].arr.push_back(std::move(blk));
        req["messages"].arr.push_back(std::move(tr_msg));
    }
    return req;
}

static void test_config_defaults_and_parsing() {
    PrefillScoutConfig def;
    EXPECT_TRUE(!def.mask_historical_tools);
    EXPECT_EQ(def.mask_historical_tools_keep, 2);

    PrefillScoutConfig clamp_lo = def;
    clamp_lo.mask_historical_tools = true;
    clamp_lo.mask_historical_tools_keep = 0;
    PrefillScout scout_lo(clamp_lo);
    EXPECT_TRUE(scout_lo.mask_historical_tools_enabled());
    EXPECT_EQ(scout_lo.mask_historical_tools_keep(), 1);

    PrefillScoutConfig clamp_hi = def;
    clamp_hi.mask_historical_tools_keep = 9;
    PrefillScout scout_hi(clamp_hi);
    EXPECT_TRUE(!scout_hi.mask_historical_tools_enabled());
    EXPECT_EQ(scout_hi.mask_historical_tools_keep(), 4);

    ToolMaskingConfig parsed;
    std::string err, param;

    {
        json::Value req = json::parse(R"({"messages":[]})");
        EXPECT_TRUE(parse_tool_masking_config(req, def, parsed, err, param));
        EXPECT_TRUE(!parsed.enabled);
        EXPECT_EQ(parsed.keep_latest, 2);
    }
    {
        json::Value req = json::parse(R"({"mask_historical_tools":true,"mask_historical_tools_keep":3})");
        EXPECT_TRUE(parse_tool_masking_config(req, def, parsed, err, param));
        EXPECT_TRUE(parsed.enabled);
        EXPECT_EQ(parsed.keep_latest, 3);
    }
    {
        json::Value req = json::parse(R"({"mask_historical_tools_keep":1})");
        EXPECT_TRUE(parse_tool_masking_config(req, def, parsed, err, param));
        EXPECT_TRUE(!parsed.enabled);
        EXPECT_EQ(parsed.keep_latest, 1);
    }
    {
        PrefillScoutConfig srv_on = def;
        srv_on.mask_historical_tools = true;
        srv_on.mask_historical_tools_keep = 3;
        json::Value req = json::parse(R"({"mask_historical_tools":false})");
        EXPECT_TRUE(parse_tool_masking_config(req, srv_on, parsed, err, param));
        EXPECT_TRUE(!parsed.enabled);
        EXPECT_EQ(parsed.keep_latest, 3);
    }
    {
        json::Value req = json::parse(R"({"mask_historical_tools":true,"mask_historical_tools_keep":99})");
        EXPECT_TRUE(parse_tool_masking_config(req, def, parsed, err, param));
        EXPECT_TRUE(parsed.enabled);
        EXPECT_EQ(parsed.keep_latest, 4);
    }
    {
        json::Value req = json::parse(R"({"mask_historical_tools":"yes"})");
        EXPECT_TRUE(!parse_tool_masking_config(req, def, parsed, err, param));
        EXPECT_EQ(param, std::string("mask_historical_tools"));
    }
    {
        json::Value req = json::parse(R"({"mask_historical_tools":true,"mask_historical_tools_keep":1.5})");
        EXPECT_TRUE(!parse_tool_masking_config(req, def, parsed, err, param));
        EXPECT_EQ(param, std::string("mask_historical_tools_keep"));
    }
    {
        EXPECT_TRUE(detail::lookup_config_key("mask-historical-tools") == ConfigKeyKind::Bool);
        EXPECT_TRUE(detail::lookup_config_key("mask-historical-tools-keep") == ConfigKeyKind::Value);
    }
}

static void test_openai_and_anthropic_masking_keep_k_and_utf8() {
    json::Value base = make_openai_tool_trace(6, 4);
    const std::string base_dump = json::dump(base);

    {
        json::Value off_copy = base;
        ToolMaskingConfig off_cfg{false, 2};
        ToolMaskingStats st = mask_historical_tool_responses(off_copy, off_cfg);
        EXPECT_TRUE(!st.applied);
        EXPECT_EQ(json::dump(off_copy), base_dump);
    }

    for (int k = 1; k <= 4; ++k) {
        json::Value req = base;
        ToolMaskingConfig cfg{true, k};
        ToolMaskingStats st = mask_historical_tool_responses(req, cfg);
        EXPECT_TRUE(st.applied);
        EXPECT_EQ(st.total_tool_messages, 6);
        EXPECT_EQ(st.masked_tool_messages, 6 - k);
        EXPECT_TRUE(st.masked_bytes < st.original_bytes);

        int seen_tool = 0;
        for (const auto& msg : req["messages"].arr) {
            const std::string& role = msg["role"].as_str();
            if (role == "assistant") {
                EXPECT_TRUE(msg.contains("tool_calls"));
                EXPECT_EQ(msg["tool_calls"].arr[0]["function"]["name"].as_str(), std::string("read_file"));
            } else if (role == "tool") {
                const std::string expected_id = "call_" + std::to_string(seen_tool);
                EXPECT_EQ(msg["tool_call_id"].as_str(), expected_id);
                EXPECT_EQ(msg["name"].as_str(), std::string("read_file"));
                if (seen_tool < 6 - k) {
                    EXPECT_EQ(msg["content"].as_str(), std::string(kMaskedToolResponsePlaceholder));
                } else {
                    EXPECT_TRUE(msg["content"].as_str().find("PAYLOAD_TURN_" + std::to_string(seen_tool) + "_") != std::string::npos);
                }
                ++seen_tool;
            }
        }
        EXPECT_EQ(seen_tool, 6);
    }

    {
        json::Value utf8_req = make_openai_tool_trace(4, 2);
        utf8_req["messages"].arr[3]["content"] = json::Value{
            json::Value::String, false, 0, "caf\xc3\xa9 \xe6\x97\xa5\xe6\x9c\xac\xe8\xaa\x9e \xf0\x9f\x9a\x80 \"quoted\" \\n"};
        utf8_req["messages"].arr[9]["content"] = json::Value{
            json::Value::String, false, 0, "kept \xc3\xa9 \xe4\xb8\xad\xe6\x96\x87 \xf0\x9f\x94\xa5 \"json\""};
        ToolMaskingStats st = mask_historical_tool_responses(utf8_req, ToolMaskingConfig{true, 2});
        EXPECT_TRUE(st.applied);
        const std::string serialized = json::dump(utf8_req);
        json::Value reparsed = json::parse(serialized);
        EXPECT_EQ(reparsed["messages"].arr[3]["content"].as_str(), std::string(kMaskedToolResponsePlaceholder));
        EXPECT_EQ(reparsed["messages"].arr[9]["content"].as_str(),
                  std::string("kept \xc3\xa9 \xe4\xb8\xad\xe6\x96\x87 \xf0\x9f\x94\xa5 \"json\""));
    }

    {
        json::Value t4 = make_openai_tool_trace(4, 3);
        json::Value t5 = make_openai_tool_trace(5, 3);
        mask_historical_tool_responses(t4, ToolMaskingConfig{true, 2});
        mask_historical_tool_responses(t5, ToolMaskingConfig{true, 2});
        for (size_t idx = 0; idx < 6; ++idx) {
            EXPECT_EQ(json::dump(t4["messages"].arr[idx]), json::dump(t5["messages"].arr[idx]));
        }
    }

    {
        json::Value anth = make_anthropic_tool_trace(5, 3);
        anth["mask_historical_tools"] = json::Value{json::Value::Bool, true};
        anth["mask_historical_tools_keep"] = json::Value{json::Value::Number, false, 2.0};
        json::Value direct_copy = anth;
        ToolMaskingStats dst = mask_historical_tool_responses(direct_copy, ToolMaskingConfig{true, 2});
        EXPECT_TRUE(dst.applied);
        EXPECT_EQ(dst.total_tool_messages, 5);
        EXPECT_EQ(dst.masked_tool_messages, 3);
        EXPECT_EQ(direct_copy["messages"].arr[2]["content"].arr[0]["content"].as_str(),
                  std::string(kMaskedToolResponsePlaceholder));
        EXPECT_EQ(direct_copy["messages"].arr[2]["content"].arr[0]["tool_use_id"].as_str(),
                  std::string("toolu_0"));
        EXPECT_TRUE(direct_copy["messages"].arr[10]["content"].arr[0]["content"].as_str().find("ANTHROPIC_BODY_4_") != std::string::npos);

        json::Value openai_out;
        std::string err;
        EXPECT_TRUE(translate_anthropic_messages_request(anth, openai_out, err, true));
        EXPECT_TRUE(openai_out.contains("mask_historical_tools"));
        EXPECT_TRUE(openai_out["mask_historical_tools"].as_bool(false));
        EXPECT_EQ(openai_out["mask_historical_tools_keep"].as_int(0), 2);

        json::Value anth_extra = make_anthropic_tool_trace(4, 2);
        anth_extra["extra_body"]["mask_historical_tools"] = json::Value{json::Value::Bool, false};
        anth_extra["extra_body"]["mask_historical_tools_keep"] = json::Value{json::Value::Number, false, 1.0};
        json::Value openai_extra;
        EXPECT_TRUE(translate_anthropic_messages_request(anth_extra, openai_extra, err, true));
        EXPECT_TRUE(openai_extra.contains("mask_historical_tools"));
        EXPECT_TRUE(!openai_extra["mask_historical_tools"].as_bool(true));
        EXPECT_EQ(openai_extra["mask_historical_tools_keep"].as_int(0), 1);
    }
}

static void test_realistic_multiturn_trace_kv_reduction() {
    Tokenizer tok = make_mask_tools_tokenizer();
    json::Value full_req = make_openai_tool_trace(12, 32);
    json::Value masked_req = full_req;

    const auto full_ids = tok.encode_chat(full_req);
    ToolMaskingStats st = mask_historical_tool_responses(masked_req, ToolMaskingConfig{true, 2});
    EXPECT_TRUE(st.applied);
    EXPECT_EQ(st.total_tool_messages, 12);
    EXPECT_EQ(st.masked_tool_messages, 10);
    const auto masked_ids = tok.encode_chat(masked_req);

    EXPECT_TRUE(masked_ids.size() * 2 <= full_ids.size());
    const double reduction = 1.0 - (static_cast<double>(masked_ids.size()) / static_cast<double>(full_ids.size()));
    EXPECT_TRUE(reduction >= 0.50);
}

struct MockToolMaskModel {
    openai_sampling_parity_tests::MockCfg cfg;
    int max_slots = 4;
    int max_seq_len = 32768;
    int max_batch_tokens = 4096;
    int num_kv_blocks = 512;
    int num_snapshots = 8;
    int draft_k = 0;
    int tp_size = 1;
    std::string dflash2_dir;

    std::vector<int32_t> last_prompt_ids;

    std::string backend_name() const { return "mock-mask-tools"; }
    bool has_vision() const { return false; }
    int max_dspark_slots() const { return 0; }
    int dspark_swa_window() const { return 0; }
    bool ssd_cache_enabled() const { return false; }
    bool snapshots_include_dspark() const { return false; }

    void set_common_prefix_pages(int) {}
    void set_slot_block_table(int, const int32_t*, int) {}
    void reset_cache(int) {}
    void save_boundary_snapshot(int, int32_t) {}
    bool restore_boundary_snapshot(int, int32_t) { return true; }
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

    void record_prefill(const int32_t* toks, int T, int start_pos) {
        if (start_pos == 0) {
            last_prompt_ids.assign(toks, toks + T);
        } else {
            last_prompt_ids.insert(last_prompt_ids.end(), toks, toks + T);
        }
    }

    void forward_logits(const int32_t* toks, int T, int start_pos, std::vector<float>& logits, int) {
        if (T > 1) record_prefill(toks, T, start_pos);
        logits.assign(cfg.unpadded_vocab_size, -12.0f);
        logits[(T > 1) ? static_cast<int>('O') : 3] = 12.0f;
    }

    int32_t forward_and_greedy(const int32_t* toks, int T, int start_pos, int) {
        if (T > 1) record_prefill(toks, T, start_pos);
        return (T > 1) ? static_cast<int32_t>('O') : 3;
    }

    void forward_batch_decode_logits(const int32_t*, const int32_t*, const int32_t*, int B, std::vector<float>& out) {
        out.assign(static_cast<size_t>(B) * cfg.unpadded_vocab_size, -12.0f);
        for (int b = 0; b < B; ++b) {
            out[static_cast<size_t>(b) * cfg.unpadded_vocab_size + 3] = 12.0f;
        }
    }

    void forward_batch_decode_greedy(const int32_t*, const int32_t*, const int32_t*, int B, int32_t* out) {
        for (int b = 0; b < B; ++b) out[b] = 3;
    }
};

static std::string decode_ids_ascii(const Tokenizer& tok, const std::vector<int32_t>& ids) {
    std::string out;
    for (int32_t id : ids) out += tok.decode_token(id, false);
    return out;
}

static void test_openai_server_http_masking_openai_and_anthropic() {
    Tokenizer tok = make_mask_tools_tokenizer();
    MockToolMaskModel model;
    model.cfg.unpadded_vocab_size = 128;

    const int port = openai_sampling_parity_tests::pick_free_port();
    OpenAIServer<MockToolMaskModel> srv(model, tok, "dory2-test", port,
                                        "", "", 0.0f, 1.0f, false, false);
    srv.set_bind_host("127.0.0.1");
    std::thread th([&]() { srv.run(); });
    struct ServerGuard {
        OpenAIServer<MockToolMaskModel>& s;
        std::thread& t;
        ~ServerGuard() {
            s.request_stop();
            if (t.joinable()) t.join();
        }
    } guard{srv, th};

    for (int i = 0; i < 80; ++i) {
        std::string h = openai_sampling_parity_tests::http_request(port, "GET", "/health");
        if (h.find("200 OK") != std::string::npos) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }

    json::Value openai_trace = make_openai_tool_trace(8, 24);
    openai_trace["max_tokens"] = json::Value{json::Value::Number, false, 16.0};
    openai_trace["temperature"] = json::Value{json::Value::Number, false, 0.0};

    int baseline_prompt_tokens = 0;
    {
        std::string raw = openai_sampling_parity_tests::http_request(
            port, "POST", "/v1/chat/completions", json::dump(openai_trace));
        EXPECT_TRUE(raw.find("200 OK") != std::string::npos);
        json::Value resp = json::parse(openai_sampling_parity_tests::http_body(raw));
        baseline_prompt_tokens = resp["usage"]["prompt_tokens"].as_int();
        const std::string decoded = decode_ids_ascii(tok, model.last_prompt_ids);
        EXPECT_TRUE(decoded.find("PAYLOAD_TURN_0_") != std::string::npos);
        EXPECT_TRUE(decoded.find("PAYLOAD_TURN_7_") != std::string::npos);
    }

    {
        json::Value masked_trace = openai_trace;
        masked_trace["mask_historical_tools"] = json::Value{json::Value::Bool, true};
        masked_trace["mask_historical_tools_keep"] = json::Value{json::Value::Number, false, 2.0};
        std::string raw = openai_sampling_parity_tests::http_request(
            port, "POST", "/v1/chat/completions", json::dump(masked_trace));
        EXPECT_TRUE(raw.find("200 OK") != std::string::npos);
        json::Value resp = json::parse(openai_sampling_parity_tests::http_body(raw));
        const int masked_prompt_tokens = resp["usage"]["prompt_tokens"].as_int();
        EXPECT_TRUE(masked_prompt_tokens * 2 <= baseline_prompt_tokens);
        const std::string decoded = decode_ids_ascii(tok, model.last_prompt_ids);
        EXPECT_TRUE(decoded.find("PAYLOAD_TURN_0_") == std::string::npos);
        EXPECT_TRUE(decoded.find("PAYLOAD_TURN_5_") == std::string::npos);
        EXPECT_TRUE(decoded.find("PAYLOAD_TURN_6_") != std::string::npos);
        EXPECT_TRUE(decoded.find("PAYLOAD_TURN_7_") != std::string::npos);
        EXPECT_TRUE(decoded.find(kMaskedToolResponsePlaceholder) != std::string::npos);
    }

    {
        json::Value anth_trace = make_anthropic_tool_trace(8, 24);
        std::string raw_base = openai_sampling_parity_tests::http_request(
            port, "POST", "/v1/messages", json::dump(anth_trace));
        EXPECT_TRUE(raw_base.find("200 OK") != std::string::npos);
        json::Value rbase = json::parse(openai_sampling_parity_tests::http_body(raw_base));
        const int anth_base_tokens = rbase["usage"]["input_tokens"].as_int() +
                                     rbase["usage"]["cache_read_input_tokens"].as_int();

        anth_trace["mask_historical_tools"] = json::Value{json::Value::Bool, true};
        anth_trace["mask_historical_tools_keep"] = json::Value{json::Value::Number, false, 1.0};
        std::string raw_masked = openai_sampling_parity_tests::http_request(
            port, "POST", "/v1/messages", json::dump(anth_trace));
        EXPECT_TRUE(raw_masked.find("200 OK") != std::string::npos);
        json::Value rmasked = json::parse(openai_sampling_parity_tests::http_body(raw_masked));
        const int anth_masked_tokens = rmasked["usage"]["input_tokens"].as_int() +
                                       rmasked["usage"]["cache_read_input_tokens"].as_int();
        EXPECT_TRUE(anth_masked_tokens * 2 <= anth_base_tokens);
        const std::string decoded = decode_ids_ascii(tok, model.last_prompt_ids);
        EXPECT_TRUE(decoded.find("ANTHROPIC_BODY_0_") == std::string::npos);
        EXPECT_TRUE(decoded.find("ANTHROPIC_BODY_6_") == std::string::npos);
        EXPECT_TRUE(decoded.find("ANTHROPIC_BODY_7_") != std::string::npos);

        std::string raw_ct = openai_sampling_parity_tests::http_request(
            port, "POST", "/v1/messages/count_tokens", json::dump(anth_trace));
        EXPECT_TRUE(raw_ct.find("200 OK") != std::string::npos);
        json::Value rct = json::parse(openai_sampling_parity_tests::http_body(raw_ct));
        EXPECT_EQ(rct["input_tokens"].as_int(), anth_masked_tokens);
    }

    {
        PrefillScoutConfig scfg;
        scfg.mask_historical_tools = true;
        scfg.mask_historical_tools_keep = 2;
        srv.set_prefill_scout(scfg);

        std::string raw_on = openai_sampling_parity_tests::http_request(
            port, "POST", "/v1/chat/completions", json::dump(openai_trace));
        EXPECT_TRUE(raw_on.find("200 OK") != std::string::npos);
        json::Value ron = json::parse(openai_sampling_parity_tests::http_body(raw_on));
        EXPECT_TRUE(ron["usage"]["prompt_tokens"].as_int() * 2 <= baseline_prompt_tokens);

        json::Value opt_out = openai_trace;
        opt_out["mask_historical_tools"] = json::Value{json::Value::Bool, false};
        std::string raw_off = openai_sampling_parity_tests::http_request(
            port, "POST", "/v1/chat/completions", json::dump(opt_out));
        EXPECT_TRUE(raw_off.find("200 OK") != std::string::npos);
        json::Value roff = json::parse(openai_sampling_parity_tests::http_body(raw_off));
        EXPECT_EQ(roff["usage"]["prompt_tokens"].as_int(), baseline_prompt_tokens);
    }

    {
        json::Value bad = openai_trace;
        bad["mask_historical_tools"] = json::Value{json::Value::String, false, 0, "invalid"};
        std::string raw = openai_sampling_parity_tests::http_request(
            port, "POST", "/v1/chat/completions", json::dump(bad));
        EXPECT_TRUE(raw.find("400") != std::string::npos);
    }
}

}
