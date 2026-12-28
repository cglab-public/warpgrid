namespace anthropic_test {

struct NamedSseEvent {
    std::string event;
    json::Value data;
};

static std::vector<NamedSseEvent> parse_named_sse(const std::string& body) {
    std::vector<NamedSseEvent> events;
    size_t pos = 0;
    while (pos < body.size()) {
        size_t sep = body.find("\n\n", pos);
        std::string block = (sep == std::string::npos) ? body.substr(pos) : body.substr(pos, sep - pos);
        pos = (sep == std::string::npos) ? body.size() : sep + 2;
        if (block.empty()) continue;
        std::string ev_name;
        std::string data_str;
        size_t lpos = 0;
        while (lpos < block.size()) {
            size_t nl = block.find('\n', lpos);
            std::string line = (nl == std::string::npos) ? block.substr(lpos) : block.substr(lpos, nl - lpos);
            lpos = (nl == std::string::npos) ? block.size() : nl + 1;
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty() || line[0] == ':') continue;
            if (line.rfind("event: ", 0) == 0) {
                ev_name = line.substr(7);
            } else if (line.rfind("data: ", 0) == 0) {
                if (!data_str.empty()) data_str.push_back('\n');
                data_str += line.substr(6);
            }
        }
        if (!ev_name.empty() || !data_str.empty()) {
            events.push_back(NamedSseEvent{ev_name, json::parse(data_str)});
        }
    }
    return events;
}

static void make_fresh_fixture(cov::ScriptedModel*& model_out,
                               ink::Tokenizer*& tok_out,
                               int32_t& think_open,
                               int32_t& think_close,
                               int32_t& tool_open,
                               int32_t& tool_close) {
    const std::string path = e7::tmp_path("anthropic_scripted.gguf");
    e7::TinySpec spec;
    e7::build_tiny_gguf(spec, path);
    model_out = new cov::ScriptedModel;
    model_out->quiet = true;
    model_out->n_threads = 1;
    model_out->load(path, 1024, 64, 2);
    std::remove(path.c_str());
    tok_out = new ink::Tokenizer;
    ink::configure_tokenizer_from_gguf(model_out->gguf, model_out->family_info, *tok_out, true);
    tool_open = tok_out->encode(std::string(1, '\x01'), false).at(0);
    tool_close = tok_out->encode(std::string(1, '\x02'), false).at(0);
    think_open = tok_out->encode(std::string(1, '\x03'), false).at(0);
    think_close = tok_out->encode(std::string(1, '\x04'), false).at(0);
    tok_out->invoke_tool_id = tool_open;
    tok_out->tool_call_end_id = tool_close;
    tok_out->thinking_id = think_open;
    tok_out->thinking_end_id = think_close;
}

}

static void test_anthropic_request_translation() {
    {
        json::Value req = json::parse(R"({
            "model": "claude-sonnet-4-20250514",
            "max_tokens": 256,
            "system": "You are a helpful assistant.",
            "messages": [
                {"role": "user", "content": "Hello"}
            ],
            "temperature": 0.7,
            "top_p": 0.9,
            "top_k": 40,
            "stop_sequences": ["END", "STOP"],
            "stream": true,
            "thinking": {"type": "enabled", "budget_tokens": 128}
        })");
        json::Value out;
        std::string err;
        EXPECT_TRUE(ink::translate_anthropic_messages_request(req, out, err, true));
        EXPECT_EQ(out["max_tokens"].as_int(), 256);
        EXPECT_EQ(out["top_k"].as_int(), 40);
        EXPECT_TRUE(out["stream"].as_bool(false));
        EXPECT_EQ(out["stop"].arr.size(), (size_t)2);
        EXPECT_EQ(out["stop"].arr.at(0).as_str(), std::string("END"));
        EXPECT_EQ(out["stop"].arr.at(1).as_str(), std::string("STOP"));
        EXPECT_EQ(out["thinking"]["budget_tokens"].as_int(), 128);
        EXPECT_TRUE(out["chat_template_kwargs"]["enable_thinking"].as_bool(false));
        EXPECT_EQ(out["messages"].arr.size(), (size_t)2);
        EXPECT_EQ(out["messages"].arr.at(0)["role"].as_str(), std::string("system"));
        EXPECT_EQ(out["messages"].arr.at(0)["content"].as_str(), std::string("You are a helpful assistant."));
        EXPECT_EQ(out["messages"].arr.at(1)["role"].as_str(), std::string("user"));
        EXPECT_EQ(out["messages"].arr.at(1)["content"].as_str(), std::string("Hello"));
    }

    {
        json::Value req = json::parse(R"({
            "model": "test-model",
            "max_tokens": 512,
            "system": [
                {"type": "text", "text": "Part one."},
                {"type": "text", "text": "Part two."}
            ],
            "tools": [
                {
                    "name": "get_weather",
                    "description": "Get current weather",
                    "input_schema": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"]
                    }
                }
            ],
            "tool_choice": {"type": "tool", "name": "get_weather"},
            "thinking": {"type": "disabled"},
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "What is the weather in Sydney?"},
                        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo="}}
                    ]
                },
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": "Need to call get_weather"},
                        {"type": "text", "text": "Checking weather..."},
                        {"type": "tool_use", "id": "toolu_01", "name": "get_weather", "input": {"city": "Sydney"}}
                    ]
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": "toolu_01", "content": [{"type": "text", "text": "22C sunny"}]},
                        {"type": "text", "text": "Thanks!"}
                    ]
                }
            ]
        })");
        json::Value out;
        std::string err;
        EXPECT_TRUE(ink::translate_anthropic_messages_request(req, out, err, true));
        EXPECT_EQ(out["messages"].arr.size(), (size_t)5);
        EXPECT_EQ(out["messages"].arr.at(0)["role"].as_str(), std::string("system"));
        EXPECT_EQ(out["messages"].arr.at(0)["content"].as_str(), std::string("Part one.\n\nPart two."));
        EXPECT_EQ(out["messages"].arr.at(1)["role"].as_str(), std::string("user"));
        EXPECT_TRUE(out["messages"].arr.at(1)["content"].is_array());
        EXPECT_EQ(out["messages"].arr.at(1)["content"].arr.size(), (size_t)2);
        EXPECT_EQ(out["messages"].arr.at(1)["content"].arr.at(1)["type"].as_str(), std::string("image_url"));
        EXPECT_EQ(out["messages"].arr.at(1)["content"].arr.at(1)["image_url"]["url"].as_str(),
                  std::string("data:image/png;base64,iVBORw0KGgo="));
        EXPECT_EQ(out["messages"].arr.at(2)["role"].as_str(), std::string("assistant"));
        EXPECT_EQ(out["messages"].arr.at(2)["reasoning_content"].as_str(), std::string("Need to call get_weather"));
        EXPECT_EQ(out["messages"].arr.at(2)["content"].as_str(), std::string("Checking weather..."));
        EXPECT_EQ(out["messages"].arr.at(2)["tool_calls"].arr.size(), (size_t)1);
        EXPECT_EQ(out["messages"].arr.at(2)["tool_calls"].arr.at(0)["id"].as_str(), std::string("toolu_01"));
        EXPECT_EQ(out["messages"].arr.at(2)["tool_calls"].arr.at(0)["function"]["name"].as_str(), std::string("get_weather"));
        EXPECT_EQ(json::parse(out["messages"].arr.at(2)["tool_calls"].arr.at(0)["function"]["arguments"].as_str())["city"].as_str(),
                  std::string("Sydney"));
        EXPECT_EQ(out["messages"].arr.at(3)["role"].as_str(), std::string("tool"));
        EXPECT_EQ(out["messages"].arr.at(3)["tool_call_id"].as_str(), std::string("toolu_01"));
        EXPECT_EQ(out["messages"].arr.at(3)["content"].as_str(), std::string("22C sunny"));
        EXPECT_EQ(out["messages"].arr.at(4)["role"].as_str(), std::string("user"));
        EXPECT_EQ(out["messages"].arr.at(4)["content"].as_str(), std::string("Thanks!"));
        EXPECT_EQ(out["tools"].arr.size(), (size_t)1);
        EXPECT_EQ(out["tools"].arr.at(0)["type"].as_str(), std::string("function"));
        EXPECT_EQ(out["tools"].arr.at(0)["function"]["name"].as_str(), std::string("get_weather"));
        EXPECT_EQ(out["tools"].arr.at(0)["function"]["parameters"]["required"].arr.at(0).as_str(), std::string("city"));
        EXPECT_EQ(out["tool_choice"]["type"].as_str(), std::string("function"));
        EXPECT_EQ(out["tool_choice"]["function"]["name"].as_str(), std::string("get_weather"));
        EXPECT_TRUE(!out["chat_template_kwargs"]["enable_thinking"].as_bool(true));
        EXPECT_EQ(out["reasoning_effort"].as_str(), std::string("none"));
    }

    {
        json::Value out;
        std::string err;
        EXPECT_TRUE(ink::translate_anthropic_messages_request(
            json::parse(R"({"messages":[{"role":"user","content":"hi"}],"tool_choice":{"type":"any"}})"), out, err, false));
        EXPECT_EQ(out["tool_choice"].as_str(), std::string("required"));
        EXPECT_TRUE(ink::translate_anthropic_messages_request(
            json::parse(R"({"messages":[{"role":"user","content":"hi"}],"tool_choice":{"type":"auto"}})"), out, err, false));
        EXPECT_EQ(out["tool_choice"].as_str(), std::string("auto"));
        EXPECT_TRUE(ink::translate_anthropic_messages_request(
            json::parse(R"({"messages":[{"role":"user","content":"hi"}],"tool_choice":{"type":"none"}})"), out, err, false));
        EXPECT_EQ(out["tool_choice"].as_str(), std::string("none"));
        EXPECT_TRUE(ink::translate_anthropic_messages_request(
            json::parse(R"({"messages":[{"role":"user","content":"hi"}],"tool_choice":"any"})"), out, err, false));
        EXPECT_EQ(out["tool_choice"].as_str(), std::string("required"));
        EXPECT_TRUE(ink::translate_anthropic_messages_request(
            json::parse(R"({"messages":[{"role":"user","content":"hi"}],"tool_choice":"auto"})"), out, err, false));
        EXPECT_EQ(out["tool_choice"].as_str(), std::string("auto"));
        EXPECT_TRUE(ink::translate_anthropic_messages_request(
            json::parse(R"({"messages":[{"role":"user","content":"hi"}],"thinking":{"type":"adaptive"}})"), out, err, false));
        EXPECT_TRUE(out["chat_template_kwargs"]["enable_thinking"].as_bool(false));
        EXPECT_TRUE(ink::translate_anthropic_messages_request(
            json::parse(R"({"messages":[{"role":"user","content":[{"type":"tool_result","tool_use_id":"tu_img","content":[{"type":"text","text":"screenshot"},{"type":"image","source":{"type":"base64","media_type":"image/png","data":"iVBORw0KGgo="}}]}]}]})"),
            out, err, false));
        EXPECT_EQ(out["messages"].arr.at(0)["role"].as_str(), std::string("tool"));
        EXPECT_TRUE(out["messages"].arr.at(0)["content"].is_array());
        EXPECT_EQ(out["messages"].arr.at(0)["content"].arr.size(), (size_t)2);
        EXPECT_EQ(out["messages"].arr.at(0)["content"].arr.at(1)["type"].as_str(), std::string("image_url"));
        EXPECT_EQ(out["messages"].arr.at(0)["content"].arr.at(1)["image_url"]["url"].as_str(),
                  std::string("data:image/png;base64,iVBORw0KGgo="));
        EXPECT_TRUE(ink::translate_anthropic_messages_request(
            json::parse(R"({"messages":[{"role":"user","content":"hi"}],"tool_choice":{"type":"auto","disable_parallel_tool_use":true}})"),
            out, err, false));
        EXPECT_TRUE(out["parallel_tool_calls"].is_bool() && !out["parallel_tool_calls"].as_bool(true));
        EXPECT_TRUE(!ink::translate_anthropic_messages_request(
            json::parse(R"({"messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"{"}],"max_tokens":16})"),
            out, err, true));
    }

    {
        bool inc = false;
        std::string serr;
        EXPECT_TRUE(ink::parse_stream_include_usage(json::parse(R"({})"), inc, serr));
        EXPECT_TRUE(!inc);
        EXPECT_TRUE(ink::parse_stream_include_usage(json::parse(R"({"stream_options":{"include_usage":true}})"), inc, serr));
        EXPECT_TRUE(inc);
        EXPECT_TRUE(!ink::parse_stream_include_usage(json::parse(R"({"stream_options":"bad"})"), inc, serr));
        EXPECT_TRUE(!ink::parse_stream_include_usage(json::parse(R"({"stream_options":{"include_usage":"yes"}})"), inc, serr));
    }

    {
        json::Value out;
        std::string err;
        EXPECT_TRUE(!ink::translate_anthropic_messages_request(json::parse("[]"), out, err, true));
        EXPECT_TRUE(!ink::translate_anthropic_messages_request(json::parse(R"({"model":123,"messages":[{"role":"user","content":"hi"}],"max_tokens":10})"), out, err, true));
        EXPECT_TRUE(!ink::translate_anthropic_messages_request(json::parse(R"({"max_tokens":10})"), out, err, true));
        EXPECT_TRUE(!ink::translate_anthropic_messages_request(json::parse(R"({"messages":[],"max_tokens":10})"), out, err, true));
        EXPECT_TRUE(!ink::translate_anthropic_messages_request(json::parse(R"({"messages":[{"role":"user","content":"hi"}]})"), out, err, true));
        EXPECT_TRUE(!ink::translate_anthropic_messages_request(json::parse(R"({"messages":[{"role":"user","content":"hi"}],"max_tokens":0})"), out, err, true));
        EXPECT_TRUE(!ink::translate_anthropic_messages_request(json::parse(R"({"messages":[{"role":"user","content":"hi"}],"max_tokens":10,"system":123})"), out, err, true));
        EXPECT_TRUE(!ink::translate_anthropic_messages_request(json::parse(R"({"messages":[{"role":"system","content":"hi"}],"max_tokens":10})"), out, err, true));
        EXPECT_TRUE(!ink::translate_anthropic_messages_request(json::parse(R"({"messages":[{"role":"user","content":123}],"max_tokens":10})"), out, err, true));
        EXPECT_TRUE(!ink::translate_anthropic_messages_request(json::parse(R"({"messages":[{"role":"user","content":[{"type":"image","source":{"type":"base64"}}]}],"max_tokens":10})"), out, err, true));
        EXPECT_TRUE(!ink::translate_anthropic_messages_request(json::parse(R"({"messages":[{"role":"user","content":[{"type":"tool_result"}]}],"max_tokens":10})"), out, err, true));
        EXPECT_TRUE(!ink::translate_anthropic_messages_request(json::parse(R"({"messages":[{"role":"assistant","content":[{"type":"tool_use","id":"1"}]}],"max_tokens":10})"), out, err, true));
        EXPECT_TRUE(!ink::translate_anthropic_messages_request(json::parse(R"({"messages":[{"role":"user","content":"hi"}],"max_tokens":10,"tools":"bad"})"), out, err, true));
        EXPECT_TRUE(!ink::translate_anthropic_messages_request(json::parse(R"({"messages":[{"role":"user","content":"hi"}],"max_tokens":10,"tool_choice":{"type":"tool"}})"), out, err, true));
        EXPECT_TRUE(!ink::translate_anthropic_messages_request(json::parse(R"({"messages":[{"role":"user","content":"hi"}],"max_tokens":10,"tool_choice":"bad"})"), out, err, true));
        EXPECT_TRUE(!ink::translate_anthropic_messages_request(json::parse(R"({"messages":[{"role":"user","content":"hi"}],"max_tokens":10,"temperature":"hot"})"), out, err, true));
        EXPECT_TRUE(!ink::translate_anthropic_messages_request(json::parse(R"({"messages":[{"role":"user","content":"hi"}],"max_tokens":10,"stream":"yes"})"), out, err, true));
        EXPECT_TRUE(!ink::translate_anthropic_messages_request(json::parse(R"({"messages":[{"role":"user","content":"hi"}],"max_tokens":10,"stop_sequences":"bad"})"), out, err, true));
        EXPECT_TRUE(!ink::translate_anthropic_messages_request(json::parse(R"({"messages":[{"role":"user","content":"hi"}],"max_tokens":10,"thinking":{"type":"weird"}})"), out, err, true));
    }
}

static void test_anthropic_response_and_error_formatting() {
    std::vector<json::Value> tcs;
    {
        json::Value tc;
        tc["id"] = json::Value{json::Value::String, false, 0, "call_1"};
        tc["type"] = json::Value{json::Value::String, false, 0, "function"};
        tc["function"]["name"] = json::Value{json::Value::String, false, 0, "search"};
        tc["function"]["arguments"] = json::Value{json::Value::String, false, 0, "{\"q\":\"warpgrid\"}"};
        tcs.push_back(std::move(tc));
    }
    json::Value resp = ink::build_anthropic_message_response(
        "msg_test_1", "warpgrid-model", "Hello world", "Let me think", tcs,
        "tool_use", nullptr, 42, 17, 10);
    EXPECT_EQ(resp["id"].as_str(), std::string("msg_test_1"));
    EXPECT_EQ(resp["type"].as_str(), std::string("message"));
    EXPECT_EQ(resp["role"].as_str(), std::string("assistant"));
    EXPECT_EQ(resp["model"].as_str(), std::string("warpgrid-model"));
    EXPECT_EQ(resp["stop_reason"].as_str(), std::string("tool_use"));
    EXPECT_TRUE(resp["stop_sequence"].is_null());
    EXPECT_EQ(resp["usage"]["input_tokens"].as_int(), 32);
    EXPECT_EQ(resp["usage"]["output_tokens"].as_int(), 17);
    EXPECT_EQ(resp["usage"]["cache_read_input_tokens"].as_int(), 10);
    EXPECT_EQ(resp["content"].arr.size(), (size_t)3);
    EXPECT_EQ(resp["content"].arr.at(0)["type"].as_str(), std::string("thinking"));
    EXPECT_EQ(resp["content"].arr.at(0)["thinking"].as_str(), std::string("Let me think"));
    EXPECT_EQ(resp["content"].arr.at(1)["type"].as_str(), std::string("text"));
    EXPECT_EQ(resp["content"].arr.at(1)["text"].as_str(), std::string("Hello world"));
    EXPECT_EQ(resp["content"].arr.at(2)["type"].as_str(), std::string("tool_use"));
    EXPECT_EQ(resp["content"].arr.at(2)["id"].as_str(), std::string("call_1"));
    EXPECT_EQ(resp["content"].arr.at(2)["name"].as_str(), std::string("search"));
    EXPECT_EQ(resp["content"].arr.at(2)["input"]["q"].as_str(), std::string("warpgrid"));

    std::string stop_seq = "HALT";
    json::Value resp_stop = ink::build_anthropic_message_response(
        "msg_test_2", "warpgrid-model", "Partial", "", {},
        "stop_sequence", &stop_seq, 5, 3, 0);
    EXPECT_EQ(resp_stop["stop_reason"].as_str(), std::string("stop_sequence"));
    EXPECT_EQ(resp_stop["stop_sequence"].as_str(), std::string("HALT"));

    EXPECT_EQ(ink::map_openai_finish_to_anthropic_stop_reason("stop", false), std::string("end_turn"));
    EXPECT_EQ(ink::map_openai_finish_to_anthropic_stop_reason("stop", true), std::string("stop_sequence"));
    EXPECT_EQ(ink::map_openai_finish_to_anthropic_stop_reason("length", false), std::string("max_tokens"));
    EXPECT_EQ(ink::map_openai_finish_to_anthropic_stop_reason("tool_calls", false), std::string("tool_use"));

    EXPECT_EQ(std::string(ink::anthropic_error_type_for_status(400)), std::string("invalid_request_error"));
    EXPECT_EQ(std::string(ink::anthropic_error_type_for_status(401)), std::string("authentication_error"));
    EXPECT_EQ(std::string(ink::anthropic_error_type_for_status(403)), std::string("permission_error"));
    EXPECT_EQ(std::string(ink::anthropic_error_type_for_status(404)), std::string("not_found_error"));
    EXPECT_EQ(std::string(ink::anthropic_error_type_for_status(413)), std::string("request_too_large"));
    EXPECT_EQ(std::string(ink::anthropic_error_type_for_status(429)), std::string("rate_limit_error"));
    EXPECT_EQ(std::string(ink::anthropic_error_type_for_status(503)), std::string("overloaded_error"));
    EXPECT_EQ(std::string(ink::anthropic_error_type_for_status(500)), std::string("api_error"));

    std::string sse_buf;
    ink::AnthropicSseEmitter em([&](const std::string& f) { sse_buf += f; return true; },
                                "msg_unit", "m", 12, []() { return 4; });
    EXPECT_TRUE(em.start_tool_use("tu_1", "fn"));
    EXPECT_TRUE(em.push_tool_json_delta("{\"a\":1}"));
    EXPECT_TRUE(em.send_error("api_error", "boom"));
    EXPECT_TRUE(em.finish("tool_use", nullptr, 5));
    auto em_evs = anthropic_test::parse_named_sse(sse_buf);
    EXPECT_EQ(em_evs.front().event, std::string("message_start"));
    EXPECT_EQ(em_evs.front().data["message"]["usage"]["input_tokens"].as_int(), 8);
    EXPECT_EQ(em_evs.front().data["message"]["usage"]["cache_read_input_tokens"].as_int(), 4);
    EXPECT_EQ(em_evs.back().event, std::string("message_stop"));

    auto aerr = json::parse(ink::format_anthropic_error_json("invalid_request_error", "bad input"));
    EXPECT_EQ(aerr["type"].as_str(), std::string("error"));
    EXPECT_EQ(aerr["error"]["type"].as_str(), std::string("invalid_request_error"));
    EXPECT_EQ(aerr["error"]["message"].as_str(), std::string("bad input"));

    auto oerr = json::parse(ink::HttpServerBase::format_openai_error_json("bad json", "invalid_request_error", "invalid_json"));
    EXPECT_EQ(oerr["error"]["message"].as_str(), std::string("bad json"));
    EXPECT_EQ(oerr["error"]["type"].as_str(), std::string("invalid_request_error"));
    EXPECT_TRUE(oerr["error"].contains("param") && oerr["error"]["param"].is_null());
    EXPECT_EQ(oerr["error"]["code"].as_str(), std::string("invalid_json"));
}

static void test_anthropic_http_end_to_end_and_parity() {
    cov::ScriptedModel* model = nullptr;
    ink::Tokenizer* tok = nullptr;
    int32_t think_open = -1, think_close = -1, tool_open = -1, tool_close = -1;
    anthropic_test::make_fresh_fixture(model, tok, think_open, think_close, tool_open, tool_close);

    const std::string api_key = "sk-ant-test-key";
    ink::OpenAIServer<cov::ScriptedModel>* srv_ptr = nullptr;
    const int port = cov::start_server<cov::ScriptedModel>([&](int p) {
        srv_ptr = new ink::OpenAIServer<cov::ScriptedModel>(
            *model, *tok, "warpgrid-ant", p, "", api_key, 0.0f, 1.0f);
        return srv_ptr;
    });
    const std::string ant_hdr = "x-api-key: " + api_key + "\r\nanthropic-version: 2023-06-01\r\n";

    {
        auto r401 = cov::http_req(port, "POST", "/v1/messages",
                                  R"({"model":"warpgrid-ant","max_tokens":16,"messages":[{"role":"user","content":"hi"}]})");
        EXPECT_EQ(r401.status, 401);
        auto j401 = json::parse(r401.body);
        EXPECT_EQ(j401["type"].as_str(), std::string("error"));
        EXPECT_EQ(j401["error"]["type"].as_str(), std::string("authentication_error"));

        auto r401_ct = cov::http_req(port, "POST", "/v1/messages/count_tokens",
                                     R"({"model":"warpgrid-ant","messages":[{"role":"user","content":"hi"}]})");
        EXPECT_EQ(r401_ct.status, 401);
        EXPECT_EQ(json::parse(r401_ct.body)["error"]["type"].as_str(), std::string("authentication_error"));
    }

    {
        auto r_bad = cov::http_req(port, "POST", "/v1/messages", "{bad", ant_hdr);
        EXPECT_EQ(r_bad.status, 400);
        auto j_bad = json::parse(r_bad.body);
        EXPECT_EQ(j_bad["type"].as_str(), std::string("error"));
        EXPECT_EQ(j_bad["error"]["type"].as_str(), std::string("invalid_request_error"));

        auto r_nomax = cov::http_req(port, "POST", "/v1/messages",
                                     R"({"model":"warpgrid-ant","messages":[{"role":"user","content":"hi"}]})", ant_hdr);
        EXPECT_EQ(r_nomax.status, 400);
        EXPECT_EQ(json::parse(r_nomax.body)["error"]["type"].as_str(), std::string("invalid_request_error"));

        auto r_oai_bad = cov::http_req(port, "POST", "/v1/chat/completions", "{bad", ant_hdr);
        EXPECT_EQ(r_oai_bad.status, 400);
        auto j_oai_bad = json::parse(r_oai_bad.body);
        EXPECT_TRUE(j_oai_bad["error"].is_object());
        EXPECT_EQ(j_oai_bad["error"]["type"].as_str(), std::string("invalid_request_error"));
        EXPECT_TRUE(j_oai_bad["error"].contains("param") && j_oai_bad["error"]["param"].is_null());
        EXPECT_EQ(j_oai_bad["error"]["code"].as_str(), std::string("invalid_json"));
    }

    {
        std::vector<int32_t> script;
        script.push_back(think_open);
        auto th = cov::byte_ids(*tok, "plan");
        script.insert(script.end(), th.begin(), th.end());
        script.push_back(think_close);
        auto tx = cov::byte_ids(*tok, "Calling tool");
        script.insert(script.end(), tx.begin(), tx.end());
        script.push_back(tool_open);
        auto tc = cov::byte_ids(*tok, R"({"name":"lookup","arguments":{"id":7}})");
        script.insert(script.end(), tc.begin(), tc.end());
        script.push_back(tool_close);
        script.push_back(tok->eos_id);
        model->set_script(script);

        const std::string req_body = R"({
            "model": "warpgrid-ant",
            "max_tokens": 64,
            "system": "Be concise.",
            "tools": [{"name":"lookup","description":"Lookup item","input_schema":{"type":"object","properties":{"id":{"type":"integer"}}}}],
            "messages": [{"role":"user","content":"Find item 7"}],
            "temperature": 0
        })";
        auto r = cov::http_req(port, "POST", "/v1/messages", req_body, ant_hdr);
        EXPECT_EQ(r.status, 200);
        auto j = json::parse(r.body);
        EXPECT_TRUE(j["id"].as_str().rfind("msg_", 0) == 0);
        EXPECT_EQ(j["type"].as_str(), std::string("message"));
        EXPECT_EQ(j["role"].as_str(), std::string("assistant"));
        EXPECT_EQ(j["model"].as_str(), std::string("warpgrid-ant"));
        EXPECT_EQ(j["stop_reason"].as_str(), std::string("tool_use"));
        EXPECT_TRUE(j["stop_sequence"].is_null());
        EXPECT_EQ(j["content"].arr.size(), (size_t)3);
        EXPECT_EQ(j["content"].arr.at(0)["type"].as_str(), std::string("thinking"));
        EXPECT_EQ(j["content"].arr.at(0)["thinking"].as_str(), std::string("plan"));
        EXPECT_EQ(j["content"].arr.at(1)["type"].as_str(), std::string("text"));
        EXPECT_EQ(j["content"].arr.at(1)["text"].as_str(), std::string("Calling tool"));
        EXPECT_EQ(j["content"].arr.at(2)["type"].as_str(), std::string("tool_use"));
        EXPECT_EQ(j["content"].arr.at(2)["name"].as_str(), std::string("lookup"));
        EXPECT_EQ(j["content"].arr.at(2)["input"]["id"].as_int(), 7);
        EXPECT_TRUE(j["usage"]["input_tokens"].as_int() > 0);
        EXPECT_TRUE(j["usage"]["output_tokens"].as_int() > 0);
        EXPECT_TRUE(j["usage"].contains("cache_read_input_tokens"));

        auto ct = cov::http_req(port, "POST", "/v1/messages/count_tokens",
                                R"({"model":"warpgrid-ant","system":"Be concise.","tools":[{"name":"lookup","description":"Lookup item","input_schema":{"type":"object","properties":{"id":{"type":"integer"}}}}],"messages":[{"role":"user","content":"Find item 7"}]})",
                                ant_hdr);
        EXPECT_EQ(ct.status, 200);
        EXPECT_EQ(j["usage"]["input_tokens"].as_int() + j["usage"]["cache_read_input_tokens"].as_int(),
                  json::parse(ct.body)["input_tokens"].as_int());
    }

    {
        std::vector<int32_t> script;
        script.push_back(tool_open);
        auto tc1 = cov::byte_ids(*tok, R"({"name":"lookup","arguments":{"id":1}})");
        script.insert(script.end(), tc1.begin(), tc1.end());
        script.push_back(tool_close);
        script.push_back(tool_open);
        auto tc2 = cov::byte_ids(*tok, R"({"name":"lookup","arguments":{"id":2}})");
        script.insert(script.end(), tc2.begin(), tc2.end());
        script.push_back(tool_close);
        script.push_back(tok->eos_id);
        model->set_script(script);

        auto r = cov::http_req(
            port, "POST", "/v1/messages",
            R"({"model":"warpgrid-ant","max_tokens":128,"tool_choice":{"type":"auto","disable_parallel_tool_use":true},"messages":[{"role":"user","content":"call tools"}],"temperature":0})",
            ant_hdr);
        EXPECT_EQ(r.status, 200);
        auto j = json::parse(r.body);
        EXPECT_EQ(j["stop_reason"].as_str(), std::string("tool_use"));
        EXPECT_EQ(j["content"].arr.size(), (size_t)1);
        EXPECT_EQ(j["content"].arr.at(0)["input"]["id"].as_int(), 1);
    }

    {
        std::vector<int32_t> script;
        auto tx = cov::byte_ids(*tok, "HelloSTOPworld");
        script.insert(script.end(), tx.begin(), tx.end());
        script.push_back(tok->eos_id);
        model->set_script(script);

        auto r = cov::http_req(port, "POST", "/v1/messages",
                               R"({"model":"warpgrid-ant","max_tokens":32,"stop_sequences":["STOP"],"messages":[{"role":"user","content":"go"}],"temperature":0})",
                               ant_hdr);
        EXPECT_EQ(r.status, 200);
        auto j = json::parse(r.body);
        EXPECT_EQ(j["stop_reason"].as_str(), std::string("stop_sequence"));
        EXPECT_EQ(j["stop_sequence"].as_str(), std::string("STOP"));
        EXPECT_EQ(j["content"].arr.at(0)["text"].as_str(), std::string("Hello"));

        model->set_script(script);
        auto rs = cov::http_req(port, "POST", "/v1/messages",
                                R"({"model":"warpgrid-ant","max_tokens":32,"stream":true,"stop_sequences":["STOP"],"messages":[{"role":"user","content":"go"}],"temperature":0})",
                                ant_hdr);
        EXPECT_EQ(rs.status, 200);
        auto evs_s = anthropic_test::parse_named_sse(rs.body);
        EXPECT_EQ(evs_s[evs_s.size() - 2].event, std::string("message_delta"));
        EXPECT_EQ(evs_s[evs_s.size() - 2].data["delta"]["stop_reason"].as_str(), std::string("stop_sequence"));
        EXPECT_EQ(evs_s[evs_s.size() - 2].data["delta"]["stop_sequence"].as_str(), std::string("STOP"));

        std::string huge_msg(1200, 'x');
        auto r_ctx = cov::http_req(port, "POST", "/v1/messages",
                                   "{\"model\":\"warpgrid-ant\",\"max_tokens\":8,\"messages\":[{\"role\":\"user\",\"content\":\"" + huge_msg + "\"}]}",
                                   ant_hdr);
        EXPECT_EQ(r_ctx.status, 400);
        EXPECT_EQ(json::parse(r_ctx.body)["type"].as_str(), std::string("error"));
        EXPECT_EQ(json::parse(r_ctx.body)["error"]["type"].as_str(), std::string("invalid_request_error"));
    }

    {
        std::vector<int32_t> script = cov::byte_ids(*tok, "abcdefghij");
        model->set_script(script);
        auto r = cov::http_req(port, "POST", "/v1/messages",
                               R"({"model":"warpgrid-ant","max_tokens":3,"messages":[{"role":"user","content":"go"}],"temperature":0})",
                               ant_hdr);
        EXPECT_EQ(r.status, 200);
        auto j = json::parse(r.body);
        EXPECT_EQ(j["stop_reason"].as_str(), std::string("max_tokens"));
        EXPECT_EQ(j["usage"]["output_tokens"].as_int(), 3);
    }

    {
        std::vector<int32_t> script;
        script.push_back(think_open);
        auto th = cov::byte_ids(*tok, "hmm");
        script.insert(script.end(), th.begin(), th.end());
        script.push_back(think_close);
        auto tx = cov::byte_ids(*tok, "Hi!");
        script.insert(script.end(), tx.begin(), tx.end());
        script.push_back(tool_open);
        auto tc = cov::byte_ids(*tok, R"({"name":"ping","arguments":{"ok":true}})");
        script.insert(script.end(), tc.begin(), tc.end());
        script.push_back(tool_close);
        script.push_back(tok->eos_id);
        model->set_script(script);

        auto r = cov::http_req(port, "POST", "/v1/messages",
                               R"({"model":"warpgrid-ant","max_tokens":64,"stream":true,"messages":[{"role":"user","content":"stream"}],"temperature":0})",
                               ant_hdr);
        EXPECT_EQ(r.status, 200);
        EXPECT_TRUE(r.headers.find("text/event-stream") != std::string::npos);
        auto evs = anthropic_test::parse_named_sse(r.body);
        EXPECT_TRUE(evs.size() >= 10);
        EXPECT_EQ(evs.front().event, std::string("message_start"));
        EXPECT_EQ(evs.front().data["type"].as_str(), std::string("message_start"));
        EXPECT_TRUE(evs.front().data["message"]["id"].as_str().rfind("msg_", 0) == 0);
        EXPECT_TRUE(evs.front().data["message"]["usage"]["input_tokens"].as_int() > 0);
        EXPECT_EQ(evs.back().event, std::string("message_stop"));
        EXPECT_EQ(evs.back().data["type"].as_str(), std::string("message_stop"));
        EXPECT_EQ(evs[evs.size() - 2].event, std::string("message_delta"));
        EXPECT_EQ(evs[evs.size() - 2].data["delta"]["stop_reason"].as_str(), std::string("tool_use"));
        EXPECT_TRUE(evs[evs.size() - 2].data["usage"]["output_tokens"].as_int() > 0);

        std::string streamed_thinking, streamed_text, streamed_tool_json, streamed_tool_name;
        int start_blocks = 0, stop_blocks = 0;
        for (const auto& ev : evs) {
            if (ev.event == "content_block_start") {
                ++start_blocks;
                if (ev.data["content_block"]["type"].as_str() == "tool_use") {
                    streamed_tool_name = ev.data["content_block"]["name"].as_str();
                }
            } else if (ev.event == "content_block_delta") {
                const auto& d = ev.data["delta"];
                const std::string& dt = d["type"].as_str();
                if (dt == "thinking_delta") streamed_thinking += d["thinking"].as_str();
                else if (dt == "text_delta") streamed_text += d["text"].as_str();
                else if (dt == "input_json_delta") streamed_tool_json += d["partial_json"].as_str();
            } else if (ev.event == "content_block_stop") {
                ++stop_blocks;
            }
        }
        EXPECT_EQ(start_blocks, 3);
        EXPECT_EQ(stop_blocks, 3);
        EXPECT_EQ(streamed_thinking, std::string("hmm"));
        EXPECT_EQ(streamed_text, std::string("Hi!"));
        EXPECT_EQ(streamed_tool_name, std::string("ping"));
        EXPECT_TRUE(json::parse(streamed_tool_json)["ok"].as_bool(false));
    }

    {
        std::vector<int32_t> script = cov::byte_ids(*tok, "abc");
        script.push_back(tok->eos_id);
        model->set_script(script);

        auto r = cov::http_req(
            port, "POST", "/v1/chat/completions",
            R"({"model":"warpgrid-ant","messages":[{"role":"user","content":"hi"}],"stream":true,"stream_options":{"include_usage":true},"temperature":0})",
            ant_hdr);
        EXPECT_EQ(r.status, 200);
        bool done = false;
        auto frames = cov::sse_frames(r.body, &done);
        EXPECT_TRUE(done);
        EXPECT_TRUE(frames.size() >= 2);
        EXPECT_TRUE(frames.back()["choices"].is_array() && frames.back()["choices"].arr.empty());
        EXPECT_TRUE(frames.back()["usage"]["prompt_tokens"].as_int() > 0);
        EXPECT_EQ(frames.back()["usage"]["completion_tokens"].as_int(), 4);
        const auto& finish_frame = frames[frames.size() - 2];
        EXPECT_EQ(finish_frame["choices"].arr.at(0)["finish_reason"].as_str(), std::string("stop"));
    }

    {
        srv_ptr->mark_unhealthy("gpu fault");
        auto r503 = cov::http_req(port, "POST", "/v1/messages",
                                  R"({"model":"warpgrid-ant","max_tokens":8,"messages":[{"role":"user","content":"hi"}]})",
                                  ant_hdr);
        EXPECT_EQ(r503.status, 503);
        auto j503 = json::parse(r503.body);
        EXPECT_EQ(j503["type"].as_str(), std::string("error"));
        EXPECT_EQ(j503["error"]["type"].as_str(), std::string("overloaded_error"));
    }
}
