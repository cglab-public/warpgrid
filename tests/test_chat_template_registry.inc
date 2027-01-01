static void test_chat_template_registry_completeness() {
    static_assert(ink::kChatTemplateCount == 13, "expected 13 chat templates");
    std::vector<std::string> names;
    for (size_t i = 0; i < ink::kChatTemplateCount; ++i) {
        const auto tpl = static_cast<ink::ChatTemplate>(i);
        const auto& spec = ink::chat_template_spec(tpl);
        EXPECT_TRUE(spec.id == tpl);
        EXPECT_TRUE(spec.name != nullptr && spec.name[0] != '\0');
        EXPECT_TRUE(spec.turn_open_token != nullptr && spec.turn_open_token[0] != '\0');
        EXPECT_TRUE(spec.turn_close_token != nullptr && spec.turn_close_token[0] != '\0');
        for (const auto& prev : names) {
            EXPECT_TRUE(prev != spec.name);
        }
        names.emplace_back(spec.name);
    }
    const auto& ink_fmt = ink::chat_format_spec(ink::ChatFormat::Inkling);
    EXPECT_TRUE(ink_fmt.id == ink::ChatFormat::Inkling);
    EXPECT_EQ(std::string(ink_fmt.name), std::string("inkling"));
    EXPECT_TRUE(ink_fmt.tool_call_format == ink::ToolCallFormat::Json);

    const auto& dsml_fmt = ink::chat_format_spec(ink::ChatFormat::DeepSeek);
    EXPECT_TRUE(dsml_fmt.id == ink::ChatFormat::DeepSeek);
    EXPECT_EQ(std::string(dsml_fmt.name), std::string("deepseek_dsml"));
    EXPECT_TRUE(dsml_fmt.tool_call_format == ink::ToolCallFormat::DeepSeekDsml);
    EXPECT_TRUE(dsml_fmt.supports_tool_choice_none);
    EXPECT_TRUE(dsml_fmt.supports_tool_choice_required);
    EXPECT_TRUE(dsml_fmt.supports_named_tool_choice);
    EXPECT_EQ(std::string(dsml_fmt.think_open_token), std::string("<think>"));
    EXPECT_EQ(std::string(dsml_fmt.think_close_token), std::string("</think>"));
}

static void test_chat_template_registry_family_flags() {
    const auto& hy4 = ink::chat_template_spec(ink::ChatTemplate::Hy4Flash);
    EXPECT_EQ(std::string(hy4.name), std::string("hy4_flash"));
    EXPECT_TRUE(hy4.think_tag_policy == ink::ThinkTagPolicy::Always);
    EXPECT_TRUE(hy4.tool_call_format == ink::ToolCallFormat::Hy4FlashArgs);
    EXPECT_EQ(hy4.min_thinking_max_tokens, 96);
    EXPECT_EQ(ink::Tokenizer::kHy4FlashMinThinkingMaxTokens, hy4.min_thinking_max_tokens);
    EXPECT_TRUE(hy4.supports_tool_choice_none);
    EXPECT_TRUE(hy4.supports_tool_choice_required);
    EXPECT_TRUE(hy4.supports_named_tool_choice);
    EXPECT_TRUE(hy4.response_format_policy == ink::ResponseFormatPolicy::JsonObjectAndSchema);
    EXPECT_EQ(std::string(hy4.think_open_token), std::string("<think:opensource>"));
    EXPECT_EQ(std::string(hy4.think_close_token), std::string("</think:opensource>"));
    EXPECT_EQ(std::string(hy4.tool_calls_open_token), std::string("<tool_calls:opensource>"));
    EXPECT_EQ(std::string(hy4.tool_calls_close_token), std::string("</tool_calls:opensource>"));

    const auto& muse = ink::chat_template_spec(ink::ChatTemplate::MuseGlimmer);
    EXPECT_EQ(std::string(muse.name), std::string("muse_glimmer"));
    EXPECT_TRUE(muse.think_tag_policy == ink::ThinkTagPolicy::None);
    EXPECT_TRUE(muse.uses_muse_content_prefill);
    EXPECT_TRUE(muse.tool_call_format == ink::ToolCallFormat::MuseAtem);
    EXPECT_EQ(muse.min_thinking_max_tokens, 128);
    EXPECT_TRUE(muse.supports_tool_choice_none);
    EXPECT_TRUE(muse.supports_tool_choice_required);
    EXPECT_TRUE(muse.supports_named_tool_choice);
    EXPECT_TRUE(muse.response_format_policy == ink::ResponseFormatPolicy::JsonSchemaOnly);

    const auto& ink_spec = ink::chat_template_spec(ink::ChatTemplate::Inkling);
    EXPECT_TRUE(!ink_spec.configures_special_tokens);
    EXPECT_TRUE(ink_spec.think_tag_policy == ink::ThinkTagPolicy::None);
    EXPECT_TRUE(ink_spec.tool_call_format == ink::ToolCallFormat::Json);
    EXPECT_TRUE(ink_spec.supports_tool_choice_none);
    EXPECT_TRUE(ink_spec.supports_tool_choice_required);
    EXPECT_TRUE(ink_spec.supports_named_tool_choice);
    EXPECT_EQ(ink_spec.min_thinking_max_tokens, 0);
    EXPECT_TRUE(ink_spec.response_format_policy == ink::ResponseFormatPolicy::None);

    const auto& ergo = ink::chat_template_spec(ink::ChatTemplate::Ergo);
    EXPECT_TRUE(ergo.pretok_policy == ink::PreTokPolicy::SpmWholeChunk);
    EXPECT_TRUE(ergo.think_tag_policy == ink::ThinkTagPolicy::Always);
    EXPECT_TRUE(ergo.tool_call_format == ink::ToolCallFormat::Json);
    EXPECT_TRUE(ergo.supports_tool_choice_none);
    EXPECT_TRUE(ergo.supports_tool_choice_required);
    EXPECT_TRUE(ergo.supports_named_tool_choice);
    EXPECT_EQ(std::string(ergo.think_open_token), std::string("<ctrl1>"));
    EXPECT_EQ(std::string(ergo.think_close_token), std::string("<ctrl2>"));
    EXPECT_EQ(std::string(ergo.tool_call_open_token), std::string("<ctrl3>"));
    EXPECT_EQ(std::string(ergo.tool_call_close_token), std::string("<ctrl4>"));

    const auto& qwen4 = ink::chat_template_spec(ink::ChatTemplate::Qwen4);
    EXPECT_TRUE(qwen4.pretok_policy == ink::PreTokPolicy::Qwen4Legacy);
    EXPECT_TRUE(qwen4.think_tag_policy == ink::ThinkTagPolicy::Always);
    EXPECT_TRUE(qwen4.prompt_think_open_policy == ink::PromptThinkOpenPolicy::ExactThinkOnly);
    EXPECT_TRUE(qwen4.tool_call_format == ink::ToolCallFormat::Qwen4Xml);
    EXPECT_TRUE(qwen4.supports_tool_choice_none);
    EXPECT_TRUE(qwen4.supports_tool_choice_required);
    EXPECT_TRUE(qwen4.supports_named_tool_choice);

    const auto& chatml = ink::chat_template_spec(ink::ChatTemplate::ChatML);
    EXPECT_TRUE(chatml.think_tag_policy == ink::ThinkTagPolicy::Always);
    EXPECT_TRUE(chatml.tool_call_format == ink::ToolCallFormat::Json);
    EXPECT_TRUE(chatml.supports_tool_choice_none);
    EXPECT_TRUE(chatml.supports_tool_choice_required);
    EXPECT_TRUE(chatml.supports_named_tool_choice);

    const auto& dsr1 = ink::chat_template_spec(ink::ChatTemplate::DeepSeekR1);
    EXPECT_TRUE(dsr1.think_tag_policy == ink::ThinkTagPolicy::Always);
    EXPECT_TRUE(dsr1.tool_call_format == ink::ToolCallFormat::Json);
    EXPECT_TRUE(!dsr1.supports_tool_choice_required);
    EXPECT_TRUE(!dsr1.supports_named_tool_choice);

    const auto& llama3 = ink::chat_template_spec(ink::ChatTemplate::Llama3);
    EXPECT_TRUE(llama3.think_tag_policy == ink::ThinkTagPolicy::None);
    EXPECT_TRUE(llama3.tool_call_format == ink::ToolCallFormat::Json);
    EXPECT_TRUE(!llama3.supports_tool_choice_required);
    EXPECT_TRUE(!llama3.supports_named_tool_choice);

    const auto& gemma = ink::chat_template_spec(ink::ChatTemplate::Gemma);
    EXPECT_TRUE(gemma.think_tag_policy == ink::ThinkTagPolicy::IfTokensPresent);
    EXPECT_TRUE(gemma.dynamic_gemma_v4_detection);
    EXPECT_TRUE(gemma.tool_call_format == ink::ToolCallFormat::Json);
    EXPECT_TRUE(gemma.supports_tool_choice_none);
    EXPECT_TRUE(gemma.supports_tool_choice_required);
    EXPECT_TRUE(gemma.supports_named_tool_choice);

    const auto& gemma4 = ink::chat_template_spec(ink::ChatTemplate::Gemma4);
    EXPECT_TRUE(gemma4.pretok_policy == ink::PreTokPolicy::Gemma4NewlineSplit);
    EXPECT_TRUE(gemma4.whole_newline_vocab_lookup);
    EXPECT_TRUE(gemma4.think_tag_policy == ink::ThinkTagPolicy::Always);
    EXPECT_TRUE(gemma4.prompt_think_open_policy == ink::PromptThinkOpenPolicy::Gemma4ThoughtChannel);
    EXPECT_TRUE(gemma4.tool_call_format == ink::ToolCallFormat::Gemma4Call);
    EXPECT_TRUE(gemma4.supports_tool_choice_none);
    EXPECT_TRUE(gemma4.supports_tool_choice_required);
    EXPECT_TRUE(gemma4.supports_named_tool_choice);

    const auto& mistral5 = ink::chat_template_spec(ink::ChatTemplate::Mistral5);
    EXPECT_TRUE(mistral5.think_tag_policy == ink::ThinkTagPolicy::Always);
    EXPECT_TRUE(mistral5.tool_call_format == ink::ToolCallFormat::Mistral5Args);
    EXPECT_TRUE(mistral5.supports_tool_choice_none);
    EXPECT_TRUE(mistral5.supports_tool_choice_required);
    EXPECT_TRUE(mistral5.supports_named_tool_choice);

    const auto& dory2 = ink::chat_template_spec(ink::ChatTemplate::Dory2);
    EXPECT_EQ(std::string(dory2.name), std::string("dory2"));
    EXPECT_TRUE(dory2.pretok_policy == ink::PreTokPolicy::Qwen4Legacy);
    EXPECT_TRUE(dory2.think_tag_policy == ink::ThinkTagPolicy::Always);
    EXPECT_TRUE(dory2.prompt_think_open_policy == ink::PromptThinkOpenPolicy::WhitespaceAfterThink);
    EXPECT_TRUE(dory2.tool_call_format == ink::ToolCallFormat::Qwen4Xml);
    EXPECT_TRUE(dory2.supports_tool_choice_none);
    EXPECT_TRUE(dory2.supports_tool_choice_required);
    EXPECT_TRUE(dory2.supports_named_tool_choice);
    EXPECT_EQ(std::string(dory2.tool_response_token), std::string("<tool_response>"));

    const auto& jinja_spec = ink::chat_template_spec(ink::ChatTemplate::Jinja);
    EXPECT_TRUE(jinja_spec.supports_tool_choice_none);
    EXPECT_TRUE(!jinja_spec.supports_tool_choice_required);
    EXPECT_TRUE(!jinja_spec.supports_named_tool_choice);
}

static void test_chat_template_registry_set_template_and_predicates() {
    std::vector<std::string> vocab = {
        "a", " ", "\n", "thought",
        "<|im_start|>", "<|im_end|>", "<|endoftext|>",
        "<think>", "</think>", "<tool_call>", "</tool_call>", "<tool_response>",
        "<|image_pad|>",
        "<ctrl0>", "<ctrl1>", "<ctrl2>", "<ctrl3>", "<ctrl4>", "<ctrl100>", "<eos>",
        "<bos>", "<|turn>", "<turn|>", "<|channel>", "<channel|>",
        "<|tool_call>", "<tool_call|>", "<|tool_response>", "<|image|>",
        "<|begin_of_text|>", "<|eot_id|>", "<|end_of_text|>",
        "<|eot|>", "<|start|>", "<|message|>", "<|eom|>",
        "<s>", "</s>", "[THINK]", "[/THINK]", "[TOOL_CALLS]", "[TOOL_RESULTS]", "[IMG]",
        "<\xEF\xBD\x9Chy_end:opensource\xEF\xBD\x9C>",
        "<\xEF\xBD\x9Chy_image\xE2\x96\x81pad:opensource\xEF\xBD\x9C>",
        "<think:opensource>", "</think:opensource>",
        "<tool_call:opensource>", "</tool_call:opensource>",
        "<tool_calls:opensource>", "</tool_calls:opensource>",
        "<\xEF\xBD\x9C" "begin\xE2\x96\x81of\xE2\x96\x81sentence\xEF\xBD\x9C>",
        "<\xEF\xBD\x9C" "end\xE2\x96\x81of\xE2\x96\x81sentence\xEF\xBD\x9C>"
    };
    std::vector<double> types(vocab.size(), 3.0);
    types[0] = 1.0;
    types[1] = 1.0;
    types[2] = 1.0;
    types[3] = 1.0;

    ink::Tokenizer tok;
    tok.load_from_vocab(vocab, &types, {}, true);

    tok.set_chat_template(ink::ChatTemplate::Hy4Flash);
    EXPECT_TRUE(tok.uses_think_tags());
    EXPECT_EQ(tok.thinking_id, tok.find_special_or_vocab("<think:opensource>", -1));
    EXPECT_EQ(tok.thinking_end_id, tok.find_special_or_vocab("</think:opensource>", -1));
    EXPECT_EQ(tok.tool_calls_start_id, tok.find_special_or_vocab("<tool_calls:opensource>", -1));
    EXPECT_EQ(tok.tool_calls_end_id, tok.find_special_or_vocab("</tool_calls:opensource>", -1));
    EXPECT_EQ(tok.eos_id, tok.find_special_or_vocab("<\xEF\xBD\x9Chy_end:opensource\xEF\xBD\x9C>", -1));
    EXPECT_TRUE(tok.prompt_opens_thinking({tok.thinking_id}));
    EXPECT_TRUE(tok.prompt_opens_thinking({tok.thinking_id, 2}));
    EXPECT_TRUE(!tok.prompt_opens_thinking({tok.thinking_id, tok.thinking_end_id}));

    tok.set_chat_template(ink::ChatTemplate::Qwen4);
    EXPECT_TRUE(tok.uses_think_tags());
    EXPECT_TRUE(tok.prompt_opens_thinking({tok.thinking_id}));
    EXPECT_TRUE(!tok.prompt_opens_thinking({tok.thinking_id, 2}));

    tok.set_chat_template(ink::ChatTemplate::Dory2);
    EXPECT_TRUE(tok.uses_think_tags());
    EXPECT_EQ(tok.eos_id, tok.find_special_or_vocab("<|im_end|>", -1));
    EXPECT_EQ(tok.eos_alt_id, tok.find_special_or_vocab("</s>", -1));
    EXPECT_EQ(tok.thinking_id, tok.find_special_or_vocab("<think>", -1));
    EXPECT_EQ(tok.thinking_end_id, tok.find_special_or_vocab("</think>", -1));
    EXPECT_EQ(tok.invoke_tool_id, tok.find_special_or_vocab("<tool_call>", -1));
    EXPECT_EQ(tok.tool_call_end_id, tok.find_special_or_vocab("</tool_call>", -1));
    EXPECT_EQ(tok.tool_response_id, tok.find_special_or_vocab("<tool_response>", -1));
    EXPECT_TRUE(tok.prompt_opens_thinking({tok.thinking_id}));
    EXPECT_TRUE(tok.prompt_opens_thinking({tok.thinking_id, 2}));
    EXPECT_TRUE(!tok.prompt_opens_thinking({tok.thinking_id, tok.thinking_end_id}));

    tok.set_chat_template(ink::ChatTemplate::Ergo);
    EXPECT_TRUE(tok.is_spm_bpe());
    EXPECT_TRUE(tok.uses_think_tags());
    EXPECT_EQ(tok.thinking_id, tok.find_special_or_vocab("<ctrl1>", -1));
    EXPECT_EQ(tok.invoke_tool_id, tok.find_special_or_vocab("<ctrl3>", -1));

    tok.set_chat_template(ink::ChatTemplate::Gemma4);
    EXPECT_TRUE(tok.is_spm_bpe());
    EXPECT_TRUE(tok.uses_think_tags());
    EXPECT_EQ(tok.thinking_id, tok.find_special_or_vocab("<|channel>", -1));
    EXPECT_EQ(tok.tool_response_id, tok.find_special_or_vocab("<|tool_response>", -1));
    EXPECT_TRUE(tok.prompt_opens_thinking({tok.thinking_id, 3, 2}));
    EXPECT_TRUE(!tok.prompt_opens_thinking({tok.thinking_id, 0}));

    tok.set_chat_template(ink::ChatTemplate::Gemma);
    EXPECT_TRUE(tok.gemma_v4_template);
    EXPECT_TRUE(tok.uses_think_tags());
    EXPECT_EQ(tok.gemma_turn_start, std::string("<|turn>"));
    EXPECT_EQ(tok.gemma_turn_end, std::string("<turn|>"));

    tok.set_chat_template(ink::ChatTemplate::MuseGlimmer);
    EXPECT_TRUE(!tok.uses_think_tags());
    EXPECT_EQ(tok.muse_message_id, tok.find_special_or_vocab("<|message|>", -1));
    EXPECT_TRUE(tok.prompt_opens_muse_content({tok.muse_start_id, tok.muse_message_id}));
    EXPECT_TRUE(!tok.prompt_opens_muse_content({tok.muse_start_id}));

    tok.set_chat_template(ink::ChatTemplate::Mistral5);
    EXPECT_TRUE(tok.uses_think_tags());
    EXPECT_EQ(tok.thinking_id, tok.find_special_or_vocab("[THINK]", -1));
    EXPECT_EQ(tok.invoke_tool_id, tok.find_special_or_vocab("[TOOL_CALLS]", -1));
    EXPECT_EQ(tok.tool_response_id, tok.find_special_or_vocab("[TOOL_RESULTS]", -1));

    tok.set_chat_template(ink::ChatTemplate::Llama3);
    EXPECT_TRUE(!tok.uses_think_tags());
    EXPECT_EQ(tok.thinking_id, -1);
    EXPECT_EQ(tok.eos_id, tok.find_special_or_vocab("<|eot_id|>", -1));

    tok.set_chat_template(ink::ChatTemplate::DeepSeekR1);
    EXPECT_TRUE(tok.uses_think_tags());
    EXPECT_EQ(tok.bos_id, tok.find_special_or_vocab("<\xEF\xBD\x9C" "begin\xE2\x96\x81of\xE2\x96\x81sentence\xEF\xBD\x9C>", -1));

    tok.set_chat_template(ink::ChatTemplate::ChatML);
    EXPECT_TRUE(tok.uses_think_tags());
    EXPECT_EQ(tok.eos_id, tok.find_special_or_vocab("<|im_end|>", -1));

    ink::Tokenizer ink_tok;
    const int32_t orig_eos = ink_tok.eos_id;
    ink_tok.set_chat_template(ink::ChatTemplate::Inkling);
    EXPECT_EQ(ink_tok.eos_id, orig_eos);
    EXPECT_TRUE(!ink_tok.uses_think_tags());
}

static void test_chat_template_registry_tool_call_roundtrip() {
    ink::Tokenizer tok;
    std::string fname, fargs;

    tok.set_chat_template(ink::ChatTemplate::Hy4Flash);
    EXPECT_TRUE(tok.parse_tool_call("get_weather<arg_key:opensource>city</arg_key:opensource><arg_value:opensource>Sydney</arg_value:opensource>", fname, fargs));
    EXPECT_EQ(fname, std::string("get_weather"));
    EXPECT_EQ(json::parse(fargs)["city"].as_str(), std::string("Sydney"));

    tok.set_chat_template(ink::ChatTemplate::Qwen4);
    EXPECT_TRUE(tok.parse_tool_call("<function=search>\n<parameter=q>\nhello\n</parameter>\n</function>", fname, fargs));
    EXPECT_EQ(fname, std::string("search"));
    EXPECT_EQ(json::parse(fargs)["q"].as_str(), std::string("hello"));

    tok.set_chat_template(ink::ChatTemplate::Dory2);
    EXPECT_TRUE(tok.parse_tool_call("<function=get_weather>\n<parameter=city>\nNYC\n</parameter>\n<parameter=unit>\ncelsius\n</parameter>\n</function>", fname, fargs));
    EXPECT_EQ(fname, std::string("get_weather"));
    auto d2_args = json::parse(fargs);
    EXPECT_EQ(d2_args["city"].as_str(), std::string("NYC"));
    EXPECT_EQ(d2_args["unit"].as_str(), std::string("celsius"));

    tok.set_chat_template(ink::ChatTemplate::Gemma4);
    EXPECT_TRUE(tok.parse_tool_call("call:lookup{id:42,name:<|\"|>alpha<|\"|>}", fname, fargs));
    EXPECT_EQ(fname, std::string("lookup"));
    auto g4_args = json::parse(fargs);
    EXPECT_EQ(g4_args["id"].as_int(), 42);
    EXPECT_EQ(g4_args["name"].as_str(), std::string("alpha"));

    tok.set_chat_template(ink::ChatTemplate::Mistral5);
    EXPECT_TRUE(tok.parse_tool_call("ping[ARGS]{\"host\":\"localhost\"}", fname, fargs));
    EXPECT_EQ(fname, std::string("ping"));
    EXPECT_EQ(json::parse(fargs)["host"].as_str(), std::string("localhost"));

    tok.set_chat_template(ink::ChatTemplate::MuseGlimmer);
    EXPECT_TRUE(tok.parse_tool_call("<atem:function_calls>\n<atem:invoke name=\"calc\">\n<atem:parameter name=\"x\">7</atem:parameter>\n</atem:invoke>\n</atem:function_calls>", fname, fargs));
    EXPECT_EQ(fname, std::string("calc"));
    EXPECT_EQ(json::parse(fargs)["x"].as_str(), std::string("7"));

    tok.set_chat_template(ink::ChatTemplate::ChatML);
    EXPECT_TRUE(tok.parse_tool_call("{\"name\":\"echo\",\"arguments\":{\"msg\":\"hi\"}}", fname, fargs));
    EXPECT_EQ(fname, std::string("echo"));
    EXPECT_EQ(json::parse(fargs)["msg"].as_str(), std::string("hi"));

    auto dsml = ink::Tokenizer::parse_deepseek_dsml_calls(
        "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"sum\">\n<｜DSML｜ parameter name=\"n\" string=\"false\">3</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>");
    EXPECT_EQ(dsml.size(), size_t(1));
    EXPECT_EQ(dsml[0].first, std::string("sum"));
    EXPECT_EQ(json::parse(dsml[0].second)["n"].as_int(), 3);
}

static void test_chat_template_registry_short_think_and_response_format() {
    auto req = json::parse(R"({
      "messages": [{"role": "user", "content": "hi"}],
      "tools": [{"type": "function", "function": {"name": "ping", "parameters": {"type": "object", "properties": {}}}}],
      "tool_choice": "required",
      "response_format": {"type": "json_object"}
    })");
    EXPECT_TRUE(ink::Tokenizer::hy4_flash_skips_short_thinking(req, 95, 32));
    EXPECT_TRUE(!ink::Tokenizer::hy4_flash_skips_short_thinking(req, 96, 32));
    EXPECT_TRUE(!ink::Tokenizer::hy4_flash_skips_short_thinking(req, 64, 0));

    auto req_explicit = json::parse(R"({
      "messages": [{"role": "user", "content": "hi"}],
      "chat_template_kwargs": {"enable_thinking": true}
    })");
    EXPECT_TRUE(!ink::Tokenizer::hy4_flash_skips_short_thinking(req_explicit, 32, 16));

    const auto hy4_segs = ink::Tokenizer::render_hy4_flash_segments(req);
    std::string hy4_joined;
    for (const auto& s : hy4_segs) hy4_joined += s.text;
    EXPECT_TRUE(hy4_joined.find("You MUST call at least one of the available tools") != std::string::npos);
    EXPECT_TRUE(hy4_joined.find("When you do not call a function, answer only with a JSON object.") != std::string::npos);

    auto muse_short_rf = json::parse(R"({
      "messages": [{"role": "user", "content": "hi"}],
      "max_tokens": 128,
      "response_format": {"type": "json_schema", "json_schema": {"name": "x", "schema": {"type": "object"}}}
    })");
    const auto muse_segs = ink::Tokenizer::render_muse_glimmer_segments(muse_short_rf);
    std::string muse_joined;
    for (const auto& s : muse_segs) muse_joined += s.text;
    EXPECT_TRUE(muse_joined.find("Reasoning strength: 8.") != std::string::npos);
    EXPECT_TRUE(muse_joined.find("must adhere to the following json schema:") != std::string::npos);
}
