#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace ink {

enum class ChatFormat : uint8_t {
    Inkling,
    DeepSeek
};

enum class ChatTemplate : uint8_t {
    Inkling,
    Qwen4,
    Ergo,
    ChatML,
    DeepSeekR1,
    Llama3,
    Gemma,
    Gemma4,
    MuseGlimmer,
    Mistral5,
    Hy4Flash,
    Dory2,
    Jinja
};

enum class PreTokPolicy : uint8_t {
    Default,
    SpmWholeChunk,
    Gemma4NewlineSplit,
    Qwen4Legacy
};

enum class ThinkTagPolicy : uint8_t {
    None,
    Always,
    IfTokensPresent
};

enum class PromptThinkOpenPolicy : uint8_t {
    WhitespaceAfterThink,
    ExactThinkOnly,
    Gemma4ThoughtChannel
};

enum class ToolCallFormat : uint8_t {
    Json,
    Qwen4Xml,
    Hy4FlashArgs,
    Gemma4Call,
    Mistral5Args,
    MuseAtem,
    DeepSeekDsml
};

enum class ResponseFormatPolicy : uint8_t {
    None,
    JsonSchemaOnly,
    JsonObjectAndSchema
};

inline constexpr int32_t kKeepExistingTokenId = -2;
inline constexpr size_t kChatTemplateCount = 13;
inline constexpr size_t kChatFormatCount = 2;

struct ChatTemplateSpec {
    ChatTemplate id;
    const char* name;
    PreTokPolicy pretok_policy;
    bool whole_newline_vocab_lookup;
    ThinkTagPolicy think_tag_policy;
    PromptThinkOpenPolicy prompt_think_open_policy;
    bool uses_muse_content_prefill;
    int min_thinking_max_tokens;
    ToolCallFormat tool_call_format;
    bool supports_tool_choice_none;
    bool supports_tool_choice_required;
    bool supports_named_tool_choice;
    ResponseFormatPolicy response_format_policy;
    bool configures_special_tokens;
    bool clear_bos_on_set;
    bool clear_bos_text_if_missing;
    bool ensure_bos_special;
    bool dynamic_gemma_v4_detection;
    const char* bos_token;
    int32_t bos_fallback_id;
    const char* eos_token;
    int32_t eos_fallback_id;
    const char* eos_alt_token;
    const char* eos_alt_fallback_token;
    int32_t eos_alt_fallback_id;
    const char* think_open_token;
    int32_t think_open_fallback_id;
    const char* think_close_token;
    int32_t think_close_fallback_id;
    const char* tool_call_open_token;
    int32_t tool_call_open_fallback_id;
    const char* tool_call_close_token;
    int32_t tool_call_close_fallback_id;
    const char* tool_calls_open_token;
    const char* tool_calls_close_token;
    const char* tool_response_token;
    int32_t tool_response_fallback_id;
    const char* image_token;
    int32_t image_fallback_id;
    const char* turn_open_token;
    const char* turn_close_token;
    const char* muse_start_token;
    int32_t muse_start_fallback_id;
    const char* muse_message_token;
    int32_t muse_message_fallback_id;
    const char* muse_eom_token;
    int32_t muse_eom_fallback_id;
    std::array<const char*, 6> ensure_specials;
};

struct ChatFormatSpec {
    ChatFormat id;
    const char* name;
    ToolCallFormat tool_call_format;
    bool supports_tool_choice_none;
    bool supports_tool_choice_required;
    bool supports_named_tool_choice;
    ResponseFormatPolicy response_format_policy;
    const char* think_open_token;
    const char* think_close_token;
    const char* tool_calls_open_token;
    const char* tool_calls_close_token;
};

inline constexpr std::array<ChatTemplateSpec, kChatTemplateCount> kChatTemplateSpecs = {{
    {
        ChatTemplate::Inkling,
        "inkling",
        PreTokPolicy::Default,
        false,
        ThinkTagPolicy::None,
        PromptThinkOpenPolicy::WhitespaceAfterThink,
        false,
        0,
        ToolCallFormat::Json,
        false,
        false,
        false,
        ResponseFormatPolicy::None,
        false,
        false,
        false,
        false,
        false,
        nullptr,
        kKeepExistingTokenId,
        "<|content_model_end_sampling|>",
        200006,
        nullptr,
        nullptr,
        -1,
        "<|content_thinking|>",
        200007,
        nullptr,
        -1,
        "<|content_invoke_tool_json|>",
        200012,
        nullptr,
        -1,
        nullptr,
        nullptr,
        nullptr,
        kKeepExistingTokenId,
        "<|unused_200054|>",
        200054,
        "<|message_user|>",
        "<|end_message|>",
        nullptr,
        -1,
        nullptr,
        -1,
        nullptr,
        -1,
        {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr}
    },
    {
        ChatTemplate::Qwen4,
        "qwen4",
        PreTokPolicy::Qwen4Legacy,
        false,
        ThinkTagPolicy::Always,
        PromptThinkOpenPolicy::ExactThinkOnly,
        false,
        0,
        ToolCallFormat::Qwen4Xml,
        false,
        false,
        false,
        ResponseFormatPolicy::None,
        true,
        false,
        false,
        false,
        false,
        nullptr,
        kKeepExistingTokenId,
        "<|im_end|>",
        248046,
        "<|endoftext|>",
        nullptr,
        248044,
        "<think>",
        -1,
        "</think>",
        -1,
        "<tool_call>",
        -1,
        "</tool_call>",
        -1,
        nullptr,
        nullptr,
        nullptr,
        kKeepExistingTokenId,
        "<|image_pad|>",
        248056,
        "<|im_start|>",
        "<|im_end|>",
        nullptr,
        -1,
        nullptr,
        -1,
        nullptr,
        -1,
        {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr}
    },
    {
        ChatTemplate::Ergo,
        "ergo",
        PreTokPolicy::SpmWholeChunk,
        false,
        ThinkTagPolicy::Always,
        PromptThinkOpenPolicy::WhitespaceAfterThink,
        false,
        0,
        ToolCallFormat::Json,
        true,
        false,
        false,
        ResponseFormatPolicy::None,
        true,
        false,
        false,
        false,
        false,
        nullptr,
        kKeepExistingTokenId,
        "<ctrl100>",
        248,
        "<eos>",
        nullptr,
        1,
        "<ctrl1>",
        -1,
        "<ctrl2>",
        -1,
        "<ctrl3>",
        -1,
        "<ctrl4>",
        -1,
        nullptr,
        nullptr,
        nullptr,
        kKeepExistingTokenId,
        nullptr,
        kKeepExistingTokenId,
        "<ctrl0>",
        "<ctrl100>",
        nullptr,
        -1,
        nullptr,
        -1,
        nullptr,
        -1,
        {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr}
    },
    {
        ChatTemplate::ChatML,
        "chatml",
        PreTokPolicy::Default,
        false,
        ThinkTagPolicy::Always,
        PromptThinkOpenPolicy::WhitespaceAfterThink,
        false,
        0,
        ToolCallFormat::Json,
        false,
        false,
        false,
        ResponseFormatPolicy::None,
        true,
        true,
        false,
        false,
        false,
        nullptr,
        -1,
        "<|im_end|>",
        kKeepExistingTokenId,
        "<|endoftext|>",
        nullptr,
        -1,
        "<think>",
        -1,
        "</think>",
        -1,
        "<tool_call>",
        -1,
        "</tool_call>",
        -1,
        nullptr,
        nullptr,
        nullptr,
        kKeepExistingTokenId,
        nullptr,
        -1,
        "<|im_start|>",
        "<|im_end|>",
        nullptr,
        -1,
        nullptr,
        -1,
        nullptr,
        -1,
        {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr}
    },
    {
        ChatTemplate::DeepSeekR1,
        "deepseek_r1",
        PreTokPolicy::Default,
        false,
        ThinkTagPolicy::Always,
        PromptThinkOpenPolicy::WhitespaceAfterThink,
        false,
        0,
        ToolCallFormat::Json,
        false,
        false,
        false,
        ResponseFormatPolicy::None,
        true,
        false,
        true,
        false,
        false,
        "<\xEF\xBD\x9C" "begin\xE2\x96\x81of\xE2\x96\x81sentence\xEF\xBD\x9C>",
        -1,
        "<\xEF\xBD\x9C" "end\xE2\x96\x81of\xE2\x96\x81sentence\xEF\xBD\x9C>",
        kKeepExistingTokenId,
        "<|im_end|>",
        "<|eot_id|>",
        -1,
        "<think>",
        -1,
        "</think>",
        -1,
        "<tool_call>",
        -1,
        "</tool_call>",
        -1,
        nullptr,
        nullptr,
        nullptr,
        kKeepExistingTokenId,
        nullptr,
        -1,
        "<\xEF\xBD\x9C" "User\xEF\xBD\x9C>",
        "<\xEF\xBD\x9C" "end\xE2\x96\x81of\xE2\x96\x81sentence\xEF\xBD\x9C>",
        nullptr,
        -1,
        nullptr,
        -1,
        nullptr,
        -1,
        {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr}
    },
    {
        ChatTemplate::Llama3,
        "llama3",
        PreTokPolicy::Default,
        false,
        ThinkTagPolicy::None,
        PromptThinkOpenPolicy::WhitespaceAfterThink,
        false,
        0,
        ToolCallFormat::Json,
        false,
        false,
        false,
        ResponseFormatPolicy::None,
        true,
        false,
        true,
        false,
        false,
        "<|begin_of_text|>",
        -1,
        "<|eot_id|>",
        kKeepExistingTokenId,
        "<|end_of_text|>",
        nullptr,
        -1,
        nullptr,
        -1,
        nullptr,
        -1,
        "<tool_call>",
        -1,
        "</tool_call>",
        -1,
        nullptr,
        nullptr,
        nullptr,
        kKeepExistingTokenId,
        nullptr,
        -1,
        "<|start_header_id|>",
        "<|eot_id|>",
        nullptr,
        -1,
        nullptr,
        -1,
        nullptr,
        -1,
        {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr}
    },
    {
        ChatTemplate::Gemma,
        "gemma",
        PreTokPolicy::Default,
        false,
        ThinkTagPolicy::IfTokensPresent,
        PromptThinkOpenPolicy::WhitespaceAfterThink,
        false,
        0,
        ToolCallFormat::Json,
        false,
        false,
        false,
        ResponseFormatPolicy::None,
        true,
        false,
        true,
        false,
        true,
        "<bos>",
        -1,
        "<end_of_turn>",
        kKeepExistingTokenId,
        "<eos>",
        nullptr,
        -1,
        "<think>",
        -1,
        "</think>",
        -1,
        "<tool_call>",
        -1,
        "</tool_call>",
        -1,
        nullptr,
        nullptr,
        nullptr,
        kKeepExistingTokenId,
        nullptr,
        -1,
        "<start_of_turn>",
        "<end_of_turn>",
        nullptr,
        -1,
        nullptr,
        -1,
        nullptr,
        -1,
        {"<|channel>", "<channel|>", "<thought>", "</thought>", nullptr, nullptr}
    },
    {
        ChatTemplate::Gemma4,
        "gemma4",
        PreTokPolicy::Gemma4NewlineSplit,
        true,
        ThinkTagPolicy::Always,
        PromptThinkOpenPolicy::Gemma4ThoughtChannel,
        false,
        0,
        ToolCallFormat::Gemma4Call,
        true,
        false,
        false,
        ResponseFormatPolicy::None,
        true,
        false,
        false,
        true,
        false,
        "<bos>",
        2,
        "<turn|>",
        106,
        "<eos>",
        nullptr,
        1,
        "<|channel>",
        100,
        "<channel|>",
        101,
        "<|tool_call>",
        48,
        "<tool_call|>",
        49,
        nullptr,
        nullptr,
        "<|tool_response>",
        50,
        "<|image|>",
        -1,
        "<|turn>",
        "<turn|>",
        nullptr,
        -1,
        nullptr,
        -1,
        nullptr,
        -1,
        {"<|turn>", "<turn|>", "<|channel>", "<channel|>", nullptr, nullptr}
    },
    {
        ChatTemplate::MuseGlimmer,
        "muse_glimmer",
        PreTokPolicy::Default,
        false,
        ThinkTagPolicy::None,
        PromptThinkOpenPolicy::WhitespaceAfterThink,
        true,
        128,
        ToolCallFormat::MuseAtem,
        true,
        false,
        false,
        ResponseFormatPolicy::JsonSchemaOnly,
        true,
        false,
        false,
        false,
        false,
        "<|begin_of_text|>",
        200000,
        "<|eot|>",
        200008,
        "<|end_of_text|>",
        nullptr,
        200001,
        nullptr,
        -1,
        nullptr,
        -1,
        nullptr,
        -1,
        nullptr,
        -1,
        nullptr,
        nullptr,
        nullptr,
        -1,
        "<|patch|>",
        200092,
        "<|start|>",
        "<|eot|>",
        "<|start|>",
        200022,
        "<|message|>",
        200023,
        "<|eom|>",
        200007,
        {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr}
    },
    {
        ChatTemplate::Mistral5,
        "mistral5",
        PreTokPolicy::Default,
        false,
        ThinkTagPolicy::Always,
        PromptThinkOpenPolicy::WhitespaceAfterThink,
        false,
        0,
        ToolCallFormat::Mistral5Args,
        false,
        false,
        false,
        ResponseFormatPolicy::None,
        true,
        false,
        false,
        false,
        false,
        "<s>",
        1,
        "</s>",
        2,
        nullptr,
        nullptr,
        -1,
        "[THINK]",
        -1,
        "[/THINK]",
        -1,
        "[TOOL_CALLS]",
        -1,
        nullptr,
        -1,
        nullptr,
        nullptr,
        "[TOOL_RESULTS]",
        -1,
        "[IMG]",
        10,
        "[INST]",
        "</s>",
        nullptr,
        -1,
        nullptr,
        -1,
        nullptr,
        -1,
        {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr}
    },
    {
        ChatTemplate::Hy4Flash,
        "hy4_flash",
        PreTokPolicy::Default,
        false,
        ThinkTagPolicy::Always,
        PromptThinkOpenPolicy::WhitespaceAfterThink,
        false,
        96,
        ToolCallFormat::Hy4FlashArgs,
        true,
        true,
        true,
        ResponseFormatPolicy::JsonObjectAndSchema,
        true,
        true,
        false,
        false,
        false,
        nullptr,
        -1,
        "<\xEF\xBD\x9Chy_end:opensource\xEF\xBD\x9C>",
        kKeepExistingTokenId,
        nullptr,
        nullptr,
        -1,
        "<think:opensource>",
        -1,
        "</think:opensource>",
        -1,
        "<tool_call:opensource>",
        -1,
        "</tool_call:opensource>",
        -1,
        "<tool_calls:opensource>",
        "</tool_calls:opensource>",
        nullptr,
        kKeepExistingTokenId,
        "<\xEF\xBD\x9Chy_image\xE2\x96\x81pad:opensource\xEF\xBD\x9C>",
        -1,
        "<\xEF\xBD\x9Chy_start:opensource\xEF\xBD\x9C>",
        "<\xEF\xBD\x9Chy_end:opensource\xEF\xBD\x9C>",
        nullptr,
        -1,
        nullptr,
        -1,
        nullptr,
        -1,
        {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr}
    },
    {
        ChatTemplate::Dory2,
        "dory2",
        PreTokPolicy::Qwen4Legacy,
        false,
        ThinkTagPolicy::Always,
        PromptThinkOpenPolicy::WhitespaceAfterThink,
        false,
        0,
        ToolCallFormat::Qwen4Xml,
        false,
        false,
        false,
        ResponseFormatPolicy::None,
        true,
        true,
        false,
        false,
        false,
        nullptr,
        -1,
        "<|im_end|>",
        11,
        "</s>",
        nullptr,
        -1,
        "<think>",
        -1,
        "</think>",
        -1,
        "<tool_call>",
        -1,
        "</tool_call>",
        -1,
        nullptr,
        nullptr,
        "<tool_response>",
        -1,
        nullptr,
        kKeepExistingTokenId,
        "<|im_start|>",
        "<|im_end|>",
        nullptr,
        -1,
        nullptr,
        -1,
        nullptr,
        -1,
        {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr}
    },
    {
        ChatTemplate::Jinja,
        "jinja",
        PreTokPolicy::Default,
        false,
        ThinkTagPolicy::IfTokensPresent,
        PromptThinkOpenPolicy::WhitespaceAfterThink,
        false,
        0,
        ToolCallFormat::Json,
        false,
        false,
        false,
        ResponseFormatPolicy::None,
        false,
        false,
        false,
        false,
        false,
        nullptr,
        kKeepExistingTokenId,
        nullptr,
        kKeepExistingTokenId,
        nullptr,
        nullptr,
        -1,
        nullptr,
        kKeepExistingTokenId,
        nullptr,
        kKeepExistingTokenId,
        nullptr,
        kKeepExistingTokenId,
        nullptr,
        kKeepExistingTokenId,
        nullptr,
        nullptr,
        nullptr,
        kKeepExistingTokenId,
        nullptr,
        kKeepExistingTokenId,
        "<|im_start|>",
        "<|im_end|>",
        nullptr,
        -1,
        nullptr,
        -1,
        nullptr,
        -1,
        {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr}
    }
}};

inline constexpr std::array<ChatFormatSpec, kChatFormatCount> kChatFormatSpecs = {{
    {
        ChatFormat::Inkling,
        "inkling",
        ToolCallFormat::Json,
        false,
        false,
        false,
        ResponseFormatPolicy::None,
        "<|content_thinking|>",
        nullptr,
        nullptr,
        nullptr
    },
    {
        ChatFormat::DeepSeek,
        "deepseek_dsml",
        ToolCallFormat::DeepSeekDsml,
        true,
        true,
        false,
        ResponseFormatPolicy::None,
        "<think>",
        "</think>",
        "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C calls>",
        "</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C calls>"
    }
}};

inline constexpr bool validate_chat_template_registry() noexcept {
    for (size_t i = 0; i < kChatTemplateSpecs.size(); ++i) {
        if (static_cast<size_t>(kChatTemplateSpecs[i].id) != i) return false;
        if (!kChatTemplateSpecs[i].name || kChatTemplateSpecs[i].name[0] == '\0') return false;
        if (!kChatTemplateSpecs[i].turn_open_token || kChatTemplateSpecs[i].turn_open_token[0] == '\0') return false;
        if (!kChatTemplateSpecs[i].turn_close_token || kChatTemplateSpecs[i].turn_close_token[0] == '\0') return false;
    }
    for (size_t i = 0; i < kChatFormatSpecs.size(); ++i) {
        if (static_cast<size_t>(kChatFormatSpecs[i].id) != i) return false;
        if (!kChatFormatSpecs[i].name || kChatFormatSpecs[i].name[0] == '\0') return false;
    }
    return true;
}

static_assert(validate_chat_template_registry(), "ChatTemplateSpec registry table mismatch");

inline constexpr const ChatTemplateSpec& chat_template_spec(ChatTemplate tpl) noexcept {
    const size_t idx = static_cast<size_t>(tpl);
    return idx < kChatTemplateSpecs.size() ? kChatTemplateSpecs[idx] : kChatTemplateSpecs[0];
}

inline constexpr const ChatFormatSpec& chat_format_spec(ChatFormat fmt) noexcept {
    const size_t idx = static_cast<size_t>(fmt);
    return idx < kChatFormatSpecs.size() ? kChatFormatSpecs[idx] : kChatFormatSpecs[0];
}

}
