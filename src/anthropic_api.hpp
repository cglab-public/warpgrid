#pragma once
#include "json.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace ink {

enum class ChatApiFormat { OpenAI, Anthropic };

inline const char* anthropic_error_type_for_status(int status) {
    switch (status) {
        case 400: return "invalid_request_error";
        case 401: return "authentication_error";
        case 403: return "permission_error";
        case 404: return "not_found_error";
        case 413: return "request_too_large";
        case 429: return "rate_limit_error";
        case 503:
        case 529: return "overloaded_error";
        default: return "api_error";
    }
}

inline std::string format_anthropic_error_json(const std::string& type, const std::string& message) {
    return std::string("{\"type\":\"error\",\"error\":{\"type\":") + json::escape_str(type) +
           ",\"message\":" + json::escape_str(message) + "}}";
}

inline std::string map_openai_finish_to_anthropic_stop_reason(const std::string& finish_reason,
                                                              bool stop_triggered) {
    if (finish_reason == "tool_calls") return "tool_use";
    if (finish_reason == "length") return "max_tokens";
    if (stop_triggered) return "stop_sequence";
    return "end_turn";
}

inline bool parse_stream_include_usage(const json::Value& req,
                                       bool& out_include_usage,
                                       std::string& out_err) {
    out_include_usage = false;
    out_err.clear();
    if (!req.contains("stream_options") || req["stream_options"].is_null()) {
        return true;
    }
    const json::Value& so = req["stream_options"];
    if (!so.is_object()) {
        out_err = "'stream_options' must be an object";
        return false;
    }
    if (so.contains("include_usage") && !so["include_usage"].is_null()) {
        if (!so["include_usage"].is_bool()) {
            out_err = "'stream_options.include_usage' must be a boolean";
            return false;
        }
        out_include_usage = so["include_usage"].as_bool(false);
    }
    return true;
}

inline bool translate_anthropic_image_block(const json::Value& blk,
                                            json::Value& out_part,
                                            std::string& out_err) {
    if (!blk.contains("source") || !blk["source"].is_object()) {
        out_err = "image block must contain a 'source' object";
        return false;
    }
    const json::Value& src = blk["source"];
    const std::string& stype = src["type"].as_str();
    std::string data_url;
    if (stype == "base64") {
        if (!src["media_type"].is_string() || !src["data"].is_string() ||
            src["media_type"].as_str().empty() || src["data"].as_str().empty()) {
            out_err = "base64 image source must include 'media_type' and 'data'";
            return false;
        }
        data_url = "data:" + src["media_type"].as_str() + ";base64," + src["data"].as_str();
    } else if (stype == "url" && src["url"].is_string() && !src["url"].as_str().empty()) {
        data_url = src["url"].as_str();
    } else {
        out_err = "image source must be type 'base64' or 'url'";
        return false;
    }
    out_part = json::Value{};
    out_part["type"] = json::Value{json::Value::String, false, 0, "image_url"};
    out_part["image_url"]["url"] = json::Value{json::Value::String, false, 0, std::move(data_url)};
    return true;
}

inline bool extract_anthropic_text_blocks(const json::Value& content,
                                          std::string& out_text,
                                          std::string& out_err,
                                          const char* field_name) {
    out_text.clear();
    if (content.is_null()) return true;
    if (content.is_string()) {
        out_text = content.as_str();
        return true;
    }
    if (!content.is_array()) {
        out_err = std::string("'") + field_name + "' must be a string or an array of content blocks";
        return false;
    }
    for (const auto& blk : content.arr) {
        if (!blk.is_object() || !blk.contains("type") || !blk["type"].is_string()) {
            out_err = std::string("'") + field_name + "' blocks must be objects with string 'type'";
            return false;
        }
        const std::string& bt = blk["type"].as_str();
        if (bt != "text") {
            out_err = std::string("'") + field_name + "' only supports 'text' content blocks";
            return false;
        }
        if (!blk.contains("text") || !blk["text"].is_string()) {
            out_err = "text content block must have string 'text'";
            return false;
        }
        if (!out_text.empty() && !blk["text"].as_str().empty()) {
            out_text += "\n\n";
        }
        out_text += blk["text"].as_str();
    }
    return true;
}

inline bool translate_anthropic_tool_result_content(const json::Value& content,
                                                    json::Value& out_content,
                                                    std::string& out_err) {
    if (content.is_null()) {
        out_content = json::Value{json::Value::String, false, 0, ""};
        return true;
    }
    if (content.is_string()) {
        out_content = content;
        return true;
    }
    if (!content.is_array()) {
        out_err = "'tool_result.content' must be a string or an array of content blocks";
        return false;
    }
    std::string plain_text;
    std::vector<json::Value> parts;
    bool has_image = false;
    for (const auto& blk : content.arr) {
        if (!blk.is_object() || !blk.contains("type") || !blk["type"].is_string()) {
            out_err = "'tool_result.content' blocks must be objects with string 'type'";
            return false;
        }
        const std::string& bt = blk["type"].as_str();
        if (bt == "text") {
            if (!blk.contains("text") || !blk["text"].is_string()) {
                out_err = "text content block must have string 'text'";
                return false;
            }
            const std::string& txt = blk["text"].as_str();
            if (!plain_text.empty() && !txt.empty()) plain_text += "\n\n";
            plain_text += txt;
            json::Value part;
            part["type"] = json::Value{json::Value::String, false, 0, "text"};
            part["text"] = json::Value{json::Value::String, false, 0, txt};
            parts.push_back(std::move(part));
        } else if (bt == "image") {
            json::Value part;
            if (!translate_anthropic_image_block(blk, part, out_err)) {
                return false;
            }
            has_image = true;
            parts.push_back(std::move(part));
        } else {
            out_err = "Unsupported content block type '" + bt + "' in 'tool_result.content'";
            return false;
        }
    }
    if (has_image) {
        out_content = json::Value{};
        out_content.type = json::Value::Array;
        out_content.arr = std::move(parts);
    } else {
        out_content = json::Value{json::Value::String, false, 0, std::move(plain_text)};
    }
    return true;
}

inline bool translate_anthropic_messages_request(const json::Value& req,
                                                 json::Value& out,
                                                 std::string& out_err,
                                                 bool require_max_tokens = true) {
    out = json::Value{};
    out.type = json::Value::Object;
    out_err.clear();

    if (!req.is_object()) {
        out_err = "Request body must be a JSON object";
        return false;
    }
    if (req.contains("model") && !req["model"].is_null()) {
        if (!req["model"].is_string()) {
            out_err = "'model' must be a string";
            return false;
        }
        out["model"] = req["model"];
    }
    if (req.contains("max_tokens") && !req["max_tokens"].is_null()) {
        if (!req["max_tokens"].is_number() || req["max_tokens"].as_double(0.0) < 1.0) {
            out_err = "'max_tokens' must be an integer >= 1";
            return false;
        }
        out["max_tokens"] = req["max_tokens"];
    } else if (require_max_tokens) {
        out_err = "'max_tokens' is required and must be an integer >= 1";
        return false;
    }

    if (!req.contains("messages") || !req["messages"].is_array() || req["messages"].arr.empty()) {
        out_err = "'messages' must be a non-empty array";
        return false;
    }

    json::Value out_msgs;
    out_msgs.type = json::Value::Array;

    if (req.contains("system") && !req["system"].is_null()) {
        std::string sys_text;
        if (!extract_anthropic_text_blocks(req["system"], sys_text, out_err, "system")) {
            return false;
        }
        if (!sys_text.empty()) {
            json::Value sm;
            sm["role"] = json::Value{json::Value::String, false, 0, "system"};
            sm["content"] = json::Value{json::Value::String, false, 0, std::move(sys_text)};
            out_msgs.arr.push_back(std::move(sm));
        }
    }

    for (const auto& msg : req["messages"].arr) {
        if (!msg.is_object() || !msg.contains("role") || !msg["role"].is_string()) {
            out_err = "Each message must be an object with string 'role'";
            return false;
        }
        const std::string& role = msg["role"].as_str();
        if (role != "user" && role != "assistant") {
            out_err = "Message 'role' must be 'user' or 'assistant'";
            return false;
        }
        if (!msg.contains("content")) {
            out_err = "Each message must contain 'content'";
            return false;
        }
        const json::Value& content = msg["content"];
        if (content.is_string()) {
            json::Value om;
            om["role"] = json::Value{json::Value::String, false, 0, role};
            om["content"] = content;
            out_msgs.arr.push_back(std::move(om));
            continue;
        }
        if (!content.is_array()) {
            out_err = "Message 'content' must be a string or an array of content blocks";
            return false;
        }

        if (role == "user") {
            std::vector<json::Value> tool_msgs;
            std::vector<json::Value> user_parts;
            std::string plain_text;
            bool has_image = false;

            for (const auto& blk : content.arr) {
                if (!blk.is_object() || !blk.contains("type") || !blk["type"].is_string()) {
                    out_err = "Content blocks must be objects with string 'type'";
                    return false;
                }
                const std::string& bt = blk["type"].as_str();
                if (bt == "text") {
                    if (!blk.contains("text") || !blk["text"].is_string()) {
                        out_err = "text content block must have string 'text'";
                        return false;
                    }
                    const std::string& txt = blk["text"].as_str();
                    if (!plain_text.empty() && !txt.empty()) plain_text += "\n";
                    plain_text += txt;
                    json::Value part;
                    part["type"] = json::Value{json::Value::String, false, 0, "text"};
                    part["text"] = json::Value{json::Value::String, false, 0, txt};
                    user_parts.push_back(std::move(part));
                } else if (bt == "image") {
                    json::Value part;
                    if (!translate_anthropic_image_block(blk, part, out_err)) {
                        return false;
                    }
                    has_image = true;
                    user_parts.push_back(std::move(part));
                } else if (bt == "tool_result") {
                    if (!blk.contains("tool_use_id") || !blk["tool_use_id"].is_string() ||
                        blk["tool_use_id"].as_str().empty()) {
                        out_err = "tool_result block must have non-empty string 'tool_use_id'";
                        return false;
                    }
                    json::Value res_content;
                    if (blk.contains("content") && !blk["content"].is_null()) {
                        if (!translate_anthropic_tool_result_content(blk["content"], res_content, out_err)) {
                            return false;
                        }
                    } else {
                        res_content = json::Value{json::Value::String, false, 0, ""};
                    }
                    json::Value tm;
                    tm["role"] = json::Value{json::Value::String, false, 0, "tool"};
                    tm["tool_call_id"] = blk["tool_use_id"];
                    tm["content"] = std::move(res_content);
                    tool_msgs.push_back(std::move(tm));
                }
            }

            for (auto& tm : tool_msgs) {
                out_msgs.arr.push_back(std::move(tm));
            }
            if (!user_parts.empty() || tool_msgs.empty()) {
                json::Value um;
                um["role"] = json::Value{json::Value::String, false, 0, "user"};
                if (has_image) {
                    um["content"].type = json::Value::Array;
                    um["content"].arr = std::move(user_parts);
                } else {
                    um["content"] = json::Value{json::Value::String, false, 0, std::move(plain_text)};
                }
                out_msgs.arr.push_back(std::move(um));
            }
        } else {
            std::string asst_text;
            std::string asst_thinking;
            std::vector<json::Value> tool_calls;

            for (const auto& blk : content.arr) {
                if (!blk.is_object() || !blk.contains("type") || !blk["type"].is_string()) {
                    out_err = "Content blocks must be objects with string 'type'";
                    return false;
                }
                const std::string& bt = blk["type"].as_str();
                if (bt == "text") {
                    if (!blk.contains("text") || !blk["text"].is_string()) {
                        out_err = "text content block must have string 'text'";
                        return false;
                    }
                    asst_text += blk["text"].as_str();
                } else if (bt == "thinking") {
                    if (blk.contains("thinking") && blk["thinking"].is_string()) {
                        asst_thinking += blk["thinking"].as_str();
                    }
                } else if (bt == "tool_use") {
                    if (!blk.contains("id") || !blk["id"].is_string() ||
                        !blk.contains("name") || !blk["name"].is_string()) {
                        out_err = "tool_use block must contain string 'id' and 'name'";
                        return false;
                    }
                    json::Value tc;
                    tc["id"] = blk["id"];
                    tc["type"] = json::Value{json::Value::String, false, 0, "function"};
                    tc["function"]["name"] = blk["name"];
                    std::string args_str = "{}";
                    if (blk.contains("input") && !blk["input"].is_null()) {
                        args_str = blk["input"].is_string() ? blk["input"].as_str() : json::dump(blk["input"]);
                    }
                    tc["function"]["arguments"] = json::Value{json::Value::String, false, 0, std::move(args_str)};
                    tool_calls.push_back(std::move(tc));
                }
            }

            json::Value am;
            am["role"] = json::Value{json::Value::String, false, 0, "assistant"};
            am["content"] = json::Value{json::Value::String, false, 0, std::move(asst_text)};
            if (!asst_thinking.empty()) {
                am["reasoning_content"] = json::Value{json::Value::String, false, 0, std::move(asst_thinking)};
            }
            if (!tool_calls.empty()) {
                am["tool_calls"].type = json::Value::Array;
                am["tool_calls"].arr = std::move(tool_calls);
            }
            out_msgs.arr.push_back(std::move(am));
        }
    }

    if (require_max_tokens && !req["messages"].arr.empty() &&
        req["messages"].arr.back()["role"].as_str() == "assistant") {
        out_err = "Assistant message prefill is not supported; the final message must have role 'user'";
        return false;
    }

    out["messages"] = std::move(out_msgs);

    if (req.contains("tools") && !req["tools"].is_null()) {
        if (!req["tools"].is_array()) {
            out_err = "'tools' must be an array";
            return false;
        }
        json::Value out_tools;
        out_tools.type = json::Value::Array;
        for (const auto& t : req["tools"].arr) {
            if (!t.is_object() || !t.contains("name") || !t["name"].is_string() || t["name"].as_str().empty()) {
                out_err = "Each tool must be an object with non-empty string 'name'";
                return false;
            }
            json::Value ot;
            ot["type"] = json::Value{json::Value::String, false, 0, "function"};
            ot["function"]["name"] = t["name"];
            if (t.contains("description") && t["description"].is_string()) {
                ot["function"]["description"] = t["description"];
            }
            if (t.contains("input_schema") && t["input_schema"].is_object()) {
                ot["function"]["parameters"] = t["input_schema"];
            } else {
                json::Value empty_schema;
                empty_schema["type"] = json::Value{json::Value::String, false, 0, "object"};
                empty_schema["properties"].type = json::Value::Object;
                ot["function"]["parameters"] = std::move(empty_schema);
            }
            out_tools.arr.push_back(std::move(ot));
        }
        out["tools"] = std::move(out_tools);
    }

    if (req.contains("tool_choice") && !req["tool_choice"].is_null()) {
        const json::Value& tc = req["tool_choice"];
        if (tc.is_string()) {
            const std::string& s = tc.as_str();
            if (s == "auto" || s == "none") {
                out["tool_choice"] = tc;
            } else if (s == "any") {
                out["tool_choice"] = json::Value{json::Value::String, false, 0, "required"};
            } else {
                out_err = "Unsupported 'tool_choice' value";
                return false;
            }
        } else if (tc.is_object() && tc.contains("type") && tc["type"].is_string()) {
            const std::string& ttype = tc["type"].as_str();
            if (tc.contains("disable_parallel_tool_use") && !tc["disable_parallel_tool_use"].is_null()) {
                if (!tc["disable_parallel_tool_use"].is_bool()) {
                    out_err = "'tool_choice.disable_parallel_tool_use' must be a boolean";
                    return false;
                }
                if (tc["disable_parallel_tool_use"].as_bool(false)) {
                    out["parallel_tool_calls"] = json::Value{json::Value::Bool, false};
                }
            }
            if (ttype == "auto" || ttype == "none") {
                out["tool_choice"] = json::Value{json::Value::String, false, 0, ttype};
            } else if (ttype == "any") {
                out["tool_choice"] = json::Value{json::Value::String, false, 0, "required"};
            } else if (ttype == "tool") {
                if (!tc.contains("name") || !tc["name"].is_string() || tc["name"].as_str().empty()) {
                    out_err = "'tool_choice' with type 'tool' requires non-empty string 'name'";
                    return false;
                }
                json::Value otc;
                otc["type"] = json::Value{json::Value::String, false, 0, "function"};
                otc["function"]["name"] = tc["name"];
                out["tool_choice"] = std::move(otc);
            } else {
                out_err = "Unsupported 'tool_choice.type'";
                return false;
            }
        } else {
            out_err = "'tool_choice' must be an object with 'type'";
            return false;
        }
    }

    for (const char* key : {"temperature", "top_p", "top_k"}) {
        if (req.contains(key) && !req[key].is_null()) {
            if (!req[key].is_number()) {
                out_err = std::string("'") + key + "' must be a number";
                return false;
            }
            out[key] = req[key];
        }
    }

    if (req.contains("stream") && !req["stream"].is_null()) {
        if (!req["stream"].is_bool()) {
            out_err = "'stream' must be a boolean";
            return false;
        }
        out["stream"] = req["stream"];
    }

    if (req.contains("stop_sequences") && !req["stop_sequences"].is_null()) {
        if (!req["stop_sequences"].is_array()) {
            out_err = "'stop_sequences' must be an array of strings";
            return false;
        }
        for (const auto& item : req["stop_sequences"].arr) {
            if (!item.is_string()) {
                out_err = "'stop_sequences' elements must be strings";
                return false;
            }
        }
        out["stop"] = req["stop_sequences"];
    }

    if (req.contains("thinking") && !req["thinking"].is_null()) {
        const json::Value& th = req["thinking"];
        if (!th.is_object() || !th.contains("type") || !th["type"].is_string()) {
            out_err = "'thinking' must be an object with string 'type'";
            return false;
        }
        const std::string& ttype = th["type"].as_str();
        if (ttype == "enabled" || ttype == "adaptive") {
            out["thinking"] = th;
            out["chat_template_kwargs"]["enable_thinking"] = json::Value{json::Value::Bool, true};
        } else if (ttype == "disabled") {
            out["chat_template_kwargs"]["enable_thinking"] = json::Value{json::Value::Bool, false};
            out["reasoning_effort"] = json::Value{json::Value::String, false, 0, "none"};
        } else {
            out_err = "'thinking.type' must be 'enabled', 'disabled', or 'adaptive'";
            return false;
        }
    }

    auto find_mask_field = [&](const char* key) -> const json::Value* {
        if (req.contains(key) && !req[key].is_null()) {
            return &req[key];
        }
        if (req.contains("extra_body") && req["extra_body"].is_object()) {
            const auto& eb = req["extra_body"];
            if (eb.contains(key) && !eb[key].is_null()) {
                return &eb[key];
            }
        }
        return nullptr;
    };

    if (const json::Value* v = find_mask_field("mask_historical_tools")) {
        if (!v->is_bool()) {
            out_err = "'mask_historical_tools' must be a boolean";
            return false;
        }
        out["mask_historical_tools"] = *v;
    }

    if (const json::Value* v = find_mask_field("mask_historical_tools_keep")) {
        if (!v->is_number()) {
            out_err = "'mask_historical_tools_keep' must be an integer";
            return false;
        }
        const double d = v->as_double(0.0);
        if (!std::isfinite(d) || std::floor(d) != d) {
            out_err = "'mask_historical_tools_keep' must be an integer";
            return false;
        }
        out["mask_historical_tools_keep"] = *v;
    }

    return true;
}

inline json::Value parse_tool_input_object(const std::string& args_json) {
    try {
        json::Value v = json::parse(args_json);
        if (v.is_object()) return v;
    } catch (...) {
    }
    json::Value empty_obj;
    empty_obj.type = json::Value::Object;
    return empty_obj;
}

inline json::Value build_anthropic_message_response(const std::string& msg_id,
                                                    const std::string& model_name,
                                                    const std::string& full_content,
                                                    const std::string& full_reasoning,
                                                    const std::vector<json::Value>& tool_calls,
                                                    const std::string& stop_reason,
                                                    const std::string* stop_sequence,
                                                    int input_tokens,
                                                    int output_tokens,
                                                    int cache_read_input_tokens) {
    json::Value resp;
    resp["id"] = json::Value{json::Value::String, false, 0, msg_id};
    resp["type"] = json::Value{json::Value::String, false, 0, "message"};
    resp["role"] = json::Value{json::Value::String, false, 0, "assistant"};
    resp["model"] = json::Value{json::Value::String, false, 0, model_name};

    json::Value content;
    content.type = json::Value::Array;
    if (!full_reasoning.empty()) {
        json::Value tb;
        tb["type"] = json::Value{json::Value::String, false, 0, "thinking"};
        tb["thinking"] = json::Value{json::Value::String, false, 0, full_reasoning};
        content.arr.push_back(std::move(tb));
    }
    if (!full_content.empty() || (full_reasoning.empty() && tool_calls.empty())) {
        json::Value xb;
        xb["type"] = json::Value{json::Value::String, false, 0, "text"};
        xb["text"] = json::Value{json::Value::String, false, 0, full_content};
        content.arr.push_back(std::move(xb));
    }
    for (const auto& tc : tool_calls) {
        json::Value ub;
        ub["type"] = json::Value{json::Value::String, false, 0, "tool_use"};
        ub["id"] = tc["id"];
        ub["name"] = tc["function"]["name"];
        ub["input"] = parse_tool_input_object(tc["function"]["arguments"].as_str());
        content.arr.push_back(std::move(ub));
    }
    resp["content"] = std::move(content);
    resp["stop_reason"] = json::Value{json::Value::String, false, 0, stop_reason};
    if (stop_sequence != nullptr && !stop_sequence->empty()) {
        resp["stop_sequence"] = json::Value{json::Value::String, false, 0, *stop_sequence};
    } else {
        resp["stop_sequence"] = json::Value{};
    }
    const int clamped_cached = std::clamp(cache_read_input_tokens, 0, std::max(0, input_tokens));
    const int uncached_input = std::max(0, input_tokens - clamped_cached);
    resp["usage"]["input_tokens"] = json::Value{json::Value::Number, false, static_cast<double>(uncached_input)};
    resp["usage"]["output_tokens"] = json::Value{json::Value::Number, false, static_cast<double>(output_tokens)};
    resp["usage"]["cache_creation_input_tokens"] = json::Value{json::Value::Number, false, 0.0};
    resp["usage"]["cache_read_input_tokens"] = json::Value{json::Value::Number, false, static_cast<double>(clamped_cached)};
    return resp;
}

class AnthropicSseEmitter {
public:
    using SendFn = std::function<bool(const std::string&)>;

private:
    enum class OpenBlock { None, Thinking, Text, ToolUse };

    SendFn send_;
    std::string msg_id_;
    std::string model_name_;
    int input_tokens_ = 0;
    std::function<int()> cached_tokens_fn_;
    bool started_ = false;
    OpenBlock open_block_ = OpenBlock::None;
    int next_index_ = 0;
    int current_index_ = -1;

    bool send_event(const char* event_name, const std::string& data_json) {
        return send_(std::string("event: ") + event_name + "\ndata: " + data_json + "\n\n");
    }

    bool close_open_block() {
        if (open_block_ == OpenBlock::None) return true;
        int idx = current_index_;
        open_block_ = OpenBlock::None;
        current_index_ = -1;
        return send_event("content_block_stop",
                          "{\"type\":\"content_block_stop\",\"index\":" + std::to_string(idx) + "}");
    }

public:
    AnthropicSseEmitter(SendFn send_fn,
                        std::string msg_id,
                        std::string model_name,
                        int input_tokens,
                        std::function<int()> cached_tokens_fn)
        : send_(std::move(send_fn)),
          msg_id_(std::move(msg_id)),
          model_name_(std::move(model_name)),
          input_tokens_(input_tokens),
          cached_tokens_fn_(std::move(cached_tokens_fn)) {}

    bool ensure_started() {
        if (started_) return true;
        started_ = true;
        const int raw_cached = cached_tokens_fn_ ? cached_tokens_fn_() : 0;
        const int clamped_cached = std::clamp(raw_cached, 0, std::max(0, input_tokens_));
        const int uncached_input = std::max(0, input_tokens_ - clamped_cached);
        std::string payload =
            "{\"type\":\"message_start\",\"message\":{\"id\":" + json::escape_str(msg_id_) +
            ",\"type\":\"message\",\"role\":\"assistant\",\"content\":[],\"model\":" +
            json::escape_str(model_name_) +
            ",\"stop_reason\":null,\"stop_sequence\":null,\"usage\":{\"input_tokens\":" +
            std::to_string(uncached_input) +
            ",\"output_tokens\":0,\"cache_creation_input_tokens\":0,\"cache_read_input_tokens\":" +
            std::to_string(clamped_cached) + "}}}";
        return send_event("message_start", payload);
    }

    bool push_thinking(const std::string& text) {
        if (text.empty()) return true;
        if (!ensure_started()) return false;
        if (open_block_ != OpenBlock::Thinking) {
            if (!close_open_block()) return false;
            current_index_ = next_index_++;
            open_block_ = OpenBlock::Thinking;
            std::string start =
                "{\"type\":\"content_block_start\",\"index\":" + std::to_string(current_index_) +
                ",\"content_block\":{\"type\":\"thinking\",\"thinking\":\"\"}}";
            if (!send_event("content_block_start", start)) return false;
        }
        std::string delta =
            "{\"type\":\"content_block_delta\",\"index\":" + std::to_string(current_index_) +
            ",\"delta\":{\"type\":\"thinking_delta\",\"thinking\":" + json::escape_str(text) + "}}";
        return send_event("content_block_delta", delta);
    }

    bool push_text(const std::string& text) {
        if (text.empty()) return true;
        if (!ensure_started()) return false;
        if (open_block_ != OpenBlock::Text) {
            if (!close_open_block()) return false;
            current_index_ = next_index_++;
            open_block_ = OpenBlock::Text;
            std::string start =
                "{\"type\":\"content_block_start\",\"index\":" + std::to_string(current_index_) +
                ",\"content_block\":{\"type\":\"text\",\"text\":\"\"}}";
            if (!send_event("content_block_start", start)) return false;
        }
        std::string delta =
            "{\"type\":\"content_block_delta\",\"index\":" + std::to_string(current_index_) +
            ",\"delta\":{\"type\":\"text_delta\",\"text\":" + json::escape_str(text) + "}}";
        return send_event("content_block_delta", delta);
    }

    bool start_tool_use(const std::string& id, const std::string& name) {
        if (!ensure_started()) return false;
        if (!close_open_block()) return false;
        current_index_ = next_index_++;
        open_block_ = OpenBlock::ToolUse;
        std::string start =
            "{\"type\":\"content_block_start\",\"index\":" + std::to_string(current_index_) +
            ",\"content_block\":{\"type\":\"tool_use\",\"id\":" + json::escape_str(id) +
            ",\"name\":" + json::escape_str(name) + ",\"input\":{}}}";
        return send_event("content_block_start", start);
    }

    bool push_tool_json_delta(const std::string& partial_json) {
        if (partial_json.empty()) return true;
        if (open_block_ != OpenBlock::ToolUse) return true;
        std::string delta =
            "{\"type\":\"content_block_delta\",\"index\":" + std::to_string(current_index_) +
            ",\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":" + json::escape_str(partial_json) + "}}";
        return send_event("content_block_delta", delta);
    }

    bool emit_tool_use(const json::Value& tc) {
        const std::string& id = tc["id"].as_str();
        const std::string& name = tc["function"]["name"].as_str();
        const std::string args = json::dump(parse_tool_input_object(tc["function"]["arguments"].as_str()));
        if (!start_tool_use(id, name)) return false;
        if (!push_tool_json_delta(args)) return false;
        return close_open_block();
    }

    bool finish(const std::string& stop_reason,
                const std::string* stop_sequence,
                int output_tokens) {
        if (!ensure_started()) return false;
        if (!close_open_block()) return false;
        std::string stop_seq_json = (stop_sequence != nullptr && !stop_sequence->empty())
                                        ? json::escape_str(*stop_sequence)
                                        : std::string("null");
        std::string md =
            "{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":" + json::escape_str(stop_reason) +
            ",\"stop_sequence\":" + stop_seq_json + "},\"usage\":{\"output_tokens\":" +
            std::to_string(output_tokens) + "}}";
        if (!send_event("message_delta", md)) return false;
        return send_event("message_stop", "{\"type\":\"message_stop\"}");
    }

    bool send_error(const std::string& type, const std::string& message) {
        return send_event("error", format_anthropic_error_json(type, message));
    }
};

}
