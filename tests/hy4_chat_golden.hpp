#pragma once
#include <string_view>

/** Chat requests and the prompts that Tencent's published Hy4.1-flash chat template renders for them. */
namespace hy4_chat_golden {

struct Case {
    std::string_view name;
    std::string_view request;
    std::string_view prompt;
};

inline constexpr Case kCases[] = {
    {"user_only",
     R"HY4({"messages": [{"role": "user", "content": "Hello"}]})HY4",
     R"HY4(<｜hy_start:opensource｜>system<｜hy_middle:opensource｜><｜reasoning_mode:opensource｜>reasoning_effort:high<｜hy_end:opensource｜><｜hy_start:opensource｜>user<｜hy_middle:opensource｜>Hello<｜hy_end:opensource｜><｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜><think:opensource>)HY4"},
    {"no_think",
     R"HY4({"messages": [{"role": "user", "content": "Hello"}], "reasoning_effort": "no_think"})HY4",
     R"HY4(<｜hy_start:opensource｜>system<｜hy_middle:opensource｜><｜reasoning_mode:opensource｜>reasoning_effort:no_think<｜hy_end:opensource｜><｜hy_start:opensource｜>user<｜hy_middle:opensource｜>Hello<｜hy_end:opensource｜><｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜><think:opensource></think:opensource>)HY4"},
    {"system",
     R"HY4({"messages": [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"}]})HY4",
     R"HY4(<｜hy_start:opensource｜>system<｜hy_middle:opensource｜>Be brief.<｜reasoning_mode:opensource｜>reasoning_effort:high<｜hy_end:opensource｜><｜hy_start:opensource｜>user<｜hy_middle:opensource｜>Hi<｜hy_end:opensource｜><｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜><think:opensource>)HY4"},
    {"tools_no_system",
     R"HY4({"messages": [{"role": "user", "content": "Weather?"}], "tools": [{"type": "function", "function": {"name": "get_weather", "description": "Look up \"weather\" <now> & later, café", "strict": true, "parameters": {"type": "object", "properties": {"unit": {"type": "string", "enum": ["c", "f"], "default": "c"}, "city": {"type": "string"}, "radius": {"type": "number", "minimum": 0.1, "maximum": 2.5}}, "required": ["unit", "city"], "additionalProperties": false}}}, {"type": "function", "function": {"name": "clock", "parameters": {"type": "object", "properties": {}}}}]})HY4",
     R"HY4(<｜hy_start:opensource｜>system<｜hy_middle:opensource｜># Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{"name": "get_weather", "description": "Look up \"weather\" <now> & later, café", "parameters": {"type": "object", "properties": {"unit": {"type": "string", "enum": ["c", "f"], "default": "c"}, "city": {"type": "string"}, "radius": {"type": "number", "minimum": 0.1, "maximum": 2.5}}, "required": ["unit", "city"], "additionalProperties": false}}
{"name": "clock", "parameters": {"type": "object", "properties": {}}}
</tools>

For function call returns, you should first print <tool_calls:opensource>
For each function call, you should return object like:
<tool_call:opensource>{function-name}<arg_key:opensource>{arg-key-1}</arg_key:opensource><arg_value:opensource>{arg-value-1}</arg_value:opensource><arg_key:opensource>{arg-key-2}</arg_key:opensource><arg_value:opensource>{arg-value-2}</arg_value:opensource>...</tool_call:opensource>
At the end of function call returns, you should print </tool_calls:opensource><｜reasoning_mode:opensource｜>reasoning_effort:high<｜hy_end:opensource｜><｜hy_start:opensource｜>user<｜hy_middle:opensource｜>Weather?<｜hy_end:opensource｜><｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜><think:opensource>)HY4"},
    {"tools_and_system",
     R"HY4({"messages": [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Weather?"}], "tools": [{"type": "function", "function": {"name": "get_weather", "description": "Look up \"weather\" <now> & later, café", "strict": true, "parameters": {"type": "object", "properties": {"unit": {"type": "string", "enum": ["c", "f"], "default": "c"}, "city": {"type": "string"}, "radius": {"type": "number", "minimum": 0.1, "maximum": 2.5}}, "required": ["unit", "city"], "additionalProperties": false}}}, {"type": "function", "function": {"name": "hidden", "defer_loading": true, "parameters": {}}}, {"type": "function", "function": {"name": "clock", "parameters": {"type": "object", "properties": {}}}}]})HY4",
     R"HY4(<｜hy_start:opensource｜>system<｜hy_middle:opensource｜># Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{"name": "get_weather", "description": "Look up \"weather\" <now> & later, café", "parameters": {"type": "object", "properties": {"unit": {"type": "string", "enum": ["c", "f"], "default": "c"}, "city": {"type": "string"}, "radius": {"type": "number", "minimum": 0.1, "maximum": 2.5}}, "required": ["unit", "city"], "additionalProperties": false}}
{"name": "clock", "parameters": {"type": "object", "properties": {}}}
</tools>

For function call returns, you should first print <tool_calls:opensource>
For each function call, you should return object like:
<tool_call:opensource>{function-name}<arg_key:opensource>{arg-key-1}</arg_key:opensource><arg_value:opensource>{arg-value-1}</arg_value:opensource><arg_key:opensource>{arg-key-2}</arg_key:opensource><arg_value:opensource>{arg-value-2}</arg_value:opensource>...</tool_call:opensource>
At the end of function call returns, you should print </tool_calls:opensource>

Be brief.<｜reasoning_mode:opensource｜>reasoning_effort:high<｜hy_end:opensource｜><｜hy_start:opensource｜>user<｜hy_middle:opensource｜>Weather?<｜hy_end:opensource｜><｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜><think:opensource>)HY4"},
    {"tools_empty_system",
     R"HY4({"messages": [{"role": "system", "content": ""}, {"role": "user", "content": "Weather?"}], "tools": [{"type": "function", "function": {"name": "clock", "parameters": {"type": "object", "properties": {}}}}]})HY4",
     R"HY4(<｜hy_start:opensource｜>system<｜hy_middle:opensource｜># Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{"name": "clock", "parameters": {"type": "object", "properties": {}}}
</tools>

For function call returns, you should first print <tool_calls:opensource>
For each function call, you should return object like:
<tool_call:opensource>{function-name}<arg_key:opensource>{arg-key-1}</arg_key:opensource><arg_value:opensource>{arg-value-1}</arg_value:opensource><arg_key:opensource>{arg-key-2}</arg_key:opensource><arg_value:opensource>{arg-value-2}</arg_value:opensource>...</tool_call:opensource>
At the end of function call returns, you should print </tool_calls:opensource><｜reasoning_mode:opensource｜>reasoning_effort:high<｜hy_end:opensource｜><｜hy_start:opensource｜>user<｜hy_middle:opensource｜>Weather?<｜hy_end:opensource｜><｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜><think:opensource>)HY4"},
    {"history_drops_old_reasoning",
     R"HY4({"messages": [{"role": "user", "content": "1"}, {"role": "assistant", "content": "one", "reasoning_content": "old"}, {"role": "user", "content": "2"}]})HY4",
     R"HY4(<｜hy_start:opensource｜>system<｜hy_middle:opensource｜><｜reasoning_mode:opensource｜>reasoning_effort:high<｜hy_end:opensource｜><｜hy_start:opensource｜>user<｜hy_middle:opensource｜>1<｜hy_end:opensource｜><｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜><think:opensource></think:opensource>one<｜hy_end:opensource｜><｜hy_start:opensource｜>user<｜hy_middle:opensource｜>2<｜hy_end:opensource｜><｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜><think:opensource>)HY4"},
    {"tool_round_reordered",
     R"HY4({"messages": [{"role": "user", "content": "Go"}, {"role": "assistant", "content": "Checking.", "reasoning_content": "need both", "tool_calls": [{"id": "a1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"unit\": \"c\", \"city\": \"São Paulo\", \"radius\": 0.1}"}}, {"id": "b2", "type": "function", "function": {"name": "clock", "arguments": "{}"}}]}, {"role": "tool", "tool_call_id": "b2", "content": "12:00"}, {"role": "tool", "tool_call_id": "a1", "content": "{\"temp\": 21}"}], "tools": [{"type": "function", "function": {"name": "get_weather", "description": "Look up \"weather\" <now> & later, café", "strict": true, "parameters": {"type": "object", "properties": {"unit": {"type": "string", "enum": ["c", "f"], "default": "c"}, "city": {"type": "string"}, "radius": {"type": "number", "minimum": 0.1, "maximum": 2.5}}, "required": ["unit", "city"], "additionalProperties": false}}}, {"type": "function", "function": {"name": "clock", "parameters": {"type": "object", "properties": {}}}}]})HY4",
     R"HY4(<｜hy_start:opensource｜>system<｜hy_middle:opensource｜># Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{"name": "get_weather", "description": "Look up \"weather\" <now> & later, café", "parameters": {"type": "object", "properties": {"unit": {"type": "string", "enum": ["c", "f"], "default": "c"}, "city": {"type": "string"}, "radius": {"type": "number", "minimum": 0.1, "maximum": 2.5}}, "required": ["unit", "city"], "additionalProperties": false}}
{"name": "clock", "parameters": {"type": "object", "properties": {}}}
</tools>

For function call returns, you should first print <tool_calls:opensource>
For each function call, you should return object like:
<tool_call:opensource>{function-name}<arg_key:opensource>{arg-key-1}</arg_key:opensource><arg_value:opensource>{arg-value-1}</arg_value:opensource><arg_key:opensource>{arg-key-2}</arg_key:opensource><arg_value:opensource>{arg-value-2}</arg_value:opensource>...</tool_call:opensource>
At the end of function call returns, you should print </tool_calls:opensource><｜reasoning_mode:opensource｜>reasoning_effort:high<｜hy_end:opensource｜><｜hy_start:opensource｜>user<｜hy_middle:opensource｜>Go<｜hy_end:opensource｜><｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜><think:opensource>need both</think:opensource>Checking.<tool_calls:opensource><tool_call:opensource>get_weather<arg_key:opensource>unit</arg_key:opensource><arg_value:opensource>c</arg_value:opensource><arg_key:opensource>city</arg_key:opensource><arg_value:opensource>São Paulo</arg_value:opensource><arg_key:opensource>radius</arg_key:opensource><arg_value:opensource>0.1</arg_value:opensource></tool_call:opensource><tool_call:opensource>clock</tool_call:opensource></tool_calls:opensource><｜hy_end:opensource｜><｜hy_start:opensource｜>tool<｜hy_middle:opensource｜><tool_response:opensource>{"temp": 21}</tool_response:opensource><tool_response:opensource>12:00</tool_response:opensource><｜hy_end:opensource｜><｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜><think:opensource>)HY4"},
    {"tool_round_unknown_ids",
     R"HY4({"messages": [{"role": "user", "content": "Go"}, {"role": "assistant", "content": null, "tool_calls": [{"id": "a1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"unit\": \"c\", \"city\": \"São Paulo\", \"radius\": 0.1}"}}, {"id": "b2", "type": "function", "function": {"name": "clock", "arguments": "{}"}}]}, {"role": "tool", "tool_call_id": "x", "content": "first"}, {"role": "tool", "tool_call_id": "a1", "content": "second"}], "tools": [{"type": "function", "function": {"name": "get_weather", "description": "Look up \"weather\" <now> & later, café", "strict": true, "parameters": {"type": "object", "properties": {"unit": {"type": "string", "enum": ["c", "f"], "default": "c"}, "city": {"type": "string"}, "radius": {"type": "number", "minimum": 0.1, "maximum": 2.5}}, "required": ["unit", "city"], "additionalProperties": false}}}, {"type": "function", "function": {"name": "clock", "parameters": {"type": "object", "properties": {}}}}]})HY4",
     R"HY4(<｜hy_start:opensource｜>system<｜hy_middle:opensource｜># Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{"name": "get_weather", "description": "Look up \"weather\" <now> & later, café", "parameters": {"type": "object", "properties": {"unit": {"type": "string", "enum": ["c", "f"], "default": "c"}, "city": {"type": "string"}, "radius": {"type": "number", "minimum": 0.1, "maximum": 2.5}}, "required": ["unit", "city"], "additionalProperties": false}}
{"name": "clock", "parameters": {"type": "object", "properties": {}}}
</tools>

For function call returns, you should first print <tool_calls:opensource>
For each function call, you should return object like:
<tool_call:opensource>{function-name}<arg_key:opensource>{arg-key-1}</arg_key:opensource><arg_value:opensource>{arg-value-1}</arg_value:opensource><arg_key:opensource>{arg-key-2}</arg_key:opensource><arg_value:opensource>{arg-value-2}</arg_value:opensource>...</tool_call:opensource>
At the end of function call returns, you should print </tool_calls:opensource><｜reasoning_mode:opensource｜>reasoning_effort:high<｜hy_end:opensource｜><｜hy_start:opensource｜>user<｜hy_middle:opensource｜>Go<｜hy_end:opensource｜><｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜><think:opensource></think:opensource><tool_calls:opensource><tool_call:opensource>get_weather<arg_key:opensource>unit</arg_key:opensource><arg_value:opensource>c</arg_value:opensource><arg_key:opensource>city</arg_key:opensource><arg_value:opensource>São Paulo</arg_value:opensource><arg_key:opensource>radius</arg_key:opensource><arg_value:opensource>0.1</arg_value:opensource></tool_call:opensource><tool_call:opensource>clock</tool_call:opensource></tool_calls:opensource><｜hy_end:opensource｜><｜hy_start:opensource｜>tool<｜hy_middle:opensource｜><tool_response:opensource>first</tool_response:opensource><tool_response:opensource>second</tool_response:opensource><｜hy_end:opensource｜><｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜><think:opensource>)HY4"},
    {"reasoning_after_last_user_without_tools",
     R"HY4({"messages": [{"role": "user", "content": "Go"}, {"role": "assistant", "content": "", "reasoning": "now", "reasoning_content": "ignored", "tool_calls": [{"id": "a1", "type": "function", "function": {"name": "get_weather", "arguments": {"unit": "c", "city": "São Paulo", "radius": 0.1}}}]}, {"role": "tool", "tool_call_id": "a1", "content": "ok"}]})HY4",
     R"HY4(<｜hy_start:opensource｜>system<｜hy_middle:opensource｜><｜reasoning_mode:opensource｜>reasoning_effort:high<｜hy_end:opensource｜><｜hy_start:opensource｜>user<｜hy_middle:opensource｜>Go<｜hy_end:opensource｜><｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜><think:opensource>now</think:opensource><tool_calls:opensource><tool_call:opensource>get_weather<arg_key:opensource>unit</arg_key:opensource><arg_value:opensource>c</arg_value:opensource><arg_key:opensource>city</arg_key:opensource><arg_value:opensource>São Paulo</arg_value:opensource><arg_key:opensource>radius</arg_key:opensource><arg_value:opensource>0.1</arg_value:opensource></tool_call:opensource></tool_calls:opensource><｜hy_end:opensource｜><｜hy_start:opensource｜>tool<｜hy_middle:opensource｜><tool_response:opensource>ok</tool_response:opensource><｜hy_end:opensource｜><｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜><think:opensource>)HY4"},
    {"no_think_blanks_history",
     R"HY4({"messages": [{"role": "user", "content": "1"}, {"role": "assistant", "content": "one", "reasoning_content": "old"}, {"role": "user", "content": "2"}], "tools": [{"type": "function", "function": {"name": "clock", "parameters": {"type": "object", "properties": {}}}}], "reasoning_effort": "no_think"})HY4",
     R"HY4(<｜hy_start:opensource｜>system<｜hy_middle:opensource｜># Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{"name": "clock", "parameters": {"type": "object", "properties": {}}}
</tools>

For function call returns, you should first print <tool_calls:opensource>
For each function call, you should return object like:
<tool_call:opensource>{function-name}<arg_key:opensource>{arg-key-1}</arg_key:opensource><arg_value:opensource>{arg-value-1}</arg_value:opensource><arg_key:opensource>{arg-key-2}</arg_key:opensource><arg_value:opensource>{arg-value-2}</arg_value:opensource>...</tool_call:opensource>
At the end of function call returns, you should print </tool_calls:opensource><｜reasoning_mode:opensource｜>reasoning_effort:no_think<｜hy_end:opensource｜><｜hy_start:opensource｜>user<｜hy_middle:opensource｜>1<｜hy_end:opensource｜><｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜><think:opensource></think:opensource>one<｜hy_end:opensource｜><｜hy_start:opensource｜>user<｜hy_middle:opensource｜>2<｜hy_end:opensource｜><｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜><think:opensource></think:opensource>)HY4"},
    {"tool_output_parts",
     R"HY4({"messages": [{"role": "user", "content": "Go"}, {"role": "assistant", "content": "", "tool_calls": [{"id": "a1", "type": "function", "function": {"name": "get_weather", "arguments": {"unit": "c", "city": "São Paulo", "radius": 0.1}}}]}, {"role": "tool", "tool_call_id": "a1", "content": [{"output": "ANSWER"}, {"type": "text", "text": " and "}, {"output": [{"type": "text", "text": "more"}]}]}], "tools": [{"type": "function", "function": {"name": "clock", "parameters": {"type": "object", "properties": {}}}}]})HY4",
     R"HY4(<｜hy_start:opensource｜>system<｜hy_middle:opensource｜># Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{"name": "clock", "parameters": {"type": "object", "properties": {}}}
</tools>

For function call returns, you should first print <tool_calls:opensource>
For each function call, you should return object like:
<tool_call:opensource>{function-name}<arg_key:opensource>{arg-key-1}</arg_key:opensource><arg_value:opensource>{arg-value-1}</arg_value:opensource><arg_key:opensource>{arg-key-2}</arg_key:opensource><arg_value:opensource>{arg-value-2}</arg_value:opensource>...</tool_call:opensource>
At the end of function call returns, you should print </tool_calls:opensource><｜reasoning_mode:opensource｜>reasoning_effort:high<｜hy_end:opensource｜><｜hy_start:opensource｜>user<｜hy_middle:opensource｜>Go<｜hy_end:opensource｜><｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜><think:opensource></think:opensource><tool_calls:opensource><tool_call:opensource>get_weather<arg_key:opensource>unit</arg_key:opensource><arg_value:opensource>c</arg_value:opensource><arg_key:opensource>city</arg_key:opensource><arg_value:opensource>São Paulo</arg_value:opensource><arg_key:opensource>radius</arg_key:opensource><arg_value:opensource>0.1</arg_value:opensource></tool_call:opensource></tool_calls:opensource><｜hy_end:opensource｜><｜hy_start:opensource｜>tool<｜hy_middle:opensource｜><tool_response:opensource>ANSWER and more</tool_response:opensource><｜hy_end:opensource｜><｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜><think:opensource>)HY4"},
    {"tool_results_with_repeated_id",
     R"HY4({"messages": [{"role": "user", "content": "Go"}, {"role": "assistant", "content": "", "tool_calls": [{"id": "a1", "type": "function", "function": {"name": "get_weather", "arguments": {"unit": "c", "city": "São Paulo", "radius": 0.1}}}, {"id": "b2", "type": "function", "function": {"name": "clock", "arguments": {}}}]}, {"role": "tool", "tool_call_id": "a1", "content": "first"}, {"role": "tool", "tool_call_id": "a1", "content": "second"}], "tools": [{"type": "function", "function": {"name": "clock", "parameters": {"type": "object", "properties": {}}}}]})HY4",
     R"HY4(<｜hy_start:opensource｜>system<｜hy_middle:opensource｜># Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{"name": "clock", "parameters": {"type": "object", "properties": {}}}
</tools>

For function call returns, you should first print <tool_calls:opensource>
For each function call, you should return object like:
<tool_call:opensource>{function-name}<arg_key:opensource>{arg-key-1}</arg_key:opensource><arg_value:opensource>{arg-value-1}</arg_value:opensource><arg_key:opensource>{arg-key-2}</arg_key:opensource><arg_value:opensource>{arg-value-2}</arg_value:opensource>...</tool_call:opensource>
At the end of function call returns, you should print </tool_calls:opensource><｜reasoning_mode:opensource｜>reasoning_effort:high<｜hy_end:opensource｜><｜hy_start:opensource｜>user<｜hy_middle:opensource｜>Go<｜hy_end:opensource｜><｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜><think:opensource></think:opensource><tool_calls:opensource><tool_call:opensource>get_weather<arg_key:opensource>unit</arg_key:opensource><arg_value:opensource>c</arg_value:opensource><arg_key:opensource>city</arg_key:opensource><arg_value:opensource>São Paulo</arg_value:opensource><arg_key:opensource>radius</arg_key:opensource><arg_value:opensource>0.1</arg_value:opensource></tool_call:opensource><tool_call:opensource>clock</tool_call:opensource></tool_calls:opensource><｜hy_end:opensource｜><｜hy_start:opensource｜>tool<｜hy_middle:opensource｜><tool_response:opensource>first</tool_response:opensource><tool_response:opensource>second</tool_response:opensource><｜hy_end:opensource｜><｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜><think:opensource>)HY4"},
    {"late_system_parts_and_nested_args",
     R"HY4({"messages": [{"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}, {"role": "assistant", "content": "ok", "tool_calls": [{"id": "c", "type": "function", "function": {"name": "clock", "arguments": {"z": [1, {"y": null, "b": true}], "a": -3, "s": "line\nquote\""}}}]}, {"role": "tool", "tool_call_id": "c", "content": [{"type": "text", "text": "p"}, {"type": "text", "text": "q"}]}, {"role": "system", "content": "Later rule."}, {"role": "user", "content": "end"}], "tools": [{"type": "function", "function": {"name": "clock", "parameters": {"type": "object", "properties": {}}}}]})HY4",
     R"HY4(<｜hy_start:opensource｜>system<｜hy_middle:opensource｜># Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{"name": "clock", "parameters": {"type": "object", "properties": {}}}
</tools>

For function call returns, you should first print <tool_calls:opensource>
For each function call, you should return object like:
<tool_call:opensource>{function-name}<arg_key:opensource>{arg-key-1}</arg_key:opensource><arg_value:opensource>{arg-value-1}</arg_value:opensource><arg_key:opensource>{arg-key-2}</arg_key:opensource><arg_value:opensource>{arg-value-2}</arg_value:opensource>...</tool_call:opensource>
At the end of function call returns, you should print </tool_calls:opensource><｜reasoning_mode:opensource｜>reasoning_effort:high<｜hy_end:opensource｜><｜hy_start:opensource｜>user<｜hy_middle:opensource｜>ab<｜hy_end:opensource｜><｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜><think:opensource></think:opensource>ok<tool_calls:opensource><tool_call:opensource>clock<arg_key:opensource>z</arg_key:opensource><arg_value:opensource>[1, {"y": null, "b": true}]</arg_value:opensource><arg_key:opensource>a</arg_key:opensource><arg_value:opensource>-3</arg_value:opensource><arg_key:opensource>s</arg_key:opensource><arg_value:opensource>line
quote"</arg_value:opensource></tool_call:opensource></tool_calls:opensource><｜hy_end:opensource｜><｜hy_start:opensource｜>tool<｜hy_middle:opensource｜><tool_response:opensource>pq</tool_response:opensource><｜hy_end:opensource｜><｜hy_start:opensource｜>system<｜hy_middle:opensource｜>Later rule.<｜hy_end:opensource｜><｜hy_start:opensource｜>user<｜hy_middle:opensource｜>end<｜hy_end:opensource｜><｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜><think:opensource>)HY4"},
};

}
