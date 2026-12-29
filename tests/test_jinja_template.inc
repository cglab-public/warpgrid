#include "../src/jinja_template.hpp"
#include "../src/config_file.hpp"
#include <filesystem>
#include <fstream>

namespace jinja_template_tests {

static std::string read_file_if_exists(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return "";
    return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

static void test_jinja_literals_expressions_and_operators() {
    ink::jinja::Context ctx;
    ctx["a"] = ink::jinja::Value::make_int(7);
    ctx["b"] = ink::jinja::Value::make_int(3);
    ctx["f"] = ink::jinja::Value::make_float(2.5);
    ctx["s"] = ink::jinja::Value::make_string("hello");
    ctx["flag"] = ink::jinja::Value::make_bool(true);
    ctx["empty"] = ink::jinja::Value::make_string("");
    ctx["nil"] = ink::jinja::Value::make_none();

    EXPECT_EQ(ink::jinja::Template("{{ a + b }}|{{ a - b }}|{{ a * b }}|{{ a // b }}|{{ a % b }}|{{ 2 ** 3 }}").render(ctx),
              std::string("10|4|21|2|1|8"));
    EXPECT_EQ(ink::jinja::Template("{{ -a }}|{{ +b }}|{{ (a + 1) / 2 }}").render(ctx),
              std::string("-7|3|4.0"));
    EXPECT_EQ(ink::jinja::Template("{{ f + 1 }}|{{ f * 2 }}").render(ctx),
              std::string("3.5|5.0"));
    EXPECT_EQ(ink::jinja::Template("{{ s ~ ' ' ~ 'world' ~ '!' ~ 42 }}").render(ctx),
              std::string("hello world!42"));
    EXPECT_EQ(ink::jinja::Template("{{ 'a\\nb\\tc\\\"d\\'e\\\\f' }}").render(ctx),
              std::string("a\nb\tc\"d'e\\f"));
    EXPECT_EQ(ink::jinja::Template("{{ a == 7 }}|{{ a != 7 }}|{{ a > b }}|{{ a >= 7 }}|{{ b < a }}|{{ b <= 3 }}").render(ctx),
              std::string("True|False|True|True|True|True"));
    EXPECT_EQ(ink::jinja::Template("{{ 'ell' in s }}|{{ 'xyz' not in s }}|{{ 2 in [1, 2, 3] }}|{{ 'x' in ('x', 'y') }}").render(ctx),
              std::string("True|True|True|True"));
    EXPECT_EQ(ink::jinja::Template("{{ flag and not empty }}|{{ empty or 'fallback' }}|{{ 'yes' if flag else 'no' }}|{{ 'yes' if not flag else 'no' }}").render(ctx),
              std::string("True|fallback|yes|no"));
    EXPECT_EQ(ink::jinja::Template("{{ true }}|{{ True }}|{{ false }}|{{ False }}|{{ none }}|{{ None }}|{{ undef }}").render(ctx),
              std::string("True|True|False|False|None|None|"));
    EXPECT_EQ(ink::jinja::Template("{{ 'a' ~ 'b' | upper }}").render(ctx),
              std::string("aB"));
    EXPECT_EQ(ink::jinja::Template("{{ ([1, 2] + [3, 4]) | length }}").render(ctx),
              std::string("4"));
    EXPECT_EQ(ink::jinja::Template("{{ {'k': 'v'}['k'] }}").render(ctx),
              std::string("v"));
    EXPECT_EQ(ink::jinja::Template("{{ {'outer': {'inner': 1}} | tojson }}").render(ctx),
              std::string("{\"outer\": {\"inner\": 1}}"));
    EXPECT_EQ(ink::jinja::Template("{{ 3 > 2 > 1 }}|{{ 1 < 2 < 3 }}|{{ 3 > 2 > 5 }}|{{ 1 == 1 != 2 }}").render(ctx),
              std::string("True|True|False|True"));
    EXPECT_EQ(ink::jinja::Template("{{ [1, true, 'a'] }}|{{ {'k': 'v'} }}").render(ctx),
              std::string("[1, True, 'a']|{'k': 'v'}"));
}

static void test_jinja_indexing_slicing_and_whitespace() {
    ink::jinja::Context ctx;
    auto items = ink::jinja::Value::make_list({
        ink::jinja::Value::make_string("a"),
        ink::jinja::Value::make_string("b"),
        ink::jinja::Value::make_string("c"),
        ink::jinja::Value::make_string("d"),
    });
    ctx["items"] = items;
    ctx["word"] = ink::jinja::Value::make_string("abcdef");

    EXPECT_EQ(ink::jinja::Template("{{ items[0] }}|{{ items[-1] }}|{{ items[1:] | join(',') }}|{{ items[:-1] | join(',') }}|{{ items[1:3] | join(',') }}|{{ items[::-1] | join(',') }}").render(ctx),
              std::string("a|d|b,c,d|a,b,c|b,c|d,c,b,a"));
    EXPECT_EQ(ink::jinja::Template("{{ word[1:4] }}|{{ word[-2:] }}|{{ word[:2] }}|{{ word[::-1] }}").render(ctx),
              std::string("bcd|ef|ab|fedcba"));
    ctx["uni"] = ink::jinja::Value::make_string("caf\xC3\xA9");
    EXPECT_EQ(ink::jinja::Template("{{ uni | length }}|{{ uni[-1] }}|{{ uni[3:4] }}|{{ uni | reverse }}").render(ctx),
              std::string("4|\xC3\xA9|\xC3\xA9|\xC3\xA9""fac"));
    EXPECT_EQ(ink::jinja::Template("  {{- 'x' -}}  \n{#- ignored comment -#}  y").render(ctx),
              std::string("xy"));
    EXPECT_EQ(ink::jinja::Template("a  \n  {%- if true -%}\n  b\n  {%- endif -%}\n  c").render(ctx),
              std::string("abc"));
}

static void test_jinja_control_flow_loops_namespace_and_macros() {
    ink::jinja::Context ctx;
    ctx["nums"] = ink::jinja::Value::make_list({
        ink::jinja::Value::make_int(1),
        ink::jinja::Value::make_int(2),
        ink::jinja::Value::make_int(3),
        ink::jinja::Value::make_int(4),
    });
    auto obj = ink::jinja::Value::make_dict();
    obj.dict_set("x", ink::jinja::Value::make_int(10));
    obj.dict_set("y", ink::jinja::Value::make_int(20));
    ctx["obj"] = obj;

    const std::string loop_tpl =
        "{%- for n in nums -%}"
        "{{ loop.index }}:{{ loop.index0 }}:{{ loop.revindex }}:{{ loop.revindex0 }}:"
        "{{ 'F' if loop.first else '' }}{{ 'L' if loop.last else '' }}:{{ loop.length }}:"
        "{{ loop.previtem if loop.previtem is defined else '-' }}/"
        "{{ loop.nextitem if loop.nextitem is defined else '-' }};"
        "{%- endfor -%}";
    EXPECT_EQ(ink::jinja::Template(loop_tpl).render(ctx),
              std::string("1:0:4:3:F:4:-/2;2:1:3:2::4:1/3;3:2:2:1::4:2/4;4:3:1:0:L:4:3/-;"));

    const std::string filter_for_tpl =
        "{%- for n in nums if n % 2 == 0 -%}"
        "{{ loop.index0 }}={{ n }}{{ ',' if not loop.last else '' }}"
        "{%- endfor -%}";
    EXPECT_EQ(ink::jinja::Template(filter_for_tpl).render(ctx), std::string("0=2,1=4"));

    const std::string empty_for_tpl =
        "{%- for n in [] -%}x{%- else -%}empty{%- endfor -%}";
    EXPECT_EQ(ink::jinja::Template(empty_for_tpl).render(ctx), std::string("empty"));

    const std::string kv_tpl =
        "{%- for k, v in obj.items() -%}{{ k }}={{ v }};{%- endfor -%}";
    EXPECT_EQ(ink::jinja::Template(kv_tpl).render(ctx), std::string("x=10;y=20;"));

    const std::string ns_tpl =
        "{%- set ns = namespace(total=0, last='') -%}"
        "{%- for k, v in obj | items -%}"
        "{%- set ns.total = ns.total + v -%}"
        "{%- set ns.last = k -%}"
        "{%- endfor -%}"
        "{{ ns.total }}:{{ ns.last }}";
    EXPECT_EQ(ink::jinja::Template(ns_tpl).render(ctx), std::string("30:y"));

    const std::string block_set_tpl =
        "{%- set greeting -%}hello {{ 'world' }}{%- endset -%}{{ greeting | upper }}";
    EXPECT_EQ(ink::jinja::Template(block_set_tpl).render(ctx), std::string("HELLO WORLD"));

    const std::string macro_tpl =
        "{%- macro wrap(tag, body, cls='none') -%}"
        "<{{ tag }} class=\"{{ cls }}\">{{ body }}</{{ tag }}>"
        "{%- endmacro -%}"
        "{{ wrap('p', 'hi') }}|{{ wrap('div', 'ok', cls='box') }}";
    EXPECT_EQ(ink::jinja::Template(macro_tpl).render(ctx),
              std::string("<p class=\"none\">hi</p>|<div class=\"box\">ok</div>"));

    const std::string elif_tpl =
        "{%- for i in range(4) -%}"
        "{%- if i == 0 -%}zero"
        "{%- elif i == 1 -%}one"
        "{%- elif i == 2 -%}two"
        "{%- else -%}other"
        "{%- endif -%},"
        "{%- endfor -%}";
    EXPECT_EQ(ink::jinja::Template(elif_tpl).render(ctx), std::string("zero,one,two,other,"));

    const std::string gen_tpl =
        "pre{%- generation -%}mid{%- endgeneration -%}post";
    EXPECT_EQ(ink::jinja::Template(gen_tpl).render(ctx), std::string("premidpost"));
}

static void test_jinja_tests_filters_and_methods() {
    ink::jinja::Context ctx;
    ctx["s"] = ink::jinja::Value::make_string("  Hello World  ");
    ctx["m"] = ink::jinja::Value::make_dict();
    ctx["m"].dict_set("a", ink::jinja::Value::make_int(1));
    ctx["m"].dict_set("b", ink::jinja::Value::make_string("two"));
    ctx["arr"] = ink::jinja::Value::make_list({
        ink::jinja::Value::make_string("x"),
        ink::jinja::Value::make_string("y"),
        ink::jinja::Value::make_string("z"),
    });
    ctx["n"] = ink::jinja::Value::make_int(4);
    ctx["fl"] = ink::jinja::Value::make_float(3.14);
    ctx["b_true"] = ink::jinja::Value::make_bool(true);
    ctx["b_false"] = ink::jinja::Value::make_bool(false);
    ctx["nil"] = ink::jinja::Value::make_none();

    EXPECT_EQ(ink::jinja::Template(
        "{{ s is defined }}|{{ missing is undefined }}|{{ nil is none }}|{{ s is string }}|"
        "{{ m is mapping }}|{{ arr is iterable }}|{{ arr is sequence }}|{{ s is sequence }}|"
        "{{ b_true is true }}|{{ b_false is false }}|{{ b_true is boolean }}|"
        "{{ n is integer }}|{{ n is number }}|{{ fl is float }}|{{ n is even }}|{{ 3 is odd }}|"
        "{{ 9 is divisibleby(3) }}|{{ m is not string }}|{{ not missing is defined }}").render(ctx),
        std::string("True|True|True|True|True|True|True|True|True|True|True|True|True|True|True|True|True|True|True"));

    EXPECT_EQ(ink::jinja::Template(
        "{{ s | trim }}|{{ s | strip }}|{{ 'AbC' | lower }}|{{ 'AbC' | upper }}|"
        "{{ 'hi there' | capitalize }}|{{ 'hi there' | title }}|{{ arr | length }}|"
        "{{ arr | first }}|{{ arr | last }}|{{ arr | join('-') }}|{{ arr | reverse | join('') }}").render(ctx),
        std::string("Hello World|Hello World|abc|ABC|Hi there|Hi There|3|x|z|x-y-z|zyx"));

    EXPECT_EQ(ink::jinja::Template(
        "{{ missing | default('d1') }}|{{ '' | default('d2', true) }}|{{ '' | default('d3', false) }}|"
        "{{ 'a-b-a' | replace('a', 'X') }}|{{ 123 | string }}|{{ '42' | int }}|{{ '3.5' | float }}|"
        "{{ 1 | bool }}|{{ 'ab' | list | join(',') }}|{{ -5 | abs }}|{{ 3.6 | round }}").render(ctx),
        std::string("d1|d2||X-b-X|123|42|3.5|True|a,b|5|4.0"));

    EXPECT_EQ(ink::jinja::Template(
        "{{ m | tojson | safe }}|{{ m | keys | join(',') }}|{{ m | values | join(',') }}").render(ctx),
        std::string("{\"a\": 1, \"b\": \"two\"}|a,b|1,two"));

    EXPECT_EQ(ink::jinja::Template(
        "{{ s.strip() }}|{{ s.lstrip() }}|{{ s.rstrip() }}|"
        "{{ 'foobar'.startswith('foo') }}|{{ 'foobar'.startswith(('baz', 'foo')) }}|"
        "{{ 'foobar'.endswith('bar') }}|{{ 'foobar'.endswith(('x', 'bar')) }}|"
        "{{ 'a,b,c'.split(',') | join('|') }}|{{ 'a  b\tc'.split() | join('|') }}|"
        "{{ 'a/b/c'.rsplit('/', 1)[1] }}|{{ 'hello'.replace('l', 'L', 1) }}|"
        "{{ m.get('a') }}|{{ m.get('missing', 'fb') }}|{{ m.keys() | join(',') }}|{{ m.values() | join(',') }}").render(ctx),
        std::string("Hello World|Hello World  |  Hello World|True|True|True|True|a|b|c|a|b|c|c|heLlo|1|fb|a,b|1,two"));

    auto objs = ink::jinja::Value::make_list({
        [&]() { auto d = ink::jinja::Value::make_dict(); d.dict_set("pos", ink::jinja::Value::make_int(2)); d.dict_set("name", ink::jinja::Value::make_string("b")); return d; }(),
        [&]() { auto d = ink::jinja::Value::make_dict(); d.dict_set("pos", ink::jinja::Value::make_int(0)); d.dict_set("name", ink::jinja::Value::make_string("a")); return d; }(),
        [&]() { auto d = ink::jinja::Value::make_dict(); d.dict_set("pos", ink::jinja::Value::make_int(1)); d.dict_set("name", ink::jinja::Value::make_string("c")); return d; }(),
    });
    ctx["objs"] = objs;
    EXPECT_EQ(ink::jinja::Template("{{ objs | sort(attribute='pos') | map(attribute='name') | join(',') }}").render(ctx),
              std::string("a,c,b"));
}

static void test_jinja_safety_limits_and_errors() {
    ink::jinja::Context ctx;

    bool threw = false;
    try {
        std::string deep;
        for (int i = 0; i < 100; ++i) deep += "{% if true %}";
        deep += "ok";
        for (int i = 0; i < 100; ++i) deep += "{% endif %}";
        ink::jinja::Template t(deep);
        (void)t.render(ctx);
    } catch (const ink::jinja::JinjaError&) {
        threw = true;
    }
    EXPECT_TRUE(threw);

    threw = false;
    try {
        std::string deep_expr = "{{ ";
        for (int i = 0; i < 100; ++i) deep_expr += "(";
        deep_expr += "1";
        for (int i = 0; i < 100; ++i) deep_expr += ")";
        deep_expr += " }}";
        ink::jinja::Template t(deep_expr);
        (void)t.render(ctx);
    } catch (const ink::jinja::JinjaError&) {
        threw = true;
    }
    EXPECT_TRUE(threw);

    threw = false;
    try {
        ink::jinja::Template t("{% macro rec(n) %}{{ rec(n + 1) }}{% endmacro %}{{ rec(0) }}");
        (void)t.render(ctx);
    } catch (const ink::jinja::JinjaError&) {
        threw = true;
    }
    EXPECT_TRUE(threw);

    threw = false;
    try {
        ink::jinja::Limits lim;
        lim.max_loop_steps = 50;
        ink::jinja::Template t("{% for i in range(100) %}x{% endfor %}");
        (void)t.render(ctx, lim);
    } catch (const ink::jinja::JinjaError&) {
        threw = true;
    }
    EXPECT_TRUE(threw);

    threw = false;
    try {
        ink::jinja::Limits lim;
        lim.max_output_bytes = 64;
        ink::jinja::Template t("{% for i in range(20) %}0123456789{% endfor %}");
        (void)t.render(ctx, lim);
    } catch (const ink::jinja::JinjaError&) {
        threw = true;
    }
    EXPECT_TRUE(threw);

    const std::vector<std::string> bad_templates = {
        "{{ 1 + }}",
        "{% if true %}unclosed",
        "{% for x in [1,2] %}unclosed",
        "{% endif %}",
        "{{ 'unterminated }}",
        "{{ 1 / 0 }}",
        "{{ 1 // 0 }}",
        "{{ 1 % 0 }}",
        "{{ raise_exception('boom') }}",
        "{% unknown_tag %}",
    };
    for (const auto& bad : bad_templates) {
        bool caught = false;
        try {
            ink::jinja::Template t(bad);
            (void)t.render(ctx);
        } catch (const ink::jinja::JinjaError&) {
            caught = true;
        }
        EXPECT_TRUE(caught);
    }
}

static void test_jinja_golden_chatml_and_llama3() {
    const std::string chatml_src =
        "{%- for message in messages %}\n"
        "{{- '<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>\\n' }}\n"
        "{%- endfor %}\n"
        "{%- if add_generation_prompt %}\n"
        "{{- '<|im_start|>assistant\\n' }}\n"
        "{%- endif %}";
    const json::Value chatml_req = json::parse(R"({
        "messages": [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello!"},
            {"role": "user", "content": "2+2?"}
        ]
    })");
    ink::Tokenizer tok;
    std::string err;
    EXPECT_TRUE(tok.set_jinja_template(chatml_src, "", "<|im_end|>", &err));
    EXPECT_TRUE(tok.chat_template == ink::ChatTemplate::Jinja);
    EXPECT_EQ(tok.format_chat(chatml_req, true),
              std::string("<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\nHello!<|im_end|>\n<|im_start|>user\n2+2?<|im_end|>\n<|im_start|>assistant\n"));

    const std::string llama3_src =
        "{{- bos_token }}\n"
        "{%- for message in messages %}\n"
        "{{- '<|start_header_id|>' + message['role'] + '<|end_header_id|>\\n\\n' + message['content'] | trim + '<|eot_id|>' }}\n"
        "{%- endfor %}\n"
        "{%- if add_generation_prompt %}\n"
        "{{- '<|start_header_id|>assistant<|end_header_id|>\\n\\n' }}\n"
        "{%- endif %}";
    const json::Value llama3_req = json::parse(R"({
        "messages": [
            {"role": "system", "content": "  You are Llama.  "},
            {"role": "user", "content": "  Hello world  "}
        ]
    })");
    EXPECT_TRUE(tok.set_jinja_template(llama3_src, "<|begin_of_text|>", "<|eot_id|>", &err));
    EXPECT_EQ(tok.format_chat(llama3_req, true),
              std::string("<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nYou are Llama.<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nHello world<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"));
}

static void test_jinja_golden_dory2_multiturn_tools() {
    const std::string dory2_tpl = R"JINJA({% macro render_extra_keys(json_dict, handled_keys) %}
    {%- if json_dict is mapping %}
        {%- for json_key in json_dict if json_key not in handled_keys %}
            {%- if json_dict[json_key] is mapping or (json_dict[json_key] is sequence and json_dict[json_key] is not string) %}
                {{- '\n<' ~ json_key ~ '>' ~ (json_dict[json_key] | tojson | safe) ~ '</' ~ json_key ~ '>' }}
            {%- else %}
                {{-'\n<' ~ json_key ~ '>' ~ (json_dict[json_key] | string) ~ '</' ~ json_key ~ '>' }}
            {%- endif %}
        {%- endfor %}
    {%- endif %}
{% endmacro %}
{%- set enable_thinking = enable_thinking if enable_thinking is defined else True %}
{%- set medium_effort = medium_effort if medium_effort is defined else False %}
{%- set truncate_history_thinking = truncate_history_thinking if truncate_history_thinking is defined else True %}
{%- set ns = namespace(last_user_idx = -1) %}
{%- set loop_messages = messages %}
{%- for m in loop_messages %}
  {%- if m["role"] == "user" %}
    {%- set ns.last_user_idx = loop.index0 %}
  {%- endif %}
{%- endfor %}
{%- if messages[0]["role"] == "system" %}
    {%- set system_message = messages[0]["content"] %}
    {%- set loop_messages = messages[1:] %}
{%- else %}
    {%- set system_message = "" %}
    {%- set loop_messages = messages %}
{%- endif %}
{%- if not tools is defined %}
    {%- set tools = [] %}
{%- endif %}
{%- set ns = namespace(last_user_idx = -1) %}
{%- for m in loop_messages %}
  {%- if m["role"] == "user" %}
    {%- set ns.last_user_idx = loop.index0 %}
  {%- endif %}
{%- endfor %}
{%- if system_message is defined %}
    {{- "<|im_start|>system\n" + system_message }}
{%- else %}
    {%- if tools is iterable and tools | length > 0 %}
        {{- "<|im_start|>system\n" }}
    {%- endif %}
{%- endif %}
{%- if tools is iterable and tools | length > 0 %}
    {%- if system_message is defined and system_message | length > 0 %}
        {{- "\n\n" }}
    {%- endif %}
    {{- "# Tools\n\nYou have access to the following functions:\n\n" }}
    {{- "<tools>" }}
    {%- for tool in tools %}
        {%- if tool.function is defined %}
            {%- set tool = tool.function %}
        {%- endif %}
        {{- "\n<function>\n<name>" ~ tool.name ~ "</name>" }}
        {%- if tool.description is defined %}
            {{- '\n<description>' ~ (tool.description | trim) ~ '</description>' }}
        {%- endif %}
        {{- '\n<parameters>' }}
        {%- if tool.parameters is defined and tool.parameters is mapping and tool.parameters.properties is defined and tool.parameters.properties is mapping %}
            {%- for param_name, param_fields in tool.parameters.properties|items %}
                {{- '\n<parameter>' }}
                {{- '\n<name>' ~ param_name ~ '</name>' }}
                {%- if param_fields.type is defined %}
                    {{- '\n<type>' ~ (param_fields.type | string) ~ '</type>' }}
                {%- endif %}
                {%- if param_fields.description is defined %}
                    {{- '\n<description>' ~ (param_fields.description | trim) ~ '</description>' }}
                {%- endif %}
                {%- if param_fields.enum is defined %}
                    {{- '\n<enum>' ~ (param_fields.enum | tojson | safe) ~ '</enum>' }}
                {%- endif %}
                {%- set handled_keys = ['name', 'type', 'description', 'enum'] %}
                {{- render_extra_keys(param_fields, handled_keys) }}
                {{- '\n</parameter>' }}
            {%- endfor %}
        {%- endif %}
        {% set handled_keys = ['type', 'properties', 'required'] %}
        {{- render_extra_keys(tool.parameters, handled_keys) }}
        {%- if tool.parameters is defined and tool.parameters.required is defined %}
            {{- '\n<required>' ~ (tool.parameters.required | tojson | safe) ~ '</required>' }}
        {%- endif %}
        {{- '\n</parameters>' }}
        {%- set handled_keys = ['type', 'name', 'description', 'parameters'] %}
        {{- render_extra_keys(tool, handled_keys) }}
        {{- '\n</function>' }}
    {%- endfor %}
    {{- "\n</tools>" }}
    {{- '\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>' }}
{%- endif %}
{%- if system_message is defined %}
    {{- '<|im_end|>\n' }}
{%- else %}
    {%- if tools is iterable and tools | length > 0 %}
        {{- '<|im_end|>\n' }}
    {%- endif %}
{%- endif %}
{%- for message in loop_messages %}
    {%- if message.role == "assistant" %}
        {%- if message.reasoning_content is defined and message.reasoning_content is string and message.reasoning_content | trim | length > 0 %}
            {%- set content = "<think>\n" ~ message.reasoning_content ~ "</think>" ~ (message.content | default('', true)) %}
        {%- else %}
            {%- set content = message.content | default('', true) %}
            {%- if content is string -%}
                {%- if '<think>' not in content and '</think>' not in content -%}
                    {%- set content = "<think></think>" ~ content -%}
                {%- endif -%}
            {%- else -%}
                {%- set content = content -%}
            {%- endif -%}
        {%- endif %}
        {%- if message.tool_calls is defined and message.tool_calls is iterable and message.tool_calls | length > 0 %}
            {{- '<|im_start|>assistant\n' }}
                {%- set include_content = not (truncate_history_thinking and loop.index0 < ns.last_user_idx) %}
                {%- if content is string and content | trim | length > 0 %}
                    {%- if include_content %}
                        {{- (content | trim) ~ '\n' -}}
                    {%- else %}
                        {%- set c = (content | string) %}
                        {%- if '</think>' in c %}
                            {%- set c = c.split('</think>')[-1] %}
                        {%- elif '<think>' in c %}
                            {%- set c = c.split('<think>')[0] %}
                        {%- endif %}
                        {%- set c = "<think></think>" ~ c %}
                        {%- if c | length > 0 %}
                            {{- c ~ '\n' -}}
                        {%- endif %}
                    {%- endif %}
                {%- else %}
                    {{- "<think></think>" -}}
                {%- endif %}
                {%- for tool_call in message.tool_calls %}
                    {%- if tool_call.function is defined %}
                        {%- set tool_call = tool_call.function %}
                    {%- endif %}
                    {{- '<tool_call>\n<function=' ~ tool_call.name ~ '>\n' -}}
                        {%- if tool_call.arguments is defined %}
                            {%- for args_name, args_value in tool_call.arguments|items %}
                                {{- '<parameter=' ~ args_name ~ '>\n' -}}
                                    {%- set args_value = args_value | tojson | safe if args_value is mapping or (args_value is sequence and args_value is not string) else args_value | string %}
                                {{- args_value ~ '\n</parameter>\n' -}}
                            {%- endfor %}
                        {%- endif %}
                    {{- '</function>\n</tool_call>\n' -}}
                {%- endfor %}
                {{- '<|im_end|>\n' }}
        {%- else %}
            {%- if not (truncate_history_thinking and loop.index0 < ns.last_user_idx) %}
                {{- '<|im_start|>assistant\n' ~ (content | default('', true) | string | trim) ~ '<|im_end|>\n' }}
            {%- else %}
                {%- set c = (content | default('', true) | string) %}
                {%- if '<think>' in c and '</think>' in c %}
                    {%- set c = "<think></think>" ~ c.split('</think>')[-1] %}
                {%- endif %}
                {%- set c = c | trim %}
                {%- if c | length > 0 %}
                    {{- '<|im_start|>assistant\n' ~ c ~ '<|im_end|>\n' }}
                {%- else %}
                    {{- '<|im_start|>assistant\n<|im_end|>\n' }}
                {%- endif %}
            {%- endif %}
        {%- endif %}
    {%- elif message.role == "user" or message.role == "system" %}
        {{- '<|im_start|>' + message.role + '\n' }}
        {%- set content = message.content | string %}
        {%- if message.role == "user" and loop.index0 == ns.last_user_idx and medium_effort %}
            {{- content + '\n\n{reasoning effort: efficient}' }}
        {%- else %}
            {{- content }}
        {%- endif %}
        {{- '<|im_end|>\n' }}
    {%- elif message.role == "tool" %}
        {%- if loop.previtem and loop.previtem.role != "tool" %}
            {{- '<|im_start|>user\n' }}
        {%- endif %}
        {{- '<tool_response>\n' }}
        {{- message.content }}
        {{- '\n</tool_response>\n' }}
        {%- if not loop.last and loop.nextitem.role != "tool" %}
            {{- '<|im_end|>\n' }}
        {%- elif loop.last %}
            {{- '<|im_end|>\n' }}
        {%- endif %}
    {%- else %}
        {{- '<|im_start|>' + message.role + '\n' + message.content + '<|im_end|>\n' }}
    {%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}
    {%- if enable_thinking %}
        {{- '<|im_start|>assistant\n<think>\n' }}
    {%- else %}
        {{- '<|im_start|>assistant\n<think></think>' }}
    {%- endif %}
{%- endif %})JINJA";

    const std::string disk_tpl = read_file_if_exists("/Users/daniel/models/NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4/chat_template.jinja");
    const std::string& active_tpl = disk_tpl.empty() ? dory2_tpl : disk_tpl;

    const json::Value req = json::parse(R"({
        "messages": [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Check NYC and SF weather"},
            {
                "role": "assistant",
                "reasoning_content": "I should call get_weather twice.",
                "content": "Checking both cities.",
                "tool_calls": [
                    {"function": {"name": "get_weather", "arguments": {"city": "NYC", "unit": "celsius"}}},
                    {"function": {"name": "get_weather", "arguments": {"city": "SF", "tags": ["a", "b"], "count": 2}}}
                ]
            },
            {"role": "tool", "content": "NYC: 20C"},
            {"role": "tool", "content": "SF: 15C"},
            {"role": "assistant", "reasoning_content": "Got both.", "content": "NYC is 20C and SF is 15C."},
            {"role": "user", "content": "Which is warmer?"}
        ],
        "tools": [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather for a city.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string", "description": "City name"},
                        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}
                    },
                    "required": ["city"]
                }
            }
        }]
    })");

    const std::string expected =
        "<|im_start|>system\nYou are a helpful assistant.\n\n# Tools\n\nYou have access to the following functions:\n\n<tools>\n"
        "<function>\n<name>get_weather</name>\n<description>Get weather for a city.</description>\n<parameters>\n"
        "<parameter>\n<name>city</name>\n<type>string</type>\n<description>City name</description>\n</parameter>\n"
        "<parameter>\n<name>unit</name>\n<type>string</type>\n<enum>[\"celsius\", \"fahrenheit\"]</enum>\n</parameter>\n"
        "<required>[\"city\"]</required>\n</parameters>\n</function>\n</tools>\n\n"
        "If you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
        "<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n"
        "<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n"
        "</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n"
        "- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n"
        "- Required parameters MUST be specified\n"
        "- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n"
        "- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n"
        "</IMPORTANT><|im_end|>\n"
        "<|im_start|>user\nCheck NYC and SF weather<|im_end|>\n"
        "<|im_start|>assistant\n<think></think>Checking both cities.\n"
        "<tool_call>\n<function=get_weather>\n<parameter=city>\nNYC\n</parameter>\n<parameter=unit>\ncelsius\n</parameter>\n</function>\n</tool_call>\n"
        "<tool_call>\n<function=get_weather>\n<parameter=city>\nSF\n</parameter>\n<parameter=tags>\n[\"a\", \"b\"]\n</parameter>\n<parameter=count>\n2\n</parameter>\n</function>\n</tool_call>\n"
        "<|im_end|>\n"
        "<|im_start|>user\n<tool_response>\nNYC: 20C\n</tool_response>\n<tool_response>\nSF: 15C\n</tool_response>\n<|im_end|>\n"
        "<|im_start|>assistant\n<think></think>NYC is 20C and SF is 15C.<|im_end|>\n"
        "<|im_start|>user\nWhich is warmer?<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n";

    ink::Tokenizer tok;
    std::string err;
    EXPECT_TRUE(tok.set_jinja_template(active_tpl, "", "<|im_end|>", &err));
    EXPECT_EQ(tok.format_chat(req, true), expected);

    const std::string qwen4_disk = read_file_if_exists("/Users/daniel/models/Qwen4-35B-A3B-FITQ2-3bpw/chat_template.jinja");
    if (!qwen4_disk.empty()) {
        const json::Value qwen_req = json::parse(R"({
            "messages": [
                {"role": "user", "content": "What is the weather in NYC?"},
                {
                    "role": "assistant",
                    "reasoning_content": "Calling weather tool.",
                    "content": "",
                    "tool_calls": [{"id": "c1", "function": {"name": "get_weather", "arguments": {"city": "NYC"}}}]
                },
                {"role": "tool", "tool_call_id": "c1", "content": "20C"}
            ],
            "tools": [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}],
            "chat_template_kwargs": {"reasoning_effort": "low"}
        })");
        const std::string qwen_expected =
            "<|im_start|>system\nReasoning effort is set to low.\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
            "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n"
            "{\"type\": \"function\", \"function\": {\"name\": \"get_weather\", \"parameters\": {\"type\": \"object\", \"properties\": {\"city\": {\"type\": \"string\"}}}}}\n"
            "</tools>\n\nIf you choose to call a function, use exactly this format:\n"
            "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call><|im_end|>\n"
            "<|im_start|>user\nWhat is the weather in NYC?<|im_end|>\n"
            "<|im_start|>assistant\n<think>Calling weather tool.</think><tool_call>\n<function=get_weather>\n<parameter=city>\nNYC\n</parameter>\n</function>\n</tool_call><|im_end|>\n"
            "<|im_start|>tool\n20C\n<|im_end|>\n"
            "<|im_start|>assistant\n<think>";
        EXPECT_TRUE(tok.set_jinja_template(qwen4_disk, "", "<|im_end|>", &err));
        EXPECT_EQ(tok.format_chat(qwen_req, true), qwen_expected);
    }
}

static void test_jinja_tokenizer_autodiscovery_and_config_flag() {
    namespace fs = std::filesystem;
    const fs::path base = fs::temp_directory_path() / "wg_jinja_autodiscover_test";
    std::error_code ec;
    fs::remove_all(base, ec);
    fs::create_directories(base / "dir_jinja", ec);
    fs::create_directories(base / "dir_cfg", ec);
    fs::create_directories(base / "dir_bad", ec);

    {
        std::ofstream f(base / "dir_jinja" / "chat_template.jinja");
        f << "{{ bos_token }}{% for m in messages %}[{{ m.role }}]{{ m.content }}{% endfor %}{% if add_generation_prompt %}[assistant]{% endif %}";
    }
    {
        std::ofstream f(base / "dir_jinja" / "tokenizer_config.json");
        f << R"({"bos_token": {"content": "<BOS>"}, "eos_token": "<EOS>"})";
    }
    {
        std::ofstream f(base / "dir_cfg" / "tokenizer_config.json");
        f << R"({"chat_template": "{% for m in messages %}{{ m.role }}:{{ m.content }};{% endfor %}", "bos_token": "<s>", "eos_token": "</s>"})";
    }
    {
        std::ofstream f(base / "dir_bad" / "chat_template.jinja");
        f << "{% if true %}broken";
    }

    const json::Value req = json::parse(R"({"messages": [{"role": "user", "content": "hi"}]})");

    ink::Tokenizer tok1;
    std::string err;
    EXPECT_TRUE(tok1.auto_discover_jinja_template((base / "dir_jinja").string(), &err));
    EXPECT_TRUE(tok1.chat_template == ink::ChatTemplate::Jinja);
    EXPECT_EQ(tok1.format_chat(req, true), std::string("<BOS>[user]hi[assistant]"));
    auto segs = tok1.render_segments_for_template(req);
    EXPECT_EQ(segs.size(), size_t(1));
    EXPECT_EQ(segs[0].text, std::string("<BOS>[user]hi[assistant]"));

    ink::Tokenizer tok2;
    EXPECT_TRUE(tok2.auto_discover_jinja_template((base / "dir_cfg").string(), &err));
    EXPECT_EQ(tok2.format_chat(req, true), std::string("user:hi;"));

    ink::Tokenizer tok3;
    tok3.set_chat_template(ink::ChatTemplate::ChatML);
    EXPECT_TRUE(!tok3.auto_discover_jinja_template((base / "dir_bad").string(), &err));
    EXPECT_TRUE(!err.empty());
    EXPECT_TRUE(tok3.chat_template == ink::ChatTemplate::ChatML);

    ink::Tokenizer tok4;
    EXPECT_TRUE(tok4.load_jinja_template_file((base / "dir_jinja" / "chat_template.jinja").string(), "<B>", "<E>", &err));
    EXPECT_EQ(tok4.format_chat(req, true), std::string("<B>[user]hi[assistant]"));
    EXPECT_TRUE(!tok4.load_jinja_template_file((base / "nonexistent.jinja").string(), "", "", &err));

    ink::Tokenizer tok_policy;
    tok_policy.set_chat_template(ink::ChatTemplate::Qwen4);
    EXPECT_TRUE(tok_policy.template_spec().tool_call_format == ink::ToolCallFormat::Qwen4Xml);
    EXPECT_TRUE(tok_policy.set_jinja_template("{% for m in messages %}{% for tc in m.tool_calls %}{% for k, v in tc.function.arguments | items %}{{ k }}={{ v }};{% endfor %}{% endfor %}{% endfor %}", "", "", &err));
    EXPECT_TRUE(tok_policy.chat_template == ink::ChatTemplate::Jinja);
    EXPECT_TRUE(tok_policy.template_spec().tool_call_format == ink::ToolCallFormat::Qwen4Xml);
    const json::Value ws_args_req = json::parse(R"({
        "messages": [{
            "role": "assistant",
            "tool_calls": [{"function": {"name": "f", "arguments": "  \n {\"city\": \"NYC\"}"}}]
        }]
    })");
    EXPECT_EQ(tok_policy.format_chat(ws_args_req, false), std::string("city=NYC;"));

    ink::Tokenizer tok_ergo;
    tok_ergo.set_chat_template(ink::ChatTemplate::Ergo);
    EXPECT_TRUE(tok_ergo.is_spm_bpe());
    EXPECT_TRUE(tok_ergo.set_jinja_template("{{ bos_token }}{{ eos_token }}", "", "", &err));
    EXPECT_TRUE(tok_ergo.is_spm_bpe());

    ink::ParsedConfigFile cfg;
    std::string cfg_err;
    EXPECT_TRUE(ink::parse_config_content("chat-template-file = /tmp/custom.jinja\n", "cfg.toml", cfg, cfg_err));
    EXPECT_EQ(cfg.entries.size(), size_t(1));
    EXPECT_EQ(cfg.entries[0].key, std::string("chat-template-file"));
    EXPECT_EQ(cfg.entries[0].value, std::string("/tmp/custom.jinja"));

    fs::remove_all(base, ec);
}

}
