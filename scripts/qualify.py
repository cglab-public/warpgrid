#!/usr/bin/env python3
import json, re, statistics, sys, time, urllib.request

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8888"

def post_json(path, payload):
    req = urllib.request.Request(
        BASE + path,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read())

def stream_chat(payload):
    payload = dict(payload, stream=True)
    req = urllib.request.Request(
        BASE + "/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    ttft = None
    content = []
    reasoning = []
    tool_calls = []
    finish_reason = None
    usage = {}
    with urllib.request.urlopen(req, timeout=300) as r:
        for raw in r:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            data = line[6:]
            if data == "[DONE]":
                break
            obj = json.loads(data)
            if "usage" in obj and obj["usage"]:
                usage = obj["usage"]
            choices = obj.get("choices", [])
            if choices:
                if choices[0].get("finish_reason"):
                    finish_reason = choices[0]["finish_reason"]
                delta = choices[0].get("delta", {})
                if (delta.get("content") or delta.get("reasoning") or delta.get("tool_calls")) and ttft is None:
                    ttft = time.perf_counter() - t0
                if delta.get("content"):
                    content.append(delta["content"])
                if delta.get("reasoning"):
                    reasoning.append(delta["reasoning"])
                if delta.get("tool_calls"):
                    tool_calls.extend(delta["tool_calls"])
    t1 = time.perf_counter()
    comp = usage.get("completion_tokens", 0)
    prompt = usage.get("prompt_tokens", 0)
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    dec_time = max(1e-6, (t1 - t0) - (ttft or 0.0))
    tok_s = (max(0, comp - 1) / dec_time) if comp > 1 else 0.0
    return {
        "ttft": ttft or (t1 - t0),
        "total_s": t1 - t0,
        "prompt_tokens": prompt,
        "cached_tokens": cached,
        "completion_tokens": comp,
        "decode_tok_s": tok_s,
        "content": "".join(content),
        "reasoning": "".join(reasoning),
        "tool_calls": tool_calls,
        "finish_reason": finish_reason,
    }

print("=== 1. HEALTH & MODELS ===")
with urllib.request.urlopen(BASE + "/health", timeout=10) as r:
    print("health:", r.read().decode())
with urllib.request.urlopen(BASE + "/v1/models", timeout=10) as r:
    models_raw = r.read().decode()
    print("models:", models_raw)
    models_data = json.loads(models_raw).get("data") or []
    MODEL = models_data[0]["id"] if models_data else "Inkling-2-Mini"
print("Detected model:", MODEL)

print("\n=== 2. CANARY (17 * 19 = 323) ===")
res = post_json("/v1/chat/completions", {
    "model": MODEL,
    "reasoning_effort": "low",
    "temperature": 0.0,
    "max_tokens": 128,
    "messages": [{"role": "user", "content": "What is 17 * 19? Reply with just the number."}],
})
msg = res["choices"][0]["message"]
print("content:", repr(msg.get("content")), "usage:", res.get("usage"))
assert "323" in (msg.get("content") or ""), "Canary failed!"
print("PASS: Canary 323")

print("\n=== 3. TOOL CALL (get_weather) ===")
res = post_json("/v1/chat/completions", {
    "model": MODEL,
    "reasoning_effort": "low",
    "temperature": 0.0,
    "max_tokens": 256,
    "tools": [{
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a city",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }],
    "messages": [{"role": "user", "content": "What is the weather in Tokyo right now? Call get_weather."}],
})
msg = res["choices"][0]["message"]
print("tool_calls:", msg.get("tool_calls"))
assert msg.get("tool_calls") and msg["tool_calls"][0]["function"]["name"] == "get_weather", "Tool call failed!"
print("PASS: Tool call get_weather")

print("\n=== 4. DECODE PANEL (6 samples: 3 code, 3 prose, SSE usage stats) ===")
code_prompts = [
    "Write a Python function to implement quicksort with comments.",
    "Write a C++20 thread-safe ring buffer class with push and pop methods.",
    "Write a Python async HTTP client with exponential backoff retries.",
]
prose_prompts = [
    "Explain in detail how memory bandwidth affects LLM inference speed.",
    "Describe the history and architecture of modern GPU tensor cores.",
    "Explain why speculative decoding speeds up autoregressive generation.",
]
code_speeds, prose_speeds = [], []
for idx, p in enumerate(code_prompts):
    r = stream_chat({
        "model": MODEL, "reasoning_effort": "low", "temperature": 0.0,
        "max_tokens": 200, "messages": [{"role": "user", "content": p}],
    })
    code_speeds.append(r["decode_tok_s"])
    print(f"  code[{idx}]: {r['decode_tok_s']:.2f} tok/s ({r['completion_tokens']} tok, TTFT {r['ttft']*1000:.0f} ms)")
for idx, p in enumerate(prose_prompts):
    r = stream_chat({
        "model": MODEL, "reasoning_effort": "low", "temperature": 0.0,
        "max_tokens": 200, "messages": [{"role": "user", "content": p}],
    })
    prose_speeds.append(r["decode_tok_s"])
    print(f"  prose[{idx}]: {r['decode_tok_s']:.2f} tok/s ({r['completion_tokens']} tok, TTFT {r['ttft']*1000:.0f} ms)")
print(f"MEDIAN code: {statistics.median(code_speeds):.2f} tok/s | MEDIAN prose: {statistics.median(prose_speeds):.2f} tok/s")

print("\n=== 5. LONG-CONTEXT NEEDLE GATE (~16K tokens, 3 exact needles) ===")
filler = "The quick brown fox jumps over the lazy dog while servers process telemetry logs steadily. " * 120
doc = (
    "Document start.\n" + filler +
    "\nCRITICAL CODE ALPHA: 7491-ZETA-82.\n" + filler * 2 +
    "\nCRITICAL CODE BETA: 3820-ORION-55.\n" + filler * 2 +
    "\nCRITICAL CODE GAMMA: 9104-LYRA-19.\n" + filler +
    "\nQuestion: List the three CRITICAL CODE values (ALPHA, BETA, GAMMA) verbatim."
)
r = stream_chat({
    "model": MODEL, "reasoning_effort": "low", "temperature": 0.0,
    "max_tokens": 160, "messages": [{"role": "user", "content": doc}],
})
print(f"  prompt_tokens={r['prompt_tokens']}, TTFT={r['ttft']:.2f} s ({r['prompt_tokens']/r['ttft']:.1f} tok/s), decode={r['decode_tok_s']:.2f} tok/s")
print("  answer:", repr(r["content"][:300]))
found = sum(1 for k in ("7491-ZETA-82", "3820-ORION-55", "9104-LYRA-19") if k in (r["content"] + r["reasoning"]))
print(f"  Needles found: {found}/3")
assert found == 3, f"Only found {found}/3 needles!"
print("PASS: Long-context needle gate (3/3 exact)")

print("\n=== 6. MULTI-BYTE UTF-8 SSE STREAMING GATE ===")
r = stream_chat({
    "model": MODEL, "reasoning_effort": "off", "temperature": 0.0, "max_tokens": 64,
    "messages": [{"role": "user", "content": "Reply with exactly: Hello! 👋 café 中文 🚀"}],
})
print("  utf8:", repr(r["content"]))
assert "\ufffd" not in r["content"], f"Replacement char U+FFFD in streamed UTF-8: {r['content']!r}"
assert "👋" in r["content"] and "café" in r["content"] and "中文" in r["content"] and "🚀" in r["content"], "Missing multi-byte UTF-8 chars!"
print("PASS: Multi-byte UTF-8 SSE streaming (0 U+FFFD)")

print("\n=== 7. STREAMING TOOL CALL + MULTI-TURN TOOL RESPONSE GATE ===")
bash_tool = [{
    "type": "function",
    "function": {
        "name": "bash",
        "description": "Run a shell command",
        "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]},
    },
}]
r = stream_chat({
    "model": MODEL, "reasoning_effort": "low", "temperature": 0.0, "max_tokens": 128,
    "tools": bash_tool,
    "messages": [{"role": "user", "content": "List /tmp using bash."}],
})
print("  stream tool_calls:", r["tool_calls"], "finish:", r["finish_reason"])
assert r["tool_calls"] and r["tool_calls"][0]["function"]["name"] == "bash", "Streaming tool call failed!"
assert r["finish_reason"] == "tool_calls", f"Expected finish_reason=tool_calls, got {r['finish_reason']}"
tc0 = r["tool_calls"][0]
tc0_id = tc0.get("id")
tc0_args_raw = tc0.get("function", {}).get("arguments", "")
tc0_args = json.loads(tc0_args_raw)
assert isinstance(tc0_id, str) and tc0_id, f"Missing streamed tool_call id: {tc0}"
assert isinstance(tc0_args, dict) and isinstance(tc0_args.get("command"), str) and "/tmp" in tc0_args["command"], f"Invalid streamed bash args: {tc0_args}"
mt = post_json("/v1/chat/completions", {
    "model": MODEL, "reasoning_effort": "low", "temperature": 0.0, "max_tokens": 128,
    "tools": bash_tool,
    "messages": [
        {"role": "user", "content": "List /tmp using bash."},
        {"role": "assistant", "content": "", "tool_calls": [{"id": tc0_id, "type": "function", "function": {"name": "bash", "arguments": tc0_args_raw}}]},
        {"role": "tool", "tool_call_id": tc0_id, "content": "alpha.txt\nbeta.txt"},
    ],
})
mt_txt = mt["choices"][0]["message"].get("content", "")
print("  multi-turn reply:", repr(mt_txt[:160]))
assert "alpha.txt" in mt_txt and "beta.txt" in mt_txt, "Multi-turn tool response failed!"
print("PASS: Streaming tool call + multi-turn tool response")

print("\n=== 8. AGENTIC 14K PREFIX-CACHE + SAMPLED PATH RETRIEVAL + ROLLBACK GATE ===")
sys_lines = [
    f"Rule {i}: When handling module_{i} in service_{i%17}, always validate inputs and return structured diagnostics for component_{i*3}."
    for i in range(420)
]
sys_prompt = "You are a coding assistant.\n" + "\n".join(sys_lines)
read_tool = [{
    "type": "function",
    "function": {
        "name": "read",
        "description": "Read file or directory",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
    },
}]
agentic_msgs = [
    {"role": "system", "content": sys_prompt},
    {"role": "user", "content": "<system-reminder>\nToday: 2026-12-04; current working directory: '/Users/daniel/warpgrid'. Do not repeat this information in your reply.\n</system-reminder>\nWazaaaaaaap?"},
    {"role": "assistant", "content": "Hey! 👋 What are we working on today?"},
    {"role": "user", "content": "Call read with the full absolute path of the current working directory to see what's in this repo."},
]
# Cold turn (high effort) + interleaved tiny title call (mimics omp!)
r_cold = stream_chat({
    "model": MODEL, "reasoning_effort": "high", "temperature": 0.3, "seed": 200,
    "max_tokens": 256, "tools": read_tool, "messages": agentic_msgs,
})
print(f"  cold(high): prompt={r_cold['prompt_tokens']} cached={r_cold['cached_tokens']} ttft={r_cold['ttft']*1000:.0f}ms tcs={r_cold['tool_calls']}")
_ = post_json("/v1/chat/completions", {
    "model": MODEL, "reasoning_effort": "off", "temperature": 0.0, "max_tokens": 16,
    "messages": [{"role": "user", "content": "2-word title for: repo check"}],
})
# Warm sampled turns (switched to low effort, testing prefix stability + FP32 rollback fidelity!)
exact_hits = 0
wrong_user = 0
for i in range(5):
    rw = stream_chat({
        "model": MODEL, "reasoning_effort": "low", "temperature": 0.3, "seed": 201 + i,
        "max_tokens": 256, "tools": read_tool, "messages": agentic_msgs,
    })
    parsed_paths = []
    for tc in rw["tool_calls"]:
        try:
            a = json.loads(tc.get("function", {}).get("arguments", "{}"))
            if isinstance(a, dict) and isinstance(a.get("path"), str):
                parsed_paths.append(a["path"])
        except Exception:
            pass
    has_exact = any(
        p.rstrip("/") == "/Users/daniel/warpgrid" or p.startswith("/Users/daniel/warpgrid/")
        for p in parsed_paths
    )
    all_text = " ".join(parsed_paths) + " " + rw["content"] + " " + rw["reasoning"]
    users_seen = re.findall(r"/Users/([^/\s\"'`,;]+)", all_text)
    has_other_user = any(u != "daniel" for u in users_seen)
    if has_exact:
        exact_hits += 1
    if has_other_user:
        wrong_user += 1
    print(f"  warm[{i}](low): cached={rw['cached_tokens']}/{rw['prompt_tokens']} ttft={rw['ttft']*1000:.0f}ms exact={has_exact} paths={parsed_paths}")
    assert rw["cached_tokens"] >= 10000, f"Prefix cache miss on warm turn: {rw['cached_tokens']}/{rw['prompt_tokens']}"
    ttft_limit = max(4.5, r_cold["ttft"] * 0.5) if i == 0 else 3.5
    assert rw["ttft"] < ttft_limit, f"Warm TTFT too slow: {rw['ttft']:.2f}s (limit {ttft_limit:.2f}s)"
assert wrong_user == 0, f"Hallucinated username in {wrong_user}/5 warm runs!"
assert exact_hits >= 4, f"Only {exact_hits}/5 exact /Users/daniel/warpgrid hits!"

# Greedy fidelity & warm determinism at 14K context
greedy_req = {
    "model": MODEL, "reasoning_effort": "off", "temperature": 0.0, "max_tokens": 48,
    "messages": [{"role": "system", "content": sys_prompt + "\nWorking directory: /Users/daniel/warpgrid."},
                 {"role": "user", "content": "Repeat the exact working directory path 3 times."}],
}
g1 = post_json("/v1/chat/completions", greedy_req)["choices"][0]["message"]["content"]
g2 = post_json("/v1/chat/completions", greedy_req)["choices"][0]["message"]["content"]
g3 = post_json("/v1/chat/completions", greedy_req)["choices"][0]["message"]["content"]
assert g1.count("/Users/daniel/warpgrid") == 3, f"Greedy 14K cold missing path: {g1!r}"
assert g2.count("/Users/daniel/warpgrid") == 3 and g2 == g3, f"Greedy 14K warm non-deterministic: {g2!r} vs {g3!r}"
print(f"PASS: Agentic 14K gate ({exact_hits}/5 exact, 0 hallucinated users, warm cache >=10K, greedy warm bit-identical)")
