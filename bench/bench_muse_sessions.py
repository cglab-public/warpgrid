#!/usr/bin/env python3
"""Staggered multi-session agentic throughput benchmark for WarpGrid Muse-Glimmer-1.5.

Models multi-turn coding-agent sessions with:
- A shared ~20K-token system/repository prefix (reused via RadixPrefixCache)
- Per-session staggered starts (e.g., every 4s)
- Multi-turn loops (~550 new tool-output tokens/turn -> ~150 output tokens/turn)
- Realistic tool-execution pauses sampled from an empirical pause distribution
"""

from __future__ import annotations

import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
import random
import statistics
import time
import urllib.request
from typing import Sequence

TOOL_PAUSE_SAMPLES: tuple[float, ...] = (
    0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.1, 1.2,
    1.4, 1.7, 2.1, 2.6, 3.3, 4.2, 4.9, 5.8, 7.2, 8.5,
)


def normalize_base_url(base_url: str) -> str:
    """Normalize a server base URL so it always ends with '/v1' without a trailing slash."""
    cleaned = base_url.strip().rstrip("/")
    if cleaned.endswith("/v1"):
        return cleaned
    return f"{cleaned}/v1"


def build_shared_prefix(target_tokens: int, level_tag: str = "") -> str:
    """Build a deterministic synthetic repository context approximating target_tokens."""
    block = (
        "export interface WorkflowStep { id: string; name: string; exitCriteria: string; "
        "verifyCommand?: string; maxRetries: number; }\n"
        "// Scheduler enforces authorization, branch sync, and review transcripts.\n"
    )
    repeats = max(1, (target_tokens * 4) // len(block))
    header = f"System repository context [{level_tag}]:\n" if level_tag else "System repository context:\n"
    return header + (block * repeats)


def build_tool_output(session_id: int, turn: int, target_tokens: int) -> str:
    """Build a deterministic synthetic tool-output payload for a given session and turn."""
    header = f"[session={session_id} turn={turn}] Tool output (grep/read_file/test):\n"
    line = (
        f"src/service_{session_id}_{turn}.ts:{turn * 10}: "
        f"assert.strictEqual(state.slot_{session_id}_step_{turn}, 'VERIFIED'); "
        f"// diff hunk {session_id}.{turn}\n"
    )
    repeats = max(1, (target_tokens * 4) // len(line))
    return header + (line * repeats)


def post_chat_sync(
    base_url: str,
    model: str,
    messages: list[dict],
    max_tokens: int,
    temp: float,
    timeout: float = 300.0,
    *,
    checked: bool = False,
) -> dict:
    """Send one streaming chat completion request and return latency and usage statistics."""
    api_base = normalize_base_url(base_url)
    body = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temp,
        "top_p": 0.95,
        "top_k": 64,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if checked:
        # Keep the system prefix stable across output budgets.
        body["reasoning_effort"] = "none"
    payload = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        f"{api_base}/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json", "Authorization": "Bearer warpgrid"},
    )
    t0 = time.monotonic()
    ttft = None
    content_parts: list[str] = []
    usage: dict = {}
    visible_ttft = finish = previous = max_gap = None
    looped = False
    saw_done = False
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="strict" if checked else "ignore").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].lstrip(" ")
            if data == "[DONE]":
                saw_done = True
                break
            chunk = json.loads(data)
            if chunk.get("error"):
                raise RuntimeError(f"SSE error response: {chunk['error']}")
            if checked and chunk.get("usage") is not None:
                if not isinstance(chunk["usage"], dict) or not chunk["usage"]:
                    raise RuntimeError("Malformed SSE usage")
                if usage and chunk["usage"] != usage:
                    raise RuntimeError("Conflicting SSE usage")
            if chunk.get("usage"):
                usage = chunk["usage"]
            looped |= bool(chunk.get("warpgrid_loop"))
            choices = chunk.get("choices") or []
            if choices:
                if checked and (len(choices) != 1 or finish is not None):
                    raise RuntimeError("Unexpected SSE choice or content after finish")
                delta = choices[0].get("delta") or {}
                tok_txt = (
                    (delta.get("content") or "")
                    + (delta.get("reasoning_content") or "")
                    + (delta.get("reasoning") or "")
                )
                choice = choices[0]
                looped |= bool(choice.get("warpgrid_loop") or delta.get("warpgrid_loop"))
                finish = choice.get("finish_reason") or finish
                if tok_txt:
                    now = time.monotonic()
                    if ttft is None:
                        ttft = now - t0
                    if previous is not None:
                        max_gap = max(max_gap or 0.0, now - previous)
                    previous = now
                    if (delta.get("content") or "").strip() and visible_ttft is None:
                        visible_ttft = now - t0
                if delta.get("content"):
                    content_parts.append(delta["content"])
    if not saw_done:
        raise RuntimeError("Incomplete SSE stream: missing [DONE] terminator")
    if not usage or "completion_tokens" not in usage:
        raise RuntimeError("Incomplete SSE stream: missing usage payload")
    end = time.monotonic()
    wall = end - t0
    if checked:
        prompt = usage.get("prompt_tokens")
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
        generated = usage["completion_tokens"]
        total = usage.get("total_tokens")
        if (not all(type(n) is int for n in (prompt, cached, generated, total))
                or total != prompt + generated
                or not 0 <= cached <= prompt or prompt == 0 or not 0 < generated <= max_tokens):
            raise RuntimeError("Invalid or incomplete token accounting")
    elif ttft is None:
        ttft = wall
    return {
        **({"start": t0, "end": end} if checked else {}),
        "wall": wall,
        "ttft": ttft,
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0),
        "completion_tokens": usage.get("completion_tokens", 0),
        "text": "".join(content_parts),
        "visible_ttft": visible_ttft,
        "max_gap": max_gap,
        "finish": finish,
        "looped": looped,
    }


async def run_session(
    session_id: int,
    base_url: str,
    model: str,
    shared_prefix: str,
    turns: int,
    stagger_s: float,
    tool_tokens: int,
    max_tokens: int,
    temp: float,
    seed: int,
    pause_samples: Sequence[float] = TOOL_PAUSE_SAMPLES,
    executor: ThreadPoolExecutor | None = None,
) -> dict:
    """Run one staggered multi-turn agentic session against the target server."""
    rng = random.Random(seed + session_id * 1009)
    await asyncio.sleep(session_id * stagger_s)
    loop = asyncio.get_running_loop()
    t_sess_start = time.monotonic()
    messages = [
        {"role": "system", "content": shared_prefix},
        {
            "role": "user",
            "content": (
                f"Session {session_id}: audit workflow state transitions and "
                "propose minimal fixes step by step."
            ),
        },
    ]
    turn_stats: list[dict] = []
    for turn in range(turns):
        res = await loop.run_in_executor(
            executor, post_chat_sync, base_url, model, messages, max_tokens, temp
        )
        turn_stats.append(res)
        messages.append({
            "role": "assistant",
            "content": res["text"] or f"Checked step {turn}, running next tool.",
        })
        if turn + 1 < turns:
            pause = rng.choice(pause_samples)
            await asyncio.sleep(pause)
            messages.append({
                "role": "user",
                "content": build_tool_output(session_id, turn, tool_tokens),
            })
    sess_wall = time.monotonic() - t_sess_start
    return {"session_id": session_id, "wall": sess_wall, "turns": turn_stats}


async def run_level(
    args: argparse.Namespace,
    shared_prefix: str,
    concurrency: int,
    pause_samples: Sequence[float] = TOOL_PAUSE_SAMPLES,
) -> dict:
    """Run one concurrency level, print a summary row, and return aggregated metrics."""
    t0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as executor:
        tasks = [
            run_session(
                sid,
                args.base_url,
                args.model,
                shared_prefix,
                args.turns,
                args.stagger,
                args.tool_tokens,
                args.max_tokens,
                args.temp,
                args.seed,
                pause_samples=pause_samples,
                executor=executor,
            )
            for sid in range(concurrency)
        ]
        results = await asyncio.gather(*tasks)
    total_wall = time.monotonic() - t0

    all_turns = [t for r in results for t in r["turns"]]
    warm_turns = [t for r in results for t in r["turns"][1:]] or all_turns
    total_gen = sum(t["completion_tokens"] for t in all_turns)
    total_in = sum(t["prompt_tokens"] for t in all_turns)
    total_cached = sum(t["cached_tokens"] for t in all_turns)
    decode_tps_per_turn = [
        t["completion_tokens"] / max(t["wall"] - t["ttft"], 0.05)
        for t in warm_turns if t["completion_tokens"] > 10
    ]
    ttfts = sorted(t["ttft"] for t in warm_turns)
    turn_walls = sorted(t["wall"] for t in warm_turns)
    p50_ttft = ttfts[len(ttfts) // 2]
    p95_ttft = ttfts[min(len(ttfts) - 1, int(len(ttfts) * 0.95))]
    p50_turn = turn_walls[len(turn_walls) // 2]
    p95_turn = turn_walls[min(len(turn_walls) - 1, int(len(turn_walls) * 0.95))]
    med_user_tps = statistics.median(decode_tps_per_turn) if decode_tps_per_turn else 0.0
    agg_tps = total_gen / max(total_wall, 1e-6)
    cache_pct = 100.0 * total_cached / max(total_in, 1)
    print(
        f"c={concurrency:2d} | wall={total_wall:6.1f}s | agg_gen={agg_tps:6.1f} tok/s | "
        f"user_dec_med={med_user_tps:5.1f} tok/s | warm_turn p50={p50_turn:4.1f}s p95={p95_turn:4.1f}s | "
        f"warm_ttft p50={p50_ttft:4.2f}s p95={p95_ttft:4.2f}s | cache={cache_pct:4.1f}%"
    )
    return {
        "concurrency": concurrency,
        "wall": total_wall,
        "total_gen": total_gen,
        "total_in": total_in,
        "total_cached": total_cached,
        "agg_tps": agg_tps,
        "med_user_tps": med_user_tps,
        "p50_turn": p50_turn,
        "p95_turn": p95_turn,
        "p50_ttft": p50_ttft,
        "p95_ttft": p95_ttft,
        "cache_pct": cache_pct,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the staggered session benchmark."""
    ap = argparse.ArgumentParser(description="Staggered multi-session agentic benchmark for WarpGrid.")
    ap.add_argument("--base-url", default="http://127.0.0.1:8888/v1")
    ap.add_argument("--model", default="Muse-Glimmer-1.5")
    ap.add_argument("--levels", default="1,2,4")
    ap.add_argument("--prefix-tokens", type=int, default=20000)
    ap.add_argument("--tool-tokens", type=int, default=550)
    ap.add_argument("--max-tokens", type=int, default=150)
    ap.add_argument("--turns", type=int, default=6)
    ap.add_argument("--stagger", type=float, default=4.0)
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args(argv)


async def main(argv: Sequence[str] | None = None) -> None:
    """Run all requested concurrency levels sequentially with isolated per-level prefixes."""
    args = parse_args(argv)
    args.base_url = normalize_base_url(args.base_url)
    print(
        f"Target: {args.base_url} ({args.model}) | "
        f"prefix~{args.prefix_tokens} tok, {args.turns} turns/sess, stagger={args.stagger}s"
    )
    for lvl in [int(x) for x in args.levels.split(",") if x.strip()]:
        level_prefix = build_shared_prefix(args.prefix_tokens, level_tag=f"c{lvl}")
        await run_level(args, level_prefix, lvl)


if __name__ == "__main__":
    asyncio.run(main())
