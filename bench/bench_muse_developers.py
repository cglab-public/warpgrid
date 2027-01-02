"""Replay private coding sessions with synchronized read, patch and rewind phases."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import random
import threading

from bench.bench_muse_sessions import post_chat_sync


def issue_history(developer, lines, extra, seed):
    """A private ticket followed by unrelated CI output. Never run generated code."""
    rng = random.Random(seed + developer)
    ticket = f"BUG-{7100 + developer}"
    limit = 100 + (seed + 37 * developer) % 900
    header = (
        f"Repository {developer}. Authoritative issue {ticket}. Retry if and only if "
        f"duration_ms is strictly greater than {limit} ms. "
        "All subsequent build logs are unrelated background.\n"
    )
    log = [
        f"Test {i} worker {developer} expected {rng.randrange(100, 999)} "
        f"actual {rng.randrange(100, 999)}\n"
        for i in range(lines + extra)
    ]
    base = header + "".join(log[:lines])
    return ticket, limit, base, "".join(log[lines:])


def workload(developer, lines, extra, seed):
    ticket, limit, base, addition = issue_history(developer, lines, extra, seed)
    read = base + "\nGive only the issue ID and integer threshold separated by one space."
    patch = base + addition + (
        "\nImplement the issue from the beginning of this file. "
        "Give only one line of the form 'return duration_ms > N' with the correct "
        "integer literal. No markdown."
    )
    return {
        "read": (read, f"{ticket} {limit}"),
        "patch": (patch, f"return duration_ms > {limit}"),
        "rewind": (read, f"{ticket} {limit}"),
    }


def p95(values):
    samples = sorted(v for v in values if v is not None)
    return samples[math.ceil(0.95 * len(samples)) - 1] if samples else None


def request(args, developer, task, barrier):
    prompt, expected = task
    messages = [{"role": "user", "content": prompt}]
    barrier.wait(timeout=30)
    result = post_chat_sync(args.base_url, args.model, messages, args.max_tokens,
                            0.0, timeout=args.timeout, checked=True)
    text = result.pop("text")
    return dict(result, developer=developer,
                prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
                output_sha256=hashlib.sha256(text.encode()).hexdigest(),
                passed=(result["finish"] == "stop" and not result["looped"]
                        and text.strip() == expected))


def summarize(rows):
    first = min(r["start"] for r in rows)
    wall = max(r["end"] for r in rows) - first
    # Sort completions before arrivals at identical timestamps.
    active = peak = 0
    for _, delta in sorted((r[key], delta) for r in rows
                           for key, delta in (("start", 1), ("end", -1))):
        active += delta
        peak = max(active, peak)
    return {
        "requests": len(rows),
        "passed": sum(r["passed"] for r in rows),
        "peak_in_flight": peak,
        "wall_s": wall,
        "aggregate_output_tps": sum(r["completion_tokens"] for r in rows) / wall,
        "cached_fraction": sum(r["cached_tokens"] for r in rows) /
                           sum(r["prompt_tokens"] for r in rows),
        "visible": sum(r["visible_ttft"] is not None for r in rows),
        "visible_ttft_p95_s": p95(r["visible_ttft"] for r in rows),
        "latency_p95_s": p95(r["wall"] for r in rows),
        "max_sse_gap_s": max((r["max_gap"] for r in rows if r["max_gap"] is not None),
                             default=None),
    }


def replay(args):
    tasks = [workload(i, args.lines, args.extra_lines, args.seed)
             for i in range(args.developers)]
    phases = {}
    with ThreadPoolExecutor(max_workers=args.developers) as pool:
        for phase in ("read", "patch", "rewind"):
            barrier = threading.Barrier(args.developers)
            futures = [pool.submit(request, args, i, task[phase], barrier)
                       for i, task in enumerate(tasks)]
            rows = [f.result() for f in futures]
            phases[phase] = dict(summarize(rows), rows=rows)
    return {
        "version": 1,
        "config": {k: v for k, v in vars(args).items() if k != "base_url"},
        "phases": phases,
        "passed": all(p["passed"] == args.developers and p["peak_in_flight"] == args.developers
                      for p in phases.values()),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8888/v1")
    parser.add_argument("--model", default="Muse-Glimmer-1.5")
    parser.add_argument("--developers", type=int, default=4)
    parser.add_argument("--lines", type=int, default=128)
    parser.add_argument("--extra-lines", type=int, default=64)
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timeout", type=float, default=300)
    args = parser.parse_args(argv)
    if args.developers > 256:
        parser.error("at most 256 concurrent developers")
    if min(args.developers, args.lines, args.extra_lines, args.max_tokens) < 1:
        parser.error("counts must be positive")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("timeout must be finite and positive")
    report = replay(args)
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
