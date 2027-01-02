"""Staggered developer sessions and latency-constrained capacity sweep."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes
import hashlib
import json
import math
import random
import re
import threading
import time

from bench.bench_muse_developers import issue_history, summarize
from bench.bench_muse_sessions import post_chat_sync


class Energy:
    """Cumulative millijoules for one physical GPU on this client host."""

    def __init__(self, index):
        self.lib = ctypes.CDLL("libnvidia-ml.so.1")
        self.handle = ctypes.c_void_p()
        self.check(self.lib.nvmlInit_v2())
        try:
            self.check(self.lib.nvmlDeviceGetHandleByIndex_v2(index, ctypes.byref(self.handle)))
            self.read()
        except Exception:
            self.close()
            raise

    @staticmethod
    def check(status):
        if status:
            raise RuntimeError(f"NVML energy unavailable (status {status})")

    def read(self):
        value = ctypes.c_ulonglong()
        self.check(self.lib.nvmlDeviceGetTotalEnergyConsumption(self.handle, ctypes.byref(value)))
        return value.value

    def close(self):
        self.lib.nvmlShutdown()


def ci_tool(source, threshold, count):
    """Accept only a list of simple threshold predicates and a test request."""
    lines = [s.rstrip(" \t") for s in source.replace("\r\n", "\n").split("\n") if s.strip(" \t")]
    if not lines or lines[-1] != "run_tests()":
        return "NO_CALL"
    if len(lines) != count + 1:
        return "FAIL"
    for i, line in enumerate(lines[:-1]):
        match = re.fullmatch(r"def retry_([0-9]{1,4})\(ms\): return ms > ([1-9][0-9]{0,5})", line)
        if not match or match[1] != str(i):
            return "FAIL"
        value = int(match[2])
        target = threshold + i
        for ms in (target - 1, target, target + 1):
            if (ms > value) != (ms > target):
                return "FAIL"
    return "PASS"


def client(args, dev, barrier):
    rng = random.Random(args.seed + dev)
    rows = []
    barrier.wait(timeout=30)
    time.sleep(args.stagger * dev)
    started = time.monotonic()
    cycle = 0
    while cycle < args.cycles or time.monotonic() - started < args.seconds:
        lines = args.lines * (1 + (dev + cycle) % 3)
        ticket, threshold, base, extra = issue_history(dev, lines, args.extra_lines,
                                                        args.seed + cycle * 131)
        read = base + "\nGive only the issue ID and integer threshold separated by one space."
        expected = f"{ticket} {threshold}"
        history = []

        def ask(stage, prompt):
            history.append({"role": "user", "content": prompt})
            digest = hashlib.sha256(json.dumps(history, sort_keys=True).encode()).hexdigest()
            row = post_chat_sync(args.base_url, args.model, history, args.max_tokens, 0.0,
                                 timeout=args.timeout, checked=True)
            text = row.pop("text")
            history.append({"role": "assistant", "content": text})
            row.update(developer=dev, cycle=cycle, stage=stage,
                       prompt_sha256=digest, output_sha256=hashlib.sha256(text.encode()).hexdigest(),
                       passed=row["finish"] == "stop" and not row["looped"])
            rows.append(row)
            return text if stage == "code" else text.strip()

        answer = ask("read", read)
        rows[-1]["passed"] &= answer == expected
        code = ask("code", extra + f"\nWrite exactly {args.functions} Python functions, one per "
                   f"line for i from 0 through {args.functions - 1}. Each line must have the form "
                   "'def retry_i(ms): return ms > N' replacing i with its decimal index and N "
                   "with the integer threshold from the original issue plus i, computed as an "
                   "integer literal. End with a separate line run_tests(). No markdown.")
        status = ci_tool(code, threshold, args.functions)
        rows[-1]["tool"] = status
        rows[-1]["passed"] &= status == "PASS"
        time.sleep(rng.uniform(0, args.pause))
        result = ask("review", f"CI result {status}. Reply only with the original issue ID "
                     "and the CI result separated by a space.")
        rows[-1]["passed"] &= result == f"{ticket} {status}"
        history.clear()
        answer = ask("rewind", read)
        rows[-1]["passed"] &= answer == expected
        cycle += 1
    return rows


def run_level(args, level, meter):
    barrier = threading.Barrier(level)
    before = meter.read() if meter else None
    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=level) as pool:
        futures = [pool.submit(client, args, i, barrier) for i in range(level)]
        rows = [row for f in futures for row in f.result()]
    elapsed = time.monotonic() - start
    joules = None
    if meter:
        joules = (meter.read() - before) / 1000
        if joules <= 0:
            raise RuntimeError("GPU energy counter reset or unavailable")
    report = summarize(rows)
    stages = {stage: summarize([row for row in rows if row["stage"] == stage])
              for stage in ("read", "code", "review", "rewind")}
    generated = sum(r["completion_tokens"] for r in rows)
    misses = []
    if report["peak_in_flight"] != level:
        misses.append("insufficient_overlap")
    if report["passed"] != len(rows):
        misses.append("checks")
    for stage, stats in stages.items():
        if (stats["visible"] != stats["requests"] or
                stats["visible_ttft_p95_s"] > args.ttft_slo):
            misses.append(stage + "_ttft")
        if stats["latency_p95_s"] > args.latency_slo:
            misses.append(stage + "_latency")
    return dict(developers=level, summary=report, stages=stages, elapsed_s=elapsed,
                generated_tokens=generated, gpu_joules=joules,
                joules_per_token=joules / generated if meter else None,
                misses=misses, rows=rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8888/v1")
    parser.add_argument("--model", default="muse")
    parser.add_argument("--levels", type=int, nargs="+", default=[1, 4, 8])
    parser.add_argument("--lines", type=int, default=128)
    parser.add_argument("--extra-lines", type=int, default=64)
    parser.add_argument("--functions", type=int, default=24)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--stagger", type=float, default=0.25)
    parser.add_argument("--pause", type=float, default=1.0)
    parser.add_argument("--cycles", type=int, default=2)
    parser.add_argument("--seconds", type=float, default=0)
    parser.add_argument("--ttft-slo", type=float, required=True)
    parser.add_argument("--latency-slo", type=float, required=True)
    parser.add_argument("--energy-gpu", type=int)
    args = parser.parse_args(argv)
    if (args.levels != sorted(set(args.levels)) or min(args.levels) < 1 or
            max(args.levels) > 256 or not 1 <= args.functions <= 1000 or
            min(args.lines, args.extra_lines, args.cycles, args.max_tokens) < 1):
        parser.error("use increasing levels in 1..256, 1..1000 functions and positive counts")
    if (not all(math.isfinite(t) and t >= 0 for t in
                (args.stagger, args.pause, args.seconds, args.timeout, args.ttft_slo, args.latency_slo))
            or min(args.timeout, args.ttft_slo, args.latency_slo) <= 0):
        parser.error("invalid timing parameters")
    meter = None
    if args.energy_gpu is not None:
        if not 0 <= args.energy_gpu < 256:
            parser.error("invalid physical GPU index")
        meter = Energy(args.energy_gpu)
    try:
        levels = []
        for n in args.levels:
            try:
                levels.append(run_level(args, n, meter))
            except Exception as exc:
                # Preserve completed levels without echoing URLs, bodies or prompts.
                levels.append(dict(developers=n, misses=["incomplete"], error=type(exc).__name__))
                break
    finally:
        if meter:
            meter.close()
    ceiling = 0
    for level in levels:
        if level["misses"]:
            break
        ceiling = level["developers"]
    report = dict(version=1, config={k: v for k, v in vars(args).items() if k != "base_url"},
                  levels=levels, highest_passing_level=ceiling)
    print(json.dumps(report, allow_nan=False, indent=2))
    return int(ceiling != args.levels[-1])


if __name__ == "__main__":
    raise SystemExit(main())
