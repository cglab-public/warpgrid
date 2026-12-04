#!/usr/bin/env python3
"""Noise-controlled benchmark & ledger runner for Qwen4-35B-A3B on warpgrid."""
import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone


def run_once(cmd, timeout=300):
    t0 = time.monotonic()
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    wall = time.monotonic() - t0
    if p.returncode != 0:
        raise RuntimeError(f"Command failed ({p.returncode}):\nSTDOUT:\n{p.stdout}\nSTDERR:\n{p.stderr}")
    return p.stdout, p.stderr, wall


def parse_bench_output(stdout):
    m_dec = re.search(r"Decode\s*:\s*(\d+)\s*tokens\s*in\s*([\d.]+)\s*s\s*\(([\d.]+)\s*tok/s,\s*([\d.]+)\s*ms/tok\)", stdout)
    m_pre = re.search(r"Prefill:\s*(\d+)\s*tokens\s*in\s*([\d.]+)\s*s\s*\(([\d.]+)\s*tok/s\)", stdout)
    m_out = re.search(r"=== OUTPUT \(\d+ tokens\) ===\n(.*?)\n=== METRICS ===", stdout, re.S)
    return {
        "decode_tokens": int(m_dec.group(1)) if m_dec else 0,
        "decode_tok_s": float(m_dec.group(3)) if m_dec else 0.0,
        "decode_ms_tok": float(m_dec.group(4)) if m_dec else 0.0,
        "prefill_tokens": int(m_pre.group(1)) if m_pre else 0,
        "prefill_tok_s": float(m_pre.group(3)) if m_pre else 0.0,
        "output_preview": (m_out.group(1).strip()[:200] if m_out else ""),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default="./warpgrid")
    ap.add_argument("--config", required=True)
    ap.add_argument("--samples", type=int, default=6)
    ap.add_argument("--bench-tokens", type=int, default=128)
    ap.add_argument("--prefill-len", type=int, default=4096)
    ap.add_argument("--ledger", default="ledger-qwen4.jsonl")
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = json.load(f)

    base_cmd = [
        args.bin,
        "--model", cfg["model"],
        "--max-seq-len", str(cfg.get("max_seq_len", 32768)),
        "--max-chunk", str(cfg.get("max_chunk", 512)),
        "--max-slots", str(cfg.get("max_slots", 4)),
    ]
    if cfg.get("fast_fp8"):
        base_cmd.append("--fast-fp8")
    if not cfg.get("cuda_graph", True):
        base_cmd.append("--no-graph")

    # 1. Canary correctness + decode speed samples
    prompts = [
        "What is 17 * 19? Reply with just the number.",
        "Write a Python function to compute Fibonacci numbers iteratively.",
        "Explain how memory bandwidth limits LLM token decoding in 3 concise sentences.",
    ]
    dec_speeds = []
    canary_ok = False
    first_out = ""
    for i in range(args.samples):
        prompt = prompts[i % len(prompts)]
        cmd = base_cmd + ["--bench", "--bench-tokens", str(args.bench_tokens), "--prompt", prompt]
        out, err, wall = run_once(cmd)
        parsed = parse_bench_output(out)
        dec_speeds.append(parsed["decode_tok_s"])
        if i == 0:
            first_out = parsed["output_preview"]
            canary_ok = "323" in first_out
        print(f"  sample {i+1}/{args.samples}: {parsed['decode_tok_s']:.2f} tok/s ({parsed['decode_ms_tok']:.2f} ms/tok)")

    # 2. Prefill benchmark
    pre_cmd = base_cmd + ["--bench-prefill", str(args.prefill_len)]
    pre_out, _, _ = run_once(pre_cmd)
    m_p = re.search(r"->\s*([\d.]+)\s*tok/s", pre_out)
    prefill_4k = float(m_p.group(1)) if m_p else 0.0

    entry = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "config": cfg["name"],
        "samples": len(dec_speeds),
        "decode_c1_median_tok_s": round(statistics.median(dec_speeds), 2),
        "decode_c1_samples": [round(x, 2) for x in dec_speeds],
        "prefill_4k_tok_s": round(prefill_4k, 1),
        "canary_323_ok": canary_ok,
        "canary_preview": first_out,
    }
    with open(args.ledger, "a") as f:
        f.write(json.dumps(entry) + "\n")
    print(json.dumps(entry, indent=2))


if __name__ == "__main__":
    main()
