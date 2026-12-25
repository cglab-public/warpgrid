#!/usr/bin/env python3
"""Concurrency throughput and per-slot greedy parity checks against a running Hy4.1-flash server.

    hy41_batch_bench.py speed  [--concurrency 1,2,4,8] [--reps 3] [--out result.json]
    hy41_batch_bench.py parity [--rounds 3] [--streams 6]

`speed` reports aggregate tok/s over the window in which every stream is decoding.
`parity` compares staggered concurrent requests, some crossing the 512-token sliding window and the
2048-token sparse-attention threshold, against the same requests run alone. Both exit non-zero on a mismatch,
and fail when the streams did not actually decode at the same time or a prompt missed its threshold.
`--require-drafting` also fails unless concurrent requests had drafted tokens both accepted and rejected.
"""
import argparse
import itertools
import json
import random
import statistics
import sys
import threading
import time
import urllib.request

PROMPTS = [
    "A train travels at 60 mph for 2.5 hours. How many miles does it travel? Show the calculation briefly.",
    "Write a concise Python function `fib(n)` returning the nth Fibonacci number.",
    "Explain how GPU memory bandwidth limits LLM decoding.",
    "Summarize the causes of the French Revolution.",
    "Write a SQL query returning the top 5 customers by revenue, and explain it.",
    "Describe how photosynthesis works step by step.",
    "Write a C++ function that reverses a singly linked list.",
    "Compare TCP and UDP for real-time multiplayer games.",
]
WORDS = "river stone cloud amber signal market garden engine winter copper planet bridge silent orange velvet thunder".split()


def stream_chat(url, prompt, max_tokens, temperature=0.0):
    """Returns `(events, completion_tokens, prompt_tokens)`; events are `(time, text)` pairs."""
    body = json.dumps({
        "model": "hy4.1-flash", "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens, "temperature": temperature, "stream": True,
        "stream_options": {"include_usage": True},
    }).encode()
    request = urllib.request.Request(url + "/v1/chat/completions", body, {"Content-Type": "application/json"})
    events, usage = [], {}
    with urllib.request.urlopen(request, timeout=180) as response:
        for raw in response:
            line = raw.decode("utf8", "replace").strip()
            if not line.startswith("data:") or line.endswith("[DONE]"):
                continue
            chunk = json.loads(line[5:])
            usage = chunk.get("usage") or usage
            for choice in chunk.get("choices", []):
                delta = choice.get("delta", {})
                text = delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning") or ""
                if text:
                    events.append((time.perf_counter(), text))
    if not events:
        raise RuntimeError("empty completion")
    return events, usage.get("completion_tokens") or len(events), usage.get("prompt_tokens", 0)


def text_of(events):
    return "".join(text for _, text in events)


def run_together(jobs):
    """Runs callables on threads, returning their results and re-raising the first failure."""
    results, errors = [None] * len(jobs), []

    def call(index, job):
        try:
            results[index] = job()
        except Exception as error:
            errors.append(error)

    threads = [threading.Thread(target=call, args=item) for item in enumerate(jobs)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    if errors:
        raise errors[0]
    return results


def overlap_rate(results):
    """Aggregate tok/s between the last stream's first token and the first stream's last token."""
    start = max(events[0][0] for events, _, _ in results)
    end = min(events[-1][0] for events, _, _ in results)
    if end <= start:
        raise RuntimeError("streams did not decode at the same time; raise --max-tokens or the server's --max-slots")
    total = 0.0
    for events, tokens, _ in results:
        chars = sum(len(text) for _, text in events)
        total += tokens * sum(len(text) for when, text in events if start < when <= end) / chars
    return total / (end - start)


def first_difference(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def draft_counters(url):
    """Returns the server's lifetime `(drafted, accepted)` speculative token counts."""
    with urllib.request.urlopen(url + "/metrics", timeout=10) as response:
        samples = dict(line.rsplit(" ", 1) for line in response.read().decode().splitlines() if line and line[0] != "#")
    return tuple(int(float(samples[f"warpgrid_spec_{kind}_tokens_total"])) for kind in ("drafted", "accepted"))


def peak_overlap(windows):
    """Largest number of `(start, end)` decode windows open at one instant."""
    edges = sorted([(start, 1) for start, _ in windows] + [(end, -1) for _, end in windows])
    peak = active = 0
    for _, step in edges:
        active += step
        peak = max(peak, active)
    return peak


def speed(args):
    levels = [int(c) for c in args.concurrency.split(",")]
    if max(levels) > len(PROMPTS):
        raise SystemExit(f"at most {len(PROMPTS)} concurrent prompts")
    stream_chat(args.url, PROMPTS[0], args.max_tokens)
    solo = {p: text_of(stream_chat(args.url, p, args.max_tokens)[0]) for p in PROMPTS[:max(max(levels), 3)]}
    report, mismatches = {}, 0
    for level in levels:
        rates = []
        for rep in range(args.reps):
            prompts = PROMPTS[:level] if level > 1 else [PROMPTS[rep % 3]]
            results = run_together([lambda p=p: stream_chat(args.url, p, args.max_tokens) for p in prompts])
            rates.append(overlap_rate(results))
            mismatches += sum(text_of(r[0]) != solo[p] for p, r in zip(prompts, results))
        median = statistics.median(rates)
        report[level] = {"aggregate": median, "per_stream": median / level, "runs": rates}
        print(f"c={level} aggregate={median:.2f} per_stream={median / level:.2f} runs={[round(r, 1) for r in rates]}", flush=True)
    print(f"mismatches={mismatches}")
    if args.out:
        with open(args.out, "w") as handle:
            json.dump({"levels": report, "mismatches": mismatches}, handle)
    return mismatches


def parity(args):
    rng = random.Random(7)

    def notes(words, tag):
        filler = " ".join(rng.choice(WORDS) for _ in range(words))
        return (f"Notes {tag}: {filler}.\nThe access code for {tag} is {rng.randint(1000, 9999)}. "
                "Describe the notes and repeat the access code.")

    cases = {
        "short": PROMPTS[0], "crosses_512": notes(410, "alpha"), "crosses_2048": notes(1855, "bravo"),
        "beyond_2048": notes(2940, "delta"), "beyond_512": notes(840, "echo"), "short_b": PROMPTS[5],
    }
    solo = {}
    for name, prompt in cases.items():
        events, tokens, prompt_tokens = stream_chat(args.url, prompt, args.max_tokens)
        solo[name] = text_of(events)
        print(f"solo {name}: positions {prompt_tokens}..{prompt_tokens + tokens}", flush=True)
        threshold = {"crosses_512": 512, "crosses_2048": 2048}.get(name)
        if threshold and not prompt_tokens < threshold < prompt_tokens + tokens:
            raise RuntimeError(f"{name} does not cross {threshold}")
    mismatches = 0
    before = draft_counters(args.url)
    for round_index in range(args.rounds):
        order = [name for name, _ in zip(itertools.cycle(cases), range(args.streams))]
        rng.shuffle(order)

        def delayed(name, delay):
            time.sleep(delay)
            return name, stream_chat(args.url, cases[name], args.max_tokens)[0]

        jobs = [lambda n=n, d=args.stagger * i: delayed(n, d) for i, n in enumerate(order)]
        sampled = round_index % 2 == 1
        if sampled:
            jobs.append(lambda: ("sampled", stream_chat(args.url, "Write a short poem about the sea.", args.max_tokens, 0.8)[0]))
        finished = run_together(jobs)
        overlap = peak_overlap([(events[0][0], events[-1][0]) for _, events in finished])
        if overlap < min(args.streams, args.min_overlap):
            raise RuntimeError(f"only {overlap} streams decoded together")
        for name, events in finished:
            text = text_of(events)
            if name in solo and text != solo[name]:
                mismatches += 1
                print(f"round {round_index} {name}: differs at char {first_difference(text, solo[name])}/{len(solo[name])}")
        print(f"round {round_index} done, sampled neighbour={sampled}, peak overlap={overlap}", flush=True)
    time.sleep(1.0)
    drafted, accepted = (after - start for after, start in zip(draft_counters(args.url), before))
    print(f"concurrent drafting: drafted={drafted} accepted={accepted}")
    if args.require_drafting and not 0 < accepted < drafted:
        raise RuntimeError("concurrent rounds did not both accept and reject drafted tokens")
    print(f"mismatches={mismatches}")
    return mismatches


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=["speed", "parity"])
    parser.add_argument("--url", default="http://localhost:8080")
    parser.add_argument("--concurrency", default="1,2,4,8")
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--streams", type=int, default=6)
    parser.add_argument("--stagger", type=float, default=0.35)
    parser.add_argument("--min-overlap", type=int, default=3)
    parser.add_argument("--max-tokens", type=int, default=96)
    parser.add_argument("--out")
    parser.add_argument("--require-drafting", action="store_true")
    args = parser.parse_args()
    if args.mode == "parity" and (args.streams < 2 or args.min_overlap < 2 or args.rounds < 1):
        parser.error("parity needs --streams >= 2, --min-overlap >= 2 and --rounds >= 1")
    sys.exit(1 if (speed if args.mode == "speed" else parity)(args) else 0)


if __name__ == "__main__":
    main()
