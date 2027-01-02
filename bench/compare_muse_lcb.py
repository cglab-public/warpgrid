"""Check paired gBench LiveCodeBench traces. All grades come from gBench."""

import argparse
import hashlib
import json
from pathlib import Path


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def check(run):
    if (run["eval_name"], run["status"], run["scoring_mode"]) != ("lcb", "success", "execution"):
        raise ValueError("expected a successful gBench LCB execution report")
    if any(run[key] for key in ("failed_requests", "judge_failures", "scoring_excluded",
                                "timed_out_requests", "discarded_outputs")):
        raise ValueError("incomplete evaluation")
    plan = run["eval_limit_plan"]
    counts = plan["per_setting"]
    n = plan["attempts_per_sample"]
    if (not counts or n < 1 or min(counts.values()) < 1 or
            sum(counts.values()) != plan["samples"] or
            plan["samples"] * n != plan["generations"] or
            plan["generations"] != run["all_scenarios_total"]):
        raise ValueError("inconsistent sample plan")
    cases = {}
    questions = {}
    grades = {key: [] for key in counts}
    categories = {"code_gen": "code_generation", "code_execution": "code_execution",
                  "test_gen": "test_output_prediction"}
    for trace in run["sample_traces"]:
        sample, attempt = trace["sample_key"], trace["attempt_idx"]
        if (not sample or not trace["messages"] or type(attempt) is not int or
                not 0 <= attempt < n or (sample, attempt) in cases or trace["error"] or
                type(trace["correct"]) is not bool):
            raise ValueError("invalid or duplicate gBench attempt")
        scenario = next((name for prefix, name in categories.items()
                         if trace["category"] == prefix or trace["category"].startswith(prefix + "_")), None)
        if scenario not in grades:
            raise ValueError("unexpected scenario in trace")
        identity = digest([trace["category"], trace["messages"], trace["extra_payload"]])
        if questions.setdefault(sample, identity) != identity:
            raise ValueError("question changed between attempts")
        grades[scenario].append(trace["correct"])
        cases[sample, attempt] = digest([trace["category"], trace["messages"],
                                         trace["extra_payload"], trace["max_tokens_sent"]])
    if len(cases) != plan["generations"] or len({s for s, _ in cases}) != plan["samples"]:
        raise ValueError("missing questions or attempts")
    scores = run["scenarios"]
    if set(scores) != set(counts):
        raise ValueError("missing scenario")
    for key, count in counts.items():
        score = scores[key]
        if (score["total"] != count * n or len(grades[key]) != score["total"]
                or sum(grades[key]) != score["correct"]):
            raise ValueError("invalid scenario counts")
    correct = sum(t["correct"] for t in run["sample_traces"])
    if correct != run["all_scenarios_correct"] or correct != sum(s["correct"] for s in scores.values()):
        raise ValueError("inconsistent gBench scores")
    return cases


def compare(left, right):
    a, b = check(left), check(right)
    for key in ("model_name", "lcb_version", "lcb_runner_commit", "eval_limit_plan",
                "thinking", "temperature", "official_sampling", "max_tokens_sent"):
        if left[key] != right[key]:
            raise ValueError(f"different {key}")
    if a != b:
        raise ValueError("different questions, messages or attempt settings")
    fields = ("scenarios", "duration_s", "response_health", "leaderboard_comparable")
    return {"model": left["model_name"], "version": left["lcb_version"],
            "questions": left["eval_limit_plan"]["samples"], "paired_attempts": len(a),
            "runs": [{k: run[k] for k in fields} for run in (left, right)]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs=2, help="two full eval_lcb_*.json files")
    args = parser.parse_args()
    try:
        result = compare(*(json.loads(path.read_text(encoding="utf-8")) for path in args.reports))
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
