"""Exercise the staged workload without an installed GPU or model."""

import contextlib
import io
import json
import unittest
from unittest.mock import Mock, patch

from bench import bench_muse_capacity as capacity


class CapacityTest(unittest.TestCase):
    def test_local_tool_accepts_only_checked_predicates(self):
        good = "def retry_0(ms): return ms > 123\ndef retry_1(ms): return ms > 124\nrun_tests()"
        self.assertEqual(capacity.ci_tool(good, 123, 2), "PASS")
        for bad in (good.replace("124", "123"), good.replace("retry_1", "retry_0"),
                    " " + good, good.replace("def retry_1", "    def retry_1"),
                    good.replace("123", "0123"), good.replace("123", "１２３"),
                    good.replace("123", "eval(ms)"), good.replace(">", ">=")):
            self.assertEqual(capacity.ci_tool(bad, 123, 2), "FAIL")
        self.assertEqual(capacity.ci_tool("import sys", 123, 2), "NO_CALL")
        self.assertEqual(capacity.ci_tool(good.replace("run_tests", "  run_tests"), 123, 2), "NO_CALL")

    def test_history_energy_and_latency_budget(self):
        sizes = []

        def post(url, model, messages, tokens, temp, **kw):
            sizes.append(len(messages))
            prompt = messages[0]["content"]
            header = prompt.splitlines()[0]
            limit = header.partition("greater than ")[2].split()[0]
            ticket = header.partition("issue ")[2].partition(".")[0]
            if len(messages) == 1:
                answer = f"{ticket} {limit}"
            elif len(messages) == 3:
                answer = f"def retry_0(ms): return ms > {limit}\nrun_tests()"
            else:
                self.assertIn("CI result PASS", messages[-1]["content"])
                answer = f"{ticket} PASS"
            return dict(text=answer, cached_tokens=40, prompt_tokens=100, completion_tokens=5,
                        start=len(sizes)*3, end=len(sizes)*3+2, wall=2, visible_ttft=1, finish="stop", looped=False, max_gap=None)

        meter = Mock()
        meter.read.side_effect = [10, 2010, 2010, 4010]
        for slo, expected in [(1, 0), (0.5, 1)]:
            out = io.StringIO()
            with patch.object(capacity, "Energy", return_value=meter), patch.object(
                    capacity, "post_chat_sync", side_effect=post), contextlib.redirect_stdout(out):
                rc = capacity.main(["--levels", "1", "--functions", "1", "--pause", "0",
                                    "--energy-gpu", "0", "--ttft-slo", str(slo), "--latency-slo", "2"])
            self.assertEqual(rc, expected)
            report = json.loads(out.getvalue())
            self.assertEqual(report["highest_passing_level"], 1 - expected)
            level = report["levels"][0]
            self.assertEqual(level["joules_per_token"], 0.05)
            self.assertEqual(level["summary"]["passed"], 8)
            self.assertEqual(level["rows"][0]["prompt_sha256"], level["rows"][3]["prompt_sha256"])
            self.assertNotEqual(level["rows"][0]["prompt_sha256"], level["rows"][4]["prompt_sha256"])
            self.assertNotIn("base_url", report["config"])
        self.assertEqual(sizes, [1, 3, 5, 1] * 4)
        self.assertEqual(meter.close.call_count, 2)

    def test_level_after_failure_cannot_raise_ceiling(self):
        levels = [{"developers": n, "misses": ["checks"] if n == 4 else []} for n in (1, 4, 8)]
        out = io.StringIO()
        with patch.object(capacity, "run_level", side_effect=levels), contextlib.redirect_stdout(out):
            self.assertEqual(capacity.main(["--ttft-slo", "1", "--latency-slo", "30"]), 1)
        self.assertEqual(json.loads(out.getvalue())["highest_passing_level"], 1)

    def test_timeout_keeps_previous_level_and_redacts_error(self):
        out = io.StringIO()
        with patch.object(capacity, "run_level", side_effect=[
                {"developers": 1, "misses": []}, TimeoutError("secret")]), contextlib.redirect_stdout(out):
            self.assertEqual(capacity.main(["--ttft-slo", "1", "--latency-slo", "30"]), 1)
        self.assertNotIn("secret", out.getvalue())
        report = json.loads(out.getvalue())
        self.assertEqual(report["highest_passing_level"], 1)
        self.assertEqual(report["levels"][-1], dict(developers=4, misses=["incomplete"], error="TimeoutError"))
