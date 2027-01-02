import copy
import unittest

from bench.compare_muse_lcb import compare


class CompareLCB(unittest.TestCase):
    def setUp(self):
        self.a = dict(eval_name="lcb", status="success", scoring_mode="execution",
                      model_name="muse", thinking=False, temperature=0.2,
                      lcb_version="release_v6", lcb_runner_commit="abc",
                      official_sampling={}, max_tokens_sent=[2000],
                      eval_limit_plan=dict(samples=1, per_setting={"code_generation": 1},
                                           attempts_per_sample=2, generations=2),
                      failed_requests=0, judge_failures=0, scoring_excluded=0,
                      timed_out_requests=0, discarded_outputs=0, duration_s=3,
                      all_scenarios_total=2, all_scenarios_correct=1,
                      scenarios={"code_generation": dict(total=2, correct=1)},
                      response_health={"ok": 1, "truncated": 1}, leaderboard_comparable=False,
                      sample_traces=[dict(sample_key="q1", attempt_idx=i, category="code_gen_easy",
                                          messages=[{"content": "private"}], extra_payload={},
                                          max_tokens_sent=2000, correct=i == 0, error=None)
                                     for i in range(2)])
        self.b = copy.deepcopy(self.a)

    def test_order_independent_with_different_grades(self):
        self.b["sample_traces"].reverse()
        self.b["sample_traces"][0]["correct"] = True
        self.b["all_scenarios_correct"] = self.b["scenarios"]["code_generation"]["correct"] = 2
        report = compare(self.a, self.b)
        self.assertEqual(report["paired_attempts"], 2)
        self.assertEqual(report["runs"][1]["scenarios"], self.b["scenarios"])
        self.assertNotIn("private", str(report))

    def test_missing_even_if_both_missing(self):
        self.a["sample_traces"].pop()
        with self.assertRaises(ValueError):
            compare(self.a, self.a)

    def test_invalid_attempts(self):
        for k, v in (("attempt_idx", 1), ("messages", ["changed"]), ("sample_key", "q2"),
                     ("error", "timeout"), ("correct", None), ("max_tokens_sent", 4000)):
            b = copy.deepcopy(self.a)
            b["sample_traces"][0][k] = v
            with self.subTest(k=k), self.assertRaises(ValueError):
                compare(self.a, b)

    def test_different_protocol_or_incomplete_grades(self):
        for k, v in (("temperature", 0), ("lcb_version", "other"), ("judge_failures", 1),
                     ("all_scenarios_correct", 0), ("scenarios", {})):
            with self.subTest(k=k), self.assertRaises(ValueError):
                compare(self.a, dict(self.b, **{k: v}))

    def test_correct_total_but_wrong_scenario(self):
        other = dict(self.a["sample_traces"][0], sample_key="q2", category="code_execution",
                     correct=True)
        self.a["sample_traces"].extend([other, dict(other, attempt_idx=1)])
        self.a["eval_limit_plan"].update(samples=2, generations=4,
                                         per_setting={"code_generation": 1, "code_execution": 1})
        self.a.update(all_scenarios_correct=3, all_scenarios_total=4)
        self.a["scenarios"]["code_generation"]["correct"] = 2
        self.a["scenarios"]["code_execution"] = dict(total=2, correct=1)
        with self.assertRaisesRegex(ValueError, "scenario counts"):
            compare(self.a, self.a)

        self.a["scenarios"]["code_generation"]["correct"] = 1
        self.a["scenarios"]["code_execution"]["correct"] = 2
        compare(self.a, self.a)
        traces = self.a["sample_traces"]
        traces[1]["sample_key"], traces[3]["sample_key"] = "q2", "q1"
        with self.assertRaisesRegex(ValueError, "question changed"):
            compare(self.a, self.a)
