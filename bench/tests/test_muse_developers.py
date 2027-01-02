"""Offline protocol and concurrency tests for the developer replay."""

import contextlib
import http.server
import io
import json
import threading
import unittest
from unittest.mock import patch

from bench import bench_muse_developers as replay


class DeveloperReplayTest(unittest.TestCase):
    def test_private_history_and_rewind(self):
        first = replay.workload(0, 8, 3, 42)
        self.assertEqual(first, replay.workload(0, 8, 3, 42))
        other = replay.workload(1, 8, 3, 42)
        self.assertEqual(first["read"], first["rewind"])
        self.assertTrue(first["patch"][0].startswith(first["read"][0].split("\n\n")[0]))
        for phase in first:
            self.assertNotEqual(first[phase][0], other[phase][0])
            self.assertNotEqual(first[phase][1], other[phase][1])

    def test_parallel_http_and_accounting(self):
        # The server won't answer either client until both requests arrive.
        pair = threading.Barrier(2, timeout=5)
        requests = []

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                requests.append(body)
                prompt = body["messages"][0]["content"]
                header = prompt.splitlines()[0]
                issue = header.partition("issue ")[2].partition(".")[0]
                limit = header.partition("greater than ")[2].partition(" ")[0]
                is_patch = "Implement" in prompt
                answer = f"return duration_ms > {limit}" if is_patch else f"{issue} {limit}"
                pair.wait()
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for event in (
                    {"choices": [{"delta": {"reasoning_content": "thinking"}}]},
                    {"choices": [{"delta": {"content": answer}, "finish_reason": "stop"}]},
                    {"usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110,
                               "prompt_tokens_details": {"cached_tokens": 80 if is_patch else 0}}},
                ):
                    self.wfile.write(f"data: {json.dumps(event)}\n\n".encode())
                self.wfile.write(b"data: [DONE]\n\n")

        with http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
            thread = threading.Thread(target=server.serve_forever)
            thread.start()
            output = io.StringIO()
            try:
                with contextlib.redirect_stdout(output):
                    result = replay.main(["--developers", "2", "--base-url",
                                          f"http://127.0.0.1:{server.server_port}"])
            finally:
                server.shutdown()
                thread.join()
        self.assertEqual(result, 0)
        self.assertEqual(len(requests), 6)
        self.assertTrue(all(r["reasoning_effort"] == "none" for r in requests))
        phases = json.loads(output.getvalue())["phases"]
        self.assertEqual(phases["patch"]["cached_fraction"], 0.8)
        for phase in phases.values():
            self.assertEqual(phase["peak_in_flight"], 2)
            self.assertEqual(phase["passed"], 2)
            self.assertAlmostEqual(phase["aggregate_output_tps"] * phase["wall_s"], 20)
            for row in phase["rows"]:
                self.assertGreaterEqual(row["visible_ttft"], row["ttft"])
                self.assertNotIn("text", row)

    def test_wrong_ticket_length_loop_and_empty_fail(self):
        expected = replay.workload(0, 128, 64, 42)["read"][1]
        for text, finish, loop in (("BUG-7101 123", "stop", False), ("", "stop", False),
                                   (expected, "length", False), (expected, "stop", True)):
            with self.subTest(text=text, finish=finish, loop=loop):
                row = dict(text=text, finish=finish, looped=loop, prompt_tokens=100,
                           cached_tokens=0, completion_tokens=5, start=2, end=3, wall=1.0,
                           visible_ttft=0.1 if text else None, max_gap=None)
                output = io.StringIO()
                with patch.object(replay, "post_chat_sync", side_effect=lambda *a, **kw: row.copy()):
                    with contextlib.redirect_stdout(output):
                        self.assertEqual(replay.main(["--developers", "1"]), 1)
                self.assertEqual(json.loads(output.getvalue())["phases"]["read"]["passed"], 0)

    def test_bad_cache_metadata_is_not_a_cache_miss(self):
        for details in ({}, {"cached_tokens": -1}, {"cached_tokens": 101}):
            usage = {"prompt_tokens": 100, "completion_tokens": 3, "total_tokens": 103, "prompt_tokens_details": details}
            stream = f'data: {json.dumps({"usage": usage})}\n\ndata: [DONE]\n\n'
            with patch("urllib.request.urlopen", return_value=io.BytesIO(stream.encode())):
                with self.assertRaisesRegex(RuntimeError, "token accounting"):
                    replay.post_chat_sync("http://localhost", "muse", [], 32, 0, checked=True)

    def test_checked_stream_spacing_visibility_and_totals(self):
        usage = {"prompt_tokens": 100, "completion_tokens": 2, "total_tokens": 102,
                 "prompt_tokens_details": {"cached_tokens": 0}}

        def send():
            events = [{"choices": [{"delta": {"content": text}}]} for text in (" ", "answer")]
            stream = "".join("data:" + json.dumps(e) + "\n\n" for e in events + [{"usage": usage}])
            with patch("urllib.request.urlopen", return_value=io.BytesIO((stream + "data:[DONE]\n\n").encode())):
                with patch("time.monotonic", side_effect=[0, 1, 5, 6]):
                    return replay.post_chat_sync("http://localhost", "muse", [], 32, 0, checked=True)

        row = send()
        self.assertEqual(row["text"], " answer")
        self.assertEqual((row["start"], row["end"], row["wall"]), (0, 6, 6))
        self.assertEqual((row["ttft"], row["visible_ttft"]), (1, 5))
        usage["total_tokens"] = 1
        with self.assertRaisesRegex(RuntimeError, "token accounting"):
            send()

    def test_checked_stream_rejects_choices_after_finish(self):
        for late in ({"finish_reason": "stop"}, {"delta": {"content": "late"}}):
            events = [{"finish_reason": "length"}, late]
            stream = "".join("data:" + json.dumps({"choices": [e]}) + "\n\n" for e in events)
            with patch("urllib.request.urlopen", return_value=io.BytesIO(stream.encode())):
                with self.assertRaisesRegex(RuntimeError, "after finish"):
                    replay.post_chat_sync("http://localhost", "muse", [], 32, 0, checked=True)

    def test_nearest_rank(self):
        self.assertEqual(replay.p95(range(1, 21)), 19)
        self.assertIsNone(replay.p95([None]))

    def test_conflicting_usage_after_stop(self):
        usage = dict(prompt_tokens=10, completion_tokens=1, total_tokens=11,
                     prompt_tokens_details={"cached_tokens": 0})
        events = [{"choices": [{"finish_reason": "stop"}]}, {"usage": usage},
                  {"usage": dict(usage, prompt_tokens=20, total_tokens=21)}]
        stream = "".join("data:" + json.dumps(e) + "\n\n" for e in events) + "data:[DONE]\n\n"
        with patch("urllib.request.urlopen", return_value=io.BytesIO(stream.encode())):
            with self.assertRaisesRegex(RuntimeError, "Conflicting SSE usage"):
                replay.post_chat_sync("http://localhost", "muse", [], 32, 0, checked=True)
