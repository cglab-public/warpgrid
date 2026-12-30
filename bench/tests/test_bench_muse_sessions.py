"""Unit tests for bench/bench_muse_sessions.py."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import http.server
import io
import json
import threading
import time
import unittest

from bench import bench_muse_sessions as bms


class _MockChatHandler(http.server.BaseHTTPRequestHandler):
    """Minimal SSE /v1/chat/completions handler for offline tests."""

    requests_seen: list[tuple[str, dict]] = []
    mode: str = "normal"

    def log_message(self, format: str, *args) -> None:
        return None

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        self.__class__.requests_seen.append((self.path, body))
        if self.path != "/v1/chat/completions":
            self.send_response(404)
            self.end_headers()
            return

        if self.__class__.mode == "sse_error":
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            err = {"error": {"message": "slot overloaded"}}
            self.wfile.write(f"data: {json.dumps(err)}\n\n".encode("utf-8"))
            self.wfile.flush()
            return

        if self.__class__.mode == "truncated":
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            chunk = {"choices": [{"delta": {"content": "partial"}}]}
            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
            self.wfile.flush()
            return

        if self.__class__.mode == "reasoning_only":
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            first = {"choices": [{"delta": {"reasoning": "step 1"}}]}
            self.wfile.write(f"data: {json.dumps(first)}\n\n".encode("utf-8"))
            self.wfile.flush()
            time.sleep(0.05)
            second = {"choices": [{"delta": {"reasoning": " step 2"}}]}
            usage = {
                "choices": [],
                "usage": {
                    "prompt_tokens": 120,
                    "prompt_tokens_details": {"cached_tokens": 0},
                    "completion_tokens": 20,
                },
            }
            self.wfile.write(f"data: {json.dumps(second)}\n\n".encode("utf-8"))
            self.wfile.write(f"data: {json.dumps(usage)}\n\n".encode("utf-8"))
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            return

        turn_index = sum(1 for m in body.get("messages", []) if m.get("role") == "assistant")
        prompt_tokens = 200 + turn_index * 50
        cached_tokens = 0 if turn_index == 0 else prompt_tokens - 50
        chunks = [
            {"choices": [{"delta": {"reasoning": "Thinking... "}}]},
            {"choices": [{"delta": {"content": "Checked "}}]},
            {"choices": [{"delta": {"content": f"step {turn_index}."}}]},
            {
                "choices": [],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "prompt_tokens_details": {"cached_tokens": cached_tokens},
                    "completion_tokens": 24,
                },
            },
        ]

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for chunk in chunks:
            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


class NormalizeBaseUrlTest(unittest.TestCase):
    """Verify --base-url normalization for host-only and /v1 forms."""

    def test_adds_v1_when_missing(self) -> None:
        self.assertEqual(bms.normalize_base_url("http://127.0.0.1:8888"), "http://127.0.0.1:8888/v1")
        self.assertEqual(bms.normalize_base_url("http://127.0.0.1:8888/"), "http://127.0.0.1:8888/v1")

    def test_preserves_existing_v1_suffix(self) -> None:
        self.assertEqual(bms.normalize_base_url("http://127.0.0.1:8888/v1"), "http://127.0.0.1:8888/v1")
        self.assertEqual(bms.normalize_base_url("http://127.0.0.1:8888/v1/"), "http://127.0.0.1:8888/v1")

    def test_handles_subpath_prefix(self) -> None:
        self.assertEqual(bms.normalize_base_url("http://localhost:9000/api"), "http://localhost:9000/api/v1")
        self.assertEqual(bms.normalize_base_url("http://localhost:9000/api/v1/"), "http://localhost:9000/api/v1")

    def test_strips_whitespace(self) -> None:
        self.assertEqual(bms.normalize_base_url("  http://127.0.0.1:8888/  "), "http://127.0.0.1:8888/v1")


class PromptBuildersTest(unittest.TestCase):
    """Verify deterministic prompt and tool-output builders."""

    def test_build_shared_prefix_scales_with_target_tokens(self) -> None:
        small = bms.build_shared_prefix(50)
        large = bms.build_shared_prefix(500)
        self.assertTrue(small.startswith("System repository context:\n"))
        self.assertGreater(len(large), len(small) * 5)

    def test_build_shared_prefix_isolates_level_tags(self) -> None:
        p1 = bms.build_shared_prefix(50, level_tag="c1")
        p2 = bms.build_shared_prefix(50, level_tag="c4")
        self.assertNotEqual(p1, p2)
        self.assertTrue(p1.startswith("System repository context [c1]:\n"))

    def test_build_tool_output_includes_session_and_turn(self) -> None:
        text = bms.build_tool_output(session_id=3, turn=2, target_tokens=80)
        self.assertIn("[session=3 turn=2]", text)
        self.assertIn("src/service_3_2.ts:20:", text)
        self.assertGreaterEqual(len(text), 200)


class MockServerIntegrationTest(unittest.TestCase):
    """Verify SSE client, session runner, and level aggregation against a local stub server."""

    server: http.server.ThreadingHTTPServer
    thread: threading.Thread
    port: int

    @classmethod
    def setUpClass(cls) -> None:
        cls.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockChatHandler)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=5)

    def setUp(self) -> None:
        _MockChatHandler.requests_seen.clear()
        _MockChatHandler.mode = "normal"

    def test_post_chat_sync_measures_ttft_on_reasoning_delta(self) -> None:
        _MockChatHandler.mode = "reasoning_only"
        res = bms.post_chat_sync(
            f"http://127.0.0.1:{self.port}",
            "Muse-Glimmer-1.5",
            [{"role": "user", "content": "Think"}],
            max_tokens=32,
            temp=0.0,
        )
        self.assertEqual(res["completion_tokens"], 20)
        self.assertGreater(res["wall"] - res["ttft"], 0.03)

    def test_post_chat_sync_rejects_sse_error_and_truncated_stream(self) -> None:
        _MockChatHandler.mode = "sse_error"
        with self.assertRaises(RuntimeError):
            bms.post_chat_sync(
                f"http://127.0.0.1:{self.port}",
                "Muse-Glimmer-1.5",
                [{"role": "user", "content": "Fail"}],
                max_tokens=32,
                temp=0.0,
            )
        _MockChatHandler.mode = "truncated"
        with self.assertRaises(RuntimeError):
            bms.post_chat_sync(
                f"http://127.0.0.1:{self.port}",
                "Muse-Glimmer-1.5",
                [{"role": "user", "content": "Trunc"}],
                max_tokens=32,
                temp=0.0,
            )

    def test_post_chat_sync_accepts_base_url_with_and_without_v1(self) -> None:
        messages = [{"role": "user", "content": "Hello"}]
        for raw_url in (
            f"http://127.0.0.1:{self.port}",
            f"http://127.0.0.1:{self.port}/",
            f"http://127.0.0.1:{self.port}/v1",
            f"http://127.0.0.1:{self.port}/v1/",
        ):
            res = bms.post_chat_sync(raw_url, "Muse-Glimmer-1.5", messages, max_tokens=32, temp=0.0)
            self.assertEqual(res["text"], "Checked step 0.")
            self.assertEqual(res["prompt_tokens"], 200)
            self.assertEqual(res["cached_tokens"], 0)
            self.assertEqual(res["completion_tokens"], 24)
            self.assertGreaterEqual(res["wall"], res["ttft"])
        self.assertEqual([path for path, _ in _MockChatHandler.requests_seen], ["/v1/chat/completions"] * 4)

    def test_run_level_executes_multi_turn_sessions_and_reports_cache_hits(self) -> None:
        args = argparse.Namespace(
            base_url=f"http://127.0.0.1:{self.port}",
            model="Muse-Glimmer-1.5",
            turns=3,
            stagger=0.0,
            tool_tokens=40,
            max_tokens=32,
            temp=1.0,
            seed=7,
        )
        prefix = bms.build_shared_prefix(60)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            summary = asyncio.run(bms.run_level(args, prefix, concurrency=2, pause_samples=(0.0,)))

        self.assertEqual(len(_MockChatHandler.requests_seen), 6)
        self.assertEqual(summary["concurrency"], 2)
        self.assertEqual(summary["total_gen"], 2 * 3 * 24)
        self.assertGreater(summary["cache_pct"], 50.0)
        self.assertGreater(summary["agg_tps"], 0.0)
        self.assertGreater(summary["med_user_tps"], 0.0)
        output = buf.getvalue()
        self.assertIn("c= 2 |", output)
        self.assertIn("cache=", output)


if __name__ == "__main__":
    unittest.main()
