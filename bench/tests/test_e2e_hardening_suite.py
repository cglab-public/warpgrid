"""Unit tests for S7_LongContext in scripts/e2e_hardening_suite.py."""

from __future__ import annotations

import json
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import e2e_hardening_suite


class _MockLongContextServer:
    """Local HTTP server emulating /v1/models and /v1/chat/completions for S7 tests."""

    def __init__(
        self,
        *,
        non_stream_content: str = "WG-ALPHA-7942K WG-BETA-3819Q",
        stream_content: str = "WG-GAMMA-6154M",
        prompt_tokens: int | None = 5600,
        omit_usage: bool = False,
        omit_stream_done: bool = False,
    ) -> None:
        self.non_stream_content = non_stream_content
        self.stream_content = stream_content
        self.prompt_tokens = prompt_tokens
        self.omit_usage = omit_usage
        self.omit_stream_done = omit_stream_done
        self.requests: list[dict] = []
        self._lock = threading.Lock()
        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), self._make_handler())
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        """Return the base HTTP URL for the mock server."""
        return f"http://127.0.0.1:{self._httpd.server_address[1]}"

    def __enter__(self) -> "_MockLongContextServer":
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()

    def _make_handler(self):
        srv = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args) -> None:
                return

            def _write_json(self, code: int, payload: dict) -> None:
                body = json.dumps(payload).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                if self.path == "/v1/models":
                    self._write_json(200, {"object": "list", "data": [{"id": "mock-model"}]})
                    return
                self._write_json(404, {"error": "not found"})

            def do_POST(self) -> None:
                if self.path != "/v1/chat/completions":
                    self._write_json(404, {"error": "not found"})
                    return
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                with srv._lock:
                    srv.requests.append(payload)

                if payload.get("stream"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()
                    mid = max(1, len(srv.stream_content) // 2)
                    parts = [srv.stream_content[:mid], srv.stream_content[mid:]]
                    for part in parts:
                        if not part:
                            continue
                        chunk = {"choices": [{"delta": {"content": part}, "finish_reason": None}]}
                        self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                    final_chunk = {
                        "choices": [{"delta": {}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 5100, "completion_tokens": 8},
                    }
                    self.wfile.write(f"data: {json.dumps(final_chunk)}\n\n".encode("utf-8"))
                    if not srv.omit_stream_done:
                        self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                    return

                response = {
                    "id": "chatcmpl-mock",
                    "object": "chat.completion",
                    "created": 1700000000,
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": srv.non_stream_content},
                            "finish_reason": "stop",
                        }
                    ],
                }
                if not srv.omit_usage:
                    usage = {"completion_tokens": 12}
                    if srv.prompt_tokens is not None:
                        usage["prompt_tokens"] = srv.prompt_tokens
                    response["usage"] = usage
                self._write_json(200, response)

        return Handler


class TestNiahHaystackBuilder(unittest.TestCase):
    """Tests for deterministic NIAH haystack generation and needle placement."""

    def test_haystack_size_determinism_and_variety(self) -> None:
        """Haystack builder meets target size deterministically with varied paragraphs."""
        needles = [
            (0.10, "CRITICAL RECORD ALPHA: The obsidian vault override passkey is WG-ALPHA-7942K."),
            (0.55, "CRITICAL RECORD BETA: The meridian relay verification passkey is WG-BETA-3819Q."),
        ]
        h1 = e2e_hardening_suite.build_niah_haystack(5500, needles, seed=7001)
        h2 = e2e_hardening_suite.build_niah_haystack(5500, needles, seed=7001)
        self.assertEqual(h1, h2)

        words = h1.split()
        self.assertGreater(len(words), 4500)
        self.assertLess(len(words), 6500)

        paragraphs = [p.strip() for p in h1.split("\n\n") if p.strip()]
        self.assertGreater(len(paragraphs), 40)
        self.assertEqual(len(paragraphs), len(set(paragraphs)))

    def test_haystack_needle_depths_and_unique_passkeys(self) -> None:
        """Early and mid needles land near requested depths with unique passkeys."""
        passkey_early = "WG-ALPHA-7942K"
        passkey_mid = "WG-BETA-3819Q"
        self.assertNotEqual(passkey_early, passkey_mid)

        needle_early = f"CRITICAL RECORD ALPHA: The obsidian vault override passkey is {passkey_early}."
        needle_mid = f"CRITICAL RECORD BETA: The meridian relay verification passkey is {passkey_mid}."
        haystack = e2e_hardening_suite.build_niah_haystack(
            5500,
            [(0.10, needle_early), (0.55, needle_mid)],
            seed=7001,
        )

        self.assertEqual(haystack.count(passkey_early), 1)
        self.assertEqual(haystack.count(passkey_mid), 1)

        early_frac = haystack.index(passkey_early) / len(haystack)
        mid_frac = haystack.index(passkey_mid) / len(haystack)
        self.assertGreaterEqual(early_frac, 0.05)
        self.assertLessEqual(early_frac, 0.18)
        self.assertGreaterEqual(mid_frac, 0.45)
        self.assertLessEqual(mid_frac, 0.65)
        self.assertLess(early_frac, mid_frac)


class TestS7LongContextSuite(unittest.TestCase):
    """Tests for S7_LongContext execution, failure modes, and CLI flags."""

    def test_s7_passes_when_server_recalls_all_passkeys(self) -> None:
        """Both S7 checks pass when the server recalls exact passkeys and SSE framing is clean."""
        with _MockLongContextServer() as srv:
            runner = e2e_hardening_suite.HardeningRunner(srv.base_url, model="mock-model")
            runner.run_suite_7_long_context()

            self.assertEqual(len(srv.requests), 2)
            self.assertFalse(srv.requests[0].get("stream", False))
            self.assertEqual(srv.requests[0].get("temperature"), 0.0)
            self.assertEqual(srv.requests[0].get("max_tokens"), 128)
            self.assertEqual(srv.requests[0].get("reasoning_effort"), "low")
            self.assertTrue(srv.requests[1].get("stream"))

            prompt_0 = srv.requests[0]["messages"][0]["content"]
            prompt_1 = srv.requests[1]["messages"][0]["content"]
            self.assertGreater(len(prompt_0.split()), 4500)
            self.assertGreater(len(prompt_1.split()), 4000)

            self.assertEqual(len(runner.results), 2)
            by_id = {r["id"]: r for r in runner.results}
            self.assertEqual({r["suite"] for r in runner.results}, {"S7_LongContext"})
            self.assertTrue(by_id["niah_6k_dual_needle"]["passed"])
            self.assertTrue(by_id["niah_6k_streaming"]["passed"])

    def test_s7_fails_when_dual_needle_missing_or_corrupted(self) -> None:
        """Dual-needle check fails if either passkey is missing or corrupted."""
        for bad_content in (
            "WG-ALPHA-7942K",
            "WG-ALPHA-7942K WG-BETA-3819X",
            "WG-ALPHA-7942KX WG-BETA-3819QX",
            "WG-ALPHA-7942K-EXTRA WG-BETA-3819Q",
            "I cannot find the passkeys.",
        ):
            with self.subTest(bad_content=bad_content):
                with _MockLongContextServer(non_stream_content=bad_content) as srv:
                    runner = e2e_hardening_suite.HardeningRunner(srv.base_url, model="mock-model")
                    runner.run_suite_7_long_context()
                    by_id = {r["id"]: r for r in runner.results}
                    self.assertFalse(by_id["niah_6k_dual_needle"]["passed"])
                    self.assertTrue(by_id["niah_6k_streaming"]["passed"])

    def test_s7_fails_when_prompt_tokens_below_floor(self) -> None:
        """Dual-needle check fails when reported prompt_tokens is below the 4500 floor."""
        with _MockLongContextServer(prompt_tokens=2000) as srv:
            runner = e2e_hardening_suite.HardeningRunner(srv.base_url, model="mock-model")
            runner.run_suite_7_long_context()
            by_id = {r["id"]: r for r in runner.results}
            self.assertFalse(by_id["niah_6k_dual_needle"]["passed"])

    def test_s7_passes_when_prompt_tokens_omitted(self) -> None:
        """Dual-needle check still passes if server omits usage.prompt_tokens."""
        with _MockLongContextServer(omit_usage=True) as srv:
            runner = e2e_hardening_suite.HardeningRunner(srv.base_url, model="mock-model")
            runner.run_suite_7_long_context()
            by_id = {r["id"]: r for r in runner.results}
            self.assertTrue(by_id["niah_6k_dual_needle"]["passed"])

    def test_s7_streaming_fails_when_passkey_corrupted_or_sse_malformed(self) -> None:
        """Streaming check fails when passkey is corrupted or SSE stream omits [DONE]."""
        for bad_stream in ("WG-GAMMA-0000Z", "WG-GAMMA-6154MX"):
            with self.subTest(bad_stream=bad_stream):
                with _MockLongContextServer(stream_content=bad_stream) as srv:
                    runner = e2e_hardening_suite.HardeningRunner(srv.base_url, model="mock-model")
                    runner.run_suite_7_long_context()
                    by_id = {r["id"]: r for r in runner.results}
                    self.assertFalse(by_id["niah_6k_streaming"]["passed"])

        with _MockLongContextServer(omit_stream_done=True) as srv:
            runner = e2e_hardening_suite.HardeningRunner(srv.base_url, model="mock-model")
            runner.run_suite_7_long_context()
            by_id = {r["id"]: r for r in runner.results}
            self.assertFalse(by_id["niah_6k_streaming"]["passed"])

    def test_skip_long_context_skips_suite_cleanly(self) -> None:
        """Setting skip_long_context=True skips S7_LongContext with zero HTTP calls."""
        with _MockLongContextServer() as srv:
            runner = e2e_hardening_suite.HardeningRunner(
                srv.base_url,
                model="mock-model",
                skip_long_context=True,
            )
            runner.run_suite_7_long_context()
            self.assertEqual(len(srv.requests), 0)
            self.assertEqual(runner.results, [])

    def test_cli_flags_default_and_override(self) -> None:
        """CLI runs S7 by default with 5500 tokens and honors --skip-long-context."""
        with mock.patch.object(e2e_hardening_suite, "HardeningRunner") as mock_runner_cls:
            instance = mock_runner_cls.return_value
            instance.results = []
            instance.model = "mock-model"
            with mock.patch.object(sys, "argv", ["e2e_hardening_suite.py"]):
                with self.assertRaises(SystemExit) as ctx:
                    e2e_hardening_suite.main()
            self.assertEqual(ctx.exception.code, 0)
            _, kwargs = mock_runner_cls.call_args
            self.assertFalse(kwargs["skip_long_context"])
            self.assertEqual(kwargs["long_context_tokens"], 5500)
            instance.run_suite_7_long_context.assert_called_once_with()

        with mock.patch.object(e2e_hardening_suite, "HardeningRunner") as mock_runner_cls:
            instance = mock_runner_cls.return_value
            instance.results = []
            instance.model = "mock-model"
            with mock.patch.object(
                sys,
                "argv",
                ["e2e_hardening_suite.py", "--skip-long-context", "--long-context-tokens", "6000"],
            ):
                with self.assertRaises(SystemExit) as ctx:
                    e2e_hardening_suite.main()
            self.assertEqual(ctx.exception.code, 0)
            _, kwargs = mock_runner_cls.call_args
            self.assertTrue(kwargs["skip_long_context"])
            self.assertEqual(kwargs["long_context_tokens"], 6000)


if __name__ == "__main__":
    unittest.main()
