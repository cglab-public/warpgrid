"""Unit and E2E tests for scripts/fleet_e2e.py."""

from __future__ import annotations

import contextlib
import io
import json
import os
import stat
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import fleet_e2e


class _MockOpenAIServer:
    """Local HTTP server serving /health, /v1/models, and /v1/chat/completions."""

    def __init__(
        self,
        *,
        model_id: str = "test-model",
        include_thinking: bool = True,
        include_tool_call: bool = True,
        fail_health: bool = False,
    ) -> None:
        self.model_id = model_id
        self.include_thinking = include_thinking
        self.include_tool_call = include_tool_call
        self.fail_health = fail_health
        self.requests: list[dict] = []
        self._lock = threading.Lock()
        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), self._make_handler())
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    @property
    def port(self) -> int:
        return int(self._httpd.server_address[1])

    def __enter__(self) -> "_MockOpenAIServer":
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
                if self.path == "/health":
                    if srv.fail_health:
                        self._write_json(503, {"status": "error"})
                        return
                    self._write_json(200, {"status": "ok"})
                    return
                if self.path == "/v1/models":
                    self._write_json(200, {"data": [{"id": srv.model_id}]})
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

                if payload.get("tools"):
                    if srv.include_tool_call:
                        message = {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "get_weather",
                                        "arguments": json.dumps({"location": "Melbourne"}),
                                    },
                                }
                            ],
                        }
                    else:
                        message = {"role": "assistant", "content": "No tool call emitted."}
                    self._write_json(200, {"choices": [{"message": message, "finish_reason": "tool_calls"}]})
                    return

                chat_kwargs = payload.get("chat_template_kwargs") or {}
                if chat_kwargs.get("enable_thinking"):
                    if srv.include_thinking:
                        message = {
                            "role": "assistant",
                            "reasoning_content": "17 * 20 = 340, 17 * 3 = 51, 340 + 51 = 391.",
                            "content": "391",
                        }
                    else:
                        message = {"role": "assistant", "content": "391"}
                    self._write_json(200, {"choices": [{"message": message, "finish_reason": "stop"}]})
                    return

                self._write_json(
                    200,
                    {"choices": [{"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}]},
                )

        return Handler


def _write_stub_pr_check(
    directory: Path,
    *,
    decode_tps: float = 120.5,
    prefill_tps: float = 1850.0,
    passed: bool = True,
    quality_status: str = "pass",
) -> Path:
    """Create a fast stub pr_check script that emits a valid pr_check JSON report."""
    script_path = directory / "stub_pr_check.py"
    script_path.write_text(
        textwrap.dedent(
            f"""\
            import argparse
            import json
            from pathlib import Path

            parser = argparse.ArgumentParser()
            parser.add_argument("--url", required=True)
            parser.add_argument("--profile", default="quick")
            parser.add_argument("--label", default="")
            parser.add_argument("--model", default="stub-model")
            parser.add_argument("--out", required=True)
            args, _ = parser.parse_known_args()

            report = {{
                "schema": 1,
                "kind": "pr_check",
                "model": args.model or "stub-model",
                "profile": args.profile,
                "passed": {passed!r},
                "throughput": [
                    {{
                        "id": "p512_d128",
                        "concurrency": 1,
                        "decode_tok_s": {{"p50": {decode_tps!r}, "mean": {decode_tps!r}, "min": {decode_tps!r}}},
                        "prefill_tok_s": {{"p50": {prefill_tps!r}, "mean": {prefill_tps!r}, "min": {prefill_tps!r}}},
                        "ttft_ms": {{"p50": 12.0}},
                        "passed": {passed!r},
                    }}
                ],
                "quality": [
                    {{"id": "streaming_parity", "status": {quality_status!r}, "details": "ok"}},
                    {{"id": "stop_sequences", "status": {quality_status!r}, "details": "ok"}},
                ],
            }}
            Path(args.out).write_text(json.dumps(report), encoding="utf-8")
            raise SystemExit(0 if {passed!r} else 1)
            """
        ),
        encoding="utf-8",
    )
    return script_path


def _write_fake_warpgrid_launcher(directory: Path, pid_file: Path) -> Path:
    """Create an executable script that mimics warpgrid serving /health and /v1/models."""
    launcher = directory / "fake_warpgrid.py"
    launcher.write_text(
        textwrap.dedent(
            f"""\
            #!/usr/bin/env python3
            import argparse
            import json
            import os
            import signal
            import sys
            from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
            from pathlib import Path

            parser = argparse.ArgumentParser()
            parser.add_argument("--model", default="")
            parser.add_argument("--port", type=int, required=True)
            args, _ = parser.parse_known_args()

            Path({str(pid_file)!r}).write_text(str(os.getpid()), encoding="utf-8")

            class Handler(BaseHTTPRequestHandler):
                def log_message(self, *a):
                    return

                def do_GET(self):
                    if self.path == "/health":
                        body = json.dumps({{"status": "ok"}}).encode()
                    elif self.path == "/v1/models":
                        body = json.dumps({{"data": [{{"id": "local-spawned-model"}}]}}).encode()
                    else:
                        self.send_response(404)
                        self.end_headers()
                        return
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)

            httpd = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)

            def _stop(signum, frame):
                raise SystemExit(0)

            signal.signal(signal.SIGTERM, _stop)
            httpd.serve_forever()
            """
        ),
        encoding="utf-8",
    )
    launcher.chmod(launcher.stat().st_mode | stat.S_IXUSR)
    return launcher


def _find_free_port() -> int:
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class TestFleetE2EManifest(unittest.TestCase):
    """Tests for TOML manifest loading, validation, and filtering."""

    def test_example_manifest_loads_cleanly_without_private_data(self) -> None:
        example_path = REPO_ROOT / "configs" / "fleet_e2e.example.toml"
        self.assertTrue(example_path.is_file(), "configs/fleet_e2e.example.toml must exist")
        raw_text = example_path.read_text(encoding="utf-8")
        self.assertNotIn("192.168.", raw_text)
        self.assertNotIn("100.", raw_text)
        self.assertNotIn("/Users/daniel", raw_text)

        manifest = fleet_e2e.load_manifest(example_path)
        self.assertEqual(manifest.defaults.profile, "quick")
        self.assertEqual(manifest.defaults.startup_timeout_s, 180.0)
        self.assertEqual(manifest.defaults.pr_check, "bench/pr_check.py")
        self.assertFalse(manifest.defaults.output_dir.startswith("bench/results"))
        self.assertNotIn("--ctx", raw_text)
        self.assertGreaterEqual(len(manifest.targets), 3)
        for target in manifest.targets:
            self.assertGreaterEqual(len(target.configs), 1)

    def test_validation_rejects_invalid_manifests(self) -> None:
        bad_cases = [
            ("no_targets", "[defaults]\nprofile = 'quick'\n"),
            (
                "duplicate_target",
                textwrap.dedent(
                    """\
                    [[targets]]
                    name = "box-a"
                    host = "127.0.0.1"
                    attach = true
                    [[targets.configs]]
                    name = "k0"

                    [[targets]]
                    name = "box-a"
                    host = "127.0.0.1"
                    attach = true
                    [[targets.configs]]
                    name = "k0"
                    """
                ),
            ),
            (
                "duplicate_config",
                textwrap.dedent(
                    """\
                    [[targets]]
                    name = "box-a"
                    host = "127.0.0.1"
                    attach = true
                    [[targets.configs]]
                    name = "k0"
                    [[targets.configs]]
                    name = "k0"
                    """
                ),
            ),
            (
                "missing_binary_when_not_attach",
                textwrap.dedent(
                    """\
                    [[targets]]
                    name = "box-a"
                    host = "127.0.0.1"
                    attach = false
                    model = "/path/to/model"
                    [[targets.configs]]
                    name = "k0"
                    """
                ),
            ),
            (
                "invalid_port",
                textwrap.dedent(
                    """\
                    [[targets]]
                    name = "box-a"
                    host = "127.0.0.1"
                    port = 70000
                    attach = true
                    [[targets.configs]]
                    name = "k0"
                    """
                ),
            ),
            (
                "negative_min_decode_tps",
                textwrap.dedent(
                    """\
                    [[targets]]
                    name = "box-a"
                    host = "127.0.0.1"
                    attach = true
                    [[targets.configs]]
                    name = "k0"
                    min_decode_tps = -5.0
                    """
                ),
            ),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            for case_name, content in bad_cases:
                with self.subTest(case=case_name):
                    path = Path(tmp) / f"{case_name}.toml"
                    path.write_text(content, encoding="utf-8")
                    with self.assertRaises(fleet_e2e.ManifestError):
                        fleet_e2e.load_manifest(path)

    def test_select_cells_filtering_and_unknown_errors(self) -> None:
        toml_text = textwrap.dedent(
            """\
            [[targets]]
            name = "m5max"
            host = "127.0.0.1"
            attach = true
            [[targets.configs]]
            name = "k0"
            [[targets.configs]]
            name = "mtp-k3"

            [[targets]]
            name = "spark"
            host = "spark-box"
            attach = true
            [[targets.configs]]
            name = "k0"
            [[targets.configs]]
            name = "dflash2"
            """
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "m.toml"
            path.write_text(toml_text, encoding="utf-8")
            manifest = fleet_e2e.load_manifest(path)

            all_cells = fleet_e2e.select_cells(manifest)
            self.assertEqual(len(all_cells), 4)

            filtered = fleet_e2e.select_cells(manifest, target_names=["spark"], config_names=["dflash2"])
            self.assertEqual([(c.target.name, c.config.name) for c in filtered], [("spark", "dflash2")])

            with self.assertRaises(fleet_e2e.ManifestError):
                fleet_e2e.select_cells(manifest, target_names=["nonexistent"])

            with self.assertRaises(fleet_e2e.ManifestError):
                fleet_e2e.select_cells(manifest, target_names=["m5max"], config_names=["dflash2"])

            with self.assertRaises(fleet_e2e.ManifestError):
                fleet_e2e.select_cells(manifest, config_names=["k0", "misspelled-config"])


class TestFleetE2EExecution(unittest.TestCase):
    """Tests for dry-run, scheduling concurrency, attach mode, lifecycle, and reporting."""

    def test_dry_run_writes_json_and_md_and_exits_zero(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            json_out = tmp_path / "out.json"
            md_out = tmp_path / "out.md"
            example = REPO_ROOT / "configs" / "fleet_e2e.example.toml"

            with contextlib.redirect_stdout(io.StringIO()):
                rc = fleet_e2e.main(
                    [
                        "--manifest",
                        str(example),
                        "--dry-run",
                        "--json-out",
                        str(json_out),
                        "--md-out",
                        str(md_out),
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertTrue(json_out.is_file())
            self.assertTrue(md_out.is_file())

            report = json.loads(json_out.read_text(encoding="utf-8"))
            self.assertTrue(report["dry_run"])
            self.assertTrue(report["passed"])
            self.assertGreaterEqual(report["summary"]["total"], 3)

            md_text = md_out.read_text(encoding="utf-8")
            self.assertIn("| Target | Config | Model | Status | Decode c=1 (tok/s) | Prefill (tok/s) | Quality Checks | Duration |", md_text)

    def test_parallel_across_hosts_and_sequential_per_host(self) -> None:
        toml_text = textwrap.dedent(
            """\
            [[targets]]
            name = "host-a"
            host = "box-a.example"
            attach = true
            [[targets.configs]]
            name = "cfg-1"
            [[targets.configs]]
            name = "cfg-2"

            [[targets]]
            name = "host-b"
            host = "box-b.example"
            attach = true
            [[targets.configs]]
            name = "cfg-1"
            [[targets.configs]]
            name = "cfg-2"
            """
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "parallel.toml"
            path.write_text(toml_text, encoding="utf-8")
            manifest = fleet_e2e.load_manifest(path)
            cells = fleet_e2e.select_cells(manifest)

            lock = threading.Lock()
            active_per_host: dict[str, int] = {}
            max_per_host: dict[str, int] = {}
            active_global = 0
            max_global = 0
            order_per_host: dict[str, list[str]] = {}
            both_started = threading.Barrier(2, timeout=5.0)
            first_seen_hosts: set[str] = set()

            def fake_execute(cell: fleet_e2e.Cell, defaults: fleet_e2e.Defaults, *, force_attach: bool, output_dir: Path) -> fleet_e2e.CellResult:
                nonlocal active_global, max_global
                hkey = fleet_e2e.host_group_key(cell.target)
                should_barrier = False
                with lock:
                    active_per_host[hkey] = active_per_host.get(hkey, 0) + 1
                    max_per_host[hkey] = max(max_per_host.get(hkey, 0), active_per_host[hkey])
                    active_global += 1
                    max_global = max(max_global, active_global)
                    order_per_host.setdefault(hkey, []).append(cell.config.name)
                    if hkey not in first_seen_hosts:
                        first_seen_hosts.add(hkey)
                        should_barrier = True
                try:
                    if should_barrier:
                        both_started.wait()
                    time.sleep(0.03)
                    return fleet_e2e.CellResult(
                        target=cell.target.name,
                        config=cell.config.name,
                        model="mock-model",
                        status="PASS",
                        decode_c1_tps=100.0,
                        prefill_tps=1000.0,
                        quality_summary="2/2 pass",
                        duration_s=0.03,
                    )
                finally:
                    with lock:
                        active_per_host[hkey] -= 1
                        active_global -= 1

            with mock.patch.object(fleet_e2e, "execute_cell", side_effect=fake_execute):
                results = fleet_e2e.run_fleet(cells, manifest.defaults, force_attach=False, output_dir=Path(tmp))

            self.assertEqual(max_global, 2, "Distinct hosts must run in parallel")
            for hkey, peak in max_per_host.items():
                self.assertEqual(peak, 1, f"Host {hkey} must never run more than 1 config concurrently")
            self.assertEqual(order_per_host["box-a.example"], ["cfg-1", "cfg-2"])
            self.assertEqual(order_per_host["box-b.example"], ["cfg-1", "cfg-2"])
            self.assertEqual(
                [(r.target, r.config) for r in results],
                [("host-a", "cfg-1"), ("host-a", "cfg-2"), ("host-b", "cfg-1"), ("host-b", "cfg-2")],
            )

    def test_attach_mode_mock_server_e2e_pass_and_probes(self) -> None:
        with _MockOpenAIServer(model_id="qwen4-test", include_thinking=True, include_tool_call=True) as srv:
            with tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                stub = _write_stub_pr_check(tmp_path, decode_tps=95.4, prefill_tps=1420.0, passed=True)
                manifest_path = tmp_path / "attach.toml"
                manifest_path.write_text(
                    textwrap.dedent(
                        f"""\
                        [defaults]
                        profile = "quick"
                        startup_timeout_s = 10
                        pr_check = {str(stub)!r}
                        output_dir = {str(tmp_path / "results")!r}

                        [[targets]]
                        name = "local-dogfood"
                        host = "127.0.0.1"
                        port = {srv.port}
                        attach = true

                        [[targets.configs]]
                        name = "live"
                        thinking = true
                        tool_check = true
                        min_decode_tps = 80.0
                        """
                    ),
                    encoding="utf-8",
                )
                json_out = tmp_path / "report.json"
                md_out = tmp_path / "report.md"

                with contextlib.redirect_stdout(io.StringIO()):
                    rc = fleet_e2e.main(
                        [
                            "--manifest",
                            str(manifest_path),
                            "--json-out",
                            str(json_out),
                            "--md-out",
                            str(md_out),
                        ]
                    )
                self.assertEqual(rc, 0)
                report = json.loads(json_out.read_text(encoding="utf-8"))
                self.assertTrue(report["passed"])
                cell = report["results"][0]
                self.assertEqual(cell["status"], "PASS")
                self.assertEqual(cell["model"], "qwen4-test")
                self.assertAlmostEqual(cell["decode_c1_tps"], 95.4, places=1)
                self.assertAlmostEqual(cell["prefill_tps"], 1420.0, places=1)
                self.assertIn("thinking:PASS", cell["quality_summary"])
                self.assertIn("tool_check:PASS", cell["quality_summary"])

                md_text = md_out.read_text(encoding="utf-8")
                self.assertIn("| local-dogfood | live | qwen4-test | **PASS** | 95.4 | 1420.0 |", md_text)

    def test_failure_propagation_min_decode_and_probe_failures(self) -> None:
        with _MockOpenAIServer(model_id="qwen4-test", include_thinking=False, include_tool_call=False) as srv:
            with tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                stub = _write_stub_pr_check(tmp_path, decode_tps=45.0, prefill_tps=900.0, passed=True)
                manifest_path = tmp_path / "fail.toml"
                manifest_path.write_text(
                    textwrap.dedent(
                        f"""\
                        [defaults]
                        profile = "quick"
                        startup_timeout_s = 10
                        pr_check = {str(stub)!r}
                        output_dir = {str(tmp_path / "results")!r}

                        [[targets]]
                        name = "local-fail"
                        host = "127.0.0.1"
                        port = {srv.port}
                        attach = false
                        binary = "/nonexistent/warpgrid"
                        model = "/nonexistent/model"

                        [[targets.configs]]
                        name = "floor-miss"
                        min_decode_tps = 60.0

                        [[targets.configs]]
                        name = "probe-miss"
                        thinking = true
                        tool_check = true
                        """
                    ),
                    encoding="utf-8",
                )
                json_out = tmp_path / "report.json"

                with contextlib.redirect_stdout(io.StringIO()):
                    rc = fleet_e2e.main(
                        [
                            "--manifest",
                            str(manifest_path),
                            "--attach",
                            "--json-out",
                            str(json_out),
                        ]
                    )
                self.assertEqual(rc, 1)
                report = json.loads(json_out.read_text(encoding="utf-8"))
                self.assertFalse(report["passed"])
                self.assertEqual(report["summary"]["failed"], 2)
                self.assertEqual(report["results"][0]["status"], "FAIL")
                self.assertIn("min_decode_tps", " ".join(report["results"][0]["errors"]))
                self.assertEqual(report["results"][1]["status"], "FAIL")
                self.assertIn("thinking:FAIL", report["results"][1]["quality_summary"])
                self.assertIn("tool_check:FAIL", report["results"][1]["quality_summary"])

    def test_attach_false_local_lifecycle_cleans_up_pid_on_pass_and_fail(self) -> None:
        for pr_passed, expected_rc in ((True, 0), (False, 1)):
            with self.subTest(pr_passed=pr_passed):
                with tempfile.TemporaryDirectory() as tmp:
                    tmp_path = Path(tmp)
                    pid_file = tmp_path / "server.pid"
                    launcher = _write_fake_warpgrid_launcher(tmp_path, pid_file)
                    stub = _write_stub_pr_check(tmp_path, decode_tps=110.0, prefill_tps=2000.0, passed=pr_passed)
                    port = _find_free_port()
                    manifest_path = tmp_path / "local.toml"
                    manifest_path.write_text(
                        textwrap.dedent(
                            f"""\
                            [defaults]
                            profile = "quick"
                            startup_timeout_s = 15
                            pr_check = {str(stub)!r}
                            output_dir = {str(tmp_path / "results")!r}

                            [[targets]]
                            name = "local-spawn"
                            host = "127.0.0.1"
                            port = {port}
                            attach = false
                            binary = {str(launcher)!r}
                            model = "/tmp/fake-model"

                            [[targets.configs]]
                            name = "k0"
                            args = ["--extra-flag"]
                            """
                        ),
                        encoding="utf-8",
                    )

                    with contextlib.redirect_stdout(io.StringIO()):
                        rc = fleet_e2e.main(["--manifest", str(manifest_path)])
                    self.assertEqual(rc, expected_rc)
                    self.assertTrue(pid_file.is_file(), "Server launcher must have started")
                    spawned_pid = int(pid_file.read_text(encoding="utf-8").strip())
                    alive = True
                    for _ in range(20):
                        try:
                            os.kill(spawned_pid, 0)
                            time.sleep(0.05)
                        except ProcessLookupError:
                            alive = False
                            break
                    self.assertFalse(alive, f"Spawned server PID {spawned_pid} must be terminated in finally")

    def test_remote_ssh_launch_and_stop_commands(self) -> None:
        target = fleet_e2e.TargetConfig(
            name="spark-cuda",
            host="10.0.0.5",
            port=8080,
            ssh_host="spark-host",
            ssh_user="operator",
            ssh_key="/path/to/id_ed25519",
            binary="/opt/warpgrid/warpgrid",
            model="/models/qwen4",
            model_id=None,
            attach=False,
            configs=(fleet_e2e.RunConfig(name="dflash2", args=("--dflash2", "/models/draft")),),
        )
        recorded_cmds: list[list[str]] = []

        def fake_run(cmd, **kwargs):
            recorded_cmds.append(list(cmd))
            if len(recorded_cmds) == 1:
                return subprocess.CompletedProcess(cmd, 0, stdout="43210\n", stderr="")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        with mock.patch("subprocess.run", side_effect=fake_run):
            handle = fleet_e2e.start_remote_server(target, target.configs[0], remote_log="/tmp/fleet_test.log")
            self.assertEqual(handle.remote_pid, 43210)
            fleet_e2e.stop_server(handle)

        self.assertEqual(len(recorded_cmds), 2)
        launch_cmd = recorded_cmds[0]
        self.assertEqual(launch_cmd[0], "ssh")
        self.assertIn("-i", launch_cmd)
        self.assertIn("/path/to/id_ed25519", launch_cmd)
        self.assertIn("operator@spark-host", launch_cmd)
        self.assertIn("nohup", launch_cmd[-1])
        self.assertIn("--host 0.0.0.0", launch_cmd[-1])
        self.assertIn("--dflash2", launch_cmd[-1])
        self.assertIn("echo $!", launch_cmd[-1])

        stop_cmd = recorded_cmds[1]
        self.assertEqual(stop_cmd[0], "ssh")
        self.assertIn("43210", stop_cmd[-1])

    def test_remote_cleanup_failure_poisons_host_and_aborts_subsequent_cells(self) -> None:
        toml_text = textwrap.dedent(
            """\
            [[targets]]
            name = "spark-cuda"
            host = "spark-box"
            attach = true
            [[targets.configs]]
            name = "cfg-1"
            [[targets.configs]]
            name = "cfg-2"
            """
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "poison.toml"
            path.write_text(toml_text, encoding="utf-8")
            manifest = fleet_e2e.load_manifest(path)
            cells = fleet_e2e.select_cells(manifest)
            executed: list[str] = []

            def fake_execute(cell, defaults, *, force_attach, output_dir):
                executed.append(cell.config.name)
                return fleet_e2e.CellResult(
                    target=cell.target.name,
                    config=cell.config.name,
                    model="mock",
                    status="FAIL",
                    decode_c1_tps=100.0,
                    prefill_tps=1000.0,
                    quality_summary="pr_check:2/2",
                    duration_s=0.1,
                    errors=["remote shutdown unconfirmed"],
                    cleanup_failed=True,
                )

            with mock.patch.object(fleet_e2e, "execute_cell", side_effect=fake_execute):
                results = fleet_e2e.run_fleet(cells, manifest.defaults, force_attach=False, output_dir=Path(tmp))

            self.assertEqual(executed, ["cfg-1"])
            self.assertEqual(results[0].status, "FAIL")
            self.assertEqual(results[1].status, "FAIL")
            self.assertIn("aborted", results[1].errors[0])

    def test_stop_server_raises_on_remote_ssh_failure(self) -> None:
        target = fleet_e2e.TargetConfig(
            name="spark-cuda",
            host="spark-box",
            port=8080,
            ssh_host="spark-box",
            attach=False,
            binary="/opt/warpgrid",
            model="/models/qwen4",
            configs=(fleet_e2e.RunConfig(name="k0"),),
        )
        handle = fleet_e2e.ServerHandle(target=target, remote_pid=99999)
        with mock.patch("subprocess.run", return_value=subprocess.CompletedProcess(["ssh"], 1, stdout="", stderr="refused")):
            with self.assertRaises(fleet_e2e.FleetExecutionError):
                fleet_e2e.stop_server(handle)

    def test_sanitized_target_names_do_not_collide_on_report_filenames(self) -> None:
        with _MockOpenAIServer(model_id="m1") as srv1, _MockOpenAIServer(model_id="m2") as srv2:
            with tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                stub = _write_stub_pr_check(tmp_path, decode_tps=100.0, prefill_tps=1000.0, passed=True)
                manifest_path = tmp_path / "collide.toml"
                manifest_path.write_text(
                    textwrap.dedent(
                        f"""\
                        [defaults]
                        pr_check = {str(stub)!r}
                        output_dir = {str(tmp_path / "out")!r}

                        [[targets]]
                        name = "gpu/a"
                        host = "127.0.0.1"
                        port = {srv1.port}
                        attach = true
                        [[targets.configs]]
                        name = "k0"

                        [[targets]]
                        name = "gpu_a"
                        host = "127.0.0.1"
                        port = {srv2.port}
                        attach = true
                        [[targets.configs]]
                        name = "k0"
                        """
                    ),
                    encoding="utf-8",
                )
                manifest = fleet_e2e.load_manifest(manifest_path)
                cells = fleet_e2e.select_cells(manifest)
                results = fleet_e2e.run_fleet(cells, manifest.defaults, force_attach=False, output_dir=tmp_path / "out")
                self.assertEqual(len(results), 2)
                self.assertNotEqual(results[0].pr_check_report, results[1].pr_check_report)
                self.assertEqual(results[0].model, "m1")
                self.assertEqual(results[1].model, "m2")


if __name__ == "__main__":
    unittest.main()
