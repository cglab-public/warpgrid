"""TOML-driven multi-box E2E release-gate runner for WarpGrid.

Runs selected (target, config) cells in parallel across distinct hosts and
sequentially per host so two configurations never collide on the same GPU.
Zero third-party dependencies (Python 3.11+ standard library only).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import time
import tomllib
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
VALID_PROFILES = ("quick", "full", "edge")
LOCAL_HOST_ALIASES = frozenset({"local", "localhost", "127.0.0.1", "::1"})


class ManifestError(ValueError):
    """Raised when a fleet E2E TOML manifest or CLI filter is invalid."""


class FleetExecutionError(RuntimeError):
    """Raised when a server launch, health check, or probe fails."""


@dataclass(frozen=True)
class Defaults:
    """Top-level [defaults] configuration from the TOML manifest."""

    profile: str = "quick"
    startup_timeout_s: float = 180.0
    pr_check: str = "bench/pr_check.py"
    output_dir: str = "bench/fleet_e2e_results"
    poll_interval_s: float = 1.0
    request_timeout_s: float = 120.0
    shutdown_timeout_s: float = 15.0
    pr_check_timeout_s: float = 1800.0


@dataclass(frozen=True)
class RunConfig:
    """One [[targets.configs]] entry."""

    name: str
    args: tuple[str, ...] = ()
    profile: str | None = None
    thinking: bool = False
    tool_check: bool = False
    min_decode_tps: float | None = None


@dataclass(frozen=True)
class TargetConfig:
    """One [[targets]] entry."""

    name: str
    host: str
    port: int = 8080
    ssh_host: str | None = None
    ssh_user: str | None = None
    ssh_key: str | None = None
    binary: str | None = None
    model: str | None = None
    model_id: str | None = None
    attach: bool = False
    configs: tuple[RunConfig, ...] = ()


@dataclass(frozen=True)
class Manifest:
    """Parsed fleet E2E manifest."""

    defaults: Defaults
    targets: tuple[TargetConfig, ...]


@dataclass(frozen=True)
class Cell:
    """A single (target, config) execution unit in manifest order."""

    index: int
    target: TargetConfig
    config: RunConfig


@dataclass
class ServerHandle:
    """Tracks a spawned local or remote warpgrid server process."""

    target: TargetConfig
    local_proc: subprocess.Popen[Any] | None = None
    remote_pid: int | None = None
    log_handle: Any = None
    remote_log: str | None = None


@dataclass
class CellResult:
    """Outcome and metrics for a single (target, config) cell."""

    target: str
    config: str
    model: str
    status: str
    decode_c1_tps: float | None
    prefill_tps: float | None
    quality_summary: str
    duration_s: float
    errors: list[str] = field(default_factory=list)
    endpoint_url: str = ""
    attach: bool = False
    command: list[str] = field(default_factory=list)
    pr_check_report: str | None = None
    cleanup_failed: bool = False


def _require_non_empty_str(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ManifestError(f"{field_name} must be a non-empty string")
    return value.strip()


def _optional_non_empty_str(value: Any, field_name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ManifestError(f"{field_name} must be a non-empty string when provided")
    return value.strip()


def _positive_float(value: Any, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or float(value) <= 0:
        raise ManifestError(f"{field_name} must be a positive number")
    return float(value)


def _non_negative_float(value: Any, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or float(value) < 0:
        raise ManifestError(f"{field_name} must be a non-negative number")
    return float(value)


def _parse_defaults(raw: dict[str, Any]) -> Defaults:
    if not isinstance(raw, dict):
        raise ManifestError("[defaults] must be a TOML table")
    profile = _require_non_empty_str(raw.get("profile", "quick"), "defaults.profile")
    if profile not in VALID_PROFILES:
        raise ManifestError(f"defaults.profile must be one of {VALID_PROFILES}, got {profile!r}")
    return Defaults(
        profile=profile,
        startup_timeout_s=_positive_float(raw.get("startup_timeout_s", 180.0), "defaults.startup_timeout_s"),
        pr_check=_require_non_empty_str(raw.get("pr_check", "bench/pr_check.py"), "defaults.pr_check"),
        output_dir=_require_non_empty_str(raw.get("output_dir", "bench/fleet_e2e_results"), "defaults.output_dir"),
        poll_interval_s=_positive_float(raw.get("poll_interval_s", 1.0), "defaults.poll_interval_s"),
        request_timeout_s=_positive_float(raw.get("request_timeout_s", 120.0), "defaults.request_timeout_s"),
        shutdown_timeout_s=_positive_float(raw.get("shutdown_timeout_s", 15.0), "defaults.shutdown_timeout_s"),
        pr_check_timeout_s=_positive_float(raw.get("pr_check_timeout_s", 1800.0), "defaults.pr_check_timeout_s"),
    )


def _parse_config(raw: Any, target_name: str) -> RunConfig:
    if not isinstance(raw, dict):
        raise ManifestError(f"target {target_name!r}: each config must be a TOML table")
    name = _require_non_empty_str(raw.get("name"), f"target {target_name!r} config.name")
    raw_args = raw.get("args", [])
    if not isinstance(raw_args, list) or not all(isinstance(a, str) for a in raw_args):
        raise ManifestError(f"target {target_name!r} config {name!r}: args must be a list of strings")
    profile = _optional_non_empty_str(raw.get("profile"), f"target {target_name!r} config {name!r}.profile")
    if profile is not None and profile not in VALID_PROFILES:
        raise ManifestError(f"target {target_name!r} config {name!r}: profile must be one of {VALID_PROFILES}")
    thinking = raw.get("thinking", False)
    if not isinstance(thinking, bool):
        raise ManifestError(f"target {target_name!r} config {name!r}: thinking must be a boolean")
    tool_check = raw.get("tool_check", False)
    if not isinstance(tool_check, bool):
        raise ManifestError(f"target {target_name!r} config {name!r}: tool_check must be a boolean")
    raw_min_tps = raw.get("min_decode_tps")
    min_decode_tps = (
        _non_negative_float(raw_min_tps, f"target {target_name!r} config {name!r}.min_decode_tps")
        if raw_min_tps is not None
        else None
    )
    return RunConfig(
        name=name,
        args=tuple(raw_args),
        profile=profile,
        thinking=thinking,
        tool_check=tool_check,
        min_decode_tps=min_decode_tps,
    )


def _parse_target(raw: Any, *, force_attach: bool = False) -> TargetConfig:
    if not isinstance(raw, dict):
        raise ManifestError("each [[targets]] entry must be a TOML table")
    name = _require_non_empty_str(raw.get("name"), "target.name")
    host = _require_non_empty_str(raw.get("host"), f"target {name!r}.host")
    port = raw.get("port", 8080)
    if isinstance(port, bool) or not isinstance(port, int) or not (1 <= port <= 65535):
        raise ManifestError(f"target {name!r}.port must be an integer between 1 and 65535")
    attach = raw.get("attach", False)
    if not isinstance(attach, bool):
        raise ManifestError(f"target {name!r}.attach must be a boolean")

    ssh_host = _optional_non_empty_str(raw.get("ssh_host"), f"target {name!r}.ssh_host")
    ssh_user = _optional_non_empty_str(raw.get("ssh_user"), f"target {name!r}.ssh_user")
    ssh_key = _optional_non_empty_str(raw.get("ssh_key"), f"target {name!r}.ssh_key")
    binary = _optional_non_empty_str(raw.get("binary"), f"target {name!r}.binary")
    model = _optional_non_empty_str(raw.get("model"), f"target {name!r}.model")
    model_id = _optional_non_empty_str(raw.get("model_id"), f"target {name!r}.model_id")

    if not attach and not force_attach:
        if not binary:
            raise ManifestError(f"target {name!r}: binary is required when attach=false")
        if not model:
            raise ManifestError(f"target {name!r}: model is required when attach=false")

    raw_configs = raw.get("configs")
    if not isinstance(raw_configs, list) or not raw_configs:
        raise ManifestError(f"target {name!r}: must define at least one [[targets.configs]] entry")

    configs: list[RunConfig] = []
    seen_configs: set[str] = set()
    for item in raw_configs:
        cfg = _parse_config(item, name)
        if cfg.name in seen_configs:
            raise ManifestError(f"target {name!r}: duplicate config name {cfg.name!r}")
        seen_configs.add(cfg.name)
        configs.append(cfg)

    return TargetConfig(
        name=name,
        host=host,
        port=port,
        ssh_host=ssh_host,
        ssh_user=ssh_user,
        ssh_key=ssh_key,
        binary=binary,
        model=model,
        model_id=model_id,
        attach=attach,
        configs=tuple(configs),
    )


def load_manifest(path: str | Path, *, force_attach: bool = False) -> Manifest:
    """Load and validate a fleet E2E TOML manifest."""
    manifest_path = Path(path)
    try:
        raw_bytes = manifest_path.read_bytes()
    except OSError as exc:
        raise ManifestError(f"failed to read manifest {manifest_path}: {exc}") from exc

    try:
        data = tomllib.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        raise ManifestError(f"invalid TOML in {manifest_path}: {exc}") from exc

    defaults = _parse_defaults(data.get("defaults", {}))
    raw_targets = data.get("targets")
    if not isinstance(raw_targets, list) or not raw_targets:
        raise ManifestError("manifest must define at least one [[targets]] entry")

    targets: list[TargetConfig] = []
    seen_targets: set[str] = set()
    for item in raw_targets:
        target = _parse_target(item, force_attach=force_attach)
        if target.name in seen_targets:
            raise ManifestError(f"duplicate target name {target.name!r}")
        seen_targets.add(target.name)
        targets.append(target)

    return Manifest(defaults=defaults, targets=tuple(targets))


def select_cells(
    manifest: Manifest,
    *,
    target_names: list[str] | None = None,
    config_names: list[str] | None = None,
) -> list[Cell]:
    """Filter manifest targets and configs into an ordered list of execution cells."""
    available_targets = {t.name for t in manifest.targets}
    target_filter: set[str] | None = None
    if target_names:
        unknown = [name for name in target_names if name not in available_targets]
        if unknown:
            raise ManifestError(f"unknown target(s): {', '.join(unknown)}")
        target_filter = set(target_names)

    selected_targets = [
        t for t in manifest.targets if target_filter is None or t.name in target_filter
    ]
    config_filter: set[str] | None = None
    if config_names:
        available_configs = {cfg.name for t in selected_targets for cfg in t.configs}
        unknown_configs = [name for name in config_names if name not in available_configs]
        if unknown_configs:
            raise ManifestError(f"unknown config(s): {', '.join(unknown_configs)}")
        config_filter = set(config_names)

    cells: list[Cell] = []
    idx = 0
    for target in selected_targets:
        for config in target.configs:
            if config_filter is not None and config.name not in config_filter:
                continue
            cells.append(Cell(index=idx, target=target, config=config))
            idx += 1

    if not cells:
        raise ManifestError("no (target, config) cells matched the provided filters")
    return cells


def is_local_target(target: TargetConfig) -> bool:
    """Return True if the target runs on the local machine."""
    return target.ssh_host is None and target.host.lower() in LOCAL_HOST_ALIASES


def host_group_key(target: TargetConfig) -> str:
    """Normalize a target into its physical host scheduling key."""
    if is_local_target(target):
        return "local"
    return (target.ssh_host or target.host).strip().lower()


def connect_host(target: TargetConfig) -> str:
    """Return the HTTP host used to connect to the target's WarpGrid server."""
    if target.host.lower() == "local":
        return "127.0.0.1"
    return target.host


def base_url(target: TargetConfig) -> str:
    """Return the base HTTP URL (without trailing /v1) for a target."""
    host = connect_host(target)
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    return f"http://{host}:{target.port}"


def build_server_command(target: TargetConfig, config: RunConfig) -> list[str]:
    """Construct the warpgrid CLI invocation for a (target, config) pair."""
    if not target.binary:
        raise FleetExecutionError(f"target {target.name!r}: missing binary path")
    cmd = [target.binary]
    args_list = list(config.args)
    if target.model and "--model" not in args_list:
        cmd.extend(["--model", target.model])
    if not is_local_target(target) and "--host" not in args_list:
        cmd.extend(["--host", "0.0.0.0"])
    if "--port" not in args_list:
        cmd.extend(["--port", str(target.port)])
    cmd.extend(args_list)
    return cmd


def _build_ssh_prefix(target: TargetConfig) -> list[str]:
    remote = target.ssh_host or target.host
    destination = f"{target.ssh_user}@{remote}" if target.ssh_user else remote
    prefix = [
        "ssh",
        "-o",
        "BatchMode=yes",
        "-o",
        "StrictHostKeyChecking=accept-new",
        "-o",
        "ConnectTimeout=15",
    ]
    if target.ssh_key:
        prefix.extend(["-i", target.ssh_key])
    prefix.append(destination)
    return prefix


def _sanitize_slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", text).strip("_") or "item"


def start_local_server(target: TargetConfig, config: RunConfig, log_path: Path) -> ServerHandle:
    """Spawn warpgrid locally in its own process group and log to log_path."""
    cmd = build_server_command(target, config)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_handle = log_path.open("w", encoding="utf-8")
    try:
        proc = subprocess.Popen(
            cmd,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
    except OSError as exc:
        log_handle.close()
        raise FleetExecutionError(f"failed to start local server {cmd[0]!r}: {exc}") from exc
    return ServerHandle(target=target, local_proc=proc, log_handle=log_handle)


def start_remote_server(target: TargetConfig, config: RunConfig, *, remote_log: str) -> ServerHandle:
    """Spawn warpgrid headless over SSH using nohup and capture its exact PID."""
    cmd = build_server_command(target, config)
    quoted_cmd = " ".join(shlex.quote(part) for part in cmd)
    quoted_log = shlex.quote(remote_log)
    remote_script = f"nohup {quoted_cmd} > {quoted_log} 2>&1 < /dev/null & echo $!"
    ssh_cmd = [*_build_ssh_prefix(target), remote_script]
    try:
        proc = subprocess.run(ssh_cmd, capture_output=True, text=True, timeout=30.0, check=False)
    except subprocess.TimeoutExpired as exc:
        raise FleetExecutionError(f"SSH launch timed out on {target.name}: {exc}") from exc
    if proc.returncode != 0:
        raise FleetExecutionError(
            f"SSH launch failed on {target.name} (rc={proc.returncode}): {proc.stderr.strip()}"
        )
    lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    if not lines or not lines[-1].isdigit() or int(lines[-1]) <= 0:
        raise FleetExecutionError(
            f"SSH launch on {target.name} did not return a valid PID; stdout={proc.stdout!r}"
        )
    return ServerHandle(target=target, remote_pid=int(lines[-1]), remote_log=remote_log)


def stop_server(handle: ServerHandle, *, shutdown_timeout_s: float = 15.0) -> None:
    """Cleanly terminate the spawned local or remote warpgrid PID."""
    if handle.local_proc is not None:
        proc = handle.local_proc
        try:
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                except PermissionError:
                    proc.terminate()
                try:
                    proc.wait(timeout=shutdown_timeout_s)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    except PermissionError:
                        proc.kill()
                    proc.wait(timeout=5.0)
        finally:
            if handle.log_handle is not None:
                handle.log_handle.close()
        return

    if handle.remote_pid is not None:
        pid = handle.remote_pid
        kill_script = (
            f"kill -TERM {pid} 2>/dev/null || true; "
            f"for _ in 1 2 3 4 5; do kill -0 {pid} 2>/dev/null || exit 0; sleep 1; done; "
            f"kill -KILL {pid} 2>/dev/null || true; "
            f"sleep 1; "
            f"kill -0 {pid} 2>/dev/null && exit 1 || exit 0"
        )
        ssh_cmd = [*_build_ssh_prefix(handle.target), kill_script]
        try:
            proc = subprocess.run(
                ssh_cmd,
                capture_output=True,
                text=True,
                timeout=shutdown_timeout_s + 15.0,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise FleetExecutionError(
                f"remote shutdown failed for {handle.target.name} PID {pid}: {exc}"
            ) from exc
        if proc.returncode != 0:
            detail = proc.stderr.strip() or proc.stdout.strip()
            raise FleetExecutionError(
                f"remote shutdown unconfirmed for {handle.target.name} PID {pid} "
                f"(rc={proc.returncode})" + (f": {detail[:200]}" if detail else "")
            )


def _http_get_json(url: str, *, timeout_s: float) -> tuple[int, dict[str, Any]]:
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            body = resp.read().decode("utf-8")
            return int(resp.status), json.loads(body) if body.strip() else {}
    except urllib.error.HTTPError as exc:
        return int(exc.code), {}
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        raise FleetExecutionError(f"GET {url} failed: {exc}") from exc


def _http_post_json(url: str, payload: dict[str, Any], *, timeout_s: float) -> tuple[int, dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            body = resp.read().decode("utf-8")
            return int(resp.status), json.loads(body) if body.strip() else {}
    except urllib.error.HTTPError as exc:
        return int(exc.code), {}
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        raise FleetExecutionError(f"POST {url} failed: {exc}") from exc


def wait_for_ready(
    server_url: str,
    *,
    timeout_s: float,
    poll_interval_s: float = 1.0,
    handle: ServerHandle | None = None,
) -> str | None:
    """Poll /health and /v1/models until both return 200; return discovered model ID."""
    deadline = time.monotonic() + timeout_s
    last_error = "server did not become ready"
    while True:
        if handle is not None and handle.local_proc is not None:
            rc = handle.local_proc.poll()
            if rc is not None:
                raise FleetExecutionError(f"local server exited prematurely with code {rc}")

        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise FleetExecutionError(f"timed out after {timeout_s:.1f}s waiting for {server_url}: {last_error}")

        req_timeout = min(5.0, max(0.5, remaining))
        try:
            health_code, _ = _http_get_json(f"{server_url}/health", timeout_s=req_timeout)
            if health_code != 200:
                last_error = f"/health returned HTTP {health_code}"
            else:
                models_code, models_body = _http_get_json(f"{server_url}/v1/models", timeout_s=req_timeout)
                if models_code == 200 and isinstance(models_body.get("data"), list):
                    data_list = models_body["data"]
                    if data_list and isinstance(data_list[0], dict) and data_list[0].get("id"):
                        return str(data_list[0]["id"])
                    return None
                last_error = f"/v1/models returned HTTP {models_code}"
        except FleetExecutionError as exc:
            last_error = str(exc)

        sleep_for = min(poll_interval_s, max(0.0, deadline - time.monotonic()))
        if sleep_for > 0:
            time.sleep(sleep_for)


def run_thinking_probe(server_url: str, model_id: str, *, timeout_s: float) -> tuple[bool, str]:
    """Verify the server emits reasoning content when thinking is enabled."""
    payload = {
        "model": model_id,
        "messages": [
            {
                "role": "user",
                "content": "What is 17 * 23? Think step by step and give the final integer answer.",
            }
        ],
        "max_tokens": 256,
        "temperature": 0.0,
        "chat_template_kwargs": {"enable_thinking": True},
    }
    try:
        code, body = _http_post_json(f"{server_url}/v1/chat/completions", payload, timeout_s=timeout_s)
    except FleetExecutionError as exc:
        return False, str(exc)
    if code != 200:
        return False, f"HTTP {code}"
    choices = body.get("choices")
    if not isinstance(choices, list) or not choices:
        return False, "missing choices"
    message = choices[0].get("message") if isinstance(choices[0], dict) else None
    if not isinstance(message, dict):
        return False, "missing message"
    content = str(message.get("content") or "").strip()
    reasoning = str(message.get("reasoning_content") or "").strip()
    has_reasoning = bool(reasoning) or ("<think>" in content and "</think>" in content)
    if not has_reasoning:
        return False, "no reasoning_content or <think> block returned"
    if not content:
        return False, "empty content"
    return True, "ok"


def run_tool_call_probe(server_url: str, model_id: str, *, timeout_s: float) -> tuple[bool, str]:
    """Verify the server returns a structured OpenAI tool_calls payload."""
    payload = {
        "model": model_id,
        "messages": [
            {
                "role": "user",
                "content": "Call get_weather for Melbourne right now.",
            }
        ],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get the current weather for a city.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "location": {"type": "string"},
                        },
                        "required": ["location"],
                    },
                },
            }
        ],
        "tool_choice": "auto",
        "max_tokens": 128,
        "temperature": 0.0,
    }
    try:
        code, body = _http_post_json(f"{server_url}/v1/chat/completions", payload, timeout_s=timeout_s)
    except FleetExecutionError as exc:
        return False, str(exc)
    if code != 200:
        return False, f"HTTP {code}"
    choices = body.get("choices")
    if not isinstance(choices, list) or not choices:
        return False, "missing choices"
    message = choices[0].get("message") if isinstance(choices[0], dict) else None
    if not isinstance(message, dict):
        return False, "missing message"
    tool_calls = message.get("tool_calls")
    if not isinstance(tool_calls, list) or not tool_calls:
        return False, "missing tool_calls"
    first = tool_calls[0]
    fn = first.get("function") if isinstance(first, dict) else None
    if not isinstance(fn, dict) or fn.get("name") != "get_weather":
        return False, f"unexpected function: {fn!r}"
    raw_args = fn.get("arguments", "")
    try:
        parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
    except json.JSONDecodeError as exc:
        return False, f"invalid tool arguments JSON: {exc}"
    if not isinstance(parsed_args, dict) or not parsed_args.get("location"):
        return False, f"missing location in tool arguments: {parsed_args!r}"
    return True, "ok"


def _extract_pr_metrics(report: dict[str, Any]) -> tuple[float | None, float | None, str]:
    decode_c1: float | None = None
    prefill_tps: float | None = None
    throughput = report.get("throughput")
    if isinstance(throughput, list):
        c1_cases = [c for c in throughput if isinstance(c, dict) and c.get("concurrency", 1) == 1]
        if c1_cases:
            first_dec = c1_cases[0].get("decode_tok_s") or {}
            if isinstance(first_dec, dict) and first_dec.get("p50") is not None:
                decode_c1 = float(first_dec["p50"])
            elif isinstance(first_dec, dict) and first_dec.get("mean") is not None:
                decode_c1 = float(first_dec["mean"])
            last_pref = c1_cases[-1].get("prefill_tok_s") or {}
            if isinstance(last_pref, dict) and last_pref.get("p50") is not None:
                prefill_tps = float(last_pref["p50"])
            elif isinstance(last_pref, dict) and last_pref.get("mean") is not None:
                prefill_tps = float(last_pref["mean"])

    quality = report.get("quality")
    if isinstance(quality, list) and quality:
        passed_q = sum(1 for item in quality if isinstance(item, dict) and item.get("status") == "pass")
        quality_summary = f"pr_check:{passed_q}/{len(quality)}"
    else:
        quality_summary = "pr_check:n/a"
    return decode_c1, prefill_tps, quality_summary


def _resolve_pr_check_path(pr_check: str) -> Path:
    candidate = Path(pr_check)
    if candidate.is_absolute():
        return candidate
    return REPO_ROOT / candidate


def execute_cell(
    cell: Cell,
    defaults: Defaults,
    *,
    force_attach: bool,
    output_dir: Path,
) -> CellResult:
    """Execute one (target, config) cell with full lifecycle cleanup."""
    started = time.monotonic()
    target = cell.target
    config = cell.config
    effective_attach = force_attach or target.attach
    server_url = base_url(target)
    endpoint_v1 = f"{server_url}/v1"
    profile = config.profile or defaults.profile
    slug = f"{cell.index:03d}_{_sanitize_slug(target.name)}__{_sanitize_slug(config.name)}"
    pr_out_path = output_dir / f"{slug}_pr_check.json"
    local_log_path = output_dir / f"{slug}_server.log"
    planned_cmd = [] if effective_attach else build_server_command(target, config)

    handle: ServerHandle | None = None
    errors: list[str] = []
    quality_parts: list[str] = []
    decode_c1_tps: float | None = None
    prefill_tps: float | None = None
    resolved_model = target.model_id or ""
    cleanup_failed = False

    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        if not effective_attach:
            if is_local_target(target):
                handle = start_local_server(target, config, local_log_path)
            else:
                remote_log = f"/tmp/warpgrid_fleet_{slug}_{os.getpid()}.log"
                handle = start_remote_server(target, config, remote_log=remote_log)

        ready_timeout = min(defaults.startup_timeout_s, 15.0) if effective_attach else defaults.startup_timeout_s
        discovered_model = wait_for_ready(
            server_url,
            timeout_s=ready_timeout,
            poll_interval_s=defaults.poll_interval_s,
            handle=handle,
        )
        resolved_model = target.model_id or discovered_model or "unknown"

        pr_check_path = _resolve_pr_check_path(defaults.pr_check)
        pr_cmd = [
            sys.executable,
            str(pr_check_path),
            "--url",
            server_url,
            "--profile",
            profile,
            "--label",
            f"{target.name}/{config.name}",
            "--out",
            str(pr_out_path),
        ]
        if resolved_model and resolved_model != "unknown":
            pr_cmd.extend(["--model", resolved_model])

        env = os.environ.copy()
        existing_py = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{REPO_ROOT}{os.pathsep}{existing_py}" if existing_py else str(REPO_ROOT)

        try:
            pr_proc = subprocess.run(
                pr_cmd,
                capture_output=True,
                text=True,
                env=env,
                timeout=defaults.pr_check_timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired:
            errors.append(f"pr_check timed out after {defaults.pr_check_timeout_s:.0f}s")
            pr_proc = None

        if pr_proc is not None:
            if pr_out_path.is_file():
                try:
                    pr_report = json.loads(pr_out_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError) as exc:
                    errors.append(f"failed to parse pr_check JSON: {exc}")
                    pr_report = {}
                if pr_report:
                    if pr_report.get("model"):
                        resolved_model = str(pr_report["model"])
                    decode_c1_tps, prefill_tps, pr_q = _extract_pr_metrics(pr_report)
                    quality_parts.append(pr_q)
                    if not pr_report.get("passed", False):
                        errors.append("pr_check reported passed=false")
            else:
                errors.append(f"pr_check did not write output JSON (rc={pr_proc.returncode})")
            if pr_proc.returncode != 0:
                detail = pr_proc.stderr.strip() or pr_proc.stdout.strip()
                errors.append(f"pr_check exited with code {pr_proc.returncode}" + (f": {detail[:200]}" if detail else ""))

        if config.min_decode_tps is not None:
            if decode_c1_tps is None:
                errors.append(f"min_decode_tps gate failed: missing decode_c1_tps (required >= {config.min_decode_tps:.1f})")
            elif decode_c1_tps < config.min_decode_tps:
                errors.append(
                    f"min_decode_tps gate failed: {decode_c1_tps:.1f} < {config.min_decode_tps:.1f} tok/s"
                )

        if config.thinking:
            ok, detail = run_thinking_probe(server_url, resolved_model, timeout_s=defaults.request_timeout_s)
            quality_parts.append("thinking:PASS" if ok else "thinking:FAIL")
            if not ok:
                errors.append(f"thinking probe failed: {detail}")

        if config.tool_check:
            ok, detail = run_tool_call_probe(server_url, resolved_model, timeout_s=defaults.request_timeout_s)
            quality_parts.append("tool_check:PASS" if ok else "tool_check:FAIL")
            if not ok:
                errors.append(f"tool_check probe failed: {detail}")

    except FleetExecutionError as exc:
        errors.append(str(exc))
    finally:
        if handle is not None:
            try:
                stop_server(handle, shutdown_timeout_s=defaults.shutdown_timeout_s)
            except FleetExecutionError as exc:
                cleanup_failed = True
                errors.append(str(exc))

    duration_s = round(time.monotonic() - started, 3)
    return CellResult(
        target=target.name,
        config=config.name,
        model=resolved_model or (target.model or "unknown"),
        status="PASS" if not errors else "FAIL",
        decode_c1_tps=round(decode_c1_tps, 2) if decode_c1_tps is not None else None,
        prefill_tps=round(prefill_tps, 2) if prefill_tps is not None else None,
        quality_summary=", ".join(quality_parts) if quality_parts else "none",
        duration_s=duration_s,
        errors=errors,
        endpoint_url=endpoint_v1,
        attach=effective_attach,
        command=planned_cmd,
        pr_check_report=str(pr_out_path) if pr_out_path.is_file() else None,
        cleanup_failed=cleanup_failed,
    )


def run_fleet(
    cells: list[Cell],
    defaults: Defaults,
    *,
    force_attach: bool,
    output_dir: Path,
) -> list[CellResult]:
    """Execute cells in parallel across distinct hosts and sequentially per host."""
    groups: dict[str, list[Cell]] = {}
    for cell in cells:
        groups.setdefault(host_group_key(cell.target), []).append(cell)

    results_by_index: dict[int, CellResult] = {}

    def _run_host_group(group_cells: list[Cell]) -> list[tuple[int, CellResult]]:
        group_results: list[tuple[int, CellResult]] = []
        host_poisoned = False
        for cell in group_cells:
            if host_poisoned:
                res = CellResult(
                    target=cell.target.name,
                    config=cell.config.name,
                    model=cell.target.model_id or cell.target.model or "unknown",
                    status="FAIL",
                    decode_c1_tps=None,
                    prefill_tps=None,
                    quality_summary="aborted",
                    duration_s=0.0,
                    errors=["aborted: previous server cleanup unconfirmed on host"],
                    endpoint_url=f"{base_url(cell.target)}/v1",
                    attach=force_attach or cell.target.attach,
                )
            else:
                res = execute_cell(cell, defaults, force_attach=force_attach, output_dir=output_dir)
                if res.cleanup_failed:
                    host_poisoned = True
            group_results.append((cell.index, res))
        return group_results

    max_workers = max(1, len(groups))
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(_run_host_group, group_cells) for group_cells in groups.values()]
        for fut in concurrent.futures.as_completed(futures):
            for idx, res in fut.result():
                results_by_index[idx] = res

    return [results_by_index[cell.index] for cell in cells]


def build_dry_run_results(cells: list[Cell], *, force_attach: bool) -> list[CellResult]:
    """Build deterministic dry-run results without starting servers or making network calls."""
    results: list[CellResult] = []
    for cell in cells:
        effective_attach = force_attach or cell.target.attach
        planned_cmd = [] if effective_attach else build_server_command(cell.target, cell.config)
        probes = ["pr_check"]
        if cell.config.thinking:
            probes.append("thinking")
        if cell.config.tool_check:
            probes.append("tool_check")
        if cell.config.min_decode_tps is not None:
            probes.append(f"min_decode>={cell.config.min_decode_tps:g}")
        results.append(
            CellResult(
                target=cell.target.name,
                config=cell.config.name,
                model=cell.target.model_id or cell.target.model or "auto",
                status="DRY_RUN",
                decode_c1_tps=None,
                prefill_tps=None,
                quality_summary=", ".join(probes),
                duration_s=0.0,
                endpoint_url=f"{base_url(cell.target)}/v1",
                attach=effective_attach,
                command=planned_cmd,
            )
        )
    return results


def build_json_report(
    *,
    manifest_path: str | Path,
    results: list[CellResult],
    dry_run: bool,
) -> dict[str, Any]:
    """Build the machine-readable JSON report dictionary."""
    passed_count = sum(1 for r in results if r.status == "PASS")
    failed_count = sum(1 for r in results if r.status == "FAIL")
    dry_count = sum(1 for r in results if r.status == "DRY_RUN")
    overall_passed = failed_count == 0
    return {
        "schema": 1,
        "kind": "fleet_e2e",
        "timestamp": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "manifest": str(manifest_path),
        "dry_run": dry_run,
        "passed": overall_passed,
        "summary": {
            "total": len(results),
            "passed": passed_count,
            "failed": failed_count,
            "dry_run": dry_count,
        },
        "results": [asdict(r) for r in results],
    }


def render_markdown(report: dict[str, Any]) -> str:
    """Render a Markdown summary table for the fleet E2E run."""
    verdict = "DRY-RUN" if report.get("dry_run") else ("PASS" if report.get("passed") else "FAIL")
    lines = [
        f"### WarpGrid Fleet E2E Release Gate ({verdict})",
        "",
        f"**Manifest:** `{report.get('manifest')}` | **Timestamp:** `{report.get('timestamp')}`",
        "",
        "| Target | Config | Model | Status | Decode c=1 (tok/s) | Prefill (tok/s) | Quality Checks | Duration |",
        "| --- | --- | --- | --- | ---: | ---: | --- | ---: |",
    ]
    for row in report.get("results", []):
        status = row["status"]
        badge = f"**{status}**"
        dec = f"{row['decode_c1_tps']:.1f}" if row.get("decode_c1_tps") is not None else "-"
        pref = f"{row['prefill_tps']:.1f}" if row.get("prefill_tps") is not None else "-"
        quality = str(row.get("quality_summary", "")).replace("|", "\\|")
        dur = f"{float(row.get('duration_s', 0.0)):.1f}s"
        lines.append(
            f"| {row['target']} | {row['config']} | {row['model']} | {badge} | {dec} | {pref} | {quality} | {dur} |"
        )

    failures = [row for row in report.get("results", []) if row.get("errors")]
    if failures:
        lines.extend(["", "#### Failures", ""])
        for row in failures:
            joined = "; ".join(row["errors"])
            lines.append(f"- `{row['target']}/{row['config']}`: {joined}")

    lines.append("")
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="python3 scripts/fleet_e2e.py",
        description="TOML-driven multi-box E2E release-gate runner for WarpGrid.",
    )
    parser.add_argument("--manifest", required=True, help="Path to fleet E2E TOML manifest")
    parser.add_argument("--target", action="append", default=None, help="Filter to target name (repeatable)")
    parser.add_argument("--config", action="append", default=None, help="Filter to config name (repeatable)")
    parser.add_argument(
        "--attach",
        action="store_true",
        help="Attach to already-running servers instead of launching/stopping warpgrid",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate manifest and print execution plan without launching servers or making network calls",
    )
    parser.add_argument("--json-out", default=None, help="Path to write machine-readable JSON report")
    parser.add_argument("--md-out", default=None, help="Path to write Markdown summary report")
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for scripts/fleet_e2e.py."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        manifest = load_manifest(args.manifest, force_attach=args.attach)
        cells = select_cells(manifest, target_names=args.target, config_names=args.config)
    except ManifestError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    output_dir = Path(manifest.defaults.output_dir)
    if not output_dir.is_absolute():
        output_dir = REPO_ROOT / output_dir

    if args.dry_run:
        results = build_dry_run_results(cells, force_attach=args.attach)
    else:
        results = run_fleet(cells, manifest.defaults, force_attach=args.attach, output_dir=output_dir)

    report = build_json_report(manifest_path=args.manifest, results=results, dry_run=args.dry_run)
    markdown = render_markdown(report)

    json_dest = Path(args.json_out) if args.json_out else (None if args.dry_run else output_dir / "fleet_e2e_report.json")
    if json_dest is not None:
        json_dest.parent.mkdir(parents=True, exist_ok=True)
        json_dest.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    md_dest = Path(args.md_out) if args.md_out else (None if args.dry_run else output_dir / "fleet_e2e_report.md")
    if md_dest is not None:
        md_dest.parent.mkdir(parents=True, exist_ok=True)
        md_dest.write_text(markdown, encoding="utf-8")

    print(markdown)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
