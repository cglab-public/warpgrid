#!/usr/bin/env python3
"""
WarpGrid Standard 3D Game Benchmark Runner & Automated Quality/Math Evaluator.

Measures BOTH inference performance (TTFT, server-reported decode tok/s, total wall time,
chunk inter-arrival p50/p95/p99, token count, HTTP/stream errors) AND output quality across
4 objective dimensions (0-100):
  A. Structural & Non-Functional (20 pts): single-file HTML5, zero CDN/external links, JS syntax, rAF dt clamp.
  B. 3D Math & Physics Oracles (30 pts): perspective projection invariants, near-plane guard, 3D AABB oracle suite,
     recursive zero-NaN/Inf verification across 300 full deterministic simulation ticks.
  C. Functional Gameplay (30 pts): WG3D API contract, lane movement/clamping, jump/gravity, obstacle spawn/motion,
     score progression, collision -> gameOver, clean reset(seed) determinism.
  D. Code Quality & Runtime Fidelity (20 pts): zero uncaught exceptions in sandboxed headless JS execution,
     keyboard bindings, depth sorting, HUD presence, no degenerate repetition loops.

Security:
  Untrusted LLM-generated JS is NEVER executed unsandboxed by default. The Node.js oracle requires
  either bubblewrap (`bwrap --unshare-net`) or Node.js Permission Model (`--permission` /
  `--experimental-permission`, read-only to the temp dir, no fs write, no child_process, no workers,
  no codegen from strings, sanitized empty env, per-call vm timeout + process timeout). If neither
  is available, the oracle is skipped cleanly unless `--allow-unsafe-eval` is explicitly passed.

Composite metric: Quality-Adjusted Throughput = decode_tok_s * (total_score / 100.0).
Requires Python >= 3.10 (zero external Python dependencies).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


DEFAULT_SKILL_PATH = Path(__file__).resolve().parent.parent / "docs" / "BENCHMARK_3D_GAME_SKILL.md"


def extract_html_document(text: str) -> str:
    m = re.search(r"```html\s*(.*?)```", text, re.S | re.I)
    if m:
        return m.group(1).strip()
    m = re.search(r"```\s*(<!DOCTYPE html>.*?)```", text, re.S | re.I)
    if m:
        return m.group(1).strip()
    idx = text.lower().find("<!doctype html")
    if idx >= 0:
        end = text.lower().rfind("</html>")
        return text[idx : end + 7].strip() if end > idx else text[idx:].strip()
    return text.strip()


def extract_inline_scripts(html: str) -> str:
    scripts = re.findall(r"<script(?![^>]*\bsrc=)[^>]*>(.*?)</script>", html, re.S | re.I)
    return "\n;\n".join(scripts)


def detect_repetition_loop(text: str, window: int = 80, min_repeats: int = 4) -> bool:
    if len(text) < window * min_repeats:
        return False
    tail = text[-min(len(text), 4000) :]
    for step in (40, 80, 120):
        if len(tail) < step * min_repeats:
            continue
        chunk = tail[-step:]
        if chunk.strip() and tail.count(chunk) >= min_repeats:
            return True
    return False


def _detect_node_permission_flag(node_bin: str) -> str | None:
    """Returns '--permission' (Node 22.13+/23+) or '--experimental-permission' (Node 20-22.12), else None."""
    for flag in ("--permission", "--experimental-permission"):
        try:
            proc = subprocess.run(
                [node_bin, flag, "-e", "process.exit(0)"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5,
                env={"PATH": os.environ.get("PATH", "")},
            )
            if proc.returncode == 0:
                return flag
        except Exception:  # noqa: BLE001
            pass
    return None


def _build_sandboxed_node_cmd(node_bin: str, runner_file: Path, js_file: Path, td: str, allow_unsafe_eval: bool) -> tuple[list[str] | None, str]:
    perm_flag = _detect_node_permission_flag(node_bin)
    bwrap_bin = shutil.which("bwrap")

    node_args = [node_bin, "--disallow-code-generation-from-strings"]
    sandbox_modes: list[str] = []
    if perm_flag:
        node_args.extend([perm_flag, f"--allow-fs-read={td}"])
        sandbox_modes.append(f"node:{perm_flag}")

    node_args.extend([str(runner_file), str(js_file)])

    if bwrap_bin and sys.platform.startswith("linux"):
        cmd = [
            bwrap_bin,
            "--unshare-all",
            "--die-with-parent",
            "--new-session",
            "--ro-bind", "/usr", "/usr",
            "--ro-bind", "/bin", "/bin",
            "--ro-bind", "/lib", "/lib",
        ]
        if Path("/lib64").exists():
            cmd.extend(["--ro-bind", "/lib64", "/lib64"])
        if Path("/etc/ld.so.cache").exists():
            cmd.extend(["--ro-bind", "/etc/ld.so.cache", "/etc/ld.so.cache"])
        node_parent = str(Path(node_bin).resolve().parent)
        if not node_parent.startswith(("/usr", "/bin")):
            cmd.extend(["--ro-bind", node_parent, node_parent])
        cmd.extend(["--ro-bind", td, td, "--chdir", td, "--"])
        cmd.extend(node_args)
        sandbox_modes.insert(0, "bwrap-net-ro")
        return cmd, "+".join(sandbox_modes)

    if perm_flag:
        return node_args, "+".join(sandbox_modes)

    if allow_unsafe_eval:
        return [node_bin, str(runner_file), str(js_file)], "unsafe-explicit-opt-in"

    return None, "unavailable"


def run_node_headless_oracle(js_code: str, timeout_s: int = 10, allow_unsafe_eval: bool = False) -> dict[str, Any]:
    """Executes the extracted inline JS in a sandboxed Node.js harness and runs math + gameplay oracles."""
    node_bin = shutil.which("node")
    if not node_bin:
        return {"available": False, "sandbox": "no-node", "error": "node not installed"}

    harness = r"""
const fs = require("fs");
const vm = require("vm");
const codePath = process.argv[2];
const code = fs.readFileSync(codePath, "utf8");

const listeners = {};
const ctx2d = new Proxy({}, {
  get(_, prop) {
    if (prop === "measureText") return () => ({ width: 40 });
    return () => {};
  }
});
const makeEl = (id) => ({
  id: id || "",
  width: 960,
  height: 540,
  style: {},
  textContent: "",
  innerText: "",
  innerHTML: "",
  classList: { add() {}, remove() {}, toggle() {}, contains() { return false; } },
  getContext: () => ctx2d,
  getBoundingClientRect: () => ({ width: 960, height: 540, left: 0, top: 0 }),
  addEventListener: (ev, fn) => { (listeners[ev] ||= []).push(fn); },
  removeEventListener: () => {},
  focus: () => {}
});
const elements = {};
const canvas = makeEl("game");
elements["game"] = canvas;

const sandbox = Object.create(null);
Object.assign(sandbox, {
  console: { log() {}, warn() {}, error() {} },
  Math, Date, Number, String, Boolean, Array, Object, JSON, Set, Map, Float32Array, Int32Array, Uint32Array,
  performance: { now: () => 0 },
  innerWidth: 960,
  innerHeight: 540,
  devicePixelRatio: 1,
  requestAnimationFrame: () => 1,
  cancelAnimationFrame: () => {},
  setTimeout: () => 1,
  clearTimeout: () => {},
  setInterval: () => 1,
  clearInterval: () => {},
  addEventListener: (ev, fn) => { (listeners[ev] ||= []).push(fn); },
  removeEventListener: () => {},
  document: {
    getElementById: (id) => (elements[id] ||= makeEl(id)),
    querySelector: (sel) => (sel === "canvas" ? canvas : makeEl(sel)),
    createElement: (tag) => makeEl(tag),
    body: makeEl("body"),
    addEventListener: (ev, fn) => { (listeners[ev] ||= []).push(fn); },
    removeEventListener: () => {},
  },
});
sandbox.window = sandbox;
sandbox.self = sandbox;
sandbox.globalThis = sandbox;

const report = {
  syntax_ok: false,
  runtime_init_ok: false,
  api_present: false,
  math_project_ok: false,
  math_near_guard_ok: false,
  math_aabb_ok: false,
  math_300ticks_finite: false,
  func_reset_deterministic: false,
  func_lane_move_clamp: false,
  func_jump_gravity: false,
  func_score_advances: false,
  func_collision_gameover: false,
  func_reset_clears_gameover: false,
  errors: [],
  details: {}
};

const ctx = vm.createContext(sandbox, {
  codeGeneration: { strings: false, wasm: false }
});

function runTimed(expr, ms) {
  return vm.runInContext(expr, ctx, { timeout: ms || 1000 });
}

function allNumbersFinite(val, depth) {
  if (depth > 8) return true;
  if (typeof val === "number") return Number.isFinite(val);
  if (Array.isArray(val)) return val.every(x => allNumbersFinite(x, depth + 1));
  if (val && typeof val === "object") {
    return Object.keys(val).every(k => allNumbersFinite(val[k], depth + 1));
  }
  return true;
}

try {
  const script = new vm.Script(code, { filename: "generated_game.js" });
  report.syntax_ok = true;
  script.runInContext(ctx, { timeout: 2500 });
  report.runtime_init_ok = true;
} catch (err) {
  report.errors.push("init: " + String(err && err.message || err));
  console.log(JSON.stringify(report));
  process.exit(0);
}

const api = sandbox.WG3D || (sandbox.window && sandbox.window.WG3D);
if (!api || typeof api !== "object") {
  report.errors.push("window.WG3D missing");
  console.log(JSON.stringify(report));
  process.exit(0);
}
const reqMethods = ["project3D", "checkAABB", "reset", "step", "getState"];
report.api_present = reqMethods.every(m => typeof api[m] === "function");
if (!report.api_present) {
  report.errors.push("missing WG3D methods: " + reqMethods.filter(m => typeof api[m] !== "function").join(","));
}

// 1. 3D Projection Math Oracles (every call bounded by vm timeout)
if (typeof api.project3D === "function") {
  try {
    const pNear = runTimed("WG3D.project3D(1, 0, 5, 800, 600)", 500);
    const pFar  = runTimed("WG3D.project3D(1, 0, 20, 800, 600)", 500);
    const pCenter = runTimed("WG3D.project3D(0, 0, 10, 800, 600)", 500);
    const pBehind = runTimed("WG3D.project3D(0, 0, -5, 800, 600)", 500);
    const pZero = runTimed("WG3D.project3D(0, 0, 0, 800, 600)", 500);
    const finiteOk = pNear && pFar && pCenter &&
      Number.isFinite(pNear.sx) && Number.isFinite(pNear.sy) && Number.isFinite(pNear.scale) &&
      Number.isFinite(pFar.sx) && Number.isFinite(pFar.scale);
    const perspectiveOk = finiteOk &&
      pNear.visible !== false && pFar.visible !== false &&
      Math.abs(pCenter.sx - 400) < 1e-3 &&
      Math.abs(pNear.sx - 400) > Math.abs(pFar.sx - 400) &&
      pNear.scale > pFar.scale && pFar.scale > 0;
    report.math_project_ok = !!perspectiveOk;
    report.math_near_guard_ok = !!(pBehind && pBehind.visible === false && pZero && pZero.visible === false);
  } catch (e) {
    report.errors.push("project3D: " + String(e.message || e));
  }
}

// 2. 3D AABB Collision Oracles
if (typeof api.checkAABB === "function") {
  try {
    const res = runTimed(`(function(){
      const a = { x: 0, y: 0, z: 0, hw: 1, hh: 1, hd: 1 };
      return WG3D.checkAABB(a, { x: 0.5, y: 0.5, z: 0.5, hw: 1, hh: 1, hd: 1 }) === true &&
             WG3D.checkAABB(a, { x: 3.0, y: 0, z: 0, hw: 1, hh: 1, hd: 1 }) === false &&
             WG3D.checkAABB(a, { x: 0, y: 2.5, z: 0, hw: 1, hh: 1, hd: 1 }) === false &&
             WG3D.checkAABB(a, { x: 0, y: 0, z: -2.5, hw: 1, hh: 1, hd: 1 }) === false;
    })()`, 500);
    report.math_aabb_ok = (res === true);
  } catch (e) {
    report.errors.push("checkAABB: " + String(e.message || e));
  }
}

// 3. Deterministic Reset, Movement, Jump, Score, Full 300-tick Recursive Stability, Collision
if (typeof api.reset === "function" && typeof api.step === "function" && typeof api.getState === "function") {
  try {
    const detOk = runTimed(`(function(){
      WG3D.reset(1337);
      for (let i = 0; i < 40; i++) WG3D.step(1/60, {});
      const s1 = JSON.stringify(WG3D.getState());
      WG3D.reset(1337);
      for (let i = 0; i < 40; i++) WG3D.step(1/60, {});
      const s2 = JSON.stringify(WG3D.getState());
      return s1 === s2;
    })()`, 1500);
    report.func_reset_deterministic = (detOk === true);

    // Lane move & clamping
    const laneOk = runTimed(`(function(){
      WG3D.reset(42);
      WG3D.step(1/60, { left: true });
      const xL1 = WG3D.getState().player.x;
      WG3D.step(1/60, { left: true });
      WG3D.step(1/60, { left: true });
      const xLC = WG3D.getState().player.x;
      WG3D.step(1/60, { right: true });
      WG3D.step(1/60, { right: true });
      WG3D.step(1/60, { right: true });
      const xRC = WG3D.getState().player.x;
      return Number.isFinite(xL1) && xL1 < 0 && xLC >= -2.01 && xRC > 0 && xRC <= 2.01;
    })()`, 1000);
    report.func_lane_move_clamp = (laneOk === true);

    // Jump & gravity
    const jumpOk = runTimed(`(function(){
      WG3D.reset(42);
      WG3D.step(1/60, { jump: true });
      let peakY = 0;
      for (let i = 0; i < 90; i++) {
        const st = WG3D.step(1/60, {});
        if (st && st.player && st.player.y > peakY) peakY = st.player.y;
      }
      const after = WG3D.getState();
      return peakY > 0.2 && after && after.player && after.player.y >= -1e-4 && after.player.y <= 0.05;
    })()`, 1500);
    report.func_jump_gravity = (jumpOk === true);

    // Full 300 effective ticks checking EVERY numeric field recursively (resets on gameOver so all 300 ticks run!)
    let allFinite = true;
    let maxScore = 0;
    let sawGameOver = false;
    let ticksDone = 0;
    runTimed("WG3D.reset(7)", 500);
    for (let i = 0; i < 300; i++) {
      const st = runTimed("WG3D.step(1/60, {})", 200);
      ticksDone++;
      if (!st || !st.player || !allNumbersFinite(st, 0)) {
        allFinite = false;
        break;
      }
      if (st.score > maxScore) maxScore = st.score;
      if (st.gameOver) {
        sawGameOver = true;
        const resetSt = runTimed("WG3D.reset(" + (8 + i) + ")", 200);
        if (resetSt && resetSt.gameOver === false && resetSt.score === 0) {
          report.func_reset_clears_gameover = true;
        }
      }
    }
    // Active collision seek if passive run didn't hit an obstacle: steer directly toward nearest obstacle lane!
    if (!sawGameOver) {
      runTimed("WG3D.reset(1)", 200);
      for (let i = 0; i < 600; i++) {
        const cur = runTimed("WG3D.getState()", 200);
        let inp = "{}";
        if (cur && Array.isArray(cur.obstacles) && cur.obstacles.length > 0 && cur.player) {
          const target = cur.obstacles.reduce((a, b) => (a.z < b.z ? a : b));
          if (target.x < cur.player.x - 0.5) inp = "{left:true}";
          else if (target.x > cur.player.x + 0.5) inp = "{right:true}";
        }
        const st = runTimed("WG3D.step(1/60, " + inp + ")", 200);
        if (st && st.gameOver) {
          sawGameOver = true;
          const resetSt = runTimed("WG3D.reset(1)", 200);
          if (resetSt && resetSt.gameOver === false && resetSt.score === 0) {
            report.func_reset_clears_gameover = true;
          }
          break;
        }
      }
    }
    report.math_300ticks_finite = (allFinite && ticksDone === 300);
    report.func_score_advances = (maxScore > 0);
    report.func_collision_gameover = sawGameOver;
  } catch (e) {
    report.errors.push("sim: " + String(e.message || e));
  }
}

console.log(JSON.stringify(report));
"""
    with tempfile.TemporaryDirectory(prefix="wg3d_eval_") as td:
        js_file = Path(td) / "game.js"
        runner_file = Path(td) / "runner.js"
        js_file.write_text(js_code, encoding="utf-8")
        runner_file.write_text(harness, encoding="utf-8")
        cmd, sandbox_mode = _build_sandboxed_node_cmd(node_bin, runner_file, js_file, td, allow_unsafe_eval)
        if cmd is None:
            return {
                "available": False,
                "sandbox": sandbox_mode,
                "error": "No OS/Node permission sandbox available; refusing to execute untrusted LLM JS (use --allow-unsafe-eval to override)",
            }
        try:
            proc = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=timeout_s,
                env={"PATH": os.environ.get("PATH", "")},
            )
            if proc.returncode != 0:
                return {"available": True, "sandbox": sandbox_mode, "error": proc.stderr.strip()[:500]}
            out = json.loads(proc.stdout.strip().splitlines()[-1])
            out["available"] = True
            out["sandbox"] = sandbox_mode
            return out
        except Exception as exc:  # noqa: BLE001
            return {"available": True, "sandbox": sandbox_mode, "error": str(exc)}


def grade_generated_game(raw_output: str, allow_unsafe_eval: bool = False) -> dict[str, Any]:
    html = extract_html_document(raw_output)
    js = extract_inline_scripts(html)
    lower = html.lower()

    # Dimension A: Structural & Non-Functional (20 pts)
    a_checks = {
        "valid_html5_shell": ("<!doctype html" in lower and "<canvas" in lower and "</html>" in lower),
        "zero_external_cdn": not bool(re.search(r'(?:src|href)\s*=\s*["\']https?://', html, re.I)),
        "has_raf_and_dt_clamp": ("requestanimationframe" in lower and ("math.min" in lower or "0.05" in html)),
        "no_degenerate_loop": not detect_repetition_loop(raw_output),
    }
    oracle = run_node_headless_oracle(js, allow_unsafe_eval=allow_unsafe_eval) if js else {
        "available": False, "sandbox": "none", "error": "no inline script"
    }
    a_checks["js_syntax_valid"] = bool(oracle.get("syntax_ok")) if oracle.get("available") else False
    score_a = sum(4 for ok in a_checks.values() if ok)

    # Dimension B: 3D Math & Physics Oracles (30 pts)
    b_checks = {
        "perspective_projection_oracle": bool(oracle.get("math_project_ok")),
        "near_plane_divzero_guard": bool(oracle.get("math_near_guard_ok")),
        "aabb_3d_oracle_4cases": bool(oracle.get("math_aabb_ok")),
        "300_ticks_finite_no_nan": bool(oracle.get("math_300ticks_finite")),
    }
    b_weights = {
        "perspective_projection_oracle": 10,
        "near_plane_divzero_guard": 5,
        "aabb_3d_oracle_4cases": 10,
        "300_ticks_finite_no_nan": 5,
    }
    score_b = sum(b_weights[k] for k, ok in b_checks.items() if ok)

    # Dimension C: Functional Gameplay (30 pts)
    c_checks = {
        "wg3d_api_complete": bool(oracle.get("api_present")),
        "deterministic_seed_reset": bool(oracle.get("func_reset_deterministic")),
        "lane_move_and_clamp": bool(oracle.get("func_lane_move_clamp")),
        "jump_and_gravity": bool(oracle.get("func_jump_gravity")),
        "score_advances": bool(oracle.get("func_score_advances")),
        "collision_triggers_gameover": bool(oracle.get("func_collision_gameover")),
        "reset_clears_gameover": bool(oracle.get("func_reset_clears_gameover")),
    }
    c_weights = {
        "wg3d_api_complete": 5,
        "deterministic_seed_reset": 4,
        "lane_move_and_clamp": 5,
        "jump_and_gravity": 5,
        "score_advances": 4,
        "collision_triggers_gameover": 4,
        "reset_clears_gameover": 3,
    }
    score_c = sum(c_weights[k] for k, ok in c_checks.items() if ok)

    # Dimension D: Code Quality & Runtime Fidelity (20 pts)
    d_checks = {
        "zero_runtime_errors": bool(oracle.get("runtime_init_ok")) and len(oracle.get("errors", [])) == 0,
        "keyboard_controls_bound": ("keydown" in lower and ("arrowleft" in lower or "keya" in lower) and "space" in lower),
        "pause_and_restart_bound": ("keyp" in lower or "'p'" in lower or '"p"' in lower) and ("keyr" in lower or "'r'" in lower or '"r"' in lower),
        "depth_sorting_or_3d_order": (".sort(" in js or "z -" in js or "b.z" in js),
        "hud_score_fps_present": ("fps" in lower and "score" in lower and "game over" in lower),
    }
    score_d = sum(4 for ok in d_checks.values() if ok)

    total_score = score_a + score_b + score_c + score_d
    return {
        "total_score": total_score,
        "max_score": 100,
        "dimensions": {
            "structural_non_functional": {"score": score_a, "max": 20, "checks": a_checks},
            "math_3d_and_physics": {"score": score_b, "max": 30, "checks": b_checks},
            "functional_gameplay": {"score": score_c, "max": 30, "checks": c_checks},
            "quality_runtime_fidelity": {"score": score_d, "max": 20, "checks": d_checks},
        },
        "html_bytes": len(html.encode("utf-8")),
        "js_bytes": len(js.encode("utf-8")),
        "oracle_errors": oracle.get("errors", []) + ([oracle["error"]] if "error" in oracle else []),
        "node_oracle_available": bool(oracle.get("available")),
        "oracle_sandbox": oracle.get("sandbox", "unknown"),
    }


def run_sse_completion(
    endpoint: str,
    model: str,
    prompt: str,
    api_key: str,
    max_tokens: int,
    temperature: float,
    timeout_s: int,
) -> dict[str, Any]:
    url = endpoint.rstrip("/") + "/v1/chat/completions"
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "You are an expert 3D graphics & systems engineer. Follow every specification contract strictly."},
            {"role": "user", "content": prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
    t0 = time.perf_counter()
    first_tok_t: float | None = None
    prev_tok_t: float | None = None
    chunk_gaps_ms: list[float] = []
    chunks_text: list[str] = []
    finish_reason = ""
    usage: dict[str, Any] = {}
    stream_errors: list[str] = []
    saw_done = False

    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    saw_done = True
                    break
                try:
                    ev = json.loads(data_str)
                except json.JSONDecodeError as exc:
                    stream_errors.append(f"json_decode: {exc}")
                    continue
                if "usage" in ev and isinstance(ev["usage"], dict):
                    usage = ev["usage"]
                choices = ev.get("choices") or []
                if not choices:
                    continue
                ch0 = choices[0]
                if ch0.get("finish_reason"):
                    finish_reason = str(ch0["finish_reason"])
                delta = ch0.get("delta") or {}
                piece = delta.get("content") or ""
                if piece:
                    now = time.perf_counter()
                    if first_tok_t is None:
                        first_tok_t = now
                    else:
                        chunk_gaps_ms.append((now - prev_tok_t) * 1000.0)
                    prev_tok_t = now
                    chunks_text.append(piece)
    except Exception as exc:  # noqa: BLE001
        stream_errors.append(f"request: {exc}")

    t_end = time.perf_counter()
    full_text = "".join(chunks_text)
    total_s = t_end - t0
    ttft_ms = ((first_tok_t - t0) * 1000.0) if first_tok_t is not None else -1.0
    decode_s = (t_end - first_tok_t) if first_tok_t is not None else 0.0

    # Only report decode_tok_s from real server-reported usage.completion_tokens (never fake chunks as tokens).
    raw_comp_toks = usage.get("completion_tokens")
    if isinstance(raw_comp_toks, (int, float)) and int(raw_comp_toks) > 0:
        completion_tokens: int | None = int(raw_comp_toks)
        token_count_source = "server_usage"
        decode_tps: float | None = round(completion_tokens / decode_s, 2) if decode_s > 0 else None
    else:
        completion_tokens = None
        token_count_source = "unavailable"
        decode_tps = None

    prompt_tokens = int(usage.get("prompt_tokens") or 0)

    def pct(arr: list[float], p: float) -> float:
        if not arr:
            return 0.0
        s = sorted(arr)
        idx = min(len(s) - 1, max(0, int(math.ceil(p * len(s))) - 1))
        return round(s[idx], 3)

    return {
        "text": full_text,
        "perf": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "token_count_source": token_count_source,
            "sse_content_chunks": len(chunks_text),
            "saw_done": saw_done,
            "ttft_ms": round(ttft_ms, 2),
            "total_time_s": round(total_s, 3),
            "decode_time_s": round(decode_s, 3),
            "decode_tok_s": decode_tps,
            "chunk_interarrival_p50_ms": pct(chunk_gaps_ms, 0.50),
            "chunk_interarrival_p95_ms": pct(chunk_gaps_ms, 0.95),
            "chunk_interarrival_p99_ms": pct(chunk_gaps_ms, 0.99),
            "finish_reason": finish_reason,
            "stream_errors": stream_errors,
        },
    }


def _safe_slug(val: str, fallback: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "_", val).strip("._-")
    cleaned = cleaned.replace("..", "_")
    return cleaned or fallback


def main() -> int:
    ap = argparse.ArgumentParser(description="WarpGrid Standard 3D Game Benchmark & Math/Functional Evaluator")
    ap.add_argument("--endpoint", help="OpenAI-compatible base URL (e.g. http://127.0.0.1:8888)")
    ap.add_argument("--engine", default="warpgrid", help="Engine label (warpgrid | llama.cpp | vllm)")
    ap.add_argument("--model", default="default", help="Model name for /v1/chat/completions")
    ap.add_argument("--api-key", default=os.environ.get("WARPGRID_API_KEY", ""))
    ap.add_argument("--skill", default=str(DEFAULT_SKILL_PATH), help="Path to 3D game benchmark skill markdown")
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--grade-file", help="Offline mode: grade an already-generated HTML file instead of querying endpoint")
    ap.add_argument("--allow-partial", action="store_true", help="Exit 0 even if SSE stream had transport errors or incomplete finish_reason")
    ap.add_argument("--allow-unsafe-eval", action="store_true", help="Allow running Node.js oracle without bwrap/permission sandbox (not recommended)")
    ap.add_argument("--out-dir", required=True, help="Directory to write game HTML, JSON report, and Markdown summary")
    args = ap.parse_args()

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    transport_failed = False
    if args.grade_file:
        raw_text = Path(args.grade_file).read_text(encoding="utf-8")
        perf: dict[str, Any] = {
            "offline_grade": True,
            "decode_tok_s": None,
            "token_count_source": "offline",
            "ttft_ms": 0.0,
            "total_time_s": 0.0,
            "finish_reason": "offline",
            "stream_errors": [],
        }
    else:
        if not args.endpoint:
            ap.error("--endpoint is required unless --grade-file is specified")
        prompt = Path(args.skill).read_text(encoding="utf-8")
        res = run_sse_completion(
            args.endpoint, args.model, prompt, args.api_key, args.max_tokens, args.temperature, args.timeout
        )
        raw_text = res["text"]
        perf = res["perf"]
        if perf["stream_errors"] or not raw_text.strip() or perf["finish_reason"] not in ("stop", "length"):
            transport_failed = True

    safe_engine = _safe_slug(args.engine, "engine")
    safe_model = _safe_slug(args.model, "model")
    html = extract_html_document(raw_text)
    html_path = (out_dir / f"{safe_engine}_{safe_model}_warprunner3d.html").resolve()
    if not html_path.is_relative_to(out_dir):
        raise SystemExit("Refusing to write outside --out-dir")
    html_path.write_text(html, encoding="utf-8")

    quality = grade_generated_game(raw_text, allow_unsafe_eval=args.allow_unsafe_eval)
    tps_val = perf.get("decode_tok_s")
    q_adj_tps = round(tps_val * (quality["total_score"] / 100.0), 2) if isinstance(tps_val, (int, float)) else None

    report = {
        "benchmark": "warpgrid-3d-game-warprunner3d-v1",
        "timestamp": dt.datetime.now().astimezone().isoformat(),
        "engine": safe_engine,
        "model": safe_model,
        "generated_html": html_path.name,
        "performance": perf,
        "quality": quality,
        "composite": {
            "quality_score_pct": quality["total_score"],
            "math_accuracy_pct": round(100.0 * quality["dimensions"]["math_3d_and_physics"]["score"] / 30.0, 1),
            "functional_accuracy_pct": round(100.0 * quality["dimensions"]["functional_gameplay"]["score"] / 30.0, 1),
            "error_count": len(perf.get("stream_errors", [])) + len(quality.get("oracle_errors", [])),
            "quality_adjusted_tok_s": q_adj_tps,
        },
    }

    json_path = out_dir / "bench_3d_game_report.json"
    md_path = out_dir / "bench_3d_game_report.md"
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    c = report["composite"]
    tps_str = f"{tps_val} tok/s" if tps_val is not None else f"N/A ({perf.get('token_count_source')})"
    q_tps_str = f"{q_adj_tps} eff tok/s" if q_adj_tps is not None else "N/A"
    md = (
        f"# WarpGrid 3D Game Benchmark (`WarpRunner 3D`) — {safe_engine} / {safe_model}\n\n"
        f"| Metric | Value |\n|---|---:|\n"
        f"| Decode Throughput | `{tps_str}` |\n"
        f"| **Quality-Adjusted Throughput** | **`{q_tps_str}`** |\n"
        f"| TTFT | `{perf.get('ttft_ms', 0.0)} ms` |\n"
        f"| Total Generation Time | `{perf.get('total_time_s', 0.0)} s` |\n"
        f"| Chunk Inter-Arrival p50 / p95 / p99 | `{perf.get('chunk_interarrival_p50_ms', 0.0)} / {perf.get('chunk_interarrival_p95_ms', 0.0)} / {perf.get('chunk_interarrival_p99_ms', 0.0)} ms` |\n"
        f"| Overall Quality Score | **`{c['quality_score_pct']} / 100`** |\n"
        f"| 3D Math & Physics Accuracy | `{c['math_accuracy_pct']}%` (`{quality['dimensions']['math_3d_and_physics']['score']}/30`) |\n"
        f"| Functional Gameplay Accuracy | `{c['functional_accuracy_pct']}%` (`{quality['dimensions']['functional_gameplay']['score']}/30`) |\n"
        f"| Structural & Non-Functional | `{quality['dimensions']['structural_non_functional']['score']}/20` |\n"
        f"| Code Quality & Runtime Fidelity | `{quality['dimensions']['quality_runtime_fidelity']['score']}/20` |\n"
        f"| Oracle Sandbox | `{quality['oracle_sandbox']}` |\n"
        f"| Total Errors | `{c['error_count']}` |\n"
        f"| Generated File | `{html_path.name}` (`{quality['html_bytes']} bytes`) |\n"
    )
    md_path.write_text(md, encoding="utf-8")
    print(md)
    if transport_failed and not args.allow_partial:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
