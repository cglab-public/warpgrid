"""Unit tests verifying shell syntax of GitHub Actions release workflow scripts."""
from __future__ import annotations

import json
import re
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RELEASE_WORKFLOW = ROOT / ".github" / "workflows" / "release.yml"


def _load_yaml(path: Path) -> dict:
    try:
        import yaml

        return yaml.safe_load(path.read_text(encoding="utf-8"))
    except ModuleNotFoundError:
        out = subprocess.check_output(
            [
                "ruby",
                "-ryaml",
                "-rjson",
                "-e",
                "puts JSON.generate(YAML.safe_load(File.read(ARGV[0])))",
                str(path),
            ],
            text=True,
        )
        return json.loads(out)


def _is_bash_shell(shell: str | None) -> bool:
    if not shell:
        return True
    normalized = shell.strip().lower().split()[0]
    return normalized in ("bash", "sh")


class ReleaseWorkflowShellSyntaxTest(unittest.TestCase):
    def test_all_bash_run_blocks_pass_bash_syntax_check(self):
        workflow = _load_yaml(RELEASE_WORKFLOW)
        self.assertIsInstance(workflow, dict)
        jobs = workflow.get("jobs", {})
        self.assertTrue(jobs, "release.yml must define at least one job")

        checked = 0
        for job_id, job in jobs.items():
            default_shell = (
                job.get("defaults", {}).get("run", {}).get("shell")
                if isinstance(job.get("defaults"), dict)
                else None
            )
            for idx, step in enumerate(job.get("steps", [])):
                script = step.get("run")
                if not script:
                    continue
                shell = step.get("shell", default_shell)
                if not _is_bash_shell(shell):
                    continue
                checked += 1
                step_label = step.get("name") or f"step[{idx}]"
                with self.subTest(job=job_id, step=step_label):
                    proc = subprocess.run(
                        ["bash", "-n"],
                        input=script,
                        text=True,
                        capture_output=True,
                        check=False,
                    )
                    self.assertEqual(
                        proc.returncode,
                        0,
                        f"bash -n failed for {job_id} / {step_label}:\n{proc.stderr}",
                    )

        self.assertGreater(checked, 0, "expected at least one bash run block in release.yml")

    def test_inline_python_blocks_compile_cleanly(self):
        workflow = _load_yaml(RELEASE_WORKFLOW)
        heredoc_re = re.compile(
            r"python3[^\n]*<<\s*['\"]?([A-Za-z_][A-Za-z0-9_]*)['\"]?\n(.*?)\n\1(?:\n|$)",
            re.DOTALL,
        )
        inline_c_re = re.compile(r"python3\s+-c\s+'(.*?)'", re.DOTALL)

        compiled = 0
        for job_id, job in workflow.get("jobs", {}).items():
            for idx, step in enumerate(job.get("steps", [])):
                script = step.get("run") or ""
                step_label = step.get("name") or f"step[{idx}]"
                for match in heredoc_re.finditer(script):
                    compiled += 1
                    with self.subTest(job=job_id, step=step_label, kind="heredoc"):
                        compile(match.group(2), f"{job_id}:{step_label}", "exec")
                for match in inline_c_re.finditer(script):
                    compiled += 1
                    with self.subTest(job=job_id, step=step_label, kind="python3 -c"):
                        compile(match.group(1), f"{job_id}:{step_label}", "exec")

        self.assertGreaterEqual(compiled, 2, "expected inline Python blocks in release.yml")


if __name__ == "__main__":
    unittest.main()
