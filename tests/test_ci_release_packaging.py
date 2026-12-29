"""Unit tests for macOS CI timeout fixes, release workflow, and packaging assets."""
from __future__ import annotations

import json
import re
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CI_WORKFLOW = ROOT / ".github" / "workflows" / "ci.yml"
RELEASE_WORKFLOW = ROOT / ".github" / "workflows" / "release.yml"
HOMEBREW_FORMULA = ROOT / "packaging" / "homebrew" / "warpgrid.rb"
DOCKERFILE_CUDA = ROOT / "packaging" / "docker" / "Dockerfile.cuda"
DOCKERFILE_ROCM = ROOT / "packaging" / "docker" / "Dockerfile.rocm"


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


def _step_commands(job: dict) -> str:
    return "\n".join(step.get("run", "") for step in job.get("steps", []))


def _step_uses(job: dict) -> list[str]:
    return [step.get("uses", "") for step in job.get("steps", []) if step.get("uses")]


class MacosCiOptimizationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ci = _load_yaml(CI_WORKFLOW)

    def test_macos_jobs_have_explicit_timeouts(self):
        jobs = self.ci["jobs"]
        self.assertGreaterEqual(jobs["macos-host"].get("timeout-minutes", 0), 25)
        self.assertGreaterEqual(jobs["macos-coverage"].get("timeout-minutes", 0), 35)
        self.assertGreaterEqual(jobs["linux-asan"].get("timeout-minutes", 0), 45)

    def test_macos_jobs_enable_ccache_and_parallel_make(self):
        jobs = self.ci["jobs"]
        for name in ("macos-host", "macos-coverage"):
            with self.subTest(job=name):
                job = jobs[name]
                uses = _step_uses(job)
                cmds = _step_commands(job)
                self.assertTrue(
                    any(u.startswith("actions/cache@") for u in uses),
                    f"{name} must configure actions/cache for ccache",
                )
                self.assertIn("ccache clang++", cmds)
                self.assertNotIn("xcrun --find", cmds)
                self.assertIn("hw.ncpu", cmds)

    def test_macos_coverage_serializes_after_macos_host(self):
        cov_needs = self.ci["jobs"]["macos-coverage"]["needs"]
        self.assertIn("changes", cov_needs)
        self.assertIn("macos-host", cov_needs)


class ReleaseWorkflowTest(unittest.TestCase):
    def test_release_workflow_exists_and_triggers(self):
        self.assertTrue(RELEASE_WORKFLOW.is_file(), "release.yml must exist")
        wf = _load_yaml(RELEASE_WORKFLOW)
        self.assertIsInstance(wf, dict)
        on = wf.get("on") or wf.get(True) or wf.get("true")
        self.assertIn("workflow_dispatch", on)
        self.assertIn("push", on)
        self.assertIn("v*", on["push"]["tags"])

    def test_release_workflow_targets_and_checksums(self):
        wf = _load_yaml(RELEASE_WORKFLOW)
        jobs = wf["jobs"]
        all_cmds = "\n".join(_step_commands(job) for job in jobs.values())
        for suffix in (
            "darwin-arm64.tar.gz",
            "linux-x86_64.tar.gz",
            "linux-arm64.tar.gz",
        ):
            with self.subTest(target=suffix):
                self.assertIn(suffix, all_cmds)
        self.assertIn("SHA256SUMS.txt", all_cmds)
        self.assertIn("SHA256SUMS", all_cmds)
        self.assertIn("dist/warpgrid.rb", all_cmds)
        self.assertIn("--version", all_cmds)

    def test_release_workflow_least_privilege_permissions(self):
        wf = _load_yaml(RELEASE_WORKFLOW)
        self.assertEqual(wf.get("permissions", {}).get("contents"), "read")
        publish_jobs = [
            job for job in wf["jobs"].values()
            if job.get("permissions", {}).get("contents") == "write"
        ]
        self.assertEqual(len(publish_jobs), 1)


class PackagingAssetsTest(unittest.TestCase):
    def test_homebrew_formula(self):
        self.assertTrue(HOMEBREW_FORMULA.is_file(), "Homebrew formula must exist")
        text = HOMEBREW_FORMULA.read_text(encoding="utf-8")
        self.assertIn("class Warpgrid < Formula", text)
        self.assertIn("depends_on :macos", text)
        self.assertIn("depends_on arch: :arm64", text)
        self.assertIn("darwin-arm64.tar.gz", text)
        self.assertIn('bin.install "warpgrid"', text)
        self.assertIn("test do", text)
        self.assertIn("--version", text)

    def test_dockerfiles_multistage_nonroot_healthcheck(self):
        for path, expected_base, expected_make in (
            (DOCKERFILE_CUDA, "nvidia/cuda:", "CUDA_ARCH="),
            (DOCKERFILE_ROCM, "rocm/dev-ubuntu-24.04:", "ROCM=1"),
        ):
            with self.subTest(dockerfile=path.name):
                self.assertTrue(path.is_file(), f"{path} must exist")
                text = path.read_text(encoding="utf-8")
                from_lines = re.findall(r"^FROM\s+.+$", text, re.M)
                self.assertGreaterEqual(len(from_lines), 2, "must be multi-stage")
                self.assertIn(expected_base, text)
                self.assertIn(expected_make, text)
                self.assertIn("EXPOSE 8888", text)
                self.assertIn("HEALTHCHECK", text)
                self.assertIn("/health", text)
                self.assertIn("USER warpgrid", text)
                self.assertIn('ENTRYPOINT ["/usr/local/bin/warpgrid"]', text)
        cuda_text = DOCKERFILE_CUDA.read_text(encoding="utf-8")
        self.assertIn("NVCC_SIMD_FLAGS", cuda_text)

    def test_public_hygiene(self):
        forbidden = ("danp", "10.1.1.", "pixel", "glm-5", "glm5")
        for path in (
            CI_WORKFLOW,
            RELEASE_WORKFLOW,
            HOMEBREW_FORMULA,
            DOCKERFILE_CUDA,
            DOCKERFILE_ROCM,
        ):
            if not path.is_file():
                continue
            lower = path.read_text(encoding="utf-8").lower()
            for token in forbidden:
                with self.subTest(file=path.name, token=token):
                    self.assertNotIn(token, lower)


if __name__ == "__main__":
    unittest.main()
