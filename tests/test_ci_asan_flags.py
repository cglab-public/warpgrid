"""Unit tests for Makefile ASan/UBSan compiler flag configuration."""
from __future__ import annotations

import re
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAKEFILE = ROOT / "Makefile"


class MakefileAsanFlagsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.makefile = MAKEFILE.read_text(encoding="utf-8")

    def test_asan_cxxflags_uses_g1_and_keeps_sanitizers(self):
        match = re.search(r"^ASAN_CXXFLAGS\s*:?=\s*(.+)$", self.makefile, re.MULTILINE)
        self.assertIsNotNone(match, "ASAN_CXXFLAGS must be defined in Makefile")
        flags = match.group(1)
        self.assertIn("$(ASAN_DEBUG_FLAGS)", flags)
        self.assertIn("-fsanitize=address,undefined", flags)
        self.assertIn("-fno-omit-frame-pointer", flags)
        self.assertNotRegex(flags, r"(?:^|\s)-g(?:\s|$)")

    def test_asan_debug_flags_probes_vta_for_gcc_only(self):
        match = re.search(r"^ASAN_DEBUG_FLAGS\s*\??:?=\s*(.+)$", self.makefile, re.MULTILINE)
        self.assertIsNotNone(match, "ASAN_DEBUG_FLAGS must be defined in Makefile")
        expr = match.group(1)
        self.assertIn("-g1", expr)
        self.assertIn("-fno-var-tracking-assignments", expr)
        self.assertIn("-Werror", expr)
        self.assertIn("$(ASAN_CXX)", expr)

    def test_all_asan_recipes_use_g1_not_bare_g(self):
        asan_compile_lines = [
            line.strip()
            for line in self.makefile.splitlines()
            if "-fsanitize=address,undefined" in line and not line.lstrip().startswith("#")
        ]
        self.assertGreaterEqual(len(asan_compile_lines), 5)
        for line in asan_compile_lines:
            with self.subTest(line=line):
                self.assertIn("-fno-omit-frame-pointer", line)
                self.assertNotRegex(line, r"(?:^|\s)-g(?:\s|$)")
                self.assertTrue(
                    "-g1" in line or "$(ASAN_DEBUG_FLAGS)" in line,
                    f"ASan line must use -g1 or $(ASAN_DEBUG_FLAGS): {line}",
                )

    def test_make_dry_run_resolves_clean_flags(self):
        out = subprocess.check_output(
            ["make", "-n", "-B", "tests/test_host_asan"],
            cwd=str(ROOT),
            text=True,
        )
        self.assertIn("-g1", out)
        self.assertIn("-fsanitize=address,undefined", out)
        self.assertIn("-fno-omit-frame-pointer", out)
        self.assertNotRegex(out, r"(?:^|\s)-g(?:\s|$)")


if __name__ == "__main__":
    unittest.main()
