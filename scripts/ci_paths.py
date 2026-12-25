#!/usr/bin/env python3
"""Classify changed files for affected-path CI filtering.

The `changes` job in .github/workflows/ci.yml runs this script to decide which
CI jobs a PR needs. `classify()` depends only on the changed paths and on the
`#include` lines of the host tests, so it can be unit-tested without git or GitHub.
"""
from __future__ import annotations

import argparse
import functools
import json
import re
import subprocess
import sys
from pathlib import Path

CATEGORIES = (
    "docs_only",
    "host",
    "python",
    "metal",
    "cuda",
    "rocm",
    "vulkan",
    "windows",
    "workflows",
)

DOCS_PATTERNS = (
    "**/*.md",
    "docs/**",
    "assets/**",
    "recipes/**",
    "LICENSE",
    ".github/ISSUE_TEMPLATE/**",
)

HOST_PATTERNS = (
    "tests/test_host.cpp",
    "tests/test_host_coverage.inc",
    "tests/test_expert_offload.inc",
    "tests/test_spec*.cpp",
    "tests/test_ultralight_dash.cpp",
    "tools/**",
    "third_party/**",
    "Makefile",
)

PYTHON_PATTERNS = (
    "bench/**",
    "scripts/**",
    "configs/**",
)

HOST_TEST_SOURCES = ("tests/test_host.cpp",)

INCLUDE_DIRS = ("src", "tests")

HOST_PLATFORM_DEPS = ("src/models/inkling/cuda/model.hpp",)

PLATFORM_DIRS = (
    "src/metal/**",
    "src/cuda/**",
    "src/rocm/**",
    "src/vulkan/**",
    "src/*.cu",
    "src/*.cuh",
    "src/models/*/metal/**",
    "src/models/*/cuda/**",
    "src/models/*/rocm/**",
)

METAL_PATTERNS = (
    "src/metal/**",
    "src/models/*/metal/**",
    "tests/test_metal_kernels.mm",
)

CUDA_PATTERNS = (
    "src/cuda/**",
    "src/*.cu",
    "src/*.cuh",
    "src/models/*/cuda/**",
    "tests/*.cu",
)

ROCM_PATTERNS = (
    "src/rocm/**",
    "src/models/*/rocm/**",
    "tests/*.hip",
)

VULKAN_PATTERNS = (
    "src/vulkan/**",
    "tests/test_vulkan_kernels.cpp",
)

WINDOWS_PATTERNS = (
    "src/win32_compat.hpp",
    "src/vulkan/vulkan_win32_loader.hpp",
)

WORKFLOWS_PATTERNS = (
    ".github/workflows/**",
    "scripts/ci_paths.py",
    "tests/test_ci_paths.py",
)

ROOT = Path(__file__).resolve().parents[1]

_INCLUDE = re.compile(r'^[ \t]*#[ \t]*include[ \t]*"([^"]+)"', re.M)

_REGEX_CACHE: dict[str, re.Pattern[str]] = {}


def _glob_regex(pattern: str) -> re.Pattern[str]:
    cached = _REGEX_CACHE.get(pattern)
    if cached is not None:
        return cached
    parts = pattern.split("/")
    out = ["^"]
    for idx, part in enumerate(parts):
        if part == "**":
            out.append("(?:.*)" if idx == len(parts) - 1 else "(?:[^/]+/)*")
        else:
            seg = []
            for ch in part:
                if ch == "*":
                    seg.append("[^/]*")
                elif ch == "?":
                    seg.append("[^/]")
                else:
                    seg.append(re.escape(ch))
            out.append("".join(seg))
            if idx < len(parts) - 1:
                out.append("/")
    out.append("$")
    compiled = re.compile("".join(out))
    _REGEX_CACHE[pattern] = compiled
    return compiled


def _matches_any(path: str, patterns: tuple[str, ...]) -> bool:
    return any(_glob_regex(p).match(path) for p in patterns)


def included_files(root: Path, sources: tuple[str, ...]) -> set[str]:
    """Return `sources` and all files below `root` that they include, directly or not.

    For an include without a file, such as a deleted one, the result has every path where the file could be.
    """
    root = root.resolve()
    todo = [root / source for source in sources]
    found = set(todo)
    while todo:
        path = todo.pop()
        if not path.is_file():
            continue
        for name in _INCLUDE.findall(path.read_text(encoding="utf-8", errors="replace")):
            targets = [(base / name).resolve() for base in (path.parent, *(root / d for d in INCLUDE_DIRS))]
            targets = [target for target in targets if target.is_relative_to(root)]
            new = set([target for target in targets if target.is_file()][:1] or targets) - found
            found |= new
            todo += new
    return {path.relative_to(root).as_posix() for path in found}


@functools.cache
def _host_test_files() -> set[str]:
    return included_files(ROOT, HOST_TEST_SOURCES)


def _is_host(path: str) -> bool:
    if path in _host_test_files() or _matches_any(path, HOST_PLATFORM_DEPS):
        return True
    if _matches_any(path, ("src/**",)):
        return not _matches_any(path, PLATFORM_DIRS)
    return _matches_any(path, HOST_PATTERNS)


def _is_python(path: str) -> bool:
    if _matches_any(path, WORKFLOWS_PATTERNS) or _matches_any(path, DOCS_PATTERNS):
        return False
    return _matches_any(path, PYTHON_PATTERNS)


def classify(paths: list[str]) -> dict[str, bool]:
    """Classify changed paths into the CI path-filter categories."""
    paths = [p for p in paths if p]
    return {
        "docs_only": bool(paths) and all(_matches_any(p, DOCS_PATTERNS) for p in paths),
        "host": any(_is_host(p) for p in paths),
        "python": any(_is_python(p) for p in paths),
        "metal": any(_matches_any(p, METAL_PATTERNS) for p in paths),
        "cuda": any(_matches_any(p, CUDA_PATTERNS) for p in paths),
        "rocm": any(_matches_any(p, ROCM_PATTERNS) for p in paths),
        "vulkan": any(_matches_any(p, VULKAN_PATTERNS) for p in paths),
        "windows": any(_matches_any(p, WINDOWS_PATTERNS) for p in paths),
        "workflows": any(_matches_any(p, WORKFLOWS_PATTERNS) for p in paths),
    }


def full_matrix() -> dict[str, bool]:
    """Every category on: push to main and workflow_dispatch run the full matrix."""
    return {k: (k != "docs_only") for k in CATEGORIES}


def _git_changed_files(base: str, head: str) -> list[str]:
    out = subprocess.run(
        ["git", "diff", "--no-renames", "--name-only", f"{base}...{head}"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return [line for line in out.splitlines() if line]


def _read_files_from(path: str) -> list[str]:
    return [line.strip() for line in Path(path).read_text().splitlines() if line.strip()]


def _emit(result: dict[str, bool], github_output: str | None, as_json: bool) -> None:
    if github_output:
        with open(github_output, "a", encoding="utf-8") as fh:
            for key in CATEGORIES:
                fh.write(f"{key}={'true' if result[key] else 'false'}\n")
    if as_json:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        for key in CATEGORIES:
            print(f"{key}={'true' if result[key] else 'false'}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("paths", nargs="*", help="changed paths to classify")
    ap.add_argument("--files-from", help="read newline-separated paths from this file")
    ap.add_argument("--base", help="git base SHA")
    ap.add_argument("--head", help="git head SHA")
    ap.add_argument("--full", action="store_true", help="classify as the full matrix")
    ap.add_argument("--github-output", help="append key=value lines to this file")
    ap.add_argument("--json", action="store_true", help="print JSON")
    args = ap.parse_args(argv)

    if args.full:
        result = full_matrix()
    elif args.base and args.head:
        result = classify(_git_changed_files(args.base, args.head))
    elif args.files_from:
        result = classify(_read_files_from(args.files_from))
    else:
        result = classify(args.paths)
    _emit(result, args.github_output, args.json)
    return 0


if __name__ == "__main__":
    sys.exit(main())
