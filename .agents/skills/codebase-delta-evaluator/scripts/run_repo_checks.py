#!/usr/bin/env python3
"""Safe, timeout-bounded repository build, test, and lint verifier."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
  sys.path.insert(0, str(SCRIPT_DIR))

from extract_delta import redact_secrets


def _tail_excerpt(stdout: str, stderr: str, max_lines: int = 40, max_chars: int = 2500) -> str:
  combined = "\n".join(part for part in (stdout.strip(), stderr.strip()) if part)
  if not combined:
    return ""
  lines = combined.splitlines()[-max_lines:]
  clipped = "\n".join(lines)
  if len(clipped) > max_chars:
    clipped = clipped[-max_chars:]
  redacted, _ = redact_secrets(clipped)
  return redacted


def _has_python_files(repo_path: Path) -> bool:
  if (repo_path / "pyproject.toml").exists() or (repo_path / "requirements.txt").exists():
    return True
  for candidate in repo_path.rglob("*.py"):
    parts = set(candidate.parts)
    if not parts.intersection({".git", ".venv", "venv", "node_modules", "__pycache__"}):
      return True
  return False


def _has_python_tests(repo_path: Path) -> Path | None:
  tests_dir = repo_path / "tests"
  if tests_dir.is_dir() and any(tests_dir.rglob("test*.py")):
    return tests_dir
  for candidate in repo_path.rglob("test*.py"):
    if not set(candidate.parts).intersection({".git", ".venv", "venv", "node_modules", "__pycache__"}):
      return repo_path
  return None


def _detect_stack_commands(repo_path: Path) -> tuple[list[str], dict[str, dict[str, Any]]]:
  stacks: list[str] = []
  plan: dict[str, dict[str, Any]] = {
      "build": {"argv": None, "skip_reason": "No build command detected"},
      "test": {"argv": None, "skip_reason": "No test command detected"},
      "lint": {"argv": None, "skip_reason": "No linter detected or installed"},
  }

  if _has_python_files(repo_path):
    stacks.append("python")
    plan["build"] = {"argv": [sys.executable, "-m", "compileall", "-q", "."], "skip_reason": ""}

    test_root = _has_python_tests(repo_path)
    if shutil.which("pytest") and test_root is not None:
      plan["test"] = {"argv": ["pytest", "-q"], "skip_reason": ""}
    elif test_root is not None:
      start_dir = "tests" if test_root == (repo_path / "tests") else "."
      plan["test"] = {
          "argv": [sys.executable, "-m", "unittest", "discover", "-s", start_dir, "-p", "test*.py"],
          "skip_reason": "",
      }
    else:
      plan["test"] = {"argv": None, "skip_reason": "No Python test files (test*.py) found"}

    if shutil.which("ruff"):
      plan["lint"] = {"argv": ["ruff", "check", "."], "skip_reason": ""}
    else:
      plan["lint"] = {"argv": None, "skip_reason": "No Python linter (ruff) installed"}

  pkg_json = repo_path / "package.json"
  if pkg_json.exists():
    stacks.append("node")
    try:
      pkg_data = json.loads(pkg_json.read_text(encoding="utf-8"))
      scripts = pkg_data.get("scripts", {}) if isinstance(pkg_data, dict) else {}
    except (OSError, json.JSONDecodeError):
      scripts = {}

    has_node_modules = (repo_path / "node_modules").is_dir()
    pkg_mgr = "pnpm" if (repo_path / "pnpm-lock.yaml").exists() and shutil.which("pnpm") else "npm"
    if shutil.which(pkg_mgr):
      for kind in ("build", "test", "lint"):
        if kind in scripts and plan[kind]["argv"] is None:
          if has_node_modules:
            plan[kind] = {"argv": [pkg_mgr, "run", kind], "skip_reason": ""}
          else:
            plan[kind] = {"argv": None, "skip_reason": f"node_modules not installed for `{pkg_mgr} run {kind}`"}

  if (repo_path / "go.mod").exists() and shutil.which("go"):
    stacks.append("go")
    if plan["build"]["argv"] is None:
      plan["build"] = {"argv": ["go", "build", "./..."], "skip_reason": ""}
    if plan["test"]["argv"] is None:
      plan["test"] = {"argv": ["go", "test", "./..."], "skip_reason": ""}
    if plan["lint"]["argv"] is None:
      plan["lint"] = {"argv": ["go", "vet", "./..."], "skip_reason": ""}

  if (repo_path / "Cargo.toml").exists() and shutil.which("cargo"):
    stacks.append("rust")
    if plan["build"]["argv"] is None:
      plan["build"] = {"argv": ["cargo", "check", "--quiet"], "skip_reason": ""}
    if plan["test"]["argv"] is None:
      plan["test"] = {"argv": ["cargo", "test", "--quiet"], "skip_reason": ""}

  return stacks, plan


def _execute_check(
    repo_path: Path,
    custom_cmd: str,
    argv: list[str] | None,
    skip_reason: str,
    timeout: int,
) -> dict[str, Any]:
  if custom_cmd.strip():
    cmd_display = custom_cmd.strip()
    run_args: list[str] = ["bash", "-lc", cmd_display]
  elif argv:
    cmd_display = " ".join(argv)
    run_args = argv
  else:
    return {
        "status": "skipped",
        "command": "",
        "exit_code": None,
        "duration_ms": 0,
        "output_excerpt": skip_reason,
    }

  env = {**os.environ, "CI": "true"}
  existing_pp = env.get("PYTHONPATH", "")
  env["PYTHONPATH"] = f"{repo_path}{os.pathsep}{existing_pp}" if existing_pp else str(repo_path)
  started = time.monotonic()
  try:
    proc = subprocess.run(
        run_args,
        check=False,
        cwd=str(repo_path),
        capture_output=True,
        text=True,
        timeout=timeout,
        env=env,
    )
    elapsed_ms = int((time.monotonic() - started) * 1000)
    status = "passed" if proc.returncode == 0 else "failed"
    return {
        "status": status,
        "command": cmd_display,
        "exit_code": proc.returncode,
        "duration_ms": elapsed_ms,
        "output_excerpt": _tail_excerpt(proc.stdout, proc.stderr),
    }
  except subprocess.TimeoutExpired as exc:
    elapsed_ms = int((time.monotonic() - started) * 1000)
    out = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
    err = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
    return {
        "status": "timed_out",
        "command": cmd_display,
        "exit_code": None,
        "duration_ms": elapsed_ms,
        "output_excerpt": _tail_excerpt(out, f"{err}\nTimed out after {timeout}s"),
    }


def run_repo_checks(
    repo_path: Path,
    timeout: int = 120,
    test_cmd: str = "",
    lint_cmd: str = "",
    build_cmd: str = "",
) -> dict[str, Any]:
  """Detects and executes build, test, and lint checks safely."""
  repo_path = repo_path.resolve()
  stacks, plan = _detect_stack_commands(repo_path)

  eff_build = build_cmd or os.environ.get("EVAL_BUILD_CMD", "")
  eff_test = test_cmd or os.environ.get("EVAL_TEST_CMD", "")
  eff_lint = lint_cmd or os.environ.get("EVAL_LINT_CMD", "")

  results = {
      "build": _execute_check(repo_path, eff_build, plan["build"]["argv"], plan["build"]["skip_reason"], timeout),
      "test": _execute_check(repo_path, eff_test, plan["test"]["argv"], plan["test"]["skip_reason"], timeout),
      "lint": _execute_check(repo_path, eff_lint, plan["lint"]["argv"], plan["lint"]["skip_reason"], timeout),
  }

  return {
      "detected_stacks": stacks,
      "results": results,
  }


def main(argv: list[str] | None = None) -> int:
  parser = argparse.ArgumentParser(description="Run repository build/test/lint verification checks.")
  parser.add_argument("--repo", default=".", help="Path to repository root.")
  parser.add_argument("--timeout", type=int, default=120, help="Per-check timeout in seconds.")
  parser.add_argument("--test-cmd", default="", help="Explicit test command override.")
  parser.add_argument("--lint-cmd", default="", help="Explicit lint command override.")
  parser.add_argument("--build-cmd", default="", help="Explicit build command override.")
  parser.add_argument("--out", default="artifacts/repo-checks.json", help="Output JSON path.")
  args = parser.parse_args(argv)

  checks = run_repo_checks(
      repo_path=Path(args.repo),
      timeout=args.timeout,
      test_cmd=args.test_cmd,
      lint_cmd=args.lint_cmd,
      build_cmd=args.build_cmd,
  )

  out_path = Path(args.out)
  out_path.parent.mkdir(parents=True, exist_ok=True)
  serialized, _ = redact_secrets(json.dumps(checks, indent=2))
  out_path.write_text(serialized + "\n", encoding="utf-8")
  return 0


if __name__ == "__main__":
  sys.exit(main())
