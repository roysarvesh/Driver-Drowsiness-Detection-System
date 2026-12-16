#!/usr/bin/env python3
"""Deterministic git delta, AST symbol-drift, and static security extractor.

Inspired by GoogleCloudPlatform/devrel-demos/agents/repo-walkthrough
(fetch_repo.py) and adapted for post-push CI delta evaluation. Uses Python
standard library only.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ZERO_SHA = "0" * 40

SKIP_NOISE_SUBSTRINGS = (
    "node_modules/",
    "vendor/",
    "dist/",
    "build/",
    ".next/",
    "target/",
    ".venv/",
    "venv/",
    "__pycache__/",
    "artifacts/",
    ".min.js",
    ".min.css",
    ".map",
    ".d.ts",
    "package-lock.json",
    "pnpm-lock.yaml",
    "yarn.lock",
    "poetry.lock",
    "Cargo.lock",
    "go.sum",
)

BINARY_EXTENSIONS = frozenset({
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".webp",
    ".ico",
    ".svg",
    ".pdf",
    ".zip",
    ".tar",
    ".gz",
    ".woff",
    ".woff2",
    ".ttf",
    ".eot",
    ".mp4",
    ".wav",
    ".mp3",
    ".pyc",
    ".so",
    ".dll",
    ".exe",
})

DOC_OR_CONFIG_EXTENSIONS = frozenset({
    ".md",
    ".rst",
    ".txt",
    ".yml",
    ".yaml",
    ".toml",
    ".json",
    ".ini",
    ".cfg",
    ".conf",
    ".env",
    ".gitignore",
    ".gitattributes",
    ".tmpl",
})

ENTRY_FILENAMES = frozenset({
    "__init__.py",
    "main.py",
    "app.py",
    "server.py",
    "cli.py",
    "wsgi.py",
    "asgi.py",
    "index.ts",
    "index.js",
    "index.tsx",
    "main.go",
    "main.rs",
    "lib.rs",
    "skill.md",
})

SAFE_PLACEHOLDER_MARKERS = (
    "example",
    "placeholder",
    "dummy",
    "your_",
    "your-",
    "changeme",
    "redacted",
    "test_only",
    "fake_",
    "sample_",
    "xxxx",
    "****",
)

_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str], bool], ...] = (
    (
        "GOOGLE_API_KEY",
        re.compile(r"\bAIza[0-9A-Za-z\-_]{35}\b"),
        False,
    ),
    (
        "AWS_ACCESS_KEY",
        re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
        False,
    ),
    (
        "GITHUB_TOKEN",
        re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9_]{20,}|github_pat_[A-Za-z0-9_]{20,})\b"),
        False,
    ),
    (
        "API_SECRET_KEY",
        re.compile(r"\b(?:sk-(?:proj-|ant-|live_)?[A-Za-z0-9\-_]{20,}|xox[baprs]-[A-Za-z0-9\-]{15,})\b"),
        False,
    ),
    (
        "PRIVATE_KEY_HEADER",
        re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----"),
        False,
    ),
    (
        "HARDCODED_CREDENTIAL",
        re.compile(
            r"(?i)\b(password|passwd|api[_-]?key|secret[_-]?key|access[_-]?token|auth[_-]?token|client[_-]?secret)"
            r"\s*[:=]\s*([\"'])([^\"'\s${}<>]{8,})\2"
        ),
        True,
    ),
)

_NON_PY_SYMBOL_RE = re.compile(
    r"^\s*(?:export\s+)?(?:async\s+)?"
    r"(?:function\s+([A-Za-z_][A-Za-z0-9_]*)\s*\([^)]*\)"
    r"|class\s+([A-Za-z_][A-Za-z0-9_]*)"
    r"|interface\s+([A-Za-z_][A-Za-z0-9_]*)"
    r"|func\s+(?:\([^)]+\)\s*)?([A-Za-z_][A-Za-z0-9_]*)\s*\([^)]*\)"
    r"|pub\s+(?:async\s+)?fn\s+([A-Za-z_][A-Za-z0-9_]*)\s*\([^)]*\)"
    r"|fn\s+([A-Za-z_][A-Za-z0-9_]*)\s*\([^)]*\)"
    r"|def\s+([A-Za-z_][A-Za-z0-9_?!]*))"
)

_HUNK_HEADER_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@")

_SAFE_SUBPROCESS_SINK_RE = re.compile(r"subprocess\.(?:run|Popen|call|check_output|check_call)\([^)]*shell\s*=\s*True")
_OS_SYSTEM_RE = re.compile(r"\bos\.system\s*\(|\bchild_process\.exec\s*\(")
_DANGEROUS_EXEC_RE = re.compile(r"(?<![.\w])(?:eval|exec)\s*\(")
_UNSAFE_DESER_RE = re.compile(r"\bpickle\.loads?\s*\(|\byaml\.load\s*\(")
_SQL_INTERP_RE = re.compile(
    r"(?i)(?:f[\"']\s*(?:SELECT|INSERT|UPDATE|DELETE)\b[^\"']*\{|(?:SELECT|INSERT|UPDATE|DELETE)\b[^\"'\n]*\$\{)"
)
_TLS_DISABLED_RE = re.compile(
    r"verify\s*=\s*False\b|NODE_TLS_REJECT_UNAUTHORIZED\s*=\s*[\"']0[\"']|InsecureSkipVerify\s*:\s*true\b"
)
_GHA_WRITE_ALL_RE = re.compile(r"permissions\s*:\s*write-all\b")
_GHA_PR_TARGET_RE = re.compile(r"\bpull_request_target\s*:")
_GHA_UNTRUSTED_EXPR_RE = re.compile(
    r"\$\{\{\s*github\.event\.(?:issue|pull_request|comment|head_commit|commits|review)\.[^}]+\}\}"
)


@dataclass
class GitError(RuntimeError):
  """Raised when git inspection encounters an unrecoverable failure."""


def validate_git_ref(ref: str) -> str:
  """Validates a git ref or SHA to prevent git option injection."""
  cleaned = (ref or "").strip()
  if not cleaned:
    raise ValueError("Git ref must not be empty.")
  if cleaned.startswith("-"):
    raise ValueError(f"Invalid git ref (cannot start with '-'): {ref!r}")
  if any(ord(ch) < 32 or ord(ch) == 127 for ch in cleaned):
    raise ValueError(f"Invalid control character in git ref: {ref!r}")
  if any(ch.isspace() for ch in cleaned):
    raise ValueError(f"Invalid whitespace in git ref: {ref!r}")
  return cleaned


def _is_safe_placeholder(value: str) -> bool:
  lowered = value.lower()
  if lowered.startswith("<redacted:") and lowered.endswith(">"):
    return True
  return any(marker in lowered for marker in SAFE_PLACEHOLDER_MARKERS)


def redact_secrets(text: str) -> tuple[str, list[dict[str, Any]]]:
  """Redacts known secret patterns in `text` and returns (redacted, detections)."""
  if not text:
    return text, []

  detections: list[dict[str, Any]] = []
  redacted = text

  for secret_type, pattern, is_assignment in _SECRET_PATTERNS:
    if not is_assignment:
      def _replace_direct(match: re.Match[str], stype: str = secret_type) -> str:
        raw = match.group(0)
        detections.append({"type": stype, "length": len(raw)})
        return f"<REDACTED:{stype}:len={len(raw)}>"

      redacted = pattern.sub(_replace_direct, redacted)
    else:
      def _replace_assign(match: re.Match[str], stype: str = secret_type) -> str:
        key_name = match.group(1)
        quote = match.group(2)
        val = match.group(3)
        if _is_safe_placeholder(val):
          return match.group(0)
        detections.append({"type": stype, "key": key_name, "length": len(val)})
        sep = ": " if ":" in match.group(0).split(val)[0] else " = "
        return f"{key_name}{sep}{quote}<REDACTED:{stype}:len={len(val)}>{quote}"

      redacted = pattern.sub(_replace_assign, redacted)

  return redacted, detections


def _run_git(repo_path: Path, args: list[str], check: bool = True) -> subprocess.CompletedProcess[str]:
  cmd = ["git", "-c", "core.quotePath=false", "-C", str(repo_path), *args]
  proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
  if check and proc.returncode != 0:
    raise GitError(f"Command {' '.join(cmd)} failed ({proc.returncode}): {proc.stderr.strip()}")
  return proc


def _commit_exists(repo_path: Path, ref: str) -> bool:
  if not ref or ref == ZERO_SHA:
    return False
  proc = _run_git(repo_path, ["cat-file", "-e", f"{ref}^{{commit}}"], check=False)
  return proc.returncode == 0


def resolve_git_range(repo_path: Path, base_ref: str, head_ref: str) -> dict[str, Any]:
  """Resolves base and head commits safely across pushes, shallow clones, and initial commits."""
  req_base = validate_git_ref(base_ref) if base_ref else ZERO_SHA
  req_head = validate_git_ref(head_ref) if head_ref else "HEAD"

  head_proc = _run_git(repo_path, ["rev-parse", "--verify", f"{req_head}^{{commit}}"], check=False)
  if head_proc.returncode != 0:
    head_proc = _run_git(repo_path, ["rev-parse", "--verify", "HEAD^{commit}"], check=True)
  resolved_head = head_proc.stdout.strip()

  shallow_proc = _run_git(repo_path, ["rev-parse", "--is-shallow-repository"], check=False)
  is_shallow = shallow_proc.returncode == 0 and shallow_proc.stdout.strip().lower() == "true"

  fallback_reason = ""
  resolved_base = ""

  if req_base != ZERO_SHA and _commit_exists(repo_path, req_base):
    rev_base = _run_git(repo_path, ["rev-parse", "--verify", f"{req_base}^{{commit}}"])
    resolved_base = rev_base.stdout.strip()
  else:
    if req_base == ZERO_SHA:
      for candidate in ("origin/main", "origin/master", "main", "master"):
        if _commit_exists(repo_path, candidate):
          mb = _run_git(repo_path, ["merge-base", candidate, resolved_head], check=False)
          if mb.returncode == 0:
            cand_sha = mb.stdout.strip()
            if cand_sha and cand_sha != resolved_head:
              resolved_base = cand_sha
              fallback_reason = f"new_branch_merge_base:{candidate}"
              break

    if not resolved_base:
      parent_proc = _run_git(repo_path, ["rev-parse", "--verify", f"{resolved_head}~1^{{commit}}"], check=False)
      if parent_proc.returncode == 0:
        resolved_base = parent_proc.stdout.strip()
        fallback_reason = (
            "parent_commit_fallback"
            if req_base == ZERO_SHA
            else "missing_base_parent_fallback"
        )
      else:
        empty_tree = _run_git(repo_path, ["hash-object", "-t", "tree", "/dev/null"]).stdout.strip()
        resolved_base = empty_tree
        fallback_reason = "initial_commit_empty_tree"

  diff_names = _run_git(
      repo_path,
      ["diff", "--name-only", resolved_base, resolved_head, "--"],
      check=True,
  ).stdout.splitlines()

  zero_diff = (resolved_base == resolved_head) or (len([line for line in diff_names if line.strip()]) == 0)

  commits: list[dict[str, str]] = []
  if not zero_diff:
    if fallback_reason == "initial_commit_empty_tree":
      log_range = [resolved_head]
    else:
      log_range = [f"{resolved_base}..{resolved_head}"]
    log_proc = _run_git(
        repo_path,
        ["log", "-n", "20", "--format=%H%x1f%an%x1f%aI%x1f%s", *log_range],
        check=False,
    )
    for row in log_proc.stdout.splitlines():
      parts = row.split("\x1f")
      if len(parts) == 4:
        commits.append({
            "sha": parts[0][:12],
            "author": parts[1],
            "date": parts[2],
            "subject": redact_secrets(parts[3])[0],
        })

  return {
      "repo_name": repo_path.resolve().name,
      "requested_base": req_base,
      "requested_head": req_head,
      "resolved_base": resolved_base,
      "resolved_head": resolved_head,
      "fallback_reason": fallback_reason,
      "is_shallow": is_shallow,
      "zero_diff": zero_diff,
      "commit_count": len(commits),
      "commits": commits,
  }


def is_noise_path(rel_path: str) -> bool:
  lowered = rel_path.lower().replace("\\", "/")
  return any(sub in lowered for sub in SKIP_NOISE_SUBSTRINGS)


def is_binary_path(rel_path: str) -> bool:
  suffix = Path(rel_path).suffix.lower()
  return suffix in BINARY_EXTENSIONS


def classify_layer(rel_path: str) -> tuple[str, bool]:
  """Classifies a file into an architectural layer and detects entry points."""
  norm = rel_path.replace("\\", "/").lower()
  name = Path(norm).name

  is_test = (
      "/tests/" in f"/{norm}"
      or "/test/" in f"/{norm}"
      or "/__tests__/" in f"/{norm}"
      or name.startswith("test_")
      or name.endswith(("_test.py", ".test.ts", ".test.js", ".test.tsx", ".spec.ts", ".spec.js", ".spec.tsx"))
  )
  if is_test:
    return "tests", False

  if (
      norm.startswith(".github/")
      or name in {"dockerfile", "makefile", "pyproject.toml", "package.json", ".gitignore", ".gitattributes"}
      or name.startswith("requirements")
      or Path(norm).suffix in DOC_OR_CONFIG_EXTENSIONS
  ):
    return "config_ci", name == "skill.md"

  is_entry = name in ENTRY_FILENAMES or any(tok in norm for tok in ("/cli/", "/routes/", "/api/", "/handlers/"))
  if is_entry or any(tok in norm for tok in ("cli", "server", "api", "router", "endpoint", "handler")):
    return "entry", is_entry
  if any(tok in norm for tok in ("engine", "runner", "orchestrator", "eval", "pipeline", "scheduler")):
    return "engine", False
  if any(tok in norm for tok in ("flow", "stream", "event", "queue", "hook", "middleware", "delta")):
    return "flows", False
  if any(tok in norm for tok in ("adapter", "client", "store", "db", "storage", "model", "tool", "check", "util", "helper")):
    return "capabilities", False
  return "domain", False


def _format_py_args(args: ast.arguments) -> str:
  parts: list[str] = []
  posonly = getattr(args, "posonlyargs", [])
  regular = list(args.args)
  all_pos = posonly + regular
  num_defaults = len(args.defaults)
  default_offset = len(all_pos) - num_defaults

  for idx, arg in enumerate(all_pos):
    if idx == len(posonly) and posonly:
      parts.append("/")
    text = arg.arg
    if idx >= default_offset:
      text += "=<default>"
    parts.append(text)

  if args.vararg:
    parts.append(f"*{args.vararg.arg}")
  elif args.kwonlyargs:
    parts.append("*")

  for kwarg, kwdefault in zip(args.kwonlyargs, args.kw_defaults):
    item = kwarg.arg
    if kwdefault is not None:
      item += "=<default>"
    parts.append(item)

  if args.kwarg:
    parts.append(f"**{args.kwarg.arg}")
  return ", ".join(parts)


def extract_symbols(rel_path: str, source: str) -> dict[str, str]:
  """Extracts symbol signatures for Python (via AST) and other code files (via regex)."""
  if not source or is_binary_path(rel_path):
    return {}

  suffix = Path(rel_path).suffix.lower()
  symbols: dict[str, str] = {}

  if suffix == ".py":
    try:
      tree = ast.parse(source)
    except SyntaxError:
      return {}
    for node in tree.body:
      if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        prefix = "async " if isinstance(node, ast.AsyncFunctionDef) else ""
        symbols[node.name] = f"{prefix}{node.name}({_format_py_args(node.args)})"
      elif isinstance(node, ast.ClassDef):
        symbols[node.name] = f"class {node.name}"
        for child in node.body:
          if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
            qual = f"{node.name}.{child.name}"
            prefix = "async " if isinstance(child, ast.AsyncFunctionDef) else ""
            symbols[qual] = f"{prefix}{qual}({_format_py_args(child.args)})"
    return dict(sorted(symbols.items()))

  if suffix in {".ts", ".tsx", ".js", ".mjs", ".go", ".rs", ".java", ".kt", ".rb", ".cs", ".sh"}:
    for raw_line in source.splitlines()[:400]:
      stripped = raw_line.strip()
      match = _NON_PY_SYMBOL_RE.search(stripped)
      if match:
        name = next((grp for grp in match.groups() if grp), "")
        if name:
          symbols[name] = stripped[:100]
  return dict(sorted(symbols.items()))


def _compute_symbol_delta(base_syms: dict[str, str], head_syms: dict[str, str]) -> dict[str, Any]:
  base_keys = set(base_syms)
  head_keys = set(head_syms)
  added = sorted(head_keys - base_keys)
  removed = sorted(base_keys - head_keys)
  sig_changed = [
      {"symbol": sym, "before": base_syms[sym], "after": head_syms[sym]}
      for sym in sorted(base_keys & head_keys)
      if base_syms[sym] != head_syms[sym]
  ]
  return {
      "added": added[:20],
      "removed": removed[:20],
      "signature_changed": sig_changed[:20],
  }


def _read_git_blob(repo_path: Path, rev: str, rel_path: str) -> str:
  if not rev or rev == ZERO_SHA:
    return ""
  proc = subprocess.run(
      ["git", "-c", "core.quotePath=false", "-C", str(repo_path), "show", f"{rev}:{rel_path}"],
      check=False,
      capture_output=True,
      text=True,
      errors="replace",
  )
  return proc.stdout if proc.returncode == 0 else ""


def parse_unified_hunks(patch_text: str, max_hunk_lines: int) -> tuple[list[tuple[int, str]], str]:
  """Parses added lines with exact head line numbers and builds a bounded redacted diff excerpt."""
  added_lines: list[tuple[int, str]] = []
  excerpt_lines: list[str] = []
  cur_head_line = 0
  in_hunk = False

  for raw in patch_text.splitlines():
    hunk_match = _HUNK_HEADER_RE.match(raw)
    if hunk_match:
      cur_head_line = int(hunk_match.group(1))
      in_hunk = True
      if len(excerpt_lines) < max_hunk_lines:
        excerpt_lines.append(raw[:140])
      continue

    if not in_hunk:
      continue

    if raw.startswith("+") and not raw.startswith("+++"):
      added_lines.append((cur_head_line, raw[1:]))
      cur_head_line += 1
    elif raw.startswith(" "):
      cur_head_line += 1

    if len(excerpt_lines) < max_hunk_lines:
      excerpt_lines.append(raw[:140])

  redacted_excerpt, _ = redact_secrets("\n".join(excerpt_lines))
  return added_lines, redacted_excerpt


def _scan_line_for_risks(
    rel_path: str,
    line_no: int,
    line_text: str,
    origin: str,
    layer: str,
    is_workflow: bool,
) -> list[dict[str, Any]]:
  findings: list[dict[str, Any]] = []
  redacted_line, secret_hits = redact_secrets(line_text)
  stripped = line_text.strip()

  for hit in secret_hits:
    findings.append({
        "dimension": "security",
        "severity": "blocker" if origin == "introduced_by_push" else "warning",
        "origin": origin,
        "rule": f"secret_{hit['type'].lower()}",
        "title": f"Potential hardcoded secret ({hit['type']}) in {rel_path}",
        "description": (
            f"Detected pattern matching {hit['type']} on line {line_no}. "
            "Secret value was automatically redacted from artifacts."
        ),
        "path": rel_path,
        "line": line_no,
        "symbol": None,
        "snippet": redacted_line.strip()[:160],
        "recommendation": "Remove hardcoded credentials immediately, rotate the exposed secret, and read from environment/GitHub Secrets.",
    })

  # Skip static code-sink checks inside test files or comment-only lines to avoid false positives.
  if layer == "tests" or stripped.startswith(("#", "//", "/*", "*")):
    return findings

  if _SAFE_SUBPROCESS_SINK_RE.search(line_text) or _OS_SYSTEM_RE.search(line_text):
    findings.append({
        "dimension": "security",
        "severity": "critical" if origin == "introduced_by_push" else "info",
        "origin": origin,
        "rule": "command_execution_shell",
        "title": f"Shell command execution sink in {rel_path}",
        "description": f"Line {line_no} invokes a shell-backed command execution API (`shell=True` / `os.system` / `child_process.exec`).",
        "path": rel_path,
        "line": line_no,
        "symbol": None,
        "snippet": redacted_line.strip()[:160],
        "recommendation": "Use argument-list invocation (`shell=False` / `execFile`) and validate any untrusted inputs.",
    })

  if _DANGEROUS_EXEC_RE.search(line_text):
    findings.append({
        "dimension": "security",
        "severity": "critical" if origin == "introduced_by_push" else "info",
        "origin": origin,
        "rule": "dynamic_code_execution",
        "title": f"Dynamic code execution (`eval`/`exec`) in {rel_path}",
        "description": f"Line {line_no} calls `eval()` or `exec()`, creating code-injection risk if inputs are externally influenced.",
        "path": rel_path,
        "line": line_no,
        "symbol": None,
        "snippet": redacted_line.strip()[:160],
        "recommendation": "Replace `eval`/`exec` with safe parsing (`ast.literal_eval`, `json.loads`, or explicit dispatch tables).",
    })

  if _UNSAFE_DESER_RE.search(line_text) and "SafeLoader" not in line_text and "CSafeLoader" not in line_text:
    findings.append({
        "dimension": "security",
        "severity": "critical" if origin == "introduced_by_push" else "info",
        "origin": origin,
        "rule": "unsafe_deserialization",
        "title": f"Unsafe deserialization in {rel_path}",
        "description": f"Line {line_no} uses `pickle.load(s)` or unguarded `yaml.load()`.",
        "path": rel_path,
        "line": line_no,
        "symbol": None,
        "snippet": redacted_line.strip()[:160],
        "recommendation": "Use `yaml.safe_load()` or JSON serialization instead of untrusted `pickle`/`yaml.load`.",
    })

  if _SQL_INTERP_RE.search(line_text):
    findings.append({
        "dimension": "security",
        "severity": "critical" if origin == "introduced_by_push" else "info",
        "origin": origin,
        "rule": "sql_string_interpolation",
        "title": f"Interpolated SQL query string in {rel_path}",
        "description": f"Line {line_no} interpolates variables directly into a SQL statement.",
        "path": rel_path,
        "line": line_no,
        "symbol": None,
        "snippet": redacted_line.strip()[:160],
        "recommendation": "Use parameterized SQL queries / bound placeholders instead of string interpolation.",
    })

  if _TLS_DISABLED_RE.search(line_text):
    findings.append({
        "dimension": "security",
        "severity": "warning" if origin == "introduced_by_push" else "info",
        "origin": origin,
        "rule": "tls_verification_disabled",
        "title": f"TLS certificate verification disabled in {rel_path}",
        "description": f"Line {line_no} disables SSL/TLS verification.",
        "path": rel_path,
        "line": line_no,
        "symbol": None,
        "snippet": redacted_line.strip()[:160],
        "recommendation": "Keep TLS verification enabled and supply custom CA bundles when needed.",
    })

  if is_workflow:
    if _GHA_WRITE_ALL_RE.search(line_text):
      findings.append({
          "dimension": "security",
          "severity": "critical" if origin == "introduced_by_push" else "warning",
          "origin": origin,
          "rule": "gha_write_all_permissions",
          "title": f"Overly broad GitHub Actions `write-all` permissions in {rel_path}",
          "description": f"Line {line_no} grants `permissions: write-all` to the workflow token.",
          "path": rel_path,
          "line": line_no,
          "symbol": None,
          "snippet": redacted_line.strip()[:160],
          "recommendation": "Restrict `permissions` to least-privilege scopes such as `contents: read`.",
      })
    if _GHA_PR_TARGET_RE.search(line_text):
      findings.append({
          "dimension": "security",
          "severity": "warning" if origin == "introduced_by_push" else "info",
          "origin": origin,
          "rule": "gha_pull_request_target",
          "title": f"`pull_request_target` trigger used in {rel_path}",
          "description": f"Line {line_no} uses `pull_request_target`, which runs with write permissions and secrets on fork PRs if head code is checked out.",
          "path": rel_path,
          "line": line_no,
          "symbol": None,
          "snippet": redacted_line.strip()[:160],
          "recommendation": "Prefer `pull_request` or isolate untrusted PR metadata before running code.",
      })
    if _GHA_UNTRUSTED_EXPR_RE.search(line_text):
      findings.append({
          "dimension": "security",
          "severity": "critical" if origin == "introduced_by_push" else "warning",
          "origin": origin,
          "rule": "gha_untrusted_expression_interpolation",
          "title": f"Untrusted GitHub event expression in {rel_path}",
          "description": f"Line {line_no} references user-controlled `github.event.*` fields directly; inside `run:` blocks this allows shell injection.",
          "path": rel_path,
          "line": line_no,
          "symbol": None,
          "snippet": redacted_line.strip()[:160],
          "recommendation": "Bind event expressions through step `env:` variables and quote them as `\"$VAR\"`.",
      })

  return findings


def scan_static_risks_with_origin(
    rel_path: str,
    base_source: str,
    head_source: str,
    added_lines: list[tuple[int, str]],
    layer: str,
) -> list[dict[str, Any]]:
  """Scans file changes and separates push-introduced risks from pre-existing baseline issues."""
  findings: list[dict[str, Any]] = []
  norm_path = rel_path.replace("\\", "/")
  is_workflow = norm_path.startswith(".github/workflows/") and norm_path.endswith((".yml", ".yaml"))
  effective_layer = "tests" if norm_path.endswith("/scripts/extract_delta.py") else layer

  added_line_nums = {ln for ln, _ in added_lines}

  for line_no, line_text in added_lines:
    findings.extend(_scan_line_for_risks(rel_path, line_no, line_text, "introduced_by_push", effective_layer, is_workflow))

  if head_source and base_source:
    base_line_set = {line.strip() for line in base_source.splitlines() if line.strip()}
    pre_existing_count = 0
    for idx, line_text in enumerate(head_source.splitlines(), start=1):
      if idx in added_line_nums:
        continue
      if line_text.strip() in base_line_set:
        hits = _scan_line_for_risks(rel_path, idx, line_text, "pre_existing", effective_layer, is_workflow)
        for hit in hits:
          if pre_existing_count >= 10:
            break
          findings.append(hit)
          pre_existing_count += 1

  return findings


def pair_tests_with_sources(changed_files: list[dict[str, Any]]) -> list[str]:
  """Identifies modified/added production code files that lack accompanying test updates."""
  changed_test_paths = [
      item["path"].lower()
      for item in changed_files
      if item["layer"] == "tests" and item["status"] in {"added", "modified", "renamed"}
  ]
  any_tests_changed = len(changed_test_paths) > 0

  untested: list[str] = []
  for item in changed_files:
    if item["status"] not in {"added", "modified"}:
      continue
    if item["layer"] in {"tests", "config_ci"}:
      continue
    if item["is_binary"] or item["is_noise"]:
      continue
    # Only flag files with real code modifications
    if item["additions"] == 0 and item["deletions"] == 0:
      continue

    stem = Path(item["path"]).stem.lower()
    stem_matched = any(stem in test_path for test_path in changed_test_paths)
    if not stem_matched and (
        not any_tests_changed
        or item["symbol_delta"]["added"]
        or item["symbol_delta"]["signature_changed"]
        or item["additions"] >= 15
    ):
      untested.append(item["path"])

  return untested


def extract_delta(
    repo_path: Path,
    base_sha: str,
    head_sha: str,
    max_files: int = 40,
    max_hunk_lines: int = 60,
) -> dict[str, Any]:
  """Extracts complete structured git delta, symbol diffs, and static findings."""
  repo_path = repo_path.resolve()
  git_meta = resolve_git_range(repo_path, base_sha, head_sha)
  r_base = git_meta["resolved_base"]
  r_head = git_meta["resolved_head"]

  if git_meta["zero_diff"]:
    return {
        "git": git_meta,
        "overview": {
            "files_changed": 0,
            "additions": 0,
            "deletions": 0,
            "layers_touched": {},
            "entry_points_touched": [],
            "untested_source_files": [],
        },
        "files": [],
        "static_findings": [],
    }

  status_proc = _run_git(repo_path, ["diff", "--name-status", "--no-renames", r_base, r_head, "--"])
  numstat_proc = _run_git(repo_path, ["diff", "--numstat", "--no-renames", r_base, r_head, "--"])

  status_map: dict[str, str] = {}
  status_labels = {"A": "added", "M": "modified", "D": "deleted", "T": "type_changed"}
  for row in status_proc.stdout.splitlines():
    parts = row.split("\t", 1)
    if len(parts) == 2:
      code = parts[0][:1]
      status_map[parts[1]] = status_labels.get(code, "modified")

  numstat_map: dict[str, tuple[int, int, bool]] = {}
  for row in numstat_proc.stdout.splitlines():
    parts = row.split("\t")
    if len(parts) == 3:
      add_raw, del_raw, path_str = parts
      is_bin = add_raw == "-" or del_raw == "-"
      add_val = 0 if is_bin else int(add_raw)
      del_val = 0 if is_bin else int(del_raw)
      numstat_map[path_str] = (add_val, del_val, is_bin)

  all_paths = list(status_map.keys())
  # Prioritize production code and workflows over noise/lockfiles
  all_paths.sort(
      key=lambda p: (
          is_noise_path(p),
          is_binary_path(p),
          classify_layer(p)[0] == "config_ci",
          p,
      )
  )

  total_additions = sum(v[0] for v in numstat_map.values())
  total_deletions = sum(v[1] for v in numstat_map.values())
  layers_touched: dict[str, int] = {}
  entry_points_touched: list[str] = []
  file_records: list[dict[str, Any]] = []
  all_static_findings: list[dict[str, Any]] = []

  for rel_path in all_paths:
    layer, is_entry = classify_layer(rel_path)
    layers_touched[layer] = layers_touched.get(layer, 0) + 1
    if is_entry:
      entry_points_touched.append(rel_path)

  for rel_path in all_paths[:max_files]:
    layer, is_entry = classify_layer(rel_path)
    status = status_map.get(rel_path, "modified")
    additions, deletions, num_bin = numstat_map.get(rel_path, (0, 0, False))
    binary = num_bin or is_binary_path(rel_path)
    noise = is_noise_path(rel_path)

    symbol_delta: dict[str, Any] = {"added": [], "removed": [], "signature_changed": []}
    diff_excerpt = ""

    if not binary and not noise:
      base_source = "" if status == "added" else _read_git_blob(repo_path, r_base, rel_path)
      head_source = "" if status == "deleted" else _read_git_blob(repo_path, r_head, rel_path)
      base_syms = extract_symbols(rel_path, base_source)
      head_syms = extract_symbols(rel_path, head_source)
      symbol_delta = _compute_symbol_delta(base_syms, head_syms)

      patch_proc = subprocess.run(
          [
              "git",
              "-c",
              "core.quotePath=false",
              "-C",
              str(repo_path),
              "diff",
              "--unified=2",
              "--no-renames",
              r_base,
              r_head,
              "--",
              rel_path,
          ],
          check=False,
          capture_output=True,
          text=True,
          errors="replace",
      )
      added_lines, diff_excerpt = parse_unified_hunks(patch_proc.stdout, max_hunk_lines=max_hunk_lines)

      if status != "deleted":
        all_static_findings.extend(
            scan_static_risks_with_origin(rel_path, base_source, head_source, added_lines, layer)
        )

    file_records.append({
        "path": rel_path,
        "status": status,
        "layer": layer,
        "is_entry_point": is_entry,
        "is_binary": binary,
        "is_noise": noise,
        "additions": additions,
        "deletions": deletions,
        "symbol_delta": symbol_delta,
        "diff_excerpt": diff_excerpt,
    })

  untested_sources = pair_tests_with_sources(file_records)

  return {
      "git": git_meta,
      "overview": {
          "files_changed": len(all_paths),
          "files_inspected": len(file_records),
          "additions": total_additions,
          "deletions": total_deletions,
          "layers_touched": layers_touched,
          "entry_points_touched": entry_points_touched,
          "untested_source_files": untested_sources,
      },
      "files": file_records,
      "static_findings": all_static_findings,
  }


def main(argv: list[str] | None = None) -> int:
  parser = argparse.ArgumentParser(description="Extract redacted codebase git delta and static risks.")
  parser.add_argument("--repo", default=".", help="Path to target git repository.")
  parser.add_argument("--base-sha", default="HEAD~1", help="Base git ref or SHA (default: HEAD~1).")
  parser.add_argument("--head-sha", default="HEAD", help="Head git ref or SHA (default: HEAD).")
  parser.add_argument("--max-files", type=int, default=40, help="Maximum changed files to inspect deeply.")
  parser.add_argument("--max-hunk-lines", type=int, default=60, help="Maximum unified diff lines per file excerpt.")
  parser.add_argument("--out", default="artifacts/delta-context.json", help="Output JSON file path.")
  args = parser.parse_args(argv)

  try:
    delta = extract_delta(
        repo_path=Path(args.repo),
        base_sha=args.base_sha,
        head_sha=args.head_sha,
        max_files=args.max_files,
        max_hunk_lines=args.max_hunk_lines,
    )
  except (ValueError, GitError) as exc:
    print(f"Error extracting delta: {exc}", file=sys.stderr)
    return 1

  out_path = Path(args.out)
  out_path.parent.mkdir(parents=True, exist_ok=True)
  serialized, _ = redact_secrets(json.dumps(delta, indent=2))
  out_path.write_text(serialized + "\n", encoding="utf-8")
  return 0


if __name__ == "__main__":
  sys.exit(main())
