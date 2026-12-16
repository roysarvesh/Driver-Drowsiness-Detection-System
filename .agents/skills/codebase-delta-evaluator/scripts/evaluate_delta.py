#!/usr/bin/env python3
"""Hybrid Stage-1 + Stage-2 Agentic Codebase Delta Evaluator.

Consumes git delta context (`extract_delta.py`), verification results
(`run_repo_checks.py`), `SKILL.md`, and `references/evaluation-rubric.md`
to produce grounded JSON + Markdown evaluation reports.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib import error as urllib_error
from urllib import request as urllib_request

SCRIPT_DIR = Path(__file__).resolve().parent
SKILL_DIR = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
  sys.path.insert(0, str(SCRIPT_DIR))

from extract_delta import extract_delta, redact_secrets
from run_repo_checks import run_repo_checks

DIMENSIONS = ("behavioral", "architecture", "security", "testing")
SEVERITY_PENALTY = {"blocker": 45, "critical": 30, "warning": 12, "info": 0}
SEVERITY_RANK = {"blocker": 0, "critical": 1, "warning": 2, "info": 3}
WEIGHTS = {"behavioral": 0.30, "security": 0.30, "testing": 0.20, "architecture": 0.20}


def _load_text(path: Path) -> str:
  return path.read_text(encoding="utf-8") if path.exists() else ""


def _build_system_prompt() -> str:
  skill_md = _load_text(SKILL_DIR / "SKILL.md")
  rubric_md = _load_text(SKILL_DIR / "references" / "evaluation-rubric.md")
  return (
      "You are an expert Staff Software Engineer & Security Reviewer acting as the "
      "Agentic Codebase Delta Evaluator.\n\n"
      "Follow the skill contract and rubric strictly. Return ONLY a single valid JSON object "
      "with keys: `summary`, `dimensions` (containing `behavioral`, `architecture`, `security`, "
      "`testing`, each with `score` 0-100, `status` pass|warn|fail, `summary`), and `findings` "
      "(array of `{dimension, severity, origin, title, description, evidence: {path, line, symbol, snippet}, "
      "recommendation}`).\n\n"
      "Critical rules:\n"
      "1. Separate `introduced_by_push` issues from `pre_existing` issues.\n"
      "2. Ground every finding in exact file paths, symbol names, diff hunks, or check output.\n"
      "3. Never output raw secret values; preserve `<REDACTED:...>` placeholders.\n\n"
      f"=== SKILL.MD ===\n{skill_md[:6000]}\n\n"
      f"=== RUBRIC ===\n{rubric_md[:6000]}\n"
  )


def build_deterministic_findings(delta: dict[str, Any], checks: dict[str, Any]) -> list[dict[str, Any]]:
  """Constructs Stage-1 deterministic findings across all 4 rubric dimensions."""
  findings: list[dict[str, Any]] = []

  # 1. Static security & secret findings from extract_delta.py
  for item in delta.get("static_findings", []):
    findings.append({
        "dimension": item.get("dimension", "security"),
        "severity": item.get("severity", "warning"),
        "origin": item.get("origin", "introduced_by_push"),
        "rule": item.get("rule", "static_risk"),
        "title": item.get("title", "Static risk detected"),
        "description": item.get("description", ""),
        "evidence": {
            "path": item.get("path", ""),
            "line": item.get("line"),
            "symbol": item.get("symbol"),
            "snippet": item.get("snippet", ""),
        },
        "recommendation": item.get("recommendation", "Inspect and remediate the flagged line."),
    })

  # 2. Architectural & behavioral symbol-drift findings
  for file_rec in delta.get("files", []):
    rel_path = file_rec.get("path", "")
    layer = file_rec.get("layer", "domain")
    status = file_rec.get("status", "modified")
    is_entry = bool(file_rec.get("is_entry_point"))
    sym_delta = file_rec.get("symbol_delta", {})

    if layer not in {"tests", "config_ci"} and status != "deleted":
      removed_syms = sym_delta.get("removed", [])
      if removed_syms:
        sev = "critical" if is_entry else "warning"
        findings.append({
            "dimension": "architecture",
            "severity": sev,
            "origin": "introduced_by_push",
            "rule": "symbol_removed",
            "title": f"Removed public/module symbol(s) in {rel_path}",
            "description": (
                f"Symbols removed between base and head in {rel_path}: "
                + ", ".join(f"`{s}`" for s in removed_syms[:6])
            ),
            "evidence": {
                "path": rel_path,
                "line": None,
                "symbol": removed_syms[0],
                "snippet": file_rec.get("diff_excerpt", "")[:240],
            },
            "recommendation": "Confirm downstream callers and external consumers no longer import or call the removed symbols.",
        })

      sig_changes = sym_delta.get("signature_changed", [])
      for sc in sig_changes[:5]:
        findings.append({
            "dimension": "architecture",
            "severity": "warning",
            "origin": "introduced_by_push",
            "rule": "signature_changed",
            "title": f"Function/method signature changed for `{sc['symbol']}` in {rel_path}",
            "description": f"Signature changed from `{sc['before']}` to `{sc['after']}`.",
            "evidence": {
                "path": rel_path,
                "line": None,
                "symbol": sc["symbol"],
                "snippet": f"- {sc['before']}\n+ {sc['after']}",
            },
            "recommendation": "Verify all call sites and tests reflect the updated parameter contract or keep backward-compatible defaults.",
        })

      if file_rec.get("additions", 0) > 500:
        findings.append({
            "dimension": "architecture",
            "severity": "warning",
            "origin": "introduced_by_push",
            "rule": "oversized_file_addition",
            "title": f"Large single-file addition (+{file_rec['additions']} lines) in {rel_path}",
            "description": f"{rel_path} grew by {file_rec['additions']} lines in a single push, which may reduce modularity.",
            "evidence": {
                "path": rel_path,
                "line": None,
                "symbol": None,
                "snippet": "",
            },
            "recommendation": "Consider decomposing large modules into smaller cohesive helpers with clear layer boundaries.",
        })

    if status == "deleted" and layer not in {"tests", "config_ci"} and is_entry:
      findings.append({
          "dimension": "behavioral",
          "severity": "warning",
          "origin": "introduced_by_push",
          "rule": "entry_point_deleted",
          "title": f"Entry-point module deleted: {rel_path}",
          "description": f"Entry-point file `{rel_path}` was deleted in this push.",
          "evidence": {"path": rel_path, "line": None, "symbol": None, "snippet": ""},
          "recommendation": "Ensure documentation, CLI wiring, and downstream scripts no longer reference the removed entry point.",
      })

  # 3. Repository verification check findings (test, build, lint)
  check_results = checks.get("results", {})
  for kind in ("build", "test", "lint"):
    res = check_results.get(kind, {})
    st = res.get("status", "skipped")
    if st in {"failed", "timed_out"}:
      sev = "blocker" if kind in {"build", "test"} else "warning"
      findings.append({
          "dimension": "testing",
          "severity": sev,
          "origin": "introduced_by_push",
          "rule": f"check_{kind}_{st}",
          "title": f"Repository `{kind}` check {st}",
          "description": f"Command `{res.get('command', '')}` exited with status `{st}` (code={res.get('exit_code')}).",
          "evidence": {
              "path": "",
              "line": None,
              "symbol": None,
              "snippet": res.get("output_excerpt", "")[:500],
          },
          "recommendation": f"Fix the failing `{kind}` check before merging or deploying this push.",
      })

  # 4. Untested source file coverage delta
  untested = delta.get("overview", {}).get("untested_source_files", [])
  if untested:
    findings.append({
        "dimension": "testing",
        "severity": "warning",
        "origin": "introduced_by_push",
        "rule": "untested_source_delta",
        "title": f"{len(untested)} modified production module(s) lack matching test updates",
        "description": "Modified source files without corresponding test updates in this push: " + ", ".join(f"`{p}`" for p in untested[:8]),
        "evidence": {
            "path": untested[0],
            "line": None,
            "symbol": None,
            "snippet": "",
        },
        "recommendation": "Add or update unit/integration tests covering the changed behaviors and edge cases.",
    })

  return findings


def _strip_json_fences(raw_text: str) -> str:
  cleaned = raw_text.strip()
  if cleaned.startswith("```"):
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
  return cleaned.strip()


def _build_llm_user_payload(delta: dict[str, Any], checks: dict[str, Any], stage1_findings: list[dict[str, Any]]) -> str:
  compact_files = []
  for f in delta.get("files", [])[:25]:
    compact_files.append({
        "path": f["path"],
        "status": f["status"],
        "layer": f["layer"],
        "is_entry_point": f["is_entry_point"],
        "additions": f["additions"],
        "deletions": f["deletions"],
        "symbol_delta": f["symbol_delta"],
        "diff_excerpt": f["diff_excerpt"][:1800],
    })
  payload = {
      "git": delta.get("git", {}),
      "overview": delta.get("overview", {}),
      "checks": checks,
      "stage1_findings": stage1_findings,
      "changed_files": compact_files,
  }
  serialized, _ = redact_secrets(json.dumps(payload, indent=2))
  return (
      "Evaluate the following codebase delta between the earlier baseline and the present commit.\n"
      "Preserve deterministic `stage1_findings` for security/secrets/checks and add any deeper "
      "semantic behavioral, architectural, security, or testing findings grounded in the diff.\n\n"
      + serialized[:50000]
  )


def call_llm_evaluator(
    delta: dict[str, Any],
    checks: dict[str, Any],
    stage1_findings: list[dict[str, Any]],
    model: str,
    no_llm: bool = False,
) -> tuple[str, str, dict[str, Any] | None, str]:
  """Calls Gemini or OpenAI REST APIs via stdlib urllib; falls back cleanly when unavailable."""
  if no_llm:
    return "deterministic_fallback", "deterministic-v1", None, "LLM evaluation disabled (--no-llm)."

  gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
  openai_key = os.environ.get("OPENAI_API_KEY", "").strip()

  system_prompt = _build_system_prompt()
  user_prompt = _build_llm_user_payload(delta, checks, stage1_findings)

  if gemini_key:
    eff_model = model or "gemini-2.5-flash"
    endpoint = f"https://generativelanguage.googleapis.com/v1beta/models/{eff_model}:generateContent"
    body = {
        "systemInstruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
        "generationConfig": {
            "temperature": 0.1,
            "responseMimeType": "application/json",
        },
    }
    req = urllib_request.Request(
        endpoint,
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": gemini_key,
        },
        method="POST",
    )
    try:
      with urllib_request.urlopen(req, timeout=45) as resp:
        raw_resp = json.loads(resp.read().decode("utf-8"))
      text_out = (
          raw_resp.get("candidates", [{}])[0]
          .get("content", {})
          .get("parts", [{}])[0]
          .get("text", "")
      )
      parsed = json.loads(_strip_json_fences(text_out))
      if isinstance(parsed, dict):
        return "llm_gemini", eff_model, parsed, ""
    except (urllib_error.URLError, TimeoutError, json.JSONDecodeError, KeyError, IndexError, ValueError) as exc:
      return (
          "deterministic_fallback",
          "deterministic-v1",
          None,
          f"Gemini API unavailable ({type(exc).__name__}); used deterministic Stage-1 fallback.",
      )

  if openai_key:
    base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    eff_model = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
    endpoint = f"{base_url}/chat/completions"
    body = {
        "model": eff_model,
        "temperature": 0.1,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    req = urllib_request.Request(
        endpoint,
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {openai_key}",
        },
        method="POST",
    )
    try:
      with urllib_request.urlopen(req, timeout=45) as resp:
        raw_resp = json.loads(resp.read().decode("utf-8"))
      text_out = raw_resp["choices"][0]["message"]["content"]
      parsed = json.loads(_strip_json_fences(text_out))
      if isinstance(parsed, dict):
        return "llm_openai", eff_model, parsed, ""
    except (urllib_error.URLError, TimeoutError, json.JSONDecodeError, KeyError, IndexError, ValueError) as exc:
      return (
          "deterministic_fallback",
          "deterministic-v1",
          None,
          f"OpenAI API unavailable ({type(exc).__name__}); used deterministic Stage-1 fallback.",
      )

  return (
      "deterministic_fallback",
      "deterministic-v1",
      None,
      "No GEMINI_API_KEY or OPENAI_API_KEY configured; used deterministic Stage-1 evaluator.",
  )


def _normalize_finding(raw: dict[str, Any]) -> dict[str, Any] | None:
  if not isinstance(raw, dict):
    return None
  dim = str(raw.get("dimension", "behavioral")).lower()
  if dim not in DIMENSIONS:
    dim = "behavioral"
  sev = str(raw.get("severity", "info")).lower()
  if sev not in SEVERITY_RANK:
    sev = "info"
  origin = str(raw.get("origin", "introduced_by_push")).lower()
  if origin not in {"introduced_by_push", "pre_existing"}:
    origin = "introduced_by_push"

  ev = raw.get("evidence")
  if not isinstance(ev, dict):
    ev = {
        "path": str(raw.get("path", "")),
        "line": raw.get("line"),
        "symbol": raw.get("symbol"),
        "snippet": str(raw.get("snippet", "")),
    }
  return {
      "dimension": dim,
      "severity": sev,
      "origin": origin,
      "rule": str(raw.get("rule", "semantic_review")),
      "title": str(raw.get("title", "Delta observation")).strip(),
      "description": str(raw.get("description", "")).strip(),
      "evidence": {
          "path": str(ev.get("path") or ""),
          "line": ev.get("line") if isinstance(ev.get("line"), int) else None,
          "symbol": ev.get("symbol") if ev.get("symbol") else None,
          "snippet": str(ev.get("snippet") or "")[:400],
      },
      "recommendation": str(raw.get("recommendation", "")).strip(),
  }


def merge_findings(stage1: list[dict[str, Any]], llm_payload: dict[str, Any] | None) -> list[dict[str, Any]]:
  """Merges deterministic Stage-1 findings with LLM findings without ever dropping blockers."""
  merged: list[dict[str, Any]] = []
  seen_keys: set[tuple[str, str, Any, str]] = set()

  def _add(item: dict[str, Any]) -> None:
    norm = _normalize_finding(item)
    if not norm:
      return
    ev = norm["evidence"]
    dedup_key = (norm["dimension"], ev["path"], ev["line"], norm["title"][:48].lower())
    if dedup_key in seen_keys:
      return
    seen_keys.add(dedup_key)
    merged.append(norm)

  for f in stage1:
    _add(f)

  if llm_payload and isinstance(llm_payload.get("findings"), list):
    for f in llm_payload["findings"]:
      _add(f)

  merged.sort(key=lambda f: (
      0 if f["origin"] == "introduced_by_push" else 1,
      SEVERITY_RANK.get(f["severity"], 3),
      f["dimension"],
      f["evidence"]["path"],
  ))

  for idx, f in enumerate(merged, start=1):
    f["id"] = f"EVAL-{idx:03d}"

  return merged


def _build_deterministic_dimension_summaries(
    delta: dict[str, Any],
    checks: dict[str, Any],
    findings: list[dict[str, Any]],
) -> dict[str, str]:
  overview = delta.get("overview", {})
  files = delta.get("files", [])
  added_syms = sum(len(f.get("symbol_delta", {}).get("added", [])) for f in files)
  removed_syms = sum(len(f.get("symbol_delta", {}).get("removed", [])) for f in files)
  changed_sigs = sum(len(f.get("symbol_delta", {}).get("signature_changed", [])) for f in files)

  push_findings_by_dim = {d: [f for f in findings if f["origin"] == "introduced_by_push" and f["dimension"] == d] for d in DIMENSIONS}
  pre_findings_by_dim = {d: [f for f in findings if f["origin"] == "pre_existing" and f["dimension"] == d] for d in DIMENSIONS}

  layers_str = ", ".join(f"{k}={v}" for k, v in sorted(overview.get("layers_touched", {}).items())) or "none"
  check_res = checks.get("results", {})
  checks_str = ", ".join(f"{k}:{check_res.get(k, {}).get('status', 'skipped')}" for k in ("build", "test", "lint"))

  return {
      "behavioral": (
          f"Changed {overview.get('files_changed', 0)} file(s) (+{overview.get('additions', 0)} / -{overview.get('deletions', 0)} lines); "
          f"added {added_syms} symbol(s), removed {removed_syms}. "
          f"{len(push_findings_by_dim['behavioral'])} push-introduced behavioral finding(s)."
      ),
      "architecture": (
          f"Layers touched: {layers_str}. Signature changes detected: {changed_sigs}, removed symbols: {removed_syms}. "
          f"{len(push_findings_by_dim['architecture'])} architectural finding(s)."
      ),
      "security": (
          f"{len(push_findings_by_dim['security'])} push-introduced security/secret finding(s); "
          f"{len(pre_findings_by_dim['security'])} pre-existing baseline observation(s) isolated."
      ),
      "testing": (
          f"Checks ({checks_str}). Untested modified source files: {len(overview.get('untested_source_files', []))}."
      ),
  }


def compute_scores_and_verdict(
    delta: dict[str, Any],
    checks: dict[str, Any],
    findings: list[dict[str, Any]],
    llm_payload: dict[str, Any] | None,
) -> tuple[dict[str, dict[str, Any]], int, str, str]:
  """Computes dimension scores, weighted overall score, verdict, and executive summary."""
  det_summaries = _build_deterministic_dimension_summaries(delta, checks, findings)
  llm_dims = llm_payload.get("dimensions", {}) if isinstance(llm_payload, dict) else {}

  dimensions: dict[str, dict[str, Any]] = {}
  for dim in DIMENSIONS:
    push_dim_findings = [f for f in findings if f["origin"] == "introduced_by_push" and f["dimension"] == dim]
    det_score = 100
    for f in push_dim_findings:
      det_score -= SEVERITY_PENALTY.get(f["severity"], 0)
    det_score = max(0, min(100, det_score))

    llm_dim_obj = llm_dims.get(dim, {}) if isinstance(llm_dims, dict) else {}
    llm_score = llm_dim_obj.get("score") if isinstance(llm_dim_obj, dict) else None
    if isinstance(llm_score, (int, float)) and 0 <= int(llm_score) <= 100:
      final_score = min(det_score, int(llm_score))
    else:
      final_score = det_score

    has_blocker_or_crit = any(f["severity"] in {"blocker", "critical"} for f in push_dim_findings)
    has_warning = any(f["severity"] == "warning" for f in push_dim_findings)
    if has_blocker_or_crit or final_score < 60:
      dim_status = "fail"
    elif has_warning or final_score < 80:
      dim_status = "warn"
    else:
      dim_status = "pass"

    llm_summary = llm_dim_obj.get("summary", "").strip() if isinstance(llm_dim_obj, dict) else ""
    dimensions[dim] = {
        "score": final_score,
        "status": dim_status,
        "summary": llm_summary or det_summaries[dim],
    }

  overall_score = round(sum(dimensions[d]["score"] * WEIGHTS[d] for d in DIMENSIONS))

  push_findings = [f for f in findings if f["origin"] == "introduced_by_push"]
  check_results = checks.get("results", {})
  failed_critical_check = any(
      check_results.get(k, {}).get("status") in {"failed", "timed_out"}
      for k in ("build", "test")
  )
  failed_lint = check_results.get("lint", {}).get("status") in {"failed", "timed_out"}

  if any(f["severity"] in {"blocker", "critical"} for f in push_findings) or failed_critical_check:
    verdict = "FAIL"
  elif any(f["severity"] == "warning" for f in push_findings) or failed_lint:
    verdict = "PASS_WITH_WARNINGS"
  else:
    verdict = "PASS"

  llm_exec_summary = llm_payload.get("summary", "").strip() if isinstance(llm_payload, dict) else ""
  if not llm_exec_summary:
    git_meta = delta.get("git", {})
    ov = delta.get("overview", {})
    llm_exec_summary = (
        f"Evaluated `{git_meta.get('resolved_base', '')[:8]}..{git_meta.get('resolved_head', '')[:8]}` "
        f"across {ov.get('files_changed', 0)} changed file(s) (`+{ov.get('additions', 0)}/-{ov.get('deletions', 0)}`). "
        f"Found {len(push_findings)} push-introduced finding(s) and {len(findings) - len(push_findings)} "
        f"pre-existing baseline observation(s); verdict is `{verdict}` ({overall_score}/100)."
    )

  return dimensions, overall_score, verdict, llm_exec_summary


def _verdict_badge(verdict: str) -> str:
  return {
      "PASS": "PASS",
      "PASS_WITH_WARNINGS": "PASS WITH WARNINGS",
      "FAIL": "FAIL (Action Required)",
      "NO_CHANGES": "NO CHANGES",
  }.get(verdict, verdict)


def _format_findings_markdown(findings: list[dict[str, Any]], compact: bool = False) -> str:
  if not findings:
    return "_None._"

  lines: list[str] = []
  items = findings[:8] if compact else findings
  for f in items:
    ev = f.get("evidence", {})
    loc_parts = []
    if ev.get("path"):
      loc = f"`{ev['path']}`"
      if ev.get("line"):
        loc += f":L{ev['line']}"
      loc_parts.append(loc)
    if ev.get("symbol"):
      loc_parts.append(f"symbol `{ev['symbol']}`")
    loc_str = " (" + ", ".join(loc_parts) + ")" if loc_parts else ""

    lines.append(f"- **[{f['severity'].upper()}]** `{f['id']}` ({f['dimension']}): {f['title']}{loc_str}")
    if not compact:
      if f.get("description"):
        lines.append(f"  - {f['description']}")
      if ev.get("snippet"):
        snippet_clean = ev["snippet"].replace("\n", " | ")[:220]
        lines.append(f"  - Evidence: `{snippet_clean}`")
      if f.get("recommendation"):
        lines.append(f"  - Recommendation: {f['recommendation']}")
  if compact and len(findings) > len(items):
    lines.append(f"- _...and {len(findings) - len(items)} more item(s) in `codebase-eval-report.md`._")
  return "\n".join(lines)


def render_reports(report: dict[str, Any]) -> tuple[str, str]:
  """Renders full Markdown report and compact GitHub step summary from assets templates."""
  report_tmpl = _load_text(SKILL_DIR / "assets" / "report.md.tmpl")
  summary_tmpl = _load_text(SKILL_DIR / "assets" / "step-summary.md.tmpl")

  git_meta = report["git"]
  ov = report["change_overview"]
  dims = report["dimensions"]
  checks = report["checks"]["results"]
  findings = report["findings"]

  scorecard_rows = [
      "| Dimension | Weight | Score | Status | Summary |",
      "| :--- | :---: | :---: | :---: | :--- |",
  ]
  for dim in DIMENSIONS:
    d = dims[dim]
    pct = int(WEIGHTS[dim] * 100)
    scorecard_rows.append(
        f"| **{dim.capitalize()}** | {pct}% | `{d['score']}/100` | `{d['status'].upper()}` | {d['summary']} |"
    )
  scorecard_table = "\n".join(scorecard_rows)

  checks_rows = [
      "| Check | Status | Command | Exit Code | Duration |",
      "| :--- | :---: | :--- | :---: | :---: |",
  ]
  for kind in ("build", "test", "lint"):
    c = checks.get(kind, {})
    cmd_disp = f"`{c['command']}`" if c.get("command") else "_n/a_"
    exit_disp = f"`{c['exit_code']}`" if c.get("exit_code") is not None else "n/a"
    checks_rows.append(
        f"| `{kind}` | `{c.get('status', 'skipped').upper()}` | {cmd_disp} | {exit_disp} | {c.get('duration_ms', 0)} ms |"
    )
  checks_table = "\n".join(checks_rows)

  layers_dict = ov.get("layers_touched", {})
  layers_md = ", ".join(f"`{k}` ({v})" for k, v in sorted(layers_dict.items())) or "_none_"
  entry_md = ", ".join(f"`{p}`" for p in ov.get("entry_points_touched", [])) or "_none_"
  untested_md = ", ".join(f"`{p}`" for p in ov.get("untested_source_files", [])) or "_none_"

  delta_layer_summary = "\n".join([
      f"- **Commits:** `{git_meta.get('commit_count', 0)}` (fallback: `{git_meta.get('fallback_reason') or 'none'}`)",
      f"- **Files Changed:** `{ov.get('files_changed', 0)}` (`+{ov.get('additions', 0)}` / `-{ov.get('deletions', 0)}`)",
      f"- **Layers Touched:** {layers_md}",
      f"- **Entry Points Touched:** {entry_md}",
      f"- **Modified Source Files Missing Test Updates:** {untested_md}",
  ])

  introduced = [f for f in findings if f["origin"] == "introduced_by_push"]
  pre_existing = [f for f in findings if f["origin"] == "pre_existing"]

  dim_breakdowns = "\n\n".join(
      f"### {dim.capitalize()} (`{dims[dim]['score']}/100` - `{dims[dim]['status'].upper()}`)\n\n{dims[dim]['summary']}"
      for dim in DIMENSIONS
  )

  note = report.get("llm_note", "")
  context = {
      "verdict_badge": _verdict_badge(report["verdict"]),
      "overall_score": report["overall_score"],
      "repo_name": git_meta.get("repo_name", "repository"),
      "resolved_base_short": git_meta.get("resolved_base", "")[:12],
      "resolved_head_short": git_meta.get("resolved_head", "")[:12],
      "commit_count": git_meta.get("commit_count", 0),
      "files_changed": ov.get("files_changed", 0),
      "additions": ov.get("additions", 0),
      "deletions": ov.get("deletions", 0),
      "evaluation_mode": report["evaluation_mode"],
      "model": report["model"],
      "generated_at": report["generated_at"],
      "fallback_note_line": f"\n> **Note:** {note}" if note else "",
      "fallback_note_inline": f" — _{note}_" if note else "",
      "executive_summary": report["summary"],
      "scorecard_table": scorecard_table,
      "checks_table": checks_table,
      "delta_layer_summary": delta_layer_summary,
      "introduced_findings_section": _format_findings_markdown(introduced, compact=False),
      "pre_existing_findings_section": _format_findings_markdown(pre_existing, compact=False),
      "introduced_findings_compact": _format_findings_markdown(introduced, compact=True),
      "pre_existing_findings_compact": _format_findings_markdown(pre_existing, compact=True),
      "dimension_breakdowns": dim_breakdowns,
  }

  return report_tmpl.format_map(context), summary_tmpl.format_map(context)


def evaluate_delta(
    repo_path: Path,
    base_sha: str = "HEAD~1",
    head_sha: str = "HEAD",
    delta_data: dict[str, Any] | None = None,
    checks_data: dict[str, Any] | None = None,
    model: str = "gemini-2.5-flash",
    no_llm: bool = False,
) -> tuple[dict[str, Any], str, str]:
  """Runs end-to-end delta evaluation and returns (report_dict, report_md, step_summary_md)."""
  delta = delta_data if delta_data is not None else extract_delta(repo_path, base_sha, head_sha)
  git_meta = delta.get("git", {})

  if git_meta.get("zero_diff"):
    checks = checks_data if checks_data is not None else {
        "detected_stacks": [],
        "results": {
            k: {"status": "skipped", "command": "", "exit_code": None, "duration_ms": 0, "output_excerpt": "Skipped on zero-diff push"}
            for k in ("build", "test", "lint")
        },
    }
    utc_tz = timezone(timedelta(0))
    report = {
        "schema_version": "1.0.0",
        "generated_at": datetime.now(utc_tz).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "evaluation_mode": "zero_diff",
        "model": "none",
        "llm_note": "Zero diff between resolved base and head commits.",
        "git": git_meta,
        "verdict": "NO_CHANGES",
        "overall_score": 100,
        "summary": "No file changes detected between resolved base and head commits; evaluation completed cleanly.",
        "change_overview": delta.get("overview", {}),
        "dimensions": {
            dim: {"score": 100, "status": "pass", "summary": "No changes in this push."}
            for dim in DIMENSIONS
        },
        "checks": checks,
        "findings": [],
    }
  else:
    checks = checks_data if checks_data is not None else run_repo_checks(repo_path)
    stage1 = build_deterministic_findings(delta, checks)
    eval_mode, model_used, llm_payload, llm_note = call_llm_evaluator(delta, checks, stage1, model=model, no_llm=no_llm)
    findings = merge_findings(stage1, llm_payload)
    dimensions, overall_score, verdict, summary = compute_scores_and_verdict(delta, checks, findings, llm_payload)
    utc_tz = timezone(timedelta(0))

    report = {
        "schema_version": "1.0.0",
        "generated_at": datetime.now(utc_tz).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "evaluation_mode": eval_mode,
        "model": model_used,
        "llm_note": llm_note,
        "git": git_meta,
        "verdict": verdict,
        "overall_score": overall_score,
        "summary": summary,
        "change_overview": delta.get("overview", {}),
        "dimensions": dimensions,
        "checks": checks,
        "findings": findings,
    }

  # Final redaction pass across serialized JSON & Markdown artifacts
  redacted_json_str, _ = redact_secrets(json.dumps(report, indent=2))
  redacted_report = json.loads(redacted_json_str)
  report_md, summary_md = render_reports(redacted_report)
  report_md, _ = redact_secrets(report_md)
  summary_md, _ = redact_secrets(summary_md)
  return redacted_report, report_md, summary_md


def main(argv: list[str] | None = None) -> int:
  parser = argparse.ArgumentParser(description="Evaluate codebase delta between earlier and present commits.")
  parser.add_argument("--repo", default=".", help="Path to repository root.")
  parser.add_argument("--base-sha", default="HEAD~1", help="Base commit SHA or git ref.")
  parser.add_argument("--head-sha", default="HEAD", help="Head commit SHA or git ref.")
  parser.add_argument("--delta-json", default="", help="Optional pre-extracted delta JSON path.")
  parser.add_argument("--checks-json", default="", help="Optional pre-executed repo checks JSON path.")
  parser.add_argument("--out-dir", default="artifacts", help="Directory for generated evaluation reports.")
  parser.add_argument(
      "--step-summary",
      default=os.environ.get("GITHUB_STEP_SUMMARY", ""),
      help="Optional file path to append GitHub step summary Markdown.",
  )
  parser.add_argument(
      "--model",
      default=os.environ.get("GEMINI_MODEL", "gemini-2.5-flash"),
      help="LLM model ID when API key is present.",
  )
  parser.add_argument("--no-llm", action="store_true", help="Disable remote LLM evaluation and use Stage-1 deterministic mode.")
  parser.add_argument("--fail-on-blocker", action="store_true", help="Exit with code 2 when evaluation verdict is FAIL.")
  args = parser.parse_args(argv)

  delta_data = json.loads(Path(args.delta_json).read_text(encoding="utf-8")) if args.delta_json else None
  checks_data = json.loads(Path(args.checks_json).read_text(encoding="utf-8")) if args.checks_json else None

  report, report_md, summary_md = evaluate_delta(
      repo_path=Path(args.repo),
      base_sha=args.base_sha,
      head_sha=args.head_sha,
      delta_data=delta_data,
      checks_data=checks_data,
      model=args.model,
      no_llm=args.no_llm,
  )

  out_dir = Path(args.out_dir)
  out_dir.mkdir(parents=True, exist_ok=True)
  (out_dir / "codebase-eval-report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
  (out_dir / "codebase-eval-report.md").write_text(report_md + "\n", encoding="utf-8")
  (out_dir / "github-step-summary.md").write_text(summary_md + "\n", encoding="utf-8")

  if args.step_summary:
    summary_path = Path(args.step_summary)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("a", encoding="utf-8") as handle:
      handle.write(summary_md + "\n")

  if args.fail_on_blocker and report["verdict"] == "FAIL":
    return 2
  return 0


if __name__ == "__main__":
  sys.exit(main())
