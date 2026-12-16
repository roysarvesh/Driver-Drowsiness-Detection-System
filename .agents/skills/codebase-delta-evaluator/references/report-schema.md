# Codebase Delta Evaluation Report Schema (`v1.0.0`)

`evaluate_delta.py` outputs a deterministic JSON document to
`artifacts/codebase-eval-report.json` conforming to the contract below.

## Top-Level Fields

```json
{
  "schema_version": "1.0.0",
  "generated_at": "2026-12-16T09:45:00Z",
  "evaluation_mode": "llm_gemini",
  "model": "gemini-2.5-flash",
  "llm_note": "",
  "git": {
    "repo_name": "my-repo",
    "requested_base": "abc1234",
    "requested_head": "def5678",
    "resolved_base": "abc1234000000000000000000000000000000000",
    "resolved_head": "def5678000000000000000000000000000000000",
    "fallback_reason": "",
    "is_shallow": false,
    "zero_diff": false,
    "commit_count": 2,
    "commits": [
      {
        "sha": "def5678",
        "author": "Developer",
        "date": "2026-12-16T09:40:00Z",
        "subject": "feat: update payment signature"
      }
    ]
  },
  "verdict": "PASS_WITH_WARNINGS",
  "overall_score": 84,
  "summary": "2-4 sentence executive summary of the codebase delta.",
  "change_overview": {
    "files_changed": 4,
    "additions": 72,
    "deletions": 18,
    "layers_touched": {
      "domain": 2,
      "tests": 1,
      "config_ci": 1
    },
    "entry_points_touched": ["src/cli.py"],
    "untested_source_files": ["src/payments.py"]
  },
  "dimensions": {
    "behavioral": {
      "score": 85,
      "status": "pass",
      "summary": "Behavioral summary grounded in file paths and symbols."
    },
    "architecture": {
      "score": 80,
      "status": "warn",
      "summary": "Architecture & maintainability summary."
    },
    "security": {
      "score": 100,
      "status": "pass",
      "summary": "Security & secrets hygiene summary."
    },
    "testing": {
      "score": 70,
      "status": "warn",
      "summary": "Tests & verification summary."
    }
  },
  "checks": {
    "detected_stacks": ["python"],
    "results": {
      "build": {
        "status": "passed",
        "command": "python3 -m compileall -q .",
        "exit_code": 0,
        "duration_ms": 120,
        "output_excerpt": ""
      },
      "test": {
        "status": "passed",
        "command": "python3 -m unittest discover -s tests -p test*.py",
        "exit_code": 0,
        "duration_ms": 340,
        "output_excerpt": "Ran 5 tests in 0.21s\nOK"
      },
      "lint": {
        "status": "skipped",
        "command": "",
        "exit_code": null,
        "duration_ms": 0,
        "output_excerpt": "No Python linter (ruff) installed"
      }
    }
  },
  "findings": [
    {
      "id": "EVAL-001",
      "dimension": "architecture",
      "severity": "warning",
      "origin": "introduced_by_push",
      "title": "Public function signature changed in src/payments.py",
      "description": "Signature of `process_payment` changed from `(amount, currency=<default>)` to `(amount, currency, tax_id)`.",
      "evidence": {
        "path": "src/payments.py",
        "line": 14,
        "symbol": "process_payment",
        "snippet": "-def process_payment(amount, currency=\"USD\"):\n+def process_payment(amount, currency, tax_id):"
      },
      "recommendation": "Verify all callers pass `tax_id` or provide a default value for backward compatibility."
    }
  ]
}
```

## Enumerations

- `evaluation_mode`: `"llm_gemini"` | `"llm_openai"` | `"deterministic_fallback"` | `"zero_diff"`
- `verdict`: `"PASS"` | `"PASS_WITH_WARNINGS"` | `"FAIL"` | `"NO_CHANGES"`
- `dimensions.<key>.status`: `"pass"` | `"warn"` | `"fail"`
- `findings[].dimension`: `"behavioral"` | `"architecture"` | `"security"` | `"testing"`
- `findings[].severity`: `"blocker"` | `"critical"` | `"warning"` | `"info"`
- `findings[].origin`: `"introduced_by_push"` | `"pre_existing"`
- `checks.results.<kind>.status`: `"passed"` | `"failed"` | `"skipped"` | `"timed_out"`
