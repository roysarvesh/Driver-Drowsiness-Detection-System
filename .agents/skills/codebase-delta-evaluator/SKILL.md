---
name: codebase-delta-evaluator
description: >-
  Evaluate codebase changes by comparing an earlier baseline commit (`base_sha`)
  against a present head commit (`head_sha`) across behavioral correctness,
  architecture & maintainability, security & secrets hygiene, and test
  verification. Use after any git push in GitHub Actions or when asked to audit
  a commit range, branch diff, or pre-push regression risk.
compatibility: >-
  Requires Python 3.10+ (standard library only) and git (`fetch-depth: 0`
  recommended in CI). Optional GEMINI_API_KEY or OPENAI_API_KEY enables Stage-2
  semantic LLM evaluation; falls back cleanly to Stage-1 deterministic analysis
  when API keys are absent.
metadata:
  author: codebase-delta-evaluator
  version: "1.0.0"
  inspired_by: GoogleCloudPlatform/devrel-demos/agents/repo-walkthrough
---

# Codebase Delta Evaluator Skill

Compare an earlier codebase state (`base_sha`) with the present codebase state
(`head_sha`) using a diff-first, evidence-grounded two-stage evaluation workflow.

In all commands below, `<skill-dir>` refers to the directory containing this
`SKILL.md` file (typically `.agents/skills/codebase-delta-evaluator`).

## Trigger Conditions

Activate this skill when:
1. A GitHub `push` or `workflow_dispatch` CI job triggers post-push codebase evaluation.
2. A developer or agent asks to compare an earlier commit/branch (`base_sha`) against a newer commit (`head_sha`) for regressions, architectural drift, security exposures, or test gaps.
3. Preparing a pre-push safety and quality scorecard before merging changes.

## Inputs & Environment Variables

| Input / Env Var | Default | Description |
| :--- | :--- | :--- |
| `--repo` | `.` | Local git repository root path. |
| `--base-sha` | `HEAD~1` (CI: `github.event.before`) | Earlier commit SHA or git ref. Safely resolves all-zero initial pushes and missing refs. |
| `--head-sha` | `HEAD` (CI: `github.event.after`) | Present commit SHA or git ref. |
| `--out-dir` | `artifacts` | Directory receiving `codebase-eval-report.json`, `codebase-eval-report.md`, and `github-step-summary.md`. |
| `GEMINI_API_KEY` | _(optional)_ | Enables Stage-2 Gemini semantic rubric evaluation (`GEMINI_MODEL`, default `gemini-2.5-flash`). |
| `OPENAI_API_KEY` | _(optional)_ | Alternative Stage-2 OpenAI-compatible evaluator (`OPENAI_BASE_URL`, `OPENAI_MODEL`). |
| `EVAL_TEST_CMD` / `EVAL_LINT_CMD` / `EVAL_BUILD_CMD` | Auto-detected | Optional explicit overrides for repository verification commands. |
| `--fail-on-blocker` | `false` | Exit with code `2` if verdict is `FAIL`. |

## Diff-First Evaluation Workflow

### Step 1: Extract Redacted Delta & Context

Run [extract_delta.py](./scripts/extract_delta.py) to compute safe git range resolution, noise-filtered file classification (`entry`, `engine`, `domain`, `flows`, `capabilities`, `tests`, `config_ci`), AST/regex symbol-signature drift, bounded diff hunks, and origin-attributed static security scans:

```bash
python3 <skill-dir>/scripts/extract_delta.py \
  --repo . \
  --base-sha "${BASE_SHA:-HEAD~1}" \
  --head-sha "${HEAD_SHA:-HEAD}" \
  --out artifacts/delta-context.json
```

### Step 2: Execute Repository Verification Checks

Run [run_repo_checks.py](./scripts/run_repo_checks.py) to safely auto-detect or run configured `build`, `test`, and `lint` checks with strict timeouts and secret-redacted output excerpts:

```bash
python3 <skill-dir>/scripts/run_repo_checks.py \
  --repo . \
  --out artifacts/repo-checks.json
```

### Step 3: Run Hybrid Agentic Evaluator

Run [evaluate_delta.py](./scripts/evaluate_delta.py) combining deterministic Stage-1 invariants with Stage-2 LLM rubric evaluation (or deterministic fallback when keys are absent):

```bash
python3 <skill-dir>/scripts/evaluate_delta.py \
  --repo . \
  --delta-json artifacts/delta-context.json \
  --checks-json artifacts/repo-checks.json \
  --out-dir artifacts
```

### Step 4: Deep Interactive Agent Review (When Running Inside an IDE/CLI Agent)

When executing this skill interactively as an AI agent (not only headless CI):
1. Read `artifacts/delta-context.json` and `artifacts/repo-checks.json`.
2. Inspect [evaluation-rubric.md](./references/evaluation-rubric.md) and [report-schema.md](./references/report-schema.md).
3. For any modified high-risk or entry-point module (`entry`, `engine`, `security`-flagged files), read the surrounding callers/callees at `head_sha` to verify contract compatibility.
4. Confirm every claim in `artifacts/codebase-eval-report.md` is grounded in concrete file paths, line numbers, symbols, or command output, and verify zero raw secrets remain unredacted.

## Multi-Dimensional Rubric & Attribution Rules

Evaluate across four weighted dimensions (see [evaluation-rubric.md](./references/evaluation-rubric.md) for exact thresholds):
1. **Behavioral & Functional Changes (30%)**: Added/modified/removed functionality, edge cases, error propagation, runtime regressions.
2. **Architecture & Maintainability (20%)**: Layer discipline, coupling, public symbol/signature drift, modularity, repo conventions.
3. **Security & Secrets Hygiene (30%)**: Auth/RBAC changes, injection/deserialization sinks, CI permission hygiene, secret leaks.
4. **Tests & Verification (20%)**: Test-to-source pairing for changed modules, edge-case assertions, and actual `build`/`test`/`lint` execution status.

### Severity & Origin Contract
- **Severity tiers**: `blocker`, `critical`, `warning`, `info`.
- **Origin separation**:
  - `introduced_by_push`: Added/modified lines (`+` hunks), deleted/changed symbols, failing checks, or untested modified production modules. Penalizes push scores and determines verdict.
  - `pre_existing`: Unchanged context lines already present at `base_sha`. Reported in a separate baseline section and **never** fails the push gate.
- **Mandatory Redaction**: All detected secrets/tokens MUST be replaced with `<REDACTED:{TYPE}:len={N}>` in every JSON, Markdown, and step summary artifact.

## Output Contract

Every run writes:
- `artifacts/codebase-eval-report.json` (structured contract defined in [report-schema.md](./references/report-schema.md))
- `artifacts/codebase-eval-report.md` (rendered from [report.md.tmpl](./assets/report.md.tmpl))
- `artifacts/github-step-summary.md` (rendered from [step-summary.md.tmpl](./assets/step-summary.md.tmpl) and appended to `$GITHUB_STEP_SUMMARY` when present)
