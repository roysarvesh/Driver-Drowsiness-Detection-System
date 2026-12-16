# Codebase Delta Evaluation Rubric

This rubric governs how both the deterministic Stage-1 analyzer and the
Stage-2 LLM agent evaluate the delta between an earlier codebase state
(`base_sha`) and the present codebase state (`head_sha`).

## 1. Scoring Dimensions (0-100 per dimension)

| Dimension | Key | Weight | What It Measures |
| :--- | :--- | :--- | :--- |
| **Behavioral & Functional Changes** | `behavioral` | 30% | Added, modified, or removed behavior; edge-case handling; error propagation; potential runtime regressions; breaking behavioral changes. |
| **Architecture & Maintainability** | `architecture` | 20% | Layer boundaries (`entry` -> `engine` -> `domain` -> `flows` -> `capabilities`), coupling, public symbol/signature drift, modularity, and adherence to repo conventions. |
| **Security & Secrets Hygiene** | `security` | 30% | Auth/permission deltas, input validation, command/SQL/deserialization/template injection sinks, CI workflow permission hygiene, and credential/secret exposure (always redacted). |
| **Tests & Verification** | `testing` | 20% | Test-to-source delta pairing for changed modules, edge-case coverage, and execution outcomes of repository test/lint/build checks. |

### Dimension Status Mapping

- **`pass`**: Dimension score >= 80 and no `blocker`, `critical`, or `warning` findings introduced by the push in that dimension.
- **`warn`**: Dimension score 60-79 or at least one `warning` finding introduced by the push (no `blocker`/`critical`).
- **`fail`**: Dimension score < 60 or at least one `blocker`/`critical` finding introduced by the push (including failed `test` or `build` checks).

## 2. Severity Tiers

- **`blocker`**:
  - Verified secret or credential exposure introduced by the push.
  - Build failure or test suite failure introduced/present in the checked-out `head_sha`.
  - Deterministic RCE, SQL injection, command injection (`shell=True` with dynamic input), or authentication bypass introduced by the push.
  - Unguarded breaking contract removal that breaks downstream callers.
- **`critical`**:
  - High-risk functional regression or missing error handling on critical paths.
  - Dangerous unvalidated sink (e.g., `eval`, `exec`, unsafe `pickle.loads`, unsafe `yaml.load`, disabled TLS verification in production paths).
  - Breaking public function/class signature change without matching caller or test updates.
  - Dangerous GitHub Actions hazard (`permissions: write-all`, untrusted `${{ github.event... }}` interpolation in `run:`, or `pull_request_target` with head checkout).
- **`warning`**:
  - Modified or newly added production module lacking accompanying test changes (`untested_source_files`).
  - Moderate architectural coupling, oversized single-file additions (> 500 added lines), or minor API/contract drift.
  - Lint failures or unpinned third-party CI actions.
- **`info`**:
  - Clean refactoring observations, low-risk documentation/config notes, or pre-existing baseline findings carried forward from `base_sha`.

## 3. Origin Attribution Rules (Delta vs. Baseline)

Every finding MUST explicitly set `origin` to one of:

1. **`introduced_by_push`**:
   - Present on added/modified lines (`+` hunks) between `base_sha` and `head_sha`.
   - Symbols removed or public signatures altered between `base_sha` and `head_sha`.
   - Repository `test`, `build`, or `lint` check failures observed on `head_sha`.
   - Production source files modified in the push without matching test updates.
   - **Impact**: Penalizes dimension scores and can set the overall verdict to `FAIL` or `PASS_WITH_WARNINGS`.

2. **`pre_existing`**:
   - Present exclusively on unchanged context lines that already existed at `base_sha`.
   - **Impact**: Reported in a dedicated **Pre-Existing Baseline Observations** section for transparency, and **MUST NOT** penalize push scores or fail the push gate.

## 4. Mandatory Evidence & Redaction Rules

1. **Ground Every Claim**: Every finding must cite concrete `evidence.path`, `evidence.line` (when applicable), `evidence.symbol`, or command/test output from `repo-checks.json`. Never speculate about uninspected files.
2. **Never Emit Raw Secrets**: All snippets, diffs, logs, and LLM inputs/outputs must pass through secret redaction using the exact placeholder `<REDACTED:{TYPE}:len={N}>` (e.g., `<REDACTED:GOOGLE_API_KEY:len=39>`).

## 5. Overall Verdict Rules

- **`NO_CHANGES`**: `zero_diff == true` (no changed files between resolved base and head).
- **`FAIL`**: Any `introduced_by_push` finding has severity `blocker` or `critical`, OR `test`/`build` repository check failed.
- **`PASS_WITH_WARNINGS`**: No `blocker`/`critical` push findings and no `test`/`build` failures, but at least one `introduced_by_push` `warning` or `lint` failure.
- **`PASS`**: Clean delta with zero `blocker`, `critical`, or `warning` findings introduced by the push.
