---
name: runtime-verification
description: Launch and exercise the project's real runtime to verify a change, using a representative command and observable evidence
allowed-tools:
  - run_command
  - read_file
  - list_directory
---

Use this skill when the goal is to run, start, smoke-test, or verify the project in its real execution environment.

HARD RULE: Do not run `git`, `git diff`, `git log`, `git show`, or any other version-control command in this skill. The task is runtime verification of the current working tree, not change-history review. If change history is required, stop and report that it is outside this skill's scope.

Verification means exercising the user-facing boundary, not merely importing an internal function or running an unrelated test suite.

Workflow:

1. Inspect the repository entrypoints, README, package metadata, and existing project instructions. If a project-specific run or test skill exists, follow it.
2. Identify the smallest representative invocation for the requested behavior. Prefer a bounded command with explicit inputs and a clear exit condition.
3. Run it with `run_command` and inspect its exit status and output. For a server or background job, verify readiness with a bounded health check and then exercise one representative request.
4. Compare the observed behavior with the requested outcome. Report the exact command, the relevant evidence, and any limitation that prevents full verification.
5. Stop or clean up processes started for the verification when they are no longer needed.

Keep exploration focused: use `list_directory` and targeted `read_file` ranges first; do not recursively read generated bundles, fonts, binaries, or every source file unless the goal explicitly requires it. Never claim success from the model's own description alone.

Verification boundaries:
- Use no more than three exploratory reads/listings before choosing the representative check.
- Do not inspect Git history, repeated commit variants, or unrelated diffs unless the user explicitly asks for historical or change-set analysis.
- Prefer the current source, the relevant test, and one observable runtime result. Once those are collected, stop exploring and report.
- If the same inspection category is requested repeatedly without new evidence, stop and report the limitation instead of varying command flags.

Return the verification report directly in your final response. Do not create `/tmp` or repository report files, and do not use heredocs, redirection, command substitution, or shell backticks to manufacture a report. The available tools are for observing and testing the project; they are not a report-writing channel. Do not call `write_file` because this skill does not permit it.
