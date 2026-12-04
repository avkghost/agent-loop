# Usage and CLI

```bash
.venv/bin/python -m src.cli run "Your goal"
.venv/bin/python -m src.cli repl
.venv/bin/python -m src.cli sessions
.venv/bin/python -m src.cli inspect <session-id-or-run-id>
.venv/bin/python -m src.cli report <session-id-or-run-id> [--format json]
.venv/bin/python -m src.cli resume <session-id>
.venv/bin/python -m src.cli tools
.venv/bin/python -m src.cli agents
.venv/bin/python -m src.cli skills
.venv/bin/python -m src.cli commands
.venv/bin/python -m src.cli mcp
.venv/bin/python -m src.cli command <name> [arguments...]
.venv/bin/python -m src.cli agent <name> "goal"
.venv/bin/python -m src.cli skill <name> "goal"
```

Use `--allow` only when needed, `--config PATH` for an explicit configuration,
and `--cache` only when response caching is appropriate. A session may contain
multiple runs: `session_id` identifies the conversation and `run_id` one
execution. `inspect` resolves a run ID when possible.

Trusted verification criteria are supplied separately and are never authored
or changed by the model. A normal model stop is not proof of completion.

See [examples.md](examples.md) for complete task examples.

## Interactive slash requests

The REPL keeps one session while dispatching ordinary goals and named
workflows. These requests are handled before a model run when they are
listings:

```text
/commands
/skills
/agents
/mcp
/help
```

Workflow requests run in the same session, preserving history, approvals, and
background jobs:

```text
/command research_codebase Trace the authentication flow
/skill runtime-verification Verify the current changes
/agent researcher Trace the authentication flow
/research_codebase Trace the authentication flow
```

Bare names resolve in this order: custom command, skill, agent. Markdown
commands are prompt templates by default; Python command modules may execute a
direct handler. Markdown commands with `mode: orchestrate` explicitly declare
bounded named-agent workstreams and synthesize their results.
