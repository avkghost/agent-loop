# Architecture and lifecycle

The runtime composes instructions, requests a model turn, validates the
provider response, persists state, dispatches approved tools, persists results,
and continues until the model stops or a boundary requires attention.

## CLI and workflow routing

`src/cli.py` routes one-shot goals (`run`), interactive sessions (`repl`),
session inspection/reporting (`sessions`, `inspect`, `report`, `resume`),
named agents (`agent`), skills (`skill`), custom commands (`command`), and
discovery commands (`agents`, `skills`, `commands`, `tools`, `mcp`, `config`).
The REPL keeps one `AgentSession` and resolves slash requests in the order
command, skill, agent. Listing slash requests do not contact the model; named
workflow requests reuse the session's history, authorization, MCP connections,
and managed jobs.

Agents and skills supply prompt overrides and optional tool allowlists. Python
commands may execute a direct handler. Markdown commands are declarative prompt
templates and run through the normal loop; they do not implicitly create
subagents.

## Durable execution state

```text
pending → running → completed | failed | unknown
```

The journal is independent of summaries and message prose. A persistence
failure before dispatch prevents the external call. An ambiguous outcome is
recorded as `unknown` and is not silently converted into success or retried.

## Ownership and compaction

`session_id` identifies the persisted conversation; `run_id` identifies one
execution. Execution records and evidence retain ownership and provenance.
Compaction shortens replaceable narrative context while retaining the objective,
protocol-valid history, and authoritative execution state.

## Exploration and progress guardrails

`ExplorationTracker` bounds model-visible file exploration by output bytes,
consecutive inspection calls, and repeated paths. `read_file` supports bounded
line ranges and caps unbounded reads; `list_directory` caps entries. The loop
also stops exact repeated calls, growing empty-output command variants, and
long streaks of read-only Git inspection variants when no progress is visible.
