# Configuration and MCP

Configuration may come from `src/config.py`, `agent_loop.yaml`, or
`~/.agent_loop/config.yaml`; use `--config PATH` to select a file directly.
Important settings include `LM_STUDIO_URL`, `MODEL_NAME`, `LM_STUDIO_TIMEOUT`, `LM_STUDIO_CONNECT_TIMEOUT`,
`REQUEST_MAX_TOKENS`,
`FILE_READ_MAX_BYTES`, `DIRECTORY_LIST_MAX_ENTRIES`,
`EXPLORATION_WARNING_BYTES`, `EXPLORATION_WARNING_CALLS`,
`EXPLORATION_REPEAT_PATH_LIMIT`, `SESSION_STALE_AFTER_SECONDS`,
`MAX_ITERATIONS`, `MAX_TOKENS`, `COMPACT_THRESHOLD`, `TEMPERATURE`,
`MCP_TOOL_TIMEOUT`, `ALLOWED_TOOLS`, and `ALLOWED_MCP_TOOLS`.
Set `TEMPERATURE` to `null` to use the server profile.

`MAX_ITERATIONS` can be set with the environment, for example
`MAX_ITERATIONS=12 python3 agent_loop.py run "Your goal"`. The CLI
`--max-iterations N` option has highest precedence for that invocation.

The default endpoint is LM Studio at `http://localhost:1234/v1`. Reasoning and
sampling behavior may be managed by the server when temperature is unset.

`LM_STUDIO_TIMEOUT` is the per-read timeout for the streamed response and defaults
to 300 seconds. It can be overridden in `src/config.py` or the YAML configuration.

`LM_STUDIO_CONNECT_TIMEOUT` defaults to 5 seconds. Timeout retries use 2
attempts with a 10-second base backoff and a 2.0 multiplier. These retry policy
constants are defined in `src/config.py` and are not YAML overrides. Retries
apply only to a model request before that turn dispatches a tool.

File inspection is bounded by default: `FILE_READ_MAX_BYTES` defaults to 1 MiB for
unbounded text reads, and `DIRECTORY_LIST_MAX_ENTRIES` defaults to 1,000. Large
text files should be read with `read_file` line ranges rather than dumped through
the shell. Exploration warnings default to 2 MiB of model-visible output, 12
consecutive file-inspection calls, or 3 repeated inspections of the same path.
`SESSION_STALE_AFTER_SECONDS` defaults to 600 and controls the advisory stale-running
label shown by `inspect` and `report`.

Managed jobs are bounded by `JOB_MAX_CONCURRENT` (4),
`JOB_DEFAULT_LIFETIME_SECONDS` (600), `JOB_MAX_LIFETIME_SECONDS` (3600),
`JOB_OUTPUT_BUFFER_BYTES` (1 MiB), `JOB_RETENTION_SECONDS` (600),
`JOB_RETENTION_MAX` (32), `JOB_MAX_RETAINED` (8), and the shutdown/termination
grace settings in `src/config.py`. These values are configuration constants.
The current YAML override map exposes the endpoint, model, loop, request, file,
exploration, session-staleness, and temperature settings documented above; it
does not expose the job or retry constants.

MCP 2.0 is negotiated through the modern MCP SDK client. Existing stdio servers
continue to work, and Streamable HTTP servers can be configured with `type`,
`url`, optional string-to-string `headers`, and an optional `timeout`.
Cross-origin redirects are not followed automatically.

The `/mcp --connect` command reports each server's transport, negotiated
protocol version, identity, and capabilities. In the interactive REPL,
`/resource SERVER URI` reads an advertised resource and `/prompt SERVER NAME`
retrieves an advertised prompt. These primitives are not implicitly exposed as
model tools.

MCP tools with invalid schemas are not offered to the model. Unadvertised tools,
resources, and prompts are rejected before remote submission. After submission,
timeout, disconnect, malformed result, and remote error are conservative
outcomes and are not automatically retried.
