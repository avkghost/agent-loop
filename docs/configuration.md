# Configuration and MCP

Configuration may come from `src/config.py`, `agent_loop.yaml`, or
`~/.agent_loop/config.yaml`; use `--config PATH` to select a file directly.
Important settings include `LM_STUDIO_URL`, `MODEL_NAME`, `LM_STUDIO_TIMEOUT`, `REQUEST_MAX_TOKENS`,
`FILE_READ_MAX_BYTES`, `DIRECTORY_LIST_MAX_ENTRIES`,
`MAX_TOKENS`, `COMPACT_THRESHOLD`, `TEMPERATURE`, `MCP_TOOL_TIMEOUT`, and
`ALLOWED_TOOLS`. Set `TEMPERATURE` to `null` to use the server profile.

The default endpoint is LM Studio at `http://localhost:1234/v1`. Reasoning and
sampling behavior may be managed by the server when temperature is unset.

`LM_STUDIO_TIMEOUT` is the per-read timeout for the streamed response and defaults
to 300 seconds. It can be overridden in `src/config.py` or the YAML configuration.

File inspection is bounded by default: `FILE_READ_MAX_BYTES` defaults to 1 MiB for
unbounded text reads, and `DIRECTORY_LIST_MAX_ENTRIES` defaults to 1,000. Large
text files should be read with `read_file` line ranges rather than dumped through
the shell. Exploration warnings default to 2 MiB of model-visible output, 12
consecutive file-inspection calls, or 3 repeated inspections of the same path.
`SESSION_STALE_AFTER_SECONDS` defaults to 600 and controls the advisory stale-running
label shown by `inspect` and `report`.

MCP tools with invalid schemas are not offered to the model. Unadvertised tools
are rejected before remote submission. After submission, timeout, disconnect,
malformed result, and remote error are conservative outcomes and are not
automatically retried.
