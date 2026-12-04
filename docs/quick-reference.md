# Agent Loop — Quick Reference

## CLI Commands at a Glance

```bash
# Simplest: run a goal (backward-compatible syntax)
python3 agent_loop.py "Your goal here"

# Explicit run
python3 agent_loop.py run "Your goal"

# Interactive mode
python3 agent_loop.py repl

# With specific agent
python3 agent_loop.py agent <name> "goal"

# With skill
python3 agent_loop.py skill <name> "goal"

# List agents
python3 agent_loop.py agents

# List skills
python3 agent_loop.py skills

# List custom commands and MCP servers
python3 agent_loop.py commands
python3 agent_loop.py mcp

# Run a custom command
python3 agent_loop.py command research_codebase "Trace the authentication flow"

# Session management
python3 agent_loop.py sessions              # List
python3 agent_loop.py resume <session-id>   # Resume

# Config & tools
python3 agent_loop.py config                # Show configuration
python3 agent_loop.py tools                 # List available tools

# Inspect or report a saved session
python3 agent_loop.py inspect <session-or-run-id>
python3 agent_loop.py report <session-or-run-id> --format json
```

## Command Options

| Option | Use | Example |
|--------|-----|---------|
| `--allow` | Skip tool permission prompts | `agent coder "..." --allow` |
| `--config FILE` | Use custom config | `run "..." --config custom.yaml` |
| `--cache` | Enable response caching | `run "..." --cache` |
| `--criteria PATH` | Verify against trusted JSON criteria | `run "..." --criteria criteria.json` |
| `--verification-cycles N` | Retry failed trusted checks, 1–10 | `run "..." --verification-cycles 2` |
| `--max-iterations N` | Limit loop iterations for this invocation | `run "..." --max-iterations 12` |

## Agents Quick Lookup

The current repository includes `architect-reviewer`, `code-reviewer`,
`codebase-researcher`, `coder`, `design`, `investigator`, `local-assistant`,
`planner`, and `researcher`. The authoritative list is always produced by:

```bash
python3 agent_loop.py agents
```

Agent front matter supplies its declared name, model label, temperature,
maximum-token value, tool allowlist, and prompt. The primary loop currently
uses the global generation settings; per-agent temperature and max-token
fields are parsed metadata, not request overrides.

**Choose by task:**
- **"Implement this feature"** → `agent coder`
- **"Why is this failing?"** → `agent investigator`
- **"Trace the codebase"** → `agent codebase-researcher`
- **"Review this architecture"** → `agent architect-reviewer`
- **"Plan this work"** → `agent planner`

## Skills Quick Lookup

| Skill | Best For | Allowed Tools |
|-------|----------|---------------|
| `runtime-verification` | Run and smoke-test the real application | run_command, read_file, list_directory |
| `data-analyst` | CSV, JSON, logs, metrics | run_command, read_file, list_directory |
| `python-helper` | Python development and formatting | run_command, read_file, write_file, list_directory |
| `research-assistant` | Systematic research and investigation | run_command, read_file, list_directory |

Skills are loaded from flat `skills/<name>.md` files or directory-form
`skills/<name>/SKILL.md` packages. Directory packages may also expose
`scripts/`, `references/`, and `assets/` resources.

## Custom commands

Commands are loaded from `commands/*.py` handlers and `commands/*.md` prompt
templates. The current repository exposes `info`, `design_feature`, and
`research_codebase`; run `python3 agent_loop.py commands` for the live list.
Markdown commands run through the normal Agent Loop tools by default. Commands
with `mode: orchestrate` declare 1–4 named-agent workstreams in YAML
frontmatter; they run with a default concurrency of 2 and synthesize results.
In the REPL they can be invoked as `/command NAME ...` or with shorthand
`/NAME ...`.

## Slash requests in the REPL

```text
/commands   /skills   /agents   /mcp   /help
/command NAME [arguments...]
/skill NAME GOAL
/agent NAME GOAL
/<command-or-skill-or-agent> [arguments...]
```

All workflow requests stay in the existing session. Listing requests do not
start a model run.

## Code Examples

### One-liner: Simple task
```bash
python3 agent_loop.py "Create a Python function to validate email addresses"
```

### Multi-step: Interactive session
```bash
python3 agent_loop.py repl
# Enter multiple goals, each building on the previous
```

All goals entered in one `repl` run share one session. Background jobs started by a goal keep running for later goals in that session. Leaving the REPL closes the session and stops its jobs. Approvals given with "Yes, this session" last for that session only. An unlisted command is approved by its exact text, and an MCP tool by its name. Codebase-search state is also session-local and is not saved.

The runtime API (`AgentSession.run_goal(goal, criteria=...)`) and the CLI
(`run`, `resume`, `agent`, `skill`, and `command` with `--criteria`) can attach
trusted acceptance criteria to a goal. Trusted criteria are checked by the
runtime when the model stops. Model-proposed criteria are not trusted, and a
model statement alone never makes a run verified. Sessions with criteria are
saved as format 6.

### Targeted: Use agent expertise
```bash
python3 agent_loop.py agent coder "Implement user authentication with JWT"
python3 agent_loop.py agent investigator "Why are tests failing?"
python3 agent_loop.py agent code-reviewer "Security audit of auth.py"
```

### Restricted: Use skill
```bash
python3 agent_loop.py skill data-analyst "Analyze metrics.csv for trends"
python3 agent_loop.py skill python-helper "Format all Python files"
```

### With options
```bash
python3 agent_loop.py run "Fix bug" --allow --cache
python3 agent_loop.py agent coder "Refactor" --config prod-config.yaml
```

## Project Configuration

### Location: `src/config.py`

**Key settings:**
```python
LM_STUDIO_URL = "http://localhost:1234/v1/chat/completions"  # LLM endpoint
MODEL_NAME = "zai-org/glm-4.7-flash"                          # Model to use
LM_STUDIO_TIMEOUT = 300                                      # Per-read stream timeout
LM_STUDIO_CONNECT_TIMEOUT = 5                                # Connection timeout
MCP_TOOL_TIMEOUT = 30                                        # MCP call timeout
LM_STUDIO_RETRIES = 2                                        # Timeout retries
MAX_ITERATIONS = 100                                          # Max loop iterations
MAX_TOKENS = 131072                                           # Total conversation budget
COMPACT_THRESHOLD = 0.8                                       # Compact at 80%
MODEL_CONTEXT_WINDOW = 131072                                # Model context window

# Token Management (CRITICAL)
MODEL_CONTEXT_WINDOW = 131072                                 # Model's actual context
REQUEST_MAX_TOKENS = 8192                                     # Per-request output limit (YAML-settable, positive integer)
TEMPERATURE = None                                            # Explicit temperature 0-2; None leaves LM Studio's setting in effect

ALLOWED_TOOLS = {"ls", "cat", "grep", ...}                   # Allowed shell commands
ALLOWED_MCP_TOOLS = set()                                     # MCP allowlist
FILE_READ_MAX_BYTES = 1048576                                 # 1 MiB unbounded read cap
DIRECTORY_LIST_MAX_ENTRIES = 1000                             # Directory cap
EXPLORATION_WARNING_BYTES = 2097152                           # 2 MiB warning
EXPLORATION_WARNING_CALLS = 12                                # Consecutive-call warning
EXPLORATION_REPEAT_PATH_LIMIT = 3                             # Repeat-path warning
SESSION_STALE_AFTER_SECONDS = 600                             # Advisory report threshold
TEMPERATURE = None                                            # Omit to use server setting
```

`MAX_ITERATIONS` can also be set as an environment variable. The CLI
`--max-iterations N` option overrides both the environment and YAML settings.

**Token Configuration Examples:**
- **8K model:** `MODEL_CONTEXT_WINDOW = 8192`, `REQUEST_MAX_TOKENS = 2048`
- **16K model:** `MODEL_CONTEXT_WINDOW = 16384`, `REQUEST_MAX_TOKENS = 4096`
- **131K model:** `MODEL_CONTEXT_WINDOW = 131072`, `REQUEST_MAX_TOKENS = 8192`

**Customize by:**
1. Edit `src/config.py` directly (especially token settings!)
2. Pass `--config custom.yaml` on CLI
3. Use `--allow` to bypass restrictions

### MCP Tools: `mcp_servers.json`

Define external tool providers:
```json
{
  "mcpServers": {
    "server-name": {
      "command": "...",
      "args": [...]
    }
  }
}
```

### Project Rules: `AGENTS.md`

Create in project root to inject custom system prompts:
```markdown
# Project-Specific Guidelines

## Code Style
- [Your rules]

## Tool Restrictions
- [Your restrictions]
```

## Architecture Map

```
agent_loop (entry)
  ↓
cli.py (parse args, route commands)
  ↓
loop.py (main agent loop)
  ├─ agents_loader.py (load .md agent definitions)
  ├─ skills_loader.py (load skill definitions)
  ├─ tools/ (shell, files, mcp_client)
  └─ envelope.py (API calls)

Tools flow:
agents/coder.md (definition)
  → agents_loader.py (parse YAML, load prompt)
  → loop.py (use system prompt + tools)
  → dispatch.py (execute tool calls)
  → tools/* (actual implementation)
```

## Environment Setup

```bash
# Prerequisites
python3 --version  # 3.11+
node --version     # 14+ (required for MCP servers)
npm --version      # 6+

# Install runtime Python packages
pip install -r requirements/base.txt

# Install development and test packages when contributing
pip install -r requirements/dev.txt

# Pre-download MCP servers (optional, improves first-run performance)
npx -y @upstash/context7-mcp --help >/dev/null
npx -y context-mode --help >/dev/null

# Configure
cat mcp_servers.json  # Check MCP setup
cat src/config.py     # Review settings

# Verify
python3 agent_loop.py agents  # Should list agents
python3 agent_loop.py skills  # Should list skills
python3 agent_loop.py tools   # Should list available tools
```

## Debugging

### Enable verbose logging
Edit `src/config.py` and increase logging level, or use:
```python
import logging
logging.basicConfig(level=logging.DEBUG)
```

### Check what tools are available
```bash
python3 agent_loop.py tools
python3 agent_loop.py tools --config custom.yaml
```

### Trace a failing task
```bash
# Run with investigate agent (better for debugging)
python3 agent_loop.py agent investigator "Debug: [your error message]"

# Or in REPL for iterative debugging
python3 agent_loop.py repl
🎯 Show the error in [file]
🎯 What's causing line 42?
🎯 How do I fix it?
```

## Common Patterns

### Pattern 1: Code → Review → Fix
```bash
python3 agent_loop.py agent coder "Implement feature X"
python3 agent_loop.py agent code-reviewer "Review src/feature_x.py"
python3 agent_loop.py agent coder "Fix the review issues in src/feature_x.py"
```

### Pattern 2: Analyze → Explore → Learn
```bash
python3 agent_loop.py skill data-analyst "Analyze results.json"
python3 agent_loop.py repl
🎯 What does the data show?
🎯 How should I interpret these trends?
🎯 What's the root cause?
```

### Pattern 3: Debug → Fix → Verify
```bash
python3 agent_loop.py agent investigator "Debug the failing test"
python3 agent_loop.py agent coder "Implement the fix"
python3 agent_loop.py agent investigator "Verify the test passes now"
```

### Pattern 4: Interactive learning
```bash
python3 agent_loop.py repl
🎯 [Ask question 1]
🎯 [Follow-up question]
🎯 [Deep dive question]
🎯 [Example request]
🎯 exit
```

## Performance Tips

| Issue | Solution |
|-------|----------|
| Slow responses | Increase `LM_STUDIO_TIMEOUT` in config |
| Token limit exceeded | Reduce `MAX_TOKENS` or use session compaction |
| Tool permission prompts | Use `--allow` flag |
| MCP tools slow | Check MCP server health |
| Out of memory | Reduce `MAX_ITERATIONS` |

## File Structure for Reference

```
agent-loop/
├── README.md              # Full documentation ← START HERE
├── docs/examples.md       # Detailed usage scenarios
├── docs/reference.md      # Full reference
├── agent_loop.py          # Entry point (delegates to src/)
├── requirements/          # Runtime and development dependencies
│   ├── base.txt           # Runtime dependencies
│   └── dev.txt            # Development and test dependencies
├── requirements.txt       # Backward-compatible runtime shim
├── mcp_servers.json       # MCP configuration
├── AGENTS.md             # Project rules (create if needed)
├── src/
│   ├── main.py           # Entry point
│   ├── cli.py            # CLI router
│   ├── loop.py           # Agent loop logic
│   ├── config.py         # Configuration
│   ├── agents_loader.py  # Agent loading
│   ├── skills_loader.py  # Skill loading
│   ├── tools/            # Tool implementations
│   └── [other modules]
├── agents/               # Agent definitions (.md files)
├── skills/               # Skill definitions (.md files)
├── commands/             # Custom CLI commands
└── tests/                # Test suite
```

## Common Questions

**Q: How do I add a new agent?**  
A: Create `agents/my-agent.md` with YAML frontmatter and system prompt.

**Q: How do I restrict tools for a task?**  
A: Use a skill with limited `allowed-tools`, or edit `ALLOWED_TOOLS` in config.

**Q: Can I run multiple agents in parallel?**  
A: Not directly, but use interactive mode (`repl`) to coordinate manually.

**Q: How do I cache responses?**  
A: Use `--cache` flag: `agent coder "..." --cache`

**Q: Can I integrate with my own tools?**  
A: Yes, via MCP in `mcp_servers.json` or custom tools in `src/tools/`.

**Q: How do I resume work?**  
A: Use `python3 agent_loop.py sessions` to list, then `resume <id>`.

## See Also

- **Full Docs:** `README.md`
- **Examples:** `docs/examples.md`
- **Agent Definitions:** `agents/*.md`
- **Skill Definitions:** `skills/*.md`
- **Configuration:** `src/config.py`

## Built-in tools: registry and dispatch

Built-in tools are declared per family, and `src/tools/registry.py` holds the descriptors:

- **Schemas.** Provider-visible schemas are literals in `src/tools/__init__.py`: `get_job_tools()` for the managed-job tools and `_core_tool_schemas()` for `run_command`, `write_file`, `read_file`, and `list_directory`. `local_registry()` builds the immutable registry from them in that order, and `get_local_tools()` returns copies. `tests/fixtures/provider_schemas.json` is the golden snapshot; a deliberate schema change must update it.
- **Routing kinds.** Each registered name has one kind: `file`, `shell` (only `run_command`), or `job`. Names with the `mcp_` prefix route to MCP and are never registered locally. Local names may not use that prefix.
- **Dispatch.** `src/dispatch.py` selects a route from the kind, then the handler for each name. An unregistered name is rejected with an "Unknown tool" result before any handler runs. Authorization checks run before execution in every route; the registry grants nothing.

**Adding a built-in tool** takes two edits for a `file` tool: add its schema to `_core_tool_schemas()` (or `get_job_tools()` for a job tool), and add its handler branch in `dispatch_tool`. A new routing kind also needs its kind assigned in `local_registry()` and a route in `dispatch_tool_async`. The shell and job routes are fixed to `run_command` and the job tools. The test `test_every_registered_name_has_a_dispatch_handler` fails if a registered name has no handler.

**Authorization boundary.** Permissions are not declared in the registry. Shell commands are checked by the shell validator, managed jobs by the job start path, MCP tools by the MCP gate, and verification commands by the same shell path. File tools are limited to the working directory, not approved per call.

**Current limitations.** Handlers are not stored on descriptors; dispatch selects them by name. MCP tools are discovered from servers at runtime and are not individually registered. The registry is process-wide and immutable after first use; it holds no session state.
