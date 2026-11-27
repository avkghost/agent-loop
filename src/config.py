"""Configuration and global state for the agent loop."""

import os


def _positive_int_env(name: str, default: int) -> int:
    """Read a positive integer environment override with an actionable error."""
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a positive integer, got {raw!r}") from exc
    if value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {raw!r}")
    return value

# LM Studio configuration
LM_STUDIO_URL = "http://localhost:1234/v1/chat/completions"
MODEL_NAME = "zai-org/glm-4.7-flash"
LM_STUDIO_TIMEOUT = 300  # Read timeout in seconds; slow streams may pause between tokens
LM_STUDIO_CONNECT_TIMEOUT = 5  # Connection timeout
MCP_TOOL_TIMEOUT = 30  # Maximum time to await an MCP tool response

# Retry policy for slow/failing LM Studio
LM_STUDIO_RETRIES = 2  # Number of retries on timeout
LM_STUDIO_RETRY_BACKOFF = 2.0  # Backoff multiplier (1st retry: 10s, 2nd: 20s)
LM_STUDIO_RETRY_BASE = 10  # Initial backoff in seconds

# Loop control
MAX_ITERATIONS = _positive_int_env("MAX_ITERATIONS", 100)
MAX_TOKENS = 131072  # Total conversation budget
COMPACT_THRESHOLD = 0.8  # Start compacting at 80% of limit

# Model context window and per-request limits
MODEL_CONTEXT_WINDOW = 131072  # Model's context window size (currently loaded with 131K)
# Common values: 4096 (small), 8192, 16384, 32768, 65536, 131072 (large)
REQUEST_MAX_TOKENS = 8192  # Per-request output limit (increased for 131K context model); YAML: REQUEST_MAX_TOKENS
# File inspection limits. Ranged reads use zero-based line offsets and return at most this many bytes.
FILE_READ_MAX_BYTES = 1 << 20
DIRECTORY_LIST_MAX_ENTRIES = 1000
EXPLORATION_WARNING_BYTES = 2 << 20
EXPLORATION_WARNING_CALLS = 12
EXPLORATION_REPEAT_PATH_LIMIT = 3
SESSION_STALE_AFTER_SECONDS = 600
# Sampling temperature sent with each request. None (default) omits the field, so LM Studio's own setting applies.
# YAML: TEMPERATURE, a number from 0 to 2, or null.
TEMPERATURE = None

# Tool allowlists and state
ALLOWED_TOOLS = {
    "grep", "wget", "curl", "rg", "cat", "echo", "ls",
    "mkdir", "rm", "mv", "cp", "find", "python", "python3", "gcc", "npm", "ping", "nslookup",
    "timeout"
}
ALLOWED_MCP_TOOLS = set()  # Dynamically populated; starts empty (no implicit trust)

# Managed background jobs (src/jobs.py)
JOB_MAX_CONCURRENT = 4                 # running jobs at once; further start_job calls are refused
JOB_DEFAULT_LIFETIME_SECONDS = 600     # watchdog deadline when start_job gives no lifetime_seconds
JOB_MAX_LIFETIME_SECONDS = 3600        # largest lifetime_seconds a model may request
JOB_OUTPUT_BUFFER_BYTES = 1 << 20      # per stream; oldest bytes are dropped and reported
JOB_RETENTION_SECONDS = 600            # finished-job metadata is kept this long
JOB_RETENTION_MAX = 32                 # and at most this many finished jobs are kept
JOB_MAX_RETAINED = 8                   # unconfirmed stops kept for cleanup before new jobs are refused
JOB_GRACE_SECONDS = 5.0                # SIGTERM -> SIGKILL window for a job stop
JOB_KILL_CONFIRM_SECONDS = 5.0         # time to observe the group empty after SIGKILL
JOB_SHUTDOWN_TIMEOUT_SECONDS = 30      # runtime shutdown budget for stopping all jobs

# CLI flags
ALLOW_ALL = False  # Set by main.py based on --allow flag

# Commands that count as a codebase search. Whether a session has searched is session state (authorization.py).
SEARCH_COMMANDS = {"grep", "rg", "find"}
