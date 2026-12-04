# Reliability guarantees and limitations

## Session persistence

Session saves follow:

```text
validate → same-directory temp write → file fsync → atomic replace → directory fsync
```

Failure before replacement preserves the previous file. If replacement has
occurred but directory fsync fails, the new complete session may be observable
and the error is reported as ambiguous. Orphan temporary files do not become
active sessions. Partial or corrupt JSON fails closed.

## Recovery and MCP

Recovery preserves `unknown` for unresolved external operations and never
automatically redispatches them. MCP validation failures before submission are
local failures; timeout, disconnect, malformed response, and remote error after
submission remain conservative.

Schema-validation responses that explicitly reject malformed MCP arguments are
classified as retryable validation failures rather than unknown side effects.
Generic remote MCP errors remain unknown because a remote error does not prove
that an operation did not begin.

## Progress and exploration boundaries

The loop stops when it detects exact repeated tool calls, growing command
variants with the same empty failure result, or a bounded streak of read-only
Git inspection commands. File exploration separately warns on output volume,
consecutive inspection calls, and repeated paths. These safeguards end a run
with `needs_attention`; they do not silently drop tool-call results.

## Evidence-to-Claim

Review runners use immutable bundles, provenance, source/chunk attribution,
strict JSON schema validation, and fail-closed scoring.

## Explicit limitations

- No exactly-once guarantee is claimed for external side effects.
- Power-loss durability for a particular filesystem, device, or hardware cache
  is not claimed.
- Detached processes after SIGKILL, crash, or power loss are not guaranteed to
  be cleaned up.
- The runtime is not an operating-system sandbox.
