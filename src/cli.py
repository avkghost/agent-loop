"""CLI interface with argparse subcommands."""

import sys
import argparse
import asyncio
import json
import shlex
import uuid
from collections import Counter
from datetime import datetime
from pathlib import Path

from . import acceptance, compaction, config, loop, jobs, terminal_input, verification
from .authorization import SessionAuthorization
from .runtime import AgentRuntime, SessionError, load_mcp_config
from .config_loader import load_config, apply_config_overrides
from .session import (SESSION_FORMAT, SessionLoadError, SessionValidationError, find_session_by_run_id,
                      list_sessions, load_session, validate_session_data, resume_history)
from .execution import ExecutionJournal
from .tools.mcp_client import MCPClientManager
from .agents_loader import load_agents, get_agent_description
from .skills_loader import load_skills
from .commands_loader import load_commands
from .orchestration import run_orchestrated_command


def _add_verification_options(parser) -> None:
    parser.add_argument("--criteria", metavar="PATH",
                        help="JSON document of trusted acceptance criteria; completion is verified against them")
    parser.add_argument("--verification-cycles", type=int, default=2, metavar="N",
                        help=f"verification cycles, 1 to {verification.MAX_VERIFICATION_CYCLES} (default 2)")


def _positive_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a positive integer") from exc
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def _add_iteration_option(parser) -> None:
    parser.add_argument("--max-iterations", type=_positive_int, metavar="N",
                        help="maximum agent-loop iterations for this invocation")


def parse_args(args=None):
    """Parse command-line arguments with subcommands."""
    parser = argparse.ArgumentParser(
        description="Autonomous agent loop with MCP support",
        prog="agent-loop"
    )

    subparsers = parser.add_subparsers(dest="command", help="Command to run")

    # run: Execute a single goal
    run_parser = subparsers.add_parser("run", help="Run agent for a goal")
    run_parser.add_argument("goal", help="Goal for the agent")
    run_parser.add_argument("--allow", action="store_true", help="Allow all tools")
    run_parser.add_argument("--config", help="Config file path")
    run_parser.add_argument("--cache", action="store_true", help="Enable response caching")
    _add_iteration_option(run_parser)
    _add_verification_options(run_parser)

    # repl: Interactive REPL mode
    repl_parser = subparsers.add_parser("repl", help="Interactive REPL mode")
    repl_parser.add_argument("--allow", action="store_true", help="Allow all tools")
    repl_parser.add_argument("--config", help="Config file path")
    repl_parser.add_argument("--cache", action="store_true", help="Enable response caching")
    _add_iteration_option(repl_parser)

    # resume: Resume a saved session
    resume_parser = subparsers.add_parser("resume", help="Resume a saved session")
    resume_parser.add_argument("session_id", help="Session ID to resume")
    resume_parser.add_argument("--allow", action="store_true", help="Allow all tools")
    resume_parser.add_argument("--cache", action="store_true", help="Enable response caching")
    _add_iteration_option(resume_parser)
    _add_verification_options(resume_parser)

    # sessions: List saved sessions
    sessions_parser = subparsers.add_parser("sessions", help="List saved sessions")

    # inspect: Show persisted execution state without resuming or dispatching anything
    inspect_parser = subparsers.add_parser("inspect", help="Inspect a saved session without running it")
    inspect_parser.add_argument("session_id", help="Session ID to inspect")

    # report: Summarize persisted session state without resuming or dispatching anything
    report_parser = subparsers.add_parser("report", help="Report persisted session state")
    report_parser.add_argument("session_id", help="Session ID or run ID to report")
    report_parser.add_argument("--format", choices=("text", "json"), default="text",
                               help="Report format (default: text)")

    # tools: List available tools
    tools_parser = subparsers.add_parser("tools", help="List available tools")
    tools_parser.add_argument("--config", help="Config file path")

    # config: Show effective configuration
    config_parser = subparsers.add_parser("config", help="Show effective configuration")
    config_parser.add_argument("--config", help="Config file path")

    # agent: Run with a named agent
    agent_parser = subparsers.add_parser("agent", help="Run agent with a specific persona")
    agent_parser.add_argument("name", help="Agent name")
    agent_parser.add_argument("goal", help="Goal for the agent")
    agent_parser.add_argument("--allow", action="store_true", help="Allow all tools")
    agent_parser.add_argument("--config", help="Config file path")
    _add_iteration_option(agent_parser)
    _add_verification_options(agent_parser)

    # agents: List available agents
    agents_parser = subparsers.add_parser("agents", help="List available agents")

    # skill: Run with a named skill
    skill_parser = subparsers.add_parser("skill", help="Run skill with a specific capability package")
    skill_parser.add_argument("name", help="Skill name")
    skill_parser.add_argument("goal", help="Goal for the skill")
    skill_parser.add_argument("--allow", action="store_true", help="Allow all tools")
    skill_parser.add_argument("--config", help="Config file path")
    _add_iteration_option(skill_parser)
    _add_verification_options(skill_parser)

    # skills: List available skills
    skills_parser = subparsers.add_parser("skills", help="List available skills")

    # command: Run a Python command handler or Markdown prompt command
    command_parser = subparsers.add_parser("command", help="Run a custom command")
    command_parser.add_argument("name", help="Command name")
    command_parser.add_argument("arguments", nargs="*", help="Arguments passed to the command template")
    command_parser.add_argument("--allow", action="store_true", help="Allow all tools")
    command_parser.add_argument("--config", help="Config file path")
    _add_iteration_option(command_parser)
    _add_verification_options(command_parser)

    commands_parser = subparsers.add_parser("commands", help="List custom commands")
    mcp_parser = subparsers.add_parser("mcp", help="List configured MCP servers")
    mcp_parser.add_argument("--connect", action="store_true", help="Connect and show negotiated MCP diagnostics")

    # Backward compatibility: if first arg isn't a subcommand, prepend "run".
    # Help is global parser input and must be handled before the shorthand rewrite;
    # otherwise ``agent-loop --help`` becomes a goal named ``--help``.
    if args is None:
        args = sys.argv[1:]
    else:
        args = list(args)

    subcommands = {"run", "repl", "resume", "sessions", "inspect", "report", "tools", "config",
                   "agent", "agents", "skill", "skills", "command", "commands", "mcp"}
    if args and args[0] not in subcommands and args[0] not in {"-h", "--help"}:
        args = ["run"] + args

    return parser.parse_args(args)


def _report(outcome) -> None:
    """Human-readable final status of one goal. The RunOutcome itself is returned to callers."""
    if outcome is None:
        return
    print(f"\n🧾 Run {outcome.run_id}: {outcome.status} — {outcome.reason}")


def _print_commands() -> None:
    """List Python handlers and Markdown prompt commands."""
    commands = load_commands()
    if not commands:
        print("No commands found")
        return
    print(f"\n🧩 Available Commands ({len(commands)} total):\n")
    for name, item in commands.items():
        kind = "handler" if item.handler is not None else (
            f"Markdown orchestration ({len(item.workstreams or [])} workstreams)"
            if item.mode == "orchestrate" else "Markdown prompt")
        print(f"  • {name} ({kind})\n    {item.description}\n")


def _redact_mcp_value(value):
    """Redact likely credentials before displaying MCP configuration."""
    if isinstance(value, dict):
        return {key: ("<redacted>" if any(token in key.lower() for token in ("key", "token", "secret", "password"))
                      else _redact_mcp_value(item)) for key, item in value.items()}
    if isinstance(value, list):
        redacted = []
        redact_next = False
        for item in value:
            if redact_next:
                redacted.append("<redacted>")
                redact_next = False
            else:
                redacted.append(_redact_mcp_value(item))
            if isinstance(item, str) and item.lower().lstrip("-") in {"api-key", "token", "secret", "password"}:
                redact_next = True
        return redacted
    return value


def _jsonable_cli(value):
    """Render SDK/Pydantic MCP results for explicit CLI commands."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(key): _jsonable_cli(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable_cli(item) for item in value]
    dump = getattr(value, "model_dump", None)
    if callable(dump):
        return _jsonable_cli(dump(mode="json"))
    return str(value)


def _print_mcp_servers() -> None:
    """List configured MCP servers without connecting to them or exposing credentials."""
    configured = load_mcp_config().get("mcpServers", {})
    if not configured:
        print("No MCP servers configured")
        return
    print(f"\n🔌 Configured MCP Servers ({len(configured)} total):\n")
    for name, server in configured.items():
        safe = _redact_mcp_value(server)
        transport = "HTTP" if safe.get("type") == "http" or "url" in safe else "stdio"
        print(f"  • {name} ({transport})")
        print(f"    {json.dumps(safe, ensure_ascii=False)}\n")


def _valid_cycles(cycles: int) -> bool:
    if isinstance(cycles, int) and not isinstance(cycles, bool) and 1 <= cycles <= verification.MAX_VERIFICATION_CYCLES:
        return True
    print(f"❌ --verification-cycles must be an integer from 1 to {verification.MAX_VERIFICATION_CYCLES}")
    return False


def _criteria_from_path(path: str):
    """Read, parse and check a criteria document before any session or model request exists. None means it was
    refused, and the reasons have been printed."""
    try:
        text = Path(path).read_text(encoding="utf-8")
    except UnicodeDecodeError:
        print(f"❌ Criteria file {path} is not UTF-8 text; nothing was run.")
        return None
    except OSError as e:
        print(f"❌ Cannot read criteria file {path}: {e.strerror or e}; nothing was run.")
        return None
    try:
        criteria = acceptance.parse_criteria_document(text, max_criteria=verification.VerificationEngine().max_checks)
    except acceptance.CriterionDocumentError as e:
        print(f"❌ Invalid criteria file {path}; nothing was run:")
        for problem in e.problems:
            print(f"   - {problem}")
        return None
    authorization = SessionAuthorization.from_config()
    problems = []
    for criterion in criteria:
        reason = verification.declaration_problem(criterion, authorization)
        if reason:
            problems.append(f"{criterion.criterion_id}: {reason}")
    if problems:
        print(f"❌ Criteria file {path} declares checks that could never run; nothing was run:")
        for problem in problems:
            print(f"   - {problem}")
        return None
    return criteria


def _render_command_prompt(prompt: str, arguments: list) -> str:
    """Expand the small, portable argument contract supported by Markdown commands."""
    rendered = prompt
    for index, argument in reversed(list(enumerate(arguments))):
        rendered = rendered.replace(f"$ARGUMENTS[{index}]", argument)
    rendered = rendered.replace("$ARGUMENTS", " ".join(arguments))
    return rendered


def _resolve_slash_request(text: str):
    """Resolve a REPL slash request without starting a model run for listings.

    Explicit forms are ``/command NAME ...``, ``/skill NAME ...`` and
    ``/agent NAME ...``.  A bare ``/NAME ...`` resolves command, skill, then
    agent, which keeps interactive use concise while remaining deterministic.
    """
    try:
        parts = shlex.split(text)
    except ValueError as exc:
        print(f"❌ Invalid slash command: {exc}")
        return None
    if not parts or not parts[0].startswith("/"):
        return None
    verb = parts[0][1:]
    args = parts[1:]
    if verb in {"commands", "skills", "agents", "mcp", "help"}:
        return {"kind": "list", "name": verb, "args": args}
    if verb in {"resource", "prompt"}:
        if len(args) < 2:
            print(f"❌ /{verb} requires SERVER and NAME/URI")
            return None
        return {"kind": verb, "name": args[0], "args": args[1:]}

    commands = load_commands()
    skills = load_skills()
    agents = load_agents()
    if verb in {"command", "skill", "agent"}:
        if not args:
            print(f"❌ /{verb} requires a name")
            return None
        name, remainder = args[0], args[1:]
        selected = {"command": commands, "skill": skills, "agent": agents}[verb].get(name)
        if selected is None:
            print(f"❌ {verb.title()} not found: {name}")
            return None
        return {"kind": verb, "name": name, "args": remainder, "selected": selected}

    for kind, available in (("command", commands), ("skill", skills), ("agent", agents)):
        if verb in available:
            return {"kind": kind, "name": verb, "args": args, "selected": available[verb]}
    print(f"❌ Slash command not found: /{verb}. Use /commands, /skills, or /agents.")
    return None


def _repl_slash_listing(name: str) -> bool:
    """Print a slash listing; return True when the request is handled."""
    if name == "commands":
        _print_commands()
    elif name == "skills":
        skills = load_skills()
        print(f"\n💡 Available Skills ({len(skills)} total):\n")
        for skill_name, skill in skills.items():
            print(f"  • {skill_name} — {skill.description}")
    elif name == "agents":
        agents = load_agents()
        print(f"\n🤖 Available Agents ({len(agents)} total):\n")
        for agent_name, agent in agents.items():
            print(f"  • {agent_name} — {get_agent_description(agent)}")
    elif name == "mcp":
        _print_mcp_servers()
    elif name == "help":
        print("Slash commands: /commands, /skills, /agents, /mcp, /resource SERVER URI, /prompt SERVER NAME [key=value]")
        print("               /command NAME [args], /skill NAME GOAL, /agent NAME GOAL")
    else:
        return False
    return True


def _latest_results(session_id: str, run_id: str):
    """The latest attempt per criterion for one run, read back from the saved session. None if it cannot be read."""
    try:
        data = load_session(session_id)
    except SessionLoadError:
        return None
    if not data or "criteria" not in data or "verification_results" not in data:
        return {}
    try:
        criteria = acceptance.validate_criteria(data["criteria"])
        results = verification.validate_results(data["verification_results"], criteria)
    except ValueError:
        return None
    return verification.VerificationEngine.current(item for item in results if item.run_id == run_id)


def _verdict(outcome, criteria, latest):
    status = outcome.status
    if status == "completed_verified":
        return "VERIFIED", f"all {len(criteria)} trusted criteria passed"
    if status == "completed_unverified":
        return ("COMPLETED WITHOUT TRUSTED CRITERIA",
                "the model stopped and nothing was verified; pass --criteria to verify completion")
    if status == "needs_attention":
        if criteria and latest and not all(
                latest.get(c.criterion_id) and latest[c.criterion_id].status == verification.VerificationStatus.PASSED.value
                for c in criteria):
            return "FAILED VERIFICATION", "required criteria did not pass within the verification budget"
        return "NEEDS ATTENTION", outcome.reason
    if status in ("blocked", "unknown", "provider_failed"):
        return "AUTHORIZATION OR EXECUTION FAILURE", outcome.reason
    if status in ("interrupted", "limit_reached"):
        return "INTERRUPTED OR INCOMPLETE", outcome.reason
    return status.upper(), outcome.reason


def _unresolved_unknowns(session_id: str) -> int:
    """Tool outcomes this session records as unknown. Nothing resolves them: they are never retried."""
    try:
        data = load_session(session_id)
    except SessionLoadError:
        return 0
    if not data:
        return 0
    return sum(1 for item in data.get("execution", []) if isinstance(item, dict) and item.get("status") == "unknown")


def _report_run(outcome, session_id: str, criteria) -> None:
    """Final status of a run that had (or lacked) trusted criteria, with each criterion's latest evidence."""
    if outcome is None:
        return
    latest = _latest_results(session_id, outcome.run_id) if criteria else {}
    label, detail = _verdict(outcome, criteria or [], latest)
    print(f"\n🧾 Run {outcome.run_id}: {label} — {detail}")
    print(f"   session_id: {session_id}")
    print(f"   status {outcome.status}: {outcome.reason}")
    unknown = _unresolved_unknowns(session_id)
    if unknown:
        print(f"   ⚠️  {unknown} tool outcome(s) in this session are recorded as unknown and were not retried. "
              "This verdict does not resolve them.")
    if not criteria:
        return
    if latest is None:
        print("   evidence: the verification results could not be read back from the session")
        latest = {}
    for criterion in criteria:
        result = latest.get(criterion.criterion_id)
        if result is None:
            line = "not checked"
        else:
            line = f"{result.status} (attempt {result.attempt} of {result.budget}): {result.observation}"
        print(f"   · {criterion.criterion_id} [{criterion.criterion_type}]: {line}")


def _inspect_session(session_id: str) -> None:
    """Print persisted session and execution state without changing or resuming it."""
    requested_id = session_id
    if session_id.startswith("run_"):
        resolved = find_session_by_run_id(session_id)
        if resolved:
            session_id = resolved
            print(f"ℹ️ Resolved run_id {requested_id} to session_id {session_id}")
    try:
        data = load_session(session_id)
    except SessionLoadError as e:
        print(f"❌ Cannot load session ({e.category}): {e}")
        return
    if not data:
        print(f"❌ Session not found: {session_id}")
        return
    try:
        validate_session_data(data)
    except SessionValidationError as e:
        print(f"❌ Cannot inspect session: {e}")
        return

    records = [item for item in data.get("execution", []) if isinstance(item, dict)]
    print(f"📂 Session: {data.get('session_id', session_id)}")
    print(f"   goal: {data.get('goal', '')}")
    print(f"   format: {data.get('format', 'legacy')}")
    print(f"   saved_at: {data.get('saved_at', '-')}")
    print(f"   messages: {len(data.get('messages', []))}")
    print(f"   estimated context tokens: {compaction.estimate_tokens(data.get('messages', []))}")
    diagnostics = data.get("diagnostics") or {}
    if diagnostics:
        print(f"   exploration: {diagnostics.get('calls', 0)} calls, "
              f"{diagnostics.get('output_bytes', 0)} output bytes, "
              f"{diagnostics.get('warnings', 0)} warnings")
    runs = data.get("runs", [])
    if runs:
        latest = runs[-1]
        session_state = _session_state(data, latest)
        print(f"   session state: {session_state}")
        print(f"   latest run: {latest.get('run_id', '<missing>')} status={latest.get('status', 'unknown')} "
              f"iteration={latest.get('iteration_count', 0)}")
    print(f"   execution records: {len(records)}")
    if not records:
        print("   no execution records")
        return
    for record in records:
        status = record.get("status", "unknown")
        category = record.get("error_category") or "-"
        origin = record.get("origin_run_id") or "legacy"
        print(f"   • {record.get('tool_call_id', '<missing>')} {record.get('tool_name', '<missing>')} "
              f"status={status} category={category} origin={origin}")
        if status == "unknown":
            print(f"     outcome: {record.get('outcome')}")


def _session_report(session_id: str, output_format: str = "text") -> None:
    """Print a bounded report from persisted session, run, evidence, and execution records."""
    requested_id = session_id
    if session_id.startswith("run_"):
        resolved = find_session_by_run_id(session_id)
        if resolved:
            session_id = resolved
    try:
        data = load_session(session_id)
    except SessionLoadError as e:
        print(f"❌ Cannot load session ({e.category}): {e}")
        return
    if not data:
        print(f"❌ Session not found: {session_id}")
        return
    try:
        validate_session_data(data)
    except SessionValidationError as e:
        print(f"❌ Cannot report session: {e}")
        return

    runs = [item for item in data.get("runs", []) if isinstance(item, dict)]
    evidence = [item for item in data.get("evidence", []) if isinstance(item, dict)]
    execution = [item for item in data.get("execution", []) if isinstance(item, dict)]
    latest_run = runs[-1] if runs else None
    report = {
        "session_id": data.get("session_id", session_id),
        "requested_id": requested_id,
        "goal": data.get("goal", ""),
        "format": data.get("format", "legacy"),
        "saved_at": data.get("saved_at"),
        "message_count": len(data.get("messages", [])),
        "estimated_context_tokens": compaction.estimate_tokens(data.get("messages", [])),
        "configured_context_window": config.MODEL_CONTEXT_WINDOW,
        "runs": runs,
        "run_status_counts": dict(Counter(item.get("status", "unknown") for item in runs)),
        "execution_record_count": len(execution),
        "execution_status_counts": dict(Counter(item.get("status", "unknown") for item in execution)),
        "evidence_count": len(evidence),
        "evidence_outcome_counts": dict(Counter(item.get("outcome", "unknown") for item in evidence)),
        "unknown_execution_count": sum(item.get("status") == "unknown" for item in execution),
        "diagnostics": data.get("diagnostics") or {},
        "session_state": _session_state(data, latest_run),
    }
    if output_format == "json":
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return

    print(f"📊 Session report: {report['session_id']}")
    if requested_id != report["session_id"]:
        print(f"   requested run_id: {requested_id}")
    print(f"   goal: {report['goal']}")
    print(f"   saved_at: {report['saved_at'] or '-'}")
    print(f"   session state: {report['session_state']}")
    print(f"   messages: {report['message_count']}")
    print(f"   estimated context: {report['estimated_context_tokens']} / "
          f"{report['configured_context_window']} tokens")
    if report["diagnostics"]:
        diagnostics = report["diagnostics"]
        print(f"   exploration: {diagnostics.get('calls', 0)} calls, "
              f"{diagnostics.get('output_bytes', 0)} output bytes, "
              f"{diagnostics.get('warnings', 0)} warnings")
    print(f"   runs: {len(runs)} ({report['run_status_counts'] or 'none'})")
    for item in runs:
        print(f"   • {item.get('run_id', '<missing>')} status={item.get('status', 'unknown')} "
              f"iteration={item.get('iteration_count', 0)} reason={item.get('reason', '-')}")
    print(f"   execution: {report['execution_record_count']} ({report['execution_status_counts'] or 'none'})")
    print(f"   evidence: {report['evidence_count']} ({report['evidence_outcome_counts'] or 'none'})")
    if report["unknown_execution_count"]:
        print(f"   ⚠️ unknown execution outcomes: {report['unknown_execution_count']}")


def _session_state(data, latest_run):
    """Classify persisted activity; running-state age is advisory, not process ownership."""
    if not latest_run or latest_run.get("status") != "running":
        return latest_run.get("status", "no_runs") if latest_run else "no_runs"
    saved_at = data.get("saved_at")
    try:
        age = (datetime.now() - datetime.fromisoformat(saved_at)).total_seconds()
    except (TypeError, ValueError):
        return "running-unknown-age"
    return "stale-running" if age > config.SESSION_STALE_AFTER_SECONDS else "active"


def _close_repl(runtime, repl_session) -> None:
    """Close the REPL session and shut the runtime down. A refusal or failure is reported, not raised."""
    try:
        if repl_session is not None:
            repl_session.close()
        runtime.shutdown()
    except SessionError as e:
        print(f"❌ {e}")


def main(args=None):
    """Main CLI entry point. Managed jobs still running when the runtime exits are terminated."""
    try:
        return _main(args)
    finally:
        jobs.shutdown_runtime()


def _main(args=None):
    """Main CLI entry point."""
    parsed = parse_args(args)
    command = parsed.command

    # Default to repl if no command provided
    if not command:
        command = "repl"
        print("No command specified. Starting interactive REPL mode.")
        print("Use: python3 agent_loop.py run '<goal>' to run directly")
        print("     python3 agent_loop.py agent <name> '<goal>' to run with an agent\n")

    # Load config file if specified
    if hasattr(parsed, "config") and parsed.config:
        config_data = load_config(parsed.config)
        apply_config_overrides(config_data)

    # Set global flags
    if hasattr(parsed, "allow") and parsed.allow:
        config.ALLOW_ALL = True
    if hasattr(parsed, "max_iterations") and parsed.max_iterations is not None:
        config.MAX_ITERATIONS = parsed.max_iterations

    # Handle commands
    if command == "run":
        if not hasattr(parsed, "goal") or not parsed.goal:
            print("Error: 'run' command requires a goal argument")
            print("Usage: python3 agent_loop.py run '<goal>'")
            return
        goal = parsed.goal
        if not _valid_cycles(parsed.verification_cycles):
            return
        criteria = _criteria_from_path(parsed.criteria) if parsed.criteria is not None else []
        if criteria is None:
            return
        session_id = str(uuid.uuid4())
        print(f"🧭 Session: {session_id}")
        outcome = loop.agent_loop(goal, session_id=session_id, criteria=criteria,
                                  verification_cycles=parsed.verification_cycles)
        _report_run(outcome, session_id, criteria)

    elif command == "repl":
        # One stable session for every goal in this REPL; it closes (and stops its jobs) on exit
        print("🔄 Starting interactive agent loop (type 'exit' or 'quit' to exit)")
        runtime = AgentRuntime(mcp_config=load_mcp_config())
        asyncio.set_event_loop(runtime.event_loop)
        repl_session = None
        try:
            repl_session = runtime.open_session()
            print(f"🧭 Session: {repl_session.session_id}")
            while True:
                try:
                    goal = terminal_input.read_goal("\n🎯 Enter goal (or 'exit'/'quit' to exit): ").strip()
                    if goal.lower() in ("exit", "quit"):
                        break
                    if goal.lower() in ("/commands", "commands"):
                        _print_commands()
                        continue
                    if goal.lower() in ("/mcp", "mcp"):
                        _print_mcp_servers()
                        continue
                    if not goal:
                        continue

                    slash = _resolve_slash_request(goal) if goal.startswith("/") else None
                    if slash is not None:
                        if slash["kind"] == "list":
                            _repl_slash_listing(slash["name"])
                            continue
                        if slash["kind"] in {"resource", "prompt"}:
                            manager = repl_session.mcp_client
                            server_name, values = slash["name"], slash["args"]
                            try:
                                if slash["kind"] == "resource":
                                    result = runtime.event_loop.run_until_complete(
                                        manager.read_resource(server_name, values[0]))
                                else:
                                    prompt_args = {}
                                    for item in values[1:]:
                                        if "=" not in item:
                                            raise ValueError("prompt arguments must use key=value")
                                        key, value = item.split("=", 1)
                                        prompt_args[key] = value
                                    result = runtime.event_loop.run_until_complete(
                                        manager.get_prompt(server_name, values[0], prompt_args))
                                print(json.dumps(_jsonable_cli(result), indent=2, ensure_ascii=False))
                            except Exception as exc:
                                print(f"❌ MCP {slash['kind']} failed: {type(exc).__name__}: {exc}")
                            continue
                        selected = slash["selected"]
                        arguments = slash["args"]
                        if slash["kind"] == "command" and selected.handler is not None:
                            selected.handler(arguments)
                            continue
                        if slash["kind"] == "command":
                            if not selected.prompt:
                                print(f"❌ Command {slash['name']} has no executable prompt")
                                continue
                            if selected.mode == "orchestrate":
                                try:
                                    outcome = run_orchestrated_command(
                                        runtime, repl_session, selected, arguments)
                                    _report(outcome)
                                except Exception as exc:
                                    print(f"❌ Command {slash['name']} failed: {type(exc).__name__}: {exc}")
                                continue
                            run_goal = " ".join(arguments).strip() or f"Execute the {slash['name']} command workflow"
                            system_prompt = _render_command_prompt(selected.prompt, arguments)
                            system_prompt += (
                                "\n\nRuntime adapter instructions:\n"
                                "- The user request has already been supplied below; do not ask for it again.\n"
                                "- Begin the substantive workflow immediately.\n"
                                f"- User request: {run_goal}\n"
                            )
                            tool_allowlist = None
                        elif slash["kind"] == "skill":
                            if not arguments:
                                print(f"❌ /skill {slash['name']} requires a goal")
                                continue
                            run_goal = " ".join(arguments)
                            system_prompt = selected.system_prompt
                            tool_allowlist = selected.allowed_tools
                        else:  # agent
                            if not arguments:
                                print(f"❌ /agent {slash['name']} requires a goal")
                                continue
                            run_goal = " ".join(arguments)
                            system_prompt = selected.system_prompt
                            tool_allowlist = selected.tools
                        task = runtime.event_loop.create_task(
                            repl_session.run_goal(
                                run_goal,
                                system_prompt_override=system_prompt,
                                tool_allowlist_override=tool_allowlist,
                            )
                        )
                    else:
                        task = runtime.event_loop.create_task(repl_session.run_goal(goal))
                    try:
                        outcome = runtime.event_loop.run_until_complete(task)
                    except KeyboardInterrupt:
                        # A goal interrupted inside its own run has already recorded itself and cleared its
                        # busy flag. Only a goal still pending is cancelled through its own path. A finished
                        # task must not be awaited again: the loop would wait forever on it.
                        if not task.done():
                            task.cancel()
                            try:
                                runtime.event_loop.run_until_complete(task)
                            except asyncio.CancelledError:
                                pass
                        raise
                    _report(outcome)
                except KeyboardInterrupt:
                    print("\n\nExiting...")
                    break
                except SessionError as e:
                    print(f"❌ {e}")
                    break
        finally:
            _close_repl(runtime, repl_session)

    elif command == "resume":
        try:
            session_data = load_session(parsed.session_id)
        except SessionLoadError as e:
            print(f"❌ Cannot load session ({e.category}): {e}")
            return
        if not session_data:
            print(f"❌ Session not found: {parsed.session_id}")
            return

        messages = session_data.get("messages", [])
        try:
            session_kind = validate_session_data(session_data)
        except SessionValidationError as e:
            print(f"❌ Cannot resume session: {e}")
            return

        prior_runs, prior_evidence, legacy_history = resume_history(session_data)
        resume_kwargs = {"resume_runs": prior_runs, "resume_evidence": prior_evidence,
                         "legacy_history": legacy_history}
        if session_kind in ("structured", "structured_legacy"):
            objective = session_data.get("objective")
            summary = session_data.get("summary")
            execution = session_data.get("execution", [])
            # Merge, never replace: the run history and legacy flag above must still reach the loop
            resume_kwargs.update({
                "resume_objective": objective,
                "resume_summary": summary,
                "resume_execution": execution,
                "resume_criteria": session_data.get("criteria", []),
                "resume_verification_results": session_data.get("verification_results", []),
            })
        else:
            legacy_objective = next(
                (m.get("content") for m in messages if m.get("role") == "user"),
                None,
            )
            if isinstance(legacy_objective, str):
                resume_kwargs["resume_objective"] = legacy_objective

        if not _valid_cycles(parsed.verification_cycles):
            return
        # The trusted contract persisted with the session. A resumed run is checked against it, never against a
        # silently empty set: supplying different criteria is refused, and dropping them is not possible.
        persisted = []
        if session_data.get("criteria"):
            persisted = acceptance.contract_of(acceptance.validate_criteria(session_data["criteria"]))
            # Restored checks are judged by the current configuration, not the one that was in force when they were saved
            current = SessionAuthorization.from_config()
            stale = [f"{item.criterion_id}: {reason}" for item in persisted
                     for reason in [verification.declaration_problem(item, current)] if reason]
            if stale:
                print("❌ The session's trusted criteria are not valid under the current configuration; nothing was run:")
                for problem in stale:
                    print(f"   - {problem}")
                return
        if parsed.criteria is not None:
            supplied = _criteria_from_path(parsed.criteria)
            if supplied is None:
                return
            if not persisted:
                print("❌ This session was started without trusted criteria, so criteria cannot be added on resume. "
                      "Start a new run with --criteria instead; nothing was run.")
                return
            if not acceptance.same_contract(supplied, persisted):
                print(f"❌ The criteria in {parsed.criteria} differ from the session's trusted criteria "
                      f"(contract {acceptance.contract_fingerprint(persisted)}); nothing was run.")
                return
        run_criteria = []
        if persisted:
            existing = {item["criterion_id"] for item in session_data["criteria"]}
            generation = len({item["run_id"] for item in session_data["criteria"]})
            try:
                run_criteria = acceptance.resumed_copies(persisted, existing, generation)
            except acceptance.CriterionDocumentError as e:
                print(f"❌ {e}; nothing was run.")
                return
            print(f"🔒 Trusted criteria carried over from the session: {len(run_criteria)} check(s), "
                  f"contract {acceptance.contract_fingerprint(persisted)}")

        print(f"📂 Resuming session: {session_data.get('goal', 'Unknown goal')}")
        outcome = loop.agent_loop(
            session_data.get("goal", ""),
            session_id=parsed.session_id,
            resume_messages=messages,
            criteria=run_criteria,
            verification_cycles=parsed.verification_cycles,
            **resume_kwargs,
        )
        _report_run(outcome, parsed.session_id, run_criteria)

    elif command == "sessions":
        sessions = list_sessions()
        if not sessions:
            print("No saved sessions found")
            return

        print(f"\n{'Session ID':<40} {'Goal':<30} {'Messages':<8}")
        print("-" * 80)
        for session in sessions:
            print(f"{session['session_id']:<40} {session['goal']:<30} {session['message_count']:<8}")

    elif command == "inspect":
        _inspect_session(parsed.session_id)

    elif command == "report":
        _session_report(parsed.session_id, parsed.format)

    elif command == "tools":
        from .tools import get_all_tools

        mcp_client = MCPClientManager()
        event_loop = asyncio.new_event_loop()
        asyncio.set_event_loop(event_loop)

        try:
            import json
            from pathlib import Path
            config_path = Path("mcp_servers.json")
            if config_path.exists():
                with open(config_path) as f:
                    mcp_config = json.load(f)
            else:
                mcp_config = {}

            event_loop.run_until_complete(mcp_client.connect_all(mcp_config))
            tools = get_all_tools(mcp_client)

            print(f"\n📋 Available Tools ({len(tools)} total):\n")
            for tool in tools:
                if tool.get("type") == "function":
                    func = tool.get("function", {})
                    print(f"  • {func.get('name')}")
                    print(f"    {func.get('description', 'No description').split(chr(10))[0]}\n")
        finally:
            event_loop.run_until_complete(mcp_client.close_all())
            event_loop.close()

    elif command == "config":
        config_data = load_config(parsed.config if hasattr(parsed, "config") else None)
        print("\n📋 Effective Configuration:\n")
        print(f"LM_STUDIO_URL: {config.LM_STUDIO_URL}")
        print(f"MODEL_NAME: {config.MODEL_NAME}")
        print(f"MAX_ITERATIONS: {config.MAX_ITERATIONS}")
        print(f"MAX_TOKENS: {config.MAX_TOKENS}")
        print(f"COMPACT_THRESHOLD: {config.COMPACT_THRESHOLD}")
        print(f"ALLOWED_TOOLS: {config.ALLOWED_TOOLS}")

        if config_data:
            print("\n📁 Loaded from config file:")
            print(f"  {config_data}")

    elif command == "agents":
        agents = load_agents()
        if not agents:
            print("No agents found")
            return

        print(f"\n🤖 Available Agents ({len(agents)} total):\n")
        for name, agent in agents.items():
            description = get_agent_description(agent)
            print(f"  • {name}")
            print(f"    {description}")
            print(f"    Model: {agent.model}, Tools: {len(agent.tools)}\n")

    elif command == "agent":
        agents = load_agents()
        if parsed.name not in agents:
            print(f"❌ Agent not found: {parsed.name}")
            return

        if not _valid_cycles(parsed.verification_cycles):
            return
        criteria = _criteria_from_path(parsed.criteria) if parsed.criteria is not None else []
        if criteria is None:
            return

        agent = agents[parsed.name]

        # Set global overrides
        if hasattr(parsed, "allow") and parsed.allow:
            config.ALLOW_ALL = True
        if hasattr(parsed, "config") and parsed.config:
            config_data = load_config(parsed.config)
            apply_config_overrides(config_data)

        # Run the agent with overrides
        session_id = str(uuid.uuid4())
        print(f"🧭 Session: {session_id}")
        outcome = loop.agent_loop(
            parsed.goal,
            system_prompt_override=agent.system_prompt,
            tool_allowlist_override=agent.tools,
            session_id=session_id,
            criteria=criteria,
            verification_cycles=parsed.verification_cycles,
        )
        _report_run(outcome, session_id, criteria)

    elif command == "skills":
        skills = load_skills()
        if not skills:
            print("No skills found")
            return

        print(f"\n💡 Available Skills ({len(skills)} total):\n")
        for name, skill in skills.items():
            form = "directory" if skill.scripts else "flat"
            print(f"  • {name} ({form})")
            print(f"    {skill.description}")
            if skill.allowed_tools:
                print(f"    Allowed tools: {', '.join(skill.allowed_tools)}\n")
            else:
                print(f"    Allowed tools: all\n")

    elif command == "commands":
        _print_commands()

    elif command == "mcp":
        _print_mcp_servers()
        if parsed.connect:
            manager = MCPClientManager()
            event_loop = asyncio.new_event_loop()
            try:
                event_loop.run_until_complete(manager.connect_all(load_mcp_config()))
                print(json.dumps(manager.diagnostics(), indent=2, ensure_ascii=False))
            finally:
                event_loop.run_until_complete(manager.close_all())
                event_loop.close()

    elif command == "command":
        commands = load_commands()
        selected = commands.get(parsed.name)
        if selected is None:
            print(f"❌ Command not found: {parsed.name}")
            return
        if selected.handler is not None:
            selected.handler(parsed.arguments)
            return
        if not selected.prompt:
            print(f"❌ Command {parsed.name} has no executable handler or prompt")
            return
        if not _valid_cycles(parsed.verification_cycles):
            return
        criteria = _criteria_from_path(parsed.criteria) if parsed.criteria is not None else []
        if criteria is None:
            return
        if parsed.allow:
            config.ALLOW_ALL = True
        if parsed.config:
            apply_config_overrides(load_config(parsed.config))
        session_id = str(uuid.uuid4())
        print(f"🧭 Session: {session_id}")
        if selected.mode == "orchestrate":
            runtime = AgentRuntime(mcp_config=load_mcp_config())
            try:
                parent = runtime.open_session(session_id)
                outcome = run_orchestrated_command(runtime, parent, selected, parsed.arguments,
                                                   criteria=criteria,
                                                   verification_cycles=parsed.verification_cycles)
                _report_run(outcome, session_id, criteria)
            finally:
                runtime.shutdown()
            return
        prompt = _render_command_prompt(selected.prompt, parsed.arguments)
        goal = " ".join(parsed.arguments).strip() or f"Execute the {parsed.name} command workflow"
        prompt += ("\n\nRuntime adapter instructions:\n"
                   "- The user request has already been supplied below; do not ask the user to provide it again.\n"
                   "- Skip any initial readiness or intake message in this template and begin the first substantive workflow step.\n"
                   f"- User request: {goal}\n"
                   "- Use only tools available to this run. Named subagent or Task execution is not implicit; if no "
                   "subagent tool is available, perform the workflow sequentially and state that limitation.")
        outcome = loop.agent_loop(
            goal,
            system_prompt_override=prompt,
            session_id=session_id,
            criteria=criteria,
            verification_cycles=parsed.verification_cycles,
        )
        _report_run(outcome, session_id, criteria)

    elif command == "skill":
        skills = load_skills()
        if parsed.name not in skills:
            print(f"❌ Skill not found: {parsed.name}")
            return

        if not _valid_cycles(parsed.verification_cycles):
            return
        criteria = _criteria_from_path(parsed.criteria) if parsed.criteria is not None else []
        if criteria is None:
            return

        skill = skills[parsed.name]

        # Set global overrides
        if hasattr(parsed, "allow") and parsed.allow:
            config.ALLOW_ALL = True
        if hasattr(parsed, "config") and parsed.config:
            config_data = load_config(parsed.config)
            apply_config_overrides(config_data)

        # Run the skill with overrides
        session_id = str(uuid.uuid4())
        print(f"🧭 Session: {session_id}")
        outcome = loop.agent_loop(
            parsed.goal,
            system_prompt_override=skill.system_prompt,
            tool_allowlist_override=skill.allowed_tools,
            session_id=session_id,
            criteria=criteria,
            verification_cycles=parsed.verification_cycles,
        )
        _report_run(outcome, session_id, criteria)


if __name__ == "__main__":
    main()
