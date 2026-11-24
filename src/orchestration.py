"""Bounded execution of declarative Markdown command workstreams."""

import asyncio
from typing import Any, Dict, List, Tuple

from . import runs, session
from .agents_loader import load_agents
from .commands_loader import Command

MAX_CHILD_OUTPUT = 8000
MAX_WORKSTREAMS = 4


def _render(text: str, arguments: List[str]) -> str:
    rendered = text
    for index, argument in reversed(list(enumerate(arguments))):
        rendered = rendered.replace(f"$ARGUMENTS[{index}]", argument)
    return rendered.replace("$ARGUMENTS", " ".join(arguments))


def _bounded_output(outcome: runs.RunOutcome) -> Tuple[str, bool]:
    message = outcome.final_message or ""
    truncated = len(message) > MAX_CHILD_OUTPUT
    if truncated:
        message = message[:MAX_CHILD_OUTPUT] + f"\n[child output truncated; run_id={outcome.run_id}]"
    return message, truncated


def _metadata(command: Command, children: List[Tuple[dict, Any]]) -> Dict[str, Any]:
    return {
        "command": command.name,
        "execution": command.execution,
        "max_parallel": command.max_parallel,
        "workstreams": [
            {"name": item.get("name", f"workstream-{index + 1}"),
             "agent": item["agent"], "session_id": child.session_id,
             "run_id": "pending", "status": "pending", "output_truncated": False}
            for index, (item, child) in enumerate(children)
        ],
        "synthesis_run_id": "pending",
    }


async def _run_children(runtime, command: Command, arguments: List[str], children: List[Tuple[dict, Any]]) -> list:
    agents = load_agents()

    async def one(index: int, item: dict, child) -> dict:
        agent = agents[item["agent"]]
        prompt = _render(item["prompt"], arguments)
        prompt += "\n\nRuntime restriction: do not invoke commands or orchestrated subagents; complete only this workstream."
        try:
            outcome = await child.run_goal(prompt, system_prompt_override=agent.system_prompt,
                                           tool_allowlist_override=agent.tools,
                                           max_iterations=command.child_max_iterations)
            output, truncated = _bounded_output(outcome)
            return {"index": index, "output": output, "run_id": outcome.run_id,
                    "status": outcome.status, "output_truncated": truncated,
                    "reason": outcome.reason}
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            return {"index": index, "output": "", "run_id": "unknown",
                    "status": "unknown", "output_truncated": False,
                    "reason": f"child execution failed: {type(exc).__name__}"}

    if command.execution == "sequential":
        return [await one(index, item, child) for index, (item, child) in enumerate(children)]
    semaphore = asyncio.Semaphore(min(command.max_parallel, MAX_WORKSTREAMS))

    async def bounded(index, item, child):
        async with semaphore:
            return await one(index, item, child)

    return await asyncio.gather(*(bounded(index, item, child)
                                  for index, (item, child) in enumerate(children)))


def run_orchestrated_command(runtime, parent, command: Command, arguments: List[str],
                             criteria=None, verification_cycles: int = 2):
    """Run an orchestrated command using the caller's runtime and parent session."""
    agents = load_agents()
    for item in command.workstreams or []:
        if item["agent"] not in agents:
            raise ValueError(f"command {command.name} references unknown agent {item['agent']!r}")
    children = [(item, runtime.open_session()) for item in command.workstreams or []]
    metadata = _metadata(command, children)

    async def workflow():
        results = await _run_children(runtime, command, arguments, children)
        for result, item in zip(sorted(results, key=lambda row: row["index"]), metadata["workstreams"]):
            item["run_id"] = result["run_id"]
            item["status"] = result["status"]
            item["output_truncated"] = result["output_truncated"]
        findings = []
        for result, item in zip(sorted(results, key=lambda row: row["index"]), command.workstreams or []):
            findings.append(f"### {item['agent']} ({result['status']}, run {result['run_id']})\n"
                            f"Reason: {result['reason']}\n{result['output'] or '[no final output]'}")
        synthesis = _render(command.prompt or "Synthesize the child findings.", arguments)
        synthesis += ("\n\nRuntime adapter instructions:\n"
                      "- Synthesize the supplied workstream findings; do not ask for the request again.\n"
                      "- Preserve failures and unknown outcomes explicitly.\n"
                      "- Do not launch additional commands or subagents.\n\n"
                      "Workstream findings:\n" + "\n\n".join(findings))
        goal = " ".join(arguments).strip() or f"Execute the {command.name} workflow"
        outcome = await parent.run_goal(goal, criteria=criteria, verification_cycles=verification_cycles,
                                        system_prompt_override=synthesis, orchestration=metadata,
                                        max_iterations=command.child_max_iterations)
        metadata["synthesis_run_id"] = outcome.run_id
        return outcome, metadata

    try:
        outcome, metadata = runtime.event_loop.run_until_complete(workflow())
        parent.update_orchestration(metadata)
        return outcome
    except (KeyboardInterrupt, asyncio.CancelledError):
        # The parent synthesis task is the workflow task itself; cancelling it and giving the loop one turn lets
        # AgentSession.run_goal execute its durable reconciliation finally block. It must not be gathered here.
        parent.cancel_goal()
        active_tasks = []
        for _, child in children:
            child.cancel_goal()
            if child._active_task is not None:
                active_tasks.append(child._active_task)
        if active_tasks:
            runtime.event_loop.run_until_complete(
                asyncio.gather(*active_tasks, return_exceptions=True))
        runtime.event_loop.run_until_complete(asyncio.sleep(0))
        raise
    finally:
        for _, child in children:
            if not child.closed:
                child.close()
