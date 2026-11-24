import asyncio
from types import SimpleNamespace

from src import session
from src.agents_loader import Agent
from src.commands_loader import Command, CommandValidationError, load_markdown_command
from src.orchestration import run_orchestrated_command


def _agent(name):
    return Agent(name=name, model="default-model", temperature=0.0, max_tokens=100,
                 tools=["read_file"], system_prompt=f"persona:{name}")


def test_markdown_orchestration_frontmatter_is_strict(tmp_path):
    path = tmp_path / "sample.md"
    path.write_text("---\nmode: orchestrate\nexecution: concurrent\nmax_parallel: 2\n"
                    "workstreams:\n  - agent: investigator\n    prompt: 'Inspect $ARGUMENTS'\n---\n# Synthesis\n")
    command = load_markdown_command(path)
    assert command.mode == "orchestrate"
    assert command.workstreams[0]["prompt"] == "Inspect $ARGUMENTS"

    path.write_text("---\nmode: orchestrate\nunknown: true\n---\n# Bad\n")
    try:
        load_markdown_command(path)
    except CommandValidationError as exc:
        assert "unknown frontmatter" in str(exc)
    else:
        raise AssertionError("invalid command metadata was accepted")


def test_orchestration_runs_bounded_children_and_persists_linkage(monkeypatch):
    import src.orchestration as orchestration

    monkeypatch.setattr(orchestration, "load_agents", lambda: {
        "one": _agent("one"), "two": _agent("two")})
    active = 0
    peak = 0

    class Child:
        def __init__(self, index):
            self.session_id = f"child-{index}"
            self.closed = False
            self.index = index

        async def run_goal(self, prompt, **kwargs):
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(0.01)
            active -= 1
            return SimpleNamespace(run_id=f"run-{self.index}", status="completed_unverified",
                                   reason="stopped", final_message=f"result-{self.index}")

        def close(self):
            self.closed = True
            return []

    class Runtime:
        def __init__(self):
            self.event_loop = asyncio.new_event_loop()
            self.index = 0

        def open_session(self):
            self.index += 1
            return Child(self.index)

    class Parent:
        def __init__(self):
            self.metadata = None

        async def run_goal(self, goal, **kwargs):
            return SimpleNamespace(run_id="run-synthesis", status="completed_unverified", reason="stopped")

        def update_orchestration(self, metadata):
            self.metadata = metadata

    runtime = Runtime()
    parent = Parent()
    command = Command("sample", "sample", prompt="# Synthesis", mode="orchestrate",
                      execution="concurrent", max_parallel=1,
                      workstreams=[{"agent": "one", "prompt": "$ARGUMENTS"},
                                   {"agent": "two", "prompt": "$ARGUMENTS"}])
    outcome = run_orchestrated_command(runtime, parent, command, ["request"])
    runtime.event_loop.close()

    assert outcome.run_id == "run-synthesis"
    assert peak == 1
    assert parent.metadata["synthesis_run_id"] == "run-synthesis"
    assert [item["run_id"] for item in parent.metadata["workstreams"]] == ["run-1", "run-2"]


def test_session_orchestration_metadata_is_optional_and_validated():
    metadata = {
        "command": "sample", "execution": "concurrent", "max_parallel": 2,
        "workstreams": [{"name": "one", "agent": "investigator", "session_id": "sid",
                         "run_id": "run_id", "status": "completed_unverified", "output_truncated": False}],
        "synthesis_run_id": "run-synthesis",
    }
    candidate = session.build_candidate("sid", "goal", [{"role": "system", "content": "sys"}],
                                        orchestration=metadata)
    assert candidate["format"] == session.SESSION_FORMAT
    session.validate_session_data(candidate)
