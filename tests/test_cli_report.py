"""Session report and progress views are read-only and use persisted state only."""

import json
from datetime import datetime, timedelta

from src import cli, session


def _save_sample(session_id="report-session"):
    session.save_session(
        session_id,
        "inspect the project",
        [
            {"role": "system", "content": "system prompt"},
            {"role": "user", "content": "Objective: inspect the project"},
        ],
        objective="Objective: inspect the project",
        diagnostics={"calls": 2, "output_bytes": 12, "consecutive_calls": 1, "warnings": 0,
                     "repeated_paths": []},
    )


def test_report_json_contains_context_and_persisted_counts(tmp_sessions, capsys):
    _save_sample()

    cli._main(["report", "report-session", "--format", "json"])
    report = json.loads(capsys.readouterr().out)

    assert report["session_id"] == "report-session"
    assert report["goal"] == "inspect the project"
    assert report["message_count"] == 2
    assert report["estimated_context_tokens"] > 0
    assert report["configured_context_window"] > report["estimated_context_tokens"]
    assert report["execution_record_count"] == 0
    assert report["evidence_count"] == 0
    assert report["diagnostics"]["calls"] == 2


def test_inspect_shows_saved_time_context_and_run_progress(tmp_sessions, capsys):
    _save_sample()

    cli._main(["inspect", "report-session"])
    output = capsys.readouterr().out

    assert "saved_at:" in output
    assert "messages: 2" in output
    assert "estimated context tokens:" in output
    assert "exploration: 2 calls, 12 output bytes, 0 warnings" in output
    assert "no execution records" in output


def test_report_marks_recent_running_session_active(tmp_sessions, capsys):
    _save_sample()
    data = session.load_session("report-session")
    data["runs"] = [{"schema": "agent-loop.run/1", "run_id": "run_" + "a" * 32,
                      "goal": "inspect the project", "status": "running", "reason": "",
                      "started_at": datetime.now().isoformat(), "finished_at": None,
                      "iteration_count": 1, "final_message": None, "evidence_ids": [],
                      "evidence_dropped": 0}]
    session.save_session("report-session", data["goal"], data["messages"],
                         objective=data["objective"], runs=data["runs"], diagnostics=data["diagnostics"])

    cli._main(["report", "report-session"])
    assert "session state: active" in capsys.readouterr().out


def test_report_marks_old_running_session_stale(tmp_sessions, capsys):
    _save_sample()
    data = session.load_session("report-session")
    data["saved_at"] = (datetime.now() - timedelta(seconds=601)).isoformat()
    data["runs"] = [{"schema": "agent-loop.run/1", "run_id": "run_" + "b" * 32,
                      "goal": "inspect the project", "status": "running", "reason": "",
                      "started_at": (datetime.now() - timedelta(seconds=700)).isoformat(),
                      "finished_at": None, "iteration_count": 1, "final_message": None,
                      "evidence_ids": [], "evidence_dropped": 0}]
    # The persisted save time is intentionally old; use the CLI helper directly to avoid rewriting it.
    assert cli._session_state(data, data["runs"][0]) == "stale-running"
