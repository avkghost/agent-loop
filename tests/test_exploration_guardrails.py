from src import config, exploration


def test_tracker_warns_once_for_repeated_path(monkeypatch):
    monkeypatch.setattr(config, "EXPLORATION_REPEAT_PATH_LIMIT", 2)
    tracker = exploration.ExplorationTracker()

    assert tracker.observe("read_file", {"path": "src/a.py"}, "one") is None
    warning = tracker.observe("read_file", {"path": "src/a.py"}, "two")
    assert warning is not None
    assert tracker.observe("read_file", {"path": "src/a.py"}, "three") is None


def test_tracker_warns_for_bytes_and_resets_consecutive_count(monkeypatch):
    monkeypatch.setattr(config, "EXPLORATION_WARNING_BYTES", 5)
    monkeypatch.setattr(config, "EXPLORATION_WARNING_CALLS", 2)
    tracker = exploration.ExplorationTracker()

    warning = tracker.observe("read_file", {"path": "a"}, "12345")
    assert warning is not None
    assert tracker.observe("run_command", {"command": "rg x"}, "result") is None
    assert tracker.consecutive_calls == 0


def test_tracker_ignores_non_exploration_tools():
    tracker = exploration.ExplorationTracker()

    assert tracker.observe("run_command", {"command": "rg x"}, "result") is None
    assert tracker.calls == 0
