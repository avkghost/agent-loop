import os
import subprocess
import sys

import pytest

from src import cli, config
from src.config_loader import apply_config_overrides


def test_max_iterations_cli_option_is_parsed_for_run_like_commands():
    for command, args in (
        ("run", ["goal"]),
        ("repl", []),
        ("resume", ["session-id"]),
        ("agent", ["coder", "goal"]),
        ("skill", ["runtime-verification", "goal"]),
        ("command", ["research_codebase", "goal"]),
    ):
        parsed = cli.parse_args([command, *args, "--max-iterations", "7"])
        assert parsed.max_iterations == 7


@pytest.mark.parametrize("value", ["0", "-1", "not-a-number"])
def test_max_iterations_cli_rejects_invalid_values(value):
    with pytest.raises(SystemExit):
        cli.parse_args(["run", "goal", "--max-iterations", value])


def test_yaml_max_iterations_override_remains_supported(monkeypatch):
    monkeypatch.setattr(config, "MAX_ITERATIONS", 100)
    apply_config_overrides({"MAX_ITERATIONS": "7"})
    assert config.MAX_ITERATIONS == 7
    with pytest.raises(ValueError, match="MAX_ITERATIONS"):
        apply_config_overrides({"MAX_ITERATIONS": "0"})


def test_max_iterations_environment_override_is_loaded_in_a_fresh_process():
    env = dict(os.environ, MAX_ITERATIONS="9")
    result = subprocess.run(
        [sys.executable, "-c", "from src import config; print(config.MAX_ITERATIONS)"],
        cwd=str(__import__("pathlib").Path(__file__).resolve().parents[1]),
        env=env, capture_output=True, text=True, check=True,
    )
    assert result.stdout.strip() == "9"


def test_top_level_help_is_not_rewritten_as_a_run_goal():
    result = subprocess.run(
        [sys.executable, "-m", "src.cli", "--help"],
        cwd=str(__import__("pathlib").Path(__file__).resolve().parents[1]),
        capture_output=True, text=True, check=True,
    )
    assert "usage: agent-loop [-h]" in result.stdout
    assert "{run,repl,resume" in result.stdout
    assert "goal" not in result.stdout.split("positional arguments:", 1)[0]
