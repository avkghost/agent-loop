"""Load custom commands from Python modules and Markdown prompt templates."""

import importlib.util
import re
from pathlib import Path
from typing import Dict, Any, Callable, Optional
from dataclasses import dataclass
import yaml


@dataclass
class Command:
    """Represents a custom command."""
    name: str
    description: str
    handler: Optional[Callable] = None
    prompt: Optional[str] = None
    source: Optional[Path] = None
    mode: str = "prompt"
    execution: str = "concurrent"
    max_parallel: int = 2
    child_max_iterations: int = 12
    workstreams: Optional[list] = None


class CommandValidationError(ValueError):
    """A declarative command does not satisfy the command contract."""


def load_commands(commands_dir: str = "commands") -> Dict[str, Command]:
    """Load all commands from Python modules in the commands directory."""
    commands = {}
    commands_path = Path(commands_dir)

    if not commands_path.exists():
        return commands

    for py_file in sorted(commands_path.glob("*.py")):
        if py_file.name.startswith("_"):  # Skip __init__.py and internal files
            continue

        command_name = py_file.stem
        try:
            command = load_command_module(py_file)
            if command:
                commands[command_name] = command
        except Exception as e:
            print(f"⚠️  Warning: Failed to load command '{command_name}': {e}")

    for md_file in sorted(commands_path.glob("*.md")):
        command_name = md_file.stem
        try:
            command = load_markdown_command(md_file)
            if command:
                commands[command.name] = command
        except Exception as e:
            print(f"⚠️  Warning: Failed to load Markdown command '{command_name}': {e}")

    return commands


def load_command_module(filepath: Path) -> Optional[Command]:
    """Load a command from a Python module."""
    try:
        # Dynamically import the module
        spec = importlib.util.spec_from_file_location(filepath.stem, filepath)
        if not spec or not spec.loader:
            return None

        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        # Look for a COMMAND dict/object with name, description, handler
        if hasattr(module, 'COMMAND'):
            cmd_data = module.COMMAND
            if isinstance(cmd_data, dict):
                name = cmd_data.get('name', filepath.stem)
                description = cmd_data.get('description', '')
                handler = cmd_data.get('handler')

                if handler and callable(handler):
                    return Command(
                        name=name,
                        description=description,
                        handler=handler,
                        source=filepath.resolve(),
                    )

        return None
    except Exception as e:
        print(f"⚠️  Error loading command module {filepath}: {e}")
        return None


def load_markdown_command(filepath: Path) -> Optional[Command]:
    """Load a Markdown command as a prompt template.

    Markdown commands remain declarative. Prompt commands execute with normal runtime tools; orchestrated commands
    declare bounded named-agent workstreams in YAML frontmatter and are dispatched by the orchestration layer.
    """
    content = filepath.read_text(encoding="utf-8")
    if not content.strip():
        return None
    frontmatter = {}
    body = content
    match = re.match(r"^---\n(.*?)\n---\n?(.*)$", content, re.DOTALL)
    if match:
        frontmatter = yaml.safe_load(match.group(1)) or {}
        if not isinstance(frontmatter, dict):
            raise CommandValidationError("frontmatter must be a YAML object")
        body = match.group(2)
    allowed = {"name", "description", "mode", "execution", "max_parallel", "child_max_iterations", "workstreams"}
    unknown = set(frontmatter) - allowed
    if unknown:
        raise CommandValidationError(f"unknown frontmatter field(s): {', '.join(sorted(unknown))}")
    mode = frontmatter.get("mode", "prompt")
    execution = frontmatter.get("execution", "concurrent")
    max_parallel = frontmatter.get("max_parallel", 2)
    child_max_iterations = frontmatter.get("child_max_iterations", 12)
    workstreams = frontmatter.get("workstreams")
    if mode not in {"prompt", "orchestrate"}:
        raise CommandValidationError("mode must be 'prompt' or 'orchestrate'")
    if execution not in {"concurrent", "sequential"}:
        raise CommandValidationError("execution must be 'concurrent' or 'sequential'")
    if isinstance(max_parallel, bool) or not isinstance(max_parallel, int) or not 1 <= max_parallel <= 4:
        raise CommandValidationError("max_parallel must be an integer from 1 to 4")
    if (isinstance(child_max_iterations, bool) or not isinstance(child_max_iterations, int)
            or not 1 <= child_max_iterations <= 100):
        raise CommandValidationError("child_max_iterations must be an integer from 1 to 100")
    if mode == "orchestrate":
        if not isinstance(workstreams, list) or not 1 <= len(workstreams) <= 4:
            raise CommandValidationError("orchestrate commands require 1 to 4 workstreams")
        for index, item in enumerate(workstreams):
            if not isinstance(item, dict) or set(item) != {"agent", "prompt"}:
                raise CommandValidationError(f"workstreams[{index}] must contain only agent and prompt")
            if not isinstance(item["agent"], str) or not item["agent"].strip():
                raise CommandValidationError(f"workstreams[{index}].agent must be a non-empty string")
            if not isinstance(item["prompt"], str) or not item["prompt"].strip():
                raise CommandValidationError(f"workstreams[{index}].prompt must be a non-empty string")
    elif workstreams is not None:
        raise CommandValidationError("workstreams are only valid for orchestrate commands")
    headings = [line.strip() for line in body.splitlines() if line.startswith("#")]
    title = headings[0].lstrip("# ").strip() if headings else filepath.stem.replace("_", " ").title()
    return Command(
        name=frontmatter.get("name", filepath.stem),
        description=frontmatter.get("description", title),
        prompt=body,
        source=filepath.resolve(),
        mode=mode,
        execution=execution,
        max_parallel=max_parallel,
        child_max_iterations=child_max_iterations,
        workstreams=workstreams,
    )
