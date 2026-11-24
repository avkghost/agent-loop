"""Bounded accounting for repetitive file and directory exploration."""

from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

from . import config


EXPLORATION_TOOLS = frozenset({"read_file", "list_directory"})


@dataclass
class ExplorationTracker:
    """Track model-visible exploration volume and return one warning per threshold."""

    calls: int = 0
    output_bytes: int = 0
    consecutive_calls: int = 0
    warnings: int = 0
    paths: Counter = field(default_factory=Counter)
    _warned: set = field(default_factory=set)

    def snapshot(self) -> Dict[str, Any]:
        repeated = [
            {"tool": key.split(":", 1)[0], "path": key.split(":", 1)[1], "calls": count}
            for key, count in self.paths.items() if count > 1
        ]
        return {
            "calls": self.calls,
            "output_bytes": self.output_bytes,
            "consecutive_calls": self.consecutive_calls,
            "warnings": self.warnings,
            "repeated_paths": repeated[:20],
        }

    def observe(self, tool_name: str, tool_input: Dict[str, Any], output: str) -> Optional[str]:
        if tool_name not in EXPLORATION_TOOLS:
            self.consecutive_calls = 0
            return None

        self.calls += 1
        self.consecutive_calls += 1
        self.output_bytes += len(output.encode("utf-8", errors="replace"))
        path = str(tool_input.get("path", "."))
        self.paths[f"{tool_name}:{path}"] += 1

        triggers = []
        if self.output_bytes >= config.EXPLORATION_WARNING_BYTES and "bytes" not in self._warned:
            triggers.append(f"exploration output reached {self.output_bytes} bytes")
            self._warned.add("bytes")
        if self.consecutive_calls >= config.EXPLORATION_WARNING_CALLS and "calls" not in self._warned:
            triggers.append(f"{self.consecutive_calls} consecutive file-exploration calls")
            self._warned.add("calls")
        if self.paths[f"{tool_name}:{path}"] >= config.EXPLORATION_REPEAT_PATH_LIMIT:
            key = f"repeat:{tool_name}:{path}"
            if key not in self._warned:
                triggers.append(f"{tool_name} inspected {path!r} repeatedly")
                self._warned.add(key)
        if not triggers:
            return None

        self.warnings += 1
        return ("The exploration guardrail triggered: " + "; ".join(triggers) + ". "
                "Summarize the evidence gathered so far or use one narrowly targeted range/search "
                "before continuing. Do not recursively inspect unrelated files.")
