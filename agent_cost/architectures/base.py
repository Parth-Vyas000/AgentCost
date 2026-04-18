"""
Common architecture interface.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from tools.registry import ToolRegistry


@dataclass
class RunResult:
    answer: str
    metadata: dict[str, Any]


class BaseArchitecture:
    """Abstract interface all architectures must implement."""

    name: str = "base"

    def run(self, task_prompt: str, tools: ToolRegistry, model_cfg: dict[str, Any]) -> RunResult:  # type: ignore[override]
        raise NotImplementedError

