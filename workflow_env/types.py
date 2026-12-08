"""What passes between an agent and the environment."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, NamedTuple


@dataclass(frozen=True)
class Action:
    """One tool call. Anything is accepted here; mistakes come back to the agent as tool errors."""
    tool: str
    arguments: Any = field(default_factory=dict)
    note: str = ""  # what the agent said along with the call; kept for analysis, ignored by the environment


@dataclass(frozen=True)
class Observation:
    """Everything the agent is allowed to see."""
    steps_left: int
    prompt: str | None = None                 # only after reset
    result: Mapping[str, Any] | None = None   # only after a step


class StepResult(NamedTuple):
    observation: Observation
    reward: float  # 0 until the episode ends
    done: bool
    info: Mapping[str, Any]  # for the harness, never shown to the agent
