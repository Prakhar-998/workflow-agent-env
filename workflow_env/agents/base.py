"""What the runner needs from an agent."""
from __future__ import annotations

from collections.abc import Generator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from ..types import Action, Observation

JSON = dict[str, Any]


@dataclass(frozen=True)
class Usage:
    """Tokens for one episode. Output includes thinking tokens, because they're billed as output."""
    input_tokens: int = 0
    output_tokens: int = 0
    model_calls: int = 0

    def __add__(self, other: Usage) -> Usage:
        return Usage(self.input_tokens + other.input_tokens, self.output_tokens + other.output_tokens,
                     self.model_calls + other.model_calls)


class Agent(Protocol):
    name: str

    @property
    def usage(self) -> Usage: ...

    def start(self, task_id: str, observation: Observation, tools: Sequence[JSON]) -> None:
        """Begin a new episode and forget the last one."""

    def act(self, observation: Observation) -> Action:
        """Choose the next action. The first call gets the same observation as `start`."""


Script = Generator[Action, Mapping[str, Any], None]


class GeneratorAgent:
    """An agent written as a generator: it yields actions and receives tool results, so a multi-step
    procedure reads from top to bottom like normal code. It submits when the generator ends."""
    name = "generator"
    usage = Usage()

    def script(self, task_id: str, prompt: str) -> Script:
        raise NotImplementedError

    def start(self, task_id: str, observation: Observation, tools: Sequence[JSON]) -> None:
        self._script = self.script(task_id, observation.prompt or "")
        self._started = False

    def act(self, observation: Observation) -> Action:
        try:
            if not self._started:
                self._started = True
                return next(self._script)
            return self._script.send(observation.result or {})
        except StopIteration:
            return Action("submit")
