"""An agent that lets a model choose the tool calls."""
from __future__ import annotations

from collections.abc import Sequence

from ..types import Action, Observation
from .base import JSON, Usage
from .providers.base import ModelReply, Provider, ToolCall, ToolOutput, ToolOutputs, Turn, UserText

SYSTEM = """You work on a company blog's content team and complete tasks with the tools you are given.
Nobody can answer questions, so decide for yourself when something is unclear.
Each tool call uses one step, and steps are limited. When the task is done, call submit."""
NUDGE = "You didn't call a tool. Continue the task with a tool call, or call submit if it's done."
MAX_NUDGES = 2
STOPPED = "(the model stopped calling tools)"  # the summary of a submit that the model didn't ask for


class LLMAgent:
    def __init__(self, provider: Provider):
        self.name = provider.model
        self._provider = provider

    @property
    def usage(self) -> Usage:
        return self._usage

    def start(self, task_id: str, observation: Observation, tools: Sequence[JSON]) -> None:
        # task_id is ignored on purpose: the model only gets what's in the observation.
        self._tools = tools
        self._turns: list[Turn] = [UserText(f"{observation.prompt}\n\nYou have {observation.steps_left} steps.")]
        self._waiting: list[ToolCall] = []  # calls from the last reply that haven't run yet
        self._outputs: list[ToolOutput] = []
        self._running: ToolCall | None = None
        self._note = ""
        self._usage = Usage()

    def act(self, observation: Observation) -> Action:
        if self._running is not None:
            result = {**(observation.result or {}), "steps_left": observation.steps_left}
            self._outputs.append(ToolOutput(self._running, result))
            self._running = None
        if not self._waiting:
            if self._outputs:
                self._turns.append(ToolOutputs(tuple(self._outputs)))
                self._outputs = []
            reply = self._ask()
            if not reply.calls:
                return Action("submit", {"summary": STOPPED}, note=self._note)
            self._waiting = list(reply.calls)
        # A reply can contain several calls. The environment runs one per step, in order.
        self._running = self._waiting.pop(0)
        note, self._note = self._note, ""
        return Action(self._running.name, self._running.arguments, note=note)

    def _ask(self) -> ModelReply:
        """Get a reply with tool calls, reminding the model if it only writes text."""
        said = []
        for attempt in range(MAX_NUDGES + 1):
            reply = self._provider.generate(SYSTEM, self._turns, self._tools)
            self._usage += reply.usage
            self._turns.append(reply)
            said.append(reply.text or (f"[{reply.stop_reason}]" if not reply.calls else ""))
            if reply.calls:
                break
            if attempt < MAX_NUDGES:
                self._turns.append(UserText(NUDGE))
        self._note = "\n".join(s for s in said if s)
        return reply
