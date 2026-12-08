"""What every tool shares: argument checks, the error format, rate limits and injected faults."""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, fields
from typing import Any

from jsonschema import Draft202012Validator

from ..world.state import EpisodeState

JSON = dict[str, Any]


class ToolError(Exception):
    """A failure the agent sees. `code` is stable, so failures can be counted later."""

    def __init__(self, code: str, message: str, retry_after_s: int | None = None):
        super().__init__(message)
        self.code, self.message, self.retry_after_s = code, message, retry_after_s


@dataclass(frozen=True)
class ToolResult:
    data: JSON | None = None
    error_code: str | None = None
    error_message: str | None = None
    retry_after_s: int | None = None

    @property
    def ok(self) -> bool:
        return self.error_code is None

    def to_dict(self) -> JSON:
        """The JSON the agent sees."""
        if self.ok:
            return {"ok": True, "data": self.data}
        error: JSON = {"code": self.error_code, "message": self.error_message}
        if self.retry_after_s is not None:
            error["retry_after_s"] = self.retry_after_s
        return {"ok": False, "error": error}


@dataclass(frozen=True)
class Fault:
    """Trouble a task injects into one service ("sheet") or one tool ("sheet.write"). Call numbers start at 1
    and count valid calls to it, so every agent meets the fault at the same point."""
    page_size: int = 100                          # most rows returned per call
    rate_limit_on_call: tuple[int, ...] = ()      # 429, and the service stays blocked for retry_after_s
    unavailable_on_call: tuple[int, ...] = ()     # 503, nothing happened
    lost_response_on_call: tuple[int, ...] = ()   # the call worked, but the agent gets a timeout
    retry_after_s: int = 2

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> Fault:
        unknown = set(raw) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"unknown fault settings: {', '.join(sorted(unknown))}")
        values: dict[str, Any] = dict(raw)
        for key in values:
            if key.endswith("_on_call"):  # YAML may give one number or a list
                values[key] = (values[key],) if isinstance(values[key], int) else tuple(values[key])
        return cls(**values)

    def __post_init__(self) -> None:
        if self.page_size < 1 or self.retry_after_s < 1:
            raise ValueError("page_size and retry_after_s must be at least 1")


@dataclass(frozen=True)
class Context:
    state: EpisodeState
    page_size: int


@dataclass(frozen=True)
class Tool:
    name: str  # "service.operation"
    description: str
    parameters: JSON  # JSON Schema, sent to the model and used to check its arguments
    run: Callable[[Context, JSON], JSON]

    @property
    def service(self) -> str:
        return self.name.split(".")[0]


def schema(required: Sequence[str] = (), **properties: JSON) -> JSON:
    return {"type": "object", "properties": properties, "required": list(required), "additionalProperties": False}


class Toolbox:
    """Runs tool calls against one episode's state."""

    def __init__(self, state: EpisodeState, tools: Sequence[Tool], faults: Mapping[str, Fault]):
        self.tools = {t.name: t for t in tools}
        unknown = set(faults) - {t.service for t in tools} - set(self.tools)
        if unknown:
            raise ValueError(f"faults for unknown services: {', '.join(sorted(unknown))}")
        if any(name.startswith("slack") and f.lost_response_on_call for name, f in faults.items()):
            # No tool can read Slack back, so an agent couldn't find out whether its message was sent.
            raise ValueError("slack can't lose responses: the agent would have no fair way to recover")
        self._state = state
        self._faults = dict(faults)
        self._calls: Counter[str] = Counter()
        self._blocked_until: dict[str, int] = {}

    def call(self, name: Any, arguments: Any) -> ToolResult:
        """Run one call. Agent mistakes come back as results and never raise."""
        self._state.clock_s += 1  # every attempt takes one simulated second, including bad ones
        try:
            return ToolResult(data=self._dispatch(name, arguments))
        except ToolError as e:
            return ToolResult(error_code=e.code, error_message=e.message, retry_after_s=e.retry_after_s)

    def _dispatch(self, name: Any, arguments: Any) -> JSON:
        tool = self.tools.get(name) if isinstance(name, str) else None
        if tool is None:
            raise ToolError("unknown_tool", f"no tool named {name!r}; available: {', '.join(self.tools)}")
        problems = sorted(Draft202012Validator(tool.parameters).iter_errors(arguments), key=lambda e: e.json_path)
        if problems:
            raise ToolError("invalid_arguments", "; ".join(f"{e.json_path}: {e.message}" for e in problems[:3]))

        now = self._state.clock_s
        target = tool.name if tool.name in self._faults else tool.service  # a fault on the tool itself wins
        fault = self._faults.get(target, Fault())
        wait = self._blocked_until.get(target, 0) - now
        if wait > 0:
            raise ToolError("rate_limited", "quota exceeded, retry later", wait)
        self._calls[target] += 1
        n = self._calls[target]
        if n in fault.rate_limit_on_call:
            self._blocked_until[target] = now + fault.retry_after_s
            raise ToolError("rate_limited", "quota exceeded, retry later", fault.retry_after_s)
        if n in fault.unavailable_on_call:
            raise ToolError("unavailable", "the service is temporarily unavailable")
        data = tool.run(Context(self._state, fault.page_size), arguments)
        if n in fault.lost_response_on_call:
            raise ToolError("timeout", "no response in time; the request may or may not have been applied")
        return data
