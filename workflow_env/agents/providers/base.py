"""The provider interface, and retries that work for every provider."""
from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, Union

from ..base import JSON, Usage


@dataclass(frozen=True)
class UserText:
    text: str


@dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: Any
    id: str | None = None


@dataclass(frozen=True)
class ToolOutput:
    call: ToolCall
    result: Mapping[str, Any]


@dataclass(frozen=True)
class ToolOutputs:
    """Results for all the calls in one reply, in the same order."""
    outputs: tuple[ToolOutput, ...]


@dataclass(frozen=True)
class ModelReply:
    text: str = ""
    calls: tuple[ToolCall, ...] = ()
    usage: Usage = Usage(model_calls=1)
    stop_reason: str = ""
    raw: Any = None  # the API's own message, sent back unchanged: some models need their hidden fields returned


Turn = Union[UserText, ModelReply, ToolOutputs]  # noqa: UP007


class Provider(Protocol):
    model: str

    def generate(self, system: str, turns: Sequence[Turn], tools: Sequence[JSON]) -> ModelReply:
        """One model call. The whole conversation is passed every time, so providers keep no state."""


class ProviderError(Exception):
    """The API failed. This is never counted as the agent's mistake."""

    def __init__(self, message: str, retryable: bool = False, retry_after_s: float | None = None):
        super().__init__(message)
        self.retryable, self.retry_after_s = retryable, retry_after_s


class QuotaExhausted(ProviderError):
    """Nothing will work until the quota resets or is raised, so there's no point in trying this model again now."""


class RequestTooLarge(ProviderError):
    """The conversation no longer fits the API plan. Playing the episode again would most likely end the same way."""


class WorkClock:
    """A clock that stops while we wait for an API. An agent shouldn't run out of time because of our quota."""

    def __init__(self, now: Callable[[], float] = time.monotonic, sleep: Callable[[float], None] = time.sleep):
        self._now, self._sleep, self._waited = now, sleep, 0.0

    def __call__(self) -> float:
        return self._now() - self._waited

    def wait(self, seconds: float) -> None:
        start = self._now()
        self._sleep(seconds)
        self._waited += self._now() - start


class Retrying:
    """Wraps a provider: spaces out calls, and retries temporary errors with growing waits."""

    def __init__(self, provider: Provider, clock: WorkClock, attempts: int = 6, min_interval_s: float = 0):
        self.model = provider.model
        self._provider, self._clock = provider, clock
        self._attempts, self._interval = attempts, min_interval_s
        self._last: float | None = None

    def generate(self, system: str, turns: Sequence[Turn], tools: Sequence[JSON]) -> ModelReply:
        for attempt in range(1, self._attempts + 1):
            if self._last is not None and (gap := self._last + self._interval - self._clock()) > 0:
                self._clock.wait(gap)
            self._last = self._clock()
            try:
                return self._provider.generate(system, turns, tools)
            except ProviderError as e:
                if not e.retryable or attempt == self._attempts:
                    raise
                self._clock.wait(max(e.retry_after_s or 0, min(60, 2 ** attempt)))
        raise AssertionError("unreachable")
