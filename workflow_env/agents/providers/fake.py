"""A provider that replays prepared replies, for tests."""
from __future__ import annotations

from collections.abc import Sequence

from ..base import JSON
from .base import ModelReply, Turn


class FakeProvider:
    model = "fake"

    def __init__(self, replies: Sequence[ModelReply | Exception]):
        self._replies = list(replies)
        self.requests: list[tuple[str, tuple[Turn, ...], list[JSON]]] = []

    def generate(self, system: str, turns: Sequence[Turn], tools: Sequence[JSON]) -> ModelReply:
        self.requests.append((system, tuple(turns), list(tools)))
        reply = self._replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply
