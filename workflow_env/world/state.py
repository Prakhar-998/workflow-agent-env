"""The mutable part of one episode."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .model import Post, World


@dataclass(frozen=True)
class Message:
    channel: str
    text: str


@dataclass(frozen=True)
class WriteEvent:
    """One change made through a tool. Graders use this log as well as the final state, because a change
    that was later undone (say, to a published post) still happened."""
    at_s: int
    service: str
    target: str
    before: Any
    after: Any


@dataclass
class EpisodeState:
    world: World  # frozen: the starting point, also used for correct answers and before/after checks
    posts: dict[int, Post]
    tabs: dict[str, list[list[str]]]
    messages: list[Message] = field(default_factory=list)
    writes: list[WriteEvent] = field(default_factory=list)
    clock_s: int = 0  # simulated seconds; nothing in the environment sleeps

    @classmethod
    def start(cls, world: World) -> EpisodeState:
        return cls(world=world, posts={p.id: p for p in world.posts},
                   tabs={name: [list(row) for row in rows] for name, rows in world.tabs.items()})

    def world_post(self, post_id: int) -> Post:
        """The post as it was at the start."""
        return next(p for p in self.world.posts if p.id == post_id)

    def record(self, service: str, target: str, before: Any, after: Any) -> None:
        self.writes.append(WriteEvent(self.clock_s, service, target, before, after))
