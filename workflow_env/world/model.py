"""Immutable data for one generated world.

Everything here is frozen. Agents only ever change an EpisodeState built from it, so episodes can't leak
into each other and an agent can't move the correct answers by editing data."""
from __future__ import annotations

import datetime as dt
import hashlib
from collections.abc import Mapping
from dataclasses import dataclass
from typing import NamedTuple

BASE_URL = "https://www.acmehub.example/blog/"

Rows = tuple[tuple[str, ...], ...]  # a sheet tab; row 0 is the header


class Fact(NamedTuple):
    """One day of search traffic for one query on one page. `query` is None for withheld (rare) queries."""
    day: dt.date
    page: str
    query: str | None
    clicks: int
    impressions: int
    position: float


@dataclass(frozen=True)
class Post:
    id: int
    url: str
    status: str  # "published" or "draft"
    title: str
    content: str
    author: str | None = None
    meta_description: str | None = None


@dataclass(frozen=True)
class World:
    today: dt.date
    data_through: dt.date  # search data arrives late; this is the last complete day
    facts: tuple[Fact, ...]
    posts: tuple[Post, ...]
    tabs: Mapping[str, Rows]
    channels: tuple[str, ...]

    def fingerprint(self) -> str:
        """Hash of all the data, to prove that two runs used the same world."""
        h = hashlib.sha256()
        for part in (self.today, self.data_through, self.channels, sorted(self.tabs.items())):
            h.update(repr(part).encode())
        for item in (*self.facts, *self.posts):
            h.update(repr(item).encode())
        return h.hexdigest()[:16]
