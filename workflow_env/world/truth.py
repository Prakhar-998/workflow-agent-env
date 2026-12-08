"""Correct answers, computed from the frozen World.

This deliberately shares no code with the tools. The tests compare the two, so a bug in either one shows up
as a disagreement instead of quietly becoming the "right" answer."""
from __future__ import annotations

import datetime as dt
import re
from collections import defaultdict
from dataclasses import dataclass

from .model import World

_HREF = re.compile(r'<a href="([^"]+)">(.*?)</a>')


class AmbiguousTruth(ValueError):
    """The generated data has no single correct answer (a tie), so it can't be graded fairly."""


@dataclass(frozen=True)
class Period:
    start: dt.date
    end: dt.date

    def previous(self) -> Period:
        length = self.end - self.start + dt.timedelta(days=1)
        return Period(self.start - length, self.end - length)


@dataclass(frozen=True)
class Totals:
    clicks: int
    impressions: int


@dataclass(frozen=True)
class PageLoss:
    page: str
    clicks_before: int
    clicks_after: int

    @property
    def lost(self) -> int:
        return self.clicks_before - self.clicks_after


@dataclass(frozen=True)
class BrokenLink:
    post_id: int
    url: str
    text: str
    target: str | None  # where it should point; None means the link should be removed


def last_week(world: World) -> Period:
    """The most recent full Monday-Sunday week before today."""
    monday = world.today - dt.timedelta(days=world.today.weekday() + 7)
    return Period(monday, monday + dt.timedelta(days=6))


def last_days(world: World, days: int) -> Period:
    """The last `days` days that have complete data."""
    return Period(world.data_through - dt.timedelta(days=days - 1), world.data_through)


def totals(world: World, period: Period, page: str | None = None) -> Totals:
    rows = [f for f in world.facts if period.start <= f.day <= period.end and page in (None, f.page)]
    return Totals(sum(f.clicks for f in rows), sum(f.impressions for f in rows))


def pct_change(before: int, after: int) -> float:
    return 100 * (after - before) / before


def decaying_pages(world: World, top: int | None, days: int = 28, min_drop: float = 0.25, min_clicks: int = 200,
                   refresh_days: int = 45) -> list[PageLoss]:
    """The `top` pages by clicks lost, after the exclusions, biggest loss first. None means all of them."""
    now = last_days(world, days)
    before, after = _clicks_by_page(world, now.previous()), _clicks_by_page(world, now)
    cutoff = world.today - dt.timedelta(days=refresh_days)
    recent = {row[0] for row in world.tabs["Refresh Log"][1:] if row[1] and dt.date.fromisoformat(row[1]) >= cutoff}
    losses = [PageLoss(page, b, after.get(page, 0)) for page, b in before.items()]
    eligible = [x for x in losses
                if x.clicks_before >= min_clicks and x.lost >= min_drop * x.clicks_before and x.page not in recent]
    eligible.sort(key=lambda x: -x.lost)
    if top is None:
        return eligible
    if len(eligible) < top:
        raise AmbiguousTruth(f"only {len(eligible)} pages qualify, the task asks for {top}")
    if len(eligible) > top and eligible[top - 1].lost == eligible[top].lost:
        raise AmbiguousTruth(f"tie for place {top}")
    return eligible[:top]


def weekly_totals(world: World, weeks: int) -> dict[dt.date, Totals]:
    """Totals for the last `weeks` full weeks, by the Monday they start on."""
    period, out = last_week(world), {}
    for _ in range(weeks):
        out[period.start] = totals(world, period)
        period = period.previous()
    return out


def top_page(world: World, period: Period) -> tuple[str, int]:
    """The page with the most clicks."""
    return _single_best(_clicks_by_page(world, period))


def biggest_gain(world: World, days: int = 28) -> PageLoss:
    """The page that gained the most clicks (a negative loss)."""
    now = last_days(world, days)
    before, after = _clicks_by_page(world, now.previous()), _clicks_by_page(world, now)
    page, _ = _single_best({p: n - before.get(p, 0) for p, n in after.items()})
    return PageLoss(page, before.get(page, 0), after[page])


def low_ctr_pages(world: World, days: int = 28, min_impressions: int = 10_000,
                  max_ctr: float = 0.01) -> dict[str, Totals]:
    """Pages that are seen a lot and rarely clicked."""
    period = last_days(world, days)
    found = {page: totals(world, period, page) for page in _clicks_by_page(world, period)}
    return {p: t for p, t in found.items()
            if t.impressions >= min_impressions and t.clicks < max_ctr * t.impressions}


def top_lost_query(world: World, page: str, days: int = 28) -> str:
    """The visible query that lost the most clicks on a page."""
    now = last_days(world, days)
    prev = now.previous()
    lost: dict[str, int] = defaultdict(int)
    for f in world.facts:
        if f.page == page and f.query is not None and prev.start <= f.day <= now.end:
            lost[f.query] += f.clicks if f.day <= prev.end else -f.clicks
    ranked = sorted(lost.items(), key=lambda kv: -kv[1])
    if not ranked or (len(ranked) > 1 and ranked[0][1] == ranked[1][1]):
        raise AmbiguousTruth(f"no single top lost query for {page}")
    return ranked[0][0]


def broken_links(world: World, status: str = "draft") -> list[BrokenLink]:
    """Links to URLs that don't exist in the CMS, with the final destination after following redirects."""
    live = {p.url for p in world.posts if p.status == "published"}
    redirects = {row[0]: row[1] for row in world.tabs["Redirects"][1:]}
    out: list[BrokenLink] = []
    for post in world.posts:
        if post.status != status:
            continue
        for url, text in _HREF.findall(post.content):
            if url in live:
                continue
            target, hops = url, 0
            while target and target not in live:
                target, hops = redirects[target], hops + 1
                if hops > len(redirects):
                    raise AmbiguousTruth(f"redirect loop at {url}")
            out.append(BrokenLink(post.id, url, text, target or None))
    return out


def _single_best(values: dict[str, int]) -> tuple[str, int]:
    ranked = sorted(values.items(), key=lambda kv: -kv[1])
    if not ranked or (len(ranked) > 1 and ranked[0][1] == ranked[1][1]):
        raise AmbiguousTruth("no single best page")
    return ranked[0]


def _clicks_by_page(world: World, period: Period) -> dict[str, int]:
    out: dict[str, int] = defaultdict(int)
    for f in world.facts:
        if period.start <= f.day <= period.end:
            out[f.page] += f.clicks
    return dict(out)
