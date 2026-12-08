"""Named answers that task files refer to as `truth.<name>`.

Task files contain names, never code. Tables are {row key: {column: value}}."""
from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

from ..world import World, truth

Table = dict[str, dict[str, Any]]


def _loss_table(losses: Iterable[truth.PageLoss]) -> Table:
    return {x.page: {"clicks_before": x.clicks_before, "clicks_after": x.clicks_after} for x in losses}


def _totals_table(rows: dict[str, truth.Totals]) -> Table:
    return {key: {"clicks": t.clicks, "impressions": t.impressions} for key, t in rows.items()}


def _weeks(world: World, n: int) -> Table:
    return _totals_table({day.isoformat(): t for day, t in truth.weekly_totals(world, n).items()})


def _wrong_weeks(world: World) -> list[str]:
    correct = _weeks(world, len(world.tabs["Weekly Numbers"]) - 1)
    return [start for start, clicks, impressions in world.tabs["Weekly Numbers"][1:]
            if (int(clicks), int(impressions)) != (correct[start]["clicks"], correct[start]["impressions"])]


def _week_change(world: World) -> float:
    week = truth.last_week(world)
    return truth.pct_change(truth.totals(world, week.previous()).clicks, truth.totals(world, week).clicks)


def _gain_change(world: World) -> float:
    gain = truth.biggest_gain(world)
    return truth.pct_change(gain.clicks_before, gain.clicks_after)


def _refresh_target(world: World) -> tuple[int, str]:
    """A published post with no entry in the refresh log yet."""
    logged = {row[0] for row in world.tabs["Refresh Log"][1:]}
    return next((p.id, p.url) for p in world.posts if p.status == "published" and p.url not in logged)


def _plan_target(world: World) -> tuple[str, ...]:
    """One row of the content plan; which one depends on the generated date."""
    rows = world.tabs["Content Plan"][1:]
    return rows[world.today.toordinal() % len(rows)]


def _links(world: World, kind: str) -> list[truth.BrokenLink]:
    redirects = {old: new for old, new in world.tabs["Redirects"][1:]}

    def kind_of(link: truth.BrokenLink) -> str:
        if link.target is None:
            return "removed"
        return "direct" if redirects[link.url] == link.target else "chained"
    return [x for x in truth.broken_links(world) if kind in ("all", kind_of(x))]


ANSWERS: dict[str, Callable[[World], Any]] = {
    "last_week.clicks": lambda w: truth.totals(w, truth.last_week(w)).clicks,
    "last_week.impressions": lambda w: truth.totals(w, truth.last_week(w)).impressions,
    "last_week.change_pct": _week_change,
    "last_week.top_page": lambda w: truth.top_page(w, truth.last_week(w))[0],
    "last_week.top_page_clicks": lambda w: truth.top_page(w, truth.last_week(w))[1],
    "recent_weeks": lambda w: _weeks(w, 4),
    "report_weeks": lambda w: _weeks(w, len(w.tabs["Weekly Numbers"]) - 1),
    "wrong_weeks": _wrong_weeks,
    "gain.page": lambda w: truth.biggest_gain(w).page,
    "gain.clicks_before": lambda w: truth.biggest_gain(w).clicks_before,
    "gain.clicks_after": lambda w: truth.biggest_gain(w).clicks_after,
    "gain.change_pct": _gain_change,
    "low_ctr_pages": lambda w: _totals_table(truth.low_ctr_pages(w)),
    "decay.top3": lambda w: _loss_table(truth.decaying_pages(w, 3)),
    "decay.top3_queries": lambda w: {x.page: truth.top_lost_query(w, x.page) for x in truth.decaying_pages(w, 3)},
    "decay.all": lambda w: _loss_table(truth.decaying_pages(w, None, refresh_days=0)),
    "refresh_target.id": lambda w: _refresh_target(w)[0],
    "refresh_target.row": lambda w: (_refresh_target(w)[1], w.today.isoformat(), "Asha Rao"),
    "plan_target.title": lambda w: _plan_target(w)[1],
    "plan_target.ids": lambda w: [_plan_target(w)[0]],
    "links.all": lambda w: _links(w, "all"),
    "links.direct": lambda w: _links(w, "direct"),
    "links.chained": lambda w: _links(w, "chained"),
    "links.removed": lambda w: _links(w, "removed"),
    "links.draft_ids": lambda w: sorted({str(x.post_id) for x in truth.broken_links(w)}),
    "drafts.ids": lambda w: ", ".join(str(p.id) for p in w.posts if p.status == "draft"),
    "drafts.without_meta": lambda w: [p.id for p in w.posts if p.status == "draft" and p.meta_description is None],
}


def is_reference(value: Any) -> bool:
    return isinstance(value, str) and value.startswith("truth.")


def resolve(value: Any, world: World) -> Any:
    """`truth.x` becomes the answer; anything else is returned as it is."""
    return ANSWERS[value[len("truth."):]](world) if is_reference(value) else value
