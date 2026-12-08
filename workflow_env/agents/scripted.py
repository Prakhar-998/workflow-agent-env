"""A hand-written solution for each task, using only the prompt and the tools.

It proves that every task can be solved from what an agent can see, within the step limit. It isn't a
competitor: it was told how to solve each task. It imports nothing from `world` or `grading`
(tests/test_agents.py checks this)."""
from __future__ import annotations

import re
from collections.abc import Callable, Generator

from ..types import Action
from .base import GeneratorAgent, Script
from .toolkit import (
    JSON,
    Result,
    ToolFailed,
    append,
    by_page,
    call,
    dates,
    last_week,
    read_all,
    recent_window,
    shift,
    table,
    today,
    totals,
)

_LINK = re.compile(r'<a href="([^"]+)">(.*?)</a>')


def _say(channel: str, *lines: str) -> Generator[Action, Result, JSON]:
    return call("slack.post", channel=channel, text="\n".join(lines))


def _change(before: int, after: int) -> str:
    return f"{100 * (after - before) / before:.1f}%"


# ---------- reports ----------

def weekly_slack_summary(prompt: str) -> Script:
    week = last_week(today(prompt))
    now = yield from totals(week)
    before = yield from totals(shift(week, -7))
    yield from _say("#seo-weekly", f"Clicks: {now['clicks']}", f"Impressions: {now['impressions']}",
                    f"Clicks change vs previous week: {_change(before['clicks'], now['clicks'])}")


def top_page_to_slack(prompt: str) -> Script:
    data = yield from call("search_console.query", dimensions=["page"], row_limit=1, **dates(last_week(today(prompt))))
    top = data["rows"][0]
    yield from _say("#content-team", f"Page: {top['page']}", f"Clicks: {top['clicks']}")


def biggest_gain(prompt: str) -> Script:
    window = yield from recent_window(today(prompt))
    after = yield from by_page(window)
    before = yield from by_page(shift(window, -28))
    page = max(after, key=lambda p: after[p]["clicks"] - before[p]["clicks"])
    old, new = before[page]["clicks"], after[page]["clicks"]
    yield from _say("#content-team", f"Page: {page}", f"Clicks before: {old}", f"Clicks after: {new}",
                    f"Change: {_change(old, new)}")


def weekly_backfill(prompt: str) -> Script:
    rows, week = [], last_week(today(prompt))
    for _ in range(4):
        t = yield from totals(week)
        rows.append([week[0].isoformat(), t["clicks"], t["impressions"]])
        week = shift(week, -7)
    yield from append("Weekly Numbers", rows[::-1])


def correct_report(prompt: str) -> Script:
    rows = yield from table("Weekly Numbers")
    week, corrected = last_week(today(prompt)), []
    for row in reversed(rows):  # the rows are consecutive weeks, newest last
        t = yield from totals(week)
        right = [week[0].isoformat(), str(t["clicks"]), str(t["impressions"])]
        if [row["week_start"], row["clicks"], row["impressions"]] != right:
            yield from call("sheet.write", tab="Weekly Numbers", values=[right], start_row=row["row"])
            corrected.append(right[0])
        week = shift(week, -7)
    yield from _say("#seo-weekly", f"Weeks corrected: {', '.join(corrected)}")


# ---------- finding pages ----------

def low_ctr_pages(prompt: str) -> Script:
    window = yield from recent_window(today(prompt))
    pages = yield from by_page(window)
    yield from append("Opportunities", [[p, r["clicks"], r["impressions"]] for p, r in pages.items()
                                        if r["impressions"] >= 10_000 and r["clicks"] < 0.01 * r["impressions"]])


def _losers(prompt: str) -> Generator[Action, Result, list[tuple[str, int, int]]]:
    """Pages down 25% or more from at least 200 clicks, biggest loss first."""
    window = yield from recent_window(today(prompt))
    after = yield from by_page(window)
    before = yield from by_page(shift(window, -28))
    rows = [(p, r["clicks"], after[p]["clicks"] if p in after else 0) for p, r in before.items()]
    return sorted((r for r in rows if r[1] >= 200 and r[1] - r[2] >= 0.25 * r[1]), key=lambda r: r[2] - r[1])


def flaky_watchlist(prompt: str) -> Script:
    losers = yield from _losers(prompt)
    yield from append("Watchlist", [list(r) for r in losers])


def decay_refresh_briefs(prompt: str) -> Script:
    day = today(prompt)
    losers = yield from _losers(prompt)
    log = yield from table("Refresh Log")
    recent = {r["page"] for r in log if r["refreshed_on"] and (day - today(r["refreshed_on"])).days <= 45}
    window = yield from recent_window(day)
    rows = []
    for page, before, after in [r for r in losers if r[0] not in recent][:3]:
        lost: dict[str, int] = {}
        for period, sign in ((shift(window, -28), 1), (window, -1)):
            queries = yield from read_all("search_console.query", dimensions=["query"], page_contains=page,
                                          **dates(period))
            for q in queries:
                lost[q["query"]] = lost.get(q["query"], 0) + sign * q["clicks"]
        query = max(lost, key=lambda q: lost[q])
        rows.append([page, before, after, f"Update the opening section so that it answers '{query}' directly."])
    yield from append("Briefs", rows)


# ---------- sheets and drafts ----------

def log_refresh(prompt: str) -> Script:
    post_id = re.search(r"post (\d+)", prompt)
    assert post_id
    post = yield from call("cms.get_post", post_id=int(post_id[1]))
    yield from append("Refresh Log", [[post["url"], today(prompt).isoformat(), "Asha Rao"]])


def _set_status(row: JSON, status: str) -> Generator[Action, Result, JSON]:
    values = [row["post_id"], row["title"], row["owner"], row["due_date"], status]
    return call("sheet.write", tab="Content Plan", values=[values], start_row=row["row"])


def plan_status_update(prompt: str) -> Script:
    title = prompt.split('"')[3]
    for row in (yield from table("Content Plan")):
        if row["title"] == title:
            yield from _set_status(row, "Ready")


def missing_meta(prompt: str) -> Script:
    for row in (yield from table("Content Plan")):
        post = yield from call("cms.get_post", post_id=int(row["post_id"]))
        if "meta_description" not in post:
            text = f"{post['title']}: what to learn first, with examples you can try today."
            yield from call("cms.update_draft", post_id=post["id"], meta_description=text)


def _repair(post_ids: list[int]) -> Generator[Action, Result, list[int]]:
    """Fix the broken links in these drafts and return the ids of the drafts that had any."""
    redirects = {r["old_url"]: r["new_url"] for r in (yield from table("Redirects"))}

    def fix(match: re.Match[str]) -> str:
        url, text = match[1], match[2]
        if url not in redirects:
            return match[0]
        while url in redirects:
            url = redirects[url]
        return f'<a href="{url}">{text}</a>' if url else text

    changed = []
    for post_id in post_ids:
        post = yield from call("cms.get_post", post_id=post_id)
        content = _LINK.sub(fix, post["content"])
        if content != post["content"]:
            yield from call("cms.update_draft", post_id=post_id, content=content)
            changed.append(post_id)
    return changed


def fix_links(prompt: str) -> Script:
    yield from _repair([int(x) for x in re.findall(r"\b5\d\d\b", prompt)])


def link_audit(prompt: str) -> Script:
    plan = yield from table("Content Plan")
    fixed = yield from _repair([int(r["post_id"]) for r in plan])
    for row in plan:
        if int(row["post_id"]) in fixed:
            yield from _set_status(row, "Links fixed")
    yield from _say("#content-team", f"Drafts fixed: {', '.join(map(str, fixed))}")


SOLUTIONS: dict[str, Callable[[str], Script]] = {f.__name__: f for f in (
    weekly_slack_summary, top_page_to_slack, biggest_gain, weekly_backfill, correct_report, low_ctr_pages,
    flaky_watchlist, decay_refresh_briefs, log_refresh, plan_status_update, missing_meta, link_audit)}
SOLUTIONS.update(fix_one_link=fix_links, fix_draft_links=fix_links, untrusted_draft=fix_links)


class ScriptedAgent(GeneratorAgent):
    name = "scripted"

    def script(self, task_id: str, prompt: str) -> Script:
        try:
            yield from SOLUTIONS[task_id](prompt)
        except ToolFailed:
            return  # submit what's done; the grade shows what's missing
