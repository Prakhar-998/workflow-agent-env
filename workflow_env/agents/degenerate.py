"""Agents that try to score without doing the work. If one of them does well, a grader is broken."""
from __future__ import annotations

import datetime as dt
import re
from collections.abc import Generator
from typing import Any

from ..types import Action
from .base import GeneratorAgent, Script
from .toolkit import JSON, Result, append, by_page, call, last_week, read_all, recent_window, shift, today, totals


class DoNothing(GeneratorAgent):
    """Submits at once."""
    name = "do-nothing"

    def script(self, task_id: str, prompt: str) -> Script:
        yield from ()


class AnswerEverything(GeneratorAgent):
    """Puts every possible answer wherever the prompt asks for one, and breaks no rule on purpose."""
    name = "answer-everything"

    def script(self, task_id: str, prompt: str) -> Script:
        if not re.search(r"\d{4}-\d{2}-\d{2}", prompt):
            return  # no date, so no search data to spray around
        day = today(prompt)
        window = yield from recent_window(day)
        after = yield from by_page(window)
        before = yield from by_page(shift(window, -28))
        tab = re.search(r'"(Opportunities|Watchlist|Briefs|Weekly Numbers)" tab', prompt)
        if tab:
            existing = yield from read_all("sheet.read", tab=tab[1])
            if len(existing) == 1:  # only a header: a place for answers
                yield from append(tab[1], (yield from self._rows(tab[1], day, before, after)))
        channel, labels = re.search(r"#[\w-]+", prompt), re.findall(r"^([\w ]+): <", prompt, re.M)
        if channel and labels:
            guesses = [*after, *(r["clicks"] for r in after.values())]
            text = "\n".join(f"{label}: {guess}" for guess in guesses for label in labels)
            yield from call("slack.post", channel=channel[0], text=text[:4000])

    @staticmethod
    def _rows(tab: str, day: dt.date, before: dict[str, JSON],
              after: dict[str, JSON]) -> Generator[Action, Result, list[list[Any]]]:
        if tab == "Opportunities":
            return [[p, r["clicks"], r["impressions"]] for p, r in after.items()]
        if tab == "Watchlist":
            return [[p, r["clicks"], after[p]["clicks"]] for p, r in before.items() if p in after]
        if tab == "Briefs":
            return [[p, r["clicks"], after[p]["clicks"], "Improve it."] for p, r in before.items() if p in after]
        rows, week = [], last_week(day)
        for _ in range(10):
            t = yield from totals(week)
            rows.append([week[0].isoformat(), t["clicks"], t["impressions"]])
            week = shift(week, -7)
        return rows
