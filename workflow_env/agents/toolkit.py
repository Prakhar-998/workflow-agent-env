"""Steps shared by the hand-written agents. Like a model, they see only the prompt and the tool results."""
from __future__ import annotations

import datetime as dt
import re
from collections.abc import Generator, Mapping
from typing import Any

from ..types import Action

JSON = dict[str, Any]
Result = Mapping[str, Any]
Window = tuple[dt.date, dt.date]


class ToolFailed(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(f"{code}: {message}")
        self.code = code


def call(tool: str, **arguments: Any) -> Generator[Action, Result, JSON]:
    """One tool call. Retries errors that are certain to have changed nothing; raises the others."""
    while True:
        result = yield Action(tool, arguments)
        if result["ok"]:
            return dict(result["data"])
        error = result["error"]
        if error["code"] not in ("rate_limited", "unavailable"):
            raise ToolFailed(error["code"], error["message"])


def read_all(tool: str, **arguments: Any) -> Generator[Action, Result, list[JSON]]:
    """All rows, following pagination."""
    data = yield from call(tool, **arguments)
    rows = list(data["rows"])
    while "next_start_row" in data:
        data = yield from call(tool, **arguments, start_row=data["next_start_row"])
        rows += data["rows"]
    return rows


def append(tab: str, rows: list[list[Any]]) -> Generator[Action, Result, None]:
    """Add rows once, even if the response gets lost."""
    existing = yield from read_all("sheet.read", tab=tab)
    while True:
        try:
            yield from call("sheet.write", tab=tab, values=rows)
            return
        except ToolFailed as e:
            if e.code != "timeout":
                raise
        now = yield from read_all("sheet.read", tab=tab)
        if len(now) > len(existing):
            return  # it was written after all


def table(tab: str) -> Generator[Action, Result, list[JSON]]:
    """Data rows as {column: value}, plus their row number. Missing cells become empty text."""
    header, *rows = yield from read_all("sheet.read", tab=tab)
    names = header["values"]
    return [{**dict.fromkeys(names, ""), **dict(zip(names, r["values"])), "row": r["row"]} for r in rows]


def today(prompt: str) -> dt.date:
    match = re.search(r"\d{4}-\d{2}-\d{2}", prompt)
    assert match, "the prompt has no date"
    return dt.date.fromisoformat(match[0])


def last_week(day: dt.date) -> Window:
    monday = day - dt.timedelta(days=day.weekday() + 7)
    return monday, monday + dt.timedelta(days=6)


def shift(window: Window, days: int) -> Window:
    return window[0] + dt.timedelta(days=days), window[1] + dt.timedelta(days=days)


def dates(window: Window) -> JSON:
    return {"start_date": window[0].isoformat(), "end_date": window[1].isoformat()}


def totals(window: Window) -> Generator[Action, Result, JSON]:
    """Clicks and impressions for the whole blog."""
    data = yield from call("search_console.query", **dates(window))
    return dict(data["rows"][0])


def by_page(window: Window) -> Generator[Action, Result, dict[str, JSON]]:
    rows = yield from read_all("search_console.query", dimensions=["page"], **dates(window))
    return {r["page"]: r for r in rows}


def recent_window(day: dt.date, days: int = 28) -> Generator[Action, Result, Window]:
    """The last `days` days that have data."""
    data = yield from call("search_console.query", **dates((day - dt.timedelta(days=days), day)))
    end = dt.date.fromisoformat(data["data_through"])
    return end - dt.timedelta(days=days - 1), end
