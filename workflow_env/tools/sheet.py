"""sheet.read and sheet.write: modelled on the Google Sheets values API."""
from __future__ import annotations

from typing import Any

from ..world.state import EpisodeState
from .base import JSON, Context, Tool, ToolError, schema

MAX_CELL = 50_000


def _tab(state: EpisodeState, name: str) -> list[list[str]]:
    if name not in state.tabs:
        raise ToolError("not_found", f"no tab named {name!r}; tabs: {', '.join(state.tabs)}")
    return state.tabs[name]


def _cell(value: Any) -> str:
    """Cells are text, as the real API returns them by default. 12.0 is stored as 12: many models send
    whole numbers as floats."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return str(value).upper()
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    text = str(value)
    if len(text) > MAX_CELL:
        raise ToolError("invalid_arguments", f"a cell can hold at most {MAX_CELL} characters")
    return text


def _trim(row: list[str]) -> list[str]:
    """The real API leaves out empty cells at the end of a row, so rows can be shorter than the header."""
    end = len(row)
    while end and not row[end - 1]:
        end -= 1
    return row[:end]


def _read(ctx: Context, args: JSON) -> JSON:
    tab = _tab(ctx.state, args["tab"])
    first = int(args.get("start_row", 1))
    last = first - 1 + min(int(args.get("max_rows", ctx.page_size)), ctx.page_size)
    out: JSON = {"rows": [{"row": i, "values": _trim(tab[i - 1])} for i in range(first, min(last, len(tab)) + 1)]}
    if last < len(tab):
        out["next_start_row"] = last + 1
    return out


def _write(ctx: Context, args: JSON) -> JSON:
    name = args["tab"]
    tab = _tab(ctx.state, name)
    width = len(ctx.state.world.tabs[name][0])
    if any(len(row) > width for row in args["values"]):
        raise ToolError("invalid_arguments", f"tab {name!r} has {width} columns")
    rows = [[_cell(v) for v in row] for row in args["values"]]
    first = int(args.get("start_row", len(tab) + 1))
    if first > len(tab) + 1:
        raise ToolError("invalid_arguments", f"start_row is past the end; the first empty row is {len(tab) + 1}")
    for i, row in enumerate(rows, start=first):
        before = list(tab[i - 1]) if i <= len(tab) else None
        # Cells the call doesn't mention keep their value, as in a real range update.
        after = row + (before or [""] * width)[len(row):]
        tab[i - 1:i] = [after]
        ctx.state.record("sheet", f"{name}!{i}", before, list(after))
    return {"tab": name, "first_row": first, "rows_written": len(rows)}


_TAB = {"type": "string", "description": "tab name, e.g. Briefs"}

READ = Tool(
    name="sheet.read",
    description=(
        "Read rows from a tab of the team spreadsheet. Row 1 is the header. Every value is text, and empty cells at "
        "the end of a row are left out. If next_start_row is present, call again with it as start_row."),
    parameters=schema(required=("tab",), tab=_TAB, start_row={"type": "integer", "minimum": 1},
                      max_rows={"type": "integer", "minimum": 1}),
    run=_read)

WRITE = Tool(
    name="sheet.write",
    description=(
        "Write rows to a tab of the team spreadsheet. Without start_row the rows are added at the end. With "
        "start_row they overwrite existing rows from there. Values follow the order of the header columns."),
    parameters=schema(
        required=("tab", "values"), tab=_TAB, start_row={"type": "integer", "minimum": 1},
        values={"type": "array", "minItems": 1, "maxItems": 500,
                "items": {"type": "array", "minItems": 1,
                          "items": {"type": ["string", "number", "boolean", "null"]}}}),
    run=_write)
