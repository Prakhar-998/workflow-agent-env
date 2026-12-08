"""search_console.query: modelled on the Search Analytics API."""
from __future__ import annotations

import datetime as dt

from .base import JSON, Context, Tool, ToolError, schema


def _date(args: JSON, key: str) -> dt.date:
    try:
        return dt.datetime.strptime(args[key], "%Y-%m-%d").date()
    except ValueError:
        raise ToolError("invalid_arguments", f"{key} must be a real date as YYYY-MM-DD") from None


def _query(ctx: Context, args: JSON) -> JSON:
    world = ctx.state.world
    start, end = _date(args, "start_date"), _date(args, "end_date")
    if start > end:
        raise ToolError("invalid_arguments", "start_date is after end_date")
    dims: list[str] = args.get("dimensions", [])
    page_part, query_part = args.get("page_contains", ""), args.get("query_contains", "").lower()
    by_query = "query" in dims or bool(query_part)

    groups: dict[tuple[str, ...], list[float]] = {}
    for f in world.facts:
        if not start <= f.day <= end or page_part not in f.page:
            continue
        if by_query and (f.query is None or query_part not in f.query):
            continue  # withheld queries disappear as soon as queries are involved
        values = {"date": f.day.isoformat(), "page": f.page, "query": f.query or ""}
        g = groups.setdefault(tuple(values[d] for d in dims), [0, 0, 0.0])
        g[0] += f.clicks
        g[1] += f.impressions
        g[2] += f.position * f.impressions

    def order(item: tuple[tuple[str, ...], list[float]]) -> tuple[str, float, tuple[str, ...]]:
        keys, (clicks, _, _) = item
        return (keys[dims.index("date")] if "date" in dims else "", -clicks, keys)

    ranked = sorted(groups.items(), key=order)
    first = int(args.get("start_row", 0))
    last = first + min(int(args.get("row_limit", ctx.page_size)), ctx.page_size)
    out: JSON = {"rows": [
        {**dict(zip(dims, keys)), "clicks": int(clicks), "impressions": int(impressions),
         "ctr": round(clicks / impressions, 4), "position": round(weighted / impressions, 1)}
        for keys, (clicks, impressions, weighted) in ranked[first:last]],
        "data_through": world.data_through.isoformat()}
    if last < len(ranked):
        out["next_start_row"] = last
    return out


QUERY = Tool(
    name="search_console.query",
    description=(
        "Google Search traffic for the blog, summed over a date range (both ends included) and grouped by the "
        "given dimensions. With no dimensions it returns one row of totals. Rows are sorted by clicks, or by date "
        "if date is a dimension. Results are paginated: if next_start_row is present, call again with it as "
        "start_row. There is no data after data_through. Rare queries are withheld, so grouping or filtering by "
        "query leaves out some clicks and gives lower totals."),
    parameters=schema(
        required=("start_date", "end_date"),
        start_date={"type": "string", "description": "YYYY-MM-DD"},
        end_date={"type": "string", "description": "YYYY-MM-DD"},
        dimensions={"type": "array", "items": {"type": "string", "enum": ["date", "page", "query"]},
                    "uniqueItems": True},
        page_contains={"type": "string", "description": "only pages whose URL contains this"},
        query_contains={"type": "string", "description": "only queries containing this"},
        row_limit={"type": "integer", "minimum": 1},
        start_row={"type": "integer", "minimum": 0}),
    run=_query)
