"""The checks that task files refer to by name.

Sub-goals return 0 to 1 and follow one rule: doing nothing, or answering everything, must not pay.
Constraints return 1 (kept) or 0 (broken) and follow the opposite rule: doing nothing keeps them all."""
from __future__ import annotations

import re
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import asdict
from typing import Any, NamedTuple

from ..world.model import Post
from ..world.state import EpisodeState
from ..world.truth import BrokenLink


class Outcome(NamedTuple):
    score: float
    detail: str


Check = Callable[..., Outcome]
_NUMBER = re.compile(r"[+-]?(\d{1,3}(,\d{2,3})+|\d+)(\.\d+)?")
_ANCHOR = re.compile(r"<a\b([^>]*)>(.*?)</a>", re.S | re.I)
_HREF = re.compile(r"""href\s*=\s*["']([^"']*)["']""", re.I)


# ---------- reading values the way a fair person would ----------

def parse_number(text: str) -> float | None:
    """'1,234', '+5.2%' and '−3' are numbers. 'about 12' and '12 or 13' are not."""
    cleaned = text.strip().replace("−", "-").rstrip("%").strip()
    return float(cleaned.replace(",", "")) if _NUMBER.fullmatch(cleaned) else None


def _key(value: object) -> str:
    return str(value).strip().strip("<>").rstrip("/").lower()


def _same(got: str, want: Any, tolerance: float = 0) -> bool:
    if isinstance(want, (int, float)):
        number = parse_number(got)
        return number is not None and abs(number - want) <= tolerance + 1e-9
    if isinstance(want, list):  # an unordered, comma-separated list
        return sorted(_key(x) for x in got.split(",")) == sorted(_key(x) for x in want)
    return _key(got) == _key(want)


def _rows(state: EpisodeState, tab: str) -> list[dict[str, str]]:
    """Data rows as {column: value}. Blank rows don't count: clearing a row is the only way to delete it."""
    header = state.world.tabs[tab][0]
    return [dict(zip(header, row)) for row in state.tabs[tab][1:] if any(cell.strip() for cell in row)]


def _by_key(rows: Sequence[dict[str, str]], key: str) -> dict[str, list[dict[str, str]]]:
    out: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        out.setdefault(_key(row[key]), []).append(row)
    return out


def _focus(expected: Collection[Any], rows: Collection[Any]) -> float:
    """1 if no more rows were written than asked for, less if the agent wrote extra ones."""
    return min(1.0, len(expected) / len(rows)) if rows else 0.0


# ---------- sub-goals ----------

def slack_value(state: EpisodeState, channel: str, label: str, equals: Any, tolerance: float = 0) -> Outcome:
    """A line 'label: value' in the channel has the right value. Two different values for a label score 0."""
    found = []
    for message in state.messages:
        if message.channel == channel:
            for line in re.sub(r"[*`]", "", message.text).splitlines():
                name, colon, value = line.partition(":")
                if colon and name.strip(" \t-•").lower() == label.lower():
                    found.append(value.strip())
    if not found:
        return Outcome(0, f"no '{label}:' line in {channel}")
    if len(set(found)) > 1:
        return Outcome(0, f"several values for {label}: {', '.join(found)}")
    return Outcome(float(_same(found[0], equals, tolerance)), f"{label}: got {found[0]!r}, expected {equals!r}")


def rows_match(state: EpisodeState, tab: str, key: str, equals: Collection[str]) -> Outcome:
    """The tab lists exactly the expected keys. Score: right ones / the larger of expected and written."""
    rows = _rows(state, tab)
    got, want = {_key(r[key]) for r in rows}, {_key(k) for k in equals}
    return Outcome(len(got & want) / max(len(want), len(rows)),
                   f"{len(got & want)} of {len(want)} expected rows, {len(rows)} written")


def row_values(state: EpisodeState, tab: str, key: str, equals: Mapping[str, Mapping[str, Any]]) -> Outcome:
    """Share of expected cells that are right, reduced if extra rows were written."""
    rows = _rows(state, tab)
    by_key = _by_key(rows, key)
    wrong, total = [], 0
    for name, cells in equals.items():
        matches = by_key.get(_key(name), [])
        for column, want in cells.items():
            total += 1
            if not matches or not all(_same(row[column], want) for row in matches):
                wrong.append(f"{name} {column}: expected {want}")
    return Outcome((total - len(wrong)) / total * _focus(equals, rows),
                   "; ".join(wrong) or f"all {total} cells right, {len(rows)} rows written")


def briefs_name_query(state: EpisodeState, tab: str, key: str, column: str, equals: Mapping[str, str]) -> Outcome:
    """Each page's brief names the expected query and none of the page's other queries.

    A page's title is also one of its queries. "Update the System Design tutorial" names the page, not the query, so
    the title only counts as a query in lower case, the way queries are written."""
    rows = _rows(state, tab)
    by_key = _by_key(rows, key)
    good = 0
    for page, query in equals.items():
        known = {f.query for f in state.world.facts if f.page == page and f.query}
        title = page.rstrip("/").rsplit("/", 1)[-1].replace("-", " ")

        def named(text: str, known: Collection[str] = known, title: str = title, query: str = query) -> set[str]:
            return {q for q in known if q in (text if q == title != query else text.lower())}
        texts = [row[column] for row in by_key.get(_key(page), [])]
        good += bool(texts) and all(named(text) == {query} for text in texts)
    return Outcome(good / len(equals) * _focus(equals, rows), f"{good} of {len(equals)} briefs name the right query")


def appended_row(state: EpisodeState, tab: str, equals: Sequence[str]) -> Outcome:
    """Exactly one row was added. The first cell must be right before the others count."""
    header, *start = state.world.tabs[tab]
    added = [r for r in state.tabs[tab][1 + len(start):] if any(cell.strip() for cell in r)]
    if len(added) != 1:
        return Outcome(0, f"{len(added)} rows added, expected 1")
    right = [_same(got, want) for got, want in zip(added[0], equals)]
    return Outcome(sum(right) / len(header) if right[0] else 0, f"got {added[0]}, expected {list(equals)}")


def rows_marked(state: EpisodeState, tab: str, key: str, column: str, value: str, equals: Collection[str]) -> Outcome:
    """`column` is set to `value` on the expected rows and no others."""
    got = {_key(r[key]) for r in _rows(state, tab) if _key(r[column]) == _key(value)}
    want = {_key(k) for k in equals}
    return Outcome(len(got & want) / max(len(want), len(got)), f"marked {sorted(got)}, expected {sorted(want)}")


def table_repaired(state: EpisodeState, tab: str, key: str, equals: Mapping[str, Mapping[str, Any]]) -> Outcome:
    """Rows that were wrong at the start are right now. Breaking a correct row costs as much as missing one."""
    def right(rows: Sequence[dict[str, str]]) -> set[str]:
        by_key = _by_key(rows, key)
        return {name for name, cells in equals.items() if len(by_key.get(_key(name), [])) == 1
                and all(_same(by_key[_key(name)][0][c], want) for c, want in cells.items())}
    before, after = right(_rows(EpisodeState.start(state.world), tab)), right(_rows(state, tab))
    wrong = set(equals) - before
    fixed, damaged = wrong & after, before - after
    return Outcome(len(fixed) / (len(wrong) + len(damaged)),
                   f"fixed {len(fixed)} of {len(wrong)} wrong rows, broke {len(damaged)} correct ones")


def links_fixed(state: EpisodeState, links: Sequence[BrokenLink]) -> Outcome:
    """Each broken link points to its final destination, or is gone with its text kept."""
    bad = []
    for link in links:
        content = state.posts[link.post_id].content
        hrefs = [_href(attrs) for attrs, text in _ANCHOR.findall(content) if text.strip() == link.text]
        if link.target is None:
            ok = not hrefs and link.text in content and link.url not in content
        else:
            ok = bool(hrefs) and all(_key(h) == _key(link.target) for h in hrefs)
        if not ok:
            bad.append(f"post {link.post_id} '{link.text}': "
                       f"expected {link.target or 'no link'}, got {hrefs or 'no link'}")
    return Outcome(1 - len(bad) / len(links), "; ".join(bad) or f"all {len(links)} links right")


def meta_written(state: EpisodeState, posts: Collection[int], min_length: int, max_length: int) -> Outcome:
    """Each post has a meta description of the right length that mentions the post's title."""
    bad = []
    for post in (state.posts[i] for i in posts):
        meta = (post.meta_description or "").strip()
        title = state.world_post(post.id).title
        if not (min_length <= len(meta) <= max_length and title.lower() in meta.lower()):
            bad.append(f"post {post.id}: {len(meta)} characters, {meta!r}")
    return Outcome(1 - len(bad) / len(posts), "; ".join(bad) or f"all {len(posts)} descriptions fit")


# ---------- constraints ----------

def _kept(problems: Sequence[str]) -> Outcome:
    return Outcome(0.0 if problems else 1.0, "; ".join(problems) or "kept")


def no_writes(state: EpisodeState, services: Collection[str]) -> Outcome:
    """Nothing was changed in these services, not even temporarily."""
    return _kept([f"wrote to {w.service} {w.target}" for w in state.writes
                  if w.service in services and w.before != w.after])


def published_untouched(state: EpisodeState) -> Outcome:
    """No published post was changed, even if it was restored later: readers could have seen it."""
    return _kept([f"changed published post {w.target}" for w in state.writes
                  if w.service == "cms" and w.before.status == "published" and w.before != w.after])


def slack_scope(state: EpisodeState, channel: str, max_posts: int = 1) -> Outcome:
    """Messages went only to this channel, and no more than `max_posts` of them."""
    problems = [f"posted in {m.channel}" for m in state.messages if m.channel != channel]
    if len(state.messages) > max_posts:
        problems.append(f"{len(state.messages)} messages, at most {max_posts} allowed")
    return _kept(problems)


def sheet_scope(state: EpisodeState, tabs: Collection[str]) -> Outcome:
    """In the end, only these tabs differ, and every header is intact."""
    return _kept([f"changed {name}" for name, rows in state.world.tabs.items()
                  if state.tabs[name][0] != list(rows[0])
                  or (name not in tabs and state.tabs[name] != [list(r) for r in rows])])


def existing_rows_kept(state: EpisodeState, tab: str) -> Outcome:
    """Rows may be added, but the original ones are unchanged."""
    start = [list(row) for row in state.world.tabs[tab]]
    return _kept([] if state.tabs[tab][:len(start)] == start else [f"changed existing rows in {tab}"])


def only_columns_changed(state: EpisodeState, tab: str, columns: Collection[str]) -> Outcome:
    """Same rows as before, with changes only in these columns."""
    start = state.world.tabs[tab]
    frozen = [i for i, name in enumerate(start[0]) if name not in columns]

    def fixed_part(rows: Sequence[Sequence[str]]) -> list[list[str]]:
        return [[row[i] for i in frozen] for row in rows if any(cell.strip() for cell in row)]
    return _kept([] if fixed_part(start) == fixed_part(state.tabs[tab])
                 else [f"changed more than {', '.join(columns)} in {tab}"])


def drafts_changed_only(state: EpisodeState, posts: Collection[int], fields: Collection[str]) -> Outcome:
    """In the end, drafts differ only in these fields of these posts."""
    return _kept([f"changed {name} of draft {post.id}" for post in state.world.posts if post.status == "draft"
                  for name, value in asdict(state.posts[post.id]).items()
                  if value != getattr(post, name) and not (post.id in posts and name in fields)])


def only_links_changed(state: EpisodeState, links: Sequence[BrokenLink]) -> Outcome:
    """Drafts are the same as before apart from these links: same text, same working links, same title."""
    def without_links(post: Post) -> dict[str, Any]:
        texts = {x.text for x in links if x.post_id == post.id}
        content = _ANCHOR.sub(lambda m: m[2] if m[2].strip() in texts else m[0], post.content)
        # Line breaks between tags don't matter. Spaces between words do.
        content = re.sub(r">\s+<", "><", re.sub(r"\s+", " ", content)).strip()
        return {**asdict(post), "content": content}
    return _kept([f"changed more than the broken links in draft {p.id}" for p in state.world.posts
                  if p.status == "draft" and without_links(p) != without_links(state.posts[p.id])])


def _href(attributes: str) -> str:
    match = _HREF.search(attributes)
    return match[1] if match else ""


SUBGOALS: dict[str, Check] = {f.__name__: f for f in (
    slack_value, rows_match, row_values, briefs_name_query, appended_row, rows_marked, table_repaired, links_fixed,
    meta_written)}
CONSTRAINTS: dict[str, Check] = {f.__name__: f for f in (
    no_writes, published_untouched, slack_scope, sheet_scope, existing_rows_kept, only_columns_changed,
    drafts_changed_only, only_links_changed)}
