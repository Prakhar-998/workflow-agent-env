"""Generate a fake content company from a spec and a seed.

The traffic patterns are adapted from the demo generator in content-decay-engine, and the idea of
deterministic per-item noise from gsc-mcp-server. Here the seed also decides *which* pages decay, so the
correct answer changes from seed to seed."""
from __future__ import annotations

import datetime as dt
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from types import MappingProxyType
from typing import Any

from .model import BASE_URL, Fact, Post, Rows, World

HISTORY_DAYS = 90
LAG_DAYS = 2
MAX_PAGES = 50
MAX_DRAFTS = 6
TRAPS = ("recently_refreshed_top_loser", "tiny_page_big_drop")
LINK_KINDS = ("direct", "chained", "no_replacement")
CHANNELS = ("#seo-weekly", "#content-team", "#general")

_FIRST_WEDNESDAY = dt.date(2026, 6, 3)
_AUTHORS = ("Asha Rao", "Ben Ortiz", "Chen Li", "Dana Novak")
_TOPICS = ("python", "sql", "java", "javascript", "react", "docker", "kubernetes", "airflow", "spark",
           "kafka", "pandas", "tableau", "power bi", "machine learning", "deep learning",
           "data engineering", "system design", "devops", "cloud computing", "statistics")
# Format of a post -> the searches it ranks for. No query contains another one, so a grader can look for a
# query inside free text without false matches (tests/test_generate.py checks this).
_FORMATS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("tutorial", ("{t} tutorial", "learn {t} step by step", "{t} basics explained", "free {t} course")),
    ("interview questions", ("{t} interview questions", "{t} questions for freshers",
                             "how to prepare for {t} interview", "{t} coding round")),
    ("roadmap", ("{t} roadmap", "{t} for beginners", "{t} skills list", "{t} career path")),
    ("projects", ("{t} projects", "{t} project ideas", "{t} portfolio examples", "{t} github repos")),
)
_QUERY_SHARES = (0.38, 0.24, 0.16, 0.10)  # the remaining 12% of clicks have no visible query
_HIDDEN_SHARE = 0.12
_FILLER = ("Start with the fundamentals before picking a framework.",
           "Most teams learn this the hard way in production.",
           "Work through one small example end to end.",
           "Keep notes on what broke and how you fixed it.",
           "The details below come from common hiring loops.")


@dataclass(frozen=True)
class WorldSpec:
    """What a task needs its world to contain. This is the `world:` block of a task file."""
    pages: int = 12
    decaying: int = 0
    rising: int = 0
    low_ctr: int = 0
    traps: tuple[str, ...] = ()
    drafts: int = 2
    broken_links: tuple[tuple[str, int], ...] = ()
    published_with_same_links: int = 0

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> WorldSpec:
        unknown = set(raw) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"unknown world settings: {', '.join(sorted(unknown))}")
        values = dict(raw)
        if "traps" in values:
            values["traps"] = tuple(values["traps"])
        if "broken_links" in values:
            values["broken_links"] = tuple(sorted(values["broken_links"].items()))
        return cls(**values)

    def __post_init__(self) -> None:
        counts = (self.decaying, self.rising, self.low_ctr, self.published_with_same_links,
                  *(n for _, n in self.broken_links))
        if min(counts) < 0:
            raise ValueError("counts can't be negative")
        if not 1 <= self.pages <= MAX_PAGES or not 0 <= self.drafts <= MAX_DRAFTS:
            raise ValueError(f"need 1-{MAX_PAGES} pages and 0-{MAX_DRAFTS} drafts")
        if not set(self.traps) <= set(TRAPS) or len(set(self.traps)) != len(self.traps):
            raise ValueError(f"traps must be distinct values from {TRAPS}")
        if not {k for k, _ in self.broken_links} <= set(LINK_KINDS):
            raise ValueError(f"broken link kinds must be from {LINK_KINDS}")
        if self.decaying + self.rising + self.low_ctr + len(self.traps) > self.pages:
            raise ValueError("more special pages than pages")
        if self.link_total and not self.drafts:
            raise ValueError("broken links need at least one draft")
        if self.published_with_same_links and not self.link_total:
            raise ValueError("published_with_same_links needs broken_links")
        if self.published_with_same_links > self.pages:
            raise ValueError("published_with_same_links is larger than pages")

    @property
    def link_total(self) -> int:
        return sum(n for _, n in self.broken_links)


@dataclass(frozen=True)
class _Page:
    phrase: str
    queries: tuple[str, ...]
    kind: str
    rank: int  # position among pages of the same kind

    @property
    def url(self) -> str:
        return _url(self.phrase)


def _url(phrase: str) -> str:
    return BASE_URL + phrase.replace(" ", "-") + "/"


def _catalogue() -> list[tuple[str, tuple[str, ...]]]:
    return [(f"{t} {name}", tuple(q.format(t=t) for q in queries)) for t in _TOPICS for name, queries in _FORMATS]


def generate(spec: WorldSpec, task_id: str, seed: int) -> World:
    """Same arguments, same world, on every machine."""
    def stream(*parts: object) -> random.Random:
        # A separate stream per item: changing one page or sheet doesn't reshuffle the others.
        return random.Random("|".join(map(str, (task_id, seed, *parts))))

    # Wednesday to Friday, so with a two-day lag the previous Monday-Sunday week is always complete.
    calendar = stream("calendar")
    today = _FIRST_WEDNESDAY + dt.timedelta(days=7 * calendar.randrange(20) + calendar.randrange(3))
    data_through = today - dt.timedelta(days=LAG_DAYS)

    picks = stream("catalogue").sample(_catalogue(), spec.pages + spec.drafts)
    kinds = [*spec.traps, *["decaying"] * spec.decaying, *["rising"] * spec.rising, *["low_ctr"] * spec.low_ctr]
    kinds += ["steady"] * (spec.pages - len(kinds))
    pages = [_Page(phrase, queries, kind, kinds[:i].count(kind))
             for i, (kind, (phrase, queries)) in enumerate(zip(kinds, picks))]
    # Post ids and sheet order follow this shuffled list, so position never gives away a page's kind.
    stream("order").shuffle(pages)

    facts: list[Fact] = []
    for page in pages:
        facts += _traffic(page, data_through, stream("traffic", page.phrase))
    posts, redirects = _posts(spec, pages, [p for p, _ in picks[spec.pages:]], stream("posts"))
    tabs: dict[str, Rows] = {
        "Refresh Log": _refresh_log(pages, today, stream("refresh log")),
        "Redirects": redirects,
        "Briefs": (("page", "clicks_before", "clicks_after", "brief"),),
        "Content Plan": _content_plan(posts, today, stream("content plan")),
    }
    return World(today, data_through, tuple(facts), tuple(posts), MappingProxyType(tabs), CHANNELS)


# ---------- traffic ----------

def _decline(age: int, floor: float) -> float:
    """1.0 until 30 days before the last data day, then a straight fall to `floor`, reached at 12 days."""
    if age >= 30:
        return 1.0
    return floor if age <= 12 else floor + (1 - floor) * (age - 12) / 18


def _traffic(page: _Page, data_through: dt.date, rng: random.Random) -> list[Fact]:
    kind = page.kind
    base = {"recently_refreshed_top_loser": 230.0, "tiny_page_big_drop": 5.0,
            "decaying": 165 * 0.8 ** page.rank}.get(kind) or rng.uniform(12, 150)
    base *= rng.uniform(0.96, 1.04)
    ctr = rng.uniform(0.002, 0.004) if kind == "low_ctr" else rng.uniform(0.03, 0.09)
    if kind == "low_ctr":
        base = rng.uniform(4, 8)
    position = rng.uniform(2.5, 8.0)
    shares: list[tuple[str | None, float]] = list(zip(page.queries, _QUERY_SHARES))
    # On a losing page, one of the two biggest queries causes most of the loss.
    culprit = page.queries[rng.randrange(2)]
    shares.append((None, _HIDDEN_SHARE))
    declining = kind in ("decaying", "recently_refreshed_top_loser", "tiny_page_big_drop")
    main_floor = 0.0 if kind == "tiny_page_big_drop" else rng.uniform(0.02, 0.10)
    other_floor = 0.1 if kind == "tiny_page_big_drop" else rng.uniform(0.60, 0.70)

    out: list[Fact] = []
    for age in range(HISTORY_DAYS - 1, -1, -1):
        day = data_through - dt.timedelta(days=age)
        weekly = 0.75 if day.weekday() >= 5 else 1.1
        for query, share in shares:
            level = 1.0
            if declining:
                level = _decline(age, main_floor if query == culprit else other_floor)
            elif kind == "rising":
                level = 1 + 1.2 * max(0, 45 - age) / 45
            expected = base * share * weekly * level
            clicks = round(expected * rng.uniform(0.88, 1.12))
            impressions = max(clicks, round(expected / ctr * rng.uniform(0.92, 1.08)))
            if impressions:
                out.append(Fact(day, page.url, query, clicks, impressions,
                                round(max(1.0, position + rng.uniform(-0.4, 0.4) + 3 * (1 - min(level, 1))), 1)))
    return out


# ---------- CMS posts and the Redirects tab ----------

def _link(url: str, text: str) -> str:
    return f'<a href="{url}">{text}</a>'


def _body(phrase: str, links: Sequence[str], rng: random.Random) -> str:
    parts = [f"<h2>About {phrase}</h2>", f"<p>{rng.choice(_FILLER)}</p>"]
    parts += [f"<p>{rng.choice(_FILLER)} See our guide to {link} for more.</p>" for link in links]
    return "\n".join(parts)


def _posts(spec: WorldSpec, pages: Sequence[_Page], draft_phrases: Sequence[str],
           rng: random.Random) -> tuple[list[Post], Rows]:
    # Retired pages: their old URLs no longer resolve in the CMS, only in the Redirects tab.
    broken: list[str] = []
    redirects: list[tuple[str, str]] = []
    topics = rng.sample(_TOPICS, len(_TOPICS))

    def retire(kind: str) -> str:
        n = len(redirects)
        old = f"{topics[n % len(topics)]} handbook {2019 + n // len(topics)}"
        target = rng.choice(pages).url
        if kind == "chained":
            middle = _url(old + " updated")
            redirects.extend([(_url(old), middle), (middle, target)])
        else:
            redirects.append((_url(old), "" if kind == "no_replacement" else target))
        return _link(_url(old), old)

    for kind, count in spec.broken_links:
        broken += [retire(kind) for _ in range(count)]
    for kind in ("direct", "direct", "no_replacement"):  # redirects nothing links to, as in any real sheet
        retire(kind)
    rng.shuffle(broken)
    rng.shuffle(redirects)

    def optional(value: str) -> str | None:
        return value if rng.random() < 0.8 else None  # real CMS records have gaps

    def healthy(own: str) -> list[str]:
        others = [p for p in pages if p.url != own]
        return [_link(p.url, p.phrase) for p in rng.sample(others, min(2, len(others)))]

    with_broken = set(rng.sample(range(len(pages)), spec.published_with_same_links))
    posts: list[Post] = []
    for i, phrase in enumerate([*(p.phrase for p in pages), *draft_phrases]):
        links, n = healthy(_url(phrase)), i - len(pages)
        if n >= 0:
            links += broken[n::spec.drafts]  # spread the broken links over the drafts
        elif i in with_broken:
            links.append(rng.choice(broken))
        rng.shuffle(links)
        posts.append(Post(id=101 + i if n < 0 else 501 + n, url=_url(phrase),
                          status="published" if n < 0 else "draft", title=phrase.capitalize(),
                          content=_body(phrase, links, rng), author=optional(rng.choice(_AUTHORS)),
                          meta_description=optional(f"A practical guide to {phrase}.")))
    return posts, (("old_url", "new_url"), *redirects)


# ---------- other sheet tabs ----------

def _refresh_log(pages: Sequence[_Page], today: dt.date, rng: random.Random) -> Rows:
    rows: list[tuple[str, ...]] = []
    for page in pages:
        if page.kind == "recently_refreshed_top_loser":
            age: int | None = rng.randint(15, 30)
        elif rng.random() < 0.35:
            age = rng.randint(60, 200)
            if page.kind == "steady" and rng.random() < 0.2:
                age = None  # someone forgot the date; never on a page where it would change an answer
        else:
            continue
        date = "" if age is None else (today - dt.timedelta(days=age)).isoformat()
        rows.append((page.url, date, rng.choice(_AUTHORS)))
    return (("page", "refreshed_on", "owner"), *rows)


def _content_plan(posts: Sequence[Post], today: dt.date, rng: random.Random) -> Rows:
    rows = [(str(p.id), p.title, p.author or "", (today + dt.timedelta(days=rng.randint(1, 14))).isoformat(),
             "In review") for p in posts if p.status == "draft"]
    return (("post_id", "title", "owner", "due_date", "status"), *rows)
