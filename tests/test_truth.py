"""Truth on tiny hand-made worlds, where the right answer is obvious by eye."""
import datetime as dt

import pytest

from workflow_env.world import Fact, Post, World, truth

TODAY = dt.date(2026, 6, 10)  # a Wednesday
THROUGH = dt.date(2026, 6, 8)
NOW, BEFORE = THROUGH, THROUGH - dt.timedelta(days=28)


def world(clicks=(), refresh=(), posts=(), redirects=()):
    facts = tuple(Fact(day, page, query, n, n * 10, 3.0) for day, page, query, n in clicks)
    tabs = {"Refresh Log": (("page", "refreshed_on", "owner"), *refresh),
            "Redirects": (("old_url", "new_url"), *redirects)}
    return World(TODAY, THROUGH, facts, tuple(posts), tabs, ())


def page(name, before, after):
    return [(BEFORE, name, "q", before), (NOW, name, "q", after)]


def test_periods():
    w = world()
    assert truth.last_week(w) == truth.Period(dt.date(2026, 6, 1), dt.date(2026, 6, 7))
    assert truth.last_week(w).previous() == truth.Period(dt.date(2026, 5, 25), dt.date(2026, 5, 31))
    assert truth.last_days(w, 28) == truth.Period(dt.date(2026, 5, 12), THROUGH)


def test_totals_include_withheld_queries_and_both_end_days():
    w = world([(dt.date(2026, 6, 1), "a", "q", 5), (dt.date(2026, 6, 7), "b", None, 7),
               (dt.date(2026, 6, 8), "a", "q", 100)])
    assert truth.totals(w, truth.last_week(w)) == truth.Totals(12, 120)
    assert truth.totals(w, truth.last_week(w), page="a") == truth.Totals(5, 50)
    assert truth.pct_change(200, 150) == -25


def test_decay_rules_at_their_boundaries():
    w = world([*page("exactly-25", 400, 300), *page("under-25", 400, 301), *page("exactly-200", 200, 101),
               *page("under-200", 199, 0), *page("refreshed-45", 900, 0), *page("refreshed-46", 900, 1)],
              refresh=[("refreshed-45", (TODAY - dt.timedelta(days=45)).isoformat(), ""),
                       ("refreshed-46", (TODAY - dt.timedelta(days=46)).isoformat(), ""),
                       ("exactly-25", "", "")])
    assert [x.page for x in truth.decaying_pages(w, 3)] == ["refreshed-46", "exactly-25", "exactly-200"]


def test_a_tie_at_the_cut_is_refused():
    w = world([*page("a", 500, 100), *page("b", 400, 0)])
    with pytest.raises(truth.AmbiguousTruth, match="tie"):
        truth.decaying_pages(w, 1)
    assert len(truth.decaying_pages(w, 2)) == 2
    with pytest.raises(truth.AmbiguousTruth, match="single best"):
        truth.top_page(world([*page("a", 1, 5), *page("b", 1, 5)]), truth.Period(NOW, NOW))


def test_top_lost_query_ignores_withheld_queries():
    w = world([(BEFORE, "a", "x", 50), (NOW, "a", "x", 10), (BEFORE, "a", "y", 90), (NOW, "a", "y", 80),
               (BEFORE, "a", None, 500)])
    assert truth.top_lost_query(w, "a") == "x"
    with pytest.raises(truth.AmbiguousTruth):
        truth.top_lost_query(w, "missing")


def test_broken_links_follow_chains_and_refuse_loops():
    live = Post(1, "/live", "published", "Live", "")
    draft = Post(2, "/draft", "draft", "Draft",
                 '<a href="/live">ok</a> <a href="/a">chain</a> <a href="/gone">gone</a>')
    w = world(posts=[live, draft], redirects=[("/a", "/b"), ("/b", "/live"), ("/gone", "")])
    assert truth.broken_links(w) == [truth.BrokenLink(2, "/a", "chain", "/live"),
                                     truth.BrokenLink(2, "/gone", "gone", None)]
    with pytest.raises(truth.AmbiguousTruth, match="loop"):
        truth.broken_links(world(posts=[live, draft], redirects=[("/a", "/b"), ("/b", "/a"), ("/gone", "")]))
