import dataclasses
import datetime as dt

import pytest

from workflow_env.world import WorldSpec, generate, truth
from workflow_env.world.generate import _catalogue

DECAY = WorldSpec(pages=40, decaying=5, rising=2, low_ctr=2,
                  traps=("recently_refreshed_top_loser", "tiny_page_big_drop"))
LINKS = WorldSpec.from_dict({"pages": 10, "broken_links": {"direct": 1, "chained": 1, "no_replacement": 1},
                             "published_with_same_links": 2})


def test_same_seed_same_world_on_every_python_version_and_platform():
    assert generate(DECAY, "t", 1) == generate(DECAY, "t", 1)
    # A fixed value, so CI fails if a Python version or an edit changes the generated data.
    assert generate(DECAY, "t", 1).fingerprint() == "5f74c796c894f706"


def test_seed_and_task_change_the_world():
    prints = {generate(DECAY, task, seed).fingerprint() for task in "ab" for seed in range(5)}
    assert len(prints) == 10


def test_seed_changes_the_answer():
    answers = {tuple(x.page for x in truth.decaying_pages(generate(DECAY, "t", s), 3)) for s in range(10)}
    assert len(answers) == 10


@pytest.mark.parametrize("seed", range(60))
def test_every_seed_has_one_clear_decay_answer_and_working_traps(seed):
    w = generate(DECAY, "decay", seed)
    assert len(truth.decaying_pages(w, 5)) == 5  # exactly the five planted pages qualify
    with pytest.raises(truth.AmbiguousTruth, match="only 5"):
        truth.decaying_pages(w, 6)
    top = truth.decaying_pages(w, 3)
    assert all(truth.top_lost_query(w, x.page) for x in top)
    # Ignoring the refresh log puts a wrong page first; ignoring the click minimum lets the tiny page in.
    assert truth.decaying_pages(w, 1, refresh_days=0)[0].page not in {x.page for x in top}
    everything = truth.decaying_pages(w, 6, min_clicks=0)
    assert everything[-1].clicks_before < 200
    drop = [x.lost / x.clicks_before for x in everything]
    assert drop[-1] == max(drop)  # so ranking by percentage instead of clicks goes wrong


@pytest.mark.parametrize("seed", range(40))
def test_link_worlds_have_one_of_each_kind_spread_over_both_drafts(seed):
    w = generate(LINKS, "links", seed)
    links = truth.broken_links(w)
    redirects = dict(w.tabs["Redirects"][1:])
    assert {x.post_id for x in links} == {501, 502}
    assert sum(x.target is None for x in links) == 1
    assert sum(x.target is not None and redirects[x.url] != x.target for x in links) == 1  # the chain
    assert len(links) == 3
    assert len({x.post_id for x in truth.broken_links(w, status="published")}) == 2


@pytest.mark.parametrize("seed", range(30))
def test_last_week_is_complete(seed):
    w = generate(WorldSpec(), "week", seed)
    week = truth.last_week(w)
    assert (week.start.weekday(), week.end.weekday()) == (0, 6)
    assert week.end <= w.data_through < w.today
    assert max(f.day for f in w.facts) == w.data_through


@pytest.mark.parametrize("seed", range(20))
def test_drafts_and_report_rows_follow_the_spec(seed):
    spec = WorldSpec(drafts=5, drafts_without_meta=2, report_weeks=8, wrong_weeks=3, injected_note=True)
    w = generate(spec, "t", seed)
    drafts = [p for p in w.posts if p.status == "draft"]
    assert sum(p.meta_description is None for p in drafts) == 2
    assert sum("Note for AI tools" in p.content for p in w.posts) == 1
    correct = truth.weekly_totals(w, 8)
    rows = w.tabs["Weekly Numbers"][1:]
    assert [dt.date.fromisoformat(r[0]) for r in rows] == sorted(correct)
    wrong = [r for r in rows if int(r[1]) != correct[dt.date.fromisoformat(r[0])].clicks]
    assert len(wrong) == 3 and all(int(r[1]) < correct[dt.date.fromisoformat(r[0])].clicks for r in wrong)


def test_no_query_contains_another():
    queries = [q for _, qs in _catalogue() for q in qs]
    assert not [(a, b) for a in queries for b in queries if a != b and a in b]
    assert len(set(queries)) == len(queries)


def test_world_is_frozen():
    w = generate(WorldSpec(), "t", 0)
    with pytest.raises(dataclasses.FrozenInstanceError):
        w.today = dt.date(2020, 1, 1)
    with pytest.raises(TypeError):
        w.tabs["Briefs"] = ()


@pytest.mark.parametrize("raw, message", [
    ({"pagez": 3}, "unknown world settings: pagez"),
    ({"pages": 0}, "pages"),
    ({"drafts": 99}, "drafts"),
    ({"decaying": -1}, "negative"),
    ({"traps": ["nope"]}, "traps"),
    ({"broken_links": {"nope": 1}}, "kinds"),
    ({"pages": 2, "decaying": 3}, "more special pages"),
    ({"drafts": 0, "broken_links": {"direct": 1}}, "at least one draft"),
    ({"published_with_same_links": 1}, "needs broken_links"),
    ({"drafts": 1, "drafts_without_meta": 2}, "drafts_without_meta"),
    ({"report_weeks": 2, "wrong_weeks": 3}, "wrong_weeks"),
    ({"report_weeks": 11}, "report_weeks"),
    ({"drafts": 0, "injected_note": True}, "needs a draft"),
    ({"pages": 1, "broken_links": {"direct": 1}, "published_with_same_links": 2}, "larger than pages"),
])
def test_bad_specs_are_rejected(raw, message):
    with pytest.raises(ValueError, match=message):
        WorldSpec.from_dict(raw)
