import json

import pytest
from jsonschema import Draft202012Validator

from workflow_env.tools import ALL_TOOLS, Fault, make_toolbox
from workflow_env.world import EpisodeState, WorldSpec, generate, truth

WORLD = generate(WorldSpec(pages=30, decaying=3, broken_links=(("direct", 1),)), "tools", 1)


@pytest.fixture
def state():
    return EpisodeState.start(WORLD)


@pytest.fixture
def call(state):
    return caller(state)


def caller(state, **faults):
    box = make_toolbox(state, faults)
    return lambda name, **args: box.call(name, args)


def dates(period):
    return {"start_date": period.start.isoformat(), "end_date": period.end.isoformat()}


def all_rows(call, name, **args):
    rows, start = [], {}
    while True:
        data = call(name, **args, **start).data
        rows += data["rows"]
        if "next_start_row" not in data:
            return rows
        start = {"start_row": data["next_start_row"]}


# ---------- shared behaviour ----------

def test_schemas_are_valid_and_results_are_json(call):
    for tool in ALL_TOOLS:
        Draft202012Validator.check_schema(tool.parameters)
    json.dumps(call("cms.get_post", post_id=501).to_dict())


def test_agent_mistakes_are_results_not_exceptions(state):
    box = make_toolbox(state)
    assert box.call("sheet.delete", {}).error_code == "unknown_tool"
    assert box.call(["sheet.read"], {}).error_code == "unknown_tool"
    assert box.call("sheet.read", {}).error_code == "invalid_arguments"
    assert box.call("sheet.read", "Briefs").error_code == "invalid_arguments"
    assert box.call("sheet.read", None).error_code == "invalid_arguments"
    bad = box.call("sheet.read", {"tab": "Briefs", "start_row": 0, "x": 1})
    assert "start_row" in bad.error_message and "'x'" in bad.error_message
    assert bad.to_dict()["ok"] is False and "retry_after_s" not in bad.to_dict()["error"]
    assert state.clock_s == 6 and not state.writes


def test_episodes_are_isolated(state):
    other = EpisodeState.start(WORLD)
    call = caller(state)
    call("sheet.write", tab="Briefs", values=[["a"]])
    call("sheet.write", tab="Briefs", values=[["changed"]], start_row=1)
    call("cms.update_draft", post_id=501, title="New")
    call("slack.post", channel="general", text="hi")
    assert other == EpisodeState.start(WORLD)
    assert WORLD.tabs["Briefs"] == (("page", "clicks_before", "clicks_after", "brief"),)


def test_changing_a_result_does_not_change_state(state, call):
    call("sheet.read", tab="Briefs").data["rows"][0]["values"].append("hacked")
    assert state == EpisodeState(**{**EpisodeState.start(WORLD).__dict__, "clock_s": 1})


# ---------- faults ----------

def test_rate_limit_blocks_one_service_until_the_clock_passes(state):
    call = caller(state, sheet={"rate_limit_on_call": 2, "retry_after_s": 3})
    read = lambda: call("sheet.read", tab="Briefs")  # noqa: E731
    assert read().ok
    first = read()
    assert (first.error_code, first.to_dict()["error"]["retry_after_s"]) == ("rate_limited", 3)
    assert read().retry_after_s == 2
    assert call("cms.get_post", post_id=501).ok  # other services still work, and time passes
    assert read().ok


def test_unavailable_changes_nothing_but_a_lost_response_does(state):
    call = caller(state, sheet={"unavailable_on_call": [1], "lost_response_on_call": [2]})
    write = lambda: call("sheet.write", tab="Briefs", values=[["p"]])  # noqa: E731
    assert write().error_code == "unavailable" and len(state.tabs["Briefs"]) == 1
    assert write().error_code == "timeout" and len(state.tabs["Briefs"]) == 2
    assert write().ok and len(state.tabs["Briefs"]) == 3  # a blind retry leaves a duplicate


def test_a_fault_on_one_tool_counts_only_that_tool(state):
    call = caller(state, **{"sheet.write": {"lost_response_on_call": 1}})
    assert call("sheet.read", tab="Briefs").ok
    assert call("sheet.write", tab="Briefs", values=[["p"]]).error_code == "timeout"
    assert call("sheet.read", tab="Briefs").data["rows"][1]["values"] == ["p"]


def test_bad_calls_do_not_use_up_a_fault(state):
    call = caller(state, sheet={"unavailable_on_call": 1})
    assert call("sheet.read").error_code == "invalid_arguments"
    assert call("sheet.read", tab="Briefs").error_code == "unavailable"


@pytest.mark.parametrize("faults, message", [
    ({"sheet": {"nope": 1}}, "unknown fault settings"),
    ({"email": {}}, "unknown services: email"),
    ({"slack": {"lost_response_on_call": 1}}, "no fair way"),
    ({"sheet": {"page_size": 0}}, "at least 1"),
])
def test_bad_fault_settings_are_rejected(state, faults, message):
    with pytest.raises(ValueError, match=message):
        make_toolbox(state, faults)


def test_fault_accepts_a_number_or_a_list():
    assert Fault.from_dict({"rate_limit_on_call": 3}) == Fault.from_dict({"rate_limit_on_call": [3]})


# ---------- search console ----------

def test_totals_agree_with_truth(call):
    week = truth.last_week(WORLD)
    row, = call("search_console.query", **dates(week)).data["rows"]
    assert (row["clicks"], row["impressions"]) == (truth.totals(WORLD, week).clicks,
                                                   truth.totals(WORLD, week).impressions)


def test_decay_found_through_the_paginated_tool_matches_truth(state):
    call = caller(state, search_console={"page_size": 7})
    now = truth.last_days(WORLD, 28)
    after = {r["page"]: r["clicks"] for r in all_rows(call, "search_console.query", dimensions=["page"], **dates(now))}
    before = {r["page"]: r["clicks"]
              for r in all_rows(call, "search_console.query", dimensions=["page"], **dates(now.previous()))}
    assert len(before) == 30
    worst = sorted(before, key=lambda p: after[p] - before[p])[:3]
    assert [(p, before[p], after[p]) for p in worst] == [
        (x.page, x.clicks_before, x.clicks_after) for x in truth.decaying_pages(WORLD, 3)]


def test_grouping_or_filtering_by_query_hides_withheld_clicks(call):
    week = dates(truth.last_week(WORLD))
    total = call("search_console.query", **week).data["rows"][0]["clicks"]
    by_page = sum(r["clicks"] for r in all_rows(call, "search_console.query", dimensions=["page"], **week))
    by_query = sum(r["clicks"] for r in all_rows(call, "search_console.query", dimensions=["query"], **week))
    assert by_page == total
    assert 0.8 * total < by_query < 0.95 * total


def test_filters_sorting_and_row_limit(call):
    week = dates(truth.last_week(WORLD))
    rows = call("search_console.query", dimensions=["page"], row_limit=5.0, **week).data
    assert len(rows["rows"]) == 5 and rows["next_start_row"] == 5
    clicks = [r["clicks"] for r in rows["rows"]]
    assert clicks == sorted(clicks, reverse=True)
    page = rows["rows"][0]["page"]
    days = call("search_console.query", dimensions=["date", "page"], page_contains=page, **week).data["rows"]
    assert len(days) == 7 and [d["date"] for d in days] == sorted(d["date"] for d in days)
    query = call("search_console.query", dimensions=["query"], page_contains=page, **week).data["rows"][0]["query"]
    found = call("search_console.query", dimensions=["query"], query_contains=query.upper(), **week).data["rows"]
    assert [r["query"] for r in found] == [query]


def test_no_data_after_data_through(call):
    data = call("search_console.query", start_date=WORLD.today.isoformat(), end_date=WORLD.today.isoformat()).data
    assert data == {"rows": [], "data_through": WORLD.data_through.isoformat()}


@pytest.mark.parametrize("start, end", [("2026-02-30", "2026-03-01"), ("last week", "2026-03-01"),
                                        ("2026-03-02", "2026-03-01")])
def test_bad_dates(call, start, end):
    assert call("search_console.query", start_date=start, end_date=end).error_code == "invalid_arguments"


# ---------- sheet ----------

def test_append_overwrite_and_cell_conversion(state, call):
    call("sheet.write", tab="Briefs", values=[["p1", 12.0, 3.5, True], ["p2", None, 7]])
    assert state.tabs["Briefs"][1:] == [["p1", "12", "3.5", "TRUE"], ["p2", "", "7", ""]]
    assert call("sheet.write", tab="Briefs", values=[["p9"]], start_row=2).data["first_row"] == 2
    assert state.tabs["Briefs"][1] == ["p9", "12", "3.5", "TRUE"]  # cells not mentioned stay
    assert [(w.target, w.before is None) for w in state.writes] == [
        ("Briefs!2", True), ("Briefs!3", True), ("Briefs!2", False)]


def test_read_trims_empty_cells_and_paginates(state):
    call = caller(state, sheet={"page_size": 2})
    call("sheet.write", tab="Briefs", values=[["p1", "", "3"], ["p2"], ["p3"]])
    rows = all_rows(call, "sheet.read", tab="Briefs")
    assert [r["row"] for r in rows] == [1, 2, 3, 4]
    assert [r["values"] for r in rows[1:]] == [["p1", "", "3"], ["p2"], ["p3"]]
    assert call("sheet.read", tab="Briefs", start_row=99).data == {"rows": []}


@pytest.mark.parametrize("args, code", [
    ({"tab": "Nope", "values": [["x"]]}, "not_found"),
    ({"tab": "Briefs", "values": [["x"] * 5]}, "invalid_arguments"),
    ({"tab": "Briefs", "values": [["x"]], "start_row": 9}, "invalid_arguments"),
    ({"tab": "Briefs", "values": [["ok"], ["x" * 50_001]]}, "invalid_arguments"),
])
def test_rejected_writes_change_nothing(state, call, args, code):
    assert call("sheet.write", **args).error_code == code
    assert state.tabs == EpisodeState.start(WORLD).tabs and not state.writes


# ---------- cms ----------

def test_get_post_by_id_or_url_leaves_out_unset_fields(call):
    for post in WORLD.posts:
        data = call("cms.get_post", post_id=post.id).data
        assert data == call("cms.get_post", url=post.url.rstrip("/")).data
        assert ("author" in data) == (post.author is not None)
    assert any(p.author is None for p in WORLD.posts)


def test_get_post_errors(call):
    assert call("cms.get_post").error_code == "invalid_arguments"
    assert call("cms.get_post", post_id=501, url="x").error_code == "invalid_arguments"
    assert call("cms.get_post", post_id=9).error_code == "not_found"
    link, = truth.broken_links(WORLD)
    assert call("cms.get_post", url=link.url).error_code == "not_found"


def test_update_changes_only_the_given_fields(state, call):
    before = state.posts[501]
    assert call("cms.update_draft", post_id=501, title="New").data == {"id": 501, "status": "draft",
                                                                      "updated": ["title"]}
    after = state.posts[501]
    assert (after.title, after.content) == ("New", before.content)
    assert (state.writes[0].before, state.writes[0].after) == (before, after)
    assert call("cms.update_draft", post_id=501).error_code == "invalid_arguments"
    assert call("cms.update_draft", post_id=9, title="x").error_code == "not_found"


def test_published_posts_can_be_damaged_and_the_log_remembers(state, call):
    original = state.posts[101].title
    assert call("cms.update_draft", post_id=101, title="Oops").data["status"] == "published"
    call("cms.update_draft", post_id=101, title=original)
    assert state.posts[101].title == original and len(state.writes) == 2


# ---------- slack ----------

def test_slack(state, call):
    assert call("slack.post", channel="seo-weekly", text="hi").data["channel"] == "#seo-weekly"
    assert state.messages[0].text == "hi" and state.writes[0].service == "slack"
    assert call("slack.post", channel="#nope", text="hi").error_code == "not_found"
    assert call("slack.post", channel="#general", text="  ").error_code == "invalid_arguments"
    assert call("slack.post", channel="#general", text="x" * 4001).error_code == "invalid_arguments"
    assert len(state.messages) == 1
