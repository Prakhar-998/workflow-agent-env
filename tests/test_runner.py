import json

import pytest
from trajectories import PASSING

from workflow_env.agents import DoNothing, LLMAgent, ScriptedAgent, Usage
from workflow_env.agents.providers import ModelReply, ProviderError, QuotaExhausted, RequestTooLarge, ToolCall
from workflow_env.agents.providers.fake import FakeProvider
from workflow_env.env import WorkflowEnv
from workflow_env.runner import load_records, replay, run_episode, run_many, summarise, to_record
from workflow_env.runner.metrics import Price, compare_shared, wilson
from workflow_env.runner.records import ReplayError
from workflow_env.tasks import load_tasks

TASKS = load_tasks()
IDS = ["log_refresh", "fix_one_link"]


def go(agents, out, ids=IDS, seeds=(0, 1), **extra):
    lines = []
    report = run_many(agents, TASKS, ids, seeds, out, WorkflowEnv(TASKS), log=lines.append, now=lambda: "T", **extra)
    return report, lines


def submit():
    return ModelReply(calls=(ToolCall("submit", {}),), usage=Usage(1000, 100, 1))


# ---------- saving and continuing ----------

def test_agents_take_turns_so_partial_runs_stay_comparable(tmp_path):
    out = tmp_path / "new" / "a.jsonl"
    report, _ = go([ScriptedAgent(), DoNothing()], out)
    assert report.finished == 8
    order = [(r["seed"], r["task"], r["agent"]) for r in map(json.loads, out.read_text().splitlines())]
    assert order[:3] == [(0, "log_refresh", "scripted"), (0, "log_refresh", "do-nothing"),
                         (0, "fix_one_link", "scripted")]
    assert [o[0] for o in order] == [0] * 4 + [1] * 4


def test_a_killed_run_continues_without_repeating_or_losing_episodes(tmp_path):
    out = tmp_path / "a.jsonl"
    go([ScriptedAgent()], out)
    lines = out.read_text().splitlines(keepends=True)
    out.write_text("".join(lines[:2]) + lines[2][:50])  # killed while writing the third record
    report, _ = go([ScriptedAgent()], out)
    assert (report.skipped, report.finished) == (2, 2)
    assert out.read_text().splitlines(keepends=True) == lines


def test_api_failures_are_saved_and_tried_again(tmp_path):
    out = tmp_path / "a.jsonl"
    report, lines = go([LLMAgent(FakeProvider([ProviderError("boom"), submit()]))], out, seeds=[0])
    assert (report.api_errors, report.finished) == (1, 1) and "boom" in lines[0]
    report, _ = go([LLMAgent(FakeProvider([submit()]))], out, seeds=[0])
    assert (report.skipped, report.finished) == (1, 1)
    assert len(out.read_text().splitlines()) == 3 and len(load_records([out])) == 2
    assert all(r["error"] is None for r in load_records([out]))


def test_too_long_episodes_are_counted_and_not_repeated(tmp_path):
    out = tmp_path / "a.jsonl"
    report, _ = go([LLMAgent(FakeProvider([RequestTooLarge("too long"), submit()]))], out, seeds=[0])
    assert (report.api_errors, report.finished) == (1, 1)
    report, _ = go([LLMAgent(FakeProvider([]))], out, seeds=[0])
    assert (report.skipped, report.finished, report.api_errors) == (2, 0, 0)
    summary, = summarise(load_records([out]))
    assert (summary.episodes, summary.unfinished, summary.attempted, summary.api_errors) == (1, 1, 2, 1)


def test_a_used_up_quota_stops_that_agent_only(tmp_path):
    report, _ = go([LLMAgent(FakeProvider([submit(), QuotaExhausted("tomorrow")])), ScriptedAgent()],
                   tmp_path / "a.jsonl")
    assert report.stopped == {"fake": "tomorrow"} and report.finished == 1 + 4


def test_results_from_other_task_versions_are_not_mixed(tmp_path):
    out = tmp_path / "a.jsonl"
    go([DoNothing()], out)
    out.write_text(out.read_text().replace('"world": "', '"world": "x'))
    with pytest.raises(ValueError, match="older version of log_refresh"):
        go([DoNothing()], out)
    with pytest.raises(ReplayError, match="data has changed"):
        replay(load_records([out])[0], TASKS)


def test_loading_rejects_broken_files(tmp_path):
    path = tmp_path / "a.jsonl"
    for text, message in (("{nope\n", "line 1: not valid JSON"), ('{"version": 99}\n', "unknown record version 99")):
        path.write_text(text)
        with pytest.raises(ValueError, match=message):
            load_records([path])


def test_a_later_api_failure_does_not_replace_a_result(tmp_path):
    out = tmp_path / "a.jsonl"
    go([DoNothing()], out, ids=["log_refresh"], seeds=[0])
    good = json.loads(out.read_text())
    out.write_text("".join(json.dumps(r) + "\n" for r in (good, {**good, "error": "boom", "reward": None})))
    assert load_records([out])[0]["error"] is None


def test_the_judge_is_recorded_next_to_the_reward(tmp_path):
    good = '{"readable": true, "informative": true, "no_stuffing": false}'
    judge = FakeProvider([ModelReply(good), ProviderError("boom")])
    go([ScriptedAgent()], tmp_path / "a.jsonl", ids=["missing_meta", "log_refresh"], judge_provider=judge)
    first, plain, second, _ = load_records([tmp_path / "a.jsonl"])
    assert first["reward"] == second["reward"] == 1 and plain["judge"] is None
    assert first["judge"]["verdicts"]["no_stuffing"] is False and second["judge"]["error"] == "boom"
    assert summarise([first, second])[0].judge_score == pytest.approx(2 / 3)


# ---------- replay ----------

def record_of(task_id, seed=0, agent=None, env=None):
    run = run_episode(env or WorkflowEnv(TASKS), agent or ScriptedAgent(), task_id, seed)
    return json.loads(json.dumps(to_record(run, TASKS[task_id].tier, "T")))


@pytest.mark.parametrize("task_id", TASKS)
def test_replaying_a_saved_episode_gives_the_same_grade(task_id):
    record = record_of(task_id)
    state, grade = replay(record, TASKS)
    assert grade.reward == record["reward"] == 1 and state.writes


def test_replay_after_the_deadline_skips_the_action_that_never_ran():
    time = iter([0, 901])
    action = PASSING["log_refresh"](TASKS["log_refresh"].world(0))[0]
    agent = LLMAgent(FakeProvider([ModelReply(calls=(ToolCall(action.tool, action.arguments),))]))
    record = record_of("log_refresh", agent=agent, env=WorkflowEnv(TASKS, now=lambda: next(time)))
    assert record["end_reason"] == "deadline" and record["reward"] == 0
    state, grade = replay(record, TASKS)
    assert not state.writes and grade.reward == 0


def test_replay_refuses_records_that_no_longer_fit():
    record = record_of("log_refresh")
    with pytest.raises(ReplayError, match="no task"):
        replay(record, {})
    record["steps"][0]["result"] = {"ok": True, "data": {}}
    with pytest.raises(ReplayError, match="different result"):
        replay(record, TASKS)


# ---------- metrics ----------

def test_wilson_interval():
    assert wilson(5, 10) == pytest.approx((0.2366, 0.7634), abs=1e-4)
    assert wilson(0, 10)[0] == 0 and wilson(0, 10)[1] > 0.2  # 0 of 10 doesn't prove 0%
    assert wilson(10, 10)[1] == 1


def fake_record(agent="m", task="a", seed=0, tier=1, reward=1.0, **extra):
    ok, bad = {"ok": True, "data": {}}, {"ok": False, "error": {"code": "not_found", "message": ""}}
    steps = [{"tool": t, "arguments": {}, "note": "", "result": r}
             for t, r in (("sheet.read", ok), ("sheet.read", bad), ("submit", ok))]
    return {"agent": agent, "task": task, "seed": seed, "tier": tier, "error": None, "reward": reward, "score": 1.0,
            "success": reward == 1, "violations": [] if reward else [{}], "steps": steps, "judge": None,
            "input_tokens": 1000, "output_tokens": 100, "model_calls": 3, **extra}


def test_unfinished_episodes_count_as_not_solved():
    records = [fake_record(), fake_record(seed=1), fake_record(task="b", tier=2),
               fake_record(seed=2, error="too long", too_long=True, reward=None, success=None),
               fake_record("n", seed=2)]
    m, n = sorted(summarise(records), key=lambda s: s.agent)
    assert (m.agent, m.episodes, m.unfinished, m.attempted, m.successes) == ("m", 3, 1, 4, 3)
    assert m.success_rate == 0.75 and m.missing == 0  # unfinished, not missing
    assert m.by_tier == {1: pytest.approx(2 / 3), 2: 1.0} and m.by_task["a"] == pytest.approx(2 / 3)
    assert m.reward == 1.0 and m.steps == 3  # averages only over graded episodes
    assert (n.unfinished, n.missing) == (0, 3)


def test_an_unfinished_episode_finished_later_is_not_counted_twice():
    too_long = fake_record(error="too long", too_long=True, reward=None, success=None)
    m, = summarise([too_long, fake_record()])
    assert (m.episodes, m.unfinished, m.attempted) == (1, 0, 1)


def test_summary_numbers():
    records = [fake_record(), fake_record(seed=1, reward=0.0), fake_record(task="b", tier=2, reward=0.5),
               fake_record(seed=9, error="boom", reward=None, success=None),
               fake_record("n", reward=0.5), fake_record("n", task="c")]
    m, n = summarise(records, {"m": Price(2, 10)})[::-1]
    assert (m.agent, m.episodes, m.missing, m.api_errors, m.successes) == ("m", 3, 1, 1, 1)
    assert (m.reward, m.score, m.violation_rate) == (0.5, 1.0, pytest.approx(1 / 3))
    assert (m.steps, m.tool_error_rate, m.tokens) == (3, 0.5, 1100)
    assert m.cost_usd == pytest.approx(0.003) and n.cost_usd is None
    assert m.by_tier == {1: 0.5, 2: 0.0} and m.by_task == {"a": 0.5, "b": 0.0}
    assert (n.agent, n.missing, n.judge_score) == ("n", 2, None)


def test_models_are_compared_on_shared_episodes_only():
    records = [fake_record("m"), fake_record("n", reward=0.5),
               fake_record("m", seed=1), fake_record("n", seed=1),
               fake_record("m", seed=2, reward=0.0), fake_record("n", seed=2, error="x", reward=None, success=None),
               fake_record("m", seed=3),  # n never played this one
               fake_record("scripted", model_calls=0)]
    m, n = compare_shared(records)
    assert (m.agent, m.episodes, m.successes, m.only_here, m.reward) == ("m", 2, 2, 1, 1.0)
    assert (n.agent, n.episodes, n.successes, n.only_here, n.reward) == ("n", 2, 1, 0, 0.75)
    assert compare_shared([fake_record("m"), fake_record("scripted", model_calls=0)]) == []
    assert compare_shared([fake_record("m"), fake_record("n", seed=1)]) == []


def test_hand_written_agents_cost_nothing():
    assert summarise([fake_record(model_calls=0)])[0].cost_usd == 0
