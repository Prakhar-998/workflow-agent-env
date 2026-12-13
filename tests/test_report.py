import json
import re

import pytest

from workflow_env import cli
from workflow_env.agents import AnswerEverything, DoNothing, LLMAgent, ScriptedAgent
from workflow_env.agents.providers import ModelReply, ToolCall
from workflow_env.agents.providers.fake import FakeProvider
from workflow_env.env import WorkflowEnv
from workflow_env.report import render
from workflow_env.runner import run_episode, summarise, to_record
from workflow_env.tasks import load_tasks

TASKS = load_tasks()


def record_of(agent, task_id="log_refresh", seed=100):
    run = run_episode(WorkflowEnv(TASKS), agent, task_id, seed)
    return json.loads(json.dumps(to_record(run, TASKS[task_id].tier, "2026-12-08T10:00:00")))


def model(said="", **arguments):
    calls = (ToolCall("slack.post", arguments), ToolCall("submit", {})) if arguments else (ToolCall("submit", {}),)
    return LLMAgent(FakeProvider([ModelReply(said, calls)]))


def page(*records):
    return render(records, summarise(records), TASKS)


def test_text_from_models_cannot_become_html():
    evil = "<script>alert(1)</script><img src=x onerror=alert(1)>"
    html = page(record_of(model(evil, channel="#general", text=evil)))
    assert "&lt;script&gt;" in html and "<script" not in html and "<img" not in html
    named = {**record_of(model()), "agent": evil}
    assert "<script" not in page(named)


def test_page_needs_no_other_files():
    html = page(record_of(ScriptedAgent()))
    assert not re.search(r"<(script|link|img|iframe)|@import|url\(", html)


def test_without_models_the_page_says_so():
    html = page(record_of(ScriptedAgent()), record_of(DoNothing()))
    assert "No model results yet" in html and "do-nothing, seed 100" in html and "development seeds" not in html


def test_with_models_only_their_failures_are_explained():
    html = page(record_of(model()), record_of(AnswerEverything()))
    assert "No model results yet" not in html
    assert "fake, seed 100" in html and "answer-everything, seed" not in html


def test_the_example_is_the_failure_with_the_lowest_seed():
    html = page(record_of(model(), seed=102), record_of(model(), seed=101), record_of(ScriptedAgent(), seed=100))
    assert "fake, seed 101" in html and "fake, seed 102" not in html


def test_unfinished_episodes_are_shown_and_count_as_not_solved():
    solved = record_of(ScriptedAgent())
    failed = {**solved, "seed": 101, "error": "x", "too_long": True, "reward": None, "success": None}
    html = page(solved, failed)
    assert "<small>1 unfinished</small>" in html and "1 of 2 couldn't run within its API plan" in html
    assert "<strong>50%</strong>" in html and "left out, not failed" not in html
    assert "1 of 2<small>1 unfinished</small>" in html  # the by-task cell
    assert "unfinished</small>" not in page(solved)


def test_two_models_are_compared_on_the_same_episodes():
    first, second = record_of(model()), {**record_of(model()), "agent": "<other>"}
    html = page(first, second)
    assert "Models on the same episodes" in html and "<td>0 of 1</td>" in html and "<other>" not in html
    assert "Models on the same episodes" not in page(first)


def test_missing_episodes_are_shown():
    others = [record_of(DoNothing(), seed=s) for s in (100, 101, 102)]
    assert "<small>2 missing</small>" in page(record_of(model()), *others)


def test_development_seeds_are_marked():
    assert "Includes development seeds" in page(record_of(ScriptedAgent(), seed=1))


def test_only_successes_and_long_results():
    assert "No failed episodes." in page(record_of(ScriptedAgent()))
    assert "(shortened)" in page(record_of(model(channel="#general", text="word " * 300)))


def test_api_errors_are_left_out():
    failed = {**record_of(model()), "seed": 5, "error": "boom", "reward": None, "success": None}
    html = page(record_of(ScriptedAgent()), failed)
    assert "1 episodes" not in html and "1 episode," in html and "boom" not in html


@pytest.mark.parametrize("flags", [[], ["--regrade"]])
def test_report_command(tmp_path, capsys, flags):
    runs, out = tmp_path / "a.jsonl", tmp_path / "site" / "index.html"
    runs.write_text(json.dumps(record_of(ScriptedAgent())) + "\n")
    assert cli.main(["report", str(runs), "--out", str(out), *flags]) == 0
    assert out.read_text(encoding="utf-8").startswith("<!DOCTYPE html>") and "Wrote" in capsys.readouterr().out
